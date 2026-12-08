<!--en:ac979613-->
# Équations différentielles ordinaires

<!--en:bd4e339e-->
Un pas de gradient, un bloc résiduel et un pas d'échantillonneur de diffusion ont un point commun, comme l'annonçait l'introduction du chapitre : chacun effectue un court déplacement le long d'une flèche qui indique à quelle vitesse un état varie. La section suivante demande ce que valent de tels pas. Celle-ci demande *de quoi* ils sont les pas. Supposons qu'une vitesse soit prescrite en tout point, comme le vent sur une carte météorologique, et qu'on y lâche un ballon. Sa trajectoire est-elle déterminée ? Deux ballons lâchés au même endroit peuvent-ils se séparer ? Peut-on savoir où se trouvait le ballon une heure plus tôt ? Et où finit-il sa course ?

<!--en:0ee53314-->
Les lois de Newton de 1687 sont des règles de cette nature : elles disent comment l'état d'un corps varie, et non où il se trouvera. Qu'une telle règle admette une solution et une seule n'a rien d'automatique. Le théorème qui le garantit, démontré par Picard et Lindelöf dans les années 1890, exige que la vitesse ne varie pas trop brusquement d'un point au suivant, et nous rencontrerons bientôt une règle d'apparence anodine qui échoue à ce test.

<!--en:ae83bcd0-->
Nos modèles ont besoin de ce théorème. Lorsqu'un réseau fournit la vitesse et que la sortie du modèle est le point jusqu'auquel le mouvement transporte son entrée, l'unicité fait de la sortie une fonction bien définie de l'entrée, et remonter le mouvement à rebours inverse cette fonction, exactement ce qu'exige un flot génératif. Pour une règle linéaire, nous pouvons aller plus loin et écrire explicitement la solution. Les valeurs propres de sa matrice disent si le mouvement décroît, croît ou tourne ; la mémoire d'un modèle à espace d'états (:numref:`sec_ssm`) et la convergence d'un entraînement s'y lisent directement.

<!--en:e1e96b0c-->
Nous commençons par deux mouvements résolubles à la main, démontrons le théorème, puis résolvons complètement les équations linéaires. Toute la suite repose sur deux résultats : une loi de vitesse qui varie en douceur admet une unique trajectoire par chaque point, et les parties réelles des valeurs propres d'une loi linéaire décident si son mouvement décroît. Les deux dernières sous-sections, consacrées à un système amorti qui croît avant de décroître ainsi qu'au pendule, peuvent être omises en première lecture.

<!--en:599e8650-->
## Champs vectoriels et flots

<!--en:2f9a9cca-->
### Décroissance, rotation et spirale

<!--en:8b01ff8c-->
Le mouvement le plus simple est la *décroissance*. La règle « se diriger vers zéro à une vitesse proportionnelle à la distance » s'écrit $\dot x=-x$, où le point désigne la dérivée par rapport au temps. Sa solution issue de $x(0)=x_0$ est

<!--en:a9000deb-->
comme le confirme une dérivation immédiate : $\dot x=-e^{-t}x_0=-x$. Chaque unité de temps multiplie la distance à l'origine par $e^{-1}\approx0.37$.

<!--en:667375d6-->
Vient ensuite la *rotation*. Dans le plan, prenons pour vitesse la position tournée d'un angle droit,

<!--en:f7768700-->
c'est-à-dire $\dot x_1=-x_2$ et $\dot x_2=x_1$. La vitesse est perpendiculaire à la position, puisque $\mathbf x^\top\mathbf K\mathbf x=-x_1x_2+x_2x_1=0$, de sorte que la norme de $\mathbf x$ ne change jamais :

<!--en:9ea145aa-->
Un point se déplace sur un cercle et, comme sa vitesse $\|\mathbf K\mathbf x\|$ égale son rayon $\|\mathbf x\|$, il tourne d'un radian par unité de temps : un tour complet prend $2\pi$.

<!--en:966ce3da-->
Ajouter la moitié de la décroissance à la rotation donne l'équation qui servira d'exemple fil conducteur dans cette section et les deux suivantes,

<!--en:2ec604b3-->
La partie rotationnelle ne modifie pas la norme et la partie d'amortissement la contracte : $\tfrac{d}{dt}\|\mathbf x\|^2=2\mathbf x^\top\mathbf A\mathbf x
=-\|\mathbf x\|^2$. On retrouve l'équation de décroissance, cette fois pour le carré de la norme, d'où $\|\mathbf x(t)\|^2=e^{-t}\|\mathbf x_0\|^2$ et $\|\mathbf x(t)\|=e^{-t/2}\|\mathbf x_0\|$. Un point perd sa norme au taux $\tfrac12$ tout en tournant à vitesse unité : il décrit une spirale vers l'origine (:numref:`fig_mdl-dyn-ode-field`). Les valeurs propres de $\mathbf A$ sont $-0.5\pm\mathrm i$. Leur partie réelle, $-\tfrac12$, fixe la décroissance et leur partie imaginaire, $\pm1$, la vitesse angulaire. Ce n'est pas un hasard : la :numref:`sec_mdl-linear-odes-stability` montre que toute équation linéaire de ce type est une somme de décroissances, de croissances et de rotations, une par valeur propre.

<!--en:f91522e7-->
![Une EDO vue comme champ de vitesses. Les flèches grises de la grille représentent le champ $\mathbf{f}(\mathbf{x})=\mathbf{A}\mathbf{x}$ avec $\mathbf{A}=\left(\begin{smallmatrix}-0.5&-1\\1&-0.5\end{smallmatrix}\right)$ et les valeurs propres $-0.5\pm\mathrm{i}$. Les deux courbes colorées sont des trajectoires : chacune épouse la flèche locale à chaque instant et spirale vers l'origine, unique point où le champ s'annule (un point fixe).](../img/mdl-dyn-ode-field.svg)

<!--en:8473b749-->
### Le problème à valeur initiale

<!--en:d8a01198-->
La plupart des lois du mouvement n'étant pas linéaires, il nous faut une écriture générale qui les englobe toutes. Le problème général associe une loi de vitesse et un point de départ :

<!--en:2370ac69-->
Ici $\mathbf x(t)\in\mathbb R^d$ désigne l'état. La fonction $\mathbf f:\mathbb R^d\times\mathbb R\to\mathbb R^d$ est un **champ vectoriel** : elle attache une flèche à chaque point et à chaque instant. Une **trajectoire** est un chemin dérivable dont la tangente coïncide à tout instant avec la flèche attachée à sa position courante.

<!--en:bc7cc0b4-->
Le vecteur $\mathbf x_0$ est la **valeur initiale**, et l':eqref:`eq_mdl-ode-ivp` s'appelle un **problème à valeur initiale** (ou problème de Cauchy). Lorsque $\mathbf f$ ne dépend pas de $t$, le système est **autonome** : les flèches demeurent fixes et seul l'état se déplace. La décroissance, la rotation et la spirale correspondent aux champs autonomes $\mathbf f(\mathbf x)=-\mathbf x$, $\mathbf K\mathbf x$ et $\mathbf A\mathbf x$. Une carte météorologique n'est pas autonome, puisque le vent évolue pendant que le ballon vole.

<!--en:b719a2ba-->
En intégrant les deux membres de $0$ à $t$ (:numref:`sec_mdl-integral_calculus`), nous obtenons la **forme intégrale** équivalente

<!--en:63fe6b33-->
La solution est le point de départ augmenté de la vitesse accumulée. Le chemin inconnu figurant des deux côtés, il s'agit toujours d'une équation et non d'une formule explicite, mais c'est sur elle que s'appuie la démonstration d'existence ci-dessous.

<!--en:35f1e2e1-->
### Existence et unicité

<!--en:a76ea117-->
Un problème à valeur initiale possède-t-il toujours une solution, et une seule ? Pas toujours. Considérons $\dot x=\sqrt{|x|}$ à partir de $x_0=0$. Le chemin constant $x\equiv0$ est solution. Il en va de même, pour tout temps d'attente $c\ge0$, de

<!--en:278b3773-->
puisque $\dot x_c=(t-c)/2=\sqrt{x_c}$ pour $t>c$. Une particule au repos peut quitter l'origine à n'importe quel instant. Les solutions s'ouvrent en éventail depuis l'axe, une par instant de départ (panneau (a) de la :numref:`fig_mdl-dyn-uniqueness-fan`), et nous appellerons cette figure l'*éventail*. Un modèle défini par ce champ n'attribuerait pas une sortie unique à son entrée. En cause : la pente de $\sqrt{|x|}$, non bornée en $0$, où un petit écart $x$ engendre la vitesse comparativement bien plus grande $\sqrt{|x|}$.

<!--en:f5768a72-->
![Deux champs non couverts par le théorème ci-dessous. (a) Solutions de $\dot{x} = \sqrt{|x|}$ passant par $x(0) = 0$ : la solution constante $x \equiv 0$ et une solution parabolique $x_c(t) = (t-c)^2/4$ pour chaque instant de départ $c$. La pente de $\sqrt{|x|}$ n'est pas bornée à l'origine, si bien qu'aucune constante n'y borne la vitesse de variation du champ (la condition de Lipschitz du théorème échoue) et la solution n'est pas unique. (b) Solutions de $\dot x = x^2$ issues de $x_0 = 2$, $1$ et $1/2$ (points). Ici, la pente du champ est bornée au voisinage de chaque point mais pas par une même constante pour tout $x$, et chaque solution, $x_0/(1 - x_0 t)$, n'existe que jusqu'à l'instant $t = 1/x_0$ (tirets), où elle atteint l'infini.](../img/mdl-dyn-uniqueness-fan.svg)

<!--en:9d595415-->
Pour un champ régulier, on peut construire une solution en itérant la forme intégrale de l':eqref:`eq_mdl-ode-integral-form` : proposer un chemin d'essai, relever les vitesses que le champ prescrit le long de celui-ci, les intégrer depuis le départ pour obtenir un nouveau chemin, puis recommencer. C'est l'**itération de Picard**. Pour $\dot x=x$ avec $x_0=1$, partons du chemin constant $\varphi_0\equiv1$ et posons $\varphi_{k+1}(t)=1+\int_0^t\varphi_k(s)\,ds$ :

<!--en:7e12dc24-->
Les itérés convergent vers la solution $e^t$. Ici, chaque itération ajoute un terme de Taylor de $e^t$ ; pour d'autres champs, les itérés ont une autre allure, mais ils convergent toujours pourvu que le champ ne varie pas trop brusquement d'un point à un autre. Le théorème donne un sens précis à « trop brusquement ».

<!--en:cb1256c8-->
**Théorème (Picard-Lindelöf).** *Soit $\mathbf{f}(\mathbf{x}, t)$ continue en $t$ et globalement lipschitzienne en $\mathbf{x}$ : il existe une constante $L$ telle que*

<!--en:62a8e952-->
*Alors le problème à valeur initiale de l':eqref:`eq_mdl-ode-ivp` admet une unique solution sur $[0, T]$, pour tout $\mathbf{x}_0$ et tout $T>0$* :cite:`Coddington.Levinson.1955`.

<!--en:46993648-->
C'est ce théorème qui autorise à définir un modèle par un champ vectoriel. La constante $L$ borne la rapidité avec laquelle les flèches peuvent varier d'un point à l'autre. La décroissance vérifie $L=1$, et un champ linéaire $\mathbf A\mathbf x$ vérifie $L=\|\mathbf A\|$, où la norme d'une matrice désigne, ici comme dans tout le reste de la section, sa norme spectrale : le plus grand facteur par lequel la matrice dilate un vecteur (:numref:`subsec_mdl-normal-matrices`). L'éventail illustre ce qui se produit lorsqu'aucune constante $L$ de ce type n'existe près de $0$. La démonstration établit que les itérés de Picard convergent, et qu'ils convergent vers l'unique solution.

<!--en:28dd6e72-->
**Démonstration.** Un chemin continu $\boldsymbol\varphi$ sur $[0,\delta]$ résout le problème si et seulement s'il est un point fixe de l'**opérateur de Picard**

<!--en:f0293896-->
Autrement dit, $P$ effectue un tour d'itération de Picard : il lit les vitesses le long d'un chemin candidat et les intègre depuis l'instant initial. (Toute solution vérifie la forme intégrale ; réciproquement, tout point fixe continu est dérivable d'après le théorème fondamental de l'analyse, avec la bonne dérivée et la bonne valeur initiale.)

<!--en:4055bcbd-->
L'étape non triviale consiste à faire passer la condition de Lipschitz sous l'intégrale. Pour deux chemins continus sur $[0,\delta]$, posons $d(\boldsymbol\varphi,\boldsymbol\psi)=\max_{t\le\delta}\|\boldsymbol\varphi(t)-\boldsymbol\psi(t)\|$. Alors, pour tout $t\le\delta$,

<!--en:d089a3c2-->
En choisissant $\delta=1/(2L)$, chaque application de $P$ divise par deux la distance entre deux chemins candidats.

<!--en:9df1fa46-->
Partons du chemin constant $\boldsymbol\varphi_0\equiv\mathbf x_0$ et posons $\boldsymbol\varphi_{k+1}=P\boldsymbol\varphi_k$. Deux itérés consécutifs diffèrent alors d'au plus $2^{-k}d(\boldsymbol\varphi_1,\boldsymbol\varphi_0)$, et ces écarts s'additionnent comme une série géométrique. Les itérés convergent donc pour la distance $d$, c'est-à-dire uniformément sur $[0,\delta]$, vers un chemin $\boldsymbol\varphi$. Nous admettons ici un résultat classique d'analyse : une limite uniforme de chemins continus est continue. Comme $d(P\boldsymbol\varphi_k,P\boldsymbol\varphi)\le\tfrac12d(\boldsymbol\varphi_k,\boldsymbol\varphi)\to0$, les chemins $P\boldsymbol\varphi_k=\boldsymbol\varphi_{k+1}$ convergent aussi bien vers $P\boldsymbol\varphi$ que vers $\boldsymbol\varphi$. Ainsi $\boldsymbol\varphi=P\boldsymbol\varphi$ : la limite est solution. Deux solutions $\boldsymbol\varphi,\boldsymbol\psi$ vérifieraient $d(\boldsymbol\varphi,\boldsymbol\psi)=d(P\boldsymbol\varphi,P\boldsymbol\psi)\le\tfrac12d(\boldsymbol\varphi,\boldsymbol\psi)$, donc elles coïncident.

<!--en:fc07dcde-->
Il suffit enfin de repartir en $t=\delta$ depuis $\boldsymbol\varphi(\delta)$. La longueur de pas $1/(2L)$ ne dépend pas de l'endroit où se trouve la solution, puisque $L$ est la même partout : $\lceil 2LT\rceil$ tronçons de cette longueur recouvrent donc $[0,T]$, avec une unique solution sur chacun d'eux. $\blacksquare$

<!--en:75ec1886-->
Le théorème exige une constante de Lipschitz et exige qu'elle vaille globalement, chacune de ces deux hypothèses écartant un mode de défaillance distinct. L'éventail montre ce qui advient sans borne de Lipschitz. Sans borne globale, la solution peut exploser en temps fini. Le champ $\dot x=x^2$ est lisse et se résout explicitement. Comme $\tfrac{d}{dt}(-1/x)=\dot x/x^2=1$, la quantité $-1/x$ croît à vitesse unité : $-1/x(t)=t-1/x_0$, et par conséquent

<!--en:d2b4e5c3-->
qui, issue d'une condition initiale $x_0>0$, atteint l'infini au temps fini $t=1/x_0$ (panneau (b) de la :numref:`fig_mdl-dyn-uniqueness-fan`). La dernière étape de la démonstration explique pourquoi le théorème ne couvre pas ce cas. Sur l'intervalle $|x|\le\rho$, le champ est lipschitzien de constante $L=2\rho$, puisque $|x^2-y^2|=|x+y|\,|x-y|$. La longueur de redémarrage $1/(2L)=1/(4\rho)$ rétrécit donc à mesure que la solution grandit, et la somme de ces pas peut rester finie. Un champ qui n'est lipschitzien que sur les parties bornées ne garantit l'existence d'une solution que sur un temps limité.

<!--en:0c163fe6-->
### L'application de flot

<!--en:7936817d-->
Un modèle génératif déplace tout un nuage de points initiaux d'un seul bloc : fixons donc désormais le champ et faisons varier le point de départ. Commençons par le cas simple d'un champ indépendant du temps ; le vent reviendra en fin de sous-section. Pour un champ autonome globalement lipschitzien, notons

<!--en:ab63f527-->
l'état à l'instant $t$ de l'unique trajectoire issue de $\mathbf x_0$. Cette **application de flot** $\Phi_t:\mathbb R^d\to\mathbb R^d$ fait avancer tout l'espace d'une durée $t$ le long des flèches.

<!--en:1d1c4ba7-->
Pour la décroissance, l'application de flot vaut $\Phi_t(x)=e^{-t}x$. Suivre le flot pendant $s$ puis pendant $t$ donne $\Phi_t(\Phi_s(x))=e^{-t}e^{-s}x=e^{-(t+s)}x=\Phi_{t+s}(x)$, et $\Phi_{-t}(x)=e^{t}x$ inverse $\Phi_t$. La même loi vaut pour tout champ autonome :

<!--en:c7637be7-->
La raison tient à ce que les flèches ne dépendent pas du temps : le chemin $\tau\mapsto\mathbf x(s+\tau)$ part de $\Phi_s(\mathbf x_0)$ et suit les mêmes flèches, de sorte que, par unicité, c'est la trajectoire issue de ce point. L'exemple de la décroissance suggère que la loi vaut également pour des temps négatifs. C'est bien le cas, car parcourir un champ à rebours revient à appliquer le même théorème à un second champ.

<!--en:f53277a2-->
**Corollaire (l'application de flot est une bijection).** *Soit $\mathbf f(\mathbf x)$ un champ autonome et globalement lipschitzien. Alors $\Phi_t$ est définie pour tout $t\in\mathbb R$, et chaque $\Phi_t$ est une bijection de $\mathbb R^d$ de réciproque $\Phi_{-t}$. Si au contraire $\mathbf f(\mathbf x,t)$ dépend du temps et vérifie les hypothèses du théorème, alors pour tout $T>0$ l'application qui envoie l'état à l'instant $0$ sur l'état à l'instant $T$ est une bijection de $\mathbb R^d$.*

<!--en:e3cd9d92-->
**Démonstration.** Le champ $\mathbf g(\mathbf y)=-\mathbf f(\mathbf y)$ est lipschitzien de même constante $L$. Un chemin $\mathbf x(t)$ résout $\dot{\mathbf x}=\mathbf f$ sur $[-T,0]$ si et seulement si $\mathbf y(s)=\mathbf x(-s)$ résout $\dot{\mathbf y}=\mathbf g$ sur $[0,T]$, puisque $\dot{\mathbf y}(s)=-\dot{\mathbf x}(-s)=-\mathbf f(\mathbf y(s))$. Le théorème appliqué à $\mathbf g$ fournit une unique solution en remontant le temps depuis tout point initial, si bien que $\Phi_t$ est définie pour tout réel $t$. La loi de composition de l':eqref:`eq_mdl-ode-flow-group`, dont la justification n'utilisait le signe ni de $s$ ni de $t$, donne alors $\Phi_{-t}\circ\Phi_t=\Phi_t\circ\Phi_{-t}=\Phi_0=\mathrm{id}$.

<!--en:94db6126-->
Ce renversement du temps n'exigeait pas que les flèches restent immobiles. Pour un champ dépendant du temps, passons le film à l'envers depuis l'instant $T$ : un chemin $\mathbf x(t)$ résout $\dot{\mathbf x}=\mathbf f(\mathbf x,t)$ sur $[0,T]$ si et seulement si $\mathbf y(s)=\mathbf x(T-s)$ résout $\dot{\mathbf y}=\mathbf g(\mathbf y,s)$ avec $\mathbf g(\mathbf y,s)=-\mathbf f(\mathbf y,T-s)$. Ce champ $\mathbf g$ est encore continu en temps et lipschitzien de même constante $L$, de sorte que, par le théorème, un unique chemin renversé part de chaque point $\mathbf z$. Lu dans le sens direct, c'est l'unique trajectoire qui aboutit en $\mathbf z$ à l'instant $T$ : tout état final provient d'un unique état initial. $\blacksquare$

<!--en:c26b9f7b-->
Un champ variable dans le temps ne perd la loi de l':eqref:`eq_mdl-ode-flow-group` que sous cette forme à un seul indice. Une heure de vent à partir de midi et une heure à partir de minuit définissent deux applications distinctes : l'application dépend de l'instant de départ autant que de la durée. Notons $\Phi_{s\to t}(\mathbf x)$ l'état à l'instant $t$ de la trajectoire passant par $\mathbf x$ à l'instant $s$. Aller de $s$ à $r$, puis de $r$ à $t$, revient à aller directement de $s$ à $t$, par le même argument d'unicité que précédemment :

<!--en:1e330f49-->
Les trois instants peuvent se succéder dans n'importe quel ordre, de sorte que $\Phi_{t\to s}$ est la réciproque de $\Phi_{s\to t}$. Pour un champ autonome, $\Phi_{s\to t}=\Phi_{t-s}$, et l':eqref:`eq_mdl-ode-two-time-flow` redonne l'ancienne loi. Nous conservons la notation abrégée $\Phi_t$ pour $\Phi_{0\to t}$ même lorsque le champ dépend du temps. Cette loi à deux instants n'a rien d'une simple formalité : les échantillonneurs en peu de pas de la :numref:`sec_diffusion-few-step` entraînent un réseau à imiter directement $\Phi_{s\to t}$, et certains font de cette loi leur signal d'entraînement lui-même : deux courts sauts du réseau doivent recomposer son grand saut.

<!--en:d7a7c3a9-->
Une conséquence immédiate est que deux trajectoires distinctes ne passent jamais au même point au même instant : lu à rebours depuis une telle rencontre, le théorème n'autorise qu'un seul chemin. Pour un vent lipschitzien, cela répond aux trois premières questions de l'ouverture : la trajectoire du ballon est déterminée, deux ballons lâchés ensemble restent ensemble, et repasser la carte météorologique à l'envers révèle où ils se trouvaient une heure plus tôt.

<!--en:bcd2fcda-->
Une application inversible allant du bruit vers les données et dont on sait calculer la réciproque est exactement ce que requiert un flot génératif, et les champs définis par de nombreux réseaux de neurones remplissent ces conditions. Un champ construit à partir d'applications linéaires et d'activations lipschitziennes, tel que $\mathbf f(\mathbf x)=\mathbf W_2\tanh(\mathbf W_1\mathbf x+\mathbf b_1)+\mathbf b_2$, est globalement lipschitzien, de constante $L$ au plus égale au produit des normes des matrices de poids et des constantes de Lipschitz des activations ($\|\mathbf W_2\|\,\|\mathbf W_1\|$ ici). Le modèle de la :numref:`sec_mdl-neural-odes-cnf`, dont le champ peut également dépendre du temps, est donc bien posé, et d'après le corollaire son application de l'entrée vers la sortie est une bijection.

<!--en:446f45d2-->
## EDO linéaires et stabilité

<!--en:2595a71a-->
La dernière question posée en ouverture, savoir où aboutit le mouvement, reçoit une réponse complète pour une famille entière d'équations. Les champs linéaires se résolvent sous forme explicite, et ils décrivent la plupart des autres champs au voisinage d'un point où le champ s'annule.

<!--en:7281cc67-->
### L'exponentielle matricielle

<!--en:345cfc3f-->
L'équation scalaire $\dot x=ax$ a pour solution $x(t)=e^{at}x_0$. Pour un système linéaire

<!--en:ae3221f4-->
nous cherchons une solution de même forme avec une matrice en exposant. Pour toute matrice carrée $\mathbf C$, on définit l'**exponentielle matricielle** par la série entière même qui définit $e^z$ :

<!--en:1b352714-->
Cette série converge pour toute matrice. Dilater par une première matrice puis par une seconde dilate d'au plus le produit des deux facteurs, $\|\mathbf C\mathbf D\|\le\|\mathbf C\|\,\|\mathbf D\|$, d'où $\|\mathbf C^k\| \le \|\mathbf C\|^k$ : terme à terme, la série est dominée par la série scalaire de $e^{\|\mathbf C\|}$, qui converge.

<!--en:43a6e932-->
**Proposition (l'exponentielle matricielle résout les EDO linéaires).** *$\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}_0$ est l'unique solution de $\dot{\mathbf{x}} = \mathbf A\mathbf{x}$, $\mathbf{x}(0) = \mathbf{x}_0$.*

<!--en:ee7a9e8c-->
**Démonstration.** Dérivons terme à terme la série de l':eqref:`eq_mdl-ode-matrix-exp-series` évaluée en $\mathbf C = \mathbf At$ (opération légitime : sur tout intervalle borné en $t$, la série dérivée converge encore uniformément par la même domination) :

<!--en:9e9b1908-->
Ainsi $\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}_0$ vérifie l'EDO, et en $t = 0$ la série se réduit à $\mathbf I$, de sorte que $\mathbf{x}(0) = \mathbf{x}_0$. L'unicité résulte du théorème de Picard-Lindelöf : le champ $\mathbf{x} \mapsto \mathbf A\mathbf{x}$ est lipschitzien de constante $L = \|\mathbf A\|$. $\blacksquare$

<!--en:bc952285-->
Une série infinie de puissances de matrices n'est pas encore une formule directement lisible. La décomposition spectrale la transforme en $d$ exponentielles scalaires. Rappelons, d'après la :numref:`sec_mdl-eigendecompositions`, que si $\mathbf A$ possède $d$ vecteurs propres linéairement indépendants $\mathbf v_j$, $\mathbf A\mathbf v_j=\lambda_j\mathbf v_j$, alors en posant $\mathbf V=(\mathbf v_1,\ldots,\mathbf v_d)$ et $\boldsymbol\Lambda=\mathrm{diag}(\lambda_1,\ldots,\lambda_d)$, nous avons $\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$.

<!--en:e4f797a5-->
Les puissances se télescopent alors, $(\mathbf At)^k = \mathbf V (\boldsymbol\Lambda t)^k \mathbf V^{-1}$, car chaque produit adjacent $\mathbf V^{-1} \mathbf V$ se simplifie, et la sommation de la série de l':eqref:`eq_mdl-ode-matrix-exp-series` donne

<!--en:77e474f4-->
La section sur les valeurs propres avait cité cette formule en nous laissant le soin de l'établir. Elle exprime que le système se découple. Décomposons l'état initial dans la base propre, $\mathbf{x}_0 = \sum_j c_j \mathbf{v}_j$ ; alors

<!--en:bd858bd3-->
Suivant chaque direction propre, le système se réduit à l'équation scalaire $\dot{x} = \lambda_j x$, qui évolue indépendamment des autres. Chaque terme $c_je^{\lambda_jt}\mathbf v_j$ est appelé un **mode** du système.

<!--en:dbce9cfe-->
Pour la spirale, nous pouvons faire mieux que la formule générale. Sa matrice est une somme, $\mathbf A=-\tfrac12\mathbf I+\mathbf K$, et nous aimerions scinder l'exponentielle comme $e^{p+q}=e^pe^q$ se scinde pour des scalaires. Pour des matrices, la règle $e^{\mathbf P+\mathbf Q}=e^{\mathbf P}e^{\mathbf Q}$ est valide dès que $\mathbf P\mathbf Q=\mathbf Q\mathbf P$, car $(\mathbf P+\mathbf Q)^k$ se développe alors par la formule du binôme comme pour des nombres. La matrice identité commutant avec toute matrice, il vient $e^{\mathbf At}=e^{-t/2}e^{\mathbf Kt}$. Comme $\mathbf K^2=-\mathbf I$, les puissances de $\mathbf K$ parcourent cycliquement $\mathbf I,\mathbf K,-\mathbf I,-\mathbf K$, et la série de $e^{\mathbf Kt}$ se sépare en termes pairs et impairs, qui redonnent les séries de $\cos t$ et de $\sin t$ :

<!--en:df743f23-->
Le flot contracte d'un facteur $e^{-t/2}$ et tourne de $t$ radians, exactement comme nous l'avions déduit du champ lui-même. Depuis $\mathbf x_0=(2,0)$, l'état en $t=2$ vaut $e^{-1}(2\cos2,\,2\sin2)=(-0.306,\,0.669)$, de norme $2e^{-1}=0.736$. Pour cette matrice $\mathbf A$, les vecteurs propres et les valeurs propres $-0.5\pm\mathrm i$ sont complexes, mais le produit $\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$ est bien réel.

<!--en:bea92a39-->
Un mot de prudence : lorsque les deux matrices ne commutent pas, cette factorisation tombe en défaut. Pour $\mathbf P=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ et $\mathbf Q=\mathbf P^\top$, dont les carrés sont tous deux nuls, on obtient $e^{\mathbf P}e^{\mathbf Q}=(\mathbf I+\mathbf P)(\mathbf I+\mathbf Q)
=\left(\begin{smallmatrix}2&1\\1&1\end{smallmatrix}\right)$, alors que $e^{\mathbf P+\mathbf Q}$ porte $\cosh1\approx1.54$ sur ses deux coefficients diagonaux.

<!--en:0efa22f7-->
Il existe une troisième voie vers $e^{\mathbf At}$, qui n'utilise ni série entière ni vecteurs propres : la limite des intérêts composés $(\mathbf I+t\mathbf A/n)^n$ lorsque $n\to\infty$. Chaque facteur déplace l'état le long du champ pendant la courte durée $t/n$. À quelle vitesse cette limite est-elle atteinte ? Dans la base propre, le produit s'écrit $\mathbf V\,\mathrm{diag}\bigl((1+\lambda_jt/n)^n\bigr)\mathbf V^{-1}$ ; il suffit donc d'examiner une seule valeur propre. Comme $\log(1+z)=z-z^2/2+\cdots$,

<!--en:cfd8262b-->
si bien que chaque $(1+\lambda_jt/n)^n$ tend vers $e^{\lambda_jt}$ et s'en écarte d'une fraction $|\lambda_jt|^2/(2n)$ de son module. Pour la spirale en $t=2$, cette fraction vaut $2.5/n$ pour les deux valeurs propres, et $|e^{\lambda t}|=e^{-1}$, ce qui prédit une erreur d'environ $0.9/n$. La cellule calcule $e^{\mathbf At}$ par décomposition spectrale et y compare la formule de capitalisation pour trois valeurs de $n$.

<!--en:8fe34dd5-->
L'état $(-0.3062,\,0.6690)$ et sa norme $0.735759$ concordent avec les valeurs calculées à la main. La capitalisation converge au rythme prédit et pas plus vite : le plus grand coefficient de son erreur, multiplié par $n$, demeure égal à $0.90$ de $n=2^{10}$ jusqu'à $n=2^{24}$. Ce sont des intérêts composés à taux matriciel : la formule définit fort bien l'exponentielle, mais la calcule fort mal. Après près de dix-sept millions de périodes de capitalisation, l'erreur vaut encore $5\times10^{-8}$.

<!--en:306500e0-->
### Stabilité par les valeurs propres

<!--en:0aca417e-->
La forme découplée indique d'un seul coup d'œil si un système linéaire revient à l'équilibre. Écrivons chaque valeur propre $\lambda_j = a_j + \mathrm i\, b_j$. Son mode a pour module $|e^{\lambda_j t}| = e^{a_j t}$, puisque $e^{\mathrm i b_jt}=\cos b_jt+\mathrm i\sin b_jt$ est de module un. La partie réelle règle la croissance ou la décroissance ; la partie imaginaire règle la rotation. Pour une matrice diagonalisable $\mathbf A$, cela conduit à la classification suivante.

<!--en:d3a7b15d-->
* Si $\operatorname{Re}\lambda_j < 0$ pour tout $j$, chaque mode décroît et $\mathbf{x}(t) \to \mathbf{0}$ depuis tout point initial : l'origine est **asymptotiquement stable**. Le mode le plus lent fixe le taux de décroissance $-\max_j \operatorname{Re}\lambda_j$.

<!--en:99178dfa-->
* Si $\operatorname{Re}\lambda_j > 0$ pour au moins un indice $j$, ce mode croît exponentiellement et tout état initial ayant une composante suivant $\mathbf v_j$ s'échappe : l'origine est **instable**.

<!--en:97cb202f-->
* Entre les deux, un mode vérifiant $\operatorname{Re}\lambda_j=0$ ne croît ni ne décroît : il reste immobile ou tourne indéfiniment, à l'image de la rotation pure.

<!--en:a85812f1-->
Une paire complexe conjuguée $a\pm\mathrm ib$ redonne la spirale à des taux généraux : une rotation de vitesse angulaire $b$ qui décroît ou croît selon le signe de $a$. Pour le voir, écrivons le vecteur propre associé à $\lambda=a+\mathrm ib$ sous la forme $\mathbf v=\mathbf p+\mathrm i\mathbf q$ avec $\mathbf p,\mathbf q$ réels (linéairement indépendants puisque $b\ne0$). Les parties réelle et imaginaire de $\mathbf A\mathbf v=(a+\mathrm ib)\mathbf v$ sont

<!--en:577c02aa-->
Ainsi $\mathbf A$ laisse stable le plan engendré par $\mathbf p$ et $\mathbf q$, et dans la base $(\mathbf q,\mathbf p)$ sa matrice s'écrit $a\mathbf I+b\mathbf K$. Le calcul effectué pour la spirale donne alors

<!--en:bf71c9cc-->
soit une homothétie de rapport $e^{at}$ composée avec une rotation d'angle $bt$. Ce même bloc, itéré en temps discret au lieu d'être suivi en temps continu, apparaît dans la :numref:`subsec_mdl-complex-rotation`.

<!--en:89cabb74-->
En dimension deux, cela conduit à six portraits types, et la :numref:`fig_mdl-dyn-phase-portraits` trace un champ de chaque espèce. Avec des valeurs propres réelles, l'origine est un **nœud stable** (toutes deux strictement négatives), un **nœud instable** (toutes deux strictement positives) ou un **point selle** (une de chaque signe). Avec une paire complexe conjuguée, c'est un **foyer stable** (ou spirale stable), un **foyer instable** (spirale instable) ou, lorsque la partie réelle est nulle, un **centre**. (Le cas d'une valeur propre nulle est écarté : il produit toute une droite de points au repos.) La spirale stable est notre exemple fil conducteur.

<!--en:e6d676d3-->
![Six systèmes linéaires plans. Rangée du haut, valeurs propres réelles : un nœud stable (toutes deux strictement négatives), un nœud instable (toutes deux strictement positives) et un point selle (signes opposés), avec les directions propres en tirets ; les trajectoires y entrent ou en sortent tangentiellement. Rangée du bas, paire complexe conjuguée $a\pm\mathrm{i}b$ : une spirale stable ($a<0$), une spirale instable ($a>0$) et un centre ($a=0$, orbites fermées).](../img/mdl-dyn-phase-portraits.svg)

<!--en:7f1b4832-->
Lors de l'entraînement, c'est surtout la rangée du haut que nous rencontrons. La descente de gradient en temps continu sur une perte quadratique $\tfrac12\mathbf x^\top\mathbf H\mathbf x$ correspond au champ linéaire $\dot{\mathbf x}=-\mathbf H\mathbf x$, et une matrice symétrique $\mathbf H$ n'a que des valeurs propres réelles, de sorte qu'une telle perte ne produit que des nœuds et des points selles. Une rotation exige un champ qui ne dérive pas d'un gradient, comme les deux joueurs du plus petit GAN, qui tournent autour de leur équilibre selon un centre (:numref:`sec_gan_convergence`).

<!--en:cf9a38ab-->
Lorsque $\mathbf A$ possède trop peu de vecteurs propres pour être diagonalisable, les modes acquièrent des facteurs polynomiaux $t^ke^{\lambda t}$. Ceux-ci ne modifient le verdict de stabilité que pour des valeurs propres situées sur l'axe imaginaire, et l'exercice :exref:`ex_mdl-odes-solvers-repeated-eigenvalue` traite le plus petit cas.

<!--en:abbd8d90-->
### Systèmes linéaires avec entrée

<!--en:5d616bcb-->
Jusqu'ici, rien ne poussait le système depuis l'extérieur. L'état d'un modèle à espace d'états qui lit une séquence (:numref:`sec_ssm`) obéit à une équation linéaire forcée par une entrée $\mathbf u(t)$, injectée dans l'état par une matrice $\mathbf B$ :

<!--en:f5cf7235-->
L'exponentielle matricielle résout également cette équation, et une simple observation livre la formule. En l'absence d'entrée, la quantité $e^{-\mathbf At}\mathbf x(t)$ demeure immobile en $\mathbf x_0$ : c'est l'état ramené à l'instant $0$ le long du mouvement libre. En présence d'une entrée, elle ne se déplace qu'au rythme imprimé par celle-ci. En effet, comme $\tfrac{d}{dt}e^{-\mathbf At}=-e^{-\mathbf At}\mathbf A$, la règle de dérivation d'un produit donne $\tfrac{d}{dt}\bigl(e^{-\mathbf At}\mathbf x\bigr)
=e^{-\mathbf At}(\dot{\mathbf x}-\mathbf A\mathbf x)
=e^{-\mathbf At}\mathbf B\mathbf u$, dont le membre de droite ne contient plus $\mathbf x$. En intégrant de $0$ à $t$ puis en multipliant par $e^{\mathbf At}$, on obtient

<!--en:31f4da8a-->
C'est la formule de **variation des constantes**, ainsi nommée parce qu'on a laissé varier au cours du temps la constante $\mathbf x_0$ de la solution libre $e^{\mathbf At}\mathbf x_0$. L'état courant est la somme de l'état initial amorti et de toutes les entrées passées, chacune amortie sur la durée écoulée depuis son arrivée.

<!--en:cfb77810-->
Un modèle séquentiel reçoit son entrée à raison d'un échantillon par pas, et non à chaque instant. Découpons donc le temps en pas de longueur $h$, d'instants de grille $t_n=nh$ et d'états $\mathbf x_n=\mathbf x(t_n)$, et supposons l'entrée constante sur chaque pas : $\mathbf u(s)=\mathbf u_n$ pour $s\in[t_n,t_n+h)$. C'est ce qu'on appelle un *bloqueur d'ordre zéro*. Appliquons l':eqref:`eq_mdl-ode-variation-of-constants` sur un pas partant de $\mathbf x_n$ à l'instant $t_n$. Le vecteur constant $\mathbf u_n$ sort de l'intégrale et, en posant $\tau=t_{n+1}-s$, il reste $\int_0^he^{\mathbf A\tau}d\tau$, la même matrice à chaque pas. Les états sur la grille vérifient par conséquent une récurrence linéaire exacte, sans la moindre approximation :

<!--en:c336ec23-->
où la dernière expression suppose $\mathbf A$ inversible. En dimension un, ces coefficients valent $\bar a=e^{h\lambda}$ et $\bar b=(e^{h\lambda}-1)\,b/\lambda$ : ce sont précisément ceux sur lesquels reposent les modèles à espace d'états de la :numref:`subsec_zoh` (où le pas est noté $\Delta$ et l'état $h$).

<!--en:52c33c5b-->
Le point essentiel à retenir est que $|e^{h\lambda}|=e^{h\operatorname{Re}\lambda}<1$ pour tout pas $h>0$ dès lors que $\operatorname{Re}\lambda<0$ : la récurrence exacte est stable dès que l'équation continue l'est. Comparons-la au facteur $1+h\lambda$ d'une période d'intérêts composés, qui suit le champ pendant une durée $h$ sans le réévaluer. Sur $\dot x=-50x$ avec $h=0.05$, le facteur exact vaut $e^{-2.5}=0.08$, tandis que $1+h\lambda=-1.5$ inverse le signe de l'état et l'amplifie. Avancer ainsi le long du champ n'est autre que la méthode d'Euler, et la :numref:`sec_mdl-euler-runge-kutta` montre ce que ce facteur $-1.5$ inflige à un entraînement.

<!--en:099e5971-->
La récurrence n'est exacte que tant que l'entrée demeure constante sur chaque pas, alors qu'un modèle séquentiel lit des échantillons d'un signal qui évolue entre deux mesures. Que coûte alors cette approximation de maintien ? La cellule exécute la récurrence scalaire sur $\dot x=\lambda x+\sin t$ de $x(0)=1$ jusqu'à $T=2$, en figeant l'entrée à sa valeur au début de chaque pas, et compare le résultat à la solution analytique exacte. Elle le fait pour un taux lent $\lambda=-1$ et un taux rapide $\lambda=-50$, en affichant $1+h\lambda$ en regard du facteur exact $e^{h\lambda}$.

<!--en:7c3dea74-->
La récurrence elle-même ne fait aucune approximation : toute l'erreur provient du bloqueur, qui fait comme si le sinus restait immobile pendant chaque pas. Cette erreur diminue à peu près proportionnellement au pas : pour $\lambda=-1$, elle vaut $0.068$, $0.0097$ et $0.0018$ en $h=0.5$, $0.1$ et $0.02$. La ligne instructive est celle de $\lambda=-50$ avec $h=0.5$, un pas vingt-cinq fois plus long que le temps d'oubli $1/|\lambda|$ de l'état. Le facteur exact y vaut $1.4\times10^{-11}$ et l'erreur n'est que de $0.0016$, là où le facteur $1+h\lambda=-24$ aurait fait exploser l'état. Les modèles de la :numref:`subsec_zoh` reposent sur ce constat : tant que les taux restent strictement négatifs, aucune taille de pas choisie par l'entraînement ne peut faire diverger la récurrence.

<!--en:dd19c715-->
### Croissance transitoire

<!--en:30c707b9-->
Une réserve importante doit encore nuancer le verdict fondé sur les valeurs propres. Lorsque tous les modes décroissent, l'état tend bien vers zéro, mais sa norme $\|\mathbf x(t)\|$ n'est pas tenue de décroître de façon monotone en chemin. Une matrice triangulaire suffit à le montrer :

<!--en:9bc15eb9-->
dont les valeurs propres $-1$ et $-2$ sont toutes deux strictement négatives. La seconde ligne ne fait intervenir que $x_2$, d'où $x_2(t)=e^{-2t}$. La première ligne s'écrit alors $\dot x_1=-x_1+10e^{-2t}$, une équation d'amortissement forcée par une entrée, et l':eqref:`eq_mdl-ode-variation-of-constants` donne

<!--en:e086a4b3-->
La première coordonnée part de $0$ et croît jusqu'à l'annulation de sa dérivée $10(2e^{-2t}-e^{-t})$, atteinte pour $e^{-t}=\tfrac12$. À cet instant $t=\log2\approx0.69$, elle vaut $10(\tfrac12-\tfrac14)=2.5$ tandis que $x_2=\tfrac14$, si bien qu'un état parti avec une norme égale à $1$ atteint une norme de $\sqrt{2.5^2+0.25^2}\approx2.51$. Ensuite seulement $x_1$ décroît, asymptotiquement comme $10e^{-t}$, au rythme du mode le plus lent (:numref:`fig_mdl-dyn-nonnormal-transient`).

<!--en:d21267ac-->
![La norme $\|\mathbf x(t)\|$ de l'état du système triangulaire, issu de $\mathbf x_0=(0,1)$, en échelle logarithmique. Elle monte jusqu'à $2.51$ en $t=\log 2$ avant de décroître comme $10e^{-t}$. En tirets : $\|e^{\boldsymbol\Lambda t}\|_2=e^{-t}$ pour $\boldsymbol\Lambda=\mathrm{diag}(-1,-2)$, plus grande norme qu'un état initial unitaire puisse avoir à l'instant $t$ sous la matrice diagonale de mêmes valeurs propres. Les deux courbes finissent avec la même pente, seule grandeur déterminée par les valeurs propres.](../img/mdl-dyn-nonnormal-transient.svg)

<!--en:c485631a-->
L'explication est celle de la :numref:`subsec_mdl-transient-growth`, qui traite en détail l'analogue en temps discret : les vecteurs propres $\mathbf v_1=(1,0)$ et $\mathbf v_2=(0.995,\,-0.0995)$ engendrent des droites séparées de seulement $5.7^\circ$, de sorte que le petit vecteur $\mathbf x_0=10.0\,\mathbf v_1-10.05\,\mathbf v_2$ s'obtient comme différence de deux grands vecteurs. Ceux-ci décroissant à des vitesses différentes, leur compensation cesse avant qu'ils ne se soient tous deux éteints. Les valeurs propres gouvernent le taux asymptotique de décroissance, et non l'ampleur du régime transitoire. Il vaut la peine de s'en souvenir devant une courbe d'entraînement : une exécution avec momentum qui converge peut croître pendant ses tout premiers pas (exercice :exref:`ex_mdl-odes-solvers-transient-growth`).

<!--en:ae06ad0c-->
### Linéarisation aux points fixes

<!--en:4fd8dcc1-->
Peu de champs non linéaires se résolvent sous forme close, mais au voisinage d'un point où le champ s'annule, ils se comportent comme un champ linéaire. Un **point fixe** d'un champ autonome est un état $\mathbf x^\star$ vérifiant $\mathbf f(\mathbf x^\star)=\mathbf 0$ : une particule placée en ce point n'en bouge jamais. Pour un champ continûment différentiable $\mathbf f$ et un petit écart $\boldsymbol\delta(t)=\mathbf x(t)-\mathbf x^\star$, la formule de Taylor (:numref:`sec_mdl-multivariable_calculus`) donne

<!--en:a98974d9-->
Au voisinage du point fixe, le champ coïncide avec le champ linéaire défini par sa jacobienne $\mathbf J$, à un reste près qui s'annule plus vite que l'écart. Peut-on négliger ce reste ? Dans la plupart des cas, oui. Un point fixe est dit **hyperbolique** si aucune valeur propre de $\mathbf J$ n'a une partie réelle nulle. Pour un point fixe hyperbolique, le théorème de Hartman-Grobman :cite:`Hartman.1960,Grobman.1959`, que nous citons sans démonstration, affirme qu'au voisinage de $\mathbf x^\star$ les trajectoires du champ non linéaire s'identifient à celles de $\dot{\boldsymbol\delta}=\mathbf J\boldsymbol\delta$, à un changement continu de coordonnées près. Les valeurs propres de la jacobienne décident alors de la stabilité locale selon la classification établie plus haut.

<!--en:0dff507b-->
Pour la descente de gradient en temps continu, $\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$, c'est un énoncé familier formulé en termes nouveaux. Les points fixes sont les points critiques de la perte, et la jacobienne vaut $-\mathbf H$, l'opposée de la hessienne. Un minimum présentant une courbure strictement positive dans toutes les directions est donc un nœud stable, et un point selle de la perte est un point selle du flot.

<!--en:e3d2063f-->
Le pendule amorti est le seul champ non linéaire que nous détaillons. Dans des unités de temps choisies pour que le rapport $g/\ell$ de la pesanteur à la longueur vaille un, son angle $\phi$ mesuré depuis la verticale basse vérifie $\ddot\phi=-\sin\phi-c\dot\phi$, avec un coefficient d'amortissement $c\ge0$. En introduisant la vitesse angulaire $\omega=\dot\phi$, il devient un système du premier ordre, écrit ci-dessous avec sa jacobienne :

<!--en:24a31142-->
Les points fixes vérifient $\omega=0$ et $\sin\phi=0$ : le pendule pendant au repos en $\phi=0$ et en équilibre inversé au sommet en $\phi=\pi$.

<!--en:60785559-->
* Au point bas, $\mathbf J$ a pour polynôme caractéristique $\lambda^2+c\lambda+1$, de racines $\lambda=-c/2\pm\mathrm i\sqrt{1-c^2/4}$ pour $c<2$. En $c=0.5$, elles valent $-0.25\pm0.97\,\mathrm i$, soit une spirale stable. C'est l'oscillation amortie d'un pendule lâché hors de sa verticale : il oscille avec une période d'environ $2\pi/0.97$ tandis que son amplitude décroît comme $e^{-t/4}$.

<!--en:cc525fe9-->
* Au sommet, le polynôme caractéristique est $\lambda^2+c\lambda-1$, dont les racines $(-c\pm\sqrt{c^2+4})/2$ ont pour produit $-1$ : l'une est donc strictement positive et l'autre strictement négative quel que soit $c$. En $c=0.5$, elles valent $0.78$ et $-1.28$ : c'est un point selle. Seules les conditions initiales situées sur une courbe particulière convergent vers le sommet : elles correspondent au pendule lancé vers le haut avec exactement la vitesse voulue pour s'immobiliser à la verticale, tel un crayon en équilibre sur sa pointe.

<!--en:366728f2-->
Ce même calcul d'une jacobienne et de ses valeurs propres classifie les points fixes de tout champ régulier, à une exception près. Lorsqu'aucune valeur propre n'a une partie réelle strictement positive mais que l'une d'elles se trouve sur l'axe imaginaire, la linéarisation ne tranche pas la stabilité. Les champs $\dot x=-x^3$ et $\dot x=x^3$ ont tous deux une jacobienne égale à $0$ à l'origine : pourtant le premier est stable, avec $x(t)=x_0/\sqrt{1+2x_0^2t}\to0$, tandis que le second s'échappe à l'infini en $t=1/(2x_0^2)$.

<!--en:c4e36fcf-->
Nous n'avons pu départager ces deux champs que parce que nous savions les résoudre. L'idée de Lyapunov, formulée en 1892, tranche de tels cas sans résoudre l'équation : trouver une grandeur que le mouvement ne peut que faire décroître. Une **fonction de Lyapunov** pour un point fixe $\mathbf x^\star$ est une fonction continûment différentiable $V$ de l'état telle que $V(\mathbf x^\star)=0$ et $V(\mathbf x)>0$ en tout autre point voisin, et dont la valeur ne croît le long d'aucune trajectoire :

<!--en:876dacfc-->
L'expression centrale résulte de la dérivation composée et n'exige de connaître que le champ, sans calculer aucune trajectoire. Un état parti d'une région où $V$ est petite ne peut jamais gagner un endroit où $V$ est plus grande, et demeure donc près de $\mathbf x^\star$ : le point fixe est stable. Si l'inégalité est stricte hors de $\mathbf x^\star$, les états voisins convergent vers lui. Pour nos deux champs cubiques, prenons $V(x)=x^2$, de dérivée temporelle $2x\dot x$. Sous $\dot x=-x^3$, celle-ci vaut $-2x^4$ et l'origine est stable ; sous $\dot x=x^3$, elle vaut $+2x^4$ : $x^2$ croît alors le long de toute trajectoire non nulle et l'origine est instable.

<!--en:6b03b1f3-->
En réalité, nous avions déjà employé cette idée. Pour la spirale, le carré de la norme $V=\|\mathbf x\|^2$ vérifiait $\dot V=-V$. Pour la descente de gradient en temps continu, la perte mesurée à partir de sa valeur en un minimum isolé constitue une fonction de Lyapunov au voisinage de ce minimum, puisque $\tfrac{d}{dt}\mathcal L=\nabla\mathcal L^\top\dot{\mathbf x}=-\|\nabla\mathcal L\|^2$ (exercice :exref:`ex_mdl-odes-solvers-gradient-flow-orbits`). De même, le pendule possède son énergie mécanique $E=\tfrac12\omega^2+1-\cos\phi$, somme de l'énergie cinétique et de l'énergie potentielle, nulle au point bas et qui varie au taux

<!--en:7ad57f3f-->
L'amortissement ne peut que dissiper de l'énergie. Cela reste vrai pour des oscillations d'amplitude quelconque, loin du point bas où la jacobienne ne dit plus rien. L'inégalité n'est pas stricte, car l'énergie marque un palier instantané à chaque point de rebroussement où $\omega=0$. Établir que le pendule amorti finit néanmoins par s'immobiliser demande un argument supplémentaire, que nous omettons. La jacobienne s'accompagne d'une recette systématique, contrairement à la fonction de Lyapunov : il faut la deviner, et une énergie ou une fonction de perte constituent le premier essai naturel.

<!--en:2f244db9-->
Jusqu'ici, une formule analytique a fait tout le travail. Pour un champ défini par un réseau de neurones, aucune formule n'existe, et un ordinateur ne peut procéder que par pas : lire la flèche, avancer un peu, puis la relire. Jusqu'où de tels pas s'écartent-ils de la trajectoire qu'ils imitent, et peuvent-ils échouer là où l'équation continue est parfaitement stable ?

<!--en:30ac03ff-->
## Résumé

<!--en:6323980f-->
Une équation différentielle ordinaire prescrit une vitesse en tout point, et la première question est de savoir si cela suffit à déterminer un mouvement. Lorsque le champ est globalement lipschitzien, la réponse est affirmative : une unique trajectoire passe par chaque point, vers l'avant comme vers l'arrière en temps, de sorte que l'application de flot est une bijection et qu'un modèle peut être défini par un champ vectoriel. Les systèmes linéaires sont résolus par $e^{\mathbf At}=\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$ : les parties réelles des valeurs propres gouvernent la décroissance et leurs parties imaginaires la rotation. Une entrée maintenue constante sur chaque pas transforme l'équation en une récurrence exacte, stable à toute taille du pas dès que l'équation continue est stable. Les valeurs propres donnent le taux de décroissance asymptotique mais non l'ampleur du régime transitoire, et en tout point fixe hyperbolique elles classifient localement un champ non linéaire via sa jacobienne. Là où la jacobienne ne tranche pas, ou lorsque l'écart est grand, une fonction de Lyapunov prend le relais : une grandeur telle qu'une énergie ou une perte qu'aucune trajectoire ne peut faire croître. Rien de tout cela ne calcule toutefois une trajectoire lorsqu'aucune formule analytique n'existe.

<!--en:2294243a-->
## Exercices

<!--en:9dc8c524-->
1. **Un exposant, deux défaillances.** Considérez $\dot x=|x|^\alpha$ pour $\alpha>0$.
    1. Pour $0<\alpha<1$, déterminez toutes les solutions vérifiant $x(0)=0$ et vérifiez que $\alpha=\tfrac12$ redonne l'éventail de la :numref:`fig_mdl-dyn-uniqueness-fan`. Quelle hypothèse du théorème de Picard-Lindelöf tombe en défaut, et en quel point ?
    1. Pour $\alpha=1$, le théorème s'applique. Que vaut $L$, et quelle est la solution issue de $x(0)=0$ ?
    1. Pour $\alpha>1$ et $x_0>0$, résolvez l'équation comme le texte a résolu $\dot x=x^2$ (en dérivant $x^{1-\alpha}$) et trouvez l'instant auquel la solution atteint l'infini. Quelle hypothèse fait défaut cette fois ? Montrez que la solution issue de $x(0)=0$ n'en est pas moins unique. (Deux solutions demeurent toutes deux dans $|x|\le1$ pendant un court intervalle de temps, sur lequel le champ est lipschitzien de constante $\alpha$ ; appliquez l'argument d'unicité de la démonstration sur un court intervalle, puis redémarrez.)
    1. Renversez le temps dans le cas $\alpha=\tfrac12$. L'équation $\dot x=-\sqrt x$ pour $x\ge0$ décrit, dans des unités appropriées, la hauteur d'eau dans un seau qui se vide par un orifice percé au fond (loi de Torricelli). Montrez que toute solution atteint $0$ en temps fini et y reste ensuite. Un seau vide ne dit pas depuis quand il est à sec : quelle conclusion du corollaire sur l'application de flot tombe ici en défaut ?
   :exlabel:`ex_mdl-odes-solvers-uniqueness-exponent`

<!--en:c275d724-->
1. **Séparation des trajectoires.** Considérez un champ de la forme $\mathbf{f}(\mathbf{x}) = \mathbf W_2 \tanh(\mathbf W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$, du type de ceux qu'intègre une EDO neuronale (:numref:`sec_mdl-neural-odes-cnf`).
    1. Montrez que $\mathbf{f}$ est lipschitzienne de constante $L = \|\mathbf W_2\|\,\|\mathbf W_1\|$ en norme spectrale. Quelle propriété de $\tanh$ la démonstration utilise-t-elle ? La borne change-t-elle si l'on remplace $\tanh$ par la fonction ReLU ?
    1. Soient $\mathbf{x}(t)$ et $\mathbf{y}(t)$ deux trajectoires d'un champ autonome de constante de Lipschitz $L$. Dérivez $\|\mathbf{x}(t) - \mathbf{y}(t)\|^2$ et montrez que

       $$
       e^{-Lt}\|\mathbf{x}(0) - \mathbf{y}(0)\|
       \le \|\mathbf{x}(t) - \mathbf{y}(t)\|
       \le e^{Lt}\|\mathbf{x}(0) - \mathbf{y}(0)\| .
       $$

       Qu'implique la borne inférieure pour deux trajectoires issues de points distincts ? Qu'impliquent ces deux encadrements pour les constantes de Lipschitz de $\Phi_T$ et de sa réciproque ?
   :exlabel:`ex_mdl-odes-solvers-trajectory-separation`

<!--en:7a64e5f0-->
1. **Une valeur propre double.** La matrice $\mathbf A=\left(\begin{smallmatrix}\lambda&1\\0&\lambda\end{smallmatrix}\right)$ avec $\lambda$ réel possède une seule valeur propre et une seule direction propre, de sorte que l':eqref:`eq_mdl-ode-matrix-exp-eig` ne s'y applique pas.
    1. Écrivez $\mathbf A=\lambda\mathbf I+\mathbf N$ et utilisez $\mathbf N^2=\mathbf 0$ pour montrer que $e^{\mathbf At}=e^{\lambda t}\left(\begin{smallmatrix}1&t\\0&1\end{smallmatrix}\right)$. Pourquoi a-t-on le droit de scinder l'exponentielle ici ?
    1. En partant de $\mathbf x_0=(0,1)$, la première coordonnée vaut $te^{\lambda t}$. Pour $\lambda<0$, déterminez son maximum ainsi que l'instant auquel il est atteint. Pour quelle valeur de $\lambda$ le facteur $t$ modifie-t-il le verdict que donnerait le seul signe de $\lambda$ ?
    1. Faites tendre l'une vers l'autre les deux valeurs propres de la matrice de la :numref:`subsec_mdl-ode-transient-growth`. Pour $\left(\begin{smallmatrix}-1&10\\0&-1-\varepsilon\end{smallmatrix}\right)$ et $\mathbf x_0=(0,1)$, calculez $x_1(t)$ ainsi que sa limite lorsque $\varepsilon\to0$. Que devient l'angle entre les deux directions propres à cette limite, et qu'est-ce que cela révèle sur une matrice non diagonalisable ?
   :exlabel:`ex_mdl-odes-solvers-repeated-eigenvalue`

<!--en:6c7425ef-->
1. [code] **Le bloqueur d'ordre zéro.** Considérez l'équation scalaire $\dot x=\lambda x+b\,u(t)$ avec $\lambda<0$. (L'exercice sur les règles de discrétisation dans la :numref:`sec_ssm` compare ce bloqueur à trois autres manières de transformer cette équation en récurrence.)
    1. Spécialisez l':eqref:`eq_mdl-ode-zoh` à la dimension un afin d'obtenir $\bar a=e^{h\lambda}$ et $\bar b=(e^{h\lambda}-1)\,b/\lambda$, et déterminez la limite de $\bar b$ lorsque $\lambda\to0$. Montrez que, pour une entrée constante, la récurrence et l'équation continue convergent vers le même point d'équilibre.
    1. Sur les échantillons $u(t_n)$ d'une entrée variable, la récurrence résout exactement l'équation forcée par une fonction en escalier. Justifiez qu'en moyenne cet escalier équivaut à l'entrée retardée de $h/2$, et déduisez-en qu'au premier ordre en $h$ l'erreur à l'instant $T$ a pour amplitude $\tfrac h2\bigl|\int_0^Te^{\lambda(T-s)}\,b\,u'(s)\,ds\bigr|$. Évaluez cette quantité pour $\lambda=-1$, $b=1$, $u=\sin$ et $T=2$. Dans quelle mesure s'accorde-t-elle avec les trois erreurs affichées par la cellule de la :numref:`subsec_mdl-ode-driven-linear` pour $\lambda=-1$ ?
    1. Modifiez la cellule de cette sous-section afin d'échantillonner l'entrée au milieu de chaque pas, en $u(t_n+h/2)$. Comment l'erreur pour $\lambda=-1$ décroît-elle désormais avec $h$, et pourquoi ?
   :exlabel:`ex_mdl-odes-solvers-zero-order-hold`

<!--en:af708a52-->
1. [code] **Croissance transitoire et non-normalité.** ● Le texte exhibe une matrice présentant une croissance transitoire. Cet exercice détermine comment cette croissance dépend de l'angle entre les vecteurs propres, puis retrouve le même phénomène dans le momentum.
    1. Pour $\mathbf A_\nu=\left(\begin{smallmatrix}-1&\nu\\0&-2\end{smallmatrix}\right)$ et $\mathbf x_0=(0,1)$, montrez que $x_1(t)=\nu(e^{-t}-e^{-2t})$ et déterminez le maximum de $x_1$ ainsi que l'instant où il est atteint. Trouvez numériquement la plus petite valeur de $\nu$ pour laquelle $\|\mathbf x(t)\|$ dépasse à un instant donné $\|\mathbf x_0\|$.
    1. Calculez l'angle entre les deux vecteurs propres de $\mathbf A_\nu$ en fonction de $\nu$, exprimez $\mathbf x_0$ dans la base propre et interprétez la croissance transitoire comme la perte de compensation entre deux grandes composantes.
    1. Calculez numériquement $\max_t\|e^{\mathbf A_\nu t}\|_2$ pour $\nu=1,5,10,20$ et comparez-le au pic de la trajectoire issue de $(0,1)$. Pourquoi la première quantité ne peut-elle jamais être inférieure à la seconde ?
    1. Le momentum de boule lourde sur $\mathcal L(x)=\tfrac\lambda2x^2$ obéit à la récurrence $x_{k+1}=(1+\beta-\eta\lambda)x_k-\beta x_{k-1}$, que l'exercice :exref:`ex_mdl-odes-solvers-heavy-ball-ode` de la :numref:`sec_mdl-euler-runge-kutta` établit à partir d'un oscillateur amorti. Elle s'écrit comme l'application linéaire $(x_{k+1},x_k)=\mathbf M(x_k,x_{k-1})$ de matrice $\mathbf M=\left(\begin{smallmatrix}1+\beta-\eta\lambda&-\beta\\1&0\end{smallmatrix}\right)$. Montrez que $\mathbf M$ n'est pas normale, c'est-à-dire que $\mathbf M\mathbf M^\top\ne\mathbf M^\top\mathbf M$ (les matrices normales ont des vecteurs propres orthogonaux et ne présentent aucune croissance transitoire ; voir la :numref:`subsec_mdl-transient-growth`). Pour $\beta=0.9$, calculez ses valeurs propres en $\eta\lambda=0.1$ et en $\eta\lambda=3$, et vérifiez que leur module vaut $\sqrt\beta\approx0.95$ dans les deux cas. Exécutez les deux récurrences en partant du repos, $x_0=x_{-1}=1$. Dans laquelle des deux la norme $\|(x_{k+1},x_k)\|$ croît-elle avant de décroître, pendant combien de pas et jusqu'à quel pic, et qu'advient-il de la perte dès le premier pas ? Qu'est-ce que cela enseigne quant au risque d'interpréter les premières itérations d'un entraînement avec momentum comme une divergence ?
   :exlabel:`ex_mdl-odes-solvers-transient-growth`

<!--en:8c220ea4-->
1. **Un flot de gradient ne peut pas boucler.** Soit $\mathcal L$ une fonction deux fois continûment différentiable et minorée, et considérez le flot de gradient $\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$.
    1. Montrez que $\tfrac{d}{dt}\mathcal L(\mathbf x(t))=-\|\nabla\mathcal L(\mathbf x(t))\|^2$. Déduisez-en qu'aucune trajectoire ne revient jamais en un point qu'elle a quitté, de sorte qu'un flot de gradient ne possède ni orbite fermée ni centre.
    1. Intégrez cette identité de $0$ à $T$ et montrez que $\min_{t\le T}\|\nabla\mathcal L(\mathbf x(t))\|^2\le(\mathcal L(\mathbf x_0)-\inf\mathcal L)/T$. De quelles hypothèses habituelles sur la perte cette borne n'a-t-elle pas eu besoin ?
    1. Le jeu $\min_{x_1}\max_{x_2}x_1x_2$, dans lequel $x_1$ minimise et $x_2$ maximise la quantité $x_1x_2$, est régi par le champ $\dot x_1=-x_2$, $\dot x_2=x_1$ : la rotation $\mathbf K$. Montrez que ce champ n'est l'opposé du gradient d'aucune fonction. (Comparez $\partial f_1/\partial x_2$ et $\partial f_2/\partial x_1$.) Que dit alors la partie (a) sur la différence entre minimiser une seule perte et entraîner deux joueurs l'un contre l'autre ?
   :exlabel:`ex_mdl-odes-solvers-gradient-flow-orbits`

<!--en:08d9d6ed-->
1. **Limites de la linéarisation.**
    1. Le champ $\dot x=x^2$ a une jacobienne égale à $0$ à l'origine, tout comme les deux champs cubiques étudiés dans le texte. Sa solution établie dans la :numref:`sec_mdl-ode-existence-uniqueness` vaut pour tout point de départ $x_0$. Déterminez les conditions initiales à partir desquelles l'état converge vers l'origine. L'origine est-elle stable, instable, ou stable d'un seul côté seulement ? Que dit le théorème de Hartman-Grobman à propos de ces trois champs ?
    1. Pour le pendule amorti, trouvez la valeur de l'amortissement $c$ à laquelle le point d'équilibre bas passe d'une spirale à un nœud. Esquissez le portrait de phase près du point bas pour $c=0.5$, $c=2$ et $c=4$, et décrivez comment se déplace dans chaque cas un pendule lâché sans vitesse initiale.
    1. La perte $\mathcal L(w_1,w_2)=\tfrac12(w_1w_2-1)^2$ est celle du plus petit réseau linéaire profond, un produit de deux poids ajusté sur la cible $1$. Écrivez son flot de gradient $\dot{\mathbf w}=-\nabla\mathcal L(\mathbf w)$, déterminez tous ses points fixes et classifiez l'origine. Montrez qu'en tout point de la courbe $w_1w_2=1$, la jacobienne a pour valeurs propres $0$ et $-(w_1^2+w_2^2)$. Pourquoi aucun point d'une courbe de points fixes ne peut-il être hyperbolique, et quelle information la valeur propre strictement négative vous apporte-t-elle néanmoins ?
   :exlabel:`ex_mdl-odes-solvers-linearization-limits`

<!--en:da2ea984-->
[Discussions](https://d2l.discourse.group/t/36837)

<!--en:e7f22f91-->
Équations différentielles ordinaires, portraits de phase et flots<br>**champs vectoriels · unicité de Picard-Lindelöf · bijections de flot · exponentielle matricielle · portraits de phase**

<!--en:4e05de68-->
::: {.slide title="Quand un champ de vitesses détermine-t-il un mouvement unique ?"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:654a794b-->
- **Globalement lipschitzien ($\dot{x} = -x, x_0 = 1$) :** unique solution $x(t) = e^{-t}$ sur tout $[0, T]$, définissant un flot inversible $\Phi_t(x_0) = e^{-t}x_0$.

<!--en:1979111b-->
- **Non lipschitzien ($\dot{x} = \sqrt{|x|}, x_0 = 0$) :** une infinité de solutions $x_c(t) = (t-c)^2/4$ bifurquent depuis $0$, brisant l'unicité et l'inversibilité.

<!--en:90374138-->
- **Localement lipschitzien seulement ($\dot{x} = x^2, x_0 > 0$) :** unicité locale, mais explosion vers $\infty$ en temps fini $t^\star = 1/x_0$.

<!--en:09fd35c3-->
::: {.slide title="Mouvements élémentaires : décroissance exponentielle et rotation"}

<!--en:b47479c8-->
[Briques de base]{.kicker}

<!--en:b2ec6167-->
- **Décroissance radiale ($\dot{x} = -x$) :** la vitesse pointe vers l'intérieur proportionnellement à la distance, contractant $|x(t)| = e^{-t}|x_0|$.

<!--en:942c478a-->
- **Rotation orthogonale ($\dot{\mathbf{x}} = \mathbf{K}\mathbf{x}$ avec $\mathbf{K} = \left(\begin{smallmatrix}0 & -1 \\ 1 & 0\end{smallmatrix}\right)$) :** comme $\mathbf{x}^\top\mathbf{K}\mathbf{x} = 0$, la vitesse est perpendiculaire à la position et conserve la norme $\frac{d}{dt}\|\mathbf{x}\|^2 = 0$ à vitesse angulaire unité.

<!--en:c054243a-->
- **Spirale plane combinée ($\mathbf{A} = -\tfrac12\mathbf{I} + \mathbf{K}$) :** les valeurs propres $\lambda = -0.5 \pm \mathrm{i}$ décroissent en $e^{-t/2}$ tout en tournant à $1\text{ rad/s}$.

<!--en:d33fce0d-->
::: {.slide title="Exemple fil conducteur : décroissance plus rotation donne une spirale"}

<!--en:884f9431-->
[Champs vectoriels]{.kicker}

<!--en:49299a46-->
Combiner la moitié du taux de décroissance avec une rotation de vitesse unité produit le système plan fil conducteur $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ :

<!--en:da3aab77-->
- **Matrice du système :** $\mathbf{A} = -\tfrac{1}{2}\mathbf{I} + \mathbf{K} = \left(\begin{smallmatrix}-0.5 & -1 \\ 1 & -0.5\end{smallmatrix}\right)$.

<!--en:9e1a3119-->
- **Évolution de la norme :** le terme de rotation $\mathbf{K}$ conserve la norme tandis que $-\tfrac{1}{2}\mathbf{I}$ la contracte :
  $$\frac{d}{dt}\|\mathbf{x}\|^2 = 2\,\mathbf{x}^\top \mathbf{A}\mathbf{x} = -\|\mathbf{x}\|^2$$

<!--en:7fa8a8fd-->
- **Trajectoire en spirale :** la norme décroît selon $\|\mathbf{x}(t)\| = e^{-t/2}\|\mathbf{x}_0\|$ tout en tournant à $1$ rad/s vers le point fixe $\mathbf{x}^\star = \mathbf{0}$.

<!--en:baba7de1-->
- **Signature spectrale :** $\mathbf{A}$ admet les valeurs propres complexes $\lambda = -0.5 \pm \mathrm{i}$ (partie réelle $=$ taux de décroissance $-\tfrac{1}{2}$, partie imaginaire $=$ vitesse angulaire $\pm 1$).

<!--en:65c8ab99-->
::: {.slide title="Le problème à valeur initiale et sa forme intégrale"}

<!--en:b2ddf5af-->
[Définitions formelles]{.kicker}

<!--en:b21552be-->
Une équation différentielle ordinaire générale du premier ordre prescrit un vecteur vitesse en tout point et à tout instant, associé à un état initial :

<!--en:8e5d6e64-->
- **Champ vectoriel ($\mathbf{f}: \mathbb{R}^d \times \mathbb{R} \to \mathbb{R}^d$) :** associe une flèche de vitesse $\mathbf{f}(\mathbf{x}, t)$ à chaque position $\mathbf{x}$ à l'instant $t$. Le système est **autonome** lorsque $\mathbf{f}(\mathbf{x})$ ne dépend pas de $t$ (les flèches restent fixes pendant que les particules se déplacent).

<!--en:b783c574-->
- **Trajectoire ($\mathbf{x}(t)$) :** courbe dérivable issue de $\mathbf{x}_0$ dont la tangente $\dot{\mathbf{x}}(t)$ coïncide à tout instant avec la flèche locale $\mathbf{f}(\mathbf{x}(t), t)$.

<!--en:fee421ef-->
- **Forme intégrale équivalente :** intégrer les deux membres de $0$ à $t$ par le théorème fondamental de l'analyse exprime l'état comme la valeur initiale augmentée de la vitesse accumulée :
  $$\mathbf{x}(t) = \mathbf{x}_0 + \int_0^t \mathbf{f}(\mathbf{x}(s), s)\,ds$$

<!--en:f4144cab-->
::: {.slide title="Quand l'unicité échoue : ramification non lipschitzienne"}

<!--en:db490683-->
[Contre-exemple]{.kicker}

<!--en:2d395cab-->
Si la vitesse varie trop brusquement au voisinage d'un point, une même condition initiale peut engendrer une infinité de trajectoires valides :

<!--en:2e5e7f0d-->
- **L'équation de l'éventail :** considérons $\dot{x} = \sqrt{|x|}$ partant du repos ($x_0 = 0$).

<!--en:5a1fcc94-->
- **Infinité de solutions :** outre $x(t) \equiv 0$, une particule peut attendre en $0$ jusqu'à n'importe quel instant de départ $c \ge 0$ avant de quitter l'axe le long d'une parabole :
  $$x_c(t) = \begin{cases} 0, & t \le c \\ (t - c)^2 / 4, & t > c \end{cases}$$

<!--en:1693e18f-->
- **Cause profonde :** la dérivée $\frac{d}{dx}\sqrt{x} = \frac{1}{2\sqrt{x}} \to \infty$ lorsque $x \to 0^+$. Aucune constante linéaire $L$ ne peut borner $|f(x) - f(0)| \le L|x - 0|$ près de l'origine.

<!--en:4f4bfefe-->
::: {.slide title="Itération de Picard : construire des solutions par intégration"}

<!--en:76c65690-->
[Existence constructive]{.kicker}

<!--en:0417702b-->
L'**opérateur intégral de Picard** $P$ associe à tout chemin continu $\boldsymbol{\varphi}$ un chemin affiné :

<!--en:3501dffe-->
- **Équivalence de point fixe :** $\boldsymbol{\varphi} = P\boldsymbol{\varphi}$ si et seulement si $\boldsymbol{\varphi}$ résout l'EDO.

<!--en:83949e4d-->
- **Contraction de Banach :** lorsque $\mathbf{f}$ est globalement $L$-lipschitzienne, choisir $\delta = 1/(2L)$ divise par deux la distance entre chemins à chaque pas, et $\lceil 2LT \rceil$ redémarrages uniformes couvrent tout horizon $[0, T]$.

<!--en:2cda6d9c-->
::: {.slide title="Le théorème d'existence et d'unicité de Picard-Lindelöf"}

<!--en:0fcbf466-->
[Théorème fondamental]{.kicker}

<!--en:f041125c-->
Une borne globale sur la vitesse de variation du champ d'un point à l'autre fait de l'opérateur de Picard $P$ une contraction stricte :

<!--en:e5fa8317-->
**Théorème (Picard-Lindelöf) :** si $\mathbf{f}(\mathbf{x}, t)$ est continue en $t$ et **globalement $L$-lipschitzienne** en $\mathbf{x}$,
$$\|\mathbf{f}(\mathbf{x}, t) - \mathbf{f}(\mathbf{y}, t)\| \le L\,\|\mathbf{x} - \mathbf{y}\| \qquad \text{for all } \mathbf{x}, \mathbf{y} \in \mathbb{R}^d,\; t \in [0, T],$$
alors $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, t)$, $\mathbf{x}(0) = \mathbf{x}_0$ admet **exactement une** solution sur $[0, T]$ pour tout $\mathbf{x}_0$ et tout $T > 0$.

<!--en:3667f4ce-->
- **Contraction sur de courts intervalles :** en mesurant la distance entre chemins par $d(\boldsymbol{\varphi}, \boldsymbol{\psi}) = \max_{t \le \delta}\|\boldsymbol{\varphi}(t) - \boldsymbol{\psi}(t)\|$, faire passer la constante de Lipschitz sous l'intégrale donne :
  $$d(P\boldsymbol{\varphi}, P\boldsymbol{\psi}) \le \int_0^\delta L\,\|\boldsymbol{\varphi}(s) - \boldsymbol{\psi}(s)\|\,ds \le L\delta\,d(\boldsymbol{\varphi}, \boldsymbol{\psi})$$

<!--en:468633f8-->
- **Prolongement global :** choisir $\delta = \frac{1}{2L}$ divise la distance par deux à chaque pas de Picard, garantissant convergence et unicité sur $[0, \delta]$. Comme $L$ est globale, $\delta$ est indépendant de l'état, de sorte que $\lceil 2LT \rceil$ redémarrages couvrent tout $[0, T]$.

<!--en:80952ad5-->
::: {.slide title="Condition de Lipschitz locale sans borne globale : explosion"}

<!--en:49c0f019-->
[Limites du théorème]{.kicker}

<!--en:43a03770-->
Lorsque $f(x) = x^2$ n'est que *localement* lipschitzienne ($L_\rho = 2\rho$ sur $|x| \le \rho$), la solution s'échappe vers $+\infty$ en temps fini :

<!--en:036df52c-->
- **Pourquoi le théorème cède :** à mesure que $x(t)$ croît, le pas sûr de Picard $\delta_\rho = 1/(2L_\rho) = 1/(4\rho)$ rétrécit et la somme des redémarrages peut converger vers une durée finie. L'existence n'est garantie que pour un temps limité ; le temps d'explosion $t^\star = 1/x_0$ se lit sur la formule explicite.

<!--en:f72b3a4b-->
::: {.slide title="L'application de flot est une bijection régulière de l'espace"}

<!--en:be301acf-->
[Applications de flot et inversibilité]{.kicker}

<!--en:83aadfbc-->
Fixer un champ vectoriel globalement lipschitzien et faire varier $\mathbf{x}_0$ définit l'**application de flot** $\Phi_t(\mathbf{x}_0) = \mathbf{x}(t)$ :

<!--en:7c5b9f23-->
- **Bijection et non-croisement :** le champ renversé en temps ($\dot{\mathbf{y}} = -\mathbf{f}(\mathbf{y}, T-s)$) est lui aussi globalement $L$-lipschitzien, si bien que deux trajectoires distinctes ne se croisent jamais dans l'espace-temps et que $\Phi_T : \mathbb{R}^d \to \mathbb{R}^d$ est une bijection régulière.

<!--en:f1777f28-->
::: {.slide title="Systèmes linéaires et série de l'exponentielle matricielle"}

<!--en:9b37e004-->
[EDO linéaires]{.kicker}

<!--en:68508eaa-->
De même que $\dot{x} = ax$ a pour solution $x(t) = e^{at}x_0$, le système linéaire de dimension $d$ $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ est résolu par la série entière de l'**exponentielle matricielle** :

<!--en:006ccca1-->
- **Convergence universelle :** la sous-multiplicativité de la norme spectrale ($\|\mathbf{A}^k\| \le \|\mathbf{A}\|^k$) assure que la série est dominée terme à terme par la série exponentielle scalaire convergente $e^{\|\mathbf{A}\||t|}$.

<!--en:927b1c1b-->
- **Dérivation terme à terme :** dériver la série montre que $\mathbf{x}(t) = e^{\mathbf{A}t}\mathbf{x}_0$ est l'unique solution de Picard-Lindelöf ($L = \|\mathbf{A}\|_2$) :
  $$\frac{d}{dt}e^{\mathbf{A}t} = \sum_{k=1}^\infty \frac{\mathbf{A}^k t^{k-1}}{(k-1)!} = \mathbf{A}\sum_{j=0}^\infty \frac{(\mathbf{A}t)^j}{j!} = \mathbf{A}e^{\mathbf{A}t}$$

<!--en:367e8dea-->
::: {.slide title="Découplage spectral en modes propres indépendants"}

<!--en:54cce930-->
[Décomposition spectrale]{.kicker}

<!--en:5e432331-->
Diagonaliser $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$ télescope les puissances $(\mathbf{A}t)^k = \mathbf{V}(\boldsymbol{\Lambda}t)^k\mathbf{V}^{-1}$ et découple l'exponentielle matricielle :

<!--en:18568d64-->
- **Superposition de modes :** développer $\mathbf{x}_0 = \sum_{j=1}^d c_j\mathbf{v}_j$ découple le système en $d$ exponentielles scalaires indépendantes $\mathbf{x}(t) = \sum_{j=1}^d c_j e^{\lambda_j t}\mathbf{v}_j$.

<!--en:ecdd5b1d-->
::: {.slide title="Exponentielle matricielle explicite de la spirale plane"}

<!--en:0b66c979-->
[Matrices qui commutent]{.kicker}

<!--en:5529fb2b-->
Comme $-\tfrac12\mathbf{I}$ et $\mathbf{K}$ commutent, $e^{(-\frac12\mathbf{I} + \mathbf{K})t} = e^{-t/2\mathbf{I}}e^{\mathbf{K}t}$ :

<!--en:c79b4d08-->
- **Puissances cycliques de $\mathbf{K}$ :** puisque $\mathbf{K}^2 = -\mathbf{I}$, les puissances paires se somment en $\cos t\,\mathbf{I}$ et les puissances impaires en $\sin t\,\mathbf{K}$.

<!--en:9e1dfab1-->
- **Garde-fou en cas de non-commutation :** lorsque $\mathbf{P}\mathbf{Q} \neq \mathbf{Q}\mathbf{P}$, on a $e^{\mathbf{P}+\mathbf{Q}} \neq e^{\mathbf{P}}e^{\mathbf{Q}}$.

<!--en:8426aec9-->
::: {.slide title="Les intérêts composés matriciels ne convergent qu'en O(1/n)"}

<!--en:1b718c47-->
[Vérification numérique]{.kicker}

<!--en:15235b60-->
Effectuer $n$ petits pas de longueur $t/n$ le long du champ linéaire donne l'approximation par intérêts composés $(\mathbf{I} + t\mathbf{A}/n)^n \approx e^{\mathbf{A}t}$, dont l'erreur sur chaque valeur propre est régie par $\log(1 + z) = z - z^2/2 + \cdots$ :

<!--en:afbe814b-->
::: {.slide title="Spectre des valeurs propres et portraits de phase plans"}

<!--en:72437262-->
[Classification de la stabilité]{.kicker}

<!--en:81a2caed-->
En écrivant chaque valeur propre $\lambda_j = a_j + \mathrm{i}\,b_j$, l'amplitude du mode évolue comme $|e^{\lambda_j t}| = e^{a_j t}$ tout en tournant à la vitesse angulaire $b_j$ :

<!--en:1043917c-->
- **Stabilité asymptotique ($\max_j a_j < 0$) :** tous les modes décroissent vers $\mathbf{0}$ à un taux fixé par la valeur propre la plus lente $-\max_j \operatorname{Re}\lambda_j$.

<!--en:57be10ce-->
- **Instabilité ($\max_j a_j > 0$) :** tout état initial ayant une composante suivant un vecteur propre dilatant $\mathbf{v}_j$ s'échappe exponentiellement.

<!--en:53ba49e5-->
- **Flots de gradient face aux jeux :** la descente de gradient continue $\dot{\mathbf{x}} = -\mathbf{H}\mathbf{x}$ possède une hessienne symétrique $\mathbf{H}$ à valeurs propres purement réelles (ne produisant que des nœuds et des points selles, rangée du haut) ; les jeux min-max tels que les GAN ont des valeurs propres complexes qui tournent en centres ou en spirales (rangée du bas).

<!--en:a09199eb-->
::: {.slide title="Systèmes linéaires forcés et variation des constantes"}

<!--en:6f1aa65e-->
[Modèles à espace d'états]{.kicker}

<!--en:9477a65c-->
Dans un modèle à espace d'états (SSM) en temps continu, une séquence d'entrée externe $\mathbf{u}(t)$ pilote l'état caché par l'intermédiaire d'une matrice d'entrée $\mathbf{B}$ :

<!--en:98b5fe48-->
- **Facteur intégrant ($e^{-\mathbf{A}t}$) :** ramener l'état à $t = 0$ le long du mouvement libre élimine le terme $\mathbf{A}\mathbf{x}$ par dérivation d'un produit :
  $$\frac{d}{dt}\left(e^{-\mathbf{A}t}\mathbf{x}(t)\right) = e^{-\mathbf{A}t}\big(\dot{\mathbf{x}}(t) - \mathbf{A}\mathbf{x}(t)\big) = e^{-\mathbf{A}t}\mathbf{B}\mathbf{u}(t)$$

<!--en:7e4e36fb-->
- **Formule de variation des constantes :** intégrer de $0$ à $t$ puis multiplier par $e^{\mathbf{A}t}$ exprime l'état comme la somme de l'état initial amorti et d'une convolution sur toutes les entrées passées :
  $$\mathbf{x}(t) = e^{\mathbf{A}t}\mathbf{x}_0 + \int_0^t e^{\mathbf{A}(t-s)}\,\mathbf{B}\mathbf{u}(s)\,ds$$

<!--en:80628228-->
::: {.slide title="Bloqueur d'ordre zéro : discrétisation exacte pour les SSM"}

<!--en:8b924e9f-->
[Récurrence exacte]{.kicker}

<!--en:f4f354e6-->
Maintenir l'entrée constante sur chaque pas ($\mathbf{u}(s) = \mathbf{u}_n$ sur $[t_n, t_n + h)$) produit la **récurrence ZOH exacte** des modèles à espace d'états (S4, Mamba) :

<!--en:6d0092e4-->
- **Stabilité inconditionnelle :** dès que $\operatorname{Re}\lambda < 0$, on a $|\bar{a}| = e^{h\operatorname{Re}\lambda} < 1$ pour *toute* taille du pas $h > 0$ (pour $\lambda = -50, h = 0.05$, $\bar{a} = e^{-2.5} \approx 0.082$, alors que le facteur d'Euler $1 + h\lambda = -1.5$ explose).

<!--en:1e1623a0-->
::: {.slide title="Mesurer le bloqueur d'ordre zéro sur des modes rapides et lents"}

<!--en:f473cea7-->
[Expérience numérique]{.kicker}

<!--en:7969fa86-->
Intégrer $\dot{x} = \lambda x + \sin t$ jusqu'à $T = 2$ en maintenant l'entrée constante sur chaque pas n'introduit qu'une erreur de maintien en $O(h)$ sur la sinusoïde mobile, sans jamais provoquer d'instabilité, même pour $h|\lambda| = 25$ :

<!--en:47f3c515-->
Pour $\lambda = -50$ et $h = 0.5$, le pas est $25\times$ plus long que le temps de relaxation $1/|\lambda|$, et pourtant la récurrence ZOH demeure parfaitement stable ($e^{h\lambda} = 1.4 \times 10^{-11}$, erreur $1.6 \times 10^{-3}$) là où $1 + h\lambda = -24$ explose.

<!--en:212a1247-->
::: {.slide title="Matrices non normales et croissance transitoire avant décroissance"}

<!--en:c11ee6eb-->
[Dynamique transitoire]{.kicker}

<!--en:fa2e9b03-->
Lorsque $\mathbf{A}\mathbf{A}^\top \neq \mathbf{A}^\top\mathbf{A}$, des vecteurs propres presque colinéaires peuvent engendrer une forte croissance transitoire avant la décroissance asymptotique :

<!--en:bc1fe4fc-->
- **Pic de norme de $2.5\times$ :** bien que $\lambda_1 = -1, \lambda_2 = -2 < 0$, les vecteurs propres ne forment qu'un angle de $5.7^\circ$, si bien que $\|\mathbf{x}(t)\|$ grimpe jusqu'à $2.51$ en $t = \log 2$ avant de décroître (ce qui explique les pics initiaux du momentum).

<!--en:06620a31-->
::: {.slide title="Linéarisation locale aux points fixes hyperboliques"}

<!--en:8f51ad16-->
[Systèmes non linéaires]{.kicker}

<!--en:8e2928ec-->
Au voisinage d'un point fixe $\mathbf{f}(\mathbf{x}^\star) = \mathbf{0}$, une EDO non linéaire régulière se comporte comme sa linéarisation jacobienne $\dot{\boldsymbol{\delta}} = \mathbf{J}(\mathbf{x}^\star)\boldsymbol{\delta}$ :

<!--en:4a1c5a2d-->
- **Théorème de Hartman-Grobman :** si $\mathbf{x}^\star$ est **hyperbolique** ($\operatorname{Re}\lambda_j \neq 0$ pour tout $j$), le flot non linéaire local est topologiquement conjugué à $\dot{\boldsymbol{\delta}} = \mathbf{J}\boldsymbol{\delta}$.

<!--en:2dec53fc-->
- **Pendule amorti ($\ddot{\phi} + 0.5\dot{\phi} + \sin\phi = 0$) :** le point bas $(0, 0)$ a $\lambda = -0.25 \pm 0.97\mathrm{i}$ (spirale stable) ; le sommet inversé $(\pi, 0)$ a $\lambda = +0.78, -1.28$ (point selle instable).

<!--en:2a22073e-->
::: {.slide title="Vérification des acquis : unicité, spectres et discrétisation"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:807395a5-->
Vérifier la maîtrise des champs vectoriels, de l'exponentielle matricielle et de la stabilité locale :

<!--en:9936dd28-->
1. **Existence et unicité globales :** lequel des champs scalaires $\dot{x} = \tanh(x)$, $\dot{x} = x^3$ et $\dot{x} = |x|^{1/3}$ garantit une unique trajectoire sur $[0, T]$ depuis tout point initial $x_0 \in \mathbb{R}$ ?

<!--en:4d0972e1-->
2. **Portraits des flots de gradient :** la descente de gradient en temps continu $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$ sur une perte deux fois dérivable $\mathcal{L}$ peut-elle décrire une spirale autour d'un point critique $\mathbf{x}^\star$ ?

<!--en:c1574285-->
3. **Stabilité du pas d'un SSM :** pour $\dot{x} = -100x + u(t)$ discrétisée au pas $h = 0.1$, comparer le multiplicateur d'état ZOH exact $\bar{a}$ au multiplicateur linéaire naïf $1 + h\lambda$.

<!--en:557b98b6-->
**Réponses :**

<!--en:812de3bd-->
1. Seul $\dot{x} = \tanh(x)$ (globalement lipschitzien avec $L = \max \operatorname{sech}^2(x) = 1$). Le champ $x^3$ explose en temps fini pour $x_0 \ne 0$, et $|x|^{1/3}$ viole l'unicité de Lipschitz en $x_0 = 0$.

<!--en:6e02cb6f-->
2. **Non :** en tout point critique, la jacobienne de $-\nabla\mathcal{L}$ est l'opposée de la hessienne symétrique $-\mathbf{H}(\mathbf{x}^\star)$, dont les valeurs propres sont purement réelles ($\mathrm{i}b_j = 0$). Les flots de gradient ne forment que des nœuds et des points selles, jamais de spirales ni de centres.

<!--en:484476c9-->
3. Le ZOH exact donne $\bar{a} = e^{-10} \approx 4.5 \times 10^{-5}$ (contraction stable), tandis que $1 + h\lambda = 1 - 10 = -9$ explose d'un facteur $9\times$ à chaque pas.

<!--en:277fad9d-->
::: {.slide title="Résumé : équations différentielles ordinaires et flots"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:a9beea2b-->
| Concept | Forme mathématique | Rôle en apprentissage profond et en systèmes |

<!--en:6e7a2e03-->
| **Théorème de Picard-Lindelöf** | $\|\mathbf{f}(\mathbf{x},t) - \mathbf{f}(\mathbf{y},t)\| \le L\|\mathbf{x} - \mathbf{y}\|$ | Garantit des trajectoires uniques qui ne se croisent pas sur $[0, T]$ |

<!--en:9944859b-->
| **Application de flot bijective** | $\Phi_T(\mathbf{x}_0) = \mathbf{x}(T)$, $\Phi_T^{-1} = \Phi_{-T}$ | Rend inversibles les EDO neuronales et les flots normalisants continus |

<!--en:3dcc1f3b-->
| **Exponentielle matricielle** | $e^{\mathbf{A}t} = \mathbf{V}\mathrm{diag}(e^{\lambda_1 t}, \ldots, e^{\lambda_d t})\mathbf{V}^{-1}$ | Découple la dynamique linéaire en $d$ modes propres indépendants |

<!--en:5638d654-->
| **Stabilité par valeurs propres** | $\lambda_j = a_j + \mathrm{i}b_j \implies |e^{\lambda_j t}| = e^{a_j t}$ | La partie réelle $a_j < 0$ fixe l'amortissement ; la partie imaginaire $b_j$ la rotation |

<!--en:3bf046c9-->
| **Bloqueur d'ordre zéro (ZOH)** | $\mathbf{x}_{n+1} = e^{\mathbf{A}h}\mathbf{x}_n + \mathbf{A}^{-1}(e^{\mathbf{A}h}-\mathbf{I})\mathbf{B}\mathbf{u}_n$ | Récurrence exacte et inconditionnellement stable pour les modèles à espace d'états |

<!--en:50dcccbc-->
| **Linéarisation jacobienne** | $\dot{\boldsymbol{\delta}} = \mathbf{J}(\mathbf{x}^\star)\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$ | Classifie les points fixes (minima et points selles dans les flots de gradient) |
