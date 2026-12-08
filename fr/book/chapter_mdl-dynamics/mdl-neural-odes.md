<!--en:3ec0ae36-->
# EDO neuronales, méthode de l'adjoint et flots continus

<!--en:61c098a0-->
Un bloc résiduel ajoute une correction à son entrée, tout comme un pas de la méthode d'Euler (:numref:`sec_mdl-euler-runge-kutta`). Si un réseau résiduel (:numref:`sec_resnet`) s'interprète comme la résolution numérique d'une équation différentielle, que gagnons-nous à prendre l'équation elle-même pour modèle, et à quel coût ?

<!--en:280e6a9e-->
La modélisation générative apporte une première réponse. L'estimation par maximum de vraisemblance requiert la densité de ce que produit le modèle. Un flot normalisant est un réseau inversible dont la densité de sortie découle de la formule de changement de variables. Or cette formule exige le déterminant jacobien du réseau pour chaque échantillon, soit le déterminant d'une matrice à $3072$ lignes pour une image couleur de $32\times32$ pixels. En temps continu, le déterminant laisse place à une trace, et cette trace s'estime en une seule passe arrière.

<!--en:e28a9e26-->
Une *équation différentielle ordinaire neuronale* (neural ODE) :cite:`Chen.Rubanova.Bettencourt.ea.2018` érige l'équation elle-même en modèle : une équation différentielle $\dot{\mathbf{x}}=\mathbf{f}_{\boldsymbol\theta}(\mathbf{x},t)$ dont le champ vectoriel est un réseau de neurones et dont la solution à un instant final constitue la sortie. L'entraîner comme évaluer sa densité reviennent tous deux à intégrer une équation supplémentaire à côté de l'état. Pour l'entraînement, il s'agit de l'équation *adjointe*, introduite par la commande optimale dans les années 1950 afin de mesurer comment le coût d'une trajectoire varie avec ses commandes :cite:`Pontryagin.Boltyanskii.Gamkrelidze.ea.1962`. Pour la densité, il s'agit de l'intégrale de la trace de la matrice jacobienne.

<!--en:7323cb06-->
Par rapport à un empilement de blocs résiduels, le modèle y gagne une application inversible, un nombre de pas découplé de l'architecture, un gradient qui ne nécessite pas de stocker les activations et une densité calculable. Chacun de ces atouts comporte néanmoins un revers, et cette section quantifie les quatre : un flot sur la droite réelle ne peut pas permuter deux points, un champ entraîné reste lié à son solveur, le gradient calculé sans sauvegarder les états dérive numériquement et l'estimateur économique de la trace est bruité.

<!--en:039fa3d0-->
Nous allons entraîner un tel modèle à travers un solveur, établir la méthode de l'adjoint et suivre l'évolution d'une densité le long du flot. Les résultats essentiels à retenir sont les équations adjointes ainsi que la règle de la trace :eqref:`eq_mdl-ode-instant-cov`, sur laquelle reposent les calculs de vraisemblance des modèles de diffusion ; le lecteur intéressé uniquement par ce second point peut commencer directement à la :numref:`sec_mdl-continuous-normalizing-flows`. Rien dans la suite du chapitre ne dépend de la sous-section consacrée à la mémoire et à la dérive numérique.

<!--en:a4c4b28f-->
Les cellules ci-dessous effectuent l'entraînement à travers les pas d'Euler et de RK4 de la :numref:`sec_mdl-euler-runge-kutta` : la boucle `solve` exécute $N$ pas de taille $T/N$, et un horizon $T$ négatif parcourt le champ à rebours. Plus loin, la vérification de l'adjoint s'appuie sur la spirale $\mathbf A$, son état initial $\mathbf{x}_0$ et l'exponentielle matricielle $e^{\mathbf Cs}=\mathbf Ve^{\boldsymbol\Lambda s}\mathbf V^{-1}$ introduits à la :numref:`sec_mdl-odes-solvers`.

<!--en:004b65b2-->
## Équations différentielles ordinaires neuronales

<!--en:94a4b39f-->
Une EDO neuronale est ce que devient un réseau résiduel lorsque sa profondeur se transforme en temps continu.

<!--en:206b61be-->
### Des blocs résiduels au modèle continu

<!--en:fcc08f69-->
Plaçons côte à côte un bloc résiduel :cite:`He.Zhang.Ren.ea.2016` et un pas d'Euler explicite de l'EDO $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},t)$ :

<!--en:dc80332b-->
Pour $h=1$ et $\mathbf{f}(\cdot,t_l)=\mathbf{f}_{\boldsymbol\theta_l}$, les deux mises à jour obéissent exactement à la même formule. Un ResNet dont les blocs possèdent des poids distincts s'interprète donc comme un champ dépendant du temps, échantillonné aux instants associés aux couches et intégré par la méthode d'Euler à pas unité (la :numref:`fig_mdl-dyn-resnet-as-euler` illustre le cas où tous les blocs partagent un même champ). Son horizon temporel correspond à sa profondeur : dix blocs intègrent le champ jusqu'au temps $10$.

<!--en:e3318bb5-->
![À gauche : un empilement de blocs résiduels partageant un même champ, chacun ajoutant la branche apprise à une connexion identité. À droite : ces mêmes mises à jour lues comme des pas d'Euler explicite de taille $h=1$, en regard du flot exact du même champ, dont elles s'écartent progressivement.](../img/mdl-dyn-resnet-as-euler.svg)

<!--en:3fa3454f-->
Pour passer à la limite, fixons l'horizon $T$, conservons un seul vecteur de paramètres $\boldsymbol\theta$ à tout instant et faisons tendre la taille du pas vers zéro. Dans le langage des couches, le réseau gagne en profondeur tandis que chaque couche apporte une correction plus petite. (Le champ peut toujours dépendre de $t$ : le réseau reçoit $t$ en entrée, ce qui permet à un unique vecteur de paramètres de représenter des blocs qui varient avec la profondeur.) Avec $N$ pas de taille $h=T/N$ aux instants $t_n=nh$,

<!--en:8f3c7b5b-->
La convergence découle de la borne d'erreur d'Euler établie à la :numref:`sec_mdl-euler-runge-kutta` : pour un champ lisse et lipschitzien en $\mathbf{x}$, l'itéré d'Euler au bout de $N$ pas se trouve à distance $O(h)$ de la solution exacte. L'**EDO neuronale** est cet objet limite : le modèle dont la sortie est la solution $\mathbf{x}(T)$ de $\dot{\mathbf{x}}=\mathbf{f}_{\boldsymbol\theta}(\mathbf{x},t)$ issue de $\mathbf{x}(0)=\mathbf{x}_0$. Les paramètres définissent le champ vectoriel ; le solveur d'équations différentielles ordinaires (Euler, RK4, schéma adaptatif) est choisi après coup, ce qui modifie l'application effectivement calculée, son coût et son erreur, mais non le modèle lui-même.

<!--en:78e1b1f8-->
L'application exacte et l'application numérique peuvent différer par leur nature même, et non seulement par leur précision. Le champ $\dot{x}=-x$ a pour flot exact $\Phi_t(x)=e^{-t}x$, qui est une bijection de $\mathbb{R}$ pour tout $t$. Pourtant, un seul pas d'Euler de taille $h=1$ calcule $x+1\cdot(-x)=0$ et écrase toute entrée sur zéro. L'application de flot exacte est au contraire bijective dès que le champ est continu en $t$ et globalement lipschitzien en $\mathbf{x}$ : remonter le champ à rebours depuis $\mathbf{x}(T)$ constitue à nouveau un problème de Cauchy admettant une unique solution, qui ramène au point de départ (:numref:`sec_mdl-ode-existence-uniqueness`).

<!--en:8d4b2254-->
### Préservation de l'ordre sur la droite réelle

<!--en:d41344bf-->
L'inversibilité est un atout, mais c'est aussi une contrainte. Une EDO neuronale est-elle au moins aussi expressive que l'empilement résiduel dont elle est issue ? Sur la droite réelle, la réponse est négative, et un simple dessin suffit à le voir. Dans le plan $(t,x)$, les trajectoires d'un champ lipschitzien ne se croisent jamais. Deux trajectoires qui échangeraient $-1$ et $1$ devraient nécessairement se rencontrer en chemin (panneau (a) de la :numref:`fig_mdl-dyn-flow-order`).

<!--en:1e2e2419-->
![(a) Sur la droite, les trajectoires d'un champ lipschitzien ne se croisent jamais (ici $\dot x=-x$), de sorte que l'application au temps $T$ préserve l'ordre ; la paire en tirets qui permute $-1$ et $1$ exigerait deux solutions passant par un même point. (b) Le pas résiduel $x+f(x)$ avec $f(x)=-2x$ permute les deux points en une étape : c'est un pas d'Euler vérifiant $hL=2$, et non un flot. (c) Une dimension supplémentaire lève l'obstruction : la rotation d'angle $\pi$ amène $(x,0)$ en $(-x,0)$ le long de demi-cercles qui se contournent sans se croiser (mêmes couleurs qu'en (b)).](../img/mdl-dyn-flow-order.svg)

<!--en:44369b70-->
**Proposition (les flots sur $\mathbb{R}$ préservent l'ordre).** *Soit $f(x,t)$ continue en $t$ et globalement lipschitzienne en $x$, et notons $\Phi_t(x)$ la solution à l'instant $t$ issue de $x$ à l'instant $0$. Alors, pour tout $T>0$, l'application $\Phi_T$ est strictement croissante.*

<!--en:5f08ee53-->
**Démonstration.** Soient $x<y$ et supposons par l'absurde que $\Phi_T(x)\ge\Phi_T(y)$. La fonction $g(t)=\Phi_t(y)-\Phi_t(x)$ est continue avec $g(0)>0$ et $g(T)\le0$ ; par le théorème des valeurs intermédiaires, il existe $s\in(0,T]$ tel que $g(s)=0$ : les deux trajectoires se rencontrent à l'instant $s$ en un point $z$. Remontons alors le temps à partir de $s$. Les deux trajectoires retournées $\tau\mapsto\Phi_{s-\tau}(x)$ et $\tau\mapsto\Phi_{s-\tau}(y)$ résolvent le même problème à valeur initiale $\dot{w}=-f(w,s-\tau)$, $w(0)=z$, dont le champ est encore lipschitzien. D'après le théorème de Picard-Lindelöf, ce problème n'admet qu'une seule solution ; les deux trajectoires retournées coïncident donc, ce qui donne en $\tau=s$ l'égalité $x=y$, d'où une contradiction. $\blacksquare$

<!--en:566fb035-->
Toute la démonstration tient en une seule idée : appliquer l'unicité à rebours à partir de l'instant de rencontre. En conséquence, aucune EDO neuronale sur $\mathbb{R}$ ne peut réaliser la symétrie $x\mapsto-x$, qui envoie $-1$ sur $1$ et $1$ sur $-1$ en inversant leur ordre.

<!--en:b5c7fc25-->
Le bloc résiduel $x+f(x)$ avec $f(x)=-2x$ réalise pourtant cette inversion en un seul pas (panneau (b) de la :numref:`fig_mdl-dyn-flow-order`). Ce bloc correspond au pas d'Euler de taille $h=1$ appliqué à $\dot{x}=-2x$, dont le flot exact $e^{-2t}x$ n'inverse jamais l'ordre. Ces deux constats sont compatibles parce qu'un pas d'Euler $x+hf(x)$ associé à un champ de constante de Lipschitz $L$ n'est assuré d'être strictement croissant que lorsque $hL<1$ : pour $x>y$,

<!--en:9e0d45eb-->
quantité strictement positive dès que $hL<1$. Ici, $hL=2$, ce qui autorise le pas discret à inverser l'ordre. Un pas fini n'est pas un flot continu, et la proposition ne le contraint pas.

<!--en:7765bd2c-->
Une dimension supplémentaire suffit à lever l'obstruction. Le champ de rotation $\dot{\mathbf{x}}=\mathbf K\mathbf{x}$ de la :numref:`sec_mdl-odes-solvers`, où $\mathbf K=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$, a pour flot $e^{s\mathbf K}=\cos s\,\mathbf{I}+\sin s\,\mathbf K$, qui fait tourner le plan d'un angle $s$. Parcouru $\pi$ fois plus vite, sous la forme $\dot{\mathbf{x}}=\pi \mathbf K\mathbf{x}$, son application au temps un vaut

<!--en:ebcc7ca2-->
Elle transporte $(x,0)$ sur $(-x,0)$ le long de demi-cercles, et les trajectoires se croisent en projection sans jamais se rencontrer dans le plan (panneau (c) de la :numref:`fig_mdl-dyn-flow-order`). Cet ajout de dimensions supplémentaires est appelé *augmentation* :cite:`Dupont.Doucet.Teh.2019` : on plonge l'entrée $x$ sous la forme $(x,0)$, on laisse évoluer le flot dans le plan, puis on lit la première coordonnée. Un flot est un réarrangement continu de l'espace, et sur une droite deux points n'ont tout simplement pas la place de se croiser.

<!--en:e1d42208-->
### Entraînement à travers le solveur

<!--en:d63fc094-->
La passe avant d'une EDO neuronale consiste en une boucle de $N$ pas d'un solveur numérique. La manière directe de l'entraîner suit le principe *discrétiser, puis dériver* : on inscrit le solveur dans le graphe de calcul, on évalue la perte sur $\mathbf{x}_N$, puis on rétropropage à travers les pas déroulés. Lorsque le solveur est Euler, ce programme n'est autre qu'un ResNet de $N$ blocs partageant les mêmes poids, que la différentiation automatique ordinaire suffit à entraîner.

<!--en:47a782d9-->
Mettons cette approche à l'épreuve sur une tâche volontairement élémentaire : envoyer $64$ points du cercle unité sur les points correspondants de l'ellipse centrée en $(1.5,0)$ de demi-axes $1.2$ et $0.4$, soit une dilatation combinée à une translation. Le flot exact du champ affine $\dot{\mathbf{x}}=\mathrm{diag}(\ln1.2,\ln0.4)\,\mathbf{x}+\mathbf{c}$ réalise cette transformation sans aucune erreur pour un vecteur $\mathbf{c}$ bien choisi ; toute erreur observée ne viendra donc pas de l'absence de solution. Le champ appris atteindra-t-il encore les cibles lorsqu'on l'intègre avec haute précision, ou seulement avec les dix pas employés durant l'entraînement ? Dans le premier cas, l'entraînement a découvert un flot continu ; dans le second, uniquement un programme à dix étapes.

<!--en:659806cd-->
Le champ comporte une couche cachée de $32$ unités tanh, la perte est l'erreur quadratique moyenne aux points finaux et Adam (:numref:`sec_mdl-adaptive-stochastic-methods`) effectue les itérations d'entraînement $0$ à $400$ sur le lot complet au taux d'apprentissage $0.05$, ramené à $0.005$ sur les cent dernières. Nous lançons deux entraînements depuis la même initialisation des poids : l'un à travers $N=10$ pas d'Euler de taille $h=0.1$, l'autre à travers 10 pas de RK4, qui évalue le champ quatre fois par pas.

<!--en:09607c16-->
Une fois fixés le cercle source `X0_ring`, l'ellipse cible `X1_ring` et la graine d'initialisation commune `seed`, la fonction `train` ajuste le champ vectoriel `net` à deux couches `tanh` par rétropropagation à travers 10 pas de `solve(step, net, X, 1.0, 10)` pour chaque solveur figurant dans `solvers` :

<!--en:8ad0ddf1-->
Les deux pertes chutent de l'ordre de l'unité à moins de $10^{-5}$. Jugés à l'aune de la perte sur laquelle ils ont été optimisés, les deux champs se valent.

<!--en:11fc4897-->
Deux tests suivent. Le premier pose directement notre question : intégrons chaque champ appris à l'aide de son propre solveur sur $N=100$ puis $N=1000$ pas (en maintenant $Nh=1$). Plus $N$ est grand, plus l'application calculée s'approche du flot exact au temps un du champ. Avant d'exécuter la cellule, essayez de prédire l'effet sur les deux erreurs finales. Le second test porte sur l'inversibilité, premier avantage annoncé sur notre liste : faisons avancer le champ entraîné avec Euler de $N$ pas, puis reculer de $N$ pas, et mesurons à quelle distance de son point de départ atterrit l'aller-retour. Un flot exact ramènerait chaque point exactement à son origine.

<!--en:0f72bf5b-->
Examinons d'abord l'aller-retour, dans la dernière colonne. L'écart au point de départ vaut environ $0.055$ pour $N=10$, $0.0055$ pour $N=100$ et $0.00055$ pour $N=1000$, soit une division par dix chaque fois que le nombre de pas est multiplié par dix. Chaque paire formée d'un pas d'Euler direct et d'un pas rétrograde laisse un résidu d'ordre $h^2$, dont la somme sur $N$ pas est en $O(h)$, l'ordre d'Euler. Parcourir le champ à rebours inverse exactement le flot continu, mais n'inverse le programme d'Euler qu'à la limite $h\to0$. Un programme d'Euler vérifiant $hL<1$ possède bien une réciproque exacte, puisque chacun de ses pas est alors bijectif (exercice :exref:`ex_mdl-odes-solvers-residual-logdet`), mais cette réciproque est constituée de pas implicites et non de pas d'Euler explicites de pas $-h$.

<!--en:6114031a-->
Passons aux erreurs finales. Au nombre de pas utilisé pour l'entraînement, les deux champs atteignent leurs cibles à quelques millièmes près. De manière frappante, raffiner le pas dégrade le champ entraîné avec Euler : son erreur *remonte* jusqu'à environ $0.02$ avant de se stabiliser. L'entraînement s'est ajusté au programme à dix pas. Le flot exact au temps un de ce champ, approché par $N=1000$, atterrit à $0.02$ des cibles, soit moins de $2\%$ du grand demi-axe de l'ellipse : le champ définit un flot proche de son programme à dix pas, mais distinct de lui.

<!--en:83c02613-->
Le champ entraîné avec RK4 affiche quant à lui la même erreur à dix, cent et mille pas. Dix pas de RK4 calculent déjà le flot d'un champ aussi lisse avec toute la précision affichée ; ajuster le programme revenait donc à ajuster le flot lui-même, et le nombre de pas peut ensuite être choisi librement après l'entraînement. Un champ entraîné à travers un solveur grossier apprend un programme ; un champ entraîné à travers un solveur précis apprend un flot.

<!--en:373f1702-->
Cette précision doit toutefois être payée à chaque itération. L'entraînement via RK4 évalue le champ quarante fois par itération et rétropropage à travers ces quarante évaluations, contre dix avec Euler. Cent pas d'Euler ou un solveur du second ordre ne feraient que déplacer ce compteur. L'autre voie consiste à retirer entièrement le solveur de la boucle d'entraînement : ajuster directement le champ par régression sur des cibles connues sous forme explicite, à raison d'une seule évaluation du champ par exemple d'entraînement, de sorte que l'objet ajusté soit d'emblée un flot continu. C'est ainsi que procèdent la :numref:`sec_mdl-score-matching-diffusion-flow` et la :numref:`sec_mdl-flow-matching-transport`.

<!--en:6a8a6f37-->
## La méthode de l'adjoint

<!--en:2d0e6275-->
L'entraînement précédent nous a fourni le gradient du programme à dix pas, et nous avons constaté que le programme et le flot continu constituaient deux applications distinctes. Leurs gradients diffèrent-ils eux aussi ? Et peut-on seulement calculer le gradient du flot continu, alors qu'aucun programme fini ne calcule exactement ce flot ?

<!--en:b0560b32-->
On le peut, grâce à une idée déjà présente au cœur de la différentiation automatique en mode inverse. Le mode inverse propage de couche en couche, en remontant vers l'entrée, la dérivée de la perte par rapport aux activations d'une couche ; la :numref:`subsec_mdl-backpropagation` l'appelait l'adjoint d'un nœud. La méthode de l'adjoint transporte cette même quantité à rebours dans le temps, avec un nœud $\mathbf{x}(t)$ à chaque instant. Son objet central est l'*état adjoint* $\mathbf{a}(t)=\partial\mathcal{L}/\partial\mathbf{x}(t)$, gradient de la perte par rapport à l'état à l'instant $t$, qui s'avère obéir lui-même à une équation différentielle linéaire.

<!--en:ca9aa749-->
### Le cas scalaire

<!--en:9f081418-->
Avant l'énoncé général, traitons intégralement un exemple dans lequel chaque quantité s'exprime sous forme explicite. Prenons $\dot{x}=\theta x$ avec $x(0)=x_0$ et la perte terminale $\mathcal{L}=\tfrac12x(T)^2$. Directement, $x(T)=e^{\theta T}x_0$, d'où $\partial x(T)/\partial\theta=T\,x(T)$ et

<!--en:58badf27-->
Pour $\theta=T=x_0=1$, on trouve $e^2=7.389$.

<!--en:ee57688a-->
L'approche adjointe parvient au même résultat par une autre voie. Une petite impulsion $\delta$ appliquée à l'état à l'instant $t$ devient $e^{\theta(T-t)}\delta$ à l'instant $T$ et fait varier la perte de $x(T)\,e^{\theta(T-t)}\delta$, de sorte que $a(t)=e^{\theta(T-t)}x(T)$. Cet adjoint résout l'EDO $\dot{a}=-\theta a$ intégrée à rebours depuis la condition finale $a(T)=x(T)$, dérivée de la perte $\ell(x)=\tfrac12x^2$ en $x(T)$. Par ailleurs, une variation $\delta\theta$ du paramètre modifie la vitesse de $x(t)\,\delta\theta$ à chaque instant, puisque $\partial f/\partial\theta=x$, et l'adjoint convertit chacune de ces impulsions locales en variation de la perte finale. En sommant sur le temps,

<!--en:15085c72-->
L'intégrande demeure constant : $x$ croît dans le sens direct, $a$ décroît du même facteur lorsqu'on le lit dans le sens direct, et leur produit reste égal à $x(T)^2$ (:numref:`fig_mdl-dyn-adjoint-timeline`). Le gradient correspond à l'aire sous cette droite horizontale.

<!--en:655bfd40-->
![L'adjoint scalaire pour $\dot x=\theta x$ en $\theta=1$, $x_0=1$, $T=1$ : l'état croît vers l'avant, l'adjoint est intégré à rebours depuis le gradient de la perte $a(1)=x(1)$ et leur produit reste constant ; le gradient par rapport au paramètre est l'aire grisée, $Tx(T)^2=e^2$.](../img/mdl-dyn-adjoint-timeline.svg)

<!--en:e26f1e92-->
### Les équations adjointes

<!--en:dfed7c73-->
Le cas général conserve exactement l'architecture du cas scalaire : un état adjoint intégré à rebours depuis le gradient de la perte terminale, et un gradient paramétrique donné par l'intégrale du produit de l'adjoint par $\partial\mathbf{f}/\partial\boldsymbol\theta$.

<!--en:baa5bc0e-->
**Proposition (les équations adjointes).** *Soit $\mathbf{f}$ continûment différentiable en $\mathbf{x}$ et en $\boldsymbol\theta$, soit $\mathbf{x}(t)$ la solution de $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},\boldsymbol\theta,t)$ (le champ $\mathbf{f}_{\boldsymbol\theta}$, où les paramètres sont notés explicitement en argument) sur $[0,T]$ à partir d'un état initial fixé $\mathbf{x}(0)$, et soit $\mathcal{L}=\ell(\mathbf{x}(T))$ pour une fonction différentiable $\ell$. Alors l'état adjoint vérifie l'EDO linéaire*

<!--en:edd4527b-->
*intégrée à rebours depuis $T$, et le gradient par rapport aux paramètres est donné par l'intégrale*

<!--en:be73ad5f-->
*les deux dérivées partielles étant évaluées le long de la trajectoire $(\mathbf{x}(t),\boldsymbol\theta,t)$* :cite:`Chen.Rubanova.Bettencourt.ea.2018`.

<!--en:a7705efa-->
**Démonstration (variationnelle).** Perturbons les paramètres d'une quantité infinitésimale $\delta\boldsymbol\theta$. Comme $\mathbf{f}$ est de classe $C^1$, la solution est différentiable par rapport à $\boldsymbol\theta$, et la perturbation au premier ordre $\delta\mathbf{x}(t)$ de la trajectoire obéit à la *linéarisation* de la dynamique (obtenue en dérivant l'EDO par rapport à $\boldsymbol\theta$ à l'aide de la règle de la chaîne) :

<!--en:f85d4ed7-->
Définissons $\mathbf{a}(t)$ par l'EDO rétrograde :eqref:`eq_mdl-ode-adjoint` et dérivons le produit scalaire $\mathbf{a}^\top\delta\mathbf{x}$ :

<!--en:e1f11d93-->
Les termes de couplage avec l'état s'annulent deux à deux – l'EDO adjointe a précisément été construite à cette fin. Intégrons de $0$ à $T$, en utilisant $\delta\mathbf{x}(0)=\mathbf{0}$ à la borne inférieure :

<!--en:261acfaf-->
Le membre de gauche vaut $\nabla\ell(\mathbf{x}(T))^\top\delta\mathbf{x}(T)=\delta\mathcal{L}$, variation au premier ordre de la perte ; le membre de droite est une forme linéaire en $\delta\boldsymbol\theta$ dont le coefficient est exactement l':eqref:`eq_mdl-ode-adjoint-grad`. Il reste à vérifier que $\mathbf{a}$ s'identifie bien à l'état adjoint. Reprenons le même calcul avec $\delta\boldsymbol\theta=\mathbf{0}$ et une impulsion $\delta\mathbf{x}(s)$ injectée à l'instant $s$ : le produit scalaire $\mathbf{a}^\top\delta\mathbf{x}$ est alors constant sur $[s,T]$, d'où $\delta\mathcal{L}=\mathbf{a}(T)^\top\delta\mathbf{x}(T)=\mathbf{a}(s)^\top\delta\mathbf{x}(s)$, ce qui prouve que la solution de l':eqref:`eq_mdl-ode-adjoint` est bien $\partial\mathcal{L}/\partial\mathbf{x}(s)$. $\blacksquare$

<!--en:bae1c200-->
L'EDO rétrograde est linéaire en $\mathbf{a}$ et a pour matrice la transposée de la matrice jacobienne. Chacun de ses pas évalue $\mathbf{a}^\top\partial\mathbf{f}/\partial\mathbf{x}$, soit un produit vecteur-jacobienne qui ne coûte qu'une passe en mode inverse à travers $\mathbf{f}$ (:numref:`sec_mdl-matrix-calculus-autodiff`). Cette même passe fournit simultanément $(\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a}$, l'intégrande du gradient paramétrique, quel que soit le nombre de paramètres. (Un champ à activations ReLU n'étant que $C^1$ par morceaux, la proposition ne s'y applique pas telle quelle, bien que la différentiation automatique dérive tout de même le solveur déroulé morceau par morceau. Des activations lisses comme tanh ou GELU satisfont quant à elles l'hypothèse.)

<!--en:5556e8f7-->
### La rétropropagation comme adjoint discret

<!--en:1b4ded32-->
Nous pouvons maintenant comparer ligne à ligne la rétropropagation à travers le programme d'Euler et l'EDO adjointe. Pour alléger les écritures, supposons le champ autonome et notons $\mathbf J=\partial\mathbf{f}/\partial\mathbf{x}$ sa matrice jacobienne. Dérivons le programme $\mathbf{x}_{n+1}=\mathbf{x}_n+h\,\mathbf{f}(\mathbf{x}_n,\boldsymbol\theta)$ par la règle de la chaîne, en posant $\mathbf{a}_n=\partial\mathcal{L}/\partial\mathbf{x}_n$. La matrice jacobienne d'un pas vaut $\mathbf{I}+h\mathbf J(\mathbf{x}_n)$, d'où

<!--en:1bcdbd46-->
Comparons cette relation avec un pas d'Euler explicite appliqué à l'EDO adjointe :eqref:`eq_mdl-ode-adjoint` entre $t_{n+1}$ et $t_n$ :

<!--en:cca13e9b-->
Les deux mises à jour ne diffèrent que par le point où la matrice jacobienne est évaluée : au début $\mathbf{x}_n$ du pas direct ou à son extrémité $\mathbf{x}_{n+1}$. De même, la somme dans l':eqref:`eq_mdl-ode-discrete-adjoint` est une quadrature des rectangles pour l'intégrale :eqref:`eq_mdl-ode-adjoint-grad`. Ainsi, la rétropropagation à travers un solveur constitue un *adjoint discret*, tandis qu'un solveur appliqué à l'EDO adjointe fournit une discrétisation de l'*adjoint continu*. La littérature désigne ces deux approches sous les noms « discrétiser puis optimiser » (qui correspond au « discrétiser, puis dériver » de notre expérience d'entraînement) et « optimiser puis discrétiser » :cite:`Kidger.2022`. La première livre le gradient exact du programme exécuté, la seconde approche le gradient du flot continu, et pour Euler l'écart entre ces deux gradients est du premier ordre en $h$. De toute cette sous-section, c'est l'énoncé essentiel à retenir.

<!--en:e8df48fa-->
L'exemple scalaire met simultanément en lumière ces deux gradients. Pour $\dot{x}=\theta x$, le programme d'Euler donne $x_N=(1+h\theta)^Nx_0$, d'où $\partial x_N/\partial\theta=Nh(1+h\theta)^{N-1}x_0=T\,x_N/(1+h\theta)$, et l'adjoint discret fournit $\partial\mathcal{L}/\partial\theta=T\,x_N^2/(1+h\theta)$. Pour $\theta=T=x_0=1$, on obtient $6.116$ à $N=10$, $7.244$ à $N=100$ et $7.374$ à $N=1000$, en regard de la valeur exacte $e^2=7.389$. Les écarts $1.27$, $0.145$ et $0.0148$ sont divisés par dix chaque fois que $N$ est multiplié par dix.

<!--en:1a36c9c6-->
Le champ en spirale de la :numref:`sec_mdl-odes-solvers`, $\dot{\mathbf{x}}=\mathbf A\mathbf{x}$ avec $\mathbf A=\left(\begin{smallmatrix}-0.5&-1\\1&-0.5\end{smallmatrix}\right)$, permet la même vérification en dimension deux avec chaque ingrédient sous forme explicite. Pour un champ linéaire, la matrice jacobienne vaut $\mathbf A$ en tout point, si bien que les deux récurrences écrites plus haut se confondent. Ce qu'il reste à mesurer, c'est leur erreur commune vis-à-vis du flot exact, lorsque les états, l'adjoint et la somme sont tous évalués par Euler.

<!--en:d975588e-->
Prenons pour paramètres $\boldsymbol\theta$ les éléments de $\mathbf A$ et posons $\mathcal{L}=\tfrac12\|\mathbf{x}(T)\|^2$. La trajectoire vaut $e^{\mathbf At}\mathbf{x}_0$, l'adjoint vaut $\mathbf{a}(t)=e^{\mathbf A^\top(T-t)}\mathbf{x}(T)$ (solution de $\dot{\mathbf{a}}=-\mathbf A^\top\mathbf{a}$) et, comme $\partial\mathbf{f}/\partial A_{ij}=x_j\mathbf{e}_i$, le gradient :eqref:`eq_mdl-ode-adjoint-grad` s'écrit $\partial\mathcal{L}/\partial \mathbf A=\int_0^T\mathbf{a}(t)\,\mathbf{x}(t)^\top dt$.

<!--en:6bc091a1-->
La cellule code à la main le balayage arrière :eqref:`eq_mdl-ode-discrete-adjoint` pour $T=2$. Sa première ligne de sortie le confronte à des différences finies centrées appliquées au même programme pour $N=1000$ pas, ce qui vérifie uniquement l'exactitude du code du balayage. La distance qui importe réellement est celle qui le sépare du gradient du flot exact : la cellule évalue donc l'intégrale de l'adjoint continu par la méthode des trapèzes sur $2000$ sous-intervalles, en tirant $\mathbf{a}$ et $\mathbf{x}$ de l'exponentielle matricielle, puis la compare à l'adjoint discret pour trois nombres de pas.

<!--en:5288d26e-->
Le balayage arrière coïncide avec les différences finies à environ $10^{-10}$ près, soit la précision même des différences finies. Son écart au gradient du flot continu décroît de $2.9\times10^{-2}$ à $2.8\times10^{-3}$ puis à $2.8\times10^{-4}$, soit un facteur dix chaque fois que $N$ est multiplié par dix, tout comme dans le cas scalaire.

<!--en:96b45bd4-->
### Mémoire et dérive numérique

<!--en:1ae882e5-->
L'EDO adjointe a besoin de $\mathbf{x}(t)$ à chaque pas rétrograde afin d'y évaluer la matrice jacobienne. Deux stratégies permettent de le lui fournir. On peut conserver en mémoire les états directs, comme le fait la rétropropagation usuelle, au prix d'une empreinte mémoire proportionnelle à $N$. Ou bien on peut réintégrer $\dot{\mathbf{x}}=\mathbf{f}$ à rebours à partir de $\mathbf{x}(T)$ conjointement avec $\mathbf{a}$, ce qui maintient une mémoire constante en $N$ moyennant une évaluation supplémentaire du champ par pas. Cette seconde option paraît presque trop belle, et l'exemple le plus élémentaire montre pourquoi : elle amplifie les erreurs.

<!--en:3b047a94-->
Pour $\dot{x}=-\lambda x$ avec $\lambda>0$, l'intégration à rebours résout $\dot{x}=+\lambda x$. Une erreur absolue $\delta$ sur la valeur stockée $x(T)$ est donc amplifiée en $e^{\lambda T}\delta$ lorsqu'on revient en $t=0$.

<!--en:0549bb3b-->
Quelle est l'ampleur de $\delta$ ? Imaginons un état composé de deux modes : l'un décroît au taux rapide $\lambda=50$ de l'exemple raide de la :numref:`sec_mdl-stiffness-implicit`, tandis que l'autre évolue à peine. Supposons le mode rapide orienté le long d'une diagonale afin que chaque coordonnée en contienne une part. À l'instant $T$, ce mode rapide s'est éteint, les coordonnées enregistrées sont d'ordre unité et la double précision arrondit chacune d'elles à environ $10^{-16}$. L'arrondi ignore tout des modes : une fraction de l'erreur d'arrondi se projette sur la direction rapide, d'où $\delta\approx10^{-16}$. L'état initial reconstruit s'écarte alors de la vraie valeur de $2.7\times10^{-11}$ pour $T=0.25$, de $7\times10^{-6}$ pour $T=0.5$ et de $5\times10^{5}$ pour $T=1$, dépassant l'état lui-même. Un flottant double précision porte environ seize chiffres significatifs, or le facteur $e^{50}\approx5\times10^{21}$ en exige cinq de plus. L'exercice :exref:`ex_mdl-odes-solvers-backward-reconstruction` mesure cette croissance.

<!--en:967a9b07-->
Pour la spirale, dont les valeurs propres ont pour partie réelle $-0.5$, le facteur d'amplification sur $T=2$ n'est que $e$. Mais tout flot fortement contractant vers l'avant devient fortement dilatant à rebours : la réintégration économise donc de la mémoire au prix d'une dérive numérique. En présence de champs raides, la *sauvegarde sélective des activations* (checkpointing, :numref:`subsec_mdl-checkpointing`) offre un compromis nettement plus robuste. Elle ne stocke l'état qu'en un petit nombre de points de contrôle et recalcule les états intermédiaires dans le sens direct à partir du point de contrôle précédent, sans jamais intégrer à contre-courant du flot. En plaçant un point de contrôle tous les $\sqrt N$ pas, le balayage arrière ne retient qu'environ $2\sqrt N$ états, soit $63$ au lieu de $1000$ pour $N=1000$, au seul coût d'une passe avant supplémentaire.

<!--en:8359a983-->
Nous disposons ainsi de trois voies pour obtenir un gradient. Laquelle retenir en pratique ? La rétropropagation à travers le solveur, assortie de points de contrôle lorsque la mémoire manque : elle renvoie le gradient exact du programme effectivement exécuté. L'adjoint continu représente la limite vers laquelle converge ce gradient, et la formule sur laquelle raisonner théoriquement. La réintégration à rebours de l'état ne constitue qu'un dernier recours, réservé aux champs non raides.

<!--en:bf80cdb3-->
## Flots normalisants continus

<!--en:5216900a-->
Une EDO neuronale déplace des points. Un modèle génératif entraîné par maximum de vraisemblance doit en outre indiquer la densité de probabilité de chacune de ses sorties ; suivons donc désormais l'évolution d'une densité le long du flot.

<!--en:aab8ecf9-->
### Évolution d'une densité le long d'un flot

<!--en:d9b3f234-->
Pousser des échantillons à travers un flot transforme celui-ci en générateur : il suffit de tirer $\mathbf{x}(0)$ selon une densité simple $p_0$, puis d'intégrer. Entraîner un tel générateur par maximum de vraisemblance exige de connaître la densité des points produits. Un *flot normalisant* est un réseau inversible entraîné selon ce principe, et sa densité découle de la formule de changement de variables de la :numref:`sec_mdl-joint-distributions` : pour une application différentiable inversible $\mathbf{g}$ de matrice jacobienne $\mathbf J_{\mathbf{g}}$,

<!--en:781ca0e0-->
La log-densité diminue du logarithme du facteur par lequel $\mathbf{g}$ dilate les volumes au voisinage de $\mathbf{x}$. Un flot normalisant composé d'un grand nombre de couches requiert un log-déterminant par couche et par échantillon. Or un déterminant général coûte $O(d^3)$ opérations, soit environ $2\times10^{10}$ pour les $d=3072$ composantes d'une image couleur $32\times32$. Les flots discrets restreignent par conséquent leurs couches à des matrices jacobiennes triangulaires, dont le déterminant se réduit au produit des éléments diagonaux, ou à des perturbations de bas rang de l'identité telles que $\det(\mathbf{I}+\mathbf{u}\mathbf{v}^\top)=1+\mathbf{v}^\top\mathbf{u}$. Dans les deux cas, le coût du déterminant tombe en $O(d)$.

<!--en:86f7c172-->
En temps continu, la formule se simplifie radicalement. Commençons en dimension un. Le champ $\dot{x}=\theta x$ sur $\mathbb{R}$ engendre le flot $\Phi_t(x)=e^{\theta t}x$, qui dilate tout intervalle d'un facteur $e^{\theta t}$. Une densité transportée par ce flot est divisée par ce facteur d'étirement, d'où $\log p_t(x(t))=\log p_0(x_0)-\theta t$ et $\tfrac{d}{dt}\log p_t(x(t))=-\theta$. Le scalaire $\theta$ est la matrice jacobienne $1\times1$ du champ, et donc aussi sa trace.

<!--en:99fdb001-->
La spirale nous sert de fil conducteur en dimension deux. Son flot $e^{\mathbf At}=e^{-t/2}e^{t\mathbf K}$ compose une rotation et une homothétie de rapport $e^{-t/2}$ (:numref:`sec_mdl-odes-solvers`). Tout disque est envoyé sur un disque de rayon multiplié par $e^{-t/2}$ ; son aire est donc multipliée par $e^{-t}$, tandis que la densité le long de chaque trajectoire s'accroît d'un facteur $e^{t}$. Ici, $\operatorname{tr}\mathbf A=-1$, de sorte que le taux de variation de la log-densité vaut à nouveau l'opposé de la trace. La :numref:`fig_mdl-dyn-divergence-volume` représente cette évolution à côté d'un champ conservant les aires et d'un champ dilatant : le disque le plus sombre de la spirale, en $t=1.2$, occupe $e^{-1.2}\approx0.30$ de l'aire du disque initial le plus clair.

<!--en:d39f283b-->
![Un disque d'échantillons transporté par le flot exact de trois champs linéaires, représenté en $t=0$, $0.6$ et $1.2$ (plus la teinte est sombre, plus l'instant est tardif) ; la courbe pointillée suit la trajectoire du centre. La densité le long d'une trajectoire varie d'un facteur $e^{-t\operatorname{tr}\mathbf A}$ : elle augmente lorsque le flot contracte (à gauche, la spirale), demeure constante sous le point selle conservant l'aire malgré la déformation (au milieu) et diminue lorsque le flot dilate (à droite).](../img/mdl-dyn-divergence-volume.svg)

<!--en:a7f839ca-->
### Le changement de variables instantané

<!--en:70769ca4-->
Ces deux exemples étaient linéaires, et dans chacun d'eux la log-densité variait au taux égal à l'opposé de la trace. Le cas général ne requiert qu'une propriété élémentaire des déterminants : sur un pas court, l'application de flot reste proche de l'identité, et le déterminant d'une matrice proche de l'identité est gouverné au premier ordre par sa trace.

<!--en:ecf0cd39-->
**Lemme.** *Pour toute matrice carrée $\mathbf J$, $\det(\mathbf{I}+h\mathbf J)=1+h\operatorname{tr}\mathbf J+O(h^2)$.*

<!--en:53f0f366-->
**Démonstration.** La formule des permutations (:numref:`subsec_mdl-determinant-general`) exprime le déterminant comme la somme signée, sur toutes les permutations, des produits prélevant un élément par ligne et par colonne. Toute permutation distincte de l'identité choisit au moins deux éléments hors diagonale, chacun en $O(h)$, et apporte donc une contribution en $O(h^2)$. La permutation identité contribue quant à elle pour $\prod_i(1+hJ_{ii})=1+h\sum_iJ_{ii}+O(h^2)$. $\blacksquare$

<!--en:3e83488d-->
**Proposition (changement de variables instantané).** *Soit $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},t)$ où $\mathbf{f}$ est continûment différentiable en $(\mathbf{x},t)$ et globalement lipschitzienne en $\mathbf{x}$, de sorte que chaque application de flot $\Phi_t$ est un difféomorphisme de classe $C^1$ d'inverse $C^1$ (la solution d'un champ $C^1$ dépend de façon $C^1$ de sa condition initiale :cite:`Hairer.Norsett.Wanner.1993`, et sa réciproque s'obtient en parcourant le champ à rebours). Soit $\mathbf{x}(0)\sim p_0$ pour une densité différentiable strictement positive $p_0$. Alors la densité $p_t$ de $\mathbf{x}(t)$ existe, est strictement positive et vérifie le long de chaque trajectoire* :cite:`Chen.Rubanova.Bettencourt.ea.2018`

<!--en:9f2ca7b2-->
**Démonstration.** L'existence de la densité découle de l':eqref:`eq_mdl-ode-discrete-cov` appliquée à la bijection $\Phi_t$, et sa stricte positivité du fait que $p_0$ est strictement positive et que la matrice jacobienne d'une application d'inverse différentiable est inversible. Sur un court intervalle, le flot avance selon l'application $\Phi_{t\to t+h}(\mathbf{x})=\mathbf{x}+\int_t^{t+h}\mathbf{f}(\mathbf{x}(s),s)\,ds$. En dérivant par rapport à $\mathbf{x}$ et en utilisant la continuité de $\mathbf J$, sa matrice jacobienne s'écrit $\mathbf{I}+h\mathbf J+o(h)$, où $\mathbf J=\partial\mathbf{f}/\partial\mathbf{x}$ est évaluée en $(\mathbf{x}(t),t)$ et où $o(h)$ désigne des termes négligeables devant $h$. Appliquons l':eqref:`eq_mdl-ode-discrete-cov` à cette transition et développons à l'aide du lemme, qui absorbe cette perturbation : remplacer $h\mathbf J$ par $h\mathbf J+o(h)$ ne modifie le déterminant que d'un terme en $o(h)$. Pour $h$ assez petit, ce déterminant est voisin de $1$, donc strictement positif, ce qui permet d'omettre la valeur absolue :

<!--en:66f6e58c-->
en utilisant $\log(1+u)=u+O(u^2)$. Il ne reste plus qu'à retrancher $\log p_t(\mathbf{x}(t))$, diviser par $h$ et faire tendre $h\to0$. $\blacksquare$

<!--en:533ac7dd-->
Ces hypothèses paraissent plus lourdes qu'elles ne le sont en réalité : elles demandent simplement que chaque application de flot soit une bijection lisse, ce que garantit tout champ construit avec des activations lisses et lipschitziennes comme tanh. Toute la substance de la proposition réside dans l'unique ligne reliant la log-densité à la trace.

<!--en:2ebe0b4b-->
La trace de la matrice jacobienne n'est autre que la *divergence* $\nabla\cdot\mathbf{f}$ du champ, taux local auquel le flot dilate les volumes. Là où le champ écarte les échantillons ($\operatorname{tr}\mathbf J>0$), la log-densité décroît le long de chaque trajectoire ; là où il les comprime, elle augmente. En intégrant l':eqref:`eq_mdl-ode-instant-cov` le long d'une trajectoire, il vient

<!--en:fb553e40-->
La somme couche par couche des log-déterminants d'un flot discret a laissé place à une intégrale de traces. Un modèle qui calcule cette quantité en intégrant conjointement le couple $(\mathbf{x},\log p)$ à l'aide de n'importe quel solveur d'EDO est un **flot normalisant continu** (CNF) :cite:`Chen.Rubanova.Bettencourt.ea.2018`. Il n'impose aucune restriction architecturale sur $\mathbf{f}$. Pour évaluer la densité en un point donné $\mathbf{x}(T)$, on intègre le champ à rebours depuis ce point jusqu'en $\mathbf{x}(0)$ tout en accumulant la trace en chemin, puis on évalue $p_0$ à l'arrivée. C'est ainsi que l'on calcule la vraisemblance des modèles de diffusion (:numref:`sec_diffusion-design-space`). Rien dans cette formule ne privilégie un sens d'écoulement du temps : les générateurs de la :numref:`sec_mdl-score-matching-diffusion-flow` et de la :numref:`sec_mdl-flow-matching-transport` placent le bruit à l'instant final et les données en $t=0$, et exactement la même formule s'y applique.

<!--en:f988200a-->
Pour un champ linéaire, l'intégrale de la trace vaut $t\operatorname{tr}\mathbf A$, et la comparaison de l':eqref:`eq_mdl-ode-cnf-likelihood` avec l':eqref:`eq_mdl-ode-discrete-cov` pour l'application $e^{\mathbf At}$ fournit $\log\det e^{\mathbf At}=t\operatorname{tr}\mathbf A$. Lorsque $\mathbf A=\mathbf V\boldsymbol\Lambda \mathbf V^{-1}$ est diagonalisable, cette identité découle aussi immédiatement des valeurs propres,

<!--en:8998433d-->
et la comparaison des deux formules l'établit pour toute matrice $\mathbf A$.

<!--en:df06a3de-->
La proposition suit une trajectoire à la fois. Énoncée simultanément pour la densité tout entière, cette même loi n'est autre que l'équation de continuité de la mécanique des fluides, que la :numref:`sec_mdl-fokker-planck-probability-flow` établit avec le terme supplémentaire qu'introduit le bruit.

<!--en:0ca8b110-->
### Vérification numérique de l'intégrale de la trace

<!--en:40874600-->
Un champ linéaire ne met guère la proposition à l'épreuve : sa trace est constante et l'intégrale se réduit à $t\operatorname{tr}\mathbf A$. Un champ non linéaire constitue un test autrement plus probant, car sa trace varie tout au long de la trajectoire. Considérons le champ plan $\mathbf{f}(\mathbf{x})=\mathbf W_2\tanh(\mathbf W_1\mathbf{x}+\mathbf{b}_1)$ à $8$ unités cachées et poids aléatoires. Sa matrice jacobienne et sa trace s'écrivent explicitement :

<!--en:c12583f6-->
grâce à l'invariance cyclique de la trace $\operatorname{tr}\big(\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1\big)=\operatorname{tr}\big(\mathrm{diag}(\mathbf{s})\,\mathbf W_1\mathbf W_2\big)$. La cellule intègre le couple $(\mathbf{x},\int\operatorname{tr}\mathbf J\,dt)$ par RK4 jusqu'en $T=1$ en conservant la trajectoire. Elle affiche les valeurs minimale et maximale prises par la trace en chemin, puis compare l'intégrale obtenue à $\log|\det D\Phi_T|$, où la matrice jacobienne $D\Phi_T$ de l'application de flot est évaluée par différences finies centrées sur l'application de flot elle-même.

<!--en:2b35f98d-->
La trace varie effectivement : la première ligne indique l'intervalle qu'elle parcourt le long du chemin. Sa largeur dépend du tirage des poids ; un dixième ou davantage est courant, et pour certains tirages l'intervalle encadre zéro, de sorte que le flot dilate les aires sur une portion de la trajectoire avant de les comprimer sur une autre. Pourtant, l'intégrale de la trace et le log-déterminant coïncident sur au moins huit chiffres significatifs, à la précision du solveur et des différences finies près. Rien dans la proposition ne reposait sur la linéarité.

<!--en:4394988b-->
### L'estimateur de trace de Hutchinson

<!--en:baad29a4-->
La formule donnant $\operatorname{tr}\mathbf J$ ci-dessus tirait parti de la structure à une seule couche cachée du champ. Pour un réseau général, calculer exactement la trace exige les $d$ éléments diagonaux de $\mathbf J$, soit $d$ passes en mode inverse, une par coordonnée. Le passage à la trace a déjà remplacé un déterminant en $O(d^3)$ par $d$ passes ; une projection aléatoire ramène ces $d$ passes à une seule, en renvoyant une estimation sans biais mais bruitée :cite:`Hutchinson.1989`.

<!--en:a6b9d35a-->
**Proposition (estimateur de Hutchinson).** *Pour toute matrice $\mathbf M\in\mathbb{R}^{d\times d}$ et tout vecteur aléatoire $\boldsymbol\epsilon\in\mathbb{R}^d$ vérifiant $\mathbb{E}[\boldsymbol\epsilon\boldsymbol\epsilon^\top]=\mathbf{I}$, tel qu'un vecteur gaussien centré réduit ou un vecteur de Rademacher à coordonnées indépendantes valant $\pm1$ avec équiprobabilité,*

<!--en:3074738e-->
**Démonstration.** $\mathbb{E}[\boldsymbol\epsilon^\top \mathbf M\boldsymbol\epsilon]
=\mathbb{E}[\operatorname{tr}(\mathbf M\boldsymbol\epsilon\boldsymbol\epsilon^\top)]
=\operatorname{tr}(\mathbf M\,\mathbb{E}[\boldsymbol\epsilon\boldsymbol\epsilon^\top])
=\operatorname{tr}(\mathbf M)$, par invariance cyclique et linéarité de la trace, qui commute ainsi avec l'espérance. $\blacksquare$

<!--en:1fd7b7eb-->
Cet estimateur ne sollicite $\mathbf J$ qu'à travers $\boldsymbol\epsilon^\top \mathbf J$, un unique produit vecteur-jacobienne obtenu en une passe en mode inverse à travers $\mathbf{f}$ initialisée par le vecteur sonde $\boldsymbol\epsilon$, sans jamais former la matrice jacobienne complète. Pour notre champ à une couche cachée, ce produit s'écrit explicitement

<!--en:c53f2a8c-->
et son coût équivaut sensiblement à celui d'une évaluation de $\mathbf{f}$. Un CNF calcule un tel produit à chaque évaluation du champ, si bien que le suivi de la vraisemblance ne coûte qu'une passe arrière supplémentaire par évaluation du champ. C'est la méthode baptisée FFJORD par :citet:`Grathwohl.Chen.Bettencourt.ea.2018`.

<!--en:a2050259-->
La proposition garantit que la moyenne sur les sondes converge vers la trace, mais ne dit pas à quelle vitesse – or lorsqu'on n'utilise qu'une seule sonde, toute la question est là. En posant $\mathbf S=(\mathbf J+\mathbf J^\top)/2$, une sonde de Rademacher a pour variance $2\sum_{i\ne j}S_{ij}^2$, tandis qu'une sonde gaussienne a pour variance $2\sum_{i,j}S_{ij}^2$, soit la même somme incluant la diagonale (exercice :exref:`ex_mdl-odes-solvers-hutchinson-variance`). La trace ne dépend que de la diagonale de $\mathbf J$, et le bruit d'une sonde de Rademacher ne provient que des termes hors diagonale.

<!--en:5ed4ca9a-->
Testons cet estimateur en dimension $d=50$ sur un champ dont nous savons prédire la trace : une partie aléatoire à une couche cachée de $64$ unités tanh complétée par un rappel vers l'origine, $\mathbf{f}(\mathbf{x})=\mathbf W_2\tanh(\mathbf W_1\mathbf{x}+\mathbf{b}_1)-\mathbf{x}$. Sa matrice jacobienne vaut $\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1-\mathbf{I}$, de sorte que le terme de rappel contribue pour $-50$ à la trace et la partie aléatoire pour une quantité d'ordre unité. Ce rappel ajoute également $-\boldsymbol\epsilon^\top\boldsymbol\epsilon$ à chaque estimation : pour une sonde de Rademacher, cela vaut exactement $-50$, et tout le bruit provient de la partie aléatoire. Pour une sonde gaussienne, $\boldsymbol\epsilon^\top\boldsymbol\epsilon$ fluctue lui-même aléatoirement, et les deux formules de variance chiffrent ce surcoût : elles diffèrent du terme diagonal $2\sum_iS_{ii}^2$ ; comme chaque $S_{ii}=J_{ii}$ avoisine ici $-1$, la variance d'une sonde gaussienne doit dépasser celle d'une sonde de Rademacher d'environ $2\cdot50=100$. La cellule tire $m=1000$ sondes de chaque loi et évalue chaque produit $\boldsymbol\epsilon^\top\mathbf J$ en mode inverse.

<!--en:28dcd5a5-->
Évaluons maintenant le produit vecteur-jacobienne en mode inverse $\boldsymbol\epsilon_k^\top \mathbf{J}$ au point `x` pour les $m = 1000$ sondes de Rademacher (`E`) et gaussiennes (`E_gauss`), puis comparons les estimations de trace obtenues $\boldsymbol\epsilon_k^\top \mathbf{J}\boldsymbol\epsilon_k$ ainsi que leur écart-type par sonde unique à la trace exacte `tr_tanh - d` :

<!--en:c4fc66f0-->
Les deux moyennes empiriques tombent à quelques erreurs types de la trace exacte, comme attendu pour des estimateurs sans biais. Une sonde de Rademacher présente un écart-type voisin de $5$, soit un dixième de la trace : une seule passe arrière localise la trace à dix pour cent près, là où le calcul exact exige $50$ passes. Une sonde gaussienne affiche quant à elle un écart-type d'environ $11$, et $11^2-5^2=96$, tout près de l'écart prédit de $100$. Les sondes de Rademacher ne sont jamais plus bruitées que les sondes gaussiennes, et ici elles sont nettement plus silencieuses.

<!--en:87424c23-->
Cette précision relative de dix pour cent tient toutefois à ce champ particulier et non à l'estimateur en général. Sans le terme de rappel, chaque estimation de Rademacher serait décalée d'exactement $+50$ : l'écart-type resterait égal à $5$, mais la trace serait d'ordre unité, de sorte qu'une sonde isolée ne renseignerait pratiquement pas sur elle. L'exercice :exref:`ex_mdl-odes-solvers-hutchinson-variance` examine duquel de ces deux régimes se rapproche un modèle en grande dimension.

<!--en:f0b08144-->
Calculer une vraisemblance demande plus qu'une trace ponctuelle : il faut l'intégrale $\int_0^T\operatorname{tr}\mathbf J\,dt$ le long d'une trajectoire, à raison d'une estimation par pas du solveur, et les sondes peuvent être fournies selon deux politiques : une unique sonde figée sur toute l'intégration, ou une nouvelle sonde tirée à chaque pas. À quoi faut-il s'attendre ? Une sonde figée voit la somme $\sum_nh\,\mathbf J(\mathbf x_n)$ comme une seule matrice et en estime la trace une unique fois ; son bruit reste donc celui d'une estimation unique quel que soit $N$. Des sondes renouvelées commettent à chaque pas des erreurs indépendantes pondérées par $h=1/N$, si bien que l'écart-type de leur somme décroît en $1/\sqrt N$. La cellule suivante suit une trajectoire d'Euler du même champ jusqu'à $T=1$ pour $N=10$, $100$ et $1000$ pas et répète chaque politique $200$ fois avec des sondes de Rademacher, en réutilisant le produit explicite $\boldsymbol\epsilon^\top\mathbf J$ établi plus haut.

<!--en:913446d5-->
L'intégrale exacte reste voisine de $-50$, et les moyennes des deux politiques concordent avec elle à l'erreur d'échantillonnage près : dans les deux cas, l'estimateur est sans biais. Les dispersions suivent fidèlement la prédiction : une sonde figée garde un écart-type d'environ $5$ à $6$ pour tout $N$, tandis que des sondes renouvelées descendent entre $1.5$ et $1.8$ pour $N=10$, autour de $0.5$ à $0.6$ pour $N=100$ et juste sous $0.2$ pour $N=1000$, soit à chaque ligne la dispersion de la sonde figée divisée par $\sqrt N$.

<!--en:d6fa6158-->
Les sondes renouvelées sont environ trente fois moins bruitées à $N=1000$ pour un coût identique. Pourquoi figerait-on alors la sonde ? Parce qu'une sonde figée laisse au solveur une véritable équation différentielle ordinaire. Lorsque $\boldsymbol\epsilon$ est fixé, la quantité $\boldsymbol\epsilon^\top\mathbf J(\mathbf{x})\boldsymbol\epsilon$ est une fonction déterministe et lisse de l'état : n'importe quel solveur s'applique, un schéma à taille de pas adaptative peut contrôler son erreur et les équations adjointes fournissent le gradient. Si l'on tire au contraire une nouvelle sonde à chaque évaluation, le second membre devient aléatoire, et un solveur adaptatif comparant deux évaluations pour régler son pas ne ferait que comparer deux tirages indépendants. Notre cellule n'a pu renouveler les sondes que parce que ses pas d'Euler étaient fixés d'avance. FFJORD fige la sonde et accepte ce bruit.

<!--en:9e9bfc2e-->
L'entraînement s'accommode fort bien de ce bruit, car il n'a jamais besoin d'une vraisemblance précise sur chaque exemple, seulement d'un estimateur sans biais. L'estimation entrant linéairement dans la log-vraisemblance, la log-vraisemblance estimée et son gradient sont eux aussi sans biais, et un gradient stochastique n'en demande pas davantage (:numref:`sec_mdl-stochastic-gradient-methods`). La variance des sondes se moyenne sur le mini-lot et au fil des itérations d'entraînement, exactement comme le bruit d'échantillonnage du mini-lot lui-même. Ce qu'une unique sonde figée ne saurait fournir, en revanche, c'est la vraisemblance précise d'un point individuel en évaluation : une erreur de $5$ sur une log-vraisemblance correspond à un facteur $e^5\approx150$ sur la densité ; pour l'évaluer proprement, on moyenne donc un grand nombre de sondes, on tire des sondes indépendantes sur une grille de pas fixée ou l'on calcule la trace exacte.

<!--en:879b4963-->
Dans toute cette section, le seul aléa résidait dans nos vecteurs sondes ; les trajectoires elles-mêmes restaient déterministes. Un modèle de diffusion injecte au contraire un nouveau bruit directement dans l'état à chaque pas, et des accroissements d'ordre $\sqrt{h}$ mettent en défaut les développements de Taylor sur lesquels s'appuyait cette section. Intégrer une telle équation exige un calcul différentiel propre (:numref:`sec_mdl-sdes`).

<!--en:30ac03ff-->
## Résumé

<!--en:96efdf57-->
Un bloc résiduel s'apparente à un pas d'Euler, et un champ unique intégré avec des pas de plus en plus fins définit une équation différentielle ordinaire neuronale dont le flot exact est inversible et dont le nombre de pas est délégué au solveur. Ces deux avantages ont leurs limites : sur $\mathbb{R}$, un flot préserve l'ordre, de sorte que $x\mapsto-x$ requiert une seconde dimension, et un champ entraîné à travers dix pas d'Euler ajuste le programme à dix pas, là où un entraînement via RK4 ajuste le flot continu au prix de quatre fois plus d'évaluations du champ. Le gradient d'une perte portant sur $\mathbf{x}(T)$ est donné par l'intégrale de $(\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a}$ le long de la trajectoire, où l'état adjoint $\mathbf{a}$ résout une EDO linéaire à rebours depuis $\nabla\ell(\mathbf{x}(T))$ ; la rétropropagation à travers Euler est exacte pour le programme discret et s'approche à $O(h)$ de ce gradient continu. Réintégrer l'état à rebours économise la mémoire mais amplifie toute erreur stockée d'un facteur $e^{\lambda T}$ sur un mode décroissant au taux $\lambda$. Le long d'une trajectoire, $\tfrac{d}{dt}\log p_t=-\operatorname{tr}\mathbf J$, substituant une trace au déterminant exigé par un flot discret. L'estimateur de Hutchinson évalue cette trace en un seul produit vecteur-jacobienne par sonde, sans biais mais avec un bruit que l'entraînement moyenne sur les mini-lots, contrairement à l'évaluation isolée d'une vraisemblance.

<!--en:2294243a-->
## Exercices

<!--en:858e94b6-->
1. [code] **Ce qu'un flot ne peut pas représenter.** ● Deux trajectoires d'un champ de constante de Lipschitz $L$ vérifient $e^{-Lt}\|\mathbf{x}-\mathbf{y}\|\le\|\Phi_t(\mathbf{x})-\Phi_t(\mathbf{y})\|\le e^{Lt}\|\mathbf{x}-\mathbf{y}\|$ (exercice :exref:`ex_mdl-odes-solvers-trajectory-separation` de la :numref:`sec_mdl-odes-solvers`), et la :numref:`subsec_mdl-flow-order` a montré qu'aucun flot sur $\mathbb{R}$ ne peut inverser l'ordre :cite:`Dupont.Doucet.Teh.2019`.
    1. Soit $d=1$. Utilisez la borne inférieure pour donner une seconde démonstration de la croissance stricte de $\Phi_T$, et montrez que $\Phi_T(1)-\Phi_T(-1)\ge2e^{-LT}$. Lequel de ces deux énoncés – préservation de l'ordre ou minoration de la distance – découle de la proposition du texte, et lequel requiert cette borne quantitative ?
    1. L'exemple d'entraînement envoie les points $(0,\pm1)$ du cercle, distants de $2$, sur $(1.5,\pm0.4)$, distants de $0.8$. Montrez que le flot exact au temps $T$ d'un champ de constante de Lipschitz $L$ ne peut y parvenir que si $LT\ge\ln2.5\approx0.92$, tandis que le grand axe, étiré de $2$ à $2.4$, n'impose que $LT\ge\ln1.2$. Un champ tanh à une couche cachée vérifie $L\le\|\mathbf W_2\|_2\|\mathbf W_1\|_2$ car $\tanh$ est $1$-lipschitzienne. Calculez cette borne pour le champ entraîné avec RK4 et vérifiez l'inégalité.
    1. Plongez $\mathbb{R}$ dans $\mathbb{R}^2$ via $x\mapsto(x,0)$. Montrez que tout champ linéaire $\dot{\mathbf{x}}=\mathbf C\mathbf{x}$ dont l'application de flot au temps un envoie $(x,0)$ sur $(-x,0)$ pour tout $x$ vérifie $e^{\mathbf C}=-\mathbf{I}$. *Indication : une valeur propre $-1$ de $e^{\mathbf C}$ provient d'une valeur propre $\mu$ de $\mathbf C$ telle que $e^{\mu}=-1$, qui n'est pas réelle.* Trouvez un tel champ dont les trajectoires soient des ellipses et non des cercles.
    1. Modifiez la cellule d'entraînement afin d'ajuster l'application $x\mapsto-x$ sur $64$ points régulièrement espacés de $[-1,1]$ avec un champ de dimension d'entrée et de sortie égale à $1$ et $N=10$ pas d'Euler. Que produit le modèle entraîné, et pourquoi la perte se stabilise-t-elle à une valeur que vous pouvez prédire avant même l'entraînement ? Répétez l'expérience avec un champ en dimension $2$, des entrées $(x,0)$ et une perte ne portant que sur la première coordonnée.
    1. Entraînez une nouvelle fois le modèle unidimensionnel avec $N=1$ et $h=1$, puis évaluez-le avec $N=1$ ainsi qu'avec $N=100$ pas de taille $h=0.01$. Reliez ces deux résultats à la proposition et à la condition $hL<1$.
   :exlabel:`ex_mdl-odes-solvers-flow-expressivity`

<!--en:673b0e48-->
1. **Adjoint en présence d'un coût cumulé.** ● Les équations adjointes :eqref:`eq_mdl-ode-adjoint` et :eqref:`eq_mdl-ode-adjoint-grad` traitent une perte ne portant que sur le point final. Des termes de régularisation tels que l'énergie cinétique $\int_0^T\|\mathbf{f}(\mathbf{x}(t),\boldsymbol\theta,t)\|^2\,dt$ introduite par :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` accumulent un coût tout au long de la trajectoire. Posons

   $$
   \mathcal{L} = \ell_T(\mathbf{x}(T)) + \int_0^T \ell(\mathbf{x}(t), \boldsymbol\theta, t)\,dt .
   $$

    1. Étendez la démonstration variationnelle de l':eqref:`eq_mdl-ode-adjoint` pour montrer que l'EDO adjointe acquiert un terme source, $\dot{\mathbf{a}} = -(\partial\mathbf{f}/\partial\mathbf{x})^\top\mathbf{a} - \nabla_{\mathbf{x}}\ell$ avec $\mathbf{a}(T) = \nabla\ell_T(\mathbf{x}(T))$, et que $\partial\mathcal{L}/\partial\boldsymbol\theta = \int_0^T \big((\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a} + \nabla_{\boldsymbol\theta}\ell\big)\,dt$.
    1. :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` adjoignent plutôt à l'état une coordonnée supplémentaire $E$ vérifiant $\dot{E} = \ell$ et $E(0) = 0$, puis ajoutent $E(T)$ à la perte terminale. Appliquez l':eqref:`eq_mdl-ode-adjoint` à l'état augmenté $(\mathbf{x},E)$ et montrez que l'on retrouve exactement les équations de (a).
    1. Pour l'énergie cinétique, $\ell = \|\mathbf{f}\|^2$. Écrivez $\nabla_{\mathbf{x}}\ell$ sous la forme d'un produit vecteur-jacobienne. Combien de passes en mode inverse à travers $\mathbf{f}$ un pas de l'EDO adjointe exige-t-il alors ?
   :exlabel:`ex_mdl-odes-solvers-running-loss-adjoint`

<!--en:7e8e8432-->
1. [code] **Reconstruction à rebours de la trajectoire.** ● L'adjoint continu peut éviter de stocker les états directs en intégrant $\mathbf{x}(t)$ à rebours depuis $\mathbf{x}(T)$ parallèlement à $\mathbf{a}(t)$. La :numref:`sec_mdl-adjoint-method` a montré qu'un mode décroissant au taux $\lambda$ amplifie alors une erreur $\delta$ affectant la valeur stockée $\mathbf{x}(T)$ jusqu'à $e^{\lambda T}\delta$.
    1. Soit $\mathbf R$ la rotation d'angle $0.6$ radian et posons $\mathbf C=\mathbf R\,\mathrm{diag}(-50,-1)\,\mathbf R^\top$. Intégrez $\dot{\mathbf{x}}=\mathbf C\mathbf{x}$ depuis $(1,1)$ jusqu'à l'instant $T$ en $2000$ pas de RK4 (`solve` avec `rk4_step`), puis intégrez à rebours à partir du résultat pendant la même durée en passant un horizon négatif. Relevez l'erreur de reconstruction pour $T=0.25$, $0.5$, $1$ et $2$, et comparez sa croissance à $e^{50T}\delta$. Quelle valeur de $\delta$ s'ajuste aux mesures ? Pourquoi est-elle plus proche de $10^{-17}$ que de la valeur $10^{-16}$ citée dans le texte ? *Indication : quelle est la taille des coordonnées de $\mathbf{x}(T)$ ?*
    1. Répétez l'expérience directement avec $\mathrm{diag}(-50,-1)$. À partir de $T=0.5$, cette matrice reconstruit l'état initial avec une précision bien supérieure à celle obtenue pour $\mathbf C$. Pourquoi ?
    1. La sauvegarde sélective des activations (:numref:`subsec_activation_checkpointing`) stocke l'état au début de chaque segment de la trajectoire. Un schéma hybride reconstruit les états à l'intérieur d'un segment par intégration à rebours depuis le point de contrôle situé à la fin de ce segment. Pour la matrice $\mathbf C$ de (a), quelle est la durée maximale d'un segment permettant de maintenir la dérive $e^{50T}\delta$ (avec $\delta=10^{-16}$) sous $10^{-8}$ ?
   :exlabel:`ex_mdl-odes-solvers-backward-reconstruction`

<!--en:d7fbb18e-->
1. **Log-déterminant d'un pas résiduel.** ●● Le changement de variables instantané :eqref:`eq_mdl-ode-instant-cov` résulte d'un passage à la limite de pas infinitésimaux. Un pas résiduel fini $F(\mathbf{x})=\mathbf{x}+\mathbf{g}(\mathbf{x})$ requiert son log-déterminant exact, comme dans les réseaux résiduels inversibles proposés par :citet:`Behrmann.Grathwohl.Chen.ea.2019`.
    1. Supposons $\mathbf{g}$ lipschitzienne de constante $c<1$. Pour $d=1$, l'argument d'une ligne de la :numref:`subsec_mdl-flow-order` (un pas d'Euler est strictement croissant dès que $hL<1$) montre que $F$ est strictement croissante, donc injective. En dimension $d$ générale, réécrivez $F(\mathbf{x})=\mathbf{y}$ sous la forme d'une équation de point fixe en $\mathbf{x}$ et appliquez le théorème du point fixe de Banach, comme dans la démonstration de Picard-Lindelöf, pour établir que $F$ est une bijection de $\mathbb{R}^d$. À quelle vitesse l'itération de point fixe converge-t-elle ?
    1. Montrez que $\|\mathbf J_{\mathbf{g}}\|\le c$, où $\mathbf J_{\mathbf{g}}$ désigne la matrice jacobienne de $\mathbf{g}$, et utilisez les valeurs propres de $\mathbf J_{\mathbf{g}}$ pour démontrer que

       $$
       \log\det(\mathbf{I} + \mathbf J_{\mathbf{g}})
       = \sum_{k=1}^\infty \frac{(-1)^{k+1}}{k}\operatorname{tr}\big(\mathbf J_{\mathbf{g}}^k\big).
       $$

    1. Pour un pas d'Euler, $\mathbf{g}=h\mathbf{f}$ et $\mathbf J_{\mathbf{g}}=h\mathbf J$. Comparez $\log\det(\mathbf{I}+h\mathbf J)$ au terme $h\operatorname{tr}\mathbf J$ qu'accumule l':eqref:`eq_mdl-ode-cnf-likelihood` à chaque pas. Quel est l'ordre de grandeur de leur écart sur un pas, puis au total sur $T/h$ pas ?
    1. L'estimateur de Hutchinson :eqref:`eq_mdl-ode-hutchinson` approche $\operatorname{tr}(\mathbf J_{\mathbf{g}}^k)$ par $\boldsymbol{\epsilon}^\top \mathbf J_{\mathbf{g}}^k\boldsymbol{\epsilon}$. Combien de produits vecteur-jacobienne par sonde coûte la série tronquée à l'ordre $K$ ?
   :exlabel:`ex_mdl-odes-solvers-residual-logdet`

<!--en:ffb74c1c-->
1. [code] **Variance de l'estimateur de Hutchinson.** ● L'estimateur :eqref:`eq_mdl-ode-hutchinson` approche $\operatorname{tr}\mathbf M$ par $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}$ à l'aide d'une sonde unique $\boldsymbol{\epsilon}$. Posons $\mathbf S=(\mathbf M+\mathbf M^\top)/2$, de sorte que $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}=\boldsymbol{\epsilon}^\top \mathbf S\boldsymbol{\epsilon}$.
    1. Montrez que la variance de $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}$ vaut $2\|\mathbf S\|_F^2$ pour des sondes gaussiennes et $2\sum_{i\neq j}S_{ij}^2$ pour des sondes de Rademacher. Pour quelles matrices une unique sonde de Rademacher est-elle exacte ?
    1. Formez explicitement la matrice jacobienne $\mathbf J=\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1-\mathbf{I}$ du champ muni du rappel, à partir des poids et du point d'évaluation de l'expérience de Hutchinson (il s'agit d'une matrice $50\times50$). Calculez les deux variances théoriques et comparez leurs racines carrées aux deux écarts-types empiriques à une sonde affichés par l'expérience. De combien de sondes chaque loi a-t-elle besoin pour atteindre une erreur type de $0.01$ ?
    1. Dans un CNF, $\mathbf M$ est la matrice jacobienne $\partial\mathbf{f}/\partial\mathbf{x}$ en dimension $d$. Supposons que tous ses éléments aient un ordre de grandeur comparable. Comment l'erreur type relative $\sqrt{\textrm{Var}}/|\operatorname{tr}\mathbf M|$ d'une sonde varie-t-elle avec $d$ lorsque les éléments diagonaux partagent tous le même signe, puis lorsque leurs signes sont aléatoires ?
    1. Lors de l'entraînement, chacun des $B$ exemples d'un mini-lot possède sa propre trajectoire et sa propre sonde figée. Comment le bruit affectant la log-vraisemblance moyenne dépend-il de $B$ ? Pour quelle taille de mini-lot $B$ égale-t-il le bruit obtenu sur un seul point avec des sondes renouvelées sur $N=100$ pas ?
   :exlabel:`ex_mdl-odes-solvers-hutchinson-variance`

<!--en:f0af9483-->
1. [code] **Adjoints discret et continu.** ●● La rétropropagation à travers un solveur dérive exactement le programme exécuté, tandis qu'un solveur appliqué à l'EDO adjointe :eqref:`eq_mdl-ode-adjoint` approche le gradient du flot exact :cite:`Kidger.2022`. Comparez pas à pas ces deux récurrences pour un champ autonome de matrice jacobienne $\mathbf J(\mathbf{x})=\partial\mathbf{f}/\partial\mathbf{x}$ et d'états directs $\mathbf{x}_n$.
    1. Pour Euler explicite, l'adjoint discret :eqref:`eq_mdl-ode-discrete-adjoint` calcule $\mathbf{a}_n=(\mathbf{I}+h\mathbf J(\mathbf{x}_n))^\top\mathbf{a}_{n+1}$, tandis qu'un pas d'Euler explicite appliqué à l'EDO adjointe entre $t_{n+1}$ et $t_n$ calcule $\mathbf{a}_n=\mathbf{a}_{n+1}+h\mathbf J(\mathbf{x}_{n+1})^\top\mathbf{a}_{n+1}$. Majorez la différence entre ces deux mises à jour pour un champ lisse $\mathbf{f}$. Pour un champ linéaire, elles coïncident, et le texte a indiqué que l'écart au gradient du flot continu se ramène alors à l'erreur propre d'Euler. Précisez cet énoncé sur le programme scalaire $x_N=(1+h\theta)^Nx_0$ : montrez que la récurrence calcule le gradient $T\,x_N^2/(1+h\theta)$ trouvé dans le texte, et que celui-ci vaut $T\,x(T)^2\big(1-h\theta(1+\theta T)\big)+O(h^2)$.
    1. Dérivez un pas de Heun $\mathbf{x}_{n+1}=\mathbf{x}_n+\tfrac{h}{2}\big[\mathbf{f}(\mathbf{x}_n)+\mathbf{f}(\mathbf{u}_n)\big]$, où $\mathbf{u}_n=\mathbf{x}_n+h\mathbf{f}(\mathbf{x}_n)$, afin d'obtenir sa récurrence adjointe discrète. Montrez que cette récurrence correspond à un pas de Heun appliqué à l'EDO adjointe de $t_{n+1}$ vers $t_n$ dans lequel $\mathbf J(\mathbf{x}_{n+1})$ est remplacée par $\mathbf J(\mathbf{u}_n)$. À quel ordre en $h$ ces deux mises à jour diffèrent-elles ?
    1. Pour un champ linéaire $\mathbf{f}(\mathbf{x})=\mathbf A\mathbf{x}$, un pas de RK4 multiplie l'état par $R(h\mathbf A)$, où $R(z)=1+z+z^2/2+z^3/6+z^4/24$ désigne la fonction de stabilité de RK4 (:numref:`sec_mdl-euler-runge-kutta` ; l'exercice :exref:`ex_mdl-odes-solvers-rotating-modes` de cette section l'étudie sur l'axe imaginaire). Montrez que l'adjoint discret de RK4 coïncide avec un pas de RK4 appliqué à l'EDO adjointe.
    1. Remplacez le pas d'Euler de `loss_and_grad_unrolled` par un pas de RK4 et calculez le gradient de la perte déroulée par différences finies centrées plutôt que par un balayage arrière écrit à la main. Mesurez son écart au gradient adjoint continu `g_cont` pour $N=5$, $10$, $20$, $40$ et $80$ pas. La méthode des trapèzes qui évalue `g_cont` n'utilisant que `n_quad = 2000` sous-intervalles (précise à environ $10^{-7}$ seulement), raffinez-la au préalable. Quelle pente observez-vous ? De quel ordre de convergence hérite le gradient calculé à travers un solveur d'ordre $p$ ?
   :exlabel:`ex_mdl-odes-solvers-re-derive-adjoint-equations`

<!--en:cd6fda23-->
1. [code] **Formule de Liouville.** ●● Le changement de variables instantané suivait la densité le long d'une trajectoire. Cet exercice en propose une seconde démonstration en passant par la matrice jacobienne $\mathbf M(t)=D\Phi_t(\mathbf{x}_0)$ de l'application de flot elle-même.
    1. Dérivez $\tfrac{d}{dt}\Phi_t(\mathbf{x}_0)=\mathbf{f}(\Phi_t(\mathbf{x}_0),t)$ par rapport à $\mathbf{x}_0$ pour établir l'équation variationnelle $\dot{\mathbf M}=\mathbf J(\mathbf{x}(t),t)\,\mathbf M$ de condition initiale $\mathbf M(0)=\mathbf{I}$.
    1. Démontrez la formule de Jacobi $\tfrac{d}{dt}\det \mathbf M=\operatorname{tr}(\mathbf M^{-1}\dot{\mathbf M})\det \mathbf M$ pour toute matrice inversible dérivable $\mathbf M(t)$. *Indication : écrivez $\det \mathbf M(t+h)=\det \mathbf M(t)\,\det\big(\mathbf{I}+h\mathbf M^{-1}\dot{\mathbf M}+O(h^2)\big)$ et appliquez le lemme.*
    1. Déduisez-en que $\log|\det D\Phi_T(\mathbf{x}_0)|=\int_0^T\operatorname{tr}\mathbf J(\mathbf{x}(t),t)\,dt$, puis établissez l':eqref:`eq_mdl-ode-cnf-likelihood` à partir de la formule discrète de changement de variables :eqref:`eq_mdl-ode-discrete-cov` appliquée à la bijection $\Phi_T$. Pour un champ linéaire, on retrouve la formule :eqref:`eq_mdl-ode-jacobi`.
    1. Intégrez $\dot{\mathbf M}=\mathbf J\mathbf M$ par RK4 conjointement avec le champ tanh à $8$ unités de la :numref:`sec_mdl-continuous-normalizing-flows`, dans la cellule vérifiant l'intégrale de la trace (avant que l'expérience de Hutchinson ne réutilise les noms de variables de ses poids), et comparez $\log|\det \mathbf M(1)|$ à l'intégrale de la trace et au log-déterminant affichés par cette cellule.
   :exlabel:`ex_mdl-neural-odes-liouville`

<!--en:d7268f3f-->
[Discussions](https://d2l.discourse.group/t/36868)

<!--en:089815a4-->
EDO neuronales, sensibilité adjointe et flots continus<br>**ResNet à profondeur continue · EDO adjointe de Pontryagin · règle de la trace de Liouville · FFJORD de Hutchinson**

<!--en:7b8ccb28-->
::: {.slide title="Pourquoi les flots normalisants discrets se heurtent à un mur en O(d³)"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:c0c27b4b-->
Entraîner une couche discrète inversible $\mathbf{g} : \mathbb{R}^d \to \mathbb{R}^d$ par maximum de vraisemblance exige son déterminant jacobien :

<!--en:adfa5c5d-->
- **Le mur du déterminant en $O(d^3)$ :** pour une image RVB $32 \times 32$ ($d = 3072$), évaluer $\det\mathbf{J}_{\mathbf{g}}$ coûte $\approx 2 \times 10^{10}$ FLOP par couche, imposant des architectures triangulaires ou à couplage.

<!--en:110c1108-->
- **L'échappatoire du temps continu :** remplacer les couches discrètes par $\dot{\mathbf{x}} = \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ transforme $\log|\det\mathbf{J}|$ en l'intégrale de **trace** $-\int_0^T \operatorname{tr}(\mathbf{J})\,dt$, estimée sans biais en 1 seul VJP.

<!--en:8aae0207-->
::: {.slide title="Les réseaux résiduels comme discrétisations d'Euler explicite"}

<!--en:9d2ab3cf-->
[Des ResNet aux EDO]{.kicker}

<!--en:e1dec338-->
Placer un bloc résiduel en regard d'un pas d'Euler explicite révèle qu'un ResNet est un système dynamique discrétisé au pas unité $h = 1$ :

<!--en:5ab5a57a-->
- **Bloc résiduel discret ($l = 0, \ldots, L-1$) :**
  $$\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}_{\boldsymbol{\theta}_l}(\mathbf{x}_l)$$

<!--en:e82272b9-->
- **Pas d'Euler explicite ($t_n = nh$) :**
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}(\mathbf{x}_n, t_n)$$

<!--en:d697a073-->
- **Écart qualitatif entre pas discret et flot :** sur $\dot{x} = -x$, le flot exact $\Phi_t(x) = e^{-t}x$ est une bijection lisse pour tout $t \in \mathbb{R}$, alors qu'un pas d'Euler de taille $h = 1$ envoie $x \mapsto x - x = 0$, écrasant tout $\mathbb{R}$ sur l'origine.

<!--en:a6b72098-->
::: {.slide title="La limite des EDO neuronales : quatre gains et quatre pièges"}

<!--en:e87e59a5-->
[Le modèle continu]{.kicker}

<!--en:14312d2d-->
Le passage à la limite continue $\mathbf{x}(T) = \mathbf{x}_0 + \int_0^T \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}(t), t)\,dt$ offre quatre gains théoriques assortis de quatre écueils pratiques :

<!--en:a30a93f2-->
- **1. Flot bijectif $\Phi_T$** $\leftrightarrow$ l'absence de croisement fige l'ordre en 1D.

<!--en:dd33f6ba-->
- **2. Solveur adaptatif en inférence** $\leftrightarrow$ un entraînement Euler grossier ajuste un programme discret.

<!--en:7418d847-->
- **3. EDO adjointe en mémoire $O(1)$** $\leftrightarrow$ réintégrer l'état à rebours amplifie les arrondis d'un facteur $e^{\lambda T}$.

<!--en:decef7ec-->
- **4. Vraisemblance par la trace $-\operatorname{tr}(\mathbf{J})$** $\leftrightarrow$ les sondes de Hutchinson ajoutent une variance de Monte-Carlo.

<!--en:1109e72b-->
::: {.slide title="Piège 1 : les flots continus sur la droite préservent l'ordre"}

<!--en:00351b3f-->
[Expressivité topologique]{.kicker}

<!--en:795a5d87-->
Comme les trajectoires d'une EDO lipschitzienne ne peuvent se croiser dans l'espace-temps, une EDO neuronale 1D est strictement moins expressive qu'un bloc résiduel à 1 pas :

<!--en:c6a0cba0-->
- **Monotonie stricte sur $\mathbb{R}$ :** si $x < y$, leurs trajectoires sous $\dot{z} = f(z, t)$ ne peuvent jamais se rencontrer (par unicité de Picard-Lindelöf appliquée à rebours depuis tout croisement), d'où $\Phi_T(x) < \Phi_T(y)$ pour tout $T > 0$.

<!--en:9ddf84aa-->
- **Échec de la réflexion $x \mapsto -x$ en 1D :** échanger $-1$ et $+1$ inverse l'ordre. Un pas résiduel discret $x + f(x)$ avec $f(x) = -2x$ réalise $x \mapsto -x$ car $hL = 2 > 1$ saute par-dessus le point de croisement.

<!--en:48e010a7-->
- **Solution par augmentation 2D :** le plongement $x \mapsto (x, 0) \in \mathbb{R}^2$ suivi de la rotation $\dot{\mathbf{x}} = \pi\mathbf{K}\mathbf{x}$ donne $\Phi_1 = e^{\pi\mathbf{K}} = -\mathbf{I}$, amenant $(x, 0) \to (-x, 0)$ par des demi-cercles disjoints.

<!--en:4505c23d-->
::: {.slide title="Discrétiser puis optimiser : entraîner à travers un solveur"}

<!--en:aec61804-->
[Protocole d'entraînement]{.kicker}

<!--en:31dc0fee-->
Pour envoyer $64$ points du cercle unité sur une ellipse centrée en $(1.5, 0)$ de demi-axes $(1.2, 0.4)$, on entraîne un réseau `tanh` à 32 unités par rétropropagation directe à travers $N = 10$ pas déroulés ($h = 0.1$) d'**Euler** ou de **RK4** :

<!--en:87472d31-->
Mesurés sur l'objectif à 10 pas ayant servi à l'entraînement, les deux modèles réduisent l'erreur quadratique moyenne finale de $O(1)$ à moins de $10^{-5}$.

<!--en:365e1832-->
::: {.slide title="Piège 2 : a-t-on appris un flot continu ou un programme ?"}

<!--en:50dded7f-->
[Raffinement en inférence]{.kicker}

<!--en:6069aa9b-->
Que se passe-t-il lorsqu'on évalue les champs appris avec des pas plus fins ($N = 100$ et $N = 1000$, à horizon $Nh = 1$) afin d'approcher leur vrai flot continu au temps 1, ou lorsqu'on teste l'inversibilité aller-retour ?

<!--en:8f14f44b-->
- **Euler a appris un programme à 10 pas :** raffiner le pas *dégrade* le réseau entraîné avec Euler (l'erreur bondit de $9 \times 10^{-4}$ à $2 \times 10^{-2}$), car ses poids compensaient l'erreur de troncature grossière à $h = 0.1$.

<!--en:801b1b5b-->
- **RK4 a appris un véritable flot :** 10 pas de RK4 étant déjà exacts à la précision de travail, l'erreur finale demeure stable (autour de $10^{-3}$) pour $N \in \{10, 100, 1000\}$.

<!--en:58243b4e-->
- **Erreur d'aller-retour discret :** enchaîner $N$ pas d'Euler directs puis $N$ pas d'Euler rétrogrades manque $\mathbf{x}_0$ d'une erreur en $O(h) = O(1/N)$ ($5.5 \times 10^{-2} \to 5.5 \times 10^{-4}$).

<!--en:0d3a0d4e-->
::: {.slide title="Trois paradigmes d'entraînement des champs vectoriels continus"}

<!--en:1498b5e7-->
[Compromis de calcul]{.kicker}

<!--en:b9133b2a-->
- **Euler explicite déroulé ($N = 10$) :** coûte $10$ évaluations avant $+ 10$ arrière et une mémoire en $O(N)$, mais s'ajuste à la discrétisation grossière à 10 pas (raffiner $N$ en test accroît l'erreur).

<!--en:fbecd518-->
- **RK4 classique déroulé ($N = 10$) :** coûte $40$ évaluations avant $+ 40$ arrière et épouse le flot continu à $O(h^4)$ près sur tout solveur de test.

<!--en:3732bd81-->
- **Score matching et flow matching (§§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}) :** régressent directement sur des cibles analytiques en **1 évaluation avant + 1 arrière** et une mémoire en $O(1)$, sans solveur d'EDO dans la boucle d'entraînement.

<!--en:1240b7f9-->
::: {.slide title="Rétropropagation continue : l'état adjoint a(t)"}

<!--en:7136f201-->
[La méthode de l'adjoint]{.kicker}

<!--en:5ef57e8d-->
Dans un réseau discret, la différentiation automatique en mode inverse propage la sensibilité $\mathbf{a}_l = \frac{\partial\mathcal{L}}{\partial\mathbf{x}_l}$ de la couche $l+1$ vers la couche $l$. En temps continu, on suit l'**état adjoint** à chaque instant $t \in [0, T]$ :

<!--en:4c731ce5-->
- **Exemple scalaire résolu ($\dot{x} = \theta x$, $x(0) = x_0$, $\mathcal{L} = \frac{1}{2}x(T)^2$) :**
  - **Dérivation directe :** comme $x(T) = e^{\theta T}x_0$, $\frac{\partial\mathcal{L}}{\partial\theta} = x(T)\frac{\partial x(T)}{\partial\theta} = T\,x(T)^2$ ($= e^2 \approx 7.389$ pour $\theta = T = x_0 = 1$).
  - **Point de vue adjoint :** une perturbation d'état $\delta x(t)$ à l'instant $t$ est amplifiée par le flot restant $e^{\theta(T-t)}$ jusqu'en $T$, d'où $a(t) = e^{\theta(T-t)}x(T)$, solution de l'EDO rétrograde $\dot{a}(t) = -\theta a(t)$.

<!--en:23fef549-->
::: {.slide title="Géométrie de l'adjoint scalaire : produit constant a(t)x(t)"}

<!--en:dcd3b746-->
[Géométrie de l'adjoint]{.kicker}

<!--en:f47ab2d5-->
Une perturbation $\delta\theta$ du paramètre modifie la vitesse à l'instant $t$ de $\frac{\partial f}{\partial\theta}\delta\theta = x(t)\delta\theta$, et l'adjoint $a(t)$ convertit cette impulsion locale en son impact final sur $\mathcal{L}$ :

<!--en:e18ecb4d-->
- **Croissance directe de l'état :** $x(t) = e^{\theta t}x_0$ croît exponentiellement de $t = 0$ à $T$.

<!--en:9ae4bb02-->
- **Croissance rétrograde de l'adjoint :** $a(t) = e^{\theta(T-t)}x(T)$ croît à rebours de $T$ vers $0$ (et décroît lorsqu'on le lit de gauche à droite).

<!--en:58c0ff51-->
- **Compensation exacte dans le produit :**
  $$\frac{\partial\mathcal{L}}{\partial\theta} = \int_0^T a(t)\,\frac{\partial f}{\partial\theta}(x(t), \theta)\,dt = \int_0^T x(T)^2\,dt = T\,x(T)^2$$

<!--en:c5422a85-->
::: {.slide title="Équations adjointes continues de Pontryagin"}

<!--en:d0c01ef8-->
[Théorème général]{.kicker}

<!--en:0ba99427-->
Pour $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)$ et une perte terminale $\mathcal{L} = \ell(\mathbf{x}(T))$, l'adjoint $\mathbf{a}(t) = \frac{\partial\mathcal{L}}{\partial\mathbf{x}(t)}$ et le gradient par rapport aux paramètres s'obtiennent à rebours depuis $\mathbf{a}(T) = \nabla\ell(\mathbf{x}(T))$ :

<!--en:64fb8d88-->
- **Un VJP par pas :** les deux produits sont des produits vecteur-jacobienne standard en mode inverse initialisés par $\mathbf{a}(t)$, sans jamais assembler la matrice jacobienne $d \times d$.

<!--en:120cf72e-->
::: {.slide title="Démonstration variationnelle des équations adjointes continues"}

<!--en:5d5ccc2a-->
[Établissement]{.kicker}

<!--en:ae603824-->
D'où viennent le signe moins et la jacobienne transposée $-(\frac{\partial\mathbf{f}}{\partial\mathbf{x}})^\top$ dans l'EDO adjointe rétrograde ?

<!--en:ab6a3122-->
1. **Linéariser une perturbation des paramètres ($\delta\boldsymbol{\theta}$) :** dériver $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)$ décrit l'évolution de la perturbation de trajectoire $\delta\mathbf{x}(t)$ depuis $\delta\mathbf{x}(0) = \mathbf{0}$ :
   $$\delta\dot{\mathbf{x}}(t) = \frac{\partial\mathbf{f}}{\partial\mathbf{x}}\,\delta\mathbf{x}(t) + \frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\,\delta\boldsymbol{\theta}$$

<!--en:001f8da6-->
2. **Dériver le produit scalaire $\mathbf{a}(t)^\top\delta\mathbf{x}(t)$ :** par la règle du produit, choisir $\dot{\mathbf{a}} = -(\frac{\partial\mathbf{f}}{\partial\mathbf{x}})^\top\mathbf{a}$ annule identiquement les termes de couplage d'état :
   $$\frac{d}{dt}\left(\mathbf{a}^\top\delta\mathbf{x}\right) = \dot{\mathbf{a}}^\top\delta\mathbf{x} + \mathbf{a}^\top\delta\dot{\mathbf{x}} = -\mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\delta\mathbf{x} + \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\delta\mathbf{x} + \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\delta\boldsymbol{\theta} = \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\delta\boldsymbol{\theta}$$

<!--en:642205c9-->
3. **Intégrer de $0$ à $T$ :** utiliser $\delta\mathbf{x}(0) = \mathbf{0}$ et $\mathbf{a}(T)^\top\delta\mathbf{x}(T) = \delta\mathcal{L}$ donne $\delta\mathcal{L} = \left(\int_0^T \mathbf{a}(t)^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\,dt\right)\delta\boldsymbol{\theta}$.

<!--en:dd12bc7a-->
::: {.slide title="Discrétiser puis optimiser face à optimiser puis discrétiser"}

<!--en:e06cfaa8-->
[Adjoint discret et adjoint continu]{.kicker}

<!--en:d4585228-->
- **Discrétiser puis optimiser (rétropropagation) :** dérive exactement le programme d'Euler à $N$ pas via $\mathbf{a}_n = (\mathbf{I} + h\mathbf{J}(\mathbf{x}_n))^\top\mathbf{a}_{n+1}$ (avec un point de contrôle tous les $\sqrt{N}$ pas, ne conservant qu'environ $2\sqrt{N}$ états).

<!--en:3ab86c91-->
- **Optimiser puis discrétiser (adjoint continu) :** intègre $\dot{\mathbf{a}} = -\mathbf{J}^\top\mathbf{a}$ à rebours ; si $\mathbf{x}(t)$ est réintégré à rebours sans points de contrôle, un mode contractant $\lambda = 50$ amplifie l'arrondi `fp64` d'un facteur $e^{50T} \approx 5 \times 10^{21}$.

<!--en:42592fb6-->
::: {.slide title="Mesurer l'écart entre adjoints discret et continu en 2D"}

<!--en:1b718c47-->
[Vérification numérique]{.kicker}

<!--en:07cedd21-->
Sur la spirale plane $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ munie de la perte $\mathcal{L} = \frac{1}{2}\|\mathbf{x}(T)\|^2$ en $T = 2$, l'intégrale de l'adjoint continu s'écrit $\frac{\partial\mathcal{L}}{\partial\mathbf{A}} = \int_0^T \mathbf{a}(t)\mathbf{x}(t)^\top\,dt$ :

<!--en:d7204d29-->
::: {.slide title="Piège 3 : l'intégration à rebours amplifie la dérive d'un facteur e^(λT)"}

<!--en:0b618086-->
[Mémoire face à la dérive numérique]{.kicker}

<!--en:29a0a0e2-->
Évaluer la matrice jacobienne $\mathbf{J}(\mathbf{x}(t))$ durant la passe adjointe rétrograde requiert les états directs $\mathbf{x}(t)$. Que se passe-t-il si l'on efface la trace avant pour réintégrer $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, t)$ à rebours depuis $\mathbf{x}(T)$ en mémoire $O(1)$ ?

<!--en:cd8dfc72-->
- **Contractant vers l'avant = explosif à rebours :** un mode direct stable $\dot{x} = -\lambda x$ ($\lambda > 0$) devient un mode rétrograde instable $\dot{x} = +\lambda x$ lorsqu'on l'intègre de $T$ vers $0$.

<!--en:91ce63f4-->
- **Amplification catastrophique de l'arrondi Float64 :** sur un mode raide $\lambda = 50$, un arrondi `float64` d'amplitude $\delta \approx 10^{-16}$ sur l'état terminal stocké $\mathbf{x}(T)$ croît en $e^{50T}\delta$ :
  - En $T = 0.25$ : la dérive atteint $e^{12.5} \cdot 10^{-16} \approx 2.7 \times 10^{-11}$.
  - En $T = 1.00$ : la dérive atteint $e^{50} \cdot 10^{-16} \approx 5 \times 10^{5}$ (détruisant complètement la trajectoire et le gradient).

<!--en:97aa55fa-->
**Bonne pratique système :** privilégier **discrétiser puis optimiser** (rétropropagation à travers le solveur) avec **sauvegarde sélective des activations** tous les $\sqrt{N}$ pas, ce qui ne stocke que $2\sqrt{N} \approx 63$ états pour $N = 1000$ et recalcule les segments *vers l'avant* dans le temps sans jamais intégrer un mode à rebours de sa direction stable.

<!--en:59a580f8-->
::: {.slide title="Équation de Liouville : changement de variables instantané"}

<!--en:f63dcac2-->
[Flots normalisants continus]{.kicker}

<!--en:f51b625b-->
Sur un petit pas $h$, la matrice jacobienne du flot $\mathbf{I} + h\mathbf{J} + o(h)$ vérifie $\det(\mathbf{I} + h\mathbf{J}) = 1 + h\operatorname{tr}(\mathbf{J}) + O(h^2)$. Le passage à la limite $h \to 0$ donne la **règle de la trace de Liouville** :

<!--en:a28eef25-->
- **Aucun déterminant en $O(d^3)$ :** intègre la log-densité le long de la trajectoire à l'aide de la seule trace du premier ordre.

<!--en:e530ae49-->
::: {.slide title="La divergence comme contraction des volumes et variation de densité"}

<!--en:9914b045-->
[Intuition géométrique]{.kicker}

<!--en:fffe81dd-->
Intégrer $-\operatorname{tr}(\mathbf{J})$ de $0$ à $T$ remplace la somme de log-déterminants par couche en $O(d^3)$ par une unique intégrale curviligne :

<!--en:277c5376-->
- **Cas particulier linéaire (formule de Jacobi) :** pour $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$, $\det(e^{\mathbf{A}t}) = e^{t\operatorname{tr}\mathbf{A}}$. Sur la spirale contractante ($\operatorname{tr}\mathbf{A} = -0.5 - 0.5 = -1$), l'aire d'un disque est multipliée par $e^{-1.2} \approx 0.30$ en $t = 1.2$ tandis que la densité le long de chaque trajectoire augmente d'un facteur $e^{+1.2} \approx 3.32$.

<!--en:c98c53ce-->
::: {.slide title="Vérifier l'intégrale de la trace le long d'un flot non linéaire"}

<!--en:1b718c47-2-->
[Vérification numérique]{.kicker}

<!--en:3915a277-->
Sur un champ vectoriel non linéaire `tanh` à 8 unités $\mathbf{f}(\mathbf{x}) = \mathbf{W}_2\tanh(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1)$, la divergence $\operatorname{tr}\mathbf{J}(\mathbf{x})$ varie continûment le long de la trajectoire, mais son intégrale temporelle par RK4 coïncide à 8 chiffres avec le log-déterminant par différences finies $\log|\det D\Phi_1(\mathbf{x}_0)|$ :

<!--en:178fed37-->
::: {.slide title="Estimateur de trace de Hutchinson et FFJORD"}

<!--en:892c09d3-->
[Estimation stochastique de la trace]{.kicker}

<!--en:b3110c1f-->
Pour toute sonde isotrope $\boldsymbol{\epsilon}$ vérifiant $\mathbb{E}[\boldsymbol{\epsilon}\boldsymbol{\epsilon}^\top] = \mathbf{I}$, l'**estimateur de Hutchinson** évalue $\operatorname{tr}(\mathbf{J})$ en **un seul** VJP en mode inverse :

<!--en:29a8ec71-->
- **Rademacher ($\epsilon_i \in \{\pm 1\}$) surpasse la loi gaussienne :** comme $\epsilon_i^2 \equiv 1$ de manière déterministe, les sondes de Rademacher ont une **variance diagonale nulle** ($2\sum_{i \neq j} S_{ij}^2$ contre $2\sum_{i,j} S_{ij}^2$ pour une sonde gaussienne).

<!--en:e45d9dfc-->
::: {.slide title="Comparer les sondes de Rademacher et gaussiennes en dimension d = 50"}

<!--en:6326b828-->
[Variance de l'estimateur]{.kicker}

<!--en:65c12617-->
Sur $\mathbf{f}(\mathbf{x}) = \mathbf{W}_2\tanh(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) - \mathbf{x}$ en dimension $d = 50$, le rappel $-\mathbf{x}$ ajoute $-1$ à chaque élément diagonal $J_{ii}$ ($\operatorname{tr}\mathbf{J} \approx -50$). Comme $\boldsymbol{\epsilon}^\top\boldsymbol{\epsilon} = d = 50$ de façon déterministe pour les sondes de Rademacher, elles évitent la pénalité de variance diagonale $2\sum_i J_{ii}^2 \approx 100$ des sondes gaussiennes :

<!--en:ff1dd51c-->
::: {.slide title="Piège 4 : sonde figée face aux sondes renouvelées sur une trajectoire"}

<!--en:49ab8b88-->
[Compromis de conception de FFJORD]{.kicker}

<!--en:126e6c22-->
Lorsqu'on intègre $\int_0^T \boldsymbol{\epsilon}^\top\mathbf{J}(\mathbf{x}(t))\boldsymbol{\epsilon}\,dt$ sur $N$ pas d'un solveur, faut-il conserver une sonde $\boldsymbol{\epsilon}$ figée sur toute la trajectoire ou tirer une nouvelle sonde $\boldsymbol{\epsilon}_n$ à chaque pas ?

<!--en:94dfc910-->
- **Sondes renouvelées ($\text{SD} \propto 1/\sqrt{N}$) :** les erreurs indépendantes par pas se moyennent (l'écart-type passe de $1.7$ à $N=10$ à $0.17$ à $N=1000$), mais injectent un bruit blanc dans le second membre de l'EDO, mettant en échec les contrôleurs à taille de pas adaptative.

<!--en:70f3774d-->
- **Sonde figée (standard FFJORD) :** maintenir $\boldsymbol{\epsilon}$ fixe garde l'EDO augmentée déterministe et lisse pour RK45 et la rétropropagation adjointe, tandis que la SGD par mini-lots moyenne la variance $O(1)$ de la sonde sur les exemples et les itérations d'entraînement.

<!--en:30c238e5-->
::: {.slide title="Blocs résiduels inversibles face aux flots continus"}

<!--en:d2e8dcc7-->
[Série de contractions discrètes]{.kicker}

<!--en:c32ff1ee-->
Que se passe-t-il si l'on conserve des pas résiduels discrets $F(\mathbf{x}) = \mathbf{x} + \mathbf{g}(\mathbf{x})$ au lieu de passer à la limite continue $h \to 0$ ?

<!--en:8a783be6-->
- **Inversibilité par contraction de Banach ($c < 1$) :** si $\mathbf{g}$ possède une constante de Lipschitz $c = \|\mathbf{J}_{\mathbf{g}}\|_2 < 1$ (normalisation spectrale), alors $\mathbf{x} = \mathbf{y} - \mathbf{g}(\mathbf{x})$ est contractante, faisant de $F$ une bijection globale dont la réciproque se calcule par itération de point fixe à vitesse géométrique $c^k$.

<!--en:f9e34fbb-->
- **Log-déterminant en série entière (i-ResNet) :** lorsque $\|\mathbf{J}_{\mathbf{g}}\|_2 \le c < 1$, développer $\log(1 + \lambda_i)$ sur les valeurs propres de $\mathbf{J}_{\mathbf{g}}$ exprime le log-déterminant discret comme une série infinie de traces :
  $$\log\det(\mathbf{I} + \mathbf{J}_{\mathbf{g}}) = \sum_{k=1}^\infty \frac{(-1)^{k+1}}{k}\operatorname{tr}\!\left(\mathbf{J}_{\mathbf{g}}^k\right)$$

<!--en:87249839-->
- **Avantage des flots continus :** un ResNet inversible discret doit contraindre $\|\mathbf{J}_{\mathbf{g}}\|_2 < 1$ et payer $K$ VJP séquentiels par couche pour tronquer la série entière, alors qu'un flot normalisant continu n'a besoin **que du terme linéaire $k = 1$** $h\operatorname{tr}(\mathbf{J})$ sans plafonner la constante de Lipschitz.

<!--en:a0363035-->
::: {.slide title="Adjoint à coût cumulé et régularisation par l'énergie cinétique"}

<!--en:9ec76c86-->
[Extension de l'EDO adjointe]{.kicker}

<!--en:54cd0d73-->
En pratique, les flots normalisants continus complètent souvent la perte terminale $\ell_T(\mathbf{x}(T))$ par une pénalité intégrale le long du chemin $\mathcal{L} = \ell_T(\mathbf{x}(T)) + \int_0^T \ell(\mathbf{x}(t), \boldsymbol{\theta}, t)\,dt$ afin de favoriser des trajectoires rectilignes et non raides :

<!--en:e453a38a-->
- **EDO adjointe avec terme source continu :** étendre la preuve variationnelle ajoute $-\nabla_{\mathbf{x}}\ell(\mathbf{x}(t), \boldsymbol{\theta}, t)$ comme source continue injectant de la sensibilité tout au long de la passe arrière :
  $$\dot{\mathbf{a}}(t) = -\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right)^{\!\top}\mathbf{a}(t) - \nabla_{\mathbf{x}}\ell(\mathbf{x}(t), \boldsymbol{\theta}, t), \qquad \mathbf{a}(T) = \nabla\ell_T(\mathbf{x}(T))$$

<!--en:c16d833e-->
- **Énergie cinétique et régularisation de Frobenius de la jacobienne (RNODE) :** pénaliser $\ell(\mathbf{x}, \boldsymbol{\theta}, t) = \|\mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)\|^2 + \lambda\|\mathbf{J}(\mathbf{x}, t)\|_F^2$ évite les trajectoires courbes ou raides et réduit de plusieurs ordres de grandeur le nombre d'évaluations des solveurs adaptatifs.

<!--en:2bf2e644-->
::: {.slide title="Vérification des acquis : expressivité, adjoints et densités"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:5301bcce-->
Questions de synthèse sur les EDO neuronales et les flots normalisants continus :

<!--en:acdd2a93-->
1. **Obstruction topologique en 1D :** pourquoi un bloc résiduel à 1 couche $x \mapsto x - 3x = -2x$ peut-il inverser l'orientation de la droite réelle, tandis qu'aucune EDO neuronale lipschitzienne $\dot{x} = f(x, t)$ sur $\mathbb{R}$ ne peut envoyer $(-1, 1) \mapsto (2, -2)$ ?

<!--en:179fb183-->
2. **Sauvegarde sélective face à l'intégration à rebours :** sur un système doté d'un mode à décroissance rapide $\lambda = 50$ sur $T = 1$, pourquoi la sauvegarde sélective des activations reste-t-elle stable alors que la réintégration à rebours de l'état perd les 16 chiffres de précision `float64` ?

<!--en:dbfb637a-->
3. **Choix de l'estimateur de trace :** pour une matrice jacobienne diagonale $\mathbf{J} = \mathrm{diag}(c_1, \ldots, c_d)$, quelle est la variance d'une sonde unique de Hutchinson **de Rademacher** $\boldsymbol{\epsilon}^\top\mathbf{J}\boldsymbol{\epsilon}$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:45690742-->
1. En 1D, les trajectoires continues issues de $-1$ et $+1$ devraient se croiser à un instant intermédiaire $s \in (0, T)$ pour inverser leur ordre, violant l'unicité de Picard-Lindelöf. Un pas discret vérifiant $hL = 3 > 1$ saute par-dessus l'origine en une seule étape.

<!--en:f71290ac-->
2. La sauvegarde sélective des activations enregistre des états lors de la passe avant et ne recalcule de courts segments que **vers l'avant** dans le temps ($e^{-50\Delta t}$ contracte les erreurs), sans jamais intégrer à rebours où $e^{+50T} \approx 5 \times 10^{21}$ fait exploser les erreurs d'arrondi.

<!--en:18858dd5-->
3. **Zéro.** Pour une matrice diagonale, $S_{ij} = 0$ pour tous $i \ne j$, et $\sum_i \epsilon_i^2 c_i = \sum_i (\pm 1)^2 c_i = \sum_i c_i = \operatorname{tr}(\mathbf{J})$ est exact dès la première sonde de Rademacher.

<!--en:e58b2a6d-->
::: {.slide title="Résumé : EDO neuronales, adjoints et flots continus"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:043dda0e-->
| Composant | Équation continue | Coût de calcul et compromis pratique |

<!--en:21023a7a-->
| **Application directe d'EDO neuronale** | $\mathbf{x}(T) = \mathbf{x}_0 + \int_0^T \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}(t), t)\,dt$ | Application bijective $\Phi_T$ ; requiert un solveur précis (RK4) ou une régression directe pour apprendre un vrai flot |

<!--en:d446f1bf-->
| **EDO adjointe continue** | $\dot{\mathbf{a}}(t) = -\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right)^\top\mathbf{a}(t)$, $\mathbf{a}(T) = \nabla\ell(\mathbf{x}(T))$ | Rétropropage la sensibilité en 1 VJP/pas ; utiliser des points de contrôle directs pour éviter la dérive en $e^{\lambda T}$ |

<!--en:d0958aa9-->
| **Gradient paramétrique** | $\frac{\partial\mathcal{L}}{\partial\boldsymbol{\theta}} = \int_0^T \left(\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\right)^\top\mathbf{a}(t)\,dt$ | La rétropropagation via Euler donne le gradient exact du programme discret, à $O(h)$ du gradient du flot |

<!--en:8d2cec5d-->
| **Log-densité instantanée** | $\frac{d}{dt}\log p_t(\mathbf{x}(t)) = -\operatorname{tr}\!\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right) = -\nabla\cdot\mathbf{f}$ | Remplace les déterminants jacobiens discrets en $O(d^3)$ par une intégrale curviligne 1D de la trace |

<!--en:f671b1a5-->
| **Trace de Hutchinson (FFJORD)** | $\operatorname{tr}(\mathbf{J}) = \mathbb{E}\!\left[\boldsymbol{\epsilon}^\top\mathbf{J}\boldsymbol{\epsilon}\right]$ ($\epsilon_i \in \{\pm 1\}$) | Trace sans biais en 1 VJP par pas ; les sondes de Rademacher éliminent la variance diagonale |
