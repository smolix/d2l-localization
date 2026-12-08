<!--en:321a9f76-->
# Différentiation automatique

<!--en:0648fb11-->
Tout au long de la première partie de cet ouvrage, chaque gradient provenait d'un unique appel au moteur de différentiation automatique (automatic differentiation) de la bibliothèque. La section précédente a montré ce que cet appel calcule mathématiquement : la dérivée d'un réseau est un produit de matrices jacobiennes, une par couche, et l'ordre dans lequel nous multiplions ces matrices en détermine le coût. Un programme réel n'est toutefois pas une liste bien ordonnée de matrices ; c'est une suite d'additions, de multiplications et d'appels de fonctions. Comment une bibliothèque extrait-elle ces facteurs à partir de code ordinaire, et comment les multiplie-t-elle dans l'ordre économique ?

<!--en:1631e647-->
L'économie réalisée par cet ordre devient flagrante sur un réseau moderne. Considérons un modèle doté de $10^8$ paramètres qui produit une unique perte scalaire $\ell$. Chaque pas d'entraînement a besoin de la dérivée de $\ell$ par rapport aux $10^8$ paramètres. L'approche directe par différences finies perturbe un paramètre à la fois, réexécute le réseau et divise la variation de $\ell$ par la perturbation. Cela exige $10^8$ exécutions par pas. À raison de 10 ms par exécution, calculer un seul gradient prendrait $10^6$ s, soit près de douze jours, et le choix du pas introduirait encore des erreurs de troncature et d'arrondi. La rétropropagation (backpropagation) renvoie les $10^8$ dérivées, exactes à l'arrondi en virgule flottante près, pour environ le coût de trois passes avant, soit quelque 30 ms. Cette section explique où passe ce facteur $10^8$.

<!--en:ed16a9dd-->
L'idée centrale est étonnamment simple : un produit de matrices jacobiennes peut s'évaluer par l'une ou l'autre extrémité. En partant du côté des entrées, chaque passe propage une direction d'entrée vers l'avant, si bien que $10^8$ entrées exigent $10^8$ passes. En partant du côté de la perte, chaque passe propage une direction de sortie vers l'arrière, et une perte scalaire ne comporte qu'une seule sortie.

<!--en:625eb165-->
À la :numref:`sec_autograd`, nous avons vu comment invoquer les deux modes dans une bibliothèque d'apprentissage profond. Ici, nous soulevons le capot. Nous construirons le mode direct et le mode inverse de zéro en quelques dizaines de lignes de Python, démontrerons qu'ils renvoient les dérivées exactes, déroulerons une passe arrière à la main et mesurerons le coût de chaque mode. Nous composerons ensuite les deux modes pour calculer la courbure du second ordre le long d'une direction et pour dériver la solution d'une équation sans dériver à travers le solveur lui-même. Deux idées maîtresses dominent l'ensemble : évaluer un programme sur des *nombres duaux* produit automatiquement les dérivées (l'unique proposition de cette section), et chaque balayage ne coûte qu'un petit multiple d'une évaluation du programme, le mode direct nécessitant un balayage par direction d'entrée et le mode inverse un balayage par direction de sortie. Lors d'une première lecture, vous pouvez réserver la :numref:`subsec_mdl-composing-products` pour un second parcours.

<!--en:1f40d413-->
Trois petits exemples fil rouge ancreront la discussion : la fonction log-somme-exp du chapitre, $\ell(\mathbf x)=\log\sum_j e^{x_j}$, dont le gradient est le softmax ; l'application du plan $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ de la section précédente ; et l'expression polynomiale $y=(uv+u)^2$, suffisamment concise pour être déroulée entièrement à la main.

<!--en:857f9054-->
Nous utilisons les importations suivantes tout au long de cette section.

<!--en:7286bb23-->
## Mode direct et nombres duaux

<!--en:12712f02-->
### Nombres duaux

<!--en:c9c7c82f-->
Nous souhaitons obtenir à la fois la valeur d'un programme et sa dérivée en une seule exécution, sans pas de discrétisation à régler et sans formule symbolique de $f'$ écrite à l'avance. L'astuce repose sur une extension remarquablement modeste des nombres réels. Nous adjoignons un nouveau symbole $\varepsilon$ non nul, mais dont le carré s'annule :

<!--en:227df8ba-->
Une fois cette unique règle posée, nous calculons avec des expressions de la forme $a+b\varepsilon$, appelées *nombres duaux* (dual numbers), selon les règles habituelles de l'algèbre. Toutes les règles de dérivation de la :numref:`sec_mdl-single_variable_calculus` reposent sur l'élimination des termes du second ordre, et poser $\varepsilon^2=0$ intègre directement cette élimination dans l'arithmétique.

<!--en:0b154256-->
Voyons ce qui se produit lorsque nous appliquons cette règle à $3+\varepsilon$. L'élever au carré puis au cube donne

<!--en:fb75e3df-->
Observez les coefficients de $\varepsilon$ : $6$ et $27$ sont les dérivées de $x^2$ et $x^3$ en $x=3$. Nous n'avons invoqué aucune règle de dérivation ; les dérivées ont surgi directement de la multiplication. Il en va de même pour tout produit. Multiplier deux nombres duaux et supprimer le terme en $\varepsilon^2$ donne

<!--en:197effbc-->
Si $b$ et $d$ sont les dérivées de deux quantités de valeurs $a$ et $c$, alors $ad+bc$ est la dérivée de leur produit. La multiplication des nombres duaux n'est autre que la règle du produit.

<!--en:37da98d4-->
Un lecteur sceptique pourrait objecter qu'aucun nombre ne peut être non nul tout en ayant un carré nul. Aucun nombre réel ne le peut, bien sûr, mais une matrice le peut aisément. Prenons $\varepsilon=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$. Alors $\varepsilon^2=\mathbf 0$, le nombre dual $a+b\varepsilon$ devient la matrice $2\times2$ $\left(\begin{smallmatrix}a&b\\0&a\end{smallmatrix}\right)$, et la multiplication matricielle ordinaire $\left(\begin{smallmatrix}a&b\\0&a\end{smallmatrix}\right)\left(\begin{smallmatrix}c&d\\0&c\end{smallmatrix}\right)=\left(\begin{smallmatrix}ac&ad+bc\\0&ac\end{smallmatrix}\right)$ reproduit l':eqref:`eq_mdl-dual-mul`. Les nombres duaux sont tout aussi concrets que des matrices $2\times2$, exactement comme les nombres complexes sont aussi concrets que les rotations et homothéties du plan.

<!--en:741a785b-->
Les programmes réels appellent également des fonctions élémentaires telles que $\sin$, $\exp$ et $\log$. Pour une fonction $\varphi$ donnée par sa série de Taylor au voisinage de $a$, substituer $a+b\varepsilon$ dans la série annule tous les termes à partir de $(b\varepsilon)^2$, ne laissant que l'approximation linéaire :

<!--en:ca831bcd-->
Ainsi, $e^{a+b\varepsilon}=e^a+e^a b\,\varepsilon$ et $\sin(a+b\varepsilon)=\sin a+(\cos a)\,b\,\varepsilon$ sont imposées par l'algèbre elle-même. Pour une fonction élémentaire simplement dérivable en $a$ plutôt qu'analytique, nous adoptons la formule ci-dessus comme définition de son action sur les nombres duaux. Dans les deux cas, la composante en $\varepsilon$ obéit à la règle de la chaîne : la dérivée entrante $b$ de l'argument est multipliée par la dérivée locale $\varphi'(a)$.

<!--en:6b5f4848-->
**Proposition (les nombres duaux calculent les dérivées).** *Soit $f$ une expression construite à partir de constantes, de l'identité, de sommes, de produits et de primitives élémentaires $\varphi$ (telles que $\sin$, $\exp$, $\log$). Supposons chaque opération élémentaire dérivable à l'argument qu'elle reçoit lorsque $f$ est évaluée en $x$ (pour $\log$, un argument strictement positif). Alors l'évaluation de cette même expression sur le nombre dual $x+\varepsilon$ donne*

<!--en:e49bb84e-->
**Démonstration.** Nous procédons par récurrence structurelle sur l'expression. Une constante $c$ est représentée par $c+0\varepsilon$ et l'identité par $x+1\varepsilon$, de sorte que leurs composantes en $\varepsilon$ valent bien leurs dérivées, $0$ et $1$. Supposons maintenant que deux sous-expressions vérifient $g(x+\varepsilon)=g(x)+g'(x)\varepsilon$ et $h(x+\varepsilon)=h(x)+h'(x)\varepsilon$. Leur somme a pour composante en $\varepsilon$ la quantité $g'+h'=(g+h)'$. D'après l':eqref:`eq_mdl-dual-mul`, leur produit a pour composante en $\varepsilon$ la quantité $g'h+gh'=(gh)'$. Enfin, appliquer une opération élémentaire $\varphi$ à $g$ produit, d'après la règle ci-dessus avec $a=g(x)$ et $b=g'(x)$, la composante en $\varepsilon$ égale à $\varphi'(g(x))\,g'(x)=(\varphi\circ g)'(x)$. Chaque mode de combinaison des sous-expressions préservant la propriété, l'expression complète vérifie l':eqref:`eq_mdl-dual-eval`. $\blacksquare$

<!--en:6948668f-->
Pour dériver un programme, il nous suffit donc de l'exécuter sur $x+\varepsilon$ et de lire la composante en $\varepsilon$ de la sortie. Les programmes comportant des boucles et des branchements sont eux aussi pris en charge automatiquement : pour toute entrée fixée, le programme exécute une suite concrète unique d'opérations élémentaires, qui est une expression ayant exactement cette forme, et l'exécution sur nombres duaux dérive ce chemin d'exécution (la :numref:`subsec_autograd_control_flow` l'illustre dans les bibliothèques). Notons toutefois que le résultat obtenu est la dérivée du chemin exécuté, qui ne coïncide avec $f'(x)$ que si toutes les entrées voisines empruntent les mêmes branches. Un programme qui renvoie `x` si `x != 0` et `0.0` sinon calcule l'identité, mais en $x=0$ il emprunte la branche constante, et l'exécution sur nombres duaux indique une pente égale à $0$. C'est exactement l'échec rencontré avec $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)$ à la :numref:`subsec_mdl-nonsmooth-training`. La composante en $\varepsilon$ de l'entrée, ici $1$, est appelée la *graine* (seed). Aucune expression symbolique de $f'$ n'est jamais construite et aucun pas n'est choisi ; la seule erreur provient de l'arrondi en virgule flottante.

<!--en:eacd806e-->
### Un moteur en mode direct

<!--en:7d348b44-->
La surcharge d'opérateurs traduit directement cette algèbre en code. La classe `Dual` ci-dessous stocke une valeur $a$ accompagnée de sa partie dérivée $b$, que nous appelons la *tangente* et notons $\dot v$ pour une quantité $v$. Elle implémente l':eqref:`eq_mdl-dual-mul` pour `*` et munit `sin`, `exp` et `log` de la règle des opérations élémentaires. Un compteur de classe `ops` comptabilise le nombre d'opérations élémentaires exécutées, ce qui nous servira à mesurer le coût à la :numref:`subsec_mdl-cost-asymmetry`.

<!--en:574827a6-->
Testons `Dual` sur $f(x)=\sin(x^2)+e^x$ en $x=1.3$ en lui passant $1.3+\varepsilon$, puis comparons sa composante en $\varepsilon$ à la dérivée établie à la main $f'(x)=2x\cos(x^2)+e^x$ :

<!--en:a240c9e2-->
Une seule exécution renvoie à la fois la valeur de la fonction $4.6622$ et la dérivée $3.360101$, en accord avec la formule analytique sur toutes les décimales affichées.

<!--en:90a10706-->
Un exemple à une seule variable dissimule toutefois la principale limite du mode direct. Considérons la fonction log-somme-exp sur l'entrée tridimensionnelle $\mathbf x=(1,-0.5,2)$, dont le gradient est le softmax $\partial\ell/\partial x_j=e^{x_j}/\sum_k e^{x_k}=p_j$. De combien de passes le mode direct a-t-il besoin pour obtenir ce gradient complet ? Initialiser la graine de l'entrée $j$ à $1$ et celle de toutes les autres entrées à $0$ fournit l'unique dérivée partielle $\partial\ell/\partial x_j$ dans la composante en $\varepsilon$ de la sortie, et rien d'autre.

<!--en:4f9c4181-->
Il faut trois passes. Chaque passe recalcule la même valeur $2.371539$ et ne récupère qu'une seule coordonnée du softmax : $0.253716$, $0.056612$ ou $0.689672$. Plus généralement, un gradient par rapport à $n$ entrées exige $n$ passes. Pour le réseau à $10^8$ paramètres évoqué en ouverture, cela nous ramène directement à $10^8$ exécutions du programme. Le mode direct élimine le pas des différences finies, mais pas le nombre d'exécutions.

<!--en:63962663-->
### Tangentes vectorielles et colonnes de la matrice jacobienne

<!--en:7c11e887-->
Considérons maintenant une application à valeurs vectorielles $\mathbf f:\mathbb R^n\to\mathbb R^m$ de matrice jacobienne $\mathbf J$ de taille $m\times n$. Que calcule une unique passe avant ? Supposons que nous initialisions la graine des entrées avec une direction arbitraire $\mathbf v$, en fixant l'entrée $j$ à $x_j+v_j\varepsilon$. Appliquer notre proposition à la restriction unidimensionnelle $t\mapsto f_i(\mathbf x+t\mathbf v)$ montre que la sortie $i$ ressort sous la forme $f_i(\mathbf x)+(\nabla f_i\cdot\mathbf v)\,\varepsilon$. Rassembler les composantes en $\varepsilon$ sur les $m$ sorties produit donc le vecteur $\mathbf J\mathbf v$, appelé *produit jacobienne-vecteur* (JVP). Lorsque $\mathbf v$ est le $j$-ième vecteur de la base canonique $\mathbf e_j$, le JVP extrait la colonne $j$ de $\mathbf J$. Une passe avant transporte une direction d'entrée à travers toute l'application.

<!--en:cc2575ea-->
Vérifions-le sur l'application du plan $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ en $(0.5,0.5)$. Sa matrice jacobienne, dont la ligne $i$ contient les dérivées partielles de la sortie $i$, vaut

<!--en:7c90f53d-->
Deux passes avant, initialisées successivement avec $\mathbf e_1$ puis $\mathbf e_2$, permettent d'en retrouver les deux colonnes.

<!--en:df092509-->
Remarquons que rien dans `Dual` n'impose à la tangente d'être un scalaire. Si nous attribuons à $x$ la tangente vectorielle $(1,0)$ et à $y$ la tangente vectorielle $(0,1)$, chaque opération propage simultanément les deux directions d'entrée, et la tangente de la sortie $i$ devient la ligne $i$ de $\mathbf J$. Une seule passe peut-elle récupérer la matrice tout entière ?

<!--en:5da44a95-->
Elle le peut, mais l'économie est illusoire. Chaque opération sur les tangentes agit désormais sur des tableaux de longueur $n$, de sorte que cette passe unique effectue environ $n$ fois plus d'opérations arithmétiques qu'une passe scalaire. Compter les passes et compter les opérations arithmétiques ne reviennent pas au même, et nous mesurerons directement l'arithmétique à la :numref:`subsec_mdl-cost-asymmetry`. Pour une perte scalaire à $10^8$ entrées, le mode direct exige soit $10^8$ passes scalaires, soit une passe transportant des tangentes de longueur $10^8$. Dans les deux cas, le travail total croît comme $n$ exécutions du programme.

<!--en:bc687f26-->
## Le mode inverse et la bande

<!--en:85c480ff-->
### Deux ordres pour un même produit

<!--en:3c0d36da-->
Pour éliminer le facteur $n$, nous devons multiplier la chaîne des dérivées dans l'ordre opposé. À la :numref:`sec_mdl-matrix-calculus`, nous avons vu que la matrice jacobienne d'un programme en $K$ étapes $\mathbf f=\mathbf f_K\circ\cdots\circ\mathbf f_1$ est le produit des matrices jacobiennes de chaque étape,

<!--en:eaba6426-->
et que le parenthésage de ce produit détermine son coût : pour trois couches de largeur $1000$ multipliées à gauche par un vecteur ligne, associer par la gauche demande $3\times10^6$ multiplications, tandis qu'associer par la droite en demande $2\times10^9$ (:numref:`fig_mdl-cal-jacobian-chain-order`). Un moteur de différentiation automatique ne matérialise jamais explicitement ces matrices jacobiennes. À la place, il propage un vecteur graine d'une étape à l'autre. Le mode direct multiplie une direction colonne $\mathbf v$ depuis la droite ; le mode inverse multiplie un vecteur ligne $\mathbf u^\top$ depuis la gauche :

<!--en:3e2a583c-->
Comme un vecteur graine est présent dès le départ, chaque étape se résume à un produit matrice-vecteur et jamais à un produit matrice-matrice. À gauche, une direction d'entrée progresse vers l'avant pour produire le JVP $\mathbf J\mathbf v$. À droite, une direction de sortie remonte vers l'arrière pour produire le *produit vecteur-jacobienne* (VJP) $\mathbf u^\top\mathbf J$, combinaison linéaire des lignes de $\mathbf J$ pondérée par $\mathbf u$. Poser $\mathbf u=\mathbf e_i$ extrait la ligne $i$ de $\mathbf J$.

<!--en:5f2e9d3f-->
De cette symétrie découle la règle fondamentale de coût de la différentiation automatique. Le mode direct requiert un balayage par direction d'entrée, tandis que le mode inverse requiert un balayage par direction de sortie, et chaque balayage ne coûte qu'un petit multiple constant d'une seule évaluation du programme. Pour des programmes construits à partir de $+,-,\times,\div$, Baur et Strassen ont démontré que le calcul conjoint de toutes les dérivées partielles demande au plus un multiple fixe du nombre d'opérations du programme lui-même, compris entre trois et cinq selon les opérations comptabilisées :cite:`Baur.Strassen.1983`. Une perte scalaire possède une matrice jacobienne de taille $1\times n$, soit une unique ligne : un seul balayage inverse initialisé avec la graine $1$ renvoie donc le gradient complet d'un seul coup. La :numref:`fig_mdl-cal-jacobian-shapes` illustre cette règle en fonction des dimensions matricielles.

<!--en:2081d8d7-->
![La forme de la matrice jacobienne détermine le mode le plus économique. Une perte scalaire a une matrice jacobienne $1\times n$ : une ligne, un VJP, une passe arrière. Une application à une seule entrée a une matrice jacobienne $m\times 1$ : une colonne, un JVP, une passe avant. Une matrice jacobienne complète $m\times n$ coûte $\min(m,n)$ passes avec le mode le plus économique.](../img/mdl-cal-jacobian-shapes.svg)

<!--en:256bd843-->
Les deux modes évaluent exactement le même produit matriciel en partant des deux extrémités opposées. Lequel l'emporte dépend uniquement de la forme de $\mathbf J$ : le mode le plus économique est celui dont le nombre de graines correspond au côté le plus court. La perte d'un réseau de neurones, avec une seule sortie scalaire et des millions ou des milliards de paramètres, présente la matrice jacobienne la plus déséquilibrée qui soit.

<!--en:4d903979-->
### La bande

<!--en:f2777096-->
Le mode direct et le mode inverse propagent des quantités fondamentalement différentes. Dans un programme transformant une entrée $x$ en une sortie $y$, la tangente $\dot v$ d'une variable intermédiaire $v$ mesure la vitesse à laquelle $v$ varie lorsque l'entrée se déplace dans la direction $\dot x$. À l'inverse, l'*adjoint* $\bar v$ introduit à la :numref:`sec_mdl-chain-rule-graphs` est la dérivée totale de la sortie finale $y$ par rapport à $v$, sommée sur tous les chemins reliant $v$ à $y$. Une tangente ne dépend que des étapes situées *avant* $v$, tandis qu'un adjoint dépend des étapes situées *après* $v$. Dans $y=v^2$ avec $v=3x$, par exemple, nous avons $\dot v=3\dot x$ venant d'en bas et $\bar v=2v$ venant d'en haut.

<!--en:96343d67-->
Cette asymétrie dicte le déroulement de chaque mode (:numref:`fig_mdl-cal-fwd-vs-rev`). Comme les tangentes progressent dans le même sens que les valeurs, le mode direct s'achève en une seule passe en même temps que le programme lui-même ; `Dual` n'a jamais besoin de mémoriser les valeurs intermédiaires passées. Les adjoints, en revanche, circulent à contre-courant de l'exécution : calculer l'adjoint d'un nœud exige les adjoints de tous les nœuds qui le consomment, lesquels n'existent qu'une fois la sortie du programme atteinte. Le mode inverse s'exécute donc en deux phases. Il exécute d'abord le programme vers l'avant tout en enregistrant chaque opération élémentaire, puis il rejoue cet enregistrement à rebours. Cet enregistrement est appelé la *bande* (tape), ou liste de Wengert, d'après la liste d'opérations élémentaires introduite par :citet:`Wengert.1964` pour le mode direct ; parcourir cette liste à l'envers donne le mode inverse, introduit par :citet:`Linnainmaa.1970`.

<!--en:a626b35d-->
![Modes direct et inverse sur une chaîne $x\to a\to b\to\ell$. Tous deux évaluent la chaîne de gauche à droite (en gris). Le mode direct (en haut) transporte les tangentes $\dot v$ en même temps que les valeurs, à raison d'une direction d'entrée par balayage. Le mode inverse (en bas) exécute d'abord la chaîne puis fait remonter les adjoints $\bar v$, dérivées totales de $\ell$ par rapport à $v$, depuis la graine $\bar\ell=1$, à raison d'une direction de sortie par balayage, ce qui fournit tout le gradient pour une perte scalaire.](../img/mdl-cal-fwd-vs-rev.svg)

<!--en:6767a7ab-->
Nous pouvons construire un moteur fonctionnel en mode inverse en une quarantaine de lignes de Python. Chaque nœud de la bande stocke sa valeur directe, ses nœuds parents et une petite fermeture arrière. Étant donné l'adjoint $g$ du nœud lui-même, cette fermeture ajoute la contribution du nœud à l'adjoint de chaque parent : pour $c=a+b$, elle ajoute $g$ aux deux parents, tandis que pour $c=ab$, elle ajoute $b\,g$ à $\bar a$ et $a\,g$ à $\bar b$. La fonction `backprop` effectue un tri topologique du graphe afin que chaque nœud apparaisse après ses parents, initialise l'adjoint de la sortie à $1$ et invoque les fermetures dans l'ordre inverse. Tout comme `Dual`, la classe maintient un compteur `ops` couvrant aussi bien les étapes avant qu'arrière.

<!--en:02af19cd-->
Bien que `Var` n'implémente que `+` et `*`, cela suffit déjà pour notre troisième exemple fil rouge, $y=(uv+u)^2$. Avant d'exécuter le code, déroulons entièrement le balayage arrière à la main en $u=2$, $v=-3$. La passe avant enregistre trois opérations élémentaires : $t=uv=-6$, puis $r=t+u=-4$, et enfin $y=r\cdot r=16$. Le balayage arrière parcourt les nœuds dans un ordre topologique inverse tel que $y,r,t,u,v$, garantissant que chaque nœud n'est traité qu'après tous les nœuds qui en dépendent (`backprop` visite en l'occurrence $v$ avant $u$, ce qui est tout aussi valide). Chaque adjoint est la somme des contributions arrivant le long de ses arêtes sortantes, chaque contribution multipliant l'adjoint du consommateur par la dérivée locale :

<!--en:c7df6e3e-->
| nœud | arêtes sortantes et leurs contributions | adjoint |

<!--en:c12abaa9-->
| $y$ | aucune : la graine | $\bar y=1$ |

<!--en:bc60dad5-->
| $r$ | les deux arguments de $y=r\cdot r$ : $\bar y\,r+\bar y\,r$ | $\bar r=-8$ |

<!--en:5029bc4a-->
| $u$ | $r=t+u$ et $t=uv$ : $\bar r\cdot1+\bar t\cdot v$ | $\bar u=-8+24=16$ |

<!--en:965a9a41-->
La dérivation directe de $y=(uv+u)^2$ confirme ces deux résultats : $\partial y/\partial u=2(uv+u)(v+1)=2(-4)(-2)=16$ et $\partial y/\partial v=2(uv+u)\,u=2(-4)(2)=-16$. Remarquez à quel point l'accumulation est cruciale en deux endroits du graphe : $r$ alimente les deux arguments du produit final, et $u$ alimente à la fois $t$ et $r$ (:numref:`fig_mdl-cal-tape-dag`). Écraser la valeur au lieu d'additionner laisserait $\bar r=-4$, et même en corrigeant $\bar r$, cela laisserait $\bar u$ égal soit à $-8$, soit à $24$, selon la fermeture exécutée en dernier. Comme un adjoint fait la somme sur toutes les arêtes sortantes (la somme sur les chemins de la règle de la chaîne), chaque fermeture arrière doit accumuler à l'aide de `+=`.

<!--en:e64de405-->
![La bande de $y=(uv+u)^2$ en $u=2$, $v=-3$. Chaque boîte indique la valeur directe de son nœud ; l'étiquette orange indique son adjoint, la dérivée de $y$ par rapport à ce nœud. Le graphe forme un losange et non une simple chaîne : $u$ alimente à la fois $t=uv$ et $r=t+u$, et $r$ alimente les deux arguments de $y=r\cdot r$, si bien que les adjoints de $r$ et de $u$ sont chacun la somme de deux contributions.](../img/mdl-cal-tape-dag.svg)

<!--en:ab1c3beb-->
Enregistrer la même expression avec `Var` puis exécuter un unique balayage arrière donne :

<!--en:20528c20-->
Ces valeurs coïncident avec les adjoints $\bar u$ et $\bar v$ obtenus à la main. Une bibliothèque d'apprentissage profond de production exécute exactement le même algorithme à l'échelle des tenseurs et produit les deux mêmes dérivées :

<!--en:78224e75-->
Une bibliothèque de production se distingue de notre petit moteur `Var` sur trois plans pratiques, sans qu'aucun ne modifie l'algorithme sous-jacent. Premièrement, ses nœuds contiennent des tenseurs entiers plutôt que des scalaires, de sorte que chaque fermeture arrière implémente le VJP d'une opération tensorielle complète, comme $\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top$ et $\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}$ (:numref:`subsec_mdl-layer-vjp`) pour la multiplication matricielle. Deuxièmement, sa bibliothèque d'opérations élémentaires est bien plus vaste, chacune associée à une règle de VJP soigneusement optimisée. Troisièmement, les bibliothèques construisent le graphe de calcul selon l'une de deux approches. Une *bande dynamique* (eager tape) enregistre les opérations à la volée pendant l'exécution du programme, exactement comme le fait `Var`. Un *traceur* (tracer), à l'inverse, exécute une fois le programme sur des entrées abstraites symboliques pour capturer sa suite d'opérations, construit la règle linéarisée en mode direct de chaque étape, puis transpose et inverse la séquence. Les deux voies produisent exactement le même balayage arrière. Appliqué à un réseau de neurones, ce balayage en mode inverse est ce que l'apprentissage profond appelle la *rétropropagation* :cite:`Rumelhart.Hinton.Williams.ea.1988`.

<!--en:7e8a283f-->
PyTorch enregistre dynamiquement : chaque opération sur un tenseur muni de `requires_grad=True` ajoute un nœud au graphe, et `backward()` rejoue ces nœuds en sens inverse.

<!--en:a7dafd20-->
MXNet enregistre dynamiquement à l'intérieur de `autograd.record()`, et `backward()` rejoue le graphe enregistré en sens inverse.

<!--en:f1393209-->
TensorFlow enregistre dynamiquement à l'intérieur d'un contexte `GradientTape`, et `tape.gradient` rejoue la bande en sens inverse.

<!--en:96ec8a30-->
JAX est un traceur : `jax.grad` trace la fonction et renvoie une nouvelle fonction Python qui exécute le balayage arrière transposé.

<!--en:3e2fc1b5-->
Les bibliothèques héritent également de l'hypothèse de la proposition sur les nombres duaux : chaque opération élémentaire doit être dérivable à l'argument qu'elle reçoit. Le masquage est le cas où cette hypothèse échoue le plus souvent en pratique. Supposons que nous sommions $\log x_i$ sur les entrées effectives d'un vecteur complété par remplissage, et qu'un `where` mette à zéro les positions de remplissage. Un `where` choisit entre deux valeurs qui ont toutes deux été calculées, si bien que $\log$ s'exécute malgré tout sur le remplissage, ici $x_2=0$. La passe avant n'en souffre pas : la valeur $-\infty$ est écartée et la perte vaut $\log 2\approx0.6931$. Lors du balayage arrière, en revanche, `where` envoie l'adjoint $0$ dans la branche écartée, et le VJP de $\log$ le multiplie par la dérivée locale $1/0=\infty$. Or, en arithmétique à virgule flottante, $0\cdot\infty$ ne vaut pas $0$ mais NaN.

<!--en:8de4e867-->
La première ligne affiche le gradient $(0.5, \textrm{NaN})$, bien que la perte ne dépende nullement de l'entrée de remplissage et que la vraie dérivée y vaille $0$. Un seul NaN n'est pas un défaut purement local : chaque paramètre situé en amont de $x_2$ le reçoit. La seconde ligne montre le remède classique, le *double where*. Un `where` intérieur remplace d'abord les entrées masquées par une valeur inoffensive, ici $1$, avant que l'opération élémentaire ne les voie, de sorte qu'aucune dérivée locale infinie n'est jamais formée et que le gradient vaut bien $(0.5, 0)$. Tronquer l'argument à distance du bord du domaine remplit le même office. Le même piège guette $\sqrt{x}$ en $0$, et avec elle une norme calculée sous la forme $\sqrt{\sum_i x_i^2}$ en $\mathbf x=\mathbf 0$.

<!--en:ed05ecae-->
### Gradients par rapport aux paramètres

<!--en:97c95277-->
Jusqu'ici, le produit de matrices jacobiennes de l':eqref:`eq_mdl-ad-jacobian-product` a suivi les dérivées par rapport à l'entrée du réseau, alors que l'entraînement a besoin des dérivées par rapport à ses poids. Heureusement, les gradients par rapport aux poids tombent directement du même balayage arrière grâce à la règle de VJP d'une couche (:numref:`subsec_mdl-layer-vjp`). Pour une couche linéaire $\mathbf h_k=\mathbf W_k\mathbf h_{k-1}$ de matrice de poids $\mathbf W_k$ de taille $d_k\times d_{k-1}$, cette règle s'écrit

<!--en:c4e74c98-->
soit le produit dyadique de l'adjoint arrivant d'en haut et de l'activation mémorisée en bas. Intuitivement, un poids pèse proportionnellement à la fois à l'influence de sa sortie sur la perte et à l'amplitude de son activation d'entrée. Ce qui importe pour notre analyse de coût, c'est le volume de calcul arithmétique exigé par cette règle.

<!--en:a6a36849-->
Former le produit dyadique $\bar{\mathbf h}_k\,\mathbf h_{k-1}^\top$ demande $d_kd_{k-1}$ multiplications, exactement autant que le produit matrice-vecteur $\mathbf W_k\mathbf h_{k-1}$ de la passe avant. Faire redescendre l'adjoint vers la couche précédente, $\bar{\mathbf h}_{k-1}^\top=\bar{\mathbf h}_k^\top\mathbf W_k$, demande encore $d_kd_{k-1}$ multiplications. Mesuré en multiplications, le balayage arrière coûte donc environ deux fois une passe avant, si bien qu'une passe avant suivie d'un balayage arrière coûte environ trois passes avant, ce qui correspond au chiffre de 30 ms annoncé en ouverture. Le mode direct, à l'inverse, devrait traiter chaque poids individuel comme sa propre direction d'entrée, exigeant $d_kd_{k-1}$ passes pour une seule couche. Voilà pourquoi aucune bibliothèque n'entraîne les réseaux de neurones en mode direct.

<!--en:5f7e7738-->
### Coût des deux modes

<!--en:8998dd7d-->
Puisque nous avons construit les deux moteurs nous-mêmes, nous pouvons mesurer directement leur nombre d'opérations au lieu de nous reposer sur des arguments asymptotiques. Prenons $f(\mathbf x)=(\sum_j x_j^2)^2$ sur $n=200$ entrées $x_j=0.01\,j$ pour $j=1,\ldots,200$. Nous choisissons un polynôme construit uniquement à l'aide de $+$ et $\times$ afin que `Var` puisse l'enregistrer sans ajouter de fermetures `exp` et `log` (qui reproduiraient les méthodes de `Dual`). Son gradient vaut $\nabla f=4\bigl(\sum_jx_j^2\bigr)\mathbf x$, et une évaluation ordinaire exécute $2n+1=401$ opérations élémentaires : $n$ élévations au carré, $n$ additions et une élévation au carré finale. Le mode direct aura manifestement besoin de $200$ passes de $401$ opérations chacune. Avant de lire la sortie ci-dessous, prenez un instant pour deviner combien d'opérations effectuera le mode inverse.

<!--en:7964c23b-->
Le mode direct a exécuté $80{,}200=n(2n+1)$ opérations, tandis que le mode inverse n'en a exécuté que $802=2(2n+1)$ : $401$ enregistrées lors de la passe avant et $401$ fermetures arrière lors du balayage. Le rapport vaut $100=n/2$, et les deux gradients concordent sur toutes les décimales affichées. Pour ces moteurs, le nombre de passes diffère d'un facteur $n$ et le nombre d'opérations d'un facteur $n/2$ ; pour $n=10^8$, on retrouve ainsi le facteur annoncé en ouverture à la même petite constante près.

<!--en:8e277217-->
Au premier abord, le facteur deux mesuré pourrait sembler contredire le facteur trois évoqué plus haut. Il n'en est rien : `Var.ops` compte chaque fermeture arrière comme une seule opération, alors même que la fermeture de la multiplication effectue elle-même deux multiplications. Compter directement les multiplications scalaires en donne $402$ lors du balayage arrière contre $201$ lors de la passe avant, de sorte que calculer conjointement la valeur et le gradient coûte trois fois le calcul de la valeur seule, exactement comme pour la couche linéaire. En incluant les additions qui accumulent les adjoints, le balayage arrière monte à $1204$ opérations et le facteur total à quatre, toujours bien à l'intérieur de la borne de Baur-Strassen.

<!--en:2a0a7821-->
Le mode inverse échange de la mémoire contre cette vitesse. La bande doit conserver l'ensemble des $401$ valeurs intermédiaires enregistrées jusqu'à ce que le balayage arrière les consomme, tandis que le mode direct, à l'image du programme initial, ne conserve que les valeurs courantes accompagnées de leurs tangentes.

<!--en:bddf54f6-->
### Sauvegarde sélective des activations

<!--en:d69166c9-->
Un calcul comportant $T$ étapes enregistrées maintient $T$ valeurs intermédiaires en mémoire jusqu'à ce que le balayage arrière les atteigne. Dans un réseau de neurones profond, ces valeurs sont les activations de chaque couche pour chaque exemple du lot, et c'est souvent la mémoire occupée par les activations, bien plus que l'arithmétique, qui plafonne la taille du lot ou la profondeur.

<!--en:0ef3f644-->
Le remède le plus simple découpe la bande en segments de $s$ étapes. Lors de la passe avant, nous ne sauvegardons qu'une valeur toutes les $s$ étapes, soit les $T/s$ *points de contrôle* (checkpoints), et nous jetons tout ce qui se trouve entre eux. Lorsque le balayage arrière parvient à un segment, il recalcule les $s$ étapes de ce segment à partir de son point de contrôle sauvegardé sur une bande temporaire, parcourt cette courte bande à rebours, puis la libère aussitôt. À tout instant, la mémoire ne contient que les $T/s$ points de contrôle ainsi qu'un unique segment actif de longueur $s$. Choisir $s$ de manière à équilibrer ces deux termes minimise le pic d'utilisation mémoire :

<!--en:00293899-->
Le minimum s'obtient soit en posant $M'(s)=1-T/s^2=0$, soit directement par l'inégalité arithmético-géométrique $T/s+s\ge2\sqrt T$. Le pic mémoire ne croît plus que comme la racine carrée de la longueur du calcul plutôt que linéairement. Comme chaque étape n'est recalculée qu'une seule fois, le surcoût en calcul se limite à une passe avant supplémentaire. Pour $T=400$, des longueurs de segment $s=1,5,10,20,100,400$ donnent un pic mémoire $M=401,85,50,40,104,401$, dont le minimum est atteint en $s=20=\sqrt{400}$. Pour $T=10^4$, des segments de longueur $s=100$ ne stockent que $200$ valeurs au lieu de $10{,}000$ :cite:`Chen.Xu.Zhang.ea.2016`. La :numref:`fig_mdl-cal-checkpointing` illustre cet ordonnancement.

<!--en:52736240-->
![Sauvegarde sélective des activations sur une bande de $T$ étapes. Le mode inverse standard (en haut) conserve les $T$ valeurs jusqu'à ce que le balayage arrière les utilise. La sauvegarde de points de contrôle (en bas) ne conserve qu'une valeur sur $s$ ; lorsque le balayage arrière atteint un segment, celui-ci est recalculé depuis son point de contrôle puis parcouru à rebours. L'empreinte mémoire vaut $T/s+s$, soit $2\sqrt T$ en $s=\sqrt T$, au prix d'une passe avant supplémentaire.](../img/mdl-cal-checkpointing.svg)

<!--en:e8451f9d-->
Point essentiel, la sauvegarde sélective des activations modifie le compromis temps-mémoire sans changer le moins du monde le gradient, pourvu que le recalcul soit déterministe : les valeurs intermédiaires recalculées sont alors identiques, si bien que les dérivées obtenues coïncident bit pour bit avec le mode inverse ordinaire. Les bibliothèques d'apprentissage profond exposent ce compromis à l'échelle de blocs du réseau, en ne stockant que l'entrée d'un bloc sous point de contrôle et en réexécutant ce bloc lors de la rétropropagation. Cette réserve exige alors de la vigilance. Un bloc réexécuté tire un nouveau masque de dropout à moins que l'état du générateur pseudo-aléatoire ne soit restauré, la normalisation par lots met à jour ses statistiques glissantes une seconde fois, et des noyaux GPU non déterministes ne reproduisent pas nécessairement bit pour bit la première exécution. Appliquer récursivement la même idée à l'intérieur de chaque segment abaisse la mémoire jusqu'à $O(\log T)$ au prix d'un recalcul en $O(T\log T)$.

<!--en:86307fa2-->
## Composer les produits jacobiens

<!--en:c3a4f568-->
La différentiation automatique met à disposition les deux opérateurs linéaires que nos petits moteurs viennent de construire : le JVP en mode direct $\mathbf J\mathbf v$ et le VJP en mode inverse $\mathbf u^\top\mathbf J$. Dès lors que tous deux sont disponibles sous forme de transformations composables, nous pouvons calculer la courbure directionnelle, dériver à travers des solveurs numériques ou assembler des matrices jacobiennes complètes au besoin.

<!--en:2b19da33-->
Le module autograd de MXNet ne propose que le VJP en mode inverse ; le code MXNet ci-dessous contourne donc l'absence de JVP.

<!--en:4ecc4658-->
### Produits jacobienne-vecteur et vecteur-jacobienne

<!--en:df07a826-->
À la :numref:`subsec_autograd_fwd_rev`, nous avons découvert les interfaces des bibliothèques pour ces deux produits. Évaluons-les sur l'application du plan en $(0.5,0.5)$ avec $\mathbf v=\mathbf u=(1,2)$. D'après la matrice jacobienne calculée plus haut avec `Dual`, nous attendons $\mathbf J\mathbf v=(1+2\cdot0.8776,\ 0.5+2)=(2.7552,\ 2.5)$ et $\mathbf u^\top\mathbf J=(1+2\cdot0.5,\ 0.8776+2)=(2,\ 2.8776)$, et les appels aux bibliothèques retrouvent directement ces valeurs.

<!--en:8ee9d5d7-->
Le module autograd de MXNet ne prend en charge que le mode inverse. Cet onglet reconstruit $\mathbf J$ à l'aide de deux VJP, un par ligne, puis la multiplie par $\mathbf v$ ; sur une application $2\times2$, cela ne coûte pas plus cher que deux JVP.

<!--en:a3e400f4-->
Tant un JVP qu'un VJP ne coûtent qu'un unique balayage et ne propagent qu'un vecteur d'informations dérivées, même si le VJP doit en outre conserver sur sa bande les valeurs intermédiaires de la passe avant. Assembler une matrice jacobienne dense de taille $m\times n$ demande $\min(m,n)$ balayages dans le mode le plus économique, ainsi que $mn$ nombres en mémoire. Matérialiser la matrice complète est le bon choix lorsque $n$ est petit, comme dans cet exemple $2\times2$, ou lorsqu'un algorithme a besoin de son déterminant, comme dans les flots normalisants qui transforment les densités de probabilité par $|\det\mathbf J|$.

<!--en:ef532a0e-->
### Produits hessienne-vecteur

<!--en:a7fa6dbb-->
Pour un modèle comptant $n=10^6$ paramètres, la matrice hessienne possède $10^{12}$ coefficients, ce qui occuperait 4 To en float32. Pourtant, les méthodes d'optimisation du second ordre ont rarement besoin de la matrice elle-même. La méthode de Newton n'utilise la hessienne que pour résoudre $\mathbf H\mathbf d=-\nabla\ell$ afin d'obtenir le pas de mise à jour $\mathbf d$, et la méthode de Newton-CG (ou méthode de Newton tronquée) résout ce système linéaire par le gradient conjugué, un solveur itératif qui n'accède à $\mathbf H$ qu'à travers des produits matrice-vecteur $\mathbf H\mathbf v$ :cite:`Nocedal.Wright.2006,Martens.2010`. Pouvons-nous calculer $\mathbf H\mathbf v$ sans jamais former $\mathbf H$ ?

<!--en:63508c37-->
Oui, en composant le mode inverse et le mode direct. Comme la hessienne est la matrice jacobienne de l'application gradient $\nabla\ell$, le produit $\mathbf H\mathbf v$ est simplement un JVP du gradient, qui mesure la vitesse à laquelle le gradient varie dans la direction $\mathbf v$ :

<!--en:f447f6eb-->
Un balayage inverse évalue $\nabla\ell$, et une passe en mode direct à travers ce calcul de gradient, initialisée avec la tangente $\mathbf v$, le dérive le long de $\mathbf v$. Cette composition est appelée *mode direct sur mode inverse* (forward over reverse) :cite:`Pearlmutter.1994`. Quelle que soit la dimension $n$, son coût n'excède qu'un petit multiple constant du calcul d'un seul gradient.

<!--en:0e4d455a-->
La fonction log-somme-exp offre un test limpide doté d'une expression explicite. Son gradient est le softmax $\mathbf p$, si bien que sa hessienne est la matrice jacobienne du softmax (:numref:`sec_mdl-matrix-calculus`, autrement dit la matrice de covariance d'un vecteur one-hot $\mathbf e_J$ où $J$ est tiré selon $\mathbf p$). Par conséquent,

<!--en:874d19b5-->
où $\odot$ désigne la multiplication élément par élément. Évaluer le membre de droite ne demande que $3n$ multiplications et ne construit jamais de matrice $n\times n$. En $\mathbf x=(1,-0.5,2)$ et $\mathbf v=(1,0.5,-1)$, nous avons $\mathbf p=(0.2537,0.0566,0.6897)$ et $\mathbf p^\top\mathbf v=-0.4077$, ce qui donne

<!--en:90ad5fe4-->
Remarquez qu'il s'agit là d'une véritable vérification, contrairement à un test sur une forme quadratique $\tfrac12\mathbf x^\top\mathbf A\mathbf x$. Pour une forme quadratique, le gradient évalué en $\mathbf v$ coïncide par hasard avec $\mathbf H\mathbf v$, de sorte qu'une implémentation erronée pourrait malgré tout réussir le test ; pour la fonction log-somme-exp, $\mathbf H$ dépend de $\mathbf x$, et le gradient en $\mathbf v$, $\operatorname{softmax}(\mathbf v)=(0.574,0.348,0.078)$, n'a rien à voir avec $\mathbf H\mathbf v$.

<!--en:b9dd75ad-->
Lorsque les deux modes sont disponibles, composer le mode direct sur le mode inverse tient en une seule ligne de code.

<!--en:0b19e3fd-->
MXNet ne dispose pas du mode direct, et son autograd du second ordre ne couvre pas `exp`. Cet onglet évalue donc directement l':eqref:`eq_mdl-hvp` par différence finie centrée du gradient en mode inverse avec un pas $h=10^{-4}$ en float64, ce qui concorde avec la formule analytique sur environ huit chiffres.

<!--en:86cf1417-->
Les produits calculés coïncident avec l':eqref:`eq_mdl-ad-lse-hessian` sur toute la précision affichée, sans jamais former la matrice hessienne $3\times3$. Dans l'exercice :exref:`ex_mdl-matrix-calculus-autodiff-hessian-vector-product`, vous construirez ce même produit directement à partir de nos classes `Dual` et `Var`, et comparerez la composition mode direct sur mode inverse à la composition mode inverse sur mode inverse.

<!--en:7c3fde0d-->
### Dérivation implicite

<!--en:4c2a45a6-->
Toutes les quantités d'intérêt ne proviennent pas d'une formule explicite. Beaucoup sont définies implicitement comme la solution d'une équation et calculées par un solveur itératif : le point fixe d'une récurrence, l'équilibre d'un système physique ou le minimiseur d'un problème d'optimisation interne. Enregistrer vingt itérations de Newton sur une bande et rétropropager à travers chacune d'elles fonctionne certes, mais cela stocke tous les itérés intermédiaires et dérive la trajectoire particulière suivie par le solveur. Pouvons-nous obtenir la dérivée à partir de la seule équation de définition ?

<!--en:0e8cd33d-->
Partons du cas le plus simple possible : une seule équation à une inconnue, $g(x,\theta)=x^2-\theta=0$, dont la solution est $x^\star=\sqrt\theta$. Au lieu de dériver la formule explicite, dérivons directement l'identité $x^\star(\theta)^2-\theta\equiv0$ par rapport à $\theta$. Nous obtenons $2x^\star\,dx^\star/d\theta-1=0$, et isoler la dérivée donne

<!--en:ebcdcd34-->
qui est bien la dérivée de $\sqrt\theta$ (égale à $0.25$ en $\theta=4$). Point essentiel, nous n'avons jamais utilisé de formule explicite pour $x^\star$, mais uniquement l'équation $g(x,\theta)=0$ et la valeur de la solution elle-même.

<!--en:efbb7563-->
Le résultat général est le *théorème des fonctions implicites* :cite:`Rudin.1976`, que nous énonçons sans démonstration. Soit $\mathbf g(\mathbf x,\boldsymbol\theta)$ une application de $\mathbb R^d\times\mathbb R^p$ dans $\mathbb R^d$ ; supposons $\mathbf g$ continûment dérivable au voisinage d'une solution $(\mathbf x^\star,\boldsymbol\theta)$ de $\mathbf g=\mathbf 0$, et supposons la matrice jacobienne $\partial\mathbf g/\partial\mathbf x$ inversible en ce point. Alors, au voisinage de $\boldsymbol\theta$, la solution s'écrit comme une fonction dérivable $\mathbf x^\star(\boldsymbol\theta)$. Appliquer la règle de la chaîne à l'identité $\mathbf g(\mathbf x^\star(\boldsymbol\theta),\boldsymbol\theta)\equiv\mathbf 0$ donne $\frac{\partial\mathbf g}{\partial\mathbf x}\frac{\partial\mathbf x^\star}{\partial\boldsymbol\theta}
+\frac{\partial\mathbf g}{\partial\boldsymbol\theta}=\mathbf 0$, et par conséquent

<!--en:87c3eecb-->
Les deux matrices jacobiennes du membre de droite sont évaluées uniquement à la solution $(\mathbf x^\star,\boldsymbol\theta)$. Calculer la matrice complète des dérivées coûte une résolution de système linéaire avec $\partial\mathbf g/\partial\mathbf x$ par paramètre, quel que soit le nombre d'itérations effectuées par le solveur. Mieux encore, sous forme de VJP, une seule résolution de système linéaire suffit pour l'ensemble des paramètres : $\mathbf u^\top\partial\mathbf x^\star/\partial\boldsymbol\theta
=-\mathbf a^\top\partial\mathbf g/\partial\boldsymbol\theta$, où le vecteur adjoint $\mathbf a$ est solution de $(\partial\mathbf g/\partial\mathbf x)^\top\mathbf a=\mathbf u$.

<!--en:5d2f2aea-->
Ce même principe sous-tend plusieurs techniques majeures de l'apprentissage automatique : la méthode de l'état adjoint pour dériver à travers des solveurs d'EDO (:numref:`sec_mdl-adjoint-method`), les modèles profonds à l'équilibre (deep equilibrium models) :cite:`Bai.Kolter.Koltun.2019` qui définissent toute une couche comme un point fixe $\mathbf z^\star=\mathbf f(\mathbf z^\star,\boldsymbol\theta)$ et l'entraînent via l':eqref:`eq_mdl-implicit-grad`, ainsi que le réglage d'hyperparamètres par descente de gradient à travers une minimisation interne.

<!--en:7e035981-->
Testons l':eqref:`eq_mdl-implicit-grad` sur un système non linéaire $2\times2$, $g_1=x_1^2+\theta x_2-2=0$ et $g_2=x_1x_2+\theta-1=0$, résolu en vingt itérations de Newton, puis comparons le gradient implicite à une différence finie centrée appliquée à la sortie du solveur.

<!--en:c1d8902e-->
Les deux vecteurs concordent sur toute la précision de la différence finie, sans qu'aucune des vingt itérations de Newton ne soit jamais apparue dans la formule implicite. Comme la dérivée ne dépend que de $\mathbf g$ et de la solution $\mathbf x^\star$, n'importe quel solveur convergeant vers la même racine produit exactement le même gradient.

<!--en:1ec136f4-->
Comme tout théorème, le théorème des fonctions implicites possède deux limites bien nettes, toutes deux faciles à observer en pratique. Premièrement, $\partial\mathbf g/\partial\mathbf x$ doit être inversible à la solution. Dans notre exemple scalaire $x^2=\theta$, en $\theta=0$ nous avons $\partial g/\partial x=2x^\star=0$, de sorte que la formule divise par zéro, reflétant la tangente verticale de $\sqrt\theta$ à l'origine. Deuxièmement, la formule suppose que le solveur a effectivement convergé. Pour voir ce qui se passe lorsqu'il n'a pas convergé, exécutons la méthode de Newton sur $x^2=4$ en partant de $x=1$ et arrêtons-nous prématurément après $k=1,2,3$ itérations, en comparant la formule implicite $1/(2\tilde x_k)$ évaluée à l'itéré non convergé $\tilde x_k$ avec la dérivée du solveur déroulé sur $k$ pas lui-même (estimée par différence centrée en $\theta$).

<!--en:15e7b68c-->
Après une, deux et trois itérations, la méthode de Newton atteint $2.5$, $2.05$ et $2.00061$. Face à la dérivée exacte $0.25$, la formule implicite renvoie $0.2000$, $0.2439$ et $0.2499$, tandis que la dérivée déroulée donne $0.5000$, $0.2900$ et $0.2509$. Toutes deux sont inexactes avant convergence : la formule implicite hérite de l'erreur résiduelle du solveur, et la dérivée déroulée, qui dérive la trajectoire tronquée des itérations, s'en écarte encore davantage ici. Le remède est immédiat : laisser d'abord converger le solveur.

<!--en:88dbf7c8-->
Un problème fondamental demeure ouvert. La différentiation automatique calcule le produit $\mathbf J_K\cdots\mathbf J_1$ avec exactitude à l'arrondi en virgule flottante près, mais elle ne peut modifier la valeur de ce produit. À travers de nombreuses couches, un long produit de matrices jacobiennes peut toujours s'atténuer ou exploser géométriquement (:numref:`sec_mdl-matrix-calculus`), et un gradient exact égal à $10^{-20}$ n'est pas plus utile à l'entraînement que zéro. Maîtriser la disparition et l'explosion du gradient exige des choix soigneux d'initialisation et d'architecture, que nous aborderons à partir de la :numref:`sec_numerical_stability`.

<!--en:30ac03ff-->
## Résumé

<!--en:9533ec94-->
La dérivée d'un programme est le produit des matrices jacobiennes de ses étapes élémentaires, et la différentiation automatique évalue ce produit contre un vecteur graine de sorte que chaque étape reste un produit matrice-vecteur plutôt qu'un produit matrice-matrice. Le mode direct exécute le programme sur des nombres duaux afin de calculer un produit jacobienne-vecteur (une direction d'entrée) par passe ; le mode inverse enregistre une bande lors de la passe avant puis la rejoue à rebours pour calculer un produit vecteur-jacobienne (une direction de sortie) par passe. La forme de la matrice jacobienne détermine quel mode est le plus économique. Comme une perte scalaire ne possède qu'une seule sortie, un unique balayage inverse fournit tous les gradients des paramètres pour environ trois fois le coût d'évaluation de la perte. Sur $(\sum_j x_j^2)^2$ à $n=200$ entrées, le mode inverse a effectué $802$ opérations contre $80{,}200$ pour le mode direct. La mémoire occupée par la bande croît linéairement avec la longueur $T$ du calcul, et la sauvegarde sélective des activations abaisse le pic mémoire à $2\sqrt T$ au prix d'une passe avant supplémentaire. Enfin, composer le mode direct sur le mode inverse permet de calculer des produits hessienne-vecteur pour un petit multiple constant d'une évaluation de gradient, et le théorème des fonctions implicites dérive la sortie d'un solveur à l'aide d'une unique résolution linéaire à la solution convergée.

<!--en:2294243a-->
## Exercices

<!--en:a52fb2b6-->
1. [code] **Nombres duaux et pas complexe.** Prenez $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ en $\mathbf x_0=(0.5,0.5)$ ainsi que la deuxième colonne $\mathbf J\mathbf e_2=(\cos0.5,\ 1)$ de sa matrice jacobienne. La différence finie centrée $(\mathbf f(\mathbf x_0+t\mathbf e_2)-\mathbf f(\mathbf x_0-t\mathbf e_2))/(2t)$ comporte une erreur de troncature d'ordre $t^2$ à laquelle s'ajoute une erreur d'arrondi d'ordre $u/t$, où $u\approx10^{-16}$ désigne l'unité d'arrondi en float64.
    1. Prédisez le pas optimal et la plus petite erreur accessible, puis vérifiez cette prédiction pour $t=10^{-1},10^{-2},\ldots,10^{-12}$ (vous devriez trouver environ $2\times10^{-11}$ au voisinage de $t=10^{-5}$). Comparez ce résultat à une unique passe de `Dual` initialisée avec la graine $\mathbf e_2$. Pourquoi aucun pas de discrétisation n'intervient-il dans le calcul sur nombres duaux ?
    1. Répétez la question (a) pour la première colonne $\mathbf J\mathbf e_1$, et expliquez pourquoi la différence centrée y est exacte pour tout $t$, aux erreurs d'arrondi près. (Indication : $\mathbf f$ est un polynôme de degré deux en $x$.)
    1. Remplacer $\varepsilon$ par l'unité imaginaire $i$ fournit l'estimateur à pas complexe $\operatorname{Im}\mathbf f(\mathbf x_0+it\mathbf e_2)/t$ :cite:`Squire.Trapp.1998`, valide pour toute application $\mathbf f$ se prolongeant analytiquement aux arguments complexes, ce qui est le cas ici. Développez $\mathbf f(\mathbf x_0+it\mathbf e_2)$ à l'ordre trois en $t$ et montrez que l'erreur de cet estimateur est en $O(t^2)$. Pourquoi cet estimateur ne soustrait-il aucun couple de nombres presque égaux ?
    1. Évaluez l'estimateur à pas complexe à l'aide de l'arithmétique complexe de NumPy pour $t=10^{-1},10^{-2},\ldots,10^{-20}$ et comparez ses erreurs à celles de la question (a). Quelle différence entre $\varepsilon^2=0$ et $i^2=-1$ engendre l'erreur en $O(t^2)$ du pas complexe ?

<!--en:170a9bf5-->
1. [code] **Gradient par rapport aux hyperparamètres.** Une régression ridge dotée d'une pénalité $\lambda_j>0$ par variable explicative ajuste

   $$\mathbf w^\star(\boldsymbol\lambda)=\operatorname*{argmin}_{\mathbf w}\ \|\mathbf X\mathbf w-\mathbf y\|^2+\sum_{j=1}^d\lambda_jw_j^2$$

   sur les données d'entraînement $(\mathbf X,\mathbf y)$, et sa perte de validation sur $(\mathbf X_{\text{v}},\mathbf y_{\text{v}})$ vaut $V(\boldsymbol\lambda)=\|\mathbf X_{\text{v}}\mathbf w^\star(\boldsymbol\lambda)-\mathbf y_{\text{v}}\|^2$.
    1. Montrez que $\mathbf w^\star$ résout $\mathbf g(\mathbf w,\boldsymbol\lambda)=(\mathbf X^\top\mathbf X+\operatorname{diag}(\boldsymbol\lambda))\,\mathbf w-\mathbf X^\top\mathbf y=\mathbf 0$, et utilisez l':eqref:`eq_mdl-implicit-grad` pour établir l'expression de $\partial\mathbf w^\star/\partial\boldsymbol\lambda$.
    1. Montrez que $\nabla_{\boldsymbol\lambda}V=-\mathbf a\odot\mathbf w^\star$, où $\mathbf a$ est solution d'un unique système linéaire de matrice $\mathbf X^\top\mathbf X+\operatorname{diag}(\boldsymbol\lambda)$, et précisez son second membre. Combien de résolutions linéaires exige la voie directe passant par $\partial\mathbf w^\star/\partial\boldsymbol\lambda$ pour $d$ pénalités, et combien en exige cette voie adjointe ?
    1. Implémentez $V$ ainsi que le gradient adjoint en NumPy sur des données aléatoires comprenant $50$ exemples d'entraînement, $50$ exemples de validation et $d=10$ variables explicatives. Vérifiez le gradient par rapport aux différences finies centrées de $V$.

    *Adapté de Alan Edelman et Steven G. Johnson, [Matrix Calculus for Machine Learning and Beyond, problem set 2](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_pset2.pdf), MIT 18.S096, IAP 2023, Problem 1.*

<!--en:00f5d7af-->
1. [code] **Produit hessienne-vecteur.** ● La fonction $f(\mathbf x)=\bigl(\sum_j x_j^2\bigr)^2$ de la :numref:`subsec_mdl-cost-asymmetry`, évaluée sur les entrées `xs0` avec $n=200$, est construite uniquement à partir d'additions et de multiplications, de sorte que tant `Dual` que `Var` peuvent l'évaluer.
    1. Établissez l'expression de $\nabla f$ et de la hessienne $\mathbf H$ de $f$, puis écrivez $\mathbf H\mathbf v$ sous une forme qui ne construit jamais $\mathbf H$.
    1. Tirez une direction aléatoire $\mathbf v$, encapsulez chaque entrée $x_j$ sous la forme `Var(Dual(x_j, v_j))` et exécutez `backprop`. Montrez que les parties valeurs des adjoints obtenus forment $\nabla f$ tandis que leurs composantes en $\varepsilon$ forment $\mathbf H\mathbf v$, puis comparez les deux aux formules de (a) ainsi qu'au produit hessienne-vecteur de la :numref:`subsec_mdl-hvp` appliqué à cette même fonction $f$. Quelles opérations des fermetures arrière s'exécutent en arithmétique duale, et pourquoi cela réalise-t-il bien une composition mode direct sur mode inverse au sens de l':eqref:`eq_mdl-hvp` ?
    1. Imbriquez plutôt la bande en elle-même. Encapsulez chaque entrée sous la forme `Var(Var(x_j))` et exécutez `backprop` ; les adjoints sont désormais des objets `Var`. Formez $\sum_j(\nabla f)_jv_j$ à partir d'eux et exécutez `backprop` sur cette somme afin d'obtenir $\mathbf H\mathbf v$ par mode inverse sur mode inverse. Comptez les objets `Var` créés par chacune des deux méthodes, par exemple à l'aide d'un compteur dans `Var.__init__`, et comparez ces deux totaux à celui d'un simple calcul de gradient. Laquelle des deux méthodes enregistre la passe arrière sur une bande, et quel en est le coût en mémoire ?
   :exlabel:`ex_mdl-matrix-calculus-autodiff-hessian-vector-product`

<!--en:f3e2a5f3-->
1. [code] **Sauvegarde de points de contrôle sur la bande.** ● Soit $x_k=x_{k-1}-0.01\,x_{k-1}^2$ pour $k=1,\ldots,T$ avec $T=400$ et $x_0=1$, et dérivez $x_T$ par rapport à $x_0$. Comme `Var` ne comporte pas de soustraction, enregistrez chaque étape sous la forme `x + (-0.01) * x * x`.
    1. Enregistrez la chaîne sur la bande avec `backprop` standard et comptez le nombre de nœuds détenus par la bande au moment où démarre le balayage arrière.
    1. La fonction `backprop` initialise l'adjoint de sortie à la graine $1$. Généralisez-la pour qu'elle accepte une graine quelconque. Montrez qu'enregistrer un segment $x_i\mapsto x_j$ à partir d'une nouvelle feuille pour $x_i$, puis exécuter la version généralisée de `backprop` depuis $x_j$ avec la graine $\partial x_T/\partial x_j$, renvoie $\partial x_T/\partial x_i$ dans l'adjoint de cette feuille.
    1. Implémentez l'ordonnancement de la :numref:`fig_mdl-cal-checkpointing` avec des segments de $s$ étapes : une passe avant en flottants ordinaires qui stocke $x_0,x_s,x_{2s},\ldots$, suivie d'une passe arrière qui réenregistre un segment à la fois, du dernier au premier, et applique (b). Vérifiez que le résultat est identique au gradient obtenu en (a).
    1. Pour $s\in\{1,5,10,20,100,400\}$, indiquez le nombre de points de contrôle stockés, la taille maximale de la bande en nombre d'étapes, ainsi que le nombre d'évaluations de l'étape $x\mapsto x-0.01x^2$ en incluant la première passe avant. Confirmez l'empreinte mémoire $T/s+s$ de l':eqref:`eq_mdl-ad-checkpoint-memory`, à savoir $401,85,50,40,104,401$, et son minimiseur $s=\sqrt T=20$. Répétez ce balayage pour $T=100$ et $T=1600$ sur les diviseurs $s\le800$ de $T$ (un segment unique de $1600$ étapes dépasse la limite de récursion par défaut de Python dans `backprop`). Comment le $s$ optimal évolue-t-il avec $T$, et combien d'évaluations d'étape le meilleur ordonnancement demande-t-il ?

<!--en:6fe9c6e5-->
1. [extended] **Couche à l'équilibre.** ●● Une couche profonde à l'équilibre :cite:`Bai.Kolter.Koltun.2019` produit en sortie le point fixe

   $$\mathbf z^\star=\tanh(\mathbf W\mathbf z^\star+\mathbf c),$$

   où $\mathbf c$ dépend de l'entrée de la couche. Soit la perte $\ell=\tfrac12\|\mathbf z^\star-\mathbf y\|^2$, et notez $\mathbf D=\operatorname{diag}\bigl(1-(z^\star_1)^2,\ldots,1-(z^\star_d)^2\bigr)$ la dérivée de $\tanh$ au point fixe.
    1. Montrez que l'application $\mathbf z\mapsto\tanh(\mathbf W\mathbf z+\mathbf c)$ est contractante lorsque $\|\mathbf W\|_2<1$, de sorte que le point fixe existe et est unique, et que $\mathbf I-\mathbf D\mathbf W$ est alors inversible. Utilisez l':eqref:`eq_mdl-implicit-grad` pour établir l'expression de $\nabla_{\mathbf W}\ell$, et montrez qu'elle vaut $(\mathbf D\mathbf a)(\mathbf z^\star)^\top$ pour le vecteur adjoint $\mathbf a$ solution de $(\mathbf I-\mathbf D\mathbf W)^\top\mathbf a=\mathbf z^\star-\mathbf y$.
    1. Prenez $d=20$, une matrice $\mathbf G\in\mathbb R^{d\times d}$ à coefficients suivant la loi normale centrée réduite, $\mathbf S=\mathbf G+\mathbf G^\top$, et $\mathbf W=\rho\,\mathbf S/\|\mathbf S\|_2$ pour $\rho\in\{0.5,0.9,0.99\}$, puis tirez les coefficients de $\mathbf c$ et de $\mathbf y$ indépendamment selon $\mathcal N(0,0.1^2)$. En NumPy, calculez $\mathbf z^\star$ par itération de point fixe ainsi que le gradient de (a) à l'aide d'une unique résolution linéaire. Vérifiez quelques-uns de ses coefficients par différences finies centrées de $\ell$.
    1. La dérivation déroulée exécute $K$ itérations à partir de $\mathbf z_0=\mathbf 0$ et rétropropage à travers chacune d'elles. Implémentez ce balayage arrière à la main, à raison d'un VJP par itération. Tracez en fonction de $K$ l'erreur du gradient déroulé par rapport au gradient de (b), conjointement avec l'erreur directe $\|\mathbf z_K-\mathbf z^\star\|$. Comparez le taux de décroissance de ces deux erreurs au rayon spectral de $\mathbf D\mathbf W$. Comment le rapport des deux erreurs se comporte-t-il lorsque $K$ croît, et pourquoi ? Comment la mémoire requise par chacun des deux gradients évolue-t-elle avec $K$ ?
    1. Remplacez la résolution linéaire par $m$ pas de l'itération $\mathbf a\leftarrow(\mathbf z^\star-\mathbf y)+(\mathbf D\mathbf W)^\top\mathbf a$ à partir de $\mathbf a=\mathbf 0$, une série de Neumann tronquée utilisée par :citet:`Geng.Zhang.Bai.ea.2021` comme *gradient fantôme*. Montrez que cet adjoint tronqué fournit le même gradient qu'une rétropropagation à travers $m$ itérations démarrées en $\mathbf z^\star$. Tracez le cosinus de l'angle entre le gradient tronqué et le gradient exact en fonction de $m$ pour chaque valeur de $\rho$. Le gradient obtenu pour $m=1$ ne nécessite aucune résolution linéaire et correspond à la rétropropagation sans matrice jacobienne introduite par :citet:`Fung.Heaton.Li.ea.2022`. Demeure-t-il une direction de descente pour $\ell$ ?

<!--en:0fb82e53-->
1. [code] **Dérivées secondes en une seule passe avant.** Adjoignons un symbole $\varepsilon$ vérifiant $\varepsilon^3=0$ (mais $\varepsilon^2\neq0$), et représentons $a+b\varepsilon+c\varepsilon^2$ par un triplet $(a,b,c)$.
    1. Établissez la formule du produit $(a,b,c)(a',b',c')=(aa',\ ab'+ba',\ ac'+bb'+ca')$, et montrez que pour une fonction analytique $\varphi$, $\varphi(a+b\varepsilon+c\varepsilon^2)=\varphi(a)+\varphi'(a)\,b\,\varepsilon+\bigl(\varphi'(a)\,c+\tfrac12\varphi''(a)\,b^2\bigr)\varepsilon^2$.
    1. Implémentez `Dual2` avec `__add__`, `__mul__`, `sin` et `exp`, puis évaluez $f(x)=\sin(x^2)+e^x$ sur $(1.3,1,0)$. Montrez que le résultat vaut $(f(1.3),\ f'(1.3),\ \tfrac12f''(1.3))$, et vérifiez que $f''(1.3)\approx-3.2806$ concorde avec la formule analytique $f''(x)=2\cos x^2-4x^2\sin x^2+e^x$.
    1. Pour $\ell:\mathbb R^n\to\mathbb R$ dont les entrées sont initialisées avec une direction graine $\mathbf v$, que renvoie la composante en $\varepsilon^2$ ? (Réponse : $\tfrac12\mathbf v^\top\mathbf H\mathbf v$, un scalaire.) Combien de telles passes faut-il pour reconstituer le vecteur $\mathbf H\mathbf v$ par polarisation, par comparaison avec une seule passe en mode direct sur mode inverse ?
    1. Écrivez $\varepsilon$ sous la forme d'une matrice $3\times3$ vérifiant $\varepsilon^3=\mathbf 0$ et vérifiez le produit de la question (a) par multiplication matricielle.

<!--en:d09b7bf1-->
[Discussions](https://d2l.discourse.group/t/36827)

<!--en:7cb316d6-->
Différentiation automatique<br>**nombres duaux et mode direct · mode inverse et bande · gradients des paramètres · sauvegarde sélective · HVP · dérivation implicite**

<!--en:bbc05a5a-->
::: {.slide title="12 jours contre 30 millisecondes : l'écart à 10⁸ paramètres"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:651d8fa2-->
- **Différences finies ($10^8$ passes) :** perturber $10^8$ paramètres un par un à 10 ms par passe prend environ 11,6 jours par pas.

<!--en:c0a65159-->
- **Autodiff en mode inverse (1 balayage) :** renvoie les $10^8$ dérivées partielles exactes en environ 3 durées de passe avant (environ 30 ms).

<!--en:ae40f438-->
- **Colonnes contre lignes de $\mathbf{J} = \mathbf{J}_K \cdots \mathbf{J}_1$ :** le mode direct propage 1 colonne d'entrée par passe ; le mode inverse propage 1 ligne de sortie.

<!--en:2610faa3-->
::: {.slide title="Nombres duaux : tronquer algébriquement les séries de Taylor"}

<!--en:332313f5-->
[Algèbre du mode direct]{.kicker}

<!--en:4f28132f-->
- **Arithmétique duale ($a + b\varepsilon$ avec $\varepsilon^2 = 0$) :** $(a + b\varepsilon)(c + d\varepsilon) = ac + (ad + bc)\varepsilon$ encode automatiquement la règle du produit.

<!--en:6b04d306-->
- **Puissances exactes en $x = 3$ :** $(3 + \varepsilon)^2 = 9 + 6\varepsilon$ et $(3 + \varepsilon)^3 = 27 + 27\varepsilon$ sans aucune erreur liée à un pas.

<!--en:f06cbc23-->
- **Isomorphisme avec les matrices $2 \times 2$ :** $a + b\varepsilon \leftrightarrow \left(\begin{smallmatrix}a & b \\ 0 & a\end{smallmatrix}\right)$.

<!--en:8c27ac44-->
::: {.slide title="Démontrer que l'évaluation duale renvoie les dérivées exactes"}

<!--en:9dbe3b2b-->
[Récurrence structurelle]{.kicker}

<!--en:095e02f6-->
- **Opérations élémentaires surchargées :** définir $\varphi(a + b\varepsilon) = \varphi(a) + \varphi'(a)b\varepsilon$ garantit $f(x + 1\varepsilon) = f(x) + f'(x)\varepsilon$ pour tout programme composé.

<!--en:41439316-->
- **Démonstration par récurrence structurelle :** les cas de base ($c + 0\varepsilon$, $x + 1\varepsilon$) et les étapes de récurrence ($+$, $\times$, $\varphi \circ g$) préservent les dérivées exactes du chemin exécuté, à travers boucles et branchements.

<!--en:ef769299-->
::: {.slide title="Implémenter les nombres duaux par surcharge d'opérateurs"}

<!--en:19b3043c-->
[Moteur en mode direct]{.kicker}

<!--en:b58b88bd-->
En Python, une courte classe `Dual(a, b)` surcharge `+`, `*`, `sin`, `exp` et `log` afin de propager côte à côte la valeur `a` et la tangente `b` ($\dot{v}$). Évaluer $f(x) = \sin(x^2) + e^x$ sur `Dual(1.3, 1.0)` renvoie $f(1.3)$ et $f'(1.3) = 2x\cos(x^2) + e^x$ en un seul appel :

<!--en:76955e2d-->
Tant la valeur de la fonction $4.6622$ que la dérivée $3.360101$ coïncident avec la formule analytique sur toutes les décimales affichées, sans aucun pas à régler.

<!--en:fb520941-->
::: {.slide title="Mode direct sur log-somme-exp : une passe par entrée"}

<!--en:c192c596-->
[Le goulot d'étranglement en O(n)]{.kicker}

<!--en:4786f646-->
- **Une dérivée partielle par exécution :** initialiser l'entrée $j$ avec `Dual(x_j, 1.0)` n'extrait que $\partial\ell/\partial x_j = p_j$, ce qui exige $n$ passes pour $n$ entrées.

<!--en:0e36160e-->
::: {.slide title="Produits jacobienne-vecteur (JVP) et tangentes vectorielles"}

<!--en:a9290b1c-->
[Colonnes et coût arithmétique]{.kicker}

<!--en:40fe3780-->
- **JVP directionnel :** initialiser les entrées avec $\mathbf{x} + \mathbf{v}\varepsilon$ évalue $\mathbf{f}(\mathbf{x}) + (\mathbf{J}\mathbf{v})\varepsilon$ en une passe.

<!--en:549b80fc-->
- **Illusion des tangentes vectorielles :** passer des tableaux tangents de longueur $n$ formant $\mathbf{I}_n$ s'exécute en un seul appel Python, mais effectue la même arithmétique vectorielle en $O(n)$ à chaque opération élémentaire.

<!--en:a7b8faee-->
::: {.slide title="Deux ordres d'association : JVP (à droite) et VJP (à gauche)"}

<!--en:6eb31bba-->
[Règle de complexité]{.kicker}

<!--en:2a8139a2-->
- **Ne jamais matérialiser les matrices jacobiennes intermédiaires :** les moteurs d'autodiff multiplient un vecteur graine à travers $\mathbf{J} = \mathbf{J}_K \mathbf{J}_{K-1} \cdots \mathbf{J}_1$ étape par étape, soit en mode direct ($\mathbf{J}\mathbf{v} = \mathbf{J}_K(\cdots(\mathbf{J}_1\mathbf{v}))$), soit en mode inverse :
  $$\mathbf{u}^\top\mathbf{J} = \bigl((\mathbf{u}^\top\mathbf{J}_K)\mathbf{J}_{K-1}\cdots\bigr)\mathbf{J}_1$$

<!--en:6452ac3f-->
- **S'aligner sur la plus petite dimension de $\mathbf{J} \in \mathbb{R}^{m \times n}$ :**
  - **mode direct :** $1$ balayage par direction d'entrée ($n$ balayages pour $\mathbf{J}$ complète ; idéal lorsque $n \ll m$).
  - **mode inverse :** $1$ balayage par direction de sortie ($m$ balayages pour $\mathbf{J}$ complète ; pour une perte scalaire $m = 1$, **un seul balayage** fournit tout le gradient).

<!--en:1d7d183c-->
::: {.slide title="Pourquoi le mode inverse a besoin d'une bande (liste de Wengert)"}

<!--en:b5685e3f-->
[Asymétrie d'exécution]{.kicker}

<!--en:2ee9baee-->
- **Tangentes ($\dot{v}$) contre adjoints ($\bar{v}$) :**
  - la tangente $\dot{v} = \frac{\mathrm{d}v}{\mathrm{d}x}$ ne dépend que des opérations situées **avant** $v$ et se propage vers l'avant avec les valeurs sans stocker d'historique.
  - l'adjoint $\bar{v} = \frac{\mathrm{d}\ell}{\mathrm{d}v}$ dépend de chaque nœud consommateur situé **après** $v$ ($\bar{v} = \sum_c \bar{c}\frac{\partial c}{\partial v}$) et remonte à contre-courant de l'exécution.

<!--en:71f2c2b4-->
- **Exécution en deux phases (Wengert, 1964 ; Linnainmaa, 1970) :** le mode inverse doit d'abord exécuter le programme vers l'avant en enregistrant chaque opération et valeur intermédiaire sur une **bande**, puis rejouer cette bande dans l'ordre topologique inverse à partir de $\bar{\ell} = 1$.

<!--en:147356e1-->
::: {.slide title="Anatomie d'un moteur à bande en mode inverse de 40 lignes"}

<!--en:4676a2d3-->
[Moteur en mode inverse]{.kicker}

<!--en:cc945a28-->
- **1. Nœud du DAG (`Var`) :** stocke `.value`, `.grad` (initialisé à `0.0`), `._parents` et `._backward(g)`.

<!--en:56ae4a61-->
- **2. Fermetures VJP locales :** l'addition ajoute `g` aux deux parents ; la multiplication multiplie `g` par l'attribut `.value` direct de l'*autre* parent.

<!--en:46eb9ca7-->
- **3. Tri topologique suffixe :** parcourir `reversed(order)` à partir de `node.grad = 1.0` garantit que tous les adjoints enfants sont accumulés avant l'appel à `v._backward(v.grad)`.

<!--en:6ad7674e-->
::: {.slide title="Dérouler à la main une bande en losange : pourquoi += est obligatoire"}

<!--en:96013fee-->
[Nœuds à consommateurs multiples]{.kicker}

<!--en:dff78b7e-->
- **Bande avant de $y = (uv + u)^2$ en $(2, -3)$ :** enregistre $t = uv = -6$, $r = t + u = -4$ et $y = r \cdot r = 16$.

<!--en:373f8058-->
- **Balayage arrière depuis $\bar{y} = 1$ :**
  - le nœud $r$ alimente **les deux** facteurs de $y = r \cdot r$, d'où $\bar{r} = \bar{y}r + \bar{y}r = -4 + (-4) = -8$, et $\bar{t} = \bar{r}(1) = -8$.
  - l'entrée $u$ alimente **à la fois** $r = t+u$ et $t = uv$, d'où $\bar{u} = \bar{r}(1) + \bar{t}(v) = -8 + (-8)(-3) = 16$, tandis que $\bar{v} = \bar{t}(u) = -16$.

<!--en:0da59514-->
- **Pourquoi `+=` est indispensable :** écraser la valeur avec `=` aux nœuds de divergence $r$ et $u$ perdrait des chemins parallèles.

<!--en:74423e35-->
::: {.slide title="Bande jouet et moteur d'autograd d'une bibliothèque de production"}

<!--en:f989df99-->
[Vérification par le code]{.kicker}

<!--en:5d0bb75e-->
Aussi bien la bande `Var` de 40 lignes que le moteur de différentiation automatique d'une bibliothèque de production (qui généralise `Var` aux VJP tensoriels) renvoient $\partial y/\partial u = 16$ et $\partial y/\partial v = -16$ :

<!--en:1e6d563a-->
::: {.slide title="Pourquoi les gradients des paramètres coûtent environ 3 passes avant"}

<!--en:37a84155-->
[Budget arithmétique]{.kicker}

<!--en:525f526d-->
- **Trois produits matriciels par couche ($\mathbf{h}_k = \mathbf{W}_k\mathbf{h}_{k-1}$) :**
  1. passe avant : $\mathbf{h}_k = \mathbf{W}_k\mathbf{h}_{k-1}$ ($d_k d_{k-1}$ multiplications, sauvegarde $\mathbf{h}_{k-1}$).
  2. gradient des poids : $\nabla_{\mathbf{W}_k}\ell = \bar{\mathbf{h}}_k\mathbf{h}_{k-1}^\top$ ($d_k d_{k-1}$ multiplications).
  3. remontée de l'adjoint : $\bar{\mathbf{h}}_{k-1} = \mathbf{W}_k^\top\bar{\mathbf{h}}_k$ ($d_k d_{k-1}$ multiplications).

<!--en:b99048fe-->
- **Coût total :** $3\times$ une passe avant (dans la borne de Baur-Strassen de $3\text{--}5\times$).

<!--en:6c3ac6bf-->
::: {.slide title="Mesurer l'écart du nombre d'opérations : 80 200 contre 802"}

<!--en:a55ebaca-->
[Banc d'essai empirique]{.kicker}

<!--en:80cf68d6-->
- **Banc d'essai $f(\mathbf{x}) = (\sum_{j=1}^{200} x_j^2)^2$ ($2n+1 = 401$ opérations) :** le mode direct effectue $200 \times 401 = 80{,}200$ opérations ; le mode inverse effectue $2 \times 401 = 802$ opérations (accélération d'un facteur $100\times$).

<!--en:4f0b3537-->
::: {.slide title="Le goulot d'étranglement mémoire et la sauvegarde sélective des activations"}

<!--en:c67bfd6a-->
[Compromis mémoire-calcul]{.kicker}

<!--en:8d42df11-->
- **Pourquoi le mode inverse est limité par la mémoire :** un calcul en $T$ étapes conserve les $T$ activations intermédiaires sur la bande jusqu'à ce que le balayage arrière les consomme.

<!--en:dd199fef-->
- **Point de contrôle toutes les $s$ étapes (Chen et al., 2016) :** ne sauvegarder que $T/s$ points de contrôle lors de la passe avant ; lors du balayage arrière, recalculer chaque segment de longueur $s$ depuis son point de contrôle sur une bande locale de taille $s$.

<!--en:ce0e78af-->
- **Longueur optimale de segment $s^\star = \sqrt{T}$ :** le pic mémoire vaut
  $$M(s) = \frac{T}{s} + s \ge 2\sqrt{T}$$
  Pour $T = 400$ ($s^\star = 20$), le pic mémoire est divisé par $10\times$ ($401 \to 40$) au prix d'**une seule passe avant supplémentaire**.

<!--en:8ef60dce-->
::: {.slide title="Primitives composables : JVP et VJP dans les bibliothèques" only="pytorch,tensorflow,jax"}

<!--en:3c39c8b8-->
[Interfaces des bibliothèques]{.kicker}

<!--en:77f637f8-->
Les bibliothèques modernes exposent les deux opérateurs linéaires, `jvp` en mode direct ($\mathbf{J}\mathbf{v}$) et `vjp` en mode inverse ($\mathbf{u}^\top\mathbf{J}$), sous forme de transformations composables d'ordre supérieur. Sur $\mathbf{f}(x, y) = (x + \sin y,\ y + x^2/2)^\top$ en $(0.5, 0.5)^\top$ avec $\mathbf{v} = \mathbf{u} = (1, 2)^\top$ :

<!--en:4be003e2-->
Tant $\mathbf{J}\mathbf{v} = (2.7552, 2.5)^\top$ que $\mathbf{u}^\top\mathbf{J} = (2.0, 2.8776)$ n'exigent qu'un seul balayage et n'allouent jamais de matrice $m \times n$. Ne matérialiser la matrice jacobienne dense $\mathbf{J}$ que lorsque $\min(m, n)$ est petit ou lorsque $\det \mathbf{J}$ est requis (par exemple pour les flots normalisants).

<!--en:f154ddaf-->
::: {.slide title="Primitives composables : JVP et VJP dans les bibliothèques" only="mxnet"}

<!--en:3c39c8b8-2-->
[Interfaces des bibliothèques]{.kicker}

<!--en:176a8091-->
Le mode direct fournit $\mathbf{J}\mathbf{v}$ et le mode inverse fournit $\mathbf{u}^\top\mathbf{J}$. Sur $\mathbf{f}(x, y) = (x + \sin y,\ y + x^2/2)^\top$ en $(0.5, 0.5)^\top$ avec $\mathbf{v} = \mathbf{u} = (1, 2)^\top$ :

<!--en:2da4ced5-->
Le module autograd de MXNet ne prend en charge que le mode inverse. Cet onglet construit $\mathbf{J}$ à partir de deux VJP, un par ligne, puis la multiplie par $\mathbf{v}$ ; sur une application $2\times2$, cela ne coûte pas plus que deux JVP. Ne matérialiser la matrice jacobienne dense $\mathbf{J}$ que lorsque $\min(m, n)$ est petit ou lorsque $\det \mathbf{J}$ est requis (par exemple pour les flots normalisants).

<!--en:7e9d2325-->
::: {.slide title="Produits hessienne-vecteur (HVP) sans former H"}

<!--en:5591a93f-->
[Autodiff du second ordre]{.kicker}

<!--en:2ef33b9a-->
- **Éviter la hessienne de 4 To ($n = 10^6$) :** les méthodes du second ordre n'ont besoin que de $\mathbf{H}\mathbf{v} = \mathbf{J}_{\nabla\ell}(\mathbf{x})\mathbf{v} = \left.\frac{d}{dt}\nabla\ell(\mathbf{x} + t\mathbf{v})\right|_{t=0}$.

<!--en:2a7f9002-->
- **Astuce mode direct sur mode inverse de Pearlmutter :** exécuter un JVP en mode direct (initialisé avec la tangente $\mathbf{v}$) à travers le gradient en mode inverse calcule $\mathbf{H}\mathbf{v}$ en temps et mémoire $O(n)$ sans enregistrer de seconde bande.

<!--en:85b08e80-->
::: {.slide title="Vérifier le HVP direct-sur-inverse sur log-somme-exp" only="pytorch,tensorflow,jax"}

<!--en:f5176dd2-->
[Vérification analytique]{.kicker}

<!--en:8f7befdf-->
Pour la fonction log-somme-exp $\ell(\mathbf{x}) = \log\sum_j e^{x_j}$, le gradient vaut $\mathbf{p} = \operatorname{softmax}(\mathbf{x})$ et la hessienne vaut $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$, d'où $\mathbf{H}\mathbf{v} = \mathbf{p} \odot \mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ en $3n$ multiplications scalaires :

<!--en:3a726c4f-->
En $\mathbf{x} = (1, -0.5, 2)^\top$ et $\mathbf{v} = (1, 0.5, -1)^\top$, la composition mode direct sur mode inverse renvoie $(0.3571, 0.0514, -0.4085)^\top$, coïncidant avec $\mathbf{p}\odot\mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ sur chaque décimale sans construire de matrice $3 \times 3$.

<!--en:78e43d13-->
::: {.slide title="Vérifier le HVP sur log-somme-exp" only="mxnet"}

<!--en:f5176dd2-2-->
[Vérification analytique]{.kicker}

<!--en:8f7befdf-2-->
Pour la fonction log-somme-exp $\ell(\mathbf{x}) = \log\sum_j e^{x_j}$, le gradient vaut $\mathbf{p} = \operatorname{softmax}(\mathbf{x})$ et la hessienne vaut $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$, d'où $\mathbf{H}\mathbf{v} = \mathbf{p} \odot \mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ en $3n$ multiplications scalaires :

<!--en:b6f0d506-->
MXNet ne dispose pas du mode direct, et son autograd du second ordre ne couvre pas `exp`. Cet onglet évalue donc $\mathbf{H}\mathbf{v}$ par différence centrée du gradient en mode inverse avec un pas $h=10^{-4}$ en float64 : en $\mathbf{x} = (1, -0.5, 2)^\top$ et $\mathbf{v} = (1, 0.5, -1)^\top$, il renvoie $(0.3571, 0.0514, -0.4085)^\top$, en accord avec $\mathbf{p}\odot\mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ sans construire de matrice $3 \times 3$.

<!--en:8d284edf-->
::: {.slide title="Dérivation implicite à travers les solveurs itératifs"}

<!--en:e6863620-->
[Théorème des fonctions implicites]{.kicker}

<!--en:fc9c9162-->
- **Couches à l'équilibre ($\mathbf{g}(\mathbf{x}^\star, \boldsymbol{\theta}) = \mathbf{0}$) :** dériver à la racine donne $\frac{\partial\mathbf{x}^\star}{\partial\boldsymbol{\theta}} = -\bigl(\frac{\partial\mathbf{g}}{\partial\mathbf{x}}\bigr)^{-1}\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$ avec une mémoire en $O(1)$ (sans bande déroulant le solveur).

<!--en:9cd03012-->
- **Une seule résolution linéaire adjointe :** résoudre $\bigl(\frac{\partial\mathbf{g}}{\partial\mathbf{x}}\bigr)^\top\mathbf{a} = \mathbf{u}$ une seule fois pour $\mathbf{a} \in \mathbb{R}^d$, puis former $\mathbf{u}^\top\frac{\partial\mathbf{x}^\star}{\partial\boldsymbol{\theta}} = -\mathbf{a}^\top\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$.

<!--en:0a39f007-->
::: {.slide title="Gradient implicite face au déroulement de 20 itérations de Newton"}

<!--en:c43b303c-->
[Gradients indépendants du solveur]{.kicker}

<!--en:4d2a6e25-->
Sur le système non linéaire $2 \times 2$ donné par $g_1(x, \theta) = x_1^2 + \theta x_2 - 2 = 0$ et $g_2(x, \theta) = x_1 x_2 + \theta - 1 = 0$ en $\theta = 0.3$, résoudre $-\bigl(\frac{\partial \mathbf{g}}{\partial \mathbf{x}}\bigr)^{-1}\frac{\partial \mathbf{g}}{\partial \theta}$ une seule fois à la racine convergée $\mathbf{x}^\star$ concorde à 8 chiffres avec les différences centrées du solveur de Newton à 20 itérations :

<!--en:7063b21f-->
Le coût mémoire est en $O(1)$ par rapport au nombre d'itérations $K$ du solveur, et tout solveur (Newton, accélération d'Anderson, itération de point fixe) atteignant $\mathbf{x}^\star$ fournit exactement le même gradient implicite.

<!--en:7bc07111-->
::: {.slide title="Deux modes de défaillance de la dérivation implicite"}

<!--en:de8134d3-->
[Conditions limites]{.kicker}

<!--en:b8430f07-->
- **1. Matrice jacobienne singulière ($\partial g/\partial x = 0$) :** en $\theta = 0$ sur $x^2 - \theta = 0$, l'expression $1/(2x^\star)$ divise par zéro.

<!--en:b573b9d4-->
- **2. Solveur non convergé ($\tilde{x}_k \not\to x^\star$) :** à $k = 1$ pour $\theta = 4$, le gradient implicite ($0.20$) comme le gradient déroulé ($0.50$) manquent $0.25$ tant que l'on n'a pas $k \ge 3$.

<!--en:7ad5fa4d-->
::: {.slide title="Ce que l'autodiff ne corrige pas : les produits mal conditionnés"}

<!--en:9b2d7c33-->
[Perspective architecturale]{.kicker}

<!--en:eedf1d6a-->
- **Évaluation exacte d'un nombre évanescent :** si 50 couches réduisent chacune les activations d'un facteur $0.5\times$, le mode inverse calcule $0.5^{50} \approx 8.9 \times 10^{-16}$ avec rapidité et exactitude, mais l'entraînement bloque malgré tout.

<!--en:d0f98d52-->
- **Remèdes architecturaux :** maintenir les valeurs singulières de $\mathbf{J}_K \cdots \mathbf{J}_1$ proches de $1$ requiert une initialisation de Xavier ou de He, LayerNorm ou BatchNorm, ainsi que des connexions résiduelles.

<!--en:6ba822ce-->
::: {.slide title="Vérification des acquis : différentiation automatique"}

<!--en:b6d9a92f-->
[Révision et pratique]{.kicker}

<!--en:2fa9c400-->
Vérifier la maîtrise des modes direct et inverse, de la sauvegarde sélective et de la dérivation implicite :

<!--en:247cb8b0-->
1. **Choix du mode le plus économique :** supposons qu'un encodeur $\mathbf{f} : \mathbb{R}^{3} \to \mathbb{R}^{1000}$ associe à 3 paramètres de pose de caméra une colonne rendue de 1000 pixels, et que l'on cherche sa matrice jacobienne complète $\mathbf{J}$ de taille $1000 \times 3$. Combien de balayages exige le mode direct par rapport au mode inverse ?

<!--en:b1d28632-->
2. **Budget de sauvegarde sélective des activations :** un réseau récurrent profond est déroulé sur $T = 10{,}000$ pas de temps. Combien d'états intermédiaires le mode inverse standard doit-il stocker, et quel est le pic mémoire minimal $2\sqrt{T}$ atteint par une sauvegarde sélective optimale à un seul niveau ?

<!--en:d1992386-->
3. **Résolution implicite adjointe :** dans une régression ridge $\mathbf{w}^\star(\boldsymbol{\lambda})$ comportant $d = 5000$ pénalités de régularisation $\lambda_j$, calculer directement $\partial\mathbf{w}^\star/\partial\boldsymbol{\lambda}$ exige $5000$ résolutions linéaires. Combien de résolutions linéaires la voie adjointe par VJP requiert-elle pour calculer le gradient de la perte scalaire de validation $V(\mathbf{w}^\star(\boldsymbol{\lambda}))$ par rapport aux $5000$ pénalités ?

<!--en:27050d7c-->
::: {.slide title="Vérification des acquis : différentiation automatique (suite)"}

<!--en:b6d9a92f-2-->
[Révision et pratique]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:98a9757b-->
1. Ici $n = 3 \ll m = 1000$ : **le mode direct n'exige que $3$ balayages JVP** (un par colonne d'entrée $\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3$, sans mémoire de bande), tandis que le mode inverse exigerait $1000$ balayages VJP.

<!--en:25ded5b3-->
2. Le mode inverse standard stocke les $10{,}000$ états ; placer un point de contrôle tous les $s^\star = \sqrt{10{,}000} = 100$ pas ne conserve au plus que $T/s + s = 100 + 100 = 200$ états en mémoire (soit une **réduction mémoire d'un facteur $50\times$** au prix d'une passe avant supplémentaire).

<!--en:0bf63e8e-->
3. **Une seule résolution linéaire ($1$) :** résoudre une fois $(\partial\mathbf{g}/\partial\mathbf{w})^\top \mathbf{a} = \nabla_{\mathbf{w}} V$ pour le vecteur adjoint $\mathbf{a} \in \mathbb{R}^{5000}$ fournit simultanément les $5000$ dérivées par rapport aux hyperparamètres via $-\mathbf{a}^\top(\partial\mathbf{g}/\partial\boldsymbol{\lambda})$.

<!--en:f38cfc42-->
::: {.slide title="Résumé : modes et coûts de la différentiation automatique"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:060e1ce6-->
| Méthode / technique | Mécanisme mathématique | Profil de complexité et de mémoire |

<!--en:93e98a4f-->
| **Mode direct (JVP)** | Nombres duaux $f(\mathbf{x}+\mathbf{v}\varepsilon) = f(\mathbf{x}) + (\mathbf{J}\mathbf{v})\varepsilon$ ($\varepsilon^2=0$) | $1$ passe par graine d'entrée ($n$ passes pour $\mathbb{R}^n \to \mathbb{R}^m$) ; surcoût mémoire en $O(1)$ |

<!--en:7d67e925-->
| **Mode inverse (VJP)** | Bande avant + balayage arrière $\bar{n} = \sum_c \bar{c}\frac{\partial c}{\partial n}$ | $1$ balayage par graine de sortie ($1$ balayage pour une perte scalaire, $\sim 3\times$ les FLOP avant) ; mémoire de bande en $O(T)$ |

<!--en:8ee8d5ac-->
| **Gradient des poids d'une couche** | $\nabla_{\mathbf{W}_k}\ell = \bar{\mathbf{h}}_k \mathbf{h}_{k-1}^\top$, $\bar{\mathbf{h}}_{k-1} = \mathbf{W}_k^\top \bar{\mathbf{h}}_k$ | $2 d_k d_{k-1}$ multiplications arrière contre $1 d_k d_{k-1}$ multiplications avant |

<!--en:644e5d60-->
| **Sauvegarde sélective des activations** | Sauvegarder un pas sur $s$ ; recalculer les segments de longueur $s$ | Réduit la mémoire de bande de $T$ à $T/s + s = 2\sqrt{T}$ en $s = \sqrt{T}$ (+1 passe avant) |

<!--en:4107acde-->
| **HVP direct-sur-inverse** | $\mathbf{H}\mathbf{v} = \mathbf{J}_{\nabla\ell}\mathbf{v} = \frac{d}{dt}\nabla\ell(\mathbf{x}+t\mathbf{v})\big|_{t=0}$ | Produit hessienne-vecteur exact en $O(1)$ balayages sans stockage $O(n^2)$ de la hessienne |

<!--en:4e8aa0fe-->
| **Dérivation implicite** | $\mathbf{g}(\mathbf{x}^\star, \boldsymbol{\theta})=\mathbf{0}$ $\Rightarrow$ $(\frac{\partial\mathbf{g}}{\partial\mathbf{x}})^\top\mathbf{a} = \mathbf{u}$, $\nabla_{\boldsymbol{\theta}}\ell = -\mathbf{a}^\top\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$ | Dérive les racines convergées en $1$ résolution linéaire et une mémoire en $O(1)$ |
