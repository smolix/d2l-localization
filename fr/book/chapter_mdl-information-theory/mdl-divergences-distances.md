<!--en:949c2ad4-->
# f-divergences

<!--en:5590f6c1-->
Tout au long de cet ouvrage, chaque fois que nous ajustons un modèle par maximum de vraisemblance, nous mesurons son adéquation aux données par un unique nombre : la divergence KL. Comme nous l'avons vu à la fin de la :numref:`sec_mdl-information_theory`, celle-ci souffre toutefois d'un angle mort flagrant : elle bondit à l'infini dès l'instant où le modèle attribue une probabilité nulle à un événement qui se produit réellement. Un classifieur rencontre rarement ce problème, car une couche softmax ne produit jamais exactement zéro. En revanche, un réseau génératif qui envoie un vecteur de bruit de faible dimension dans l'espace des images s'y heurte immédiatement, car ses échantillons reposent sur une fine surface au sein de l'espace des images qui peut manquer complètement les vraies données. De quelles autres manières pouvons-nous comparer deux distributions, et quelles comparaisons restent capables de distinguer un modèle presque exact d'un modèle complètement erroné ?

<!--en:680cfe59-->
L'exemple le plus élémentaire qui soit révèle déjà ce qui peut mal tourner. Supposons que les données soient concentrées en un seul point, $P = \delta_0$, tandis que le modèle place toute sa masse en un unique point situé à une distance $d$, $Q = \delta_d$. Intuitivement, un modèle placé en $d = 0.01$ est presque juste alors qu'un modèle en $d = 100$ est très loin du compte ; une fonction de perte utile devrait donc les départager. Le :numref:`tab_mdl-point-mass-table` présente les valeurs renvoyées par cinq comparaisons classiques.

<!--en:bc775f45-->
:Cinq comparaisons des masses ponctuelles $\delta_0$ et $\delta_d$. La ligne MMD utilise le noyau RBF d'échelle de longueur $1$.

<!--en:6e8a594e-->
| comparaison | $d = 0.01$ | $d = 1$ | $d = 100$ |

<!--en:aa88dc72-->
| divergence KL $D_{\textrm{KL}}(P\|Q)$ | $\infty$ | $\infty$ | $\infty$ |

<!--en:ba9a6195-->
| divergence de Jensen-Shannon | $\log 2$ | $\log 2$ | $\log 2$ |

<!--en:f1c9f3e1-->
| distance en variation totale | $1$ | $1$ | $1$ |

<!--en:0e7c00fd-->
| écart maximal des moyennes $\textrm{MMD}^2$ | $0.0001$ | $0.79$ | $2.00$ |

<!--en:0c7949ed-->
| distance de Wasserstein $W_1$ | $0.01$ | $1$ | $100$ |

<!--en:b20f00b9-->
Observons attentivement ce tableau : trois des cinq lignes restent figées lorsque $d$ varie. Un modèle entraîné avec l'une de ces trois pertes reçoit exactement la même valeur en $d = 0.01$ qu'en $d = 100$, et par conséquent un gradient nul par rapport à $d$. Le réseau antagoniste génératif (GAN) originel du :numref:`chap_gans` se trouvait précisément dans cette impasse, puisque son objectif se ramène, à des constantes près, à la ligne de Jensen-Shannon.

<!--en:8668418c-->
Ces trois lignes figées appartiennent à une même famille. La divergence KL compare $P$ et $Q$ à travers le rapport $p/q$ de leurs densités. Si l'on conserve ce rapport de densités tout en faisant varier la fonction convexe qui lui est appliquée, on obtient une vaste famille appelée les *f-divergences*. Tous ses membres partagent une même démonstration de positivité, une même méthode d'estimation sur échantillons et une même raison structurelle d'être aveugles à la distance $d$. Les deux dernières lignes, qui varient bel et bien avec $d$, contournent complètement le rapport de densités ; nous les étudierons dans la :numref:`sec_mdl-test-functions-transport`.

<!--en:7462d368-->
Une fois cette famille posée, nous aborderons trois questions récurrentes en apprentissage profond. Premièrement, l'ordre des arguments dans la divergence KL a-t-il de l'importance : placer les données en premier comme pour le maximum de vraisemblance, ou le modèle en premier comme en inférence variationnelle (:numref:`sec_mdl-fwd-vs-rev-kl`) ? Deuxièmement, que garantit concrètement une faible divergence à quiconque tente de distinguer $P$ de $Q$ (:numref:`sec_mdl-tv-pinsker`) ? Troisièmement, que peut-on encore calculer lorsque les deux distributions ne sont connues qu'à travers des échantillons (:numref:`sec_mdl-f-gan-dual`) ? La :numref:`sec_mdl-coding-compression` s'achevait sur cette dernière question, et l'entraînement antagoniste repose tout entier sur sa réponse.

<!--en:eb807b32-->
Dans toute cette section, les logarithmes sont népériens, si bien que les divergences KL et de Jensen-Shannon s'expriment en nats. Nous notons $P$ la loi des données ou la loi cible et $Q$ le modèle, $p$ et $q$ leurs fonctions de masse ou densités respectives, et $u = p/q$ leur *rapport de densités*.

<!--en:d91be9ae-->
Nous pouvons vérifier directement en code chaque entrée du :numref:`tab_mdl-point-mass-table`. La cellule suivante représente $\delta_0$ et $\delta_d$ par les vecteurs de probabilités $(1, 0)$ et $(0, 1)$ sur le support à deux points $\{0, d\}$ et évalue chaque comparaison à partir de sa définition. Trois de ces définitions sont introduites dans la présente section et les deux autres dans la suivante.

<!--en:ff87e4b2-->
## La famille des f-divergences

<!--en:26ce30b4-->
Avant de généraliser la divergence KL, fixons les propriétés minimales que devrait vérifier toute comparaison entre deux lois de probabilité. La famille des f-divergences émerge alors naturellement lorsqu'on se demande quels ingrédients la démonstration de positivité de KL utilise réellement.

<!--en:82996d4e-->
### Divergences et distances

<!--en:99ce8e45-->
Au minimum, une « distance entre distributions » doit s'annuler lorsque les deux distributions coïncident et demeurer strictement positive lorsqu'elles diffèrent. On appelle **divergence** toute fonction de deux distributions possédant cette propriété :

<!--en:9ecde5d7-->
Rien de plus n'est exigé. Une **distance** (ou métrique), à l'image de la distance euclidienne $\|\mathbf{x} - \mathbf{y}\|$ entre deux vecteurs (:numref:`sec_linear-algebra`), doit en outre être symétrique, $D(P, Q) = D(Q, P)$, et vérifier l'inégalité triangulaire, $D(P, R) \leq D(P, Q) + D(Q, R)$. La divergence KL est bien une divergence : l'inégalité de Gibbs (:numref:`sec_mdl-information_theory`) garantit $D_{\textrm{KL}}(P\|Q) \geq 0$, avec égalité si et seulement si $P = Q$. Elle met toutefois en défaut les deux axiomes supplémentaires d'une distance, comme le montre immédiatement un couple de gaussiennes univariées. Ainsi que nous l'avions calculé dans cette section, la divergence KL entre deux lois gaussiennes s'écrit

<!--en:f9bd0b20-->
Pour $P = \mathcal{N}(0, 1)$ et $Q = \mathcal{N}(0, 4)$, cette formule donne $D_{\textrm{KL}}(P\|Q) \approx 0.318$ nat dans un sens et $D_{\textrm{KL}}(Q\|P) \approx 0.807$ nat dans l'autre : la divergence KL n'est donc pas symétrique. L'inégalité triangulaire tombe en défaut pour une autre raison. Prenons trois gaussiennes de variance unité centrées en $0$, $1$ et $2$ : la formule donne $D_{\textrm{KL}} = \tfrac{1}{2}$ pour chaque paire adjacente, mais $2$ pour la paire extrême, or $2 > \tfrac{1}{2} + \tfrac{1}{2}$. Comme la divergence KL croît tel le *carré* de l'écart entre les moyennes, elle se comporte comme le carré d'une distance euclidienne plutôt que comme une véritable longueur.

<!--en:bc19e042-->
Aucun de ces deux manquements n'a besoin d'être corrigé. Minimiser une divergence ne fait appel ni à la symétrie ni à l'inégalité triangulaire, et l'asymétrie de KL s'avère constituer un authentique choix de modélisation (:numref:`sec_mdl-fwd-vs-rev-kl`). Néanmoins, dès qu'une démonstration doit enchaîner des comparaisons de $P$ à $Q$ puis de $Q$ à $R$, l'inégalité triangulaire redevient indispensable. Heureusement, la famille que nous allons construire renferme également de véritables distances.

<!--en:77fa242b-->
### Le schéma général d'une f-divergence

<!--en:649f569c-->
C'est l'inégalité de Gibbs qui fait de KL une divergence valide. Examinons sa démonstration de près, car toute autre fonction partageant les deux mêmes propriétés engendrera elle aussi une divergence.

<!--en:f0c1afb4-->
Réécrivons tout d'abord la divergence KL comme l'espérance sous $Q$ d'une fonction du rapport de densités $u(x) = p(x)/q(x)$ :

<!--en:721b18fb-->
Vue sous cet angle, la divergence KL pondère chaque issue selon $Q$ et pénalise son rapport de densités par la fonction $u \log u$. Vérifions cette écriture sur notre exemple fil conducteur issu de la :numref:`sec_mdl-information_theory`, le couple discret $P = (0.6, 0.3, 0.1)$ et $Q = (0.2, 0.5, 0.3)$. Ici, les rapports valent $u = 3$, $0.6$ et $\tfrac13$, pondérés par $0.2$, $0.5$ et $0.3$ :

<!--en:3220e14c-->
ce qui redonne bien la divergence KL obtenue précédemment.

<!--en:e72e2b7f-->
Examinons ensuite la démonstration de positivité. Dans la :numref:`sec_mdl-information_theory`, nous avions appliqué une fois l'inégalité de Jensen à $-\log(q/p)$ sous $P$. Transposé sous $Q$ à la fonction $u \log u$, ce même argument en une ligne n'exploite que deux faits : la fonction est convexe, et elle s'annule en $u = 1$. Rien ne nous empêche donc de remplacer $u \log u$ par n'importe quelle fonction réunissant ces deux propriétés. Soit $f : (0, \infty) \to \mathbb{R}$ une fonction convexe telle que $f(1) = 0$, et posons $f(0) = \lim_{u \downarrow 0} f(u)$, valeur éventuellement égale à $+\infty$. Supposons dans un premier temps que $p(x) = 0$ partout où $q(x) = 0$, ce que l'on note $P \ll Q$, afin qu'une espérance prise sous $Q$ voie l'intégralité de $P$. La **f-divergence** de $P$ par rapport à $Q$ est définie par :cite:`Csiszar.1967`

<!--en:fb3f5742-->
Point par point, le rapport $u = p/q$ mesure à quel point $P$ surreprésente ou sous-représente $x$ relativement à $Q$, et $f$ lui inflige une pénalité qui s'annule lorsque $u = 1$. Nous appelons $f$ la *fonction de divergence*. Une grande partie de la littérature l'appelle le générateur de la divergence, et notre code ci-dessous range ces fonctions dans un dictionnaire nommé `generators`. Dans le texte, en revanche, nous réservons le mot *générateur* à un réseau qui produit des échantillons, comme dans la :numref:`sec_gan_objectives`.

<!--en:4541be03-->
Pour caractériser exactement les cas d'annulation de la divergence, il nous faut un léger raffinement de la convexité : nous dirons que $f$ est *strictement convexe en $1$* s'il existe une droite passant par $(1, 0)$ située strictement en dessous de $f$ en tout autre point, autrement dit $f(u) > c\,(u - 1)$ pour tout $u \neq 1$ et une certaine pente $c$.

<!--en:8e09e209-->
**Proposition (positivité).** *Pour toute fonction convexe $f$ vérifiant $f(1) = 0$ et $P \ll Q$,*

<!--en:1020c70b-->
*et si $f$ est strictement convexe en $1$, alors $D_f(P\|Q) = 0$ si et seulement si $P = Q$.*

<!--en:cf32a969-->
**Démonstration.** L'inégalité de Jensen (:numref:`subsec_mdl-jensen`) affirme que $\mathbb{E}[f(U)] \geq f(\mathbb{E}[U])$ pour toute fonction convexe $f$ et toute variable aléatoire $U$. Appliquons-la à $U = u(x)$ pour $x \sim Q$. Tout repose sur une unique identité : le rapport de densités a pour espérance un sous $Q$, puisque $\mathbb{E}_Q[u] = \sum_x q(x)\, p(x)/q(x) = \sum_x p(x) = 1$. Il vient donc

<!--en:b1486db0-->
Pour le cas d'égalité, considérons la droite d'appui $c\,(u - 1)$ située strictement sous $f$ hors de $1$. On a alors $D_f(P\|Q) \geq \mathbb{E}_Q[c\,(u - 1)] = 0$, et l'écart entre les deux membres est l'espérance de $f(u) - c\,(u - 1)$, quantité strictement positive partout où $u \neq 1$. Dès lors, $D_f(P\|Q) = 0$ impose $u(x) = 1$ en tout $x$ tel que $q(x) > 0$, c'est-à-dire $P = Q$. $\blacksquare$

<!--en:1950d86f-->
L'identité $\mathbb{E}_Q[u] = 1$ au cœur de cette démonstration entraîne une seconde conséquence fort commode que nous emploierons à maintes reprises : ajouter à $f$ n'importe quel multiple $c\,(u - 1)$ laisse toutes les divergences inchangées, puisque $\mathbb{E}_Q[c\,(u - 1)] = 0$. Les fonctions $u \log u$ et $u \log u - u + 1$, par exemple, définissent exactement la même divergence KL.

<!--en:1c818a77-->
Jusqu'ici nous avons supposé $P \ll Q$, condition que viole pourtant notre exemple introductif de masses ponctuelles. Un modèle génératif entame son entraînement dans ce même régime, ses échantillons et les données occupant des régions disjointes ; il nous faut donc prolonger $D_f$ afin de traiter les annulations de $q$. Les issues où $p(x) = q(x) = 0$ n'apportent aucune contribution. Là où $p(x) = 0 < q(x)$, la contribution vaut simplement $q(x)\, f(0)$, conformément à la définition déjà posée. Là où $q(x) = 0 < p(x)$, le rapport diverge, et nous définissons la contribution comme la limite de $q\, f(p/q)$ lorsque $q \downarrow 0$. Le changement de variable $t = p/q$ réécrit cette quantité sous la forme $p\, f(t)/t$, dont la limite vaut $p(x)\, f'(\infty)$ en posant $f'(\infty) := \lim_{t \to \infty} f(t)/t$. Pour une fonction convexe $f$, la pente de la sécante $f(t)/t$ et la dérivée $f'(t)$ admettent la même limite à l'infini, ce qui justifie cette notation. Aussi bien $f(0)$ que $f'(\infty)$ peuvent valoir $+\infty$.

<!--en:9704bf33-->
Appliquons maintenant cette règle aux masses ponctuelles $\delta_0$ et $\delta_d$ pour tout $d \neq 0$. En $x = 0$, nous avons $q = 0 < p = 1$, et en $x = d$, nous avons $p = 0 < q = 1$, d'où

<!--en:f2fb3d0b-->
Remarquons que $d$ a disparu du membre de droite. Ce constat va bien au-delà de ce que montrait à lui seul le :numref:`tab_mdl-point-mass-table` : *toute* f-divergence est constante sur des supports disjoints. Incapable de distinguer un léger écart d'un écart béant, elle ne fournit aucun gradient issu de la distance séparant les supports au modèle qu'elle entraîne. Pour la divergence KL, $f(u) = u \log u$ donne $f(0) = 0$ et $f'(\infty) = \lim_{t \to \infty} \log t = \infty$, retrouvant la première ligne du :numref:`tab_mdl-point-mass-table`. Les deux autres lignes figées s'expliquent aussitôt que l'on écrit leurs fonctions de divergence respectives.

<!--en:8092dc62-->
### Fonctions de divergence usuelles

<!--en:f622d520-->
Chaque ligne du :numref:`tab_mdl-f-div-generators` correspond à un choix particulier de $f$, et la :numref:`fig_mdl-f-div-generators` trace six de ces courbes côte à côte. La colonne $f''(1)$, qui relève la courbure en $u = 1$, jouera un rôle central dans la sous-section suivante.

<!--en:707a8742-->
:Fonctions de divergence usuelles. Chaque ligne indique la fonction $f$ définissant une divergence, sa courbure en $u = 1$, si la divergence est symétrique, et si elle (ou sa racine carrée) constitue une distance.

<!--en:8c37f10f-->
| Divergence | $f(u)$ | $f''(1)$ | Symétrique ? | Distance ? |

<!--en:efbacb76-->
| Kullback-Leibler (directe) | $u \log u$ | $1$ | non | non |

<!--en:e6d7146a-->
| KL inverse | $-\log u$ | $1$ | non | non |

<!--en:e24bc821-->
| $\chi^2$ de Pearson | $(u - 1)^2$ | $2$ | non | non |

<!--en:7ec89116-->
| Hellinger au carré $d_{\mathrm{H}}^2$ | $(\sqrt{u} - 1)^2$ | $\tfrac12$ | oui | $d_{\mathrm{H}}$ est une distance |

<!--en:359cffef-->
| variation totale | $\tfrac{1}{2}\lvert u - 1 \rvert$ | aucune (point anguleux) | oui | oui |

<!--en:10b5f4f5-->
| Jensen-Shannon | $\tfrac{u}{2} \log u - \tfrac{u+1}{2} \log \tfrac{u+1}{2}$ | $\tfrac14$ | oui | $\sqrt{\textrm{JS}}$ est une distance |

<!--en:d71b73d7-->
| $\alpha$-divergence ($\alpha \neq 0, 1$) | $\dfrac{u^\alpha-\alpha u+\alpha-1}{\alpha(\alpha-1)}$ | $1$ | seulement en $\alpha = \tfrac{1}{2}$ | racine carrée en $\alpha = \tfrac{1}{2}$ |

<!--en:a5fe3676-->
![Six fonctions de divergence, les courbes lisses étant décalées de $f'(1)(u-1)$ afin d'être tangentes à zéro en $u=1$ sans modifier la divergence associée. Au voisinage de $u=1$, les courbes lisses sont des paraboles ayant pour courbures $1, 1, 2, \tfrac12, \tfrac14$ comme indiqué dans le tableau, tandis que la variation totale présente un point anguleux. Loin de $u=1$, elles pénalisent les écarts de manière très différente : la KL inverse explose lorsque $u \to 0$, la KL directe et le $\chi^2$ croissent de façon surlinéaire, et la variation totale croît linéairement.](../img/mdl-it-f-div-generators.svg)

<!--en:46af4513-->
La **KL inverse** utilise $f(u) = -\log u$, puisque $\mathbb{E}_Q[-\log(p/q)] = \mathbb{E}_Q[\log(q/p)] = D_{\textrm{KL}}(Q\|P)$. Échanger les deux arguments de la divergence KL revient donc simplement à changer de fonction $f$, ce qui permet de faire figurer les deux orientations côte à côte dans le même tableau. L'exercice :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`a donne la recette générale permettant d'échanger les arguments de n'importe quelle f-divergence.

<!--en:9dedb414-->
La **variation totale** utilise $f(u) = \tfrac{1}{2}|u - 1|$, ce qui se simplifie en $\sum_x q(x)\, \tfrac12 |p(x)/q(x) - 1| = \tfrac{1}{2}\sum_x |p(x) - q(x)|$. Nous la notons $\textrm{TV}(P, Q)$. Elle correspond à la moitié de la distance $\ell_1$ entre les vecteurs de probabilités ; sur notre couple fil conducteur, $\textrm{TV} = \tfrac12(0.4 + 0.2 + 0.2) = 0.4$. Nous verrons dans la :numref:`sec_mdl-tv-pinsker` ce que traduit concrètement cette valeur lorsqu'on cherche à distinguer $P$ de $Q$. Sur les masses ponctuelles, sa fonction de divergence donne $f(0) + f'(\infty) = \tfrac12 + \tfrac12 = 1$, expliquant la troisième ligne du :numref:`tab_mdl-point-mass-table`.

<!--en:223f7b9d-->
La **divergence du $\chi^2$ de Pearson** s'appuie sur la parabole $f(u) = (u - 1)^2$, donnant $\chi^2(P\|Q) = \sum_x q(x)\,\big(p(x)/q(x) - 1\big)^2
= \sum_x (p(x) - q(x))^2 / q(x)$. Sur notre couple fil conducteur, elle vaut $0.16/0.2 + 0.04/0.5 + 0.04/0.3 = 1.0133$. Remarquons avec quelle vigueur un écart est pénalisé là où $Q$ est petit : à elle seule, la première issue, où $q = 0.2$, apporte $0.8$ au total.

<!--en:1f5b448a-->
La **divergence de Jensen-Shannon** :cite:`Lin.1991` symétrise la divergence KL en comparant chacune des deux distributions à leur mélange équilibré $M = \tfrac{1}{2}(P + Q)$ (de fonction de masse $m$) :

<!--en:29f6f94c-->
Comme $M$ place de la masse partout où $P$ ou $Q$ en place, les rapports $p/m$ et $q/m$ ne peuvent jamais exploser : $p/m = 2p/(p + q) \leq 2$, de sorte que chaque terme de KL vaut au plus $\log 2$. La divergence JS est par conséquent symétrique et bornée, $0 \leq \textrm{JS}(P, Q) \leq \log 2$, et n'atteint son plafond $\log 2$ que lorsque $P$ et $Q$ ont des supports disjoints (auquel cas $p/m = 2$ partout où $p > 0$). Fait remarquable, sa racine carrée est une véritable distance :cite:`Endres.Schindelin.2003`. Exprimer l':eqref:`eq_mdl-js-def` en fonction du rapport $u$ fournit la fonction de divergence inscrite dans le tableau (exercice :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`c), qui vérifie $f(0) = f'(\infty) = \tfrac12 \log 2$. Leur somme vaut $\log 2$, soit la deuxième ligne du :numref:`tab_mdl-point-mass-table`. Notre unique identité $D_f(\delta_0\|\delta_d) = f(0) + f'(\infty)$ a désormais expliqué les trois lignes figées.

<!--en:c956e313-->
La **divergence de Hellinger au carré** s'écrit $d_{\mathrm{H}}^2(P, Q) = \sum_x \big(\sqrt{p(x)} - \sqrt{q(x)}\big)^2$. Sa racine carrée $d_{\mathrm{H}}$ n'est autre que la distance euclidienne entre les vecteurs $\sqrt{p}$ et $\sqrt{q}$, ce qui fait immédiatement de $d_{\mathrm{H}}$ une distance (exercice :exref:`ex_mdl-divergences-distances-prove-that-total-variation`b).

<!--en:b34e944d-->
La dernière ligne du tableau constitue une famille continue au sein même de la famille, celle des **$\alpha$-divergences** :cite:`Amari.2016`, engendrées par

<!--en:f2e99370-->
Pour tout $\alpha \neq 0, 1$, cette fonction est convexe, vérifie $f_\alpha(1) = 0$ et présente une courbure $f_\alpha''(1) = 1$. Lorsque $\alpha \to 1$, elle tend vers $u\log u - u + 1$, et lorsque $\alpha \to 0$, vers $-\log u + u - 1$. Comme l'ajout d'un multiple de $u - 1$ ne modifie aucune divergence, ces deux limites redonnent la KL directe et la KL inverse. À mi-chemin, en $\alpha = \tfrac12$, on obtient $2(\sqrt{u} - 1)^2$ (le double de la divergence de Hellinger au carré), tandis que $\alpha = 2$ donne la moitié du $\chi^2$. Un unique paramètre $\alpha$ interpole ainsi continûment de la KL inverse jusqu'au $\chi^2$ en passant par Hellinger et la KL directe (l'exercice :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`d relie cette famille à la divergence de Rényi).

<!--en:1a4a0959-->
Évaluons les six premières lignes sur notre couple fil conducteur dans les deux ordres d'arguments. La divergence KL doit afficher $0.396$ et $0.365$ nat, conformément à la :numref:`sec_mdl-information_theory`, tandis que TV et $\chi^2(P\|Q)$ doivent retrouver nos calculs à la main ci-dessus.

<!--en:c4634e5f-->
Comme prévu, la ligne KL est asymétrique, et la ligne de KL inverse n'est autre que la ligne KL dont on a échangé les colonnes. La ligne du $\chi^2$ est elle aussi asymétrique ($1.0133$ contre $0.8000$). À l'inverse, la divergence de Hellinger au carré ($0.1862$), la variation totale ($0.4$) et JS sont symétriques, JS s'établissant à $0.0911$ nat, bien en deçà de son plafond $\log 2 \approx 0.693$. Six divergences ont examiné le même couple de distributions et renvoyé des valeurs s'étalant sur un ordre de grandeur, de $0.09$ à $1.01$. Pourtant, si nous multiplions KL par $2$, Hellinger au carré par $4$ et JS par $8$, les trois valeurs remises à l'échelle deviennent $0.79$, $0.74$ et $0.73$. Pourquoi trois fonctions fort différentes du rapport de densités s'accorderaient-elles d'aussi près, et d'où viennent ces facteurs $2$, $4$ et $8$ ?

<!--en:148febe2-->
### L'approximation quadratique locale

<!--en:8e6b00c9-->
Les courbes de la :numref:`fig_mdl-f-div-generators` adoptent des comportements très contrastés loin de $u = 1$. Au voisinage de $u = 1$, en revanche, elles se confondent toutes en une même fonction à un facteur multiplicatif près, ce qui constitue sans doute la propriété la plus surprenante de toute la famille. Rien dans la suite de cette section ne dépend de cette sous-section, que vous pouvez donc sauter en première lecture.

<!--en:fe3da86a-->
Puisque l'ajout d'un terme linéaire $c\,(u - 1)$ laisse toute divergence inchangée, ni la valeur $f(1) = 0$ ni la pente $f'(1)$ n'influent sur $D_f$. La première caractéristique qui distingue deux fonctions de divergence lisses est leur courbure $f''(1)$. Près de $u = 1$, toute fonction lisse $f$ ressemble à la parabole $\tfrac12 f''(1)(u - 1)^2$, et l'espérance de $(u - 1)^2$ sous $Q$ n'est autre que la divergence du $\chi^2$, $\mathbb{E}_Q[(u - 1)^2] = \sum_x (p(x) - q(x))^2/q(x)$. Notons $r = \max_x |u(x) - 1|$ l'écart maximal du rapport de densités à $1$.

<!--en:ac01e00d-->
**Proposition (approximation quadratique locale).** *Soient $P \ll Q$, $0 < r < 1$, et $f$ trois fois dérivable sur $[1 - r, 1 + r]$ avec $|f'''| \leq B$ sur cet intervalle, et supposons $|u(x) - 1| \leq r$ pour tout $x$ tel que $q(x) > 0$. Alors*

<!--en:232b9793-->
**Démonstration.** Comme $f(1) = 0$, la formule de Taylor avec reste donne $f(u) = f'(1)(u - 1) + \tfrac12 f''(1)(u - 1)^2 + R(u)$ avec $|R(u)| \leq B |u - 1|^3 / 6$. Prenons l'espérance $\mathbb{E}_Q$ terme à terme. Le terme linéaire s'annule car $\mathbb{E}_Q[u - 1] = 0$, effaçant l'unique différence du premier ordre entre deux fonctions $f$. Le terme quadratique devient $\tfrac12 f''(1)\, \chi^2(P\|Q)$, et le reste vérifie $\mathbb{E}_Q|R| \leq \tfrac{B}{6}\,\mathbb{E}_Q|u - 1|^3 \leq \tfrac{B r}{6}\, \mathbb{E}_Q(u - 1)^2 = \tfrac{B r}{6}\,\chi^2$. $\blacksquare$

<!--en:a96be2ff-->
En bref, $D_f \approx \tfrac12 f''(1)\, \chi^2$ avec une erreur relative proportionnelle à $r$ : dès que $P$ est proche de $Q$, toutes les f-divergences lisses sont proportionnelles les unes aux autres. Les facteurs $2$, $4$ et $8$ par lesquels nous avions multiplié KL, Hellinger au carré et JS correspondent tout simplement à $2/f''(1)$, et la cible commune qu'approchent ces trois produits est $\chi^2(P\|Q) = 1.013$. Sur notre couple fil conducteur, ils restent encore inférieurs d'environ un quart à cette cible, ce qui n'a rien d'étonnant : le rapport le plus élevé vaut $3$, soit $r = 2$, hors de l'hypothèse $r < 1$ de la proposition. Pour observer le resserrement de l'approximation quadratique, faisons glisser $P$ vers $Q$ le long du segment $P_t = Q + t\,(P - Q)$. Chaque écart $u - 1$ est alors multiplié par $t$, donnant $r = 2t$. Pour quatre divergences lisses, affichons le rapport $D_f(P_t\|Q) / \big(\tfrac12 f''(1)\, \chi^2(P_t\|Q)\big)$, qui doit tendre vers $1$ à une vitesse proportionnelle à $t$.

<!--en:01412936-->
En $t = 0.5$, les quatre divergences se situent entre $75\%$ et $85\%$ environ de leur approximation quadratique ; en $t = 0.1$, elles dépassent $91\%$, et en $t = 0.01$, elles dépassent $99\%$. Entre ces deux dernières lignes, $t$ est divisé par dix et chaque écart résiduel est lui aussi divisé par près de dix, conformément au facteur linéaire $r$ de la proposition. La borne théorique elle-même est prudente : pour KL en $t = 0.1$, nous avons $r = 0.2$ et $|f'''(u)| = 1/u^2 \leq 1/0.8^2$, ce qui autorise une erreur relative d'environ $10\%$, alors que l'écart réel n'est que de $4\%$. L'enseignement pratique pour l'optimisation est clair : les f-divergences lisses ne diffèrent sensiblement que sur des distributions éloignées, c'est-à-dire en début d'entraînement lorsque le modèle est encore loin des données.

<!--en:76c088bc-->
Au sein d'une famille paramétrique, cette forme quadratique locale commune est gouvernée par la matrice d'information de Fisher $\mathbf{I}(\boldsymbol{\theta}) = \mathbb{E}\big[\nabla_{\boldsymbol{\theta}}
\log q_{\boldsymbol{\theta}}\, \nabla_{\boldsymbol{\theta}} \log
q_{\boldsymbol{\theta}}^\top\big]$ introduite dans la :numref:`sec_mdl-maximum_likelihood`. Pour un petit déplacement de paramètres $\mathbf{h}$, le rapport de densités de $q_{\boldsymbol{\theta} + \mathbf{h}}$ sur $q_{\boldsymbol{\theta}}$ se développe en $u \approx 1 + \mathbf{h}^\top \nabla_{\boldsymbol{\theta}} \log q_{\boldsymbol{\theta}}$. Par suite, $\chi^2(q_{\boldsymbol{\theta} + \mathbf{h}}\| q_{\boldsymbol{\theta}}) =
\mathbb{E}[(u - 1)^2] \approx \mathbf{h}^\top \mathbf{I}(\boldsymbol{\theta})\,
\mathbf{h}$, de sorte que toute divergence lisse $D_f$ admet pour hessienne $f''(1)\, \mathbf{I}(\boldsymbol{\theta})$ en $\mathbf{h} = \mathbf{0}$. Le gradient naturel de la :numref:`sec_mdl-adaptive-stochastic-methods`, bien qu'habituellement motivé à partir de la divergence KL, conduirait à la même mise à jour avec n'importe quelle f-divergence lisse. La variation totale fait figure d'unique exception dans notre tableau : sa fonction de divergence présente un point anguleux en $u = 1$ et n'y admet pas de dérivée seconde ; l'exercice :exref:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`b examine comment cette singularité modifie son comportement lorsque $P$ s'approche de $Q$.

<!--en:6e2603a2-->
## Divergence KL directe et inverse

<!--en:51e4536b-->
Le maximum de vraisemblance, critère d'entraînement sous-jacent à la plupart des modèles de cet ouvrage, minimise la divergence KL avec les données en premier argument. L'inférence variationnelle minimise la divergence KL avec le modèle en premier argument. Ces deux ordres figurent sur des lignes distinctes dans le :numref:`tab_mdl-f-div-generators` et, lorsque nous ajustons un modèle $Q_{\boldsymbol{\theta}}$ (de densité $q_{\boldsymbol{\theta}}$) à une cible $P$ située hors de la famille de modèles, ils poussent le modèle dans des directions opposées :

<!--en:08c69487-->
* **La divergence KL directe**, $D_{\textrm{KL}}(P \,\|\, Q_{\boldsymbol{\theta}}) = \mathbb{E}_P[\log(p/q_{\boldsymbol{\theta}})]$, prend son espérance sous la *vérité*. Dès que $q_{\boldsymbol{\theta}}(x) \to 0$ en un point où $p(x) > 0$, la divergence explose. La divergence KL directe tend donc à *éviter les zéros* (zero-avoiding), ou à *couvrir les modes* (mode-covering) : le modèle doit s'étirer pour couvrir chaque mode des données, c'est-à-dire chaque région où $p$ se concentre, quitte à répandre de la masse sur des régions vides que $P$ ne visite jamais.

<!--en:00b76e57-->
* **La divergence KL inverse**, $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \,\|\, P) = \mathbb{E}_{Q_{\boldsymbol{\theta}}}[\log(q_{\boldsymbol{\theta}}/p)]$, prend son espérance sous le *modèle*. Ici, le modèle est lourdement pénalisé s'il place de la masse là où la vérité n'en a aucune, tandis que tout mode ignoré par le modèle ne contribue en rien à l'objectif. La divergence KL inverse tend donc à *forcer les zéros* (zero-forcing), ou à *chercher un mode* (mode-seeking) : le modèle se verrouille sur la portion de la cible qu'il parvient à bien expliquer.

<!--en:32b740e5-->
En pratique, le choix du sens est souvent dicté par ce que nous savons effectivement calculer. La divergence KL directe requiert des échantillons issus de $P$ ainsi que la densité du modèle, et la minimiser revient simplement au maximum de vraisemblance : la :numref:`subsec_mdl-nll-crossentropy` montre que la log-vraisemblance négative moyenne est égale à l'entropie croisée de la loi empirique vers le modèle, qui ne diffère de la divergence KL directe que d'une constante indépendante de $\boldsymbol{\theta}$. La divergence KL inverse requiert des échantillons issus du modèle ainsi que la densité de la cible, et elle fonctionne même lorsque la densité cible n'est connue qu'à une constante de normalisation près. L'inférence variationnelle (:numref:`sec_mdl-latent-em-elbo`) relève de ce cadre : sa cible $P$ est une loi a posteriori dont la constante de normalisation est inextricable, de sorte qu'elle minimise $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}}\|P)$ sur des approximations calculables $Q_{\boldsymbol{\theta}}$.

<!--en:386d2ddd-->
En revanche, lorsque les échantillons et les densités sont disponibles des deux côtés, le sens devient un véritable choix de conception. Un réseau élève distillé à partir d'un réseau enseignant [(:numref:`sec_lm_distillation`)]{.content-visible when-profile="staging"} s'étale pour couvrir tout ce que l'enseignant pourrait prédire lorsque l'enseignant apparaît en premier, et se concentre sur les sorties les plus probables de l'enseignant lorsque l'élève apparaît en premier. De même, la pénalité KL dans la :numref:`sec_regularized` place la politique apprise en premier, la tenant à l'écart des actions que la politique de référence n'entreprend jamais.

<!--en:96ffbb83-->
Si la famille de modèles contient $P$, les deux sens retrouvent $P$. Ils divergent lorsque le modèle est *mal spécifié*, et l'illustration la plus parlante consiste à ajuster une unique gaussienne à un mélange bimodal. Pour la divergence KL directe, aucune optimisation n'est même nécessaire. Comme la divergence KL directe vaut une constante moins $\mathbb{E}_P[\log q(X)]$, son minimiseur est la gaussienne du maximum de vraisemblance où $P$ remplace la loi empirique ; or le maximum de vraisemblance dans une famille exponentielle égalise les statistiques exhaustives espérées (:numref:`subsec_mdl-moment-matching`) : $\mu^* = \mathbb{E}_P[X]$ et $(\sigma^*)^2 = \textrm{Var}_P(X)$, pourvu que la variance soit finie. La divergence KL inverse n'admet pas de telle solution analytique, et elle peut posséder un minimum local distinct au voisinage de chaque mode.

<!--en:1fdc9c50-->
Pour le mélange bimodal $P = 0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$, nous pouvons prédire l'ajustement direct à l'avance. Sa moyenne vaut $0.7(-2) + 0.3(2) = -0.8$. Sa variance est la somme de la variance intra-composante et de la variance inter-composantes, laquelle vaut $w_1 w_2 \Delta^2$ pour des poids $w_1$, $w_2$ et des moyennes espacées de $\Delta$, ce qui donne $0.36 + 0.7 \cdot 0.3 \cdot 4^2 = 3.72$. Pour l'ajustement inverse, nous exécutons un optimiseur sans dérivées sur $\boldsymbol{\theta} = (\mu, \log\sigma)$ depuis deux points de départ, l'un à l'origine et l'autre près du mode secondaire, en évaluant chaque divergence KL par quadrature numérique sur une grille. Pour chaque ajustement, la cellule suivante affiche la moyenne, l'écart-type et les deux divergences.

<!--en:29f0588e-->
L'ajustement direct correspond à notre calcul : $\mu = -0.800$ et $\sigma = 1.929 \approx \sqrt{3.72}$. C'est une large courbe en cloche drapée sur les deux modes, qui place une masse substantielle dans la vallée qui les sépare, là où $P$ n'en a presque aucune. Le premier ajustement inverse aboutit en $\mu = -1.998$, $\sigma = 0.603$ : il épouse la composante dominante et ne laisse pratiquement aucune masse sur la composante mineure. Sa divergence KL inverse, $0.356$ nat, est proche de $\log(1/0.7) \approx 0.357$, le coût qu'il y a à traiter la composante à $70\%$ comme s'il s'agissait de la distribution tout entière. Lancé près du mode mineur, l'optimiseur se stabilise au contraire en $\mu = +1.995$, avec une divergence KL inverse de $1.202$ nat, proche de $\log(1/0.3) \approx 1.204$. Le mode capturé par une approximation variationnelle dépend donc de son initialisation.

<!--en:25fee1af-->
Comme la divergence KL inverse prend sa moyenne sous le modèle, tout mode que le modèle ne visite pas n'est jamais inspecté. L'objectif remarque seulement que le mode retenu porte un poids de $0.7$ (ou de $0.3$) au lieu de $1$. C'est pourquoi les lois a posteriori variationnelles sont connues pour sous-estimer l'incertitude : ici, l'ajustement inverse a un écart-type de $0.60$, alors que celui de la cible vaut $1.93$.

<!--en:9a119b4c-->
Les deux dernières colonnes soulignent à quel point les deux critères s'opposent sur un même modèle. La divergence KL directe, critère du maximum de vraisemblance, pénalise l'ajustement sur le mode dominant à hauteur de $5.98$ nats (plus de dix fois les $0.558$ nat de l'ajustement large) et celui sur le mode mineur à $14.5$ nats. Dans les deux cas, le mode omis se trouve à plus de six écarts-types du modèle de sa moyenne, là où $\log q$ est profondément négatif (exercice :exref:`ex_mdl-divergences-distances-mode-dropping`c). La divergence KL inverse classe les deux premiers ajustements dans l'ordre inverse, $0.356$ nat contre $1.27$ : ce qu'elle ne pardonne pas, c'est la masse que l'ajustement large dépose dans la vallée vide entre les modes.

<!--en:c75a036a-->
Nos conventions aux bords pour les densités qui s'annulent traduisent ce contraste à la limite. Pour la divergence KL directe, $f(u) = u \log u$ vérifie $f'(\infty) = \infty$, de sorte qu'attribuer une masse nulle au modèle là où $P$ possède une masse strictement positive coûte l'infini, tandis que $f(0) = 0$ signifie qu'attribuer de la masse au modèle là où $P$ n'en a aucune n'ajoute aucun terme de bord. Pour la divergence KL inverse, $f(u) = -\log u$, ces deux valeurs échangent leurs rôles.

<!--en:e09bb560-->
## Variation totale, inégalité de Pinsker et traitement des données

<!--en:0dfac395-->
Savoir qu'une divergence vaut $0.4$ ne nous dit pas grand-chose en soi tant que nous ignorons ce que ce nombre garantit concrètement. Pour la variation totale, le sens opérationnel est parfaitement transparent, et l'inégalité de Pinsker transmet une grande partie de cette interprétation à la divergence KL.

<!--en:30ace03e-->
### Variation totale

<!--en:5a0b84ce-->
La fonction de divergence $\tfrac12|u - 1|$ est l'entrée la plus simple du :numref:`tab_mdl-f-div-generators` : elle ne pénalise que l'écart absolu du rapport à $1$. Sa divergence, égale à la moitié de la distance $\ell_1$ entre $p$ et $q$, admet une seconde écriture équivalente qui rend ce nombre immédiatement interprétable. La variation totale est le plus grand écart entre les probabilités que $P$ et $Q$ attribuent à un événement quelconque $A$ :

<!--en:b10f82d3-->
Si $\textrm{TV}(P, Q) = 0.03$, aucun événement, quel qu'il soit, ne peut séparer les deux lois de plus de trois points de pourcentage. Le supremum est atteint par l'événement $A^\star = \{x : p(x) > q(x)\}$ formé des issues que $P$ favorise par rapport à $Q$. Pour le vérifier, choisissons un événement quelconque $A$. Alors $P(A) - Q(A) = \sum_{x \in A} (p(x) - q(x)) \leq \sum_{x \in A^\star} (p(x) - q(x))$, car passer de $A$ à $A^\star$ ne fait qu'ajouter des termes positifs et retirer des termes négatifs. Comme $\sum_x (p(x) - q(x)) = 0$, les parties positive et négative de $p - q$ ont même masse totale en valeur absolue, de sorte que le membre de droite vaut $\tfrac12 \sum_x |p(x) - q(x)|$ ; la même borne s'applique à $Q(A) - P(A)$.

<!--en:acf01501-->
Sur notre couple fil conducteur, $A^\star$ se réduit à la seule première issue, ce qui donne $\textrm{TV} = 0.6 - 0.2 = 0.4$, comme nous l'avions trouvé plus haut. La :numref:`fig_mdl-tv-area` illustre la même géométrie pour deux densités continues. La variation totale est en outre une véritable distance : ses deux expressions sont manifestement symétriques, et l'inégalité triangulaire découle directement de la formule $\ell_1$ (exercice :exref:`ex_mdl-divergences-distances-prove-that-total-variation`a).

<!--en:69f00d14-->
![Deux densités de même variance et les régions où elles diffèrent. Le lobe où $p > q$ et le lobe où $q > p$ ont la même aire, et cette aire commune est la distance en variation totale. L'événement atteignant le supremum est $A^\star = \{p > q\}$, ici la demi-droite située à gauche de l'intersection : prédire $P$ sur cette région et $Q$ ailleurs constitue le test optimal à un seul échantillon.](../img/mdl-it-tv-area.svg)

<!--en:1bf64935-->
La formulation sous forme de supremum confère à la variation totale un sens statistique concret. Imaginons que l'on remette à un testeur un unique échantillon, tiré avec équiprobabilité $\tfrac12$ selon $P$ ou selon $Q$, et qu'on lui demande laquelle des deux lois l'a engendré. Tout test déterministe répond « $P$ » lorsque l'échantillon tombe dans une certaine région $A$, et « $Q$ » sinon, réussissant avec probabilité

<!--en:64ad1ff1-->
avec égalité en $A = A^\star$. Tout test revêt cette forme pour un certain $A$ (un test aléatoire ne fait que moyenner des tests déterministes et ne peut faire mieux), si bien que même le testeur optimal ne surpasse un tirage à pile ou face équilibré que d'au plus $\textrm{TV}/2$. Sur notre couple fil conducteur, le test optimal répond « $P$ » sur la première issue et voit juste $70\%$ du temps. Aussi bien le discriminateur d'un GAN (qui cherche à distinguer les données réelles des échantillons générés) qu'un détecteur de texte généré par machine sont des testeurs de ce type, et la variation totale fixe un plafond strict à l'exactitude que l'un ou l'autre peut atteindre à partir d'un seul échantillon.

<!--en:59b67f66-->
### Inégalité de Pinsker

<!--en:ea79c1e6-->
La variation totale borne tout test statistique, tandis que la divergence KL est ce que nous savons généralement calculer ou contrôler en pratique, les fonctions de perte des réseaux de neurones étant construites à partir de log-probabilités. L'inégalité de Pinsker jette un pont entre les deux : une faible divergence KL certifie qu'aucun test ne peut distinguer de manière fiable $P$ de $Q$. Les régions de confiance des politiques dans la :numref:`sec_ppo` en offrent un exemple classique : la garantie d'amélioration monotone se démontre en termes de variation totale, mais s'impose au moyen d'une borne sur la divergence KL.

<!--en:dd4919eb-->
**Proposition (inégalité de Pinsker).** :cite:`Pinsker.1964,Csiszar.1967` *Pour toutes lois $P$ et $Q$ sur un ensemble fini ou dénombrable,*

<!--en:660dbf0f-->
**Démonstration.** *Étape 1 : deux issues.* Notons $\textrm{Ber}(a)$ une pièce donnant pile avec probabilité $a$. Pour $a \in [0, 1]$ et $b \in (0, 1)$, nous avons $D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) = a \log\frac{a}{b} + (1-a) \log\frac{1-a}{1-b}$ et $\textrm{TV}(\textrm{Ber}(a), \textrm{Ber}(b)) = |a - b|$. Il nous faut donc montrer que $\rho(a) = D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) - 2(a - b)^2$ est positif. Fixons $b$. On a clairement $\rho(b) = 0$, la dérivée première $\rho'(a) = \log\frac{a}{b} - \log\frac{1-a}{1-b} - 4(a - b)$ s'annule également en $a = b$, et pour $0 < a < 1$ la dérivée seconde vaut

<!--en:b1a61d77-->
car $a(1-a) \leq \tfrac{1}{4}$. Une fonction convexe dont la valeur et la pente sont toutes deux nulles en $a = b$ est positive partout sur $(0, 1)$, et par continuité (avec $0 \log 0 = 0$) aux extrémités $a = 0$ et $a = 1$ également. Si $b$ vaut $0$ ou $1$, la divergence KL est infinie sauf si $a = b$, de sorte que l'inégalité est trivialement vérifiée.

<!--en:c929925d-->
*Étape 2 : réduction à deux issues.* Posons $A^\star = \{p > q\}$, ainsi que $a = P(A^\star)$ et $b = Q(A^\star)$, de sorte que $\textrm{TV}(P, Q) = a - b$. Rendre l'espace plus grossier en fusionnant toutes les issues de $A^\star$ en une seule classe et toutes celles hors de $A^\star$ en une autre ne peut que *diminuer* la divergence KL. Cela découle de l'inégalité log-somme : pour des nombres positifs $v_i$ et $w_i$,

<!--en:08b6b7ed-->
qui résulte elle-même d'une application de l'inégalité de Jensen à $t \mapsto t\log t$. En l'appliquant séparément à $A^\star$ et à son complémentaire, nous obtenons

<!--en:a186e1e1-->
ce qui se réarrange pour donner l':eqref:`eq_mdl-pinsker`. $\blacksquare$

<!--en:2e33030b-->
Sur notre couple fil conducteur, l'inégalité de Pinsker s'écrit $0.4 \leq \sqrt{0.396/2} = 0.445$, et nous pouvons suivre l'étape 2 à la main. La fusion des deuxième et troisième issues ramène le couple à deux pièces, $(0.6, 0.4)$ et $(0.2, 0.8)$. Leur distance en variation totale reste égale à $0.4$, leur divergence KL descend de $0.396$ à $0.6 \log 3 + 0.4 \log \tfrac12 = 0.382$ nat, et l'étape 1 minore cette valeur par $2\,(0.4)^2 = 0.32$.

<!--en:9306d0fc-->
Pour une pièce de biais $0.6$ comparée à une pièce équilibrée, la divergence KL vaut $0.6 \log 1.2 + 0.4 \log 0.8 = 0.0201$ nat, tandis que $2\,(0.1)^2 = 0.02$ : pour des pièces presque identiques, l'inégalité de Pinsker est presque optimale. Point crucial toutefois, il n'existe aucune réciproque utile. Un modèle qui place $q = 0$ sur une unique issue rare a une divergence KL infinie même lorsque sa distance en variation totale est infime. La borne devient également triviale pour des distributions bien séparées, puisque la variation totale ne dépasse jamais $1$ : deux gaussiennes de variance unité séparées de $50$ vérifient $\textrm{TV} \approx 1$, tandis que l':eqref:`eq_mdl-dd-gaussian-kl` donne une divergence KL $= 50^2/2 = 1250$ nats.

<!--en:01d859ab-->
À quel point la borne de Pinsker est-elle serrée sur des distributions typiques, et la constante $\tfrac12$ peut-elle être améliorée ? Pour répondre à la première question, nous tirons uniformément sur le simplexe $10{,}000$ couples aléatoires de lois à cinq issues. Pour répondre à la seconde, nous faisons tendre deux pièces l'une vers l'autre en $a = b = \tfrac12$ : l'étape 1 n'y perdait rien au second ordre, de sorte que le rapport $\textrm{TV}/\sqrt{\textrm{KL}/2}$ doit grimper jusqu'à $1$.

<!--en:22062bea-->
Chaque point du nuage se situe sous la courbe $\sqrt{\textrm{KL}/2}$. Le couple médian se place vers $0.8$ fois la borne, et le plus serré des $10{,}000$ couples aléatoires s'approche à quelques centièmes de $1$. Dès que $\textrm{KL} > 2$, la courbe dépasse $1$ et la borne devient triviale. Pour des pièces presque équilibrées, le rapport passe successivement par $0.9899$, $0.9999$ et $0.999999$, confirmant que la constante $\tfrac{1}{2}$ ne peut être améliorée davantage (exercice :exref:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`c). La démonstration originale de Pinsker comportait une constante plus faible ; le facteur optimal $\tfrac{1}{2}$ est dû à :citet:`Csiszar.1967` et, indépendamment, à Kullback et Kemperman.

<!--en:092dab87-->
### Traitement des données

<!--en:b40cdb54-->
Un extracteur de caractéristiques, un quantificateur ou toute autre étape de post-traitement peuvent-ils rendre deux distributions plus faciles à distinguer ? Dans la démonstration de Pinsker, fusionner des issues ne pouvait que diminuer la divergence KL, et la règle de chaînage de la :numref:`subsec_mdl-kl-chain-rule` établissait le même résultat lorsqu'on écarte l'une des variables d'un couple. Le même principe vaut pour toute f-divergence et toute forme de traitement. Un *canal* $\kappa(y \mid x)$ est toute règle, déterministe ou aléatoire, qui transforme une entrée $x$ en une sortie $y$. Faire passer $P$ à travers le canal produit la loi de sortie $(P\kappa)(y) = \sum_x \kappa(y \mid x)\, p(x)$, et y faire passer $Q$ produit $Q\kappa$ de manière analogue.

<!--en:34c174eb-->
**Proposition (traitement des données pour les f-divergences).** *Pour tout canal $\kappa$, toute fonction convexe $f$ vérifiant $f(1) = 0$, et tous $P \ll Q$ sur un ensemble fini ou dénombrable,*

<!--en:d748665a-->
**Démonstration.** Comme $\sum_y \kappa(y \mid x) = 1$, nous pouvons développer $D_f(P\|Q) = \sum_y \sum_x \kappa(y \mid x)\, q(x)\, f\big(p(x)/q(x)\big)$. Fixons une sortie $y$ telle que $(Q\kappa)(y) > 0$. Les poids normalisés $\kappa(y \mid x)\, q(x) / (Q\kappa)(y)$ sont de somme unité sur $x$, et la moyenne des rapports de densités $p(x)/q(x)$ sous ces poids vaut $(P\kappa)(y)/(Q\kappa)(y)$. Appliquer l'inégalité de Jensen à la somme intérieure permet donc de la minorer par $(Q\kappa)(y)\, f\big((P\kappa)(y)/(Q\kappa)(y)\big)$, qui est le terme d'indice $y$ de $D_f(P\kappa\|Q\kappa)$. Toute sortie $y$ telle que $(Q\kappa)(y) = 0$ vérifie nécessairement $\kappa(y \mid x) = 0$ partout où $q(x) > 0$, et donc $(P\kappa)(y) = 0$ également, ce qui n'apporte aucune contribution ni d'un côté ni de l'autre. Sommer sur $y$ achève la démonstration. $\blacksquare$

<!--en:05a11642-->
Quelle que soit la fonction de divergence choisie, traiter les données ne peut jamais rendre deux distributions plus faciles à distinguer. En apprentissage profond, cette inégalité se lit souvent à rebours : une divergence mesurée sur des caractéristiques apprises, des sorties quantifiées ou tout autre résumé des données est toujours un minorant de la divergence entre les entrées brutes. La fusion des issues dans la démonstration de Pinsker n'est autre que le canal déterministe $x \mapsto \mathbf{1}(x \in A^\star)$. Sur notre couple fil conducteur, elle a abaissé la divergence KL de $0.396$ à $0.382$, et elle abaisse la divergence du $\chi^2$ de $1.013$ à $0.16/0.2 + 0.16/0.8 = 1$. Le cas particulier de la divergence KL est également le moteur de l'inégalité de traitement des données pour l'information mutuelle dans la :numref:`subsec_mdl-dpi`.

<!--en:32d6d2da-->
Une transformation inversible agit comme un canal dans les deux sens, imposant l'égalité dans l':eqref:`eq_mdl-f-div-dpi` : toute f-divergence est invariante par réétiquetage des issues ou par changement d'échelle des axes. En revanche, les deux dernières lignes du :numref:`tab_mdl-point-mass-table` changent bel et bien lorsque vous redimensionnez l'axe. Ce que ces distances gagnent en sensibilité géométrique à $d$, elles le cèdent en invariance d'échelle.

<!--en:a8ffb947-->
## La conjuguée de Fenchel et la borne par critique

<!--en:5fc56f42-->
Supposons que nous disposions d'un réseau génératif produisant des échantillons issus d'une loi $Q$, ainsi que d'un jeu de données d'échantillons issus de la vraie loi $P$. Aucune de ces deux collections d'échantillons ne nous donne accès au rapport de densités $p(x)/q(x)$ requis par l':eqref:`eq_mdl-f-div-def`. Pouvons-nous tout de même estimer $D_f$ à partir des seuls échantillons ? Il s'avère que nous pouvons minorer toute f-divergence à l'aide des seules espérances sous $P$ et sous $Q$, et ce minorant transforme n'importe quelle divergence en objectif d'entraînement antagoniste.

<!--en:2be8bfb9-->
### Établissement de la borne

<!--en:a3980efa-->
L'outil clé est la conjuguée convexe introduite à la :numref:`subsec_mdl-convex-conjugate`. Pour une fonction convexe $f$, sa conjuguée est définie par

<!--en:fbcd0ec7-->
de sorte que $-f^*(t)$ est l'ordonnée à l'origine de la tangente à $f$ de pente $t$ (:numref:`fig_mdl-f-gan-tangent-bound`). Pour $f(u) = u \log u$, le supremum est atteint lorsque $\log u + 1 = t$, ce qui donne $f^*(t) = e^{t-1}$. Comme une fonction convexe se situe toujours au-dessus de chacune de ses tangentes, nous obtenons l'inégalité de Fenchel-Young :

<!--en:feb71d18-->
avec égalité dès que $t$ coïncide avec la pente de $f$ en $u$, à savoir $t = f'(u)$.

<!--en:44641f2d-->
![Une fonction de divergence convexe, ici $f(u)=u\log u$, est l'enveloppe supérieure de ses tangentes. La tangente de pente $t$ a pour ordonnée à l'origine $-f^*(t)$, ici $-e^{t-1}$. Conserver une seule tangente fournit le minorant de Fenchel-Young, et prendre le supremum sur les pentes restitue $f(u)$. Appliquer cette inégalité point par point au rapport de densités conduit à la borne par critique.](../img/mdl-it-f-gan-tangent-bound.svg)

<!--en:12dea593-->
Appliquons maintenant l':eqref:`eq_mdl-fenchel-young` *point par point à l'intérieur de la divergence*, en laissant varier la pente avec $x$. Plus précisément, choisissons une fonction quelconque $T(x)$, appelée le **critique**, et substituons $u = p(x)/q(x)$ et $t = T(x)$.

<!--en:432775c7-->
**Proposition (borne par critique).** *Soit $f$ une fonction convexe et dérivable vérifiant $f(1) = 0$, soient $P \ll Q$, et soit $T$ un critique quelconque tel que $\mathbb{E}_P|T| < \infty$ et $\mathbb{E}_Q|f^*(T)| < \infty$. Alors*

<!--en:f2057d1b-->
*De plus, le supremum du membre de droite sur l'ensemble des critiques est égal à $D_f(P\|Q)$, et il est atteint par $T^\star(x) = f'\big(p(x)/q(x)\big)$ partout où $T^\star$ est fini* :cite:`Nguyen.Wainwright.Jordan.2010,Nowozin.Cseke.Tomioka.2016`.

<!--en:95e83cc5-->
**Démonstration.** Multiplions l':eqref:`eq_mdl-fenchel-young` évaluée en $u = p(x)/q(x)$ et $t = T(x)$ par $q(x) \geq 0$ :

<!--en:275c6a9f-->
En sommant (ou en intégrant) sur $x$, nous obtenons l':eqref:`eq_mdl-f-gan-bound`. Comme l'inégalité de Fenchel-Young est une égalité en $t = f'(u)$, le choix $T^\star(x) = f'(p(x)/q(x))$ transforme l'inégalité en égalité en tout point $x$, et par conséquent en espérance également. $\blacksquare$

<!--en:7684a090-->
Les deux termes du membre de droite de l':eqref:`eq_mdl-f-gan-bound` sont de simples espérances, celle de $T$ sur les données réelles et celle de $f^*(T)$ sur les échantillons générés, qui ne requièrent aucune densité explicite. Nous pouvons donc paramétrer $T$ par un réseau de neurones et l'entraîner sur des mini-lots afin de maximiser la borne. Pour la divergence KL, la borne s'écrit $D_{\textrm{KL}}(P\|Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[e^{T - 1}]$ pour tout critique $T$. Le **f-GAN** proposé par :citet:`Nowozin.Cseke.Tomioka.2016` (d'après lequel l':eqref:`eq_mdl-f-gan-bound` est aussi appelée borne f-GAN) transforme cette écriture variationnelle en un jeu à deux joueurs : le critique maximise la borne afin qu'elle suive la divergence, tandis que le générateur produisant $Q$ la minimise. La :numref:`sec_gan_objectives` implémente et entraîne de telles paires.

<!--en:0bcb2e8f-->
### Le GAN original

<!--en:b0362136-->
Le GAN original introduit par :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` découle directement de ce cadre lorsque nous choisissons $f(u) = u\log u - (u+1)\log(u+1)$. Sa conjuguée convexe est $f^*(t) = -\log(1 - e^t)$ pour $t < 0$. Si nous écrivons le critique comme le logarithme d'un discriminateur $D(x) \in (0, 1)$, en posant $T = \log D$, la borne par critique devient le jeu familier à entropie croisée binaire :

<!--en:1812c35f-->
Le critique optimal $T^\star = f'(p/q) = \log\big(p/(p+q)\big)$ correspond au discriminateur optimal de Bayes $D^\star = p/(p + q)$. En comparant avec la fonction de divergence de Jensen-Shannon $f_{\textrm{JS}}$ du :numref:`tab_mdl-f-div-generators`, nous constatons que $f(u) = 2 f_{\textrm{JS}}(u) - (u - 1)\log 2 - \log 4$ : deux fois la fonction de Jensen-Shannon, plus un terme linéaire en $u - 1$ (qui ne modifie aucune divergence) et la constante $f(1) = -\log 4$ (qui ne fait que décaler la valeur). En $D^\star$, le jeu minimax atteint donc $2\,\textrm{JS}(P, Q) - \log 4$, ce qui sur notre couple fil conducteur vaut $2(0.0911) - 1.386 = -1.204$.

<!--en:a7be20cc-->
### Limites de la borne

<!--en:70bec6aa-->
En pratique, la borne par critique se heurte à deux limitations, et nous pouvons mesurer la première directement. Comme la borne n'est exacte qu'en $T^\star$, un critique sous-entraîné renvoie une valeur inférieure à la vraie divergence. Observons comment un critique comble cet écart au fil de son entraînement.

<!--en:5211c233-->
Sur notre couple discret fil conducteur, les espérances sont de simples sommes et un critique n'est qu'un vecteur de trois nombres, un par issue. Prenons la divergence du $\chi^2$, avec $f(u) = (u-1)^2$, de conjuguée $f^*(t) = t + t^2/4$ et de critique optimal $T^\star = 2(p/q - 1)$. (Ici, la conjuguée prend le supremum sur tous les réels $u$ ; l'exercice :exref:`ex_mdl-divergences-distances-derive-convex-conjugate`a l'établit et vérifie que cela ne fait rien perdre en $T^\star$.) En partant de $T = 0$, où la borne vaut $0$, nous exécutons une montée de gradient de pas $1$ sur la borne, dont la dérivée par rapport à $T(x)$ vaut $p(x) - q(x)\,\big(1 + T(x)/2\big)$. D'après la proposition, la montée doit progresser par valeurs inférieures vers $\chi^2(P\|Q) = 1.0133$. À titre de vérification, la dernière ligne évalue également un critique trop confiant $2T^\star$, qui pointe dans la bonne direction mais dépasse la cible d'un facteur deux.

<!--en:c1300424-->
Après cinq pas, le critique certifie $0.70$ sur $1.01$ (environ $70\%$ de la vraie divergence) ; après dix pas, il atteint $90\%$, et après vingt pas, $99\%$. À aucun moment la borne ne dépasse la vraie valeur. Même le critique trop confiant $2T^\star$ renvoie zéro, pas mieux qu'un critique non entraîné. Avec des espérances exactes, toute estimation antagoniste d'une divergence est une sous-estimation, et la valeur obtenue ne révèle jamais l'ampleur de ce qui manque. Lorsque les espérances sont remplacées par des moyennes sur échantillon fini, l'estimateur ne demeure un minorant valide (en espérance) que sur de nouveaux échantillons n'ayant pas servi à entraîner le critique.

<!--en:1edf7ce9-->
La mise à jour par gradient révèle également où se cache la part manquante de la divergence. Comme $T(x)$ évolue à une vitesse proportionnelle à $q(x)$, le critique apprend le plus lentement là où les échantillons du modèle sont les plus rares. Sur notre couple fil conducteur, il s'agit de la première issue, là où le rapport de densités est le plus grand et où se concentre l'essentiel de la divergence (exercice :exref:`ex_mdl-divergences-distances-derive-convex-conjugate`b).

<!--en:bf99148e-->
La seconde limitation nous ramène aux supports disjoints, vus cette fois du point de vue du critique. Si nous prolongeons formellement $T^\star = f'(p/q)$ au-delà de l'hypothèse $P \ll Q$, le rapport vaut $\infty$ sur le support des données et $0$ sur celui du modèle, de sorte que $T^\star$ prend la valeur constante $f'(\infty)$ sur l'un et $f'(0)$ sur l'autre. Comme le générateur met à jour ses paramètres à l'aide du gradient du critique évalué sur ses propres échantillons, un critique localement constant en ces points fournit un gradient nul. Le générateur ne reçoit alors aucun signal lui indiquant dans quelle direction se déplacer.

<!--en:9880b201-->
Ces deux limitations proviennent de la même racine : le rapport de densités $p/q$. Des échantillons finis ne nous livrent jamais $p/q$ directement et, dès que les supports se séparent, le rapport s'effondre en $0$ ou en $\infty$ et efface toute trace de la distance qui sépare les distributions. Dans la :numref:`sec_mdl-test-functions-transport`, nous nous tournons vers des comparaisons qui ne reposent aucunement sur des rapports de densités.

<!--en:30ac03ff-->
## Résumé

<!--en:84115fb8-->
La divergence KL est un membre d'une vaste famille : une f-divergence calcule la moyenne sous $Q$ d'une fonction convexe du rapport de densités $p/q$. L'inégalité de Jensen garantit la positivité de chaque membre, tous les membres réguliers coïncident à leur courbure $f''(1)$ près lorsque $P$ et $Q$ sont proches, et aucun post-traitement des données ne peut accroître une f-divergence. Choisir le sens de la divergence KL est une décision de modélisation : la divergence KL directe (maximum de vraisemblance) s'étire pour couvrir chaque mode, tandis que la divergence KL inverse (inférence variationnelle) peut se verrouiller sur un seul mode. D'un point de vue opérationnel, le meilleur test à un seul échantillon distinguant $P$ de $Q$ réussit avec probabilité $\tfrac12(1 + \textrm{TV})$, et l'inégalité de Pinsker majore la variation totale par $\sqrt{D_{\textrm{KL}}/2}$. Grâce à la conjuguée convexe, n'importe quel critique minore $D_f$ à l'aide des seules espérances sous $P$ et sous $Q$, ce qui permet à l'entraînement antagoniste d'estimer des divergences à partir d'échantillons. Pourtant, tous les membres de la famille partagent le même angle mort lié au rapport de densités : sur des supports disjoints, $D_f$ se fige à la valeur constante $f(0) + f'(\infty)$, que les supports soient très proches ou très éloignés.

<!--en:2294243a-->
## Exercices

<!--en:27ef4aef-->
1. **Fonctions de divergence et ordre des arguments.** Chaque ligne du :numref:`tab_mdl-f-div-generators` correspond à un choix de $f$ dans le schéma de l':eqref:`eq_mdl-f-div-def`.
    1. Pour une fonction de divergence $f$, définissez $f^\diamond(u) = u\, f(1/u)$. Montrez que $f^\diamond$ est convexe avec $f^\diamond(1) = 0$ et que $D_f(Q\|P) = D_{f^\diamond}(P\|Q)$. Calculez $f^\diamond$ pour la fonction KL $u \log u$ et pour la fonction du $\chi^2$ $(u - 1)^2$, puis écrivez la divergence définie par cette seconde fonction sous la forme d'une somme sur $x$.
    1. Ajouter $c\,(u - 1)$ à $f$ ne modifie pas la divergence. Montrez que $D_f$ est symétrique dès que $f^\diamond(u) = f(u) + c\,(u - 1)$ pour une certaine constante $c$. Vérifiez cette condition pour les lignes du :numref:`tab_mdl-f-div-generators` indiquées comme symétriques, et montrez que $D_{f_\alpha}(Q\|P) = D_{f_{1-\alpha}}(P\|Q)$ pour la fonction de l':eqref:`eq_mdl-alpha-generator`. Utilisez cette identité pour confirmer l'entrée de la ligne de la divergence en $\alpha$ dans la colonne « Symétrique ? ».
    1. Développez l':eqref:`eq_mdl-js-def` en fonction du rapport $u = p/q$ et retrouvez la fonction de Jensen-Shannon du :numref:`tab_mdl-f-div-generators`.
    1. *Divergence de Rényi.* Pour $\alpha > 0$, $\alpha \neq 1$, définissez $D_\alpha(P\|Q) = \frac{1}{\alpha - 1} \log \sum_x p(x)^\alpha\,
       q(x)^{1-\alpha}$ :cite:`Renyi.1961`. Montrez que $\sum_x p^\alpha q^{1-\alpha} = 1 + \alpha(\alpha - 1)\,
       D_{f_\alpha}(P\|Q)$ et que $D_\alpha$ est une fonction strictement croissante de $D_{f_\alpha}$. Déduisez-en que $D_\alpha \geq 0$ et que $D_\alpha$ vérifie l'inégalité de traitement des données de l':eqref:`eq_mdl-f-div-dpi`. Déterminez $\lim_{\alpha \to 0} D_\alpha(P\|Q)$, et expliquez pourquoi cette limite vaut $0$ dès que $p$ et $q$ sont strictement positives sur les mêmes issues. Pourquoi la famille de Rényi n'atteint-elle donc *pas* la divergence KL inverse lorsque $\alpha \to 0$, alors que $D_{f_\alpha}$ l'atteint ?
   :exlabel:`ex_mdl-divergences-distances-recover-kl-reverse-kl`

<!--en:92bd821f-->
1. **Les distances parmi les divergences.** La dernière colonne du :numref:`tab_mdl-f-div-generators` indique quelles divergences sont des distances.
    1. Démontrez l'inégalité triangulaire pour la variation totale à partir de son écriture comme demi-norme $\ell_1$.
    1. Montrez que la distance de Hellinger $d_{\mathrm{H}} = \sqrt{d_{\mathrm{H}}^2}$ est la distance euclidienne entre les vecteurs $\big(\sqrt{p(x)}\big)_x$ et $\big(\sqrt{q(x)}\big)_x$, de sorte que $d_{\mathrm{H}}$ est une distance. Trouvez trois distributions sur deux issues pour lesquelles $d_{\mathrm{H}}^2$ et JS violent toutes deux l'inégalité triangulaire.
   :exlabel:`ex_mdl-divergences-distances-prove-that-total-variation`

<!--en:495d33d7-->
1. **Coût de l'omission d'un mode.** Un modèle $Q$ manque une partie d'une distribution de données $P$.
    1. Soit $P = (1 - w)\, Q + w R$ avec $0 < w < 1$, où $R$ est une loi portée par un ensemble auquel $Q$ attribue une probabilité nulle. Calculez $D_{\textrm{KL}}(P\|Q)$, $D_{\textrm{KL}}(Q\|P)$, $\textrm{TV}(P, Q)$ et $d_{\mathrm{H}}^2(P, Q)$ en fonction de $w$. Quel sens de la divergence KL pénalise la masse manquante ? Comment se comportent les divergences finies lorsque $w \to 0$ ?
    1. Soit maintenant $P = w_1 \mathcal{N}(m_1, s^2) + w_2 \mathcal{N}(m_2, s^2)$ avec un écartement $\Delta = |m_2 - m_1|$, et soit le modèle $Q = \mathcal{N}(m_1, s^2)$ ne conservant que la première composante. Montrez que $D_{\textrm{KL}}(Q\|P) \leq \log(1/w_1)$ pour tout $\Delta$, avec égalité à la limite $\Delta \to \infty$, et reliez cette limite à la question (a). Utilisez cette borne pour expliquer les deux valeurs de divergence KL inverse, $0.356$ et $1.202$ nat, affichées lors de l'ajustement d'une gaussienne au mélange.
    1. Supposons les composantes bien séparées, de sorte que presque tout $x$ n'a une densité non négligeable sous au plus l'une d'entre elles. Montrez que $D_{\textrm{KL}}(P\|Q) \approx w_2 \Delta^2 / (2 s^2)
       + w_1 \log w_1 + w_2 \log w_2$. Évaluez cette approximation pour le mélange de cette expérience, et vérifiez-la à l'aide de `kl(log_p(x), log_q(x, [-2.0, np.log(0.6)]), x)`. L'expérience affiche deux valeurs dans sa colonne de divergence KL directe à titre de comparaison : $5.981$ nats pour l'ajustement par divergence KL inverse, dont les paramètres $(-1.998, 0.603)$ diffèrent légèrement de $(-2, 0.6)$, et $0.558$ nat pour l'ajustement direct.
   :exlabel:`ex_mdl-divergences-distances-mode-dropping`

<!--en:32ff2231-->
1. **Régime quadratique local.** La proposition de l':eqref:`eq_mdl-f-div-local` borne l'écart entre $D_f$ et $\tfrac12 f''(1)\, \chi^2$.
    1. L'exercice :exref:`ex_mdl-information-theory-gaussian-kl`b de la :numref:`sec_mdl-information_theory` détermine l'ordre auquel les deux sens de la divergence KL gaussienne commencent à différer. Quelle propriété des fonctions de divergence KL directe et inverse explique cet ordre ? Poussez le développement de Taylor de la démonstration un terme plus loin, et montrez que le rapport affiché par l'expérience du régime quadratique local vaut $1 + c\, t\, f'''(1)/f''(1) + O(t^2)$ avec $c = \mathbb{E}_Q[(u - 1)^3] / \big(3 \chi^2(P\|Q)\big)$, soit environ $0.49$ pour le couple fil conducteur. Calculez $f'''(1)/f''(1)$ pour les quatre fonctions. Pourquoi le déficit de la divergence KL inverse en $t = 0.01$ est-il le double de celui de la divergence KL directe, et pourquoi le carré de la distance de Hellinger et la divergence JS affichent-ils la même valeur en ce point ?
    1. La fonction de variation totale $\tfrac{1}{2}|u - 1|$ n'admet pas de dérivée seconde en $1$. Soit $P_t = Q + t\,(P - Q)$ pour $t \in (0, 1]$. Comment $\textrm{TV}(P_t, Q)$ et $\chi^2(P_t\|Q)$ varient-ils en fonction de $t$ ? Expliquez à partir de là pourquoi l'inégalité de Pinsker de l':eqref:`eq_mdl-pinsker` majore la variation totale par la racine carrée de la divergence KL et non par un multiple de la divergence KL.
    1. Soient $P$ et $Q$ deux pièces donnant pile avec probabilités $b$ et $b + \delta$. Utilisez la proposition pour montrer que $D_{\textrm{KL}}(P\|Q) = \delta^2 / \big(2 b (1 - b)\big) + O(\delta^3)$. L'exercice :exref:`ex_mdl-information-theory-two-part-coin`a de la :numref:`sec_mdl-coding-compression` obtient le même développement directement à partir de la divergence KL de Bernoulli. Le facteur $1/\big(b(1-b)\big)$ est l'information de Fisher de la pièce (:numref:`sec_mdl-maximum_likelihood`). Déterminez la limite de $\textrm{TV}/\sqrt{D_{\textrm{KL}}/2}$ lorsque $\delta \to 0$, ainsi que les valeurs de $b$ pour lesquelles l'inégalité de Pinsker est optimale à cette limite. L'expérience sur les pièces qui suit l'inégalité de Pinsker prend $b = \tfrac{1}{2}$ et affiche un rapport de $0.999999$ en $\delta = 10^{-3}$. Pourquoi ce rapport tend-il vers $1$ à la vitesse $\delta^2$ et non $\delta$ ?
   :exlabel:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`

<!--en:16f7f244-->
1. **Bornes de Hellinger et tests statistiques.** ● L'inégalité de Pinsker devient triviale dès que $D_{\textrm{KL}} > 2$. Soit $\textrm{BC}(P, Q) = \sum_x \sqrt{p(x) q(x)} = 1 - \tfrac{1}{2} d_{\mathrm{H}}^2(P, Q)$ le coefficient de Bhattacharyya.
    1. Démontrez que $\tfrac{1}{2} d_{\mathrm{H}}^2(P, Q) \leq \textrm{TV}(P, Q)$, en utilisant l'identité $|p - q| = |\sqrt{p} - \sqrt{q}|\,(\sqrt{p} + \sqrt{q})$.
    1. Démontrez que $\textrm{TV}(P, Q) \leq d_{\mathrm{H}}(P, Q) \sqrt{1 - \tfrac{1}{4} d_{\mathrm{H}}^2(P, Q)}$ à l'aide de l'inégalité de Cauchy-Schwarz de la :numref:`sec_mdl-geometry-linear-algebraic-ops`, puis réécrivez cette borne sous la forme $\textrm{TV}^2 \leq 1 - \textrm{BC}^2$.
    1. Utilisez l'inégalité de Jensen pour montrer que $\textrm{BC}(P, Q) \geq e^{-D_{\textrm{KL}}(P\|Q)/2}$, et déduisez-en l'inégalité de Bretagnolle-Huber $\textrm{TV}(P, Q) \leq \sqrt{1 - e^{-D_{\textrm{KL}}(P\|Q)}}$ :cite:`Bretagnolle.Huber.1978,Canonne.2022`. Pour quelles valeurs de $D_{\textrm{KL}}$ est-elle plus fine que l':eqref:`eq_mdl-pinsker` ?
    1. Un test observe $n$ échantillons indépendants, tous issus de $P$ ou tous issus de $Q$, chaque cas ayant une probabilité $\tfrac{1}{2}$. Utilisez la question (c) et l'additivité de la divergence KL sur des échantillons indépendants établie à la :numref:`subsec_mdl-kl-chain-rule` pour montrer que tout test se trompe avec une probabilité d'au moins $\tfrac{1}{4} e^{-n D_{\textrm{KL}}(P\|Q)}$. Combien d'échantillons une probabilité d'erreur d'au plus $\eta$ exige-t-elle ? Pourquoi l'inégalité de Pinsker ne peut-elle pas fournir une borne de cette nature ?
   :exlabel:`ex_mdl-divergences-distances-hellinger-bretagnolle-huber`

<!--en:984b47c7-->
1. **Conjuguées et critiques.** La borne par critique de l':eqref:`eq_mdl-f-gan-bound` requiert la conjuguée $f^*$ de la fonction de divergence.
    1. Établissez la conjuguée $f^*(t) = t + t^2/4$ de la fonction du $\chi^2$, $f(u) = (u - 1)^2$, en prenant le supremum sur $u \in \mathbb{R}$, ainsi que son critique optimal $T^\star = 2(p/q - 1)$. Reprenez le calcul sur le domaine de définition $u \in (0, \infty)$ de la fonction, et montrez que le supremum vaut $t + t^2/4$ pour $t \geq -2$ et $-1$ pour $t \leq -2$.
    1. Utilisez la conjuguée sur $\mathbb{R}$. Montrez que, pour tout critique $T$, l'écart entre $\chi^2(P\|Q)$ et la borne est égal à $\tfrac{1}{4} \mathbb{E}_Q\big[(T - T^\star)^2\big]$. Déduisez-en qu'un critique rééchelonné $T = c\,T^\star$ certifie $\chi^2(P\|Q)\,(2c - c^2)$, ce qui explique la valeur affichée par l'expérience pour $2T^\star$. Montrez qu'un pas de montée de gradient de l'expérience multiplie $T(x) - T^\star(x)$ par $1 - q(x)/2$. Quelle issue du couple fil conducteur représente l'essentiel de l'écart après dix pas, et pourquoi ? Pour quels pas d'apprentissage la montée converge-t-elle ?
    1. Calculez la conjuguée de la fonction de variation totale $f(u) = \tfrac{1}{2}|u - 1|$ sur $u \in (0, \infty)$. Montrez que des critiques à valeurs dans $[-\tfrac{1}{2}, \tfrac{1}{2}]$ suffisent à maximiser la borne, et concluez que $\textrm{TV}(P, Q) = \sup_g \big(\mathbb{E}_P[g] - \mathbb{E}_Q[g]\big)$ sur l'ensemble des fonctions $g$ vérifiant $|g| \leq \tfrac{1}{2}$, un supremum du type étudié à la :numref:`sec_mdl-ipm-mmd`. Quelle fonction $g$ l'atteint ?
   :exlabel:`ex_mdl-divergences-distances-derive-convex-conjugate`

<!--en:4d617747-->
[Discussions](https://d2l.discourse.group/t/36835)

<!--en:6ca3bb72-->
f-divergences et formes duales variationnelles<br>**rapports de densités · KL directe et inverse · variation totale · inégalité de Pinsker · dualité de Fenchel · f-GAN**

<!--en:de78093a-->
::: {.slide title="Pourquoi des supports disjoints mettent en échec les rapports de densités"}

<!--en:874e7af4-->
[Motivation : le diagnostic des masses ponctuelles]{.kicker}

<!--en:66714233-->
Comparer deux masses ponctuelles $P = \delta_0$ et $Q = \delta_d$ séparées d'une distance $d > 0$ :

<!--en:1ff9c940-->
- **$f$-divergences figées ($u = p/q$) :** pour tout $d > 0$, $D_{\textrm{KL}} = \infty$, $\textrm{JS} = \log 2 \approx 0.693$ et $\textrm{TV} = 1.000$, ce qui fournit un **gradient nul** pour rapprocher $Q$ de $P$.

<!--en:156175fd-->
- **Distances sensibles à la géométrie :** $\textrm{MMD}^2 = 2(1 - e^{-d^2/(2\ell^2)})$ à noyau RBF fournit des gradients locaux, et la distance de Wasserstein $W_1(\delta_0, \delta_d) = |d|$ fournit un gradient unité $\pm 1$ à toute distance.

<!--en:1afc5b3a-->
::: {.slide title="Vérifier en code le diagnostic des masses ponctuelles"}

<!--en:def310aa-->
[Cinq comparaisons sur atomes disjoints]{.kicker}

<!--en:674cc3ca-->
Représenter $\delta_0$ et $\delta_d$ par les vecteurs de probabilités $(1, 0)$ et $(0, 1)$ sur les atomes $\{0, d\}$ reproduit directement le tableau :

<!--en:11386146-->
- Cette section étudie la famille fondée sur le rapport de densités (**$f$-divergences**) afin de répondre à trois questions : (1) en quoi les divergences KL directe et inverse diffèrent sur des modèles mal spécifiés, (2) ce que la variation totale et l'inégalité de Pinsker garantissent face aux détecteurs statistiques, et (3) comment la dualité convexe estime toute $D_f$ à partir d'échantillons via un réseau critique.

<!--en:c537fa59-->
::: {.slide title="Divergences face aux véritables distances entre lois"}

<!--en:ae07c4b9-->
[Fondements mathématiques]{.kicker}

<!--en:5a717e83-->
- **Axiomes d'une divergence :** $D(P, Q) \ge 0$ et $D(P, Q) = 0 \iff P = Q$.

<!--en:63dc5846-->
- **Axiomes d'une distance :** exige en plus la symétrie $D(P, Q) = D(Q, P)$ et l'inégalité triangulaire $D(P, R) \le D(P, Q) + D(Q, R)$ (vérifiées par TV, $d_{\mathrm{H}}$, $\sqrt{\textrm{JS}}$, MMD, $W_1, W_2$).

<!--en:6b2741b1-->
- **Pourquoi KL n'est pas une distance :** asymétrique ($0.318 \neq 0.807$ entre $\mathcal{N}(0,1)$ et $\mathcal{N}(0,4)$) et se comporte comme le *carré* d'une distance $\tfrac12(\mu_1 - \mu_2)^2$, violant l'inégalité triangulaire ($2 > \tfrac12 + \tfrac12$).

<!--en:52cdf097-->
::: {.slide title="Schéma général d'une f-divergence et positivité"}

<!--en:ff368488-->
[Unifier les divergences à rapport de densités]{.kicker}

<!--en:de2eafc9-->
Réécrire la divergence KL sous la forme $\mathbb{E}_{x \sim Q}[u(x)\log u(x)]$ où $u(x) = p(x)/q(x)$ est le rapport de densités révèle un modèle général : remplacer $u \log u$ par toute fonction convexe $f : (0, \infty) \to \mathbb{R}$ vérifiant $f(1) = 0$ (en supposant $P \ll Q$) :

<!--en:64cc3cae-->
- **Démonstration de positivité en une ligne (inégalité de Jensen) :** comme le rapport de densités est de moyenne $1$ sous $Q$ ($\mathbb{E}_Q[u] = \sum_x q(x)\frac{p(x)}{q(x)} = \sum_x p(x) = 1$), la convexité de $f$ donne aussitôt :
  $$D_f(P \| Q) = \mathbb{E}_Q[f(u)] \ge f(\mathbb{E}_Q[u]) = f(1) = 0$$

<!--en:85d021bd-->
- **Stricte positivité et invariance affine :** si $f$ est strictement convexe en $u = 1$ ($f(u) > c(u-1)$ pour tout $u \neq 1$), alors $D_f(P \| Q) = 0 \iff u(x) = 1$ partout ($P = Q$). De plus, ajouter $c(u - 1)$ à $f(u)$ ne modifie aucune divergence puisque $\mathbb{E}_Q[c(u - 1)] = 0$.

<!--en:21402485-->
::: {.slide title="Fonctions de divergence usuelles et leurs propriétés"}

<!--en:27cec8d8-->
[Catalogue des f-divergences]{.kicker}

<!--en:83882999-->
- **Fonctions asymétriques :** KL directe ($u\log u$, $f''(1)=1$), KL inverse ($-\log u$, $f''(1)=1$) et $\chi^2$ de Pearson ($(u-1)^2$, $f''(1)=2$).

<!--en:359a5925-->
- **Fonctions symétriques et distances :** Hellinger au carré ($(\sqrt{u}-1)^2$, $f''(1)=1/2$), Jensen-Shannon ($f''(1)=1/4$, $\sqrt{\textrm{JS}} \le \sqrt{\log 2}$) et variation totale ($\tfrac12|u-1|$, point anguleux en V en $u=1$).

<!--en:3f9b0b7f-->
::: {.slide title="Géométrie des fonctions de divergence au voisinage de u = 1"}

<!--en:5bbf20c8-->
[Comparer la forme des pénalités]{.kicker}

<!--en:a6633afd-->
Décaler chaque fonction lisse de $f'(1)(u - 1)$ afin que toutes les courbes soient tangentes à zéro en $u = 1$ montre comment elles s'accordent localement tout en divergeant dans les queues :

<!--en:e991c21f-->
- **Près de $u = 1$ (accord local) :** toute courbe lisse épouse la parabole $\tfrac12 f''(1)(u - 1)^2$, tandis que la variation totale présente un point anguleux en V.

<!--en:b0be3128-->
- **Lorsque $u \to 0$ ($p \ll q$, le modèle place de la masse dans des régions vides) :** la KL inverse ($-\log u$) explose vers $+\infty$, pénalisant lourdement les modes parasites du modèle.

<!--en:e81cf494-->
- **Lorsque $u \to \infty$ ($p \gg q$, le modèle manque des données) :** la KL directe ($u \log u$) et le $\chi^2$ ($(u-1)^2$) croissent de façon surlinéaire, tandis que TV et JS ne croissent que linéairement.

<!--en:6c3c1492-->
::: {.slide title="Règles aux bords : pourquoi des supports disjoints figent D_f"}

<!--en:4b3708f9-->
[Mesures singulières et supports disjoints]{.kicker}

<!--en:42e35a08-->
Que devient $D_f(P \| Q)$ lorsque $P$ et $Q$ placent de la masse sur des régions où l'autre s'annule ?

<!--en:a121db39-->
- **Limites aux bords en $p = 0$ et $q = 0$ :**
  - Là où $p(x) = 0 < q(x)$ ($u = 0$), la contribution vaut $q(x)\,f(0)$ avec $f(0) = \lim_{u \downarrow 0} f(u)$.
  - Là où $q(x) = 0 < p(x)$ ($u \to \infty$), prendre $\lim_{q \downarrow 0} q\,f(p/q) = p \lim_{t \to \infty} f(t)/t$ donne $p(x)\,f'(\infty)$ où $f'(\infty) = \lim_{t \to \infty} f(t)/t$.

<!--en:c13c8c08-->
- **Constante universelle sur des masses ponctuelles disjointes ($d \neq 0$) :** en $x = 0$ ($p=1, q=0$) et $x = d$ ($p=0, q=1$) :
  $$D_f(\delta_0 \| \delta_d) = f(0) + f'(\infty) \quad \text{for every } d \neq 0$$
  - **KL directe ($u\log u$) :** $f(0) = 0$, $f'(\infty) = \infty$ $\implies$ $D_{\textrm{KL}}(\delta_0 \| \delta_d) = \infty$.
  - **Jensen-Shannon :** $f(0) = \tfrac12\log 2$, $f'(\infty) = \tfrac12\log 2$ $\implies$ $\textrm{JS}(\delta_0, \delta_d) = \log 2$.
  - **Variation totale ($\tfrac12|u-1|$) :** $f(0) = \tfrac12$, $f'(\infty) = \tfrac12$ $\implies$ $\textrm{TV}(\delta_0, \delta_d) = 1$.

<!--en:8bc73778-->
::: {.slide title="Évaluer six f-divergences sur le couple fil conducteur"}

<!--en:5dba7865-->
[Comparaison numérique]{.kicker}

<!--en:6d2b2ecb-->
Sur $P = (0.6, 0.3, 0.1)$ et $Q = (0.2, 0.5, 0.3)$, les six divergences s'étalent sur un ordre de grandeur ($0.091$ à $1.013$), mais la remise à l'échelle par $2/f''(1)$ fait presque coïncider $2\,\textrm{KL} = 0.79$, $4\,d_{\mathrm{H}}^2 = 0.74$ et $8\,\textrm{JS} = 0.73$ :

<!--en:de0b39ff-->
::: {.slide title="Théorème quadratique local : accord de toutes les D_f lisses"}

<!--en:4e7b57e6-->
[Développement de Taylor au second ordre]{.kicker}

<!--en:75673fae-->
Développer $f(u)$ autour de $u = 1$ puis prendre l'espérance $\mathbb{E}_Q$ annule le terme du premier ordre $f'(1)\mathbb{E}_Q[u - 1] = 0$ :

<!--en:6eab6dd2-->
- **Géométrie locale universelle :** au voisinage de $P = Q$, $2\,\textrm{KL} \approx 4\,d_{\mathrm{H}}^2 \approx 8\,\textrm{JS} \approx \chi^2$.

<!--en:ced83017-->
- **Métrique d'information de Fisher :** entre $q_{\boldsymbol{\theta}+\mathbf{h}}$ et $q_{\boldsymbol{\theta}}$, $D_f(q_{\boldsymbol{\theta}+\mathbf{h}} \| q_{\boldsymbol{\theta}}) \approx \tfrac12 f''(1)\mathbf{h}^\top\mathbf{I}(\boldsymbol{\theta})\mathbf{h}$.

<!--en:e1a13ee1-->
::: {.slide title="Vérifier en code la convergence quadratique locale"}

<!--en:85e7b08c-->
[Accord asymptotique]{.kicker}

<!--en:ed728bed-->
Faire glisser $P_t = Q + t(P - Q)$ vers $Q$ met à l'échelle $r = 2t$ ; lorsque $t$ est divisé par dix de $0.1$ à $0.01$, l'écart relatif entre $D_f(P_t \| Q)$ et $\tfrac12 f''(1)\chi^2(P_t \| Q)$ est lui aussi divisé par dix pour devenir $< 1\%$ :

<!--en:bfded807-->
::: {.slide title="KL directe face à KL inverse : couvrir ou chercher un mode"}

<!--en:82c756dd-->
[L'asymétrie comme choix de modélisation]{.kicker}

<!--en:b2b9ebe5-->
- **KL directe $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$ (évitement des zéros / couverture des modes) :** explose lorsque $q_{\boldsymbol{\theta}}(x) \to 0$ sur les données ($f'(\infty) = \infty$), s'étalant pour couvrir tous les modes de $P$ (maximum de vraisemblance).

<!--en:3e98d833-->
- **KL inverse $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P)$ (forçage des zéros / recherche de mode) :** explose lorsque $p(x) \to 0$ sur les échantillons du modèle ($f(0) = \infty$), se verrouillant sur un seul mode de $P$ au coût $-\log w_k$ (inférence variationnelle, RLHF).

<!--en:09a0577a-->
::: {.slide title="Ajuster une unique gaussienne sur un mélange bimodal"}

<!--en:c42c4b1c-->
[Comportement d'un modèle mal spécifié]{.kicker}

<!--en:30d8b99c-->
Ajuster $Q_{\boldsymbol{\theta}} = \mathcal{N}(\mu, \sigma^2)$ sur le mélange bimodal asymétrique $P = 0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$ :

<!--en:3132f1ec-->
- **Ajustement exact en KL directe (appariement des moments) :** minimiser $D_{\textrm{KL}}(P \| \mathcal{N}(\mu, \sigma^2))$ aligne la moyenne et la variance sur celles de $P$ :
  $$\mu^* = 0.7(-2) + 0.3(2) = -0.800, \qquad (\sigma^*)^2 = 0.6^2 + 0.7(0.3)(-2 - 2)^2 = 3.72 \implies \sigma^* = 1.929$$

<!--en:dd8619d7-->
- **Minima locaux en KL inverse (abandon de modes) :** si $Q_{\boldsymbol{\theta}}$ épouse une seule composante $\mathcal{N}(\mu_k, 0.6^2)$ de poids $w_k$, alors $p(x) \approx w_k q_{\boldsymbol{\theta}}(x)$ sur ce mode, d'où :
  $$D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P) \approx \mathbb{E}_{Q_{\boldsymbol{\theta}}}\!\left[\log\frac{q_{\boldsymbol{\theta}}(x)}{w_k q_{\boldsymbol{\theta}}(x)}\right] = \log\frac{1}{w_k}$$
  - *Se verrouiller sur le mode à $70\%$* ($\mu \approx -2, \sigma \approx 0.6$) coûte $\ln(1/0.7) \approx 0.357\text{ nats}$ ; se verrouiller sur le mode à $30\%$ ($\mu \approx +2$) coûte $\ln(1/0.3) \approx 1.204\text{ nats}$.

<!--en:72e32557-->
::: {.slide title="Visualiser les ajustements couvrant les modes et cherchant un mode"}

<!--en:d03a91fc-->
[Démonstration d'optimisation numérique]{.kicker}

<!--en:cddb9623-->
Observer comment la divergence KL inverse sous-estime l'écart-type cible d'un facteur $>3\times$ ($\sigma = 0.603$ contre $1.929$) et converge vers le mode le plus proche de l'initialisation :

<!--en:f562d955-->
::: {.slide title="Variation totale et tests optimaux à un seul échantillon"}

<!--en:5ea1228d-->
[Sens opérationnel de la variation totale]{.kicker}

<!--en:4a226d0e-->
Que garantit concrètement une distance en variation totale de $\textrm{TV}(P, Q) = 0.4$ ?

<!--en:35fe36e8-->
- **Écart maximal sur un événement :**
  $$\textrm{TV}(P, Q) = \frac{1}{2}\sum_x |p(x) - q(x)| = \sup_{A} |P(A) - Q(A)|$$

<!--en:affdb15d-->
- **Événement séparateur optimal :** le supremum est atteint en $A^\star = \{x : p(x) > q(x)\}$ car les lobes positif et négatif de $p - q$ ont la même aire.

<!--en:83297bbe-->
- **Plafond en test d'hypothèses :** à partir d'un tirage issu avec équiprobabilité de $P$ ou de $Q$, *tout* détecteur (discriminateur de GAN ou détecteur de texte IA) réussit avec une probabilité d'au plus $\tfrac12(1 + \textrm{TV}(P, Q))$.

<!--en:b5378fe9-->
::: {.slide title="Inégalité de Pinsker : borner la variation totale par la divergence KL"}

<!--en:996426ba-->
[Démonstration en deux étapes par log-somme]{.kicker}

<!--en:7c094f5d-->
**L'inégalité de Pinsker** borne le décalage maximal de probabilité d'un événement à l'aide de la divergence en log-probabilités :

<!--en:c70cf2da-->
- **Étape 1 (regroupement sur $A^\star = \{p > q\}$) :** avec $a = P(A^\star), b = Q(A^\star)$ ($a - b = \textrm{TV}$), le traitement des données donne $D_{\textrm{KL}}(P \| Q) \ge D_{\textrm{KL}}(\textrm{Ber}(a) \| \textrm{Ber}(b))$.

<!--en:a5d8f31b-->
- **Étape 2 (courbure de Bernoulli $\ge 4$) :** $\frac{d^2}{da^2}D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) = \frac{1}{a(1-a)} \ge 4 \implies D_{\textrm{KL}} \ge 2(a - b)^2$.

<!--en:398ee9f9-->
::: {.slide title="Optimalité et limites de l'inégalité de Pinsker"}

<!--en:7213e337-->
[Vérification par Monte-Carlo]{.kicker}

<!--en:45cf88e7-->
Sur $10{,}000$ couples aléatoires à 5 issues, $\textrm{TV}/\sqrt{\textrm{KL}/2}$ a une médiane d'environ $0.78$ et ne dépasse jamais $1$, tandis que des pièces presque équilibrées ($\delta \to 0$) démontrent que la constante $\tfrac12$ ne peut être améliorée :

<!--en:9f3e4b59-->
::: {.slide title="L'inégalité de traitement des données pour les f-divergences"}

<!--en:92e120a0-->
[Monotonie à travers un canal]{.kicker}

<!--en:87468d20-->
Un extracteur de caractéristiques, un quantificateur ou une transformation aléatoire peuvent-ils jamais rendre deux distributions $P$ et $Q$ plus faciles à distinguer ?

<!--en:f6bf90dc-->
- **Transformation par canal de Markov :** soit $\kappa(y \mid x)$ un noyau de transition quelconque associant $x \mapsto y$, produisant les lois de sortie $(P\kappa)(y) = \sum_x \kappa(y \mid x)p(x)$ et $(Q\kappa)(y) = \sum_x \kappa(y \mid x)q(x)$.

<!--en:78178fc3-->
- **Théorème de contraction universelle :** l'application de l'inégalité de Jensen sous les poids a posteriori $\frac{\kappa(y \mid x)q(x)}{(Q\kappa)(y)}$ pour chaque sortie $y$ démontre que, pour *toute* $f$-divergence :
  $$D_f(P\kappa \,\|\, Q\kappa) \le D_f(P \| Q)$$

<!--en:17a147dd-->
- **Deux conséquences clés pour l'apprentissage profond :**
  1. Toute divergence mesurée sur des caractéristiques extraites $\phi(x)$ est un *minorant* de la divergence dans l'espace brut $D_f(P \| Q)$.
  2. Toute transformation inversible $\phi$ agit comme un canal dans les deux sens, imposant $D_f(\phi_\# P \| \phi_\# Q) = D_f(P \| Q)$ (**invariance d'échelle des coordonnées**).

<!--en:0f3c0d69-->
::: {.slide title="Conjuguée de Legendre-Fenchel et bornes par tangentes"}

<!--en:dd532c1c-->
[Fondements de dualité convexe]{.kicker}

<!--en:9bb70ea3-->
Comment estimer $D_f(P \| Q)$ à partir des seuls échantillons de $P$ et de $Q$, sans pouvoir évaluer $p(x)/q(x)$ ?

<!--en:6e12250f-->
- **Conjuguée convexe :** toute fonction convexe $f(u)$ est l'enveloppe supérieure de ses tangentes de pente $t$ et d'ordonnée à l'origine $-f^*(t)$ :
  $$f^*(t) = \sup_{u}\big(ut - f(u)\big)$$

<!--en:0c78ae36-->
- **Inégalité de Fenchel-Young :** pour tout $u$ et toute pente $t$ :
  $$f(u) \ge ut - f^*(t)$$
  avec égalité en $t = f'(u)$.

<!--en:fc7e0846-->
- **Exemples :** $f(u) = u\log u$ $\implies$ $f^*(t) = e^{t-1}$ ; $f(u) = (u-1)^2$ $\implies$ $f^*(t) = t + t^2/4$.

<!--en:c82e92cb-->
::: {.slide title="La borne variationnelle par critique et l'entraînement f-GAN"}

<!--en:5f4a78ae-->
[Estimer des divergences à partir d'échantillons]{.kicker}

<!--en:550d7b1b-->
Appliquer $f(p/q) \ge (p/q)T(x) - f^*(T(x))$ puis prendre la moyenne sous $Q$ élimine le rapport de densités inconnu :

<!--en:0bec12ef-->
- **Critique optimal :** atteint l'égalité en $T^\star(x) = f'(p(x)/q(x))$ ($1 + \log(p/q)$ pour KL ; $2(p/q - 1)$ pour $\chi^2$).

<!--en:3a60eb48-->
- **GAN original :** $T(x) = \log D(x)$ et $-f^*(T) = \log(1 - D(x))$ redonnent $2\,\textrm{JS}(P, Q) - \log 4$.

<!--en:4ed23151-->
::: {.slide title="Retrouver le GAN original comme dual de Jensen-Shannon"}

<!--en:ff411223-->
[Discriminateur à entropie croisée binaire]{.kicker}

<!--en:b4518337-->
L'objectif du GAN original de Goodfellow et al. (2014) est un cas particulier de la borne par critique du $f$-GAN :

<!--en:5022494d-->
- **1. Choisir la fonction génératrice et sa conjuguée :** prendre $f(u) = u\log u - (u+1)\log(u+1)$, dont la conjuguée sur $t < 0$ est $f^*(t) = -\log(1 - e^t)$.

<!--en:5bcd9439-->
- **2. Paramétrer le critique via un discriminateur sigmoïde $D(x) \in (0, 1)$ :** poser $T(x) = \log D(x)$ transforme $-f^*(T(x))$ en $\log(1 - D(x))$, donnant le jeu à entropie croisée binaire :
  $$\mathbb{E}_{x \sim P}[T(x)] - \mathbb{E}_{x \sim Q}[f^*(T(x))] = \mathbb{E}_{x \sim P}[\log D(x)] + \mathbb{E}_{x \sim Q}[\log(1 - D(x))]$$

<!--en:f5f91702-->
- **3. Discriminateur optimal et valeur JS :** poser $T^\star(x) = f'(p/q) = \log\frac{p(x)}{p(x)+q(x)}$ donne le discriminateur optimal de Bayes $D^\star(x) = \frac{p(x)}{p(x)+q(x)}$. Comme $f(u) = 2f_{\textrm{JS}}(u) - (u-1)\log 2 - \log 4$, la valeur en $D^\star$ est exactement $2\,\textrm{JS}(P, Q) - \log 4$.

<!--en:7a208edc-->
::: {.slide title="Écueils pratiques des bornes antagonistes par critique"}

<!--en:db4d022c-->
[Sous-estimation et disparition du gradient]{.kicker}

<!--en:451e39b2-->
Entraîner un critique du $\chi^2$ par montée de gradient sur $P = (0.6, 0.3, 0.1)$ face à $Q = (0.2, 0.5, 0.3)$ ($\chi^2 = 1.0133$) met en évidence deux limites structurelles de la borne variationnelle :

<!--en:56b2d661-->
::: {.slide title="Écueils pratiques des bornes antagonistes par critique (suite)"}

<!--en:db4d022c-2-->
[Sous-estimation et disparition du gradient]{.kicker}

<!--en:a8ecc767-->
- **Biais par défaut et saturation sur supports disjoints :** tout critique sous-optimal ($T \neq T^\star$, y compris $2T^\star$) sous-estime $D_f$ de $\tfrac14\mathbb{E}_Q[(T - T^\star)^2]$ ; sur des supports disjoints, $T^\star$ est constant ($f'(\infty)$ sur les données, $f'(0)$ sur les échantillons du modèle), fournissant un gradient nul au générateur.

<!--en:8a0fca79-->
::: {.slide title="Vérification des acquis : f-divergences, Pinsker, critiques"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:46195ee5-->
Effectuer ces trois calculs :

<!--en:8607d451-->
1. **Calcul à la main :** pour $P = (0.6, 0.3, 0.1)$ et $Q = (0.2, 0.5, 0.3)$, calculer $\textrm{TV}(P, Q)$ et le $\chi^2(P \| Q)$ de Pearson. Quelle issue domine $\chi^2(P \| Q)$ et pourquoi ?

<!--en:36c84f7d-->
2. **Plafond d'un détecteur de texte IA :** on suppose que le texte humain $P$ et le texte d'un LLM $Q$ vérifient $D_{\textrm{KL}}(P \| Q) = 0.02\text{ nats}$. Quelle est l'exactitude maximale qu'un détecteur à un seul échantillon peut atteindre sur un mélange $50/50$ ? Faire passer le texte par un extracteur de caractéristiques aide-t-il ?

<!--en:1e76f097-->
3. **Interpréter le score d'un critique :** un critique entraîné avec la conjuguée du $\chi^2$, $f^*(t) = t + t^2/4$, renvoie $\mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)] = 0.70$ sur un jeu de test indépendant mis de côté. Que peut-on conclure sur la vraie valeur de $\chi^2(P \| Q)$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:74040711-->
1. **TV et $\chi^2$ :** $\textrm{TV} = \tfrac12(0.4 + 0.2 + 0.2) = 0.40$ (atteint sur $A^\star = \{1\}$). $\chi^2 = \frac{0.4^2}{0.2} + \frac{0.2^2}{0.5} + \frac{0.2^2}{0.3} = 0.80 + 0.08 + 0.133 = 1.0133$ ; l'issue $1$ contribue à hauteur de $0.80$ car $\chi^2$ divise par $q_1 = 0.2$.

<!--en:28134c63-->
2. **Plafond du détecteur :** d'après Pinsker, $\textrm{TV}(P, Q) \le \sqrt{0.02/2} = 0.10$, donc l'exactitude maximale vaut $\tfrac12(1 + \textrm{TV}) \le 55\%$. Par traitement des données, aucun extracteur de caractéristiques ne peut augmenter $D_{\textrm{KL}}$ ni $\textrm{TV}$.

<!--en:6b89d838-->
3. **Borne par critique :** sur de nouveaux échantillons, $\chi^2(P \| Q) \ge 0.70$ en espérance : c'est un minorant certifié, mais la vraie valeur peut être bien supérieure si $T \neq T^\star$ (comme au pas 5 de la montée de gradient, où la vérité valait $1.0133$).

<!--en:9bc079c4-->
::: {.slide title="Résumé : la famille des f-divergences et leurs formes duales"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:ed3ddf33-->
| Concept / outil | Forme mathématique | Propriété / théorème clé | Rôle et limite en apprentissage profond |

<!--en:55389cd3-->
| **$f$-divergence** | $D_f(P \| Q) = \mathbb{E}_Q[f(p/q)]$ | $D_f \ge 0$ par Jensen ; $D_f \approx \tfrac12 f''(1)\chi^2$ localement | Unifie KL, KL inverse, $\chi^2$, Hellinger, TV, JS ; fige à $f(0)+f'(\infty)$ sur supports disjoints |

<!--en:270c333f-->
| **KL directe contre inverse** | $\mathbb{E}_P[\log(p/q)]$ contre $\mathbb{E}_Q[\log(q/p)]$ | $f'(\infty) = \infty$ (directe) contre $f(0) = \infty$ (inverse) | KL directe (MV) couvre tous les modes ; KL inverse (IV) se fixe sur un mode et sous-estime la variance |

<!--en:ebb109ef-->
| **Variation totale (TV)** | $\tfrac12\|p-q\|_1 = \sup_A |P(A)-Q(A)|$ | Exactitude optimale du test à 1 échantillon : $\tfrac12(1 + \textrm{TV})$ | Vraie distance dans $[0, 1]$ ; sature à $1$ sur supports disjoints |

<!--en:0cdbbbb2-->
| **Inégalité de Pinsker** | $\textrm{TV}(P, Q) \le \sqrt{\tfrac12 D_{\textrm{KL}}(P \| Q)}$ | Constante optimale $1/2$ quand $P \to Q$ ; sans réciproque | Convertit les régions de confiance KL (PPO) en bornes dans le pire cas sur les événements |

<!--en:ab02c584-->
| **Traitement des données** | $D_f(P\kappa \| Q\kappa) \le D_f(P \| Q)$ | Contraction sous tout canal $\kappa(y \mid x)$ | Les divergences sur caractéristiques minorent celles sur entrées ; invariance d'échelle |

<!--en:f32d6c05-->
| **Borne par critique de Fenchel** | $D_f(P \| Q) \ge \mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$ | Exacte en $T^\star = f'(p/q)$ ; $2\,\textrm{JS} - \log 4$ pour GAN | Permet l'entraînement antagoniste sur échantillons ($f$-GAN), biaisé par défaut si $T$ est imparfait |
