<!--en:ff7f2011-->
# Équations différentielles stochastiques

<!--en:7c0f24b1-->
Dans les sections précédentes, chaque trajectoire était entièrement fixée par son état initial, et un flot n'oublie jamais d'où il vient : deux points de départ conduisent toujours à deux points d'arrivée distincts. Les modèles de diffusion du :numref:`chap_diffusion` reposent sur un processus capable d'oublier. Leur *processus direct* injecte peu à peu du bruit frais dans l'état jusqu'à effacer toute trace du départ, si bien que la génération, qui parcourt ce processus à rebours, dispose d'un point de départ connu. Un tel processus obéit lui aussi à une équation différentielle, mais pas à une équation que le calcul différentiel ordinaire puisse traiter.

<!--en:b435d507-->
Commençons par un cas assez simple pour être suivi à la main. Prenons un seul nombre, $x_0 = 2$. À chaque pas, conservons-en $99\%$ et ajoutons un tirage gaussien indépendant d'écart-type $\sqrt{0.02} \approx 0.14$ :

<!--en:e2f2b0d5-->
Au bout de $400$ pas, la moyenne vaut $2 \cdot 0.99^{400} \approx 0.036$, et la variance est proche de $1$, là où les $2\%$ retranchés à chaque pas compensent les $0.02$ ajoutés. N'importe quel autre point de départ aboutit au même endroit : un tirage presque distribué selon $\mathcal{N}(0, 1)$. Un aspect de cette récurrence paraît curieux. Si elle décrit un processus en temps continu de pas de temps $h = 0.01$, alors l'amortissement $0.99 = 1 - h$ modifie $x$ d'une quantité d'ordre $h$, tandis que le bruit est de taille $\sqrt{h}$, et non $h$. Ce choix s'impose. Un bruit de taille $h$ s'évanouirait lorsque $h \to 0$, alors qu'un bruit de taille $\sqrt{h}$ subsiste, et son carré est d'ordre $h$, soit du même ordre que la dérive. Or le calcul différentiel ordinaire néglige les carrés des petites variations ; ce seul constat exige donc un nouveau calcul différentiel.

<!--en:0538cde5-->
La limite d'un tel bruit est le mouvement brownien, nommé d'après le botaniste Robert Brown, qui observa en 1827 l'agitation de particules issues de grains de pollen dans l'eau. Norbert Wiener en fit un objet mathématique en 1923, et Kiyoshi Itô construisit son calcul différentiel dans les années 1940 :cite:`Ito.1944` à partir d'une seule règle : la somme des carrés de courts accroissements browniens égale le temps écoulé, de sorte que la règle de dérivation des fonctions composées s'enrichit d'un terme de dérivée seconde.

<!--en:61777fbc-->
Nous construisons le mouvement brownien à partir de lancers de pièce et le calcul différentiel à partir de cette règle. Nous résolvons ensuite le processus sous-jacent à notre récurrence, à savoir le processus direct de la :numref:`sec_diffusion-gaussian-paths`. Conditionnellement à son point de départ, sa loi à chaque instant est gaussienne, ce qui permet à un modèle de diffusion de bruiter ses données à n'importe quel niveau en un seul tirage. La simulation et la mesure de son erreur peuvent attendre une seconde lecture. Seule la règle des carrés est difficile à croire, et sa démonstration tient en six lignes.

<!--en:30ccf6fd-->
## Le mouvement brownien

<!--en:f453f989-->
### Le bruit comme processus direct

<!--en:ee5b333a-->
Avant de mettre en place le moindre formalisme, vérifions ce qu'un processus direct doit accomplir. Partant de données distribuées selon $p_0 = p_{\textrm{data}}$, il doit aboutir à une unique loi connue, quelle que soit l'allure initiale des données,

<!--en:153024a1-->
afin que la génération sache toujours d'où partir. Aucun flot déterministe fixé ne peut y parvenir simultanément pour deux jeux de données distincts. En effet, un flot est une application inversible $\Phi$ (:numref:`sec_mdl-odes-solvers`) ; s'il envoyait deux distributions $p$ et $q$ sur une même loi, l'application de $\Phi^{-1}$ imposerait $p = q$.

<!--en:373a4ef7-->
Essayons trois processus sur deux « jeux de données » aussi élémentaires que possible : des masses ponctuelles en $x_0 = 2$ et en $x_0 = -2$.

<!--en:173cba01-->
- **Dérive seule**, $\dot{x} = -x$. La solution $x(t) = x_0 e^{-t}$ place les deux points de départ en $\pm 2e^{-3} = \pm 0.0996$ à l'instant $t = 3$. Ils se rapprochent du point $0$, qui n'est pas une loi gaussienne, et demeurent à tout instant fini deux points distincts.

<!--en:3321b299-->
- **Bruit seul**, $dX = \sqrt{2}\, dW$, ce qui signifie $X_t = x_0 + \sqrt{2}\, W_t$ pour un bruit $W$ dont la variance croît linéairement avec le temps (la sous-section suivante le construit). La distribution de $X_t$, appelée sa *loi*, est $\mathcal{N}(x_0, 2t)$ : chaque nuage conserve son centre en $\pm 2$ tandis que son écart-type $\sqrt{2t}$ croît sans borne ($2.45$ en $t = 3$). L'état initial n'est oublié que relativement à cet étalement croissant, et il n'existe aucune loi limite.

<!--en:83bfd0b9-->
- **Les deux ensemble**, $dX = -X\,dt + \sqrt{2}\, dW$. Quel que soit le point de départ, la loi en $t = 3$ est $\mathcal{N}(\pm 0.0996,\, 0.9975)$, comme le démontre la :numref:`sec_mdl-ornstein-uhlenbeck`. Les deux lois sont presque indiscernables l'une de l'autre ainsi que de $\mathcal{N}(0, 1)$.

<!--en:35ba17f3-->
![Un échec, un processus utilisable et celui retenu ici, à partir des deux points de départ $x_0=\pm2$. La dérive seule envoie chaque point de départ vers $0$. Le bruit seul maintient chaque départ au centre d'un nuage dont l'enveloppe à deux écarts-types $x_0\pm2\sqrt{2t}$ (en tirets) croît sans borne. La combinaison des deux conduit chaque départ vers la même loi limite $\mathcal N(0,1)$, tracée verticalement à droite. Les courbes vertes indiquent les moyennes.](../img/mdl-dyn-sde-paths.svg)

<!--en:cf1ad5c4-->
La :numref:`fig_mdl-dyn-sde-paths` illustre ces trois cas. Seul le premier échoue catégoriquement. Le deuxième est utilisable, et effectivement employé en pratique : dès que sa variance $2t$ dépasse largement celle des données, le point de départ n'a presque plus d'importance. Les processus de ce type sont dits *à explosion de variance*, car faute de loi limite ils doivent porter leur variance finale à une valeur immense. Le troisième constitue le fil conducteur de cette section, et la récurrence de l'introduction le simule. Sa dérive ramène chaque départ vers zéro tandis que le bruit reconstitue la variance dissipée par la dérive, les deux effets s'équilibrant à une variance égale à $1$.

<!--en:45d6d527-->
Plus généralement, un processus direct de cette nature combine un champ de vecteurs déterministe et un terme de bruit. Pour des données dans $\mathbb{R}^d$, nous écrivons

<!--en:0af15bdd-->
ce qui se lit ainsi : sur un court intervalle $dt$, l'état se déplace de la vitesse $\mathbf{f}$ multipliée par $dt$ et reçoit une impulsion aléatoire dont l'ampleur est réglée par l'amplitude de bruit $g$. La dérive pilote la moyenne, et la diffusion injecte de la variance. Pour l'instant, l'impulsion $d\mathbf{W}$ n'est qu'un symbole. Nous allons lui donner un sens précis en dimension un, avant de revenir à $\mathbb{R}^d$ à la toute fin du calcul d'Itô.

<!--en:e0cc7d24-->
### Des marches aléatoires au processus de Wiener

<!--en:5c4b8f66-->
Donnons corps à ce symbole en passant à la limite sur le processus aléatoire le plus simple qui soit : une marche gouvernée par des lancers de pièce. Ce passage à la limite explique la racine carrée présente dans notre récurrence.

<!--en:2ea9e82e-->
Fixons une durée de pas $\Delta t$ et faisons avancer un marcheur par pas indépendants de taille $\pm\sqrt{\Delta t}$, dont le signe est tiré à pile ou face avec une pièce équilibrée. Après $k$ pas, à l'instant $t = k\,\Delta t$, la position est la somme de $k$ pas indépendants centrés et de variance $\Delta t$ chacun. Les variances de termes indépendants s'additionnent (:numref:`subsec_mdl-covariance`), de sorte que

<!--en:eaac1a0f-->
quelle que soit la durée du pas. Avec $\Delta t = 0.01$, par exemple, $100$ pas de $\pm 0.1$ donnent une variance égale à $100 \cdot 0.01 = 1$ à l'instant $1$. Sur la même horloge, des pas de $\pm 0.01$ donneraient une variance de $0.01$, et des pas de $\pm 1$ une variance de $100$. De façon générale, des pas de taille $c\,\Delta t^{a}$ produisent à l'instant $t$ une variance $c^2\, t\, \Delta t^{2a - 1}$, qui tend vers $0$ si $a > \tfrac12$ et vers $\infty$ si $a < \tfrac12$. Seule la racine carrée laisse subsister à la limite une variance finie et non nulle ; c'est pourquoi elle réapparaît dans le terme de bruit de tous les schémas numériques ci-dessous.

<!--en:e45351f9-->
Lorsque $\Delta t \to 0$, le nombre de pas effectués avant l'instant $t$ croît sans borne, et le théorème central limite (:numref:`subsec_mdl-gaussian-clt`) rend la position gaussienne : une somme d'un grand nombre de termes indépendants centrés dont la variance totale vaut $t$ suit approximativement la loi $\mathcal{N}(0, t)$.

<!--en:59b3439d-->
Le processus limite est appelé **mouvement brownien** ou **processus de Wiener** :cite:`Wiener.1923`. Il est défini par quatre propriétés :

<!--en:7ed5f095-->
2. **accroissements indépendants** : pour $s < t$, l'accroissement $W_t - W_s$ est indépendant de toute la trajectoire jusqu'à l'instant $s$ ;

<!--en:8608fa13-->
3. **accroissements gaussiens** : $W_t - W_s \sim \mathcal{N}(0,\, t - s)$ ;

<!--en:3570656f-->
4. trajectoires continues.

<!--en:fadae081-->
L'existence d'un processus vérifiant ces propriétés constitue le théorème de Wiener, et la convergence des marches remises à l'échelle vers ce processus est le théorème de Donsker ; nous admettrons ces deux résultats. Le processus s'étale indéfiniment avec un écart-type $\sqrt{t}$ (:numref:`fig_mdl-dyn-brownian-paths`), et ses accroissements prennent la forme

<!--en:c5870210-->
soit un tirage issu de la loi normale centrée réduite multiplié par $\sqrt{\Delta t}$.

<!--en:258ca581-->
![Une marche à pile ou face de $1000$ pas $\pm\sqrt{0.001}$, observée aux maillages $\Delta t=0.1$, $0.01$ et $0.001$ (en gris clair : la trajectoire complète). Chaque vue constitue elle-même une marche aléatoire dont les pas ont pour variance $\Delta t$ ; raffiner le maillage ajoute des détails sans altérer l'allure à grande échelle. À chaque instant fixé, la dispersion suit les enveloppes $\pm\sqrt t$ et $\pm2\sqrt t$.](../img/mdl-dyn-brownian-paths.svg)

<!--en:3aab2198-->
L'indépendance des accroissements fixe également le lien entre les valeurs prises par $W$ à deux instants. Pour $s \le t$, écrivons $W_t = W_s + (W_t - W_s)$. L'accroissement étant indépendant de $W_s$ et centré, il vient $\textrm{Cov}(W_s, W_t) = \mathbb{E}[W_s^2] = s = \min(s, t)$ : la marche transporte sa position à l'instant $s$ vers l'avant et y ajoute un bruit non corrélé. Cette formule est plus riche que ne le laisse penser sa démonstration d'une ligne. Des variables conjointement gaussiennes étant entièrement caractérisées par leurs moyennes et leurs covariances, tout processus à trajectoires continues dont les valeurs en tout ensemble fini d'instants sont conjointement gaussiennes, centrées et de covariance $\min(s, t)$ est un mouvement brownien.

<!--en:8a51c6d8-->
Ces mêmes accroissements rendent la trajectoire rugueuse. Les trajectoires browniennes sont continues mais nulle part dérivables, d'après un théorème de Paley, Wiener et Zygmund :cite:`Paley.Wiener.Zygmund.1933`. La mise à l'échelle des accroissements de l':eqref:`eq_mdl-sde-increment` en fournit la raison heuristique :

<!--en:86b22cbf-->
de sorte que le taux d'accroissement croît sans borne à mesure que le pas diminue. Ce n'est pas une démonstration complète (cet argument exclut l'existence d'une dérivée en chaque instant fixé, alors que « nulle part » porte simultanément sur tous les instants), mais il met bien en évidence l'obstruction.

<!--en:f7a154dd-->
Changer l'échelle du temps d'un facteur $c$ et celle de l'espace d'un facteur $\sqrt{c}$ redonne un mouvement brownien (exercice :exref:`ex_mdl-sdes-brownian-scaling-exit-times`) : zoomer sur une trajectoire révèle donc la même rugosité à toutes les échelles, là où une courbe dérivable s'aplatirait le long de sa tangente. Par conséquent, $dW/dt$ n'existe pas, et il faut donner un sens à $dW$ directement à l'intérieur des intégrales. C'est précisément ce que fournit le calcul d'Itô.

<!--en:b5bcac24-->
### Simulation de trajectoires browniennes

<!--en:34c5c28c-->
La forme des accroissements de l':eqref:`eq_mdl-sde-increment` fournit également une recette de simulation : former les sommes cumulées de pas $\sqrt{\Delta t}\,\xi$. Nous générons $20{,}000$ trajectoires sur $[0, 1]$ en $500$ pas pour leur poser une question. À tout instant fixé, $W_t \sim \mathcal{N}(0, t)$, de sorte que $95.4\%$ des trajectoires se trouvent à l'intérieur de $\pm 2\sqrt{t}$, l'enveloppe extérieure de la :numref:`fig_mdl-dyn-brownian-paths`. Quelle fraction d'entre elles demeure dans cette enveloppe à tous les instants à la fois ? Cela vaut la peine de tenter une estimation avant d'exécuter la cellule.

<!--en:0b61dce5-->
À l'unique instant $t = 1$, la fraction vaut environ $95\%$, comme attendu. Mais seules sept trajectoires sur dix environ restent à l'intérieur de l'enveloppe aux $50$ instants régulièrement espacés, et à peine plus de la moitié sur l'ensemble des $500$ instants. Une bande valable à chaque instant pris isolément ne vaut pas pour une trajectoire entière : chaque observation supplémentaire offre une nouvelle occasion de surprendre la trajectoire hors de la bande. Observée à tout instant continu, aucune trajectoire n'y demeure, car au voisinage de $t = 0$ une trajectoire brownienne franchit $\pm 2\sqrt{t}$ une infinité de fois (en vertu de la loi du logarithme itéré, que nous ne démontrons pas ici). Un énoncé portant sur la loi à un instant donné est bien plus faible qu'un énoncé portant sur des trajectoires complètes, et cette distinction réapparaîtra sous la forme de l'erreur faible et de l'erreur forte d'une simulation (:numref:`sec_mdl-sde-strong-weak`).

<!--en:c0dbd53c-->
## Calcul d'Itô

<!--en:46e155d7-->
### Variation quadratique

<!--en:b75cb6df-->
Le calcul différentiel ordinaire arrête ses développements de Taylor au premier ordre parce que le carré d'une petite variation est négligeable. Pour le mouvement brownien, ce n'est plus vrai, et le résultat de cette sous-section précise dans quelle mesure. Tout le reste de la section repose sur lui.

<!--en:67452993-->
Considérons une subdivision $0 = t_0 < t_1 < \cdots < t_n = t$ d'accroissements $\Delta t_i = t_{i+1} - t_i$ et de pas maximal $h_{\max} = \max_i \Delta t_i$, puis additionnons les carrés des accroissements d'une trajectoire le long de cette subdivision. Pour une trajectoire dérivable $x$ vérifiant $|x'| \le M$, le théorème des accroissements finis donne $|\Delta x_i| \le M\, \Delta t_i$, d'où

<!--en:59fc8cc0-->
à mesure que le pas du maillage tend vers zéro : le carré d'un accroissement lisse est d'ordre $\Delta t^2$. En revanche, le carré d'un accroissement brownien est d'ordre $\Delta t$, puisque $\mathbb{E}[(\Delta W_i)^2] = \Delta t_i$, et leur somme vaut $t$ aussi fin que soit le maillage (:numref:`fig_mdl-dyn-qv-convergence`). La somme est aléatoire, mais ses fluctuations s'évanouissent à la limite.

<!--en:7cf34bb8-->
**Proposition (variation quadratique du mouvement brownien).** *Lorsque le pas maximal $h_{\max} \to 0$,*

<!--en:c0743fc3-->
**Démonstration.** Chaque accroissement suit la loi $\mathcal{N}(0, \Delta t_i)$, si bien que $\mathbb{E}[(\Delta W_i)^2] = \Delta t_i$ et $\mathbb{E}[Q_n] = \sum_i \Delta t_i = t$ pour toute subdivision. Quant à la dispersion, le moment d'ordre quatre d'une variable gaussienne centrée vaut $3\,\Delta t_i^2$, d'où $\textrm{Var}\!\left((\Delta W_i)^2\right) = 3\Delta t_i^2 - \Delta t_i^2
= 2\Delta t_i^2$ ; les accroissements étant indépendants, leurs variances s'additionnent :

<!--en:1128b7ca-->
d'où découle la convergence en moyenne quadratique. $\blacksquare$

<!--en:ba1cb219-->
Cet énoncé mérite qu'on s'y attarde : chaque accroissement est aléatoire, et pourtant, à la limite, la somme de leurs carrés ne l'est plus. Sur une grille uniforme découpant $[0, 1]$ en $n$ intervalles, la démonstration attribue à cette somme un écart-type de $\sqrt{2/n}$, soit $0.35$ pour $n = 16$ et $0.003$ pour $n = 2^{18}$.

<!--en:e3320174-->
![Sommes cumulées des carrés des accroissements le long d'une trajectoire brownienne pour des maillages de $n = 16$, $256$ et $4096$ intervalles (les teintes plus foncées correspondent aux maillages plus fins). Les sommes convergent vers $y = t$, tandis que celles de la trajectoire lisse $\sin 2\pi t$ (en gris) décroissent comme $2\pi^2/n$.](../img/mdl-dyn-qv-convergence.svg)

<!--en:cf3592df-->
On résume habituellement cette proposition sous la forme de la **table de multiplication d'Itô**, qui fixe les règles de calcul sur les produits de différentielles :

<!--en:bd648622-->
La première règle n'est autre que l':eqref:`eq_mdl-sde-qv` en notation abrégée, et elle porte sur des sommes. Pris isolément, le carré d'un accroissement vaut $\Delta t\,\xi^2$, ce qui est rarement proche de $\Delta t$ : environ une fois sur quatre il est inférieur à un dixième de $\Delta t$, et environ une fois sur six il dépasse le double de $\Delta t$. Seule la somme sur un grand nombre de pas se stabilise, comme l'a montré la démonstration. (Pour la marche à pile ou face, chaque pas élevé au carré vaut exactement $\Delta t$, sans même avoir besoin de se stabiliser.) Les deux autres règles expriment que $dW\,dt$, de taille $\Delta t^{3/2}$, ainsi que $(dt)^2$ tendent vers zéro plus vite que $\Delta t$ et n'apportent aucune contribution à la limite.

<!--en:30afdaba-->
Sur des maillages fins, les fluctuations sont si faibles qu'une seule trajectoire suffit à révéler la limite. Nous échantillonnons une trajectoire sur $2^{18}$ intervalles de $[0, 1]$, l'observons sur des sous-grilles plus grossières et affichons la somme de ses carrés en regard de l'écart-type prédit. À titre de comparaison, nous affichons la même somme pour la trajectoire lisse $x(t) = \sin 2\pi t$ en regard de $2\pi^2/n$, produit du pas $1/n$ par $\int_0^1 x'(t)^2\,dt = 2\pi^2$.

<!--en:9c6cf51c-->
La colonne brownienne fluctue autour de $1$ avec l'écart-type $\sqrt{2/n}$ prédit par la démonstration. Sur $16$ intervalles, elle tombe typiquement entre environ $0.5$ et $1.6$, et pour $n = 2^{18}$ elle se situe à moins de $0.01$ environ de $1$. La colonne lisse vaut encore $1.22$ pour $n = 16$, mais elle décroît comme $2\pi^2/n$ et coïncide avec cette prédiction à trois chiffres significatifs dès $n = 256$.

<!--en:ec6da67a-->
### L'intégrale d'Itô

<!--en:9b573eeb-->
La rugosité des trajectoires nous oblige à définir directement les intégrales par rapport à $dW$. Commençons par la plus simple, $\int_0^t W\,dW$, et constatons que la définition usuelle par sommes de Riemann ne sélectionne pas une réponse unique.

<!--en:b5a4fad2-->
Pour un intégrateur lisse, les sommes de Riemann évaluant l'intégrande à l'extrémité gauche, à l'extrémité droite ou au milieu de chaque intervalle convergent toutes vers la même limite. Ici, il n'en est rien. Lorsque l'intégrande est $W$ lui-même, la somme à droite dépasse la somme à gauche de

<!--en:f95d2e80-->
d'après la proposition qui vient d'être démontrée. Les deux discrétisations de « la même » intégrale diffèrent d'une quantité finie et déterministe. Examinons une trajectoire de $1000$ pas.

<!--en:432fa0c6-->
La somme à gauche est un nombre aléatoire qui varie d'une exécution à l'autre. La somme à droite la dépasse de la somme des carrés des accroissements jusqu'à la dernière décimale affichée, conformément à l'identité ci-dessus. Ce que l'exécution révèle, c'est l'ampleur de cet écart : il se situe généralement à moins de $0.1$ environ de $1$ (son écart-type vaut $\sqrt{2/1000} \approx 0.045$), et raffiner le maillage ne le résorberait pas.

<!--en:6191f2fb-->
Les deux sommes possèdent chacune une limite, que nous pouvons déterminer avec les outils déjà en main. Leur somme se télescope, car $\left(W_{t_{i+1}} + W_{t_i}\right)\Delta W_i = W_{t_{i+1}}^2 - W_{t_i}^2$ a pour somme $W_t^2$ sur toute subdivision, tandis que leur différence tend vers $t$. Par conséquent, la somme à gauche tend vers $\tfrac12\left(W_t^2 - t\right)$ et la somme à droite vers $\tfrac12\left(W_t^2 + t\right)$, en moyenne quadratique. Le calcul différentiel ordinaire répondrait $\tfrac12 W_t^2$, qui n'est ni l'une ni l'autre de ces limites mais leur moyenne. Il nous faut choisir un point d'évaluation, et ce choix modifie le résultat. Laquelle de ces deux sommes doit définir l'intégrale ?

<!--en:8000af2e-->
Le choix d'Itô se porte sur l'extrémité gauche, de sorte que l'intégrande ne voit jamais l'accroissement à venir. L'analogie d'un jeu équitable en éclaire la raison. Voyons $\Delta W_i$ comme le résultat du $i$-ème pari équitable et $H_i$ comme la mise engagée sur ce pari. Un joueur doit fixer sa mise à partir de ce qui est connu à l'instant $t_i$, avant le dénouement du pari, et son gain total vaut $\sum_i H_i\,\Delta W_i$. Comme l'accroissement $\Delta W_i$ est indépendant de tout ce qui est connu en $t_i$, y compris $H_i$, le gain espéré de chaque pari vaut $\mathbb{E}[H_i\,\Delta W_i] = \mathbb{E}[H_i]\,\mathbb{E}[\Delta W_i] = 0$, si bien qu'aucune stratégie de mise ne procure un gain espéré strictement positif. Une mise capable d'apercevoir le résultat à l'avance rapporterait de l'argent en moyenne : c'est exactement ce que fait la somme à droite, dont l'espérance vaut effectivement $t$ et non zéro.

<!--en:a3c0dd36-->
La définition formalise cette règle. Un intégrande est dit *prévisible* si sa valeur sur chaque intervalle est fixée avant le tirage de l'accroissement sur cet intervalle. Un **processus prévisible étagé** $H$ est constant sur chaque intervalle, $H_s = H_i$ pour $s \in (t_i, t_{i+1}]$, où $H_i$ est déterminé par la trajectoire jusqu'à l'instant $t_i$ et vérifie $\mathbb{E}[H_i^2] < \infty$. Son **intégrale d'Itô** est la somme des gains :

<!--en:a7902a57-->
L'argument du jeu équitable montre que son espérance est nulle, $\mathbb{E}\!\left[\int_0^t H\,dW\right] = 0$. Sa variance se calcule tout aussi aisément.

<!--en:f76364ea-->
**Proposition (isométrie d'Itô).** *Pour tout processus prévisible étagé $H$,*

<!--en:a4fff5f4-->
**Démonstration.** Développons le carré de la somme figurant dans l':eqref:`eq_mdl-sde-ito-integral`. Ce sont les termes croisés qui demandent de l'attention. Un terme croisé d'indices $i < j$ contient le facteur $\Delta W_j$, qui est indépendant de tout ce qui est connu à l'instant $t_j$, notamment du produit $H_i\,\Delta W_i\,H_j$. L'espérance se factorise donc : $\mathbb{E}\!\left[H_i\,\Delta W_i\, H_j\, \Delta W_j\right] =
\mathbb{E}\!\left[H_i\,\Delta W_i\, H_j\right]\mathbb{E}[\Delta W_j] = 0$. Chaque terme diagonal se factorise de même en $\mathbb{E}\!\left[H_i^2\right]\mathbb{E}\!\left[(\Delta W_i)^2\right] =
\mathbb{E}\!\left[H_i^2\right]\Delta t_i$. En sommant la diagonale, on obtient $\sum_i \mathbb{E}[H_i^2]\,\Delta t_i = \int_0^t \mathbb{E}[H_s^2]\,ds$. $\blacksquare$

<!--en:7d4392d9-->
Cette isométrie permet en outre d'étendre la définition au-delà des processus étagés, jusqu'à des intégrandes tels que $H = W$ lui-même. Elle exprime en effet que l'application $H \mapsto \int H\,dW$ préserve la norme $\|H\|^2 = \int_0^t \mathbb{E}[H_s^2]\,ds$. Ainsi, si des processus prévisibles étagés convergent vers $H$ pour cette norme, leurs intégrales convergent en moyenne quadratique, et cette limite sert de définition à $\int_0^t H\,dW$. La moyenne nulle et l'isométrie passent à la limite et restent vraies pour tout processus prévisible $H$ de norme finie, tandis que les sommes évaluées à l'extrémité gauche d'un intégrande continu de ce type convergent vers son intégrale. Nous ne démontrons pas ces propriétés ; voir :citet:`Oksendal.2003`, chapitre 3.

<!--en:9283919a-->
L'intégrale dont nous sommes partis possède désormais une valeur bien définie, égale à la limite de ses sommes à gauche :

<!--en:3cd55abe-->
C'est le résultat du calcul ordinaire diminué de $t/2$. Ce terme $-t/2$ lui confère la moyenne nulle qu'exige un jeu équitable, puisque $\mathbb{E}[W_t^2] = t$. On peut également y vérifier l'isométrie : celle-ci transforme la variance d'une intégrale stochastique en l'intégrale ordinaire d'un moment d'ordre deux, ici $\int_0^1 \mathbb{E}[W_s^2]\,ds = \int_0^1 s\,ds = \tfrac12$ en $t = 1$, ce que confirme l'expression explicite : $W_1^2$ est le carré d'une variable suivant la loi normale centrée réduite, de variance $2$, d'où $\textrm{Var}\big(\tfrac12(W_1^2 - 1)\big) = \tfrac14 \cdot 2 = \tfrac12$.

<!--en:a9432953-->
D'autres points d'évaluation engendrent d'autres intégrales. Le choix du point milieu, ou la moyenne des sommes à gauche et à droite, définit l'*intégrale de Stratonovich* :cite:`Stratonovich.1966`. Elle obéit à la règle ordinaire de dérivation des fonctions composées, comme le suggère la moyenne $\tfrac12 W_t^2$ ci-dessus, mais renonce à la moyenne nulle, car son intégrande aperçoit la moitié de l'accroissement à venir. Cet ouvrage adopte la convention d'Itô pour deux raisons : la moyenne nulle simplifie le calcul des espérances, et le pas de simulation le plus simple, qui évalue les coefficients au début du pas, est une somme d'Itô (exercice :exref:`ex_mdl-sdes-ito-versus-stratonovich`).

<!--en:b9f07385-->
### Dérive, diffusion et solutions

<!--en:47ea1c17-->
Munis de cette intégrale, nous pouvons donner un sens précis au schéma général de processus direct de l':eqref:`eq_mdl-sde-template`. Une **équation différentielle stochastique** s'écrit

<!--en:5fbc76c3-->
et cette écriture différentielle est une abréviation pour l'équation intégrale

<!--en:7c7c35dc-->
somme d'une intégrale ordinaire et d'une intégrale d'Itô. Sur un petit pas de temps, les coefficients étant figés à leur valeur initiale, $\mathbb{E}[dX] = f\,dt$ et $\textrm{Var}(dX) = g^2\,dt$. La **dérive** $f$ représente donc la vitesse moyenne conditionnelle, tandis que le coefficient de **diffusion** $g$ fixe le taux $g^2$ auquel la variance est injectée. Pour $g \equiv 0$, on retrouve l'EDO de la :numref:`sec_mdl-odes-solvers`, et pour $f \equiv 0$ avec $g$ constant, le processus de bruit pur $X_t = X_0 + g\,W_t$ de la :numref:`fig_mdl-dyn-sde-paths`.

<!--en:c1903223-->
Qu'est-ce qu'une solution ? Pour une EDO, c'est une unique courbe. Ici, c'est une courbe pour chaque trajectoire brownienne. Si $f$ et $g$ sont lipschitziennes en $x$ et à croissance au plus linéaire, $|f(x, t)| + |g(x, t)| \le C(1 + |x|)$, et si $X_0$ est indépendant de $W$ avec $\mathbb{E}[X_0^2] < \infty$, alors l'état initial et la trajectoire brownienne déterminent de manière unique la trajectoire solution (:citet:`Oksendal.2003`, théorème 5.2.1). La démonstration est une version stochastique de l'itération de Picard de la :numref:`sec_mdl-ode-existence-uniqueness`, où l'isométrie d'Itô remplace la majoration intégrale. Tout l'aléa réside par conséquent dans $W$. Résoudre l'équation un grand nombre de fois depuis le même point de départ avec des réalisations indépendantes du bruit engendre un nuage de trajectoires semblable à ceux de la :numref:`fig_mdl-dyn-sde-paths`, et ce qui intéresse un modèle génératif est la loi de ce nuage à chaque instant.

<!--en:2c0938be-->
Une distinction jouera un rôle important lors de la simulation. Le bruit est dit **additif** si son amplitude ne dépend que du temps, $g = g(t)$, comme dans le modèle de l':eqref:`eq_mdl-sde-template` et dans toutes les EDS de modèles de diffusion de ce chapitre, dont notre exemple fil directeur. Il est dit **multiplicatif** si son amplitude dépend de l'état, $g = g(X, t)$, à l'image du cours d'une action dont les fluctuations sont proportionnelles à son niveau. Cette différence paraît anodine, mais elle détermine la précision avec laquelle une trajectoire simulée suit la trajectoire exacte (:numref:`sec_mdl-sde-strong-weak`).

<!--en:11c1a042-->
### Le lemme d'Itô

<!--en:b9dfa6b4-->
Pour mener des calculs avec une EDS, nous avons besoin de la règle de dérivation des fonctions composées : si $X$ est solution d'une EDS, à quelle équation satisfait une fonction $\phi(X_t, t)$ ? La règle ordinaire donnerait $d(W^2) = 2W\,dW$, ce que nous savons être faux puisque $\int_0^t 2W\,dW = W_t^2 - t$ d'après l':eqref:`eq_mdl-sde-wdw`. Il manque un terme.

<!--en:ab8ee5bc-->
Un seul pas de marche aléatoire montre d'où provient ce terme manquant, et quelle forme il prend pour d'autres fonctions. Prenons $\phi(x) = x^2$ et un pas $\pm\sqrt{\Delta t}$ à partir de $x$, chaque signe ayant probabilité $\tfrac12$. La moyenne de $\phi$ après ce pas vaut

<!--en:3a685135-->
puisque $\phi'' = 2$. Cette hausse provient du carré du pas, qui pour un lancer de pièce vaut systématiquement $\Delta t$, et que la règle de dérivation ordinaire néglige.

<!--en:7e430f27-->
Pour $x = 0.7$ et $\Delta t = 0.25$, le pas aboutit en $0.2$ ou en $1.2$, où $\phi$ vaut $0.04$ ou $1.44$. La moyenne $0.74$ dépasse $\phi(0.7) = 0.49$ de $0.25 = \Delta t$ (:numref:`fig_mdl-dyn-ito-jensen`). Une fonction convexe tire profit d'un bruit symétrique et, comme le carré d'un accroissement brownien est d'ordre $dt$, le gain par unité de temps, $\tfrac12\phi''$, ne s'annule pas à la limite.

<!--en:f140fa45-->
![La correction d'Itô vue comme écart de Jensen. Un pas de $\pm\sqrt{\Delta t}$ à partir de $x$ porte une fonction convexe $\phi$ à une moyenne supérieure à $\phi(x)$ de $\tfrac12\phi''(x)\,\Delta t$ ; ici $\phi=x^2$, $x=0.7$, $\Delta t=0.25$, et l'écart vaut $0.25$.](../img/mdl-dyn-ito-jensen.svg)

<!--en:0330b8ed-->
La formule générale découle du même calcul. Soit $X$ solution de $dX = f\,dt + g\,dW$ et soit $\phi(x, t)$ une fonction lisse. Une petite variation de $\phi$, développée jusqu'au second ordre puisque le premier ordre ne suffit plus, s'écrit

<!--en:02647c3f-->
Substituons $dX = f\,dt + g\,dW$ et développons $(dX)^2$ à l'aide de l':eqref:`eq_mdl-sde-ito-table` :

<!--en:e44c5aa2-->
Les termes de dérive pure et les termes croisés disparaissent, tandis que le terme de bruit subsiste au premier ordre. En regroupant les termes, on obtient la règle de dérivation composée du calcul stochastique. Comme ce raisonnement reste heuristique, nous énonçons le résultat sous forme de théorème admis.

<!--en:7e9636b5-->
**Théorème (lemme d'Itô).** *Soit $X$ solution de $dX = f\,dt + g\,dW$ sous les hypothèses de la sous-section précédente, et soit $\phi \in C^{1,2}$, une fois continûment dérivable par rapport au temps et deux fois par rapport à l'état. Alors $Y_t = \phi(X_t, t)$ vérifie*

<!--en:d515740c-->
C'est la formule de travail fondamentale du domaine : la règle de dérivation ordinaire, augmentée de la moitié de la dérivée seconde multipliée par le taux d'injection de variance. Le nouveau terme $\tfrac12 g^2 \phi_{xx}\,dt$ est appelé **correction d'Itô**. La démonstration rigoureuse doit contrôler les restes du développement de Taylor en moyenne quadratique (:citet:`Oksendal.2003`, chapitre 4), et elle requiert l'existence des deux dérivées par rapport à l'état : tel qu'énoncé, le lemme ne s'applique pas à une fonction présentant un point anguleux, telle que $\phi(x) = |x|$.

<!--en:9f2202fa-->
**Exemple 1 : $W^2$.** Prenons $X = W$ (soit $f = 0$ et $g = 1$) et $\phi(x) = x^2$. Le lemme donne $d(W^2) = 2W\,dW + dt$, faisant apparaître le terme $dt$ omis par la règle ordinaire. Sous forme intégrale, il vient $W_t^2 = \int_0^t 2W_s\,dW_s + t$, ce qui redonne l':eqref:`eq_mdl-sde-wdw`. Une seule ligne du lemme a remplacé l'argument par sommes télescopiques.

<!--en:4a7dcef9-->
On peut observer cette correction s'accumuler au fil du temps. Sur toute grille, l'écart entre $W_t^2$ et la somme à gauche approchant $\int_0^t 2W\,dW$ se télescope, $W_t^2 - \sum_{t_i < t} 2W_{t_i}\Delta W_i = \sum_{t_i < t} (\Delta W_i)^2$ : il coïncide donc avec la variation quadratique cumulée et doit longer la droite $t$. Réutilisons la trajectoire ayant servi aux sommes à gauche et à droite.

<!--en:65e79715-->
La courbe intitulée naïve représente l'intégrale d'Itô $\int_0^t 2W\,dW$, que la règle de dérivation ordinaire confondrait avec $W_t^2$. Elle s'affaisse sous $W_t^2$, et l'ajout de $t$ la ramène exactement dessus. Tout au long de la trajectoire, l'écart demeure généralement à moins de $0.1$ environ de $t$, puisque d'après la démonstration de l':eqref:`eq_mdl-sde-qv` son écart-type à l'instant $t$ vérifie $\sqrt{2t\,\Delta t} \le 0.045$ sur cette grille. En $t = 1$, cet écart retrouve la somme des carrés des accroissements affichée par la cellule précédente.

<!--en:af10d78e-->
**Exemple 2 : mouvement brownien géométrique.** L'EDS $dX = \mu X\,dt + \nu X\,dW$ avec $X_0 > 0$ modélise une grandeur croissant au taux moyen $\mu$ avec un bruit proportionnel à sa taille. C'est le modèle de Samuelson pour le cours d'une action :cite:`Samuelson.1965`, sur lequel repose la formule d'évaluation d'options de Black et Scholes :cite:`Black.Scholes.1973`. Son bruit est multiplicatif. Appliquons le lemme à $\phi(x) = \log x$, pour laquelle $\phi' = 1/x$, $\phi'' = -1/x^2$ et $g^2 = \nu^2 x^2$. Le logarithme n'étant lisse que pour $x > 0$, supposons provisoirement que $X$ demeure strictement positif :

<!--en:91a7fa37-->
L'expression obtenue est strictement positive, et le lemme d'Itô appliqué à cette fonction de $W_t$ et de $t$ confirme qu'elle résout bien l'équation, levant ainsi l'hypothèse provisoire. Le terme $-\tfrac12\nu^2$ correspond à la correction d'Itô lorsque $\phi'' < 0$ : une fonction concave pâtit d'un bruit symétrique. Le bruit abaisse donc le taux de croissance typique $\mu - \tfrac12\nu^2$ en dessous du taux de croissance moyen $\mu$, et l'exercice :exref:`ex_mdl-sdes-geometric-brownian-motion-correction` montre à quel point la moyenne et la médiane de $X_t$ s'écartent l'une de l'autre. Nous mesurerons les erreurs de simulation par rapport à cette solution exacte.

<!--en:02564ffd-->
En dimension quelconque, la structure est identique et nous admettons le résultat :cite:`Oksendal.2003`. Pour $d\mathbf{X} = \mathbf{f}\,dt + \mathbf{G}\,d\mathbf{W}$ avec $\mathbf{X} \in \mathbb{R}^d$, une matrice $\mathbf{G}$ et un mouvement brownien $\mathbf{W}$ dont les coordonnées sont des mouvements browniens scalaires indépendants, la table de multiplication s'écrit $dW_i\, dW_j = \delta_{ij}\,dt$, et toute fonction $\phi$ deux fois continûment dérivable vérifie

<!--en:c8cc6353-->
La correction pondère chaque dérivée seconde par le taux de covariance $\mathbf{G}\mathbf{G}^\top$ du bruit. Les EDS des modèles de diffusion de ce chapitre traitent toutes les coordonnées de la même manière, $\mathbf{G} = g(t)\,\mathbf{I}$, auquel cas la correction se réduit à $\tfrac12 g(t)^2 \sum_i \partial^2\phi/\partial x_i^2\; dt$, soit un multiple du laplacien de $\phi$. C'est sous cette forme que la section suivante utilisera le lemme.

<!--en:11c515af-->
## Le processus d'Ornstein-Uhlenbeck

<!--en:af719b6c-->
Notre exemple fil directeur reçoit maintenant son nom et sa solution explicite. Le processus d'Ornstein-Uhlenbeck (OU) :cite:`Uhlenbeck.Ornstein.1930` s'écrit

<!--en:780b2058-->
c'est-à-dire l'EDO d'amortissement $\dot{x} = -\theta x$ de la :numref:`sec_mdl-linear-odes-stability` à laquelle s'ajoute un bruit d'amplitude constante $g$. Ses auteurs l'introduisirent pour décrire la vitesse d'une particule heurtée par des molécules et freinée par la friction. La dérive rappelle les excursions vers zéro au taux $\theta$, tandis que le bruit ne cesse d'en engendrer de nouvelles (:numref:`fig_mdl-dyn-ou-mean-reversion`). La récurrence de l'introduction correspond à ce processus pour $\theta = 1$ et $g = \sqrt{2}$, avancé sur une grille de pas $h = 0.01$ en figeant la dérive sur chaque pas : une itération multiplie par $1 - \theta h = 0.99$ et ajoute un bruit d'écart-type $g\sqrt{h} = \sqrt{0.02}$.

<!--en:d507611c-->
![Retour à la moyenne. La dérive $-\theta x$ (flèches) attire chaque trajectoire vers $0$ au taux $\theta=1$ tandis qu'un bruit d'amplitude $g=\sqrt2$ entretient le mouvement ; les trajectoires issues de trois points de départ les oublient après quelques multiples de $1/\theta$, puis fluctuent dans la bande à deux écarts-types de la loi limite, $\pm2\sqrt{g^2/2\theta}=\pm2$ (étiquetée stationnaire). À droite : sa densité.](../img/mdl-dyn-ou-mean-reversion.svg)

<!--en:84154bbb-->
### Le noyau de transition

<!--en:78af57e3-->
Le processus OU compte parmi les rares EDS dont la loi soit connue sous forme fermée à tout instant, et c'est précisément pour cette raison que les modèles de diffusion s'appuient sur lui. La loi de $X_t$ sachant l'état initial $X_0 = x_0$, vue comme fonction de ce départ, s'appelle le *noyau de transition* (sans rapport avec les noyaux d'une convolution). Pour le processus OU, ce noyau est gaussien. De tous les résultats de cette section, c'est celui que la suite de l'ouvrage utilise le plus.

<!--en:64c36531-->
**Proposition (noyau de transition du processus OU).** *Pour le processus OU de l':eqref:`eq_mdl-sde-ou`,*

<!--en:93858840-->
**Démonstration.** Le facteur intégrant $e^{\theta t}$ résolvait l'équation d'amortissement forcée dans la :numref:`subsec_mdl-ode-driven-linear` (par la formule de variation des constantes), et il fonctionne tout aussi bien lorsque le forçage est un bruit. Appliquons le lemme d'Itô (:eqref:`eq_mdl-sde-ito-lemma`) à $\phi(x, t) = e^{\theta t} x$, pour laquelle $\phi_t = \theta e^{\theta t} x$, $\phi_x = e^{\theta t}$ et $\phi_{xx} = 0$, de sorte qu'il n'y a aucune correction d'Itô :

<!--en:3eb10e7a-->
La dérive s'annule ; en intégrant de $0$ à $t$ puis en multipliant par $e^{-\theta t}$, on obtient

<!--en:b8331baa-->
L'intégrale restante ayant un intégrande déterministe, elle est limite de sommes pondérées d'accroissements gaussiens indépendants et suit donc une loi gaussienne centrée (nous admettons que toute limite en moyenne quadratique de variables gaussiennes est gaussienne). L'isométrie d'Itô (:eqref:`eq_mdl-sde-ito-isometry`) donne immédiatement sa variance :

<!--en:e089bc74-->
La solution de l':eqref:`eq_mdl-sde-ou-solution` s'interprète comme une mémoire évanescente. L'état initial s'amortit au taux $\theta$, et une impulsion de bruit survenue à l'instant $s$ subsiste avec le poids $e^{-\theta(t-s)}$ : le bruit récent compte, le bruit ancien est oublié. Dans la récurrence discrète, une impulsion vieille de $k$ pas subsiste avec le poids $0.99^k \approx e^{-0.01k}$. Toutes les sections ultérieures, ainsi que la :numref:`sec_diffusion-gaussian-paths` dans le corps du livre, paramètrent ce noyau par deux coefficients, le facteur d'échelle de la moyenne et l'écart-type :

<!--en:c67668ee-->
Les données n'interviennent qu'à travers la moyenne $\alpha_t x_0$, et le bruit qu'à travers la variance $\sigma_t^2$. Pour notre exemple fil directeur ($\theta = 1$, $g = \sqrt{2}$, $\sigma_t^2 = 1 - e^{-2t}$) issu de $x_0 = 2$, le noyau vaut $\mathcal{N}(1.213,\, 0.795^2)$ en $t = 0.5$, $\mathcal{N}(0.736,\, 0.930^2)$ en $t = 1$ et $\mathcal{N}(0.037,\, 1.000^2)$ en $t = 4$. Comme le noyau est gaussien à chaque instant et pour tout point de départ, tout ce qui concerne l'état bruité sachant son départ est connu sous forme explicite, y compris le gradient de sa log-densité, $-(x-\alpha_t x_0)/\sigma_t^2$. Il s'avérera que la génération repose précisément sur ce gradient.

<!--en:923c6380-->
La récurrence n'étant qu'une discrétisation du processus, son nuage de points doit suivre le noyau de près sans nécessairement coïncider avec lui. Exécutons-la au moyen d'une simple boucle sur $10{,}000$ copies de $x_0 = 2$, enregistrons le nuage à cinq instants et affichons sa moyenne ainsi que son écart-type en regard de $2\alpha_t$ et $\sigma_t$, accompagnés de la fraction du nuage contenue dans l'intervalle $2\alpha_t \pm 2\sigma_t$.

<!--en:dc3d66c6-->
Les moyennes et les écarts-types s'accordent avec le noyau à deux ou trois erreurs-types près (environ $0.01$ pour une moyenne et $0.007$ pour un écart-type sur $10{,}000$ échantillons). Environ $95\%$ du nuage se trouve dans la bande à chaque instant, comme pour toute loi gaussienne. Le nuage parti de l'unique point $2$ s'élargit rapidement avant de cesser de s'étaler. À cette taille d'échantillon, l'erreur de discrétisation est imperceptible.

<!--en:59f58997-->
### La loi stationnaire

<!--en:ca240089-->
Un processus direct doit oublier son point de départ, et le noyau de l':eqref:`eq_mdl-sde-ou-kernel` montre que le processus OU remplit bien cette condition. Lorsque $t \to \infty$, la moyenne $x_0 e^{-\theta t}$ décroît vers zéro et la variance tend vers $g^2/(2\theta)$, d'où

<!--en:e218d924-->
C'est le point d'aboutissement commun à toutes les données qu'exigeait la :numref:`sec_mdl-why-randomness`. Cette limite est plus qu'une simple destination finale : un processus initialisé selon cette loi y demeure à tout instant, et une loi possédant cette propriété est dite *stationnaire*. Pour le vérifier, prenons $X_0 \sim \mathcal{N}(0, g^2/2\theta)$ indépendant de $W$. D'après l':eqref:`eq_mdl-sde-ou-solution`, $X_t$ est alors la somme de $X_0 e^{-\theta t}$ et d'une variable gaussienne indépendante de variance $\sigma_t^2$ ; c'est donc une variable gaussienne centrée de variance

<!--en:abf917f1-->
L'amortissement de l'état initial dissipe exactement autant de variance que le bruit en ajoute. Combien de temps cet oubli prend-il ? Son échelle de temps caractéristique est $1/\theta$, appelée *temps de relaxation*, au bout de quelques multiples duquel $e^{-\theta t}$ devient négligeable. Dans notre exemple fil directeur, $g^2/2\theta = 1$ et $1/\theta = 1$, de sorte que la loi stationnaire est $\mathcal{N}(0, 1)$, et dès $t = 4$ la moyenne est tombée de $2$ à $0.037$.

<!--en:05714b79-->
La récurrence discrète possède elle aussi sa propre loi stationnaire, légèrement différente. Un pas envoie une variance $v$ sur $(1 - \theta h)^2 v + g^2 h$. En partant de $v = 1$, un pas de notre exemple donne $0.9801 + 0.02 = 1.0001$, soit un peu plus de $1$, et le point fixe de cette application vaut

<!--en:c7caefea-->
La récurrence se stabilise donc un demi-pourcent au-dessus de la variance exacte $1$. Aucun nuage de $10{,}000$ points ne saurait révéler un demi-pourcent, mais le calcul à la main le met en évidence. C'est le premier indice d'une erreur de discrétisation, dont la :numref:`sec_mdl-sde-strong-weak` montrera qu'elle décroît proportionnellement à $h$.

<!--en:5aebc59f-->
### La normalisation à préservation de variance

<!--en:fbcfb4d3-->
La variance stationnaire $g^2/2\theta$ est un paramètre libre, que les modèles de diffusion fixent à $1$ en choisissant

<!--en:2b5e9e1b-->
C'est le choix adopté par notre exemple fil directeur. Avec lui, $\sigma_t^2 = 1 - \alpha_t^2$, de sorte qu'un seul coefficient suffit à décrire le noyau.

<!--en:d3cf7cdc-->
Jusqu'ici, le point de départ était un unique nombre $x_0$. Supposons maintenant qu'il s'agisse d'un tirage aléatoire $X_0$ issu des données. En loi, la solution de l':eqref:`eq_mdl-sde-ou-solution` s'écrit alors $X_t = \alpha_t X_0 + \sqrt{1 - \alpha_t^2}\,\epsilon$, où $\epsilon$ suit la loi normale centrée réduite indépendamment de $X_0$. La loi de ce $X_t$, qui correspond au noyau moyenné sur la distribution des données, est appelée la *marginale* à l'instant $t$. La plupart des articles la notent avec une autre convention : ils suivent le modèle probabiliste de diffusion par débruitage (DDPM) proposé par :citet:`ho2020denoising`, le modèle de diffusion à temps discret de la :numref:`sec_diffusion-gaussian-paths`, qui note $\bar{\alpha}_t$ notre quantité $\alpha_t^2 = e^{-2\theta t}$. Le corps de l'ouvrage adopte cette notation, et nous faisons de même :

<!--en:298e5a08-->
La marginale est un mélange pondéré des données et de bruit frais, avec des coefficients dont les carrés ont pour somme un. Supposons les données centrées et de variance unité. En prenant la variance de la somme de ces deux termes indépendants, il vient

<!--en:5752e78a-->
Voilà ce que signifie **à préservation de variance** (variance-preserving, VP). Pour des données de variance unité, la variance marginale vaut $1$ à chaque instant, et pas seulement à la limite. Le processus transfère progressivement la variance des données vers le bruit, une fraction $\bar{\alpha}_t$ étant encore portée par les données et une fraction $1 - \bar{\alpha}_t$ déjà remplacée par du bruit, sans modifier le total. L'appellation n'est exacte que pour des données de variance unité : pour des données de variance $s^2$, la variance marginale dérive de $s^2$ vers $1$ (exercice :exref:`ex_mdl-sdes-variance-preservation-exactly`), si bien que l'échelle des données compte. Des images ramenées dans $[-1, 1]$, comme dans la :numref:`sec_diffusion-denoising`, ont une variance inférieure à un, tandis que les modèles de diffusion latente remettent leurs variables latentes à l'échelle pour approcher une variance unité :cite:`Rombach.Blattmann.Lorenz.ea.2022`.

<!--en:ee8a9630-->
La variance est préservée, mais la forme de la distribution ne l'est pas. Prenons des données valant $\pm 1$ avec probabilité $\tfrac12$ chacune, comme un lancer de pièce. Leur moment d'ordre quatre vaut $1$, contre $3$ pour une loi normale centrée réduite, et au fil du processus il croît selon $\mathbb{E}[X_t^4] = 3 - 2\bar{\alpha}_t^2$, soit $2.264$ en $t = 0.25$ et $2.963$ en $t = 1$ dans notre exemple fil directeur (même exercice). Le lancer de pièce se métamorphose en courbe en cloche sans que sa variance ne bouge d'un iota.

<!--en:88cc19c8-->
Les modèles de diffusion font généralement varier ce taux au cours du temps. La **VP-SDE** de la diffusion fondée sur le score :cite:`song2021score`,

<!--en:f9c3b012-->
est un processus OU de taux dépendant du temps $\theta(t) = \beta(t)/2$ et d'amplitude de bruit $g(t)^2 = \beta(t)$ ; notre exemple fil directeur correspond au calendrier constant $\beta = 2$. Comme la relation $g^2 = 2\theta$ est maintenue à chaque instant, la variance demeure égale à $1$ tout au long du calendrier, et sa marginale est donnée par l':eqref:`eq_mdl-sde-vp-marginal` avec $\bar{\alpha}_t = e^{-\int_0^t \beta(s)\,ds}$ (l'exercice :exref:`ex_mdl-sdes-exact-vp-discretization` démontre que ses transitions sont exactement gaussiennes). C'est le chemin à préservation de variance de la :numref:`sec_diffusion-gaussian-paths`, autrement dit le processus direct qu'un modèle de diffusion apprend à inverser.

<!--en:3bce61f4-->
## Simulation

<!--en:46dcb863-->
### Le schéma d'Euler-Maruyama

<!--en:6a836bb8-->
La plupart des EDS n'admettant pas de solution sous forme fermée, il nous faut savoir les simuler. Notre récurrence montre déjà comment procéder. Pour simuler l':eqref:`eq_mdl-sde-general` sur une grille $t_n = n\,\Delta t$, nous figeons les coefficients sur chaque pas, exactement comme la méthode d'Euler explicite pour les EDO (:numref:`sec_mdl-euler-runge-kutta`), et ajoutons une impulsion gaussienne dont l'ampleur est dictée par la forme des accroissements de l':eqref:`eq_mdl-sde-increment`. La mise à jour d'**Euler-Maruyama** :cite:`Maruyama.1955` s'écrit

<!--en:e1ff17da-->
où $\hat{X}_n$ approche $X_{t_n}$ et $\hat X_0 = X_0$. L'impulsion varie comme $\sqrt{\Delta t}$, puisque tout autre exposant ferait disparaître ou exploser le bruit à la limite (:numref:`sec_mdl-wiener-process`), et pour $g = 0$ le schéma se réduit à Euler explicite.

<!--en:241ee22c-->
Pour le processus OU, le pas s'écrit

<!--en:c065d864-->
dont la seconde expression redonne notre exemple fil directeur pour $\Delta t = h = 0.01$, c'est-à-dire la récurrence que nous faisons tourner depuis le début.

<!--en:b8a9f24c-->
Pour ce processus particulier, nous aurions pu faire mieux. Lorsque $g^2 = 2\theta$, le noyau de l':eqref:`eq_mdl-sde-ou-kernel` sur un intervalle vaut $\mathcal{N}(e^{-\theta\Delta t}x, 1 - e^{-2\theta\Delta t})$, et échantillonner selon ce noyau revient à effectuer le pas direct de DDPM (:numref:`sec_diffusion-gaussian-paths`), $x_k = \sqrt{1 - \beta_k}\, x_{k-1} + \sqrt{\beta_k}\,\epsilon_k$ avec $\beta_k = 1 - e^{-2\theta\Delta t}$. Le pas de DDPM est par conséquent exact quelle que soit la taille du pas, et Euler-Maruyama en est l'approximation au premier ordre. Pour $\theta = 1$ et $\Delta t = 0.01$, le pas exact multiplie par $e^{-0.01} = 0.99005$ et ajoute un bruit de variance $\beta_k = 1 - e^{-0.02} = 0.0198$, contre $0.99$ et $0.02$. Il convient de ne pas confondre les deux quantités notées bêta : le $\beta_k$ discret représente la fraction de variance remplacée par du bruit au cours d'un pas ; il vaut approximativement $\beta(t)\,\Delta t$ pour le taux continu $\beta(t)$ de l':eqref:`eq_mdl-sde-vp-sde`, soit ici $0.0198$ contre $2 \cdot 0.01$. Disposer de pas exacts exige une équation linéaire (exercice :exref:`ex_mdl-sdes-exact-vp-discretization`). Une dérive générale ne possédant pas de loi de transition explicite, il faut alors s'en remettre au schéma approché.

<!--en:c19c3a1c-->
La fonction utilitaire ci-dessous implémente l':eqref:`eq_mdl-sde-em` pour tout un lot de trajectoires simultanément. Elle reçoit les accroissements $\Delta W$ en argument afin que deux simulations puissent être pilotées par le même bruit. Nous allons en avoir besoin immédiatement : dès que le bruit entre en jeu, la notion même d'« erreur » réclame une définition, et il en existe deux.

<!--en:bb80f981-->
### Convergence forte et convergence faible

<!--en:9cd8bc55-->
Une trajectoire simulée est aléatoire, tout comme la trajectoire exacte. Les deux définitions de l'erreur se distinguent par ce qu'elles comparent : les trajectoires ou les lois, c'est-à-dire précisément les deux types d'énoncés que l'expérience de l'enveloppe avait départagés.

<!--en:64820ec8-->
Soit $N = T/\Delta t$ le nombre de pas, de sorte que $\hat{X}_N$ approche $X_T$. Pilotons le schéma numérique et la solution exacte par les mêmes accroissements browniens. L'**erreur forte** $\mathbb{E}\,|\hat{X}_N - X_T|$ mesure le suivi trajectoire par trajectoire : la trajectoire simulée reste-t-elle proche de la trajectoire exacte engendrée par cette réalisation du bruit ? L'**erreur faible** $|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)|$, évaluée sur des fonctions tests lisses $\varphi$, mesure uniquement la fidélité de la loi obtenue à l'instant $T$. Un modèle génératif n'a besoin que de précision faible, puisqu'il n'utilise que les échantillons produits à l'instant final. La précision forte importe lorsque l'on couple des trajectoires à différentes résolutions, comme dans les méthodes de Monte-Carlo multiniveaux, qui calculent l'essentiel de leur estimation à partir de trajectoires grossières peu coûteuses et la corrigent à l'aide de quelques trajectoires fines plus onéreuses (exercice :exref:`ex_mdl-sdes-multilevel-monte-carlo`). La :numref:`fig_mdl-dyn-strong-weak` met ces deux notions en regard.

<!--en:5afb5655-->
![Convergence forte et convergence faible d'Euler-Maruyama sur l'exemple fil directeur issu de $X_0=2$ sur $[0,1]$. À gauche : une trajectoire grossière ($16$ pas, orange) comparée à une référence fine ($4096$ pas, bleu) pilotée par les mêmes accroissements browniens ; le bandeau inférieur agrandit leur écart aux instants de la grille grossière, que mesure l'erreur forte. À droite : les histogrammes finaux de $20{,}000$ trajectoires aux deux tailles de pas coïncident presque entre eux et avec la loi exacte (noir), bien qu'à $16$ pas la variance soit trop grande d'environ $4\%$.](../img/mdl-dyn-strong-weak.svg)

<!--en:af6c929a-->
Un schéma est dit d'ordre fort $p$ si son erreur forte est majorée par $C\,\Delta t^{p}$, et d'ordre faible $p$ de manière analogue. Les ordres de convergence d'Euler-Maruyama sont classiques.

<!--en:4e84df19-->
**Théorème (ordres de convergence d'Euler-Maruyama ; admis).** *Soient $f$, $g$ et $\varphi$ des fonctions lisses satisfaisant aux conditions de croissance et d'existence de moments sur $X_0$ précisées par :citet:`Kloeden.Platen.1992`.*

<!--en:29dc6d4b-->
1. *Euler-Maruyama est d'ordre fort $\tfrac12$ : $\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t^{1/2}$.*

<!--en:96f1c7f2-->
2. *Si le bruit est additif, $g = g(t)$, l'ordre fort s'élève à $1$ : $\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t$.*

<!--en:d6c24f09-->
3. *L'ordre faible vaut $1$, aussi bien pour un bruit additif que multiplicatif : $|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)| \le C\,\Delta t$.*

<!--en:ad330462-->
Un décompte des erreurs commises sur un seul pas éclaire ces exposants. Il ne constitue pas une démonstration : il additionne les erreurs locales comme si chacune restait figée là où elle a été commise, alors qu'une preuve rigoureuse doit également contrôler la manière dont la dynamique ultérieure propage une erreur précoce.

<!--en:a5f62fe5-->
Euler-Maruyama fige $g$ sur toute la durée du pas, alors que $g$ évolue avec la trajectoire. À un instant $s$ situé à l'intérieur du pas, la trajectoire s'est déplacée d'environ $g\,(W_s - W_{t_n})$, si bien que le coefficient de diffusion y vaut environ $g + g\,\partial_x g\,(W_s - W_{t_n})$. Le terme principal omis par le schéma est l'intégrale de ce second morceau par rapport à $dW$, donnée par l':eqref:`eq_mdl-sde-wdw` appliquée au mouvement brownien $W_s - W_{t_n}$ redémarrant en $t_n$ :

<!--en:d3e1ae72-->
Le schéma de Milstein réintroduit ce terme :cite:`Milstein.1975`. Son facteur aléatoire n'est autre que la règle des carrés observée pas par pas : l'égalité $(\Delta W)^2 = \Delta t$ est vraie en somme, mais s'écarte à chaque pas d'une quantité centrée de taille $\Delta t$. Les $N = T/\Delta t$ pas apportent des termes non corrélés de cette nature, qui s'accumulent à la manière d'une marche aléatoire en $\sqrt{N}\,\Delta t = \sqrt{T\,\Delta t}$. D'où l'ordre $\tfrac12$.

<!--en:f2f660d0-->
Lorsque le bruit est additif, $\partial_x g = 0$ fait disparaître ce terme. Les termes stochastiques suivants omis par le schéma sont de taille $\Delta t^{3/2}$ par pas et s'accumulent en $\sqrt{N}\,\Delta t^{3/2} = O(\Delta t)$, tout comme les restes déterministes en $N\,\Delta t^2 = O(\Delta t)$, portant ainsi l'ordre fort à $1$. Pour l'erreur faible, seules comptent les espérances : chaque terme stochastique omis étant centré, le biais commis sur un pas est d'ordre $\Delta t^2$, et $N$ pas produisent une erreur en $O(\Delta t)$, quelle que soit la nature du bruit.

<!--en:9d6d27ac-->
Mesurons ces deux ordres forts sur une même réalisation du bruit. Le mouvement brownien géométrique ($\mu = \nu = 1$, $X_0 = 1.5$) est comparé à sa solution exacte (:eqref:`eq_mdl-sde-gbm`), tandis que notre exemple fil directeur issu de $X_0 = 2$ est comparé à une trajectoire de référence calculée sur une grille de $4096$ pas, puisque l'intégrale stochastique figurant dans sa solution exacte (:eqref:`eq_mdl-sde-ou-solution`) ne pourrait elle-même être évaluée que sur une grille. Les accroissements grossiers sont obtenus en sommant des accroissements fins consécutifs, de sorte que toutes les résolutions observent exactement la même trajectoire brownienne.

<!--en:49423cff-->
Les pentes mesurées sont proches de $1$ pour le processus OU à bruit additif et proches de $\tfrac12$ pour le mouvement brownien géométrique à bruit multiplicatif, conformément aux deux ordres forts annoncés par le théorème. La hauteur différente des deux courbes tient simplement à l'échelle propre à chaque processus ; ce qui se compare, c'est leur vitesse de décroissance : diviser le pas par deux réduit de moitié l'erreur sur le processus OU et divise celle du mouvement brownien géométrique par environ $\sqrt{2}$.

<!--en:15edc738-->
Pour vérifier l'ordre faible, aucun échantillonnage n'est nécessaire. Appliqué au processus OU, Euler-Maruyama définit une récurrence linéaire gaussienne : si $\hat{X}_n$ est gaussien, $\hat{X}_{n+1}$ l'est aussi. La marginale simulée est donc gaussienne à chaque pas, de moyenne et de variance

<!--en:1c30aaeb-->
La moyenne est multipliée par $1 - \theta\Delta t$ à chaque pas, là où la solution exacte multiplie par $e^{-\theta\Delta t}$ ($0.900$ contre $0.905$ pour $\Delta t = 0.1$). La récurrence sur la variance somme une suite géométrique, $v_n = g^2\Delta t\,(1 - a^{2n})/(1 - a^2)$ avec $a = 1 - \theta\Delta t$ et $v_0 = 0$, dont la limite redonne le point fixe $v_\infty$ trouvé plus haut. Évaluer ces formules explicites en $T = 1$ à partir de $X_0 = 2$ pour six nombres de pas fournit l'erreur commise sur la loi simulée sans aucun bruit d'échantillonnage susceptible d'en brouiller la pente.

<!--en:bb422d4f-->
Avec $10$ pas, la loi simulée a pour moyenne $0.697$ et pour variance $0.925$, contre les valeurs exactes $0.736$ et $0.865$ (issues du noyau $\mathcal{N}(0.736,\, 0.930^2)$ calculé précédemment), et avec $320$ pas elle atteint $0.735$ et $0.866$. Les deux pentes ajustées valent $1.01$ : diviser le pas par deux divise par deux l'erreur sur la loi simulée, ce qui confirme l'ordre faible $1$.

<!--en:cf934efd-->
Le même calcul mené sur le mouvement brownien géométrique donne lui aussi un ordre faible égal à $1$ : un bruit multiplicatif coûte donc un demi-ordre sur les trajectoires, mais rien sur la loi. Pis encore, un schéma d'apparence plus précise peut converger vers la mauvaise équation : la méthode de Heun, qui moyenne le coefficient de bruit sur le pas, converge vers la solution au sens de Stratonovich plutôt que vers celle d'Itô (exercice :exref:`ex_mdl-sdes-ito-versus-stratonovich`).

<!--en:78628b03-->
La simulation produit des échantillons du processus direct, et le noyau de transition fournit sa loi à partir d'un unique point de départ. La génération exige davantage. Les données ne se réduisent pas à un point unique : la marginale $p_t$ des données bruitées est la moyenne du noyau sur tous les points de départ et, pour des données réelles connues seulement par des échantillons, elle n'admet aucune expression fermée. Or remonter le processus à rebours nécessitera le gradient de $\log p_t$, cette même quantité que nous savions écrire pour un départ fixé, alors que nous ne disposons même pas encore d'une équation gouvernant $p_t$.

<!--en:30ac03ff-->
## Résumé

<!--en:3b0da499-->
Un processus direct doit oublier son état initial, ce qu'aucun flot déterministe ne peut accomplir ; il est donc piloté par du bruit. Un bruit qui survit à la limite des petits pas est de taille $\sqrt{\Delta t}$, et la somme des carrés de ses accroissements égale le temps écoulé, $(dW)^2 = dt$. Une intégrale par rapport à $dW$ dépend par conséquent du point où son intégrande est évalué : le choix de l'extrémité gauche fait par Itô lui confère une espérance nulle ainsi que l'isométrie $\mathbb{E}[(\int H\,dW)^2] = \int \mathbb{E}[H^2]\,ds$. Pour la même raison, la règle de dérivation des fonctions composées s'enrichit du terme correctif $\tfrac12 g^2 \phi_{xx}\,dt$. Ces outils permettent de résoudre le processus d'Ornstein-Uhlenbeck $dX = -\theta X\,dt + g\,dW$ : conditionnellement à son départ $x_0$, il est gaussien à tout instant, de moyenne $x_0 e^{-\theta t}$ et de variance $\tfrac{g^2}{2\theta}(1 - e^{-2\theta t})$, et pour $g^2 = 2\theta$ il constitue le processus direct à préservation de variance des modèles de diffusion. Les équations dépourvues de forme fermée se simulent par le schéma d'Euler-Maruyama, composé d'un pas d'Euler augmenté d'une impulsion en $\sqrt{\Delta t}$, qui suit les trajectoires à l'ordre $1$ pour un bruit additif et à l'ordre $\tfrac12$ pour un bruit multiplicatif, tout en reproduisant les lois à l'ordre $1$ dans les deux cas.

<!--en:2294243a-->
## Exercices

<!--en:92f8c4cc-->
1. **Variation totale infinie.** La variation totale d'une trajectoire $x$ le long d'une
   subdivision $0 = t_0 < t_1 < \cdots < t_n = t$ est définie par
   $V_n = \sum_i |x(t_{i+1}) - x(t_i)|$. Les intégrales trajectorielles
   $\int H\,dx$, définies comme limites de sommes $\sum_i H(s_i)\,\Delta x_i$ pour des
   points d'évaluation arbitraires $s_i \in [t_i, t_{i+1}]$, existent pour toute fonction
   continue $H$ dès lors que $V_n$ reste bornée lorsque le pas de la subdivision tend vers zéro.
    1. Prenons $x = W$ et la subdivision uniforme de pas $\Delta t_i = t/n$.
       Calculez $\mathbb{E}[V_n]$ et $\textrm{Var}(V_n)$ en utilisant
       $\mathbb{E}|\xi| = \sqrt{2/\pi}$ pour $\xi \sim \mathcal{N}(0, 1)$, puis
       déduisez-en que $V_n \to \infty$ en probabilité lorsque $n \to \infty$.
    1. Soit $x$ une fonction continue vérifiant $V_n \le V$ pour toute subdivision. Montrez que
       $\max_i |\Delta x_i| \to 0$ lorsque le pas du maillage tend vers zéro, et déduisez-en
       $\sum_i (\Delta x_i)^2 \le \max_i |\Delta x_i| \cdot V \to 0$ : une telle
       trajectoire a une variation quadratique nulle. Pourquoi l':eqref:`eq_mdl-sde-qv`
       fournit-elle alors une seconde démonstration du fait que les trajectoires browniennes sont de variation totale
       non bornée ?
    1. Soit $x$ une fonction continue à variation totale bornée. Montrez que les
       sommes évaluées à gauche $\sum_i x(t_i)\,\Delta x_i$ et les sommes évaluées à droite
       $\sum_i x(t_{i+1})\,\Delta x_i$ convergent toutes deux vers
       $\tfrac12\left(x(t)^2 - x(0)^2\right)$. Comparez ce résultat aux deux limites obtenues
       pour $x = W$ dans la :numref:`sec_mdl-ito-integral`. Quelle étape de votre
       raisonnement tombe en défaut pour une trajectoire brownienne ?
   :exlabel:`ex_mdl-sdes-infinite-total-variation`

<!--en:009f2a64-->
1. [code] **Invariance d'échelle brownienne et temps de sortie.**
    1. Pour $c > 0$, posons $\tilde{W}_t = W_{ct}/\sqrt{c}$. Vérifiez les propriétés 1 à 4
       de la :numref:`sec_mdl-wiener-process` et concluez que $\tilde{W}$ est un
       mouvement brownien. Quelle propriété de la marche en $\pm\sqrt{\Delta t}$ ce résultat
       rend-il exacte ?
    1. Soit $\tau_a$ le premier instant où $|W_t|$ atteint un seuil $a > 0$. Utilisez (a)
       pour montrer que $\tau_a$ a même loi que $a^2 \tau_1$, de sorte que
       $\mathbb{E}[\tau_a] = a^2\, \mathbb{E}[\tau_1]$.
    1. En admettant $\mathbb{E}[\tau_1] = 1$ (ce qui découle de
       $\mathbb{E}[W_{\tau}^2] = \mathbb{E}[\tau]$, conséquence de
       l':eqref:`eq_mdl-sde-wdw` et de la nullité de l'espérance de l'intégrale d'Itô arrêtée en un
       temps d'arrêt), simulez $4{,}000$ marches à pas gaussiens de
       variance $\Delta t = 10^{-3}$ et estimez $\mathbb{E}[\tau_a]$ pour
       $a = 0.5, 1, 2$, en indiquant les erreurs-types de Monte-Carlo. Les estimations tendent
       à dépasser légèrement $a^2$, surtout pour $a$ petit. Expliquez le
       signe de ce biais à partir de la façon dont une marche discrète franchit un seuil, et précisez
       comment il varie en fonction de $a$ et de $\Delta t$.
    1. Dans l'expérience du texte, un peu plus de la moitié des trajectoires demeurent
       à l'intérieur de $\pm 2\sqrt{t}$ aux $500$ instants de la grille. Utilisez (a) pour montrer que
       cette fraction ne dépend que du nombre $n$ d'instants de la grille et non de
       la longueur de l'intervalle. Mesurez-la pour $n = 50$, $500$ et
       $5000$. De quel facteur diminue-t-elle chaque fois que $n$ est multiplié par dix, et
       qu'est-ce que cela indique quant à la limite $n \to \infty$ ?
   :exlabel:`ex_mdl-sdes-brownian-scaling-exit-times`

<!--en:4753adec-->
1. **Mouvement brownien géométrique et correction en $-\nu^2/2$.** Considérez
   l'équation $dX = \mu X\,dt + \nu X\,dW$ avec $X_0 > 0$ ainsi que sa solution donnée
   par l':eqref:`eq_mdl-sde-gbm`.
    1. À l'aide de l'identité $\mathbb{E}\big[e^{\lambda Z}\big] = e^{\lambda^2 v/2}$ pour
       $Z \sim \mathcal{N}(0, v)$, montrez que
       $\mathbb{E}[X_t] = X_0 e^{\mu t}$ et
       $\mathbb{E}[X_t^2] = X_0^2 e^{(2\mu + \nu^2) t}$. Déterminez la médiane
       de $X_t$.
    1. Prenons $\mu = 0.1$ et $\nu = 0.6$. Que deviennent la moyenne, la
       médiane et une trajectoire typique lorsque $t \to \infty$ ? Comment ces trois
       énoncés peuvent-ils être vrais simultanément ?
    1. Pour quelles valeurs de $\nu$, à $\mu > 0$ fixé, la médiane cesse-t-elle de croître ?
       Vérifiez cette condition pour les paramètres de (b) sur $100$ trajectoires
       simulées avec `euler_maruyama` jusqu'à $t = 20$ au pas $\Delta t = 10^{-2}$ :
       quelle fraction des trajectoires termine en dessous de $X_0$, et quelle fraction prédit
       la solution exacte de l':eqref:`eq_mdl-sde-gbm` ?

   *Adapté de Simo Särkkä et Arno Solin,
   [Applied Stochastic Differential Equations](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf),
   exercice 4.3.*
   :exlabel:`ex_mdl-sdes-geometric-brownian-motion-correction`

<!--en:2d0da9b6-->
1. [code] **Ordre fort et correction de Milstein.** Comme l'explique la
   :numref:`sec_mdl-sde-strong-weak`, le schéma d'Euler-Maruyama omet le
   terme de Milstein
   $\tfrac12 g\,\partial_x g\left((\Delta W)^2 - \Delta t\right)$, ce qui limite son
   ordre fort à $\tfrac12$ sauf lorsque ce terme s'annule.
    1. D'après l':eqref:`eq_mdl-sde-gbm`, $Y = \log X$ vérifie une EDS à
       bruit additif. Appliquez `euler_maruyama` à cette EDS avec les
       accroissements `dW_f` et les tailles de pas de l'expérience sur l'ordre
       fort, prenez l'exponentielle des valeurs finales et mesurez l'erreur forte par rapport à
       `gbm_exact`. Expliquez le résultat obtenu.
    1. Utilisez le lemme d'Itô pour montrer que, pour $dX = f(X)\,dt + g(X)\,dW$ avec
       $g > 0$, la variable $Y = \psi(X)$ telle que $\psi' = 1/g$ est soumise à un bruit
       additif d'amplitude unité, et déterminez sa dérive.
    1. Le schéma de Milstein :cite:`Milstein.1975` ajoute ce terme correctif au pas
       d'Euler-Maruyama :

       $$\hat X_{n+1} = \hat X_n + f\,\Delta t + g\,\Delta W_n + \tfrac12\, g\,\partial_x g\left((\Delta W_n)^2 - \Delta t\right),$$

       où $f$, $g$ et $\partial_x g$ sont évalués en $(\hat X_n, t_n)$.
       Implémentez ce schéma pour le mouvement brownien géométrique de l'expérience sur l'ordre
       fort, et mesurez sa pente d'ordre fort sur les mêmes accroissements
       et tailles de pas. De quel facteur réduit-il
       l'erreur forte pour $\Delta t = 2^{-8}$ ?
   :exlabel:`ex_mdl-sdes-milstein-correction`

<!--en:2450ea4a-->
1. **Préservation exacte de la variance.** Soit $X_t$ suivant
   l':eqref:`eq_mdl-sde-vp-marginal` pour des données centrées $X_0$.
    1. En supposant les données de variance unité, montrez que
       $\mathbb{E}[X_t^4] = 3 + \bar{\alpha}_t^2\left(\mathbb{E}[X_0^4] - 3\right)$.
       Spécialisez ce résultat à des données de Rademacher $X_0 = \pm 1$ pour retrouver la prédiction
       $3 - 2\bar{\alpha}_t^2$ du texte.
    1. L'excès d'aplatissement $\mathbb{E}[X^4]/\textrm{Var}(X)^2 - 3$ est
       nul pour toute loi gaussienne. À quelle vitesse en fonction de $t$ décroît-il pour
       $X_t$ ? Comparez ce taux à celui auquel l'espérance conditionnelle
       $\mathbb{E}[X_t \mid X_0]$ oublie les données.
    1. Supposons à présent que les données aient pour variance $s^2$. Calculez
       $\textrm{Var}(X_t)$. Pour $s = 2$ et $\theta = 1$, pendant combien de temps
       le processus doit-il évoluer avant que $\textrm{Var}(X_T)$ ne s'approche à moins de $1\%$ de
       la variance de la loi de référence $\mathcal{N}(0, 1)$ ?
   :exlabel:`ex_mdl-sdes-variance-preservation-exactly`

<!--en:84dcc604-->
1. [code] **Itô face à Stratonovich.** ● Les sommes évaluées aux extrémités gauche et droite
   pour $\int_0^t W\,dW$ ont pour somme $W_t^2$ sur toute subdivision
   (:numref:`sec_mdl-ito-integral`), de sorte que leur moyenne vaut
   $\tfrac12 W_t^2$. Les sommes de ce type définissent l'intégrale de Stratonovich
   :cite:`Stratonovich.1966`, qui obéit à la règle ordinaire de dérivation des fonctions composées.
    1. La méthode de Heun de la :numref:`sec_mdl-euler-runge-kutta` se transpose aux
       EDS si l'on traite le terme de bruit comme une seconde pente. Le prédicteur
       est le pas d'Euler-Maruyama
       $\tilde{X} = \hat X_n + f(\hat X_n)\,\Delta t + g(\hat X_n)\,\Delta W_n$,
       et le correcteur moyenne les deux coefficients :

       $$\hat X_{n+1} = \hat X_n + \tfrac12\left[f(\hat X_n) + f(\tilde{X})\right]\Delta t + \tfrac12\left[g(\hat X_n) + g(\tilde{X})\right]\Delta W_n.$$

       Implémentez ce schéma pour le mouvement brownien géométrique de l'expérience sur l'ordre
       fort, avec ses accroissements `dW_f` et ses tailles de pas. Comparez ses valeurs finales à la solution exacte d'Itô
       (:eqref:`eq_mdl-sde-gbm`) ainsi qu'à $X_0 \exp(\mu T + \nu W_T)$. Vers laquelle
       des deux le schéma converge-t-il ?
    1. Développez le terme de bruit du correcteur au premier ordre en
       $\tilde{X} - \hat X_n$, puis utilisez $(\Delta W_n)^2 \approx \Delta t$ pour
       montrer que le schéma se comporte comme Euler-Maruyama appliqué à une EDS d'Itô dotée
       d'une dérive modifiée. Déterminez cette dérive et vérifiez qu'elle explique la limite observée
       en (a).
    1. Pourquoi les deux conventions conduisent-elles à la même solution pour toute EDS de
       la forme de l':eqref:`eq_mdl-sde-template` ?
   :exlabel:`ex_mdl-sdes-ito-versus-stratonovich`

<!--en:f02d88d6-->
1. **Transitions exactes des EDS linéaires.** ● Considérez l'EDS linéaire
   $dX = -\theta(t) X\,dt + g(t)\,dW$, où $\theta$ et $g$ sont continues,
   et posez $\Theta(t) = \int_0^t \theta(u)\,du$.
    1. Appliquez le lemme d'Itô à $\phi(x, t) = e^{\Theta(t)} x$ et montrez que,
       sachant $X_s$, l'état $X_t$ à un instant ultérieur $t$ suit une loi gaussienne de moyenne
       $e^{-(\Theta(t) - \Theta(s))} X_s$ et de variance
       $\int_s^t e^{-2(\Theta(t) - \Theta(u))}\, g(u)^2\, du$.
    1. Spécialisez (a) à la VP-SDE de l':eqref:`eq_mdl-sde-vp-sde` et montrez qu'une
       transition de durée quelconque envoie tout état de variance unité sur un état
       de variance unité. Réciproquement, supposez pour l'EDS linéaire de (a) que
       $\textrm{Var}(X_t) = 1$ pour tout $t \ge 0$ dès que
       $\textrm{Var}(X_0) = 1$, et montrez que
       $g(t)^2 = 2\,\theta(t)$ à tout instant $t$.
    1. Considérez l'EDS semi-linéaire
       $dX = \left(-\theta X + q(X)\right)dt + g\,dW$ avec des constantes
       $\theta, g > 0$ et une fonction lisse $q$. Le pas d'Euler-Maruyama
       exponentiel maintient $q$ constant à la valeur $q(\hat X_n)$ sur un pas
       de durée $\Delta t$ et résout exactement l'EDS linéaire restante par
       la méthode de (a). Écrivez ce pas. Montrez qu'il coïncide avec le pas
       d'Euler-Maruyama (:eqref:`eq_mdl-sde-em`) au premier ordre en
       $\Delta t$ et qu'il est exact lorsque $q$ est constante. Pour
       $q \equiv 0$, Euler-Maruyama n'amortit la moyenne que si
       $\Delta t < 2/\theta$ (:numref:`sec_mdl-stiffness-implicit`). Qu'est-ce qui
       limite la taille de pas du schéma exponentiel ?
    1. Des pas exacts ont une erreur faible nulle quelle que soit la taille du pas. Quelle propriété
       de la dérive et de la diffusion de la VP-SDE les rend possibles ?
       L'échantillonneur génératif d'un modèle de diffusion simule,
       à rebours du temps, une EDS dont la dérive vaut
       $-\tfrac12\beta(t)\,x - \beta(t)\,\nabla \log p_t(x)$ : la dérive VP
       augmentée d'un multiple de $\nabla \log p_t$, le *score* de la marginale
       directe, qui est une fonction non linéaire de $x$ dès que les données ne sont pas gaussiennes.
       Pourquoi ses pas ne peuvent-ils pas être rendus exacts ? Les intégrateurs exponentiels pour
       échantillonneurs de diffusion :cite:`Zhang.Chen.2023` appliquent l'idée de (c) à
       l'équivalent déterministe de cet échantillonneur, une EDO dont la dérive comporte
       les deux mêmes termes avec un coefficient moitié devant le score
       (:numref:`sec_mdl-fokker-planck-probability-flow`). Quelle partie d'une
       telle dérive ce pas traite-t-il exactement, et quelle partie approche-t-il ?
   :exlabel:`ex_mdl-sdes-exact-vp-discretization`

<!--en:91a99091-->
1. [extended] **Monte-Carlo multiniveaux.** ●● Estimer
   $\mathbb{E}[\varphi(X_T)]$ par moyenne empirique sur des trajectoires d'Euler-Maruyama comporte deux
   sources d'erreur : le biais faible du schéma et le bruit d'échantillonnage.
   La méthode de Monte-Carlo multiniveaux :cite:`Giles.2008` réduit le coût de calcul en couplant
   des trajectoires à travers plusieurs tailles de pas, ce qui constitue l'une des applications de la précision forte mentionnées
   dans la :numref:`sec_mdl-sde-strong-weak`. Dans tout l'exercice, l'erreur forte en moyenne
   quadratique $\mathbb{E}\big[(\hat X_N - X_T)^2\big]^{1/2}$ présente les mêmes
   ordres de convergence que l'erreur forte étudiée dans cette section.
    1. La méthode de Monte-Carlo standard moyenne $\varphi(\hat X_N)$ sur $M$
       trajectoires indépendantes, pour un coût total de $MT/\Delta t$ pas. Supposons un biais
       faible $c_1\,\Delta t$ et une variance $v$ pour $\varphi(\hat X_N)$.
       Montrez qu'obtenir une erreur quadratique moyenne inférieure à $\varepsilon^2$ exige un nombre de pas d'ordre
       $\varepsilon^{-3}$ pour le choix optimal de $M$ et de $\Delta t$.
    1. Notons $P_l$ la valeur de $\varphi$ au point final d'Euler-Maruyama calculé avec le pas
       $h_l = T\,2^{-l}$, et écrivons
       $\mathbb{E}[P_L] = \mathbb{E}[P_0] + \sum_{l=1}^{L}\mathbb{E}[P_l - P_{l-1}]$.
       Chaque terme est estimé à l'aide de $M_l$ paires indépendantes dans lesquelles la trajectoire grossière
       utilise les sommes de paires consécutives d'accroissements fins, comme dans
       l'expérience sur l'ordre fort. Pour une fonction lipschitzienne $\varphi$, majorez
       $V_l = \textrm{Var}(P_l - P_{l-1})$ à l'aide de l'erreur forte en moyenne quadratique.
       Prenez $\varphi(x) = x$ et prédisez comment $V_l$ varie avec $h_l$
       pour le processus OU et pour le mouvement brownien géométrique de cette
       expérience, avec les mêmes paramètres. Mesurez $V_l$
       pour $l = 1, \ldots, 8$ avec `euler_maruyama`, puis ajustez les pentes sur
       les niveaux les plus fins.
    1. Minimisez le coût total $\sum_l M_l / h_l$ sous la contrainte
       $\sum_l V_l / M_l \le \varepsilon^2 / 2$ à l'aide d'un multiplicateur de Lagrange.
       Choisissez le niveau le plus fin $L$ de façon à maintenir le biais sous
       $\varepsilon / \sqrt{2}$. En supposant $V_l \propto h_l^{r}$, montrez que
       le coût est d'ordre $\varepsilon^{-2}$ pour $r = 2$ et d'ordre
       $\varepsilon^{-2} (\log \varepsilon)^2$ pour $r = 1$.
    1. Implémentez les deux estimateurs pour $\mathbb{E}[X_T] = X_0 e^{\mu T}$ sur le
       mouvement brownien géométrique de l'expérience d'ordre fort, avec les effectifs $M_l$ issus de
       (c) et vos variances mesurées $V_l$. Pour
       $\varepsilon \in \{0.2, 0.1, 0.05, 0.02\}$, relevez le nombre total de
       pas consommés par chaque estimateur et vérifiez son erreur sur quelques répétitions.
       Tracez $\varepsilon^2$ multiplié par le coût en fonction de $\varepsilon$. Recommencez en remplaçant
       Euler-Maruyama par le schéma de Milstein de l'exercice :exref:`ex_mdl-sdes-milstein-correction`c.
       Comme `euler_maruyama` conserve en mémoire l'intégralité de chaque trajectoire,
       simulez les grands effectifs $M_l$ par lots.
    1. Reprenez la mesure de (b) pour la fonction discontinue
       $\varphi(x) = \mathbf{1}(x > X_0)$. Pourquoi $V_l$ décroît-elle plus lentement,
       et quelle est la conséquence de cette décroissance plus lente sur le coût total ?
   :exlabel:`ex_mdl-sdes-multilevel-monte-carlo`

<!--en:620e008f-->
[Discussions](https://d2l.discourse.group/t/36838)

<!--en:20d5f936-->
Équations différentielles stochastiques, mouvement brownien et lemme d'Itô<br>**processus de Wiener · variation quadratique (dW)² = dt · intégrale et isométrie d'Itô · lemme d'Itô · Ornstein-Uhlenbeck**

<!--en:76824be1-->
::: {.slide title="Une récurrence qui transforme tout départ en N(0, 1)"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:667aadf1-->
Lancer 10 000 copies en $x_0 = 2$ et itérer $x_{k+1} = 0.99\,x_k + \sqrt{0.02}\,\xi_k$ avec $\xi_k \sim \mathcal{N}(0, 1)$ ($h = 0.01$, $t = kh$). Après 400 pas, toute trace de $x_0 = 2$ s'est fondue dans $\mathcal{N}(0, 1)$ :

<!--en:bea83f3a-->
**Pourquoi $\sqrt{h}$ plutôt que $h$ ?** Sur un pas $h = 0.01$, l'amortissement déterministe $0.99 = 1 - h$ modifie $x$ en $O(h)$, mais l'impulsion aléatoire $\sqrt{2h} = \sqrt{0.02} \approx 0.141$ est d'ordre $O(\sqrt{h})$. Son **carré** est en $O(h)$, ce qui met en défaut la règle de dérivation ordinaire.

<!--en:3372cbd5-->
::: {.slide title="Pourquoi un flot déterministe ne peut pas oublier son départ"}

<!--en:3933e91a-->
[Processus directs de bruitage]{.kicker}

<!--en:c2f4136f-->
Un modèle génératif de diffusion a besoin d'un processus direct qui envoie **toute** distribution de données $p_0 = p_{\text{data}}$ vers la même loi a priori maniable $p_T \approx \mathcal{N}(\mathbf{0}, \mathbf{I})$. Aucun flot d'EDO inversible $\Phi_T$ ne le permet (si $\Phi_T$ envoyait deux lois $p \ne q$ sur la même loi, appliquer $\Phi_T^{-1}$ imposerait $p = q$) :

<!--en:2fe0490c-->
- **Dérive seule ($\dot{x} = -x$) :** écrase $x_0 = \pm 2$ sur la masse ponctuelle $0$ ($\pm 0.0996$ en $t=3$), qui n'est pas gaussienne.

<!--en:aca2d67e-->
- **Bruit seul ($dX = \sqrt{2}\,dW$) :** étale chaque départ selon $\mathcal{N}(x_0, 2t)$ (**explosion de variance**) ; utilisable dès que $\sqrt{2t} \gg |x_0|$, mais sans loi limite stationnaire.

<!--en:75cd536e-->
- **Dérive et bruit ($dX = -X\,dt + \sqrt{2}\,dW$) :** la décroissance de la moyenne et l'injection de bruit s'équilibrent sur la loi stationnaire $\mathcal{N}(0, 1)$ ($\mathcal{N}(\pm 0.0996, 0.9975)$ dès $t = 3$).

<!--en:77479dd9-->
::: {.slide title="Des marches aléatoires à la loi d'échelle en √Δt"}

<!--en:3ba610f8-->
[Construction du mouvement brownien]{.kicker}

<!--en:0699e8e8-->
Sur $k = t/\Delta t$ pas indépendants de taille $\pm c(\Delta t)^a$, la variance totale à l'instant $t$ varie comme :

<!--en:9ade3d15-->
- **Exposant critique unique ($a = 1/2$) :** si $a > 1/2$, la variance s'annule lorsque $\Delta t \to 0$ ; si $a < 1/2$, elle explose vers $\infty$. Seuls les pas en $\pm\sqrt{\Delta t}$ subsistent à la limite $W_t \sim \mathcal{N}(0, t)$.

<!--en:b95d8fc4-->
::: {.slide title="Le processus de Wiener : axiomes, covariance et rugosité"}

<!--en:6c410b17-->
[Mouvement brownien]{.kicker}

<!--en:608ec6fc-->
La limite en temps continu $W_t$ (**mouvement brownien** ou **processus de Wiener**) est caractérisée par quatre axiomes : (1) $W_0 = 0$ ; (2) **accroissements indépendants** $W_t - W_s$ pour $s < t$ ; (3) **accroissements gaussiens** $W_t - W_s \sim \mathcal{N}(0, t - s)$ ; et (4) **trajectoires continues**.

<!--en:67d9d233-->
- **Recette exacte d'accroissement :** sur tout intervalle $\Delta t$,
  $$\Delta W = W_{t + \Delta t} - W_t = \sqrt{\Delta t}\,\xi, \quad \xi \sim \mathcal{N}(0, 1)$$

<!--en:df4454e4-->
- **Covariance à deux instants :** pour $s \le t$, écrire $W_t = W_s + (W_t - W_s)$ donne $\operatorname{Cov}(W_s, W_t) = \mathbb{E}[W_s^2] = \min(s, t)$.

<!--en:9548ed42-->
- **Trajectoires nulle part dérivables :** le taux d'accroissement diverge lorsque $\Delta t \to 0$ :
  $$\left|\frac{\Delta W}{\Delta t}\right| = \frac{|\xi|}{\sqrt{\Delta t}} \;\xrightarrow{\Delta t \to 0}\; \infty$$

<!--en:1766f82f-->
::: {.slide title="Marginales ponctuelles contre enveloppes trajectorielles"}

<!--en:06508599-->
[Simuler des trajectoires browniennes]{.kicker}

<!--en:547b7a4e-->
À tout instant fixé $t$, $W_t \sim \mathcal{N}(0, t)$ appartient à l'enveloppe à deux écarts-types $\pm 2\sqrt{t}$ avec une probabilité de $95.4\%$. Quelle fraction de $20{,}000$ trajectoires simulées reste dans $\pm 2\sqrt{t}$ simultanément à *tous* les instants de la grille sur $[0, 1]$ ?

<!--en:9d52a2d8-->
**Lois ponctuelles contre lois trajectorielles :** chaque instant d'observation supplémentaire offre à une trajectoire irrégulière une nouvelle occasion de franchir la frontière ($70\%$ restent dedans sur 50 instants, $54\%$ sur 500 instants et $0\%$ en temps continu, car une trajectoire brownienne franchit $\pm 2\sqrt{t}$ une infinité de fois près de $t = 0$).

<!--en:44b26d4d-->
::: {.slide title="Variation quadratique du mouvement brownien : (dW)² = dt"}

<!--en:8e75e3d7-->
[Fondement du calcul d'Itô]{.kicker}

<!--en:84603f1c-->
Subdiviser $[0, t]$ selon $0 = t_0 < t_1 < \cdots < t_n = t$ de pas maximal $h_{\max} = \max_i \Delta t_i$. Pour une trajectoire lisse $|x'(t)| \le M$, la somme des carrés des accroissements s'annule ($\sum_i (\Delta x_i)^2 \le M^2 h_{\max} t \to 0$). Pour le mouvement brownien, cette somme aléatoire converge vers la durée déterministe $t$ :

<!--en:f3c12dd2-->
- **Espérance égale au temps écoulé :** puisque $\Delta W_i \sim \mathcal{N}(0, \Delta t_i)$,
  $$\mathbb{E}[Q_n] = \sum_{i=0}^{n-1} \mathbb{E}\!\left[(\Delta W_i)^2\right] = \sum_{i=0}^{n-1} \Delta t_i = t$$

<!--en:b5d9b412-->
- **Variance s'annulant en $O(h_{\max})$ :** comme $\mathbb{E}[\xi^4] = 3$, on a $\operatorname{Var}((\Delta W_i)^2) = 2\Delta t_i^2$, d'où par indépendance :
  $$\mathbb{E}\!\left[(Q_n - t)^2\right] = \operatorname{Var}(Q_n) = 2\sum_{i=0}^{n-1} \Delta t_i^2 \le 2h_{\max}t \to 0$$

<!--en:2a0e94bf-->
::: {.slide title="Mesurer la variation quadratique sur une seule trajectoire"}

<!--en:1b718c47-->
[Vérification numérique]{.kicker}

<!--en:a71a297d-->
Observer une unique réalisation brownienne sur $[0, 1]$ à travers des sous-grilles allant de $n = 16$ à $2^{18}$ intervalles confirme que $\sum_{i=0}^{n-1} (\Delta W_i)^2 \to 1$ avec un écart-type $\sqrt{2/n}$, tandis que $\sum (\Delta \sin 2\pi t_i)^2 \approx 2\pi^2 / n \to 0$ :

<!--en:e561605a-->
**Table de multiplication d'Itô :** en calcul différentiel stochastique, le carré d'un accroissement brownien subsiste au premier ordre tandis que les produits d'ordre supérieur s'annulent :
$$(dW)^2 = dt, \qquad dW\,dt = 0, \qquad (dt)^2 = 0$$

<!--en:b3073999-->
::: {.slide title="Pourquoi les sommes de Riemann divergent sur les intégrales stochastiques"}

<!--en:c7e31ce8-->
[Le dilemme du point d'évaluation]{.kicker}

<!--en:e0b6d591-->
Pour une courbe lisse, les sommes de Riemann évaluées à gauche et à droite convergent vers la même intégrale. Pour $\int_0^t W_s\,dW_s$, leur différence est égale à la variation quadratique :

<!--en:7ce63e77-->
- **Deux limites distinctes :** comme la somme des approximations à gauche et à droite se télescope ($\sum_i (W_{t_{i+1}} + W_{t_i})\Delta W_i = \sum_i (W_{t_{i+1}}^2 - W_{t_i}^2) = W_t^2$), la somme à gauche converge vers $\frac{1}{2}(W_t^2 - t)$ tandis que la somme à droite converge vers $\frac{1}{2}(W_t^2 + t)$.

<!--en:9e130fd3-->
::: {.slide title="L'intégrale d'Itô et l'isométrie d'Itô"}

<!--en:70094b5f-->
[Intégration stochastique]{.kicker}

<!--en:7be09125-->
**L'intégrale d'Itô** évalue $H_s$ à **l'extrémité gauche** $t_i$, de sorte que $H_i$ est indépendant de l'impulsion future $\Delta W_i = W_{t_{i+1}} - W_{t_i}$ :

<!--en:d5d6278f-->
- **Martingale et isométrie d'Itô :** l'évaluation à gauche garantit une espérance nulle et élimine tous les termes croisés $i < j$ lorsqu'on élève la somme au carré.

<!--en:e7f2a5bb-->
::: {.slide title="Équations différentielles stochastiques d'Itô : dérive et bruit"}

<!--en:28e7d8c8-->
[Anatomie d'une EDS]{.kicker}

<!--en:0f1f3be9-->
Une **équation différentielle stochastique (EDS) d'Itô** associe un vecteur vitesse déterministe à une impulsion brownienne aléatoire :

<!--en:e380486b-->
- **Dérive $f(X, t)$ :** la vitesse moyenne conditionnelle sur un court intervalle, $\mathbb{E}[dX \mid X_t] = f(X_t, t)\,dt$.

<!--en:a8224196-->
- **Diffusion $g(X, t)$ :** l'amplitude du bruit fixant le taux local d'injection de variance, $\operatorname{Var}(dX \mid X_t) = g(X_t, t)^2\,dt$.

<!--en:980103ea-->
- **Bruit additif ou multiplicatif :**
  - **Bruit additif ($g = g(t)$) :** l'amplitude du bruit ne dépend que du temps (cas de tous les modèles de diffusion usuels).
  - **Bruit multiplicatif ($g = g(X, t)$) :** l'amplitude du bruit varie avec l'état (p. ex. le mouvement brownien géométrique $g(X) = \nu X$).

<!--en:e6c2b101-->
::: {.slide title="Pourquoi la règle de dérivation ordinaire échoue : l'écart de Jensen"}

<!--en:9f64ac72-->
[Intuition géométrique du lemme d'Itô]{.kicker}

<!--en:35527ae0-->
La règle de dérivation ordinaire prédit $d(W_t^2) = 2W_t\,dW_t$, dont l'intégrale vaut $\int_0^t 2W_s\,dW_s = W_t^2 - t$, omettant le terme $+t$. Un pas de marche à pile ou face explique pourquoi toute fonction courbée $\phi(x)$ subit une dérive déterministe sous l'effet d'un bruit symétrique :

<!--en:e15e7ce4-->
- **Impulsion symétrique sur une courbe convexe :** partant de $x$, un pas $\pm\sqrt{\Delta t}$ aboutit en $x + \sqrt{\Delta t}$ ou en $x - \sqrt{\Delta t}$ avec probabilité $\frac{1}{2}$ chacun.

<!--en:2a2e92a5-->
- **Écart de Jensen du second ordre :** pour $\phi(x) = x^2$ ($\phi''(x) = 2$), la valeur moyenne après le pas vaut :
  $$\frac{1}{2}\left[(x + \sqrt{\Delta t})^2 + (x - \sqrt{\Delta t})^2\right] = x^2 + \Delta t = \phi(x) + \frac{1}{2}\phi''(x)\,\Delta t$$

<!--en:52a12212-->
- **Taux non évanescent :** comme $(\Delta W)^2 \approx \Delta t$, le gain de courbure $+\frac{1}{2}\phi''(x)$ par unité de temps survit à la limite $\Delta t \to 0$.

<!--en:9075a0b2-->
::: {.slide title="Théorème : le lemme d'Itô (règle de dérivation stochastique)"}

<!--en:0fcbf466-->
[Théorème fondamental]{.kicker}

<!--en:2bd74413-->
Développer $\phi(X_t, t)$ au second ordre pour $dX = f\,dt + g\,dW$ et appliquer $(dX)^2 = g^2(dW)^2 = g^2\,dt$ conduit au **lemme d'Itô** :

<!--en:d4e551db-->
- **Forme multivariée isotrope ($\mathbb{R}^d$) :** $d\phi = (\partial_t\phi + \nabla\phi\cdot\mathbf{f} + \tfrac12 g(t)^2\Delta\phi)\,dt + g(t)\nabla\phi\cdot d\mathbf{W}_t$, où $\tfrac12 g^2\Delta\phi$ est la correction de courbure d'Itô.

<!--en:a3b5abee-->
::: {.slide title="Observer la correction d'Itô s'accumuler le long d'une trajectoire"}

<!--en:27b6be3c-->
[Vérification numérique du lemme d'Itô]{.kicker}

<!--en:c5557f79-->
Pour $X_t = W_t$ ($f = 0, g = 1$) et $\phi(x) = x^2$, le lemme d'Itô donne $d(W_t^2) = 2W_t\,dW_t + dt$, soit $W_t^2 - \int_0^t 2W_s\,dW_s = t$ de façon déterministe le long de chaque trajectoire :

<!--en:27a5bbd1-->
La courbe naïve $\int_0^t 2W_s\,dW_s$ issue de la règle ordinaire s'affaisse sous $W_t^2$ d'une quantité égale à la variation quadratique cumulée $\sum (\Delta W_i)^2 \approx t$ ; l'ajout de $+t$ rétablit l'accord trajectoire par trajectoire.

<!--en:084a3349-->
::: {.slide title="Application résolue : le mouvement brownien géométrique"}

<!--en:4c31277e-->
[Bruit multiplicatif et décalage concave de dérive]{.kicker}

<!--en:6d4cb371-->
L'EDS $dX_t = \mu X_t\,dt + \nu X_t\,dW_t$ ($X_0 > 0$) modélise une grandeur strictement positive dont l'amplitude de bruit $g(X) = \nu X$ est proportionnelle au niveau courant (**bruit multiplicatif**) :

<!--en:0f295729-->
- **Passage au logarithme par le lemme d'Itô :** appliquer le lemme d'Itô à $\phi(x) = \log x$, dont les dérivées sont $\phi'(x) = \frac{1}{x}$ et $\phi''(x) = -\frac{1}{x^2}$ :
  $$d\log X_t = \frac{1}{X_t}\,dX_t + \frac{1}{2}\left(-\frac{1}{X_t^2}\right)(\nu^2 X_t^2)\,dt = \left(\mu - \frac{1}{2}\nu^2\right)dt + \nu\,dW_t$$

<!--en:e7f05325-->
- **Solution exacte sous forme fermée :** intégrer de $0$ à $t$ puis prendre l'exponentielle donne :
  $$X_t = X_0 \exp\!\left(\left(\mu - \frac{1}{2}\nu^2\right)t + \nu W_t\right)$$

<!--en:ebbb50ab-->
- **Écart entre moyenne et médiane :** comme $\log x$ est strictement concave ($\phi'' < 0$), un bruit symétrique abaisse le taux de croissance médian à $\mu - \frac{1}{2}\nu^2$, alors même que l'espérance continue de croître au taux de dérive $\mathbb{E}[X_t] = X_0 e^{\mu t}$.

<!--en:06c17415-->
::: {.slide title="Le processus d'Ornstein-Uhlenbeck et le retour à la moyenne"}

<!--en:ef07149e-->
[Le processus de diffusion canonique]{.kicker}

<!--en:2be01088-->
Ajouter un bruit brownien d'amplitude constante $g\,dW$ à l'équation linéaire d'amortissement $\dot{x} = -\theta x$ ($\theta > 0$) engendre le **processus d'Ornstein-Uhlenbeck (OU)** :

<!--en:6b36e8a2-->
- **Solution exacte par facteur intégrant :** appliquer le lemme d'Itô à $\phi(x, t) = e^{\theta t}x$. Comme $\phi$ est linéaire en $x$ ($\phi_{xx} = 0$), la correction d'Itô est **nulle** :
  $$d\!\left(e^{\theta t}X_t\right) = \theta e^{\theta t}X_t\,dt + e^{\theta t}(-\theta X_t\,dt + g\,dW_t) = g\,e^{\theta t}\,dW_t$$

<!--en:aa0aed6c-->
- **Intégrale à mémoire évanescente :** l'intégration de $0$ à $t$ donne :
  $$X_t = X_0\,e^{-\theta t} + g\int_0^t e^{-\theta(t-s)}\,dW_s$$

<!--en:7e194dd6-->
::: {.slide title="Noyau gaussien explicite du processus OU et loi stationnaire"}

<!--en:5d61fcfa-->
[Noyau de transition]{.kicker}

<!--en:08ad679a-->
Comme l'intégrande $e^{-\theta(t-s)}$ est déterministe, $\int_0^t e^{-\theta(t-s)}\,dW_s$ est une variable aléatoire gaussienne de moyenne $0$ et dont la variance est fournie directement par **l'isométrie d'Itô** :

<!--en:ff48566c-->
**Proposition (noyau de transition OU) :** sachant $X_0 = x_0$, l'état à tout instant $t > 0$ est exactement gaussien :
$$X_t \mid X_0 = x_0 \;\sim\; \mathcal{N}\!\left(\alpha_t x_0,\; \sigma_t^2\right), \qquad \alpha_t = e^{-\theta t}, \qquad \sigma_t^2 = \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right)$$

<!--en:fba642dd-->
- **Loi stationnaire ($t \to \infty$) :** après quelques multiples du temps de relaxation $1/\theta$, la moyenne $x_0 e^{-\theta t} \to 0$ et la variance sature à $\sigma_\infty^2 = \frac{g^2}{2\theta}$, de sorte que $X_t \to \mathcal{N}\!\left(0, \frac{g^2}{2\theta}\right)$ depuis tout état initial $x_0$.

<!--en:1aa97064-->
::: {.slide title="Normalisation à préservation de variance et VP-SDE"}

<!--en:af937992-->
[Fondement de DDPM]{.kicker}

<!--en:1243e560-->
Choisir $g^2 = 2\theta$ fixe la variance stationnaire à $\frac{g^2}{2\theta} = 1$ et relie directement la variance du bruit à l'amortissement du signal via $\sigma_t^2 = 1 - \alpha_t^2$. En notant $\bar{\alpha}_t = \alpha_t^2 = e^{-2\theta t}$ (notation de DDPM) :

<!--en:e949f841-->
- **Origine du nom « à préservation de variance » (VP) :** si la distribution des données $X_0$ est de moyenne $0$ et de variance unité $\operatorname{Var}(X_0) = 1$, alors à **tout** instant $t \ge 0$ :
  $$\operatorname{Var}(X_t) = \bar{\alpha}_t \operatorname{Var}(X_0) + (1 - \bar{\alpha}_t) = \bar{\alpha}_t + 1 - \bar{\alpha}_t = 1$$

<!--en:c61845c4-->
- **Remodelage de la distribution :** les moments d'ordre supérieur évoluent malgré tout vers une gaussienne ; pour des données de Rademacher $X_0 \in \{\pm 1\}$, le moment d'ordre quatre passe continûment de $\mathbb{E}[X_0^4] = 1$ à $\mathbb{E}[X_t^4] = 3 - 2\bar{\alpha}_t^2 \to 3$.

<!--en:34245be2-->
- **Calendrier dépendant du temps (VP-SDE) :** faire croître le taux $\beta(t) = 2\theta(t) = g(t)^2$ au fil du temps donne $dX = -\frac{1}{2}\beta(t)X\,dt + \sqrt{\beta(t)}\,dW$, dont la marginale vérifie $\bar{\alpha}_t = \exp\!\big(-\int_0^t \beta(s)\,ds\big)$.

<!--en:b3ec95de-->
::: {.slide title="Simuler des EDS : Euler-Maruyama face aux transitions exactes"}

<!--en:4ea66207-->
[Schémas numériques pour EDS]{.kicker}

<!--en:4e0b6dcb-->
**Euler-Maruyama** fige $f$ et $g$ au début de chaque pas $\Delta t$ et injecte une impulsion gaussienne en $\sqrt{\Delta t}$ :

<!--en:003b6f63-->
- **Processus OU exact face à Euler-Maruyama ($\theta = 1, g = \sqrt{2}, \Delta t = 0.01$) :** les pas exacts de DDPM emploient $a = e^{-\theta\Delta t}$ et $b = 1 - e^{-2\theta\Delta t}$ ($v_\infty = 1.000$), tandis que le facteur $1 - \theta\Delta t$ d'Euler-Maruyama gonfle la variance limite à $v_\infty = 1.005$ (biais de $+0.5\%$).

<!--en:7b14f5c0-->
::: {.slide title="Implémenter Euler-Maruyama par lots avec bruit partagé"}

<!--en:038c5778-->
[Simulateur d'EDS modulaire]{.kicker}

<!--en:32f3aee1-->
Passer explicitement les accroissements browniens `dW` en argument permet de piloter des grilles temporelles grossières et fines avec **exactement la même réalisation du bruit** lors de la mesure de la convergence forte :

<!--en:c476c19a-->
- **Correction d'ordre supérieur de Milstein ($p_{\text{strong}} = 1$) :** ajouter à la mise à jour d'Euler-Maruyama l'intégrale de diffusion intra-pas omise $\frac{1}{2}g(\hat{X}_n)\,\partial_x g(\hat{X}_n)\big((\Delta W_n)^2 - \Delta t\big)$ rétablit l'ordre fort $1$ même en présence de bruit multiplicatif.

<!--en:76ffcbdc-->
::: {.slide title="Erreur forte trajectorielle contre erreur faible en loi"}

<!--en:8ad08df4-->
[Deux notions de convergence]{.kicker}

<!--en:9a076ce0-->
Les solutions d'une EDS étant des variables aléatoires, la précision numérique peut s'évaluer soit par la proximité d'une trajectoire simulée avec la réalisation particulière associée à $W_t$, soit par la fidélité de l'histogramme final à l'instant $T$ vis-à-vis de la vraie loi marginale :

<!--en:2d512ff9-->
- **Erreur forte ($\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t^p$) :** couple les simulations grossière et fine avec **exactement la même trajectoire brownienne** $W_t$. Indispensable pour le Monte-Carlo multiniveaux.

<!--en:29ce00b0-->
- **Erreur faible ($|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)| \le C\,\Delta t^p$) :** compare les espérances ou histogrammes à l'instant $T$ sur des tirages de bruit indépendants. **Les échantillonneurs génératifs de diffusion ne requièrent que la convergence faible.**

<!--en:3e9a4d21-->
::: {.slide title="Ordre fort : bruit additif contre bruit multiplicatif"}

<!--en:10d0da67-->
[Convergence trajectorielle]{.kicker}

<!--en:022123aa-->
Pourquoi Euler-Maruyama atteint-il l'ordre fort $p = 1$ sur le processus OU à bruit additif, mais retombe-t-il à l'ordre fort $p = 1/2$ sur le mouvement brownien géométrique à bruit multiplicatif ($g(X) = \nu X$) ?

<!--en:3ed729ed-->
- **Le terme de Milstein omis :** figer $g(X)$ ignore sa variation intra-pas $g(X_s) - g(X_{t_n}) \approx g\,\partial_x g\,(W_s - W_{t_n})$, dont l'intégrale d'Itô sur $[t_n, t_{n+1}]$ vaut :
  $$g\,\partial_x g \int_{t_n}^{t_{n+1}} (W_s - W_{t_n})\,dW_s = \frac{1}{2}g\,\partial_x g\left((\Delta W_n)^2 - \Delta t\right)$$

<!--en:aadcfa03-->
- **Marche aléatoire des erreurs locales :** chaque pas omet une erreur centrée de taille $O(\Delta t)$ ; sommer $N = T/\Delta t$ erreurs indépendantes donne $\sqrt{N}\,\Delta t = O(\Delta t^{1/2})$, sauf si $\partial_x g = 0$ (bruit additif, où l'ordre fort est en $O(\Delta t)$).

<!--en:fd805158-->
::: {.slide title="Mesurer l'ordre faible 1 par récurrences exactes sur les moments"}

<!--en:d1b9c9ed-->
[Convergence en loi]{.kicker}

<!--en:7c641fb2-->
Chaque terme stochastique omis étant **centré**, le biais en loi commis sur un pas par Euler-Maruyama est en $O(\Delta t^2)$, ce qui s'accumule sur $N = T/\Delta t$ pas en un **ordre faible $1$** ($O(\Delta t)$), tant pour un bruit additif que multiplicatif :

<!--en:64908a6a-->
**Écueil Itô contre Stratonovich :** plaquer naïvement un solveur d'EDO d'ordre supérieur sur une EDS à bruit multiplicatif est trompeur ; appliquer le prédicteur-correcteur de Heun à $g(X)$ moyenne les extrémités gauche et droite et converge vers la solution de **Stratonovich** $X_0 e^{\mu T + \nu W_T}$ au lieu de la solution d'Itô $X_0 e^{(\mu - \nu^2/2)T + \nu W_T}$.

<!--en:1cc0de35-->
::: {.slide title="Vérification des acquis : calcul d'Itô et Ornstein-Uhlenbeck"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:f5ee458d-->
Résoudre ces trois problèmes de calcul stochastique :

<!--en:ecd2d85d-->
1. **Lemme d'Itô sur un cube :** pour un mouvement brownien standard $W_t$, calculer la différentielle stochastique $d(W_t^3)$ et déterminer $\mathbb{E}[W_t^3]$ ainsi que $\mathbb{E}[W_t^2]$.

<!--en:f106d5cc-->
2. **Variance stationnaire :** soit le processus OU $dX_t = -3X_t\,dt + \sqrt{3}\,dW_t$ issu de $X_0 = 5$. Quelle est sa loi limite lorsque $t \to \infty$ ?

<!--en:8e2ca0aa-->
3. **Ordre fort et ordre faible :** si l'on divise par quatre le pas de temps $\Delta t \to \Delta t / 4$ dans Euler-Maruyama sur une EDS à bruit multiplicatif, de quel facteur **l'erreur forte** diminue-t-elle, et de quel facteur **l'erreur faible** diminue-t-elle ?

<!--en:557b98b6-->
**Réponses :**

<!--en:5b4fbf91-->
1. Pour $\phi(x) = x^3$, on a $\phi' = 3x^2$ et $\phi'' = 6x$, d'où $d(W_t^3) = 3W_t^2\,dW_t + \frac{1}{2}(1)^2(6W_t)\,dt = 3W_t^2\,dW_t + 3W_t\,dt$. Par symétrie, $\mathbb{E}[W_t^3] = 0$, tandis que $d(W_t^2) = 2W_t\,dW_t + dt \implies \mathbb{E}[W_t^2] = t$.

<!--en:cce96e62-->
2. Avec $\theta = 3$ et $g^2 = 3$, la loi stationnaire est $\mathcal{N}\!\left(0, \frac{g^2}{2\theta}\right) = \mathcal{N}\!\left(0, \frac{1}{2}\right)$.

<!--en:22daccd1-->
3. L'erreur forte (d'ordre $1/2$) est divisée par $4^{1/2} = 2\times$ ; l'erreur faible (d'ordre $1$) est divisée par $4^1 = 4\times$.

<!--en:f2569b54-->
::: {.slide title="Résumé : mouvement brownien, calcul d'Itô et EDS"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:6b834c03-->
| Concept | Formule mathématique | Rôle en diffusion et modélisation stochastique |

<!--en:da492180-->
| **Accroissement brownien** | $\Delta W = W_{t+\Delta t} - W_t = \sqrt{\Delta t}\,\xi$, $\xi \sim \mathcal{N}(0, 1)$ | Unique échelle donnant une variance finie non nulle $\operatorname{Var}(W_t) = t$ |

<!--en:1fc2436a-->
| **Variation quadratique** | $\sum_i (\Delta W_i)^2 \to t$ dans $L^2$ $\iff (dW)^2 = dt$ | Fait survivre les termes de Taylor du second ordre à l'ordre $dt$ |

<!--en:6c90996a-->
| **Intégrale et isométrie d'Itô** | $\mathbb{E}\!\left[\int_0^t H_s\,dW_s\right] = 0$, $\mathbb{E}\!\left[\left(\int_0^t H_s\,dW_s\right)^2\right] = \int_0^t \mathbb{E}[H_s^2]\,ds$ | L'évaluation à gauche préserve la moyenne nulle et calcule les variances |

<!--en:99352bae-->
| **Lemme d'Itô** | $d\phi = (\phi_t + f\phi_x + \frac{1}{2}g^2\phi_{xx})\,dt + g\phi_x\,dW$ | Règle de dérivation stochastique ; engendre le laplacien $\frac{1}{2}g^2\Delta\phi$ dans $\mathbb{R}^d$ |

<!--en:29b4953e-->
| **Noyau OU / VP-SDE** | $X_t \mid X_0 \sim \mathcal{N}(\sqrt{\bar{\alpha}_t}X_0, (1-\bar{\alpha}_t)\mathbf{I})$ ($g^2 = 2\theta$) | Bruitage direct explicite vers $\mathcal{N}(\mathbf{0}, \mathbf{I})$ en un seul tirage gaussien |

<!--en:7d43962e-->
| **Euler-Maruyama** | $\hat{X}_{n+1} = \hat{X}_n + f\Delta t + g\sqrt{\Delta t}\,\xi_n$ | Ordre fort $1$ (additif) ou $1/2$ (multiplicatif) ; ordre faible $1$ |
