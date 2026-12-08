<!--en:ab23166c-->
# Pénalités de gradient et convergence

<!--en:a0dadcc0-->
Dans l'expérience sur Fashion-MNIST de la :numref:`sec_basic_gan`, ni la perte du discriminateur ni celle du générateur ne se sont stabilisées à leur valeur d'équilibre théorique. La descente de gradient alternée converge-t-elle lentement, ou peut-elle orbiter indéfiniment autour d'un équilibre sans jamais l'atteindre ? Les analyses de divergence en population menées de la :numref:`sec_basic_gan` à la :numref:`sec_gan_relativistic` caractérisent l'objectif minimax lorsque le critique occupe son optimum exact $D^\star$, mais en pratique les deux réseaux effectuent de petits pas de gradient simultanés ou alternés, chaque mise à jour déplaçant l'objectif de l'autre réseau.

<!--en:f7e90f73-->
Pour analyser directement la dynamique de l'entraînement par gradient, :citet:`Mescheder.Geiger.Nowozin.2018` ont introduit le *Dirac-GAN* : un problème minimal à deux paramètres composé d'une loi de données réduite à une masse ponctuelle, d'un générateur à masse ponctuelle et d'un critique linéaire. Même sur ce système à deux paramètres, la descente de gradient non régularisée échoue à converger, alors que pénaliser la norme au carré du gradient du critique par rapport à son entrée ($R_1$ et $R_2$) rend l'équilibre localement asymptotiquement stable. L'association de ces pénalités de gradient centrées en zéro et de l'objectif d'appariement relativiste de la :numref:`sec_gan_relativistic` aboutit à la recette R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` employée dans toute la suite de ce chapitre.

<!--en:e7fdb15b-->
## Le Dirac-GAN

<!--en:2ab44fb6-->
### Un système minimax à deux paramètres

<!--en:81aac297-->
Soit la loi des données une masse ponctuelle à l'origine, $p = \delta_0$, soit le générateur une masse ponctuelle placée en $\theta \in \mathbb{R}$, $q_\theta = \delta_\theta$ (de sorte que $q_\theta = p$ si et seulement si $\theta = 0$), et soit le critique une forme linéaire sans biais, $D_\psi(x) = \psi x$. Sous l'objectif symétrique à marge $V_\ell(D) = \mathbb{E}_{x \sim p}[\ell(D(x))] + \mathbb{E}_{x' \sim q}[\ell(-D(x'))]$ (:numref:`sec_gan_objectives`), les deux espérances se réduisent à des évaluations ponctuelles :

<!--en:46617fa8-->
Nous choisissons le gain logistique $\ell(t) = \log \sigma(t)$, qui vérifie $\ell'(t) = \sigma(-t) > 0$ et $\ell''(t) = -\sigma(t)\sigma(-t) < 0$, avec $\ell'(0) = \tfrac12$ et $\ell''(0) = -\tfrac14$.

<!--en:377554df-->
Pour tout $\theta \neq 0$, les supports de $p$ et de $q_\theta$ sont disjoints : maximiser $V(\theta, \psi)$ par rapport à $\psi$ envoie $\psi\theta \to -\infty$, ce qui donne la constante $\sup_\psi V(\theta, \psi) = \ell(0)$ pour tout $\theta \neq 0$ et fournit un gradient nul par rapport à $\theta$.

<!--en:c37801fd-->
### Oscillations non amorties en temps continu

<!--en:38583078-->
Au lieu de résoudre $\sup_\psi V(\theta, \psi)$, l'entraînement par gradient met à jour $\theta$ et $\psi$ de manière incrémentale à partir de leurs valeurs courantes. L'unique point stationnaire de l':eqref:`eq_gan_dirac_value` est l'équilibre $(\theta, \psi) = (0, 0)$. Sous le flot de gradient simultané en temps continu ($\dot\theta = -\partial_\theta V$, $\dot\psi = +\partial_\psi V$),

<!--en:7e7cf81a-->
Comme le vecteur vitesse $\mathbf{u}(\theta, \psi) = \ell'(-\psi\theta)\,(\psi, -\theta)$ est en tout point orthogonal au vecteur d'état $(\theta, \psi)$, le carré de la distance à l'origine est conservé :

<!--en:c1c55a43-->
Toute trajectoire est un cercle fermé de rayon constant autour de $(0, 0)$ pour toute fonction de gain $\ell$ strictement croissante : le paramètre $\theta$ du générateur oscille indéfiniment de part et d'autre de $0$ sans jamais converger.

<!--en:81fa7ba7-->
En linéarisant l':eqref:`eq_gan_dirac_flow` au voisinage de $(\theta, \psi) = (0, 0)$ (:numref:`subsec_mdl-ode-linearization`), nous obtenons la matrice jacobienne et ses valeurs propres :

<!--en:92dc98f3-->
Des valeurs propres purement imaginaires correspondent à un *centre* linéaire (le problème de point-selle bilinéaire $\min_\theta \max_\psi \theta\psi$, :citet:`Daskalakis.Ilyas.Syrgkanis.ea.2018`). Remarquons que le facteur scalaire $\ell'(-\psi\theta) = \sigma(D_\psi(\theta)) = w_{\textrm{sat}}$ multiplie simultanément les deux composantes et ne fait donc que moduler la vitesse angulaire le long du cercle.

<!--en:35fff7fe-->
### Spirales divergentes et cycles limites en temps discret

<!--en:7ca86f7c-->
En temps discret, la descente de gradient simultanée de pas $h > 0$ applique la mise à jour $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$. Comme $\mathbf{u}(\theta, \psi) \perp (\theta, \psi)$, le théorème de Pythagore donne :

<!--en:fa5b8075-->
Par conséquent, chaque pas discret simultané *accroît* strictement la distance à l'équilibre pour tout $h > 0$, faisant diverger les itérés en spirale vers l'extérieur (exercice :exref:`ex_convergence-discrete-simultaneous-update-dirac`).

<!--en:a8f0af25-->
Les mises à jour de gradient alternées (qui actualisent d'abord $\psi$, puis $\theta$ à l'aide de la nouvelle valeur de $\psi$) se comportent un peu mieux : au voisinage de $(0, 0)$, chaque demi-pas est un cisaillement linéaire préservant les aires, de sorte que la jacobienne composée est de déterminant $1$. Pour $h\,\ell'(0) \leq 2$, les deux valeurs propres se situent sur le cercle unité :cite:`Mescheder.Geiger.Nowozin.2018` : les itérés alternés orbitent donc dans une couronne bornée autour de l'origine sans converger (exercice :exref:`ex_convergence-alternating-updates`). Ni la perte non saturante du générateur (qui partage la même linéarisation $J$ à l'origine) ni la perte d'appariement relativiste ($\ell(D_\psi(0) - D_\psi(\theta)) = \ell(-\psi\theta)$, dont le champ de gradients est identique) ne modifient ces valeurs propres locales.

<!--en:b69554aa-->
## Pénalités de gradient centrées en zéro

<!--en:72d3a980-->
Pour rendre l'équilibre $(\theta, \psi) = (0, 0)$ localement asymptotiquement stable, nous devons déplacer les valeurs propres de la jacobienne depuis l'axe imaginaire vers le demi-plan gauche ouvert $\operatorname{Re}(\nu) < 0$. Comme le critique à l'équilibre doit être plat ($\nabla_x D^\star(x) = 0$ lorsque $q = p$), pénaliser la norme au carré du gradient du critique par rapport à l'entrée introduit un amortissement sur le critique sans déplacer l'équilibre $q = p$.

<!--en:35f868a2-->
:citet:`Mescheder.Geiger.Nowozin.2018` définissent les deux *pénalités de gradient centrées en zéro* $R_1$ (évaluée sur les données réelles $x \sim p$) et $R_2$ (évaluée sur les échantillons générés $x' \sim q$) :

<!--en:2892305e-->
avec un poids de pénalité $\gamma > 0$. Le critique maximise $V_\ell(D) - R_1 - R_2$, tandis que l'objectif du générateur demeure inchangé. En notant $m = (p + q)/2$, leur somme correspond à l'espérance de la norme au carré du gradient sous la loi mélange :

<!--en:6ad8898e-->
### Amortissement du Dirac-GAN

<!--en:2d68e6af-->
Pour le critique linéaire $D_\psi(x) = \psi x$, on a $\nabla_x D_\psi(x) = \psi$ partout, d'où $R_1 = R_2 = \tfrac{\gamma}{2}\psi^2$. Retrancher $\tfrac{\gamma}{2}\psi^2$ à l'objectif du critique ajoute un terme d'amortissement linéaire $-\gamma\psi$ à $\dot\psi$ (ou $-2\gamma\psi$ lorsque $R_1$ et $R_2$ sont toutes deux incluses) :

<!--en:c488a4cc-->
La jacobienne en $(0, 0)$ et ses valeurs propres deviennent alors :

<!--en:0dffd9df-->
Pour tout $\gamma > 0$, les deux valeurs propres ont une partie réelle strictement négative ($\operatorname{Re}(\nu_{1,2}) < 0$), de sorte que l'équilibre $(0, 0)$ est localement exponentiellement stable. Le polynôme caractéristique $\nu^2 + \gamma\nu + \ell'(0)^2 = 0$ est identique à celui d'un oscillateur harmonique amorti (:numref:`subsec_mdl-ode-linearization`) et présente trois régimes :

<!--en:af678754-->
1. *Régime sous-amorti* ($\gamma < 2\ell'(0)$) : valeurs propres complexes conjuguées de partie réelle $-\gamma/2$ ; les trajectoires convergent en spirale vers l'intérieur (y compris pour des pas d'Euler simultanés dès que $h < \gamma / \ell'(0)^2$, exercice :exref:`ex_convergence-discrete-simultaneous-update-dirac`).

<!--en:68937d32-->
2. *Régime critique* ($\gamma = 2\ell'(0)$, c'est-à-dire $\gamma = 1$ pour la perte logistique) : valeur propre réelle double $\nu = -\ell'(0)$, procurant la décroissance non oscillatoire la plus rapide.

<!--en:2cc32bd2-->
3. *Régime sur-amorti* ($\gamma > 2\ell'(0)$) : deux valeurs propres réelles strictement négatives, dont le mode lent $\nu \approx -\ell'(0)^2/\gamma$ décroît d'autant plus lentement que $\gamma$ augmente.

<!--en:8169131c-->
### Portraits de phase

<!--en:91ef77a5-->
Nous vérifions ces quatre régimes en intégrant l':eqref:`eq_gan_dirac_flow` à partir de $(\theta_0, \psi_0) = (1, 1)$ (rayon initial $\sqrt{2} \approx 1.41$) à l'aide de la méthode de Runge-Kutta d'ordre quatre (`rk4_step`), du schéma d'Euler explicite simultané (`euler_step`) et des mises à jour de gradient alternées (`alt_step`).

<!--en:95e99743-->
Toutes les trajectoires partent du point rouge, $(\theta, \psi) = (1, 1)$, situé à la distance $\sqrt 2 \approx 1.41$ de l'équilibre marqué par la croix noire. Le panneau de gauche représente le flot continu. Le panneau central illustre 300 pas simultanés et 2000 pas alternés de taille $h = 0.2$. Le panneau de droite montre 300 pas simultanés de même taille munis de la pénalité, à $\gamma = 0.3$ en régime sous-amorti et à la valeur critique $\gamma = 1$.

<!--en:f405f265-->
Les portraits de phase confirment les quatre prédictions : le flot continu (`RK4`) orbite sur le cercle de rayon $1.41$, les pas d'Euler simultanés divergent en spirale jusqu'au rayon $2.87$ au bout de 300 pas, les pas alternés restent confinés dans $[1.34, 1.42]$ et l'ajout de la pénalité centrée en zéro ramène directement les pas d'Euler simultanés vers l'origine ($6.5 \times 10^{-4}$ en régime sous-amorti à $\gamma = 0.3$, et $7 \times 10^{-12}$ en régime critique à $\gamma = 1$).

<!--en:76f9a98c-->
### Convergence locale pour des réseaux généraux et comparaison des pénalités

<!--en:ed725751-->
:citet:`Mescheder.Geiger.Nowozin.2018` ont étendu cette analyse de stabilité locale du Dirac-GAN à deux paramètres aux réseaux de neurones généraux : au voisinage d'un équilibre où le générateur représente la loi des données $p$ et où le critique est plat sur $\operatorname{supp}(p)$, les mises à jour de gradient simultanées et alternées munies de $R_1$ ou de $R_2$ (ainsi que d'une perte strictement concave vérifiant $\ell'(0) \neq 0, \ell''(0) < 0$) convergent exponentiellement vers la variété d'équilibre, pourvu que le critique dispose d'une capacité locale suffisante pour détecter les perturbations du premier ordre du générateur (:citet:`Huang.Gokaslan.Kuleshov.ea.2024` établissent un théorème local analogue pour l'objectif d'appariement relativiste).

<!--en:822c60b1-->
Cette analyse éclaire également deux choix de conception pratiques :

<!--en:48cc943c-->
- **Pénalités centrées en zéro ($R_1, R_2$) face aux pénalités centrées en un (WGAN-GP) :** WGAN-GP pénalise $(\|\nabla_x D\| - 1)^2$, forçant le critique à conserver une pente unitaire même lorsque $q = p$. Sur le Dirac-GAN à gain linéaire $\ell(t) = t$, la pénalité centrée en un empêche la convergence vers $\theta = 0$. Pour $\gamma \geq 2$, elle immobilise le générateur en $|\theta| = \gamma$, là où le gradient de Wasserstein équilibre exactement la pénalité ; pour des valeurs plus faibles de $\gamma$, le générateur dépasse ce point et oscille indéfiniment (exercice :exref:`ex_convergence-one-centered-dynamics`).

<!--en:83810c83-->
- **Emploi conjoint de $R_1$ et $R_2$ face à $R_1$ seule :** au voisinage de $q = p$, $R_1$ et $R_2$ sont équivalentes. Loin de l'équilibre, en revanche, $R_1$ ne pénalise la pente du critique qu'aux points de données réels $x \sim p$, laissant sa pente aux points générés $x' \sim q$ sans contrainte (par exemple, $D_c(x) = -cx^2$ a une pente nulle en $p = \delta_0$, de sorte que $R_1 = 0$, ce qui autorise $c \to \infty$ et fait exploser les gradients du générateur en $x' = 1$ ; exercice :exref:`ex_convergence-one-sided-penalty`). L'ajout de $R_2$ borne également le gradient du critique sur les échantillons générés.

<!--en:515a8d1f-->
## Effet des pénalités de gradient sur la fonction de valeur

<!--en:c04e957e-->
Comment les pénalités centrées en zéro $R_1 + R_2 = \gamma\,\mathbb{E}_m[\|\nabla_x D\|^2]$ modifient-elles la divergence que minimise le générateur au voisinage de l'équilibre ?

<!--en:a0a8be0a-->
### Approximation quadratique locale et décalage gaussien

<!--en:fcd9d021-->
Près de $q = p$, le critique optimal $D$ est de faible amplitude. En développant $\ell(t) \approx \ell(0) + \ell'(0)t - \tfrac12|\ell''(0)|t^2$ au second ordre en $D$ à l'intérieur de $V_\ell(D)$, nous obtenons :

<!--en:9622b18f-->
où $\langle p - q, D \rangle = \mathbb{E}_p[D] - \mathbb{E}_q[D]$. Considérons deux gaussiennes de variance unitaire $p = \mathcal{N}(0, 1)$ et $q = \mathcal{N}(\mu, 1)$ séparées par un petit décalage $\mu$, ainsi qu'un critique linéaire $D(x) = cx$. Au premier ordre en $\mu$, $\langle p - q, D \rangle = -c\mu$, $\int m\,D^2 \approx c^2$, et la pénalité vaut $\gamma\int m\,\|\nabla_x D\|^2 = \gamma c^2$. Maximiser la forme quadratique concave $-\ell'(0)\mu c - (|\ell''(0)| + \gamma)c^2$ par rapport à $c$ donne la pente optimale $c^\star = -\frac{\ell'(0)\mu}{2(|\ell''(0)| + \gamma)}$ et la valeur :

<!--en:5b4ac788-->
Ainsi, la pénalité réduit à la fois la pente du critique et la valeur locale d'un facteur $1 + 4\gamma$. En $\gamma = 0$, nous retrouvons $\mu^2/4 \approx 2\,\mathrm{JS}(p, q)$ ; pour $\gamma$ grand, la valeur évolue en $\mu^2/(16\gamma) = \tfrac{\ell'(0)^2}{4\gamma} W_2(p, q)^2$. Ci-dessous, nous confrontons cette approximation analytique à l'optimum pénalisé exact calculé par la méthode de Newton sur une grille 1D.

<!--en:704835f9-->
Pour de petits décalages ($\mu = 0.2$), la formule quadratique $\mu^2/(4 + 16\gamma)$ coïncide avec la solution numérique exacte à moins de 1 % près sur toute la plage de valeurs de $\gamma$.

<!--en:f850962c-->
### Norme de Sobolev duale et filtrage passe-bas

<!--en:5490029c-->
Pour des lois générales $p$ et $q$ proches de l'équilibre, une intégration par parties réécrit la pénalité de gradient sous la forme $\int m\,\|\nabla_x D\|^2 = \langle D, \mathcal{L}_m D \rangle$, où $\mathcal{L}_m D = -\nabla \cdot (m \nabla D)$ désigne le laplacien pondéré par $m$. La maximisation de l'approximation quadratique locale sur l'ensemble des fonctions $D$ fournit (exercice :exref:`ex_convergence-prove-eqref-eq-gan`) :

<!--en:ae769464-->
Lorsque $\gamma \to 0$, cette expression se réduit à $\tfrac{\ell'(0)^2}{4|\ell''(0)|} \int (p - q)^2/m \approx 2\,\mathrm{JS}(p, q)$. Lorsque $\gamma \to \infty$, elle tend vers un multiple du carré de la *norme de Sobolev duale* $\dot H^{-1}(m)$ :

<!--en:43a22a09-->
Dans les régions où $m$ est approximativement uniforme, $\mathcal{L}_m$ multiplie un mode de Fourier de nombre d'onde $\omega$ par $m\omega^2$, pondérant ce mode par $(|\ell''(0)| + \gamma\omega^2)^{-1}$ au lieu de $|\ell''(0)|^{-1}$. Ainsi, $R_1 + R_2$ agit comme un *filtre passe-bas* spatial sur $p - q$, d'échelle de longueur de coupure $\sqrt{\gamma / |\ell''(0)|}$ (soit $2\sqrt{\gamma}$ pour la perte logistique). Comme $\nabla_x D$ a la dimension de l'inverse d'une longueur, $\gamma$ est homogène au carré d'une longueur et varie avec la résolution et la norme des données. Notons en outre que $R_1 + R_2$ ne pénalise $\nabla_x D$ que sur le support de $m = (p+q)/2$ ; à travers l'espace vide séparant des supports disjoints, le gradient continue de reposer sur la régularité du réseau de neurones jouant le rôle de critique (exercice :exref:`ex_convergence-penalized-best-response`).

<!--en:4eb8ea01-->
## La recette R3GAN

<!--en:67f75286-->
R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` associe la perte d'appariement relativiste (`d2l.rpgan_loss_D` et `d2l.rpgan_loss_G`, introduites à la :numref:`sec_gan_relativistic`) aux deux pénalités de gradient centrées en zéro $R_1$ et $R_2$.

<!--en:1e671c9a-->
### Implémentation des pertes et des pénalités

<!--en:ce74f528-->
À titre de comparaison, nous enregistrons également `gan_loss_D` et `gan_loss_G`, qui implémentent la perte logistique classique du discriminateur et la perte non saturante du générateur de la :numref:`sec_basic_gan` avec la même signature `(critic, real, fake)`.

<!--en:afaabf95-->
La fonction de pénalité renvoie, pour chaque échantillon, la norme au carré du gradient par rapport à l'entrée sur chacun des deux lots, avant multiplication par le facteur $\gamma/2$. Elle dérive la *somme* des scores du critique par rapport au lot d'entrée : chaque score ne dépendant que de sa propre ligne, une seule passe arrière fournit le gradient d'entrée de chaque échantillon (la normalisation par lots, qui mélange les lignes, mettrait cette propriété en défaut). Le gradient d'entrée demeure dans le graphe de différenciation automatique afin que l'optimiseur puisse dériver la pénalité par rapport aux paramètres du critique. Les échantillons sont maintenus constants. Cette seconde dérivation fait qu'un pas de critique pénalisé coûte environ deux passes arrière.

<!--en:8699414f-->
`create_graph=True` conserve le graphe du gradient d'entrée en vue de la seconde dérivation, et `detach` fige les échantillons comme constantes.

<!--en:a6741bf1-->
`jax.grad` appliqué à la somme des scores fournit les gradients par rapport à l'entrée ; dériver la pénalité par rapport au critique imbrique un second calcul de gradient autour du premier, et `jax.lax.stop_gradient` fige les échantillons comme constantes.

<!--en:d053ca34-->
### Les pas d'entraînement

<!--en:589072f4-->
Une boucle d'entraînement alterne un pas de chaque joueur. `critic_step` effectue un pas d'optimiseur sur la perte du critique augmentée de $\gamma/2$ fois les deux pénalités, le lot généré étant maintenu fixe, et renvoie la perte ainsi que les moyennes sur le lot des normes au carré des gradients d'entrée sur les échantillons réels et générés ($R_1$ et $R_2$ avant le facteur $\gamma/2$), afin de pouvoir suivre la raideur du critique. `generator_step` effectue ensuite un pas sur la perte du générateur face au critique mis à jour. Les étiquettes optionnelles `y` servent au critique conditionnel de la :numref:`sec_gan_conditional`.

<!--en:240cf81a-->
Les fonctions de perte sont des arguments statiques des pas compilés, de sorte que chaque couple de pertes n'est compilé qu'une seule fois, tandis que $\gamma$ est tracé dynamiquement et peut varier sans recompilation.

<!--en:871700d8-->
### Couverture des modes sur une grille de 25 gaussiennes

<!--en:bf6d0766-->
Pour tester l'influence de $R_1 + R_2$ et du classement par paires sur la couverture des modes dans les réseaux de neurones, nous entraînons un générateur MLP à 3 couches (vecteur latent 64D, deux couches cachées de 256 unités ReLU) et un critique MLP leaky-ReLU à 3 couches sur une grille $5 \times 5$ de gaussiennes 2D (espacement $2.0$, écart-type $\sigma = 0.05$). Nous évaluons 10 000 échantillons générés selon quatre métriques :

<!--en:71d36f1a-->
1. *Modes couverts* : nombre de modes recevant au moins $1/5$ d'une part uniforme ($1/25$) des échantillons situés sur un mode.

<!--en:d8335a76-->
2. *Fraction sur les modes* : proportion d'échantillons situés à moins de $3\sigma = 0.15$ du centre de mode le plus proche ($98.9\%$ pour la vraie loi).

<!--en:a3a2a7d4-->
3. *Distance moyenne* au centre le plus proche ($\approx 0.06$ pour la vraie loi).

<!--en:3fa0bf75-->
4. *Raideur du critique* $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$ sur les échantillons générés.

<!--en:5a3e0c32-->
Pour évaluer les nuages de points générés par rapport aux centres `centers` de la grille, `mode_stats` rattache chaque échantillon au centre de mode le plus proche et renvoie le nombre de modes couverts, la proportion d'échantillons à moins de $3\sigma$ ainsi que la distance moyenne au centre le plus proche :

<!--en:e66879ba-->
`train_grid` alterne `critic_step` et `generator_step` pendant 10 000 pas (taille du lot 1024) avec Adam en posant $\beta_1 = 0$ (conformément à R3GAN, car un momentum du premier moment strictement positif dans un champ de vecteurs rotationnel peut réduire le domaine de stabilité) et une décroissance cosinus du taux d'apprentissage de $2 \times 10^{-3}$ à $2 \times 10^{-4}$.

<!--en:50f73ea8-->
Nous réalisons un plan factoriel $2 \times 2$ croisant les deux objectifs (objectif classique non saturant `NS` face à l'appariement `pairing`) avec $\gamma = 0$ (non pénalisé) et $\gamma = 1$ ($R_1 + R_2$), sur trois graines aléatoires par configuration, complété par une exécution sur-amortie à $\gamma = 10$.

<!--en:a4879047-->
Présentons sous forme de tableau les résultats de `mode_stats` sur les 10 000 échantillons générés de chaque exécution, accompagnés de la norme au carré finale du gradient du critique $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$ :

<!--en:0056605a-->
Le tracé de 3000 échantillons générés issus de la première exécution de chacune des quatre branches principales en regard des 25 centres de modes (`grid`) met directement en évidence la différence de couverture des modes :

<!--en:5ab7920e-->
Les résultats isolent le rôle respectif des pénalités de gradient et de la perte d'appariement :

<!--en:cd9d7eeb-->
- **Les pénalités de gradient assurent la couverture des modes :** sans pénalités ($\gamma = 0$), les gradients du critique demeurent abrupts ($\mathbb{E}_q\|\nabla_x D\|^2 \in [0.7, 17]$) et la couverture des modes est instable (retombant entre 12 et 25 modes selon la graine). Avec $R_1 + R_2$ en $\gamma = 1$, les gradients du critique sont amortis de trois ordres de grandeur ($\sim 10^{-3}$) et chaque exécution couvre la totalité des 25 modes, tant avec `NS` qu'avec `pairing`.

<!--en:93c0b679-->
- **Sur-amortissement pour $\gamma$ grand :** porter $\gamma$ à $10$ aplatit excessivement le critique ($\sim 10^{-4}$), ce qui ralentit la convergence au point que seuls 20 à 30 % des échantillons se trouvent à moins de $3\sigma$ d'un mode au bout de 10 000 pas.

<!--en:7b9081cb-->
Enfin, l'examen des trajectoires aux points de sauvegarde montre pourquoi une courbe de perte du critique apparemment calme doit être interprétée avec prudence :

<!--en:d6fa9238-->
Dans les exécutions pénalisées, la perte du critique stationne près de sa valeur d'équilibre ($2\log 2 \approx 1.39$ pour `NS`, $\log 2 \approx 0.69$ pour `pairing`) dès le tout premier point de sauvegarde, alors même que seuls 1 à 3 % des échantillons générés reposent sur un mode, car la pénalité de gradient maintient $D(x)$ proche de zéro partout. Une perte du critique à sa valeur d'équilibre signale un critique plat, et non nécessairement un générateur ayant convergé.

<!--en:30ac03ff-->
## Résumé

<!--en:f3db6f33-->
Sur le Dirac-GAN à deux paramètres ($p = \delta_0, q_\theta = \delta_\theta, D_\psi(x) = \psi x$), le flot de gradient en temps continu orbite sur des cercles de rayon constant, les pas discrets simultanés divergent en spirale vers l'extérieur et les pas discrets alternés demeurent piégés dans une couronne bornée. La soustraction des pénalités de gradient centrées en zéro $R_1 = \frac{\gamma}{2}\mathbb{E}_p[\|\nabla_x D(x)\|^2]$ et $R_2 = \frac{\gamma}{2}\mathbb{E}_q[\|\nabla_{x'} D(x')\|^2]$ déplace les valeurs propres de la jacobienne dans le demi-plan gauche ouvert ($\operatorname{Re}(\nu_{1,2}) < 0$) pour tout $\gamma > 0$, rendant l'équilibre localement exponentiellement stable. Au voisinage de l'équilibre, $R_1 + R_2$ agit comme un filtre passe-bas spatial sur $p - q$ d'échelle de longueur de coupure $2\sqrt{\gamma}$ sous la perte logistique, interpolant entre $2\,\mathrm{JS}(p, q)$ aux grandes échelles et le carré de la norme de Sobolev duale $\|p - q\|_{\dot H^{-1}(m)}^2$ aux échelles fines. Empiriquement, sur la grille de 25 gaussiennes, $R_1 + R_2$ en $\gamma = 1$ amortit la raideur du critique de trois ordres de grandeur et assure une couverture intégrale des modes tant sous l'objectif logistique classique que sous l'objectif d'appariement relativiste.

<!--en:2294243a-->
## Exercices

<!--en:6e8d31fd-->
1. [code] **Stabilité en temps discret du Dirac-GAN.** La descente de gradient simultanée de pas $h$ applique $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$.
    1. Montrez qu'en $\gamma = 0$, la jacobienne de la mise à jour discrète en $(0, 0)$ a pour valeurs propres $1 \pm i\,h\,\ell'(0)$, dont le module vaut $\sqrt{1 + h^2\ell'(0)^2} > 1$ pour tout $h > 0$.
    1. Pour $\gamma > 0$, les valeurs propres sont $1 + h\nu_{1,2}$, où $\nu_{1,2}$ sont données par l':eqref:`eq_gan_dirac_pen`. Montrez qu'en régime sous-amorti $\gamma < 2\ell'(0)$, la mise à jour discrète est localement stable ($|1 + h\nu_{1,2}| < 1$) si et seulement si $h < \gamma / \ell'(0)^2$.
    1. Vérifiez ce seuil en $\gamma = 0.3$ ($\ell'(0) = \tfrac12$, seuil $h = 1.2$) en exécutant `trajectory(euler_step, (0.1, 0.1), h, 3000, gamma=0.3)` pour $h = 1.1$ et $h = 1.3$.
   :exlabel:`ex_convergence-discrete-simultaneous-update-dirac`

<!--en:1e4201a7-->
1. **Meilleure réponse pénalisée sur le Dirac-GAN.** Considérez $V_\gamma(\theta) = \sup_\psi \{V(\theta, \psi) - \gamma\psi^2\}$ sur le Dirac-GAN muni de $\ell = \log \sigma$.
    1. Montrez que pour $\theta$ petit, la pente maximisante vérifie $\psi^\star \approx -\ell'(0)\theta / (2\gamma)$ et que $V_\gamma(\theta) = 2\ell(0) + \frac{\ell'(0)^2}{4\gamma}\theta^2 + O(\theta^4)$, conformément à l':eqref:`eq_gan_sobolev` avec $W_2(\delta_0, \delta_\theta) = |\theta|$.
    1. Faites maintenant parcourir à $D$ l'ensemble des fonctions différentiables pénalisées par $\gamma\int m\,\|\nabla_x D\|^2$. Montrez que pour des masses ponctuelles $p = \delta_0$ et $q_\theta = \delta_\theta$ ($\theta \neq 0$), $\sup_D \{V_\ell(D) - R_1 - R_2\} = 2\sup_t \ell(t)$ ne dépend pas de $\theta$. Pourquoi un critique réalisé par un réseau de neurones fini continue-t-il malgré tout à fournir un gradient non nul à travers l'intervalle vide ?
   :exlabel:`ex_convergence-penalized-best-response`

<!--en:38d187f2-->
1. **Pénaliser $R_1$ seule face à $R_1 + R_2$.** Soient $p = \delta_0$, $q = \delta_1$ et $\ell = \log \sigma$, et considérez la famille de critiques quadratiques $D_c(x) = -cx^2$ ($c \geq 0$).
    1. Évaluez $R_1$ et $R_2$ pour $D_c$, puis montrez que $V_\ell(D_c) - R_1$ est strictement croissante en fonction de $c$ et n'admet donc aucun maximiseur fini.
    1. Montrez que sous la perte non saturante du générateur $-\log \sigma(D_c(x'))$, l'amplitude du gradient du générateur en $x' = 1$ croît sans borne avec $c$, tandis que la soustraction de $R_1 + R_2$ conduit à un maximiseur fini $c^\star < 1/(8\gamma)$.
   :exlabel:`ex_convergence-one-sided-penalty`

<!--en:761818a1-->
1. [code] **Mises à jour alternées sur le Dirac-GAN.** ● Les mises à jour alternées appliquent $\psi_{k+1} = \psi_k + h\,u_\psi(\theta_k, \psi_k)$ suivi de $\theta_{k+1} = \theta_k + h\,u_\theta(\theta_k, \psi_{k+1})$.
    1. Linéarisez la mise à jour composée en $(0, 0)$ pour $\gamma = 0$ et montrez que sa jacobienne est de déterminant $1$, avec des valeurs propres situées sur le cercle unité si et seulement si $h\,\ell'(0) \leq 2$.
    1. Exécutez `trajectory(alt_step, (0.1, 0.1), h, 10**5)` en $\gamma = 0$ pour $h \in \{0.2, 1, 3, 5\}$, relevez les rayons minimal et maximal sur les $10^4$ derniers pas, puis comparez avec le cas $\gamma = 0.3$ en $h = 0.2$.
   :exlabel:`ex_convergence-alternating-updates`

<!--en:75285a96-->
1. [code] **Valeur quadratique locale et filtrage passe-bas.** ● Posez $\mathcal{A} = |\ell''(0)|\,m + \gamma\mathcal{L}_m$ avec $\mathcal{L}_m D = -\nabla \cdot (m \nabla D)$.
    1. Par intégration par parties, montrez que

       $$|\ell''(0)|\int m\,D^2 + \gamma\int m\,\|\nabla_x D\|^2 = \langle D, \mathcal{A}D \rangle$$

       et établissez l':eqref:`eq_gan_local_value` en maximisant le long des demi-droites $t D_0$ puis en appliquant l'inégalité de Cauchy–Schwarz.
    1. Soient $p = \mathcal{N}(0, 1)$ et $q(x) = p(x)(1 + 0.1\sin(\omega x))$. À l'aide de `penalized_value`, calculez le rapport entre la valeur pénalisée en $\gamma \in \{0.01, 0.1, 1\}$ et la valeur non pénalisée en $\gamma = 0$ pour $\omega \in \{0.5, 2, 8\}$, puis comparez-le au facteur d'atténuation de Fourier $(1 + 4\gamma\omega^2)^{-1}$ correspondant à $m$ uniforme.
   :exlabel:`ex_convergence-prove-eqref-eq-gan`

<!--en:92f68bc6-->
1. [code] **Dynamique sous pénalité centrée en un sur le Dirac-GAN.** ● Considérez le gain linéaire WGAN $\ell(t) = t$ ($\ell'(0) = 1$) muni de la pénalité centrée en un $\frac{\gamma}{2}(|\psi| - 1)^2$ retranchée à l'objectif du critique.
    1. Montrez que le champ de gradients simultané ne s'annule jamais pour $\psi \neq 0$, et déterminez les positions $\theta$ du générateur pour lesquelles ses limites à droite et à gauche lorsque $\psi \to 0^\pm$ s'annulent.
    1. Modifiez `dirac_field` afin d'utiliser la pénalité centrée en un et exécutez `trajectory` depuis $(1, 1)$ avec $h = 0.01$ pendant 40 000 pas pour $\gamma = 1$ et $\gamma = 3$, en vérifiant qu'en $\gamma = 3$ le générateur s'immobilise en $\theta = 3$.
   :exlabel:`ex_convergence-one-centered-dynamics`

<!--en:7602ff77-->
[Discussions](https://d2l.discourse.group/t/36811)

<!--en:dab7527a-->
Dynamique des jeux minimax et pénalités de gradient<br>**le Dirac-GAN · champs de vecteurs rotationnels · spirales divergentes et cycles limites · pénalités $R_1$ et $R_2$ centrées en zéro · filtrage de Sobolev dual · R3GAN**

<!--en:8f508d5d-->
::: {.slide title="Existence de l'équilibre contre convergence par gradient"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:4785a917-->
- **Optimum statique face à la dynamique couplée :** les sections §{num:sec_basic_gan} à §{num:sec_gan_relativistic} supposaient $D$ fixé en $D^\star$, mais en pratique les deux joueurs effectuent des pas de gradient incrémentaux qui déplacent mutuellement leur objectif.

<!--en:9ae46741-->
- **Contre-exemple minimal (Mescheder et al., 2018) :** même sur un jeu minimax à deux paramètres possédant un unique équilibre en $(0, 0)$, effectuer $300$ pas de gradient simultanés ($h = 0.2$) depuis $(1, 1)$ **double** la distance à $(0, 0)$, la faisant passer de $1.41$ à $2.87$.

<!--en:60893f85-->
- **Question clé :** comment les pénalités centrées en zéro ($R_1, R_2$) rendent-elles l'équilibre localement exponentiellement stable ?

<!--en:995a545c-->
::: {.slide title="Le Dirac-GAN : un système minimax à deux paramètres"}

<!--en:501c00ab-->
[Modèle analytique minimal]{.kicker}

<!--en:f42a6077-->
- **Deux paramètres scalaires (Mescheder et al., 2018) :** données réelles $p = \delta_0$, générateur $q_\theta = \delta_\theta$ ($q_\theta = p \iff \theta = 0$) et critique linéaire $D_\psi(x) = \psi x$.

<!--en:f22b439f-->
- **Meilleure réponse discontinue :** pour tout $\theta \neq 0$, maximiser par rapport à $\psi$ envoie $\psi\theta \to -\infty$, produisant une valeur constante $\sup_\psi V(\theta, \psi) = \ell(0)$ de pente nulle.

<!--en:e5cb70a9-->
::: {.slide title="Le flot de gradient en temps continu orbite sur des cercles"}

<!--en:0feff368-->
[Champ de vecteurs rotationnel]{.kicker}

<!--en:8ca68fe9-->
- **Conservation exacte du rayon :** comme la vitesse $\mathbf{u}(\theta, \psi) = \ell'(-\psi\theta)(\psi, -\theta)$ est orthogonale à $(\theta, \psi)$, on a $\frac{d}{dt}(\theta^2 + \psi^2) = 0$.

<!--en:045b52f0-->
- **Valeurs propres imaginaires de la jacobienne :** la linéarisation en $(0, 0)$ donne $J = \left(\begin{smallmatrix} 0 & \ell'(0) \\ -\ell'(0) & 0 \end{smallmatrix}\right)$ de valeurs propres $\nu_{1,2} = \pm i\,\ell'(0)$, soit un **centre** linéaire dont les trajectoires orbitent indéfiniment sur des cercles.

<!--en:4484cc5c-->
::: {.slide title="Temps discret : spirales divergentes contre couronnes limites"}

<!--en:4b0f8e8a-->
[Risques liés à la discrétisation]{.kicker}

<!--en:943ae092-->
- **Les pas d'Euler simultanés divergent en spirale pour tout $h > 0$ :** puisque $\mathbf{u} \perp (\theta, \psi)$, chaque pas accroît le rayon (les valeurs propres $1 \pm i\,h\,\ell'(0)$ sont de module $> 1$).

<!--en:8bbb9d5f-->
- **Les pas alternés préservent les aires :** composer les demi-pas en $\psi$ et en $\theta$ donne une matrice $2 \times 2$ de déterminant $\det = 1$, piégeant les itérés dans une couronne bornée sans converger.

<!--en:50792677-->
::: {.slide title="Portraits de phase du flot non pénalisé et pénalisé"}

<!--en:7c839ab5-->
[Intégration numérique]{.kicker}

<!--en:99917632-->
L'intégration du Dirac-GAN depuis $(\theta_0, \psi_0) = (1, 1)$ (rayon initial $\sqrt{2} \approx 1.41$) confirme les quatre régimes dynamiques :

<!--en:86493375-->
- **À gauche (`flow`) :** l'intégration RK4 continue orbite sur le cercle de rayon $1.41$.

<!--en:92f2c76a-->
- **Au milieu (`steps`, $h = 0.2$) :** $300$ pas simultanés divergent en spirale jusqu'au rayon $2.87$, tandis que $2{,}000$ pas alternés orbitent dans $[1.34, 1.42]$.

<!--en:c624dff0-->
- **À droite (`penalized`, $h = 0.2$) :** l'ajout d'une pénalité centrée en zéro sur le critique ramène directement les pas d'Euler simultanés vers $(0, 0)$ (atteignant un rayon de $6.5 \times 10^{-4}$ à $\gamma = 0.3$ et de $7 \times 10^{-12}$ à $\gamma = 1.0$).

<!--en:fee07822-->
::: {.slide title="Pénalités de gradient centrées en zéro (R₁ et R₂)"}

<!--en:409a615b-->
[Amortissement du critique]{.kicker}

<!--en:354c6a88-->
- **Pourquoi pénaliser les gradients par rapport à l'entrée ?** En $q = p$, le critique optimal du log-rapport $D^\star(x) = \log(p/q) = 0$ est **parfaitement plat** ($\nabla_x D^\star = \mathbf{0}$), si bien que pénaliser $\|\nabla_x D\|^2$ ne déplace pas l'équilibre $q = p$.

<!--en:954617e6-->
- **Pénalité combinée sur le mélange :** maximiser $V_\ell(D) - R_1 - R_2$ retranche $R_1 + R_2 = \gamma\,\mathbb{E}_{x \sim m}[\|\nabla_x D(x)\|^2]$.

<!--en:70845e5f-->
::: {.slide title="Valeurs propres et trois régimes d'amortissement"}

<!--en:7f8dad08-->
[Oscillateur harmonique amorti]{.kicker}

<!--en:4d678fa7-->
- **Stabilité locale exponentielle pour tout $\gamma > 0$ :** $\operatorname{Re}(\nu_{1,2}) < 0$ dans les trois régimes d'oscillateur (sous-amorti $0 < \gamma < 2\ell'(0)$, critique $\gamma = 2\ell'(0)$ et sur-amorti $\gamma > 2\ell'(0)$).

<!--en:8ced3575-->
- **Écueil du sur-amortissement ($\gamma \gg 1$) :** la valeur propre lente $\nu_{\textrm{slow}} \approx -\ell'(0)^2/\gamma \to 0$ ralentit la convergence du générateur lorsque $\gamma$ est excessivement grand.

<!--en:8d1e4504-->
::: {.slide title="Convergence locale des réseaux et choix de pénalité"}

<!--en:8ef87564-->
[Généralisation et règles de conception]{.kicker}

<!--en:1d878eae-->
- **Convergence locale exponentielle (Mescheder et al., 2018) :** au voisinage de $q_{\theta^\star} = p$, lorsque $D_{\psi^\star}$ est plat sur $\operatorname{supp}(p)$, les mises à jour simultanées et alternées avec $R_1$/$R_2$ convergent exponentiellement.

<!--en:cccd6a7a-->
- **Pénalité centrée en zéro ($R_1, R_2$) contre centrée en un (WGAN-GP) :** WGAN-GP impose une pente unitaire $\|\nabla_x D\| = 1$ même en $q = p$. Le Dirac-GAN n'atteint alors jamais l'origine : il s'immobilise en $|\theta| = \gamma$ pour $\gamma \geq 2$ et oscille pour des valeurs plus petites de $\gamma$.

<!--en:8103b8de-->
- **Pourquoi $R_1 + R_2$ surpasse $R_1$ seule :** loin de l'équilibre ($p = \delta_0, q = \delta_1$), un critique quadratique $D_c(x) = -cx^2$ vérifie $R_1 = 0$ en $x = 0$ et laisse $c \to \infty$ ; l'ajout de $R_2$ plafonne $c^\star < 1/(8\gamma)$.

<!--en:d901e143-->
::: {.slide title="Effet des pénalités sur la fonction de valeur locale"}

<!--en:fc6c1469-->
[Développement quadratique et décalage gaussien]{.kicker}

<!--en:11c219c6-->
Comment la soustraction de $R_1 + R_2 = \gamma\int m\,\|\nabla_x D\|^2$ modifie-t-elle la divergence au voisinage de l'équilibre ? Le développement $\ell(t) \approx \ell(0) + \ell'(0)t - \frac{1}{2}|\ell''(0)|t^2$ au second ordre en $D$ donne :

<!--en:29ea9840-->
- **Décalage gaussien 1D ($p = \mathcal{N}(0, 1)$, $q = \mathcal{N}(\mu, 1)$, critique linéaire $D(x) = cx$) :** pour $\mu$ petit, maximiser $-\ell'(0)\mu c - (|\ell''(0)| + \gamma)c^2$ sous la perte logistique ($\ell'(0) = \frac{1}{2}, |\ell''(0)| = \frac{1}{4}$) contracte d'un facteur $1 + 4\gamma$ à la fois la pente optimale et la valeur locale :
  $$c^\star = -\frac{\mu}{1 + 4\gamma}, \qquad V_\gamma(D^\star) - 2\ell(0) \approx \frac{\mu^2}{4 + 16\gamma}$$

<!--en:3ca8effe-->
::: {.slide title="Effet des pénalités sur la valeur locale (vérification)" layout="tall-output"}

<!--en:fc6c1469-2-->
[Développement quadratique et décalage gaussien]{.kicker}

<!--en:b26d963c-->
Résolution exacte du jeu pénalisé sur une grille (montée de Newton sur $D$) et comparaison avec la valeur locale $\mu^2/(4 + 16\gamma)$ ainsi qu'avec l'asymptotique à grand $\gamma$, $\mu^2/(16\gamma)$ :

<!--en:51723cc2-->
::: {.slide title="Norme de Sobolev duale et filtrage passe-bas spatial"}

<!--en:593d3556-->
[Interprétation multiéchelle]{.kicker}

<!--en:97b8be21-->
- **Interpolation entre JS et norme de Sobolev duale :** avec $\mathcal{L}_m D = -\nabla \cdot (m\nabla D)$, la valeur locale passe continûment de $2\,\mathrm{JS}(p, q)$ lorsque $\gamma \to 0$ à $\frac{\ell'(0)^2}{4\gamma}\|p - q\|_{\dot{H}^{-1}(m)}^2$ lorsque $\gamma \to \infty$.

<!--en:882511bf-->
- **Filtre passe-bas spatial :** atténue le nombre d'onde de Fourier $\omega$ d'un facteur $(|\ell''(0)| + \gamma\omega^2)^{-1}$ sous l'échelle de longueur de coupure $2\sqrt{\gamma}$ ($\gamma$ a la dimension d'une **longueur au carré**).

<!--en:d7a3e679-->
::: {.slide title="Implémenter des pénalités R₁ + R₂ différentiables"}

<!--en:ee7e92be-->
[Différenciation automatique d'ordre supérieur]{.kicker}

<!--en:068e79da-->
Comme le score $D(x_i)$ attribué à chaque échantillon ne dépend que de la ligne $x_i$ (dès lors que la normalisation par lots est omise), dériver la somme $\sum_i D(x_i)$ par rapport au lot d'entrée $x$ calcule le gradient d'entrée $\nabla_{x_i} D(x_i)$ de chaque échantillon en une seule passe arrière :

<!--en:725e9360-->
**Coût de calcul :** conserver le gradient d'entrée dans le graphe de différenciation automatique afin que l'optimiseur puisse dériver $\|\nabla_x D(x)\|^2$ par rapport aux paramètres du critique porte le coût de chaque mise à jour pénalisée du critique à environ **deux passes arrière**.

<!--en:d2f17ffe-->
::: {.slide title="Fonctions de pas du critique et du générateur R3GAN" layout="tight"}

<!--en:d05abed0-->
[Recette d'entraînement en code]{.kicker}

<!--en:192f1bc6-->
R3GAN (Huang et al., 2024) associe la perte d'appariement relativiste (`rpgan_loss_D`, `rpgan_loss_G`) à $R_1 + R_2$. `critic_step` met à jour `net_D` sur `loss_D + gamma / 2 * (r1 + r2).mean()` et renvoie les moyennes non pondérées de $R_1$ et $R_2$ sur le lot pour la journalisation :

<!--en:1faf0046-->
::: {.slide title="Fonctions de pas du critique et du générateur R3GAN (suite)" layout="tight"}

<!--en:d05abed0-2-->
[Recette d'entraînement en code]{.kicker}

<!--en:1db90cfe-->
`generator_step` effectue un pas d'optimisation sur la perte du générateur face au critique courant :

<!--en:043c6037-->
::: {.slide title="Banc d'essai de couverture : 25 gaussiennes sur grille 5×5"}

<!--en:5e7332f1-->
[Protocole expérimental]{.kicker}

<!--en:72c9740d-->
- **Grille gaussienne $5 \times 5$ (espacement $2.0, \sigma = 0.05$) :** générateur MLP ReLU à 3 couches ($64 \to 256 \to 256 \to 2$) et critique leaky-ReLU entraînés pendant $10{,}000$ pas avec Adam **$\beta_1 = 0, \beta_2 = 0.99$**.

<!--en:e5d93ca4-->
- **Plan factoriel $2 \times 2$ (3 graines par branche) :** croise l'objectif (`NS` contre `pairing`) avec la pénalité ($\gamma = 0$ contre $\gamma = 1$), plus un témoin sur-amorti à $\gamma = 10$.

<!--en:5302c065-->
- **Quatre métriques quantitatives :** modes couverts (sur $25$), fraction sur les modes (à moins de $3\sigma = 0.15$), distance moyenne au centre le plus proche et raideur du critique $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$.

<!--en:14467407-->
::: {.slide title="Résultats sur 25 gaussiennes : les pénalités assurent la couverture" layout="code"}

<!--en:c0b0d553-->
[Comparaison quantitative]{.kicker}

<!--en:b3c4d662-->
L'évaluation de $10{,}000$ échantillons au pas $10{,}000$ isole le rôle de chaque ingrédient :

<!--en:e89e817b-->
- **Les pénalités de gradient ($R_1 + R_2$ en $\gamma = 1$) assurent la couverture des modes :** sans pénalités ($\gamma = 0$), les gradients du critique restent abrupts ($\mathbb{E}_q\|\nabla_x D\|^2 \in [0.7, 17]$) et la couverture est aléatoire ($12\text{--}25$ modes). Avec $\gamma = 1$, la raideur du critique chute de trois ordres de grandeur ($\sim 10^{-3}$) et **chaque exécution couvre les $25$ modes**, tant sous `NS` que sous `pairing`.

<!--en:9c10ac9f-->
::: {.slide title="Visualisation de la couverture des modes et du sur-amortissement"}

<!--en:b71a2f41-->
[Répartitions spatiales]{.kicker}

<!--en:68eac498-->
- **Pénalisé face à non pénalisé :** les deux branches à $\gamma = 1$ (`NS + R1 + R2` et `pairing + R1 + R2`) peuplent la totalité des $25$ centres de la grille, tandis que les exécutions non pénalisées omettent des modes ou produisent des amas déséquilibrés.

<!--en:1293cab6-->
- **Pourquoi des filaments relient les modes voisins :** un générateur ReLU continu envoie l'espace latent gaussien connexe $\mathcal{N}(0, I_{64})$ sur une surface connexe, laissant de fins ponts entre modes.

<!--en:e165e485-->
- **Sur-amortissement ($\gamma = 10$) :** aplatir excessivement le critique ($\mathbb{E}_q\|\nabla_x D\|^2 \sim 10^{-4}$) ralentit la convergence, ne laissant que $20\text{--}30\%$ des échantillons à moins de $3\sigma$ d'un mode après $10{,}000$ pas.

<!--en:7797546c-->
::: {.slide title="Piège diagnostique : une perte calme ne garantit rien" layout="tall-output"}

<!--en:531426db-->
[Écueil de suivi]{.kicker}

<!--en:e6a19a5a-->
Comparer la fraction d'échantillons sur les modes à la perte du critique sur les $8$ points de sauvegarde (tous les $1{,}250$ pas) met en lumière un piège majeur de suivi :

<!--en:e67e6383-->
**Pourquoi une perte du critique à l'équilibre ne certifie pas la convergence :** dans chaque exécution pénalisée, la perte du critique se trouve exactement à sa valeur d'équilibre ($2\log 2 \approx 1.39$ pour `NS` ; $\log 2 \approx 0.69$ pour `pairing`) dès le premier point de sauvegarde au pas $1{,}250$, alors que seulement **$1\text{--}3\%$** des échantillons générés se situent sur un mode. Comme $R_1 + R_2$ force $D(x)$ à rester presque plat partout, une perte du critique à l'équilibre confirme uniquement que le critique est amorti, jamais que $q$ coïncide avec $p$.

<!--en:2df0d67b-->
::: {.slide title="Vérification des acquis : dynamique minimax et pénalités"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:5cfed2a1-->
Questions de compréhension sur la dynamique minimax rotationnelle et les pénalités de gradient centrées en zéro :

<!--en:c1fb0c56-->
1. **Seuil de stabilité d'Euler explicite :** sur le Dirac-GAN pénalisé à perte logistique ($\ell'(0) = \frac{1}{2}$), les valeurs propres de la jacobienne continue sont $\nu_{1,2} = -\frac{\gamma}{2} \pm i\sqrt{\ell'(0)^2 - \gamma^2/4}$ en régime sous-amorti $\gamma < 1$. Quel est le pas maximal $h$ pour lequel des pas d'Euler discrets simultanés convergent ($|1 + h\nu_{1,2}| < 1$), et quelle est sa valeur numérique en $\gamma = 0.3$ ?

<!--en:28d5853c-->
2. **Décalage gaussien pénalisé :** pour $p = \mathcal{N}(0, 1)$ et $q = \mathcal{N}(\mu, 1)$ avec un petit décalage $\mu = 0.2$ sous perte logistique, par quel facteur $\gamma = 1$ divise-t-il la pente optimale $c^\star$ du critique linéaire par rapport à $\gamma = 0$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:dc114740-->
1. Comme $\nu_1 \nu_2 = |\nu|^2 = \ell'(0)^2$ et $2\operatorname{Re}(\nu) = -\gamma$, on a $|1 + h\nu|^2 = 1 - h\gamma + h^2\ell'(0)^2 < 1$ $\iff$ $h < \frac{\gamma}{\ell'(0)^2} = \mathbf{4\gamma}$. En $\gamma = 0.3$, les pas d'Euler simultanés convergent pour **$h < 1.2$**.

<!--en:17ba2658-->
2. Puisque $c^\star = -\frac{\mu}{1 + 4\gamma}$, fixer $\gamma = 1$ divise à la fois la pente du critique et la valeur quadratique locale $\frac{\mu^2}{4 + 16\gamma}$ par un facteur $1 + 4(1) = \mathbf{5\times}$.

<!--en:3923d6bc-->
::: {.slide title="Vérification des acquis : dynamique minimax et pénalités (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:56978812-->
3. **Appariement sur le Dirac-GAN :** remplacer la perte logistique sur échantillon unique par la perte d'appariement relativiste $\ell(D_\psi(0) - D_\psi(\theta))$ modifie-t-il le champ de vecteurs du Dirac-GAN non pénalisé ?

<!--en:23db34b8-->
**Réponse :**

<!--en:4a9026d1-->
3. **Non.** Comme $D_\psi(0) = 0$, l'objectif d'appariement $\ell(D_\psi(0) - D_\psi(\theta)) = \ell(-\psi\theta)$ ne diffère de l'objectif sur échantillon unique $\ell(0) + \ell(-\psi\theta)$ que par la constante $\ell(0)$, produisant exactement le même champ de vecteurs rotationnel.

<!--en:4b595563-->
::: {.slide title="Résumé : dynamique, pénalités de gradient et R3GAN"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:25042699-->
| Régime dynamique / Mécanisme | Forme mathématique | Valeurs propres jacobiennes / Valeur | Comportement à l'entraînement et rôle pratique |

<!--en:fb30d42d-->
| **Flot Dirac-GAN non pénalisé** | $\dot{\theta} = \psi\ell'(-\psi\theta)$, $\dot{\psi} = -\theta\ell'(-\psi\theta)$ | $\nu_{1,2} = \pm i\,\ell'(0)$ (centre linéaire) | $\frac{d}{dt}(\theta^2 + \psi^2) = 0$ ; orbite sur des cercles de rayon constant |

<!--en:d94ca99e-->
| **Pas simultanés discrets** | $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$ | $1 \pm i\,h\,\ell'(0)$ ($|\lambda| = \sqrt{1 + h^2\ell'(0)^2} > 1$) | Diverge en spirale vers l'extérieur pour tout pas $h > 0$ |

<!--en:96136fd7-->
| **Pas alternés discrets** | Demi-pas critique $\to$ demi-pas générateur | $\det = 1$ ; sur le cercle unité si $h\ell'(0) \le 2$ | Cisaillements préservant les aires ; orbite dans une couronne bornée |

<!--en:3a4d613b-->
| **Pénalités centrées en zéro ($R_1, R_2$)** | $R_1 + R_2 = \gamma\,\mathbb{E}_m[\|\nabla_x D(x)\|^2]$ | $\nu_{1,2} = -\frac{\gamma}{2} \pm \sqrt{\frac{\gamma^2}{4} - \ell'(0)^2}$ ($\operatorname{Re} < 0$) | Convergence locale exponentielle pour tout $\gamma > 0$ |

<!--en:ca520296-->
| **Valeur locale pénalisée** | $\frac{\ell'(0)^2}{4}\langle p - q, (|\ell''(0)|m + \gamma\mathcal{L}_m)^{-1}(p - q)\rangle$ | Réduit le décalage gaussien d'un facteur $1 + 4\gamma$ | Filtre passe-bas sur $p - q$ sous l'échelle $2\sqrt{\gamma}$ ($\dot{H}^{-1}(m)$) |

<!--en:d5b411bc-->
| **Recette R3GAN** | $\operatorname{softplus}(D(x') - D(x)) + \frac{\gamma}{2}(R_1 + R_2)$ | Associée à Adam $\beta_1 = 0$ et sans BatchNorm | Amortit la raideur du critique $1000\times$ ; couvre les $25$ modes |
