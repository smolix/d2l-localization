<!--en:5e7faec5-->
# Probabilités et statistique

<!--en:45ce2983-->
L'apprentissage automatique consiste avant tout à raisonner en présence d'incertitude : prédire la probabilité qu'un patient subisse une crise cardiaque, juger si la mesure d'un capteur est anormale, ou déterminer si une baisse d'exactitude de $0.90$ ($230/256$ images de test) à $0.87$ sur le mini-lot suivant traduit un changement réel ou une simple fluctuation aléatoire d'échantillonnage.

<!--en:67be9aaf-->
L'expérience de pensée la plus limpide de la théorie des probabilités reste le lancer de pièce : si une pièce tombe sur pile ou face avec $56$ faces en $100$ lancers, devons-nous soupçonner qu'elle est biaisée ? Même une pièce équilibrée tombe rarement exactement $50$ fois sur face ; il faut donc se demander si un écart de $6$ faces dépasse ce que le hasard produit couramment. Les *probabilités* raisonnent dans le sens direct, d'un modèle connu (une pièce équilibrée) vers la vraisemblance des issues, tandis que la *statistique* raisonne en sens inverse, des données observées ($56$ faces sur $100$ lancers) vers l'inférence des propriétés du processus sous-jacent.

<!--en:64f8ff51-->
Dans cette section, nous simulons des lancers de pièce pour observer se déployer les fluctuations d'échantillonnage, introduisons les espaces d'échantillonnage, les événements, les variables aléatoires, les lois conjointes et l'indépendance, puis établissons l'*erreur type* $\sigma/\sqrt{n}$ à partir de l'espérance et de la variance afin de trancher la question de la pièce. Nous développons ensuite les probabilités conditionnelles et le théorème de Bayes sur un test de diagnostic médical en deux étapes.

<!--en:21d45b56-->
## Échantillonnage

<!--en:116bea33-->
### Simulation de lancers de pièce

<!--en:2b66d2b6-->
Pour une pièce *équilibrée*, la symétrie entre face et pile implique $P(\textrm{heads}) = 0.5$. Tirer des réalisations d'un processus aléatoire s'appelle *échantillonner* (sampling) : ci-dessous, nous simulons $100$ lancers d'abord en testant si des tirages uniformes sur $[0, 1)$ dépassent $0.5$, puis en utilisant l'échantillonneur *multinomial* de notre framework avec $n = 100$ et les probabilités $(0.5, 0.5)$ :

<!--en:633c48bd-->
Dans JAX, nous divisons une clé PRNG explicite initialisée à partir de `random` afin que chaque exécution produise de nouveaux effectifs.

<!--en:8885d18f-->
### Fréquences et probabilités

<!--en:ecd75a0b-->
Diviser les effectifs observés par $n$ fournit la *fréquence* empirique $\hat{p}$, un *estimateur* de la vraie probabilité $p = P(\textrm{heads}) = 0.5$. Répéter simultanément cinq fois l'expérience de 100 lancers produit une matrice $5 \times 2$ de fréquences empiriques qui fluctuent sensiblement autour de $0.5$ :

<!--en:433a88e9-->
Multiplier par cent la taille d'échantillon pour passer à $n = 10{,}000$ lancers réduit l'erreur d'échantillonnage typique d'un facteur $\sqrt{100} = 10$, rapprochant nettement les fréquences empiriques de face et de pile de $(0.5, 0.5)$ :

<!--en:6d42a65e-->
Suivre la fréquence cumulée après chaque lancer de $1$ à $10{,}000$ via `cumsum` illustre la *loi des grands nombres* (:numref:`sec_mdl-statistics`), qui garantit que $\hat{p} \to p$ lorsque $n \to \infty$ :

<!--en:bcf814a9-->
Pour savoir *à quelle vitesse* $\hat{p}$ se stabilise – et si $56/100$ est suspect –, formalisons maintenant les variables aléatoires et leur dispersion.

<!--en:60a76152-->
## Événements et variables aléatoires

<!--en:22e6763c-->
### Espaces d'échantillonnage et événements

<!--en:9ebdac3a-->
L'ensemble de toutes les issues possibles d'une expérience aléatoire est son *espace d'échantillonnage* (ou *univers*) $\mathcal{S}$ (pour un lancer de dé, $\mathcal{S} = \{1, 2, 3, 4, 5, 6\}$). Un *événement* est tout sous-ensemble $\mathcal{A} \subseteq \mathcal{S}$ (tel que « obtenir un nombre pair », $\mathcal{A} = \{2, 4, 6\}$, ou « obtenir au moins $5$ », $\mathcal{B} = \{5, 6\}$). Une fonction de *probabilité* $P$ associe un nombre réel à chaque événement $\mathcal{A} \subseteq \mathcal{S}$ en respectant les trois axiomes de Kolmogorov :cite:`Kolmogorov.1933` :

<!--en:e0616503-->
* **Positivité :** $P(\mathcal{A}) \geq 0$ ;

<!--en:f7cdeb8b-->
* **Normalisation :** $P(\mathcal{S}) = 1$ ;

<!--en:44515ed4-->
* **Additivité dénombrable :** pour des événements mutuellement exclusifs $\mathcal{A}_1, \mathcal{A}_2, \ldots$ ($\mathcal{A}_i \cap \mathcal{A}_j = \emptyset$ pour $i \neq j$), $P(\bigcup_i \mathcal{A}_i) = \sum_i P(\mathcal{A}_i)$.

<!--en:49a04015-->
De ces axiomes découlent la règle de l'événement complémentaire $P(\mathcal{A}') = 1 - P(\mathcal{A})$, $P(\emptyset) = 0$ ainsi que la formule du crible (inclusion-exclusion, :numref:`fig_prob_venn`) :

<!--en:11562f8e-->
![Deux événements $\mathcal{A}$ et $\mathcal{B}$ dans un espace d'échantillonnage $\mathcal{S}$. La somme $P(\mathcal{A}) + P(\mathcal{B})$ compte deux fois l'intersection $\mathcal{A} \cap \mathcal{B}$.](../img/probability-venn.svg)

<!--en:4198d9ae-->
### Variables aléatoires et distributions

<!--en:2aa73bd4-->
Une *variable aléatoire* $X$ associe des valeurs numériques aux issues de $\mathcal{S}$ (par exemple, le nombre de faces en $100$ lancers de pièce envoie $2^{100}$ suites sur $\{0, \ldots, 100\}$). Une variable aléatoire *discrète* attribue une masse de probabilité $P(X = v)$ à chaque valeur $v$ (sa *distribution* ou *loi* $P(X)$). Une variable aléatoire *continue* (comme la taille exacte d'une personne) est décrite à la place par une *densité de probabilité* $p(x)$ (:numref:`fig_prob_density`), où la probabilité de tomber dans $[a, b]$ est l'aire sous la courbe de densité, $P(a \leq X \leq b) = \int_a^b p(x)\,dx$ (:numref:`sec_mdl-random_variables`).

<!--en:8b29ebbd-->
![Une variable aléatoire discrète place des masses de probabilité sur des valeurs individuelles (à gauche). Une variable aléatoire continue possède une densité, et la probabilité d'un intervalle est l'aire sous la densité (à droite).](../img/probability-density.svg)

<!--en:44ed8621-->
### Distributions conjointes, marginales et indépendantes

<!--en:e30c626d-->
La *distribution conjointe* $P(X = x, Y = y)$ de deux variables aléatoires donne la probabilité que $X = x$ et $Y = y$ se réalisent simultanément. Par exemple, pour la pluie ($X$) et le fait d'emporter un parapluie ($Y$) un jour tiré au hasard :

<!--en:460ae05a-->
| $P(X, Y)$ | parapluie | sans parapluie |

<!--en:17ff837f-->
| pluie | 0,25 | 0,05 |

<!--en:a07cf1d6-->
| pas de pluie | 0,10 | 0,60 |

<!--en:60710b96-->
Sommer sur les valeurs d'une variable restitue la *distribution marginale* de l'autre (*marginalisation*, :numref:`fig_prob_joint`) :

<!--en:7dc9e814-->
de sorte que $P(\textrm{rain}) = 0.25 + 0.05 = 0.30$ et $P(\textrm{umbrella}) = 0.25 + 0.10 = 0.35$.

<!--en:fcbddb37-->
![Une distribution conjointe $P(X, Y)$ sous forme de tableau. Sommer une ligne ou une colonne donne une distribution marginale. Diviser une ligne par sa somme donne une distribution conditionnelle, ici $P(Y \mid X = x_2)$.](../img/probability-joint-grid.svg)

<!--en:66134e2b-->
Deux variables aléatoires $X$ et $Y$ sont *indépendantes* ($X \perp Y$) si leur distribution conjointe se factorise en le produit de leurs lois marginales :

<!--en:cd9362d1-->
Des lancers de pièce successifs sont indépendants, tandis que la pluie et le parapluie ne le sont pas ($0.25 \neq 0.30 \cdot 0.35 = 0.105$).

<!--en:20d1800c-->
## Espérance et variance

<!--en:42b5db2a-->
### Espérance

<!--en:9be8230c-->
L'*espérance* (ou *moyenne*) d'une variable aléatoire discrète $X$ est sa moyenne pondérée par les probabilités :

<!--en:8087d91f-->
et, pour toute fonction $f$, $\mathbb{E}[f(X)] = \sum_x f(x)\,P(X = x)$. Pour un investissement rapportant $0\times$ avec probabilité $0.5$, $2\times$ avec probabilité $0.4$ et $10\times$ avec probabilité $0.1$, $\mathbb{E}[X] = 0.5(0) + 0.4(2) + 0.1(10) = 1.8$. Pour l'indicatrice d'un lancer de pièce $X = \mathbf{1}(\textrm{heads}) \in \{0, 1\}$, $\mathbb{E}[X] = 1\cdot p + 0\cdot(1-p) = p$.

<!--en:e4c01879-->
L'espérance est toujours *linéaire* : $\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]$ reste vraie que $X$ et $Y$ soient indépendantes ou non. Par conséquent, la fréquence empirique $\hat{p} = \frac{1}{n}\sum_{i=1}^n X_i$ vérifie $\mathbb{E}[\hat{p}] = \frac{1}{n}\sum_{i=1}^n \mathbb{E}[X_i] = p$, ce qui fait de $\hat{p}$ un estimateur *sans biais* de $p$.

<!--en:95c6df73-->
### Variance et sommes de variables indépendantes

<!--en:3045b6ff-->
Pour mesurer la dispersion autour de $\mu = \mathbb{E}[X]$, la *variance* calcule la moyenne des écarts quadratiques, et l'*écart-type* $\sigma = \sqrt{\textrm{Var}(X)}$ restitue les unités d'origine :

<!--en:4e3a9569-->
Pour notre investissement, $\mathbb{E}[X^2] = 0.5(0) + 0.4(4) + 0.1(100) = 11.6$, d'où $\textrm{Var}(X) = 11.6 - 1.8^2 = 8.36$ ($\sigma \approx 2.9$). Pour l'indicatrice d'un seul lancer de pièce $X \in \{0, 1\}$, on a $X^2 = X$, de sorte que $\textrm{Var}(X) = p - p^2 = p(1 - p)$, qui atteint son maximum $1/4$ en $p = 0.5$. Lorsqu'on estime la variance à partir de $n$ observations autour de leur moyenne empirique comme à la :numref:`sec_pandas`, diviser par $n - 1$, selon la *correction de Bessel*, compense le léger biais par défaut introduit par une division par $n$.

<!--en:d769985f-->
Pour la somme de deux variables aléatoires, développer $\mathbb{E}[(X - \mu_X + Y - \mu_Y)^2]$ donne

<!--en:dcb17034-->
où la *covariance* $\textrm{Cov}(X, Y)$ et la *corrélation* sans dimension $\rho = \textrm{Cov}(X, Y)/(\sigma_X\sigma_Y) \in [-1, 1]$ mesurent la co-variation linéaire (:numref:`fig_prob_covariance`). Plus généralement, pour un vecteur aléatoire $\mathbf{x} \in \mathbb{R}^d$ de moyenne $\boldsymbol{\mu} = \mathbb{E}[\mathbf{x}]$, regrouper toutes les covariances deux à deux $\Sigma_{ij} = \textrm{Cov}(x_i, x_j)$ forme la *matrice de covariance* symétrique $d \times d$ $\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{x}-\boldsymbol{\mu})(\mathbf{x}-\boldsymbol{\mu})^\top]$, et toute combinaison linéaire $\mathbf{v}^\top\mathbf{x}$ a pour variance $\textrm{Var}(\mathbf{v}^\top\mathbf{x}) = \mathbf{v}^\top\boldsymbol{\Sigma}\mathbf{v}$.

<!--en:e9f8d942-->
![Échantillons de trois paires de variables aléatoires, présentant une covariance strictement positive, quasi nulle et strictement négative.](../img/probability-covariance.svg)

<!--en:2d95b396-->
Lorsque $X$ et $Y$ sont *indépendantes*, leur espérance se factorise de sorte que $\textrm{Cov}(X, Y) = \mathbb{E}[X - \mu_X]\mathbb{E}[Y - \mu_Y] = 0$, et **les variances de variables indépendantes s'additionnent** :

<!--en:0ef2ea53-->
Une covariance nulle n'implique toutefois pas l'indépendance : si $X$ prend les valeurs $-1, 0, +1$ avec probabilités égales et que $Y = X^2$, alors $Y$ est entièrement déterminée par $X$, et pourtant par symétrie $\mathbb{E}[X] = 0$ et $\mathbb{E}[XY] = \mathbb{E}[X^3] = 0$, ce qui donne $\textrm{Cov}(X, Y) = 0$.

<!--en:7ea660aa-->
## Erreur d'estimation

<!--en:c38a5ba5-->
### L'erreur type d'une fréquence

<!--en:b9f8257e-->
Comme $n$ lancers de pièce indépendants ont chacun pour variance $p(1 - p)$, leur somme a pour variance $np(1 - p)$, et diviser par $n$ multiplie la variance par $1/n^2$ :

<!--en:1c8b4ca0-->
Prendre la racine carrée donne l'*erreur type* de $\hat{p}$ : $\sqrt{p(1-p)/n}$, qui vaut pour une pièce équilibrée ($p = 0.5$) $0.5/\sqrt{n}$ ($0.05$ à $n = 100$ ; $0.005$ à $n = 10{,}000$). En raison de la vitesse en $1/\sqrt{n}$, réduire l'erreur de moitié exige $4\times$ plus de données. Plus généralement, la moyenne de $n$ tirages indépendants quelconques de variance $\sigma^2$ a pour erreur type $\sigma/\sqrt{n}$. Simuler $1000$ répétitions pour chaque $n \in \{10, 100, 1000, 10000\}$ confirme la droite $0.5/\sqrt{n}$ de pente $-1/2$ :

<!--en:566725a3-->
### Test du biais et de l'incertitude

<!--en:59563b5e-->
Nous pouvons maintenant répondre à notre question sur la pièce. En $100$ lancers, $\hat{p} = 0.56$ se situe à $0.06 / 0.05 = 1.2$ erreur type de $0.5$ ; en $10{,}000$ lancers, cette même fréquence $\hat{p} = 0.56$ ($5{,}600$ faces) s'en écarte de $0.06 / 0.005 = 12$ erreurs types. Simuler $1000$ expériences avec une pièce équilibrée montre à quelle fréquence une telle pièce s'éloigne au moins autant (estimant ainsi la *valeur-p*) :

<!--en:b72daa07-->
Environ un quart des séries équilibrées de 100 lancers s'écartent d'au moins $6$ faces, de sorte que $56/100$ ne constitue nullement un indice de biais, tandis qu'aucune des $1000$ séries équilibrées de 10 000 lancers ne s'approche de près ou de loin de $5{,}600$. Deux théorèmes généraux quantifient ces probabilités de queue : l'*inégalité de Tchebychev* (:numref:`sec_mdl-random_variables`) garantit $P(|X - \mu| \geq k\sigma) \leq 1/k^2$ pour toute distribution de variance finie, tandis que le *théorème central limite* (:numref:`sec_mdl-distributions`) montre que les moyennes de tirages indépendants s'approchent d'une courbe en cloche gaussienne et tombent à moins de $2$ erreurs types environ $95\%$ du temps. La même arithmétique régit l'évaluation des modèles : un classifieur d'exactitude réelle $0.9$ présente une erreur type de $\sqrt{0.9 \cdot 0.1 / 256} \approx 0.019$ sur un seul mini-lot de $256$ images (des variations de $\pm 2\%$ ne sont donc que du bruit ordinaire), contre $0.003$ sur un ensemble de test de $10{,}000$ images.

<!--en:c1f39df0-->
Remarquez enfin que collecter davantage de données réduit l'*incertitude épistémique* (l'incertitude sur le paramètre $p$ du modèle, qui décroît en $1/\sqrt{n}$), mais ne réduit jamais l'*incertitude aléatoire* (le hasard intrinsèque à 50/50 du prochain lancer lui-même, ou une image intrinsèquement ambiguë) :cite:`Der-Kiureghian.Ditlevsen.2009`.

<!--en:86264e99-->
## Probabilité conditionnelle

<!--en:ae4c0a7d-->
### Conditionnement, théorème de Bayes et indépendance conditionnelle

<!--en:c52bf91f-->
Restreindre l'attention aux issues où $X = x$ ($P(X = x) > 0$) puis renormaliser définit la *probabilité conditionnelle* de $Y = y$ sachant $X = x$ :

<!--en:cc8bde37-->
Dans notre tableau météorologique, conditionner par la pluie remet à l'échelle la ligne de pluie $(0.25, 0.05)$ en divisant par $0.30$, ce qui donne $P(\textrm{umbrella} \mid \textrm{rain}) = 0.25/0.30 \approx 0.83$ (contre $0.35$ sans conditionnement). Écrire la probabilité conjointe dans les deux ordres, $P(X, Y) = P(Y \mid X)P(X) = P(X \mid Y)P(Y)$, puis diviser par $P(Y) = \sum_x P(Y \mid X = x)P(X = x)$ conduit au *théorème de Bayes* :cite:`Bayes.1763` :

<!--en:4234dfe3-->
Pour une hypothèse $H$ et des données observées $D$, le théorème de Bayes met à jour la loi *a priori* $P(H)$ au moyen de la *vraisemblance* $P(D \mid H)$ et de l'évidence $P(D)$ pour produire la loi *a posteriori* $P(H \mid D) \propto P(D \mid H)P(H)$.

<!--en:1382fa82-->
Deux variables $X$ et $Y$ sont *conditionnellement indépendantes* sachant $Z$ ($X \perp Y \mid Z$) si $P(X, Y \mid Z) = P(X \mid Z)P(Y \mid Z)$. Le conditionnement peut aussi bien supprimer qu'introduire une dépendance (:numref:`fig_prob_explaining_away`) : observer une *cause commune* $Z$ (telle que l'âge d'un enfant) fait disparaître la corrélation entre la pointure et le niveau de lecture, et observer l'état présent $Y$ dans une *chaîne de Markov* $X \to Y \to Z$ rend le passé $X$ et le futur $Z$ indépendants ; inversement, conditionner par un *effet commun* $Z$ (*explication éliminatrice*, ou explaining away) couple deux causes indépendantes, comme lorsqu'apprendre qu'un patient hospitalisé souffre d'une fracture abaisse la probabilité qu'il ait été admis pour un cancer du poumon.

<!--en:f6a16d94-->
![Le conditionnement modifie la dépendance. Une cause commune $Z$ rend $X$ et $Y$ dépendantes, et observer $Z$ supprime cette dépendance. Dans une chaîne, $X$ et $Z$ sont indépendantes sachant $Y$. Un effet commun $Z$ rend ses causes indépendantes dépendantes dès que $Z$ est observé.](../img/probability-explaining-away.svg)

<!--en:02da8c89-->
### Exemple : test de dépistage médical

<!--en:b1037728-->
Supposons qu'un patient passe un test de dépistage du VIH $D_1 \in \{0, 1\}$, son statut réel vis-à-vis du VIH étant $H \in \{0, 1\}$. Le test affiche une sensibilité de $100\%$ et un taux de faux positifs de $1\%$ :

<!--en:f9874071-->
| $P(D_1 \mid H)$ | $H=1$ (VIH) | $H=0$ (sain) |

<!--en:97ba14ac-->
| test positif, $D_1 = 1$ | 1,00 | 0,01 |

<!--en:a2f58449-->
| test négatif, $D_1 = 0$ | 0,00 | 0,99 |

<!--en:44608e23-->
Si la prévalence dans la population est $P(H = 1) = 0.0015$ ($P(H = 0) = 0.9985$) et que le test du patient revient positif ($D_1 = 1$), la marginalisation donne $P(D_1 = 1) = 0.01(0.9985) + 1(0.0015) = 0.011485$, et le théorème de Bayes fournit

<!--en:d4bea9ed-->
Sur $10{,}000$ personnes (:numref:`fig_prob_natural_freq`), les $15$ personnes infectées sont toutes déclarées positives, mais c'est aussi le cas de $1\%$ des $9{,}985$ personnes saines ($\approx 100$ fausses alertes), si bien que seulement $15 / 115 \approx 13\%$ des tests positifs correspondent à une véritable infection.

<!--en:bb6b676b-->
![Le test du VIH appliqué à 10 000 personnes. Les 15 personnes infectées sont déclarées positives, tout comme environ 100 des 9985 personnes saines, de sorte que seuls 15 résultats positifs sur environ 115 sont exacts.](../img/probability-natural-frequencies.svg)

<!--en:d4a11661-->
Supposons maintenant qu'un second test de confirmation $D_2$ (avec $P(D_2 = 1 \mid H = 1) = 0.98$ et un taux de faux positifs $P(D_2 = 1 \mid H = 0) = 0.03$) revienne lui aussi positif. En supposant $D_1$ et $D_2$ conditionnellement indépendants sachant $H$, le taux conjoint de faux positifs chute à $0.01 \cdot 0.03 = 0.0003$ tandis que la sensibilité vaut $1 \cdot 0.98 = 0.98$. La marginalisation donne $P(D_1 = 1, D_2 = 1) = 0.0003(0.9985) + 0.98(0.0015) = 0.00176955$, et le théorème de Bayes porte la probabilité a posteriori d'infection (:numref:`fig_prob_update`) à

<!--en:c1784fa1-->
La simulation de deux millions de patients virtuels produit une fraction empirique autour de $0.82\text{--}0.83$, à moins de deux erreurs types de $\pm 0.006$ ($\sqrt{0.83 \cdot 0.17 / 3500}$) de la valeur exacte $0.8307$ sur les $\approx 3{,}500$ patients doublement positifs :

<!--en:d7015574-->
![La probabilité que le patient soit porteur du VIH : probabilité a priori, après un test positif, puis après deux tests positifs conditionnellement indépendants.](../img/probability-bayes-update.svg)

<!--en:30ac03ff-->
## Résumé

<!--en:50d0cf2b-->
Les probabilités raisonnent dans le sens direct, d'un modèle vers la vraisemblance des issues, tandis que la statistique raisonne à rebours, des données observées vers l'inférence des propriétés du processus sous-jacent. Fondées sur les trois axiomes de Kolmogorov, les distributions conjointes $P(X, Y)$ se marginalisent par sommation sur les variables et se factorisent en $P(X)P(Y)$ lorsque les variables sont indépendantes. L'espérance $\mathbb{E}[X]$ est toujours linéaire, tandis que la variance $\textrm{Var}(X) = \mathbb{E}[(X-\mu)^2]$ s'additionne sur des variables indépendantes, conférant à la moyenne de $n$ tirages indépendants l'erreur type $\sigma/\sqrt{n}$ : mesurer les écarts en erreurs types montre pourquoi $56/100$ faces ($1.2$ erreur type) relève d'une fluctuation habituelle du hasard alors que $5{,}600/10{,}000$ ($12$ erreurs types) est décisif, et pourquoi collecter davantage de données réduit l'incertitude *épistémique* en $1/\sqrt{n}$ tout en laissant l'incertitude *aléatoire* inchangée. Enfin, le théorème de Bayes $P(H \mid D) = P(D \mid H)P(H)/P(D)$ met à jour les croyances a priori à la lumière des observations, expliquant pourquoi un seul test positif pour une affection rare ($0.15\%$ de prévalence, $1\%$ de faux positifs) ne donne qu'une probabilité a posteriori de $13.1\%$, jusqu'à ce qu'un second test conditionnellement indépendant la porte à $83.1\%$.

<!--en:2294243a-->
## Exercices

<!--en:1d2fb6a6-->
1. **Rendement et risque d'un portefeuille.** Supposons que vous gériez un portefeuille de $n$ actions dont les rendements $\mathbf{s} \in \mathbb{R}^n$ sont aléatoires, de moyenne $\boldsymbol{\mu} = \mathbb{E}[\mathbf{s}]$ et de matrice de covariance $\boldsymbol{\Sigma}$. Vous investissez une fraction $\alpha_i \geq 0$ de votre capital dans l'action $i$, avec $\sum_i \alpha_i = 1$.
    1. Calculez l'espérance et la variance du rendement du portefeuille $\boldsymbol{\alpha}$.
    1. Supposons que chaque action ait pour variance $\sigma^2$ et que toute paire d'actions distinctes ait une corrélation $\rho \geq 0$. Calculez la variance du portefeuille équipondéré $\alpha_i = 1/n$ ainsi que sa limite lorsque $n \to \infty$. Comparez le cas $\rho = 0$ avec l':eqref:`eq_prob_var_phat`.
    1. (Facultatif.) Formulez un problème d'optimisation qui maximise le rendement espéré tout en bornant supérieurement la variance. Il s'agit du problème du [portefeuille de Markowitz](https://en.wikipedia.org/wiki/Markowitz_model) :cite:`Markowitz.1952`. Des méthodes adaptées aux problèmes sous contraintes de ce type sont développées à la :numref:`sec_mdl-constrained-optimization-duality`.

<!--en:e424b986-->
1. [code] **Inégalité de Tchebychev pour l'estimateur du lancer de pièce.** L':eqref:`eq_prob_var_phat` donne la variance de la fréquence $\hat{p}$ de faces après $n$ lancers.
    1. Pour une pièce équilibrée et $n = 100$, utilisez l'inégalité de Tchebychev pour majorer $P(|\hat{p} - p| \geq 0.1)$.
    1. Estimez cette même probabilité en simulant 10 000 répétitions de 100 lancers, comparez-la à la borne et expliquez l'écart observé.
    1. Déterminez combien de lancers l'inégalité de Tchebychev exige pour garantir $P(|\hat{p} - p| \geq 0.01) \leq 0.05$ avec une pièce équilibrée, et comparez ce nombre au $n$ pour lequel l'erreur type $\sqrt{p(1-p)/n}$ vaut elle-même $0.01$.

<!--en:822f8189-->
1. **Comparer deux classifieurs.** ● Deux classifieurs sont évalués sur le même ensemble de test de $n = 10{,}000$ images. Le classifieur A étiquette correctement 9050 images et le classifieur B en étiquette correctement 9000. Traitez les images de test comme des tirages indépendants.
    1. Calculez l'erreur type de chaque exactitude.
    1. Supposons que les deux exactitudes soient indépendantes et calculez l'erreur type de leur différence. L'écart de $0.005$ est-il grand par rapport au bruit ?
    1. Les deux exactitudes étant mesurées sur les mêmes images, elles ne sont pas indépendantes. Supposons que les classifieurs soient en désaccord sur 300 images, A ayant raison sur 175 d'entre elles et B sur 125. Pour l'image $i$, posez $Z_i = 1$ si seul A est exact, $Z_i = -1$ si seul B est exact et $Z_i = 0$ sinon, de sorte que la différence d'exactitude soit la moyenne des $Z_i$. Calculez l'erreur type de cette moyenne et comparez-la à votre réponse à la question précédente.
    1. Utilisez $\textrm{Var}(X - Y) = \textrm{Var}(X) + \textrm{Var}(Y) - 2\,\textrm{Cov}(X, Y)$ pour expliquer la différence. Quel est le signe de la covariance entre la réussite des deux classifieurs sur une même image, et pourquoi ?

<!--en:8c8c6158-->
1. **Factoriser une chaîne.** Soient $X$, $Y$ et $Z$ des variables aléatoires telles que $Z$ soit conditionnellement indépendante de $X$ sachant $Y$, comme dans la chaîne de la :numref:`fig_prob_explaining_away`.
    1. Écrivez la probabilité conjointe $P(X, Y, Z)$ sous la forme d'un produit de facteurs faisant intervenir chacun au plus deux de ces variables.
    1. Généralisez à une suite $X_1, \ldots, X_T$ dans laquelle chaque $X_t$ ne dépend des variables précédentes qu'à travers $X_{t-1}$. Combien de nombres suffisent à spécifier la distribution conjointe si chaque $X_t$ prend $k$ valeurs, par rapport à une distribution conjointe arbitraire de $T$ telles variables ?

<!--en:3d5abd85-->
1. **Conditionner par un effet commun.** Lancez deux pièces équilibrées indépendantes et notez $X, Y \in \{0, 1\}$ l'indicatrice de face sur chacune. Soit $Z = \max(X, Y)$ l'indicatrice du fait qu'au moins une pièce est tombée sur face. Calculez $P(X = 1)$, $P(X = 1 \mid Z = 1)$ et $P(X = 1 \mid Z = 1, Y = 1)$. Déduisez de ces valeurs si $X$ et $Y$ sont conditionnellement indépendantes sachant $Z = 1$, et reliez le passage de la deuxième valeur à la troisième à la :numref:`fig_prob_explaining_away`.

<!--en:1f0dc65d-->
1. **Un second test corrélé.** ● Reprenez la :numref:`subsec_probability_hiv_app` avec deux nouveaux tests dont les résultats sont conditionnellement indépendants chez les patients porteurs du VIH, mais non chez les patients sains. Pris isolément, chaque test présente un taux de faux positifs de 10 % et un taux de faux négatifs de 1 % :

   $$P(D_i = 1 \mid H = 0) = 0.1, \quad P(D_i = 0 \mid H = 1) = 0.01 \quad \textrm{for } i = 1, 2.$$

   Pour $H = 1$, la distribution conjointe se factorise en $P(D_1, D_2 \mid H = 1) = P(D_1 \mid H = 1)\, P(D_2 \mid H = 1)$. Pour $H = 0$, les résultats sont couplés par $P(D_1 = D_2 = 1 \mid H = 0) = 0.02$. La probabilité de base reste $P(H = 1) = 0.0015$ comme précédemment.
    1. Établissez le tableau de probabilité conjointe de $D_1$ et $D_2$ sachant $H = 0$.
    1. Déduisez la probabilité que le patient soit porteur du VIH après que le premier test est revenu positif, avant d'effectuer le second test.
    1. Déduisez la probabilité que le patient soit porteur du VIH après que les deux tests sont revenus positifs.
    1. Répétez le calcul précédent pour des tests qui seraient également conditionnellement indépendants sachant $H = 0$, et expliquez pourquoi les deux probabilités a posteriori diffèrent.

<!--en:153ec9f7-->
1. **Les statistiques d'un avocat de la défense.** Un suspect avait des antécédents avérés de violences conjugales envers son épouse désormais assassinée. Son avocat soutient que, statistiquement, seul un mari violent sur mille finit par assassiner sa femme, de sorte que ces antécédents de violences constituent un indice faible et que le jury devrait acquitter l'accusé. Notez $M$ l'événement « le suspect a assassiné sa femme », $K$ « sa femme a été tuée » et $B$ « il avait des antécédents de violences envers elle ».
    1. Exprimez en ces termes le chiffre d'un sur mille avancé par l'avocat ainsi que la probabilité a posteriori de culpabilité, et identifiez quelles probabilités l'avocat a confondues l'une avec l'autre.
    1. Supposons que, sur la période à laquelle se réfère la statistique de l'avocat, une femme victime de violences conjugales soit assassinée par quelqu'un d'autre que son mari avec probabilité $10^{-5}$. Calculez la probabilité a posteriori de culpabilité et comparez-la au chiffre de l'avocat.

    *Adapté du cours du MIT (section 18.05), [problem set 7](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/mit18_05_s22_pset07_sol.pdf), problème 4.*

<!--en:28f298cb-->
[Discussions](https://d2l.discourse.group/t/36)

<!--en:f725f385-->
[Discussions](https://d2l.discourse.group/t/37)

<!--en:52633beb-->
[Discussions](https://d2l.discourse.group/t/198)

<!--en:11272efa-->
[Discussions](https://d2l.discourse.group/t/17971)

<!--en:f5de5028-->
Probabilités et statistique : raisonner dans l'incertain en apprentissage automatique<br>**incertitude aléatoire contre épistémique · lois et conditionnement · théorème de Bayes · espérance et covariance · barres d'erreur en $\sigma/\sqrt{n}$**

<!--en:27d2cbe9-->
::: {.slide title="Pourquoi les probabilités et la statistique sont le langage de l'apprentissage automatique"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:92c3aaaf-->
- **Prédictions calibrées et fonctions de perte :** les sorties softmax $P(Y \mid \mathbf{x})$ quantifient le risque prédictif ; l'entropie croisée et l'erreur quadratique moyenne découlent directement du maximum de vraisemblance $P(\mathcal{D} \mid \mathbf{w})$.

<!--en:25686f2a-->
- **Entraînement et évaluation de Monte-Carlo :** la SGD par mini-lots estime $\nabla \mathbb{E}[\ell]$ sur $B = 256$ exemples, tandis que les erreurs types $\sigma/\sqrt{n}$ séparent les vrais gains du bruit de l'ensemble de test.

<!--en:6eefb9d8-->
- **Dualité directe et inverse :** les probabilités prédisent les données à partir de paramètres connus $\boldsymbol{\theta}$ ; la statistique infère $\hat{\boldsymbol{\theta}}$ et ses barres d'erreur à partir des données $\mathcal{D}$.

<!--en:9e26fdc0-->
::: {.slide title="Deux sources d'incertitude : aléatoire contre épistémique"}

<!--en:c5327de9-->
[Taxonomie de l'incertitude]{.kicker}

<!--en:724ae8fe-->
- **Incertitude liée aux données (aléatoire), *irréductible* :** hasard intrinsèque ou ambiguïté inhérente à l'observation elle-même.
  - Même lorsqu'on sait qu'une pièce est équilibrée ($p = 0.5$), le lancer suivant reste à 50/50.
  - Une image Fashion-MNIST floue en $28 \times 28$ sur laquelle des humains se partagent à 60/40 entre *pull* et *manteau* demeure ambiguë quel que soit le nombre d'images d'entraînement collectées.

<!--en:f43613bf-->
- **Incertitude liée au modèle (épistémique), *réductible* :** méconnaissance des vrais paramètres ($p$ ou les poids $\mathbf{w}$) due à la taille finie $n$ de l'échantillon.
  - Diminue à la vitesse **$1/\sqrt{n}$** à mesure que l'on collecte davantage de données.

<!--en:262cf78b-->
::: {.slide title="Échantillonnage et fréquences empiriques"}

<!--en:80dfa118-->
[Des modèles aux données]{.kicker}

<!--en:c1c41b79-->
Tirer des réalisations d'une distribution $P$ s'appelle **échantillonner**. Pour $n$ lancers indépendants d'une pièce équilibrée avec $P = (0.5, 0.5)$, le vecteur des effectifs suit une **loi multinomiale** :

<!--en:5c4c0934-->
- Diviser les effectifs observés par $n$ donne la **fréquence** empirique $\hat{P}_n = \textrm{counts}/n$, estimateur de la vraie probabilité $P = (0.5, 0.5)$.

<!--en:ebc6bbfe-->
- Sur un seul essai de $100$ lancers, les effectifs s'écartent couramment de $(50, 50)$ de plusieurs faces :

<!--en:b95b7f4e-->
- Sur cinq expériences indépendantes de $100$ lancers, $\hat{p}_n$ fluctue sensiblement autour de $0.50$ (tandis qu'à $n = 10{,}000$, les fluctuations se resserrent d'un facteur dix à $\approx \pm 0.005$) :

<!--en:2419d8f6-->
::: {.slide title="La loi des grands nombres : convergence des fréquences cumulées"}

<!--en:6acdd8cf-->
[Consistance asymptotique]{.kicker}

<!--en:4853ed3d-->
- Suivre la fréquence cumulée $\hat{p}_n = \frac{1}{n}\sum_{i=1}^n X_i$ après chaque lancer $n = 1, 2, \ldots, 10{,}000$ via `cumsum` illustre la **loi des grands nombres (LGN)** :
  $$\hat{p}_n = \frac{1}{n}\sum_{i=1}^n X_i \xrightarrow{n \to \infty} p = 0.5$$

<!--en:879ae180-->
- Les oscillations initiales pour $n < 100$ sont amples, mais lorsque $n \to 10{,}000$, la courbe empirique se verrouille sur $P(\textrm{heads}) = 0.5$.

<!--en:b6b320fb-->
**La pièce manquante :** la LGN garantit une convergence *asymptotique* lorsque $n \to \infty$, mais n'indique pas **à quelle vitesse** l'erreur d'estimation décroît pour $n$ fini.

<!--en:7cbca09a-->
::: {.slide title="À quelle vitesse les estimations empiriques convergent-elles ? L'enveloppe en 1/√n"}

<!--en:f733ea99-->
[Vitesse de convergence]{.kicker}

<!--en:d3f26f29-->
- La simulation de $1{,}000$ expériences pour chaque taille d'échantillon $n \in \{10, 100, 1{,}000, 10{,}000\}$ révèle une droite de **pente $-1/2$** en échelle log–log :
  $$\textrm{std}(\hat{p}_n) = \frac{0.5}{\sqrt{n}}$$

<!--en:b8a497c7-->
- **Le coût quadratique de la précision :**
  - Réduire l'erreur d'un facteur **$2\times$** exige **$4\times$** plus d'exemples d'évaluation.
  - Réduire l'erreur d'un facteur **$10\times$** exige **$100\times$** plus d'exemples ($n = 100 \to \pm 5\%$ ; $n = 10{,}000 \to \pm 0.5\%$).

<!--en:50db443f-->
- Pour établir cette loi en $1/\sqrt{n}$ à partir des premiers principes, on formalise les événements, les variables aléatoires, l'espérance et la variance.

<!--en:d5ba0483-->
::: {.slide title="Espaces d'échantillonnage, événements et axiomes de Kolmogorov"}

<!--en:9fb9ca65-->
[Fondements des probabilités]{.kicker}

<!--en:3751a251-->
- Une expérience aléatoire possède un **espace d'échantillonnage** $\mathcal{S}$ regroupant toutes les issues possibles ; un **événement** est tout sous-ensemble $\mathcal{A} \subseteq \mathcal{S}$.

<!--en:4b83eaae-->
- **Les trois axiomes de Kolmogorov** (1933) :
  1. **Positivité :** $P(\mathcal{A}) \ge 0$ pour tout $\mathcal{A} \subseteq \mathcal{S}$.
  2. **Normalisation :** $P(\mathcal{S}) = 1$ (et $P(\emptyset) = 0$).
  3. **Additivité :** pour des événements mutuellement exclusifs ($\mathcal{A}_i \cap \mathcal{A}_j = \emptyset$), $P(\bigcup_i \mathcal{A}_i) = \sum_i P(\mathcal{A}_i)$.

<!--en:fc2c3744-->
- **Complémentaire ($P(\mathcal{A}^\complement) = 1 - P(\mathcal{A})$) et inclusion–exclusion :**
  $$P(\mathcal{A} \cup \mathcal{B}) = P(\mathcal{A}) + P(\mathcal{B}) - P(\mathcal{A} \cap \mathcal{B})$$

<!--en:a7d6022d-->
*Lancer de dé ($\mathcal{S} = \{1,\ldots,6\}$) :* pour $\mathcal{A} = \{2, 4, 6\}$ (pair) et $\mathcal{B} = \{5, 6\}$ ($\ge 5$), $\mathcal{A} \cap \mathcal{B} = \{6\}$, d'où $P(\mathcal{A} \cup \mathcal{B}) = \frac{3}{6} + \frac{2}{6} - \frac{1}{6} = \frac{2}{3}$.

<!--en:06c4d216-->
::: {.slide title="Variables aléatoires discrètes contre continues"}

<!--en:300af185-->
[Variables aléatoires et distributions]{.kicker}

<!--en:f4780548-->
- Une **variable aléatoire** $X: \mathcal{S} \to \mathbb{R}$ associe des nombres aux issues (p. ex. envoyer $2^{100}$ suites de lancers sur $\{0, \ldots, 100\}$ faces).

<!--en:9d9819b7-->
- **Cas discret (fonction de masse de probabilité) :** attribue une masse $P(X = v) \ge 0$ aux valeurs individuelles avec $\sum_v P(X = v) = 1$ (p. ex. softmax sur des classes ou des jetons du vocabulaire).

<!--en:8f3cbe73-->
- **Cas continu (fonction de densité de probabilité) :** décrit par une densité $p(x) \ge 0$ où la probabilité correspond à l'**aire sous la courbe** :
  $$P(a \le X \le b) = \int_a^b p(x)\,dx, \quad \int_{-\infty}^{\infty} p(x)\,dx = 1$$
  Remarque : $p(x)$ peut dépasser $1$, tandis que $P(X = x) = 0$ en tout point isolé.

<!--en:8ffd3b4f-->
::: {.slide title="Probabilités conjointes, marginales et conditionnelles"}

<!--en:ab69b515-->
[Règle de la somme et règle du produit]{.kicker}

<!--en:8b275ef2-->
- **Distribution conjointe $P(X = x, Y = y)$ :** probabilité que $X = x$ et $Y = y$ se réalisent ensemble (un tableau 2D dont les éléments somment à $1$).

<!--en:50f56265-->
- **Règle de la somme (marginalisation) :** éliminer par sommation les variables latentes ou de nuisance le long d'un axe (`sum(axis=1)`) :
  $$P(X = x) = \sum_y P(X = x, Y = y)$$

<!--en:f8e831c3-->
- **Conditionnement et règle du produit (en chaîne) :** restreindre à la ligne $X = x$ et renormaliser par $P(X = x)$ :
  $$P(Y \mid X) = \frac{P(X, Y)}{P(X)} \iff P(X, Y) = P(Y \mid X)\,P(X)$$
  Itérer la règle du produit factorise les modèles de langage autorégressifs : $P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$.

<!--en:1c01486f-->
::: {.slide title="Théorème de Bayes : inverser le conditionnement"}

<!--en:8877c5c6-->
[Probabilité inverse]{.kicker}

<!--en:0434ccb2-->
- Écrire la distribution conjointe dans les deux ordres, $P(H, D) = P(D \mid H)P(H) = P(H \mid D)P(D)$, puis diviser par $P(D)$ donne le **théorème de Bayes** :
  $$P(H \mid D) = \frac{P(D \mid H)\,P(H)}{P(D)} = \frac{\textrm{likelihood} \times \textrm{prior}}{\textrm{evidence}}$$
  où $P(D) = \sum_h P(D \mid H = h)\,P(H = h)$ normalise la loi a posteriori sur l'ensemble des hypothèses.

<!--en:08f5a2e4-->
- **Modèle direct $\to$ inférence inverse :** les modèles génératifs décrivent comment des causes cachées ou des étiquettes $H$ engendrent des caractéristiques observées ou des résultats de test $D$ ($P(D \mid H)$) ; le théorème de Bayes inverse cette relation pour inférer $P(H \mid D)$.

<!--en:8ec28ab9-->
::: {.slide title="Dépendance, indépendance et « explication éliminatrice »"}

<!--en:0f393ff5-->
[Structure graphique et conditionnement]{.kicker}

<!--en:ad9bbd54-->
- **Indépendance marginale ($X \perp Y$) :** $P(X, Y) = P(X)P(Y)$.

<!--en:1df2d13d-->
- **Indépendance conditionnelle ($X \perp Y \mid Z$) :** $P(X, Y \mid Z) = P(X \mid Z)P(Y \mid Z)$. Le conditionnement peut *détruire* ou *créer* de la dépendance :
  1. **Cause commune ($X \leftarrow Z \to Y$) :** dépendance marginale, mais indépendance dès que la cause commune $Z$ est observée.
  2. **Chaîne de Markov ($X \to Y \to Z$) :** le passé $X \perp$ le futur $Z$ sachant le présent $Y$.
  3. **Effet commun ($X \to Z \leftarrow Y$, *explication éliminatrice*) :** des causes indépendantes (pluie $\perp$ arroseur) deviennent **négativement dépendantes** dès que l'effet commun $Z = 1$ (pelouse mouillée) est observé.

<!--en:9f73dcd8-->
::: {.slide title="Espérance : centre de masse et estimateurs sans biais"}

<!--en:45e66ad7-->
[Moment d'ordre un]{.kicker}

<!--en:02e2ca85-->
- L'**espérance** (moyenne $\mu = \mathbb{E}[X]$) est le centre de masse pondéré par les probabilités :
  $$\mathbb{E}[X] = \sum_x x\,P(X = x), \qquad \mathbb{E}[f(X)] = \sum_x f(x)\,P(X = x)$$

<!--en:c42211d9-->
- *Exemples :* rendement d'investissement $0.5(0) + 0.4(2) + 0.1(10) = 1.8$ ; une indicatrice de Bernoulli $X \in \{0, 1\}$ vérifie $\mathbb{E}[X] = p$.

<!--en:b5510b37-->
- **Linéarité de l'espérance (toujours vraie, même si $X, Y$ sont dépendantes) :**
  $$\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]$$
  Ainsi $\mathbb{E}[\hat{p}_n] = \frac{1}{n}\sum_{i=1}^n \mathbb{E}[X_i] = p$ : les fréquences empiriques et les gradients de SGD sur mini-lots sont des estimateurs **sans biais**.

<!--en:c3c77644-->
::: {.slide title="Variance et écart-type : mesurer la dispersion"}

<!--en:8269df49-->
[Moment centré d'ordre deux]{.kicker}

<!--en:65d4ecb1-->
- La **variance** mesure l'écart quadratique espéré autour de $\mu = \mathbb{E}[X]$ ; l'**écart-type** $\sigma = \sqrt{\mathrm{Var}(X)}$ restitue les unités d'origine de $X$ :
  $$\mathrm{Var}(X) = \mathbb{E}\!\left[(X - \mu)^2\right] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$$

<!--en:f5e046ac-->
- **Invariance par translation et mise à l'échelle quadratique :** $\mathrm{Var}(aX + b) = a^2\,\mathrm{Var}(X)$.

<!--en:cda4da9c-->
- *Rendement d'investissement :* $\mathbb{E}[X^2] = 0.5(0) + 0.4(4) + 0.1(100) = 11.6$, d'où $\mathrm{Var}(X) = 11.6 - 1.8^2 = 8.36$ ($\sigma \approx 2.9$).

<!--en:aec83d02-->
- *Indicatrice de Bernoulli $X \in \{0, 1\}$ :* comme $X^2 = X$, $\mathrm{Var}(X) = p - p^2 = p(1 - p) \le \frac{1}{4}$ (maximale en $p = 0.5$).

<!--en:7e8bdda9-->
::: {.slide title="Covariance, corrélation et variance d'une moyenne"}

<!--en:15c0aab1-->
[Co-variation et échelle en 1/√n]{.kicker}

<!--en:0341ff07-->
- **Covariance et corrélation** ($\rho = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$) quantifient la co-variation linéaire :
  $$\mathrm{Cov}(X, Y) = \mathbb{E}\!\left[(X - \mu_X)(Y - \mu_Y)\right]$$

<!--en:ecb28b4e-->
- **Variance d'une somme :** le développement de $\mathbb{E}[(X - \mu_X + Y - \mu_Y)^2]$ donne
  $$\mathrm{Var}(X + Y) = \mathrm{Var}(X) + \mathrm{Var}(Y) + 2\,\mathrm{Cov}(X, Y)$$

<!--en:533580da-->
- **Pourquoi moyenner divise la variance par $n$ :** pour $n$ tirages indépendants ($\mathrm{Cov} = 0$), les variances s'additionnent ($\mathrm{Var}(\sum_{i=1}^n X_i) = n\sigma^2$), et diviser par $n$ multiplie la variance par $1/n^2$ :
  $$\mathrm{Var}(\bar{X}_n) = \frac{\sigma^2}{n} \implies \mathrm{SE}(\bar{X}_n) = \frac{\sigma}{\sqrt{n}}$$

<!--en:1865614f-->
::: {.slide title="Inégalité de Tchebychev, théorème central limite et test de biais"}

<!--en:0812d2b4-->
[Significativité statistique]{.kicker}

<!--en:08c4e4c4-->
- Pour une pièce équilibrée ($p = 0.5$), $\mathrm{SE}(\hat{p}_n) = \sqrt{p(1-p)/n} = 0.5/\sqrt{n}$. En comparant $\hat{p} = 0.56$ à deux tailles d'échantillon :
  - **$56/100$ lancers ($\mathrm{SE} = 0.05$) :** l'écart $0.06$ vaut **$1.2\,\mathrm{SE}$** ($p\text{-value} \approx 0.27$, fluctuation aléatoire habituelle).
  - **$5{,}600/10{,}000$ lancers ($\mathrm{SE} = 0.005$) :** l'écart $0.06$ vaut **$12\,\mathrm{SE}$** ($p\text{-value} \approx 0$, preuve décisive d'un biais).

<!--en:7b048ff4-->
- **Inégalité de Tchebychev (toute distribution) :** $P(|X - \mu| \ge k\sigma) \le 1/k^2$ (pour $k=2$, queue $\le 25\%$).

<!--en:a8c62a3f-->
- **Théorème central limite (queues gaussiennes des moyennes) :** $\bar{X}_n$ tombe dans $\pm 1\sigma / \pm 2\sigma / \pm 3\sigma$ avec probabilité **$68\% / 95\% / 99.7\%$** (IC à $95\%$ : $\hat{p} \pm 1.96\,\mathrm{SE}$).

<!--en:cb8f37b3-->
::: {.slide title="Évaluer des classifieurs : bruit de mini-lot contre comparaisons appariées"}

<!--en:31e88643-->
[Évaluation et barres d'erreur]{.kicker}

<!--en:958e0905-->
Chaque prédiction de test suit une loi de Bernoulli avec $\mathrm{SE}(\hat{p}_n) = \sqrt{p(1-p)/n}$ :

<!--en:bd98f10b-->
- **Mini-lot ($n = 256$) contre ensemble de test ($n = 10{,}000$) à $p = 0.90$ :** sur un mini-lot, $\mathrm{SE} \approx \mathbf{1.9\%}$ (une baisse de $3\%$ est un bruit normal), alors que sur l'ensemble de test $\mathrm{SE} = \mathbf{0.30\%}$.

<!--en:365f0b25-->
- **Pourquoi l'évaluation appariée sur le *même* ensemble de test l'emporte :** sur $10{,}000$ images partagées, $9{,}700$ accords s'annulent ($\mathrm{Cov} > 0$), abaissant $\mathrm{SE}(\hat{p}_A - \hat{p}_B)$ de $0.42\%$ à **$\mathbf{0.17\%}$** (gain de $+0.5\%$ $= 2.9\,\mathrm{SE}$).

<!--en:247dd6d0-->
::: {.slide title="Exemple résolu : oubli de la prévalence en dépistage médical et détection d'anomalies"}

<!--en:c1a9134c-->
[Théorème de Bayes en pratique]{.kicker}

<!--en:c56e8af6-->
- Un test diagnostique $D_1 \in \{0, 1\}$ du statut VIH $H \in \{0, 1\}$ présente une **sensibilité de $100\%$** ($P(D_1{=}1 \mid H{=}1) = 1.00$) et une **spécificité de $99\%$** ($P(D_1{=}1 \mid H{=}0) = 0.01$), pour une prévalence $P(H{=}1) = 0.0015$.

<!--en:63dd198d-->
- Par la règle de la somme, $P(D_1{=}1) = 1.00(0.0015) + 0.01(0.9985)$ $= 0.011485$. Le théorème de Bayes donne :
  $$P(H{=}1 \mid D_1{=}1) = \frac{0.0015}{0.011485} = \mathbf{0.1306} \;(13.1\%)$$

<!--en:d89a9fc6-->
- **Pourquoi est-ce si faible ?** Sur $10{,}000$ personnes, les $15$ cas infectés sont positifs, mais $1\%$ des $9{,}985$ personnes saines engendre **$\approx 100$ fausses alertes** ($15 / 115 \approx 13.1\%$).

<!--en:9abbc32a-->
::: {.slide title="Mise à jour bayésienne séquentielle et preuves corrélées"}

<!--en:0da9f409-->
[Dépistage en deux étapes et Monte-Carlo]{.kicker}

<!--en:8f39ef7a-->
- **Test de confirmation $D_2$** (sensibilité $0.98$, taux de faux positifs $0.03$) : sous indépendance conditionnelle $D_1 \perp D_2 \mid H$, le taux conjoint de faux positifs tombe à $0.01 \times 0.03 = 0.0003$ :
  $$P(H{=}1 \mid D_1{=}1, D_2{=}1) = \frac{0.00147}{0.00147 + 0.00030} = \mathbf{0.8307}$$

<!--en:1d50146a-->
- **Erreurs corrélées :** si des facteurs biochimiques partagés couplent les faux positifs ($P(D_1{=}1, D_2{=}1 \mid H{=}0) > 0.0003$), les fausses alertes se multiplient et la probabilité a posteriori chute (p. ex. à $32.9\%$ si le taux conjoint de faux positifs décuple à $0.003$).

<!--en:84c48cec-->
::: {.slide title="Vérification des acquis : erreurs types et mise à jour bayésienne"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:9268f8b6-->
Tester l'intuition probabiliste sur trois problèmes concrets de conception en apprentissage automatique :

<!--en:0c168fc2-->
1. **Dimensionner un ensemble de test :** un classifieur présente une exactitude $p \approx 0.90$. Combien d'exemples de test $n$ faut-il pour atteindre une erreur type $\mathrm{SE}(\hat{p}_n) = 0.005$ ($0.5\%$) ? Et combien pour $\mathrm{SE} = 0.0025$ ?

<!--en:015aa304-->
2. **Explication éliminatrice :** on lance deux pièces équilibrées indépendantes $X, Y \in \{0, 1\}$ et l'on observe $Z = \max(X, Y) = 1$ (au moins une face). Que vaut $P(X = 1 \mid Z = 1)$, et comment évolue cette probabilité si l'on observe ensuite $Y = 1$ ?

<!--en:b2c31618-->
3. **Changement de loi a priori :** si le premier test du VIH ($100\%$ de sensibilité, $1\%$ de faux positifs) est employé dans une clinique à haut risque où la prévalence est $P(H = 1) = 0.01$ ($1\%$) au lieu de $0.15\%$, que vaut $P(H = 1 \mid D_1 = 1)$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:dc4b901c-->
1. $\sqrt{0.9 \times 0.1 / n} = 0.005 \implies n = 0.09 / 0.000025 = \mathbf{3{,}600}$ images. Réduire $\mathrm{SE}$ de moitié à $0.0025$ exige $4\times$ plus de données : **$\mathbf{14{,}400}$** images.

<!--en:555b5988-->
2. $P(X = 1 \mid Z = 1) = \mathbf{2/3}$ (parmi $\{(1,0), (0,1), (1,1)\}$). Observer $Y = 1$ *explique* à lui seul $Z = 1$, ramenant $P(X = 1 \mid Z = 1, Y = 1)$ à **$\mathbf{1/2}$**.

<!--en:0b39d077-->
3. $P(H = 1 \mid D_1 = 1) = \frac{1.00 \times 0.01}{1.00(0.01) + 0.01(0.99)} = \frac{0.01}{0.0199} \approx \mathbf{50.3\%}$ (vrais positifs et faux positifs sont désormais en proportion $1{:}1$).

<!--en:97369ca1-->
::: {.slide title="Résumé : outils probabilistes et leurs rôles en apprentissage profond"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:0df08f04-->
| Concept / règle | Forme mathématique | Échelle / comportement | Rôle principal en apprentissage profond |

<!--en:cbf6a3dc-->
| **Marginalisation (règle de la somme)** | $P(X) = \sum_y P(X, Y)$ | Réduit un axe (`sum(axis=...)`) | Moyenne sur des variables latentes et des ensembles |

<!--en:2df3342e-->
| **Règle en chaîne (règle du produit)** | $P(X, Y) = P(Y \mid X)\,P(X)$ | Factorisation exacte de toute loi conjointe $P(\mathbf{x})$ | LLM autorégressifs $\prod_t P(x_t \mid x_{<t})$ |

<!--en:e5e74da6-->
| **Théorème de Bayes** | $P(H \mid D) = \frac{P(D \mid H)P(H)}{P(D)}$ | Loi a posteriori $\propto$ vraisemblance $\times$ loi a priori | Estimation MAP, détection d'anomalies et dépistage |

<!--en:d42c3d5d-->
| **Linéarité de l'espérance** | $\mathbb{E}[aX + bY] = a\mathbb{E}[X] + b\mathbb{E}[Y]$ | Reste vraie même si $X, Y$ sont dépendantes | Estimations sans biais du gradient par SGD sur mini-lots |

<!--en:ccdf4e8f-->
| **Erreur type d'une moyenne** | $\mathrm{SE}(\bar{X}_n) = \sigma / \sqrt{n}$ | $4\times$ données $\to \frac{1}{2}$ erreur ; $100\times$ données $\to \frac{1}{10}$ erreur | Dimensionnement des tests et comparaisons appariées |

<!--en:47b5876e-->
| **Aléatoire contre épistémique** | Bruit des données contre méconnaissance des paramètres | Aléatoire : irréductible ; épistémique : $\propto 1/\sqrt{n}$ | Calibration softmax contre collecte active de données |
