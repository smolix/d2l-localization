<!--en:83fb8e63-->
# Environnement et décalage de distribution

<!--en:54e53241-->
Toutes les garanties établies au :numref:`chap_classification_generalization` reposaient sur une hypothèse implicite : les données rencontrées lors du déploiement sont tirées exactement de la même distribution que nos jeux d'entraînement et de test. Dans le monde réel, cette hypothèse est constamment mise en défaut. Les scanners médicaux et les capteurs photographiques sont renouvelés, les vagues de grippe saisonnière bouleversent du jour au lendemain la prévalence d'une maladie, l'argot régional évolue et, pire encore, le déploiement même d'un modèle peut amener la population à modifier son comportement. Supposons qu'une banque découvre dans ses archives historiques que les demandeurs de prêt chaussés de richelieus remboursent plus souvent que ceux portant des baskets, et déploie un classifieur qui accorde les prêts aux richelieus et refuse les baskets ; en quelques semaines, tous les candidats se présentent en richelieus sans que le taux réel de défaut ne recule d'un pouce, illustration d'école de la *loi de Goodhart* (lorsqu'un corrélât statistique devient une cible de décision, il cesse d'être un corrélât valide).

<!--en:ef31390f-->
Dans cette section, nous étudions la détection et la correction d'un décalage de distribution entre une *distribution source* $p_S(\mathbf{x}, y)$ (pour laquelle nous disposons de données d'entraînement étiquetées) et une *distribution cible* $p_T(\mathbf{x}, y)$ (pour laquelle nous n'observons en déploiement que des entrées non étiquetées $\mathbf{x}$). Nous classons les trois régimes canoniques de décalage passif selon le facteur de la loi jointe qui demeure invariant, établissons et implémentons la *correction du décalage des covariables par pondération d'importance* ainsi que la *correction du décalage des étiquettes par matrice de confusion*, avant de conclure sur le décalage de concept et les boucles de rétroaction.

<!--en:97a1eb6d-->
## Types de décalage de distribution

<!--en:5723e1f6-->
Sans la *moindre* hypothèse structurelle reliant $p_S(\mathbf{x}, y)$ et $p_T(\mathbf{x}, y)$, s'adapter à un domaine cible non étiqueté est mathématiquement impossible : si $p_T(\mathbf{x}) = p_S(\mathbf{x})$ reste identique tandis que les étiquettes des chats et des chiens sont secrètement permutées du jour au lendemain ($p_T(y = \textrm{cat} \mid \mathbf{x}) = p_S(y = \textrm{dog} \mid \mathbf{x})$), aucun algorithme n'examinant que des images cibles non étiquetées ne pourra jamais déceler l'inversion.

<!--en:0a5eae36-->
Toute loi jointe se factorise de deux manières :

<!--en:de79d1b2-->
Maintenir l'un des facteurs conditionnels invariant tandis que la loi marginale dérive définit les trois régimes classiques de décalage de distribution (:numref:`fig_mdl-clf-shift-types`) :

<!--en:47945c8c-->
| Régime de décalage | Ce qui varie | Ce qui reste fixe | Cadre causal naturel |

<!--en:969d4dfb-->
| **Décalage des covariables** | $p(\mathbf{x})$ | $p(y \mid \mathbf{x})$ | les caractéristiques $\mathbf{x}$ causent l'étiquette $y$ |

<!--en:a0c7d4b4-->
| **Décalage des étiquettes** | $p(y)$ | $p(\mathbf{x} \mid y)$ | l'étiquette $y$ cause les caractéristiques $\mathbf{x}$ |

<!--en:beed80f0-->
| **Décalage de concept** | $p(y \mid \mathbf{x})$ | souvent $p(\mathbf{x})$ | la définition de l'étiquette dérive dans le temps ou l'espace |

<!--en:a10b7c61-->
![Trois régimes de décalage de distribution pour une entrée 1D $x$ et deux classes (en haut : source $p_S$ ; en bas : cible $p_T$ ; pointillés : frontière de décision optimale). Le décalage des covariables déplace $p(x)$ en laissant $p(y \mid x)$ et la vraie frontière fixes ; le décalage des étiquettes modifie les probabilités a priori $p(y)$ à $p(x \mid y)$ fixé (déplaçant la frontière de Bayes vers la classe devenue plus rare) ; le décalage de concept modifie directement $p(y \mid x)$.](../img/mdl-clf-shift-types.svg)

<!--en:02b268f9-->
### Décalage des covariables, décalage des étiquettes et décalage de concept

<!--en:14b9ab62-->
1. **Décalage des covariables ($p(y \mid \mathbf{x})$ invariant) :** naturel chaque fois que $\mathbf{x}$ cause $y$. Supposons que nous entraînions un classifieur chat-contre-chien sur de vraies photographies (:numref:`fig_cat-dog-train`) et que nous le déployions sur des dessins animés (:numref:`fig_cat-dog-test`). Un chat de dessin animé reste un chat ($p(y \mid \mathbf{x})$ est inchangé), mais la loi marginale des entrées $p(\mathbf{x})$ s'est déplacée vers une nouvelle région de l'espace des pixels. Bien que la vraie frontière de Bayes n'ait pas bougé, un modèle mal spécifié ou de capacité limitée ajusté sur les photos sources concentrera son exactitude là où $p_S(\mathbf{x})$ est dense et pourra échouer lourdement là où réside $p_T(\mathbf{x})$.

<!--en:883103e9-->
2. **Décalage des étiquettes ($p(\mathbf{x} \mid y)$ invariant) :** naturel chaque fois que $y$ cause $\mathbf{x}$ : par exemple, les maladies causent les symptômes, de sorte que lors d'une épidémie de grippe la prévalence $p(y)$ de la grippe bondit tandis que la distribution des symptômes $p(\mathbf{x} \mid y)$ chez un patient grippé demeure inchangée. D'après le théorème de Bayes, $p(y \mid \mathbf{x}) \propto p(\mathbf{x} \mid y)\,p(y)$, si bien qu'une variation des probabilités a priori des classes déplace la frontière de décision optimale. Corriger un décalage des étiquettes ne demande d'estimer que $q$ rapports de probabilités a priori de classes au lieu d'un rapport de densités en grande dimension sur $\mathbf{x}$.

<!--en:d27cd01c-->
3. **Décalage de concept ($p(y \mid \mathbf{x})$ varie) :** la signification même de l'étiquette évolue selon la géographie ou l'époque, qu'il s'agisse des noms régionaux désignant les boissons gazeuses selon les comtés américains (:numref:`fig_popvssoda`), de l'évolution de critères diagnostiques ou des intentions d'achat saisonnières.

<!--en:9dd3d137-->
![Images sources d'entraînement pour la classification chat contre chien : photographies (illustrations : Lafeez Hossain / 500px / Getty Images ; ilkermetinkursova / iStock / Getty Images Plus ; GlobalP / iStock / Getty Images Plus ; Musthafa Aboobakuru / 500px / Getty Images).](../img/cat-dog-train.png)

<!--en:8426f49e-->
![Images cibles de déploiement pour la classification chat contre chien : dessins animés (illustrations : SIBAS_minich / iStock / Getty Images Plus ; Ghrzuzudu / iStock / Getty Images Plus ; id-work / DigitalVision Vectors / Getty Images ; Yime / iStock / Getty Images Plus).](../img/cat-dog-test.png)

<!--en:77daf79b-->
![Décalage de concept géographique : le mot le plus courant pour désigner une boisson gazeuse sucrée (« pop », « soda » ou « coke ») dans les comtés des États-Unis (CC-BY : Alan McConchie, PopVsSoda.com).](../img/popvssoda.png)

<!--en:8bbdf031-->
## Correction du décalage des covariables

<!--en:2dbf84a4-->
### Poids d'importance

<!--en:7dbd49dc-->
En déploiement, nous souhaitons minimiser le *risque cible* $R_T[f] = \mathbb{E}_{(\mathbf{x}, y) \sim p_T}[l(f(\mathbf{x}), y)]$. Sous un décalage des covariables ($p_T(y \mid \mathbf{x}) = p_S(y \mid \mathbf{x}) = p(y \mid \mathbf{x})$), dès lors que le support source couvre la cible ($p_S(\mathbf{x}) > 0$ partout où $p_T(\mathbf{x}) > 0$), multiplier et diviser par $p_S(\mathbf{x})$ réécrit le risque cible comme une espérance sous la distribution *source* :cite:`Shimodaira.2000` :

<!--en:7e4604f3-->
où $\beta(\mathbf{x}) = p_T(\mathbf{x}) / p_S(\mathbf{x})$ est le *poids d'importance* de l'entrée $\mathbf{x}$. Approcher l':eqref:`eq_covariate-shift-identity` sur nos $n$ exemples sources étiquetés conduit à la *minimisation du risque empirique pondéré* :

<!--en:6c77d41e-->
Remarquez pourquoi le *recouvrement des supports* ($p_S(\mathbf{x}) > 0$ partout où $p_T(\mathbf{x}) > 0$) est indispensable : si une jeune pousse médicale prélève des échantillons sanguins pathologiques auprès de patients âgés et des échantillons témoins sains exclusivement auprès d'étudiants de 20 ans, aucune repondération ne pourra jamais fabriquer des témoins sains âgés là où $p_S(\mathbf{x}) = 0$. Même lorsque les supports se recouvrent, des rapports extrêmes dans la queue droite (:numref:`fig_mdl-clf-density-ratio`) peuvent amener une poignée de points à dominer la somme, faisant s'effondrer la *taille d'échantillon effective* $n_{\textrm{eff}} = (\sum_i \beta_i)^2 / \sum_i \beta_i^2$ ; tronquer les poids à un plafond $\min(\beta_i, c)$ introduit un léger biais en échange d'une valeur nettement accrue de $n_{\textrm{eff}}$.

<!--en:9794efd0-->
![Densité source $p_S = \mathcal{N}(0, 1)$, densité cible décalée $p_T = \mathcal{N}(2, 1)$ (en haut), et poids d'importance résultant $\beta(x_1) = p_T(x_1)/p_S(x_1) = e^{2x_1 - 2}$ en échelle logarithmique avec seuil d'écrêtage $c = 5$ (en bas).](../img/mdl-clf-density-ratio.svg)

<!--en:6d35b765-->
### Estimation des poids par un classifieur de domaine

<!--en:35625807-->
Comment estimer $\beta(\mathbf{x}) = p_T(\mathbf{x}) / p_S(\mathbf{x})$ sans estimer séparément des densités $p_S$ et $p_T$ en grande dimension ? Réunissons les $n$ entrées sources (affectées de l'étiquette de domaine $z = 0$) et $m$ entrées cibles non étiquetées (affectées de l'étiquette de domaine $z = 1$), puis entraînons un *classifieur de domaine* binaire par régression logistique $P(z = 1 \mid \mathbf{x}) = \sigma(h(\mathbf{x}))$ de logit $h(\mathbf{x})$. D'après le théorème de Bayes,

<!--en:c38897ee-->
En omettant le facteur constant $n/m$ (qui multiplie l'objectif sans déplacer son minimiseur), il nous suffit de pondérer chaque exemple source par $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ (ou $\min(\exp(h(\mathbf{x}^{(i)})), c)$).

<!--en:d96af1fd-->
Ce classifieur de domaine remplit une seconde fonction : il nous indique s'il existe effectivement un décalage à corriger. Si $p_T(\mathbf{x}) = p_S(\mathbf{x})$, rien ne distingue les entrées sources des entrées cibles et, sur des entrées réunies n'ayant pas servi à son entraînement, le classifieur de domaine plafonne au niveau du hasard ($1/2$ lorsque $n = m$). Une exactitude nettement supérieure au hasard prouve donc que les entrées ont dérivé. Ce contrôle est appelé *test à deux échantillons par classifieur* :cite:`Lopez-Paz.Oquab.2017`. Le décalage des étiquettes dispose d'un test encore plus économique : exécuter le classifieur déployé sur les entrées cibles non étiquetées et comparer la fréquence de prédiction de chaque classe aux fréquences analogues mesurées sur les données sources de validation. Un système en production devrait surveiller ces deux indicateurs, car un décalage doit être repéré avant de pouvoir être corrigé.

<!--en:d6423074-->
### Un exemple en deux dimensions

<!--en:75ff9b02-->
Observons comment la repondération par classifieur de domaine sauve un classifieur linéaire sur un problème 2D où $p_S = \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$, $p_T = \mathcal{N}((2, 0)^\top, \mathbf{I}_2)$ et où la vraie étiquette vaut $y = \mathbf{1}(x_2 > \frac{1}{2}x_1^2 - 1)$. Comme la vraie frontière parabolique s'incurve vers le haut, la meilleure frontière linéaire au voisinage de $(0, 0)$ est presque horizontale et échoue lamentablement près de $(2, 0)$. Nous générons $n = 1{,}000$ points sources et $1{,}000$ points cibles, ajustons le classifieur de domaine logistique $h(\mathbf{x})$ afin d'estimer $\beta_i = \exp(h(\mathbf{x}^{(i)}))$, puis comparons les régressions logistiques non pondérée, pondérée par l'importance et écrêtée ($c = 5$) :

<!--en:acd3485d-->
Notre unique brique d'apprentissage est la régression logistique pondérée entraînée par descente de gradient. D'après la :numref:`subsec_softmax_and_derivatives`, le gradient de l'entropie croisée par rapport au logit est le résidu $\sigma(\mathbf{w}^\top \mathbf{x} + b) - y$, de sorte que pondérer l'exemple $i$ par $\beta_i$ revient simplement à multiplier son résidu par $\beta_i$.

<!--en:0bc3bb7a-->
Nous réunissons d'abord `X_src` (étiquette de domaine $z = 0$) et `X_tgt` ($z = 1$) pour entraîner notre classifieur de domaine `(w_h, b_h)` via `fit_logreg`, comparons le logit appris $h(\mathbf{x})$ au log-rapport gaussien analytique $2x_1 - 2$, et inspectons les poids d'importance sources `beta` obtenus ainsi que leur taille d'échantillon effective `ess`. Les dernières lignes tirent de nouvelles entrées sources et cibles et mesurent la fréquence à laquelle le classifieur de domaine parvient à les distinguer :

<!--en:48c2ce96-->
Sur de nouvelles entrées, le classifieur de domaine sépare la source de la cible avec une exactitude d'environ $0.84$, contre $0.50$ au hasard ; ce décalage est donc aisé à détecter. Aucun classifieur ne saurait faire mieux ici : les deux lois gaussiennes ne différant que par la moyenne de $x_1$, la règle optimale est $x_1 > 1$, qui voit juste avec probabilité $\Phi(1) \approx 0.84$, où $\Phi$ désigne la fonction de répartition de la loi normale centrée réduite.

<!--en:5a179b8b-->
Nous entraînons ensuite `fit_logreg` sur les données sources étiquetées `(X_src, y_src)` selon trois schémas de pondération (`'unweighted'`, poids d'importance bruts `'weighted'` et poids écrêtés `'clipped'` à $5$), puis évaluons l'exactitude de chaque classifieur sur `X_tgt` et `X_src` :

<!--en:4fdaaa71-->
Pour visualiser pourquoi la repondération apporte un gain aussi spectaculaire, nous traçons les nuages de points cible et source (en proportionnant l'aire de chaque marqueur source à `beta`) aux côtés de la vraie parabole $x_2 = \frac{1}{2}x_1^2 - 1$ et des frontières de décision linéaires `'unweighted'` et `'weighted'` :

<!--en:4f073357-->
Observez le résultat : sur le nuage cible décalé, l'entraînement non pondéré plafonne à $\sim 50\%$–$60\%$ (moins bien que la prédiction constante de la classe majoritaire à $\sim 70\%$), tandis que la repondération d'importance incline la frontière de décision linéaire le long de la branche droite de la parabole et porte l'exactitude cible à $\sim 95\%$ avec *zéro* étiquette cible.

<!--en:e87f632d-->
On aurait tort d'en conclure qu'il faut systématiquement repondérer sous un décalage des covariables. La repondération a été décisive ici parce qu'une droite ne peut épouser une parabole : le modèle est mal spécifié et doit choisir où concentrer son exactitude. Un modèle assez flexible pour ajuster $p(y \mid \mathbf{x})$ partout où la source dispose de données n'y gagne rien, puisque les objectifs pondéré et non pondéré partagent alors le même minimiseur :cite:`Shimodaira.2000`. Les réseaux profonds sont proches de ce régime. Une fois entraînés jusqu'à une faible perte d'entraînement, l'effet des poids d'importance s'estompe :cite:`Byrd.Lipton.2019` et, sur le banc d'essai WILDS réunissant des décalages réels, les méthodes conçues pour le décalage de distribution surpassent rarement la simple minimisation du risque empirique :cite:`Koh.Sagawa.Marklund.ea.2021`. En pratique, on répond surtout au décalage des covariables en entraînant sur des données plus variées et par réglage fin sur quelques exemples cibles étiquetés.

<!--en:7021f174-->
## Correction du décalage des étiquettes

<!--en:019d54c4-->
Sous un décalage des étiquettes ($p_T(\mathbf{x} \mid y) = p_S(\mathbf{x} \mid y)$ tandis que les proportions de classes $p_T(y) \neq p_S(y)$ dérivent), la même identité de pondération d'importance pondère chaque exemple source de classe $y$ par le rapport des probabilités a priori $\beta(y) = p_T(y) / p_S(y)$. Comme $p_S(y)$ est connu à partir des étiquettes d'entraînement, toute la difficulté se résume à estimer les proportions de classes cibles $\mathbf{p}_T \in \mathbb{R}^q$ à partir de données cibles *non étiquetées*.

<!--en:b0619740-->
### Estimation des proportions cibles par la matrice de confusion

<!--en:4b05189b-->
Soit $\mathbf{C} \in \mathbb{R}^{q \times q}$ la matrice de confusion normalisée par colonne de notre classifieur source introduite dans la :numref:`sec_softmax_scratch`, de coefficients $C_{ij} = P_S(\hat{c} = i \mid y = j)$ estimés sur des données sources de validation étiquetées. Comme $\hat{c}$ ne dépend que de $\mathbf{x}$ et que $p(\mathbf{x} \mid y)$ est invariant sous un décalage des étiquettes, l'égalité $P_T(\hat{c} = i \mid y = j) = C_{ij}$ demeure vraie sur le domaine cible. D'après la formule des probabilités totales, le vecteur $\boldsymbol{\mu} \in \mathbb{R}^q$ des fréquences de classes prédites sur les entrées cibles non étiquetées vérifie :cite:`Saerens.Latinne.Decaestecker.2002,Lipton.Wang.Smola.2018`

<!--en:46921c63-->
Dès que $\mathbf{C}$ est inversible (ce qui est garanti si le classifieur identifie correctement plus de la moitié de chaque classe, $C_{jj} > 1/2$ ; voir l'exercice :exref:`ex_environment-and-distribution-shift-label-shift-system`), la résolution du système linéaire $q \times q$ $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ restitue les proportions inconnues des classes cibles sans la moindre étiquette cible. Qui plus est, si les probabilités prédites par le classifieur source approchent la loi a posteriori source $p_S(y \mid \mathbf{x})$ (exigence plus forte que la calibration de la classe dominante étudiée dans la :numref:`sec_classification`), la règle de Bayes adapte immédiatement ses prédictions au domaine cible, sans réentraînement, en ajoutant au logit de chaque classe le décalage des log-probabilités a priori $\log(\hat{p}_T(y) / p_S(y))$.

<!--en:26d47f84-->
Testons l'inversion de la matrice de confusion et l'ajustement bayésien des logits sur Fashion-MNIST. Nous entraînons d'abord `d2l.SoftmaxRegression` sur le jeu d'entraînement équilibré, puis recueillons ses logits de validation `O`, les étiquettes `y` et les classes prédites `pred = O.argmax(axis=1)` :

<!--en:6604117c-->
Nous partageons ensuite aléatoirement les $10{,}000$ exemples de validation entre un jeu de validation source `src` de $5{,}000$ images (servant à estimer la matrice de confusion $10 \times 10$ normalisée par colonne `C`) et une réserve cible `pool` dans laquelle nous tirons un jeu cible déséquilibré `tgt` où $50\%$ des vêtements sont des chemises ($400$ chemises et $45$ exemples de chacune des autres classes), avant de résoudre `p_hat = np.linalg.solve(C, mu)` à partir des fréquences de prédiction cibles non étiquetées `mu` :

<!--en:3840b3cf-->
Enfin, nous adaptons les prédictions du classifieur à la distribution cible estimée en ajoutant le décalage des log-probabilités a priori `log_w = np.log(np.maximum(p_hat, 1e-6) / 0.1)` aux logits cibles `O[tgt]` et en comparant l'exactitude cible avant et après ajustement :

<!--en:189e12b9-->
Bien que le classifieur brut ne prédise « chemise » que sur $\sim 20\%$–$40\%$ des images cibles (dispersant le reste parmi des hauts d'apparence voisine), $\mathbf{C}^{-1}\boldsymbol{\mu}$ démêle cette confusion pour restituer une proportion de chemises proche de la vraie valeur $0.50$ (typiquement à quelques centièmes près, parfois jusqu'à près d'un dixième), et l'ajout de $\log(\hat{\mathbf{p}}_T / 0.1)$ aux logits relève l'exactitude cible d'environ 5 à 15 points de pourcentage sans aucune étiquette cible ni le moindre pas de gradient.

<!--en:2bef31d8-->
## Décalage de concept et rétroaction

<!--en:d7ef2ea8-->
Lorsqu'un *décalage de concept* modifie $p(y \mid \mathbf{x})$ elle-même, les étiquettes historiques deviennent caduques et aucune repondération d'importance des anciennes données ne saurait enseigner la nouvelle règle d'étiquetage ; un suivi continu sur un flux régulier d'exemples fraîchement étiquetés ainsi qu'un réglage fin ou un réentraînement périodiques sont indispensables.

<!--en:a75b302b-->
Une vigilance accrue s'impose lorsque les prédictions d'un modèle déclenchent des *actions qui façonnent les futures données d'entraînement* (on parle de *prédiction performative* et de *boucles de rétroaction*). En police prédictive (:numref:`fig_mdl-clf-feedback-loop`), dépêcher des patrouilles supplémentaires dans les quartiers où la criminalité prédite est élevée entraîne l'enregistrement d'un plus grand nombre d'incidents sur place ; réinjecter ces statistiques d'interpellations biaisées dans le cycle d'entraînement suivant renforce la prévision initiale dans une boucle d'emballement. Briser ou auditer de telles boucles exige une exploration aléatoire ou une collecte de données indépendante, franchissant la frontière entre l'apprentissage supervisé passif et l'*apprentissage par renforcement* (:numref:`chap_reinforcement_learning`).

<!--en:d7b0ea77-->
![Une boucle de rétroaction divergente en police prédictive : les prédictions du modèle orientent le déploiement des patrouilles, la présence policière détermine où les incidents sont constatés, et les incidents enregistrés forment le jeu de données d'entraînement suivant.](../img/mdl-clf-feedback-loop.svg)

<!--en:30ac03ff-->
## Résumé

<!--en:40d9f9d1-->
S'adapter à un environnement de déploiement non étiqueté est impossible sans une invariance structurelle reliant la source $p_S(\mathbf{x}, y)$ et la cible $p_T(\mathbf{x}, y)$, selon les trois régimes du décalage des covariables ($p(y \mid \mathbf{x})$ fixe tandis que $p(\mathbf{x})$ dérive), du décalage des étiquettes ($p(\mathbf{x} \mid y)$ fixe tandis que $p(y)$ dérive) ou du décalage de concept ($p(y \mid \mathbf{x})$ dérive). Sous un décalage des covariables à supports chevauchants, pondérer les pertes sources par $\beta(\mathbf{x}) = p_T(\mathbf{x})/p_S(\mathbf{x}) \propto \exp(h(\mathbf{x}))$, estimé à l'aide d'un classifieur de domaine logistique séparant les entrées sources des entrées cibles non étiquetées, aligne les modèles mal spécifiés sur le risque cible. Sous un décalage des étiquettes, inverser la matrice de confusion source via $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ restitue les proportions de classes cibles à partir des prédictions cibles non étiquetées et adapte directement des logits calibrés par ajout de $\log(\hat{\mathbf{p}}_T/\mathbf{p}_S)$. Lorsque le décalage de concept ou des boucles de rétroaction induites par les décisions modifient l'environnement lui-même, une repondération passive ne suffit plus : les systèmes déployés ont besoin de nouvelles étiquettes cibles et d'une exploration indépendante.

<!--en:2294243a-->
## Exercices

<!--en:efe39533-->
1. **Support manquant.** Supposons que $p_S(\mathbf{x}) = 0$ sur une région $\mathcal{A}$ de l'espace des entrées ayant une probabilité $\pi > 0$ sous la loi cible, et que $p_S(\mathbf{x}) > 0$ partout ailleurs. Posons $\beta(\mathbf{x}) = p_T(\mathbf{x})/p_S(\mathbf{x})$ hors de $\mathcal{A}$.
    1. Montrez que le risque source pondéré $\mathbb{E}_{(\mathbf{x}, y) \sim p_S}[\beta(\mathbf{x})\, l(f(\mathbf{x}), y)]$ est égal au risque cible amputé de la contribution de $\mathcal{A}$. Exprimez le terme manquant sous la forme du produit de $\pi$ par une espérance conditionnelle.
    1. Expliquez pourquoi aucun choix de poids sur les exemples sources ne permet de récupérer ce terme manquant. Construisez deux modèles qui coïncident hors de $\mathcal{A}$ et présentent le même risque source pondéré mais des risques cibles distincts.

<!--en:56d1269d-->
1. [code] **Quand la repondération échoue.** Le code de la :numref:`subsec_covariate-shift-correction` (`fit_logreg`, `X_src`, `X_tgt`, `label`) place la moyenne cible en $(2, 0)$. Faites varier la moyenne cible en $(s, 0)$ pour $s \in \{0, 0.5, 1, 2, 3, 4, 6\}$, en maintenant $n = 1000$ et la règle d'étiquetage inchangés.
    1. Pour chaque valeur de $s$, rapportez l'exactitude du classifieur de domaine $h$ sur des données réunies mises de côté, et interprétez sa croissance avec $s$ en termes de détectabilité du décalage.
    1. Pour chaque $s$, relevez l'exactitude cible des modèles non pondéré, pondéré et écrêté ($c = 5$), ainsi que de la règle prédisant systématiquement la classe cible majoritaire. Expliquez pourquoi l'exactitude cible ne suffit pas à elle seule à déterminer si la repondération a fonctionné pour un grand $s$.
   :exlabel:`ex_environment-and-distribution-shift-when-reweighting-fails`

<!--en:0c928452-->
1. **Le système linéaire du décalage des étiquettes.** Soit $\mathbf{C}$ la matrice de confusion normalisée par colonne de l':eqref:`eq_label-shift-system`.
    1. Montrez que $\mathbf{C}$ est inversible dès que $C_{jj} > \frac{1}{2}$ pour toute classe $j$. Indication : supposez que $\mathbf{v}^\top \mathbf{C} = \mathbf{0}$ pour un certain $\mathbf{v} \neq \mathbf{0}$, considérez la colonne $j$ maximisant $|v_j|$ et utilisez le fait que la somme des coefficients de la colonne vaut 1.
    1. Donnez un exemple de classifieur pour lequel $\mathbf{C}$ est singulière, et précisez ce que $\boldsymbol{\mu}$ peut malgré tout révéler au sujet de $\mathbf{p}_T$ dans ce cas.
    1. Pour deux classes, montrez qu'une erreur $\delta$ sur la proportion $\mu_1$ de prédictions positives modifie la proportion estimée de cas positifs de $\delta/(C_{11} - C_{10})$. À l'aide de l'erreur type $\sqrt{\mu_1 (1 - \mu_1)/m}$ d'une proportion estimée sur $m$ entrées cibles, déterminez le nombre d'entrées cibles requis dans l'exemple de dépistage pour atteindre une erreur type de 0,01 sur la proportion estimée de patients malades. Répétez le calcul pour un test moins performant vérifiant $C_{11} = 0.6$ et $C_{10} = 0.4$ sur la même population.
   :exlabel:`ex_environment-and-distribution-shift-label-shift-system`

<!--en:1b4b48e6-->
1. [code] **Poids appris face aux vrais poids.** ● Reprenez le balayage de l'exercice :exref:`ex_environment-and-distribution-shift-when-reweighting-fails` sur les moyennes cibles $(s, 0)$.
    1. Établissez le vrai log-rapport $\log(p_T(\mathbf{x})/p_S(\mathbf{x}))$ en fonction de $s$, et comparez-le à la fonction apprise $h$ pour chaque $s$. Expliquez comment le classifieur de domaine peut atteindre une forte exactitude à grand $s$ tout en ayant $h$ très éloigné du vrai log-rapport.
    1. Montrez que, sous la loi source, les vrais poids vérifient $\mathbb{E}[\beta(\mathbf{x})] = 1$ et $\mathbb{E}[\beta(\mathbf{x})^2] = e^{s^2}$, de sorte que pour un grand $n$ leur taille d'échantillon effective vaut environ $n e^{-s^2}$. Évaluez cette quantité pour $n = 1000$ et $s = 1, 2, 3$.
    1. Pour chaque $s$, calculez la taille d'échantillon effective des vrais poids et celle des poids appris sur l'échantillon source observé. Expliquez pourquoi en $s = 2$ la valeur empirique est généralement bien supérieure à $1000\, e^{-4} \approx 18$, et ce qu'il faut en déduire quant à l'appréciation de la fiabilité d'un ajustement repondéré au vu du seul échantillon. L'écrêtage en $c = 5$ remédie-t-il à ce manque d'exemples effectifs ?
   :exlabel:`ex_environment-and-distribution-shift-learned-true-weights`

<!--en:1ddf9dad-->
1. **Hypothèses de décalage face aux données non étiquetées.** ● Dans un domaine source binaire, $p_S(y = 1) = p_S(y = 0) = \frac{1}{2}$, et l'entrée scalaire vérifie $x \mid y = 1 \sim \mathcal{N}(1, 1)$ et $x \mid y = 0 \sim \mathcal{N}(-1, 1)$. On a donc $p_S(y = 1 \mid x) = 1/(1 + \exp(-2x))$. Les entrées cibles non étiquetées suivent le mélange

   $$p_T(x) = 0.8\, \mathcal{N}(x; 1, 1) + 0.2\, \mathcal{N}(x; -1, 1).$$

    1. Supposez un décalage des étiquettes. Donnez $p_T(y = 1)$ ainsi que le seuil sur $x$ du classifieur cible optimal au sens de Bayes.
    1. Supposez au contraire un décalage des covariables produisant la même marginale $p_T(x)$. Calculez numériquement $p_T(y = 1)$ et donnez le seuil optimal au sens de Bayes.
    1. Déduisez de vos résultats pourquoi aucune statistique calculée sur l'échantillon cible non étiqueté ne permet de trancher laquelle des deux corrections de cette section s'applique.

<!--en:df536fb8-->
[Discussions](https://d2l.discourse.group/t/105)

<!--en:2b5f0b30-->
Environnement et décalage de distribution : covariables, étiquettes et concept<br>**factorisations jointes · décalage des covariables · pondération par rapport de densités · classifieur de domaine · inversion du décalage des étiquettes · boucles de rétroaction**

<!--en:2dfa0987-->
::: {.slide title="Quand une forte exactitude en test s'effondre en production"}

<!--en:94f4a38d-->
[L'écart au déploiement]{.kicker}

<!--en:a0f00715-->
Toutes les garanties statistiques de §{chap_classification_generalization} supposaient que les données de déploiement provenaient exactement de la même distribution $p_S(\mathbf{x}, y)$ que les partitions d'entraînement et de test. En pratique, la distribution en déploiement $p_T(\mathbf{x}, y)$ dérive sans cesse :

<!--en:a0c9122d-->
- **Décalages passifs et actifs :** renouvellement des caméras et scanners hospitaliers (photos $\to$ dessins), épidémies saisonnières modifiant brusquement la prévalence, et règles de décision déployées suscitant une adaptation stratégique humaine (*loi de Goodhart* : accorder des prêts aux porteurs de richelieus incite les candidats à changer de chaussures sans réduire le risque de défaut).

<!--en:cb8fed40-->
::: {.slide title="Pourquoi l'adaptation sans étiquettes exige des hypothèses d'invariance"}

<!--en:09e25449-->
[Impossibilité d'un transfert sans hypothèse]{.kicker}

<!--en:d69db0cf-->
En déploiement, on observe des exemples **sources** étiquetés $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n \sim p_S(\mathbf{x}, y)$ et des entrées **cibles non étiquetées** $\{\tilde{\mathbf{x}}^{(j)}\}_{j=1}^m \sim p_T(\mathbf{x})$ :

<!--en:7899ced6-->
- **Contre-exemple d'inversion antagoniste des étiquettes :** soit $p_T(\mathbf{x}) = p_S(\mathbf{x})$, tandis que les étiquettes conditionnelles s'échangent secrètement du jour au lendemain ($p_T(y = \text{cat} \mid \mathbf{x}) = p_S(y = \text{dog} \mid \mathbf{x})$).

<!--en:3d84c082-->
- **Non-identifiabilité à partir d'entrées non étiquetées :** comme $p_T(\mathbf{x}) = p_S(\mathbf{x})$, aucun test portant sur les entrées cibles non étiquetées ne peut détecter l'échange (exactitude source de $100\%$ $\to 0\%$ d'exactitude cible).

<!--en:e43a2351-->
::: {.slide title="Deux factorisations définissent trois régimes de décalage"}

<!--en:7405723d-->
[Taxonomie du décalage de distribution]{.kicker}

<!--en:6a97d696-->
Toute loi jointe $p(\mathbf{x}, y)$ se factorise selon deux directions causales :

<!--en:a3d5fbba-->
- **Décalage des covariables ($\mathbf{x} \to y$) :** $p(\mathbf{x})$ dérive tandis que $p(y \mid \mathbf{x})$ reste invariant (p. ex., photos $\to$ dessins).

<!--en:9bb1fb78-->
- **Décalage des étiquettes ($y \to \mathbf{x}$) :** $p(y)$ dérive tandis que $p(\mathbf{x} \mid y)$ reste invariant (p. ex., pic hivernal de grippe).

<!--en:9cd2161c-->
- **Décalage de concept :** la règle conditionnelle $p(y \mid \mathbf{x})$ dérive elle-même dans l'espace ou le temps (« soda » face à « pop »).

<!--en:bc394a6a-->
::: {.slide title="Comparer géométriquement les trois régimes de décalage"}

<!--en:08a4baa3-->
[Densités d'entrée 1D et frontières optimales de Bayes]{.kicker}

<!--en:909db329-->
Densités jointes $p(x, y)$ source (en haut) et cible (en bas) ; la ligne pointillée marque la frontière optimale de Bayes :

<!--en:96f65616-->
- **Décalage des covariables (à gauche) :** $p(x)$ se décale vers la droite alors que $p(y \mid x)$ et la frontière de Bayes restent fixes, mais un modèle mal spécifié ajusté là où $p_S(x)$ est dense peut échouer là où vit $p_T(x)$.

<!--en:c3af0068-->
- **Décalage des étiquettes (au centre) et décalage de concept (à droite) :** modifier $p(y)$ déplace la frontière vers la classe plus rare via $p(y \mid x) \propto p(x \mid y)p(y)$ ; le décalage de concept altère directement $p(y \mid x)$.

<!--en:b12f28a4-->
::: {.slide title="Décalage des covariables face au décalage des étiquettes en détail"}

<!--en:4f8a2437-->
[Pourquoi les modèles mal spécifiés ont besoin d'une repondération]{.kicker}

<!--en:28d2d95a-->
- **Décalage des covariables ($p(y \mid \mathbf{x})$ fixé) :** si $\mathcal{F}$ contenait la vraie loi $p(y \mid \mathbf{x})$, un ajustement sur une infinité de données sources serait optimal partout. Un modèle limité (une droite face à une frontière courbe) sacrifie au contraire l'exactitude là où $p_S(\mathbf{x})$ est faible.

<!--en:62049350-->
- **Décalage des étiquettes ($p(\mathbf{x} \mid y)$ fixé) :** l'adaptation ne requiert que les **$q$ proportions de classes** $p_T(y)$, et non un rapport de densités sur $\mathbb{R}^d$.

<!--en:ff172ae8-->
::: {.slide title="Décalage de concept : quand la règle d'étiquetage se déplace"}

<!--en:cb46dc40-->
[Dérive géographique et temporelle]{.kicker}

<!--en:2a51ddf3-->
- **Évolution sémantique des étiquettes :** sous un décalage de concept, la loi conditionnelle $p(y \mid \mathbf{x})$ change elle-même : des caractéristiques identiques de boisson correspondent à `"pop"` dans le Midwest, `"soda"` dans le Nord-Est et `"coke"` dans le Sud des États-Unis.

<!--en:6453997c-->
- **Pourquoi des entrées non étiquetées ne suffisent pas :** lorsque $p(y \mid \mathbf{x})$ dérive sans modifier $p(\mathbf{x})$, les étiquettes historiques sont périmées ; s'adapter impose de recueillir en continu un flux de nouvelles étiquettes cibles en vue d'un réglage fin ou d'un réentraînement du modèle.

<!--en:8a275c23-->
::: {.slide title="Pondération d'importance sous décalage des covariables"}

<!--en:a81010f9-->
[Aligner l'entraînement source sur le risque cible]{.kicker}

<!--en:ef9f61c4-->
Sous un décalage des covariables ($p_T(y \mid \mathbf{x}) = p_S(y \mid \mathbf{x}) = p(y \mid \mathbf{x})$) avec recouvrement des supports ($p_S(\mathbf{x}) > 0$ partout où $p_T(\mathbf{x}) > 0$), le risque cible se réécrit comme une espérance pondérée sous $p_S$ (Shimodaira, 2000) :

<!--en:c25c175a-->
- **ERM pondérée :** sur $n$ exemples sources étiquetés, minimiser $\frac{1}{n}\sum_{i=1}^n \beta_i\,l(f(\mathbf{x}^{(i)}), y^{(i)})$.

<!--en:792928be-->
::: {.slide title="Recouvrement des supports, explosion en queue droite et écrêtage"}

<!--en:f868944a-->
[Variance et taille d'échantillon effective]{.kicker}

<!--en:8cbc7d28-->
La pondération d'importance se heurte à deux écueils statistiques fondamentaux :

<!--en:6fff7f6c-->
- **Support manquant ($p_S(\mathbf{x}) = 0$ là où $p_T(\mathbf{x}) > 0$) :** si les témoins sources n'incluent que des sujets de 20 ans alors que les patients cibles ont 70 ans, $\beta(\mathbf{x})$ n'est pas défini et aucune repondération de sujets de 20 ans ne peut créer des données de sujets de 70 ans.

<!--en:3471f16d-->
- **Explosion des poids et taille d'échantillon effective ($n_{\text{eff}}$) :** pour $p_S = \mathcal{N}(0,1)$ et $p_T = \mathcal{N}(2,1)$, $\beta(x_1) = e^{2x_1 - 2}$ atteint $55$ en $x_1 = 3$, faisant s'effondrer :
  $$n_{\mathrm{eff}} = \frac{\big(\sum_{i=1}^n \beta_i\big)^2}{\sum_{i=1}^n \beta_i^2} \ll n$$

<!--en:e438db2a-->
- **Écrêtage des poids :** plafonner $\tilde{\beta}_i = \min(\beta_i, c)$ (p. ex., $c = 5$) échange un léger biais contre une forte réduction de variance.

<!--en:136979a0-->
::: {.slide title="Estimer les rapports de densités par un classifieur de domaine"}

<!--en:93c25ad8-->
[Éviter l'estimation de densités en grande dimension]{.kicker}

<!--en:b5d2e64d-->
Plutôt que d'estimer séparément $p_S(\mathbf{x})$ et $p_T(\mathbf{x})$ dans $\mathbb{R}^d$, réunir $n$ entrées sources ($z = 0$) et $m$ entrées cibles non étiquetées ($z = 1$), puis entraîner un **classifieur de domaine** logistique $P(z = 1 \mid \mathbf{x}) = \sigma(h(\mathbf{x}))$ :

<!--en:28df1aa0-->
- **Formule directe du rapport de densités :** $\beta(\mathbf{x}) = \frac{n}{m}\exp(h(\mathbf{x})) \propto \exp(h(\mathbf{x}))$, avec **zéro étiquette cible**.

<!--en:e65227a4-->
::: {.slide title="Banc d'essai 2D de décalage des covariables : configuration"}

<!--en:a50ab8b3-->
[Vraie frontière parabolique sous une gaussienne décalée]{.kicker}

<!--en:b65ccb42-->
Soient $p_S = \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$, $p_T = \mathcal{N}((2, 0)^\top, \mathbf{I}_2)$ et la vraie règle invariante $y = \mathbf{1}(x_2 > \frac{1}{2}x_1^2 - 1)$ :

<!--en:573e3f4a-->
::: {.slide title="Entraîner le classifieur de domaine et les poids d'importance"}

<!--en:a50ab8b3-2-->
[Vraie frontière parabolique sous une gaussienne décalée]{.kicker}

<!--en:748d079d-->
La réunion de `X_src` ($z = 0$) et `X_tgt` ($z = 1$) estime le logarithme du rapport de densités $h(\mathbf{x})$, les poids sources $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ et leur taille d'échantillon effective :

<!--en:729b2237-->
::: {.slide title="Le classifieur de domaine restitue le log-rapport"}

<!--en:a50ab8b3-3-->
[Vraie frontière parabolique sous une gaussienne décalée]{.kicker}

<!--en:3bca8e64-->
- **Log-rapport et écrêtage :** la fonction apprise $h(\mathbf{x}) \approx 2x_1 - 2$ épouse $\log(p_T/p_S)$, tandis que l'écrêtage $\beta_i \le 5$ relève $n_{\mathrm{eff}}$ à $\sim 200$.

<!--en:a8f9c840-->
- **Décalage détecté :** l'exactitude de domaine sur données mises de côté $\approx 0.84$ atteint le plafond de Bayes $\Phi(1) \approx 0.84$ (contre $0.50$ au hasard).

<!--en:fd881cc7-->
::: {.slide title="Régression logistique pondérée par l'importance"}

<!--en:871ff5c1-->
[ERM non pondérée, pondérée par l'importance et écrêtée]{.kicker}

<!--en:71c34a45-->
Pondération du résidu de gradient de chaque exemple source par $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ dans `fit_logreg` :

<!--en:8501e968-->
::: {.slide title="La régression logistique pondérée redresse l'exactitude cible"}

<!--en:871ff5c1-2-->
[ERM non pondérée, pondérée par l'importance et écrêtée]{.kicker}

<!--en:7de4b298-->
La repondération fait passer l'exactitude cible de $\sim 50\%$–$60\%$ à $\sim 95\%$ sans la moindre étiquette cible :

<!--en:5beb1ee8-->
::: {.slide title="Comment les poids d'importance inclinent la frontière linéaire"}

<!--en:cf7f8ecb-->
[Effet géométrique de la correction du décalage des covariables]{.kicker}

<!--en:5a38eb1c-->
Le tracé du nuage source (aire des cercles $\propto \beta_i$), du nuage cible décalé (orange) et des frontières linéaires ajustées explique le bond d'exactitude de $35$ à $45$ points :

<!--en:884d1431-->
- **Frontière linéaire non pondérée (verte) :** épouse le fond de la parabole près de $(0, 0)$ par une droite quasi horizontale ($x_2 \approx -0.6$), classant à tort près de la moitié du nuage cible autour de $(2, 0)$.

<!--en:7b67bb2b-->
- **Frontière pondérée par l'importance (rouge) :** réduit le poids des points proches de $x_1 \le 0$ et accentue ceux de la queue droite ($x_1 > 1$), inclinant la droite le long de la branche droite de la parabole où résident les données cibles.

<!--en:4968e2d5-->
::: {.slide title="Correction du décalage des étiquettes par la matrice de confusion"}

<!--en:3ff023dc-->
[Estimation boîte noire du décalage (BBSE / Saerens et al.)]{.kicker}

<!--en:1a9a84b4-->
Sous un **décalage des étiquettes** ($p_T(\mathbf{x} \mid y) = p_S(\mathbf{x} \mid y)$, $p_T(y) \neq p_S(y)$), comment estimer les proportions cibles inconnues $\mathbf{p}_T \in \mathbb{R}^q$ à partir d'entrées cibles **non étiquetées** ?

<!--en:dc78cf53-->
- **Invariance de la matrice de confusion normalisée par colonne $\mathbf{C}$ :** puisque $p(\mathbf{x} \mid y)$ est invariant, $C_{ij} = P(\hat{c}(\mathbf{x}) = i \mid y = j)$ est identique sur la source et sur la cible.

<!--en:c8fb6fcf-->
- **Formule des probabilités totales sur les prédictions cibles $\boldsymbol{\mu}$ :**
  $$\mu_i = P_T(\hat{c}(\mathbf{x}) = i) = \sum_{j=1}^q C_{ij}\,p_T(y = j) \iff \mathbf{C}\,\mathbf{p}_T = \boldsymbol{\mu}$$

<!--en:3576789e-->
::: {.slide title="Inverser C pour restituer les proportions des classes cibles"}

<!--en:15753c27-->
[Exemple clinique résolu et condition d'inversibilité]{.kicker}

<!--en:45e63f26-->
Dès que $\mathbf{C}$ est inversible (ce qui est garanti si le rappel par classe vérifie $C_{jj} > 1/2$), résoudre $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ restitue les probabilités a priori des classes cibles sans aucune étiquette cible :

<!--en:d0321a42-->
- **Exemple clinique résolu ($90\%$ de sensibilité, $5\%$ de FPR) :** lorsqu'une clinique observe en hiver $\mu_2 = 13.5\%$ d'alertes positives :
  $$0.05(1 - p) + 0.90p = 0.135 \implies 0.85p = 0.085 \implies p = 0.10$$
  démêlant une vraie prévalence grippale de $10\%$ parmi les $4.5\%$ de fausses alertes et $1\%$ de cas manqués.

<!--en:3eae04ad-->
::: {.slide title="Démêler un décalage des étiquettes sur Fashion-MNIST"}

<!--en:e1e70e85-->
[Poussée à 50 % de chemises et ajustement bayésien instantané]{.kicker}

<!--en:02f1364c-->
Estimation de $\mathbf{C}$ sur $5{,}000$ images de validation équilibrées et test sur un jeu cible non étiqueté où **les chemises bondissent de $10\%$ à $50\%$** :

<!--en:e65a3660-->
::: {.slide title="Ajustement bayésien instantané des logits"}

<!--en:e1e70e85-2-->
[Poussée à 50 % de chemises et ajustement bayésien instantané]{.kicker}

<!--en:33175287-->
- **Ajustement bayésien instantané des logits :** ajouter $\log\frac{\hat{p}_T(y)}{p_S(y)}$ au logit de chaque classe relève l'exactitude cible de $\sim 5\text{--}15$ points en zéro pas de gradient.

<!--en:b7e348e3-->
- **Aucun réentraînement :** les poids sources restent figés ; seules évoluent les probabilités a priori des classes.

<!--en:a11dc798-->
::: {.slide title="Décalage de concept et boucles de rétroaction performatives"}

<!--en:a3c2dd61-->
[Quand le modèle façonne son propre environnement]{.kicker}

<!--en:fc31d780-->
Dans les systèmes sociotechniques déployés, les prédictions ne se contentent pas d'observer le monde : elles déclenchent des **actions** qui modifient les futures distributions de données (phénomène de *prédiction performative*) :

<!--en:a471d16c-->
- **Boucle d'emballement en police prédictive :** une criminalité prédite élevée dans le quartier $A$ envoie davantage de patrouilles en $A$ ; cette présence accrue enregistre plus d'infractions mineures en $A$ tout en laissant le quartier $B$ sans surveillance ; réentraîner sur les interpellations enregistrées renforce le biais initial.

<!--en:66418113-->
- **Briser les boucles de rétroaction :** une repondération d'importance passive ne peut corriger des données censurées par les propres décisions du modèle ; l'audit exige une exploration aléatoire (bandits / RL) ou une mesure indépendante des résultats.

<!--en:231ae278-->
::: {.slide title="Vérification des acquis : diagnostiquer et corriger un décalage"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:bd9216d9-->
Vérifier la maîtrise diagnostique et mathématique du décalage de distribution :

<!--en:f09d1907-->
1. **Qualifier les décalages :** indiquer si chaque scénario relève d'un *décalage des covariables*, d'un *décalage des étiquettes* ou d'un *décalage de concept* : *(a)* remplacer une caméra de péage autoroutier par un modèle à contraste accru ; *(b)* une canicule estivale triplant la part des commandes de sandales sur une boutique en ligne ; *(c)* un manuel de psychiatrie révisant les critères diagnostiques d'un trouble.

<!--en:1189f46d-->
2. **Rapport des poids d'importance :** dans l'exemple gaussien 2D où $\beta(\mathbf{x}) = \exp(2x_1 - 2)$, combien de fois plus de poids porte un point source en $(3, 0)$ qu'un point source en $(1, 0)$, et quelle est la taille d'échantillon effective théorique à grand $n$, $n_{\text{eff}} / n = 1 / \mathbb{E}_S[\beta^2]$, pour une distance de décalage $s = 2$ ($\mathbb{E}_S[\beta^2] = e^{s^2}$) ?

<!--en:5e562342-->
3. **Non-identifiabilité sans connaissance causale (exercice 5) :** si les entrées cibles non étiquetées $x$ se décalent vers des valeurs positives, un test statistique sur ces seules entrées non étiquetées peut-il déterminer s'il s'est produit un *décalage des covariables* ou un *décalage des étiquettes* ?

<!--en:667fad3d-->
**Réponses :** **(1)** *(a)* Décalage des covariables ($p(\mathbf{x})$ varie, l'identité du véhicule $p(y\mid\mathbf{x})$ reste fixe) ; *(b)* Décalage des étiquettes ($p(y)$ varie, la photo du produit $p(\mathbf{x}\mid y)$ reste fixe) ; *(c)* Décalage de concept ($p(y\mid\mathbf{x})$ varie). **(2)** $\beta(3,0) = e^4 \approx 54.6$ contre $\beta(1,0) = e^0 = 1$ ($54.6\times$ plus de poids) ; théoriquement, $n_{\mathrm{eff}} \approx n e^{-s^2} = 1000 e^{-4} \approx 18.3$ exemples effectifs. **(3)** Non : exactement la même loi marginale cible $p_T(x)$ peut résulter soit d'un déplacement de $p_T(x)$ à $p(y\mid x)$ fixé (où le seuil optimal reste fixe), soit d'une hausse de $p_T(y=1)$ à $p(x\mid y)$ fixé (où le seuil optimal se déplace). Choisir la bonne correction requiert une connaissance causale du domaine.

<!--en:4da51157-->
::: {.slide title="Résumé : régimes de décalage de distribution et corrections"}

<!--en:27de615d-->
[Résumé de la section]{.kicker}

<!--en:1787017a-->
| Régime de décalage | Facteur invariant | Algorithme de correction | Condition clé et écueil |

<!--en:13851209-->
| **Décalage des covariables** | $p(y \mid \mathbf{x})$ fixe ($p(\mathbf{x})$ dérive) | ERM pondérée avec $\beta(\mathbf{x}) = \frac{p_T(\mathbf{x})}{p_S(\mathbf{x})} \propto \exp(h(\mathbf{x}))$ issu d'un classifieur de domaine logistique | Exige le recouvrement des supports ($p_S > 0$ où $p_T > 0$) ; écrêter $\min(\beta_i, c)$ pour préserver $n_{\mathrm{eff}}$ |

<!--en:699ea068-->
| **Décalage des étiquettes** | $p(\mathbf{x} \mid y)$ fixe ($p(y)$ dérive) | Résoudre $\mathbf{C}\,\hat{\mathbf{p}}_T = \boldsymbol{\mu}$ ; repondérer par $\hat{p}_T(y)/p_S(y)$ ou décaler les logits de $+\log\frac{\hat{p}_T(y)}{p_S(y)}$ | Exige une matrice de confusion source $\mathbf{C}$ inversible (garanti si rappel par classe $C_{jj} > 1/2$) |

<!--en:f2083461-->
| **Décalage de concept** | Aucun ($p(y \mid \mathbf{x})$ dérive) | Suivi continu sur données cibles fraîchement étiquetées + réglage fin / réentraînement périodique | Des entrées cibles non étiquetées ne détectent pas ce décalage si $p(\mathbf{x})$ est inchangé |

<!--en:e8a7654e-->
| **Boucles de rétroaction** | Performatif : les actions modifient $p_T(\mathbf{x}, y)$ | Collecter des données indépendantes non filtrées par le modèle ; exploration aléatoire | Réentraîner sur des journaux censurés par le modèle crée des boucles auto-réalisatrices |
