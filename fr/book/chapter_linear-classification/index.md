<!--en:768360f4-->
# Classification linéaire

<!--en:0bb62bb9-->
Au :numref:`chap_regression`, notre objectif était de prédire une grandeur continue telle que le prix de vente d'une maison. De nombreuses tâches demandent au contraire une catégorie discrète : la photo d'un catalogue en ligne représente une chemise, un manteau ou une sandale, jamais « 5,5 » de quoi que ce soit. Numéroter simplement les catégories de 1 à 10 et appliquer une régression linéaire échoue lourdement, car cela impose un ordre arbitraire comme si un pull se situait à mi-chemin entre un pantalon et une robe, tout en rendant le modèle incapable d'exprimer une incertitude calibrée (« très probablement une chemise, éventuellement un pull »).

<!--en:586df2de-->
Heureusement, la quasi-totalité de notre machinerie d'entraînement pour la régression – chargeurs de données par mini-lots, passes avant vectorisées, différenciation automatique et descente de gradient stochastique (SGD) par mini-lots – se transpose directement à la *classification*. Seuls trois ingrédients changent : nous représentons les catégories non ordonnées par des *vecteurs one-hot*, nous calculons un score linéaire, ou *logit*, par catégorie que nous normalisons à l'aide de la fonction *softmax* en une distribution de probabilité, et nous remplaçons l'erreur quadratique par la *perte d'entropie croisée* (obtenue par maximum de vraisemblance sous un modèle catégoriel d'étiquettes, tout comme l'erreur quadratique découlait d'un bruit gaussien). Presque tous les classifieurs neuronaux de cet ouvrage, jusqu'aux grands modèles de langage, se terminent par cette couche softmax et s'entraînent avec cette fonction de perte.

<!--en:c5bbaa25-->
Nous formulons tout d'abord la régression softmax et la perte d'entropie croisée, établissons son gradient résiduel $\hat{\mathbf{y}} - \mathbf{y}$ et la relions à la théorie de l'information de Shannon (:numref:`sec_softmax`). Nous construisons ensuite un pipeline d'images réutilisable `FashionMNIST` (:numref:`sec_fashion_mnist`) et implémentons la régression softmax à la fois à partir de zéro et de manière concise (:numref:`sec_softmax_scratch`), en diagnostiquant les erreurs au moyen de matrices de confusion et de *gabarits* (templates) appris de taille $28 \times 28$, tout en éliminant le dépassement de capacité (overflow) et le soupassement (underflow) en virgule flottante grâce à une perte log-somme-exp fusionnée.

<!--en:3a0e3086-->
Là où la classification s'écarte nettement de la régression, c'est dans l'*évaluation* et le *déploiement*, qui occupent la seconde moitié du chapitre. L'exactitude brute induit en erreur dès que les exemples positifs sont rares ou que les erreurs entraînent des coûts asymétriques, ce qui motive la précision, le rappel, les seuils sensibles aux coûts et les diagnostics de calibration (:numref:`sec_classification`). Même avec des classes équilibrées, un jeu de test fini comporte des barres d'erreur statistiques qui s'érodent lorsqu'on le réutilise de façon répétée, ce qui nous conduit aux bornes de Hoeffding, au surapprentissage adaptatif et à la théorie de Vapnik-Chervonenkis, ou dimension VC (:numref:`chap_classification_generalization`). Enfin, la :numref:`sec_environment-and-distribution-shift` examine ce qui se produit lorsque les données en déploiement s'écartent de la distribution d'entraînement, en développant la correction du décalage des covariables par pondération d'importance, l'estimation du décalage des étiquettes par matrice de confusion et des parades contre les boucles de rétroaction divergentes.

<!--en:53a3d02e-->
Réseaux de neurones linéaires pour la classification : des logits aux décisions fiables<br>**étiquettes one-hot · softmax · entropie croisée · Fashion-MNIST · calibration · généralisation · décalage de distribution**

<!--en:f8833c6b-->
::: {.slide title="Pourquoi la classification exige sa propre perte et ses propres diagnostics"}

<!--en:1f3b154f-->
[Le défi central]{.kicker}

<!--en:6846f0a9-->
Prédire une catégorie discrète non ordonnée ($y \in \{1, \ldots, q\}$) s'écarte de la régression continue sur trois points fondamentaux :

<!--en:a88f331f-->
- **Des codes entiers arbitraires déforment la géométrie :** numéroter dix vêtements de $1$ à $10$ sous une perte quadratique pénalise t-shirt ($1$) $\to$ bottine ($10$) $81\times$ plus que t-shirt ($1$) $\to$ pantalon ($2$).

<!--en:8b78f045-->
- **L'exactitude brute masque les défaillances asymétriques :** avec une prévalence de maladie de $1\%$, prédire systématiquement *sain* affiche $99\%$ d'exactitude tout en détectant $0\%$ des patients malades.

<!--en:3f28b9a2-->
- **Un jeu de test ne garantit que sa propre distribution :** un modèle linéaire à $85\%$ d'exactitude sur la source peut s'effondrer à $\sim 50\%$ sous un décalage de distribution en déploiement.

<!--en:5ab41206-->
::: {.slide title="De la régression à la classification : ce qui change"}

<!--en:a1c79e72-->
[La recette de modélisation]{.kicker}

<!--en:416c0c4a-->
Le pipeline d'entraînement de la régression – chargeurs de mini-lots, GEMM vectorisée, différenciation automatique et SGD – se transpose directement moyennant trois adaptations ciblées :

<!--en:b8e2a924-->
- **Cible one-hot et tête multi-logits :** remplacer les scalaires $y \in \mathbb{R}$ et $\hat{y}$ par un vecteur one-hot $\mathbf{y} \in \{0, 1\}^q$ et $q$ logits affines $\mathbf{o} = \mathbf{W}^\top\mathbf{x} + \mathbf{b}$ normalisés via $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o})$.

<!--en:e3dd7b1d-->
- **Perte de vraisemblance par entropie croisée :** remplacer l'erreur quadratique gaussienne par la log-vraisemblance négative catégorielle $l(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y$.

<!--en:92befe33-->
- **Même forme résiduelle du gradient :** le gradient par rapport aux logits se simplifie en $\nabla_{\mathbf{o}}\, l = \hat{\mathbf{y}} - \mathbf{y}$ (prédiction moins cible).

<!--en:5ae0c3fe-->
::: {.slide title="Architecture et plan du chapitre §{num:chap_classification}"}

<!--en:99e0030a-->
[Plan du chapitre]{.kicker}

<!--en:7e143e5a-->
Les six sections progressent de la formulation mathématique et des données de référence vers l'implémentation, les métriques de décision, les garanties statistiques et la robustesse au déploiement :

<!--en:c8693da4-->
- **Modèle et pipeline (§{sec_softmax}–§{sec_softmax_scratch}) :** probabilités softmax, perte d'entropie croisée, `DataModule` Fashion-MNIST ($60\text{k} + 10\text{k}$ vêtements), classe de base `Classifier`, matrices de confusion $10\times 10$ et perte LogSumExp fusionnée.

<!--en:7f5ddf9f-->
- **Décisions, bornes et décalage (§{sec_classification}–§{sec_environment-and-distribution-shift}) :** précision et rappel, seuils de coût de Bayes, erreur de calibration espérée (ECE), barres d'erreur sur le jeu de test ($\le 0.5/\sqrt{n}$), surapprentissage adaptatif, dimension VC et correction du décalage des covariables ou des étiquettes.

<!--en:268ead54-->
::: {.slide title="Repères empiriques concrets au fil des sections"}

<!--en:4ed205ed-->
[Repères empiriques]{.kicker}

<!--en:f91443c1-->
Chaque concept de ce chapitre s'appuie sur des valeurs numériques concrètes et des expériences reproductibles :

<!--en:58cb1508-->
- **Modèle de base (§{sec_softmax}–§{sec_softmax_scratch}) :** logits jouets $2\times 2$ $(1.0, 2.2, 0.3) \to (0.21, 0.69, 0.10)$ ($0.37\text{ nats}$) ; classifieur Fashion-MNIST à $7{,}850$ paramètres atteignant $\sim 83\%$ d'exactitude de validation en $10$ époques.

<!--en:a0955624-->
- **Audit et décalage (§{sec_classification}–§{sec_environment-and-distribution-shift}) :** dépistage à prévalence de $1\%$ (rappel de $90\%$ $\to 15.4\%$ de précision, $\tau^* \approx 1\%$ pour un coût $100:1$) ; rayon normal de $\pm 0.7\%$ contre rayon de Hoeffding de $\pm 1.4\%$ pour $n=10\text{k}$ ; pondération d'importance ($\sim 55\% \to 95\%$) et correction $\mathbf{C}^{-1}\boldsymbol{\mu}$ du décalage des étiquettes.

<!--en:55017918-->
::: {.slide title="Vérification des acquis et guide d'étude du chapitre"}

<!--en:7a972241-->
[Auto-évaluation]{.kicker}

<!--en:73302fd2-->
Avant d'aborder §{sec_softmax}, tester son intuition sur trois questions fondamentales qui motivent le chapitre :

<!--en:0b028eac-->
1. **Nombre de sorties :** pourquoi un classifieur linéaire à 10 classes sur des images $28 \times 28$ nécessite-t-il $7{,}850$ paramètres au lieu des $785$ paramètres utilisés en régression linéaire ?

<!--en:9c4d1a39-->
2. **Plage numérique :** en virgule flottante simple précision (`float32`), pourquoi l'évaluation de $\exp(1000) / (\exp(1000) + \exp(0) + \exp(0))$ renvoie-t-elle `NaN` alors que le rapport mathématique vaut $1$ ?

<!--en:4deeeb78-->
3. **Précision d'évaluation :** si deux modèles diffèrent de $0.3$ point de pourcentage sur un jeu de test de $10{,}000$ images autour de $83\%$ d'exactitude, cet écart se distingue-t-il statistiquement du bruit d'échantillonnage ?

<!--en:c5f3f3eb-->
**Réponses :** **(1)** chacune des $q = 10$ classes requiert son propre vecteur de poids de $784$ pixels $\mathbf{w}_j$ et son biais $b_j$ pour évaluer la classe $j$ face à toutes les autres ($784 \times 10 + 10 = 7{,}850$). **(2)** le format `float32` dépasse sa capacité vers `inf` autour de $\exp(88.7) \approx 3.4 \times 10^{38}$, transformant le rapport en $\infty / \infty = \texttt{NaN}$ ; soustraire d'abord $\max_k o_k = 1000$ maintient tous les exposants $\le 0$. **(3)** non : pour $\epsilon = 0.17$ et $n = 10{,}000$, l'erreur type d'un seul modèle vaut $\sqrt{0.17 \times 0.83 / 10{,}000} \approx 0.38$ point de pourcentage (rayon à $95\%$ de $\pm 0.74$ point).
