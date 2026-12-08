<!--en:a44c40a3-->
# Régression linéaire

<!--en:6c9e1436-->
La *régression* est le pilier de la prédiction quantitative chaque fois que la cible est un nombre porteur de sens plutôt qu'une catégorie discrète : estimer le prix de vente d'un logement à partir de sa surface habitable et de son ancienneté, prévoir la durée d'hospitalisation d'un patient à partir de ses constantes vitales ou anticiper la demande d'électricité du trimestre suivant. C'est également un terrain d'essai idéal pour l'apprentissage profond. Presque tous les ingrédients de l'entraînement d'un réseau de neurones – passes avant paramétrées, fonctions de perte fondées sur le maximum de vraisemblance, descente de gradient stochastique par mini-lots, infrastructures d'entraînement réutilisables, diagnostics de généralisation et régularisation par norme des poids – apparaissent déjà sous leur forme la plus simple et la plus transparente dans la *régression linéaire*.

<!--en:6749e303-->
Nous commençons à la :numref:`sec_linear_regression` par formuler le modèle affine et la perte d'erreur quadratique, en résolvant le problème à la fois de manière analytique explicite par projection orthogonale et de manière itérative par descente de gradient stochastique (SGD) par mini-lots, tout en reliant la perte quadratique au maximum de vraisemblance gaussien. Avant d'aborder des données réelles, la :numref:`sec_synthetic-regression-data` construit un banc d'essai synthétique doté de vrais paramètres connus $(\mathbf{w}^*, b^*)$ et d'un niveau de bruit $\sigma$, nous offrant une référence exacte à laquelle confronter notre code. Les trois sections suivantes bâtissent le pipeline d'entraînement par étapes : d'abord à partir de tenseurs bruts et de la différentiation automatique (:numref:`sec_linear_scratch`), puis en factorisant l'ensemble dans les classes réutilisables `Module`, `DataModule` et `Trainer` qui animent tout le reste de l'ouvrage (:numref:`sec_oo-design`), et enfin en quelques lignes à l'aide des couches et optimiseurs de haut niveau des frameworks (:numref:`sec_linear_concise`).

<!--en:210521c9-->
Ajuster les données d'entraînement ne représente que la moitié du problème. À l'aide de l'ajustement de courbes polynomiales, la :numref:`sec_generalization_basics` distingue l'erreur d'entraînement de l'erreur de généralisation, décompose l'erreur de test espérée en biais au carré, variance et bruit, et montre comment les jeux de validation et la validation croisée à $K$ plis permettent de choisir la complexité du modèle sans consulter les données de test. Enfin, la :numref:`sec_weight_decay` maîtrise le surapprentissage en grande dimension en ajoutant une pénalité $\ell_2$ quadratique, montrant comment la décroissance des poids contracte sélectivement les directions mal déterminées par les entrées d'entraînement.

<!--en:19c19f7b-->
Réseaux de neurones linéaires pour la régression<br>
**modèles affines · perte quadratique · équations normales · SGD par mini-lots · généralisation · décroissance des poids**

<!--en:a5fce629-->
::: {.slide title="La régression linéaire est l'apprentissage profond en miniature"}

<!--en:678b9332-->
[Le terrain d'essai]{.kicker}

<!--en:2a45b287-->
- **Passe avant paramétrée et perte :** prédire via $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$ et mesurer l'écart via $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$, fondée sur le maximum de vraisemblance gaussien.

<!--en:ade204c0-->
- **Forme analytique exacte ou itération à grande échelle :** les équations normales $\mathbf{X}^\top\mathbf{X}\mathbf{w}^* = \mathbf{X}^\top\mathbf{y}$ projettent orthogonalement $\mathbf{y}$ en $O(nd^2 + d^3)$, tandis que la descente de gradient stochastique par mini-lots effectue ses mises à jour en $O(|\mathcal{B}|d)$ par pas.

<!--en:03fa90b0-->
- **Deux modes de défaillance récurrents :** un bogue silencieux de forme ($(32,) - (32, 1) \to 32 \times 32$) fait quand même baisser la perte, et un polynôme de haut degré interpolant 20 points bruités échoue sur de nouvelles données.

<!--en:536c67b9-->
::: {.slide title="Des premiers principes à un pipeline d'entraînement réutilisable"}

<!--en:c7d201c1-->
[Feuille de route architecturale]{.kicker}

<!--en:4004a8f2-->
- **Théorie et oracle synthétique :** formuler le modèle affine, la perte quadratique, les équations normales et la SGD par mini-lots, puis vérifier le tout face aux vrais paramètres connus $(\mathbf{w}^*, b^*)$ et au plancher de bruit $\sigma^2/2$.

<!--en:ecdd1c6c-->
- **Trois niveaux d'implémentation :** construire à partir de zéro la boucle autograd sur tenseurs, la découpler en `Module` / `DataModule` / `Trainer`, puis lui substituer les couches denses et les optimiseurs du framework.

<!--en:6686eb27-->
- **Généralisation et décroissance des poids :** diagnostiquer sous-apprentissage et surapprentissage via le compromis biais-variance et la validation croisée à $K$ plis, puis amortir le bruit colinéaire par régularisation $\ell_2$ de type ridge.

<!--en:5b6075a6-->
::: {.slide title="Repères quantitatifs fil rouge du chapitre"}

<!--en:418d9f93-->
[Ancrages quantitatifs]{.kicker}

<!--en:acad204f-->
- **Projection et banc d'essai synthétique :** la droite à 3 points $(0,1),(1,1),(2,0)$ donne $\hat{\mathbf{w}} = (7/6, -1/2)^\top$ avec $\mathbf{X}^\top\mathbf{r} = \mathbf{0}$ ; sur $n = 1{,}000$ exemples avec $\mathbf{w}^* = (2, -3.4)^\top, b^* = 4.2, \sigma = 0.01$, la perte chute de $16.6$ au plancher $\sigma^2/2 = 5 \times 10^{-5}$.

<!--en:f8c01af4-->
- **Ajustement de courbes polynomiales ($n = 20$) :** échantillons bruités d'une cubique ($\sigma = 0.1$) : le degré $1$ sous-apprend, le degré $3$ atteint $\sigma^2 = 0.01$, le degré $19$ explose.

<!--en:7d373300-->
- **Régression ridge en grande dimension ($d = 200, n = 300$) :** la pénalité a priori $\lambda = \sigma^2/(n\tau^2) = 1/3$ réduit le nombre effectif de paramètres à $\operatorname{df} \approx 127$.

<!--en:5ce72ec9-->
::: {.slide title="La boucle complète de l'apprentissage supervisé"}

<!--en:33b69155-->
[Vue d'ensemble de bout en bout]{.kicker}

<!--en:061cdd10-->
Tous les modèles de la suite de cet ouvrage – des perceptrons multicouches aux transformeurs – réutilisent exactement le pipeline construit dans ce chapitre :

<!--en:9797c31e-->
- **Passe avant et perte (`Module`) :** transformer les entrées d'un mini-lot $\mathbf{X} \in \mathbb{R}^{|\mathcal{B}| \times d}$ en prédictions $\hat{\mathbf{y}}$ et évaluer la perte empirique pénalisée $L_{\mathcal{B}}(\mathbf{w}, b) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$.

<!--en:b3aa3992-->
- **Passe arrière et mise à jour (`Trainer`) :** dériver $L_{\mathcal{B}}$ par différentiation automatique en mode inverse et mettre à jour les paramètres selon $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta \nabla L_{\mathcal{B}}$.

<!--en:40a2f71b-->
- **Validation et sélection (`DataModule`) :** suivre le risque hors échantillon après chaque époque afin de régler les hyperparamètres $(\eta, |\mathcal{B}|, \lambda)$ sans fuite des données de test.

<!--en:462821b0-->
Vue comme un réseau de neurones, la régression linéaire se réduit à une unique couche entièrement connectée comportant $d$ entrées et $1$ neurone linéaire de sortie.
