<!--en:42325983-->
# Probabilités et apprentissage statistique

<!--en:cb182177-->
Tout au long du texte principal, nous entraînons des modèles de régression par erreur quadratique et des classifieurs par entropie croisée (:numref:`sec_linear_regression`, :numref:`sec_softmax`), nous rapportons des exactitudes sur des jeux de test finis et nous sélectionnons des modèles en comparant des scores de validation (:numref:`sec_generalization_basics`). Chacune de ces étapes tire une inférence à partir d'un échantillon fini. Considérons une pièce qui tombe sur face $9$ fois en $13$ lancers : son biais empirique vaut $9/13 \approx 0.69$, et pourtant une pièce équilibrée donne au moins neuf fois face plus d'une fois sur huit. Une exactitude de test n'est autre que cette même pièce lancée une fois par exemple de test, et ce chapitre développe les outils mathématiques qui expliquent quand des échantillons finis autorisent des conclusions fiables et quand ils nous induisent en erreur.

<!--en:529dfcd4-->
Démêler l'incertitude d'échantillonnage repose sur quatre idées distinctes : une *loi de probabilité* décrivant la variabilité des résultats ; un *estimateur* associant un nombre à un échantillon, dont la dispersion sur des échantillons hypothétiques diffère d'une *distribution a posteriori* conditionnée par l'unique échantillon sous nos yeux ; enfin, une *borne de généralisation* certifiant quand une faible erreur sur un échantillon fini garantit une faible erreur sur de nouvelles données.

<!--en:1003eeff-->
Nous abordons ces quatre idées dans l'ordre. Tout d'abord, nous établissons les densités continues (:numref:`sec_mdl-random_variables`), les lois conjointes et les transformations jacobiennes (:numref:`sec_mdl-joint-distributions`), les lois usuelles classiques (:numref:`sec_mdl-distributions`) et leur unification au sein de la famille exponentielle (:numref:`sec_mdl-exponential-family`), qui explique pourquoi la régression linéaire, la régression logistique et la régression softmax partagent toutes le gradient « prédiction moins observation ». Ensuite, la :numref:`sec_mdl-statistics` développe les barres d'erreur, les tests d'hypothèses, les intervalles de confiance et le rééchantillonnage bootstrap, tandis que la :numref:`sec_mdl-maximum_likelihood` établit nos pertes d'entraînement à partir du maximum de vraisemblance et relie la variance des paramètres à la courbure de Fisher. Les variables cachées motivent la borne inférieure de l'évidence et l'algorithme espérance-maximisation (:numref:`sec_mdl-latent-em-elbo`), suivis des approximations de Laplace, de Monte-Carlo, de Monte-Carlo par chaînes de Markov et variationnelles lorsque les lois a posteriori n'ont pas de forme explicite (:numref:`sec_mdl-bayesian-computation`). Enfin, la :numref:`sec_mdl-concentration-generalization` démontre des bornes de queue à échantillon fini ainsi que la concentration sur une coquille en grande dimension, la :numref:`sec_mdl-generalization-bounds` les étend à la convergence uniforme après sélection (:numref:`chap_classification_generalization`), et la :numref:`sec_mdl-naive_bayes` met les lois de probabilité, le lissage et la calibration au service de la classification d'images.

<!--en:97b2c763-->
Les lecteurs familiers de la :numref:`sec_prob` peuvent survoler l'algèbre des moments qui ouvre le chapitre, et la :numref:`sec_mdl-bayesian-computation` ainsi que la :numref:`sec_mdl-naive_bayes` peuvent être omises en première lecture sans rompre les dépendances ultérieures. La théorie complète de l'entropie et des divergences se poursuit au :numref:`chap_mdl-information-theory`, tandis que la théorie de la mesure, les séries temporelles et les extensions non paramétriques sont passées en revue dans la :numref:`sec_mdl-probability-statistics-further-reading`.

<!--en:cc62f985-->
Probabilités et apprentissage statistique : fondements de l'inférence dans l'incertain<br>**densités et jacobiens · familles exponentielles · estimation et tests · MLE et ELBO · calcul bayésien · concentration et généralisation**

<!--en:08c18ba1-->
::: {.slide title="Pourquoi l'apprentissage profond a besoin de bases statistiques"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:8d7c7f89-->
- **La pièce fil rouge ($9$ fois face en $13$ lancers) :** $\hat{\theta} = 9/13 \approx 0.692$, et pourtant une pièce équilibrée ($\theta = 0.5$) produit $\ge 9$ fois face $13.3\%$ du temps, tout comme l'exactitude de test sur un jeu d'évaluation fini.

<!--en:94bc2259-->
- **Raisonnement direct face au raisonnement inverse :** les *probabilités* (§{sec_mdl-random_variables}–§{num:sec_mdl-exponential-family}) associent à un modèle connu des fréquences de résultats ; la *statistique* (§{sec_mdl-statistics}–§{num:sec_mdl-bayesian-computation}) remonte de données finies vers des estimations, des barres d'erreur et des lois a posteriori.

<!--en:f4b9d48f-->
- **Garanties après sélection (§{sec_mdl-concentration-generalization}–§{num:sec_mdl-generalization-bounds}) :** retenir le meilleur modèle parmi plusieurs essais de validation constitue un test multiple déguisé et requiert des bornes de convergence uniforme.

<!--en:2246f51c-->
::: {.slide title="Quatre piliers de l'apprentissage probabiliste"}

<!--en:00be04d1-->
[Architecture du chapitre]{.kicker}

<!--en:499c9244-->
- **1. Lois et forme unifiée (§{sec_mdl-random_variables}–§{num:sec_mdl-exponential-family}) :** densités, jacobiens, lois usuelles et famille exponentielle $h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta})}$.

<!--en:ab9f460e-->
- **2. Estimation, tests et vraisemblance (§{sec_mdl-statistics}–§{num:sec_mdl-maximum_likelihood}) :** compromis biais-variance, valeurs $p$, intervalles de confiance, maximum de vraisemblance comme projection KL et information de Fisher.

<!--en:f71e27f4-->
- **3. Modèles à variables latentes et lois a posteriori (§{sec_mdl-latent-em-elbo}–§{num:sec_mdl-bayesian-computation}) :** vraisemblance marginale $\log p(\mathbf{x})$, inégalité de Jensen, ELBO, EM, approximation de Laplace, inférence variationnelle et MCMC.

<!--en:374da574-->
- **4. Concentration et généralisation (§{sec_mdl-concentration-generalization}–§{num:sec_mdl-naive_bayes}) :** bornes de Chernoff et de Hoeffding, géométrie de la coquille en grande dimension $d$, complexité de Rademacher et classifieur bayésien naïf.

<!--en:4311b0a9-->
::: {.slide title="Feuille de route : des lois aux distributions a posteriori (§{sec_mdl-random_variables}–§{num:sec_mdl-bayesian-computation})"}

<!--en:d623abd2-->
[Guide des sections (partie I)]{.kicker}

<!--en:e65eaf49-->
- **§{sec_mdl-random_variables}–§{num:sec_mdl-joint-distributions} (calcul continu) :** $F'(x) = p(x)$, échantillonnage par inversion $X = F^{-1}(U)$, loi de la variance totale et dilatation de volume jacobienne $|\det J_g|^{-1}$.

<!--en:3b5ddc86-->
- **§{sec_mdl-distributions}–§{num:sec_mdl-exponential-family} (catalogue et famille exponentielle) :** limites binomiale vers Poisson et théorème central limite, conditionnement gaussien de Schur, dérivées de la fonction cumulante $\nabla A = \mathbb{E}[T]$ et mises à jour conjuguées.

<!--en:baaec0ef-->
- **§{sec_mdl-statistics}–§{num:sec_mdl-bayesian-computation} (inférence et variables latentes) :** $\mathrm{MSE} = \mathrm{Bias}^2 + \mathrm{Var}$, tests appariés, bootstrap, courbure de Fisher $nI(\theta)$, EM via l'ELBO et lois a posteriori par MCMC ou inférence variationnelle.

<!--en:a3fcca6b-->
::: {.slide title="Feuille de route : garanties et synthèse (§{sec_mdl-concentration-generalization}–§{num:sec_mdl-naive_bayes})"}

<!--en:1bfcc6b1-->
[Guide des sections (partie II)]{.kicker}

<!--en:f75f0a61-->
- **§{sec_mdl-concentration-generalization} Inégalités de concentration :** renforce la borne de Tchebychev en $1/(n\varepsilon^2)$ vers une décroissance exponentielle $\exp(-2n\varepsilon^2)$ via Chernoff et Hoeffding, et démontre pourquoi les vecteurs gaussiens en grande dimension $d$ se concentrent sur une coquille mince de rayon $\sqrt{d}$.

<!--en:0a4c09c1-->
- **§{sec_mdl-generalization-bounds} Bornes de généralisation :** borne l'erreur de généralisation dans le pire des cas $\sup_{h \in \mathcal{H}} |R(h) - \hat{R}_n(h)|$ lors de la recherche de modèles via les bornes de l'union, la complexité de Rademacher et le surapprentissage bénin.

<!--en:72e02ec4-->
- **§{sec_mdl-naive_bayes} Classifieur bayésien naïf :** combine des vraisemblances catégorielles ou de Bernoulli et le lissage de Laplace additif en un classifieur d'images génératif de bout en bout.

<!--en:c8eafc5f-->
::: {.slide title="Comment parcourir le chapitre §{num:chap_mdl-probability-statistics}"}

<!--en:123f19cf-->
[Guide d'étude]{.kicker}

<!--en:988773de-->
- **Socle théorique central :** lire **§{sec_mdl-random_variables}–§{num:sec_mdl-maximum_likelihood}** dans l'ordre pour voir comment les densités continues et la famille exponentielle unifient chaque fonction de perte supervisée et chaque barre d'erreur statistique du texte principal.

<!--en:6ec8a3b2-->
- **Parcours accéléré :** si les notions de §{sec_prob} (probabilités discrètes préliminaires) sont déjà acquises, survoler l'algèbre élémentaire des moments dans §{sec_mdl-random_variables}–§{num:sec_mdl-joint-distributions} et se concentrer sur l'échantillonnage par inversion, la loi de la variance totale, les déterminants jacobiens et le conditionnement gaussien.

<!--en:9024af89-->
- **Sujets avancés modulaires :** **§{sec_mdl-bayesian-computation} (Calcul bayésien)** et **§{sec_mdl-naive_bayes} (Classifieur bayésien naïf)** sont autonomes et peuvent être omis en première lecture sans rompre les dépendances ultérieures.

<!--en:d64cd66b-->
- **Liens avec les autres chapitres mathématiques :** le spectre en algèbre linéaire et la définie positivité proviennent du **chapitre §{num:chap_mdl-linear-algebra}**, les jacobiens multivariés et la convexité des **chapitres §{num:chap_mdl-calculus}–§{num:chap_mdl-optimization}**, et la théorie complète de l'entropie et de la divergence KL se poursuit au **chapitre §{num:chap_mdl-information-theory}**.

<!--en:c9e005f9-->
**À suivre (§{sec_mdl-random_variables} Variables aléatoires) :** pourquoi les résultats continus ont une probabilité ponctuelle nulle, comment densités et fonctions de répartition sont liées par $F'(x) = p(x)$ et pourquoi les queues lourdes mettent en échec les moyennes empiriques.
