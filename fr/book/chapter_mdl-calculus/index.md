<!--en:9cff79a7-->
# Calcul différentiel, intégral et différentiation automatique

<!--en:dd6404e4-->
Tout au long de ce livre, l'entraînement d'un réseau de neurones suit le même rythme : évaluer une perte, demander son gradient au framework, puis déplacer chaque poids d'un petit pas dans le sens de la descente. Nous nous sommes appuyés sur cette boucle sans nous arrêter sur deux questions naturelles quant à son fonctionnement. Premièrement, supposons qu'un entraînement diverge brusquement après que nous avons doublé le taux d'apprentissage. Le gradient lui-même demeure exact, mais le pas nous a entraînés au-delà du petit voisinage où une pente locale prédit fidèlement la perte. Jusqu'où peut-on se fier à cette approximation linéaire ? Deuxièmement, remarquons combien le gradient est étonnamment peu coûteux. Estimer chaque pente en perturbant cent millions de poids un par un exigerait cent millions de passes avant, alors qu'un seul appel en passe arrière les renvoie toutes pour un coût équivalent à quelques passes avant seulement. Comment est-ce possible ?

<!--en:5fec5b3b-->
Ces deux questions relèvent du calcul différentiel et intégral, discipline née au dix-septième siècle lorsque Newton et Leibniz ont cherché comment mesurer une variation continue et additionner une infinité de morceaux infinitésimaux. Leurs deux outils, la dérivée et l'intégrale, s'avèrent être les opérations inverses l'une de l'autre. En apprentissage profond, la dérivée fournit le meilleur modèle linéaire d'une surface de perte au voisinage des poids courants et, hormis la valeur de la perte elle-même, c'est la seule information qu'un optimiseur observe jamais. L'intégrale intervient dès que les données ou les poids deviennent aléatoires : une probabilité ou une perte en espérance est une aire sous une courbe, et des méthodes telles que les gradients de politique (:numref:`sec_policygradient`) doivent dériver cette intégrale par rapport à la distribution même suivant laquelle elles échantillonnent.

<!--en:5fa04170-->
Plus tôt dans l'ouvrage, nous avons énoncé les règles élémentaires de dérivation (:numref:`sec_calculus`) et utilisé la différentiation automatique comme un outil prêt à l'emploi (:numref:`sec_autograd`). Les chapitres principaux n'en demandent pas davantage ; ce chapitre d'annexe constitue donc une lecture facultative pour qui souhaite comprendre pourquoi cette mécanique fonctionne et d'où proviennent ses garanties. Trois résultats portent l'essentiel de l'édifice : le lemme de descente, qui convertit une borne sur la courbure en la règle de pas sûr citée à la :numref:`sec_gd` ; la règle de la chaîne écrite comme un produit de matrices jacobiennes, dont l'évaluation devient considérablement moins coûteuse lorsqu'on multiplie de la perte vers l'amont pour obtenir la rétropropagation (:numref:`sec_backprop`) ; et les deux estimateurs complémentaires du gradient d'une espérance, qui arbitrent entre généralité et variance.

<!--en:5d924947-->
Le chapitre se déploie en trois parties. Nous construisons d'abord des approximations linéaires et quadratiques d'une fonction, à une variable (:numref:`sec_mdl-single_variable_calculus`) puis à plusieurs variables (:numref:`sec_mdl-multivariable_calculus`), afin d'encadrer les pas sûrs et de distinguer un minimum d'un point selle. Ensuite, nous suivons la règle de la chaîne depuis une somme sur les chemins d'un graphe de calcul (:numref:`sec_mdl-chain-rule-graphs`) jusqu'aux produits de matrices jacobiennes de couches (:numref:`sec_mdl-matrix-calculus`), puis jusqu'aux algorithmes qui les multiplient automatiquement (:numref:`sec_mdl-matrix-calculus-autodiff`). La dernière partie introduit l'intégration (:numref:`sec_mdl-integral_calculus`) et réunit échantillonnage et dérivation pour estimer les gradients d'espérances (:numref:`sec_mdl-expectation-gradients`).

<!--en:7d2d7fbb-->
Si vous maîtrisez déjà les bases de l'analyse, n'hésitez pas à parcourir rapidement les pages de rappel qui ouvrent plusieurs sections. Nous laissons de côté l'analyse vectorielle au-delà du gradient (comme la divergence et le théorème de Stokes) ainsi que la théorie de la mesure ; pour les équations différentielles, reportez-vous au :numref:`chap_mdl-dynamics`.

<!--en:fe9487c3-->
Calcul différentiel, intégral et différentiation automatique : des modèles locaux à la rétropropagation<br>**approximations de Taylor · lemme de descente · gradients et hessiennes · graphes de calcul · calcul matriciel · autodiff · gradients d'espérances**

<!--en:e98fefaa-->
::: {.slide title="Deux questions fondamentales derrière chaque pas d'entraînement"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:138c191a-->
- **1. Jusqu'où se fier à une pente locale ?** Le gradient $\nabla\ell(\mathbf{w})$ est un modèle linéaire du premier ordre ; la rapidité avec laquelle la courbure écarte la perte détermine quels taux d'apprentissage $\eta$ sont sûrs.

<!--en:5a2f8c69-->
- **2. Pourquoi le gradient de $10^8$ poids coûte-t-il si peu ?** Perturber $10^8$ poids un par un prendrait ~12 jours, alors qu'une seule passe arrière renvoie les $10^8$ dérivées partielles exactes en ~30 ms.

<!--en:8b9709e9-->
::: {.slide title="Trois piliers du calcul différentiel et intégral en apprentissage profond"}

<!--en:445a79e0-->
[Principes unificateurs]{.kicker}

<!--en:0896dab4-->
- **Pilier 1 : le lemme de descente (§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-multivariable_calculus}) :** le reste de Lagrange de Taylor convertit une borne de courbure $|f''| \le L$ en pas sûrs $0 < \eta < 2/L$ ($\eta^\star = 1/L$).

<!--en:809fe1e1-->
- **Pilier 2 : produits jacobiens en mode inverse (§§{sec_mdl-chain-rule-graphs}–§{num:sec_mdl-matrix-calculus-autodiff}) :** associer $((\mathbf{u}^\top\mathbf{J}_K)\mathbf{J}_{K-1})\cdots\mathbf{J}_1$ de la sortie vers l'amont calcule tous les gradients en $O(1)$ balayages.

<!--en:3893726c-->
- **Pilier 3 : dériver des espérances (§§{sec_mdl-integral_calculus}–§{num:sec_mdl-expectation-gradients}) :** fonction de score (REINFORCE) et reparamétrisation trajectorielle arbitrent entre généralité et variance de Monte-Carlo.

<!--en:45784cea-->
::: {.slide title="Plan du chapitre §{num:chap_mdl-calculus} : des coupes 1D à l'échantillonnage"}

<!--en:b514d0e1-->
[Progression architecturale]{.kicker}

<!--en:e8b513fb-->
- **Partie I : modèles locaux (§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-multivariable_calculus}) :** polynômes de Taylor, restes de Lagrange, lemme de descente, gradients $\nabla f \perp$ lignes de niveau et hessiennes symétriques $\mathbf{H}_f$.

<!--en:acfcff02-->
- **Partie II : règle de la chaîne et autodiff (§§{sec_mdl-chain-rule-graphs}–§{num:sec_mdl-matrix-calculus-autodiff}) :** sommes sur les chemins de DAG, méthode différentielle $df = \langle \nabla f, d\mathbf{X}\rangle$, nombres duaux, bande de Wengert, sauvegarde sélective en $2\sqrt{T}$, HVP et dérivation implicite.

<!--en:dafbee57-->
- **Partie III : intégrales et espérances (§§{sec_mdl-integral_calculus}–§{num:sec_mdl-expectation-gradients}) :** sommes de Riemann, théorème fondamental, Fubini, $|\det\mathbf{J}_{\boldsymbol{\phi}}|$ dans les flots, règle de Leibniz, REINFORCE et gradients trajectoriels.

<!--en:742191d0-->
::: {.slide title="Bancs d'essai fil rouge ancrant chaque section"}

<!--en:a077b1cf-->
[Fil conducteur pédagogique]{.kicker}

<!--en:7f1efce0-->
- **Modèles locaux et matriciels (§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-matrix-calculus}) :** perte logistique $\ell(w) = \log(1+e^{-w})$ ($L = 1/4$), log-somme-exp en $(0, \log 2)$ ($\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$), DAG entier à 4 entrées ($\bar{w} = 73{,}472$) et MLP ReLU 2-2-1.

<!--en:d70237ab-->
- **Autodiff et calcul stochastique (§§{sec_mdl-matrix-calculus-autodiff}–§{num:sec_mdl-expectation-gradients}) :** moteurs `Dual`/`Var` programmés à partir de zéro ($802$ opérations contre $80{,}200$), intégrale gaussienne polaire $\sqrt{2\pi}$ et variance sur $\mathbb{E}[X^2]$ ($\sigma = 2.0$ contre $7.18$).

<!--en:c74ef8f3-->
::: {.slide title="Comment parcourir le chapitre §{num:chap_mdl-calculus}"}

<!--en:123f19cf-->
[Guide d'étude]{.kicker}

<!--en:8c69f975-->
- **Avec des bases d'analyse :** parcourir rapidement la table de dérivées de §{sec_mdl-single_variable_calculus} et le rappel sur les sommes de Riemann et primitives de §{sec_mdl-integral_calculus}, puis passer directement au **théorème des accroissements finis, au reste de Lagrange et au lemme de descente** (§{sec_mdl-single_variable_calculus}) ainsi qu'au **changement de variables dans $\mathbb{R}^n$** (§{sec_mdl-integral_calculus}).

<!--en:deb5217b-->
- **Essentiel pour la théorie et les calculs de l'apprentissage profond :** maîtriser la **méthode différentielle** $df = \langle \nabla f, d\mathbf{X}\rangle$ et la permutation circulaire sous la trace dans §{sec_mdl-matrix-calculus}, qui remplacent de longues tables de dérivées matricielles et évitent les erreurs silencieuses de transposition sur les matrices carrées.

<!--en:8f5ffabd-->
- **Essentiel pour les systèmes et le ML moderne :** étudier **§{sec_mdl-matrix-calculus-autodiff} (Différentiation automatique)** pour comprendre pourquoi le mode inverse coûte ~3 passes avant, comment la sauvegarde sélective des activations réduit la mémoire de $O(T)$ à $2\sqrt{T}$, comment la composition direct-sur-inverse calcule $\mathbf{H}\mathbf{v}$ sans hessienne de 4 TB, et **§{sec_mdl-expectation-gradients}** pour la variance des gradients de Monte-Carlo.

<!--en:e680ad79-->
**À suivre (§{sec_mdl-single_variable_calculus} Calcul différentiel à une variable) :** comment les dérivées première et seconde construisent des modèles locaux linéaires et quadratiques, bornent l'erreur d'approximation et certifient des pas sûrs pour la descente de gradient.
