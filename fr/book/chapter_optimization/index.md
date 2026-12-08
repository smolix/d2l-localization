<!--en:5ef9f633-->
# Algorithmes d'optimisation

<!--en:267e3a3d-->
Chaque réseau profond des chapitres précédents a été entraîné à l'aide d'une recette éprouvée, telle que la SGD par mini-lots avec un momentum de $0.9$, ou AdamW associé à un échauffement linéaire et une décroissance cosinus (:numref:`sec_training_recipes`). Lorsqu'un entraînement diverge vers `nan`, nous réduisons le taux d'apprentissage ; lorsque la progression s'essouffle, nous ajustons le calendrier ou la taille du lot. Ce chapitre ouvre la boîte noire de l'optimiseur pour répondre à trois questions pratiques : qu'est-ce qui détermine le plus grand taux d'apprentissage stable ainsi que la vitesse de convergence en dessous de ce seuil, comment chaque brique d'une recette d'entraînement moderne remodèle-t-elle le pas de mise à jour, et comment ces hyperparamètres doivent-ils évoluer lorsque la taille des modèles et des lots augmente ?

<!--en:a1cfb999-->
La descente de gradient elle-même est bien antérieure à l'informatique moderne : Augustin-Louis Cauchy l'a proposée dès 1847 pour calculer les orbites planétaires, et en 1951 Herbert Robbins et Sutton Monro ont analysé la recherche de zéros à partir d'observations bruitées avec des tailles de pas décroissantes. Du cadre classique aux architectures contemporaines, deux obstacles fondamentaux limitent tout optimiseur fondé sur le gradient :

<!--en:20853ff6-->
1. **Le mauvais conditionnement (courbure inégale) :** lorsque la surface de perte se courbe fortement dans certaines directions et très faiblement dans d'autres, un taux d'apprentissage assez petit pour demeurer stable selon la direction la plus raide ne progresse qu'avec une extrême lenteur le long des directions les plus plates.

<!--en:6d77785d-->
2. **Le bruit du gradient :** comme les gradients sont estimés sur des mini-lots finis plutôt que sur l'intégralité du jeu de données, chaque mise à jour comporte une variance d'échantillonnage qui empêche les itérés à taille de pas constante de se stabiliser en un minimum.

<!--en:7f987165-->
![Les deux obstacles dans une vallée dont la courbure est $20$ fois plus forte transversalement que longitudinalement ($\kappa = 20$). À gauche : la descente de gradient zigzague selon la direction raide et rampe le long de la direction plate. À droite : avec des gradients bruités et une taille de pas constante, les itérés atteignent le voisinage du minimum sans jamais s'y stabiliser ; ils errent à l'intérieur d'une boule de bruit (ellipse en tirets : deux écarts-types).](../img/mdl-opt-two-obstacles.svg)

<!--en:2eb95fef-->
La :numref:`fig_opt_two_obstacles` illustre ces deux obstacles dans une même vallée bidimensionnelle. Chaque choix de conception d'un optimiseur moderne s'attaque à l'un d'eux au moyen de trois leviers :

<!--en:02b01f48-->
* **Direction du pas :** le momentum (:numref:`sec_momentum`), les méthodes adaptatives par coordonnée telles qu'Adam et AdamW (:numref:`sec_adam`) et les méthodes d'orthogonalisation matricielle telles que Muon (:numref:`sec_muon`) remplacent le gradient brut par une direction lissée ou préconditionnée qui progresse plus rapidement le long des vallées mal conditionnées.

<!--en:26068e71-->
* **Calendrier de taille du pas :** l'échauffement du taux d'apprentissage, la décroissance cosinus ou linéaire et les calendriers échauffement-plateau-décroissance (WSD, warmup-stable-decay, :numref:`sec_scheduler`) arbitrent entre une traversée initiale rapide et un faible niveau de bruit final.

<!--en:52fc5741-->
* **Taille du mini-lot et lois d'échelle :** la taille du lot critique (:numref:`sec_batch_size`) indique à partir de quel seuil l'augmentation des mini-lots cesse de réduire le nombre de pas d'optimisation, tandis que la paramétrisation à mise à jour maximale ($\mu\text{P}$, :numref:`sec_scaling`) permet de transférer directement à des réseaux beaucoup plus larges les taux d'apprentissage réglés sur un petit modèle réduit.

<!--en:30161f0b-->
Nous développons chaque méthode en associant un modèle analytique (une vallée quadratique bidimensionnelle de nombre de conditionnement $\kappa = 20$) à des mesures empiriques systématiques sur deux bancs d'essai de réseaux de neurones introduits dans la :numref:`sec_test_models` : le classifieur convolutif `FashionCNN` et le modèle de langage transformeur au niveau de l'octet `TinyLM`. Enfin, la :numref:`sec_practice` réunit l'écrêtage du gradient, le moyennage des poids et la mise à l'échelle des hyperparamètres en un protocole complet pour configurer et diagnostiquer les entraînements à grande échelle.

<!--en:4583ac54-->
Ce chapitre suppose connus les gradients, les valeurs propres des matrices symétriques et les bases de la SGD par mini-lots (:numref:`subsec_linear-regression-minibatch-sgd`). Nous présentons des établissements concis lorsqu'ils éclairent directement le choix des hyperparamètres et renvoyons les démonstrations mathématiques plus longues au :numref:`chap_mdl-optimization`. Des références annotées vers des manuels, articles de recherche et guides pratiques sont rassemblées dans la :numref:`sec_optimization-further-reading`.

<!--en:544e580a-->
Algorithmes d'optimisation : géométrie, stochasticité et passage à l'échelle<br>**mauvais conditionnement · bruit du gradient · momentum · AdamW et Muon · calendriers · taille du lot critique · μP**

<!--en:1ff56a59-->
::: {.slide title="Deux obstacles limitent tout optimiseur en apprentissage profond"}

<!--en:acc8203e-->
[Le problème central]{.kicker}

<!--en:b9b351be-->
- **Obstacle 1 – Mauvais conditionnement ($\kappa = \lambda_{\max}/\lambda_{\min} \gg 1$) :**
  - Sur $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ ($\lambda_1 = 0.2, \lambda_2 = 4, \kappa = 20$), la stabilité selon $x_2$ plafonne $\eta < 2/\lambda_2 = 0.5$, forçant $x_1$ à se contracter de $<10\%$ par pas ($47$ pas pour atteindre $1\%$ d'erreur).

<!--en:550499f4-->
- **Obstacle 2 – Bruit du gradient sur mini-lot ($\operatorname{tr}(\boldsymbol{\Sigma})/b$) :**
  - L'échantillonnage de $b$ exemples enferme les itérés à taux constant dans une **boule de bruit** stationnaire de variance $\eta\sigma^2 / (2\lambda b)$.

<!--en:26dd0777-->
- **Thèse du chapitre :** chaque levier d'un optimiseur moderne s'attaque à l'un de ces deux goulots d'étranglement.

<!--en:bdab91cc-->
::: {.slide title="Trois leviers de conception d'une recette d'entraînement moderne"}

<!--en:49387932-->
[Cadre architectural]{.kicker}

<!--en:80315afc-->
- **1. Direction du pas et préconditionnement (§§{sec_momentum}–§{num:sec_muon}) :**
  - Remplacer $-\nabla f(\mathbf{x})$ par la vitesse de momentum ($\mathbf{v}_t$), la normalisation RMS par coordonnée (AdamW) ou l'orthogonalisation spectrale ($\mathbf{U}\mathbf{V}^\top$, Muon).

<!--en:d4d47dfd-->
- **2. Calendrier de taille du pas $\eta_t$ (§{sec_scheduler}) :**
  - Augmenter $\eta_t$ pendant l'échauffement pour rester sous $2/\eta_0$, maintenir un budget de parcours élevé $B_T = \sum_t \eta_t$ et faire décroître $\eta_T \to 0$.

<!--en:347a23e7-->
- **3. Taille du lot, mise à l'échelle en largeur et garde-fous (§§{sec_batch_size}–§{num:sec_practice}) :**
  - Adapter $b$ à $b_{\text{noise}}$, transférer les taux d'apprentissage entre largeurs via $\mu\text{P}$ ($\eta/m$) et stabiliser l'entraînement par l'écrêtage de la norme globale et l'EMA des poids.

<!--en:af68ee7b-->
::: {.slide title="Des modèles analytiques exacts aux bancs d'essai neuronaux"}

<!--en:b7a658bf-->
[Méthodologie pédagogique]{.kicker}

<!--en:be94bbbe-->
- **Modèles quadratiques analytiques et données linéaires (§§{sec_gd}–§{num:sec_sgd}) :**
  - Résolution exacte des plafonds de stabilité, de l'amortissement critique en $\sqrt{\kappa}$ et de la perte excédentaire $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$ sur la vallée à $\kappa=20$ et le jeu de données aérodynamique de la NASA ($n=1{,}500, d=6$).

<!--en:8cabdac7-->
- **Deux réseaux de neurones complémentaires (§§{sec_test_models}–§{num:sec_practice}) :**
  - **`FashionCNN` ($421\text{K}$ param.) :** classification d'images sur plusieurs époques ($8.5$ époques en $2{,}000$ pas à $b = 256$) avec exactitude de test hors échantillon.
  - **`TinyLM` ($471\text{K}$ / $3.3\text{M}$ param.) :** transformeur au niveau de l'octet en une passe sur WikiText-103 (écart de gradient de $40\times$ entre couches).

<!--en:5ce1636c-->
::: {.slide title="Feuille de route du chapitre §{num:chap_optimization} : sections et invariants clés"}

<!--en:d1861b99-->
[Plan du chapitre]{.kicker}

<!--en:6dc634f1-->
- **Fondements et bancs d'essai (§§{sec_gd}–§{num:sec_test_models}) :**
  - Stabilité $\eta < 2/\lambda_{\max}$, bord de stabilité $\lambda_{\max} \approx 2/\eta$, boule de bruit $\frac{\eta\sigma^2}{2\lambda b}$, repères de référence et seuils multi-graines à $3\times$.

<!--en:46a6adb8-->
- **Directions préconditionnées (§§{sec_momentum}–§{num:sec_muon}) :**
  - Momentum $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$ ($O(\sqrt{\kappa})$), échelle de temps d'AdamW $\tau = \frac{1}{\eta\lambda}$ et orthogonalisation de Muon par 5 itérations de Newton-Schulz $-\eta\mathbf{U}\mathbf{V}^\top$.

<!--en:4f271e46-->
- **Calendriers, passage à l'échelle et exploitation (§§{sec_scheduler}–§{num:sec_practice}) :**
  - Échauffement + budget WSD/cosinus $B_T$, taille du lot critique $b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$, taux caché $\mu\text{P}$ en $\eta/m$, écrêtage ($\theta=1$) et EMA des poids.

<!--en:223f6751-->
::: {.slide title="Comment parcourir le chapitre §{num:chap_optimization} et l'annexe mathématique"}

<!--en:123f19cf-->
[Guide d'étude]{.kicker}

<!--en:70b0b512-->
- **Parcours essentiel du praticien (§{sec_gd}–§{sec_adam}, §{sec_scheduler}–§{sec_batch_size}, §{sec_practice}) :**
  - Maîtriser les deux goulots d'étranglement (**§{sec_gd}–§{sec_sgd}**), l'évaluation expérimentale (**§{sec_test_models}**), le momentum et AdamW (**§{sec_momentum}–§{sec_adam}**), les calendriers de taux d'apprentissage (**§{sec_scheduler}**), la taille du lot critique (**§{sec_batch_size}**) et les diagnostics en production (**§{sec_practice}**).

<!--en:3da22afa-->
- **Passage à l'échelle avancé et méthodes matricielles (§{sec_muon}, §{sec_scaling}) :**
  - Étudier **§{sec_muon} (Muon)** pour la descente de plus forte pente en norme spectrale par polynômes de Newton-Schulz et **§{sec_scaling} (Passage à l'échelle)** pour le transfert direct des taux d'apprentissage entre largeurs via $\mu\text{P}$.

<!--en:5b1bf5f3-->
- **Lien avec les chapitres suivants et les démonstrations :**
  - `TinyLM`, son chargeur d'octets WikiText-103 et son cadre d'entraînement AdamW avec calendrier réapparaissent dans les chapitres consacrés à l'attention, aux transformeurs, aux modèles à espace d'états et aux performances.
  - Les calculs concis qui guident directement le réglage des hyperparamètres figurent dans le fil du texte ; les démonstrations complètes de convergence et l'analyse convexe se trouvent dans le **chapitre §{num:chap_mdl-optimization} (*Mathématiques pour l'apprentissage profond : optimisation*)**.

<!--en:f508964c-->
**À suivre (§{sec_gd} Paysages et descente de gradient) :** comment la courbure directionnelle et le nombre de conditionnement $\kappa = \lambda_{\max}/\lambda_{\min}$ déterminent la taille de pas maximale stable et le bord de stabilité.
