<!--en:99f029dc-->
# Préliminaires

<!--en:1c878d5c-->
Pour bien préparer votre plongée dans l'apprentissage profond, il vous faudra quelques compétences essentielles de survie : (i) les techniques permettant de stocker et de manipuler en mémoire des données multidimensionnelles (:numref:`sec_ndarray`) ; (ii) les outils servant à charger et à nettoyer des données tabulaires issues de fichiers bruts, comportant des valeurs manquantes et des champs textuels catégoriels (:numref:`sec_pandas`) ; (iii) une bonne aisance avec les opérations d'algèbre linéaire qui transforment des représentations de grande dimension et en mesurent la taille (:numref:`sec_linear-algebra`) ; (iv) le calcul différentiel pour déterminer dans quelle direction ajuster chaque paramètre afin de diminuer une fonction de perte (:numref:`sec_calculus`) ; (v) la différentiation automatique afin que le framework applique à votre place la règle de la chaîne à travers des millions de paramètres (:numref:`sec_autograd`) ; et (vi) une maîtrise opérationnelle des probabilités et de la statistique, notre langage premier pour raisonner en présence d'incertitude et distinguer un signal réel du bruit d'échantillonnage (:numref:`sec_prob`).

<!--en:b260a88f-->
Ce que l'apprentissage profond ajoute à l'algèbre linéaire, à l'analyse et aux probabilités classiques, c'est l'*échelle* : nous les appliquons à des millions ou des milliards de variables là où tout calcul à la main est hors de question. Y parvenir repose sur deux piliers logiciels que tous les chapitres suivants tiendront pour acquis : les *bibliothèques tensorielles*, qui appliquent en parallèle des opérations compilées à des tableaux entiers de nombres sur les CPU et les GPU, et la *différentiation automatique*, qui dérive mécaniquement des programmes numériques quelconques.

<!--en:f80eaf99-->
Ce chapitre propose une mise à niveau rapide et concrète sur l'ensemble de ces prérequis. Si vous êtes déjà à l'aise avec NumPy, l'algèbre linéaire et le calcul différentiel à plusieurs variables, vous pouvez parcourir rapidement les passages familiers, même si nous vous conseillons vivement de lire la :numref:`sec_autograd` sur la différentiation automatique ainsi que la :numref:`sec_prob` sur les erreurs types et l'estimation statistique, car la suite de l'ouvrage s'y appuie constamment. Pour un socle théorique plus approfondi assorti des démonstrations complètes, notre annexe *Mathématiques pour l'apprentissage profond* développe en détail l'algèbre linéaire (:numref:`chap_mdl-linear-algebra`), le calcul différentiel (:numref:`chap_mdl-calculus`) ainsi que les probabilités et la statistique (:numref:`chap_mdl-probability-statistics`).

<!--en:f95cd064-->
Fondements mathématiques et piliers logiciels de l'apprentissage profond<br>**tenseurs · prétraitement des données · algèbre linéaire · calcul différentiel · différentiation automatique · probabilités**

<!--en:6cf1b367-->
::: {.slide title="Pourquoi l'apprentissage profond repose sur deux piliers logiciels"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:ae10ee56-->
- **L'échelle met en échec le code scalaire :** un lot Fashion-MNIST de 256 images contient $200{,}704$ pixels ; les modèles de fondation mettent à jour $10^9\text{--}10^{12}$ poids par pas.

<!--en:a3dfb076-->
- **Pilier 1 – Noyaux sur tenseurs contigus :** ranger les données dans des tampons RAM/VRAM non empaquetés et transformer des lots entiers sur les unités SIMD et GPU.

<!--en:4f0d8e66-->
- **Pilier 2 – Autograd en mode inverse :** enregistrer le graphe d'exécution pour obtenir tous les gradients des paramètres $\nabla_{\mathbf{w}} L$ en un seul balayage arrière.

<!--en:b7e16f22-->
- **Socle statistique :** borner l'incertitude sur le jeu de test ($\sigma/\sqrt{n}$) et réviser les croyances grâce à la formule de Bayes.

<!--en:0b98ef17-->
::: {.slide title="Anatomie d'une itération complète d'apprentissage automatique"}

<!--en:23989a1a-->
[La boucle d'apprentissage]{.kicker}

<!--en:9a266d27-->
- **Des données aux tenseurs :** analyser les tables brutes, imputer les valeurs manquantes sans fuite d'information et regrouper les lots dans des tampons contigus `float32` / `bfloat16`.

<!--en:f26dd743-->
- **Passe avant :** projeter les entrées vers les logits de classes par produits matriciels en lot $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$.

<!--en:23471840-->
- **Perte et balayage arrière :** évaluer la perte scalaire $L$ et rétropropager les produits vecteur-jacobienne afin de calculer $\nabla_{\mathbf{W}} L$.

<!--en:5ce4354d-->
- **Mise à jour et évaluation statistique :** actualiser les paramètres et quantifier les barres d'erreur à échantillon fini.

<!--en:1505df49-->
::: {.slide title="Exemples concrets servant de fil conducteur à chaque section"}

<!--en:05adf916-->
[Fil conducteur pédagogique]{.kicker}

<!--en:a48d1fdf-->
- **Tenseurs et algèbre linéaire (lot `images`) :** mini-lot Fashion-MNIST `(256, 1, 28, 28)` aplati en $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ puis multiplié par $\mathbf{W} \in \mathbb{R}^{784 \times 10}$.

<!--en:e733e01c-->
- **Prétraitement des données (`house_tiny.csv`) :** 10 maisons avec pièces manquantes, toitures catégorielles et écarts d'échelle de $500\times$.

<!--en:ab706a3d-->
- **Calcul différentiel et autograd (perte linéaire et flot de contrôle) :** ajuster $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2$ sur 3 points et dériver à travers des boucles Python.

<!--en:3f8a21a9-->
- **Probabilités (lancers de pièce et dépistage) :** bandes de confiance en $1/\sqrt{n}$ et diagnostic médical bayésien en deux étapes.

<!--en:caba10a0-->
::: {.slide title="Comment parcourir les préliminaires et l'annexe mathématique"}

<!--en:123f19cf-->
[Guide d'étude]{.kicker}

<!--en:9b3735d4-->
- **Approche pratique orientée systèmes :** chaque notion s'accompagne directement de code exécutable illustrant formes, types numériques, partage mémoire et gradients.

<!--en:094e4495-->
- **Sections incontournables :** même avec une bonne maîtrise de NumPy et de l'analyse, étudier **la section sur autograd** pour la sémantique du graphe (`detach`, pièges des opérations sur place) et **la section sur les probabilités** pour les erreurs types à échantillon fini.

<!--en:168f56e1-->
- **Démonstrations théoriques approfondies :** consulter les **chapitres §{num:chap_mdl-linear-algebra}, §{num:chap_mdl-calculus} et §{num:chap_mdl-probability-statistics} (annexe mathématique)** pour la SVD, les identités de calcul matriciel et l'asymptotique du maximum de vraisemblance.
