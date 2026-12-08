<!--en:61d6eacc-->
# Le dropout

<!--en:a0b2a3fa-->
Lorsqu'un réseau surparamétré s'entraîne pendant de nombreuses époques sur des données rares ou bruitées, il finit par mémoriser les singularités de l'échantillon d'entraînement ainsi que les étiquettes corrompues (:numref:`sec_generalization_deep`). Là où la décroissance des poids (:numref:`sec_weight_decay`) pénalise les poids de grande amplitude et où l'arrêt précoce (:numref:`subsec_early_stopping`) interrompt l'entraînement avant la mémorisation tardive, le *dropout* :cite:`Hinton.Srivastava.Krizhevsky.ea.2012,Srivastava.Hinton.Krizhevsky.ea.2014` régularise un réseau en injectant directement un bruit multiplicatif dans ses couches cachées au cours de l'entraînement : à chaque passe avant, chaque unité cachée est annulée indépendamment avec la probabilité $p$, ce qui contraint chaque unité à apprendre des caractéristiques fiables sans compter sur des unités partenaires particulières (phénomène de *coadaptation*). Au moment du test, le dropout est désactivé et le réseau complet s'exécute de façon déterministe.

<!--en:5efc8186-->
Dans cette section, nous formulons le masquage et le rééchelonnement du dropout inversé, nous l'implémentons de zéro puis de façon concise dans un MLP à deux couches cachées sur Fashion-MNIST, et nous montrons, sur une expérience à fort bruit d'étiquetage, comment le dropout ralentit la mémorisation et quel gain d'exactitude de validation il procure.

<!--en:4d7e7e87-->
## Bruit dans les couches cachées

<!--en:0f0f89be-->
### Masquage et rééchelonnement (dropout inversé)

<!--en:45a6bf3d-->
Injecter un bruit aléatoire dans les entrées pendant l'entraînement favorise des fonctions régulières et résilientes aux perturbations :cite:`Bishop.1995` ; en effet, pour un modèle linéaire $\mathbf{w}^\top\mathbf{x} + b$ sous perte quadratique, ajouter aux entrées un bruit indépendant centré de variance $s^2$ ajoute $s^2\|\mathbf{w}\|_2^2$ à la perte espérée, ce qui correspond exactement à la décroissance des poids $\ell_2$. Le dropout étend cette injection de bruit aux couches cachées au moyen d'un masquage binaire aléatoire.

<!--en:975cc0ee-->
Pour une activation cachée $h_j$ et une *probabilité de dropout* $p \in [0, 1)$, nous tirons à chaque pas d'entraînement un masque de Bernoulli indépendant $\xi_j \in \{0, 1\}$ tel que $P(\xi_j = 0) = p$ et $P(\xi_j = 1) = 1 - p$, puis nous remplaçons $h_j$ par

<!--en:c01ee068-->
Diviser les activations survivantes par $1 - p$ pendant l'entraînement (technique du *dropout inversé*) préserve l'espérance sans biais :

<!--en:0d43bfcb-->
Puisque $\mathbb{E}[h_j'] = h_j$ est conservée durant l'entraînement, **au moment de l'inférence nous désactivons simplement le dropout ($h_j' = h_j$) sans aucun rééchelonnement des poids**. (Notons que, pour un modèle de régression linéaire avec dropout sur les entrées, la formule de variance $\mathrm{Var}[x_j'] = \frac{p}{1-p}x_j^2$ ajoute une pénalité ridge adaptative $\mathbb{E}[(\mathbf{w}^\top\mathbf{x}' + b - y)^2] = (\mathbf{w}^\top\mathbf{x} + b - y)^2 + \frac{p}{1-p}\sum_j x_j^2 w_j^2$ à la perte quadratique ; dans un réseau profond non linéaire, comme $\mathbb{E}[\mathrm{ReLU}(z)] \neq \mathrm{ReLU}(\mathbb{E}[z])$, le réseau déterministe utilisé au test constitue une approximation efficace de l'ensemble des $2^h$ sous-réseaux élagués ; voir l'exercice :exref:`ex_dropout-monte-carlo-dropout` et l'exercice :exref:`ex_dropout-geometric-mean`.)

<!--en:50c31334-->
## Implémentation

<!--en:3a469f20-->
### La couche de dropout

<!--en:86fe8cc3-->
Notre fonction écrite de zéro `dropout_layer(X, dropout)` tire un tenseur uniforme sur $[0, 1)$, conserve les éléments $\geq$ `dropout` et divise par `1.0 - dropout` (en renvoyant des zéros lorsque `dropout == 1`) :

<!--en:fef4737c-->
Testons `dropout_layer` sur un tenseur de taille $2 \times 8$ avec les probabilités de dropout $0$, $0.5$ et $1$. Nous appliquons également $p = 0.2$ à un vecteur d'un million de uns et vérifions que sa moyenne et sa variance empiriques correspondent aux valeurs théoriques $1$ et $p/(1 - p) = 0.25$.

<!--en:d4963cb5-->
### Définition et entraînement du modèle à partir de zéro

<!--en:2d29f689-->
Nous appliquons le dropout aux sorties de chaque couche cachée juste après son activation ReLU (:numref:`fig_dropout2`), en ne l'activant *que* pendant l'entraînement. Ci-dessous, nous définissons notre classifieur à deux couches cachées initialisé selon He, `DropoutMLPScratch` ($784 \to 256 \to 256 \to 10$), doté de deux probabilités de dropout distinctes `dropout_1` et `dropout_2` :

<!--en:b5317627-->
![À chaque pas d'entraînement, le dropout réduit au silence un sous-ensemble aléatoire d'unités cachées ($h_2$ et $h_5$ illustrées ici) ainsi que leurs connexions incidentes.](../img/dropout2.svg)

<!--en:0cb00fbd-->
Les couches testent `autograd.is_training()`, qui ne vaut vrai qu'à l'intérieur de `autograd.record()`.

<!--en:ae0b4b2d-->
Les couches testent `self.training`, que l'appel `model.eval()` de l'entraîneur place à `False`.

<!--en:04c950dd-->
Les couches testent `self.training`, que notre méthode `Module.call` renseigne à partir de l'argument `training` transmis par Keras.

<!--en:ff8410a7-->
Les couches testent `self.deterministic`, que la vue d'évaluation de l'entraîneur place à `True`.

<!--en:a63aea76-->
Instancions maintenant `DropoutMLPScratch` avec `dropout_1 = 0.2` après la première couche cachée, `dropout_2 = 0.5` après la seconde et un taux d'apprentissage `lr = 0.1` (en regroupant les hyperparamètres dans `hparams` pour les réutiliser plus bas), puis entraînons-le pendant $20$ époques sur Fashion-MNIST :

<!--en:c0d81a71-->
Remarquez que, durant les premières époques, la perte d'entraînement se situe *au-dessus* de la perte de validation, car la perte d'entraînement est évaluée avec les masques bruités de dropout actifs tandis que la perte de validation utilise le réseau complet déterministe.

<!--en:41f09a2d-->
### Implémentation concise

<!--en:8ff0824f-->
En utilisant les couches `Dropout` du framework à l'intérieur de `Sequential`, nous pouvons exprimer exactement la même architecture à deux couches cachées en quelques lignes :

<!--en:47353cd0-->
## Effets du dropout en présence de bruit d'étiquetage

<!--en:f05f1e41-->
Sur l'intégralité du jeu de données Fashion-MNIST à $60{,}000$ images pendant 20 époques, un MLP non régularisé surapprend à peine, laissant peu d'occasions au dropout de se démarquer. Pour observer le dropout lutter contre une mémorisation sévère, nous reprenons le banc d'essai à $1{,}000$ images bruitées de la :numref:`subsec_early_stopping`, en corrompant aléatoirement $40\%$ des étiquettes d'entraînement via `d2l.corrupt` ($\sim 36\%$ d'étiquettes erronées, repérées par le masque booléen `wrong = labels != y`) :

<!--en:f0109cff-->
Nous entraînons maintenant `DropoutMLP` pendant $200$ époques sur `(X, labels)` avec une probabilité de dropout `p = 0` (sans dropout) contre `p = 0.5` dans les deux couches cachées, en utilisant `d2l.Tracker` pour enregistrer l'exactitude sur le sous-ensemble d'entraînement corrompu `X[wrong]` parallèlement à l'exactitude de validation mise de côté sur `X_val` :

<!--en:ede111f2-->
Observons les deux trajectoires :

<!--en:97b673e3-->
- **Sans dropout ($p = 0$) :** dès l'époque 100, le MLP mémorise $100\%$ des étiquettes d'entraînement corrompues, et l'exactitude de validation se dégrade de $\sim 10$ points de pourcentage par rapport à son pic initial.

<!--en:47caeb0e-->
- **Avec dropout ($p = 0.5$) :** la mémorisation des étiquettes erronées ralentit. À l'époque 200, le MLP n'en reproduit qu'environ $70$–$85\%$ au lieu de la totalité, et l'exactitude de validation sur les 10 dernières époques est **supérieure de 3 à 6 points de pourcentage** à celle du réseau non régularisé. La courbe des étiquettes erronées continue néanmoins de monter : le dropout retarde les dégâts plutôt qu'il ne les supprime, raison pour laquelle on le combine avec l'arrêt précoce.

<!--en:51962aae-->
En pratique, le dropout est particulièrement précieux lorsque le nombre de paramètres écrase la taille du jeu de données et que l'entraînement s'étend sur de nombreuses époques (comme dans les classifieurs de vision du début des années 2010 tels qu'AlexNet à la :numref:`sec_alexnet`) ; lors du préentraînement en une seule passe des modèles de fondation ou directement avant des couches de normalisation par lots (:numref:`sec_batch_norm`, où l'inflation de variance d'un facteur $1/(1-p)$ durant l'entraînement crée un décalage de variance entre entraînement et test :cite:`Li.Chen.Hu.ea.2019`), le dropout est généralement réduit ou omis.

<!--en:30ac03ff-->
## Résumé

<!--en:a75b41b0-->
Le dropout inversé annule indépendamment chaque activation cachée avec la probabilité $p$ et rééchelonne les activations survivantes d'un facteur $1/(1 - p)$ pendant l'entraînement. Comme ce rééchelonnement préserve $\mathbb{E}[h_j'] = h_j$ tout en injectant une variance $\frac{p}{1 - p}h_j^2$, le réseau complet non masqué s'exécute de manière déterministe au moment du test sans aucun rééchelonnement des poids. Sur des jeux de données petits ou bruités où le nombre de paramètres dépasse largement la taille de l'échantillon, le dropout décourage la coadaptation fragile entre unités cachées, ralentit la mémorisation des étiquettes corrompues et relève l'exactitude de validation de plusieurs points de pourcentage. Parce qu'il retarde la mémorisation finale plutôt qu'il ne l'empêche, le dropout donne sa pleine mesure aux côtés de l'arrêt précoce et de la décroissance des poids.

<!--en:2294243a-->
## Exercices

<!--en:75cbaf74-->
1. [code] **Probabilités de dropout.** Le modèle de cette section éteint les unités avec la probabilité 0,2 après la première couche cachée et 0,5 après la seconde.
    1. Entraînez-le en permutant ces deux probabilités, puis en les fixant toutes deux à 0,5 et enfin toutes deux à 0,8. Pour chaque exécution, rapportez la meilleure exactitude de validation. Quelle couche tolère la probabilité la plus élevée ?
    1. La classe `Trainer` calcule la perte d'entraînement qu'elle trace avec les masques activés. Une fois l'entraînement terminé, évaluez la perte sur les images d'entraînement en désactivant les masques, puis comparez l'écart entre perte d'entraînement et perte de validation pour les réseaux entraînés avec et sans dropout.

<!--en:d9ad732f-->
1. **Dropout et initialisation de He.** L'initialisation de He de la :numref:`subsec_he_init` choisit la variance des poids de façon que le carré moyen des pré-activations reste identique d'une couche à la suivante.
    1. Pendant l'entraînement, de quel facteur un dropout de probabilité $p$ multiplie-t-il le carré moyen des pré-activations de la couche suivante ? Donnez ce facteur pour chacune des deux couches de dropout du modèle de cette section.
    1. Dans un réseau comportant $K - 1$ couches cachées, chacune suivie d'un dropout de probabilité $p$, comment ce facteur croît-il avec $K$ ? L'initialisation doit-elle le compenser, sachant que le réseau s'exécute sans dropout au moment du test ? Reliez votre réponse au décalage entre entraînement et test provoqué par le dropout devant une couche de normalisation par lots.

<!--en:6f5aa4d6-->
1. [code] **Dropout de Monte-Carlo.** Au lieu de désactiver le dropout au moment du test, laissez-le actif dans le modèle entraîné `DropoutMLPScratch` et effectuez $T = 20$ passes avant par image de validation, puis faites la moyenne des sorties softmax :cite:`Gal.Ghahramani.2016`. Comparez l'exactitude et la calibration (la moyenne de la plus grande probabilité softmax rapportée à l'exactitude) à celles de la passe unique du réseau complet. Comment évolue l'exactitude lorsque $T$ passe de 1 à 20 ?
   :exlabel:`ex_dropout-monte-carlo-dropout`

<!--en:db8d98d7-->
1. [code] **Dropout et décroissance des poids.** La décroissance des poids et le dropout régularisent tous deux le modèle de cette section, par des mécanismes différents. Évaluez chaque exécution par sa meilleure exactitude de validation ainsi que par l'écart entre perte d'entraînement et perte de validation, ces deux pertes étant mesurées avec les masques désactivés.
    1. En fixant les deux probabilités de dropout à zéro, ajoutez une décroissance des poids comme à la :numref:`sec_weight_decay` avec les intensités $\lambda \in \{10^{-4}, 10^{-3}, 10^{-2}\}$. Comparez ces exécutions à celles avec et sans dropout de cette section.
    1. Conservez les probabilités de dropout à 0,2 et 0,5 puis ajoutez la décroissance des poids aux mêmes intensités. Les effets des deux régularisateurs sont-ils additifs, présentent-ils des rendements décroissants ou s'annulent-ils mutuellement ?

<!--en:3505f5e8-->
1. **Le dropout au moment du test.** ● Fixez `dropout_1` à zéro, de sorte que seule la seconde couche cachée soit masquée, et faites parcourir à $\boldsymbol{\xi}$ l'ensemble de ses masques. Notons $\mathbf{o}(\boldsymbol{\xi})$ et $\hat{\mathbf{y}}(\boldsymbol{\xi})$ les logits et la sortie softmax sous le masque $\boldsymbol{\xi}$, qui apparaît avec la probabilité $P(\boldsymbol{\xi})$. Montrez que les logits du réseau complet valent $\sum_{\boldsymbol{\xi}} P(\boldsymbol{\xi})\, \mathbf{o}(\boldsymbol{\xi})$. Montrez en outre que sa sortie softmax est égale à la moyenne géométrique pondérée normalisée

    $$\tilde{y}_j = \frac{\prod_{\boldsymbol{\xi}} \hat{y}_j(\boldsymbol{\xi})^{P(\boldsymbol{\xi})}}{\sum_k \prod_{\boldsymbol{\xi}} \hat{y}_k(\boldsymbol{\xi})^{P(\boldsymbol{\xi})}}.$$

    Expliquez pourquoi aucune de ces deux égalités ne reste vraie en général dès que `dropout_1` est non nul.
   :exlabel:`ex_dropout-geometric-mean`

<!--en:f1aa5423-->
[Discussions](https://d2l.discourse.group/t/100)

<!--en:0f39d062-->
[Discussions](https://d2l.discourse.group/t/101)

<!--en:02567678-->
[Discussions](https://d2l.discourse.group/t/261)

<!--en:a723aec0-->
[Discussions](https://d2l.discourse.group/t/17987)

<!--en:abfa3783-->
Le dropout : régularisation par bruit multiplicatif caché<br>**coadaptation · dropout inversé en $1/(1-p)$ · sémantique entraînement contre test · ralentissement de la mémorisation d'étiquettes bruitées**

<!--en:c85aadba-->
::: {.slide title="Pourquoi injecter un bruit aléatoire dans les unités cachées ?"}

<!--en:fe8bdd90-->
[Motivation et coadaptation]{.kicker}

<!--en:17115cf4-->
- **Trois régularisateurs complémentaires :** la décroissance des poids pénalise les grandes normes $\|\mathbf{W}\|_{\textrm{F}}^2$ ; l'arrêt précoce stoppe l'entraînement avant la mémorisation tardive du bruit ; le **dropout** (Srivastava et al., 2014) annule aléatoirement chaque unité cachée avec la probabilité $p$ à chaque pas d'entraînement.

<!--en:d367b0d1-->
- **Empêcher la coadaptation des unités cachées :** lorsque les unités sont toujours présentes ensemble, des groupes de neurones peuvent s'allier pour corriger des erreurs d'entraînement isolées. Le masquage aléatoire oblige chaque unité à extraire des caractéristiques utiles aux côtés de sous-ensembles aléatoires de partenaires.

<!--en:a48c14f4-->
::: {.slide title="Échauffement : un bruit sur les entrées équivaut à une pénalité L2"}

<!--en:677b1197-->
[Le bruit comme régularisation]{.kicker}

<!--en:a4dc89de-->
- **Équivalence de Bishop (1995) :** perturber les entrées par un bruit centré $\boldsymbol{\epsilon}$ de variance $s^2$ a un terme croisé nul ($\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$) et ajoute une pénalité ridge $\ell_2$ exacte $s^2\|\mathbf{w}\|_2^2$.

<!--en:9b65913a-->
- **Du bruit additif au bruit multiplicatif :** le dropout étend l'injection de bruit à un masquage multiplicatif binaire sur chaque couche cachée.

<!--en:1d5a6fda-->
::: {.slide title="Dropout inversé : masquage et rééchelonnement en 1/(1 − p)"}

<!--en:6f14e397-->
[Formulation mathématique]{.kicker}

<!--en:feb83ec5-->
- **Espérance d'entraînement sans biais ($\mathbb{E}[h_j'] = h_j$) :** diviser les unités survivantes par $1 - p$ pendant l'entraînement garantit $\mathbb{E}[h_j'] = p \cdot 0 + (1 - p)\frac{h_j}{1 - p} = h_j$.

<!--en:c8f9ea6a-->
- **Surcoût nul au moment du test :** à l'inférence, on désactive simplement le dropout ($h_j' = h_j$) sans aucun rééchelonnement des poids.

<!--en:d6d78254-->
::: {.slide title="Inflation de la variance sous dropout inversé"}

<!--en:e608a2ca-->
[Échelle du moment d'ordre deux]{.kicker}

<!--en:79b09a6e-->
- **Échelle du bruit multiplicatif :** pour $p = 0.5$, les survivants doublent ($2\times$) et l'écart-type injecté atteint $100\%$ de $|h_j|$ ; pour $p = 0.8$, les survivants sont multipliés par $5\times$ ($\textrm{std} = 2|h_j|$).

<!--en:3a4d2ed7-->
- **Décalage du moment d'ordre deux :** comme l'entraînement gonfle $\mathbb{E}[(h_j')^2]$ d'un facteur $\frac{1}{1-p}$, placer le dropout juste avant une couche BatchNorm décale sa variance glissante entre l'entraînement et l'inférence.

<!--en:2ab8cadc-->
::: {.slide title="Pénalité ridge adaptative face à l'écart non linéaire au test"}

<!--en:9e4ccb43-->
[Exactitude linéaire contre approximation ReLU]{.kicker}

<!--en:ec10d4d7-->
Quel lien unit le réseau déterministe utilisé au test ($h_j' = h_j$) aux $2^h$ sous-réseaux aléatoires échantillonnés durant l'entraînement ?

<!--en:2c5c5429-->
**1. Pénalité ridge adaptative exacte sur une couche linéaire :**

<!--en:e6075348-->
- Pénalise chaque poids $w_j^2$ proportionnellement à l'énergie $x_j^2$ de sa caractéristique (les caractéristiques fréquentes sont régularisées plus fortement).

<!--en:e19a6e3b-->
**2. Écart d'espérance non linéaire ($\mathbb{E}[\mathrm{ReLU}(z)] \neq \mathrm{ReLU}(\mathbb{E}[z])$) :**

<!--en:487e66ce-->
| $(h_1', h_2')$ pour $p = 0.5$ | $(0, 0)$ | $(2, 0)$ | $(0, 2)$ | $(2, 2)$ |

<!--en:f2de7e52-->
| Pré-activation $z = h_1' - h_2'$ | $0$ | $+2$ | $-2$ | $0$ |

<!--en:75365b9c-->
- La moyenne des ReLU élaguées vaut $\mathbb{E}[\mathrm{ReLU}(z)] = 0.5$, alors que le réseau déterministe au test donne $\mathrm{ReLU}(\mathbb{E}[z]) = \mathrm{ReLU}(0) = 0$.

<!--en:552dc9c0-->
::: {.slide title="Implémenter le dropout inversé en trois lignes de code"}

<!--en:e0151bb4-->
[Couche écrite de zéro]{.kicker}

<!--en:9cfc761a-->
La fonction `dropout_layer(X, dropout)` tire des nombres aléatoires uniformes dans $[0, 1)$, conserve les éléments $\ge p$ et les rééchelonne par $1 / (1 - p)$ :

<!--en:fedcb087-->
::: {.slide title="Où placer le dropout dans un MLP multicouche"}

<!--en:beee0837-->
[Architecture et bascule de mode]{.kicker}

<!--en:75453b18-->
On insère le dropout immédiatement après l'activation ReLU de chaque couche cachée : il est actif **uniquement pendant l'entraînement** et court-circuité en validation ou en inférence :

<!--en:f920b335-->
- **MLP Fashion-MNIST à deux couches cachées :** $784 \to 256 \to 256 \to 10$ ($269{,}322$ paramètres, initialisés selon He).

<!--en:4ee54bf3-->
- **Taux de dropout par couche :** dropout plus faible près de l'entrée (`dropout_1 = 0.2`) afin de préserver le signal brut des caractéristiques ; dropout plus fort en profondeur (`dropout_2 = 0.5`) où le risque de coadaptation est maximal.

<!--en:3d66c908-->
- **Masquage automatique lors de la passe arrière :** puisque $h_j' = \frac{\xi_j}{1 - p}h_j$, autograd multiplie par $0$ les gradients traversant les unités éteintes et par $\frac{1}{1 - p}$ ceux des unités survivantes.

<!--en:dc3fb122-->
::: {.slide title="Définir et entraîner DropoutMLPScratch"}

<!--en:f6f46dbb-->
[Modèle écrit de zéro]{.kicker}

<!--en:9676c0e6-->
Dans `DropoutMLPScratch`, on protège chaque appel à `dropout_layer` par l'indicateur de mode d'entraînement du framework :

<!--en:b32bb124-->
::: {.slide title="Courbe d'entraînement sur 20 époques sur Fashion-MNIST complet"}

<!--en:0b6411a5-->
[Banc d'essai sur jeu complet]{.kicker}

<!--en:af67f020-->
L'entraînement de `DropoutMLPScratch` pendant $20$ époques sur les $60{,}000$ images atteint une exactitude de validation de $\sim 87\%$ :

<!--en:0523388a-->
- **Pourquoi la perte d'entraînement reste *au-dessus* de la perte de validation au début :** `train_loss` est évaluée sur des réseaux élagués et bruités ($p_1 = 0.2, p_2 = 0.5$), tandis que `val_loss` utilise l'approximation d'ensemble non masquée.

<!--en:a6022661-->
- **Peu de surapprentissage sur $60{,}000$ images propres :** en $20$ époques, même un MLP non régularisé surapprend à peine sur le jeu de données complet ; l'apport réel du dropout apparaît lors du test suivant sous bruit d'étiquetage.

<!--en:5262f50c-->
::: {.slide title="Implémentation concise avec les couches Dropout du framework"}

<!--en:05952cca-->
[API de haut niveau]{.kicker}

<!--en:2d4e70db-->
Les conteneurs `Sequential` du framework intercalent des modules `Dropout(p)` après chaque `ReLU`, basculant automatiquement les masques entre les modes `train` et `eval` au sein de `Trainer` :

<!--en:0933aeea-->
::: {.slide title="Combattre la mémorisation sous 40 % d'étiquettes corrompues"}

<!--en:9c425cb9-->
[Test de résistance au bruit d'étiquetage]{.kicker}

<!--en:b5b23e5d-->
Sur le banc d'essai à $1{,}000$ images dont $40\%$ des étiquettes sont retirées au hasard ($\sim 36\%$ erronées), on entraîne `DropoutMLP` pendant $200$ époques avec $p = 0$ contre $p = 0.5$ :

<!--en:ec5ac706-->
- **Sans dropout ($p = 0$, en bleu) :** mémorise $100\%$ des étiquettes erronées dès l'époque 100 (`C0--`), faisant chuter l'exactitude de validation (`C0-`) de $\sim 10$ points par rapport à son pic initial.

<!--en:fdefe227-->
- **Avec dropout ($p = 0.5$, en orange) :** ralentit la mémorisation des étiquettes erronées (`C1--`, $70$–$85\%$ reproduites à l'époque 200 et encore en hausse) et termine avec **3 à 6 points de pourcentage de plus** en exactitude de validation (`C1-`).

<!--en:0821d58e-->
::: {.slide title="Trois interprétations complémentaires du dropout"}

<!--en:2d703e6e-->
[Perspectives théoriques]{.kicker}

<!--en:1ef0f1c3-->
- **Régularisation adaptative par le bruit :** injecte une variance multiplicative $\mathrm{Var}[h_j'] = \frac{p}{1-p}h_j^2$, pénalisant les poids des caractéristiques à forte énergie en $\propto \frac{p}{1-p}x_j^2 w_j^2$.

<!--en:6901205e-->
- **Anti-coadaptation (Hinton et al.) :** toute paire d'unités coapparaît avec la probabilité $(1 - p)^2$ ($25\%$ en $p = 0.5$), brisant les coalitions fragiles à plusieurs unités sur les étiquettes bruitées.

<!--en:0bb787ad-->
- **Ensemble implicite de sous-réseaux :** partage les poids entre $2^h$ sous-réseaux élagués ($2^{512} \approx 10^{154}$ masques dans ce MLP à 2 couches).

<!--en:1ed0b0a3-->
::: {.slide title="Quand utiliser le dropout – et quand l'éviter"}

<!--en:57bd6a5d-->
[Recommandations d'ingénierie modernes]{.kicker}

<!--en:69ef322e-->
- **Couches denses sur données petites ou bruitées ($p \in [0.2, 0.5]$) :** un rapport $p/n$ élevé sur de nombreuses époques crée un fort risque de coadaptation.

<!--en:e85e86fe-->
- **Transformeurs multi-époques ($p \approx 0.1$) contre LLM à époque unique ($p = 0.0$) :** le préentraînement en une passe sur des billions de jetons voit des données fraîches à chaque pas, empêchant toute mémorisation au fil des époques.

<!--en:f5039e95-->
- **À éviter juste avant BatchNorm ($p = 0.0$) :** l'inflation du moment d'ordre deux en $\frac{1}{1-p}$ pendant l'entraînement provoque un décalage de variance entraînement/test dans les statistiques glissantes de BatchNorm (Li et al., 2019).

<!--en:b7ce1573-->
::: {.slide title="Vérification des acquis : dropout inversé, partenaires et variance"}

<!--en:ffcb46a8-->
[Vérification]{.kicker}

<!--en:79ad73f0-->
Vérifier la maîtrise mathématique et pratique du dropout :

<!--en:847acf37-->
1. **Dropout extrême ($p = 0.8$) :** si une unité cachée a pour activation $h_j = 1.0$ et que l'on applique un dropout inversé avec $p = 0.8$, quelle valeur prend une unité survivante, et que valent $\mathbb{E}[h_j']$ et $\mathrm{Var}[h_j']$ ?

<!--en:31170022-->
2. **Probabilité de coadaptation conjointe :** dans une couche cachée de 256 unités avec $p = 0.5$, combien d'unités survivent en moyenne par exemple, et sur quelle fraction des pas d'entraînement trois unités partenaires données $(j_1, j_2, j_3)$ sont-elles *toutes* actives ensemble ?

<!--en:f60f0533-->
3. **Oubli de désactiver le dropout au test :** quels symptômes apparaissent si l'on laisse accidentellement le modèle en mode entraînement lors de la validation ?

<!--en:557b98b6-->
**Réponses :**

<!--en:fac36778-->
1. **Pour $p = 0.8$ :** les survivants sont rééchelonnés à $1 / (1 - 0.8) = 5.0$ (ce qui survient $20\%$ du temps). La moyenne vaut $\mathbb{E}[h_j'] = 0.2 \times 5.0 = 1.0$, et la variance vaut $\mathrm{Var}[h_j'] = \frac{0.8}{0.2}(1.0)^2 = 4.0$ (écart-type $2.0 = 2|h_j|$).

<!--en:a2538629-->
2. **Survie des partenaires :** en moyenne $256 \times 0.5 = 128$ unités survivent, et tout triplet $(j_1, j_2, j_3)$ n'est coactif que sur $(1 - 0.5)^3 = 1/8 = 12.5\%$ des pas.

<!--en:de046b62-->
3. **Bogue au moment du test :** les prédictions de validation deviennent non déterministes d'un appel à l'autre et accusent une exactitude réduite sur une passe unique (sauf si l'on moyenne sur $T \ge 20$ passes de Monte-Carlo).

<!--en:fdbcfd4c-->
::: {.slide title="Résumé : la régularisation par dropout"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:f2929934-->
- **Masque inversé sans biais :** $h_j' = \frac{\xi_j h_j}{1 - p}$ maintient $\mathbb{E}[h_j'] = h_j$ pendant l'entraînement, de sorte que le réseau s'exécute sans aucun facteur d'échelle au test ($h_j' = h_j$).

<!--en:dcaa35e8-->
- **Régularisation adaptative :** injecte une variance multiplicative $\mathrm{Var}[h_j'] = \frac{p}{1-p}h_j^2$, agissant comme une pénalité $\ell_2$ pondérée par l'énergie sur les couches linéaires.

<!--en:13511773-->
- **Impact empirique :** sur Fashion-MNIST corrompu à $40\%$ ($n = 1{,}000$), $p = 0.5$ ralentit la mémorisation des étiquettes erronées et relève l'exactitude de validation de $3$–$6$ points de pourcentage.
