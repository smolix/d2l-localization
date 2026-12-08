<!--en:daab1405-->
# Perceptrons multicouches

<!--en:e2e253a5-->
Dans ce chapitre, nous présentons vos premiers réseaux de neurones *profonds*. Au :numref:`chap_classification`, la régression softmax attribuait un poids fixe à chacun des 784 pixels d'une image de vêtement Fashion-MNIST et additionnait les indices, de sorte que chaque pixel émettait le même vote en faveur d'une classe quel que soit son voisinage. Or un pixel lumineux peut appartenir à une manche, à la bandoulière d'un sac à main ou à un col, et seuls ses voisins permettent de trancher. Même sur quatre points binaires, aucune couche linéaire unique ne peut calculer le OU exclusif (XOR) de deux bits, limite mise en lumière en 1969 par Marvin Minsky et Seymour Papert à propos du *perceptron* monocouche de Frank Rosenblatt.

<!--en:92bec8c6-->
Les *perceptrons multicouches* (MLP) franchissent cette barrière linéaire en empilant une ou plusieurs *couches cachées* entièrement connectées – associant chacune une transformation affine et une fonction d'activation non linéaire – avant la couche de sortie, puis en entraînant toutes les couches conjointement par *rétropropagation* :cite:`Rumelhart.Hinton.Williams.ea.1988`. Nous commençons par montrer pourquoi les modèles linéaires échouent sur des interactions de caractéristiques telles que XOR, comment les couches cachées replient l'espace d'entrée en un nombre de régions linéaires exponentiel en la profondeur et comment se comportent les fonctions d'activation usuelles (ReLU, GELU, sigmoïde et $\tanh$) vis-à-vis de la dérivation (:numref:`sec_mlp`). Implémenter de zéro puis de façon concise un MLP ReLU à 256 unités sur Fashion-MNIST (:numref:`sec_mlp-implementation`) élimine environ un cinquième des erreurs de classification de la régression softmax ($\sim 87\%$ contre $\sim 84\%$ d'exactitude) pour un temps GPU par époque quasi identique, remplaçant les gabarits flous de vêtements entiers par des détecteurs de contraste localisés.

<!--en:774825a8-->
L'ajout de couches cachées soulève également trois questions fondamentales de l'apprentissage profond qui occupent le reste du chapitre. Premièrement, la :numref:`sec_backprop` établit les trois règles de calcul matriciel de la différenciation en mode inverse à travers un MLP, les vérifie face à la différenciation automatique à la précision machine et évalue les budgets de mémoire des activations et de FLOP de l'entraînement. Deuxièmement, la :numref:`sec_numerical_stability` suit la variance des signaux et des gradients à travers $K$ couches, établit les initialisations de *Xavier* et de *He* afin d'éviter la disparition et l'explosion des gradients dans un MLP à 10 couches, et montre pourquoi des poids aléatoires sont indispensables pour briser la symétrie entre unités cachées. Troisièmement, la :numref:`sec_generalization_deep` et la :numref:`sec_dropout` examinent pourquoi les réseaux fortement surparamétrés généralisent – en abordant la mémorisation d'étiquettes aléatoires, la double descente, le biais implicite de la descente de gradient, l'arrêt précoce et la régularisation par bruit multiplicatif via le *dropout* – avant que la :numref:`sec_kaggle_house` ne mette l'ensemble de ces outils en œuvre sur le banc d'essai de régression immobilière Ames Housing de Kaggle.

<!--en:c34a1e9b-->
Perceptrons multicouches : franchir la barrière linéaire<br>
**couches cachées · rétropropagation · initialisation préservant la variance · généralisation · dropout · Kaggle**

<!--en:74015760-->
::: {.slide title="Pourquoi les classifieurs linéaires plafonnent sur les tâches réelles"}

<!--en:acc8203e-->
[Le problème central]{.kicker}

<!--en:ef9c3705-->
- **Aucune interaction de caractéristiques (XOR) :** inverser le bit d'entrée $x_1$ dans le OU exclusif inverse la sortie selon la valeur de $x_2$ ; aucun hyperplan unique ne peut séparer les quatre sommets de $\{0, 1\}^2$.

<!--en:32fb9b82-->
- **Poids de pixels aveugles au contexte :** sur Fashion-MNIST, un pixel lumineux apporte exactement le même vote à une classe que ses voisins forment un col, une manche ou une bandoulière de sac, plafonnant l'exactitude linéaire vers $\sim 84\%$.

<!--en:ef3358bf-->
- **La solution de l'apprentissage profond :** insérer des couches cachées $\mathbf{H} = \phi(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$ qui apprennent des combinaisons non linéaires de caractéristiques conjointement avec le classifieur de sortie ($\sim 87\%$ d'exactitude).

<!--en:c494cd83-->
::: {.slide title="Trois défis fondamentaux des réseaux profonds"}

<!--en:d70cdc74-->
[Ce qu'introduit la profondeur]{.kicker}

<!--en:7a9116a5-->
1. **Calcul efficace des gradients :** les différences finies exigeraient $203{,}530$ passes avant par pas ; la *rétropropagation* calcule tous les gradients en un seul balayage inverse en mettant en cache les activations avant dans la mémoire vive du GPU.

<!--en:12095650-->
2. **Stabilité numérique en profondeur :** à travers $K$ couches, signaux et gradients traversent un produit de $K$ matrices de poids et de pentes, ce qui requiert les initialisations de *Xavier* et de *He* préservant la variance.

<!--en:e95fbf07-->
3. **Généralisation au-delà de l'interpolation :** les MLP surparamétrés peuvent mémoriser un bruit aléatoire tout en généralisant sur des données réelles grâce au biais implicite de la SGD, à l'arrêt précoce et au *dropout*.

<!--en:4b951351-->
::: {.slide title="Banc d'essai fil rouge : Fashion-MNIST à travers le chapitre"}

<!--en:1e178678-->
[Exemple fil rouge]{.kicker}

<!--en:22a276e5-->
- **Référence softmax ($784 \to 10$) :** $7{,}850$ paramètres ($0.8\textrm{ MB}$ d'activations pour $n = 256$) qui plafonnent à $\sim 84\%$ d'exactitude de validation.

<!--en:2167195f-->
- **MLP ReLU à 1 et 2 couches cachées :** passent à $203{,}530$–$269{,}322$ paramètres et atteignent $\sim 87\%$ d'exactitude pour un temps réel GPU par époque presque identique.

<!--en:9c6db4fd-->
- **Test de profondeur à 10 couches ($795{,}658$ paramètres) :** reste bloqué au hasard à $10\%$ sous une initialisation $\mathcal{N}(0, 0.01^2)$, mais s'entraîne proprement jusqu'à $85\text{--}87\%$ sous l'initialisation de He ($\tau = \sqrt{2/n_{\textrm{in}}}$).

<!--en:4c503820-->
::: {.slide title="Plan architectural et mathématique du chapitre"}

<!--en:99e0030a-->
[Plan du chapitre]{.kicker}

<!--en:390bf35c-->
- **Représentation et caractéristiques :** les activations non linéaires évitent l'effondrement linéaire, replient l'espace en $2^m$ morceaux avec la profondeur et apprennent des motifs de contraste au lieu de gabarits complets.

<!--en:f5cb7a9d-->
- **Optimisation et stabilité :** trois règles locales de VJP ($\mathbf{X}^\top\mathbf{G}$, $\mathbf{G}\mathbf{W}^\top$, $\odot\,\phi'$) s'exécutent en $\sim 2\times$ les FLOP avant ; imposer $h\tau^2\mathbb{E}[\phi'(z)^2] = 1$ évite la disparition et l'explosion des produits.

<!--en:f146a231-->
- **Généralisation et données tabulaires :** double descente, biais implicite de norme minimale, dropout inversé $h' = \xi h / (1 - p)$ et validation croisée Kaggle à 5 plis sans fuite de données.

<!--en:380a87fc-->
::: {.slide title="Vérification des acquis et guide d'étude du chapitre"}

<!--en:6a3f295c-->
[Vérification et synthèse]{.kicker}

<!--en:c04d3292-->
Avant d'aborder la première section, éprouver l'intuition sur deux questions fondamentales reliant les sections à venir :

<!--en:0d9160f3-->
1. **Effondrement linéaire :** si l'on empile 10 couches entièrement connectées de largeur $256$ sans fonctions d'activation ($\phi(z) = z$), le réseau possède-t-il un pouvoir expressif supérieur à celui d'une unique couche linéaire $784 \times 10$ ?

<!--en:c3236889-->
2. **Mémoire contre paramètres :** lors de l'entraînement d'un réseau profond sur des mini-lots de taille $n = 256$, pourquoi la mémoire des activations peut-elle aisément dépasser celle des paramètres même lorsque chaque couche cachée est plus étroite que l'entrée ?

<!--en:557b98b6-->
**Réponses :**

<!--en:c9289f5b-->
1. **Non :** $(\mathbf{X}\mathbf{W}^{(1)})\mathbf{W}^{(2)}\cdots\mathbf{W}^{(10)}$ se réduit par associativité à une unique matrice $\mathbf{X}\mathbf{W}$ de rang au plus $256$ (et au plus $10$ en sortie). Les activations non linéaires sont indispensables pour empêcher cet effondrement algébrique.

<!--en:58804622-->
2. **Échelle selon la taille du lot :** une matrice de poids $\mathbf{W}^{(k)} \in \mathbb{R}^{h \times h}$ stocke $h^2$ flottants indépendamment de la taille du lot, tandis que son activation avant mise en cache $\mathbf{H}^{(k)} \in \mathbb{R}^{n \times h}$ stocke $nh$ flottants par couche, croissant linéairement à la fois avec la taille du lot $n$ et avec la profondeur $K$.
