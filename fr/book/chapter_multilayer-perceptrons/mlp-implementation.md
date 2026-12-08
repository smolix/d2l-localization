<!--en:afc72d25-->
# Implémentation

<!--en:ac1d7b3f-->
Dans la :numref:`sec_mlp`, nous avons réglé à la main les poids d'un réseau ReLU à deux unités pour résoudre XOR. Laissons maintenant la SGD par mini-lots apprendre directement des caractéristiques cachées à partir des images de Fashion-MNIST. Insérer une unique couche cachée de $h = 256$ unités ReLU entre les $d = 784$ pixels d'entrée et les $q = 10$ logits de classes multiplie par 26 le nombre de paramètres ainsi que le nombre de FLOP par image ($203{,}530$ paramètres contre $7{,}850$ pour la régression softmax).

<!--en:880fe95e-->
Dans cette section, nous implémentons ce MLP à deux couches à la fois à partir de zéro (`MLPScratch`) et de manière concise (`MLP`) à l'aide des conteneurs `Sequential` des frameworks, vérifions notre réseau non entraîné au moyen de trois contrôles rapides avant entraînement, comparons directement sa courbe d'apprentissage et son temps GPU par époque à ceux de la régression softmax, puis observons les motifs de poids que les unités cachées apprennent dans $\mathbf{W}^{(1)}$.

<!--en:6275dcac-->
## Implémentation à partir de zéro

<!--en:c720f4d1-->
### Les paramètres et la passe avant

<!--en:71f690af-->
En aplatissant chaque image $28 \times 28$ en $d = 784$ caractéristiques, un MLP à une couche cachée comportant $h = 256$ unités cachées et $q = 10$ sorties (:numref:`fig_mdl-mlp-arch`) alloue quatre tenseurs de paramètres :

<!--en:316e64bc-->
![Architecture du MLP Fashion-MNIST : un mini-lot de $n$ images est aplati en $n \times 784$, envoyé à travers une couche affine et une activation ReLU vers une représentation cachée $\mathbf{H}$ de taille $n \times 256$, puis projeté vers les logits de classes $\mathbf{O}$ de taille $n \times 10$.](../img/mdl-mlp-arch.svg)

<!--en:6ddb187d-->
Afin de maintenir une comparaison directe rigoureusement contrôlée avec la régression softmax, nous initialisons les deux matrices de poids selon $\mathcal{N}(0, 0.01^2)$ et les deux biais à $0$ (nous verrons à la :numref:`sec_numerical_stability` pourquoi une initialisation aléatoire est indispensable pour briser la symétrie entre unités cachées, et comment l'initialisation de He améliore `std=0.01`) :

<!--en:bb2849d0-->
Implémentons ensuite de zéro l'activation élément par élément `relu(X)` en multipliant `X` par le masque booléen `X > 0`, de sorte que les éléments strictement positifs passent tels quels tandis que les éléments négatifs deviennent nuls :

<!--en:4514ddef-->
TensorFlow ne multiplie pas directement un tenseur flottant par un tenseur booléen ; nous convertissons donc d'abord le masque vers `X.dtype`.

<!--en:bf8bd2d7-->
Nous isolons ensuite la couche cachée dans `hidden(self, X)`, qui aplatit chaque mini-lot d'images en `(-1, self.num_inputs)` et calcule $\mathbf{H} = \mathrm{relu}(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$, si bien que `forward(self, X)` se contente de renvoyer les logits bruts des classes $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$ (consommés directement par `Classifier.loss`) :

<!--en:c74c4a87-->
### Vérifications avant l'entraînement

<!--en:46264d0b-->
Avant de lancer un entraînement prolongé, faire passer un minuscule extrait de 8 images à travers le réseau *non entraîné* permet de vérifier trois invariants en quelques millisecondes :

<!--en:2bb1d429-->
1. **Dimensions :** `H` est de forme `(8, 256)` et `O` de forme `(8, 10)`.

<!--en:f11edd71-->
2. **Perte initiale :** des poids proches de zéro produisent des logits proches de zéro ($\hat{y}_j \approx 1/10$), de sorte que la perte d'entropie croisée initiale se situe tout près de $\log 10 \approx 2.303$.

<!--en:90efbaf9-->
3. **Proportion d'unités ReLU actives :** avec des biais nuls et des poids symétriques, environ $50\%$ des pré-activations cachées sont strictement positives.

<!--en:70d292d9-->
### Entraînement

<!--en:b7ccf386-->
Entraînons maintenant `MLPScratch` pendant $30$ époques sur Fashion-MNIST avec une taille de mini-lot de $256$ et un taux d'apprentissage $\eta = 0.1$ (en passant `num_gpus=1` afin que `Trainer` utilise un GPU lorsqu'il y en a un) :

<!--en:d52bb9d8-->
## Implémentation concise

<!--en:d76a6124-->
Grâce au conteneur `Sequential` de chaque framework ainsi qu'aux couches linéaires et ReLU intégrées, nous pouvons exprimer exactement la même architecture en quelques lignes sans gérer manuellement les tableaux de paramètres (en initialisant les poids selon $\mathcal{N}(0, 0.01^2)$ et les biais à $0$ pour reproduire `MLPScratch`) :

<!--en:ee350d94-->
## Comparaison avec la régression softmax

<!--en:04762695-->
### Exactitude

<!--en:607f56cb-->
Entraînons le modèle concis `MLP` ainsi que `d2l.SoftmaxRegression` pendant $30$ époques avec des réglages identiques, en enregistrant le temps réel moyen par époque de chaque modèle dans `seconds` et sa trajectoire d'exactitude de validation dans `curves` :

<!--en:b53d9f1c-->
Tracer les trois historiques d'exactitude de validation contenus dans `curves` des époques 1 à 30 compare directement nos MLP écrit de zéro et concis à la référence linéaire softmax :

<!--en:1fe7fd7f-->
Pour lisser les fluctuations de validation d'une époque isolée, nous affichons l'exactitude moyenne de validation de chaque modèle sur les cinq dernières époques (`acc[-5:]`), à côté de l'exactitude sur le jeu d'entraînement de `MLPScratch` :

<!--en:60933eae-->
Remarquez deux phénomènes instructifs sur les courbes d'apprentissage :

<!--en:396b95c1-->
1. **Démarrage lent dû à `std=0.01` :** à l'époque 1, les deux MLP sont en réalité derrière la régression softmax. Comme $\mathbf{W}^{(1)}$ et $\mathbf{W}^{(2)}$ démarrent toutes deux avec des éléments de l'ordre de $0.01$, les activations cachées $\mathbf{H}$ ainsi que les gradients rétropropagés vers $\mathbf{W}^{(1)}$ sont atténués d'un facteur $0.01$ tant que $\mathbf{W}^{(2)}$ n'a pas grandi, un goulot d'étranglement que nous supprimerons grâce à l'initialisation de He à la :numref:`sec_numerical_stability`.

<!--en:7f86d6f6-->
2. **Élimination d'un cinquième des erreurs de classification :** aux époques 26–30, la régression softmax plafonne autour de $84\%$ d'exactitude de validation ($16\%$ de taux d'erreur), tandis que les deux MLP atteignent $\sim 87\%$ d'exactitude de validation ($\sim 13\%$ de taux d'erreur, et $87$–$90\%$ d'exactitude d'entraînement), éliminant environ $20\%$ des erreurs de la régression softmax.

<!--en:4ba51b55-->
Quelles erreurs subsistent ? Dans la :numref:`sec_fashion_mnist`, nous avons vu que les quatre vêtements du haut du corps (t-shirt, pull, manteau et chemise) se ressemblent fortement ; ce sont donc les suspects tout désignés. Pour chacun des deux modèles que nous venons d'entraîner, comptons les erreurs de validation et la part d'entre elles qui confondent deux vêtements du haut :

<!--en:0be159e8-->
Pour les deux modèles, plus de la moitié de l'ensemble des erreurs confondent deux hauts. Le MLP commet moins d'erreurs de ce type que la régression softmax, mais les vêtements du haut demeurent la partie difficile de Fashion-MNIST.

<!--en:3b95e448-->
### Les caractéristiques apprises

<!--en:a55c1deb-->
Dans la :numref:`sec_softmax_scratch`, les 10 colonnes de la matrice de poids $\mathbf{W}$ de la régression softmax devaient jouer le rôle de gabarits de vêtements entiers. Pour examiner ce qu'ont appris à la place les 256 unités cachées de notre MLP, extrayons ses matrices de poids entraînées $\mathbf{W}^{(1)}$ et $\mathbf{W}^{(2)}$ sous forme de tableaux NumPy :

<!--en:8c834513-->
Affichons sous forme d'images $28 \times 28$ les 10 unités cachées dont les vecteurs de poids ont les plus grandes normes euclidiennes, en étiquetant chaque unité par la classe vestimentaire à laquelle elle attribue son plus grand poids sortant positif :

<!--en:d5a5f120-->
Ces images ne ressemblent pas à des gabarits de vêtements entiers. Chaque unité cachée de grande norme pondère positivement certaines régions de l'image (en rouge) et négativement des régions voisines (en bleu), de sorte qu'elle répond à un **contraste** : des pixels clairs dans une zone associés à des pixels sombres juste à côté, par exemple le long des épaules ou sur les flancs du buste. La plupart de ces motifs couvrent encore une large part du vêtement ; il ne faut donc pas les interpréter comme de petits détecteurs de contours locaux. La couche de sortie forme ses dix scores en combinant $256$ contrastes de ce type.

<!--en:e9f803dc-->
### Paramètres, calcul et temps d'exécution

<!--en:a6e3d9a8-->
| Modèle | Paramètres | Multiplications-additions par image | Exactitude de validation (époques 26–30) |

<!--en:389a140e-->
| Régression softmax | $7{,}850$ | $7{,}840$ | $\sim 84\%$ |

<!--en:299ffad7-->
| MLP ($h = 256$ unités ReLU) | $203{,}530$ | $203{,}264$ | $\sim 87\%$ |

<!--en:8ce67db2-->
Bien que notre MLP effectue 26 fois plus de multiplications-additions par image que la régression softmax, comparons leurs temps réels d'exécution par époque :

<!--en:143eead1-->
Sur du matériel moderne (en particulier sur GPU), les deux modèles prennent presque exactement le même temps réel par époque. À la largeur $h = 256$, le chargement des données ainsi que le surcoût de Python ou du lancement des noyaux GPU dominent le temps d'exécution, de sorte que multiplier par 26 l'arithmétique matricielle dense n'ajoute quasiment aucun temps réel (l'exercice :exref:`ex_mlp-implementation-width` explore la largeur à partir de laquelle l'arithmétique matricielle finit par dépasser le surcoût de chargement des données).

<!--en:30ac03ff-->
## Résumé

<!--en:29b0ad35-->
Avant de lancer l'entraînement, une unique passe avant sur un petit lot permet de vérifier les dimensions des tenseurs intermédiaires et de sortie, de confirmer que la perte d'entropie croisée initiale se situe près de $\log q \approx 2.30$ et de s'assurer qu'environ la moitié des unités cachées ReLU s'activent. Sur Fashion-MNIST, l'insertion d'une couche cachée ReLU de 256 unités fait passer l'exactitude de validation de $\sim 84\%$ à $\sim 87\%$, réduisant le taux d'erreur de près d'un cinquième pour un temps réel GPU par époque quasi identique. Plutôt que de former des gabarits flous de vêtements entiers, les unités cachées apprennent des motifs de contraste qui pondèrent des régions voisines avec des signes opposés et se combinent dans la couche de sortie.

<!--en:2294243a-->
## Exercices

<!--en:9fee2929-->
1. [code] **Une couche cachée sans fonction d'activation.** Remplacez `relu` par l'identité dans `MLPScratch` et entraînez le modèle obtenu comme dans cette section.
    1. Comparez son exactitude de validation après 30 époques à celles du MLP et de la régression softmax.
    1. Une fois l'entraînement terminé, calculez $\mathbf{W} = \mathbf{W}^{(1)}\mathbf{W}^{(2)}$ et $\mathbf{b} = \mathbf{W}^{(2)\top}\mathbf{b}^{(1)} + \mathbf{b}^{(2)}$, puis vérifiez sur un mini-lot que $\mathbf{X}\mathbf{W} + \mathbf{b}$ reproduit exactement les logits du modèle.
    1. L'exercice :exref:`ex_mlp-linear-networks` a montré qu'un tel réseau calcule exactement les applications affines dont la matrice de poids est de rang au plus égal à la largeur cachée. Expliquez pourquoi cette restriction ne coûte rien ici, et précisez en dessous de quelle largeur cachée elle réduirait ce que le modèle peut représenter sur Fashion-MNIST.

<!--en:e720c305-->
1. [code] **Une unique unité cachée.** Fixez `num_hiddens=1` dans `MLPScratch`, de sorte que sa couche cachée ne comporte qu'une seule unité ReLU de poids $\mathbf{w}^{(1)} \in \mathbb{R}^{784 \times 1}$ et de biais $b^{(1)} \in \mathbb{R}$. Chaque entrée $\mathbf{x} \in \mathbb{R}^{1 \times 784}$ est alors réduite au scalaire $t = \operatorname{ReLU}(\mathbf{x}\mathbf{w}^{(1)} + b^{(1)}) \geq 0$, et les logits s'écrivent $\mathbf{o} = t\, \mathbf{w}^{(2)} + \mathbf{b}^{(2)}$ avec $\mathbf{w}^{(2)} \in \mathbb{R}^{1 \times 10}$ et $\mathbf{b}^{(2)} \in \mathbb{R}^{10}$.
    1. Montrez que chaque classe est prédite sur au plus un intervalle de $t$, et que l'ordre de ces intervalles le long de l'axe $t$ est fixé par les éléments de $\mathbf{w}^{(2)}$. Décrivez les régions de l'espace d'entrée que le modèle affecte aux différentes classes et indiquez ce qu'elles impliquent pour la séparation des dix classes de Fashion-MNIST.
    1. Supposez qu'après une mise à jour l'on ait $\mathbf{x}\mathbf{w}^{(1)} + b^{(1)} < 0$ pour tous les exemples d'entraînement. Quels paramètres reçoivent encore des gradients non nuls à partir de cet instant, et que prédit alors le réseau ? Pourquoi ce même phénomène est-il presque sans conséquence lorsqu'il touche l'une des 256 unités cachées de cette section ?
    1. Entraînez le modèle cinq fois et rapportez, pour chaque exécution, l'exactitude de validation ainsi que la fraction d'exemples de validation sur lesquels $t > 0$, fournie par `model.hidden`. Comparez toute exécution où cette fraction est nulle avec votre réponse à la question (b).

<!--en:1d66cb42-->
1. [code] **Largeur.** Entraînez `MLP` comme dans cette section, pendant 30 époques avec un taux d'apprentissage de 0,1 pour les largeurs cachées $h \in \{16, 64, 256, 1024, 4096\}$, et relevez l'exactitude finale de validation ainsi que le temps par époque.
    1. Tracez ces deux grandeurs en fonction de $h$ sur un axe logarithmique. Au-delà de quelle largeur l'exactitude cesse-t-elle de progresser davantage que sa fluctuation d'une époque à l'autre ?
    1. Le nombre de multiplications-additions croît proportionnellement à $h$. Chronométrez un passage sur les données d'entraînement qui se contente de lire les mini-lots sans aucun modèle, et servez-vous-en pour expliquer la partie de la courbe de temps qui ne croît pas avec $h$. À partir de quelle largeur l'arithmétique devient-elle prépondérante sur votre matériel ?
    1. Répétez l'entraînement aux largeurs 64 et 1024 avec les taux d'apprentissage $\{0.03, 0.1, 0.3\}$. Le meilleur taux d'apprentissage dépend-il de la largeur ?
   :exlabel:`ex_mlp-implementation-width`

<!--en:0df17ad9-->
[Discussions](https://d2l.discourse.group/t/92)

<!--en:3f951718-->
[Discussions](https://d2l.discourse.group/t/93)

<!--en:40276b30-->
[Discussions](https://d2l.discourse.group/t/227)

<!--en:54f2c178-->
[Discussions](https://d2l.discourse.group/t/17985)

<!--en:2f0e5344-->
Implémentation de perceptrons multicouches sur Fashion-MNIST<br>**enregistrement des paramètres · vérifications avant entraînement · conteneur Sequential · exactitude et caractéristiques apprises**

<!--en:7a7ea72c-->
::: {.slide title="Du XOR réglé à la main aux caractéristiques d'images apprises"}

<!--en:4c8c7a7a-->
[La question empirique]{.kicker}

<!--en:0304f462-->
- **La référence linéaire :** la régression softmax utilise $784 \times 10 + 10 = 7{,}850$ paramètres et plafonne vers $84\%$ d'exactitude de validation, confondant les hauts de silhouettes similaires.

<!--en:1bbec3be-->
- **Le MLP ReLU à 256 unités :** insérer une couche cachée de largeur $h = 256$ porte la capacité à $203{,}530$ paramètres ($26\times$ plus grand) et réduit les erreurs de classification de $\sim 20\%$ ($\sim 87\%$ d'exactitude).

<!--en:636ba8cb-->
- **Quatre objectifs d'ingénierie :** implémenter de zéro et via `Sequential`, vérifier les invariants avant entraînement, mesurer la vitesse sur GPU et visualiser les filtres appris dans $\mathbf{W}^{(1)}$.

<!--en:f012420d-->
::: {.slide title="Architecture et budget de paramètres du MLP"}

<!--en:6ff7077b-->
[Architecture]{.kicker}

<!--en:9900729a-->
En aplatissant chaque image $28 \times 28$ d'un mini-lot de taille $n$ en une ligne de $\mathbf{X} \in \mathbb{R}^{n \times 784}$, le MLP à deux couches alloue quatre tenseurs de paramètres :

<!--en:8dc905f6-->
- **Couche cachée ($d = 784 \to h = 256$) :** $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 256}$ ($200{,}704$ poids) et $\mathbf{b}^{(1)} \in \mathbb{R}^{256}$, concentrant $98.7\%$ de tous les paramètres.

<!--en:1f70d77a-->
- **Couche de sortie ($h = 256 \to q = 10$) :** $\mathbf{W}^{(2)} \in \mathbb{R}^{256 \times 10}$ ($2{,}560$ poids) et $\mathbf{b}^{(2)} \in \mathbb{R}^{10}$.

<!--en:853981db-->
- **Total :** $785 \times 256 + 257 \times 10 = 203{,}530$ flottants entraînables ($\approx 0.81\textrm{ MB}$ en `float32`).

<!--en:90b8de83-->
::: {.slide title="Pourquoi les poids doivent démarrer petits et aléatoires"}

<!--en:0d1326f7-->
[Invariants d'initialisation]{.kicker}

<!--en:f94f0700-->
- **Briser la symétrie exige de l'aléatoire :** si toutes les colonnes de $\mathbf{W}^{(1)}$ démarraient identiques, chaque unité cachée calculerait exactement la même activation et recevrait exactement le même gradient indéfiniment, réduisant $256$ unités à $1$ seule.

<!--en:7d7c4c4d-->
- **Petite échelle initiale ($\sigma = 0.01$) :** maintient les logits initiaux près de $0$ afin que le softmax démarre près de probabilités uniformes ($\hat{y}_j \approx 1/10$, perte $\approx \log 10 \approx 2.303$).

<!--en:48d04bd7-->
- **Tirages aléatoires distincts :** les poids de chaque couche doivent provenir de leur propre tirage afin de ne pas rejouer les mêmes valeurs aléatoires.

<!--en:c8136373-->
::: {.slide title="Allouer et enregistrer les paramètres à partir de zéro"}

<!--en:c8bf2621-->
[Implémentation de zéro]{.kicker}

<!--en:161ca92f-->
Encapsuler chaque tableau dans la classe de paramètres du framework l'enregistre pour que l'optimiseur SGD de `Trainer` découvre et mette automatiquement à jour les quatre tenseurs :

<!--en:7ac04429-->
::: {.slide title="ReLU élément par élément et passe avant en deux lignes"}

<!--en:beb6cc59-->
[Passe avant]{.kicker}

<!--en:7deedf5f-->
- On implémente `relu(X)` par masquage booléen `X * (X > 0)` et l'on renvoie les logits bruts des classes $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$.

<!--en:b8c439bb-->
::: {.slide title="Trois contrôles élémentaires avant entraînement sur huit images"}

<!--en:b4dc3bb5-->
[Vérification avant entraînement]{.kicker}

<!--en:d848e9ca-->
Avant de lancer un entraînement de plusieurs minutes, faire passer un extrait de $8$ images dans le réseau *non entraîné* vérifie trois invariants en quelques millisecondes :

<!--en:94f91575-->
1. **Forme des tenseurs :** `H` est de forme `(8, 256)` et `O` de forme `(8, 10)`, détectant aussitôt toute matrice de poids transposée ou tout appel `Flatten` manquant.

<!--en:5b7ca693-->
2. **Perte initiale proche de $\log 10 \approx 2.303$ :** confirme que les logits démarrent près de $0$ et que la perte d'entropie croisée reçoit des logits non normalisés plutôt que des probabilités.

<!--en:b680454d-->
3. **Fraction de ReLU actives proche de $0.50$ :** avec des biais nuls et des poids gaussiens symétriques, environ la moitié des pré-activations cachées $z_{ij}$ sont strictement positives au pas $0$.

<!--en:4112bdfc-->
::: {.slide title="Entraîner MLPScratch pendant 30 époques sur Fashion-MNIST"}

<!--en:15f39798-->
[Courbe d'entraînement]{.kicker}

<!--en:f7604670-->
On entraîne `MLPScratch` pendant $30$ époques avec une taille de mini-lot $n = 256$ et un taux d'apprentissage $\eta = 0.1$ :

<!--en:a081ee93-->
- **Convergence régulière :** la perte d'entraînement descend régulièrement de $2.30$ sous $0.35$, tandis que l'exactitude d'entraînement grimpe jusqu'à $87\text{--}90\%$.

<!--en:8509005b-->
- **Plateau de validation :** l'exactitude de validation atteint $\sim 87\%$ (contre $\sim 84\%$ pour la régression softmax), même si une époque isolée peut ponctuellement descendre de quelques points.

<!--en:dfe96a73-->
::: {.slide title="Implémentation concise avec les couches Sequential du framework"}

<!--en:05952cca-->
[API de haut niveau]{.kicker}

<!--en:a648cfa2-->
Le conteneur `Sequential` de chaque framework et ses couches linéaires et ReLU intégrées expriment exactement la même architecture en quelques lignes sans tableaux de paramètres manuels :

<!--en:e880be00-->
::: {.slide title="Remplacer l'initialisation par défaut des poids"}

<!--en:bab693bc-->
[Valeurs par défaut face à l'initialisation explicite]{.kicker}

<!--en:e393d77f-->
- **Valeurs par défaut intégrées :** la couche dense du framework tire par défaut des poids uniformes ou normaux mis à l'échelle selon le nombre d'entrées, soit $\sigma \approx 0.02$–$0.04$ ici.

<!--en:753ad2cb-->
- **Comparaison contrôlée :** imposer explicitement $\mathcal{N}(0, 0.01^2)$ et des biais nuls garantit que `MLP` reproduit trajectoire pour trajectoire `MLPScratch`.

<!--en:f23912b5-->
- **Aperçu de la stabilité numérique :** pour les empilements ReLU profonds, on remplacera $\sigma = 0.01$ par l'initialisation de He préservant la variance ($\sigma = \sqrt{2/n_{\textrm{in}}}$).

<!--en:a446d072-->
::: {.slide title="Exactitude comparée : MLP face à la régression softmax"}

<!--en:343fa0a9-->
[Comparaison empirique]{.kicker}

<!--en:d4082825-->
Entraînement des deux MLP et de la régression softmax pendant $30$ époques avec des réglages identiques :

<!--en:1bd743af-->
- **Retard à l'époque 1 dû à $\sigma = 0.01$ :** à l'époque 1, les deux MLP sont en retrait par rapport à la régression softmax (perte d'entraînement $\sim 1.04$ contre $\sim 0.79$) parce que les gradients rétropropagés vers $\mathbf{W}^{(1)}$ sont multipliés par $\mathbf{W}^{(2)} \sim 0.01$ tant que $\mathbf{W}^{(2)}$ n'a pas grandi.

<!--en:5898dc8a-->
- **Réduction de $20\%$ des erreurs à l'époque 30 :** les deux MLP convergent vers $\sim 87\%$ d'exactitude de validation contre $\sim 84\%$ pour la régression softmax, éliminant près d'un cinquième des erreurs de classification.

<!--en:755fdb8f-->
::: {.slide title="Exactitude moyenne de validation sur les cinq dernières époques"}

<!--en:f2cb0bac-->
[Bilan quantitatif]{.kicker}

<!--en:8609efb3-->
Moyenner l'exactitude de validation sur les époques 26–30 lisse les fluctuations d'une époque isolée de SGD et confirme la concordance entre les implémentations de zéro et concise :

<!--en:d58a836d-->
Avec $87\text{--}90\%$ d'exactitude d'entraînement et $\sim 87\%$ d'exactitude de validation sur $60{,}000$ images, le MLP à $203{,}530$ paramètres ne présente qu'un modeste écart de généralisation de quelques points au bout de $30$ époques.

<!--en:ee96356b-->
::: {.slide title="26× plus de FLOP pour un surcoût de temps GPU quasi nul"}

<!--en:4a0103de-->
[Performances système]{.kicker}

<!--en:d2f9f247-->
La comparaison du nombre de paramètres, des multiplications-additions par image et du temps réel mesuré par époque met en lumière une leçon matérielle essentielle :

<!--en:243d187d-->
| Modèle | Paramètres | Multiplications-additions / image | Exactitude de val. (époques 26–30) |

<!--en:681f2ffb-->
| Régression softmax ($784 \to 10$) | $7{,}850$ | $7{,}840$ | $\sim 84\%$ |

<!--en:eabb8e0e-->
| MLP ($784 \to 256 \to 10$) | $203{,}530$ | $203{,}264$ | $\sim 87\%$ |

<!--en:9487d631-->
Pourquoi $26\times$ plus d'arithmétique matricielle ne coûte-t-il presque aucun temps réel supplémentaire sur un GPU ? À la largeur $h = 256$, le chargement des mini-lots, la boucle Python et la latence de lancement des noyaux CUDA dominent l'exécution : les cœurs tensoriels du GPU achèvent le produit matriciel $(256 \times 784) \times (784 \times 256)$ en quelques microsecondes.

<!--en:34a3772b-->
::: {.slide title="Caractéristiques apprises : des motifs de contraste"}

<!--en:58de2e79-->
[Visualiser les poids de la première couche]{.kicker}

<!--en:3c680729-->
En régression softmax, les $10$ colonnes de poids devaient servir de gabarits flous de vêtements entiers. Redimensionner en images $28 \times 28$ les $10$ colonnes de plus grande norme de $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 256}$ révèle comment collaborent les unités cachées :

<!--en:a12268b7-->
- **Motifs de contraste :** des régions adjacentes rouges (positives/excitatrices) et bleues (négatives/inhibitrices) font réagir une unité à la clarté en un endroit associée à l'obscurité juste à côté, p. ex. le long des épaules ou des flancs du buste.

<!--en:4e16e066-->
- **Combinaison dans la couche de sortie :** de nombreuses unités cachées de grande norme alimentent les quatre hauts d'apparence proche (chemise, t-shirt, pull, manteau) ; la couche de sortie combine $256$ contrastes de ce type pour former ses dix scores.

<!--en:6ffe8aba-->
::: {.slide title="Vérification des acquis : diagnostics avant entraînement et passage à l'échelle"}

<!--en:ffcb46a8-->
[Vérification]{.kicker}

<!--en:d13d104a-->
Vérifier la maîtrise de l'implémentation et des diagnostics d'un MLP :

<!--en:51a93b64-->
1. **Diagnostic d'initialisation défectueuse :** le contrôle avant entraînement sur $8$ images affiche une perte d'entropie croisée initiale de $14.8$ au lieu de $2.30$, avec une fraction de ReLU actives de $0.50$. Quel bogue suspecter en premier ?

<!--en:e2b4ac5e-->
2. **Diagnostic de couche morte :** que conclure si la perte initiale vaut bien $2.30$, mais que la fraction de ReLU actives tombe à $0.00$ sur l'ensemble du lot ?

<!--en:551ab74c-->
3. **Passage à la largeur $h = 1{,}024$ :** si l'on élargit la couche cachée de $256$ à $1{,}024$ unités sur Fashion-MNIST, combien de paramètres et de multiplications-additions par image le MLP compte-t-il ?

<!--en:557b98b6-->
**Réponses :**

<!--en:289757b2-->
1. **Échelle initiale des poids $\sigma$ trop grande** (ou pixels `uint8` non normalisés dans $[0, 255]$ fournis à la place de flottants dans $[0, 1]$), produisant d'énormes logits initiaux qui attribuent une probabilité quasi nulle à la vraie classe.

<!--en:643e8e0f-->
2. **Biais initiaux négatifs** (p. ex. $\mathbf{b}^{(1)}$ initialisé à $-5$ au lieu de $0$), repoussant chaque pré-activation vers $z_{ij} < 0$ si bien que toutes les unités ReLU sont mortes dès le pas $0$.

<!--en:db4085ec-->
3. **Facteur d'échelle 4× :** $785 \times 1024 + 1025 \times 10 = 814{,}090$ paramètres et $784 \times 1024 + 1024 \times 10 = 813{,}056$ multiplications-additions ($4\times$ le MLP à 256 unités, $\sim 104\times$ la régression softmax).

<!--en:ab75e325-->
::: {.slide title="Résumé : implémentation de perceptrons multicouches"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:e69a50c4-->
- **De zéro et via l'API concise :** enregistrer $\mathbf{W}^{(k)} \sim \mathcal{N}(0, 0.01^2)$ et $\mathbf{b}^{(k)} = \mathbf{0}$ brise la symétrie des unités cachées et reproduit exactement `Sequential(Flatten, Linear(256), ReLU, Linear(10))`.

<!--en:dbf6d464-->
- **Vérification avant entraînement :** contrôler les formes `(8, 256)` et `(8, 10)`, $\text{loss} \approx \log 10 \approx 2.303$ et $50\%$ de ReLU actives sur $8$ images détecte les bogues en $<1\textrm{ ms}$.

<!--en:3d3977d0-->
- **Performances et caractéristiques :** $26\times$ plus de FLOP coûtent $\sim 1\times$ le temps GPU par époque tandis que les motifs de contraste appris dans $\mathbf{W}^{(1)}$ portent l'exactitude de $84\%$ à $87\%$.
