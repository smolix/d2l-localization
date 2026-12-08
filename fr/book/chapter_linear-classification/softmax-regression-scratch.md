<!--en:38c9d41c-->
# Implémentation de la régression softmax

<!--en:263d3f8d-->
Tout comme nous avons implémenté la régression linéaire à la fois à partir de zéro et de manière concise au :numref:`chap_regression`, nous construisons à présent la régression softmax sur Fashion-MNIST selon ces deux approches. Nous partons de tenseurs bruts – en implémentant le softmax ligne par ligne, la perte d'entropie croisée vectorisée et les paramètres de `SoftmaxRegressionScratch` ($\mathbf{W} \in \mathbb{R}^{784 \times 10}, \mathbf{b} \in \mathbb{R}^{10}$) aux côtés de la classe de base réutilisable `Classifier(d2l.Module)` –, nous entraînons le modèle jusqu'à environ $83\%$ d'exactitude de validation, puis nous examinons ce que le modèle linéaire a appris à travers sa matrice de confusion $10 \times 10$ et ses *gabarits* (templates) de poids $28 \times 28$. À la :numref:`sec_softmax_concise`, nous remplacerons ensuite les tenseurs manuels et le seuillage des probabilités par une couche linéaire intégrée et une perte d'entropie croisée *log-somme-exp* décalée calculée directement à partir des logits bruts, éliminant d'un seul coup le dépassement de capacité (overflow) et le soupassement (underflow) en virgule flottante.

<!--en:bbc94b68-->
## La fonction softmax

<!--en:a55f96a7-->
### Normalisation de chaque ligne

<!--en:22fbe1e5-->
Pour un mini-lot de $n$ exemples, les logits forment une matrice de taille $n \times q$, $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ (:numref:`subsec_softmax_vectorization`). La fonction softmax normalise chaque ligne indépendamment :

<!--en:02183d31-->
Dans le code, nous prenons l'exponentielle de `O`, sommons sur les colonnes (`axis=1`) avec `keepdims=True` afin que les sommes par ligne conservent la forme `(n, 1)`, puis divisons par diffusion (broadcasting) :

<!--en:5578b840-->
Vérifions le bon comportement de `softmax` sur deux lignes : les logits chat/poulet/chien $(1.0, 2.2, 0.3)$ de la :numref:`sec_softmax` et une ligne composée de trois zéros identiques.

<!--en:2156f2af-->
### Dépassement de capacité

<!--en:eefbb4e0-->
Pourquoi ne devez-vous jamais déployer en production cette formule de `softmax` en trois lignes ? Parce qu'en virgule flottante sur 32 bits (`float32`), les nombres plafonnent près de $3.4 \times 10^{38}$, de sorte que $\exp(o)$ subit un dépassement de capacité vers `inf` dès que $o > 88.7$. Fournissez à `softmax` les logits $(1000, 0, 0)$ et $\infty / \infty$ s'évalue à `NaN`, alors même que la véritable distribution de probabilité vaut $(1, 0, 0)$ à la précision machine près.

<!--en:ce8434c9-->
Comme nous l'avons démontré à la :numref:`sec_softmax`, la fonction softmax est invariante par translation de tous les logits d'une même ligne par une même constante. Soustraire le maximum de la ligne $o_{\max} = \max_k o_k$ avant de passer à l'exponentielle garantit que chaque exposant $o_j - o_{\max}$ est $\leq 0$ (et que le plus grand vaut $0$), rendant tout dépassement de capacité impossible. La fonction softmax intégrée de chaque framework applique ce décalage en interne :

<!--en:6114b4ad-->
Dans notre exécution à partir de zéro sur Fashion-MNIST ci-dessous, les valeurs des pixels appartiennent à $[0, 1]$ et les poids restent petits, si bien que `softmax` ne dépasse pas la capacité pendant l'entraînement ; toutefois, le décalage seul laisse encore les logits très négatifs exposés au *soupassement* ($\exp(-200) = 0.0$ en float32, ce qui transforme $\log 0$ en $-\infty$). À la :numref:`sec_softmax_concise` ci-dessous, nous éliminerons définitivement ces deux risques en fusionnant le softmax et le logarithme dans l'espace logarithmique.

<!--en:0860e30f-->
## Perte et exactitude

<!--en:1fa8011d-->
### Deux usages des logits

<!--en:72aa17fc-->
Tandis que la descente de gradient optimise la perte d'entropie croisée lisse, un observateur humain évalue un classifieur par son *exactitude* : la fraction des exemples pour lesquels la classe obtenant le score maximal coïncide avec la vraie étiquette $y^{(i)}$ :

<!--en:c09debcf-->
Ces deux métriques découlent exactement du même vecteur de logits (:numref:`fig_mdl-clf-loss-accuracy`), et il est indispensable de suivre les deux lors de la validation : si un modèle devient excessivement confiant sur quelques erreurs, sa perte d'entropie croisée de validation peut augmenter alors même que son exactitude de validation continue de progresser.

<!--en:0a1e3bf9-->
![L'entraînement (en haut) fait passer les logits par la fonction softmax vers la perte d'entropie croisée lisse ; l'évaluation (en bas) compare $\operatorname{argmax}_j o_j$ à l'étiquette $y$ pour calculer l'exactitude discrète.](../img/mdl-clf-loss-accuracy.svg)

<!--en:396262d2-->
### La classe `Classifier`

<!--en:be52e686-->
Nous regroupons ce comportement de validation à double métrique dans `Classifier(d2l.Module)`, la classe de base de tous les modèles de classification de l'ouvrage, en commençant par `validation_step` qui renvoie à la fois `'loss'` et `'acc'` sur chaque mini-lot de validation :

<!--en:43e91e35-->
Ensuite, nous attachons `accuracy(self, Y_hat, Y, averaged=True)` à `Classifier` : elle aplatit `Y_hat` pour obtenir une ligne de scores de classes par exemple, détermine l'indice de classe prédit via `argmax` le long de `axis=1`, le convertit vers `Y.dtype` et renvoie soit la moyenne, soit le masque d'égalité float32 par exemple `preds == Y` :

<!--en:a6334316-->
Enfin, nous installons la descente de gradient stochastique (SGD) standard par mini-lots au taux d'apprentissage `self.lr` comme méthode `configure_optimizers` par défaut sur `d2l.Module`, afin que chaque classifieur hérite d'emblée d'un optimiseur fonctionnel :

<!--en:12b218dc-->
## Le modèle et la perte

<!--en:c720f4d1-->
### Les paramètres et la passe avant

<!--en:d97dc202-->
Aplatir chaque image Fashion-MNIST de taille $28 \times 28$ produit $d = 784$ caractéristiques d'entrée pour $q = 10$ classes ; `SoftmaxRegressionScratch` alloue donc $\mathbf{W} \in \mathbb{R}^{784 \times 10}$ (initialisé selon $\mathcal{N}(0, 0.01^2)$) et $\mathbf{b} \in \mathbb{R}^{10}$ (initialisé à $0$), soit un total de $7{,}850$ paramètres. Remarquons une vérification élémentaire : des poids initiaux proches de zéro produisent des logits proches de zéro, de sorte que le modèle non entraîné démarre près d'une prédiction uniforme ($\hat{y}_j \approx 0.1$) avec une perte d'entropie croisée initiale voisine de $-\log(0.1) = \log 10 \approx 2.30$ :

<!--en:b15da458-->
Dans `forward(self, X)`, nous aplatissons chaque image du mini-lot en un vecteur ligne de longueur `self.num_inputs` ($784$) via `d2l.reshape(X, (-1, self.num_inputs))`, puis faisons passer les logits affines $\mathbf{X}\mathbf{W} + \mathbf{b}$ dans `softmax` :

<!--en:1b7fdcec-->
### La perte d'entropie croisée

<!--en:85097c8c-->
Rappelons de la :numref:`subsec_softmax-regression-loss-func` que $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y$. Au lieu de matérialiser des matrices one-hot et de calculer des produits scalaires, nous extrayons directement la probabilité attribuée à la vraie classe $\hat{y}^{(i)}_{y^{(i)}}$ pour chaque ligne $i$ en une seule opération d'indexation vectorisée :

<!--en:a7aa456e-->
TensorFlow les extrait au moyen de `tf.gather(y_hat, y, batch_dims=1)`.

<!--en:04c0a6ba-->
Cela extrait 0,1 pour le premier exemple et 0,5 pour le second. En encapsulant cette opération dans `cross_entropy`, nous moyennons les logarithmes négatifs sur le mini-lot. Notez le seuillage défensif à $10^{-12}$ avant le passage au logarithme : il empêche une probabilité annulée par soupassement de se transformer en $-\infty$, plafonnant la perte par exemple à $27.6$, même si ce seuillage annule également le gradient chaque fois qu'il s'active. Plus loin dans cette section (:numref:`sec_softmax_concise`), nous remplacerons ce palliatif par une perte fusionnée calculée directement à partir des logits.

<!--en:7f00ae20-->
On obtient ainsi la moyenne de $-\log 0.1 \approx 2.30$ et de $-\log 0.5 \approx 0.69$, soit environ 1,50. Attachons cette fonction comme méthode `loss` du modèle :

<!--en:e1f67b84-->
## Entraînement et évaluation

<!--en:cd477beb-->
### L'exécution de l'entraînement

<!--en:d339a89c-->
Entraînons `SoftmaxRegressionScratch` sur Fashion-MNIST pendant $10$ époques avec une taille de mini-lot de $256$ et un taux d'apprentissage $\eta = 0.1$ :

<!--en:a99437e8-->
Pour évaluer un modèle entraîné sur un sous-ensemble complet du jeu de données à tout moment, nous attachons une méthode auxiliaire `evaluate(self, model, data, train=False)` à `d2l.Trainer` qui associe `self.val_dataloader` au chargeur de validation ou d'entraînement puis exécute `self.validate()` :

<!--en:aa8e4c77-->
Moyennées sur l'ensemble des 10 000 images de validation, ces métriques coïncident avec les derniers points enregistrés dans `trainer.history['val_loss'][-1]` et `trainer.history['val_acc'][-1]`.

<!--en:8220a90c-->
Notre classifieur classe correctement environ $83\%$ des images de validation ; passer `train=True` évalue exactement les mêmes poids sur les $60{,}000$ images d'entraînement :

<!--en:4e93e02e-->
Après 10 époques, l'exactitude de validation se stabilise autour de $83\%$ (à $\pm 1\%$ près selon la graine aléatoire) et l'exactitude d'entraînement avoisine $84\%$. Ce très faible écart de généralisation de $1\%$ reflète la capacité restreinte d'un classifieur linéaire : $7{,}850$ paramètres ne peuvent pas mémoriser $60{,}000$ images (:numref:`chap_classification_generalization`).

<!--en:0aa5c03e-->
### Images mal classées

<!--en:214bf662-->
Pour observer *comment* le modèle se trompe, récupérons le premier mini-lot de validation de $256$ images et comptons les erreurs :

<!--en:9a1203fc-->
Affichons les huit premières images mal classées, en indiquant la vraie étiquette au-dessus de la prédiction du modèle (`true → pred`) :

<!--en:5d960914-->
### La matrice de confusion

<!--en:1db75c21-->
Pour résumer la structure des erreurs sur l'ensemble des $10{,}000$ images de validation, nous dressons la *matrice de confusion* $10 \times 10$ notée $\mathbf{N} \in \mathbb{R}^{q \times q}$, dont les lignes indexent la classe prédite $\hat{c}^{(m)} = \operatorname{argmax}_j o^{(m)}_j$ et les colonnes indexent la vraie classe $y^{(m)}$ :

<!--en:509f2b17-->
(Placer les vraies classes en colonnes et les classes prédites en lignes permet aux probabilités conditionnelles normalisées par colonne de se multiplier simplement sous la forme $\boldsymbol{\mu} = \mathbf{C}\mathbf{p}$ lorsque nous étudierons le décalage des étiquettes à la :numref:`sec_environment-and-distribution-shift`.) En utilisant des matrices one-hot $\mathbf{P}, \mathbf{Y} \in \{0, 1\}^{n \times q}$ pour les classes prédites et réelles d'un mini-lot, le produit $\mathbf{P}^\top\mathbf{Y}$ accumule les $100$ effectifs en une seule multiplication matricielle par mini-lot :

<!--en:5771443b-->
Les 10 000 images de validation sont bien toutes comptabilisées. Comme les effectifs bruts dépendent de la fréquence des classes, nous normalisons chaque colonne de $\mathbf{N}$ par sa somme afin d'obtenir $C_{ij} = N_{ij} / \sum_{i'} N_{i'j}$, une estimation empirique de la probabilité conditionnelle $P(\hat{c} = i \mid y = j)$. Chaque colonne montre où atterrissent les exemples appartenant réellement à la classe $j$, tandis que la diagonale indique les taux de reconnaissance par classe. Représentons $\mathbf{C}$ sous forme de carte thermique à l'aide de `d2l.show_heatmaps`.

<!--en:21aabb93-->
Affichons également les cinq plus grands coefficients hors diagonale afin de mettre en évidence les confusions les plus fréquentes :

<!--en:c5b79671-->
La matrice de confusion confirme ce que notre inspection visuelle à la :numref:`sec_fashion_mnist` laissait prévoir : les pantalons, les sacs et les chaussures sont reconnus dans $\sim 90\%$ des cas ou davantage, alors que les cinq principales confusions hors diagonale surviennent toutes parmi les quatre vêtements similaires du haut du corps (t-shirt, pull, manteau et chemise), les chemises n'étant reconnues qu'environ une fois sur deux ou moins parce que leur silhouette se situe exactement à mi-chemin des trois autres.

<!--en:69a4e73d-->
### Les gabarits appris

<!--en:8aad19ed-->
Comme chaque logit $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ est un produit scalaire entre l'image aplatie $\mathbf{x}$ et la colonne $j$ de $\mathbf{W}$, redimensionner chaque colonne $\mathbf{w}_j$ à 784 éléments en une image $28 \times 28$ nous permet de visualiser le classifieur tout entier sous la forme de dix *gabarits* visuels (rouge = poids positifs, bleu = poids négatifs) :

<!--en:dc7bfec3-->
Chaque gabarit dessine une silhouette fantomatique reconnaissable de son vêtement : remarquez le sillon bleu négatif entre les jambes du pantalon qui pénalise les robes, ainsi que les formes de buste similaires des quatre hauts qui ne diffèrent principalement qu'autour du col et des manches. Comme une couche linéaire ne peut calculer qu'un unique produit scalaire global fixe par classe, de subtils détails locaux tels que les cols ou les boutons ne suffisent pas à surmonter le recouvrement global des silhouettes ; franchir le cap de $\sim 83\%$ exige des couches cachées non linéaires (:numref:`chap_perceptrons`) et des convolutions spatiales (:numref:`chap_cnn`).

<!--en:d52bb9d8-->
## Implémentation concise

<!--en:7116af25-->
Voyons à présent comment les frameworks d'apprentissage profond simplifient la régression softmax tout en éliminant définitivement les risques de dépassement de capacité et de soupassement inhérents à notre `softmax` naïf et à notre `cross_entropy` seuillée.

<!--en:bd68577a-->
### Définition du modèle

<!--en:4f999f64-->
Dans `SoftmaxRegression(d2l.Classifier)`, une étape d'aplatissement suivie d'une unique couche entièrement connectée intégrée à $10$ sorties calcule les logits $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ (initialisés avec des poids tirés de $\mathcal{N}(0, 0.01^2)$ et des biais nuls afin de correspondre à notre modèle de référence à partir de zéro). Point essentiel, **`forward` renvoie directement les logits bruts $\mathbf{O}$, sans appliquer le softmax** :

<!--en:6e3ed5e8-->
### Une perte d'entropie croisée stable

<!--en:cf70f535-->
Pourquoi `SoftmaxRegression.forward` s'arrête-t-elle aux logits au lieu de renvoyer des probabilités ? Rappelons les deux écueils numériques en virgule flottante `float32` lorsqu'on calcule d'abord $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o})$ puis $-\log \hat{y}_y$ :

<!--en:3063a6b6-->
1. **Dépassement de capacité :** $\exp(o)$ dépasse la capacité vers `inf` dès que $o > 88.7$. Soustraire $o_{\max} = \max_k o_k$ de chaque logit élimine ce dépassement parce que chaque exposant décalé $o_k - o_{\max}$ est $\leq 0$.

<!--en:313d4476-->
2. **Soupassement :** même après translation par $o_{\max}$, toute classe dont le logit se situe plus de $104$ unités sous $o_{\max}$ (telle que la deuxième classe, d'étiquette 1 dans le code, pour $\mathbf{o} = (0, -200, 0)$) voit $\exp(o_y - o_{\max})$ subir un soupassement vers exactement `0.0` en float32. Prendre $\log(0.0)$ produit alors `-inf` (ou, avec notre seuillage à `1e-12` dans la version à partir de zéro, plafonne la perte à $27.6$ et **annule le gradient**, rendant le modèle incapable d'apprendre d'une erreur commise avec forte confiance).

<!--en:1dbe5d34-->
Nous évitons à la fois le dépassement de capacité et le soupassement en *ne matérialisant jamais les probabilités intermédiaires*. En combinant algébriquement le logarithme et le softmax décalé grâce à l'*astuce LogSumExp*, la division se transforme en soustraction :

<!--en:01c1bb48-->
Comme chaque exposant décalé $o_k - o_{\max}$ est $\leq 0$ et qu'au moins l'un d'eux vaut $0$, la somme à l'intérieur du logarithme appartient à $[1, q]$, et son logarithme à $[0, \log q]$. Ni dépassement de capacité ni $\log 0$ ne peuvent survenir, et la différenciation automatique fournit le gradient fini $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$.

<!--en:30b339cb-->
Chaque framework fournit cette perte d'entropie croisée log-somme-exp fusionnée. Nous l'installons une fois pour toutes sur `d2l.Classifier.loss` afin que tous les classifieurs du reste de l'ouvrage en héritent :

<!--en:bb9ae1d6-->
Tester `SoftmaxRegression.loss` sur les logits extrêmes `O = [[1000.0, 0.0, 0.0], [1000.0, 0.0, 0.0]]` avec les vraies étiquettes `y = [0, 1]` confirme que l'implémentation LogSumExp fusionnée renvoie exactement les pertes par exemple `[0., 1000.]` sans dépassement de capacité ni soupassement :

<!--en:10ed2efe-->
(Prenez garde à un piège classique : comme `Classifier.loss` attend des logits bruts et applique un log-softmax en interne, placer par inadvertance un softmax à la fin de `forward` applique le softmax *deux fois*, ce qui bloque la perte d'entraînement au-dessus d'un plancher strictement positif ; voir l'exercice :exref:`ex_softmax-double-softmax` ci-dessous.)

<!--en:70d292d9-->
### Entraînement

<!--en:bb20c1d8-->
Entraîner `SoftmaxRegression` avec `d2l.Trainer` tient en quatre lignes et reproduit notre exactitude de validation de $\sim 83\%$ avec une stabilité numérique irréprochable :

<!--en:30ac03ff-->
## Résumé

<!--en:76b3a150-->
L'implémentation de la régression softmax à partir de zéro introduit la classe de base réutilisable `Classifier`, qui associe l'optimisation de l'entropie croisée lisse pendant l'entraînement à l'exactitude discrète $\operatorname{argmax}$ lors de la validation, atteignant environ $83\%$ d'exactitude de validation sur Fashion-MNIST en dix époques. L'accumulation des produits one-hot $\mathbf{P}^\top\mathbf{Y}$ construit la matrice de confusion $10 \times 10$ et révèle que les erreurs linéaires se concentrent parmi les quatre vêtements du haut du corps dont les gabarits de poids appris de taille $28 \times 28$ se recouvrent fortement. Comme évaluer séparément `softmax` et `log` provoque un dépassement de capacité pour les grands logits positifs et un soupassement vers $\log 0$ pour les grands logits négatifs, notre implémentation concise renvoie les logits bruts depuis `forward` et évalue l'entropie croisée log-somme-exp décalée $o_{\max} + \log\sum_k \exp(o_k - o_{\max}) - o_y$, garantissant des valeurs finies et des gradients intacts quelle que soit l'amplitude des logits.

<!--en:2294243a-->
## Exercices

<!--en:324d790f-->
1. [code] **Entropie croisée à partir d'étiquettes one-hot.** La fonction `cross_entropy` de cette section sélectionne par indexation la probabilité de la classe correcte. Implémentez une variante qui suit littéralement la définition $-\sum_j y_j \log \hat{y}_j$, en convertissant `y` en une matrice one-hot et en calculant des produits scalaires ligne par ligne.
    1. Utilisez-la comme `loss` de `SoftmaxRegressionScratch` et vérifiez que l'entraînement demeure inchangé.
    1. Chronométrez les deux versions sur des matrices aléatoires de probabilités comportant $256$ lignes et $q \in \{10, 10^3, 10^5\}$ colonnes, puis indiquez comment la mémoire allouée par chaque version croît en fonction de $q$.
    1. Décrivez un cadre dans lequel la forme par produit scalaire s'applique alors que la forme par indexation ne le permet pas.

<!--en:ea83e057-->
1. **Grands vocabulaires.** Supposons que la régression softmax prédise le mot suivant à partir d'un vecteur de caractéristiques de dimension $d = 1024$. Le vocabulaire compte $V = 10^6$ mots et chaque mini-lot contient $n = 256$ exemples. Énumérez les opérations de `forward` et de `cross_entropy` dont le coût croît avec $V$. Calculez le nombre d'opérations multiplication-addition du produit matriciel, l'occupation mémoire en float32 de `W` ainsi que l'occupation mémoire en float32 de la matrice de probabilités de taille $n \times V$, puis comparez chacune de ces valeurs avec celles du modèle Fashion-MNIST de cette section.

<!--en:58054d8a-->
1. [code] **Gabarits et moyennes par classe.** Les gabarits reflètent ce que la descente de gradient stochastique par mini-lots a tiré des pixels observés.
    1. Réentraînez `SoftmaxRegressionScratch` avec `std=0`, de sorte que chaque poids commence à 0 et que chaque classe démarre avec le même logit. Expliquez pourquoi l'entraînement fonctionne malgré tout, et comparez l'exactitude ainsi que les gabarits obtenus avec ceux du texte.
    1. Montrez qu'après un pas de SGD en partant de poids nuls, la colonne $j$ de $\mathbf{W}$ est proportionnelle à $\sum_i \big(y^{(i)}_j - \tfrac{1}{10}\big)\, \mathbf{x}^{(i)}$ sur le premier mini-lot : la somme des images de la classe $j$ diminuée d'un dixième de la somme de toutes les images.
    1. Calculez l'image moyenne de chaque classe sur le jeu d'entraînement et comparez-la au gabarit entraîné de cette classe, visuellement puis par la corrélation de leurs pixels. Où concordent-ils, et où le gabarit s'écarte-t-il de la moyenne ? Expliquez pourquoi un gabarit qui se contenterait de recopier la moyenne de la classe confondrait encore davantage les vêtements du haut du corps.

<!--en:ab0c8640-->
1. [code] **Double softmax.** La fonction `loss` de cette section attend des logits. Supposons que la méthode `forward` d'un modèle se termine par erreur par un softmax. La perte reçoit alors un vecteur de probabilités $\mathbf{p}$ à la place des logits et évalue $-\log \mathrm{softmax}(\mathbf{p})_y$.
    1. Déterminez la plus petite valeur que cette perte puisse prendre sur l'ensemble des vecteurs de probabilités $\mathbf{p}$ et des étiquettes $y$, en fonction du nombre de classes $q$. Évaluez-la pour $q = 10$.
    1. Utilisez la fonction `softmax` à partir de zéro définie plus haut dans cette section, qui ne fait pas partie du paquet `d2l`. Créez une sous-classe de `SoftmaxRegression` telle que `forward` applique ce `softmax` aux logits. Entraînez-la avec `lr=0.1`, `d2l.FashionMNIST(batch_size=256)` et `d2l.Trainer(max_epochs=10)`. Comparez sa perte d'entraînement et son exactitude de validation à celles de `SoftmaxRegression`, et reliez la perte finale d'entraînement à la borne obtenue à l'étape précédente.
   :exlabel:`ex_softmax-double-softmax`

<!--en:13ec7d45-->
1. [code] **Fonction softplus stable.** Pour deux classes de logits $(x, 0)$, le premier terme de la perte vaut $\log(1 + e^x)$, la fonction *softplus* de $x$.
    1. Tracez $\log(1 + e^x)$ et $\max(x, 0)$ sur $[-5, 5]$. Montrez que la première dépasse la seconde d'au plus $\log 2$, valeur atteinte en $x = 0$, et expliquez en une phrase pourquoi la fonction log-somme-exp est appelée un maximum lisse.
    1. Montrez que $\log(1 + e^x) = \max(x, 0) + \log(1 + e^{-|x|})$.
    1. En simple précision, évaluez l'expression naïve `log(1 + exp(x))`, l'expression réécrite et l'expression réécrite utilisant `log1p` à la place de `log(1 + ...)`, pour $x \in \{-100, -20, -5, 0, 5, 20, 100\}$. Comparez chaque valeur à une référence en double précision, et indiquez où chaque version subit un dépassement de capacité et où elle perd toute exactitude relative.
    1. Calculez la dérivée de l'expression naïve en $x = -20$ par différenciation automatique. Expliquez pourquoi cette dérivée est exacte bien que la valeur de l'expression ne le soit pas, et précisez ce que cela implique pour l'entraînement et pour l'affichage de la perte d'exemples classés avec forte confiance.

<!--en:8da8096a-->
1. [code] **Survie du gradient.** Pour les logits $(0, -200, 0)$ avec la vraie étiquette 1, la probabilité softmax décalée de la classe 1 subit un soupassement vers $0$ en float32, de sorte que la perte seuillée à partir de zéro `cross_entropy(softmax(O - O_max), y)` touche son plancher `1e-12` et présente un gradient nul par rapport aux logits. Passez ces mêmes logits et cette même étiquette à la fonction `loss` fusionnée de `SoftmaxRegression` et calculez le gradient par rapport aux logits par différenciation automatique. Comparez-le avec $\hat{\mathbf{y}} - \mathbf{y}$ de la :numref:`sec_softmax`, et expliquez pourquoi la perte fusionnée déplace le logit de la classe 1 tandis que la perte seuillée à partir de zéro ne le fait pas.

<!--en:9877c042-->
1. **Formats numériques.** Les formats en demi-précision stockent un nombre sur 16 bits : FP16 comporte 5 bits d'exposant et 10 bits de mantisse, BFLOAT16 en compte 8 et 7, et FP32 en compte 8 et 23. Déterminez pour chaque format le plus grand logit $o$ pour lequel $\exp(o)$ ne dépasse pas la capacité. Expliquez ensuite pourquoi un réseau dont les logits atteignent 20 peut être entraîné en BFLOAT16 mais pas en FP16, à moins que son softmax ne soit calculé en FP32. Enfin, considérez la somme décalée de l':eqref:`eq_softmax-concise-lse-loss` pour $q = 10^5$ classes, dont chaque terme vaut au plus 1, accumulée en FP16 : que se passe-t-il dès que la somme cumulée dépasse 2048, et quel rôle joue ici la mantisse sur 10 bits ?

<!--en:ab8a3a37-->
[Discussions](https://d2l.discourse.group/t/52)

<!--en:f5f4e50e-->
[Discussions](https://d2l.discourse.group/t/53)

<!--en:98b2688b-->
[Discussions](https://d2l.discourse.group/t/260)

<!--en:c431dd80-->
[Discussions](https://d2l.discourse.group/t/17983)

<!--en:cc4cdb12-->
Implémentation de la régression softmax : de zéro à LogSumExp<br>**softmax par ligne · dépassement de capacité et soupassement en float32 · classe de base `Classifier` · matrice de confusion · gabarits · perte LogSumExp fusionnée**

<!--en:9dcd72b1-->
::: {.slide title="Pourquoi le softmax et l'entropie croisée naïfs échouent en float32"}

<!--en:b1a22a93-->
[Motivation numérique et système]{.kicker}

<!--en:39b1f531-->
Construire la régression softmax sur Fashion-MNIST ($d = 784$, $q = 10$, $7{,}850$ paramètres) impose de résoudre d'emblée deux problèmes :

<!--en:70c80e09-->
- **Dépassement de capacité et soupassement en float32 :** `float32` dépasse sa capacité vers `inf` au-delà de $\exp(88.7) \approx 3.4 \times 10^{38}$ ($\infty / \infty = \texttt{NaN}$) et subit un soupassement à $0.0$ sous $\exp(-104)$ ($-\log 0 = +\infty$).

<!--en:359bbba0-->
- **Abstraction de modèle à double métrique :** chaque classifieur optimise l'entropie croisée lisse lors de la rétropropagation tout en suivant l'exactitude discrète $\operatorname{argmax}$ sur des mini-lots de validation de taille variable.

<!--en:3233af30-->
::: {.slide title="Softmax par ligne via diffusion"}

<!--en:c4146cde-->
[Softmax à partir de zéro]{.kicker}

<!--en:482d3673-->
Étant donné un mini-lot de logits $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b} \in \mathbb{R}^{n \times q}$, le softmax normalise chaque ligne indépendamment :

<!--en:84cf35a8-->
- **Conservation de l'axe réduit (`keepdims=True`) :** préserve la forme `(n, 1)` afin que la division diffuse la somme de chaque ligne sur les $q$ colonnes.

<!--en:74590981-->
::: {.slide title="Vérifier le softmax par ligne sur des logits de test"}

<!--en:a7f9a231-->
[Vérification élémentaire]{.kicker}

<!--en:6b6684c4-->
Tester `softmax` sur les logits chat/poulet/chien $(1.0, 2.2, 0.3)$ de §{sec_softmax} accompagnés d'une ligne de trois zéros identiques confirme la normalisation par ligne :

<!--en:d5a1f466-->
- **Sorties attendues :** la première ligne reproduit $(0.21, 0.69, 0.10)$, la seconde renvoie la loi uniforme $(1/3, 1/3, 1/3)$ et chaque ligne a une somme égale à $1.0$.

<!--en:a3293581-->
::: {.slide title="Soustraire le maximum de la ligne évite le dépassement de capacité"}

<!--en:eda64bb1-->
[Protection contre le dépassement]{.kicker}

<!--en:7429e605-->
Soustraire le maximum de la ligne $o_{\max} = \max_k o_k$ garantit que chaque logit décalé vérifie $o_j - o_{\max} \le 0$ (et que le plus grand vaut $0$) :

<!--en:f013f89e-->
- **Pourquoi le décalage seul ne suffit pas pour la perte :** soustraire $o_{\max}$ élimine le dépassement de `exp`, mais si $o_y - o_{\max} < -104$, $\exp(o_y - o_{\max})$ subit encore un soupassement à $0.0$, entraînant $-\log \hat{y}_y = +\infty$.

<!--en:dbc6b1c7-->
::: {.slide title="Deux branches issues d'un même vecteur de logits : perte et exactitude"}

<!--en:23393bdc-->
[Métriques d'entraînement et d'évaluation]{.kicker}

<!--en:5e2cafd2-->
L'entraînement et l'évaluation exploitent exactement la même matrice de logits $\mathbf{O} \in \mathbb{R}^{n \times q}$, mais empruntent deux branches distinctes :

<!--en:5aec2d08-->
- **Branche d'entraînement (en haut) :** fait passer les logits par le softmax pour calculer la perte d'entropie croisée lisse et différentiable $l(\mathbf{y}, \hat{\mathbf{y}})$.

<!--en:28dc4eb9-->
- **Branche d'évaluation (en bas) :** prend directement $\operatorname{argmax}_j o_j$ pour calculer l'**exactitude** discrète :
  $$\mathrm{accuracy} = \frac{1}{n}\sum_{i=1}^n \mathbf{1}\!\Big(\operatorname*{argmax}_j o^{(i)}_j = y^{(i)}\Big)$$

<!--en:e04b0cb6-->
- **Pourquoi suivre les deux ?** Si un modèle devient trop confiant sur quelques exemples de validation difficiles, sa perte de validation peut augmenter alors même que son exactitude de validation progresse encore.

<!--en:7787bcde-->
::: {.slide title="La classe de base Classifier et l'exactitude vectorisée"}

<!--en:87f9e309-->
[Abstraction orientée objet réutilisable]{.kicker}

<!--en:90d6a99f-->
La validation à double métrique est regroupée dans `Classifier(d2l.Module)`, classe de base de tous les réseaux de classification de l'ouvrage :

<!--en:e291e856-->
- **Comparaison sûre quant aux types :** `accuracy` aplatit les axes de lot en `(-1, q)`, convertit `argmax(axis=1)` vers `Y.dtype` et moyenne le tenseur indicateur.

<!--en:04438baf-->
::: {.slide title="Optimiseur SGD par mini-lots par défaut sur Module"}

<!--en:455c6b5d-->
[Configuration de l'optimiseur]{.kicker}

<!--en:f0d3ca40-->
Comme presque tous les modèles de référence s'entraînent par descente de gradient stochastique par mini-lots au taux d'apprentissage `self.lr`, une méthode `configure_optimizers` par défaut est attachée directement à `d2l.Module` :

<!--en:ac38f672-->
- **Découverte automatique des paramètres :** l'optimiseur du framework collecte automatiquement tous les paramètres apprenables enregistrés par le modèle.

<!--en:45abb3b5-->
::: {.slide title="Enregistrer les paramètres à partir de zéro et la passe avant"}

<!--en:03e89cbc-->
[7 850 paramètres apprenables]{.kicker}

<!--en:a4372d3e-->
Aplatir une image Fashion-MNIST de taille $28 \times 28$ produit $d = 784$ caractéristiques pour $q = 10$ classes de vêtements ($\mathbf{W} \in \mathbb{R}^{784 \times 10}$ tiré de $\mathcal{N}(0, 0.01^2)$, $\mathbf{b} = \mathbf{0} \in \mathbb{R}^{10}$) :

<!--en:e7d3b354-->
::: {.slide title="Formes des paramètres et vérification de la perte initiale"}

<!--en:03e89cbc-2-->
[7 850 paramètres apprenables]{.kicker}

<!--en:a31b3273-->
- **Nombre de paramètres :** $784 \times 10$ poids plus $10$ biais donnent $7{,}850$ paramètres apprenables.

<!--en:e7d97693-->
- **Vérification de la perte initiale :** pour $\mathbf{W} \approx \mathbf{0}$, $\hat{y}_j \approx 0.1$ et l'entropie croisée initiale avoisine $-\log(0.1) = \log 10 \approx 2.30\text{ nats}$.

<!--en:76e49703-->
::: {.slide title="Entropie croisée vectorisée par indexation entière"}

<!--en:2d6dbcc5-->
[Indexation en O(n) contre produits one-hot en O(nq)]{.kicker}

<!--en:83076378-->
Au lieu d'une matrice one-hot de taille $n \times q$, une seule extraction par indexation entière en $O(n)$ sélectionne $\hat{Y}_{i, y_i}$ sur chaque ligne :

<!--en:e79e8936-->
::: {.slide title="Extraction directe contre one-hot, et angle mort du seuillage"}

<!--en:2d6dbcc5-2-->
[Indexation en O(n) contre produits one-hot en O(nq)]{.kicker}

<!--en:6b840ec3-->
- **Coût linéaire :** l'extraction ne lit que $n$ coefficients, tandis qu'un produit one-hot multiplie les $nq$ entrées, presque toutes nulles.

<!--en:bc400a05-->
- **Pourquoi le seuillage à `1e-12` n'est qu'un palliatif :** partout où $\max(\hat{y}_y, 10^{-12})$ s'active, la dérivée vaut **zéro**, ce qui annule le gradient sur les pires erreurs.

<!--en:9a1a67b2-->
::: {.slide title="Entraîner la régression softmax à partir de zéro"}

<!--en:f3f57318-->
[10 époques de SGD par mini-lots]{.kicker}

<!--en:6f53a8f1-->
Entraînement de `SoftmaxRegressionScratch` pendant $10$ époques sur Fashion-MNIST avec une taille de mini-lot $n = 256$ et un taux d'apprentissage $\eta = 0.1$ :

<!--en:c3d95f43-->
- **Convergence rapide :** l'exactitude de validation franchit $75\%$ dès la première époque et se stabilise près de $83\%$ à l'époque $10$, tandis que la perte d'entropie croisée de validation descend de $\approx 2.30$ à $\approx 0.50$ (et la perte d'entraînement à $\approx 0.46$).

<!--en:199f3c27-->
- **Évaluation sur les jeux complets :** l'évaluation sur les $10{,}000$ images de validation et les $60{,}000$ images d'entraînement montre un très faible écart de généralisation de $\sim 1\%$ :

<!--en:d04d36ab-->
::: {.slide title="Inspecter individuellement les vêtements mal classés"}

<!--en:637372a8-->
[Analyse qualitative des erreurs]{.kicker}

<!--en:76a05556-->
Dans le premier mini-lot de validation de $256$ images, environ $35$ à $40$ vêtements sont mal classés. Tracer les huit premières erreurs (`true → predicted`) révèle une tendance visuelle nette :

<!--en:10c68a4f-->
- **Confusion de silhouettes :** presque chaque erreur échange deux vêtements du haut du corps (chemise, pull, manteau, t-shirt) ou deux chaussures partageant un contour global similaire.

<!--en:060a03f8-->
::: {.slide title="Accumuler la matrice de confusion 10 × 10"}

<!--en:01e1b510-->
[Décomposition quantitative des erreurs]{.kicker}

<!--en:856e7760-->
Les matrices one-hot $\mathbf{P}, \mathbf{Y} \in \{0, 1\}^{n \times 10}$ totalisent toutes les prédictions via $\mathbf{N} \mathrel{+}= \mathbf{P}^\top\mathbf{Y}$ :

<!--en:97ef660b-->
- **Colonnes = vraie classe :** normaliser les colonnes donne $C_{ij} = P(\hat{c} = i \mid y = j)$.

<!--en:8aaea7bf-->
::: {.slide title="Visualiser la matrice de confusion normalisée par colonne"}

<!--en:f2094fcd-->
[Où le modèle linéaire peine]{.kicker}

<!--en:d93253ab-->
Tracer $C_{ij} = N_{ij} / \sum_{i'} N_{i'j}$ sous forme de carte thermique $10 \times 10$ montre précisément où atterrit chaque vraie catégorie de vêtement :

<!--en:6136ada9-->
- **Classes à haute exactitude ($\ge 90\%$) :** les pantalons (`1`), sacs (`8`), sandales (`5`), baskets (`7`) et bottines (`9`) présentent des silhouettes distinctes et des cases diagonales lumineuses.

<!--en:23041e01-->
- **Le goulet d'étranglement des hauts :** les cinq plus fortes confusions hors diagonale surviennent toutes entre **t-shirt (`0`), pull (`2`), manteau (`4`) et chemise (`6`)**.

<!--en:49eb8999-->
- **Les chemises ne sont reconnues qu'environ une fois sur deux ou moins :** leur buste rectangulaire recouvre celui des trois autres hauts concurrents.

<!--en:a60ea772-->
::: {.slide title="Visualiser les colonnes apprises de W comme des gabarits"}

<!--en:221e8fef-->
[Ce qu'apprend un classifieur linéaire]{.kicker}

<!--en:4595b023-->
Comme $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ est un produit scalaire entre l'image $\mathbf{x}$ et la colonne $j$ de $\mathbf{W}$, redimensionner chaque colonne $\mathbf{w}_j$ à 784 éléments en $28 \times 28$ fait apparaître dix **gabarits** spatiaux (rouge $> 0$, bleu $< 0$) :

<!--en:57df574b-->
**Appariement global par gabarits :** on remarque le sillon bleu négatif entre les jambes du pantalon qui pénalise les robes, ainsi que les taches rouges de buste presque identiques des quatre hauts. Comme une couche linéaire ne calcule qu'*un seul produit scalaire global* par classe, les détails locaux du col ou des boutons ne peuvent compenser le recouvrement global des silhouettes.

<!--en:d92976b8-->
::: {.slide title="Modèle concis : renvoyer les logits bruts"}

<!--en:3dfbbc6e-->
[Implémentation concise avec un framework]{.kicker}

<!--en:853462e7-->
Dans `SoftmaxRegression(d2l.Classifier)`, une couche d'aplatissement et une unique couche linéaire intégrée remplacent la gestion manuelle des paramètres :

<!--en:0e575c7a-->
::: {.slide title="Pourquoi forward s'arrête aux logits"}

<!--en:3dfbbc6e-2-->
[Implémentation concise avec un framework]{.kicker}

<!--en:0d245fc2-->
- **Invariant essentiel (`forward` renvoie les logits bruts $\mathbf{O}$) :** tant `Classifier.accuracy` ($\operatorname{argmax}_j O_{ij}$) que l'entropie croisée fusionnée consomment directement les logits non normalisés. Placer un softmax dans `forward` appliquerait le softmax **deux fois**.

<!--en:6991c6d2-->
::: {.slide title="L'astuce LogSumExp : fusionner softmax et logarithme"}

<!--en:5060ac47-->
[Éliminer dépassement de capacité et soupassement]{.kicker}

<!--en:f90b62be-->
Fusionner algébriquement $\mathrm{softmax}(\mathbf{o})_y$ et $-\log(\cdot)$ dans l'espace logarithmique en décalant par $o_{\max} = \max_k o_k$ :

<!--en:d622d255-->
- **Dépassement de capacité impossible :** chaque $o_k - o_{\max} \le 0$, donc $\exp(o_k - o_{\max}) \in (0, 1]$.

<!--en:88730011-->
- **Soupassement $\log(0)$ impossible :** en $k = \operatorname{argmax} o_k$, $\exp(0) = 1$, ce qui maintient la somme dans $[1, q]$ et son logarithme dans $[0, \log q]$ avec le gradient exact $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$.

<!--en:5df1dacc-->
::: {.slide title="Installer l'entropie croisée fusionnée sur Classifier"}

<!--en:ea226035-->
[Pertes sur logits des frameworks]{.kicker}

<!--en:720ee151-->
Installation de l'entropie croisée LogSumExp fusionnée du framework sur `d2l.Classifier.loss` et test sur des logits extrêmes $(1000, 0, 0)$ :

<!--en:d08f62de-->
::: {.slide title="Entraînement concis sur Fashion-MNIST"}

<!--en:fa641af1-->
[Vérification de bout en bout]{.kicker}

<!--en:6e151cf8-->
Entraîner `SoftmaxRegression` avec `d2l.Trainer` tient en quatre lignes de code et reproduit $\sim 83\%$ d'exactitude de validation avec une stabilité numérique totale quelle que soit l'amplitude des logits :

<!--en:dd51eff9-->
- **Trajectoire mathématique identique :** comme les poids partent de $\mathcal{N}(0, 0.01^2)$ et les biais de $0$, le modèle concis suit exactement la même dynamique d'optimisation que `SoftmaxRegressionScratch`.

<!--en:86e02b8b-->
- **Socle des chapitres §{num:chap_perceptrons}–§{num:chap_rnn} :** remplacer l'unique couche linéaire dans `self.net` par des perceptrons multicouches ou des réseaux de neurones convolutifs n'exige aucune modification de `Classifier`, de `loss` ni de `Trainer`.

<!--en:736e8bb6-->
::: {.slide title="Vérification des acquis : soupassement, double softmax et passage à l'échelle"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:b57533e0-->
Vérifier sa compréhension de la stabilité numérique et des pièges d'implémentation :

<!--en:6c7c51ec-->
1. **Logits négatifs extrêmes :** que renvoie la fonction `softmax` naïve non décalée sur $\mathbf{o} = (-1000, -1000, -1000)$ en `float32`, et que renvoie la formule décalée ?

<!--en:fd9b1fd9-->
2. **Le bogue du double softmax :** un développeur place par erreur `softmax` à la fin de `forward` avant de transmettre la sortie à la perte d'entropie croisée du framework. Pour $q = 10$ classes, quelle est la plus petite perte que le modèle puisse jamais atteindre, même lorsqu'il prédit un vecteur one-hot déterministe $\mathbf{p} = (1, 0, \ldots, 0)$ ?

<!--en:bb7ab0bf-->
3. **Passage à l'échelle du vocabulaire :** dans un modèle de langage de dimension cachée $d = 1024$, de taille du lot $n = 256$ et de vocabulaire $q = 10^6$ jetons, quelle mémoire `float32` occupent la matrice de poids de sortie $\mathbf{W} \in \mathbb{R}^{d \times q}$ et la matrice de logits $\mathbf{O} \in \mathbb{R}^{n \times q}$ ?

<!--en:4520b9d0-->
**Réponses :** **(1)** sans décalage : $\exp(-1000) = 0.0$ sur les trois composantes, ce qui donne $0.0 / 0.0 = \texttt{NaN}$ ; après décalage par $o_{\max} = -1000$ : $\mathrm{softmax}(0, 0, 0) = (1/3, 1/3, 1/3)$. **(2)** fournir $\mathbf{p} = (1, 0, \ldots, 0)$ à $-\log\mathrm{softmax}(\mathbf{p})_1$ donne $-\log(e^1 / (e^1 + 9e^0)) = \log(e + 9) - 1 \approx 1.46\text{ nats}$, bloquant la perte d'entraînement au-dessus de $1.46$. **(3)** $\mathbf{W}$ occupe $1024 \times 10^6 \times 4\text{ B} \approx 4.10\text{ GB}$, et un seul lot de logits $\mathbf{O}$ occupe $256 \times 10^6 \times 4\text{ B} \approx 1.02\text{ GB}$.

<!--en:22841c4a-->
::: {.slide title="Résumé : régression softmax à partir de zéro ou concise"}

<!--en:27de615d-->
[Résumé de la section]{.kicker}

<!--en:2b5426fe-->
| Composant | Implémentation à partir de zéro | Implémentation concise avec un framework |

<!--en:9a3d2473-->
| **Paramètres** | $\mathbf{W} \in \mathbb{R}^{784\times 10},\; \mathbf{b} \in \mathbb{R}^{10}$ manuels ($7{,}850$ paramètres) | Couche linéaire intégrée à $10$ sorties |

<!--en:1539197a-->
| **Sortie de la passe avant** | Matrice de probabilités $\hat{\mathbf{Y}} = \mathrm{softmax}(\mathbf{X}\mathbf{W}+\mathbf{b})$ | Matrice de logits bruts $\mathbf{O} = \mathbf{X}\mathbf{W}+\mathbf{b}$ (sans softmax) |

<!--en:bcf416da-->
| **Perte d'entropie croisée** | $-\log \max(\hat{Y}_{i, y_i}, 10^{-12})$ (indexation seuillée) | LogSumExp fusionnée : $o_{\max} + \log\sum_k \exp(o_k - o_{\max}) - o_y$ |

<!--en:6ab12091-->
| **Stabilité numérique** | Dépassement de capacité pour $o > 88.7$ ; seuillage annulant le gradient | Insensible au dépassement et au soupassement ; gradient exact $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$ |

<!--en:ad434712-->
| **Classe de base `Classifier`** | Journalise `'loss'` et `'acc'` en validation ; optimiseur SGD par défaut | Héritée telle quelle par tous les classifieurs de l'ouvrage |

<!--en:cfa7ed9a-->
| **Diagnostics ($83\%$ en val.)** | Matrice de confusion $10\times 10$ $\mathbf{N} = \sum \mathbf{P}^\top\mathbf{Y}$ et gabarits $28\times 28$ | Les confusions se concentrent parmi les $4$ hauts aux silhouettes proches |
