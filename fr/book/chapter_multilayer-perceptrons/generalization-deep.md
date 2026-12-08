<!--en:641953e1-->
# Généralisation en apprentissage profond

<!--en:d6e3203f-->
Dans la :numref:`sec_generalization_basics`, un polynôme de degré 19 doté de $20$ paramètres interpolait $20$ points bruités et explosait sur les données de test. Selon cette intuition classique, notre MLP Fashion-MNIST de la :numref:`sec_mlp-implementation`, fort de $203{,}530$ paramètres pour $60{,}000$ images d'entraînement ($3.4$ paramètres par image), devrait surapprendre massivement, surtout s'il est entraîné jusqu'à interpoler la moindre image d'entraînement. Il a pourtant atteint une exactitude de $\sim 87\%$ sur des images inédites. Et, comme nous allons le voir ci-dessous, la même architecture nourrie de seulement $1{,}000$ images d'entraînement et poussée jusqu'à $100\%$ d'exactitude d'entraînement classe encore correctement environ $80\%$ des images inédites.

<!--en:9eb3bf99-->
Comprendre pourquoi des réseaux fortement surparamétrés généralisent demeure l'un des grands problèmes ouverts de l'apprentissage automatique moderne. Dans cette section, nous combinons des expériences contrôlées et des résultats exacts sur des modèles analytiquement solubles afin de dégager quatre pièces maîtresses du puzzle :

<!--en:252d352b-->
1. **Mémorisation d'étiquettes aléatoires :** les MLP usuels atteignent aisément $100\%$ d'exactitude d'entraînement sur des étiquettes purement aléatoires :cite:`zhang2021understanding`, prouvant que les bornes de capacité classiques indépendantes de la loi des données (telles que la dimension VC) ne peuvent expliquer leur généralisation sur de vraies étiquettes.

<!--en:2960a683-->
2. **Double descente :** faire croître la largeur du modèle au-delà du seuil d'interpolation $h = n$ révèle un pic d'erreur de test en $h = n$ (où la matrice de caractéristiques est presque singulière), suivi d'une *seconde descente* à mesure que les paramètres supplémentaires autorisent des interpolateurs de plus petite norme :cite:`Belkin.Hsu.Ma.ea.2019`.

<!--en:749683d0-->
3. **Biais implicite de la descente de gradient :** parmi une infinité de solutions à perte nulle, la descente de gradient sélectionne automatiquement l'interpolateur de norme minimale sous perte quadratique et le séparateur à marge maximale sous perte logistique :cite:`Soudry.Hoffer.Nacson.ea.2018`.

<!--en:847ab152-->
4. **Apprentissage prioritaire du signal propre et arrêt précoce :** sur des jeux de données bruités, la descente de gradient ajuste les motifs structurés propres bien avant de mémoriser les étiquettes corrompues :cite:`Arpit.Jastrzebski.Ballas.ea.2017`, faisant de l'*arrêt précoce* un régularisateur redoutablement efficace.

<!--en:0083e8bb-->
## Mémorisation et capacité

<!--en:3ed959a8-->
### Étiquettes aléatoires

<!--en:ff98899d-->
Pour tester la capacité brute de mémorisation comme le font :citet:`zhang2021understanding`, nous tirons $2{,}000$ images d'entraînement de Fashion-MNIST ($1{,}000$ pour l'entraînement, $1{,}000$ pour la validation) ainsi que $2{,}000$ images de test, définissons les classes auxiliaires `ArrayData` et `Tracker` accompagnées d'un `MLP` à 256 unités initialisé selon He, puis entraînons pendant 200 époques une première fois sur les vraies étiquettes (`fraction=0`) et une seconde fois sur des étiquettes entièrement aléatoires (`fraction=1`) :

<!--en:6639dbaf-->
Deux utilitaires légers simplifient les expériences à venir : `ArrayData` encapsule des tableaux NumPy en mini-lots mélangés, et `Tracker` hérite de `Trainer` afin d'enregistrer époque par époque l'exactitude sur un dictionnaire arbitraire de jeux de données nommés.

<!--en:bee31f7e-->
Notre modèle reprend le MLP ReLU à 256 unités de la :numref:`sec_mlp-implementation`, amélioré par l'initialisation de He (:numref:`subsec_he_init`) à la place de `std=0.01` afin que l'entraînement décolle dès l'époque 1 (avec des biais nuls et des entrées préalablement aplaties).

<!--en:48189174-->
Définissons maintenant `corrupt(y, fraction, rng)` pour remplacer chaque étiquette d'entraînement par une classe aléatoire uniforme dans $\{0, \ldots, 9\}$ avec la probabilité `fraction`, entraînons `MLP(num_hiddens=256, lr=0.1)` pendant $200$ époques pour `fraction = 0` (vraies étiquettes) et `fraction = 1` (étiquettes purement aléatoires), puis traçons les trajectoires d'exactitude d'entraînement et de test :

<!--en:03e58df0-->
Voyons ce que démontrent ces deux exécutions :

<!--en:18ad0d53-->
- Sur les **vraies étiquettes**, l'exactitude d'entraînement atteint $100\%$ en 60–90 époques tandis que l'exactitude de test se stabilise au-dessus de $80\%$ (même avec seulement $1{,}000$ images d'entraînement).

<!--en:fd3c32cc-->
- Sur les **étiquettes entièrement aléatoires**, exactement la même architecture et le même optimiseur atteignent encore $100\%$ d'exactitude d'entraînement (un peu plus lentement, en $\sim 120$–$150$ époques), tandis que l'exactitude de test reste au niveau du hasard à $10\%$.

<!--en:43366802-->
### Limites des bornes de capacité et biais inductif

<!--en:a90b446d-->
Comme notre MLP atteint une erreur d'entraînement nulle ($\epsilon_{\mathcal{S}}(f) = 0$) sur des étiquettes aléatoires pour lesquelles la vraie erreur en population vaut $\epsilon(f) = 0.90$, *toute* borne indépendante de la loi de la forme $\epsilon(f) \leq \epsilon_{\mathcal{S}}(f) + B(\mathcal{F}, n, \delta)$ qui ne dépend que de la classe d'hypothèses $\mathcal{F}$ vérifie nécessairement $B(\mathcal{F}, n, \delta) \geq 0.90$, ce qui la rend triviale sur les vraies étiquettes également (exercice :exref:`ex_generalization-deep-complexity`).

<!--en:f8ea95b9-->
D'après le *théorème d'absence de repas gratuit* (no free lunch theorem) :cite:`Wolpert.1996`, aucun algorithme d'apprentissage ne peut généraliser sur toutes les lois à la fois ; la généralisation dépend de l'adéquation entre le *biais inductif* de l'apprenant – la fonction interpolante qu'il privilégie parmi une infinité d'autres – et la structure des données réelles, tout comme un classifieur du plus proche voisin (1-NN) interpole $100\%$ de ses données d'entraînement tout en généralisant bien dès que des entrées proches partagent la même étiquette :cite:`Cover.Hart.1967`.

<!--en:60598fcf-->
## La double descente

<!--en:2b6cd1b4-->
### Le seuil d'interpolation et le conditionnement

<!--en:c79c8e74-->
Que se passe-t-il lorsque nous faisons croître la largeur $h$ du modèle juste au-delà de la taille d'échantillon $n$ ? Testons un modèle analytiquement maniable à *caractéristiques aléatoires* :cite:`Rahimi.Recht.2007` : nous figeons une première couche initialisée selon He $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 10000}$ sur nos $n = 1{,}000$ images d'entraînement centrées afin de précalculer $10{,}000$ caractéristiques ReLU aléatoires `H` et `H_test`, encodons les étiquettes sous forme d'une matrice one-hot `Y` et définissons `error(H, W2, y)` :

<!--en:63bf0de5-->
Nous balayons maintenant la largeur cachée `h` sur 15 valeurs allant de $50$ à $10{,}000$, en ajustant les poids de sortie $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times 10}$ sur les `h` premières colonnes de caractéristiques `H[:, :h]` par moindres carrés de norme minimale (`np.linalg.lstsq`), tout en relevant la plus petite valeur singulière `s_min[h]` et la norme de Frobenius `norm[h]` :

<!--en:d3163073-->
Nous obtenons la célèbre courbe de *double descente* :cite:`Belkin.Hsu.Ma.ea.2019` :

<!--en:693834c8-->
1. **Courbe en U classique ($h < n$) :** l'erreur de test descend de $\sim 30\%$ en $h = 50$ à $\sim 23\%$ vers $h = 200$, puis bondit à $\sim 90\%$ juste au *seuil d'interpolation* $h = n = 1{,}000$.

<!--en:702d0898-->
2. **Seconde descente ($h > n$) :** lorsque $h$ dépasse $n = 1{,}000$ jusqu'à $10{,}000$, chaque modèle interpole le jeu d'entraînement, mais l'erreur de test replonge jusqu'à $\sim 20\%$, battant le meilleur modèle sous-paramétré.

<!--en:806231fe-->
Pourquoi l'erreur de test culmine-t-elle aussi violemment en $h = n$ avant de se résorber pour $h \gg n$ ? Examinons la plus petite valeur singulière $s_{\min}$ de $\mathbf{H}_{:, :h}$ ainsi que la norme de Frobenius $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ :

<!--en:f2d17f43-->
En $h = n = 1{,}000$, $\mathbf{H}$ est une matrice carrée $1000 \times 1000$ dotée d'une minuscule plus petite valeur singulière $s_{\min}$, si bien que l'unique inverse exacte $\mathbf{H}^{-1}\mathbf{Y}$ divise le bruit des étiquettes par $s_{\min}$ et fait exploser $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ à plusieurs centaines ou davantage. Pour $h \gg n$, les colonnes supplémentaires ouvrent un sous-espace de dimension $(h - n)$ d'interpolateurs exacts, permettant à la solution de *norme minimale* d'éviter les directions mal conditionnées et de ramener $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ jusqu'à $\sim 2$. De fait, à largeur fixée $h = 1{,}000$, doubler le jeu d'entraînement de $n = 500$ à $n = 1{,}000$ précipite l'ajustement non régularisé pile sur la falaise $h = n$ et fait *grimper* l'erreur de test de $\sim 30\%$ à $85\text{--}90\%$ :

<!--en:4cab65f5-->
## Le biais implicite de la descente de gradient

<!--en:407a21a4-->
La seconde descente ci-dessus reposait sur le fait que `lstsq` choisit l'interpolateur de *norme minimale* parmi une infinité de solutions à perte nulle. Fait remarquable, la descente de gradient possède exactement cette même préférence de manière intrinsèque : un *biais implicite* (ou *régularisation implicite*) qui agit même en l'absence de tout terme de pénalité explicite.

<!--en:e6918419-->
### Interpolation de norme minimale sous perte quadratique

<!--en:f0ff2f79-->
Pour un système linéaire surparamétré $\mathbf{H}\mathbf{w} = \mathbf{y}$ ($h > n$, de plein rang ligne), l'unique interpolateur de norme minimale s'écrit $\mathbf{w}^\star = \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$.

<!--en:6f79f12a-->
**Proposition.** La descente de gradient appliquée à $L(\mathbf{w}) = \frac{1}{2}\|\mathbf{H}\mathbf{w} - \mathbf{y}\|_2^2$ et initialisée en $\mathbf{w}_0 = \mathbf{0}$ (avec un pas convergent) converge vers l'interpolateur de norme minimale $\mathbf{w}^\star$.

<!--en:62e29c84-->
**Démonstration.** Chaque gradient $\nabla L(\mathbf{w}) = \mathbf{H}^\top(\mathbf{H}\mathbf{w} - \mathbf{y})$ appartient à l'espace des lignes de $\mathbf{H}$. En partant de $\mathbf{w}_0 = \mathbf{0}$, chaque itéré $\mathbf{w}_t$, et par suite la limite $\mathbf{w}_{\infty} = \mathbf{H}^\top\mathbf{a}$, demeure dans l'espace des lignes de $\mathbf{H}$ (:numref:`fig_mdl-mlp-min-norm`). Comme $\mathbf{H}\mathbf{w}_{\infty} = \mathbf{H}\mathbf{H}^\top\mathbf{a} = \mathbf{y}$, nous avons $\mathbf{a} = (\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$ et $\mathbf{w}_{\infty} = \mathbf{w}^\star$. Tout autre interpolateur $\mathbf{w}^\star + \mathbf{v}$ vérifie $\mathbf{H}\mathbf{v} = \mathbf{0}$ (donc $\mathbf{v} \perp \mathbf{w}^\star$) et possède une norme strictement supérieure $\|\mathbf{w}^\star\|_2^2 + \|\mathbf{v}\|_2^2$. $\blacksquare$

<!--en:3127daa2-->
![Sur une équation linéaire sous-déterminée $\mathbf{h}^\top\mathbf{w} = y$, la descente de gradient se déplace strictement perpendiculairement à l'hyperplan des solutions : partir de $\mathbf{0}$ (en bleu) aboutit à la solution de norme minimale $\mathbf{w}^\star$, tandis que partir de $\mathbf{w}_0 \neq \mathbf{0}$ (en orange) conserve la composante de $\mathbf{w}_0$ dans le noyau.](../img/mdl-mlp-min-norm.svg)

<!--en:b74f1d51-->
Vérifions numériquement cette proposition sur $20$ équations à $100$ inconnues, en comparant $\mathbf{w}_0 = \mathbf{0}$ à une initialisation aléatoire :

<!--en:f71ad080-->
### Classification à marge maximale sous perte logistique

<!--en:13a028a2-->
Sur des données de classification binaire linéairement séparables ($y_i \in \{-1, +1\}$) munies de la perte logistique (d'entropie croisée) $\sum_i \log(1 + \exp(-y_i \mathbf{w}^\top\mathbf{x}_i))$, on a $\|\mathbf{w}_t\|_2 \to \infty$ lorsque $t \to \infty$, et :citet:`Soudry.Hoffer.Nacson.ea.2018` ont démontré que la *direction* $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ converge (à la vitesse $1/\log t$) vers le *séparateur à marge maximale* du SVM à marge rigide (:numref:`fig_mdl-mlp-max-margin`), car les vecteurs de support ayant les plus petites marges dominent la queue à décroissance exponentielle de $\log(1 + e^{-m})$ (voir l'exercice :exref:`ex_generalization-deep-implicit-bias` pour comprendre comment le rééchelonnement des couches complique les marges définies par la norme des paramètres dans les réseaux ReLU multicouches).

<!--en:15bbbbb2-->
![Sur une régression logistique linéairement séparable, la descente de gradient fait tourner $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ vers l'hyperplan à marge maximale (à gauche) à une vitesse logarithmique qui se poursuit longtemps après que l'exactitude d'entraînement a atteint $100\%$ (à droite).](../img/mdl-mlp-max-margin.svg)

<!--en:99fdd486-->
## L'arrêt précoce

<!--en:fcf4a76f-->
Même lorsqu'un MLP dispose d'une capacité suffisante pour mémoriser des étiquettes corrompues, la descente de gradient apprend *d'abord les motifs structurés propres* et ne mémorise *le bruit des étiquettes que bien plus tard* :cite:`Arpit.Jastrzebski.Ballas.ea.2017`. Corrompons $20\%$ des étiquettes de notre jeu d'entraînement à $1{,}000$ images et suivons séparément, sur 200 époques, l'exactitude sur les exemples d'entraînement propres, sur les exemples d'entraînement mal étiquetés (évalués par rapport à leurs étiquettes corrompues) et sur les $1{,}000$ images de validation propres :

<!--en:e81d015c-->
Dès l'époque 20, le MLP classe correctement plus de $80\%$ des images d'entraînement propres tout en mémorisant moins de $20\%$ des étiquettes corrompues, et l'exactitude de validation atteint son maximum dans cette fenêtre précoce avant que la mémorisation tardive du bruit ne la fasse rechuter. L'*arrêt précoce*, qui consiste à interrompre l'entraînement dès que les performances de validation cessent de s'améliorer pendant une fenêtre de *patience* donnée (exercice :exref:`ex_generalization-deep-patience`) et à restaurer le meilleur point de sauvegarde en validation, récupère plusieurs points de pourcentage d'exactitude de test tout en économisant du calcul (et agit, dans les moindres carrés linéaires, de manière analogue à la décroissance des poids $\ell_2$ ; voir l'exercice :exref:`ex_generalization-deep-early-stopping-ridge`) :

<!--en:bb6d2653-->
Une exception célèbre à l'arrêt précoce est le *grokking* (déclic de généralisation tardive) :cite:`Power.Burda.Edwards.ea.2022` (:numref:`fig_grokking`, exercice :exref:`ex_generalization-deep-grokking`), où des réseaux entraînés avec décroissance des poids sur de petites tâches algorithmiques (telles que l'addition modulaire) mémorisent rapidement la table d'entraînement tandis que l'exactitude de validation stagne près du hasard $100\times$ plus longtemps avant de bondir soudainement à $100\%$.

<!--en:e316326b-->
![Le grokking (:citet:`Power.Burda.Edwards.ea.2022`) : en arithmétique modulaire, l'exactitude d'entraînement sature en $\sim 10^3$ pas tandis que l'exactitude de validation ne bondit vers la généralisation qu'après $\sim 10^5$ pas.](../img/mdl-mlp-grokking.svg)

<!--en:30ac03ff-->
## Résumé

<!--en:65b03958-->
Les réseaux de neurones surparamétrés peuvent mémoriser des étiquettes purement aléatoires tout en généralisant bien sur des données structurées, ce qui rend triviales les bornes de capacité indépendantes de la loi et fait reposer l'explication sur le biais inductif. Dans les moindres carrés à caractéristiques aléatoires, l'erreur de test culmine au seuil d'interpolation $h = n$, où une minuscule plus petite valeur singulière $s_{\min}(\mathbf{H})$ gonfle $\|\mathbf{W}^{(2)}\|$, puis redescend une seconde fois pour $h \gg n$ à mesure que l'interpolation de norme minimale répartit les poids sur des caractéristiques redondantes. Fait remarquable, la descente de gradient issue de zéro trouve automatiquement cet interpolateur de norme minimale sous perte quadratique et converge en direction vers le séparateur à marge maximale sous perte logistique. Comme la descente de gradient ajuste également les motifs cohérents avant de mémoriser les étiquettes corrompues, l'arrêt précoce sur un jeu de validation constitue un régularisateur simple et efficace.

<!--en:2294243a-->
## Exercices

<!--en:6e0d4f0a-->
1. **Limites des mesures de complexité.** Considérez une borne de généralisation valable pour toute loi de données : avec une probabilité d'au moins $1 - \delta$ sur le tirage de $n$ exemples d'entraînement, tout classifieur $f$ d'une classe $\mathcal{F}$ vérifie

    $$\epsilon(f) \leq \epsilon_\mathcal{S}(f) + B(\mathcal{F}, n, \delta).$$

    Ici, $\epsilon(f)$ désigne l'erreur en population, $\epsilon_\mathcal{S}(f)$ l'erreur d'entraînement et le terme $B$ ne dépend que de $\mathcal{F}$, $n$ et $\delta$, à l'image du terme $c\sqrt{(v + \log(1/\delta))/n}$ de la borne VC. Le texte a opposé l'argument des étiquettes aléatoires à une telle borne pour 1000 images.
    1. Supposons que l'entraînement trouve également un élément de $\mathcal{F}$ ayant une erreur d'entraînement nulle sur l'ensemble des 60 000 images d'entraînement de Fashion-MNIST lorsque leurs étiquettes sont tirées uniformément au hasard, comme :citet:`zhang2021understanding` l'ont observé pour les classifieurs d'images. Quel minorant de $B(\mathcal{F}, 60{,}000, \delta)$ s'ensuit-il, et que garantit alors la borne pour le réseau entraîné sur les vraies étiquettes ?
    1. De nombreuses bornes ultérieures laissent le second terme dépendre du classifieur renvoyé par l'entraînement, par exemple à travers la norme de ses poids ou ses marges sur les exemples d'entraînement. Quelle étape de l'argument cesse alors de fonctionner ? Quel comportement une telle grandeur doit-elle adopter lors de l'exécution sur étiquettes aléatoires pour que la borne apporte une information non triviale sur les vraies étiquettes ?
   :exlabel:`ex_generalization-deep-complexity`

<!--en:6c2fa552-->
1. [code] **Arrêt fondé sur la patience.** La classe `FashionMNIST` utilise le jeu de test de Fashion-MNIST comme données de validation ; mettez donc plutôt de côté 10 000 images d'entraînement pour former un jeu de validation distinct. Entraînez un MLP à une couche cachée de 256 unités, comme à la :numref:`sec_mlp-implementation`, sur les images restantes pendant un nombre fixe d'époques suffisamment grand pour provoquer un surapprentissage, et relevez à chaque époque la perte de validation ainsi que l'exactitude de test. Une règle de patience de tolérance $\theta$ et de patience $k$ arrête l'entraînement dès que la perte de validation n'a pas amélioré sa meilleure valeur de plus de $\theta$ pendant $k$ époques consécutives. Elle conserve alors les paramètres de l'époque ayant obtenu jusque-là la plus faible perte de validation.
    1. Fixez $\theta$ et appliquez cette règle aux courbes enregistrées pour $k \in \{1, 5, 20\}$. Pour chaque valeur de $k$, rapportez l'époque d'arrêt, l'époque retenue et l'exactitude de test à chacune de ces deux époques.
    1. Comment l'exactitude de test à l'époque retenue dépend-elle de $k$ ? Reliez cette dépendance aux fluctuations d'une époque à l'autre de la perte de validation.

    *Adapté de Michael Nielsen, [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap3.html), chapitre 3.*
   :exlabel:`ex_generalization-deep-patience`

<!--en:31c4eb74-->
1. [code] **Décroissance des poids au seuil d'interpolation.** Remplacez l'ajustement de norme minimale de l'expérience de double descente par la solution ridge $\mathbf{W}^{(2)} = (\frac{1}{n}\mathbf{H}^\top\mathbf{H} + \lambda
   \mathbf{I})^{-1}\frac{1}{n}\mathbf{H}^\top\mathbf{Y}$ de la :numref:`sec_weight_decay` qui, comme dans cette section, moyenne l'erreur quadratique sur les $n$ exemples.
    1. Tracez l'erreur de test en fonction de la largeur pour $\lambda \in \{10^{-5},
       10^{-3}, 10^{-1}\}$. Qu'advient-il du pic en $h = n$ ?
    1. Montrez que la solution ridge tend vers la solution de norme minimale lorsque $\lambda \to 0$ pour $h > n$. Indication : écrivez $(\frac{1}{n}\mathbf{H}^\top\mathbf{H} + \lambda
       \mathbf{I})^{-1}\frac{1}{n}\mathbf{H}^\top =
       \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top + n\lambda \mathbf{I})^{-1}$.
    1. Pour chaque largeur, choisissez $\lambda$ sur les 1000 images de validation. La courbe du modèle ainsi réglé présente-t-elle encore une double descente ?

<!--en:2d7b934c-->
1. **Arrêt précoce et décroissance des poids.** ● L'arrêt précoce limite le nombre d'époques d'entraînement là où la décroissance des poids limite l'amplitude des poids. Les moindres carrés linéaires rendent cette correspondance précise. Supposons que $\mathbf{X}^\top\mathbf{X}/n$ ait pour valeurs propres $\mu_i > 0$, notons $\mathbf{w}^*$ le minimiseur de $L(\mathbf{w}) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$, et exécutons la descente de gradient sur $L$ à partir de $\mathbf{w}_0 = \mathbf{0}$ avec un taux d'apprentissage $\eta < 1/\max_i \mu_i$.
    1. Montrez qu'après $t$ pas, la coordonnée de $\mathbf{w}_t$ suivant le $i$-ème vecteur propre vaut $1 - (1 - \eta\mu_i)^t$ fois celle de $\mathbf{w}^*$.
    1. Le minimiseur de $L(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|^2$ multiplie cette même coordonnée par $\mu_i/(\mu_i + \lambda)$ (:numref:`subsec_wd-shrinkage`). Pour quelle valeur de $\lambda$, exprimée en fonction de $\eta$ et de $t$, ces deux facteurs coïncident-ils approximativement à la fois dans les directions où $\eta\mu_i t \ll 1$ et dans celles où $\eta\mu_i t \gg 1$ ?

    *Adapté d'Ian Goodfellow, Yoshua Bengio et Aaron Courville, [Deep Learning](https://www.deeplearningbook.org/contents/regularization.html), section 7.8.*
   :exlabel:`ex_generalization-deep-early-stopping-ridge`

<!--en:f73ebc79-->
1. **Biais implicite de la perte logistique.** ● Pour des données linéairement séparables, la descente de gradient sur la perte logistique converge en direction vers le séparateur à marge maximale :cite:`Soudry.Hoffer.Nacson.ea.2018`. Prenons des étiquettes $y_i \in \{-1, +1\}$.
    1. Pour un prédicteur linéaire $f(\mathbf{x}) = \mathbf{w}^\top\mathbf{x}$, montrez que, sur des données séparables, la perte $\sum_i \log\left(1 + \exp(-y_i \mathbf{w}^\top\mathbf{x}_i)\right)$ est strictement positive pour tout $\mathbf{w}$ mais a pour borne inférieure zéro. Déduisez-en que $\|\mathbf{w}_t\|$ croît sans borne lorsque la descente de gradient ramène la perte vers zéro, de sorte que seule la direction $\mathbf{w}_t/\|\mathbf{w}_t\|$ peut converger.
    1. Pour un réseau ReLU à deux couches $f(\mathbf{x}) = \sum_j v_j \max(0, \mathbf{w}_j^\top\mathbf{x})$, montrez que remplacer $(\mathbf{w}_j, v_j)$ par $(c_j\mathbf{w}_j, v_j/c_j)$ avec $c_j > 0$ laisse la fonction $f$ inchangée. Déterminez la plus petite valeur de $\sum_j (\|\mathbf{w}_j\|^2 + v_j^2)$ sur l'ensemble de ces rééchelonnements. Expliquez pourquoi une marge mesurée à l'aide de la norme des paramètres du réseau, contrairement à celle mesurée avec $\|\mathbf{w}\|$ pour le prédicteur linéaire, n'est pas une propriété de la seule fonction $f$.
   :exlabel:`ex_generalization-deep-implicit-bias`

<!--en:17eab2c6-->
1. [extended] **Le grokking.** ●● Reproduisez le protocole proposé par :citet:`Power.Burda.Edwards.ea.2022` : entraînez un petit réseau (ils utilisent un transformeur à deux couches, mais un MLP large sur des paires encodées en one-hot fonctionne également) à prédire $c = (a + b) \bmod 97$ à partir de la paire $(a, b)$, en utilisant 50 % des paires tirées au hasard pour l'entraînement, avec décroissance des poids, pendant $10^5$ pas ou davantage. Tracez les exactitudes d'entraînement et de validation en fonction du logarithme du nombre de pas, puis comparez le résultat à la :numref:`fig_grokking`. Comment le délai précédant la généralisation évolue-t-il avec la proportion de données d'entraînement et avec l'intensité de la décroissance des poids ?
   :exlabel:`ex_generalization-deep-grokking`

<!--en:d3ba6d68-->
[Discussions](https://d2l.discourse.group/t/7473)

<!--en:9329a875-->
Généralisation en apprentissage profond<br>**mémorisation d'étiquettes aléatoires · double descente · biais implicite de norme minimale et de marge maximale · arrêt précoce et grokking**

<!--en:55236420-->
::: {.slide title="Le paradoxe de la surparamétrisation en apprentissage profond"}

<!--en:553a1a5a-->
[Intuition classique face à l'intuition moderne]{.kicker}

<!--en:ee76a4d4-->
- **Seuil classique ($p / n = 1.0$) :** un polynôme de degré 19 ($p = 20$) interpolant $n = 20$ points bruités oscille violemment (MSE de test $\geq 10^5$, contre $0.01$ pour la vraie cubique).

<!--en:a290b741-->
- **MLP surparamétrés ($p \gg n$) :** le MLP à 256 unités ($p = 203{,}530$) atteint $\sim 87\%$ d'exactitude de test sur $n = 60{,}000$ images ($p/n = 3.4$) et $\approx 80\%$ d'exactitude de test sur $n = 1{,}000$ images ($p/n = 203.5$) à $100\%$ d'exactitude d'entraînement.

<!--en:4194577f-->
- **L'énigme :** comprendre pourquoi $p/n = 203.5$ généralise exige d'analyser la capacité, le conditionnement en $h = n$ et le biais implicite de la SGD.

<!--en:15f29f2f-->
::: {.slide title="Expérience 1 : mémoriser des étiquettes aléatoires face aux vraies étiquettes"}

<!--en:7c5e26a4-->
[Mémorisation et capacité]{.kicker}

<!--en:38a596cb-->
À la suite de Zhang et al. (2017), on entraîne le MLP à 256 unités initialisé selon He ($203{,}530$ paramètres) pendant $200$ époques sur $n = 1{,}000$ images de Fashion-MNIST, une fois avec les vraies étiquettes et une fois avec des étiquettes aléatoires uniformes :

<!--en:45396116-->
- **Vraies étiquettes (`fraction = 0`) :** atteint $100\%$ d'exactitude d'entraînement en 60–90 époques tandis que l'exactitude de test se stabilise au-dessus de $80\%$.

<!--en:d944e4ea-->
- **Étiquettes aléatoires (`fraction = 1`) :** exactement le même réseau et le même taux d'apprentissage de SGD atteignent encore **$100\%$ d'exactitude d'entraînement** (en $\sim 120$–$150$ époques), avec une exactitude de test égale au hasard à $10\%$.

<!--en:3bc6fc35-->
::: {.slide title="Pourquoi les bornes de capacité indépendantes de la loi sont triviales"}

<!--en:d950441c-->
[Mémorisation et capacité · Théorie]{.kicker}

<!--en:551d9ac6-->
- **Échec du simple comptage de paramètres :** approcher la dimension VC par $v \approx p = 203{,}530$ sur $n = 60{,}000$ donne $\sqrt{p/n} \approx 1.84 > 1$.

<!--en:ca0aa3db-->
- **Les étiquettes aléatoires mettent en échec *toute* borne aveugle aux étiquettes :** comme $B(\mathcal{F}, n, \delta)$ ne dépend que de la classe de fonctions $\mathcal{F}$ et de la taille d'échantillon $n$, atteindre $\epsilon_{\mathcal{S}}(f) = 0$ sur des étiquettes aléatoires ($\epsilon(f) = 0.90$) impose $B(\mathcal{F}, n, \delta) \ge 0.90$ sur les vraies étiquettes aussi.

<!--en:0c3fa671-->
::: {.slide title="Absence de repas gratuit et rôle du biais inductif"}

<!--en:b7e2d2c7-->
[Biais inductif]{.kicker}

<!--en:16b4b38c-->
- **Absence de repas gratuit (Wolpert, 1996) :** moyenné uniformément sur tous les étiquetages possibles des entrées inédites, tout algorithme d'apprentissage affiche exactement la même erreur de test espérée.

<!--en:3fc66d3e-->
- **Interpolation $\neq$ surapprentissage :** le plus proche voisin (1-NN) atteint $100\%$ d'exactitude d'entraînement tout en ayant une erreur de test asymptotique $\le 2\epsilon^\star$ grâce à la régularité locale des cellules de Voronoï.

<!--en:0c91e187-->
- **Biais inductif en apprentissage profond :** les MLP surparamétrés entraînés par SGD sélectionnent des interpolateurs de norme minimale ou à marge maximale qui ajustent le signal cohérent avant le bruit.

<!--en:7d6c645e-->
::: {.slide title="Courbe en U classique biais-variance face à la surparamétrisation"}

<!--en:3103dfad-->
[Du régime classique au régime moderne]{.kicker}

<!--en:5b849fbd-->
Dans le régime sous-paramétré classique ($h < n$), accroître la capacité abaisse l'erreur d'entraînement tandis que l'erreur de test décrit une courbe en U :

<!--en:05bb43c4-->
- **Sous-apprentissage (gauche du U) :** trop peu de caractéristiques pour capturer le vrai signal.

<!--en:0424cf8d-->
- **Surapprentissage à l'approche de $h = n$ (droite du U) :** disposer tout juste d'assez de paramètres pour interpoler les $n$ points bruités provoque de violentes oscillations entre les exemples d'entraînement.

<!--en:3a5469f7-->
- **La question au-delà du graphique :** que se passe-t-il lorsque la largeur $h$ dépasse $n$ ($h \gg n$), là où il existe une infinité d'interpolateurs à erreur nulle et où l'on sélectionne celui de **norme minimale** ?

<!--en:dee8e5b3-->
::: {.slide title="Double descente dans les moindres carrés à caractéristiques aléatoires"}

<!--en:b009b6bf-->
[Double descente · Expérience]{.kicker}

<!--en:c567aad3-->
On fige une couche ReLU aléatoire initialisée selon He $\mathbf{H} = \mathrm{ReLU}((\mathbf{X} - \bar{\mathbf{x}})\mathbf{W}^{(1)}) \in \mathbb{R}^{n \times h}$ sur $n = 1{,}000$ images et l'on ajuste $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times 10}$ par moindres carrés de norme minimale (`np.linalg.lstsq`) pour des largeurs $h \in [50, 10{,}000]$ :

<!--en:ca5a9411-->
- **Courbe en U classique ($h < 1{,}000$) :** l'erreur de test descend à $\sim 23\%$ en $h = 200$, puis culmine à $\sim 90\%$ juste au **seuil d'interpolation** $h = n = 1{,}000$.

<!--en:2bd65166-->
- **Seconde descente ($h > 1{,}000$) :** au-delà de $h = n$, l'erreur d'entraînement reste à $0$, mais l'erreur de test replonge jusqu'à $\sim 20\%$ en $h = 10{,}000$, battant le meilleur modèle $h < n$.

<!--en:b8facbfc-->
::: {.slide title="Pourquoi l'erreur de test culmine en h = n : conditionnement singulier"}

<!--en:80d3b2cd-->
[Double descente · Conditionnement]{.kicker}

<!--en:0f3bdc78-->
L'examen de la plus petite valeur singulière $s_{\min}(\mathbf{H})$ et de la norme des poids $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ explique à la fois le pic en $h = n$ et la guérison pour $h \gg n$ :

<!--en:bb639f5f-->
- **En $h = n = 1{,}000$ :** $\mathbf{H}$ est une matrice carrée $1000 \times 1000$ admettant une unique inverse exacte $\mathbf{W}^{(2)} = \mathbf{H}^{-1}\mathbf{Y}$. Comme des caractéristiques aléatoires présentent des directions presque colinéaires ($s_{\min} \sim 10^{-4}\text{--}10^{-2}$), inverser $\mathbf{H}$ divise le bruit des étiquettes par $s_{\min}$ et fait exploser $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$.

<!--en:9aeadd02-->
- **En $h = 10{,}000 \gg n$ :** les caractéristiques supplémentaires ouvrent un sous-espace de dimension $9{,}000$ d'interpolateurs exacts, permettant à l'ajustement de norme minimale de répartir les poids sur des directions bien conditionnées ($\|\mathbf{W}^{(2)}\|_{\textrm{F}} \approx 2.2\text{--}2.4$).

<!--en:29673f34-->
::: {.slide title="Quand ajouter des données d'entraînement dégrade l'exactitude de test"}

<!--en:7b7a8540-->
[Double descente · Selon la taille d'échantillon]{.kicker}

<!--en:3d8e85c3-->
Comme la falaise de mauvais conditionnement suit la diagonale $h = n$, augmenter la taille d'échantillon $n$ à largeur de modèle *fixée* $h = 1{,}000$ peut pousser un modèle surparamétré pile sur le seuil d'interpolation :

<!--en:c6b4cb7e-->
À largeur fixée $h = 1{,}000$, l'entraînement sur $n = 500$ images demeure confortablement dans le régime surparamétré ($h = 2n$, erreur de test $\sim 28\text{--}30\%$), tandis que doubler le jeu de données à $n = 1{,}000$ tombe pile sur $h = n$ et dégrade l'erreur de test à $85\text{--}89\%$. La régularisation (pénalité ridge $\ell_2$) amortit $1/s_{\min}$ et supprime ce pic.

<!--en:dc0cbaec-->
::: {.slide title="Biais implicite 1 : ajustement de norme minimale aux moindres carrés"}

<!--en:66eaebe6-->
[Biais implicite · Perte quadratique]{.kicker}

<!--en:aa3f1bc5-->
Pourquoi la préférence de norme minimale de `lstsq` a-t-elle permis de généraliser pour $h \gg n$ ? Parce que **la descente de gradient issue de $\mathbf{w}_0 = \mathbf{0}$ trouve automatiquement l'interpolateur de norme minimale**, sans aucun régularisateur explicite :

<!--en:6b37eda1-->
- **Invariance de l'espace des lignes :** chaque pas de gradient est une combinaison linéaire des lignes de $\mathbf{H}$. En partant de $\mathbf{w}_0 = \mathbf{0}$, chaque itéré $\mathbf{w}_t = \mathbf{H}^\top\mathbf{a}_t$ reste orthogonal à $\mathrm{null}(\mathbf{H})$.

<!--en:f32160e9-->
- **Optimalité pythagoricienne :** à la convergence ($\mathbf{H}\mathbf{w}^\star = \mathbf{y}$), $\mathbf{w}^\star = \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$. Tout autre interpolateur $\mathbf{w}^\star + \mathbf{v}$ ($\mathbf{H}\mathbf{v} = \mathbf{0}$) a une norme strictement supérieure $\|\mathbf{w}^\star\|_2^2 + \|\mathbf{v}\|_2^2$.

<!--en:fd37da4b-->
::: {.slide title="Vérification numérique du biais implicite de norme minimale"}

<!--en:8b4ea807-->
[Biais implicite · Vérification]{.kicker}

<!--en:159f438f-->
L'exécution de $2{,}000$ pas de descente de gradient non régularisée sur un système sous-déterminé $20 \times 100$ confirme le rôle de l'initialisation $\mathbf{w}_0$ :

<!--en:bc89d438-->
- **Initialisée en $\mathbf{w}_0 = \mathbf{0}$ :** converge exactement vers la solution de norme minimale $\mathbf{w}^\star$ (`distance to w* = 0.0`, norme inférieure à $1$).

<!--en:e8a032cd-->
- **Initialisée aléatoirement selon $\mathbf{w}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ :** interpole toujours les données (`residual` au niveau de l'erreur d'arrondi), mais conserve sa composante initiale $\mathbf{v}_0 \in \mathrm{null}(\mathbf{H})$ dans le noyau et termine avec une norme de poids plus de $10\times$ supérieure.

<!--en:cf945634-->
::: {.slide title="Biais implicite 2 : direction à marge maximale en classification"}

<!--en:71c999ed-->
[Biais implicite · Classification]{.kicker}

<!--en:5c3129a8-->
Quel est le biais implicite de la descente de gradient en classification linéairement séparable ($y_i \in \{-1, +1\}$) sous perte logistique (d'entropie croisée) $\sum_i \log(1 + e^{-y_i \mathbf{w}^\top\mathbf{x}_i})$ ?

<!--en:04fe0a0e-->
- **La norme diverge, la direction converge :** puisque $\log(1 + e^{-m}) > 0$ pour toute marge finie, $\|\mathbf{w}_t\|_2 \to \infty$, tandis que $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ tourne vers le **séparateur à marge maximale** du SVM à marge rigide (Soudry et al., 2018).

<!--en:29a93567-->
- **Pourquoi les marges continuent de s'améliorer après $100\%$ d'exactitude d'entraînement :** les exemples proches de la frontière ayant les plus petites marges dominent le gradient en $\propto e^{-y_i\mathbf{w}^\top\mathbf{x}_i}$, faisant baisser l'erreur de test longtemps après que l'erreur d'entraînement a atteint $0$.

<!--en:9db6eafb-->
::: {.slide title="Biais temporel : la SGD ajuste la structure propre avant le bruit"}

<!--en:a79ae95a-->
[Arrêt précoce · Dynamique]{.kicker}

<!--en:8444ac05-->
Sur des jeux de données bruités, la descente de gradient présente un ordonnancement temporel frappant (Arpit et al., 2017). En corrompant $20\%$ des $1{,}000$ étiquettes de Fashion-MNIST ($\sim 18\%$ erronées), on suit l'exactitude sur les exemples d'entraînement propres, les exemples mal étiquetés et les images de validation propres :

<!--en:8d9a2fe5-->
- **Époques 1–20 (fenêtre du signal propre) :** des gradients cohérents sur les images propres portent l'exactitude d'entraînement propre au-delà de $80\%$ alors que moins de $20\%$ des étiquettes erronées sont mémorisées ; l'exactitude de validation culmine ici.

<!--en:77032a5d-->
- **Époques 20–200 (phase de mémorisation) :** à mesure que les résidus propres diminuent, la SGD ajuste les étiquettes contradictoires erronées jusqu'à $\sim 100\%$, faisant baisser l'exactitude de validation de plusieurs points.

<!--en:f4790bfe-->
::: {.slide title="L'arrêt précoce et son exception : le grokking"}

<!--en:33b8ba30-->
[Arrêt précoce face au grokking]{.kicker}

<!--en:aecaebc9-->
Interrompre l'entraînement au meilleur point de sauvegarde en validation (par *arrêt précoce*) évite la mémorisation tardive du bruit, bien que certaines tâches algorithmiques avec décroissance des poids puissent manifester le phénomène inverse (*grokking*, Power et al., 2022) :

<!--en:12d0dddf-->
- **L'arrêt précoce comme pénalité ridge implicite :** dans les moindres carrés linéaires, s'arrêter après $t$ pas au taux $\eta$ agit comme une décroissance des poids $\ell_2$ d'intensité $\lambda \approx 1/(\eta t)$.

<!--en:682d8142-->
- **L'exception du grokking (à droite) :** sur l'addition modulaire $(a + b) \bmod 97$ avec décroissance des poids, l'exactitude d'entraînement atteint $100\%$ dès $10^3$ pas tandis que l'exactitude de validation reste au niveau du hasard avant de bondir à $100\%$ vers $10^5$ pas.

<!--en:54ad670e-->
::: {.slide title="Vérification des acquis : capacité, conditionnement et biais implicite"}

<!--en:ffcb46a8-->
[Vérification]{.kicker}

<!--en:aad3af10-->
Vérifier la compréhension des phénomènes modernes de généralisation :

<!--en:7244ade2-->
1. **Arithmétique des étiquettes corrompues :** lorsque $20\%$ de $1{,}000$ étiquettes réparties sur $10$ classes sont retirées uniformément au hasard et que le réseau mémorise $100\%$ du jeu d'entraînement corrompu à l'époque 200, quelle est son exactitude mesurée par rapport aux *vraies* étiquettes d'entraînement non corrompues ?

<!--en:5316a23b-->
2. **Descente de gradient issue d'un point non nul :** pour l'unique équation linéaire $w_1 + 2w_2 = 4$ ($\mathbf{h} = (1, 2)^\top$), vers quel point converge la descente de gradient lorsqu'elle part de $\mathbf{w}_0 = (0, 0)$ par rapport à $\mathbf{w}_0 = (1, 1)$ ?

<!--en:0a9321f8-->
3. **Suppression du pic de double descente :** pourquoi l'ajout d'une pénalité ridge $\ell_2$ en $\lambda\mathbf{I}$ élimine-t-il le pic d'erreur de test au seuil d'interpolation $h = n$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:343e5323-->
1. **$82\%$ d'exactitude sur les vraies étiquettes :** une étiquette retirée au hasard retombe par chance sur la vraie classe $1/10$ du temps, de sorte que $0.20 \times (9/10) = 18\%$ des étiquettes d'entraînement sont réellement fausses et mémorisées.

<!--en:955deb99-->
2. **Projection sur $w_1 + 2w_2 = 4$ :** depuis $(0, 0)$, elle aboutit au point de norme minimale $\mathbf{w}^\star = \frac{4}{5}(1, 2) = (0.8, 1.6)$ (norme $1.79$). Depuis $(1, 1)$, elle progresse suivant $\mathbf{h}$ jusqu'à $(1, 1) + \frac{4 - 3}{5}(1, 2) = (1.2, 1.4)$ (norme $1.84$).

<!--en:6ef97a64-->
3. **Amortissement de $s_{\min}$ :** la régularisation ridge remplace l'inversion des valeurs singulières $1/s_i$ par $s_i / (s_i^2 + n\lambda)$, bornant l'amplification des minuscules valeurs singulières $s_{\min} \approx 0$ en $h = n$.

<!--en:30c7ea67-->
::: {.slide title="Résumé : généralisation en apprentissage profond"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:a9db3c5f-->
- **Capacité et double descente :** la mémorisation d'étiquettes aléatoires rend triviales les bornes VC aveugles aux étiquettes ; l'erreur de test culmine en $h = n$ ($s_{\min}(\mathbf{H}) \approx 0$) et redescend pour $h \gg n$.

<!--en:b350eb56-->
- **Biais implicite spatial :** la descente de gradient issue de $\mathbf{w}_0 = \mathbf{0}$ trouve l'interpolateur de norme $\ell_2$ minimale sous perte quadratique et tourne vers le séparateur SVM à marge maximale sous perte logistique.

<!--en:bfa7a552-->
- **Biais implicite temporel :** la SGD ajuste les étiquettes propres cohérentes en $\sim 20$ époques avant de mémoriser le bruit, faisant agir l'arrêt précoce comme une régularisation ridge en $\lambda \approx 1/(\eta t)$.
