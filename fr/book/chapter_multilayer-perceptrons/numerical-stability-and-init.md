<!--en:619d9ce6-->
# Stabilité numérique et initialisation

<!--en:6b4ccaff-->
Dans la :numref:`sec_mlp-implementation`, l'initialisation de notre MLP à une couche cachée avec des poids tirés selon $\mathcal{N}(0, 0.01^2)$ a entraîné une première époque poussive, avant que le réseau ne se rétablisse et n'atteigne $87\%$ d'exactitude. Que se passe-t-il si nous empilons *dix* couches cachées de largeur $256$ avec cette même initialisation $\mathcal{N}(0, 0.01^2)$ ? Dix époques plus tard, la perte n'a pas bougé de $\log 10 \approx 2.30$ et l'exactitude stagne à $10\%$, soit le niveau d'un tirage aléatoire. À l'inverse, si nous initialisons les poids selon $\mathcal{N}(0, 1)$, les activations et les gradients prennent des valeurs astronomiques, et une seule mise à jour de la SGD projette les poids si loin que la passe avant suivante subit un dépassement de capacité vers `inf` et `NaN`.

<!--en:638f0ea2-->
Comme nous l'avons vu dans la :numref:`sec_backprop`, les activations de la passe avant et les gradients de la passe arrière traversent un produit de $K$ matrices de poids et de pentes à travers un réseau à $K$ couches. À moins que chaque couche ne préserve la variance du signal en maintenant son facteur multiplicatif proche de $1$, les signaux *disparaissent* exponentiellement vers zéro ou *explosent* exponentiellement vers l'infini. Dans cette section, nous quantifions la propagation de la variance couche par couche, établissons les initialisations de *Xavier* et de *He*, les vérifions sur un MLP à 10 couches entraîné sur Fashion-MNIST et démontrons pourquoi les poids initiaux doivent être *aléatoires* afin de briser la symétrie par permutation entre les unités cachées.

<!--en:599549e0-->
## Disparition et explosion du gradient

<!--en:c29aeb4a-->
### Un produit à travers les couches

<!--en:8a30052a-->
Dans un MLP à $K$ couches doté de couches cachées $\mathbf{Z}^{(k)} = \mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)}$ et $\mathbf{H}^{(k)} = \phi(\mathbf{Z}^{(k)})$ de largeur $h$, la récurrence arrière de la :numref:`sec_backprop` propage les gradients d'activation d'une couche vers le bas selon

<!--en:b878e592-->
En déroulant l':eqref:`eq_grad-step` depuis la couche cachée supérieure $K - 1$ jusqu'à la couche $k$, le gradient à la couche $k$ s'exprime comme un produit de $K - 1 - k$ facteurs mêlant matrices et pentes :

<!--en:cdfd896b-->
Pour un seul exemple présentant le vecteur ligne de gradient amont $\mathbf{g}'$ et le vecteur ligne de gradient aval $\mathbf{g}$ à travers une couche de largeur $h$ dont les poids $w_{ij}$ sont tirés de manière i.i.d. de moyenne $0$ et de variance $\tau^2$, chaque coordonnée $g_i = \sum_{j=1}^h w_{ij}\,\phi'(z_j)\,g'_j$ a pour carré moyen (en traitant les poids, les pentes et les gradients amont comme approximativement indépendants à l'initialisation)

<!--en:d2d46673-->
À travers $t$ couches, le carré moyen du gradient est multiplié par $\big(h\,\tau^2\,\mathbb{E}[\phi'(z)^2]\big)^t$. Pour des pré-activations symétriques et une fonction ReLU, $\phi'(z) \in \{0, 1\}$ vaut $1$ la moitié du temps, de sorte que $\mathbb{E}[\phi'(z)^2] = 1/2$ et que le multiplicateur par couche vaut $\frac{1}{2}h\tau^2$. Pour une largeur $h = 256$ :

<!--en:f73d5832-->
- Avec $\tau = 0.01$ : le multiplicateur vaut $256 \times 10^{-4} / 2 = 0.0128$, ce qui après $9$ sauts réduit le carré moyen du gradient d'un facteur $0.0128^9 \approx 10^{-17}$ (**disparition du gradient**).

<!--en:3e2701a1-->
- Avec $\tau = 1$ : le multiplicateur vaut $256 \times 1 / 2 = 128$, ce qui après $9$ sauts amplifie le carré moyen du gradient d'un facteur $128^9 \approx 10^{19}$ (**explosion du gradient**).

<!--en:e8d8a418-->
- Avec des activations sigmoïdes ($\sigma'(z) \leq 1/4$, d'où $\mathbb{E}[\sigma'(z)^2] \leq 1/16$) : même si $h\tau^2 = 1$, chaque couche réduit le carré moyen du gradient d'au moins un facteur $16$ (:cite:`bengio1994learning`).

<!--en:ca9168f5-->
Vérifions directement ces trois prédictions sur un réseau à 10 couches de largeur 256 à l'initialisation à l'aide de `moments` :

<!--en:137fee9b-->
Comparons trois configurations : ReLU avec $\tau = 0.01$ (comme dans la :numref:`sec_mlp-implementation`), ReLU avec $\tau = 1$ et la sigmoïde avec $\tau^2 = 1/256$ (de sorte que $h\tau^2 = 1$, ce qui isole l'atténuation pure due à l'activation).

<!--en:f8e3de8f-->
Sur un axe vertical logarithmique, les trois courbes sont des droites dont les pentes correspondent au multiplicateur analytique de l':eqref:`eq_grad-factor` ($10^{-17}$, $10^{19}$ et $5 \times 10^{-12}$ à la couche 1).

<!--en:0e079cbe-->
## Initialisation des paramètres

<!--en:5c833bd7-->
### Initialisation de Xavier

<!--en:77cbf842-->
Comment choisir la variance initiale des poids $\tau^2$ pour que le multiplicateur de chaque couche soit égal à $1$ ? Considérons une couche linéaire $o_j = \sum_{i=1}^{n_{\textrm{in}}} x_i w_{ij}$ comportant $n_{\textrm{in}}$ entrées (le nombre d'entrées de la couche, ou *fan-in*) et $n_{\textrm{out}}$ sorties (son nombre de sorties, ou *fan-out*), où les poids $w_{ij}$ sont i.i.d. de moyenne $0$ et de variance $\tau^2$, et où les entrées $x_i$ sont non corrélées, de moyenne $0$ et de variance $\gamma^2$. Lors de la passe avant, $\mathbb{E}[o_j] = 0$ et

<!--en:e5af2726-->
Préserver la variance de la passe avant à travers la couche impose $n_{\textrm{in}}\tau^2 = 1$. D'après l':eqref:`eq_grad-factor` avec une pente unitaire, préserver la variance du gradient lors de la passe arrière impose $n_{\textrm{out}}\tau^2 = 1$. Lorsque $n_{\textrm{in}} \neq n_{\textrm{out}}$, l'*initialisation de Xavier* (ou *initialisation de Glorot*, :cite:`Glorot.Bengio.2010`) prend la moyenne des deux dimensions d'entrée et de sortie :

<!--en:ef2affa7-->
en tirant les poids soit selon $\mathcal{N}\!\left(0, \frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}\right)$, soit selon la loi uniforme de même variance sur l'intervalle $U\!\left(-\sqrt{\frac{6}{n_{\textrm{in}} + n_{\textrm{out}}}},\, \sqrt{\frac{6}{n_{\textrm{in}} + n_{\textrm{out}}}}\right)$. L'initialisation de Xavier constitue le choix standard pour les couches linéaires ainsi que pour les activations centrées en zéro et de pente unitaire à l'origine, telles que $\tanh$.

<!--en:f236de38-->
### Initialisation de He

<!--en:14da1bfc-->
Pour les couches ReLU, l'annulation de la moitié négative d'une pré-activation $z$ symétrique et de moyenne nulle divise son carré moyen par deux : $\mathbb{E}[\mathrm{ReLU}(z)^2] = \frac{1}{2}\mathbb{E}[z^2]$. Comme la relation $\mathbb{E}[o_j^2] = n_{\textrm{in}}\tau^2\,\mathbb{E}[x_i^2]$ reste vérifiée pour des poids indépendants de moyenne nulle même lorsque les entrées $x_i = \mathrm{ReLU}(z_i)$ ont une moyenne strictement positive, le carré moyen des activations $v^{(k)} = \mathbb{E}[(h_i^{(k)})^2]$ évolue à travers une couche ReLU selon

<!--en:bd4df883-->
Maintenir $v^{(k)} = v^{(k-1)}$ constant en profondeur exige donc de doubler la variance :

<!--en:edd302ce-->
Il s'agit de l'*initialisation de He* (ou *initialisation de Kaiming*, :cite:`He.Zhang.Ren.ea.2015`), le choix par défaut pour les réseaux ReLU (remarquez que les couches standard des frameworks utilisent souvent par défaut $1/(3n_{\textrm{in}})$, $1/n_{\textrm{in}}$ ou Xavier, à moins que l'initialisation de He ne soit demandée explicitement).

<!--en:982ea333-->
### Activations, gradients et entraînement en profondeur

<!--en:9c31edf9-->
Comparons tout d'abord $\mathcal{N}(0, 0.01^2)$, Xavier ($\tau^2 = 1/256$) et He ($\tau^2 = 2/256$) sur notre sonde ReLU synthétique à 10 couches `moments(*relu, ...)` :

<!--en:17810156-->
Remarquez comment $\mathcal{N}(0, 0.01^2)$ écrase les activations de la couche 10 jusqu'à $\sim 10^{-19}$ et comment Xavier réduit de moitié le carré moyen des activations à chaque couche ReLU ($\sim 2^{-10} \approx 10^{-3}$ à la couche 10), tandis que l'initialisation de He maintient à la fois les activations et les gradients au voisinage de $O(1)$. Pour observer comment cette propagation de la variance gouverne l'entraînement réel, nous définissons à présent un classifieur ReLU à 10 couches cachées `DeepMLP`, paramétré par une règle d'écart-type par couche `std(n_in, n_out)` :

<!--en:679f4878-->
Les trois exécutions partagent exactement la même architecture et les mêmes hyperparamètres, en ne faisant varier que `std(n_in, n_out)`. Comparons leurs courbes d'entraînement et leurs exactitudes finales de validation.

<!--en:afdfdcfb-->
Observez à quel point les courbes d'entraînement sur 10 époques suivent fidèlement notre analyse de variance :

<!--en:2eb8e19b-->
- Sous $\mathcal{N}(0, 0.01^2)$, les activations de la couche 10 ($\sim 10^{-19}$) et les gradients de la couche 1 ($\sim 10^{-17}$) disparaissent complètement, laissant la perte d'entraînement figée à $\log 10 \approx 2.30$ et l'exactitude de validation à $10\%$.

<!--en:d6e96f7a-->
- Sous Xavier, la perte d'un facteur $2$ par couche ReLU atténue les signaux de $2^{-10} \approx 10^{-3}$, ce qui ralentit la première époque avant que l'entraînement ne se rétablisse au-dessus de $80\%$ d'exactitude.

<!--en:77545992-->
- Sous l'initialisation de He, les activations comme les gradients restent d'ordre $1$ à travers les 10 couches et la perte d'entraînement diminue régulièrement dès la toute première époque.

<!--en:54c68d86-->
L'initialisation ne suffit toutefois pas à résoudre à elle seule la question de la profondeur. L'argument de variance ne décrit le réseau qu'au pas $0$ : une fois que la SGD a déplacé les poids, plus rien ne maintient le facteur par couche de l':eqref:`eq_grad-factor` au voisinage de $1$. Les réseaux comptant des dizaines ou des centaines de couches s'appuient donc sur des mécanismes qui agissent tout au long de l'entraînement. Les couches de normalisation (:numref:`sec_batch_norm`) remettent les activations à l'échelle à chaque pas, les connexions résiduelles (:numref:`sec_resnet`) offrent aux signaux et aux gradients un chemin contournant chaque couche et l'écrêtage du gradient (:numref:`sec_rnn`) plafonne les explosions occasionnelles du gradient. Une bonne initialisation permet de lancer l'entraînement ; ces mécanismes maintiennent ensuite les signaux à la bonne échelle.

<!--en:e65a6e87-->
## Symétrie entre unités cachées

<!--en:44ae8e55-->
Pourquoi les poids initiaux doivent-ils être *aléatoires* plutôt que de fixer chaque élément de $\mathbf{W}^{(1)}$ à la constante déterministe $c = \sqrt{2 / n_{\textrm{in}}}$ ? Parce que les unités cachées au sein d'une même couche sont symétriques par permutation : si toutes les colonnes de $\mathbf{W}^{(1)}$ sont initialement identiques (et que toutes les lignes de $\mathbf{W}^{(2)}$ le sont aussi), alors chaque unité cachée calcule la même activation lors de la passe avant, reçoit le même gradient lors de la passe arrière et effectue indéfiniment le même pas de mise à jour par SGD, réduisant ainsi une couche de 256 unités à un seul neurone effectif. Vérifions sur une couche de 16 unités que des poids constants mis à l'échelle de He produisent des colonnes de gradient identiques (différence de `0.00` entre les unités), tandis que des poids aléatoires mis à l'échelle de He confèrent à chaque unité une direction de gradient distincte :

<!--en:30ac03ff-->
## Résumé

<!--en:a3dd97c5-->
À travers un MLP à $K$ couches de largeur $h$ et de variance initiale des poids $\tau^2$, chaque couche multiplie les carrés moyens des activations et des gradients par environ $h\tau^2\,\mathbb{E}[\phi'(z)^2]$, provoquant une disparition ou une explosion exponentielle des signaux avec la profondeur à moins que ce facteur ne demeure proche de $1$. L'initialisation de Xavier fixe $\tau^2 = 2/(n_{\textrm{in}} + n_{\textrm{out}})$ afin d'équilibrer les variances avant et arrière dans les couches linéaires et $\tanh$, tandis que l'initialisation de He double la variance à $\tau^2 = 2/n_{\textrm{in}}$ pour compenser l'annulation de la demi-droite négative par ReLU, permettant aux empilements ReLU profonds de s'entraîner proprement dès la première époque. Comme les unités cachées d'une couche sont symétriques par permutation, les poids doivent en outre être tirés aléatoirement et indépendamment plutôt que fixés à une constante ; sinon, chaque unité reçoit des gradients et des mises à jour identiques tout au long de l'entraînement. Au-delà du pas $0$, les architectures plus profondes associent une initialisation préservant la variance à des couches de normalisation et à des connexions résiduelles afin de maintenir les signaux bien calibrés à mesure que les poids évoluent.

<!--en:2294243a-->
## Exercices

<!--en:48c5c491-->
1. **Bornes en norme spectrale.** Pour un seul exemple, écrit sous forme de vecteur colonne, le pas de l':eqref:`eq_grad-step` multiplie le gradient $\mathbf{g}'$ situé au-dessus de la couche $k$ par la matrice $\mathbf{M}^{(k)} = \mathbf{W}^{(k)} \operatorname{diag}\bigl(\phi'(\mathbf{z}^{(k)})\bigr)$, où $\operatorname{diag}(\cdot)$ place les éléments d'un vecteur sur la diagonale d'une matrice nulle partout ailleurs, de sorte que le gradient dans l':eqref:`eq_grad-product` est le produit de $K - 1 - k$ matrices de ce type multiplié par le gradient au sommet. La norme spectrale (la plus grande valeur singulière) est sous-multiplicative : $\|\mathbf{A}\mathbf{B}\|_2 \le \|\mathbf{A}\|_2 \|\mathbf{B}\|_2$.
    1. Démontrez la sous-multiplicativité à partir de la définition $\|\mathbf{A}\|_2 = \max_{\mathbf{x} \neq 0} \|\mathbf{A}\mathbf{x}\| / \|\mathbf{x}\|$.
    1. Utilisez-la pour majorer la norme du gradient en fonction des normes $\|\mathbf{M}^{(k)}\|_2$ des facteurs. Quelle condition sur ces normes empêche la borne de croître géométriquement avec la profondeur ?
    1. Cette borne n'est qu'un majorant. Expliquez pourquoi la condition de la question précédente exclut l'explosion du gradient mais pas sa disparition, et donnez deux matrices $2 \times 2$ qui vérifient cette condition avec égalité mais dont le produit a une norme spectrale strictement inférieure à un.

<!--en:4e3099cf-->
1. **Autres symétries.** La permutation des unités cachées n'est pas la seule modification des paramètres qui laisse inchangée la fonction calculée par un MLP. Considérez un MLP à une couche cachée dans lequel l'unité cachée $j$ possède des poids entrants $\mathbf{w}_j$, un biais $b_j$ et des poids sortants $\mathbf{v}_j$.
    1. Démontrez que $\textrm{ReLU}(\alpha z) = \alpha\, \textrm{ReLU}(z)$ pour $\alpha > 0$. Utilisez cette identité pour montrer que remplacer $(\mathbf{w}_j, b_j, \mathbf{v}_j)$ par $(\alpha \mathbf{w}_j, \alpha b_j, \mathbf{v}_j / \alpha)$ laisse inchangée la fonction d'un réseau ReLU.
    1. Trouvez une transformation des paramètres d'une seule unité cachée qui laisse inchangée la fonction d'un réseau $\tanh$.
    1. Des unités cachées identiques constituent un point fixe de la permutation, et la descente de gradient initialisée en ce point fixe y demeure. Déterminez les paramètres d'une unité que la transformation de la question précédente laisse invariants. Montrez ensuite que si tous les poids et biais d'un réseau $\tanh$ sont initialisés à zéro, la descente de gradient ne modifie que le biais de sortie à chaque pas.

    *Adapté de Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), exercice 3.5, exercice 4.3 et exercice 7.15.*

<!--en:baee39dd-->
1. **Dimension d'entrée seule ou moyenne des dimensions.** Selon :citet:`He.Zhang.Ren.ea.2015`, considérez un réseau linéaire à $K$ couches dans lequel la couche $k$ transforme $n_{k-1}$ entrées en $n_k$ sorties et tire ses poids avec une variance $\tau_k^2$. D'après le calcul de la :numref:`subsec_xavier`, la couche $k$ multiplie la variance du signal avant par $n_{k-1}\tau_k^2$ et celle du signal arrière par $n_k\tau_k^2$.
    1. Posez $\tau_k^2 = 1/n_{k-1}$ dans chaque couche. Montrez que la variance avant est préservée et que la variance arrière varie du facteur global $n_K / n_0$ quelle que soit la profondeur.
    1. Supposons que les largeurs alternent selon $100, 400, 100, 400, \ldots$, et utilisez l'initialisation de Xavier dans chaque couche. Calculez le facteur par lequel une paire de couches $100 \to 400 \to 100$ multiplie la variance avant, ainsi que le facteur obtenu après 50 paires de ce type.
    1. Laquelle des deux règles maintient les deux variances à un facteur indépendant de la profondeur de leurs valeurs initiales pour toute suite de largeurs ?

<!--en:6086de9e-->
1. **Variance sous ReLU.** ● L'établissement présenté dans la :numref:`subsec_he_init` suit le carré moyen $\mathbb{E}[\textrm{ReLU}(z)^2]$ plutôt que la variance, car la pré-activation de la couche suivante $o = \sum_i x_i w_i$, avec des entrées $x_i = \textrm{ReLU}(z_i)$ et des poids indépendants de moyenne nulle, vérifie $\textrm{Var}[o] = n_\textrm{in}\tau^2 \mathbb{E}[x_i^2]$ quelle que soit la moyenne de $x_i$.
    1. Pour $z \sim \mathcal{N}(0, \nu^2)$, calculez $\mathbb{E}[\textrm{ReLU}(z)]$ et $\textrm{Var}[\textrm{ReLU}(z)]$, puis montrez que la variance vaut $\left(\tfrac{1}{2} - \tfrac{1}{2\pi}\right)\nu^2$ plutôt que $\tfrac{1}{2}\nu^2$.
    1. Un raccourci tentant consiste à substituer $\textrm{Var}[x_i]$ à $\mathbb{E}[x_i^2]$ dans le calcul de Xavier. Montrez que ce raccourci prescrit $\tau^2 = 2 / \bigl(n_\textrm{in}(1 - 1/\pi)\bigr)$ au lieu de $2/n_\textrm{in}$. Calculez le facteur par lequel chaque couche ReLU ainsi initialisée multiplie réellement le carré moyen, ainsi que le facteur total sur cinquante couches.

<!--en:88cff96b-->
1. [code] **Réseaux tanh.** ● Répétez la mesure de la :numref:`subsec_variance_propagation` en remplaçant ReLU par $\tanh$, avec l'initialisation de Xavier et cinquante couches. Une couche associe alors au carré moyen $m$ de son entrée la valeur $m' = \mathbb{E}[\tanh(z)^2]$, où $z$ suit approximativement la loi $\mathcal{N}(0, m)$.
    1. Utilisez l'approximation $\tanh(z)^2 \approx z^2 - \tfrac{2}{3}z^4$ pour $z$ petit afin de montrer que $m' \approx m - 2m^2$. Sur un grand nombre de couches, le carré moyen reste-t-il constant, décroît-il géométriquement ou décroît-il plus lentement ? Montrez que le carré moyen à la couche $k$ vaut environ $1/(2k)$ pour $k$ grand.
    1. Vérifiez cette prédiction en traçant le carré moyen mesuré en fonction de l'indice de couche sur des axes logarithmiques. Qu'advient-il du gradient ?

<!--en:8491e425-->
[Discussions](https://d2l.discourse.group/t/103)

<!--en:8a1e9085-->
[Discussions](https://d2l.discourse.group/t/104)

<!--en:343f3bc1-->
[Discussions](https://d2l.discourse.group/t/235)

<!--en:cf9d931e-->
[Discussions](https://d2l.discourse.group/t/17986)

<!--en:1e42f171-->
Stabilité numérique et initialisation préservant la variance<br>**produits évanescents et explosifs · mise à l'échelle de la variance par couche · initialisations de Xavier et de He · brisure de symétrie**

<!--en:36794125-->
::: {.slide title="Pourquoi un MLP à 10 couches échoue avec N(0, 0,01²) ou N(0, 1)"}

<!--en:c58ff381-->
[Le goulot d'étranglement de la profondeur]{.kicker}

<!--en:34852d63-->
- **Trop petit ($\mathcal{N}(0, 0.01^2)$) :** sur $9$ sauts cachés de largeur $h = 256$, les carrés moyens du gradient sont réduits d'un facteur $10^{-17}$, laissant la perte figée à $\log 10 \approx 2.30$ ($10\%$ par tirage aléatoire).

<!--en:7f9873eb-->
- **Trop grand ($\mathcal{N}(0, 1)$) :** sur $9$ sauts, les carrés moyens du gradient explosent d'un facteur $10^{19}$ ; des empilements plus profonds dépassent la capacité de `float32` au-delà de $3.4 \times 10^{38}$ vers `inf`/`NaN` dès le pas $1$.

<!--en:6afdc5ed-->
- **Principe de préservation de la variance :** les activations de la passe avant comme les gradients de la passe arrière doivent conserver une variance en $O(1)$ à travers chaque couche dès le pas $0$.

<!--en:63fbf695-->
::: {.slide title="Le gradient rétropropagé est un produit de matrices de couches"}

<!--en:afa11a40-->
[Produits évanescents et explosifs]{.kicker}

<!--en:28b55daf-->
- **Produit matriciel en profondeur :** le déroulement de la couche $K-1$ jusqu'à la couche $k$ multiplie $t = K - 1 - k$ opérateurs matrice-pente $\odot\,\phi'(\mathbf{Z}^{(l)})\mathbf{W}^{(l)\top}$.

<!--en:94c763b1-->
- **Sensibilité exponentielle :** même une dérive de $10\%$ par couche se cumule sur $50$ couches pour atteindre $0.9^{50} \approx 0.005$ (disparition) ou $1.1^{50} \approx 117$ (explosion).

<!--en:0a6509db-->
::: {.slide title="Multiplicateur de variance du gradient par couche : hτ²𝔼[φ′(z)²]"}

<!--en:e56c9270-->
[Mise à l'échelle analytique de la variance]{.kicker}

<!--en:7fd2d082-->
- **ReLU ($\mathbb{E}[\phi'(z)^2] = 1/2$) :** pour $h = 256$, $\tau = 0.01$ multiplie la variance par $0.0128\times$ par couche ($10^{-17}$ après $9$ sauts), tandis que $\tau = 1$ la multiplie par $128\times$ ($10^{19}$ après $9$ sauts).

<!--en:220b0a96-->
- **Sigmoïde ($\mathbb{E}[\sigma'(z)^2] \le 1/16$) :** même avec $h\tau^2 = 1$, la variance diminue d'au moins un facteur $16\times$ par couche ($\le 1.5 \times 10^{-11}$ après $9$ sauts).

<!--en:c5fffff4-->
::: {.slide title="Vérification empirique sur 10 couches"}

<!--en:94c7300a-->
[Mesure de la disparition et de l'explosion du gradient]{.kicker}

<!--en:af5e246f-->
- **Configuration :** carrés moyens des activations et des gradients d'un réseau à 10 couches de largeur 256 à l'initialisation, pour les trois régimes étudiés.

<!--en:4a136dca-->
- **Droites exponentielles exactes en échelle logarithmique :** chaque couche multiplie le carré moyen par un facteur constant, produisant des droites sur un graphique semi-logarithmique.

<!--en:f3871358-->
- **Valeurs prédites et mesurées à la couche 1 :**
  - ReLU, $\tau = 0.01$ : $\sim 10^{-17}$ (évanoui)
  - ReLU, $\tau = 1$ : $\sim 10^{19}$ (explosé)
  - Sigmoïde, $\tau = 1/16$ : $\sim 5 \times 10^{-12}$

<!--en:edaf5129-->
::: {.slide title="Pourquoi la sigmoïde s'évanouit même avec des poids mis à l'échelle"}

<!--en:9c46fa1f-->
[Mécanismes de disparition et d'explosion]{.kicker}

<!--en:81af88af-->
- **Le paradoxe Catch-22 de la sigmoïde :** comme $\sigma'(z) \le 1/4$, poser $h\tau^2 = 1$ divise la variance du gradient par un facteur $\ge 16$ à chaque couche, et augmenter les poids ($h\tau^2 \ge 16$) pousse les pré-activations $z$ dans les queues saturées ($|z| \gg 3$) où $\sigma'(z) \to 0$ encore plus vite.

<!--en:5ba738db-->
- **L'explosion du gradient ruine le conditionnement du pas :** lorsque les gradients de la couche 1 sont $10^9\times$ plus grands que ceux de la couche 10, aucun taux d'apprentissage unique $\eta$ ne peut entraîner les deux couches simultanément.

<!--en:0cc72979-->
::: {.slide title="Équilibre des variances avant et arrière : initialisation de Xavier"}

<!--en:76c01ec8-->
[Initialisation de Xavier (Glorot)]{.kicker}

<!--en:2aecfc5e-->
- **Double critère de préservation :** la préservation de la variance avant impose $n_{\textrm{in}}\tau^2 = 1$ ; la préservation du gradient arrière impose $n_{\textrm{out}}\tau^2 = 1$.

<!--en:2cbfd82c-->
- **Compromis de Xavier (Glorot et Bengio, 2010) :** prendre la moyenne des dimensions d'entrée et de sortie $\frac{1}{2}(n_{\textrm{in}} + n_{\textrm{out}})\tau^2 = 1 \implies \tau^2 = \frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}$.

<!--en:ef375c98-->
::: {.slide title="Initialisation de He (Kaiming) pour les réseaux ReLU"}

<!--en:c732d6f8-->
[Initialisation de He]{.kicker}

<!--en:75161159-->
- **ReLU divise par deux le moment d'ordre deux :** l'annulation de la moitié négative d'une pré-activation $z$ symétrique et centrée donne $\mathbb{E}[\mathrm{ReLU}(z)^2] = \frac{1}{2}\mathbb{E}[z^2]$.

<!--en:c6f37b02-->
- **Règle de He / Kaiming (He et al., 2015) :** doubler la variance des poids à $\tau^2 = 2 / n_{\textrm{in}}$ afin que $\frac{1}{2}n_{\textrm{in}}\tau^2 = 1$ soit vérifié à travers des empilements ReLU arbitrairement profonds.

<!--en:822722b9-->
::: {.slide title="Variance d'activation mesurée à travers 10 couches ReLU"}

<!--en:df02c2d8-->
[Xavier face à He en profondeur]{.kicker}

<!--en:607b82f1-->
- **Configuration :** 10 couches ReLU de largeur $h = 256$ sous trois initialisations ; Xavier et He diffèrent d'un facteur 2 par couche.

<!--en:178ca3f1-->
- **$\mathcal{N}(0, 0.01^2)$ :** s'effondre à $\sim 10^{-19}$ dès la couche 10.

<!--en:3c42d7f9-->
- **Xavier ($\tau^2 = 1/h$) :** perd un facteur $1/2$ à chaque couche ReLU, décroissant de $2^{-10} \approx 10^{-3}$ sur 10 couches.

<!--en:998fed5d-->
- **He ($\tau^2 = 2/h$) :** maintient les carrés moyens des activations comme ceux des gradients rétropropagés proches de $1$, à un facteur d'environ $2$ près, sur l'ensemble des 10 couches.

<!--en:b2b0a80f-->
::: {.slide title="Construire un DeepMLP paramétré à 10 couches"}

<!--en:58b892f1-->
[Construction d'un réseau profond]{.kicker}

<!--en:396523d9-->
Pour tester comment l'échelle initiale des poids détermine la capacité d'entraînement, `DeepMLP(std, lr, depth=10, width=256)` empile $10$ couches cachées ReLU ($784 \to 256 \times 10 \to 10$) et initialise les poids de chaque couche avec l'écart-type `std(n_in, n_out)` :

<!--en:0c33c1bf-->
::: {.slide title="Entraîner un MLP à 10 couches sur Fashion-MNIST"}

<!--en:e1f62e58-->
[Impact sur l'entraînement réel]{.kicker}

<!--en:ff060616-->
- **Configuration :** un `DeepMLP` ReLU à 10 couches cachées ($784 \to 256 \times 10 \to 10$), entraîné pendant 10 époques sur Fashion-MNIST avec $\eta = 0.05$.

<!--en:a37fd9a7-->
- **$\mathcal{N}(0, 0.01^2)$ :** totalement impossible à entraîner ; la perte reste plate à $\log 10 \approx 2.30$ ($10\%$ d'exactitude).

<!--en:e075bf74-->
- **Xavier :** démarre lentement à l'époque 1 (en raison de l'atténuation du signal en $2^{-10}$) avant de remonter au-dessus de $80\%$ d'exactitude.

<!--en:da1becf4-->
- **Initialisation de He :** fait chuter rapidement la perte d'entraînement dès l'époque 1 et atteint proprement $85$ à $87\%$ d'exactitude en validation.

<!--en:9cec53a9-->
::: {.slide title="Attention : les initialiseurs par défaut des frameworks sont rarement He" only="pytorch"}

<!--en:81d0cf5f-->
[Piège des valeurs par défaut des frameworks]{.kicker}

<!--en:0b5ea8d0-->
Les couches linéaires standard des frameworks n'utilisent *pas* l'initialisation de He par défaut : conserver les réglages par défaut dans un empilement ReLU profond sans normalisation entraîne une atténuation progressive du signal :

<!--en:70fe5b9b-->
| Couche du framework | Loi intégrée par défaut | Variance des poids $\tau^2$ | Multiplicateur ReLU $\frac{1}{2}h\tau^2$ ($h = 256$) |

<!--en:d41ca2ae-->
| **PyTorch** `nn.Linear` | $U(-1/\sqrt{n_{\textrm{in}}}, 1/\sqrt{n_{\textrm{in}}})$ | $\frac{1}{3 n_{\textrm{in}}}$ | $\frac{1}{6} \approx 0.167$ par couche |

<!--en:a176ba22-->
| **He normale explicite** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **$1.000$ par couche** |

<!--en:af974185-->
::: {.slide title="Attention : les initialiseurs par défaut des frameworks sont rarement He" only="tensorflow"}

<!--en:81d0cf5f-2-->
[Piège des valeurs par défaut des frameworks]{.kicker}

<!--en:0b5ea8d0-2-->
Les couches linéaires standard des frameworks n'utilisent *pas* l'initialisation de He par défaut : conserver les réglages par défaut dans un empilement ReLU profond sans normalisation entraîne une atténuation progressive du signal :

<!--en:70fe5b9b-2-->
| Couche du framework | Loi intégrée par défaut | Variance des poids $\tau^2$ | Multiplicateur ReLU $\frac{1}{2}h\tau^2$ ($h = 256$) |

<!--en:99c8d8d8-->
| **TensorFlow** `Dense` | Glorot uniforme ($n_{\textrm{in}} = n_{\textrm{out}} = h$) | $\frac{1}{n_{\textrm{in}}}$ | $\frac{1}{2} = 0.500$ par couche |

<!--en:a176ba22-2-->
| **He normale explicite** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **$1.000$ par couche** |

<!--en:d45ea19f-->
::: {.slide title="Attention : les initialiseurs par défaut des frameworks sont rarement He" only="jax"}

<!--en:81d0cf5f-3-->
[Piège des valeurs par défaut des frameworks]{.kicker}

<!--en:0b5ea8d0-3-->
Les couches linéaires standard des frameworks n'utilisent *pas* l'initialisation de He par défaut : conserver les réglages par défaut dans un empilement ReLU profond sans normalisation entraîne une atténuation progressive du signal :

<!--en:70fe5b9b-3-->
| Couche du framework | Loi intégrée par défaut | Variance des poids $\tau^2$ | Multiplicateur ReLU $\frac{1}{2}h\tau^2$ ($h = 256$) |

<!--en:395606e2-->
| **JAX / Flax** `nnx.Linear` | LeCun normale $\mathcal{N}(0, 1/n_{\textrm{in}})$ | $\frac{1}{n_{\textrm{in}}}$ | $\frac{1}{2} = 0.500$ par couche |

<!--en:a176ba22-3-->
| **He normale explicite** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **$1.000$ par couche** |

<!--en:7188d439-->
::: {.slide title="Attention : les initialiseurs par défaut des frameworks sont rarement He" only="mxnet"}

<!--en:81d0cf5f-4-->
[Piège des valeurs par défaut des frameworks]{.kicker}

<!--en:0b5ea8d0-4-->
Les couches linéaires standard des frameworks n'utilisent *pas* l'initialisation de He par défaut : conserver les réglages par défaut dans un empilement ReLU profond sans normalisation entraîne une atténuation progressive du signal :

<!--en:70fe5b9b-4-->
| Couche du framework | Loi intégrée par défaut | Variance des poids $\tau^2$ | Multiplicateur ReLU $\frac{1}{2}h\tau^2$ ($h = 256$) |

<!--en:5f412ff8-->
| **MXNet** `nn.Dense` | Uniforme $U(-0.07, 0.07)$ | $\frac{0.07^2}{3} \approx 0.00163$ | $\approx 0.209$ par couche |

<!--en:a176ba22-4-->
| **He normale explicite** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **$1.000$ par couche** |

<!--en:51a32fc7-->
::: {.slide title="Brisure de symétrie : pourquoi les poids ne peuvent pas être constants"}

<!--en:2eb43f08-->
[Symétrie par permutation]{.kicker}

<!--en:68a045b5-->
Pourquoi ne pas initialiser de manière déterministe chaque élément de $\mathbf{W}^{(1)}$ à la constante $c = \sqrt{2/n_{\textrm{in}}}$, qui possède pourtant exactement le carré moyen de He $c^2 = 2/n_{\textrm{in}}$ ?

<!--en:05f80feb-->
- **Invariance par permutation :** la sortie d'un MLP reste inchangée lorsqu'on permute les colonnes de $\mathbf{W}^{(1)}$ ainsi que les lignes correspondantes de $\mathbf{W}^{(2)}$.

<!--en:cdd4e784-->
- **Point fixe déterministe de la SGD :** si toutes les colonnes de $\mathbf{W}^{(1)}$ partent identiques ($c$) et toutes les lignes de $\mathbf{W}^{(2)}$ partent identiques ($c_{\textrm{out}}$), chaque unité cachée reçoit le même gradient (différence de `0.00` ci-dessus) et demeure identique indéfiniment, réduisant la largeur $h$ à $1$ seule unité effective.

<!--en:e0e6ac62-->
::: {.slide title="Ce que l'initialisation seule ne peut pas corriger pendant l'entraînement"}

<!--en:62517a61-->
[Limites de l'initialisation]{.kicker}

<!--en:afea9464-->
- **Dérive des corrélations après le pas 1 :** $\mathrm{Var}[o_j] = n_{\textrm{in}}\tau^2\gamma^2$ suppose des poids et des entrées indépendants au pas $0$ ; une fois que la SGD met à jour $\mathbf{W}^{(k)}$, les gains des couches peuvent dériver loin de $1$.

<!--en:5864a9b8-->
- **Symétrie de remise à l'échelle de ReLU :** comme $\mathrm{ReLU}(\alpha z) = \alpha\,\mathrm{ReLU}(z)$ pour $\alpha > 0$, multiplier les poids entrants par $\alpha$ et les poids sortants par $1/\alpha$ préserve la fonction tout en déformant les normes des gradients.

<!--en:720b02ec-->
- **Stabilisateurs architecturaux profonds ($K \ge 50$) :** associer l'initialisation de He ou de Xavier à **BatchNorm / LayerNorm** et aux **connexions résiduelles de saut**.

<!--en:d3f14a32-->
::: {.slide title="Vérification des acquis : échelles d'initialisation et symétrie"}

<!--en:ffcb46a8-->
[Vérification]{.kicker}

<!--en:603c9650-->
Questions de synthèse sur la propagation de la variance et la brisure de symétrie :

<!--en:8f97d295-->
1. **Calcul de l'échelle de He :** pour la première couche d'un MLP ReLU sur Fashion-MNIST ($n_{\textrm{in}} = 784 \to n_{\textrm{out}} = 256$), quel écart-type des poids $\tau$ les règles de Xavier et de He prescrivent-elles ?

<!--en:0979bfea-->
2. **Initialisation pour ReLU à fuite :** soit une couche cachée utilisant une activation ReLU à fuite $\phi(z) = \max(z, \alpha z)$ avec $\alpha = 0.1$. Pour une variable $z$ symétrique et centrée, que vaut $\mathbb{E}[\phi'(z)^2]$, et quelle variance des poids $\tau^2$ préserve le carré moyen ?

<!--en:b0dab5ba-->
3. **Brisure de symétrie par les biais :** si tous les poids partent de zéro ($\mathbf{W}^{(1)} = \mathbf{0}, \mathbf{W}^{(2)} = \mathbf{0}$), initialiser $\mathbf{b}^{(1)}$ avec des nombres aléatoires distincts brise-t-il la symétrie entre unités cachées dès le pas 1 ?

<!--en:557b98b6-->
**Réponses :**

<!--en:9e4a8204-->
1. **Écart-type $\tau$ de la première couche :** Xavier donne $\tau = \sqrt{2/(784 + 256)} = \sqrt{2/1040} \approx 0.0439$ ; He donne $\tau = \sqrt{2/784} = 1/19.8 \approx 0.0505$ ($5\times$ plus grand que $0.01$).

<!--en:5ea0a7f4-->
2. **ReLU à fuite :** $\phi'(z)^2 = 1$ pour $z > 0$ (probabilité $1/2$) et $\alpha^2$ pour $z < 0$ (probabilité $1/2$), d'où $\mathbb{E}[\phi'(z)^2] = \frac{1 + \alpha^2}{2}$ et $\tau^2 = \frac{2}{(1 + \alpha^2)n_{\textrm{in}}}$.

<!--en:3e6d2b8c-->
3. **Poids nuls :** si $\mathbf{W}^{(2)} = \mathbf{0}$, alors $\partial L / \partial \mathbf{H} = (\partial L / \partial \mathbf{O})\mathbf{W}^{(2)\top} = \mathbf{0}$, de sorte que $\partial L / \partial \mathbf{W}^{(1)} = \mathbf{0}$ pour *toutes* les unités cachées au pas 1 quel que soit $\mathbf{b}^{(1)}$. Des poids aléatoires sont indispensables.

<!--en:236a66ff-->
::: {.slide title="Résumé : stabilité numérique et initialisation"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:07434fe5-->
| Initialisation / régime | Variance des poids $\tau^2$ | Multiplicateur par couche ($\text{ReLU}$) | Facteur d'échelle sur 10 couches | Rôle et comportement en apprentissage profond |

<!--en:13dee1ec-->
| **Petite variance fixe $\mathcal{N}(0, 0.01^2)$** | $10^{-4}$ | $\frac{1}{2}h(10^{-4}) = 0.0128$ | $\sim 10^{-17}$ (s'évanouit) | Fige les premières couches ; un MLP à 10 couches reste bloqué à $\log 10$ |

<!--en:ecd409c2-->
| **Grande variance fixe $\mathcal{N}(0, 1)$** | $1$ | $\frac{1}{2}h(1) = 128$ | $\sim 10^{19}$ (explose) | Provoque un dépassement `float32` vers `inf`/`NaN` ou déstabilise la SGD |

<!--en:a5df54e8-->
| **Sigmoïde ($\sigma(z)$)** | $1/n_{\textrm{in}}$ | $\mathbb{E}[\sigma'(z)^2] \le 1/16$ | $\le 16^{-9} \approx 10^{-11}$ | Pente $\le 1/4$ et saturation des queues entraînant la disparition du gradient |

<!--en:334271e3-->
| **Xavier / Glorot** | $\frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}$ | $\frac{1}{2}$ (sur ReLU) ; $1$ (sur $\tanh$) | $2^{-10} \approx 10^{-3}$ (sur ReLU) | Standard pour les couches linéaires, $\tanh$ et les projections d'attention |

<!--en:f10688e3-->
| **He / Kaiming** | $\frac{2}{n_{\textrm{in}}}$ | $\frac{1}{2}n_{\textrm{in}}\bigl(\frac{2}{n_{\textrm{in}}}\bigr) = 1$ | $\approx 1.0$ sur toutes les couches | Standard pour les réseaux ReLU/GELU ; s'entraîne immédiatement en profondeur |

<!--en:9e2c6d60-->
| **Poids constants ($w_{ij} = c$)** | $c^2 = 2/n_{\textrm{in}}$ | Préserve la norme, rang $1$ | Toutes les colonnes identiques | Ne brise pas la symétrie par permutation ; $h$ unités agissent comme $1$ |
