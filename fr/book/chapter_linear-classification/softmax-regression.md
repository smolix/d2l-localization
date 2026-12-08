<!--en:135a254d-->
# Régression softmax

<!--en:b3568888-->
La régression est l'outil auquel nous recourons lorsqu'il s'agit de répondre à des questions du type *combien ?*. De nombreux problèmes d'apprentissage supervisé posent toutefois plutôt la question *quelle catégorie ?* : un filtre anti-courriel indésirable répartit les messages en deux classes, un outil clinique choisit parmi plusieurs diagnostics candidats et un modèle de langage prédit le *jeton* (token) suivant au sein d'un vocabulaire comptant des dizaines de milliers de mots.

<!--en:d5763599-->
Supposons qu'un détaillant en ligne souhaite classer des photos de produits en dix catégories de vêtements : t-shirt, pantalon, pull, robe, manteau, sandale, chemise, basket, sac et bottine. Pourquoi ne pas numéroter ces catégories de $1$ à $10$ et leur appliquer directement la régression linéaire ? Parce que des codes entiers associés à des catégories non ordonnées sont des désignations arbitraires et non des grandeurs numériques : une prédiction de $5.5$ placerait une photo à mi-chemin entre un manteau et une sandale, et l'erreur quadratique pénaliserait la confusion d'un t-shirt ($1$) avec une bottine ($10$) $81$ fois plus lourdement que sa confusion avec un pantalon ($2$). En outre, même lorsqu'il nous faut finalement une *affectation franche* (retenir une seule catégorie), nous souhaitons presque toujours un modèle qui produise des *affectations souples* (une probabilité calibrée pour chaque classe candidate), afin que les décisions en aval puissent mettre en balance le niveau de confiance et le coût d'une erreur.

<!--en:398e0bfc-->
La *régression softmax* (également appelée *régression logistique multinomiale*) résout élégamment ces deux difficultés : elle calcule un score affine par classe et projette ces scores sur une distribution de probabilité valide au moyen de l'opérateur softmax. Suivant la démarche du maximum de vraisemblance exposée à la :numref:`sec_linear_regression`, minimiser la log-vraisemblance négative des catégories observées conduit à la *perte d'entropie croisée*.

<!--en:91e0cf09-->
## Le modèle

<!--en:6a6c23aa-->
### Étiquettes de classes

<!--en:cd94455b-->
Partons d'un problème concret de classification d'images en niveaux de gris de taille $2 \times 2$, comportant quatre caractéristiques scalaires de pixels $x_1, x_2, x_3, x_4$ et trois catégories : chat ($1$), poulet ($2$) et chien ($3$). Plus généralement, avec $q$ classes, l'étiquette d'un exemple est un entier $y \in \{1, \ldots, q\}$.

<!--en:5d33f1c5-->
Pour représenter des catégories non ordonnées sans leur imposer d'ordre numérique factice, les statisticiens emploient un *encodage one-hot* : un vecteur $\mathbf{y} \in \{0, 1\}^q$ ayant un $1$ à la coordonnée de la vraie classe ($y_y = 1$) et des $0$ partout ailleurs. Dans notre exemple à trois classes, un chat est codé par $(1, 0, 0)$, un poulet par $(0, 1, 0)$ et un chien par $(0, 0, 1)$. Chaque paire de classes distinctes se trouve désormais à la même distance euclidienne $\sqrt{2}$, et $\mathbf{y}$ constitue lui-même une distribution de probabilité valide – la loi dégénérée qui concentre toute sa masse sur la vraie classe – que nous pouvons comparer directement à la distribution prédite par notre modèle $\hat{\mathbf{y}}$. (Dans les équations, nous utilisons l'indice de classe $y$ commençant à $1$ et le vecteur one-hot $\mathbf{y}$ ; dans le code Python, nous stockons directement l'indice entier commençant à $0$.)

<!--en:b17f8902-->
### Scores linéaires

<!--en:9ef9269c-->
Afin d'évaluer simultanément les $q$ classes, la régression softmax attribue à chaque classe $j \in \{1, \ldots, q\}$ sa propre fonction affine des caractéristiques d'entrée. En notant $w_{kj}$ le poids reliant la caractéristique $k$ à la classe $j$ et $b_j$ le biais de la classe $j$, notre classifieur d'images $2 \times 2$ calcule trois scores non normalisés, appelés *logits* :

<!--en:4f63acd4-->
Vue comme un réseau de neurones (:numref:`fig_softmaxreg`), la régression softmax est un réseau entièrement connecté monocouche comportant $d$ entrées et $q$ unités de sortie ($d \cdot q$ poids et $q$ biais).

<!--en:027d9525-->
![La régression softmax vue comme un réseau de neurones entièrement connecté monocouche. Chaque entrée $x_k$ est reliée à chaque logit de sortie $o_j$ par le poids $w_{kj}$.](../img/softmaxreg.svg)

<!--en:c266ab95-->
En rassemblant les poids dans une matrice $\mathbf{W} \in \mathbb{R}^{d \times q}$ (une ligne par caractéristique, une colonne $\mathbf{w}_j \in \mathbb{R}^d$ par classe) et les biais dans $\mathbf{b} \in \mathbb{R}^q$, le vecteur de logits associé à une entrée $\mathbf{x} \in \mathbb{R}^d$ s'écrit de façon compacte

<!--en:15a1670a-->
où $o_j = \mathbf{w}_j^\top \mathbf{x} + b_j$. Sur les images de vêtements Fashion-MNIST de taille $28 \times 28$ que nous classons à la :numref:`sec_fashion_mnist`, $d = 784$ et $q = 10$, ce qui donne $7{,}840$ poids et $10$ biais.

<!--en:d9d9a684-->
### La fonction softmax

<!--en:ea21d0bc-->
Supposons que notre couche linéaire produise les logits $\mathbf{o} = (1.0, 2.2, 0.3)$ pour chat, poulet et chien. Le poulet obtient le score le plus élevé, mais des logits bruts ne sont pas des probabilités : leur somme vaut $3.5$ au lieu de $1$, et rien n'empêche un score affine d'être négatif ou de dépasser $1$. Pour convertir tout vecteur réel $\mathbf{o} \in \mathbb{R}^q$ en une distribution de probabilité valide $\hat{\mathbf{y}}$ ($q$ nombres strictement positifs de somme égale à $1$) tout en préservant l'ordre des scores, la fonction *softmax* prend l'exponentielle de chaque logit puis divise par leur somme :

<!--en:7b347046-->
Pour $\mathbf{o} = (1.0, 2.2, 0.3)$, les exponentielles valent $(2.72, 9.03, 1.35)$ et leur somme $13.09$, ce qui donne $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$, soit une probabilité prédite de $69\%$ pour le poulet. Comme la fonction $\exp$ est strictement croissante, le softmax préserve l'ordre des logits, de sorte que la classe la plus probable est toujours celle qui possède le plus grand logit :

<!--en:80340f80-->
Au moment de l'inférence, si seule la catégorie prédite en tête nous intéresse, nous pouvons nous dispenser du calcul des exponentielles et prendre directement $\operatorname{argmax}_j o_j$.

<!--en:f3bed626-->
Pourquoi utiliser l'exponentielle plutôt qu'une autre fonction strictement positive et strictement croissante ? Parce que l'exponentielle transforme l'addition en multiplication, conférant ainsi au softmax trois propriétés fondamentales :

<!--en:b6f95ccb-->
1. **Invariance par translation (seules comptent les différences entre logits) :** ajouter une constante scalaire quelconque $c$ à chaque composante de $\mathbf{o}$ multiplie à la fois le numérateur et le dénominateur de l':eqref:`eq_softmax_y_and_o` par $\exp(c)$, laissant les probabilités inchangées : $\mathrm{softmax}(\mathbf{o} + c\mathbf{1}) = \mathrm{softmax}(\mathbf{o})$. De manière équivalente, la différence entre deux logits quelconques est le log-rapport de cotes de leurs probabilités prédites :
   $$o_i - o_j = \log \frac{\hat{y}_i}{\hat{y}_j}.$$
   Dans notre exemple, $o_2 - o_1 = 1.2$, de sorte que le poulet est $e^{1.2} \approx 3.3$ fois plus probable que le chat ($0.69 / 0.21$). Cette invariance par translation nous offre également une protection numérique essentielle (:numref:`sec_softmax_scratch`) : soustraire $o_{\max} = \max_k o_k$ avant de passer à l'exponentielle évite tout dépassement de capacité en virgule flottante sans modifier le résultat.

<!--en:929d9656-->
2. **Réduction à la régression logistique pour $q = 2$ :** avec deux classes, les probabilités ne dépendent que de la seule différence $o = o_1 - o_2$ :
   $$\hat{y}_1 = \frac{\exp(o_1)}{\exp(o_1) + \exp(o_2)} = \frac{1}{1 + \exp(-o)} = \sigma(o),$$
   :eqlabel:`eq_softmax_to_sigmoid`
   où $\sigma(o)$ désigne la *sigmoïde logistique*. La régression softmax à deux classes est donc identique à la *régression logistique* classique, et $o = \log(\hat{y}_1 / \hat{y}_2)$ représente le logarithme de la cote (log-odds), qui est à l'origine historique du mot *logit*.

<!--en:6a5d56b2-->
3. **Gradients épurés sous maximum de vraisemblance :** comme nous le montrons plus bas, l'exponentielle du softmax se conjugue au logarithme de la vraisemblance pour que le gradient de la perte se réduise au résidu $\hat{\mathbf{y}} - \mathbf{y}$.

<!--en:5573628b-->
### Mini-lots

<!--en:1b95bf4d-->
Pour vectoriser le calcul sur un mini-lot de $n$ exemples à $d$ caractéristiques, nous empilons les entrées dans $\mathbf{X} \in \mathbb{R}^{n \times d}$, les poids dans $\mathbf{W} \in \mathbb{R}^{d \times q}$ et les biais dans $\mathbf{b} \in \mathbb{R}^{1 \times q}$ :

<!--en:ddba6205-->
où $\mathbf{b}$ est diffusé sur les $n$ lignes de $\mathbf{O} \in \mathbb{R}^{n \times q}$ et où $\mathrm{softmax}$ s'applique *ligne par ligne* (en prenant l'exponentielle de $\mathbf{O}$ et en divisant chaque ligne par sa propre somme).

<!--en:0b8f65ec-->
### Régions de décision

<!--en:a53de328-->
Comme le softmax préserve l'ordre des logits affines $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$, la régression softmax partitionne l'espace d'entrée $\mathbb{R}^d$ en polyèdres convexes à faces planes (:numref:`fig_mdl-clf-decision-regions`). La classe $j$ l'emporte partout où $o_j \geq o_k$ pour tout $k \neq j$, ce qui correspond à l'intersection de $q - 1$ demi-espaces $(\mathbf{w}_j - \mathbf{w}_k)^\top\mathbf{x} + (b_j - b_k) \geq 0$, et deux classes voisines se rencontrent le long de l'hyperplan où leurs deux logits sont égaux. Tout comme en régression linéaire, les frontières entre classes sont toujours des hyperplans *plats* ; découper des régions de décision courbes ou non convexes exige des couches cachées (:numref:`chap_perceptrons`).

<!--en:c4d2f670-->
![Régions de décision de la régression softmax dans $\mathbb{R}^2$. À gauche : avec trois classes, le plan se divise en trois régions convexes qui se rencontrent le long des droites d'égalité de paires de logits. À droite : avec deux classes, les lignes de niveau de probabilité constante $\hat{y}_1 = \sigma(o)$ sont des droites parallèles orthogonales à $\mathbf{w}_1 - \mathbf{w}_2$, avec la frontière de décision en $\hat{y}_1 = 1/2$.](../img/mdl-clf-decision-regions.svg)

<!--en:35de5731-->
Gardons à l'esprit notre hypothèse structurelle fondamentale : chaque exemple appartient à *exactement une* classe issue d'un ensemble *non ordonné*. Lorsque plusieurs étiquettes peuvent s'appliquer simultanément à une même entrée (en *classification multi-étiquette*), on utilise une sigmoïde binaire indépendante par étiquette plutôt qu'un softmax mettant les classes en concurrence :cite:`Tsoumakas.Katakis.2007` ; lorsque les classes suivent un ordre naturel (en *régression ordinale*), des modèles spécialisés à seuils exploitent cet ordre :cite:`Moon.Smola.Chang.ea.2010`.

<!--en:f85d63ca-->
## La perte d'entropie croisée

<!--en:73a5f16e-->
### Maximum de vraisemblance

<!--en:bec5e510-->
Comment mesurer l'écart entre notre distribution de probabilité prédite $\hat{\mathbf{y}}$ et l'étiquette observée $y$ ? Suivant le principe du maximum de vraisemblance présenté à la :numref:`sec_linear_regression`, nous interprétons $\hat{y}_j = P(y = j \mid \mathbf{x})$ comme la probabilité conditionnelle de la classe $j$. À l'aide du vecteur one-hot $\mathbf{y} \in \{0, 1\}^q$, nous pouvons écrire la probabilité attribuée à la classe observée $y$ sous la forme

<!--en:b1575305-->
Sur $n$ exemples d'entraînement indépendants, la log-vraisemblance négative est la somme des pertes individuelles :

<!--en:dc041fe5-->
Cette fonction objectif est la *perte d'entropie croisée*. Observons son comportement :

<!--en:c4f1123c-->
- Comme $\hat{y}_y \in (0, 1)$, on a toujours $l(\mathbf{y}, \hat{\mathbf{y}}) > 0$. Elle tend vers $0$ lorsque $\hat{y}_y \to 1$ et diverge vers $+\infty$ lorsque $\hat{y}_y \to 0$ (pénalisant sévèrement les erreurs commises avec forte confiance).

<!--en:57d1ba10-->
- Sur notre image de logits $(1.0, 2.2, 0.3)$ et de probabilités $(0.21, 0.69, 0.10)$, si la vraie étiquette est poulet ($y = 2$), la perte vaut $-\log 0.69 \approx 0.37$ nat ; s'il s'agit en réalité d'un chien ($y = 3$), la perte est multipliée par plus de six et atteint $-\log 0.10 \approx 2.30$ nats.

<!--en:699278a4-->
### Le gradient

<!--en:1502b2dc-->
Dérivons à présent la perte d'entropie croisée par rapport aux logits $\mathbf{o}$. En reportant l':eqref:`eq_softmax_y_and_o` dans l':eqref:`eq_l_cross_entropy` et en utilisant $\sum_{j=1}^q y_j = 1$, la perte s'exprime directement en fonction de $\mathbf{o}$ :

<!--en:7e4d9d6c-->
Le premier terme, $\log \sum_{k=1}^q \exp(o_k)$, est la fonction *log-somme-exp* : un majorant convexe lisse de $\max_k o_k$ qui dépasse $\max_k o_k$ d'au plus $\log q$ (exercice :exref:`ex_softmax-regression-realsoftmax`). La dérivation par rapport à $o_j$ donne

<!--en:416e2b45-->
Tout comme en régression linéaire sous perte quadratique, **le gradient par rapport aux paramètres naturels $\mathbf{o}$ est simplement la prédiction moins l'observation, soit ce résidu $\hat{\mathbf{y}} - \mathbf{y}$** (propriété universelle des modèles linéaires généralisés de la famille exponentielle ; voir la :numref:`subsec_mdl-glm`). Sur notre image de poulet ($\mathbf{y} = (0, 1, 0)$), $\nabla_{\mathbf{o}}\, l = (0.21, -0.31, 0.10)$ : un pas de descente de gradient relève le logit du poulet tout en abaissant ceux du chat et du chien en proportion exacte de la masse de probabilité indûment revendiquée par chaque classe rivale. Par la règle de la chaîne à travers $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$, le gradient sur un mini-lot par rapport à $\mathbf{W}$ vaut $\frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{Y}} - \mathbf{Y})$, et la perte est globalement *convexe* en $(\mathbf{W}, \mathbf{b})$ (sa hessienne par rapport à $\mathbf{o}$ est la matrice de covariance d'un tirage catégoriel suivant $\hat{\mathbf{y}}$ ; voir l'exercice :exref:`ex_softmax-regression-hessian`).

<!--en:b7ba2bb7-->
| | Régression linéaire | Régression softmax |

<!--en:cff595fd-->
| **Cible** | continue $y \in \mathbb{R}$ | classe $y \in \{1, \ldots, q\}$, vecteur one-hot $\mathbf{y}$ |

<!--en:7393411a-->
| **Prédiction** | $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$ | $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{W}^\top \mathbf{x} + \mathbf{b})$ |

<!--en:43f0cefc-->
| **Modèle probabiliste** | gaussien $\mathcal{N}(\hat{y}, \sigma^2)$ | catégoriel $\mathrm{Cat}(\hat{\mathbf{y}})$ |

<!--en:8b4b51c2-->
| **Perte (LVN)** | $\frac{1}{2}(\hat{y} - y)^2$ | $-\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y$ |

<!--en:18bf6173-->
| **Gradient** | $\hat{y} - y$ (par rapport à $\hat{y}$) | $\hat{\mathbf{y}} - \mathbf{y}$ (par rapport à $\mathbf{o}$) |

<!--en:f00586c1-->
### Entropie et entropie croisée

<!--en:d6790b02-->
Le nom d'*entropie croisée* provient de la théorie de l'information de Claude Shannon (:numref:`sec_mdl-information_theory`). Lorsqu'un événement de probabilité $p$ se réalise, Shannon définit sa *surprise* (ou quantité d'information) par $-\log p$ (mesurée en *nats* avec le logarithme népérien, ou en *bits* avec $\log_2$, où $1\textrm{ nat} = 1/\log 2 \approx 1.44\textrm{ bits}$). Pour une vraie loi $\mathbf{p} = (p_1, \ldots, p_q)$ sur $q$ classes, l'espérance de cette surprise est son *entropie* :

<!--en:a40ac07f-->
qui varie de $0$ (lorsqu'une issue est certaine) à $\log q$ (lorsque les $q$ issues sont équiprobables). Si un observateur code les réalisations tirées de $\mathbf{p}$ à l'aide d'un code optimisé pour une loi modèle $\hat{\mathbf{p}}$, la longueur moyenne de son code (la surprise espérée) est l'*entropie croisée* :

<!--en:b3653eaa-->
D'après l'*inégalité de Gibbs*, $H(\mathbf{p}, \hat{\mathbf{p}}) \geq H(\mathbf{p})$, avec égalité si et seulement si $\hat{\mathbf{p}} = \mathbf{p}$ (leur écart est la divergence de Kullback-Leibler $D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}}) = H(\mathbf{p}, \hat{\mathbf{p}}) - H(\mathbf{p}) \geq 0$). En comparant $H(\mathbf{p}, \hat{\mathbf{p}})$ avec l':eqref:`eq_l_cross_entropy`, notre perte par exemple $l(\mathbf{y}, \hat{\mathbf{y}}) = H(\mathbf{y}, \hat{\mathbf{y}})$ est littéralement l'entropie croisée entre la distribution empirique d'étiquette $\mathbf{y}$ et la distribution prédite $\hat{\mathbf{y}}$. Mieux encore, lorsqu'une entrée est intrinsèquement ambiguë – disons une photo floue qui a $60\%$ de chances d'être une chemise et $40\%$ d'être un t-shirt –, l'inégalité de Gibbs garantit que l'espérance de la perte d'entropie croisée atteint son unique minimum lorsque le modèle annonce les vraies probabilités calibrées $(0.6, 0.4)$ plutôt qu'une prédiction trop sûre d'elle-même.

<!--en:59a25acf-->
## Exactitude et confiance

<!--en:0fc2b5f0-->
### Le taux d'erreur

<!--en:a41b981a-->
Bien que nous évaluions les classifieurs par leur *exactitude* (ou leur *taux d'erreur* $= 1 - \textrm{accuracy}$), nous ne pouvons pas entraîner un modèle en dérivant directement l'erreur zéro-un. Définissons la *marge* d'un exemple comme le logit de sa vraie classe diminué du plus grand logit concurrent :

<!--en:4897186e-->
Le classifieur commet une erreur ($m < 0$) ou émet une prédiction correcte ($m > 0$) selon une fonction en escalier discontinue de $m$ (:numref:`fig_mdl-clf-margin-losses`) dont la dérivée est nulle partout où elle existe, privant la descente de gradient de tout signal d'apprentissage. L'entropie croisée remplace cet escalier plat par un substitut convexe, lisse et strictement décroissant ($\log(1 + e^{-m})$ pour $q = 2$) qui majore l'erreur zéro-un (lorsqu'on la mesure en bits en divisant par $\log 2$) et fournit un gradient non nul pour chaque exemple.

<!--en:80eca7e9-->
![Erreur de classification zéro-un et perte d'entropie croisée à deux classes (en bits, $\log_2(1 + e^{-m})$) en fonction de la marge $m = o_y - \max_{j \neq y} o_j$.](../img/mdl-clf-margin-losses.svg)

<!--en:0ae5391e-->
### Calibration et température

<!--en:10acf908-->
Remarquons une conséquence de la courbe lisse tracée dans la :numref:`fig_mdl-clf-margin-losses` : l'entropie croisée continue de décroître même lorsque $m > 0$ et que la décision de classification est déjà correcte. Si un jeu de données d'entraînement est *linéairement séparable*, c'est-à-dire s'il existe un couple $(\mathbf{W}, \mathbf{b})$ classant correctement chaque exemple d'entraînement ($m^{(i)} > 0$ pour tout $i$), alors multiplier $(\mathbf{W}, \mathbf{b})$ par tout facteur d'échelle $c > 1$ multiplie chaque marge par $c$ et fait tendre la perte d'entraînement vers zéro sans borne (exercice :exref:`ex_softmax-regression-separable`), poussant toutes les probabilités prédites vers $0$ et $1$ sans déplacer aucunement la frontière de décision.

<!--en:6c19b57a-->
Plus généralement, diviser tous les logits par une *température* strictement positive $T > 0$ avant d'appliquer le softmax,

<!--en:26c6de6a-->
concentre la distribution vers un argmax one-hot lorsque $T \to 0$ et l'aplatit vers la loi uniforme $(1/q, \ldots, 1/q)$ lorsque $T \to \infty$ (:numref:`fig_mdl-clf-temperature`), tout en laissant inchangé le classement des logits (et par conséquent l'exactitude du classifieur). Savoir si les probabilités prédites par un modèle entraîné reflètent fidèlement son exactitude empirique réelle (propriété de *calibration*) est une question empirique que nous testerons sur des données mises de côté à la :numref:`sec_classification`.

<!--en:fca0e31e-->
![Probabilités softmax associées aux logits $\mathbf{o} = (1.0, 2.2, 0.3)$ pour trois températures : $T = 0.25$ (concentrée), $T = 1$ (softmax standard) et $T = 4$ (quasi uniforme).](../img/mdl-clf-temperature.svg)

<!--en:30ac03ff-->
## Résumé

<!--en:3462b89d-->
La régression softmax prédit des catégories discrètes non ordonnées en calculant un logit affine par classe, $\mathbf{o} = \mathbf{W}^\top\mathbf{x} + \mathbf{b}$, et en les normalisant en probabilités $\hat{y}_j = \exp(o_j)/\sum_k \exp(o_k)$, ce qui partitionne l'espace d'entrée en régions de décision polyédriques convexes délimitées par des hyperplans. Comme l'opérateur softmax ne dépend que des différences de logits deux à deux $o_i - o_j = \log(\hat{y}_i/\hat{y}_j)$, il est invariant par translation uniforme de $\mathbf{o}$ et se réduit à la régression logistique binaire lorsque $q = 2$. Maximiser la vraisemblance catégorielle de cibles one-hot $\mathbf{y}$ par maximum de vraisemblance conduit à la perte d'entropie croisée convexe $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y = \log\sum_k \exp(o_k) - o_y$, majorant lisse de l'erreur de classification zéro-un dont le gradient par rapport aux logits se réduit au résidu $\hat{\mathbf{y}} - \mathbf{y}$. Diviser les logits par une température $T > 0$ règle la confiance des prédictions entre un argmax déterministe et une loi uniforme sans modifier le classement des classes ni l'exactitude.

<!--en:2294243a-->
## Exercices

<!--en:82caaca3-->
1. **Softmax et sigmoïde.** D'après l':eqref:`eq_softmax_to_sigmoid`, la régression logistique correspond à une régression softmax à deux classes dont un logit redondant a été retiré. Un collègue vous transmet un modèle logistique ajusté $P(y = 1 \mid x) = \sigma(\hat\beta_0 + \hat\beta_1 x)$ avec $\hat\beta_0 = 2$ et $\hat\beta_1 = -1$.
    1. Caractérisez tous les couples de coefficients softmax à deux classes $(w_1, b_1)$ et $(w_2, b_2)$ dont les prédictions coïncident avec celles du modèle logistique pour tout $x$, et identifiez le couple vérifiant $o_2 \equiv 0$.
    1. Montrez que la descente de gradient sur la perte d'entropie croisée du modèle softmax à deux classes ne modifie jamais $w_1 + w_2$ ni $b_1 + b_2$. Supposez que la descente de gradient parte de $w_1 = w_2 = b_1 = b_2 = 0$ sur les données d'entraînement de votre collègue et converge vers des coefficients reproduisant le modèle logistique. Déterminez quel couple elle atteint.

    *Adapté de James, Witten, Hastie et Tibshirani, [An Introduction to Statistical Learning](https://www.statlearning.com/), exercice 4.12.*

<!--en:727f8afa-->
1. **Hessienne du softmax.** Comme à la :numref:`subsec_softmax_and_derivatives`, écrivez la perte d'entropie croisée en fonction des logits, $l(\mathbf{y}, \mathbf{o}) = g(\mathbf{o}) - \mathbf{y}^\top \mathbf{o}$ avec $g(\mathbf{o}) = \log \sum_k \exp(o_k)$.
    1. Calculez la hessienne $\partial^2_{\mathbf{o}}\, l(\mathbf{y}, \mathbf{o})$ et montrez qu'elle ne dépend pas de $\mathbf{y}$.
    1. Soit $\mathbf{e}_Y$ le vecteur one-hot d'une classe $Y$ tirée selon $\mathrm{softmax}(\mathbf{o})$. Calculez la matrice de covariance de $\mathbf{e}_Y$ et montrez qu'elle est égale à la hessienne obtenue à la question précédente.
    1. Déduisez-en que $g$ est convexe et que la perte d'entropie croisée est convexe par rapport aux logits.
   :exlabel:`ex_softmax-regression-hessian`

<!--en:9bc244ce-->
1. **Modèle de Bradley-Terry.** Le [modèle de Bradley-Terry](https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model) :cite:`Bradley.Terry.1952` recourt à un modèle logistique pour représenter des préférences. Un utilisateur choisissant entre des pommes et des oranges sélectionne chaque article avec la probabilité donnée par le softmax de deux scores, $o_{\textrm{apple}}$ et $o_{\textrm{orange}}$. Ajoutons maintenant une option par défaut consistant à ne choisir aucun des deux, dotée d'un score fixé $o_{\textrm{none}} = 0$.
    1. Déterminez si l'ajout d'une même constante à $o_{\textrm{apple}}$ et à $o_{\textrm{orange}}$ modifie les probabilités de choix, d'abord sans l'option par défaut, puis avec celle-ci. Déduisez-en quels scores les choix observés permettent d'identifier dans chaque modèle.
    1. Comparez le rapport $P(\textrm{apple}) / P(\textrm{orange})$ avec et sans l'option par défaut. Décrivez une situation de choix dans laquelle des utilisateurs réels ne conserveraient pas ce rapport constant.

<!--en:7e67f4b0-->
1. **Fonction log-somme-exp.** La fonction $\mathrm{lse}(a, b) = \log(\exp(a) + \exp(b))$ correspond à la fonction log-somme-exp de la :numref:`subsec_softmax_and_derivatives` à deux arguments, de sorte que son gradient est le softmax de $(a, b)$.
    1. Démontrez que
       $$\max(a, b) < \mathrm{lse}(a, b) \leq \max(a, b) + \log 2,$$
       avec égalité à droite exactement lorsque $a = b$, et montrez que l'écart à $\max(a, b)$ peut être rendu arbitrairement petit. Indication : sans perte de généralité, posez $b = 0$ et $a \geq 0$.
    1. Démontrez que pour tout $\lambda > 0$
       $$\max(a, b) < \lambda^{-1} \mathrm{lse}(\lambda a, \lambda b) \leq \max(a, b) + \lambda^{-1} \log 2,$$
       et déduisez-en que $\lambda^{-1} \mathrm{lse}(\lambda a, \lambda b) \to \max(a, b)$ lorsque $\lambda \to \infty$.
    1. Construisez un minimum lisse analogue.
    1. Étendez la définition et les deux encadrements à $q$ nombres, en montrant que l'écart à $\max_i a_i$ vaut au plus $\log q$.
   :exlabel:`ex_softmax-regression-realsoftmax`

<!--en:d05ef142-->
1. **Température.** Soit $P = \mathrm{softmax}(\mathbf{o})$, et soit $\mathrm{softmax}(\mathbf{o}/T)$ la distribution à la température $T$. Supposez que vous choisissiez une autre distribution $Q$ vérifiant $Q(i) \propto P(i)^\alpha$ pour $\alpha > 0$.
    1. Quel choix de $\alpha$ correspond à un doublement de la température ? Quel choix correspond à sa division par deux ?
    1. Supposez qu'exactement $s$ des $q$ logits atteignent la valeur maximale. Déterminez la limite de $\mathrm{softmax}(\mathbf{o}/T)$ lorsque $T \to 0$.
    1. Soit $\bar{o} = \frac{1}{q}\sum_j o_j$ le logit moyen. Montrez que pour $T$ grand
       $$\mathrm{softmax}(\mathbf{o}/T)_i = \frac{1}{q} + \frac{o_i - \bar{o}}{qT} + O(T^{-2}).$$
    1. Le calibrage par température ajuste un unique paramètre $T$ en minimisant l'entropie croisée sur un jeu mis de côté tout en gardant fixés les logits du classifieur. Montrez que cette entropie croisée est une fonction convexe de $\beta = 1/T$, de sorte que cet ajustement se ramène à un problème convexe unidimensionnel. Indication : utilisez la convexité de $g$ établie dans l'exercice :exref:`ex_softmax-regression-hessian`.
   :exlabel:`ex_softmax-regression-temperature`

<!--en:16f1b8ea-->
1. **Données séparables.** ● Supposons que certains paramètres $(\mathbf{W}, \mathbf{b})$ classent correctement et sans ex æquo tous les exemples du jeu d'entraînement : sur chaque exemple, le logit de la vraie classe dépasse strictement tous les autres logits. Considérez les paramètres mis à l'échelle $(c\mathbf{W}, c\mathbf{b})$ pour $c > 0$.
    1. Montrez que la perte d'entropie croisée de chaque exemple d'entraînement décroît strictement lorsque $c$ augmente et tend vers $0$ lorsque $c \to \infty$.
    1. Déduisez-en que la perte d'entraînement n'admet pas de minimiseur et que toute suite de paramètres dont la perte d'entraînement tend vers $0$ a une norme non bornée.
    1. Ajoutez à la perte d'entraînement la pénalité de décroissance des poids de la :numref:`sec_weight_decay`, appliquée à la fois aux poids et aux biais, $\frac{\lambda}{2}(\|\mathbf{W}\|^2 + \|\mathbf{b}\|^2)$ avec $\lambda > 0$. Montrez que la perte pénalisée admet un minimiseur.
   :exlabel:`ex_softmax-regression-separable`

<!--en:8b1b1974-->
1. **Erreur quadratique sur les probabilités.** Au lieu de l'entropie croisée, vous pourriez ajuster les probabilités prédites à l'étiquette one-hot au moyen de la perte d'erreur quadratique $\frac{1}{2}\|\hat{\mathbf{y}} - \mathbf{y}\|^2$.
    1. Montrez que les dérivées du softmax valent $\partial \hat{y}_k / \partial o_j = \hat{y}_k(\mathbf{1}(j = k) - \hat{y}_j)$, et servez-vous-en pour calculer le gradient de la perte quadratique par rapport aux logits.
    1. Pour deux classes, exprimez les deux pertes en fonction de la marge $m$ et calculez leurs dérivées par rapport à $m$. Montrez que lorsque $m \to -\infty$, c'est-à-dire pour une erreur commise avec forte confiance, la dérivée de la perte quadratique tend vers 0 tandis que celle de l'entropie croisée tend vers $-1$.
    1. Expliquez ce que cette différence implique pour un modèle qui entame son entraînement avec des prédictions erronées très confiantes.

<!--en:737c4e99-->
1. [code] **Astuce de Gumbel-max.** ● Supposons qu'une étiquette soit engendrée en perturbant chaque logit par un bruit indépendant puis en renvoyant la classe obtenant le plus grand score perturbé, $y = \operatorname*{argmax}_i \, (o_i + \gamma_i)$. Un bruit gaussien conduit au modèle probit, dont les probabilités de classes n'ont pas de forme analytique fermée ; une autre loi de bruit reproduit exactement les probabilités softmax. Soient $\gamma_1, \ldots, \gamma_q$ des tirages i.i.d. issus de la [loi de Gumbel](https://en.wikipedia.org/wiki/Gumbel_distribution) standard, dont la fonction de répartition est $P(\gamma \leq z) = \exp(-\exp(-z))$.
    1. Montrez que $P(o_k + \gamma_k \leq z) = \exp(-\exp(o_k)\exp(-z))$.
    1. Montrez que $P\left(\operatorname{argmax}_i \, (o_i + \gamma_i) = k\right) = \mathrm{softmax}(\mathbf{o})_k$. Indication : conditionnez par rapport à la valeur de $o_k + \gamma_k$ et effectuez le changement de variable $u = \exp(-z)$.
    1. Déduisez-en qu'un changement d'échelle du bruit, $\gamma_i \mapsto T\gamma_i$, échantillonne selon $\mathrm{softmax}(\mathbf{o}/T)$.
    1. Vérifiez numériquement ce résultat : pour $\mathbf{o} = (1.0, 2.2, 0.3)$ et $T \in \{0.25, 1, 4\}$, tirez $10^5$ échantillons de $\operatorname{argmax}_i (o_i + T\gamma_i)$ et vérifiez que les fréquences empiriques des étiquettes coïncident avec $\mathrm{softmax}(\mathbf{o}/T)$ à l'erreur de Monte-Carlo près.
   :exlabel:`ex_softmax-regression-gumbel-max-trick`

<!--en:50084103-->
[Discussions](https://d2l.discourse.group/t/46)

<!--en:36f0b13e-->
Régression softmax : modèles linéaires pour probabilités catégorielles<br>**encodage one-hot · logits affines · softmax · invariance par translation · entropie croisée · gradient $\hat{\mathbf{y}} - \mathbf{y}$ · température**

<!--en:51e06648-->
::: {.slide title="Pourquoi la régression scalaire échoue sur des catégories non ordonnées"}

<!--en:d152545d-->
[Motivation et mode de défaillance]{.kicker}

<!--en:030ddbb0-->
Trier des photos de vêtements en $q = 10$ catégories non ordonnées par régression scalaire continue échoue immédiatement :

<!--en:1e6a103a-->
- **Ordre métrique arbitraire :** prédire $\hat{y} = 5.5$ situe une photo à mi-chemin entre manteau ($5$) et sandale ($6$), imposant un ordre numérique factice.

<!--en:1f91e0b4-->
- **Pénalités quadratiques déformées :** sous $\frac{1}{2}(\hat{y} - y)^2$, confondre t-shirt ($1$) et bottine ($10$) coûte $(10 - 1)^2 = 81\times$ plus cher que le confondre avec pantalon ($2$).

<!--en:f8880c0c-->
- **Besoin de distributions calibrées :** les décisions en aval requièrent un vecteur complet de probabilités $\hat{\mathbf{y}} \in \Delta^q$ sur l'ensemble des $q$ classes candidates.

<!--en:cf1d8eda-->
::: {.slide title="L'encodage one-hot représente les catégories comme des distributions"}

<!--en:6aeaf080-->
[Représentation de la cible]{.kicker}

<!--en:7633bef6-->
Soit une image en niveaux de gris $2 \times 2$ à quatre caractéristiques de pixels $(x_1, x_2, x_3, x_4)$ et $q = 3$ classes : chat ($1$), poulet ($2$) et chien ($3$) :

<!--en:8ff99205-->
- **Vecteur d'étiquette one-hot :** coder la classe $y \in \{1, \ldots, q\}$ par $\mathbf{y} \in \{0, 1\}^q$ avec $y_y = 1$ et $0$ ailleurs : chat $(1, 0, 0)$, poulet $(0, 1, 0)$, chien $(0, 0, 1)$.

<!--en:4014c6b7-->
- **Sommets symétriques du simplexe :** chaque paire de catégories distinctes se trouve exactement à la distance euclidienne $\|\mathbf{e}_i - \mathbf{e}_j\|_2 = \sqrt{2}$, ce qui élimine tout ordre artificiel.

<!--en:4dc9e57d-->
- **Convention mémoire :** les équations utilisent le vecteur one-hot $\mathbf{y} \in \{0, 1\}^q$ ; le code stocke l'indice entier $y \in \{0, \ldots, q-1\}$ en espace $O(1)$.

<!--en:28932788-->
::: {.slide title="Un score affine (logit) par classe candidate"}

<!--en:21279914-->
[La couche linéaire]{.kicker}

<!--en:d750184d-->
La régression softmax associe à chaque classe $j \in \{1, \ldots, q\}$ son propre vecteur de poids $\mathbf{w}_j \in \mathbb{R}^d$ et son propre biais $b_j \in \mathbb{R}$ :

<!--en:a0a2f725-->
- **Scores de classes non normalisés (logits) :** pour l'entrée $\mathbf{x} \in \mathbb{R}^d$, la classe $j$ reçoit le score affine $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$.

<!--en:db0b14f8-->
- **Forme matricielle :** empiler les colonnes $\mathbf{w}_j$ dans $\mathbf{W} \in \mathbb{R}^{d \times q}$ et les biais dans $\mathbf{b} \in \mathbb{R}^q$ donne :
  $$\mathbf{o} = \mathbf{W}^\top \mathbf{x} + \mathbf{b}$$

<!--en:45cff44f-->
- **Nombre de paramètres :** une image $2\times 2$ ($d=4, q=3$) utilise $4\times 3 + 3 = 15$ paramètres ; une image Fashion-MNIST $28\times 28$ ($d=784, q=10$) utilise $7{,}840 + 10 = 7{,}850$ paramètres.

<!--en:051da6b3-->
::: {.slide title="L'opérateur softmax transforme les logits en probabilités"}

<!--en:2c199c46-->
[Normalisation en probabilités]{.kicker}

<!--en:3cedb8df-->
L'opérateur **softmax** prend l'exponentielle de chaque logit et divise par leur somme de partition :

<!--en:0b0aa5ec-->
- **Exemple numérique :** les logits $\mathbf{o} = (1.0, 2.2, 0.3)$ ont pour exponentielles $(2.72, 9.03, 1.35)$ (somme $13.09$), donnant $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$.

<!--en:16ee7dbc-->
- **Simplexe valide et conservation de l'ordre :** chaque $\hat{y}_j \in (0, 1)$, $\sum_j \hat{y}_j = 1$ et $\operatorname{argmax}_j \hat{y}_j = \operatorname{argmax}_j o_j$.

<!--en:e1392bd8-->
::: {.slide title="Invariance par translation et log-rapports de cotes"}

<!--en:c0b4c506-->
[Propriétés structurelles du softmax]{.kicker}

<!--en:172408ed-->
L'exponentielle transforme toute translation additive en un facteur commun qui se simplifie :

<!--en:0af42c52-->
- **Les différences de logits sont des log-cotes :** $o_i - o_j = \log(\hat{y}_i / \hat{y}_j)$, de sorte que poulet ($2.2$) par rapport à chat ($1.0$) a un rapport de cotes $e^{1.2} \approx 3.3\times$.

<!--en:830d2ff2-->
- **Protection contre le dépassement :** soustraire $c = \max_k o_k$ maintient chaque exposant $\le 0$, évitant tout dépassement de capacité en `float32` ($o > 88.7$).

<!--en:fc9c5e25-->
::: {.slide title="Le softmax à deux classes se réduit à la régression logistique"}

<!--en:59cb1be9-->
[Lien avec la classification binaire]{.kicker}

<!--en:295d155f-->
Lorsque $q = 2$, l'invariance par translation implique que les deux probabilités ne dépendent que de la différence scalaire $o = o_1 - o_2$ :

<!--en:4cd53c4e-->
- **Équivalence avec la sigmoïde logistique :** ici $\sigma(o) = (1 + e^{-o})^{-1}$ et $\hat{y}_2 = 1 - \hat{y}_1 = \sigma(-o)$.

<!--en:5e011d26-->
- **Paramétrisation redondante :** les paramètres $(\mathbf{w}_1, b_1), (\mathbf{w}_2, b_2)$ se réduisent à un unique vecteur différence $(\mathbf{w}_1 - \mathbf{w}_2, b_1 - b_2)$ de log-cote $o = \log(\hat{y}_1 / \hat{y}_2)$.

<!--en:b9f2713f-->
::: {.slide title="Vectoriser le softmax sur un mini-lot"}

<!--en:aea699a2-->
[Formulation matricielle par lots]{.kicker}

<!--en:05d61d2a-->
Dans le code, un mini-lot de $n$ exemples à $d$ caractéristiques est traité en une seule multiplication matricielle GEMM suivie d'un softmax par ligne :

<!--en:3db3eec2-->
- **Formes des tenseurs :** $\mathbf{X} \in \mathbb{R}^{n \times d}$ multiplié par $\mathbf{W} \in \mathbb{R}^{d \times q}$ plus $\mathbf{b} \in \mathbb{R}^{1 \times q}$ diffusé produit $\mathbf{O} \in \mathbb{R}^{n \times q}$.

<!--en:40a5e5f4-->
- **Normalisation par ligne :** diviser chaque ligne $i$ par sa propre somme de partition $\sum_{k=1}^q \exp(O_{ik})$ (`axis=1, keepdims=True`).

<!--en:eca08435-->
::: {.slide title="Géométrie des régions de décision du softmax"}

<!--en:a376ac07-->
[Frontières de décision linéaires]{.kicker}

<!--en:2387ae60-->
Comme le softmax préserve l'ordre des logits, la classe $j$ l'emporte partout où $o_j \ge o_k$ pour tout $k \neq j$ :

<!--en:9a9bdfdf-->
- **Intersection de demi-espaces :** la condition $o_j \ge o_k$ s'écrit $(\mathbf{w}_j - \mathbf{w}_k)^\top\mathbf{x} + (b_j - b_k) \ge 0$, de sorte que chaque région de décision est un **polyèdre convexe** à faces planes formé par l'intersection de $q - 1$ demi-espaces.

<!--en:fec20a2a-->
- **Frontières hyperplanes deux à deux :** deux classes voisines $j$ et $k$ se rencontrent le long de l'hyperplan plat où leurs logits sont à égalité ($o_j = o_k$).

<!--en:cf1fd0c7-->
- **Hypothèse de cadre :** des sorties softmax en concurrence supposent des classes *mutuellement exclusives et non ordonnées* (les tâches multi-étiquettes utilisent une sigmoïde binaire indépendante par étiquette).

<!--en:215f86e4-->
::: {.slide title="Le maximum de vraisemblance conduit à la perte d'entropie croisée"}

<!--en:8661b186-->
[Établissement probabiliste de la perte]{.kicker}

<!--en:979f3d60-->
La log-vraisemblance négative de l'observation de la vraie classe $y$ (vecteur one-hot $\mathbf{y} \in \{0, 1\}^q$) sous $\hat{y}_j = P(y = j \mid \mathbf{x})$ est la **perte d'entropie croisée** :

<!--en:f5b7b7f0-->
- **Comportement aux bornes :** $l \to 0$ lorsque $\hat{y}_y \to 1$ et diverge vers $+\infty$ lorsque $\hat{y}_y \to 0$, pénalisant fortement les erreurs commises avec aplomb.

<!--en:e0363296-->
- **Calcul concret sur $(0.21, 0.69, 0.10)$ :** un vrai poulet ($y = 2$) coûte $-\log 0.69 \approx 0.37\text{ nats}$ ; un vrai chien ($y = 3$) fait bondir la perte d'un facteur six à $-\log 0.10 \approx 2.30\text{ nats}$.

<!--en:53e48b49-->
::: {.slide title="Pourquoi l'erreur quadratique échoue sur les probabilités softmax"}

<!--en:cf6aff1d-->
[Écueil d'optimisation : disparition du gradient sur les erreurs franches]{.kicker}

<!--en:c06df28a-->
Minimiser l'erreur quadratique $\frac{1}{2}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ sur des sorties softmax stagne face aux erreurs très confiantes :

<!--en:430d20bf-->
- **Saturation du jacobien du softmax :** comme $\partial \hat{y}_k / \partial o_j = \hat{y}_k(\mathbf{1}_{j=k} - \hat{y}_j)$ comporte un facteur $\hat{y}_k$, toute classe vérifiant $\hat{y}_y \to 0$ a une dérivée quasi nulle par rapport aux logits.

<!--en:0fe7cb75-->
- **Le logarithme compense l'exponentielle dans l'entropie croisée :** pour une marge à deux classes $m = o_y - o_{\text{other}} \ll 0$, le gradient quadratique $-2\sigma(m)(1-\sigma(m))^2 \to 0$, tandis que le gradient d'entropie croisée $-(1-\sigma(m)) \to -1$ exerce une force de rappel unitaire intacte.

<!--en:80ede376-->
::: {.slide title="Forme log-somme-exp et gradient résiduel"}

<!--en:b583b4e5-->
[Calcul exact du gradient]{.kicker}

<!--en:e005eb53-->
Exprimer directement l'entropie croisée en fonction des logits $\mathbf{o}$ via la fonction **log-somme-exp** :

<!--en:7c84373d-->
La dérivation par rapport à $o_j$ fournit le vecteur résiduel exact :

<!--en:9da05788-->
- **Prédiction moins observation :** pour $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$ et un vrai poulet $\mathbf{y} = (0, 1, 0)$, $\nabla_{\mathbf{o}}\, l = (0.21, -0.31, 0.10)$ renforce le poulet et abaisse les classes rivales en proportion.

<!--en:6e109b2e-->
::: {.slide title="Gradients par rapport aux poids et convexité globale"}

<!--en:65b1925a-->
[Règle de la chaîne vers les paramètres]{.kicker}

<!--en:d907fa48-->
La rétropropagation à travers $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ fournit les gradients des paramètres sur un mini-lot :

<!--en:690f32bf-->
- **Ajustement des gabarits :** pour un exemple individuel $\mathbf{x}$, $-\nabla_{\mathbf{w}_j} l = (y_j - \hat{y}_j)\mathbf{x}$ rapproche le gabarit $\mathbf{w}_y$ de la vraie classe vers $\mathbf{x}$ et repousse les gabarits rivaux $\mathbf{w}_{j \neq y}$.

<!--en:6533be40-->
- **Convexité globale :** la hessienne par rapport aux logits $\nabla^2_{\mathbf{o}}\, l = \mathrm{diag}(\hat{\mathbf{y}}) - \hat{\mathbf{y}}\hat{\mathbf{y}}^\top \succeq \mathbf{0}$ est une matrice de covariance catégorielle, ce qui rend $L(\mathbf{W}, \mathbf{b})$ globalement convexe.

<!--en:07b3daa1-->
::: {.slide title="Point de vue de la théorie de l'information : surprise, entropie et divergence KL"}

<!--en:aada7e2a-->
[D'où vient le nom d'entropie croisée]{.kicker}

<!--en:88616b71-->
Dans la théorie de l'information de Shannon, un événement de probabilité $p$ porte une **surprise** égale à $-\log p$ :

<!--en:fa1a23c8-->
- **Décomposition en entropie + divergence KL :**
  $$H(\mathbf{p}, \hat{\mathbf{p}}) = -\sum_{j=1}^q p_j \log \hat{p}_j = H(\mathbf{p}) + D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}})$$

<!--en:6f00544a-->
- **Inégalité de Gibbs ($D_{\mathrm{KL}} \ge 0$) :** comme $D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}}) = 0 \iff \hat{\mathbf{p}} = \mathbf{p}$, l'entropie croisée espérée atteint son unique minimum lorsque les probabilités prédites coïncident avec la vraie distribution conditionnelle $\hat{\mathbf{p}} = \mathbf{p}$ (règle de score propre).

<!--en:6dd172eb-->
::: {.slide title="L'entropie croisée comme substitut lisse de l'erreur 0–1"}

<!--en:4912f6ba-->
[Exactitude et entraînement différentiable]{.kicker}

<!--en:72cb2216-->
On définit la **marge** de classification d'un exemple comme le logit de sa vraie classe diminué du plus grand logit concurrent, $m = o_y - \max_{j \neq y} o_j$ :

<!--en:31c11dd5-->
- **L'erreur zéro-un n'est pas différentiable :** le classifieur se trompe lorsque $m < 0$ et réussit lorsque $m > 0$. Cette fonction en escalier a une dérivée égale à $0$ partout où elle existe, ne fournissant aucun signal de gradient.

<!--en:011d2bcb-->
- **Majorant convexe :** l'entropie croisée à deux classes exprimée en bits, $\log_2(1 + e^{-m})$, est un majorant convexe, lisse et strictement décroissant de l'erreur $0\text{--}1$.

<!--en:950c63bb-->
- **Borne sur le nombre d'erreurs :** chaque exemple mal classé ($m \le 0$) engendre une perte d'entropie croisée d'au moins $\log 2 \approx 0.693\text{ nats}$ ($1\text{ bit}$).

<!--en:e9b79c77-->
::: {.slide title="Données séparables, poids non bornés et température"}

<!--en:e803cd61-->
[Confiance et frontières de décision]{.kicker}

<!--en:00b8df06-->
Comme l'entropie croisée continue de décroître pour $m > 0$, sa minimisation pousse les probabilités prédites vers $0$ et $1$ même lorsque toutes les décisions sont déjà correctes :

<!--en:48caf8af-->
- **Divergence des poids sur données linéairement séparables :** si $(\mathbf{W}, \mathbf{b})$ classe correctement chaque point d'entraînement ($m^{(i)} > 0$), changer l'échelle en $(c\mathbf{W}, c\mathbf{b})$ avec $c \to \infty$ fait tendre la perte vers $0$ sans borne tout en laissant la frontière de décision inchangée ; la décroissance des poids ($\frac{\lambda}{2}\|\mathbf{W}\|_F^2$) restaure un minimiseur fini.

<!--en:2ab1d826-->
- **Calibrage par température :** diviser les logits par $T > 0$ avant le softmax :
  $$\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o} / T)$$
  concentre la distribution vers l'argmax lorsque $T \to 0$ et l'aplatit vers $(1/q, \ldots, 1/q)$ lorsque $T \to \infty$, sans modifier $\operatorname{argmax}_j o_j$ ni l'exactitude.

<!--en:a7ef2c68-->
::: {.slide title="Vérification des acquis : invariance du softmax et entropie croisée"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:289f582b-->
Résoudre les trois questions suivantes à partir des propriétés du softmax et de l'entropie croisée :

<!--en:f8c9cf28-->
1. **Invariance par translation :** sachant que $\mathrm{softmax}(2, 0, 0) \approx (0.79, 0.11, 0.11)$ puisque $e^2 \approx 7.39$, que vaut $\mathrm{softmax}(102, 100, 100)$, et combien de fois la classe $1$ est-elle plus probable que la classe $2$ ?

<!--en:99d4cc00-->
2. **Calibration sincère (inégalité de Gibbs) :** pour des images ambiguës qui représentent une chemise dans $60\%$ des cas et un t-shirt dans $40\%$ des cas, quelle prévision constante obtient l'entropie croisée espérée la plus faible : $(0.6, 0.4)$ ou $(0.9, 0.1)$ ?

<!--en:bd9181db-->
3. **Borne d'erreur par fonction substitut :** si un classifieur atteint une perte moyenne d'entropie croisée de $0.10\text{ nats}$ sur $60{,}000$ images d'entraînement, combien d'images d'entraînement au maximum peut-il mal classer ?

<!--en:19bc6c25-->
**Réponses :** **(1)** soustraire $100$ à chaque logit donne $\mathrm{softmax}(2, 0, 0) \approx (0.79, 0.11, 0.11)$, avec un rapport $e^{102-100} = e^2 \approx 7.39$. **(2)** $(0.6, 0.4)$ donne $H(\mathbf{p}) = -0.6\log 0.6 - 0.4\log 0.4 \approx 0.67\text{ nats}$, surpassant $(0.9, 0.1)$ qui vaut $-0.6\log 0.9 - 0.4\log 0.1 \approx 0.98\text{ nats}$. **(3)** la perte totale vaut $60{,}000 \times 0.10 = 6{,}000\text{ nats}$, et chaque erreur ($m \le 0$) coûte au moins $\log 2 \approx 0.693\text{ nats}$, soit au plus $6{,}000 / 0.693 \approx 8{,}656$ erreurs ($14.4\%$).

<!--en:a25aa511-->
::: {.slide title="Résumé : points clés sur la régression softmax"}

<!--en:27de615d-->
[Résumé de la section]{.kicker}

<!--en:4a627f54-->
| Concept | Forme mathématique | Propriété clé / rôle pratique |

<!--en:3096746b-->
| **Cible one-hot** | $\mathbf{y} \in \{0, 1\}^q,\; y_y = 1,\; \sum_j y_j = 1$ | Place toutes les paires de classes à égale distance $\sqrt{2}$ ; distribution catégorielle valide |

<!--en:e01156b6-->
| **Logits affines par lots** | $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b} \in \mathbb{R}^{n \times q}$ | $d \cdot q + q$ paramètres ($7{,}850$ sur Fashion-MNIST) ; frontières par hyperplans plats |

<!--en:d4656ee0-->
| **Opérateur softmax** | $\hat{y}_j = \exp(o_j) / \sum_{k=1}^q \exp(o_k)$ | Préserve l'ordre ($\operatorname{argmax} \hat{y}_j = \operatorname{argmax} o_j$) ; invariant par translation ($\mathrm{softmax}(\mathbf{o}+c\mathbf{1}) = \mathrm{softmax}(\mathbf{o})$) |

<!--en:7550af2d-->
| **Log-cotes et cas $q=2$** | $o_i - o_j = \log(\hat{y}_i / \hat{y}_j),\; \hat{y}_1 = \sigma(o_1 - o_2)$ | Les différences de logits sont des log-cotes ; le softmax à 2 classes équivaut à la régression logistique binaire |

<!--en:65d6bb54-->
| **Perte d'entropie croisée** | $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y = \log\sum_k \exp(o_k) - o_y$ | Log-vraisemblance négative ; convexe en $(\mathbf{W}, \mathbf{b})$ ; majore l'erreur $0\text{--}1$ ($\ge \log 2$ sur les erreurs) |

<!--en:299a326f-->
| **Gradients (logits et poids)** | $\nabla_{\mathbf{o}} l = \hat{\mathbf{y}} - \mathbf{y},\; \nabla_{\mathbf{W}} L = \frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{Y}}-\mathbf{Y})$ | Prédiction moins cible ; ne s'annule pas sur les erreurs franches (contrairement à l'erreur quadratique) |

<!--en:76b48bf1-->
| **Calibrage par température** | $\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o} / T),\; T > 0$ | Ajuste la confiance ($T \to 0$ argmax, $T \to \infty$ loi uniforme) sans changer les prédictions de classes |
