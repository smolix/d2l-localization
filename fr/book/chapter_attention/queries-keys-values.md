<!--en:af0fe3df-->
# Requêtes, clés et valeurs

<!--en:c52a8f04-->
Un réseau de neurones récurrent (:numref:`sec_rnn`) comprime tout ce qu'il a lu dans un vecteur d'état de taille fixe avant même de savoir quels détails exigera une prédiction ultérieure. Par exemple, un modèle récurrent de dimension cachée 768 lisant 1024 jetons doit résumer l'ensemble des 1024 positions en 768 nombres.

<!--en:c1071ac6-->
Une base de données évite cette compression prématurée en conservant les enregistrements tels quels et en ne décidant quoi extraire qu'au moment où arrive une requête. Toutefois, une recherche exacte en base de données est discontinue : étant donné les paires clé-valeur $\mathcal{D}=\{(2,10),(5,20)\}$, la requête exacte $q=5$ renvoie $20$, tandis que $q=4$ ne correspond à aucune clé. Pour pouvoir entraîner par descente de gradient, nous remplaçons la recherche stricte par une recherche *pondérée* (soft lookup) qui attribue un score à chaque clé, par exemple l'opposé de la distance au carré $a(q,k)=-(q-k)^2$, puis transforme ces scores en poids convexes à l'aide d'un softmax. En $q=4$, les scores des clés $2$ et $5$ valent $-4$ et $-1$, ce qui donne les poids $e^{-4}/(e^{-4}+e^{-1}) \approx 0.05$ et $0.95$, ainsi qu'une valeur pondérée $0.05 \cdot 10 + 0.95 \cdot 20 \approx 19.5$. La sortie varie de façon lisse avec la requête, s'adapte à un nombre quelconque d'enregistrements stockés et n'impose aucun goulot d'étranglement de taille fixe avant l'interrogation.

<!--en:00de58de-->
Cette recherche clé-valeur différentiable constitue le *mécanisme d'attention* :cite:`Bahdanau.Cho.Bengio.2014`. Nous formulons d'abord le *pooling par attention* (attention pooling) pour des requêtes, des clés et des valeurs vectorielles, puis nous examinons son précurseur non paramétrique classique, la régression à noyau de Nadaraya-Watson, où un unique paramètre de largeur de bande règle la sélectivité de la recherche.

<!--en:347f47f9-->
## L'attention comme recherche différentiable

<!--en:1a70b45a-->
Soit $\mathcal{D} \stackrel{\textrm{def}}{=} \{(\mathbf{k}_1, \mathbf{v}_1),
\ldots, (\mathbf{k}_m, \mathbf{v}_m)\}$ une base de données de $m$ paires clé-valeur, de clés $\mathbf{k}_i \in \mathbb{R}^{d}$ et de valeurs $\mathbf{v}_i \in
\mathbb{R}^{d_v}$. Étant donné une requête $\mathbf{q} \in \mathbb{R}^{d}$, le *pooling par attention* renvoie une somme pondérée des valeurs :

<!--en:7cf1aaaf-->
où $\alpha(\mathbf{q},\mathbf{k}_i) \ge 0$ et $\sum_{i=1}^m
\alpha(\mathbf{q},\mathbf{k}_i) = 1$. La sortie est par conséquent une combinaison convexe des valeurs, interpolant entre une recherche exacte (un vecteur de poids one-hot) et un pooling par moyenne (des poids uniformes $1/m$).

<!--en:85f808ce-->
Pour envoyer des scores de compatibilité réels quelconques $a(\mathbf{q},
\mathbf{k}_i)$ sur des poids convexes, nous appliquons la fonction softmax (:numref:`sec_softmax`) :

<!--en:28d893ff-->
Comme $\alpha_i = 1 / \big(1 + \sum_{j \neq i} e^{a_j - a_i}\big)$, les poids ne dépendent que des écarts de score $a_j - a_i$ et sont invariants par l'ajout d'une même constante à toutes les clés. Tant le softmax que la combinaison linéaire sont différentiables par rapport à $\mathbf{q}$, $\mathbf{k}_i$ et $\mathbf{v}_i$.

<!--en:4ba4e9fd-->
À titre d'exemple vectoriel concret, prenons $a(\mathbf{q}, \mathbf{k}) = -\|\mathbf{q}

<!--en:884264f4-->
- \mathbf{k}\|^2$ avec la requête $\mathbf{q} = (1, 1)$, les clés $\mathbf{k}_1 = (1,
1)$, $\mathbf{k}_2 = (2, 1)$, $\mathbf{k}_3 = (0, 0)$ et les valeurs $\mathbf{v}_1 = (1, 3)$, $\mathbf{v}_2 = (0, 0)$, $\mathbf{v}_3 = (4, 1)$. Les scores valent $0$, $-1$ et $-2$, ce qui donne les poids softmax $(1, e^{-1}, e^{-2}) / (1 + e^{-1} + e^{-2}) \approx (0.67, 0.24, 0.09)$ et la sortie

<!--en:b5e43445-->
Relevons deux propriétés illustrées par la :numref:`fig_qkv`. Premièrement, bien que $\mathbf{k}_1$ coïncide exactement avec $\mathbf{q}$, elle ne reçoit que les deux tiers du poids ; multiplier les scores par un facteur $10$ (soit $0, -10, -20$) concentre $99.995\%$ du poids sur $\mathbf{k}_1$. Ainsi, l'amplitude des scores détermine la netteté avec laquelle s'engage le softmax. Deuxièmement, bien que $\mathbf{v}_2 = (0, 0)$ n'ajoute que zéro à la somme, son poids de $0.24$ attire néanmoins la sortie vers l'origine en diluant les autres valeurs.

<!--en:94d3274c-->
![Recherche pondérée de la requête $\mathbf{q} = (1, 1)$ parmi trois paires clé-valeur, de clés $(1, 1)$, $(2, 1)$, $(0, 0)$ et de valeurs $(1, 3)$, $(0, 0)$, $(4, 1)$. Les scores $s_i = -\|\mathbf{q} - \mathbf{k}_i\|^2$ deviennent des poids softmax $\alpha_i$ de somme égale à un (à gauche), et la sortie $\mathbf{o} \approx (1.0, 2.1)$ est la somme pondérée des valeurs, un point situé à l'intérieur du triangle dont les sommets sont les valeurs (à droite).](../img/mdl-attention-soft-lookup.svg)

<!--en:34483fb8-->
La règle d'attention de l':eqref:`eq_attention_pooling` s'applique sans changement à n'importe quel nombre d'enregistrements $m$, ce qui permet à une même couche de traiter des séquences de longueur arbitraire sans les comprimer dans un état de taille fixe. Le coût se déplace vers la mémoire : alors qu'une couche récurrente de largeur 768 conserve 768 nombres, une couche d'attention à 12 têtes de GPT-2 small ($d = 64$ par tête) sur 1024 jetons stocke $2 \times 1{,}024 \times 64 = 131{,}072$ coefficients de clés et de valeurs par tête, soit environ $1.6 \times 10^6$ nombres sur l'ensemble des 12 têtes.

<!--en:f957e553-->
## Pooling par attention à noyaux fixes

<!--en:265b8c11-->
Bien avant l'apprentissage profond, la *régression à noyau de Nadaraya-Watson* :cite:`Nadaraya.1964,Watson.1964` utilisait l':eqref:`eq_attention_pooling` en régression non paramétrique, en prenant les entrées d'entraînement comme clés, les étiquettes d'entraînement comme valeurs et un noyau de similarité fixe comme règle de score.

<!--en:d880db0d-->
### Noyaux et estimateur de Nadaraya-Watson

<!--en:bf1acd80-->
Étant donné un noyau de similarité positif $K(\mathbf{q}, \mathbf{k})$, tel que le noyau gaussien de *largeur de bande* $\sigma > 0$,

<!--en:1797c97f-->
la normalisation sur les clés conduit à l'*estimateur de Nadaraya-Watson* :

<!--en:515d2a21-->
Pour tout noyau strictement positif, l':eqref:`eq_nadaraya-watson` coïncide avec l'attention softmax de l':eqref:`eq_softmax_attention` associée au score $a(\mathbf{q}, \mathbf{k})
= \log K(\mathbf{q}, \mathbf{k})$. Pour le noyau gaussien, $a(\mathbf{q},
\mathbf{k}) = -\|\mathbf{q} - \mathbf{k}\|^2 / (2\sigma^2)$, ce qui redonne notre exemple initial lorsque $2\sigma^2 = 1$. Sous des conditions de régularité sur la densité et la fonction cible, lorsque $m \to \infty$ et $\sigma \to 0$ à une vitesse appropriée, $f(\mathbf{q})$ converge vers l'espérance conditionnelle $\mathbb{E}[y \mid \mathbf{q}]$ :cite:`mack1982weak`.

<!--en:85398a97-->
### La largeur de bande

<!--en:db1f1f8b-->
Pour observer comment la largeur de bande $\sigma$ gouverne l'estimateur, nous tirons $n = 40$ observations d'entraînement bruitées selon $y = 2\sin(x) + x + \epsilon$ avec $\epsilon
\sim \mathcal{N}(0, 1)$ sur $[0, 5)$ et évaluons les prédictions sur une grille fine.

<!--en:e296f2df-->
L'implémentation calcule toutes les distances par paires entre requêtes et clés, évalue le noyau gaussien, normalise chaque ligne de requête et multiplie par `y_train`.

<!--en:a5e6c63a-->
Lorsque $\sigma \to 0$, tout le poids se concentre sur le point d'entraînement le plus proche (interpolation au 1-plus-proche-voisin) ; lorsque $\sigma \to \infty$, tous les poids tendent vers $1/n$ (la moyenne empirique globale). Nous traçons ci-dessous les courbes pour $\sigma \in \{0.1, 0.5,
2.0\}$.

<!--en:7b82baf1-->
Une largeur de bande étroite ($\sigma = 0.1$) surapprend les étiquettes bruitées individuelles, tandis qu'une grande largeur de bande ($\sigma = 2.0$) lisse excessivement vers une droite horizontale. La valeur intermédiaire $\sigma = 0.5$ suit fidèlement la vraie courbe, sauf au voisinage des bords où tous les voisins se trouvent du même côté. En pratique, $\sigma$ peut être choisie par validation croisée par exclusion d'un exemple (leave-one-out), ce qui revient simplement à annuler la diagonale de la matrice de poids et à renormaliser ses lignes (exercice :exref:`ex_queries-keys-values-learned-metric`).

<!--en:14809aef-->
Plus généralement, $1/\sigma^2$ agit comme une température inverse multipliant les scores bruts $-\tfrac{1}{2}(q - k)^2$ avant le softmax. Amplifier les scores dilate les écarts entre paires et pousse le softmax vers une sélection one-hot ; réduire les scores comprime les écarts et rapproche le softmax d'une moyenne uniforme. Nous retrouverons ce même réglage de température dans l'attention par produit scalaire (:numref:`sec_attention-scoring-functions`).

<!--en:45db0849-->
## Les poids d'attention comme outil de diagnostic

<!--en:3e3b98d5-->
Comme chaque ligne de la matrice d'attention $\mathbf{A}$ est une distribution de probabilité sur les clés, représenter $\mathbf{A}$ sous forme de carte thermique montre quelles clés consulte chaque requête.

<!--en:d3a79b80-->
Pour $\sigma = 0.1$, le poids se concentre dans une étroite bande diagonale autour des entrées d'entraînement les plus proches ; pour $\sigma = 2.0$, le poids s'étale largement sur l'ensemble du jeu de données : aucun poids ne dépasse environ deux fois la valeur uniforme $1/40 = 0.025$ ; les plus élevés, autour de $0.05$, correspondent aux requêtes situées aux extrémités, dont les clés éloignées ne reçoivent encore qu'environ $0.002$.

<!--en:48cfc3c4-->
Deux mises en garde s'imposent lors de l'examen de cartes thermiques d'attention dans les réseaux profonds :

<!--en:12500eef-->
1. **Les poids montrent où regarde une couche, non ce qu'elle transmet :** une clé peut recevoir un poids d'attention élevé même si son vecteur de valeur est nul (comme $\mathbf{v}_2 = (0, 0)$ dans notre exemple vectoriel) ou appartient au noyau des projections situées en aval. Vérifier le rôle causal d'une tête exige des expériences interventionnelles (:numref:`sec_what-attention-computes`).

<!--en:b73e3f57-->
2. **Des noyaux fixes imposent une métrique de similarité statique :** dans l':eqref:`eq_nadaraya-watson`, chaque requête utilise la même distance euclidienne dans l'espace d'entrée. En modélisation de séquences, toutefois, la pertinence dépend du contexte et de la tâche : un verbe peut avoir besoin de son sujet syntaxique situé plusieurs jetons plus loin. Les couches d'attention apprises projettent donc les entrées dans des espaces entraînables de requêtes, de clés et de valeurs avant de calculer les scores.

<!--en:30ac03ff-->
## Résumé

<!--en:940d33e8-->
Le pooling par attention calcule une combinaison convexe de vecteurs de valeurs $\sum_i \alpha(\mathbf{q}, \mathbf{k}_i)\mathbf{v}_i$, dont les poids softmax $\alpha(\mathbf{q}, \mathbf{k}_i)$ interpolent de façon lisse entre la recherche exacte dans un dictionnaire et le pooling par moyenne uniforme. Contrairement à un état récurrent de taille fixe, l'attention accède directement à toutes les paires clé-valeur stockées selon une règle indépendante de leur nombre $m$, tandis que la mémoire de travail croît linéairement avec $m$. La régression à noyau de Nadaraya-Watson correspond à un pooling par attention muni d'un noyau fixe de similarité euclidienne dont la largeur de bande $\sigma$ joue le rôle d'une température du softmax gouvernant le compromis biais-variance. Bien que les cartes thermiques d'attention permettent de visualiser les alignements entre requêtes et clés, dépasser une distance fixe dans l'espace d'entrée exige des projections entraînables et des fonctions de score apprises.

<!--en:2294243a-->
## Exercices

<!--en:269b9cdf-->
1. **Moyenne de deux valeurs.** Soient $\mathbf{k}_1, \ldots,
   \mathbf{k}_m$ des clés orthonormées et prenons le score $a(\mathbf{q},
   \mathbf{k}) = \mathbf{q}^\top \mathbf{k}$ associé aux poids de l':eqref:`eq_softmax_attention`.
    1. Pour la requête $\mathbf{q} = c\,(\mathbf{k}_a + \mathbf{k}_b)$ avec $c > 0$, calculez les $m$ poids et montrez que la sortie tend vers $\tfrac{1}{2}(\mathbf{v}_a + \mathbf{v}_b)$ lorsque $c \to \infty$.
    1. Quelle valeur minimale doit prendre $c$ pour que les deux clés sélectionnées reçoivent au moins 99 % du poids total lorsque $m = 10$ ?
    1. Supposons maintenant les clés orthogonales avec $\|\mathbf{k}_b\| =
       2\,\|\mathbf{k}_a\|$. Trouvez une requête qui calcule à nouveau la moyenne de $\mathbf{v}_a$ et $\mathbf{v}_b$, et indiquez ce que renvoie à la place $\mathbf{q} = c\,(\mathbf{k}_a + \mathbf{k}_b)$ lorsque $c \to \infty$.

    *Adapté du cours CS224N de Stanford, [Assignment 4](https://web.stanford.edu/class/cs224n/assignments_w25/a4.pdf), problèmes 1(b) et 1(c).*
   :exlabel:`ex_queries-keys-values-average-two-values`

<!--en:60f4a429-->
1. [code] **Nombre effectif de clés.** Pour les poids $\alpha_i(q)$ associés à une requête, définissez le nombre effectif de clés par $n_{\textrm{eff}}(q) = 1 / \sum_i \alpha_i(q)^2$.
    1. Soient $y_i = g(x_i) + \epsilon_i$ des valeurs entachées d'un bruit indépendant de variance $s^2$, à clés fixées. Montrez que la variance de l'estimateur de l':eqref:`eq_nadaraya-watson` en $q$ vaut $s^2 / n_{\textrm{eff}}(q)$.
    1. Calculez $n_{\textrm{eff}}$ pour chaque requête de `x_val` à partir des poids renvoyés par `nadaraya_watson`, pour chaque largeur de bande de `sigmas`, et tracez les trois courbes. Tirez ensuite à nouveau le bruit de `y_train` 200 fois à `x_train` fixé, et comparez l'écart-type empirique de l'estimée en chaque requête à $1 / \sqrt{n_{\textrm{eff}}(q)}$.

<!--en:1878df0a-->
1. [code] **Le gradient de l'attention.** ● Supposons que $a(\mathbf{q},
   \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$ et que $\mathbf{k}_i =
   \mathbf{v}_i$ pour $i = 1, \ldots, m$. Notons $p(\mathbf{k}_i;
   \mathbf{q})$ la loi de probabilité sur les clés définie par la normalisation softmax de l':eqref:`eq_softmax_attention`.
    1. Démontrez que
       $$\nabla_{\mathbf{q}} \mathop{\textrm{Attention}}(\mathbf{q}, \mathcal{D}) = \textrm{Cov}_{p(\mathbf{k}_i; \mathbf{q})}[\mathbf{k}_i].$$
    1. Déduisez-en que cette jacobienne est semi-définie positive, et déterminez pour quelles bases de données elle est égale à la matrice nulle.
    1. Posons $\mathbf{q} = c\,\mathbf{u}$ pour une direction fixée $\mathbf{u}$ telle qu'exactement une clé atteigne le plus grand score $\mathbf{u}^\top \mathbf{k}_i$. Déterminez la limite de la jacobienne lorsque $c \to \infty$, et précisez ce qu'elle implique pour l'entraînement de la requête par descente de gradient.
    1. Vérifiez cette identité et cette limite par différenciation automatique sur une base de données aléatoire avec $m = 8$ et $d = 4$.

<!--en:c06772d1-->
1. [code] **La recherche pondérée vue comme récupération.** ● Construisez une base de données de $m$ clés tirées uniformément sur la sphère unité de $\mathbb{R}^{16}$, avec pour valeur $\mathbf{v}_i$ l'indicateur one-hot de l'indice $i$, et pondérez-les avec le noyau gaussien de largeur de bande $\sigma$ normalisé comme à l':eqref:`eq_nadaraya-watson`, de sorte que la sortie soit le vecteur des poids. Interrogez la base avec une copie bruitée $\mathbf{q} = \mathbf{k}_i +
   \boldsymbol{\epsilon}$ d'une clé stockée, où $\boldsymbol{\epsilon} \sim
   \mathcal{N}(\mathbf{0}, \tau^2 \mathbf{I})$.
    1. Montrez que le poids le plus élevé est attribué à la clé la plus proche de la requête pour tout $\sigma > 0$, de sorte que la largeur de bande ne change pas l'indice gagnant. Elle modifie en revanche la part du poids que capte le gagnant.
    1. En l'absence de bruit, le poids porté sur la bonne clé vaut
       $$\alpha_i = \frac{1}{1 + \sum_{j \neq i} \exp\big(-\|\mathbf{k}_i - \mathbf{k}_j\|^2 / 2\sigma^2\big)}.$$
       Approchez $\mathbf{k}_i^\top \mathbf{k}_j \approx 0$ pour des vecteurs unitaires aléatoires, d'où $\|\mathbf{k}_i - \mathbf{k}_j\|^2 \approx 2$, et établissez la largeur de bande à laquelle $\alpha_i$ descend à $0.9$ pour $m = 20$ et pour $m = 200$. Comment $\sigma$ doit-elle diminuer lorsque $m$ augmente ?
    1. Une recherche dont la sortie est exploitable par la couche suivante exige que l'essentiel du poids porte sur une seule clé, et non simplement la part majoritaire relative. Disons que la requête est récupérée lorsque $\alpha_i \geq 0.5$. Faites varier $\tau$ de $0$ à $1$ pour $m = 20$ et $m = 200$, en prenant pour chaque $m$ la largeur de bande établie en (b), et tracez l'exactitude de récupération en fonction de $\tau$. Calculez les poids via le softmax de l':eqref:`eq_softmax_attention` appliqué aux scores $-\|\mathbf{q} - \mathbf{k}_j\|^2 / 2\sigma^2$. Expliquez pourquoi augmenter $m$ réduit l'exactitude à $\tau$ fixé bien que la distance entre la requête et la bonne clé reste inchangée.

<!--en:c68ac9ce-->
1. [extended] **Une métrique apprise.** ● La régression à noyau munie d'une distance apprise :cite:`Weinberger.Tesauro.2007` remplace la similarité fixe de l':eqref:`eq_nadaraya-watson` par une similarité entraînable. Tirez $n = 200$ entrées $\mathbf{x}_i$ uniformément dans $[0, 5]^5$ et des étiquettes $y_i =
   2\sin(x_{i1}) + x_{i1} + \epsilon_i$ avec un bruit gaussien centré réduit, de sorte que seule la première coordonnée soit pertinente. Évaluez une requête face à une clé par
   $$a(\mathbf{q}, \mathbf{k}) = -\tfrac{1}{2} \|\mathbf{W}(\mathbf{q} - \mathbf{k})\|^2, \qquad \mathbf{W} = \textrm{diag}(w_1, \ldots, w_5),$$
   normalisez comme à l':eqref:`eq_softmax_attention`, et ajustez $\mathbf{W}$ sur l'erreur de validation croisée par exclusion d'un exemple, dans laquelle l'estimée en $\mathbf{x}_i$ exclut la paire $(\mathbf{x}_i, y_i)$. Mesurez l'erreur de test sur $1000$ nouvelles entrées par rapport à la fonction sans bruit.
    1. Ajustez le noyau isotrope $w_1 = \cdots = w_5 = 1/\sigma$ par recherche sur grille en $\sigma$.
    1. En partant de la solution isotrope, ajustez les cinq facteurs d'échelle par descente de gradient. Comparez les échelles apprises à la pertinence de chaque coordonnée, et l'erreur de test à celle du noyau isotrope ainsi qu'à celle d'un oracle n'utilisant que la première coordonnée à sa meilleure largeur de bande.
    1. Comparez les erreurs par exclusion d'un exemple des métriques apprise et oracle à leurs erreurs de test, puis répétez la comparaison pour $n = 1000$. Qu'indique ce résultat quant à l'apprentissage d'une similarité à partir d'un échantillon fini ?
    1. Une matrice pleine $\mathbf{W} \in \mathbb{R}^{5 \times 5}$ projette les requêtes et les clés par la même application linéaire, tandis que l'attention apprise les projette par des matrices distinctes $\mathbf{W}_q$ et $\mathbf{W}_k$. Énoncez deux propriétés du score $a$ que garantit l'application partagée et que font perdre des applications distinctes.
   :exlabel:`ex_queries-keys-values-learned-metric`

<!--en:afed111e-->
[Discussions](https://d2l.discourse.group/t/36768)

<!--en:8f9a1575-->
Requêtes, clés et valeurs : du lissage non paramétrique à l'attention<br>**recherche différentiable · combinaisons convexes · régression à noyau de Nadaraya-Watson · largeur de bande comme température**

<!--en:19722da5-->
::: {.slide title="Pourquoi un état récurrent de taille fixe perd le contexte ancien"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:ba2c0c99-->
- **Écart concret de capacité :** dans un modèle à l'échelle de GPT-2 small ($d = 768$) lisant $n = 1{,}024$ jetons, les représentations des jetons contiennent $1{,}024 \times 768 = 786{,}432$ nombres, alors qu'un état récurrent n'en retient que $768$.

<!--en:e16a9f13-->
- **Résumé prématuré :** un RNN écrit $\mathbf{h}_t$ au pas $t$ sans savoir si le jeton $t$ sera nécessaire $900$ pas plus loin.

<!--en:0c1cf627-->
- **L'alternative de la base de données :** stocker tels quels les $m$ enregistrements en mémoire $O(md)$ et n'extraire les valeurs pertinentes qu'à l'arrivée d'une **requête**.

<!--en:3cf4ad1d-->
::: {.slide title="Pourquoi une recherche exacte en base de données n'est pas entraînable"}

<!--en:aaa3d47e-->
[De la recherche stricte à la recherche pondérée]{.kicker}

<!--en:71d62326-->
- **Recherche stricte discontinue :** étant donné $\mathcal{D} = \{(2, 10), (5, 20)\}$, la requête exacte $q = 5$ renvoie $20$, tandis que $q = 4$ ne trouve aucune correspondance (ou saute brusquement au point médian $q = 3.5$).

<!--en:f70c40a8-->
- **Gradient nul partout :** comme une fonction en escalier constante par morceaux est plate hors des sauts, sa dérivée par rapport aux requêtes et aux clés est nulle presque partout.

<!--en:6e412a61-->
- **Relaxation différentiable :** évaluer *chaque* clé face à la requête et renvoyer une moyenne lisse, pondérée par softmax, de toutes les valeurs stockées.

<!--en:2632b703-->
::: {.slide title="Exemple détaillé : recherche pondérée sur deux scalaires"}

<!--en:a94b2d66-->
[Recherche pondérée scalaire]{.kicker}

<!--en:d404a4e6-->
- **Score par opposé de la distance au carré :** pour la requête $q = 4$, les clés $k_1 = 2$ et $k_2 = 5$ obtiennent les scores $a_1 = -(4-2)^2 = -4$ et $a_2 = -(4-5)^2 = -1$.

<!--en:18b31f9b-->
- **Normalisation par softmax :** prendre l'exponentielle puis diviser par $e^{-4} + e^{-1}$ donne les poids $\alpha_1 \approx 0.047$ et $\alpha_2 \approx 0.953$.

<!--en:bb71774c-->
- **Somme convexe des valeurs :**
  $$\textrm{Attention}(q=4, \mathcal{D}) = 0.047(10) + 0.953(20) \approx 19.53$$

<!--en:76aca579-->
::: {.slide title="Formaliser le pooling par attention sur des vecteurs"}

<!--en:6f14e397-->
[Formulation mathématique]{.kicker}

<!--en:b478bf3a-->
- **Pooling par attention :** sur $m$ enregistrements $\mathcal{D} = \{(\mathbf{k}_i, \mathbf{v}_i)\}_{i=1}^m$ avec $\mathbf{q}, \mathbf{k}_i \in \mathbb{R}^d$ et $\mathbf{v}_i \in \mathbb{R}^{d_v}$ :
  $$\textrm{Attention}(\mathbf{q}, \mathcal{D}) \stackrel{\textrm{def}}{=} \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i \in \mathbb{R}^{d_v}$$

<!--en:662164db-->
- **Contrainte du simplexe :** $\alpha(\mathbf{q}, \mathbf{k}_i) \ge 0$ et $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i) = 1$, ce qui confine la sortie à l'enveloppe convexe de $\{\mathbf{v}_i\}$.

<!--en:cc17b57a-->
- **Spectre d'interpolation :** des poids one-hot $\mathbf{e}_{i^*}$ redonnent la recherche exacte ; des poids uniformes $1/m$ redonnent le pooling par moyenne.

<!--en:5f49820d-->
::: {.slide title="Des scores de compatibilité aux poids du softmax"}

<!--en:50e125bc-->
[Normalisation par softmax]{.kicker}

<!--en:e5d08fee-->
- **Application softmax :** tout score réel de compatibilité $a(\mathbf{q}, \mathbf{k}_i) \in \mathbb{R}$ est projeté sur le simplexe par :
  $$\alpha(\mathbf{q}, \mathbf{k}_i) = \frac{\exp(a(\mathbf{q}, \mathbf{k}_i))}{\sum_{j=1}^m \exp(a(\mathbf{q}, \mathbf{k}_j))}$$

<!--en:075e24ce-->
- **Invariance par translation :** ajouter une constante $c(\mathbf{q})$ indépendante de la clé à tous les scores s'élimine, de sorte que les poids ne dépendent que des écarts $a_j - a_i$.

<!--en:1e29dadc-->
- **Stabilité numérique :** soustraire $M = \max_j a_j$ majore tous les exposants par $0$, évitant tout dépassement ou soupassement en $0/0$.

<!--en:4c94dd5e-->
::: {.slide title="Exemple détaillé : recherche vectorielle pondérée dans le plan"}

<!--en:3a19eee9-->
[Recherche vectorielle 2D]{.kicker}

<!--en:f017ce4e-->
- **Requête $\mathbf{q} = (1, 1)$ sur 3 enregistrements :** sous $s_i = -\|\mathbf{q} - \mathbf{k}_i\|^2$, les clés $(1,1)$, $(2,1)$ et $(0,0)$ obtiennent les scores $0, -1, -2$ et reçoivent les poids $(0.67, 0.24, 0.09)$.

<!--en:69cf01b8-->
- **Engagement partiel :** même la correspondance exacte $\mathbf{k}_1 = \mathbf{q}$ ne capte que $67\%$ du poids tant que les scores ne sont pas amplifiés.

<!--en:7133a94c-->
- **Dilution par une valeur nulle :** l'enregistrement 2 a pour valeur $\mathbf{v}_2 = (0, 0)$, qui n'ajoute rien à la somme mais absorbe $24\%$ du poids et attire $\mathbf{o} \approx (1.03, 2.09)$ vers l'origine.

<!--en:f8207474-->
::: {.slide title="Point de vue géométrique : enveloppe convexe des valeurs"}

<!--en:5931bd17-->
[Géométrie de l'attention]{.kicker}

<!--en:df99adcc-->
- **Invariant d'enveloppe convexe :** comme $\alpha_i \ge 0$ et $\sum_{i=1}^m \alpha_i = 1$, la sortie $\mathbf{o}$ demeure strictement confinée à l'enveloppe convexe de $\{\mathbf{v}_1, \ldots, \mathbf{v}_m\}$ (le triangle de sommets $(1,3)$, $(0,0)$ et $(4,1)$).

<!--en:796dea6f-->
- **L'amplification des scores accentue la sélection :** multiplier tous les scores par $10$ (vers $0, -10, -20$) concentre $99.995\%$ du poids sur $\mathbf{k}_1$, attirant $\mathbf{o}$ sur le sommet $\mathbf{v}_1 = (1, 3)$.

<!--en:c6e49d00-->
- **Aucune extrapolation :** l'attention softmax interpole entre les valeurs stockées ; elle ne peut jamais produire un point extérieur à leur enveloppe convexe.

<!--en:17b93f41-->
![La recherche pondérée transforme les scores en poids du simplexe et renvoie un point intérieur au triangle des valeurs.](../img/mdl-attention-soft-lookup.svg){.nostretch width=100%}

<!--en:06a0b949-->
::: {.slide title="Indépendance à la longueur et croissance linéaire de la mémoire"}

<!--en:d94bd695-->
[Passage à l'échelle système]{.kicker}

<!--en:7bb3bd85-->
- **Règle indépendante de la longueur :** l'opérateur de pooling par attention $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\mathbf{v}_i$ ne possède aucun paramètre lié à la longueur de contexte $m$.

<!--en:eab48098-->
- **Mémoire clé-valeur linéaire :** à $m = 1{,}024$ dans GPT-2 small ($d = 768, H = 12, d_h = 64$), une tête stocke $2 \times 1{,}024 \times 64 = 131{,}072$ flottants ($1.57\text{M}$ de flottants sur $12$ têtes, contre $768$ dans un RNN).

<!--en:37b42a74-->
- **Accès direct en 1 saut :** le jeton $m$ évalue directement le jeton $1$ via $\alpha(\mathbf{q}_m, \mathbf{k}_1)$ sans compression récurrente.

<!--en:c1dcc233-->
::: {.slide title="Précurseur classique : la régression de Nadaraya-Watson"}

<!--en:1e32c07a-->
[Statistique non paramétrique (1964)]{.kicker}

<!--en:11a552e8-->
Bien avant l'apprentissage profond, Nadaraya (1964) et Watson (1964) ont formulé la régression non paramétrique comme un pooling par attention sur un jeu d'entraînement $\{(x_i, y_i)\}_{i=1}^n$ :

<!--en:9bcfebbb-->
- **Identification à une base de données :** les entrées d'entraînement $x_i$ jouent le rôle de **clés**, les étiquettes $y_i$ celui de **valeurs**, et le point de test $q$ celui de **requête**.

<!--en:6654a09a-->
- **Équivalence avec l'attention softmax :** pour tout noyau strictement positif $K(q, k) > 0$, normaliser $K(q, x_i)$ sur les clés équivaut exactement à une attention softmax de score $a(q, k) = \log K(q, k) = -\|q - k\|^2 / (2\sigma^2)$.

<!--en:74878e44-->
- **Consistance statistique :** lorsque $n \to \infty$ et que la largeur de bande $\sigma \to 0$ à une vitesse appropriée, $f(q)$ converge vers la véritable espérance conditionnelle $\mathbb{E}[y \mid x = q]$.

<!--en:ea41f332-->
::: {.slide title="Banc d'essai synthétique et implémentation vectorisée"}

<!--en:a4fbb6b9-->
[Implémentation en code]{.kicker}

<!--en:4a322a49-->
Tirage de $n = 40$ observations bruitées selon $y = 2\sin(x) + x + \epsilon$ avec $\epsilon \sim \mathcal{N}(0, 1)$ sur $[0, 5)$ et calcul de toutes les distances requête-clé par diffusion :

<!--en:5bdf5176-->
- **Matrice des distances par diffusion :** `x_val[:, None] - x_train[None, :]` diffuse `(50, 1)` face à `(1, 40)` pour former la matrice `(50, 40)` des différences $q - k_i$.

<!--en:5af0a447-->
- **Normalisation par ligne :** `k / k.sum(1, keepdims=True)` normalise chaque ligne de requête sur les $40$ clés, et `attention_w @ y_train` calcule les $50$ prédictions en un seul produit matrice-vecteur.

<!--en:eff5268f-->
::: {.slide title="Comment la largeur de bande règle le compromis biais-variance"}

<!--en:76c7c8c5-->
[Visualisation de l'estimateur]{.kicker}

<!--en:9a99010a-->
- **Largeur de bande étroite ($\sigma = 0.1$) :** faible biais, forte variance ; le poids se concentre sur le point d'entraînement le plus proche ($\to$ interpolation 1-PPV lorsque $\sigma \to 0$), suivant chaque pic de bruit.

<!--en:b23941eb-->
- **Intermédiaire ($\sigma = 0.5$) :** suit fidèlement la vraie courbe $2\sin(x) + x$ à l'intérieur du domaine, ne décrochant qu'au voisinage des bords où tous les voisins sont du même côté.

<!--en:95e1c9f2-->
- **Grande largeur de bande ($\sigma = 2.0$) :** fort biais, faible variance ; les poids s'aplatissent vers $1/n$, lissant excessivement vers la moyenne empirique globale $\bar{y}$.

<!--en:be3c1440-->
::: {.slide title="La largeur de bande comme température inverse du softmax"}

<!--en:7b16e109-->
[Le réglage de sélectivité]{.kicker}

<!--en:0de8192f-->
- **Variance inverse comme température ($\beta = 1/\sigma^2$) :**
  $$\alpha_i(q) = \mathrm{softmax}_i\!\left(\frac{1}{\sigma^2} \cdot \left(-\frac{1}{2}\|q - k_i\|^2\right)\right)$$

<!--en:b5341294-->
- **Basse température ($\sigma \to 0$, grand $1/\sigma^2$) :** dilate les écarts de score $\Delta a / \sigma^2 \to \infty$, poussant le softmax vers une sélection **argmax one-hot**.

<!--en:7f9e7b88-->
- **Haute température ($\sigma \to \infty$, petit $1/\sigma^2$) :** comprime les écarts de score vers zéro, poussant les poids vers une moyenne **uniforme en $1/n$** (faire passer $\sigma: 2.0 \to 0.1$ multiplie les écarts de score par $400\times$).

<!--en:69afbca0-->
::: {.slide title="Nombre effectif de clés et variance de l'estimateur"}

<!--en:94526b3d-->
[Diagnostics statistiques]{.kicker}

<!--en:e66a440c-->
Combien de clés contribuent effectivement à la prédiction d'une requête ? Si $y_i = g(x_i) + \epsilon_i$ avec un bruit d'observation indépendant $\textrm{Var}(\epsilon_i) = s^2$, la variance conditionnelle de l'estimée par attention vérifie :

<!--en:2bcca72a-->
- **Taille d'échantillon effective $n_{\textrm{eff}}(q) \in [1, n]$ :** mesure combien de valeurs d'entraînement sont effectivement moyennées en la requête $q$.

<!--en:cb736376-->
- **Limite one-hot ($\sigma \to 0$) :** $\sum_i \alpha_i^2 = 1$ $\to$ $n_{\textrm{eff}}(q) = 1$, laissant intacte la pleine variance de bruit $s^2$ d'une observation unique.

<!--en:bc572e8a-->
- **Limite uniforme ($\sigma \to \infty$) :** $\alpha_i = 1/n$ $\to$ $\sum_i \alpha_i^2 = 1/n$ $\to$ $n_{\textrm{eff}}(q) = n$, réduisant la variance du bruit à $s^2/n$.

<!--en:fec6abe7-->
::: {.slide title="Inspecter les cartes thermiques des poids d'attention"}

<!--en:9b77dc58-->
[Diagnostics visuels]{.kicker}

<!--en:7eb06795-->
- **Matrice stochastique par lignes :** chaque ligne de $\mathbf{A} \in \mathbb{R}^{n_q \times n_k}$ est une distribution de probabilité sur les clés pour une requête donnée.

<!--en:f2c95b23-->
- **Bande diagonale à $\sigma = 0.1$ :** lorsque requêtes et clés sont triées, une fine crête diagonale apparaît où chaque requête ne consulte que $2$ à $3$ clés locales.

<!--en:97515ffb-->
- **Nappe diffuse à $\sigma = 2.0$ :** la masse de probabilité s'étale sur presque toutes les $40$ clés, dépassant à peine le double du niveau uniforme $1/40 = 0.025$ (pic $\approx 0.05$ aux bords).

<!--en:7316f363-->
::: {.slide title="Piège 1 : requêtes hors domaine et soupassement"}

<!--en:48ee3cb6-->
[Pièges numériques et statistiques]{.kicker}

<!--en:67310bb4-->
- **Saturation sur l'enveloppe convexe :** lorsque $q \to \infty$ hors de $[0, 5)$, la clé de bord la plus proche $x_{\max}$ domine toutes les autres, d'où $f(q) \to y_{\max}$ (asymptote horizontale incapable de suivre une tendance linéaire).

<!--en:703af4ae-->
- **Soupassement en float32 vers `NaN` :** pour $q = 15, \sigma = 0.5$, l'exposant $-(q - x_i)^2/(2\sigma^2) < -200$ provoque un soupassement en `float32` $\exp(-200) \to 0.0$, de sorte que `k / k.sum()` évalue `0.0 / 0.0 = NaN`.

<!--en:dc5c02ee-->
- **Remède :** passer directement les log-scores $-(q - k_i)^2/(2\sigma^2)$ à un `softmax` soustrayant le maximum.

<!--en:04547451-->
::: {.slide title="Piège 2 : pourquoi noyaux fixes et cartes thermiques trompent"}

<!--en:b088e25c-->
[Limites d'interprétabilité et de modélisation]{.kicker}

<!--en:061bb831-->
Avant de construire des couches d'attention profondes, garder à l'esprit deux limites fondamentales du pooling à noyau fixe :

<!--en:79b7426d-->
- **1. Les poids d'attention montrent *où* regarde une couche, non *ce qu'*elle transmet :** dans l'exemple vectoriel en 2D, la clé $\mathbf{k}_2 = (2, 1)$ captait $24\%$ du poids d'attention alors que sa valeur $\mathbf{v}_2 = (0, 0)$ ne transmettait rien. Dans un réseau profond, un jeton fortement pondéré dont la valeur appartient au noyau des projections aval a un effet causal nul.

<!--en:55652c32-->
- **2. Une métrique fixe sur l'espace d'entrée ignore la pertinence syntaxique ou métier :** Nadaraya-Watson mesure la distance euclidienne $\|q - k\|^2$ sur les coordonnées brutes avec une unique largeur de bande isotrope $\sigma$.

<!--en:5734ac5e-->
- **Pourquoi les réseaux profonds apprennent des projections :** en langue ou en vision, un verbe cherchant son sujet ou un pronom cherchant son antécédent a besoin de **projections apprises de requêtes, de clés et de valeurs** ($\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$) pour que la tâche définisse la similarité.

<!--en:254c6e82-->
::: {.slide title="Vérification des acquis : recherche pondérée, largeur de bande et échelle"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:793a3cfa-->
Résoudre ces trois questions à partir des équations de l'attention softmax :

<!--en:6c0b2326-->
1. **Division par deux de la largeur de bande :** pour la largeur de bande $\sigma$, deux clés reçoivent des poids d'attention dans le rapport $\alpha_1 / \alpha_2 = 2 : 1$. Si l'on divise la largeur de bande par deux vers $\sigma / 2$, quel devient le nouveau rapport des poids $\alpha_1' / \alpha_2'$ ?

<!--en:1047c934-->
2. **Moyenne sur des clés orthonormées :** soient $\mathbf{k}_1, \ldots, \mathbf{k}_m$ orthonormées avec le score de produit scalaire $a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$. Que devient la sortie d'attention pour la requête $\mathbf{q} = c\,(\mathbf{k}_1 + \mathbf{k}_2)$ lorsque $c \to \infty$ ?

<!--en:9657b2e1-->
3. **Annulation du gradient par rapport à la requête :** lorsque $c \to \infty$ et que $\boldsymbol{\alpha}$ converge vers un vecteur one-hot porté par une unique clé gagnante, qu'advient-il du gradient $\nabla_{\mathbf{q}} \textrm{Attention}(\mathbf{q}, \mathcal{D})$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:70cf0cc0-->
1. **$16 : 1$.** Diviser $\sigma$ par deux multiplie $1/\sigma^2$ par $4$, de sorte que l'écart de score $\Delta$ devient $4\Delta$ et $e^{4\Delta} = (e^\Delta)^4 = 2^4 = 16$.

<!--en:81265ac4-->
2. **Elle converge vers $\frac{1}{2}(\mathbf{v}_1 + \mathbf{v}_2)$.** Les clés $1$ et $2$ arrivent ex æquo au score $c$ tandis que toutes les autres valent $0$ ; leurs poids tendent donc chacun vers $e^c / (2e^c + m - 2) \to 1/2$.

<!--en:6324fae3-->
3. **Il s'annule ($\to \mathbf{0}$).** Dès qu'une seule clé porte le poids $1$, de petites perturbations de $\mathbf{q}$ ne modifient presque plus les poids, saturant la jacobienne du softmax.

<!--en:7e5ca085-->
::: {.slide title="Résumé : recherche clé-valeur différentiable"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:33942d70-->
- **Pooling convexe pondéré :** $\textrm{Attention}(\mathbf{q}, \mathcal{D}) = \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i$ avec $\boldsymbol{\alpha} \in \Delta^{m-1}$.

<!--en:3ab4e260-->
- **Température et clés effectives :** la largeur de bande $\sigma$ interpole entre le plus proche voisin ($\sigma \to 0, n_{\textrm{eff}} \to 1$) et la moyenne uniforme ($\sigma \to \infty, n_{\textrm{eff}} \to m$).

<!--en:646fd4d6-->
- **Stabilité par soustraction du maximum :** soustraire $m(\mathbf{q}) = \max_j a(\mathbf{q}, \mathbf{k}_j)$ évite le soupassement en `0/0 = NaN`.
