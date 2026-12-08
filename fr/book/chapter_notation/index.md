<!--en:168ab129-->
# Notation

<!--en:dbaf2a9a-->
Une notation claire et cohérente facilite considérablement le lien entre les idées mathématiques et le code tout au long d'un ouvrage qui couvre l'algèbre linéaire, l'analyse, les probabilités, l'optimisation et les architectures neuronales modernes. Dans tout ce livre, nous respectons une hiérarchie typographique uniforme : les lettres minuscules en italique ($x$) désignent des scalaires, les lettres minuscules en gras ($\mathbf{x}$) des vecteurs, les lettres majuscules en gras ($\mathbf{X}$) des matrices, les lettres majuscules sans empattement ($\mathsf{X}$) des tenseurs d'ordre supérieur, les lettres calligraphiques ($\mathcal{X}$) des ensembles et les lettres majuscules en italique ($X$) des variables aléatoires.

<!--en:3a7674bd-->
Dans les listes de référence ci-dessous, l'article indéfini *« un »* ou *« une »* signale une convention typographique générale (par exemple, « $x$ : un scalaire » signifie que les lettres minuscules en italique représentent généralement des scalaires), tandis que l'article défini *« le »*, *« la »* ou *« l' »* indique un symbole doté d'une signification fixe précise, comme « $\mathbb{R}$ : l'ensemble des nombres réels ».

<!--en:38fc2576-->
Comme l'alphabet est fini, quelques lettres usuelles portent plus d'un sens selon le sous-domaine. Dans tous les cas, la forme syntaxique et le contexte du symbole lèvent toute ambiguïté : par exemple, la fonction sigmoïde $\sigma(\cdot)$ prend un argument entre parenthèses, un écart-type $\sigma_X$ porte une variable aléatoire en indice, une valeur singulière $\sigma_i(\mathbf{X})$ est indicée et appliquée à une matrice, et le calendrier de bruit $\sigma_t$ d'un modèle de diffusion est indicé par le temps $t$. Nous signalons explicitement les ambiguïtés éventuelles ci-dessous. Les chapitres qui introduisent un vocabulaire spécialisé plus étendu s'ouvrent également par un tableau de notations dédié, notamment pour l'optimisation (:numref:`tab_mdl-opt-notation`), la théorie de l'information (:numref:`tab_mdl-it-notation`), la dynamique (:numref:`tab_mdl-dyn-notation`), l'apprentissage par renforcement (:numref:`tab_rl_notation`), les réseaux antagonistes génératifs (:numref:`tab_gan_notation`) et les modèles de diffusion (:numref:`tab_diffusion-notation`). Les dernières sections de ce chapitre résument les notations fondamentales de plusieurs thèmes avancés.

<!--en:b543a219-->
## Objets numériques

<!--en:1553b069-->
* $x$ : un scalaire

<!--en:6f7adca9-->
* $\mathbf{x}$ : un vecteur (par défaut un vecteur colonne)

<!--en:9039f3bc-->
* $(x_1, \ldots, x_n)$ : le vecteur colonne d'éléments $x_1, \ldots, x_n$ écrit en ligne ; une ligne de matrice s'écrit de la même manière dans le fil du texte, comme dans « les lignes $(0, 1, 2)$ et $(3, 4, 5)$ »

<!--en:c4155746-->
* $\mathbf{X}$ : une matrice

<!--en:5382b6c0-->
* $\mathsf{X}$ : un tenseur possédant plus de deux axes

<!--en:a6b889b3-->
* $\mathbf{I}$ : la matrice identité de dimension déterminée par le contexte (une matrice carrée portant des $1$ sur la diagonale principale et des $0$ partout ailleurs)

<!--en:8a2976ff-->
* $\mathbf{0}$, $\mathbf{1}$ : les vecteurs composés uniquement de zéros et uniquement de uns, de dimension déterminée par le contexte

<!--en:e6f5ea3a-->
* $x_i$ : le $i^\textrm{th}$ élément du vecteur $\mathbf{x}$

<!--en:fba12516-->
* $x_{ij}$, $[\mathbf{X}]_{i,j}$ : l'élément de la matrice $\mathbf{X}$ situé à la ligne $i$ et à la colonne $j$

<!--en:fcd1b3c7-->
## Théorie des ensembles

<!--en:66d52d87-->
* $\mathcal{X}$ : un ensemble

<!--en:53f0b6d2-->
* $\mathbb{R}$ : l'ensemble des nombres réels

<!--en:0bb19b3c-->
* $\mathbb{R}^n$ : l'ensemble des vecteurs réels de dimension $n$

<!--en:a77cb2f0-->
* $\mathbb{R}^{a\times b}$ : l'ensemble des matrices réelles à $a$ lignes et $b$ colonnes

<!--en:2af64644-->
* $|\mathcal{X}|$ : le cardinal (nombre d'éléments) de l'ensemble $\mathcal{X}$

<!--en:add2aa69-->
* $\mathcal{A}\cup\mathcal{B}$ : la réunion des ensembles $\mathcal{A}$ et $\mathcal{B}$

<!--en:288bba92-->
* $\mathcal{A}\cap\mathcal{B}$ : l'intersection des ensembles $\mathcal{A}$ et $\mathcal{B}$

<!--en:b3f689c6-->
* $\mathcal{A}\setminus\mathcal{B}$ : la différence ensembliste (les éléments de $\mathcal{A}$ qui n'appartiennent pas à $\mathcal{B}$)

<!--en:c7827ae0-->
## Fonctions et opérateurs

<!--en:fb5d3c14-->
* $f(\cdot)$ : une fonction

<!--en:e82af5d0-->
* $\log(\cdot)$ : le logarithme népérien (de base $e$)

<!--en:d1fa7655-->
* $\log_2(\cdot)$ : le logarithme en base $2$

<!--en:102e2f62-->
* $\exp(\cdot)$ : la fonction exponentielle

<!--en:75fcc17d-->
* $\sigma(\cdot)$ : la fonction sigmoïde logistique, $\sigma(x) = 1/(1 + e^{-x})$

<!--en:3108b61c-->
* $\mathrm{softmax}(\mathbf{o})$ : le vecteur softmax d'éléments $\exp(o_i) / \sum_j \exp(o_j)$

<!--en:5be09752-->
* $\mathbf{1}(\cdot)$ : la fonction indicatrice, égale à $1$ lorsque son argument booléen est vrai et à $0$ sinon (elle se distingue du vecteur de uns $\mathbf{1}$ par la présence d'un argument)

<!--en:734d3617-->
* $\operatorname{argmax}_x f(x)$, $\operatorname{argmin}_x f(x)$ : une valeur de $x$ qui maximise ou minimise $f(x)$

<!--en:83e60b16-->
* $\sum$ : la somme sur une collection d'éléments

<!--en:06207a7e-->
* $\prod$ : le produit sur une collection d'éléments

<!--en:dcdf5e98-->
* $O(\cdot)$ : un majorant asymptotique à un facteur constant près, par exemple un coût en $O(n^2)$ opérations

<!--en:6fe9b800-->
* $\propto$ : proportionnel à (les deux membres diffèrent d'un facteur constant indépendant de la variable considérée)

<!--en:1a4dc64e-->
* $\stackrel{\textrm{def}}{=}$ : l'égalité par définition du symbole figurant dans le membre de gauche

<!--en:24e95e8f-->
## Algèbre linéaire

<!--en:2b69e940-->
* $(\cdot)^\top$ : la transposée d'un vecteur ou d'une matrice

<!--en:8e257c98-->
* $\mathbf{X}^{-1}$ : l'inverse de la matrice carrée $\mathbf{X}$

<!--en:f758a663-->
* $\mathbf{X}^{+}$ : la pseudo-inverse de Moore-Penrose de la matrice $\mathbf{X}$

<!--en:8069dc7a-->
* $\langle \mathbf{x}, \mathbf{y} \rangle$ : le produit scalaire des vecteurs $\mathbf{x}$ et $\mathbf{y}$, également noté $\mathbf{x}^\top \mathbf{y}$

<!--en:cc0f7397-->
* $\odot$ : le produit de Hadamard (élément par élément)

<!--en:2e0e7e5c-->
* $[\cdot, \cdot]$ : la concaténation de vecteurs ou de matrices

<!--en:f5af0971-->
* $\|\cdot\|_p$ : la norme $\ell_p$ d'un vecteur

<!--en:b1629f49-->
* $\|\cdot\|$ : la norme euclidienne ($\ell_2$)

<!--en:b6102a93-->
* $\|\mathbf{X}\|_2$ : la norme spectrale (ou norme d'opérateur) de la matrice $\mathbf{X}$, égale à sa plus grande valeur singulière

<!--en:59374292-->
* $\|\mathbf{X}\|_F$ : la norme de Frobenius de la matrice $\mathbf{X}$, égale à la norme $\ell_2$ de ses éléments

<!--en:c08cca10-->
* $\|\mathbf{X}\|_*$ : la norme nucléaire (ou norme trace) de la matrice $\mathbf{X}$, égale à la somme de ses valeurs singulières

<!--en:83a161a4-->
* $\operatorname{diag}(\mathbf{x})$ : la matrice diagonale portant les éléments du vecteur $\mathbf{x}$ sur sa diagonale principale

<!--en:67f2c341-->
* $\operatorname{rank}\mathbf{X}$, $\operatorname{tr}\mathbf{X}$, $\det\mathbf{X}$ : le rang, la trace et le déterminant de la matrice $\mathbf{X}$

<!--en:02170e28-->
* $\lambda_i$, $\lambda_{\max}(\mathbf{X})$ : une valeur propre d'une matrice carrée et la plus grande valeur propre d'une matrice symétrique $\mathbf{X}$

<!--en:e198b385-->
* $\sigma_i(\mathbf{X})$ : la $i^\textrm{th}$ plus grande valeur singulière de la matrice $\mathbf{X}$ (à ne pas confondre avec la fonction sigmoïde $\sigma(\cdot)$)

<!--en:26003fb6-->
* $\kappa(\mathbf{X})$ : le nombre de conditionnement de la matrice $\mathbf{X}$, égal au rapport entre sa plus grande et sa plus petite valeur singulière non nulle

<!--en:6381befc-->
* $\rho(\mathbf{X})$ : le rayon spectral d'une matrice carrée $\mathbf{X}$, égal au plus grand module (ou valeur absolue) parmi ses valeurs propres (à ne pas confondre avec le coefficient de corrélation $\rho(X, Y)$ ci-dessous)

<!--en:c322f183-->
* $\mathbf{X}\succeq 0$, $\mathbf{X}\succ 0$ : la matrice symétrique $\mathbf{X}$ est semi-définie positive ($\mathbf{X}\succeq 0$) ou définie positive ($\mathbf{X}\succ 0$)

<!--en:60cfb36d-->
## Calcul différentiel et intégral

<!--en:bdb91049-->
* $\frac{dy}{dx}$, $f'(x)$ : la dérivée de $y$ par rapport à $x$ et la dérivée de $f$ évaluée en $x$

<!--en:f952525c-->
* $\frac{\partial y}{\partial x}$ : la dérivée partielle de $y$ par rapport à $x$

<!--en:dcee0dfb-->
* $\nabla_{\mathbf{x}} y$ : le gradient du scalaire $y$ par rapport au vecteur $\mathbf{x}$

<!--en:33e03308-->
* $\mathbf{J}$, $\frac{\partial \mathbf{f}}{\partial \mathbf{x}}$ : la matrice jacobienne de la fonction à valeurs vectorielles $\mathbf{f}$ par rapport à $\mathbf{x}$

<!--en:fb49d508-->
* $\nabla^2 f$ : la matrice hessienne de $f$, contenant ses dérivées partielles d'ordre deux

<!--en:36e0899e-->
* $\nabla \cdot \mathbf{f}$, $\Delta f$ : la divergence du champ vectoriel $\mathbf{f}$ et le laplacien de la fonction scalaire $f$

<!--en:8785498d-->
* $\int_a^b f(x) \,dx$ : l'intégrale définie de $f$ entre $a$ et $b$ par rapport à $x$

<!--en:7704e7ef-->
* $\int f(x) \,dx$ : l'intégrale indéfinie (primitive) de $f$ par rapport à $x$

<!--en:41832806-->
## Probabilités et théorie de l'information

<!--en:f4e1706c-->
* $X$ : une variable aléatoire

<!--en:ff5c8c1d-->
* $P$ : une distribution de probabilité

<!--en:7c064ec6-->
* $X \sim P$ : la variable aléatoire $X$ suit la distribution $P$

<!--en:23431f0e-->
* $P(X=x)$ : la probabilité attribuée à l'événement selon lequel la variable aléatoire $X$ prend la valeur $x$

<!--en:3e1deb21-->
* $P(X \mid Y)$ : la distribution de probabilité conditionnelle de $X$ sachant $Y$

<!--en:e56da4d5-->
* $p(\cdot)$ : une fonction de densité de probabilité ou une fonction de masse de probabilité associée à la distribution $P$

<!--en:c24c492c-->
* $\mathbb{E}[X]$ : l'espérance de la variable aléatoire $X$

<!--en:ea850fe5-->
* $\mathbb{E}_{x \sim P}[f(x)]$ : l'espérance de $f(x)$ lorsque $x$ est tiré selon la distribution $P$

<!--en:cf0c9ffa-->
* $X \perp Y$ : les variables aléatoires $X$ et $Y$ sont statistiquement indépendantes

<!--en:a55dcb48-->
* $X \perp Y \mid Z$ : les variables aléatoires $X$ et $Y$ sont conditionnellement indépendantes sachant $Z$

<!--en:3fcde23b-->
* $\sigma$, $\sigma_X$ : un écart-type en général, et l'écart-type de la variable aléatoire $X$ en particulier

<!--en:ffbcd637-->
* $\textrm{Var}(X)$ : la variance de la variable aléatoire $X$, égale à $\sigma^2_X$

<!--en:b0dc3197-->
* $\textrm{Cov}(X, Y)$ : la covariance des variables aléatoires $X$ et $Y$

<!--en:c0c96095-->
* $\boldsymbol{\Sigma}$ : une matrice de covariance

<!--en:5956b357-->
* $\rho(X, Y)$ : le coefficient de corrélation de Pearson entre $X$ et $Y$, égal à $\frac{\textrm{Cov}(X, Y)}{\sigma_X \sigma_Y}$

<!--en:c7936b1c-->
* $\mathcal{N}(\mu, \sigma^2)$ : la loi gaussienne (normale) univariée de moyenne $\mu$ et de variance $\sigma^2$ ; $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ désigne sa forme multivariée

<!--en:72798c23-->
* $H(X)$, $h(X)$ : l'entropie de Shannon d'une variable aléatoire discrète $X$ et l'entropie différentielle d'une variable aléatoire continue $X$

<!--en:b99715fd-->
* $I(X; Y)$ : l'information mutuelle entre les variables aléatoires $X$ et $Y$

<!--en:0509fe36-->
* $D_{\textrm{KL}}(P\|Q)$ : la divergence de Kullback-Leibler (KL), ou entropie relative, de la distribution $P$ par rapport à la distribution $Q$

<!--en:1927e1b8-->
## Données, modèles et entraînement

<!--en:a07a11bd-->
* $n$ : le nombre d'exemples dans un jeu de données

<!--en:03fa9b0e-->
* $d$ : le nombre de caractéristiques d'entrée (dimension d'un exemple)

<!--en:16ce3abd-->
* $\mathbf{x}^{(i)}$, $y^{(i)}$ : le vecteur de caractéristiques et l'étiquette cible du $i^\textrm{th}$ exemple

<!--en:0107d01d-->
* $\mathcal{D}$ : un jeu de données, tel que $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$

<!--en:75138db0-->
* $\mathbf{X} \in \mathbb{R}^{n \times d}$ : une matrice de design ou matrice de mini-lot, organisée à raison d'un exemple par ligne

<!--en:7a656ac6-->
* $\mathcal{B}$ : un mini-lot d'exemples, de taille $|\mathcal{B}|$

<!--en:c096f8d5-->
* $\hat{y}$ : la prédiction par un modèle de la cible $y$

<!--en:63bf8d44-->
* $\mathbf{w}$, $b$ : le vecteur de poids et le biais scalaire d'un modèle linéaire

<!--en:288190d2-->
* $\mathbf{W}^{(\ell)}$, $\mathbf{b}^{(\ell)}$ : la matrice de poids et le vecteur de biais de la couche $\ell$, comme dans $\mathbf{W}^{(1)}$

<!--en:18bbe889-->
* $\theta$, $\boldsymbol{\theta}$ : les paramètres d'un modèle (notés en gras $\boldsymbol{\theta}$ lorsqu'ils sont regroupés en un seul vecteur)

<!--en:e3d2f287-->
* $l$, $\ell$ : une fonction de perte par exemple

<!--en:c50e10e7-->
* $L$ : la perte empirique moyennée sur un jeu de données ou un mini-lot

<!--en:bcd6dd8e-->
* $\eta$ : le taux d'apprentissage (taille du pas) d'un optimiseur fondé sur le gradient

<!--en:08a8c7c8-->
* $\lambda$ : l'intensité de régularisation d'une pénalité $\ell_2$ de décroissance des poids $\frac{\lambda}{2}\|\mathbf{w}\|^2$

<!--en:77407414-->
* $t$, $T$ : un pas de temps discret ou continu $t$ et la longueur totale $T$ d'une séquence

<!--en:6bdec9b0-->
* $\mathbf{x}_t$, $\mathbf{h}_t$ : l'entrée et l'état caché au pas de temps $t$

<!--en:8eac3302-->
## Attention et transformeurs

<!--en:f1492a82-->
Ces symboles sont introduits dans le :numref:`chap_attention` et utilisés tout au long du :numref:`chap_transformers` ainsi que dans les chapitres qui s'appuient dessus.

<!--en:e1817408-->
* $\mathbf{q}$, $\mathbf{k}_i$, $\mathbf{v}_i$ : un vecteur de requête, ainsi que les vecteurs de clé et de valeur de l'élément $i$ (:numref:`sec_queries-keys-values`)

<!--en:0dc2f7fe-->
* $a(\mathbf{q}, \mathbf{k})$ : une fonction de score d'attention, telle que $\mathbf{q}^\top \mathbf{k} / \sqrt{d}$ pour l'attention par produit scalaire mis à l'échelle

<!--en:80c27aca-->
* $\alpha(\mathbf{q}, \mathbf{k}_i)$ : le poids d'attention attribué à la clé $i$, obtenu en appliquant la fonction softmax aux scores sur l'ensemble des clés

<!--en:53bf7480-->
* $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$ : les matrices empilées de $n$ requêtes, $m$ clés et $m$ valeurs (une par ligne), que l'attention par produit scalaire mis à l'échelle envoie sur $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d})\,\mathbf{V}$ (:numref:`sec_attention-scoring-functions`)

<!--en:f54ed6a4-->
* $d$, $d_v$ : la dimension (largeur) des requêtes et des clés ($d$), ainsi que celle des valeurs ($d_v$)

<!--en:3c50e9f1-->
* $H$, $d_h$ : le nombre de têtes d'attention et la dimension par tête, $d_h = d/H$ (:numref:`sec_multihead-attention`)

<!--en:c58b3d4a-->
## Modèles à espace d'états

<!--en:a2a7e4cc-->
Ces symboles sont introduits dans le :numref:`chap_modern_rnn`.

<!--en:5c0964d0-->
* $\mathbf{A}$, $\mathbf{B}$, $\mathbf{C}$, $D$ : la matrice de transition d'état, la projection d'entrée, la matrice de lecture de sortie et le terme de transmission directe (de saut) d'un modèle à espace d'états (:numref:`subsec_state-space`)

<!--en:b0759425-->
* $N$ : la dimension de l'état latent par canal

<!--en:403dc13d-->
* $\lambda_n$ : le $n^\textrm{th}$ élément diagonal (taux) d'une matrice d'état diagonale, dont la composante d'état correspondante décroît d'un facteur $e^{\Delta \lambda_n}$ par pas

<!--en:e3625723-->
* $\Delta$, $\Delta_t$ : la taille du pas de discrétisation (:numref:`subsec_zoh`) et sa contrepartie dépendante de l'entrée (sélective) dans Mamba (:numref:`sec_mamba`)

<!--en:c55e8f68-->
* $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ : un état récurrent matriciel mis à jour par des produits dyadiques $\mathbf{v}_t \mathbf{k}_t^\top$ et lu à l'aide d'une requête $\mathbf{q}_t$ (:numref:`sec_matrix-state`) ; la dimension des clés est ici notée $d_k$ aux côtés de la dimension des valeurs $d_v$

<!--en:34b5c20e-->
* $\beta_t$ : l'intensité d'écriture (taux d'apprentissage) de la règle de mise à jour delta (:numref:`sec_deltanet`)

<!--en:cbe6efec-->
## Apprentissage par renforcement

<!--en:c96e7fff-->
Ces symboles sont utilisés dans le :numref:`chap_reinforcement_learning` et le :numref:`chap_deep_rl` ; le :numref:`tab_rl_notation` en fournit la liste complète ainsi que la section où chaque symbole est défini.

<!--en:599d1165-->
* $\mathcal{S}$, $\mathcal{A}$ : l'espace d'états et l'espace d'actions

<!--en:001349d1-->
* $s_t$, $a_t$, $r_t$ : l'état, l'action et la récompense scalaire au pas de temps $t$

<!--en:44054002-->
* $P(s' \mid s, a)$ : le noyau de transition markovien donnant la probabilité de passer de l'état $s$ à l'état $s'$ sous l'action $a$

<!--en:06cd841a-->
* $r(s, a)$ : la récompense immédiate espérée lorsqu'on effectue l'action $a$ dans l'état $s$

<!--en:279ca80d-->
* $\gamma$ : le facteur d'actualisation, $\gamma \in [0, 1)$

<!--en:21544d8c-->
* $\tau$, $R(\tau)$ : une trajectoire $(s_0, a_0, r_0, s_1, \ldots)$ et son retour actualisé $R(\tau) = \sum_t \gamma^t r_t$

<!--en:ac408b2c-->
* $\pi(a \mid s)$ : une politique stochastique donnant la probabilité de choisir l'action $a$ dans l'état $s$ ; pour une politique déterministe, $\pi(s)$ désigne l'action choisie

<!--en:5f6b338a-->
* $\pi_\theta$, $J(\theta)$ : une politique paramétrée de paramètres $\theta$ et son retour actualisé espéré

<!--en:2e31653a-->
* $V^\pi(s)$, $Q^\pi(s, a)$ : la fonction de valeur d'état et la fonction de valeur état-action sous la politique $\pi$ (le retour espéré à partir de l'état $s$, et à partir de l'état $s$ après avoir effectué l'action $a$)

<!--en:a7e33bab-->
* $V^*$, $Q^*$ : la fonction de valeur d'état optimale et la fonction de valeur état-action optimale

<!--en:32e96a75-->
* $A^\pi(s, a)$ : la fonction d'avantage, $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$

<!--en:dc80fa03-->
* $\delta_t$ : l'erreur de différence temporelle (TD) au pas $t$

<!--en:c3a2bb6c-->
* $\epsilon$ : la probabilité d'exploration dans la sélection d'action $\epsilon$-gloutonne

<!--en:f351aaeb-->
## Réseaux antagonistes génératifs

<!--en:f1166b6a-->
Ces symboles relèvent du :numref:`chap_gans` ; le :numref:`tab_gan_notation` répertorie chaque symbole avec sa section de définition et les variantes usuelles de la littérature.

<!--en:4bbfd87f-->
* $p$, $q$, $m$ : la véritable densité des données, la densité modélisée par le générateur et leur mélange équilibré $m = \tfrac12(p + q)$

<!--en:823ac510-->
* $x \sim p$, $x' \sim q$ : un échantillon réel tiré de la distribution des données et un échantillon synthétique issu du générateur

<!--en:4d71ce16-->
* $y$ : l'étiquette binaire d'origine d'un échantillon ($y = 1$ pour les données réelles et $y = 0$ pour les échantillons générés)

<!--en:e87417c0-->
* $z$, $G$ : la variable latente de bruit et le réseau générateur, qui produit $x' = G(z)$

<!--en:36103bee-->
* $D$ : le logit de réalité fourni par le critique (ou le discriminateur), de sorte que $\sigma(D(x))$ représente la probabilité estimée que l'échantillon $x$ soit réel

<!--en:08d42f7f-->
* $V$ : la fonction de valeur du jeu minimax à perte logarithmique

<!--en:e8ec8891-->
* $\rho = p/q$, $\lambda = \log \rho$ : le rapport de vraisemblance (rapport de densités) et le logarithme du rapport de densités

<!--en:20f2df45-->
* $\eta = p/(p + q)$ : la probabilité a posteriori de classe optimale au sens de Bayes qu'un échantillon soit réel (notons qu'au sein du :numref:`chap_gans`, la taille du pas de l'optimiseur est notée $h$ plutôt que $\eta$)

<!--en:180c1813-->
* $f$, $D_f$ : une fonction de divergence et sa $f$-divergence associée

<!--en:2d61659e-->
* $\Phi$, $d_{\mathrm{Rp}}$ : l'objectif par appariement (relativiste) et sa valeur pour le critique optimal

<!--en:f0ad3ecb-->
* $\gamma$, $R_1$, $R_2$ : le poids de pénalisation du gradient ainsi que les pénalités de gradient centrées en zéro évaluées sur les données réelles ($R_1$) et sur les échantillons générés ($R_2$)

<!--en:29b79ea9-->
* $c$ : une variable de conditionnement, telle qu'une étiquette de classe ou une instruction générative textuelle

<!--en:f23c6307-->
## Modèles de diffusion

<!--en:03ec2647-->
Ces symboles relèvent du :numref:`chap_diffusion` et suivent les conventions du :numref:`chap_mdl-dynamics` (:numref:`tab_mdl-dyn-notation`). Dans tout cet ouvrage, nous adoptons un sens temporel unifié : les données propres se situent en $t = 0$, le bruit pur en $t = 1$, et les échantillonneurs génératifs intègrent à rebours de $t = 1$ jusqu'à $t = 0$. (Notons que certains articles sur le flow matching inversent cette convention ; voir :numref:`sec_diffusion-gaussian-paths`.) Le chapitre rassemble ses symboles, accompagnés des notations employées dans les articles de recherche, dans le :numref:`tab_diffusion-notation`.

<!--en:4467f835-->
* $\mathbf{x}_0$, $\boldsymbol{\epsilon}$ : un point de données propre et un vecteur de bruit gaussien standard indépendant, $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$

<!--en:e2a8f576-->
* $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}$ : l'état bruité à l'instant $t \in [0, 1]$ le long d'un chemin de probabilité gaussien

<!--en:cafaa6cb-->
* $\alpha_t$, $\sigma_t$ : les coefficients du calendrier de signal et de bruit le long du chemin (à distinguer d'un taux d'apprentissage ou de l'écart-type des données)

<!--en:65ffe1b2-->
* $\bar\alpha_t = \alpha_t^2$, $\beta(t)$ : le carré du coefficient de signal du chemin à préservation de la variance et son taux (:numref:`sec_diffusion-gaussian-paths`)

<!--en:fe3627af-->
* $k$, $T$, $\beta_k$ : un pas de la chaîne du DDPM, le nombre de pas et la variance ajoutée au pas $k$ (:numref:`sec_diffusion-gaussian-paths`)

<!--en:1806198a-->
* $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ : le logarithme du rapport signal sur bruit (log-SNR), qui décroît de façon monotone de $+\infty$ pour les données propres ($t=0$) à $-\infty$ pour le bruit pur ($t=1$)

<!--en:83b101f7-->
* $p_t$, $\nabla \log p_t$ : la densité marginale de $\mathbf{x}_t$ à l'instant $t$ et sa fonction de score

<!--en:871a4b2a-->
* $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol{\epsilon}}$ : les espérances a posteriori $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ et $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ prédites par un réseau de débruitage

<!--en:3d2c85b6-->
* $\mathbf{u}_t$, $\mathbf{u}_{\boldsymbol{\theta}}$, $\hat{\mathbf{u}}$ : le champ de vitesse du flot de probabilité qui transporte les échantillons le long du chemin, un réseau de neurones paramétré par $\boldsymbol{\theta}$ entraîné à l'approcher et la vitesse prédite par ce réseau

<!--en:1a3753de-->
* $\bar{\mathbf{x}} = \mathbf{x}_t / \alpha_t$, $\bar\sigma = \sigma_t / \alpha_t$ : les coordonnées dans lesquelles tout chemin gaussien s'écrit $\bar{\mathbf{x}} = \mathbf{x}_0 + \bar\sigma \boldsymbol{\epsilon}$ et dans lesquelles les échantillonneurs effectuent leurs pas (:numref:`sec_diffusion-integration`) ; la barre désigne ici la division par $\alpha_t$, et non le carré qu'elle représente dans $\bar\alpha_t = \alpha_t^2$

<!--en:90803d42-->
* $\mathbf{v} = \alpha_t \boldsymbol{\epsilon} - \sigma_t \mathbf{x}_0$ : le vecteur cible de la $\mathbf{v}$-prédiction (:numref:`sec_diffusion-gaussian-paths`)

<!--en:ee4944bd-->
* $\tilde{\mathbf{u}}$ : le champ de vitesse à guidage sans classifieur (:numref:`subsec_diffusion-images-guided`)

<!--en:853446e5-->
* $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$, $\mathbf{u}_{\textrm{ref}}$ : la vitesse moyenne entre les instants $t$ et $s$, ainsi que la vitesse de référence (soit la prédiction $\hat{\mathbf{u}}$ d'un modèle enseignant, soit la vitesse conditionnelle $\boldsymbol{\epsilon} - \mathbf{x}_0$) utilisée dans les pertes de distillation en peu de pas (:numref:`sec_diffusion-few-step`)

<!--en:0c6982e3-->
* $c$, $\gamma$ : un signal de conditionnement et l'échelle de guidage (:numref:`subsec_diffusion-images-guided`)

<!--en:75498650-->
[Discussions](https://d2l.discourse.group/t/25)
