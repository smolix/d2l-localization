<!--en:6a1d8dc7-->
# Réseaux récurrents à portes

<!--en:9be19792-->
Le réseau récurrent ordinaire de la :numref:`sec_rnn-scratch` génère des mots reconnaissables et de la ponctuation, mais sa grammaire se délite au-delà de quelques mots. Imaginons devoir prédire le verbe après l'anglais *« the keys to the cabinet in the hall »* (« les clés de l'armoire du couloir ») : choisir *« are »* plutôt que *« is »* exige de se souvenir que *« keys »*, 30 caractères plus tôt, est au pluriel. Comme un RNN ordinaire écrase l'intégralité de son état à chaque pas à travers la même matrice récurrente et la même non-linéarité $\tanh$, tant le signal propagé vers l'avant que le gradient rétropropagé s'atténuent rapidement en quelques dizaines de pas. Comment un réseau récurrent peut-il retenir ce qu'il a lu sur des centaines de pas ?

<!--en:627e119b-->
La solution introduite à la fin des années 1990 consiste à laisser le réseau décider, unité par unité et pas par pas, quelle fraction de son état conserver au moyen d'une *porte* : un vecteur de valeurs dans l'intervalle $(0, 1)$ calculé à partir de l'entrée courante et de l'état précédent. Une unité dont la porte demeure proche de $1$ transmet à la fois son contenu mémorisé et le gradient rétropropagé d'un pas au suivant presque sans altération. Dans ce qui suit, nous construisons les deux architectures classiques à portes, la longue mémoire à court terme (LSTM) et l'unité récurrente à portes (GRU), puis nous les évaluons sur une tâche synthétique de rappel différé ainsi que sur le banc d'essai WikiText-103 au niveau des octets du :numref:`chap_transformers`. Si les portes résolvent la rétention à longue portée, leur dépendance envers l'état précédent impose encore un entraînement séquentiel pas à pas ; la :numref:`sec_linear-recurrence` lève ce goulot d'étranglement.

<!--en:7ccd7d65-->
Tout au long de ce chapitre, nous écrivons les équations pour une séquence unique à l'aide de vecteurs colonnes, tandis que le code traite des mini-lots de séquences sous forme de vecteurs lignes.

<!--en:b19401fc-->
## Portes

<!--en:609da68f-->
### Disparition des gradients

<!--en:3c9e608e-->
Rappelons, d'après la :numref:`subsec_bptt_analysis`, comment les gradients se propagent à travers un RNN ordinaire d'état caché $\mathbf{h}_t \in \mathbb{R}^d$ :

<!--en:eb3d6908-->
Une perturbation appliquée à $\mathbf{h}_{t-k}$ parvient en $\mathbf{h}_t$ multipliée par une chaîne de $k$ matrices jacobiennes élémentaires $\mathbf{J}_s = \textrm{diag}(1 - \mathbf{h}_s^2)\,\mathbf{W}_\textrm{hh}$ :

<!--en:4eb7b466-->
Pour une unique unité scalaire, chaque facteur vaut $w(1 - h_s^2)$, de valeur absolue au plus égale à $|w|$. Lorsque $|w| < 1$, le produit décroît au moins aussi vite que $|w|^k$ (pour $w = 0.9$, jusqu'à environ $4\%$ en 30 pas et $\le 0.003\%$ en 100 pas).

<!--en:71d5728c-->
Pour une matrice $\mathbf{W}_\textrm{hh}$, si sa plus grande valeur singulière est strictement inférieure à $1$, chaque facteur contracte tout vecteur et le produit finit inévitablement par s'annuler. Sur un grand nombre de pas, les puissances de la matrice évoluent en $\rho^k$, où le *rayon spectral* $\rho$ (le plus grand module parmi les valeurs propres) vérifie $\rho \le \|\mathbf{W}_\textrm{hh}\|_2$. Si $\rho \approx 1$ et que l'état reste de faible amplitude de sorte que $\tanh$ demeure quasi linéaire, les composantes portées par les vecteurs propres dominants peuvent survivre durant de nombreux pas, un régime limite que nous observerons dans nos expériences ci-dessous. Loin de $\rho \approx 1$, les gradients soit explosent (ce que l'écrêtage du gradient peut plafonner), soit disparaissent (ce qu'aucun rééchelonnage a posteriori ne peut récupérer).

<!--en:f1168068-->
### Une mémoire additive

<!--en:a28f9280-->
La récurrence la plus simple ayant une jacobienne unité est une pure somme cumulée, $c_t = c_{t-1} + x_t$, pour laquelle $\partial c_t / \partial c_{t-k} = 1$ à tout décalage $k$. Toutefois, une somme non pondérée n'oublie jamais : toutes les entrées passées restent superposées avec un poids égal, et la variance de l'état croît avec la longueur de la séquence.

<!--en:e095d906-->
### Les portes comme décroissance apprise

<!--en:a7a5ccc1-->
Pour conserver les entrées pertinentes tout en écartant celles qui ne le sont pas, nous laissons le réseau choisir à chaque pas une fraction de rétention $f_t \in (0, 1)$ et une fraction d'entrée $i_t \in (0, 1)$ multipliant un nouveau contenu candidat $\tilde{c}_t$ :

<!--en:d2da23ff-->
Le long du chemin mémoriel direct, la dérivée sur $k$ pas est le produit des fractions conservées, $\partial c_t / \partial c_{t-k} = \prod_{s=t-k+1}^t f_s$. Pour une fraction de maintien constante $f$, une valeur mémorisée décroît en $f^k$ avec une *demi-vie* de $\ln 2 / \ln(1/f)$ pas : environ 7 pas pour $f = 0.9$, 69 pour $f = 0.99$ et 693 pour $f = 0.999$. Faire tendre $f_t \to 1$ préserve indéfiniment une valeur ainsi que son gradient ; faire tendre $f_t \to 0$ efface la cellule en un seul pas.

<!--en:54b03ac8-->
Dans une couche de largeur $d$, la mémoire devient un vecteur $\mathbf{c}_t \in \mathbb{R}^d$ accompagné d'un état caché exposé $\mathbf{h}_t \in \mathbb{R}^d$. Chaque *porte* calcule un vecteur dans $(0, 1)^d$ au moyen d'une couche sigmoïde lisant l'entrée courante $\mathbf{x}_t$ et la sortie précédente $\mathbf{h}_{t-1}$ :

<!--en:06da2577-->
Contrairement à un RNN ordinaire, qui multiplie l'état entier par une matrice dense $\mathbf{W}_\textrm{hh}$ et applique $\tanh$ à chaque pas, la mémoire à portes met à jour chaque coordonnée par multiplication terme à terme avec son propre facteur appris $f_{t,j} \in (0, 1)$. Comme $f_{t,j} \le 1$, les gradients le long du chemin mémoriel direct ne peuvent pas exploser, et maintenir $f_{t,j}$ au voisinage de $1$ les empêche de disparaître.

<!--en:dba65260-->
Deux détails pratiques subsistent. Premièrement, tant que $f_t \approx 1$, des écritures répétées peuvent faire croître la valeur stockée $c_t$ ; le réseau LSTM applique donc une fonction $\tanh$ lors de la lecture de $\mathbf{c}_t$ vers $\mathbf{h}_t$. Deuxièmement, avec une initialisation des biais à zéro, les portes sigmoïdes démarrent au voisinage de $\sigma(0) = 1/2$ (soit une demi-vie d'un seul pas) : un réseau à portes peut donc représenter des mémoires longues, mais n'en dispose pas par défaut au départ.

<!--en:0deed749-->
## Longue mémoire à court terme

<!--en:bb7e7fd6-->
### La cellule mémoire

<!--en:ad235184-->
La *longue mémoire à court terme* (LSTM) introduite par :citet:`Hochreiter.Schmidhuber.1997`, complétée par la porte d'oubli proposée par :citet:`Gers.Schmidhuber.Cummins.2000`, construit une couche récurrente autour de l':eqref:`eq_lstm-gated-sum`. Elle maintient deux vecteurs de largeur $d$ : une *cellule mémoire* interne $\mathbf{c}_t$ qui évolue exclusivement par filtrage terme à terme et addition, et un *état caché* exposé $\mathbf{h}_t$ qui fournit aux couches suivantes ainsi qu'aux portes du pas suivant une vue filtrée et bornée de $\mathbf{c}_t$.

<!--en:f0a5121d-->
Trois portes sigmoïdes, la *porte d'entrée* $\mathbf{i}_t$, la *porte d'oubli* $\mathbf{f}_t$ et la *porte de sortie* $\mathbf{o}_t$, contrôlent l'accès à la cellule :

<!--en:999ac456-->
Une quatrième projection munie d'une activation $\tanh$ propose le *nœud d'entrée* candidat $\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_\textrm{xc} \mathbf{x}_t + \mathbf{W}_\textrm{hc} \mathbf{h}_{t-1} + \mathbf{b}_\textrm{c})$. La cellule et l'état caché sont ensuite mis à jour par multiplication terme à terme ($\odot$) :

<!--en:3702a3c0-->
Séparer $\mathbf{c}_t$ de $\mathbf{h}_t$ permet à une unité de conserver silencieusement une information jusqu'au moment où elle devient utile : par exemple, si $c_{t-1} = 0.8$ avec $f_t = 0.95$, $i_t = 0.1$, $\tilde{c}_t = -0.5$ et $o_t = 0.2$, la cellule reste à $c_t = 0.71$ tout en n'exposant que $h_t = 0.2\tanh(0.71) = 0.12$ (:numref:`fig_lstm_cell`).

<!--en:625da204-->
![La cellule mémoire LSTM. La sortie précédente $\mathbf{h}_{t-1}$ et l'entrée $\mathbf{x}_t$ alimentent quatre couches : trois portes sigmoïdes et un nœud d'entrée $\tanh$. La cellule $\mathbf{c}_t$ est mise à jour de façon additive, pondérée par la porte d'oubli, et la porte de sortie contrôle ce que voit le reste du réseau.](../img/mdl-modernrnn-lstm-cell.svg)

<!--en:4d172920-->
En considérant les portes comme fixées, la jacobienne directe de cellule à cellule $\partial \mathbf{c}_t / \partial \mathbf{c}_{t-1}$ vaut simplement $\textrm{diag}(\mathbf{f}_t)$ (le rail supérieur de la :numref:`fig_lstm_cell`). La dérivée complète comporte également des termes indirects passant par $\mathbf{h}_{t-1}$ et les portes, mais le rail cellulaire offre une voie directe sans atténuation dès lors que $\mathbf{f}_t$ demeure proche de $1$.

<!--en:869d223f-->
### Implémentation

<!--en:4ca59599-->
Comme $\mathbf{i}_t$, $\mathbf{f}_t$, $\tilde{\mathbf{c}}_t$ et $\mathbf{o}_t$ lisent tous le couple $(\mathbf{x}_t, \mathbf{h}_{t-1})$, nous empilons leurs poids en deux matrices $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ et $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$, effectuons une seule multiplication matricielle par entrée et découpons le résultat en quatre blocs.

<!--en:a75d2644-->
Pour vérifier que `LSTMScratch` calcule exactement la même récurrence que la couche LSTM du framework, nous copions les poids de la bibliothèque dans notre classe et comparons les sorties sur un lot aléatoire.

<!--en:3ac15281-->
La couche de la bibliothèque est la version fusionnée `nn.LSTM`.

<!--en:3797f97c-->
La couche de la bibliothèque est `nnx.LSTMCell`.

<!--en:43ceb982-->
Les sorties concordent à l'erreur d'arrondi float32 près ($\sim 10^{-7}$) ; nous utilisons donc désormais les couches fusionnées de la bibliothèque, plus rapides.

<!--en:dbaace24-->
## Unités récurrentes à portes

<!--en:a636cbdc-->
Une couche à portes a-t-elle réellement besoin de deux vecteurs d'état et de trois portes ? L'*unité récurrente à portes* (GRU) introduite par :citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014` fusionne la cellule et l'état caché en un unique vecteur $\mathbf{h}_t$ gouverné par deux portes seulement (une *porte de réinitialisation* $\mathbf{r}_t$ et une *porte de mise à jour* $\mathbf{z}_t$), tout en égalant le LSTM sur de nombreuses tâches séquentielles :cite:`Chung.Gulcehre.Cho.ea.2014` :

<!--en:dbe59dd3-->
La porte de réinitialisation filtre la part de $\mathbf{h}_{t-1}$ qui entre dans l'*état candidat* proposé :

<!--en:2cd76dc6-->
La porte de mise à jour $\mathbf{z}_t$ réalise ensuite une interpolation convexe entre l'ancien état et le candidat :

<!--en:db300ba9-->
L':eqref:`gru_H` correspond à la somme filtrée de l':eqref:`eq_lstm-gated-sum` avec une porte d'oubli et une porte d'entrée couplées ($f_t = z_t, i_t = 1 - z_t$). Comme chaque coordonnée combine de manière convexe deux valeurs appartenant à $[-1, 1]$, l'état $\mathbf{h}_t$ demeure borné dans $[-1, 1]$ sans nécessiter de fonction $\tanh$ supplémentaire en sortie (:numref:`fig_gru_cell`), et une couche GRU requiert $6d^2$ poids récurrents et d'entrée, contre $8d^2$ pour un LSTM. (Les couches GRU fusionnées des bibliothèques appliquent $\mathbf{r}_t$ *après* la multiplication par $\mathbf{W}_\textrm{hh}$ afin de regrouper tous les produits matriciels récurrents en un seul appel ; voir les exercices.)

<!--en:fc2f9dbe-->
![La cellule GRU. La porte de réinitialisation filtre l'état précédent à l'intérieur du candidat $\tilde{\mathbf{h}}_t$ ; la porte de mise à jour combine l'ancien état et le candidat.](../img/mdl-modernrnn-gru-cell.svg)

<!--en:7e09b2af-->
## Entraînement des réseaux à portes

<!--en:ed16f781-->
### Rappel différé

<!--en:3854aee8-->
Les équations à portes *autorisent* des mémoires persistant sur des centaines de pas, mais la descente de gradient les découvre-t-elle effectivement ? Nous testons directement la rétention sur une tâche synthétique de *rappel différé* : une séquence s'ouvre sur l'un des 8 symboles cibles (de 0 à 7), suivi de $T - 1$ *jetons* (token) aléatoires de bourrage tirés parmi 8 autres symboles (de 8 à 15), et au pas $T$ le modèle doit identifier le symbole initial (exactitude au hasard $1/8 = 0.125$).

<!--en:670e68f9-->
Notre modèle d'évaluation (`RecallModel`) plonge les jetons en dimension 32, exécute une unique couche récurrente de largeur 64 et applique un classifieur linéaire au dernier pas. Tout au long de ce chapitre, nous initialisons toutes les matrices de poids linéaires, convolutives et récurrentes selon la loi normale de LeCun (variance $1 / n_\textrm{in}$) avec des biais nuls (:numref:`sec_numerical_stability`).

<!--en:e19f0d4a-->
La fonction `init_lecun` applique des poids normaux de LeCun et des biais nuls aux modules linéaires, convolutifs et récurrents, tandis que `Recurrent` enveloppe les modules récurrents PyTorch pour ne renvoyer que le tenseur de la séquence de sortie.

<!--en:bd91aa99-->
Sous Flax, les couches linéaires et les projections d'entrée récurrentes utilisent déjà par défaut la loi normale de LeCun, tandis que les noyaux récurrents emploient par défaut des matrices orthogonales ; nous passons `recurrent_kernel_init` afin d'y appliquer également la loi normale de LeCun.

<!--en:e7e1a643-->
Nous comparons six configurations récurrentes réparties en trois paires :

<!--en:c7260d18-->
1. **RNN ordinaires :** l'un muni de poids récurrents normaux de LeCun ($\sigma = 1/\sqrt{64} = 1/8$) et un témoin muni de poids uniformes sur $[-1/8, 1/8]$ (soit une variance égale à $1/3$ de celle de la loi normale de LeCun).

<!--en:529aca41-->
2. **LSTM et GRU par défaut :** biais des portes nuls, de sorte que toutes les portes démarrent au voisinage de $\sigma(0) = 1/2$ (demi-vie de 1 pas).

<!--en:517ea473-->
3. **LSTM et GRU à porte de maintien (`init_keep_gate`) :** le biais de la porte d'oubli du LSTM et celui de la porte de mise à jour du GRU sont initialisés à $+5$ ($\sigma(5) = 0.993$, demi-vie $\approx 100$ pas), et le biais de la porte d'entrée du LSTM est fixé à $-5$ ($\sigma(-5) = 1 - \sigma(5) = 0.007$). Apparier $b_\textrm{i} = -b_\textrm{f}$ borne l'amplitude de la cellule LSTM par $\sigma(-5)/(1 - \sigma(5)) = 1$ sur de longues plages de remplissage afin que la fonction $\tanh$ de sortie ne sature jamais, reproduisant le couplage intégré $1 - \mathbf{z}_t$ du GRU (voir :citet:`Jozefowicz.Zaremba.Sutskever.2015` ainsi que l'*initialisation chrono* proposée par :citet:`Tallec.Ollivier.2018`).

<!--en:244c051e-->
Le témoin uniforme correspond à l'initialisation par défaut de `nn.RNN` sous PyTorch.

<!--en:4c82f655-->
Observons ce qu'un simple calcul arithmétique prédit pour les réseaux à portes par défaut à biais nuls : lorsque chaque porte démarre à $1/2$, le chemin direct entre le pas $1$ et le pas $T$ est atténué d'un facteur $2^{-(T-1)}$ dans les deux sens, soit environ $10^{-6}$ pour $T = 20$ (encore résoluble en float32) mais $10^{-15}$ pour $T = 50$. L'état au pas $T$ additionne la contribution du symbole initial aux contributions en $O(1)$ des pas récents, si bien que toute quantité inférieure à la précision relative $\sim 10^{-7}$ du format float32 est effacée par arrondi avant même que la couche de lecture ne l'observe, et le gradient qui remonte jusqu'au plongement du symbole est tout aussi infime. Nous nous attendons donc à ce que les architectures LSTM et GRU par défaut réussissent à $T = 20$ mais échouent dès $T = 50$, tandis que les variantes à porte de maintien devraient réussir pour tous les délais jusqu'à $T = 200$.

<!--en:3b8b6a72-->
Nous enregistrons les fonctions auxiliaires d'entraînement `train_queries`, `query_accuracy` et `train_delayed_recall` afin de les réutiliser dans toutes les tâches synthétiques de rappel de ce chapitre.

<!--en:2690f6f9-->
Avant l'entraînement, vérifions également le rayon spectral et la plus grande valeur singulière des deux initialisations $64 \times 64$ du RNN ordinaire :

<!--en:26989872-->
La matrice normale de LeCun présente un rayon spectral de $1.02$ (juste à la frontière $\rho \approx 1$ où les modes propres dominants ne s'évanouissent ni n'explosent tant que les états restent petits), tandis que la matrice uniforme à l'échelle par défaut présente un rayon spectral de $0.62$ (contractant les états d'un facteur $\sim 0.6$ par pas). Entraînons maintenant deux graines aléatoires de chacun des six modèles pour les délais $T \in \{20, 50, 100, 200\}$.

<!--en:110da650-->
Les résultats confirment l'analyse pour le GRU ainsi que pour tous les délais $T \ge 50$, et la nuancent pour le LSTM :

<!--en:b5692cd5-->
- **LSTM et GRU par défaut ou à porte de maintien :** avec des biais de portes nuls, le GRU réussit à $T = 20$, puis les deux architectures s'effondrent au niveau du hasard ($0.12$) dès $T \ge 50$. Le LSTM par défaut se révèle toutefois déjà instable à $T = 20$, là où le calcul arithmétique prédisait le succès. Cette estimation ne tenait compte que des portes d'oubli. Sans que nous en ayons isolé la cause avec certitude, l'explication la plus probable est que le symbole doit également entrer dans la cellule du LSTM à travers une porte d'entrée à demi ouverte, puis en ressortir à travers une porte de sortie à demi ouverte et une fonction $\tanh$, ce qui place $T = 20$ à la limite de ce que l'entraînement parvient à récupérer. Avec `init_keep_gate`, les deux modèles atteignent une exactitude de $1.00$ lors de chaque exécution et pour tous les délais jusqu'à $T = 200$.

<!--en:eb3c656b-->
- **RNN ordinaire au régime limite ou contractant :** comme le RNN normal de LeCun démarre avec un rayon spectral $\rho \approx 1$, certaines graines transportent le symbole étonnamment loin (jusqu'à $T = 100$), mais de façon aléatoire d'une graine à l'autre, tandis que le RNN à l'échelle par défaut ($\rho \approx 0.62$) réussit de manière erratique jusqu'à $T = 50$ et échoue sur toutes les graines à partir de $T = 100$. Des portes munies de biais convenablement initialisés transforment cette rétention spectrale aléatoire en un contrôle mémoriel fiable unité par unité.

<!--en:7c259aa7-->
### Réseaux à portes sur du texte

<!--en:2975b648-->
Dans la :numref:`subsec_gpt-rnn-baseline`, un unique RNN ordinaire large s'est laissé distancer dès les premiers octets de contexte par un GPT multi-blocs sans jamais rattraper son retard. Pour comparer les mélangeurs de séquences à armes égales, sans confondre l'effet de la récurrence avec celui de la profondeur résiduelle et des MLP par position, nous insérons chaque mélangeur de ce chapitre dans la même architecture résiduelle pré-normalisée (`SeqLM`), calquée sur la :numref:`sec_transformer-block` : *plongement* (embedding) des jetons, empilement de blocs appliquant chacun `H = H + mixer(norm(H))` suivi d'un MLP GELU à deux couches `H = H + mlp(H)`, puis normalisation de couche finale et tête linéaire de sortie (:numref:`fig_seqlm_backbone`).

<!--en:5d939266-->
![L'architecture commune `SeqLM`. Chaque bloc ajoute la sortie d'un mélangeur, puis celle d'un MLP, au flux résiduel, chacune après sa propre normalisation de couche. Seul le mélangeur change d'un modèle de ce chapitre au suivant ; les modèles de langage empilent $L = 4$ blocs.](../img/mdl-modernrnn-seqlm-backbone.svg)

<!--en:5155b5ae-->
Notre référence d'attention au sein de `SeqLM` est `AttentionMixer`, qui enveloppe une attention causale multi-têtes munie de RoPE (:numref:`sec_gpt` et la :numref:`sec_positional-information`), une initialisation normale de LeCun et une convolution causale séparable en profondeur optionnelle sur $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ (utilisée plus loin dans la :numref:`sec_hybrids`).

<!--en:5b9d52b2-->
Nous enregistrons également trois fonctions auxiliaires d'évaluation utilisées tout au long du chapitre. Premièrement, `loss_by_position` calcule l'entropie croisée moyenne de validation en nats à chaque position de la fenêtre de contexte :

<!--en:cf6ffb78-->
Ensuite, `train_text` entraîne un modèle pendant 1000 pas d'AdamW (échauffement de 100 pas jusqu'à $2 \times 10^{-3}$ suivi d'une décroissance en cosinus), et `text_table` exécute deux graines par configuration pour rapporter le nombre de paramètres, la perte de validation globale et par tranche de positions (`0-15`, `16-63`, `64-127`), ainsi que la durée par pas en millisecondes :

<!--en:8d04044e-->
Évaluons maintenant nos mélangeurs récurrents et d'attention sur WikiText-103 au niveau des octets (`d2l.WikiText103`, fenêtres de 128 octets, taille du lot de 64) :

<!--en:60d57e3b-->
Chaque `text_model` empile 4 blocs résiduels de largeur $d = 256$, comparant un `RNN` ordinaire, un `LSTM`, un `GRU` et une `attention` causale à 8 têtes, ainsi qu'un RNN ordinaire élargi à $d = 302$ pour égaler le nombre de paramètres ($3.81\textrm{M}$ de paramètres, comme l'empilement GRU) :

<!--en:c908f717-->
Appeler `text_table` entraîne deux exécutions de chaque variante et affiche la comparaison côte à côte :

<!--en:a8188d4f-->
Trois enseignements ressortent de ce tableau :

<!--en:42e577bd-->
1. **Empilement résiduel et portes :** placer simplement 4 couches étroites de RNN $\tanh$ au sein d'une architecture résiduelle pré-normalisée avec MLP atteint $\sim 1.35$ nat/octet, égalant déjà le GPT SwiGLU à 6 blocs de la :numref:`sec_gpt`. Remplacer le mélangeur RNN ordinaire par un LSTM ou un GRU abaisse encore la perte de validation de $0.05$ nat/octet (jusqu'à $\sim 1.30$), tandis qu'élargir le RNN ordinaire au même nombre de paramètres que le GRU (`RNN, d=302`) ne comble même pas un tiers de cet écart (environ $1.33$).

<!--en:888f5c11-->
2. **Exploitation du contexte court :** pour tous les modèles dans ce régime de 1000 pas sur 128 octets, la perte chute fortement entre la tranche `0-15` et la tranche `16-63`, puis varie de moins de $0.005$ au-delà de l'octet 16. Ici, les portes creusent l'écart en gérant plus efficacement le contexte local des octets plutôt qu'en transportant des mémoires sur 100 pas ; l'empilement d'attention (environ $1.38$) accuse déjà un retard sur les mélangeurs récurrents dès les 16 premiers octets à ce modeste budget d'entraînement.

<!--en:c62c5daf-->
3. **Coût par pas :** malgré des boucles fusionnées en bibliothèque, le LSTM et le GRU prennent $1.4\times$–$3\times$ plus de temps par pas d'entraînement que le RNN ordinaire. La cause réside dans la charge de calcul interne à chaque pas : trois ou quatre produits matriciels de portes là où le RNN ordinaire n'en effectue qu'un. Il ne s'agit pas de l'évaluation séquentielle elle-même, puisque le RNN ordinaire attend exactement de la même manière l'état caché $\mathbf{h}_{t-1}$ du pas précédent. Sur 128 pas, cette dépendance séquentielle ne constitue pas encore le coût dominant, si bien que ce tableau ne peut pas la mettre en évidence. Le balayage en longueur de la :numref:`subsec_linear-recurrence-cost` l'isole : la durée d'un pas du GRU y est multipliée par plus de quinze entre 512 et 16 384 jetons.

<!--en:30ac03ff-->
## Résumé

<!--en:293efa7e-->
Dans un réseau récurrent ordinaire, les signaux et les gradients traversent un produit de jacobiennes élémentaires gouverné par une unique matrice partagée $\mathbf{W}_\textrm{hh}$, et ne survivent sur de longs horizons que lorsque son rayon spectral se situe au voisinage de $1$. Les réseaux récurrents à portes introduisent un chemin mémoriel additif terme à terme $c_t = f_t c_{t-1} + i_t \tilde{c}_t$ contrôlé par des portes sigmoïdes apprises. Le LSTM sépare une cellule mémoire interne $\mathbf{c}_t$ (protégée par une porte d'entrée, une porte d'oubli et une porte de sortie) de l'état exposé $\mathbf{h}_t$, tandis que le GRU couple les portes d'oubli et d'entrée ($1 - \mathbf{z}_t$) et filtre l'état récurrent au moyen d'une porte de réinitialisation $\mathbf{r}_t$ sur un unique vecteur d'état. Sur la tâche synthétique de rappel différé, initialiser les portes d'oubli et de mise à jour près de $1$ (`init_keep_gate`) s'avère décisif, faisant passer l'exactitude d'un niveau aléatoire dès $T \ge 50$ à un rappel de $100\%$ pour $T = 200$. Sur WikiText-103 au niveau des octets au sein d'une architecture résiduelle (`SeqLM`), les mélangeurs LSTM et GRU surpassent de $0.03$–$0.05$ nat/octet les RNN ordinaires tant à largeur égale qu'à nombre égal de paramètres, mais leur dépendance envers $\mathbf{h}_{t-1}$ à l'intérieur des portes impose toujours $T$ pas séquentiels à l'entraînement.

<!--en:2294243a-->
## Exercices

<!--en:ba88212b-->
1. **Maintenir une valeur.** Supposons que le caractère lu au pas $s$ détermine la prédiction à un pas $t$ bien ultérieur, et qu'une unité LSTM doive le transporter de $s$ à $t$.
    1. Indiquez la valeur que devrait prendre chaque porte de cette unité dans l':eqref:`lstm_gates` au pas $s$, aux pas strictement compris entre $s$ et $t$, puis au pas $t$. Faites de même pour la porte de mise à jour d'une unité GRU dans l':eqref:`gru_H`.
    1. Une porte sigmoïde n'atteint jamais 1. Supposons que la pré-activation de la porte d'oubli demeure égale à une constante $b$, de sorte que sa valeur soit $\sigma(b)$ à chaque pas. Quelle fraction de la valeur stockée survit après $k$ pas le long du chemin direct ? Quelle valeur minimale doit prendre $b$ pour que 90 % de la valeur survive après 1000 pas ?
    1. Montrez qu'un biais de porte d'oubli égal à $\log(T - 1)$ donne une porte d'oubli initiale de $1 - 1/T$ lorsque les poids sont nuls, si bien que pour $T$ grand une valeur stockée décroît d'un facteur proche de $e$ en $T$ pas. L'*initialisation chrono* proposée par :citet:`Tallec.Ollivier.2018` tire le biais de la porte d'oubli de chaque unité selon $\log u$, où $u$ suit une loi uniforme sur $[1, T_\textrm{max} - 1]$, et fixe $\mathbf{b}_\textrm{i} =
       -\mathbf{b}_\textrm{f}$. Montrez qu'avec des poids nuls cela implique $\mathbf{f}_t + \mathbf{i}_t = 1$, puis comparez la mise à jour cellulaire obtenue à l':eqref:`gru_H`.

<!--en:36eb5965-->
1. **Compression en sortie.** Le nœud d'entrée $\tilde{\mathbf{c}}_t$ est déjà comprimé par une fonction $\tanh$, et pourtant l':eqref:`lstm_update` applique de nouveau $\tanh$ à $\mathbf{c}_t$ avant la porte de sortie.
    1. En partant de $\mathbf{c}_0 = \mathbf{0}$, montrez que chaque composante de $\mathbf{c}_t$ est strictement inférieure à $t$ en valeur absolue. Montrez en outre que si chaque valeur de la porte d'oubli est au plus égale à $f_\textrm{max} < 1$ et chaque valeur de la porte d'entrée au plus égale à $i_\textrm{max}$, alors chaque composante demeure strictement inférieure à $i_\textrm{max} / (1 - f_\textrm{max})$ en valeur absolue, quel que soit $t$.
    1. Supposons que la sortie soit plutôt définie par $\mathbf{h}_t = \mathbf{o}_t \odot
       \mathbf{c}_t$. Après de nombreux pas d'accumulation, qu'advient-il des pré-activations des portes au pas suivant, et quel effet cela produit-il sur les gradients qui traversent ces portes ?

<!--en:cca46e2b-->
1. **Réinitialisation avant ou après.** Les couches GRU fusionnées des frameworks d'apprentissage profond appliquent la porte de réinitialisation après le produit matriciel récurrent. À l'emplacement des termes de biais près, elles calculent le candidat
   $$\tilde{\mathbf{h}}_t = \tanh(\mathbf{W}_\textrm{xh} \mathbf{x}_t + \mathbf{r}_t \odot (\mathbf{W}_\textrm{hh} \mathbf{h}_{t-1}) + \mathbf{b}_\textrm{h})$$
   au lieu de l':eqref:`gru_tilde_H`.
    1. Montrez que les deux candidats coïncident pour tous $\mathbf{r}_t$ et $\mathbf{h}_{t-1}$ si et seulement si $\mathbf{W}_\textrm{hh}$ est diagonale. Pour une matrice $\mathbf{W}_\textrm{hh}$ quelconque, quelles valeurs de la porte de réinitialisation assurent malgré tout leur égalité ?
    1. Les produits d'entrée $\mathbf{W}_{\textrm{x}\cdot} \mathbf{x}_t$ de tous les pas peuvent être calculés en un seul grand produit matriciel avant le début de la récurrence. Sous chacune des deux formes du candidat, combien de produits matriciels impliquant l'état précédent chaque pas doit-il exécuter l'un après l'autre ? Pourquoi les noyaux GRU fusionnés adoptent-ils la forme ci-dessus ?

<!--en:fc179a87-->
4. [code] **Un GRU programmé de zéro.** Écrivez une classe `GRUScratch` en modifiant `LSTMScratch` : trois têtes suivant l':eqref:`gru_gates` et l':eqref:`gru_tilde_H`, la mise à jour de l':eqref:`gru_H` et un état constitué du seul vecteur $\mathbf{h}_t$.
    1. Copiez les poids de la couche GRU de la bibliothèque dans votre couche, comme nous l'avons fait pour le LSTM, et comparez les sorties. Elles ne coïncideront pas. Servez-vous de l'exercice précédent pour modifier une seule ligne de votre couche afin qu'elles concordent. (Conservez également le dernier tiers de `bias_hh_l0`, le biais récurrent du candidat, comme un vecteur distinct à l'intérieur de la porte de réinitialisation, ou annulez-le avant la copie.)
    1. Supprimez la porte de réinitialisation en fixant $\mathbf{r}_t = \mathbf{1}$, puis dans une seconde couche supprimez la porte de mise à jour en fixant $\mathbf{z}_t =
       \mathbf{0}$. Avant l'entraînement, prédisez à partir de l':eqref:`gru_H` laquelle de ces deux suppressions pénalise le plus le rappel différé. Exécutez ensuite l'expérience de la :numref:`subsec_delayed-recall` et vérifiez votre prédiction.

<!--en:e6ee5b3c-->
4. [code] **Un GRU programmé de zéro.** Écrivez une classe `GRUScratch` en modifiant `LSTMScratch` : trois têtes suivant l':eqref:`gru_gates` et l':eqref:`gru_tilde_H`, la mise à jour de l':eqref:`gru_H` et un état constitué du seul vecteur $\mathbf{h}_t$.
    1. Copiez les poids de la couche GRU de la bibliothèque dans votre couche, comme nous l'avons fait pour le LSTM, et comparez les sorties. Elles ne coïncideront pas. Servez-vous de l'exercice précédent pour modifier une seule ligne de votre couche afin qu'elles concordent.
    1. Supprimez la porte de réinitialisation en fixant $\mathbf{r}_t = \mathbf{1}$, puis dans une seconde couche supprimez la porte de mise à jour en fixant $\mathbf{z}_t =
       \mathbf{0}$. Avant l'entraînement, prédisez à partir de l':eqref:`gru_H` laquelle de ces deux suppressions pénalise le plus le rappel différé. Exécutez ensuite l'expérience de la :numref:`subsec_delayed-recall` et vérifiez votre prédiction.

<!--en:f4fc336c-->
5. [code] **Les autres chemins de la cellule.** ● Considérez un LSTM doté d'une entrée scalaire et d'une seule unité cachée, de sorte que toutes les quantités de l':eqref:`lstm_gates` et de l':eqref:`lstm_update` soient scalaires, et notez $w_\textrm{hf}$, $w_\textrm{hi}$ et $w_\textrm{hc}$ les poids récurrents respectifs de la porte d'oubli, de la porte d'entrée et du nœud d'entrée.
    1. La porte de sortie $o_{t-1}$ dépend de $h_{t-2}$ mais pas de $c_{t-1}$. En utilisant $h_{t-1} = o_{t-1} \tanh(c_{t-1})$, établissez la dérivée totale $\textrm{d}c_t / \textrm{d}c_{t-1}$. Écrivez-la comme la valeur $f_t$ du chemin direct augmentée d'un terme correctif, et factorisez ce terme correctif en un facteur issu du pas $t$ multiplié par la dérivée $\textrm{d}h_{t-1} / \textrm{d}c_{t-1}$.
    1. Pour quelles valeurs des portes, de $\tilde{c}_t$ et de $c_{t-1}$ ce terme correctif s'annule-t-il ? Lesquelles de ces conditions le réseau peut-il imposer par l'intermédiaire de ses portes pendant que la cellule conserve une valeur ?
    1. Entraînez un LSTM sur le rappel différé pour un délai où il réussit. Sur une séquence de test, calculez la norme du gradient de la perte par rapport à la cellule $\mathbf{c}_{T-k}$ pour tout $k$ par différenciation automatique, et comparez-la au gradient transporté par le seul chemin direct, qui multiplie terme à terme le gradient en $\mathbf{c}_T$ par le produit des valeurs de la porte d'oubli sur les $k$ derniers pas. Où les deux courbes se séparent-elles, et laquelle domine ?

<!--en:7e0201f4-->
1. [code] **Fuite bidirectionnelle.** ● Une couche récurrente peut également parcourir la séquence à rebours. Un réseau *bidirectionnel* :cite:`Schuster.Paliwal.1997` exécute une seconde couche du dernier pas jusqu'au premier et concatène les sorties des deux couches, de sorte que la représentation de chaque position dépend de la séquence entière. Cela s'avère précieux dès lors que toute l'entrée est connue d'avance, par exemple pour étiqueter les mots d'une phrase ou encoder une phrase à traduire. Un modèle de langage relève d'une tout autre situation.
    1. Construisez un mélangeur bidirectionnel en exécutant un second LSTM sur la séquence inversée, en inversant ses sorties, en les concaténant avec celles d'un LSTM direct, puis en projetant le résultat à la largeur $d$. Entraînez `SeqLM` muni de tels mélangeurs à la place des LSTM de la :numref:`subsec_deep-rnn` à l'aide de `train_text`, et comparez sa perte de validation à celle du modèle direct. Expliquez la valeur obtenue : quelle entrée la couche rétrograde lit-elle à la position $t$ ? Que pourrait faire un tel modèle au moment de la génération, lorsque les octets suivants n'existent pas encore ?
    1. Un prédicteur bidirectionnel sans fuite de l'octet $x_t$ combine l'état direct après le pas $t-1$ et l'état rétrograde après le pas $t+1$, modélisant ainsi la probabilité de $x_t$ sachant tous les autres octets de la fenêtre. Montrez sur une séquence de deux jetons binaires que le produit de ces probabilités conditionnelles sur $t$ n'est pas nécessairement de somme égale à un sur l'ensemble des séquences. Qu'est-ce que cela implique si l'on utilise ce produit pour évaluer des séquences entières ou rapporter une perplexité ?

<!--en:922f4127-->
[Discussions](https://d2l.discourse.group/t/1057)

<!--en:9ae4b930-->
[Discussions](https://d2l.discourse.group/t/18016)

<!--en:ebf0985c-->
Réseaux récurrents à portes : LSTM et GRU<br>**disparition des gradients · portes sigmoïdes de décroissance · cellules mémoire · initialisation du biais des portes · mélangeurs de séquences résiduels**

<!--en:108647b1-->
::: {.slide title="Pourquoi les RNN ordinaires perdent le contexte grammatical à longue portée"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:7103ba49-->
- **Écrasement complet de l'état :** chaque pas multiplie $\mathbf{h}_{t-1}$ par $\mathbf{W}_\textrm{hh}$ et le comprime à travers $\tanh$.

<!--en:3bb174bc-->
- **Décroissance géométrique du signal :** pour $w = 0.9$, les perturbations tombent à $0.9^{30} \approx 4\%$ en $30$ pas et à $0.9^{100} \approx 0.003\%$ en $100$ pas.

<!--en:8520e448-->
::: {.slide title="Produits de jacobiennes et frontière du rayon spectral"}

<!--en:3f6eb9b2-->
[Disparition et explosion des gradients]{.kicker}

<!--en:a4717ead-->
- **Régimes contractant et expansif :** comme $|1 - h_s^2| \le 1$, les puissances évoluent en $\rho^k$ ($\rho = \max_i |\lambda_i(\mathbf{W}_\textrm{hh})|$), s'évanouissant lorsque $\rho < 1$ et explosant lorsque $\rho > 1$.

<!--en:0a9d68d6-->
- **Asymétrie des défaillances :** l'écrêtage plafonne les explosions, mais ne peut pas récupérer des gradients à long terme annulés par soupassement arithmétique.

<!--en:0cfd9f2e-->
::: {.slide title="Des sommes cumulées non bornées aux portes de décroissance apprises"}

<!--en:1eb1f3ff-->
[Le principe des portes]{.kicker}

<!--en:49379e14-->
- **Voie rapide terme à terme pour le gradient :** le long du rail mémoriel direct, $\partial c_t / \partial c_{t-k} = \prod_{s=t-k+1}^t f_s \le 1$ sans aucun produit matriciel par $\mathbf{W}_\textrm{hh}$.

<!--en:9ff7eb72-->
- **Horizon réglable :** maintenir $f_t \approx 0.99$–$0.999$ étend la demi-vie mémorielle de $1$ pas à $69$–$693$ pas.

<!--en:62e78e80-->
::: {.slide title="L'architecture de longue mémoire à court terme (LSTM)"}

<!--en:3c66796d-->
[Mécanisme du LSTM]{.kicker}

<!--en:fdb4f04c-->
Le LSTM (Hochreiter et Schmidhuber, 1997 ; Gers et al., 2000) maintient une **cellule mémoire** interne $\mathbf{c}_t \in \mathbb{R}^d$ et un **état caché** exposé $\mathbf{h}_t \in \mathbb{R}^d$ :

<!--en:4af7bd2e-->
- **Trois portes sigmoïdes dans $(0, 1)^d$ :** la porte d'entrée $\mathbf{i}_t$, la porte d'oubli $\mathbf{f}_t$ et la porte de sortie $\mathbf{o}_t$ appliquent chacune $\sigma(\mathbf{W}_{\textrm{x}\cdot}\mathbf{x}_t + \mathbf{W}_{\textrm{h}\cdot}\mathbf{h}_{t-1} + \mathbf{b}_\cdot)$.

<!--en:a58daf49-->
- **Nœud d'entrée candidat :** $\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_\textrm{xc}\mathbf{x}_t + \mathbf{W}_\textrm{hc}\mathbf{h}_{t-1} + \mathbf{b}_\textrm{c}) \in (-1, 1)^d$.

<!--en:05d8fa3b-->
- **Mise à jour additive de la cellule et lecture filtrée :**
  $$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$$
  avec l'état exposé $\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$.

<!--en:7633d7f4-->
::: {.slide title="Découplage entre stockage interne et sortie exposée"}

<!--en:e37170a7-->
[Rétention silencieuse et voie directe du gradient]{.kicker}

<!--en:fded6141-->
- **Stockage silencieux jusqu'au besoin :** maintenir $f_t = 0.95, i_t = 0.1$ préserve $c_t = 0.71$ tandis qu'une porte de sortie fermée ($o_t = 0.2$) isole les couches aval ($h_t = 0.12$).

<!--en:50056636-->
- **Encadrement de l'amplitude cellulaire :** comprimer par $\tanh(\mathbf{c}_t)$ à la lecture maintient $\mathbf{h}_t \in (-1, 1)^d$ même lorsque des écritures répétées poussent $|c_t| > 1$.

<!--en:fb0eeaa3-->
- **Jacobienne directe de la cellule :** le long du rail supérieur, $\partial \mathbf{c}_t / \partial \mathbf{c}_{t-1} = \textrm{diag}(\mathbf{f}_t)$.

<!--en:ed1edc1f-->
::: {.slide title="Projection matricielle fusionnée à 4 portes et vérification" only="pytorch"}

<!--en:61aefc63-->
[Implémentation du LSTM]{.kicker}

<!--en:f933c041-->
Comme $\mathbf{i}_t$, $\mathbf{f}_t$, $\tilde{\mathbf{c}}_t$ et $\mathbf{o}_t$ lisent tous $(\mathbf{x}_t, \mathbf{h}_{t-1})$, empiler leurs poids dans $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ et $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$ permet de calculer les quatre pré-activations en un seul produit matriciel par lots à chaque pas :

<!--en:adcf8cc0-->
La boucle programmée de zéro coïncide avec la couche fusionnée `nn.LSTM` à l'erreur d'arrondi `float32` près ($\sim 10^{-7}$), ce qui permet d'exploiter les noyaux fusionnés de la bibliothèque à l'entraînement.

<!--en:2ef06a9a-->
::: {.slide title="Projection matricielle fusionnée à 4 portes et vérification" only="jax"}

<!--en:61aefc63-2-->
[Implémentation du LSTM]{.kicker}

<!--en:f933c041-2-->
Comme $\mathbf{i}_t$, $\mathbf{f}_t$, $\tilde{\mathbf{c}}_t$ et $\mathbf{o}_t$ lisent tous $(\mathbf{x}_t, \mathbf{h}_{t-1})$, empiler leurs poids dans $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ et $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$ permet de calculer les quatre pré-activations en un seul produit matriciel par lots à chaque pas :

<!--en:0b6a34a6-->
La boucle programmée de zéro coïncide avec `nnx.LSTMCell` à l'erreur d'arrondi `float32` près ($\sim 10^{-7}$), ce qui permet d'exploiter les noyaux fusionnés de la bibliothèque à l'entraînement.

<!--en:7a6217cd-->
::: {.slide title="Unités récurrentes à portes (GRU) : réinitialisation et mise à jour couplées"}

<!--en:72ee2d92-->
[Architecture du GRU]{.kicker}

<!--en:9987a487-->
Le GRU (Cho et al., 2014) fusionne la cellule et l'état caché en un unique vecteur $\mathbf{h}_t \in \mathbb{R}^d$ gouverné par deux portes :

<!--en:9a4bdf79-->
- **Porte de réinitialisation $\mathbf{r}_t$ et porte de mise à jour $\mathbf{z}_t$ :** calculées toutes deux par $\sigma(\mathbf{W}_{\textrm{x}\cdot}\mathbf{x}_t + \mathbf{W}_{\textrm{h}\cdot}\mathbf{h}_{t-1} + \mathbf{b}_\cdot)$.

<!--en:981a5fec-->
- **Candidat filtré par réinitialisation :** $\mathbf{r}_t$ contrôle quelle part de l'état passé entre dans la proposition non linéaire :
  $$\tilde{\mathbf{h}}_t = \tanh\big(\mathbf{W}_\textrm{xh}\mathbf{x}_t + \mathbf{W}_\textrm{hh}(\mathbf{r}_t \odot \mathbf{h}_{t-1}) + \mathbf{b}_\textrm{h}\big)$$

<!--en:0c562117-->
- **Interpolation convexe ($i_t = 1 - f_t$) :**
  $$\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$$

<!--en:dbe0dff9-->
::: {.slide title="LSTM et GRU : compromis structurels et systèmes"}

<!--en:61810873-->
[Comparaison architecturale]{.kicker}

<!--en:1c126ac6-->
- **Nombre d'états et de portes :** un LSTM transporte deux vecteurs $(\mathbf{c}_t, \mathbf{h}_t)$ contrôlés par 3 portes indépendantes ($8d^2$ paramètres) ; un GRU transporte un seul vecteur $\mathbf{h}_t$ muni de 2 portes ($6d^2$ paramètres, soit $25\%$ de moins).

<!--en:ebb04294-->
- **Mécanisme d'encadrement :** un LSTM borne $\mathbf{h}_t$ à la lecture par $\tanh(\mathbf{c}_t)$, tandis que la combinaison convexe $\mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$ du GRU maintient automatiquement $\mathbf{h}_t \in [-1, 1]^d$.

<!--en:cb528d8a-->
::: {.slide title="Test synthétique de résistance : le banc d'essai de rappel différé"}

<!--en:5e7332f1-->
[Protocole expérimental]{.kicker}

<!--en:2f678452-->
Les équations à portes *représentent* des mémoires longues, mais la descente de gradient les découvre-t-elle réellement ? On évalue la rétention sur le **rappel différé** synthétique :

<!--en:56caead4-->
- **Structure de la tâche :** le pas $1$ présente un symbole cible tiré dans $\{0, \ldots, 7\}$, suivi de $T - 1$ jetons aléatoires de bourrage tirés dans $\{8, \ldots, 15\}$. Au pas $T$, le réseau doit identifier le symbole initial (exactitude au hasard $= 1/8 = 0.125$).

<!--en:44e65bed-->
- **Architecture (`RecallModel`) :** plongement de jetons ($d_\textrm{in} = 32$) $\to$ couche récurrente unique ($d = 64$, poids normaux de LeCun) $\to$ classifieur linéaire au pas $T$, entraîné pendant $1{,}500$ pas d'Adam ($\text{lr} = 3 \times 10^{-3}$, taille du lot $128$).

<!--en:e28e7fc3-->
::: {.slide title="Piège : des portes à biais nul démarrent avec une mémoire de 1 pas"}

<!--en:4f4ec00e-->
[Risque lié à l'initialisation]{.kicker}

<!--en:60de47a1-->
- **Demi-vie initiale d'un pas :** avec $\mathbf{b}_\textrm{f} = \mathbf{0}$, les portes démarrent à $\sigma(0) = 1/2$, atténuant le gradient direct du pas $T$ au pas $1$ d'un facteur $2^{-(T-1)}$.

<!--en:44b8bb72-->
- **Mur de soupassement numérique dès $T \ge 50$ :** alors que $2^{-19} \approx 1.9 \times 10^{-6}$ à $T=20$ survit en `float32`, $2^{-49} \approx 1.8 \times 10^{-15}$ à $T=50$ est effacé par arrondi lorsque l'état l'ajoute aux contributions en $O(1)$ des pas récents.

<!--en:7b1b562c-->
::: {.slide title="Initialisation par porte de maintien et encadrement de la cellule"}

<!--en:e33612ff-->
[Biais chrono et porte de maintien]{.kicker}

<!--en:7c18aee3-->
- **Horizon initial de 100 pas :** fixer $b_\textrm{f} = +5$ fait démarrer les portes à $\sigma(5) \approx 0.9933$ ($\tau_{1/2} \approx 103$ pas), préservant $0.9933^{50} \approx 71\%$ du gradient sur $50$ pas.

<!--en:d27dfe23-->
- **Biais d'entrée apparié ($b_\textrm{i} = -5$) :** laisser $b_\textrm{i} = 0$ laisse les cellules LSTM croître jusqu'à $|c_t| \le 0.5 / 0.0067 \approx 75$ ; fixer $b_\textrm{i} = -b_\textrm{f} = -5$ couple $i_t = 1 - f_t$ de sorte que $|c_t| \le 1$.

<!--en:a4fea71a-->
::: {.slide title="Initialisation d'un RNN ordinaire : régime limite ou contractant"}

<!--en:fa72b027-->
[Analyse du rayon spectral]{.kicker}

<!--en:ea14933f-->
Avant l'entraînement, comparaison de deux initialisations d'une matrice récurrente $\mathbf{W}_\textrm{hh}$ de taille $64 \times 64$ pour un RNN ordinaire :

<!--en:2432fe21-->
- **Loi normale de LeCun ($\mathcal{N}(0, 1/64)$) :** d'après la loi circulaire de la théorie des matrices aléatoires, les valeurs propres remplissent le disque unité ($\rho \approx 1.02$) bien que la plus grande valeur singulière vaille $\approx 2.0$. De petits états portés par les modes propres dominants ne s'évanouissent ni n'explosent.

<!--en:445b54d6-->
- **Loi uniforme par défaut ($\mathcal{U}[-1/8, 1/8]$) :** présente une variance égale à $1/3$ de celle de la loi normale de LeCun, donnant un rayon spectral $\rho \approx 0.62$ et contractant tout signal d'un facteur $\sim 0.6^k$.

<!--en:2ea6e4f5-->
::: {.slide title="Résultats du rappel différé de 20 à 200 pas de temps"}

<!--en:dfdf448d-->
[Résultats empiriques]{.kicker}

<!--en:f3e35938-->
Exactitude sur deux graines aléatoires pour des délais $T \in \{20, 50, 100, 200\}$ (hasard $= 0.125$) :

<!--en:7646dc3b-->
Initialiser les biais d'oubli et de mise à jour à $+5$ (`keep gate`) transforme un échec complet ($0.12$) dès $T \ge 50$ en une exactitude de $1.00$ pour chaque graine et chaque délai jusqu'à $T = 200$.

<!--en:b248e9d2-->
::: {.slide title="Pourquoi l'initialisation des portes décide du rappel à longue portée"}

<!--en:c77cc3d1-->
[Interprétation du balayage de rappel]{.kicker}

<!--en:6fada77c-->
Comparer les trois paires de modèles du tableau de rappel différé permet d'isoler l'effet de l'architecture de celui de l'initialisation :

<!--en:f02ff73c-->
- **LSTM et GRU à biais nul :** le GRU résout $T = 20$ ($1.00$) tandis que le LSTM y reste instable ($0.2$–$1.00$) ; tous deux retombent au hasard ($0.12$–$0.14$) pour $T \in \{50, 100, 200\}$ car une contribution en $2^{-49}$ s'annule par arrondi en `float32`.

<!--en:8b469768-->
- **LSTM et GRU à porte de maintien :** architecture et nombre de paramètres identiques, mais démarrer à $\sigma(5) = 0.993$ procure **une exactitude de $1.00$ sur chaque exécution** de $T = 20$ à $T = 200$.

<!--en:29f7f6f1-->
- **RNN ordinaire au régime limite ou contractant :** le RNN de LeCun ($\rho \approx 1.02$) transporte sporadiquement le symbole jusqu'à $T = 100$ (avec une forte variance entre graines), tandis que le RNN uniforme ($\rho \approx 0.62$) est aléatoire jusqu'à $T = 50$ et échoue systématiquement à partir de $T = 100$.

<!--en:143507d0-->
Les portes remplacent le réglage fragile des valeurs propres d'une matrice entière par **une décroissance apprise unité par unité**, à condition que les biais initiaux maintiennent ouvert l'horizon du gradient.

<!--en:671fc43b-->
::: {.slide title="Bancs d'essai linguistiques équitables via un empilement résiduel commun"}

<!--en:7a563f94-->
[L'architecture SeqLM]{.kicker}

<!--en:16332701-->
- **Architecture contrôlée :** plongement d'octets $\to$ $4$ blocs résiduels pré-normalisés ($d = 256$, MLP GELU de largeur $4d$) $\to$ LayerNorm + tête de sortie sur des fenêtres WikiText-103 de 128 octets.

<!--en:c0c2dc4d-->
- **Isolement du mélangeur :** seul `mixer(·)` change au fil des sections §{sec_lstm}–§{num:sec_hybrids}.

<!--en:99503069-->
::: {.slide title="WikiText-103 au niveau des octets : comparaison directe des mélangeurs"}

<!--en:a94e4287-->
[Banc d'essai de modélisation du langage]{.kicker}

<!--en:71a0f821-->
Deux exécutions par configuration rapportant le nombre de paramètres, la perte globale de validation (nats/octet), la perte par tranche de positions (`0-15`, `16-63`, `64-127`) et le temps par pas d'entraînement :

<!--en:376d2625-->
::: {.slide title="Analyse des résultats sur WikiText-103 et de la latence par pas"}

<!--en:8d68a0f4-->
[Qualité face au coût par pas]{.kicker}

<!--en:5b9a50d9-->
Trois leçons systèmes et de modélisation se dégagent du banc d'essai WikiText-103 :

<!--en:554bcf87-->
1. **L'empilement résiduel comble le retard du RNN ordinaire :** placer simplement $4$ couches étroites de RNN $\tanh$ au sein de `SeqLM` atteint $\sim 1.35$ nat/octet, égalant le GPT SwiGLU à 6 blocs du chapitre §{num:chap_transformers} et surpassant l'empilement GELU `attention` à 4 blocs ($1.38$) pour ce budget de $1{,}000$ pas.

<!--en:2fbf567c-->
2. **Les portes l'emportent sur le simple ajout de paramètres :** remplacer le RNN ordinaire par un `LSTM` ou un `GRU` abaisse la perte de $0.05$ nat/octet jusqu'à $\sim 1.30$, alors qu'élargir le RNN ordinaire aux $3.81\text{M}$ de paramètres du GRU (`RNN, d=302`) ne comble pas un tiers de cet écart ($\sim 1.33$).

<!--en:f849879b-->
3. **Coût par pas :** `LSTM` et `GRU` prennent **$1.4\times$–$3\times$ plus de temps par pas** que le RNN ordinaire car chaque pas calcule trois ou quatre produits de portes au lieu d'un seul. Tous trois attendent $\mathbf{h}_{t-1}$ ; le balayage en longueur de la section §{sec_linear-recurrence} isole ce coût.

<!--en:7f673778-->
::: {.slide title="Vérification des acquis : demi-vies des portes et bornes de saturation"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:38a668a3-->
Résolvez les trois questions de conception suivantes :

<!--en:a945c0d7-->
1. Si la porte d'oubli d'un LSTM est maintenue à $f_t = 0.99$, quelle est sa demi-vie mémorielle en nombre de pas, et quelle fraction d'un gradient cellulaire direct survit après $k = 100$ pas ?

<!--en:34910dc4-->
2. Pourquoi `init_keep_gate` fixe-t-il le biais de la porte d'entrée du LSTM à $b_\textrm{i} = -5$ en parallèle de $b_\textrm{f} = +5$, alors que le GRU n'a besoin que de $b_\textrm{z} = +5$ ?

<!--en:0aa2aab7-->
3. Pourquoi l'écrêtage du gradient peut-il stabiliser un RNN de rayon spectral $\rho = 1.3$, mais ne peut-il pas corriger un LSTM à biais nul sur un rappel différé de $100$ pas ?

<!--en:557b98b6-->
**Réponses :**

<!--en:7b6e0fba-->
1. Demi-vie $\tau_{1/2} = \ln 2 / \ln(1/0.99) \approx \mathbf{69\text{ steps}}$ ; après $100$ pas, $0.99^{100} \approx \mathbf{36.6\%}$ du gradient direct survit.

<!--en:16a6fdb9-->
2. Le GRU couple automatiquement son poids d'entrée à $1 - z_t = 1 - \sigma(5) = \sigma(-5)$ ; dans un LSTM, laisser $b_\textrm{i} = 0$ ($i_t = 0.5$) laisse les états cellulaires croître jusqu'à $0.5 / (1 - 0.9933) \approx 75$, ce qui sature $\tanh(c_t)$.

<!--en:b02d74d4-->
3. L'écrêtage réduit par homothétie les gradients trop grands, tandis que $2^{-99} \approx 1.6 \times 10^{-30}$ tombe à zéro par soupassement en `float32` lorsqu'il est additionné aux gradients récents, détruisant toute information directionnelle.

<!--en:850eef61-->
::: {.slide title="Résumé : architectures récurrentes ordinaires et à portes"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:d9461fc0-->
| Architecture / Configuration | Chemin mémoriel direct | Paramètres récurrents ($d_\textrm{in}=d$) | Exactitude de rappel à $T=200$ | WikiText-103 (nats/octet) | Profondeur à l'entraînement |

<!--en:05f7c249-->
| **RNN ordinaire (échelle uniforme)** | $\tanh(\mathbf{W}_\textrm{hh}\mathbf{h}_{t-1} + \cdots)$, $\rho \approx 0.62$ | $2d^2$ | $0.12$ (hasard) | – | $T$ pas séquentiels |

<!--en:448fd2e5-->
| **RNN ordinaire (loi normale de LeCun)** | $\tanh(\mathbf{W}_\textrm{hh}\mathbf{h}_{t-1} + \cdots)$, $\rho \approx 1.02$ | $2d^2$ | $0.12$–$0.24$ (jusqu'à $1.00$ à $T=100$) | $1.346$–$1.349$ ($1.332$–$1.337$ à $d=302$) | $T$ pas séquentiels |

<!--en:9bf0431c-->
| **LSTM (biais de portes nul)** | $\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$, $f_0 = 0.5$ | $8d^2$ | $0.12$ (hasard dès $T \ge 50$) | **$1.292$–$1.296$** | $T$ pas séquentiels |

<!--en:10618da9-->
| **GRU (biais de portes nul)** | $\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1-\mathbf{z}_t)\odot \tilde{\mathbf{h}}_t$ | $6d^2$ | $0.12$–$0.13$ (hasard dès $T \ge 50$) | **$1.297$–$1.300$** | $T$ pas séquentiels |

<!--en:47cfde43-->
| **LSTM / GRU (porte de maintien $+5$)** | Porte initiale $\sigma(5) = 0.993$ ($\tau_{1/2} \approx 103$) | $8d^2$ / $6d^2$ | **$1.00$** (toutes graines) | – | $T$ pas séquentiels |
