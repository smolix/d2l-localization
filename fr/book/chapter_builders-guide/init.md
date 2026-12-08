<!--en:8e665c76-->
# Initialisation

<!--en:5a0276f0-->
Tous les réseaux de neurones que nous avons entraînés jusqu'ici partaient de poids aléatoires, généralement tirés par l'initialiseur par défaut du framework. Or la :numref:`sec_numerical_stability` a montré à quel point ce point de départ peut être impitoyable : si chaque couche amplifie ou atténue légèrement les activations, un empilement profond compose ce facteur de manière exponentielle et bloque l'entraînement avant même qu'il ne commence.

<!--en:6ce14970-->
Cette même section a également établi le remède pour une couche isolée : tirer les poids avec un écart-type $g/\sqrt{n_\textrm{in}}$, où $n_\textrm{in}$ désigne la largeur d'entrée de la couche et où le *gain* $g$ compense la fonction d'activation qui suit, soit $g = \sqrt{2}$ avant une unité linéaire rectifiée (ReLU, initialisation de He, :numref:`subsec_he_init`) et $g = 1$ pour une sortie linéaire. Sous cette règle, chaque couche préserve le carré moyen de son entrée.

<!--en:290b36c7-->
Vous pourriez penser qu'appliquer cette règle à chaque couche règle la question de l'initialisation une bonne fois pour toutes. Étonnamment, il n'en est rien. Dans un réseau résiduel, les activations explosent encore avec la profondeur même lorsque chaque couche individuelle respecte l'initialisation de He. Chaque bloc résiduel ajoute la sortie de son corps $f$ (:numref:`sec_model_construction`) à son entrée. Si ce corps préserve le carré moyen de l'entrée et produit une sortie non corrélée à l'entrée, leur somme présente un carré moyen *double*. Sur 32 blocs résiduels, l'écart-type des activations gonfle d'un facteur $2^{16} \approx 65{,}000$ avant même le moindre pas de gradient.

<!--en:9d316d5d-->
Une initialisation saine dépend donc du *câblage de l'architecture*, et non des seuls types de couches pris isolément ; il nous faut dès lors des mécanismes propres pour appliquer des règles sur mesure à travers tout un arbre de modules. La première moitié de cette section couvre les aspects pratiques : appliquer des initialiseurs sur l'ensemble d'un arbre de modules, borner les tirages extrêmes à l'aide de lois normales tronquées, écrire des initialiseurs personnalisés et modifier des poids sur place. Prenez le temps d'étudier attentivement la seconde moitié, dans laquelle nous analysons la croissance de la variance au fil des blocs résiduels et la corrigeons en réduisant l'échelle de la projection de sortie de chaque bloc ou en l'annulant.

<!--en:d794788b-->
## Application d'initialiseurs

<!--en:9f3f4f2a-->
Comme nous l'avons vu à la :numref:`sec_numerical_stability`, les initialiseurs par défaut des couches linéaires n'appliquent pas l'initialisation de He (:numref:`subsec_he_init`). Pour appliquer l'initialisation de He (ou la mise à l'échelle résiduelle dépendant de la profondeur que nous établirons sous peu) à l'ensemble d'un modèle, nous parcourons l'arbre de modules (:numref:`sec_model_construction`). Ci-dessous, nous comparons l'initialisation par défaut et l'initialisation de He sur un empilement ReLU de 10 couches de largeur 256 (sans biais) alimenté par 1024 entrées suivant une loi normale centrée réduite.

<!--en:09971a39-->
L'initialiseur par défaut de Gluon tire selon $U(-0.07, 0.07)$. L'appel `net.initialize(init.MSRAPrelu(factor_type='in', slope=0), force_reinit=True)` applique l'initialisation de He ($g = \sqrt{2}$) sur tout l'arbre de blocs en écrasant les poids existants :

<!--en:2330a90c-->
L'initialiseur par défaut de PyTorch tire selon $U(-1/\sqrt{n_\textrm{in}}, 1/\sqrt{n_\textrm{in}})$ (soit un sixième de la variance de He). L'appel `net.apply(init_he)` invoque `init_he` sur chaque sous-module en utilisant la fonction sur place `nn.init.kaiming_normal_` (tiret bas final) afin que les références `nn.Parameter` existantes demeurent intactes :

<!--en:90400139-->
Keras utilise par défaut la loi uniforme de Glorot. Pour réinitialiser un modèle Keras existant, nous parcourons `model.layers` et affectons sur place un nouveau tirage via `assign`, en instanciant une nouvelle classe `initializer_class()` par couche car une instance d'initialiseur Keras sans graine fixée rejoue les mêmes nombres lorsqu'elle est réutilisée :

<!--en:2509bf53-->
NNX utilise par défaut la loi normale de LeCun (la moitié de la variance de He). Nous parcourons `nnx.iter_modules(model)`, découpons une nouvelle clé aléatoire pour chaque couche `nnx.Linear` et mettons à jour `layer.kernel[...]` sur place avec `nnx.initializers.he_normal()` :

<!--en:f7fa322f-->
Avec l'initialiseur par défaut, le carré moyen de sortie s'effondre de plusieurs ordres de grandeur parce que chaque couche multiplie la variance par un facteur strictement inférieur à 1. Le passage à l'initialisation de He ramène aussitôt le carré moyen de sortie à un facteur d'environ deux autour de 1 (le carré moyen d'entrée), la dispersion résiduelle provenant simplement des fluctuations aléatoires de largeur finie qui se composent sur dix couches.

<!--en:a0c185f9-->
Ce schéma résume toute l'interface. Les chapitres suivants l'encapsulent dans des fonctions utilitaires, telles que `init_cnn` pour les réseaux convolutifs, mais chacune n'est qu'une fonction analogue à `init_he` transmise à `apply`.

<!--en:68e70fa3-->
### Lois normales tronquées

<!--en:031a2497-->
Une gaussienne centrée réduite donne la bonne variance, mais ses queues s'étendent jusqu'à l'infini. Pour une minuscule couche, cela porte rarement à conséquence ; sur les $10^8$ poids d'un grand modèle, en revanche, des dizaines d'éléments tombent presque à coup sûr au-delà de cinq écarts-types. Afin d'éviter ces valeurs aberrantes initiales, les modèles modernes de langage et de vision tels que BERT et le Vision Transformer tirent leurs poids selon une *loi normale tronquée* qui rejette et retire tout échantillon situé hors d'un multiple fixé de $\sigma$ :cite:`Devlin.Chang.Lee.ea.2018,Dosovitskiy.Beyer.Kolesnikov.ea.2021`. L'écrêtage des queues réduit aussi légèrement la variance, ce que certaines implémentations compensent par un rééchelonnage tandis que d'autres la laissent telle quelle.

<!--en:dde7d87f-->
Comme `mxnet.init` ne dispose pas de loi normale tronquée intégrée, nous retirons dans une boucle tous les éléments situés hors de $\pm 2\sigma$ :

<!--en:865db9a3-->
`nn.init.trunc_normal_` attend des bornes de troncature *absolues* `a` et `b` (égales à $\pm 2$ par défaut), de sorte que tronquer à $\pm 2\sigma$ pour `std=0.02` exige de passer `a=-0.04, b=0.04` :

<!--en:e7538756-->
`tf.keras.initializers.TruncatedNormal` tronque à $\pm 2\sigma$ sans rééchelonnage (tandis que `HeNormal` tronque puis rééchelonne pour atteindre la variance cible) :

<!--en:c81d9fca-->
`nnx.initializers.truncated_normal` exprime les bornes en multiples de $\sigma$ (`lower=-2.0, upper=2.0` par défaut) :

<!--en:3070ac10-->
Sur un million de tirages issus d'une loi normale centrée réduite mise à l'échelle avec $\sigma = 0.02$, les poids extrêmes approchent $5\sigma = 0.1$, tandis que la loi normale tronquée garantit $|w| \leq 0.04$. L'écrêtage des queues abaisse l'écart-type empirique de $0.02$ à environ $0.0176$. Les recettes à $\sigma$ fixe comme BERT acceptent simplement cette légère baisse, alors que les schémas à préservation de variance rééchelonnent les tirages après troncature afin d'atteindre exactement la variance cible.

<!--en:571b69e3-->
## Initialiseurs personnalisés et modifications directes

<!--en:9cf8b1b0-->
Chaque fois que les initialiseurs intégrés ne correspondent pas à ce qu'exige un article ou une architecture, nous pouvons écrire notre propre initialiseur ou modifier directement les tenseurs de paramètres. Les deux approches s'appuient sur l'interface d'initialisation propre à chaque framework :

<!--en:6250ce76-->
Dans Gluon, un initialiseur est une sous-classe de `init.Initializer` dont la méthode `_init_weight` remplit sur place le tableau qui lui est transmis.

<!--en:a1fe1c6a-->
Dans PyTorch, un initialiseur est une fonction qui écrase un paramètre sur place.

<!--en:c8d611cc-->
Dans Keras, un initialiseur est un objet qui associe un tenseur à `(shape, dtype)` : sous-classez `tf.keras.initializers.Initializer` et implémentez `__call__`. Les couches en acceptent ensuite une instance via leurs arguments d'initialiseur.

<!--en:aa45a973-->
Dans NNX, un initialiseur est n'importe quelle fonction de signature `(key, shape, dtype) -> array`.

<!--en:902e89a0-->
### Une règle à gain paramétrable

<!--en:e90c85b3-->
Nous implémentons maintenant la règle normale paramétrée par le gain présentée en introduction : tirer des poids d'écart-type $g/\sqrt{n_\textrm{in}}$ pour n'importe quel gain choisi $g$. L'initialisation de He correspond à $g = \sqrt{2}$, et nos expériences ci-dessous sur les réseaux résiduels testeront également $g = 1$, $g = 1/\sqrt{N}$ (pour $N$ blocs) et $g = 0$ sur la projection de sortie de chaque bloc. Écrire un seul initialiseur réutilisable couvre proprement ces quatre cas.

<!--en:3c1cfdd3-->
La sous-classe stocke le gain. Un poids Gluon est de forme $(n_\textrm{out}, n_\textrm{in})$ :

<!--en:d2114cd4-->
La fonction suit la convention de `torch.nn.init` : elle écrase sur place le tenseur qui lui est remis, et son nom se termine par un tiret bas. Un poids PyTorch est de forme $(n_\textrm{out}, n_\textrm{in})$ :

<!--en:708ae98b-->
La sous-classe stocke le gain. Un noyau Keras est de forme $(n_\textrm{in}, n_\textrm{out})$ :

<!--en:a166fe8a-->
Une fonction du gain renvoie l'initialiseur. Un noyau NNX est de forme $(n_\textrm{in}, n_\textrm{out})$ :

<!--en:1621841d-->
### Modifications directes

<!--en:394186ab-->
Il nous arrive de vouloir modifier directement la valeur des paramètres, soit juste après l'initialisation, soit après le chargement de poids. Comme la fonction ReLU est positivement homogène, diviser par deux les poids de la dernière couche de notre empilement à dix couches divise par deux chaque activation de sortie et doit par conséquent diviser par quatre le carré moyen de sortie.

<!--en:d09c81f1-->
`weight.data()[:] *= 0.5` modifie sur place le tableau sous-jacent en dehors de `autograd.record()`.

<!--en:b59385f9-->
Encadrez les modifications sur place des tenseurs feuilles `nn.Parameter` par `with torch.no_grad():` afin que la différenciation automatique ne les rejette pas.

<!--en:1ca11600-->
`w.assign(0.5 * w)` met à jour la variable `tf.Variable` sur place en dehors de tout `GradientTape`.

<!--en:f1fbd632-->
`kernel[...] *= 0.5` modifie le tableau contenu dans la variable suivie `nnx.Param`.

<!--en:fc0e538e-->
Effectivement, le carré moyen de sortie tombe exactement au quart de sa valeur précédente.

<!--en:3a31b6a7-->
## Initialisation des réseaux résiduels

<!--en:e05a429d-->
### Croissance de la variance au fil des blocs

<!--en:675db8eb-->
Plus haut, nous avons affirmé qu'un empilement résiduel profond explose dès l'initialisation même lorsque chaque couche prise isolément respecte la règle de He. Pour le démontrer, notons qu'un bloc résiduel calcule $\mathbf{x}_{k+1} = \mathbf{x}_k + f_k(\mathbf{x}_k)$. Reprenons le corps à deux couches de la :numref:`sec_model_construction`, élargi d'un facteur quatre en son milieu comme dans de nombreux blocs résiduels modernes et transformeurs : une couche linéaire de largeur $d$ vers $4d$, une fonction ReLU, puis une *projection de sortie* linéaire ramenant de $4d$ à $d$. Tous les biais sont initialisés à zéro. La première couche utilise l'initialisation de He ($g = \sqrt{2}$) puisqu'elle est suivie d'une fonction ReLU, tandis que la projection de sortie utilise un écart-type $g/\sqrt{4d}$ pour un gain $g$ laissé libre ($g = 1$ correspondant à la règle usuelle des couches linéaires établie à la :numref:`sec_numerical_stability`).

<!--en:666bb71c-->
![Carré moyen du signal en chaque point d'un bloc résiduel. La couche de He double $m_k$, la fonction ReLU le divise à nouveau par deux, et la projection de sortie le multiplie par $g^2$. La branche identité transporte $m_k$ autour du corps, et les deux carrés moyens s'additionnent à la sortie.](../img/bg-res-variance.svg)

<!--en:f9ef1c3c-->
Notons $m_k$ le carré moyen des éléments de $\mathbf{x}_k$ ; la :numref:`fig_bg_res-variance` retrace son évolution à travers le bloc. Le passage dans la première couche linéaire double $m_k$, puis la fonction ReLU le ramène de moitié à $m_k$ (:numref:`subsec_he_init`). La projection de sortie multiplie ensuite ce carré moyen par $4d \cdot g^2/(4d) = g^2$, de sorte que la sortie du corps $f_k(\mathbf{x}_k)$ possède un carré moyen égal à $g^2 m_k$. Vient alors l'étape cruciale : comme les poids de la projection de sortie sont centrés et indépendants de $\mathbf{x}_k$, la sortie du corps $f_k(\mathbf{x}_k)$ est non corrélée au signal direct $\mathbf{x}_k$. Leurs carrés moyens s'additionnent donc :

<!--en:9558c174-->
Chaque bloc gonfle le carré moyen des activations d'un facteur $1 + g^2 > 1$ dès que $g \neq 0$. Pour $g = 1$, chaque bloc double la variance, si bien qu'au bout de $N$ blocs l'écart-type des activations croît d'un facteur $2^{N/2}$ : $2\times$ après 2 blocs, $16\times$ après 8 blocs et $65{,}536\times$ après 32 blocs. Chaque couche a pourtant respecté la règle locale de préservation de la variance d'une couche isolée, mais le réseau dans son ensemble a explosé parce que cette règle locale ignore la connexion résiduelle qui réinjecte l'entrée à chaque bloc.

<!--en:041f0e21-->
### Réduction d'échelle de la projection de sortie

<!--en:071c6ddb-->
Sur $N$ blocs, le facteur multiplicatif par bloc se compose en $(1 + g^2)^N$. Maintenir les activations à une échelle maîtrisée à profondeur arbitraire impose donc de réduire $g$ lorsque $N$ augmente. Choisir $g^2 = 1/N$, c'est-à-dire mettre à l'échelle la projection de sortie de chaque corps d'un facteur $1/\sqrt{N}$, borne proprement cette accumulation :

<!--en:647ea4c7-->
puisque $(1 + 1/N)^N$ croît strictement vers $e$. L'écart-type des activations croît désormais d'au plus $\sqrt{e} \approx 1.65$ quelle que soit la profondeur ($1.5$ après 2 blocs, $1.60$ après 8 et $1.64$ après 32). Cette même mise à l'échelle en $1/\sqrt{N}$ est largement employée en pratique : GPT-2 :cite:`Radford.Wu.Child.ea.2019`, par exemple, réduit d'un facteur $1/\sqrt{N}$ l'écart-type initial de la projection de sortie de chaque *branche* résiduelle, où $N$ désigne le nombre total de branches résiduelles du réseau. Ses blocs normalisent leurs entrées, de sorte que la croissance est additive plutôt que multiplicative (voir les exercices), et ce même rééchelonnage maintient la somme bornée. Fixup :cite:`Zhang.Dauphin.Ma.2019` établit une mise à l'échelle dépendant de la profondeur de même nature pour des réseaux résiduels totalement dépourvus de couches de normalisation.

<!--en:688036a4-->
### Projections de sortie nulles

<!--en:d2050dd3-->
Que se passe-t-il si nous poussons cette idée à la limite en posant $g = 0$ ? À première vue, une initialisation à zéro paraît dangereuse : annuler *tous* les poids enferme à jamais toutes les unités cachées dans une symétrie identique (:numref:`sec_numerical_stability`). Annuler *uniquement* la projection de sortie de chaque corps résiduel produit un tout autre effet. Au pas zéro, chaque corps renvoie zéro, de sorte que chaque bloc agit exactement comme l'identité et que le réseau tout entier démarre dans un régime parfaitement stable tandis que la profondeur entre progressivement en action au fil de l'entraînement. La symétrie ne fige jamais l'apprentissage parce que la première couche du corps conserve ses poids aléatoires : dès la première passe arrière, la projection de sortie reçoit un gradient non nul (puisque ses entrées issues de la ReLU sont non nulles) et s'écarte immédiatement de zéro ; à partir du deuxième pas, les gradients circulent librement vers la première couche également. La :numref:`fig_bg_zero-out-proj` illustre ces trois étapes et les oppose au piège d'une initialisation intégralement nulle.

<!--en:4fa35449-->
![Annulation de la seule projection de sortie $W_{\mathrm{out}}$ d'un corps résiduel. Lors de la première passe avant, le corps produit $f = 0$, si bien que le bloc réalise l'identité, mais les activations cachées $\mathbf{h}$ sont non nulles. La première passe arrière attribue donc à $W_{\mathrm{out}}$ le gradient non nul $\boldsymbol{\delta}\mathbf{h}^\top$, où $\boldsymbol{\delta}$ désigne le gradient arrivant à la sortie du corps, tandis que $W_{\mathrm{in}}$ n'en reçoit aucun. Dès le pas suivant, les deux couches s'entraînent. Ligne du bas : lorsque les deux couches sont initialisées à zéro, $\mathbf{h} = 0$ et aucune des deux couches ne reçoit jamais de gradient.](../img/bg-zero-out-proj.svg)

<!--en:2bd65afb-->
Les branches initialisées à zéro s'inscrivent dans une lignée bien établie. :citet:`Goyal.Dollar.Girshick.ea.2017` ont annulé le facteur d'échelle final de chaque bloc résiduel afin d'entraîner des ResNet avec de grands mini-lots. Fixup associe des projections de sortie nulles à sa mise à l'échelle dépendant de la profondeur. Des travaux ultérieurs remplacent la matrice nulle par un unique scalaire apprenable par branche initialisé à zéro :cite:`De.Smith.2020,Bachlechner.Majumder.Mao.ea.2021`.

<!--en:f4419e59-->
### Mesure de la variance selon la profondeur

<!--en:9f32ca44-->
Vérifions maintenant empiriquement ces trois prédictions. `WideResidualBlock` implémente notre bloc résiduel $d \to 4d \to d$ à l'aide de notre initialiseur normal personnalisé à gain réglable, avec un gain égal à $\sqrt{2}$ sur la couche d'expansion et un paramètre configurable `out_gain` sur la projection de sortie :

<!--en:f6b03778-->
Ensuite, `std_across_depth` construit un empilement de `num_blocks` blocs de largeur 64, lui fournit 256 entrées suivant $\mathcal{N}(0, 1)$ et relève l'écart-type des activations à l'entrée ainsi qu'à la sortie de chaque bloc :

<!--en:b7b94990-->
Nous comparons les trois régimes de gain : sans rééchelonnage ($g = 1$), rééchelonné ($g = 1/\sqrt{N}$) et nul ($g = 0$), en affichant les écarts-types finaux pour $N = 2, 8, 32$ et en traçant le profil complet en fonction de la profondeur pour $N = 32$ :

<!--en:49d922c0-->
Les courbes empiriques confirment notre analyse. L'empilement non rééchelonné croît d'environ $\sqrt{2}$ par bloc (une droite en échelle logarithmique), atteignant entre environ 20 000 et 200 000 après 32 blocs (la plupart des tirages individuels se situent légèrement en dessous de la valeur théorique $\sqrt{\mathbb{E}[m_{32}]} = 65{,}536$, car le produit de facteurs aléatoires strictement positifs engendre une distribution asymétrique à droite dont la médiane est inférieure à la racine carrée de sa moyenne). Avec des activations initiales déjà de l'ordre de plusieurs dizaines de milliers, il est illusoire de tenter d'entraîner l'empilement non rééchelonné. À l'inverse, l'empilement rééchelonné en $1/\sqrt{N}$ demeure confortablement compris entre 1,4 et 1,9 à toute profondeur, conformément à notre prédiction de 1,5 à 1,65, tandis que l'annulation des projections de sortie maintient l'écart-type exactement à 1 sur l'ensemble des 32 blocs.

<!--en:86496eb7-->
Exécuter un diagnostic rapide sur une passe avant comme celui-ci détecte immédiatement une initialisation défectueuse avant de gaspiller du temps GPU à l'entraînement. Notez toutefois qu'il ne permet pas de savoir si la mise à l'échelle en $1/\sqrt{N}$ ou l'initialisation à zéro convergera le plus vite une fois l'entraînement lancé : toutes deux préservent l'échelle du signal au pas zéro, et ne diffèrent que par le fait que les branches résiduelles démarrent actives ou s'éveillent au cours des premières mises à jour.

<!--en:b1cb85bb-->
Enfin, gardez à l'esprit que l'initialisation ne régit que le pas zéro. À mesure que les pas de gradient modifient les poids, rien dans la seule initialisation ne garantit que les activations demeurent bien calibrées ; c'est là qu'interviennent les couches de normalisation (:numref:`sec_batch_norm`).

<!--en:30ac03ff-->
## Résumé

<!--en:1d69c352-->
Les initialiseurs par défaut des frameworks n'utilisent pas l'initialisation de He ; les réseaux profonds dépourvus de couches de normalisation exigent donc une initialisation explicite (appliquée via les arguments du constructeur, des fonctions parcourant l'arbre complet ou des modifications directes sur place), et les lois normales tronquées évitent les rares valeurs aberrantes extrêmes dans les grands modèles. Point essentiel, les règles de variance par couche (:numref:`sec_numerical_stability`) ne suffisent pas pour les architectures résiduelles : réinjecter la sortie du corps de chaque bloc dans son entrée multiplie le carré moyen des activations par $1 + g^2$, ce qui fait exploser le choix $g = 1$ d'un facteur $\sqrt{2}$ par bloc. Mettre à l'échelle la projection de sortie de chaque bloc d'un facteur $1/\sqrt{N}$ plafonne la croissance des activations à $\sqrt{e}$ quelle que soit la profondeur $N$, tandis qu'annuler cette projection de sortie fait démarrer chaque bloc comme l'identité sans enfermer le réseau dans la symétrie.

<!--en:2294243a-->
## Exercices

<!--en:0b8f0959-->
1. **Loi normale tronquée.** Pour une loi normale tronquée à
   $\pm 2\sigma$ : quelle fraction des tirages cette coupure rejette-t-elle, et dans quelle proportion
   réduit-elle l'écart-type ? Aucune de ces deux quantités n'admet d'expression
   fermée élémentaire ; exprimez-les toutes deux en fonction de la densité et de la fonction de répartition de la loi normale centrée réduite, puis évaluez-les à l'aide de valeurs tabulées.
   Vérifiez l'écart-type obtenu par rapport à la sortie affichée lors de la
   démonstration de la :numref:`subsec_truncated_normals`, ainsi que la fraction rejetée
   en comptant les éléments du tirage normal non tronqué qui tombent
   au-delà de $\pm 2\sigma$.

<!--en:e7513012-->
2. [code] **Entrées normalisées.** De nombreux réseaux résiduels normalisent
   l'entrée de chaque corps : celui-ci lit $\mathbf{x}_k / r_k$, où $r_k$
   désigne la moyenne quadratique des éléments de $\mathbf{x}_k$ pour chaque
   exemple, au lieu de $\mathbf{x}_k$.
    1. Montrez que la sortie du corps a alors un carré moyen égal à $g^2$, quelle que soit
       l'échelle de $\mathbf{x}_k$, et qu'avec $m_0 = 1$ le carré moyen
       après $N$ blocs vaut $1 + N g^2$. Comment cette croissance avec la profondeur
       se compare-t-elle à celle des blocs non normalisés étudiés dans cette section ?
    1. Quel gain maintient le carré moyen en sortie de l'empilement égal à 2
       pour tout $N$ ? Comparez-le à la mise à l'échelle employée par GPT-2.
    1. Ajoutez cette normalisation à `WideResidualBlock`, mesurez l'écart-type
       en fonction de la profondeur pour $g = 1$ et $g = 1/\sqrt{N}$ à $N = 32$,
       et comparez ces résultats à vos prédictions ainsi qu'à la
       courbe mesurée dans la :numref:`subsec_variance_across_depth`.

<!--en:8ea92892-->
3. [code] **Initialisation de Kaiming.** Implémentez les initialiseurs de Kaiming (He)
   de la :numref:`subsec_he_init`, uniforme et normal, munis d'un
   argument explicite `nonlinearity` permettant de basculer le gain entre `'relu'`
   et `'linear'`.
    1. Vérifiez les deux sur les poids d'une couche à 512 entrées et 256
       sorties en examinant la moyenne, l'écart-type et l'étendue des valeurs : comparez l'initialiseur normal
       à l'initialiseur normal à gain réglable de cette
       section, et l'initialiseur uniforme à sa
       borne théorique et à son écart-type prédit. Expliquez toute différence observée sur
       l'étendue.
    1. Appliquez votre initialiseur normal à l'empilement de la
       :numref:`subsec_variance_across_depth` avec le gain `'relu'` sur
       les deux couches de chaque bloc. Prédisez le facteur par lequel chaque bloc
       multiplie le carré moyen, et confrontez-le à une courbe expérimentale
       ajoutée au graphique de la :numref:`subsec_variance_across_depth`.

    *Adapté du cours CMU 10-714, [Homework 2](https://github.com/dlsyscourse/hw2)
    et [Homework 4](https://github.com/dlsyscourse/hw4).*

<!--en:87579008-->
4. [code] **Gradients selon la profondeur.** ● La passe arrière à travers un bloc
   multiplie le gradient par la transposée de la jacobienne de
   $\mathbf{x} \mapsto \mathbf{x} + f(\mathbf{x})$.
    1. Reprenez le raisonnement de cette section pour la passe arrière. Montrez que
       le corps multiplie le carré moyen du gradient par $g^2$,
       bien que la passe arrière somme sur les sorties de chaque couche
       plutôt que sur ses entrées, de sorte que chaque bloc le multiplie à nouveau par
       $1 + g^2$.
    1. Vérifiez cette prédiction pour les trois choix de gain à $N = 32$ :
       calculez le gradient de la somme des sorties de l'empilement par
       rapport à son entrée, et comparez son carré moyen à celui du
       gradient en sortie.

<!--en:4e24f4d9-->
5. [code] **Calibrage guidé par les données.** ● Initialisez l'empilement de la
   :numref:`subsec_variance_across_depth` avec le choix de gain non rééchelonné,
   puis calibrez-le bloc par bloc sur un mini-lot
   d'entrées de variance unitaire.
   Pour chaque bloc successivement, propagez le mini-lot en avant jusqu'à ce bloc,
   mesurez l'écart-type de la sortie de son corps
   $f_k(\mathbf{x}_k)$, et rééchelonnez la projection de sortie du bloc afin que
   cet écart-type devienne égal à $1/\sqrt{N}$. Cette procédure adapte
   l'initialisation séquentielle par couche à variance unitaire proposée par
   :citet:`Mishkin.Matas.2016` à un empilement résiduel.
    1. Expliquez pourquoi les blocs doivent être calibrés dans l'ordre plutôt que tous
       simultanément à partir d'une seule passe avant.
    1. Expliquez pourquoi le calibrage vise la sortie du corps plutôt que
       la sortie complète du bloc $\mathbf{x}_k + f_k(\mathbf{x}_k)$.
    1. Prédisez l'écart-type à la sortie de l'empilement ainsi calibré.
       Tracez la courbe de l'écart-type en fonction de la profondeur pour l'empilement calibré aux côtés de
       celle du gain rééchelonné analytiquement, et expliquez la différence.

<!--en:c9cd8213-->
[Discussions](https://d2l.discourse.group/t/36754)

<!--en:63ca25c0-->
Initialisation des paramètres<br>**valeurs par défaut · initialiseurs sur tout l'arbre · lois normales tronquées · variance résiduelle $(1 + g^2)^N$ · mise à l'échelle en $1/\sqrt{N}$ et à zéro**

<!--en:ead987e9-->
::: {.slide title="Pourquoi l'initialisation de He par couche explose encore dans les ResNet"}

<!--en:4bb8ae0b-->
[Le paradoxe de l'initialisation résiduelle]{.kicker}

<!--en:9f7049f6-->
- **Connexions directes additives :** chaque bloc résiduel calcule $\mathbf{x}_{k+1} = \mathbf{x}_k + f_k(\mathbf{x}_k)$.

<!--en:99a6e699-->
- **Addition des variances non corrélées :** lorsque $\mathbf{x}_k$ et $f_k(\mathbf{x}_k)$ ont tous deux un carré moyen unitaire et sont non corrélés, leur somme possède un carré moyen **double** (variance $2\times$ par bloc).

<!--en:0950e4cd-->
- **Explosion exponentielle avec la profondeur :** sur $N = 32$ blocs résiduels, l'écart-type des activations est multiplié par $2^{32/2} = 2^{16} = 65{,}536\times$ dès le pas $0$.

<!--en:3d87873d-->
::: {.slide title="Les initialiseurs par défaut n'utilisent pas l'initialisation de He" only="pytorch"}

<!--en:c9f9870b-->
[Pourquoi les choix par défaut écrasent les piles ReLU profondes]{.kicker}

<!--en:3f3a2187-->
- **Multiplicateur de variance par défaut d'une couche ReLU ($\frac{1}{2}n_{\text{in}}\sigma^2$) :** `nn.Linear` tire selon $U(\pm 1/\sqrt{n_{\text{in}}})$, d'où $\sigma^2 = \frac{1}{3n_{\text{in}}}$ et une multiplication du carré moyen par $\frac{1}{6}$ à chaque couche ($6^{-10} \approx 1.7 \times 10^{-8}$ après 10 couches).

<!--en:0324cefa-->
- **L'initialisation de He** ($\sigma^2 = 2/n_{\text{in}}$) maintient ce multiplicateur exactement à $1$.

<!--en:48656355-->
::: {.slide title="Les initialiseurs par défaut n'utilisent pas l'initialisation de He" only="tensorflow"}

<!--en:c9f9870b-2-->
[Pourquoi les choix par défaut écrasent les piles ReLU profondes]{.kicker}

<!--en:667b5732-->
- **Multiplicateur de variance par défaut d'une couche ReLU ($\frac{1}{2}n_{\text{in}}\sigma^2$) :** `Dense` utilise la loi uniforme de Glorot ; pour $n_{\text{in}} = n_{\text{out}}$, cela donne $\sigma^2 = \frac{1}{n_{\text{in}}}$ et un multiplicateur de $\frac{1}{2}$ ($2^{-10} \approx 9.8 \times 10^{-4}$ après 10 couches).

<!--en:0324cefa-2-->
- **L'initialisation de He** ($\sigma^2 = 2/n_{\text{in}}$) maintient ce multiplicateur exactement à $1$.

<!--en:d12b2438-->
::: {.slide title="Les initialiseurs par défaut n'utilisent pas l'initialisation de He" only="jax"}

<!--en:c9f9870b-3-->
[Pourquoi les choix par défaut écrasent les piles ReLU profondes]{.kicker}

<!--en:97d082c1-->
- **Multiplicateur de variance par défaut d'une couche ReLU ($\frac{1}{2}n_{\text{in}}\sigma^2$) :** `nnx.Linear` utilise la loi normale de LeCun, $\sigma^2 = \frac{1}{n_{\text{in}}}$, si bien que chaque couche multiplie le carré moyen par $\frac{1}{2}$ ($2^{-10} \approx 9.8 \times 10^{-4}$ après 10 couches).

<!--en:0324cefa-3-->
- **L'initialisation de He** ($\sigma^2 = 2/n_{\text{in}}$) maintient ce multiplicateur exactement à $1$.

<!--en:cdc8aaf7-->
::: {.slide title="Les initialiseurs par défaut n'utilisent pas l'initialisation de He" only="mxnet"}

<!--en:c9f9870b-4-->
[Pourquoi les choix par défaut écrasent les piles ReLU profondes]{.kicker}

<!--en:2e2cb1d0-->
- **Multiplicateur de variance par défaut d'une couche ReLU ($\frac{1}{2}n_{\text{in}}\sigma^2$) :** `nn.Dense` tire selon $U(-0.07, 0.07)$, soit un multiplicateur de $0.21$ en largeur $256$ ($\approx 1.6 \times 10^{-7}$ après 10 couches).

<!--en:0324cefa-4-->
- **L'initialisation de He** ($\sigma^2 = 2/n_{\text{in}}$) maintient ce multiplicateur exactement à $1$.

<!--en:97915821-->
::: {.slide title="Appliquer l'initialisation de He sur un arbre de 10 couches"}

<!--en:40fcfc2c-->
[Initialisation à l'échelle de l'arbre]{.kicker}

<!--en:3327a490-->
- Parcourir l'arbre de modules pour appliquer l'initialisation de He ($\sigma = \sqrt{2 / n_{\text{in}}}$) rétablit le carré moyen de sortie d'un empilement ReLU de 10 couches à l'ordre de l'unité.

<!--en:6c981907-->
::: {.slide title="Parcourir l'arbre pour appliquer l'initialisation de He"}

<!--en:40fcfc2c-2-->
[Initialisation à l'échelle de l'arbre]{.kicker}

<!--en:bc871219-->
::: {.slide title="Les lois normales tronquées éliminent les valeurs aberrantes initiales"}

<!--en:2e227be1-->
[Borner les tirages dans les queues à grande échelle]{.kicker}

<!--en:50d85ee0-->
- Sur $10^8$ poids, une gaussienne produit des dizaines de valeurs aberrantes $>5\sigma$. BERT et ViT emploient une **loi normale tronquée** qui retire les échantillons hors de $\pm 2\sigma$ (écart-type $\approx 0.88\times$) :

<!--en:b382ea61-->
::: {.slide title="Écrire un initialiseur personnalisé paramétré par le gain" only="pytorch,mxnet"}

<!--en:b3fa61f9-->
[Interface d'initialiseur personnalisé]{.kicker}

<!--en:65b4a3cf-->
- Implémentation d'un initialiseur normal réutilisable d'écart-type $\sigma = g / \sqrt{n_{\text{in}}}$ (les poids sont stockés sous la forme `(n_out, n_in)`) :

<!--en:3c28b707-->
::: {.slide title="Écrire un initialiseur personnalisé paramétré par le gain" only="tensorflow,jax"}

<!--en:b3fa61f9-2-->
[Interface d'initialiseur personnalisé]{.kicker}

<!--en:aef389a6-->
- Implémentation d'un initialiseur normal réutilisable d'écart-type $\sigma = g / \sqrt{n_{\text{in}}}$ (les noyaux sont stockés sous la forme `(n_in, n_out)`) :

<!--en:9de1d271-->
::: {.slide title="Modifier directement sur place les tenseurs de paramètres"}

<!--en:f4dd4886-->
[Manipulation directe des poids]{.kicker}

<!--en:32be834a-->
Les tenseurs de paramètres peuvent aussi être rééchelonnés ou modifiés directement sur place. Comme la fonction ReLU est positivement homogène, diviser par deux les poids de la dernière couche divise par quatre le carré moyen de sortie :

<!--en:52e8d812-->
::: {.slide title="Établir la croissance de la variance à travers un bloc résiduel"}

<!--en:c82ffbad-->
[Analyse de variance d'un bloc résiduel]{.kicker}

<!--en:5cb33b84-->
1. **L'expansion suivie de ReLU préserve l'échelle d'entrée :** la couche de He $d \to 4d$ ($\text{Var} = 2/d$) double le carré moyen à $2m_k$, puis ReLU le ramène de moitié à $m_k$.

<!--en:1e112da2-->
2. **La projection de sortie multiplie par $g^2$ :** la projection $4d \to d$ ($\text{Var} = g^2/(4d)$) donne au corps un carré moyen égal à $g^2 m_k$.

<!--en:024d4efc-->
3. **La branche directe et le corps non corrélés s'additionnent :** $\mathbb{E}[\mathbf{x}_k^\top f_k(\mathbf{x}_k)] = 0 \implies m_N = (1 + g^2)^N m_0$.

<!--en:7fb08e55-->
::: {.slide title="Trois régimes de gain pour des piles résiduelles de profondeur N"}

<!--en:44f46334-->
[Maîtriser l'accumulation en profondeur]{.kicker}

<!--en:125ac519-->
- **Sans rééchelonnage ($g = 1$) :** double la variance à chaque bloc ($m_N = 2^N m_0$), faisant exploser l'écart-type des activations d'un facteur $2^{16} = 65{,}536\times$ pour $N = 32$.

<!--en:e701b842-->
- **Rééchelonné selon la profondeur ($g = 1/\sqrt{N}$, GPT-2) :** multiplie la variance par $1 + 1/N$ à chaque bloc, bornant $m_N \le e\,m_0$ ($\text{std} \le \sqrt{e} \approx 1.65\times$).

<!--en:6f339093-->
- **Initialisé à zéro ($g = 0$, Fixup) :** fait démarrer chaque bloc résiduel comme une fonction identité exacte ($m_N = m_0$, $\text{std} = 1.00\times$).

<!--en:685cfc63-->
::: {.slide title="Pourquoi un facteur 1/√N plafonne la croissance à √e à toute profondeur"}

<!--en:ccee0831-->
[La règle de mise à l'échelle résiduelle de GPT-2]{.kicker}

<!--en:10773cc4-->
- **Borne indépendante de la profondeur :** comme $(1 + 1/N)^N \nearrow e$, l'écart-type des activations ne dépasse jamais $\sqrt{e} \approx 1.65\times$ l'échelle d'entrée, que le modèle compte 8, 32 ou 1000 blocs.

<!--en:7c37133f-->
- **Usage en pratique :** GPT-2 réduit d'un facteur $1/\sqrt{N}$ l'écart-type initial de la projection de sortie de chaque branche résiduelle.

<!--en:781f5f9d-->
::: {.slide title="Pourquoi annuler les projections de sortie évite le piège de symétrie"}

<!--en:75f1be44-->
[Projections de sortie nulles (g = 0)]{.kicker}

<!--en:0c83a622-->
- **Pas 0 (réseau identité) :** annuler *uniquement* la projection de sortie ($\mathbf{W}_{\text{out}} = \mathbf{0}$) impose $f_k(\mathbf{x}_k) = \mathbf{0}$, d'où $\mathbf{x}_{k+1} = \mathbf{x}_k$ avec variance unitaire.

<!--en:ed7d43e8-->
- **Passe arrière du pas 1 (rupture du zéro) :** comme la couche d'expansion ($d \to 4d$) possède des poids aléatoires de He, ses activations après ReLU $\mathbf{h}_k$ sont non nulles et distinctes.

<!--en:560efa37-->
- **Réveil dès le premier pas :** $\nabla_{\mathbf{W}_{\text{out}}} L = (\nabla_{\mathbf{x}_{k+1}} L)\mathbf{h}_k^\top \neq \mathbf{0}$ met à jour $\mathbf{W}_{\text{out}}$ au pas 1, de sorte que les gradients se propagent dans le corps dès le pas 2.

<!--en:23468837-->
::: {.slide title="WideResidualBlock à gain de sortie configurable"}

<!--en:5e7332f1-->
[Protocole expérimental]{.kicker}

<!--en:ca2d0705-->
Les trois régimes sont évalués sur un bloc résiduel $d \to 4d \to d$ (`WideResidualBlock`, largeur $d = 64$) utilisant l'initialisation de He ($g = \sqrt{2}$) sur la couche d'expansion et `out_gain` sur la projection de sortie :

<!--en:cc2c4972-->
::: {.slide title="Mesurer l'écart-type des activations selon la profondeur"}

<!--en:70e4f6ac-->
[Diagnostic sur la passe avant]{.kicker}

<!--en:7901f818-->
`std_across_depth` empile `num_blocks` blocs de largeur $d = 64$, injecte un mini-lot de 256 vecteurs $\mathcal{N}(0, 1)$ et relève l'écart-type empirique après chaque bloc :

<!--en:94131e87-->
::: {.slide title="Vérification empirique sur 32 blocs résiduels"}

<!--en:24d6ce89-->
[Accord entre théorie et mesure]{.kicker}

<!--en:bd9175e1-->
La mesure de $g = 1$, $1/\sqrt{N}$ et $0$ sur $N \in \{2, 8, 32\}$ blocs confirme la loi $(1+g^2)^N$ :

<!--en:81229fdc-->
- **Toujours vérifier la passe avant au pas 0 :** faire passer un seul lot de variance unitaire à travers une nouvelle architecture détecte une explosion de variance en quelques millisecondes.

<!--en:36c90c3c-->
::: {.slide title="Vérification des acquis : initialisation et mise à l'échelle résiduelle"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:4f7fedec-->
Calculer les multiplicateurs de variance dans ces trois scénarios d'initialisation :

<!--en:3355259e-->
1. Un perceptron multicouche ReLU à 10 couches ($256 \to 256$, sans biais) utilise un initialiseur $\mathcal{U}(-1/\sqrt{n_{\text{in}}}, 1/\sqrt{n_{\text{in}}})$. Par quel facteur chaque couche multiplie-t-elle le carré moyen des activations, et que se passe-t-il après 10 couches ?

<!--en:0c1c1141-->
2. Un initialiseur tire selon $\mathcal{N}(0, \sigma^2)$, tronque à $\pm 2\sigma$ (ce qui réduit l'écart-type d'un facteur $0.88$), puis rééchelonne les poids pour obtenir un écart-type final $\sigma = 0.02$. Quelle est la valeur absolue maximale $|w|$ possible après ce rééchelonnage ?

<!--en:ebce58c3-->
3. Quel est le plus grand gain $g$ sur la projection de sortie qui maintient le carré moyen après $N = 100$ blocs résiduels en deçà de $3\times$ le carré moyen d'entrée ?

<!--en:557b98b6-->
**Réponses :**

<!--en:c774da1f-->
1. **$\frac{1}{6}$ par couche ($6^{-10} \approx 1.7 \times 10^{-8}$ après 10 couches) :** $\text{Var}(w) = \frac{1}{3 n_{\text{in}}}$ multiplie la variance par $\frac{1}{3}$, puis ReLU la divise par deux pour donner $\frac{1}{6}$.

<!--en:f2eadc11-->
2. **$|w|_{\max} = \frac{2\sigma}{0.88} \approx 2.27\sigma = 0.0455$ :** le rééchelonnage divise la borne de troncature $\pm 0.04$ par $0.88$.

<!--en:547ac629-->
3. **$g \le \sqrt{3^{1/100} - 1} \approx \sqrt{\ln(3)/100} \approx 0.105$** (proche de $1/\sqrt{100} = 0.10$, qui donne $1.01^{100} \approx 2.70$).

<!--en:efdf9274-->
::: {.slide title="Résumé : initialisation des paramètres"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:f2767a5e-->
- **Initialisation par couche et sur tout l'arbre :** $\sigma = g/\sqrt{n_{\text{in}}}$ ($g = \sqrt{2}$ pour ReLU) appliqué sur tout l'arbre de modules évite l'atténuation du signal en profondeur ; les lois normales tronquées écrêtent les valeurs aberrantes $>2\sigma$.

<!--en:1e256ed2-->
- **Accumulation de la variance résiduelle :** $m_{k+1} = (1 + g^2)m_k \implies m_N = (1 + g^2)^N m_0$ explose en $2^N$ lorsque $g = 1$.

<!--en:554487e1-->
- **Mise à l'échelle des branches résiduelles :** fixer le gain de la projection de sortie à $g = 1/\sqrt{N}$ plafonne la croissance de l'écart-type à $\sqrt{e} \approx 1.65\times$, tandis que $g = 0$ démarre exactement comme l'identité.
