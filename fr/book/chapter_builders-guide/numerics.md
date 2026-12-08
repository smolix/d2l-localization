<!--en:e2043a49-->
# Formats numériques

<!--en:ccc19a83-->
Tous les tenseurs de nos modèles ont jusqu'ici utilisé la virgule flottante sur 32 bits (fp32), sans que nous nous demandions si les réseaux de neurones ont réellement besoin d'autant de bits. Réduire de moitié la largeur en bits rapporte immédiatement sur le double plan de la mémoire et du débit de calcul : le modèle à 8 milliards de paramètres qui sert de fil conducteur à ce chapitre occupe 32 GB pour ses poids en précision 32 bits contre seulement 16 GB en 16 bits, et les GPU modernes exécutent les multiplications matricielles 16 bits au moins deux fois plus vite qu'en 32 bits. Pouvons-nous entraîner en 16 bits tout en retrouvant le même modèle ?

<!--en:389dab82-->
Pas de façon naïve. Les formats sur 16 bits sont nettement plus grossiers et ouvrent la porte à deux modes de défaillance silencieux qui ne lèvent aucune erreur à l'exécution. En fp16, $300^2$ subit déjà un dépassement de capacité vers `inf`, inondant l'entraînement de valeurs `inf` et NaN. En bf16, ajouter $0.001$ à un poids égal à $1$ arrondit le résultat directement à $1$, bloquant silencieusement l'apprentissage alors même que les gradients semblent parfaitement sains.

<!--en:facb2fdc-->
Cette section montre comment entraîner de manière fiable en 16 bits tout en évitant ces deux écueils. Chaque tenseur possède un *dtype* (son format numérique), et tout format arbitre entre *plage dynamique* (jusqu'où peuvent aller en grandeur ou en petitesse les nombres représentables) et *précision* (la finesse de l'espacement entre deux nombres adjacents). L'*entraînement en précision mixte* (mixed-precision training) conserve une copie maîtresse des poids en fp32 afin que les minuscules mises à jour issues des gradients s'accumulent fidèlement, tout en exécutant les coûteuses multiplications matricielles et en stockant les activations en 16 bits, en y associant une *mise à l'échelle de la perte* (loss scaling) en fp16 pour éviter que les petits gradients ne subissent un soupassement vers zéro. Tandis que la :numref:`sec_parameters` comptait les octets par paramètre, nous maîtrisons ici le nombre d'octets par valeur numérique. La deuxième sous-section (promotion de types et conversion d'un modèle) constitue un aide-mémoire pratique que vous pouvez parcourir rapidement. Tous les exemples s'exécutent sur CPU comme sur GPU ; les accélérations effectives du calcul 16 bits requièrent toutefois les unités matricielles des GPU, que nous mesurons à la :numref:`sec_use_gpu`.

<!--en:a88f1a64-->
## Formats à virgule flottante

<!--en:86cc19a8-->
### Plage dynamique et précision

<!--en:cadfff4a-->
Le simple fait d'élever 300 au carré dans les deux formats 16 bits met en lumière les deux manières bien distinctes dont une faible précision peut piéger un calcul (300 n'a rien d'exotique au sein d'un réseau de neurones, où un logit non normalisé ou une somme intermédiaire de variance atteint aisément cet ordre de grandeur) :

<!--en:1b3a70ab-->
MXNet ne prend en charge bf16 que partiellement et ne peut pas entraîner de poids en bf16 ; nous travaillons donc ici en fp16 et n'élevons 300 au carré qu'en fp16. En bf16, le résultat vaudrait 90 112.

<!--en:03799ea0-->
En fp16 (*demi-précision*), $300^2$ dépasse immédiatement la capacité maximale et donne `inf`, car sa plus grande valeur finie n'est que de 65 504. En bf16 (brain floating point), le résultat demeure fini (90 112 au lieu de 90 000), mais subit déjà une erreur d'arrondi dès le troisième chiffre significatif. Les deux formats tiennent sur 16 bits ; ils répartissent simplement ces bits autrement. Tout nombre flottant normalisé stocke un bit de signe $s$, un exposant $e$ et une mantisse sur $t$ bits codant une fraction $f \in [0, 1)$, ce qui représente la valeur

<!--en:1bde83c0-->
Les bits d'exposant gouvernent la plage dynamique (les plus grandes et les plus petites valeurs absolues $|x|$ que le format peut représenter), tandis que les bits de mantisse gouvernent la précision relative : entre $1$ et $2$, deux nombres représentables adjacents sont espacés de $2^{-t}$, et entre $2^e$ et $2^{e+1}$, ils sont espacés de $2^{e-t}$, ce qui maintient un espacement relatif uniforme à toutes les échelles. Les trois formats que nous utilisons répartissent leurs bits de la manière suivante :

<!--en:1aa87e21-->
| format | signe | exposant | mantisse |

<!--en:c0692661-->
| fp32   | 1     | 8        | 23       |

<!--en:43191e09-->
| bf16   | 1     | 8        | 7        |

<!--en:3201724b-->
| fp16   | 1     | 5        | 10       |

<!--en:d29aceba-->
Le compromis saute immédiatement aux yeux. Le format bf16 conserve l'intégralité des 8 bits d'exposant de fp32 tout en ramenant la mantisse à 7 bits, offrant ainsi toute la plage dynamique de fp32 au prix d'une résolution plus grossière. Le format fp16 fait le choix inverse en conservant 10 bits de mantisse mais seulement 5 bits d'exposant : des pas locaux plus fins, mais une plage dynamique considérablement réduite. Nous pouvons vérifier à la main les deux résultats ci-dessus : avec 5 bits d'exposant, $e$ parcourt $[-14, 15]$, ce qui plafonne fp16 à $2^{15}(2 - 2^{-10}) = 65504$. Avec 7 bits de mantisse, les valeurs bf16 comprises entre $2^{16}$ et $2^{17}$ sont espacées de $2^9 = 512$, si bien que 90 000 tombe entre $175 \cdot 512 = 89600$ et $176 \cdot 512 = 90112$ et s'arrondit à la valeur la plus proche, soit 90 112.

<!--en:149abb7b-->
La :numref:`fig_bg_float-formats` représente côte à côte ces budgets binaires (voir la :numref:`sec_mdl-numerical-stability-conditioning` pour une étude approfondie de l'arithmétique IEEE en virgule flottante).

<!--en:69f19240-->
![Disposition binaire des formats du tableau, alignés sur le bit de signe de sorte qu'une barre plus longue indique davantage de bits : bf16 conserve l'exposant de 8 bits de fp32, tandis que fp16 et bf16 partagent les mêmes 16 bits selon deux choix opposés.](../img/bg-float-formats.svg)

<!--en:0b37d631-->
Nous pouvons interroger les limites numériques exactes de chaque format via `finfo`, en nous concentrant sur trois champs : `max` (plus grande valeur finie), `tiny` (plus petite valeur *normale* strictement positive) et `eps` (l'écart $2^{-t}$ juste au-dessus de 1). En dessous de `tiny`, lorsque l'exposant atteint son plancher, le format se dégrade progressivement à travers des nombres *sous-normaux* régulièrement espacés jusqu'à zéro : en fp16, ce sont les multiples de $2^{-24}$, de sorte qu'une valeur proche de $3 \times 10^{-5}$ conserve encore 9 bits significatifs, tandis qu'une valeur proche de $10^{-7}$ n'en garde plus qu'un seul.

<!--en:8f3901aa-->
`mnp.finfo` nomme la plus petite valeur normale `smallest_normal` plutôt que `tiny`. Pour bf16, omis dans cette cellule, les trois grandeurs valent `max` $3.39 \times 10^{38}$, `tiny` $1.18 \times 10^{-38}$ et `eps` $2^{-7} \approx 0.0078$.

<!--en:b1df3d91-->
TensorFlow ne dispose pas de son propre `finfo` pour bf16. Ces valeurs proviennent de `ml_dtypes`, le petit paquet qui définit le type bf16 employé par TensorFlow.

<!--en:41b1e754-->
Comme bf16 partage l'exposant de 8 bits de fp32, il possède exactement le même `tiny` que fp32 et quasiment le même `max`, tandis que son `eps` de $0.0078$ procure deux à trois chiffres décimaux de précision. Le format fp16 résout trois à quatre chiffres décimaux, mais subit un dépassement de capacité au-delà de 65 504, bascule dans les nombres sous-normaux en dessous de $6.1 \times 10^{-5}$ et ne peut représenter aucune valeur strictement positive inférieure à $2^{-24} \approx 6.0 \times 10^{-8}$. Lequel de ces deux manques pénalise le plus l'apprentissage profond ? Les activations et les gradients s'étalent couramment sur de nombreux ordres de grandeur ; sortir de la plage représentable transforme catastrophiquement les valeurs en `inf` ou en zéro, alors qu'une précision légèrement plus grossière n'introduit qu'un léger bruit d'arrondi. C'est pourquoi bf16 s'est imposé comme le format d'entraînement 16 bits par défaut sur le matériel moderne, laissant fp16 principalement aux générations antérieures de GPU et à l'inférence.

<!--en:b1be5b05-->
### Arrondi des petites mises à jour

<!--en:89914b9b-->
Là où l'espacement grossier de bf16 nuit *réellement*, c'est lors de la mise à jour des paramètres. Un pas de descente de gradient déplace un poids de $\eta g$, quantité souvent inférieure ou égale à $10^{-3}$ fois l'ordre de grandeur du poids. Avec l'arrondi au plus proche, tout pas inférieur à la moitié de l'espacement local disparaît purement et simplement. Ci-dessous, nous ajoutons $10^{-3}$ et $10^{-4}$ à un poids égal à $1$ dans chaque format :

<!--en:a6e8a227-->
Pour bf16, omis dans cette cellule, les deux sommes donnent `1.0000000`.

<!--en:cfd77475-->
En fp32, les deux incréments sont pris en compte sans perte. En bf16, dont l'espacement au voisinage de 1 vaut $2^{-7} \approx 0.0078$, tous deux sont ramenés par arrondi à 1, laissant le poids totalement figé. En fp16 (espacement $2^{-10} \approx 0.00098$), le pas de $10^{-3}$ survit (arrondi à un pas de grille) tandis que $10^{-4}$ s'évanouit. La :numref:`fig_bg_update-swamping` représente les deux grilles à la même échelle : une mise à jour n'est enregistrée que si elle écarte le poids de plus d'un demi-pas de grille. Stocker directement les poids sur 16 bits peut donc bloquer l'optimisation alors même que tous les gradients sont exacts, raison pour laquelle l'entraînement conserve des poids maîtres en fp32.

<!--en:4b821142-->
![La grille bf16 (en haut) et la grille fp16 (en bas) au voisinage d'un poids égal à 1, tracées à la même échelle. L'intervalle grisé regroupe les valeurs que l'arrondi ramène à 1 ; il s'étend sur un demi-pas de grille de chaque côté, et l'espacement en dessous de 1 est moitié moindre qu'au-dessus. En bf16, la mise à jour $1 + 10^{-3}$ tombe dans cet intervalle et est perdue. En fp16, elle en sort et s'arrondit au point de grille suivant, $1 + 2^{-10}$.](../img/bg-update-swamping.svg)

<!--en:5ed0c3f8-->
## Promotion de types et conversion d'un modèle

<!--en:e2b34395-->
### Promotion

<!--en:c3d1eb2d-->
Quel dtype obtient-on lorsqu'une expression combine des opérandes de types différents ? Testons l'addition d'un tenseur fp16 avec un tenseur fp32, un flottant Python et un tenseur entier :

<!--en:631308e1-->
Combiner deux tenseurs flottants promeut le résultat vers le format le plus large (et fp16 + bf16 est promu en fp32), de sorte qu'un seul tenseur fp32 égaré promeut silencieusement tout un calcul aval sur 16 bits en fp32. Les littéraux flottants Python et les tenseurs entiers ne provoquent pas la promotion des tenseurs flottants.

<!--en:1653e4aa-->
TensorFlow n'effectue jamais de promotion implicite entre dtypes de tenseurs : combiner fp16 et fp32 lève une `InvalidArgumentError`, sauf conversion explicite avec `tf.cast`.

<!--en:cb7a9569-->
### Conversion d'un modèle

<!--en:67db367f-->
Puisque les paramètres ne sont que des tenseurs, nous pouvons convertir un modèle entier en 16 bits. Tout au long de cette section, nous utilisons notre MLP sur Fashion-MNIST issu de la :numref:`sec_mlp-implementation` : 784 entrées, une couche cachée ReLU de 256 unités et 10 sorties, avec des poids tirés selon $\mathcal{N}(0, 0.01^2)$ et des biais nuls (203 530 paramètres occupant 814 120 octets en fp32).

<!--en:78dbf419-->
`net.cast('float16')` convertit tous les paramètres de l'arbre de blocs ; les entrées doivent être converties de façon concordante.

<!--en:b5cae599-->
`net.to(dtype)` (ou `net.bfloat16()`) convertit l'ensemble des paramètres et des tampons ; les couches rejettent les entrées dont le dtype ne correspond pas à celui de leurs poids.

<!--en:746729d6-->
Passer `dtype='bfloat16'` à la construction définit à la fois `variable_dtype` et `compute_dtype` sur chaque couche Keras, en convertissant automatiquement les entrées lors de l'appel.

<!--en:0ffd0454-->
Les couches Flax NNX séparent le stockage (`param_dtype`, par défaut fp32) du calcul (`dtype`). Appliquer `.astype(jnp.bfloat16)` sur les feuilles `nnx.Param` convertit les poids stockés.

<!--en:2712a7d2-->
La conversion divise immédiatement par deux la mémoire occupée par les paramètres, bien que les frameworks diffèrent sur le comportement d'un modèle 16 bits face à une entrée fp32 : certains la convertissent automatiquement, d'autres rejettent l'incompatibilité de dtype.

<!--en:1e386f60-->
Pour l'*inférence*, convertir un modèle entraîné en 16 bits réduit immédiatement de moitié l'empreinte mémoire de ses poids (sous réserve de vérifier que l'exactitude sur la tâche se maintient). Pour l'*entraînement*, en revanche, conserver les poids uniquement en 16 bits conduit tout droit au piège d'arrondi des petites mises à jour que nous venons d'analyser, comme nous le confirmons empiriquement ci-dessous.

<!--en:cc92e612-->
## Entraînement en précision mixte

<!--en:edcc5a6f-->
### Poids maîtres et calcul en 16 bits

<!--en:b73cffcb-->
Nous semblons confrontés à un dilemme : la fiabilité des mises à jour des poids exige un stockage sur 32 bits, alors que les accélérations matérielles résident dans l'arithmétique sur 16 bits. L'*entraînement en précision mixte* :cite:`Micikevicius.Narang.Alben.ea.2018` lève cette tension en découplant le stockage des paramètres du calcul proprement dit. Nous conservons des *poids maîtres* (master weights) en fp32 afin que chaque petite mise à jour s'accumule sans perte, nous les convertissons en 16 bits pour les multiplications matricielles coûteuses et les activations de la passe avant et de la passe arrière, et nous maintenons en fp32 les réductions sensibles telles que la perte. La :numref:`fig_bg_amp-loop` résume un pas d'entraînement.

<!--en:5dd1d066-->
![Un pas d'entraînement en précision mixte : les poids maîtres en fp32 sont convertis en bf16 pour la passe avant, qui produit des activations en bf16 ; la perte est calculée en fp32 ; la passe arrière produit les gradients, et l'optimiseur les applique aux poids maîtres en fp32. Avec fp16, la perte est également amplifiée avant la passe arrière et les gradients sont réduits d'autant avant la mise à jour.](../img/bg-amp-loop.svg)

<!--en:b02a9f42-->
Nous convertissons le réseau en fp16 (`net.cast('float16')`) et passons `multi_precision=True` à l'optimiseur afin qu'il maintienne en interne des poids maîtres en fp32.

<!--en:d7722fe6-->
`torch.autocast` laisse les paramètres en fp32 et convertit automatiquement en 16 bits les opérations éligibles (multiplications matricielles, convolutions) tout en conservant les réductions et les pertes en fp32.

<!--en:26e4ff12-->
Construire un modèle sous la politique globale `'mixed_bfloat16'` attribue à chaque couche un `variable_dtype` en fp32 et un `compute_dtype` en bf16.

<!--en:36fb72b5-->
Construire des couches NNX avec `dtype=jnp.bfloat16` (en laissant `param_dtype` à sa valeur fp32 par défaut) stocke les poids maîtres en fp32 et exécute les passes avant en bf16.

<!--en:14102884-->
### Entraînement en fp32 et en 16 bits

<!--en:2e2724c9-->
Dans quelle mesure l'arithmétique sur 16 bits affecte-t-elle l'optimisation, et que se passe-t-il lorsque nous supprimons la copie maîtresse en fp32 ? Ci-dessous, nous entraînons trois fois notre MLP par SGD simple sur des mini-lots Fashion-MNIST de 256 images : tout en fp32, poids purement en bf16 (sans copie maîtresse fp32), et précision mixte. Les trois exécutions partent de poids aléatoires identiques et consomment exactement les mêmes mini-lots dans le même ordre.

<!--en:0f6313cc-->
Remarquez le taux d'apprentissage : nous fixons $\eta = 0.01$ (un dixième du taux utilisé à la :numref:`sec_mlp-implementation`) et exécutons 1000 pas (environ quatre époques). Notre analyse d'arrondi explique pourquoi $\eta$ joue un rôle aussi décisif : une mise à jour $\eta g$ disparaît dès qu'elle tombe sous la moitié du pas de grille local en bf16, de sorte qu'un taux d'apprentissage plus faible perd davantage de mises à jour. Un petit taux d'apprentissage n'a rien d'artificiel : tout entraînement réel finit par l'atteindre une fois que son taux d'apprentissage a décru. Juste avant l'entraînement, nous mesurerons la proportion perdue pour chacun de ces deux taux.

<!--en:15c4aa5e-->
Les mini-lots d'entraînement et une tranche de validation de 1024 images étant préchargés en mémoire, `train` exécute $1{,}000$ pas de SGD à $\eta = 0.01$ et renvoie les pertes à chaque pas ainsi que l'exactitude finale en validation :

<!--en:630d971c-->
Un détail d'implémentation de `train` relève d'une bonne habitude système indépendante de la précision : nous conservons les tenseurs de perte par pas sur le périphérique pendant la boucle et ne les convertissons en flottants Python qu'une seule fois à la fin, évitant ainsi un blocage de synchronisation CPU–GPU à chaque pas (:numref:`sec_use_gpu`).

<!--en:826ab51d-->
Comme MXNet ne peut pas entraîner directement des poids en bf16, `bf16_round` arrondit les poids fp32 à la mantisse sur 7 bits de bf16 après chaque pas, tandis que l'exécution en précision mixte utilise fp16 avec `multi_precision=True`.

<!--en:3c56a48e-->
Avant d'entraîner, vérifions l'argument d'arrondi sur le premier mini-lot. Parmi les mises à jour non nulles $\eta g$ de la première couche à l'initialisation, quelle fraction un stockage en bf16 effacerait-il par arrondi à $\eta = 0.01$ et à $\eta = 0.1$, et quelle part de l'amplitude totale des mises à jour ces termes perdus représentent-ils ?

<!--en:e3227b36-->
À $\eta = 0.01$, environ neuf mises à jour sur dix sont effacées par arrondi, et elles portent près des quatre cinquièmes de l'amplitude totale de mise à jour (la « masse » affichée à l'écran) : l'essentiel du pas de gradient n'atteint jamais les poids. À $\eta = 0.1$, environ la moitié des mises à jour restent perdues, mais ce sont les plus petites et elles ne représentent qu'environ 15 % de l'amplitude totale. L'essentiel du pas est alors appliqué, et la défaillance demeure masquée jusqu'à ce que le taux d'apprentissage décroisse. Entraînons maintenant les trois variantes à $\eta = 0.01$.

<!--en:a0e135f0-->
Les courbes de perte en fp32 et en précision mixte se superposent presque parfaitement, avec des exactitudes de validation concordant à environ un point de pourcentage près. Les poids purement en bf16, en revanche, décrochent dès la première centaine de pas : après 1000 pas, leur perte plafonne autour de 1,15 contre 0,85 pour fp32, et l'exactitude de validation reste à la traîne vers 64 % contre 68 %. Exactement comme le prédisait notre expérience scalaire, stocker les poids directement en bf16 efface par arrondi la majeure partie des mises à jour de la première couche, tandis que la précision mixte les applique proprement aux poids maîtres en fp32. Aucune des trois exécutions n'est poussée jusqu'à convergence ; ce qui compte ici est la comparaison à armes égales sur des données et un nombre de pas identiques.

<!--en:24829a89-->
Notons deux réserves importantes quant à ce que la précision mixte apporte ou non. Premièrement, nous n'observons aucune accélération en temps réel sur un minuscule MLP exécuté sur CPU ; les gains de vitesse du 16 bits proviennent des unités matricielles dédiées des GPU opérant sur de grandes multiplications matricielles, que nous évaluerons à la :numref:`subsec_async_dispatch`. Deuxièmement, la précision mixte ne réduit *pas* le plancher mémoire statique par paramètre établi à la :numref:`sec_parameters`, car les poids maîtres et les moments de l'optimiseur demeurent en fp32. L'empreinte de 16 GB évoquée en ouverture s'applique à un modèle 8B converti pour l'*inférence* ; pendant l'*entraînement*, la précision mixte économise la mémoire des activations (en divisant par deux la taille des activations stockées en 16 bits) ainsi que le temps de multiplication matricielle.

<!--en:734dcac4-->
Sous MXNet, l'exécution en précision mixte ci-dessus a effectué ses calculs en fp16 plutôt qu'en bf16 et s'est entraînée sans mise à l'échelle de la perte. La sous-section suivante mesure l'effet de fp16 sur les gradients de ce réseau et précise quand cette mise à l'échelle devient indispensable.

<!--en:f22f8c6a-->
### Mise à l'échelle de la perte pour fp16

<!--en:d25bafc9-->
Avec bf16, les poids maîtres suffisent à compléter la recette. Avec fp16, en revanche, l'étroitesse de la plage d'exposants engendre un second danger vers les petites valeurs : les petits gradients subissent un *soupassement* (underflow). Les amplitudes inférieures à $2^{-14} \approx 6.1 \times 10^{-5}$ tombent dans les nombres sous-normaux et perdent des bits significatifs, et toute valeur inférieure à la moitié du plus petit sous-normal ($\approx 3 \times 10^{-8}$) est directement arrondie à zéro. Un gradient de $10^{-8}$ s'annule en fp16, alors qu'une multiplication par $2^{16}$ le ramène sans encombre dans la plage normale :

<!--en:ca471153-->
Quelle est la fréquence des gradients minuscules en pratique ? Ci-dessous, nous calculons en fp32 les gradients de la première couche de notre MLP sur le premier mini-lot et mesurons quelle fraction des entrées non nulles tombe dans le régime sous-normal ou s'annule en fp16, avec et sans facteur d'échelle $2^{16}$ :

<!--en:216f4fab-->
Environ un tiers des gradients non nuls de la première couche atterrissent dans la plage sous-normale de fp16, et près de deux sur mille subissent un soupassement complet jusqu'à zéro. Sur ce petit MLP, l'impact demeure modéré car seules les entrées les plus infimes disparaissent ; il est d'ailleurs difficile de construire un modèle jouet sur lequel fp16 échoue franchement et soit sauvé par la mise à l'échelle de la perte. Le soupassement sévère frappe les grands modèles profonds où la perte fait la moyenne sur de nombreux jetons ou pixels et où les gradients s'atténuent à travers des dizaines de couches : :citet:`Micikevicius.Narang.Alben.ea.2018` ont constaté que, si plusieurs classifieurs ImageNet s'entraînaient correctement en fp16 sans mise à l'échelle, un détecteur d'objets divergeait et un grand modèle de langage récurrent n'atteignait l'exactitude fp32 qu'une fois la mise à l'échelle de la perte activée.

<!--en:b7601f70-->
Multiplier les gradients par $2^{16}$ élimine la totalité des entrées sous-normales tout en restant largement sous le plafond de dépassement de capacité de fp16 fixé à 65 504. C'est tout le principe de la *mise à l'échelle de la perte* : avant la passe arrière, on multiplie la perte scalaire par une grande constante $S$. Par linéarité de la dérivation, chaque gradient intermédiaire est multiplié par $S$ durant la rétropropagation. Avant le pas de l'optimiseur, on redivise les gradients par $S$ en fp32, où les très petites valeurs sont représentées fidèlement, ce qui laisse la mise à jour mathématique des paramètres strictement inchangée tout en maintenant les gradients intermédiaires fp16 hors de la zone de soupassement.

<!--en:03953dc7-->
Choisir $S$ de manière statique est fragile : trop petit, les gradients subissent un soupassement ; trop grand, les forts gradients dépassent la capacité vers `inf`. La *mise à l'échelle dynamique de la perte* (dynamic loss scaling) automatise ce réglage : on part d'un grand facteur $S$, on inspecte les gradients à chaque pas et, dès qu'apparaît un `inf` ou un NaN, on ignore la mise à jour de l'optimiseur et l'on divise $S$ par deux ; après une série continue de pas valides, on double $S$ afin de rester au plus près du sommet de la plage fp16. La :numref:`fig_bg_loss-scaling` illustre un pas de cette boucle.

<!--en:a1d50e83-->
![Un pas de mise à l'échelle dynamique de la perte. La perte est multipliée par $S$, la passe arrière s'exécute en fp16 et les gradients sont divisés par $S$ en fp32. S'ils sont tous finis, l'optimiseur effectue son pas, et $S$ double après une série de tels pas sans incident. Si l'un d'eux vaut `inf` ou NaN, le pas est ignoré et $S$ est divisé par deux.](../img/bg-loss-scaling.svg)

<!--en:ecadaad3-->
Le `Trainer` de Gluon ne fournit pas de dispositif automatique de mise à l'échelle de la perte ; pour entraîner en fp16, multipliez la perte par $S$ avant la passe arrière et divisez les gradients par $S$ avant la mise à jour de l'optimiseur.

<!--en:e7b1f7ed-->
Optax ne fournit pas de dispositif automatique de mise à l'échelle de la perte (JAX cible principalement les TPU et les GPU modernes dotés du support matériel bf16) ; pour entraîner en fp16, multipliez la perte par $S$ avant la passe arrière et divisez les gradients par $S$ avant la mise à jour de l'optimiseur.

<!--en:06e204d0-->
`torch.amp.GradScaler` automatise la mise à l'échelle dynamique de la perte avec `autocast` en fp16 :

<!--en:47632e7d-->
`tf.keras.mixed_precision.LossScaleOptimizer` enveloppe un optimiseur afin de mettre la perte à l'échelle puis de rétablir l'échelle et vérifier les gradients sous la politique `'mixed_float16'` :

<!--en:e2449b05-->
En conséquence, sur le matériel moderne prenant nativement en charge bf16 (GPU récents, TPU et CPU de serveur), la précision mixte en bf16 sans mise à l'échelle de la perte constitue la recette standard ; fp16 accompagné d'une mise à l'échelle dynamique de la perte reste indispensable sur les GPU plus anciens.

<!--en:b84ad983-->
Une dernière fonctionnalité matérielle accélère les modèles fp32 sans modifier le moindre dtype de tenseur. À partir de l'architecture Ampere de NVIDIA, les multiplications matricielles fp32 peuvent s'exécuter sur les unités matricielles en mode *tf32* : les entrées sont tronquées à la mantisse sur 10 bits de fp16 tout en conservant l'exposant sur 8 bits de fp32, et les produits scalaires s'accumulent pleinement en fp32, procurant des gains de vitesse substantiels tout en concordant avec le fp32 strict sur trois à quatre chiffres significatifs.

<!--en:28a4867a-->
MXNet active tf32 par défaut sur les GPU compatibles (contrôlé via `NVIDIA_TF32_OVERRIDE=0`).

<!--en:94513602-->
TensorFlow active tf32 par défaut sur les GPU compatibles (contrôlé via `tf.config.experimental.enable_tensor_float_32_execution(False)`).

<!--en:19618544-->
JAX active tf32 par défaut sur les GPU compatibles (contrôlé via `jax.default_matmul_precision('float32')`).

<!--en:c220008e-->
PyTorch exécute par défaut des multiplications matricielles fp32 strictes ; `torch.set_float32_matmul_precision('high')` (:numref:`sec_use_gpu`) active tf32.

<!--en:c276086f-->
## Modes de défaillance numérique

<!--en:eee5ba43-->
Trois dangers concrets expliquent l'immense majorité des bogues numériques dans du code en 16 bits : un dépassement de capacité en amont qui se manifeste en aval sous forme de NaN, une exponentielle non décalée qui explose avant que le logarithme final ne puisse la ramener à une échelle modérée, et une longue réduction qui cesse de croître dès que les termes individuels tombent sous le seuil d'arrondi de l'accumulateur.

<!--en:36f7cf6d-->
### Du dépassement de capacité à NaN

<!--en:53cc5294-->
Une perte égale à NaN est rarement la cause première : c'est le plus souvent la conséquence d'un dépassement de capacité antérieur vers `inf`, car les opérations indéterminées comme `inf - inf` ou `inf / inf` produisent NaN :

<!--en:2bc98b26-->
Ce dépassement initial peut survenir plusieurs couches en amont avant qu'un NaN n'atteigne la perte, et dès qu'une seule mise à jour de paramètre contient un NaN, tous les pas suivants sont contaminés. Chaque fois qu'une perte bascule à NaN, commencez par vérifier les plages de valeurs (une opération s'exécute-t-elle en fp16 à proximité de son plafond de 65 504 ?) avant de mettre en cause le taux d'apprentissage ou l'architecture.

<!--en:226bcd8d-->
Pour interrompre immédiatement l'exécution à la première opération produisant `inf` ou NaN lors du débogage, activez `tf.debugging.enable_check_numerics()`.

<!--en:df7541ec-->
Pour interrompre immédiatement l'exécution à la première opération produisant `inf` ou NaN lors du débogage, activez `jax.config.update('jax_debug_nans', True)`.

<!--en:d01706d3-->
### Log-somme-exp

<!--en:16493783-->
L'entropie croisée avec softmax requiert le calcul de $\log \sum_i \exp(x_i)$. Évaluer littéralement cette expression provoque un dépassement de capacité en fp16 même lorsque le résultat final est modeste :

<!--en:69bb28de-->
Bien que la valeur exacte ne soit que de 12,4 environ, le terme intermédiaire $e^{12} \approx 163{,}000$ franchit largement la limite de 65 504 de fp16. Le remède est la translation exacte introduite à la :numref:`subsec_softmax-implementation-revisited` : retrancher l'entrée maximale $m = \max_i x_i$ avant de prendre l'exponentielle, puis rajouter $m$ à la fin,

<!--en:4e5bdd13-->
Chaque exposant du membre de droite est négatif ou nul, ce qui rend tout dépassement de capacité impossible, et le terme le plus grand vaut exactement $e^0 = 1$, ce qui évite tout soupassement vers $\log 0$. En pratique, vous avez rarement besoin de programmer ce décalage vous-même : les routines intégrées de log-softmax et d'entropie croisée l'appliquent automatiquement.

<!--en:a770a33b-->
### Accumulation en fp32

<!--en:00adeb21-->
Les longues sommes accumulées en 16 bits se bloquent silencieusement : dès que le total cumulé devient assez grand, chaque petit terme ajouté tombe sous la moitié du pas de grille local et s'arrondit à zéro. Ci-dessous, nous ajoutons $2^{-10}$ (représenté *exactement* en fp16) 4096 fois dans un accumulateur fp16 face à un accumulateur fp32 :

<!--en:4a20d599-->
Le total exact vaut 4, valeur que l'accumulateur fp32 atteint exactement. L'accumulateur fp16 se fige quant à lui à 2 après 2048 pas : entre 2 et 4, deux valeurs fp16 adjacentes sont espacées de $2^{-9}$, de sorte que $2 + 2^{-10}$ tombe pile au milieu de l'intervalle et que l'arrondi au pair le plus proche le ramène indéfiniment à 2. Les moyennes sur un lot, les totaux de perte sur une époque et les calculs de variance des couches de normalisation partagent tous ce risque ; c'est pourquoi les politiques de précision mixte maintiennent les réductions et les normalisations en fp32, et pourquoi toute réduction personnalisée portant sur des tenseurs 16 bits doit s'accumuler en fp32.

<!--en:d7f562b9-->
Ces trois modes de défaillance remontent à une même racine : une quantité intermédiaire excède la plage dynamique ou la précision d'un format 16 bits alors même que le résultat final y tiendrait aisément. Rappelons également que la précision mixte et le mode tf32 modifient par construction les bits de poids faible de l'arithmétique et ne coïncideront donc jamais bit à bit avec du fp32 pur. Savoir dans quels cas des exécutions *peuvent* être rendues reproductibles bit à bit, et comment y parvenir, fait l'objet de la :numref:`sec_repro`.

<!--en:30ac03ff-->
## Résumé

<!--en:1306b986-->
Les formats à virgule flottante arbitrent entre plage dynamique (bits d'exposant) et précision (bits de mantisse) : fp16 offre un pas local plus fin mais une plage étroite (dépassant sa capacité au-delà de 65 504 et provoquant le soupassement des petits gradients), tandis que bf16 conserve l'exposant complet sur 8 bits de fp32 au prix de deux à trois chiffres décimaux de précision seulement. Stocker les poids directement en 16 bits efface par arrondi les petites mises à jour de gradient et bloque l'entraînement ; l'entraînement en précision mixte conserve donc des poids maîtres en fp32 tout en exécutant les multiplications matricielles et en stockant les activations en 16 bits, égalant ainsi l'exactitude fp32 sur notre MLP Fashion-MNIST là où des poids purement en bf16 décrochent. Avec fp16, la mise à l'échelle dynamique de la perte extrait les gradients de la zone sous-normale et de soupassement lors de la rétropropagation ; bf16 dispense entièrement de cette étape. Enfin, prémunissez le code à basse précision contre les NaN induits par dépassement de capacité en recourant à des opérations log-somme-exp décalées et à des accumulateurs fp32 pour les longues réductions et les normalisations.

<!--en:2294243a-->
## Exercices

<!--en:cbbfb276-->
1. **Mémoire en précision mixte.** L'entraînement avec Adam en fp32 stocke 16 octets par paramètre (:numref:`sec_parameters`). Supposez que `train` utilise Adam au lieu de SGD.
    1. Dans quel dtype la recette de précision mixte de votre framework stocke-t-elle les poids, les gradients et les moyennes mobiles d'Adam entre deux pas ? La précision mixte réduit-elle le nombre d'octets par paramètre ?
    1. Comptez comme activations stockées l'entrée de chaque couche linéaire ainsi que les logits. Pour le MLP de `train`, convertissez ce décompte par exemple en octets en fp32 ainsi que dans le format 16 bits utilisé par `train`. À partir de quelle taille du lot l'économie réalisée sur les activations égale-t-elle l'état d'entraînement persistant de ce MLP ?

<!--en:1619a51c-->
2. **Mise à l'échelle de la perte lors d'un dépassement de capacité.** Sous mise à l'échelle dynamique de la perte (:numref:`subsec_loss_scaling`), un pas dont les gradients rétablis à l'échelle contiennent un `inf` ou un NaN est ignoré et le facteur d'échelle est divisé par deux. Après $N$ pas consécutifs sans incident, le facteur d'échelle est doublé.
    1. Un pas ignoré doit laisser intactes les moyennes mobiles d'Adam. Expliquez ce qui se produirait si ce pas les mettait malgré tout à jour avec le gradient non fini, et ce qui se produirait s'il les mettait à jour après remplacement des entrées non finies par des zéros.
    1. Expliquez pourquoi le facteur d'échelle doit pouvoir croître à nouveau après une série de pas valides au lieu de ne jamais faire que diminuer.
    1. Supposez que chaque pas dépasse la capacité lorsque le facteur d'échelle excède un seuil fixe et qu'aucun pas ne dépasse la capacité en dessous. Une fois le facteur d'échelle stabilisé, quelle fraction des pas est ignorée en fonction de $N$ ? Sans l'hypothèse d'un seuil fixe, quel est le coût d'un $N$ plus grand ?

<!--en:75c0bf01-->
3. [code] **Normalisation en fp16.** Les recettes de précision mixte exécutent les couches de normalisation en fp32. Pour comprendre pourquoi, considérez RMSNorm avec un gain fixé à un (la :numref:`sec_custom_layer` l'implémente sous forme de module). Elle remet à l'échelle une ligne d'entrée $\mathbf{x}$ de largeur $d$ par sa moyenne quadratique,

   $$\frac{\mathbf{x}}{\sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}},$$

   où la petite constante $\epsilon$ protège contre la division par zéro. Évaluez cette expression entièrement en fp16 sur un lot de 64 lignes de largeur $d = 1024$ dont les entrées présentent un écart-type d'environ 100.
    1. Quelle quantité intermédiaire devient `inf` en premier, et que renvoie la couche pour les lignes concernées ?
    1. En supposant les carrés exacts, à partir de quel écart-type d'entrée leur moyenne dépasse-t-elle le maximum représentable en fp16, et à partir de quel écart-type leur somme sur les $d$ entrées le dépasse-t-elle ?

<!--en:d15472d0-->
4. **Le format e4m3fn.** ● Le format fp8 `float8_e4m3fn` comporte un bit de signe, 4 bits d'exposant avec un biais de 7 et 3 bits de mantisse. Établissez ses valeurs `tiny` et `eps`, puis comparez-les à celles de fp16 et bf16. Expliquez le nom `e4m3fn`. Un format doté de la même disposition binaire qui suivrait la convention IEEE réserverait l'exposant composé uniquement de uns à `inf` et NaN. Calculez la plus grande valeur finie de ce format, et expliquez comment `float8_e4m3fn` atteint au contraire une plus grande valeur finie égale à 448.

<!--en:1cacf75c-->
4. [code] **Le format e4m3fn.** ● Affichez `torch.finfo(torch.float8_e4m3fn)` et comparez ses champs `max`, `tiny` et `eps` à ceux de fp16 et bf16. Expliquez le nom `e4m3fn`. Un format doté d'un exposant sur 4 bits et d'une mantisse sur 3 bits qui suivrait la convention IEEE réserverait l'exposant composé uniquement de uns à `inf` et NaN. Calculez la plus grande valeur finie de ce format, et expliquez comment `e4m3fn` atteint au contraire un `max` égal à 448.

<!--en:7cbee749-->
4. [code] **Le format e4m3fn.** ● Affichez `ml_dtypes.finfo(ml_dtypes.float8_e4m3fn)` et comparez ses champs `max`, `tiny` et `eps` à ceux de fp16 et bf16. Expliquez le nom `e4m3fn`. Un format doté d'un exposant sur 4 bits et d'une mantisse sur 3 bits qui suivrait la convention IEEE réserverait l'exposant composé uniquement de uns à `inf` et NaN. Calculez la plus grande valeur finie de ce format, et expliquez comment `e4m3fn` atteint au contraire un `max` égal à 448.

<!--en:3e379431-->
4. [code] **Le format e4m3fn.** ● Affichez `jnp.finfo(jnp.float8_e4m3fn)` et comparez ses champs `max`, `tiny` et `eps` à ceux de fp16 et bf16. Expliquez le nom `e4m3fn`. Un format doté d'un exposant sur 4 bits et d'une mantisse sur 3 bits qui suivrait la convention IEEE réserverait l'exposant composé uniquement de uns à `inf` et NaN. Calculez la plus grande valeur finie de ce format, et expliquez comment `e4m3fn` atteint au contraire un `max` égal à 448.

<!--en:09740702-->
[Discussions](https://d2l.discourse.group/t/36756)

<!--en:f531cb1a-->
Précision numérique et entraînement en précision mixte<br>**fp32, bf16 et fp16 · arrondi des mises à jour · poids maîtres fp32 · mise à l'échelle dynamique de la perte · pièges numériques**

<!--en:0fac2724-->
::: {.slide title="Les formats 16 bits divisent la mémoire par deux mais comportent deux écueils"}

<!--en:41974952-->
[Le compromis de la basse précision]{.kicker}

<!--en:8711c691-->
- **Dépassement de capacité en `fp16` :** élever $300.0$ au carré déborde en `inf` ($\max = 65{,}504$).

<!--en:7016a4d2-->
- **Arrondi de précision en `bf16` :** `bf16` garde $300^2$ fini ($90{,}112$), mais $1.0 + 10^{-3}$ s'arrondit à $1.0$, figeant les mises à jour directes de poids en 16 bits.

<!--en:df2e5164-->
::: {.slide title="Anatomie d'un nombre flottant : plage dynamique et précision"}

<!--en:ffea472c-->
[Bits d'exposant et bits de mantisse]{.kicker}

<!--en:8542ff32-->
- **Les bits d'exposant gouvernent la plage dynamique :** 8 bits d'exposant confèrent à `fp32` et `bf16` la même plage $\sim 10^{\pm 38}$, alors que 5 bits d'exposant plafonnent `fp16` à $65{,}504$.

<!--en:8bd06156-->
- **Les bits de mantisse ($t$) gouvernent la précision relative :** sur chaque octave $[2^e, 2^{e+1})$, deux nombres adjacents sont espacés de $2^{e-t}$ ($\text{eps} = 2^{-t}$).

<!--en:d4e43903-->
::: {.slide title="Comparaison de la disposition binaire de fp32, bf16 et fp16"}

<!--en:8b8d45c5-->
[Deux découpages opposés sur 16 bits]{.kicker}

<!--en:e282682a-->
- **`bf16` tronque `fp32` :** conserver les 8 bits d'exposant confère à `bf16` exactement la plage dynamique de `fp32`, rendant dépassements de capacité et soupassements presque aussi rares qu'en 32 bits.

<!--en:3c2484d6-->
- **`fp16` privilégie la mantisse sur la plage :** ses 10 bits de mantisse résolvent des pas $8\times$ plus fins que `bf16`, mais son exposant sur 5 bits déborde au-delà de $65{,}504$ et bascule en sous-normal sous $6.1 \times 10^{-5}$.

<!--en:8b809e20-->
::: {.slide title="Interroger les bornes machine avec finfo"}

<!--en:4f57abfc-->
[Limites exactes des formats]{.kicker}

<!--en:f2f6d721-->
On peut inspecter `max` (plus grande valeur finie), `tiny` (plus petit nombre normal strictement positif) et `eps` (écart $2^{-t}$ en $1.0$) directement en code :

<!--en:553ffcb8-->
- **Pourquoi la plage dynamique prime sur la précision en apprentissage profond :** activations et gradients couvrent de nombreux ordres de grandeur ; sortir de la plage produit `inf` ou $0$, tandis qu'une mantisse plus courte n'ajoute qu'un léger bruit de quantification.

<!--en:da9caba3-->
::: {.slide title="Pourquoi des poids 16 bits bloquent l'entraînement : arrondi des mises à jour"}

<!--en:1500c236-->
[Le piège d'absorption des petites mises à jour]{.kicker}

<!--en:8ed7d580-->
- **Règle des poids maîtres :** près de $w = 1.0$, l'espacement `bf16` vaut $2^{-7} \approx 0.0078$ au-dessus de 1 (la moitié en dessous), de sorte que tout incrément inférieur à $0.0039$ (ou décrément inférieur à $0.0020$) retombe à $1.0$ s'il n'est pas accumulé en `fp32`.

<!--en:1f640abd-->
::: {.slide title="Règles de promotion de dtype pour opérandes mixtes" except="tensorflow"}

<!--en:c7c4bdbe-->
[Arithmétique à opérandes mixtes]{.kicker}

<!--en:afcbf4d4-->
- Combiner différentes largeurs flottantes promeut le calcul vers le format le plus large (`fp16 + fp32 -> fp32`, `fp16 + bf16 -> fp32`), de sorte qu'un seul tampon `fp32` égaré contamine toute une passe en 16 bits :

<!--en:5fcfa4be-->
::: {.slide title="Vérification explicite des dtypes dans TensorFlow" only="tensorflow"}

<!--en:c7c4bdbe-2-->
[Arithmétique à opérandes mixtes]{.kicker}

<!--en:a4aab688-->
- TensorFlow refuse toute promotion implicite entre dtypes (`InvalidArgumentError`) et exige un appel explicite à `tf.cast` :

<!--en:12bf018f-->
::: {.slide title="Convertir un modèle en 16 bits divise par deux la mémoire d'inférence"}

<!--en:3189d5d0-->
[Conversion de dtype du modèle complet]{.kicker}

<!--en:6d9a7fc1-->
- Parcourir l'arbre d'état pour convertir les paramètres en 16 bits réduit de moitié la mémoire des poids (`814,120 B -> 407,060 B`).

<!--en:2925cdc0-->
::: {.slide title="Convertir chaque paramètre en 16 bits"}

<!--en:3189d5d0-2-->
[Conversion de dtype du modèle complet]{.kicker}

<!--en:a0480104-->
::: {.slide title="Précision mixte : poids maîtres fp32 + calcul en 16 bits"}

<!--en:5effde73-->
[La boucle d'entraînement AMP]{.kicker}

<!--en:ebbff779-->
L'**entraînement en précision mixte** (Micikevicius et al., 2018) découple la précision de calcul de la précision de stockage :

<!--en:3d0aa97c-->
1. **Convertir pour le calcul :** convertir les poids maîtres `fp32` en `bf16` (ou `fp16`) pour les multiplications matricielles avant et arrière et le stockage des activations.

<!--en:825ea479-->
2. **Réduire en `fp32` :** calculer les fonctions de perte, les softmax et les normalisations de couche en `fp32`.

<!--en:aa571651-->
3. **Mettre à jour en `fp32` :** appliquer les gradients (ainsi que les moments `fp32` $\mathbf{m}, \mathbf{v}$ d'Adam) directement aux poids maîtres `fp32`.

<!--en:4a26b7c3-->
::: {.slide title="Activer la précision mixte en quatre lignes de code"}

<!--en:c5230a82-->
[Autocast et politiques de framework]{.kicker}

<!--en:7bfb304a-->
Une politique de précision ou un gestionnaire de contexte conserve les poids en `fp32` tout en produisant des activations en 16 bits :

<!--en:cc2647a3-->
::: {.slide title="Les poids bf16 purs stagnent ; la précision mixte égale fp32"}

<!--en:80ef6c1b-->
[Comparaison d'entraînement sur Fashion-MNIST]{.kicker}

<!--en:a56529a7-->
Entraîner des MLP Fashion-MNIST identiques sur $1{,}000$ pas de SGD à $\eta = 0.01$ selon trois modes de précision montre pourquoi les poids maîtres `fp32` sont indispensables :

<!--en:491c1167-->
- **90 % des mises à jour `bf16` s'annulent :** avec des poids purement en `bf16`, environ $90\%$ des mises à jour de la première couche tombent sous la moitié du pas local `bf16`, laissant la perte à $\sim 1.15$ après $1{,}000$ pas tandis que la précision mixte suit `fp32` ($\sim 0.85$) de façon quasi confondue.

<!--en:aa5d80c8-->
::: {.slide title="Pourquoi la précision mixte conserve le plancher statique de 128 GB"}

<!--en:a8221560-->
[Mémoire d'entraînement contre mémoire d'inférence]{.kicker}

<!--en:d5d18fe7-->
- **Le plancher statique d'entraînement reste à `128 GB` :** la précision mixte doit conserver les poids maîtres `fp32` (`32 GB`), les gradients `fp32` (`32 GB`) et les moments d'Adam `fp32` $\mathbf{m}, \mathbf{v}$ (`64 GB`) ; les valeurs 16 bits de la passe avant sont converties à partir d'eux.

<!--en:9ee3131d-->
- **Où gagne la précision mixte :** elle divise par deux la **mémoire dynamique des activations avant** et double le débit de multiplication matricielle sur unités Tensor Core.

<!--en:5123d8cd-->
::: {.slide title="Mesurer le soupassement des gradients en fp16"}

<!--en:b7a98ba1-->
[Pourquoi fp16 exige une mise à l'échelle de la perte]{.kicker}

<!--en:c6973b6f-->
::: {.slide title="Soupassement des gradients en fp16 et mise à l'échelle dynamique"}

<!--en:b7a98ba1-2-->
[Pourquoi fp16 exige une mise à l'échelle de la perte]{.kicker}

<!--en:cce47e23-->
- **Un tiers des gradients tombent dans les sous-normaux :** sans mise à l'échelle (`scale 1`), environ un tiers des gradients non nuls de la première couche passent sous $2^{-14}$ et $\sim 0.1\text{--}0.2\%$ sont arrondis à zéro.

<!--en:8fe130bd-->
- **Mise à l'échelle de la perte ($S = 2^{16}$) :** multiplier la perte par $S$ avant la rétropropagation les remonte tous sans risque dans la plage normale de `fp16`.

<!--en:fae3259d-->
::: {.slide title="Mise à l'échelle dynamique automatique en pratique" only="pytorch,tensorflow"}

<!--en:fa9956b9-->
[GradScaler et LossScaleOptimizer]{.kicker}

<!--en:f35fd1f7-->
- La **mise à l'échelle dynamique de la perte** démarre avec un grand facteur d'échelle $S$, ignore le pas de l'optimiseur et divise $S$ par deux dès qu'un gradient `inf`/`NaN` apparaît, puis double $S$ après une série de pas valides :

<!--en:a10ccbab-->
::: {.slide title="Quand choisir bf16, fp16 ou TF32"}

<!--en:3a5b3b6f-->
[Guide de choix de précision selon le matériel]{.kicker}

<!--en:cd9709ea-->
- **Précision mixte `bfloat16` (défaut sur Ampere/Hopper/TPU) :** poids maîtres `fp32` + calcul `bf16` **sans mise à l'échelle de la perte**.

<!--en:6061c698-->
- **Précision mixte `float16` + `GradScaler` (GPU Volta/Turing) :** évite le soupassement des gradients dû à l'exposant sur 5 bits.

<!--en:297bb0cd-->
- **Mode mathématique TensorFloat-32 (`TF32`) :** opère sur des tenseurs `fp32` tout en arrondissant en interne les entrées de multiplication matricielle à 10 bits de mantisse.

<!--en:0492b1a7-->
::: {.slide title="Risques numériques : dépassement vers NaN et log-somme-exp"}

<!--en:e0801be8-->
[Protéger la plage dynamique 16 bits]{.kicker}

<!--en:cbb4411b-->
- **Log-somme-exp décalé :** retrancher $m = \max_i x_i$ avant l'exponentiation empêche $e^{12} \approx 163{,}000 > 65{,}504$ de dépasser la capacité vers `inf` puis `NaN`.

<!--en:cf57fcb3-->
::: {.slide title="Risque numérique : stagnation des sommes cumulées en 16 bits"}

<!--en:e5c2ed8c-->
[Accumuler les réductions en fp32]{.kicker}

<!--en:60c4ba08-->
- Entre $2$ et $4$, deux nombres `fp16` adjacents sont espacés de $2^{-9}$, de sorte que $2 + 2^{-10}$ est indéfiniment ramené à $2.0$ ; toujours accumuler les sommes et normalisations en `fp32`.

<!--en:07f63548-->
::: {.slide title="Vérification des acquis : formats flottants et précision mixte"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:01f25877-->
Résoudre à la main ces trois questions de précision numérique :

<!--en:27d0c9af-->
1. En `bfloat16` (7 bits de mantisse), quel est le pas de grille entre deux nombres représentables adjacents sur l'intervalle $[512, 1024)$, et que vaut `bf16(1000.0) + bf16(1.0)` ?

<!--en:961ae03f-->
2. Une composante du gradient a pour amplitude $g = 2 \times 10^{-6}$. En `fp16` sans mise à l'échelle (`tiny` $= 6.1 \times 10^{-5}$, plus petit sous-normal $= 6.0 \times 10^{-8}$), $g$ est-il normal, sous-normal ou nul ? Que se passe-t-il après multiplication par $S = 2^{16}$ ?

<!--en:7ef24957-->
3. Lorsqu'une mise à l'échelle dynamique de la perte rencontre un gradient `inf` au pas $t$, pourquoi faut-il ignorer la mise à jour des moments $\mathbf{m}$ et $\mathbf{v}$ d'Adam plutôt que de mettre à zéro l'entrée `inf` ?

<!--en:557b98b6-->
**Réponses :**

<!--en:c4dd3a33-->
1. **L'espacement vaut $2^{9 - 7} = 4.0$, donc $1000.0 + 1.0 = 1000.0$ :** comme $512 = 2^9$, deux valeurs `bf16` adjacentes sont distantes de $4$ ; un incrément de $1$ est inférieur à un demi-pas de grille ($2.0$) et s'annule.

<!--en:fc70e501-->
2. **Sous-normal sans échelle ($\sim 5$ bits de précision restants) ; normal après mise à l'échelle :** $S \cdot g = 65{,}536 \times 2 \times 10^{-6} \approx 0.131$, ce qui restitue la pleine précision à 10 bits de `fp16`.

<!--en:97f83244-->
3. **Mettre à jour $\mathbf{m}, \mathbf{v}$ avec `inf` contamine définitivement Adam avec des `NaN`**, tandis que remplacer `inf` par $0$ fausse l'historique des moments mobiles des paramètres aux plus forts gradients.

<!--en:8ca49a5e-->
::: {.slide title="Résumé : formats numériques et précision mixte"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:a2e07a05-->
- **Compromis entre formats :** `fp32` ($1+8+23$) stocke les poids maîtres, les moments d'Adam et les réductions ; `bf16` ($1+8+7$) couvre la plage `fp32` sans mise à l'échelle de la perte ; `fp16` ($1+5+10$) exige une mise à l'échelle dynamique $S \cdot L$.

<!--en:bcd05c66-->
- **Précision mixte (AMP) :** convertit les poids maîtres `fp32` en 16 bits pour les produits matriciels et les activations, égalant la convergence `fp32` tout en réduisant de moitié la mémoire d'activations.

<!--en:d0162d32-->
- **Réductions stables :** utiliser un `logsumexp` décalé et des accumulateurs `fp32` pour prévenir les dépassements de capacité et la stagnation des sommes cumulées.
