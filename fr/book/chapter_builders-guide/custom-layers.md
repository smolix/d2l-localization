<!--en:6c8090c7-->
# Couches et fonctions personnalisées

<!--en:113b57c0-->
La bibliothèque intégrée d'un framework d'apprentissage profond couvre les couches usuelles dont tout le monde avait besoin hier : projections linéaires, fonctions d'activation, dropout. La recherche avance toutefois plus vite que les cycles de publication logicielle, et une couche nouvellement proposée peut mettre plusieurs années avant d'intégrer les bibliothèques officielles. *RMSNorm*, une couche de normalisation qui remet chaque vecteur d'activations à une moyenne quadratique unité, en est une bonne illustration : publiée en 2019 :cite:`Zhang.Sennrich.2019`, elle a mis des années à rejoindre les bibliothèques standard de couches. Jusque-là, chaque base de code souhaitant utiliser RMSNorm devait soit l'implémenter à la main, soit importer une version tierce. Pour se comporter comme une couche intégrée de plein droit, toute couche personnalisée que nous écrivons doit s'insérer sans couture dans le framework : ses paramètres doivent parvenir à l'optimiseur, son état doit se sérialiser dans les points de contrôle et migrer vers les GPU, et elle doit s'intégrer aux conteneurs séquentiels ou personnalisés aux côtés des couches intégrées.

<!--en:9beb757b-->
Parfois, l'obstacle ne tient nullement à l'opération de la passe avant, mais à sa dérivée. Pour faire tenir en mémoire restreinte un modèle de 8 milliards de paramètres (:numref:`sec_model_construction`), les praticiens quantifient souvent les poids sur des entiers codés sur 4 bits, ramenant le stockage à seulement 4 GB (soit le quart de la virgule flottante sur 16 bits). Quantifier un modèle déjà entraîné ne requiert aucun gradient. En revanche, *entraîner* un modèle avec des poids quantifiés lors de la passe avant en exige, et l'arrondi fait alors barrage : sa dérivée est nulle presque partout, de sorte que tout poids quantifié au cours de la passe avant reçoit un gradient nul et cesse d'apprendre.

<!--en:108a220e-->
Dans cette section, nous construisons ces deux types d'extensions. Comme chaque opération du framework (optimisation, sauvegarde de points de contrôle et transfert entre périphériques) parcourt l'état enregistré dans l'arborescence des modules (:numref:`sec_model_construction`), il suffit de sous-classer le module de base et d'enregistrer nos tenseurs pour qu'une couche personnalisée y participe automatiquement. Nous progressons à travers quatre exemples concrets : une couche sans état, `RMSNorm` dotée d'un paramètre appris, une couche à caractéristiques aléatoires conservant des *tampons* (buffers) fixes non entraînables, et une passe arrière personnalisée, l'*estimateur direct* (straight-through estimator), qui laisse les gradients traverser l'arrondi.

<!--en:fce2e222-->
## Couches sans paramètres

<!--en:3d5a6aa1-->
Nous commençons par la couche personnalisée la plus simple possible : une couche qui ne conserve aucun état. `CenteredLayer` soustrait la moyenne globale de son tenseur d'entrée. Pour la construire, nous sous-classons le module de base du framework et n'implémentons que la passe avant.

<!--en:4ea1c8fb-->
Le vecteur `[1, 2, 3, 4, 5]` a pour moyenne 3, de sorte que `CenteredLayer` le décale pour aller de $-2$ à $2$ :

<!--en:5939ba1c-->
Comme `CenteredLayer` partage exactement la même interface de module que les couches intégrées, nous pouvons l'insérer directement dans un conteneur séquentiel après une couche linéaire afin d'en centrer les sorties. La moyenne obtenue doit s'annuler ; en arithmétique à virgule flottante, observer un infime résidu de l'ordre de $10^{-8}$ ou moins relève d'une erreur d'arrondi ordinaire et non d'un bogue.

<!--en:aa9687f2-->
La couche `Dense` voisine de la nôtre possède des paramètres : le conteneur requiert donc un appel à `initialize()` avant sa première exécution.

<!--en:23fc7cf7-->
NNX crée les paramètres de `Linear` dans son constructeur ; nous lui passons donc les deux largeurs à cet endroit.

<!--en:102c9ddf-->
## Couches avec paramètres

<!--en:22f2a493-->
À la :numref:`sec_numerical_stability`, nous avons vu comment l'échelle des activations peut dériver avec la profondeur en fonction des poids des couches. Une *couche de normalisation* supprime cette sensibilité en ramenant chaque vecteur d'activations à une amplitude contrôlée tout en dotant le réseau d'un paramètre d'échelle appris pour l'ajuster. Nous étudions cette famille en détail à partir de la :numref:`sec_batch_norm` ; ici, nous implémentons son représentant le plus épuré, *RMSNorm*.

<!--en:bb93ce31-->
### RMSNorm

<!--en:96e0926e-->
Étant donné un vecteur d'entrée $\mathbf{x} \in \mathbb{R}^d$ de moyenne quadratique $\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2}$, RMSNorm divise $\mathbf{x}$ par sa moyenne quadratique et multiplie le résultat élément par élément par un vecteur de *gain* appris $\mathbf{g} \in \mathbb{R}^d$ :

<!--en:7cb19041-->
Une petite constante $\epsilon$ (telle que $10^{-6}$) protège contre la division par zéro. Lorsque $\mathbf{g}$ est initialisé à $\mathbf{1}$, la sortie possède toujours une moyenne quadratique proche de 1, quelle que soit l'échelle de l'entrée. Par exemple, pour $\mathbf{x} = (3, 4)$, le carré moyen vaut $(9 + 16)/2 = 12.5$ et la moyenne quadratique vaut $3.536$, ce qui donne $(0.849, 1.131)$, et multiplier l'entrée pour obtenir $(300, 400)$ produit exactement la même sortie. Géométriquement (:numref:`fig_bg_rmsnorm`), RMSNorm préserve la direction de $\mathbf{x}$ tout en le projetant sur la sphère de rayon $\sqrt{d}$, après quoi $\mathbf{g}$ étire chaque axe de coordonnées.

<!--en:a452fff6-->
![RMSNorm en deux dimensions. À gauche : avec un gain égal à 1, chaque entrée (en bleu) se déplace le long de sa demi-droite issue de l'origine jusque sur le cercle de rayon $\sqrt{2}$ (en orange) ; deux entrées de longueurs 0,6 et 2,9 situées sur la même demi-droite aboutissent au même point. À droite : le gain $\mathbf{g} = (1.5, 0.5)$ étire le cercle en une ellipse de demi-axes $1.5\sqrt{2}$ et $0.5\sqrt{2}$.](../img/bg-rmsnorm.svg)

<!--en:9133da9f-->
RMSNorm simplifie la *normalisation de couche* :cite:`Ba.Kiros.Hinton.2016`, qui soustrait en outre la moyenne de chaque exemple (comme un `CenteredLayer` appliqué ligne par ligne) et ajoute un biais appris après la remise à l'échelle. Zhang et Sennrich ont montré qu'abandonner le centrage sur la moyenne pénalise rarement les performances tout en allégeant le calcul, raison pour laquelle de nombreux modèles de langage modernes, dont Llama 3 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` (:numref:`sec_model_construction`), adoptent systématiquement RMSNorm.

<!--en:b43cd0c3-->
Comme $\mathbf{g}$ doit être entraîné, la couche l'enregistre en tant que paramètre (:numref:`sec_parameters`) ; le reste de l'implémentation traduit directement la formule.

<!--en:6f6bb63d-->
Dans Gluon, affecter un `gluon.Parameter` à un attribut suffit à l'enregistrer. Le paramètre est déclaré avec un nom, une forme et un initialiseur ; son tableau est créé lors de l'appel à `initialize()`, et la passe avant récupère la copie résidant sur le périphérique de l'entrée grâce à `data(X.device)`.

<!--en:d0bec796-->
Dans PyTorch, affecter à un attribut un tenseur enveloppé dans `nn.Parameter` l'enregistre automatiquement.

<!--en:853b1c21-->
Dans Keras, `add_weight` crée et enregistre une variable. Nous l'appelons dans la méthode `build`, exécutée lors du premier appel une fois la forme d'entrée connue, de sorte qu'il n'est pas nécessaire d'indiquer sa largeur à notre couche.

<!--en:c9e19d33-->
Dans NNX, affecter à un attribut un tableau enveloppé dans `nnx.Param` en fait un paramètre du module.

<!--en:5245170c-->
Nous testons `RMSNorm` sur $(3, 4)$ ainsi que sur le vecteur remis à l'échelle d'un facteur 100 $(300, 400)$ ; les deux lignes doivent être envoyées sur $(0.849, 1.131)$ :

<!--en:4e246375-->
### Enregistrement dans le module

<!--en:d2329f3e-->
Pourquoi encapsuler RMSNorm dans une sous-classe de module plutôt que d'appeler une simple fonction munie d'un tenseur de gain indépendant ? Parce que l'enregistrement dans un module confère automatiquement à notre couche personnalisée les quatre propriétés des couches intégrées : découverte des paramètres par les optimiseurs, composition au sein de conteneurs, sérialisation dans les points de contrôle et migration entre périphériques (:numref:`sec_model_construction`, :numref:`sec_parameters`). Nous le vérifions de bout en bout en intercalant `RMSNorm` entre deux couches linéaires, en effectuant un pas de gradient afin que le gain s'écarte de un, puis en copiant l'état complet dans un clone fraîchement initialisé, après quoi les deux modèles doivent produire des sorties identiques (la :numref:`sec_read_write` étend ce principe aux points de contrôle sur disque).

<!--en:f755d2ea-->
Effectivement, le gain s'écarte de sa valeur initiale égale à un et le clone coïncide bit pour bit avec le modèle entraîné, sans aucun code auxiliaire dans `RMSNorm` au-delà de l'enregistrement de `self.gain`.

<!--en:f0a7369f-->
### Comparaison avec les implémentations des frameworks

<!--en:6765297f-->
Réussir les tests d'intégration prouve que notre couche s'insère correctement dans le framework, mais non que sa formule est exempte d'erreur. Dès lors qu'une bibliothèque propose un équivalent intégré, comparer notre implémentation personnalisée à celui-ci avec des poids non triviaux fournit une vérification numérique immédiate.

<!--en:8e4bad43-->
Gluon fournit `nn.LayerNorm` mais pas de RMSNorm intégrée ; notre classe personnalisée `RMSNorm` est donc l'implémentation à utiliser.

<!--en:f68182cb-->
Nous fixons un gain non trivial (`linspace(0.5, 1.5, 8)`) à la fois sur notre `RMSNorm` personnalisée et sur la couche intégrée `nn.RMSNorm`, puis vérifions que leurs sorties coïncident :

<!--en:29091cf2-->
Nous fixons un gain non trivial (`linspace(0.5, 1.5, 8)`) à la fois sur notre `RMSNorm` personnalisée et sur la couche intégrée `tf.keras.layers.RMSNormalization`, puis vérifions que leurs sorties coïncident :

<!--en:25f896ce-->
Nous fixons un gain non trivial (`linspace(0.5, 1.5, 8)`) à la fois sur notre `RMSNorm` personnalisée et sur la couche intégrée `nnx.RMSNorm`, puis vérifions que leurs sorties coïncident :

<!--en:ae3304f5-->
Chaque fois qu'une couche intégrée de la bibliothèque répond à votre cahier des charges, privilégiez-la en production pour sa maintenance et la vitesse de ses noyaux fusionnés ; réservez l'écriture de couches personnalisées aux opérations inédites ou aux variantes absentes de la bibliothèque.

<!--en:27ce4ae6-->
## Couches à état fixe

<!--en:03ff3ec5-->
Certaines couches dépendent de tableaux qui ne sont ni appris par descente de gradient ni recalculés à neuf à chaque appel : ils sont engendrés une seule fois lors de la construction et doivent demeurer fixes pendant toute la durée de vie du modèle. Un exemple classique est une couche de *caractéristiques aléatoires* :cite:`Rahimi.Recht.2007`, qui projette un mini-lot $\mathbf{X}$ à travers une matrice fixe dont les éléments suivent la loi normale centrée réduite $\mathbf{W} \in \mathbb{R}^{d \times D}$, décale par des phases aléatoires $\mathbf{b} \in \mathbb{R}^D$ tirées uniformément sur $[0, 2\pi]$, puis applique le cosinus élément par élément :

<!--en:4a230b3d-->
Chaque ligne de $\mathbf{Z}$ fournit $D$ caractéristiques non linéaires fixes : fait remarquable, même sans jamais mettre à jour $\mathbf{W}$ ni $\mathbf{b}$, une unique couche linéaire entraînable placée au-dessus peut approcher de riches fonctions non linéaires.

<!--en:a8ff0aeb-->
Tout comme les statistiques glissantes de `Standardizer` (:numref:`subsec_params_buffers`), $\mathbf{W}$ et $\mathbf{b}$ doivent rester figés durant l'optimisation tout en accompagnant le modèle dans les points de contrôle et lors des transferts entre périphériques. Nous les enregistrons donc comme tampons :

<!--en:a2a5cc02-->
Mettons maintenant `RandomFeatures` à l'épreuve en ajustant $y = \sin(3x)$ sur 100 points régulièrement espacés de $[-2, 2]$ à l'aide de 500 caractéristiques aléatoires alimentant une seule couche linéaire entraînée avec Adam. Comme $\mathbf{W}$ et $\mathbf{b}$ sont enregistrés comme tampons et non comme paramètres, confier le modèle complet à l'optimiseur ne met à jour que la tête linéaire :

<!--en:09f4acb5-->
La combinaison apprise suit fidèlement $\sin(3x)$, abaissant l'erreur quadratique moyenne sous 0,01 (contre 0,5 pour une référence constante nulle).

<!--en:1ccef5ce-->
Observons à présent ce qui se produit si un point de contrôle ne sauvegarde que la tête linéaire entraînée : un modèle fraîchement instancié tire une matrice $\mathbf{W}$ et un vecteur $\mathbf{b}$ entièrement différents, fournissant à la couche linéaire des caractéristiques qu'elle n'a jamais vues. Nous comparons ci-dessous la restauration de la seule tête linéaire à celle de l'état complet, tampons compris :

<!--en:6fd9c038-->
Ne recharger que les poids linéaires fait exploser l'erreur quadratique moyenne de plus de deux ordres de grandeur (pas mieux qu'une prédiction nulle), alors que restaurer l'état complet incluant les tampons restitue exactement l'ajustement appris.

<!--en:6ac608ef-->
Ce même mécanisme de tampons sert à stocker des tables non entraînables et des statistiques glissantes dans les chapitres ultérieurs, telles que la moyenne et la variance glissantes de la normalisation par lots (:numref:`sec_batch_norm`).

<!--en:3018e5db-->
## Fonctions à gradients personnalisés

<!--en:ef8a0dc2-->
Jusqu'ici, nous avons écrit des passes avant et fait confiance à la différenciation automatique pour fournir la passe arrière. L'autograd dérive fidèlement chaque opération, ce qui est parfois précisément ce qui nous bloque. Revenons à l'exemple initial de la quantification sur 4 bits : arrondir les poids à des entiers lors de la passe avant définit une fonction constante par morceaux, dont la véritable dérivée est nulle presque partout, laissant ainsi chaque poids placé en amont d'un arrondi avec un gradient nul :

<!--en:c7d93d64-->
TensorFlow déclare l'arrondi non différentiable : sans l'argument `unconnected_gradients`, la bande d'enregistrement renvoie donc `None`, tandis que cet argument demande les zéros prescrits par le calcul différentiel.

<!--en:3dc0468a-->
Mathématiquement, un gradient nul est exact ; en pratique, il stoppe net tout apprentissage. L'*estimateur direct* (STE) :cite:`Bengio.Leonard.Courville.2013` contourne cet obstacle en découplant les deux passes : la passe avant continue d'arrondir aux entiers, tandis que la passe arrière fait comme si l'arrondi était la fonction identité et transmet tel quel le gradient amont (dérivée 1). Bien qu'il ne s'agisse délibérément *pas* de la vraie dérivée, cette approximation fonctionne bien en pratique car la fonction en escalier $\textrm{round}(x)$ ne s'écarte jamais de plus de $1/2$ de l'identité (:numref:`fig_bg_ste`). Comme la différenciation automatique ne peut pas inventer une dérivée de substitution distincte de la fonction avant, nous fournissons explicitement la règle de passe arrière.

<!--en:e5146107-->
![L'estimateur direct. Passe avant : la fonction en escalier round(x) reste proche de l'identité (en pointillés). Passe arrière : la vraie dérivée de l'arrondi est nulle presque partout ; l'estimateur lui substitue la dérivée de l'identité, égale à 1.](../img/bg-ste.svg)

<!--en:2ee77b5e-->
Dans Gluon, l'outil est une sous-classe de `autograd.Function` définissant les deux directions sous forme de méthodes :

<!--en:c98f8612-->
Dans PyTorch, l'outil est une sous-classe de `torch.autograd.Function` définissant les deux directions sous forme de méthodes statiques :

<!--en:49b5cb73-->
Dans TensorFlow, l'outil est le décorateur `@tf.custom_gradient` : la fonction décorée renvoie à la fois sa sortie et sa règle de passe arrière :

<!--en:454a60d8-->
Dans JAX, l'outil est `jax.custom_vjp`, qui associe à une fonction ordinaire une règle de passe arrière écrite à la main, c'est-à-dire un produit vecteur-jacobienne :

<!--en:2b660eb1-->
Instanciez un nouveau `RoundSTE()` à chaque appel (une instance de `Function` est à usage unique) ; si `backward` a besoin de tenseurs de la passe avant, sauvegardez-les avec `self.save_for_backward`.

<!--en:43efd269-->
Appelez toujours `RoundSTE.apply(X)` (appeler directement `forward` court-circuite l'enregistrement dans l'autograd) ; si `backward` a besoin de tenseurs de la passe avant, sauvegardez-les via `ctx.save_for_backward`.

<!--en:2b442889-->
`@tf.custom_gradient` renvoie `(output, grad_fn)`, où la fermeture interne `grad(upstream)` peut capturer n'importe quel tenseur de la passe avant issu de sa portée englobante.

<!--en:68796c57-->
`round_ste_fwd` renvoie `(output, residuals)` (`None` lorsqu'aucune valeur de la passe avant n'est requise), et `round_ste_bwd(residuals, grad_output)` renvoie un n-uplet à un élément `(grad_output,)` correspondant aux arguments d'entrée.

<!--en:03a6e364-->
Nous vérifions notre règle personnalisée de passe arrière en multipliant les poids arrondis par $(1, 2, 3)$ puis en sommant : l'estimateur direct doit renvoyer directement $(1, 2, 3)$ comme gradient par rapport à $\mathbf{w}$ :

<!--en:0f66e764-->
Le gradient remonte directement jusqu'à $\mathbf{w}$ comme si l'arrondi était l'identité, alors que la passe avant opère bien sur des poids arrondis à l'entier. La descente de gradient peut-elle réellement apprendre à travers ce substitut ? Nous ajustons ci-dessous un modèle linéaire à huit poids arrondis aux entiers lors de la passe avant, sur des données synthétiques engendrées par des poids tirés uniformément dans $[-7, 7]$ (la partie symétrique de la plage signée sur 4 bits $[-8, 7]$). En partant de $\mathbf{w} = \mathbf{0}$, nous comparons l'arrondi ordinaire à l'estimateur direct, en regard de la perte initiale et de la perte associée aux vrais poids arrondis, prise comme point de référence (arrondir chaque poids séparément ne fournit pas nécessairement le meilleur ajustement entier) :

<!--en:14b58c45-->
Avec l'arrondi ordinaire, tous les gradients sont nuls et la perte ne bouge jamais de sa valeur initiale. Avec l'estimateur direct, la perte chute de plusieurs dizaines ou centaines jusqu'à 1 ou 2, à un petit facteur près de la perte des vrais poids arrondis. Un gradient de substitution délibérément approché permet ainsi d'entraîner efficacement un modèle quantifié.

<!--en:61fd37c6-->
L'identité n'est qu'un substitut parmi d'autres. Un quantifieur complet sur 4 bits écrête également ses entrées sur $[-8, 7]$, de sorte qu'en pratique on ne laisse souvent passer les gradients qu'à l'intérieur de la plage représentable tout en les annulant dans la zone extérieure saturée (voir les exercices). Choisir le bon substitut est une décision de modélisation adaptée à l'opération approchée.

<!--en:c96fb68c-->
Lorsque le substitut *est* l'identité, une astuce élégante en une ligne évite complètement d'écrire une fonction autograd personnalisée ; c'est la forme que vous rencontrerez le plus souvent dans du code de production. À l'aide d'un opérateur d'*arrêt de gradient* (stop-gradient), qui agit comme l'identité lors de la passe avant et possède une dérivée nulle lors de la passe arrière, l'expression $X + \textrm{stop}(\textrm{round}(X) - X)$ s'évalue en $\textrm{round}(X)$ lors de la passe avant tout en ne se dérivant qu'à travers le premier terme $X$ lors de la passe arrière. Le mécanisme complet de passe arrière personnalisée reste nécessaire pour des substituts distincts de l'identité tels que les quantifieurs écrêtés, mais pour un simple arrondi par estimateur direct, les deux définitions coïncident exactement en valeurs comme en gradients :

<!--en:ce7c8011-->
Dans MXNet, l'opération d'arrêt de gradient est `npx.stop_gradient`.

<!--en:1f97b86f-->
Dans PyTorch, l'opération d'arrêt de gradient est la méthode `detach()`, qui renvoie un tenseur partageant les mêmes valeurs mais traité comme une constante par l'autograd.

<!--en:388b195a-->
Dans TensorFlow, l'opération d'arrêt de gradient est `tf.stop_gradient`.

<!--en:6b775ebd-->
Dans JAX, l'opération d'arrêt de gradient est `jax.lax.stop_gradient`.

<!--en:78a559be-->
Une règle de passe arrière écrite à la main peut être erronée sans que rien ne le trahisse lors de la passe avant. Le test standard est une *vérification numérique du gradient* (gradient check) : perturber légèrement chaque entrée, mesurer la variation correspondante de la sortie, et comparer cette pente par différences finies au gradient renvoyé par la règle. Nous vérifions ci-dessous une fonction lisse intégrée ainsi que notre règle d'estimateur direct :

<!--en:c9a34505-->
La fonction intégrée réussit le test tandis que l'estimateur direct échoue. Cet échec est voulu : la passe avant est une fonction en escalier dont la pente est nulle partout où une différence finie peut la mesurer, alors que notre règle arrière annonce une pente égale à un. Une vérification numérique du gradient indique donc si une règle correspond à la vraie dérivée de sa passe avant, et non si cette règle est utile. Exécutez-la systématiquement sur toute règle censée être exacte, comme l'écrêtage étudié dans les exercices.

<!--en:f0969e75-->
Gardez à l'esprit qu'un gradient personnalisé remplace uniquement la dérivée d'une expression construite à partir de primitives tensorielles existantes ; écrire de zéro des noyaux GPU personnalisés relève d'une discipline système distincte qui dépasse le cadre de cet ouvrage, bien que le :numref:`chap_performance` montre comment maximiser la vitesse à partir des primitives déjà fournies par les frameworks.

<!--en:3ba34a95-->
Une question essentielle demeure au sujet de couches telles que `RMSNorm` : leur arithmétique à virgule flottante est-elle réellement sûre ? Élever des activations au carré puis les sommer peut aisément provoquer un dépassement de capacité dans les formats sur 16 bits. À la :numref:`sec_numerics`, nous étudions directement les formats numériques et l'entraînement en précision mixte.

<!--en:30ac03ff-->
## Résumé

<!--en:732f25fb-->
Une couche personnalisée est simplement une sous-classe du module de base du framework qui implémente une passe avant ; l'enregistrement de ses tenseurs gère automatiquement l'optimisation, les conteneurs, la sauvegarde de points de contrôle et le placement sur périphérique. Les poids appris sont enregistrés comme paramètres (à l'image du gain de `RMSNorm`), tandis que les tenseurs fixes non entraînables (tels que les projections aléatoires de `RandomFeatures`) sont enregistrés comme tampons afin que les points de contrôle les conservent sans les exposer à l'optimiseur. Lorsque la véritable dérivée d'une opération n'apporte aucune information – comme pour l'arrondi –, une règle de passe arrière personnalisée telle que l'estimateur direct, ou son raccourci par arrêt du gradient, permet à l'entraînement de se poursuivre. Dès qu'une couche intégrée de la bibliothèque correspond à votre spécification, privilégiez-la pour la facilité de maintenance et la vitesse de ses noyaux fusionnés.

<!--en:2294243a-->
## Exercices

<!--en:f425b8b5-->
1. [code] **Invariance d'échelle de RMSNorm.** ● Fixez $\epsilon = 0$.
    1. Montrez que $\textrm{RMSNorm}(c\mathbf{x}) = \textrm{RMSNorm}(\mathbf{x})$
       pour tout $c > 0$.
    1. Dérivez les deux membres par rapport à $c$ en $c = 1$ et déduisez-en
       que la jacobienne $\mathbf{J}$ de RMSNorm en $\mathbf{x}$ vérifie
       $\mathbf{J}\mathbf{x} = \mathbf{0}$.
    1. Déduisez-en que le gradient de toute perte par rapport à l'entrée
       $\mathbf{x}$ de RMSNorm est orthogonal à $\mathbf{x}$, et vérifiez-le
       par différenciation automatique pour un vecteur aléatoire $\mathbf{x}$ et une
       perte linéaire aléatoire. Quel est l'effet d'un petit pas de gradient sur la
       norme de $\mathbf{x}$ ?

<!--en:5f38661c-->
2. [code] **Biais dans RMSNorm.** Ajoutez un biais appris facultatif $\mathbf{b}$ à
   `RMSNorm` (un décalage appliqué après le gain, rétablissant une partie de ce que possédait la
   normalisation de couche), et vérifiez que le fichier écrit par
   `save_parameters` pour un modèle contenant cette couche s'enrichit de l'élément attendu.
   Placez ensuite cette couche directement avant une couche linéaire de poids
   $\mathbf{W}$ et de biais $\mathbf{c}$, et montrez que $\mathbf{b}$ peut être
   absorbé dans $\mathbf{c}$ sans modifier les sorties. Quelle est l'expression du
   biais absorbé ?

<!--en:6813322e-->
2. [code] **Biais dans RMSNorm.** Ajoutez un biais appris facultatif $\mathbf{b}$ à
   `RMSNorm` (un décalage appliqué après le gain, rétablissant une partie de ce que possédait la
   normalisation de couche), et vérifiez que le dictionnaire d'état d'un modèle contenant
   cette couche s'enrichit de l'élément attendu. Placez ensuite cette couche directement avant une
   couche linéaire de poids $\mathbf{W}$ et de biais $\mathbf{c}$, et montrez
   que $\mathbf{b}$ peut être absorbé dans $\mathbf{c}$ sans modifier les
   sorties. Quelle est l'expression du biais absorbé ?

<!--en:463044e2-->
2. [code] **Biais dans RMSNorm.** Ajoutez un biais appris facultatif $\mathbf{b}$ à
   `RMSNorm` (un décalage appliqué après le gain, rétablissant une partie de ce que possédait la
   normalisation de couche), et vérifiez que `get_weights` sur un modèle contenant
   cette couche s'enrichit de l'élément attendu. Placez ensuite cette couche directement avant une
   couche linéaire de poids $\mathbf{W}$ et de biais $\mathbf{c}$, et montrez
   que $\mathbf{b}$ peut être absorbé dans $\mathbf{c}$ sans modifier les
   sorties. Quelle est l'expression du biais absorbé ?

<!--en:b70bb4ba-->
2. [code] **Biais dans RMSNorm.** Ajoutez un biais appris facultatif $\mathbf{b}$ à
   `RMSNorm` (un décalage appliqué après le gain, rétablissant une partie de ce que possédait la
   normalisation de couche), et vérifiez que l'état des paramètres d'un modèle
   contenant cette couche s'enrichit de l'élément attendu. Placez ensuite cette couche directement
   avant une couche linéaire de poids $\mathbf{W}$ et de biais $\mathbf{c}$,
   et montrez que $\mathbf{b}$ peut être absorbé dans $\mathbf{c}$ sans
   modifier les sorties. Quelle est l'expression du biais absorbé ?

<!--en:b0c1b606-->
3. [code] **Approximation d'un noyau par des caractéristiques aléatoires.** Soit $\mathbf{w}$ un vecteur dont les éléments suivent indépendamment une loi normale centrée réduite et soit $b$ uniforme sur $[0, 2\pi]$.
    1. À l'aide de l'identité
       $\cos\alpha\cos\beta = \frac{1}{2}(\cos(\alpha - \beta) + \cos(\alpha + \beta))$
       et de $\mathbb{E}[\cos(\mathbf{w}^\top\mathbf{u})] = \exp(-\|\mathbf{u}\|^2/2)$,
       montrez que les caractéristiques $\mathbf{z}(\mathbf{x})$ de `RandomFeatures`
       vérifient
       $\mathbb{E}[\mathbf{z}(\mathbf{x})^\top \mathbf{z}(\mathbf{x}')] = \exp(-\|\mathbf{x} - \mathbf{x}'\|^2/2)$
       pour tout nombre $D$ de caractéristiques.
    1. Vérifiez ce résultat numériquement pour deux entrées situées à une distance de 1, avec $D = 10$,
       100, 1000 et 10 000, en moyennant l'erreur sur plusieurs couches pour
       chaque valeur de $D$. Comment l'erreur décroît-elle lorsque $D$ augmente ?
    1. Reprenez l'ajustement de $\sin(3x)$ réalisé dans cette section avec $D = 5$ et
       $D = 50$ caractéristiques, ainsi qu'avec un modèle linéaire portant sur $x$ seul à la place des
       caractéristiques aléatoires. Quelle erreur chacun atteint-il, et pourquoi ?

    *Adapté de :cite:`Rahimi.Recht.2007`.*

<!--en:9b142d6a-->
4. [code] **Écrêtage à gradient personnalisé.** Implémentez une classe
   `autograd.Function` dont la passe avant est `mnp.clip(X, lo, hi)` et dont la
   passe arrière ne transmet le gradient que là où l'entrée se situait strictement à l'intérieur de
   l'intervalle d'écrêtage ; `forward` doit sauvegarder `X` avec `save_for_backward`. Comparez
   ses gradients à ceux de l'opération intégrée `mnp.clip` pour des entrées à l'intérieur,
   à l'extérieur et exactement sur la borne. Quelle convention l'opération intégrée
   adopte-t-elle sur la borne ?

    *Adapté du tutoriel PyTorch
    [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html)
    et du notebook JAX
    [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html).*

<!--en:3d848a36-->
4. [code] **Écrêtage à gradient personnalisé.** Implémentez une classe
   `autograd.Function` dont la passe avant est `X.clamp(lo, hi)` et dont la passe arrière
   ne transmet le gradient que là où l'entrée se situait strictement à l'intérieur de l'intervalle
   d'écrêtage. Comparez ses gradients à ceux de l'opération intégrée `torch.clamp` pour
   des entrées à l'intérieur, à l'extérieur et exactement sur la borne. Quelle convention
   l'opération intégrée adopte-t-elle sur la borne ?

    *Adapté du tutoriel PyTorch
    [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html)
    et du notebook JAX
    [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html).*

<!--en:1c134af0-->
4. [code] **Écrêtage à gradient personnalisé.** Implémentez une fonction décorée par
   `@tf.custom_gradient` dont la passe avant est `tf.clip_by_value(X, lo, hi)` et dont la passe arrière ne transmet le gradient que là où l'entrée se situait
   strictement à l'intérieur de l'intervalle d'écrêtage ; la fermeture du gradient doit capturer `X`.
   Comparez ses gradients à ceux de l'opération intégrée `tf.clip_by_value` pour
   des entrées à l'intérieur, à l'extérieur et exactement sur la borne. Quelle convention
   l'opération intégrée adopte-t-elle sur la borne ?

    *Adapté du tutoriel PyTorch
    [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html)
    et du notebook JAX
    [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html).*

<!--en:a3f294e2-->
4. [code] **Écrêtage à gradient personnalisé.** Implémentez une fonction `custom_vjp`
   dont la passe avant est `jnp.clip(X, lo, hi)` et dont la passe arrière ne transmet
   le gradient que là où l'entrée se situait strictement à l'intérieur de l'intervalle d'écrêtage ;
   la règle avant doit sauvegarder `X` comme résidu. Comparez ses gradients à
   ceux de l'opération intégrée `jnp.clip` pour des entrées à l'intérieur, à l'extérieur et exactement sur
   la borne. Quelle convention l'opération intégrée adopte-t-elle sur la
   borne ?

    *Adapté du tutoriel PyTorch
    [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html)
    et du notebook JAX
    [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html).*

<!--en:37513a18-->
[Discussions](https://d2l.discourse.group/t/36755)

<!--en:fe4d8bc5-->
Couches et fonctions personnalisées<br>**modules sans état · RMSNorm · RandomFeatures à tampons fixes · passe arrière personnalisée et estimateur direct**

<!--en:ee5a19f5-->
::: {.slide title="Pourquoi tout praticien doit savoir étendre la bibliothèque"}

<!--en:7a8cd49a-->
[Au-delà des primitives intégrées]{.kicker}

<!--en:15df0653-->
- **Décalage entre recherche et bibliothèques :** publiée en 2019 et adoptée dans Llama et Gopher, *RMSNorm* n'a rejoint certaines grandes bibliothèques que plusieurs années plus tard.

<!--en:defb959a-->
- **Composabilité de plein droit :** une couche personnalisée doit exposer ses poids apprenables aux optimiseurs, sérialiser ses tampons dans les points de contrôle et migrer automatiquement entre périphériques.

<!--en:9ef66ea9-->
- **Opérations avant non différentiables :** la quantification des poids sur 4 bits $\text{round}(w)$ a une dérivée nulle presque partout, ce qui exige une passe arrière de substitution personnalisée.

<!--en:44b0ab39-->
::: {.slide title="Couches personnalisées sans état : sous-classer le module de base"}

<!--en:f65941c9-->
[Couches sans paramètres]{.kicker}

<!--en:8160ffcd-->
- Une couche dépourvue d'état persistant (`CenteredLayer`) n'a besoin que de sous-classer le module de base et de définir sa passe avant :

<!--en:be4ebf48-->
::: {.slide title="Les couches sans état se composent dans les conteneurs séquentiels"}

<!--en:8d1d4d16-->
[Intégration aux conteneurs]{.kicker}

<!--en:f8be3352-->
- Comme `CenteredLayer` hérite de l'interface de module, elle s'insère directement dans les chaînes séquentielles (`|output.mean()| ≲ 10⁻⁸`) :

<!--en:a7e87a17-->
::: {.slide title="RMSNorm : normalisation de couche par moyenne quadratique"}

<!--en:968fb60f-->
[Couches personnalisées paramétrées]{.kicker}

<!--en:4ce1f4b3-->
- **Invariance d'échelle :** envoie aussi bien $(3, 4)$ que $(300, 400)$ sur $(0.849, 1.131)$ lorsque $\mathbf{g} = \mathbf{1}$.

<!--en:db13f357-->
- **LayerNorm épurée :** omet le centrage sur la moyenne et le décalage de biais sur l'ensemble des 65 sites de normalisation de Llama 3 8B.

<!--en:3adbd33c-->
::: {.slide title="Interprétation géométrique de RMSNorm en deux dimensions"}

<!--en:3a4e4bd7-->
[Préservation de la direction et étirement des axes]{.kicker}

<!--en:eb7a5f86-->
- **Projection sur une sphère :** diviser par $\text{RMS}(\mathbf{x}) = \|\mathbf{x}\|_2 / \sqrt{d}$ projette chaque demi-droite issue de l'origine sur la sphère de rayon $\sqrt{d}$ (à gauche), après quoi $\mathbf{g}$ étire la sphère en un ellipsoïde aligné sur les axes (à droite).

<!--en:2b4c5e4e-->
::: {.slide title="Implémenter RMSNorm en enregistrant le paramètre de gain"}

<!--en:8bdb981e-->
[RMSNorm en code]{.kicker}

<!--en:5c1ba3cc-->
::: {.slide title="L'enregistrement garantit la composabilité de bout en bout"}

<!--en:2c265d8f-->
[Vérification de l'optimisation et de la sérialisation]{.kicker}

<!--en:67b158ea-->
- Un pas de SGD écarte `gain` de un ; un clone rechargé à partir de l'état sauvegardé reproduit les sorties bit pour bit :

<!--en:a0bd0008-->
::: {.slide title="Vérifier une couche personnalisée face à l'implémentation intégrée" except="mxnet"}

<!--en:ff2af144-->
[Vérification numérique]{.kicker}

<!--en:e44bd121-->
- Tester les couches personnalisées face à la version intégrée du framework à l'aide de poids non triviaux (`linspace(0.5, 1.5, 8)`) :

<!--en:6e946c52-->
::: {.slide title="Tester une couche personnalisée sans équivalent intégré" only="mxnet"}

<!--en:ff2af144-2-->
[Vérification numérique]{.kicker}

<!--en:c8f365f4-->
- **Trois contrôles de vérification pour toute couche inédite :**
  1. **Calcul analytique à la main :** vérifier l'invariance d'échelle sur $(3, 4)$ et $(300, 400) \mapsto (0.849, 1.131)$ à gain unité.
  2. **Propagation des gradients :** confirmer qu'après 1 pas d'optimiseur, chaque paramètre enregistré s'écarte de son initialisation.
  3. **Aller-retour de sérialisation :** sauvegarder puis recharger dans un clone neuf et vérifier l'égalité exacte des sorties.

<!--en:f534a3d6-->
::: {.slide title="Couches à état fixe : caractéristiques de Fourier aléatoires"}

<!--en:6b0c034d-->
[Tampons non entraînables dans les couches personnalisées]{.kicker}

<!--en:2c2d5101-->
- **Approximation de noyau (Rahimi et Recht, 2007) :** des tirages fixes $\mathbf{W} \sim \mathcal{N}(0, 1)$ et $\mathbf{b} \sim \mathcal{U}(0, 2\pi)$ approchent le noyau gaussien RBF afin qu'une tête linéaire puisse ajuster des cibles non linéaires.

<!--en:f4949bc0-->
- **Pourquoi $\mathbf{W}, \mathbf{b}$ doivent être des tampons :** l'optimiseur ne doit jamais les modifier, mais les points de contrôle doivent les sauvegarder.

<!--en:4d52d0dc-->
::: {.slide title="Implémenter RandomFeatures avec des tampons enregistrés"}

<!--en:02fa69c4-->
[Les tampons en code]{.kicker}

<!--en:47021609-->
On enregistre `W` et `b` comme tampons non entraînables :

<!--en:b54a8aa1-->
::: {.slide title="Ajuster sin(3x) avec 500 caractéristiques aléatoires fixes"}

<!--en:c4cbf17a-->
[Régression linéaire sur caractéristiques non linéaires]{.kicker}

<!--en:74c99878-->
Empiler une unique couche linéaire entraînable (`500 -> 1`) au-dessus de `RandomFeatures(1, 500)` ajuste $y = \sin(3x)$ avec une erreur quadratique moyenne inférieure à $0.01$ tandis qu'Adam laisse intacts les tampons de projection aléatoire :

<!--en:1845c3c9-->
::: {.slide title="Écueil : ne sauvegarder que la tête linéaire détruit l'ajustement"}

<!--en:95028879-->
[Pourquoi les tampons doivent être sauvegardés]{.kicker}

<!--en:7a0d7179-->
- Recharger uniquement la tête linéaire dans une couche `RandomFeatures` neuve (dotée de tirages aléatoires différents $\mathbf{W}', \mathbf{b}'$) dégrade l'erreur d'un facteur supérieur à $100\times$, alors que recharger l'état complet restitue l'ajustement appris :

<!--en:6d5ffbee-->
::: {.slide title="Quand les vraies dérivées échouent : quantification et arrondi"}

<!--en:88299513-->
[L'obstacle du gradient nul]{.kicker}

<!--en:78452938-->
- Comme $\text{round}(w)$ est une fonction en escalier, sa vraie dérivée est nulle partout sauf aux demi-entiers, ce qui fige les poids situés en amont de l'arrondi :

<!--en:d1a5765a-->
::: {.slide title="L'estimateur direct (STE)"}

<!--en:d4f8e439-->
[Passes arrière de substitution]{.kicker}

<!--en:12e71b1b-->
L'**estimateur direct** (Bengio et al., 2013) découple la passe avant et la passe arrière :

<!--en:1634f248-->
- **Passe avant, discrète :** évalue exactement la fonction en escalier quantifiée $y = \text{round}(x)$.

<!--en:badd18b1-->
- **Passe arrière, substitut identité :** remplace la dérivée nulle par la dérivée de l'application identité ($\frac{\partial y}{\partial x} \gets 1$), transmettant tels quels les gradients amont :
  $$\nabla_{\mathbf{x}} L \gets \nabla_{\mathbf{y}} L$$

<!--en:c968979c-->
::: {.slide title="Définir une fonction à passe arrière personnalisée"}

<!--en:c2f221d6-->
[Primitives autograd personnalisées]{.kicker}

<!--en:5dfdc939-->
Lorsque la règle de passe arrière diffère de la dérivée de la passe avant, on définit explicitement les deux directions :

<!--en:a7e71c16-->
::: {.slide title="Entraîner des poids quantifiés avec le STE"}

<!--en:e50ed8dc-->
[Optimisation tenant compte de la quantification]{.kicker}

<!--en:3513c4f8-->
Ajuster un modèle linéaire à 8 poids arrondis aux entiers à chaque passe avant (`w_true` uniforme sur $[-7, 7]$) montre que le STE abaisse la perte tout près de celle des vrais poids arrondis, tandis que l'arrondi ordinaire reste bloqué au pas 0 :

<!--en:1b9fa3bd-->
- **La formule en une ligne par arrêt de gradient :** pour un substitut identité, écrire `X + stop_gradient(round(X) - X)` s'évalue en `round(X)` à l'aller et se dérive à travers `X` au retour sans classe personnalisée.

<!--en:d9fa4700-->
::: {.slide title="Le raccourci par arrêt de gradient pour un substitut identité"}

<!--en:6adb7e79-->
[Implémentation du STE en une ligne]{.kicker}

<!--en:0976dd65-->
- On vérifie que `X + stop_gradient(round(X) - X)` coïncide avec la fonction personnalisée `RoundSTE` tant sur les sorties avant que sur les gradients arrière :

<!--en:a257c5e5-->
::: {.slide title="Vérification des acquis : couches personnalisées et gradients de substitution"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:f060d63d-->
Trois questions de conception :

<!--en:028570e3-->
1. Dans Llama 3 8B (32 blocs, largeur cachée $d = 4096$), chaque bloc comporte deux couches `RMSNorm`, plus une `RMSNorm` finale avant la tête de sortie. Combien de paramètres au total appartiennent aux gains de `RMSNorm`, et quelle fraction du modèle 8B représentent-ils ?

<!--en:4baf77c1-->
2. Si l'on stocke la matrice aléatoire `W` comme simple attribut de `RandomFeatures` au lieu de l'enregistrer comme tampon, quelles deux défaillances surviennent lors de la sauvegarde d'un point de contrôle et du transfert du modèle sur GPU ?

<!--en:1165786c-->
3. Avec l'arrondi à estimateur direct `round_ste`, quel est le gradient de $L(\mathbf{w}) = \sum_i (\text{round\_ste}(w_i))^2$ en $\mathbf{w} = (0.9, 1.4, 2.6)$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:8917d87d-->
1. **$65 \times 4096 = 266{,}240$ paramètres ($\approx 0.0033\%$ de 8B) :** empreinte mémoire infime, mais indispensable pour stabiliser chaque branche résiduelle.

<!--en:3c243253-->
2. **Point de contrôle corrompu et erreur de périphérique GPU :** `W` est absente de l'état sauvegardé (les modèles rechargés tirent une base incompatible) et demeure sur CPU lorsque le modèle bascule sur GPU.

<!--en:334a130d-->
3. **$\nabla_{\mathbf{w}} L = 2\,\text{round}(\mathbf{w}) = (2, 2, 6)$ :** le carré extérieur utilise les valeurs arrondies de la passe avant $(1, 1, 3)$, tandis que le STE remplace $\text{round}'(w_i) = 0$ par $1$.

<!--en:e2ea0c8f-->
::: {.slide title="Résumé : couches et fonctions personnalisées"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:78ece916-->
- **Couches sans état et couches paramétrées :** sous-classer `Module` (`CenteredLayer`) et enregistrer les poids apprenables comme `Parameter` (`RMSNorm`).

<!--en:e65eab19-->
- **Tampons à état fixe :** enregistrer les tenseurs non entraînables comme tampons (`RandomFeatures`) afin qu'ils soient inclus dans les points de contrôle et transférés sur GPU.

<!--en:c8590350-->
- **Gradients de substitution :** implémenter des VJP personnalisés (`RoundSTE`) ou l'expression en une ligne `X + stop_gradient(f(X) - X)` pour entraîner à travers des opérations discrètes.
