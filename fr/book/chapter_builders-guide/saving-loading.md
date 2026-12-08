<!--en:f44e2bdc-->
# Sauvegarde, chargement et poids préentraînés

<!--en:825598a2-->
Un réseau de neurones entraîné est étonnamment fragile : il n'existe que dans la mémoire vive du processus qui l'a entraîné. Dès l'instant où ce processus s'arrête (que votre script ait terminé, rencontré une erreur, subi le débranchement d'un serveur ou tourné sur une instance cloud préemptible), tous les poids appris s'évanouissent s'ils n'ont pas été enregistrés sur disque. Sur les modèles jouets des chapitres précédents, perdre sa progression coûte quelques minutes. À l'échelle actuelle, cela peut anéantir des semaines de calcul, et les pannes matérielles n'ont rien d'exceptionnel : elles font partie du quotidien. Sur une fenêtre de 54 jours de préentraînement de Llama 3 (405B) mobilisant jusqu'à 16 384 GPU, Meta a recensé 419 interruptions inattendues, soit environ une toutes les trois heures :cite:`Grattafiori.Dubey.Jauhri.ea.2024`. Sans sauvegarde de points de contrôle ni reprise fiables, un entraînement d'une telle ampleur ne pourrait jamais aboutir.

<!--en:f165cb98-->
Sauvegarder les poids répond à un second besoin tout aussi universel : partager des modèles entraînés afin que d'autres puissent exécuter l'inférence ou procéder à un réglage fin sans repartir de zéro (:numref:`sec_fine_tuning`). Ces deux usages soulèvent les mêmes questions pratiques : que faut-il exactement écrire sur disque, quels formats de fichiers peut-on charger sans risque, et comment vérifier que les poids correspondent bien à notre architecture ?

<!--en:d3955fb7-->
La réponse à la question de *quoi* sauvegarder découle directement de la :numref:`sec_parameters`. Un modèle se compose de code et d'état : le code définit l'architecture et la passe avant, tandis que l'*état* rassemble les tenseurs nommés (paramètres comme tampons) produits par l'entraînement. Nous ne sérialisons que l'état, sous la forme d'une correspondance entre noms et tenseurs, puis nous reconstruisons le modèle en instanciant l'architecture dans le code avant d'y recharger ces tenseurs. Reprendre un entraînement interrompu exige bien davantage encore : outre les poids du modèle, nous devons sauvegarder l'état de l'optimiseur (comme les moments mobiles d'Adam), l'état des générateurs de nombres aléatoires, le compteur de pas et la configuration architecturale, ce qui rend un point de contrôle d'entraînement plusieurs fois plus volumineux qu'un simple fichier de poids destiné à l'inférence.

<!--en:33e33be8-->
Dans cette section pratique, nous commençons par inspecter et sérialiser l'état d'un modèle, puis nous opposons les fichiers pickle non sûrs au format sécurisé `safetensors`, construisons un point de contrôle d'entraînement atomique capable d'une reprise bit à bit, et terminons en chargeant des poids préentraînés de ResNet-50 dans une architecture modifiée tout en auditant les clés manquantes et inattendues.

<!--en:032e08b7-->
## État du modèle

<!--en:3aff9f9c-->
Comme un modèle renferme des dizaines ou des centaines de tenseurs, le sauvegarder impose d'enregistrer une table associant des noms à des tenseurs. Chaque framework engendre automatiquement cette table en parcourant l'arbre de modules (:numref:`sec_model_construction`) et en indexant chaque tenseur par son chemin depuis la racine. Ci-dessous, nous inspectons l'état d'un MLP simple doté d'une seule couche cachée de 256 unités.

<!--en:13379995-->
`collect_params()` et `state_dict()` associent des chemins séparés par des points (`hidden.weight`, `output.bias`) aux paramètres et aux tampons :

<!--en:28140a0f-->
`net.weights` répertorie des variables portant chacune leur attribut `path` dans l'arbre des couches (`mlp/hidden/kernel`), en s'appuyant sur des arguments `name=` explicites pour maintenir des chemins déterministes :

<!--en:7118c8dd-->
`nnx.state` renvoie un arbre d'état imbriqué indexé par les chemins d'attributs des modules (`hidden.kernel`, `output.bias`) :

<!--en:ab27789a-->
Remarquez que ce dictionnaire d'état consigne les noms, les formes et les valeurs numériques, et rien d'autre. Il ne conserve aucune trace de la classe `MLP`, de la logique de sa passe avant ni de sa fonction d'activation. Restaurer le modèle exige donc un code Python recréant exactement les mêmes noms et les mêmes formes : même le simple renommage d'un attribut de `output` en `head` brise la correspondance alors que la fonction calculée est identique. Nous verrons plus loin dans cette section comment intercepter et diagnostiquer de tels écarts.

<!--en:6bd7119d-->
## Pickle et safetensors

<!--en:bc7c95d4-->
Tant que les fichiers de points de contrôle ne quittent jamais votre propre disque, presque n'importe quel format de sérialisation convient. Dès que vous téléchargez des poids préentraînés depuis un dépôt public ou acceptez un point de contrôle provenant d'un tiers, en revanche, une question de sécurité se pose : le simple chargement de ce fichier peut-il exécuter du code arbitraire sur votre machine ? Malheureusement, avec le format de sérialisation par défaut de Python, la réponse est oui.

<!--en:9eba8659-->
### Exécution de code au chargement

<!--en:fe99b532-->
Le module intégré `pickle` de Python ne stocke pas des données passives : il stocke un programme en code-octets chargé de reconstruire des objets Python, et la désérialisation *exécute* ce programme en l'autorisant à appeler n'importe quelle fonction importable. Toute classe peut personnaliser ce que pickle exécute par l'intermédiaire de `__reduce__`, en renvoyant un objet appelable accompagné de ses arguments. Notre exemple `Tripwire` ci-dessous invoque de façon inoffensive `print` ; un point de contrôle malveillant pourrait tout aussi aisément invoquer `os.system`.

<!--en:b290ae44-->
NumPy recourt à `pickle` dès qu'il sauvegarde des objets Python non primitifs ; charger le fichier avec `allow_pickle=True` exécute immédiatement la charge utile :

<!--en:1359154e-->
`torch.save` écrit une archive pickle ; charger le fichier avec `weights_only=False` (le comportement par défaut avant PyTorch 2.6) exécute immédiatement la charge utile :

<!--en:4fdaaf4c-->
Par défaut, les chargeurs refusent les objets Python arbitraires :

<!--en:f11bf97f-->
`np.load` refuse les archives pickle à moins de passer `allow_pickle=True`.

<!--en:9fa910b8-->
`torch.load` utilise par défaut `weights_only=True` depuis PyTorch 2.6.

<!--en:8c57456f-->
Les désérialiseurs restreints ne vous protègent que dans la mesure où leurs listes blanches sont exemptes de failles, et des vulnérabilités historiques ont déjà contourné même des chargeurs restreints durcis. Un format de fichier qui *ne peut tout simplement pas* encoder d'instructions exécutables élimine par construction toute cette surface d'attaque.

<!--en:99828c52-->
Le mode `weights_only` de PyTorch est un tel chargeur restreint.

<!--en:a73e64ff-->
Les points de contrôle propres à TensorFlow et les fichiers `.weights.h5` de Keras ne contiennent aucun pickle. Une archive de modèle complet `.keras` peut transporter du code (la fonction d'une couche `Lambda`), que Keras refuse d'exécuter à moins que nous passions `safe_mode=False`.

<!--en:c4901f55-->
### Le format safetensors

<!--en:792ab894-->
Le format *safetensors* stocke exclusivement des données brutes de tenseurs et des métadonnées, jamais de code. Sa disposition binaire comporte seulement trois segments contigus (:numref:`fig_bg_safetensors_layout`) : un entier petit-boutiste sur 8 octets indiquant la longueur de l'en-tête, un en-tête JSON en UTF-8 associant le nom de chaque tenseur à son dtype, sa forme et ses positions d'octets, puis les tampons bruts des tenseurs rangés bout à bout. Le chargement n'exécute aucun code ; le lecteur se contente de valider l'en-tête JSON et de vérifier que chaque plage d'octets demeure dans les bornes du fichier. Avantage système supplémentaire, connaître d'emblée les décalages exacts en octets permet la projection en mémoire (`mmap`) ainsi que l'accès direct à un tenseur individuel sans lire tout le fichier. Indépendant des frameworks et rapide, safetensors s'est imposé comme le format standard de diffusion de poids sur le Hugging Face Hub.

<!--en:7c502263-->
![Le fichier safetensors du MLP ci-dessous représenté comme un ruban continu d'octets : une longueur sur 8 octets, l'en-tête JSON contenant le dtype, la forme et la plage d'octets de chaque tenseur, puis les octets bruts des quatre tenseurs placés bout à bout dans l'ordre de leurs noms. Les positions indiquées sous les données correspondent aux plages enregistrées dans l'en-tête.](../img/bg-safetensors-layout.svg)

<!--en:c4a6ee38-->
Nous sauvegardons l'état de notre MLP dans `mlp.safetensors`, le rechargeons dans un clone neuf et vérifions que les deux instances produisent des sorties identiques.

<!--en:7357e40b-->
L'aller-retour est exact bit à bit. Mieux encore, comme l'en-tête est du simple JSON placé à une position fixe, nous pouvons inspecter le contenu du fichier à l'aide de la seule bibliothèque standard de Python :

<!--en:6414a2a1-->
Chaque intervalle d'octets est égal au nombre d'éléments du tenseur multiplié par 4 octets (`F32` = float32) : le biais caché à 256 éléments occupe les 1024 premiers octets, la matrice de poids cachée à $256 \times 20 = 5{,}120$ éléments occupe les 20 480 octets suivants, et chaque bloc commence immédiatement là où s'achève le précédent : de pures données tensorielles sans le moindre code dissimulé.

<!--en:ab229a0a-->
Pour des points de contrôle temporaires et privés sur votre propre machine, les formats natifs des frameworks conviennent parfaitement. Dès que des poids franchissent une frontière de confiance, qu'ils soient publiés à destination d'utilisateurs ou téléchargés depuis le Web, recourez à un format exempt de code tel que safetensors associé à une empreinte cryptographique afin que les destinataires puissent en vérifier l'intégrité.

<!--en:60bb8bfd-->
## Points de contrôle d'entraînement

<!--en:0f008482-->
Un simple fichier de poids suffit pour l'inférence, mais *pas* pour reprendre un entraînement. La raison tient à l'optimisation à état. La plupart des entraînements modernes d'apprentissage profond utilisent *Adam* (:numref:`sec_adam`), qui maintient deux moyennes mobiles par paramètre (:numref:`sec_parameters`) : $\mathbf{m}$ pour le gradient $\mathbf{g}$ et $\mathbf{v}$ pour son carré terme à terme $\mathbf{g} \odot \mathbf{g}$, en déplaçant chaque paramètre dans le sens opposé à son gradient lissé et avec un pas réduit là où les gradients récents ont été élevés :

<!--en:8efaf481-->
Ici, $\eta$ désigne le taux d'apprentissage, $\epsilon$ une petite constante (typiquement $10^{-8}$), la division et la racine carrée agissent terme à terme, et les accents circonflexes signalent les facteurs de correction de biais compensant l'initialisation à zéro (établis à la :numref:`sec_adam`). Point crucial, $\mathbf{m}$ et $\mathbf{v}$ résument toute l'histoire de l'optimisation : si nous les jetons, Adam se comporte exactement comme si l'entraînement venait tout juste de démarrer de zéro.

<!--en:aee1de8b-->
Un point de contrôle d'entraînement réellement reprenable regroupe par conséquent cinq composantes distinctes (:numref:`fig_bg_checkpoint_contents`) : (1) l'état du modèle (paramètres et tampons), (2) l'état de l'optimiseur ($\mathbf{m}$ et $\mathbf{v}$), (3) l'état des générateurs de nombres aléatoires afin que le brassage des mini-lots et le dropout se poursuivent sans rupture, (4) le compteur de pas qui régit la correction de biais d'Adam ainsi que tout calendrier de taux d'apprentissage, et (5) la configuration du modèle nécessaire pour reconstruire l'architecture. Les gradients sont omis puisque le pas suivant les recalcule aussitôt. Il reste donc 12 des 16 octets par paramètre occupés lors d'un entraînement fp32 avec Adam (:numref:`sec_parameters`), à savoir les poids accompagnés des deux moments : un point de contrôle reprenable pour un modèle de 8 milliards de paramètres pèse ainsi 96 GB, soit trois fois ses 32 GB de poids fp32 et six fois son fichier d'inférence bf16 de 16 GB (:numref:`sec_numerics`).

<!--en:616348d0-->
![Les cinq compartiments d'un fichier de point de contrôle, chacun relié par une flèche à ce qu'il restaure lors de la reprise : l'état du modèle restaure les poids, l'état de l'optimiseur restaure les deux moyennes mobiles d'Adam, l'état RNG restaure l'ordre des données et le dropout, le compteur de pas restaure la position dans le calendrier, et la configuration restaure l'architecture.](../img/bg-checkpoint-contents.svg)

<!--en:770bd138-->
La sauvegarde de points de contrôle doit également être *résistante aux pannes* : écraser sur place un point de contrôle existant expose à perdre à la fois l'ancienne et la nouvelle version si le processus meurt en cours d'écriture. À la place, nous écrivons dans un fichier temporaire que nous renommons de manière atomique vers la cible une fois l'écriture achevée, garantissant ainsi que tout lecteur observe soit l'intégralité du point de contrôle précédent, soit l'intégralité du nouveau. Ce renommage protège contre un plantage du processus. Résister à une coupure d'alimentation électrique exige en outre un appel à `os.fsync` sur le fichier ainsi que sur son répertoire parent, ce que détaillent les exercices.

<!--en:0296bfb1-->
Nous écrivons les fichiers `.params` (modèle), `.states` (archive pickle du Trainer, à ne charger que depuis un disque de confiance) et `.json` (pas, configuration et état RNG de NumPy) vers des fichiers `.tmp` avant de remplacer chacun d'eux de façon atomique avec `os.replace`. Chaque fichier est remplacé atomiquement, mais pas le triplet dans son ensemble : un plantage survenant entre deux renommages associerait de nouveaux paramètres à un ancien état d'optimiseur. Les exercices construisent un manifeste qui comble cette brèche.

<!--en:48aed0b9-->
Nous regroupons l'état du modèle, l'état de l'optimiseur, le compteur de pas, `asdict(cfg)` et les états RNG CPU/CUDA/`torch.Generator` dans un dictionnaire composé uniquement de tenseurs et de types primitifs compatible avec `weights_only=True`, sauvegardé via un fichier `.tmp` et `os.replace` :

<!--en:bc0d1680-->
Pour tester la reprise sur point de contrôle, nous entraînons un petit MLP de régression à 64 unités cachées avec Adam ($\eta = 0.05$) sur 256 exemples linéaires bruités en dimension 20, en tirant des mini-lots de 64 exemples à l'aide d'un générateur aléatoire dédié initialisé à la graine 0 afin que l'ordre des mini-lots fasse partie intégrante de l'état sauvegardé. Comme à la :numref:`sec_model_construction`, une classe de données `Config` rassemble tous les hyperparamètres d'architecture et d'entraînement pour qu'ils voyagent directement à l'intérieur du point de contrôle.

<!--en:e1660af2-->
Nous entraînons le modèle pendant 200 pas, écrivons un point de contrôle, puis poursuivons immédiatement cette même exécution sur 5 pas supplémentaires afin d'obtenir notre référence ininterrompue sur 205 pas. Chaque appel à `train` enregistre la perte sur le mini-lot avant chaque pas de mise à jour.

<!--en:09806220-->
`tf.train.Checkpoint` regroupe le modèle, l'optimiseur, la variable de pas et `tf.random.Generator` dans des fichiers de points de contrôle numérotés (`run-tf-1`, ...), associés à un fichier de configuration `.cfg.json`. TensorFlow exécute ces opérations sur un GPU lorsqu'il en détecte un, et sur GPU il n'additionne pas les termes du gradient d'un biais dans un ordre fixe ; deux exécutions pouvant alors différer sur leurs derniers bits, `train` s'exécute ici sur le CPU :

<!--en:6fbdf3c3-->
Nous rassemblons l'arbre d'état du modèle, l'arbre d'état de l'optimiseur, le tableau de clé PRNG, le pas et le dictionnaire de configuration au sein d'un unique dictionnaire que nous sauvegardons de manière atomique via Orbax (`ocp.StandardCheckpointer`) :

<!--en:669a91fe-->
Simulons maintenant un redémarrage dans un processus neuf : `resume` reconstruit le modèle et l'optimiseur à partir de la configuration sauvegardée, restaure optionnellement les états de l'optimiseur et du générateur aléatoire aux côtés des poids, puis exécute les pas restants jusqu'à `num_steps`, tandis que `max_diff` renvoie le plus grand écart terme à terme entre les poids de deux modèles :

<!--en:ee5793df-->
Comme l'optimiseur `Adam` de Keras crée ses variables de moments de manière différée lors de la première mise à jour, `resume` appelle `opt.build(model.trainable_variables)` avant d'y restaurer l'état sauvegardé.

<!--en:3341a913-->
Nous comparons la restauration du point de contrôle complet à l'omission du seul générateur aléatoire (`restore_rng=False`, comme si un script réinitialisait simplement la graine à `0`) et mesurons l'écart maximal sur les poids par rapport au réseau `net` entraîné sans interruption sur 205 pas :

<!--en:bcc1b07f-->
Restaurer le point de contrôle complet reproduit les poids de l'exécution ininterrompue avec une erreur nulle (bit à bit). Omettre l'état RNG conduit la boucle reprise à rejouer les tout premiers mini-lots au lieu de tirer les suivants, ce qui introduit sur les poids des écarts de l'ordre de 0,004 à 0,02 (notons que l'égalité bit à bit suppose également des opérations déterministes, que nous étudions à la :numref:`sec_repro`).

<!--en:94f37c91-->
Abandonner l'état de l'*optimiseur* est autrement plus destructeur. Ci-dessous, nous reprenons l'entraînement en conservant les poids et l'état RNG sauvegardés, mais avec un optimiseur Adam fraîchement instancié, et comparons côte à côte les pertes sur les cinq mini-lots suivant la reprise :

<!--en:2c8b9088-->
Avec l'état sauvegardé de l'optimiseur, l'entraînement repart en douceur avec des pertes oscillant autour de 0,01 ou en dessous. Avec un optimiseur Adam neuf, un *seul* pas fait bondir la perte d'un facteur mille environ, et quatre pas plus tard elle demeure encore plus de cent fois supérieure à sa valeur antérieure.

<!--en:33d95eb6-->
Pourquoi un unique pas d'un optimiseur Adam neuf saccage-t-il un modèle proche de la convergence ? L':eqref:`eq_saving_adam` résume tout le phénomène. En partant de $\mathbf{m} = \mathbf{0}$ et $\mathbf{v} = \mathbf{0}$, la correction de biais d'Adam au pas 1 élimine exactement le facteur d'initialisation, laissant $\hat{\mathbf{m}} = \mathbf{g}$ et $\hat{\mathbf{v}} = \mathbf{g} \odot \mathbf{g}$. Tout paramètre doté d'un gradient non nul se déplace alors de $\eta\, |g_i| / (|g_i| + \epsilon) \approx \eta = 0.05$ : la totalité du taux d'apprentissage, aussi infime que soit son gradient. À l'inverse, le vecteur $\mathbf{v}$ sauvegardé garde la mémoire des carrés de gradients bien plus grands rencontrés plus tôt dans l'entraînement, maintenant $\sqrt{\hat{\mathbf{v}}}$ élevé devant les minuscules gradients de fin d'entraînement afin que les mises à jour restent mesurées. Plus un modèle est proche de la convergence, plus un redémarrage d'Adam non initialisé devient brutal. Les poids seuls ne suffisent jamais pour reprendre un entraînement.

<!--en:75916e7f-->
## Poids préentraînés

<!--en:322ecdc8-->
Passons maintenant au second grand usage d'un état sauvegardé : initialiser un modèle à partir de poids entraînés par autrui. Un tronc entraîné sur ImageNet (1,2 million d'images réparties en 1000 catégories) apprend de riches représentations visuelles qui se transfèrent efficacement vers de nouvelles tâches. L'adapter à un problème à 10 classes est simple : il suffit de charger toutes les couches à l'exception de la *tête* finale de classification et de la remplacer par une couche linéaire neuve à 10 sorties. Ci-dessous, nous illustrons cette démarche avec ResNet-50 (environ 25 millions de paramètres, soit 23,5 millions hors tête à 1000 classes). Nous étudierons les réseaux convolutifs dans le :numref:`chap_cnn` et le :numref:`chap_modern_cnn` ; du point de vue du chargement des poids, ResNet-50 n'est qu'un dictionnaire d'état regroupant quelques centaines de tenseurs nommés.

<!--en:531e0ff2-->
Les fichiers de poids externes correspondent rarement terme à terme à un modèle cible personnalisé, et ignorer silencieusement les discordances constitue une source notoire de bogues. Pour observer comment un chargeur rigoureux audite un transfert partiel, nous retirons deux groupes de tenseurs de l'état préentraîné de notre ResNet-50 : la tête de classification (que nous avons *l'intention* de remplacer) ainsi que tout le dernier étage du tronc (pour simuler un point de contrôle corrompu ou incompatible). Charger les tenseurs restants dans un ResNet-50 neuf à 10 classes nous permet d'examiner deux ensembles diagnostiques : les clés *manquantes* (paramètres du modèle absents du fichier, laissés à leur initialisation aléatoire) et les clés *inattendues* (entrées du fichier inutilisées par le modèle).

<!--en:a3eb0abb-->
`load_state_dict(..., strict=False)` charge les clés concordantes et renvoie directement `(missing_keys, unexpected_keys)` :

<!--en:7be5dd27-->
Nous calculons les clés manquantes et inattendues par différences ensemblistes entre les chemins de paramètres du modèle et les clés du point de contrôle :

<!--en:2a347227-->
Les clés manquantes correspondant aux poids et au biais de la nouvelle tête à 10 classes sont attendues, puisque cette tête démarre d'une initialisation aléatoire. En revanche, les clés manquantes issues du dernier étage du tronc constituent un signal d'alarme : si nous avions chargé à l'aveugle par correspondance partielle, tout un pan de notre ResNet-50 « préentraîné » serait resté silencieusement réduit à du bruit aléatoire. Ici, l'ensemble des clés inattendues est vide ; un ensemble non vide trahit généralement un module renommé dont les poids n'ont jamais été chargés. En code de production, vérifiez systématiquement par une assertion explicite que les ensembles de clés manquantes et inattendues correspondent *uniquement* aux couches que vous aviez prévu de remplacer ou d'écarter, et levez une erreur dans tout autre cas.

<!--en:49f5938e-->
Une fois cette vérification effectuée, l'apprentissage par transfert commence habituellement par *figer* le tronc préentraîné (:numref:`subsec_freezing`) afin que les premières mises à jour n'entraînent que la nouvelle tête, avant de dégeler sélectivement les couches plus profondes (:numref:`sec_fine_tuning`).

<!--en:994397f0-->
Tout ce que nous avons manipulé jusqu'ici dans ce chapitre résidait dans la mémoire hôte du CPU. À la :numref:`sec_use_gpu`, nous transférons à la fois l'état et le calcul sur les GPU.

<!--en:30ac03ff-->
## Résumé

<!--en:da6ca64c-->
Sauvegarder un modèle de façon persistante consiste à enregistrer son *état* (un dictionnaire associant les chemins de l'arbre de modules aux tenseurs de paramètres et de tampons), tandis que l'architecture elle-même réside dans le code. Comme le module `pickle` de Python exécute du code arbitraire au chargement, les poids échangés au-delà d'une frontière de confiance doivent adopter un format exempt de code tel que `safetensors` (un préfixe de longueur sur 8 octets, un en-tête JSON et les octets bruts des tenseurs). Les points de contrôle d'entraînement résistants aux pannes s'écrivent de façon atomique via des fichiers temporaires et rassemblent cinq composantes : état du modèle, état de l'optimiseur, état des générateurs aléatoires, compteur de pas et configuration. Restaurer ces cinq éléments reprend l'entraînement bit à bit ; omettre l'état aléatoire fait dériver le flux de données, et omettre les moments d'Adam amène le premier pas repris à déplacer chaque paramètre de la totalité du taux d'apprentissage, faisant exploser la perte de plusieurs ordres de grandeur. Lors du chargement de poids préentraînés dans une architecture modifiée, auditez systématiquement les ensembles de clés manquantes et inattendues au regard de vos attentes au lieu d'ignorer les écarts en silence.

<!--en:2294243a-->
## Exercices

<!--en:41290a51-->
1. [code] **En-tête safetensors.** La longueur de l'en-tête du fichier safetensors du MLP est donnée par l'entier petit-boutiste sur 8 octets placé au tout début du fichier (:numref:`fig_bg_safetensors_layout`).
    1. Prédisez, puis mesurez, comment varie cette longueur lorsque la largeur cachée est doublée et lorsqu'une troisième couche est ajoutée. Expliquez quelles parties de l'en-tête dépendent effectivement de la taille des tenseurs.
    1. Lisez le biais de la couche cachée depuis le fichier en n'utilisant que l'en-tête et des déplacements dans le fichier, sans recourir à la bibliothèque safetensors. Décodez les octets à l'aide du dtype et de la forme consignés dans l'en-tête, et vérifiez que le résultat est égal au tenseur renvoyé par `load_file`.
    1. Expliquez pourquoi un point de contrôle fondé sur pickle ne peut pas offrir cette lecture d'un tenseur isolé sans désérialiser l'intégralité du graphe d'objets.

<!--en:48b2b6fe-->
2. [code] **Chargement partiel.** Définissez `MLP2`, une copie de `MLP` qui insère une seconde couche cachée `hidden2` de largeur 256 avant la couche de sortie et renomme l'attribut `output` en `head`.
    1. Chargez `mlp.safetensors` dans `MLP2` avec `load_dict(..., allow_missing=True, ignore_extra=True)`. Calculez les ensembles de clés manquantes et inattendues, et expliquez chaque entrée.
    1. Renommez les clés du fichier selon les noms utilisés par `MLP2` avant le chargement. Confirmez que seule `hidden2` conserve son initialisation neuve, et faites en sorte que le chargement lève une erreur en présence de toute clé inattendue ou de toute clé manquante extérieure à `hidden2`.

    *Adapté de Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), « Warmstarting Model Using Parameters from a Different Model ».*

<!--en:5f64d242-->
2. [code] **Chargement partiel.** Définissez `MLP2`, une copie de `MLP` qui insère une seconde couche cachée `hidden2` de largeur 256 avant la couche de sortie et renomme l'attribut `output` en `head`.
    1. Chargez `mlp.safetensors` dans `MLP2` avec `load_state_dict(..., strict=False)`. Lisez le rapport renvoyé et expliquez chaque clé manquante ainsi que chaque clé inattendue.
    1. Renommez les clés du fichier selon les noms utilisés par `MLP2` avant le chargement. Confirmez que seule `hidden2` conserve son initialisation neuve, et faites en sorte que le chargement lève une erreur en présence de toute clé inattendue ou de toute clé manquante extérieure à `hidden2`.

    *Adapté de Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), « Warmstarting Model Using Parameters from a Different Model ».*

<!--en:5512be56-->
2. [code] **Chargement partiel.** Définissez `MLP2`, une copie de `MLP` qui insère une seconde couche cachée nommée `hidden2` de largeur 256 avant la couche de sortie et nomme la couche de sortie `head` au lieu de `output`.
    1. Chargez `mlp.safetensors` dans `MLP2` en affectant chaque variable dont l'attribut `path` figure dans le fichier. Dressez la liste des variables qui conservent leur initialisation neuve et celle des entrées du fichier qui ne trouvent aucune variable correspondante, puis expliquez chacune d'elles.
    1. Renommez les clés du fichier selon les chemins utilisés par `MLP2` avant l'affectation. Confirmez que seule `hidden2` conserve son initialisation neuve, et faites en sorte que le chargement lève une erreur en présence de toute clé inattendue ou de tout chemin manquant extérieur à `hidden2`.

    *Adapté de Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), « Warmstarting Model Using Parameters from a Different Model ».*

<!--en:9e06d3d0-->
2. [code] **Chargement partiel.** Définissez `MLP2`, une copie de `MLP` qui insère une seconde couche cachée `hidden2` de largeur 256 avant la couche de sortie et renomme l'attribut `output` en `head`.
    1. Chargez `mlp.safetensors` dans `MLP2` par une fusion d'ensembles de clés analogue à celle utilisée pour charger l'état endommagé de ResNet-50. Indiquez les ensembles de clés manquantes et inattendues, et expliquez chaque entrée.
    1. Renommez les clés du fichier selon les noms utilisés par `MLP2` avant la fusion. Confirmez que seule `hidden2` conserve son initialisation neuve, et faites en sorte que la fusion lève une erreur en présence de toute clé inattendue ou de toute clé manquante extérieure à `hidden2`.

    *Adapté de Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), « Warmstarting Model Using Parameters from a Different Model ».*

<!--en:d67c819b-->
3. [code] **Aller-retour de dtype.** ● Un nombre `float16` stocke 5 bits d'exposant et 10 bits de mantisse, contre 8 et 23 en `float32` (:numref:`sec_numerics`). Convertissez les paramètres d'un `MLP` en `float16`, sauvegardez-les, puis rechargez-les dans un `MLP` en `float32`.
    1. Prédisez la plus grande erreur relative commise sur un paramètre restauré à partir de la largeur de mantisse. Mesurez l'écart absolu maximal ainsi que, sur les paramètres non nuls, l'écart relatif maximal entre valeurs restaurées et valeurs d'origine. Expliquez tout paramètre dont l'erreur relative dépasse votre prédiction.
    1. Comparez les sorties du modèle d'origine et du `MLP` restauré sur `X`, et déterminez si cet aller-retour est acceptable pour l'inférence.
    1. Adam maintient une moyenne mobile des carrés des gradients. Calculez ce que stocke `float16` pour le carré d'une composante de gradient égale à $10^{-4}$, et expliquez pourquoi un point de contrôle reprenable conserve l'état de l'optimiseur en `float32`.

<!--en:3b585cd8-->
4. [extended] **Manifeste résistant aux pannes.** ●
    1. Construisez un utilitaire qui écrit l'état du modèle, l'état de l'optimiseur et un fichier JSON de métadonnées sous un nouveau préfixe indexé par le numéro de pas, puis publie les trois fichiers en renommant de façon atomique un unique manifeste consignant le nom, la taille et l'empreinte de contrôle de chaque fichier.
    1. Simulez deux défaillances : un plantage survenant après l'écriture des trois fichiers mais avant le renommage du manifeste, puis la troncature d'un fichier appartenant à un point de contrôle déjà publié. Montrez que le rechargement reprend à partir du point de contrôle complet précédent dans le premier cas et rejette le point de contrôle corrompu dans le second.
    1. Un renommage est atomique, de sorte qu'un lecteur voit soit l'ancien manifeste, soit le nouveau. La norme POSIX n'impose toutefois pas que les données des fichiers atteignent physiquement le disque avant que le renommage n'y soit inscrit. `os.fsync` force l'écriture sur disque des tampons d'un fichier ou des entrées d'un répertoire. Précisez à quels endroits votre utilitaire doit appeler `os.fsync` pour qu'une coupure d'alimentation laisse intact soit le point de contrôle précédent, soit le nouveau, et justifiez chaque appel.

<!--en:d451fd99-->
[Discussions](https://d2l.discourse.group/t/36757)

<!--en:9571056e-->
Entrées-sorties, points de contrôle et sérialisation<br>**dictionnaires d'état · exécution arbitraire pickle face à safetensors · points de contrôle atomiques en 5 parties · audit des clés préentraînées**

<!--en:2b23de38-->
::: {.slide title="Pourquoi les points de contrôle et les fichiers sûrs sont vitaux"}

<!--en:64c35049-->
[Tolérance aux pannes et sécurité]{.kicker}

<!--en:ce2766da-->
- **Les pannes matérielles sont courantes :** sur 54 jours de préentraînement de Llama 3 (405B) avec $16{,}384$ GPU, Meta a relevé **419 interruptions inattendues** (environ 1 panne toutes les 3 heures).

<!--en:a84f208e-->
- **Reprendre exige davantage que les seuls poids :** relancer Adam à partir des seuls poids sauvegardés fait exploser la perte d'un facteur $>100\times$ dès la toute première mise à jour.

<!--en:4ce0a5b0-->
- **Exécution de code arbitraire au chargement :** télécharger un point de contrôle `pickle` tiers peut exécuter des commandes système malveillantes dès l'appel à `load`.

<!--en:d469ca67-->
::: {.slide title="Sérialiser l'arbre d'état, jamais le code de la classe Python"}

<!--en:0abf09b3-->
[État et architecture]{.kicker}

<!--en:5b00ad35-->
- Le dictionnaire d'état ne stocke que `(path, shape, dtype, raw_bytes)`, sans aucune trace de la classe `MLP` :

<!--en:1c2d1117-->
::: {.slide title="Risque de sécurité : pickle en Python exécute du code au chargement"}

<!--en:8f5f7a39-->
[Pourquoi pickle est dangereux pour le partage]{.kicker}

<!--en:beb60584-->
- Le format `pickle` de Python est une machine virtuelle à pile qui exécute tout objet appelable arbitraire renvoyé par `__reduce__` :

<!--en:144332c5-->
::: {.slide title="Les chargeurs durcis refusent par défaut les objets arbitraires"}

<!--en:191f1e70-->
[Désérialiseurs à liste blanche]{.kicker}

<!--en:c74d4c03-->
- Les chargeurs durcis rejettent les objets pickle arbitraires, tandis que `safetensors` supprime complètement la surface d'attaque liée à l'interpréteur d'opcodes :

<!--en:b0a0df2f-->
::: {.slide title="Le format safetensors : zéro code, projection mmap sans copie"}

<!--en:0c06a5ad-->
[Échange sécurisé de poids]{.kicker}

<!--en:6bcf0529-->
Un fichier `safetensors` contient des métadonnées passives et des octets bruts de tenseurs répartis en trois segments plats :

<!--en:db1d6a0b-->
1. **Entier non signé petit-boutiste sur 8 octets (`<Q`) :** longueur exacte $n$ en octets de l'en-tête JSON.

<!--en:9bd849ac-->
2. **En-tête JSON en UTF-8 ($n$ octets) :** associe le chemin de chaque tenseur à son `dtype`, sa `shape` et ses positions d'octets `[begin, end]` relatives au segment de données.

<!--en:9ad7e36f-->
3. **Octets bruts des tenseurs rangés bout à bout :** tampons contigus alignés successivement, permettant une **projection en mémoire sans copie (`mmap`)** instantanée et l'accès direct à un tenseur sans lire tout le fichier.

<!--en:47081d2b-->
::: {.slide title="Sauvegarder et auditer un fichier safetensors octet par octet"}

<!--en:71fd7eb3-->
[Aller-retour safetensors et inspection d'en-tête]{.kicker}

<!--en:7a24503e-->
- Sauvegarde du MLP dans `mlp.safetensors`, vérification de la restauration bit à bit et analyse de son en-tête avec les modules standard `struct` et `json`.

<!--en:87dcc2cb-->
::: {.slide title="Sauvegarder et restaurer un fichier safetensors"}

<!--en:71fd7eb3-2-->
[Aller-retour safetensors et inspection d'en-tête]{.kicker}

<!--en:5ac08213-->
::: {.slide title="Analyser manuellement l'en-tête safetensors"}

<!--en:71fd7eb3-3-->
[Aller-retour safetensors et inspection d'en-tête]{.kicker}

<!--en:317f794e-->
::: {.slide title="Pourquoi reprendre un entraînement exige l'état de l'optimiseur"}

<!--en:12634e4f-->
[Optimisation à état avec Adam]{.kicker}

<!--en:92397b29-->
- **Pourquoi un Adam neuf fait bondir la perte :** abandonner $\mathbf{m}$ et $\mathbf{v}$ à la reprise ($\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$) conduit la correction de biais au pas 1 à poser $\hat{\mathbf{m}}_1 = \mathbf{g}$ et $\hat{\mathbf{v}}_1 = \mathbf{g} \odot \mathbf{g}$.

<!--en:90cd26db-->
- **Choc d'un pas plein :** chaque paramètre avance de $\Delta w_i = -\eta \, \frac{g_i}{|g_i| + \epsilon} \approx \pm \eta$, s'éjectant du bassin de convergence.

<!--en:fe9530ee-->
::: {.slide title="Les cinq compartiments d'un point de contrôle d'entraînement reprenable"}

<!--en:0b1e8e73-->
[Anatomie complète d'un point de contrôle]{.kicker}

<!--en:df68c80d-->
- **Cinq états requis :** état du modèle (paramètres + tampons), état de l'optimiseur ($\mathbf{m}, \mathbf{v}$), états PRNG (CPU, GPU, chargeur de données), compteur de pas $t$ et configuration de l'architecture.

<!--en:247646e6-->
- **Écritures atomiques résistantes aux pannes :** toujours écrire dans un fichier temporaire (`path + '.tmp'`) puis appeler `os.replace(tmp, path)` afin qu'un plantage en cours d'écriture ne corrompe jamais le point de contrôle précédent.

<!--en:ab17013a-->
::: {.slide title="Dimensionner un point de contrôle de 8B paramètres : 96 GB sur disque"}

<!--en:f68d42c2-->
[Arithmétique de stockage des points de contrôle]{.kicker}

<!--en:9226523a-->
- **Fichier d'inférence (`16 GB` en `bf16`) :** ne stocke que les poids $\mathbf{w}$ du modèle à $2\text{ B/param}$.

<!--en:46971594-->
- **Point de contrôle d'entraînement reprenable (`96 GB` en `fp32`) :** stocke les poids $\mathbf{w}$ (`32 GB`) $+$ $\mathbf{m}$ d'Adam (`32 GB`) $+$ $\mathbf{v}$ d'Adam (`32 GB`) $= 12\text{ B/param}$ ($6\times$ plus que pour l'inférence ; les gradients $\mathbf{g}$ ne sont pas écrits sur disque).

<!--en:e8b40835-->
::: {.slide title="Implémenter des utilitaires atomiques de sauvegarde et chargement" only="pytorch,mxnet"}

<!--en:b8943190-->
[Points de contrôle résistants aux pannes en code]{.kicker}

<!--en:007b6414-->
- L'utilitaire `save_checkpoint` rassemble les cinq compartiments et les valide de manière atomique via `os.replace`.

<!--en:72fb02b4-->
::: {.slide title="Utilitaires atomiques de sauvegarde et chargement en code" only="pytorch,mxnet"}

<!--en:b8943190-2-->
[Points de contrôle résistants aux pannes en code]{.kicker}

<!--en:8705c017-->
::: {.slide title="Tester la reprise bit à bit après 200 pas"}

<!--en:dbb2c465-->
[Vérification expérimentale]{.kicker}

<!--en:2dec6088-->
- Restaurer les cinq compartiments reproduit les pas 201 à 205 jusqu'au dernier bit (écart `0.0`), tandis qu'omettre l'état RNG rejoue les premiers mini-lots :

<!--en:06532e50-->
::: {.slide title="Omettre l'état de l'optimiseur dégrade un modèle presque convergé"}

<!--en:0e67dda9-->
[Le pic de perte d'un Adam réinitialisé]{.kicker}

<!--en:bf8f9e15-->
- Reprendre au pas 200 avec les poids et l'état RNG sauvegardés, mais un **optimiseur Adam fraîchement initialisé**, fait bondir la perte d'environ trois ordres de grandeur dès sa première mise à jour :

<!--en:8b6a2f39-->
::: {.slide title="Charger les poids d'un tronc préentraîné sous une nouvelle tête"}

<!--en:38ef4284-->
[Mise en place de l'apprentissage par transfert]{.kicker}

<!--en:7cd6e837-->
Pour adapter un ResNet-50 préentraîné sur ImageNet ($\sim 25\text{M}$ de paramètres, $1{,}000$ classes) à un jeu de données à 10 classes, on conserve le tronc préentraîné et l'on remplace la tête linéaire finale (`2048 -> 10`) :

<!--en:2f8523ea-->
::: {.slide title="Auditer les clés manquantes et inattendues lors d'un chargement partiel"}

<!--en:ad5beb54-->
[Détecter les discordances silencieuses de points de contrôle]{.kicker}

<!--en:988b4ab8-->
- Lors du chargement non strict de poids externes dans une architecture modifiée, toujours inspecter les clés manquantes et les clés inattendues.

<!--en:1b2fa6cd-->
::: {.slide title="Lire l'audit des clés d'un chargement partiel"}

<!--en:ad5beb54-2-->
[Détecter les discordances silencieuses de points de contrôle]{.kicker}

<!--en:07c815e9-->
::: {.slide title="Vérification des acquis : sérialisation et reprise sur point de contrôle"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:e8025b20-->
Résoudre ces trois questions sur les points de contrôle :

<!--en:72bbc623-->
1. Soit un MLP ($20 \to 256 \to 10$, `float32`) sauvegardé dans `mlp.safetensors` possède un en-tête JSON de $n = 296$ octets (la longueur exacte dépend des noms de tenseurs écrits par le framework). Quelle est la taille totale exacte du fichier en octets ?

<!--en:f2885448-->
2. Le régresseur $20 \to 64 \to 1$ compte $20 \times 64 + 64 + 64 \times 1 + 1 = 1{,}409$ paramètres. En cas de reprise à $\eta = 0.05$ avec un optimiseur Adam neuf ($\mathbf{m}=\mathbf{v}=\mathbf{0}$) où chaque composante du gradient est non nulle, quelle est la norme euclidienne $\|\Delta \mathbf{w}\|_2$ de la toute première mise à jour des paramètres ?

<!--en:b7b4e128-->
3. Si `self.fc` est renommé en `self.classifier` dans ResNet-50 et qu'un point de contrôle préentraîné d'origine est chargé avec `strict=False`, qu'apparaît-il dans `missing_keys` et `unexpected_keys` ?

<!--en:557b98b6-->
**Réponses :**

<!--en:31be5ef7-->
1. **$8 + 296 + 4 \times 7{,}946 = 32{,}088$ octets :** préfixe de longueur sur 8 octets $+$ en-tête JSON de 296 octets $+$ $31{,}784$ octets pour les $7{,}946$ paramètres `float32`.

<!--en:4bd3b3b7-->
2. **$\|\Delta \mathbf{w}\|_2 \approx 0.05 \sqrt{1{,}409} \approx 1.88$ :** chaque coordonnée avance de $\pm \eta = \pm 0.05$, aussi petite que soit $\|\mathbf{g}\|_2$.

<!--en:977ea09b-->
3. **`missing_keys` contient `classifier.weight, classifier.bias` (laissés aléatoires) ; `unexpected_keys` contient `fc.weight, fc.bias` (ignorés depuis le fichier).**

<!--en:a83bda2d-->
::: {.slide title="Résumé : sauvegarde, chargement et poids préentraînés"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:0d7345e7-->
- **Dictionnaires d'état et `safetensors` :** sauvegarder les tenseurs indexés par chemin d'arbre ; utiliser `safetensors` (longueur sur 8 octets + JSON + octets bruts) pour un partage sans exécution de code et à projection `mmap` sans copie.

<!--en:01cde870-->
- **Points de contrôle atomiques en 5 parties :** sauvegarder état du modèle, $\mathbf{m}, \mathbf{v}$ de l'optimiseur, états PRNG, pas $t$ et configuration ($12\text{ B/param} = 96\text{ GB}$ pour 8B) via `.tmp` + `os.replace`.

<!--en:89ede936-->
- **Audit des clés préentraînées :** vérifier par assertion que `missing_keys` et `unexpected_keys` correspondent *uniquement* aux couches remplacées volontairement.
