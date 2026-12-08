<!--en:cf0ae197-->
# Notebooks

<!--en:4b265849-->
Chaque section que vous avez lue jusqu'ici plaçait le code en regard du texte explicatif, avec la sortie de chaque cellule de code affichée juste en dessous. Au fil de votre lecture, vous avez peut-être eu envie de modifier l'une de ces cellules : essayer un taux d'apprentissage plus faible, une couche plus large ou la moitié des données d'entraînement afin de voir ce qui se passe. Cet ouvrage est conçu précisément pour cela. Chaque section est un notebook Jupyter, un document unique réunissant texte, mathématiques, code et résultats, que vous pouvez modifier et exécuter cellule par cellule.

<!--en:222e5070-->
Exécuter les cellules une à une soulève une question qu'un script ne pose jamais : quel code a produit le résultat affiché à l'écran ? Un notebook conserve en mémoire tout ce que vous avez exécuté, dans l'ordre où vous l'avez exécuté, et cet ordre ne correspond pas nécessairement à celui de la page. Un notebook peut donc afficher un résultat que personne, pas même son auteur, ne parvient à reproduire après un redémarrage. Le remède consiste à redémarrer le notebook et à le réexécuter intégralement depuis le début avant de se fier à un résultat ou de le partager.

<!--en:67c5ee3e-->
Dans ce qui suit, nous expliquons où un notebook conserve son état et comment le vérifier, comment installer les notebooks du livre sur votre propre machine, puis comment les utiliser depuis un éditeur et sur un GPU distant. Si vous préférez ne rien installer, la :numref:`sec_hosted_notebooks` permet d'exécuter gratuitement ces mêmes notebooks sur Colab ou Kaggle. Si vous avez besoin de ressources matérielles dépassant celles de votre ordinateur portable, reportez-vous à la :numref:`sec_cloud_instances`.

<!--en:223df25a-->
## Le modèle d'exécution d'un notebook

<!--en:ca31af2b-->
Un simple script Python repart du début à chaque lancement, de sorte qu'une étape lente, comme le chargement et le prétraitement d'un jeu de données, se répète à chaque expérience. Un notebook maintient un processus Python actif – le *noyau* (kernel) – d'une exécution à l'autre : vous chargez les données une seule fois, puis vous itérez sur le modèle aussi souvent que souhaité pendant que les données demeurent en mémoire. Les graphiques intégrés et les explications intercalées rendent ce modèle d'exécution précieux aussi bien pour l'enseignement que pour la recherche.

<!--en:9b8fb374-->
Cette même mémoire survit également au code qui l'a remplie : une variable conserve sa valeur après la modification ou la suppression de la cellule qui l'avait définie. Il nous faut donc savoir où réside cet *état* et combien de temps il persiste.

<!--en:753d0092-->
### Le document et le noyau

<!--en:8389c217-->
Un notebook comporte deux parties. Le *document* stocke les cellules et les sorties enregistrées : c'est ce que vous lisez, partagez et validez dans un dépôt. Le *noyau* détient l'état actif : modules importés, variables, générateurs de nombres aléatoires, fichiers ouverts, programmes compilés et mémoire d'accélérateur. Le document ordonne les cellules de haut en bas ; le noyau ne connaît que l'ordre dans lequel vous les avez *exécutées*. Confondre ces deux ordres est à l'origine de nombreux bogues dans les notebooks.

<!--en:3fa3a42f-->
![Le document ordonne les cellules de haut en bas ; le noyau accumule l'état dans l'ordre d'exécution. Redémarrer et tout exécuter rejoue l'ordre du document (le seul qu'un lecteur puisse reproduire) et met en évidence le décalage.](../img/tools-kernel-state.svg)

<!--en:33eb86c8-->
La :numref:`fig_tools_kernel_state` illustre ce dysfonctionnement classique. Au cours d'une séance d'édition, vous avez d'abord exécuté une cellule chargeant les données, puis écrit *au-dessus* une cellule définissant le modèle, et tout a fonctionné parce que le noyau détenait déjà `data`. Le document raconte désormais une histoire qui n'a jamais eu lieu. Un lecteur exécutant les cellules dans l'ordre affiché – ou vous-même le lendemain après un redémarrage – se heurte à une exception `NameError`.

<!--en:2810c168-->
Les compteurs d'exécution (`In [3]`, `In [1]`, …) numérotent les exécutions de cellules depuis le démarrage du noyau ; ce sont des indices historiques, et non un graphe de dépendances. La paire de cellules suivante illustre un état bénin respectant l'ordre du document : la seconde cellule ne fonctionne que parce que la première a été exécutée.

<!--en:7e12c6e4-->
Cette dépendance est saine, car elle suit l'ordre de lecture. En revanche, une cellule qui dépend d'une affectation située *plus bas*, ou d'une cellule supprimée depuis, ne l'est pas. Gardez des cellules courtes, séparez les définitions de fonctions des expériences proprement dites, et transmettez les données explicitement plutôt que de modifier des variables globales à travers de nombreuses cellules.

<!--en:27209795-->
### Redémarrer et tout exécuter

<!--en:2959c439-->
La commande **Redémarrer le noyau et exécuter toutes les cellules** efface l'état accumulé du noyau et rejoue le document à partir de zéro, dans l'ordre de lecture. Elle détecte l'état caché du noyau et les inversions de dépendances avant qu'un notebook ne soit partagé. Exécutez-la systématiquement avant d'enregistrer, de partager ou de valider un notebook dans Git. La chaîne de construction du livre applique ce même test : elle exécute chaque notebook de haut en bas dans un noyau vierge, et les sorties affichées sur le site proviennent de ces exécutions.

<!--en:7f44237f-->
## Exécution locale du livre

<!--en:70591487-->
### Installation et configuration

<!--en:73dc16fc-->
Les résultats numériques et même les API évoluent d'une version de paquet à l'autre ; c'est pourquoi l'ouvrage fige ses environnements. L'archive de notebooks propre à chaque framework, décrite dans :numref:`chap_installation`, contient les notebooks, le paquet `d2l` ainsi que des fichiers de verrouillage `uv` pour un environnement CPU et un environnement GPU. Depuis le répertoire extrait, créez l'environnement une seule fois puis lancez-y JupyterLab :

<!--en:20a82c89-->
Sous Linux avec un GPU NVIDIA, synchronisez plutôt `pylock.gpu.toml`. L'option `--no-sync` empêche uv de modifier l'environnement sélectionné par le fichier de verrouillage. Un clone du [dépôt GitHub](https://github.com/smolix/d2l-neu) construit quant à lui ses environnements avec `make` (comme nous le configurerons dans la :numref:`sec_developers_guide`).

<!--en:6ffb4182-->
Le *noyau* sélectionné à l'intérieur d'un notebook doit appartenir à l'environnement où les paquets ont été installés. Un serveur Jupyter peut voir de nombreux noyaux ; son propre processus Python ne détermine pas lequel exécute votre notebook.

<!--en:ff792284-->
### Vérification rapide de l'environnement

<!--en:1f8f1679-->
Avant de modifier le code, exécutez une vérification d'identité concise :

<!--en:57f1fb0a-->
Cette cellule détecte d'un coup deux erreurs de configuration fréquentes : un noyau issu du mauvais environnement (`sys.executable` pointe vers un emplacement inattendu) et un notebook ouvert depuis un répertoire où les chemins relatifs vers les données ne sont plus résolus. La cellule abrège le répertoire personnel en `~` et n'affiche que le dernier composant du répertoire de travail, afin que sa sortie enregistrée ne divulgue aucun chemin personnel.

<!--en:ef26507e-->
## Travailler dans un éditeur

<!--en:53f4fc5a-->
### JupyterLab

<!--en:479463d2-->
[JupyterLab](https://jupyterlab.readthedocs.io/) réunit un explorateur de fichiers, un éditeur de notebooks, des terminaux, un éditeur de texte, un débogueur et une vue des noyaux actifs. Les gestes essentiels demeurent stables même lorsque l'interface évolue :

<!--en:178326f0-->
* Exécutez une cellule avec `Shift+Enter` ; utilisez un onglet de terminal pour `uv`, Git et l'inspection des fichiers.

<!--en:f0cc71a4-->
* Sélectionnez le noyau par le nom de son environnement, puis vérifiez `sys.executable`.

<!--en:231e866f-->
* Interrompez un calcul long avant de redémarrer. Le redémarrage libère l'état Python et, en règle générale, la mémoire d'accélérateur détenue par ce processus.

<!--en:e9399101-->
* Utilisez **Redémarrer le noyau et exécuter toutes les cellules** avant d'enregistrer un résultat destiné à d'autres personnes.

<!--en:fe509628-->
* Consultez le panneau **En cours d'exécution** et arrêtez les noyaux dont vous n'avez plus besoin : fermer un onglet du navigateur n'arrête pas son noyau, et un noyau orphelin peut retenir plusieurs gigaoctets de mémoire GPU.

<!--en:6be69e8a-->
### Visual Studio Code

<!--en:b58c4d03-->
[Visual Studio Code](https://code.visualstudio.com/docs/datascience/jupyter-notebooks) permet d'éditer et d'exécuter des fichiers `.ipynb` avec sélection du noyau, inspecteur de variables, débogage au niveau des cellules et comparaisons de différences adaptées aux notebooks. Ouvrez le répertoire extrait en tant que dossier, choisissez l'interpréteur de l'environnement créé plus haut, puis sélectionnez cet interpréteur comme noyau du notebook.

<!--en:e23b263d-->
Lorsqu'un notebook s'étoffe pour devenir un projet, Visual Studio Code permet de naviguer vers les définitions, de lancer des tests, de formater le code et d'examiner les différences Git. Placez la logique testable dans des modules `.py` et réservez le notebook aux explications et au journal d'expériences. Ce dépôt inclut également une extension Visual Studio Code dédiée au flux de rédaction du livre (bascule entre les vues par framework, aperçu des diapositives et synchronisation des modifications vers la source), décrite dans la :numref:`sec_developers_guide`.

<!--en:e6bcea0e-->
### Débogage et mesure du temps

<!--en:1b50ae66-->
Une exception interrompt la cellule mais pas le noyau, qui conserve la trace d'appels ainsi que toutes les variables. Exécuter `%debug` dans la cellule suivante ouvre donc un débogueur directement dans le cadre d'appel où l'exception a été levée. Utilisez le débogueur intégré au notebook lorsque le noyau le prend en charge, ou isolez un petit appel défaillant dans un module pour le déboguer dans un terminal. Évitez les blocs `try/except` trop larges qui affichent simplement « échec » : ils effacent le type et l'emplacement de l'exception indispensables au diagnostic. Pour des mesures rapides, les commandes magiques d'IPython sont intégrées :

<!--en:39fd9c98-->
Une précaution s'impose lors du chronométrage d'accélérateurs : les opérations GPU étant asynchrones, un chronomètre côté hôte risque de ne mesurer que la soumission du travail et non son achèvement. Synchronisez explicitement (ou recourez aux utilitaires de mesure du framework), préchauffez d'abord les noyaux compilés, et consignez les formes, la précision, le périphérique et les versions des bibliothèques en regard de chaque mesure.

<!--en:ae85488c-->
## Machines distantes

<!--en:6d505928-->
Votre éditeur, le serveur de notebooks, le noyau et l'accélérateur n'ont pas besoin de se trouver sur la même machine. Une configuration courante fait tourner JupyterLab au plus près du GPU pendant que vous éditez depuis un ordinateur portable.

<!--en:2e3a3795-->
![Un éditeur local joint un serveur et un noyau Jupyter distants à travers un tunnel SSH ; l'accélérateur demeure rattaché au noyau distant.](../img/tools-remote-layers.svg)

<!--en:1502e546-->
Liez le serveur distant à l'interface de bouclage locale et redirigez-le via SSH :

<!--en:522d12fb-->
Ouvrez ensuite localement l'URL munie de son jeton `http://127.0.0.1:8888/...`. Ne liez jamais un serveur Jupyter non authentifié à l'ensemble des interfaces réseau : quiconque peut joindre ce port peut exécuter du code en votre nom. Le tunnel SSH assure le chiffrement et le contrôle d'accès ; le jeton de Jupyter constitue un second garde-fou utile.

<!--en:3b6fb16e-->
L'extension Remote SSH de Visual Studio Code installe un léger composant côté serveur afin que l'interface de l'éditeur tourne localement tandis que les terminaux, les extensions, les fichiers et les noyaux résident tous sur la machine distante. Vérifiez que la barre d'état affiche bien **SSH** avant de sélectionner l'environnement Python, car un noyau local ne peut pas exploiter le GPU distant. Dans les deux configurations, traitez les machines de calcul distantes comme jetables : validez votre code dans Git et copiez vos points de contrôle vers un stockage durable avant tout redémarrage, préemption ou suppression (:numref:`sec_cloud_instances`).

<!--en:a6cf8eac-->
Avant de partager ou de valider un notebook, effectuez un dernier contrôle de reproductibilité et de confidentialité : redémarrez et exécutez toutes les cellules ; vérifiez que la configuration ne dépend ni de chemins personnels ni de téléchargements non documentés ; supprimez des sorties tout secret ou donnée privée ; conservez uniquement les sorties qui éclairent ou vérifient un point et effacez les journaux de progression bruyants ; enfin, notez l'environnement logiciel et le matériel nécessaires à l'interprétation des mesures.

<!--en:30ac03ff-->
## Résumé

<!--en:9e9aa887-->
Les notebooks entrelacent texte explicatif, code et résultats tout en conservant en mémoire un état coûteux d'une expérience à l'autre, récompensant ainsi l'expérimentation active plutôt que la lecture passive. Comme le document enregistré et le noyau actif consignent l'état selon deux ordres différents, redémarrer le noyau et réexécuter toutes les cellules depuis le début constitue la vérification indispensable de leur concordance. Pour garantir la reproductibilité des exécutions locales, lancez JupyterLab au sein de l'environnement synchronisé à partir des fichiers de verrouillage `uv` du livre et vérifiez le noyau actif à l'aide de `sys.executable`. JupyterLab réunit notebooks, terminaux et gestion des noyaux dans un même espace navigateur, tandis que Visual Studio Code apporte la navigation entre modules, les tests, l'examen des différences et le développement distant lorsque le projet prend de l'ampleur. Lorsque vous travaillez sur un accélérateur distant, connectez-vous via un tunnel SSH ou via l'extension Remote SSH de Visual Studio Code plutôt que d'exposer sur le réseau un serveur de notebooks non authentifié.

<!--en:2294243a-->
## Exercices

<!--en:de57ff12-->
1. [code] **Exécution hors séquence.** Reproduisez la défaillance de la :numref:`fig_tools_kernel_state` dans un nouveau notebook : exécutez une cellule qui définit `data`, insérez au-dessus une cellule qui utilise `data`, puis exécutez cette nouvelle cellule. Redémarrer et tout exécuter s'arrête alors sur une exception `NameError`.
    1. Construisez une paire de cellules dont l'exécution hors séquence modifie une valeur au lieu de lever une erreur – par exemple un taux d'apprentissage redéfini par une cellule située plus bas avant que vous ne relanciez la cellule d'entraînement. Que signale un redémarrage suivi d'une exécution complète sur ce notebook ? Laquelle de ces deux défaillances est la plus dangereuse, et pourquoi ?
    1. Un notebook enregistré affiche les compteurs d'exécution $1, 2, \ldots, n$ sur ses $n$ cellules de code dans l'ordre du document. Qu'est-ce que cela garantit quant à la façon dont ses sorties ont été produites ? :citet:`Pimentel.Murta.Braganholo.ea.2019` distinguent trois formes d'état caché : une cellule réexécutée, une cellule modifiée après son exécution et une cellule supprimée. Lesquelles un tel notebook peut-il encore renfermer ? Un redémarrage du noyau remet le compteur à $1$ ; tenez-en compte.
    1. Un autre notebook affiche les compteurs $3, 8, 9$ sur ses trois cellules de code. Que vous apprennent ces écarts sur des exécutions que le document ne montre plus ? Prouvent-ils que les sorties dépendent d'un état caché ?
   :exlabel:`ex_interactive-development-out-of-order`

<!--en:14459144-->
1. **Limites d'une réexécution propre.** Redémarrer et tout exécuter rejoue le document dans un noyau vierge, mais sur la même machine. Considérez cinq notebooks qui réussissent ce test sur la machine de leur auteur :
   (i) une cellule charge `features.npy` si le fichier existe et le calcule sinon, la branche de calcul comporte un bogue et `features.npy` ne figure pas dans le dépôt ;
   (ii) un paquet a été installé depuis une cellule supprimée depuis ;
   (iii) une cellule lit `/home/alice/data/train.csv` ;
   (iv) une cellule lit une variable d'environnement définie dans le shell ayant lancé JupyterLab ;
   (v) un paragraphe cite une exactitude calculée par une cellule à l'aide d'un générateur aléatoire sans graine fixée.
    1. Pour chacun de ces notebooks, décrivez ce qu'observe un lecteur qui le télécharge.
    1. Supposons que le notebook soit au contraire exécuté de haut en bas sur une machine vierge, dans un nouvel environnement construit à partir du fichier de verrouillage et depuis un clone neuf du dépôt. Lesquelles de ces cinq défaillances sont alors détectées ? Pour celles qui subsistent, indiquez une vérification permettant de les intercepter.

<!--en:c9659f6a-->
1. [code] **Détecteur d'utilisation avant définition.** ● Redémarrer et tout exécuter ne repère une dépendance hors séquence qu'en exécutant le notebook. Une analyse statique inspecte le document sans l'exécuter.
    1. Écrivez une fonction qui lit un fichier `.ipynb` et signale tout nom lu par une cellule de code qu'aucune cellule antérieure ni aucun identifiant intégré ne définit, mais qu'une cellule ultérieure définit. Convertissez les commandes magiques telles que `%timeit` en code Python valide à l'aide de `IPython.core.inputtransformer2.TransformerManager` avant d'analyser chaque cellule avec `ast`. Testez cette fonction sur le notebook de l'exercice :exref:`ex_interactive-development-out-of-order`.
    1. Le corps d'une fonction s'exécute lorsque la fonction est appelée, et non lorsqu'elle est définie. Construisez un notebook sur lequel votre détecteur déclenche une fausse alerte pour cette raison, ainsi qu'un autre sur lequel il manque une véritable défaillance. Corrigez la fausse alerte.
    1. Ajoutez deux avertissements : un nom redéfini par une cellule après avoir été lu par une cellule antérieure, et une cellule qui lit puis redéfinit le même nom (comme `pixels = pixels / 255`). Quelle défaillance de la question (a) de l'exercice :exref:`ex_interactive-development-out-of-order` et de la réexécution répétée sur place d'une cellule chacun de ces avertissements cible-t-il ? L'un ou l'autre peut-il distinguer un cas anodin d'un cas nuisible ?
   :exlabel:`ex_interactive-development-use-before-define`

<!--en:ca20f1a9-->
1. [code] **Processus de travail.** ● Le module `multiprocessing` de Python démarre les processus de travail selon l'une des trois méthodes suivantes : `fork` duplique le processus parent, `spawn` lance chaque travailleur dans un interpréteur Python neuf, et `forkserver` crée chaque travailleur à partir d'un processus serveur lui-même démarré à neuf. Quelle que soit la méthode, un groupe de processus transmet chaque tâche, y compris la fonction à appeler, à ses travailleurs via `pickle`. Les chargeurs de données multi-processus reposent sur le même mécanisme.
    1. Définissez `square(i)` renvoyant `i * i` dans une cellule de notebook. Dans une autre cellule, exécutez `p.map(square, range(4))` à l'intérieur de `with multiprocessing.get_context(method).Pool(2) as p:` pour chacune des méthodes proposées par votre système. Si une cellule ne rend pas la main, interrompez le noyau. Que se passe-t-il pour chaque méthode, et où apparaissent les messages d'erreur ?
    1. Expliquez ce comportement à partir de ce que `pickle` enregistre pour une fonction et du module dans lequel un notebook définit ses fonctions.
    1. Python 3.12, utilisé par les environnements du livre, démarre les travailleurs avec `fork` sous Linux et avec `spawn` sous macOS et Windows. Python 3.14 a fait passer la méthode par défaut sous Linux à `forkserver`. Restructurez le notebook afin que le groupe de processus fonctionne quelle que soit la méthode de démarrage.

<!--en:44bf17bf-->
1. [code] **Chronométrage asynchrone sur accélérateur.** ● Considérez le produit de deux matrices $8192 \times 8192$ dans un format sur 16 bits sur GPU : bf16 lorsque le GPU le prend en charge, et fp16 sur les cartes T4 et P100 des offres gratuites de Colab et Kaggle (comme nous le configurerons dans la :numref:`sec_hosted_notebooks`), dépourvues d'unités bf16. Utilisez l'un de ces GPU gratuits si votre machine n'en possède pas.
    1. Calculez le temps requis par ce produit au débit dense indiqué par la fiche technique de votre GPU pour ce format, ou, pour une RTX 4090, d'après son entrée dans le :numref:`tab_gpu_specs`.
    1. Chronométrez un appel avec `time.perf_counter()`, une fois avec et une fois sans synchronisation du périphérique avant l'arrêt du chronomètre. Dans les deux mesures, synchronisez avant de démarrer le chronomètre et excluez le premier appel. Quelle mesure est cohérente avec (a) ? Quel débit l'autre impliquerait-elle ?
    1. Chronométrez séparément le tout premier appel et expliquez pourquoi il diffère des appels suivants.
    1. Chronométrez le produit non synchronisé avec `%timeit`, qui l'exécute un grand nombre de fois d'affilée. Où se situe le résultat par rapport aux deux mesures de (b), et pourquoi ?

<!--en:6dcd5249-->
1. **Un serveur GPU partagé.** ● Plusieurs utilisateurs d'un même serveur distant démarrent chacun JupyterLab avec `uv run --no-sync jupyter lab --no-browser --ip 127.0.0.1 --port 8888` et s'y connectent depuis leur ordinateur portable avec `ssh -N -L 8888:127.0.0.1:8888 myserver`.
    1. Qui peut se connecter à un serveur écoutant sur `127.0.0.1` de cette machine ? Qu'est-ce qui protège votre noyau de ces utilisateurs ? Trouvez où votre serveur en cours d'exécution enregistre son jeton sur le disque, et quels utilisateurs peuvent lire ce fichier.
    1. Votre serveur occupe déjà le port 8888 lorsqu'un second utilisateur lance la même commande. Par défaut, Jupyter essaie alors jusqu'à 50 ports voisins. Où aboutit le tunnel du second utilisateur, et que voit-il dans son navigateur ? Comment ce second utilisateur peut-il déterminer le port sur lequel écoute son propre serveur ?
    1. Sur votre ordinateur portable, un JupyterLab local que vous utilisez écoute déjà sur le port 8888 au moment où vous ouvrez le tunnel. Par défaut, `ssh` émet un simple avertissement lorsqu'il ne parvient pas à lier le port local, puis continue de tourner. Qu'atteint alors le navigateur à l'adresse `http://127.0.0.1:8888` ? La cellule `#interactive-development-identity` affiche `~` pour le répertoire personnel aussi bien sur l'ordinateur portable que sur le serveur. Quelle vérification permet de distinguer les deux machines ?
    1. Écrivez une procédure de connexion qui transforme chacune des collisions de (b) et de (c) en une erreur immédiatement visible.

<!--en:3fbc7f91-->
[Discussions](https://d2l.discourse.group/t/36841)

<!--en:d624b916-->
Notebooks : développement interactif local, état du noyau et GPU distants<br>**document et noyau · état hors séquence · redémarrer et tout exécuter · fichiers de verrouillage uv · débogage et chronométrage · tunnel SSH**

<!--en:9c6928f9-->
::: {.slide title="Pourquoi les notebooks interactifs créent un nouveau mode de défaillance"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:4793d92f-->
- **Puissance de l'état interactif :** maintenir en RAM ou en VRAM un jeu de données de plusieurs gigaoctets tout en itérant cellule par cellule sur les couches du modèle et les graphiques.

<!--en:410a8926-->
- **Danger de l'état persistant :** les liaisons de variables survivent aux cellules qui les ont créées – modifier ou supprimer une cellule n'efface pas ses effets de bord en mémoire.

<!--en:87a3e4df-->
- **Discipline fondamentale :** explorer de manière interactive cellule par cellule, mais toujours vérifier en rejouant l'intégralité du document dans un noyau vierge, selon l'ordre de lecture.

<!--en:3382e274-->
::: {.slide title="Le document et le noyau : deux ordres différents"}

<!--en:6c9ecd4b-->
[Modèle d'exécution]{.kicker}

<!--en:8fc8b16e-->
Un notebook se compose de deux éléments distincts dont l'état peut diverger au cours d'une séance d'édition :

<!--en:498e7af9-->
- **Le document (`.ipynb` / `.md`) :** stocke le texte, les cellules de code et les sorties enregistrées ordonnés **de haut en bas** – c'est ce qu'on lit, partage et valide dans Git.

<!--en:5ad32b09-->
- **Le noyau (processus actif) :** conserve les modules importés, les tenseurs, l'état des générateurs pseudo-aléatoires, les fichiers ouverts et les allocations GPU ordonnés selon l'**historique d'exécution** (`In [1]`, `In [2]`, $\dots$).

<!--en:0e3a5fcb-->
- **Bogue classique hors séquence :** exécuter d'abord un chargeur de données puis insérer *au-dessus* une cellule de modèle réussit dans le noyau actif (où `data` existe déjà), mais échoue avec `NameError` lors d'une exécution vierge de haut en bas.

<!--en:acf17bb4-->
::: {.slide title="État ordonné selon le document et compteurs d'exécution"}

<!--en:bc9989fc-->
[Dépendances d'état]{.kicker}

<!--en:9cdea087-->
L'état partagé entre cellules est bénin lorsque les dépendances s'écoulent strictement vers le bas, dans l'ordre de lecture :

<!--en:92442e92-->
- **Flux de données descendant :** la première cellule initialise un générateur NumPy et définit `samples` ; la seconde calcule `float(samples.mean())`.

<!--en:0bf927a5-->
- **Compteurs d'exécution (`In [k]`) :** enregistrent le numéro de séquence depuis le démarrage du noyau – ce sont des repères historiques, non un graphe de dépendances.

<!--en:f0d46a29-->
- **Structure défensive des cellules :** garder des cellules ciblées, séparer les définitions de fonctions pures des appels d'expériences à état, et passer explicitement les tenseurs plutôt que de modifier des variables globales d'une cellule à l'autre.

<!--en:b49fb1bb-->
::: {.slide title="Trois catégories d'état caché du noyau"}

<!--en:290c9dfa-->
[Risques pour la reproductibilité]{.kicker}

<!--en:64d4e4e9-->
- **1. Cellules exécutées hors séquence ou réexécutées :** exécuter une cellule située plus bas (`lr = 1e-4`) puis relancer une cellule d'entraînement située plus haut entraîne une dérive numérique silencieuse lors d'une réexécution vierge de haut en bas (`lr = 1e-2`).

<!--en:c61bff30-->
- **2. Auto-mutation sur place :** réexécuter deux fois `pixels = pixels / 255` met les données à l'échelle par $1/255^2$ en mode interactif, contre $1/255$ lors d'une exécution propre.

<!--en:935ce5c2-->
- **3. Cellules supprimées ou modifiées après exécution :** laissent en RAM des variables obsolètes (`NameError` à la réexécution) ou un code affiché qui ne correspond plus à sa sortie enregistrée.

<!--en:7845cd24-->
::: {.slide title="La règle d'or : redémarrer le noyau et exécuter toutes les cellules"}

<!--en:7433f6af-->
[Vérification]{.kicker}

<!--en:7283e7dc-->
- **Ce que détecte Redémarrer et tout exécuter :** arrête le processus Python, libère toute la RAM et la VRAM, et intercepte les `NameError` d'utilisation avant définition, les doubles mutations sur place et les modifications non réexécutées.

<!--en:6abf2858-->
- **Ce qui échappe encore à une exécution propre locale :** les fichiers de cache locaux non suivis (`features.npy`), les chemins personnels codés en dur (`/home/alice/...`) et les générateurs aléatoires sans graine fixée.

<!--en:a73dbafb-->
::: {.slide title="Environnements locaux déterministes avec les fichiers de verrouillage uv"}

<!--en:0ddb7167-->
[Configuration locale]{.kicker}

<!--en:49d4388a-->
- **Synchronisation exacte (`uv pip sync pylock.*.toml`) :** installe les dépendances figées et supprime les paquets parasites susceptibles de masquer des importations.

<!--en:7e479eef-->
- **Lancement verrouillé (`uv run --no-sync jupyter lab`) :** démarre JupyterLab sans résoudre à nouveau ni altérer l'environnement `.venv` verrouillé.

<!--en:4c286fc6-->
- **Serveur et noyau :** toujours vérifier que le noyau sélectionné dans le notebook pointe effectivement vers `.venv/bin/python`.

<!--en:03c5bcd3-->
::: {.slide title="Vérification de l'identité du noyau et du répertoire de travail"}

<!--en:90254c1f-->
[Vérification de l'environnement]{.kicker}

<!--en:ae298ce4-->
Avant de lancer des expériences ou de diagnostiquer des erreurs d'importation, exécuter une vérification d'identité concise en tête de notebook :

<!--en:f54e5487-->
- **Vérifier `sys.executable` :** confirme que le noyau actif du notebook pointe bien vers l'interpréteur Python de l'environnement virtuel verrouillé plutôt que vers un Python système global.

<!--en:c73ad559-->
- **Vérifier `os.getcwd()` :** confirme le répertoire de travail afin que les chemins relatifs des jeux de données (`../data`) soient correctement résolus.

<!--en:582a306c-->
- **Sortie respectueuse de la confidentialité :** remplacer le répertoire personnel par `~` et afficher `os.path.basename` évite de divulguer des identifiants personnels dans les sorties enregistrées sur Git.

<!--en:288f3c82-->
::: {.slide title="Travailler efficacement dans JupyterLab"}

<!--en:a11c5c4e-->
[Travail dans l'éditeur]{.kicker}

<!--en:33c1521c-->
- **Interrompre (`I, I`) ou redémarrer (`0, 0`) :** l'interruption stoppe une boucle bloquée tout en conservant la pile d'appels pour inspection ; le redémarrage efface l'état Python et libère la VRAM du GPU.

<!--en:2dbe9d9a-->
- **Gare aux noyaux GPU orphelins :** fermer un onglet du navigateur **ne tue pas le processus de son noyau** – un seul onglet oublié peut retenir indéfiniment de 10–20 GB de VRAM.

<!--en:f1559be7-->
- **Contrôle du panneau d'activité :** arrêter explicitement les noyaux inactifs dans la barre latérale **Terminaux et noyaux en cours d'exécution**.

<!--en:004f82f3-->
::: {.slide title="Passer des notebooks aux modules dans Visual Studio Code"}

<!--en:4015b11a-->
[Architecture de projet]{.kicker}

<!--en:9b035928-->
- **Séparer la logique réutilisable du récit :** déplacer les chargeurs de données testés, les classes de modèles et les fonctions de perte dans des modules `.py`, tout en réservant le notebook au récit, aux graphiques et aux études d'ablation.

<!--en:475c1f1e-->
- **Pourquoi les modules `.py` corrigent `DataLoader(num_workers > 0)` :** les processus de travail sous `spawn` (macOS/Windows) et `forkserver` (Linux avec Python 3.14+) importent les fonctions par chemin de module et échouent sur les définitions rattachées à `__main__` dans un notebook.

<!--en:839ec956-->
::: {.slide title="Débogage post-mortem avec %debug" only="pytorch"}

<!--en:b529ef09-->
[Diagnostic des erreurs]{.kicker}

<!--en:0dac5553-->
- **Inspection post-mortem immédiate :** lorsqu'une cellule lève une exception, exécuter `%debug` dans la cellule suivante ouvre `ipdb` directement dans le cadre de pile en échec avec tous les tenseurs locaux encore en mémoire.

<!--en:72f920ad-->
- **Points d'arrêt visuels :** placer des points d'arrêt directement sur les lignes des cellules dans JupyterLab ou Visual Studio Code pour inspecter pas à pas les formes des tenseurs et l'apparition de `NaN`.

<!--en:e839f228-->
- **Éviter les `try / except` trop larges :** intercepter l'erreur pour afficher `"failed"` détruit le cadre de pile requis par `%debug`.

<!--en:78003298-->
::: {.slide title="Débogage post-mortem avec %debug" only="jax"}

<!--en:b529ef09-2-->
[Diagnostic des erreurs]{.kicker}

<!--en:0dac5553-2-->
- **Inspection post-mortem immédiate :** lorsqu'une cellule lève une exception, exécuter `%debug` dans la cellule suivante ouvre `ipdb` directement dans le cadre de pile en échec avec tous les tenseurs locaux encore en mémoire.

<!--en:72f920ad-2-->
- **Points d'arrêt visuels :** placer des points d'arrêt directement sur les lignes des cellules dans JupyterLab ou Visual Studio Code pour inspecter pas à pas les formes des tenseurs et l'apparition de `NaN`.

<!--en:e839f228-2-->
- **Éviter les `try / except` trop larges :** intercepter l'erreur pour afficher `"failed"` détruit le cadre de pile requis par `%debug`.

<!--en:641a220c-->
::: {.slide title="Débogage post-mortem avec %debug" only="tensorflow"}

<!--en:b529ef09-3-->
[Diagnostic des erreurs]{.kicker}

<!--en:0dac5553-3-->
- **Inspection post-mortem immédiate :** lorsqu'une cellule lève une exception, exécuter `%debug` dans la cellule suivante ouvre `ipdb` directement dans le cadre de pile en échec avec tous les tenseurs locaux encore en mémoire.

<!--en:72f920ad-3-->
- **Points d'arrêt visuels :** placer des points d'arrêt directement sur les lignes des cellules dans JupyterLab ou Visual Studio Code pour inspecter pas à pas les formes des tenseurs et l'apparition de `NaN`.

<!--en:e839f228-3-->
- **Éviter les `try / except` trop larges :** intercepter l'erreur pour afficher `"failed"` détruit le cadre de pile requis par `%debug`.

<!--en:e613a654-->
::: {.slide title="Débogage post-mortem avec %debug" only="mxnet"}

<!--en:b529ef09-4-->
[Diagnostic des erreurs]{.kicker}

<!--en:0dac5553-4-->
- **Inspection post-mortem immédiate :** lorsqu'une cellule lève une exception, exécuter `%debug` dans la cellule suivante ouvre `ipdb` directement dans le cadre de pile en échec avec tous les tenseurs locaux encore en mémoire.

<!--en:72f920ad-4-->
- **Points d'arrêt visuels :** placer des points d'arrêt directement sur les lignes des cellules dans JupyterLab ou Visual Studio Code pour inspecter pas à pas les formes des tenseurs et l'apparition de `NaN`.

<!--en:e839f228-4-->
- **Éviter les `try / except` trop larges :** intercepter l'erreur pour afficher `"failed"` détruit le cadre de pile requis par `%debug`.

<!--en:5223c18c-->
::: {.slide title="Micro-évaluation avec %timeit et pièges de l'asynchronisme GPU"}

<!--en:dd8ecd62-->
[Mesure des performances]{.kicker}

<!--en:c465e032-->
La commande magique `%timeit` d'IPython exécute automatiquement des tours de préchauffage et plusieurs boucles pour mesurer de façon fiable les opérations rapides côté hôte :

<!--en:f555b751-->
- **Chronométrage côté hôte et côté accélérateur :** sur des tableaux CPU (`values @ values`), `%timeit` mesure le temps réel d'achèvement des calculs arithmétiques.

<!--en:f821971a-->
- **Le piège de la soumission GPU asynchrone :** les lancements de noyaux CUDA et XLA rendent *immédiatement* la main à Python après la mise en file d'attente du travail sur le flux du périphérique.

<!--en:37669fd2-->
- **Trois règles pour chronométrer un GPU :**
  1. Préchauffer d'abord afin d'exclure la compilation JIT/CUDA.
  2. Synchroniser explicitement (`torch.cuda.synchronize()` ou `.block_until_ready()`) avant d'arrêter le chronomètre.
  3. Consigner les formes des tenseurs, le type de données, le nom du périphérique et les versions des bibliothèques avec chaque mesure.

<!--en:db61259f-->
::: {.slide title="Développement sur GPU distant à travers les couches de processus"}

<!--en:5672dacf-->
[Architecture distante]{.kicker}

<!--en:083c8937-->
L'interface du navigateur ou de l'éditeur, le serveur Jupyter, le noyau Python et le GPU n'ont pas besoin de résider sur la même machine physique :

<!--en:e57bc481-->
- **Architecture découplée :** un ordinateur portable léger exécute l'interface du navigateur ou le client Visual Studio Code tandis que le serveur de notebooks et le noyau tournent directement sur une station de travail distante ou une machine virtuelle en nuage reliée au GPU.

<!--en:b2f65c4c-->
- **Où s'exécute réellement le code :** les tenseurs et la mémoire GPU appartiennent au **processus du noyau distant**. Avec Remote SSH dans Visual Studio Code, toujours vérifier que la barre d'état affiche **SSH** avant de sélectionner l'interpréteur Python – un noyau local sur l'ordinateur portable ne voit pas le GPU distant.

<!--en:ae36ea61-->
::: {.slide title="Accès distant sécurisé par redirection de port SSH"}

<!--en:8effa457-->
[Sécurité réseau et multi-utilisateur]{.kicker}

<!--en:c90594e2-->
- **Ne jamais écouter sur `--ip 0.0.0.0` :** quiconque atteint un port Jupyter exposé peut exécuter des commandes shell arbitraires sous le compte correspondant ; toujours lier `--ip 127.0.0.1` et passer par un tunnel SSH (`ssh -N -L`).

<!--en:019657af-->
- **Collisions de ports distants et locaux :** sur un serveur partagé, le port `8888` peut déjà appartenir à un collègue (rejet du jeton) ou au serveur local de l'ordinateur portable ; choisir un port distinct et activer `-o ExitOnForwardFailure=yes`.

<!--en:4cec6655-->
::: {.slide title="Vérification des acquis : état du noyau et chronométrage distant"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:21e8ffa4-->
Examiner ces trois questions diagnostiques :

<!--en:93c420ab-->
1. Un notebook enregistré de 3 cellules affiche les compteurs d'exécution `In [3]`, `In [8]`, `In [9]`. Cela prouve-t-il que les sorties sont irreproductibles, et des compteurs `In [1]`, `In [2]`, `In [3]` garantiraient-ils la reproductibilité ?

<!--en:6b470755-->
2. On chronomètre une multiplication matricielle BF16 de taille $8192 \times 8192$ sur une RTX 4090 avec `time.perf_counter()` sans synchronisation du périphérique et l'on observe $25\,\mu\text{s}$. Pourquoi est-ce physiquement impossible ?

<!--en:16e703aa-->
3. Avant de valider un notebook terminé dans Git, quelles sont les cinq vérifications indispensables avant le partage ?

<!--en:557b98b6-->
**Réponses :**

<!--en:01374477-->
1. Les écarts (`3, 8, 9`) montrent que des cellules ont été réexécutées ou supprimées, ce qui *alerte* sur un éventuel état caché sans prouver que les sorties sont erronées ; inversement, `1, 2, 3` **ne garantit toujours pas la reproductibilité** si une cellule a été modifiée *après* son exécution. Seul un **Redémarrer et tout exécuter** complet confirme la concordance.

<!--en:1941631b-->
2. Un produit matriciel $8192^3$ exige $2 \times 8192^3 \approx 1.1 \times 10^{12}\text{ FLOPs}$. En $25\,\mu\text{s}$, cela impliquerait $44{,}000\text{ TFLOP/s}$ ($\sim 270\times$ la crête bf16 de la 4090 à $165\text{ TFLOP/s}$) – la mesure ne capte que le **surcoût de lancement du noyau CUDA côté hôte**, et non l'exécution sur le GPU.

<!--en:fffd59b0-->
3. (i) Redémarrer et tout exécuter ; (ii) aucun chemin personnel ni téléchargement non consigné ; (iii) expurger les secrets et jetons d'accès des sorties ; (iv) élaguer les journaux de progression verbeux ; (v) consigner l'environnement logiciel et le matériel.

<!--en:da08c547-->
::: {.slide title="Résumé : développement interactif reproductible"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:ef880b34-->
- **Reproductibilité et environnement :** toujours exécuter **Redémarrer le noyau et exécuter toutes les cellules**, figer les dépendances avec `uv pip sync` et vérifier `sys.executable` dès la cellule 1.

<!--en:62e2bb23-->
- **Discipline des ressources et du chronométrage :** arrêter les noyaux GPU orphelins dans le panneau **En cours d'exécution** de JupyterLab, et synchroniser les flux GPU avant d'arrêter les chronomètres de test.

<!--en:f90b0e06-->
- **Sécurité à distance :** lier Jupyter à `127.0.0.1` et établir un tunnel SSH avec `ExitOnForwardFailure=yes` ou passer par Remote SSH dans Visual Studio Code.
