<!--en:a04bc782-->
# Installation

<!--en:8f3faf64-->
Pour tirer pleinement parti de cet ouvrage, il vous faut exécuter le code, le modifier et l'expérimenter par vous-même. Chaque chapitre est disponible sous la forme d'un notebook Jupyter exécutable. Afin de rendre l'installation locale aussi fluide que possible, nous distribuons une archive `.zip` autonome pour chaque framework pris en charge (accessible depuis le menu **Notebooks** en haut de la page). Chaque archive regroupe les notebooks, déjà garnis de leurs sorties et figures enregistrées pour que vous puissiez les parcourir immédiatement, ainsi que le code source correspondant de la bibliothèque `d2l` et des fichiers de verrouillage [uv](https://docs.astral.sh/uv/) figés pour les environnements CPU et GPU.

<!--en:2e4f21f8-->
S'il est possible de lire les sorties précalculées dans les notebooks sans installer la moindre bibliothèque d'apprentissage profond, exécuter et modifier le code requiert Python, JupyterLab et le framework de votre choix. Les fichiers de verrouillage `uv` fournis installent en deux commandes un environnement complet et testé.

<!--en:c640e612-->
## Choix d'un framework

<!--en:f8172ba1-->
Si vous n'avez pas encore de préférence marquée, nous vous recommandons de commencer avec **PyTorch**, le seul framework qui couvre l'intégralité des chapitres du livre. Les parties Fondamentaux (du :numref:`chap_preliminaries` au :numref:`chap_rnn`), Modèles d'images (:numref:`chap_cv`), Mathématiques pour l'apprentissage profond (du :numref:`chap_mdl-linear-algebra` au :numref:`chap_mdl-dynamics`) et Outils pour l'apprentissage profond (:numref:`chap_appendix_tools`) sont implémentées dans les quatre frameworks (PyTorch, JAX, TensorFlow et MXNet). La partie Sujets avancés (du :numref:`chap_optimization` au :numref:`chap_diffusion`) est implémentée en PyTorch et JAX[, et la partie Modèles de langage (à partir du :numref:`chap_lm_pretrained`) est implémentée en PyTorch]{.content-visible when-profile="staging"}.

<!--en:654dccbc-->
Vous n'avez pas besoin de matériel spécialisé pour débuter : les premiers chapitres s'exécutent aisément sur le CPU de n'importe quel ordinateur portable récent. Un GPU devient précieux par la suite, lorsque nous entraînons de plus grands réseaux convolutifs, des transformeurs et des modèles génératifs.

<!--en:1be28c09-->
Les archives téléchargeables de notebooks correspondent à l'édition publiée du livre sur ce site web. Si vous souhaitez explorer les tout derniers fichiers sources, les scripts de construction ou les environnements de développement, vous pouvez également cloner directement le dépôt depuis [GitHub](https://github.com/smolix/d2l-neu) :

<!--en:0d8b8cd0-->
Pour simplement lire et exécuter les notebooks, l'archive `.zip` propre à chaque framework est toutefois bien plus légère et nécessite beaucoup moins de dépendances de construction.

<!--en:129dda44-->
## Installation de `uv`

<!--en:15759085-->
Nous utilisons [uv](https://docs.astral.sh/uv/getting-started/installation/) pour gérer à la fois l'interpréteur Python et les dépendances logicielles des notebooks ; vous n'avez donc besoin ni de Conda ni d'une installation Python préalable. Sous macOS ou Linux, installez `uv` à l'aide de son installateur autonome (ou du gestionnaire de paquets de votre système) :

<!--en:966ef21a-->
Sous Windows PowerShell, exécutez :

<!--en:42b16734-->
Si l'installateur met à jour votre variable `PATH`, ouvrez une nouvelle fenêtre de terminal et vérifiez que `uv` est bien accessible :

<!--en:37e592a4-->
Nos environnements de notebooks ciblent Python 3.12 ; si Python 3.12 n'est pas encore présent sur votre machine, `uv` téléchargera et gérera automatiquement un interpréteur isolé.

<!--en:b554221e-->
## Téléchargement et décompression des notebooks

<!--en:10e19672-->
Téléchargez l'archive correspondant au framework choisi depuis le menu **Notebooks** en haut de la page, puis extrayez-la. Par exemple, pour décompresser l'archive PyTorch sous macOS ou Linux, exécutez les commandes suivantes dans votre répertoire de téléchargement :

<!--en:94faaf8b-->
Sous Windows, vous pouvez extraire l'archive `.zip` avec l'Explorateur de fichiers ou PowerShell. Exécutez toutes les commandes suivantes depuis l'intérieur du dossier extrait, qui contient `pyproject.toml`, le code source du paquet `d2l/` et les fichiers de verrouillage `uv`.

<!--en:a6ea99ac-->
## Configuration d'un environnement CPU

<!--en:3f68b305-->
Nous vous conseillons de commencer par l'environnement CPU afin de valider rapidement votre installation. Dans le répertoire extrait des notebooks, créez un environnement virtuel Python 3.12 isolé et synchronisez-le avec le fichier de verrouillage CPU figé :

<!--en:0ebc3709-->
Si vous exécutez MXNet sur un Mac doté d'une puce Apple Silicon, synchronisez plutôt votre environnement avec son fichier de verrouillage macOS dédié :

<!--en:ea000e91-->
Pour MXNet sous Linux, `pylock.cpu.toml` utilise le paquet binaire Linux `x86-64` distribué avec notre [version maintenue MXNet 2.0](https://github.com/smolix/mxnet/releases/tag/mxnet-2.0.0.zombie.1). Notez que les compilations de MXNet ne sont disponibles que pour Linux (`x86-64`) et macOS (Apple Silicon) ; sous Windows, veuillez utiliser PyTorch, JAX ou TensorFlow, ou exécuter les notebooks dans un environnement hébergé dans le nuage. Pour PyTorch, JAX et TensorFlow, `pylock.cpu.toml` sélectionne automatiquement les paquets adaptés à votre système d'exploitation et à votre architecture.

<!--en:4d95a546-->
Une fois l'environnement synchronisé, lancez JupyterLab :

<!--en:28f23ec3-->
JupyterLab ouvre normalement de lui-même un onglet dans votre navigateur web par défaut ; si tel n'est pas le cas, copiez-collez l'URL locale `http://localhost:...` affichée dans votre terminal. L'option `--no-sync` indique à `uv` de s'exécuter directement dans l'environnement CPU ou GPU exact que vous venez de synchroniser avec `uv pip sync`.

<!--en:0c4d418d-->
Pour la partie Modèles de langage (à partir du :numref:`chap_lm_pretrained`), l'archive PyTorch (`d2l-pytorch.zip`) comprend également `pylock.lm-cpu.toml` et `pylock.lm-gpu.toml`, qui ajoutent `transformers` et `accelerate` de Hugging Face, le client OpenAI ainsi que des bibliothèques de recherche documentaire et de préparation de données par-dessus PyTorch. Conservez ces dépendances supplémentaires dans un environnement virtuel `.venv-lm` distinct afin que l'environnement principal `.venv` reste léger :

<!--en:ecf475a5-->
## Configuration d'un environnement GPU

<!--en:48c6eb2f-->
Les fichiers de verrouillage GPU fournis reproduisent les environnements à accélération matérielle utilisés pour exécuter cet ouvrage. Ils ciblent des machines Linux (`x86-64`) équipées d'un GPU NVIDIA. Avant d'installer l'environnement GPU, vérifiez que votre pilote NVIDIA est actif et reconnu :

<!--en:8c2464eb-->
Depuis le répertoire extrait des notebooks, créez l'environnement virtuel (si ce n'est déjà fait) et synchronisez-le avec le fichier de verrouillage GPU :

<!--en:a65ba9af-->
Il n'est pas nécessaire de créer un environnement virtuel séparé pour passer du CPU au GPU : exécuter `uv pip sync pylock.gpu.toml` dans un environnement existant remplace proprement les paquets CPU par leurs équivalents GPU (et, de même, `VIRTUAL_ENV=.venv-lm uv pip sync pylock.lm-gpu.toml` met à niveau l'environnement Modèles de langage de l'archive PyTorch). Les fichiers de verrouillage GPU figent les piles logicielles d'accélération suivantes :

<!--en:92d52e20-->
* **PyTorch :** paquets binaires CUDA 12.8.

<!--en:17405190-->
* **JAX :** la distribution pip CUDA 12.

<!--en:30a2aa80-->
* **TensorFlow :** la distribution `and-cuda` accompagnée de ses bibliothèques CUDA embarquées.

<!--en:aab96f43-->
* **MXNet :** la compilation CUDA 13.3 maintenue sur `smolix/mxnet`.

<!--en:47e45ce5-->
Comme les piles logicielles GPU dépendent de votre système d'exploitation, du pilote du noyau et de l'architecture de votre carte graphique, le fichier de verrouillage figé peut occasionnellement s'écarter des besoins propres à votre machine. Si `pylock.gpu.toml` ne correspond pas à votre matériel ou à votre système, consultez le guide d'installation officiel de [PyTorch](https://pytorch.org/get-started/locally/), [JAX](https://docs.jax.dev/en/latest/installation.html) ou [TensorFlow](https://www.tensorflow.org/install/pip). Vous pouvez toujours utiliser le fichier de verrouillage CPU pour les premiers chapitres, puis basculer vers un notebook hébergé (:numref:`sec_hosted_notebooks`) ou une instance GPU dans le nuage (:numref:`sec_cloud_instances`) lorsque vous aborderez les chapitres plus exigeants en calcul plus loin dans le livre.

<!--en:707e075f-->
## Vérification de l'installation

<!--en:6f9cdc79-->
Vous pouvez vérifier en une ligne de commande que votre framework est correctement installé et savoir s'il détecte un accélérateur GPU :

<!--en:a63a46cd-->
Sur une installation limitée au CPU, la seconde ligne affiche `False` ; lorsqu'un GPU NVIDIA est disponible, elle affiche `True`.

<!--en:0099091a-->
Sur une installation limitée au CPU, `jax.devices()` indique un unique périphérique CPU ; lorsqu'un GPU NVIDIA est disponible, la commande énumère vos périphériques GPU.

<!--en:1bb1e073-->
Sur une installation limitée au CPU, `list_physical_devices('GPU')` renvoie une liste vide `[]` ; lorsqu'un GPU NVIDIA est disponible, elle énumère vos périphériques GPU.

<!--en:f897c06d-->
Sur une installation limitée au CPU, `num_gpus()` affiche `0` ; lorsqu'un GPU NVIDIA est disponible, elle affiche le nombre de GPU détectés.

<!--en:4f53fce8-->
## Les importations standard

<!--en:3befd324-->
Chaque notebook de cet ouvrage s'ouvre sur une cellule de préambule standard qui importe le module intégré `math` de Python pour les fonctions et constantes scalaires, NumPy sous son alias usuel `np` pour les tableaux sur CPU, le framework d'apprentissage profond lui-même, ainsi que le moteur correspondant de notre bibliothèque compagnon sous le nom `d2l` :

<!--en:e45921e3-->
Ici, `torch` est le paquet central de PyTorch. Son module `nn` fournit les couches de réseaux de neurones et les fonctions de perte sous forme de classes à état, tandis que `F` (`torch.nn.functional`) expose les opérations correspondantes sous forme de fonctions sans état telles que `F.relu` et `F.cross_entropy`.

<!--en:f0b6ed27-->
Ici, `jax` fournit les transformations de fonctions (telles que `jax.grad` et `jax.jit`) ainsi que la gestion explicite des clés PRNG, tandis que `jnp` expose son interface de tableaux compatible avec NumPy et accélérée matériellement. Nous construisons les couches et modèles de réseau de neurones à l'aide du module `nnx` de Flax et les entraînons avec les optimiseurs et programmes de taux d'apprentissage de `optax`.

<!--en:037884d1-->
Ici, TensorFlow est importé sous son alias habituel `tf`, ses couches de réseaux de neurones et abstractions de modèles de haut niveau résidant dans `tf.keras`.

<!--en:2055c50f-->
Comme le module de tableaux de MXNet reprend l'API de NumPy, nous l'importons sous le nom `mnp` afin que `np` désigne sans ambiguïté le NumPy standard. Le module `npx` ajoute des extensions propres à l'apprentissage profond, `autograd` enregistre les graphes de calcul pour la différentiation automatique, `gluon` et `nn` fournissent les couches de réseau de neurones, et `init` procure les initialiseurs de paramètres. L'appel à `npx.set_np()` active la sémantique de tableaux compatible avec NumPy dans MXNet.

<!--en:db60fd12-->
La dernière importation associe le moteur correspondant du paquet compagnon du livre au nom uniforme `d2l`. Chaque fois qu'une section définit et explique une fonction ou une classe auxiliaire réutilisable marquée par `#@save`, celle-ci est exportée dans `d2l` afin que les chapitres ultérieurs puissent l'appeler directement sans en répéter la définition.

<!--en:86174fac-->
Pour ne pas surcharger l'ouvrage, nous n'imprimons cette cellule d'importation standard qu'une seule fois, ici même. Les notebooks Jupyter téléchargeables et hébergés l'incluent en tête de chaque fichier afin que chaque notebook puisse s'exécuter de manière autonome, tandis que les éditions web et PDF entament directement chaque section par le code propre au sujet traité. Lorsqu'un notebook requiert une bibliothèque supplémentaire (comme Gymnasium dans les chapitres d'apprentissage par renforcement) ou doit configurer des options de compilation avant d'initialiser le framework, nous affichons explicitement cette cellule de configuration additionnelle. Le tracé des graphiques n'exige aucun code préparatoire particulier : Jupyter affiche par défaut les figures en ligne.

<!--en:068ea902-->
## Données, modèles et espace disque

<!--en:0663fe11-->
Bien que l'archive `.zip` des notebooks contienne l'ensemble des notebooks, des sorties précalculées et des figures, elle n'embarque ni les volumineux jeux de données d'entraînement ni les poids des modèles préentraînés. Les notebooks téléchargent automatiquement ces ressources lors de leur première utilisation et les conservent dans un répertoire local de mémoire cache. Vous pouvez ainsi lire les notebooks et inspecter leurs sorties enregistrées entièrement hors ligne, mais l'exécution des notebooks dépendant de jeux de données nécessite une connexion internet active et de l'espace disque supplémentaire.

<!--en:a9822b41-->
Gardez enfin à l'esprit que certains chapitres avancés plus loin dans l'ouvrage exigent davantage de mémoire ou de puissance de calcul que n'en offre un ordinateur portable ordinaire. Commencez avec l'environnement CPU pour les chapitres fondamentaux, puis passez à un GPU local ou à une machine dans le nuage dès que la charge de calcul l'impose. Si vous envisagez d'acquérir du matériel dédié à l'apprentissage profond, la :numref:`sec_hardware_buyers` propose des repères pratiques sur les critères à privilégier.
