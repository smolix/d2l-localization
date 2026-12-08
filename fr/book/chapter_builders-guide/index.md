<!--en:f5b9081b-->
# Calcul

<!--en:d5436961-->
Jusqu'à présent, nous nous sommes appuyés sur les frameworks pour gérer en coulisses la construction des modèles, les paramètres, l'initialisation et l'exécution sur périphérique. Passer de prototypes d'apprentissage à des systèmes à l'échelle de la production impose d'ouvrir cette boîte noire. L'entraînement d'un modèle de langage à 8 milliards de paramètres en virgule flottante 32 bits avec Adam exige 128 GB de paramètres, de gradients et d'état d'optimiseur avant même de stocker une seule activation, et s'exécute sur des milliers de GPU où les pannes matérielles interrompent le calcul toutes les quelques heures. À cette échelle, comprendre comment les frameworks représentent, initialisent, évaluent et sauvegardent les modèles devient essentiel.

<!--en:6ddf6de1-->
Tout ce chapitre repose sur une structure de données centrale : un réseau de neurones est un *arbre de modules* dont les feuilles contiennent son *état* (paramètres entraînables comme tampons fixes), chacun désigné par son chemin depuis la racine. La première moitié du chapitre développe cette abstraction structurelle et montre comment les opérations du framework la parcourent. Nous commençons par les hiérarchies de modules, l'enregistrement dans les conteneurs, les connexions résiduelles directes, l'inférence différée des formes et les constructeurs pilotés par configuration (:numref:`sec_model_construction`), puis nous ouvrons l'arbre d'état afin de séparer les paramètres entraînables des tampons non entraînables, d'établir le plancher mémoire de 16 octets par paramètre de l'entraînement fp32 avec Adam, de compter les paramètres sans allouer de stockage et de lier ou figer des poids (:numref:`sec_parameters`). Ensuite, nous passons des règles de variance par couche à l'initialisation sur l'arbre complet et sur les réseaux résiduels, en montrant pourquoi des branches résiduelles non rééchelonnées amplifient la variance des activations en $(1 + g^2)^N$ et comment une mise à l'échelle de la projection de sortie par $1/\sqrt{N}$ ou à zéro stabilise les empilements profonds (:numref:`sec_init_param`), avant d'étendre le framework avec des couches sans état, des couches paramétrées (`RMSNorm`), des couches à tampons fixes (`RandomFeatures`) et des règles de passe arrière personnalisées via l'estimateur direct (:numref:`sec_custom_layer`).

<!--en:9959aaf9-->
La seconde moitié passe de la structure du modèle à la représentation numérique, à la persistance, à l'exécution matérielle et au diagnostic. Nous comparons fp32, fp16 et bf16 en expliquant pourquoi des poids sur 16 bits effacent par arrondi les petites mises à jour et comment l'entraînement en précision mixte associe des poids maîtres en fp32 à un calcul en 16 bits ainsi qu'à la mise à l'échelle de la perte en fp16 (:numref:`sec_numerics`). Nous opposons ensuite les archives `pickle` non sûres aux fichiers `safetensors` exempts de code exécutable, construisons des points de contrôle d'entraînement atomiques en cinq parties capables de reprendre bit à bit, et inspectons les clés manquantes ou inattendues lors du chargement d'architectures préentraînées (:numref:`sec_read_write`). Enfin, nous plaçons les tenseurs et les modèles sur GPU, chronométrons avec rigueur les files de commandes asynchrones, analysons en détail la mémoire GPU conjointement avec la sauvegarde sélective des activations en $O(\sqrt{K})$ (:numref:`sec_use_gpu`), et combinons le contrôle des graines pseudo-aléatoires et le déterminisme GPU avec des crochets (hooks) non intrusifs sur les passes avant et arrière (:numref:`sec_repro`).

<!--en:5dd576ec-->
## Ressources et lectures complémentaires {.unnumbered}

<!--en:a64691d2-->
Les ressources ci-dessous accompagnent les sections de ce chapitre ; chacune indique la section à laquelle elle se rapporte. Toutes sont librement accessibles en ligne, sauf mention contraire.

<!--en:f3e47eb0-->
**Ouvrages**

<!--en:d3974bde-->
- [Deep Learning with PyTorch (Stevens, Antiga & Viehmann)](https://web.archive.org/web/20211012030609/https://pytorch.org/assets/deep-learning/Deep-Learning-with-PyTorch.pdf) : PDF gratuit proposé par l'équipe PyTorch (copie archivée) ; la partie 1 couvre les tenseurs, le stockage, la différenciation automatique et `nn.Module` au même niveau de détail que la :numref:`sec_model_construction` et la :numref:`sec_parameters`.

<!--en:d790fd9e-->
- [Machine Learning Systems (Vijay Janapa Reddi)](https://mlsysbook.ai/) : ouvrage gratuit en ligne offrant la perspective système autour de ce chapitre, couvrant les frameworks, les pipelines de données, l'infrastructure d'entraînement et le déploiement efficace (:numref:`sec_use_gpu`, :numref:`sec_repro`).

<!--en:51311a3d-->
**Cours et conférences vidéo**

<!--en:c7ced7f4-->
- [CMU 10-414/714: Deep Learning Systems (Chen & Kolter)](https://dlsyscourse.org/) : cours et travaux pratiques gratuits au fil desquels les étudiants construisent « needle », un framework miniature doté de différenciation automatique, de modules, d'initialisation et de prise en charge GPU (:numref:`sec_model_construction`, :numref:`sec_init_param`, :numref:`sec_use_gpu`).

<!--en:7dee2f99-->
- [Neural Networks: Zero to Hero (Andrej Karpathy)](https://karpathy.ai/zero-to-hero.html) : série vidéo gratuite construisant de zéro en Python pur la différenciation automatique, les modules et les boucles d'entraînement (:numref:`sec_model_construction`, :numref:`sec_custom_layer`).

<!--en:b066c45d-->
- [fast.ai Part 2: Deep Learning Foundations (Howard et al.)](https://course.fast.ai/Lessons/part2.html) : cours gratuit reconstruisant un framework d'entraînement à partir des opérations tensorielles élémentaires, incluant les modules, l'initialisation et la précision mixte (:numref:`sec_model_construction`, :numref:`sec_init_param`, :numref:`sec_numerics`).

<!--en:b24c3731-->
**Tutoriels, notes techniques et supports interactifs**

<!--en:84cbfaef-->
- [PyTorch internals (Edward Yang)](http://blog.ezyang.com/2019/05/pytorch-internals/) : visite guidée des tenseurs, des pas mémoire (strides), du mécanisme de répartition et de la différenciation automatique au cœur de PyTorch, un cran plus bas que la :numref:`sec_model_construction`.

<!--en:565210e5-->
- [JAX: The Sharp Bits](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html) : fonctions pures, clés PRNG explicites et contraintes de compilation à la volée, résumant la conception fonctionnelle de JAX sous la forme d'une liste de pièges pratiques (:numref:`sec_parameters`, :numref:`sec_repro`).

<!--en:599e8531-->
- [Train With Mixed Precision (NVIDIA)](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html) : le guide constructeur consacré à l'arithmétique fp16/bf16 et à la mise à l'échelle de la perte, dont la :numref:`sec_numerics` synthétise l'essentiel.

<!--en:57c07d87-->
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic (David Goldberg)](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html) : la référence classique sous-jacente à toutes les questions d'arrondi et de dépassement de capacité de la :numref:`sec_numerics`.

<!--en:3dcc9c62-->
- [Making Deep Learning Go Brrrr From First Principles (Horace He)](https://horace.io/brrr_intro.html) : analyse à partir des premiers principes de l'apprentissage profond articulant calcul, bande passante mémoire et surcoût des frameworks (:numref:`sec_use_gpu`).

<!--en:d8f41a16-->
- [safetensors (Hugging Face)](https://huggingface.co/docs/safetensors/index) : le format de fichier permettant de partager des poids sans exécuter de code au chargement, et les raisons pour lesquelles il a remplacé les points de contrôle fondés sur pickle (:numref:`sec_read_write`).

<!--en:00a668af-->
- [Reproducibility (PyTorch notes)](https://pytorch.org/docs/stable/notes/randomness.html) : options de déterminisme, coûts associés en performance et limites inhérentes, en complément de la :numref:`sec_repro`.

<!--en:d63f4e40-->
**Articles fondateurs**

<!--en:6dad5c08-->
- [Automatic Differentiation in Machine Learning: a Survey (Baydin, Pearlmutter, Radul & Siskind, 2018, *JMLR*)](https://jmlr.org/papers/v18/17-468.html) : l'article de synthèse de référence en apprentissage automatique sur la différenciation automatique en modes direct et inverse, l'algorithme derrière chaque gradient personnalisé de la :numref:`sec_custom_layer`.

<!--en:f8791fdd-->
- [Mixed Precision Training (Micikevicius et al., 2018)](https://arxiv.org/abs/1710.03740) : l'article à l'origine de la recette associant fp16, poids maîtres et mise à l'échelle de la perte exposée à la :numref:`sec_numerics`.

<!--en:303a71d3-->
- [PyTorch: An Imperative Style, High-Performance Deep Learning Library (Paszke et al., 2019)](https://arxiv.org/abs/1912.01703) : les choix de conception (exécution immédiate, différenciation automatique, allocateur à cache) d'une bibliothèque d'apprentissage profond impérative telle qu'employée à la :numref:`sec_model_construction` et à la :numref:`sec_use_gpu`.

<!--en:8c19e674-->
Calcul en apprentissage profond : du prototype aux systèmes en production<br>**arbres de modules · état des paramètres · initialisation · couches personnalisées · formats numériques · points de contrôle · GPU · reproductibilité**

<!--en:7ca5d243-->
::: {.slide title="Passer d'un MLP à 4 tableaux à un modèle de fondation 8B"}

<!--en:961550ab-->
[Le défi système]{.kicker}

<!--en:f970f620-->
- **Capacité mémoire (plancher de `128 GB`) :** stocker 8B de poids occupe `16 GB` en `bfloat16`, mais l'entraînement avec Adam en `float32` exige `128 GB` de paramètres, de gradients et de moments d'optimiseur avant même de calculer une seule activation.

<!--en:c3e2c46f-->
- **Stabilité numérique et précision :** des branches résiduelles non rééchelonnées multiplient la variance des activations par $2^{32}$ sur 32 blocs, tandis que des poids 16 bits effacent silencieusement par arrondi les petites mises à jour.

<!--en:075308b7-->
- **Tolérance aux pannes, sécurité et GPU asynchrones :** points de contrôle atomiques (`96 GB`), risque d'exécution de code arbitraire de `pickle` face à `safetensors`, chronomètres GPU synchronisés et crochets de couches non intrusifs.

<!--en:798ec937-->
::: {.slide title="L'abstraction unificatrice : un modèle est un arbre de modules"}

<!--en:fc6976eb-->
[Modèle mental central]{.kicker}

<!--en:127806f1-->
- **Adressage structuré par chemin :** chaque paramètre et chaque tampon non entraînable est identifié de manière unique par son chemin depuis le module racine (p. ex. bloc 1, couche 0, poids).

<!--en:c82ab8fd-->
- **Parcours d'arbre unifiés :** configuration de l'optimiseur, initialisation, sérialisation `safetensors`, conversion de dtype, placement sur GPU et crochets parcourent tous récursivement les sous-modules enregistrés.

<!--en:d30ce925-->
- **Invariant d'enregistrement silencieux :** toute couche ou tout tenseur stocké dans un attribut ou une liste Python ordinaire hors du registre du module reste invisible pour les optimiseurs, les points de contrôle et les GPU.

<!--en:347e847f-->
::: {.slide title="Feuille de route du chapitre §{num:chap_computation} : architecture, état et exécution"}

<!--en:8b8a96b7-->
[Feuille de route architecturale et système]{.kicker}

<!--en:e20c1d9c-->
- **Structure et état du modèle (§§{sec_model_construction}–§{num:sec_custom_layer}) :** arbres de modules et enregistrement via `__setattr__`, plancher de $16\text{ B/param}$ pour Adam en `fp32`, liaison des poids, contrôle de la variance résiduelle $(1+g^2)^N$ ($g = 1/\sqrt{N}$), `RMSNorm`, tampons fixes et estimateur direct.

<!--en:392bb4e2-->
- **Précision, E/S et matériel (§§{sec_numerics}–§{num:sec_repro}) :** poids maîtres `fp32` avec calcul `bf16`/`fp16`, `safetensors` sans copie et points de contrôle atomiques en 5 parties, files GPU asynchrones, sauvegarde sélective des activations en $O(\sqrt{K})$, graines PRNG et crochets avant/arrière.

<!--en:5b6075a6-->
::: {.slide title="Repères quantitatifs fil rouge du chapitre"}

<!--en:418d9f93-->
[Ancrages quantitatifs]{.kicker}

<!--en:84dc51a2-->
- **Échelle des paramètres et de la mémoire (§§{sec_model_construction}–§{num:sec_parameters}, §{sec_numerics}) :** perceptron multicouche résiduel jouet à 4 blocs ($729{,}866$ paramètres) face à Llama 3 8B ($291$ tenseurs, `16 GB` en inférence `bf16`, plancher d'entraînement `128 GB` avec Adam en `fp32`).

<!--en:18c93e45-->
- **Stabilité du signal et E/S (§{sec_init_param}, §{sec_read_write}) :** $g = 1/\sqrt{N}$ plafonne la croissance de l'écart-type sur 32 blocs à $\sqrt{e} \approx 1.65\times$ (contre $65{,}536\times$ sans mise à l'échelle) ; des points de contrôle de `96 GB` en 5 parties reprennent bit à bit.

<!--en:7b14e43e-->
- **Mémoire des activations (§{sec_use_gpu}) :** segmenter $K = 16$ blocs par paquets de $s = \sqrt{K} = 4$ ramène la RAM de crête d'un pas de $1.1\text{ GiB} \to 0.45\text{ GiB}$.

<!--en:15d021a2-->
::: {.slide title="Comment parcourir ce chapitre"}

<!--en:72fdbd10-->
[Guide d'étude et d'ingénierie]{.kicker}

<!--en:5ba38583-->
Chaque section associe du code multi-framework exécutable à des diagnostics système qui préviennent les défaillances silencieuses à l'entraînement :

<!--en:93729ff5-->
- **Parcours essentiel :** lire **§{sec_model_construction}–§{sec_init_param}** pour maîtriser l'enregistrement des modules, la comptabilité des paramètres et tampons ainsi que la mise à l'échelle de la variance résiduelle, puis **§{sec_numerics}–§{sec_use_gpu}** pour la précision mixte, les points de contrôle sûrs et la gestion mémoire GPU.

<!--en:39e92d3c-->
- **Spécificités par framework :** examiner attentivement la gestion des conteneurs listes, des formes différées, de l'état PRNG et de la compilation de graphes dans chaque framework.

<!--en:4b6f6be4-->
- **Réflexes de diagnostic immédiats :** compter les octets des paramètres et des activations avant de lancer un calcul, vérifier l'écart-type initial des activations sur une passe avant et auditer les clés manquantes ou inattendues à chaque chargement de poids externes.
