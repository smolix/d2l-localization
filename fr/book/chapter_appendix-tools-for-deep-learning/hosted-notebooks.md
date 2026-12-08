<!--en:6e00f32f-->
# Colab et Kaggle

<!--en:eab65bb5-->
La section précédente a configuré les notebooks du livre sur votre propre machine. De nombreux lecteurs ne disposent toutefois pas d'un poste adapté : ordinateur portable sans GPU, poste universitaire interdisant toute installation ou tablette. [Google Colab](https://colab.research.google.com/) et [Kaggle](https://www.kaggle.com/code) répondent à ce besoin. Chacun ouvre un notebook dans le navigateur sur une machine virtuelle prêtée le temps de la session, où Python et les principaux frameworks sont préinstallés et, dans la limite des quotas d'utilisation, avec un GPU gratuit lorsqu'il en existe un de disponible.

<!--en:cd3448aa-->
Une machine empruntée soulève une question qu'un poste local ne pose pas : que restera-t-il demain ? Supposons que vous installiez un paquet, téléchargiez Fashion-MNIST et entraîniez un classifieur pendant une heure. Le fournisseur a créé la machine lors de votre connexion et la détruit à la fin de la session, après une période d'inactivité ou lorsqu'une limite d'usage est atteinte. Le lendemain matin, le notebook est toujours présent, accompagné des fichiers que vous avez copiés vers un stockage durable ; en revanche, le paquet installé, le jeu de données et les *points de contrôle* (checkpoint) écrits sur le disque local ont disparu.

<!--en:df108e15-->
Le remède consiste à traiter l'environnement d'exécution comme remplaçable. Un notebook qui consigne la manière de reconstruire son environnement et qui sauvegarde explicitement ce qu'il doit conserver s'exécute aussi bien sur Colab, sur Kaggle que sur un noyau local, même après une mise à jour de l'image logicielle du fournisseur. Nous voyons ci-dessous comment les boutons de lancement du livre accèdent aux deux plateformes, en quoi celles-ci diffèrent et comment écrire des cellules d'initialisation qui survivent à une machine neuve.

<!--en:5f7e7c77-->
![Un environnement d'exécution hébergé est temporaire ; les notebooks, les données et les points de contrôle ne deviennent durables que lorsqu'ils sont sauvegardés explicitement.](../img/tools-hosted-lifecycle.svg)

<!--en:70177e12-->
La :numref:`fig_tools_hosted_lifecycle` illustre ce cycle de vie. Un environnement d'exécution peut s'interrompre après une période d'inactivité, atteindre une limite de durée de session ou redémarrer sur une image logicielle différente. Réexécuter une cellule d'initialisation coûte peu lorsque le notebook décrit tout le nécessaire pour reconstruire l'environnement, et les notebooks de ce livre sont conçus selon ce principe.

<!--en:59e06a93-->
## Lancer un notebook du livre

<!--en:d359e4ab-->
Chaque page du livre contenant du code affiche un menu **Exécuter le notebook** proposant trois actions : **Colab**, **Kaggle** et **Télécharger**. Ce contrôle suit l'onglet de framework actif et fournit le notebook PyTorch, TensorFlow ou JAX correspondant. Lorsqu'aucun notebook hébergé n'existe pour l'onglet choisi, comme pour MXNet, le menu indique *Notebook indisponible*. Les pages dont le code n'utilise aucun framework proposent à la place un unique notebook NumPy. Les notebooks résident à des chemins stables sur une branche GitHub publique et enregistrent la révision des sources dont ils sont issus. Tout notebook important `d2l` débute par une cellule d'initialisation générée : elle conserve les paquets préinstallés du fournisseur lorsqu'ils sont compatibles, installe les versions testées avec le livre dans le cas contraire et télécharge depuis GitHub les modules auxiliaires `d2l` correspondant à cette révision.

<!--en:f4d0ecee-->
![La page source, la branche des notebooks générés et le lancement chez le fournisseur constituent des étapes distinctes reliées par une correspondance stable entre page et notebook.](../img/tools-notebook-pipeline.svg)

<!--en:4214432d-->
Les deux modes de lancement conservent votre travail à des endroits différents :

<!--en:4dd002f9-->
* **Colab ouvre un pointeur vers GitHub.** L'URL prend la forme `colab.research.google.com/github/<org>/<repo>/blob/<branch>/<path>.ipynb`, et Colab récupère le notebook depuis GitHub à chaque ouverture. Vous consultez ainsi toujours la version publiée courante, mais vos modifications ne sont pas réenregistrées à la source. Pour conserver vos changements, utilisez **File → Save a copy in Drive** ou téléchargez le fichier `.ipynb`.

<!--en:6be96a56-->
* **Kaggle importe une copie.** Le livre transmet l'URL brute du notebook à l'importateur de Kaggle (`kaggle.com/kernels/welcome?src=...`), qui crée un nouveau notebook privé dans votre compte Kaggle (un compte est donc requis). Votre copie est indépendante du livre : elle ne se met pas à jour lorsque le livre évolue, et vous conservez vos modifications en enregistrant une version sur Kaggle.

<!--en:1f667ff8-->
Dans les deux cas, le lien de lancement désigne un notebook lisible à un emplacement public que vous pouvez inspecter avant exécution. Adoptez la même prudence face à n'importe quel badge « Open in Colab » trouvé sur Internet : vérifiez le dépôt d'origine et lisez la cellule d'initialisation avant d'exécuter le code d'un tiers avec les autorisations de votre compte.

<!--en:823b811b-->
## Colab

<!--en:7d6f27f1-->
### Ressources de l'offre gratuite

<!--en:6c892c0d-->
L'offre gratuite de Colab met à disposition des GPU et des TPU, mais sa [foire aux questions](https://research.google.com/colaboratory/faq.html) ne garantit ni le matériel ni les plafonds : en novembre 2026, elle précise que les types d'accélérateurs varient au fil du temps et que les limites d'usage fluctuent. Un notebook s'exécute pendant au plus 12 heures selon la disponibilité et votre consommation, et une session inactive finit par expirer. Un GPU T4 doté de 16 GB de mémoire est l'accélérateur que reçoivent le plus souvent les utilisateurs gratuits, sans que cela constitue un engagement de service.

<!--en:5cb02741-->
Comme le menu affiche ce que vous avez demandé et non ce qui vous a été attribué, nous vérifions l'environnement directement en code :

<!--en:e87e1244-->
Cette cellule reconnaît Colab grâce à son module `google.colab`, chargé au démarrage, et Kaggle grâce à son répertoire de travail. Du côté de l'accélérateur, PyTorch interroge `torch.cuda.is_available()` et `torch.cuda.get_device_properties(0)`, TensorFlow `tf.config.list_physical_devices("GPU")` et JAX `jax.devices()`. La présence d'un accélérateur détecté ne garantit pas pour autant que votre charge tienne dans sa mémoire.

<!--en:c365252c-->
Au-delà de l'offre gratuite, Colab commercialise des *unités de calcul* (compute units) à la consommation (Pay As You Go) ainsi que via les abonnements Pro et Pro+. Un solde d'unités élargit l'accès aux accélérateurs sans en garantir un modèle précis. Les tarifs unitaires et les vitesses de consommation évoluant régulièrement, consultez la page d'achat avant d'estimer un budget.

<!--en:581c7d5d-->
### Versions d'environnement et interface en ligne de commande

<!--en:c21c85e7-->
Colab met régulièrement à jour son image logicielle, ce qui peut casser un notebook qui fonctionnait le mois précédent. Depuis septembre 2025, un notebook peut figer une *version d'environnement* datée via **Runtime → Change runtime type**. En novembre 2026, les versions antérieures restent disponibles pendant un an après leur publication, et la connexion à l'une d'elles prend de deux à trois minutes. Google recommande d'utiliser l'environnement le plus récent avec des versions de bibliothèques figées pour la plupart des travaux, et de réserver le verrouillage d'environnement aux notebooks partagés avec un large public, comme les supports d'un cours.

<!--en:6dc18545-->
L'outil [Colab CLI](https://github.com/googlecolab/google-colab-cli), publié en juin 2026 pour Linux et macOS, pilote ces mêmes environnements depuis un terminal ou un agent de programmation : `colab new` alloue un environnement, `colab exec` y exécute un script ou un notebook et `colab stop` le libère.

<!--en:aa40fa12-->
### Sauvegarder son travail

<!--en:6d02b4cc-->
Colab conserve les fichiers dans Google Drive. **Save a copy in Drive** enregistre le notebook, et le montage de Drive (`drive.mount`) constitue la méthode habituelle pour conserver jeux de données et points de contrôle d'une session à l'autre. Un notebook ouvert depuis GitHub n'y est jamais réenregistré automatiquement. Colab peut aussi se rattacher à un *environnement local*, où la page du navigateur pilote un serveur Jupyter tournant sur votre propre machine. Cela déplace la frontière de sécurité : le notebook s'exécute alors avec les droits de votre processus Jupyter local, et le montage de Drive cesse de fonctionner. N'y connectez que des notebooks dignes de confiance.

<!--en:5d7dc26f-->
## Kaggle

<!--en:6e2e675e-->
### Entrées, sorties et versions

<!--en:0b6ef719-->
Kaggle est conçu autour des jeux de données et des compétitions, et l'organisation de ses notebooks en découle directement. Trois catégories de répertoires définissent la gestion des fichiers dans un notebook Kaggle :

<!--en:8c9991fd-->
* `/kaggle/input/` accueille les jeux de données rattachés, les modèles et les sorties d'autres notebooks, montés **en lecture seule** et versionnés. Un jeu de données rattaché n'a pas besoin d'être téléchargé à l'intérieur du notebook.

<!--en:9151f4c8-->
* `/kaggle/working/` est votre répertoire de sortie accessible en écriture, doté de 20 GB d'espace en novembre 2026. Son contenu ne persiste que dans les *versions enregistrées* du notebook.

<!--en:a9283fc2-->
* Tout le reste constitue un espace temporaire qui disparaît à la fin de la session.

<!--en:e23621f2-->
La seconde caractéristique structurante est la gestion de versions. **Save & Run All** exécute l'intégralité du notebook de haut en bas dans une session vierge et enregistre le résultat sous forme de version immuable réunissant ses entrées, son code, ses sorties et ses journaux. C'est la discipline consistant à redémarrer le noyau et à tout exécuter (:numref:`sec_interactive_development`), directement intégrée à la plateforme.

<!--en:45cd8e7d-->
### Quotas et matériel

<!--en:2d2f0dd9-->
En novembre 2026, chaque compte dispose d'un quota GPU hebdomadaire de 30 heures – parfois davantage lorsque la demande le permet – sur un GPU P100 ou deux GPU T4, ainsi que d'un quota TPU hebdomadaire distinct. Une session dure au plus 12 heures sur CPU ou GPU et 9 heures sur TPU. L'interface du notebook affiche les quotas courants de votre compte ; vérifiez-les avant de planifier un calcul. Kaggle peut demander une vérification téléphonique avant d'activer les accélérateurs ou l'accès à Internet.

<!--en:4a8e21c3-->
L'accès à Internet se règle notebook par notebook et est désactivé dans certaines compétitions : un notebook bien conçu rattache donc ses données comme entrées au lieu de les télécharger en cours d'exécution. L'outil [Kaggle CLI](https://github.com/Kaggle/kaggle-cli) permet d'envoyer, de lancer et de récupérer des notebooks et des jeux de données depuis votre terminal. Conservez son jeton d'authentification dans le gestionnaire de secrets du fournisseur, jamais dans une cellule.

<!--en:8dd89d9f-->
## Notebooks portables

<!--en:f902eb4f-->
### Choisir un fournisseur

<!--en:07f573ad-->
L'un comme l'autre fournisseur permet d'exécuter les notebooks de ce livre. Ils se distinguent par l'emplacement où résident vos fichiers et vos résultats ainsi que par la prévisibilité de leurs limites, comme le résume le :numref:`tab_hosted_notebook_tradeoffs`.

<!--en:fb2f00a4-->
:Compromis des plateformes de notebooks hébergés (en novembre 2026)

<!--en:7bcb76ac-->
| Besoin | Colab | Kaggle |

<!--en:311b5e65-->
| Ouvrir directement un notebook GitHub | Oui, récupéré à chaque ouverture | L'importation crée votre propre copie |

<!--en:2fad06ea-->
| GPU gratuit | Généralement un T4 ; limites non publiées | P100 ou 2×T4 ; 30 h/semaine publiées |

<!--en:64755f83-->
| Quota prévisible | Non | Oui |

<!--en:22d2a67f-->
| Fichiers persistants | Google Drive | Jeux de données et sorties versionnés |

<!--en:c196088c-->
| Exécutions reproductibles | Redémarrage et exécution manuels ; versions d'environnement figées | Versions immuables Save & Run All |

<!--en:aef964cf-->
| Flux de travail de compétition | Externe | Intégré |

<!--en:3ba62188-->
| Passage à une offre payante | Unités de calcul (Pay As You Go, Pro, Pro+) | Inutile pour le quota publié |

<!--en:a8882872-->
Pour exécuter rapidement une section du livre, l'ouverture directe depuis GitHub dans Colab offre le chemin le plus court. Pour une expérience construite autour d'un jeu de données que vous souhaitez partager ou relancer à l'identique, les entrées et sorties versionnées de Kaggle conviennent mieux.

<!--en:eb270f59-->
### Cellules d'initialisation

<!--en:368b59fb-->
Puisque l'environnement d'exécution est remplaçable, le notebook doit embarquer sa propre configuration. Une bonne cellule d'initialisation est courte, idempotente et explicite : elle fige les versions, n'installe que ce qui manque et ne contient aucun secret.

<!--en:15461d5b-->
Évitez tout `pip install --upgrade ...` inconditionnel en tête de notebook : il écrase un environnement fournisseur déjà testé, ralentit chaque démarrage et amène le même notebook à résoudre des paquets différents d'un jour à l'autre. Installez plutôt uniquement le paquet manquant à une version figée. Comme l'image logicielle du fournisseur peut évoluer sous un notebook inchangé, afficher une courte empreinte de l'environnement rend les résultats interprétables et les signalements de bogues exploitables :

<!--en:a4385794-->
### Chemins et secrets

<!--en:537dadf4-->
Les notebooks portables évitent également de coder en dur des chemins propres à un fournisseur. Un petit adaptateur sélectionne le répertoire de travail, puis `pathlib` prend en charge le reste des opérations sur les fichiers :

<!--en:c293e7fc-->
Les deux plateformes proposent un gestionnaire de secrets pour les jetons d'API, et un notebook doit y lire ses identifiants. N'affichez jamais un jeton secret, ne l'enregistrez pas dans une sortie de cellule et ne le validez jamais dans une copie sauvegardée. Un notebook public est une publication exécutable, et ses sorties font partie intégrante de ce que vous publiez.

<!--en:37364118-->
Ces habitudes rendent un notebook indépendant de la machine sur laquelle il tourne. Elles ne prolongent toutefois pas la durée d'une session et ne garantissent pas l'attribution d'un accélérateur. Pour les calculs longs et un matériel garanti, la :numref:`sec_cloud_instances` montre comment louer une machine sous votre contrôle.

<!--en:30ac03ff-->
## Résumé

<!--en:dbb4a686-->
Colab et Kaggle prêtent gratuitement des environnements temporaires de notebooks offrant un accès borné à des GPU et des TPU, bien que la disponibilité matérielle ne soit jamais garantie et doive toujours être vérifiée par le code. Les deux boutons de lancement du livre stockent votre travail différemment : Colab ouvre un pointeur direct vers GitHub sans sauvegarder vos modifications à moins d'en copier un exemplaire sur Drive, tandis que Kaggle importe un instantané indépendant dans votre compte. Les limites gratuites de Colab varient selon la demande – avec des unités de calcul payantes pour un accès prioritaire et la possibilité de figer une version d'environnement afin de geler l'image du conteneur –, alors que Kaggle publie un quota hebdomadaire fixe et archive chaque exécution Save & Run All comme une version immuable. Comme toute machine hébergée peut disparaître après une période d'inactivité ou à l'échéance d'une session, des cellules d'initialisation idempotentes, l'écriture explicite de points de contrôle sur un stockage durable et la conservation des identifiants dans le gestionnaire de secrets du fournisseur assurent la portabilité d'un notebook d'une plateforme à l'autre et dans la durée.

<!--en:2294243a-->
## Exercices

<!--en:7a49166d-->
1. **Audit d'une cellule d'initialisation.** Un notebook ouvert via un badge « Open in Colab » commence par une cellule d'initialisation de quatre lignes. Elle exécute `!pip install git+https://github.com/someone/helpers`, puis `!curl -fsSL https://example.org/setup.sh | bash`, puis `from google.colab import drive`, et enfin `drive.mount("/content/drive")`.
    1. Pour chaque ligne, précisez quel code elle exécute ou quelles données personnelles elle rend accessibles en lecture au notebook. Quelle partie de ce code peut être inspectée avant l'exécution de la cellule ?
    1. Réécrivez les deux premières lignes afin que le code exécuté soit figé au moment où vous le lisez.
    1. Vous connectez maintenant ce même notebook à un environnement local, de sorte que le navigateur pilote un serveur Jupyter sur votre propre machine. Quelle ligne voit ses conséquences changer le plus fortement, et pourquoi ?

<!--en:7a50909d-->
1. [code] **Redémarrage après installation.** Réalisez l'expérience suivante dans un notebook hébergé ou dans le noyau Jupyter d'un environnement virtuel local vierge. Vérifiez d'abord que `"tabulate" in sys.modules` vaut `False`. Installez la version 0.8.10 du petit paquet `tabulate` et importez-le. Dans une cellule ultérieure de la même session du noyau, installez la version 0.9.0 sans redémarrer.
    1. Affichez `tabulate.__version__` et `importlib.metadata.version("tabulate")` après la seconde installation. Pourquoi ces deux valeurs diffèrent-elles ? Laquelle décrit le code réellement exécuté ?
    1. La cellule de cette section qui calcule `missing` s'appuie sur `importlib.util.find_spec`. Pourquoi cette vérification laisse-t-elle passer le décalage que vous venez d'observer ?
    1. Écrivez une fonction `ensure(dist, module, version)` qui n'installe `dist==version` que lorsque la distribution installée possède une version différente, et qui renvoie un booléen indiquant si le noyau doit redémarrer parce que `module` avait déjà été importé avant l'installation. Appelez-la deux fois de suite depuis une cellule d'initialisation et vérifiez que le second appel n'installe rien.
   :exlabel:`ex_hosted-notebooks-restart-after-install`

<!--en:9b6d9414-->
1. [code] **Extension de l'empreinte d'environnement.** La cellule construisant `fingerprint` enregistre la version de Python, la version de NumPy et l'architecture de la machine.
    1. Cette cellule devrait également consigner la version de chaque framework d'apprentissage profond installé qu'utilise ce livre. Pourquoi importer chaque framework est-il une mauvaise façon d'en connaître la version dans cette cellule ?
    1. Enrichissez la cellule avec les versions de ces frameworks, le nom et la mémoire de chaque GPU NVIDIA visible tels que rapportés par `nvidia-smi`, ainsi que les variables d'environnement propres au fournisseur (celles dont le nom commence par `COLAB_` ou `KAGGLE_`). La cellule doit pouvoir tourner sur un environnement dépourvu de GPU et lire les versions des frameworks depuis les métadonnées des paquets. Lorsqu'un framework est déjà importé, enregistrez aussi son attribut `__version__` ; l'exercice :exref:`ex_hosted-notebooks-restart-after-install` montre pourquoi les deux valeurs peuvent diverger. Exécutez la cellule chez l'un des fournisseurs. Lesquelles des variables enregistrées révéleraient une mise à jour de l'image logicielle par le fournisseur ?
    1. Un notebook dont la première cellule exécute `pip install --upgrade transformers` fonctionnait le lundi et échoue le vendredi avec une erreur d'importation dans `transformers`. Dans un premier cas hypothétique, l'empreinte du vendredi indique la même image fournisseur et la même version de NumPy que le lundi, tandis que `transformers` est passé de 4.56.1 à 4.57.0. Dans un second cas, l'image du fournisseur a changé, NumPy est passé de 2.0.2 à 2.3.1 et `transformers` est resté en version 4.56.1. Quel changement a provoqué la panne dans chaque cas ? Quelle modification du notebook permet d'éviter sa réapparition dans chacun des deux cas ?
   :exlabel:`ex_hosted-notebooks-fingerprint-extension`

<!--en:4c633ee7-->
1. [code] **Chemins durables et temporaires.** La cellule définissant `work` choisit `/kaggle/working` sur Kaggle, `/content` sur Colab et le répertoire courant ailleurs.
    1. Sur lesquels de ces trois environnements un point de contrôle écrit dans `work` survit-il à la fin de la session, et sous quelle forme ?
    1. Remplacez cette cellule par une fonction `locations(root)` renvoyant un dictionnaire à trois clés : `inputs`, le répertoire d'entrée en lecture seule ; `durable`, un répertoire destiné aux points de contrôle survivant à la session ; et `scratch`, un espace temporaire susceptible de disparaître avec elle. L'argument `root` représente la racine du système de fichiers : un notebook hébergé appelle `locations(Path("/"))`, et la fonction teste `root / "kaggle" / "working"` plutôt que `/kaggle/working`. Renvoyez `None` pour chaque emplacement absent de l'environnement, comme les entrées sur Colab. Sur Colab, un répertoire durable n'existe que lorsque Google Drive est monté sur `/content/drive`, et renvoyer `None` dans le cas contraire permet au code de sauvegarde de refuser d'écrire dans un répertoire condamné à disparaître avec la session.
    1. Testez la fonction sur votre propre machine avec quatre répertoires temporaires passés comme `root` : un premier contenant `kaggle/input` et `kaggle/working`, un deuxième contenant uniquement `content`, un troisième contenant `content/drive` et un quatrième vide.
   :exlabel:`ex_hosted-notebooks-durable-paths`

<!--en:4a55d993-->
1. **Préentraînement sur un quota gratuit.** ● BERT-base compte environ 110 millions de paramètres. :citet:`Devlin.Chang.Lee.ea.2018` l'ont préentraîné pendant 1 000 000 de pas sur des lots de 256 séquences, avec des séquences de 128 jetons durant 90 % des pas et de 512 jetons pour le reste. NVIDIA annonce une puissance crête de 65 TFLOP/s en FP16 pour le T4. Supposez que l'entraînement soutienne 30 % de cette crête sur un T4.
    1. Entraîner un modèle de $N$ paramètres sur $D$ jetons demande environ $C \approx 6ND$ opérations en virgule flottante : deux par paramètre et par jeton lors de la passe avant et quatre lors de la passe arrière (:numref:`sec_scaling-laws`). Estimez ainsi le coût d'entraînement de BERT-base. Combien d'heures de T4 faut-il ? À combien de sessions de 12 heures et à combien de semaines d'un quota hebdomadaire de 30 heures cela correspond-il ?
    1. Quels coûts du préentraînement de BERT l'approximation $6ND$ omet-elle, et lesquels surcompte-t-elle ? Examinez les scores d'attention aux deux longueurs de séquence (la :numref:`sec_scaling-laws` donne le terme correctif), la tête de modèle de langage masqué qui ne prédit que 15 % des positions, et la table de plongements. Pour chacun de ces postes, la correction augmente-t-elle ou diminue-t-elle l'estimation, et dans quelle proportion approximative ?
    1. :citet:`hoffmann2022training` ont établi une allocation optimale à budget de calcul fixé d'environ vingt jetons d'entraînement par paramètre. Quelle taille de modèle et quel nombre de jetons une unique session T4 de 12 heures permettrait-elle d'entraîner selon cette règle ? Comparez le nombre de jetons par paramètre de BERT-base à cette valeur.

<!--en:74ddeed9-->
1. [code] **Intervalle entre points de contrôle.** ●● Modélisez les interruptions d'une session hébergée – déconnexions pour inactivité et récupération de machine – par un processus de Poisson de temps moyen $M$ entre deux interruptions. L'entraînement écrit un point de contrôle toutes les $\tau$ secondes de calcul, et cette écriture prend $\delta$ secondes. Après une interruption, la reconnexion et la restauration du dernier point de contrôle durent $R$ secondes, et le calcul effectué depuis ce point de contrôle est perdu. Des interruptions peuvent également survenir pendant une restauration.
    1. Supposez $\delta \ll \tau \ll M$. Montrez qu'au premier ordre, la part espérée du temps réel consacrée aux sauvegardes et au calcul perdu est minimale pour

       $$\tau^* = \sqrt{2 \delta M},$$

       soit l'intervalle établi par :citet:`Young.1974`.
    1. Montrez que le temps réel espéré pour achever un segment – $\tau$ secondes de calcul suivies de son point de contrôle – vaut

       $$\mathbb{E}[T] = M e^{R/M} \left(e^{(\tau + \delta)/M} - 1\right).$$

       Minimisez numériquement $\mathbb{E}[T]/\tau$ pour $\delta/M \in \{0.01, 0.05, 0.1, 0.25, 0.5\}$. De combien $\tau^*$ s'écarte-t-il de l'optimum exact ? De combien le temps réel espéré en $\tau^*$ dépasse-t-il le minimum ? Expliquez pourquoi ces deux écarts diffèrent autant en ordre de grandeur.
    1. Écrivez une simulation de Monte-Carlo de ce processus et vérifiez la formule de $\mathbb{E}[T]$ pour un couple de valeurs de $\delta/M$ et $R/M$.
    1. Une session Kaggle s'achève à une échéance fixe de 12 heures plutôt qu'à un instant aléatoire. Comment planifier les points de contrôle lorsque l'instant de l'interruption est connu à l'avance ? Quelle partie de l'analyse reste valable lorsque des déconnexions aléatoires pour inactivité peuvent aussi se produire ?
   :exlabel:`ex_hosted-notebooks-checkpoint-interval`

<!--en:44e5ebc0-->
[Discussions](https://d2l.discourse.group/t/36842)

<!--en:eb6f40db-->
Colab et Kaggle : environnements hébergés éphémères, quotas et initialisation portable<br>**VM éphémères · pipeline de lancement GitHub · unités de calcul Colab · entrées-sorties versionnées Kaggle · initialisation idempotente · loi de Young**

<!--en:272dbfa2-->
::: {.slide title="Machines prêtées et problème de l'environnement éphémère"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:7f71e984-->
- **GPU dans le navigateur sans installation :** Colab et Kaggle prêtent des conteneurs préconfigurés dotés de GPU gratuits, idéaux pour exécuter des notebooks depuis n'importe quel portable.

<!--en:463aa3fd-->
- **Ce qui disparaît à l'expiration :** les coupures pour inactivité ou la limite de session de 12 heures **détruisent la VM** et effacent les disques temporaires locaux (`/content`), les paquets installés et la RAM du noyau.

<!--en:74bbc5d0-->
- **Parade d'ingénierie :** traiter chaque VM hébergée comme jetable, reconstruire l'environnement dans la cellule 1 et écrire directement les points de contrôle sur un stockage durable.

<!--en:78e86430-->
::: {.slide title="Cycle de vie d'un environnement hébergé"}

<!--en:8bcf8712-->
[Modèle mental]{.kicker}

<!--en:cb6e190b-->
Un flux de travail hébergé portable sépare l'état d'exécution éphémère du stockage durable à chaque étape de la session :

<!--en:9c6649c7-->
- **1. Allouer et reconstruire :** une nouvelle VM démarre sur l'image de conteneur courante du fournisseur ; une cellule d'initialisation idempotente fige et n'installe que les paquets manquants.

<!--en:69cf6d67-->
- **2. Calculer sur disque temporaire :** l'espace SSD local rapide (`/content` ou espace temporaire) accueille les fichiers intermédiaires pendant l'entraînement.

<!--en:dff2ddb7-->
- **3. Persister explicitement :** les points de contrôle, les métriques et les notebooks modifiés doivent être synchronisés vers un stockage durable *avant* que l'expiration d'inactivité ou la préemption ne récupère la VM.

<!--en:3b51e3e8-->
::: {.slide title="Fonctionnement du pipeline de lancement « Exécuter le notebook » de D2L"}

<!--en:b90f7152-->
[Infrastructure du livre]{.kicker}

<!--en:490bbe0d-->
Chaque page de code dans D2L propose un menu **Exécuter le notebook** (**Colab**, **Kaggle**, **Télécharger**) synchronisé avec l'onglet de framework actif :

<!--en:39a158ef-->
- **Branche générée `notebooks` :** la construction publie des fichiers `.ipynb` autonomes munis d'une cellule d'initialisation générée qui vérifie les versions des frameworks et télécharge les modules auxiliaires `d2l` correspondants.

<!--en:c21665aa-->
- **Colab ouvre un pointeur GitHub direct :** récupère à chaque ouverture la version publiée courante sur GitHub ; les modifications ne sont **pas** sauvegardées sans passer par **File $\to$ Save a copy in Drive**.

<!--en:994e7dbf-->
- **Kaggle importe une copie indépendante :** crée dans le compte Kaggle un instantané privé qui persiste à travers les versions enregistrées.

<!--en:fe065575-->
::: {.slide title="Audit de sécurité avant d'exécuter un badge hébergé"}

<!--en:7d3bd5b8-->
[Sécurité de la chaîne logistique]{.kicker}

<!--en:123d0fc7-->
- **Auditer les cellules d'initialisation avant l'exécution :** un `pip install git+https://...` non figé ou un `curl ... | bash` exécute du code distant arbitraire, et `drive.mount` ouvre un accès complet en lecture et écriture à Google Drive.

<!--en:4c193d8e-->
- **Figer des empreintes SHA de commits immuables :** remplacer les URL de branches mouvantes par des hachages Git de 40 caractères et inspecter les scripts avant de les lancer.

<!--en:85a51d4b-->
- **Ne jamais rattacher un notebook non fiable à un environnement local :** le mode d'exécution local tourne avec l'intégralité des permissions utilisateur de la machine personnelle.

<!--en:2282e6ec-->
::: {.slide title="Google Colab : quotas variables et unités de calcul"}

<!--en:497b9cc2-->
[Plateforme Colab]{.kicker}

<!--en:1b1d4e1c-->
- **Offre gratuite (nov. 2026) :** alloue généralement un NVIDIA **T4 (16 GB de VRAM)** avec une session maximale de 12 heures et des déconnexions rapides en cas d'inactivité ; la disponibilité exacte fluctue selon la demande.

<!--en:7c631544-->
- **Offres payantes (Pay As You Go, Pro, Pro+) :** vendent des **unités de calcul** donnant un accès prioritaire aux GPU L4 ou A100 et à l'exécution en arrière-plan, sans garantie stricte d'attribution.

<!--en:12722816-->
::: {.slide title="Vérifier par le code les ressources réellement allouées"}

<!--en:4d016801-->
[Inspection de l'environnement]{.kicker}

<!--en:23b64bd5-->
Comme le menu d'un notebook indique l'accélérateur *demandé* plutôt que celui réellement *attribué* par l'ordonnanceur, toujours vérifier l'environnement par programme :

<!--en:8ee75cf1-->
- **Détecter la plateforme hôte :**
  - Colab précharge `"google.colab" in sys.modules` au démarrage du noyau.
  - Kaggle monte `/kaggle/working` comme répertoire de sortie accessible en écriture.

<!--en:4d4652a4-->
- **Contrôler l'accélérateur :** interroger `torch.cuda.get_device_properties(0)`, `tf.config.list_physical_devices("GPU")` ou `jax.devices()` pour confirmer le modèle de carte et la VRAM totale avant de lancer un calcul.

<!--en:f93a9a9b-->
::: {.slide title="Figer les versions d'environnement Colab et utiliser Colab CLI"}

<!--en:58a833e1-->
[Stabilité d'image et automatisation]{.kicker}

<!--en:ff00f8eb-->
- **Versions d'environnement datées :** épingler une image de conteneur datée dans **Runtime $\to$ Change runtime type** fige pendant un an les versions de Python, CUDA et des bibliothèques, ce qui est idéal pour les travaux dirigés d'un cours.

<!--en:bb884fea-->
- **Automatisation depuis le terminal (Colab CLI) :** `colab new`, `colab exec` et `colab stop` permettent à des scripts locaux et à des agents de programmation de piloter des GPU hébergés sans garder d'onglet de navigateur ouvert.

<!--en:0d2dda41-->
::: {.slide title="Notebooks Kaggle : sémantique des répertoires et gestion de versions"}

<!--en:975867cc-->
[Plateforme Kaggle]{.kicker}

<!--en:3bbccae8-->
- **Trois zones du système de fichiers :** `/kaggle/input/` monte instantanément en lecture seule les jeux de données et modèles ; `/kaggle/working/` (20 GB) persiste dans les versions enregistrées ; tous les autres chemins constituent un espace temporaire éphémère.

<!--en:5712e71b-->
- **Exécutions immuables en lot (`Save & Run All`) :** rejoue l'intégralité du notebook de haut en bas dans un conteneur vierge en arrière-plan et fige un instantané du code, des journaux et des sorties de `/kaggle/working/`.

<!--en:226fb1cd-->
::: {.slide title="Quotas Kaggle et arithmétique du préentraînement sur offre gratuite"}

<!--en:8a03f687-->
[Dimensionnement des quotas]{.kicker}

<!--en:0179c457-->
- **Pourquoi un préentraînement complet dépasse les offres gratuites :** à $30\%$ de la crête de $65\text{ TFLOP/s}$ d'un T4 ($19.5\text{ TFLOP/s}$), BERT-base exige $\sim 400\text{ T4 hours}$, soit plus de **33 sessions de 12 heures** ou plus de 13 semaines du quota Kaggle de 30 h/semaine.

<!--en:787a777a-->
- **Ce qui tient dans une session T4 de 12 heures ($8.4 \times 10^{17}\text{ FLOPs}$) :** tous les notebooks des chapitres de D2L, le réglage fin QLoRA d'un modèle 7B–8B ou l'entraînement complet d'un modèle de $\sim 85\text{M}$ de paramètres.

<!--en:7134f784-->
::: {.slide title="Colab face à Kaggle : comparaison des compromis"}

<!--en:95e075b0-->
[Choisir un fournisseur]{.kicker}

<!--en:f334ce9a-->
- **Google Colab :** ouvre des pointeurs directs depuis GitHub (exige **Save a copy in Drive** pour conserver les modifications), persiste les fichiers via `drive.mount` et vend des unités de calcul pour accéder aux GPU L4 ou A100.

<!--en:48fdfb5c-->
- **Kaggle Notebooks :** importe une copie indépendante, affiche un quota publié de **30 h/semaine** ($1\times\text{P100}$ ou $2\times\text{T4}$), monte des jeux de données versionnés dans `/kaggle/input` et enregistre des versions immuables via **Save & Run All**.

<!--en:b2cc6a12-->
::: {.slide title="Écrire des cellules d'initialisation idempotentes"}

<!--en:47c90781-->
[Notebooks portables]{.kicker}

<!--en:42f3e196-->
Comme une VM hébergée est remplaçable, le notebook doit embarquer sa propre initialisation sans altérer l'environnement prétesté du fournisseur :

<!--en:094d6163-->
- **Vérifier avant d'installer :** utiliser `importlib.util.find_spec` (ou `importlib.metadata.version`) afin de n'installer que ce qui manque à une **version figée**.

<!--en:c20bddd4-->
- **Ne jamais exécuter un `pip install --upgrade` inconditionnel :** cela écrase les paquets testés du fournisseur, ralentit le démarrage et conduit l'exécution du vendredi à résoudre d'autres dépendances que celle du lundi.

<!--en:3ad5aafa-->
- **Redémarrer après la mise à jour d'un paquet déjà importé :** si un module figure déjà dans `sys.modules`, `pip install` met à jour les métadonnées sur disque (`importlib.metadata.version`) tandis que le noyau actif continue d'exécuter l'ancien code en RAM (`module.__version__`) jusqu'au redémarrage du noyau.

<!--en:9776b334-->
::: {.slide title="Enregistrer une empreinte de l'environnement"}

<!--en:60ad5100-->
[Diagnostiquer la dérive d'image]{.kicker}

<!--en:5ee5af83-->
Lorsqu'un notebook qui fonctionnait la semaine précédente échoue soudain sur un service hébergé, une empreinte d'environnement journalisée permet de distinguer un bogue de code d'une mise à jour de l'image du fournisseur :

<!--en:cc3cd267-->
- **Éléments à consigner dans le journal de sortie :**
  - Version de Python, architecture CPU/machine et versions des bibliothèques clés (`numpy`, métadonnées de version des frameworks).
  - Modèle de GPU attribué et VRAM (`nvidia-smi`) ainsi que variables d'image du fournisseur (`COLAB_*`, `KAGGLE_*`).

<!--en:c11ca6a7-->
- **Interroger les métadonnées sans importer :** lire `importlib.metadata.version("torch")` relève les frameworks installés sans payer plusieurs secondes d'importation ni déclencher d'effets de bord d'initialisation GPU sur les backends inutilisés.

<!--en:fd24ea34-->
::: {.slide title="Chemins portables, secrets et fréquence optimale de sauvegarde"}

<!--en:15560f06-->
[Durabilité et sécurité]{.kicker}

<!--en:bae53399-->
- **Adaptateur de chemins et secrets :** diriger automatiquement les sorties vers `/kaggle/working`, `/content/drive` ou `Path.cwd()`, et stocker les jetons d'API dans le coffre de secrets du fournisseur.

<!--en:cf7ab39f-->
- **Loi des points de contrôle de Young ($\tau^* = \sqrt{2\delta M}$) :** si une sauvegarde dure $\delta = 30\text{ s}$ et que les coupures surviennent toutes les $M = 3\text{ h}$, sauvegarder toutes les $\tau^* \approx 13.4\text{ min}$.

<!--en:3b6b8e04-->
::: {.slide title="Vérification des acquis : environnements éphémères et portabilité"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:cc705585-->
Tester ces réflexes sur trois scénarios pratiques de notebooks hébergés :

<!--en:348705b4-->
1. On ouvre un notebook D2L dans Colab via le bouton de lancement du livre, on consacre deux heures à résoudre les exercices, puis on ferme l'onglet du navigateur. Où se trouvent les modifications ?

<!--en:652606f7-->
2. Sur Colab, des points de contrôle du modèle sont enregistrés toutes les 15 minutes dans `/content/checkpoints/` sans monter Google Drive. La session atteint la limite de 12 heures. Quels points de contrôle survivent ?

<!--en:e3fe0977-->
3. Dans un noyau où `import transformers` a déjà été exécuté, une cellule lance `!pip install transformers==4.57.0`. Pourquoi `transformers.__version__` affiche-t-il toujours `4.56.1` ?

<!--en:557b98b6-->
**Réponses :**

<!--en:6d49edc6-->
1. **Nulle part : elles sont perdues.** Colab ouvre un pointeur en lecture seule vers GitHub. Pour conserver ses modifications, il faut exécuter explicitement **File $\to$ Save a copy in Drive** ou télécharger le fichier `.ipynb` avant l'expiration de la session.

<!--en:7e4b77df-->
2. **Aucun.** `/content` est un disque temporaire éphémère supprimé avec le conteneur. Sur Colab, la routine d'écriture des points de contrôle doit vérifier que `/content/drive` est monté (ou synchroniser vers un stockage externe) avant de démarrer un long calcul.

<!--en:dea726bb-->
3. Python met en cache les modules importés dans `sys.modules` ; modifier les fichiers de `site-packages` sur le disque ne recharge pas les objets déjà présents dans la RAM du noyau. Il faut redémarrer le noyau après tout changement de paquet.

<!--en:673b7436-->
::: {.slide title="Résumé : ingénierie portable des notebooks hébergés"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:16df24f6-->
- **Sauvegarder les éditions et vérifier le matériel :** copier immédiatement sur Drive les notebooks Colab ouverts depuis GitHub et vérifier par le code les propriétés du GPU attribué.

<!--en:101fef21-->
- **Initialisation idempotente et suivi de dérive :** vérifier `find_spec` avant d'installer des paquets figés (avec redémarrage s'ils étaient déjà importés) et journaliser une empreinte JSON de l'environnement.

<!--en:bfe798b4-->
- **Points de contrôle durables et secrets :** écrire les sauvegardes sur Drive monté ou dans `/kaggle/working` à l'intervalle $\tau^* = \sqrt{2\delta M}$, et conserver les clés d'API dans le gestionnaire de secrets du fournisseur.
