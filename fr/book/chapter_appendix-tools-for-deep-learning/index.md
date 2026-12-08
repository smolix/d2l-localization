<!--en:8fb4d2dc-->
# Outils pour l'apprentissage profond

<!--en:52543bfb-->
La plupart des lecteurs exécutent d'abord le code de ce livre sur un ordinateur portable ou dans un onglet de navigateur : ouvrir un notebook, lancer les cellules, modifier le taux d'apprentissage et les relancer. Tôt ou tard, quelque chose cesse de tenir : un modèle demande plus de mémoire que le portable n'en possède, un entraînement prendrait une semaine, ou un modèle de langage ouvert téléchargé pour un projet de fin de semaine n'écrit que trois mots par seconde. Chacune de ces difficultés ressemble à une question de choix d'outil. En profondeur, ce sont pourtant toujours les mêmes questions qui reviennent : la tâche tient-elle en mémoire, qu'est-ce qui limite sa vitesse et combien coûtera un résultat mené à terme ?

<!--en:35dc7d83-->
Les produits changent en quelques mois, mais les réponses reposent sur un petit nombre de règles plus durables. La mémoire détermine ce qui peut tout simplement s'exécuter : nous vérifions donc qu'une tâche tient en mémoire avant de chercher à l'accélérer. Lorsqu'un modèle de langage génère du texte, il relit en mémoire chaque poids qu'il utilise une fois à chaque nouveau *jeton* (token), si bien que la bande passante mémoire fixe la vitesse de génération. La machine la moins chère à l'heure ne donne pas l'expérience la moins coûteuse si elle exécute le calcul plus lentement ou si la tâche échoue à mi-parcours : nous comparons donc le coût d'un résultat achevé. Enfin, un résultat impossible à relancer à partir de ce qui a été consigné ne peut être ni vérifié ni prolongé : la reproductibilité fait donc partie du flux de travail dès la première cellule. Au :numref:`chap_performance`, un programme était limité par son arithmétique, par sa bande passante mémoire ou par le surcoût de lancement des opérations. Ces règles appliquent ce même modèle aux décisions consistant à exécuter, louer, acheter et déployer.

<!--en:f8af5c3c-->
Ce chapitre progresse d'un unique notebook interactif jusqu'à l'entraînement multi-machines et au service de modèles en production. Nous partons de l'endroit où le code tourne au quotidien : gérer l'état du noyau Jupyter et les environnements locaux `uv` pour que les résultats ne dépendent pas d'un historique d'exécution caché (:numref:`sec_interactive_development`), exécuter des notebooks sans aucune installation locale sur Colab et Kaggle (:numref:`sec_hosted_notebooks`), et évaluer le prix d'accélérateurs loués en nuage selon le coût total d'un résultat achevé (:numref:`sec_cloud_instances`). Nous passons ensuite au matériel et aux artefacts externes : choisir quoi acheter d'après les bornes de capacité mémoire, de bande passante et de calcul (:numref:`sec_hardware_buyers`), puis découvrir, évaluer, figer et vérifier les licences des modèles préentraînés et des jeux de données publiés sur les plateformes ouvertes (:numref:`sec_software_ecosystem`). Enfin, nous passons à l'échelle de plusieurs machines et de plusieurs contributeurs, en répartissant l'entraînement sur de multiples accélérateurs (:numref:`sec_training_systems`), en servant des utilisateurs simultanés sous contraintes de latence (:numref:`sec_model_serving`) et en étudiant comment ce livre lui-même est construit et maintenu à partir de fichiers Markdown à source unique (:numref:`sec_developers_guide`).

<!--en:7da7f1cb-->
Les tarifs, noms de produits, quotas et versions de bibliothèques évoluent rapidement. Les sections qui en citent précisent la date de chaque relevé ; vérifiez-les avant usage.

<!--en:604fe18a-->
Les pages générées documentant les utilitaires et l'API `d2l` demeurent consultables sous forme de références HTML indexées par la recherche ; elles ne font pas partie de la progression pédagogique ni de l'édition PDF.

<!--en:5dd576ec-->
## Ressources et lectures complémentaires {.unnumbered}

<!--en:71077584-->
Les ressources ci-dessous accompagnent les sections de ce chapitre, du travail sur une seule machine jusqu'à l'entraînement et au service à grande échelle. Toutes sont librement accessibles en ligne.

<!--en:1a925603-->
**Systèmes et passage à l'échelle**

<!--en:3474c6d3-->
- [How to Scale Your Model — Austin et al., Google DeepMind (2025)](https://jax-ml.github.io/scaling-book/) : un livre en ligne consacré à la prédiction des performances avant toute mesure, couvrant les modèles roofline, l'anatomie des TPU et des GPU, le parallélisme et l'arithmétique d'inférence illustrée numériquement pour la :numref:`sec_hardware_buyers`, la :numref:`sec_training_systems` et la :numref:`sec_model_serving`.

<!--en:783b25e3-->
- [The Ultra-Scale Playbook — Hugging Face (2025)](https://huggingface.co/spaces/nanotron/ultrascale-playbook) : un guide pratique de l'entraînement sur grappes de GPU appuyé sur plus de 4000 exécutions mesurées jusqu'à 512 GPU ; il prolonge la :numref:`sec_training_systems` par des budgets mémoire détaillés et des compromis de parallélisme.

<!--en:1cb373fe-->
- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) : cours vidéo sur YouTube et travaux pratiques sur GitHub construisant un modèle de langage de bout en bout, de la segmentation en jetons jusqu'à l'entraînement distribué et l'inférence ; un complément idéal à la :numref:`sec_training_systems` et à la :numref:`sec_model_serving`.

<!--en:98115f0f-->
- [GPU MODE lectures](https://github.com/gpu-mode/lectures) : vidéos, diapositives et notebooks allant des bases de CUDA jusqu'à FlashAttention et la quantification, destinés aux lecteurs souhaitant écrire les noyaux dont la :numref:`sec_hardware_buyers` estime les limites physiques.

<!--en:38908ea7-->
**Raisonnement sur les performances**

<!--en:a4fc976e-->
- [Making Deep Learning Go Brrrr From First Principles — Horace He (2022)](https://horace.io/brrr_intro.html) : un court essai décomposant le temps d'exécution d'un programme entre calcul, bande passante mémoire et surcoût de lancement, distinction qui sous-tend la :numref:`sec_hardware_buyers`.

<!--en:46a39da1-->
- [Transformer Inference Arithmetic — kipply (2022)](https://kipp.ly/p/transformer-inference-arithmetic) : calcul détaillé à la main de la taille du cache KV et de la limite de bande passante au décodage, à l'origine des estimations de la :numref:`sec_hardware_buyers` et de la :numref:`sec_model_serving`.

<!--en:c18a5abb-->
- [Accelerating Generative AI with PyTorch II: GPT, Fast — PyTorch team (2023)](https://pytorch.org/blog/accelerating-generative-ai-2/) : accompagné du code [gpt-fast](https://github.com/meta-pytorch/gpt-fast), cet article construit pas à pas une accélération d'inférence de près de 10× en moins de 1000 lignes de PyTorch grâce à la compilation, la quantification, le décodage spéculatif et le parallélisme tensoriel.

<!--en:e6855df9-->
- [Which GPU for Deep Learning ? – Tim Dettmers (2023)](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/) : mis à jour pour la dernière fois en janvier 2023 – ses exemples matériels sont donc datés –, mais sa méthode de sélection d'un GPU à partir de la charge de travail complète utilement la :numref:`sec_hardware_buyers`.

<!--en:5d8b025f-->
**Synthèses bibliographiques**

<!--en:5f8b0eff-->
- [A Survey on Efficient Inference for Large Language Models — Zhou et al. (2024)](https://arxiv.org/abs/2404.14294) : une taxonomie des optimisations d'inférence à l'échelle des données, du modèle et du système, assortie d'expériences comparatives sur des méthodes représentatives ; utile en complément de la :numref:`sec_model_serving`.

<!--en:774f6e59-->
- [A Survey on Large Language Model Acceleration Based on KV Cache Management — Li et al. (2024)](https://arxiv.org/abs/2412.19442) : panorama des méthodes de stockage, de compression et d'éviction du cache KV présentées à la :numref:`sec_model_serving`, avec une bibliographie sélective.

<!--en:eeeb051a-->
**Rester à jour**

<!--en:bd3915f4-->
- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/) et les [llama.cpp discussions](https://github.com/ggml-org/llama.cpp/discussions) : retours sur les nouvelles versions, résultats de quantification, mesures matérielles et tentatives de reproduction ; la :numref:`sec_software_ecosystem` explique comment évaluer de telles sources.

<!--en:0b9f61a6-->
- [Pro Git — Chacon and Straub](https://git-scm.com/book/en/v2) : un livre gratuit dont les chapitres 1–3 et 6 couvrent le flux de travail Git et de demandes de fusion présupposé par la :numref:`sec_developers_guide`.

<!--en:e76fff19-->
Outils pour l'apprentissage profond : des notebooks locaux aux grappes distribuées et au service en production<br>**noyaux reproductibles · environnements hébergés · économie du nuage · plafonds matériels · modèles à poids ouverts · entraînement distribué · moteurs d'inférence**

<!--en:c169e67c-->
::: {.slide title="Quatre questions système derrière chaque choix d'outil"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:6a02baab-->
- **1. La tâche tient-elle en mémoire ?** L'entraînement loge en VRAM paramètres, gradients, moments de l'optimiseur ($16N$) et activations ; un dépassement OOM interrompt le calcul avant même que les FLOP/s ne comptent.

<!--en:d07db932-->
- **2. Qu'est-ce qui plafonne le débit ?** L'entraînement et le pré-remplissage des instructions sont limités par le calcul, tandis que le décodage autorégressif de lot 1 est limité par la bande passante mémoire.

<!--en:63b97272-->
- **3. Coût et reproductibilité :** optimiser le coût total par résultat achevé (incluant configuration, trafic sortant et reprises spot) et verrouiller environnements et empreintes SHA dès la première cellule.

<!--en:517c847d-->
::: {.slide title="Trois équations fondamentales de dimensionnement système"}

<!--en:b2d9898b-->
[Règles quantitatives]{.kicker}

<!--en:7fd2b1d8-->
- **État et calcul d'entraînement (§{sec_hosted_notebooks}, §{sec_hardware_buyers}, §{sec_training_systems}) :** Adam en précision mixte consomme $16\text{ B/param}$ et $C \approx 6ND\text{ FLOPs}$ pour $N$ paramètres et $D$ jetons.

<!--en:50b9507a-->
- **Décodage et fréquence des points de contrôle (§{sec_hosted_notebooks}–§{num:sec_model_serving}) :** le décodage de lot 1 lit $B_w + B_{\text{kv}}$ à la bande passante $\beta$, et la loi de Young sauvegarde toutes les $\tau^* = \sqrt{2\delta M}$.

<!--en:d694597f-->
::: {.slide title="Feuille de route du chapitre §{num:chap_appendix_tools} : du portable à la production"}

<!--en:00be04d1-->
[Architecture du chapitre]{.kicker}

<!--en:ad3d532b-->
- **§{sec_interactive_development}–§{num:sec_cloud_instances} Notebooks, VM hébergées et nuage :** discipline sur l'état du noyau, fichiers de verrouillage `uv`, persistance Colab/Kaggle et coût par résultat achevé en nuage.

<!--en:46b2f579-->
- **§{sec_hardware_buyers}–§{num:sec_software_ecosystem} Matériel et écosystème :** plafonds capacité contre bande passante, mémoire unifiée pour MoE, résolution Elo sur Arena et verrouillage `safetensors`/SHA.

<!--en:931e7f99-->
- **§{sec_training_systems}–§{num:sec_utils} Passage à l'échelle, service et architecture D2L :** DDP/FSDP2, parallélisme 3D, mise en lots continue, PagedAttention et construction D2L à source unique.

<!--en:8142e7ce-->
::: {.slide title="Repères chiffrés concrets au fil du chapitre"}

<!--en:05adf916-->
[Fil conducteur pédagogique]{.kicker}

<!--en:06cebc8a-->
- **Environnements reproductibles et économie (§{sec_interactive_development}–§{num:sec_cloud_instances}) :** `uv pip sync`, empreintes d'environnement et modèles de coût en nuage intégrant le temps d'ingénierie sur 4090 / A100 / H100.

<!--en:f26e36ed-->
- **Dimensionnement et vérification (§{sec_hardware_buyers}–§{num:sec_software_ecosystem}) :** état d'entraînement d'un 7B ($78\text{ GiB}$ complet contre $\sim 4\text{ GiB}$ en QLoRA), bornes de décodage, erreur type de Bradley-Terry ($347/\sqrt{v}$) et manifestes figés.

<!--en:e6bc6299-->
- **Entraînement distribué, service et construction (§{sec_training_systems}–§{num:sec_developers_guide}) :** FSDP2 sur 8 GPU ($22\text{ GiB}$ contre $95\text{ GiB}$ en DDP), simulateurs de mise en lots continue et hachage de préfixe des sorties.

<!--en:5ec7fbd8-->
::: {.slide title="Comment parcourir ce chapitre et rester à jour"}

<!--en:123f19cf-->
[Guide d'étude]{.kicker}

<!--en:33b7fe08-->
- **Démarrage immédiat (§{sec_interactive_development}–§{num:sec_hosted_notebooks}) :** commencer ici pour exécuter les notebooks du livre en local avec `uv` ou sur Colab et Kaggle sans perdre de travail lors de l'expiration des sessions.

<!--en:50ebd20b-->
- **Décisions d'infrastructure (§{sec_cloud_instances}–§{num:sec_software_ecosystem}) :** lire ces sections avant de louer des GPU en nuage, d'assembler une station de travail ou d'adopter un modèle à poids ouverts depuis Hugging Face.

<!--en:ecb18b1a-->
- **Passage à l'échelle et contribution (§{sec_training_systems}–§{num:sec_utils}) :** étudier §{sec_training_systems}–§{num:sec_model_serving} en parallèle du chapitre §{num:chap_performance} (Performances de calcul) pour l'entraînement multi-GPU et le service de LLM, §{sec_developers_guide} pour contribuer à D2L, et §{sec_utils} pour les utilitaires `d2l`.

<!--en:c10e68dc-->
- **Références complémentaires :** associer ce chapitre à *How to Scale Your Model* (DeepMind), à l'*Ultra-Scale Playbook* (Hugging Face) et au cours CS336 de Stanford.

<!--en:05480b67-->
**À suivre (§{sec_interactive_development} Notebooks) :** fonctionnement du modèle d'exécution d'un noyau Jupyter, perte de reproductibilité liée à l'état caché et mise en place d'environnements locaux déterministes avec `uv`.
