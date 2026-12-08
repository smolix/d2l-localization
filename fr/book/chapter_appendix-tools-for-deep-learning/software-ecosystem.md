<!--en:8265ce9c-->
# Écosystème

<!--en:e4002bc3-->
La plupart des modèles de cet ouvrage ont été entraînés à partir de zéro, sur Fashion-MNIST ou sur *The Time Machine*, afin que chaque étape reste pleinement visible. Un projet réel démarre rarement ainsi. Il s'appuie sur le travail d'autrui : un point de contrôle préentraîné, un jeu de données public, le code publié en accompagnement d'un article. Supposons que vous cherchiez un modèle capable de trier les tickets d'assistance d'une petite entreprise. Une recherche de classifieurs de texte sur le Hugging Face Hub renvoie plus de cent mille candidats, chacun doté d'un compteur de téléchargements et souvent accompagné d'une *notice de modèle préentraîné* (model card) et d'un score sur un banc d'essai. Lequel essayer en premier ? Le score annoncé se vérifiera-t-il sur vos propres tickets ? Et le modèle que vous chargerez l'an prochain sera-t-il bien celui que vous avez évalué aujourd'hui ?

<!--en:8afbf452-->
Ces questions portent sur la preuve empirique et l'identité logicielle plutôt que sur l'entraînement proprement dit. Y répondre revient à traiter les ressources externes comme un ingénieur logiciel traite ses dépendances : les chercher là où la communauté les entretient, les juger d'après des mesures sur votre propre tâche plutôt que sur la seule foi des classements, et consigner précisément quelle version a été retenue et sous quelle licence. Sans cette trace, aucun résultat n'est reproductible. Un point de contrôle téléchargé de bonne foi peut en outre exécuter du code arbitraire sur votre machine si son format de fichier n'est pas vérifié au préalable. Cette section fait suite aux sections consacrées au matériel parce que le choix d'un modèle et celui d'une machine se contraignent mutuellement. Nous examinons d'abord où trouver modèles, jeux de données et articles, puis comment interpréter bancs d'essai et classements publics, quelques sources permettant à un praticien d'assurer une veille utile, et enfin comment figer, contrôler et gérer les licences de ce que nous téléchargeons.

<!--en:ab206d43-->
## Sources de modèles, de données et d'articles

<!--en:768d2c33-->
### Modèles

<!--en:fe38dc73-->
Le [Hugging Face Hub](https://huggingface.co/models) recensait plus de trois millions de modèles publics en novembre 2026. Chaque modèle réside dans un dépôt Git, muni d'une notice de modèle et d'intégrations avec les bibliothèques employées dans ce livre. La popularité ne garantissant pas l'adéquation au besoin, effectuez vos recherches par tâche, vérifiez la fraîcheur et le nombre de téléchargements, et lisez attentivement la notice de modèle. Plusieurs autres plateformes complètent le Hub :

<!--en:b11284eb-->
* [ModelScope](https://modelscope.cn/), la plateforme d'Alibaba, héberge une large part de l'écosystème chinois des modèles ouverts, avec plus de 280 000 modèles en novembre 2026.

<!--en:50c40048-->
* [Kaggle Models](https://www.kaggle.com/models) propose des poids sélectionnés et directement reliés à l'infrastructure de compétitions et de notebooks de Kaggle (:numref:`sec_hosted_notebooks`).

<!--en:30e9ead0-->
* La [bibliothèque Ollama](https://ollama.com/library) maintient un catalogue resserré et vérifié de modèles empaquetés pour l'exécution locale (:numref:`sec_model_serving`).

<!--en:d3a7b0b8-->
* [`timm`](https://huggingface.co/timm) offre une vaste collection d'architectures dorsales pour la vision par ordinateur, tandis que [Civitai](https://civitai.com/) héberge des points de contrôle communautaires de génération d'images ainsi que des adaptateurs LoRA.

<!--en:0194f28a-->
### Jeux de données

<!--en:a63e5321-->
[Hugging Face Datasets](https://huggingface.co/datasets) (plus d'un million de jeux de données publics en novembre 2026) et [Kaggle](https://www.kaggle.com/datasets) couvrent la majorité des besoins en apprentissage supervisé. Pour les corpus textuels à l'échelle du préentraînement, la filiation part des archives brutes de [Common Crawl](https://commoncrawl.org/) vers des dérivés filtrés. [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) comptait 15 billions de *jetons* (tokens) lors de sa publication en 2024 et plus de 18,5 billions après l'ajout de collectes plus récentes, tandis que sa déclinaison multilingue FineWeb2 applique la même chaîne de filtrage à plus de 1000 langues. FineWeb constitue désormais une base ouverte courante pour le préentraînement, jouant le rôle qu'occupait C4 après sa publication avec T5 en 2019. Pour les paires image–texte, [DataComp](https://www.datacomp.ai/) offre une alternative à LAION mettant l'accent sur une construction et une évaluation rigoureusement contrôlées des corpus. Les corpus plus anciens ou très volumineux ne sont parfois distribués que via [Academic Torrents](https://academictorrents.com/). Quelle qu'en soit la provenance, les jeux de données possèdent des versions, des licences et des biais ou modes de défaillance documentés, tout comme les modèles : lisez toujours la documentation d'un jeu de données avant de l'adopter.

<!--en:8e2f2fc8-->
### Articles et code

<!--en:e2a51fef-->
Les nouveaux travaux paraissent d'abord sur [arXiv](https://arxiv.org/list/cs.LG/recent). [Hugging Face Papers](https://huggingface.co/papers) compose une sélection quotidienne et relie les prépublications à leur code. La plateforme a repris ce rôle lorsque Papers with Code, qui servait depuis des années d'index reliant articles, code et bancs d'essai, a fermé en juillet 2025 ; son adresse redirige désormais vers Hugging Face Papers et ses données historiques subsistent sous la forme d'une [archive figée](https://github.com/paperswithcode/paperswithcode-data). Cet épisode rappelle pourquoi un projet ne doit jamais dépendre d'un unique index externe. [Semantic Scholar](https://www.semanticscholar.org/) et [alphaXiv](https://www.alphaxiv.org/) facilitent la recherche bibliographique et la discussion scientifique. Le code publié réside généralement sur GitHub, où l'historique des tickets, les validations récentes et les reproductions rapportées par des tiers apportent des éléments d'appréciation précieux au-delà de l'article lui-même.

<!--en:6e3024d2-->
## Bancs d'essai et classements

<!--en:91ca44af-->
Un classement public ordonne les modèles selon une mesure donnée, alors qu'un projet a besoin d'un modèle performant sur une autre mesure : sa propre tâche. De plus, un banc d'essai statique vieillit : les modèles finissent par le saturer, ou ses questions fuitent dans les corpus d'entraînement. Deux retraits illustrent ces deux phénomènes. L'Open LLM Leaderboard, qui évaluait sur une batterie fixe plus de dix mille modèles ouverts, a dû renouveler ses épreuves en 2024 après leur saturation avant d'être définitivement retiré en 2025. En février 2026, OpenAI a cessé de publier ses scores sur SWE-bench Verified – un ensemble de vrais tickets GitHub destiné aux agents de programmation – en invoquant la contamination des données ainsi que des tests rejetant des correctifs pourtant valides, pour recommander à la place le banc plus exigeant [SWE-bench Pro](https://labs.scale.com/leaderboard/swe_bench_pro). La sélection de modèle croise dès lors plusieurs types d'indices :

<!--en:d3bacae0-->
* [Arena](https://arena.ai/), anciennement LMArena et Chatbot Arena, classe les modèles par préférence humaine à l'aveugle lors de duels par paires. Il mesure ce que les visiteurs du site préfèrent en moyenne, ce qui peut s'écarter des exigences de la tâche visée.

<!--en:42dca9b9-->
* [LiveBench](https://livebench.ai/) limite la contamination en publiant régulièrement de nouvelles questions tout en gardant confidentielles les plus récentes.

<!--en:d1744061-->
* Les bancs d'essai par compétence, tels que [SWE-bench](https://www.swebench.com/) pour les agents de programmation, évaluent une aptitude ciblée ; les mathématiques, les longs contextes et la sûreté disposent chacun des leurs.

<!--en:9c20ed5c-->
* [Artificial Analysis](https://artificialanalysis.ai/) compare conjointement la qualité, le prix et la latence selon les modèles et les fournisseurs d'accès.

<!--en:6a48e4e7-->
* Les [classements OpenRouter](https://openrouter.ai/rankings) ordonnent les modèles d'après le volume de jetons que les clients leur envoient réellement, une préférence révélée particulièrement éclairante lorsqu'elle diverge des classements fondés sur la seule qualité.

<!--en:84a5c2af-->
Une fois établie une présélection restreinte, construisez un petit jeu d'évaluation représentatif de la tâche cible et testez-y chaque candidat. Sur votre tâche, des modèles au coude-à-coude dans un classement généraliste s'écartent souvent bien davantage que ne le laissent penser leurs scores publics, et pas nécessairement dans le même ordre. La discipline d'évaluation pratiquée tout au long de cet ouvrage (données mises de côté, références simples pertinentes, analyse des erreurs) s'applique tout autant au *choix* d'un modèle qu'à son entraînement.

<!--en:461bb693-->
## Sources de veille

<!--en:6ec61dba-->
De nouveaux modèles, articles et outils paraissent chaque jour, et nul ne peut lire toutes les annonces. Un ensemble restreint et choisi de sources s'évalue bien plus sereinement qu'un flux continu. À titre d'exemple viable en novembre 2026 :

<!--en:c6cd78cc-->
* [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/), une communauté qui documente les sorties de modèles à poids ouverts, les quantifications, les mesures matérielles et les tentatives de reproduction.

<!--en:66bd6769-->
* La sélection quotidienne de Hugging Face Papers plutôt que les centaines de prépublications déposées chaque jour sur arXiv.

<!--en:288c3869-->
* Une lettre d'information hebdomadaire, telle que [*The Batch*](https://www.deeplearning.ai/the-batch/) d'Andrew Ng, [*Import AI*](https://importai.substack.com/) de Jack Clark ou [*Ahead of AI*](https://magazine.sebastianraschka.com/) de Sebastian Raschka.

<!--en:8772f5e3-->
* Les cours et la communauté [GPU MODE](https://github.com/gpu-mode/lectures) pour les aspects systèmes, ainsi que la [communauté EleutherAI](https://www.eleuther.ai/community) pour la recherche ouverte.

<!--en:2dce62e7-->
Les réseaux sociaux sont le canal privilégié par les laboratoires pour annoncer leurs résultats : servez-vous-en pour les découvrir, mais citez toujours l'article scientifique ou la notice de modèle. L'introduction de ce chapitre (:numref:`chap_appendix_tools`) recense des références de fond.

<!--en:c3787fe1-->
## Gestion des artefacts externes

<!--en:42c34af9-->
### Révisions figées

<!--en:5dde2c97-->
Un modèle ne se réduit pas à ses poids. Le *segmenteur* (tokenizer), le prétraitement, la configuration, la licence et la révision déterminent tous si un résultat pourra être reproduit (:numref:`fig_tools_model_artifact`).

<!--en:a375b7c0-->
![Un artefact de modèle réutilisable réunit configuration, poids, prétraitement, documentation et révision immuable.](../img/tools-ecosystem-artifact.svg)

<!--en:45b964ab-->
Les dépôts du Hub sont des dépôts Git, et la branche `main` avance dès que le propriétaire publie une nouvelle validation. Pour recharger exactement les mêmes fichiers demain, téléchargez une révision précise :

<!--en:8b3d1c8c-->
Un court manifeste consigne explicitement l'identité du modèle. En production, ajoutez-y les empreintes cryptographiques des fichiers, les versions des bibliothèques ainsi qu'un relevé d'évaluation :

<!--en:72f399f3-->
Ce même verrouillage s'applique aux artefacts *dérivés*. Un adaptateur LoRA dépourvu de la révision de son modèle de base est incomplet, et une conversion quantifiée (GGUF ou AWQ, voir la :numref:`sec_model_serving`) constitue un nouvel artefact dont la fidélité numérique par rapport à la source doit être vérifiée. Le champ `parent` de `Artifact` enregistre l'artefact à partir duquel un artefact dérivé a été produit.

<!--en:3800e5b4-->
### Sécurité et licences

<!--en:0adddbdb-->
Un modèle téléchargé est une entrée de votre chaîne d'approvisionnement logicielle et soulève les mêmes enjeux de sécurité et de licence que n'importe quelle bibliothèque tierce :

<!--en:cdae7bcc-->
* Privilégiez **safetensors**, un conteneur qui ne renferme que des tenseurs. Les anciens points de contrôle fondés sur pickle peuvent exécuter du code arbitraire au chargement. Le Hub analyse ces fichiers à la recherche de signatures malveillantes connues, ce qui réduit le risque sans l'éliminer.

<!--en:99d287cc-->
* L'option `trust_remote_code=True` exécute sur votre machine du code Python provenant du dépôt distant. Lisez et figez ce code, et n'activez cette option que lorsque l'architecture l'exige.

<!--en:22d9c135-->
* Le qualificatif « ouvert » recouvre un large éventail de licences : poids permissifs sous licence Apache ou MIT, licences d'utilisation acceptable assorties de seuils commerciaux, publications réservées à la recherche et modèles à accès restreint dont les conditions sont acceptées par compte utilisateur. Consignez la licence attachée à la révision figée, car un dépôt peut changer de licence d'une révision à l'autre.

<!--en:79328723-->
* Les clients du Hub mettent en cache chaque fichier téléchargé, et il est courant d'accumuler plusieurs dizaines ou centaines de gigaoctets dans `~/.cache/huggingface`. La commande `hf cache ls` inspecte le cache, `hf cache rm` supprime un dépôt ou une révision, et `hf cache prune` efface les révisions qui ne sont plus référencées par aucune branche ou étiquette ainsi que les téléchargements incomplets.

<!--en:cdabafa9-->
Grâce à ces habitudes, un modèle repéré sur une plateforme devient une dépendance que vous pouvez justifier, reproduire et auditer. Elles ne disent toutefois pas si ce modèle suffit pour votre tâche ; seule une évaluation sur vos propres données permet de trancher, et les exercices ci-dessous montrent quelle taille doit atteindre une telle évaluation pour départager deux modèles.

<!--en:30ac03ff-->
## Résumé

<!--en:74114123-->
Les modèles préentraînés, les jeux de données et les articles se trouvent principalement sur le Hugging Face Hub, sur ses plateformes complémentaires et sur arXiv. Les classements par préférence humaine, les bancs d'essai résistants à la contamination, les tests par compétence et les relevés de prix et de latence mesurent chacun une facette différente, et les bancs d'essai finissent par être retirés à mesure que les modèles les saturent ou les mémorisent, si bien qu'aucun classement unique ne suffit à arrêter un choix. La sélection d'un modèle repose sur une évaluation ciblée construite à partir de votre propre tâche et assortie de barres d'erreur. Tout artefact externe constitue une dépendance de votre chaîne logicielle : figez sa révision, privilégiez safetensors, relisez tout code distant et consignez sa licence ainsi que son artefact parent.

<!--en:2294243a-->
## Exercices

<!--en:e809b666-->
1. **Écarts de score sur Arena.** Arena (anciennement LMArena) ajuste le modèle de Bradley–Terry de la :numref:`sec_regularized` sur des votes par paires :cite:`Chiang.Zheng.Sheng.ea.2024` et exprime les scores sur l'échelle Elo. En négligeant les ex æquo, le modèle A bat alors le modèle B avec la probabilité
   $$P(A \succ B) = \frac{1}{1 + 10^{-(R_A - R_B)/400}},$$
   où $R_A$ et $R_B$ désignent les scores publiés.
    1. Calculez cette probabilité pour des écarts de score $R_A - R_B$ de 10, 20, 50 et 100 points.
    1. Linéarisez $P(A \succ B)$ au voisinage de $R_A = R_B$ et montrez qu'un écart $R_A - R_B$ estimé à partir de $v$ votes indépendants entre deux modèles de force comparable présente une erreur type d'environ $347/\sqrt{v}$ points. Combien de votes faut-il pour qu'un écart de 20 points se situe à deux erreurs types de zéro ?
    1. Le modèle A devance le modèle B de 20 points sur l'ensemble des votes. Sur les 10 % de votes exprimés sur des instructions ressemblant à votre tâche, B l'emporte dans 60 % des cas. Quel est le taux de victoire de A sur le reste des votes ? Qu'implique ce résultat pour le choix entre A et B ?
   :exlabel:`ex_software-ecosystem-rating-gaps`

<!--en:9ecaecba-->
1. **Ce que fige une révision.** Un dépôt Hugging Face peut être désigné par la branche `main`, par une étiquette telle que `v1.0`, par une référence de demande de fusion telle que `refs/pr/3`, ou par une empreinte de validation de 40 caractères.
    1. Lesquels de ces identifiants désignent toujours exactement les mêmes fichiers, et lesquels peuvent pointer vers des fichiers différents demain ? Qui a la possibilité de déplacer chacun d'eux ? Les dépôts de jeux de données sont adressés de la même manière, et `HuggingFaceFW/fineweb` conserve chaque version antérieure dans une branche portant son nom, par exemple `v1.3.0`. Quel identifiant de ce jeu de données un manifeste d'entraînement doit-il enregistrer ?
    1. Une validation figée d'un dépôt contient un fichier `config.json` dont l'entrée `auto_map` indique `"AutoModelForCausalLM": "other-org/shared-code--modeling.MyModel"`. Avec `trust_remote_code=True`, `transformers` importe alors `modeling.py` depuis le dépôt `other-org/shared-code`. Lisez `get_class_from_dynamic_module` dans `transformers/dynamic_module_utils.py`. Quelle révision de `modeling.py` s'exécute lorsque vous ne passez `revision` qu'avec votre empreinte de validation, et que doit par conséquent consigner le manifeste ?
    1. Citez trois facteurs extérieurs à l'ensemble des dépôts impliqués susceptibles de modifier malgré tout les sorties du modèle chargé lorsque chaque dépôt est figé sur une empreinte de validation précise.

<!--en:da79bc8c-->
1. [code] **Exécution de code au chargement.** Le module `pickle` de Python reconstruit un objet en invoquant l'objet appelable renvoyé par sa méthode `__reduce__`, muni des arguments qu'elle fournit.
    1. Écrivez une classe dont la méthode `__reduce__` renvoie `(print, ("code ran during load",))`. Enregistrez-en une instance avec `torch.save` à l'intérieur d'un dictionnaire contenant également un tenseur, puis chargez le fichier deux fois avec `torch.load` : d'abord avec les arguments par défaut, puis avec `weights_only=False`. Que se passe-t-il dans chaque cas ? Quel fichier du dépôt `openai-community/gpt2` – qui contient aussi `model.safetensors`, `tf_model.h5` et `flax_model.msgpack` – est lu par ce même mécanisme de désérialisation pickle ?
    1. Avec `weights_only=True`, `torch.load` continue d'interpréter le flux d'instructions pickle, mais n'autorise qu'une liste blanche de classes et de fonctions. Dans PyTorch 2.5.1 et les versions antérieures, cette restriction pouvait être contournée, de sorte que le chargement d'un fichier forgé exécutait du code arbitraire (CVE-2025-32434). Pourquoi un chargeur safetensors n'a-t-il besoin d'aucune liste blanche de ce genre ? Quels risques subsistent lorsque vous chargez un modèle safetensors provenant d'un dépôt auquel vous ne faites pas confiance ?

<!--en:9800612e-->
1. [extended] **Sélection de modèle adaptée à une tâche.** ● Choisissez une tâche que vous connaissez bien, par exemple répondre à des questions d'assistance dans votre domaine ou extraire des champs structurés à partir de documents que vous traitez.
    1. Présélectionnez trois modèles à l'aide d'Arena ou de LiveBench, d'un banc d'essai correspondant à la compétence requise par votre tâche et d'Artificial Analysis. Où les classements divergent-ils ? Expliquez chaque désaccord par ce que mesurent précisément les classements concernés.
    1. Construisez un jeu d'évaluation issu de votre tâche. Dimensionnez-le grâce à l'analyse d'erreur type par comparaisons appariées de la :numref:`subsec_mdl-paired-comparisons` pour le plus petit écart d'exactitude susceptible de modifier votre décision. Ajoutez une référence aléatoire et une référence heuristique simple, telle que la réponse majoritaire ou la recherche de mots-clés.
    1. Exécutez les modèles présélectionnés et les références sur ce jeu d'évaluation. Indiquez chaque score accompagné de son erreur type ainsi que chaque différence entre deux modèles accompagnée de son erreur type appariée. Quelles différences sont statistiquement résolues, et votre classement final concorde-t-il avec les classements publics ?

    *Adapté de Chip Huyen, [Machine Learning Systems Design](https://huyenchip.com/machine-learning-systems-design/design-a-machine-learning-system.html), « Model selection ».*
   :exlabel:`ex_software-ecosystem-pick-task-you-care`

<!--en:994bc08b-->
1. [code] **Un conteneur de tenseurs écrit de zéro.** ● Un fichier safetensors se compose d'un entier non signé sur 8 octets en boutisme petit-boutiste $N$, d'un en-tête JSON UTF-8 de $N$ octets, puis d'un tampon d'octets brut. L'en-tête associe à chaque nom de tenseur son type `dtype` (tel que `"F32"` ou `"I64"`), sa forme `shape` et ses positions `data_offsets`, une paire `[begin, end)` d'indices d'octets relatifs au début du tampon. Une clé facultative `__metadata__` associe des chaînes de caractères à des chaînes de caractères. Les tenseurs sont stockés en ordre petit-boutiste et selon une disposition ligne par ligne.
    1. Écrivez `save_tensors(path, tensors, metadata)` et `load_tensors(path)` pour des dictionnaires de tableaux NumPy en n'utilisant que `json`, `struct` et `numpy`. Vérifiez qu'un aller-retour restitue exactement les tableaux. Si le paquet `safetensors` est installé, vérifiez également que `safetensors.numpy.load_file` relit vos fichiers.
    1. Ajoutez à `load_tensors` un argument permettant de charger un seul tenseur nommé via `np.memmap` sans lire le reste du tampon.
    1. Lisez uniquement l'en-tête de `model.safetensors` à la révision `607a30d783dfa663caf39e06633721c8d4cfcd7e` de `openai-community/gpt2` à l'aide de deux requêtes HTTP par plages d'octets, puis comptez le nombre total de valeurs stockées à partir des formes. Pourquoi ce total dépasse-t-il les 124 millions de paramètres de GPT-2 small ?
    1. Dressez la liste des vérifications qu'un chargeur doit effectuer avant de se fier à un en-tête provenant d'une source inconnue. Construisez un fichier mal formé violant chacune de ces vérifications et confirmez que votre chargeur les rejette tous.

<!--en:22e59a86-->
[Discussions](https://d2l.discourse.group/t/36845)

<!--en:76552394-->
Écosystème : modèles préentraînés, jeux de données, classements et sûreté de la chaîne logicielle<br>**plateformes de modèles · FineWeb et DataComp · contamination des bancs d'essai · score Elo Arena · verrouillage par empreinte Git · safetensors et pickle · licences**

<!--en:5722cf67-->
::: {.slide title="Les ressources externes sont des dépendances de la chaîne logicielle"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:14a8fba9-->
- **1. Découverte et sélection métier :** parmi plus de 3 millions de points de contrôle publics, présélectionner quelques candidats et vérifier si leurs scores publics se confirment sur les données du domaine cible.

<!--en:fccf1f95-->
- **2. Identité bit à bit et reproductibilité :** figer l'empreinte SHA Git exacte sur 40 caractères des poids, de la configuration et du segmenteur afin que les exécutions restent identiques six mois plus tard.

<!--en:e243832e-->
- **3. Sécurité et conformité juridique :** exiger `safetensors` pour prévenir l'exécution de code arbitraire via pickle et vérifier la licence attachée à la révision exacte avant tout déploiement.

<!--en:4a283476-->
::: {.slide title="Où la communauté héberge les modèles et les poids"}

<!--en:a1e47a6f-->
[Dépôts de modèles]{.kicker}

<!--en:66042de8-->
- **Plateformes généralistes :** Hugging Face Hub ($3\text{M+}$ dépôts Git avec `safetensors` et notices de modèles) et ModelScope ($280\text{K+}$ modèles).

<!--en:ba0384eb-->
- **Catalogues hébergés et locaux :** Kaggle Models se monte directement sous `/kaggle/input` sans téléchargement, tandis qu'Ollama regroupe poids GGUF quantifiés et gabarits de dialogue.

<!--en:42d5fa29-->
- **Collections spécialisées :** `timm` standardise les architectures de vision PyTorch et Civitai héberge des adaptateurs de modèles de diffusion.

<!--en:5011ce52-->
::: {.slide title="Jeux de données ouverts et filiation des corpus à l'échelle du Web"}

<!--en:0cfcd846-->
[Dépôts de données]{.kicker}

<!--en:97d1ae16-->
- **Filiation du préentraînement textuel Web :** archives WARC brutes Common Crawl $\to$ **C4** filtré (T5, 2019) $\to$ **FineWeb** ($15\text{T}\to 18.5\text{T+}$ jetons dédupliqués) et **FineWeb2** ($1{,}000+$ langues).

<!--en:325f6874-->
- **Corpus supervisés et multimodaux :** HF/Kaggle Datasets fournit la lecture en flux Arrow, **DataComp** assemble des paires image–texte auditables et Academic Torrents distribue des archives de plusieurs téraoctets.

<!--en:a8bd8adf-->
::: {.slide title="Suivre les articles, le code et les reproductions"}

<!--en:dc34dc41-->
[Découverte scientifique]{.kicker}

<!--en:f5cd3ea0-->
- **Canaux principaux :** **arXiv** (`cs.LG`, `cs.CL`, `cs.CV`), **Hugging Face Papers** (reliant directement les prépublications aux poids, jeux de données et dépôts GitHub) et **Semantic Scholar / alphaXiv**.

<!--en:77cfe49d-->
- **Leçon de Papers with Code (fermé en juillet 2025) :** un index central peut disparaître – ne jamais faire dépendre une chaîne de construction ou d'évaluation de la disponibilité d'un unique site externe.

<!--en:e37abf3d-->
::: {.slide title="Pourquoi les classements statiques vieillissent et saturent"}

<!--en:594ccb1e-->
[Usure des bancs d'essai]{.kicker}

<!--en:70a153c2-->
- **Trois mécanismes d'usure (loi de Goodhart) :** contamination du jeu de test dans les collectes Web, surapprentissage de sélection à force de fusions de points de contrôle, et plafonnement sur des tests unitaires imparfaits.

<!--en:c6e0f98e-->
- **Retraits emblématiques :** l'**Open LLM Leaderboard** statique a été retiré en 2025 après saturation, et **SWE-bench Verified** a laissé place à **SWE-bench Pro**, conçu pour résister à la contamination (févr. 2026).

<!--en:25e20a8e-->
::: {.slide title="Cinq sources complémentaires d'évaluation des modèles"}

<!--en:0db7f655-->
[Évaluer les candidats]{.kicker}

<!--en:4a924f3b-->
- **Préférence humaine et tests dynamiques :** **Arena** (`arena.ai`) mesure la préférence humaine par duels à l'aveugle (score Elo), tandis que **LiveBench** renouvelle des questions objectives gardées secrètes pour déjouer la contamination.

<!--en:1bd88520-->
- **Compétences, économie et usage réel :** croiser les bancs par compétence (SWE-bench Pro), **Artificial Analysis** (qualité par rapport aux tok/s et aux $\$/\text{M}$ de jetons) et le volume réel de jetons sur **OpenRouter**.

<!--en:7d746d8f-->
::: {.slide title="Résolution statistique des scores Elo par paires sur Arena"}

<!--en:562533ca-->
[Modèle Elo de Bradley-Terry]{.kicker}

<!--en:4e0e18dd-->
- **Taille d'échantillon requise :** un écart de $+20$ points Elo ($52.9\%$ de victoires) exige **$v \ge (347/10)^2 \approx 1{,}204$ duels directs** rien que pour atteindre $2\,\text{SE}$.

<!--en:0d249d00-->
- **Inversion par mélange de domaines :** un modèle en tête de $+20$ points Elo au global peut tout à fait perdre dans **$40\%\text{--}60\%$** des cas sur les $10\%$ d'instructions correspondant à la tâche visée.

<!--en:5c9dca94-->
::: {.slide title="Discipline d'évaluation spécifique à la tâche"}

<!--en:0275ea91-->
[Sélection métier]{.kicker}

<!--en:142e625a-->
- **1. Présélectionner 3–4 candidats :** filtrer les classements publics selon la licence, le nombre de paramètres et le plafond de VRAM ou de latence.

<!--en:9ec971e6-->
- **2. Dimensionner un jeu d'évaluation apparié :** échantillonner des entrées réelles, choisir $n$ via l'erreur type appariée $\text{SE} = \sqrt{(p_{10} + p_{01})/n}$, et inclure des références triviales et heuristiques rapides.

<!--en:5e6e3436-->
- **3. Inspecter les paires discordantes :** examiner les exemples où Modèle A $\neq$ Modèle B avant toute mise en production.

<!--en:68c1aca9-->
::: {.slide title="Anatomie d'un artefact de modèle reproductible"}

<!--en:e92caa5b-->
[Identité d'un artefact]{.kicker}

<!--en:178563f0-->
Un « modèle » ne se résume jamais à un fichier de tenseurs de poids – reproduire ses prédictions impose de figer cinq composants couplés à une révision immuable :

<!--en:490035e7-->
- **1. Configuration (`config.json`, `generation_config.json`) :** hyperparamètres d'architecture, mise à l'échelle RoPE et paramètres d'échantillonnage ou jetons d'arrêt par défaut.

<!--en:33d6d0b8-->
- **2. Poids (`*.safetensors`) :** paramètres tensoriels dans un type numérique ou format de quantification exact.

<!--en:da602b6f-->
- **3. Prétraitement et segmenteur (`tokenizer.json`, gabarit de dialogue) :** fusions du vocabulaire, identifiants des jetons spéciaux et formatage des rôles système et utilisateur.

<!--en:e544f7a4-->
- **4. Documentation et licence (`README.md`, `LICENSE`) :** usage prévu, résultats d'évaluation et conditions juridiques propres à cette révision.

<!--en:ab1c100a-->
- **5. Révision immuable (SHA Git sur 40 caractères) :** verrouille simultanément les quatre composants à un instant donné.

<!--en:08d7f53a-->
::: {.slide title="Figer des révisions immuables et consigner un manifeste" layout="tight"}

<!--en:f61edcd4-->
[Verrouillage des dépendances]{.kicker}

<!--en:23dce963-->
Les dépôts du Hub sont des dépôts Git : la branche `main`, une étiquette de version (`v1.0`) ou une référence de demande de fusion (`refs/pr/3`) peuvent toutes être déplacées ou réécrites par le propriétaire du dépôt du jour au lendemain.

<!--en:6f9f2502-->
- **Figer l'empreinte SHA de validation sur 40 caractères :**

<!--en:918d9582-->
- **Tracer la filiation avec `parent` :** un adaptateur LoRA ou un export quantifié GGUF/AWQ est incomplet s'il ne consigne pas le SHA exact `parent` du modèle de base dont il dérive.

<!--en:9c7befea-->
::: {.slide title="Figer des révisions immuables et consigner un manifeste (code)" layout="tight"}

<!--en:f61edcd4-2-->
[Verrouillage des dépendances]{.kicker}

<!--en:f80d8a47-->
::: {.slide title="Sécurité des points de contrôle : failles pickle face à safetensors"}

<!--en:ad78bed4-->
[Désérialisation sûre]{.kicker}

<!--en:10ed3fea-->
- **Pourquoi les anciens fichiers `pickle` (`.bin` / `.pt`) sont dangereux :** `pickle` est une machine virtuelle à pile dont l'instruction `__reduce__` invoque des objets appelables Python arbitraires au chargement (`torch.load(..., weights_only=False)` exécute ainsi du code arbitraire) ; même la liste blanche de `weights_only=True` a pu être contournée (**CVE-2025-32434**).

<!--en:46655f28-->
- **Pourquoi `safetensors` est sûr par construction :** stocke une taille d'en-tête sur 8 octets, un en-tête JSON UTF-8 pur (`dtype`, `shape`, décalages `[begin, end)`) et les octets bruts des tenseurs – aucune instruction exécutable et projection mémoire `mmap` immédiate sans copie.

<!--en:d67db5d6-->
::: {.slide title="Auditer le code distant, les licences et le cache disque local"}

<!--en:16511db8-->
[Exploitation de la chaîne logicielle]{.kicker}

<!--en:226c3219-->
- **1. `trust_remote_code=True` et `auto_map` :** exécute les fichiers `.py` du dépôt ; si `config.json` pointe vers un dépôt de code externe, figer **les deux** empreintes SHA.

<!--en:61463762-->
- **2. Licence attachée au SHA figé :** distinguer Apache-2.0 ou MIT des licences d'utilisation acceptable avec plafonds d'utilisateurs actifs et des poids non commerciaux CC-BY-NC.

<!--en:bd5b8c10-->
- **3. Hygiène du cache disque :** inspecter et purger les fichiers obsolètes de `~/.cache/huggingface` avec `hf cache ls`, `hf cache rm` et `hf cache prune`.

<!--en:d116609d-->
::: {.slide title="Composer une veille technique à fort rapport signal sur bruit"}

<!--en:36b7e254-->
[Veille scientifique]{.kicker}

<!--en:17dcb972-->
Face à des centaines de prépublications et de mises en ligne quotidiennes, remplacer le défilement continu des réseaux sociaux par un petit ensemble vérifiable de sources primaires :

<!--en:8f84d772-->
- **Sélection scientifique quotidienne et hebdomadaire :**
  - **Hugging Face Papers :** prépublications sélectionnées quotidiennement par la communauté et reliées au code et aux poids.
  - **Une lettre technique de synthèse :** p. ex. *Ahead of AI* de Sebastian Raschka, *Import AI* de Jack Clark ou *The Batch* d'Andrew Ng.

<!--en:6a63e0dc-->
- **Systèmes, noyaux matériels et vérification empirique :**
  - **Discussions `r/LocalLLaMA` et `llama.cpp` :** tests réels de quantification, mesures de débit et rapports de reproduction.
  - **GPU MODE et EleutherAI :** cours approfondis sur les noyaux GPU, retours d'expérience sur l'entraînement distribué et recherche ouverte sur le préentraînement.

<!--en:43c8a806-->
- **Règle de citation :** utiliser les annonces pour découvrir un travail, mais toujours vérifier et citer l'article primaire, la fiche technique de données ou la notice de modèle.

<!--en:c041d63c-->
::: {.slide title="Vérification des acquis : classements, verrouillage et sécurité"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:e05a9405-->
Évaluer la rigueur d'analyse et de gestion des dépendances sur ces trois questions :

<!--en:d9f19391-->
1. Deux modèles sont séparés de $15$ points Elo au classement Arena après $v = 400$ duels directs. Cet écart est-il statistiquement significatif ?

<!--en:b7e96963-->
2. Chaque dépôt de la chaîne de traitement est figé sur une empreinte SHA de 40 caractères et charge `model.safetensors`. Citer trois facteurs *extérieurs* aux dépôts du Hub capables malgré tout de modifier les sorties du modèle d'une machine à l'autre.

<!--en:19f62a62-->
3. L'inspection de l'en-tête `safetensors` de `openai-community/gpt2` (GPT-2 small, $124\text{M}$ de paramètres) et la somme des formes de tenseurs du fichier donnent $\sim 137\text{M}$ de valeurs. Pourquoi cette somme dépasse-t-elle $124\text{M}$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:5f20bca3-->
1. **Non.** Avec $v = 400$ votes, l'erreur type vaut $\text{SE} \approx 347 / \sqrt{400} = 17.35$ points Elo. Un écart de $15$ points se situe à moins de $1\,\text{SE}$ de zéro (pleinement dans le bruit d'échantillonnage).

<!--en:8e32f93a-->
2. (i) **Versions du moteur d'inférence ou des noyaux et non-associativité flottante matérielle** (version CUDA/cuBLAS/vLLM, architecture GPU, taille du lot modifiant l'ordre de réduction) ; (ii) **instruction système, gabarit de dialogue ou sorties dynamiques d'horloge et d'outils** ; (iii) **échantillonnage pseudo-aléatoire non initialisé ou dépendant du matériel** (`temperature > 0`).

<!--en:18602965-->
3. Le fichier stocke également des tampons hors paramètres : les masques d'attention causale `attn.bias` de forme $1 \times 1 \times 1024 \times 1024$ dans chacune des 12 couches ($12 \times 1024^2 \approx 12.6\text{M}$ de valeurs). En les ajoutant aux 124,4M de paramètres, on retrouve exactement la somme de l'en-tête.

<!--en:72fb60e6-->
::: {.slide title="Résumé : s'orienter dans l'écosystème ouvert"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:997bdde2-->
| Couche de l'écosystème | Écueil fréquent | Bonne pratique d'ingénierie |

<!--en:dacb4f13-->
| **Découverte de modèles et de jeux de données** | Choisir selon le compteur brut de téléchargements ou l'écho médiatique | Filtrer par tâche, licence, fraîcheur et adéquation matérielle ; lire les notices de modèle et de jeu de données |

<!--en:c705f39c-->
| **Lecture des classements** | Traiter un unique classement statique comme vérité absolue | Croiser Arena, LiveBench, bancs par compétence, Artificial Analysis et volumes OpenRouter |

<!--en:3565369e-->
| **Sélection de modèle** | Déployer le premier d'un classement sans test sur le domaine cible | Construire un jeu d'évaluation métier dimensionné par erreur type appariée face à des références simples |

<!--en:185c98b6-->
| **Reproductibilité des versions** | Charger `revision="main"` ou des étiquettes de version mobiles | Figer des empreintes SHA Git de 40 caractères et consigner la filiation `parent` dans un manifeste |

<!--en:b316cb0c-->
| **Sécurité des points de contrôle** | Charger des fichiers pickle `.bin` / `.pt` non fiables ou du code distant non relu | Exiger `safetensors`, auditer et figer tout module `trust_remote_code=True` sur l'ensemble des dépôts liés |

<!--en:aca7f132-->
| **Licences et hygiène disque** | Supposer que « poids ouverts » équivaut à Apache-2.0 ; saturer le disque avec le cache | Enregistrer la licence du SHA exact figé et purger `~/.cache/huggingface` via `hf cache prune` |
