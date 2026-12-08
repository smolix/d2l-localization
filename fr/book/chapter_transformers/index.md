<!--en:325423f8-->
# Transformeurs

<!--en:e785897f-->
Le :numref:`chap_attention` a développé la couche d'attention multi-têtes, les encodages positionnels et les variantes d'attention qui passent à l'échelle sur de longs contextes. L'attention seule n'est toutefois qu'un opérateur de mélange de jetons : sans transformations non linéaires par jeton, connexions résiduelles ni normalisation, l'empilement de couches d'attention ne forme pas un réseau profond entraînable. Ce chapitre assemble l'attention au sein d'architectures complètes de **transformeurs** (transformers) :cite:`Vaswani.Shazeer.Parmar.ea.2017` et étudie la manière dont on les entraîne, les sert en inférence et les met à l'échelle.

<!--en:2bb20a08-->
Nous commençons par construire et entraîner la pile causale de bout en bout. La :numref:`sec_transformer-block` associe l'attention multi-têtes à un réseau à propagation avant position par position au sein d'un flux résiduel à pré-normalisation (`RMSNorm` et `SwiGLU`), en montrant pourquoi la mise à l'échelle des projections résiduelles ($1/\sqrt{2L}$) et la normalisation des requêtes et des clés maintiennent bornées les normes du signal et les logits d'attention au fil de la profondeur. La :numref:`sec_gpt` empile ces blocs causaux entre des plongements de jetons et une tête de modélisation du langage à poids liés, entraîne un GPT au niveau de l'octet sur WikiText-103 face à un modèle récurrent équivalent, charge les poids préentraînés de GPT-2 (`124M`) pour examiner l'échantillonnage par température et top-$k$, puis dégage la recette architecturale commune aux LLM modernes à poids ouverts (:numref:`sec_modern-recipe`). Comme la génération autorégressive naïve recalcule l'intégralité du préfixe à chaque pas, la :numref:`sec_kv-cache` introduit la mémoire cache clés-valeurs, oppose sur le modèle roofline matériel la phase de préremplissage limitée par le calcul à la phase de décodage limitée par la bande passante mémoire, et comprime le cache selon le nombre de têtes (attention à requêtes groupées et multi-requêtes), la largeur de canal (projections clés-valeurs de faible rang) et la longueur de séquence (fenêtres glissantes avec puits d'attention).

<!--en:77ccb35a-->
Toutes les tâches ne se ramènent pas à la génération causale de texte. La :numref:`sec_transformer` oppose les décodeurs causaux aux encodeurs bidirectionnels entraînés par modélisation masquée du langage :cite:`Devlin.Chang.Lee.ea.2018` ainsi qu'aux architectures séquence-à-séquence encodeur-décodeur couplées par attention croisée, y compris les goulots d'étranglement latents de taille fixe :cite:`Jaegle.Gimeno.Brock.ea.2021`. La :numref:`sec_vision-transformer` applique ensuite directement l'encodeur bidirectionnel aux images en projetant des patchs de pixels disjoints en plongements de jetons :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`, et compare la structure positionnelle 2D apprise ainsi que l'efficacité en données à celles d'un ResNet de même nombre de paramètres.

<!--en:fe1fa0b4-->
Enfin, nous abordons le passage à l'échelle et le calcul conditionnel. La :numref:`sec_scaling-laws` dénombre les paramètres ($N \approx 12 L d^2$) et les FLOP d'entraînement ($C \approx 6 N D$), entraîne une grille de 15 modèles, exploite les ajustements publiés en lois de puissance de Chinchilla :cite:`kaplan2020scaling,hoffmann2022training` pour tracer les courbes IsoFLOP et la répartition optimale à budget de calcul fixé, puis explique pourquoi le coût d'inférence sur l'ensemble du cycle de vie pousse le préentraînement moderne vers des modèles plus compacts entraînés bien au-delà du rapport jetons/paramètres de Chinchilla. La :numref:`sec_moe` découple la capacité stockée en paramètres des FLOP par jeton en remplaçant le réseau à propagation avant dense par une banque d'experts routés :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017,fedus2022switch`, en comparant l'équilibrage par perte auxiliaire au contrôle sans perte par biais de routeur :cite:`Wang.Gao.Zeng.ea.2024`, tandis que la :numref:`sec_transformers-further-reading` passe en revue les prolongements portant sur le placement de la normalisation, l'attention latente et le décodage spéculatif.

<!--en:e6c857bf-->
Transformeurs : d'un bloc isolé aux architectures de pointe<br>**flux résiduel · pré-normalisation et SwiGLU · GPT · cache KV et roofline · encodeurs et ViT · lois d'échelle · mélange d'experts**

<!--en:296b0aa1-->
::: {.slide title="Pourquoi l'attention seule ne suffit pas"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:8fb6c38e-->
- **Absence de non-linéarité par jeton :** sans FFN position par position, un empilement de couches d'attention ne peut pas synthétiser de caractéristiques non linéaires hiérarchiques au sein du vecteur de chaque jeton.

<!--en:5b46cad7-->
- **Instabilité en profondeur et mur de bande passante :** les piles profondes exigent un flux résiduel pré-normalisé, et la génération lit en continu depuis la mémoire HBM les $12 L d^2$ poids des blocs ainsi que le cache KV.

<!--en:4068a1dd-->
::: {.slide title="Les quatre piliers architecturaux du chapitre §{num:chap_transformers}"}

<!--en:c7d201c1-->
[Feuille de route architecturale]{.kicker}

<!--en:253ff008-->
- **1. Construire et entraîner (§§{sec_transformer-block}–§{num:sec_gpt}) :** pré-normalisation, `RMSNorm`, `QK-Norm`, échelle en $1/\sqrt{2L}$, `SwiGLU` et préentraînement d'un GPT à décodeur seul.

<!--en:af465b30-->
- **2. Servir et comprimer (§{sec_kv-cache}) :** mise en cache KV, analyse roofline, GQA, MLA de faible rang et puits d'attention.

<!--en:a69656bd-->
- **3. Recâbler et passer à l'échelle (§§{sec_transformer}–§{num:sec_moe}) :** encodeurs, attention croisée, patchs ViT, lois d'échelle de Chinchilla et mélange parcimonieux d'experts (MoE).

<!--en:bf119ab2-->
::: {.slide title="Bancs d'essai concrets sur un seul GPU à travers le chapitre §{num:chap_transformers}"}

<!--en:ff9e6bb1-->
[Exemples fil conducteur]{.kicker}

<!--en:b30403f7-->
- Chaque mécanisme architectural de ce chapitre est vérifié sur des modèles reproductibles qui s'entraînent ou se profilent sur un seul GPU en quelques minutes :

<!--en:f8ebc089-->
- **Validation de bout en bout :** des audits d'initialisation à 32 couches et du préentraînement WikiText-103 au niveau de l'octet jusqu'au profilage roofline sur RTX 4090, une grille d'échelle à 15 modèles et un routage MoE à 8 experts.

<!--en:9913bfa1-->
::: {.slide title="Du transformeur de 2017 à la recette moderne"}

<!--en:688e3215-->
[La recette moderne]{.kicker}

<!--en:aeced3fa-->
- Chaque modèle de ce chapitre est une instance d'un unique constructeur paramétré dont les valeurs par défaut correspondent aux LLM de pointe à poids ouverts (`RMSNorm`, `RoPE`, `SwiGLU`, GQA/MLA, MoE).

<!--en:b3f79a21-->
- **À suivre (§{sec_transformer-block} Le bloc de transformeur) :** comment la pré-normalisation, `RMSNorm`, `QK-Norm` et `SwiGLU` évitent l'effondrement des jetons et maintiennent des gradients bien conditionnés en profondeur.
