<!--en:c3e528a8-->
# Réseaux de neurones convolutifs modernes

<!--en:fcbebf97-->
Munis des mécanismes des couches convolutives et de LeNet (:numref:`chap_cnn`), nous retraçons maintenant une décennie de conception d'architectures convolutives, depuis la percée d'AlexNet sur ImageNet en 2012 jusqu'au dialogue du début des années 2020 entre réseaux convolutifs et transformeurs de vision. Plutôt que de traiter chaque modèle jalon comme un objet isolé, nous nous demandons quel goulot d'étranglement a motivé chaque avancée architecturale et constituons une boîte à outils cumulative tout au long du chapitre.

<!--en:b5e7c447-->
Les premières sections passent de couches assemblées à la main à des blocs de construction modulaires. AlexNet (:numref:`sec_alexnet`) montre comment l'apprentissage de représentations de bout en bout a supplanté les chaînes de vision conçues à la main dès lors que de vastes jeux de données étiquetés et les GPU ont convergé, en introduisant les activations ReLU, le dropout, l'augmentation de données et un calendrier du taux d'apprentissage à échauffement et décroissance cosinus réutilisé dans tout le chapitre, tout en révélant un vif déséquilibre entre le calcul convolutif et le nombre de paramètres de la tête dense. VGG, Network in Network (NiN) et GoogLeNet (:numref:`sec_blocks`) corrigent ce déséquilibre en organisant les réseaux en blocs $3 \times 3$ répétables, en mélangeant les canaux par pixel à l'aide de convolutions $1 \times 1$, en remplaçant les têtes denses massives par un pooling global par moyenne et en combinant des branches multi-échelles parallèles au sein d'un schéma module d'entrée–corps–tête.

<!--en:4e79ff87-->
Les sections médianes passent à l'échelle en profondeur et en efficacité matérielle. Les couches de normalisation (:numref:`sec_batch_norm`) standardisent les activations intermédiaires sur le mini-lot ou au sein de chaque exemple individuel, rendant les couches cachées insensibles à l'échelle des poids et élargissant de plusieurs ordres de grandeur la plage des taux d'apprentissage utilisables. Les réseaux résiduels (:numref:`sec_resnet`) résolvent la dégradation d'optimisation des empilements simples profonds grâce à des raccourcis additifs $\mathbf{x} + g(\mathbf{x})$ qui placent l'application identité en $g = 0$, avant d'étendre le bloc par des convolutions groupées (ResNeXt) et par la concaténation de caractéristiques (DenseNet). Les réseaux convolutifs efficaces (:numref:`sec_efficient_cnns`) hissent la latence, la mémoire et l'énergie au même rang que l'exactitude grâce à la factorisation séparable par canal, aux goulots d'étranglement inversés, à la mise à l'échelle composée, aux portes de compression-excitation et à la reparamétrisation structurelle, tout en expliquant pourquoi le nombre d'opérations diverge souvent du temps réel d'exécution sur GPU.

<!--en:e931cb7c-->
Les dernières sections démêlent la méthodologie d'entraînement de l'architecture. Les recettes d'entraînement modernes (:numref:`sec_training_recipes`) montrent que l'optimisation et la régularisation contemporaines (AdamW, échauffement cosinus, lissage des étiquettes, Mixup, CutMix, profondeur stochastique et moyennage des poids) représentent plusieurs points de pourcentage d'exactitude sur ImageNet à architecture ResNet inchangée. En maintenant fixe une telle recette, ConvNeXt (:numref:`sec_convnext`) modernise un ResNet pas à pas jusqu'à égaler les transformeurs de vision hiérarchiques sans mécanisme d'attention, et les espaces de conception de réseaux convolutifs (:numref:`sec_cnn-design`) comparent les distributions empiriques d'erreur sur des populations échantillonnées afin de distiller les règles structurelles simples de la famille RegNet.

<!--en:e0422d3d-->
Réseaux de neurones convolutifs modernes<br>**AlexNet · blocs · normalisation · raccourcis résiduels · réseaux convolutifs efficaces · recettes d'entraînement · ConvNeXt · RegNet**

<!--en:c9a3fb38-->
::: {.slide title="Pourquoi empiler davantage de couches de type LeNet échoue en pratique"}

<!--en:acc8203e-->
[Le problème central]{.kicker}

<!--en:8e2134cc-->
- **Dérive du signal et dégradation :** les sigmoïdes contractent les gradients d'un facteur $\le 1/4^L$ ; même avec ReLU + BN, un réseau simple à 56 couches s'entraîne moins bien qu'un réseau à 20 couches (perte d'environ $\approx 0.28$ contre $0.20$).

<!--en:42c9fb0c-->
- **Surpoids à 92 % de la tête dense et FLOP face à la latence :** AlexNet et VGG concentrent $>92\%$ des poids dans la tête ; les convolutions par canal réduisent les MAC d'un facteur $8\times$ mais se heurtent à la bande passante mémoire du GPU.

<!--en:8dc95df8-->
- **Effet confondant des recettes :** à elle seule, une recette moderne (LAMB, perte BCE, RandAugment/Mixup/CutMix, 600 époques) ajoute $4.3$ points à un ResNet-50 inchangé ($76.1\% \to 80.4\%$).

<!--en:38b564de-->
::: {.slide title="Boîte à outils architecturale au fil du chapitre"}

<!--en:99e0030a-->
[Plan du chapitre]{.kicker}

<!--en:a7bdbd8d-->
- **§§{sec_alexnet}–§{num:sec_blocks} (AlexNet, VGG, NiN, GoogLeNet) :** ReLU, dropout, blocs $3 \times 3$, goulots d'étranglement $1 \times 1$ et pooling global par moyenne au sein d'un gabarit module d'entrée–corps–tête.

<!--en:c5d48b77-->
- **§§{sec_batch_norm}–§{num:sec_resnet} (Normalisations et résidus) :** BatchNorm, LayerNorm, GroupNorm, raccourcis additifs $\mathbf{x} + g(\mathbf{x})$, blocs ResNeXt groupés et concaténation DenseNet.

<!--en:136cab62-->
- **§§{sec_efficient_cnns}–§{num:sec_cnn-design} (Efficacité, recettes, ConvNeXt, RegNet) :** factorisation par canal, fusion RepVGG, AdamW/Mixup/EMA, blocs ConvNeXt $7 \times 7$ et fonctions de répartition empiriques d'erreur sur des populations.

<!--en:a2a396a1-->
::: {.slide title="Trois invariants unificateurs de conception"}

<!--en:acd261d6-->
[Modèles mentaux fondamentaux]{.kicker}

<!--en:c98fd784-->
- **1. Champ récepteur par FLOP et GAP :** des convolutions $3 \times 3$ empilées couvrent $5 \times 5$ ($18c^2$ contre $25c^2$) ou $7 \times 7$ ($27c^2$ contre $49c^2$) avec davantage de non-linéarités ; le GAP élimine les têtes de 43M de paramètres.

<!--en:b524125d-->
- **2. Invariance d'échelle et classes emboîtées :** $\textrm{BN}(a\mathbf{w}^\top\mathbf{h}) = \textrm{BN}(\mathbf{w}^\top\mathbf{h})$, et $\mathbf{x} + g(\mathbf{x})$ maintient l'identité en $g=0$ ($\mathcal{F} \subseteq \mathcal{F}'$).

<!--en:7d7f0815-->
- **3. Factorisation et intensité arithmétique :** les convolutions séparables par canal ramènent les MAC à $1/c_\textrm{o} + 1/k^2 \approx 1/9$, mais lisent la mémoire à raison de $9$ contre $9c_\textrm{o}$ MAC par lecture.

<!--en:e47006f5-->
::: {.slide title="Banc d'essai fil rouge contrôlé sur Fashion-MNIST"}

<!--en:343fa0a9-->
[Comparaison empirique]{.kicker}

<!--en:e8dd206b-->
- **AlexNet $\to$ Quarter-VGG / ResNet-18 :** l'exactitude grimpe de $91\%$ à $93\text{--}94\%$ tandis que le nombre de paramètres passe de $46.8\textrm{M}$ à $11.2\textrm{M}$ (ou $0.6\textrm{M}$ avec GAP).

<!--en:9616121d-->
- **BNLeNet et ResNet-56 :** BatchNorm élargit la plage de taux d'apprentissage utilisables d'un facteur $300\times$ ($\eta_0 \in [0.03, 10]$) ; les raccourcis résiduels inversent la dégradation à 56 couches.

<!--en:684beff0-->
- **ConvNeXt et RegNetX32 :** égalent ResNet-18 ($\approx 94\%$) avec $3.38\textrm{M}$ et $0.52\textrm{M}$ de paramètres ($21\times$ plus compact).
