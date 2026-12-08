<!--en:7902ddfd-->
# Lectures complémentaires

<!--en:73a3f808-->
Au fil de ce chapitre, vous avez construit les couches récurrentes que les modèles modernes à long contexte associent à l'attention, retracé leurs origines jusqu'au LSTM et mesuré le seuil à partir duquel un état de taille fixe arrive à court de capacité. L'essentiel de cette littérature a moins de cinq ans, et tout n'en subsistera pas. Cette section passe en revue les prolongements et les questions ouvertes laissés de côté dans le chapitre, ainsi que des implémentations de référence et des tutoriels.

<!--en:612fedb7-->
## Récurrence et attention réunies

<!--en:1ef2b51a-->
### Modèles hybrides en pratique

<!--en:aa35300a-->
La :numref:`sec_hybrids` demandait dans ses exercices quelle proportion d'attention requiert un modèle hybride et où la placer dans l'empilement ; une troisième question consiste à savoir si une attention à fenêtre glissante peut remplacer l'attention globale. La comparaison à taille égale de 8 milliards de paramètres menée par :citet:`Waleffe.Byeon.Riach.ea.2024` mêle 24 couches Mamba-2 et 4 couches d'attention (environ 8 % de l'ensemble des couches, MLP compris), place une couche Mamba-2 en tête afin de se passer de plongements positionnels et espace régulièrement les couches d'attention. À ce ratio, l'hybride égale ou surpasse un transformeur sur l'ensemble des douze bancs d'essai standard, tandis que les modèles Mamba purs accusent un retard sur MMLU à cinq exemples et sur la recherche dans un annuaire.

<!--en:4989e43e-->
Les modèles en production varient quant à leur dosage exact : Qwen3-Next :cite:`Qwen.Team.2025` et Kimi Linear :cite:`Kimi.Team.2025b` emploient une couche d'attention sur quatre autour de récurrences à règle delta (:numref:`sec_deltanet`), Jamba :cite:`Lieber.Lenz.Bata.ea.2024,Jamba.Team.2024` en utilise une sur huit, et Nemotron-H :cite:`NVIDIA.2025` conserve des couches Mamba-2. Griffin :cite:`De.Smith.Fernando.ea.2024` abandonne complètement l'attention globale en entrelaçant deux couches de récurrence diagonale à portes avec une couche d'attention à fenêtre glissante (:numref:`sec_windowed-linear-attention`) ; comme une fenêtre ne retient que ses $w$ derniers jetons, la recherche exacte se dégrade dès que le contexte dépasse la largeur de la fenêtre.

<!--en:7c7b05c9-->
### Distillation à partir de transformeurs

<!--en:0d2fecc1-->
Plutôt que de préentraîner un modèle récurrent ou hybride à partir de zéro, on peut convertir un transformeur préentraîné en initialisant des couches à état matriciel à partir de ses projections d'attention (:numref:`sec_matrix-state`), puis en procédant par distillation. :citet:`Wang.Paliotta.May.ea.2024` conservent un sous-ensemble de couches d'attention pour former un hybride, tandis qu'en parallèle :citet:`Bick.Li.Xing.ea.2024` alignent progressivement les cartes d'attention, les états cachés et les sorties finales à l'aide de 3 à 5 milliards de jetons, soit moins de 1 % du budget de préentraînement initial.

<!--en:c931a33c-->
### Entre un état fixe et un cache complet

<!--en:b73440ae-->
Deux architectures interpolent entre un état de taille fixe et un cache KV complet. Based :cite:`Arora.Eyuboglu.Zhang.ea.2024` associe une approximation de Taylor du second ordre de $\exp(\mathbf{q}^\top\mathbf{k})$ à une attention exacte à fenêtre glissante, échangeant directement la taille de l'état contre le rappel. L'attention log-linéaire :cite:`Guo.Yang.Goel.ea.2025` maintient un état matriciel par bloc dyadique d'historique (dont la longueur double à mesure que l'on remonte dans le passé), de sorte que la mémoire croît en $O(\log T)$ et s'applique directement à Mamba-2 comme à Gated DeltaNet.

<!--en:7cbafdb7-->
## Écrire dans une mémoire matricielle

<!--en:94200efd-->
### Expressivité des modèles à état fixe

<!--en:2546ce6c-->
Certaines tâches séquentielles demeurent hors de portée des récurrences linéaires diagonales ou invariantes dans le temps, quelle que soit la taille de leur état. Considérons le suivi d'une bille sous cinq gobelets au fil d'une suite d'échanges, c'est-à-dire la composition de permutations dans le groupe symétrique $S_5$. :citet:`Merrill.Petty.Sabharwal.2024` démontrent que les modèles à espace d'états dotés de transitions diagonales ou fixes (y compris S4 et Mamba), tout comme les transformeurs, ne calculent que des fonctions de la classe $\mathsf{TC}^0$ des circuits à seuil de profondeur constante. Or composer des permutations de cinq éléments ou plus est un problème complet pour $\mathsf{NC}^1$ (circuits de profondeur logarithmique) et sort donc de $\mathsf{TC}^0$, sauf si $\mathsf{TC}^0 = \mathsf{NC}^1$. (Avec trois ou quatre gobelets, le groupe symétrique est résoluble et demeure dans $\mathsf{TC}^0$.)

<!--en:f8e23517-->
Comme la transition $\mathbf{I} - \beta_t \mathbf{k}_t\mathbf{k}_t^\top$ de la règle delta dépend de l'entrée et n'est pas diagonale, la barrière $\mathsf{TC}^0$ ne l'exclut pas. Cependant, :citet:`Grazzi.Siems.Franke.ea.2025` montrent qu'en précision finie, toute récurrence linéaire dont les valeurs propres de transition restent confinées dans $[0, 1]$ ne peut pas calculer la parité – et ne peut donc pas suivre des échanges – sur des longueurs arbitraires. Le `GatedDeltaNet` standard tire $\beta_t \in (0, 1)$ d'une sigmoïde et tombe sous le coup de cette restriction. Autoriser $\beta_t \in (0, 2)$ permet à la transition d'atteindre des valeurs propres négatives : pour $\beta_t = 2$ avec la clé $(\mathbf{e}_i - \mathbf{e}_j)/\sqrt{2}$, $\mathbf{I} - 2\mathbf{k}_t\mathbf{k}_t^\top$ est une réflexion qui permute les coordonnées $i$ et $j$. La :numref:`subsec_dn-state-tracking` entraîne cette variante sur la parité.

<!--en:3f6b1545-->
### Règles delta généralisées, portes exponentielles et mémoires neuronales

<!--en:c04474bb-->
- **Règles delta généralisées.** RWKV-7 :cite:`Peng.Zhang.Goldstein.ea.2025` découple la projection de rang un de la règle delta en faisant décroître chaque coordonnée à son propre rythme, en effaçant selon un vecteur clé et en écrivant selon un vecteur clé distinct, ce qui produit une transition asymétrique capable de reconnaître tout langage régulier. DeltaProduct :cite:`Siems.Carstensen.Zela.ea.2025` compose plusieurs réflexions $\prod_i (\mathbf{I} - \beta_i\mathbf{k}_i\mathbf{k}_i^\top)$ par jeton afin qu'un seul pas puisse représenter des permutations de rang supérieur.

<!--en:bb0b5dc5-->
- **Portes exponentielles.** Une porte d'entrée sigmoïde plafonne à $1$ le poids d'écriture de chaque jeton pris isolément. Le mLSTM de xLSTM :cite:`Beck.Poppel.Spanring.ea.2024,Beck.Poppel.Lippe.ea.2025` recourt à des portes d'entrée exponentielles associées à un état normalisateur courant et à la stabilisation log-max en ligne de la :numref:`sec_attention-at-scale`.

<!--en:2ccd6ad0-->
- **Mémoires neuronales.** TTT :cite:`Sun.Li.Dalal.ea.2024` et Titans :cite:`Behrouz.Zhong.Mirrokni.2025` généralisent l'interprétation par gradient en ligne de la :numref:`sec_deltanet` en remplaçant la matrice $\mathbf{S}_t$ par une couche linéaire ou un petit MLP mis à jour par des pas de gradient à chaque jeton (avec momentum et décroissance des poids dans Titans). Savoir si des poids rapides non linéaires rappellent davantage d'associations par octet d'état qu'une matrice comptant le même nombre de paramètres reste une question ouverte.

<!--en:4a2e0640-->
## Modèles à espace d'états et convolutions longues

<!--en:39f0ce63-->
### Mémoire par projection polynomiale

<!--en:7f7109f7-->
La :numref:`sec_ssm` a initialisé les taux de S4D par $\lambda_n = -n$. Ce choix trouve son origine dans HiPPO :cite:`Gu.Dao.Ermon.ea.2020`, qui maintient les coefficients de la meilleure approximation polynomiale orthogonale de degré $(N-1)$ de l'historique d'entrée $x(s)$ ($s \le t$). Ces coefficients vérifient une EDO linéaire gouvernée par une matrice HiPPO triangulaire inférieure fixe $\mathbf{A}$. S4 :cite:`Gu.Goel.Re.2022` a rendu le système invariant dans le temps (ce qui correspond à des polynômes de Legendre sur un historique déformé exponentiellement :cite:`Gu.Johnson.Timalsina.ea.2023`) et a décomposé $\mathbf{A}$ en une matrice normale plus une correction de faible rang permettant une évaluation rapide du noyau. S4D :cite:`Gu.Gupta.Goel.Re.2022` a montré qu'en ne conservant que les éléments diagonaux (valeurs propres complexes ou diagonale réelle $-1, \ldots, -N$), on retrouve presque les mêmes performances avec une fraction de cette machinerie. S5 :cite:`Smith.Warrington.Linderman.2023` a remplacé les SSM scalaires par canal par un unique SSM diagonal à entrées et sorties multiples évalué par balayage parallèle (:numref:`subsec_parallel-scans`), et la thèse de Gu :cite:`Gu.2023` fait la synthèse de cette lignée de travaux.

<!--en:b85a1f39-->
### Successeurs de Mamba, récurrences linéaires directes et convolutions longues

<!--en:663c5fb6-->
- **Mamba-2 et Mamba-3.** Mamba-2 :cite:`Dao.Gu.2024` partage une décroissance scalaire sur l'ensemble de chaque tête afin de ramener l'entraînement à la forme par blocs à multiplications matricielles de la :numref:`sec_matrix-state`. Mamba-3 :cite:`Lahoti.Li.Chen.ea.2026` introduit une discrétisation trapézoïdale, des états complexes pour le suivi rotationnel et des mises à jour multi-entrées qui accroissent l'intensité arithmétique lors du décodage autorégressif.

<!--en:41f26e23-->
- **Linear Recurrent Unit (LRU).** :citet:`Orvieto.Smith.Gu.ea.2023` paramètrent directement une récurrence diagonale discrète à valeurs propres complexes dans le disque unité avec une normalisation d'entrée $\sqrt{1 - |\lambda|^2}$, égalant les SSM en temps continu sur Long Range Arena et inspirant la variante réelle RG-LRU employée dans Griffin.

<!--en:f884f3ad-->
- **Convolutions longues.** H3 :cite:`Fu.Dao.Saab.ea.2023` a enchaîné un SSM à décalage avec un SSM associatif multiplicatif, et Hyena :cite:`Poli.Massaroli.Nguyen.ea.2023` a entièrement remplacé le noyau SSM par un filtre pleine longueur paramétré implicitement et évalué en $O(T \log T)$ par FFT. Comme les convolutions longues générales ne disposent pas d'un état récurrent compact permettant un décodage en $O(1)$, les modèles de langage leur ont largement préféré les SSM récurrents, tandis que les convolutions longues demeurent prisées en génomique.

<!--en:0a293908-->
## Au-delà du langage

<!--en:93ad1fb9-->
En dehors de la modélisation du langage, des balayages bidirectionnels sur des patchs d'image animent Vision Mamba :cite:`Zhu.Liao.Zhang.ea.2024` et VMamba :cite:`Liu.Tian.Zhao.ea.2024` ; des empilements S4 multi-échelles modélisent des formes d'onde audio brutes dans SaShiMi :cite:`Goel.Gu.Donahue.ea.2022` ; et des contextes génomiques d'un million de nucléotides sont modélisés par des convolutions longues dans HyenaDNA :cite:`Nguyen.Poli.Faizi.ea.2023` ou par des couches Mamba bidirectionnelles équivariantes par brin complémentaire inverse dans Caduceus :cite:`Schiff.Kao.Gokaslan.ea.2024`.

<!--en:30616fcb-->
## Implémentations de référence et tutoriels

<!--en:471ed40c-->
- **Implémentations :** [The Annotated S4](https://srush.github.io/annotated-s4/) (Rush et Karamcheti, 2022) construit S4 complet ligne par ligne ; [state-spaces/mamba](https://github.com/state-spaces/mamba) (Gu et Dao) fournit l'implémentation de référence de Mamba et `ssd_minimal` pour Mamba-2, tandis que [mamba-minimal](https://github.com/johnma2006/mamba-minimal) propose un Mamba PyTorch en un seul fichier (:numref:`sec_mamba`) ; [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) rassemble des noyaux Triton pour GLA, DeltaNet et Gated DeltaNet (:numref:`sec_matrix-state` et :numref:`sec_deltanet`) ; [Gated DeltaNet for Linear Attention](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/08_deltanet) (Raschka, 2025) offre un tutoriel partant de zéro sur les hybrides Gated DeltaNet ; et [zoology](https://github.com/HazyResearch/zoology) fournit la suite synthétique de rappel associatif utilisée à la :numref:`sec_matrix-state` et à la :numref:`sec_hybrids`.

<!--en:46cc938d-->
- **Exposés et synthèses :** [On the Tradeoffs of SSMs and Transformers](https://goombalab.github.io/blog/2025/tradeoffs/) et [State Space Duality (Mamba-2), parts I–IV](https://goombalab.github.io/blog/2024/mamba2-part1-model/) (Gu et Dao, 2024–2025) ; [A Visual Guide to Mamba and State Space Models](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mamba-and-state) (Grootendorst, 2024) ; [DeltaNet Explained, parts I–III](https://sustcsonglin.github.io/blog/2024/deltanet-1/) (Yang, 2024) ; ainsi que [Test-Time Regression](https://arxiv.org/abs/2501.12352) (Wang, Shi et Fox, 2025) pour l'interprétation unifiée de la mémoire par régression présentée à la fin de la :numref:`sec_deltanet`.

<!--en:3ed01eb7-->
[Discussions](https://d2l.discourse.group/t/36786)
