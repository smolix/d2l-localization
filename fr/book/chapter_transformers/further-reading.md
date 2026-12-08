<!--en:7902ddfd-->
# Lectures complémentaires

<!--en:66927834-->
Les architectures construites dans ce chapitre partagent une conception commune : un flux résiduel à pré-normalisation (:numref:`sec_transformer-block`), une attention multi-têtes causale ou bidirectionnelle (:numref:`sec_gpt`, :numref:`sec_transformer`), une mémoire cache clés-valeurs comprimée selon les têtes, les jetons ou les canaux (:numref:`sec_kv-cache`) et des couches à propagation avant mises à l'échelle soit de façon dense (:numref:`sec_scaling-laws`), soit par routage parcimonieux vers des experts (:numref:`sec_moe`). Cette section passe en revue d'importantes variantes architecturales et pistes de recherche qui prolongent ces fondations.

<!--en:caa58cfa-->
## Placement de la normalisation et variantes du flux résiduel

<!--en:85ee2203-->
La pré-normalisation (`RMSNorm` avant chaque sous-couche) constitue le choix par défaut de la plupart des transformeurs modernes parce qu'elle préserve un chemin identité non atténué de la sortie jusqu'à la première couche (:numref:`sec_transformer-block`). Dans des modèles très profonds ou lors de longs entraînements en FP16/BF16, un flux résiduel non normalisé peut toutefois accumuler de grandes normes d'activation au fil de la profondeur, tandis que l'amplitude des scores d'attention peut dériver vers le haut jusqu'à saturer la fonction softmax. Deux familles d'améliorations remédient à ce phénomène (:numref:`fig_norm-taxonomy`) :

<!--en:70d88e79-->
![Quatre manières de placer la normalisation autour d'une sous-couche $f$ : post-LN normalise le flux résiduel lui-même ; pré-LN normalise uniquement l'entrée de la sous-couche ; la normalisation en sortie de sous-couche (OLMo 2) normalise uniquement la sortie de la sous-couche avant de l'ajouter au flux ; Peri-LN (Sandwich-LN, Gemma 3) normalise à la fois l'entrée et la sortie de la sous-couche.](../img/mdl-transformers-norm-taxonomy.svg)

<!--en:ee13b226-->
- **Normalisation en sortie de sous-couche (Sandwich-LN / Peri-LN) et variantes post-normalisées.** Normaliser à la fois l'entrée et la sortie de chaque sous-couche ($x + \operatorname{Norm}(f(\operatorname{Norm}(x)))$) borne l'amplitude de chaque mise à jour résiduelle tout en conservant intacte la connexion résiduelle identité, un schéma employé dans CogView :cite:`Ding.Yang.Hong.ea.2021` et Gemma 2/3 :cite:`Gemma.Team.2024,Gemma.Team.2025`. OLMo 2 :cite:`OLMo.2025` déplace plutôt la RMSNorm vers la sortie de chaque sous-couche ($x + \operatorname{Norm}(f(x))$) et la combine avec QK-Norm, bornant la croissance du flux résiduel sans filtrer le chemin identité à travers une normalisation après addition.

<!--en:98fd5eb8-->
- **Normalisation des requêtes et des clés (QK-Norm).** L'application de RMSNorm aux requêtes et aux clés tête par tête avant le calcul de $QK^\top / \sqrt{d_h}$ (:numref:`subsec_qk-norm`) borne les logits pré-softmax en vertu de l'inégalité de Cauchy-Schwarz quelle que soit la croissance du flux résiduel :cite:`Henry.Dachapally.Pawar.ea.2020,Dehghani.Djolonga.Mustafa.ea.2023`. Ce procédé est standard dans ViT-22B, Gemma 3, Qwen3 et OLMo 2.

<!--en:e0c720ff-->
- **Post-normalisation mise à l'échelle selon la profondeur et écrêtage doux des logits.** DeepNorm :cite:`Wang.Ma.Dong.ea.2024` conserve le bloc Post-LN mais pondère à la hausse son chemin résiduel par une constante explicite dépendant de la profondeur, $\operatorname{Norm}(\alpha x + f(x))$ avec $\alpha = (2L)^{1/4}$, tout en réduisant l'échelle d'initialisation des poids de la branche d'un facteur $\beta = (8L)^{-1/4}$. Ces deux réglages rendent chaque mise à jour petite devant le flux, ce qui stabilise les transformeurs Post-LN jusqu'à 1000 couches. Par ailleurs, Gemma 2 borne les logits d'attention et les logits finaux au moyen d'un écrêtage doux (soft-capping) lisse par tangente hyperbolique ($c \tanh(z / c)$), bien que QK-Norm remplace largement l'écrêtage doux des logits d'attention dans les modèles plus récents.

<!--en:9ff7da3e-->
## Réseaux à propagation avant et fonctions d'activation

<!--en:d954cc7d-->
Le transformeur original employait un réseau à propagation avant ReLU à deux matrices de largeur intermédiaire $d_{\textrm{ff}} = 4d$ :cite:`Vaswani.Shazeer.Parmar.ea.2017`. GPT-2 et BERT ont remplacé ReLU par GELU :cite:`Hendrycks.Gimpel.2016`. Suivant :citet:`Shazeer.2020`, presque tous les modèles de langage modernes adoptent des unités linéaires à portes (gated linear units) :cite:`Dauphin.Fan.Auli.ea.2017`, qu'il s'agisse de **SwiGLU** (porte SiLU) ou de **GeGLU** (porte GELU), avec une largeur intermédiaire $d_{\textrm{ff}} \approx \frac{8}{3}d$ arrondie à un multiple de 128 ou de 256 adapté au matériel, afin que les trois matrices de projection ($W_{\textrm{gate}}, W_{\textrm{up}}, W_{\textrm{down}}$) respectent le budget de $8d^2$ paramètres et FLOP d'un FFN sans porte de largeur $4d$ (:numref:`sec_transformer-block`). Aux très grandes largeurs, les **blocs de transformeur parallèles** (PaLM :cite:`chowdhery2022palm`, ViT-22B :cite:`Dehghani.Djolonga.Mustafa.ea.2023`) calculent l'attention et le FFN en parallèle à partir de la même entrée normalisée ($x + \operatorname{Attn}(\operatorname{Norm}(x)) + \operatorname{FFN}(\operatorname{Norm}(x))$), ce qui permet de fusionner les projections d'entrée de l'attention et du FFN en une seule grande multiplication matricielle.

<!--en:0ca03e62-->
## Inférence à long contexte et compression de la mémoire cache

<!--en:f2465935-->
Comme le décodage est limité par la bande passante mémoire (:numref:`subsec_kv-cache-prefill-decode`), la réduction du trafic de la mémoire cache clés-valeurs est au cœur d'un service d'inférence efficace :

<!--en:bfef77ed-->
- **Attention à requêtes groupées et attention latente multi-têtes.** L'attention multi-requêtes (MQA) :cite:`Shazeer.2019` et l'attention à requêtes groupées (GQA) :cite:`Ainslie.Lee-Thorp.Jong.ea.2023` partagent les têtes de clés et de valeurs entre groupes de têtes de requêtes (:numref:`sec_kv-cache-reduction`). L'**attention latente multi-têtes** (multi-head latent attention, **MLA**), introduite dans DeepSeek-V2 :cite:`DeepSeek-AI.2024` et conservée dans DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024`, généralise la compression KV de faible rang (:numref:`subsec_kv-cache-low-rank`) en projetant conjointement les clés et les valeurs dans un unique vecteur latent de faible dimension $c_t^{\textrm{KV}} \in \mathbb{R}^{d_c}$ ($d_c \ll H d_h$) mis en cache en mémoire, tout en lui associant un vecteur clé RoPE découplé de faible dimension afin que les encodages positionnels rotatifs demeurent compatibles avec l'absorption des poids lors du décodage.

<!--en:0dafd3cd-->
- **Fenêtres glissantes, puits d'attention et piles hybrides.** Conserver les premiers jetons de l'instruction générative (prompt) aux côtés d'une fenêtre glissante de jetons récents (**StreamingLLM** :cite:`Xiao.Tian.Chen.ea.2024`, :numref:`subsec_kv-cache-sinks`) préserve la qualité de génération lors de l'inférence en flux continu, car le dénominateur du softmax absorbe l'excédent de masse de probabilité sur les jetons « puits » initiaux. Plusieurs architectures récentes entrelacent des couches locales d'attention à fenêtre glissante et des couches globales d'attention causale complète (cinq couches locales pour une couche globale dans Gemma 3, couches alternées dans gpt-oss), ou entrelacent des couches d'attention avec des couches récurrentes ou de modèles à espace d'états en temps linéaire (:numref:`chap_modern_rnn`).

<!--en:776959da-->
- **Décodage spéculatif.** Comme la vérification en parallèle de $m$ jetons candidats présente pratiquement le même coût en bande passante mémoire que le décodage d'un seul jeton (:numref:`subsec_kv-cache-prefill-decode`), le **décodage spéculatif** (speculative decoding) :cite:`Leviathan.Kalman.Matias.2023,Chen.Borgeaud.Irving.ea.2023` recourt à un modèle brouillon rapide (ou à des têtes supplémentaires de prédiction multi-jetons greffées sur le modèle cible) pour proposer $m$ jetons et les vérifie en une seule passe avant du modèle cible grâce à une règle d'échantillonnage par rejet qui préserve exactement la distribution cible.

<!--en:777177e0-->
## Encodeurs, attention croisée et architectures de vision

<!--en:cdf6bdea-->
- **Encodeurs bidirectionnels et recherche d'information.** Tandis que les décodeurs causaux dominent la génération ouverte, les encodeurs bidirectionnels (:numref:`sec_transformer`) demeurent l'outil de référence pour les plongements textuels denses, le reclassement et la classification au niveau du jeton. RoBERTa :cite:`Liu.Ott.Goyal.ea.2019` et DeBERTa :cite:`He.Liu.Gao.ea.2021` affinent la recette de préentraînement par modélisation masquée du langage de BERT, tandis que ModernBERT :cite:`Warner.Chaffin.Clavie.ea.2024` transpose aux encodeurs bidirectionnels la pile moderne combinant pré-normalisation, RoPE, SwiGLU et FlashAttention sans remplissage.

<!--en:b9998588-->
- **Transformeurs de vision et architectures hybrides hiérarchiques.** L'entraînement efficace des ViT à des échelles de données modérées repose sur une forte augmentation de données et une régularisation poussée (DeiT :cite:`touvron2021training`), sur la prédiction auto-supervisée de patchs masqués (MAE :cite:`he2022masked`) ou l'auto-distillation (DINOv2 :cite:`Oquab.Darcet.Moutakanni.ea.2024`), ainsi que sur des plongements positionnels rotatifs 2D. Pour les tâches de prédiction dense (détection, segmentation) qui exigent des cartes de caractéristiques multi-échelles, les transformeurs Swin :cite:`liu2021swin` restreignent l'auto-attention à des fenêtres locales 2D décalées au sein d'une pyramide hiérarchique, tandis que ConvNeXt :cite:`liu2022convnet` réimporte les choix de conception des blocs de transformeur dans de purs réseaux convolutifs séparables en profondeur.

<!--en:66531f99-->
## Lois d'échelle et conception des mélanges d'experts

<!--en:cfbf9027-->
- **Mise à l'échelle optimale en calcul ou tenant compte de l'inférence.** :citet:`kaplan2020scaling` ont établi les premiers des lois de puissance reliant la perte d'entropie croisée des modèles de langage à la taille du modèle $N$, à la taille du jeu de données $D$ et au budget de calcul $C$. :citet:`hoffmann2022training` (Chinchilla) ont montré à l'aide de courbes IsoFLOP qu'à budget de calcul de préentraînement fixé, la perte d'entraînement est minimale lorsque $N$ et $D$ croissent dans les mêmes proportions ($D \approx 20 N$). Les modèles récents à poids ouverts (tels que Llama 3 8B entraîné sur 15T jetons, ou Qwen3) sur-entraînent délibérément des modèles plus compacts bien au-delà du rapport de Chinchilla (:numref:`sec_scaling-laws`) afin d'amortir le calcul d'entraînement sur le coût total d'inférence tout au long du cycle de vie :cite:`Sardana.Portes.Doubov.ea.2024`.

<!--en:bca33215-->
- **Mélange parcimonieux d'experts.** Prolongeant le filtrage bruité Top-$K$ :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017`, GShard :cite:`Lepikhin.Lee.Xu.ea.2021` et Switch Transformer :cite:`fedus2022switch`, les modèles MoE modernes se distinguent principalement par leur granularité (:numref:`sec_moe`) : Mixtral 8x7B :cite:`Jiang.Sablayrolles.Roux.ea.2024` route chaque jeton vers 2 experts de pleine largeur sur 8, tandis que Qwen3 :cite:`Yang.Li.Yang.ea.2025` et DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` en sélectionnent 8 parmi plus d'une centaine d'experts étroits. DeepSeek-V3 ajoute en outre un expert partagé toujours actif :cite:`Dai.Deng.Zhao.ea.2024` et équilibre sa charge essentiellement grâce à des biais dynamiques de routage par expert :cite:`Wang.Gao.Zeng.ea.2024`, en ne conservant qu'une très faible pénalité auxiliaire. Des points de contrôle denses peuvent également être convertis en modèles MoE par **recyclage parcimonieux** (sparse upcycling) :cite:`Komatsuzaki.Puigcerver.Lee-Thorp.ea.2023`, en initialisant chaque expert à partir du FFN dense entraîné avant de poursuivre le préentraînement.

<!--en:1a8fd496-->
[Discussions](https://d2l.discourse.group/t/36853)
