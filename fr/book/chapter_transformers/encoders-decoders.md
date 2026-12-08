<!--en:d7b95771-->
# Encodeurs, décodeurs et attention croisée

<!--en:f37e8b4d-->
Chaque pile de transformeurs que nous avons construite jusqu'ici était un **décodeur causal** (:numref:`sec_gpt`) : un masque triangulaire restreint le jeton $i$ à ne porter son attention que sur les positions du préfixe $j \le i$, transformant une passe avant unique en $T$ prédictions parallèles du jeton suivant. Le masquage causal est indispensable lorsque l'on engendre les jetons un par un, puisque les jetons futurs n'existent pas encore au moment de l'inférence. Lorsque la séquence d'entrée *entière* est déjà disponible, comme lors du plongement d'un document pour la recherche d'information, de la classification de jetons, de l'encodage d'une phrase source en traduction ou de l'encodage d'une grille de patchs d'image (:numref:`sec_vision-transformer`), interdire à la position $i$ de lire les positions $j > i$ écarte la moitié du contexte environnant.

<!--en:6c96e267-->
Selon les jetons disponibles au début du calcul et selon que l'entrée et la sortie appartiennent ou non à la même séquence, le même bloc `TransformerBlock` (:numref:`sec_transformer-block`) prend en charge trois câblages canoniques (:numref:`fig_three-wirings`) :

<!--en:bff9b4da-->
1. **Encodeur seul (auto-attention bidirectionnelle) :** chaque jeton porte son attention sur chaque jeton (`is_causal=False`), calculant en une seule passe une représentation contextualisée d'une séquence d'entrée complète (BERT :cite:`Devlin.Chang.Lee.ea.2018`, RoBERTa :cite:`Liu.Ott.Goyal.ea.2019`, ViT :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`).

<!--en:cf4590ca-->
2. **Décodeur seul (auto-attention causale) :** chaque jeton ne porte son attention que sur lui-même et sur les positions antérieures (`is_causal=True`), prenant en charge à la fois la lecture de l'instruction générative (prompt) et la génération autorégressive au sein d'une unique pile homogène (GPT, Llama 3, Qwen3).

<!--en:5eacca8b-->
3. **Encodeur-décodeur (encodeur bidirectionnel + décodeur causal avec attention croisée) :** un encodeur bidirectionnel associe une séquence source $\mathbf{X}_{\textrm{src}}$ à des représentations contextuelles $\mathbf{H}_{\textrm{enc}}$, et un décodeur causal génère la séquence cible $\mathbf{Y}_{\textrm{tgt}}$ un jeton à la fois tout en interrogeant $\mathbf{H}_{\textrm{enc}}$ par **attention croisée** (cross-attention) (le transformeur original de 2017 :cite:`Vaswani.Shazeer.Parmar.ea.2017`, T5 :cite:`raffel2020exploring`, Whisper :cite:`radford2023whisper`).

<!--en:222e20ca-->
## Architectures à encodeur, à décodeur et encodeur-décodeur

<!--en:62475b2c-->
![Les trois câblages et leurs motifs d'attention (la position de requête descend verticalement, la position de clé va vers la droite ; une case pleine signifie que la requête peut porter son attention sur cette clé). Encodeur seul : chaque jeton porte son attention sur chaque jeton. Décodeur seul : chaque jeton ne porte son attention que sur lui-même et son passé. Encodeur-décodeur : la source porte son attention sur elle-même de façon bidirectionnelle, tandis que chaque jeton cible porte son attention sur toute la source par attention croisée (cases claires) et sur son propre passé de façon causale. Le troisième panneau masque un fait structurel : ses lignes sources et ses lignes cibles appartiennent à deux piles distinctes, et chaque bloc du décodeur lit la sortie du dernier bloc de l'encodeur.](../img/mdl-transformers-three-wirings.svg)

<!--en:7f349cdc-->
## Contexte bidirectionnel et prédiction de jetons masqués

<!--en:523f954c-->
### Un encodeur bidirectionnel

<!--en:07f8da1a-->
La suppression du masque causal dans `d2l.TransformerBlock` transforme une pile causale en un **encodeur transformeur bidirectionnel** (`TransformerEncoder`), qui associe un lot d'identifiants de jetons en entrée (ainsi qu'un masque de remplissage facultatif) à des représentations contextuelles de forme $(B, n, d)$ :

<!--en:9ad2ca11-->
### L'objectif de modélisation masquée du langage (MLM)

<!--en:949e9a85-->
Pourquoi une pile bidirectionnelle ne peut-elle pas être entraînée avec l'objectif de prédiction du jeton suivant de la :numref:`sec_gpt` ? La cible de la position $t$ est le jeton $x_{t+1}$, or ce jeton constitue précisément l'entrée à la position $t+1$. Sans masque, un seul bloc permet déjà à la position $t$ de porter son attention sur la position $t+1$ et d'y lire sa propre cible (:numref:`fig_mdl-transformers-leakage`), ce qui réduit la prédiction du jeton suivant à une copie triviale.

<!--en:c1768a8b-->
![Prédiction du jeton suivant dans un seul bloc. Sans masque, la position 3 porte son attention sur toutes les entrées, y compris $x_4$, qui est sa propre cible. Avec le masque causal, elle ne lit que les positions 1 à 3.](../img/mdl-transformers-leakage.svg)

<!--en:4d28580d-->
La **modélisation masquée du langage** (masked language modeling, **MLM**), introduite dans **BERT** :cite:`Devlin.Chang.Lee.ea.2018`, remplace la prédiction du jeton suivant par une tâche de texte à trous (cloze task) : on sélectionne aléatoirement un sous-ensemble de positions $M \subset \{1, \dots, n\}$ (typiquement $p = 15\%$ des jetons), on remplace chaque $x_i$ ($i \in M$) par l'identifiant d'un jeton dédié `<mask>` dans l'entrée corrompue $\tilde{\mathbf{x}}$ et l'on minimise l'entropie croisée de reconstruction des jetons initiaux *uniquement aux positions masquées* $i \in M$ :

<!--en:d0503cbc-->
Nous entraînons un modèle `MaskedLM` à 4 blocs au niveau de l'octet ($d = 128, H = 4, L = 4$) sur exactement le même flux d'octets WikiText-103 qu'à la :numref:`sec_gpt`, en réservant l'identifiant de jeton `MASK = len(data.vocab)` ($256$) pour `<mask>` :

<!--en:d6e9ceb4-->
### Perte selon le contexte disponible

<!--en:df35f2b8-->
Dans la :numref:`subsec_gpt-rnn-baseline`, la perte de validation par position d'un modèle de langage causal décroissait de façon monotone de la gauche ($t = 0$, un octet de contexte) vers la droite ($t = T - 1$, contexte préfixe complet). À quoi ressemble `loss_by_position` pour un modèle bidirectionnel `MaskedLM` lorsque nous évaluons la perte de reconstruction en chaque position $t \in \{0, \dots, n-1\}$ de la fenêtre ?

<!--en:45be31d4-->
L'encodeur bidirectionnel décrit une **courbe en baignoire (en forme de U)** symétrique : chaque position intérieure bénéficie à la fois d'un contexte gauche et d'un contexte droit (environ 1,5 à 1,6 nat/octet), et la perte ne remonte qu'aux deux bords de la fenêtre ($t \approx 0$ et $t \approx n-1$, environ 2,4 nats/octet), là où un côté du contexte est tronqué par la frontière de la fenêtre. L'évaluation de `model` sur une phrase masquée illustre comment le contexte droit lève l'ambiguïté sur les octets intérieurs manquants :

<!--en:6be38e71-->
## L'attention croisée dans un encodeur-décodeur

<!--en:dcb7753f-->
### Une tâche séquence-à-séquence à alignement connu

<!--en:2fed3239-->
Pour étudier un **encodeur-décodeur** (:numref:`fig_three-wirings`, à droite) sur un problème épuré d'alignement séquence-à-séquence, nous l'entraînons à inverser des chaînes de caractères sur un alphabet de $V = 16$ lettres (`a` à `p`) et de longueur $T = 12$ : étant donné une chaîne source $\mathbf{x} = (x_1, \dots, x_T)$, le décodeur reçoit $\textrm{dec\_in} = (\texttt{<bos>}, x_T, x_{T-1}, \dots, x_2)$ et prédit la chaîne inversée $\mathbf{y} = (x_T, x_{T-1}, \dots, x_1)$ :

<!--en:f7ac59b4-->
### Le bloc décodeur et `EncoderDecoder`

<!--en:d933bcc4-->
Un bloc `DecoderBlock` insère une sous-couche d'**attention croisée** (`d2l.MultiHeadAttention`) entre l'auto-attention causale et le réseau FFN SwiGLU. Dans l'attention croisée, **les requêtes proviennent du décodeur** ($\mathbf{Q} = \textrm{Norm}(\mathbf{Y})\mathbf{W}_q \in \mathbb{R}^{B \times T_{\textrm{dec}} \times d}$) tandis que **les clés et les valeurs proviennent du sommet de l'encodeur** ($\mathbf{K} = \mathbf{H}_{\textrm{enc}}\mathbf{W}_k \in \mathbb{R}^{B \times T_{\textrm{src}} \times d}$, $\mathbf{V} = \mathbf{H}_{\textrm{enc}}\mathbf{W}_v \in \mathbb{R}^{B \times T_{\textrm{src}} \times d}$). Comme l'intégralité de la source encodée $\mathbf{H}_{\textrm{enc}}$ existe avant le début du décodage, l'attention croisée n'utilise **aucun masque causal** :

<!--en:6f59ba51-->
`EncoderDecoder` associe un `TransformerEncoder` à un empilement de couches `DecoderBlock` et à une tête de sortie linéaire. Remarquez que `decode(dec_in, enc)` reçoit la sortie précalculée `enc` de l'encodeur : lors de la génération autorégressive, l'encodeur ne s'exécute donc **qu'une seule fois** sur la séquence source pendant que `decode` parcourt les jetons cibles pas à pas :

<!--en:8c8eda23-->
### Entraînement et décodage autorégressif

<!--en:bc142ac2-->
L'entraînement de `EncoderDecoder` pendant 300 pas sur des lots aléatoires de 128 chaînes suivi d'un décodage autorégressif glouton (`reverse`) permet d'atteindre une inversion exacte quasi parfaite :

<!--en:baf87237-->
Au moment de l'inférence, `reverse(model, src)` encode une seule fois la séquence source puis décode de manière gloutonne un jeton cible par pas à partir de `<bos>`, obtenant une correspondance exacte quasi parfaite sur $1{,}000$ chaînes aléatoires de test :

<!--en:46139c86-->
### Lecture de l'alignement de l'attention croisée

<!--en:2d8e016e-->
Dans l'inversion de chaînes, le pas cible $t$ produit le jeton source $T - 1 - t$. La matrice des poids d'attention croisée doit-elle pour autant se concentrer sur l'antidiagonale $(t, T - 1 - t)$ ? Comparons notre modèle `EncoderDecoder` entraîné, doté d'un bloc encodeur et d'un bloc décodeur (`with` auto-attention dans l'encodeur), à un modèle par ailleurs identique dont l'encodeur ne comporte aucun bloc, mais seulement ses plongements (`without`, de sorte que la position $j$ de l'encodeur ne peut détenir d'information que sur le jeton source $j$) :

<!--en:194e930b-->
L'exécution de six graines aléatoires indépendantes avec (`with`) et sans (`without`) auto-attention dans l'encodeur, suivie du tracé de la carte thermique d'attention croisée la moins alignée sur l'antidiagonale dans chaque groupe, met en contraste la consultation positionnelle directe et le routage multicouche :

<!--en:2537faaf-->
Lorsque l'encodeur est dépourvu d'auto-attention (`without`), l'attention croisée *doit* regarder directement l'antidiagonale $(t, T - 1 - t)$ pour récupérer le jeton source $T - 1 - t$. Lorsque l'encodeur inclut une auto-attention bidirectionnelle (`with`), les couches de l'encodeur peuvent déjà router ou réorganiser l'information source entre les positions avant que l'attention croisée ne lise $\mathbf{H}_{\textrm{enc}}$ : c'est un rappel classique :cite:`Jain.Wallace.2019` que les poids d'attention bruts d'un réseau multicouche reflètent un routage inter-couches plutôt qu'une carte d'attribution directe de jeton à jeton.

<!--en:3877c146-->
## L'attention croisée comme interface : goulots d'étranglement latents de taille fixe

<!--en:a503eba4-->
Comme l'attention croisée exige uniquement que les requêtes $\mathbf{Q} \in \mathbb{R}^{B \times M \times d}$ et les clés-valeurs $\mathbf{K}, \mathbf{V} \in \mathbb{R}^{B \times N \times d}$ partagent la même dimension de caractéristiques $d$, elle permet de découpler la longueur de traitement interne $M$ de la longueur brute de l'entrée $N$ (:numref:`fig_latent-bottleneck`).

<!--en:ba788cf6-->
![Un goulot d'étranglement latent avec une entrée de longueur $N$, $M$ vecteurs latents appris, une largeur $d$ et $L$ blocs latents. Chaque vecteur latent lit chaque entrée (bande grisée) ; la lecture d'un vecteur latent est tracée en entier. Une lecture par attention croisée a un coût de mélange en $O(MNd)$ ; chaque couche suivante d'auto-attention latente a un coût de mélange en $O(M^2d)$, soit $O(LM^2d)$ sur toute la pile. Ces termes supposent fixés la taille du lot, le nombre de têtes et la largeur, et omettent les projections ainsi que les FFN.](../img/mdl-transformers-latent-bottleneck.svg)

<!--en:4a3c302e-->
Dans **Perceiver** :cite:`Jaegle.Gimeno.Brock.ea.2021` (ainsi que dans les rééchantillonneurs multimodaux vision-langage :cite:`alayrac2022flamingo`), un tableau appris de $M \ll N$ vecteurs de requêtes latentes $\mathbf{Z}_0 \in \mathbb{R}^{M \times d}$ interroge par attention croisée une entrée de $N$ jetons $\mathbf{X} \in \mathbb{R}^{B \times N \times d}$ en $O(M N d)$ opérations, après quoi $L$ blocs d'auto-attention traitent le tableau latent compact de longueur $M$ en $O(L M^2 d)$ opérations au lieu de $O(L N^2 d)$ :

<!--en:8f2fe29d-->
## Choix parmi les trois câblages

<!--en:6c2d164e-->
* **Encodeur seul (`is_causal=False`)** offre à chaque jeton un contexte bidirectionnel complet en une seule passe, ce qui en fait l'architecture de référence pour les plongements textuels denses, le reclassement (reranking), la classification de jetons et les architectures visuelles non autorégressives (:numref:`sec_vision-transformer`).

<!--en:0c7e1bbf-->
* **Décodeur seul (`is_causal=True`)** s'entraîne sur $100\%$ des jetons de la séquence par prédiction du jeton suivant (contre $15\%$ en MLM) et traite les instructions génératives ainsi que les suites générées au sein d'une unique pile de paramètres et d'un seul cache KV (:numref:`sec_kv-cache`), ce qui en fait l'architecture dominante pour les modèles de langage généralistes.

<!--en:b699e535-->
* **Encodeur-décodeur (avec attention croisée)** excelle lorsque l'entrée et la sortie relèvent de modalités ou de longueurs différentes, comme la conversion de spectrogrammes vocaux en texte dans Whisper :cite:`radford2023whisper`, ou la compression de tableaux visuels ou de capteurs à haute résolution à travers une interface latente d'attention croisée de taille fixe (:numref:`fig_latent-bottleneck`).

<!--en:30ac03ff-->
## Résumé

<!--en:aca49938-->
Le même bloc `TransformerBlock` peut être câblé en **encodeur bidirectionnel** (`is_causal=False`), en **décodeur causal** (`is_causal=True`) ou en **encodeur-décodeur à attention croisée** (:numref:`fig_three-wirings`). Comme l'auto-attention non masquée permet à chaque position de lire sa propre cible lors de la prédiction du jeton suivant, les encodeurs bidirectionnels sont entraînés par **modélisation masquée du langage (MLM)** (:eqref:`eq_mlm`), ce qui produit sur la fenêtre une courbe `loss_by_position` symétrique en forme de U. Dans un **encodeur-décodeur**, chaque `DecoderBlock` entrelace une auto-attention causale sur la cible, une **attention croisée** (les requêtes du décodeur interrogeant les clés et les valeurs de l'encodeur) et un réseau FFN position par position, de sorte que l'encodeur ne s'exécute qu'une fois sur la source tandis que le décodeur avance de façon autorégressive. Plus généralement, l'attention croisée avec $M \ll N$ vecteurs de requêtes appris (`PerceiverEncoder`) comprime une entrée de $N$ jetons en un goulot d'étranglement latent de $M$ jetons en temps $O(M N d + L M^2 d)$ (:numref:`fig_latent-bottleneck`).

<!--en:2294243a-->
## Exercices

<!--en:2415ae1a-->
1. **La recette de masquage 80 / 10 / 10 de BERT.** La fonction `mask_tokens` remplace chaque position sélectionnée ($15\%$ des octets) par `<mask>`. Comme `<mask>` n'apparaît jamais lors du réglage fin ni à l'inférence, :citet:`Devlin.Chang.Lee.ea.2018` remplacent les jetons sélectionnés par `<mask>` dans $80\%$ des cas, par un jeton tiré uniformément au hasard dans le vocabulaire dans $10\%$ des cas, et laissent le jeton d'origine inchangé dans $10\%$ des cas. Implémentez cette règle 80 / 10 / 10 dans `mask_tokens` et expliquez pourquoi le fait de conserver $10\%$ de jetons non masqués et $10\%$ de jetons aléatoires contraint l'encodeur à maintenir des représentations fidèles aussi bien sur les jetons *non masqués* que sur les jetons `<mask>`.
   :exlabel:`ex_encdec-masking-recipe`

<!--en:bf5e822e-->
2. **Masques de remplissage sur des lots séquence-à-séquence de longueurs variables.** Lorsqu'un lot contient des chaînes sources de longueurs variables $(s_1, \dots, s_B) \le S$ et des chaînes cibles de longueurs $(t_1, \dots, t_B) \le T_{\textrm{dec}}$, trois masques booléens sont nécessaires : (a) un masque de remplissage d'encodeur de forme $(B, 1, S, S)$, (b) un masque causal et de remplissage de décodeur de forme $(B, 1, T_{\textrm{dec}}, T_{\textrm{dec}})$ et (c) un masque rectangulaire de remplissage source pour l'attention croisée de forme $(B, 1, T_{\textrm{dec}}, S)$. Écrivez une fonction auxiliaire `make_seq2seq_masks(src_len, tgt_len, S, T_dec)` qui construit ces trois masques et vérifiez que l'ajout de jetons de remplissage à la fin de `src` dans `EncoderDecoder` ne modifie pas les logits non remplis du décodeur.
   :exlabel:`ex_encdec-padding`

<!--en:546c2212-->
3. **Variation de la proportion de masquage MLM $p$.** Entraînez `MaskedLM` pendant 2000 pas pour des proportions de masquage $p \in \{0.05, 0.15, 0.30, 0.50\}$ et évaluez les quatre modèles sur le même jeu de validation `masked.val_dataloader()` à $p = 0.15$. Quel compromis le paramètre $p$ opère-t-il entre le nombre de signaux de gradient supervisés par lot et la quantité de contexte non corrompu disponible autour de chaque masque ?

<!--en:694750dc-->
4. **Sens direct et sens rétrograde du temps dans les modèles causaux et bidirectionnels.** Un modèle de langage causal traite le texte de gauche à droite ($x_1 \to x_n$). Inversez chaque fenêtre d'octets dans `WikiText103` afin qu'un modèle causal prédise de droite à gauche ($x_n \to x_1$), entraînez-le pendant 1000 pas, puis comparez sa perte de validation moyenne par octet ainsi que sa courbe `loss_by_position` à celles du modèle causal gauche-droite et du modèle bidirectionnel `MaskedLM`. Pourquoi la log-vraisemblance conjointe totale $\sum_{t=1}^n \log P(x_t \mid \textrm{past})$ est-elle théoriquement invariante par renversement du temps, et d'où provient l'avantage du modèle bidirectionnel sur chacune des deux directions unilatérales ?
   :exlabel:`ex_encdec-times-arrow`

<!--en:3b90a346-->
5. **Alignement d'attention croisée adressé par le contenu ou par la position.** Dans l'expérience d'inversion de chaînes de la section, chaque lettre d'une chaîne aléatoire peut se répéter, de sorte que la position est indispensable pour distinguer les lettres dupliquées. Modifiez `sample_batch` afin que chaque chaîne de longueur 12 soit une permutation aléatoire de 12 lettres *distinctes*, et entraînez `EncoderDecoder` en retirant le terme de position de la passe avant de l'encodeur. Pourquoi un encodeur à 1 couche dépourvu de plongements positionnels échoue-t-il sur l'inversion de chaînes même lorsque les 12 lettres sont toutes distinctes, alors qu'une tâche de tri (produire les lettres d'entrée dans l'ordre alphabétique `a..p`) réussit sans aucun plongement positionnel dans l'encodeur ?
   :exlabel:`ex_encdec-depth-heads`

<!--en:a50359ab-->
6. **Perceiver IO pour l'inversion séquence-à-séquence.** Perceiver IO :cite:`Jaegle.Borgeaud.Alayrac.ea.2022` associe un `PerceiverEncoder` ($M$ requêtes latentes apprises portant leur attention sur l'entrée de $N$ jetons) à un **décodeur** à attention croisée dans lequel $N_{\textrm{out}}$ plongements positionnels cibles $\mathbf{Q}_{\textrm{out}} \in \mathbb{R}^{N_{\textrm{out}} \times d}$ interrogent par attention croisée les $M$ vecteurs latents $\mathbf{Z}^{(L)} \in \mathbb{R}^{B \times M \times d}$. Construisez un `PerceiverAutoencoder` qui encode une chaîne de 12 lettres en $M \in \{2, 4, 8, 12\}$ vecteurs latents ($d = 128$) et décode la chaîne inversée en une unique passe parallèle de lecture par attention croisée. Comment l'exactitude d'inversion varie-t-elle en fonction de la taille $M$ du goulot d'étranglement ?
   :exlabel:`ex_encdec-perceiver-reversal`

<!--en:34839f7f-->
[Discussions](https://d2l.discourse.group/t/36777)

<!--en:6048b93f-->
Encodeurs bidirectionnels, encodeurs-décodeurs et attention croisée<br>**trois câblages de blocs · modélisation masquée du langage · attention croisée séquence-à-séquence · goulots d'étranglement latents Perceiver**

<!--en:8cdd20b6-->
::: {.slide title="Pourquoi le masquage causal nuit quand toute l'entrée est connue"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:4999b5af-->
- **Désambiguïsation à trous :** dans `Homarus gammarus, known as _he European lobster`, le préfixe gauche `known as ` autorise des centaines de suites, tandis que le contexte droit `he European` fixe sans ambiguïté l'octet manquant à `t` (probabilité de $96\text{--}97\%$).

<!--en:37481860-->
- **Gain du contexte bilatéral :** sur des fenêtres d'octets WikiText-103, la perte de reconstruction d'un octet masqué passe de **$\sim 2.4\text{ nats}$** au bord à 1 côté de la fenêtre à **$\approx 1.55\text{ nats}$** à l'intérieur à 2 côtés.

<!--en:9dbc3829-->
::: {.slide title="Un bloc de transformeur, trois câblages canoniques"}

<!--en:161e9166-->
[Taxonomie architecturale]{.kicker}

<!--en:e2a20ee6-->
- **1. Encodeur seul (`is_causal=False`) :** chaque jeton porte son attention sur chaque jeton à travers les $L$ couches en une passe bidirectionnelle unique (BERT, RoBERTa, ViT).

<!--en:38126379-->
- **2. Décodeur seul (`is_causal=True`) :** chaque jeton ne porte son attention que sur les positions $j \le i$, gérant lecture de l'instruction et génération dans une pile homogène (GPT, Llama 3, Qwen3).

<!--en:afac055b-->
- **3. Encodeur-décodeur :** un encodeur bidirectionnel projette la source $\mathbf{X}_{\text{src}} \to \mathbf{H}_{\text{enc}}$, et un décodeur causal génère $\mathbf{Y}_{\text{tgt}}$ en lisant $\mathbf{H}_{\text{enc}}$ par **attention croisée** (transformeur de 2017, T5, Whisper).

<!--en:e4c10e20-->
::: {.slide title="Un encodeur bidirectionnel supprime le masque causal" only="pytorch"}

<!--en:0cc5f3e5-->
[Implémentation de l'encodeur]{.kicker}

<!--en:5f2336b2-->
La suppression du masque triangulaire dans `d2l.TransformerBlock` transforme une pile causale en `TransformerEncoder`, projetant un lot $(B, n)$ d'identifiants de jetons vers des représentations contextuelles bidirectionnelles dans $\mathbb{R}^{B \times n \times d}$ :

<!--en:97508c8c-->
Chaque vecteur de sortie $\mathbf{h}_i^{(L)} \in \mathbb{R}^d$ résume la séquence entière du point de vue de la position $i$ ; une agrégation sur les positions (pooling par moyenne ou lecture de l'indice 0) produit un plongement unique de taille fixe par document.

<!--en:0f63717e-->
::: {.slide title="Un encodeur bidirectionnel supprime le masque causal" only="jax"}

<!--en:0cc5f3e5-2-->
[Implémentation de l'encodeur]{.kicker}

<!--en:5f2336b2-2-->
La suppression du masque triangulaire dans `d2l.TransformerBlock` transforme une pile causale en `TransformerEncoder`, projetant un lot $(B, n)$ d'identifiants de jetons vers des représentations contextuelles bidirectionnelles dans $\mathbb{R}^{B \times n \times d}$ :

<!--en:97508c8c-2-->
Chaque vecteur de sortie $\mathbf{h}_i^{(L)} \in \mathbb{R}^d$ résume la séquence entière du point de vue de la position $i$ ; une agrégation sur les positions (pooling par moyenne ou lecture de l'indice 0) produit un plongement unique de taille fixe par document.

<!--en:caa34b13-->
::: {.slide title="Piège : pourquoi un encodeur ne peut pas s'entraîner sur le jeton suivant"}

<!--en:121d0f94-->
[Risque de fuite d'information]{.kicker}

<!--en:1c3bfe33-->
- **Fuite directe dès la couche 1 :** la requête $t$ porte directement son attention sur la clé $t+1$, copiant le plongement cible $\mathbf{e}_{x_{t+1}}$ dans $\mathbf{h}_t^{(1)}$.

<!--en:d918912f-->
- **Fuite à plusieurs sauts en couche 2 :** même si $(t, t+1)$ était masqué, la requête $t$ en couche 2 porte son attention sur la position $t+2$ (ou $t-1$), qui a déjà lu $x_{t+1}$ en couche 1.

<!--en:ba91b82b-->
- **Règle :** tout jeton cible $x_i$ ($i \in \mathcal{M}$) doit être remplacé par `<mask>` dans l'entrée avant la couche 1.

<!--en:938f758a-->
::: {.slide title="Modélisation masquée du langage (MLM)"}

<!--en:270c247e-->
[Préentraînement bidirectionnel]{.kicker}

<!--en:ad1ada60-->
Introduite dans **BERT** (Devlin et al., 2018), la **modélisation masquée du langage** tire aléatoirement un sous-ensemble de positions $\mathcal{M} \subset \{1, \dots, n\}$ (avec probabilité $p = 0.15$), remplace chaque $x_i$ ($i \in \mathcal{M}$) par un identifiant de jeton dédié `<mask>` dans $\tilde{\mathbf{x}}$ et n'évalue l'entropie croisée *que* sur le sous-ensemble masqué $\mathcal{M}$ :

<!--en:89fea7c4-->
- **Masquage des étiquettes (`-100`) :** les positions non masquées ($i \notin \mathcal{M}$, soit $85\%$ des jetons) reçoivent l'étiquette cible `-100` afin de fournir du contexte sans ajouter de termes de copie triviale à la perte.

<!--en:8d8f3462-->
- **Compromis d'efficacité d'échantillonnage :** chaque fenêtre d'entraînement ne supervise que $15\%$ de ses jetons (environ $10$ octets sur $64$), contre $100\%$ des jetons dans un GPT causal.

<!--en:ac3a6af9-->
::: {.slide title="La courbe de perte en U selon la position dans la fenêtre"}

<!--en:68ad9631-->
[Apport du contexte bilatéral]{.kicker}

<!--en:0eebc105-->
L'évaluation du modèle `MaskedLM` entraîné à 4 blocs au niveau de l'octet sur les positions $t \in \{0, \dots, 63\}$ de la fenêtre contraste fortement avec la courbe décroissante monotone d'un modèle causal :

<!--en:0b203097-->
- **Profil symétrique en baignoire (en U) :** les positions intérieures ($t \in [16, 47]$) disposent du contexte gauche et droit, atteignant une perte moyenne plate de **$\approx 1.55\text{ nats/byte}$** (soit $\approx 53\%$ d'exactitude par octet).

<!--en:f174e77c-->
- **Pénalité aux bords en $t = 0$ et $t = 63$ :** aux deux extrémités de la fenêtre où un côté du contexte est tronqué, la perte grimpe à **$2.36\text{--}2.44\text{ nats/byte}$**, quantifiant le gain de $\sim 0.85\text{-nat}$ apporté par le second côté du contexte.

<!--en:3426b424-->
::: {.slide title="Comment le contexte droit lève les ambiguïtés"}

<!--en:4c18e4bc-->
[Sondage qualitatif]{.kicker}

<!--en:c0941cc5-->
- Le masquage d'octets individuels dans `'Homarus gammarus , known as the European lobster'` montre comment l'attention bidirectionnelle fusionne les contraintes orthographiques gauches et droites :

<!--en:44b657f1-->
- À la position 28 (`known as _he European`), l'encodeur attribue une probabilité de $96\text{--}97\%$ à `'t'` ; à la position 22 (`kno_n as`), il attribue $47\text{--}66\%$ à `'w'`.

<!--en:2fbf75f5-->
::: {.slide title="Comment le contexte droit lève les ambiguïtés (suite)"}

<!--en:4c18e4bc-2-->
[Sondage qualitatif]{.kicker}

<!--en:e74d86d3-->
La sonde masque un octet à la fois et affiche les trois hypothèses les plus probables de l'encodeur :

<!--en:d1b9c804-->
::: {.slide title="Alignement séquence-à-séquence : inversion de chaînes"}

<!--en:c119ee6c-->
[Banc d'essai encodeur-décodeur]{.kicker}

<!--en:943ce95e-->
- **Entrée du décodeur par forçage par l'enseignant (`dec_in`) :** préfixe `<bos>` (`id = 16`) et décale la cible inversée d'un cran vers la droite : `dec_in` $= (\texttt{<bos>}, x_T, \dots, x_2)$ prédit `tgt` $= (x_T, \dots, x_1)$.

<!--en:b08140a8-->
- **Alignement exact de référence :** pour émettre la position cible $t$, le décodeur doit récupérer le jeton source à la position $T - 1 - t$ (c'est-à-dire $x_{T - t}$) le long de l'**antidiagonale** $(t, T - 1 - t)$.

<!--en:a3291564-->
::: {.slide title="Alignement séquence-à-séquence : inversion de chaînes (suite)"}

<!--en:c119ee6c-2-->
[Banc d'essai encodeur-décodeur]{.kicker}

<!--en:954cf6d9-->
L'échantillonnage d'un lot construit la source, son inversion comme cible et l'entrée décalée du décodeur :

<!--en:7733238a-->
::: {.slide title="Le bloc décodeur : ajout d'une sous-couche d'attention croisée"}

<!--en:f48e9797-->
[Anatomie du bloc décodeur]{.kicker}

<!--en:3d11f1ea-->
- Chaque `DecoderBlock` contient **trois** sous-couches résiduelles à pré-normalisation sur le flux cible $\mathbf{X} \in \mathbb{R}^{B \times T_{\text{dec}} \times d}$ étant donné la source encodée $\mathbf{H}_{\text{enc}} \in \mathbb{R}^{B \times T_{\text{src}} \times d}$ :
  $$\mathbf{U} = \mathbf{X} + \mathrm{SelfAttn}_{\mathrm{causal}}(\mathrm{Norm}_1(\mathbf{X}))$$
  $$\mathbf{V} = \mathbf{U} + \mathrm{CrossAttn}(\mathrm{Norm}_2(\mathbf{U}), \mathbf{H}_{\mathrm{enc}}, \mathbf{H}_{\mathrm{enc}})$$
  $$\mathbf{Y} = \mathbf{V} + \mathrm{FFN}(\mathrm{Norm}_3(\mathbf{V}))$$

<!--en:d1eac44d-->
::: {.slide title="Implémenter DecoderBlock en code" only="pytorch"}

<!--en:ce0f4436-->
[Implémentation]{.kicker}

<!--en:89cbcf40-->
Remarquer que `self_attention` applique un masque causal sur le préfixe cible, tandis que `cross_attention` porte sur l'intégralité de la source encodée `enc` (avec seulement un masque facultatif `cross_mask` de remplissage source) :

<!--en:801e2e2d-->
Lors de l'inférence autorégressive, `enc = self.encoder(src)` ainsi que ses projections de clés et de valeurs d'attention croisée ne dépendent que de la séquence source : elles peuvent donc être calculées **une seule fois par instruction** et mises en cache (la fonction `reverse` les recalcule à chaque pas par simplicité ; seul l'encodeur ne s'exécute qu'une fois).

<!--en:cbcbbb49-->
::: {.slide title="Implémenter DecoderBlock en code" only="jax"}

<!--en:ce0f4436-2-->
[Implémentation]{.kicker}

<!--en:89cbcf40-2-->
Remarquer que `self_attention` applique un masque causal sur le préfixe cible, tandis que `cross_attention` porte sur l'intégralité de la source encodée `enc` (avec seulement un masque facultatif `cross_mask` de remplissage source) :

<!--en:801e2e2d-2-->
Lors de l'inférence autorégressive, `enc = self.encoder(src)` ainsi que ses projections de clés et de valeurs d'attention croisée ne dépendent que de la séquence source : elles peuvent donc être calculées **une seule fois par instruction** et mises en cache (la fonction `reverse` les recalcule à chaque pas par simplicité ; seul l'encodeur ne s'exécute qu'une fois).

<!--en:c4cc0fbc-->
::: {.slide title="Entraînement et décodage glouton sur l'inversion de chaînes"}

<!--en:7c2cac5e-->
[Seq2Seq de bout en bout]{.kicker}

<!--en:01bb59df-->
L'entraînement d'un `EncoderDecoder` à 1 bloc sur de nouveaux lots aléatoires de $128$ chaînes fait passer l'entropie croisée de $\ln 16 \approx 2.77\text{ nats}$ à $0.002\text{ nats}$ en $300$ pas, atteignant $100\%$ de correspondance exacte sur $1{,}000$ chaînes de test inédites :

<!--en:0b5b3852-->
::: {.slide title="Composer les masques à travers les trois couches d'attention"}

<!--en:1c82926c-->
[Règles de masquage]{.kicker}

<!--en:ba807f98-->
- **1. Auto-attention de l'encodeur $(S \times S)$ :** masque de remplissage source ($j < s_b$).

<!--en:ca4a7f7f-->
- **2. Auto-attention du décodeur $(T_{\text{dec}} \times T_{\text{dec}})$ :** triangle inférieur causal $\land$ masque de remplissage cible.

<!--en:88ab4966-->
- **3. Attention croisée $(T_{\text{dec}} \times S)$ :** masque de remplissage source **uniquement** – ne jamais appliquer de masque causal à l'attention croisée, car le jeton cible $t = 0$ doit lire immédiatement le jeton source $S - 1$.

<!--en:47901212-->
::: {.slide title="Piège : les poids d'attention croisée indiquent-ils l'attribution ?"}

<!--en:9b60c60d-->
[Piège d'interprétabilité]{.kicker}

<!--en:1168a659-->
- **Sans auto-attention dans l'encodeur (`without`, carte thermique de droite) :** l'emplacement $j$ de l'encodeur ne contient que le jeton $x_j$, ce qui contraint l'attention croisée à suivre exactement l'antidiagonale $(t, T-1-t)$ ($100\%$ des lignes).

<!--en:8289abf2-->
- **Avec auto-attention dans l'encodeur (`with`, carte thermique de gauche) :** les deux modèles atteignent $99.9\text{--}100\%$ d'exactitude d'inversion, mais l'attention croisée ne s'aligne sur l'antidiagonale que sur $15\%\text{--}17\%$ des lignes, car la couche d'auto-attention de l'encodeur peut déjà permuter ou combiner les jetons entre positions.

<!--en:8baa5017-->
::: {.slide title="L'attention croisée comme goulot d'étranglement latent de taille fixe"}

<!--en:05922e76-->
[Architecture Perceiver]{.kicker}

<!--en:44e68c32-->
- **Découpler le calcul de la longueur d'entrée $N$ :** dans `CrossAttn`, la longueur de la séquence de sortie est égale au nombre de **requêtes $M$**, et non au nombre de **clés/valeurs $N$**.

<!--en:15e90338-->
- **Perceiver (Jaegle et al., 2021) :** utilise $M \ll N$ vecteurs de requêtes latentes appris $\mathbf{Z}_0 \in \mathbb{R}^{M \times d}$ pour interroger par attention croisée une entrée de $N$ jetons en temps **$O(M N d)$**, puis exécute $L$ blocs d'auto-attention sur ce court tableau latent en temps **$O(L M^2 d)$**, éliminant le goulot d'étranglement en $O(L N^2 d)$.

<!--en:ffd2b380-->
::: {.slide title="Implémenter PerceiverEncoder en dix lignes" only="pytorch"}

<!--en:cdeef85c-->
[Code du goulot latent]{.kicker}

<!--en:c99ec4e2-->
::: {.slide title="Implémenter PerceiverEncoder en dix lignes" only="jax"}

<!--en:cdeef85c-2-->
[Code du goulot latent]{.kicker}

<!--en:9290867c-->
::: {.slide title="Choisir parmi les trois câblages dans les systèmes modernes"}

<!--en:79da16e4-->
[Guide de décision architecturale]{.kicker}

<!--en:1208c7fa-->
- **Encodeur seul :** contexte complet des 2 côtés en une passe parallèle unique (plongements, reclasseurs, ViT).

<!--en:57efd542-->
- **Décodeur seul :** évalue $100\%$ des jetons par passe avec une pile unifiée et un cache KV (LLM généraux, code, dialogue).

<!--en:7a411dc2-->
- **Encodeur-décodeur :** encode une seule fois un long signal source et décode des cibles compactes par attention croisée (reconnaissance vocale Whisper, rééchantillonneurs Perceiver).

<!--en:089fe715-->
::: {.slide title="Vérification des acquis : masquage, complexité et choix de câblage"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:6d48d68f-->
Traiter ces trois questions d'architecture :

<!--en:64f43024-->
1. **Nombre de scores dans Perceiver :** soit un tableau audio ou image comportant $N = 8{,}192$ jetons et un `PerceiverEncoder` utilisant $M = 64$ vecteurs latents appris et $L = 6$ blocs d'auto-attention latente. Comparer le nombre de paires de scores d'attention par tête dans le Perceiver à celui d'un encodeur complet à 6 couches d'auto-attention.

<!--en:2c2052fc-->
2. **Mise en cache de l'attention croisée :** lors du décodage autorégressif de $T_{\text{dec}} = 100$ jetons cibles à partir d'une source encodée de longueur $T_{\text{src}} = 1{,}000$, combien de fois les projections de clés et de valeurs d'attention croisée $\mathbf{H}_{\text{enc}}\mathbf{W}_k, \mathbf{H}_{\text{enc}}\mathbf{W}_v$ sont-elles calculées ?

<!--en:8ef5f784-->
3. **Choix d'architecture :** pour plonger $50\text{ million}$ de descriptions de produits dans des vecteurs de dimension $768$ en vue d'une recherche des plus proches voisins, quel câblage retenir, et pourquoi ?

<!--en:557b98b6-->
**Réponses :**

<!--en:2fc3049d-->
1. **Encodeur complet :** $6 \times 8192^2 \approx \mathbf{4.03 \times 10^8}$ paires de scores/tête. **Perceiver :** $64 \times 8192 + 6 \times 64^2 = 524{,}288 + 24{,}576 \approx \mathbf{5.49 \times 10^5}$ paires de scores/tête (**$734\times$ moins**).

<!--en:8dadebd0-->
2. **Une seule fois**, si elles sont mises en cache dès la fin de l'encodeur, car $\mathbf{H}_{\text{enc}}$ ne change jamais au fil de la génération des jetons cibles (une boucle naïve comme `reverse` les recalcule à chaque pas).

<!--en:cad42121-->
3. **Encodeur seul :** chaque jeton bénéficie du contexte bidirectionnel complet, et chaque description est plongée en une unique passe avant parallèle sans boucle de décodage autorégressif.

<!--en:80e112eb-->
::: {.slide title="Résumé : encodeurs, décodeurs et attention croisée"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:d63ef6ea-->
- **Encodeur bidirectionnel + MLM :** l'auto-attention non masquée lit tout le contexte gauche et droit ; remplacer $15\%$ des jetons par `<mask>` empêche la fuite de la cible.

<!--en:5ec3ebfa-->
- **Attention croisée :** relie des piles source et cible distinctes ($\mathbf{Q}$ issu de la cible, $\mathbf{K}, \mathbf{V}$ issus de $\mathbf{H}_{\text{enc}}$).

<!--en:7a591657-->
- **Goulot d'étranglement latent Perceiver :** $M \ll N$ requêtes apprises réduisent le coût d'attention de $O(L N^2 d)$ à $O(M N d + L M^2 d)$.
