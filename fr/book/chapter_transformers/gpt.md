<!--en:e6e75e3c-->
# Modèles de langage à décodeur seul (GPT)

<!--en:944e72b3-->
Un bloc `TransformerBlock` isolé (:numref:`sec_transformer-block`) projette une séquence de représentations de jetons de dimension $d$ vers une séquence de même forme $(B, T, d)$. Pour transformer un empilement de blocs de transformeur causaux en un **transformeur génératif préentraîné** (generative pre-trained transformer, **GPT**) autorégressif :cite:`Radford.Narasimhan.Salimans.ea.2018,Radford.Wu.Child.ea.2019,brown2020language`, nous encadrons $L$ blocs par deux couches frontières (:numref:`fig_gpt-stack`) :

<!--en:262e4135-->
1. **Plongement d'entrée :** une table de plongements de jetons $\mathbf{E} \in \mathbb{R}^{V \times d}$ associe des identifiants discrets de jetons $x_1, \dots, x_T \in \{0, \dots, V-1\}$ à des vecteurs de $\mathbb{R}^d$ (en ajoutant éventuellement des plongements appris de positions absolues $\mathbf{P} \in \mathbb{R}^{T_{\max} \times d}$ lorsque les plongements positionnels rotatifs ne sont pas utilisés au sein de l'attention).

<!--en:d5a9b5f5-->
2. **Normalisation finale et tête de modélisation du langage :** après $L$ couches `TransformerBlock` causales, une couche de normalisation finale stabilise le flux résiduel $\mathbf{H}^{(L)}$ et une tête linéaire projette chaque position $t$ vers les logits du jeton suivant $\mathbf{Z} = \textrm{Norm}(\mathbf{H}^{(L)})\mathbf{E}^\top \in \mathbb{R}^{B \times T \times V}$, en **liant** (weight tying) les poids de la projection de sortie à la table de plongements d'entrée $\mathbf{E}$ :cite:`Press.Wolf.2017,Inan.Khosravi.Socher.2017`.

<!--en:81ff1f71-->
## Des blocs au modèle de langage

<!--en:fd61d568-->
![Un GPT de bas en haut. Une table $\mathbf{E}$ plonge les identifiants de jetons dans le flux résiduel ; $L$ couches `TransformerBlock` causales lisent et écrivent dans le flux ; une normalisation finale et la table transposée $\mathbf{E}^\top$ transforment le vecteur de chaque position en logits sur le vocabulaire. La configuration moderne représentée ici fait tourner les requêtes et les clés dans chaque couche d'attention via RoPE ; GPT-2 ajoute au contraire une seule fois en bas des vecteurs de position appris.](../img/mdl-transformers-gpt-stack.svg)

<!--en:b237ddab-->
À l'intérieur de chaque bloc, `CausalAttention` fusionne les projections des requêtes, des clés et des valeurs, prend en charge l'**attention à requêtes groupées** (`num_kv_heads` $\le$ `num_heads`, :numref:`sec_multihead-attention`), fait tourner facultativement les requêtes et les clés par **RoPE** (`rope=True`, :numref:`sec_positional-information`) et applique le masque causal afin que la position $t$ ne porte son attention que sur les positions $s \le t$ :

<!--en:e7d6e73a-->
Notre classe `GPT` empile `num_blks` modules `TransformerBlock` configurables (`norm='rms'`, `act='swiglu'`, `pos='rope'`, `pre_norm=True` par défaut, tout en prenant aussi en charge la configuration de GPT-2 `norm='layer'`, `act='gelu'`, `pos='learned'`, `bias=True`) et lie la projection de sortie à la table de plongements de jetons `token_emb` :

<!--en:84d78175-->
Suivant GPT-2 :cite:`Radford.Wu.Child.ea.2019` et la :numref:`subsec_signal-propagation`, `init_weights` tire les poids linéaires et de plongement selon $\mathcal{N}(0, 0.02^2)$ tout en mettant à l'échelle d'un facteur $1 / \sqrt{2L}$ les deux projections de sortie résiduelle de chaque bloc (`attention.W_o` et `ffn.W_2`) :

<!--en:fb50dd93-->
## Entraînement d'un GPT au niveau de l'octet sur WikiText-103

<!--en:9cc86c11-->
Pour que nos expériences construites de zéro restent autonomes et exemptes d'artefacts de segmenteur (tokenizer), nous entraînons directement sur les octets UTF-8 bruts ($V = 256$) de **WikiText-103** :cite:`Merity.Xiong.Bradbury.ea.2016` à l'aide de mini-lots de $B = 64$ fenêtres de longueur $T = 128$ octets ($8{,}192$ jetons par pas) :

<!--en:814b7e8f-->
Nous définissons également un constructeur pratique `gpt(...)` qui instancie un modèle `GPT` fraîchement initialisé, prêt à être entraîné :

<!--en:866ed5c7-->
`gpt` déplace le modèle sur le GPU, le compile avec `torch.compile` et autorise les produits matriciels fp32 à exploiter les cœurs tensoriels tf32.

<!--en:5817e1c3-->
`gpt` tire de nouveaux poids aléatoires à partir de `d2l.get_key()` pour chaque modèle.

<!--en:733fa8be-->
### L'objectif autorégressif

<!--en:95a106fa-->
Étant donné une fenêtre d'entrée $\mathbf{x} = (x_1, \dots, x_T)$ et une fenêtre cible décalée $\mathbf{y} = (x_2, \dots, x_{T+1})$, le masque causal garantit que la ligne $t$ des logits de sortie $\mathbf{z}_t \in \mathbb{R}^V$ ne dépend que de $(x_1, \dots, x_t)$. L'entraînement minimise en parallèle la perte moyenne d'entropie croisée sur l'ensemble des $T$ positions :

<!--en:c6c365dc-->
À l'initialisation, avant tout apprentissage, le modèle attribue une probabilité approximativement uniforme $1/V$ à chaque octet, de sorte que la perte initiale d'entropie croisée est proche de $\ln V = \ln 256 \approx 5.55$ nats/octet. Commençons par examiner un couple de fenêtres entrée-cible décalées `(X[0], Y[0])` aux côtés d'un masque causal triangulaire inférieur de taille $5 \times 5$ :

<!--en:9498ccb7-->
L'évaluation de notre `GPT` à 6 blocs fraîchement initialisé ($\approx 4.79\textrm{M}$ de paramètres) sur un mini-lot de validation confirme que son entropie croisée avant entraînement se situe près de $\ln 256 \approx 5.55$ nats/octet :

<!--en:ce741cf0-->
### La recette d'entraînement (`LMOptimizer`)

<!--en:e2373fd9-->
Le préentraînement moderne des LLM associe **AdamW** (:numref:`sec_adam`, avec les paramètres de momentum usuels $\beta_1 = 0.9, \beta_2 = 0.999$ par défaut, ou $\beta_2 = 0.95$ pour les entraînements à grands lots) à une **décroissance des poids sélective** (appliquant une pénalité $\lambda = 0.1$ uniquement aux matrices de projection linéaire 2D tout en exemptant les plongements, les biais et les facteurs d'échelle 1D de normalisation), un **échauffement linéaire suivi d'une décroissance cosinusoïdale du taux d'apprentissage** (:numref:`sec_scheduler`) et un **écrêtage global de la norme du gradient** ($\|\nabla \mathcal{L}\|_2 \le 1.0$) :

<!--en:eaaa29d2-->
L'entraînement de notre `GPT` à 6 blocs au niveau de l'octet ($d = 256, H = 8, L = 6$, $\approx 4.8\textrm{M}$ de paramètres) pendant 1000 pas ($\approx 8.2\textrm{M}$ d'octets) abaisse l'entropie croisée de validation bien en dessous de l'entropie empirique des unigrammes ($3.17$ nats/octet) et de l'entropie empirique des bigrammes ($2.45$ nats/octet) du texte Wikipédia anglophone :

<!--en:43e6d2c9-->
À titre de repère, nous calculons les entropies empiriques d'octets pour les unigrammes et les bigrammes directement sur les premiers $10\textrm{M}$ d'octets du corpus d'entraînement afin de vérifier dans quelle mesure le transformeur à 6 blocs dépasse les statistiques locales de caractères :

<!--en:37066329-->
## Comparaisons contrôlées

<!--en:4f14bb99-->
### Dispersion d'une exécution à l'autre et activation du FFN (`SwiGLU` face à `GELU`)

<!--en:f68c6a84-->
Pour dissocier les gains architecturaux réels du bruit lié à la graine aléatoire, nous entraînons trois graines indépendantes de notre modèle `SwiGLU` par défaut et trois graines d'un modèle `GELU` à nombre égal de paramètres (`act='gelu'`) :

<!--en:34a102dc-->
La variation d'une exécution à l'autre entre graines aléatoires n'est que de $\sim 0.01$ nat/octet, tandis que `SwiGLU` devance systématiquement `GELU` à budget égal de paramètres et de FLOP d'environ $\sim 0.06$ nat/octet.

<!--en:1f5e6636-->
Grâce à `train_lm`, nous pouvons également tester l'autre choix de conception de la :numref:`sec_transformer-block`, à savoir l'emplacement de la normalisation. À l'initialisation, la :numref:`subsec_signal-propagation` n'avait relevé aucun défaut de la post-normalisation à l'échelle de poids $0.02$ employée par `init_weights` : les jetons restent distincts et les gradients des requêtes survivent. Savoir si la post-normalisation *s'entraîne* aussi bien est une tout autre question. Nous entraînons trois fois le même modèle avec des blocs post-normalisés (`pre_norm=False`) : avec 500 pas d'échauffement, avec les 100 pas de l'expérience principale et sans aucun échauffement. Le taux d'apprentissage maximal reste celui de l'expérience principale dans les trois cas :

<!--en:538ce59d-->
La réponse dépend de l'échauffement. Avec les 100 pas d'échauffement qui amènent le modèle pré-normalisé à environ $1.34$ nat par octet, le modèle post-normalisé termine à $3.17$, tout comme l'exécution sans échauffement. Nous avons déjà rencontré cette valeur : c'est l'entropie des unigrammes calculée plus haut, ce qui signifie que ces deux modèles ont appris la fréquence d'apparition de chaque octet mais rien sur les octets qui le précèdent. Les premières mises à jour sont trop grandes. Lorsque le taux d'apprentissage atteint son pic en quelques pas, les sorties des sous-couches d'attention et de FFN deviennent beaucoup plus grandes que le flux résiduel normalisé auquel elles s'ajoutent. Après les normalisations, chaque jeton aboutit alors quasiment au même vecteur final, or un vecteur identique en chaque position ne permet de prédire que les fréquences marginales des octets. Les gradients susceptibles de séparer à nouveau les jetons diminuent avec leur dispersion (:numref:`subsec_signal-propagation`), si bien que l'entraînement ne s'en remet pas.

<!--en:eae6523d-->
Avec 500 pas d'échauffement, les sorties des sous-couches demeurent plus petites que le flux, et le modèle post-normalisé atteint environ $1.38$ nat par octet, légèrement derrière le modèle pré-normalisé. L'échauffement qui suffit à la pré-normalisation ne suffit donc pas à la post-normalisation. Nous ne saurions situer exactement la frontière : elle n'est pas franche, et pour des durées d'échauffement intermédiaires certaines exécutions convergent tandis que d'autres s'effondrent. C'est précisément le comportement rapporté par :citet:`xiong2020layer` pour le transformeur original : la post-normalisation exige un long échauffement, alors que la pré-normalisation s'entraîne sans échauffement et converge plus rapidement.

<!--en:64302a93-->
### Comparaison avec un modèle récurrent de référence à paramètres égaux

<!--en:b3e05a88-->
Comment notre `GPT` à 6 blocs se comporte-t-il face au modèle de langage récurrent (`d2l.RNNLM`, :numref:`sec_rnn-scratch`) à **nombre de paramètres identique** ($d_{\textrm{rnn}} = 1920$, $\approx 4.7\textrm{M}$ de paramètres) et à nombre égal de pas d'entraînement ? Nous balayons le taux d'apprentissage du RNN sur $\{10^{-3}, 2\times 10^{-3}, 4\times 10^{-3}\}$ et comparons la perte de validation en fonction de la position $t \in \{0, \dots, 127\}$ dans la fenêtre (`loss_by_position`) :

<!--en:ce65c29b-->
Nous entraînons à présent deux graines de `RNNLM` pour chaque taux d'apprentissage maximal candidat $\{10^{-3}, 2\times 10^{-3}, 4\times 10^{-3}\}$ et comparons la meilleure exécution récurrente à `GPT` aux positions de fenêtre $t \in \{0, 1, 4, 16, 64, 127\}$ :

<!--en:ff339a19-->
À la position $t = 0$ (où un seul octet de contexte est disponible), `GPT` et `RNNLM` partent quasiment de la même perte. À mesure que le contexte préfixe s'allonge ($t \to 127$), la perte de validation du transformeur décroît plus fortement que celle du RNN, car l'auto-attention lit n'importe quel octet antérieur en $O(1)$ saut au lieu de comprimer l'historique à travers $t$ pas récurrents séquentiels.

<!--en:dd17b6a9-->
## Échantillonnage à partir du modèle

<!--en:0adf0f45-->
La génération autorégressive (`GPT.generate`) ajoute un jeton à la fois : à chaque pas, elle fait passer le préfixe courant dans le modèle, divise les logits $\mathbf{z}_t$ de la dernière position par une **température** $\tau > 0$, masque éventuellement à $-\infty$ tous les logits sauf les **top-$k$** plus élevés :cite:`Fan.Lewis.Dauphin.2018`, puis tire le jeton suivant selon $\textrm{softmax}(\mathbf{z}_t / \tau)$ (le décodage glouton, limite $\tau \to 0$, correspond au cas `top_k=1`) :

<!--en:1411ac05-->
L'échantillonnage de suites de 120 octets à partir de `'The history of the '` selon trois réglages `(temperature, top_k)` illustre comment une température plus basse et un filtrage top-$k$ échangent de la diversité contre une meilleure cohérence locale :

<!--en:55654c67-->
## Chargement du modèle GPT-2 préentraîné (`124M`)

<!--en:f0f02b4c-->
Comme notre classe `GPT` prend en charge `norm='layer'`, `act='gelu'`, `pos='learned'` et `bias=True`, elle peut instancier l'architecture **GPT-2 Small** à 124M de paramètres d'OpenAI ($V = 50{,}257, d = 768, H = 12, L = 12, T_{\max} = 1024$) et charger directement les poids officiels `model.safetensors` ainsi que le segmenteur BPE au niveau de l'octet (`gpt2_tokenizer`) :

<!--en:7b9fd19b-->
:Correspondance entre les clés du point de contrôle `safetensors` de GPT-2 d'OpenAI et les attributs du module `GPT` (les poids `Conv1D` ont pour forme `(in, out)`).

<!--en:c5fb60ea-->
| Tenseur du point de contrôle | Attribut de `GPT` | Remarque |

<!--en:1ca501b3-->
| `wte.weight` | `token_emb` | Partagé avec la tête de sortie (`V x d`) |

<!--en:eb6ceffb-->
| `wpe.weight` | `pos_emb` | 1024 vecteurs de position appris |

<!--en:313df5ab-->
| `h.i.ln_1`, `h.i.ln_2` | `blks[i].norm1`, `blks[i].norm2` | LayerNorm avant l'attention et avant le FFN |

<!--en:e3970ec6-->
| `h.i.attn.c_attn` | `blks[i].attention.W_qkv` | QKV fusionné (`Conv1D`) |

<!--en:69291e63-->
| `h.i.attn.c_proj` | `blks[i].attention.W_o` | Projection de sortie (`Conv1D`) |

<!--en:003065c0-->
| `h.i.mlp.c_fc`, `h.i.mlp.c_proj` | `blks[i].ffn.W_1`, `blks[i].ffn.W_2` | MLP GELU à deux couches (`Conv1D`) |

<!--en:98bf1e30-->
| `ln_f` | `norm` | LayerNorm finale avant la tête de sortie |

<!--en:4824c297-->
`nn.Linear` stocke ses poids sous la forme `(out, in)`, de sorte que `load_gpt2` transpose chaque matrice de poids `Conv1D`.

<!--en:8859f6c7-->
Un noyau `nnx.Linear` est de forme `(in, out)`, soit exactement la disposition de `Conv1D` : `load_gpt2` copie donc les poids tels quels.

<!--en:b438f4fa-->
Nous vérifions le point de contrôle chargé en calculant son entropie croisée sur le premier paragraphe de *The Time Machine* ($\approx 3.9$ nats/jeton, soit une perplexité $\approx 49$) et en engendrant des suites :

<!--en:1c822607-->
Une fois les poids préentraînés vérifiés, nous pouvons fournir une instruction à `gpt2.generate` avec un décodage glouton (`top_k=1`) afin d'obtenir une suite déterministe :

<!--en:b394b9f9-->
Le passage à un échantillonnage stochastique top-$k$ (`temperature=0.8, top_k=50`) sur 40 jetons de sous-mots produit une suite fluide et variée :

<!--en:02e337a2-->
## La recette moderne

<!--en:2b297386-->
La comparaison entre la configuration `load_gpt2()` de 2019 et notre modèle `GPT` par défaut met en lumière les quatre évolutions majeures qui caractérisent les modèles de langage modernes à poids ouverts et à décodeur seul (:numref:`tab_modern-recipe`) :

<!--en:1a5e47de-->
1. **Normalisation :** `RMSNorm` en pré-normalisation sans biais (:numref:`subsec_rmsnorm`) au lieu de `LayerNorm`, souvent associée à une normalisation **QK-Norm** par tête (:numref:`subsec_qk-norm`) ou à une normalisation en sortie de sous-couche (OLMo 2, Gemma 3).

<!--en:db5a8885-->
2. **Positions :** **plongements positionnels rotatifs (RoPE)** (:numref:`sec_positional-information`) à l'intérieur de chaque couche d'attention au lieu d'une table fixe de positions apprises `wpe`.

<!--en:14c0d153-->
3. **Réseau à propagation avant :** **`SwiGLU`** (ou `GeGLU`) à portes et sans biais au lieu d'un MLP `GELU` à deux couches.

<!--en:13a78e81-->
4. **Mémoire cache d'inférence et passage à l'échelle de la capacité :** **attention à requêtes groupées (GQA)**, **attention à fenêtre glissante** ou **compression latente de faible rang (MLA)** pour réduire le cache KV (:numref:`sec_kv-cache`), et couches à **mélange d'experts (MoE)** (:numref:`sec_moe`) pour accroître le nombre total de paramètres sans augmenter les FLOP par jeton.

<!--en:6e007488-->
:Architectures de sept familles de modèles à poids ouverts, telles que décrites dans leurs rapports techniques, de 2023 à 2025. Attention et mémoire cache : la :numref:`sec_kv-cache-reduction`. Normalisation : la :numref:`sec_transformer-block`. Positions : la :numref:`sec_positional-information`. Mélange d'experts : la :numref:`sec_moe`.

<!--en:ccbb7ecb-->
| Modèle | Attention et cache | Normalisation | Positions | FFN | Dense ou MoE |

<!--en:bd862735-->
| Mistral 7B (2023) :cite:`Jiang.Sablayrolles.Mensch.ea.2023` | GQA $32{:}8$ ; fenêtre glissante 4096 | RMSNorm, pré | RoPE, base $10^4$ | SwiGLU | Dense |

<!--en:da1f1d7c-->
| Llama 3 (2024) | GQA $32{:}8$ (8B), $64{:}8$ (70B), $128{:}8$ (405B) | RMSNorm, pré | RoPE, base $5 \times 10^5$ | SwiGLU | Dense |

<!--en:dcc4d5fa-->
| Qwen3 (2025) :cite:`Yang.Li.Yang.ea.2025` | GQA : $64{:}8$ dense (32B), $64{:}4$ MoE (235B-A22B) | RMSNorm, pré ; QK-norm | RoPE, base $10^6$ ; YaRN | SwiGLU | Dense, et MoE : 128 experts, 8 actifs |

<!--en:b5734b4e-->
| OLMo 2/3 (2024/25) :cite:`OLMo.2025,OLMo3.2025` | MHA (7B), GQA (32B) ; OLMo 3 : fenêtre 4096 sur 3 couches sur 4 | RMSNorm en sortie de sous-couche ; QK-norm | RoPE | SwiGLU | Dense |

<!--en:b51c73e1-->
| DeepSeek-V3 (2024) :cite:`Liu.Feng.Xue.ea.2024` | MLA : KV comprimé en un vecteur latent de dim. 512 | RMSNorm, pré | RoPE découplé (clé partagée de dim. 64) | SwiGLU | MoE : 256 experts + 1 partagé, 8 actifs |

<!--en:d498fb36-->
| Gemma 3 (2025) :cite:`Gemma.Team.2025` | GQA ; local:global $5{:}1$, fenêtre 1024 | RMSNorm, pré et post ; QK-norm | RoPE, base $10^6$ global, $10^4$ local | GeGLU | Dense |

<!--en:d9ddcc60-->
| gpt-oss (2025) :cite:`OpenAI.2025` | GQA $64{:}8$ ; fenêtre 128 une couche sur deux ; puits appris | RMSNorm, pré | RoPE ; YaRN | SwiGLU, borné | MoE : 128 ou 32 experts, 4 actifs |

<!--en:30ac03ff-->
## Résumé

<!--en:db030636-->
Un **GPT à décodeur seul** place $L$ couches `TransformerBlock` causales entre une table de plongements de jetons $\mathbf{E} \in \mathbb{R}^{V \times d}$ et une normalisation finale suivie d'une projection de sortie à poids liés $\mathbf{E}^\top$, prédisant les logits du jeton suivant sur l'ensemble des $T$ positions de la séquence en une seule passe avant parallèle (:eqref:`eq_gpt-loss`). L'entraînement avec **AdamW** (en appliquant la décroissance des poids sélectivement aux matrices 2D), échauffement linéaire, décroissance cosinusoïdale et écrêtage du gradient (`LMOptimizer`) amène notre `GPT` au niveau de l'octet de 4.8M de paramètres bien en dessous de l'entropie des bigrammes de l'anglais en moins de 1000 pas. Lors de comparaisons contrôlées à nombre de paramètres et budget de calcul égaux, `SwiGLU` surpasse `GELU` d'environ $0.06$ nat/octet pour une dispersion entre graines de $0.01$ nat, et `GPT` creuse régulièrement l'écart par rapport à un `RNNLM` équivalent aux positions de contexte $t$ plus profondes. Les LLM contemporains à poids ouverts (:numref:`tab_modern-recipe`) partagent cette recette combinant `RMSNorm` en pré-normalisation, `RoPE` et `SwiGLU`/`GeGLU`, et se distinguent essentiellement par leur manière de comprimer le cache KV (:numref:`sec_kv-cache`) et par le remplacement éventuel du FFN dense par un mélange d'experts (:numref:`sec_moe`).

<!--en:2294243a-->
## Exercices

<!--en:57d0fb9f-->
1. **Ablation de la recette d'entraînement (`LMOptimizer`).** `LMOptimizer` réunit quatre ingrédients : une décroissance des poids sélective ($\lambda = 0.1$ sur les seules matrices de poids 2D), un échauffement linéaire (100 pas), une décroissance cosinusoïdale et un écrêtage global de la norme du gradient ($\|\nabla \mathcal{L}\|_2 \le 1.0$). Entraînez le modèle `GPT` à 6 blocs au niveau de l'octet pendant 1000 pas en désactivant un ingrédient à la fois : (a) application de la décroissance des poids à *tous* les paramètres, plongements et gains de RMSNorm compris, (b) aucun échauffement (`warmup=0`), (c) taux d'apprentissage constant (`lr=2e-3` tout au long de l'entraînement) et (d) aucun écrêtage du gradient. Quelle modification isolée dégrade le plus la perte de validation ?
   :exlabel:`ex_gpt-recipe`

<!--en:15ac0867-->
2. **Vérification de la table des tenseurs du point de contrôle GPT-2.** Le fichier `model.safetensors` de GPT-2 contient 148 tenseurs de poids et de biais (ainsi que 12 tampons historiques de masque causal `h.i.attn.bias`). Écrivez un court test vérifiant que `d2l.num_params(gpt2)` est égal au nombre total d'éléments des 148 tenseurs de paramètres du fichier ($124{,}439{,}808$), et expliquez à partir de la disposition mémoire des couches linéaires de votre framework si `c_attn.weight` doit être transposé au chargement.
   :exlabel:`ex_gpt-checkpoint-mismatches`

<!--en:99c816e7-->
3. **Modèle de référence sans couche à plongements liés ($L = 0$).** Considérez `GPT` avec `num_blks=0` : le jeton d'entrée $x_t$ est plongé en $\mathbf{e}_{x_t}$, normalisé par `RMSNorm`, puis multiplié par $\mathbf{E}^\top$ pour produire des logits $\mathbf{z}_t \propto \mathbf{e}_{x_t} \mathbf{E}^\top$.
   1. Quelle classe de modèle de langage statistique (quel ordre de $n$-gramme) un modèle à 0 bloc peut-il représenter ?
   2. Pourquoi le fait de lier les plongements d'entrée et de sortie ($\mathbf{W}_{\textrm{LM}} = \mathbf{E}^\top$) contraint-il la matrice symétrique $\mathbf{E}\mathbf{E}^\top$ à placer son plus grand coefficient sur la diagonale $x_{t+1} = x_t$ lorsque toutes les lignes de $\mathbf{E}$ ont même norme, et comment un modèle à poids non liés ou à 1 bloc brise-t-il cette symétrie ?
   :exlabel:`ex_gpt-tied-head`

<!--en:eafdc1b3-->
4. **Comparaison en bits par octet entre segmenteurs (GPT par octet face à GPT-2 BPE).** Un modèle au niveau de l'octet exprime son entropie croisée en nats/octet, tandis que GPT-2 exprime la sienne en nats/jeton de sous-mot.
   1. Montrez que sur tout passage de $N_B$ octets UTF-8 que `enc.encode` segmente en $N_T$ jetons de sous-mots, le nombre exact de **bits par octet** (bpb) d'un modèle à sous-mots présentant une log-vraisemblance négative moyenne par jeton $\mathcal{L}_{\textrm{tok}}$ (en nats/jeton) vaut $\textrm{bpb} = \frac{N_T \, \mathcal{L}_{\textrm{tok}}}{N_B \ln 2}$.
   2. Évaluez en bits par octet le modèle `model` au niveau de l'octet de 4.8M de paramètres ainsi que le modèle `gpt2` préentraîné de 124M de paramètres sur les 10 000 premiers octets du jeu de validation de WikiText-103.
   :exlabel:`ex_gpt-bits-per-byte`

<!--en:25995c8e-->
5. **Échantillonnage top-$p$ (par noyau).** Ajoutez à `GPT.generate` un argument facultatif `top_p` ($0 < p < 1$) :cite:`Holtzman.Buys.Du.ea.2020` qui trie par ordre décroissant les probabilités mises à l'échelle par la température et masque les jetons situés au-delà du plus petit préfixe dont la probabilité cumulée dépasse $p$. Comparez les suites générées par `gpt2` sur l'instruction `"Alan Turing theorized that computers would"` avec `top_p=0.9, temperature=0.8` par rapport à un échantillonnage non filtré à `temperature=1.2`.

<!--en:637cae41-->
6. **Stabilité vis-à-vis du taux d'apprentissage avec QK-Norm.** Entraînez le modèle `GPT` à 6 blocs au niveau de l'octet pour des taux d'apprentissage maximaux $\eta \in \{2\times 10^{-3}, 6\times 10^{-3}, 1.5\times 10^{-2}\}$ avec `CausalAttention` standard par rapport à une variante appliquant `RMSNorm(d_h)` à `q` et `k` dans `CausalAttention.qkv` (:numref:`subsec_qk-norm`). Comment QK-Norm déplace-t-elle le taux d'apprentissage maximal stable ?
   :exlabel:`ex_gpt-qk-norm-sensitivity`

<!--en:02c69a8b-->
[Discussions](https://d2l.discourse.group/t/36775)

<!--en:a300e618-->
Modèles de langage à décodeur seul (GPT)<br>**pile causale et plongements liés · préentraînement au niveau de l'octet · références SwiGLU et RNN · échantillonnage · chargement de GPT-2 · recette moderne**

<!--en:d95e6fda-->
::: {.slide title="Une fenêtre de longueur T entraîne T problèmes de prédiction"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:c814502d-->
- Un modèle de langage autorégressif factorise la probabilité d'une séquence par la règle des probabilités composées $P(x_{1:T+1}) = \prod_{t=1}^T P(x_{t+1} \mid x_{1:t})$.

<!--en:8899f996-->
- **Forçage par l'enseignant en parallèle :** plutôt que d'exécuter $T$ passes avant distinctes pour des préfixes de longueur $1, \dots, T$, un **GPT à décodeur seul** évalue simultanément les $T$ prédictions de préfixes en **une seule passe avant parallèle** sous masque causal.

<!--en:74e8b455-->
::: {.slide title="Architecture GPT : plongements, pile causale et tête liée"}

<!--en:c12b0ef7-->
[Vue d'ensemble de l'architecture]{.kicker}

<!--en:aa875cfc-->
- **Plongement d'entrée ($\mathbf{E} \in \mathbb{R}^{V \times d}$) :** projette les identifiants discrets de jetons $x_1, \dots, x_T$ en vecteurs initiaux du flux résiduel dans $\mathbb{R}^{B \times T \times d}$.

<!--en:2505e568-->
- **Pile de transformeurs causaux ($L$ blocs) :** chaque `TransformerBlock` applique au flux une auto-attention causale et un FFN position par position.

<!--en:29167e93-->
- **Normalisation finale et tête de sortie à poids liés ($\mathbf{E}^\top$) :** projette les vecteurs normalisés du flux vers les logits du vocabulaire $\mathbf{Z} = \mathrm{Norm}(\mathbf{H}^{(L)})\mathbf{E}^\top \in \mathbb{R}^{B \times T \times V}$, réutilisant $\mathbf{E}$ pour économiser $V d$ paramètres ($38.6\text{M}$ dans GPT-2 Small).

<!--en:f6e0f154-->
::: {.slide title="Auto-attention causale fusionnée avec RoPE et GQA"}

<!--en:d731f9ec-->
[Attention causale]{.kicker}

<!--en:50e1ad04-->
- **Projection QKV fusionnée :** multiplie $\mathbf{X}$ par une seule matrice $\mathbf{W}_{qkv} \in \mathbb{R}^{d \times (d + 2 H_{\text{kv}} d_h)}$ puis découpe le résultat en $H$ têtes de requêtes et $H_{\text{kv}} \le H$ têtes de clés-valeurs.

<!--en:87cd8898-->
- **RoPE + masque causal (`is_causal=True`) :** fait tourner les requêtes et les clés selon les angles de position et masque $s > t$ à $-\infty$ de sorte que $\partial \mathbf{z}_t / \partial \mathbf{x}_s = \mathbf{0}$.

<!--en:05975dd2-->
::: {.slide title="Information positionnelle : tables apprises face à RoPE"}

<!--en:caa96def-->
[Encodages positionnels]{.kicker}

<!--en:55e78ab5-->
- **`pos='learned'` (GPT-2, 2019) :** ajoute une seule fois au bas de la pile une ligne $\mathbf{p}_t \in \mathbb{R}^d$ extraite de `pos_emb` ($T_{\max} \times d$) ; plafond rigide à $T_{\max} = 1{,}024$.

<!--en:c7ff61d5-->
- **`pos='rope'` (défaut / Llama / Qwen) :** fait tourner $(\mathbf{q}_t, \mathbf{k}_s)$ dans *chaque* couche d'attention à l'aide des tables précalculées `d2l.rope_tables(T, head_width)`, fournissant des scores relatifs qui passent à l'échelle de $32\text{K}$ à $1\text{M}$ de jetons.

<!--en:832273c2-->
::: {.slide title="La passe avant complète de GPT en dix lignes" only="pytorch"}

<!--en:cb6399b9-->
[Implémentation de la passe avant]{.kicker}

<!--en:3194b30b-->
Étant donné des identifiants de jetons `X` de forme `(batch, T)`, `GPT.forward` renvoie simultanément les logits du jeton suivant de forme `(batch, T, V)` en chaque position :

<!--en:d104e599-->
Lier la projection de sortie à `self.token_emb.weight` implique que les jetons rares reçoivent des mises à jour de gradient à la fois lorsqu'ils figurent dans le préfixe d'entrée et lorsqu'ils sont mis en contraste au dénominateur du softmax.

<!--en:98568517-->
::: {.slide title="La passe avant complète de GPT en dix lignes" only="jax"}

<!--en:cb6399b9-2-->
[Implémentation de la passe avant]{.kicker}

<!--en:4f084454-->
Étant donné des identifiants de jetons `X` de forme `(batch, T)`, `GPT.__call__` renvoie simultanément les logits du jeton suivant de forme `(batch, T, V)` en chaque position :

<!--en:4b3ce629-->
Lier la projection de sortie via `self.token_emb.attend` implique que les jetons rares reçoivent des mises à jour de gradient à la fois lorsqu'ils figurent dans le préfixe d'entrée et lorsqu'ils sont mis en contraste au dénominateur du softmax.

<!--en:1dd498d7-->
::: {.slide title="Initialisation des poids mise à l'échelle selon la profondeur (1/√(2L))"}

<!--en:1580e77b-->
[Initialisation]{.kicker}

<!--en:ddce39a5-->
- `init_weights` tire les plongements et les projections selon $\mathcal{N}(0, 0.02^2)$ et met à l'échelle d'un facteur $1/\sqrt{2L}$ les deux matrices d'écriture résiduelle (`W_o`, `W_2`).

<!--en:54bfb32a-->
- Avec $2L$ sous-couches écrivant dans le flux pré-normalisé, la variance initiale du flux demeure proche de celle des plongements dès le bloc 1.

<!--en:63091fa0-->
::: {.slide title="L'objectif autorégressif d'entropie croisée"}

<!--en:f6f8a32f-->
[Objectif d'entraînement]{.kicker}

<!--en:b5d924cb-->
Étant donné la fenêtre d'entrée $\mathbf{x} = (x_1, \dots, x_T)$ et les cibles décalées $\mathbf{y} = (x_2, \dots, x_{T+1})$, l'entraînement minimise la log-vraisemblance négative moyenne sur l'ensemble des $B \times T$ positions :

<!--en:d40cd8f4-->
::: {.slide title="Modélisation du langage au niveau de l'octet sur WikiText-103"}

<!--en:327a54bd-->
[Corpus et vérification de l'initialisation]{.kicker}

<!--en:5174a181-->
Entraînement d'un `GPT` à 6 blocs au niveau de l'octet ($V = 256, d = 256, H = 8, L = 6, T = 128$, $4.79\text{M}$ de paramètres) sur $270\text{M}$ d'octets UTF-8 bruts de **WikiText-103** :

<!--en:279360d5-->
**Vérification avant entraînement :** au pas $0$, des logits aléatoires attribuent une probabilité quasi uniforme de $1/256$ à chaque octet, de sorte que la perte initiale ($5.5\text{--}5.7\text{ nats/byte}$) avoisine $\ln 256 \approx 5.55\text{ nats/byte}$.

<!--en:6116d67d-->
::: {.slide title="L'optimiseur moderne de préentraînement (LMOptimizer)"}

<!--en:821003f6-->
[Recette d'optimisation]{.kicker}

<!--en:63fe4672-->
- `LMOptimizer` associe AdamW ($\eta_{\max} = 2 \times 10^{-3}$), échauffement linéaire + décroissance cosinusoïdale et écrêtage global du gradient ($\le 1.0$) :
  $$\eta_t = \eta_{\max} \cdot \frac{1}{2}\Bigl(1 + \cos\bigl(\pi \tfrac{t - t_w}{S - t_w}\bigr)\Bigr)$$

<!--en:f55885ee-->
- **Décroissance des poids sélective ($\lambda = 0.1$ sur les seules matrices 2D) :** exempte les plongements (`*emb*`), les gains 1D de `RMSNorm` et les biais.

<!--en:f9117ee3-->
::: {.slide title="Courbe d'entraînement et repères d'entropie empirique"}

<!--en:cba18bb6-->
[Résultats d'entraînement]{.kicker}

<!--en:995f03af-->
- **Convergence rapide :** en $1{,}000$ pas ($8.2\text{M}$ d'octets, soit $\sim 3\%$ du corpus), l'entropie croisée de validation chute de $\approx 5.6$ à **$1.34\text{ nats/byte}$** ($\approx 1.93\text{ bits/byte}$).

<!--en:40c26715-->
- **Repères fondés sur les comptages sur les mêmes octets :**
  - Prédiction uniforme ($\ln 256$) : **$5.55\text{ nats/byte}$**
  - Fréquences empiriques des unigrammes : **$3.17\text{ nats/byte}$**
  - Transitions empiriques des bigrammes : **$2.45\text{ nats/byte}$**

<!--en:fc6f082c-->
::: {.slide title="Courbe d'entraînement et repères d'entropie empirique (suite)"}

<!--en:cba18bb6-2-->
[Résultats d'entraînement]{.kicker}

<!--en:c9c6f0e7-->
Les repères unigramme et bigramme sont de simples comptages effectués sur les premiers $10\text{M}$ d'octets d'entraînement :

<!--en:02569252-->
::: {.slide title="Ablation contrôlée : dispersion entre graines face au gain de SwiGLU"}

<!--en:29a2cbee-->
[Rigueur expérimentale]{.kicker}

<!--en:7f34a42f-->
Pour distinguer les gains architecturaux réels du bruit d'initialisation aléatoire, on entraîne trois graines indépendantes avec `act='swiglu'` et trois graines à nombre égal de paramètres avec `act='gelu'` :

<!--en:3accbf68-->
- **Forte reproductibilité entre exécutions :** sur trois graines aléatoires, la perte de validation varie de **moins de $0.01\text{ nats/byte}$**.

<!--en:9c1c50a4-->
- **Avantage statistiquement net de `SwiGLU` :** à nombre de paramètres ($4.79\text{M}$) et temps par pas identiques, `SwiGLU` surpasse `GELU` de **$\sim 0.06\text{ nats/byte}$** ($> 5\times$ la dispersion entre graines).

<!--en:314fd56a-->
- **Branche post-normalisée :** les blocs `pre_norm=False` avec les mêmes 100 pas d'échauffement, ou sans aucun, terminent à l'entropie des unigrammes, **$3.17\text{ nats/byte}$** : les sorties des sous-couches dépassent le flux normalisé, tous les jetons aboutissent au même vecteur et l'entraînement ne récupère pas. Avec 500 pas d'échauffement, la post-normalisation atteint environ $1.38$, légèrement derrière la pré-normalisation ($1.34$).

<!--en:cab31162-->
::: {.slide title="Comparaison avec un modèle récurrent à nombre égal de paramètres"}

<!--en:05a118e8-->
[Transformeur face à RNNLM]{.kicker}

<!--en:d5a89296-->
Entraînement d'un modèle apparié `d2l.RNNLM` ($d_{\text{rnn}} = 1{,}920$, $4.74\text{M}$ de paramètres) sur trois taux d'apprentissage et examen de la perte de validation selon la position $t \in \{0, 1, 4, 16, 64, 127\}$ dans la fenêtre :

<!--en:2416d618-->
**Pourquoi l'écart se creuse avec la position de contexte $t$ :** en $t = 0$ (1 octet de contexte), les deux modèles obtiennent environ $2.5\text{ nats}$ (la limite bigramme vaut $2.45$). Dès $t = 16 \dots 127$, le RNN plafonne vers $1.4\text{ nats}$ car l'historique doit être comprimé à travers $t$ étapes $\tanh$ séquentielles, tandis que `GPT` consulte directement tout octet antérieur en $O(1)$ saut (environ $1.3\text{ nats}$).

<!--en:690e79ce-->
::: {.slide title="Décodage autorégressif : température et Top-k"}

<!--en:80006646-->
[Mécanique d'échantillonnage]{.kicker}

<!--en:4a09287d-->
- À chaque pas de décodage, `GPT.generate` divise les logits $\mathbf{z}_t \in \mathbb{R}^V$ par la **température $\tau > 0$** et tronque la distribution aux **top-$k$** candidats :
  $$p_v = \frac{\exp(z_{t,v} / \tau)}{\sum_{u \in \mathcal{V}_k} \exp(z_{t,u} / \tau)}$$

<!--en:c56ebfd4-->
::: {.slide title="Décodage autorégressif : température et Top-k (suite)"}

<!--en:80006646-2-->
[Mécanique d'échantillonnage]{.kicker}

<!--en:6e268d0e-->
$\tau = 0.7, k = 8$ concentre la masse de probabilité sur des mots anglais bien formés, tandis que $\tau = 2.0$ aplatit la distribution jusqu'au charabia :

<!--en:64c4534e-->
::: {.slide title="Charger le modèle préentraîné OpenAI GPT-2 Small (124M)"}

<!--en:532c94b7-->
[Chargement de point de contrôle]{.kicker}

<!--en:96082955-->
- Passer à `d2l.GPT` les réglages de GPT-2 de 2019 (`norm='layer'`, `act='gelu'`, `pos='learned'`, `bias=True`) instancie exactement l'architecture **GPT-2 Small** :

<!--en:a2d4aab0-->
::: {.slide title="Piège : transposer les poids Conv1D dans PyTorch" only="pytorch"}

<!--en:704e16fe-->
[Piège de disposition des poids]{.kicker}

<!--en:3c51e097-->
Le code TensorFlow original de GPT-2 d'OpenAI utilisait des couches `Conv1D` qui stockent les matrices de poids sous la forme `(in_features, out_features)`, tandis que `nn.Linear` dans PyTorch stocke `(out_features, in_features)` :

<!--en:99cc9585-->
**Risque de bogue silencieux :** comme `c_proj` est de forme carrée `(768, 768)`, oublier `.T` franchit toutes les vérifications de forme sans erreur ; seul un contrôle de perplexité sur du texte réel détecte la matrice transposée.

<!--en:4b5b80fb-->
::: {.slide title="Concordance des dispositions Conv1D et nnx.Linear dans JAX" only="jax"}

<!--en:704e16fe-2-->
[Piège de disposition des poids]{.kicker}

<!--en:0f5cbe6e-->
Le code TensorFlow original de GPT-2 d'OpenAI utilisait des couches `Conv1D` stockant les matrices de poids sous la forme `(in_features, out_features)`, soit exactement la disposition des noyaux de `nnx.Linear` dans Flax :

<!--en:bc0819c5-->
**Risque de bogue silencieux :** oublier si un framework stocke les poids linéaires en `(in, out)` ou en `(out, in)` brouille silencieusement les projections carrées telles que `c_proj` `(768, 768)` sans lever d'erreur de forme ; toujours vérifier un point de contrôle chargé par sa perplexité hors échantillon.

<!--en:6ee29397-->
::: {.slide title="Valider GPT-2 Small chargé par la perplexité et le texte"}

<!--en:23e12e5c-->
[Vérification du point de contrôle]{.kicker}

<!--en:ed3b2023-->
L'évaluation du modèle `gpt2` chargé à `124.4M` de paramètres sur *The Time Machine* donne une entropie croisée par jeton de $3.89\text{ nats}$ (perplexité $e^{3.89} \approx 49$, contre $50{,}257$ pour un tirage uniforme) ainsi que des suites cohérentes en décodage glouton ou échantillonné :

<!--en:520559a1-->
::: {.slide title="Suites gloutonnes et échantillonnées produites par GPT-2 Small"}

<!--en:23e12e5c-2-->
[Vérification du point de contrôle]{.kicker}

<!--en:0a8c9a1a-->
::: {.slide title="La recette architecturale des LLM modernes à poids ouverts"}

<!--en:3ec0f888-->
[Comparaison de pointe]{.kicker}

<!--en:7901b569-->
- Toutes les grandes familles à poids ouverts et à décodeur seul (2023–2025) partagent le squelette `GPT` par défaut (`RMSNorm`, `RoPE`, `SwiGLU`).

<!--en:2320b78c-->
- **Deux grands axes de différenciation :**
  1. **Compression du cache KV (§{sec_kv-cache}) :** GQA ($32{:}8$ ou $64{:}8$), fenêtres locales/globales $5{:}1$ (Gemma 3) ou MLA de faible rang (DeepSeek-V3).
  2. **Parcimonie du FFN (§{sec_moe}) :** `SwiGLU` dense face aux MoE à grain fin ($128$ à $256$ experts).

<!--en:fa3aece6-->
::: {.slide title="Vérification des acquis : paramètres, perplexité et symétrie"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:4ef5ca81-->
Tester la compréhension à l'aide de trois calculs concrets :

<!--en:63d671b9-->
1. **Dimensionnement de GPT-2 Medium :** GPT-2 Medium comporte $L = 24$ blocs, une largeur $d = 1024$, un vocabulaire $V = 50{,}257$, $T_{\max} = 1024$ positions apprises et une tête à poids liés. Estimer son nombre total de paramètres.

<!--en:eaf8bb5f-->
2. **La perplexité comme facteur de branchement effectif :** le GPT au niveau de l'octet atteint $1.35\text{ nats/byte}$, tandis que GPT-2 Small obtient $3.89\text{ nats/token}$ sur *The Time Machine*. À combien de choix équiprobables correspond chacune de ces pertes ?

<!--en:845adf55-->
3. **Piège des poids liés sans couche :** si `num_blks=0` et que toutes les lignes de $\mathbf{E}$ sont de norme unité, quel jeton suivant $x_{t+1}$ reçoit systématiquement le logit maximal dans $\mathbf{z}_t = \mathbf{e}_{x_t}\mathbf{E}^\top$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:41a969fa-->
1. **$\approx 355\text{M}$ de paramètres :** $24 \times 12(1024)^2 \approx 302.0\text{M}$ dans les blocs $+ 50{,}257 \times 1024 \approx 51.5\text{M}$ dans `token_emb` $+ 1.0\text{M}$ dans `pos_emb`.

<!--en:6f4822f9-->
2. **$e^{1.35} \approx 3.9$ octets** sur $256$ pour le modèle par octet ; **$e^{3.89} \approx 49$ jetons de sous-mots** sur $50{,}257$ pour GPT-2.

<!--en:c7bc7e4a-->
3. **$x_{t+1} = x_t$ (répétition du jeton courant) :** la matrice de Gram symétrique $\mathbf{E}\mathbf{E}^\top$ maximise $\mathbf{e}_i^\top \mathbf{e}_j$ sur la diagonale $j = i$. L'attention et les FFN brisent cette symétrie.

<!--en:8312f4f3-->
::: {.slide title="Résumé : construire et entraîner un GPT à décodeur seul"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:a933f8f2-->
- **Pile causale et tête liée :** $\mathbf{W}_{qkv}$ fusionnée, RoPE, masque triangulaire inférieur et table partagée $\mathbf{E} \in \mathbb{R}^{V \times d}$ entraînent les $T$ prédictions de préfixes en une seule passe.

<!--en:5bf8b1b5-->
- **Initialisation en `1/√(2L)` et `LMOptimizer` :** AdamW avec décroissance des poids réservée aux matrices 2D et échauffement + décroissance cosinusoïdale atteint $1.34\text{ nats/byte}$ en $1{,}000$ pas.

<!--en:9c33501a-->
- **Références contrôlées et chargement de GPT-2 :** `SwiGLU` surpasse `GELU` de $0.06\text{ nats}$ ; chargement direct du modèle officiel GPT-2 `124M`.
