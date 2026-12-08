<!--en:dde63904-->
# Deux modèles d'essai

<!--en:c7ed911c-->
Les modèles analytiques tels que la vallée quadratique bidimensionnelle expliquent comment la courbure et le bruit du gradient gouvernent des règles de mise à jour élémentaires, mais évaluer les optimiseurs modernes exige des mesures empiriques sur de véritables réseaux de neurones. Pourquoi AdamW surpasse-t-il largement la SGD sur les transformeurs tout en n'offrant qu'un avantage bien plus modeste sur les réseaux convolutifs ? Répondre à ce type de question suppose d'entraîner des modèles réels selon un protocole expérimental rigoureusement contrôlé.

<!--en:520d4aa5-->
Comme les entraînements stochastiques varient d'une initialisation aléatoire et d'un tirage de mini-lots à l'autre, un écart entre deux configurations d'optimiseur n'est significatif que s'il dépasse la variabilité d'une exécution à l'autre d'une même configuration. Cette section définit les deux architectures de référence utilisées dans tout le reste du chapitre : le modèle de langage transformeur au niveau de l'octet `TinyLM` ($470{,}784$ paramètres) et le classifieur convolutif `FashionCNN` ($421{,}642$ paramètres), ainsi que notre boucle d'entraînement commune, notre banc de balayage des taux d'apprentissage, nos mesures de référence sous SGD et nos seuils de significativité.

<!--en:4bfce7ff-->
## Le modèle de langage TinyLM

<!--en:92b2a721-->
`TinyLM` est un modèle de langage autorégressif au niveau de l'octet qui prédit l'octet UTF-8 suivant ($V = 256$) à partir d'une fenêtre de contexte de $64$ octets consécutifs (:numref:`sec_text-sequence`). Une exécution standard de $2{,}000$ pas avec des mini-lots de $64$ fenêtres traite $2{,}000 \times 64 \times 64 \approx 8.2 \times 10^6$ octets cibles. Afin d'éviter de répéter les exemples d'entraînement (ce qui mêlerait vitesse d'optimisation et mémorisation), nous entraînons le modèle sur le premier fragment de WikiText-103 :cite:`Merity.Xiong.Bradbury.ea.2016` ($\sim 2.7 \times 10^8$ octets UTF-8 d'articles Wikipédia). Chaque mini-lot d'entraînement échantillonne $64$ fenêtres à des positions d'octets aléatoires, de sorte qu'une exécution de $2{,}000$ pas ne parcourt qu'environ $\sim 3\%$ du corpus et évalue du texte inédit à chaque pas. La perplexité de validation est mesurée sur des fenêtres consécutives sans chevauchement de la partition de validation de $1.1 \times 10^6$ octets.

<!--en:85b3351e-->
Instancier `WikiText103(batch_size=64, num_steps=64)` télécharge les fragments d'entraînement et de validation, puis décode les $300$ premiers octets du corpus :

<!--en:82de5a9a-->
### Architecture et groupes de paramètres

<!--en:0e93031e-->
`TinyLM` est un transformeur à décodeur seul à deux blocs (:numref:`chap_transformers`), doté d'une dimension de plongement (embedding) $d_{\text{model}} = 128$, de $2$ têtes d'attention causale et d'un MLP GELU à deux couches de largeur cachée $4 d_{\text{model}} = 512$ par bloc. Chaque sous-couche est précédée d'une LayerNorm (:numref:`subsec_layer-normalization-in-bn`) et entourée d'une connexion résiduelle, le tout suivi d'une LayerNorm finale et d'une tête linéaire de sortie projetant vers $256$ logits d'octets. Les lignes des tables de plongement sont initialisées selon $\mathcal{N}(0, 1)$, et tous les poids et biais linéaires sont tirés uniformément dans $[-1/\sqrt{\text{fan-in}}, 1/\sqrt{\text{fan-in}}]$.

<!--en:1577e145-->
Du point de vue d'un optimiseur, les $470{,}784$ paramètres de `TinyLM` se répartissent en trois groupes structurels distincts que les sections suivantes traiteront différemment (par exemple pour la décroissance découplée des poids à la :numref:`sec_adamw` et l'orthogonalisation matricielle à la :numref:`sec_muon`) :

<!--en:aea00d9d-->
* **Plongements ($9\%$) :** tables de correspondance (`token_emb`, `pos_emb`) dont les lignes reçoivent des gradients creux proportionnels à la fréquence des *jetons* (token).

<!--en:f8920a74-->
* **Matrices de poids ($90\%$) :** matrices denses de projection 2D (`qkv`, `proj`, les deux couches de MLP par bloc et `head`).

<!--en:ab5bee45-->
* **Vecteurs 1D ($<1\%$) :** biais linéaires et vecteurs d'échelle et de décalage des LayerNorm.

<!--en:db57fa92-->
## Le classifieur d'images FashionCNN

<!--en:7a6b8dd0-->
Comme la hiérarchie des optimiseurs sur les transformeurs diffère sensiblement de celle observée sur les réseaux convolutifs, notre second banc d'essai est `FashionCNN`, un classifieur d'images Fashion-MNIST de taille $28 \times 28$ (:numref:`sec_fashion_mnist`). Deux étages composés d'une convolution $3 \times 3$, d'une ReLU et d'un max-pooling $2 \times 2$ ($32$ puis $64$ canaux) réduisent la résolution spatiale à $64 \times 7 \times 7$, suivis de deux couches linéaires ($3{,}136 \to 128 \to 10$). Toutes les couches emploient une initialisation uniforme sur $\pm 1/\sqrt{\text{fan-in}}$, pour un total de $421{,}642$ paramètres.

<!--en:3108b759-->
Nous vérifions à l'aide de `d2l.num_params` que `FashionCNN` compte $421{,}642$ paramètres entraînables :

<!--en:a1705428-->
Avec une taille du lot de $256$, une exécution de $2{,}000$ pas effectue $\sim 8.5$ passages sur les $60{,}000$ images d'entraînement de Fashion-MNIST ; nous suivons donc l'exactitude sur le jeu de test mis de côté parallèlement à la perte d'entraînement grâce à `evaluate_accuracy` :

<!--en:b1886d7f-->
## Banc d'entraînement et fonctions d'évaluation

<!--en:022079bf-->
Les deux modèles associent des logits à chaque mini-lot et minimisent l'entropie croisée moyenne sur un budget de pas fixé. Le :numref:`tab_test-models-helpers` récapitule la boucle d'entraînement et les utilitaires d'évaluation enregistrés dans `d2l`.

<!--en:0088b011-->
:Fonctions partagées d'entraînement et d'évaluation enregistrées dans `d2l`.

<!--en:ef8bc5c6-->
| Fonction | Rôle |

<!--en:5b24ab20-->
| `train_steps` | Entraîner pendant `num_steps` pas (ou jusqu'à ce que `stop(step)` soit vrai) et renvoyer les pertes d'entropie croisée à chaque pas |

<!--en:0ef63dc5-->
| `lm_perplexity` | Calculer la perplexité par jeton $\exp(\text{mean cross-entropy})$ sur un itérateur de lots (:numref:`sec_language-model`) |

<!--en:6b82c432-->
| `evaluate_accuracy` | Calculer l'exactitude de classification sur un itérateur de lots |

<!--en:bee000c7-->
| `final_loss` | Moyenne des $k=100$ dernières pertes par pas (`inf` en cas de divergence) |

<!--en:45cbf257-->
| `smooth` | Moyenne par blocs sur des fenêtres consécutives de $k=25$ pertes pour le tracé |

<!--en:ac7179ca-->
| `steps_to_reach` | Premier pas auquel la perte lissée sur $25$ pas descend à `target` (ou `None`) |

<!--en:f3b83a5f-->
| `lr_sweep` | Entraîner à partir de poids initiaux identiques sur une liste de taux d'apprentissage et renvoyer les courbes de perte et les scores d'évaluation |

<!--en:13fddbea-->
Implémentons d'abord `train_steps`, qui minimise l'entropie croisée moyenne sur `num_steps` mini-lots (en ignorant l'étiquette de remplissage (padding) `-100`) ou jusqu'à ce qu'un prédicat facultatif `stop(step)` soit vérifié :

<!--en:040ec40d-->
Ensuite, `lm_perplexity` évalue un modèle de langage en mode inférence sur un itérateur de mini-lots et renvoie $\exp(\text{mean cross-entropy})$ par jeton :

<!--en:e22848ec-->
Pour résumer et tracer des historiques bruités de pertes par pas, `final_loss` moyenne les $k = 100$ dernières pertes, `smooth` calcule des moyennes par blocs de $25$ pas et `steps_to_reach` repère le premier pas où la perte lissée atteint `target` :

<!--en:c563d9f3-->
Enfin, `lr_sweep` entraîne un nouveau modèle initialisé avec la même graine aléatoire `seed` pour chaque taux d'apprentissage de `lrs`, en exécutant éventuellement `evaluate(model)` tous les `every` pas :

<!--en:9c701936-->
## Exécutions de référence sous SGD par mini-lots et protocole expérimental

<!--en:259b797c-->
Établissons maintenant notre référence à l'aide de la SGD par mini-lots à taux constant ($2{,}000$ pas, sans momentum ni décroissance des poids). Sur `TinyLM`, un modèle non entraîné démarre légèrement au-dessus de l'entropie croisée de la loi uniforme $\ln 256 \approx 5.55$ nats/octet (vers $\sim 5.71$ nats/octet en raison de la variance initiale des logits ; exercice :exref:`ex_test-models-initial-loss`). À titre de repères sur WikiText-103, une table unigramme de fréquences d'octets atteint $\sim 3.2$ nats/octet et une table bigramme de paires d'octets atteint $\sim 2.5$ nats/octet (exercice :exref:`ex_test-models-landmarks`). La :numref:`fig_opt_loss_landmarks` réunit ces repères sur une même échelle ; toutes les pertes du chapitre peuvent s'y comparer.

<!--en:78c7f4d1-->
![Repères de perte pour la modélisation du langage au niveau de l'octet sur WikiText-103. Gris : `TinyLM` non entraîné et prédiction uniforme. Bleu : tables d'octets unigramme et bigramme. Orange : `TinyLM` après $2{,}000$ pas de SGD, mesuré ci-dessous, puis après les meilleures exécutions réglées plus loin dans ce chapitre.](../img/mdl-opt-loss-landmarks.svg)

<!--en:494e346f-->
Définissons d'abord les fermetures de construction du modèle et de la SGD ordinaire `make_lm`, `sgd` et `new_seed` :

<!--en:8eabc941-->
Exécuter `lr_sweep` sur `TinyLM` pour $\eta \in \{0.1, 0.5, 2.5\}$ et tracer les pertes par pas face au repère uniforme $\ln 256$ met en évidence les trois régimes canoniques du taux d'apprentissage :

<!--en:6d311fc4-->
* **Trop élevé ($\eta = 2.5$) :** franchit le seuil de stabilité locale $2/L$ dès le premier pas et diverge vers `inf` en moins de dix pas.

<!--en:181111b7-->
* **Trop bas ($\eta = 0.1$) :** descend régulièrement mais lentement, n'atteignant que $\sim 2.5$ nats/octet (le niveau du bigramme) au pas $2{,}000$.

<!--en:82af186b-->
* **Bien réglé ($\eta = 0.5$) :** subit de brefs pics transitoires initiaux lorsque le réseau traverse des zones initiales de forte courbure, puis se rétablit et descend aux alentours de $2.1$ nats/octet.

<!--en:36867443-->
Sur `FashionCNN`, la SGD ordinaire à $\eta = 0.3$ atteint une perte d'entraînement de $\sim 0.22$ et une exactitude sur le jeu de test de $\sim 90\%$ :

<!--en:1853090e-->
### Protocole de comparaison et seuils de significativité

<!--en:6343c31a-->
Conformément au *Deep Learning Tuning Playbook* :cite:`Godbole.Dahl.Gilmer.ea.2023`, comparer équitablement deux optimiseurs exige de traiter le taux d'apprentissage $\eta$ comme un **hyperparamètre de nuisance** qu'il faut balayer indépendamment pour chaque méthode (`lr_sweep` sur une grille logarithmique à partir de poids initiaux partagés), plutôt que de comparer deux optimiseurs à un même taux d'apprentissage choisi arbitrairement :cite:`Schmidt.Schneider.Hennig.2021`. Outre la perte minimale atteinte au meilleur taux d'apprentissage de chaque optimiseur, nous relevons sa **plage utile de taux d'apprentissage** (les points de la grille qui terminent à moins de $0.15$ nat de l'optimum).

<!--en:30e270a5-->
Sur $5$ graines aléatoires indépendantes à un taux d'apprentissage bien réglé, la perte finale d'entraînement sur $100$ pas (`final_loss`) et la perte de validation de `TinyLM` varient sur une amplitude de $\sim 0.01\text{--}0.015$ nat, tandis que `FashionCNN` varie d'environ $\sim 0.02$ en perte d'entraînement et de $\sim 1\%$ en exactitude de test. En adoptant une marge prudente égale à $3\times$ cette étendue, nous ne jugeons une différence sur une seule exécution statistiquement significative que si elle dépasse **$0.05$ nat** sur `TinyLM` ou **$0.06$ en perte d'entraînement ($3\%$ d'exactitude de test)** sur `FashionCNN` ; des écarts plus faibles sont considérés comme des ex æquo tant qu'ils ne sont pas confirmés sur plusieurs graines.

<!--en:30ac03ff-->
## Résumé

<!--en:470421c0-->
Nos comparaisons empiriques associent deux bancs d'essai complémentaires de réseaux de neurones : `TinyLM` ($470{,}784$ paramètres : $90\%$ de matrices de projection 2D, $9\%$ de plongements et $<1\%$ de vecteurs 1D), entraîné en flux continu sur des fenêtres aléatoires de $64$ octets de WikiText-103 de sorte qu'une exécution de $2{,}000$ pas évalue du texte inédit à chaque pas, et `FashionCNN` ($421{,}642$ paramètres), entraîné pendant $\sim 8.5$ époques sur des mini-lots de $256$ images de Fashion-MNIST et évalué à la fois par sa perte d'entraînement et par son exactitude sur le jeu de test. Les entropies analytiques et empiriques uniforme, unigramme et bigramme sur octets étalonnent l'échelle des pertes de `TinyLM` avant tout entraînement. Afin de séparer les progrès algorithmiques réels de la sensibilité aux hyperparamètres et aux graines aléatoires, chaque comparaison balaie indépendamment le taux d'apprentissage $\eta$ de chaque optimiseur à partir de poids initiaux identiques, en rapportant à la fois la perte optimale et la plage utile de taux face à un seuil de significativité inter-graines de $0.05$ nat sur `TinyLM` ($0.06$ en perte ou $3\%$ en exactitude sur `FashionCNN`).

<!--en:2294243a-->
## Exercices

<!--en:2ba63d7a-->
1. **Perte initiale avant l'entraînement.**
   :exlabel:`ex_test-models-initial-loss`
    1. Si les logits $z_1, \ldots, z_V$ sont tirés i.i.d. selon $\mathcal{N}(0, s^2)$ indépendamment de la cible, utilisez $\sum_{i=1}^V e^{z_i} \approx V \mathbb{E}[e^{z_i}] = V e^{s^2/2}$ pour montrer que l'entropie croisée initiale vaut approximativement $\ln V + s^2 / 2$ en espérance.
    1. Sachant que les sorties de LayerNorm sont de moyenne $0$ et de variance $1$ et que les poids et biais de la tête sont tirés selon $\mathcal{U}(-1/\sqrt{128}, 1/\sqrt{128})$, montrez que $s^2 = 129/384 \approx 1/3$ et $\ln 256 + 1/6 \approx 5.71$ nats, en accord avec la perte au pas $1$ de `TinyLM`. Que vaut la perte initiale si les poids et le biais de la tête sont initialisés à zéro ?

<!--en:b5b43baf-->
1. [code] **Diagnostiquer des courbes de perte sur `FashionCNN`.** Entraînez `FashionCNN` avec la SGD ordinaire pour $\eta \in \{0.003, 0.03, 0.3, 1.0\}$ et tracez les pertes par pas sur un axe logarithmique face au repère uniforme $\ln 10 \approx 2.3026$. Pour l'exécution qui stagne au voisinage de $\ln 10$, inspectez la fraction d'activations ReLU mortes sur un mini-lot afin d'expliquer la disparition du gradient.
   :exlabel:`ex_test-models-diagnosis`

<!--en:055aec60-->
1. [code] **La frontière de divergence sur `TinyLM`.** Balayez la SGD ordinaire sur `TinyLM` pour $\eta \in \{0.7, 1.0, 1.4, 2.0\}$ sur $5$ graines (`lr_sweep(..., verbose=False)`). Relevez le taux de survie, le pas auquel échouent les exécutions divergentes et la plus basse perte obtenue parmi les exécutions survivantes.
   :exlabel:`ex_test-models-edge`

<!--en:f4f8c6ab-->
1. [code] **Dispersion multi-graines et erreur type.** ● Exécutez $20$ graines de `TinyLM` avec AdamW (:numref:`sec_adam`) à $\eta = 3 \times 10^{-3}$ (`weight_decay=0`), comparez l'écart-type empirique $\sigma$ de `final_loss` à l'estimateur gaussien fondé sur l'étendue $\text{range}/3.7$, et calculez combien de graines $k$ sont nécessaires pour détecter un écart de $0.005$ nat à deux erreurs types ($\sigma\sqrt{2/k}$).
   :exlabel:`ex_test-models-range`

<!--en:1ba2a463-->
1. [code] **Perte d'entraînement face à la perte de validation et surapprentissage sur petits corpus.**
   :exlabel:`ex_test-models-held-out`
    1. Expliquez pourquoi `final_loss` (moyennée sur les $100$ derniers pas d'entraînement) est légèrement supérieure ($0.02\text{--}0.03$ nat) à la perte de validation mesurée après le pas $2000$ sur `TinyLM`, et vérifiez-le en évaluant le point de sauvegarde final sur des fenêtres d'entraînement mises de côté.
    1. Restreignez le corpus à $100{,}000$ octets via `WikiText103(batch_size=64, num_steps=64, num_train=100000)` ($\sim 80$ époques en $2{,}000$ pas) et tracez la perte d'entraînement face à la perte de validation tous les $250$ pas (`every=250`).

<!--en:e0b83862-->
1. [code] **Repères $n$-grammes par comptage.** Calculez l'entropie empirique unigramme sur octets ($\sim 3.2$ nats) ainsi que les entropies croisées bigramme ($\sim 2.5$ nats) et trigramme avec lissage additif d'ordre un à partir des $10^7$ premiers octets d'entraînement de `WikiText103`, évaluées sur la partition de validation, puis comparez-les aux pertes de `TinyLM` après $2{,}000$ pas sous SGD (environ $2.1$ nats) et sous AdamW ($1.59$ nat, :numref:`sec_adam`).
   :exlabel:`ex_test-models-landmarks`

<!--en:700b0975-->
[Discussions](https://d2l.discourse.group/t/36884)

<!--en:220a2215-->
Deux modèles d'essai : TinyLM et FashionCNN<br>**transformeur au niveau de l'octet · classifieur convolutif · repères statistiques · protocole de balayage · significativité multi-graines**

<!--en:c4792d67-->
::: {.slide title="Des formes quadratiques solubles aux bancs d'essai neuronaux"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:f31c97d2-->
- **Pourquoi les formes quadratiques ne suffisent pas :** les réseaux de neurones présentent une raideur évolutive $\lambda_{\max}(\mathbf{x}_t)$, des écarts de gradient de $40\times$ entre couches et une variance stochastique selon la graine.

<!--en:3c69060d-->
- **Trois piliers expérimentaux :**
  1. **Deux modèles complémentaires :** `TinyLM` (transformeur sur octets en un seul passage) et `FashionCNN` (CNN d'images sur plusieurs époques).
  2. **Repères de perte avant entraînement :** entropies analytiques uniforme, unigramme et bigramme sur octets.
  3. **Protocole de réglage équitable :** balayage indépendant du taux par méthode depuis une graine commune avec seuils de significativité de $3\times$ la dispersion inter-graines.

<!--en:dc37875f-->
::: {.slide title="Banc d'essai 1 : TinyLM sur les octets de WikiText-103 en un passage"}

<!--en:a94e4287-->
[Banc d'essai de modélisation du langage]{.kicker}

<!--en:758186fe-->
- **Prédiction autorégressive d'octets ($V = 256$) :** prédit l'octet UTF-8 suivant à partir d'une fenêtre de contexte de $64$ octets consécutifs.

<!--en:1228b174-->
- **Régime de flux en un seul passage :**
  - Corpus : premier fragment de WikiText-103 ($\sim 2.7 \times 10^8$ octets UTF-8 d'articles Wikipédia).
  - Mini-lot : $b = 64$ fenêtres de $64$ octets ($4{,}096$ octets cibles/pas) tirées à des positions aléatoires.
  - Une exécution de $2{,}000$ pas traite $8.2 \times 10^6$ octets ($\sim 3\%$ du corpus), de sorte que chaque pas évalue du texte inédit sans mémorisation.

<!--en:6785d680-->
::: {.slide title="Au cœur de TinyLM : architecture transformeur à décodeur seul"}

<!--en:e2318e9f-->
[Structure du transformeur]{.kicker}

<!--en:12d364fc-->
- **Plongements :** $\mathbf{H}_0 = \mathbf{E}_{\text{tok}}(\mathbf{X}) + \mathbf{E}_{\text{pos}}(0..63) \in \mathbb{R}^{B \times 64 \times 128}$, initialisés selon $\mathcal{N}(\mathbf{0}, \mathbf{I})$.

<!--en:12fc287a-->
- **Deux blocs résiduels pré-normalisés ($d_{\text{model}} = 128, 2\text{ heads}$) :**
  $$\mathbf{H} \leftarrow \mathbf{H} + \text{CausalMHA}(\text{LN}_1(\mathbf{H}))$$
  $$\mathbf{H} \leftarrow \mathbf{H} + \text{MLP}_{\text{GELU}}(\text{LN}_2(\mathbf{H}))$$

<!--en:ba0680d6-->
- **Tête de lecture :** $\text{Linear}_{128 \to 256}(\text{LN}(\mathbf{H}))$ initialisée selon $\mathcal{U}(-1/\sqrt{\text{fan-in}}, 1/\sqrt{\text{fan-in}})$.

<!--en:b988fbac-->
::: {.slide title="Recensement des paramètres de TinyLM : trois groupes structurels"}

<!--en:02b290ea-->
[Où résident les paramètres]{.kicker}

<!--en:ee465477-->
Pour un optimiseur, les $470{,}784$ paramètres de `TinyLM` se répartissent en trois groupes structurels distincts :

<!--en:162a45a9-->
- **1. Matrices de poids denses 2D ($425{,}984$ param., $90.5\%$) :** quatre matrices par bloc (`qkv` $128 \to 384$, `proj` $128 \to 128$, `mlp` $128 \to 512 \to 128$) plus la tête `head` ($128 \to 256$). Soumises à la décroissance des poids dans AdamW (§{sec_adam}) ; matrices internes orthogonalisées dans Muon (§{sec_muon}).

<!--en:c23d8e09-->
- **2. Tables de plongements ($40{,}960$ param., $8.7\%$) :** `token_emb` ($256 \times 128$) et `pos_emb` ($64 \times 128$) ; reçoivent des gradients creux par ligne proportionnels à la fréquence des octets.

<!--en:841fe259-->
- **3. Vecteurs 1D ($3{,}840$ param., $0.8\%$) :** biais linéaires et paramètres d'échelle et de décalage des LayerNorm.

<!--en:7629fbcb-->
::: {.slide title="Recensement des paramètres de TinyLM : trois groupes structurels (suite)" layout="tall-output"}

<!--en:02b290ea-2-->
[Où résident les paramètres]{.kicker}

<!--en:a3cf562e-->
Le recensement détaille chaque tenseur de paramètres avec sa forme et sa taille, puis affiche les totaux des trois groupes :

<!--en:7ae2af0e-->
::: {.slide title="Banc d'essai 2 : FashionCNN sur les images Fashion-MNIST"}

<!--en:8958999d-->
[Classifieur convolutif]{.kicker}

<!--en:beb410b2-->
- **Pourquoi une seconde architecture ?** Les écarts entre optimiseurs qui sont marqués sur les transformeurs s'amenuisent souvent sur les réseaux convolutifs.

<!--en:d5aa8d00-->
- **Architecture ($421{,}642$ paramètres) :**
  - `conv1` ($1 \to 32$, $3 \times 3$, ReLU, max-pooling $2 \times 2$ $\to 32 \times 14 \times 14$) : $320$ param.
  - `conv2` ($32 \to 64$, $3 \times 3$, ReLU, max-pooling $2 \times 2$ $\to 64 \times 7 \times 7$) : $18{,}496$ param.
  - `fc1` ($3{,}136 \to 128$, ReLU) : $401{,}536$ param. (**$95\%$ du total**).
  - `fc2` ($128 \to 10$ logits) : $1{,}290$ param.

<!--en:7dad6f1f-->
::: {.slide title="Comparer côte à côte les deux bancs d'essai neuronaux"}

<!--en:fdeedfc1-->
[Régimes complémentaires]{.kicker}

<!--en:1d5a9879-->
- **Passage unique face à exposition multi-époques ($2{,}000$ pas) :**
  - `TinyLM` parcourt $0.03$ époque ($3\%$ de $270\text{M}$ d'octets), soit du texte inédit à chaque pas sans mémorisation.
  - `FashionCNN` parcourt $8.5$ époques ($512\text{K}$ évaluations sur $60\text{K}$ images) et requiert l'exactitude sur le jeu de test pour surveiller le surapprentissage.

<!--en:c1da6721-->
- **Géométrie complémentaire des paramètres :**
  - `TinyLM` répartit $90.5\%$ de ses poids sur $9$ matrices de transformeur auxquelles s'ajoutent des plongements creux ; `FashionCNN` concentre $95\%$ de ses poids dans `fc1`.

<!--en:69e4e941-->
::: {.slide title="Banc d'entraînement partagé et utilitaires d'évaluation"}

<!--en:f3b6b203-->
[Infrastructure expérimentale]{.kicker}

<!--en:4713b686-->
- **Balayage et boucle contrôlés (`lr_sweep`, `train_steps`) :** clonent une même initialisation aléatoire sur une grille logarithmique de valeurs de $\eta$ et exécutent $T = 2{,}000$ mini-lots.

<!--en:366e23cb-->
- **Métriques de trajectoire lissées (`final_loss`, `steps_to_reach`) :** moyennent les $k = 100$ dernières pertes et repèrent le premier bloc de $25$ pas atteignant un seuil cible.

<!--en:2f8bb849-->
- **Évaluation hors entraînement (`lm_perplexity`, `evaluate_accuracy`) :** évalue $1.1\text{M}$ d'octets de validation ou $10{,}000$ images de test en mode inférence.

<!--en:04419847-->
::: {.slide title="Repères de théorie de l'information avant tout entraînement"}

<!--en:897bf9d4-->
[Étalonner l'échelle des pertes]{.kicker}

<!--en:2a46ed1d-->
- **Pas 1 non entraîné ($\approx 5.71$ nats) :** des logits aléatoires en sortie $z_i \sim \mathcal{N}(0, s^2)$ avec $s^2 \approx 1/3$ ajoutent une pénalité de variance $s^2/2 \approx 0.17$ au-dessus de la loi uniforme.

<!--en:18a5a3ee-->
- **Prédiction aléatoire uniforme ($5.55$ nats) :** $\ln 256$ ($\ln 10 \approx 2.30$ sur `FashionCNN`).

<!--en:5e0ace5b-->
- **Fréquence unigramme des octets ($\approx 3.18$ nats) :** comptages marginaux UTF-8 sans contexte.

<!--en:99b50ddd-->
- **Table bigramme ($\approx 2.50$ nats) :** loi conditionnelle $p(b_t \mid b_{t-1})$ ; passer sous $2.50$ nats atteste un apprentissage du contexte sur plusieurs octets.

<!--en:36fd5241-->
::: {.slide title="SGD par mini-lots de référence sur TinyLM pour trois taux"}

<!--en:72836ade-->
[Trois régimes canoniques]{.kicker}

<!--en:d89bfaad-->
- Balayer la SGD ordinaire par mini-lots (sans momentum ni décroissance des poids, $2{,}000$ pas) sur $\eta \in \{0.1, 0.5, 2.5\}$ depuis des poids initiaux identiques révèle trois trajectoires distinctes :
  - **$\eta = 0.1$ (bleu) :** descente régulière et monotone qui termine à **environ $2.5$ nats**, atteignant tout juste le repère de la table bigramme ($2.5$).
  - **$\eta = 0.5$ (orange) :** bondit de $>1$ nat lors des $30$ premiers pas, puis se rétablit et atteint **environ $2.1$ nats**.
  - **$\eta = 2.5$ (vert) :** baisse au pas 1, explose au-dessus de $6$ nats au pas 2 et diverge vers **`inf`** en moins de $10$ pas.

<!--en:03a3bafa-->
::: {.slide title="Diagnostiquer les modes d'échec du taux d'apprentissage sur les courbes"}

<!--en:b6ed3036-->
[Lecture des journaux d'entraînement]{.kicker}

<!--en:f7919ea4-->
- **$\eta = 0.1$ (déplacement sous-dimensionné) :** descente régulière encore en baisse au pas $2{,}000$ ; le déplacement cumulé $B_T = \eta T = 200$ est trop faible $\to$ **augmenter $\eta$**.

<!--en:4e0effa8-->
- **$\eta = 0.5$ (près du seuil de raideur initiale $2/L$) :** pic précoce $>1$ nat aux pas $1\text{--}30$, puis descente rapide vers environ $2.1$ nats $\to$ **ajouter un échauffement (§{sec_scheduler}) ou un écrêtage (§{sec_practice})**.

<!--en:4dfe1837-->
- **$\eta = 2.5$ (dépasse $2/\lambda_{\max}$) :** le pas 1 survole la vallée vers un bassin plus raide et diverge vers `inf` $\to$ **abaisser $\eta$**.

<!--en:9f254e8b-->
::: {.slide title="SGD par mini-lots de référence sur FashionCNN"}

<!--en:97e37b0e-->
[Référence en classification]{.kicker}

<!--en:c1318232-->
- Exécuter exactement la même boucle `train_steps` de $2{,}000$ pas sur `FashionCNN` ($b = 256$ images) avec la SGD ordinaire à $\eta = 0.3$ établit la référence en classification d'images :
  - **Perte finale d'entraînement :** $\approx 0.22\text{--}0.23$ nat (contre $\ln 10 \approx 2.30$ pour une loi uniforme).
  - **Exactitude sur le jeu de test :** $\approx 89.5\%\text{--}90.5\%$.

<!--en:4db63b4c-->
- Ensemble, **`TinyLM` (environ $2.1$ nats sous SGD ordinaire)** et **`FashionCNN` (perte de $0.22$ / exactitude de test de $90\%$)** servent de références pour les §{sec_momentum}–§{sec_practice}.

<!--en:9ff6b5fc-->
::: {.slide title="Comparaisons équitables : le protocole des paramètres de nuisance"}

<!--en:0663da23-->
[Protocole expérimental]{.kicker}

<!--en:48de5ec1-->
- **Pourquoi les comparaisons à $\eta$ fixé échouent :** la SGD ordinaire multiplie les gradients bruts ($\eta^\star \approx 0.5$), tandis qu'AdamW normalise la longueur des pas ($\eta^\star \approx 3 \times 10^{-3}$).

<!--en:4f06b001-->
- **Réglage des hyperparamètres de nuisance (Godbole et al., 2023) :** balayer $\eta$ indépendamment sur une grille logarithmique pour chaque optimiseur à partir de poids initiaux communs.

<!--en:00643857-->
- **Rapporter performance optimale et largeur :** extraire le score optimal en $\eta^\star$ *ainsi que* la plage utile de taux terminant à moins de $+0.15$ nat de $\eta^\star$.

<!--en:344a5c0f-->
::: {.slide title="Rapporter à la fois le score optimal et la plage utile de taux"}

<!--en:83d1b931-->
[Robustesse face au score maximal]{.kicker}

<!--en:b9a56cf1-->
Lors de l'évaluation d'un balayage du taux d'apprentissage `lr_sweep` sur une grille logarithmique (p. ex. par facteurs $\sim 3\times$), on extrait deux métriques distinctes pour chaque optimiseur :

<!--en:665eaf1a-->
- **1. Score réglé à l'optimum de la grille $\eta^\star$ :** la plus basse `final_loss` (ou perte de validation) atteinte parmi les points testés, à partir de poids initiaux identiques.

<!--en:c28894b8-->
- **2. Plage utile de taux d'apprentissage :** l'étendue des taux de la grille qui terminent à moins de **$+0.15$ nat** de l'optimum ($>10\times$ la dispersion inter-graines).
  - *Exemple sur `TinyLM` :* sous la SGD ordinaire parmi $\{0.1, 0.5, 2.5\}$, un seul point ($\eta = 0.5$ à environ $2.1$ nats) est exploitable ($\eta = 0.1$ est pire d'environ $0.35$ nat ; $\eta = 2.5$ diverge vers `inf`).
  - Comme le montrent les §{sec_adam}–§{sec_muon}, les optimiseurs adaptatifs et orthogonalisés élargissent cette fenêtre utile sur tout un ordre de grandeur ($10^{-3}$ à $10^{-2}$ ou $3 \times 10^{-2}$).

<!--en:afa251ce-->
::: {.slide title="Dispersion inter-graines et seuil de significativité à 3×"}

<!--en:cc684e1e-->
[Rigueur statistique]{.kicker}

<!--en:bce57f3d-->
- **Variabilité d'une graine à l'autre :** changer les poids initiaux et le tirage des mini-lots fait varier l'étendue sur 5 graines de $0.010\text{--}0.015$ nat sur `TinyLM` et de $0.8\%\text{--}1.0\%$ d'exactitude sur `FashionCNN`.

<!--en:c6f0da15-->
- **Seuil de décision à $3\times$ sur une seule exécution :**
  - **`TinyLM` :** exiger un gain **$\ge 0.05$ nat/octet**.
  - **`FashionCNN` :** exiger un gain **$\ge 0.06$ en perte** ou **$\ge 3.0\%$ en exactitude**.

<!--en:557db4b6-->
- Les écarts inférieurs sur une seule exécution sont traités comme des **ex æquo statistiques** tant qu'ils ne sont pas moyennés sur plusieurs graines.

<!--en:07bfd2db-->
::: {.slide title="Vérification des acquis : repères, diagnostic des courbes et graines"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:8a74d102-->
Appliquer le protocole expérimental de cette section à trois questions concrètes :

<!--en:be732bd0-->
1. **Tête initialisée à zéro :** dans l'exercice 1, un `TinyLM` non entraîné avec poids aléatoires par défaut sur la tête ($s^2 \approx 1/3$) démarre à $\ln 256 + s^2/2 \approx 5.71$ nats. Quelle est sa perte au pas 1 si les poids et les biais de la tête de sortie sont initialisés exactement à zéro ?

<!--en:88ea756d-->
2. **Gain réel ou ex æquo statistique ?** Lors d'une exécution unique de $2{,}000$ pas depuis des poids initiaux partagés, l'optimiseur A termine à $1.57$ nat sur `TinyLM` et $90.4\%$ d'exactitude sur `FashionCNN`, tandis que l'optimiseur B termine à $1.59$ nat et $89.6\%$ d'exactitude. Quel optimiseur l'emporte ?

<!--en:525fd026-->
3. **Perte d'entraînement face à la perte de validation sur `TinyLM` :** pourquoi la perte de validation de `TinyLM` après le pas $2{,}000$ est-elle typiquement *inférieure* de $0.02\text{--}0.03$ nat à `final_loss` ?

<!--en:6fe2cdb5-->
::: {.slide title="Vérification des acquis : repères, diagnostic des courbes et graines (réponses)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:055c1cea-->
1. Des poids et biais nuls sur la tête produisent des logits nuls ($\mathbf{z} = \mathbf{0}$), ce qui donne une loi uniforme exacte $p_i = 1/256$ et une perte initiale **$\ln 256 \approx 5.545$ nats** ($0.17$ nat plus bas dès le pas 1).

<!--en:4bb73f1f-->
2. **Ce sont deux ex æquo.** Sur `TinyLM`, $|1.57 - 1.59| = 0.02 < 0.05$ nat ; sur `FashionCNN`, $|90.4\% - 89.6\%| = 0.8\% < 3.0\%$. Trancher un écart de $0.02$ nat exige de moyenner sur plusieurs graines.

<!--en:dab91ca2-->
3. Comme `TinyLM` découvre du texte inédit à chaque pas (aucun surapprentissage) et continue de progresser entre les pas $1{,}900$ et $2{,}000$, `final_loss` moyenne les pas $1{,}901\text{--}2{,}000$ tandis que la validation évalue les poids finaux du pas $2{,}000$.

<!--en:92bbb21b-->
::: {.slide title="Résumé : modèles d'essai, repères et protocole de réglage"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:346214f9-->
| Composant | Spécification | Chiffres clés à retenir | Rôle pédagogique |

<!--en:744a2a8b-->
| **`TinyLM` sur WikiText-103** | Transformeur à 2 blocs, $d=128$, $2$ têtes, lots d'octets $64 \times 64$ | $470{,}784$ param. ($90\%$ matrices, $9\%$ plong., $1\%$ vecteurs) ; $3\%$ du corpus en $2{,}000$ pas | Banc d'essai de préentraînement en un passage sans mémorisation |

<!--en:1a782340-->
| **`FashionCNN` sur Fashion-MNIST** | 2 étages Conv-ReLU-Pool + 2 couches FC, $b = 256$ images | $421{,}642$ param. ($95\%$ dans `fc1`) ; $8.5$ époques en $2{,}000$ pas | Banc d'essai de classification multi-époques avec exactitude hors entraînement |

<!--en:54410060-->
| **Repères de perte initiaux** | Prédicteurs d'octets analytiques ou par comptage | Non entraîné $5.71 \to$ uniforme $5.55 \to$ unigramme $3.2 \to$ bigramme $2.5$ nats | Ancre la signification sémantique d'une valeur en nats/octet |

<!--en:8dd29da3-->
| **Références sous SGD ordinaire** | $2{,}000$ pas, $\eta$ constant réglé sur grille | `TinyLM` à $\eta=0.5$ : **$\approx 2.1$ nats** ; `FashionCNN` à $\eta=0.3$ : **perte $0.22$ / exact. $90\%$** | Barre de référence que le momentum, AdamW et Muon doivent franchir |

<!--en:845f8f4b-->
| **Comparaison et significativité** | Balayage indépendant du taux par méthode sur graine commune | Seuil sur 1 exécution : **$0.05$ nat** (`TinyLM`), **perte $0.06$ / exact. $3\%$** (`FashionCNN`) | Sépare les gains algorithmiques du réglage de nuisance et du bruit des graines |
