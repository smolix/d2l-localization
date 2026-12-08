<!--en:8e3f998d-->
# En pratique

<!--en:060e9ca8-->
Dans nos petites expériences jusqu'ici, chaque entraînement ne prenait que quelques secondes, ce qui nous permettait de balayer des grilles de taux d'apprentissage et de relancer l'exécution dès qu'une mise à jour divergeait. Les entraînements en production sont tout autres : lorsqu'une seule exécution dure des jours ou des semaines, la plupart des réglages doivent être fixés à l'avance, un unique pic de gradient non maîtrisé peut ruiner des heures de progression et le point de sauvegarde final ne doit pas dépendre du hasard du dernier tirage de mini-lot.

<!--en:39b19ec8-->
Même à une échelle extrême (comme le modèle PaLM à $540$ milliards de paramètres entraîné sur $6{,}144$ puces TPU, qui a subi environ $20$ pics soudains de perte malgré un écrêtage actif du gradient :cite:`chowdhery2022palm`), un entraînement fiable repose sur trois piliers opérationnels :

<!--en:01e4dbf6-->
1. **Garde-fous contre les instabilités transitoires :** l'**écrêtage du gradient** (gradient clipping) par norme globale (:numref:`sec_rnn-scratch`) plafonne les pas anormaux sous la SGD et protège l'accumulateur du second moment $\mathbf{v}_t$ d'AdamW contre les pics transitoires de gradient, en complément d'une reprise sur point de sauvegarde antérieur.

<!--en:9253ca9b-->
2. **Lissage des itérés :** le maintien d'une **moyenne mobile exponentielle (EMA)** des poids du modèle élimine les fluctuations à haute fréquence dans la boule de bruit sans exiger une décroissance complète du taux d'apprentissage jusqu'à zéro.

<!--en:c96c8651-->
3. **Étalonnage systématique sur de courts essais témoins :** choisir la taille du lot à partir du débit matériel et de $b_{\text{noise}}$ (:numref:`sec_batch_size`), adopter des réglages d'optimiseur éprouvés et étalonner le taux d'apprentissage maximal sur une courte exécution ($10\%$ de l'horizon) avant de lancer le calendrier complet d'échauffement et de décroissance (:numref:`sec_scheduler`).

<!--en:b4c5e360-->
Dans cette section, nous examinons chacun de ces trois piliers et les assemblons en une configuration complète de bout en bout pour un modèle `TinyLM` non réglé de $3.3$ millions de paramètres à $4$ blocs.

<!--en:87bd8eb7-->
## Écrêtage du gradient et reprise après pic

<!--en:36d967f9-->
Comme nous l'avons introduit pour les réseaux récurrents à la :numref:`sec_rnn-scratch`, l'**écrêtage du gradient** par norme globale traite le gradient concaténé sur l'ensemble des paramètres comme un unique vecteur $\mathbf{g}$ et le remet à l'échelle dès que sa norme euclidienne $\|\mathbf{g}\|_2$ dépasse un seuil $\theta$ :

<!--en:2fab7803-->
Comme le facteur d'échelle $\theta / \|\mathbf{g}\|_2$ est global, l'écrêtage préserve la direction relative entre toutes les couches tout en plafonnant à $\theta$ la norme euclidienne du gradient transmis à l'optimiseur.

<!--en:349acad3-->
### L'écrêtage comme garde-fou ou comme frein permanent

<!--en:dae9801e-->
À la :numref:`sec_adam`, la SGD avec un momentum de $0.9$ sur `TinyLM` a divergé vers `inf` à $\eta = 1.0$ dès les $20$ premiers pas. Le taux $\eta = 1.0$ est-il trop élevé sur l'ensemble de la surface de perte, ou seulement lors des premiers pas transitoires où des poids fraîchement initialisés engendrent de grands gradients ? Chargeons d'abord le flux `WikiText103` ($b = 64$, longueur de fenêtre $64$) :

<!--en:fee13756-->
Ensuite, `run(seed, lr, max_norm)` entraîne `TinyLM` pendant $2{,}000$ pas de SGD avec un momentum de $0.9$ écrêté à `max_norm`, en renvoyant à la fois les pertes à chaque pas et les normes de gradient avant écrêtage :

<!--en:743056b6-->
Nous testons maintenant $(\eta, \theta) \in \{(1.0, \infty), (1.0, 1.0), (0.3, \infty), (3.0, 1.0)\}$ sur deux graines aléatoires, en relevant le nombre de pas qui déclenchent l'écrêtage ($\|\mathbf{g}_t\|_2 > \theta$), le dernier pas où l'écrêtage s'active et la norme médiane du gradient :

<!--en:4e44306d-->
Pour $\eta = 1.0$, l'écrêtage à $\theta = 1.0$ ne se déclenche que sur les quelques premières dizaines de pas (tous avant le pas $50$) et ne s'active plus jamais sur les $1{,}950$ pas restants (où la norme médiane du gradient vaut $\sim 0.25$), sauvant ainsi l'exécution de `inf` pour l'amener à $\sim 1.61\text{--}1.64$ nats. Ici, l'écrêtage agit comme un **garde-fou** : il intervient sur $<2\%$ des pas afin d'empêcher une explosion transitoire initiale (et d'absorber un bruit de gradient à queue lourde :cite:`Zhang.Karimireddy.Veit.ea.2020`). En revanche, pour $\eta = 3.0$, l'écrêtage se déclenche à chaque pas tant que la norme du gradient reste finie, et l'entraînement échoue malgré tout (la perte stagne à $100\text{--}200$ nats ou déborde vers `inf`) : lorsque l'écrêtage reste actif en permanence comme un **frein**, le taux d'apprentissage $\eta$ est tout simplement trop grand :cite:`Godbole.Dahl.Gilmer.ea.2023`. En pratique, réglez $\theta$ environ $3\text{--}5\times$ au-dessus de la norme médiane du gradient en régime stationnaire (typiquement $\theta = 1.0$) et surveillez la proportion de pas écrêtés.

<!--en:261fb223-->
### Écrêtage sous AdamW et protocole opérationnel de reprise après pic

<!--en:b20c82c5-->
Sous AdamW (:numref:`sec_adam`), un unique gradient anormal $g \gg \sqrt{v_{t-1}}$ produit déjà un pas borné d'au plus $\eta(1-\beta_1)/\sqrt{1-\beta_2}$ ($\approx 3.2\,\eta$ pour $\beta_2 = 0.999$, ou $0.45\,\eta$ pour $\beta_2 = 0.95$). Plutôt que de borner le pas immédiat, **l'écrêtage sous AdamW protège l'état du second moment $\mathbf{v}_t$** : un pic de gradient non écrêté de facteur $100\times$ injecte $(1-\beta_2) \times 10^4$ fois le carré du gradient normal dans $v_t$, ce qui gonfle le dénominateur $\sqrt{\hat{v}_t}$ et paralyse l'apprentissage pendant les $\sim 1/(1-\beta_2)$ pas suivants ($1{,}000$ pas à $\beta_2 = 0.999$ ; $20$ pas à $\beta_2 = 0.95$).

<!--en:a9c6171a-->
Lorsqu'un pic soudain de perte survient malgré l'écrêtage du gradient (et malgré des régularisateurs auxiliaires sur les logits tels que la perte $z$ de PaLM $10^{-4}\log^2(\sum_j e^{o_j})$ ; exercice :exref:`ex_practice-logit-drift`), le remède opérationnel standard :cite:`chowdhery2022palm,zhang2022opt` consiste à **revenir à un point de sauvegarde enregistré $\sim 100$ pas avant le pic et à sauter les $200\text{--}500$ mini-lots entourant le déclencheur**, ce qui impose de sauvegarder à intervalles réguliers les poids du modèle, les moments de l'optimiseur $(\mathbf{m}_t, \mathbf{v}_t)$, le compteur de pas du planificateur et le curseur du flux de données.

<!--en:d7a7e8d2-->
## Moyennage des poids (EMA)

<!--en:6ff92b20-->
À taux d'apprentissage constant ou non nul, les itérés stochastiques fluctuent continuellement autour de l'optimum à l'intérieur de la boule de bruit (:numref:`sec_sgd`), où un mode de courbure $\lambda_{\text{curv}}$ présente un temps d'autocorrélation d'environ $\sim 1/(\eta\lambda_{\text{curv}})$ pas. Maintenir une **moyenne mobile exponentielle (EMA)** $\bar{\mathbf{x}}_t$ des paramètres courants $\mathbf{x}_t$ avec un coefficient de décroissance $\alpha \in [0.99, 0.9999]$ :cite:`Polyak.Juditsky.1992`,

<!--en:c4f42261-->
effectue une moyenne sur une fenêtre glissante de $1/(1-\alpha)$ pas afin d'annuler les fluctuations de la boule de bruit au moment de l'évaluation, sans modifier la trajectoire courante d'entraînement.

<!--en:4696c73e-->
Nous comparons la SGD à taux constant ($\eta = 0.3$) avec et sans EMA des poids ($\alpha = 0.999$, fenêtre de $1{,}000$ pas $\approx 4.2$ époques, démarrée après l'époque $5$ pour éviter le retard initial) à une décroissance cosinus du taux d'apprentissage sur $15$ époques ($3{,}525$ pas) avec `FashionCNN`. Chargeons d'abord `FashionMNIST` ($b = 256$) et définissons la fonction auxiliaire d'exactitude de validation `test_acc` :

<!--en:6b98a3f9-->
Définissons ensuite la fonction auxiliaire de calendrier `warmup_cosine` ainsi qu'une EMA des poids :

<!--en:a5506f4b-->
`torch.optim.swa_utils.AveragedModel` de PyTorch maintient l'EMA, de sorte que seul le calendrier doit être défini ici.

<!--en:1e8688a2-->
`ema_of_weights` est une transformation optax qui conserve l'EMA dans l'état de l'optimiseur, et `averaged` clone le modèle avec ces poids.

<!--en:f6379990-->
La boucle d'entraînement `train_fashion` exécute la SGD ordinaire sous `schedule(t)` pendant `num_epochs=15` époques, en enregistrant à la fin de chaque époque l'exactitude sur le jeu de test mis de côté à la fois pour les poids courants et pour leur EMA (démarrée à l'époque `start=5`) :

<!--en:5b76685d-->
Nous exécutons `train_fashion` sur deux graines aléatoires pour un taux d'apprentissage constant ($\eta = 0.3$) comme pour une décroissance cosinus ($\eta: 0.3 \to 0$), en comparant l'amplitude des exactitudes courantes sur les cinq dernières époques à l'exactitude finale de l'EMA :

<!--en:5d7c9265-->
Tracer époque par époque les trajectoires d'exactitude de test pour la première graine permet de visualiser comment l'EMA à taux constant élimine les oscillations des poids courants dans la boule de bruit :

<!--en:abd3eb0a-->
À taux d'apprentissage constant, les poids courants oscillent dans une bande d'exactitude de test de quelques points de pourcentage sur les cinq dernières époques, et parfois bien davantage lorsqu'une époque se passe mal, tandis que leur EMA progresse régulièrement le long du haut de la bande jusqu'à environ $91\%$, égalant l'exactitude finale de l'exécution avec décroissance cosinus sans jamais abaisser le taux d'apprentissage. Ainsi, pendant le plateau constant d'un calendrier WSD, l'EMA des poids offre une approximation économique d'une branche de refroidissement (:numref:`subsec_scheduler-branching`) : elle ne coûte aucun pas supplémentaire. Elle ne la remplace toutefois pas entièrement. Sur les modèles de langage, moyenner le long du plateau ne récupère qu'une partie du gain du refroidissement, et non la totalité :cite:`Hagele.Bakouch.Kosson.ea.2024`.

<!--en:4458ad3a-->
## Une configuration complète de bout en bout

<!--en:a5efbb5a-->
Synthétisons maintenant l'ensemble du chapitre afin de configurer un entraînement de $3{,}000$ pas pour un modèle `TinyLM` non réglé à $4$ blocs, largeur $256$ et $4$ têtes ($3.3$ millions de paramètres). Le :numref:`tab_practice_recipes` résume les configurations d'optimiseur publiées pour quatre préentraînements de pointe, et le :numref:`tab_practice_symptoms` fournit un tableau de diagnostic associant les symptômes observés dans les journaux d'entraînement à leurs remèdes.

<!--en:d46501c2-->
:Configurations d'optimiseur publiées pour quatre préentraînements de grands modèles de langage.

<!--en:34906255-->
| Modèle | Optimiseur | $\beta_1, \beta_2$ | Taux max. et calendrier | Échauffement | Écrêtage $\theta$ | Décroissance $\lambda$ | Taille du lot |

<!--en:f972e312-->
| Llama 3 (405B) :cite:`Grattafiori.Dubey.Jauhri.ea.2024` | AdamW | – | $8{\times}10^{-5}$, cosinus vers $8{\times}10^{-7}$ | 8k pas | – | – | rampe 4M $\to$ 16M jetons |

<!--en:6db75bf6-->
| DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` | AdamW | 0,9 ; 0,95 | $2.2{\times}10^{-4}$, cosinus WSD vers $2.2{\times}10^{-5}$ | 2k pas | 1,0 | 0,1 | rampe 3072 $\to$ 15 360 séq. |

<!--en:00aefb2f-->
| OLMo 2 7B :cite:`OLMo.2025` | AdamW | 0,9 ; 0,95 | $3{\times}10^{-4}$, cosinus vers $3{\times}10^{-5}$ | 2k pas | 1,0 | 0,1 (sans plong.) | 1024 séq. |

<!--en:747ef2b9-->
| Kimi K2 :cite:`Kimi.Team.2025` | MuonClip | – | $2{\times}10^{-4}$, cosinus WSD vers $2{\times}10^{-5}$ | 500 pas | – | 0,1 | 67M jetons |

<!--en:0d0dc48b-->
:Diagnostic des défaillances d'optimisation à partir des métriques journalisées (perte, norme du gradient avant écrêtage, fraction écrêtée et taille de pas relative $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$).

<!--en:4e72506d-->
| Symptôme journalisé | Diagnostic | Remède principal |

<!--en:46cd5967-->
| La perte diverge dès les premiers pas avec explosion de la norme du gradient | Le pas dépasse la raideur locale initiale $2/L$ | Ajouter un échauffement linéaire ou un écrêtage par norme globale |

<!--en:8cb1edae-->
| La perte stagne haut sous Adam ; premières mises à jour relatives des poids $>10\%$ | Le pas à froid dégrade l'initialisation | Ajouter un échauffement linéaire ($1\%\text{--}5\%$ des pas) |

<!--en:485f3061-->
| La perte stagne haut sous Adam même après l'échauffement | Taux d'apprentissage maximal $\eta_0$ trop élevé | Réduire $\eta_0$ d'un facteur $2\text{--}3\times$ |

<!--en:9be8f6a7-->
| L'écrêtage s'active sur $>20\%\text{--}50\%$ des pas tout au long de l'entraînement | L'écrêtage agit comme un frein permanent | Abaisser $\eta_0$ avant d'ajuster $\theta$ |

<!--en:770325ae-->
| La perte plafonne tôt avec une forte variance d'un pas à l'autre | Boule de bruit stationnaire au rapport $\eta / b$ actuel | Faire décroître $\eta_t \to 0$, évaluer l'EMA des poids ou augmenter $b$ |

<!--en:0d0cd917-->
| La perte descend régulièrement à pente constante jusqu'au dernier pas | Déplacement cumulé $B_T$ sous-dimensionné | Augmenter le pic $\eta_0$ ou le nombre total de pas $T$ |

<!--en:e983568b-->
En suivant le :numref:`tab_practice_recipes`, nous configurons notre `TinyLM` à $3.3\text{M}$ de paramètres comme suit :

<!--en:3669c16f-->
1. **Taille du lot :** $b = 256$ séquences (seuil de saturation du débit matériel, comparable à l'échelle du bruit de gradient après échauffement $b_{\text{noise}} \sim 100\text{--}200$).

<!--en:7c87a104-->
2. **Optimiseur et garde-fous :** AdamW avec $(\beta_1, \beta_2) = (0.9, 0.95)$, une décroissance découplée des poids $\lambda = 0.1$ appliquée exclusivement aux matrices cachées 2D (:numref:`subsec_adamw-what-not-to-decay`), un écrêtage du gradient par norme globale à $\theta = 1.0$ et une EMA des poids à fenêtre courte ($\alpha = 0.995$).

<!--en:c44b9075-->
3. **Étalonnage du taux d'apprentissage maximal :** trois essais de $300$ pas (horizon de $10\%$) sur $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ identifient $\eta_0 = 3 \times 10^{-3}$ comme optimal (avec $<5\%$ de pas écrêtés, ce qui confirme que $\theta = 1.0$ agit purement comme garde-fou).

<!--en:7c368a3b-->
4. **Calendrier :** échauffement linéaire de $60$ pas ($2\%$ de $T = 3{,}000$) suivi d'une décroissance cosinus jusqu'à zéro, ce qui abaisse la perte de validation de $0.05\text{--}0.06$ nat sous la référence à taux constant (dispersion inter-graines $<0.01$ nat).

<!--en:aa305fa2-->
Nous définissons d'abord `tiny_lm(seed)` pour instancier le modèle `TinyLM` à $4$ blocs, largeur $256$ et $4$ têtes, ainsi que `sample_lm(b)` pour tirer des fenêtres d'entraînement aléatoires destinées à estimer l'échelle du bruit :

<!--en:46534a27-->
Le banc d'entraînement `train(seed, schedule, num_steps)` configure AdamW avec $(\beta_1, \beta_2) = (0.9, 0.95)$ et une décroissance des poids de $0.1$ restreinte aux matrices 2D hors plongements, l'encapsule dans l'écrêtage par norme globale (`max_norm=1.0`) et l'EMA des poids (`alpha=0.995`), puis renvoie les pertes, le modèle courant, le modèle EMA et le taux d'écrêtage :

<!--en:1ed556d6-->
Pour $b = 256$, nous mesurons `d2l.noise_scale` à l'initialisation, exécutons trois essais témoins de $300$ pas (horizon de $10\%$) sur $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ afin de sélectionner le taux d'apprentissage maximal `peak`, puis réestimons `noise_scale` après $300$ pas :

<!--en:b2f61dd7-->
Enfin, nous lançons l'entraînement complet de $3{,}000$ pas sur deux graines en comparant notre calendrier configuré (`warmup_cosine(peak, 60, 3000)`) et son EMA des poids à une référence à taux constant fixé à `peak` :

<!--en:30ac03ff-->
## Résumé

<!--en:9fcc0871-->
L'**écrêtage du gradient par norme globale** ($\mathbf{g} \leftarrow \min(1, \theta/\|\mathbf{g}\|_2)\mathbf{g}$) agit comme un **garde-fou** lorsqu'il se déclenche sur une faible fraction ($<5\%$) de pas précoces ou atypiques, empêchant l'explosion initiale sous la SGD et protégeant le tampon du second moment $\mathbf{v}_t$ d'AdamW contre les pics de gradient, tandis qu'un déclenchement continu signale que $\eta$ est trop élevé et que l'écrêtage est devenu un **frein**. La **moyenne mobile exponentielle (EMA)** des poids du modèle ($\bar{\mathbf{x}}_t = \alpha\bar{\mathbf{x}}_{t-1} + (1-\alpha)\mathbf{x}_t$) lisse les fluctuations stationnaires dans la boule de bruit sans altérer la trajectoire courante, égalant l'exactitude d'une décroissance cosinus complète lors d'exécutions à taux constant. Un entraînement fiable à grande échelle combine des tailles du lot saturant le matériel au voisinage de $b_{\text{noise}}$, AdamW avec $(\beta_1, \beta_2) = (0.9, 0.95)$ et une décroissance découplée des poids $\lambda = 0.1$ restreinte aux matrices de poids 2D, un écrêtage par norme globale à $\theta = 1.0$, un étalonnage à court horizon du taux maximal et un échauffement linéaire suivi d'un refroidissement cosinus ou WSD.

<!--en:2294243a-->
## Exercices

<!--en:235de320-->
1. [code] **Régimes d'écrêtage : garde-fou contre frein.** Balayez $\theta \in \{0.01, 0.1, 0.5, 1.0, 4.0, \infty\}$ à $\eta = 1.0$ avec `run` sur `TinyLM`, en relevant la perte finale et la fraction écrêtée, puis comparez l'écrêtage à son remplacement par un échauffement linéaire de $20$ ou de $100$ pas.
   :exlabel:`ex_practice-clipping-regimes`

<!--en:49367563-->
1. **Dérive des logits du softmax et perte $z$ de PaLM.** Pour des logits de sortie $\mathbf{o} \in \mathbb{R}^V$ et la fonction de partition $Z = \sum_{j=1}^V e^{o_j}$, montrez que le gradient de l'entropie croisée est de somme nulle ($\mathbf{1}^\top \nabla_{\mathbf{o}}\ell_{\text{CE}} = 0$), tandis que l'ajout de la pénalité auxiliaire $10^{-4}\log^2 Z$ :cite:`chowdhery2022palm` introduit un gradient de rappel $2 \times 10^{-4}(\log Z)\,\mathbf{p}$ qui ramène $\log Z$ vers $0$ sans modifier l'invariance par translation uniforme de $\mathbf{p} = \operatorname{softmax}(\mathbf{o})$.
   :exlabel:`ex_practice-logit-drift`

<!--en:d24be433-->
1. [code] **Fenêtre et instant de départ de l'EMA des poids.** Balayez le facteur de décroissance de l'EMA $\alpha \in \{0.9, 0.99, 0.999, 0.9999\}$ et l'époque de départ `start` $\in \{0, 5, 10\}$ dans `train_fashion` à $\eta = 0.3$ constant, en reliant les trajectoires d'exactitude à la fenêtre effective $1/(1-\alpha)$ exprimée en époques.
   :exlabel:`ex_practice-averaging-window`

<!--en:c5909aa5-->
1. [code] **Étude d'ablation de la configuration complète.** ● Sur le modèle `TinyLM` à $4$ blocs et largeur $256$ de `train`, exécutez des ablations sur deux graines testant : (a) une décroissance linéaire tardive WSD face à la décroissance cosinus, (b) la suppression de l'échauffement ou la suppression de l'écrêtage du gradient, (c) le décalage du taux maximal à $10^{-3}$ ou $10^{-2}$ et (d) l'évaluation de l'EMA des poids de la référence à taux constant pour $\alpha \in \{0.995, 0.999\}$.
   :exlabel:`ex_practice-worked-configuration`

<!--en:aafc6861-->
[Discussions](https://d2l.discourse.group/t/36767)

<!--en:3d62da30-->
Diagnostics et recettes pratiques d'optimisation<br>**écrêtage du gradient par norme globale · garde-fou contre frein · reprise après pic sous AdamW · EMA des poids · configuration de bout en bout**

<!--en:3fe1acab-->
::: {.slide title="Trois piliers d'un préentraînement en production"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:81ff8147-->
- **1. Garde-fous contre les instabilités transitoires :** l'écrêtage par norme globale ($\theta = 1.0$) empêche les explosions initiales à forte courbure sous la SGD et protège le second moment $\mathbf{v}_t$ d'AdamW contre les pics, combiné à $\beta_2 = 0.95$ et au retour sur point de sauvegarde.

<!--en:ce8b0df6-->
- **2. Lissage des itérés (EMA des poids) :** moyenner exponentiellement les poids courants annule les oscillations finales dans la boule de bruit sans faire décroître $\eta_t \to 0$.

<!--en:01eae6e3-->
- **3. Étalonnage témoin à court horizon :** étalonner le pic $\eta_0$ et $b_{\text{noise}}$ sur $10\%$ des pas ($300$ sur $3{,}000$) avant de lancer l'entraînement complet.

<!--en:c92723d8-->
::: {.slide title="Écrêtage du gradient par norme globale : plafonnement à direction préservée"}

<!--en:8f9cfca1-->
[Mécanique de l'écrêtage]{.kicker}

<!--en:096e6590-->
L'écrêtage du gradient par norme globale traite le gradient concaténé sur tous les paramètres comme un unique vecteur $\mathbf{g} \in \mathbb{R}^d$ et le remet à l'échelle dès que sa norme euclidienne $\|\mathbf{g}\|_2$ dépasse un seuil $\theta > 0$ :

<!--en:48e67730-->
- **Préservation des amplitudes relatives entre couches :** contrairement à l'écrêtage élément par élément (qui déforme la direction de chaque couche en un vecteur de signes), l'écrêtage par norme globale multiplie le gradient de chaque paramètre par le même scalaire $\theta / \|\mathbf{g}\|_2 < 1$.

<!--en:f618c7fc-->
- **Borne sur la longueur de pas de la SGD :** sous la SGD ordinaire, aucune mise à jour des paramètres ne peut dépasser la longueur euclidienne $\eta\theta$.

<!--en:f72a19f7-->
::: {.slide title="Tester deux hypothèses sur la divergence de la SGD à η = 1,0"}

<!--en:4bc3ab9a-->
[Expérience garde-fou contre frein]{.kicker}

<!--en:be0ef14f-->
- Pourquoi la SGD avec momentum ($\beta = 0.9$) sur `TinyLM` s'entraîne-t-elle à $\eta = 0.3$ mais diverge-t-elle en $20$ pas à $\eta = 1.0$ ?

<!--en:87fb9e83-->
- **Hypothèse A – Raideur initiale transitoire :** $\eta = 1.0$ n'est trop grand que durant les premiers pas ; l'écrêtage à $\theta = 1.0$ s'active sur les **quelques premières dizaines de pas**, puis redevient silencieux (**garde-fou**).

<!--en:62dc0546-->
- **Hypothèse B – Taux d'apprentissage globalement excessif :** $\eta$ dépasse $2/L$ partout ; l'écrêtage s'active à **presque chaque pas** ($>50\text{--}100\%$, **frein permanent**).

<!--en:ec703f37-->
::: {.slide title="L'écrêtage s'active sur < 2 % des pas et sauve η = 1,0"}

<!--en:10b5deac-->
[Diagnostics empiriques d'écrêtage sur TinyLM]{.kicker}

<!--en:3a478c34-->
- Exécuter $2{,}000$ pas sur $(\eta, \theta) \in \{(1.0, \infty), (1.0, 1.0), (0.3, \infty), (3.0, 1.0)\}$ avec deux graines confirme l'**hypothèse A** à $\eta = 1.0$ :
  - **À $\eta = 1.0, \theta = \infty$ :** diverge vers `inf` en $20$ pas.
  - **À $\eta = 1.0, \theta = 1.0$ (garde-fou) :** l'écrêtage ne s'active que sur **$14\text{--}17$ pas (tous avant le pas $30$)**, ne se déclenche plus sur les $1{,}970$ pas restants (médiane $\|\mathbf{g}_t\|_2 \approx 0.25$) et atteint **$1.61\text{--}1.63$ nats** (battant $\eta = 0.3$ sans écrêtage).
  - **À $\eta = 3.0, \theta = 1.0$ (frein) :** s'active à **chaque pas** jusqu'au dépassement de capacité ou à la stagnation au-dessus de $100$ nats.

<!--en:302a8528-->
::: {.slide title="Distinguer un garde-fou d'un frein dans les journaux d'entraînement"}

<!--en:9d552a1e-->
[Réglage du seuil d'écrêtage θ]{.kicker}

<!--en:9e916c15-->
- **Garde-fou sain ($\eta = 1.0, \theta = 1.0$) :**
  - S'active sur **$<2\%\text{--}5\%$ des pas** (régime transitoire initial ou pics rares) ; médiane stationnaire $\|\mathbf{g}_t\|_2 \approx 0.25 \approx \theta/4$.

<!--en:65914da3-->
- **Frein permanent ($\eta = 3.0, \theta = 1.0$) :**
  - S'active sur **$>50\%\text{--}100\%$ des pas**, transformant l'optimiseur en une descente normalisée à pas fixe.

<!--en:bcd57174-->
- **Règle d'ingénierie :** lorsque l'écrêtage s'active sur $>20\%\text{--}50\%$ des pas, **abaisser d'abord le taux d'apprentissage $\eta$** avant d'ajuster $\theta$.

<!--en:ea97656f-->
::: {.slide title="Pourquoi l'écrêtage sous AdamW protège le second moment v_t"}

<!--en:6f43d5c0-->
[Dynamique des pics sous AdamW]{.kicker}

<!--en:75cdb908-->
- **Le pas immédiat est déjà borné :** dans AdamW, un pic $g_t \gg \sqrt{v_{t-1}}$ apparaît à la fois dans $\mathbf{m}_t$ et dans $\sqrt{\mathbf{v}_t}$, bornant $|\Delta x_t| \approx \eta\frac{1-\beta_1}{\sqrt{1-\beta_2}} \le 3.16\eta$.

<!--en:8b30696d-->
- **L'écrêtage protège l'état du dénominateur $\mathbf{v}_t$ :**
  - Un pic non écrêté de $100\times$ injecte $(1-\beta_2)10^4$ dans $v_t$ : à $\beta_2 = 0.999$, $v_t$ bondit de $11\times$, réduisant les taux effectifs suivants à $30\%$ pendant **$2{,}300$ pas**.
  - Écrêter à $\theta = 4\times$ la norme médiane plafonne l'injection sous $2\%$, et **$\beta_2 = 0.95$** divise le temps de récupération par $20\times$ ($\sim 120$ pas).

<!--en:a3db385c-->
::: {.slide title="Reprise opérationnelle après pic et perte z du softmax"}

<!--en:661cfd78-->
[Survivre aux instabilités en cours d'entraînement]{.kicker}

<!--en:d77d8557-->
- **Origine des pics en cours d'exécution (PaLM, Chowdhery et al., 2022) :** déclenchés par la rencontre d'un état marginal des paramètres avec un lot de données atypique.

<!--en:837bfb9f-->
- **Protocole opérationnel de reprise :**
  1. **Revenir** à un point de sauvegarde situé $\sim 100$ pas avant le pic (en restaurant les poids, $\mathbf{m}_t, \mathbf{v}_t$ et le pas $t$).
  2. **Sauter** les $200\text{--}500$ mini-lots entourant le pic.

<!--en:d11d8b7f-->
- **Perte $z$ du softmax ($10^{-4}\log^2 Z$) :** ramène $\log Z \to 0$ grâce au gradient de rappel $2{\times}10^{-4}(\log Z)\mathbf{p}$ sans modifier $\mathbf{p}$.

<!--en:1fbb1496-->
::: {.slide title="Moyennage des poids (EMA) : lisser la boule de bruit"}

<!--en:adb5b7fb-->
[Moyennage d'itérés de Polyak-Ruppert]{.kicker}

<!--en:676ebd52-->
- Pour tout taux d'apprentissage non nul $\eta$, les poids courants $\mathbf{x}_t$ représentent un unique tirage aléatoire dans la boule de bruit stationnaire (§{sec_sgd}).

<!--en:044b8a13-->
- Maintenir une **moyenne mobile exponentielle (EMA)** $\bar{\mathbf{x}}_t$ des paramètres courants avec un facteur $\alpha \in [0.99, 0.9999]$ (Polyak et Juditsky, 1992) :
  $$\bar{\mathbf{x}}_t = \alpha\,\bar{\mathbf{x}}_{t-1} + (1 - \alpha)\,\mathbf{x}_t$$
  moyenne sur une fenêtre glissante de **$\tau_{\text{EMA}} = \frac{1}{1 - \alpha}$ pas** sans modifier la trajectoire courante d'entraînement.

<!--en:405079fa-->
- **Choix de $\alpha$ et du pas de départ :** $\tau_{\text{EMA}}$ doit dépasser le temps d'autocorrélation de la boule de bruit $\frac{1}{\eta\lambda_{\text{curv}}}$ (p. ex. $\alpha = 0.999 \implies 1{,}000$ pas), et le moyennage doit démarrer après la descente rapide initiale afin que les premiers poids à forte perte ne freinent pas la moyenne.

<!--en:6c9f392d-->
::: {.slide title="EMA des poids à taux constant face aux poids courants sur FashionCNN"}

<!--en:5d926074-->
[Éliminer les oscillations d'une époque à l'autre]{.kicker}

<!--en:683d83ae-->
- Entraînement de `FashionCNN` sur $15$ époques ($235$ pas/époque $= 3{,}525$ pas) avec la SGD ordinaire à taux d'apprentissage constant $\eta = 0.3$ :
  - **Poids courants (bleu) :** rebondissent dans la boule de bruit, oscillant sur une **bande d'exactitude de test de plusieurs points de pourcentage** sous $\approx 91\%$ lors des cinq dernières époques, avec parfois une chute ponctuelle plus marquée.
  - **EMA des poids ($\alpha = 0.999$, démarrée à l'époque 5, orange) :** monte régulièrement le long du haut de la bande jusqu'à **environ $91\%$ d'exactitude de test**, égalant la trajectoire complète à décroissance cosinus (vert).

<!--en:542af48b-->
::: {.slide title="L'EMA des poids égale la décroissance cosinus sans abaisser η"}

<!--en:dea8463b-->
[Comparaison quantitative sur deux graines]{.kicker}

<!--en:66fec9d0-->
- Comparaison de la SGD à taux constant ($\eta = 0.3$) et de la décroissance cosinus ($\eta: 0.3 \to 0$) sur deux graines avec `FashionCNN` :
  - **À taux d'apprentissage constant :** l'EMA améliore l'exactitude finale de test d'environ $0.5\text{--}2$ points de pourcentage par rapport au point de sauvegarde courant bruité, égalant l'exactitude de **$\approx 91\%$** d'une décroissance cosinus complète.
  - **Après décroissance cosinus jusqu'à zéro :** les poids courants se sont déjà stabilisés au centre de la boule de bruit ($\eta_T = 0$), de sorte qu'appliquer une EMA par-dessus une exécution complètement refroidie n'apporte rien (ou retarde de quelques dixièmes de point).

<!--en:7d3a7ff8-->
- **Quand utiliser l'EMA des poids :** pendant un entraînement à taux constant ou sur le plateau d'un calendrier WSD afin de disposer d'un modèle exploitable à tout instant sans attendre une branche de refroidissement (sur les modèles de langage, elle récupère une partie mais non la totalité du gain du refroidissement ; Hägele et al., 2024).

<!--en:a081d708-->
::: {.slide title="Recettes publiées de préentraînement à la frontière : les points d'accord"}

<!--en:e4fdd2d1-->
[Configurations industrielles de référence]{.kicker}

<!--en:0b1217c4-->
- **DeepSeek-V3 671B, OLMo 2 7B et Kimi K2 1T concordent partout où une valeur est publiée (Llama 3 (405B) ne précise pas $\beta$, $\theta$ ni $\lambda$) :**
  - **Moments :** $(\beta_1, \beta_2) = (0.9, 0.95)$ pour récupérer rapidement après un pic.
  - **Décroissance découplée des poids :** $\lambda = 0.1$ sur les matrices 2D uniquement (biais et normes 1D exemptés ; OLMo 2 exempte aussi les plongements).
  - **Écrêtage par norme globale :** $\theta = 1.0$.
  - **Calendrier et politique de lot :** $500\text{--}8{,}000$ pas d'échauffement + refroidissement cosinus ou WSD vers $0.01\text{--}0.1\eta_0$, associé à une montée progressive de la taille du lot sur plusieurs millions de jetons.

<!--en:50f2ec01-->
::: {.slide title="Guide de diagnostic : lire les signatures d'échec dans les journaux"}

<!--en:4046c42d-->
[De la télémétrie à l'action]{.kicker}

<!--en:40ae6857-->
- **Toujours journaliser 4 courbes :** perte, $\|\mathbf{g}_t\|_2$ avant écrêtage, indicateur d'écrêtage ($\|\mathbf{g}_t\|_2 > \theta$) et pas relatif $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$ :
  - **Explosion aux pas 1–20 / saut au pas 1 $>10\%$ :** ajouter un échauffement linéaire ($1\text{--}5\%$) et un écrêtage ($\theta = 1.0$).
  - **Stagnation haute après l'échauffement ou écrêtage $>20\%$ :** le pic $\eta_0$ est trop élevé $\to$ **réduire $\eta_0$ d'un facteur $2\text{--}3\times$**.
  - **Plateau avec fortes oscillations :** faire décroître $\eta_t \to 0$, utiliser l'EMA des poids ou augmenter $b$.
  - **Pente constante au pas $T$ :** budget insuffisant $B_T \to$ relever $\eta_0$ ou prolonger $T$.

<!--en:6ccd0c1c-->
::: {.slide title="Étude de cas : configurer un TinyLM de 3,3M de paramètres"}

<!--en:a43d38d8-->
[Assembler les 10 sections du chapitre]{.kicker}

<!--en:abde942d-->
Configuration d'un entraînement de $3{,}000$ pas pour un nouveau `TinyLM` à $4$ blocs, largeur $256$ et $4$ têtes ($3.3\text{M}$ de paramètres, $7\times$ plus grand que le modèle à $2$ blocs) sans répéter l'exécution complète de $3{,}000$ pas sur toute une grille :

<!--en:b9b8eaca-->
1. **Taille du lot ($b = 256$ séquences) :** choisie là où le débit du GPU sature et comparable à $b_{\text{noise}} \sim 100$ après échauffement.

<!--en:3d6fc6b5-->
2. **Optimiseur et garde-fous :** AdamW avec $(\beta_1, \beta_2) = (0.9, 0.95)$, décroissance découplée des poids $\lambda = 0.1$ sur les matrices 2D uniquement, écrêtage par norme globale $\theta = 1.0$ et EMA des poids ($\alpha = 0.995$).

<!--en:a90f6af5-->
3. **Étalonnage à court horizon du taux maximal (budget de $10\%$) :** balayer $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}\}$ sur $300$ pas.

<!--en:39bc6a07-->
4. **Calendrier :** échauffement linéaire de $60$ pas ($2\%$) + décroissance cosinus jusqu'à zéro.

<!--en:2c5be643-->
::: {.slide title="Étalonnage témoin sur 300 pas du taux maximal et de l'échelle de bruit"}

<!--en:d3df39b0-->
[Étalonnage à un horizon de 10 %]{.kicker}

<!--en:e567b1b3-->
- Avant de lancer l'exécution de $3{,}000$ pas, trois essais de $300$ pas ($900$ pas au total, soit $30\%$ d'un entraînement complet) sont menés sur $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}\}$ :
  - **$\eta = 10^{-3}$ :** lent ($\approx 1.88$ nat, $2\text{--}3\%$ écrêtés).
  - **$\eta = 3 \times 10^{-3}$ :** **optimal ($\approx 1.75$ nat, $3\%$ de pas écrêtés, garde-fou sain)**.
  - **$\eta = 10^{-2}$ :** stagne à $\approx 2.5$ nats ($6\%$ écrêtés).

<!--en:f770ecc5-->
- **Vérification de l'échelle du bruit :** $b_{\text{noise}}$ passe de $\approx 2$ séquences au pas 0 à $\sim 150$ séquences au pas 300, confirmant que $b = 256$ se situe près du coude de taille du lot critique.

<!--en:f849cf79-->
::: {.slide title="Vérification complète sur 3000 pas et plusieurs graines"}

<!--en:08781ffc-->
[Recette configurée face à la référence à taux constant]{.kicker}

<!--en:f17a0e1d-->
- Exécution du calendrier complet échauffement + cosinus sur $3{,}000$ pas au taux maximal étalonné $\eta_0 = 3 \times 10^{-3}$ sur deux graines indépendantes :
  - **Recette configurée :** atteint **$\approx 1.25$ nat en validation**, battant la référence à taux constant ($\approx 1.30$) de **$0.05\text{--}0.06$ nat** (plusieurs fois la dispersion inter-graines $<0.01$ nat).
  - **Vérification du garde-fou :** l'écrêtage ne s'active que sur **$0.5\text{--}0.6\%$ des pas** ($\sim 15\text{--}18$ pas sur $3{,}000$).
  - **EMA après décroissance :** égale les poids courants à $0.001$ nat près car la décroissance cosinus a déjà ramené $\eta_T \to 0$.

<!--en:17efe40a-->
::: {.slide title="Vérification des acquis : écrêtage, reprise après pic et EMA des poids"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:a2e0fcc8-->
Diagnostiquer et résoudre chaque scénario pratique d'entraînement :

<!--en:16a1e25d-->
1. **Diagnostiquer un entraînement AdamW bloqué :** sur le `TinyLM` à $3.3\text{M}$ de paramètres à $\eta = 10^{-2}$ avec écrêtage à $\theta = 1.0$, la perte stagne vers $2.5$ nats et l'écrêtage s'active sur $6\%$ des pas, deux fois plus souvent qu'aux taux plus faibles. Un collègue propose d'abaisser le seuil d'écrêtage à $\theta = 0.2$ pour raccourcir les pas. Cela débloquera-t-il l'entraînement ?

<!--en:83fc1f30-->
2. **Temps de récupération du second moment d'AdamW :** supposons qu'un pic de gradient non écrêté d'amplitude $100\times$ la normale frappe AdamW et multiplie $v_t$ par $1 + (1-\beta_2)10^4$. Combien de pas faut-il pour que cette contribution excédentaire dans $v_t$ décroisse d'un facteur $e^{-3} \approx 5\%$ sous $\beta_2 = 0.999$ par rapport à $\beta_2 = 0.95$ ?

<!--en:19c807f0-->
3. **Quand l'EMA des poids n'apporte-t-elle aucun gain ?** Dans le tableau final de vérification sur $3{,}000$ pas, pourquoi les poids courants de l'exécution configurée et leur EMA ont-ils obtenu la même perte de validation à $0.001$ nat près ?

<!--en:71dd5bec-->
::: {.slide title="Vérification des acquis : écrêtage, reprise après pic et EMA des poids (réponses)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:54002266-->
1. **Non.** Comme AdamW divise $\hat{\mathbf{m}}_t$ par $\sqrt{\hat{\mathbf{v}}_t}$, remettre $\mathbf{g}_t$ à l'échelle avec un seuil global plus strict $\theta = 0.2$ remet à l'échelle le numérateur comme le dénominateur et laisse inchangée la longueur de pas stationnaire par coordonnée $\approx \eta$. Il faut **abaisser le taux d'apprentissage $\eta$** (p. ex. à $3 \times 10^{-3}$).

<!--en:983b6fdf-->
2. Une décroissance d'un facteur $e^{-3}$ prend $3\,\tau_2 = \frac{3}{1 - \beta_2}$ pas : **$3{,}000$ pas pour $\beta_2 = 0.999$** contre seulement **$60$ pas pour $\beta_2 = 0.95$** (récupération $50\times$ plus rapide).

<!--en:4be3e303-->
3. Parce que l'exécution configurée s'est terminée par une **décroissance cosinus jusqu'à $\eta_T = 0$**, la boule de bruit s'était déjà contractée à zéro lors des derniers pas ; l'EMA des poids excelle lors de l'évaluation de **points de sauvegarde non refroidis à taux constant ou sur plateau WSD**.

<!--en:61e3245e-->
::: {.slide title="Résumé : diagnostics et recettes pratiques d'optimisation"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:7918086e-->
| Pilier opérationnel | Règle mathématique / mécanisme | Cible de télémétrie saine | Rôle en production |

<!--en:b68fc8b2-->
| **Écrêtage par norme globale** | $\mathbf{g} \leftarrow \min\!\left(1, \frac{\theta}{\|\mathbf{g}\|_2}\right)\mathbf{g}$ ($\theta = 1.0$) | S'active sur $<2\%\text{--}5\%$ des pas (garde-fou) ; si $>20\%$, abaisser $\eta$ | Plafonne les premiers pas de SGD ; protège $\mathbf{v}_t$ d'AdamW contre les pics |

<!--en:671d0021-->
| **$\beta_2 = 0.95$ et retour arrière** | $\tau_2 = \frac{1}{1-\beta_2} = 20$ pas (contre $1{,}000$ à $0.999$) | Revenir $\sim 100$ pas en arrière et sauter $200\text{--}500$ lots lors d'un pic | Empêche un pic isolé de paralyser $\sqrt{\hat{\mathbf{v}}_t}$ pendant $2{,}300$ pas |

<!--en:e3fe1f97-->
| **Moyennage des poids (EMA)** | $\bar{\mathbf{x}}_t = \alpha\bar{\mathbf{x}}_{t-1} + (1-\alpha)\mathbf{x}_t$ ($\alpha \in [0.995, 0.9999]$) | Fenêtre $\frac{1}{1-\alpha} > \frac{1}{\eta\lambda_{\text{curv}}}$ ; démarrer après la descente initiale | Égale l'exactitude à décroissance cosinus sur les trajectoires à taux constant |

<!--en:298f512f-->
| **Étalonnage sur essai court** | Balayer $\eta_0$ sur un horizon de $10\%$ ($300$ pas sur $3{,}000$) | Choisir $\eta_0$ un facteur $3\times$ sous le seuil de blocage ; vérifier $b_{\text{noise}}$ | Étalonne le taux maximal pour $30\%$ du coût d'un seul entraînement complet |

<!--en:c2525580-->
| **Recette moderne par défaut** | AdamW $(0.9, 0.95)$, $\lambda = 0.1$ sur matrices seules, écrêtage $1.0$ | Échauffement linéaire $1\text{--}5\%$ + décroissance cosinus ou WSD vers $\le 0.1\eta_0$ | Référence fiable pour les transformeurs et les réseaux profonds modernes |
