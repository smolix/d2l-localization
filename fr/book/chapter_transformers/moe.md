<!--en:34366326-->
# Mélange d'experts (MoE)

<!--en:24e56bf8-->
Dans un transformeur dense (:numref:`sec_scaling-laws`), chaque jeton mobilise chaque paramètre : doubler la capacité du modèle $N \approx 12 L d^2$ double le coût d'entraînement ($6 N$ FLOP/jeton) ainsi que le calcul d'inférence ($2 N$ FLOP/jeton). Pouvons-nous accroître la capacité en paramètres stockés $N_{\textrm{total}}$ d'un modèle sans augmenter le nombre de paramètres actifs $N_{\textrm{active}}$ exécutés par jeton ?

<!--en:bd9da652-->
Rappelons d'après la :numref:`sec_transformer-block` que le réseau à propagation avant détient les deux tiers des paramètres d'un bloc dense ($8 d^2$ sur $12 d^2$) et agit **position par position** sur chaque vecteur de jeton $\mathbf{x} \in \mathbb{R}^d$ indépendamment. Une couche à **mélange parcimonieux d'experts** (sparse mixture of experts, **MoE**) :cite:`Jacobs.Jordan.Nowlan.ea.1991,Shazeer.Mirhoseini.Maziarz.ea.2017,Lepikhin.Lee.Xu.ea.2021,fedus2022switch` tire parti de cette indépendance (:numref:`fig_moe-layer`) : elle remplace le FFN unique du bloc par une banque de $E$ **experts** FFN parallèles $\{\textrm{FFN}_1, \dots, \textrm{FFN}_E\}$ et utilise un **routeur** linéaire léger $\mathbf{W}_r \in \mathbb{R}^{d \times E}$ pour aiguiller chaque jeton $\mathbf{x}$ vers ses seuls top-$k$ experts ($1 \le k \ll E$).

<!--en:248a3558-->
## Calcul conditionnel : paramètres stockés et paramètres actifs

<!--en:aa179bba-->
Dans un transformeur MoE à $L$ couches où chaque bloc comporte $P_{\textrm{attn}}$ paramètres d'attention, $E$ experts SwiGLU routés de largeur intermédiaire $w$ ($P_{\textrm{exp}} = 3 d w$ paramètres par expert) et $E_{\textrm{shared}}$ experts partagés toujours actifs :cite:`Dai.Deng.Zhao.ea.2024`, l'ensemble des $E + E_{\textrm{shared}}$ experts doit être stocké en mémoire ($N_{\textrm{total}}$), mais chaque jeton n'exécute que $k + E_{\textrm{shared}}$ experts ($N_{\textrm{active}}$) :

<!--en:85cc1f35-->
Remarquez comment $N_{\textrm{total}}$ et $N_{\textrm{active}}$ gouvernent des ressources système distinctes :

<!--en:da877742-->
- **Les FLOP par jeton (entraînement et préremplissage)** croissent avec **$N_{\textrm{active}}$** ($C_{\textrm{train}} \approx 6 N_{\textrm{active}} D$).

<!--en:ba734586-->
- **La capacité VRAM** croît avec **$N_{\textrm{total}}$**, car l'ensemble des $E$ experts doit résider dans la mémoire de l'accélérateur.

<!--en:df01466a-->
- **La bande passante en décodage par lots :** pour une taille du lot $B = 1$, un jeton ne lit que $k$ experts depuis la HBM ($N_{\textrm{active}}$ octets de poids). Sur un lot de $B$ jetons, toutefois, différents jetons activent différents experts : dès que $B \gg E / k$, presque tous les $E$ experts sont sollicités par au moins un jeton du lot, de sorte que chaque pas de décodage lit depuis la HBM près de **$N_{\textrm{total}}$** octets de poids tout en n'effectuant que $2 B N_{\textrm{active}}$ FLOP.

<!--en:eb75457c-->
## Une couche à mélange d'experts

<!--en:3e736b30-->
### Routage Top-$k$

<!--en:6534e9aa-->
Pour chaque jeton $\mathbf{x} \in \mathbb{R}^d$, le routeur calcule les probabilités $\mathbf{p}(\mathbf{x}) = \textrm{softmax}(\mathbf{x}\mathbf{W}_r) \in \Delta^{E-1}$, sélectionne le sous-ensemble $T(\mathbf{x}) \subset \{1, \dots, E\}$ des $k$ experts de plus haut score, conserve leurs probabilités brutes comme poids de pondération $g_e(\mathbf{x}) = p_e(\mathbf{x})$ (les renormaliser sur $T(\mathbf{x})$ priverait un routeur top-1 de tout gradient ; voir l'exercice :exref:`ex_moe-router-gradient`) et forme la somme pondérée :

<!--en:2c19b664-->
![Une couche à mélange d'experts comportant huit experts, dont deux sont actifs par jeton. Le routeur attribue un score à chaque expert. Les deux experts les plus probables s'exécutent, puis leurs sorties sont pondérées par leurs probabilités et additionnées. Les six autres experts sont stockés mais n'effectuent aucun calcul pour ce jeton.](../img/mdl-transformers-moe.svg)

<!--en:5ed65233-->
### Aiguillage des jetons vers des tampons d'experts à capacité fixe

<!--en:307a0d85-->
En entraînement compilé ou distribué, chaque expert $e \in \{1, \dots, E\}$ préalloue un tampon fixe de capacité $S = \lceil \gamma \cdot n k / E \rceil$ emplacements pour un lot de $n$ jetons, où $n k / E$ représente la charge parfaitement équilibrée par expert et $\gamma \ge 1$ le **facteur de capacité** ($\gamma = E$ désactive tout abandon en fixant $S = n k$). Si plus de $S$ affectations jeton-expert ciblent l'expert $e$, les affectations excédentaires sont **abandonnées** (contribuant pour zéro à l':eqref:`eq_moe-layer`, de sorte que ces jetons traversent simplement la connexion résiduelle du bloc englobant). La :numref:`fig_mdl-transformers-moe-capacity` suit six jetons au fil de cet aiguillage.

<!--en:2f9ece0f-->
![Aiguillage de six jetons vers quatre experts, à raison de top-2 chacun, avec un facteur de capacité $\gamma = 1.25$, soit $S = 4$ emplacements par expert. Les affectations s'empilent par expert selon l'ordre des jetons. Les cinquième et sixième affectations vers l'expert 1 dépassent ses $S$ emplacements et sont abandonnées, si bien que les jetons 5 et 6 ne reçoivent que leur second expert. Un jeton dont toutes les affectations sont abandonnées ne conserve que sa branche résiduelle.](../img/mdl-transformers-moe-capacity.svg)

<!--en:95562f67-->
`MoELayer` implémente le routeur, l'aiguillage dans des tampons de $S$ emplacements ainsi que la règle d'abandon :

<!--en:1c2d7f25-->
Deux petits utilitaires, `moe_layers(model)` et `active_params(model)`, rassemblent tous les sous-modules `MoELayer` d'un réseau et dénombrent les paramètres qui participent à la passe avant d'un seul jeton ($k / E$ de la banque d'experts plus tous les paramètres partagés) :

<!--en:d1b18641-->
Comme `d2l.TransformerBlock` (:numref:`sec_transformer-block`) accepte un point d'ancrage `ffn_factory`, remplacer le FFN dense par une couche `MoELayer` Top-2 à 8 experts ne requiert que le passage d'une simple fonction lambda :

<!--en:25f1d284-->
## Effondrement du routage et équilibrage de charge

<!--en:b9e50d4b-->
### Charge inégale et rétroaction amplificatrice

<!--en:93613a2b-->
Dès l'initialisation, des poids aléatoires de routeur envoient davantage de jetons vers certains experts que vers d'autres. Au cours d'un entraînement dépourvu de mécanisme d'équilibrage de charge, une **boucle de rétroaction positive** amplifie cette asymétrie jusqu'à un **effondrement du routage** (routing collapse) :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017` : les experts qui reçoivent plus de jetons au pas 1 bénéficient de mises à jour de gradient plus importantes, abaissent plus vite la perte de modélisation du langage au pas 2 et se voient récompensés par $\nabla_{\mathbf{W}_r}\mathcal{L}$ sous forme de logits de routage plus élevés au pas 3. En l'absence de garde-fou, cette boucle peut aboutir à une poignée d'experts accaparant l'essentiel des emplacements top-$k$, tandis que les autres reçoivent trop peu de jetons pour apprendre quoi que ce soit.

<!--en:d4a80d0c-->
### Deux solutions : perte auxiliaire d'équilibrage face au contrôleur de biais sans perte

<!--en:7c05ef14-->
1. **Perte auxiliaire d'équilibrage de charge de Switch** :cite:`fedus2022switch` : soit $f_e = \frac{1}{n k} \sum_{t=1}^n \mathbb{I}[e \in T(\mathbf{x}_t)]$ la fraction empirique des emplacements routés envoyés vers l'expert $e$ dans un lot de $n$ jetons, et soit $\bar{p}_e = \frac{1}{n}\sum_{t=1}^n p_e(\mathbf{x}_t)$ la probabilité moyenne attribuée par le routeur à l'expert $e$. L'ajout de $\alpha \mathcal{L}_{\textrm{aux}}$ à la perte d'entraînement, où

   $$
   \mathcal{L}_{\textrm{aux}} \;=\; E \sum_{e=1}^{E} f_e \, \bar{p}_e,
   $$
   :eqlabel:`eq_moe-aux`

   pénalise une forte probabilité $\bar{p}_e$ sur les experts très chargés ($f_e$ élevé) et atteint son minimum $\mathcal{L}_{\textrm{aux}} = 1$ lorsque $f_e = 1/E$ pour tout $e$.

<!--en:847f4a3b-->
2. **Contrôle dynamique sans perte par biais de routeur** (:citet:`Wang.Gao.Zeng.ea.2024`, utilisé dans DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024`) : comme $\nabla \mathcal{L}_{\textrm{aux}}$ pousse les représentations de jetons vers un routage uniforme même lorsqu'une spécialisation abaisserait la perte de modélisation du langage, cette méthode équilibre la charge sans gradient auxiliaire (DeepSeek-V3 ne conserve à côté qu'une très faible perte d'équilibrage par séquence). Chaque expert maintient à la place un biais de sélection non différentiable $b_e$ ajouté *uniquement* à l'intérieur de la sélection top-$k$ ($T(\mathbf{x}) = \textrm{argtop}_k(\mathbf{p}(\mathbf{x}) + \mathbf{b})$, laissant sans biais les poids de pondération $g_e(\mathbf{x})$), mis à jour après chaque pas par un contrôleur par le signe de pas $\eta_b$ :

   $$
   b_e \;\leftarrow\; b_e \;+\; \eta_b \, \textrm{sign}\!\left(\frac{1}{E} - f_e\right).
   $$
   :eqlabel:`eq_moe-bias`

<!--en:26e114bc-->
### Comparaison des méthodes d'équilibrage de charge

<!--en:3f0fa347-->
Nous ajoutons `balance(rate)` à `MoELayer` et comparons cinq configurations sur un `GPT` à 2 blocs au niveau de l'octet ($E = 8, k = 1$, chaque expert étant un FFN de pleine largeur de sorte que 1 seul expert actif équivaut à 1 FFN dense) pendant 800 pas sur WikiText-103 : (1) à l'initialisation, (2) sans équilibrage, (3) un témoin à **routeur figé** (testant si l'effondrement nécessite une rétroaction entre routeur et experts), (4) la perte auxiliaire Switch ($\alpha = 0.01$) et (5) le contrôle par biais sans perte ($\eta_b = 10^{-2}$) :

<!--en:3c250a3e-->
Pour examiner l'équilibre du routage sur le jeu de validation, `evaluate_moe` relève l'entropie croisée de validation, les parts de jetons par expert triées ainsi que la proportion d'affectations abandonnées, tandis que `measure` compare la perte de validation au facteur de capacité configuré à celle obtenue avec un tampon non tronqué ($S = n k$, zéro abandon) :

<!--en:f152b65b-->
Nous chargeons ensuite `WikiText103` et définissons `small_gpt`, un `GPT` à 2 blocs au niveau de l'octet de largeur $d = 128$ qui emploie un FFN dense lorsque `capacity_factor=None` et une couche `MoELayer` Top-1 à 8 experts sinon, ainsi que `freeze_router` pour notre branche témoin à routeur figé :

<!--en:7a6ad75b-->
La fonction pilote `balancing_run` entraîne un nouveau `small_gpt` avec un facteur de capacité $\gamma = 1.25$ pendant `num_steps=800` selon le régime d'équilibrage choisi et renvoie le récapitulatif `measure` :

<!--en:43f73fe0-->
L'exécution de deux graines indépendantes pour chacune des cinq branches d'équilibrage récapitule leurs pertes de validation (avec et sans abandons de tampon), la charge maximale d'un expert et les taux d'abandon :

<!--en:faf6c013-->
Le tracé des parts de jetons par expert classées par rang et moyennées sur les deux couches MoE face à la droite horizontale uniforme $1/8 = 12.5\%$ illustre comment les deux mécanismes d'équilibrage préviennent l'effondrement du routage :

<!--en:178bd4bc-->
Sans équilibrage (`no balancing`), les 3 experts les plus sollicités captent environ $70\%$ de tous les jetons routés tandis que le moins actif n'en reçoit quasiment aucun, et pour un facteur de capacité $\gamma = 1.25$ un quart à un tiers de toutes les affectations sont abandonnées. Figer le routeur (`frozen router`) aboutit à un déséquilibre un peu moindre, mais le modèle fraîchement initialisé (`initialization`) est déjà presque aussi asymétrique que le modèle non équilibré : à cette échelle, une grande part du déséquilibre provient donc des entrées elles-mêmes plutôt que de la rétroaction entre l'apprentissage des experts et la mise à jour du routeur, et deux exécutions par ligne ne suffisent pas à dissocier les deux effets (exercice :exref:`ex_moe-feedback`). Tant la perte auxiliaire de Switch que le contrôleur de biais sans perte maintiennent chaque expert au voisinage de la part idéale $1/E = 12.5\%$ (le plus chargé restant sous le double de cette valeur, avec tout au plus quelques pour cent d'abandons pour $\gamma = 1.25$).

<!--en:d9f18bcb-->
## Modèles de langage à mélange d'experts

<!--en:dc45bb73-->
### GPT MoE face au GPT dense à paramètres actifs égaux

<!--en:a5bbc824-->
La comparaison de notre GPT MoE Top-1 équilibré à 8 experts ($N_{\textrm{active}} = 0.43\textrm{M}$, $N_{\textrm{total}} = 2.26\textrm{M}$) avec un GPT dense possédant **exactement le même nombre de paramètres actifs et de FLOP par jeton** ($N_{\textrm{active}} = N_{\textrm{total}} = 0.43\textrm{M}$) sur 6000 pas d'entraînement sur WikiText-103 met en évidence l'avantage IsoFLOP d'une capacité conditionnelle parcimonieuse :

<!--en:7cad27bf-->
L'entraînement de deux exécutions indépendantes des deux modèles pendant $6{,}000$ pas avec la perte auxiliaire Switch ($\alpha = 0.01$) et l'évaluation de la perte de validation tous les $250$ pas permettent de repérer le moment où le modèle parcimonieux dépasse la référence dense :

<!--en:cfcab959-->
Le modèle MoE démarre derrière le modèle dense, le dépasse au cours des 2000 premiers pas et termine environ 0,05 nat plus bas en entropie croisée de validation pour le même coût en FLOP par jeton.

<!--en:44ce90f9-->
### Experts à grain fin et experts partagés dans les modèles publiés

<!--en:8ddbd8ab-->
Les familles récentes de modèles MoE de pointe (:numref:`tab_moe-experts`) affinent de deux manières la recette à gros grain Top-2 à 8 experts de Mixtral 8x7B (:numref:`fig_moe-fine-grained`) :

<!--en:0bb64234-->
1. **Segmentation des experts à grain fin :** scinder chacun des $E$ experts de pleine largeur en $m$ experts de largeur $w / m$ et router chaque jeton vers $m k$ des $m E$ experts laisse inchangés les nombres de paramètres stockés et actifs tout en élargissant considérablement le nombre de combinaisons distinctes d'experts actifs, par exemple de $\binom{16}{2} = 120$ à $\binom{64}{8} \approx 4.4 \times 10^9$ pour $m = 4$. Les modèles publiés vont encore plus loin, avec $128$ à $256$ experts dont $4$ à $8$ sont actifs, ce qui abaisse également la fraction active.

<!--en:173fe92a-->
2. **Experts partagés** :cite:`Dai.Deng.Zhao.ea.2024` : dédier $E_{\textrm{shared}} \ge 1$ experts étroits qui s'exécutent sur *chaque* jeton sans routage permet à ces experts partagés d'absorber les transformations grammaticales et de mise en forme courantes afin que les experts routés puissent se spécialiser sans redondance.

<!--en:af320cbc-->
![Trois façons d'allouer le même budget de paramètres d'experts. Chaque case représente un expert, de largeur proportionnelle à sa taille, et les experts mis en évidence sont ceux sélectionnés pour un jeton. En haut : 16 experts, dont un jeton utilise 2. Au milieu : le même nombre de paramètres répartis en 64 experts d'un quart de largeur, dont un jeton utilise 8. En bas : l'un des experts étroits devient un expert partagé sollicité par chaque jeton, et chaque jeton sélectionne 7 des 63 autres. Les trois lignes stockent et utilisent le même nombre de paramètres par jeton.](../img/mdl-transformers-moe-fine.svg)

<!--en:1192adf1-->
:Configurations d'experts routés de modèles de langage MoE publiés.

<!--en:09647520-->
| Modèle | Experts par couche ($E$) | $k$ actifs | Largeur d'expert / $d$ | Expert partagé | Paramètres stockés / actifs |

<!--en:8775ba36-->
| Mixtral 8x7B :cite:`Jiang.Sablayrolles.Roux.ea.2024` | 8 | 2 | 3,5 | aucun | 46,7B / 12,9B = 3,6 |

<!--en:45fd708e-->
| DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` | 256 | 8 | 0,29 | 1 | 671B / 37B = 18 |

<!--en:a43da2b6-->
| Qwen3-235B :cite:`Yang.Li.Yang.ea.2025` | 128 | 8 | 0,38 | aucun | 235B / 22B = 11 |

<!--en:477bf832-->
| gpt-oss-120b :cite:`OpenAI.2025` | 128 | 4 | 1,0 | aucun | 117B / 5,1B = 23 |

<!--en:30ac03ff-->
## Résumé

<!--en:e431bc08-->
Les couches à **mélange d'experts (MoE)** (:eqref:`eq_moe-layer`) remplacent un FFN dense par $E$ FFN experts routés et n'activent que les $k \ll E$ meilleurs experts par jeton, découplant ainsi les **paramètres stockés $N_{\textrm{total}}$** (capacité mémoire) des **paramètres actifs $N_{\textrm{active}}$** (FLOP par jeton). Sans équilibrage de charge, l'utilisation des experts est fortement déséquilibrée : une grande part de cette asymétrie existe dès l'initialisation, et la rétroaction positive entre routeur et experts peut l'amplifier jusqu'à l'**effondrement du routage**, tandis que la **perte auxiliaire Switch** $\mathcal{L}_{\textrm{aux}} = E \sum_e f_e \bar{p}_e$ (:eqref:`eq_moe-aux`) comme les **biais dynamiques de routeur sans perte** $b_e \leftarrow b_e + \eta_b \textrm{sign}(1/E - f_e)$ (:eqref:`eq_moe-bias`) maintiennent la charge de chaque expert près de $1/E$. À nombre égal de paramètres actifs et de FLOP d'entraînement, un modèle de langage MoE équilibré atteint une entropie croisée de validation plus faible qu'un GPT dense. Les architectures MoE récentes à poids ouverts (:numref:`tab_moe-experts`) segmentent en outre les experts en banques **à grain fin** ($E \in [128, 256], k \in [4, 8]$) afin d'élargir la spécialisation combinatoire, souvent aux côtés d'un **expert partagé** toujours actif (:numref:`fig_moe-fine-grained`).

<!--en:2294243a-->
## Exercices

<!--en:db75659d-->
1. **Gradient du routeur sous renormalisation pour $k = 1$ face à $k > 1$.** De nombreuses couches MoE renormalisent les probabilités sélectionnées par leur somme : $g_e(\mathbf{x}) = p_e(\mathbf{x}) / \sum_{j \in T(\mathbf{x})} p_j(\mathbf{x})$.
   1. Montrez que si vous appliquez cette même renormalisation lorsque $k = 1$, alors $g_{e^*}(\mathbf{x}) = p_e(\mathbf{x}) / p_e(\mathbf{x}) \equiv 1$ est constante, de sorte que $\partial \textrm{MoE}(\mathbf{x}) / \partial \mathbf{W}_r = \mathbf{0}$ et que le routeur ne reçoit jamais de gradient issu de la perte de la tâche.
   2. Vérifiez dans le code que la classe `MoELayer` évite cet écueil en pondérant chaque expert sélectionné par sa probabilité brute (de sorte que $g_{e^*}(\mathbf{x}) = p_{e^*}(\mathbf{x})$, comme dans Switch Transformer :cite:`fedus2022switch`).
   :exlabel:`ex_moe-router-gradient`

<!--en:e3657d89-->
2. **Minimum et gradient de la perte auxiliaire Switch.** Considérez $\mathcal{L}_{\textrm{aux}} = E \sum_{e=1}^E f_e \bar{p}_e$ (:eqref:`eq_moe-aux`), où $f_e$ est traité comme une constante sans gradient et $\sum_e \bar{p}_e = 1$.
   1. Calculez $\partial \mathcal{L}_{\textrm{aux}} / \partial s_{t,e}$ par rapport au logit de routeur $s_{t,e} = (\mathbf{x}_t \mathbf{W}_r)_e$ du jeton $t$, et montrez que cette dérivée s'annule si et seulement si toutes les charges empiriques sont égales ($f_1 = \dots = f_E = 1/E$).
   2. Démontrez à l'aide de l'inégalité de Cauchy-Schwarz que lorsque $\bar{p}_e = f_e$, on a $\mathcal{L}_{\textrm{aux}} \ge 1$ avec cas d'égalité si et seulement si $f_e = 1/E$, et déterminez sa valeur maximale $E$ en cas d'effondrement complet sur un seul expert ($f_1 = \bar{p}_1 = 1$).

<!--en:318fbb8d-->
3. **Dissocier la rétroaction positive de l'asymétrie de la distribution d'entrée.** Dans `balancing_run`, comparez la branche `frozen router` à `no balancing` aux pas $100, 200, 400, 800$. En partant de la part de l'expert principal du modèle fraîchement initialisé (déjà proche d'un tiers dans le modèle au niveau de l'octet), la part de l'expert principal avec routeur entraînable s'en écarte-t-elle davantage qu'avec un routeur figé, sur un nombre suffisant de graines pour trancher, et que se passe-t-il si vous initialisez à zéro toutes les projections de sortie `W_2` des experts afin que tous les experts produisent des sorties identiques lors des premiers pas ?
   :exlabel:`ex_moe-feedback`

<!--en:e5a146b3-->
4. **Dynamique du pas du contrôleur de biais sans perte.** Exécutez `balancing_run` avec `bias_rate` $\eta_b \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$ et tracez la part de l'expert le plus sollicité ainsi que la perte de validation au fil des pas d'entraînement. Pourquoi un pas de contrôleur excessif ($\eta_b = 10^{-1}$) fait-il osciller les charges des experts d'un pas au suivant ?
   :exlabel:`ex_moe-bias-controller`

<!--en:41fd2669-->
5. **Surapprentissage des MoE en régime de très peu de données.** Reprenez la comparaison sur 6000 pas entre `dense` et `MoE` (:numref:`subsec_moe-gpt`), mais restreignez `data.train` à ses seuls $65{,}536$ premiers octets ($64\textrm{ KB}$) afin que les modèles repassent des centaines de fois sur le même texte. Tracez la perte d'entraînement et la perte de validation pour `dense` et `MoE` : pourquoi le modèle MoE de $2.26\textrm{M}$ de paramètres mémorise-t-il ce petit corpus beaucoup plus vite et entre-t-il en surapprentissage plus tôt que le modèle dense de $0.43\textrm{M}$ de paramètres alors même que tous deux exécutent exactement le même nombre de FLOP par jeton ?
   :exlabel:`ex_moe-data-regime`

<!--en:6fc416a1-->
6. **Experts partagés et granularité fine à budget fixé.** Implémentez une couche `SharedMoELayer` exécutant 1 expert partagé toujours actif de largeur $w$ ainsi que le Top-$k$ parmi $E$ experts routés de largeur $w$, puis comparez trois configurations de FFN dans `small_gpt` à largeur totale d'experts stockée et active identique ($16 \times 170$ stockée, $2 \times 170$ active par bloc) : (a) gros grain $E = 8, k = 1, w = 340$, (b) grain intermédiaire $E = 16, k = 2, w = 170$ et (c) grain fin + partagé $E_{\textrm{shared}} = 1, E = 15, k = 1, w = 170$. Comparez leurs pertes de validation après 800 pas.
   :exlabel:`ex_moe-granularity`

<!--en:1af279af-->
[Discussions](https://d2l.discourse.group/t/36779)

<!--en:273e2ae0-->
Transformeurs à mélange parcimonieux d'experts (MoE)<br>**capacité stockée et active · routage top-k · tampons à capacité fixe · perte auxiliaire face au contrôle de biais · experts à grain fin et partagés**

<!--en:af715f66-->
::: {.slide title="Rompre le couplage rigide entre capacité et FLOP"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:27131ec9-->
- **Transformeur dense :** chaque jeton multiplie chaque matrice de poids ($N_{\text{active}} = N_{\text{total}}$).

<!--en:c9350e15-->
- **Mélange parcimonieux d'experts (MoE) :** remplace le FFN de chaque bloc ($8d^2$ des $12d^2$ paramètres) par une banque de $E$ **experts** FFN parallèles et n'aiguille chaque jeton que vers ses top-$k$ experts ($1 \le k \ll E$).

<!--en:e552c184-->
- **Échelle de pointe :** `DeepSeek-V3` stocke **$671\text{B}$** de paramètres tout en n'en activant que **$37\text{B}$** par jeton.

<!--en:91b963aa-->
::: {.slide title="Routage Top-k au sein d'une couche à mélange d'experts"}

<!--en:77065343-->
[Anatomie d'une couche MoE]{.kicker}

<!--en:2904a6ec-->
- **Routeur linéaire ($\mathbf{W}_r \in \mathbb{R}^{d \times E}$) :** projette le jeton $\mathbf{x} \in \mathbb{R}^d$ vers les probabilités d'experts $\mathbf{p}(\mathbf{x}) = \mathrm{softmax}(\mathbf{x}\mathbf{W}_r) \in \Delta^{E-1}$.

<!--en:9c114451-->
- **Sélection parcimonieuse top-$k$ :** retient l'ensemble d'indices $\mathcal{T}_k(\mathbf{x}) \subset \{1, \dots, E\}$ des $k$ experts de plus haut score et forme la somme pondérée :
  $$\mathrm{MoE}(\mathbf{x}) = \sum_{e \in \mathcal{T}_k(\mathbf{x})} p_e(\mathbf{x}) \, \mathrm{FFN}_e(\mathbf{x})$$

<!--en:61921192-->
- **Aucun calcul sur les experts non retenus :** les $E - k$ experts restants demeurent en mémoire sans exécuter un seul FLOP pour le jeton $\mathbf{x}$.

<!--en:7267810b-->
::: {.slide title="Paramètres stockés (N_total) et paramètres actifs (N_active)"}

<!--en:90b25bbf-->
[Comptabilité des paramètres]{.kicker}

<!--en:daa4bf74-->
Dans un MoE à $L$ blocs comportant $E$ experts SwiGLU routés de largeur intermédiaire $w$ ($3 d w$ poids par expert) et $E_{\text{shared}}$ experts partagés toujours actifs :

<!--en:9636f9fa-->
| Ressource / goulot d'étranglement | Gouverné par | Raison |

<!--en:87c40101-->
| **FLOP d'entraînement et de préremplissage** | **$N_{\text{active}}$** | Chaque jeton n'exécute que $k + E_{\text{shared}}$ experts ($C \approx 6 N_{\text{active}} D$) |

<!--en:778bb19f-->
| **Capacité VRAM du GPU** | **$N_{\text{total}}$** | Les $E + E_{\text{shared}}$ experts doivent tous résider en HBM |

<!--en:330811ea-->
| **Bande passante en décodage par lots** | **$N_{\text{active}} \to N_{\text{total}}$** | Pour une taille du lot $B \gg E/k$, l'union des jetons sollicite presque tous les $E$ experts |

<!--en:3dc567eb-->
::: {.slide title="Comment le routeur apprend malgré la sélection discrète Top-k"}

<!--en:f575a4a5-->
[Gradients du routeur]{.kicker}

<!--en:0da5a734-->
- **Porte différentiable $p_e(\mathbf{x})$ :** pour chaque expert sélectionné $e \in \mathcal{T}_k(\mathbf{x})$, la dérivation en chaîne passe par le poids scalaire $p_e(\mathbf{x})$ :
  $$\frac{\partial \mathcal{L}}{\partial p_e(\mathbf{x})} = \bigl(\nabla_{\mathrm{MoE}(\mathbf{x})} \mathcal{L}\bigr)^\top \mathrm{FFN}_e(\mathbf{x})$$

<!--en:3ce8554a-->
- **Piège critique de la renormalisation pour $k = 1$ :** en cas de renormalisation lorsque **$k = 1$**, on a $g_{e^*} = p_{e^*} / p_{e^*} \equiv 1$, ce qui annule $\partial \mathrm{MoE}(\mathbf{x}) / \partial \mathbf{W}_r = \mathbf{0}$ et empêche tout apprentissage du routeur.

<!--en:bbbf4e86-->
::: {.slide title="Tampons à capacité fixe et abandon de jetons"}

<!--en:e69063d2-->
[Aiguillage compilé]{.kicker}

<!--en:83ebf274-->
- **Capacité de tampon statique $S$ ($\gamma \ge 1$) :** les noyaux GPU/TPU compilés allouent un tampon statique de forme $(E, S, d)$ avec :
  $$S = \left\lceil \gamma \cdot \frac{n k}{E} \right\rceil$$
  où $\gamma = 1.25$ ménage une marge de $25\%$ au-dessus d'une charge uniforme.

<!--en:8af8fa7c-->
- **Débordement et abandon de jetons :** toute affectation dont le rang dans la file vérifie $\text{rank} \ge S$ est écartée vers un emplacement fictif de débordement et traverse inchangée le flux résiduel.

<!--en:672a83d2-->
::: {.slide title="Aiguillage vectorisé, SwiGLU par lots et rassemblement" only="pytorch"}

<!--en:c6695647-->
[Implémentation de MoELayer]{.kicker}

<!--en:43ebfe90-->
`MoELayer.forward` numérote le rang de chaque jeton dans la file par sommes cumulées one-hot, répartit les jetons dans `buf` (l'emplacement `E * S` servant de puits fictif de débordement), exécute les $E$ experts en un seul `bmm` par lots et rassemble les résultats :

<!--en:b4d27d1a-->
::: {.slide title="Aiguillage vectorisé, SwiGLU par lots et rassemblement" only="jax"}

<!--en:c6695647-2-->
[Implémentation de MoELayer]{.kicker}

<!--en:ea3ed559-->
`MoELayer.__call__` numérote le rang de chaque jeton dans la file par sommes cumulées one-hot, répartit les jetons dans `buf` (`mode='drop'` ignore l'emplacement hors bornes `E * S`), exécute les $E$ experts en parallèle et rassemble les résultats (`mode='fill', fill_value=0`) :

<!--en:5088346f-->
::: {.slide title="Brancher MoELayer dans un TransformerBlock"}

<!--en:c6695647-3-->
[Implémentation de MoELayer]{.kicker}

<!--en:a9080f6a-->
::: {.slide title="Pourquoi le routage se déséquilibre : asymétrie et rétroaction"}

<!--en:cb26526d-->
[Effondrement du routage]{.kicker}

<!--en:fbf5fe9d-->
- **1. Asymétrie de la distribution d'entrée ($t = 0$) :** les octets fréquents (`' '` représente $18.9\%$ de WikiText-103, dépassant $\gamma / E = 15.6\%$) et les représentations moyennes partagées orientent les logits initiaux vers 1 à 2 experts.

<!--en:5ab3ab07-->
- **2. Rétroaction positive d'accumulation :** les experts les plus sollicités reçoivent davantage de mises à jour de gradient, réduisent la perte plus vite et sont récompensés par $\nabla_{\mathbf{W}_r}\mathcal{L}$ avec une valeur accrue de $p_e(\mathbf{x})$, ce qui peut priver les experts inactifs de jetons pour apprendre.

<!--en:6c9e9e07-->
::: {.slide title="Remède 1 : perte auxiliaire d'équilibrage de charge de Switch"}

<!--en:be4be804-->
[Équilibrage par perte auxiliaire]{.kicker}

<!--en:2e72ebb6-->
- Switch Transformer (Fedus et al., 2022) ajoute une pénalité auxiliaire $\alpha \mathcal{L}_{\text{aux}}$ ($\alpha = 0.01$) :
  $$\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e \, \bar{p}_e$$

<!--en:269efbe3-->
- Comme $f_e$ est sans gradient tandis que $\bar{p}_e$ est différentiable, $\partial \mathcal{L}_{\text{aux}} / \partial \bar{p}_e = E f_e$ freine les experts surchargés ($f_e > 1/E$), atteignant son minimum $\mathcal{L}_{\text{aux}} = 1$ sous un routage uniforme.

<!--en:6e564aec-->
::: {.slide title="Remède 2 : contrôle dynamique sans perte par biais de routeur"}

<!--en:10321f9c-->
[Équilibrage sans perte]{.kicker}

<!--en:89ca26c4-->
- **Contrôleur de biais sans perte de DeepSeek-V3 (Wang et al., 2024) :**
  $$\mathcal{T}_k(\mathbf{x}) = \operatorname{argtop}_k\bigl(\mathbf{p}(\mathbf{x}) + \mathbf{b}\bigr), \qquad b_e \leftarrow b_e + \eta_b \, \mathrm{sign}\!\left(\frac{1}{E} - f_e\right)$$

<!--en:5e3ccfba-->
- Décale *uniquement* le seuil de sélection de $\operatorname{argtop}_k$ tout en laissant les poids de porte $p_e(\mathbf{x})$ dans $\sum_{e \in \mathcal{T}_k} p_e(\mathbf{x})\,\mathrm{FFN}_e(\mathbf{x})$ totalement sans biais (zéro interférence sur le gradient).

<!--en:d41c67a5-->
::: {.slide title="Comparer cinq régimes de routage sur WikiText-103"}

<!--en:76b1be05-->
[Ablation sur l'équilibrage de charge]{.kicker}

<!--en:d448e109-->
Entraînement d'un GPT au niveau de l'octet à 2 blocs et 8 experts Top-1 ($d = 128, \gamma = 1.25$) pendant $800$ pas selon cinq configurations de routage (deux graines chacune) :

<!--en:060e7293-->
- **Non équilibré et asymétrie initiale :** `initialization` comme `no balancing` envoient $2.4\text{--}3.9\times$ la part uniforme ($30\%\text{--}49\%$ de tous les jetons) vers le seul expert le plus sollicité et abandonnent **$20\%\text{--}36\%$** des affectations.

<!--en:acd2e83c-->
- **Les deux remèdes éliminent l'effondrement :** `auxiliary loss` ($\alpha = 0.01$) et `bias controller` ($\eta_b = 0.01$) maintiennent l'expert le plus sollicité sous $2\times$ la part idéale, n'abandonnent au plus que quelques pour cent des affectations et abaissent la perte de validation d'environ **$0.1\text{--}0.25\text{ nats/byte}$**.

<!--en:83d09c9d-->
::: {.slide title="Visualiser les parts de charge des experts selon la méthode"}

<!--en:b9b5f205-->
[Distribution de charge]{.kicker}

<!--en:f83096b3-->
- **Parts d'experts triées (de l'expert 1 le plus chargé à l'expert 8 le moins actif) :** sous `no balancing` (`C0`), les 3 premiers experts captent environ $70\%$ des jetons tandis que le moins actif n'en reçoit presque aucun.

<!--en:1703a36c-->
- **Utilisation équilibrée ($1/8 = 12.5\%$) :** tant la perte auxiliaire Switch (`C1`) que le contrôleur de biais sans perte (`C2`) épousent la droite noire horizontale d'utilisation uniforme à $12.5\%$ sur les 8 experts.

<!--en:8142aabb-->
::: {.slide title="Protocole IsoFLOP : MoE à 8 experts face au GPT dense apparié"}

<!--en:0be646cb-->
[Protocole du banc d'essai contrôlé]{.kicker}

<!--en:46779968-->
Une capacité conditionnelle parcimonieuse surpasse-t-elle un transformeur dense ayant **exactement le même nombre de paramètres actifs et de FLOP par jeton** ? Comparaison du GPT dense à 2 blocs et d'un GPT MoE Top-1 à 8 experts ($\gamma = 2$) sur $6{,}000$ pas ($49\text{M}$ d'octets) :

<!--en:3865b339-->
- **Calcul actif identique ($0.43\text{M}$ de paramètres actifs/jeton) :** chaque jeton exécute exactement le même nombre de multiplications matricielles d'attention et de FFN dans les deux modèles.

<!--en:9ebf95a8-->
- **Capacité en paramètres stockés $5.3\times$ supérieure :** le modèle MoE stocke $2.26\text{M}$ de paramètres ($8$ FFN experts par couche au lieu de $1$) tout en employant un facteur de capacité $\gamma = 2$ afin que les rafales initiales d'octets fréquents n'abandonnent aucune affectation.

<!--en:1b75025a-->
::: {.slide title="Le MoE dépasse le GPT dense à nombre égal de FLOP actifs"}

<!--en:b8b7c7a0-->
[Courbes d'apprentissage IsoFLOP]{.kicker}

<!--en:e2a002ac-->
- **Léger retard initial (pas $0\text{--}1{,}500$) :** le modèle MoE démarre un peu en retrait parce que chacun des $8$ experts ne reçoit qu'environ $\sim 1/8$ des mises à jour de gradient par pas et que sa sortie est pondérée par $p_e(\mathbf{x}) \approx 1/8$.

<!--en:672714c0-->
- **Croisement et gain de $\sim 0.05\text{-nat}$ :** dès les $2{,}000$ premiers pas, les experts spécialisés dépassent le FFN dense et terminent **$0.05\text{ nats/byte}$ plus bas** sur toutes les graines, égalant le gain obtenu en triplant les FLOP d'un modèle dense.

<!--en:13d5aabe-->
::: {.slide title="Segmentation d'experts à grain fin et experts partagés"}

<!--en:e7ab229e-->
[Conception moderne des MoE]{.kicker}

<!--en:96680bd3-->
- **1. Segmentation à grain fin (DeepSeekMoE, Dai et al. 2024) :** scinder $E = 16$ experts de pleine largeur ($k = 2$) en $m E = 64$ experts d'un quart de largeur ($m k = 8$) conserve les paramètres stockés et actifs tout en portant les combinaisons actives de $\binom{16}{2} = 120$ à $\binom{64}{8} \approx 4.4 \times 10^9$.

<!--en:9777922c-->
- **2. Experts partagés toujours actifs :** dédier $E_{\text{shared}} \ge 1$ experts exécutés sur *chaque* jeton absorbe les transformations syntaxiques communes afin que les experts routés évitent toute redondance.

<!--en:0fb83113-->
::: {.slide title="Configurations d'experts des MoE de pointe à poids ouverts"}

<!--en:3ec0f888-->
[Comparaison de pointe]{.kicker}

<!--en:d27b198d-->
- **Routage à gros grain (Mixtral 8x7B, 2024) :** $E = 8$ experts de pleine largeur, top-$2$ actifs ($47\text{B}$ au total / $13\text{B}$ actifs, rapport de capacité de $3.6\times$).

<!--en:a603e28f-->
- **Experts à grain fin (Qwen3, DeepSeek-V3, gpt-oss) :** $128\text{--}256$ experts étroits ($w/d \in [0.29, 1.0]$) avec routage top-$4$ ou top-$8$ atteignent un **rapport stocké/actif de $11\times\text{--}23\times$** ; DeepSeek-V3 ajoute un expert partagé.

<!--en:ea4ae731-->
::: {.slide title="Vérification des acquis : capacité MoE, perte et budget de données"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:7c4e6378-->
Traiter ces trois calculs de conception MoE :

<!--en:0dbfb6ae-->
1. **Fraction d'experts actifs :** une couche comporte $E = 64$ experts routés de largeur $w$, en active $k = 6$ par jeton et inclut $E_{\text{shared}} = 2$ experts partagés toujours actifs de même largeur $w$. Quelle fraction des paramètres d'experts de la couche s'exécute pour un seul jeton ?

<!--en:01eade3f-->
2. **Évaluation de la perte auxiliaire Switch :** dans une couche à $4$ experts ($E = 4$), un mini-lot route $50\%$ des emplacements vers l'expert 1 ($f_1 = \bar{p}_1 = 1/2$) et $1/6$ vers chacun des experts 2, 3 et 4 ($f_e = \bar{p}_e = 1/6$). Que vaut $\mathcal{L}_{\text{aux}} = E \sum_{e=1}^4 f_e \bar{p}_e$ ?

<!--en:76c26a90-->
3. **Jetons vus par expert :** dans l'exécution WikiText-103 de $6{,}000$ pas ($64 \times 128 = 8{,}192$ octets/pas), combien d'octets d'entraînement traversent le FFN dense par rapport à chaque expert équilibré d'une couche MoE Top-1 à 8 experts ?

<!--en:557b98b6-->
**Réponses :**

<!--en:0d4880a8-->
1. **$(k + E_{\text{shared}}) / (E + E_{\text{shared}}) = (6 + 2) / (64 + 2) = 8 / 66 \approx \mathbf{12.1\%}$** (plus la légère matrice de routeur $d \times 64$).

<!--en:8f149bd5-->
2. **$\mathcal{L}_{\text{aux}} = 4 \times \bigl(\frac{1}{2}\cdot\frac{1}{2} + 3 \cdot \frac{1}{6}\cdot\frac{1}{6}\bigr) = 4 \times \bigl(\frac{1}{4} + \frac{1}{12}\bigr) = 4 \times \frac{1}{3} \approx \mathbf{1.333}$** (au-dessus du minimum équilibré égal à $1.000$).

<!--en:8e804441-->
3. **$6{,}000 \times 8{,}192 \approx \mathbf{49.2\text{M}\text{ bytes}}$** traversent le FFN dense, tandis que chaque expert Top-1 n'en voit que $49.2\text{M} / 8 \approx \mathbf{6.1\text{M}\text{ bytes}}$, ce qui explique pourquoi les MoE surapprennent rapidement sur de minuscules jeux de données et exigent de vastes corpus de préentraînement.

<!--en:98a07d21-->
::: {.slide title="Résumé : transformeurs à mélange parcimonieux d'experts"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:b3f25dfb-->
- **Calcul conditionnel Top-$k$ :** $\mathrm{MoE}(\mathbf{x}) = \sum_{e \in \mathcal{T}_k(\mathbf{x})} p_e(\mathbf{x})\,\mathrm{FFN}_e(\mathbf{x})$ découple la capacité stockée $N_{\text{total}}$ des FLOP par jeton $N_{\text{active}}$.

<!--en:c795ea8c-->
- **Tampons statiques et équilibrage :** capacité fixe $S = \lceil \gamma n k / E \rceil$ associée à la perte auxiliaire Switch ou au contrôle dynamique sans perte par biais $b_e$.

<!--en:b0be0b78-->
- **Experts à grain fin :** scinder $E \to mE, k \to mk$ constitue le schéma des MoE de pointe ; DeepSeek-V3 y ajoute un expert partagé.
