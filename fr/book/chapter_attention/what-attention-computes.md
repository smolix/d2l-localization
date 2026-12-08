<!--en:07a5ff2e-->
# Circuits d'attention

<!--en:8fb72da2-->
Comme souligné à la :numref:`sec_queries-keys-values`, une carte thermique d'attention constitue une hypothèse sur ce que calcule une couche, et non une démonstration. La carte thermique indique où regarde une tête, ce qui ne représente que la moitié de son calcul ; ce que la tête écrit effectivement en sortie dépend de ses projections de valeurs et de sortie. Une tête qui porte une attention très concentrée sur un jeton peut copier l'identité de ce jeton, extraire une unique caractéristique d'un sous-espace ou n'apporter qu'un vecteur négligeable.

<!--en:5483a8f3-->
Pour comprendre ce que calculent des têtes d'attention entraînées, nous adoptons la formulation mécaniste en circuits proposée par :citet:`Elhage.Nanda.Olsson.ea.2021` sur le modèle de langage à attention seule `TinyCharLM` (:numref:`sec_positional-information`). Chaque tête se factorise en deux opérateurs bilinéaire et linéaire de rang au plus $d_h$ agissant sur le *flux résiduel* : un *circuit QK* qui détermine quelles positions reçoivent de l'attention, et un *circuit OV* qui détermine comment les vecteurs consultés modifient les logits de sortie. À l'aide de cette décomposition, nous montrons pourquoi un modèle à une couche peut exprimer des bigrammes et des *trigrammes à saut* (skip-trigrams), y compris la copie d'un jeton isolé, mais ne peut pas accomplir de complétion de motifs en contexte ($[\mathrm{A}][\mathrm{B}] \ldots
[\mathrm{A}] \to [\mathrm{B}]$), alors qu'un modèle à deux couches peut composer une *tête de jeton précédent* (previous-token head) avec une *tête d'appariement et de copie* pour former une *tête d'induction* (induction head) :cite:`Olsson.Elhage.Nanda.ea.2022`. Enfin, nous mettons à l'épreuve cette hypothèse de circuit par inspection des poids et par ablations causales de têtes.

<!--en:a0d5299d-->
## Circuits et flux résiduel

<!--en:97dde2ec-->
### Circuits QK et OV

<!--en:6520a2c0-->
Dans `TinyCharLM` (:numref:`subsec_tinycharlm`), les plongements de jetons $\mathbf{e}_{x_i} \in \mathbb{R}^d$ ($d = 128$) traversent $N$ blocs résiduels composés chacun de $H = 4$ têtes d'attention causales de largeur $d_h =
d/H = 32$, sans MLP, sans normalisation ni biais, suivis d'une projection de sortie liée $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$.

<!--en:fc500027-->
En écrivant les vecteurs de jetons comme vecteurs colonnes $\mathbf{h}_j \in \mathbb{R}^d$, chaque tête projette $\mathbf{h}_j$ via $\mathbf{W}_v \in \mathbb{R}^{d_h \times d}$ et forme la somme pondérée $\sum_{j \le i} \alpha_{ij} \mathbf{W}_v
\mathbf{h}_j$. Partitionner la matrice de sortie du bloc en $H$ tranches de colonnes $\mathbf{W}_o \in \mathbb{R}^{d \times d_h}$ (une par tête) permet d'exprimer l'étape de concaténation et de projection comme une somme de contributions indépendantes par tête :

<!--en:a0c5bf54-->
De même, le score avant softmax entre la position de requête $i$ et la position de clé $j$ vaut $(\mathbf{W}_q \mathbf{h}_i)^\top (\mathbf{W}_k \mathbf{h}_j) /
\sqrt{d_h}$ avec $\mathbf{W}_q, \mathbf{W}_k \in \mathbb{R}^{d_h \times d}$. Chaque tête est donc entièrement caractérisée par deux matrices $d \times d$ de rang au plus $d_h$ :cite:`Elhage.Nanda.Olsson.ea.2021` :

<!--en:0ad8fe51-->
* Le **circuit QK** $\mathbf{W}_{\mathrm{QK}}$ (ou $\mathbf{W}_q^\top
  \mathbf{R}_{j-i} \mathbf{W}_k$ sous RoPE, :numref:`subsec_pos-rope`) régit *où* la tête porte son attention.

<!--en:b1ec01dc-->
* Le **circuit OV** $\mathbf{W}_{\mathrm{OV}}$ régit *quel* vecteur la tête écrit dans la position de destination lorsqu'une position source reçoit de l'attention.

<!--en:884a1a25-->
Étudier les produits $\mathbf{W}_{\mathrm{QK}}$ et $\mathbf{W}_{\mathrm{OV}}$ plutôt que leurs facteurs individuels élimine la liberté de jauge ($\mathbf{W}_o \mathbf{G}^{-1}$ et $\mathbf{G}\mathbf{W}_v$ produisent exactement le même $\mathbf{W}_{\mathrm{OV}}$ pour toute matrice inversible $\mathbf{G} \in \mathbb{R}^{d_h \times d_h}$) et rend explicite le goulot d'étranglement de sous-espace de rang $d_h$.

<!--en:7e9f97de-->
### Représentations résiduelles à travers les couches

<!--en:9dc74be1-->
En posant $\mathbf{h}_i^{(0)} = \mathbf{e}_{x_i}$, le bloc $\ell \in \{1, \ldots,
N\}$ met à jour de manière additive la représentation à la position $i$ :

<!--en:0f0d95f2-->
et la tête de sortie liée produit les logits $\mathbf{z}_i = \mathbf{E}\,
\mathbf{h}_i^{(N)}$. La suite $\mathbf{h}_i^{(0)}, \ldots,
\mathbf{h}_i^{(N)}$ constitue le *flux résiduel* à la position $i$ (:numref:`fig_residual-stream`) : un canal de communication partagé dans lequel chaque tête lit et écrit de façon additive.

<!--en:e75097b9-->
![Le flux résiduel. Chaque position transporte un vecteur depuis son plongement jusqu'aux logits de sortie. Le circuit QK détermine les poids d'attention $\alpha_{3j}$, et le circuit OV détermine la contribution de chaque vecteur consulté au flux de destination.](../img/mdl-attention-residual-stream.svg)

<!--en:8f2af948-->
### Bigrammes, trigrammes à saut et limites d'une seule couche

<!--en:47f2be2d-->
Développer l':eqref:`eq_stream-update` selon la profondeur révèle quelles fonctions $N$ couches d'attention peuvent exprimer :

<!--en:30bdff45-->
* **Zéro bloc ($N = 0$) :** $\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i}$, ce qui modélise uniquement des logits de bigrammes de jetons contraints via la matrice de Gram symétrique semi-définie positive $\mathbf{E}\mathbf{E}^\top$ (exercice :exref:`ex_what-attention-computes-tied-bigrams`).

<!--en:510045ab-->
* **Un bloc ($N = 1$) :**

  $$
  \mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i} + \sum_{m=1}^{H} \sum_{j \leq i} \alpha_{ij}^{m}\; \mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^{m}\,\mathbf{e}_{x_j}.
  $$
  :eqlabel:`eq_one-layer-paths`

  Chaque terme de tête met en œuvre une règle de *trigramme à saut* de la forme $x_j \ldots
  x_i \to x_{\textrm{next}}$ (par exemple, porter l'attention depuis *« in »* vers un *« keep »* antérieur et amplifier *« mind »*, ou *copier* en amplifiant $x_j$ lui-même).

<!--en:da2791f3-->
* **Deux blocs ($N = 2$) et la tête d'induction :** supposons qu'un contexte contienne $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ et que le modèle doive prédire $[\mathrm{B}]$ par recherche en contexte. Un modèle à un seul bloc ne peut pas y parvenir par appariement de contenu : pour copier $[\mathrm{B}]$ depuis la position $j$, une tête doit porter son attention sur la position $j$, mais dans l':eqref:`eq_one-layer-paths` la clé à la position $j$ ne dépend que de $\mathbf{e}_{x_j} = \mathbf{e}_{[\mathrm{B}]}$ et ignore tout de son prédécesseur $x_{j-1} =
  [\mathrm{A}]$.

  Deux blocs résolvent ce problème par *K-composition* (:numref:`fig_induction-circuit`, exercice :exref:`ex_what-attention-computes-paths`) : dans le bloc 1, une *tête de jeton précédent* porte son attention sur le décalage $-1$ et écrit $x_{j-1} =
  [\mathrm{A}]$ dans le flux résiduel $\mathbf{h}_j^{(1)}$ à la position $j$ ; dans le bloc 2, une *tête d'induction* apparie sa requête $[\mathrm{A}]$ à cette caractéristique de clé inscrite dans $\mathbf{h}_j^{(1)}$ et utilise son circuit OV pour copier $x_j = [\mathrm{B}]$ dans les logits de prédiction.

<!--en:ec65f413-->
![Le circuit d'induction s'étend sur deux couches. Dans la couche 1, une tête de jeton précédent écrit le prédécesseur de chaque jeton dans son flux, de sorte que la clé à la position de B peut annoncer « suit A ». Dans la couche 2, le circuit QK de la tête d'induction apparie le A courant à cette annonce, et son circuit OV copie B dans la prédiction.](../img/mdl-attention-induction-circuit.svg)

<!--en:988058d1-->
## Copie et induction

<!--en:dadd9db6-->
### Une tâche de séquences répétées

<!--en:fd2b32de-->
Pour vérifier si la descente de gradient découvre ce circuit à deux couches, nous entraînons des modèles sur des séquences synthétiques de *jetons aléatoires répétés* : chaque séquence tire uniformément un motif aléatoire de longueur $L \in [L_{\min}, L_{\max}]$ dans un vocabulaire de taille $64$ et le répète jusqu'à la longueur $64$. Comme chaque motif est tiré à neuf, la première copie ($t < L$) est imprévisible (entropie croisée du hasard pur $\log 64
\approx 4.16$ nats). Il en va de même du jeton à la position $t = L$, où le motif recommence : rien dans son contexte ne s'est encore répété, et le modèle ne peut pas connaître $L$. Nous comptons donc les cibles $t \le L$ dans la première copie. Les copies ultérieures ($t > L$) peuvent être prédites à partir du contexte par recherche en contexte.

<!--en:e7df75f3-->
`eval_copy` mesure l'entropie croisée sur la première copie ($t \le L$), l'entropie croisée sur les copies ultérieures ($t > L$) et l'exactitude top-1 sur les copies ultérieures :

<!--en:af51fdbb-->
### Une solution à décalage fixe

<!--en:3fc218c8-->
Avant d'évaluer des périodes variables, supposons que la période du motif soit fixée à $L = 32$. Un modèle à *un seul bloc* (`num_blks=1, bias=True`) atteint aisément une exactitude de $100\%$ sur la seconde copie :

<!--en:b3b2bfad-->
Comment une seule couche peut-elle copier le successeur alors que notre analyse en circuits montrait que l'induction fondée sur le contenu exige deux couches ? Lorsque $L = 32$ est constant, le jeton cible à la position $i + 1$ coïncide toujours avec le jeton situé au décalage fixe $j = i - 31$. Une unique tête RoPE dotée de requêtes et de clés de biais constants peut porter son attention uniquement selon le décalage relatif $-31$ sans apparier le moindre contenu (exercice :exref:`ex_what-attention-computes-shortcut-bias`). Évaluer `model_shortcut` sur des motifs de période $L = 24$ (où la cible se trouve au décalage $-23$) révèle aussitôt le raccourci : l'attention reste verrouillée sur le décalage $-31$ et l'exactitude s'effondre au niveau du hasard ($1/64 \approx 0.02$) :

<!--en:a3bd48f8-->
### Un circuit d'induction à deux blocs

<!--en:19b936d7-->
Tirer la période du motif uniformément dans $L \in \{16, \ldots, 32\}$ élimine tout raccourci à décalage fixe. Nous entraînons trois modèles indépendants à deux blocs ainsi qu'un témoin à un bloc (tous avec `bias=False`) pendant $5{,}000$ pas :

<!--en:dad9bbc2-->
Les trois exécutions à deux blocs dépassent $90\%$ d'exactitude sur les copies ultérieures (pertes d'environ $0.2$ à $0.4$ nats), tandis que le modèle à un bloc plafonne au-dessus de $3$ nats ($\sim 10\%$ d'exactitude, se contentant d'amplifier l'ensemble unigramme des jetons présents dans le contexte). La perte sur la première copie termine légèrement *au-dessus* de la valeur du hasard $\log 64$ dans chaque exécution. Les quatre modèles ont appris à favoriser les jetons déjà apparus dans le contexte, et durant la première période cette confiance est mal placée : lorsqu'un jeton s'y répète par hasard, un modèle à deux blocs prédit son successeur antérieur. En outre, la courbe d'entraînement présente une transition de phase abrupte après un plateau initial :

<!--en:74cb450f-->
## Preuves expérimentales du circuit

<!--en:75d397ff-->
Pour vérifier si `model_two` met effectivement en œuvre le circuit d'induction en deux étapes de la :numref:`fig_induction-circuit`, nous examinons (1) ses cartes d'attention, (2) ses matrices de copie OV et (3) des ablations de têtes.

<!--en:7d300a69-->
### Motifs d'attention des têtes apprises

<!--en:a3111dc1-->
Sur une séquence de test de période $L = 24$, notre circuit prédit qu'au moins une tête du bloc 1 doit regarder une position en arrière ($j = i - 1$), et que les têtes du bloc 2 doivent porter leur attention sur la cible d'induction $j = i + 1 - L = i - 23$ dès que $i \ge
24$ :

<!--en:a5a6cfd6-->
Pour quantifier ces deux rôles sur des longueurs de motifs variables $L \in \{16, \ldots,
32\}$ et sur les trois exécutions, `head_scores` calcule le poids d'attention moyen de chaque tête sur le jeton précédent ($j = i - 1$) et sur la cible d'induction ($j = i + 1 - L$ pour $i \ge L$) :

<!--en:8d20f638-->
Dans chaque exécution, entre une et trois têtes du bloc 1 se spécialisent comme têtes de jeton précédent, tandis que les têtes du bloc 2 concentrent leur attention sur la cible d'induction $j = i + 1

<!--en:f21f8c94-->
- L$.

<!--en:1c548db7-->
### La matrice de copie

<!--en:3b1569b2-->
Porter l'attention sur la position $j$ ne prédit $x_j$ que si le circuit OV du bloc 2 amplifie le logit du jeton $x_j$. Notons

<!--en:ed1a3e57-->
le gain de logit attribué au jeton $b$ lorsque le circuit OV sommé d'un bloc lit le vecteur moyen du flux résiduel $\bar{\mathbf{h}}_a$ aux positions portant le jeton $a$ (ou le plongement brut $\mathbf{e}_a$). Un circuit OV de copie présente son maximum par ligne sur la diagonale ($b = a$) pour presque toutes les $64$ lignes (contre $1/64 \approx 0.02$ par hasard) :

<!--en:5c509a52-->
Évaluer `diagonal_share(copy_matrix(...))` sur les trois entraînements à deux blocs (à la fois sur le flux résiduel moyen du bloc 1 $\bar{\mathbf{h}}_a$ et sur les plongements de jetons bruts $\mathbf{e}_a$) ainsi que sur le modèle témoin à un bloc montre que le circuit OV forme une matrice de copie quasi diagonale :

<!--en:81054cb5-->
Remarquons deux subtilités instructives : (1) le témoin à un bloc apprend *lui aussi* une matrice de copie OV diagonale, ce qui montre qu'une copie OV sans K-composition QK ne permet pas de récupérer les successeurs en contexte (voir l'exercice :exref:`ex_what-attention-computes-k-composition`) ; et (2) le bloc 2 copie de manière plus fiable à partir du flux du bloc 1 $\bar{\mathbf{h}}_a$ qu'à partir des seuls plongements bruts $\mathbf{e}_a$, où la part diagonale varie fortement d'une exécution à l'autre.

<!--en:ae39b506-->
### Ablation de têtes

<!--en:44e946a9-->
Pour tester la nécessité causale, `ablate` annule la tranche de projection de sortie $\mathbf{W}_o^m$ des têtes sélectionnées dans un bloc. Nous comparons la suppression des têtes de jeton précédent du bloc 1 (score $> 0.2$), la suppression des autres têtes du bloc 1 et la suppression cumulative des têtes d'induction du bloc 2 de la plus forte à la plus faible :

<!--en:2f113c13-->
Appliquer `ablate` aux trois modèles à deux blocs entraînés quantifie de combien l'entropie croisée sur les copies ultérieures et l'exactitude de copie se dégradent lorsque nous supprimons les têtes de jeton précédent du bloc 1 par rapport aux principales têtes d'induction du bloc 2 :

<!--en:b721adcb-->
L'ablation des têtes de jeton précédent du bloc 1 fait chuter l'exactitude sur les copies ultérieures sous $0.2$, soit le niveau du modèle à un bloc, confirmant leur nécessité. Fait remarquable, l'ablation des *autres* têtes du bloc 1 brise également la récupération : comme `copy_matrix` s'appuyait sur le flux transformé par le bloc 1 (et que l'*ablation par mise à zéro* décale la norme du flux dans un réseau non normalisé ; voir l'exercice :exref:`ex_what-attention-computes-circuit-ablation` sur l'*ablation par la moyenne*), le bloc 2 dépend aussi de ces têtes. Dans le bloc 2, les quatre têtes se partagent la charge d'induction de façon redondante, de sorte qu'il faut en ablater plusieurs avant que l'exactitude ne retombe au niveau du hasard.

<!--en:6a9930c4-->
## Apprentissage en contexte

<!--en:c68500e1-->
### Généralisation à des motifs inédits

<!--en:8684f784-->
Comme il existe $64^{16} \approx 8 \times 10^{28}$ motifs possibles, chaque séquence de test est inédite et toutes les paires de jetons sont équiprobables sur la distribution d'entraînement. Le circuit d'induction associe à la volée chaque jeton à son successeur à partir d'une seule exposition dans la fenêtre de contexte : c'est un exemple minimal d'*apprentissage en contexte* (in-context learning) :

<!--en:52f1826f-->
L'exactitude bondit de $1/64$ sur la première copie (ainsi qu'à la frontière de redémarrage $t = 24$, où l'appariement par le contenu n'a pas encore rencontré de jeton répété) à environ $0.8$ à la position $25$, puis au-dessus de $0.9$ quelques positions plus loin.

<!--en:efbdf9fd-->
Qu'est-ce qui explique l'erreur résiduelle après le redémarrage ? Lorsqu'un jeton apparaît $K > 1$ fois au sein du motif de $L$ jetons avec des successeurs différents, l'appariement sur le seul jeton courant est ambigu : choisir uniformément parmi les $K$ occurrences réussit avec probabilité $1/K$. Pour $L = 24$ et $p = 1/64$, un jeton se répète dans le motif avec probabilité $1 - (63/64)^{23} \approx 0.30$, et un appariement uniforme sur un seul jeton prédit une exactitude globale de

<!--en:ba2e09f9-->
et $\approx 0.47$ sur les seuls jetons répétés. Séparer les positions de test selon $K = 1$ (jetons uniques) et $K > 1$ (jetons répétés) montre que les trois exécutions atteignent $0.97$ ou davantage sur les jetons uniques et environ $0.7$ à $0.9$ sur les jetons répétés, bien au-dessus de la référence à un seul jeton de $0.47$. Une explication plausible, que nous ne testons pas ici, est que le modèle apparie également un contexte $n$-gramme plus long et privilégie certains décalages RoPE (exercice :exref:`ex_what-attention-computes-paths`) :

<!--en:b32a8533-->
### Têtes d'induction dans les grands modèles

<!--en:0c8550c3-->
:citet:`Olsson.Elhage.Nanda.ea.2022` ont montré que les têtes d'induction se forment lors d'une transition de phase abrupte dans les modèles de langage à différentes échelles, coïncidant avec l'émergence de l'apprentissage en contexte général (exercice :exref:`ex_what-attention-computes-text`). Au-delà de la copie et de la complétion floue de motifs, des couches d'attention peuvent aussi exécuter en contexte des pas de gradient sur des tâches de régression (exercice :exref:`ex_what-attention-computes-in-context-regression`, :cite:`Oswald.Niklasson.Randazzo.ea.2023`), bien que la question de savoir si les modèles de langage préentraînés apprennent en contexte de cette manière demeure débattue :cite:`Shen.Mishra.Khashabi.2024`.

<!--en:9f19e80d-->
Notre analyse s'est appuyée sur un modèle sans normalisation ni MLP, alors qu'un bloc de transformeur réel (:numref:`chap_transformers`) comporte les deux. Chacun modifie la méthode sans changer l'idée directrice. La normalisation de couche remet le flux à l'échelle par sa propre norme, de sorte que l'application allant du flux aux logits n'est linéaire qu'une fois ce facteur d'échelle fixé ; les analyses en circuits le figent à sa valeur observée et traitent le reste comme précédemment. Les MLP ajoutent des chemins qui ne passent par aucun motif d'attention, et la sortie d'une tête peut être réécrite par un MLP avant qu'une tête ultérieure ne la lise. Enfin, dans les modèles de langage entraînés, les têtes d'induction procèdent à un appariement flou : elles complètent $[\mathrm{A}^*][\mathrm{B}^*] \ldots [\mathrm{A}] \to [\mathrm{B}]$ pour des jetons simplement similaires, et non identiques, à ceux rencontrés plus tôt.

<!--en:2c4350f5-->
## Les poids d'attention comme explications

<!--en:7f9ed73a-->
Notre étude illustre pourquoi les cartes thermiques d'attention ne suffisent pas, à elles seules, à fournir des explications mécanistes :

<!--en:1c4952b0-->
* **Des têtes importantes peuvent avoir des cartes anodines :** les têtes du bloc 1 qui ne sont pas des têtes de jeton précédent semblaient inertes sur les cartes thermiques, et pourtant leur ablation a brisé la récupération du bloc 2.

<!--en:74426518-->
* **Des cartes très piquées peuvent avoir un effet négligeable :** dans les modèles de langage préentraînés, les têtes inactives placent fréquemment l'essentiel de leur poids sur le tout premier jeton (un *puits d'attention*), dont le vecteur OV est de norme quasi nulle :cite:`Xiao.Tian.Chen.ea.2024,Gu.Pang.Du.ea.2025`.

<!--en:c4d031e1-->
Le :numref:`tab_induction-evidence` résume la hiérarchie des preuves utilisées pour valider le circuit d'induction.

<!--en:53e70893-->
:Preuves en faveur de l'interprétation par têtes d'induction, par niveau.

<!--en:513c843a-->
| vérification de cette section | niveau de preuve | conclusion étayée | limite subsistante |

<!--en:7bd7c8ae-->
| perte sur les copies ultérieures | comportemental | deux blocs résolvent la tâche de jetons répétés, un seul non | n'identifie aucun composant |

<!--en:dc1997fb-->
| changement de période | intervention sur l'entrée | le modèle à période fixe utilise la position et non le contenu | modifie la tâche en même temps que l'entrée |

<!--en:43077ecc-->
| scores des têtes | activation | les têtes regardent aux décalages prédits | omet la transformation des valeurs |

<!--en:3bf5165d-->
| matrice de copie | poids et activations moyennes | les circuits OV du bloc 2 copient les jetons | également présente dans un modèle qui ne récupère pas |

<!--en:1bce30ca-->
| ablation de têtes | intervention sur un composant | la prédiction des copies ultérieures requiert tout le bloc 1, pas seulement ses têtes de jeton précédent, ainsi que les têtes d'induction du bloc 2 | la mise à zéro écarte le flux de sa distribution d'entraînement |

<!--en:30ac03ff-->
## Résumé

<!--en:063b2e90-->
Chaque tête d'attention agit sur le flux résiduel par l'intermédiaire de deux matrices de rang au plus $d_h$ : un **circuit QK** $\mathbf{W}_q^\top \mathbf{W}_k$ régissant où elle porte son attention et un **circuit OV** $\mathbf{W}_o \mathbf{W}_v$ régissant quel vecteur elle écrit à la position de destination. Une seule couche d'attention peut représenter des bigrammes et des trigrammes à saut (y compris la copie d'un jeton isolé), tandis que compléter des motifs inédits en contexte $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}] \to [\mathrm{B}]$ requiert au moins deux couches afin qu'une **tête de jeton précédent** et une **tête d'induction** d'appariement et de copie puissent se composer à travers le flux résiduel. Entraîné sur des motifs aléatoires répétés de période variable, un modèle à deux blocs connaît une transition de phase abrupte vers plus de $90\%$ d'exactitude en contexte, alors qu'une période fixe permet à un modèle à un seul bloc d'exploiter un raccourci positionnel fragile. Établir en pratique ce que calcule une tête exige donc de combiner sondes de motifs d'attention, inspection des poids OV et ablations causales de têtes.

<!--en:2294243a-->
## Exercices

<!--en:b68fb3bc-->
1. **Bigrammes liés.** Avec zéro bloc, le logit du jeton $b$ après le jeton $a$ vaut $\mathbf{e}_b^\top \mathbf{e}_a$, de sorte que la seule géométrie des plongements fixe quel successeur le modèle privilégie. Appelons $b$ le *meilleur successeur* de $a$ lorsque $\mathbf{e}_b^\top \mathbf{e}_a$ est le plus grand logit de cette ligne, et supposons qu'il n'y ait aucun ex æquo.
    1. Montrez que si tous les plongements ont la même norme, le meilleur successeur de chaque jeton est ce jeton lui-même.
    1. Abandonnez l'hypothèse de norme égale. Montrez qu'un jeton $b \neq a$ ne peut être le meilleur successeur de $a$ que si $\|\mathbf{e}_b\| >
       \|\mathbf{e}_a\|$, et déduisez-en que les meilleurs successeurs ne peuvent pas former un cycle $a_1 \to a_2 \to \cdots \to a_k \to a_1$ avec $k \geq 2$.
    1. Supposons que, dans un corpus, le successeur le plus fréquent du caractère `t` soit `h`, celui de `h` soit `e`, celui de `e` soit l'espace, et celui de l'espace soit `t`. Montrez qu'aucun modèle à zéro bloc ne reproduit ces quatre transitions comme meilleurs successeurs, quelle que soit la durée de son entraînement.
    1. Dans un modèle à un bloc, chaque tête à la première position ne porte son attention que sur cette position. Écrivez les logits en ce point sous la forme $\mathbf{E}\mathbf{M}
       \mathbf{e}_{x_0}$ pour une matrice $\mathbf{M}$ construite à partir des circuits OV, et expliquez pourquoi aucune des deux contraintes des questions précédentes ne s'applique à $\mathbf{E}\mathbf{M}\mathbf{E}^\top$.
   :exlabel:`ex_what-attention-computes-tied-bigrams`

<!--en:40336399-->
1. **Chemins à travers deux blocs.** Fixez les motifs d'attention d'un modèle comportant $N$ blocs de $H$ têtes sur une séquence de $T$ jetons, et notez $\mathbf{A}^{\ell m}$ la matrice $T \times T$ de coefficients $\alpha_{ij}^{\ell m}$.
    1. Développez les logits de l':eqref:`eq_stream-update` pour $N = 2$ en une somme de termes de chemins. Montrez que le chemin passant par la tête $m$ du bloc 1 et la tête $m'$ du bloc 2 agit comme une unique tête de motif $\mathbf{A}^{2m'}\mathbf{A}^{1m}$ et de circuit OV $\mathbf{W}_{\mathrm{OV}}^{2m'}\mathbf{W}_{\mathrm{OV}}^{1m}$, puis majorez le rang de ce circuit.
    1. Dénombrez les termes de chemins pour $N$ blocs et évaluez ce nombre pour `model_two`.
    1. Dans un modèle entraîné, les motifs du bloc 2 ne sont pas figés : ils dépendent de $\mathbf{h}^{(1)}$ par l'intermédiaire du circuit QK du bloc 2. Substituez $\mathbf{h}_i^{(1)}$ et $\mathbf{h}_j^{(1)}$ dans le score de l':eqref:`eq_qkov` et classez les termes selon que le côté requête, le côté clé, ou les deux contiennent la sortie d'une tête du bloc 1. Ces termes sont appelés *Q-composition* et *K-composition*, tandis que le chemin de la première question correspond à la *V-composition* :cite:`Elhage.Nanda.Olsson.ea.2021`. Sur quel type de terme repose le circuit d'induction de la :numref:`fig_induction-circuit` ?
    1. Montrez que deux blocs peuvent apparier le préfixe de deux jetons $(x_{i-1}, x_i)$ lorsque le bloc 1 contient des têtes portant leur attention sur les décalages $-1$ et $-2$, et nommez le terme de composition qui véhicule chaque moitié de l'appariement.
   :exlabel:`ex_what-attention-computes-paths`

<!--en:4af21001-->
1. [code] **Le raccourci sans biais.** Le modèle à décalage fixe de la :numref:`subsec_fixed-offset-shortcut` comporte des biais de projection.
    1. Supposons qu'avant rotation, la requête et la clé d'une tête soient les mêmes vecteurs constants $\mathbf{q}$ et $\mathbf{k}$ en toute position. Montrez, à l'aide de $\mathbf{R}_i^\top \mathbf{R}_j = \mathbf{R}_{j-i}$, que le score ne dépend que du décalage $j - i$, et expliquez comment choisir $\mathbf{q}$ et $\mathbf{k}$ pour que le score soit maximal au décalage $-31$.
    1. Sans biais, chaque requête et chaque clé est une fonction linéaire du flux. Que doivent contenir les plongements de jetons pour qu'une tête produise des requêtes et des clés quasi constantes ?
    1. Entraînez trois fois le modèle à un bloc du texte avec `bias=False` et indiquez l'exactitude sur la seconde copie ainsi que l'attention de chaque tête au décalage 31. Avec quelle fiabilité le raccourci se forme-t-il sans biais, et résiste-t-il au test en période 24 ?
   :exlabel:`ex_what-attention-computes-shortcut-bias`

<!--en:3fe27ab2-->
1. **Des poids qui ne changent rien.** D'après l':eqref:`eq_stream-update`, la sortie d'une tête à la requête $i$ vaut $\mathbf{W}_{\mathrm{OV}} \sum_j \alpha_{ij}\, \mathbf{h}_j$, et le softmax rend strictement positif chaque poids $\alpha_{ij}$ associé à une clé non masquée. :citet:`Jain.Wallace.2019` ont constaté que, dans des classifieurs de texte entraînés, des distributions d'attention très différentes laissent souvent la prédiction inchangée, et en ont conclu que les poids d'attention n'expliquent pas les prédictions.
    1. Montrez que les distributions d'attention sur $n$ clés donnant la même sortie de tête que $\boldsymbol{\alpha}_i$ contiennent, au voisinage de $\boldsymbol{\alpha}_i$, une portion d'un sous-espace affine de dimension au moins $n - 1 - d_h$. Évaluez cette borne pour la dernière requête d'une entrée de 63 jetons fournie à `model_two`.
    1. Les distributions alternatives de la première question sont construites pour une entrée à la fois, tout comme celles étudiées par :citet:`Jain.Wallace.2019`. :citet:`Wiegreffe.Pinter.2019` ont soutenu qu'une alternative n'invalide une explication que si un unique modèle entraîné produit de telles alternatives sur chaque entrée tout en fournissant presque les mêmes prédictions. Expliquez pourquoi le décompte de dimension de la première question ne dit rien sur l'existence d'un tel modèle, et décrivez une expérience permettant de trancher pour `model_two`.

<!--en:e95788ec-->
1. [code] **Ablation par mise à zéro et par la moyenne.** Les ablations de la :numref:`subsec_head-ablation` fixent la sortie d'une tête à zéro.
    1. Expliquez pourquoi annuler les colonnes de `proj` associées à une tête supprime exactement la contribution de cette tête au flux résiduel. Lorsqu'une tête du bloc 1 est supprimée, quels motifs d'attention restent inchangés et lesquels peuvent changer ?
    1. La sortie d'une tête n'étant jamais nulle à l'entraînement, la mise à zéro déplace le flux vers des états que le modèle n'a jamais rencontrés. L'*ablation par la moyenne* remplace plutôt la sortie $\mathbf{o}_m$ de la tête $m$ par sa moyenne $\bar{\mathbf{o}}_m$ sur les positions et les séquences. Implémentez-la : construisez un `TinyCharLM` avec `bias=True`, copiez-y les poids de `model_two` avec des biais `qkv` nuls, annulez les colonnes de `proj` correspondant à la tête $m$ et affectez au biais de `proj` le produit de ces colonnes, avant annulation, par $\bar{\mathbf{o}}_m$. Répétez les ablations du texte. Supprimer les têtes du bloc 1 qui ne sont pas des têtes de jeton précédent brise-t-il encore la récupération, et laquelle des deux interprétations de la :numref:`subsec_head-ablation` ce résultat confirme-t-il ?
    1. Supprimez séparément la deuxième plus forte tête d'induction du bloc 2. Comparez la somme des deux hausses individuelles de la perte sur les copies ultérieures à la hausse obtenue lorsque les deux têtes sont supprimées simultanément. Qu'indique cette comparaison sur la manière dont les têtes se répartissent le travail ?
    1. Quelles limites du :numref:`tab_induction-evidence` l'ablation par la moyenne lève-t-elle, et lesquelles subsistent ?
   :exlabel:`ex_what-attention-computes-circuit-ablation`

<!--en:88d071d9-->
1. [code] **K-composition dans les poids.** ● L'appariement de la tête d'induction fonctionne parce que le circuit QK du bloc 2 lit ce que le circuit OV du bloc 1 a écrit dans le flux.
    1. Pour chaque couple formé d'une tête $m$ du bloc 1 et d'une tête $m'$ du bloc 2 de `model_two`, calculez la matrice $64 \times 64$
       $$\mathbf{E}\, \mathbf{W}_{\mathrm{QK}}^{2m'}\, \mathbf{W}_{\mathrm{OV}}^{1m}\, \mathbf{E}^\top,$$
       dont le coefficient $(a, b)$ évalue un jeton de requête $a$ face à une clé dont le prédécesseur était $b$. Mesurez la fraction des lignes dont le plus grand coefficient se trouve sur la diagonale, comme le fait le test de copie de l':eqref:`eq_copy-matrix`.
    1. Comparez avec le chemin direct $\mathbf{E}\,
       \mathbf{W}_{\mathrm{QK}}^{2m'}\, \mathbf{E}^\top$ des mêmes têtes du bloc 2. Quels couples de têtes portent l'appariement, et concordent-ils avec les scores fondés sur l'attention de `head_scores` ?
    1. Ce calcul ignore la rotation appliquée par RoPE à l'intérieur du circuit QK. Intégrez la rotation relative $\mathbf{R}_{j-i}$ pour un décalage fixe, et vérifiez si le faire au décalage $-23$ modifie le classement des couples.
   :exlabel:`ex_what-attention-computes-k-composition`

<!--en:d7c763f0-->
1. [code] **Une tête qui effectue un pas de gradient.** ● Les têtes d'induction apprennent à partir du contexte par copie. Un modèle peut aussi inférer une règle à partir d'exemples étiquetés présents dans son contexte. Considérons une séquence contenant des couples $(\mathbf{x}_i,
   y_i)$, $i = 1, \ldots, n$, où les $\mathbf{x}_i \in
   \mathbb{R}^p$ suivent une loi normale centrée réduite et $y_i = \mathbf{w}^\top \mathbf{x}_i$ pour un vecteur $\mathbf{w}$ tiré à neuf à chaque séquence, suivis d'une requête $\mathbf{x}_q$ dont l'étiquette doit être prédite.
    1. Montrez qu'un pas de descente de gradient sur $\frac{1}{2}\sum_i (y_i -
       \mathbf{w}^\top \mathbf{x}_i)^2$, partant de $\mathbf{w} =
       \mathbf{0}$ avec un taux d'apprentissage $\eta$, prédit $\hat{y}_q = \eta
       \sum_i y_i\, \mathbf{x}_i^\top \mathbf{x}_q$. Interprétez cette expression comme une attention sans softmax : qu'est-ce qui joue le rôle de la requête, des clés et des valeurs ? Comparez avec l'attention linéaire de la :numref:`sec_windowed-linear-attention` munie de l'application de caractéristiques $\phi(\mathbf{x}) = \mathbf{x}$.
    1. Associez à chaque exemple le jeton $\mathbf{z}_i = [\mathbf{x}_i; y_i] \in
       \mathbb{R}^{p+1}$ et à la requête le jeton $\mathbf{z}_q =
       [\mathbf{x}_q; 0]$. Choisissez les applications de requête, de clé et de valeur d'une tête sans softmax afin que sa sortie sur le jeton de requête soit $\hat{y}_q$. Pourquoi est-il sans importance que le jeton de requête porte également son attention sur lui-même ? Implémentez cette tête et vérifiez-la face au pas de gradient. Les poids de la tête dépendent-ils de $\mathbf{w}$ ?
    1. Pour $\eta = 1/n$, montrez que ce pas donne $\mathbf{w}_1 =
       \big(\frac{1}{n}\sum_i \mathbf{x}_i \mathbf{x}_i^\top\big)
       \mathbf{w}$ et que $\mathbb{E}\,\|\mathbf{w}_1 - \mathbf{w}\|^2 =
       \frac{p+1}{n}\|\mathbf{w}\|^2$. Indication : pour un vecteur $\mathbf{x}$ suivant une loi normale centrée réduite, $\mathbb{E}[(\mathbf{x}^\top \mathbf{w})^2
       \|\mathbf{x}\|^2] = (p+2)\|\mathbf{w}\|^2$. Déduisez-en que l'erreur quadratique moyenne en espérance de $\hat{y}_q$, rapportée à la variance de $y_q$, vaut $(p+1)/n$.
    1. Pour $p = 8$, mesurez l'erreur relative sur 500 séquences pour $n =
       10$, 100 et 1000 et comparez-la à la prédiction théorique $9/n$. Pour $n =
       10$, comment cette tête se comporte-t-elle par rapport à une prédiction constamment nulle ?
   :exlabel:`ex_what-attention-computes-in-context-regression`

<!--en:dabe3f69-->
1. [extended] **Têtes d'induction sur du texte.** ●● :citet:`Olsson.Elhage.Nanda.ea.2022` relient la formation des têtes d'induction dans les modèles de langage à un gain abrupt d'apprentissage en contexte, mesuré par la baisse de la perte entre les premières et les dernières positions du contexte. Testez cette hypothèse sur le modèle au niveau de l'octet de la :numref:`subsec_pos-experiment`.
    1. Entraînez `d2l.TinyCharLM` avec `pos='rope'` sur les octets de WikiText-103 de la :numref:`subsec_pos-experiment` en 30 cycles de 100 pas de `d2l.train_steps`. Après chaque cycle, enregistrez deux grandeurs. La première est le plus grand score sur la cible d'induction d'une tête du bloc 2, évalué sur des séquences aléatoires répétées tirées dans le vocabulaire du texte avec des longueurs de motifs de 16 à 32 et calculé via `head_scores`. La seconde est le gain en contexte, égal à la perte de validation aux positions cibles 0 à 15 moins celle aux positions 96 à 127.
    1. Tracez ces deux grandeurs en fonction du pas d'entraînement. Le score d'induction et le gain en contexte augmentent-ils dans la même fenêtre ?
    1. Après l'entraînement, supprimez avec `ablate` les têtes du bloc 2 présentant les meilleurs scores d'induction, puis mesurez à nouveau le gain en contexte et la perte de validation. Quelle part du gain ces têtes portent-elles ?
    1. Les séquences aléatoires répétées ne possèdent aucune structure hormis la répétition, tandis qu'un texte répète des mots et des syntagmes à des distances irrégulières. Lesquels de vos résultats changeraient si le texte ne contenait aucun mot répété, et pourquoi ?
   :exlabel:`ex_what-attention-computes-text`

<!--en:03980222-->
[Discussions](https://d2l.discourse.group/t/36773)

<!--en:9e19b826-->
Circuits d'attention : flux résiduel, décomposition QK/OV et têtes d'induction<br>**flux résiduel · circuits QK et OV · trigrammes à saut · têtes d'induction à deux couches · ablation causale de têtes · apprentissage en contexte**

<!--en:1bfbdb4d-->
::: {.slide title="Pourquoi les cartes thermiques d'attention ne suffisent pas à expliquer une tête"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:fb9908ea-->
- **Un raccourci positionnel peut imiter la récupération :** un modèle à 1 bloc entraîné sur des séquences de 64 jetons répétant un motif aléatoire de 32 jetons atteint **$100\%$ d'exactitude** sur la seconde copie en regardant $31$ positions en arrière.

<!--en:10bc21cc-->
- **Le test en période 24 révèle l'illusion :** évalué sur des motifs de 24 jetons, son exactitude s'effondre à **$1.6\%$ (niveau du hasard)** car ses têtes restent figées aveuglément sur le décalage $-31$.

<!--en:52559156-->
::: {.slide title="Décomposer la sortie multi-têtes en une somme sur les têtes"}

<!--en:04d93862-->
[Décomposition additive par tête]{.kicker}

<!--en:fb205b2d-->
- Partitionner $\mathbf{W}_o \in \mathbb{R}^{d \times H d_h}$ en $H$ tranches de colonnes $\mathbf{W}_o^m \in \mathbb{R}^{d \times d_h}$ réécrit l'attention multi-têtes comme une somme de $H$ mises à jour indépendantes :
  $$\sum_{m=1}^H \mathbf{W}_o^m \mathbf{u}_m = \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^m\,\big(\mathbf{W}_o^m \mathbf{W}_v^m\big)\,\mathbf{h}_j$$

<!--en:fe47a2e6-->
- **Seul compte le produit $\mathbf{W}_o^m \mathbf{W}_v^m$ :** la projection de valeurs $\mathbf{W}_v^m$ et la tranche de sortie $\mathbf{W}_o^m$ n'agissent qu'à travers leur produit de rang $d_h$.

<!--en:2cc4a47a-->
::: {.slide title="Chaque tête se résume à deux matrices de rang d_h : QK et OV"}

<!--en:8475a0cd-->
[Circuits QK et OV]{.kicker}

<!--en:4a6019dd-->
- Chaque tête d'attention de largeur $d_h$ est entièrement spécifiée par deux matrices $d \times d$ de rang $\le d_h$ (Elhage et al., 2021) :
  $$\mathbf{W}_{\mathrm{QK}} = \mathbf{W}_q^\top \mathbf{W}_k, \qquad \mathbf{W}_{\mathrm{OV}} = \mathbf{W}_o \mathbf{W}_v$$

<!--en:5eeec445-->
- **Circuit QK ($\mathbf{W}_{\mathrm{QK}}$) :** forme bilinéaire régissant *où* la tête porte son attention ($\alpha_{ij}$).

<!--en:8c094dee-->
- **Circuit OV ($\mathbf{W}_{\mathrm{OV}}$) :** opérateur linéaire régissant *quel* vecteur $\mathbf{W}_{\mathrm{OV}}\mathbf{h}_j$ est ajouté à la destination $i$.

<!--en:f02695e8-->
::: {.slide title="Le flux résiduel comme bus de communication partagé"}

<!--en:50f47a36-->
[Le flux résiduel]{.kicker}

<!--en:40e02f78-->
- À partir du plongement de jeton $\mathbf{h}_i^{(0)} = \mathbf{e}_{x_i}$, chaque bloc $\ell = 1, \ldots, N$ ajoute les sorties de ses têtes directement au vecteur courant à la position $i$ :
  $$\mathbf{h}_i^{(\ell)} = \mathbf{h}_i^{(\ell-1)} + \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^{\ell m}\,\mathbf{W}_{\mathrm{OV}}^{\ell m}\,\mathbf{h}_j^{(\ell-1)}$$

<!--en:27aba8c1-->
- **Canal partagé de lecture et d'écriture :** chaque tête lit des sous-espaces de $\mathbf{h}^{(\ell-1)}$ via ses circuits QK et OV et réinjecte son résultat dans $\mathbf{h}^{(\ell)}$, jusqu'aux logits de sortie liés $\mathbf{z}_i = \mathbf{E}\,\mathbf{h}_i^{(N)}$.

<!--en:19d34c3d-->
![Chaque tête lit les flux résiduels antérieurs via son circuit QK et écrit de façon additive via son circuit OV.](../img/mdl-attention-residual-stream.svg){.nostretch width=100%}

<!--en:d2c382f2-->
::: {.slide title="Ce que peuvent exprimer 0 et 1 couche d'attention"}

<!--en:f7765c9c-->
[Expressivité selon la profondeur]{.kicker}

<!--en:9453bd78-->
- Développer le flux résiduel pour $N = 1$ fait apparaître un terme de bigramme à 0 couche et des termes de trigrammes à saut à 1 couche :
  $$\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i} + \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^m\,\mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^m\,\mathbf{e}_{x_j}$$

<!--en:16e7e78b-->
- **Zéro bloc ($N = 0$) :** table symétrique $\mathbf{E}\mathbf{E}^\top$, incapable d'exprimer des cycles asymétriques.

<!--en:059fe3a8-->
- **Un bloc ($N = 1$) :** trigrammes à saut $x_j \ldots x_i \to x_{\textrm{next}}$, mais **incapable** de compléter un motif inédit $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}] \to [\mathrm{B}]$ car la clé de $[\mathrm{B}]$ ignore tout de son prédécesseur $[\mathrm{A}]$.

<!--en:cf3141ad-->
::: {.slide title="Deux couches forment une tête d'induction par K-composition"}

<!--en:b7379725-->
[Le circuit d'induction à deux couches]{.kicker}

<!--en:d1b9888c-->
- Compléter $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ $\to$ $[\mathrm{B}]$ exige **deux couches se composant par la voie des clés, ou K-composition** :

<!--en:cae5455d-->
- **Couche 1, tête de jeton précédent :** exploite la préférence de décalage RoPE pour regarder $1$ pas en arrière ($j - 1$) et écrit $\mathbf{W}_{\mathrm{OV}}^{1}\,\mathbf{e}_{[\mathrm{A}]}$ dans le flux résiduel $\mathbf{h}_j^{(1)}$ à la position $j$ de $[\mathrm{B}]$.

<!--en:e2490500-->
- **Couche 2, tête d'induction :** son circuit QK apparie la requête courante $\mathbf{e}_{[\mathrm{A}]}$ à cette caractéristique de clé écrite dans $\mathbf{h}_j^{(1)}$ ($\mathbf{e}_{[\mathrm{A}]}^\top \mathbf{W}_{\mathrm{QK}}^{2}\mathbf{W}_{\mathrm{OV}}^{1}\mathbf{e}_{[\mathrm{A}]}$), et son circuit OV copie $x_j = [\mathrm{B}]$ dans les logits de sortie.

<!--en:aa649f97-->
![Un circuit d'induction à deux couches compose une tête de jeton précédent en couche 1 avec une tête d'appariement et de copie en couche 2.](../img/mdl-attention-induction-circuit.svg){.nostretch width=100%}

<!--en:5331eb5f-->
::: {.slide title="Banc d'essai synthétique : motifs aléatoires répétés"}

<!--en:49023aac-->
[Isoler la récupération en contexte]{.kicker}

<!--en:2a268c83-->
La descente de gradient découvre-t-elle ce circuit ? Chaque séquence répète un motif aléatoire de longueur $L \in [L_{\min}, L_{\max}]$ sur $64$ jetons :

<!--en:9f9025b6-->
- **Première copie imprévisible ($t \le L$) :** chaque motif étant inédit, la première période reste au niveau du hasard (entropie croisée $\log 64 \approx 4.16\text{ nats}$, exactitude $1/64 \approx 1.6\%$). Il en va de même du jeton de redémarrage en $t = L$, car rien ne s'est encore répété.

<!--en:2fcd1fab-->
- **Copies suivantes prévisibles ($t > L$) :** dès que le motif se répète, chaque jeton peut être prédit à partir du contexte en retrouvant l'occurrence antérieure.

<!--en:8bda1cd7-->
::: {.slide title="Piège : le raccourci positionnel à décalage fixe"}

<!--en:03853197-->
[Pourquoi une période fixe trompe l'évaluation]{.kicker}

<!--en:cf794029-->
Que se passe-t-il lorsqu'on entraîne un modèle à **un bloc** (`num_blks=1, bias=True`) sur des séquences à période *fixe* $L = 32$ ?

<!--en:0f4800bc-->
**Écueil mécaniste :** pour $L = 32$, le modèle à 1 bloc atteint une exactitude de $1.00$ (environ $0.1\text{ nats}$) en utilisant des requêtes et clés de biais constants sous RoPE pour porter son attention uniquement sur le décalage fixe $j - i = -31$. Évalué sur la période $L = 24$ (cible au décalage $-23$), ses têtes placent encore plus de $0.9$ de leur masse au décalage $-31$ et l'exactitude s'effondre à $0.02$, soit le niveau du hasard.

<!--en:3fc4e0a1-->
::: {.slide title="Des périodes variables imposent une induction fondée sur le contenu"}

<!--en:6b1f0238-->
[Expérience à 1 bloc face à 2 blocs]{.kicker}

<!--en:83be1b7a-->
Tirer la période uniformément dans $L \in \{16, \ldots, 32\}$ à chaque séquence détruit tout raccourci à décalage fixe. On entraîne trois modèles à 2 blocs et un témoin à 1 bloc (`bias=False`) pendant $5{,}000$ pas d'Adam :

<!--en:cb4da30b-->
- **Deux blocs résolvent la récupération :** les trois graines à 2 blocs passent sous $1\text{ nat}$ entre les pas $1{,}000$ et $3{,}000$, atteignant environ $0.2$–$0.4\text{ nats}$ et plus de $90\%$ d'exactitude sur les copies ultérieures.

<!--en:ab685f42-->
- **Un bloc échoue :** le témoin à 1 bloc plafonne au-dessus de $3.5\text{ nats}$ (environ $10\%$ d'exactitude) ; tout ce qu'il peut faire est d'amplifier l'ensemble unigramme des jetons apparus dans le préfixe.

<!--en:035588c3-->
::: {.slide title="Transition de phase lors de la formation des têtes d'induction"}

<!--en:e7406901-->
[Dynamique d'entraînement]{.kicker}

<!--en:3476cd74-->
- **Chute abrupte de la perte :** pendant bien plus d'un millier de pas, le modèle à 2 blocs stagne sur un plateau proche de $4\text{ nats}$, à peine sous le hasard ; dès que la sortie OV du bloc 1 s'aligne sur le circuit QK du bloc 2, la perte sur les copies ultérieures plonge de plus de $3\text{ nats}$.

<!--en:3fccc64c-->
- **Effet secondaire sur la première copie :** la perte sur la première copie *remonte* légèrement au-dessus de $\log 64 \approx 4.16$ exactement lors de la transition de phase : une fois l'induction activée, un jeton qui se répète par hasard au sein de la première période conduit le modèle à prédire son successeur précédent.

<!--en:d6b70a45-->
::: {.slide title="Niveau de preuve 1 : inspecter les cartes thermiques d'attention"}

<!--en:a33ee4fe-->
[Motifs d'activation]{.kicker}

<!--en:c2c76712-->
- Évaluer `model_two` sur une séquence de test de période $L = 24$ révèle deux signatures géométriques distinctes entre les deux blocs :

<!--en:7ece2c6d-->
- **Bloc 1, ligne supérieure :** plusieurs têtes forment une bande sous-diagonale en $j = i - 1$, caractéristiques des **têtes de jeton précédent**.

<!--en:92758ec7-->
- **Bloc 2, ligne inférieure :** dès que la seconde copie commence en $i \ge 24$, les quatre têtes forment une bande diagonale parallèle en $j = i + 1 - L = i - 23$, caractéristiques des **têtes d'induction**.

<!--en:4e7cc7bd-->
::: {.slide title="Quantifier les scores de jeton précédent et d'induction" layout="tall-output"}

<!--en:d8f4914a-->
[Métriques d'attention agrégées]{.kicker}

<!--en:0db6a195-->
`head_scores` calcule la moyenne du poids d'attention de chaque tête sur le jeton précédent ($j = i - 1$) et sur la cible d'induction variable ($j = i + 1 - L$ pour $i \ge L$) sur $256$ séquences avec $L \in \{16, \ldots, 32\}$ :

<!--en:88a56f13-->
- **Division nette du travail :** dans chaque exécution, le bloc 1 compte $1$ à $3$ têtes de jeton précédent (scores d'environ $0.3$ à $0.99$) et un score d'induction d'au plus $0.02$, tandis que les têtes du bloc 2 concentrent jusqu'à $\approx 0.6$ de leur masse directement sur la cible mobile $i + 1 - L$ (contre $\approx 0.025$ au hasard uniforme).

<!--en:5d95262c-->
::: {.slide title="Niveau de preuve 2 : lire la matrice de copie OV"}

<!--en:2c4e4ec6-->
[Analyse des circuits dans l'espace des poids]{.kicker}

<!--en:c01b2198-->
- Porter l'attention sur la position $j$ ne prédit le jeton $x_j$ que si le circuit OV du bloc 2 amplifie le logit de $x_j$ :
  $$C_{ab} \stackrel{\textrm{def}}{=} \mathbf{e}_b^\top \mathbf{W}_{\mathrm{OV}}\,\bar{\mathbf{h}}_a$$

<!--en:e96216e6-->
- **Signature de la copie :** si le circuit OV copie l'identité du jeton, le plus grand coefficient de la ligne $a$ se situe sur la diagonale ($b = a$) pour près de $100\%$ des $64$ jetons (contre $1/64 \approx 0.02$ à l'initialisation aléatoire).

<!--en:586f71ce-->
::: {.slide title="Résultats de la matrice de copie OV et deux subtilités clés" layout="tight"}

<!--en:d10a7fc2-->
[Résultats de l'inspection des poids]{.kicker}

<!--en:f9c0b043-->
- **Subtilité 1, flux face aux plongements :** la matrice OV du bloc 2 copie presque parfaitement (part diagonale de $0.9$ à $1.0$) sur le flux du bloc 1 $\bar{\mathbf{h}}_a$, mais de façon moins fiable (de $0.3$ à près de $1.0$) sur les plongements bruts $\mathbf{e}_a$ ; le bloc 2 lit aussi des caractéristiques transformées par les circuits OV du bloc 1 (**V-composition**).

<!--en:56a41d84-->
- **Subtilité 2, copier $\neq$ récupérer :** le modèle à 1 bloc possède *lui aussi* une matrice de copie OV quasi diagonale (part $\approx 1.00$), mais n'obtient que $10\%$ d'exactitude car son circuit QK ne parvient pas à localiser la cible.

<!--en:11ee6dbd-->
::: {.slide title="Niveau de preuve 3 : ablations causales de têtes"}

<!--en:698dec90-->
[Interventions sur les composants]{.kicker}

<!--en:550489bb-->
Une corrélation dans les cartes d'attention ou les poids n'implique pas une relation causale. Pour tester quelles têtes sont causalement nécessaires, `ablate` annule la tranche de projection de sortie $\mathbf{W}_o^m$ des têtes sélectionnées :

<!--en:dbe88289-->
- **Suppression additive exacte :** comme le bloc $\ell$ ajoute $\sum_{m=1}^H \mathbf{W}_o^m \mathbf{u}_m$ au flux résiduel, annuler $\mathbf{W}_o^m$ supprime la contribution de la tête $m$ tout en laissant intactes toutes les autres têtes.

<!--en:1bf71c52-->
- **Protocole expérimental :** dans le bloc 1, on compare la suppression des têtes de jeton précédent (score $> 0.2$) à celle de toutes les *autres* têtes du bloc 1 ; dans le bloc 2, on supprime cumulativement les $k \in \{1, 2, 3, 4\}$ principales têtes d'induction.

<!--en:dbf62909-->
::: {.slide title="Résultats d'ablation : nécessité, redondance et surprises" layout="tall-output"}

<!--en:9396f57c-->
[Interprétation des interventions]{.kicker}

<!--en:4e79ed2a-->
- **1. Les têtes de jeton précédent du bloc 1 sont nécessaires :** les supprimer fait chuter l'exactitude de plus de $0.9$ à moins de $0.2$.

<!--en:ec1d9ea7-->
- **2. Surprise : les têtes « inertes » du bloc 1 sont elles aussi nécessaires :** les supprimer fait passer l'exactitude sous $0.15$, car le circuit de copie OV du bloc 2 s'appuie sur leur transformation du flux, et la mise à zéro décale aussi les normes hors distribution.

<!--en:7e284b42-->
- **3. Redondance du bloc 2 :** supprimer uniquement la plus forte tête d'induction laisse l'exactitude entre $0.7$ et $0.9$ ; les quatre têtes du bloc 2 se partagent le travail d'induction et doivent être supprimées ensemble pour retomber au hasard.

<!--en:feb78033-->
::: {.slide title="Apprentissage en contexte : généraliser à des motifs inédits"}

<!--en:aa006219-->
[Complétion de motifs en une exposition]{.kicker}

<!--en:0f3c7333-->
- Avec $64^{24} \approx 2.2 \times 10^{43}$ motifs possibles de longueur $24$, aucun motif de test n'a jamais été vu à l'entraînement, et toutes les transitions de jetons sont équiprobables a priori.

<!--en:33c9b25f-->
- **Première copie ($t < 24$) :** l'exactitude reste au niveau de base du hasard $1/64 \approx 0.016$.

<!--en:d253f70d-->
- **Seconde copie ($t \ge 25$) :** bondit aussitôt à environ $0.8$ puis au-dessus de $0.90$ en quelques positions, à partir d'une *unique* exposition en contexte (au point exact de redémarrage $t = 24$, l'appariement par le contenu n'a pas encore rencontré de jeton répété).

<!--en:51737fdf-->
::: {.slide title="Disséquer l'erreur résiduelle : les jetons répétés"}

<!--en:2362901c-->
[Au-delà de l'appariement sur un seul jeton]{.kicker}

<!--en:1e62e7eb-->
Pourquoi l'exactitude après le redémarrage plafonne-t-elle à quelques points de $100\%$ ? Lorsqu'un jeton apparaît $K > 1$ fois au sein du motif de longueur $L$ avec des successeurs différents, l'appariement sur le seul jeton courant est ambigu :

<!--en:a5c9ca9c-->
Sur les jetons uniques du motif ($K = 1$, $70\%$ des positions), `model_two` atteint **$0.97$ à $1.00$ d'exactitude** ; sur les jetons répétés ($K > 1$, $30\%$ des positions), il atteint environ **$0.7$ à $0.9$**, dépassant la référence uniforme à un seul jeton de $0.47$ en combinant le contexte de préfixe multi-jetons et les préférences de distance RoPE.

<!--en:798a8699-->
::: {.slide title="Descente de gradient en contexte par attention linéaire"}

<!--en:164612c3-->
[Au-delà de la copie]{.kicker}

<!--en:799acb9d-->
- Une unique tête d'attention linéaire peut aussi exécuter **un pas de descente de gradient** sur une tâche de régression en contexte $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^n$ (Oswald et al., 2023) :
  $$\mathbf{w}_1 = \eta \sum_{i=1}^n y_i\,\mathbf{x}_i \;\Longrightarrow\; \hat{y}_q = \sum_{i=1}^n (\mathbf{x}_q^\top \mathbf{x}_i)\,(\eta y_i)$$

<!--en:1beea685-->
- Empaqueter les exemples sous la forme $\mathbf{z}_i = [\mathbf{x}_i; y_i]$ et la requête sous la forme $\mathbf{z}_q = [\mathbf{x}_q; 0]$ calcule $\hat{y}_q$ en une seule passe avant sans mettre à jour les poids du modèle.

<!--en:3dc26334-->
::: {.slide title="Hiérarchie des preuves mécanistes"}

<!--en:2f9a0648-->
[Méthodologie d'interprétabilité]{.kicker}

<!--en:ef6d62ff-->
L'étude des têtes d'induction illustre pourquoi établir ce que calcule un circuit exige une hiérarchie de preuves à plusieurs niveaux :

<!--en:2afb821a-->
| Sonde diagnostique | Niveau de preuve | Ce qu'elle établit | Question ouverte / limite |

<!--en:165f6123-->
| **1. Perte sur les copies ultérieures** | Comportemental | Deux blocs résolvent la répétition à période variable ; un seul ne le peut pas | N'identifie ni composant interne ni algorithme |

<!--en:198df1a6-->
| **2. Changement de période ($32$ $\to$ $24$)** | Intervention sur l'entrée | Révèle le raccourci à décalage fixe $-31$ du modèle à 1 bloc | Modifie la distribution d'entrée en même temps que la sonde |

<!--en:ece3421d-->
| **3. Scores des têtes d'attention** | Sonde d'activation | Le bloc 1 regarde en $i-1$ ; le bloc 2 regarde en $i+1-L$ | Montre *où* regardent les têtes, non *ce que* transmettent leurs valeurs |

<!--en:d67fa1b7-->
| **4. Matrice de copie OV ($\mathbf{C}$)** | Poids + flux | Le circuit OV du bloc 2 amplifie le logit du jeton consulté | Également diagonale ($\approx 1.00$) dans le témoin à 1 bloc qui échoue |

<!--en:3fbcb68d-->
| **5. Ablation zéro / moyenne** | Intervention causale | Les deux groupes du bloc 1 et les têtes du bloc 2 sont causalement requis | L'ablation zéro décale les normes du flux, à vérifier par ablation moyenne |

<!--en:cb69810b-->
::: {.slide title="Vérification des acquis : circuits, composition et puits"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:46d623a0-->
Trois questions sur les circuits QK/OV et les interventions mécanistes :

<!--en:e0190e48-->
1. **Q-, K- et V-composition :** lorsqu'une tête du bloc 2 calcule le score $\mathbf{h}_i^{(1)\top}\mathbf{W}_{\mathrm{QK}}^{2}\mathbf{h}_j^{(1)}$, pourquoi le circuit d'induction repose-t-il sur la **K-composition** ($\mathbf{e}_{x_i}^\top \mathbf{W}_{\mathrm{QK}}^{2} \mathbf{W}_{\mathrm{OV}}^{1} \mathbf{e}_{x_{j-1}}$) plutôt que sur la Q-composition ?

<!--en:be054e6e-->
2. **Puits d'attention :** dans les LLM préentraînés, de nombreuses têtes placent $> 80\%$ de leur poids d'attention sur le tout premier jeton (`<bos>`) pour presque toutes les requêtes. Quelles deux grandeurs faut-il mesurer avant d'affirmer que `<bos>` porte une information sémantique cruciale ?

<!--en:80a9ac2a-->
3. **Cycles de bigrammes sans bloc :** pourquoi un modèle à 0 bloc muni de logits de plongement et sortie liés $\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i}$ ne peut-il jamais faire de `t` $\to$ `h` $\to$ `e` $\to$ `␣` $\to$ `t` le meilleur successeur prédit de chaque jeton ?

<!--en:557b98b6-->
**Réponses :**

<!--en:cb459024-->
1. Parce que la requête à la destination $i$ est le jeton courant $x_i = [\mathrm{A}]$ lui-même ($\mathbf{e}_{x_i}$), tandis que la *clé* à la position source $j$ ($x_j = [\mathrm{B}]$) doit contenir la sortie OV du bloc 1 encodant que son prédécesseur était $x_{j-1} = [\mathrm{A}]$.

<!--en:5f082b48-->
2. (1) La norme du vecteur de sortie OV $\|\mathbf{W}_{\mathrm{OV}}\mathbf{h}_{\langle\mathrm{bos}\rangle}\|$ (quasi nulle pour un **puits d'attention** absorbant la masse softmax inutilisée), et (2) la variation de la perte lors de l'ablation de la tête.

<!--en:03759624-->
3. Pour que $b \neq a$ dépasse l'auto-logit $\mathbf{e}_a^\top\mathbf{e}_a$ de $a$, l'inégalité de Cauchy-Schwarz impose $\|\mathbf{e}_b\| > \|\mathbf{e}_a\|$, ce qui ne peut être vérifié tout le long d'un cycle fermé $\|\mathbf{e}_{\texttt{t}}\| < \|\mathbf{e}_{\texttt{h}}\| < \|\mathbf{e}_{\texttt{e}}\| < \|\mathbf{e}_{\texttt{␣}}\| < \|\mathbf{e}_{\texttt{t}}\|$.

<!--en:983eec02-->
::: {.slide title="Résumé : circuits d'attention et têtes d'induction"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:aeaee6e3-->
| Concept / circuit | Expression mathématique | Rang / profondeur requis | Rôle mécaniste dans les modèles séquentiels |

<!--en:1e60822f-->
| **Circuit QK** | $\mathbf{W}_{\mathrm{QK}} = \mathbf{W}_q^\top \mathbf{W}_k$ (ou $\mathbf{W}_q^\top \mathbf{R}_{j-i}\mathbf{W}_k$) | Rang $\le d_h$ ($d \times d$) | Détermine *où* une tête porte son attention ($\alpha_{ij}$) |

<!--en:fdced10b-->
| **Circuit OV** | $\mathbf{W}_{\mathrm{OV}} = \mathbf{W}_o \mathbf{W}_v$ | Rang $\le d_h$ ($d \times d$) | Détermine *quel* vecteur $\mathbf{W}_{\mathrm{OV}}\mathbf{h}_j$ est écrit à la destination $i$ |

<!--en:c27e0c05-->
| **Flux résiduel** | $\mathbf{h}_i^{(\ell)} = \mathbf{h}_i^{(\ell-1)} + \sum_{m, j \le i} \alpha_{ij}^{\ell m}\mathbf{W}_{\mathrm{OV}}^{\ell m}\mathbf{h}_j^{(\ell-1)}$ | Bus vectoriel partagé de largeur $d$ | Permet aux couches suivantes de lire et composer les sorties antérieures |

<!--en:de8c0681-->
| **Trigramme à saut** | $\mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^m\,\mathbf{e}_{x_j}$ pondéré par $\alpha_{ij}^m$ | $N = 1$ couche d'attention | Met en œuvre $x_j \ldots x_i \to x_{\textrm{next}}$ et la copie d'un jeton |

<!--en:e6cb6b33-->
| **Circuit d'induction** | K-composition $\mathbf{e}_{x_i}^\top \mathbf{W}_{\mathrm{QK}}^{2m'} \mathbf{W}_{\mathrm{OV}}^{1m} \mathbf{e}_{x_{j-1}}$ | **$N \ge 2$ couches d'attention** | Complète des motifs inédits en contexte $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ $\to$ $[\mathrm{B}]$ |

<!--en:e0c67418-->
| **Matrice de copie et ablation** | $C_{ab} = \mathbf{e}_b^\top \mathbf{W}_{\mathrm{OV}}\bar{\mathbf{h}}_a$ ; mise à zéro ou moyenne de $\mathbf{W}_o^m$ | Poids + intervention | Distingue les vrais circuits causaux des puits d'attention et raccourcis |
