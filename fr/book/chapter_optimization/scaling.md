<!--en:5a3beed9-->
# Passage à l'échelle

<!--en:408dded7-->
Les réseaux de neurones sont mis au point à petite échelle puis déployés à grande échelle. Comme un préentraînement à plusieurs milliards de paramètres ne peut pas se permettre une recherche sur grille des taux d'apprentissage, les praticiens règlent les hyperparamètres sur un petit **modèle témoin** (proxy model) de la même famille architecturale avant de les transférer à l'échelle cible.

<!--en:4a3d2cb3-->
Sous la **paramétrisation standard** (SP) employée par défaut dans les frameworks d'apprentissage profond, où les poids de chaque couche sont initialisés avec une variance $1/\text{fan-in}$ et où toutes les couches partagent un unique taux d'apprentissage global $\eta$, le taux d'apprentissage optimal *ne se transfère pas lorsque la largeur du modèle varie*. Quand la largeur de couche $n$ augmente, un seul pas d'Adam modifie les pré-activations des couches cachées en $O(\eta n)$, car les $n$ termes du produit matrice-vecteur $\Delta\mathbf{W}\,\mathbf{h}$ s'alignent en signe avec les activations entrantes $\mathbf{h}$. Par conséquent, le taux d'apprentissage optimal dérive vers le bas à mesure que le modèle s'élargit.

<!--en:c36434dd-->
La **paramétrisation à mise à jour maximale** ($\mu\text{P}$, :citet:`Yang.Hu.2021,Yang.Hu.Babuschkin.ea.2022`) élimine cette dérive en adaptant le taux d'apprentissage et le multiplicateur de sortie de chaque couche selon la croissance de son fan-in et de son fan-out, garantissant ainsi que chaque couche cachée reçoit des mises à jour de caractéristiques en $\Theta(1)$ lorsque la largeur $n \to \infty$. Dans cette section, nous mesurons la dérive du taux d'apprentissage sous SP sur une plage de largeurs de MLP d'un facteur $64\times$ ($n = 128$ à $8{,}192$), établissons la règle d'échelle au premier pas, implémentons $\mu\text{P}$ et la contrôlons par la **vérification des coordonnées** (coordinate check) en un pas :cite:`Yang.Hu.Babuschkin.ea.2022,Dey.Anthony.Hestness.2024`, démontrons le transfert direct du taux d'apprentissage entre largeurs sans réétalonnage, puis étendons ces règles aux transformeurs, aux optimiseurs à norme spectrale et à la profondeur.

<!--en:bcccc463-->
## Taux d'apprentissage et largeur sous la paramétrisation standard

<!--en:af4af4fc-->
### Une famille de largeurs et la dérive du taux d'apprentissage

<!--en:7589d0a5-->
Considérons un MLP ReLU à trois couches cachées sur Fashion-MNIST dont la largeur cachée $n$ varie dans $\{128, 512, 2048, 8192\}$ (de $1.35 \times 10^5$ à $1.41 \times 10^8$ paramètres). Observons comment chaque matrice de poids évolue avec $n$ :

<!--en:1835b8eb-->
* **Couche d'entrée (`fc_in`, $784 \to n$) :** le fan-in est fixe ($784$), le fan-out croît avec $n$.

<!--en:f8c39e60-->
* **Couches cachées (`fc_h1`, `fc_h2`, $n \to n$) :** le fan-in et le fan-out croissent tous deux avec $n$.

<!--en:3875366a-->
* **Couche de lecture de sortie (`fc_out`, $n \to 10$) :** le fan-in croît avec $n$, le fan-out est fixe ($10$).

<!--en:c63cee1e-->
Sous la paramétrisation standard (SP), chaque matrice de poids est initialisée selon $\mathcal{N}(0, 1/\text{fan-in})$, les biais sont initialisés à zéro et tous les paramètres partagent un unique taux d'apprentissage Adam $\eta$. Aplatissons et normalisons d'abord les $60{,}000$ images d'entraînement de Fashion-MNIST sur l'accélérateur :

<!--en:7e2c9b92-->
Définissons ensuite `MLP(width)` avec les couches $784 \to n \to n \to n \to 10$, initialisées avec un écart-type $\text{fan-in}^{-1/2}$ et un unique taux d'apprentissage Adam pour tous les paramètres :

<!--en:f6247999-->
Afin de mesurer comment le taux d'apprentissage optimal varie avec la largeur $n$, `train_mlp` entraîne `arch(width)` pendant $400$ pas d'Adam ($b = 512$) et renvoie la perte moyenne sur les $50$ derniers pas (plafonnée à $2.5$ pour les exécutions divergentes) :

<!--en:e97b1233-->
Les fonctions auxiliaires `sweep`, `print_optimum` et `plot_sweep` évaluent `train_mlp` sur une grille de largeurs, de taux d'apprentissage et de graines, ajustent la pente log-log du taux d'apprentissage optimal $\eta^\star(n)$ en fonction de $n$ et tracent les courbes de perte moyennées sur les graines :

<!--en:cf023828-->
Exécutons maintenant `sweep` sur `MLP` pour les largeurs $n \in \{128, 512, 2048, 8192\}$ et $10$ taux d'apprentissage espacés logarithmiquement $\eta \in \{2^{-14}, \ldots, 2^{-5}\}$ sur deux graines partagées :

<!--en:5b165635-->
Sous la paramétrisation standard, les courbes de perte en U se décalent régulièrement vers la gauche à mesure que la largeur augmente : le taux d'apprentissage optimal chute d'un facteur $16$–$32\times$ (de $\sim 3.9 \times 10^{-3}$ pour la largeur $128$ à $\sim 1$–$2 \times 10^{-4}$ pour la largeur $8{,}192$, soit une pente log-log de $-0.7$ à $-0.8$). Appliquer directement le taux d'apprentissage optimal de la largeur $128$ au modèle de largeur $8{,}192$ le repousse très haut sur la branche droite instable de sa courbe, anéantissant l'avantage d'un nombre de paramètres $1{,}000\times$ plus élevé.

<!--en:73940d49-->
### Dérive du taux d'apprentissage optimal dès le premier pas d'Adam

<!--en:97b482bf-->
Pour comprendre pourquoi $\eta^\star$ doit diminuer avec la largeur $n$, considérons une matrice carrée de poids cachés $\mathbf{W} \in \mathbb{R}^{n \times n}$ qui envoie le vecteur d'activations $\mathbf{h} \in \mathbb{R}^n$ sur $\mathbf{z} = \mathbf{W}\mathbf{h}$. Comme $W_{ij} \sim \mathcal{N}(0, 1/n)$ est indépendant de $\mathbf{h}$ à l'initialisation, chaque coordonnée $z_i$ possède une variance en $\Theta(1)$ indépendante de $n$.

<!--en:f9c50bae-->
Pour un seul exemple dont le gradient rétropropagé en sortie est $\boldsymbol{\delta} = \partial \ell / \partial \mathbf{z}$, le gradient par rapport aux poids est le produit dyadique $\mathbf{G} = \boldsymbol{\delta}\mathbf{h}^\top$. Au pas $1$, la mise à jour corrigée du biais d'Adam vaut $\Delta\mathbf{W} = -\eta\,\operatorname{sign}(\mathbf{G}) = -\eta\,\operatorname{sign}(\boldsymbol{\delta})\operatorname{sign}(\mathbf{h})^\top$. Évalué sur le même vecteur d'activations $\mathbf{h}$, le décalage résultant de la pré-activation $z_i$ s'écrit

<!--en:9c11ca1e-->
où $\overline{|h|} = \frac{1}{n}\sum_{j=1}^n |h_j| = \Theta(1)$. Comme $\Delta W_{ij}$ est corrélé à $h_j$, les $n$ termes de la somme portent tous le même signe et s'additionnent de façon cohérente ($O(n)$) au lieu de se compenser comme des termes d'initialisation de signes aléatoires ($O(\sqrt{n})$). Pour maintenir la mise à jour des caractéristiques $(\Delta\mathbf{W}\,\mathbf{h})_i = \Theta(1)$ invariante par rapport à la largeur $n$, le taux d'apprentissage d'une matrice cachée de fan-in $n$ doit varier comme **$\eta \propto 1/n$** (pente log-log $-1$ ; la pente empirique de $-0.7$ à $-0.8$ sur le MLP complet traduit un compromis entre les matrices cachées $n \times n$ et la couche d'entrée ainsi que les biais à fan-in fixe).

<!--en:4f96f93f-->
## Paramétrisation à mise à jour maximale ($\mu\text{P}$)

<!--en:566a00a4-->
### Les règles d'échelle de $\mu\text{P}$

<!--en:3045c227-->
Plutôt que d'imposer un unique taux d'apprentissage global à des couches dont le fan-in évolue différemment, la **paramétrisation à mise à jour maximale** ($\mu\text{P}$, :citet:`Yang.Hu.2021,Yang.Hu.Babuschkin.ea.2022`) met chaque couche à l'échelle par rapport à une **largeur de base** de référence $n_{\text{base}}$ au moyen du **multiplicateur de largeur** $m = n / n_{\text{base}}$ (:numref:`tab_mup-rules`) :

<!--en:eeb982ac-->
1. **Poids d'entrée et biais ou normes 1D (fan-in fixe) :** conserver inchangés la variance initiale $1/\text{fan-in}$ et le taux d'apprentissage $\eta$.

<!--en:e7f61de5-->
2. **Matrices cachées (fan-in et fan-out $\propto n$) :** conserver la variance initiale $1/\text{fan-in} = 1/n$ et mettre à l'échelle le taux d'apprentissage d'Adam en **$\eta / m$**, de sorte que $(\eta / m)\,n\,\overline{|h|} = \eta\,n_{\text{base}}\,\overline{|h|} = \Theta(1)$ à toute largeur.

<!--en:7ed835f9-->
3. **Matrice de lecture de sortie (fan-in $\propto n$, fan-out fixe) :** comme $\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$ et $\mathbf{W}_{\text{out}}\,\Delta\mathbf{h}$ somment tous deux $n$ termes corrélés dans les logits de sortie, les éléments de $\mathbf{W}_{\text{out}}$ doivent être d'ordre $O(1/n)$ plutôt que $O(1/\sqrt{n})$. Fixer la variance d'initialisation non mise à l'échelle à $1/n_{\text{base}}$, multiplier les logits de sortie par **$1/m$** lors de la passe avant et maintenir le taux d'apprentissage d'Adam à $\eta$ garantit que les poids effectifs de sortie comme leurs mises à jour varient en $O(1/n)$, produisant des mises à jour de logits en $\Theta(1)$ à toute largeur.

<!--en:d90f09c6-->
:Règles de la paramétrisation à mise à jour maximale ($\mu\text{P}$) pour Adam par rapport à la largeur de base $n_{\textrm{base}}$, avec le multiplicateur de largeur $m = n/n_{\textrm{base}}$.

<!--en:6387d4da-->
| Groupe de paramètres | Variance initiale | Taux d'apprentissage Adam | Multiplicateur avant |

<!--en:7b26e829-->
| Poids d'entrée et tous les biais | $1/\textrm{fan-in}$ (biais à $0$) | $\eta$ | $1$ |

<!--en:61e6392f-->
| Matrices cachées ($n \times n$) | $1/\textrm{fan-in} = 1/n$ | $\eta / m$ | $1$ |

<!--en:eb55f245-->
| Lecture de sortie ($n \times d_{\text{out}}$) | $1/n_{\textrm{base}}$ | $\eta$ | $1/m$ |

<!--en:47f4466b-->
*(Fixer `base_width=8192` rend `MuMLP` identique à `MLP` à la plus grande largeur $n = 8{,}192$, ce qui permet une comparaison directe avec le balayage SP ci-dessus ; en production, `base_width` est fixé à la petite largeur du modèle témoin et $m > 1$ assure le passage à l'échelle vers le modèle cible.)*

<!--en:f9ef91fe-->
### Vérification des coordonnées et transfert du taux d'apprentissage

<!--en:a1745e33-->
Afin de contrôler une implémentation de $\mu\text{P}$ avant de lancer un balayage, la **vérification des coordonnées** :cite:`Yang.Hu.Babuschkin.ea.2022,Dey.Anthony.Hestness.2024` effectue un unique pas d'Adam sur les largeurs $n \in \{128, 256, \ldots, 8192\}$ et mesure l'activation absolue moyenne $\overline{|h_\ell|}$ de chaque couche à l'aide de `activations` et `coord_check` :

<!--en:e4399e60-->
Exécuter `coord_check` sur le `MLP` en paramétrisation standard pour sept largeurs $n \in \{128, 256, \ldots, 8192\}$ au taux d'apprentissage optimal `lr_128` de la largeur $128$ révèle une forte explosion des activations avec la largeur :

<!--en:f73ce608-->
Exécuter exactement le même `coord_check` en un pas sur `MuMLP` au taux d'apprentissage `lr_base` de la largeur de base confirme que $\mu\text{P}$ maintient les trois couches cachées ainsi que les logits de sortie invariants à travers les largeurs :

<!--en:c4ffb6a5-->
Sous SP (`MLP`), la couche $2$, la couche $3$ et les logits de sortie s'approchent respectivement d'une croissance en $O(n)$, $O(n^2)$ et $O(n^3)$ aux plus grandes largeurs (les logits augmentent d'un facteur d'environ $1{,}000\times$ entre la largeur $128$ et la largeur $8{,}192$ après un seul pas). Sous $\mu\text{P}$ (`MuMLP`), l'échelle des activations et des logits de chaque couche demeure plate sur l'ensemble des sept largeurs.

<!--en:331675f0-->
Répéter le balayage des taux d'apprentissage sur $400$ pas sous $\mu\text{P}$ confirme que le taux d'apprentissage optimal s'aligne sur toute la plage de largeurs de facteur $64\times$ :

<!--en:31e73122-->
Enfin, nous comparons la perte d'entraînement atteinte à la largeur $8{,}192$ lorsqu'on transfère le taux d'apprentissage réglé sur le modèle témoin étroit de largeur $128$ par rapport à un réglage direct à la largeur $8{,}192$, tant sous SP que sous $\mu\text{P}$ :

<!--en:27fd3c74-->
Sous $\mu\text{P}$, la pente log-log de $\eta^\star(n)$ s'effondre de $-0.7$ (ou plus raide sous SP) à une valeur proche de zéro (l'optimum se déplace d'au plus un pas de grille sur toute la plage de largeurs de facteur $64\times$) : transférer directement à la largeur $8{,}192$ le taux d'apprentissage réglé à la largeur $128$ n'entraîne qu'une sous-optimalité $\le 0.003$ nat (bien en deçà du bruit entre graines), contre une pénalité de $0.10\text{--}0.15$ nat sous SP.

<!--en:e827a369-->
## Extensions aux transformeurs et aux optimiseurs spectraux

<!--en:69e119cb-->
### Règles de $\mu\text{P}$ pour un transformeur

<!--en:268db817-->
Appliquer $\mu\text{P}$ à un transformeur tel que `TinyLM` (:numref:`subsec_tinylm`) de dimension de modèle $d$ et de multiplicateur de largeur $m = d / d_{\text{base}}$ suit exactement la même classification selon le fan-in et le fan-out, avec une règle supplémentaire pour les logits d'attention (:numref:`tab_mup-transformer`) : comme les vecteurs appris de requêtes et de clés s'alignent au cours de l'entraînement, leur produit scalaire $\mathbf{q}^\top\mathbf{k}$ sur la dimension de tête $d_k \propto d$ croît en $O(d_k)$, ce qui impose une mise à l'échelle de l'attention en $1/d_k$ (soit un facteur supplémentaire $1/\sqrt{m}$ par rapport à la normalisation standard en $1/\sqrt{d_k}$ :cite:`Yang.Hu.Babuschkin.ea.2022`).

<!--en:dce81039-->
:Règles de la paramétrisation à mise à jour maximale ($\mu\text{P}$) pour un transformeur sous Adam ($m = d/d_{\textrm{base}}$).

<!--en:5544c29e-->
| Composant | Raison de mise à l'échelle | Règle $\mu\text{P}$ |

<!--en:b2ca103d-->
| Plongements, biais 1D, échelles et décalages de LayerNorm | Fan-in fixe (table de correspondance ou opération élément par élément) | Taux d'apprentissage $\eta$ |

<!--en:b7eead8a-->
| Matrices internes des blocs (`qkv`, `proj`, `mlp1`, `mlp2`) | Fan-in et fan-out $\propto d$ | Taux d'apprentissage $\eta/m$, variance initiale $1/\text{fan-in}$ |

<!--en:bacec1e1-->
| Tête de lecture de sortie `head` | Fan-in $\propto d$, taille de vocabulaire $V$ fixe | Variance initiale $1/d_{\text{base}}$, logits $\times 1/m$, taux d'apprentissage $\eta$ |

<!--en:9233479a-->
| Scores d'attention par produit scalaire | Produit scalaire de vecteurs de taille $d_k$ alignés | Mettre les scores à l'échelle en $1/d_k$ (facteur supplémentaire $1/\sqrt{m}$) |

<!--en:0594f77c-->
| Branches résiduelles, lorsque la profondeur $L$ croît aussi | $L$ sorties de branches s'additionnent dans le flux résiduel | Multiplier chaque branche par $L_{\text{base}}/L$ (:numref:`subsec_scaling-depth`) |

<!--en:4f055d08-->
### La condition d'échelle spectrale et Muon

<!--en:b6a05429-->
Comme le montrent :citet:`Yang.Simon.Bernstein.2023`, toutes les règles de $\mu\text{P}$ peuvent être unifiées sous un seul principe de norme d'opérateur : pour une couche envoyant $\mathbf{h} \in \mathbb{R}^{d_{\text{in}}}$ avec $\|\mathbf{h}\|_2 = \Theta(\sqrt{d_{\text{in}}})$ sur $\mathbf{z} \in \mathbb{R}^{d_{\text{out}}}$ avec $\|\mathbf{z}\|_2 = \Theta(\sqrt{d_{\text{out}}})$, préserver des activations et des mises à jour en $\Theta(1)$ élément par élément exige que la matrice de poids $\mathbf{W}$ comme sa mise à jour $\Delta\mathbf{W}$ aient pour norme spectrale

<!--en:fa248568-->
Pour une matrice cachée carrée $n \times n$, l':eqref:`eq_spectral_condition` impose $\|\Delta\mathbf{W}\|_2 = \Theta(1)$. Sous Adam, une mise à jour de signes de rang $1$ vérifie $\|\Delta\mathbf{W}\|_2 = \Theta(\eta n)$, ce qui exige $\eta \propto 1/n$. Sous Muon (:numref:`sec_muon`), la mise à jour orthogonalisée $\mathrm{NS}_5(\cdot)$ est par construction de norme spectrale unitaire ; si elle est multipliée par $\sqrt{d_{\text{out}}/d_{\text{in}}}$ :cite:`Bernstein.2025`, son taux d'apprentissage se transfère directement d'une largeur à l'autre sans correction en $1/m$ (tandis que le facteur aligné sur AdamW $0.2\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$ de la :numref:`sec_muon` possède une norme spectrale en $\Theta(\eta\sqrt{n})$ et varie donc comme $\eta \propto 1/\sqrt{n}$ ; exercice :exref:`ex_scaling-spectral`).

<!--en:868a1b58-->
### Profondeur, décroissance des poids et taille finie

<!--en:9e0d2250-->
Jusqu'ici, nous n'avons fait varier que la largeur. Un véritable passage à l'échelle ajoute également des couches et, sous AdamW, la décroissance des poids doit accompagner ce que l'on fait subir au taux d'apprentissage. Ces deux aspects appellent chacun leur propre règle.

<!--en:dba6e1cd-->
Commençons par la profondeur. Dans un réseau de $L$ blocs résiduels, le flux résiduel est la somme des sorties de $L$ branches. Si chaque branche apporte une contribution en $\Theta(1)$, la somme croît avec $L$, tout comme l'effet d'un pas d'optimiseur puisque chaque bloc déplace la sortie. Le remède prend la même forme que le multiplicateur de logits : multiplier chaque branche résiduelle par $(L_{\text{base}}/L)^{\alpha}$. Deux exposants ont été proposés. Avec $\alpha = 1/2$, les sorties des branches s'additionnent comme des termes aléatoires indépendants, ce qu'elles sont à l'initialisation :cite:`Bordelon.Noci.Li.ea.2024,Yang.Yu.Zhu.ea.2024`. Avec $\alpha = 1$, elles s'additionnent comme des termes alignés, ce qu'elles deviennent une fois que l'entraînement les a corrélées. C'est précisément l'argument qui a donné $1/n$ et non $1/\sqrt{n}$ pour la couche de lecture. :citet:`Dey.Zhang.Noci.ea.2025` constatent que, dans les transformeurs, seul $\alpha = 1$ permet à chaque bloc de continuer à apprendre des caractéristiques lorsque $L$ augmente, et que le taux d'apprentissage se transfère alors en profondeur comme il le fait en largeur.

<!--en:b1564ca7-->
Vient ensuite la décroissance des poids. Sous AdamW, l'échelle de temps de décroissance $\tau = 1/(\eta\lambda)$ fixe la vitesse à laquelle les poids s'approchent de leur norme d'équilibre (:numref:`sec_adam`). Une règle qui divise le taux d'apprentissage d'une couche par $m$ sans toucher à $\lambda$ multiplie le temps $\tau$ de cette couche par $m$, de sorte que le modèle large n'est plus régularisé comme le petit modèle sur lequel il a été réglé. Un choix cohérent consiste à maintenir $\tau$ constant : multiplier $\lambda$ par $m$ partout où $\eta$ est divisé par $m$ :cite:`Wang.Aitchison.2025`.

<!--en:05fb4210-->
Enfin, toutes ces règles ne sont exactes qu'à la limite d'une taille infinie. Aux largeurs utilisées en pratique, l'optimum dérive encore légèrement ; dans notre propre balayage, il s'est déplacé d'un pas de grille. Un taux d'apprentissage transféré s'utilise donc idéalement comme centre d'un balayage resserré à la taille cible, et non comme substitut à tout balayage.

<!--en:30ac03ff-->
## Résumé

<!--en:21fa2891-->
Sous la paramétrisation standard (SP), un seul pas d'Adam modifie la sortie d'une couche cachée de fan-in $n$ en $\Theta(\eta n)$, ce qui fait dériver le taux d'apprentissage optimal $\eta^\star(n)$ vers le bas à mesure que le réseau s'élargit. La **paramétrisation à mise à jour maximale ($\mu\text{P}$)** met à l'échelle le taux d'apprentissage des matrices cachées en $1/m$ (où $m = n/n_{\text{base}}$), fixe la variance d'initialisation de la couche de sortie à $1/n_{\text{base}}$ tout en multipliant les logits par $1/m$, et normalise les scores d'attention des transformeurs par $1/d_k$, obtenant ainsi des mises à jour de caractéristiques en $\Theta(1)$ et un transfert direct du taux d'apprentissage entre largeurs. Une **vérification des coordonnées** en un pas contrôle, sur une progression géométrique de largeurs, que l'amplitude des activations de chaque couche reste plate après un pas d'optimiseur. Étendre le transfert d'hyperparamètres à un passage complet à l'échelle multiplie en outre les branches résiduelles par $L_{\text{base}}/L$ avec la profondeur et maintient constante l'échelle de temps de décroissance $\tau = 1/(\eta\lambda)$ d'AdamW lorsque les taux d'apprentissage par couche varient, fournissant un point d'ancrage asymptotique autour duquel centrer un balayage étroit à l'échelle cible.

<!--en:2294243a-->
## Exercices

<!--en:eb385a8a-->
1. [code] **Diagnostiquer des règles $\mu\text{P}$ erronées grâce à la vérification des coordonnées.** Fixez `base_width=128` dans `MuMLP` et utilisez `coord_check` à `lr_128` pour tester séparément trois bogues volontaires : (a) omettre le multiplicateur de logits $1/m$, (b) omettre la mise à l'échelle $\eta/m$ du taux d'apprentissage caché et (c) mettre à l'échelle le taux d'apprentissage caché en $\eta/m^2$. Identifiez quelles erreurs `coord_check` détecte immédiatement et expliquez pourquoi une réduction excessive des mises à jour ($\eta/m^2$) nécessite un balayage de la perte sur plusieurs pas pour être décelée.
   :exlabel:`ex_scaling-breaking-mup`

<!--en:2edbcc08-->
1. [code] **Effet de la largeur de base de référence.** Relancez le balayage $\mu\text{P}$ avec `base_width=128` sur les largeurs $\{128, 512, 2048, 8192\}$, vérifiez que la pente log-log de $\eta^\star(n)$ demeure proche de zéro et déterminez quel rapport constant (rapport entre les taux d'apprentissage d'entrée et cachés ou échelle initiale des logits) explique la différence de perte à la largeur $8{,}192$.
   :exlabel:`ex_scaling-base`

<!--en:539b6328-->
1. **Condition de norme spectrale selon les couches et les optimiseurs.** ● À l'aide de l':eqref:`eq_spectral_condition`, vérifiez que les règles $\mu\text{P}$ du :numref:`tab_mup-rules` confèrent aux couches d'entrée, cachées et de sortie des mises à jour de norme spectrale $\Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ lors d'un pas d'Adam de rang $1$, puis établissez la loi d'échelle en largeur de $\eta$ requise pour Muon (:numref:`sec_muon`) sur les quatre matrices de bloc de `TinyLM`.
   :exlabel:`ex_scaling-spectral`

<!--en:8547f990-->
1. [code] **Implémenter $\mu\text{P}$ et la vérification des coordonnées sur `TinyLM`.** ● Appliquez le :numref:`tab_mup-transformer` à `d2l.TinyLM` pour `d_model` $\in \{64, 128, 256, 512, 1024\}$ (`num_heads=2`, `base_width=64`) et vérifiez par une vérification des coordonnées en un pas à $\eta = 3 \times 10^{-3}$ que les amplitudes des sorties de toutes les sous-couches ainsi que des logits restent plates en fonction de la largeur.
   :exlabel:`ex_scaling-tinylm`

<!--en:599e7d9e-->
[Discussions](https://d2l.discourse.group/t/36766)

<!--en:0d4ec1de-->
Paramétrisation en largeur et mise à l'échelle μP<br>**dérive en paramétrisation standard · cohérence du premier pas d'Adam · paramétrisation à mise à jour maximale (μP) · vérification des coordonnées · échelle spectrale**

<!--en:a9b4c0e7-->
::: {.slide title="Pourquoi les taux d'apprentissage témoins échouent quand le réseau s'élargit"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:0ec76e5d-->
- **Dérive en paramétrisation standard (SP) :** régler Adam sur un modèle témoin étroit ($n = 128$, $\eta^\star \approx 3.9 \times 10^{-3}$) et le transférer à un réseau $64\times$ plus large ($n = 8{,}192$) annule tout le gain d'une hausse de $1{,}000\times$ du nombre de paramètres (perte $\approx 0.34$ contre $\approx 0.23$ après réétalonnage), car $\eta^\star$ a dérivé vers le bas d'un facteur $16\times$.

<!--en:cb5655ed-->
- **Paramétrisation à mise à jour maximale ($\mu\text{P}$, Yang et al., 2022) :** met à l'échelle les taux par couche et le multiplicateur de lecture via $m = n/n_{\text{base}}$ afin que $\eta^\star$ se transfère directement d'une largeur à l'autre.

<!--en:a92db96d-->
::: {.slide title="Croissance du fan-in et du fan-out selon la largeur du réseau"}

<!--en:66082fdf-->
[Taxonomie des couches]{.kicker}

<!--en:5fa92e00-->
Dans ce MLP ReLU à 3 couches cachées $784 \to n \to n \to n \to 10$ pour $n \in \{128, 512, 2048, 8192\}$, les quatre couches linéaires appartiennent à trois classes d'échelle distinctes :

<!--en:06963a03-->
- **1. Couche d'entrée (`fc_in`, $784 \to n$) :** le fan-in est fixe ($784$) ; seul le fan-out croît avec $n$.

<!--en:c0cdd7e7-->
- **2. Couches cachées (`fc_h1`, `fc_h2`, $n \to n$) :** **le fan-in et le fan-out croissent tous deux avec $n$**.

<!--en:ca2b2b6e-->
- **3. Lecture de sortie (`fc_out`, $n \to 10$) :** **le fan-in croît avec $n$** ; le fan-out est fixe ($10$).

<!--en:9e3df0b0-->
- **Paramétrisation standard (SP) :** initialise chaque matrice de poids selon $\mathcal{N}(0, 1/\text{fan-in})$, les biais à $0$, et attribue un unique taux d'apprentissage global Adam $\eta$ à toutes les couches.

<!--en:98d8af54-->
::: {.slide title="Sous SP, le taux d'apprentissage optimal dérive vers le bas de 16–32×"}

<!--en:fac34e8c-->
[Mesure de la dérive sous SP]{.kicker}

<!--en:efdd57f4-->
- Balayage d'Adam sur $10$ taux d'apprentissage espacés logarithmiquement $\eta \in \{2^{-14}, \ldots, 2^{-5}\}$ pendant $400$ pas ($b = 512$, $2$ graines) pour les largeurs $n \in \{128, 512, 2048, 8192\}$ :
  - Lorsque la largeur $n$ croît d'un facteur $64\times$ ($128 \to 8{,}192$), les courbes de perte en U se décalent régulièrement vers la gauche.
  - Le taux d'apprentissage optimal chute d'un facteur **$16\text{--}32\times$** avec une pente log-log de **$-0.7$ à $-0.8$**.
  - À la largeur $8{,}192$, l'optimum de la largeur $128$ se retrouve très haut sur la paroi droite instable de la courbe.

<!--en:78770f42-->
::: {.slide title="Pourquoi l'initialisation est en Θ(1) alors que le pas 1 d'Adam est en Θ(ηn)"}

<!--en:dee534f1-->
[Sommes cohérentes contre sommes incohérentes]{.kicker}

<!--en:405a434c-->
- **À l'initialisation (signes aléatoires incohérents $\to \Theta(1)$) :** $W_{ij} \sim \mathcal{N}(0, 1/n)$ est indépendant de $h_j = \Theta(1)$, donc $z_i = \sum_{j=1}^n W_{ij}h_j$ s'additionne en quadrature pour donner $\operatorname{Var}(z_i) = \Theta(1)$.

<!--en:668c78db-->
- **Après 1 pas d'Adam (signes alignés $\to \Theta(\eta n)$) :** $\Delta\mathbf{W} = -\eta\operatorname{sign}(\boldsymbol{\delta})\operatorname{sign}(\mathbf{h})^\top$ aligne chaque signe sur $\mathbf{h}$ :
  $$(\Delta\mathbf{W}\,\mathbf{h})_i = -\eta\,\operatorname{sign}(\delta_i)\sum_{j=1}^n |h_j| = -\eta\,\operatorname{sign}(\delta_i)\,n\,\overline{|h|}$$

<!--en:abc1acbb-->
::: {.slide title="Loi du fan-in : un pas d'Adam décale les sorties en Θ(ηn)"}

<!--en:f63f6636-->
[Analyse quantitative d'échelle]{.kicker}

<!--en:c9a3266a-->
Comme les $n$ termes $|h_j| > 0$ s'additionnent avec le même signe, un seul pas d'Adam modifie la pré-activation d'une unité cachée en $\Theta(\eta n)$ par rapport à son échelle initiale en $\Theta(1)$ :

<!--en:d1d6637e-->
| Largeur cachée $n$ | Fan-in de `fc_h1`, `fc_h2`, `fc_out` | Décalage au pas 1 $\eta n$ pour $\eta = 2^{-8} \approx 0.0039$ | Régime à $\eta = 0.0039$ fixé |

<!--en:6babbe25-->
| **$n = 128$** | $128$ | $0.50\times$ l'échelle d'activation | Raffinement stable des caractéristiques |

<!--en:7dde032b-->
| **$n = 512$** | $512$ | $2.00\times$ l'échelle d'activation | Pas modérément grand |

<!--en:7433560c-->
| **$n = 2{,}048$** | $2{,}048$ | $8.00\times$ l'échelle d'activation | Dépasse la représentation initiale |

<!--en:652c441d-->
| **$n = 8{,}192$** | $8{,}192$ | **$32.0\times$ l'échelle d'activation** | **Explosion catastrophique des couches** |

<!--en:c70c90f7-->
**Pourquoi les taux cachés doivent varier en $1/n$ :** maintenir $(\Delta\mathbf{W}\,\mathbf{h})_i = \Theta(1)$ invariant à toute largeur impose de faire varier le taux d'apprentissage Adam de chaque matrice cachée de fan-in $n$ selon **$\eta_{\text{hidden}} \propto 1/n$** (pente log-log $-1$).

<!--en:8fd9dce5-->
::: {.slide title="Règles de la paramétrisation à mise à jour maximale (μP) pour Adam"}

<!--en:9d201f65-->
[Trois règles par couche]{.kicker}

<!--en:07670065-->
- Par rapport à la largeur de base $n_{\text{base}}$ avec le multiplicateur $m = n / n_{\text{base}}$, $\mu\text{P}$ (Yang et al., 2022) maintient les activations et mises à jour de chaque couche en $\Theta(1)$ lorsque $m \to \infty$ :
  - **1. Poids d'entrée et biais 1D :** variance initiale $1/\text{fan-in}$, taux Adam $\eta$.
  - **2. Matrices cachées ($n \times n$) :** variance initiale $1/n$, taux Adam mis à l'échelle **$\eta / m$**.
  - **3. Lecture de sortie ($n \to d_{\text{out}}$) :** variance initiale **$1/n_{\text{base}}$**, taux Adam $\eta$, multiplicateur avant **$1/m$**.

<!--en:d8939ca9-->
::: {.slide title="Pourquoi la couche de sortie doit moyenner en 1/n et rôle de la largeur de base"}

<!--en:4d5ce1ee-->
[Mise à l'échelle en sortie et ancrage de référence]{.kicker}

<!--en:536ba6fc-->
- **1. Mise à jour des poids de lecture $\frac{1}{m}\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$ :** somme $n$ termes alignés en signe ; diviser les logits par $m = n/n_{\text{base}}$ maintient la mise à jour des logits en $\Theta(1)$ au taux $\eta$.

<!--en:1dcaade6-->
- **2. Mise à jour des caractéristiques entrantes $\frac{1}{m}\mathbf{W}_{\text{out}}\,\Delta\mathbf{h}$ :** le vecteur aligné $\Delta\mathbf{h}$ somme $n$ termes de taille $|\frac{1}{m}W_{\text{out},ij}|$ ; garder la variance initiale non mise à l'échelle à $1/n_{\text{base}}$ rend les poids effectifs en $O(1/n)$ afin que la somme reste en $\Theta(1)$.

<!--en:48fe6108-->
- **Largeur de base $n_{\text{base}}$ :** en $n = n_{\text{base}}$ ($m = 1$), $\mu\text{P}$ coïncide exactement avec SP.

<!--en:b975586f-->
::: {.slide title="Implémenter μP en 15 lignes de code"}

<!--en:7387d4d7-->
[Sous-classer la paramétrisation standard]{.kicker}

<!--en:33500d1b-->
- Fixer `base_width=8192` ($m = 1$ en $n = 8{,}192$) rend `MuMLP` identique à `MLP` pour le réseau le plus large afin que les deux balayages partagent exactement le même point d'ancrage en $n = 8{,}192$ :
  - **Règle 3 (`__init__`) :** multiplier les poids de `fc_out` (initialisés avec l'écart-type $1/\sqrt{n}$) par $\sqrt{m} = \sqrt{n / n_{\text{base}}}$ pour obtenir une variance $\frac{1}{n} \cdot \frac{n}{n_{\text{base}}} = \frac{1}{n_{\text{base}}}$.
  - **Règle 3 (`forward`) :** diviser par $m$ les caractéristiques entrant dans `fc_out`.
  - **Règle 2 (`configure_adam`) :** fixer le taux d'apprentissage des matrices cachées à `lr / self.m`.

<!--en:0cab36e2-->
::: {.slide title="Vérification des coordonnées en un pas : SP explose en O(n³)"}

<!--en:52ccdc68-->
[Vérifier l'échelle avant l'entraînement]{.kicker}

<!--en:18cd5ae7-->
- La **vérification des coordonnées** (Yang et al., 2022) effectue **1 pas d'Adam** sur un seul mini-lot pour les largeurs $n \in \{128, 256, \ldots, 8192\}$ et trace l'activation absolue moyenne $\overline{|h_\ell|}$ de chaque couche.

<!--en:d06cb3c5-->
- **Sous la paramétrisation standard (`MLP`) :**
  - **Couche 1 (`fc_in`, fan-in $784$) :** plate à toutes les largeurs ($\Theta(1)$).
  - **Couche 2 (`fc_h1`, fan-in $n$) :** croît linéairement avec la largeur en **$O(n)$** (pente $+1$).
  - **Couche 3 (`fc_h2`) :** compose l'explosion d'entrée de la couche 2 avec sa propre mise à jour en $O(n)$ pour croître en **$O(n^2)$** (pente $+2$).
  - **Logits de sortie (`fc_out`) :** augmentent d'environ $1{,}000\times$ sur la plage de largeurs, approchant **$O(n^3)$** (pente $+3$) aux plus grandes largeurs.

<!--en:9bd53b1e-->
::: {.slide title="Sous μP, la vérification des coordonnées de chaque couche est plate"}

<!--en:286aad5d-->
[Mises à jour invariantes en largeur]{.kicker}

<!--en:9e229c1a-->
- Exécuter exactement la même vérification des coordonnées en 1 pas sur `MuMLP` pour $n \in \{128, 256, \ldots, 8192\}$ produit **quatre courbes parfaitement plates** ($\Theta(1)$ à chaque couche et à chaque largeur).

<!--en:f71d1e81-->
- **Asymétrie diagnostique à retenir :**
  - Des courbes croissantes lors d'une vérification des coordonnées **trahissent** immédiatement une implémentation défectueuse de $\mu\text{P}$ (p. ex. oubli du facteur $1/m$ sur les logits ou du taux caché $\eta/m$).
  - Des courbes plates excluent des mises à jour *explosives* ($\gg \Theta(1)$), mais un taux d'apprentissage trop réduit (tel que $\eta/m^2$) paraît lui aussi plat après 1 pas car les poids bougent à peine depuis l'initialisation.

<!--en:3ebfccd2-->
::: {.slide title="Transfert direct du taux d'apprentissage entre largeurs sous μP"}

<!--en:bafccee3-->
[Optimums alignés sur un rapport de largeur de 64×]{.kicker}

<!--en:64f9204f-->
- En répétant le balayage des taux d'apprentissage sur $400$ pas pour $n \in \{128, 512, 2048, 8192\}$ sous $\mu\text{P}$ :
  - Les courbes en U **s'alignent désormais verticalement** sur toute la plage de largeurs de facteur $64\times$ (de 135K à 141M de paramètres).
  - La pente log-log de $\eta^\star(n)$ passe d'environ $-0.7$ sous SP à une valeur **proche de zéro**, d'au plus environ $0.2$ (l'optimum reste à $2.4 \times 10^{-4}$ ou à un pas de grille près pour chaque largeur).
  - Les réseaux plus larges atteignent une perte d'entraînement strictement plus basse exactement au même taux d'apprentissage partagé.

<!--en:857d3391-->
::: {.slide title="Quantifier la pénalité de transfert : SP face à μP"}

<!--en:a5e071c9-->
[Coût du transfert du modèle témoin vers la cible]{.kicker}

<!--en:0ac8c2e6-->
- Quelle pénalité de perte paie-t-on à la largeur $8{,}192$ lorsqu'on utilise le taux d'apprentissage réglé sur le modèle témoin de largeur $128$ ($1{,}000\times$ plus petit) au lieu de le réétalonner à la largeur $8{,}192$ ?
  - **Sous SP :** perte dégradée de **$0.09\text{--}0.15$ nat** ($\approx 0.34$ contre $\approx 0.23$), pas meilleure que le modèle témoin étroit de largeur $128$ lui-même.
  - **Sous $\mu\text{P}$ :** écart **$\le 0.003$ nat** ($\approx 0.23$ dans les deux cas), totalement indiscernable du bruit entre graines.

<!--en:5a39ad1e-->
- Noter aussi que sous $\mu\text{P}$, les réseaux témoins plus étroits remontent plus tôt à droite de $\eta^\star$ (là où le pas $\eta/m$ atteint la taille initiale des poids $1/\sqrt{n}$ en $\eta = \sqrt{n}/n_{\text{base}}$), de sorte qu'un taux stable sur le petit modèle témoin est assuré de rester stable sur le grand modèle cible.

<!--en:73610737-->
::: {.slide title="Étendre μP aux transformeurs : la règle d'attention en 1/d_k"}

<!--en:0ad718a6-->
[Paramétrisation d'un transformeur]{.kicker}

<!--en:b0391a2b-->
- **Plongements et normes ou biais 1D (fan-in $= 1$) :** initialisation standard, plein taux d'apprentissage AdamW $\eta$.

<!--en:3d100eed-->
- **Matrices internes 2D (`qkv`, `proj`, `mlp`) :** variance initiale $1/\text{fan-in}$, taux AdamW mis à l'échelle **$\eta / m$** ($m = d/d_{\text{base}}$).

<!--en:ad107758-->
- **Tête de lecture `head` ($d \to V$) :** variance initiale $1/d_{\text{base}}$, logits avant **$\times 1/m$**, taux $\eta$.

<!--en:182b8649-->
- **Scores d'attention ($\mathbf{q}^\top\mathbf{k}$ sur $d_k \propto d$) :** normaliser par **$1/d_k$** au lieu de $1/\sqrt{d_k}$, car les mises à jour alignées $\Delta\mathbf{q}, \Delta\mathbf{k}$ somment $d_k$ produits cohérents ($\Theta(d_k)$).

<!--en:95cd604b-->
::: {.slide title="La condition spectrale : ||ΔW||₂ = Θ(√(d_out/d_in))"}

<!--en:578f5191-->
[Unification par la norme d'opérateur]{.kicker}

<!--en:7fa0410b-->
- **Condition spectrale universelle (Yang, Simon et Bernstein, 2023) :** maintenir les activations $\mathbf{h} \in \mathbb{R}^{d_{\text{in}}}$ et $\mathbf{z} = \mathbf{W}\mathbf{h} \in \mathbb{R}^{d_{\text{out}}}$ en $\Theta(1)$ par élément exige :
  $$\|\mathbf{W}\|_2 = \Theta\!\left(\sqrt{\frac{d_{\text{out}}}{d_{\text{in}}}}\right), \quad \|\Delta\mathbf{W}\|_2 = \Theta\!\left(\sqrt{\frac{d_{\text{out}}}{d_{\text{in}}}}\right)$$

<!--en:f5699c24-->
- **Le pas 1 d'Adam est un produit dyadique de signes de rang 1 :** $\|\Delta\mathbf{W}\|_2 = \eta\|\mathbf{s}\|_2\|\mathbf{t}\|_2 = \Theta(\eta\sqrt{d_{\text{out}}d_{\text{in}}})$, ce qui correspond à $\Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ ssi **$\eta \propto 1/d_{\text{in}}$**.

<!--en:ee382d10-->
::: {.slide title="Mise à l'échelle en largeur pour les optimiseurs spectraux (Muon face à AdamW)"}

<!--en:3afb9cbc-->
[Comparer les normes spectrales des mises à jour]{.kicker}

<!--en:7832438a-->
- Pour une matrice cachée $n \times n$, imposer $\|\Delta\mathbf{W}\|_2 = \Theta(\sqrt{n/n}) = \Theta(1)$ dicte la loi d'échelle de $\eta$ selon la largeur $n$ :
  - **AdamW :** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta n) \implies$ **$\eta \propto 1/n$** ($\eta/m$).
  - **Muon ($0.2\sqrt{n}\,\mathrm{NS}_5$) :** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta\sqrt{n}) \implies$ **$\eta \propto 1/\sqrt{n}$** ($\eta/\sqrt{m}$).
  - **Muon à échelle spectrale ($\sqrt{d_{\text{out}}/d_{\text{in}}}\,\mathrm{NS}_5$) :** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta) \implies$ **$\eta = \Theta(1)$** (transfert direct sans facteur $1/m$).

<!--en:72d1c9ec-->
::: {.slide title="Vérification des acquis : sommes cohérentes, coordonnées et μP"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:98667bb9-->
Évaluer la maîtrise de la paramétrisation en largeur sur trois problèmes concrets :

<!--en:c12733f2-->
1. **Doubler la largeur sous SP :** si l'on double la largeur cachée $n$ du MLP à taux d'apprentissage Adam $\eta$ fixé, par quel facteur le premier pas d'Adam modifie-t-il la sortie de (a) la matrice d'entrée `fc_in` ($784 \to n$), (b) la matrice cachée `fc_h1` ($n \to n$) et (c) la matrice de lecture `fc_out` ($n \to 10$) ?

<!--en:a870f9d8-->
2. **Lire une vérification des coordonnées défectueuse :** on implémente $\mu\text{P}$ avec $m = n/n_{\text{base}} \ge 1$ en réglant bien le taux d'apprentissage des matrices cachées à $\eta/m$, mais en oubliant de diviser les logits de sortie par $m$. Quelle allure auront les 4 courbes de la vérification des coordonnées en 1 pas ?

<!--en:557b98b6-->
**Réponses :**

<!--en:b57ef8f1-->
1. Le pas 1 décale la sortie d'une couche en $\Theta(\eta \cdot \text{fan-in})$ : (a) `fc_in` a un fan-in fixe de $784$ $\to$ **$1\times$ (inchangé)** ; (b) `fc_h1` et (c) `fc_out` ont toutes deux un fan-in $n$ $\to$ **décalage $2\times$ plus grand**.

<!--en:c317d270-->
2. Les couches 1, 2 et 3 (`h1`, `h2`, `h3`) seront **parfaitement plates ($\Theta(1)$)**, tandis que **la courbe des logits de sortie croîtra linéairement avec la largeur en $O(n)$ (pente $+1$)** car $\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$ somme $n$ termes alignés sans le diviseur $1/m$.

<!--en:aed1d2bd-->
::: {.slide title="Vérification des acquis : mise à l'échelle des taux cachés avec la largeur"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:11fd7a6d-->
3. **Réduction des taux d'apprentissage de $n = 128$ à $n = 2{,}048$ ($m = 16$) :** par quel facteur faut-il diviser le taux d'apprentissage d'une matrice cachée lors d'un élargissement de $16\times$ sous (a) Adam avec $\mu\text{P}$, (b) Muon avec le facteur $0.2\sqrt{\max(m,n)}$ et (c) Muon avec le facteur $\sqrt{d_{\text{out}}/d_{\text{in}}}$ ?

<!--en:23db34b8-->
**Réponse :**

<!--en:67a49071-->
3. Pour un élargissement de $16\times$ ($m = 16$) : (a) Adam sous $\mu\text{P}$ divise par **$m = 16\times$** ; (b) Muon calibré sur AdamW divise par **$\sqrt{m} = 4\times$** ; (c) Muon à échelle d'opérateur divise par **$1\times$ (aucun changement)**.

<!--en:74d2891e-->
::: {.slide title="Résumé : paramétrisation en largeur et mise à l'échelle μP"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:eaf9cd77-->
| Concept / règle | Mécanisme mathématique | Loi d'échelle selon la largeur $n$ ($m = n/n_{\text{base}}$) | Rôle pratique en ingénierie |

<!--en:5f7b6c9b-->
| **Dérive au pas 1 sous SP** | $(\Delta\mathbf{W}\,\mathbf{h})_i = -\eta\operatorname{sign}(\delta_i)\,n\,\overline{|h|}$ | La somme cohérente de $n$ signes alignés croît en $\Theta(\eta n)$ | Fait dériver $\eta^\star(n)$ vers le bas de $16\text{--}32\times$ entre $n=128 \to 8{,}192$ |

<!--en:8e8b183f-->
| **Règle $\mu\text{P}$ des couches cachées** | Variance initiale $1/n$, taux Adam $\eta / m$ | $(\eta/m)\,n\,\overline{|h|} = \eta\,n_{\text{base}}\,\overline{|h|} = \Theta(1)$ | Compense la somme de fan-in en $O(n)$ sur les matrices internes $n \times n$ |

<!--en:91432ff5-->
| **Règle $\mu\text{P}$ de la couche de sortie** | Variance initiale $1/n_{\text{base}}$, logits avant $\times 1/m$, taux $\eta$ | Les poids effectifs et leurs mises à jour varient en $O(1/n)$ | Maintient $\Delta\mathbf{W}_{\text{out}}\mathbf{h}$ et $\mathbf{W}_{\text{out}}\Delta\mathbf{h}$ en $\Theta(1)$ |

<!--en:e70900c8-->
| **Vérification des coordonnées en 1 pas** | Tracer $\overline{|h_\ell|}$ selon $n \in \{128, \ldots, 8192\}$ après 1 pas | SP explose en $O(n), O(n^2), O(n^3)$ ; $\mu\text{P}$ reste plate | Détecte en quelques secondes tout multiplicateur $\mu\text{P}$ manquant avant l'entraînement |

<!--en:40a09169-->
| **Condition spectrale** | $\|\Delta\mathbf{W}\|_2 = \Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ | Unifie Adam ($\eta \propto 1/n$) et Muon ($\eta \propto 1/\sqrt{n}$ ou $1$) | Permet le transfert direct des hyperparamètres depuis de petits modèles témoins |
