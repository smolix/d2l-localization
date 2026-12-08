<!--en:837bd13b-->
# Attention

<!--en:86a1bc05-->
Les modèles récurrents du :numref:`chap_rnn` lisent une séquence un jeton à la fois et compriment tout ce qu'ils ont rencontré dans un état caché de taille fixe. Si une prédiction située vers la fin d'un long document dépend d'un détail du premier paragraphe, le réseau récurrent a dû inscrire ce détail dans son état caché bien avant de savoir qu'il serait utile. Plutôt que de comprimer tout l'historique dans un seul vecteur, un réseau peut-il conserver une représentation à chaque position et n'extraire que ce qu'exige la prédiction courante ?

<!--en:07ae40d2-->
C'est exactement ce que réalise l'*attention*. Lors de chaque recherche, un vecteur de *requête* (query) représentant ce que cherche la position courante est évalué face à un vecteur de *clé* (key) associé à chaque position candidate. Un softmax transforme ces scores en poids positifs de somme égale à un, et la couche renvoie la moyenne pondérée des vecteurs de *valeur* (value) stockés à ces positions. Comme une moyenne pondérée est différentiable, la descente de gradient peut entraîner de bout en bout les projections qui produisent les requêtes, les clés et les valeurs. Exécuter plusieurs recherches de ce type en parallèle donne l'*attention multi-têtes*. Introduite en traduction automatique neuronale pour permettre au décodeur de consulter directement chaque mot source :cite:`Bahdanau.Cho.Bengio.2014`, l'attention est devenue l'unique opération de mélange entre positions dans le transformeur :cite:`Vaswani.Shazeer.Parmar.ea.2017`.

<!--en:ffdd19f3-->
Remplacer la récurrence par une recherche sur toutes les paires soulève trois nouveaux défis :

<!--en:1cf1e970-->
1. **Cécité à l'ordre :** une somme pondérée est invariante par permutation de ses entrées, de sorte que l'information de position doit être injectée explicitement.

<!--en:b0f30b52-->
2. **Passage à l'échelle quadratique :** évaluer les scores de toutes les paires de $n$ jetons exige $O(n^2)$ opérations et de mémoire, ce qui motive à la fois des noyaux exacts sensibles aux entrées-sorties et des approximations sous-quadratiques.

<!--en:4e253e03-->
3. **Interprétation mécaniste :** les poids d'attention montrent *où* lit une tête, mais non *quelle* fonction elle calcule à travers les couches.

<!--en:4bce203b-->
Les trois premières sections construisent la couche : recherche clé-valeur différentiable (:numref:`sec_queries-keys-values`), score de produit scalaire mis à l'échelle et masquage booléen (:numref:`sec_attention-scoring-functions`), puis auto-attention multi-têtes (:numref:`sec_multihead-attention`). La :numref:`sec_positional-information` traite l'ordre séquentiel à travers les encodages positionnels absolus, rotatifs (RoPE) et relatifs (ALiBi). Les deux sections suivantes abordent le passage à l'échelle informatique : la :numref:`sec_attention-at-scale` établit les noyaux tuilés de softmax en ligne (FlashAttention) qui évitent de matérialiser la matrice de scores $n \times n$, et la :numref:`sec_windowed-linear-attention` étudie les variantes à fenêtre glissante et d'attention linéaire. Enfin, la :numref:`sec_what-attention-computes` analyse les circuits d'attention entraînés via le flux résiduel, les décompositions QK/OV et les têtes d'induction à deux couches, tandis que la :numref:`sec_attention-further-reading` passe en revue les extensions et la littérature primaire.

<!--en:41cabfbb-->
Les lecteurs souhaitant aborder directement le :numref:`chap_transformers` n'ont besoin que des quatre premières sections et de la formulation du flux résiduel au début de la :numref:`sec_what-attention-computes` ; les sections consacrées au coût de calcul peuvent être lues en parallèle de la :numref:`sec_kv-cache` et du :numref:`chap_modern_rnn`.

<!--en:bb504911-->
Mécanismes d'attention : récupération différentiable fondée sur le contenu<br>**requêtes, clés et valeurs · produit scalaire mis à l'échelle · multi-têtes et GQA · RoPE et ALiBi · FlashAttention · attention linéaire · circuits**

<!--en:359d614e-->
::: {.slide title="Du goulot d'étranglement de l'état de taille fixe à la recherche directe"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:451a4c71-->
- **Le goulot récurrent :** un modèle de largeur $d = 768$ (GPT-2 small) lisant $n = 1{,}024$ jetons comprime $1{,}024 \times 768 \approx 786{,}000$ nombres d'historique en $768$ flottants à travers une chaîne de gradients de longueur $O(n)$.

<!--en:4aaa32a2-->
- **Récupération par le contenu :** conserver une représentation à chaque position et récupérer à la demande le contexte pertinent.

<!--en:68e80f47-->
- **Recherche pondérée différentiable :** remplacer l'appariement discontinu d'une base de données par une moyenne pondérée par softmax des valeurs stockées, entraînable de bout en bout par rétropropagation.

<!--en:91807bca-->
::: {.slide title="La primitive fondamentale : requêtes, clés et valeurs"}

<!--en:053f73b8-->
[Mécanisme central]{.kicker}

<!--en:8abcaa58-->
- **Trois rôles distincts :** chaque recherche compare une **requête** $\mathbf{q} \in \mathbb{R}^d$ (ce que cherche la position courante) à $m$ **clés** $\mathbf{k}_i \in \mathbb{R}^d$ (ce qu'offre chaque position candidate).

<!--en:79df554e-->
- **Mélange convexe des valeurs :** les scores de compatibilité $a(\mathbf{q}, \mathbf{k}_i)$ traversent un softmax pour former des poids positifs $\alpha_i$ de somme égale à $1$ :
  $$\textrm{Attention}(\mathbf{q}, \mathcal{D}) = \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i$$

<!--en:92664e51-->
- **Têtes parallèles :** une recherche forme une **tête** d'attention ; exécuter $H$ têtes côte à côte permet à un jeton de récupérer plusieurs arguments à la fois.

<!--en:058f7782-->
![La recherche pondérée évalue une requête face aux clés et renvoie une combinaison convexe des valeurs.](../img/mdl-attention-soft-lookup.svg){.nostretch width=100%}

<!--en:04721d10-->
::: {.slide title="Trois défis soulevés par la recherche sur toutes les paires"}

<!--en:a83731ae-->
[Compromis architecturaux]{.kicker}

<!--en:1763c6c1-->
- **1. Cécité à l'ordre :** une somme pondérée $\sum_i \alpha_i \mathbf{v}_i$ est invariante par permutation et ignore l'ordre des mots, ce qui exige des tables absolues, **RoPE** ou **ALiBi** (**§{sec_positional-information}**).

<!--en:d74f2d0e-->
- **2. Coût quadratique :** évaluer toutes les paires de $n$ jetons coûte $\Theta(n^2 d)$ FLOP et une mémoire naïve en $O(n^2)$ ($64\text{ GiB}$ à $n=128\text{K}$), ce qui motive **FlashAttention** (**§{sec_attention-at-scale}**), les fenêtres et l'**attention linéaire** (**§{sec_windowed-linear-attention}**).

<!--en:022fa63b-->
- **3. Opacité mécaniste :** les poids d'attention indiquent *où* regarde une tête, et non *quelle* fonction elle calcule dans le flux résiduel via les **circuits QK/OV** (**§{sec_what-attention-computes}**).

<!--en:0ff6467b-->
::: {.slide title="Architecture et feuille de route du chapitre §{num:chap_attention}"}

<!--en:99e0030a-->
[Plan du chapitre]{.kicker}

<!--en:c19c3523-->
- **Partie 1 : construire la couche (§§{sec_queries-keys-values}–§{num:sec_multihead-attention}) :** recherche clé-valeur pondérée, pooling à noyau de Nadaraya-Watson, score de produit scalaire mis à l'échelle en $1/\sqrt{d}$, algèbre des masques booléens et attention multi-têtes ou à requêtes groupées.

<!--en:6adc4d8f-->
- **Partie 2 : ordre séquentiel (§{sec_positional-information}) :** équivariance par permutation, rotations sinusoïdales, **RoPE**, **ALiBi** et extension de contexte sans réentraînement.

<!--en:7bce3df4-->
- **Parties 3 et 4 : passage à l'échelle et circuits (§§{sec_attention-at-scale}–§{num:sec_what-attention-computes}) :** softmax en ligne par blocs (**FlashAttention**), fenêtres glissantes, récurrences d'attention linéaire et **têtes d'induction** à deux couches.

<!--en:72b72fbb-->
::: {.slide title="Bancs d'essai fil conducteur et guide d'étude"}

<!--en:05adf916-->
[Fil conducteur pédagogique]{.kicker}

<!--en:5bb5449d-->
Chaque section valide ses résultats sur un banc d'essai exécutable et dénombre exactement les FLOP et les octets sur une tête de référence de GPT-2 small ($d = 768, H = 12, d_h = 64$) :

<!--en:d79273b6-->
| Section | Banc d'essai / modèle exécutable | Enseignement quantitatif clé |

<!--en:ba5609c8-->
| **§{sec_queries-keys-values}–§{num:sec_attention-scoring-functions}** | Régression 1D de Nadaraya-Watson ; tâche de permutation `ToyAligner` | La largeur de bande $\sigma$ et $1/\sqrt{d}$ agissent comme températures du softmax évitant la saturation des gradients |

<!--en:2e74e22e-->
| **§{sec_multihead-attention}** | *« Alice gave Bob the book »* ; tâche gaussienne de **double copie** | Une tête subit une MSE relative $\ge 1/2$ ; deux têtes atteignent $\sim 10^{-7}$ avec les mêmes $4d^2$ paramètres |

<!--en:d443cbff-->
| **§{sec_positional-information}** | `TinyCharLM` sur octets de WikiText-103 ($n = 128$ $\to$ $512$) | RoPE obtient la plus faible perplexité en domaine ($7.3$) ; l'interpolation des paires lentes répare un contexte $4\times$ |

<!--en:446d11f9-->
| **§{sec_attention-at-scale}–§{num:sec_windowed-linear-attention}** | Softmax en ligne par blocs ; Flash/FlexAttention fusionnés jusqu'à $n = 32\text{K}$ | Le softmax en ligne réduit la mémoire de $O(n^2)$ à $O(n)$ ; une fenêtre $w = 128$ procure un gain $> 30\times$ |

<!--en:e6b7ec00-->
| **§{sec_what-attention-computes}** | `TinyCharLM` sur motifs aléatoires répétés à période variable | Deux blocs apprennent l'induction en contexte ($\sim 90\%$ d'exactitude) ; un seul bloc plafonne à $\sim 10\%$ |

<!--en:fd9600fe-->
**Parcours rapide vers le chapitre §{num:chap_transformers} (Transformeurs) :** lire les **§{sec_queries-keys-values}–§{num:sec_positional-information}** ainsi que l'introduction sur le flux résiduel de la **§{sec_what-attention-computes}** ; étudier les **§{sec_attention-at-scale}–§{num:sec_windowed-linear-attention}** conjointement avec le cache KV et les RNN modernes.
