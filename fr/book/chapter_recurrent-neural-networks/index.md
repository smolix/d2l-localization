<!--en:37fbf7fc-->
# Modèles de séquences

<!--en:1940ee51-->
Après avoir consacré deux chapitres aux images, nous refermons cette partie de l'ouvrage en nous tournant vers les données séquentielles. Tous les modèles construits jusqu'ici attendent une entrée de forme fixe, telle qu'un vecteur tabulaire d'attributs ou une grille de $28 \times 28$ pixels, et traitent chaque exemple indépendamment. Une phrase, un enregistrement audio, une vidéo ou un flux de mesures issues de capteurs se comportent tout autrement : leur longueur varie d'un exemple à l'autre, et leurs éléments dépendent fortement les uns des autres ainsi que de leur ordre d'arrivée. Considérons la première phrase de *The Time Machine* de H. G. Wells, qui nous servira de jeu de données fil directeur tout au long de ce chapitre : « The Time Traveller (for so it will be convenient to speak of him) was expounding a recondite matter to us. » Deviner le dernier mot exige de lire dans l'ordre les dix-neuf mots qui le précèdent. Comment un même modèle peut-il effectuer cette prédiction lorsque le texte précédent est susceptible d'être arbitrairement long ?

<!--en:7115d391-->
Claude Shannon a formulé cette question sous la forme d'un jeu de devinette :cite:`Shannon.1951`, estimant la prévisibilité de l'anglais imprimé en demandant à des lecteurs humains de deviner un passage caractère par caractère. Un *modèle de langage* joue exactement à ce même jeu : il attribue une probabilité au *jeton* (token) suivant (qu'il s'agisse d'un caractère, d'un sous-mot ou d'un mot entier) sachant les jetons qui l'ont précédé, et peut générer du texte inédit en réinjectant chaque jeton choisi comme entrée suivante.

<!--en:82f17362-->
Comme l'historique déjà lu s'allonge à chaque pas, restreindre le regard à une fenêtre fixe de jetons récents écarte tout ce qui précède. Un *réseau de neurones récurrent* (RNN) maintient au contraire un *état caché* de taille fixe qui résume la séquence lue jusque-là, en mettant à jour cet état avec les mêmes paramètres après chaque jeton. Même là où les grands modèles de langage modernes remplacent la récurrence par l'attention (:numref:`chap_attention`) ou par des modèles structurés à espace d'états (:numref:`chap_modern_rnn`), l'outillage fondamental de ce chapitre, à savoir la segmentation en sous-mots, l'évaluation par perplexité et en bits par octet ainsi que le décodage autorégressif, s'y transpose sans changement.

<!--en:72abfdcf-->
Nous commençons par formuler la prévision autorégressive de séquences et par observer pourquoi les prévisions multi-pas se dégradent beaucoup plus vite que les prédictions à un pas (:numref:`sec_sequence`). Nous convertissons ensuite le texte brut en séquences de jetons de sous-mots par encodage par paires d'octets au niveau de l'octet (BPE, :numref:`sec_text-sequence`), puis construisons des modèles de langage à $n$-grammes fondés sur le comptage aux côtés des métriques de perplexité et de bits par octet (:numref:`sec_language-model`). Nous formulons et implémentons alors des modèles de langage à réseaux de neurones récurrents de zéro puis à l'aide des API de haut niveau (:numref:`sec_rnn`), en stabilisant l'entraînement par écrêtage du gradient et en comparant les représentations apprises aux $n$-grammes de Kneser-Ney. Enfin, la :numref:`sec_bptt` établit la rétropropagation dans le temps pour expliquer pourquoi les gradients des RNN standard disparaissent ou explosent, et la :numref:`sec_decoding` étudie la recherche gloutonne, la recherche en faisceau et les méthodes d'échantillonnage tronqué permettant de générer du texte.

<!--en:a013cd3a-->
Modèles de séquences et réseaux de neurones récurrents<br>**autorégression · segmentation BPE en sous-mots · modèles de langage · perplexité et bits par octet · RNN · BPTT · décodage**

<!--en:15ff545e-->
::: {.slide title="Pourquoi les modèles à propagation avant de forme fixe échouent sur les séquences"}

<!--en:25d9aa8a-->
[Motivation et problème central]{.kicker}

<!--en:25f13b36-->
- **Contexte causal non borné :** compléter la phrase d'ouverture de 20 mots de *The Time Machine* de H. G. Wells exige d'intégrer les dix-neuf mots précédents dans leur ordre temporel exact.

<!--en:80079357-->
- **Explosion combinatoire des contextes :** suivre 20 jetons sur un vocabulaire de 1024 jetons engendre $1024^{20} \approx 10^{60}$ contextes ; même pour des triplets de 3 mots ($n = 3$), $87\%$ des triplets réservés n'apparaissent jamais à l'entraînement.

<!--en:c4c68f58-->
- **Compression dans un état borné :** un modèle de séquences doit comprimer un préfixe arbitrairement long $x_{<t} = (x_1, \ldots, x_{t-1})$ dans une représentation de taille fixe à nombre constant de paramètres et coût en $O(1)$ par pas.

<!--en:281e28aa-->
::: {.slide title="Plan du chapitre §{num:chap_rnn} : des séries temporelles au décodage"}

<!--en:b514d0e1-->
[Progression architecturale]{.kicker}

<!--en:4701a887-->
- **Données et représentation (§{sec_sequence}–§{num:sec_text-sequence}) :** formuler l'autorégression par la règle de la chaîne (fenêtres à $m$ pas contre état latent $\mathbf{h}_t$) et convertir des chaînes UTF-8 brutes en identifiants de sous-mots par encodage par paires d'octets (BPE) pré-segmenté.

<!--en:829fa6e4-->
- **Évaluation probabiliste et RNN (§{sec_language-model}–§{num:sec_rnn}) :** évaluer les $n$-grammes de Kneser-Ney en bits par octet ($\textrm{bpb}$) invariants au segmenteur, puis remplacer les tables de comptage par une cellule récurrente $\tanh$ à poids partagés stabilisée par écrêtage global du gradient.

<!--en:ce722e62-->
- **Attribution de crédit et décodage (§{sec_bptt}–§{num:sec_decoding}) :** établir la rétropropagation dans le temps (BPTT) pour expliquer la disparition et l'explosion du gradient, puis comparer la recherche en faisceau aux échantillonneurs tronqués ($\text{top-}k$, $\text{top-}p$, $\text{min-}p$).

<!--en:a94c4ee8-->
::: {.slide title="Repères quantitatifs de bout en bout sur le roman de Wells"}

<!--en:4ed205ed-->
[Repères empiriques]{.kicker}

<!--en:de6cf1d0-->
- **Dérive multi-pas et compression en sous-mots (§{sec_sequence}–§{num:sec_text-sequence}) :** un modèle linéaire AR($4$) atteint une EQM à 1 pas de $0.05$ sur une sinusoïde bruitée mais se dégrade d'un facteur $5\times$ à $0.25$ en prévision sur 64 pas ; BPE-1024 comprime *The Time Machine* à $2.72$ octets/jeton sans aucun mot hors vocabulaire.

<!--en:ae1ca8a4-->
- **Modèles de langage par comptage et neuronaux (§{sec_language-model}–§{num:sec_rnn}) :** Kneser-Ney abaisse la perplexité des trigrammes de mots de $2{,}481 \to 300$ ($1.90$ bpb sur texte BPE-1024 en minuscules) ; sur le texte brut, `RNNLMScratch` avec écrêtage (état de $512$ octets, $89\%$ des paramètres dans les couches de vocabulaire) atteint $2.12$ bpb, faisant jeu égal avec un trigramme de Kneser-Ney ($2.09$).

<!--en:fc45e067-->
- **Horizon du gradient et génération (§{sec_bptt}–§{num:sec_decoding}) :** malgré $\rho(\mathbf{W}_{\textrm{hh}}) \approx 1.80$, la contraction de $\tanh'$ ($\approx 0.27$) fait passer les gradients sous $1\%$ en $8$ pas ; les échantillonneurs tronqués rétablissent `distinct-3` $\approx 0.99$.

<!--en:d709b8c3-->
::: {.slide title="Vérification des acquis : concevoir un modèle de langage complet"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:8c949491-->
Avant d'aborder §{sec_sequence}, vérifier comment interagissent les briques du pipeline de modélisation de séquences :

<!--en:1974da16-->
1. **Segmenteur et perplexité :** le modèle A utilise un vocabulaire de 27 caractères et obtient une perplexité de test $\textrm{PPL} = 6.5$. Le modèle B utilise un vocabulaire BPE de 1024 jetons ($2.78$ octets/jeton) et obtient $\textrm{PPL} = 60.0$. Quel modèle comprime le mieux le texte de test en bits par octet ?

<!--en:d54e0235-->
2. **Mémoire d'état et longueur de séquence :** combien d'octets de mémoire d'état caché un RNN `float32` à une couche de $h = 128$ unités requiert-il pour traiter une fenêtre de 32 jetons par rapport à un livre de 1 000 000 de jetons ?

<!--en:37fb2086-->
3. **Décalage entre entraînement et inférence :** pourquoi un modèle autorégressif peut-il atteindre une faible perte d'entropie croisée à 1 pas lors de l'entraînement sous forçage par enseignant tout en dégénérant en un texte répétitif ou hors sujet en génération libre ?

<!--en:557b98b6-->
**Réponses :**

<!--en:a024acd9-->
1. **Le modèle B l'emporte :** le modèle A par caractères (1 octet/car.) utilise $\log_2(6.5) / 1.0 \approx 2.70$ bits/octet, tandis que le modèle B en BPE utilise $\log_2(60.0) / 2.78 \approx 5.91 / 2.78 \approx 2.13$ bits/octet. La perplexité brute est incomparable entre des granularités de jetons différentes.

<!--en:d70b9865-->
2. **Identique ($512$ octets) :** $128 \times 4\text{ bytes} = 512\text{ bytes}$ par séquence quelle que soit la longueur $T$, car $\mathbf{h}_t$ écrase $\mathbf{h}_{t-1}$ sur place à chaque pas.

<!--en:41617665-->
3. **Biais d'exposition et accumulation d'erreurs :** le forçage par enseignant fournit toujours des préfixes de vérité terrain $x_{<t}$, alors que la génération réinjecte des jetons auto-échantillonnés $\hat{x}_t$ ; un seul jeton improbable de la queue ou un cycle déterministe pousse l'état $\mathbf{h}_t$ hors de la distribution d'entraînement.

<!--en:e6e88fe1-->
::: {.slide title="Points clés : le pipeline de modélisation de séquences"}

<!--en:1038e504-->
[Synthèse du chapitre]{.kicker}

<!--en:91bc384f-->
- **Sous-mots universels et évaluation invariante (§{sec_text-sequence}–§{num:sec_language-model}) :** le BPE pré-segmenté au niveau de l'octet élimine les jetons `<unk>` tout en réservant des identifiants spéciaux au-dessus de $|\mathcal{V}_{\textrm{BPE}}|$ ; les bits par octet ($\textrm{bpb}$) comparent toute segmentation en jetons sur une échelle commune de compression sans perte.

<!--en:8f4729de-->
- **Récurrence à mémoire constante et BPTT (§{sec_rnn}–§{num:sec_bptt}) :** des poids partagés mettent à jour un état de taille fixe $\mathbf{H}_t \in \mathbb{R}^{b \times h}$ en $O(1)$ par pas ; la BPTT tronquée borne la mémoire à $O(T_0 bh)$ et l'écrêtage global de la norme évite les pas de gradient explosifs.

<!--en:c62b15e0-->
- **Décodage autorégressif contrôlé (§{sec_decoding}) :** la recherche en faisceau normalisée en longueur sert les tâches contraintes, tandis que température + troncature de queue $\text{top-}p / \text{min-}p$ éliminent les boucles de répétition en génération ouverte.
