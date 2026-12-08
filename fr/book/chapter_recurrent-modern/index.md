<!--en:e79c11de-->
# Modèles à espace d'états

<!--en:392d9d59-->
Les réseaux récurrents du :numref:`chap_rnn` lisent le texte un *jeton* (token) après l'autre et transportent ce qu'ils ont lu dans un *état* de taille fixe. Générer le millionième jeton coûte donc autant que générer le dixième. Les transformeurs du :numref:`chap_transformers` conservent au contraire chaque jeton : répondre à une question portant sur un long rapport maintient en mémoire une clé et une valeur pour chaque jeton du rapport (:numref:`sec_kv-cache`), de sorte que la mémoire comme le calcul par jeton croissent avec la longueur du contexte. Pourtant, dans la :numref:`sec_gpt`, un réseau récurrent ordinaire aussi grand que notre GPT s'est laissé distancer dès les premiers octets de contexte sans jamais combler son retard. Un meilleur réseau récurrent peut-il refermer cet écart, et à partir de quelle longueur le coût croissant de l'attention commence-t-il à peser ?

<!--en:3f113345-->
Deux obstacles se dressent sur cette voie. Les réseaux récurrents classiques mettent leur état à jour de manière non linéaire, ce qui oblige l'entraînement à progresser un pas à la fois et laisse l'essentiel d'un GPU inactif. Par ailleurs, un état de taille fixe doit oublier, et donc choisir ce qu'il conserve. Les réponses proviennent de trois horizons : les portes des années 1990 :cite:`Hochreiter.Schmidhuber.1997,Gers.Schmidhuber.Cummins.2000`, les systèmes dynamiques linéaires de l'automatique :cite:`Kalman.1960`, importés en apprentissage profond sous forme de couches entraînables :cite:`Gu.Dao.Ermon.ea.2020,Gu.Goel.Re.2022`, et l'attention sans softmax :cite:`Katharopoulos.Vyas.Pappas.ea.2020`. Ces trois approches convergent vers des couches récurrentes qui s'entraînent en parallèle et calculent une forme d'attention linéaire. Chaque couche récurrente de ce chapitre possède un état, une *mise à jour* qui intègre chaque jeton et une *lecture* qui calcule la sortie. Les automaticiens appellent un tel système un *modèle à espace d'états* ; le titre du chapitre emploie ce terme dans ce sens large, tandis que la :numref:`sec_ssm` l'utilise au sens restreint d'un système linéaire en temps continu.

<!--en:f74c7bba-->
Nous commençons par les portes, qui permettent à un réseau d'apprendre quoi conserver, ainsi que par l'encodeur-décodeur de 2014, dont l'unique vecteur d'état crée un goulot d'étranglement mesurable. Trois modifications rendent ensuite l'état rapide et sélectif : une mise à jour linéaire évaluable en parallèle sur toutes les positions et chronométrée face à l'attention (:numref:`subsec_linear-recurrence-cost`) ; des décroissances à échelles de temps multiples discrétisées à partir du temps continu ; et des pas dépendant de l'entrée qui laissent chaque jeton décider de ce qu'il écrit et de ce qu'il oublie. Étendre l'état d'un vecteur à une matrice le transforme en une mémoire associative de paires clé-valeur dont nous pouvons calculer la capacité et affiner la règle d'écriture grâce à la règle delta. Enfin, intercaler quelques couches d'attention complète restaure le rappel exact qu'aucun état de taille fixe ne possède, un schéma hybride adopté par plusieurs modèles de langage en production :cite:`Lieber.Lenz.Bata.ea.2024,Qwen.Team.2025`.

<!--en:dfa95979-->
En première lecture, la :numref:`sec_seq2seq`, l'établissement en temps continu de la :numref:`sec_ssm`, ainsi que les algorithmes par blocs de la :numref:`sec_matrix-state` et de la :numref:`sec_deltanet` peuvent attendre. De petites tâches synthétiques, conçues chacune pour isoler une capacité mémorielle précise, mettent ces mécanismes à l'épreuve, et le banc d'essai textuel au niveau des octets de la :numref:`sec_gpt` évalue le comportement de chaque mélangeur sur la langue.

<!--en:23491531-->
Modèles à espace d'états et architectures récurrentes modernes<br>**récurrences à portes · balayages associatifs parallèles · SSM structurés et sélectifs · mémoires matricielles · règle delta · hybrides**

<!--en:6c404a39-->
::: {.slide title="Le dilemme des longs contextes : cache KV face à un état fixe"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:083abb07-->
- **Attention causale (cache KV en $O(T)$) :** stocke 4 Ko/jeton ($8$ têtes KV $\times 128$ en fp16), atteignant **$512\text{ MB}$/couche** pour $T = 128\text{K}$ avec $O(T^2 d)$ FLOP de scores.

<!--en:c82e955b-->
- **État récurrent (mémoire en $O(1)$) :** compresse l'historique dans un état fixe de **$2\text{ MB}$** (Mamba-2 pour $d=4{,}096$), dépassé par le cache KV dès $T = 512$ jetons.

<!--en:89f54574-->
- **Question centrale :** un état en $O(1)$ peut-il s'entraîner en parallèle sur GPU et égaler le rappel d'un transformeur ?

<!--en:3e921c00-->
::: {.slide title="Deux obstacles à la modernisation des réseaux récurrents"}

<!--en:c93f079a-->
[Défis fondamentaux]{.kicker}

<!--en:7a0f3109-->
- **Obstacle 1 (profondeur séquentielle en $O(T)$) :** la non-linéarité $\tanh(\mathbf{W}_{\textrm{hh}}\mathbf{h}_{t-1})$ bloque le parallélisme GPU ; les transitions affines (§{sec_linear-recurrence}–§{num:sec_mamba}) s'exécutent en $O(\log_2 T)$ étapes de balayage parallèle.

<!--en:d6715935-->
- **Obstacle 2 (décroissance d'un vecteur fixe) :** un état 1D $\mathbf{h}_t \in \mathbb{R}^d$ brouille les faits ; des pas $\Delta_t$ multi-échelles, des états matriciels $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ et la règle delta (§{sec_ssm}–§{num:sec_deltanet}) ajoutent un adressage clé-valeur.

<!--en:3508a84f-->
- **Vue unificatrice par espace d'états :** chaque mélangeur possède un **état**, une **mise à jour d'écriture** et une **lecture**.

<!--en:ae20dcc7-->
::: {.slide title="Progression architecturale au fil du chapitre §{num:chap_modern_rnn}"}

<!--en:99e0030a-->
[Plan du chapitre]{.kicker}

<!--en:11633585-->
- **Des portes aux balayages linéaires (§{sec_lstm}–§{num:sec_mamba}) :** progresse des portes séquentielles LSTM/GRU et des goulots d'étranglement Seq2Seq vers les balayages parallèles `minGRU`, `S4D` multi-échelle et le modèle sélectif `Mamba`.

<!--en:2157051e-->
- **Des vecteurs aux mémoires matricielles (§{sec_matrix-state}–§{num:sec_deltanet}) :** étend l'état en une matrice clé-valeur par produit dyadique (`GLA`), affinée par une correction d'erreur en ligne avec lecture avant écriture (`GatedDeltaNet`).

<!--en:be69c8fa-->
- **Hybrides à attention parcimonieuse (§{sec_hybrids}) :** intercale 1 couche d'attention complète toutes les 3 couches récurrentes pour franchir le plafond de recouvrement de Welch.

<!--en:08af958d-->
::: {.slide title="Tests synthétiques de résistance et banc d'essai linguistique"}

<!--en:48261854-->
[Méthodologie empirique]{.kicker}

<!--en:37e19683-->
- **Cinq sondes ciblées de capacités :** rappel différé (horizon de demi-vie), inversion de chaîne (capacité en bits/flottant), copie sélective ($\Delta_t$ dépendant du jeton), rappel associatif (limite de rang de Welch) et réassociation de clés (effacement par la règle delta).

<!--en:d775306c-->
- **Banc d'essai linguistique unifié (`SeqLM`) :** chaque mélangeur de séquences est évalué au sein exactement du même empilement résiduel pré-normalisé à 4 blocs sur WikiText-103 au niveau des octets.

<!--en:5d26d31c-->
::: {.slide title="Comment parcourir le chapitre §{num:chap_modern_rnn}"}

<!--en:123f19cf-->
[Guide d'étude]{.kicker}

<!--en:778f6c8d-->
- **Fil directeur architectural :** suivre **§{sec_lstm} (portes)** $\to$ **§{sec_linear-recurrence} (récurrences linéaires et balayages parallèles)** $\to$ **§{sec_mamba} (SSM sélectifs / Mamba)** $\to$ **§{sec_matrix-state}–§{num:sec_deltanet} (mémoires matricielles et DeltaNet)** $\to$ **§{sec_hybrids} (architectures hybrides)**.

<!--en:09476881-->
- **Fondements historiques et théoriques de l'information (§{sec_seq2seq}) :** réexamine l'encodeur-décodeur de 2014 et les métriques de traduction (`chrF`, `BLEU`) pour mesurer à quelle vitesse un unique vecteur d'état sature lorsque la longueur d'entrée croît.

<!--en:303c4c1a-->
- **Développements mathématiques pouvant attendre en première lecture :** discrétisation en temps continu par bloqueur d'ordre zéro dans **§{sec_ssm}** et algorithmes par blocs semi-séparables dans **§{sec_matrix-state}–§{num:sec_deltanet}**.

<!--en:8560637e-->
- **Comparaisons contrôlées par le code :** chaque mélangeur s'insère dans la même architecture résiduelle pré-normalisée `SeqLM` avec initialisation de LeCun afin que les écarts reflètent uniquement le mélangeur de séquences.

<!--en:8f6fc707-->
**À suivre (§{sec_lstm} Réseaux récurrents à portes) :** comment des portes sigmoïdes créent un chemin de décroissance terme à terme appris, et pourquoi l'initialisation du biais des portes détermine si l'entraînement découvre une mémoire à longue portée.
