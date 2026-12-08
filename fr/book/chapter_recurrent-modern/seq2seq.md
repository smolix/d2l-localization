<!--en:6fe17d03-->
# Apprentissage séquence à séquence

<!--en:58851b82-->
Les modèles de langage des chapitres précédents prolongent une unique séquence : ils lisent du texte et prédisent le jeton suivant. De nombreuses tâches associent au contraire une séquence à une autre séquence de longueur différente, sans alignement terme à terme entre les positions : un traducteur lit une phrase anglaise et en rédige une en français, ou un système de reconnaissance vocale transcrit un extrait audio en mots. La traduction automatique fut le banc d'essai sur lequel les réseaux de neurones ont rivalisé pour la première fois avec les systèmes statistiques à base de segments en 2014 :cite:`Sutskever.Vinyals.Le.2014,Cho.Van-Merrienboer.Gulcehre.ea.2014`. Leur architecture était simple : un premier réseau récurrent lit la source, un second écrit la cible, et un unique vecteur d'état de largeur fixe circule de l'un à l'autre.

<!--en:2f5fea8f-->
Vous avez déjà rencontré les successeurs de cette architecture, à savoir l'attention croisée (:numref:`chap_attention`) et le transformeur encodeur-décodeur (:numref:`sec_transformer`), inventés précisément pour contourner le goulot d'étranglement de ce vecteur unique. Pourquoi revenir ici sur la conception de 2014 ? Parce que ce goulot d'étranglement constitue le sujet central de ce chapitre : chacun des modèles récurrents étudiés dans les sections suivantes comprime son passé dans un état de taille fixe. Nous posons ici l'abstraction encodeur-décodeur ainsi que les métriques lexicales classiques de traduction (`chrF` et `BLEU`), puis nous mesurons directement, sur un banc d'essai d'inversion de chaînes de caractères, la quantité d'information qu'un unique vecteur d'état fixe peut transporter à mesure que l'entrée s'allonge.

<!--en:1ba44304-->
## L'abstraction encodeur-décodeur

<!--en:5eab12a7-->
Associer une séquence à une autre de longueur variable (*apprentissage séquence à séquence* ou *transduction de séquences*) se découpe naturellement en deux modules (:numref:`fig_encoder_decoder`) : un *encodeur* qui consomme la séquence source et la résume dans un état, et un *décodeur* qui consomme cet état et génère la cible un jeton à la fois. Tout ce que le décodeur apprend au sujet de la source doit transiter par cet état.

<!--en:1e283721-->
![L'architecture encodeur-décodeur : l'encodeur lit la séquence source dans un état, et le décodeur génère la séquence cible à partir de cet état.](../img/mdl-modernrnn-encoder-decoder.svg)

<!--en:8a81b761-->
Étant donné une source $x_1, \ldots, x_T$ et une cible $y_1, \ldots, y_{T'}$ (où $T'$ n'est pas nécessairement égal à $T$), le décodeur factorise la probabilité conditionnelle de façon autorégressive exactement comme un modèle de langage (:numref:`sec_language-model`), à ceci près que chaque facteur est conditionné par l'état de l'encodeur $\mathbf{c}$ :

<!--en:ade5b45d-->
Remarquez que la séquence source disparaît du membre de droite, où ne subsiste que $\mathbf{c}$ : l'égalité n'est vérifiée que si $\mathbf{c}$ conserve tout ce dont le décodeur aura besoin concernant la source. Pendant l'entraînement, nous minimisons l'entropie croisée de prédiction du jeton suivant sous forçage par enseignant (teacher forcing, :numref:`subsec_teacher-forcing`), en fournissant en entrée les jetons cibles précédents issus de la vérité terrain ; lors de l'inférence, le décodeur réinjecte ses propres jetons émis jusqu'à produire un jeton de fin de séquence.

<!--en:4f6adba9-->
Deux équipes ont introduit cette architecture récurrente en 2014. :citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014` ont utilisé un encodeur-décodeur à GRU (:numref:`sec_gru`) pour évaluer des paires de segments au sein d'un système de traduction statistique, tandis que l'équipe menée par :citet:`Sutskever.Vinyals.Le.2014` a traduit de l'anglais vers le français de bout en bout à l'aide de LSTM profonds reliés par un unique vecteur. En particulier, Sutskever et ses coauteurs ont fourni la phrase source à l'encodeur *à l'envers* afin que les premiers mots de la traduction ne soient séparés des mots sources correspondants que par quelques pas récurrents, raccourcissant ainsi le chemin du gradient sans modifier la quantité totale d'information que l'état devait retenir.

<!--en:428a8be0-->
Bien que les encodeurs et décodeurs récurrents aient par la suite été supplantés par les transformeurs (tels que Whisper pour la parole :cite:`radford2023whisper` ou les modèles vision-langage de légendage), l'abstraction encodeur-décodeur a perduré. Ce qui a changé dans la :numref:`sec_transformer`, c'est que l'état transmis au décodeur est devenu une séquence comportant un vecteur par jeton source plutôt qu'un unique vecteur pour la source entière. Nous conservons ici l'état à vecteur unique de 2014 car sa limite de capacité est précisément la grandeur que nous souhaitons mesurer.

<!--en:fdb729d2-->
## Évaluation des traductions

<!--en:86beb8d3-->
L'évaluation humaine étant trop lente pour s'insérer dans une boucle d'entraînement, les modèles de traduction automatique sont évalués par recouvrement lexical de $n$-grammes par rapport à une traduction de référence. Les articles de 2014 rapportaient le score BLEU ; les bancs d'essai modernes recommandent désormais de lui préférer chrF au niveau des caractères :cite:`Popovic.2015,Kocmi.Federmann.Grundkiewicz.ea.2021`. Nous les implémentons tous deux ici[\ et les réutilisons dans la :numref:`sec_lm_scoring`]{.content-visible when-profile="staging"}.

<!--en:555b3daa-->
**chrF** compare les $n$-grammes de caractères (espaces supprimés) pour les ordres $n = 1, \ldots, 6$, ce qui évite toute sensibilité à la segmentation en jetons et accorde un crédit partiel aux radicaux communs ou aux flexions proches. Pour chaque ordre $n$, la précision est la fraction des $n$-grammes candidats présents dans la référence, et le rappel est la fraction des $n$-grammes de référence présents dans le candidat (en utilisant l'intersection multi-ensembliste `p & r` afin que les $n$-grammes répétés soient plafonnés à leur effectif dans la référence). En moyennant la précision et le rappel sur les six ordres pour obtenir $P$ et $R$, chrF calcule le score $F_\beta$ :

<!--en:861b7ddb-->
Avec $\beta = 2$, le rappel pèse davantage que la précision.

<!--en:59397f27-->
**BLEU** :cite:`Papineni.Roukos.Ward.ea.2002` mesure les précisions plafonnées $p_n$ de $n$-grammes de mots ($n = 1, \ldots, k$) et multiplie leur moyenne géométrique pondérée par une *pénalité de brièveté* afin que des fragments courts à haute précision ne puissent pas biaiser le score :

<!--en:881910e8-->
Comme il s'agit d'un produit, une seule précision nulle $p_n = 0$ à n'importe quel ordre $n \le k$ annule le score BLEU au niveau de la phrase en le ramenant à $0$. (Le score BLEU standard à l'échelle d'un corpus pondère uniformément les ordres $n \le 4$ par $1/4$ et agrège les effectifs sur l'ensemble du jeu de test, où les effectifs nuls sont rares.)

<!--en:71b3c80a-->
Pour observer comment ces deux métriques divergent sur une phrase isolée, évaluons une copie exacte, une quasi-réussite comportant une flexion erronée sur le troisième mot d'une phrase de six mots, et une paraphrase valide. Comme chaque 4-gramme d'une phrase de six mots chevauche le troisième mot, on a $p_4 = 0$ sur la quasi-réussite, ce qui fait tomber BLEU avec $k = 4$ à zéro tandis que chrF ne perd que les $n$-grammes de caractères recouvrant le *s* surnuméraire.

<!--en:ee3269c5-->
La quasi-réussite obtient 0,91 en chrF et 0,00 en BLEU, tandis que la paraphrase fidèle au sens obtient 0,67 en chrF et 0,00 en BLEU. Comme ces deux métriques comptent le recouvrement de surface plutôt que la sémantique, l'évaluation moderne associe chrF (ou sacreBLEU à l'échelle du corpus :cite:`Post.2018` pour les comparaisons historiques) à des évaluateurs neuronaux appris tels que COMET :cite:`Rei.Stewart.Farinha.ea.2020` ou à des juges LLM.

<!--en:ae313e6e-->
## Le goulot d'étranglement de l'état fixe

<!--en:80e94f5f-->
Quelle part d'une séquence d'entrée peut traverser un unique vecteur d'état ? Le langage naturel mêlant longueur et rareté syntaxique, nous isolons la capacité de l'état au moyen du banc d'essai synthétique d'inversion de chaînes de la :numref:`subsec_reversal-task` : inverser une chaîne aléatoire de $T$ lettres indépendantes tirées uniformément dans un alphabet de 16 symboles. Les lettres étant indépendantes, celles déjà décodées ne livrent aucune information sur la suivante : chaque lettre doit transiter par l'état final $\mathbf{c}$ de l'encodeur. En outre, l'inversion présente naturellement au décodeur en premier le dernier jeton lu par l'encodeur, reproduisant l'ordre d'entrée inversé de Sutskever et al.

<!--en:614c9d24-->
Chaque mini-lot tire de nouvelles chaînes aléatoires. `Reversal` regroupe la chaîne source et la cible inversée décalée vers la droite (préfixée par un jeton de début `V`) dans un unique tenseur `X` destiné à `d2l.train_steps`.

<!--en:8dca99f6-->
En nombre brut de bits, chacune des 16 lettres équiprobables porte $\log_2 16 = 4$ bits, de sorte qu'une chaîne de longueur $T$ transporte $4T$ bits (32 bits pour $T = 8$ ; 256 bits pour $T = 64$). En principe, 64 flottants en simple précision occupent 2048 bits, soit de quoi loger 512 lettres. Combien de lettres un GRU entraîné parvient-il réellement à comprimer puis restituer à travers 64 ou 256 flottants ?

<!--en:1ed9d7eb-->
Conformément à la :numref:`fig_seq2seq_details` et à l'architecture proposée par :citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014`, l'état final $\mathbf{c}$ de l'encodeur GRU sert à la fois à initialiser le décodeur GRU ($\mathbf{s}_0 = \mathbf{c}$) et à être concaténé au plongement d'entrée à chaque pas de décodage :

<!--en:a152926a-->
![Un encodeur-décodeur GRU déroulé sur la tâche d'inversion. L'encodeur lit la source ; son état final $\mathbf{c}$ initialise le décodeur et intervient à chaque pas de décodage. Le décodeur lit la chaîne inversée décalée vers la droite derrière un jeton de début et prédit la chaîne inversée.](../img/mdl-modernrnn-seq2seq.svg)

<!--en:a4ba1544-->
Nous entraînons chaque modèle pendant 1000 pas sur des mini-lots de 128 nouvelles chaînes à l'aide d'AdamW avec une décroissance cosinus de $3 \times 10^{-3}$ jusqu'à zéro (`d2l.LMOptimizer` et `d2l.train_steps`), comme dans la :numref:`sec_transformer`. Nous évaluons l'exactitude par lettre sur 1000 nouvelles chaînes sous forçage par enseignant : les lettres étant indépendantes, fournir en entrée les jetons précédents de vérité terrain ne divulgue aucune information sur la lettre cible suivante tout en évitant que des erreurs précoces de décodage ne faussent la mesure de la capacité de l'état.

<!--en:b890c9bd-->
Nous exécutons deux graines aléatoires pour des largeurs d'état de 64 et 256 sur les longueurs $T \in \{8, 16, 32, 64\}$ (l'exactitude au hasard vaut $1/16 \approx 0.06$).

<!--en:e7fbab9a-->
Pour une largeur de 64, l'exactitude chute de 0,99 en $T = 8$ à environ 0,73 en $T = 16$ et 0,26–0,27 en $T = 64$. Quadrupler la largeur d'état à 256 maintient l'exactitude à 0,99 jusqu'en $T = 16$ et récupère environ la moitié des lettres en $T = 64$. Malgré cela, la capacité effective ne représente qu'une faible fraction des bits bruts en virgule flottante : en $T = 16$, la chaîne ne porte que 64 bits (1 bit par flottant d'état à largeur 64), et pourtant un quart des lettres est perdu. Qui plus est, faire croître la largeur d'état proportionnellement à la longueur de séquence cède encore du terrain ($T = 8$ à largeur 64 atteint 0,99 alors que $T = 32$ à largeur 256 plafonne vers 0,80), car le réseau doit également propager les premières lettres à travers une chaîne plus longue de mises à jour récurrentes non linéaires.

<!--en:0cca73db-->
La traduction automatique neuronale s'est heurtée exactement au même goulot d'étranglement en 2014 :cite:`Cho.Van-Merrienboer.Bahdanau.ea.2014`, ce qui a conduit :citet:`Bahdanau.Cho.Bengio.2014` à introduire l'attention croisée afin que le décodeur puisse consulter l'ensemble des états de l'encodeur (:numref:`sec_attention-scoring-functions`, :numref:`sec_transformer`), résolvant parfaitement l'inversion de longueur 12 en 300 pas au prix d'un cache qui croît linéairement avec la longueur d'entrée. La suite de ce chapitre explore la voie complémentaire : conserver un état de taille fixe, le rendre parallélisable à l'entraînement, l'étendre d'un vecteur à une mémoire matricielle clé-valeur, et enfin le combiner à une faible proportion de couches d'attention.

<!--en:30ac03ff-->
## Résumé

<!--en:57460646-->
L'architecture encodeur-décodeur associe une séquence source de longueur variable à une séquence cible de longueur variable en résumant la source dans un état d'encodeur $\mathbf{c}$ et en conditionnant un décodeur autorégressif par $\mathbf{c}$. La qualité de traduction est couramment mesurée par le recouvrement en $n$-grammes de caractères (chrF) ou par la précision en $n$-grammes de mots assortie d'une pénalité de brièveté (BLEU), complétés par des métriques sémantiques apprises. Sur la tâche synthétique d'inversion de chaînes, un unique vecteur d'état GRU de largeur fixe se dégrade rapidement à mesure que la longueur de séquence augmente, stockant nettement moins d'un bit effectif par coordonnée d'état, ce qui motive à la fois les mécanismes d'attention et les états récurrents structurés de plus haute capacité développés dans le reste de ce chapitre.

<!--en:2294243a-->
## Exercices

<!--en:f2ca1f07-->
1. **BLEU face à chrF.** Évaluez la quasi-réussite et la paraphrase avec `bleu` pour $k = 1, 2, 3, 4$, et expliquez chaque valeur à partir des effectifs de $n$-grammes. Construisez ensuite une phrase candidate sur laquelle chrF et BLEU divergent autant que possible, dans un sens ou dans l'autre, et expliquez quelle propriété de chaque métrique ce candidat exploite.

<!--en:7eaba032-->
1. **Bits transmis par l'état.** L'argument de décompte de cette section indique qu'un état composé de $N$ nombres de $b$ bits chacun peut prendre au plus $2^{Nb}$ valeurs.
    1. Montrez qu'inverser sans erreur toute chaîne de $T$ lettres sur un alphabet de 16 lettres exige $Nb \ge 4T$.
    1. Soit $p$ l'exactitude par lettre du décodeur, mesurée comme dans cette section en fournissant les lettres précédentes exactes en entrée. Utilisez l'inégalité de Fano (:numref:`subsec_mdl-fano`) et la règle de la chaîne de l'information mutuelle pour montrer qu'au moins $T\,(4 - H_\textrm{b}(1 - p) - (1 - p)\log_2 15)$ bits d'information sur la chaîne ont transité par $\mathbf{c}$, où $H_\textrm{b}$ désigne l'entropie binaire en bits.
    1. Évaluez cette borne pour chaque entrée du tableau et comparez-la à $32N$. Combien de bits par nombre l'encodeur entraîné utilise-t-il, et cette valeur dépend-elle de $T$ ?
    1. Entraînez le modèle de largeur 64 quatre fois plus longtemps pour chaque longueur. Quelles longueurs gagnent le plus, et la dégradation avec la longueur disparaît-elle ? Qu'indique votre réponse quant au fait de savoir si la limite provient de l'état ou de l'entraînement ?

<!--en:37702c16-->
1. **L'astuce de Sutskever annulée.** Notre tâche d'inversion possède déjà la disposition que l'inversion de la source conférait à Sutskever et al. : la première lettre à écrire est la dernière lue. Annulez cet effet en fournissant la source à l'envers à l'encodeur, de sorte que le décodeur doive copier la chaîne dans l'ordre même où l'encodeur l'a lue.
    1. Pour chaque lettre, comptez le nombre de pas séparant sa lecture de son écriture, en inversion et en copie. Quelle tâche présente les dépendances les plus courtes en moyenne, et laquelle possède la dépendance individuelle la plus courte ?
    1. Entraînez les deux tâches pour une largeur de 64 et $T = 16$, et mesurez l'exactitude globale ainsi qu'à chaque position de sortie. Quelle tâche s'apprend le plus facilement ? Votre réponse concorde-t-elle avec l'argument avancé par :citet:`Sutskever.Vinyals.Le.2014` en faveur de l'inversion de la source ?

<!--en:220d0aa1-->
1. **Le contexte à chaque pas.** Transmettez le contexte $\mathbf{c}$ au décodeur uniquement comme état initial, à la manière de Sutskever et al., et non comme entrée à chaque pas. Comment cela modifie-t-il les exactitudes pour chaque longueur, et pourquoi répéter le contexte peut-il aider un petit modèle ?

<!--en:b9b75206-->
[Discussions](https://d2l.discourse.group/t/1062)

<!--en:28d28eff-->
[Discussions](https://d2l.discourse.group/t/18022)

<!--en:8a96e8a4-->
Apprentissage séquence à séquence et goulot d'étranglement de l'état fixe<br>**abstraction encodeur-décodeur · métriques chrF et BLEU · inversion de chaînes · capacité effective en bits**

<!--en:3b0ea163-->
::: {.slide title="De la prédiction sur flux unique à la transduction de séquences"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:1069d597-->
- **Transduction non alignée :** la traduction, la reconnaissance vocale et le résumé associent une source $x_{1:T}$ à une cible $y_{1:T'}$ avec $T' \neq T$ et des réordonnancements non monotones.

<!--en:a3f0445e-->
- **L'architecture à goulot d'étranglement de 2014 :** un RNN encodeur comprime $x_{1:T}$ en un unique vecteur fixe $\mathbf{c} \in \mathbb{R}^d$, à partir duquel un RNN décodeur génère $y_{1:T'}$.

<!--en:45b4a084-->
- **Pourquoi la mesurer :** quantifie la capacité exacte en bits d'un unique vecteur récurrent.

<!--en:fe6d59cb-->
::: {.slide title="L'architecture encodeur-décodeur"}

<!--en:a44094ec-->
[Abstraction architecturale]{.kicker}

<!--en:0859368c-->
- **Module encodeur :** consomme les jetons sources $x_1, \ldots, x_T$ de longueur arbitraire $T$ et produit un état résumé $\mathbf{c}$ de dimension fixe.

<!--en:e9bede1f-->
- **Module décodeur :** consomme $\mathbf{c}$ et génère les jetons cibles $y_1, \ldots, y_{T'}$ pas à pas jusqu'à émettre un jeton de fin de séquence.

<!--en:09099778-->
**Invariant du goulot d'étranglement informationnel :** tout ce que le décodeur sait de la séquence source doit transiter par l'état $\mathbf{c}$.

<!--en:453e60b0-->
::: {.slide title="Le décodeur comme modèle autorégressif conditionné"}

<!--en:8ce8ef8f-->
[Formulation probabiliste]{.kicker}

<!--en:fa83f982-->
- **Hypothèse de statistique suffisante :** n'est vérifiée que si $\mathbf{c}$ retient chaque détail de la source requis par $y_{1:T'}$.

<!--en:d5d63c30-->
- **Entraînement et inférence :** entraîné en parallèle par **forçage par enseignant** sur les préfixes de vérité terrain ; décodé de façon autorégressive jusqu'à `<eos>`.

<!--en:739a7c01-->
::: {.slide title="La percée de 2014 en traduction automatique neuronale"}

<!--en:589b5289-->
[Contexte historique]{.kicker}

<!--en:6f509bf6-->
- **Cho et al. ainsi que Sutskever et al. (2014) :** ont introduit l'évaluation de segments par GRU et la traduction anglais$\to$français par LSTM à 4 couches à travers un unique vecteur $\mathbf{c}$.

<!--en:a32e041f-->
- **Astuce d'inversion de la source :** fournir $x_T, \ldots, x_1$ plaçait $x_1$ juste à côté de $y_1$, réduisant le décalage initial de $T+1$ à $2$ pas.

<!--en:e89313f7-->
- **Le mur des 20 mots :** la qualité s'effondrait malgré tout dès que les phrases dépassaient $20$ à $30$ mots.

<!--en:e6ac03a7-->
::: {.slide title="Évaluation lexicale : score F de n-grammes de caractères (chrF)"}

<!--en:7802915d-->
[Métriques de traduction]{.kicker}

<!--en:5e5aaf70-->
- **$1\ldots 6$-grammes de caractères :** supprime les espaces et compte les sous-chaînes de caractères, récompensant les radicaux partagés sans sensibilité au segmenteur.

<!--en:6541414b-->
- **Pondéré vers le rappel ($\beta = 2$) :** plafonne les effectifs candidats à ceux de la référence (`p & r`) et accorde au rappel un poids $4\times$ supérieur à la précision.

<!--en:2a44d986-->
::: {.slide title="Précision en n-grammes de mots et pénalité de brièveté (BLEU)"}

<!--en:7802915d-2-->
[Métriques de traduction]{.kicker}

<!--en:8df5a05b-->
- **Pénalité de brièveté (BP) :** pénalise exponentiellement les candidats trop courts qui exploitent artificiellement la précision en 1-grammes.

<!--en:b871abac-->
- **Fragilité aux zéros :** un seul $p_n = 0$ réduit à $0$ l'intégralité du produit BLEU au niveau de la phrase.

<!--en:31a6cb4f-->
::: {.slide title="Écueil : zéros du BLEU par phrase et paraphrases"}

<!--en:0096d524-->
[Modes de défaillance des métriques]{.kicker}

<!--en:3663512c-->
Comparaison de `chrF` et de `BLEU` par phrase ($k = 4$) sur une référence de 6 mots `'we will visit our grandparents tomorrow'` :

<!--en:8df77fa6-->
- **Quasi-réussite (`'visits'` au mot 3) :** dans une phrase de 6 mots, il n'existe que trois 4-grammes de mots (`1..4`, `2..5`, `3..6`) et *chacun d'eux* contient le mot 3 ; ainsi $p_4 = 0$ fait chuter BLEU à **$0.00$**, tandis que `chrF` attribue un score nuancé de **$0.91$**.

<!--en:c6a4c725-->
- **Paraphrase sémantique (`'are going to see'`) :** obtient **$0.00$** en BLEU et **$0.67$** en `chrF`, soit moins que la quasi-réussite agrammaticale.

<!--en:31a4b1ae-->
Associer `chrF` au niveau des caractères (ou `sacreBLEU` sur corpus) à des évaluateurs sémantiques appris tels que COMET ou des juges LLM.

<!--en:95cfadfa-->
::: {.slide title="Isoler la capacité de l'état par inversion de chaînes aléatoires"}

<!--en:da06fac8-->
[L'expérience du goulot d'étranglement]{.kicker}

<!--en:5a780f3c-->
- **Chaînes i.i.d. uniformes ($V = 16$) :** inverser $T$ lettres aléatoires ($4\text{ bits/letter}$) force le passage des $4T$ bits à travers $\mathbf{c} \in \mathbb{R}^d$.

<!--en:90b7eff0-->
- **Aucun raccourci de modèle de langage :** les lettres déjà décodées $y_{<t'}$ n'apportent aucune information mutuelle sur $y_{t'}$.

<!--en:aca19258-->
- **Ordre initial optimal :** la dernière entrée $x_T$ est émise en premier ($y_1 = x_T$), tandis que $x_1$ doit survivre à $2T$ pas.

<!--en:1fd21ff3-->
::: {.slide title="Encodeur-décodeur GRU déroulé sur l'inversion de chaînes"}

<!--en:1201dc49-->
[Architecture du modèle]{.kicker}

<!--en:a0c915d1-->
- Suivant Cho et al. (2014), l'état final $\mathbf{c} \in \mathbb{R}^d$ de l'encodeur initialise à la fois le décodeur GRU ($\mathbf{s}_0 = \mathbf{c}$) et est concaténé au plongement de jeton à chaque pas de décodage $t'$, afin que le décodeur n'ait jamais à dépenser sa capacité d'état simplement pour mémoriser $\mathbf{c}$.

<!--en:fd2a4ffc-->
::: {.slide title="Capacité théorique en information et compression apprise"}

<!--en:a8009656-->
[Analyse par décompte de bits]{.kicker}

<!--en:cbb7359d-->
- **Bits matériels bruts et entropie de la chaîne :** un vecteur `float32` de taille $d = 64$ contient $2{,}048$ bits bruts, alors que $T \in \{8, 16, 64\}$ lettres n'exigent que $32, 64, 256$ bits ($0.5$ à $4.0$ bits par flottant).

<!--en:73cd036c-->
- **Sonde sous forçage par enseignant :** mesure combien de bits la descente de gradient comprime effectivement dans $\mathbf{c}$ sans accumulation d'erreurs autorégressives.

<!--en:28518481-->
::: {.slide title="Capacité empirique de l'état selon la longueur et la largeur"}

<!--en:51ab32f2-->
[Résultats du banc d'essai d'inversion]{.kicker}

<!--en:ed030305-->
Exactitude par lettre sous forçage par enseignant sur $1{,}000$ nouvelles chaînes après $1{,}000$ pas d'AdamW (taille du lot $128$, deux graines par entrée ; tirage au hasard $= 1/16 \approx 0.06$) :

<!--en:55e06ecb-->
::: {.slide title="Pourquoi les états récurrents entraînés stockent moins de 1 bit/flottant"}

<!--en:bc40f265-->
[Interprétation du goulot d'étranglement]{.kicker}

<!--en:8773da3c-->
Trois constats quantitatifs ressortent du tableau de capacité en inversion :

<!--en:ab86072d-->
- **Chute brutale au-delà de 0,5 bit/flottant :** à largeur $d = 64$, l'exactitude tombe de **$0.99$** en $T = 8$ ($0.5\text{ bits/float}$) à **$0.72\text{--}0.74$** en $T = 16$ ($1\text{ bit/float}$) et **$0.26\text{--}0.27$** en $T = 64$ ($4\text{ bits/float}$).

<!--en:9cb80a0d-->
- **Un état plus large décale la courbe vers la droite :** quadrupler la largeur d'état à $d = 256$ maintient une exactitude de **$0.99$** en $T = 16$ et récupère environ la moitié des lettres ($0.50$–$0.51$) en $T = 64$.

<!--en:87372511-->
- **Une mise à l'échelle proportionnelle de la largeur perd encore du terrain :** à ratio lettres par flottant d'état constant ($T/d = 1/8$), $T = 8$ en $d = 64$ atteint $0.99$, tandis que $T = 32$ en $d = 256$ descend à $\sim 0.80$ car les premiers caractères doivent survivre à $4\times$ plus de transitions GRU non linéaires.

<!--en:1742d396-->
::: {.slide title="Deux issues hors du goulot d'étranglement du vecteur unique"}

<!--en:b55f05af-->
[Carrefour architectural]{.kicker}

<!--en:4dd601f2-->
- **Voie 1 – Attention croisée (chapitre §{num:chap_transformers}) :** conserve l'ensemble des $T$ états de l'encodeur $[\mathbf{h}_1, \ldots, \mathbf{h}_T]$ pour une consultation dynamique exacte au prix d'une mémoire en $O(T)$.

<!--en:4d4d8d7b-->
- **Voie 2 – États structurés et matriciels (§{sec_linear-recurrence}–§{num:sec_hybrids}) :** conserve un état d'inférence en $O(1)$ en passant aux balayages linéaires parallèles, aux matrices clé-valeur $d_v \times d_k$ à produit dyadique, à l'effacement par règle delta et aux hybrides parcimonieux 3:1 avec l'attention.

<!--en:1d07be5f-->
::: {.slide title="Vérification des acquis : métriques n-grammes et budget de bits"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:d3534d8c-->
Vérifier l'assimilation des concepts à l'aide de ces trois questions :

<!--en:eaae61c9-->
1. Pourquoi le score BLEU au niveau de la phrase avec $k = 4$ attribue-t-il exactement $0.0$ à la quasi-réussite de six mots *we will visits our grandparents tomorrow*, alors que cinq mots sur six sont exacts ?

<!--en:0786d398-->
2. Pourquoi évaluer l'exactitude d'inversion de chaînes sous forçage par enseignant lorsqu'on mesure la capacité de l'état $\mathbf{c}$ de l'encodeur ?

<!--en:465ff839-->
3. Si un encodeur de largeur $64$ atteint une exactitude d'inversion de $100\%$ sur des chaînes aléatoires de longueur $T = 8$ issues d'un alphabet de $16$ lettres, combien de bits effectifs par coordonnée d'état transmet-il ?

<!--en:557b98b6-->
**Réponses :**

<!--en:a282c88f-->
1. Chaque 4-gramme de mots d'une phrase de six mots contient le mot 3 ; la forme erronée *visits* ne laisse donc aucun 4-gramme commun et $p_4 = 0$, ce qui annule le produit.

<!--en:3a57eec0-->
2. En décodage libre, un seul jeton erroné dès le pas $t'=1$ dévie la trajectoire récurrente du décodeur et corrompt les pas suivants ; comme les lettres aléatoires sont indépendantes, le forçage par enseignant ne divulgue aucune information sur $y_{t'}$ tout en isolant ce que contient $\mathbf{c}$.

<!--en:93f8978d-->
3. Chaque lettre porte $\log_2 16 = 4$ bits, donc $8$ lettres portent $32$ bits répartis sur $64$ flottants : **$0.5\text{ effective bits per float}$** (0,5 bit effectif par flottant sur $32$ bits bruts).

<!--en:67fc34a4-->
::: {.slide title="Résumé : apprentissage séquence à séquence et capacité"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:48b1e2c3-->
| Composant / Concept | Forme mathématique | Propriété clé / Limite |

<!--en:b6e62c2c-->
| **Encodeur** | $\mathbf{c} = f_{\text{enc}}(x_1, \ldots, x_T) \in \mathbb{R}^d$ | Comprime une source de longueur variable dans un vecteur $\mathbf{c}$ de taille fixe |

<!--en:7e20f4e1-->
| **Décodeur autorégressif** | $\prod_{t'=1}^{T'} P(y_{t'} \mid y_{<t'}, \mathbf{c})$ | Suppose que $\mathbf{c}$ conserve toute l'information source requise par la cible |

<!--en:9188f53d-->
| **Métrique chrF** | $F_2 = \frac{5PR}{4P + R}$ sur les $1\ldots 6$-grammes de caractères | Robuste aux flexions et à la segmentation ; récompense le recouvrement partiel des radicaux |

<!--en:9b9ab70b-->
| **Métrique BLEU** | $\exp(\min(0, 1 - \ell_{\text{ref}}/\ell_{\text{cand}})) \prod_{n=1}^k p_n^{w_n}$ | Le produit géométrique s'annule à $0$ sur une phrase si un seul $p_n = 0$ |

<!--en:f9a6bfdb-->
| **Goulot du vecteur fixe** | $4T$ bits de chaîne aléatoire dans $d$ flottants | Un GRU entraîné stocke $< 1\text{ bit/float}$ ($0.99 \to 0.26$ de $T=8 \to 64$ en $d=64$) |

<!--en:9bd260f2-->
| **Remèdes architecturaux** | Attention croisée (cache en $O(T)$) ou état matriciel ($O(1)$) | L'attention stocke tous les jetons ; §{sec_linear-recurrence}–§{num:sec_hybrids} bâtissent des états rapides à haute capacité |
