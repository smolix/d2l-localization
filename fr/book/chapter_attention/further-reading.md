<!--en:7902ddfd-->
# Lectures complémentaires

<!--en:7ca3a29b-->
Les sections précédentes ont développé une conception représentative pour chaque composante de la couche : la recherche pondérée par softmax (:numref:`sec_queries-keys-values`), le score de produit scalaire mis à l'échelle et le masquage (:numref:`sec_attention-scoring-functions`), l'auto-attention multi-têtes et à requêtes groupées (:numref:`sec_multihead-attention`), les encodages positionnels (:numref:`sec_positional-information`), le softmax en ligne tuilé (:numref:`sec_attention-at-scale`), l'attention à fenêtre glissante et l'attention linéaire (:numref:`sec_windowed-linear-attention`), ainsi que les circuits mécanistes (:numref:`sec_what-attention-computes`). Cette section passe en revue les variantes apparentées, les raffinements architecturaux des modèles récents à poids ouverts et la littérature primaire.

<!--en:f9243964-->
## La recherche pondérée et sa normalisation

<!--en:eacf96f0-->
### L'attention comme mémoire associative

<!--en:7ac2ec98-->
:citet:`Ramsauer.Schafl.Lehner.ea.2021` relient l'attention softmax aux mémoires associatives classiques en montrant qu'un pas d'attention softmax correspond à une mise à jour unique d'un *réseau de Hopfield moderne* continu dont les motifs mémorisés sont les lignes de clés et de valeurs. La température inverse ($1/\sigma^2$ en régression à noyau, $1/\sqrt{d}$ dans l'attention par produit scalaire) détermine si les points fixes sont des motifs mémorisés individuels (haute température inverse) ou des moyennes métastables sur plusieurs motifs (basse température inverse). Sous cet angle, ils observent que les premières couches d'encodeurs préentraînés tels que BERT opèrent principalement dans le régime de moyennage large, tandis que les couches plus profondes opèrent dans le régime de récupération sélective. Les largeurs de bande adaptatives en estimation à noyau :cite:`Silverman86` correspondent à des températures de softmax dépendant de la requête ou de la tête.

<!--en:43012c03-->
### Alignement monotone

<!--en:f1a68df5-->
Un an avant l'introduction par :citet:`Bahdanau.Cho.Bengio.2014` de l'alignement par contenu non contraint pour la traduction automatique, :citet:`Graves.2013` a proposé un mécanisme différentiable d'attention *monotone* fondé sur la position pour la synthèse d'écriture manuscrite, paramétrant un mélange de fenêtres gaussiennes dont les positions moyennes avancent de manière monotone à chaque trait de plume : un biais inductif adapté à la parole et à l'écriture manuscrite (:cite:`rabiner1993fundamentals`), mais trop restrictif pour les inversions d'ordre des mots en traduction (:numref:`subsec_learned-alignment`).

<!--en:eeca9527-->
### Des poids dont la somme n'est pas nécessairement égale à un

<!--en:2a2284eb-->
Comme la somme d'une ligne de softmax doit valoir un, une requête dépourvue de clés pertinentes déverse souvent sa masse de probabilité sur le jeton initial : le *puits d'attention* (attention sink) de la :numref:`subsec_cross-attention-alignment` et de la :numref:`sec_what-attention-computes` (voir aussi la :numref:`subsec_kv-cache-sinks`). :citet:`Sun.Chen.Kolter.ea.2024` associent les puits d'attention à des activations aberrantes massives dans le flux résiduel qui jouent le rôle de termes de biais implicites, tandis que, selon :citet:`Barbero.Arroyo.Gu.ea.2025`, ces puits évitent l'effondrement des représentations dans les transformeurs profonds à long contexte en offrant une cible neutre sans effet.

<!--en:ce9a76df-->
Plusieurs architectures récentes assouplissent la contrainte de somme unité afin que les têtes puissent rester inactives sans recourir à un jeton d'entrée servant de puits :

<!--en:09c2859d-->
* **L'attention sigmoïde** :cite:`Ramapuram.Danieli.Dhekane.ea.2025` remplace le softmax ligne par ligne par une sigmoïde logistique élément par élément décalée de $-\log n$, initialisant les poids au voisinage de $1/(n + 1)$.

<!--en:749a28e7-->
* **L'attention à portes** (gated attention) :cite:`Qiu.Wang.Zheng.ea.2025`, utilisée dans Qwen3-Next :cite:`Qwen.Team.2025`, multiplie la sortie softmax de chaque tête par une porte sigmoïde dépendant de l'entrée.

<!--en:20df9920-->
* **Les logits de puits apprenables**, utilisés dans `gpt-oss` :cite:`OpenAI.2025`, ajoutent au dénominateur du softmax un score de clé virtuelle entraînable sans vecteur de valeur associé.

<!--en:8a6f1e90-->
* **L'attention différentielle** :cite:`Ye.Dong.Xia.ea.2025` soustrait deux distributions softmax par tête afin d'annuler le bruit de fond en mode commun porté sur les clés non pertinentes.

<!--en:c599fa90-->
## Auto-attention et têtes

<!--en:56792267-->
### Origines et redondance des têtes

<!--en:98988fa9-->
L'auto-attention est issue des récurrences d'*intra-attention* :cite:`Cheng.Dong.Lapata.2016`, de l'attention décomposable sans récurrence pour l'inférence en langue naturelle :cite:`Parikh.Tackstrom.Das.ea.2016` et des plongements de phrases multi-lignes avec pénalités de diversité :cite:`Lin.Feng.Santos.ea.2017`, avant l'unification par :citet:`Vaswani.Shazeer.Parmar.ea.2017` de l'auto-attention multi-têtes projetée au sein du transformeur.

<!--en:c8e64bf8-->
Si la multiplicité des têtes est indispensable pour franchir le goulot d'étranglement du mélange unique (:numref:`subsec_one-mixture-bottleneck`), les modèles entraînés présentent souvent une forte redondance entre têtes au moment de l'inférence : :citet:`Michel.Levy.Neubig.2019` et :citet:`Voita.Talbot.Moiseev.ea.2019` ont montré qu'une grande proportion des têtes de BERT et des modèles de traduction neuronale peut être élaguée a posteriori au prix d'une dégradation minime, laissant subsister un noyau de têtes positionnelles, syntaxiques et dédiées aux mots rares. Dans les architectures modernes, l'efficacité en paramètres et en mémoire cache est obtenue dès avant l'entraînement grâce à l'attention à requêtes groupées (:numref:`subsec_kv-head-sharing`, :numref:`sec_kv-cache-reduction`).

<!--en:d5ac1b26-->
## Positions

<!--en:1d6cd3d9-->
### Positions relatives apprises

<!--en:b7c78f35-->
Avant RoPE, les décalages relatifs étaient injectés au moyen de plongements de clés entraînables par décalage :cite:`shaw2018self`, de logits relatifs indexés en biais dans le Music Transformer :cite:`huang2018music`, ou de biais scalaires par classes logarithmiques de distance dans T5 :cite:`raffel2020exploring`. ALiBi a remplacé ces classes apprises par des pentes linéaires fixes, et RoPE a obtenu une dépendance exacte des scores au seul décalage grâce à des rotations de coordonnées sans paramètres.

<!--en:fe39c899-->
### RoPE dans les modèles entraînés

<!--en:ac7d606f-->
Les modèles à poids ouverts ont progressivement augmenté la fréquence de base $b$ de RoPE afin de prendre en charge des contextes plus longs : de $b = 10^4$ dans Llama 2 à $5 \times 10^5$ dans Llama 2 Long :cite:`Xiong.Liu.Molybog.ea.2024` et Llama 3 :cite:`Grattafiori.Dubey.Jauhri.ea.2024`, puis $10^6$ dans les couches globales de Gemma 3 :cite:`Gemma.Team.2025`. Augmenter $b$ déplace davantage de paires de coordonnées vers le régime lent dont la longueur d'onde excède la fenêtre d'entraînement (:numref:`subsec_pos-context-extension`). :citet:`Barbero.Vitvitskyi.Perivolaropoulos.ea.2025` montrent que les modèles entraînés utilisent les paires RoPE de haute fréquence pour les têtes positionnelles (comme les têtes de jeton précédent) et les paires de basse fréquence comme des canaux sémantiques quasi invariants à la position, ce qui motive *p-RoPE*, qui annule complètement les fréquences les plus basses afin d'éviter la dérive des canaux sémantiques à très grande distance. Pour l'extension de contexte en post-entraînement au-delà de YaRN :cite:`Peng.Quesnelle.Fan.ea.2024`, *LongRoPE* :cite:`Ding.Zhang.Zhang.ea.2024` recourt à une recherche évolutionnaire sur des facteurs d'échelle par dimension afin d'étendre les fenêtres de contexte jusqu'à 2 millions de jetons (2M).

<!--en:7bbb09f7-->
### Généralisation en longueur et exploitation des longs contextes

<!--en:ad37b40d-->
:citet:`Chi.Fan.Rudnicky.ea.2023` analysent le champ récepteur effectif d'ALiBi, confirmant notre observation de la :numref:`subsec_pos-experiment` selon laquelle une perplexité constante en extrapolation reflète un fenêtrage local plutôt qu'une récupération à longue portée. Pour les modèles causaux sans encodage positionnel (NoPE, :cite:`Haviv.Ram.Press.ea.2022`), :citet:`Wang.Ji.Wu.ea.2024` montrent que l'entropie d'attention croît avec la longueur de séquence et peut être compensée par un réglage de température par tête, mécanisme employé à l'inférence dans les couches globales NoPE de Llama 4 :cite:`Meta.2025`. Enfin, une faible perplexité globale sur de longs documents ne garantit pas une récupération efficace sur toute la fenêtre : :citet:`Liu.Lin.Hewitt.ea.2024` mettent en évidence un phénomène d'*oubli du milieu de contexte* (lost in the middle), où l'exactitude chute nettement lorsque les faits pertinents figurent au milieu d'un long contexte plutôt que près du début ou de la fin[ (voir :numref:`sec_lm_long_context`)]{.content-visible when-profile="staging"}.

<!--en:a4651e26-->
## Coût de calcul

<!--en:b1ef82f1-->
### Premières approximations de complexité linéaire

<!--en:8871cfcf-->
Avant FlashAttention, de nombreuses architectures approchaient la matrice d'attention $n \times n$ : *Performer* :cite:`Choromanski.Likhosherstov.Dohan.ea.2021` utilisait des caractéristiques aléatoires orthogonales strictement positives pour approcher le noyau exponentiel ; *Linformer* :cite:`Wang.Li.Khabsa.ea.2020` appliquait des projections de séquence de faible rang ; *Reformer* :cite:`Kitaev.Kaiser.Levskaya.2020` recourait au hachage sensible à la localité ; et *Longformer* :cite:`beltagy2020longformer` ainsi que *Sparse Transformer* :cite:`child2019generating` combinaient des fenêtres locales avec des jetons espacés ou globaux (voir la synthèse proposée par :citet:`Tay.Dehghani.Bahri.ea.2020`).

<!--en:d25e4a5d-->
### Fenêtres et parcimonie adaptative au contenu dans les modèles publiés

<!--en:b8f5bee0-->
Tandis que Mistral 7B :cite:`Jiang.Sablayrolles.Mensch.ea.2023` appliquait des fenêtres glissantes à chaque couche (choix abandonné ensuite dans :cite:`Mistral.AI.2023`), les architectures ultérieures alternent fenêtres locales et couches globales périodiques : dans un rapport 1:1 pour Gemma 2 :cite:`Gemma.Team.2024`, 5:1 pour Gemma 3 ($w = 1{,}024$, :cite:`Gemma.Team.2025`), 1:1 avec $w = 128$ dans `gpt-oss` :cite:`OpenAI.2025`, et sous forme de couches locales par blocs associées à des couches globales NoPE dans Llama 4 :cite:`Meta.2025`.

<!--en:baf89503-->
Au-delà des fenêtres positionnelles fixes, une *attention parcimonieuse fondée sur le contenu* et alignée sur le matériel a émergé pour l'entraînement et le décodage à long contexte[\ (:numref:`sec_lm_sparse_attention`)]{.content-visible when-profile="staging"}, notamment *Native Sparse Attention* (NSA, :cite:`Yuan.Gao.Dai.ea.2025`), *Mixture of Block Attention* (MoBA, :cite:`Lu.Jiang.Liu.ea.2025`) et *DeepSeek Sparse Attention* :cite:`Liu.Mei.Lin.ea.2025`.

<!--en:97c18b6a-->
### FlashAttention-2, FlashAttention-3 et FlexAttention

<!--en:ab2274d2-->
Dans le sillage de FlashAttention :cite:`Dao.Fu.Ermon.ea.2022`, *FlashAttention-2* :cite:`Dao.2024` parallélise le calcul suivant la dimension séquentielle des requêtes et reporte la normalisation à la fin de la boucle sur les clés. Sur les GPU Hopper, *FlashAttention-3* :cite:`Shah.Bikshandi.Zhang.ea.2024` recouvre les multiplications matricielles asynchrones sur Tensor Cores avec l'exponentiation du softmax spécialisée par groupes de fils (warps) et prend en charge le format FP8 grâce à des pré-rotations orthogonales incohérentes. *FlexAttention* :cite:`Dong.Feng.Guessous.ea.2025` compile des fermetures arbitraires de modification des scores et des masques par blocs en noyaux Triton fusionnés, tandis que les noyaux parallèles de décodage sur cache KV[\ (:numref:`sec_lm_decode_kernels`)]{.content-visible when-profile="staging"} découpent l'axe des clés et réduisent les états partiels $(m_B, s_B, \mathbf{o}_B)$ par softmax en ligne.

<!--en:9352878e-->
### Récurrences à portes et architectures hybrides

<!--en:aa39988b-->
Les descendants modernes de l'attention linéaire renforcent la capacité mémoire grâce à deux améliorations étudiées au :numref:`chap_modern_rnn` : (1) des portes d'oubli dépendant des données (*Gated Linear Attention*, :cite:`Yang.Wang.Shen.ea.2024`, :numref:`sec_matrix-state`) et (2) des mises à jour par règle delta correctrice d'erreur (*DeltaNet*, :cite:`Schlag.Irie.Schmidhuber.2021,Yang.Wang.Zhang.ea.2024`, et *Gated DeltaNet*, :cite:`Yang.Kautz.Hatamizadeh.2024`, :numref:`sec_deltanet`). Les architectures de production associent ces couches récurrentes à des couches périodiques d'attention softmax complète (typiquement 1 couche sur 4 à 1 sur 8) afin de préserver un rappel associatif exact :cite:`Qwen.Team.2025,Kimi.Team.2025b,MiniMax.2025` (:numref:`sec_hybrids`).

<!--en:8aefd574-->
## Circuits dans les grands modèles

<!--en:8e9f08c5-->
### Greffe d'activations, superposition et explication

<!--en:cc29e811-->
Pour aller au-delà de l'ablation par mise à zéro ou par la moyenne (:numref:`subsec_head-ablation`), la *greffe d'activations* (activation patching) substitue les activations d'une exécution saine dans une exécution corrompue afin d'isoler les chemins causaux :cite:`Meng.Bau.Andonian.ea.2022,Wang.Variengien.Conmy.ea.2023`, démarche automatisée par ACDC :cite:`Conmy.MavorParker.Lynch.ea.2023` ou par *greffe d'attribution* du premier ordre :cite:`Nanda.2023,Kramar.Lieberum.Shah.ea.2024,Zhang.Nanda.2024,Heimersheim.Nanda.2024`. Lorsque les caractéristiques sont plus nombreuses que les dimensions du flux résiduel , phénomène de *superposition* (:cite:`Elhage.Hume.Olsson.ea.2022`), les *autoencodeurs parcimonieux* et les graphes d'attribution démêlent les directions polysémantiques en caractéristiques monosémantiques [(:numref:`sec_lm_interpretability`)]{.content-visible when-profile="staging"} :cite:`Bricken.Templeton.Batson.ea.2023,Cunningham.Ewart.Riggs.ea.2024,Ameisen.Lindsey.Pearce.ea.2025`. Ces outils interventionnels éclairent également le débat classique opposant :citet:`Jain.Wallace.2019` et :citet:`Wiegreffe.Pinter.2019` sur la question de savoir si les poids d'attention constituent des explications fidèles.

<!--en:04fc81e2-->
### L'apprentissage en contexte vu comme un algorithme

<!--en:6777c59d-->
Outre la copie par têtes d'induction :cite:`Olsson.Elhage.Nanda.ea.2022`, des transformeurs entraînés sur des familles de problèmes de régression en contexte peuvent implémenter directement dans leur passe avant une descente de gradient, une régression ridge ou des solveurs par moindres carrés :cite:`Garg.Tsipras.Liang.ea.2022,Oswald.Niklasson.Randazzo.ea.2023,Akyurek.Schuurmans.Andreas.ea.2023`, bien que la mesure dans laquelle le préentraînement textuel général induit une descente de gradient implicite demeure débattue :cite:`Shen.Mishra.Khashabi.2024`.

<!--en:60b0333c-->
## Ressources recommandées

<!--en:e8dd6d7a-->
* **Introductions visuelles :** 3Blue1Brown, [*Attention in Transformers, Step-by-Step*](https://www.3blue1brown.com/lessons/attention) (2024) ; Jay Alammar, [*The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/) (2018) ; Peter Bloem, [*Transformers from Scratch*](https://peterbloem.nl/blog/transformers) (2019) ; Lilian Weng, [*The Transformer Family Version 2.0*](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/) (2023).

<!--en:429e8694-->
* **Monographies fondatrices et analyse de circuits :** Elhage et al., [*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html) (2021) ; Olsson et al., [*In-Context Learning and Induction Heads*](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) (2022) ; Weiss, Goldberg et Yahav, [*Thinking Like Transformers*](https://arxiv.org/abs/2106.06981) (2021), ainsi que les exercices associés de Sasha Rush, [*Transformer Puzzles*](https://github.com/srush/Transformer-Puzzles).

<!--en:8beae255-->
[Discussions](https://d2l.discourse.group/t/36852)
