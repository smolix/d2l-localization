<!--en:42004d3c-->
# Du texte aux jetons

<!--en:e4bd986c-->
La plupart des séquences que nous modélisons dans ce chapitre sont des textes, ce qui soulève une difficulté absente de la série numérique synthétique de la :numref:`sec_sequence` : les réseaux de neurones opèrent sur des vecteurs de nombres, alors qu'un texte se présente comme une chaîne brute de caractères. Avant de pouvoir entraîner le moindre modèle de langage, nous devons décider comment découper une chaîne en *jetons* (tokens), c'est-à-dire les unités élémentaires traitées comme observations $x_t$, et comment associer à chaque jeton un indice numérique. Ce choix de prétraitement en apparence anodin a des conséquences considérables : il détermine la taille des couches de plongement et de sortie du modèle, la longueur de séquence de chaque document lu par le modèle, et jusqu'à la difficulté de tâches telles que le calcul arithmétique. Découper *The Time Machine* en caractères individuels oblige un modèle à parcourir environ 170 000 pas de temps ; le découper en mots entiers impose une classe de sortie pour chacun des quelque 4600 mots distincts tout en échouant face à tout mot absent de l'entraînement. C'est pourquoi tout modèle de langage moderne est livré avec un segmenteur (tokenizer) dédié, qu'il convient de considérer comme une composante à part entière du modèle.

<!--en:0cf745c7-->
Nous commençons par comparer la segmentation en jetons au niveau des caractères et au niveau des mots, qui occupent les deux extrémités du compromis entre taille du vocabulaire et longueur de séquence. Nous descendons ensuite au niveau des octets bruts comme alphabet de base universel et apprenons directement à partir des données un vocabulaire de sous-mots au moyen de l'*encodage par paires d'octets* (BPE), le procédé sur lequel repose la famille de modèles GPT :cite:`Sennrich.Haddow.Birch.2015,Radford.Wu.Child.ea.2019`. Notre implémentation de zéro ne tient qu'en quelques dizaines de lignes de Python, mais reproduit jeton pour jeton le segmenteur de production de GPT-2.

<!--en:ffe055fe-->
## Lecture du jeu de données

<!--en:90bc618b-->
Tout au long de ce chapitre, notre corpus fil rouge est [The Time Machine](http://www.gutenberg.org/ebooks/35) de H. G. Wells, un court roman d'un peu plus de 30 000 mots. Bien que les corpus de préentraînement réels atteignent plusieurs billions de jetons, ce jeu de données est assez riche pour illustrer les propriétés statistiques de la langue naturelle tout en restant assez léger pour être segmenté en jetons en quelques secondes. La méthode `_download` ci-dessous récupère l'ouvrage et charge le texte brut dans une unique chaîne de caractères.

<!--en:66eff95e-->
Les pipelines classiques de traitement automatique des langues normalisaient le texte brut de façon radicale : suppression de la ponctuation, conversion de toutes les lettres en minuscules, puis seulement découpage de la chaîne nettoyée en jetons. Nous conservons ici une étape de normalisation simple pour les comparaisons par caractères et par mots ci-dessous, ainsi que pour les sections ultérieures qui s'appuient encore sur ces pipelines. Un tel prétraitement n'en demeure pas moins rudimentaire : il efface des indices informatifs (la majuscule distingue « Bill » de « bill ») et fige des hypothèses fragiles sur les caractères jugés pertinents. À l'inverse, le segmenteur au niveau des octets que nous construisons plus loin dans cette section ne requiert aucune normalisation.

<!--en:01d7b970-->
## Caractères, mots et octets

<!--en:34f9ac63-->
### Caractères et mots

<!--en:a1fe1c54-->
Comme un modèle séquentiel traite un jeton par pas de temps, les deux choix de jetons les plus naturels sont les caractères individuels et les mots entiers. Examinons-les tour à tour, en commençant par les caractères.

<!--en:a951d158-->
Un découpage sur les espaces produit au contraire des jetons-mots. Pour chacun des deux schémas, nous comptons à la fois le nombre de types de jetons *distincts* (qui fixe la taille du vocabulaire) et le nombre total de jetons dans le corpus (qui fixe la longueur de séquence).

<!--en:0726a1b2-->
La segmentation en jetons au niveau des caractères de notre texte normalisé n'exige que 27 symboles et ne rencontre jamais de lettre inconnue, mais elle étire le court roman sur plus de 170 000 pas de temps, forçant toute dépendance à longue portée, telle que l'accord entre un sujet et son verbe, à s'étendre sur des dizaines de pas. La segmentation au niveau des mots comprime ce même texte en environ cinq fois moins de jetons, chacun porteur d'un contenu sémantique bien plus riche. Pourtant, même sur ce bref ouvrage, le découpage en mots produit déjà des milliers de types distincts, et le vocabulaire ne cesse de croître avec le corpus : chaque nom propre, coquille ou forme fléchie (« traveller », « travellers », « travelled ») réclame sa propre entrée, dont la plupart n'apparaissent qu'une ou deux fois (:numref:`sec_language-model`). Pire encore, tout mot absent du jeu d'entraînement se retrouve *hors vocabulaire* (OOV) au moment du test. La :numref:`fig_granularity_spectrum` illustre ce compromis fondamental : agrandir le vocabulaire raccourcit les séquences obtenues, et toute la question de conception consiste à choisir où se placer le long de ce spectre. Les segmenteurs en sous-mots nous permettent de régler ce point de fonctionnement avec souplesse, et l'essentiel de la suite de cette section est consacré à la construction de l'un d'entre eux.

<!--en:1e311f6c-->
![Granularités de segmentation en jetons sur une même courbe de compromis : un vocabulaire plus vaste encode le même texte en moins de jetons. Les octets ne tombent jamais hors vocabulaire, contrairement à une liste fixe de mots. L'encodage par paires d'octets interpole entre ces deux extrêmes.](../img/mdl-rnn-granularity-spectrum.svg)

<!--en:8f882c15-->
### Des jetons aux indices

<!--en:b40f45a7-->
Avant de passer aux sous-mots, achevons le pipeline classique, encore utilisé dans plusieurs sections ultérieures du livre. Comme les réseaux de neurones opèrent sur des indices entiers plutôt que sur des chaînes, les pipelines par caractères et par mots s'appuient sur un objet *vocabulaire* qui attribue un indice à chaque jeton distinct, trié du plus fréquent au moins fréquent, et renvoie les jetons inédits vers une entrée réservée `<unk>`. Les jetons rares apparaissant moins de `min_freq` fois peuvent également être élagués afin de garder un vocabulaire compact, en se repliant eux aussi sur `<unk>`.

<!--en:98b95586-->
Pour tester `Vocab`, nous construisons un vocabulaire sur nos `tokens` de caractères, convertissons les dix premiers caractères en `indices` entiers, puis effectuons l'opération inverse avec `vocab.to_tokens`.

<!--en:30f6b85e-->
La méthode utilitaire `build` regroupe l'ensemble de ce pipeline classique (prétraitement, segmentation en jetons et indexation) en un seul appel qui renvoie le corpus d'indices entiers accompagné de son vocabulaire.

<!--en:84fad0b7-->
### Le texte sous forme d'octets

<!--en:bfad48b9-->
Pour interpoler continûment entre les caractères et les mots, il nous faut d'abord un alphabet de base capable de représenter toute chaîne possible. Les caractères eux-mêmes se prêtent étonnamment mal à ce rôle : Unicode définit environ 150 000 caractères couvrant écritures, signes diacritiques, symboles mathématiques et émojis, de sorte qu'un vocabulaire de caractères cesse d'être restreint dès que l'on sort de l'anglais élémentaire. Les segmenteurs modernes descendent d'un cran supplémentaire. Toute chaîne stockée sur un ordinateur est en définitive représentée comme une séquence d'*octets* selon un encodage de caractères, presque universellement UTF-8. Comme un octet ne prend que $2^8 = 256$ valeurs possibles, un vocabulaire de base au niveau des octets ne compte que 256 symboles et ne peut *jamais* rencontrer d'entrée hors vocabulaire : n'importe quelle chaîne, dans n'importe quelle langue, avec ponctuation, code ou fautes de frappe, se décompose sans perte en octets.

<!--en:0550ea91-->
UTF-8 parvient à cette universalité grâce à un encodage de longueur variable qui utilise un octet pour les caractères ASCII standard et jusqu'à quatre octets pour les écritures et symboles moins courants.

<!--en:50447afd-->
Le prix de cet alphabet universel est la longueur des séquences. Notre court roman s'étend sur près de 180 000 octets (plus de cinq jetons par mot), et comme les lettres accentuées telles que « é » occupent deux octets, les caractères chinois trois et les émojis quatre, les séquences d'octets bruts allongent davantage encore les textes non anglophones. Tout ce qui suit préserve l'universalité des octets tout en comprimant les séquences à des longueurs raisonnables.

<!--en:0740b647-->
## Encodage par paires d'octets

<!--en:f151afb2-->
### La règle de fusion

<!--en:bc4f8f56-->
L'encodage par paires d'octets (BPE) est né comme méthode de compression : remplacer la paire d'octets adjacents la plus fréquente par un nouveau symbole, puis recommencer :cite:`Gage.1994`. :citet:`Sennrich.Haddow.Birch.2015` ont appliqué cette même règle aux caractères à l'intérieur des mots afin d'obtenir des sous-mots pour la traduction automatique, et GPT-2 l'a ramenée aux octets bruts :cite:`Radford.Wu.Child.ea.2019`. C'est cette variante au niveau des octets que nous construisons ici. Elle part des 256 symboles d'un octet et enrichit son vocabulaire de manière gloutonne : à chaque itération, elle dénombre toutes les *paires* adjacentes de jetons dans le corpus d'entraînement, fusionne la paire la plus fréquente en un unique nouveau jeton et répète l'opération jusqu'à ce que le vocabulaire atteigne sa taille cible. Comme chaque fusion raccourcit le corpus d'exactement le nombre d'occurrences qu'elle remplace, le BPE agit comme un algorithme de compression glouton dont le vocabulaire appris forme un dictionnaire des fragments récurrents les plus courants du corpus.

<!--en:3b03658c-->
Dérouler l'algorithme à la main rend son comportement limpide. Considérons un corpus jouet comprenant cinq mots distincts répartis sur huit occurrences :

<!--en:cd91f443-->
Le corpus brut mesure 32 octets. La paire adjacente la plus fréquente est (`u`, `g`), qui apparaît six fois (dans « hug », « pug » et « hugs ») ; la première fusion introduit donc le nouveau jeton `ug`. Après substitution de `ug` partout, la paire adjacente la plus fréquente devient (`h`, `ug`), et le processus se poursuit :

<!--en:4f534139-->
| étape | paire la plus fréquente | effectif | nouveau jeton | longueur du corpus |

<!--en:1065ebcb-->
| 0     | (départ depuis les octets) |          |               | 32                 |

<!--en:b22df729-->
| 2     | `h`, `ug`               | 4 (ex æquo) | `hug`      | 22                 |

<!--en:100f36fb-->
| 3     | `hug`, `' '`            | 3 (ex æquo) | `'hug '`   | 19                 |

<!--en:3617e964-->
Notons que les étapes 2 et 3 comportent des ex æquo : (`ug`, `' '`) apparaît également quatre fois à l'étape 2, tandis que (`' '`, `p`) et (`' '`, `hug`) apparaissent aussi trois fois à l'étape

<!--en:a5f32a6e-->
3. Suivant la convention habituelle, nous départageons les ex æquo en faveur de la paire qui apparaît le plus tôt dans le corpus.

<!--en:3b721bca-->
Deux propriétés importantes ressortent directement de cette trace. Premièrement, les fusions se composent hiérarchiquement : comme `hug` est formé de `h` et de `ug`, le vocabulaire appris définit un *arbre de fusion* sur l'alphabet des octets (:numref:`fig_merge_tree`), ce qui permet de segmenter tout texte inédit en rejouant les fusions apprises. Le mot « hugs », par exemple, se découpe proprement en `hug` et `s`, tandis que le mot rare « bun » demeure sous forme de trois octets bruts : toute sous-chaîne non touchée par les fusions apprises se replie simplement sur ses octets individuels. Deuxièmement, remarquons que l'étape 3 a soudé un mot à son *espace finale*. Si une espace finale est bénigne en soi, rien n'empêche les fusions ultérieures d'y accoler également le début du mot suivant. Sur un corpus réel, un BPE sans contrainte crée volontiers des jetons composés de plusieurs mots, un défaut auquel nous remédierons sous peu.

<!--en:45609f10-->
![Les trois premières fusions apprises sur le corpus jouet forment un arbre sur l'alphabet des octets. Un texte inédit réutilise cet arbre : « hugs » devient deux jetons, tandis que les fragments inconnus se replient sur les octets.](../img/mdl-rnn-merge-tree.svg)

<!--en:869d223f-->
### Implémentation

<!--en:a3e669f7-->
Nous implémentons l'algorithme BPE en trois briques concises. Tout d'abord, la classe `BPETokenizer` conserve l'état du segmenteur : les identifiants de jetons 0 à 255 représentent les octets bruts, et chaque fusion apprise reçoit le prochain identifiant entier disponible, de sorte que les identifiants font également office de *rangs* de fusion (un identifiant plus petit signale une fusion plus précoce). Le dictionnaire `merges` associe à chaque paire d'identifiants fusionnée son nouvel identifiant, tandis que `vocab` associe à chaque identifiant sa séquence d'octets correspondante. Les arguments `pattern` et `specials`, ainsi que `byte_ids`, interviendront plus loin dans cette section et peuvent être ignorés pour l'instant. Nous importons aussi le paquet `regex`, une extension du module standard `re` de Python qui prend en charge les classes de caractères Unicode (telles que `\p{L}` pour toute lettre) requises par la pré-segmentation.

<!--en:13755e1e-->
Tant l'entraînement que l'encodage reposent sur une même opération élémentaire : remplacer chaque occurrence d'une paire cible d'identifiants adjacents par l'identifiant du jeton fusionné. La fonction auxiliaire `_merge` parcourt la liste de gauche à droite, écrit `new_id` et avance de deux positions dès que `pair` correspond, ou recopie un seul identifiant sinon. Par conséquent, sur la chaîne `aaa`, la paire (`a`, `a`) est remplacée une seule fois à gauche sans chevauchement.

<!--en:83cbadc7-->
L'entraînement répète la boucle même que nous avons déroulée à la main : compter toutes les paires adjacentes, fusionner partout la paire la plus fréquente et enregistrer la règle correspondante. Tout comme dans la trace manuelle, les ex æquo sont tranchés en faveur de la première paire rencontrée, ce qui correspond exactement au comportement de `max` en Python. Une optimisation pratique consiste à ne stocker qu'une seule fois les tronçons de texte identiques, en pondérant les effectifs de leurs paires par la fréquence du tronçon dans le corpus. Avant la pré-segmentation, le corpus entier forme un unique tronçon de poids 1 ; une fois que la pré-segmentation découpe le texte en mots, un mot courant n'est traité qu'une fois au lieu de milliers de fois. Les segmenteurs BPE de production vont plus loin en mettant à jour les effectifs des paires de manière incrémentale autour de chaque fusion ; ici, nous recomptons simplement après chaque étape, privilégiant la clarté à la vitesse.

<!--en:99666d17-->
L'entraînement de `BPETokenizer` sur trois fusions (`vocab_size=256 + 3`) à partir de notre corpus jouet et l'inspection de `toy_tok.merges` reproduisent exactement les trois étapes de fusion de notre trace manuelle ci-dessus :

<!--en:1e377853-->
### Encodage et décodage

<!--en:42f1fc34-->
L'entraînement produit une table de fusions. Pour *encoder* un nouveau texte, nous partons de ses octets UTF-8 bruts et fusionnons à répétition la paire adjacente ayant le plus petit rang de fusion jusqu'à ce qu'aucune paire adjacente ne figure plus dans la table. Remarquons que l'encodage ne consulte que les rangs de fusion, jamais les fréquences du corpus : c'est donc une fonction pure de la table apprise, et **le segmenteur est entièrement défini par ses rangs de fusion**. Appliquer d'abord la fusion de rang le plus bas rejoue fidèlement l'entraînement, car chaque fusion d'entraînement a été apprise sur un texte où toutes les fusions antérieures avaient déjà été appliquées (propriété formalisée dans les exercices). Le décodage est plus simple encore : chaque identifiant de jeton correspond directement à une séquence d'octets ; il suffit donc de concaténer ces octets et de les décoder en UTF-8 avec `errors='replace'`, afin que toute séquence d'octets partielle ou mal formée émise par un modèle génératif se dégrade proprement au lieu de lever une exception.

<!--en:042232d7-->
Sur le segmenteur jouet, l'encodage coïncide avec notre trace manuelle et le décodage restitue fidèlement la chaîne d'origine.

<!--en:c8647434-->
### Entraînement sur The Time Machine

<!--en:7bc2c991-->
Pour voir ce que le BPE apprend sur de la prose réelle, nous l'entraînons sur *The Time Machine*. Comme les listes de jetons et les passages générés dépassent souvent la largeur d'une page imprimée, nous définissons d'abord une petite fonction d'affichage qui replie proprement les longues lignes, pour cette section comme pour le reste de l'ouvrage.

<!--en:ad3d29b1-->
Nous entraînons maintenant un vocabulaire de 1024 jetons directement sur le texte brut non normalisé du roman. Les toutes premières fusions saisissent des paires de lettres fréquentes, tandis que les dernières assemblent des mots entiers issus de la prose de Wells. Notons cependant que l'un des jetons de l'échantillon encodé ci-dessous est le composé de deux mots `"Time Traveller "`, espaces comprises, un artefact que nous examinons ci-après.

<!--en:892969d4-->
De combien une séquence raccourcit-elle à mesure que l'on agrandit le vocabulaire ? Comme les fusions sont numérotées dans l'ordre exact de leur apprentissage, tout vocabulaire BPE plus restreint est un *préfixe* d'un vocabulaire plus vaste entraîné sur le même corpus : ne retenir que les fusions d'identifiant strictement inférieur à $|\mathcal{V}|$ reproduit exactement le segmenteur que l'on aurait obtenu en arrêtant l'entraînement à la taille $|\mathcal{V}|$. Un seul entraînement nous permet donc de balayer des tailles de vocabulaire allant de 256 à 4096. Ci-dessous, nous mesurons la compression en octets par jeton sur les 10 000 premiers caractères du roman (l'exercice :exref:`ex_text-sequence-pretok-ablation` évalue cette mesure sur du texte mis de côté).

<!--en:6b224def-->
Chaque doublement du vocabulaire procure un gain de compression à peu près constant, si bien que le nombre d'octets par jeton croît approximativement de façon logarithmique avec la taille du vocabulaire. Cette loi d'échelle découle directement de la règle de fusion gloutonne : les premières fusions telles que `"e "`, `"th"` et `"d "` résorbent chacune des milliers d'occurrences, alors que la 4000e fusion n'en résorbe plus qu'une poignée. Gardons-nous toutefois d'extrapoler aveuglément cette courbe aux vocabulaires de production de 50 000 à 200 000 jetons. L'extrémité haute de notre graphique est avantagée par le fait que nous avons évalué sur le texte même qui a servi à entraîner le segmenteur, où un vocabulaire de 4096 jetons a mémorisé des mots et locutions propres à *The Time Machine*. Sur de la prose anglaise générale, les vocabulaires de production atteignent typiquement quatre à cinq octets par jeton, soit environ un jeton par mot, comme nous le vérifions plus loin, consacrant leur capacité supplémentaire aux mots plus rares, au code source et (dans les vocabulaires multilingues tels que `o200k_base`) aux autres langues.

<!--en:9a635a30-->
### Pré-segmentation

<!--en:dfebb894-->
Le composé `"Time Traveller "` est loin d'être un cas isolé. À côté de véritables fragments de mots, notre segmenteur sans contrainte accumule des dizaines de jetons qui enjambent les frontières de mots :

<!--en:d2f34409-->
Bien que des fusions multi-mots comme `"of the "` contribuent à comprimer le texte d'entraînement, ce sont des composés fragiles : elles gaspillent des entrées du vocabulaire sur des locutions figées tout en dispersant l'information statistique relative aux mots qui les composent (puisque `"of"` se retrouve éparpillé entre de nombreux jetons distincts). Tout segmenteur BPE de production insère par conséquent une étape de *pré-segmentation* avant les fusions. Une expression régulière découpe d'abord la chaîne d'entrée en tronçons, puis le BPE est entraîné et appliqué strictement *à l'intérieur* de chaque tronçon afin qu'aucune fusion ne franchisse jamais une frontière de tronçon. Le motif de GPT-2 :cite:`Radford.Wu.Child.ea.2019`, stocké dans `BPETokenizer.GPT2_PATTERN`, comporte cinq branches :

<!--en:9c18fa5f-->
Ce motif traduit trois conventions délibérées : chaque mot conserve son *espace initiale* (`" the"` plutôt que `"the "`) afin que l'espacement accompagne le mot lui-même ; lettres, chiffres et ponctuation sont isolés dans des tronçons distincts pour que nombres et symboles ne fusionnent jamais avec les mots ; enfin, les contractions anglaises courantes sont détachées sous forme de tronçons autonomes.

<!--en:d9fa855a-->
Pour activer la pré-segmentation, il suffit de passer `pattern` à `BPETokenizer` ; la :numref:`fig_pretok_pipeline` illustre le pipeline complet allant du texte brut aux identifiants de jetons. Par rapport à l'exécution sans contrainte, tous les composés franchissant les frontières disparaissent, libérant ces emplacements du vocabulaire au profit de mots complets précédés de leur espace initiale. Les toutes premières fusions rattachent désormais des lettres fréquentes aux espaces initiales (`" t"`, `" a"`) ou réunissent des paires de lettres courantes (`"he"`, `"in"`).

<!--en:024dd1ef-->
![La pré-segmentation à l'œuvre sur une phrase réelle. L'expression régulière découpe d'abord le texte en tronçons : mots munis de leur espace initiale, suites de chiffres et ponctuation. Les fusions BPE s'appliquent ensuite au sein de chaque tronçon sans jamais pouvoir en franchir la frontière.](../img/mdl-rnn-pretokenization-pipeline.svg)

<!--en:0d1dd5e3-->
## Jetons spéciaux

<!--en:613a6f50-->
Les pipelines d'entraînement et de service requièrent également un petit jeu de jetons de contrôle porteurs de sens pour l'*infrastructure* plutôt que pour le texte lui-même : `<pad>` complète les séquences plus courtes à une longueur commune au sein d'un lot, `<bos>` marque le début d'une séquence et `<eos>` permet au modèle de signaler que la génération est terminée (les décodeurs de la :numref:`sec_decoding` le guettent comme signal d'arrêt). Notre `BPETokenizer` place ces identifiants spéciaux *au-dessus* de la plage BPE : c'est un invariant de sécurité délibéré qui garantit qu'un texte ordinaire ne pourra jamais s'encoder accidentellement en un jeton spécial. Sans cela, tout document ou message utilisateur contenant littéralement les caractères `"<eos>"` pourrait injecter un signal de contrôle directement dans le flux d'entrée du modèle, vecteur classique d'*injection d'instructions* (prompt injection) par lequel un texte utilisateur non fiable est interprété comme une consigne système. En conséquence, notre méthode `encode` traite les chaînes de jetons spéciaux comme de simples octets à moins que l'appelant ne passe explicitement `allow_special=True`, à l'image du garde-fou `allowed_special` de `tiktoken` (qui lève une erreur par défaut).

<!--en:3e924bc0-->
## Les segmenteurs en production

<!--en:13fb945d-->
### La table des rangs d'un segmenteur de production

<!--en:e91f65e7-->
La plupart des modèles de langage largement déployés, notamment la famille GPT et Llama à partir de la version 3, s'appuient sur des segmenteurs BPE au niveau des octets construits exactement selon ces principes, simplement entraînés sur des corpus incomparablement plus vastes. Le segmenteur de GPT-2 :cite:`Radford.Wu.Child.ea.2019` est stocké de manière compacte sous la forme d'une table de correspondance associant la séquence d'octets de chaque jeton à son rang de fusion, accompagnée de l'expression régulière de pré-segmentation et du registre des jetons spéciaux ; il ne renferme aucun réseau de neurones. (D'autres familles de sous-mots, telles que WordPiece ou Unigram, stockent en outre des règles de normalisation textuelle ou des probabilités de jetons servant à départager des segmentations concurrentes.) La bibliothèque `tiktoken` d'OpenAI distribue directement la table des rangs de GPT-2. Ci-dessous, nous inspectons les entrées situées juste de part et d'autre de la frontière entre octets isolés et fusions apprises, tout en notant que le tiret bas initial de `_mergeable_ranks` signale un attribut interne susceptible de changer de nom d'une version à l'autre de la bibliothèque.

<!--en:0c9ba6a8-->
Les rangs 0 à 255 correspondent aux octets individuels dans un ordre permuté (GPT-2 énumère d'abord les caractères ASCII imprimables), suivis à partir du rang 256 par les fusions apprises dans leur ordre d'entraînement, soit exactement la même disposition que notre `BPETokenizer`. Fait remarquable, les quatre premières fusions de GPT-2 apprises sur 40 gigaoctets de texte Web (`" t"`, `" a"`, `"he"` et `"in"`) sont identiques aux quatre premières fusions que `bpe` a apprises sur un seul court roman du dix-neuvième siècle, témoignage de la grande stabilité des motifs de caractères les plus fréquents de l'anglais.

<!--en:587543e0-->
### Vérification de notre implémentation

<!--en:74a96cb3-->
Comme un segmenteur BPE est entièrement déterminé par sa table de rangs, nous pouvons charger directement les rangs publiés de GPT-2 dans notre propre encodeur `BPETokenizer`. Chaque rang devient un identifiant de jeton, et les 256 entrées d'un seul octet définissent la permutation des octets. Comme la table publiée n'enregistre que la séquence finale d'octets de chaque jeton et non la paire de parents dont il est issu, nous reconstruisons chaque paire fusionnée en rejouant sur les octets du jeton toutes les fusions de rang inférieur jusqu'à ce qu'il ne reste plus qu'exactement deux morceaux. Les détails de cette reconstruction ci-dessous peuvent être parcourus rapidement ; l'essentiel réside dans la cellule de vérification qui suit.

<!--en:0b549eb7-->
Sur un paragraphe de test mêlant prose, nombres, caractères accentués, symboles monétaires et émoji, notre encodeur coïncide jeton pour jeton avec `tiktoken`, une assertion vérifiée automatiquement à chaque compilation de ce livre.

<!--en:46a264d8-->
Dans quelle mesure les grands vocabulaires de production compriment-ils *The Time Machine* ? Ci-dessous, nous comparons notre segmenteur de 1024 jetons au vocabulaire de 50 257 jetons de GPT-2 ainsi qu'à `o200k_base`, le vocabulaire d'environ 200 000 jetons utilisé par GPT-4o.

<!--en:8fb08157-->
Bien que notre vocabulaire soit 50 à 200 fois plus petit, il atteint environ les deux tiers de leur taux de compression parce qu'il a été entraîné spécifiquement sur ce roman. Comme tout modèle statistique, un segmenteur est un modèle de compression de sa distribution d'entraînement et donne le meilleur de lui-même sur des textes semblables au corpus dont il est issu.

<!--en:08b3018d-->
### Fertilité, chiffres et jetons aberrants

<!--en:d678a6cb-->
Le nombre moyen de jetons qu'un segmenteur consacre par mot dans une langue donnée est appelé sa *fertilité*. Comme le segmenteur de GPT-2 a été entraîné principalement sur du texte Web en anglais, traduire une seule et même phrase en trois langues conduit à des nombres de jetons radicalement différents :

<!--en:643966f8-->
Avec le segmenteur de GPT-2, un mot grec consomme environ sept jetons (chaque lettre grecque occupe deux octets UTF-8 et très peu de fusions grecques ont été apprises), contre environ un jeton par mot anglais. En conséquence, une fenêtre de contexte de 1024 jetons accueille environ 900 mots anglais mais seulement quelque 140 mots grecs, ce qui rend l'inférence à la fois plus lente et plus coûteuse pour les utilisateurs non anglophones. À l'inverse, le vocabulaire multilingue `o200k_base` ramène la fertilité sur le grec à environ deux jetons par mot.

<!--en:acbdc9fa-->
Les nombres révèlent combien de subtils détails de segmentation en jetons façonnent ce qu'un modèle doit apprendre. Tandis que GPT-2 découpe les suites de chiffres là où le BPE a incidemment trouvé des fragments fréquents, les segmenteurs plus récents plafonnent les tronçons numériques à trois caractères dès la pré-segmentation afin d'uniformiser le découpage :

<!--en:9877d26f-->
Malgré cela, aucune de ces deux segmentations ne s'aligne sur les colonnes de l'arithmétique positionnelle, qui regroupe les chiffres de droite à gauche en unités, dizaines et centaines. Avec un plafond de trois chiffres appliqué de gauche à droite, `"12345678"` est découpé en `"123"`, `"456"` et `"78"`, ce qui oblige un modèle de langage à propager des retenues à travers des frontières désalignées. Ce décalage contribue notoirement aux erreurs de calcul arithmétique des modèles de langage et aide à comprendre pourquoi l'insertion de séparateurs de milliers usuels (`"12,345,678"`) peut faciliter les tâches numériques.

<!--en:f40d0a75-->
Enfin, une entrée de vocabulaire ne vaut que par l'exposition qu'y a eue le modèle au cours de son entraînement. Les premiers vocabulaires de GPT-2 et GPT-3 comportaient des jetons tels que `" SolidGoldMagikarp"`, pseudonyme Reddit apparu assez fréquemment dans le corpus d'entraînement du *segmenteur* pour décrocher une fusion dédiée, mais presque absent des données de préentraînement du *modèle de langage*. Un tel *jeton aberrant* peut néanmoins surgir à partir d'instructions utilisateur alors même que son vecteur de plongement n'a reçu pratiquement aucune mise à jour par gradient ; invités à le répéter, les premiers modèles répondaient souvent par des esquives ou des mots sans rapport.

<!--en:30ac03ff-->
## Résumé

<!--en:59f62e29-->
Un segmenteur jette un pont entre le texte brut et les séquences d'entiers consommées par les réseaux de neurones. La taille de son vocabulaire régit un compromis fondamental entre longueur de séquence et dimension de la couche de sortie, tandis que les vocabulaires fixes de mots échouent en outre face aux mots inédits. Le BPE au niveau des octets part des 256 symboles d'un octet, éliminant purement et simplement toute entrée hors vocabulaire, puis fusionne de manière gloutonne les paires adjacentes de jetons les plus fréquentes jusqu'à atteindre la taille de vocabulaire visée. Comme l'encodage rejoue les fusions apprises strictement par ordre de rang, la seule table de fusions suffit à définir le segmenteur. En pratique, une expression régulière de pré-segmentation empêche les fusions de franchir les frontières de mots, et les jetons spéciaux de contrôle reçoivent des identifiants situés au-dessus de la plage BPE afin qu'un texte ordinaire ne puisse jamais les synthétiser. Le segmenteur de production de GPT-2 suit exactement cette construction à plus grande échelle, et notre implémentation le reproduit jeton pour jeton ; ses écarts de fertilité selon les langues, ses particularités de découpage des nombres et ses jetons aberrants découlent tous directement de ses données d'entraînement et de ses règles de fusion. Dans la section suivante, nous passons à la modélisation des séquences de jetons produites par un segmenteur.

<!--en:2294243a-->
## Exercices

<!--en:055c6be0-->
1. **Encodage par rang.** Supposons qu'un `BPETokenizer` de taille `vocab_size=258` ait appris exactement deux fusions : (`b`, `c`) avec l'identifiant 256, puis (`a`, `b`) avec l'identifiant 257. La *règle du rang* de `_encode_chunk` applique toujours la fusion applicable de plus petit rang. La *règle de gauche* fusionne toujours la paire adjacente la plus à gauche figurant dans la table de fusions.
    1. Segmentez la chaîne « abc » selon chacune de ces deux règles.
    1. Donnez la segmentation qu'avait chaque occurrence de « abc » dans le corpus d'entraînement à la fin de l'entraînement, et indiquez quelle règle coïncide avec elle.

<!--en:01946aa2-->
1. [code] **Aller-retour avec jetons spéciaux.** La :numref:`subsec_special-tokens` place les jetons spéciaux au-dessus de la plage d'identifiants BPE afin qu'un texte ordinaire ne puisse jamais les produire. Construisez un `BPETokenizer` dont l'argument `specials` ajoute un séparateur de documents `<sep>` aux trois jetons par défaut, et entraînez-le sur `raw_text`. Soit `x` la concaténation de deux courts documents séparés par `<sep>`.
    1. Encodez `x` une fois avec `allow_special=True` et une fois sans, puis vérifiez que les deux séquences d'identifiants se décodent bien en `x`.
    1. Réencodez le texte décodé une fois avec `allow_special=True` et une fois sans. Laquelle des deux séquences d'identifiants de la sous-question précédente chaque réencodage reproduit-il ? Précisez ce que cela implique pour un pipeline qui décode la sortie d'un modèle avant de réinjecter plus tard ce texte en entrée.
    1. `tiktoken` lève une erreur lorsqu'une chaîne spéciale apparaît dans un texte non autorisé à en contenir, tandis que `encode` traite cette chaîne comme de simples octets. Donnez une situation dans laquelle chacune de ces deux politiques est préférable.

    *Adapté d'Andrej Karpathy, [minbpe](https://github.com/karpathy/minbpe/blob/master/exercise.md), étape 4.*

<!--en:201710d9-->
1. [code] **Découpage des chiffres.** Segmentez en jetons les instructions d'addition « 1234+5678= », « 1234+567= » et « 567+678= » ainsi que leurs sommes « 6912 », « 1801 » et « 1245 » à l'aide des encodages `gpt2` et `o200k_base` de `tiktoken`, en explicitant les frontières de jetons de chaque nombre.
    1. Sous le plafond de trois chiffres de `o200k_base`, étiquetez chaque jeton numérique par les rangs positionnels (unités, dizaines, centaines, milliers) qu'il couvre. Pour chaque addition, indiquez si les jetons situés aux positions correspondantes des deux termes et de la somme couvrent les mêmes rangs positionnels. Expliquez ce qui pose problème à un modèle qui additionne jeton par jeton lorsque ce n'est pas le cas.
    1. Proposez une règle de pré-segmentation qui aligne les jetons sur les rangs positionnels, et indiquez un inconvénient de votre règle.

<!--en:3f0c9434-->
1. **Jetons aberrants.** La :numref:`subsec_fertility-digits-glitch` attribue un jeton aberrant à une chaîne fréquente dans le corpus d'entraînement du segmenteur mais rare dans celui du modèle de langage.
    1. Pourquoi la règle de fusion de `BPETokenizer.train` transforme-t-elle une telle chaîne en un unique jeton plutôt qu'en plusieurs fragments, et quel rôle joue la pré-segmentation dans la délimitation de ce jeton ?
    1. Proposez un test permettant de repérer les jetons aberrants à partir de la table de plongement entraînée et du corpus d'entraînement du modèle, en précisant l'apport de chacune de ces deux entrées.

<!--en:8a0696c5-->
1. [code] **Étude d'ablation sur la pré-segmentation.** ● Découpez `raw_text` entre ses premiers 90 % et ses derniers 10 %. Sur la première partie, entraînez deux segmenteurs de 4096 jetons qui ne diffèrent que par le motif : l'un sans motif, comme lors de l'entraînement de `big`, et l'autre avec `BPETokenizer.GPT2_PATTERN`.
    1. Énumérez les 20 jetons les plus longs appris par chaque segmenteur et signalez ceux qui s'étendent sur plus d'un mot.
    1. Mesurez lequel des deux comprime le mieux la première partie, et expliquez ce résultat à partir de la règle de fusion.
    1. Mesurez le nombre d'octets par jeton des deux segmenteurs sur les derniers 10 %. Quel segmenteur perd la plus grande fraction de sa compression sur ce texte mis de côté, et lequel le comprime le mieux ? Reliez ces deux réponses aux jetons que vous avez énumérés.
   :exlabel:`ex_text-sequence-pretok-ablation`

<!--en:a79a5e6c-->
[Discussions](https://d2l.discourse.group/t/115)

<!--en:72fc827f-->
[Discussions](https://d2l.discourse.group/t/3857)

<!--en:2e3bf10e-->
[Discussions](https://d2l.discourse.group/t/3858)

<!--en:68c9fff8-->
[Discussions](https://d2l.discourse.group/t/18011)

<!--en:b880710c-->
Du texte aux jetons<br>**caractères face aux mots · octets UTF-8 · encodage par paires d'octets (BPE) · arbres de fusion · pré-segmentation regex · jetons spéciaux · segmenteurs de production**

<!--en:c5df1d38-->
::: {.slide title="Pourquoi la segmentation en jetons fait partie intégrante du modèle"}

<!--en:687ed302-->
[Motivation et modèle mental central]{.kicker}

<!--en:6c0bcf33-->
- **Empreinte mémoire des paramètres de plongement et de sortie :** chaque jeton de $\mathcal{V}$ occupe une ligne dans $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ et une colonne dans $\mathbf{W}_{\textrm{hq}} \in \mathbb{R}^{h \times |\mathcal{V}|}$ ($89\%$ des paramètres du RNN de la §{sec_rnn}).

<!--en:765544b8-->
- **Horizon effectif de contexte ($T$) :** découper *The Time Machine* en caractères produit $173{,}428$ pas de temps, obligeant l'accord sujet-verbe à franchir des dizaines de mises à jour récurrentes.

<!--en:4625272f-->
- **Robustesse en vocabulaire ouvert :** le découpage en $32{,}775$ mots entiers ($4{,}579$ types) échoue sur tout mot inédit (*hors vocabulaire*, OOV) lors du test ; le BPE en sous-mots interpole sans aucun mot hors vocabulaire.

<!--en:43257b51-->
::: {.slide title="Ingestion et normalisation de The Time Machine"}

<!--en:ddf983e8-->
[Pipeline de corpus]{.kicker}

<!--en:f0ecf98e-->
Le corpus fil rouge est *The Time Machine* de H. G. Wells (~30 000 mots, 178 979 octets UTF-8). Les pipelines classiques par caractères ou mots normalisent le texte de façon radicale, tandis que le segmenteur BPE au niveau des octets traite `raw_text` sans perte :

<!--en:87e5f770-->
::: {.slide title="Ingestion et normalisation de The Time Machine (suite)"}

<!--en:ddf983e8-2-->
[Pipeline de corpus]{.kicker}

<!--en:25194be8-->
**Pourquoi une normalisation radicale est fragile :** supprimer les caractères non ASCII et tout passer en minuscules (`re.sub('[^A-Za-z]+', ' ', text).lower()`) efface la ponctuation, les nombres, la syntaxe du code et la distinction des noms propres (*« Bill »* face à *« bill »*).

<!--en:be62a7e9-->
::: {.slide title="Le compromis de granularité : caractères face aux mots"}

<!--en:b4667169-->
[Les deux extrémités du spectre]{.kicker}

<!--en:07ad7c79-->
La segmentation en jetons par caractères et par mots occupe les deux extrémités opposées de la courbe de compromis entre taille du vocabulaire $|\mathcal{V}|$ et longueur de séquence $T$ du corpus :

<!--en:4a151020-->
- **Caractères ($|\mathcal{V}| = 27$, $T = 173{,}428$) :** couche de sortie minuscule et aucune lettre ASCII inconnue, mais séquences $5.3\times$ plus longues où chaque jeton pris isolément n'a presque aucun sens sémantique.

<!--en:2ee31384-->
- **Mots ($|\mathcal{V}| = 4{,}579$, $T = 32{,}775$) :** séquences compactes aux jetons sémantiquement riches, mais les flexions (*« traveller »*, *« travellers »*, *« travelled »*) fragmentent les effectifs et les mots inédits au test tombent hors vocabulaire (OOV).

<!--en:9435dd87-->
::: {.slide title="Indexation classique : Vocab et le repli sur `<unk>`"}

<!--en:dd7219fe-->
[Vocabulaires classiques de mots et de caractères]{.kicker}

<!--en:3bf46470-->
- **L'écrasement sur `<unk>` :** envoyer chaque mot rare (`< min_freq`) ou inédit vers l'indice `0 (<unk>)` efface les radicaux morphologiques et entraîne une pénalité explicite d'épellation caractère par caractère lors de l'évaluation (§{sec_language-model}).

<!--en:004dc7d1-->
::: {.slide title="Octets UTF-8 : un alphabet de base universel à 256 symboles"}

<!--en:9629dbf7-->
[Le texte sous forme d'octets]{.kicker}

<!--en:60b487f9-->
- **Garantie de zéro hors vocabulaire :** un octet prenant $2^8 = 256$ valeurs, toute chaîne dans n'importe quelle écriture, code ou émoji se décompose sans perte en identifiants `0..255`.

<!--en:6bfa9556-->
- **Largeur en octets variable :** UTF-8 consacre 1 octet à l'ASCII, 2 aux diacritiques latins et au grec, 3 aux caractères CJK et 4 aux émojis ($178{,}979$ octets sur l'ensemble du roman).

<!--en:49380f49-->
::: {.slide title="Encodage par paires d'octets (BPE) : fusion gloutonne de paires"}

<!--en:8c1c33a5-->
[L'algorithme BPE]{.kicker}

<!--en:015fa25a-->
- **Compression gloutonne itérative (Sennrich et al., 2016) :** partir des 256 jetons d'un seul octet (`0..255`). À chaque étape, dénombrer toutes les paires adjacentes de jetons, fusionner la paire la plus fréquente en un nouvel identifiant (`256, 257, ...`) et répéter jusqu'à atteindre $|\mathcal{V}|$.

<!--en:bb1a1b0b-->
- **Réduction de la longueur du corpus :** remplacer partout une paire d'effectif $c$ raccourcit la séquence d'entraînement de $c$ jetons (aux chevauchements près sur les répétitions telles que `'aaa'`).

<!--en:6c684c8a-->
- **Les identifiants comme rangs de fusion :** les identifiants étant attribués séquentiellement (`256, 257, ...`), l'identifiant entier d'un jeton enregistre le rang exact auquel sa fusion a été apprise.

<!--en:9ec3102d-->
::: {.slide title="Arbres de fusion hiérarchiques et repli sur les octets"}

<!--en:82d8ec4e-->
[Généralisation en sous-mots]{.kicker}

<!--en:29e155ff-->
Comme les fusions tardives combinent des jetons créés par des fusions antérieures (`'h'` + `'ug'` $\to$ `'hug'`), un vocabulaire BPE entraîné définit une famille d'**arbres de fusion** binaires enracinés dans les 256 octets bruts :

<!--en:0682a310-->
- **Composition morphologique :** sur un texte inédit ou fléchi, `"hugs"` rejoue la fusion 1 (`u`+`g` $\to$ `ug`) puis la fusion 2 (`h`+`ug` $\to$ `hug`), se découpant proprement en radical + suffixe `[b'hug', b's']`.

<!--en:121714ff-->
- **Repli propre sur les octets :** le mot rare `"bun"` ne partage aucune fusion apprise ; il reste donc représenté par trois jetons d'un octet `[b'b', b'u', b'n']` au lieu de s'écraser sur `<unk>`.

<!--en:0ad0d1d2-->
::: {.slide title="Implémenter l'étape de fusion de paires de gauche à droite"}

<!--en:c8bf2621-->
[Implémentation de zéro]{.kicker}

<!--en:c737813e-->
L'entraînement et l'encodage BPE partagent une même primitive, `_merge(ids, pair, new_id)` :

<!--en:42fa0a88-->
- **Sémantique sans chevauchement de gauche à droite :** chaque fois que `(ids[i], ids[i + 1]) == pair`, on ajoute `new_id` et on avance de `i += 2` ; ainsi, sur `[a, a, a]`, la fusion de `(a, a)` produit `[aa, a]` sans chevauchement.

<!--en:1b4a0f4f-->
- **Organisation de l'état dans `BPETokenizer` :** `self.vocab` associe chaque identifiant `0..vocab_size-1` à sa séquence brute `bytes` (`vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]`), tandis que `self.merges` associe `(id_a, id_b) -> new_id`.

<!--en:b840324c-->
::: {.slide title="Entraîner le BPE sur des tronçons pondérés par fréquence"}

<!--en:c8bf2621-2-->
[Implémentation de zéro]{.kicker}

<!--en:fb8b38f2-->
Pour entraîner `vocab_size - 256` fusions, on dénombre une seule fois les tronçons pré-segmentés uniques via `collections.Counter` et on pondère chaque paire adjacente d'un tronçon par la fréquence `w` de ce tronçon dans le corpus :

<!--en:f9185cbd-->
**Pourquoi dédupliquer les tronçons ?** Dès que la pré-segmentation par expression régulière découpe un corpus en tronçons-mots, un mot fréquent comme `" the"` apparaît des milliers de fois ; pondérer les paires par la fréquence `w` traite `" the"` une seule fois par itération au lieu de milliers de fois.

<!--en:be5e8c60-->
::: {.slide title="Encoder un nouveau texte strictement par ordre de rang"}

<!--en:c7da86fb-->
[Mécanismes d'encodage et de décodage]{.kicker}

<!--en:6921f43a-->
::: {.slide title="Encoder un nouveau texte strictement par ordre de rang (suite)"}

<!--en:c7da86fb-2-->
[Mécanismes d'encodage et de décodage]{.kicker}

<!--en:fa0e51df-->
Pour encoder un tronçon d'octets quelconque, `_encode_chunk` fusionne itérativement la paire adjacente ayant le **plus petit rang de fusion** (le plus petit `new_id`) jusqu'à ce qu'aucune paire adjacente ne figure plus dans `self.merges` :

<!--en:c7394c96-->
- **La table de fusions suffit à définir le segmenteur :** l'encodage ne consulte jamais les effectifs du corpus, uniquement les rangs de fusion.

<!--en:28a64250-->
- **Pourquoi l'ordre des rangs est impératif :** à l'entraînement, la fusion $r$ a été apprise sur des séquences où toutes les fusions $< r$ avaient *déjà* été épuisées ; appliquer d'abord la paire de plus petit rang rejoue fidèlement l'entraînement.

<!--en:a658ca52-->
::: {.slide title="Ce qu'un BPE sans contrainte apprend sur le roman de Wells"}

<!--en:27c2d927-->
[Comportement empirique sur de la prose]{.kicker}

<!--en:e3ed9e4d-->
Entraîner un vocabulaire BPE de 1024 jetons ($1024 - 256 = 768$ fusions) directement sur le texte brut de *The Time Machine* met en évidence une progression nette des bigrammes fréquents vers les mots propres au domaine :

<!--en:215f957a-->
- **Premières fusions (`256..263`) :** paires de lettres anglaises courantes et fins de mots suivies d'une espace (`b'e '`, `b'th'`, `b't '`, `b'in'`, `b'd '`, `b'er'`).

<!--en:03b4d7c7-->
- **Dernières fusions (`1016..1023`) :** radicaux et mots entiers suivis de leur espace finale (`b'ering '`, `b'door'`, `b'after '`).

<!--en:8fb6d105-->
- **Le défaut manifeste :** le jeton `[b'Time Traveller ']` a soudé deux mots distincts et une espace finale en une seule entrée du vocabulaire.

<!--en:eebc07b5-->
::: {.slide title="Croissance logarithmique de la compression avec le vocabulaire"}

<!--en:9401b14d-->
[Compression et capacité du vocabulaire]{.kicker}

<!--en:e577d933-->
Comme le BPE attribue ses identifiants séquentiellement dans l'ordre d'entraînement, ne conserver que les fusions d'identifiant $< |\mathcal{V}|$ issues d'un entraînement à 4096 jetons fournit exactement le segmenteur de taille $|\mathcal{V}|$ :

<!--en:b73e8d96-->
- **Gain logarithmique à chaque doublement :** tracer le nombre d'octets UTF-8 par jeton en fonction de $\log |\mathcal{V}|$ de $256 \to 4{,}096$ donne une droite presque parfaite : chaque doublement de $|\mathcal{V}|$ ajoute environ $0.7$ – $1$ octet/jeton.

<!--en:afddaa28-->
- **Effectifs marginaux décroissants :** la fusion 256 résorbe des milliers d'occurrences de `b'e '`, tandis que la fusion 4095 n'en résorbe plus qu'une poignée.

<!--en:136b7699-->
- **Mise en garde sur le surapprentissage au domaine :** évaluer sur le texte d'entraînement avantage les grands $|\mathcal{V}|$, car 4096 fusions mémorisent des locutions propres au roman.

<!--en:15b5ac8f-->
::: {.slide title="Pourquoi un BPE sans contrainte déborde les frontières de mots"}

<!--en:46fc583e-->
[Motivation de la pré-segmentation]{.kicker}

<!--en:17deb797-->
Sans contrainte de frontière, 78 des 768 fusions apprises dans le vocabulaire de 1024 jetons enjambent une espace interne entre plusieurs mots :

<!--en:d8434300-->
- **Pourquoi les jetons multi-mots nuisent à la généralisation :** les emplacements consacrés à `'of the '`, `'in the '` et `'to the '` ne peuvent plus représenter des mots pleins, et le mot `"of"` se retrouve fragmenté entre des dizaines d'identifiants incompatibles selon ce qui le suit.

<!--en:b76b3b77-->
::: {.slide title="Pourquoi un BPE sans contrainte déborde les frontières de mots (suite)"}

<!--en:46fc583e-2-->
[Motivation de la pré-segmentation]{.kicker}

<!--en:ab94b41d-->
- **L'expression régulière à 5 branches de GPT-2 (`GPT2_PATTERN`) :** isole les contractions (`'s`, `'ve`, `'ll`), rattache chaque **espace initiale** à la suite de lettres (` ?\p{L}+`) ou de chiffres (` ?\p{N}+`) qui la suit, isole la ponctuation (` ?[^\s\p{L}\p{N}]+`) et cantonne les fusions BPE strictement *à l'intérieur* de chaque tronçon.

<!--en:d86510d0-->
::: {.slide title="Pipeline de pré-segmentation regex du BPE de production"}

<!--en:ad007263-->
[Résultats du BPE pré-segmenté]{.kicker}

<!--en:6abd8e1e-->
Passer `pattern=BPETokenizer.GPT2_PATTERN` élimine tout composé franchissant les frontières et réalloue ces emplacements du vocabulaire à des mots complets munis de leur espace initiale :

<!--en:d6fbb701-->
- **Zéro franchissement de frontière :** `len(crossers)` chute de $78 \to 0$, remplacé par des jetons de mots entiers propres tels que `' Traveller'`, `' Machine'` et `' Morlocks'`.

<!--en:333fda5b-->
- **Convention de l'espace initiale :** les premières fusions deviennent `b' t'`, `b' a'`, `b'he'`, `b'in'`, rattachant l'espace précédente au début du mot de sorte que le décodage n'a jamais besoin d'insérer d'espaces de manière heuristique.

<!--en:75138c95-->
::: {.slide title="Jetons spéciaux de contrôle et protection contre l'injection"}

<!--en:9df4157a-->
[Invariants d'infrastructure et de sécurité]{.kicker}

<!--en:8d2eebaa-->
- **Isolement des identifiants au-dessus des fusions BPE :** les jetons spéciaux (`<pad>`, `<bos>`, `<eos>`) occupent les identifiants `1024..1026`, de sorte que des fusions d'octets ordinaires ne peuvent jamais synthétiser un identifiant de contrôle.

<!--en:43015c2e-->
- **Garde-fou explicite `allow_special` :** par défaut (`allow_special=False`), `"<bos>"` s'encode sous forme de 5 octets ASCII littéraux `[60, 98, 111, 115, 62]`, bloquant l'injection d'instructions par jetons de contrôle.

<!--en:8f43cf9f-->
::: {.slide title="Au cœur de la table des rangs de GPT-2 (tiktoken)"}

<!--en:d90a67d3-->
[Vérification en conditions de production]{.kicker}

<!--en:498776e8-->
Les segmenteurs BPE au niveau des octets de production (GPT-2/3/4, Llama 3) ne stockent aucun poids neuronal : uniquement un dictionnaire séquence d'octets $\to$ rang, l'expression régulière de pré-segmentation et la table des jetons spéciaux :

<!--en:f9b081ab-->
- **Statistiques universelles de l'anglais :** les quatre premières fusions de GPT-2 entraînées sur 40 Go de WebText (`b' t'`, `b' a'`, `b'he'`, `b'in'` aux rangs `256..259`) sont **identiques** aux quatre premières fusions apprises par le segmenteur sur un seul court roman de 1895.

<!--en:c10788fa-->
- **Parité exacte :** charger les 50 257 rangs de GPT-2 dans `BPETokenizer.from_tiktoken('gpt2')` coïncide jeton pour jeton avec `tiktoken` sur de la prose, des décimales, des diacritiques, des symboles monétaires et des émojis.

<!--en:4de4ee11-->
::: {.slide title="Taux de compression sur le domaine face aux modèles généraux"}

<!--en:1cd90361-->
[Fertilité entre segmenteurs et entre langues]{.kicker}

<!--en:5769150b-->
Comparer le segmenteur de 1024 jetons du roman aux vocabulaires d'OpenAI `gpt2` (50k) et `o200k_base` (200k, GPT-4o) met en lumière la compression liée au domaine et la **fertilité** interlingue (jetons par mot) :

<!--en:c1a4e08a-->
- **Adaptation au domaine :** le BPE de 1k spécifique au domaine atteint $2.72$ octets/jeton, soit environ les deux tiers de la compression de vocabulaires $50\times$ et $200\times$ plus grands ($4.06$ et $4.20$ octets/jeton).

<!--en:69eb5960-->
- **Le surcoût multilingue de fertilité :** avec `gpt2` centré sur l'anglais, le grec exige **$7.33$ jetons/mot** contre $1.14$ en anglais ($6.4\times$ moins de texte tient dans une fenêtre de contexte fixe pour un coût d'inférence $6.4\times$ supérieur) ; le vocabulaire multilingue `o200k_base` ramène la fertilité du grec à $1.89$.

<!--en:f030f707-->
::: {.slide title="Écueils : désalignement positionnel et jetons aberrants"}

<!--en:d4bc3e62-->
[Écueils pratiques des systèmes]{.kicker}

<!--en:474a4782-->
Les choix de segmentation en sous-mots expliquent directement deux singularités comportementales célèbres des grands modèles de langage modernes :

<!--en:dfb80c58-->
- **Arithmétique et découpage des chiffres de gauche à droite :** `o200k_base` plafonne les suites de chiffres à 3 caractères de gauche à droite, découpant `"12345678"` en `['123', '456', '78']`, à contre-pied des rangs positionnels de droite à gauche (`12,345,678`), ce qui contraint la propagation des retenues à franchir des frontières de jetons incohérentes.

<!--en:373db615-->
- **Jetons aberrants (`' SolidGoldMagikarp'`) :** lorsqu'une chaîne (telle qu'un pseudonyme Reddit très prolifique) est fréquente dans la collecte d'entraînement du *segmenteur* mais filtrée du corpus de préentraînement du *modèle de langage*, elle occupe un identifiant unique (`43453`) dont la ligne de plongement $\mathbf{E}_{43453}$ demeure initialisée aléatoirement au moment du test.

<!--en:8e30207a-->
::: {.slide title="Vérification des acquis : ordre des rangs BPE, regex et fertilité"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:1d1aa995-->
Évaluer la maîtrise des mécanismes d'encodage BPE et de la pré-segmentation de production :

<!--en:1b186310-->
1. **Ordre des rangs face à la paire la plus à gauche :** soit un segmenteur BPE ayant appris deux fusions dans cet ordre : `('b', 'c') -> 256` (rang 256) puis `('a', 'b') -> 257` (rang 257). Comment la chaîne `"abc"` est-elle segmentée selon (a) la règle exacte du plus petit rang et (b) une règle naïve fusionnant la paire applicable la plus à gauche ? Laquelle coïncide avec la fin de l'entraînement ?

<!--en:707f2b15-->
2. **Trace de pré-segmentation GPT-2 :** en quels tronçons exacts `BPETokenizer.GPT2_PATTERN` découpe-t-il la phrase `"I've got 1234 cats!"` avant l'exécution des fusions BPE ?

<!--en:f1ba4425-->
3. **Capacité de la fenêtre de contexte :** si un LLM dispose d'une fenêtre de contexte de 1024 jetons et utilise le segmenteur `gpt2` (fertilité anglaise de $1.14$ jetons/mot, fertilité grecque de $7.33$ jetons/mot), combien de mots anglais et de mots grecs environ tiennent dans une fenêtre de contexte ?

<!--en:557b98b6-->
**Réponses :**

<!--en:a9d9cabd-->
1. **(a) Règle du plus petit rang :** fusionne d'abord `('b', 'c')` (rang 256 < 257) pour produire `['a', 'bc']` (`[97, 256]`), conformément à l'entraînement (où chaque `'bc'` avait déjà été fusionné avant même que `('a', 'b')` ne soit compté). **(b) Règle de gauche :** fusionne à tort `('a', 'b')` d'abord en `['ab', 'c']`.

<!--en:0ae1eea9-->
2. **Six tronçons :** `['I', "'ve", ' got', ' 1234', ' cats', '!']` (contraction détachée, espace initiale rattachée à chaque mot et bloc de chiffres, ponctuation finale isolée).

<!--en:92e74664-->
3. **~898 mots anglais contre ~140 mots grecs :** $1024 / 1.14 \approx 898$ mots en anglais, contre $1024 / 7.33 \approx 140$ mots en grec, soit une réduction d'un facteur $6.4\times$ de la longueur utile de contexte.

<!--en:af43e260-->
::: {.slide title="Résumé : comparaison des schémas de segmentation en jetons"}

<!--en:408fcbdb-->
[Points clés de la section]{.kicker}

<!--en:6eb2bee8-->
| Schéma de segmentation en jetons | Alphabet de base | Taille $|\mathcal{V}|$ sur *The Time Machine* | Longueur de séquence $T$ | Comportement hors vocabulaire (OOV) | Compromis architectural principal |

<!--en:01233e9d-->
| **Au niveau des caractères** | Caractères ASCII normalisés / Unicode | $27$ (normalisé) à $\sim 150\textrm{k}$ (Unicode) | $173{,}428$ | Aucun en ASCII ; échoue sur les écritures Unicode inédites | Couche softmax minuscule, mais séquences $5\times$ plus longues et sémantiquement pauvres |

<!--en:cc6d03f5-->
| **Au niveau des mots** | Types de mots séparés par espaces | $4{,}579 + \texttt{<unk>}$ (non borné avec le corpus) | $32{,}775$ | Les mots inédits s'écrasent sur `<unk>` | Séquences courtes, mais couche softmax immense et forte dispersion des flexions et mots inconnus |

<!--en:791b42e3-->
| **Octets UTF-8 bruts** | Octets isolés `0..255` | $256$ (universel fixe) | $178{,}979$ | **Zéro OOV** sur toute chaîne de toute langue | Couverture universelle, mais séquences $5.5\times$ plus longues ($2\text{--}4\times$ de plus hors ASCII) |

<!--en:4b1d8442-->
::: {.slide title="Résumé : comparaison des schémas de segmentation en jetons (suite)"}

<!--en:408fcbdb-2-->
[Points clés de la section]{.kicker}

<!--en:6eb2bee8-2-->
| Schéma de segmentation en jetons | Alphabet de base | Taille $|\mathcal{V}|$ sur *The Time Machine* | Longueur de séquence $T$ | Comportement hors vocabulaire (OOV) | Compromis architectural principal |

<!--en:fcd4993c-->
| **BPE sans contrainte** | Octets UTF-8 + fusions gloutonnes | Hyperparamètre choisi (p. ex. $1{,}024$) | $\sim 62{,}000$ | **Zéro OOV** (les radicaux inédits se replient sur les octets) | Fusionne à travers les espaces (`'of the '`), fragmentant les statistiques des mots isolés |

<!--en:913d123b-->
| **BPE pré-segmenté (GPT-2 / Llama 3)** | Tronçons regex + BPE sur octets + spéciaux hauts | $1{,}024 + 3$ (ici) ou $50\textrm{k}\text{--}200\textrm{k}$ (prod.) | $65{,}741$ ($2.72$ o/jeton) | **Zéro OOV** + spéciaux protégés contre l'injection | Standard industriel équilibrant compression, coût du softmax et vocabulaire ouvert |
