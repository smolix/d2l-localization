<!--en:b65ef9b9-->
# Modèles de langage

<!--en:ea0d00aa-->
Un clavier de téléphone suggérant le mot suivant et un système de reconnaissance vocale décidant si un locuteur a prononcé « to recognize speech » ou « to wreck a nice beach » reposent tous deux sur une même capacité : attribuer un score numérique reflétant la plausibilité d'un passage de texte. Ces deux expressions ayant une prononciation quasi identique, l'acoustique seule ne suffit pas à les départager ; ce qui lève l'ambiguïté, c'est de savoir que la première est de l'anglais idiomatique tandis que la seconde est saugrenue. Un *modèle de langage* fournit ce jugement : étant donné une séquence de jetons (tokens) $x_1, \ldots, x_T$ issus d'un vocabulaire $\mathcal{V}$, tels que les jetons BPE construits dans la :numref:`sec_text-sequence`, il estime la probabilité jointe $P(x_1, \ldots, x_T)$.

<!--en:cf629f3b-->
À première vue, attribuer une probabilité à chaque séquence possible paraît désespéré : même avec notre modeste vocabulaire de 1024 jetons, il existe déjà $1024^{10} \approx 10^{30}$ séquences de longueur dix. Heureusement, la règle de la chaîne des probabilités (:numref:`sec_sequence`) transforme sans la moindre approximation cette distribution jointe intraitable en un produit de probabilités conditionnelles du jeton suivant, chacune conditionnée par le préfixe précédent $x_{<t} = x_1, \ldots, x_{t-1}$ :

<!--en:941cbeb7-->
Un modèle de langage est donc fondamentalement un prédicteur du jeton suivant. Ces mêmes distributions conditionnelles nous permettent à la fois d'*évaluer* une séquence existante (en les multipliant, ou en additionnant leurs logarithmes) et de *générer* un nouveau texte (en échantillonnant $x_1$, puis $x_2$ sachant $x_1$, et ainsi de suite pas à pas). Fait remarquable, un vaste éventail de tâches se reformule directement comme de la continuation de texte : compléter l'instruction générative (prompt) « The novella The Time Machine was written by » revient à répondre à une question factuelle, ce qui constitue précisément le paradigme à la base des grands modèles de langage modernes (:numref:`sec_gpt`).

<!--en:1bba1592-->
Nous commençons par l'estimateur le plus simple possible pour ces probabilités conditionnelles, le comptage des occurrences dans un corpus, et examinons pourquoi il achoppe rapidement. Afin d'évaluer objectivement les améliorations, nous introduisons la perplexité, comparons deux méthodes classiques de lissage, puis définissons les bits par octet pour comparer équitablement des modèles utilisant des segmenteurs différents. Enfin, nous construisons le chargeur de données par mini-lots qui alimentera en séquences segmentées en jetons les modèles de langage neuronaux des sections suivantes.

<!--en:39db4a36-->
## Modèles de langage à $n$-grammes

<!--en:a76b6357-->
### Modèles de Markov et comptage

<!--en:60ddaf47-->
Comme chaque facteur de l':eqref:`eq_lm_factorization` dépend de l'intégralité du préfixe $x_{<t}$, le nombre de contextes distincts croît sans borne lorsque $t$ augmente. Invoquer la condition de Markov (:numref:`subsec_markov-models`) tronque le contexte aux $n-1$ jetons les plus récents :

<!--en:c737b2b1-->
Bien que cette hypothèse soit indéniablement grossière (une phrase n'oublie évidemment pas son sujet au bout de deux mots), elle ramène l'ensemble des contextes possibles à un cardinal fini. Un modèle sans contexte ($n=1$) est appelé modèle *unigramme*, un modèle conditionné par un seul jeton précédent ($n=2$) modèle *bigramme*, et un modèle conditionné par deux jetons précédents ($n=3$) modèle *trigramme*. Sous l'estimation du maximum de vraisemblance, chaque probabilité conditionnelle se réduit à un rapport d'effectifs observés dans le corpus. En notant $N(\cdot)$ le nombre d'apparitions d'une suite de jetons dans le corpus d'entraînement, nous obtenons

<!--en:546f719e-->
soit la proportion empirique des cas où le contexte $(x_{t-n+1}, \ldots, x_{t-1})$ a été suivi de $x_t$. Un modèle de langage à $n$-grammes n'est rien d'autre qu'une table de consultation de ces fréquences relatives conditionnelles.

<!--en:b9080919-->
Estimons des tables d'unigrammes, de bigrammes et de trigrammes sur *The Time Machine*. Tandis que les modèles de langage neuronaux de la suite du chapitre opéreront sur des jetons BPE, nous segmentons ici le roman en mots afin que les passages générés soient faciles à inspecter à l'œil nu. En réutilisant la normalisation simple en lettres minuscules de la :numref:`sec_text-sequence`, nous découpons selon les espaces et réservons les derniers 10 % du texte pour l'évaluation. Le vocabulaire réunit tous les mots présents dans le jeu d'entraînement ; tout mot du texte réservé absent de l'entraînement est envoyé sur le jeton inconnu `<unk>`.

<!--en:933be907-->
La classe `NGramLM` ci-dessous stocke, pour chaque contexte observé de $(n-1)$ jetons, un compteur des jetons qui l'ont suivi à l'entraînement, soit tout le nécessaire pour évaluer l':eqref:`eq_ngram_mle` (l'attribut `alpha` servira sous peu lors de l'introduction du lissage). Sa méthode `sample` prolonge un préfixe donné en tirant de manière répétée le jeton suivant proportionnellement à son effectif sachant les $n-1$ jetons les plus récents.

<!--en:489e2b04-->
Pour observer ce que ces tables saisissent réellement, interrogeons le modèle trigramme sur le contexte `"the time"`, qui revient fréquemment dans un roman consacré au voyage dans le temps.

<!--en:188a391a-->
Dans la partie d'entraînement, `"the time"` apparaît 87 fois et est suivi de `"traveller"` environ une fois sur deux et de `"machine"` environ une fois sur trois, ce qui montre que la table capte aisément les expressions phares du roman. Toutefois, des contextes aussi fréquents font figure d'exception : pour plus de quatre paires de mots observées sur cinq, la table d'entraînement n'enregistre qu'une unique suite.

<!--en:4732c6df-->
### Échantillonnage à partir de modèles à $n$-grammes

<!--en:174fadf5-->
Générer du texte applique directement l':eqref:`eq_lm_factorization` : tirer le jeton suivant selon la distribution conditionnelle sachant le préfixe courant, l'ajouter à la suite et recommencer. Comme une sortie d'apparence fluide peut aisément masquer une mémorisation mot à mot, nous accompagnons nos échantillons d'une fonction diagnostique, `longest_copy`, qui mesure le plus long segment contigu de mots générés figurant textuellement dans le jeu d'entraînement.

<!--en:85013ca3-->
Nous amorçons chaque modèle avec le préfixe `"the time"` et générons 25 mots, en laissant le générateur de nombres aléatoires sans graine fixe afin que chaque exécution produise de nouveaux échantillons.

<!--en:37b1df53-->
Le modèle unigramme émet des mots selon leur fréquence dans le corpus sans aucune cohérence grammaticale ; le modèle bigramme enchaîne des paires localement plausibles qui dérivent sans but, puisque chaque mot ne dépend que de son prédécesseur immédiat ; et l'échantillon trigramme sonne déjà remarquablement comme du H. G. Wells.

<!--en:816a4a7f-->
Sur un corpus de 30 000 mots, cependant, le trigramme sonne comme du Wells avant tout parce qu'une grande partie *est* du Wells. La longueur du plus long segment copié met aussitôt ce comportement à nu, passant de deux ou trois mots pour l'unigramme à une poignée pour le bigramme, et typiquement de sept à une douzaine de mots consécutifs pour le trigramme. Dès que l'échantillonneur tombe sur une paire de mots qui n'a eu qu'un seul successeur à l'entraînement, il se retrouve engagé sur un rail déterministe unique, rejouant mot pour mot des propositions entières du roman. Au lieu de généraliser, le modèle recoud entre eux des fragments mémorisés. (Estimées sur des milliards de mots, les tables de $n$-grammes captent bel et bien une riche syntaxe locale de l'anglais, raison pour laquelle elles ont alimenté pendant des décennies la reconnaissance vocale et la traduction automatique statistique.)

<!--en:301e40d4-->
### Parcimonie des effectifs

<!--en:7f06e922-->
Cette mémorisation est le symptôme visible d'un goulot d'étranglement statistique plus profond. Le nombre de $n$-grammes *possibles* vaut $|\mathcal{V}|^n$ et croît exponentiellement avec $n$, tandis que le nombre de $n$-grammes effectivement présents dans un corpus ne croît que linéairement avec la longueur de ce corpus. Nous pouvons mesurer directement la parcimonie qui en résulte en vérifiant quelle fraction des $n$-grammes du texte réservé n'est jamais apparue, ne serait-ce qu'une fois, à l'entraînement.

<!--en:2abafb50-->
Environ un mot réservé sur douze n'est jamais apparu à l'entraînement, la moitié des paires de mots réservées sont inédites, et près de neuf triplets de mots sur dix ont un effectif nul. Sous l'estimateur du maximum de vraisemblance de l':eqref:`eq_ngram_mle`, chaque $n$-gramme inédit reçoit une probabilité nulle, et un seul facteur nul dans l':eqref:`eq_lm_factorization` attribue une probabilité nulle à tout un passage pourtant parfaitement valide en anglais.

<!--en:d49ea02e-->
### Fréquence des mots et loi de Zipf

<!--en:597eb530-->
Pourquoi les tables d'effectifs deviennent-elles creuses aussi vite ? La cause profonde tient à la distribution fortement asymétrique de la fréquence des mots dans le langage naturel. À l'aide de la classe `Vocab` de la :numref:`sec_text-sequence`, qui classe les jetons par fréquence décroissante, inspectons les dix mots les plus courants de *The Time Machine*.

<!--en:3b9c2559-->
Ces dix mots les plus fréquents ne révèlent rien du voyage dans le temps : ce sont des articles, des pronoms et des prépositions (souvent appelés *mots vides*, stop words), et presque n'importe quel roman victorien produirait une liste quasi identique. Ce qui frappe, c'est la rapidité avec laquelle les fréquences chutent : le dixième mot le plus courant est déjà cinq fois moins fréquent que le premier. Tracée sur des axes log-log, la fréquence en fonction du rang suit de près une droite au-delà des tout premiers rangs, signature caractéristique d'une loi de puissance. Plus précisément, la fréquence $n_i$ du mot de rang $i^\textrm{th}$ obéit à la *loi de Zipf* :

<!--en:7713d3dc-->
pour un exposant $s$ et une constante $c$. La fonction auxiliaire `zipf_fit` ci-dessous estime $s$ et $c$ en ajustant une droite dans l'espace log-log sur les rangs 10 à 1000.

<!--en:ee26fdd4-->
En appliquant `zipf_fit` aux fréquences de mots `freqs` issues de `vocab.token_freqs`, nous affichons l'exposant ajusté $s$ et superposons la droite en loi de puissance aux effectifs empiriques.

<!--en:1d29f40e-->
L'exposant ajusté se situe près de 1, conformément à l'observation classique de Zipf à travers les langues naturelles. Les distributions en loi de puissance sont à queue lourde : bien que chaque mot rare pris isolément apparaisse peu souvent, il existe tant de mots rares distincts qu'ils représentent ensemble une part substantielle de n'importe quel texte. Pour vérifier si les bigrammes et les trigrammes se comportent de manière analogue, calculons leurs courbes de fréquence, ajustons leurs exposants de Zipf, mesurons la proportion de $n$-grammes distincts n'apparaissant qu'une seule fois et traçons les trois courbes sur la même figure.

<!--en:1e359bbf-->
Les paires et les triplets de mots suivent eux aussi des lois de puissance, quoique avec des exposants plus faibles (environ 0,7 et 0,5). Point crucial pour les modèles par comptage, la queue s'alourdit considérablement lorsque $n$ croît : alors que la moitié des mots distincts n'apparaissent qu'une seule fois, plus de neuf trigrammes distincts sur dix sont des singletons dont l'estimation de probabilité repose sur une unique observation. C'est cette queue lourde qui engendre l'avalanche de trigrammes inédits sur le texte réservé : tout modèle qui estime chaque contexte indépendamment exige exponentiellement plus de données à mesure que le contexte s'allonge.

<!--en:452c1ec1-->
## Perplexité et lissage

<!--en:0d595c81-->
### Perplexité

<!--en:4780f5ab-->
L'examen des tables d'effectifs a révélé une parcimonie sévère que nos générations d'échantillons avaient dissimulée. Avant de tenter de corriger ces tables, il nous faut une métrique quantitative rigoureuse permettant de vérifier si une modification améliore réellement la généralisation. Évaluer la probabilité jointe d'un texte réservé constitue un point de départ naturel, mais les probabilités brutes de séquences décroissent exponentiellement avec la longueur du document : tout modèle attribue une probabilité immensément plus faible à *Guerre et Paix* de Tolstoï qu'au *Petit Prince* de Saint-Exupéry, quelle que soit sa qualité intrinsèque. Ce qu'il nous faut, c'est une moyenne par jeton.

<!--en:1192a422-->
La théorie de l'information fournit exactement cette mesure. Dans la :numref:`subsec_info_theory_basics`, nous avons vu que la perte d'entropie croisée d'un classifieur probabiliste est égale à la *surprise* (surprisal) de la véritable étiquette, à savoir l'opposé du logarithme de la probabilité qui lui est attribuée. Comme un modèle de langage agit à chaque position comme un classifieur du jeton suivant, nous l'évaluons par sa surprise moyenne sur l'ensemble des $T$ jetons de la séquence :

<!--en:3af94cfa-->
où $P$ désigne la distribution prédictive du modèle et $x_t$ le jeton effectivement observé au pas $t$. Comme cette moyenne est normalisée par la longueur, des documents de tailles différentes deviennent directement comparables. En traitement automatique des langues, il est d'usage d'en rapporter l'exponentielle (:eqref:`eq_avg_ce_for_lm`), appelée *perplexité* :cite:`Jelinek.Mercer.Bahl.ea.1977` :

<!--en:0bcc4e89-->
De manière équivalente, la perplexité est la moyenne géométrique de l'inverse de la probabilité attribuée à chaque jeton observé. Un modèle qui attribue la probabilité $1/4$ à chaque jeton cible atteint une perplexité de 4, soit la même incertitude qu'un choix uniforme entre quatre candidats équiprobables. La perplexité s'interprète donc naturellement comme le *facteur de branchement effectif* du modèle par jeton. Trois cas limites bornent cette échelle :

<!--en:c12f668a-->
* Un modèle qui prédit toujours le vrai jeton avec probabilité 1 atteint la perplexité minimale possible, égale à 1.

<!--en:d7d203d9-->
* Un modèle qui attribue une probabilité 0 ne serait-ce qu'à un seul jeton observé subit une perplexité infinie.

<!--en:f8024e04-->
* Un modèle de référence prédisant la loi uniforme sur le vocabulaire atteint une perplexité égale à $|\mathcal{V}|$, fixant une borne supérieure que tout modèle utile se doit de battre.

<!--en:b37ad5bc-->
Nos modèles à $n$-grammes par maximum de vraisemblance non lissés se heurtent aussitôt au deuxième cas : comme ils attribuent une probabilité nulle à tout $n$-gramme inédit, un seul trigramme nouveau dans le texte réservé envoie la perplexité à l'infini. Pour évaluer et comparer utilement des modèles par comptage, nous devons d'abord *lisser* les effectifs afin d'éliminer les zéros.

<!--en:07b230ca-->
### Lissage de Laplace

<!--en:731a7653-->
Le remède classique est le *lissage de Laplace* (aussi appelé lissage additif en $\alpha$), qui ajoute une constante strictement positive $\alpha > 0$ à chaque effectif et $\alpha |\mathcal{V}|$ au dénominateur afin que la distribution obtenue demeure normalisée :

<!--en:77add483-->
Tout $n$-gramme inédit reçoit désormais une petite probabilité strictement positive, et tout contexte totalement inédit se rabat sur la loi uniforme $1/|\mathcal{V}|$. L'idée précède de deux siècles la modélisation du langage : Laplace l'avait introduite avec $\alpha = 1$ pour estimer la probabilité que le soleil se lève demain sachant qu'il s'est levé chaque jour jusqu'ici.

<!--en:9e5c7f0e-->
Ajoutons d'abord à `NGramLM` une méthode `prob` lissée selon Laplace qui implémente l':eqref:`eq_laplace_smoothing` à l'aide de la constante de lissage `alpha` stockée dans le modèle.

<!--en:b62afb89-->
Une fois `prob` définie, `eval_nll` somme la log-vraisemblance négative le long d'une séquence de jetons afin de calculer la perplexité sur les données réservées `words_val` pour chaque ordre de $n$-gramme.

<!--en:b397eda4-->
Sous le lissage de Laplace, le modèle trigramme, dont les échantillons générés semblaient les plus convaincants, souffre en réalité de la *pire* perplexité sur le texte réservé, avec une large marge, tandis que le bigramme dépasse à peine l'unigramme. La parcimonie des effectifs explique ces deux constats : lorsque 87 % des trigrammes réservés sont inédits, l'immense majorité des prédictions du trigramme se réduit à des estimations lissées quasi uniformes. Ajuster $\alpha$ ne suffit d'ailleurs pas à le sauver : même la valeur optimale de $\alpha$ issue de l'exercice :exref:`ex_language-model-smoothing-constant` laisse la perplexité du trigramme au-dessus de 2400. Des échantillons fluides se révèlent être un guide trompeur pour juger de la généralisation.

<!--en:a909f686-->
Ces chiffres mettent en lumière les deux défauts fondamentaux du lissage de Laplace. Premièrement, il répartit uniformément la masse de probabilité entre tous les successeurs inédits, sans tenir compte de la plausibilité générale de chaque mot. Deuxièmement, il ne sait pas se replier sur des contextes plus courts : un trigramme inédit reçoit la même estimation plate, que ses deux derniers mots forment un bigramme fréquent ou une paire invraisemblable.

<!--en:a56a15c9-->
### Lissage de Kneser-Ney

<!--en:e612c040-->
Le lissage de Kneser-Ney :cite:`Kneser.Ney.1995`, dans la formulation interpolée proposée par :citet:`Chen.Goodman.1999`, corrige ces deux défauts et s'est imposé pendant deux décennies comme le meilleur modèle de langage fondé sur le comptage. Notons $u$ un contexte de $n-1$ jetons, $w$ le jeton suivant et $u'$ le contexte raccourci obtenu en supprimant le jeton le plus ancien de $u$. La méthode associe trois idées complémentaires.

<!--en:69ac1cd8-->
La première est la *décote absolue* (absolute discounting). Les effectifs empiriques surestiment systématiquement la fréquence réelle des événements rares : un $n$-gramme observé une fois à l'entraînement apparaîtra en moyenne moins d'une fois dans un nouvel échantillon de même taille, en raison du biais de sélection parmi l'immense réservoir de $n$-grammes rares. Soustraire une décote fixe $0 < D < 1$ de chaque effectif non nul corrige ce biais à la hausse, d'autant plus fortement que l'effectif est petit et la distorsion marquée, et libère dans le contexte $u$ une masse totale de probabilité égale à $D\,S(u)/N(u)$, où $S(u)$ désigne le nombre de types de jetons distincts observés immédiatement après $u$ à l'entraînement.

<!--en:ff6c7e41-->
La deuxième idée est l'*interpolation* : au lieu d'étaler uniformément la masse ainsi libérée, nous l'attribuons à l'estimation d'ordre immédiatement inférieur $P_\textrm{KN}(w \mid u')$, définie récursivement exactement de la même manière jusqu'au plancher uniforme $1/|\mathcal{V}|$ :

<!--en:507c0a9a-->
Sous cette récurrence, un contexte fréquemment observé s'appuie principalement sur ses propres effectifs empiriques, tandis qu'un contexte suivi d'une grande variété de successeurs transfère davantage de poids au contexte plus court, traduisant l'intuition qu'un contexte ayant déjà admis de nombreuses suites différentes est aussi plus susceptible d'en admettre de nouvelles. Si un contexte $u$ n'a jamais été observé à l'entraînement, toute la masse de probabilité est transmise à l'ordre inférieur : $P_\textrm{KN}(w \mid u) = P_\textrm{KN}(w \mid u')$.

<!--en:01548614-->
La troisième idée modifie *ce que* comptent les ordres inférieurs. Comme la distribution d'ordre inférieur est sollicitée avant tout pour évaluer des mots qui ne sont pas apparus dans le contexte plus long, elle doit mesurer la propension d'un mot à entrer dans de *nouveaux* contextes plutôt que sa fréquence brute dans le corpus. Dans notre texte d'entraînement, `"traveller"` apparaît 49 fois, mais ne suit que deux mots distincts (`"time"` 48 fois et `"real"` une fois), tandis que `"said"` apparaît 76 fois après 48 prédécesseurs différents. La fréquence unigramme brute prédirait à tort `"traveller"` presque aussi volontiers que `"said"` dans un contexte inconnu, alors que compter les prédécesseurs distincts reconnaît que `"traveller"` apparaît rarement sans `"time"`. (L'exemple classique en TAL est `"Francisco"`, fréquent dans les articles de presse mais presque exclusivement précédé de `"San"`.) Kneser-Ney remplace donc $N(u, w)$ à chaque ordre strictement inférieur à l'ordre maximal par l'*effectif de continuation* (continuation count), à savoir le nombre de jetons distincts qui précèdent $(u, w)$ à l'entraînement, $N(u)$ et $S(u)$ étant calculés de façon analogue à partir de ces effectifs de continuation.

<!--en:6bda739e-->
Mieux encore, le paramètre de décote $D$ admet une estimation analytique simple établie par :citet:`Ney.Essen.Kneser.1994` : $D = c_1 / (c_1 + 2 c_2)$ à chaque ordre, où $c_1$ et $c_2$ désignent respectivement le nombre de $n$-grammes distincts de cet ordre apparaissant exactement une fois et deux fois (en utilisant les effectifs de continuation sous l'ordre maximal).

<!--en:ee9a8339-->
La fonction `kneser_ney` ci-dessous implémente intégralement l':eqref:`eq_kneser_ney` : elle recense les $n$-grammes de l'ordre le plus élevé, en déduit les effectifs de continuation de chaque ordre inférieur à partir des uplets distincts de l'ordre immédiatement supérieur, calcule $N(u)$, $S(u)$ et $D$, puis évalue la récurrence le long d'une séquence de jetons en renvoyant la log-probabilité (en nats) de chaque jeton sachant son préfixe disponible.

<!--en:4de59dac-->
Avant d'évaluer l'ensemble du jeu de validation, observons Kneser-Ney à l'œuvre sur notre contexte familier `"the time"`. Ci-dessous, nous affichons la décote trigramme $D$ et comparons les probabilités attribuées par les lissages de Kneser-Ney et de Laplace à trois suites candidates : `"traveller"`, qui a suivi `"the time"` dans 47 de ses 87 occurrences d'entraînement, et deux mots qui ne l'ont jamais suivi à l'entraînement, `"was"` et `"filby"`.

<!--en:2a2d8957-->
La décote trigramme vaut environ $0.9$, retranchant près d'une unité entière à chaque trigramme observé, reflet saisissant du bruit qui affecte les observations uniques. Pour un trigramme courant d'effectif 47, soustraire $0.9$ ne change presque rien et maintient `"traveller"` près de sa fréquence empirique de $47/87$, alors que le lissage de Laplace gaspille près d'un tiers de cette masse de probabilité à travers le vocabulaire. Le contraste sur les suites inédites est plus net encore : le lissage de Laplace traite `"was"` et `"filby"` de façon identique, tandis que Kneser-Ney reconnaît que `"was"` suit une grande variété de contextes alors que `"filby"` n'apparaît que dans très peu d'entre eux, séparant leurs probabilités de plus d'un ordre de grandeur. Mesurons le gain qui en résulte sur le texte réservé.

<!--en:de24ffdd-->
Kneser-Ney inverse complètement le classement. Même son unigramme bat celui de Laplace, son bigramme divise la perplexité par près de deux, et son trigramme surpasse tous les autres modèles par comptage car les trigrammes inédits se replient progressivement sur des estimations de continuation bigrammes et unigrammes bien calibrées au lieu de s'effondrer vers une prédiction uniforme. Remarquez toutefois que le trigramme n'améliore que modestement le bigramme : la plupart des trigrammes réservés demeurant inédits, le modèle trigramme se replie sur le bigramme à la majorité des positions. Atteindre une faible perplexité sur du texte *inédit* constitue l'épreuve décisive d'un modèle de langage, et la perplexité servira de repère principal pour les modèles neuronaux qui suivent.

<!--en:902dd94e-->
Malgré tout, Kneser-Ney partage une limite fondamentale avec toute méthode fondée sur le comptage : si le lissage redistribue la masse de probabilité hors des zéros, il reste incapable d'inférer quelles combinaisons inédites sont sémantiquement plausibles. Comme une table d'effectifs traite chaque jeton comme un symbole atomique indépendant des autres, elle n'a aucun moyen de savoir que `"cat"` et `"feline"` partagent des rôles syntaxiques et sémantiques proches, ou que `"I want to eat, grandma"` est anodin tandis que `"I want to eat grandma"` est inquiétant. Partager la force statistique entre des mots et des contextes apparentés exige des représentations continues apprises : c'est très exactement la motivation du passage aux réseaux de neurones dans la :numref:`sec_rnn`.

<!--en:61bb8a82-->
### Bits par octet

<!--en:2734e2e1-->
La perplexité souffre d'une limite majeure : elle dépend du choix de la segmentation en jetons. Comme un modèle par caractères choisit à chaque pas parmi 27 symboles tandis qu'un modèle par mots choisit parmi plusieurs milliers, leurs perplexités brutes se situent sur des échelles totalement différentes et ne peuvent pas être comparées directement. Or la segmentation en jetons n'est qu'un choix de conception interne (:numref:`sec_text-sequence`), auquel une métrique d'évaluation équitable se doit d'être invariante. Heureusement, le remède est simple : changer de dénominateur. Au lieu de diviser la surprise totale par le nombre de jetons, nous la divisons par le nombre d'*octets* du texte évalué, grandeur déterminée uniquement par le texte lui-même. Exprimer la surprise en bits (logarithmes en base 2) fournit les *bits par octet* (bpb) :

<!--en:32a6a3d4-->
où $B$ est la longueur du texte évalué en octets UTF-8. Les bits par octet possèdent une signification opérationnelle immédiate en tant que taux de compression sans perte : couplé à un codeur arithmétique, un modèle atteignant $\textrm{bpb}$ bits par octet comprime le texte à une fraction $\textrm{bpb}/8$ de sa taille initiale en octets.

<!--en:577da165-->
Afin de comparer directement la perplexité et les bits par octet, nous ajustons des modèles trigrammes, d'abord avec le lissage de Laplace puis avec celui de Kneser-Ney, sur le même texte d'entraînement normalisé selon trois segmentations en jetons : caractères, mots et vocabulaire BPE de 1024 jetons (entraîné sur la partie d'entraînement normalisée à l'aide du segmenteur de la :numref:`sec_text-sequence`). Une subtilité s'impose pour que la comparaison reste honnête : chaque fois que le modèle par mots prédit `<unk>`, il n'a pas encore précisé *quel* mot hors vocabulaire est apparu. Pour encoder sans perte le texte réservé, le modèle par mots doit encore épeler chaque mot inconnu ; nous ajoutons donc $\log_2 27$ bits par lettre ainsi que l'espace finale, soit le coût d'un codage uniforme de chaque caractère parmi les 27 symboles normalisés.

<!--en:70815cf7-->
Mesurés par leur perplexité brute, les trois modèles lissés selon Laplace paraissent séparés par plus de deux ordres de grandeur ; mesurés en bits par octet, ils se tiennent tous à moins d'un tiers de bit les uns des autres, et le modèle par caractères, en apparence largement en tête en perplexité, ne l'emporte plus. À ordre de Markov $n$ fixé, des jetons plus grossiers couvrent de plus longs segments de texte : deux mots de contexte remontent sur environ dix caractères, tandis que deux caractères couvrent à peine une syllabe. Le modèle par mots serait en tête s'il n'était pénalisé par les mots hors vocabulaire, dont le coût d'épellation ajoute environ $0.6$ bit par octet et le relègue à la dernière place sous le lissage de Laplace. Le BPE au niveau de l'octet ne subit aucune pénalité hors vocabulaire, obtenant la meilleure compression et offrant une raison supplémentaire pour laquelle les modèles de langage modernes adoptent la segmentation en sous-mots.

<!--en:9cbe8956-->
Dans la dernière colonne, Kneser-Ney retranche plus d'un demi-bit par octet aux trigrammes BPE et par mots tout en laissant le trigramme par caractères pratiquement inchangé, puisqu'avec seulement 27 symboles très peu de trigrammes de caractères sont inédits et le lissage n'a guère à intervenir. À environ $1.9$ bit par octet, le trigramme BPE de Kneser-Ney constitue notre meilleure référence fondée sur le comptage.

<!--en:426b3e15-->
Les bits par octet constituent par conséquent la métrique de référence lorsqu'il s'agit de comparer des modèles de langage modernes bâtis sur des vocabulaires différents (par exemple un modèle à 50 000 jetons face à un modèle à 200 000 jetons). Trois repères permettent d'étalonner cette échelle : les expériences classiques de prédiction humaine de Shannon estimaient l'entropie de l'anglais imprimé à environ 1 bit par caractère :cite:`Shannon.1951` ; les modèles de langage neuronaux modernes compriment des textes web variés bien en dessous de 1 bit par octet ; et les modèles par comptage de cette section se situent entre environ $1.9$ et $2.8$ bits par octet.

<!--en:5a5d5b73-->
## Partitionnement des séquences

<!--en:ee371335-->
Les modèles de langage neuronaux des sections suivantes ingèrent des mini-lots de sous-séquences de jetons BPE de longueur fixe produites par le segmenteur de la :numref:`sec_text-sequence`. Assemblons dès maintenant ce pipeline de données.

<!--en:004ac7b6-->
Représentons-nous le corpus segmenté en jetons comme un unique flux contigu d'identifiants de jetons $x_1, x_2, x_3, \ldots$. Une fenêtre d'entrée de longueur $T$ débutant à l'indice $t$ contient $x_t, \ldots, x_{t+T-1}$, et sa cible associée est cette même fenêtre décalée d'un jeton vers la droite, $x_{t+1}, \ldots, x_{t+T}$. À mesure que le modèle parcourt la fenêtre d'entrée, il prédit le jeton suivant à chaque position, de sorte que chaque fenêtre fournit $T$ cibles supervisées du jeton suivant. Toute position de départ dans le corpus, hormis les $T$ derniers jetons, définit une fenêtre valide, deux fenêtres adjacentes se chevauchant sur tous leurs jetons sauf un (:numref:`fig_lang_model_data`). Pendant l'entraînement, nous échantillonnons aléatoirement des mini-lots de ces fenêtres afin d'assurer le brassage requis par la descente de gradient stochastique.

<!--en:ba53549f-->
![Les deux premières fenêtres d'entrée de longueur $T = 5$ sur les premiers jetons BPE de *The Time Machine* (␣ signale une espace initiale). Chaque cible correspond à son entrée décalée d'un jeton vers l'avant, et deux fenêtres consécutives se chevauchent sur tous les jetons sauf un ; un mini-lot réunit des fenêtres tirées au hasard.](../img/mdl-rnn-partitioning.svg)

<!--en:1025ad20-->
Le constructeur `TimeMachine` ci-dessous assemble l'ensemble du pipeline : il télécharge le roman, entraîne le segmenteur BPE de la :numref:`sec_text-sequence`, encode le texte en identifiants entiers et empile toutes les fenêtres chevauchantes de longueur `num_steps` dans deux tableaux alignés d'entrées (`X`) et de cibles (`Y`). Le segmenteur entraîné est stocké à la fois dans `data.tokenizer` et dans `data.vocab` afin que nous puissions décoder les identifiants en texte et interroger `len(data.vocab)` de façon uniforme quel que soit le mode de segmentation.

<!--en:0013d7d6-->
Les tableaux MXNet contiennent par défaut des nombres float32 ; le constructeur MXNet demande donc explicitement des identifiants entiers de jetons.

<!--en:c72f1753-->
Nous réservons les `num_train` premières fenêtres à l'entraînement et `num_val` fenêtres suivantes à la validation. Comme les fenêtres adjacentes se chevauchent fortement, celles qui suivent immédiatement la coupure d'entraînement contiendraient des jetons déjà apparus comme cibles d'entraînement ; écarter une zone tampon de `num_steps` fenêtres à la frontière empêche toute fuite de données entre l'entraînement et la validation. Lors de la validation, les mini-lots sont parcourus séquentiellement sans brassage.

<!--en:cdd0d6f8-->
Chaque mini-lot se compose de deux tenseurs d'entiers de forme (`batch_size`, `num_steps`). Le décodage d'une ligne d'exemple confirme que `X` contient la prose de Wells et que `Y` est décalé vers l'avant d'exactement un jeton.

<!--en:11e057a8-->
Une fenêtre de jetons BPE fournit bien plus de contexte que n'importe quelle table d'effectifs ne peut en exploiter : nos tables par mots manquaient déjà de données après seulement deux mots d'historique. Dans la section suivante, nous remplaçons les tables de consultation par un réseau de neurones qui comprime un préfixe arbitrairement long dans un état caché appris.

<!--en:30ac03ff-->
## Résumé

<!--en:12388241-->
Un modèle de langage attribue des probabilités aux séquences de jetons, et la règle de la chaîne des probabilités ramène cette tâche à la prédiction du jeton suivant, permettant à un même modèle à la fois d'évaluer et de générer du texte. Sous une hypothèse de Markov, les modèles à $n$-grammes estiment directement les probabilités du jeton suivant à partir des effectifs d'un corpus ; bien que simples à construire et capables de produire des échantillons localement fluides, ils se heurtent à la croissance exponentielle de l'espace des contextes ainsi qu'aux queues lourdes zipfiennes, qui réduisent la plupart des $n$-grammes observés à des singletons et conduisent ces modèles à mémoriser plutôt qu'à généraliser. La perplexité, exponentielle de l'entropie croisée moyenne par jeton, mesure le facteur de branchement effectif d'un modèle et met en évidence la mauvaise tenue des trigrammes lissés selon Laplace sur du texte réservé. Le lissage de Kneser-Ney interpolé applique une décote aux effectifs observés et redistribue la masse libérée vers des effectifs de continuation d'ordre inférieur, produisant les meilleurs modèles par comptage sans pouvoir toutefois généraliser entre jetons sémantiquement proches. Comme la perplexité dépend de la granularité du vocabulaire, les bits par octet fournissent un taux de compression invariant à la segmentation en jetons pour des comparaisons équitables entre modèles. Enfin, pour alimenter les modèles de langage neuronaux des sections suivantes, nous découpons le corpus segmenté en BPE en fenêtres chevauchantes entrée-cible de longueur fixe séparées par un intervalle tampon qui évite toute fuite vers le jeu de validation.

<!--en:2294243a-->
## Exercices

<!--en:30a1fcba-->
1. **Stockage dense ou creux.** Considérez un modèle 5-gramme sur un vocabulaire de $|\mathcal{V}| = 50{,}000$ jetons de mots.
    1. Combien d'éléments contient une table dense des probabilités conditionnelles de l':eqref:`eq_ngram_mle` ?
    1. Supposons au contraire que seuls les 5-grammes observés dans un corpus d'un billion de jetons soient stockés, à raison de 16 octets par entrée. Quelle mémoire maximale est nécessaire, et quelle fraction de l'ensemble des 5-grammes possibles est couverte ?
    1. Le vocabulaire de mots de la :numref:`subsec_markov-models-and-n-grams` comporte $|\mathcal{V}| = 4{,}316$ entrées, et le code y affiche le nombre de trigrammes de mots distincts dans le texte d'entraînement. Quelle fraction de tous les trigrammes possibles apparaît à l'entraînement ? Quelle fraction des trigrammes réservés y apparaît ? La couverture calculée en (b) fournit-elle par conséquent une bonne estimation de la fréquence à laquelle une requête sur un nouveau texte trouve son 5-gramme dans la table ?

<!--en:fcd0f1f2-->
1. [code] **Constante de lissage.** Balayez $\alpha$ dans l':eqref:`eq_laplace_smoothing` sur les 19 valeurs $\alpha = 10^{k/4}$ pour $k = -16, -15, \ldots, 2$, sur les modèles de mots unigramme, bigramme et trigramme, et tracez la perplexité réservée en fonction de $\alpha$ sur un axe logarithmique.
    1. Comment la meilleure valeur de $\alpha$ évolue-t-elle avec $n$, et pourquoi ?
    1. Classez les trois modèles, pris chacun à son meilleur $\alpha$, selon leur perplexité sur le texte réservé. En quoi ce classement diffère-t-il de celui affiché dans la :numref:`subsec_perplexity` avec la valeur par défaut $\alpha = 0.01$ de `NGramLM` ?
   :exlabel:`ex_language-model-smoothing-constant`

<!--en:1e5fc863-->
1. **Perplexité sous asymétrie.** Un corpus d'entraînement sur dix symboles est constitué d'un même symbole 91 % du temps et de chacun des neuf autres 1 % du temps.
    1. Calculez la perplexité du modèle unigramme estimé sur ce corpus lorsqu'on l'évalue sur un long texte de test tiré de la même distribution. Comment se compare-t-elle à la taille dix du vocabulaire ?
    1. Le modèle unigramme par mots de la :numref:`subsec_perplexity` choisit parmi plusieurs milliers de types de mots. Interprétez sa perplexité réservée comme un nombre effectif de choix équiprobables, et expliquez à l'aide de la loi de Zipf (:eqref:`eq_zipf_law`) pourquoi ce nombre est très inférieur à $|\mathcal{V}|$.

    *Adapté de Daniel Jurafsky et James H. Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/), brouillon de la 3e éd., exercice 3.12.*

<!--en:ab398937-->
1. **Fenêtres chevauchantes.** `d2l.TimeMachine` construit une ligne de `num_steps + 1` jetons consécutifs pour chaque position de départ possible dans le corpus. Les `num_steps` premiers jetons d'une ligne forment une ligne de `X`, et les `num_steps` derniers forment la ligne correspondante de `Y`. Les `num_train` premières lignes servent à l'entraînement, les `num_steps` suivantes sont écartées, et les `num_val` lignes qui suivent servent à la validation (:numref:`subsec_partitioning-seqs`). Prenez `num_steps=32`, `num_train=10000` et `num_val=5000`.
    1. En comptant ensemble les jetons d'entrée et de cible, quelles positions du corpus les lignes d'entraînement touchent-elles, et quelles positions les lignes de validation touchent-elles ? Combien de positions seraient touchées par les deux ensembles si aucune ligne n'était écartée, et pourquoi cela gonflerait-il artificiellement le score de validation ?
    1. Combien de fois par époque un jeton situé à l'intérieur de la plage d'entraînement sert-il de cible ?
    1. Combien de fenêtres produit une partition du corpus entier d'environ 66 000 jetons en fenêtres non chevauchantes de 32 jetons ? Comparez cette partition aux 10 000 lignes d'entraînement chevauchantes quant au nombre de fenêtres et au nombre de positions distinctes du corpus couvertes.

<!--en:79f73761-->
1. [code] **Normalisation entre longueurs.** ● `NGramLM` ne possède pas de jeton de fin de séquence. Entraînez un bigramme `NGramLM` avec $\alpha = 1$ et `vocab_size=3` sur une courte chaîne issue d'un vocabulaire à trois symboles. Utilisez `prob` et la règle de la chaîne (:eqref:`eq_lm_factorization`) pour sommer les probabilités de toutes les séquences de longueur 2, puis séparément celles de toutes les séquences de longueur 3.
    1. Que vaut chacune de ces sommes, et qu'indiquent ces deux sommes au sujet du modèle considéré comme distribution sur des séquences dont la longueur n'est pas fixée à l'avance ?
    1. Ajoutez un jeton de fin de séquence au vocabulaire, de sorte que `vocab_size=4`, et placez-le à la fin de la chaîne d'entraînement. Considérez une séquence comme complète dès qu'elle émet ce jeton. Montrez que la somme des probabilités de toutes les séquences complètes vaut désormais exactement un. Quelle propriété du modèle exclut qu'une masse de probabilité non nulle porte sur des séquences qui ne s'arrêtent jamais ?

    *Adapté de Daniel Jurafsky et James H. Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/), brouillon de la 3e éd., exercice 3.5.*

<!--en:8242db42-->
1. [code] **Trigrammes vus et inédits.** ● Séparez les positions réservées à partir du troisième mot selon que le trigramme de mots se terminant à cette position est apparu ou non à l'entraînement. Prenez les modèles de mots bigramme et trigramme, chacun réglé à son meilleur $\alpha$ issu du balayage de l'exercice :exref:`ex_language-model-smoothing-constant`, et calculez la log-vraisemblance négative moyenne de chaque modèle sur chacun des deux groupes. Sur quel groupe le trigramme est-il le meilleur modèle, et comment Kneser-Ney (:eqref:`eq_kneser_ney`) exploite-t-il ce fait ?

<!--en:d7dcec1c-->
[Discussions](https://d2l.discourse.group/t/117)

<!--en:7c88790f-->
[Discussions](https://d2l.discourse.group/t/118)

<!--en:561d9376-->
[Discussions](https://d2l.discourse.group/t/1049)

<!--en:08430c7a-->
[Discussions](https://d2l.discourse.group/t/18012)

<!--en:80d3c89f-->
Modèles de langage, perplexité et bits par octet<br>**factorisation par règle de la chaîne · EMV des n-grammes · loi de Zipf · perplexité · lissage de Laplace et de Kneser-Ney · bits par octet · fenêtres glissantes**

<!--en:eddb29b8-->
::: {.slide title="Le problème central de la modélisation statistique du langage"}

<!--en:412fafa0-->
[Motivation et formulation par règle de la chaîne]{.kicker}

<!--en:06fe742c-->
- **Surmonter l'explosion des $10^{30}$ séquences :** sur un vocabulaire de 1024 jetons, il existe $1024^{10} \approx 10^{30}$ séquences de longueur 10, mais la règle de la chaîne ramène l'estimation de densité jointe à une classification du jeton suivant à chaque pas $t$.

<!--en:3a388259-->
- **Une même loi, deux opérations :** les lois conditionnelles $P(x_t \mid x_{<t})$ permettent à la fois d'**évaluer** des passages candidats (p. ex. lever l'ambiguïté entre homophones acoustiques en RAP) et de **générer** du texte inédit par échantillonnage ancestral de gauche à droite.

<!--en:1a7782c6-->
::: {.slide title="Troncature de Markov et maximum de vraisemblance des n-grammes"}

<!--en:52a1f49e-->
[Modèles de langage par comptage]{.kicker}

<!--en:4068f894-->
Comme le préfixe complet $x_{<t}$ croît sans borne, un **modèle de langage à $n$-grammes** applique une approximation de Markov d'ordre $(n - 1)^\textrm{th}$ et estime chaque probabilité conditionnelle par le rapport empirique des effectifs $N(\cdot)$ du corpus d'entraînement :

<!--en:f991a26f-->
- **Ordres $n = 1, 2, 3$ :** unigramme ($n = 1$, aucun contexte), bigramme ($n = 2$, 1 jeton précédent) et trigramme ($n = 3$, 2 jetons précédents).

<!--en:083c66bf-->
- **Capture des tournures locales et déterminisme rigide :** après `"the time"` ($N = 87$), le trigramme de mots attribue $0.54$ à `"traveller"` et $0.31$ à `"machine"`, mais **$84\%$ de toutes les paires de mots observées à l'entraînement ne sont suivies que d'une seule suite unique**.

<!--en:72b9e203-->
::: {.slide title="Construire et échantillonner des modèles à n-grammes par comptage"}

<!--en:c8bf2621-->
[Implémentation de zéro]{.kicker}

<!--en:f6ad2b70-->
`NGramLM` associe chaque contexte observé de $(n - 1)$ jetons à un `Counter` de ses successeurs :

<!--en:8a28df16-->
::: {.slide title="L'illusion de mémorisation dans les n-grammes d'ordre supérieur"}

<!--en:d03584e4-->
[Échantillonnage qualitatif et généralisation réelle]{.kicker}

<!--en:5a8f9715-->
Pour tester si des échantillons d'apparence fluide traduisent une généralisation ou une copie littérale, `longest_copy` mesure le plus long segment contigu de mots générés copié directement depuis le texte d'entraînement :

<!--en:dfa57feb-->
**Pourquoi l'inspection d'échantillons peut induire en erreur :** l'unigramme émet une salade de mots décousus ; le bigramme enchaîne des paires localement valides ; et le trigramme sonne remarquablement comme du H. G. Wells **parce qu'il recopie mot à mot 7 à 12 mots consécutifs** dès que l'échantillonneur tombe sur l'une des $84\%$ de paires de mots dotées d'une unique suite à l'entraînement.

<!--en:53e06b39-->
::: {.slide title="Le mur de la parcimonie : croissance exponentielle des contextes"}

<!--en:160996a8-->
[Goulot d'étranglement statistique des tables d'effectifs]{.kicker}

<!--en:8ad9398e-->
Pourquoi les $n$-grammes d'ordre supérieur basculent-ils dans la mémorisation sur le jeu d'entraînement et échouent-ils sur le texte réservé ? Le nombre de $n$-grammes *possibles* croît exponentiellement en $|\mathcal{V}|^n$, tandis que la taille du corpus ne croît que linéairement :

<!--en:57bbbada-->
- **Effectifs nuls catastrophiques sur le texte réservé :** sur les derniers $10\%$ de *The Time Machine*, $8.4\%$ des unigrammes (envoyés sur `<unk>`), $51.5\%$ des bigrammes de mots et **$87.0\%$ des trigrammes de mots** ne sont jamais apparus dans le jeu d'entraînement.

<!--en:ed4c65be-->
- **Complexité de stockage :** au lieu d'allouer un tableau dense de taille $|\mathcal{V}|^n$ ($4316^3 \approx 8 \times 10^{10}$ cases), une table de hachage imbriquée `self.cont[ctx][token]` ne stocke que les $n$-grammes effectivement observés avec un effectif non nul à l'entraînement.

<!--en:1370743d-->
- **Effondrement à probabilité nulle :** sous l'estimation du maximum de vraisemblance ($\hat{P} = N(\text{trigram}) / N(\text{bigram})$), tout $n$-gramme inédit reçoit une probabilité $0$, de sorte qu'un seul triplet de mots nouveau attribue $\prod_{t=1}^T \hat{P}(x_t \mid x_{<t}) = 0$ à tout le passage de validation.

<!--en:4357e78e-->
::: {.slide title="La loi de puissance de Zipf dans les fréquences du langage naturel"}

<!--en:05986183-->
[Statistiques du langage naturel]{.kicker}

<!--en:5e5f833c-->
Les tables d'effectifs deviennent creuses si rapidement parce que la fréquence des mots dans le langage naturel est extrêmement asymétrique, obéissant à la **loi de puissance de Zipf** sur les rangs $i = 1, 2, \ldots, |\mathcal{V}|$ :

<!--en:d5fef681-->
- **Domination des mots vides :** les 10 premiers mots (*the, I, and, of, a, to, was, in, that, my*) sont des mots grammaticaux ; le rang 10 (`'my'`, $440$) est déjà $5\times$ plus rare que le rang 1 (`'the'`, $2{,}261$).

<!--en:8c864e35-->
- **Pente linéaire en log-log :** l'ajustement sur les rangs $10\text{--}1000$ donne un exposant de Zipf $s = 1.04 \approx 1$.

<!--en:a218c335-->
::: {.slide title="Lourdes queues de singletons des unigrammes aux trigrammes"}

<!--en:6fff9261-->
[Croissance zipfienne de la parcimonie]{.kicker}

<!--en:4fc832a4-->
Tracer sur les mêmes axes log-log les courbes rang-fréquence des unigrammes, bigrammes et trigrammes de mots révèle comment les queues en loi de puissance s'aplatissent et deviennent dominées par les singletons ($N = 1$) lorsque $n$ augmente :

<!--en:172bddaa-->
- **Aplatissement des exposants de Zipf :** la pente de la loi de puissance diminue de $s = 1.04$ (unigrammes) à $s = 0.69$ (bigrammes) et $s = 0.47$ (trigrammes).

<!--en:272dd8a1-->
- **Explosion des singletons :** **$52\%$ des mots distincts**, **$82\%$ des bigrammes distincts** et **$95\%$ des trigrammes distincts** de *The Time Machine* n'apparaissent qu'*une seule fois* dans tout le corpus.

<!--en:10bd0129-->
- **Conséquence :** estimer indépendamment chaque séquence de contexte exige des corpus exponentiellement plus vastes pour chaque jeton de contexte supplémentaire.

<!--en:97d19d6b-->
::: {.slide title="La perplexité : facteur de branchement effectif par jeton"}

<!--en:d2d03114-->
[Métrique d'évaluation quantitative]{.kicker}

<!--en:97c865eb-->
- **Facteur de branchement effectif :** attribuer la probabilité $1/k$ à chaque jeton cible produit $\textrm{PPL} = k$, soit l'incertitude équivalente au lancer d'un dé équilibré à $k$ faces à chaque pas.

<!--en:66f0631d-->
- **Échelle de calibration :** s'étend de $\textrm{PPL} = 1$ (oracle déterministe) à $|\mathcal{V}|$ (prédiction uniforme) et jusqu'à $\infty$ dès qu'un jeton de test reçoit une probabilité $0$.

<!--en:8d42b5a7-->
::: {.slide title="Le lissage de Laplace (additif en α) et ses modes de défaillance"}

<!--en:7a28ba67-->
[Lissage classique des effectifs]{.kicker}

<!--en:379af587-->
Le **lissage de Laplace (additif en $\alpha$)** élimine les probabilités nulles en ajoutant un pseudo-effectif $\alpha > 0$ au numérateur de chaque $n$-gramme et $\alpha|\mathcal{V}|$ au dénominateur du contexte :

<!--en:b3eb89a2-->
- **Le paradoxe fluidité contre perplexité :** sous le lissage de Laplace ($\alpha = 0.01$), le trigramme, dont les échantillons générés ressemblaient le plus à du Wells, souffre de la **pire perplexité sur données réservées ($2{,}481.4$ contre $753.6$ pour le bigramme)**.

<!--en:df1412c7-->
- **Pourquoi le lissage de Laplace échoue en $n = 3$ :** comme $87\%$ des trigrammes de validation sont inédits, le lissage de Laplace attribue à la plupart des positions de test une prédiction quasi uniforme (exactement $1/|\mathcal{V}|$ chaque fois que le contexte de deux mots est lui-même inédit, soit environ une fois sur deux), ignorant à la fois la fréquence générale des mots et le contexte bigramme observé $(x_{t-1})$.

<!--en:f4873a7b-->
::: {.slide title="Kneser-Ney interpolé : décote absolue et repli"}

<!--en:7a929a77-->
[Lissage d'effectifs de référence]{.kicker}

<!--en:1cbf0dc6-->
- **Décote absolue ($D \approx 0.93$) :** soustrait $D = c_1 / (c_1 + 2c_2)$ de chaque effectif non nul afin de corriger le biais de sélection des singletons, libérant la masse $D\,S(u)/N(u)$.

<!--en:9f5c2584-->
- **Interpolation récursive :** alloue la masse libérée au contexte suffixe de repli $u' = u_{2:}$ jusqu'au plancher uniforme $1/|\mathcal{V}|$.

<!--en:89be6617-->
- **Effectifs de continuation aux ordres inférieurs :** les ordres inférieurs comptent combien de *prédécesseurs distincts* précèdent $w$ (favorisant un mot polyvalent comme `"said"` par rapport à un mot lié à un contexte fixe comme `"traveller"`).

<!--en:0ce350cf-->
::: {.slide title="Implémenter Kneser-Ney interpolé en Python"}

<!--en:c8bf2621-2-->
[Implémentation de zéro]{.kicker}

<!--en:08f97d4a-->
`kneser_ney` calcule les effectifs de continuation, estime $D_k = c_1 / (c_1 + 2c_2)$ et évalue la récurrence :

<!--en:e3eb5f91-->
::: {.slide title="Kneser-Ney face à Laplace sur les mots vus et inédits"}

<!--en:18c4776a-->
[Comparaison empirique des lissages]{.kicker}

<!--en:de8dbc27-->
La comparaison entre Kneser-Ney et Laplace ($\alpha = 0.01$) après le contexte `"the time"` ($N = 87$) et sur l'ensemble du jeu de validation montre pourquoi Kneser-Ney a dominé le TAL statistique pendant deux décennies :

<!--en:e6e980b2-->
- **Préservation des $n$-grammes fréquents :** pour le mot observé `"traveller"` ($N = 47$), soustraire $D \approx 0.93$ maintient $P_{\textrm{KN}} = 0.53 \approx 47/87$, tandis que Laplace gaspille un tiers de la masse ($\hat{P}_\alpha = 0.36$) sur $4{,}316 \times 0.01 = 43.16$ pseudo-effectifs fantômes.

<!--en:c4fab331-->
- **Discrimination des suites inédites :** Laplace attribue exactement la même probabilité ($7.7 \times 10^{-5}$) aux suites inédites `"was"` et `"filby"`, tandis que Kneser-Ney évalue le mot polyvalent `"was"` **$16\times$ plus haut** que `"filby"`, réduisant d'un facteur $8\times$ la perplexité trigramme réservée ($2{,}481.4 \to 300.1$).

<!--en:36491e05-->
::: {.slide title="Pourquoi la perplexité ne peut pas comparer des segmenteurs différents"}

<!--en:fdbd278b-->
[Évaluation invariante au segmenteur]{.kicker}

<!--en:d3c5cfe4-->
- **L'incompatibilité des échelles :** la perplexité divise par le nombre de jetons $T$, de sorte qu'un modèle par caractères ($\textrm{PPL} \approx 6.4$), un modèle BPE-1024 ($\textrm{PPL} \approx 63$) et un modèle par mots ($\textrm{PPL} \approx 300$) vivent sur des échelles incomparables.

<!--en:6cebe169-->
- **Bits par octet ($\textrm{bpb}$) :** normaliser la surprise totale en base 2 par la longueur invariante $B$ en octets UTF-8 mesure le taux exact de compression sans perte ($\textrm{bpb}/8$).

<!--en:96e41484-->
::: {.slide title="Comparer caractères, BPE et mots en bits par octet"}

<!--en:48f83f93-->
[Banc d'essai inter-granularités]{.kicker}

<!--en:9c05b93b-->
Évaluer des modèles trigrammes sur les segmentations par caractères, BPE-1024 et mots sur exactement le même texte réservé (en ajoutant $\log_2 27$ bits/lettre pour épeler chaque jeton `<unk>` du modèle par mots) place les trois approches sur une échelle unique :

<!--en:284cbfea-->
- **D'un écart de $400\times$ en PPL à $0.2$ bpb :** alors que les perplexités de Laplace s'étalent de $6.4$ à $2{,}481.4$, leurs bits par octet restent regroupés entre $2.58\text{--}2.81$ bpb.

<!--en:7515a26d-->
- **Pourquoi BPE-1024 l'emporte ($1.90$ bpb KN) :** deux jetons BPE couvrent $\sim 6$ caractères (contre 2 caractères pour un trigramme de caractères) tout en ne subissant **aucune pénalité d'épellation `<unk>`** (qui coûte $\approx 0.6$ bpb au trigramme de mots).

<!--en:3b75e339-->
::: {.slide title="Fenêtres glissantes entrée-cible pour l'entraînement neuronal"}

<!--en:67c7b5cb-->
[Partitionnement des données séquentielles]{.kicker}

<!--en:53e7a41d-->
Pour entraîner par SGD sur mini-lots les modèles de langage neuronaux de §{sec_rnn}–§{sec_decoding}, découpage du corpus encodé en BPE $x_1, x_2, \ldots$ en fenêtres chevauchantes de longueur $T = \texttt{num\_steps}$ :

<!--en:db8bb7a7-->
- **Entrée alignée et cible décalée de 1 pas :** une fenêtre débutant à l'indice $i$ forme la ligne d'entrée $\mathbf{X}_{i,:} = (x_i, \ldots, x_{i+T-1})$ et la ligne cible $\mathbf{Y}_{i,:} = (x_{i+1}, \ldots, x_{i+T})$.

<!--en:67ddad03-->
- **Supervision dense ($T$ cibles par ligne) :** chaque pas $t \in \{1, \ldots, T\}$ d'une fenêtre prédit le jeton suivant $x_{i+t}$ à partir du préfixe $(x_i, \ldots, x_{i+t-1})$.

<!--en:451aa98f-->
- **Échantillonnage aléatoire de mini-lots :** brasser les indices de départ des fenêtres en mini-lots de forme `(batch_size, num_steps)` décorèle les gradients entre mises à jour successives de la SGD.

<!--en:e3911ef1-->
::: {.slide title="Empêcher toute fuite entre entraînement et validation à travers les fenêtres"}

<!--en:dee0267b-->
[Implémentation du pipeline et garde-fou contre les fuites]{.kicker}

<!--en:3e70d648-->
::: {.slide title="Empêcher toute fuite entre entraînement et validation (suite)"}

<!--en:dee0267b-2-->
[Implémentation du pipeline et garde-fou contre les fuites]{.kicker}

<!--en:2e8c089b-->
- **Pourquoi écarter `num_steps` fenêtres à la frontière :** deux fenêtres adjacentes de longueur $T$ se chevauchent sur $T - 1$ jetons ; sauter `windows[num_train : num_train + num_steps]` garantit qu'aucun jeton de validation n'est jamais apparu comme cible d'entraînement.

<!--en:4f346b10-->
::: {.slide title="Inspecter les mini-lots produits par le chargeur TimeMachine"}

<!--en:80c2718c-->
[Vérification des formes et de l'alignement des tenseurs]{.kicker}

<!--en:e5e99b0c-->
Chaque mini-lot issu de `data.train_dataloader()` fournit deux tenseurs d'identifiants entiers `(X, Y)` de forme `(batch_size, num_steps)` où chaque élément de `Y` correspond à `X` décalé d'une colonne vers la gauche :

<!--en:154381af-->
::: {.slide title="Vérification des acquis : lissage, perplexité et fuites"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:b5401de3-->
Résoudre ces trois questions quantitatives sur le lissage, les bits par octet et le partitionnement en fenêtres :

<!--en:507a57ec-->
1. **Dilution par les pseudo-effectifs de Laplace :** dans *The Time Machine*, `"the time"` apparaît $N(u) = 87$ fois et est suivi de `"traveller"` $N(u, w) = 47$ fois ($|\mathcal{V}| = 4{,}316$). Calculer la probabilité lissée selon Laplace $\hat{P}_\alpha(\textrm{traveller} \mid \textrm{the time})$ pour $\alpha = 0.01$ et pour $\alpha = 1.0$. Pourquoi $\alpha = 1.0$ s'effondre-t-il ?

<!--en:1cbdf2ab-->
2. **De la perplexité aux bits par octet :** un modèle de langage neuronal en BPE atteint une perplexité de validation $\textrm{PPL} = 64.0$ sur un texte où chaque jeton BPE compte en moyenne $2.80$ octets UTF-8. Que valent ses bits par octet ($\textrm{bpb}$), et à quel pourcentage de la taille initiale en octets UTF-8 un codeur arithmétique pourrait-il comprimer le texte ?

<!--en:b4347abb-->
3. **Effectifs de continuation dans Kneser-Ney :** le mot `"Francisco"` possède une fréquence brute élevée dans les corpus de presse, mais apparaît presque exclusivement après `"San"`. Comparer sa probabilité unigramme au sens du maximum de vraisemblance avec sa probabilité de continuation unigramme de Kneser-Ney après un contexte bigramme inédit tel que `"ate ___"`.

<!--en:b845d8e2-->
::: {.slide title="Vérification des acquis : lissage, perplexité et fuites (réponses)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:34b62cec-->
1. **$\alpha = 0.01$ :** $(47 + 0.01) / (87 + 43.16) = 47.01 / 130.16 \approx 0.361$. **$\alpha = 1.0$ :** $(47 + 1) / (87 + 4316) = 48 / 4403 \approx 0.0109$ ; les $4{,}316$ pseudo-effectifs uniformes noient les $87$ observations réelles d'un facteur $50\times$.

<!--en:35caf3b6-->
2. **$\textrm{bpb} = \log_2(64.0) / 2.80 = 6.00 / 2.80 \approx 2.14\text{ bits/byte}$** (bits/octet), ce qui correspond à un taux de compression sans perte de $2.14 / 8 \approx 26.8\%$ de la taille initiale en octets.

<!--en:6b05e7e2-->
3. **EMV unigramme face à la continuation :** l'EMV unigramme brute attribue un score élevé à `"Francisco"` sur la base de ses occurrences totales, tandis que la continuation de Kneser-Ney compte combien de *prédécesseurs distincts* précèdent `"Francisco"` ($\approx 1$, `"San"`), lui attribuant une probabilité quasi nulle après `"ate"`.

<!--en:9f7c66ab-->
::: {.slide title="Résumé : modélisation du langage et métriques d'évaluation"}

<!--en:408fcbdb-->
[Points clés de la section]{.kicker}

<!--en:846a9ff4-->
| Modèle / Métrique | Définition mathématique | Force principale | Limite fondamentale |

<!--en:37da18ea-->
| **EMV à $n$-grammes** | $\hat{P}(x_t \mid u) = \frac{N(u, x_t)}{N(u)}$ pour $\|u\| = n - 1$ | Comptage rapide en une passe ; capte les expressions locales fréquentes | $87\%$ des trigrammes de mots réservés vérifient $N = 0 \implies \textrm{PPL} = \infty$ |

<!--en:fddeee29-->
| **Lissage de Laplace (add-$\alpha$)** | $\hat{P}_\alpha(x_t \mid u) = \frac{N(u, x_t) + \alpha}{N(u) + \alpha \lvert\mathcal{V}\rvert}$ | Garantit $\hat{P}_\alpha > 0$ partout | Dilue les effectifs vus ; se rabat sur $1/\lvert\mathcal{V}\rvert$ uniforme sur contexte inédit |

<!--en:e19b430c-->
| **Kneser-Ney interpolé** | $\frac{\max(N(u,w)-D, 0)}{N(u)} + \frac{D\,S(u)}{N(u)} P_{\textrm{KN}}(w \mid u')$ | Décote les singletons ($D \approx 0.9$) ; repli sur les effectifs de continuation | Traite les jetons comme des symboles orthogonaux (`"cat"` $\perp$ `"feline"`) |

<!--en:fa707bc4-->
| **Perplexité ($\textrm{PPL}$)** | $\exp\bigl(-\frac{1}{T}\sum_{t=1}^T \log P(x_t \mid x_{<t})\bigr)$ | Facteur de branchement effectif par jeton normalisé en longueur | L'échelle dépend de la taille $\lvert\mathcal{V}\rvert$ et de la granularité du segmenteur |

<!--en:2924c471-->
| **Bits par octet ($\textrm{bpb}$)** | $\frac{1}{B}\sum_{t=1}^T -\log_2 P(x_t \mid x_{<t}) = \frac{T}{B}\log_2 \textrm{PPL}$ | Taux de compression sans perte invariant au segmenteur ($\textrm{bpb}/8$) | Exige une pénalité explicite d'épellation hors vocabulaire si `<unk>` est présent |
