<!--en:dc36ac7b-->
# Travailler avec des séquences

<!--en:61354138-->
Lorsqu'un client de messagerie lit le préfixe « Thank you for your », il propose naturellement des suites telles que « help » ou « time ». De même, un service météorologique qui relève la température toutes les heures s'appuie sur les mesures récentes pour prévoir la suivante. Dans les deux situations, une bonne prédiction dépend non seulement de ce qui est apparu plus tôt, mais aussi de l'ordre dans lequel ces éléments sont apparus : mélanger les mots en « your thank for you » modifie complètement la suite attendue, et une courbe de température descendante appelle une prévision tout autre qu'une courbe ascendante. Aucun des modèles des chapitres précédents ne peut saisir directement cette structure, car ils associent une entrée unique de forme fixe, un vecteur $\mathbf{x} \in \mathbb{R}^d$, à une sortie et traitent chaque exemple comme indépendant des autres. Une phrase, un enregistrement audio ou un flux de mesures de capteurs enfreint ces deux hypothèses : sa longueur varie d'une instance à l'autre et ses éléments dépendent fortement les uns des autres.

<!--en:8b55dc8b-->
Dans cette section, nous reformulons la modélisation de séquences comme un problème que nous savons déjà résoudre : la régression. Nous prédisons chaque élément à partir des éléments qui le précèdent, en ramenant l'historique croissant à une entrée de taille fixe, soit en conservant une fenêtre des observations les plus récentes, soit en tenant à jour un résumé cumulatif de tout ce qui a été observé jusque-là. Pour mettre ces idées à l'épreuve dans un cadre où la vérité terrain exacte est connue, nous ajustons un modèle autorégressif linéaire sur fenêtre fixe à une sinusoïde bruitée. Comme nous le découvrirons, prédire un seul pas à l'avance est simple, tandis que prédire de nombreux pas à l'avance en réinjectant au modèle ses propres prédictions s'avère nettement plus ardu. La suite du chapitre transpose ces mêmes principes au texte.

<!--en:f65a78d3-->
## Données séquentielles

<!--en:c68629c6-->
Une *séquence* est une liste ordonnée de vecteurs de caractéristiques $\mathbf{x}_1, \ldots, \mathbf{x}_T$, ou, dans le cas scalaire, de valeurs $x_1, \ldots, x_T$, où l'indice $t \in \mathbb{Z}^+$ désigne le *pas de temps* et où la longueur $T$ peut varier d'une séquence à l'autre. Les exemples familiers abondent : un texte est une séquence de caractères, de sous-mots ou de mots ; un signal audio (parole ou musique) est une séquence d'échantillons d'onde ou de trames de spectrogramme ; et les séries temporelles telles que les cours boursiers, les relevés de capteurs ou les constantes vitales d'un patient arrivent mesure après mesure.

<!--en:a982c6e3-->
Si nous continuons de supposer que des séquences *entières*, comme des documents complets ou des séjours hospitaliers intégraux, sont tirées indépendamment selon une même loi sous-jacente sur les séquences, nous ne pouvons nullement supposer que les éléments *à l'intérieur* d'une séquence sont indépendants. Le traitement administré à un patient au dixième jour d'hospitalisation dépend étroitement de ce qui s'est produit au cours des neuf jours précédents. Loin d'être un obstacle, cette dépendance interne est précisément ce qui rend le passé informatif : si des éléments consécutifs étaient indépendants, conditionner sur les observations antérieures ne nous apprendrait rien sur la suivante. Nous n'avons pas non plus besoin de supposer que toutes les positions d'une séquence partagent la même loi marginale ; le dernier paragraphe d'un document ressemble généralement peu à sa phrase d'ouverture, et l'état d'un patient évolue au fil des soins vers le rétablissement ou l'aggravation.

<!--en:894ca335-->
Les tâches de prédiction sur des séquences prennent plusieurs formes distinctes. On peut vouloir attribuer une étiquette unique à toute une séquence (par exemple classer le sentiment d'une critique de film), générer une séquence à partir d'une entrée fixe (par exemple légender une image), ou transformer une séquence d'entrée en une séquence de sortie (par exemple traduire une phrase ou transcrire la parole). Avant d'aborder quelque cible supervisée que ce soit, il est toutefois instructif de modéliser la séquence elle-même en estimant sa probabilité conjointe $P(x_1, \ldots, x_T)$. L'estimation de cette loi ne requiert aucune étiquette externe, car chaque élément sert naturellement de cible aux éléments qui le précèdent. De plus, un modèle qui attribue des probabilités aux séquences peut à la fois générer de nouvelles séquences et classer des hypothèses concurrentes, par exemple pour retenir la plus plausible parmi deux transcriptions d'un même extrait audio.

<!--en:e481b0b6-->
## Modèles autorégressifs

<!--en:578125aa-->
Considérons une série numérique telle qu'un indice boursier ou un relevé horaire de température. Un prévisionniste qui doit décider de la conduite à tenir lors de la prochaine mesure s'intéresse avant tout à la loi conditionnelle de la valeur à venir sachant toutes les observations recueillies jusque-là :

<!--en:e8ba4994-->
Comme le préfixe $x_1, \ldots, x_{t-1}$ revient tout au long de ce chapitre, nous l'abrégeons en $x_{<t}$. Même lorsqu'il est difficile d'estimer l'intégralité de la loi conditionnelle, son espérance conditionnelle $\mathbb{E}[x_t \mid x_{<t}]$ en fournit déjà un résumé utile, que l'on peut tenter d'approcher par régression linéaire (:numref:`sec_linear_regression`). Tout modèle qui régresse un signal sur ses propres valeurs passées est appelé *modèle autorégressif*, puisque tant les caractéristiques que la cible proviennent de la même série.

<!--en:63696e68-->
Une difficulté immédiate surgit toutefois : le nombre d'entrées de conditionnement dans $x_{<t}$ croît avec $t$, ce qui signifie que chaque pas de temps présente un nombre différent de caractéristiques et ne peut pas être injecté directement dans un modèle à entrée de taille fixe. Deux grandes stratégies résolvent cette incompatibilité en comprimant l'historique en une représentation de taille fixe (:numref:`fig_ar-vs-latent`). Toutes deux demeurent autorégressives et ne diffèrent que par la part du passé qu'elles conservent.

<!--en:2b317836-->
### Fenêtres fixes

<!--en:fb800885-->
La première stratégie ne conditionne que sur les $m$ observations les plus récentes, $x_{t-m}, \ldots, x_{t-1}$, et écarte tout l'historique antérieur. Pour tout $t > m$, chaque exemple d'entraînement comporte exactement $m$ caractéristiques, de sorte que n'importe quelle architecture à entrée fixe, linéaire ou profonde, s'applique directement. C'est la forme classique de l'autorégression, où $m$ est appelé *longueur de fenêtre*. Les fenêtres fixes sont simples à implémenter et faciles à paralléliser sur les pas de temps, car chaque prédiction ne dépend que de sa propre tranche locale de la série. Leur inconvénient est un horizon rigide : tout ce qui remonte à plus de $m$ pas dans le passé est totalement invisible pour le modèle.

<!--en:0be973ac-->
### Résumés latents

<!--en:632e477a-->
La seconde stratégie maintient un résumé cumulatif de taille fixe $\mathbf{h}_t$ de toutes les observations $x_1, \ldots, x_t$, mis à jour récursivement à l'arrivée de chaque nouvelle valeur selon $\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$, et prédit l'élément suivant à partir de ce résumé via $\hat{x}_{t+1} = f(\mathbf{h}_t)$. Comme $\mathbf{h}_t$ n'est jamais observé directement, un tel modèle est appelé *modèle autorégressif latent*. Le vecteur d'état $\mathbf{h}_t$ occupe le même volume fixe de mémoire quelle que soit la longueur atteinte par la séquence, ce qui permet au modèle de résumer un historique arbitrairement long dans un espace borné. Les réseaux de neurones récurrents (:numref:`sec_rnn`) sont des modèles autorégressifs latents dotés d'une fonction de transition apprise $g$, tout comme les modèles à espace d'états du :numref:`chap_modern_rnn`. Déterminer ce que l'état caché doit retenir et comment le mettre à jour de manière fiable constitue la question centrale de conception de ces chapitres.

<!--en:3e444837-->
![Deux façons de fournir une entrée de taille fixe à un modèle séquentiel. (gauche) Une fenêtre fixe conditionne sur les $m$ dernières observations et écarte le reste. (droite) Un résumé latent transporte un état $\mathbf{h}_t$ qui résume tout le passé dans une taille fixe.](../img/mdl-rnn-ar-vs-latent.svg)

<!--en:56544633-->
### Des lois conditionnelles aux séquences

<!--en:b2ebf13c-->
Quelle que soit la représentation retenue, les lois conditionnelles à un pas déterminent entièrement un modèle probabiliste sur toute la séquence. D'après la *règle des probabilités composées*, toute loi conjointe se factorise en un produit de lois conditionnelles, une par pas de temps, chacune conditionnée sur tous les éléments précédents :

<!--en:da6c1542-->
Pour $t = 1$, le préfixe $x_{<1}$ est vide et le premier facteur se réduit à $P(x_1)$. Comme cette identité est exacte pour toute loi conjointe sur des séquences, modéliser l'élément suivant équivaut mathématiquement à modéliser la séquence entière. Pour une expression de trois mots, par exemple,

<!--en:db4e2c4c-->
de sorte que si un modèle attribue les probabilités $0.05$, $0.01$ et $0.2$ à ces trois facteurs, la phrase reçoit une probabilité conjointe de $10^{-4}$. En pratique, nous évaluons le score d'une séquence en sommant les logarithmes de ses probabilités conditionnelles plutôt qu'en les multipliant directement, afin d'éviter tout soupassement numérique sur les longues séquences. Pour générer une nouvelle séquence, nous inversons le procédé : nous échantillonnons $x_1$, puis $x_2$ sachant $x_1$, et continuons ainsi en injectant chaque nouvelle valeur tirée dans la loi conditionnelle suivante.

<!--en:592d8204-->
Remarquons que l':eqref:`eq_chain_rule` repose sur un choix implicite d'ordre : nous avons factorisé la séquence de gauche à droite. En principe, n'importe quelle permutation des indices fournit une factorisation mathématiquement valide. Dans les domaines causaux, toutefois, le sens direct est généralement bien plus facile à modéliser, car prédire un effet à partir de ses causes tend à être plus simple que d'inverser le processus :cite:`Peters.Janzing.Scholkopf.2017`. Comme prévoir le futur à partir du passé correspond aussi à ce que nous recherchons en pratique, nous factorisons les séquences de gauche à droite dans tout ce chapitre.

<!--en:1a1472de-->
Lorsque les éléments de la séquence sont des jetons (tokens) discrets, chaque loi conditionnelle est un classifieur sur le vocabulaire, et l'estimation de $P(x_1, \ldots, x_T)$ porte le nom de *modélisation du langage* (:numref:`sec_language-model`). Dans le reste de cette section, nous conservons des valeurs continues afin de nous concentrer directement sur les mécanismes de la prédiction autorégressive.

<!--en:cd034ab6-->
## Modèles de Markov et stationnarité

<!--en:12aecfa3-->
L'emploi d'une fenêtre fixe suppose implicitement que les observations plus anciennes peuvent être ignorées sans dommage, tandis que l'ajustement d'un modèle unique sur l'ensemble des pas de temps suppose que la règle prédictive sous-jacente ne dérive pas au fil du temps. Ces deux hypothèses constituent des notions classiques en probabilités et en analyse des séries temporelles.

<!--en:435b801b-->
### La condition de Markov

<!--en:455884ce-->
Lorsque le conditionnement sur les $m$ pas les plus récents offre exactement le même pouvoir prédictif que le conditionnement sur tout l'historique, nous disons que la séquence vérifie une *condition de Markov* : le futur est conditionnellement indépendant du passé lointain sachant le passé récent. Lorsque $m = 1$, le processus est un modèle de Markov du *premier ordre* ; plus généralement, il s'agit d'un modèle de Markov d'ordre $m^{\textrm{th}}$. Sous la condition du premier ordre, chaque facteur dans l':eqref:`eq_chain_rule` ne dépend que de son prédécesseur immédiat, et la probabilité conjointe se simplifie en un produit sur les paires adjacentes :

<!--en:0faf688e-->
Les séquences réelles vérifient rarement une condition de Markov de façon exacte. En langue naturelle, allonger le contexte continue d'apporter de l'information utile, quoique avec des rendements décroissants à chaque jeton supplémentaire. Malgré cela, postuler une condition de Markov d'ordre $m^{\textrm{th}}$ répond souvent à une nécessité pratique, car cela maintient le modèle calculable et estimable à partir de données finies ; même les grands modèles de langage modernes opèrent sur une fenêtre de contexte bornée plutôt que sur un historique infini. Pour des séquences discrètes, le modèle de Markov le plus simple estime directement $P(x_t \mid x_{t-1})$ en comptant la fréquence à laquelle chaque successeur suit chaque contexte : c'est exactement le principe des modèles de langage à $n$-grammes que nous construisons à la :numref:`sec_language-model`.

<!--en:93449f23-->
### Stationnarité

<!--en:26549769-->
Ajuster un unique prédicteur sur tous les pas de temps repose sur une seconde hypothèse : la *dynamique* qui engendre chaque élément à partir de ses prédécesseurs ne change pas au cours du temps. Les processus dont la dynamique est invariante dans le temps sont dits *homogènes dans le temps*, ou, de façon moins stricte mais bien plus courante en apprentissage automatique, *stationnaires*. Les valeurs observées elles-mêmes peuvent fluctuer fortement ; ce qui demeure constant, c'est la loi conditionnelle $P(x_t \mid x_{t-m}, \ldots, x_{t-1})$. Point essentiel, une règle de transition fixe n'oblige nullement les éléments à être identiquement distribués : la fin d'un document se comporte toujours différemment de son début parce que la même règle est évaluée sur un contexte différent. C'est la stationnarité qui justifie de regrouper des exemples issus de différents endroits d'une même séquence, ou de nombreuses séquences, en faisant glisser une fenêtre le long de la série pour constituer un jeu d'entraînement commun.

<!--en:53e956e5-->
## Prévision d'une sinusoïde bruitée

<!--en:b18f8a64-->
Pour observer ces concepts à l'œuvre dans un cadre où nous connaissons la vérité terrain exacte, ajustons un modèle autorégressif simple sur des données synthétiques et comparons la prévision à un pas aux déploiements à plusieurs pas.

<!--en:b283db49-->
### Données et modèle

<!--en:0bd5863f-->
Nous générons une série de $T = 1000$ pas de temps issue d'une sinusoïde bruitée, $x_t = \sin(0.01\, t) + \epsilon_t$, où le bruit additif $\epsilon_t \sim \mathcal{N}(0, 0.2^2)$ est tiré indépendamment à chaque pas. À cette fréquence, une période complète couvre $2\pi / 0.01 \approx 628$ pas.

<!--en:78791433-->
L'instanciation de `Data` et le tracé de `data.x` en fonction de `data.time` font apparaître environ une période et demie de cette oscillation bruitée.

<!--en:48f794ca-->
Pour transformer cette série en exemples d'entraînement supervisé, nous appliquons la stratégie à fenêtre fixe de longueur $m$ : chaque exemple associe le vecteur de caractéristiques $(x_{t-m}, \ldots, x_{t-1})$ à l'étiquette cible $y = x_t$. On obtient ainsi $T - m$ exemples au total, puisque les $m$ premiers éléments manquent d'un historique suffisant et sont simplement écartés (le remplissage par des zéros constitue une variante courante). La méthode `lag_features` construit d'un seul bloc toute la matrice de caractéristiques, à raison d'une colonne par décalage, et le chargeur de données réserve les 600 premiers exemples, soit un peu moins d'une période complète de la sinusoïde, à l'entraînement. La :numref:`fig_lag-matrix` présente le tableau obtenu pour nos paramètres $m = 4$ et $T = 1000$.

<!--en:536cd0d5-->
![Caractéristiques décalées et étiquettes pour $m = 4$ et $T = 1000$. La ligne $i$ associe les quatre valeurs $(x_i, \ldots, x_{i+3})$ à l'étiquette $x_{i+4}$, de sorte que les 996 lignes s'achèvent à $x_{1000}$. Les 600 premières lignes servent à l'entraînement et les 396 restantes à la validation.](../img/mdl-rnn-lag-matrix.svg)

<!--en:9540c9ec-->
Comme prédicteur, nous utilisons une régression linéaire ordinaire sur les $m = 4$ caractéristiques décalées, soit peu ou prou le modèle autorégressif le plus simple que l'on puisse concevoir.

<!--en:34723083-->
### Prédiction à un pas

<!--en:6ce4ef32-->
Commençons par le cas facile : prédire $\hat{x}_t$ à partir des $m$ valeurs précédentes *observées* à chaque pas de temps $t > m$.

<!--en:2049d6a6-->
Nous superposons les prédictions à un pas `onestep_preds` aux cibles réelles `labels` sur l'ensemble des $T - m = 996$ pas de temps.

<!--en:69295ffa-->
Les prédictions à un pas suivent fidèlement l'onde sous-jacente, y compris au-delà du pas 600 où le modèle est évalué sur des données extérieures à son jeu d'entraînement.

<!--en:679aecbc-->
### Déploiement à plusieurs pas

<!--en:4e234952-->
Prévoir plusieurs pas dans le futur est nettement plus délicat. Supposons que les observations s'arrêtent au pas de temps $t$ et que nous souhaitions prévoir $\hat{x}_{t+5}$. Nous ne pouvons pas évaluer directement le prédicteur à un pas, car $x_{t+1}, \ldots, x_{t+4}$ n'ont pas été observés. À la place, nous réinjectons les propres prédictions du modèle comme s'il s'agissait de véritables observations, en avançant d'un pas de temps à la fois :

<!--en:f16e4a8a-->
À partir du cinquième pas, le modèle ne s'appuie plus que sur ses propres prédictions antérieures. Nous appelons $\hat{x}_{t+k}$ une *prédiction à $k$ pas*, et l'enchaînement itératif de prédictions à un pas un *déploiement*. Le code ci-dessous déploie le modèle linéaire à partir de $t = 604$, dernière valeur utilisée par le jeu d'entraînement, jusqu'à la fin de la série.

<!--en:4b2d52cc-->
Sous JAX, une boucle sur les pas de temps s'exprime par un `jax.lax.scan` : il propage la fenêtre d'un pas au suivant et empile les prédictions.

<!--en:bcdfab8c-->
Le déploiement échoue complètement à suivre l'oscillation : partant au voisinage du niveau de la dernière fenêtre observée, il dérive progressivement vers une constante tandis que la véritable onde continue de monter et de descendre. Comment un modèle doté d'une erreur à un pas aussi faible peut-il s'effondrer à ce point ? L'examen des poids appris en livre immédiatement l'explication.

<!--en:2f3d04a5-->
Les quatre poids se situent tous au voisinage de $1/4$, ce qui signifie que le modèle a simplement appris à prédire l'observation suivante par la moyenne des quatre précédentes. Pour une prédiction à un pas, cette stratégie est judicieuse : la sinusoïde varie d'au plus $0.01$ par pas, tandis que le bruit additif présente un écart-type de $0.2$. Moyenner quatre mesures bruitées divise la variance du bruit par quatre (de $0.04$ à $0.01$), alors qu'un retard d'un ou deux pas sur une courbe à variation lente n'introduit qu'un biais négligeable. En revanche, lorsqu'on lui réinjecte ses propres sorties, une moyenne mobile ne peut que perpétuer son niveau courant ; et comme la somme des poids est légèrement inférieure à un, ce niveau décroît lentement vers le point fixe du déploiement $b / (1 - \sum_i w_i)$, où $b$ est le biais (quotient de deux petits nombres, de sorte que l'asymptote exacte varie d'une exécution à l'autre). Le modèle n'a jamais appris la courbure de la sinusoïde parce que l'objectif à un pas ne récompensait pratiquement pas cet apprentissage, et sur de longs horizons cette omission domine l'erreur. Soulignons que la linéarité elle-même n'est pas en cause. En l'absence de bruit, une sinusoïde vérifie exactement la récurrence du second ordre $x_t = 2\cos(0.01)\, x_{t-1} - x_{t-2}$, si bien que deux seuls décalages affectés de poids proches de $2$ et $-1$ reproduiraient indéfiniment l'oscillation. En présence de bruit, toutefois, ces poids multiplieraient par cinq la variance du bruit ; la minimisation de l'erreur quadratique à un pas pousse donc l'ajustement vers le moyennage (exercice :exref:`ex_sequence-window-length`).

<!--en:085ddbf8-->
### Croissance de l'erreur avec l'horizon

<!--en:405b0864-->
Pour mesurer la vitesse à laquelle la prévision se dégrade lorsque l'horizon $k$ s'allonge, nous calculons simultanément les prédictions à $k$ pas à partir de chaque position valide de la série. La fonction auxiliaire `k_step_pred` tient à jour une liste de colonnes, à raison d'un élément par indice de départ : elle commence par les $m$ décalages observés, puis ajoute chaque salve de prédictions calculée à partir des $m$ colonnes les plus récentes, renvoyant une liste dont l'élément de rang $(j-1)^{\textrm{th}}$ contient les prévisions à $j$ pas.

<!--en:abe2f551-->
À l'aide de `k_step_pred`, nous déployons le modèle entraîné jusqu'à un horizon de $k = 64$ pas à partir de chaque fenêtre initiale valide de `data.x`.

<!--en:f731a3f8-->
Traçons maintenant les courbes de prévision obtenues aux horizons $k \in \{1, 4, 16, 64\}$ à partir de `preds` afin d'observer comment les erreurs s'accumulent avec la longueur de l'horizon.

<!--en:a76ee624-->
Les prévisions à 1 pas et à 4 pas épousent étroitement la série, tandis que la prévision à 16 pas accuse un retard net et que la prévision à 64 pas ressemble à une copie de l'onde décalée d'environ 64 pas et visiblement amortie en amplitude (le degré d'atténuation dépendant de l'écart entre la somme des poids et un). Nous pouvons quantifier cette dégradation au moyen de l'erreur quadratique moyenne par rapport aux valeurs observées, en prenant pour référence la variance de la série, c'est-à-dire l'erreur d'une prévision constante triviale égale à la moyenne.

<!--en:53c3df48-->
À l'horizon d'un pas, l'erreur quadratique moyenne avoisine $0.05$ : la variance irréductible du bruit $0.2^2 = 0.04$ augmentée de la variance résiduelle $0.01$ d'une moyenne de quatre observations. La croissance ultérieure avec $k$ s'explique presque intégralement par le retard de phase. Comme une prévision à $k$ pas reproduit approximativement le niveau qu'avait la série $k$ pas plus tôt, son erreur supplémentaire correspond au déplacement de la sinusoïde sur $k$ pas. En moyenne sur la phase $a$ de l'onde, cet écart quadratique vaut

<!--en:7fbc9091-->
ce qui donne $0.001$ pour $k = 4$, $0.013$ pour $k = 16$ et $0.20$ pour $k = 64$. En y ajoutant le plancher de référence de $0.05$, on obtient des erreurs prédites d'environ $0.05$, $0.05$, $0.065$ et $0.25$, en excellent accord avec nos mesures. À un horizon de 64 pas, l'erreur atteint quatre à six fois l'erreur à un pas et représente déjà près de la moitié de la variance totale de la série.

<!--en:77e3794b-->
Relevons une nuance importante : aucune part de cette erreur ne provient d'un emballement cumulatif. Comme le modèle par moyenne amortit tout ce qu'on lui réinjecte, son déploiement décroît régulièrement vers une constante au lieu de diverger ; la prévision à $k$ pas manque sa cible parce que la véritable onde a poursuivi sa course, et non parce que de petites erreurs se sont amplifiées exponentiellement. Plus généralement, un modèle entraîné strictement sur un objectif à un pas n'apprend que ce qui est utile à un pas d'horizon. Lorsqu'on le déploie sur de nombreux pas, ses performances dépendent de sa capacité à saisir la véritable dynamique sous-jacente, et une faible perte à un pas ne garantit nullement que cette dynamique ait été apprise.

<!--en:519dd121-->
Les déploiements à plusieurs pas sont également exposés à un second mode de défaillance, plus célèbre, que ce modèle linéaire amorti ne manifeste pas : comme chaque erreur de prédiction s'intègre à l'entrée de tous les pas suivants, un modèle qui amplifie les perturbations au lieu de les amortir peut s'écarter progressivement de la distribution des données. En modélisation du langage, quelques jetons malencontreusement échantillonnés suffisent à entraîner un générateur vers des tournures artificielles sans équivalent dans les données d'entraînement, le faisant dévier du sujet ou s'enfermer dans des boucles répétitives ; les simulateurs physiques appris perdent leur stabilité sur de longues trajectoires pour des raisons très similaires. Deux grandes familles de stratégies atténuent ce décalage. Pendant l'entraînement, on peut exposer le modèle à ses propres prédictions en parallèle des historiques réels afin que les préfixes imparfaits ne soient plus hors distribution. Au moment de l'inférence, la règle de décodage qui convertit chaque loi prédite en sortie concrète peut être conçue pour écarter les choix de faible probabilité susceptibles de faire dérailler un déploiement, sujet auquel nous reviendrons pour le texte à la :numref:`sec_decoding`. Auparavant, il nous faut toutefois convertir le texte brut en une représentation exploitable par les modèles séquentiels.

<!--en:30ac03ff-->
## Résumé

<!--en:042a4f01-->
Les modèles autorégressifs ramènent la modélisation de séquences à une prédiction supervisée en estimant chaque élément à partir de ses prédécesseurs, à l'aide soit d'une fenêtre fixe des $m$ observations les plus récentes (principe des $n$-grammes), soit d'un état latent de taille bornée résumant l'intégralité du passé (principe des réseaux récurrents). D'après la règle des probabilités composées, le produit des lois conditionnelles à un pas fournit un modèle probabiliste complet de la séquence, capable aussi bien d'évaluer que de générer des séquences. L'ajustement d'un modèle unique sur tous les pas de temps repose sur la stationnarité, c'est-à-dire l'hypothèse selon laquelle la règle conditionnelle qui engendre chaque élément à partir de son historique n'évolue pas au cours du temps. Enfin, une bonne exactitude à un pas ne garantit pas de bonnes prévisions à plusieurs pas, car l'entraînement à un pas ne récompense que des caractéristiques de courte portée : sur notre sinusoïde bruitée, un modèle linéaire par moyenne approche le plancher de bruit à un pas mais subit une erreur quatre à six fois supérieure à un horizon de 64 pas, avant même de tenir compte de la dérive cumulative qui affecte les modèles dont les erreurs s'amplifient au fil du déploiement.

<!--en:2294243a-->
## Exercices

<!--en:e17a120d-->
1. [code] **Longueur de fenêtre.** `Data` fournit `m=4` caractéristiques décalées et `d2l.LinearRegression` s'y ajuste.
    1. Augmentez `m` et relancez l'entraînement. Combien d'observations passées faut-il avant que l'erreur de validation cesse de s'améliorer ?
    1. Supprimez le terme de bruit dans `Data` et ajustez le modèle pour `m=2`. Comparez les deux poids obtenus à $2\cos(0.01)$ et $-1$, puis déployez le modèle. Rétablissez ensuite le bruit avec des écarts-types compris entre $0.001$ et $0.2$. À partir de quel niveau de bruit les poids abandonnent-ils la courbure au profit du moyennage ?
   :exlabel:`ex_sequence-window-length`

<!--en:c233aa95-->
1. [code] **Modèle autorégressif non linéaire.** Remplacez `d2l.LinearRegression` par un petit MLP prenant les quatre mêmes caractéristiques décalées et réentraînez-le, éventuellement sur davantage d'époques. Comment évoluent les prédictions à un pas et à plusieurs pas ?

<!--en:738ab061-->
1. [code] **Croissance de l'erreur avec l'horizon.** Pour chaque $k$, le dernier élément de la liste renvoyée par `k_step_pred(model, data.x, data.m, k)` contient les prédictions à $k$ pas associées à `data.x[data.m+k-1:]`.
    1. Pour $k \in \{1, 2, 4, \ldots, 256\}$, tracez l'erreur quadratique moyenne à $k$ pas en fonction de $k$ sur un axe logarithmique. Où la courbe s'infléchit-elle vers le haut, et comment ce coude est-il lié à l'amortissement des prévisions à 16 pas et à 64 pas ?
    1. Trouvez le plus petit entier $k$ pour lequel l'erreur quadratique moyenne à $k$ pas dépasse la variance de la série. Qu'apporte une prévision au-delà de cet horizon par rapport à la prévision constante ?

<!--en:67a27f26-->
1. [code] **Décalages dilatés et moyennés.** ● Conservez quatre caractéristiques pour `d2l.LinearRegression`, mais faites-les remonter plus loin dans le passé : d'une part avec les décalages $x_{t-1}, x_{t-2}, x_{t-4}, x_{t-8}$, et d'autre part avec les quatre moyennes par blocs $\frac{1}{4}\sum_{i=0}^{3} x_{t-4j+i}$ pour $j = 1, \ldots, 4$. Comparez leurs erreurs de validation à celles obtenues pour $m = 4$ et $m = 16$. Quelle construction est bénéfique, et pourquoi ?

<!--en:49cb9c6e-->
1. [code] **Changement de régime.** ● Remplacez la sinusoïde unique de `Data` par une série qui alterne entre $\sin(0.01\,t)$ et $\sin(0.05\,t)$ tous les 200 pas de temps, tout en conservant le bruit additif. Les deux régimes figurent alors aussi bien parmi les exemples d'entraînement que parmi ceux de validation. Cette série à commutation enfreint l'hypothèse de stationnarité de la :numref:`subsec_stationarity`. Un unique modèle linéaire avec $m = 4$ parvient-il néanmoins à ajuster les deux régimes, et pourquoi ? Indiquez séparément l'erreur d'entraînement et de validation sur chaque régime et repérez les positions le long de la série où l'ajustement est le moins bon.

<!--en:c2442f26-->
[Discussions](https://d2l.discourse.group/t/113)

<!--en:5e820f28-->
[Discussions](https://d2l.discourse.group/t/114)

<!--en:215d9bd1-->
[Discussions](https://d2l.discourse.group/t/1048)

<!--en:5fe44a9a-->
[Discussions](https://d2l.discourse.group/t/18010)

<!--en:3b45919c-->
Travailler avec des séquences<br>**autorégression · fenêtres fixes face à l'état latent · probabilités composées · modèles de Markov · stationnarité · erreur de déploiement multi-pas**

<!--en:e638d5a8-->
::: {.slide title="Pourquoi les données séquentielles rompent l'hypothèse i.i.d."}

<!--en:687ed302-->
[Motivation et modèle mental central]{.kicker}

<!--en:98feba81-->
- **Longueur variable et ordre temporel strict :** un document, un signal de parole ou un flux de constantes vitales possède une longueur $T$ variable d'un exemple à l'autre, et permuter l'ordre (*« Thank you for your »* $\to$ *« your thank for you »*) en détruit le sens.

<!--en:bdd78ab7-->
- **Dépendance statistique interne :** si des trajectoires distinctes peuvent être tirées indépendamment, les éléments consécutifs $x_t$ *au sein* d'une séquence dépendent fortement de leur préfixe $x_{<t} = (x_1, \ldots, x_{t-1})$.

<!--en:d1c851ad-->
- **L'écart de prévision à plusieurs pas :** sur $x_t = \sin(0.01t) + \epsilon_t$, un modèle linéaire sur 4 valeurs passées atteint une EQM à 1 pas quasi optimale ($\approx 0.05$), mais échoue lorsqu'il est déployé à un horizon de 64 pas (EQM $\approx 0.25$).

<!--en:c7598575-->
::: {.slide title="Taxonomie des problèmes d'apprentissage sur séquences"}

<!--en:b245e065-->
[Formulation du problème]{.kicker}

<!--en:830718db-->
- **Applications supervisées sur séquences :** les tâches peuvent projeter une séquence de longueur variable vers une unique catégorie (**séquence vers étiquette**), développer une entrée fixe en séquence (**entrée fixe vers séquence**) ou effectuer la transduction d'une séquence d'entrée $\mathbf{x}_{1:T}$ en une séquence cible non alignée $\mathbf{y}_{1:T'}$ (**séquence à séquence**).

<!--en:332639bb-->
- **Estimation de densité non supervisée :** modéliser la probabilité conjointe $P(x_1, \ldots, x_T)$ ne requiert **aucune étiquette externe**, car chaque élément $x_t$ sert de cible supervisée à son propre préfixe $x_{<t}$.

<!--en:788e499d-->
- **Double utilité :** une loi conjointe sur les séquences permet à la fois le classement d'hypothèses par vraisemblance (p. ex. réévaluation en reconnaissance vocale) et la génération ancestrale.

<!--en:710ee506-->
::: {.slide title="Prévision autorégressive et préfixes croissants"}

<!--en:2a007293-->
[Modèles autorégressifs]{.kicker}

<!--en:950f935f-->
- **Pourquoi « autorégressif » :** les caractéristiques de conditionnement $x_{<t}$ et la cible de régression $x_t$ proviennent *exactement de la même* série sous-jacente.

<!--en:6de9991f-->
- **L'obstacle de la dimension variable :** à $t = 2$, $x_{<2}$ compte 1 caractéristique ; à $t = 500$, $x_{<500}$ en compte 499. Les prédicteurs à entrée fixe exigent une dimension de caractéristiques constante.

<!--en:aabfae73-->
- **Deux stratégies de compression :** soit **tronquer** $x_{<t}$ à une fenêtre fixe de $m$ pas récents, soit mettre à jour un **état latent récursif** $\mathbf{h}_{t-1}$.

<!--en:db51337e-->
::: {.slide title="Fenêtres fixes face à l'état autorégressif latent"}

<!--en:8b8c5735-->
[Deux stratégies de compression]{.kicker}

<!--en:4857d85a-->
Ces deux stratégies ramènent la prévision séquentielle à une prédiction à entrée fixe, mais diffèrent par la façon dont elles bornent la mémoire :

<!--en:3da4c77d-->
- **Stratégie 1 – Fenêtre fixe de $m$ pas :** conditionner strictement sur les $m$ observations les plus récentes $(x_{t-m}, \ldots, x_{t-1})$ et écarter $x_{\le t-m-1}$ :
  $$\hat{x}_t = f(x_{t-m}, \ldots, x_{t-1})$$
  Simple et parallélisable sur tous les pas $t$, mais impose un **horizon mémoire rigide** de $m$ pas (fondement des modèles à $n$-grammes).

<!--en:d0dbbf59-->
- **Stratégie 2 – Résumé autorégressif latent :** maintenir un vecteur de dimension fixe $\mathbf{h}_t \in \mathbb{R}^h$ mis à jour récursivement à chaque pas :
  $$\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$$
  Les prédictions lisent $\hat{x}_{t+1} = f(\mathbf{h}_t)$, résumant des historiques arbitrairement longs en espace $O(1)$ (fondement des RNN et des modèles à espace d'états).

<!--en:bf490b9c-->
::: {.slide title="La règle des probabilités composées factorise la loi conjointe"}

<!--en:bbdb2912-->
[Fondement probabiliste]{.kicker}

<!--en:fe68b496-->
- **Équivalence exacte :** modéliser les lois conditionnelles à un pas $P(x_t \mid x_{<t})$ détermine complètement la probabilité conjointe sur toute la séquence.

<!--en:3e497fd3-->
- **Évaluation en domaine logarithmique :** multiplier des centaines de probabilités dans $(0, 1)$ provoque un soupassement en `float32` vers $0.0$ ; on somme plutôt les log-probabilités $\sum_{t=1}^T \log P(x_t \mid x_{<t})$.

<!--en:b64a6cf9-->
- **Ordre causal de gauche à droite :** factoriser dans le sens chronologique épouse la causalité physique et permet l'échantillonnage ancestral pas à pas.

<!--en:a3ae875f-->
::: {.slide title="Condition de Markov : horizons de mémoire bornés"}

<!--en:1964c03e-->
[Hypothèses statistiques]{.kicker}

<!--en:e4ff6f51-->
- **Condition de Markov d'ordre $m^\textrm{th}$ :** le futur $x_t$ est conditionnellement indépendant du passé lointain $x_{\le t-m-1}$ sachant les $m$ observations les plus récentes.

<!--en:9d2ab183-->
- **Cas du premier ordre ($m = 1$) :** chaque élément ne dépend que de son prédécesseur immédiat, $P(x_{1:T}) = P(x_1)\prod_{t=2}^T P(x_t \mid x_{t-1})$.

<!--en:feea4588-->
- **Approximation et calculabilité :** la langue naturelle n'est jamais véritablement markovienne, mais des fenêtres bornées rendent calculables les tables de comptage et les modèles à contexte fini.

<!--en:ab249fe0-->
::: {.slide title="Stationnarité : dynamique de transition homogène dans le temps"}

<!--en:1964c03e-2-->
[Hypothèses statistiques]{.kicker}

<!--en:051b6129-->
- **Loi conditionnelle invariante dans le temps :** ajuster un *unique* prédicteur partagé $f$ sur tous les pas $t \in \{m+1, \ldots, T\}$ suppose que la loi de transition $P(x_t \mid x_{t-m:t-1})$ ne dérive pas avec $t$.

<!--en:66ff44fe-->
- **Dynamique stationnaire et valeurs évolutives :** une règle de transition fixe n'oblige *pas* la loi marginale $P(x_t)$ à rester constante ; le dernier paragraphe d'un roman diffère de sa première phrase parce que la même règle est évaluée sur un contexte différent.

<!--en:9b988ba7-->
- **Regroupement des fenêtres glissantes :** la stationnarité justifie l'extraction de $T - m$ paires d'entraînement à partir d'une seule trajectoire de longueur $T$.

<!--en:f6b56d59-->
::: {.slide title="Banc d'essai synthétique : une sinusoïde bruitée"}

<!--en:49abe507-->
[Expérience contrôlée avec vérité terrain]{.kicker}

<!--en:fea9fcac-->
Pour tester l'autorégression à fenêtre fixe lorsque la dynamique exacte est connue analytiquement, on génère $T = 1000$ pas d'une sinusoïde bruitée de période $2\pi / 0.01 \approx 628$ pas :

<!--en:4a2054ca-->
- **Processus générateur des données :**
  $$x_t = \sin(0.01\,t) + \epsilon_t, \qquad \epsilon_t \stackrel{\textrm{i.i.d.}}{\sim} \mathcal{N}(0, 0.2^2)$$

<!--en:a840cb28-->
- **Échelle signal sur bruit :** l'onde sans bruit varie d'au plus $0.01$ par pas ($|\cos(0.01t)| \cdot 0.01 \le 0.01$), tandis que le bruit blanc additif a un écart-type $\sigma = 0.2$ ($20\times$ supérieur à l'incrément du signal sur un pas) et une variance irréductible $\sigma^2 = 0.04$.

<!--en:7594587e-->
- **Découpage entraînement/validation :** les `num_train = 600` premières fenêtres (~1 période complète) forment le jeu d'entraînement ; les fenêtres restantes évaluent la prévision hors échantillon.

<!--en:052fda9f-->
::: {.slide title="Transformer une série temporelle en fenêtres glissantes"}

<!--en:f04c6d25-->
[Construction supervisée des caractéristiques]{.kicker}

<!--en:da2c398e-->
- **Empilement vectorisé des décalages :** extraire quatre vues décalées de `self.x` construit la matrice de caractéristiques de taille $(T - m) \times m = 996 \times 4$ associée à la colonne cible $\mathbf{y} \in \mathbb{R}^{996 \times 1}$.

<!--en:3aad966d-->
- **Découpage chronologique :** les lignes $1\text{--}600$ ($t = 5\text{--}604$) entraînent le modèle ; les lignes $601\text{--}996$ ($t = 605\text{--}1000$) évaluent la prévision hors échantillon.

<!--en:b9f0c7f3-->
::: {.slide title="Entraîner un modèle autorégressif linéaire sur quatre décalages"}

<!--en:2a3892d1-->
[Modèle et protocole d'évaluation à un pas]{.kicker}

<!--en:523c29c2-->
On ajuste un modèle de régression linéaire ordinaire $\hat{x}_t = w_1 x_{t-4} + w_2 x_{t-3} + w_3 x_{t-2} + w_4 x_{t-1} + b$ en minimisant l'erreur quadratique moyenne à 1 pas sur 5 époques de SGD par mini-lots ($\eta = 0.01$, taille du lot $16$) :

<!--en:3a05e635-->
**Protocole d'évaluation à un pas :** dans `onestep_preds = model(features)`, chaque prédiction $\hat{x}_t$, même dans la zone de validation $t > 604$, est conditionnée sur les quatre valeurs **réellement observées** $(x_{t-4}, x_{t-3}, x_{t-2}, x_{t-1})$ du jeu de données.

<!--en:91b01761-->
::: {.slide title="Les prévisions à un pas suivent la vérité terrain"}

<!--en:2677fb3c-->
[Résultats à un pas]{.kicker}

<!--en:39032e4e-->
Conditionné à chaque pas sur les quatre véritables mesures précédentes, le modèle linéaire suit fidèlement la sinusoïde sous-jacente tant sur l'entraînement que sur la validation :

<!--en:a8a43f4c-->
- **Débruitage à 1 pas quasi optimal :** sur toute la trajectoire $t \in [5, 1000]$, les prédictions à 1 pas (courbe tiretée magenta) lissent les fluctuations gaussiennes d'écart-type $\sigma = 0.2$ et suivent la phase exacte de l'onde.

<!--en:f92da609-->
- **Généralisation au-delà de $t = 604$ :** la dynamique de transition de la sinusoïde étant stationnaire, la règle linéaire ajustée sur les 600 premiers pas se transfère directement aux pas $605\text{--}1000$ tant que des fenêtres de vérité terrain sont fournies.

<!--en:77ea5e75-->
::: {.slide title="Déploiement à plusieurs pas : réinjecter les prédictions"}

<!--en:07de0500-->
[Mécanisme du déploiement autorégressif]{.kicker}

<!--en:220bbe27-->
Lorsque les observations réelles s'arrêtent à $t = 604$, prévoir $\hat{x}_{605}, \ldots, \hat{x}_{1000}$ exige un **déploiement** autorégressif qui substitue chaque valeur prédite $\hat{x}_{t+k}$ dans la fenêtre d'entrée pour tous les pas ultérieurs :

<!--en:af5894b8-->
- **Horizon autoconditionné :** dès le pas $t + m + 1$ ($k = 5$ pour $m = 4$), il ne reste plus zéro observation réelle dans la fenêtre ; le modèle fonctionne exclusivement sur ses propres sorties.

<!--en:2bcd2a8d-->
::: {.slide title="Échec catastrophique du déploiement au-delà du pas 604"}

<!--en:075d484e-->
[Résultats du déploiement à plusieurs pas]{.kicker}

<!--en:9fbe045a-->
Malgré sa faible erreur de validation à 1 pas, le déploiement de ce même modèle linéaire à partir de $t = 604$ sans nouvelles observations échoue totalement à reproduire la sinusoïde :

<!--en:0651c91c-->
- **Absence d'oscillation :** partant du niveau de la dernière fenêtre observée $(x_{601}, x_{602}, x_{603}, x_{604})$, la courbe déployée (magenta) ne s'infléchit jamais à la hausse ni à la baisse avec l'onde.

<!--en:cef9d610-->
- **Décroissance exponentielle lente vers un point fixe :** au lieu d'osciller avec une période de $628$, la trajectoire s'aplatit immédiatement et dérive de façon monotone vers une asymptote constante pendant que la série réelle accomplit une demi-période supplémentaire.

<!--en:c02ec21d-->
::: {.slide title="Pourquoi l'EQM à un pas apprend une moyenne mobile"}

<!--en:af04a726-->
[Diagnostic statistique de l'échec]{.kicker}

<!--en:dccbba4f-->
- **L'EQM à 1 pas récompense le lissage du bruit :** des poids $w_i \approx 0.25$ divisent par quatre la variance du bruit blanc ($\sigma^2/4 = 0.01$) au prix d'un biais de phase à 1 pas négligeable ($\sim 10^{-4}$).

<!--en:4781faeb-->
- **Pourquoi l'EQM à 1 pas rejette l'oscillateur exact :** la récurrence exacte sans bruit $x_t = 2\cos(0.01)x_{t-1} - x_{t-2}$ amplifie la variance du bruit d'un facteur $5\times$ ($5\sigma^2 = 0.20$).

<!--en:552b06d7-->
- **Effondrement du déploiement sur un point fixe :** alimentée par ses propres sorties, une moyenne mobile ne peut pas osciller et décroît vers $x^* = b / (1 - \sum w_i)$.

<!--en:193ff8de-->
::: {.slide title="Déploiement vectorisé à k pas depuis tous les points de départ"}

<!--en:2e30c887-->
[Mesurer la dégradation selon l'horizon]{.kicker}

<!--en:b7c339bf-->
Pour mesurer la qualité de prévision en fonction de l'horizon $k \in \{1, 4, 16, 64\}$, `k_step_pred` déploie le modèle sur $k$ pas simultanément depuis chaque indice de départ valide de la série :

<!--en:618dd095-->
- **Retard de phase et amortissement d'amplitude :** pour $k = 1$ et $k = 4$, les prévisions épousent l'onde ; dès $k = 16$ et $k = 64$, la prévision devient une copie nettement amortie de la série retardée d'environ $\approx k$ pas de temps.

<!--en:5197faa4-->
::: {.slide title="Croissance analytique de l'erreur de déphasage avec l'horizon k"}

<!--en:a6dd649e-->
[Analyse quantitative selon l'horizon]{.kicker}

<!--en:735308f8-->
Comme la moyenne mobile à 4 décalages prédit approximativement le niveau de la série $k$ pas plus tôt ($\hat{x}_{t+k} \approx \sin(0.01\,t)$), son EQM à $k$ pas est égale au plancher de bruit de référence à 1 pas ($0.05$) augmenté de la distance quadratique moyenne parcourue par la sinusoïde en $k$ pas :

<!--en:9f022884-->
**Deux modes distincts de défaillance en déploiement :**

<!--en:039a7e74-->
1. **Désalignement de l'objectif à court horizon (observé ici) :** le modèle par moyenne *amortit* les perturbations ($\sum w_i < 1$), de sorte que les erreurs n'explosent pas ; simplement, l'entraînement à 1 pas n'a jamais récompensé l'apprentissage de la courbure requise à $k = 64$.

<!--en:8d6e4f7c-->
2. **Dérive cumulative en déploiement (biais d'exposition) :** dans les modèles qui *amplifient* les perturbations (tels que les générateurs de texte autorégressifs ou les simulateurs physiques), l'erreur de prédiction commise à chaque pas décale la distribution d'entrée au pas $t+1$, provoquant une accumulation rapide des erreurs sur les longs déploiements.

<!--en:823b1d97-->
::: {.slide title="Vérification des acquis : autorégression et dynamique de déploiement"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:e2b5af37-->
Effectuer ces trois calculs pour vérifier la maîtrise de la factorisation autorégressive et du comportement en déploiement :

<!--en:e3b85cfc-->
1. **Règle des probabilités composées face à Markov :** écrire la factorisation exacte à 4 pas de $P(x_1, x_2, x_3, x_4)$ sous (a) la règle générale des probabilités composées et (b) un modèle de Markov d'ordre $2^\textrm{nd}$ ($m = 2$). Quel facteur change ?

<!--en:5d5545be-->
2. **Limite exacte du déploiement d'une moyenne mobile :** soit un modèle linéaire à 4 décalages de poids exacts $w_1 = w_2 = w_3 = w_4 = 1/4$ et de biais $b = 0$, dont les 4 dernières valeurs observées sont $(0.2, 0.4, 0.6, 0.8)$. Quelle est la prédiction à 1 pas $\hat{x}_{t+1}$, et vers quelle constante exacte converge le déploiement infini ?

<!--en:b0efc6ac-->
3. **Compromis entre bruit et courbure :** si l'on ramène l'écart-type du bruit de $\sigma = 0.2$ à $\sigma = 0$ et que l'on ajuste $m = 2$ décalages, quels poids $(w_1, w_2)$ sur $(x_{t-2}, x_{t-1})$ la régression linéaire apprendra-t-elle, et comment se comportera son déploiement sur 400 pas ?

<!--en:557b98b6-->
**Réponses :**

<!--en:fbcd49f1-->
1. **(a)** $P(x_1)\,P(x_2 \mid x_1)\,P(x_3 \mid x_1, x_2)\,P(x_4 \mid x_1, x_2, x_3)$. **(b)** Seul le quatrième facteur change, perdant $x_1$ pour devenir $P(x_4 \mid x_2, x_3)$.

<!--en:4a1b7476-->
2. **$\hat{x}_{t+1} = 0.5$** (inversant aussitôt la tendance haussière). Comme $x_{t-3} + 2x_{t-2} + 3x_{t-1} + 4\hat{x}_t$ est un invariant conservé sous $\hat{x}_t = \frac{1}{4}\sum_{i=1}^4 x_{t-i}$, le déploiement converge vers $(1(0.2) + 2(0.4) + 3(0.6) + 4(0.8)) / 10 = 6.0 / 10 = 0.60$.

<!--en:2c0b1dc6-->
3. **Poids exacts de l'oscillateur :** avec $\sigma = 0$, $w_1 = -1$ (sur $x_{t-2}$) et $w_2 = 2\cos(0.01) \approx 1.9999$ (sur $x_{t-1}$), atteignant une erreur nulle à 1 pas et oscillant indéfiniment de manière exacte lors du déploiement.

<!--en:292a1eaf-->
::: {.slide title="Résumé : concepts clés de la modélisation de séquences"}

<!--en:408fcbdb-->
[Points clés de la section]{.kicker}

<!--en:aab36ff3-->
| Concept | Forme mathématique | Propriété clé / complexité | Écueil pratique |

<!--en:42240681-->
| **Factorisation en probabilités composées** | $P(x_{1:T}) = \prod_{t=1}^T P(x_t \mid x_{<t})$ | Exacte pour toute loi conjointe ; score via $\sum_t \log P(x_t \mid x_{<t})$ | Le produit direct $\prod_t P(x_t \mid x_{<t})$ provoque un soupassement en `float32` sur les longues séquences |

<!--en:6d50482b-->
| **AR markovien à fenêtre fixe** | $P(x_t \mid x_{<t}) = P(x_t \mid x_{t-m:t-1})$ | Largeur d'entrée fixe $m$ ; parallélisable sur les $T - m$ fenêtres | Cécité totale à toute dépendance remontant à plus de $m$ pas |

<!--en:7d934a30-->
| **État autorégressif latent** | $\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$, $\hat{x}_{t+1} = f(\mathbf{h}_t)$ | Dimension d'état $h$ en $O(1)$ résumant un préfixe non borné $x_{\le t}$ | Dépendance séquentielle selon $t$ ; goulet d'étranglement avec perte |

<!--en:de4e056b-->
| **Stationnarité (homogénéité temporelle)** | $P(x_t \mid x_{t-m:t-1})$ indépendante de $t$ | Justifie le regroupement des fenêtres glissantes de tout $t$ en un seul jeu de données | Échoue lors de changements de régime si la dynamique dérive avec le temps |

<!--en:db60c7d2-->
| **Déploiement à 1 pas face à $k$ pas** | $\hat{x}_{t+k} = f(\hat{x}_{t+k-m}, \ldots, \hat{x}_{t+k-1})$ | Au-delà de $k > m$ pas, le prédicteur tourne sur ses propres sorties | Une faible perte à 1 pas favorise le lissage local du bruit plutôt que la dynamique à long terme |
