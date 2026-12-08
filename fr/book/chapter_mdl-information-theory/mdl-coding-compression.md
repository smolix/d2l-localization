<!--en:955d8db8-->
# Codes, compression et perplexité

<!--en:b529caba-->
Dans la :numref:`sec_mdl-information_theory`, nous avons interprété l'entropie et l'entropie croisée comme des longueurs moyennes de mots de code, laissant entendre qu'un modèle atteignant une perte de $x$ bits par symbole devrait pouvoir compresser un texte à environ $x$ bits par symbole. Nous n'avions toutefois vérifié cette affirmation que pour une source commode dont les valeurs de surprise tombaient sur des nombres entiers de bits, sans construire de code pour une distribution quelconque. Tant qu'un tel code n'est pas effectivement construit, le lien entre perte logarithmique et taille de fichier demeure une analogie. Cette section comble cette lacune en posant deux questions : pouvons-nous construire un code dont la longueur égale la perte logarithmique d'un modèle, et jusqu'à quel point les compresseurs pratiques s'approchent-ils de cette limite ?

<!--en:ba75c91c-->
Les compresseurs courants laissent déjà entrevoir la réponse. Prenons *The Time Machine*, le roman étudié dans la :numref:`sec_text-sequence`, nettoyé pour ne conserver que 173 428 caractères sur un alphabet de 27 symboles (les 26 lettres minuscules et l'espace). Le compresseur généraliste `zlib`, qui remplace les chaînes répétées par des références arrière avant de coder les symboles individuellement, stocke ce texte en $2.84$ bits par caractère. En revanche, un minuscule modèle par comptage qui prédit chaque caractère à partir des trois caractères précédents, tout en mettant ses compteurs à jour au fil de la lecture, compresse le même texte en $2.55$ bits par caractère. Une meilleure prédiction produit un fichier plus court, et cette section explique pourquoi. Dès lors qu'un code convertit une perte logarithmique en taille de fichier, une perte telle que celle de $1.2$ nat par caractère évoquée en introduction du chapitre devient un débit de stockage concret, et comparer deux modèles revient simplement à comparer la taille des fichiers qu'ils produisent.

<!--en:a6359cbd-->
Nous établissons ce résultat en quatre étapes. Premièrement, nous déterminons jusqu'où peuvent être raccourcis les mots de code lorsqu'un récepteur doit analyser un flux binaire dépourvu de séparateurs entre symboles. Deuxièmement, nous mesurons le surcoût imposé par l'obligation d'utiliser un nombre entier de bits pour chaque mot de code, puis nous construisons un code de flux qui évite d'acquitter cette pénalité à chaque symbole. Troisièmement, nous passons à du texte réel, où chaque caractère dépend du passé, afin d'évaluer la longueur minimale atteignable par un fichier et la façon dont le coût d'apprentissage d'un modèle s'intègre à la longueur totale. Enfin, nous relions ces longueurs de code à la perplexité, la métrique rapportée par les modèles de langage sur du texte hors échantillon. Tout au long de la section, nous travaillons en bits plutôt qu'en nats parce que les mots de code sont des chaînes binaires ; rappelons que $x$ bits valent $x \ln 2$ nats.

<!--en:6ef38913-->
Outre les importations habituelles de l'ouvrage, nous aurons besoin de `re` pour le prétraitement du texte et de `zlib` comme compresseur de référence.

<!--en:d5e24735-->
## Codes par symboles

<!--en:64cdf60f-->
Partons du problème de communication le plus élémentaire. Un émetteur observe une suite de symboles tirés indépendamment selon une distribution $P$ sur $k$ résultats possibles et doit les transmettre sous la forme d'une unique chaîne binaire sans séparateur entre symboles, tandis que le récepteur doit reconstituer sans ambiguïté la suite initiale.

<!--en:bf141446-->
### Codes préfixes et inégalité de Kraft

<!--en:4691b3f7-->
Dans un code par symboles, on attribue à chaque issue $i$ une chaîne binaire, appelée son *mot de code*, de longueur $\ell_i$. Comment le récepteur peut-il savoir où s'achève un mot de code et où commence le suivant en l'absence de délimiteur ? La garantie la plus simple consiste à imposer qu'aucun mot de code ne soit le préfixe d'un autre ; un tel code est dit *sans préfixe*, ou plus simplement *code préfixe*. Les numéros de téléphone obéissent à la même règle : dès que les chiffres composés correspondent à un numéro valide, aucun numéro plus long ne commence par cette même séquence, de sorte que le central sait immédiatement que la numérotation est complète. Pour quatre symboles, le code $0, 10, 110, 111$ est sans préfixe, et le flux entrant `110010111` ne peut être découpé que d'une seule manière : `110|0|10|111`.

<!--en:5f326970-->
![Le code sans préfixe $0, 10, 110, 111$ représenté par un arbre binaire. Chaque mot de code correspond au chemin allant de la racine à une feuille (arête gauche $0$, arête droite $1$), et aucun mot de code n'en traverse un autre. Une feuille située à la profondeur $\ell$ mobilise une fraction $2^{-\ell}$ de l'arbre ; ici, les quatre feuilles épuisent la totalité du budget, $2^{-1} + 2^{-2} + 2^{-3} + 2^{-3} = 1$. Les symboles $a, b, c, d$ et leurs probabilités proviennent de la source dyadique de la section précédente.](../img/mdl-it-kraft-tree.svg)

<!--en:e86777f8-->
Représenter un code préfixe sous forme d'arbre binaire (:numref:`fig_mdl-kraft-tree`) met aussitôt en évidence la contrainte pesant sur les longueurs des mots de code. Un mot de code de longueur $\ell$ aboutit à une feuille de profondeur $\ell$ et interdit tous ses descendants situés plus bas, réservant ainsi une fraction $2^{-\ell}$ de l'arbre complet. Comme deux mots de code distincts ne peuvent se chevaucher, la somme des fractions qu'ils réservent doit tenir dans un seul arbre, soit un budget total de $1$, ce qui rend les mots de code courts coûteux. Les longueurs $(1, 2, 3, 3)$ de la figure consomment $\tfrac12 + \tfrac14 + \tfrac18 + \tfrac18 = 1$, épuisant l'arbre entier. À l'inverse, quatre mots de code de longueur $1$ exigeraient un budget de $2$, ce qui est impossible puisqu'il n'existe que deux chaînes binaires de longueur $1$. Les longueurs $(1, 2, 4)$ dépensent $\tfrac12 + \tfrac14 + \tfrac1{16} = 0.8125$ et tiennent aisément avec une marge restante, par exemple via $0, 10, 1100$.

<!--en:7f131411-->
Ce même arbre décrit également une stratégie pour le jeu de questions par oui ou non de la :numref:`sec_mdl-information_theory`. Chaque nœud interne pose une question binaire, et chaque mot de code enregistre la suite des réponses menant à un symbole. En prenant $0$ pour « oui », le code $0, 10, 110, 111$ demande « Est-ce le premier symbole ? », puis « Est-ce le deuxième ? », puis « Est-ce le troisième ? ». La section précédente utilisait $1$ pour « oui » et obtenait le code miroir $1, 01, 001, 000$.

<!--en:c86975af-->
**Proposition (inégalité de Kraft).** *Il existe un code binaire sans préfixe dont les mots ont pour longueurs $\ell_1, \ldots, \ell_k$ si et seulement si*

<!--en:b2696b2c-->
**Démonstration.** Associons à chaque mot de code binaire $c$ de longueur $\ell$ l'intervalle semi-ouvert $[0.c,\, 0.c + 2^{-\ell})$, formé de tous les nombres réels de $[0, 1)$ dont le développement binaire commence par $c$. Par exemple, le mot de code $10$ correspond à $[0.10_2, 0.11_2) = [\tfrac{1}{2},
\tfrac{3}{4})$, de largeur $2^{-2}$. Dans la :numref:`fig_mdl-kraft-tree`, cet intervalle représente la feuille associée à $b$ ainsi que tout le sous-arbre élagué sous elle. Deux intervalles *dyadiques* de ce type sont toujours soit emboîtés, soit disjoints : si $c$ est préfixe de $c'$, tout réel commençant par $c'$ commence aussi par $c$, de sorte que les intervalles sont emboîtés ; sinon, $c$ et $c'$ diffèrent en au moins une position située dans la plus petite des deux longueurs, si bien qu'aucun réel ne peut commencer par les deux à la fois et que les intervalles sont disjoints. Un code sans préfixe correspond par conséquent à une famille d'intervalles disjoints contenus dans $[0, 1)$, dont la largeur totale $\sum_i 2^{-\ell_i}$ est au plus égale à $1$.

<!--en:4f90e716-->
Réciproquement, supposons que les longueurs vérifient l':eqref:`eq_mdl-kraft`. Trions-les par ordre croissant au sens large, $\ell_1 \leq \cdots \leq \ell_k$, et disposons bout à bout à partir de $0$ des intervalles de largeur $2^{-\ell_i}$. Le $i$-ème intervalle commence en $s_i = \sum_{m < i} 2^{-\ell_m}$ et se termine en $s_i + 2^{-\ell_i} \leq 1$. Comme chaque longueur précédente vérifie $\ell_m \leq \ell_i$, chaque terme $2^{-\ell_m}$ composant $s_i$ est un multiple entier de $2^{-\ell_i}$, et $s_i$ est donc lui-même un multiple entier de $2^{-\ell_i}$. Le $i$-ème intervalle est dès lors l'intervalle dyadique associé au mot de code formé des $\ell_i$ premiers chiffres binaires de $s_i$. Ces intervalles étant disjoints, la première partie de la démonstration garantit qu'aucun mot de code n'est préfixe d'un autre. $\blacksquare$

<!--en:d699db34-->
Fait notable, le budget de Kraft n'est pas le prix d'une restriction artificielle aux codes sans préfixe. Un code est dit *uniquement décodable* si toute concaténation de mots de code ne se découpe que d'une seule manière, même lorsque certains mots de code sont préfixes d'autres. McMillan a démontré que tout code uniquement décodable vérifie lui aussi l':eqref:`eq_mdl-kraft` :cite:`McMillan.1956` (exercice :exref:`ex_mdl-coding-compression-mcmillan`). Toute famille de longueurs réalisable par un code uniquement décodable l'est donc déjà par un code préfixe : se restreindre aux codes préfixes ne fait rien perdre.

<!--en:d56e45b1-->
### Longueurs de Shannon et borne d'entropie

<!--en:d4dd8c9a-->
Une fois le budget connu, nous pouvons chercher quelles longueurs de mots de code minimisent la longueur espérée $\mathbb{E}[\ell] = \sum_i p_i \ell_i$. Les symboles fréquents méritent manifestement des mots de code plus courts, mais attribuer un mot de longueur $1$ engloutit déjà la moitié du budget total de Kraft.

<!--en:dd4cb698-->
Pour déterminer l'équilibre idéal, relâchons provisoirement la contrainte d'intégralité en traitant les longueurs $\ell_i$ comme des nombres réels. Laisser une partie du budget inutilisée n'est jamais avantageux, puisque raccourcir n'importe quel mot de code diminue strictement $\mathbb{E}[\ell]$ ; l'optimum vérifie donc $\sum_i 2^{-\ell_i} = 1$. D'après la méthode des multiplicateurs de Lagrange pour l'optimisation sous contrainte d'égalité (:numref:`subsec_mdl-lagrange`), le gradient de l'objectif est proportionnel à celui de la contrainte au minimum. La dérivée de $\mathbb{E}[\ell]$ par rapport à $\ell_i$ vaut $p_i$, tandis que celle de $\sum_i 2^{-\ell_i}$ vaut $-2^{-\ell_i}\ln 2$. On a donc $2^{-\ell_i} = c\, p_i$ pour une même constante $c$ commune à tous les indices $i$. En sommant sur $i$, il vient $c = 1$, d'où les longueurs réelles optimales et la longueur espérée correspondante :

<!--en:459e951b-->
La longueur idéale associée à chaque symbole n'est autre que sa *surprise* $\log_2(1/p_i)$, l'auto-information introduite dans la :numref:`sec_mdl-information_theory` mesurée en bits, et la longueur espérée qui en résulte est l'entropie binaire $H_2(P)$. Bien entendu, de véritables mots de code doivent avoir une longueur entière. Pour la source dyadique $P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$, les surprises $1, 2, 3, 3$ sont déjà entières, de sorte que le code de la :numref:`fig_mdl-kraft-tree` atteint $\mathbb{E}[\ell] = 1.75$ bit $= H_2(P)$ sans aucun gaspillage. Pour $P = (0.6, 0.3, 0.1)$, première loi du couple fil conducteur de ce chapitre, les surprises valent $0.74$, $1.74$ et $3.32$ bits. Arrondir chacune à l'entier supérieur fournit les *longueurs de Shannon* $1, 2, 4$, précisément le profil qui tenait dans l'arbre binaire avec de la marge. Sa somme de Kraft vaut $0.8125$, et sa longueur espérée est $\mathbb{E}[\ell] = 0.6 + 0.6 + 0.4 = 1.6$ bit, à comparer à $H_2(P) = 1.295$.

<!--en:05aed058-->
Même en choisissant soigneusement des longueurs entières, aucun code préfixe ne peut battre l'entropie, et les longueurs de Shannon ne la dépassent jamais de plus d'un bit. Ces deux bornes découlent d'une unique identité établie dans la :numref:`sec_mdl-information_theory`, la décomposition de l'entropie croisée, réécrite ici en bits (où l'indice $2$ et l'exposant $(2)$ désignent le logarithme en base $2$). La perte logarithmique espérée d'un modèle $Q$ sur des données tirées selon $P$ se décompose en la somme de l'entropie de $P$ et de la divergence de Kullback-Leibler de $P$ vers $Q$ :

<!--en:ede2f048-->
Ici, la positivité de la divergence KL constitue l'inégalité de Gibbs : aucun modèle ne peut atteindre une perte logarithmique espérée inférieure à la vraie entropie de la source, avec égalité si et seulement si $Q = P$. Pour notre couple fil conducteur, $P = (0.6, 0.3,
0.1)$ et $Q = (0.2, 0.5, 0.3)$, ces trois quantités valent $1.867 = 1.295 + 0.571$ bits (aux arrondis de la dernière décimale près).

<!--en:e8739e72-->
**Proposition (l'entropie encadre la longueur de code).** *Soit $P$ une distribution telle que $p_i > 0$ pour tout $i$ (les symboles de probabilité nulle n'ont besoin d'aucun mot de code). Tout code binaire sans préfixe vérifie $\mathbb{E}[\ell] \geq H_2(P)$, avec égalité si et seulement si $p_i = 2^{-\ell_i}$ pour tout $i$. Réciproquement, le* code de Shannon *de longueurs $\ell_i = \lceil \log_2 (1/p_i) \rceil$ est sans préfixe et vérifie $\mathbb{E}[\ell] < H_2(P) + 1$.*

<!--en:80da588d-->
**Démonstration.** Pour établir la borne inférieure, comparons le code à la distribution de probabilité qu'il définit implicitement. Posons $Z = \sum_i 2^{-\ell_i}$, qui vérifie $Z \leq 1$ d'après l'inégalité de Kraft, et définissons la loi normalisée $q_i = 2^{-\ell_i}/Z$. Exprimer $\ell_i$ donne $\ell_i = -\log_2 q_i - \log_2 Z$, puis prendre l'espérance sous $P$ conduit à

<!--en:d9cab754-->
Les deux termes supplémentaires sont positifs : $D_{\textrm{KL}}^{(2)}(P \| Q) \geq 0$ par l'inégalité de Gibbs, et $-\log_2 Z \geq 0$ car $Z \leq 1$. L'égalité exige l'annulation des deux termes, soit $Q = P$ et $Z = 1$, ou de manière équivalente $p_i = 2^{-\ell_i}$ pour tout $i$. Pour la borne supérieure, les longueurs de Shannon vérifient $2^{-\ell_i} \leq p_i$, d'où $\sum_i 2^{-\ell_i} \leq \sum_i p_i = 1$ ; elles satisfont donc le critère de Kraft et définissent un code préfixe valide. Comme chaque passage à la partie entière supérieure ajoute strictement moins d'un bit, $\ell_i < \log_2(1/p_i) + 1$, et la moyenne sous $P$ donne $\mathbb{E}[\ell] < H_2(P) + 1$. $\blacksquare$

<!--en:48a72520-->
L'identité de l':eqref:`eq_mdl-code-length-decomp` est plus instructive encore que la borne qu'elle démontre : elle révèle qu'un code préfixe ne peut gaspiller des bits que de deux manières : soit en induisant une loi $Q$ différente de $P$, soit en laissant inutilisée une partie de son budget de Kraft ($Z < 1$). Sur notre loi fil conducteur $P$, le code de Shannon gaspille $1.6 - 1.295 = 0.305$ bit par symbole, dont seulement $0.005$ bit provient du désaccord entre distributions tandis que $0.300$ bit provient du budget non dépensé.

<!--en:0c4d7300-->
Réunies, les deux moitiés de la proposition encadrent la longueur espérée optimale de tout code par symboles entre $H_2(P)$ et $H_2(P) + 1$ bits. C'est très exactement l'encadrement du nombre espéré de questions par oui ou non annoncé dans la :numref:`sec_mdl-information_theory`. Le plancher d'entropie n'est atteint que lorsque chaque probabilité est une puissance entière de $\tfrac12$.

<!--en:8ff84aed-->
Quelle part de ce surcoût d'un bit un code par symboles plus astucieux peut-il récupérer ? L'algorithme de Huffman :cite:`Huffman.1952` construit un code préfixe optimal en fusionnant de manière répétée les deux symboles les moins probables en un symbole unique (exercice :exref:`ex_mdl-coding-compression-huffman`), et c'est le codeur par symboles employé au cœur de `zlib`. Sur notre loi $P$, l'algorithme de Huffman choisit les longueurs $1, 2, 2$ pour une moyenne de $1.4$ bit, à seulement $0.1$ bit au-dessus de l'entropie, éliminant ainsi les deux tiers du gaspillage du code de Shannon. Pourtant, même un code par symboles optimal se heurte à un mur infranchissable : aucun mot de code ne peut compter moins de $1$ bit, et sur une source fortement asymétrique ce plancher d'un bit absorbe la quasi-totalité du gain potentiel.

<!--en:2f06cde1-->
Considérons une source émettant `a` avec probabilité $0.9$ et `b` avec probabilité $0.1$. Son entropie vaut $0.47$ bit par symbole, et chaque `a` ne porte que $\log_2(1/0.9) = 0.15$ bit de surprise. Néanmoins, tout code par symboles doit consacrer au moins un bit entier à chaque `a`, soit plus de six fois son contenu en information. Si `a` apparaît avec probabilité $0.999$, l'entropie tombe à $0.011$ bit par symbole, alors que tout code par symboles continue de dépenser $1$ bit. Cette pénalité « $+1$ » est le prix d'un arrondi effectué à chaque symbole. Coder des blocs de $n$ symboles à la fois permet de l'amortir : en traitant un bloc de $n$ symboles comme un unique symbole issu d'un alphabet élargi, on n'arrondit plus qu'une seule fois par bloc, ce qui ramène le surcoût par symbole sous $1/n$. Le simple fait de coder des *paires* de symboles `a`/`b` par l'algorithme de Huffman abaisse aussitôt le débit de $1$ bit à $0.645$ bit par symbole initial.

<!--en:aca22a85-->
### Codes désaccordés et entropie croisée

<!--en:4b029850-->
En pratique, la vraie distribution des données $P$ est rarement connue, et nous construisons notre code à partir d'un modèle $Q$. Le code de Shannon associé à $Q$ attribue les longueurs $\ell_i = \lceil \log_2 (1/q_i) \rceil$, ce qui requiert $q_i > 0$ pour tout symbole susceptible d'être émis par $P$. Lorsqu'on applique ce code à des données réellement engendrées par $P$, sa longueur espérée vérifie

<!--en:9583aa69-->
puisque l'encadrement $\log_2(1/q_i) \leq \ell_i < \log_2(1/q_i) + 1$ est vrai pour chaque symbole $i$, et que le passage à l'espérance sous $P$ préserve ces deux inégalités. L'entropie croisée représente donc la longueur espérée d'un code conçu pour le modèle $Q$, à un bit d'arrondi près, et d'après l':eqref:`eq_mdl-ce2-decomp` la divergence KL mesure exactement la pénalité payée pour avoir utilisé $Q$ au lieu de la vraie distribution $P$.

<!--en:73c6da0b-->
Vérifions numériquement ces bornes. La cellule ci-dessous construit le code de Shannon associé à un modèle `q`, évalue sa longueur espérée sous une loi de données `p` et affiche la somme de Kraft en regard de l'entropie croisée. Nous testons les deux sources de cette section avec des codes accordés et désaccordés : la source dyadique associée à un modèle uniforme, ainsi que notre loi fil conducteur $P$ associée à $Q = (0.2, 0.5, 0.3)$.

<!--en:cafef30b-->
Les deux lignes accordées retrouvent nos calculs à la main : ici `CE2` coïncide avec l'entropie, et les longueurs espérées valent $1.75$ et $1.6$ bit. Les lignes désaccordées mettent en lumière le prix d'un mauvais modèle. Construire un code de Shannon à partir de $Q$ produit les longueurs $3, 1, 2$, attribuant malencontreusement le mot de code le plus long au symbole le plus fréquent sous $P$. Sur des données issues de $P$, sa longueur moyenne atteint $2.3$ bits par symbole, bien à l'intérieur de l'intervalle $1.867 \leq 2.3 < 2.867$ prédit par l':eqref:`eq_mdl-wrong-code-length`. Le code uniforme attribue deux bits à chaque symbole de la source dyadique ; en l'absence d'arrondi, la borne inférieure est atteinte avec égalité, et $2.0 = 1.75 + 0.25$ bits se scinde nettement en l'entropie augmentée d'une divergence KL de $0.25$ bit. Enfin, la colonne de Kraft indique la part de budget laissée inutilisée par chaque code : aucune pour la source dyadique, $0.1875$ pour le code de Shannon de $P$ et $0.125$ pour le code construit à partir de $Q$.

<!--en:9a10ed87-->
Notons une subtilité : l'encadrement de l':eqref:`eq_mdl-wrong-code-length` s'applique spécifiquement au code de Shannon construit à partir de $Q$, et non à n'importe quel code déduit de $Q$. Ainsi, le code de Huffman associé à $Q$ possède les longueurs $2, 1, 2$, épuise tout le budget de Kraft et n'exige en moyenne que $1.2 + 0.3 + 0.2 = 1.7 < 1.867$ bit sur des données issues de $P$. Il n'y a là aucune contradiction : la distribution implicite qu'il induit est $(\tfrac14, \tfrac12, \tfrac14)$ plutôt que $Q$, et il se trouve que cette loi dyadique est plus proche de $P$. Comme l'a montré l':eqref:`eq_mdl-code-length-decomp`, le surcoût d'un code ne dépend que de la loi qu'il induit et de son budget non dépensé ; $Q$ n'intervient qu'à travers les longueurs de mots de code qu'elle engendre.

<!--en:28b96ce2-->
## Codes de flux et longueur de description

<!--en:7242c1d1-->
Un code par symboles acquitte une pénalité d'arrondi à chaque symbole. Construisons à présent un code qui n'arrondit qu'une seule fois par message, relions-le directement à un modèle de langage, puis demandons-nous comment comptabiliser le coût de description du modèle lui-même.

<!--en:12d7fa0c-->
### Codage arithmétique

<!--en:5949bb80-->
Coder des blocs de symboles élimine la perte d'arrondi par symbole, mais se heurte aussitôt à un mur combinatoire : un dictionnaire de code pour des blocs de $100$ symboles binaires exigerait $2^{100}$ entrées, bien trop nombreuses pour être stockées. Ce que nous souhaitons réellement, c'est l'efficacité d'un code par blocs sans sa table de correspondance : un unique mot de code pour le message entier, calculé à la volée à partir du message lui-même. Les codes de cette nature sont appelés *codes de flux*, et le *codage arithmétique* :cite:`Rissanen.1976,Witten.Neal.Cleary.1987` en est la construction classique. Plutôt que de consulter un dictionnaire, le codage arithmétique représente le message par un sous-intervalle de $[0, 1)$. La :numref:`fig_mdl-arith-intervals` en illustre le principe sur le message de dix symboles `aaaaaaaaba`, engendré par notre source asymétrique de paramètre $q(\texttt{a}) = 0.9$ et encodé sous le vrai modèle.

<!--en:2c139e91-->
![Codage arithmétique du message aaaaaaaaba sous le modèle $q(\texttt{a}) = 0.9$. (a) Chaque symbole restreint l'intervalle courant au sous-intervalle que lui alloue le modèle ; après dix symboles, la largeur restante vaut $w = 0.9^9 \cdot 0.1 = 0.0387$, soit la probabilité du message. (b) L'intervalle final est encodé par un intervalle dyadique entièrement inclus en son sein. Aucun des deux intervalles dyadiques de longueur $2^{-5}$ qui le chevauchent n'y tient tout entier, tandis que l'intervalle de longueur $2^{-6}$ allant de $0.390625$ à $0.40625$ y est entièrement contenu. Son adresse binaire 011001 constitue le mot de code : six bits pour un message dont la surprise vaut $4.69$ bits.](../img/mdl-it-arith-intervals.svg)

<!--en:cd063fac-->
L'encodeur maintient un intervalle courant, initialisé à $[0, 1)$. Pour encoder le symbole suivant $x_i$, il découpe l'intervalle courant en une tranche par symbole possible, de largeurs proportionnelles aux probabilités conditionnelles $q(\cdot \mid x_{<i})$ prédites par le modèle, puis ne conserve que la tranche correspondant au symbole effectivement observé. Chaque étape multiplie la largeur de l'intervalle par la probabilité du symbole observé, de sorte qu'après le traitement de $x_1, \ldots, x_n$, l'intervalle final a pour largeur

<!--en:b3446d4e-->
qui est exactement la probabilité attribuée par le modèle au message complet. Comme deux messages distincts de longueur $n$ aboutissent à des intervalles disjoints, n'importe quel point intérieur à l'intervalle final identifie le message sans ambiguïté : un décodeur qui rejoue le même modèle repère quelle tranche contient le nombre transmis, émet le symbole correspondant et rétrécit son propre intervalle exactement au même rythme. Le décodeur doit également savoir quand s'arrêter, soit parce qu'il connaît $n$ à l'avance, soit grâce à un symbole dédié de fin de message ; nous mettons ici de côté ce coût de cadrage. Il ne reste plus qu'à désigner en binaire un point situé dans l'intervalle final, ce que permettent élégamment les intervalles dyadiques utilisés dans la démonstration de Kraft.

<!--en:883afea4-->
Tout intervalle de largeur $w$ contient nécessairement un intervalle dyadique de longueur $2^{-\ell}$ dès lors qu'on choisit $\ell = \lceil \log_2(1/w) \rceil + 1$. Pourquoi ? Parce que ce choix garantit $2^{-\ell} \leq w/2$, de sorte que le premier multiple de $2^{-\ell}$ supérieur ou égal à l'extrémité gauche de l'intervalle tombe dans sa moitié gauche, et l'intervalle dyadique de longueur $2^{-\ell}$ partant de ce point ne peut dépasser l'extrémité droite. Le panneau (b) de la :numref:`fig_mdl-arith-intervals` illustre les deux situations : les intervalles dyadiques de longueur $2^{-5}$ débordent des extrémités de l'intervalle final, tandis qu'un intervalle de longueur $2^{-6}$ y tient tout entier. Comme $\ell < \log_2(1/w) + 2$, la longueur du mot de code obtenu vérifie

<!--en:0189a65d-->
ce qui signifie que le message est encodé en un nombre de bits égal à sa surprise totale sous le modèle, augmentée d'au plus deux bits (pour une longueur de message $n$ connue). L'arrondi n'intervient désormais qu'une seule fois pour tout le message, et non plus à chaque symbole. De surcroît, les mots de code associés à différents messages de longueur $n$ désignent des intervalles dyadiques contenus dans des intervalles de messages disjoints ; d'après la première partie de la démonstration de Kraft, ils forment donc un code préfixe sur l'ensemble des messages. La borne inférieure d'entropie s'applique ainsi aux messages entiers tout comme aux symboles isolés : quel que soit le modèle retenu, la longueur de code espérée ne peut jamais descendre sous l'entropie du message.

<!--en:1078c72e-->
Exécutons cette procédure de rétrécissement d'intervalle sur `aaaaaaaaba` et comparons sa longueur à celle du code de Shannon symbole par symbole. La cellule ci-dessous suit l'évolution de l'intervalle, extrait le mot de code binaire, vérifie que son intervalle dyadique tient dans l'intervalle final et affiche les deux nombres de bits.

<!--en:ffb39522-->
La largeur finale $0.0387$ coïncide bien avec le produit $0.9^9 \cdot 0.1$. Le message présente une surprise de $4.69$ bits, et le codage arithmétique le stocke en $6$ bits (`011001`), alors que le code de Shannon symbole par symbole exige $13$ bits parce qu'il dépense un bit entier sur chacun des neuf symboles fréquents `a`. Comme cette chaîne particulière reflète exactement la composition moyenne de la source (neuf `a` et un `b`), sa surprise vaut $10\, H_2(0.9, 0.1) = 4.69$ bits ; un message comportant deux `b` demanderait davantage de bits.

<!--en:954162c2-->
Le rétrécissement naïf en virgule flottante ne fonctionne que sur des messages courts. Comme la largeur est multipliée par un facteur $q$ à chaque étape, au bout d'une centaine de symboles environ les deux extrémités deviennent indiscernables dans la mantisse de $53$ bits d'un flottant double précision (exercice :exref:`ex_mdl-information-theory-exact-arithmetic-coding`). Les codeurs arithmétiques utilisés en pratique résolvent ce problème en travaillant en arithmétique entière à précision fixe et en émettant les bits de poids fort dès que les deux extrémités s'accordent sur eux, ce qui maintient l'intervalle de travail remis à l'échelle à pleine précision :cite:`Witten.Neal.Cleary.1987`. Grâce à cette remise à l'échelle, un message peut être arbitrairement long et le surcoût de deux bits devient négligeable par symbole : un texte de $n$ symboles est stocké en $n$ fois la perte logarithmique moyenne du modèle exprimée en bits.

<!--en:6df165bd-->
### Un modèle de langage comme compresseur

<!--en:9fd24f67-->
Rien dans le codage arithmétique ne supposait les symboles indépendants. N'importe quel modèle conditionnel $q(\cdot \mid x_{<i})$ peut piloter le rétrécissement de l'intervalle, pourvu que l'encodeur et le décodeur calculent exactement au bit près les mêmes probabilités du symbole suivant en précision finie. Associez un modèle de langage autorégressif à un codeur arithmétique, et vous obtenez un compresseur sans perte : dès lors qu'ils partagent le même *segmenteur* (tokenizer), le même modèle et le même codeur, tout document est compressé en sa surprise totale sous le modèle, à deux bits près au maximum. (Un format de fichier concret ajoute un léger en-tête de cadrage et, si le modèle est fixé à l'avance, les deux parties doivent déjà en disposer.)

<!--en:4008e618-->
Le modèle le plus simple capable d'apprendre à la volée est un modèle par comptage. Un *modèle adaptatif d'ordre $m$* prédit chaque caractère à partir des $m$ caractères qui le précèdent immédiatement, appelés son *contexte* $s$, selon

<!--en:e394b247-->
où $c(s, x)$ compte combien de fois $x$ a suivi $s$ jusqu'ici, $c(s) = \sum_x c(s, x)$ est l'effectif total observé pour le contexte $s$, et $k$ désigne la taille de l'alphabet. Ajouter $\tfrac12$ à chaque compteur garantit qu'aucun caractère ne reçoit jamais une probabilité nulle (ce qui coûterait un nombre infini de bits). Point crucial, le modèle met ses compteurs à jour *après* avoir codé chaque caractère. Comme le décodeur effectue exactement les mêmes mises à jour sur les caractères qu'il vient de reconstituer, l'encodeur et le décodeur restent parfaitement synchronisés sans jamais avoir à transmettre le moindre paramètre du modèle.

<!--en:2bab3136-->
Testons ce compresseur sur *The Time Machine*. La première cellule télécharge et nettoie le texte pour ne garder que les lettres minuscules et les espaces, puis définit une fonction calculant la longueur de code adaptative en bits par caractère.

<!--en:aed24899-->
Évaluons ensuite des longueurs de contexte allant de zéro à quatre et comparons-les à `zlib` réglé à son niveau de compression maximal. Des contextes plus longs prédisent mieux une fois leurs compteurs alimentés, mais ils comportent aussi beaucoup plus de compteurs à apprendre ; la sortie montre où bascule ce compromis.

<!--en:a03802d4-->
L'ajout de contexte fait chuter la longueur de code de $4.08$ bits par caractère sans contexte à $2.55$ bits par caractère avec trois caractères de contexte, battant les $2.84$ de `zlib`. Ajouter un quatrième caractère inverse toutefois la tendance : le modèle d'ordre $4$ remonte à $2.78$ bits par caractère. La plupart de ses $27^4 \approx 530{,}000$ contextes possibles apparaissent trop rarement dans le roman pour que le modèle apprenne correctement leurs probabilités du caractère suivant, et chaque bit supplémentaire dépensé pendant le rodage de ces compteurs s'ajoute directement à la taille du fichier.

<!--en:3ac9df46-->
À l'opposé, en l'absence totale de contexte, il n'y a presque rien à apprendre. La première ligne affichée indique l'entropie des fréquences empiriques des lettres du roman, $4.078$ bits par caractère, soit le débit qu'atteindrait un codeur sans contexte s'il connaissait ces fréquences d'avance. Le modèle d'ordre $0$ part de zéro, et la dernière ligne mesure le coût exact de leur apprentissage : à peine $0.0011$ bit par caractère, soit $183$ bits sur l'ensemble de l'ouvrage. Apprendre $26$ fréquences de lettres est bon marché ; apprendre un demi-million de contextes ne l'est pas. (Nous reviendrons aux colonnes exprimées en nats et en perplexité dans la :numref:`subsec_mdl-perplexity`.)

<!--en:a0cf9fba-->
Un modèle adaptatif évite d'envoyer des paramètres, au prix de prédictions médiocres en début de fichier tant qu'il apprend. Un modèle préentraîné fait le choix inverse : il compresse efficacement chaque fichier dès le premier octet, à condition que ses poids aient déjà été partagés une fois pour toutes. :citet:`Deletang.Ruoss.Duquenne.ea.2023` illustrent ce compromis à l'aide d'un modèle de langage de 70 milliards de paramètres. Piloter un codeur arithmétique par ses probabilités du *jeton* (token) suivant compresse des patchs d'images d'ImageNet à $43.4\%$ de leur taille brute (contre $58.5\%$ pour PNG) et des extraits audio de LibriSpeech à $16.4\%$ (contre $30.3\%$ pour FLAC). Ces chiffres excluent le modèle lui-même : à raison de deux octets par paramètre, les poids occupent $140$ Go contre $1$ Go pour chaque jeu de données ; dès qu'on comptabilise la taille du modèle, celui-ci ne bat plus les codecs standards.

<!--en:ee707b01-->
### Longueur minimale de description

<!--en:a2db1bd7-->
Dans notre expérience sur *The Time Machine*, chaque modèle adaptatif payait au fil de l'eau l'apprentissage de ses compteurs. Si l'on supprime ce coût, le classement s'inverse du tout au tout : lorsqu'on relève d'abord les compteurs sur l'intégralité du roman avant d'évaluer ce même roman à l'aide de ces compteurs, l'ordre $4$ bat l'ordre $3$, l'ordre $5$ bat l'ordre $4$, et ainsi de suite, car une table plus vaste peut simplement mémoriser le texte (exercice :exref:`ex_mdl-information-theory-adaptive-compression`). Jugé uniquement sur son ajustement rétrospectif aux données, un modèle plus riche ne perd jamais. Pourtant, à un destinataire qui ne possède pas déjà le modèle, il faut d'abord transmettre sa description. Le principe de *longueur minimale de description* (minimum description length, MDL) tranche ce dilemme en sélectionnant le modèle $\mathcal{M}$ qui minimise la longueur totale de code du modèle et des données réunis :

<!--en:024a6e2e-->
où $L(\mathcal{M})$ est le nombre de bits nécessaires pour spécifier le modèle et $L(\mathcal{D}\mid\mathcal{M})$ la perte logarithmique des données $\mathcal{D}$ sous ce modèle, c'est-à-dire leur longueur de code en bits d'après les sous-sections précédentes. Selon le principe MDL, un modèle plus complexe n'est retenu que s'il économise davantage de bits sur les données qu'il n'en coûte à décrire : en ce sens, MDL quantifie en bits le rasoir d'Occam. De plus, lorsque la description du modèle découle d'une loi a priori via $L(\mathcal{M}) = -\log_2 P(\mathcal{M})$, minimiser cette somme revient à minimiser l'opposé du logarithme de la loi a priori diminué de la log-vraisemblance, de sorte que MDL coïncide avec l'estimation du maximum a posteriori (:numref:`subsec_mdl-map`).

<!--en:766e626a-->
Un exemple élémentaire de lancers de pièce rend ces deux termes concrets. Supposons que $n = 1{,}000$ lancers donnent $600$ fois pile. L'hypothèse d'une pièce équilibrée $\mathcal{M}_0$ n'a aucun paramètre à transmettre et code chaque lancer sur $1$ bit, d'où $L(\mathcal{D} \mid \mathcal{M}_0) = 1{,}000$ bits. L'hypothèse d'une pièce biaisée $\mathcal{M}_1$ doit d'abord transmettre son biais $\theta$, ce qui impose de choisir une précision finie. Comme la proportion empirique de piles sur $n$ lancers fluctue à l'échelle $1/\sqrt{n}$, transmettre des décimales de $\theta$ plus fines que $1/\sqrt{n}$ gaspille des bits à décrire du bruit d'échantillonnage (exercice :exref:`ex_mdl-information-theory-two-part-coin`). Une grille de pas $1/\sqrt{n}$ sur $(0, 1)$ compte $\sqrt{n}$ points, de sorte que désigner le point le plus proche coûte $L(\mathcal{M}_1) = \log_2 \sqrt{n} = \tfrac12 \log_2 1{,}000 \approx 5$ bits. Une fois $\theta$ connu, les données occupent $L(\mathcal{D} \mid \mathcal{M}_1) \approx 1{,}000\, H_2(0.6, 0.4) = 971$ bits, soit un total de $976 < 1{,}000$ bits. Le critère MDL retient donc la pièce biaisée : dépenser $5$ bits pour le paramètre en économise $29$ sur les données. Si nous n'avions observé que $520$ piles, l'économie sur les données n'aurait été que de $1.2$ bit, moins que le coût de $5$ bits du paramètre, et MDL aurait conservé la pièce équilibrée. Facturer ainsi $\tfrac12 \log_2 n$ bits par paramètre réel correspond au *critère d'information bayésien* (BIC).

<!--en:62628466-->
En réalité, notre expérience sur *The Time Machine* appliquait déjà le principe MDL. Une longueur de code adaptative constitue une description complète et valide des données, dans laquelle le coût d'apprentissage du modèle est directement incorporé au flux binaire. Pour le modèle d'ordre $0$, ce coût d'apprentissage est dérisoire : compter $\tfrac12 \log_2 n \approx 8.7$ bits pour chacune des $26$ fréquences libres de lettres prédit environ $226$ bits, valeur assez proche des $183$ bits effectivement mesurés (le critère asymptotique ne retient que le terme dominant). Pour le modèle d'ordre $4$, apprendre une distribution distincte pour chaque contexte rencontré coûtait davantage de bits que n'en faisait gagner le quatrième caractère de contexte, de sorte que la longueur de code adaptative a automatiquement privilégié l'ordre $3$.

<!--en:df77b7eb-->
Remarquons qu'un simple décompte du nombre de paramètres aurait complètement manqué sa cible ici. Formellement, le modèle d'ordre $4$ possède $27^4 \cdot 26 \approx 14$ millions de fréquences libres ; à $8.7$ bits chacune, le critère d'information bayésien infligerait une pénalité de $120$ millions de bits à un roman qui n'en occupe que $1.4$ million non compressé à huit bits par caractère. Les formules asymptotiques fondées sur le nombre de paramètres supposent beaucoup plus de données que de paramètres. En pratique, la plupart de ces contextes de quatre caractères n'apparaissent jamais, et le code adaptatif ne facture rien pour eux. Dès qu'un modèle compte plus de paramètres que de données, comme les réseaux de neurones modernes, c'est la longueur de code adaptative qui demeure pertinente comme longueur de description.

<!--en:10ecbb25-->
## Débit d'entropie et séquences typiques

<!--en:f8fc4d86-->
Jusqu'à présent, nous nous sommes donné un modèle et avons mesuré la longueur de son code. Inversons maintenant la question : pour une source dotée de mémoire, jusqu'où peut descendre la longueur du code associé au *meilleur modèle possible* ?

<!--en:07d8aed1-->
### Le débit d'entropie

<!--en:b2290da5-->
Pour des symboles indépendants, le plancher fondamental de compression est l'entropie d'un symbole isolé. Un texte réel regorge toutefois de dépendances : en anglais, `q` est presque toujours suivi de `u`, et `th` est bien plus souvent suivi de `e` ou `a` que de `z`. Pour analyser les sources à mémoire, supposons la suite $X_1, X_2, \ldots$ *stationnaire*, ce qui signifie que la loi conjointe de tout bloc de symboles demeure invariante par décalage temporel.

<!--en:3470695a-->
Appuyons-nous sur l'entropie conjointe et l'entropie conditionnelle introduites dans la :numref:`subsec_mdl-joint-conditional-entropy`. Dans toute la fin de cette section, $H$ désigne l'entropie en bits de variables aléatoires, tandis que $H_2(p_1, \ldots, p_k)$ continue de noter l'entropie binaire d'un vecteur explicite de probabilités. L'entropie conjointe $H(X_1, \ldots, X_n)$ traite tout un bloc de $n$ symboles comme une unique variable aléatoire, tandis que l'entropie conditionnelle $H(X_n \mid X_{<n}) = \mathbb{E}\big[-\log_2 p(X_n \mid X_{<n})\big]$ mesure la perte logarithmique espérée du meilleur prédicteur possible du symbole suivant, à savoir la vraie loi de la source elle-même. Appliquer de manière répétée la règle de chaînage $H(X, Y) = H(X) + H(Y \mid X)$ scinde l'entropie du bloc en une somme d'entropies conditionnelles, $H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_{<i})$. Le *débit d'entropie* de la source est l'entropie conditionnelle limite, ou de manière équivalente l'entropie limite par symbole des longs blocs :

<!--en:26d85e27-->
Comme l'entropie d'un bloc est la somme de $n$ entropies conditionnelles, la première expression est la moyenne arithmétique cumulée des termes dont la seconde prend la limite. Pour toute source stationnaire, ces deux limites existent et coïncident, et $\tfrac1n H(X_1, \ldots, X_n)$ décroît de manière monotone vers $H_{\textrm{rate}}$ :cite:`Cover.Thomas.1999`, résultats que nous admettrons. L'intuition est immédiate : conditionner n'augmente jamais l'entropie (:numref:`sec_mdl-information_theory`), de sorte que chaque symbole supplémentaire de contexte ne peut que réduire l'incertitude sur le symbole suivant, et la moyenne cumulée d'une suite décroissante au sens large est elle-même décroissante au sens large. Lorsque les symboles sont indépendants et identiquement distribués, les deux limites se réduisent immédiatement à $H(X_1)$.

<!--en:110a8af0-->
Une chaîne de Markov à deux états illustre à quel point la mémoire abaisse ce plancher. Supposons que la chaîne émette `a` ou `b`, en conservant son symbole courant avec probabilité $0.9$ et en changeant de symbole avec probabilité $0.1$. Par symétrie, les deux symboles apparaissent à la même fréquence, si bien qu'un symbole observé isolément a une entropie $H(X_1) = 1$ bit. Sachant le symbole précédent, en revanche, le symbole suivant se comporte comme une pièce biaisée ayant une probabilité $0.1$ de basculer, de sorte que $H(X_n \mid X_{n-1}) = H_2(0.9, 0.1) = 0.47$ bit, et remonter plus loin dans le passé n'apporte aucune information nouvelle. À elle seule, la mémoire abaisse le plancher fondamental de $1$ bit par symbole à $0.47$ (l'exercice :exref:`ex_mdl-coding-compression-markov-entropy-rate` étudie la chaîne générale asymétrique à deux états).

<!--en:40b24564-->
Pour toute source stationnaire, aucun code uniquement décodable ne peut utiliser en moyenne moins de $H_{\textrm{rate}}$ bits par symbole. En effet, tout code portant sur des blocs de $n$ symboles est un code par symboles sur l'alphabet des blocs de longueur $n$ ; d'après la borne d'entropie (étendue aux codes uniquement décodables par le théorème de McMillan), il doit dépenser au moins $H(X_1, \ldots, X_n)$ bits par bloc, et la décroissance monotone garantit $H(X_1, \ldots, X_n) \geq n H_{\textrm{rate}}$.

<!--en:43464c11-->
Point tout aussi essentiel, ce plancher peut être atteint. Un codeur arithmétique piloté par les vraies probabilités conditionnelles de la source dépense strictement moins que la surprise du message augmentée de deux bits, d'après l':eqref:`eq_mdl-arith-bound`. Comme la surprise espérée d'un bloc de $n$ symboles sous sa propre loi vaut $H(X_1, \ldots, X_n)$, le codeur utilise en moyenne moins de $\tfrac1n H(X_1, \ldots, X_n) + \tfrac2n$ bits par symbole, quantité qui converge vers $H_{\textrm{rate}}$ lorsque $n$ tend vers l'infini.

<!--en:185fc9ad-->
Dans une expérience restée célèbre, Shannon demanda à des sujets humains de deviner la lettre suivante d'un texte anglais imprimé et en conclut que son débit d'entropie se situe approximativement entre $0.6$ et $1.3$ bit par caractère :cite:`Shannon.1951`, bien en deçà des $\log_2 27 = 4.75$ bits requis pour des lettres et des espaces tirés uniformément au hasard. Remarquons que tout compresseur fonctionnel établit une borne *supérieure* sur le débit d'entropie : les $2.55$ bits par caractère de notre modèle de comptage d'ordre $3$ fournissent une telle borne supérieure, tandis qu'aucun compresseur ne peut jamais démontrer de borne inférieure. Pour revenir à l'introduction du chapitre, un modèle de langage atteignant une perte de $1.2$ nat par caractère réalise $1.73$ bit par caractère, nettement sous les $2.55$ de notre modèle par comptage, mais encore au-dessus du haut de la fourchette estimée par Shannon.

<!--en:15c6674d-->
Les meilleures bornes supérieures actuelles proviennent des grands modèles de langage. Couplé à un codeur arithmétique, le modèle étudié par :citet:`Deletang.Ruoss.Duquenne.ea.2023` compresse des textes de Wikipédia à moins d'un bit par octet, à l'intérieur de la fourchette de Shannon. Trois réserves s'imposent toutefois avant d'y lire le véritable débit d'entropie de l'anglais : la taille du modèle n'est pas comptabilisée, une partie du texte de test a pu être rencontrée lors de l'entraînement, et un octet de balisage Wikipédia ne correspond pas à un symbole de l'alphabet à $27$ caractères de Shannon. Personne ne sait exactement où se situe le vrai débit sous ces bornes.

<!--en:58e85772-->
### Séquences typiques

<!--en:294b934f-->
Jusqu'ici, nous avons encadré des longueurs de code *en moyenne*. À quoi ressemble un long message pris individuellement, et combien de messages plausibles existe-t-il au juste ? Répondre à cette question éclaire l'entropie sous un second angle : celui d'un exposant dénombrant l'ensemble des messages plausibles. Rien dans la suite de la section ne dépend de cette sous-section, que vous pouvez donc sauter en première lecture. Pour fixer les idées sur des chiffres concrets, considérons des symboles binaires indépendants valant $1$ avec probabilité $0.3$, en messages de longueur $n = 200$.

<!--en:20a6fea0-->
Le message individuel le plus probable est formé uniquement de zéros, avec une probabilité de $0.7^{200} = 2^{-103}$. Un message comportant $60$ fois le chiffre un, soit le nombre espéré, a pour probabilité $0.3^{60}\, 0.7^{140} = 2^{-176.3}$, ce qui vaut $2^{-nH}$ avec $H = H_2(0.3, 0.7) = 0.881$ bit ; il existe $\binom{200}{60} = 2^{172.2}$ tels messages. Parallèlement, le nombre total de chaînes culmine à $100$ fois le chiffre un, avec $2^{195.9}$ chaînes, mais chacune n'a qu'une probabilité de $2^{-225}$, si bien que réunies elles ne portent que $2^{-29}$ de la masse totale de probabilité. La plupart des messages sont improbables, et le message le plus probable n'est nullement représentatif.

<!--en:63c5375f-->
Notons $x_{1:n}$ la suite $x_1, \ldots, x_n$. Les symboles étant indépendants, la surprise par symbole est la moyenne empirique de variables aléatoires i.i.d., ayant chacune pour espérance $H = H_2(P)$. D'après la loi des grands nombres, cette moyenne empirique converge en probabilité vers son espérance :

<!--en:eae91cc4-->
Pour toute tolérance fixée $\delta > 0$, la surprise d'un long message s'écarte donc de $nH$ bits de moins de $n\delta$ avec une probabilité tendant vers un. Ce phénomène est la *propriété d'équipartition asymptotique* (asymptotic equipartition property, AEP), et les messages qu'elle sélectionne constituent l'*ensemble typique* au seuil $\delta$ :

<!--en:0b29f1d0-->
**Proposition (AEP).** *Soient $X_1, \ldots, X_n$ des tirages indépendants issus d'une distribution $P$ sur un alphabet fini d'entropie binaire $H$, et soit $\delta > 0$. Alors : (i) $P(A_\delta) \to 1$ lorsque $n \to \infty$ ; (ii) toute suite $x_{1:n} \in A_\delta$ vérifie $2^{-n(H+\delta)} < P(x_{1:n}) < 2^{-n(H-\delta)}$ ; et (iii) $|A_\delta| \leq 2^{n(H+\delta)}$, tandis que $|A_\delta| \geq (1-\eta)\,2^{n(H-\delta)}$ dès que $P(A_\delta) \geq 1-\eta$.*

<!--en:ab5df52d-->
**Démonstration.** Le point (i) découle immédiatement de l':eqref:`eq_mdl-aep`, et le point (ii) s'obtient simplement en passant à l'exponentielle en base deux dans l'inégalité définissant $A_\delta$. Pour le point (iii), sommer l'encadrement de (ii) sur tous les éléments de $A_\delta$ donne $1 \geq P(A_\delta) > |A_\delta|\, 2^{-n(H+\delta)}$ et $1 - \eta \leq P(A_\delta) < |A_\delta|\, 2^{-n(H-\delta)}$, d'où découlent directement les deux bornes sur le cardinal. $\blacksquare$

<!--en:59f217fc-->
À l'échelle exponentielle, presque toute la masse de probabilité se concentre donc sur environ $2^{nH}$ séquences typiques, chacune ayant une probabilité d'environ $2^{-nH}$. Gardons à l'esprit que cet « environ » dissimule un facteur $2^{\pm n\delta}$, loin d'être anodin à longueur finie : pour $n = 200$ et $\delta = 0.1$, cette marge vaut $2^{20}$.

<!--en:76eec4c5-->
La propriété AEP conduit directement au théorème du codage de source de Shannon :cite:`Shannon.1948,Cover.Thomas.1999`. Pour compresser, attribuons à chaque suite appartenant à $A_\delta$ un indice de longueur fixe de $\lceil n(H+\delta) \rceil$ bits et déclarons un échec sur tout message atypique. Le nombre de bits dépensés par symbole de la source s'appelle le *débit* du code ; ici, le débit vaut $H + \delta$ (à l'arrondi près), et la probabilité d'échec $P(A_\delta^c) \to 0$. Comme $\delta > 0$ peut être choisi arbitrairement petit, tout débit strictement supérieur à $H$ est atteignable. (Préfixer un unique bit indicateur et basculer sur une copie non compressée lorsque le message est atypique rend le code strictement sans perte au même débit asymptotique.) Réciproquement, tout code de longueur fixe de débit $R < H$ ne dispose que de $2^{nR}$ mots de code et ne peut donc représenter qu'un ensemble $B$ d'au plus $2^{nR}$ messages. En choisissant $\delta < H - R$, nous obtenons

<!--en:49e4c855-->
Ainsi, tout code de longueur fixe fonctionnant à un débit strictement inférieur à $H$ échoue avec une probabilité qui tend vers un. Le même théorème s'étend aux sources stationnaires ergodiques en remplaçant $H$ par $H_{\textrm{rate}}$, généralisation que nous admettons sans démonstration :cite:`Cover.Thomas.1999`.

<!--en:e4a77ede-->
Pour notre source suivant une loi de Bernoulli, nous pouvons dénombrer l'ensemble typique *exactement*, puisque tous les messages comportant le même nombre $j$ de uns partagent la même probabilité. La cellule ci-dessous regroupe les $2^{200}$ chaînes binaires selon $j$, additionne les effectifs et les probabilités des groupes vérifiant la condition de typicalité pour $\delta = 0.1$, puis compare le cardinal obtenu au repère $2^{nH} = 2^{176.3}$.

<!--en:09a50fc0-->
Les $2^{188.8}$ chaînes typiques, celles qui contiennent entre $44$ et $76$ fois le chiffre un, ne représentent qu'une chaîne sur $2^{11}$ parmi toutes les chaînes binaires, mais cumulent à elles seules une probabilité de $0.989$. Leur nombre dépasse $2^{nH}$ d'un facteur de plusieurs milliers parce que $\delta = 0.1$ autorise des chaînes comptant jusqu'à $76$ uns, bien plus nombreuses que celles proches de $60$ ; leur cardinal n'en demeure pas moins largement compris entre les bornes $0.989 \cdot 2^{156.3}$ et $2^{196.3}$ de la proposition. Traçons à la fois la probabilité et la fraction de chaînes en fonction de $j$ pour observer la netteté avec laquelle les deux pics se séparent.

<!--en:9416aadf-->
Les deux courbes culminent très loin l'une de l'autre. La masse de probabilité atteint son maximum en $j = 60$, où les chaînes ne représentent qu'une fraction $2^{-28}$ de toutes les possibilités ; le nombre de chaînes culmine en $j = 100$, où leur probabilité cumulée n'est que de $2^{-29}$. La chaîne individuelle la plus probable ($j = 0$, uniquement des zéros) a pour probabilité $2^{-103}$ et disparaît complètement du graphique. Les séquences typiques ne sont ni les chaînes les plus probables ni les plus nombreuses : elles occupent l'étroite bande où le produit du nombre de chaînes par leur probabilité individuelle est maximal.

<!--en:d41f6833-->
L'ensemble typique est un puissant outil de démonstration, mais un piètre codeur pratique. L'indexer directement coûte $189$ bits pour chaque chaîne typique, soit $13$ bits au-dessus de $nH = 176.3$, tout en échouant sur environ un message sur cent. En comparaison, le codage arithmétique muni du vrai modèle est strictement sans perte et demande en moyenne moins de $nH + 2 = 178.3$ bits d'après l':eqref:`eq_mdl-arith-bound`. Ce qu'apporte l'ensemble typique, c'est une intuition géométrique : un long message reflète presque sûrement la vraie composition de la source, et environ $2^{nH}$ messages partagent cette composition.

<!--en:3d4f72a2-->
## Perplexité

<!--en:afae362e-->
En pratique, les modèles de langage expriment rarement leurs performances sous la forme d'une taille de fichier. Ils rapportent plutôt un unique indicateur mesuré sur du texte hors échantillon, la *perplexité*, qui n'est autre que la longueur de code étudiée dans cette section exprimée dans une autre unité.

<!--en:85ed9a5a-->
### La perplexité comme facteur de branchement

<!--en:a9e52b6f-->
Étant donné un texte composé de $n$ jetons et un modèle attribuant les probabilités du jeton suivant $q(\cdot \mid x_{<i})$, la perte logarithmique moyenne par jeton en nats et son exponentielle, la *perplexité* :cite:`Jelinek.Mercer.Bahl.ea.1977`, sont définies par

<!--en:74789041-->
Notée sans distributions en argument, $\textrm{CE}$ désigne la perte empirique du modèle sur ce texte particulier ; son espérance sur des textes tirés de la source coïncide avec l'entropie croisée entre la source et le modèle. La seconde expression montre que la perplexité est l'inverse de la moyenne géométrique des probabilités attribuées aux jetons observés. Comme présenté dans la :numref:`subsec_perplexity`, la perplexité s'interprète immédiatement comme un *facteur de branchement effectif* : un modèle répartissant uniformément sa probabilité sur $k$ jetons à chaque étape a une perplexité égale à $k$, tandis qu'un prédicteur parfait sur une suite déterministe a une perplexité égale à $1$.

<!--en:360635d7-->
Les résultats obtenus sur *The Time Machine* dans la :numref:`subsec_mdl-lm-compressor` illustrent concrètement cette interprétation à l'échelle des caractères. Un modèle totalement ignorant devinerait uniformément parmi les $27$ symboles, soit une perplexité de $27$. Apprendre les seules fréquences des lettres ramène la perplexité à $16.91$ (environ $17$ choix équiprobables par caractère), et exploiter trois caractères de contexte l'abaisse à $5.84$ : en moyenne, le modèle est à peu près aussi incertain quant au caractère suivant que vous l'êtes devant le lancer d'un dé à six faces. Remarquons que notre code calculait la perplexité comme $2$ élevé à la puissance du nombre de bits par caractère, alors que l':eqref:`eq_mdl-perplexity-def` utilise $e$ élevé au nombre de nats par caractère ; les deux expressions fournissent le même nombre, car $\textrm{PPL} = b^{\textrm{CE}_b}$ quelle que soit la base de logarithme $b$ (exercice :exref:`ex_mdl-information-theory-show-that-perplexity-does`).

<!--en:fd31f853-->
### Le plancher de perplexité

<!--en:8315cbe8-->
Tout comme la longueur de code ne peut descendre sous le débit d'entropie, la perplexité possède un plancher fondamental : pour une source stationnaire, la perplexité espérée vaut au moins $2^{H_{\textrm{rate}}}$. Comme $\textrm{CE}$ est mesurée en nats tandis que $H_{\textrm{rate}}$ dans l':eqref:`eq_mdl-entropy_rate` est exprimé en bits, un facteur $\ln 2$ assure la conversion entre les deux unités.

<!--en:d2952965-->
**Proposition (plancher de perplexité).** *Soient $X_1, \ldots, X_n$ tirés d'une source stationnaire, soit $q$ un modèle quelconque, et soient $\textrm{CE}$ et $\textrm{PPL}$ la perte empirique et la perplexité définies par l':eqref:`eq_mdl-perplexity-def` sur ce texte sous $q$. Alors*

<!--en:66160501-->
**Démonstration.** Fixons un préfixe quelconque $x_{<i}$. La perte espérée du modèle sur le jeton suivant sachant $x_{<i}$ est l'entropie croisée entre la vraie loi conditionnelle $p(\cdot \mid x_{<i})$ et $q(\cdot \mid x_{<i})$, qui est au moins égale à l'entropie conditionnelle de la source d'après l'inégalité de Gibbs. En prenant la moyenne sur les préfixes, il vient $\mathbb{E}[-\log q(X_i \mid X_{<i})] \geq \mathbb{E}[-\log p(X_i \mid
X_{<i})]$. Comme la log-probabilité d'une séquence se décompose selon $\log p(x_{1:n}) = \sum_i \log p(x_i \mid x_{<i})$, sommer sur $i$ puis diviser par $n$ conduit à $\mathbb{E}[\textrm{CE}] \geq \tfrac{\ln 2}{n} H(X_1, \ldots, X_n) \geq
H_{\textrm{rate}} \ln 2$, où la seconde inégalité résulte de la décroissance monotone de l'entropie par symbole des blocs. Enfin, la fonction $e^x$ étant convexe, l'inégalité de Jensen donne $\mathbb{E}[e^{\textrm{CE}}] \geq e^{\mathbb{E}[\textrm{CE}]}
\geq 2^{H_{\textrm{rate}}}$. $\blacksquare$

<!--en:57618e65-->
En résumé, aucun modèle ne peut être en moyenne moins perplexe que ne le permet l'aléa intrinsèque de la source. Pour fixer les ordres de grandeur, supposons qu'un texte ait un débit d'entropie d'un bit par caractère, valeur située dans la fourchette estimée par Shannon pour l'anglais. Aucun modèle opérant au niveau des caractères ne pourrait alors descendre sous une perplexité espérée de $2$, équivalente à un tirage à pile ou face équilibré par lettre, et la valeur de $5.84$ obtenue par notre modèle de comptage d'ordre $3$ demeurerait bien au-dessus de ce plancher. Sur du texte réel, ce plancher reste aussi incertain que le débit d'entropie lui-même, que nous ne connaissons qu'à travers des bornes supérieures.

<!--en:278754d0-->
Prenons garde au fait que la proposition minore une *espérance* ; la perplexité mesurée sur un unique texte court peut fort bien passer sous ce plancher. Reprenons notre source émettant `a` avec probabilité $0.9$, dont le plancher vaut $2^H = 1.38$. Même évaluée sous le vrai modèle, une chaîne de dix symboles obtient un score inférieur à $1.38$ dès qu'elle ne comporte aucun `b`, événement de probabilité $0.9^{10} = 35\%$. Même sur un long texte issu de cette source, la perplexité tombe encore sous $2^H$ près d'une fois sur deux, quoique d'une marge qui s'évanouit lorsque la longueur croît. Plus généralement, pour une source ergodique évaluée sous son vrai modèle, la perplexité d'un unique texte long converge vers $2^{H_{\textrm{rate}}}$ lorsque $n \to \infty$, propriété que nous admettons.

<!--en:9b221863-->
### Perplexité selon le segmenteur

<!--en:d878f4b9-->
Comme la perplexité est moyennée par jeton, sa valeur dépend directement du segmenteur employé : deux modèles ne peuvent donc être comparés par leur perplexité brute que s'ils partagent le même segmenteur. La :numref:`subsec_bits-per-byte` illustre cet écueil sur trois segmenteurs distincts et le résout en divisant la surprise totale par le nombre d'octets du texte. Dans le langage de la présente section, ce correctif reconvertit simplement la perplexité en une longueur de code rapportée à une unité fixe de texte brut. Un texte de $n_{\textrm{char}}$ caractères découpé en $n_{\textrm{tok}}$ jetons présente une longueur totale de code égale à $n_{\textrm{tok}} \log_2 \textrm{PPL}$ bits, ce qui donne

<!--en:917b7ae8-->
où le dénominateur ne dépend plus que du texte lui-même. Lorsque chaque caractère occupe un octet, comme dans notre texte à 27 symboles, le nombre de bits par caractère coïncide exactement avec le nombre de bits par octet utilisé dans le corps de l'ouvrage.

<!--en:ff43d975-->
Toutes les grandeurs étudiées dans cette section, de la longueur de code à la perplexité, reposent sur une exigence essentielle : tant l'encodeur que le décodeur doivent pouvoir évaluer explicitement la probabilité $q(x_i \mid x_{<i})$ attribuée par le modèle à chaque symbole. Lorsque deux distributions ne sont accessibles qu'à travers des échantillons, par exemple lorsqu'il s'agit de comparer les sorties d'un modèle génératif à des données réelles, aucun code de ce type n'est disponible. La :numref:`sec_mdl-divergences-distances` et la :numref:`sec_mdl-test-functions-transport` développent des outils permettant de comparer des distributions à partir des seuls échantillons.

<!--en:30ac03ff-->
## Résumé

<!--en:b533a5e5-->
La perte logarithmique d'un modèle s'identifie à une taille de fichier dès qu'on l'associe au bon code. Tout code préfixe opérant symbole par symbole doit arrondir chaque mot de code à un nombre entier de bits, ce qui place sa longueur espérée optimale entre $H_2(P)$ et $H_2(P) + 1$ bits. Le codage arithmétique lève cette pénalité par symbole en n'arrondissant qu'une seule fois par message : piloté par n'importe quel modèle de prédiction du symbole suivant, y compris un modèle de langage autorégressif, il compresse une séquence en sa surprise totale augmentée d'au plus deux bits. Sous un modèle désaccordé $Q$, la longueur espérée de code est l'entropie croisée $\textrm{CE}_2(P, Q)$, et la divergence KL mesure le surcoût induit par l'usage de $Q$ au lieu de $P$. Sur *The Time Machine*, un modèle adaptatif par comptage d'ordre $3$ compresse le texte à $2.55$ bits par caractère et surpasse `zlib`, tandis que l'ordre $4$ fait moins bien parce que les bits dépensés pour apprendre ses contextes plus rares pèsent davantage que l'économie procurée par le caractère supplémentaire, illustrant ainsi le principe de longueur minimale de description. Pour les sources stationnaires à mémoire, aucun code uniquement décodable ne peut descendre en moyenne sous le débit d'entropie $H_{\textrm{rate}}$ bits par symbole. Enfin, la perplexité n'est autre que l'exponentielle de cette longueur de code : elle joue le rôle de facteur de branchement effectif, obéit en espérance à la borne inférieure $2^{H_{\textrm{rate}}}$, et ne peut se comparer entre différents segmenteurs qu'après reconversion en bits par caractère ou en bits par octet.

<!--en:2294243a-->
## Exercices

<!--en:20e68d49-->
1. **Théorème de McMillan.** Un code est dit uniquement décodable si toute
   concaténation de mots de code ne peut être découpée que d'une seule manière.
    1. Montrez que le code $\{0, 01, 011\}$ est uniquement décodable sans être
       sans préfixe, et vérifiez qu'il satisfait l'inégalité de Kraft.
    1. Démontrez que tout code uniquement décodable vérifie l'inégalité de Kraft
       (:eqref:`eq_mdl-kraft`). Indication : développez
       $\big(\sum_i 2^{-\ell_i}\big)^m$ comme une somme portant sur toutes les suites de $m$
       mots de code de $2^{-(\textrm{total length})}$, puis regroupez ces suites
       selon leur longueur totale $L$, où $m \leq L \leq m \ell_{\max}$.
       L'unicité du décodage autorise au plus $2^L$ suites de longueur totale
       $L$, de sorte que la somme vaut au plus $m \ell_{\max}$. Prenez la racine $m$-ième et faites tendre
       $m \to \infty$.
   :exlabel:`ex_mdl-coding-compression-mcmillan`

<!--en:87c2f9b7-->
1. **Codes de Huffman.** L'algorithme de Huffman :cite:`Huffman.1952` construit un
   code préfixe en fusionnant de manière répétée les deux symboles les moins probables en
   un symbole unique affecté de la somme de leurs probabilités, puis en attribuant $0$ et $1$
   aux deux branches de chaque fusion.
    1. Appliquez-le à $P = (0.6, 0.3, 0.1)$ ainsi qu'à $(0.4, 0.3, 0.2, 0.1)$. Indiquez
       les longueurs des mots de code et la longueur espérée de chaque code, en regard
       du code de Shannon et de $H_2$.
    1. Démontrez que le code de Huffman possède la plus petite longueur espérée parmi tous
       les codes préfixes. Montrez d'abord que, dans un code optimal, $p_i > p_j$ implique
       $\ell_i \leq \ell_j$, et que les deux mots de code les plus longs ont la
       même longueur et peuvent être choisis frères dans l'arbre. Montrez ensuite
       que fusionner les deux symboles les moins probables $i, j$ ramène le
       problème à un alphabet comptant un symbole de moins avec
       $\mathbb{E}[\ell] = \mathbb{E}[\ell'] + p_i + p_j$, où $\ell'$
       désigne les longueurs du code fusionné. Concluez par récurrence.
       Indication : échangez deux mots de code et comparez les longueurs espérées.
    1. Pour la source émettant `a` avec probabilité $0.9$,
       montrez que tout code par symboles dépense au moins un bit par symbole. Codez ensuite
       des *paires* de symboles vues comme une source à quatre symboles à l'aide de l'algorithme
       de Huffman et vérifiez le débit de $0.645$ bit par symbole initial annoncé dans le texte. Faites
       de même pour des triplets. Comment l'écart à l'entropie se compare-t-il
       à la borne $1/n$ dans chaque cas ?
    1. Considérez le code par devinettes successives de longueurs
       $1, 2, \ldots, k-1, k-1$. Triez les probabilités selon
       $p_1 \geq \cdots \geq p_k$, et montrez que l'algorithme de Huffman peut
       renvoyer ces longueurs dès que $p_i \geq \sum_{j > i} p_j$ pour tout
       $i$, auquel cas ce code linéaire est un code préfixe optimal. La
       source $(0.4, 0.3, 0.2, 0.1)$ viole cette condition : le code par devinettes
       linéaires reste-t-il optimal pour elle ?
   :exlabel:`ex_mdl-coding-compression-huffman`

<!--en:8fbfa6d4-->
1. [code] **Codage arithmétique exact.** ● La procédure de rétrécissement d'intervalle de
   la :numref:`subsec_mdl-arithmetic-coding` stocke `lo` et `hi` sous forme
   de nombres à virgule flottante. Tirez un message de $n = 1000$ symboles valant chacun
   `a` avec probabilité $0.9$ et `b` sinon.
    1. Exécutez le rétrécissement en virgule flottante sur ce message avec le modèle
       $q(\texttt{a}) = 0.9$. Au bout de combien de symboles l'écart `hi - lo` s'écarte-t-il
       pour la première fois du produit des probabilités de plus de $0.1\%$,
       et au bout de combien de symboles s'annule-t-il ? Reliez ces deux réponses aux
       $53$ bits de mantisse d'un flottant double précision.
    1. Reprenez le rétrécissement en arithmétique rationnelle exacte (`fractions.Fraction`).
       Désignez un point de l'intervalle final comme le fait la cellule du texte, écrivez un
       décodeur rejouant le modèle pour reconstituer le message, puis comparez
       la longueur de code obtenue à la surprise du message ainsi qu'à
       $n H_2(0.9, 0.1)$.
    1. Encodez ce même message à l'aide du modèle désaccordé
       $q(\texttt{a}) = 0.7$. Comparez l'allongement du code à
       $n D_{\textrm{KL}}^{(2)}(P \| Q)$. Pourquoi ces deux valeurs diffèrent-elles sur
       une réalisation unique du message ?
   :exlabel:`ex_mdl-information-theory-exact-arithmetic-coding`

<!--en:79ac6bd0-->
1. [extended] **Compression adaptative par modèles de contexte.** ●● La fonction
   `adaptive_bits` du texte calcule une longueur complète de description au sens de
   l':eqref:`eq_mdl-mdl`, incluant le coût d'apprentissage du modèle.
   D'après l':eqref:`eq_mdl-arith-bound`, un codeur arithmétique piloté par ses
   prédictions dépense au plus deux bits supplémentaires. :citet:`Blier.Ollivier.2018`
   recourent à de tels codes préquentiels pour mesurer la longueur de description des réseaux
   profonds.
    1. Étendez l'expérience du texte à $m = 0, 1, \ldots, 8$. Pour chaque $m$,
       comparez la longueur de code adaptative à l'entropie croisée par caractère
       du modèle d'ordre $m$ dont les compteurs sont relevés sur le texte
       entier, ainsi qu'à `zlib`.
    1. Expliquez pourquoi la longueur de code adaptative passe par un minimum en fonction de $m$ tandis que
       l'entropie croisée du modèle ajusté sur tout le texte ne cesse de décroître. Quel ordre le principe
       MDL retient-il ? Quel terme de l':eqref:`eq_mdl-mdl` l'entropie croisée
       du modèle ajusté omet-elle ?
    1. Concevez un modèle adaptatif combinant des contextes de plusieurs ordres,
       par exemple en se repliant sur des contextes plus courts lorsqu'un contexte long
       compte peu d'observations. Présentez un tableau donnant le nombre de bits par caractère pour chaque variante
       testée, en regard de `zlib`, accompagné d'un paragraphe précisant le choix de conception
       qui a eu le plus d'impact.
   :exlabel:`ex_mdl-information-theory-adaptive-compression`

<!--en:47d4aee8-->
1. **Code en deux parties pour une pièce de monnaie.** ● Une suite $\mathcal{D}$ de $n$ lancers
   de pièce comporte $j$ piles, et l'on note $\hat\theta = j/n$. L'hypothèse
   $\mathcal{M}_0$ est celle de la pièce équilibrée : elle n'a aucun paramètre à décrire, et
   $L(\mathcal{D} \mid \mathcal{M}_0) = n$ bits. L'hypothèse
   $\mathcal{M}_1$ est celle d'une pièce de biais $\theta$. Son encodeur transmet le point
   $\theta_q$ le plus proche de $\hat\theta$ sur une grille de pas $\Delta$ dans
   $(0, 1)$, ce qui coûte $L(\mathcal{M}_1) = \log_2(1/\Delta)$ bits, sachant que le
   décodeur connaît $n$ et $\Delta$.
    1. Utilisez la décomposition de l':eqref:`eq_mdl-ce2-decomp` pour montrer que
       $L(\mathcal{D} \mid \mathcal{M}_1) = n H_2(\hat\theta, 1 - \hat\theta)
       + n D_{\textrm{KL}}^{(2)}(\hat\theta \,\|\, \theta_q)$, où la divergence KL
       est celle des lois de Bernoulli de paramètres correspondants.
       Exprimée en nats, cette divergence KL vaut au second ordre
       $(\theta_q - \hat\theta)^2 / \big(2\hat\theta(1 - \hat\theta)\big)$.
       Établissez ce développement et montrez que la longueur totale
       (:eqref:`eq_mdl-mdl`) associée à $\mathcal{M}_1$ dépasse
       $n H_2(\hat\theta, 1 - \hat\theta)$ d'au plus environ
       $\log_2(1/\Delta) + n\Delta^2 /
       \big(8\hat\theta(1 - \hat\theta) \ln 2\big)$ bits.
    1. Quel pas de grille $\Delta$ minimise cette borne ? Le décodeur doit connaître
       $\Delta$ avant de décoder $\theta_q$. Pourquoi le code ne peut-il donc pas
       utiliser directement ce minimiseur ? Montrez que le pas $\Delta = 1/\sqrt{n}$, qui
       ne dépend que de $n$, produit un surcoût de
       $\tfrac{1}{2}\log_2 n + O(1)$ bits tant que $\hat\theta$ demeure
       éloigné de $0$ et de $1$.
    1. Prenez $n = 1000$ et l'approximation
       $L(\mathcal{M}_1) + L(\mathcal{D} \mid \mathcal{M}_1) \approx
       n H_2(\hat\theta, 1 - \hat\theta) + \tfrac{1}{2}\log_2 n$ bits. Le
       texte a montré que $\mathcal{M}_1$ l'emporte de $24$ bits pour $j = 600$.
       Quelle hypothèse l'emporte pour $j = 520$ ? À quelle distance approximative de $n/2$ le nombre $j$ doit-il se situer pour que
       $\mathcal{M}_1$ l'emporte, et à combien d'écarts-types $\sqrt{n}/2$
       de $j$ sous l'hypothèse de la pièce équilibrée cela correspond-il ?
   :exlabel:`ex_mdl-information-theory-two-part-coin`

<!--en:729de451-->
1. **Débit d'entropie d'une chaîne à deux états.** Une chaîne de Markov sur $\{\texttt{a},
   \texttt{b}\}$ passe de `a` à `b` avec probabilité $0.1$ et de `b`
   à `a` avec probabilité $0.3$, et démarre dans sa loi
   stationnaire.
    1. Déterminez la loi stationnaire ainsi que $H(X_1)$ en bits.
    1. Montrez que $H(X_n \mid X_{n-1}) = \sum_s \pi_s H_2(r_s, 1 - r_s)$
       bits, où $\pi$ désigne la loi stationnaire et $r_s$ la probabilité
       de sortie de l'état $s$, et montrez que le débit d'entropie est égal à cette
       quantité. Calculez sa valeur numérique.
    1. Montrez que $\tfrac1n H(X_1, \ldots, X_n) = \tfrac1n\big(H(X_1) +
       (n-1) H_{\textrm{rate}}\big)$ et que cette moyenne décroît vers
       $H_{\textrm{rate}}$.
    1. Examinez deux cas limites. Lorsque les deux probabilités de sortie valent
       $\tfrac12$, la suite est i.i.d. et son débit vaut $1$ bit. Lorsqu'elles valent toutes deux
       $r$, le débit tend vers $0$ quand $r \to 0$,
       alors que $H(X_1)$ reste égal à $1$ bit. Que renseigne $H(X_1)$ sur la capacité
       de compression de la chaîne ?
    1. [code] Simulez $10^5$ pas de la première chaîne et codez-les à l'aide de la fonction
       `adaptive_bits` du texte aux ordres $0$, $1$ et $2$. Quels ordres
       atteignent le débit d'entropie, et vers quoi converge la longueur d'ordre $0$ ?
   :exlabel:`ex_mdl-coding-compression-markov-entropy-rate`

<!--en:5273ed94-->
1. [code] **Ensembles typiques et ensembles de forte probabilité.** ● Le code de
   la :numref:`subsec_mdl-aep` déclare typique une chaîne binaire de longueur $n = 200$
   issue d'une source de Bernoulli de paramètre $p = 0.3$ lorsque sa surprise par
   symbole s'écarte d'au plus $\delta = 0.1$ bit de l'entropie $H$ en bits. Il
   dénombre $2^{188.8}$ chaînes typiques, valeur comprise dans l'encadrement
   $0.989 \cdot 2^{156.3} \leq |A_\delta| \leq 2^{196.3}$ de la proposition AEP
   et nettement supérieure à $2^{nH} = 2^{176.3}$.
    1. Quelle est la chaîne la plus probable ? Calculez sa surprise par
       symbole et déterminez si elle est typique. Pourquoi cette chaîne n'a-t-elle
       aucune incidence sur la compression ?
    1. Soit $A$ l'ensemble typique et soit $B$ un ensemble quelconque de chaînes tel que
       $P(B) \geq 1 - \eta$. Montrez que
       $P(A \cap B) \geq 1 - \eta - P(A^c)$, et déduisez-en que
       $|B| \geq \big(1 - \eta - P(A^c)\big)\, 2^{n(H - \delta)}$.
    1. Le plus petit ensemble cumulant une probabilité d'au moins $0.9$ s'obtient en rassemblant les chaînes par
       probabilité décroissante. Regroupez les chaînes selon leur nombre
       $j$ de uns, comme le fait le code, et calculez $\tfrac{1}{n}\log_2$ du
       cardinal de cet ensemble pour $n = 200$, $1000$, $5000$ et $20000$.
       Comparez ces valeurs à $H$ ainsi qu'à $\tfrac{1}{n}\log_2 |A_\delta|$ pour les
       mêmes $n$. Lequel de ces deux ensembles croît comme $2^{nH}$, et pourquoi n'est-ce
       pas le cas de l'ensemble typique à $\delta$ fixé ?

   *Adapté de David Tse,
   [EE376A/Stats376A: Information Theory, Homework 2](https://web.stanford.edu/~kedart/ee376a_winter1617/hw2.pdf),
   problème 6.*
   :exlabel:`ex_mdl-information-theory-typical-sets`

<!--en:066c53fb-->
1. **Perplexité à travers différents segmenteurs.** La perplexité étant calculée par jeton, elle
   dépend de la manière dont un texte est découpé en jetons.
    1. Montrez que $b^{\textrm{CE}_b}$ conserve la même valeur quelle que soit la base de logarithme
       $b$, où $\textrm{CE}_b$ désigne l'entropie croisée par jeton exprimée dans
       les unités de la base $b$.
    1. Deux modèles de langage sont évalués sur un même texte de $10^6$
       caractères. Le segmenteur du modèle A le découpe en
       $2.5 \times 10^5$ jetons, et A atteint une perplexité par jeton de
       $20$. Le segmenteur du modèle B le découpe en $6.7 \times 10^5$
       jetons, et B atteint une perplexité par jeton de $8$. Convertissez ces deux
       résultats en bits par caractère à l'aide de l':eqref:`eq_mdl-bpc`. Lequel des deux modèles
       prédit le mieux le texte ?
    1. Supposons que le débit d'entropie du texte soit d'un bit par caractère,
       valeur comprise dans la fourchette estimée par :citet:`Shannon.1951` pour
       l'anglais. D'après l':eqref:`eq_mdl-ppl-floor`, la
       perplexité espérée par jeton vaut au moins $2^{H}$, où $H$ désigne le
       débit d'entropie par *jeton* exprimé en bits. Quelle est la plus petite perplexité qu'un
       modèle puisse atteindre en espérance avec le segmenteur de A, et avec
       celui de B ? À quelle distance de son plancher respectif se situe chaque modèle ?
    1. Expliquez en deux phrases pourquoi les deux perplexités ne peuvent pas être comparées
       directement alors que les deux valeurs en bits par caractère le peuvent.
   :exlabel:`ex_mdl-information-theory-show-that-perplexity-does`

<!--en:b609883f-->
[Discussions](https://d2l.discourse.group/t/36865)

<!--en:4f6d93c6-->
Codes, compression et perplexité<br>**codes préfixes · inégalité de Kraft · codage arithmétique · MDL · débit d'entropie · AEP · perplexité**

<!--en:df5ebabc-->
::: {.slide title="Pourquoi une meilleure prédiction donne-t-elle un fichier plus court ?"}

<!--en:d0ab186a-->
[Motivation et question centrale]{.kicker}

<!--en:689f618c-->
- **Compression de *The Time Machine* ($173{,}428$ caractères, $27$ symboles) :** l'ASCII brut occupe $8.00\text{ bpc}$, un code de longueur fixe sur 27 symboles prend $4.75\text{ bpc}$, `zlib -9` descend à $2.84\text{ bpc}$, et un minuscule modèle adaptatif d'ordre 3 sur caractères atteint **$2.55\text{ bpc}$**.

<!--en:b174d907-->
- **Prédiction = compression :** tout modèle causal $q(x_i \mid x_{<i})$ couplé à un codeur arithmétique stocke $n$ symboles en $-\sum_{i=1}^n \log_2 q(x_i \mid x_{<i}) + 2$ bits.

<!--en:4d3f989f-->
::: {.slide title="Codes sans préfixe et arbres binaires de codage"}

<!--en:4082f2e0-->
[Décodage sans ambiguïté]{.kicker}

<!--en:762adc7f-->
Comment un récepteur peut-il découper un flux binaire concaténé sans caractère délimiteur entre les symboles ?

<!--en:7e11e393-->
- **Garantie sans préfixe :** un code par symboles est *sans préfixe* si aucun mot de code n'est le préfixe d'un autre. Sous $\{0, 10, 110, 111\}$, le flux `110010111` se découpe de façon unique et instantanée en `110|0|10|111`.

<!--en:51955d5f-->
- **Géométrie de l'arbre binaire :** chaque mot de code de longueur $\ell_i$ occupe une feuille de profondeur $\ell_i$ et élague tous ses descendants, consommant une fraction $2^{-\ell_i}$ de l'arbre binaire complet.

<!--en:a2687b4e-->
- **Saturation de l'arbre :** les longueurs $(1, 2, 3, 3)$ consomment $\tfrac12 + \tfrac14 + \tfrac18 + \tfrac18 = 1$, sans laisser aucune feuille inutilisée.

<!--en:096af2be-->
::: {.slide title="Inégalité de Kraft : démonstration par intervalles dyadiques"}

<!--en:85a58c15-->
[Existence des codes préfixes]{.kicker}

<!--en:7c474ad8-->
Un code binaire sans préfixe de longueurs entières $\ell_1, \ldots, \ell_k$ existe si et seulement si :

<!--en:efb0a4e8-->
- **Condition nécessaire ($\Rightarrow$) :** le mot de code $c$ de longueur $\ell$ s'identifie à l'intervalle dyadique $[0.c, 0.c + 2^{-\ell}) \subset [0, 1)$. Sans préfixe $\iff$ intervalles disjoints $\implies$ largeur totale $\le 1$.

<!--en:ce01114c-->
- **Condition suffisante ($\Leftarrow$) :** trier $\ell_1 \le \cdots \le \ell_k$ et juxtaposer les largeurs $2^{-\ell_i}$ de gauche à droite ; chaque extrémité gauche $s_i$ est un multiple entier de $2^{-\ell_i}$.

<!--en:47480ced-->
::: {.slide title="Les longueurs optimales de mots de code égalent la surprise"}

<!--en:8f19752f-->
[Calcul par multiplicateur de Lagrange]{.kicker}

<!--en:2d4b40a7-->
Étant donné des probabilités $P = (p_1, \ldots, p_k)$, quelles longueurs minimisent la longueur espérée $\mathbb{E}[\ell] = \sum_{i=1}^k p_i \ell_i$ sous la contrainte de budget de Kraft $\sum_{i=1}^k 2^{-\ell_i} = 1$ ?

<!--en:b0b1fca3-->
- **Relaxation continue par multiplicateur de Lagrange :** dériver le lagrangien $\sum_i p_i \ell_i + \lambda(\sum_i 2^{-\ell_i} - 1)$ par rapport à $\ell_i$ donne $p_i - \lambda (\ln 2) 2^{-\ell_i} = 0$, soit $2^{-\ell_i} \propto p_i$. Sommer sur $i$ impose $2^{-\ell_i} = p_i$ :
  $$\ell_i^* = \log_2 \frac{1}{p_i}, \qquad \mathbb{E}[\ell^*] = \sum_{i=1}^k p_i \log_2 \frac{1}{p_i} = H_2(P)$$

<!--en:40fd5b07-->
- **Arrondi entier (code de Shannon) :** de vrais mots de code exigent des longueurs entières. Arrondir chaque longueur idéale à l'entier supérieur donne les **longueurs de Shannon** $\ell_i = \lceil \log_2(1/p_i) \rceil$, qui vérifient automatiquement $2^{-\ell_i} \le p_i$ et satisfont le test de Kraft ($\sum_i 2^{-\ell_i} \le \sum_i p_i = 1$).

<!--en:c27ed736-->
::: {.slide title="L'encadrement fondamental par l'entropie des codes préfixes"}

<!--en:a472bb1d-->
[Bornes de codage de source de Shannon]{.kicker}

<!--en:1d4dbac1-->
En notant $Z = \sum_i 2^{-\ell_i} \le 1$ le budget de Kraft dépensé et $q_i = 2^{-\ell_i}/Z$ la distribution implicite, la longueur espérée se décompose en trois termes :

<!--en:62fad30a-->
- **Encadrement de Shannon :** choisir $\ell_i = \lceil \log_2(1/p_i) \rceil < \log_2(1/p_i) + 1$ garantit $H_2(P) \le \mathbb{E}_P[\ell] < H_2(P) + 1$.

<!--en:a328b4e4-->
::: {.slide title="Codes de Shannon face aux codes de Huffman et plancher de 1 bit"}

<!--en:2f633b76-->
[Codes par symboles optimaux]{.kicker}

<!--en:1d6955b0-->
- **Fusion gloutonne de Huffman :** fusionne itérativement les deux symboles les plus rares de sorte que $Z = 1$, abaissant la longueur espérée sur $P = (0.6, 0.3, 0.1)$ de $1.60$ bit (Shannon) à $1.40$ bit ($H_2 = 1.295$).

<!--en:a0afcaaa-->
- **Le mur de 1 bit par symbole :** comme tout mot de code vérifie $\ell_i \ge 1$, *aucun code par symboles* ne peut descendre sous $1.00$ bit/symbole, même lorsque $P(\texttt{a}) = 0.9$ a une entropie $H_2(P) = 0.469$ bit.

<!--en:9f056d36-->
::: {.slide title="Codes désaccordés : l'entropie croisée est une longueur de fichier"}

<!--en:21aa5e6d-->
[Coder sous un modèle Q]{.kicker}

<!--en:809fc5c0-->
Lorsqu'on construit un code de Shannon $\ell_i = \lceil \log_2(1/q_i) \rceil$ à partir d'un modèle $Q$ et qu'on l'applique à des données issues de $P$, sa longueur espérée est encadrée par l'entropie croisée $\textrm{CE}_2(P, Q) = H_2(P) + D_{\textrm{KL}}^{(2)}(P \| Q)$ :

<!--en:0fe7bec0-->
::: {.slide title="Codage arithmétique : un intervalle pour tout le message"}

<!--en:76c9b6ec-->
[Codes de flux]{.kicker}

<!--en:90fe86e4-->
Le **codage arithmétique** atteint l'efficacité du codage par blocs sans table de correspondance en associant à la volée un message complet de $n$ symboles $x_{1:n}$ à un sous-intervalle de $[0, 1)$ de largeur $w = \prod_{i=1}^n q(x_i \mid x_{<i})$ :

<!--en:398c375a-->
- À l'étape $i$, l'encodeur subdivise l'intervalle courant $[lo, hi)$ proportionnellement à $q(\cdot \mid x_{<i})$ et conserve la tranche associée au symbole observé $x_i$.

<!--en:e07c8192-->
::: {.slide title="La borne de surcoût de deux bits du codage arithmétique"}

<!--en:ad3980ce-->
[Sélection d'un intervalle dyadique]{.kicker}

<!--en:be3a9948-->
Pour désigner un intervalle dyadique $[m 2^{-\ell}, (m+1)2^{-\ell})$ entièrement contenu dans $[lo, hi)$ de largeur $w = \prod_{i=1}^n q(x_i \mid x_{<i})$, il suffit de poser $\ell = \lceil\log_2(1/w)\rceil + 1$ ($2^{-\ell} \le w/2$) :

<!--en:5b3e0420-->
- **Arrondi amorti :** l'arrondi n'a lieu *qu'une seule fois* pour le message entier, de sorte que le surcoût par symbole $2/n \to 0$ lorsque $n \to \infty$.

<!--en:b6ea2d63-->
::: {.slide title="Le codage arithmétique en code : 6 bits contre 13 bits"}

<!--en:c8d0d138-->
[Démonstration pratique]{.kicker}

<!--en:d18a834c-->
Sur le message de 10 symboles `aaaaaaaaba` ($4.69$ bits de surprise sous $q(\texttt{a}) = 0.9$), le codage arithmétique produit le mot de code de 6 bits `011001`, tandis que le codage de Shannon symbole par symbole dépense 13 bits :

<!--en:ee2c364b-->
**Écueil système (soupassement flottant sur 53 bits) :** en double précision IEEE-754 naïve (`float64`), l'écart `hi - lo` subit un soupassement vers zéro après $\sim 100$ symboles. Les codeurs de production utilisent des registres entiers de largeur fixe et émettent au fur et à mesure les bits de tête dès que `lo` et `hi` coïncident sur leur bit de poids fort.

<!--en:8929d7fa-->
::: {.slide title="Tout modèle de langage autorégressif est un compresseur"}

<!--en:12794386-->
[Modèles adaptatifs et préentraînés]{.kicker}

<!--en:0002b5ce-->
Comme le codage arithmétique ne requiert que les probabilités du symbole suivant $q(\cdot \mid x_{<i})$, *tout* prédicteur causal (d'une table de n-grammes à un LLM à transformeur) devient un compresseur sans perte :

<!--en:a8a09d86-->
- **Modèle adaptatif par comptage d'ordre $m$ :** prédit le caractère $x_i$ à partir du contexte des $m$ caractères précédents $s = x_{i-m:i}$ à l'aide de compteurs cumulés lissés par ajout de $\tfrac12$ (Krichevsky-Trofimov, $k = 27$) :
  $$q(x \mid s) = \frac{c(s, x) + 1/2}{c(s) + k/2}$$

<!--en:da253bdd-->
- **Surcoût nul de transmission des paramètres :** les compteurs sont mis à jour *après* le codage de chaque caractère, de sorte que le décodeur maintient exactement les mêmes compteurs en parallèle sans recevoir de table d'en-tête.

<!--en:9243f885-->
::: {.slide title="Tout modèle de langage autorégressif est un compresseur (suite)"}

<!--en:12794386-2-->
[Modèles adaptatifs et préentraînés]{.kicker}

<!--en:288fbc5c-->
::: {.slide title="Compresser The Time Machine : le compromis de contexte"}

<!--en:34ccdfa8-->
[Banc d'essai empirique de compression]{.kicker}

<!--en:1e616775-->
Évaluer des longueurs de contexte adaptatives $m \in \{0, 1, 2, 3, 4\}$ sur *The Time Machine* ($173{,}428$ caractères) met en évidence un compromis biais-variance lié au rodage :

<!--en:5b055b1d-->
- **Pourquoi l'ordre 3 l'emporte ($2.55$ bpc contre $2.84$ bpc pour `zlib`) :** trois caractères captent les morphèmes anglais tout en apparaissant assez souvent pour alimenter rapidement les compteurs ; l'ordre 4 ($27^4 \approx 530{,}000$ contextes) gaspille davantage de bits à roder des contextes rares que le 4e caractère n'en économise.

<!--en:29e69773-->
::: {.slide title="Les LLM préentraînés comme compresseurs universels"}

<!--en:991563eb-->
[Compromis paramétrique face à l'adaptatif]{.kicker}

<!--en:f3e3782d-->
- **LLM figé de 70 milliards de paramètres + codeur arithmétique (Delétang et al., 2023) :** compresse des patchs bruts d'ImageNet à **$43.4\%$** (battant les $58.5\%$ de PNG) et l'audio LibriSpeech à **$16.4\%$** (battant les $30.3\%$ de FLAC).

<!--en:ae9fa077-->
- **Revers du MDL en deux parties :** si le récepteur ne dispose pas déjà des $140\text{ GB}$ de poids ($2$ octets/paramètre), transmettre le modèle gonfle un jeu de données de $1\text{ GB}$ à $>14{,}000\%$.

<!--en:9fa1a219-->
::: {.slide title="Longueur minimale de description (MDL) et critère BIC"}

<!--en:b190758a-->
[Le rasoir d'Occam mesuré en bits]{.kicker}

<!--en:780a8e39-->
Le principe de **longueur minimale de description (MDL)** sélectionne le modèle $\mathcal{M}$ minimisant la taille totale du fichier en deux parties :

<!--en:0952e315-->
- **Règle BIC ($\tfrac12\log_2 n$ bits/paramètre) :** l'incertitude empirique sur un paramètre variant en $1/\sqrt{n}$, une grille de taille $\sqrt{n}$ coûte $\approx 5$ bits pour $n = 1{,}000$.

<!--en:8d8779eb-->
- **Avantage du code préquentiel adaptatif :** ne paie que pour les contextes qui apparaissent réellement dans le flux textuel.

<!--en:dbed82b7-->
::: {.slide title="Débit d'entropie des sources stationnaires à mémoire"}

<!--en:1b5f9ef6-->
[Limite fondamentale pour les séquences]{.kicker}

<!--en:2858e40b-->
Pour un processus stochastique stationnaire $X_1, X_2, \ldots$ doté de mémoire, le plancher fondamental de compression par symbole est le **débit d'entropie** :

<!--en:daacc86c-->
- **Décroissance monotone avec le contexte :** d'après la règle de chaînage $H(X_{1:n}) = \sum_{i=1}^n H(X_i \mid X_{<i})$ et le fait que conditionner n'augmente jamais l'entropie, $H(X_n \mid X_{<n})$ ainsi que sa moyenne de Cesàro $\frac{1}{n}H(X_{1:n})$ décroissent de manière monotone vers $H_{\textrm{rate}}$.

<!--en:1072edcf-->
- **Exemple d'une chaîne de Markov persistante :** soit $X_n \in \{\texttt{a}, \texttt{b}\}$ restant dans son état courant avec probabilité $0.9$ et basculant avec probabilité $0.1$. Par symétrie, la loi marginale est uniforme ($H(X_1) = 1\text{ bit}$), mais sachant $X_{n-1}$ l'entropie de transition vaut $H_{\textrm{rate}} = H(X_n \mid X_{n-1}) = H_2(0.9, 0.1) = 0.469\text{ bits/symbol}$.

<!--en:c1efbf3f-->
::: {.slide title="Atteindre et encadrer le débit d'entropie"}

<!--en:df413568-->
[Échelle de compression de l'anglais]{.kicker}

<!--en:da818ec5-->
- **Plancher fondamental :** aucun code par blocs uniquement décodable ne peut descendre en moyenne sous $H_{\textrm{rate}}$ bits/symbole, tandis que le codage arithmétique piloté par le vrai modèle conditionnel atteint $\frac{1}{n}H(X_{1:n}) + \frac{2}{n} \to H_{\textrm{rate}}$.

<!--en:5d175a70-->
- **Progression sur l'anglais ($\textrm{PPL} = 2^{\textrm{bpc}}$) :** passe du modèle uniforme à $4.75\text{ bpc}$ ($\textrm{PPL} = 27$) au modèle unigramme à $4.08\text{ bpc}$, à `zlib` ($2.84\text{ bpc}$), à l'ordre 3 ($2.55\text{ bpc}$, $\textrm{PPL} = 5.84$), à un modèle neuronal ($1.73\text{ bpc}$) et aux bornes humaines de Shannon de $0.6\text{–}1.3\text{ bpc}$ ($\textrm{PPL} \approx 1.5\text{–}2.5$).

<!--en:2b047ccb-->
::: {.slide title="Propriété d'équipartition asymptotique (AEP)"}

<!--en:e40900fb-->
[Séquences typiques]{.kicker}

<!--en:e5ccdfce-->
Pour des tirages i.i.d. $X_1, \ldots, X_n \sim P$ d'entropie binaire $H = H_2(P)$, la loi faible des grands nombres entraîne $-\frac{1}{n}\log_2 P(X_{1:n}) = -\frac{1}{n}\sum_{i=1}^n \log_2 P(X_i) \xrightarrow{P} H$. **L'ensemble typique** au seuil de tolérance $\delta > 0$ vérifie :

<!--en:bdf53575-->
- **1. Concentration ($P(A_\delta) \to 1$) :** la quasi-totalité de la masse de probabilité se concentre dans $A_\delta$ lorsque $n \to \infty$.

<!--en:bb0eafb6-->
- **2. Équipartition de la probabilité :** toute séquence typique $x_{1:n} \in A_\delta$ a une probabilité encadrée selon $2^{-n(H+\delta)} < P(x_{1:n}) < 2^{-n(H-\delta)}$.

<!--en:76f57354-->
- **3. Cardinalité exponentielle ($|A_\delta| \approx 2^{nH}$) :** sommer ces bornes sur $A_\delta$ donne $(1-\eta)2^{n(H-\delta)} \le |A_\delta| \le 2^{n(H+\delta)}$, prouvant qu'indexer $A_\delta$ demande $n(H+\delta)$ bits tandis que tout code de longueur fixe de débit $R < H$ échoue avec une probabilité $\to 1$.

<!--en:4278d2c7-->
::: {.slide title="Les séquences typiques ne sont pas les plus probables"}

<!--en:8753fe86-->
[Géométrie de l'ensemble typique]{.kicker}

<!--en:2d164132-->
Pour $n = 200$ bits i.i.d. suivant la loi $\textrm{Bernoulli}(0.3)$ ($H = 0.881\text{ bits}$, $nH = 176.3\text{ bits}$, $\delta = 0.1$), une sommation binomiale exacte dénombre l'ensemble typique ($44 \le j \le 76$ uns) :

<!--en:1e5a55c1-->
::: {.slide title="Séparer la masse de probabilité du nombre de chaînes"}

<!--en:f2c792d9-->
[Visualiser la concentration AEP]{.kicker}

<!--en:2501cbeb-->
Pourquoi l'ensemble typique se concentre-t-il autour de $j = np = 60$ uns plutôt qu'en $j = 0$ ou en $j = 100$ ?

<!--en:69b2c525-->
- **Chaîne la plus probable ($j = 0$, uniquement des zéros) :** a une probabilité individuelle de $0.7^{200} = 2^{-103}$, mais il n'existe que $\binom{200}{0} = 1$ telle chaîne ; elle est donc totalement atypique ($0.515\text{ bits/symbol} \notin H \pm \delta$).

<!--en:8c6494e7-->
- **Chaînes les plus nombreuses ($j = 100$ uns) :** il existe $\binom{200}{100} = 2^{195.9}$ chaînes, mais chacune a une probabilité infime de $2^{-225}$, pour un total de $2^{-29}$.

<!--en:8b53fb2f-->
- **Bande typique ($j \approx 60$) :** le produit $\binom{n}{j} p^j (1-p)^{n-j}$ culmine là où $2^{172.2}$ chaînes portent chacune une probabilité $\approx 2^{-176.3}$.

<!--en:00b96ff0-->
::: {.slide title="La perplexité est l'exponentielle d'une longueur de code"}

<!--en:577fed3b-->
[Évaluation des modèles de langage]{.kicker}

<!--en:4828e5e6-->
Les modèles de langage expriment leur perte d'entropie croisée hors échantillon $\textrm{CE} = -\frac{1}{n}\sum_{i=1}^n \log q(x_i \mid x_{<i})$ par son exponentielle, la **perplexité** :

<!--en:ac23732f-->
- **Invariance par rapport à la base :** comme $e^{\textrm{CE}} = 2^{\textrm{CE}/\ln 2} = b^{\textrm{CE}_b}$, la perplexité est identique que la perte soit calculée en nats ou en bits.

<!--en:9f63982f-->
- **Facteur de branchement effectif :** un modèle répartissant uniformément la probabilité sur $k$ jetons plausibles à chaque étape vérifie $\textrm{CE}_2 = \log_2 k$ bits et $\textrm{PPL} = k$ ; un prédicteur déterministe parfait a $\textrm{PPL} = 1$.

<!--en:f398a658-->
- **Interprétation sur *The Time Machine* :** un contexte d'ordre 3 ramène l'incertitude sur le caractère suivant de $27$ possibilités à un facteur de branchement effectif de $5.84$ (comparable au lancer d'un dé à six faces par caractère).

<!--en:d33fea00-->
::: {.slide title="Le plancher de perplexité espérée : 2 à la puissance du débit"}

<!--en:40fb7551-->
[Démonstration par Gibbs et Jensen]{.kicker}

<!--en:f9390466-->
Jusqu'où la perplexité espérée peut-elle descendre sur des séquences issues d'une source stationnaire de débit d'entropie $H_{\textrm{rate}}$ bits/jeton ?

<!--en:0096fb46-->
**Proposition (plancher de perplexité) :** pour toute source stationnaire $P$ et tout modèle autorégressif $q$, $\mathbb{E}[\textrm{CE}] \ge H_{\textrm{rate}} \ln 2$ et $\mathbb{E}[\textrm{PPL}] = \mathbb{E}[e^{\textrm{CE}}] \ge 2^{H_{\textrm{rate}}}$.

<!--en:43fbbe6b-->
- **Étape 1 (inégalité de Gibbs ponctuelle) :** conditionnellement au préfixe $x_{<i}$, la perte espérée du modèle est au moins égale à la vraie entropie conditionnelle : $\mathbb{E}[-\log q(X_i \mid X_{<i})] \ge \mathbb{E}[-\log p(X_i \mid X_{<i})]$.

<!--en:72cc6028-->
- **Étape 2 (règle de chaînage et stationnarité) :** moyenner sur $i = 1, \ldots, n$ donne $\mathbb{E}[\textrm{CE}] \ge \frac{\ln 2}{n}H(X_{1:n}) \ge H_{\textrm{rate}} \ln 2$.

<!--en:4276a7d9-->
- **Étape 3 (inégalité de Jensen pour la fonction convexe $e^x$) :** $\mathbb{E}[\textrm{PPL}] = \mathbb{E}[e^{\textrm{CE}}] \ge e^{\mathbb{E}[\textrm{CE}]} \ge e^{H_{\textrm{rate}}\ln 2} = 2^{H_{\textrm{rate}}}$. $\blacksquare$
  *(Attention : la borne porte sur l'espérance $\mathbb{E}[\textrm{PPL}]$ ; une chaîne chanceuse de 10 caractères composée uniquement de $\texttt{a}$ sous $P(\texttt{a})=0.9$ descend sous $2^H = 1.38$ avec une probabilité de $0.9^{10} = 35\%$.)*

<!--en:6fb1241a-->
::: {.slide title="Comparer la perplexité entre différents segmenteurs"}

<!--en:e07cd0b7-->
[Écueil système : granularité des jetons]{.kicker}

<!--en:0f533f6e-->
Comme la perplexité est définie *par jeton*, des modèles dotés de vocabulaires différents doivent être comparés en **bits par caractère (bpc)** ou en **bits par octet (bpb)** :

<!--en:0c22ecff-->
- **Sous-mots larges face aux caractères fins ($10^6$ caractères) :** le modèle A ($2 \times 10^5$ jetons, $\textrm{PPL} = 32$) atteint **$1.00\text{ bpc}$**, battant le modèle B ($5 \times 10^5$ jetons, $\textrm{PPL} = 8$, **$1.50\text{ bpc}$**) de $33\%$ malgré une perplexité par jeton $4\times$ supérieure.

<!--en:f8bc10e9-->
::: {.slide title="Vérification des acquis : codes préfixes, AEP et perplexité"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:2c6482d1-->
Vérifier la maîtrise du codage de source et de l'évaluation des modèles de langage :

<!--en:926f8480-->
1. **Longueurs de Shannon face à Huffman :** pour $P = (0.6, 0.3, 0.1)$ ($H_2(P) = 1.295$ bit), quelles longueurs de mots de code et quelle longueur espérée la règle de Shannon produit-elle en comparaison de l'algorithme de Huffman ?

<!--en:08481864-->
2. **Indexation de l'ensemble typique face au codage arithmétique :** pour $n = 200$ tirages selon $\textrm{Bernoulli}(0.3)$ ($nH = 176.3$ bits), indexer l'ensemble typique à $\delta = 0.1$ ($2^{188.8}$ chaînes) coûte $189$ bits. Comment le codage arithmétique se compare-t-il en longueur espérée et en taux d'échec ?

<!--en:c24a41ca-->
3. **Référence uniforme sur le vocabulaire :** un LLM fraîchement initialisé attribue la probabilité uniforme $1/50{,}000$ à chaque jeton de son vocabulaire. Quelles sont sa perplexité et sa perte en bits par jeton ainsi qu'en nats par jeton ?

<!--en:557b98b6-->
**Réponses :**

<!--en:2ab0d8b7-->
1. **Codes par symboles :** Shannon arrondit les surprises $(0.74, 1.74, 3.32)$ à l'entier supérieur $(1, 2, 4)$, soit $\mathbb{E}[\ell] = 1.60\text{ bits}$ ($Z = 0.8125$). Huffman fusionne les deux symboles les plus rares pour obtenir $(1, 2, 2)$, soit $\mathbb{E}[\ell] = 1.40\text{ bits}$ ($Z = 1$).

<!--en:a976e473-->
2. **AEP face au codage arithmétique :** indexer $A_{0.1}$ dépense $189\text{ bits}$ ($12.7$ bits au-dessus de $nH$) et échoue sur les $1.1\%$ de messages hors de $A_{0.1}$ ; le codage arithmétique est strictement sans perte sur *tous* les messages et demande en moyenne moins de $nH + 2 = 178.3\text{ bits}$.

<!--en:1859996f-->
3. **LLM uniforme :** $\textrm{PPL} = 50{,}000$ (le facteur de branchement) ; la perte vaut $\log_2 50{,}000 \approx 15.61\text{ bits/token}$ ou $\ln 50{,}000 \approx 10.82\text{ nats/token}$.

<!--en:fa34cf5b-->
::: {.slide title="Résumé : codage de source et métriques de compression"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:8dfa436a-->
| Concept / méthode | Formule / borne mathématique | Surcoût par symbole | Rôle en apprentissage profond et compression |

<!--en:afb4b1b8-->
| **Inégalité de Kraft** | $\sum_{i=1}^k 2^{-\ell_i} \le 1$ | Budget exact d'arbre / dyadique | Condition nécessaire et suffisante pour les codes préfixes / uniquement décodables |

<!--en:e49b6b9d-->
| **Code par symboles de Shannon** | $\ell_i = \lceil \log_2(1/q_i) \rceil$ | $\textrm{CE}_2(P, Q) \le \mathbb{E}_P[\ell] < \textrm{CE}_2 + 1$ | Relie l'entropie croisée et la divergence KL à la longueur des mots de code |

<!--en:ee889380-->
| **Codage arithmétique** | Sous-intervalle de largeur $w = \prod_i q(x_i \mid x_{<i})$ | $< \frac{2}{n}$ bits/symbole ($\le 2$ bits au total) | Transforme tout LLM autorégressif en compresseur universel |

<!--en:4be452fc-->
| **Principe MDL** | $\min_{\mathcal{M}}[L(\mathcal{M}) + L(\mathcal{D} \mid \mathcal{M})]$ | $\approx \frac{1}{2}\log_2 n$ bits par paramètre (BIC) | Pénalise directement en bits le surapprentissage des contextes ou paramètres |

<!--en:3d1e9406-->
| **Débit d'entropie** | $H_{\textrm{rate}} = \lim_{n\to\infty} H(X_n \mid X_{<n})$ | Plancher irréductible des suites stationnaires | Limite fondamentale de compression d'une langue ($\approx 1$ bpc) |

<!--en:d05d501a-->
| **Perplexité et BPC** | $\textrm{PPL} = e^{\textrm{CE}} = 2^{\textrm{CE}_2}$, $\textrm{bpc} = \frac{n_{\textrm{tok}}}{n_{\textrm{char}}}\log_2 \textrm{PPL}$ | $\mathbb{E}[\textrm{PPL}] \ge 2^{H_{\textrm{rate}}}$ | Évalue les LLM ; le $\textrm{bpc}$ normalise entre différents segmenteurs |
