<!--en:7d2738dd-->
# Décodage et génération

<!--en:08fb384c-->
Jusqu'ici dans ce chapitre, nous avons évalué les modèles de langage uniquement sur leur capacité à attribuer des probabilités au jeton suivant. Pour *générer* du texte, cependant, un modèle doit également sélectionner à chaque pas un jeton concret dans sa distribution prédite, et ce choix pèse bien plus qu'on ne pourrait l'imaginer : des règles de sélection différentes amènent exactement le même modèle à produire des textes radicalement différents. Dans la :numref:`sec_rnn-scratch`, nous avons vu la règle la plus simple échouer : choisir de manière gloutonne l'unique jeton le plus probable à chaque pas enferme rapidement le générateur dans des boucles répétitives. Comment transformer alors des distributions du jeton suivant en un texte fluide ?

<!--en:783cf422-->
L'algorithme qui convertit une suite de distributions du jeton suivant en jetons de sortie s'appelle le *décodage* :cite:`Graves.2013,Holtzman.Buys.Du.ea.2020`, et les stratégies de décodage se répartissent en deux grandes familles. Les algorithmes de *maximisation* recherchent une séquence de sortie dotée d'une probabilité jointe élevée selon le modèle, tandis que les algorithmes d'*échantillonnage* tirent chaque jeton de façon stochastique après avoir remodelé ou élagué la queue peu fiable de la distribution. Dans cette section, nous développons et comparons tour à tour ces deux familles. Point essentiel, chaque règle de décodage n'interagit avec le modèle de langage qu'à travers sa distribution du jeton suivant, si bien que les algorithmes construits ici s'appliquent tels quels à tout modèle de langage autorégressif, qu'il s'agisse d'un RNN, d'un modèle à espace d'états ou d'un transformeur.

<!--en:bb75ee22-->
## Le problème du décodage

<!--en:e8bcff04-->
Un modèle de langage entraîné fournit des distributions conditionnelles du jeton suivant : pour tout préfixe $x_{<t} = x_1, \ldots, x_{t-1}$, il produit $P(x_t \mid x_{<t})$, et d'après la règle de la chaîne des probabilités (:numref:`sec_sequence`), ces lois conditionnelles définissent la probabilité jointe de toute séquence complète via $P(x_1, \ldots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_{<t})$.

<!--en:1d6d7b00-->
Le décodage pose le problème inverse : étant donné ces lois conditionnelles, quelle séquence devons-nous émettre ? À première vue, rechercher la séquence *la plus probable* semble être l'objectif évident, mais la maximisation exacte est totalement hors de portée. Sur un vocabulaire $\mathcal{V}$ et un horizon $T$, il existe $|\mathcal{V}|^T$ suites possibles : pour notre vocabulaire de 1027 jetons et une suite de 50 jetons, cela représente $1027^{50} > 10^{150}$ candidats, bien au-delà de tout ce qu'il serait possible d'énumérer. Tout décodeur utilisable en pratique ne peut donc explorer qu'une infime tranche de l'arbre de recherche, en décidant à chaque pas quels préfixes conserver.

<!--en:2c25784d-->
Même si une recherche exacte était réalisable, l'unique séquence de probabilité maximale n'est souvent *pas* celle que nous souhaitons obtenir. Lorsqu'une tâche n'admet qu'une bande étroite de sorties correctes, comme la transcription vocale ou la traduction d'une phrase technique, rechercher une séquence de haute probabilité fonctionne bien. En revanche, lorsque de nombreuses suites sont tout aussi valables, comme dans le dialogue ou l'écriture créative, chaque suite individuelle ne porte nécessairement qu'une masse de probabilité infime, puisqu'un modèle bien calibré répartit la probabilité entre de multiples trajectoires plausibles. Forcer le modèle à retenir l'unique chemin le plus probable détruit cette variété naturelle, tandis que l'échantillonnage la préserve en tirant directement selon la distribution apprise.

<!--en:020919dc-->
La :numref:`fig_decoding-taskmap` organise les stratégies de décodage selon cette ligne de partage. Les méthodes de maximisation (décodage glouton et recherche en faisceau) demeurent le choix de référence pour les tâches contraintes admettant peu de sorties valides, tandis que les méthodes d'échantillonnage enrichies d'un réglage de température ou d'une troncature constituent le choix par défaut en génération ouverte.

<!--en:9442431c-->
![Deux familles de règles de décodage. La recherche de séquences de haute probabilité convient aux tâches admettant peu de sorties acceptables ; l'échantillonnage préserve la diversité en génération ouverte.](../img/mdl-rnn-decoding-taskmap.svg)

<!--en:2dec320f-->
### Un modèle à décoder

<!--en:2949d534-->
Pour nos expériences, nous utilisons le modèle de langage RNN concis de la :numref:`sec_rnn-concise` : des plongements de dimension 512, 128 unités cachées, du dropout à la fois sur les plongements et sur les états cachés, et une couche de sortie sur les 1027 jetons BPE de *The Time Machine*. Commençons par charger les fenêtres d'entraînement et de validation de 32 jetons depuis `d2l.TimeMachine`.

<!--en:534b9908-->
Construisons ensuite la cellule récurrente concise `d2l.RNN` ainsi que le modèle de langage `d2l.RNNLM` avec $d = 512$, $h = 128$, du dropout et un taux d'apprentissage `lr=4`.

<!--en:411f46c6-->
L'entraînement de `model` pendant 10 époques avec écrêtage du gradient à `gradient_clip_val=1` reproduit une perplexité de validation proche de 60 sur *The Time Machine*.

<!--en:366c915e-->
Chaque algorithme de décodage de cette section accède au modèle de langage par une unique interface indépendante du modèle, `step_fn(ids)`, qui reçoit les identifiants de jetons du préfixe courant et renvoie un vecteur NumPy 1-D contenant les logits du jeton suivant. Renvoyer de simples tableaux NumPy nous permet d'écrire chaque décodeur une seule fois pour les quatre frameworks, et l'omission délibérée de tout état caché explicite fait que n'importe quel modèle autorégressif, récurrent ou transformeur, respecte exactement cette signature.

<!--en:24cee4d5-->
`tf.function` avec `jit_compile=True` compile la passe avant avec XLA une fois par forme d'entrée ; nous complétons donc chaque préfixe par des zéros jusqu'à un multiple de 32 jetons afin de ne compiler que quelques formes. Comme le réseau lit la séquence de gauche à droite, ce remplissage ne modifie pas les logits à la dernière position réelle, qui est celle que nous lisons.

<!--en:780a38f6-->
`nnx.jit` compile la passe avant une fois par forme d'entrée ; nous complétons donc chaque préfixe par des zéros jusqu'à un multiple de 32 jetons afin de ne compiler que quelques formes. Comme le réseau lit la séquence de gauche à droite, ce remplissage ne modifie pas les logits à la dernière position réelle, qui est celle que nous lisons.

<!--en:d0f0069b-->
La contrepartie porte sur l'efficacité : chaque appel réévalue le réseau sur le préfixe *entier* uniquement pour extraire un seul vecteur de logits. Pour un RNN, ce travail redondant est évitable, et nous reviendrons sur son coût de calcul à la fin de la section.

<!--en:820462cc-->
## Décodage glouton

<!--en:9b9bef28-->
Le décodeur le plus simple qui soit s'engage à chaque pas sur l'unique jeton ayant la plus grande probabilité conditionnelle :

<!--en:b61727ba-->
On évalue le préfixe, on retient l'argmax, on l'ajoute à la suite et on recommence. Le décodage glouton n'exige qu'une seule évaluation du modèle par jeton généré et il est entièrement déterministe : un même préfixe produit toujours exactement la même suite. La fonction auxiliaire `show` ci-dessous décode des identifiants de jetons en une chaîne entre guillemets, en affichant les retours à la ligne sous la forme `\n` et en remplaçant tout octet non imprimable par `U+FFFD`.

<!--en:6afb7af1-->
Tout comme dans la :numref:`sec_rnn-scratch`, les deux suites générées s'enferment rapidement dans des boucles répétitives. Deux faiblesses structurelles sont inhérentes au décodage glouton. La première est sa *myopie* : enchaîner des choix localement optimaux ne conduit pas nécessairement à la séquence globalement optimale. Supposons que le modèle attribue au premier jeton les probabilités $P(A) = 0.5$ et $P(B) = 0.4$, suivies d'un second pas incertain après $A$ (meilleure probabilité de suite égale à $0.3$) mais d'un pas très sûr après $B$ (meilleure probabilité égale à $0.9$). Le décodage glouton choisit immédiatement $A$ et termine avec une probabilité jointe de $0.5 \times 0.3 = 0.15$, manquant la séquence bien plus probable commençant par $B$ à $0.4 \times 0.9 = 0.36$ (:numref:`fig_greedy-myopia`).

<!--en:fb320ca7-->
![La myopie du décodage glouton sur un exemple à deux pas. Le décodage glouton retient le premier jeton le plus probable $A$ et aboutit à la séquence $AC$ de probabilité jointe $0.5 \times 0.3 = 0.15$. Le chemin passant par $B$, qu'il n'explore jamais, atteint $0.4 \times 0.9 = 0.36$.](../img/mdl-rnn-greedy-myopia.svg)

<!--en:3cd4f59e-->
La seconde faiblesse est la répétition elle-même. Comme le décodage glouton réinjecte son propre argmax déterministe dans la récurrence à chaque pas, l'état caché suivant est une fonction déterministe de l'état courant ; dès que la trajectoire tombe dans un cycle attracteur, aucun aléa ne peut l'en extraire. Il ne s'agit d'ailleurs nullement d'une simple particularité de notre petit RNN : :citet:`Holtzman.Buys.Du.ea.2020` ont mis en évidence exactement la même *dégénérescence du texte neuronal* (neural text degeneration) dans des modèles de langage mille fois plus grands, montrant que la maximisation de la vraisemblance en génération ouverte produit systématiquement une prose terne et répétitive, très éloignée de l'écriture humaine.

<!--en:38fbc93f-->
## Recherche en faisceau

<!--en:fefe0f47-->
Tandis que le décodage glouton s'engage immédiatement sur un chemin unique et que la recherche exhaustive conserve tous les chemins possibles, la *recherche en faisceau* (beam search) établit un compromis contrôlé par un seul hyperparamètre : la *largeur du faisceau* $w$. À chaque pas, la recherche en faisceau maintient en vie les $w$ préfixes ayant obtenu les meilleurs scores. En partant des $w$ premiers jetons les plus probables, chaque pas suivant étend chacun des préfixes survivants sur tout le vocabulaire, évalue l'ensemble des $w \cdot |\mathcal{V}|$ prolongements candidats selon leur log-probabilité cumulée, puis élague pour ne retenir que les $w$ meilleures séquences. Poser $w = 1$ redonne le décodage glouton, tandis que faire croître $w$ suffisamment pour qu'aucun candidat ne soit jamais élagué redonne la recherche exhaustive.

<!--en:831a3bd7-->
![Recherche en faisceau avec largeur du faisceau égale à 2 sur un vocabulaire de cinq jetons. À chaque pas, chaque préfixe survivant est étendu sur tout le vocabulaire et seuls les deux préfixes ayant les meilleurs scores sont conservés ; les survivants sont ici $A$ et $C$, puis $AB$ et $CE$, puis $ABD$ et $CED$.](../img/mdl-rnn-beam-tree.svg)

<!--en:eaf1d5c2-->
La :numref:`fig_beam-search` illustre la recherche en faisceau avec $w = 2$ sur un vocabulaire de cinq jetons $\mathcal{V} = \{A, B, C, D, E\}$ au long de trois pas (en omettant de la notation l'instruction commune). Supposons que $A$ et $C$ soient les deux premiers jetons les plus probables. Au pas 2, nous évaluons les dix prolongements $x' \in \mathcal{V}$,

<!--en:da32bd52-->
et conservons les deux meilleurs, disons $AB$ et $CE$, avant de répéter la même expansion au pas 3 pour retenir $ABD$ et $CED$. Plutôt que d'évaluer l'ensemble des $5^3 = 125$ séquences, la recherche en faisceau n'en évalue que $5 + 10 + 10 = 25$. En général, générer $T$ jetons coûte $O(w |\mathcal{V}| T)$, soit seulement $w$ fois le coût du décodage glouton et exponentiellement moins qu'une recherche exhaustive.

<!--en:9ad4f8c0-->
Lorsque les séquences peuvent se terminer de façon anticipée en émettant un jeton de fin de séquence, comparer des candidats de longueurs différentes exige une correction de longueur. Comme chaque log-probabilité de jeton est négative ou nulle, la log-probabilité cumulée brute décroît de façon monotone à mesure que la séquence s'allonge, avantageant indûment les hypothèses courtes. Le remède standard est la *normalisation de longueur* :cite:`Wu.Schuster.Chen.ea.2016`, qui évalue un candidat ajoutant $T$ jetons à un préfixe de longueur $t_0$ par

<!--en:3726c695-->
où l'exposant $\beta$ (généralement autour de $0.75$) interpole entre la log-probabilité non normalisée ($\beta = 0$) et la log-probabilité moyenne par jeton ($\beta = 1$) ; dans le code ci-dessous, nous nommons cet argument `alpha` à la suite des travaux menés par :citet:`Wu.Schuster.Chen.ea.2016`.

<!--en:d1f9e36b-->
L'implémentation `beam_search` ci-dessous propage telles quelles les hypothèses terminées (celles finissant par `eos_id`) tout en n'étendant que les branches actives. Remarquez une optimisation élégante : comme les $w$ meilleurs candidats globaux ne peuvent contenir au plus que $w$ prolongements issus d'un même préfixe, il suffit d'extraire les $w$ meilleurs jetons suivants de chaque branche active au lieu de trier la totalité des $|\mathcal{V}|$ prolongements.

<!--en:854ff1b2-->
Décodons les deux mêmes instructions génératives (prompts) avec $w = 1$ (reproduisant le décodage glouton) et $w = 4$, en affichant le score normalisé en longueur de l':eqref:`eq_beam-search-score` pour la meilleure hypothèse. Notre corpus ne comportant aucun jeton de fin de séquence, tous les candidats atteignent la longueur 30 et le dénominateur constant $30^{0.75} \approx 12.8$ laisse leur classement relatif inchangé.

<!--en:c38b9477-->
Élargir le faisceau découvre généralement des suites plus probables que le décodage glouton, sans que cela soit toutefois garanti puisque l'élagage approché peut malgré tout écarter un préfixe qui se serait révélé fructueux plus loin. Néanmoins, une probabilité plus élevée ne rime pas automatiquement avec une *meilleure* prose : en génération ouverte, la recherche en faisceau dans les grands modèles de langage produit un texte nettement plus répétitif que l'écriture humaine :cite:`Holtzman.Buys.Du.ea.2020`, contraste que nous quantifierons sous peu. À l'inverse, sur des tâches fortement contraintes telles que la reconnaissance vocale et la traduction automatique, la recherche en faisceau de largeur modeste (typiquement de 4 à 10) demeure le décodeur de référence :cite:`Sutskever.Vinyals.Le.2014,Wu.Schuster.Chen.ea.2016`.

<!--en:21d45b56-->
## Échantillonnage

<!--en:247e3da9-->
Si notre modèle a appris une distribution raisonnable sur les suites possibles, l'alternative la plus naturelle à la maximisation est l'*échantillonnage ancestral* direct : tirer $x_t \sim P(x_t \mid x_{<t})$, l'ajouter à la séquence et recommencer. L'échantillonnage restitue la richesse et la variété que la maximisation supprime, mais l'échantillonnage brut se heurte immédiatement à un problème de queue de distribution. Comme le softmax attribue une probabilité strictement positive à chaque entrée du vocabulaire (un millier de jetons ici, et plus de cent mille dans les LLM modernes), les probabilités infimes réparties sur des milliers de jetons invraisemblables totalisent à chaque pas une masse collective non négligeable. Par conséquent, l'échantillonnage pur tire régulièrement un jeton totalement incongru, et réinjecter ce jeton dans le contexte peut faire dérailler tout le reste du passage : c'est exactement l'accumulation d'erreurs en génération examinée dans la :numref:`sec_sequence`. :citet:`Holtzman.Buys.Du.ea.2020` ont qualifié ce phénomène de *queue peu fiable* : les probabilités d'un modèle de langage sont bien calibrées en tête de distribution, mais bruitées loin dans la queue. Le remède pratique consiste à remodeler ou à tronquer la distribution avant d'échantillonner, ce que quatre réglages largement répandus accomplissent selon des logiques distinctes.

<!--en:69a3e2c4-->
La **mise à l'échelle par température** divise chaque logit $o_x$ par un scalaire strictement positif $\tau > 0$ avant le softmax :

<!--en:45022ec3-->
Abaisser $\tau$ sous 1 concentre la distribution (en convergeant vers le décodage glouton lorsque $\tau \to 0$), tandis qu'élever $\tau$ au-dessus de 1 l'aplatit vers la loi uniforme. Comme la température rééchelonne uniformément toute la distribution, elle constitue toutefois un instrument peu sélectif : refroidir suffisamment le softmax pour supprimer la queue peu fiable écrase simultanément la diversité légitime entre les jetons plausibles en tête de distribution.

<!--en:26068160-->
L'**échantillonnage top-$k$** tronque selon le rang en ne conservant que les $k$ jetons les plus probables, avant de renormaliser puis d'échantillonner :cite:`Fan.Lewis.Dauphin.2018,Radford.Wu.Child.ea.2019`. L'échantillonnage **top-$p$** (ou *échantillonnage par noyau*, nucleus sampling) tronque quant à lui selon la masse de probabilité cumulée, en retenant le plus petit sous-ensemble de tête dont la somme des probabilités atteint au moins $p$ (couramment $p = 0.9$) :cite:`Holtzman.Buys.Du.ea.2020`. Cette distinction est essentielle car l'entropie du modèle fluctue fortement d'un jeton à l'autre : lorsque le mot suivant est presque certain, un seuil fixe $k = 20$ laisse entrer dix-neuf mauvais candidats, tandis que lorsque des dizaines de mots sont tout aussi naturels, $k = 20$ ampute une variété légitime. Top-$p$ s'adapte dynamiquement, réduisant son ensemble de candidats sur les distributions piquées et l'élargissant sur les distributions plates, même s'il peut encore se montrer excessivement glouton lorsqu'un seul jeton de tête dépasse $p$ (par exemple une probabilité de $0.95$ sous $p = 0.9$, ce qui exclut un second choix pourtant solide).

<!--en:acb0f461-->
L'**échantillonnage min-$p$** fixe le seuil relativement à la probabilité maximale prédite par le modèle :cite:`Nguyen.Baker.Neo.ea.2025`, en conservant tout jeton dont la probabilité vaut au moins $p_{\min}$ fois celle du jeton le plus probable (par exemple $p_{\min} = 0.05$). Lorsque le modèle est confiant, la coupure s'élève automatiquement et n'admet que des concurrents sérieux ; lorsque le modèle hésite, la coupure s'abaisse pour autoriser une exploration plus large. :citet:`Nguyen.Baker.Neo.ea.2025` montrent que ce seuil relatif se dégrade beaucoup plus progressivement que top-$p$ à température élevée, régime dans lequel un seuil de masse absolue englobe une grande partie de la queue aplatie.

<!--en:7fba9ca8-->
### Un échantillonneur unifié

<!--en:32830180-->
Comme la température, top-$k$, top-$p$ et min-$p$ agissent tous sur exactement la même distribution du jeton suivant, une unique fonction compacte prend en charge toutes leurs combinaisons. Ci-dessous, `sample_next` renvoie l'argmax glouton lorsque `temperature == 0` ; sinon, elle forme $P_\tau$ selon l':eqref:`eq_temperature`, trie les jetons par probabilité décroissante, calcule combien de jetons de tête chaque seuil actif autorise, conserve la borne la plus stricte, renormalise et tire un jeton à l'aide d'un générateur de nombres aléatoires NumPy `rng`.

<!--en:6ffea234-->
La fonction englobante `generate` encapsule la boucle de décodage autorégressif : appeler `step_fn`, tirer le jeton suivant avec `sample_next` (en transmettant les arguments nommés de la stratégie choisie), l'ajouter à la séquence et s'arrêter de façon anticipée si `eos_id` est émis. La prose continue de *The Time Machine* ne comportant pas de jeton de fin de séquence, nos exemples génèrent un nombre fixe de jetons.

<!--en:02e37da8-->
Une distribution jouet à cinq jetons de probabilités $0.45, 0.25, 0.15, 0.10$ et $0.05$ nous permet de vérifier directement chaque seuil : top-$k$ avec $k = 2$ ne conserve que les jetons 0 et 1 ; top-$p$ avec $p = 0.8$ conserve les jetons 0, 1 et 2 (dont la masse cumulée atteint $0.85$) ; et min-$p$ avec $p_{\min} = 0.5$ conserve les jetons de probabilité supérieure ou égale à $0.5 \times 0.45 = 0.225$, soit à nouveau les jetons 0 et 1. Tirer 1000 échantillons selon chaque règle confirme leur support exact.

<!--en:f4ee7f40-->
Comme attendu, chaque règle échantillonne strictement dans son support survivant : les jetons 0 et 1 pour top-$k$ et min-$p$, et les jetons 0 à 2 pour top-$p$.

<!--en:f8bd92cc-->
### Seuils de troncature sur un modèle entraîné

<!--en:4c4c2c5a-->
Pour observer le comportement de ces trois règles sur un véritable modèle de langage, traçons sur des axes log-log la distribution triée du jeton suivant prédite par notre RNN après `"The Time Traveller"`. Sous cet angle, chaque règle de troncature possède une interprétation géométrique limpide : top-$k$ trace une droite verticale fixe au rang $k$ quelle que soit l'allure de la courbe ; top-$p$ trace une droite verticale au rang qui accumule la masse de probabilité $p$ ; et min-$p$ trace une droite *horizontale* située à $p_{\min}$ fois la probabilité maximale, montant et descendant au gré de la confiance du modèle. Tout ce qui se trouve à droite d'une coupure verticale, ou au-dessous de la coupure horizontale, est élagué.

<!--en:c1bb947f-->
Sur des axes log-log, les probabilités triées décroissent régulièrement d'une valeur comprise entre $0.1$ et $0.25$ au rang 1 jusqu'à environ $10^{-3}$ vers le rang 100 avant de plonger plus abruptement sur les centaines de jetons restants : c'est cette vaste queue de faible probabilité qu'élimine la troncature. Pour observer avec quelle souplesse chaque règle s'adapte à la confiance du modèle, nous comparons `"The Time Traveller"` au préfixe plus court `"The Time"`, qui est suivi de `" Traveller"` dans 11 de ses 13 occurrences dans le roman et produit par conséquent une distribution très piquée.

<!--en:f5f10d10-->
Tandis que top-$k$ conserve rigidement 20 jetons quel que soit le contexte, les deux règles adaptatives se resserrent fortement dès que le modèle est confiant : après `"The Time"`, où le premier jeton domine largement, toutes deux élaguent de façon drastique, min-$p$ ne retenant qu'une poignée de candidats. Lorsque le modèle est incertain après `"The Time
Traveller"`, en revanche, les deux règles divergent : top-$p$ doit plonger profondément dans la queue pour accumuler 90 % de la masse, admettant bien plus d'une centaine de jetons dont la plupart pèsent individuellement moins de 1 %, alors que min-$p$ s'ancre uniquement sur le candidat en tête et ne retient tout au plus que quelques dizaines de jetons situés dans un facteur vingt de la probabilité maximale.

<!--en:62eec77a-->
### Comparaison des stratégies sur un même préfixe

<!--en:50395db5-->
Examinons les suites concrètes produites par chaque stratégie, en commençant par la seule mise à l'échelle par température pour $\tau = 0.5$, $1.0$ et $2.0$.

<!--en:d6bd7bf6-->
À $\tau = 0.5$, l'échantillonneur reste prudemment cantonné aux jetons de forte probabilité ; à $\tau = 1.0$, les sorties deviennent nettement plus variées et glissent parfois vers des mots altérés ; et à $\tau = 2.0$, l'aplatissement de la distribution laisse les jetons de la queue submerger le flux, sortant de l'anglais et émettant même des suites d'octets qui ne forment pas de caractères UTF-8 valides. Comparons maintenant face à face nos principales stratégies de décodage sur la même instruction aux réglages usuels.

<!--en:18aaf663-->
Bien entendu, un petit RNN à une seule couche entraîné sur un unique court roman ne saurait produire une prose irréprochable quel que soit le décodeur, et un seul échantillon par règle demeure un témoignage bruité. Malgré tout, le contraste qualitatif est manifeste : le décodage glouton est déterministe et s'enferme dans un cycle répétitif, tandis que chaque échantillonneur engendre à chaque appel un texte inédit sans bouclage. En pratique, associer une température modérée à une troncature top-$p$ ou min-$p$ équilibre efficacement fluidité et diversité et constitue le réglage par défaut en génération ouverte.

<!--en:0e60f4c1-->
## Évaluation et coût

<!--en:9b628c08-->
### La qualité du texte généré

<!--en:9abb864c-->
Au-delà de l'examen visuel de passages isolés, comment comparer systématiquement des stratégies de décodage ? La perplexité ne permet pas de répondre à cette question : elle évalue le *modèle* sur du texte humain réservé, et non une règle de décodage particulière ; évaluer les échantillons générés selon leur propre vraisemblance sous le modèle couronnerait de manière tautologique la maximisation, alors même que l'échantillonnage sacrifie délibérément la vraisemblance maximale au profit de la diversité.

<!--en:dd3e4cc7-->
Des diagnostics automatisés permettent néanmoins de cibler des modes de défaillance précis. Pour quantifier la répétition, nous utilisons *distinct-3*, le rapport entre le nombre de 3-grammes uniques et le nombre total de 3-grammes dans une suite générée, égal à 1 lorsqu'aucun segment de trois jetons ne se répète jamais et tendant vers 0 lorsque le texte s'enferme dans un cycle. Ci-dessous, nous générons des suites de 100 jetons à partir de 20 préfixes aléatoires de validation de six jetons par décodage glouton, par recherche en faisceau ($w = 4$) et avec chacun des échantillonneurs, en rapportant à la fois la log-probabilité moyenne par jeton selon le modèle et le score distinct-3 moyen.

<!--en:853abca4-->
Ces deux métriques tirent nettement dans des directions opposées. Les deux stratégies de maximisation atteignent une log-probabilité par jeton bien plus élevée que n'importe quel échantillonneur (la recherche en faisceau devançant généralement légèrement le décodage glouton), mais leurs scores distinct-3 s'effondrent car elles répètent la plupart de leurs 3-grammes. Les quatre échantillonneurs atteignent tous un score distinct-3 proche de 1, reproduisant à échelle réduite l'exact compromis entre vraisemblance et diversité documenté par :citet:`Holtzman.Buys.Du.ea.2020`.

<!--en:7dceee42-->
Au sein de la famille d'échantillonnage, la diversité est presque saturée pour les quatre règles, tandis que la log-probabilité par jeton les départage nettement. L'échantillonnage ancestral pur ($\tau = 1$) présente la plus faible log-probabilité moyenne (autour de $-4$ nats par jeton), alors que les trois échantillonneurs tronqués relèvent substantiellement la vraisemblance sans sacrifier distinct-3. En accord avec nos décomptes précédents de seuils, top-$p$ ($0.9$) reste le plus proche de l'échantillonnage pur parce qu'il conserve le support le plus large, tandis que top-$k$ ($20$) et min-$p$ ($0.05$) élaguent plus fermement et augmentent la log-probabilité par jeton d'environ un nat entier, démontrant directement que la troncature de la queue remplit son rôle.

<!--en:b390c2f2-->
Les métriques automatiques telles que distinct-3 sont précieuses pour repérer des défaillances concrètes, mais elles ne mesurent ni la cohérence, ni l'exactitude factuelle, ni le style. En dernier ressort, la génération ouverte de texte est jugée par des lecteurs humains (ou par des évaluateurs de substitution calibrés), tandis que les tâches contraintes disposant de références de vérité terrain, comme la traduction automatique, se mesurent par rapport aux sorties de référence. En résumé, la perplexité guide la sélection du *modèle*, tandis que la préférence humaine, ou des bancs d'essai propres à la tâche, guide la sélection du *décodeur*.

<!--en:caeb89ac-->
### Le coût de la génération

<!--en:4b9d2b19-->
Comme nous avons gardé `step_fn` sans état afin qu'elle puisse encapsuler n'importe quel modèle autorégressif, chaque nouveau jeton généré réexécute le RNN sur le préfixe *entier*, portant le coût d'une suite de $T$ jetons à $O(T^2)$ mises à jour de cellule. La génération autorégressive est en outre intrinsèquement *séquentielle* : contrairement à l'entraînement sous forçage par enseignant, où toutes les positions sont connues d'avance, le jeton $t + 1$ ne peut pas être évalué tant que le jeton $t$ n'a pas été choisi. Si cette dépendance séquentielle est incontournable, le recalcul quadratique est en revanche totalement superflu pour un RNN : puisque l'état caché résume déjà le préfixe, transmettre cet état d'un pas au suivant (comme le faisait `predict` dans la :numref:`sec_rnn-scratch`) ramène le coût à exactement une mise à jour de cellule par jeton, indépendamment de la longueur de la séquence. Les modèles dépourvus d'état récurrent évitent ce même recalcul en mettant en cache ce qu'ils ont calculé pour chaque jeton passé, au prix d'une mémoire qui croît avec la longueur du préfixe (:numref:`chap_attention`).

<!--en:6b36e163-->
Un coût de calcul constant et une mémoire constante par jeton généré constituent les avantages décisifs d'efficacité des modèles de langage récurrents. Pourtant, ce même état de taille fixe forme aussi le goulot d'étranglement de notre modèle, forçant tout ce qui est retenu du préfixe à transiter par seulement 128 nombres en virgule flottante (:numref:`subsec_rnn-constant-memory`). Aucune astuce de décodage ne saurait extraire de nuances d'un modèle dont les distributions du jeton suivant échouent à saisir la structure à longue portée ; mais comme nos décodeurs traitent le modèle comme une pure boîte noire, chaque algorithme développé ici se transpose tel quel à des modèles bien plus puissants.

<!--en:b8e3a8a0-->
C'est ainsi que s'achève la partie *Fondamentaux*, précisément à une frontière architecturale nette. Notre RNN prédit le texte un jeton à la fois pour un coût constant, mais il n'exploite en pratique que les deux ou trois derniers jetons d'historique (:numref:`sec_rnn-scratch`), et avec des gradients qui disparaissent en une poignée de pas (:numref:`sec_bptt`), il n'a guère de chances d'apprendre à en utiliser beaucoup plus. Deux voies s'ouvrent à partir d'ici. La première conserve un état de taille fixe tout en repensant la récurrence afin que les gradients survivent sur de longs horizons (:numref:`chap_modern_rnn`). La seconde renonce complètement à la compression de taille fixe, en conservant des représentations de chaque jeton passé et en leur appliquant directement un mécanisme d'*attention* (:numref:`chap_attention`), au cœur des grands modèles de langage modernes, pour un coût qui croît avec la longueur de séquence. Quelle que soit l'architecture sous-jacente, les segmenteurs en sous-mots, l'évaluation en bits par octet et les algorithmes de décodage étudiés dans ce chapitre s'y transposent directement.

<!--en:30ac03ff-->
## Résumé

<!--en:afbbd661-->
Le décodage convertit les distributions du jeton suivant d'un modèle de langage en séquences concrètes de jetons. Les méthodes de maximisation recherchent des sorties de haute probabilité : le décodage glouton tranche localement à chaque pas et souffre à la fois de myopie et de boucles répétitives, tandis que la recherche en faisceau suit les $w$ meilleures hypothèses pour un coût multiplié par $w$ (en recourant à la normalisation de longueur lorsque les candidats peuvent s'arrêter de façon anticipée) et excelle sur les tâches contraintes à espace de sortie étroit. En génération ouverte, l'échantillonnage préserve la diversité naturelle, tandis que la mise à l'échelle par température (:eqref:`eq_temperature`) et la troncature de la queue par top-$k$, top-$p$ ou min-$p$ empêchent les jetons improbables de la queue de faire dérailler la génération, produisant un texte qui égale l'échantillonnage pur selon la diversité distinct-3 tout en demeurant nettement plus probable. Enfin, la perplexité évalue les modèles plutôt que les décodeurs, et propager un état caché récurrent évite le recalcul en $O(T^2)$ d'un décodage naïf sans état.

<!--en:2294243a-->
## Exercices

<!--en:7ab29bc8-->
1. **Propriétés de la recherche en faisceau.**
    1. Prenez une largeur du faisceau égale à 2, le vocabulaire à cinq jetons de la :numref:`fig_beam-search` et trois pas. Attribuez des probabilités conditionnelles pour lesquelles la recherche en faisceau ne renvoie pas la séquence de trois jetons la plus probable, et calculez les probabilités des deux séquences. Qu'implique votre construction sur la façon dont la recherche en faisceau peut manquer la séquence la plus probable ?
    1. Quelle est la plus petite largeur du faisceau garantissant que la recherche en faisceau sur $T$ pas renvoie la plus probable des $|\mathcal{V}|^T$ séquences, quel que soit le modèle ?
    1. Soit $w \leq |\mathcal{V}|$, en supposant qu'aucun jeton de fin de séquence n'apparaisse. Comptez le nombre d'appels à `step_fn` effectués par `beam_search` sur $T$ pas. Comptez également les appels qu'effectue une recherche exhaustive lorsqu'elle évalue chaque préfixe une seule fois. Évaluez ces deux nombres pour $|\mathcal{V}| = 1{,}027$, $T = 50$ et $w = 4$.

<!--en:48af1f40-->
1. [code] **Normalisation de longueur.** Exécutez `beam_search` avec $w = 4$ jusqu'à 40 jetons après `'The Time Traveller'` et `'It seemed to me that'`. Passez l'identifiant du caractère de saut de ligne, `data.tokenizer.encode('\n')[0]`, comme `eos_id`, et faites varier $\beta$ (l'argument `alpha`) dans $\{0, 0.75, 1.5\}$. Comparez les longueurs et les log-probabilités totales des candidats gagnants, puis expliquez la tendance à l'aide de l':eqref:`eq_beam-search-score`.

<!--en:253af518-->
1. **Troncature sous température.** `sample_next` applique chaque seuil de coupure à la distribution mise à l'échelle par la température $P_\tau$ de l':eqref:`eq_temperature`. Réécrivez la condition min-$p$, $P_\tau(x \mid x_{<t}) \geq p_{\min} \max_{x'} P_\tau(x' \mid x_{<t})$, comme une condition portant sur les probabilités non tempérées. Pour la distribution à cinq jetons 0,45 ; 0,25 ; 0,15 ; 0,10 et 0,05 : calculez les ensembles conservés en $\tau = 2$ par top-$k$ avec $k = 2$, top-$p$ avec $p = 0.85$ et min-$p$ avec $p_{\min} = 0.5$. Laquelle des trois règles conserve le même ensemble à toute température ?

<!--en:12cbddb1-->
1. [code] **Top-$p$ face à min-$p$.** ● En $\tau = 1.5$, balayez une grille de valeurs de $p$ pour top-$p$ et de $p_{\min}$ pour min-$p$. Pour chaque réglage, générez des suites de 50 jetons à partir de cinq préfixes de votre choix et enregistrez deux moyennes sur les jetons générés : le nombre de jetons conservés par la règle et la log-probabilité du jeton tiré selon le modèle non tempéré. Tracez la seconde moyenne en fonction de la première, à raison d'une courbe par règle. Quelle règle tire des jetons plus probables à nombre moyen égal de jetons conservés ? Comparez votre constat aux résultats obtenus par :citet:`Nguyen.Baker.Neo.ea.2025`.

<!--en:059c475b-->
1. [code] **Coût constant par jeton.** ● `step_fn` réexécute le réseau sur tout le préfixe à chaque jeton généré, de sorte qu'une suite de $T$ jetons coûte $O(T^2)$ mises à jour de cellule (:numref:`subsec_cost-of-generation`).
    1. Écrivez un remplacement avec état pour `step_fn` qui conserve l'état caché de `model.rnn` et ne consomme que le jeton le plus récent, afin que chaque appel n'effectue qu'une seule mise à jour de cellule. Vérifiez que `generate` produit la même suite gloutonne avec les deux versions.
    1. Chronométrez `generate` pour 50, 200 et 800 jetons avec les deux versions. Estimez à partir des rapports comment chaque temps d'exécution croît avec le nombre de jetons, et expliquez tout écart vis-à-vis des croissances quadratique et linéaire prédites par le nombre de mises à jour de cellule.
    1. Pourquoi ce même remplacement ne se transpose-t-il pas directement à `beam_search`, et quelle gestion d'états permettrait de le faire fonctionner ?

<!--en:53a0047d-->
[Discussions](https://d2l.discourse.group/t/338)

<!--en:e51f0e77-->
Décodage et génération<br>**recherche gloutonne · recherche en faisceau et normalisation de longueur · mise à l'échelle par température · échantillonnage top-k, par noyau (top-p) et min-p · distinct-n et complexité**

<!--en:382a8777-->
::: {.slide title="Le problème du décodage : 10¹⁵⁰ suites candidates"}

<!--en:6a8b1bbc-->
[Motivation et espace de recherche combinatoire]{.kicker}

<!--en:733a6174-->
- **La maximisation globale exacte est hors de portée :** sur le vocabulaire BPE de 1027 jetons et un horizon de 50 jetons, il existe $1027^{50} > 10^{150}$ suites possibles ; aucun décodeur ne peut énumérer l'arbre de recherche.

<!--en:487ca1bd-->
- **Le dilemme maximisation ou échantillonnage :** l'argmax glouton enferme rapidement le générateur dans des boucles déterministes de répétition, tandis qu'un échantillonnage non élagué tire des jetons rares de la queue qui font dérailler la génération.

<!--en:e8e02fea-->
::: {.slide title="Deux familles de décodeurs : maximisation et échantillonnage"}

<!--en:84ed5415-->
[Choix du décodeur selon la tâche]{.kicker}

<!--en:425a8216-->
Le choix entre rechercher une séquence de haute probabilité ou échantillonner de façon stochastique dépend fondamentalement de l'**entropie de la tâche cible** :

<!--en:f3c1f84e-->
- **Décodeurs par maximisation (décodage glouton et recherche en faisceau) :** approchent $\operatorname*{argmax}_{x_{1:T}} P(x_{1:T})$. Adaptés aux **tâches contraintes à faible entropie** (reconnaissance vocale, traduction automatique, ROC) où l'entrée n'admet qu'une bande étroite de sorties correctes.

<!--en:c3b39c67-->
- **Décodeurs par échantillonnage tronqué (température, top-$k$, top-$p$, min-$p$) :** remodèlent ou élaguent la queue peu fiable de faible probabilité de $P(x_t \mid x_{<t})$ avant un tirage stochastique. Choix de référence en **génération ouverte** (dialogue, écriture créative) où un modèle bien calibré répartit la masse sur de nombreuses suites valides.

<!--en:06a3d771-->
::: {.slide title="Une interface de logits du jeton suivant indépendante du modèle"}

<!--en:a4cfca2d-->
[Frontière unifiée de décodage]{.kicker}

<!--en:fec58a6a-->
Chaque algorithme de décodage de cette section interagit avec le modèle de langage RNN entraîné (`RNNLM`, $d = 512, h = 128$, perplexité de validation $\approx 60$) uniquement via une fonction boîte noire `step_fn(ids) -> logits` renvoyant un vecteur NumPy 1D de longueur $|\mathcal{V}| = 1{,}027$ :

<!--en:b9eb8441-->
- **Invariance à l'architecture et au framework :** comme `step_fn` reçoit une liste d'identifiants entiers de jetons et renvoie les logits suivants sous forme de tableau NumPy, exactement le même code de décodage pilote un RNN, un modèle à espace d'états ou un transformeur dans n'importe quel framework.

<!--en:6d5809a0-->
::: {.slide title="Le décodage glouton et le piège de la myopie"}

<!--en:7e9b065b-->
[Famille de maximisation I : recherche gloutonne]{.kicker}

<!--en:bf9249cd-->
- **Un appel au modèle par jeton :** déterministe et rapide, s'engageant irréversiblement sur le jeton en tête à chaque pas.

<!--en:86283f26-->
- **Pourquoi l'argmax local est myope :** s'engager sur $A$ au pas 1 ($0.50 > 0.40$) mène à un pas 2 diffus ($0.50 \times 0.30 = 0.15$), élaguant la branche $B$ dont la suite très sûre atteint $0.40 \times 0.90 = 0.36$ ($2.4\times$ plus élevé).

<!--en:1840bcec-->
::: {.slide title="Dégénérescence du texte neuronal : cycles limites déterministes"}

<!--en:b898b6fc-->
[Pourquoi les trajectoires gloutonnes bouclent]{.kicker}

<!--en:6dff4cdc-->
L'exécution du décodage glouton sur 50 jetons après `'The Time Traveller'` et `'It seemed to me that'` révèle son second mode de défaillance, plus grave encore : **le bouclage répétitif** :

<!--en:0beb3d70-->
- **Attracteurs déterministes dans l'espace d'états :** dans un RNN autorégressif sous décodage glouton, $\mathbf{H}_t = g(\mathbf{H}_{t-1}, x_t)$ et $x_t = \operatorname*{argmax} \mathbf{O}_{t-1}$ sont deux applications déterministes. Dès que la trajectoire repasse près d'un état caché visité quelques jetons plus tôt, elle reste mathématiquement verrouillée à jamais dans un cycle limite périodique.

<!--en:86dc4ffd-->
- **Pas seulement un artefact de petit RNN :** Holtzman et al. (2020) ont observé la même **dégénérescence du texte neuronal** dans GPT-2 Large (774M de paramètres) dès qu'un texte ouvert est décodé par maximisation de vraisemblance.

<!--en:c195cb3a-->
::: {.slide title="Recherche en faisceau : conserver les w meilleures hypothèses partielles"}

<!--en:c03324e3-->
[Famille de maximisation II : recherche en faisceau]{.kicker}

<!--en:086e105d-->
La **recherche en faisceau** atténue la myopie gloutonne en maintenant à chaque pas un faisceau composé des $w$ préfixes partiels ayant les meilleurs scores (où une **largeur du faisceau** $w = 1$ retrouve la recherche gloutonne et $w \to \infty$ tend vers la recherche exhaustive) :

<!--en:b8a8db5a-->
- **Boucle d'expansion et d'élagage (largeur $w = 2$, $|\mathcal{V}| = 5$) :**
  1. **Pas 1 :** conserver les $w = 2$ premiers jetons les plus probables ($A$ et $C$).
  2. **Pas 2 :** étendre chaque branche active sur l'ensemble des $|\mathcal{V}|$ jetons ($w|\mathcal{V}| = 10$ candidats), évaluer la log-probabilité cumulée $\log P(x_1) + \log P(x_2 \mid x_1)$, puis élaguer pour ne garder que les $w = 2$ meilleurs ($AB$ et $CE$).
  3. **Pas $T$ :** le nombre total d'évaluations croît linéairement en $O(w|\mathcal{V}|T)$ ($5 + 10 + 10 = 25$ au lieu de $|\mathcal{V}|^3 = 125$).

<!--en:552f8d43-->
::: {.slide title="Normalisation de longueur pour les faisceaux à arrêt anticipé"}

<!--en:67f853f9-->
[Comparer des hypothèses de longueurs variables]{.kicker}

<!--en:157714a7-->
- **Pourquoi la log-vraisemblance brute ($\beta = 0$) crée un biais vers les sorties courtes :** chaque terme $\log P \le 0$ étant négatif ou nul, ajouter des jetons abaisse de façon monotone la log-probabilité cumulée et favorise l'émission prématurée de `<eos>`.

<!--en:9943224d-->
- **Exposant d'interpolation $\beta \in [0, 1]$ (Wu et al., 2016) :** $\beta \approx 0.75$ équilibre la vraisemblance cumulée et la moyenne par jeton ($\beta = 1$).

<!--en:2645036f-->
::: {.slide title="Implémenter la recherche en faisceau normalisée en longueur"}

<!--en:98121462-->
[Implémentation de zéro et évaluation]{.kicker}

<!--en:ea32d07b-->
Au plus $w$ prolongements par branche pouvant survivre, chaque branche ne conserve que ses $w$ meilleurs jetons :

<!--en:6a78f7c7-->
::: {.slide title="Implémenter la recherche en faisceau normalisée en longueur (suite)"}

<!--en:98121462-2-->
[Implémentation de zéro et évaluation]{.kicker}

<!--en:68b42c71-->
- **Vraisemblance du modèle supérieure, répétitions persistantes :** élargir le faisceau de $w = 1 \to 4$ découvre des suites de meilleure log-probabilité (scores normalisés en longueur moins négatifs), mais la prose ouverte s'effondre encore en propositions répétitives.

<!--en:3fdbf6ef-->
::: {.slide title="Échantillonnage ancestral et problème de la queue peu fiable"}

<!--en:43fe5c69-->
[Famille d'échantillonnage : motivation]{.kicker}

<!--en:27761e91-->
- **Pourquoi l'échantillonnage pur déraille (Holtzman et al., 2020) :** le softmax attribue une probabilité strictement positive aux $|\mathcal{V}| = 1{,}027$ jetons. Après `'The Time Traveller'`, les 140 à 174 jetons les plus probables concentrent $90\%$ de la masse ; les $\sim 850$ à 890 jetons invraisemblables de la queue se partagent **jusqu'à $10\%$ à chaque pas**.

<!--en:9d242715-->
- **Échec composé sur 50 pas :** avec un taux de tirage dans la queue de $10\%$ par pas, seules $(1 - 0.1)^{50} \approx 0.005$ des trajectoires de 50 jetons évitent de tirer un jeton aberrant qui corrompt la suite du contexte.

<!--en:a50fdd45-->
::: {.slide title="Mise à l'échelle par température : remodeler l'entropie du softmax"}

<!--en:deed951b-->
[Contrôle d'échantillonnage I : température]{.kicker}

<!--en:4ddd5f76-->
La **mise à l'échelle par température** divise le vecteur de logits $\mathbf{o} \in \mathbb{R}^{|\mathcal{V}|}$ par $\tau > 0$ avant d'appliquer le softmax :

<!--en:09de5c76-->
- **Trois régimes :** $\tau \to 0^+$ converge vers l'argmax glouton déterministe ; $\tau = 1$ restitue l'échantillonnage ancestral non modifié ; $\tau > 1$ aplatit la distribution vers la loi uniforme (en $\tau = 2.0$, les octets de la queue brisent l'anglais et jusqu'à la validité UTF-8).

<!--en:bfc1116f-->
- **Pourquoi la température seule reste peu sélective :** abaisser $\tau$ (p. ex., $\tau = 0.5$) ne supprime la queue peu fiable qu'en écrasant simultanément la diversité parmi les 3 à 5 jetons plausibles de tête.

<!--en:01ad918e-->
::: {.slide title="Trois règles de troncature de queue : top-k, top-p et min-p"}

<!--en:d439d5db-->
[Contrôle d'échantillonnage II : troncature de la queue]{.kicker}

<!--en:e83c25f2-->
Plutôt que de déformer la tête de la distribution, les **échantillonneurs tronqués** trient les jetons par ordre décroissant $P(x_{(1)}) \ge P(x_{(2)}) \ge \cdots \ge P(x_{(|\mathcal{V}|)})$, annulent tout au-delà d'un rang de coupure $K$, renormalisent la tête survivante, puis échantillonnent :

<!--en:c37bbcaf-->
| Règle de troncature | Ensemble support survivant $\mathcal{S}$ | Distribution jouet $(0.45, 0.25, 0.15, 0.10, 0.05)$ | Adaptation à l'entropie du modèle |

<!--en:ac77fc54-->
| **Top-$k$** (Fan et al., 2018) | Nombre fixe de rangs : $\{x_{(1)}, \ldots, x_{(k)}\}$ | $k = 2 \implies \{0, 1\}$ (masse $0.70$) | **Aucune (rigide) :** garde $k$ jetons que l'entropie soit proche de $0$ ou élevée |

<!--en:28486a6e-->
| **Top-$p$ / Noyau** (Holtzman et al., 2020) | Plus petite tête telle que $\sum_{i=1}^K P(x_{(i)}) \ge p$ | $p = 0.80 \implies \{0, 1, 2\}$ (masse cum. $0.85 \ge 0.80$) | **Masse cumulée :** se contracte si la loi est piquée, s'élargit si elle est plate |

<!--en:3e64fabe-->
| **Min-$p$** (Nguyen et al., 2025) | Plancher relatif : $\{x : P(x) \ge p_{\min}\,P(x_{(1)})\}$ | $p_{\min} = 0.50 \implies P(x) \ge 0.225 \implies \{0, 1\}$ | **Relatif au premier :** adapte directement le seuil à la confiance en tête $P(x_{(1)})$ |

<!--en:f65aa0b3-->
::: {.slide title="Un échantillonneur unifié et composable en quinze lignes"}

<!--en:c8bf2621-->
[Implémentation de zéro]{.kicker}

<!--en:bc8537c5-->
Chaque règle se ramène au choix du nombre `keep` de jetons triés de tête qui survivent à la renormalisation :

<!--en:76185249-->
::: {.slide title="Un échantillonneur unifié et composable en quinze lignes (suite)"}

<!--en:c8bf2621-2-->
[Implémentation de zéro]{.kicker}

<!--en:0d683c4f-->
::: {.slide title="Interprétation géométrique des seuils sur un modèle entraîné"}

<!--en:15f6d797-->
[Visualisation de la troncature en échelle log-log]{.kicker}

<!--en:2d78347d-->
Le tracé sur des axes log-log des probabilités triées du jeton suivant prédites par le RNN entraîné après `'The Time Traveller'` confère à chaque règle de troncature un sens géométrique clair :

<!--en:3ce6ad75-->
- **Structure tête contre queue :** les probabilités décroissent doucement sur les rangs $1\text{--}100$ ($\approx 0.1 \to 10^{-3}$) avant de plonger dans une queue de bruit de 900 jetons.

<!--en:00c3c71b-->
- **Coupures verticales et coupure horizontale :**
  - **Top-$k$ ($k = 20$, tirets magenta) :** mur vertical fixe au rang 20.
  - **Top-$p$ ($p = 0.9$, vert) :** mur vertical placé dynamiquement là où l'aire cumulée atteint $90\%$.
  - **Min-$p$ ($p_{\min} = 0.05$, rouge) :** plancher horizontal fixé à $5\%$ du pic de rang 1 ($0.05\,P(x_{(1)})$) ; tout ce qui se situe sous la barre est élagué.

<!--en:ccb91191-->
::: {.slide title="Réponse des seuils adaptatifs à la confiance du modèle"}

<!--en:a769b164-->
[Contextes piqués et contextes incertains]{.kicker}

<!--en:03b551d9-->
La comparaison entre le préfixe incertain `'The Time Traveller'` et le préfixe très prévisible `'The Time'` (suivi de `' Traveller'` dans 11 de ses 13 occurrences dans le roman) met en évidence le comportement des trois seuils selon le régime d'entropie :

<!--en:4d43d74a-->
- **Lorsque le modèle est confiant (`'The Time'`, grand $P_{\max}$) :** top-$k = 20$ laisse malencontreusement entrer 19 jetons improbables, tandis que top-$p$ et min-$p$ se resserrent tous deux fortement sur quelques candidats à peine.

<!--en:ade848a3-->
- **Lorsque le modèle hésite (`'The Time Traveller'`, tête plate) :** pour accumuler $90\%$ de la masse de probabilité, **top-$p = 0.9$ doit conserver environ 140 à 175 jetons en plongeant loin dans la queue**, alors que **min-$p = 0.05$ ne garde que les jetons situés dans un facteur $20\times$ du premier** (entre environ 10 et 30 choix plausibles).

<!--en:5bd961bb-->
::: {.slide title="Comparaison directe de génération selon la stratégie de décodage" layout="tall-output"}

<!--en:3661dca8-->
[Comparaison qualitative des suites générées]{.kicker}

<!--en:ad606adc-->
Générer des suites de 50 jetons à partir de `'The Time Traveller'` par décodage glouton, échantillonnage pur ($\tau = 1$) et les trois échantillonneurs tronqués illustre immédiatement le gain qualitatif :

<!--en:16aa8159-->
- **Briser le cycle sans charabia issu de la queue :** le décodage glouton s'enferme dans une boucle déterministe, l'échantillonnage pur à $\tau = 1$ trébuche parfois sur des collages invraisemblables de sous-mots, tandis que `top-k=20`, `top-p=0.9` et `min-p=0.05` produisent tous des suites variées et sans bouclage.

<!--en:4978ff99-->
::: {.slide title="Quantifier le compromis vraisemblance et diversité (distinct-3)"}

<!--en:dee4a510-->
[Banc d'essai systématique sur 20 instructions]{.kicker}

<!--en:2be1a899-->
Pour quantifier le compromis entre **vraisemblance du modèle** (log-probabilité moyenne par jeton généré) et **diversité lexicale**, mesure de **$\textrm{distinct-}3$** (rapport des 3-grammes uniques au total des 3-grammes, où $1.00$ signifie zéro répétition) sur 20 générations aléatoires de 100 jetons :

<!--en:ff1fb113-->
- **L'effondrement de la maximisation :** la recherche gloutonne et la recherche en faisceau ($w = 4$) atteignent la plus haute log-probabilité par jeton ($\approx -1.5$ à $-2.2$ nats, le faisceau devançant le glouton), mais leurs scores `distinct-3` s'effondrent ($\approx 0.15\text{--}0.30$) car plus de $70\%$ de leur sortie consiste en 3-grammes répétés.

<!--en:81167cad-->
- **Le point d'équilibre de l'échantillonnage tronqué :** l'échantillonnage pur ($\tau = 1$) atteint `distinct-3` $\approx 0.99$ mais souffre d'une faible vraisemblance ($\approx -4.0$ nats) ; `top-k=20` et `min-p=0.05` préservent une diversité quasi identique (`distinct-3` $\approx 0.97\text{--}0.99$) tout en relevant la log-probabilité par jeton d'un nat entier ($\approx -2.9$ nats).

<!--en:632b4a2f-->
::: {.slide title="Pourquoi la perplexité évalue les modèles et non les décodeurs"}

<!--en:943cfd09-->
[Séparer qualité du modèle et choix du décodeur]{.kicker}

<!--en:9f904d20-->
Une erreur fréquente en modélisation du langage consiste à vouloir utiliser la perplexité (ou la log-vraisemblance du texte généré sous le modèle) pour classer des algorithmes de décodage :

<!--en:87baffb2-->
- **La perplexité évalue le modèle sur du texte humain :** $\textrm{PPL} = \exp(-\frac{1}{T}\sum_t \log P(x_t \mid x_{<t}))$ mesure la masse de probabilité attribuée par le modèle à des **passages réservés de vérité terrain**, avant même l'appel au moindre décodeur.

<!--en:59ed3865-->
- **Pourquoi la vraisemblance du texte généré sous le modèle est tautologique :** évaluer des sorties générées par $\frac{1}{T}\sum_t \log P(\hat{x}_t \mid \hat{x}_{<t})$ sacre toujours « gagnante » la recherche gloutonne ou la recherche en faisceau, même lorsque le texte obtenu est une boucle dégénérée (`"and the time traveller and the time traveller..."`).

<!--en:72463ab3-->
- **Évaluation appropriée d'un décodeur :** utiliser des diagnostics de surface (`distinct-n`, taux de répétition) pour détecter la dégénérescence, des métriques avec référence (BLEU, COMET, WER) sur les tâches contraintes, et la préférence humaine en aveugle (ou des juges calibrés) en génération ouverte.

<!--en:28fc4d68-->
::: {.slide title="Complexité d'inférence : O(T²) sans état face à O(T) avec cache"}

<!--en:372b3dfb-->
[Coût système de la génération autorégressive]{.kicker}

<!--en:c61c7b41-->
- **Réévaluation du préfixe sans état (`step_fn(ids)`) :** réexécuter le réseau sur $x_{1:t}$ au pas $t$ effectue $\sum_{t=1}^T t = O(T^2)$ mises à jour de cellule.

<!--en:88289b0e-->
- **Propagation récurrente avec état (`predict`) :** transmettre $\mathbf{H}_{t-1} \in \mathbb{R}^h$ coûte **1 mise à jour de cellule par jeton** ($O(T)$ au total) et un état fixe de $512$ octets quelle que soit la longueur de séquence.

<!--en:1e1e25d2-->
- **Prochain horizon (chapitres §{num:chap_attention}–§{num:chap_modern_rnn}) :** enrichir $\mathbf{H}_t$ par des portes ou des SSM afin que les gradients survivent en espace $O(1)$ (§{chap_modern_rnn}), ou conserver tous les vecteurs K/V des jetons passés par auto-attention pour un coût mémoire en $O(T)$ (§{chap_attention}–§{num:chap_transformers}).

<!--en:c7f49bfa-->
::: {.slide title="Vérification des acquis : recherche en faisceau, seuils et complexité"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:0cb208d9-->
Vérifier la maîtrise des algorithmes de décodage et de leurs propriétés de calcul :

<!--en:a02a797a-->
1. **Évaluations de fonction en recherche en faisceau :** avec une taille de vocabulaire $|\mathcal{V}| = 1{,}027$, une longueur de génération $T = 50$ et une largeur du faisceau $w = 4$ (sans `<eos>` anticipé), combien de fois `beam_search` appelle-t-elle `step_fn` sur les 50 pas, par rapport à une recherche exhaustive sur les $|\mathcal{V}|^T$ séquences ?

<!--en:b0675967-->
2. **Top-$p$ face à min-$p$ sur une distribution piquée :** si, au pas $t$, le premier jeton a pour probabilité $P(x_{(1)}) = 0.95$, le deuxième $P(x_{(2)}) = 0.04$, et que les 1025 jetons restants se partagent $0.01$, quels jetons exacts survivent sous (a) top-$p$ avec $p = 0.90$ et sous (b) min-$p$ avec $p_{\min} = 0.05$ ?

<!--en:bdbca0f0-->
3. **Invariance des seuils à la température :** `sample_next` applique top-$k$, top-$p$ et min-$p$ *après* la mise à l'échelle par température $P_\tau(x) \propto P(x)^{1/\tau}$. Laquelle des trois règles conserve **exactement le même ensemble support de jetons** pour toute température $\tau > 0$ ?

<!--en:ff395747-->
::: {.slide title="Vérification des acquis : faisceau, seuils et complexité (réponses)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:3491b2b0-->
1. **`beam_search` effectue $1 + 49 \times 4 = 197$ appels à `step_fn`** (1 appel sur l'instruction initiale au pas 1, puis $w = 4$ appels par pas pour les pas $2, \ldots, 50$, évaluant $1027 + 49 \times 4 \times 1027 = 202{,}319$ prolongements candidats), contre $> 10^{150}$ séquences en recherche exhaustive.

<!--en:3ed3a13a-->
2. **(a) Top-$p$ ($p = 0.90$) ne garde que $1$ jeton ($x_{(1)}$)** car $0.95 \ge 0.90$ dépasse déjà le seuil, agissant de façon purement gloutonne et excluant le second choix à $4\%$. **(b) Min-$p$ ($p_{\min} = 0.05$) garde $1$ jeton ($x_{(1)}$)** puisque la coupure vaut $0.05 \times 0.95 = 0.0475 > 0.04$ (ou garde aussi $x_{(2)}$ dès que $P(x_{(2)}) \ge 0.0475$).

<!--en:d384d9c4-->
3. **Top-$k$ est invariant à tout $\tau > 0$ :** comme $p \mapsto p^{1/\tau}$ est strictement croissante pour tout $\tau > 0$, elle préserve l'ordre des rangs de tous les jetons, si bien que les $k$ premiers jetons ne changent jamais (tandis que top-$p$ et min-$p$ voient la taille de leur support varier lorsque $\tau$ aplatit ou concentre la distribution).

<!--en:6f976ef6-->
::: {.slide title="Résumé : comparaison des stratégies de décodage"}

<!--en:408fcbdb-->
[Points clés de la section]{.kicker}

<!--en:a28594fa-->
| Stratégie | Règle de sélection / troncature | Hyperparamètre clé | Adaptabilité à la forme de la loi | Appels/pas | Cas d'usage principal et mode d'échec |

<!--en:88b79d39-->
| **Décodage glouton** | $x_t = \operatorname*{argmax}_{x} P(x \mid x_{<t})$ | Aucun ($\tau = 0$) | Pic unique déterministe | $1$ | Référence rapide ; myope et s'enferme dans des boucles déterministes |

<!--en:92908a68-->
| **Recherche en faisceau** | Garde les $w$ meilleurs préfixes selon $\frac{1}{T^\beta}\sum \log P$ | Largeur $w$, exp. long. $\beta \approx 0.75$ | Suit $w$ chemins en parallèle | $w$ | Référence sur tâches contraintes (TA, RAP) ; boucle encore en texte ouvert |

<!--en:891be1ca-->
| **Échantillonnage tempéré** | Tire selon $P_\tau(x) \propto \exp(o_x / \tau)$ | Température $\tau > 0$ | Concentre ($\tau < 1$) ou aplatit ($\tau > 1$) uniformément | $1$ | Remodèle l'entropie globalement ; refroidir la queue tue la diversité en tête |

<!--en:d211dd93-->
::: {.slide title="Résumé : comparaison des stratégies de décodage (suite)"}

<!--en:408fcbdb-2-->
[Points clés de la section]{.kicker}

<!--en:a28594fa-2-->
| Stratégie | Règle de sélection / troncature | Hyperparamètre clé | Adaptabilité à la forme de la loi | Appels/pas | Cas d'usage principal et mode d'échec |

<!--en:de4e8616-->
| **Échantillonnage top-$k$** | Tire parmi les $k$ premiers rangs de $P_\tau$ | Effectif $k \in \{1, \ldots, \lvert\mathcal{V}\rvert\}$ | **Taille fixe $k$** quelle que soit la confiance | $1$ | Coupe la queue au-delà du rang $k$ ; admet $k-1$ mauvais jetons si la loi est piquée |

<!--en:f6e50e7f-->
| **Top-$p$ (noyau)** | Plus petite tête telle que $\sum_{i=1}^K P_\tau(x_{(i)}) \ge p$ | Masse cumulée $p \in (0, 1)$ (p. ex. $0.9$) | **Adaptatif en masse** (se réduit si piquée, s'élargit si plate) | $1$ | S'adapte à l'entropie ; peut inclure des centaines de jetons de queue à grand $\tau$ |

<!--en:34b4d761-->
| **Échantillonnage min-$p$** | Garde $\{x : P_\tau(x) \ge p_{\min} P_\tau(x_{(1)})\}$ | Plancher relatif $p_{\min}$ (p. ex. $0.05$) | **Adaptatif à la confiance** (proportionnel à $P_{\max}$) | $1$ | Robuste aux températures ; évite d'absorber le bruit de queue sur lois plates |
