<!--en:7902ddfd-->
# Lectures complémentaires

<!--en:cb8b64be-->
Les sections principales de ce chapitre s'en tiennent aux résultats que nous pouvons démontrer proprement et vérifier sur de petits exemples. Chacune des brèves notes ci-dessous prolonge une section en abordant des idées voisines restées hors du parcours central. Si votre temps est compté, commencez par les trois thèmes qui interviennent le plus directement dans la pratique quotidienne : la calibration des modèles, la constante de perte irréductible des lois d'échelle et le compromis biais-variance des estimateurs d'information mutuelle. Le codage par restitution de bits mérite lui aussi le détour tant l'astuce est élégante. La capacité d'un canal et la géométrie de l'information peuvent aisément attendre, et rien dans la suite de l'ouvrage ne dépend de cette page.

<!--en:198fec87-->
## Entropie et fonctions de perte

<!--en:50387741-->
### Calibration après l'entraînement

<!--en:b874e174-->
En principe, minimiser la perte logarithmique en population permet de retrouver les vraies probabilités conditionnelles des classes (:numref:`subsec_mdl-irreducible-loss`), qui sont automatiquement calibrées. Les réseaux de neurones entraînés atteignent toutefois rarement cet optimum. Comme l'ont montré :citet:`Guo.Pleiss.Sun.Weinberger.2017` dans une étude célèbre, les réseaux modernes tendent à pécher dans une direction précise : ils sont trop confiants. Les étiquettes d'entraînement encodées en one-hot en sont largement responsables. Comme elles récompensent l'écartement infini du logit gagnant par rapport aux autres (:numref:`sec_mdl-information_theory`), dès qu'un réseau classe parfaitement le jeu d'entraînement, le seul moyen de continuer à abaisser la perte consiste à écarter toujours davantage ses logits. En fin d'entraînement, ces mêmes auteurs observent que la perte logarithmique hors échantillon recommence à croître alors même que le taux d'erreur de classification hors échantillon reste stable : le réseau est en situation de surapprentissage sur ses estimations de probabilités plutôt que sur ses décisions. La mise à l'échelle par température (:numref:`sec_classification`) corrige une grande partie de cet excès à l'aide d'un unique scalaire ajusté sur un jeu de validation mis de côté. Il s'agit du même paramètre de température qu'en distillation, réemployé ici pour adoucir des prédictions trop tranchées.

<!--en:231481ef-->
Jusqu'où une telle recalibration a posteriori peut-elle aller ? Notons $\bar{\mathbf{p}}(\mathbf{q})$ le vecteur des fréquences empiriques réelles des classes parmi toutes les entrées pour lesquelles le modèle prédit le vecteur de probabilités $\mathbf{q}$. Comme toute entropie croisée se décompose en la somme d'une entropie et d'une divergence KL, appliquer cette identité conditionnellement à chaque vecteur prédit $\mathbf{q}$ scinde la perte logarithmique hors échantillon en deux termes :

<!--en:9284eb3f-->
Le premier terme mesure le défaut de calibration en nats : il s'annule si et seulement si les événements surviennent effectivement aux fréquences annoncées par les probabilités du modèle. Le second terme représente l'incertitude résiduelle sur la vraie étiquette une fois connue la prédiction du modèle. Toute transformation a posteriori des probabilités prédites peut ramener le premier terme vers zéro, mais ne peut jamais abaisser le second. La mise à l'échelle par température n'est qu'une famille à un paramètre de telles transformations, ce qui lui confère une simplicité remarquable, même si un unique scalaire ne saurait corriger un modèle trop confiant sur certaines classes et pas assez sur d'autres. Plus généralement, toute règle de score propre admet une décomposition analogue en un terme de divergence et un terme d'entropie :cite:`Gneiting.Raftery.2007`.

<!--en:e798f114-->
### Entropie relative à une mesure de référence

<!--en:dd615881-->
Dans la :numref:`subsec_mdl-differential-entropy`, nous avons relevé un défaut gênant de l'entropie différentielle : passer des mètres aux centimètres la décale vers le haut de $\ln 100$. Une divergence KL, au contraire, reste inchangée, car les deux densités figurant dans le rapport sont multipliées par le même facteur. Nous pouvons doter l'entropie de cette même invariance par changement de coordonnées en la mesurant par rapport à une densité de référence $m$, via $-\int p \log(p/m)\,dx = -D_{\textrm{KL}}(p\|m)$. L'entropie différentielle ordinaire $h$ n'est autre que le cas particulier $m = 1$ exprimé dans les unités choisies. Comme une densité uniforme de un par mètre ne définit pas la même mesure que un par centimètre, ce décalage de $\ln 100$ trahissait en réalité un changement implicite de référence. :citet:`Jaynes.1968` établit cette forme relative comme limite d'entropies discrètes sur des grilles de plus en plus fines ; grâce à elle, le principe du maximum d'entropie prend la formulation naturelle « rester aussi proche de la mesure de référence que les contraintes le permettent ». Au signe près, la pénalité KL d'un autoencodeur variationnel (:numref:`subsec_mdl-variational-bottleneck`) est une entropie de cette nature où la loi a priori joue le rôle de $m$, raison pour laquelle elle demeure invariante par reparamétrisation lisse de l'espace latent.

<!--en:0b7a4e8f-->
## Codes et compression

<!--en:ee8c3a56-->
### Compression sans modèle explicite

<!--en:ca28237f-->
Tous les compresseurs étudiés dans la :numref:`sec_mdl-coding-compression` s'appuient sur un modèle probabiliste explicite pour prédire le symbole suivant. La famille d'algorithmes de Lempel-Ziv s'affranchit complètement de cette exigence. LZ77 :cite:`Ziv.Lempel.1977` remplace toute sous-chaîne répétée par un court pointeur renvoyant à une occurrence antérieure, tandis que LZ78 :cite:`Ziv.Lempel.1978` construit à la volée un dictionnaire d'expressions à mesure qu'il parcourt le fichier. Fait remarquable, ces deux algorithmes sont *universels* : pour toute source stationnaire ergodique (intuitivement, une source dont les statistiques asymptotiques sont révélées par une seule réalisation suffisamment longue), leur longueur moyenne de code tend vers le vrai débit d'entropie lorsque la taille du fichier croît, sans qu'aucune connaissance préalable de la source ne leur soit fournie. En pratique, toutefois, la convergence vers cette limite est lente. Sur *The Time Machine*, `zlib` (qui associe LZ77 au codage de Huffman) emploie $2.84$ bits par caractère, alors que le simple modèle par comptage de la :numref:`subsec_mdl-lm-compressor`, qui prédit chaque caractère à partir des trois précédents, descend déjà à $2.55$.

<!--en:7e225c8f-->
### Codage par restitution de bits

<!--en:1bdf9c43-->
Un modèle à variables latentes tel qu'un autoencodeur variationnel ne peut pas piloter directement le codeur arithmétique de la :numref:`subsec_mdl-arithmetic-coding`. Celui-ci requiert en effet la probabilité marginale exacte $p(x)$, tandis que le modèle ne fournit que l'ELBO (:numref:`sec_mdl-latent-em-elbo`), une borne inférieure sur $\log p(x)$ construite à l'aide d'une loi a posteriori approchée $q(z \mid x)$. De façon surprenante, cette borne inférieure correspond malgré tout à une longueur de fichier atteignable, grâce à une dualité ingénieuse : décoder un flux compressé équivaut mathématiquement à échantillonner. Si vous alimentez en bits aléatoires un décodeur conçu pour $q(z \mid x)$, il consomme environ $\log_2 1/q(z \mid x)$ bits et produit en sortie un échantillon latent $z$ tiré selon $q$.

<!--en:aedd0e83-->
Le *codage par restitution de bits* (bits-back coding) transforme ce constat en un schéma concret. Supposons que l'émetteur dispose déjà d'un fichier compressé contenant des observations antérieures ; une bonne compression éliminant toute redondance, les bits situés à la fin de ce fichier sont indiscernables de lancers de pièce équilibrés. Pour encoder une nouvelle donnée $x$, l'émetteur emprunte $\log_2 1/q(z \mid x)$ bits à la fin du fichier et les « décode » à l'aide de $q(z \mid x)$ afin de tirer une variable latente $z$. Il encode ensuite $x$ au moyen de $p(x \mid z)$ et $z$ au moyen de la loi a priori $p(z)$, en ajoutant les deux à la suite du fichier. Pour extraire $x$, le récepteur inverse les opérations : il décode $z$ à l'aide de la loi a priori, décode $x$ à l'aide de $p(x \mid z)$, puis *ré-encode* $z$ avec $q(z \mid x)$, restituant exactement les bits empruntés à leur place initiale. Au bilan, le fichier s'est allongé de $\log_2 1/p(x \mid z) + \log_2 1/p(z)$ bits et raccourci de $\log_2 1/q(z \mid x)$ bits, si bien que son accroissement net espéré sous $q$ égale l'opposé de l'ELBO. Comme le récepteur doit défaire les opérations de l'émetteur dans l'ordre « dernier entré, premier sorti », le codeur sous-jacent doit fonctionner comme une pile. L'idée même de restitution de bits remonte à :citet:`Wallace.1990` et à :citet:`Hinton.Van-Camp.1993`, et :citet:`Frey.Hinton.1997` en ont tiré le premier codeur fonctionnel greffé sur un codeur arithmétique classique, lequel se comporte plutôt comme une file. Les systèmes de numération asymétriques :cite:`Duda.2013` fonctionnent naturellement comme une pile, ce qui a permis à :citet:`Townsend.Bird.Barber.2019` de compresser MNIST avec un petit autoencodeur variationnel à un débit très proche de l'opposé de son ELBO.

<!--en:71f3fe1f-->
### Longueur de description au-delà des codes en deux parties

<!--en:90b82ad3-->
Le code en deux parties de la :numref:`subsec_mdl-mdl` encode explicitement les paramètres du modèle avec une précision choisie, ce qui rend la longueur totale de description sensible à la finesse de discrétisation de l'espace des paramètres. Un code *préquentiel* évite tout envoi de paramètres : il encode chaque observation à l'aide du modèle ajusté sur les observations déjà rencontrées, exactement comme le modèle de comptage adaptatif de la :numref:`subsec_mdl-lm-compressor`, de sorte que le coût d'apprentissage du modèle est directement absorbé dans la longueur de code des données. :citet:`Blier.Ollivier.2018` ont utilisé le codage préquentiel pour compresser les étiquettes d'entraînement de réseaux de neurones profonds et ont obtenu des codes nettement plus courts qu'avec des codes en deux parties ou des codes variationnels (qui appliquent le codage par restitution de bits aux poids du réseau). Même un réseau fortement surparamétré compresse efficacement ses étiquettes selon cette mesure. :citet:`Grunwald.2007` développe à la fois les codes préquentiels et le maximum de vraisemblance normalisé, le code qui minimise le regret dans le pire des cas par rapport au meilleur modèle de la classe choisi rétrospectivement. Pousser ce point de vue de la compression jusqu'à sa limite théorique mène à la complexité de Kolmogorov, longueur du plus court programme informatique produisant les données, qui unifie toutes ces approches bien qu'elle soit notoirement non calculable :cite:`Li.Vitanyi.2019`.

<!--en:aa0d5d2d-->
### La constante d'une loi d'échelle

<!--en:8c0f0f75-->
Dans la :numref:`sec_scaling-laws`, la perte hors échantillon des modèles de langage à travers de nombreuses échelles est modélisée comme la somme d'une constante $E$ et de deux termes en loi de puissance, décroissant respectivement avec le nombre de paramètres et avec le nombre de *jetons* (token) d'entraînement :cite:`hoffmann2022training`. Il est tentant d'interpréter $E$ comme l'entropie véritable de la langue naturelle et, dans le meilleur des cas, $E$ correspond effectivement au débit d'entropie par jeton (:numref:`subsec_mdl-entropy-rate`), le plancher sous lequel aucune perte espérée ne peut descendre. En pratique, cependant, $E$ n'est qu'une constante de régression extrapolée à partir de pertes toutes situées nettement au-dessus d'elle, et non une mesure directe du débit d'entropie. Les travaux antérieurs menés par :citet:`kaplan2020scaling` ajustaient des courbes d'échelle analogues sans aucune constante additive, approximation vouée à échouer à suffisamment grande échelle puisque la perte ne saurait franchir le plancher d'entropie. Gardez également à l'esprit que $E$ est mesurée par jeton : des constantes ajustées avec différents *segmenteurs* (tokenizer) ne peuvent être comparées directement qu'après conversion en bits par octet (:numref:`subsec_bits-per-byte`).

<!--en:91d5bbee-->
## Comparaison de distributions

<!--en:41aa6e51-->
### Divergences de Rényi et confidentialité différentielle

<!--en:e2855dc6-->
Quelle quantité d'information un algorithme aléatoire divulgue-t-il au sujet d'un individu particulier du jeu d'entraînement lorsqu'on l'exécute de manière répétée ? La confidentialité différentielle formalise cette fuite sous la forme d'une divergence entre les lois de sortie de l'algorithme exécuté sur deux jeux de données qui ne diffèrent que par cet unique enregistrement. Comme la descente de gradient stochastique (SGD) différentiellement privée injecte du bruit à chaque pas de gradient et s'exécute sur des milliers d'itérations, il nous faut une divergence qui se compose simplement au fil d'étapes indépendantes. La divergence de Rényi d'ordre $\alpha$ :cite:`Renyi.1961`,

<!--en:09037f16-->
possède précisément cette propriété. Remarquez que le logarithme se trouve *à l'extérieur* de la somme, tandis qu'une f-divergence applique sa fonction convexe à l'intérieur. Comme la somme se factorise sur des coordonnées indépendantes, le logarithme transforme ce produit en somme : $D_\alpha$ s'additionne donc directement sur des étapes indépendantes, tout comme la divergence KL et contrairement à la divergence du $\chi^2$ ou à la distance en variation totale. La confidentialité différentielle de Rényi :cite:`Mironov.2017` majore $D_\alpha$ sur un seul pas bruité, puis additionne cette borne sur toute la durée de l'entraînement. Bien que la divergence KL s'additionne elle aussi d'un pas à l'autre, elle ne contrôle le logarithme du rapport des densités $\log(p(x)/q(x))$ qu'en moyenne. Comme $D_\alpha$ croît de façon monotone avec $\alpha$, interpolant entre la divergence KL lorsque $\alpha \to 1$ et le logarithme du rapport dans le pire des cas lorsque $\alpha \to \infty$, choisir un ordre $\alpha$ élevé protège également contre des sorties rares mais à forte fuite. :citet:`Van-Erven.Harremoes.2014` dressent un catalogue complet de ces limites et inégalités, et l'exercice :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`d de la :numref:`sec_mdl-divergences-distances` relie $D_\alpha$ aux $\alpha$-divergences.

<!--en:61740827-->
### Géométrie de l'information

<!--en:ca692b58-->
Dans la :numref:`sec_mdl-divergences-distances`, un rapide développement de Taylor a montré que toute f-divergence lisse entre $q_{\boldsymbol\theta + \mathbf{h}}$ et $q_{\boldsymbol\theta}$ se réduit au second ordre à la forme quadratique $\tfrac12 f''(1)\, \mathbf{h}^\top \mathbf{I}(\boldsymbol\theta)\, \mathbf{h}$ associée à la matrice d'information de Fisher. Ce qui pourrait passer pour une coïncidence algébrique est en réalité inévitable, comme l'établit le théorème de Chentsov. Une forme quadratique définie positive attribue une longueur à chaque déplacement infinitésimal $\mathbf{h}$, munissant l'espace des lois de probabilité d'une structure de variété riemannienne (qui mesure les déplacements locaux, tandis que les distances de la :numref:`sec_mdl-what-is-a-divergence` mesurent l'écart global entre deux distributions). Pour des lois sur un ensemble fini, Chentsov a démontré que l'information de Fisher est, à une constante multiplicative strictement positive près, l'*unique* métrique riemannienne invariante lorsqu'on remplace les données brutes par une statistique exhaustive :cite:`Cencov.1982`. Toute f-divergence partage cette invariance : comme les données peuvent être rééchantillonnées à partir d'une statistique exhaustive sans connaître $\boldsymbol\theta$, l'inégalité de traitement des données de la :numref:`subsec_mdl-f-div-data-processing` s'applique dans les deux sens et impose l'égalité. Par conséquent, l'approximation quadratique locale de toute f-divergence lisse est nécessairement proportionnelle à l'information de Fisher. Effectuer des pas de gradient dont la longueur est mesurée dans cette géométrie conduit au gradient naturel, que K-FAC approche par un produit de Kronecker par couche (:numref:`subsec_mdl-preconditioning-ladder`), et la région de confiance en divergence KL de la :numref:`sec_ppo` n'est autre, au second ordre, qu'une boule pour cette métrique. :citet:`Amari.2016` développe pleinement cette perspective géométrique et montre comment le maximum de vraisemblance ainsi que les deux étapes de l'algorithme EM (:numref:`sec_mdl-latent-em-elbo`) s'interprètent comme des projections orthogonales.

<!--en:e66547a1-->
### Divergences de Sinkhorn et distance de Wasserstein tranchée

<!--en:ae9603d6-->
Utiliser une distance de transport optimal comme fonction de perte pratique sur des mini-lots en grande dimension se heurte à deux obstacles : le coût de calcul et le biais statistique. La régularisation entropique (:numref:`subsec_mdl-sinkhorn`) lève l'obstacle calculatoire, mais introduit un biais subtil : le coût de transport régularisé d'une distribution vers elle-même est strictement non nul, si bien qu'un modèle entraîné à le minimiser tend à se contracter vers une distribution plus étroite que celle des données. La divergence de Sinkhorn étudiée dans l'exercice :exref:`ex_mdl-divergences-distances-sinkhorn-divergences` de la :numref:`sec_mdl-test-functions-transport` corrige ce biais en retranchant la moyenne des deux coûts d'auto-transport. Au-delà de cet exercice se trouve le théorème qui en fait un objectif d'entraînement fiable : sur un domaine borné, avec pour coût élémentaire la distance euclidienne ou son carré, la divergence de Sinkhorn est positive, s'annule si et seulement si les deux distributions coïncident, et tend vers zéro si et seulement si le modèle converge en loi vers les données :cite:`Feydy.Sejourne.Vialard.ea.2019`.

<!--en:04881087-->
La distance de Wasserstein *tranchée* (sliced Wasserstein) emprunte une tout autre voie. Si l'on projette deux échantillons de grande dimension sur une même droite, le transport optimal unidimensionnel se ramène à un simple tri des valeurs projetées (:numref:`sec_mdl-optimal-transport`). Moyenner ce coût unidimensionnel sur un grand nombre de directions aléatoires définit la distance de Wasserstein tranchée :cite:`Bonneel.Rabin.Peyre.ea.2015`. Sa limite en grande dimension tient à ce qu'une direction tirée au hasard s'aligne rarement avec le sous-espace où les deux distributions diffèrent réellement. Pour contourner cette difficulté, :citet:`Deshpande.Zhang.Schwing.2018` entraînent un discriminateur à extraire des caractéristiques informatives et calculent la distance de Wasserstein tranchée dans cet espace de caractéristiques appris plutôt que sur les pixels bruts.

<!--en:1f2dd48b-->
### Critiques lipschitziens dans les GAN de Wasserstein

<!--en:295af25a-->
La forme duale de Kantorovich-Rubinstein étudiée dans la :numref:`sec_mdl-optimal-transport` optimise sur l'ensemble des fonctions 1-lipschitziennes, contrainte qu'un réseau de neurones ordinaire ne vérifie pas spontanément. La :numref:`sec_gan_objectives` compare les trois principaux moyens de l'imposer (écrêtage des poids, normalisation spectrale et pénalités de gradient), tandis que la :numref:`sec_gan_convergence` examine en détail les pénalités de gradient. En particulier, la pénalité introduite par :citet:`Gulrajani.Ahmed.Arjovsky.ea.2017` pousse la norme du gradient du critique vers un en des points aléatoires interpolés entre échantillons réels et échantillons générés, traduisant la propriété géométrique selon laquelle un critique optimal possède une pente unité le long des rayons de transport reliant les points appariés (exercice :exref:`ex_mdl-test-functions-transport-optimal-critics`d de la :numref:`sec_mdl-test-functions-transport`).

<!--en:7f1cebf5-->
### Descente de gradient variationnelle de Stein

<!--en:bb75a17e-->
Tirer des échantillons d'une distribution $Q$ connue uniquement par son score $s_Q$ exige d'ordinaire de simuler une longue marche aléatoire stochastique (:numref:`sec_mdl-scores`). Dans la :numref:`sec_mdl-ksd`, nous avons vu que l'écart de Stein à noyau mesure l'écart entre une distribution empirique $P$ et un tel modèle $Q$. La descente de gradient variationnelle de Stein :cite:`Liu.Wang.2016` transforme cet écart en un algorithme déterministe qui transporte activement un ensemble de particules vers $Q$. Partant d'un nuage initial quelconque de distribution $P$, chaque particule $y$ se déplace par petits pas le long du champ de vitesse

<!--en:c2cab908-->
Les deux termes figurant sous l'espérance jouent des rôles complémentaires. Le premier est une moyenne pondérée par le noyau des scores au voisinage de $y$, qui pousse les particules vers les régions de forte densité de probabilité. Le second est une force répulsive qui éloigne $y$ de ses voisines, reprenant le rôle joué par le bruit aléatoire dans la dynamique de Langevin ; sans lui, toutes les particules s'effondreraient sur un même mode. Normalisé à la boule unité de l'espace de Hilbert à noyau reproduisant de la :numref:`sec_mdl-ksd`, ce champ de vitesse donne la direction de plus forte pente pour $D_{\textrm{KL}}(P\|Q)$, faisant décroître la divergence KL au taux $\|v\| = \mathrm{KSD}(P, Q)$. Il est remarquable que le même opérateur de Stein fournisse à la fois un test d'adéquation et une règle de transport de particules. Bien que l'évolution réclame toujours de nombreux petits pas, les mises à jour sont déterministes et les particules se répartissent de façon coopérative, ce qui rend la méthode bien adaptée à l'approximation d'une loi a posteriori avec seulement quelques dizaines de particules, par exemple pour les poids d'un petit réseau de neurones dans l'article original.

<!--en:0e8ee723-->
## Information mutuelle

<!--en:c8b9966a-->
### Codes approchant la capacité

<!--en:5b7fc8fe-->
Le théorème du codage de canal de Shannon (:numref:`subsec_mdl-channel-capacity`) garantit la possibilité d'une communication fiable à tout débit strictement inférieur à la capacité du canal, mais sa démonstration repose sur des dictionnaires de code aléatoires dont le décodage demande un temps exponentiel. Il a fallu plusieurs décennies pour combler le fossé séparant ce théorème d'existence des implémentations matérielles pratiques. Les codes à contrôle de parité de faible densité (LDPC), décodés efficacement par passage de messages sur un graphe de facteurs creux, s'approchent remarquablement près de la capacité en pratique :cite:`Richardson.Urbanke.2008`. Les codes polaires :cite:`Arikan.2009` franchissent une étape supplémentaire : ils constituent la première famille explicite de codes dont il est démontré qu'elle atteint la capacité sur les canaux symétriques à entrée binaire, avec un encodage et un décodage en $O(n \log n)$ opérations pour une longueur de bloc $n$. Les normes modernes de communication sans fil 5G mettent ces deux familles à profit.

<!--en:4cf7227a-->
### Compression avec perte apprise

<!--en:3a5bd207-->
Dans la :numref:`subsec_mdl-rate-distortion`, nous avons établi la courbe débit-distorsion exacte d'une source gaussienne. Pour des photographies naturelles, aucune fonction débit-distorsion explicite n'est connue, de sorte que tout codec d'images appris correspond à un point de fonctionnement pratique situé au-dessus de cette frontière inconnue. :citet:`Balle.Laparra.Simoncelli.2017` entraînent conjointement trois composantes : un encodeur, un décodeur et un *modèle d'entropie* qui définit une distribution de probabilité apprise sur la représentation latente quantifiée. Comme l'arrondi a un gradient nul presque partout, ils remplacent la quantification par un bruit uniforme additif pendant l'entraînement. Leur objectif minimise $R + \lambda D$, où le débit $R$ est la longueur de codage arithmétique de la représentation latente sous le modèle d'entropie (:numref:`sec_mdl-coding-compression`) et $D$ la distorsion de reconstruction de l'image décodée ; faire varier $\lambda$ parcourt la courbe débit-distorsion du codec en sélectionnant le point de pente $-\lambda$. Dans un travail ultérieur, :citet:`Balle.Minnen.Singh.ea.2018` conditionnent ce modèle d'entropie par une seconde variable latente plus compacte appelée *hyper-a priori*, qui capte les variations spatiales de complexité de l'image et réduit sensiblement le débit binaire à qualité visuelle égale.

<!--en:4071a501-->
## Estimation de l'information mutuelle

<!--en:9164835c-->
### Bornes supérieures

<!--en:d22a5b6d-->
Tous les estimateurs variationnels développés dans la :numref:`sec_mdl-mi-estimation` constituent des bornes *inférieures* de l'information mutuelle. Cela convient lorsqu'on cherche à maximiser l'information partagée, mais ne permet nullement de certifier qu'une représentation apprise conserve *peu* d'information sur un attribut sensible ou protégé qu'elle est censée effacer. Obtenir une véritable borne supérieure exige d'accéder à la densité conditionnelle $p(z \mid x)$, ce qu'offre un encodeur stochastique. Le goulot d'étranglement variationnel de l'information (:numref:`subsec_mdl-variational-bottleneck`) fournit une telle borne supérieure à l'aide d'une approximation marginale fixée $r(z)$. La borne supérieure contrastive par rapport de log-vraisemblances, ou CLUB :cite:`Cheng.Hao.Dai.ea.2020`, élimine complètement le recours à $r(z)$ : elle calcule la moyenne de $\log p(z \mid x)$ sur les paires appariées d'un mini-lot et en retranche la moyenne sur les paires non appariées. Lorsque $p(z \mid x)$ est la vraie densité de l'encodeur, CLUB majore l'information mutuelle en espérance. Entre une représentation et un attribut protégé, en revanche, aucune densité conditionnelle analytique n'est disponible, et il faut ajuster un réseau de neurones à sa place. La borne supérieure n'est alors valide que si la loi conditionnelle ajustée est plus proche, au sens de la divergence KL, de la vraie loi conjointe que du produit des marginales, condition impossible à vérifier sans connaître précisément la densité qui faisait défaut au départ.

<!--en:5c8575b1-->
### Biais et variance des bornes

<!--en:c8d02af2-->
Même munies du critique optimal exact, les bornes variationnelles se heurtent à un compromis sévère : la borne NWJ est sans biais en moyenne mais souffre d'une forte variance, tandis qu'InfoNCE présente une faible variance mais plafonne à $\log N$ (:numref:`subsec_mdl-exact-critics`). :citet:`Poole.Oord.Alemi.ea.2019` introduisent un paramètre de mélange unique interpolant continûment entre ces deux bornes, ce qui permet de régler finement ce compromis. Pis encore, :citet:`Song.Ermon.2020b` démontrent que cette explosion de variance est fondamentale et non liée au choix d'un objectif particulier : tant pour NWJ que pour la borne de Donsker-Varadhan, la variance de l'estimateur croît exponentiellement avec la vraie information mutuelle, y compris avec un critique exact. Leur remède consiste à écrêter le rapport de densités prédit par le critique, ce qui maîtrise la variance au prix de l'introduction d'un biais. En somme, toutes les solutions connues déplacent l'erreur entre biais et variance plutôt que de la supprimer.

<!--en:6ab2338b-->
La vraie valeur de l'information mutuelle étant rarement connue sur des données réelles, ces mêmes auteurs proposent des tests élémentaires d'auto-cohérence ne nécessitant aucune vérité terrain : un estimateur fiable doit rester inchangé lorsqu'on concatène à l'une des variables une fonction déterministe de celle-ci, et il doit doubler lorsqu'on remplace un couple $(X, Y)$ par deux copies indépendantes de lui-même. Sur des jeux de données d'images, les estimateurs usuels qu'ils évaluent échouent à ces tests élémentaires. En guise de règle pratique, comparez systématiquement toute estimation d'information mutuelle de plusieurs nats au logarithme de la taille du lot, et ne faites confiance à un estimateur sur vos propres données qu'après avoir vérifié qu'il y satisfait ces tests de cohérence.

<!--en:161096d4-->
### Réseaux bruités et perspective du goulot d'étranglement

<!--en:9cf578d6-->
Le débat sur la compression présenté dans la :numref:`subsec_mdl-compression-debate` s'est ouvert lorsque :citet:`Tishby.Zaslavsky.2015` ont proposé de situer chaque couche d'un réseau de neurones par rapport à la frontière du goulot d'étranglement de l'information (:numref:`sec_mdl-information-bottleneck`), qui retrace le maximum de $I(Y; Z)$ atteignable à $I(X; Z)$ donné. Comme nous l'avons vu dans cette sous-section, l'idée bute toutefois sur un écueil mathématique : dans un réseau déterministe alimenté par des entrées continues, $I(X; Z)$ est formellement infinie, ce qui ne laisse aucune courbe de compression finie à suivre. :citet:`Goldfeld.Berg.Greenewald.ea.2019` rendent la question bien posée en injectant un léger bruit gaussien dans les activations cachées, ce qui rend $I(X; Z)$ finie. Dans ce modèle bruité, $I(X; Z)$ peut bel et bien décroître au cours de l'entraînement, et les auteurs attribuent cette baisse à un regroupement géométrique à mesure que les représentations cachées d'une même classe se rapprochent les unes des autres. Selon eux, c'est ce regroupement que détectaient en réalité les estimations antérieures d'information mutuelle par histogrammes sur des réseaux déterministes.

<!--en:e8db4f80-->
## Ressources générales en théorie de l'information

<!--en:f3e47eb0-->
**Ouvrages**

<!--en:5d2dbe48-->
- [Elements of Information Theory — Cover & Thomas](https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X) : l'ouvrage de référence de niveau master qui développe depuis les premiers principes l'entropie, la divergence KL (appelée ici entropie relative), l'information mutuelle et leurs règles de chaînage, ainsi que le codage de source, la capacité de canal et la théorie débit-distorsion ; accompagne la :numref:`sec_mdl-information_theory`, la :numref:`sec_mdl-coding-compression` et la :numref:`sec_mdl-mutual-information`.

<!--en:1c9c53df-->
- [Information Theory, Inference, and Learning Algorithms — David MacKay](https://www.inference.org.uk/mackay/itila/) : disponible gratuitement en ligne ; tisse un lien constant entre théorie de l'information et apprentissage automatique, avec des chapitres sur les codes par symboles et les codes de flux (dont le codage arithmétique) qui accompagnent la :numref:`sec_mdl-coding-compression`.

<!--en:1fa9ddc6-->
- [Information Theory: From Coding to Learning — Polyanskiy & Wu](https://www.cambridge.org/9781108832908) : manuel moderne de second et troisième cycles orienté vers la statistique et l'apprentissage automatique, dont le traitement des f-divergences, des représentations variationnelles et du traitement des données accompagne la :numref:`sec_mdl-divergences-distances` et la :numref:`sec_mdl-mutual-information` ; les [MIT 6.441 lecture notes](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/pages/lecture-notes/) dont est issu l'ouvrage sont librement accessibles.

<!--en:4940a6ad-->
- [Computational Optimal Transport — Peyré & Cuturi](https://optimaltransport.github.io/book/) : couvre les distances de Wasserstein, la régularisation entropique et les itérations de Sinkhorn pour la science des données, en appui au volet transport de la :numref:`sec_mdl-test-functions-transport` ; le texte intégral est également disponible sur [arXiv](https://arxiv.org/abs/1803.00567).

<!--en:ae356d1b-->
- [The Minimum Description Length Principle — Peter Grünwald](https://mitpress.mit.edu/9780262072816/the-minimum-description-length-principle/) : développe l'apprentissage statistique sous l'angle de la compression de données via les codes en deux parties et les codes universels, prolongeant la :numref:`subsec_mdl-mdl` ; les idées essentielles sont également exposées dans un [tutoriel librement accessible](https://arxiv.org/abs/math/0406077).

<!--en:b4a79945-->
**Cours, tutoriels et logiciels**

<!--en:912d6a39-->
- [Stanford EE376A Information Theory — Tsachy Weissman](https://web.stanford.edu/class/ee376a/) : cours accessible accompagné de [notes de cours](https://web.stanford.edu/class/ee376a/files/scribes/lecture_notes.pdf) publiques rédigées par les étudiants portant sur l'entropie, les codes préfixes et les ensembles typiques, en complément de la :numref:`sec_mdl-information_theory` et de la :numref:`sec_mdl-coding-compression`.

<!--en:268070ac-->
- [Visual Information Theory — Christopher Olah](https://colah.github.io/posts/2015-09-Visual-Information/) : introduction visuelle et intuitive partant de la longueur des mots de code pour construire l'entropie, l'entropie croisée et l'information mutuelle ; accompagne la :numref:`sec_mdl-information_theory`, la :numref:`sec_mdl-coding-compression` et la :numref:`sec_mdl-mutual-information`.

<!--en:ce625855-->
- [From GAN to WGAN — Lilian Weng](https://lilianweng.github.io/posts/2017-08-20-gan/) : synthèse limpide comparant les pertes KL, de Jensen-Shannon et de Wasserstein pour les modèles génératifs, en parallèle de la :numref:`sec_mdl-divergences-distances` et de la :numref:`sec_mdl-test-functions-transport`.

<!--en:bc259aa4-->
- [POT: Python Optimal Transport — Flamary et al.](https://pythonot.github.io/) : bibliothèque Python open source proposant des solveurs tant pour le transport optimal exact que pour les itérations de Sinkhorn à régularisation entropique, utile pour calculer les distances de la :numref:`sec_mdl-optimal-transport` sur vos propres jeux de données.

<!--en:13e6eab6-->
- [Generative Modeling by Estimating Gradients of the Data Distribution — Yang Song](https://yang-song.net/blog/2021/score/) : tutoriel accessible expliquant pourquoi les fonctions de score évitent les constantes de normalisation et comment le score matching les ajuste aux données (couvrant la :numref:`sec_mdl-scores`) avant d'aborder l'échantillonnage et les modèles de diffusion.

<!--en:d63f4e40-->
**Articles fondateurs**

<!--en:ab57dafd-->
- [Language Modeling Is Compression — Delétang et al.](https://arxiv.org/abs/2309.10668) : associe un codeur arithmétique aux probabilités du jeton suivant prédites par un modèle de langage, exactement selon le principe illustré dans la :numref:`subsec_mdl-lm-compressor`.

<!--en:6a1067d6-->
- [f-GAN: Training Generative Neural Samplers using Variational Divergence Minimization — Nowozin et al.](https://arxiv.org/abs/1606.00709) : montre que toute f-divergence engendre un objectif d'entraînement antagoniste via la borne inférieure issue de sa conjuguée de Fenchel, telle qu'établie dans la :numref:`sec_mdl-f-gan-dual`.

<!--en:ebed8555-->
- [A Kernel Two-Sample Test — Gretton et al.](https://jmlr.org/papers/v13/gretton12a.html) : introduit l'écart maximal des moyennes (MMD), son estimateur sans biais à deux échantillons et le test d'hypothèse associé étudiés dans la :numref:`sec_mdl-ipm-mmd`.

<!--en:ac6b4748-->
- [Wasserstein GAN — Arjovsky et al.](https://arxiv.org/abs/1701.07875) : remplace la divergence de Jensen-Shannon par la distance de Wasserstein-1 afin que les gradients demeurent informatifs même lorsque les supports ne se recouvrent pas ; accompagne la :numref:`sec_mdl-optimal-transport`.

<!--en:d6f3fa17-->
- [Estimation of Non-Normalized Statistical Models by Score Matching — Aapo Hyvärinen](https://jmlr.org/papers/v6/hyvarinen05a.html) : ajuste des modèles non normalisés en alignant le gradient de leur log-densité sur celui des données et en éliminant le score inconnu des données par intégration par parties, les deux étapes clés de la :numref:`sec_mdl-scores`.

<!--en:58989f40-->
- [A Kernelized Stein Discrepancy for Goodness-of-fit Tests — Liu, Lee & Jordan](https://proceedings.mlr.press/v48/liub16.html) : teste si un échantillon provient d'un modèle connu uniquement par son score au moyen d'évaluations de noyau par paires, tel que présenté dans la :numref:`sec_mdl-ksd`.

<!--en:9c21094d-->
- [The Information Bottleneck Method — Tishby, Pereira & Bialek](https://arxiv.org/abs/physics/0004057) : formule le problème consistant à compresser $X$ tout en préservant l'information pertinente sur $Y$, cadre étudié dans la :numref:`sec_mdl-information-bottleneck`.

<!--en:a3fdafab-->
- [Estimating Mutual Information — Kraskov, Stögbauer & Grassberger](https://arxiv.org/abs/cond-mat/0305641) : estime l'information mutuelle de variables continues à partir des distances aux plus proches voisins, fournissant l'estimateur de la :numref:`subsec_mdl-ksg` sur lequel repose la fonction [`mutual_info_regression`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_regression.html) de scikit-learn.

<!--en:9fed735f-->
- [On Variational Bounds of Mutual Information — Poole et al.](https://arxiv.org/abs/1905.06922) : unifie dans un même cadre les bornes de Barber-Agakov, de Donsker-Varadhan, NWJ et InfoNCE et analyse leurs compromis biais-variance, en accompagnement de la :numref:`sec_mdl-mi-variational-bounds`.

<!--en:e06d1664-->
- [Representation Learning with Contrastive Predictive Coding — van den Oord et al.](https://arxiv.org/abs/1807.03748) : introduit la perte InfoNCE comme borne inférieure de l'information mutuelle pour l'apprentissage auto-supervisé de représentations, telle que développée dans la :numref:`sec_mdl-infonce`.

<!--en:e67f7d89-->
[Discussions](https://d2l.discourse.group/t/36867)
