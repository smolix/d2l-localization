<!--en:c8fb8f93-->
# Calcul bayésien

<!--en:dd8b4548-->
Tout au long de la partie Fondamentaux de cet ouvrage, nous avons entraîné chaque modèle jusqu'à un unique vecteur de paramètres, soit par maximum de vraisemblance, soit, en présence d'un régularisateur, par l'estimation du maximum a posteriori (MAP) située au sommet de la distribution a posteriori. Dans la :numref:`sec_mdl-maximum_likelihood`, nous avons franchi une étape supplémentaire en associant une barre d'erreur à cette estimation. Même alors, nos prédictions provenaient toujours de cet unique vecteur, bien que de nombreux autres vecteurs de paramètres expliquent presque aussi bien les données d'entraînement. Dans quelle mesure ces modèles plausibles sont-ils en désaccord, et que devons-nous prédire lorsqu'ils le sont ?

<!--en:a5eeb3dc-->
Considérons un exemple concret : une régression logistique munie d'une ordonnée à l'origine et d'une pente, ajustée sur vingt points étiquetés dont les entrées se situent entre $0$ et $4$. Pour une entrée de test égale à $-3$, bien en deçà des données d'entraînement, la droite MAP ajustée attribue à l'étiquette $1$ une probabilité d'environ quatre millièmes. Pourtant, d'autres vecteurs de paramètres qui ajustent presque aussi bien les vingt points y divergent de plusieurs ordres de grandeur. Si nous moyennons leurs prédictions en pondérant chaque vecteur selon sa plausibilité au vu des données, la probabilité obtenue est presque cinq fois plus élevée. Pour une entrée égale à $2$, au cœur des données d'entraînement, la prédiction à un seul vecteur et la prédiction moyennée s'accordent à $0.01$ près. Pour un événement rare, tel qu'une alerte à la fraude ou un diagnostic médical, un facteur cinq sur la probabilité prédite peut modifier la décision que nous prenons.

<!--en:f8a496ba-->
Cette moyenne pondérée est la prédiction bayésienne, et son calcul est un problème aussi ancien que la règle de Bayes elle-même. La distribution a posteriori divise par l'évidence, une intégrale sur tous les vecteurs de paramètres qui n'admet que rarement une expression explicite. En 1774, Laplace a contourné cette intégrale en remplaçant la distribution a posteriori d'une proportion par la loi gaussienne qui épouse son sommet. En 1953, Metropolis et ses collègues ont montré comment faire parcourir les états à une marche aléatoire proportionnellement à une distribution dont la constante de normalisation est inconnue :cite:`Metropolis.Rosenbluth.Rosenbluth.ea.1953`. Dès les années 1990, les chercheurs avaient également transformé le problème d'intégration en un problème d'optimisation. Une même astuce fédératrice traverse toutes ces méthodes : nous pouvons moyenner selon une distribution connue seulement à une constante de normalisation près, car chaque méthode repose uniquement sur des rapports de densités dans lesquels la constante inconnue s'élimine.

<!--en:dc8db4dd-->
Dans cette section, nous développons quatre approches en posant tour à tour quatre questions. Premièrement, pouvons-nous approcher la distribution a posteriori par la gaussienne qui épouse son sommet ? Deuxièmement, pouvons-nous tirer selon une distribution plus simple et corriger chaque tirage ? Troisièmement, une marche aléatoire peut-elle passer dans chaque région un temps proportionnel à sa masse a posteriori ? Quatrièmement, pouvons-nous optimiser une distribution simple pour la rendre aussi proche que possible de la distribution a posteriori ? Chacune des trois premières méthodes corrige une limitation de la précédente, tandis que la quatrième remplace l'échantillonnage par l'optimisation. Une distribution a posteriori de faible dimension offre le cadre le plus limpide pour étudier une loi connue à une constante près, mais ces mêmes idées réapparaissent dans tout l'ouvrage ; la :numref:`sec_mdl-bayes-decision-map` répertorie les chapitres où chacune revient. Toutes quatre visent à calculer la distribution **prédictive a posteriori** d'une étiquette $y_\star$ pour une nouvelle entrée $\mathbf x_\star$,

<!--en:56d3a49b-->
qui moyenne les prédictions de tous les vecteurs de paramètres en les pondérant par leur densité a posteriori sachant les données $\mathcal D$.

<!--en:50b3a1d0-->
## La distribution a posteriori de la régression logistique bayésienne

<!--en:3c881b17-->
Pour comparer équitablement des méthodes d'approximation, il nous faut une distribution a posteriori dépourvue de forme explicite mais contrôlable par rapport à la réponse exacte. Rappelons qu'une distribution a priori est *conjuguée* à une vraisemblance lorsque la distribution a posteriori demeure dans la même famille que la distribution a priori, tout comme une loi a priori bêta sur une pièce reste bêta après un nombre quelconque de lancers (:numref:`sec_mdl-exponential-family`). Une distribution a priori gaussienne n'est pas conjuguée à la vraisemblance logistique : nous pouvons évaluer la densité a posteriori non normalisée en tout vecteur de paramètres, mais nous ne pouvons pas l'intégrer analytiquement. Comme notre exemple fil rouge ne comporte que deux paramètres, une grille bidimensionnelle fine fournit néanmoins une référence exacte à l'aune de laquelle chaque approximation peut être jugée.

<!--en:f4e69488-->
### Le modèle et sa distribution a posteriori non normalisée

<!--en:ec26581d-->
En régression logistique unidimensionnelle, chaque étiquette binaire $y_i\in\{0,1\}$ possède une probabilité déterminée par une fonction affine de l'entrée $x_i$,

<!--en:782f71ac-->
où $\mathbf z_i=(1,x_i)^\top$. La probabilité prédite franchit $\tfrac12$ là où la fonction affine s'annule, en $x=-\theta_0/\theta_1$, tandis que la pente $\theta_1$ régit la raideur de la montée en ce point. Nous plaçons des distributions a priori gaussiennes indépendantes $\theta_j\sim\mathcal N(0,\tau^2)$ sur l'ordonnée à l'origine et la pente, d'écart-type a priori $\tau$. D'après la règle de Bayes, la distribution a posteriori est proportionnelle au produit de la vraisemblance des $n$ étiquettes par la distribution a priori :

<!--en:29d185d3-->
Le produit entre crochets correspond à la vraisemblance et le facteur exponentiel à la distribution a priori. La constante de normalisation manquante est l'**évidence** $p(\mathcal D)=\int p(\mathcal D,\boldsymbol\theta)\,d\boldsymbol\theta$, une intégrale sur tous les vecteurs de paramètres dépourvue de forme explicite. Nous notons le membre de droite $\widetilde p(\boldsymbol\theta)=p(\mathcal D,\boldsymbol\theta)$, la *distribution a posteriori non normalisée*, de sorte que la distribution a posteriori normalisée s'écrit simplement $\widetilde p/p(\mathcal D)$.

<!--en:40dd6cec-->
Pour notre jeu de données fil rouge, nous prenons $n=20$ entrées tirées uniformément dans $[0,4]$ et générons les étiquettes à partir du vrai vecteur de paramètres $\boldsymbol\theta^\star=(-3,1.5)$, dont la courbe de probabilité franchit $\tfrac12$ en $x=2$ et passe de $\operatorname{sigmoid}(-3)\approx0.05$ en $x=0$ à $\operatorname{sigmoid}(3)\approx0.95$ en $x=4$. Nous fixons la variance a priori à $\tau^2=4$. Avec vingt points de données, la distribution a posteriori reste suffisamment étalée pour que chaque effet d'approximation étudié dans cette section ressorte nettement. Plutôt que de tirer un nouveau jeu de données à chaque exécution, nous figeons un tirage représentatif de vingt points (choisi comme le plus typique parmi 1500 jeux de données simulés au regard des résumés a posteriori mesurés plus bas) afin de pouvoir citer des valeurs numériques de référence concrètes. Chaque échantillonneur que nous exécutons utilise néanmoins de nouveaux nombres aléatoires ; ses résultats sont donc présentés sous forme de plages typiques. Dans le code, `log_joint` évalue $\log\widetilde p$, en utilisant `logaddexp(0, z)` pour $\log(1+e^z)$ afin d'éviter tout dépassement numérique pour les grands logits.

<!--en:2f12e9a6-->
### Le gradient et la hessienne

<!--en:6d4ca8a0-->
Plusieurs des méthodes ci-dessous s'appuient sur la pente et la courbure de $\log\widetilde p$ ; il vaut donc la peine de les établir une fois pour toutes dès maintenant. La dérivation de chaque terme de log-vraisemblance $y_i\,\mathbf z_i^\top\boldsymbol\theta-\log(1+e^{\mathbf z_i^\top\boldsymbol\theta})$ donne $(y_i-p_i)\,\mathbf z_i$, où $p_i=\operatorname{sigmoid}(\mathbf z_i^\top\boldsymbol\theta)$, tandis que la distribution a priori gaussienne contribue pour $-\boldsymbol\theta/\tau^2$. En empilant les lignes d'entrée $\mathbf z_i^\top$ dans la matrice $\mathbf Z$ de taille $n\times2$, nous obtenons le gradient $\nabla\log\widetilde p(\boldsymbol\theta)=\mathbf Z^\top(\mathbf y-\mathbf p)-\boldsymbol\theta/\tau^2$. Sa géométrie est limpide : chaque point d'entraînement pousse légèrement $\boldsymbol\theta$ dans la direction $\mathbf z_i$ proportionnellement à son résidu de prédiction $y_i-p_i$, et le terme a priori rappelle doucement les paramètres vers l'origine. Une seconde dérivation fournit l'opposé de la hessienne :

<!--en:cffc8b91-->
Ici, le terme lié aux données est une matrice de Gram pondérée des entrées. Comme chaque poids $p_i(1-p_i)\le\tfrac14$ culmine en $p_i=\tfrac12$, ce sont les points sur lesquels le modèle est le plus incertain qui apportent le plus de courbure. L'ajout du terme a priori $\tau^{-2}\mathbf I$ relève chaque valeur propre d'au moins $\tau^{-2}$, de sorte que $\mathbf H(\boldsymbol\theta)$ est partout définie positive. Ainsi, la log-densité a posteriori est strictement concave et possède un unique maximum. Même lorsque les données d'entraînement sont linéairement séparables, ce maximum demeure fini, car la log-vraisemblance n'est jamais strictement positive tandis que la pénalité quadratique a priori décroît sans borne dans toutes les directions.

<!--en:8c12720e-->
Avec seulement deux paramètres, écrire ces dérivées à la main ne pose aucune difficulté. Pour des modèles plus grands, nous implémenterions uniquement $\log\widetilde p$ et laisserions la différentiation automatique fournir le gradient et la hessienne.

<!--en:da52d37e-->
Remarquons que toutes les méthodes de cette section accèdent à la distribution a posteriori uniquement par l'intermédiaire de $\widetilde p$, que ce soit par ses valeurs, son gradient ou sa hessienne.

<!--en:7d140906-->
### Le mode a posteriori et l'approximation de Laplace

<!--en:26e0f3c2-->
Notre première approximation, qui est aussi la moins coûteuse, s'appuie directement sur une optimisation que nous savons déjà exécuter. Le sommet de la distribution a posteriori est l'estimation MAP, c'est-à-dire l'ajustement pénalisé de la :numref:`sec_mdl-maximum_likelihood`, et la méthode de Newton, $\boldsymbol\theta\leftarrow\boldsymbol\theta+\mathbf H(\boldsymbol\theta)^{-1}\nabla\log\widetilde p(\boldsymbol\theta)$, l'atteint en quelques itérations seulement. Une évaluation supplémentaire de la hessienne transforme alors cette estimation ponctuelle en une loi gaussienne.

<!--en:39b55646-->
Plus précisément, nous ajustons une gaussienne centrée au mode $\boldsymbol\theta_{\mathrm{MAP}}$. En développant $\log\widetilde p$ à l'ordre deux autour de $\boldsymbol\theta_{\mathrm{MAP}}$, avec $\mathbf H=\mathbf H(\boldsymbol\theta_{\mathrm{MAP}})$, on obtient

<!--en:7036c38f-->
Il n'y a pas de terme linéaire car le gradient s'annule au mode. À une constante additive près, le membre de droite n'est autre que la log-densité d'une loi gaussienne de moyenne $\boldsymbol\theta_{\mathrm{MAP}}$ et de covariance $\mathbf H^{-1}$. En passant à l'exponentielle, on obtient donc l'**approximation de Laplace**,

<!--en:3b37f64c-->
Pour que cette approximation soit bien définie, $\log\widetilde p$ doit être deux fois différentiable en un mode intérieur où l'opposé de la hessienne $\mathbf H$ est défini positif, deux conditions qui sont satisfaites ici. Intuitivement, un pic étroit présente une forte courbure et produit donc une gaussienne resserrée de faible variance. La gaussienne reproduit l'emplacement et la courbure locale du sommet de la distribution a posteriori, et rien d'autre.

<!--en:faa0870f-->
Un exemple unidimensionnel rend ce comportement immédiatement visible. Considérons la distribution a posteriori asymétrique $\mathrm{Gamma}(4,1)$, de densité non normalisée $\theta^3e^{-\theta}$ pour $\theta>0$. Sa log-densité, $3\log\theta-\theta$, a pour dérivée $3/\theta-1$, qui s'annule au mode $\theta=3$, et pour dérivée seconde changée de signe $3/\theta^2=\tfrac13$ en ce point. L'approximation de Laplace est donc $\mathcal N(3,3)$, d'écart-type $\sqrt{3}\approx1.73$. Comme la distribution a posteriori exacte a pour moyenne $4$ et pour variance $4$, la gaussienne est placée trop à gauche, elle est trop étroite et elle attribue même $\Phi(-\sqrt3)\approx4.2\%$ de sa masse en dessous de $\theta=0$, là où la vraie densité est nulle (:numref:`fig_mdl-prob-bayes-laplace`).

<!--en:a1d53f64-->
Appliquer le même calcul à une pièce ayant donné 9 fois face et 4 fois pile sous une distribution a priori uniforme permet de retrouver l'estimation du maximum de vraisemblance $9/13$ et son erreur type $0.128$ établies à la :numref:`subsec_mdl-coin-error-bar`. Sous une distribution a priori plate, en effet, l'approximation de Laplace se confond avec l'estimateur du maximum de vraisemblance muni de sa barre d'erreur asymptotique (exercice :exref:`ex_mdl-bayesian-computation-laplace-parameterization`).

<!--en:414bf299-->
![L'approximation de Laplace pour une distribution a posteriori unidimensionnelle asymétrique, la densité Gamma (de paramètres 4,1, et de mode 3). À gauche : l'ajustement quadratique de la log-densité épouse sa valeur, sa pente et sa courbure au mode, et rien d'autre. À droite : après passage à l'exponentielle, la gaussienne de Laplace $\mathcal{N}(3,3)$ coïncide avec le pic mais manque l'asymétrie, plaçant 4,2 % de sa masse (zone orangée) sous la borne du support $\theta=0$ où la densité a posteriori est nulle, tout en sous-estimant la queue droite ; la vraie moyenne vaut 4.](../img/mdl-prob-bayes-laplace.svg)

<!--en:1adf7a25-->
Remarquons que l'évidence inconnue n'intervient jamais dans le calcul : $\log p(\mathcal D)$ est une constante additive dans $\log p(\boldsymbol\theta\mid\mathcal D)$ et disparaît donc à la dérivation. Mieux encore, intégrer l'exponentielle du membre de droite de l':eqref:`eq_mdl-bayes-laplace-taylor` fournit même une estimation de l'évidence elle-même, $p(\mathcal D)\approx\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})(2\pi)^{d/2}\det(\mathbf H)^{-1/2}$ en dimension $d$ (exercice :exref:`ex_mdl-bayesian-computation-evidence`).

<!--en:7f32260d-->
Comme l'approximation de Laplace n'exploite que les dérivées locales en un unique sommet, elle est aveugle à l'asymétrie, aux queues lourdes, aux bords de l'espace des paramètres et aux modes supplémentaires, et elle centre la distribution sur le mode plutôt que sur la moyenne. Le passage à l'échelle pose également problème : pour un réseau de neurones à $d$ paramètres, $\mathbf H$ compte $d^2$ éléments, si bien que les applications pratiques n'en conservent généralement que la diagonale ou restreignent l'approximation à la dernière couche.

<!--en:a706f670-->
Dans le code, dix pas de Newton partant de l'origine localisent le mode, et une seule inversion matricielle fournit la covariance de Laplace.

<!--en:0e9551ad-->
Le mode a posteriori se situe en $(-2.14,\,1.12)$, ce qui correspond à une droite moins pentue que les paramètres générateurs $(-3,1.5)$. Les écarts-types de Laplace valent $1.00$ pour l'ordonnée à l'origine et $0.46$ pour la pente, plaçant les vraies valeurs à un peu moins d'un écart-type sur chaque coordonnée. Relevons aussi la forte corrélation négative, $-0.86$ : une droite plus pentue doit partir plus bas pour traverser le même nuage de points.

<!--en:7dc2464a-->
### Une référence sur grille

<!--en:615237fb-->
Pour mesurer la précision réelle de l'approximation de Laplace, nous avons besoin de la distribution a posteriori exacte comme banc d'essai. Avec seulement deux paramètres, nous pouvons évaluer $\log\widetilde p$ sur une grille fine de taille $m\times m$, retrancher le maximum pour assurer la stabilité numérique, passer à l'exponentielle et normaliser les poids pour que leur somme vaille un. En dimension $d$, un tel réseau exige $m^d$ évaluations : l'intégration sur grille sert donc purement de référence en basse dimension. Même en dimension deux, il faut savoir où placer la boîte : nous centrons la grille en $\boldsymbol\theta_{\mathrm{MAP}}$ et couvrons sept écarts-types de Laplace dans chaque direction, ne laissant à l'extérieur qu'une queue négligeable.

<!--en:55ca50c1-->
La grille révèle l'asymétrie que Laplace a manquée. La moyenne a posteriori de la pente, $1.24$, se situe un quart d'écart-type a posteriori au-dessus de l'estimation MAP égale à $1.12$, tandis que la moyenne de l'ordonnée à l'origine, $-2.35$, se trouve un cinquième d'écart-type sous son estimation MAP. Les écarts-types de Laplace sont trop étroits de $4$ à $5\%$, et la corrélation concorde à deux chiffres significatifs. Ces erreurs de largeur sont modestes ; l'écart le plus lourd de conséquences tient à ce que la distribution a posteriori est asymétrique en faveur des droites plus pentues, de sorte que sa moyenne et son mode ne coïncident pas.

<!--en:30e37a9b-->
### Prédiction par substitution et distribution prédictive a posteriori

<!--en:b1e61987-->
Nous pouvons maintenant répondre directement à notre question initiale. La *prédiction par substitution* (plug-in) $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}})$ ne s'appuie que sur le mode, tandis que la distribution prédictive a posteriori de l':eqref:`eq_mdl-bayes-predictive` moyenne $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta)$ sur la grille à l'aide des poids a posteriori. Comparons les deux prédictions en trois entrées de test, $x_\star\in\{-3,2,7\}$, situées en deçà, à l'intérieur et au-delà des données d'entraînement, conjointement avec l'intervalle regroupant les 90 % centraux des prédictions parmi les vecteurs de paramètres plausibles.

<!--en:93c6f9b2-->
À l'intérieur de la plage d'entraînement, en $x_\star=2$, les deux prédictions ($0.524$ et $0.529$) s'accordent à $0.01$ près, et les vecteurs de paramètres plausibles couvrent une plage modérée allant de $0.32$ à $0.74$. Loin des données, en $x_\star=-3$, les 90 % centraux des prédictions plausibles s'étendent sur plus de trois ordres de grandeur, de $4\times10^{-5}$ à $0.09$, et la prédiction a posteriori ($0.019$) vaut $4.6$ fois la valeur par substitution ($0.0041$). En $x_\star=7$, la même amplification se produit pour la probabilité de l'étiquette $0$ ($0.017$ contre $0.003$). Comme des probabilités aussi proches de $0$ ou de $1$ se comparent plus aisément sur l'échelle des log-cotes $\log\frac{P}{1-P}$, nous traçons les deux courbes sur un domaine élargi en marquant les entrées d'entraînement le long de l'axe inférieur.

<!--en:f40090dd-->
Sur l'échelle des log-cotes, la prédiction par substitution est simplement la droite $\theta_0+\theta_1x$. Sur $[0,4]$, la prédiction a posteriori épouse cette droite ; en dehors des données d'entraînement, elle s'incurve vers zéro. Deux effets antagonistes produisent cet écart. D'une part, la moyenne a posteriori présente une pente plus forte que l'estimation MAP, ce qui pousse les prédictions extrêmes *loin* de $\tfrac12$. D'autre part, moyenner la sigmoïde sur une distribution étalée de logits ramène les prédictions *vers* $\tfrac12$ : loin des données, les vecteurs de paramètres plausibles de pente plus douce produisent des probabilités bien plus élevées que le vecteur typique, et ces probabilités plus élevées dominent la moyenne.

<!--en:aac97208-->
Quel effet l'emporte, et de combien ? Un rapide calcul d'ordre de grandeur permet d'estimer l'ampleur de l'effet de moyennage. Là où la probabilité est faible, $\operatorname{sigmoid}(a)\approx e^a$, de sorte que la probabilité prédictive vaut approximativement la moyenne a posteriori de $e^a$ pour le logit $a=\mathbf z_\star^\top\boldsymbol\theta$. Si $a$ était gaussien de moyenne $\mu$ et de variance $s^2$, sa fonction génératrice des moments donnerait $\mathbb{E}[e^a]=e^{\mu+s^2/2}$, rehaussant la log-probabilité de $s^2/2$ au-dessus de sa valeur au logit moyen. En $x_\star=-3$, la grille donne $s^2/2=2.87$, ce qui prédirait un facteur $e^{2.87}\approx18$. Or le facteur réel vaut $4.6$, soit une hausse de seulement $1.51$ sur l'échelle logarithmique. Où sont passés les $1.36$ nats manquants ? Les deux dernières lignes du code ci-dessus passent étape par étape de la prédiction par substitution à la prédiction a posteriori :

<!--en:1d525b78-->
| étape en $x_\star=-3$ | log-probabilité | variation |

<!--en:cf528004-->
| substitution : le logit au mode | $-5.49$ | |

<!--en:5be0ec2c-->
| la moyenne a posteriori du logit | $-6.06$ | $-0.57$ |

<!--en:26d899a2-->
| ajout de $s^2/2$, comme pour un logit gaussien | $-3.19$ | $+2.87$ |

<!--en:333e3ef5-->
| moyenne de $e^a$ selon la vraie loi du logit | $-3.66$ | $-0.47$ |

<!--en:bbc246f9-->
| moyenne de $\operatorname{sigmoid}(a)$ au lieu de $e^a$ : la prédictive | $-3.98$ | $-0.32$ |

<!--en:2fcbe33e-->
Trois corrections à la baisse expliquent l'intégralité de la différence entre $2.87$ et $1.51$. Premièrement, le gain de $s^2/2$ part du logit moyen plutôt que du logit par substitution, et la moyenne a posteriori, plus pentue, se situe $0.57$ plus bas. Deuxièmement, le logit est asymétrique plutôt que gaussien : il présente une longue queue vers les valeurs très négatives et une queue plus courte vers zéro, là où la moyenne de $e^a$ concentre presque toute sa masse, ce qui retranche encore $0.47$. Troisièmement, les vecteurs qui dominent la moyenne ont en $x_\star=-3$ des probabilités qui ne sont plus infimes, si bien que la sigmoïde s'incurve sous $e^a$ et retranche les derniers $0.32$. Au total, $2.87-0.57-0.47-0.32=1.51$.

<!--en:cb044fdc-->
Le calcul gaussien constitue donc un guide utile plutôt qu'une loi exacte : il restitue correctement le sens de l'effet, son ordre de grandeur et sa dépendance asymptotique en $x_\star$. Plus précisément, la variance du logit $\textrm{Var}(\theta_0)+2x_\star\textrm{Cov}(\theta_0,\theta_1)+x_\star^2\textrm{Var}(\theta_1)$ croît quadratiquement avec l'éloignement aux données, tandis que le décalage de la moyenne ne croît que linéairement. Loin des entrées d'entraînement, le terme de variance l'emporte inévitablement, alors qu'à l'intérieur des données les deux effets restent négligeables (exercice :exref:`ex_mdl-bayesian-computation-moderated-predictions`).

<!--en:1013a8a4-->
Remarquons que cette probabilité prédictive plus élevée n'est pas nécessairement plus proche de la vérité ayant généré les données. La vraie droite donne $\operatorname{sigmoid}(-3-1.5\cdot3)=\operatorname{sigmoid}(-7.5)\approx0.0006$ en $x_\star=-3$, valeur inférieure tant à la prédiction par substitution qu'à la prédiction a posteriori, car vingt points ne suffisent pas à figer la pente et la distribution a priori la contracte vers zéro. Cette vraie probabilité se situe néanmoins confortablement dans l'intervalle a posteriori à 90 %, comme attendu pour un jeu de données typique. La distribution prédictive a posteriori ne prétend pas connaître le vrai paramètre ; elle fournit la probabilité exacte de $y_\star=1$ moyennée sur tous les vecteurs de paramètres compatibles avec la distribution a priori et les vingt observations. La suite de cette section examine comment calculer de telles moyennes lorsque l'espace des paramètres est trop vaste pour une grille.

<!--en:92689905-->
## Échantillonnage par rejet et échantillonnage préférentiel

<!--en:3279fdef-->
L'approximation de Laplace est rapide, mais elle se centre sur le mode et ignore l'asymétrie. Si nous pouvions tirer des échantillons directement selon la distribution a posteriori exacte, leur moyenne empirique estimerait proprement n'importe quelle espérance a posteriori en capturant automatiquement l'asymétrie et les queues. Les deux méthodes de cette section transforment des tirages issus d'une *distribution de proposition* maniable $q$ en tirages exacts ou pondérés de la distribution a posteriori, en ne s'appuyant que sur le rapport $\widetilde p/q$.

<!--en:3095c9b8-->
### Échantillonnage par rejet

<!--en:f8945dc5-->
L'échantillonneur exact le plus simple tire des candidats selon $q$, en conserve certains et écarte les autres. Choisissons une distribution de proposition $q$ facile à échantillonner et à évaluer, ainsi qu'une constante $M$ telle que $Mq(\boldsymbol\theta)\ge\widetilde p(\boldsymbol\theta)$ pour tout $\boldsymbol\theta$, formant ainsi une enveloppe au-dessus de la distribution a posteriori non normalisée. Pour chaque tirage $\boldsymbol\theta\sim q$, nous le conservons avec la probabilité

<!--en:df2d12f8-->
Géométriquement, la probabilité d'acceptation est le rapport entre la hauteur de la cible et la hauteur de l'enveloppe au point proposé. Chaque tirage accepté constitue un échantillon exact selon $p(\boldsymbol\theta\mid\mathcal D)$, et le taux d'acceptation global vaut $p(\mathcal D)/M$. La vérification tient en deux lignes : une proposition tombe dans un voisinage infinitésimal $d\boldsymbol\theta$ autour de $\boldsymbol\theta$ avec la probabilité $q(\boldsymbol\theta)\,d\boldsymbol\theta$ et est acceptée avec la probabilité $a(\boldsymbol\theta)$, de sorte que la probabilité conjointe d'y tomber et d'être conservée vaut $\widetilde p(\boldsymbol\theta)\,d\boldsymbol\theta/M$. L'intégration sur tous les $\boldsymbol\theta$ donne la probabilité marginale d'acceptation $\int\widetilde p/M=p(\mathcal D)/M$, et la division de la densité conjointe par cette marginale fournit la densité conditionnelle d'un tirage conservé, $\widetilde p(\boldsymbol\theta)/p(\mathcal D)=p(\boldsymbol\theta\mid\mathcal D)$.

<!--en:267bcbee-->
Point crucial, l'évidence inconnue n'apparaît que dans le taux d'acceptation, jamais dans la règle d'acceptation ou de rejet elle-même. Si nous choisissons la distribution a priori comme proposition $q$, alors $\widetilde p/q$ se réduit à la vraisemblance et $M$ à sa valeur maximale : nous tirons des vecteurs de paramètres selon la distribution a priori et conservons chacun d'eux avec une probabilité égale à sa vraisemblance divisée par la vraisemblance maximale.

<!--en:27b1ee9c-->
Pour voir à quelle vitesse l'échantillonnage par rejet se dégrade lorsque les données s'accumulent, reprenons la pièce ayant donné 9 fois face et 4 fois pile sous une distribution a priori uniforme. La vraisemblance $\theta^9(1-\theta)^4$ culmine en $\theta=9/13$ à la hauteur $M=(9/13)^9(4/13)^4\approx3.3\times10^{-4}$, tandis que l'évidence vaut $p(\mathcal D)=\int_0^1\theta^9(1-\theta)^4\,d\theta=9!\,4!/14!\approx1.0\times10^{-4}$, ce qui donne un taux d'acceptation de $0.305$. Multiplions les données par dix (90 fois face et 40 fois pile) et le taux d'acceptation tombe à $0.10$ ; multiplions-les par cent et il chute à $0.03$. Comme la largeur de la distribution a posteriori se contracte en $1/\sqrt n$ alors que la distribution a priori reste fixe, le taux d'acceptation décroît en $1/\sqrt n$ en dimension un et en $n^{-d/2}$ en dimension $d$. Une simulation rapide de 100 000 tirages selon la distribution a priori uniforme confirme ce calcul.

<!--en:fe49fcb2-->
Deux obstacles majeurs limitent l'échantillonnage par rejet en pratique. Premièrement, nous devons connaître un majorant valide $M$, rarement disponible en dehors des modèles simples. Deuxièmement, même à nombre fixé d'observations par paramètre, le taux d'acceptation décroît au moins exponentiellement avec la dimension $d$.

<!--en:2dbf84a4-->
### Poids d'importance

<!--en:46c8db7a-->
L'échantillonnage par rejet jette la plupart des tirages qu'il génère. Plutôt que d'utiliser le rapport $w=\widetilde p/q$ pour tirer à pile ou face et écarter des candidats, nous pouvons conserver chaque tirage et le pondérer par $w$. Pour comprendre pourquoi cela fonctionne, exprimons toute espérance a posteriori comme le rapport de deux intégrales, puis multiplions et divisons par $q$ sous chacune d'elles :

<!--en:dd7c4a0b-->
Le dénominateur $\mathbb{E}_q[w]$ est égal à l'évidence inconnue $p(\mathcal D)=\int\widetilde p$, et nous n'avons jamais besoin de le calculer explicitement puisque la même constante de normalisation multiplie le numérateur et le dénominateur. Remplacer les deux espérances par des moyennes empiriques sur des tirages $\boldsymbol\theta_1,\ldots,\boldsymbol\theta_N\sim q$ conduit à l'**échantillonnage préférentiel auto-normalisé** (self-normalized importance sampling), $\sum_sw_sh(\boldsymbol\theta_s)/\sum_sw_s$. D'après la loi des grands nombres, ce rapport converge vers l'espérance a posteriori exacte lorsque $N\to\infty$, même s'il comporte à $N$ fini un léger biais puisqu'il s'agit du rapport de deux moyennes aléatoires. Comme les produits de nombreux termes de vraisemblance passent vite en soupassement (underflow) en arithmétique flottante, nous calculons toujours les log-poids et retranchons le plus grand log-poids avant d'appliquer l'exponentielle, exactement comme dans l'astuce log-sum-exp. Lorsque $q$ est la distribution a priori, le poids d'importance se réduit à la vraisemblance : chaque tirage a priori est pondéré par la qualité avec laquelle il explique les données observées.

<!--en:cd1210d6-->
### La taille d'échantillon effective

<!--en:b1c35442-->
Conserver chaque tirage ne signifie pas que chaque tirage contribue également. Un échantillon pondéré dans lequel un seul tirage concentre presque tout le poids ne vaut en réalité qu'un unique tirage, quelle que soit la valeur de $N$. Pour quantifier ce phénomène, nous définissons la **taille d'échantillon effective** (ESS) à partir des poids normalisés $\bar w_s=w_s/\sum_rw_r$ :

<!--en:fb7dab73-->
Lorsque tous les poids sont égaux ($\bar w_s=1/N$), $N_{\mathrm{eff}}=N$ ; lorsqu'un seul tirage accapare tout le poids, $N_{\mathrm{eff}}=1$. En première approximation, l'ESS estime le nombre de tirages indépendants issus de la distribution a posteriori exacte auquel équivaut l'échantillon pondéré. Comme nous allons bientôt le voir, cet indicateur peut néanmoins encore induire en erreur de deux manières importantes.

<!--en:3e1b4251-->
**Proposition.** Lorsque $N\to\infty$,

<!--en:ac0a96ed-->
où $p$ désigne la distribution a posteriori normalisée. Pour une même proposition $q$, cette efficacité limite est toujours au moins égale au taux d'acceptation $p(\mathcal D)/M$ de l'échantillonnage par rejet.

<!--en:0a0c04d1-->
**Démonstration.** Diviser le numérateur et le dénominateur de l':eqref:`eq_mdl-bayes-is-ess` par $N^2$ donne $N_{\mathrm{eff}}/N=(\frac1N\sum_sw_s)^2/(\frac1N\sum_sw_s^2)$, et la loi des grands nombres s'applique aux deux moyennes. La substitution $w=p(\mathcal D)\,p/q$ fournit $\mathbb{E}_q[w^2]=p(\mathcal D)^2\int p^2/q$ et $\mathbb{E}_q[w]=p(\mathcal D)$, d'où l'expression en divergence du $\chi^2$. Enfin, puisque $w\le M$, on a $\mathbb{E}_q[w^2]\le M\,\mathbb{E}_q[w]$, de sorte que la limite est supérieure ou égale à $\mathbb{E}_q[w]/M=p(\mathcal D)/M$. $\blacksquare$

<!--en:837ca066-->
L'ESS constitue donc une mesure empirique de la proximité entre $q$ et $p$. Dans la limite des grands $N$, l'échantillonnage préférentiel conserve au moins autant de tirages effectifs que l'échantillonnage par rejet n'en accepte, sans jamais nécessiter de borne d'enveloppe $M$. En revenant à la pièce avec une proposition uniforme égale à la distribution a priori, $\mathbb{E}_q[w^2]=\int_0^1\theta^{18}(1-\theta)^8\,d\theta$, ce qui donne une fraction limite d'ESS de $0.42$, contre un taux d'acceptation par rejet de $0.305$. Nous pouvons réutiliser exactement les mêmes tirages que dans la cellule de rejet et simplement les repondérer au lieu d'en écarter les deux tiers.

<!--en:e11f396c-->
La formule limite met également en lumière la brutalité avec laquelle une proposition mal mise à l'échelle peut échouer. Pour une cible gaussienne unidimensionnelle d'écart-type $s_p$ et une proposition gaussienne centrée d'écart-type $s_q=rs_p$, la fraction limite d'ESS vaut $\sqrt{2r^2-1}/r^2$ (exercice :exref:`ex_mdl-bayesian-computation-weight-ess`). Cette courbe vaut $0.83$ en $r=0.8$, culmine à $1$ lorsque $r=1$, puis décline doucement à $0.66$ en $r=2$ et $0.46$ en $r=3$. Pour $r\le1/\sqrt2$, en revanche, elle s'effondre brusquement à zéro car $\mathbb{E}_q[w^2]=\infty$. Une distribution de proposition trop étroite échoue de façon bien plus catastrophique qu'une distribution trop large.

<!--en:8647e334-->
Deux conditions garantissent la validité de l'identité d'échantillonnage préférentiel de l':eqref:`eq_mdl-bayes-importance` : $q(\boldsymbol\theta)>0$ partout où $\widetilde p(\boldsymbol\theta)>0$, et $\mathbb{E}_q|wh|<\infty$. Pour disposer d'un théorème central limite, et donc de barres d'erreur en $O(1/\sqrt N)$, il faut en outre que $\mathbb{E}_q[w^2]$ et $\mathbb{E}_q[w^2h^2]$ soient finis. Même lorsque ces conditions sont réunies, l'ESS à échantillon fini peut se montrer dangereusement optimiste, comme l'illustre la :numref:`fig_mdl-prob-bayes-importance`.

<!--en:351a090f-->
![Échantillonnage préférentiel d'une cible bimodale à l'aide de deux distributions de proposition différentes ; les tiges indiquent les poids normalisés de 24 tirages. À gauche : une proposition étroite ne visite jamais le mode de droite, de sorte que ses poids paraissent quasi uniformes (ESS de 23 sur 24) alors même que son estimation est gravement erronée. À droite : une proposition plus large couvre les deux modes ; ses poids sont moins uniformes (ESS de 17 sur 24), mais son estimation est nettement plus précise. L'ESS mesure l'inégalité des poids, et non le fait que la proposition ait trouvé toute la masse a posteriori.](../img/mdl-prob-bayes-importance.svg)

<!--en:0936512a-->
### Distributions de proposition pour la loi a posteriori logistique

<!--en:2fec1000-->
Comment choisir une distribution de proposition pour notre distribution a posteriori de régression logistique ? Comparons deux gaussiennes, la distribution a priori avec 20 000 tirages et l'approximation de Laplace avec 5000 tirages, en relevant l'ESS exprimée en fraction du nombre de tirages, le plus grand poids normalisé et l'erreur commise sur la moyenne a posteriori estimée par rapport à la référence sur grille, mesurée en unités d'écarts-types a posteriori.

<!--en:44f1d12f-->
Utiliser la distribution a priori comme proposition ne donne qu'une ESS d'environ 4 % des tirages, car la plupart des échantillons a priori tombent là où la vraisemblance est négligeable. Cibler la distribution a posteriori à l'aide de la gaussienne de Laplace relève spectaculairement l'ESS : typiquement 80 % à 90 % des tirages sont effectifs, même si une exécution occasionnelle tombe nettement plus bas. Les deux propositions estiment généralement la moyenne a posteriori à quelques centièmes d'écart-type a posteriori de la référence sur grille, et ne s'en écartent que rarement de plus de $0.15$.

<!--en:0b19c230-->
Pourtant, la proposition de Laplace dissimule un défaut subtil qu'un simple affichage de l'ESS ne révèle jamais. Loin de l'origine, les queues de la distribution a posteriori sont gouvernées par la distribution a priori : le long de toute demi-droite $\boldsymbol\theta=t\mathbf v$, la log-vraisemblance décroît au plus linéairement en $t$ (exercice :exref:`ex_mdl-bayesian-computation-posterior-tails`), tandis que la log-densité a priori décroît quadratiquement en $-t^2/(2\tau^2)$. Par conséquent, pour une proposition gaussienne $\mathcal N(\mathbf m,\mathbf S)$, l'intégrale $\mathbb{E}_q[w^2]=\int\widetilde p^2/q$ diverge dès qu'une valeur propre de $\mathbf S$ est strictement inférieure à $\tau^2/2=2$. Ici, les deux valeurs propres de la covariance de Laplace (environ $1.17$ et $0.05$) sont bien inférieures à $2$, de sorte que les poids d'importance ont une variance infinie dans *toutes* les directions, et non pas seulement le long d'un unique axe étroit.

<!--en:d406ff38-->
Pourquoi notre exécution à 5000 tirages semblait-elle si saine ? Parce que la région où les poids explosent se situe à plusieurs écarts-types de Laplace, si bien que la plupart des exécutions de 5000 tirages ne la rencontrent jamais. Dans quelques exécutions sur cent, toutefois, un unique tirage lointain capte une part considérable du poids total et l'ESS s'effondre. Une exécution isolée ne peut pas mettre au jour cette instabilité ; seules des exécutions répétées ou une analyse des queues le permettent. Deux correctifs simples rétablissent une variance finie des poids : remplacer la gaussienne par une proposition de Student-$t$ à queues plus lourdes (exercice :exref:`ex_mdl-bayesian-computation-posterior-tails`), ou recourir à un *mélange défensif* tel que $q=0.9\,\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},\mathbf H^{-1})+0.1\,\text{prior}$. Comme la densité du mélange vaut toujours au moins un dixième de la densité a priori, chaque poids est majoré par dix fois la vraisemblance, laquelle ne dépasse jamais $1$.

<!--en:5b7007f1-->
L'échantillonnage préférentiel élimine automatiquement l'évidence inconnue, mais il exige encore une unique proposition globale $q$ qui recouvre toute la distribution a posteriori. En grande dimension, aucune loi globale simple n'en est capable.

<!--en:7b8ebcaf-->
## Monte-Carlo par chaînes de Markov

<!--en:c12186a0-->
Plutôt que de chercher une unique distribution de proposition globale capable de recouvrir toute la distribution a posteriori, nous pouvons explorer l'espace des paramètres par petits déplacements locaux, en concevant une marche aléatoire qui passe dans chaque région un temps proportionnel à sa masse a posteriori. Une telle marche est une *chaîne de Markov* : son état suivant ne dépend que de son état courant à travers une *règle de transition* $T(\boldsymbol\theta'\mid\boldsymbol\theta)$, la probabilité de passer de $\boldsymbol\theta$ à $\boldsymbol\theta'$. Une distribution $\pi$ est *stationnaire* pour la chaîne si tirer l'état courant selon $\pi$ laisse l'état suivant distribué lui aussi selon $\pi$ :

<!--en:dbc86a4f-->
où la somme devient une intégrale pour des paramètres continus. Notre objectif est de construire une règle de transition simple dont la distribution stationnaire soit la distribution a posteriori.

<!--en:0c305597-->
### La règle de Metropolis

<!--en:124a16e9-->
L'algorithme de Metropolis construit une telle chaîne à partir de n'importe quelle proposition symétrique $g(\boldsymbol\theta'\mid\boldsymbol\theta)=g(\boldsymbol\theta\mid\boldsymbol\theta')$, par exemple un pas gaussien local $\boldsymbol\theta'=\boldsymbol\theta+\mathbf L\boldsymbol\epsilon$. Depuis l'état courant $\boldsymbol\theta$, nous proposons un candidat $\boldsymbol\theta'\sim g(\cdot\mid\boldsymbol\theta)$. Si ce candidat présente une densité a posteriori supérieure ou égale, $\widetilde p(\boldsymbol\theta')\ge\widetilde p(\boldsymbol\theta)$, nous nous déplaçons systématiquement en $\boldsymbol\theta'$. S'il descend la pente, nous l'acceptons avec la probabilité $\widetilde p(\boldsymbol\theta')/\widetilde p(\boldsymbol\theta)$ et restons sinon en $\boldsymbol\theta$. Point essentiel, une proposition rejetée répète l'état courant, et cette répétition compte comme l'état suivant de la chaîne (:numref:`fig_mdl-prob-bayes-metropolis`).

<!--en:2429edc3-->
![Une marche aléatoire de Metropolis sur les lignes de niveau de la distribution a posteriori. Depuis le carré initial, chaque pas propose un déplacement local : les déplacements ascendants sont toujours acceptés (trajectoire), les déplacements descendants sont acceptés de façon probabiliste et les propositions rejetées (croix) maintiennent la chaîne sur place pour un pas supplémentaire. À long terme, la fraction du temps passé dans toute région coïncide avec sa masse a posteriori.](../img/mdl-prob-bayes-metropolis.svg)

<!--en:13fe41c9-->
Hastings :cite:`Hastings.1970` a généralisé cette règle aux propositions asymétriques en multipliant le rapport des densités par un facteur correctif, $g(\boldsymbol\theta\mid\boldsymbol\theta')/g(\boldsymbol\theta'\mid\boldsymbol\theta)$, qui compense tout biais directionnel de la proposition. Un candidat est alors accepté avec la probabilité

<!--en:667a55e3-->
Les déplacements vers des états que la proposition visite rarement sont acceptés plus volontiers, et lorsque $g$ est symétrique le facteur correctif vaut $1$. Une fois encore, l'évidence inconnue s'élimine dans le rapport des valeurs de $\widetilde p$.

<!--en:ccde05db-->
La plus petite chaîne possible illustre pourquoi il est indispensable de comptabiliser les rejets. Considérons deux états associés à la distribution cible $\pi=(\tfrac14,\tfrac34)$, ainsi qu'une proposition symétrique qui suggère toujours l'*autre* état. Depuis l'état $1$, le rapport des cibles vaut $3$, si bien que la chaîne saute toujours vers l'état $2$. Depuis l'état $2$, le rapport vaut $\tfrac13$ : elle saute donc vers l'état $1$ avec probabilité $\tfrac13$ et demeure en l'état $2$ avec probabilité $\tfrac23$. En écrivant la matrice de transition avec les états courants en lignes, nous pouvons vérifier directement la stationnarité :

<!--en:c4b83b45-->
Si nous écartions les rejets pour n'enregistrer que les déplacements acceptés, la suite alternerait simplement $2, 1, 2, 1$, donnant $(\tfrac12,\tfrac12)$ au lieu de $(\tfrac14,\tfrac34)$. Ce sont précisément les séjours répétés en l'état $2$ après rejet qui confèrent à l'état $2$ son juste poids (:numref:`fig_mdl-prob-bayes-two-state`).

<!--en:bf95b399-->
![La chaîne de Metropolis à deux états de cible $\pi=(1/4,3/4)$. Le flux de probabilité de l'état 1 vers l'état 2 vaut $\frac14\cdot1$ et le flux retour vaut $\frac34\cdot\frac13$ ; tous deux valent $1/4$, de sorte que l'occupation $(1/4,3/4)$ est préservée à chaque pas. La boucle sur soi représente les déplacements rejetés depuis l'état 2 ; n'enregistrer que les déplacements acceptés donnerait $(1/2,1/2)$.](../img/mdl-prob-bayes-two-state.svg)

<!--en:73c56569-->
### Bilan détaillé et stationnarité

<!--en:0b78695d-->
La :numref:`fig_mdl-prob-bayes-two-state` résume le mécanisme central de Metropolis-Hastings : en un pas, la masse de probabilité qui s'écoule de l'état $1$ vers l'état $2$ est égale à celle qui circule en sens inverse, de sorte qu'aucun état ne gagne ni ne perd de probabilité. Lorsque cet équilibre par paires est vérifié pour tout couple d'états, la distribution cible est assurée d'être stationnaire. Si vous ne devez retenir qu'un seul résultat théorique de cette section, retenez celui-ci.

<!--en:973278d7-->
**Proposition.** Si une règle de transition vérifie l'*bilan détaillé*,

<!--en:7acaadf4-->
alors $\pi$ est stationnaire pour la chaîne. En outre, la chaîne de Metropolis-Hastings vérifie l'bilan détaillé pour $\pi\propto\widetilde p$.

<!--en:961c1997-->
**Démonstration.** Sommer les deux membres de l':eqref:`eq_mdl-bayes-detailed-balance` sur $\boldsymbol\theta$ donne le membre de gauche de l':eqref:`eq_mdl-bayes-stationary`, tandis que le membre de droite se simplifie en $\pi(\boldsymbol\theta')\sum_{\boldsymbol\theta}T(\boldsymbol\theta\mid\boldsymbol\theta')=\pi(\boldsymbol\theta')$ puisque la somme des probabilités de transition issues de $\boldsymbol\theta'$ vaut $1$. Pour la seconde affirmation, l'bilan détaillé est immédiat lorsque $\boldsymbol\theta'=\boldsymbol\theta$. Lorsque $\boldsymbol\theta'\ne\boldsymbol\theta$, un déplacement a lieu si et seulement si $\boldsymbol\theta'$ est proposé puis accepté, d'où

<!--en:46fba1f1-->
qui est manifestement symétrique en $\boldsymbol\theta$ et $\boldsymbol\theta'$. Comme la constante de normalisation de $\pi$ s'élimine à l'intérieur de $\alpha$, nous pouvons remplacer $\pi$ par $\widetilde p$. $\blacksquare$

<!--en:efd6d385-->
L'étape algébrique décisive consiste à faire entrer $\pi g$ sous le minimum, ce qui fait apparaître la symétrie d'un coup d'œil. Sur un espace d'états continu, la masse ponctuelle associée aux déplacements rejetés demande un peu plus de soin (exercice :exref:`ex_mdl-bayesian-computation-mh-acceptance`).

<!--en:17537c07-->
La stationnarité seule ne garantit pas qu'une chaîne converge vers $\pi$ depuis un point de départ arbitraire. La chaîne doit aussi pouvoir atteindre toute région de masse a posteriori strictement positive, et ne pas osciller de manière déterministe entre plusieurs régions. Sous ces deux conditions peu restrictives, la fraction asymptotique du temps que la chaîne passe dans toute région converge vers sa probabilité a posteriori.

<!--en:d23f8352-->
Implémenter Metropolis ne prend que quelques lignes. Ci-dessous, nous mettons en forme la proposition gaussienne à l'aide du facteur de Cholesky de la covariance de Laplace, $\mathbf L\mathbf L^\top=\mathbf H^{-1}$.

<!--en:3f21c814-->
Nous lançons quatre chaînes indépendantes de 12 000 pas chacune depuis des points initiaux surdispersés, deux fois plus étalés que la gaussienne de Laplace, $\boldsymbol\theta_{\mathrm{MAP}}+2\mathbf L\boldsymbol\epsilon$, en proposant des pas de taille $1.1\,\mathbf L\boldsymbol\epsilon$. Comme les premiers états gardent la trace du point de départ de chaque chaîne, nous écartons les 2000 premières itérations de chacune, c'est-à-dire la *période de chauffe* (warm-up), avant de calculer les moyennes.

<!--en:6caf92ff-->
Environ la moitié des propositions sont acceptées sur chaque chaîne. N'oublions pas que c'est la règle d'acceptation de Metropolis, et non la proposition gaussienne, qui détermine la distribution stationnaire : une proposition mal calibrée ralentirait donc la chaîne sans introduire de biais.

<!--en:b096b003-->
### Diagnostics de mélange des chaînes de Markov

<!--en:c308e2ac-->
Contrairement à des échantillons indépendants, les états successifs d'une chaîne de Markov sont corrélés, et chaque chaîne démarre là où nous l'initialisons. Avant de nous fier à une moyenne calculée sur une chaîne, nous posons trois questions diagnostiques et répondons à chacune par une métrique concrète.

<!--en:fda0e09e-->
*Les chaînes ont-elles oublié leurs points de départ et convergé vers la même distribution ?* Visuellement, le tracé de trajectoire de chaque chaîne met en évidence les blocages ou les dérives, tandis que $\widehat R$ quantifie le désaccord entre chaînes. Étant donné plusieurs chaînes de $N$ états chacune, notons $W$ la variance intra-chaîne moyenne et $B$ le produit de $N$ par la variance des moyennes des chaînes. Alors

<!--en:69baab83-->
Le numérateur estime la variance a posteriori totale et tend à la surestimer tant que les chaînes demeurent séparées, tandis que $W$ la sous-estime tant que chaque chaîne n'a exploré qu'un fragment de la distribution a posteriori. Ainsi, $\widehat R$ compare deux estimations de variance et se rapproche de $1$ à mesure que les chaînes se mélangent. En pratique, nous calculons le **$\widehat R$ scindé** en coupant d'abord chaque chaîne en deux moitiés, afin que même une unique chaîne en dérive apparaisse comme deux chaînes en désaccord. Rester à moins de $0.01$ de $1$ est nécessaire avant d'accorder foi aux résultats, mais n'est jamais suffisant à lui seul : des chaînes qui manquent toutes un même mode éloigné s'accorderont volontiers entre elles.

<!--en:6f702770-->
*Combien de tirages indépendants ces états corrélés valent-ils réellement ?* Soit $\rho_k$ l'autocorrélation entre des états distants de $k$ pas. Le temps d'autocorrélation intégré $\kappa=1+2\sum_{k\ge1}\rho_k$ compte le nombre de pas de chaîne qui portent la même quantité d'information qu'un unique tirage indépendant. En conséquence, $c$ chaînes de $N$ états chacune fournissent une taille d'échantillon effective égale à $N_{\mathrm{eff}}=cN/\kappa$, qui conserve le même sens et le même symbole qu'en échantillonnage préférentiel.

<!--en:a3055de2-->
Le modèle le plus simple de corrélation sérielle est le processus autorégressif d'ordre un, AR(1), défini par $x_t=\phi x_{t-1}+\varepsilon_t$ avec un bruit indépendant $\varepsilon_t$ et $|\phi|<1$ : à chaque pas, la chaîne conserve une fraction $\phi$ de sa valeur précédente. Son autocorrélation au décalage $k$ vaut $\rho_k=\phi^k$, ce qui donne

<!--en:528dfd5e-->
Pour $\phi=0.9$, nous obtenons $\kappa=19$, ce qui signifie que 10 000 états ne valent qu'environ 530 tirages indépendants ; pour $\phi=0.99$, $\kappa=199$, ne laissant guère que 50 tirages indépendants.

<!--en:e8f26ee2-->
Comme les autocorrélations estimées aux très grands décalages sont dominées par le bruit, notre implémentation les regroupe par paires consécutives $\rho_{2k}+\rho_{2k+1}$ et tronque la somme dès la première paire négative. Les bibliothèques d'inférence de production affinent encore ces deux diagnostics en recourant à un $\widehat R$ normalisé par les rangs ainsi qu'à des tailles d'échantillon effectives distinctes pour le cœur et les queues de la distribution.

<!--en:96064404-->
*Quelle est la précision de notre estimation de la moyenne a posteriori ?* D'après le théorème central limite pour les chaînes de Markov, l'**erreur type de Monte-Carlo** (MCSE) d'une moyenne a posteriori estimée est égale à l'écart-type a posteriori divisé par $\sqrt{N_{\mathrm{eff}}}$.

<!--en:e6ba25a8-->
Mettons ces diagnostics à l'épreuve. Si notre barre d'erreur est bien calibrée, la moyenne MCMC issue de nos quatre chaînes doit se situer à environ une MCSE de la moyenne exacte sur grille. Nous vérifions également dans quelle mesure le temps d'autocorrélation mesuré $\kappa$ de la pente concorde avec la formule AR(1) évaluée à l'autocorrélation de décalage 1, $\rho_1$.

<!--en:caddfb1c-->
Un tracé de trajectoire des 600 premières itérations après chauffe pour la pente complète nos vérifications diagnostiques.

<!--en:f9785364-->
Les diagnostics sont impeccables : le $\widehat R$ scindé reste à moins de $0.01$ de $1$, et les quatre trajectoires s'entrelacent étroitement. L'ESS représente environ un dixième des 40 000 états conservés, donnant $\kappa\approx10$, en parfait accord avec la prédiction AR(1) issue de l'autocorrélation de décalage 1, $\rho_1\approx0.8$. Plus rassurant encore, la moyenne MCMC diffère de la moyenne exacte sur grille d'environ une MCSE, confirmant que notre estimation d'incertitude reflète bien l'erreur d'estimation réelle.

<!--en:6954678e-->
### Échelle de proposition et défauts de mélange

<!--en:9760e788-->
Le taux d'acceptation est le chiffre le plus facile à afficher lors d'une exécution de Metropolis, mais à lui seul il nous renseigne très peu. Relançons les quatre chaînes en fixant l'échelle de proposition à $0.05$ puis à $10$ au lieu de $1.1$. Avant de regarder les résultats, marquez une pause et devinez lequel des deux extrêmes produit le moins de tirages effectifs.

<!--en:29da28e0-->
Avec des pas minuscules (échelle $0.05$), environ 97 % des propositions sont acceptées, mais $\widehat R$ dépasse nettement $1.01$ et 40 000 itérations ne produisent que quelques dizaines de tirages effectifs car chaque pas déplace à peine la chaîne. Avec des pas démesurés (échelle $10$), environ 2 % seulement des propositions sont acceptées et la chaîne reste bloquée à répéter les mêmes états sur de longues plages, tout en parvenant malgré tout à quelques centaines de tirages effectifs. La taille de pas optimale se situe confortablement entre ces deux extrêmes (exercice :exref:`ex_mdl-bayesian-computation-proposal-scale`). Plus fondamentalement, une marche aléatoire aveugle ne remonte la pente que par chance, tandis qu'une proposition guidée par le gradient de $\log\widetilde p$ dérive vers le haut par construction. De tels déplacements informés par le gradient découlent de la dynamique de Langevin (:numref:`sec_mdl-langevin-sampling`), et leur version corrigée par Metropolis fait l'objet de l'exercice :exref:`ex_mdl-bayesian-computation-mala`.

<!--en:90c551e8-->
## Inférence variationnelle

<!--en:c92e716d-->
Les méthodes d'échantillonnage réestiment chaque espérance a posteriori à nouveaux frais et s'accompagnent toujours d'un bruit de Monte-Carlo. L'*inférence variationnelle* emprunte une voie radicalement différente en transformant l'intégration en optimisation. Nous choisissons une famille maniable de distributions $q_\psi$ indexée par des paramètres variationnels $\psi$, nous optimisons $\psi$ afin que $q_\psi$ approche au mieux la distribution a posteriori, puis nous calculons les espérances sous $q_\psi$ soit sous forme explicite, soit par échantillonnage indépendant rapide.

<!--en:64feb52c-->
### La borne inférieure de l'évidence

<!--en:daa3fcfc-->
Pour optimiser $q_\psi$, il nous faut un objectif qui mesure la proximité à la distribution a posteriori sans faire appel à la constante de normalisation inconnue $p(\mathcal D)$. Heureusement, nous avons déjà établi un tel objectif dans la :numref:`sec_mdl-latent-em-elbo`, où une distribution approchée $q$ sur une variable latente fournissait un minorant de la log-évidence dont l'écart était une divergence KL. Traiter le vecteur de paramètres $\boldsymbol\theta$ comme la variable latente et le jeu de données $\mathcal D$ comme l'observation conduit exactement à la même identité :

<!--en:b34126f5-->
Comme la divergence KL est toujours positive, $\mathcal L(\psi)$ est la **borne inférieure de l'évidence** (ELBO) associée à $q_\psi$,

<!--en:0bd810cb-->
Puisque la somme des deux termes du membre de droite de l':eqref:`eq_mdl-bayes-elbo-gap` est égale à la constante fixe $\log p(\mathcal D)$, toute augmentation d'une unité de $\mathcal L(\psi)$ diminue $D_{\textrm{KL}}(q_\psi\,\|\,p(\cdot\mid\mathcal D))$ d'exactement une unité. Maximiser l'ELBO par rapport à $\psi$ équivaut donc à minimiser la divergence KL, l'évidence inconnue disparaissant comme constante additive. Chaque terme figurant sous l'espérance s'évalue point par point, et l'espérance elle-même s'estime aisément à partir de tirages selon $q_\psi$.

<!--en:ecfac8d0-->
### Le sens de la divergence KL

<!--en:4f863e79-->
Observons l'ordre des arguments dans l':eqref:`eq_mdl-bayes-elbo-gap` : l'inférence variationnelle minimise $D_{\textrm{KL}}(q\|p)=\int q\log(q/p)$, la divergence KL *inverse*, avec $q$ en première position. Comme son intégrande explose partout où $q>0$ alors que $p\approx0$, la divergence KL inverse pénalise lourdement $q$ lorsqu'elle place de la masse là où la distribution a posteriori n'en a pas. En conséquence, $q$ se replie hors des régions de faible densité et tend à se verrouiller sur un unique mode : la divergence KL inverse est *concentratrice sur un mode* (mode-seeking). À l'opposé, la divergence KL *directe* $D_{\textrm{KL}}(p\|q)=\int p\log(p/q)$ pénalise les régions où $p>0$ et $q\approx0$, forçant $q$ à s'étaler sur toute la masse de la distribution a posteriori : la divergence KL directe est *recouvrante* (mass-covering). Pour une famille gaussienne, minimiser la divergence KL directe revient simplement à reproduire la moyenne et la covariance exactes de la distribution a posteriori, mais son calcul exige des espérances sous la loi a posteriori intraitable $p$, tandis que la divergence KL inverse ne requiert que des espérances sous $q$. La :numref:`fig_mdl-prob-bayes-kl-modes` oppose ces deux comportements sur une cible bimodale.

<!--en:c14a657c-->
![Le sens de la divergence KL détermine la façon dont une approximation trop simple échoue. Sur une cible bimodale, la gaussienne obtenue en KL inverse par l'inférence variationnelle se verrouille sur un seul mode et sous-estime l'incertitude, tandis que la gaussienne en KL directe recouvre les deux modes et place son sommet dans la vallée de faible densité qui les sépare.](../img/mdl-prob-bayes-kl-modes.svg)

<!--en:7c40c745-->
### Un ajustement gaussien à champ moyen

<!--en:67e31f22-->
La famille variationnelle la plus simple est la gaussienne *à champ moyen* (mean-field) $q=\mathcal N(\mathbf m,\operatorname{diag}(\mathbf s^2))$, qui modélise les paramètres comme indépendants. Pour calculer les gradients de l'ELBO par rapport à $\mathbf m$ et à $\log\mathbf s$, nous reparamétrons un tirage sous la forme $\boldsymbol\theta=\mathbf m+\mathbf s\odot\boldsymbol\epsilon$ avec $\boldsymbol\epsilon\sim\mathcal N(\mathbf 0,\mathbf I)$. Comme la loi du bruit ne dépend pas des paramètres variationnels, nous pouvons permuter le gradient et l'espérance (:numref:`subsec_mdl-stochastic-gradient-estimators`). L'entropie $-\mathbb{E}_q[\log q]$ vaut $\sum_j\log s_j$ à une constante additive près, ce qui fournit les formules de gradient sans biais

<!--en:382bc2fe-->
où $\mathbf 1$ provient de la dérivation de l'entropie $\sum_j\log s_j$ par rapport à $\log\mathbf s$. Le premier gradient déplace en moyenne le centre vers le haut de la log-densité ; le second dilate $q$ jusqu'à ce que la poussée centrifuge de l'entropie équilibre la courbure descendante de la distribution a posteriori. Avant de lancer l'optimiseur sur notre distribution a posteriori logistique, nous pouvons prédire ce qui va se produire en résolvant exactement le cas d'une cible gaussienne.

<!--en:14adc6fc-->
**Proposition.** Pour une cible gaussienne $p=\mathcal N(\boldsymbol\mu,\boldsymbol\Lambda^{-1})$ de matrice de précision $\boldsymbol\Lambda$, la gaussienne à champ moyen qui minimise $D_{\textrm{KL}}(q\|p)$ a pour moyenne $\boldsymbol\mu$ et pour variances $s_j^2=1/\Lambda_{jj}$, soit les variances *conditionnelles* de la cible. En dimension deux avec une corrélation $\rho$, chaque $s_j$ vaut $\sqrt{1-\rho^2}$ fois le véritable écart-type marginal.

<!--en:8f33faeb-->
**Démonstration.** En omettant les constantes indépendantes de $q$, $D_{\textrm{KL}}(q\|p)=-\sum_j\log s_j+\tfrac12\mathbb{E}_q[(\boldsymbol\theta-\boldsymbol\mu)^\top\boldsymbol\Lambda(\boldsymbol\theta-\boldsymbol\mu)]$. Comme les coordonnées sont indépendantes sous $q$, de moyennes $m_j$ et de variances $s_j^2$, tous les termes croisés des fluctuations s'annulent en espérance, ne laissant que $\sum_j\Lambda_{jj}s_j^2+(\mathbf m-\boldsymbol\mu)^\top\boldsymbol\Lambda(\mathbf m-\boldsymbol\mu)$. La matrice $\boldsymbol\Lambda$ étant définie positive, la forme quadratique en $\mathbf m$ est minimisée en $\mathbf m=\boldsymbol\mu$. Annuler la dérivée par rapport à $s_j$, $-1/s_j+\Lambda_{jj}s_j=0$, donne $s_j^2=1/\Lambda_{jj}$. Pour $d=2$, l'inversion de la matrice de covariance $2\times2$ fournit $1/\Lambda_{jj}=\sigma_j^2(1-\rho^2)$, où $\sigma_j$ est l'écart-type marginal. $\blacksquare$

<!--en:863a0819-->
Une gaussienne diagonale ne peut pas faire pivoter ses axes pour s'aligner sur une distribution a posteriori corrélée et, sous la divergence KL inverse, elle paie une forte pénalité dès qu'elle déborde dans les coins de faible densité. Elle se contracte donc à la largeur d'une coupe conditionnelle de la distribution a posteriori plutôt qu'à sa pleine largeur marginale (:numref:`fig_mdl-prob-bayes-mean-field`). Notons que cette contraction résulte spécifiquement de la combinaison d'une famille factorisée et de la divergence KL inverse : une gaussienne à covariance pleine ajustée par exactement le même objectif ELBO sur une cible gaussienne la retrouve sans aucune erreur. Dans notre exemple de régression logistique, $\rho=-0.86$, de sorte que la proposition prédit que les écarts-types à champ moyen vaudront environ $\sqrt{1-0.86^2}=0.51$ fois les vrais écarts-types marginaux, soit à peu près moitié moins.

<!--en:6e36d1c7-->
![Gaussiennes diagonales ajustées sur une distribution a posteriori gaussienne corrélée d'écarts-types $(1,0.5)$ et de corrélation $\rho=-0.85$, représentées par leurs ellipses à 2 écarts-types. Comme une famille factorisée ne peut pas s'incliner, la divergence KL inverse (orange) se contracte à la largeur conditionnelle, soit $\sqrt{1-\rho^2}\approx0.53$ fois l'écart-type marginal, tandis que la divergence KL directe (vert) préserve la largeur marginale tout en débordant dans des régions de faible densité.](../img/mdl-prob-bayes-mean-field.svg)

<!--en:dc890e46-->
Vérifions numériquement cette prédiction. Nous initialisons à l'approximation de Laplace et exécutons 3000 itérations de montée de gradient stochastique à l'aide de l':eqref:`eq_mdl-bayes-vi-gradients`, avec 256 tirages reparamétrés par pas et un taux d'apprentissage décroissant en $1/\sqrt t$. Moyenner les 1000 derniers itérés lisse le bruit d'optimisation, ce qui nous permet de comparer directement les écarts-types ajustés à la prédiction de la proposition calculée avec la corrélation sur grille $\rho$.

<!--en:d364ff39-->
La moyenne à champ moyen atterrit à environ un dixième d'écart-type a posteriori de la moyenne sur grille, tandis que ses écarts-types se réduisent à environ la moitié des vraies largeurs, concordant avec nos prédictions analytiques ($0.54$ et $0.25$) à $2\%$ près. L'optimiseur ayant convergé proprement, l'écart restant provient entièrement du caractère restrictif de la famille variationnelle. Des familles plus riches, telles que les gaussiennes à covariance pleine, les mélanges ou les flots normalisants, referment cet écart au prix d'un coût de calcul plus élevé. Gardons à l'esprit qu'une ELBO stabilisée confirme seulement que l'optimisation est achevée *au sein de la famille choisie* ; à elle seule, elle ne certifie jamais que cette famille épouse fidèlement la distribution a posteriori.

<!--en:d6c685d9-->
## Comparaison des méthodes

<!--en:b6570dc9-->
Nous disposons désormais de quatre approximations distinctes d'une même distribution a posteriori. Une unique figure les rassemble côte à côte sur la densité marginale de la pente $\theta_1$ : la courbe exacte sur grille, les gaussiennes de Laplace et à champ moyen, ainsi qu'un histogramme des échantillons de Metropolis.

<!--en:9720b015-->
L'histogramme de Metropolis suit fidèlement la distribution a posteriori exacte, asymétrie comprise. La courbe de Laplace est centrée au mode, à gauche de la vraie moyenne, et demeure légèrement trop étroite. La gaussienne à champ moyen est à peu près deux fois moins large que la marginale exacte et, par construction, elle affiche une corrélation nulle face à la vraie valeur $\rho=-0.86$.

<!--en:6d216921-->
| Méthode | Représentation | Diagnostic principal | Défaillance caractéristique |

<!--en:7df88fb5-->
| Grille | points pondérés sur un réseau | masse au bord de la grille | coût $m^d$ en dimension $d$ |

<!--en:0a3449ff-->
| Laplace | une gaussienne au mode | comparaison à des échantillons | asymétrie, queues, bords, autres modes |

<!--en:ae394a3e-->
| Échantillonnage par rejet | tirages exacts indépendants | taux d'acceptation | taux en $n^{-d/2}$ ; exige un majorant $M$ |

<!--en:608328f8-->
| Échantillonnage préférentiel | tirages pondérés indépendants | ESS des poids, poids maximal, répétitions | proposition mal centrée ou à queues trop légères |

<!--en:4bcf8211-->
| MCMC | tirages a posteriori corrélés | trajectoires, $\widehat R$ scindé, ESS, MCSE | mélange lent, modes non visités |

<!--en:d64da247-->
| Inférence variationnelle | élément optimisé d'une famille | comparaison à des échantillons | famille trop étroite ; $q$ factorisée trop confiante |

<!--en:9ca29cf6-->
Vers quelle méthode vous tourner en pratique ? Avec seulement une poignée de paramètres, utilisez une grille. Pour une distribution a posteriori lisse et unimodale, l'approximation de Laplace livre une première réponse rapide ainsi qu'une excellente proposition initiale. Lorsqu'une espérance exige une barre d'erreur fiable, optez pour une méthode MCMC associée à ses trois diagnostics. L'inférence variationnelle excelle lorsque l'approximation a posteriori doit s'insérer dans une boucle d'optimisation plus vaste, à condition de garder à l'esprit que les familles factorisées sous-estiment l'incertitude. Comme aucune des deux approximations gaussiennes ne fournit de contrôle d'exactitude autonome, toutes deux doivent être validées face à un échantillonneur chaque fois que cela est réalisable.

<!--en:0793fe94-->
Soyons lucides quant au passage à l'échelle : aucune de ces quatre méthodes ne passe proprement à l'échelle sur la distribution a posteriori complète des paramètres d'un grand réseau de neurones. Les poids d'importance s'effondrent lorsque la dimension croît, les méthodes MCMC à marche aléatoire requièrent de plus en plus de pas par tirage indépendant, la hessienne complète compte $d^2$ éléments et l'approximation à champ moyen $q$ sous-évalue l'incertitude selon le facteur de corrélation que nous venons d'établir. Pis encore, les symétries architecturales d'un réseau de neurones dupliquent chaque mode a posteriori pour toute permutation et tout changement de signe de ses unités cachées (exercice :exref:`ex_mdl-bayesian-computation-two-modes`).

<!--en:2a594ba3-->
Pour les grands réseaux, la réponse la plus répandue à la question qui ouvrait cette section est plus simple que chacune de ces quatre méthodes. Nous entraînons le même réseau plusieurs fois à partir d'initialisations aléatoires différentes et moyennons les probabilités prédites. Un tel *ensemble profond* (deep ensemble) :cite:`Lakshminarayanan.Pritzel.Blundell.2017` constitue une estimation de Monte-Carlo sommaire de la distribution prédictive a posteriori de l':eqref:`eq_mdl-bayes-predictive`, dans laquelle une poignée de réseaux entraînés indépendamment tiennent lieu de tirages a posteriori. Chaque exécution converge vers un mode différent, de sorte que la moyenne couvre plusieurs modes, ce qu'un ajustement unique de Laplace ou à champ moyen ne peut pas faire. Là où les membres divergent, typiquement loin des données d'entraînement, la prédiction moyennée devient moins catégorique. Les membres ne sont toutefois pas des échantillons a posteriori, et rien ne garantit qu'ils doivent recevoir des poids égaux. Leurs erreurs sont en outre corrélées, si bien qu'ajouter des membres n'aide que jusqu'à un certain point : avec une corrélation par paires $\rho$, la variance de la moyenne ne descend jamais sous la fraction $\rho$ de la variance d'un seul membre (exercice :exref:`ex_mdl-random-variables-using-textrmvar-x-y` dans la :numref:`sec_mdl-joint-distributions`).

<!--en:b69318d0-->
Les idées maîtresses de cette section réapparaissent néanmoins dans tout l'apprentissage profond dès qu'une distribution n'est connue qu'à une constante de normalisation près. La borne inférieure de l'évidence entraîne les autoencodeurs variationnels :cite:`Kingma.Welling.2014` (:numref:`sec_diffusion-latent`), où un réseau encodeur produit $q$, ainsi que les modèles de diffusion discrets (:numref:`sec_diffusion-discrete`). Les poids d'importance et la taille d'échantillon effective permettent aux méthodes de gradient de politique de réutiliser d'anciennes trajectoires (:numref:`sec_ppo`). Et les propositions guidées par le gradient, dépouillées de leur étape d'acceptation-rejet, deviennent les échantillonneurs de Langevin au cœur des modèles génératifs fondés sur le score (:numref:`sec_diffusion-denoising`). Enfin, toute méthode d'échantillonnage renvoie une moyenne empirique sur un nombre fini de tirages ; la section suivante demande avec quelle précision de telles moyennes à échantillon fini se concentrent autour de leur espérance lorsque les tirages sont indépendants.

<!--en:30ac03ff-->
## Résumé

<!--en:8a485d4e-->
Entraîner un modèle jusqu'à un unique vecteur de paramètres revient à traiter cette estimation ponctuelle comme si elle était connue avec certitude. Loin des données d'entraînement, des vecteurs de paramètres plausibles peuvent diverger de plusieurs ordres de grandeur, et moyenner sur eux dans la distribution prédictive a posteriori peut modifier d'un facteur important la probabilité d'événements rares. Calculer cette moyenne exige d'intégrer par rapport à une distribution a posteriori connue seulement à sa constante de normalisation près. Les quatre méthodes de cette section contournent cette constante inconnue en n'opérant que sur des rapports ou des différences où elle s'élimine : courbure locale au mode (Laplace), rapports de densités $\widetilde p/q$ (échantillonnage par rejet et échantillonnage préférentiel), rapports d'acceptation $\widetilde p(\boldsymbol\theta')/\widetilde p(\boldsymbol\theta)$ (Metropolis-Hastings) et objectif d'optimisation différant d'une constante de la divergence KL inverse (inférence variationnelle). Les échantillonneurs s'accompagnent de diagnostics intégrés (ESS des poids pour l'échantillonnage préférentiel, et $\widehat R$ scindé, temps d'autocorrélation $\kappa$ et MCSE pour les méthodes MCMC), tandis que les approximations gaussiennes doivent être contrôlées face à des échantillons. Bien que l'inférence bayésienne complète demeure intraitable pour les grands réseaux de neurones, la borne inférieure de l'évidence, les poids d'importance et la dynamique de Langevin reviennent tout au long du livre chaque fois que nous manipulons des distributions non normalisées.

<!--en:2294243a-->
## Exercices

<!--en:5840c830-->
1. **Acceptation de Metropolis-Hastings.** La probabilité d'acceptation de l':eqref:`eq_mdl-bayes-mh` transforme toute distribution de proposition en une chaîne ayant la distribution a posteriori pour cible.
    1. Sur un espace d'états continu, le noyau de transition comporte une partie à densité $g(\boldsymbol\theta'\mid\boldsymbol\theta)\alpha(\boldsymbol\theta,\boldsymbol\theta')$ et un atome en l'état courant $\boldsymbol\theta$ de masse $r(\boldsymbol\theta)=1-\int g(\boldsymbol\theta'\mid\boldsymbol\theta)\alpha(\boldsymbol\theta,\boldsymbol\theta')\,d\boldsymbol\theta'$, la probabilité d'un rejet. Montrez que la distribution a posteriori est stationnaire en tenant compte de cet atome. *Indication :* l'atome contribue pour $\pi(\boldsymbol\theta')r(\boldsymbol\theta')$ à la densité en $\boldsymbol\theta'$ après un pas.
    1. Un échantillonneur indépendant propose $\boldsymbol\theta'\sim q$ quel que soit l'état courant. Montrez que sa probabilité d'acceptation vaut $\min(1,w(\boldsymbol\theta')/w(\boldsymbol\theta))$ où $w$ est le poids d'importance de l':eqref:`eq_mdl-bayes-importance`. Que fait la chaîne après avoir atteint un état dont le poids est beaucoup plus grand que celui des propositions typiques ?
    1. La règle de Barker accepte une proposition symétrique avec la probabilité $\widetilde p(\boldsymbol\theta')/(\widetilde
       p(\boldsymbol\theta)+\widetilde p(\boldsymbol\theta'))$. Montrez qu'elle vérifie le bilan détaillé. Écrivez sa matrice de transition pour la chaîne à deux états du texte, et montrez que la chaîne de Metropolis se déplace plus souvent depuis chacun des deux états. Pour une chaîne à deux états, l'autocorrélation de toute fonction de l'état vaut $\rho_k=\lambda^k$, où $\lambda$ est la seconde valeur propre de la matrice de transition. Calculez $\lambda$ et $\kappa=(1+\lambda)/(1-\lambda)$ pour les deux règles. Laquelle donne la plus petite erreur de Monte-Carlo à nombre de pas égal ? *Indication :* Barker donne les coefficients hors diagonale $3/4$ et $1/4$, contre $1$ et $1/3$ pour Metropolis.
   :exlabel:`ex_mdl-bayesian-computation-mh-acceptance`

<!--en:dbfc9132-->
1. [code] **Échelle de proposition.** La fonction `run_chains` multiplie le facteur de Cholesky de `laplace_cov` par une échelle, fixée à $1.1$ dans le texte.
    1. Balayez cette échelle sur $\{0.05,0.2,0.5,1.1,1.7,2.4,3,10\}$, en conservant les 12 000 pas par chaîne et la période de chauffe. Pour chaque valeur, relevez le taux d'acceptation, le $\widehat R$ scindé et la plus petite ESS de `chain_ess` divisée par les $48{,}000$ évaluations de la log-densité conjointe des quatre chaînes. Tracez l'ESS par évaluation en fonction du taux d'acceptation. Sur quelle plage de taux d'acceptation l'ESS par évaluation reste-t-elle à moins d'un facteur deux de son maximum ?
    1. Pour une cible gaussienne centrée réduite en dimension $d$ et la proposition $\mathcal N(\boldsymbol\theta,(\ell^2/d)\mathbf I)$, :citet:`Roberts.Gelman.Gilks.1997` montrent que, lorsque $d\to\infty$, l'efficacité est maximale en $\ell\approx2.38$, où le taux d'acceptation vaut environ $0.234$. La distribution a posteriori logistique est proche de son approximation de Laplace, de sorte que le facteur de Cholesky la rend approximativement centrée réduite. Quelle échelle ce résultat suggère-t-il pour $d=2$ ? Comment la meilleure échelle de votre balayage et son taux d'acceptation s'y comparent-ils ?
    1. Lesquels des diagnostics du texte signalent un problème sur l'exécution d'échelle $0.05$ ? Le taux d'acceptation en fait-il partie ? À quelle distance de la moyenne sur grille se situe la moyenne a posteriori de cette exécution, exprimée en unités de sa propre MCSE ?
   :exlabel:`ex_mdl-bayesian-computation-proposal-scale`

<!--en:b3a197bb-->
1. **Laplace et paramétrisation.** Une pièce donne 9 fois face et 4 fois pile. Sous une distribution a priori uniforme, la distribution a posteriori de sa probabilité $\theta$ de tomber sur face est $\mathrm{Beta}(10,5)$, de moyenne $2/3$, d'écart-type $0.118$ et d'intervalle central à $95\%$ égal à $[0.419,0.872]$.
    1. L'approximation de Laplace de l':eqref:`eq_mdl-bayes-laplace` dans le paramètre $\theta$ a pour moyenne $9/13$ et pour écart-type $0.128$, comme calculé dans le texte. Donnez son intervalle central à $95\%$ ainsi que la probabilité qu'elle attribue hors de $[0,1]$.
    1. En log-cote $\eta=\log(\theta/(1-\theta))$, la densité a posteriori est proportionnelle à $\operatorname{sigmoid}(\eta)^{10}(1-\operatorname{sigmoid}(\eta))^5$, car le jacobien $d\theta/d\eta=\theta(1-\theta)$ ajoute une unité à chaque exposant. Montrez que son mode est $\eta=\log2$, calculez-y la courbure de la log-densité et ramenez l'intervalle central à $95\%$ de l'approximation de Laplace dans l'espace de $\theta$.
    1. Laquelle des deux approximations est la plus proche de la distribution a posteriori exacte ? Pourquoi l'approximation de Laplace dépend-elle de la paramétrisation, alors que la probabilité a posteriori exacte d'un événement tel que $\theta>1/2$ n'en dépend pas ?
   :exlabel:`ex_mdl-bayesian-computation-laplace-parameterization`

<!--en:66c19aae-->
1. [code] **Prédictions modérées.** ● Sous l'approximation de Laplace de l':eqref:`eq_mdl-bayes-laplace`, le logit $a=\mathbf z_\star^\top\boldsymbol\theta$ en une entrée de test $\mathbf z_\star=(1,x_\star)^\top$ suit une loi gaussienne de moyenne $\mu_a=\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}}$ et de variance $s_a^2=\mathbf z_\star^\top\mathbf H^{-1}\mathbf z_\star$. L'approximation probit $\operatorname{sigmoid}(a)\approx\Phi(\lambda a)$ avec $\lambda^2=\pi/8$, où $\Phi$ désigne la fonction de répartition de la loi normale centrée réduite, donne une forme explicite à l'intégrale prédictive de l':eqref:`eq_mdl-bayes-predictive` :cite:`MacKay.1992`.
    1. Montrez que $\mathbb{E}[\Phi(\lambda a)]=\Phi\bigl(\lambda\mu_a/\sqrt{1+\lambda^2s_a^2}\bigr)$ pour $a\sim\mathcal N(\mu_a,s_a^2)$. *Indication :* écrivez $\Phi(\lambda a)$ sous la forme $P(U\le\lambda a)$ pour une variable normale centrée réduite indépendante $U$. Déduisez-en que la prédiction modérée $\operatorname{sigmoid}\bigl(\mu_a/\sqrt{1+\pi s_a^2/8}\bigr)$ est comprise entre $\operatorname{sigmoid}(\mu_a)$ et $1/2$.
    1. Calculez les prédictions modérées en $x_\star\in\{-3,2,7\}$ à partir de `theta_map` et `laplace_cov`, puis comparez-les aux valeurs par substitution et prédictives a posteriori affichées par votre exécution.
    1. Calculez trois quantités aux mêmes entrées : la prédiction par substitution $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}})$, la prédiction évaluée en la moyenne a posteriori $\operatorname{sigmoid}(\mathbf z_\star^\top\mathbb{E}[\boldsymbol\theta\mid\mathcal D])$ et la prédiction a posteriori $\mathbb{E}[\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta)\mid\mathcal D]$. Laquelle des deux étapes, du mode vers la moyenne puis de la moyenne vers l'espérance prédictive, éloigne la prédiction de $1/2$, et laquelle l'en rapproche ? Pourquoi ces deux étapes sont-elles faibles en $x_\star=2$, mais pas en $x_\star=-3$ ni en $x_\star=7$ ? Qu'est-ce que cela implique quant à l'emploi de l'approximation de Laplace pour tempérer des prédictions trop confiantes ?
   :exlabel:`ex_mdl-bayesian-computation-moderated-predictions`

<!--en:c3417d5d-->
1. [code] **Prédire l'ESS des poids.** ● D'après la proposition du texte, $N_{\mathrm{eff}}/N$ tend vers $(\mathbb{E}_q[w])^2/\mathbb{E}_q[w^2]$ lorsque le nombre $N$ de tirages augmente.
    1. Soient en dimension un la cible normalisée $\mathcal N(\mu,s_p^2)$ et la proposition $\mathcal N(\nu,s_q^2)$, et posons $r=s_q/s_p$. Montrez que, pour $s_q^2>s_p^2/2$,

       $$\frac{\mathbb{E}_q[w^2]}{(\mathbb{E}_q[w])^2}=\frac{r^2}{\sqrt{2r^2-1}}\exp\!\left(\frac{(\mu-\nu)^2}{2s_q^2-s_p^2}\right),$$

       et que ce rapport est infini pour $s_q^2\le s_p^2/2$. Quelle valeur de $r$ minimise ce rapport lorsque $\mu=\nu$ ?
    1. Approchez la distribution a posteriori par des gaussiennes indépendantes ayant les moyennes et écarts-types de la grille, en négligeant la corrélation, de sorte que le rapport se factorise sur les coordonnées. Prédisez l'ESS des 20 000 tirages issus de la proposition a priori et comparez-la à la valeur affichée. Répétez l'opération pour les propositions a priori avec $\tau=0.5$ et $\tau=10$ : fixez `prior_var` $=\tau^2$ dans la cellule du modèle, réexécutez les cellules jusqu'à celle d'échantillonnage préférentiel et comparez prédiction et mesure. Quel facteur de la formule fait d'une distribution a priori étroite une mauvaise proposition, et lequel fait d'une distribution a priori large une mauvaise proposition ?
    1. Sous la même approximation, pour quelles coordonnées de votre exécution la proposition $\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},0.3\,\mathbf I)$ présente-t-elle une variance des poids infinie ? Exécutez-la dix fois avec 5000 tirages et relevez l'ESS, le plus grand poids normalisé ainsi que la moyenne a posteriori estimée. Pourquoi une exécution dont l'estimation paraît plausible ne prouve-t-elle pas que la proposition est adéquate ?
    1. L'échantillonnage par rejet à partir de la distribution a priori conserve un tirage avec la probabilité $L(\boldsymbol\theta)/\max L$, où $L$ est la vraisemblance et $\max L$ sa valeur à l'estimation du maximum de vraisemblance (pour des données séparables, sa borne supérieure 1). Mesurez le taux d'acceptation sur vos données puis sur un jeu contenant dix fois plus de points. Expliquez la décroissance en $n$ à partir du volume de la distribution a posteriori, et comparez ce taux à la fraction d'ESS de l'échantillonnage préférentiel issu de la même distribution a priori.
   :exlabel:`ex_mdl-bayesian-computation-weight-ess`

<!--en:36facba3-->
1. [code] **Estimer l'évidence.** ● Soient $q$ une distribution de proposition normalisée, $w=p(\mathcal D,\boldsymbol\theta)/q(\boldsymbol\theta)$ et $\hat Z_N=\frac1N\sum_{s=1}^Nw(\boldsymbol\theta_s)$ pour des tirages indépendants $\boldsymbol\theta_s\sim q$.
    1. Montrez que $\hat Z_N$ est un estimateur sans biais de $p(\mathcal D)$ et que $\mathbb{E}[\log\hat Z_N]\le\log p(\mathcal D)$. Montrez que $\mathbb{E}[\log\hat Z_1]$ coïncide avec l'ELBO de l':eqref:`eq_mdl-bayes-vi-elbo` associée à $q$ et que $\mathbb{E}[\log\hat Z_N]$ est croissante en $N$ :cite:`Burda.Grosse.Salakhutdinov.2016`.
    1. La fonction `log_joint` omet la constante de normalisation $-\log(2\pi\tau^2)$ de la distribution a priori bidimensionnelle. Ajoutez-la, puis calculez $\log p(\mathcal D)$ de trois manières : en sommant la densité sur la grille et en multipliant par l'aire d'une cellule, par $\hat Z_N$ avec 5000 tirages selon la proposition de Laplace, et par l'évidence de Laplace $\log\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})+\log2\pi-\tfrac12\log\det\mathbf H$. L'estimation de Laplace de $p(\mathcal D)$ ressort inférieure de quelques pour cent, soit environ $0.04$ sur $\log p(\mathcal D)$. Quelle caractéristique de la distribution a posteriori, observée dans la cellule de grille, explique ce signe ?
    1. Estimez l'ELBO de l'approximation de Laplace et celle de l'ajustement à champ moyen à l'aide de $10^5$ tirages pour chacune, et indiquez la MCSE de chaque estimation. D'après l':eqref:`eq_mdl-bayes-elbo-gap`, l'écart entre $\log p(\mathcal D)$ et l'ELBO de $q$ vaut $D_{\textrm{KL}}(q\|p(\cdot\mid\mathcal D))$. Comparez les deux gaussiennes selon cette divergence.
   :exlabel:`ex_mdl-bayesian-computation-evidence`

<!--en:7397c8b0-->
1. [code] **Une distribution a posteriori à deux modes.** ● Cinquante observations sont tirées selon $y_i\sim\mathcal N(\theta^2,1)$ avec la vraie valeur $\theta=1$, et $\theta$ suit la distribution a priori $\mathcal N(0,4)$. La vraisemblance ne dépend de $\theta$ qu'à travers $\theta^2$, tout comme la perte d'un réseau de neurones reste inchangée lorsque les poids entrants, le biais et les poids sortants d'une unité cachée $\tanh$ changent simultanément de signe. La distribution a posteriori est donc symétrique par $\theta\mapsto-\theta$.
    1. Calculez la distribution a posteriori sur une grille unidimensionnelle. Indiquez $\mathbb{E}[\theta\mid\mathcal D]$, $\mathbb{E}[\theta^2\mid\mathcal D]$, ainsi que le rapport entre la densité a posteriori en $\theta=0$ et sa valeur en un mode.
    1. Montrez que la gaussienne qui minimise la divergence directe $D_{\textrm{KL}}(p\|q)$ reproduit la moyenne et la variance de $p$. Où cette gaussienne place-t-elle son mode pour la présente distribution a posteriori, et quelle est la plausibilité de ce point sous $p$ ?
    1. Ajustez trois approximations locales : l'approximation de Laplace au mode strictement positif, une gaussienne unidimensionnelle ajustée par montée de l'ELBO de la cellule variationnelle initialisée en $m=0.5$, et quatre chaînes de Metropolis d'écart-type de proposition $0.2$ initialisées en $\theta\in\{0.5,1,1.5,2\}$. Relancez ensuite les chaînes depuis $\theta\in\{-2,-0.5,0.5,2\}$. Quelles méthodes ne rapportent qu'un seul mode ? Pour chaque exécution, lesquels de ses diagnostics ($\widehat R$ scindé et ESS pour les chaînes, ELBO pour l'ajustement variationnel) révèlent le problème ?
    1. Quelles espérances a posteriori une approximation unimodale estime-t-elle malgré tout correctement ? Un réseau comportant $h$ unités cachées $\tanh$ possède l'inversion de signe de ce problème pour chaque unité, ainsi que les $h!$ permutations de ses unités cachées (exercice :exref:`ex_mdl-maximum-likelihood-relu-symmetries`). Combien de copies équivalentes d'un mode sa distribution a posteriori compte-t-elle sous une distribution a priori gaussienne isotrope ? Qu'est-ce que cela suggère quant à l'approximation de la distribution a posteriori d'un réseau de neurones par l'une des méthodes de cette section ?
   :exlabel:`ex_mdl-bayesian-computation-two-modes`

<!--en:c17f3a86-->
1. [code] **Queues de la distribution a posteriori logistique.** ●● Pour l'échantillonnage préférentiel, un théorème central limite requiert un moment d'ordre deux fini des poids. La proposition de Laplace de la cellule d'échantillonnage préférentiel atteint généralement une ESS élevée. Dans tout l'exercice, $\tau^2=$ `prior_var` $=4$ désigne la variance a priori figurant dans la distribution a posteriori de l':eqref:`eq_mdl-bayes-logistic-posterior`.
    1. Fixez un vecteur unitaire $\mathbf v$ et posez $\boldsymbol\theta=t\mathbf v$. Montrez que la log-vraisemblance de l':eqref:`eq_mdl-bayes-logistic-posterior` vaut $-c(\mathbf v)t+O(1)$ lorsque $t\to\infty$, où $c(\mathbf v)$ est la somme des termes $|\mathbf z_i^\top\mathbf v|$ sur les observations telles que $y_i=1$ et $\mathbf z_i^\top\mathbf v<0$, ou telles que $y_i=0$ et $\mathbf z_i^\top\mathbf v>0$. Pour quels jeux de données a-t-on $c(\mathbf v)>0$ pour tout $\mathbf v$ ?
    1. Déduisez-en qu'une proposition gaussienne $\mathcal N(\mathbf m,\mathbf S)$ vérifie $\mathbb{E}_q[w^2]=\infty$ lorsqu'au moins une valeur propre de $\mathbf S$ est strictement inférieure à $\tau^2/2$, et $\mathbb{E}_q[w^2]<\infty$ lorsque toutes les valeurs propres de $\mathbf S$ dépassent strictement $\tau^2/2$. Laquelle des deux propositions de la cellule d'échantillonnage préférentiel possède des poids de variance finie ? Comparez cette réponse à celle que fournit la formule de l'exercice :exref:`ex_mdl-bayesian-computation-weight-ess`a pour la proposition de Laplace lorsque la distribution a posteriori est approchée par une gaussienne.
    1. Le long de chaque vecteur propre de `laplace_cov`, dans les deux sens, déterminez la distance de Mahalanobis à $\boldsymbol\theta_{\mathrm{MAP}}$ au-delà de laquelle $\widetilde p^2/q$ dépasse sa valeur en $\boldsymbol\theta_{\mathrm{MAP}}$. Quelle est la probabilité qu'un unique tirage issu de la proposition de Laplace tombe aussi loin ? Conciliez votre réponse avec l'ESS affichée par votre exécution.
    1. :citet:`Geweke.1989` construit des densités d'échantillonnage préférentiel à partir d'approximations de Student-$t$ multivariées au mode a posteriori. Utilisez une proposition de Student-$t$ à $3$ degrés de liberté, centrée en $\boldsymbol\theta_{\mathrm{MAP}}$ et de matrice d'échelle `laplace_cov`, et montrez que ses poids ont une variance finie. Comparez-la à la proposition de Laplace sur 20 exécutions au regard de l'ESS et de l'estimation de la probabilité de queue $P(\theta_1>\bar\theta_1+3s_1\mid\mathcal D)$, où $\bar\theta_1$ et $s_1$ désignent la moyenne et l'écart-type sur grille de la pente ; pour obtenir une valeur de référence, évaluez la distribution a posteriori sur une grille deux fois plus large. Testez également le mélange défensif du texte et expliquez pourquoi ses poids sont bornés.
   :exlabel:`ex_mdl-bayesian-computation-posterior-tails`

<!--en:fcb38077-->
1. [code] **Propositions de Langevin.** ●● L'algorithme de Langevin corrigé par Metropolis propose $\boldsymbol\theta'=\boldsymbol\theta+\tfrac{\epsilon^2}{2}\mathbf
   C\nabla\log\widetilde p(\boldsymbol\theta)+\epsilon\,\mathbf
   C^{1/2}\boldsymbol\xi$ avec $\boldsymbol\xi\sim\mathcal N(\mathbf
   0,\mathbf I)$ et un préconditionneur $\mathbf C$ ; prenez pour $\mathbf C$ la covariance de Laplace $\mathbf H^{-1}$ et pour $\mathbf C^{1/2}$ son facteur de Cholesky.
    1. Écrivez la densité de proposition $g(\boldsymbol\theta'\mid\boldsymbol\theta)$ ainsi que le facteur de Hastings de la règle d'acceptation de l':eqref:`eq_mdl-bayes-mh`. Pourquoi la proposition n'est-elle pas symétrique ?
    1. Implémentez l'échantillonneur à l'aide de `grad_log_joint` et lancez quatre chaînes pour $\epsilon\in\{0.5,1,1.5\}$. Indiquez le taux d'acceptation, le $\widehat R$ scindé et l'ESS par évaluation du gradient, puis comparez avec l'ESS par évaluation de la log-densité conjointe de la marche aléatoire.
    1. Sans l'étape d'acceptation, la chaîne devient l'algorithme de Langevin non corrigé. Exécutez-le pour $\epsilon=1$ et comparez sa moyenne et ses écarts-types à ceux de la grille. Laquelle des deux erreurs, le biais de discrétisation ou l'erreur de Monte-Carlo, l'étape de Metropolis élimine-t-elle ?
   :exlabel:`ex_mdl-bayesian-computation-mala`

<!--en:948b0387-->
[Discussions](https://d2l.discourse.group/t/36833)

<!--en:814a7aa8-->
Calcul bayésien : Laplace, échantillonnage préférentiel, MCMC et inférence variationnelle<br>**prédictive a posteriori · approximation de Laplace · échantillonnage préférentiel et ESS · Metropolis-Hastings · diagnostics de mélange · inférence variationnelle**

<!--en:97f05614-->
::: {.slide title="Pourquoi les estimations ponctuelles échouent loin des données"}

<!--en:25d9aa8a-->
[Motivation et problème central]{.kicker}

<!--en:62ca0561-->
- **Régression logistique 1D sur $n = 20$ points ($x_i \in [0, 4]$) :** dans la plage d'entraînement en $x_\star = 2$, la prédiction MAP par substitution ($0.524$) et la moyenne a posteriori ($0.529$) s'accordent à $0.01$ près.

<!--en:977be4ff-->
- **Désaccord de plusieurs ordres de grandeur hors des données :** en $x_\star = -3$, les vecteurs de paramètres plausibles prédisent des valeurs allant de $4 \times 10^{-5}$ à $0.09$.

<!--en:53f39350-->
- **Facteur cinq sur les événements rares :** la moyenne prédictive a posteriori vaut $0.019$, soit environ **$4.6\times$ plus** que la prédiction MAP par substitution ($0.0041$), incurvant la courbe des log-cotes vers zéro hors des données.

<!--en:22c18a96-->
::: {.slide title="Distribution prédictive a posteriori et cible non normalisée"}

<!--en:e8756717-->
[Le problème d'intégration]{.kicker}

<!--en:251fba46-->
- **Densité conjointe non normalisée :** en régression logistique bayésienne, $\widetilde{p}(\boldsymbol{\theta}) = p(\mathcal{D} \mid \boldsymbol{\theta})p(\boldsymbol{\theta})$ et ses dérivées $\nabla \log \widetilde{p}, \mathbf{H}(\boldsymbol{\theta})$ s'évaluent en temps $O(n)$.

<!--en:bd975028-->
- **Élimination de $p(\mathcal{D})$ :** comme l'évidence $p(\mathcal{D}) = \int \widetilde{p}(\boldsymbol{\theta})\,d\boldsymbol{\theta}$ est intraitable, Laplace, l'échantillonnage préférentiel, les méthodes MCMC et l'inférence variationnelle opèrent tous sur des rapports ou des différences où $p(\mathcal{D})$ disparaît.

<!--en:cd58bbd6-->
::: {.slide title="Pente et courbure de la log-densité a posteriori"}

<!--en:5d6bf713-->
[Gradient et opposé de la hessienne]{.kicker}

<!--en:d1c04b43-->
La dérivation de $\log \widetilde{p}(\boldsymbol{\theta})$ par rapport à $\boldsymbol{\theta}$ fournit le gradient et l'opposé de la matrice hessienne utilisés par l'optimisation, l'approximation de Laplace et les échantillonneurs guidés par le gradient :

<!--en:7ef297a2-->
- **Gradient piloté par les résidus :** chaque observation $i$ tire $\boldsymbol{\theta}$ selon $\mathbf{z}_i$ proportionnellement à son erreur de prédiction $y_i - p_i$, tandis que la distribution a priori rappelle radialement $\boldsymbol{\theta}$ vers l'origine.

<!--en:9a7d3ff3-->
- **Courbure pondérée par l'incertitude :** comme $p_i(1-p_i) \le 1/4$ culmine en $p_i = 1/2$, les exemples proches de la frontière de décision apportent l'essentiel de la courbure à $\mathbf{H}(\boldsymbol{\theta})$.

<!--en:78511512-->
- **Stricte log-concavité :** la distribution a priori ajoute $\tau^{-2}\mathbf{I}$, relevant chaque valeur propre de $\mathbf{H}(\boldsymbol{\theta})$ à au moins $\tau^{-2} > 0$, si bien que la distribution a posteriori possède un unique mode global fini $\boldsymbol{\theta}_{\mathrm{MAP}}$, même sur des données linéairement séparables.

<!--en:1e3faa7b-->
::: {.slide title="L'approximation de Laplace : une gaussienne au mode"}

<!--en:026901f8-->
[Méthode 1 : ajustement quadratique local]{.kicker}

<!--en:f7086e65-->
- **Développement de Taylor à l'ordre deux en $\boldsymbol{\theta}_{\mathrm{MAP}}$ :** puisque $\nabla \log \widetilde{p}(\boldsymbol{\theta}_{\mathrm{MAP}}) = \mathbf{0}$, le développement autour du mode avec $\mathbf{H} = \mathbf{H}(\boldsymbol{\theta}_{\mathrm{MAP}})$ donne :
  $$\log \widetilde{p}(\boldsymbol{\theta}) \approx \log \widetilde{p}(\boldsymbol{\theta}_{\mathrm{MAP}}) - \frac{1}{2}(\boldsymbol{\theta} - \boldsymbol{\theta}_{\mathrm{MAP}})^\top \mathbf{H}(\boldsymbol{\theta} - \boldsymbol{\theta}_{\mathrm{MAP}})$$

<!--en:b74c2367-->
- **Le passage à l'exponentielle fournit une gaussienne :** $p(\boldsymbol{\theta} \mid \mathcal{D}) \approx \mathcal{N}\bigl(\boldsymbol{\theta}_{\mathrm{MAP}},\, \mathbf{H}^{-1}\bigr)$.

<!--en:e2f8c750-->
- **Aveugle à l'asymétrie et aux bords :** sur $\mathrm{Gamma}(4,1) \propto \theta^3 e^{-\theta}$ ($\theta > 0$), Laplace ajuste $\mathcal{N}(3, 3)$ au mode $\theta = 3$, manquant la vraie moyenne $4$ et laissant fuir $4.2\%$ de masse sous $\theta = 0$.

<!--en:3aeb3658-->
::: {.slide title="Calculer l'approximation de Laplace par la méthode de Newton"}

<!--en:e94df919-->
[Mode et courbure en code]{.kicker}

<!--en:7c718fac-->
Dix pas de Newton $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} + \mathbf{H}(\boldsymbol{\theta})^{-1}\nabla \log \widetilde{p}(\boldsymbol{\theta})$ depuis l'origine localisent $\boldsymbol{\theta}_{\mathrm{MAP}}$, et une inversion matricielle $\mathbf{H}(\boldsymbol{\theta}_{\mathrm{MAP}})^{-1}$ fournit la covariance :

<!--en:5b033b47-->
- **Rétrécissement vers l'origine :** la distribution a priori ramène le mode ajusté $\boldsymbol{\theta}_{\mathrm{MAP}} = (-2.14, 1.12)$ vers zéro par rapport aux vrais paramètres générateurs $\boldsymbol{\theta}^\star = (-3.0, 1.5)$.

<!--en:cad30328-->
- **Forte corrélation négative ($\rho = -0.86$) :** comme toutes les entrées d'entraînement $x_i \in [0, 4]$ sont positives, augmenter la pente $\theta_1$ impose de diminuer l'ordonnée à l'origine $\theta_0$ pour que la frontière de décision $-\theta_0/\theta_1 \approx 2$ demeure au sein du nuage de données.

<!--en:75d1c848-->
::: {.slide title="Référence exacte sur grille : l'asymétrie décale la moyenne"}

<!--en:42213f8e-->
[Vérité terrain en basse dimension]{.kicker}

<!--en:c3981d84-->
Avec $d = 2$ paramètres, évaluer $\widetilde{p}(\boldsymbol{\theta})$ sur un réseau $241 \times 241$ couvrant $\boldsymbol{\theta}_{\mathrm{MAP}} \pm 7$ écarts-types de Laplace fournit une référence exacte :

<!--en:9cbe6d37-->
- **L'asymétrie sépare la moyenne du mode :** comme des pentes plus fortes restent plausibles dès que tous les points éloignés de la frontière sont classés avec une probabilité proche de $0$ ou de $1$, la distribution a posteriori est asymétrique vers les grandes pentes : la vraie pente moyenne ($1.24$) se situe $+0.25$ écart-type au-dessus de la pente MAP ($1.12$).

<!--en:a9c6f4d2-->
- **Fléau de la dimension :** un réseau de $m$ points par axe exige $m^d$ évaluations ($241^2 \approx 5.8 \times 10^4$ en $2\text{D}$, mais $241^{100} \approx 10^{238}$ en $100\text{D}$), ce qui cantonne l'intégration sur grille à une référence en basse dimension.

<!--en:74ceb86c-->
::: {.slide title="Extrapolation par substitution face à la prédictive a posteriori"}

<!--en:e35d94ad-->
[Modération prédictive]{.kicker}

<!--en:7a59b12a-->
Comparer la prédiction MAP par substitution $\operatorname{sigmoid}(\mathbf{z}_\star^\top \boldsymbol{\theta}_{\mathrm{MAP}})$ à la prédictive a posteriori exacte sur grille en $x_\star \in \{-3, 2, 7\}$ montre comment l'incertitude sur les paramètres tempère les prédictions extrêmes :

<!--en:a90ce13e-->
- **Pourquoi l'incertitude ramène les prédictions vers $1/2$ :** pour des logits très négatifs $a = \mathbf{z}_\star^\top \boldsymbol{\theta} \ll 0$, $\operatorname{sigmoid}(a) \approx e^a$ est strictement convexe. Par l'inégalité de Jensen, $\mathbb{E}[e^a] > e^{\mathbb{E}[a]}$ : les modèles de pente plus douce produisent des probabilités bien plus grandes en $x_\star = -3$ et dominent la moyenne a posteriori.

<!--en:7ce15002-->
::: {.slide title="Expliquer le décalage prédictif de 1,51 nat en x = -3"}

<!--en:db89576e-->
[Décomposition de la log-probabilité]{.kicker}

<!--en:5591c3d6-->
- **Gain quadratique de variance ($+2.87$ nats) :** un logit gaussien $a \sim \mathcal{N}(\mu, s^2)$ vérifie $\log \mathbb{E}[e^a] = \mu + s^2/2$, faisant passer la log-probabilité de $-6.06$ à $-3.19$.

<!--en:893b8e82-->
- **Trois effets compensateurs ($-1.36$ nat au total) :** l'asymétrie du mode vers la moyenne ($-0.57$), une queue supérieure du logit plus courte ($-0.47$) et la saturation de la sigmoïde $\operatorname{sigmoid}(a) < e^a$ ($-0.32$) conduisent au gain net de $+1.51$ nat ($4.6\times$).

<!--en:3dd40e9e-->
::: {.slide title="Échantillonnage par rejet et effondrement dimensionnel"}

<!--en:a3b4dd2b-->
[Méthode 2A : acceptation sous enveloppe]{.kicker}

<!--en:8022ba7c-->
Étant donné une proposition maniable $q(\boldsymbol{\theta})$ et une constante d'enveloppe supérieure $M$ telle que $M q(\boldsymbol{\theta}) \ge \widetilde{p}(\boldsymbol{\theta})$ partout, l'**échantillonnage par rejet** accepte chaque tirage $\boldsymbol{\theta} \sim q$ avec la probabilité $a(\boldsymbol{\theta}) = \frac{\widetilde{p}(\boldsymbol{\theta})}{M q(\boldsymbol{\theta})}$ :

<!--en:7b4b33a5-->
- **Exactitude sans connaître $p(\mathcal{D})$ :** les tirages acceptés suivent exactement $\widetilde{p}(\boldsymbol{\theta})/p(\mathcal{D}) = p(\boldsymbol{\theta} \mid \mathcal{D})$, tandis que l'évidence inconnue ne détermine que le taux marginal d'acceptation $\int \frac{\widetilde{p}(\boldsymbol{\theta})}{M}\,d\boldsymbol{\theta} = \frac{p(\mathcal{D})}{M}$.

<!--en:cdd573bd-->
- **Effondrement exponentiel en $d$ :** comme la distribution a posteriori se contracte autour de $\boldsymbol{\theta}^\star$ à la vitesse $n^{-1/2}$ selon chacune des $d$ coordonnées, son volume relatif à la distribution a priori décroît en $n^{-d/2}$ ($30.5\%$ pour $9\text{H}, 4\text{T}$ $\to$ $10\%$ pour $90\text{H}, 40\text{T}$ $\to$ $3\%$ pour $900\text{H}, 400\text{T}$).

<!--en:e028ef08-->
::: {.slide title="Échantillonnage préférentiel auto-normalisé"}

<!--en:f0912c34-->
[Méthode 2B : repondérer tous les tirages]{.kicker}

<!--en:5e6ce204-->
Au lieu d'écarter des propositions, l'**échantillonnage préférentiel** conserve chaque tirage $\boldsymbol{\theta}_1, \dots, \boldsymbol{\theta}_N \sim q$ et le pondère par le rapport non normalisé $w(\boldsymbol{\theta}) = \frac{\widetilde{p}(\boldsymbol{\theta})}{q(\boldsymbol{\theta})}$ :

<!--en:3c3fd87d-->
où $\bar{w}_s = \frac{w_s}{\sum_{r=1}^N w_r}$ sont les poids auto-normalisés (calculés de façon stable par log-sum-exp) et $\mathbb{E}_q[w] = p(\mathcal{D})$ s'élimine dans le rapport :

<!--en:da80690f-->
::: {.slide title="Taille d'échantillon effective et divergence du khi-deux"}

<!--en:a19461e1-->
[Diagnostiquer la dégénérescence des poids]{.kicker}

<!--en:af76ffe2-->
- **Taille d'échantillon effective (ESS) :** lorsqu'un tirage porte presque tout le poids, $N$ échantillons pondérés ne valent qu'un seul tirage. L'ESS quantifie cet effet au moyen des poids normalisés $\bar{w}_s$ :
  $$N_{\mathrm{eff}} = \frac{1}{\sum_{s=1}^N \bar{w}_s^2}$$

<!--en:e9f691e7-->
- **Limite des grands échantillons :** lorsque $N \to \infty$, $\frac{N_{\mathrm{eff}}}{N} \to \frac{(\mathbb{E}_q[w])^2}{\mathbb{E}_q[w^2]} = \frac{1}{1 + \chi^2(p \,\|\, q)} \ge \frac{p(\mathcal{D})}{M}$, faisant toujours mieux que l'échantillonnage par rejet ($42.0\%$ contre $30.5\%$ sur la pièce).

<!--en:cb2c40e0-->
- **Risque de masse non visitée :** l'ESS empirique mesure l'inégalité des poids parmi les tirages observés, et non le fait que $q$ ait recouvert tous les modes de $p$.

<!--en:a37cafea-->
::: {.slide title="Piège : queues légères et variance infinie des poids"}

<!--en:c609fb25-->
[Queues de proposition en régression logistique]{.kicker}

<!--en:caac2a71-->
Comparer la distribution a priori gaussienne large ($N = 20{,}000$) à la gaussienne ciblée de Laplace ($N = 5{,}000$) sur la loi a posteriori logistique met en évidence un risque majeur lié aux queues :

<!--en:6175c610-->
- **Pourquoi la proposition de Laplace a une variance des poids infinie ($\mathbb{E}_q[w^2] = \infty$) :** le long de toute demi-droite $\boldsymbol{\theta} = t\mathbf{v}$, la log-vraisemblance logistique ne décroît que linéairement en $t$, de sorte que les queues de la distribution a posteriori sont gaussiennes avec la variance *a priori* $\tau^2 = 4$. En conséquence, $\int (\widetilde{p}^2 / q)\,d\boldsymbol{\theta} = \infty$ dès qu'une valeur propre de la covariance de proposition $\mathbf{S}$ vérifie $\lambda_{\min}(\mathbf{S}) \le \tau^2/2 = 2$.

<!--en:5e3560f9-->
- **Correctifs défensifs :** les deux valeurs propres de Laplace ($1.17$ et $0.05$) sont inférieures à $2$, provoquant de rares effondrements catastrophiques de l'ESS sur des exécutions répétées. Recourir à une **proposition de Student-$t$** à queues plus lourdes ou à un **mélange défensif** $q = 0.9\,\mathcal{N}(\boldsymbol{\theta}_{\mathrm{MAP}}, \mathbf{H}^{-1}) + 0.1\,\text{prior}$ garantit des poids bornés $w \le 10$.

<!--en:0068e53c-->
::: {.slide title="Monte-Carlo par chaînes de Markov et règle de Metropolis"}

<!--en:c229cc50-->
[Méthode 3 : marches aléatoires locales]{.kicker}

<!--en:dcfb7a04-->
- **Chaîne de Markov stationnaire :** au lieu d'une unique proposition globale $q$, les méthodes MCMC construisent un noyau de transition $T(\boldsymbol{\theta}' \mid \boldsymbol{\theta})$ qui laisse la distribution a posteriori invariante : $\int \pi(\boldsymbol{\theta})T(\boldsymbol{\theta}' \mid \boldsymbol{\theta})\,d\boldsymbol{\theta} = \pi(\boldsymbol{\theta}')$.

<!--en:a5f7adb9-->
- **Probabilité d'acceptation de Metropolis-Hastings :** depuis l'état $\boldsymbol{\theta}$, proposer $\boldsymbol{\theta}' \sim g(\cdot \mid \boldsymbol{\theta})$ et accepter avec la probabilité :
  $$\alpha(\boldsymbol{\theta}, \boldsymbol{\theta}') = \min\!\left(1,\, \frac{\widetilde{p}(\boldsymbol{\theta}')\,g(\boldsymbol{\theta} \mid \boldsymbol{\theta}')}{\widetilde{p}(\boldsymbol{\theta})\,g(\boldsymbol{\theta}' \mid \boldsymbol{\theta})}\right)$$

<!--en:f10761b5-->
- **L'évidence s'élimine dans le rapport :** pour des propositions symétriques $g(\boldsymbol{\theta}'\mid\boldsymbol{\theta}) = g(\boldsymbol{\theta}\mid\boldsymbol{\theta}')$, les déplacements ascendants ($\widetilde{p}' \ge \widetilde{p}$) sont toujours acceptés et les déplacements descendants le sont avec la probabilité $\widetilde{p}'/\widetilde{p}$.

<!--en:a8090c4d-->
::: {.slide title="Pourquoi les propositions rejetées doivent répéter l'état courant"}

<!--en:35279e42-->
[Exemple résolu de Metropolis à deux états]{.kicker}

<!--en:a61d3d6e-->
- **Cible $\pi = (1/4, 3/4)$ avec proposition d'échange :** lorsque la proposition suggère toujours l'*autre* état, le passage $1 \to 2$ est ascendant ($\widetilde{p}_2/\widetilde{p}_1 = 3 \implies \alpha = 1$), tandis que le passage $2 \to 1$ est descendant ($\alpha = 1/3$).

<!--en:b3238733-->
- **Vérification de la stationnarité :** la matrice de transition $\mathbf{T} = \begin{pmatrix}0 & 1 \\ 1/3 & 2/3\end{pmatrix}$ préserve $\pi$ :
  $$\bigl(\tfrac{1}{4},\, \tfrac{3}{4}\bigr)\begin{pmatrix}0 & 1 \\ 1/3 & 2/3\end{pmatrix} = \bigl(\tfrac{1}{4},\, \tfrac{3}{4}\bigr)$$

<!--en:fc257f5c-->
- **Importance des répétitions :** la boucle sur soi $T_{22} = 2/3$ comptabilise les déplacements rejetés depuis l'état $2$. Ignorer les rejets ferait alterner $2, 1, 2, 1$ et convergerait vers $(1/2, 1/2)$.

<!--en:b95ceddc-->
::: {.slide title="Le bilan détaillé garantit la stationnarité a posteriori"}

<!--en:06ec9fa2-->
[Le théorème fondamental des méthodes MCMC]{.kicker}

<!--en:07795ef0-->
- **Flux symétrique sous Metropolis-Hastings :** pour $\boldsymbol{\theta}' \ne \boldsymbol{\theta}$, $\pi(\boldsymbol{\theta})g(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\alpha(\boldsymbol{\theta}, \boldsymbol{\theta}') = \min\bigl\{\pi(\boldsymbol{\theta})g(\boldsymbol{\theta}'\mid\boldsymbol{\theta}),\, \pi(\boldsymbol{\theta}')g(\boldsymbol{\theta}\mid\boldsymbol{\theta}')\bigr\}$.

<!--en:116f41e8-->
- **Bilan détaillé $\implies$ stationnarité :** intégrer les deux membres par rapport à $\boldsymbol{\theta}$ donne $\int \pi(\boldsymbol{\theta})T(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\,d\boldsymbol{\theta} = \pi(\boldsymbol{\theta}')$.

<!--en:46959de6-->
::: {.slide title="Implémenter Metropolis préconditionné en NumPy"}

<!--en:8c47a1bc-->
[Marche aléatoire mise à l'échelle par Cholesky]{.kicker}

<!--en:cf3d44b6-->
Mettre en forme les propositions gaussiennes locales $\boldsymbol{\theta}' = \boldsymbol{\theta} + s\mathbf{L}\boldsymbol{\epsilon}$ avec le facteur de Cholesky $\mathbf{L}\mathbf{L}^\top = \mathbf{H}^{-1}$ de la covariance de Laplace aligne la marche aléatoire sur la corrélation $-0.86$ de la distribution a posteriori :

<!--en:38f91ca2-->
Lancer $4$ chaînes depuis des points initiaux surdispersés $\boldsymbol{\theta}_{\mathrm{MAP}} + 2\mathbf{L}\boldsymbol{\epsilon}$ à l'échelle $s = 1.1$ en écartant $2{,}000$ pas de chauffe conduit à un taux d'acceptation d'environ $50\%$ :

<!--en:94435a23-->
::: {.slide title="Trois diagnostics de mélange et de précision en MCMC"}

<!--en:3df29087-->
[R-chapeau scindé, temps d'autocorrélation et MCSE]{.kicker}

<!--en:7062ad56-->
Comme les états d'une chaîne de Markov sont corrélés en série et démarrent hors de l'équilibre, toute exécution MCMC exige trois contrôles quantitatifs :

<!--en:da5e69cc-->
- **1. $\widehat{R}$ scindé (facteur de réduction d'échelle potentielle) :** scinder $c$ chaînes de longueur $N$ en $2c$ demi-chaînes de longueur $N/2$, puis comparer la variance inter-chaînes $B$ à la variance intra-chaîne moyenne $W$ :
  $$\widehat{R} = \sqrt{\frac{\frac{N-1}{N}W + \frac{1}{N}B}{W}} \qquad (\text{require } \widehat{R} < 1.01)$$

<!--en:ff766be4-->
- **2. Temps d'autocorrélation intégré $\kappa$ et $N_{\mathrm{eff}}$ :** avec l'autocorrélation $\rho_k$ au décalage $k$, $\kappa = 1 + 2\sum_{k \ge 1} \rho_k$ compte le nombre de pas corrélés équivalant à un tirage indépendant, soit $N_{\mathrm{eff}} = \frac{cN}{\kappa}$. Pour une chaîne AR(1) $x_t = \phi x_{t-1} + \varepsilon_t$, $\rho_k = \phi^k \implies \kappa = \frac{1+\phi}{1-\phi}$ ($\phi = 0.9 \implies \kappa = 19$ ; $\phi = 0.99 \implies \kappa = 199$).

<!--en:4cbf736e-->
- **3. Erreur type de Monte-Carlo (MCSE) :** d'après le théorème central limite pour les chaînes de Markov, l'erreur type de la moyenne empirique vaut $\mathrm{MCSE} = \frac{\hat{\sigma}_{\mathrm{post}}}{\sqrt{N_{\mathrm{eff}}}}$.

<!--en:c9233858-->
::: {.slide title="Vérifier la convergence MCMC sur la loi a posteriori logistique"}

<!--en:961ad551-->
[Diagnostics et tracés de trajectoires en pratique]{.kicker}

<!--en:8723366f-->
- **Mélange sain :** version scindée $\widehat{R} \le 1.002$, et les $4$ chaînes s'entrelacent étroitement sur le tracé de trajectoire.

<!--en:b8e5d5fc-->
- **Incertitude bien calibrée :** avec $\rho_1 \approx 0.80$, $\kappa \approx 10$ ($N_{\mathrm{eff}} \approx 4{,}000$ sur $40{,}000$ pas), et la moyenne MCMC tombe à $\sim 1\ \mathrm{MCSE}$ de la moyenne exacte sur grille.

<!--en:d8b5a917-->
::: {.slide title="La bonne échelle de proposition et le guidage par le gradient"}

<!--en:42d26c77-->
[Compromis sur la taille du pas]{.kicker}

<!--en:e1137f85-->
Pourquoi le seul taux d'acceptation ne certifie-t-il jamais la convergence ? Relancer les $4$ chaînes aux échelles de proposition extrêmes $s = 0.05$ et $s = 10$ met en évidence les deux modes de défaillance :

<!--en:048c27f1-->
- **Pas minuscules ($s = 0.05$, acceptation $97\%$) :** presque chaque pas est accepté, mais la marche aléatoire diffuse si lentement que $\widehat{R} > 1.04$ et que $40{,}000$ pas ne livrent que $\sim 40$ tirages effectifs.

<!--en:0070a280-->
- **Pas démesurés ($s = 10$, acceptation $2\%$) :** les propositions sautent presque toujours dans les queues de faible densité et sont rejetées, laissant la chaîne figée au même état pendant des dizaines de pas.

<!--en:90fa679c-->
- **Passage en grande dimension et dynamique de Langevin :** l'algorithme de Metropolis à marche aléatoire impose une variance de proposition en $O(1/d)$ (visant $23.4\%$ d'acceptation), tandis que les **propositions de Langevin** $\boldsymbol{\theta}' = \boldsymbol{\theta} + \frac{\epsilon^2}{2}\mathbf{C}\nabla\log\widetilde{p}(\boldsymbol{\theta}) + \epsilon\mathbf{C}^{1/2}\boldsymbol{\xi}$ exploitent la dérive du gradient pour remonter délibérément vers les régions denses.

<!--en:23b839cc-->
::: {.slide title="Inférence variationnelle : intégrer par l'optimisation"}

<!--en:166a35ac-->
[Méthode 4 : maximisation paramétrique de l'ELBO]{.kicker}

<!--en:540c1792-->
Au lieu de tirer des échantillons corrélés, l'**inférence variationnelle (VI)** postule une famille maniable de densités $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$ et optimise $\boldsymbol{\psi}$ pour minimiser la divergence KL vers la distribution a posteriori. En traitant $\boldsymbol{\theta}$ comme la variable latente dans l'identité de l'ELBO de §{sec_mdl-latent-em-elbo}, on obtient :

<!--en:ff6de8bc-->
- **L'évidence inconnue s'élimine :** comme $\log p(\mathcal{D})$ ne dépend pas de $\boldsymbol{\psi}$, tout gain de $1$ nat sur l'ELBO calculable $\mathcal{L}(\boldsymbol{\psi})$ réduit $D_{\mathrm{KL}}(q_{\boldsymbol{\psi}} \,\|\, p(\cdot \mid \mathcal{D}))$ de $1$ nat.

<!--en:6652d74c-->
- **Gradients par reparamétrisation :** écrire $\boldsymbol{\theta} = \mathbf{m} + \mathbf{s} \odot \boldsymbol{\epsilon}$ avec $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ fait passer $\boldsymbol{\psi} = (\mathbf{m}, \log\mathbf{s})$ à l'intérieur de $\log \widetilde{p}$, fournissant des gradients stochastiques sans biais et de faible variance $\nabla_{\mathbf{m}}\mathcal{L} = \mathbb{E}[\nabla_{\boldsymbol{\theta}}\log \widetilde{p}]$ et $\nabla_{\log\mathbf{s}}\mathcal{L} = \mathbb{E}[\nabla_{\boldsymbol{\theta}}\log \widetilde{p} \odot \mathbf{s} \odot \boldsymbol{\epsilon}] + \mathbf{1}$.

<!--en:f9404cd1-->
::: {.slide title="Divergence KL inverse face à la divergence KL directe"}

<!--en:5ee82e8f-->
[Asymétrie de la divergence KL]{.kicker}

<!--en:e3ada351-->
- **KL inverse ($D_{\mathrm{KL}}(q \,\|\, p) = \int q \log\frac{q}{p}$, utilisée en VI) :** diverge vers $+\infty$ partout où $p(\boldsymbol{\theta} \mid \mathcal{D}) \approx 0$ et $q(\boldsymbol{\theta}) > 0$. Cette pénalité d'évitement des zones de masse nulle force $q$ à se concentrer sur un unique mode et à sous-estimer la largeur du support.

<!--en:3615bacf-->
- **KL directe ($D_{\mathrm{KL}}(p \,\|\, q) = \int p \log\frac{p}{q}$) :** diverge partout où $p > 0$ et $q \approx 0$. Cette pénalité de recouvrement de masse oblige $q$ à s'étendre sur tous les modes (plaçant son pic dans une vallée vide) et requiert des espérances sous la loi intraitable $p$.

<!--en:038c5e34-->
::: {.slide title="Pourquoi l'inférence variationnelle à champ moyen sous-estime l'incertitude"}

<!--en:577f4f42-->
[Variance conditionnelle face à la variance marginale]{.kicker}

<!--en:7cecf3a6-->
- **Théorème du champ moyen sur une gaussienne corrélée :** lorsque $p = \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Lambda}^{-1})$ a pour matrice de précision $\boldsymbol{\Lambda}$ et pour corrélation $\rho$, minimiser $D_{\mathrm{KL}}(q \,\|\, p)$ parmi les gaussiennes factorisées $q = \mathcal{N}(\mathbf{m}, \operatorname{diag}(\mathbf{s}^2))$ donne $\mathbf{m} = \boldsymbol{\mu}$ et :
  $$s_j^2 = \frac{1}{\Lambda_{jj}} = \sigma_j^2(1 - \rho^2)$$

<!--en:28f54ae1-->
- **Largeur de coupe face à largeur de projection :** comme une ellipse alignée sur les axes ne peut pas s'incliner, la divergence KL inverse contracte chaque $s_j$ d'un facteur $\sqrt{1 - \rho^2}$ ($0.51\times$ pour $\rho = -0.86$) afin d'éviter les coins de faible densité :

<!--en:69546134-->
::: {.slide title="Comparer les approximations sur la marginale de la pente"}

<!--en:ffafbd96-->
[Synthèse côte à côte]{.kicker}

<!--en:28a3740b-->
- **Metropolis (histogramme) :** restitue fidèlement la marginale exacte sur grille, y compris son asymétrie vers la droite et sa véritable largeur.

<!--en:2cfd0af2-->
- **Laplace (orange) :** centrée sur le mode MAP ($1.12$) à gauche de la moyenne a posteriori ($1.24$), et trop étroite de $4\%$.

<!--en:6c1b5082-->
- **VI à champ moyen (vert) :** capture fidèlement la moyenne a posteriori ($1.22$), mais se contracte à la moitié de la vraie largeur marginale ($s_1 = 0.25$ contre $0.48$) et suppose $\rho = 0$.

<!--en:d2a43501-->
::: {.slide title="Vérification des acquis : calcul bayésien"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:1359b166-->
1. **Autocorrélation et taille d'échantillon effective :** une chaîne MCMC de $N = 19{,}000$ pas après chauffe se comporte comme un processus AR(1) d'autocorrélation de décalage 1 égale à $\phi = 0.90$. Quel est son temps d'autocorrélation intégré $\kappa$, et combien de tirages indépendants la chaîne vaut-elle ?

<!--en:d6f28c6e-->
2. **Diagnostiquer un taux d'acceptation de $97\%$ :** pourquoi une marche aléatoire de Metropolis affichant un taux d'acceptation de $97\%$ échoue-t-elle presque certainement à explorer la distribution a posteriori, et quel diagnostic révèle cet échec ?

<!--en:b5c9e527-->
3. **Contraction de variance en champ moyen :** une distribution a posteriori gaussienne $2\text{D}$ possède des écarts-types marginaux $(\sigma_1, \sigma_2) = (2.0, 1.0)$ et une corrélation $\rho = -0.80$. Vers quels écarts-types $(s_1, s_2)$ l'inférence variationnelle à champ moyen converge-t-elle ?

<!--en:557b98b6-->
**Réponses :**

<!--en:5fc2f7e8-->
1. $\kappa = \frac{1 + \phi}{1 - \phi} = \frac{1.90}{0.10} = 19$, d'où $N_{\mathrm{eff}} = \frac{19{,}000}{19} = 1{,}000$ tirages indépendants (ce qui réduit les erreurs types de Monte-Carlo d'un facteur $\sqrt{1000} \approx 31.6$, et non $\sqrt{19000} \approx 137.8$).

<!--en:c947eb0e-->
2. Un taux d'acceptation de $97\%$ signifie que le pas de proposition est minuscule ($s \ll 1$), de sorte que la chaîne progresse à peine par diffusion ; un **indicateur scindé $\widehat{R} \gg 1.01$** et un **$N_{\mathrm{eff}}$** dérisoire révèlent aussitôt la lenteur du mélange.

<!--en:14803730-->
3. D'après $s_j = \sigma_j\sqrt{1 - \rho^2}$ avec $\sqrt{1 - (-0.80)^2} = \sqrt{0.36} = 0.60$, la VI à champ moyen converge vers $(s_1, s_2) = (1.20, 0.60)$, sous-estimant l'incertitude marginale de $40\%$.

<!--en:9e36a305-->
::: {.slide title="Résumé : méthodes de calcul bayésien"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:bbc2f3a5-->
| Méthode | Représentation a posteriori | Élimination de $p(\mathcal{D})$ | Diagnostic principal | Mode de défaillance caractéristique |

<!--en:4222d812-->
| **Approximation de Laplace** | $\mathcal{N}(\boldsymbol{\theta}_{\mathrm{MAP}}, \mathbf{H}^{-1})$ au mode | Constante additive $\log p(\mathcal{D})$ nulle dans $\nabla, \nabla^2$ | Comparaison à des échantillons MCMC | Manque l'asymétrie, les queues lourdes, les bords, la multimodalité |

<!--en:bb29db69-->
| **Échantillonnage par rejet** | Tirages exacts indépendants | N'apparaît que dans le taux d'acceptation $p(\mathcal{D})/M$ | Taux d'acceptation empirique | Taux en $n^{-d/2}$ ; exige une borne globale $M$ |

<!--en:ca3ca017-->
| **Échantillonnage préférentiel** | Tirages pondérés $(\boldsymbol{\theta}_s, \bar{w}_s)$ | S'élimine dans le rapport auto-normalisé $\frac{\sum w_s h_s}{\sum w_s}$ | ESS des poids $1/\sum \bar{w}_s^2$ et poids maximal | Variance infinie des poids si $q$ a des queues plus légères que $p$ |

<!--en:3f9cbf21-->
| **Metropolis-Hastings** | États corrélés d'une chaîne de Markov | S'élimine dans le rapport d'acceptation $\frac{\widetilde{p}(\boldsymbol{\theta}')}{\widetilde{p}(\boldsymbol{\theta})}$ | Indicateur scindé $\widehat{R} < 1.01$, ESS $cN/\kappa$, MCSE | Mélange lent en grande dimension $d$ ; piégé dans un seul mode |

<!--en:11f74953-->
| **Inférence variationnelle** | Famille paramétrique optimisée $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$ | Décale l'ELBO $\mathcal{L}(\boldsymbol{\psi})$ d'une constante fixe | Comparaison à MCMC ou log-vraisemblance externe | KL inverse concentrée sur un mode ; le champ moyen réduit l'écart-type d'un facteur $\sqrt{1-\rho^2}$ |
