<!--en:7cc9ced7-->
# Évaluation des classifieurs

<!--en:121a3d5c-->
Notre modèle de régression softmax sur Fashion-MNIST classe correctement environ $83\%$ des images de validation. Une exactitude plus élevée est-elle toujours synonyme d'un meilleur classifieur ? Uniquement lorsque toutes les classes revêtent la même importance et que chaque type d'erreur entraîne exactement le même coût. En conditions réelles de déploiement, trois situations courantes rompent cette symétrie :

<!--en:7a43f517-->
1. **Déséquilibre des classes :** lorsque la classe positive d'intérêt est rare (disons que $1\%$ des patients sont atteints d'une maladie ou que $0.1\%$ des transactions sont frauduleuses), un classifieur inutile qui prédit systématiquement la classe majoritaire affiche $99\%$ ou $99.9\%$ d'exactitude sans détecter le moindre cas positif.

<!--en:d8351fee-->
2. **Coûts d'erreur asymétriques :** passer à côté d'une pathologie engageant le pronostic vital (un faux négatif) est infiniment plus coûteux que de prescrire un examen complémentaire (un faux positif).

<!--en:a8597bfb-->
3. **Décisions fondées sur les probabilités :** les règles de décision en aval agissent directement sur les probabilités numériques prédites $\hat{\mathbf{y}}$, qui ne sont dignes de confiance que si le classifieur est *calibré*.

<!--en:14a27c94-->
Dans cette section, nous développons les métriques et outils de diagnostic adaptés à ces trois enjeux : la *précision* et le *rappel*, les *seuils de décision sensibles aux coûts*, les *diagrammes de fiabilité* et l'*erreur de calibration espérée* (ECE), ainsi que le *calibrage par température* (temperature scaling) a posteriori.

<!--en:a1da9ee3-->
## Les limites de l'exactitude

<!--en:417aa5c5-->
### Déséquilibre des classes

<!--en:2bd57e26-->
Supposons que nous dépistions $100{,}000$ personnes pour une maladie dont la prévalence est de $1\%$ ($1{,}000$ malades et $99{,}000$ personnes saines). Une règle triviale qui ignore tous les résultats d'analyse et prédit systématiquement *sain* atteint une exactitude de $99\%$ sans repérer un seul patient malade. Comparons-la maintenant à un véritable test de dépistage qui détecte $90\%$ des patients malades tout en déclenchant à tort une alerte chez $5\%$ des personnes saines :

<!--en:a1277acc-->
| | malade (positif) | sain (négatif) |

<!--en:604bf2a8-->
| **prédit malade** | $900$ (TP) | $4{,}950$ (FP) |

<!--en:1ec73e35-->
| **prédit sain** | $100$ (FN) | $94{,}050$ (TN) |

<!--en:5177f649-->
Dans cette matrice de confusion binaire $2 \times 2$, les quatre cases correspondent aux *vrais positifs* ($\textrm{TP} = 900$), aux *faux positifs* ($\textrm{FP} = 4{,}950$), aux *faux négatifs* ($\textrm{FN} = 100$) et aux *vrais négatifs* ($\textrm{TN} = 94{,}050$). La somme de la diagonale donne une exactitude de $94{,}950 / 100{,}000 = 95\%$, si bien que l'exactitude brute classe l'inutile règle « toujours sain » ($99\%$) devant un test capable de sauver des vies ($95\%$).

<!--en:e532ec36-->
Afin d'évaluer spécifiquement les performances sur la classe positive, nous associons deux rapports : le *rappel* (ou *sensibilité* / *taux de vrais positifs*), fraction des vrais cas positifs détectés, et la *précision* (ou *valeur prédictive positive*), fraction des alertes positives qui sont effectivement positives :

<!--en:7295cc2f-->
La lecture verticale de la première colonne donne $\textrm{recall} = 900 / 1{,}000 = 0.90$ (contre $0$ pour « toujours sain »). La lecture horizontale de la première ligne donne $\textrm{precision} = 900 / 5{,}850 \approx 0.15$ : seules $15\%$ des personnes signalées sont réellement malades, car les $5\%$ de fausses alertes issues de l'immense majorité saine ($4{,}950$) surpassent en nombre les $900$ vrais positifs (c'est l'effet du théorème de Bayes étudié dans la :numref:`subsec_probability_hiv_app`). Dans un dépistage clinique en deux étapes, un rappel de $90\%$ associé à une précision de $15\%$ est idéal : le premier test peu coûteux repère presque tous les malades et n'oriente vers un examen de confirmation définitif que les $5{,}850$ patients signalés.

<!--en:6e6fd21c-->
Maintenons fixes le rappel intrinsèque de notre test ($0.90$) et son taux de fausses alertes ($0.05$) tout en faisant varier la prévalence de la maladie parmi $\{0.1\%, 1\%, 10\%, 50\%\}$ :

<!--en:d197867b-->
Observez ce qui varie et ce qui demeure constant : le rappel et le taux de fausses alertes sont des propriétés du *seul classifieur*, tandis que la précision dépend fortement de la *prévalence dans la population*.

<!--en:95def482-->
### Coûts asymétriques

<!--en:ba3b1ab3-->
Supposons que manquer un patient malade coûte $\kappa_{\textrm{FN}} = 100$ tandis qu'une fausse alerte coûte $\kappa_{\textrm{FP}} = 1$ (et qu'une décision exacte coûte $0$). Pondérée par ces pénalités, la règle « toujours sain » engendre un coût espéré de $100 \times 1{,}000 / 100{,}000 = 1.00$ par personne, alors que notre test de dépistage ne coûte que $(100 \times 100 + 1 \times 4{,}950) / 100{,}000 \approx 0.15$ par personne, soit près de sept fois moins.

<!--en:fb21cc52-->
Plus généralement, si un classifieur estime la probabilité $p = P(\textrm{sick} \mid \mathbf{x})$ pour un individu, prédire *sain* présente un coût espéré $p\,\kappa_{\textrm{FN}}$ et prédire *malade* un coût espéré $(1 - p)\,\kappa_{\textrm{FP}}$. Prédire *malade* minimise le coût espéré dès que

<!--en:4be2540d-->
Des coûts égaux ($\kappa_{\textrm{FN}} = \kappa_{\textrm{FP}}$) redonnent le seuil familier $1/2$ (classification par argmax). Avec $\kappa_{\textrm{FN}} = 100$ et $\kappa_{\textrm{FP}} = 1$, en revanche, le seuil optimal s'abaisse à $1/101 \approx 0.01$ : un risque prédit de seulement $2\%$ suffit à justifier le signalement du patient. Abaisser le seuil accroît le rappel au détriment de la précision (lorsque les coûts ne sont pas précisés, les praticiens résument souvent ce compromis par la moyenne harmonique de la précision et du rappel, le *score F1* $= 2\,\textrm{precision}\cdot\textrm{recall}/(\textrm{precision} + \textrm{recall})$, ou balaient l'ensemble des seuils au moyen des courbes ROC et précision-rappel ; voir les exercices :exref:`ex_classification-roc-curves` et :exref:`ex_classification-auc-ranking-probability`).

<!--en:fc7e81a1-->
## Calibration

<!--en:0901b61b-->
### Diagrammes de fiabilité

<!--en:9a6aa76c-->
Les règles de décision sensibles aux coûts telles que l':eqref:`eq_cost-threshold` agissent directement sur la valeur numérique de $p$, ce qui suppose que le classifieur soit *calibré* : parmi tous les exemples auxquels le classifieur attribue un niveau de confiance $\hat{p} \approx 0.80$, environ $80\%$ doivent effectivement être bien classés.

<!--en:7637c572-->
Dans un problème à $q$ classes, nous vérifions la calibration de la classe dominante en relevant pour chaque prédiction de validation sa *confiance* $\hat{p}^{(i)} = \max_j \hat{y}^{(i)}_j$ et son indicateur d'exactitude $c^{(i)} = \mathbf{1}(\operatorname{argmax}_j \hat{y}^{(i)}_j = y^{(i)})$, en répartissant les exemples en intervalles de confiance $[0, 0.1), [0.1, 0.2), \ldots, [0.9, 1.0]$, puis en comparant la confiance moyenne $\bar{p}_b$ de chaque intervalle à son exactitude empirique $a_b$. Tracer $a_b$ en fonction de $\bar{p}_b$ produit un *diagramme de fiabilité* (sur lequel un modèle parfaitement calibré suit la diagonale $a_b = \bar{p}_b$), et la moyenne de leurs écarts pondérée par la taille des intervalles définit l'*erreur de calibration espérée* (ECE) :

<!--en:f2496eb4-->
Entraînons notre modèle concis `SoftmaxRegression` sur Fashion-MNIST, recueillons ses logits de validation `O` et les étiquettes `y`, puis calculons ses statistiques de fiabilité par intervalle, son ECE et son diagramme de fiabilité :

<!--en:360c46ef-->
Pour calculer le niveau de confiance de chaque prédiction, nous appliquons en NumPy le softmax numériquement stabilisé (:numref:`sec_softmax_scratch`) aux logits et retenons la probabilité maximale de chaque ligne.

<!--en:0fa013f2-->
Ensuite, `reliability(conf, correct, num_bins=10)` regroupe les prédictions de validation en dix intervalles de confiance de largeur égale grâce à `np.bincount`, renvoyant les effectifs par intervalle `n`, les confiances moyennes `mean_conf`, les exactitudes empiriques `acc` ainsi que l'erreur pondérée `ece` :

<!--en:8dd1aa37-->
En filtrant sur les intervalles suffisamment garnis comptant au moins $100$ prédictions (`used = n >= 100`) afin que le bruit des petits échantillons ne déforme pas la courbe, nous traçons `acc[used]` en fonction de `mean_conf[used]` aux côtés de la diagonale idéale $y = x$ :

<!--en:568a4892-->
Sur l'ensemble des intervalles bien peuplés ($n_b \geq 100$), l'exactitude empirique suit la confiance moyenne à moins de huit points de pourcentage près, se plaçant légèrement *au-dessus* de la diagonale (confiance moyenne $\sim 81\%$ contre exactitude $\sim 83\%$, soit une ECE inférieure à $0.03$). Contrairement aux réseaux profonds surparamétrés, qui deviennent fréquemment fortement surconfiants, la régression softmax peu profonde sur Fashion-MNIST est déjà bien calibrée (légèrement sous-confiante).

<!--en:3b6a1d9b-->
### Calibrage par température

<!--en:5d23e99b-->
Lorsqu'un diagramme de fiabilité met en évidence un défaut de calibration, le *calibrage par température* :cite:`Guo.Pleiss.Sun.Weinberger.2017` offre un correctif a posteriori à un seul paramètre : maintenir figés les poids entraînés, diviser les logits par une température scalaire $T > 0$ (:numref:`sec_softmax`) et ajuster $T$ de manière à minimiser l'entropie croisée sur une partition de validation mise de côté. Comme diviser par $T > 0$ préserve l'ordre des logits, le calibrage par température ne modifie jamais la moindre prédiction de classe ni l'exactitude ; il ne fait que redimensionner la confiance ($T > 1$ tempère la surconfiance ; $T < 1$ accentue une confiance trop prudente). Ajustons $T$ sur la première moitié de notre jeu de validation Fashion-MNIST et vérifions l'ECE sur la seconde moitié :

<!--en:1fafa900-->
En cohérence avec notre courbe de fiabilité légèrement sous-confiante, la température ajustée s'établit juste en dessous de $1$ ($T \approx 0.9$), laissant pratiquement inchangée une ECE déjà très faible.

<!--en:30ac03ff-->
## Résumé

<!--en:ac2f57c3-->
L'exactitude brute ne constitue un critère de performance satisfaisant que lorsque les classes sont équilibrées et que toutes les erreurs ont le même coût. Lorsque les exemples positifs sont rares, les vrais négatifs dominent l'exactitude globale ; nous décomposons donc la détection des positifs en *rappel* ($\textrm{TP}/(\textrm{TP}+\textrm{FN})$, propriété intrinsèque du classifieur) et *précision* ($\textrm{TP}/(\textrm{TP}+\textrm{FP})$, qui varie avec la prévalence dans la population conformément au théorème de Bayes). Lorsque les faux négatifs et les faux positifs entraînent des coûts distincts $\kappa_{\textrm{FN}}$ et $\kappa_{\textrm{FP}}$, le coût espéré est minimisé en prédisant la classe positive dès que $p > \kappa_{\textrm{FP}}/(\kappa_{\textrm{FP}} + \kappa_{\textrm{FN}})$, règle qui suppose que les probabilités prédites soient calibrées. Les diagrammes de fiabilité et l'erreur de calibration espérée contrôlent cette adéquation, et l'ajustement a posteriori d'une unique température $T > 0$ sur des données mises de côté recalibre la confiance sans modifier l'exactitude.

<!--en:2294243a-->
## Exercices

<!--en:54de36c7-->
1. **Décisions optimales et option de rejet.** Dans un problème multiclasse, soit $\kappa_{ij}$ le coût associé à la prédiction de la classe $i$ lorsque la vraie classe est $j$, et soit $p(j \mid x)$ la probabilité de la classe $j$ sachant l'entrée $x$.
    1. Exprimez le coût espéré de la prédiction $i$ en fonction des coûts et de $p(j \mid x)$, puis énoncez la règle sélectionnant la classe optimale $i$. Vérifiez qu'elle se réduit à l':eqref:`eq_cost-threshold` dans le cas de deux classes.
    1. Supposons qu'une prédiction exacte coûte $0$, qu'une prédiction erronée coûte $\lambda_s$ et que le classifieur soit autorisé à *s'abstenir* au lieu de trancher, moyennant un coût fixe $\lambda_r < \lambda_s$. Établissez le seuil sur la probabilité de la classe la plus probable au-dessus duquel trancher l'emporte sur l'abstention.
    1. En diagnostic médical, solliciter l'avis d'un spécialiste est peu coûteux comparé à une erreur de diagnostic, disons $\lambda_r/\lambda_s = 0.05$. Calculez le seuil et indiquez la décision que doit prendre le classifieur pour une prédiction dont la confiance est de $0.9$. Décrivez ensuite une situation dans laquelle communiquer la distribution complète $p(y \mid x)$ est plus utile au médecin que de trancher ou de s'abstenir.

    *Adapté de Kevin Murphy, [Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/book1.html), exercice 5.1.*

<!--en:172e14ac-->
1. **Perte pondérée par classe.** Dans l'exemple de dépistage de la :numref:`subsec_beyond-accuracy`, manquer un patient malade coûte bien plus cher qu'une fausse alerte. Attribuez à chaque classe $j$ un poids $w_j > 0$ et entraînez $f$ sur la perte moyenne pondérée par classe

   $$\frac{1}{n} \sum_{i=1}^n w_{y^{(i)}}\, l\big(f(\mathbf{x}^{(i)}), y^{(i)}\big),$$

   où $l$ désigne la perte d'entropie croisée et $y^{(i)}$ la classe de l'exemple $i$, de sorte que chaque exemple de la classe $j$ compte $w_j$ fois.
    1. Supposons les exemples d'entraînement tirés selon la probabilité a priori de classe $p(y)$ et les densités conditionnelles aux classes $p(\mathbf{x} \mid y)$. Montrez que la perte espérée pondérée par classe est proportionnelle à la perte espérée non pondérée sous la distribution conservant les mêmes lois conditionnelles aux classes et une probabilité a priori proportionnelle à $w_y\, p(y)$. Nommez la modification des données d'entraînement, plutôt que de la perte, qui produit le même effet.
    1. Fixez une entrée $\mathbf{x}$ de probabilités de classes $p(j \mid \mathbf{x})$, et supposez que le modèle puisse produire n'importe quelle distribution $\hat{\mathbf{y}}$. Montrez que la perte pondérée espérée
       $$-\sum_j w_j\, p(j \mid \mathbf{x}) \log \hat{y}_j$$
       est minimisée pour $\hat{y}_j \propto w_j\, p(j \mid \mathbf{x})$.
    1. Pour les deux classes sain et malade, déterminez le seuil sur $p(\textrm{sick} \mid \mathbf{x})$ au-dessus duquel le $\arg\max$ de ce $\hat{\mathbf{y}}$ prédit malade, et choisissez les poids de façon que ce seuil coïncide avec celui de l':eqref:`eq_cost-threshold`. Expliquez pourquoi choisir $w_\textrm{sick} > w_\textrm{healthy}$ augmente le rappel, et quel effet cela produit sur le nombre de faux positifs.

<!--en:eacb1094-->
1. **Calibration et utilité.** Un problème à dix classes compte le même nombre d'exemples dans chaque classe.
    1. Un classifieur ignore son entrée et prédit la probabilité $0.1$ pour chaque classe, en départageant les ex aequo au hasard. Montrez qu'il est calibré et calculez son exactitude.
    1. Un second classifieur se trompe dans 5 % des cas seulement (exact sur 95 % des exemples) et annonce systématiquement une confiance égale à $1$. Tracez son diagramme de fiabilité et calculez son erreur de calibration espérée.
    1. Expliquez pourquoi la calibration et l'exactitude mesurent deux propriétés distinctes, et pourquoi aucune des deux ne peut remplacer l'autre lorsqu'une décision utilise le seuil de l':eqref:`eq_cost-threshold`.

<!--en:c44b4167-->
1. [code] **Courbes ROC.** Un classifieur binaire produisant un score $s \in (0, 1)$ pour la classe positive peut être seuillé en tout $\tau \in [0, 1]$, et non uniquement en $\frac{1}{2}$ : prédire positif dès que $s > \tau$. La courbe *caractéristique de fonctionnement du récepteur* (ROC) trace le taux de vrais positifs (rappel) en fonction du taux de faux positifs $\textrm{FP}/(\textrm{FP}+\textrm{TN})$ lorsque $\tau$ décroît de $1$ à $0$. Simulez $1000$ exemples positifs et $1000$ exemples négatifs munis des scores $s = \sigma(z)$, où $\sigma(z) = 1/(1 + \exp(-z))$ est la sigmoïde, $z \sim \mathcal{N}(\mu, 1)$ pour les positifs et $z \sim \mathcal{N}(0, 1)$ pour les négatifs.
    1. Calculez et tracez la courbe ROC pour $\mu \in \{0, 1, 2\}$, et précisez à quels points du graphique correspondent les bornes $\tau = 1$ et $\tau = 0$.
    1. Montrez qu'un classifieur dont les scores sont indépendants des étiquettes décrit en espérance la diagonale.
    1. Pour $\mu = 2$, tracez la *courbe précision-rappel* (précision en fonction du rappel lorsque $\tau$ varie), une première fois avec autant de positifs que de négatifs et une seconde fois lorsque les positifs ne représentent que 1 % des exemples (conservez 1000 négatifs et tirez 10 positifs, ou repondérez). Expliquez pourquoi la courbe ROC ne dépend pas de la prévalence tandis que la courbe précision-rappel s'effondre, et laquelle des deux décrit le mieux le test de dépistage étudié dans cette section.
   :exlabel:`ex_classification-roc-curves`

<!--en:12f1181f-->
1. [code] **L'AUC comme probabilité de classement.** ● Cet exercice reprend les courbes ROC et les scores simulés de l'exercice :exref:`ex_classification-roc-curves`.
    1. Montrez que, lorsqu'aucun couple de scores n'est ex aequo, l'aire sous la courbe ROC est égale à la probabilité qu'un exemple positif choisi au hasard reçoive un score supérieur à celui d'un exemple négatif choisi au hasard, ce qui en fait un résumé de la qualité de classement indépendant du seuil.
    1. Calculez analytiquement cette probabilité pour les scores simulés et comparez-la à l'aire obtenue par la méthode des trapèzes sous chacune des courbes.
    1. Appliquez la courbe ROC et l'AUC à la régression softmax entraînée sur les images de validation de deux classes $a$ et $b$, en prenant $a$ comme classe positive et le score $s = \sigma(o_a - o_b)$, sigmoïde de la différence des deux logits : basket face à sandale, puis chemise face à t-shirt. Comparez l'ordre des deux AUC avec les coefficients de la matrice de confusion $\mathbf{C}$ de la :numref:`sec_softmax_scratch` pour ces mêmes paires, et expliquez pourquoi les deux diagnostics ne concordent pas nécessairement.
   :exlabel:`ex_classification-auc-ranking-probability`

<!--en:a409f106-->
1. [code] **Calibrage par température.** Le cours ajuste $T$ sur la première moitié des images de validation.
    1. Tracez les diagrammes de fiabilité sur la seconde moitié avant et après calibrage, et vérifiez que l'exactitude ne change pas.
    1. Ajustez plutôt $T$ sur les images d'entraînement et comparez la valeur obtenue au $T$ du cours. Expliquez pourquoi cet ajustement doit impérativement s'effectuer sur des données n'ayant pas servi à entraîner le modèle.
    1. Calculez l'erreur de calibration espérée du modèle non recalibré avec 5, 10 et 20 intervalles. Dans quelle mesure cette valeur dépend-elle du découpage en intervalles ?

<!--en:9e600c28-->
[Discussions](https://d2l.discourse.group/t/6808)

<!--en:a3a9a641-->
[Discussions](https://d2l.discourse.group/t/6809)

<!--en:b6d8a399-->
[Discussions](https://d2l.discourse.group/t/6810)

<!--en:9edc49e3-->
[Discussions](https://d2l.discourse.group/t/17981)

<!--en:e439b3a5-->
Évaluation des classifieurs : précision, rappel, coûts et calibration<br>**déséquilibre des classes · rappel et précision · effet de prévalence de Bayes · seuils sensibles aux coûts · diagrammes de fiabilité · ECE · calibrage par température**

<!--en:c21a7ab4-->
::: {.slide title="Quand une meilleure exactitude trahit un pire classifieur"}

<!--en:62a3c34a-->
[Les limites de l'exactitude brute]{.kicker}

<!--en:2dc8e637-->
Le classifieur Fashion-MNIST a atteint $\sim 83\%$ d'exactitude sur $10$ classes équilibrées où chaque erreur a le même coût. Trois situations rompent cette symétrie :

<!--en:7f2be955-->
- **Fort déséquilibre des classes :** sous une prévalence de maladie de $1\%$, prédire systématiquement *sain* obtient $99\%$ d'exactitude tout en détectant **zéro** cas positif.

<!--en:b5c7af0a-->
- **Coûts d'erreur asymétriques :** manquer une maladie ($\mathrm{FN}$) coûte infiniment plus cher que de prescrire un test de confirmation ($\mathrm{FP}$).

<!--en:f5adff1c-->
- **Décisions guidées par les probabilités :** les règles à seuil agissent directement sur $\hat{p} = P(y \mid \mathbf{x})$, exigeant que les confiances prédites correspondent à l'exactitude empirique (bonne *calibration*).

<!--en:66b01190-->
::: {.slide title="La matrice de confusion binaire sous déséquilibre des classes"}

<!--en:4b57af78-->
[Banc d'essai avec prévalence de 1 %]{.kicker}

<!--en:38dd4b89-->
Dépistage de $100{,}000$ personnes à $1\%$ de prévalence ($1{,}000$ malades, $99{,}000$ sains) avec un test détectant $90\%$ des malades ($\mathrm{TP}=900, \mathrm{FN}=100$) et signalant à tort $5\%$ des personnes saines ($\mathrm{FP}=4{,}950, \mathrm{TN}=94{,}050$) :

<!--en:90f3dd51-->
- **Le paradoxe de l'exactitude :** sommer la diagonale donne $(900 + 94{,}050) / 100{,}000 = 94.95\%$ d'exactitude ; l'exactitude brute place donc la règle inutile *« toujours sain »* ($99.0\%$) devant un test qui repère $90\%$ des malades.

<!--en:2a0dba2f-->
- **Pourquoi l'exactitude échoue :** les vrais négatifs ($\mathrm{TN} = 94{,}050$) submergent le dénominateur tandis que les $1{,}000$ malades pèsent au plus $1\%$.

<!--en:8780283e-->
::: {.slide title="Isoler la détection des positifs : rappel et précision"}

<!--en:c641e01c-->
[Rapports par colonne et par ligne]{.kicker}

<!--en:5c68dd5e-->
Pour évaluer la détection des positifs sans être noyé par $\mathrm{TN}$, on associe deux rapports complémentaires :

<!--en:7da917ce-->
- **Rappel ($900/1{,}000 = 0.90$) :** proportion des vrais malades détectés (contre $0.00$ pour *« toujours sain »*).

<!--en:67d72881-->
- **Précision ($900/5{,}850 \approx 0.154$) :** proportion des alertes positives réellement malades, n'envoyant que $5.85\%$ de la population vers un examen de confirmation.

<!--en:af5f1a62-->
::: {.slide title="Comment la précision évolue avec la prévalence dans la population"}

<!--en:333579bb-->
[Le théorème de Bayes dans l'évaluation des classifieurs]{.kicker}

<!--en:7f7cf0ff-->
En maintenant constants le rappel intrinsèque ($0.90$) et le taux de fausses alertes ($\mathrm{FPR} = 0.05$) tout en faisant varier la prévalence $\pi = P(\text{sick})$ :

<!--en:59c56994-->
::: {.slide title="La précision dépend de la prévalence par la règle de Bayes"}

<!--en:333579bb-2-->
[Le théorème de Bayes dans l'évaluation des classifieurs]{.kicker}

<!--en:0450a6a6-->
- **Propriété intrinsèque face à dépendance à la prévalence :** le rappel et le $\mathrm{FPR}$ n'appartiennent qu'au *seul classifieur*, tandis que la précision
  $$P(\text{sick} \mid \text{flagged}) = \frac{\text{recall}\cdot\pi}{\text{recall}\cdot\pi + \mathrm{FPR}\cdot(1-\pi)}$$
  varie avec la prévalence $\pi$ dans la population selon la règle de Bayes.

<!--en:85831bb4-->
::: {.slide title="Coûts d'erreur asymétriques et risque espéré"}

<!--en:cb88d5b6-->
[Évaluation sensible aux coûts]{.kicker}

<!--en:3a866b7c-->
Lorsque les faux négatifs et les faux positifs entraînent des pénalités inégales $\kappa_{\mathrm{FN}}$ et $\kappa_{\mathrm{FP}}$, on évalue les classifieurs selon le **coût espéré par personne** :

<!--en:35b887c3-->
- **Comparaison numérique ($\kappa_{\mathrm{FN}} = 100,\; \kappa_{\mathrm{FP}} = 1$) :**
  - *« Toujours sain »* ($\mathrm{FN} = 1{,}000,\; \mathrm{FP} = 0$) : coûte $1.00$ par personne.
  - *Test de dépistage* ($\mathrm{FN} = 100,\; \mathrm{FP} = 4{,}950$) : coûte $0.1495$ par personne, soit un **coût $6.7\times$ moindre** malgré $4$ points d'exactitude en moins.

<!--en:8e1b91e4-->
::: {.slide title="Établir le seuil de décision optimal au sens de Bayes"}

<!--en:076d49bb-->
[Des probabilités aux décisions optimales]{.kicker}

<!--en:bbbca929-->
Étant donné une probabilité calibrée $p = P(\text{sick} \mid \mathbf{x})$, prédire *sain* coûte $p\,\kappa_{\mathrm{FN}}$ en espérance tandis que prédire *malade* coûte $(1 - p)\,\kappa_{\mathrm{FP}}$ :

<!--en:ea54bb2a-->
- **Coûts égaux ($\kappa_{\mathrm{FN}} = \kappa_{\mathrm{FP}}$) :** redonne le seuil standard $\tau^* = 1/2$ ($\operatorname{argmax}$).

<!--en:49482fe1-->
- **Rapport de coûts de 100 pour 1 :** abaisse le seuil à $\tau^* = 1/101 \approx 0.01$, de sorte qu'un risque prédit de seulement $2\%$ justifie une alerte.

<!--en:43f709e7-->
::: {.slide title="Compromis liés au seuil : précision, rappel, F1 et ROC"}

<!--en:c13417d3-->
[Balayage du seuil de décision]{.kicker}

<!--en:e9f2b293-->
Faire varier le seuil de décision $\tau \in [0, 1]$ arbitre directement entre rappel, précision et fausses alertes :

<!--en:591bc0a4-->
- **Abaisser $\tau$ ($\tau \downarrow$) :** **augmente le rappel** de façon monotone ($\mathrm{TP} \uparrow$) tout en **réduisant la précision** ($\mathrm{FP} \uparrow$).

<!--en:73bcfe64-->
- **Score F1 :** moyenne harmonique $\mathrm{F1} = \frac{2\,\mathrm{precision}\cdot\mathrm{recall}}{\mathrm{precision} + \mathrm{recall}}$, qui reste faible dès que la précision ou le rappel est faible.

<!--en:1f622393-->
- **Courbes indépendantes du seuil :** **ROC** ($\mathrm{TPR}$ en fonction de $\mathrm{FPR}$, $\mathrm{AUC}$ invariante à la prévalence) et **précision-rappel** (nettement plus informative sous un déséquilibre de $1\%$).

<!--en:2c5195d4-->
::: {.slide title="Que signifie pour un classifieur d'être calibré ?"}

<!--en:6537ad3b-->
[Des estimations de probabilité fiables]{.kicker}

<!--en:a4dd37e4-->
Pour un classifieur à $q$ classes, la **confiance** et l'**exactitude** de chaque prédiction se définissent par :

<!--en:a9c4539b-->
- **Calibration de la classe dominante :** parmi les exemples pour lesquels le modèle annonce une confiance $\hat{p} \approx \alpha$, l'exactitude empirique vérifie $P(c = 1 \mid \hat{p} = \alpha) = \alpha$.

<!--en:35cce9da-->
- **Orthogonalité à l'exactitude :** prédire la loi uniforme $(0.1, \ldots, 0.1)$ sur $10$ classes équilibrées est parfaitement calibré ($10\%$ d'exactitude pour une confiance de $0.10$) mais dépourvu d'information.

<!--en:727e01a7-->
::: {.slide title="Intervalles de fiabilité et erreur de calibration espérée (ECE)"}

<!--en:75da51a1-->
[Quantifier le défaut de calibration]{.kicker}

<!--en:562bb15b-->
Découper $[0, 1]$ en $B = 10$ intervalles de confiance $I_b = [\frac{b-1}{B}, \frac{b}{B})$ et comparer la confiance moyenne $\bar{p}_b$ de chaque intervalle à son exactitude empirique $a_b$ :

<!--en:5d769cde-->
- **Intervalles bas vides :** par le principe des tiroirs, $\max_j \hat{y}_j \ge 1/10$, de sorte que l'intervalle $[0, 0.1)$ a toujours un effectif $n_1 = 0$.

<!--en:7c3b4d31-->
::: {.slide title="Calculer les intervalles de fiabilité et l'ECE"}

<!--en:75da51a1-2-->
[Quantifier le défaut de calibration]{.kicker}

<!--en:ab55c32d-->
::: {.slide title="Auditer la calibration de la régression softmax"}

<!--en:9383ef3c-->
[Tableau de fiabilité par intervalle sur Fashion-MNIST]{.kicker}

<!--en:59705f61-->
Calcul de `reliability(conf, correct)` sur les $10{,}000$ prédictions de validation de Fashion-MNIST :

<!--en:2eea5ac8-->
::: {.slide title="Lire le tableau de fiabilité par intervalle"}

<!--en:9383ef3c-2-->
[Tableau de fiabilité par intervalle sur Fashion-MNIST]{.kicker}

<!--en:b33beed6-->
- **Interprétation des effectifs par intervalle :** sur les intervalles $[0.4, 0.5)$ à $[0.9, 1.0]$ (environ $97\%$ des prédictions), l'exactitude empirique coïncide avec la confiance moyenne à environ $6$ points de pourcentage près, donnant une $\mathrm{ECE} < 0.03$ globale.

<!--en:13df292b-->
::: {.slide title="Visualiser le diagramme de fiabilité"}

<!--en:3ba326c5-->
[Surconfiance face à sous-confiance]{.kicker}

<!--en:3dfc2f94-->
- **Diagramme de fiabilité :** trace $a_b$ en fonction de $\bar{p}_b$ pour tous les intervalles tels que $n_b \ge 100$.

<!--en:6b4db8e0-->
- **Diagonale de référence ($a_b = \bar{p}_b$) :** un classifieur parfaitement calibré repose sur la diagonale en pointillés.

<!--en:2a0712af-->
- **Au-dessus ou au-dessous de la diagonale :** des points *au-dessus* de la diagonale signalent un modèle **sous-confiant** ($a_b > \bar{p}_b$) ; des points *au-dessous* signalent un modèle **surconfiant** ($a_b < \bar{p}_b$).

<!--en:817f3cb1-->
- **Réseaux peu profonds face aux réseaux profonds :** le modèle linéaire se situe légèrement au-dessus de la diagonale (confiance $\approx 81\%$ contre exactitude $\approx 83\%$) ; les réseaux profonds s'incurvent typiquement nettement en dessous ($T > 1$ requis).

<!--en:ed540d09-->
::: {.slide title="Recalibrage a posteriori par température"}

<!--en:e1319a8c-->
[Correctif convexe de calibration à un paramètre]{.kicker}

<!--en:7caab417-->
Le **calibrage par température** (Guo et al., 2017) fige les poids entraînés et ajuste un unique scalaire $T > 0$ sur une partition de validation mise de côté afin de minimiser la log-vraisemblance négative de validation de $\mathrm{softmax}(\mathbf{o} / T)$.

<!--en:98a62738-->
- **Pourquoi des données mises de côté et aucune perte d'exactitude :** ajuster $T$ en validation reflète les marges de généralisation et, comme $T > 0$ conserve le classement des logits, chaque prédiction de classe et l'exactitude globale restent **inchangées à 100 %**.

<!--en:8c3d38a9-->
::: {.slide title="Ajuster la température sur des données mises de côté"}

<!--en:e1319a8c-2-->
[Correctif convexe de calibration à un paramètre]{.kicker}

<!--en:65f6cbbe-->
::: {.slide title="Vérification des acquis : précision en dépistage, option de rejet et ECE"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:fa8481cd-->
Résoudre ces trois problèmes de diagnostic et de prise de décision :

<!--en:d6457292-->
1. **Test de dépistage plus sélectif :** dans l'exemple de maladie à $1\%$ de prévalence ($1{,}000$ malades, $99{,}000$ sains), un test amélioré conserve un rappel de $90\%$ ($\mathrm{TP} = 900$) tout en ramenant les fausses alertes chez les personnes saines de $5\%$ à $1\%$. Quelles sont ses nouvelles valeurs d'exactitude et de précision, et son exactitude dépasse-t-elle *« toujours sain »* ($99.0\%$) ?

<!--en:6d0eab8e-->
2. **Abstention / renvoi vers un spécialiste (exercice 1) :** soit un coût de $0$ pour un diagnostic exact, de $\lambda_s = 100$ pour une erreur de diagnostic et de $\lambda_r = 5$ pour l'orientation d'un cas incertain vers un spécialiste humain. Au-dessus de quelle confiance maximale $\hat{p}$ le classifieur automatisé doit-il prononcer un diagnostic au lieu de s'abstenir ?

<!--en:917f4e5b-->
3. **Changement de température :** si l'on divise tous les logits du modèle Fashion-MNIST légèrement sous-confiant par $T = 2$, qu'advient-il de son exactitude en validation et de son ECE ?

<!--en:3ce78fc4-->
**Réponses :** **(1)** $\mathrm{FP} = 0.01 \times 99{,}000 = 990$ et $\mathrm{TN} = 98{,}010$, d'où une exactitude de $(900 + 98{,}010)/100{,}000 = 98.91\%$ (toujours sous $99.0\%$) tandis que la précision bondit de $15.4\%$ à $900 / (900 + 990) \approx 47.6\%$. **(2)** Le coût d'erreur espéré d'une prédiction vaut $(1 - \hat{p})\lambda_s$ ; trancher l'emporte sur l'abstention dès que $(1 - \hat{p})\lambda_s < \lambda_r$ $\iff$ $\hat{p} > 1 - \lambda_r/\lambda_s = 1 - 5/100 = 0.95$. **(3)** L'exactitude est inchangée (l'ordre des logits est préservé), tandis que $T = 2$ rabaisse davantage les confiances vers $0.10$, aggravant la sous-confiance et augmentant l'ECE.

<!--en:7ea8b25c-->
::: {.slide title="Résumé : métriques, décisions et calibration"}

<!--en:27de615d-->
[Résumé de la section]{.kicker}

<!--en:ff2d443b-->
| Diagnostic / Outil | Définition mathématique | Problème résolu |

<!--en:542b9593-->
| **Rappel (sensibilité / TPR)** | $\mathrm{TP} / (\mathrm{TP} + \mathrm{FN}) = P(\hat{y}=1 \mid y=1)$ | Proportion des vrais positifs détectés ; invariant à la prévalence |

<!--en:049239ba-->
| **Précision (VPP)** | $\mathrm{TP} / (\mathrm{TP} + \mathrm{FP}) = P(y=1 \mid \hat{y}=1)$ | Proportion des alertes positives fondées ; varie avec la prévalence selon Bayes |

<!--en:50b503c3-->
| **Seuil de coût de Bayes** | Prédire positif ssi $p > \frac{\kappa_{\mathrm{FP}}}{\kappa_{\mathrm{FP}} + \kappa_{\mathrm{FN}}}$ | Minimise le coût asymétrique espéré ($\kappa_{\mathrm{FN}}=100, \kappa_{\mathrm{FP}}=1$ $\implies$ $\tau^* = 1/101$) |

<!--en:4a4c17d5-->
| **Diagramme de fiabilité et ECE** | $\mathrm{ECE} = \sum_{b=1}^B \frac{n_b}{n}\big|a_b - \bar{p}_b\big|$ | Vérifie si la confiance prédite $\bar{p}_b$ correspond à l'exactitude empirique $a_b$ |

<!--en:5abb9706-->
| **Calibrage par température** | $\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o}/T),\; T^* = \operatorname{argmin}_T \mathrm{NLL}_{\mathrm{val}}(T)$ | Recalibrage convexe 1D a posteriori sur données mises de côté ; préserve l'exactitude |
