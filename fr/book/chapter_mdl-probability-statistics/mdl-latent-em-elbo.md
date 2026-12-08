<!--en:99d95690-->
# Variables latentes, algorithme EM et ELBO

<!--en:de44f430-->
Toutes les vraisemblances rencontrées à la :numref:`sec_mdl-maximum_likelihood` s'écrivaient comme un produit net de facteurs, à raison d'un par observation, de sorte que le passage au logarithme les transformait en une somme dérivable terme à terme. Cette commodité reposait sur une hypothèse implicite : observer tout ce que le modèle engendre.

<!--en:86822ac4-->
En pratique, il nous manque souvent une pièce essentielle des données. Imaginez que nous recueillions $500$ mesures issues de deux populations distinctes, $300$ de la première et $200$ de la seconde, avant de découvrir que personne n'a noté de quelle population provenait chaque mesure. Si ces étiquettes avaient été conservées, ajuster le modèle tiendrait en une ligne par population : une proportion de mélange, une moyenne et une variance. En leur absence, la probabilité de chaque mesure devient une somme sur les deux populations dont elle a pu provenir. Malheureusement, le logarithme d'une somme ne se sépare pas ; tous les paramètres se retrouvent enchevêtrés dans chaque terme, et annuler le gradient conduit à des équations dépourvues de solution analytique. Le même obstacle surgit chaque fois qu'un modèle explique les observations par une structure cachée : le groupe d'un client, le thème d'un document ou le code aléatoire qu'un générateur transforme en image. De telles grandeurs non observées sont appelées *variables latentes*.

<!--en:55750c2b-->
L'idée centrale de cette section est simple et d'une efficacité remarquable : deviner ce que nous ne voyons pas au moyen de probabilités plutôt que d'étiquettes rigides, puis ajuster le modèle comme si ces estimations souples étaient de vraies données. Ce qui fait fonctionner cette idée, c'est que notre estimation n'a même pas besoin d'être exacte. Pour *n'importe quelle* loi de probabilité servant d'estimation, l'objectif simple qui en découle se situe au-dessous de la vraie log-vraisemblance, et il la touche précisément lorsque cette estimation coïncide avec la distribution a posteriori sur les étiquettes cachées. Cette borne inférieure est le résultat clé à retenir. L'algorithme espérance-maximisation la gravit directement, tandis que l'inférence variationnelle et les autoencodeurs variationnels la gravissent de manière approchée chaque fois que la distribution a posteriori exacte est hors de portée.

<!--en:ba5cfc29-->
Nous allons développer cette unique idée d'un bout à l'autre : en posant d'abord les modèles de mélange, en établissant ensuite la borne inférieure et en mesurant son écart, puis en exécutant l'algorithme obtenu sur nos $500$ points, une première fois depuis un point de départ où il retrouve les deux populations et une seconde fois depuis une initialisation symétrique où il reste piégé.

<!--en:7861a543-->
## Modèles de mélange

<!--en:430bb585-->
Traduisons cette énigme des étiquettes manquantes en symboles. Un modèle probabiliste comportant une variable latente $z$ spécifie une loi conjointe sur les grandeurs cachée et observée,

<!--en:0ea4afaa-->
dont nous n'observons que $x$. Pour calculer la vraisemblance de ce que nous avons effectivement observé, nous devons sommer sur toutes les valeurs possibles de la variable cachée (ou intégrer par rapport à elle lorsque $z$ est continue), ce qui donne la vraisemblance *marginale* :

<!--en:5bae3ffe-->
Autrement dit, la probabilité que le modèle attribue à $x$ additionne toutes les façons dont le modèle a pu engendrer $x$, à raison d'un terme par valeur de la variable cachée.

<!--en:394f126e-->
L'exemple canonique est le **modèle de mélange gaussien** (GMM). Ici, la variable latente $z \in \{1,\ldots,K\}$ sélectionne la composante $k$ avec la probabilité de mélange $\pi_k$, puis l'observation est tirée selon la loi gaussienne de cette composante, $x \mid z{=}k \sim \mathcal{N}(\mu_k, \sigma_k^2)$. En réunissant les $n$ observations, la log-vraisemblance négative (NLL) s'écrit

<!--en:53ef384b-->
Toute la difficulté vient de la somme logée *à l'intérieur* du logarithme. Le logarithme s'arrête au mélange et n'atteint jamais les densités gaussiennes individuelles, où il aurait autrement annulé l'exponentielle pour ne laisser qu'une simple forme quadratique. Comparons cela au problème à *données complètes* : si un oracle nous remettait chaque étiquette $z_i$, la vraisemblance se séparerait proprement par composante et le maximum de vraisemblance se ramènerait à des estimateurs que nous connaissons déjà. Chaque poids de mélange $\pi_k$ serait simplement la proportion de points appartenant à la composante $k$, tout comme l'estimateur du biais d'une pièce $\hat\theta = n_H/n$ de la :numref:`sec_mdl-maximum_likelihood`, tandis que $\mu_k$ et $\sigma_k^2$ seraient la moyenne empirique et la variance empirique ordinaires de ces points. Puisque le problème n'est difficile que lorsque les étiquettes manquent, une stratégie naturelle s'impose : estimer les étiquettes manquantes sous forme de probabilités, puis résoudre le problème facile à données complètes.

<!--en:b828adc4-->
À quoi ressemble une telle estimation probabiliste pour un point isolé ? Considérons une observation en $x = 0.5$ sous deux composantes de poids égaux, $\mathcal{N}(-1, 1)$ et $\mathcal{N}(1, 1)$. Leurs densités en $x = 0.5$ sont proportionnelles à $e^{-(1.5)^2/2} = e^{-1.125}$ et à $e^{-(0.5)^2/2} = e^{-0.125}$, si bien que la formule de Bayes attribue à la composante de gauche la probabilité a posteriori

<!--en:8a5b272b-->
Plutôt que d'imposer un choix tranché, la formule de Bayes répartit le point à raison de $27\%$ contre $73\%$ entre les deux composantes. Déplacez l'observation loin vers la droite, disons en $x = 3$, et la probabilité a posteriori affirme à $99.8\%$ qu'elle appartient à la composante de droite ; placez-la au point milieu $x = 0$, et le partage est exactement de $50\%$–$50\%$. Cette affectation souple est catégorique là où les données sont nettes et demeure judicieusement indécise là où les composantes se chevauchent (:numref:`fig_mdl-prob-soft-resp`).

<!--en:2570b233-->
![Affectation souple vue comme rapport des hauteurs de densité, pour deux composantes équipondérées $\mathcal{N}(-1,1)$ et $\mathcal{N}(1,1)$. (a) En $x=0.5$, les densités ont pour hauteurs $h_1$ et $h_2$, et la composante de gauche reçoit la part $r_1=h_1/(h_1+h_2)=0.27$. (b) Les deux probabilités a posteriori $r_1(x)$ et $r_2(x)$ : partage égal en $x=0$, $0.27$ contre $0.73$ en $x=0.5$, et $0.998$ pour la composante de droite en $x=3$.](../img/mdl-prob-soft-resp.svg)

<!--en:fad3c258-->
## La borne inférieure de l'évidence

<!--en:8d71fdf4-->
Pour transformer cette stratégie intuitive en un algorithme assorti d'une garantie mathématique, nous construisons un minorant de la log-vraisemblance dans lequel le logarithme repasse à l'intérieur de la somme. Soit $q(z)$ *n'importe quelle* distribution de probabilité sur la variable latente, représentant notre estimation souple. Multiplions et divisons par $q(z)$ à l'intérieur de la vraisemblance marginale, puis appliquons l'inégalité de Jensen : comme le logarithme est concave, $\log \mathbb{E}[\cdot] \ge \mathbb{E}[\log(\cdot)]$ (:numref:`subsec_mdl-jensen`). Il vient

<!--en:15a82d7d-->
Ici, les sommes portent sur tous les $z$ tels que $q(z) > 0$. S'il arrive que $q$ attribue une probabilité nulle à un $z$ où la loi conjointe est strictement positive, la première égalité devient simplement $\ge$, de sorte que la borne reste valable. Remarquez que la loi marginale $p(x\mid\boldsymbol{\theta})$ joue pour la variable latente $z$ le même rôle que l'évidence $P(X)$ (le dénominateur de la formule de Bayes à la :numref:`subsec_mdl-map`) pour les paramètres du modèle : c'est la probabilité des données observées une fois sommé tout ce qui n'est pas observé. C'est pourquoi on l'appelle également l'*évidence*, et le membre de droite $\mathcal{L}(q, \boldsymbol{\theta})$ est appelé la **borne inférieure de l'évidence** (**ELBO**). Séparer le logarithme du quotient décompose l'ELBO en deux termes limpides :

<!--en:b7a8d92b-->
Le premier terme est l'espérance de la log-vraisemblance à *données complètes*, c'est-à-dire notre objectif élémentaire moyenné selon l'estimation souple $q$. Le second terme est l'entropie de cette estimation, qui ne dépend nullement de $\boldsymbol{\theta}$. Mieux encore, nous pouvons mesurer exactement l'écart entre l'ELBO et la vraie log-vraisemblance : c'est une divergence KL, et tant l'algorithme EM que l'inférence variationnelle reposent sur cette unique identité.

<!--en:6d599390-->
**Proposition (l'écart de l'ELBO est une divergence KL).** *Pour tout $\boldsymbol{\theta}$ et toute distribution $q$ ne plaçant aucune masse hors du support de la distribution a posteriori $p(z\mid x,\boldsymbol{\theta})$,*

<!--en:1b8e7035-->
*Par suite, $\mathcal{L}(q,\boldsymbol{\theta}) \le \log p(x\mid\boldsymbol{\theta})$, avec égalité si et seulement si $q$ est égale à la distribution a posteriori $p(z\mid x,\boldsymbol{\theta})$.*

<!--en:d52523c1-->
**Démonstration.** Injectons directement la formule de Bayes, $p(z\mid x,\boldsymbol{\theta}) = p(x,z\mid\boldsymbol{\theta})/p(x\mid\boldsymbol{\theta})$, dans la définition de la divergence KL :

<!--en:42c05bfb-->
où $\log p(x\mid\boldsymbol{\theta})$ sort immédiatement de l'espérance puisqu'il ne dépend pas de $z$. Un simple réarrangement livre l':eqref:`eq_mdl-elbo-gap`. D'après l'inégalité de Gibbs (:numref:`subsec_mdl-max-entropy-derivation`), la divergence KL est toujours positive ou nulle et s'annule si et seulement si ses deux arguments coïncident. $\blacksquare$

<!--en:f9d09604-->
Vérifions cette identité sur l'exemple concret $x = 0.5$ de la sous-section précédente. La vraie log-évidence y vaut $\log p(x) = -1.42$. Si nous utilisons l'estimation indécise $q = (\tfrac{1}{2}, \tfrac{1}{2})$, l'ELBO vaut $-1.54$, et les $0.12$ nat manquants correspondent exactement à la divergence KL entre $(\tfrac{1}{2}, \tfrac{1}{2})$ et la distribution a posteriori $(0.27, 0.73)$. Autrement dit, l'écart entre la borne et la log-évidence provient exclusivement du désaccord entre notre estimation et la vraie distribution a posteriori, et de rien d'autre. La :numref:`fig_mdl-prob-elbo` montre comment se comporte cette borne inférieure lorsque $\boldsymbol{\theta}$ varie.

<!--en:2d31f30c-->
![L'évidence et sa borne inférieure. Pour une distribution $q$ fixée, l'ELBO $\mathcal{L}(q,\theta)$ reste sous l'évidence $\log p(x\mid\theta)$ en tout $\theta$, et l'écart vertical entre les deux courbes est la divergence KL de $q$ par rapport à la distribution a posteriori $p(z\mid x,\theta)$. Dans l'algorithme EM, l'étape E choisit pour $q$ la distribution a posteriori à l'itéré courant $\theta^{(t)}$, annulant l'écart de sorte que la borne touche l'évidence en ce point ; l'étape M gravit ensuite la borne jusqu'à son sommet $\theta^{(t+1)}$. Comme la borne touche l'évidence en $\theta^{(t)}$ sans jamais la dépasser, l'évidence en $\theta^{(t+1)}$ est nécessairement supérieure ou égale à celle en $\theta^{(t)}$.](../img/mdl-prob-elbo.svg)

<!--en:c259d428-->
## L'algorithme espérance-maximisation

<!--en:896b4d10-->
L'identité de l'ELBO transforme notre problème d'optimisation délicat en une **montée par coordonnées** sur $\mathcal{L}(q, \boldsymbol{\theta})$ : maximiser par rapport à l'un des arguments en maintenant l'autre fixe, échanger les rôles et recommencer. Étant donné un jeu de données $X = \{x_1,\ldots,x_n\}$ composé d'observations indépendantes, la borne s'applique séparément à chaque observation et se somme sur l'ensemble du jeu de données, à raison d'une distribution auxiliaire $q_i$ par point. L'algorithme **espérance-maximisation** (EM) alterne entre ces deux coordonnées :cite:`Dempster.Laird.Rubin.1977` :

<!--en:787bd987-->
* **Étape E.** Maintenir $\boldsymbol{\theta}^{(t)}$ fixe et maximiser par rapport aux distributions $q_i$. D'après la condition d'égalité de l':eqref:`eq_mdl-elbo-gap`, le choix optimal pour chaque point est sa distribution a posteriori exacte, $q_i^{(t)}(z) = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$. Ce choix annule tous les écarts de KL et rend la borne *exacte* aux paramètres courants : $\sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t)}) = \log P(X\mid\boldsymbol{\theta}^{(t)})$.

<!--en:00938340-->
* **Étape M.** Maintenir les distributions $q_i^{(t)}$ fixes et maximiser par rapport aux paramètres $\boldsymbol{\theta}$ :

  $$
  \boldsymbol{\theta}^{(t+1)} = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}} \sum_i \mathbb{E}_{q_i^{(t)}}\big[\log p(x_i, z\mid\boldsymbol{\theta})\big],
  $$

  où les termes d'entropie $H(q_i^{(t)})$ disparaissent puisqu'ils ne dépendent pas de $\boldsymbol{\theta}$. Nous retrouvons l'objectif élémentaire à données complètes, où des probabilités souples tiennent lieu des étiquettes manquantes de l'oracle.

<!--en:090700c3-->
Pourquoi pouvons-nous faire confiance à cette procédure alternée ? Parce que la géométrie de la :numref:`fig_mdl-prob-elbo` garantit que chaque pas améliore (ou, au pire, conserve) la vraie log-vraisemblance.

<!--en:8be9f0e1-->
**Proposition (l'algorithme EM ne diminue jamais la vraisemblance).** *Toute itération de l'algorithme EM vérifie $\log P(X\mid\boldsymbol{\theta}^{(t+1)}) \ge \log P(X\mid\boldsymbol{\theta}^{(t)})$.*

<!--en:84ab2315-->
**Démonstration.** Enchaînons trois relations immédiates :

<!--en:2c65b5d8-->
La première inégalité est la borne de l'ELBO de l':eqref:`eq_mdl-elbo` évaluée aux nouveaux paramètres, la deuxième résulte du fait que l'étape M maximise la borne par rapport à $\boldsymbol{\theta}$, et la dernière égalité traduit l'exactitude assurée par l'étape E. $\blacksquare$

<!--en:96bcb481-->
Pour notre modèle de mélange gaussien, les deux étapes admettent une expression analytique. L'étape E calcule les **responsabilités**, c'est-à-dire les probabilités a posteriori que le point $i$ ait été engendré par la composante $k$, exactement comme nous l'avons fait à la main en $x = 0.5$ :

<!--en:b89ce092-->
L'étape M réajuste ensuite chaque composante par comptage et moyennage pondérés par les responsabilités. En notant $n_k = \sum_i r_{ik}$ l'effectif effectif des points attribués à la composante $k$, nous obtenons

<!--en:5823e2ee-->
Remarquez comme ces formules sont familières : ce sont les estimateurs ordinaires à données complètes (proportion de mélange, moyenne empirique et variance empirique), simplement assouplis. Au lieu d'accorder un vote exclusif à une seule composante, chaque point de données répartit son vote entre les composantes au prorata de ses responsabilités. D'ailleurs, si nous imposons à toutes les composantes de partager une même variance fixe $\sigma^2$ et faisons tendre $\sigma^2 \to 0$, les responsabilités se raidissent en affectations $0/1$ à la moyenne la plus proche, et l'algorithme EM se réduit directement à l'algorithme des K-moyennes.

<!--en:49ccbd05-->
L'algorithme complet tient en une douzaine de lignes de code. Engendrons $300$ points issus de $\mathcal{N}(-2, 0.8^2)$ et $200$ points issus de $\mathcal{N}(1.5, 0.6^2)$, puis écrivons une courte fonction `em` pour un mélange unidimensionnel de $K$ gaussiennes qui enregistre la log-vraisemblance à chaque pas ainsi que les paramètres finaux ajustés.

<!--en:5829deca-->
Notre proposition garantit que la log-vraisemblance ne diminuera jamais, mais elle ne dit rien de la vitesse à laquelle progresse EM. Testons-le à partir d'une estimation initiale assez médiocre – deux composantes de variance unité fortement superposées centrées en $\pm 0.5$ –, exécutons $30$ itérations et examinons les six premières valeurs de log-vraisemblance à côté de la valeur finale.

<!--en:65eaf735-->
La log-vraisemblance progresse d'environ $400$ nats, passant des environs de $-1{,}280$ aux environs de $-860$ (ces deux chiffres varient de quelques dizaines de nats selon l'échantillon aléatoire). Fait remarquable, la quasi-totalité du gain survient immédiatement : après seulement six pas, la log-vraisemblance se situe déjà à environ un nat de sa valeur finale, et les poids, moyennes et écarts-types retrouvés tombent à moins de $0.2$ environ des vrais paramètres générateurs $(0.6, 0.4)$, $(-2, 1.5)$ et $(0.8, 0.6)$.

<!--en:1e99e125-->
Malgré cette convergence nette, l'algorithme EM comporte quatre limites qu'il importe de connaître. La première est bénigne : permuter les étiquettes des $K$ composantes engendre $K!$ copies identiques de chaque maximum. Cette *permutation des étiquettes* est exactement la même non-identifiabilité que l'on rencontre en permutant les unités cachées d'un réseau de neurones, et elle ne rend aucune solution moins bonne qu'une autre.

<!--en:6b398a63-->
La deuxième limite est plus lourde de conséquences : EM s'arrête au premier point stationnaire rencontré, qu'il s'agisse ou non d'un maximum global. Une initialisation symétrique l'illustre de façon frappante. Avant d'exécuter la cellule suivante, prenez un instant pour prédire ce que fera EM si les deux composantes démarrent exactement avec la même moyenne et le même écart-type.

<!--en:9f455298-->
Les deux composantes ne se séparent jamais. Comme elles démarrent à l'identique, elles reçoivent des responsabilités identiques sur chaque point de données, de sorte que l'étape M les maintient verrouillées l'une sur l'autre. EM se fige sur l'ajustement par une unique gaussienne – simplement la moyenne et l'écart-type globaux de l'ensemble du jeu de données –, plus de $100$ nats en dessous de la solution à deux groupes. Tout point fixe d'EM est un point stationnaire de la vraisemblance, mais pas nécessairement un maximum ; c'est pourquoi, en pratique, on relance EM depuis plusieurs initialisations aléatoires. L'initialisation aléatoire brise exactement cette même symétrie entre les unités cachées d'une couche de réseau de neurones (:numref:`sec_numerical_stability`) : des unités qui démarrent égales reçoivent des gradients égaux et demeurent égales à jamais.

<!--en:9f7906c0-->
La troisième limite est une particularité des mélanges continus : la vraisemblance elle-même n'est pas bornée. Plaçons la seconde composante pile sur le premier point de données, $\mu_2 = x_1$, avec le poids $\pi_2 = 1/n$ et l'écart-type $\epsilon$. Sa densité en $x_1$ vaut $\tfrac{1}{n}(2\pi)^{-1/2}\epsilon^{-1}$, tandis que la première composante continue de couvrir les $n - 1$ points restants, ce qui donne

<!--en:a851b98a-->
où la constante regroupe la contribution des $n - 1$ autres points. Lorsque $\epsilon \to 0$, la log-vraisemblance négative plonge vers $-\infty$ : la « solution » globale du maximum de vraisemblance n'est autre qu'un pic infiniment étroit perché sur un unique point de données (:numref:`fig_mdl-prob-gmm-spikes`). Imposer un plancher aux variances, ou placer une distribution a priori sur celles-ci, élimine ces pics dégénérés. Dès que l'ensemble des paramètres au moins aussi bons que le point de départ est compact, toute valeur d'adhérence d'EM est assurée d'être un point stationnaire du problème régularisé :cite:`Wu.1983`.

<!--en:3f1be359-->
![Le maximum dégénéré de la vraisemblance d'un mélange gaussien. La première composante (en bleu) couvre $n-1$ points de données. La seconde (en orange) est centrée sur le point restant, $\mu_2=x_1$, avec un écart-type $\sigma_2=\epsilon$. À mesure que $\epsilon$ diminue de $0.3$ à $0.1$ puis à $0.03$, sa densité en $x_1$ croît en $1/\epsilon$, et la vraisemblance croît avec elle sans borne.](../img/mdl-prob-gmm-spikes.svg)

<!--en:ec44357c-->
La quatrième limite est celle qui mène au-delà même d'EM. Notre démonstration de monotonie reposait sur l'injection de la distribution a posteriori *exacte* lors de l'étape E ; dès qu'il faut se contenter d'une étape E approchée, cette garantie disparaît. Un *autoencodeur variationnel* :cite:`Kingma.Welling.2014`, par exemple, conserve exactement le même objectif ELBO mais remplace la distribution a posteriori exacte par point par un réseau de neurones encodeur $q_{\boldsymbol{\phi}}(z\mid x)$ entraîné conjointement avec le décodeur, car un générateur profond non linéaire n'admet pas de distribution a posteriori analytique. Au lieu d'effectuer des pas d'EM exacts, il gravit l'ELBO par gradients stochastiques.

<!--en:8e333f01-->
Ici, la borne dépasse le cadre de l'algorithme qui l'a vue naître. Rien dans l'ELBO n'impose que la variable cachée $z$ soit une étiquette de groupe : si nous plaçons les paramètres mêmes du modèle à la place de $z$, la distribution a posteriori réclamée par l'étape E devient la distribution a posteriori sur les paramètres, c'est-à-dire l'objet précis qui nous manquait à la fin de la :numref:`sec_mdl-maximum_likelihood`. Cette distribution a posteriori est elle aussi rarement connue sous forme analytique ; la :numref:`sec_mdl-bayesian-computation` se tourne donc vers les méthodes pratiques permettant de l'approcher et d'échantillonner selon elle.

<!--en:30ac03ff-->
## Résumé

<!--en:eeae3131-->
Lorsqu'un modèle comporte des variables cachées, sa vraisemblance marginale enferme une somme à l'intérieur d'un logarithme, transformant ce qui aurait été un simple exercice de comptage et de prise de moyenne en un problème d'optimisation sans solution analytique. Introduire une distribution auxiliaire $q$ sur les variables cachées restaure l'objectif élémentaire à données complètes sous la forme d'un minorant : l'ELBO se situe sous la log-évidence d'une quantité exactement égale à la divergence KL entre $q$ et la vraie distribution a posteriori latente. L'algorithme EM alterne entre la fermeture de cet écart (l'étape E) et la maximisation de la borne obtenue par rapport aux paramètres (l'étape M). Bien que chaque itération soit assurée de ne jamais faire diminuer la vraisemblance, EM peut s'arrêter en des points stationnaires sous-optimaux, requiert un plancher de variance ou une loi a priori afin d'éviter des pics dégénérés dans les mélanges continus et a besoin d'une distribution a posteriori exacte pour conserver sa garantie de monotonie.

<!--en:2294243a-->
## Exercices

<!--en:567c5f51-->
1. [code] **Vitesse d'EM et information manquante.** ● Considérez le mélange $p(x\mid\pi)=\pi f_0(x)+(1-\pi)f_1(x)$ à composantes connues $f_0=\mathcal N(\cdot\,;0,1)$ et $f_1=\mathcal N(\cdot\,;\Delta,1)$, dans lequel seul le poids de mélange $\pi$ est inconnu.
    1. Montrez que l'algorithme EM met à jour ce poids selon $\pi^{(t+1)}=M(\pi^{(t)})$, avec $M(\pi)=\tfrac1n\sum_i r_i(\pi)$ et les responsabilités $r_i(\pi)=\pi f_0(x_i)/p(x_i\mid\pi)$.
    1. Au voisinage d'un point fixe $\hat\pi=M(\hat\pi)$, chaque itération multiplie approximativement l'erreur par $M'(\hat\pi)$. Définissez l'information observée $I_{\textrm{obs}}=-\frac{d^2}{d\pi^2}\sum_i\log p(x_i\mid\pi)$ évaluée en $\hat\pi$, ainsi que l'information à données complètes $I_{\textrm{com}}=n/(\hat\pi(1-\hat\pi))$ qu'apporteraient les étiquettes si elles étaient observées (comparer avec la :numref:`sec_mdl-maximum_likelihood`). Montrez que

       $$M'(\hat\pi)=1-\frac{I_{\textrm{obs}}}{I_{\textrm{com}}}.$$

       Exprimez les deux membres à l'aide des responsabilités et utilisez $\sum_i r_i(\hat\pi)=n\hat\pi$. :citet:`Dempster.Laird.Rubin.1977` démontrent la forme générale de ce résultat : la vitesse de convergence d'EM est gouvernée par la fraction d'information masquée par les variables latentes.
    1. Tirez $n=10{,}000$ points avec $\pi=0.3$ pour chaque $\Delta\in\{0.5,1,2,4\}$, exécutez EM depuis $\pi^{(0)}=0.5$ et comparez le rapport mesuré des erreurs successives à la prédiction de (b). En prenant $\hat\pi$ issu d'une longue exécution, combien d'itérations faut-il pour chaque valeur de $\Delta$ afin de ramener l'erreur sous $10^{-6}$ ?
    1. Qu'implique le rapport $I_{\textrm{obs}}/I_{\textrm{com}}$ pour l'erreur type de $\hat\pi$, par rapport à un jeu de données de même taille dont les étiquettes auraient été observées ?
   :exlabel:`ex_mdl-maximum-likelihood-em-missing-information`

<!--en:6e7f89ec-->
1. **La borne calculée à la main.** Reprenez l'unique observation $x=0.5$ et les deux composantes équipondérées $\mathcal N(-1,1)$ et $\mathcal N(1,1)$ du texte.
    1. Calculez $\log p(x)$, ainsi que l'ELBO de l':eqref:`eq_mdl-elbo` pour la loi uniforme $q=(\tfrac12,\tfrac12)$ et pour la distribution a posteriori $q=(0.27,0.73)$, afin de vérifier les valeurs indiquées dans le texte.
    1. Vérifiez l':eqref:`eq_mdl-elbo-gap` pour la loi uniforme en calculant directement la divergence KL.
    1. Une affectation rigide place toute la masse de $q$ sur la composante de droite. Calculez son ELBO et son écart. Un algorithme qui alterne des affectations rigides et des étapes M ne fait toujours jamais diminuer l'ELBO ; pourquoi sa log-vraisemblance n'est-elle plus assurée de croître ?
   :exlabel:`ex_mdl-latent-elbo-by-hand`

<!--en:141dc39e-->
1. **Les K-moyennes comme cas limite.** Supposons que les $K$ composantes d'un mélange gaussien aient des poids égaux et une unique variance fixe $\sigma^2$, de sorte que seules les moyennes sont ajustées.
    1. Écrivez les responsabilités $r_{ik}$ sous la forme d'un softmax de $-(x_i-\mu_k)^2/(2\sigma^2)$ sur $k$. Quelle grandeur joue le rôle de la température ? Montrez que, lorsque $\sigma^2\to0$, la responsabilité de la moyenne la plus proche tend vers $1$ dès que cette moyenne la plus proche est unique.
    1. Montrez que l'étape M de l':eqref:`eq_mdl-gmm-mstep` fixe alors chaque moyenne à la moyenne arithmétique des points qui lui sont affectés, et que l'enchaînement des deux étapes n'augmente jamais $\sum_i (x_i-\mu_{z_i})^2$, où $z_i$ désigne la composante attribuée au point $i$.
    1. Dans l'initialisation symétrique du texte, les deux moyennes partent du même point. Que fait l'algorithme des K-moyennes à partir d'un tel départ, et qu'est-ce que cela implique quant à la manière dont une implémentation doit départager les ex æquo ?
   :exlabel:`ex_mdl-latent-kmeans-limit`

<!--en:3bdcae96-->
[Discussions](https://d2l.discourse.group/t/36881)

<!--en:188cac3e-->
Modèles à variables latentes, algorithme EM et ELBO<br>**modèles de mélange · log-vraisemblance marginale · responsabilités souples · borne inférieure de l'évidence · montée par coordonnées · écueils**

<!--en:e2108015-->
::: {.slide title="500 points issus de deux populations, étiquettes perdues"}

<!--en:25d9aa8a-->
[Motivation et problème central]{.kicker}

<!--en:947d039a-->
- **Avec étiquettes observées (données complètes) :** ajuster $K$ populations gaussiennes se réduit aux proportions, moyennes et variances empiriques analytiques par groupe.

<!--en:c2a79c8f-->
- **Sans étiquettes (variables latentes) :** la probabilité de chaque observation somme sur les populations cachées, piégeant une somme à l'intérieur du logarithme de la vraisemblance.

<!--en:3063ee5a-->
- **Stratégie unificatrice :** remplacer les étiquettes manquantes par des probabilités a posteriori souples $q(z)$ et maximiser la **borne inférieure de l'évidence (ELBO)**.

<!--en:1a8aa33b-->
::: {.slide title="Vraisemblances conjointe et marginale avec variables latentes"}

<!--en:2eaee2f0-->
[Structure générative]{.kicker}

<!--en:0aea5f6e-->
- **Processus génératif ($z \to x$) :** tirer d'abord la cause cachée $z \sim p(z \mid \boldsymbol{\theta})$, puis engendrer l'observation $x \sim p(x \mid z, \boldsymbol{\theta})$.

<!--en:b1c517f4-->
- **Vraisemblance marginale (évidence) :** puisque seul $x$ est observé, $p(x \mid \boldsymbol{\theta})$ somme ou intègre sur tous les états latents possibles $z$.

<!--en:9a9fb89b-->
::: {.slide title="Oracle à données complètes face à la NLL du mélange observé"}

<!--en:34af3598-->
[Modèles de mélange gaussien]{.kicker}

<!--en:e7920b93-->
- **Oracle à données complètes ($z_i$ connu) :** le logarithme s'applique directement à $\mathcal{N}(x_i; \mu_{z_i}, \sigma_{z_i}^2)$, découplant le problème en $K$ formes quadratiques élémentaires.

<!--en:631cc901-->
- **Mélange observé ($z_i$ caché) :** la somme $\sum_{k=1}^K$ demeure *à l'intérieur* de $\log(\cdot)$, couplant les $3K$ paramètres à travers tous les points de données.

<!--en:3165b219-->
::: {.slide title="Affectations probabilistes souples via la formule de Bayes"}

<!--en:900d509d-->
[Responsabilités a posteriori]{.kicker}

<!--en:c9e33f82-->
- **Responsabilité fractionnaire :** sous $0.5\,\mathcal{N}(-1, 1) + 0.5\,\mathcal{N}(1, 1)$, la formule de Bayes répartit $x = 0.5$ de manière souple ($27\%$ à la composante $1$, $73\%$ à la composante $2$).

<!--en:1cb2d43c-->
- **Incertitude régulière :** les responsabilités se partagent à $50/50$ en $x = 0$ et se polarisent à $0.2\% / 99.8\%$ en $x = 3$.

<!--en:99d26885-->
::: {.slide title="Établir la borne inférieure de l'évidence (ELBO)"}

<!--en:19a1ff5f-->
[Inégalité de Jensen]{.kicker}

<!--en:2183e6e3-->
- **Faire passer $\log$ dans la somme :** pour *toute* distribution $q(z)$ sur les états latents, la concavité de $\log$ ($\log \mathbb{E}_q[Y] \ge \mathbb{E}_q[\log Y]$) fournit un minorant global.

<!--en:2c20e460-->
- **Log-densité conjointe maniable :** à l'intérieur de $\mathcal{L}(q, \boldsymbol{\theta})$, le logarithme agit directement sur le produit à données complètes $p(x, z \mid \boldsymbol{\theta})$.

<!--en:e76ab7cd-->
::: {.slide title="Anatomie de l'ELBO : énergie plus entropie"}

<!--en:dd6762a2-->
[Décomposition de la borne inférieure]{.kicker}

<!--en:e2820c9c-->
- **Espérance de la log-vraisemblance à données complètes ($\mathbb{E}_q[\log p(x, z \mid \boldsymbol{\theta})]$) :** l'objectif maniable de l'oracle pondéré par les probabilités souples $q(z)$.

<!--en:0c723a23-->
- **Terme d'entropie de Shannon ($H(q) = -\sum_z q(z)\log q(z)$) :** favorise les distributions étalées $q(z)$ et disparaît lors de l'optimisation par rapport à $\boldsymbol{\theta}$.

<!--en:53a4db3c-->
::: {.slide title="La décomposition fondamentale ELBO-KL"}

<!--en:521417a9-->
[Identité exacte de l'écart]{.kicker}

<!--en:ffc068f0-->
- **Identité exacte pour l'écart :** injecter $p(x, z \mid \boldsymbol{\theta}) = p(z \mid x, \boldsymbol{\theta})\,p(x \mid \boldsymbol{\theta})$ dans $\mathcal{L}(q, \boldsymbol{\theta})$ démontre :
  $$\log p(x \mid \boldsymbol{\theta}) = \mathcal{L}(q, \boldsymbol{\theta}) + D_{\mathrm{KL}}\bigl(q(z) \,\|\, p(z \mid x, \boldsymbol{\theta})\bigr)$$

<!--en:341d5d53-->
- **Positivité et exactitude :** puisque $D_{\mathrm{KL}} \ge 0$, on a partout $\mathcal{L}(q, \boldsymbol{\theta}) \le \log p(x \mid \boldsymbol{\theta})$, avec égalité ($\mathcal{L} = \log p$) si et seulement si $q(z) = p(z \mid x, \boldsymbol{\theta})$.

<!--en:2981fb5f-->
- **Tangence géométrique :** choisir pour $q$ la distribution a posteriori en $\boldsymbol{\theta}^{(t)}$ rend la courbe minorante tangente à la vraie courbe de log-vraisemblance en $\boldsymbol{\theta}^{(t)}$.

<!--en:6076c2e7-->
::: {.slide title="Exemple détaillé : mesurer l'écart de l'ELBO à la main"}

<!--en:32af94d5-->
[Vérification numérique en x = 0,5]{.kicker}

<!--en:056db6a5-->
- **Identité exacte en $x = 0.5$ ($\log p(x) = -1.42$) :** pour toute loi candidate $q(z)$, $\mathcal{L}(q) + D_{\mathrm{KL}}(q \,\|\, p(z \mid x)) = -1.42$ nats.

<!--en:fb7e4fa2-->
- **Distribution a posteriori exacte $q = (0.27, 0.73)$ :** atteint $\mathcal{L} = -1.42$ avec un écart de KL nul.

<!--en:9dc1a733-->
- **Pourquoi l'affectation rigide $(0, 1)$ perd plus du double de la loi uniforme $(0.5, 0.5)$ :** poser $q = (0, 1)$ renonce au bonus d'entropie ($H(q) = 0$), subissant un écart de KL de $0.31$ nat contre $0.12$ nat pour $(0.5, 0.5)$.

<!--en:47d3322a-->
::: {.slide title="Espérance-maximisation vue comme montée par coordonnées"}

<!--en:2c8c2152-->
[L'algorithme EM]{.kicker}

<!--en:d3c9beb3-->
- **Étape E (espérance) :** fixer $\boldsymbol{\theta}^{(t)}$ et poser chaque $q_i^{(t)}(z) = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$, annulant l'écart de KL de sorte que l'ELBO touche $\log P(X \mid \boldsymbol{\theta}^{(t)})$.

<!--en:568ce410-->
- **Étape M (maximisation) :** fixer les responsabilités $q_i^{(t)}$ et maximiser l'espérance de la log-vraisemblance à données complètes par rapport à $\boldsymbol{\theta}$ :
  $$\boldsymbol{\theta}^{(t+1)} = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}} \sum_{i=1}^n \mathbb{E}_{q_i^{(t)}(z)}\bigl[\log p(x_i, z \mid \boldsymbol{\theta})\bigr]$$

<!--en:e866e8ac-->
::: {.slide title="Théorème : l'algorithme EM améliore la vraisemblance de façon monotone"}

<!--en:bdad95e5-->
[Garantie de convergence]{.kicker}

<!--en:0e2652b2-->
Pourquoi un pas d'EM ne peut-il jamais faire diminuer la vraie log-vraisemblance des données observées $\log P(X \mid \boldsymbol{\theta})$ ? L'enchaînement de trois relations établit la monotonie en une ligne :

<!--en:18313e36-->
1. **Minorant global ($\ge$) :** l'ELBO minore $\log P(X \mid \boldsymbol{\theta})$ aux nouveaux paramètres $\boldsymbol{\theta}^{(t+1)}$ pour tout choix de $q_i^{(t)}$.

<!--en:ffae6963-->
2. **Optimisation de l'étape M ($\ge$) :** choisir $\boldsymbol{\theta}^{(t+1)}$ de manière à maximiser la borne garantit $\sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t+1)}) \ge \sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t)})$.

<!--en:8c05bab0-->
3. **Exactitude de l'étape E ($=$) :** comme $q_i^{(t)}$ a été fixée à la distribution a posteriori exacte en $\boldsymbol{\theta}^{(t)}$, l'écart de KL en $\boldsymbol{\theta}^{(t)}$ est nul.

<!--en:d015de11-->
**Pourquoi l'exactitude a posteriori compte :** si un algorithme remplace l'étape E par des affectations rigides en $0/1$, il continue de gravir l'ELBO de manière monotone, mais comme la troisième relation n'est plus une égalité, la vraie log-vraisemblance $\log P(X \mid \boldsymbol{\theta})$ n'est plus assurée de croître.

<!--en:b74b414b-->
::: {.slide title="Mises à jour analytiques d'EM pour les mélanges gaussiens"}

<!--en:2def85f6-->
[Comptage et moyennage pondérés]{.kicker}

<!--en:5df931b0-->
Appliquer les étapes E et M à un mélange gaussien à $K$ composantes livre de simples statistiques empiriques pondérées par les responsabilités :

<!--en:1bc5666c-->
- **Étape E (responsabilités a posteriori $r_{ik} = q_i(z=k)$) :**
  $$r_{ik} = \frac{\pi_k\,\mathcal{N}(x_i;\, \mu_k, \sigma_k^2)}{\sum_{j=1}^K \pi_j\,\mathcal{N}(x_i;\, \mu_j, \sigma_j^2)}$$

<!--en:5e80c9b4-->
- **Étape M (effectifs, moyennes et variances pondérés avec $n_k = \sum_{i=1}^n r_{ik}$) :**
  $$\pi_k \leftarrow \frac{n_k}{n}, \qquad \mu_k \leftarrow \frac{1}{n_k}\sum_{i=1}^n r_{ik}\,x_i, \qquad \sigma_k^2 \leftarrow \frac{1}{n_k}\sum_{i=1}^n r_{ik}(x_i - \mu_k)^2$$

<!--en:6cbd0af5-->
- **Les K-moyennes comme limite à variance nulle :** lorsque $\pi_k = 1/K$ et que toutes les composantes partagent une même variance fixe $\sigma^2 \to 0$, les responsabilités softmax $r_{ik} \propto \exp\bigl(-(x_i-\mu_k)^2/(2\sigma^2)\bigr)$ se raidissent en indicatrices $0/1$ du centroïde le plus proche.

<!--en:c412c457-->
::: {.slide title="Implémenter l'algorithme EM pour un mélange gaussien 1D en NumPy"}

<!--en:a4fbb6b9-->
[Implémentation en code]{.kicker}

<!--en:d39d141d-->
En NumPy vectorisé, toute la boucle EM pour $n = 500$ observations tirées de $0.6\,\mathcal{N}(-2.0, 0.8^2) + 0.4\,\mathcal{N}(1.5, 0.6^2)$ tient en une douzaine de lignes :

<!--en:8ec3411d-->
::: {.slide title="Implémenter l'algorithme EM pour un mélange gaussien 1D (suite)"}

<!--en:a4fbb6b9-2-->
[Implémentation en code]{.kicker}

<!--en:045782e9-->
Diffuser `x[:, None]` de forme `(n, 1)` face aux tableaux de paramètres de forme `(K,)` évalue d'un coup la matrice de densités conjointes `joint` de forme `(n, K)` ; normaliser par lignes donne `r` (étape E), et sommer par colonnes donne `n_k` (étape M).

<!--en:50ac8a6a-->
::: {.slide title="Convergence rapide depuis une initialisation asymétrique"}

<!--en:cebd2814-->
[Trajectoire empirique]{.kicker}

<!--en:da7d1025-->
En partant de deux composantes de variance unité fortement superposées centrées en $\mu = (-0.5, 0.5)$ avec des poids égaux $\pi = (0.5, 0.5)$, on exécute $30$ itérations d'EM :

<!--en:7db0e148-->
- **Montée monotone :** la log-vraisemblance gagne environ $400$ nats (de $\approx -1{,}280$ à $\approx -860$), la quasi-totalité du gain étant acquise dès les $6$ premiers pas.

<!--en:2d60c465-->
- **L'information manquante régit la vitesse :** au voisinage d'un point fixe, le taux de convergence linéaire d'EM vaut $1 - I_{\mathrm{obs}}/I_{\mathrm{com}}$, soit la fraction d'information de Fisher masquée par l'absence des étiquettes. Des groupes bien séparés ($I_{\mathrm{obs}} \approx I_{\mathrm{com}}$) convergent en quelques pas.

<!--en:6eea4939-->
::: {.slide title="Écueil 1 : permutation des étiquettes et pièges de symétrie"}

<!--en:be1900bb-->
[Non-identifiabilité et points selles]{.kicker}

<!--en:0e9c1716-->
Permuter les indices des $K$ composantes engendre $K!$ maxima globaux identiques (permutation des étiquettes). Il est bien plus dangereux d'initialiser deux composantes à l'identique en $\mu = (0, 0)$ et $\sigma = (1, 1)$ :

<!--en:1037ad2c-->
- **Responsabilités verrouillées :** comme les deux composantes démarrent identiques, elles reçoivent des responsabilités égales $r_{i1} = r_{i2} = 0.5$ sur chaque observation $x_i$, de sorte que l'étape M les met indéfiniment à jour vers la même moyenne et le même écart-type globaux.

<!--en:f5a5af4d-->
- **Point stationnaire, et non maximum :** EM reste bloqué sur un point selle à une seule gaussienne situé plus de $100$ nats sous l'ajustement à deux groupes, exactement le même piège de symétrie que lorsque les unités cachées d'une couche d'un réseau de neurones sont initialisées avec des poids identiques.

<!--en:7f65d636-->
::: {.slide title="Écueil 2 : vraisemblance non bornée et effondrement de variance"}

<!--en:31bbd596-->
[Maxima globaux dégénérés]{.kicker}

<!--en:4726169b-->
- **Mécanisme d'un pic de variance :** centrer la composante $2$ sur un seul point ($\mu_2 = x_1$) et faire tendre $\sigma_2 = \epsilon \to 0$ fait diverger sa densité $\frac{1}{\sqrt{2\pi}\epsilon} \to \infty$ (exactement comme la NLL d'une régression hétéroscédastique lorsque $\hat{y}_i = y_i$ et $\hat{\sigma}_i \to 0$).

<!--en:759883df-->
- **Remède pratique :** imposer un plancher de variance $\sigma_k^2 \ge \sigma_{\min}^2 > 0$ ou placer une loi a priori gamma inverse sur $\sigma_k^2$.

<!--en:73785b50-->
::: {.slide title="De l'algorithme EM exact aux autoencodeurs variationnels (VAE)"}

<!--en:b96fafd7-->
[Inférence variationnelle amortie]{.kicker}

<!--en:5fbc5ccd-->
- **Distribution a posteriori profonde inextricable :** lorsque des codes latents continus $z \in \mathbb{R}^d$ traversent un décodeur profond non linéaire $p_{\boldsymbol{\theta}}(x \mid z)$, la distribution a posteriori exacte $p(z \mid x, \boldsymbol{\theta})$ n'a pas de forme analytique.

<!--en:194cc345-->
- **Encodeur amorti $q_{\boldsymbol{\phi}}(z \mid x)$ :** un réseau de neurones prédit directement $(\boldsymbol{\mu}_{\boldsymbol{\phi}}(x), \log\boldsymbol{\sigma}_{\boldsymbol{\phi}}(x))$ à partir de $x$.

<!--en:e75730f9-->
- **SGD conjointe sur l'ELBO :** la reparamétrisation $z = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$ entraîne conjointement $(\boldsymbol{\theta}, \boldsymbol{\phi})$ par rétropropagation à travers $\sum_i \mathcal{L}(q_{\boldsymbol{\phi}}(\cdot \mid x_i), \boldsymbol{\theta})$.

<!--en:5357bf55-->
::: {.slide title="Unifier EM, les VAE et l'inférence variationnelle bayésienne"}

<!--en:c7a2ac3a-->
[Trois déclinaisons d'une même borne]{.kicker}

<!--en:39d253d9-->
La décomposition $\log \text{Evidence} = \mathrm{ELBO}(q) + D_{\mathrm{KL}}(q \,\|\, \text{Posterior})$ unifie trois grands algorithmes de l'apprentissage statistique et de la modélisation générative profonde :

<!--en:045f7bb5-->
| Méthode | Variable non observée | Loi variationnelle $q$ | Maximisation de $\mathrm{ELBO}$ | L'écart de KL s'annule-t-il en $0$ ? |

<!--en:6d6f8fe1-->
| **Algorithme EM** | Groupe discret par exemple $z_i \in \{1,\dots,K\}$ | Loi tabulaire exacte $q_i(z_i)$ par point | Montée par coordonnées (étapes E et M analytiques) | **Oui** ($q_i = p(z_i \mid x_i, \boldsymbol{\theta}^{(t)})$ après chaque étape E) |

<!--en:edbf40ca-->
| **Autoencodeur variationnel** | Code continu par exemple $\mathbf{z}_i \in \mathbb{R}^d$ | Réseau encodeur amorti $q_{\boldsymbol{\phi}}(\mathbf{z}_i \mid \mathbf{x}_i)$ | SGD conjointe sur $(\boldsymbol{\theta}, \boldsymbol{\phi})$ par reparamétrisation | **Non** (borné par la capacité de la famille d'encodeurs) |

<!--en:b2661f87-->
| **IV bayésienne (§{sec_mdl-bayesian-computation})** | Paramètres globaux du modèle $\boldsymbol{\theta} \in \mathbb{R}^p$ | Famille paramétrique $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$ (p. ex. gaussienne) | Montée de gradient sur $\mathcal{L}(\boldsymbol{\psi})$ en $\boldsymbol{\psi}$ | **Non** (minimise la KL inverse $D_{\mathrm{KL}}(q_{\boldsymbol{\psi}} \,\|\, p(\boldsymbol{\theta}\mid\mathcal{D}))$) |

<!--en:8830c36d-->
::: {.slide title="Vérification des acquis : variables latentes, EM et ELBO"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:7b469893-->
1. **Terme d'entropie dans l'ELBO :** en $x = 0.5$, où la vraie distribution a posteriori vaut $(0.27, 0.73)$, pourquoi une affectation rigide $q = (0, 1)$ accuse-t-elle un écart d'ELBO plus grand ($0.31$ nat) qu'une loi indécise à $50/50$ ($0.12$ nat) ?

<!--en:e71a0fb5-->
2. **Limite à basse température d'EM sur un GMM :** si les $K$ composantes gaussiennes ont des poids égaux $\pi_k = 1/K$ et une même variance fixe $\sigma^2$, que deviennent les responsabilités $r_{ik}$ de l'étape E et les moyennes $\mu_k$ de l'étape M lorsque $\sigma^2 \to 0$ ?

<!--en:f99b0e5b-->
3. **Pourquoi une version rigide d'EM peut diminuer la vraisemblance :** si un algorithme remplace l'étape E par des affectations rigides $q_i(z) = \mathbf{1}\{z = k^*(x_i)\}$, il augmente toujours l'ELBO de manière monotone. Pourquoi la vraie log-vraisemblance $\log P(X \mid \boldsymbol{\theta})$ peut-elle néanmoins diminuer ?

<!--en:557b98b6-->
**Réponses :**

<!--en:ea5990ad-->
1. L'affectation rigide attribue une masse nulle à la composante $1$ ($H(q) = 0$) et subit $D_{\mathrm{KL}} = 1 \cdot \log\frac{1}{0.73} = 0.31$ nat, tandis que la loi à $50/50$ conserve $H(q) = \log 2 = 0.69$ nat d'entropie et reste plus proche de $(0.27, 0.73)$ au sens de la divergence KL.

<!--en:68a459a1-->
2. Les responsabilités $r_{ik} = \frac{\exp(-(x_i-\mu_k)^2/(2\sigma^2))}{\sum_j \exp(-(x_i-\mu_j)^2/(2\sigma^2))}$ forment un softmax de température $2\sigma^2$ ; quand $\sigma^2 \to 0$, $r_{ik} \to 1$ pour le centroïde le plus proche $\mu_k$, réduisant directement EM aux **K-moyennes**.

<!--en:3b9017a6-->
3. Comme une distribution rigide $q_i$ n'égale jamais la distribution a posteriori souple $p(z \mid x_i, \boldsymbol{\theta}^{(t)})$, l'écart de KL $D_{\mathrm{KL}}(q_i \,\|\, p) > 0$ ne s'annule pas en $\boldsymbol{\theta}^{(t)}$, ce qui rompt l'égalité de tangence $\mathcal{L}(q^{(t)}, \boldsymbol{\theta}^{(t)}) = \log P(X \mid \boldsymbol{\theta}^{(t)})$.

<!--en:082acb9f-->
::: {.slide title="Résumé : variables latentes, algorithme EM et ELBO"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:f932efc8-->
| Concept | Forme mathématique | Rôle en statistique et en apprentissage profond |

<!--en:be05e650-->
| **Log-vraisemblance marginale** | $\log p(x \mid \boldsymbol{\theta}) = \log \sum_z p(z \mid \boldsymbol{\theta})\,p(x \mid z, \boldsymbol{\theta})$ | La somme dans $\log$ couple tous les paramètres et bloque le MLE analytique |

<!--en:fbed4be2-->
| **Borne inférieure de l'évidence** | $\mathcal{L}(q, \boldsymbol{\theta}) = \mathbb{E}_q[\log p(x, z \mid \boldsymbol{\theta})] + H(q)$ | Ramène $\log$ sur la densité conjointe grâce à l'inégalité de Jensen |

<!--en:db6f7504-->
| **Identité exacte de l'écart de KL** | $\log p(x \mid \boldsymbol{\theta}) = \mathcal{L}(q, \boldsymbol{\theta}) + D_{\mathrm{KL}}\bigl(q(z) \,\|\, p(z \mid x, \boldsymbol{\theta})\bigr)$ | Prouve $\mathcal{L} \le \log p$ partout, avec égalité ssi $q$ est la vraie loi a posteriori |

<!--en:9be3cd47-->
| **Montée par coordonnées d'EM** | Étape E : $q_i^{(t)} = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$ ; étape M : $\operatorname{argmax}_{\boldsymbol{\theta}} \sum_i \mathcal{L}$ | Fait croître $\log P(X \mid \boldsymbol{\theta})$ de façon monotone à chaque itération |

<!--en:863db697-->
| **Comptage souple sur un GMM** | $r_{ik} \propto \pi_k \mathcal{N}(x_i; \mu_k, \sigma_k^2)$ ; $\mu_k = \frac{1}{n_k}\sum_i r_{ik}x_i$ | Assouplit les estimateurs d'oracle ; tend vers les K-moyennes quand $\sigma^2 \to 0$ |

<!--en:c0ba73e2-->
| **Écueils d'EM** | Piège de symétrie ($\mu_1 = \mu_2$) et pics de variance ($\sigma_k \to 0$) | Exige des redémarrages aléatoires et un plancher ou une loi a priori sur $\sigma_k^2$ |
