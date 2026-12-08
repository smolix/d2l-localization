<!--en:03f9ff0c-->
# Décroissance des poids

<!--en:d2c240c4-->
À la :numref:`sec_generalization_basics`, nous avons contrôlé la complexité du modèle de la manière la plus abrupte qui soit : en modifiant le nombre discret $k + 1$ de caractéristiques polynomiales. Or la sélection discrète de caractéristiques se heurte vite à un mur. Dans les problèmes en grande dimension comportant des centaines ou des milliers de caractéristiques, il existe $2^d$ sous-ensembles possibles de caractéristiques et, pire encore, nous avons constaté que lorsqu'un polynôme surapprend, ses poids $w_j$ atteignent des millions et davantage afin de compenser mutuellement des caractéristiques presque colinéaires.

<!--en:5617c51f-->
Pour saisir cette pathologie fondamentale sous sa forme la plus simple à deux caractéristiques, imaginons prédire la température d'une pièce à partir de deux thermomètres bruités placés côte à côte, $x_1$ et $x_2$, chacun indiquant la vraie température entachée d'une minuscule fluctuation aléatoire indépendante. Considérons deux modèles linéaires dont la somme des poids vaut $2$ :

<!--en:302b7fd5-->
- **Le modèle A** pose $\mathbf{w} = (1, 1)^\top$, moyennant les deux capteurs et réduisant de moitié la variance du bruit de mesure.

<!--en:64d1378c-->
- **Le modèle B** pose $\mathbf{w} = (501, -499)^\top$. Chaque fois que les deux thermomètres concordent, $501 x_1 - 499 x_2 = 2 x_1$ redonne la même moyenne, mais le moindre écart $x_1 - x_2$ entre les deux capteurs se trouve amplifié d'un facteur $500$.

<!--en:248ab259-->
Sur un petit échantillon d'entraînement où $x_1 - x_2$ présente par hasard une légère corrélation avec le bruit des étiquettes, les moindres carrés non régularisés choisiront $(501, -499)^\top$ pour grappiller une infime fraction d'erreur d'entraînement, au prix d'un échec sévère sur de nouveaux relevés. Comment conserver l'ensemble des $d$ caractéristiques dans le modèle tout en empêchant les poids d'exploser selon les directions mal déterminées ?

<!--en:62a4fbf6-->
Le remède classique, connu en statistique sous le nom de *régression ridge* ou de *régularisation de Tikhonov* :cite:`Hoerl.Kennard.1970,tikhonov1977solutions` et en apprentissage profond sous le nom de *décroissance des poids* (weight decay), ajoute directement à la fonction de perte une pénalité lisse proportionnelle au carré de la norme euclidienne $\|\mathbf{w}\|_2^2$. Dans cette section, nous établissons la décroissance des poids selon quatre points de vue complémentaires (optimisation pénalisée, contraction multiplicative à chaque pas de SGD, loi a priori gaussienne bayésienne et rétrécissement spectral le long des vecteurs propres de $\mathbf{X}^\top\mathbf{X}$) et l'implémentons à la fois à partir de zéro et de manière concise dans nos quatre frameworks.

<!--en:25b1b282-->
## Pénalités de norme

<!--en:a655a4ce-->
### La perte pénalisée

<!--en:aabc9f3c-->
Plutôt que de restreindre le nombre de caractéristiques, nous contrôlons la capacité effective d'un modèle linéaire en pénalisant le carré de la norme $\ell_2$ de son vecteur de poids $\|\mathbf{w}\|_2^2 = \sum_{j=1}^d w_j^2$. En ajoutant cette pénalité à la perte d'erreur quadratique moyenne $L(\mathbf{w}, b)$ affectée d'une *constante de régularisation* positive ou nulle $\lambda \geq 0$, on obtient la fonction objectif régularisée :

<!--en:1876425b-->
Une fois encore, le facteur $\frac{1}{2}$ simplifie le facteur $2$ issu de la dérivation de $\|\mathbf{w}\|_2^2$. Relevons trois propriétés élémentaires de l':eqref:`eq_wd-objective` :

<!--en:4eb7520a-->
1. **Compromis réglé par $\lambda$ :** poser $\lambda = 0$ redonne les moindres carrés non régularisés ; accroître $\lambda$ taxe plus lourdement les grands poids, attirant $\mathbf{w}$ vers $\mathbf{0}$ (et faisant tendre $\mathbf{w} \to \mathbf{0}$ lorsque $\lambda \to \infty$).

<!--en:ea57fc3f-->
2. **Pourquoi laisser le biais $b$ non pénalisé :** le biais $b$ se contente de décaler le niveau moyen de sortie pour correspondre à la moyenne de la cible $y$ ; contracter $b$ vers zéro biaiserait toutes les prédictions vers zéro si $y$ était mesurée en kelvins plutôt qu'en degrés Celsius, sans réduire aucunement la sensibilité du modèle aux perturbations de l'entrée.

<!--en:73450303-->
3. **L'échelle des caractéristiques compte :** comme $\sum_j w_j^2$ additionne les carrés bruts des coefficients sur toutes les coordonnées, réexprimer une caractéristique en millimètres au lieu de mètres divise son poids $w_j$ par $1{,}000$ et réduit d'un facteur $10^6$ sa contribution à la pénalité. En pratique, on standardise donc les caractéristiques à des échelles comparables (moyenne nulle, variance unité) avant d'appliquer une pénalité isotrope $\|\mathbf{w}\|_2^2$.

<!--en:a4462d77-->
Pourquoi pénaliser le carré de la norme $\ell_2$ ? Dans notre exemple à deux thermomètres, $(1, 1)^\top$ vérifie $\|\mathbf{w}\|_2^2 = 2$, tandis que $(501, -499)^\top$ donne $\|\mathbf{w}\|_2^2 = 500{,}002$ : même un minuscule $\lambda > 0$ préfère donc massivement faire la moyenne des deux capteurs plutôt que leur différence.

<!--en:b540d608-->
### La décroissance des poids dans le pas de gradient

<!--en:6d47223b-->
Comment la pénalité $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ modifie-t-elle notre règle de mise à jour de SGD par mini-lots ? Puisque $\nabla_{\mathbf{w}}\left(\frac{\lambda}{2}\|\mathbf{w}\|_2^2\right) = \lambda \mathbf{w}$, le pas de gradient pénalisé s'écrit

<!--en:64f716a8-->
Observons le premier terme du membre de droite : **avant d'effectuer le pas de gradient habituel dicté par les données $-\eta\,\partial L / \partial \mathbf{w}$, nous multiplions le vecteur de poids par $(1 - \eta\lambda) < 1$, ce qui le contracte (le fait « décroître ») légèrement vers zéro à chaque mise à jour.** Ce facteur de rétrécissement multiplicatif $(1 - \eta\lambda)$ explique pourquoi les praticiens de l'apprentissage profond appellent la régularisation $\ell_2$ *décroissance des poids*. (Pour la SGD standard, ajouter $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ à la perte et contracter les poids par $(1 - \eta\lambda)$ sont algébriquement identiques ; pour les optimiseurs adaptatifs tels qu'Adam au :numref:`chap_optimization`, découpler la décroissance multiplicative des poids au sein d'*AdamW* introduit une différence importante.)

<!--en:1d00da26-->
### La pénalité $\ell_1$ et la parcimonie

<!--en:3cd5388f-->
Que se passerait-il si nous remplacions le carré de la norme $\ell_2$, $\|\mathbf{w}\|_2^2 = \sum_j w_j^2$, par la norme $\ell_1$, $\|\mathbf{w}\|_1 = \sum_j |w_j|$, méthode connue en statistique sous le nom de *Lasso* :cite:`Tibshirani.1996` ? Comparer la géométrie de leurs ensembles de contraintes (:numref:`fig_ridge_geometry`) révèle un contraste saisissant. Minimiser la perte sur les données $L(\mathbf{w})$ sous la contrainte $\|\mathbf{w}\|_2^2 \leq r^2$ explore un disque rond et lisse (ou une boule euclidienne dans $\mathbb{R}^d$), où les lignes de niveau elliptiques de la perte touchent presque toujours la frontière en un point où *chaque* coordonnée $w_j$ est petite mais non nulle. Minimiser $L(\mathbf{w})$ sous la contrainte $\|\mathbf{w}\|_1 \leq r$, au contraire, explore un losange à sommets saillants (un polytope croisé) dont les sommets reposent directement sur les axes de coordonnées. Les lignes de niveau elliptiques rencontrent fréquemment l'un de ces sommets anguleux en premier, fixant de nombreuses coordonnées $w_j$ *exactement à zéro* et réalisant ainsi une sélection automatique de caractéristiques favorisant la *parcimonie*.

<!--en:62e1b98b-->
![Géométrie des contraintes de la régression ridge $\ell_2$ (à gauche) et de la régression Lasso $\ell_1$ (à droite). Les lignes de niveau elliptiques de la perte sur les données $L(\mathbf{w})$ qui s'élargissent à partir du minimum non régularisé $\hat{\mathbf{w}}$ rencontrent généralement le cercle lisse $\ell_2$ hors des axes (laissant les deux poids non nuls), tandis qu'elles heurtent souvent un sommet anguleux du losange $\ell_1$ directement sur un axe (annulant $w_2 = 0$).](../img/mdl-linreg-ridge-geometry.svg)

<!--en:90e0766f-->
### Une loi a priori gaussienne sur les poids

<!--en:ff0dd985-->
Tout comme le maximum de vraisemblance sous bruit d'observation gaussien nous a fourni la perte quadratique sur les données à la :numref:`subsec_normal_distribution_and_squared_loss`, la statistique bayésienne confère à la décroissance des poids une interprétation probabiliste tout aussi limpide. Supposons qu'avant d'observer la moindre donnée, nous placions une *distribution a priori* gaussienne centrée et isotrope sur les poids, $w_j \sim \mathcal{N}(0, \tau^2)$ indépendamment, de sorte que $p(\mathbf{w}) \propto \exp(-\|\mathbf{w}\|_2^2 / (2\tau^2))$, tandis que les étiquettes suivent $y \mid \mathbf{x}, \mathbf{w}, b \sim \mathcal{N}(\mathbf{w}^\top\mathbf{x} + b, \sigma^2)$.

<!--en:8a07b62f-->
D'après le théorème de Bayes, la *densité a posteriori* $p(\mathbf{w} \mid \mathbf{X}, \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{X}, \mathbf{w}, b)\,p(\mathbf{w})$ est maximisée en minimisant son logarithme négatif (estimation du *maximum a posteriori*, ou MAP) :

<!--en:d0e19a01-->
Diviser l'ensemble par $n / \sigma^2$ redonne notre fonction objectif de décroissance des poids de l':eqref:`eq_wd-objective` avec $\lambda = \sigma^2 / (n\tau^2)$. Remarquons combien ce rapport est naturel : une croyance a priori plus forte en la petitesse des poids ($\tau^2$ plus petit) ou des observations plus bruitées ($\sigma^2$ plus grand) appellent une régularisation $\lambda$ plus marquée, tandis que lorsque la taille d'échantillon $n \to \infty$, la pénalité $\lambda = \sigma^2 / (n\tau^2) \to 0$ car des données abondantes finissent par parler d'elles-mêmes.

<!--en:d961af34-->
## Décroissance des poids à partir de zéro

<!--en:43535bbc-->
Pour voir comment la décroissance des poids sauve un modèle comptant presque autant de poids que d'exemples d'entraînement, construisons un problème de régression synthétique en grande dimension où la dimension $d = 200$ s'approche de la taille de l'échantillon d'entraînement $n_{\textrm{train}} = 300$. Plus précisément, nous tirons des entrées $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{200})$ et générons des étiquettes selon

<!--en:57c56608-->
avec $300$ exemples d'entraînement (par mini-lots de 20) et $1{,}000$ exemples de validation, à l'aide de `SyntheticRegressionData` de la :numref:`sec_oo-design`. Les vrais poids $\mathbf{w}^* = (0.1, \ldots, 0.1)^\top$ ont une échelle par coordonnée $\tau = 0.1$, et le bruit est substantiel : son écart-type $\sigma = 1$ est comparable à celui du signal sans bruit, $\|\mathbf{w}^*\| = \sqrt{2} \approx 1.4$. Même si 300 exemples suffisent techniquement à identifier les 200 poids, nous verrons bientôt que de nombreuses combinaisons linéaires de ces poids ne sont déterminées que très faiblement.

<!--en:72b723fe-->
Avant tout entraînement, fixons deux repères pour la perte de validation. Pour des entrées indépendantes suivant une loi normale centrée réduite $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ et un bruit $\epsilon \sim \mathcal{N}(0, \sigma^2)$, la perte en espérance en $(\mathbf{w}, b^*)$ vaut $\frac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + \frac{1}{2}\sigma^2$ (:numref:`sec_linear_scratch`). Un modèle constant trivial qui ignore les 200 entrées et prédit $b^*$ partout subit donc une perte en espérance de $\frac{1}{2}(\|\mathbf{w}^*\|^2 + \sigma^2) = \frac{1}{2}(2 + 1) = 1.5$, tandis que les paramètres oracles $(\mathbf{w}^*, b^*)$ atteignent $\sigma^2/2 = 0.5$. Tout modèle appris doit descendre nettement sous 1,5 pour justifier ses 200 poids.

<!--en:c647d9d5-->
### Le modèle pénalisé

<!--en:e4a9ef3a-->
Nous définissons `l2_penalty(w)` pour renvoyer $\frac{1}{2}\|\mathbf{w}\|_2^2$ :

<!--en:7c914706-->
Nous créons une sous-classe de `LinearRegressionScratch` issue de la :numref:`sec_oo-design` (notre version orientée objet du modèle programmé à partir de zéro dans la :numref:`sec_linear_scratch`). Seule `training_step` doit changer afin de renvoyer l'objectif pénalisé de l':eqref:`eq_wd-objective` pour la différentiation et l'optimisation. Point essentiel, `validation_step` continue de rapporter la perte quadratique non pénalisée, ce qui garantit que les pertes de validation obtenues pour différentes valeurs de $\lambda$ demeurent des mesures directement comparables de l'exactitude prédictive.

<!--en:22cdfdb8-->
### Entraînement avec et sans la pénalité

<!--en:568dc56d-->
Écrivons `train_scratch(lambd, data)` pour entraîner `WeightDecayScratch` pendant 50 époques au taux d'apprentissage $\eta = 0.05$ (750 pas de SGD) tout en traçant les courbes d'entraînement et de validation, et pour renvoyer le modèle ajusté, les pertes de validation par époque et la norme des poids appris $\|\mathbf{w}\|_2$ (à titre de comparaison, le vrai vecteur de poids $\mathbf{w}^* = (0.1, \ldots, 0.1)^\top \in \mathbb{R}^{200}$ vérifie $\|\mathbf{w}^*\|_2 = \sqrt{200 \times 0.1^2} \approx 1.4$) :

<!--en:94afbb21-->
Nous commençons avec `lambd = 0`, ce qui désactive complètement la régularisation.

<!--en:15941bf7-->
La perte d'entraînement plonge vers environ 0,2 à 0,3 (bien en dessous du plancher de bruit irréductible de 0,5 atteint par les vrais paramètres), confirmant que le modèle mémorise le bruit présent dans ses 300 étiquettes d'entraînement. Parallèlement, la perte de validation touche un minimum de 0,8–1,0 après seulement deux ou trois époques, puis remonte régulièrement pour terminer le plus souvent entre 1,1 et 1,9. Après 50 époques, ce modèle à 200 poids a reperdu l'essentiel de son gain initial et ne fait souvent pas mieux (voire parfois moins bien) que la constante triviale $b^*$ à 1,5 : une illustration d'école du surapprentissage. Pourquoi la perte de validation atteint-elle son plancher si tôt, après seulement 30 à 45 pas de gradient ? Nous en découvrirons la raison dès que nous examinerons quelles directions de l'espace des poids la descente de gradient apprend en premier.

<!--en:2098c14c-->
Activons maintenant la décroissance des poids. Plutôt que de choisir $\lambda$ à l'aveugle, consultons la formule issue de la loi a priori gaussienne : pour $\sigma = 1$, $n = 300$ et une échelle réelle des poids $\tau = 0.1$, l'estimation MAP prescrit $\lambda = \sigma^2/(n\tau^2) = \frac{1}{3}$.

<!--en:3e068915-->
Désormais, la courbe d'entraînement suit l'objectif pénalisé, qui reste prudemment au-dessus de 0,5 : la pénalité empêche le modèle de poursuivre le bruit des étiquettes d'entraînement. La perte de validation se stabilise autour de 0,75–1,05 et reste plate, bien sous le repère de 1,5 du prédicteur constant, tandis que la norme des poids diminue d'environ 2 à environ 1,2 et devient même *plus courte* que la vraie norme $\|\mathbf{w}^*\| \approx 1.4$. Bien que les poids régularisés soient contractés en deçà de la vraie longueur, ils généralisent infiniment mieux que les poids non régularisés.

<!--en:346aa533-->
Soyons honnêtes quant au gain obtenu ici. Par rapport au modèle non pénalisé entraîné sur la totalité des 50 époques, la décroissance des poids réduit la perte de validation d'un quart à la moitié. Par rapport à ce même modèle non pénalisé arrêté à sa meilleure époque, en revanche, le gain est faible : tous deux atteignent environ 0,8–1,0. La différence pratique réside dans la stabilité. Comme la décroissance des poids modifie la fonction objectif elle-même, sa solution reste bonne quelle que soit la durée de l'entraînement, alors que l'exécution non pénalisée doit être interrompue à un point d'équilibre dont la seule perte d'entraînement ne donne aucun indice. Pour comprendre *pourquoi* la régularisation et l'arrêt anticipé se comportent ainsi, examinons l'intérieur du vecteur de poids et demandons-nous quelles composantes la pénalité a réellement éliminées.

<!--en:7008eeb7-->
## Rétrécissement le long des vecteurs propres

<!--en:ba87bc4b-->
Pourquoi l'ajout de $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ améliore-t-il l'erreur de validation de manière si spectaculaire au lieu de simplement réduire tous les poids à l'aveugle ? Nous pouvons répondre analytiquement à cette question en examinant le minimiseur exact de l'objectif de régression ridge dans la base propre de la matrice de covariance des caractéristiques.

<!--en:89d8783c-->
### L'estimateur ridge

<!--en:b2d9375f-->
Supposons les caractéristiques et les étiquettes centrées de sorte que $b = 0$, et écrivons l'objectif ridge de l':eqref:`eq_wd-objective` sous forme matricielle :

<!--en:bdbbe0c5-->
En annulant le gradient $\nabla_{\mathbf{w}} L_{\lambda}(\mathbf{w}) = \frac{1}{n}\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y}) + \lambda \mathbf{w} = \mathbf{0}$, on obtient les équations normales régularisées :

<!--en:a04b02fa-->
Notons la conséquence algébrique immédiate : même lorsque $\mathbf{X}^\top\mathbf{X}$ est singulière (ce qui arrive dès qu'il y a moins d'exemples que de caractéristiques : avec $n = 20$ et $d = 200$, $\mathbf{X}^\top\mathbf{X}$ possède 180 valeurs propres nulles, voir l'exercice :exref:`ex_weight-decay-more-weights`), l'ajout de $n\lambda\mathbf{I}$ pour tout $\lambda > 0$ décale chaque valeur propre vers le haut de $n\lambda > 0$, rendant $\mathbf{X}^\top\mathbf{X} + n\lambda\mathbf{I}$ définie positive et inversible.

<!--en:405eb427-->
### Facteurs de rétrécissement

<!--en:34461345-->
Pour voir comment l':eqref:`eq_wd-ridge-normal` agit suivant chaque direction de l'espace des caractéristiques, notons $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ la matrice $d \times d$ des moments empiriques d'ordre deux (matrice de covariance) des caractéristiques. Comme $\mathbf{S}$ est symétrique et semi-définie positive (:numref:`sec_linear-algebra`), elle admet une décomposition spectrale orthonormée $\mathbf{S} = \sum_{j=1}^d \mu_j \mathbf{v}_j \mathbf{v}_j^\top$ de valeurs propres $\mu_1 \geq \mu_2 \geq \cdots \geq \mu_d \geq 0$ et de vecteurs propres orthonormés $\mathbf{v}_1, \ldots, \mathbf{v}_d$. Ici, $\mu_j = \frac{1}{n}\|\mathbf{X}\mathbf{v}_j\|_2^2$ mesure la variance empirique (la dispersion) des entrées d'entraînement suivant la direction $\mathbf{v}_j$.

<!--en:35373209-->
Dans cette base propre, $\mathbf{S}$ agit sur $\mathbf{v}_j$ en le multipliant par $\mu_j$, tandis que $(\mathbf{S} + \lambda\mathbf{I})^{-1}$ agit sur $\mathbf{v}_j$ en le divisant par $\mu_j + \lambda$. Dès que $\mu_j > 0$, la comparaison entre la composante ridge $\mathbf{v}_j^\top \hat{\mathbf{w}}_{\lambda}$ et la composante des moindres carrés non régularisés $\mathbf{v}_j^\top \hat{\mathbf{w}}_0$ donne

<!--en:1d54113c-->
Chaque direction propre $\mathbf{v}_j$ est multipliée par son propre *facteur de rétrécissement* (shrinkage factor) (:numref:`fig_ridge_shrinkage`) :

<!--en:393d6b6f-->
![Le facteur de rétrécissement ridge $\mu / (\mu + \lambda)$ le long d'un vecteur propre de valeur propre $\mu$, en fonction de la constante de régularisation $\lambda$ (échelle logarithmique). Une direction bien déterminée par les données demeure presque intacte tant que $\lambda \ll \mu$ et subit un fort rétrécissement vers zéro dès que $\lambda \gg \mu$ ; le facteur vaut $\frac{1}{2}$ en $\lambda = \mu$ (points). Les directions vérifiant $\mu = 0$ sont ramenées à zéro pour tout $\lambda > 0$ (tireté).](../img/mdl-linreg-ridge-shrinkage.svg)

<!--en:e71d251e-->
C'est là que réside le secret de la régression ridge : **la décroissance des poids n'est pas un rétrécissement uniforme ; c'est un filtrage directionnel adapté à la variance.**

<!--en:a1f86f4a-->
- Suivant les **directions bien déterminées** où les données varient fortement ($\mu_j \gg \lambda$), la pente est fermement fixée par les observations, et le facteur de rétrécissement $\mu_j / (\mu_j + \lambda) \approx 1$ laisse l'estimée des moindres carrés presque inchangée.

<!--en:ce283d24-->
- Suivant les **directions mal déterminées** où les données varient à peine ($\mu_j \ll \lambda$), telles que la différence $x_1 - x_2$ entre nos deux thermomètres quasi identiques, les moindres carrés non régularisés divisent le bruit par un $\mu_j$ minuscule et explosent (avec une variance de coefficient $\sigma^2 / (n \mu_j)$), tandis que la régression ridge multiplie par $\mu_j / (\mu_j + \lambda) \approx \mu_j / \lambda \ll 1$ et amortit la composante bruitée.

<!--en:fe31a261-->
- Suivant les **directions non observées du noyau** ($\mu_j = 0$), la régression ridge fixe identiquement la composante de poids à $0$.

<!--en:b5c33d76-->
### Les directions déterminées par nos données

<!--en:867f67b7-->
Vérifions ce tableau spectral sur notre jeu de données `data` de dimension $d = 200$. Nous calculons d'abord les valeurs propres $\mu_j$ de $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ sur les 300 entrées d'entraînement (non centrées, ce qui ne modifie guère le spectre) ainsi que les facteurs de rétrécissement en $\lambda = \frac{1}{3}$. Comme à la :numref:`sec_linear-algebra`, `eigh` renvoie les valeurs propres par ordre croissant et les vecteurs propres dans les colonnes de sa seconde sortie. Nous comptons également combien de valeurs propres tombent sous $\lambda$, repérant ainsi les directions mal déterminées où l'estimateur ridge retire plus de la moitié de la coordonnée des moindres carrés :

<!--en:c00fdb38-->
Aucune valeur propre n'est nulle : 300 exemples suffisent à engendrer les 200 dimensions de l'espace des poids. Pourtant, les données contraignent certaines directions bien plus étroitement que d'autres. Les valeurs propres s'étendent sur près de deux ordres de grandeur, de quelques centièmes jusqu'à environ 3,2 ; près d'un quart d'entre elles (50 à 60 directions) se situent sous $\lambda = \frac{1}{3}$. Les facteurs de rétrécissement correspondants vont d'environ 0,1 à 0,9. Leur somme définit le *nombre effectif de paramètres* $\textrm{df}(\lambda) = \sum_j \mu_j/(\mu_j + \lambda)$, et ici $\textrm{df}(\frac{1}{3}) \approx 127$ : sur 200 poids bruts, le modèle régularisé se comporte comme s'il comptait environ 127 paramètres effectifs.

<!--en:ab762a42-->
Quels dégâts une minuscule valeur propre inflige-t-elle exactement aux moindres carrés ? Le long du vecteur propre $\mathbf{v}_j$, le bruit d'étiquetage injecte $\frac{1}{n}(\mathbf{X}\mathbf{v}_j)^\top\boldsymbol{\epsilon}$ dans $\frac{1}{n}\mathbf{v}_j^\top\mathbf{X}^\top\mathbf{y}$, soit une perturbation aléatoire d'écart-type $\sigma\sqrt{\mu_j/n}$ (puisque $\|\mathbf{X}\mathbf{v}_j\|^2 = n\mu_j$). Les moindres carrés divisent par $\mu_j$, ce qui décale leur coordonnée $\mathbf{v}_j^\top\hat{\mathbf{w}}_0$ d'environ $\sigma/\sqrt{n\mu_j}$ : près de 0,06 lorsque $\mu_j = 1$, mais pas moins de 0,3 lorsque $\mu_j = 0.04$. Comme les vraies coordonnées ne valent qu'environ $\|\mathbf{w}^*\|/\sqrt{200} = 0.1$ en amplitude, l'estimée des moindres carrés suivant les directions de plus petites valeurs propres est submergée par le bruit. Parallèlement, les entrées de validation suivent une loi normale centrée réduite isotrope, si bien que l'invariance orthogonale de $\|\mathbf{w} - \mathbf{w}^*\|_2^2 = \sum_j c_j^2$ implique qu'une erreur $c_j$ suivant $\mathbf{v}_j$ gonfle la perte de validation en espérance de $c_j^2/2$, indépendamment de $\mu_j$. Vérifions-le directement en projetant l'erreur sur les paramètres $\mathbf{w} - \mathbf{w}^*$ des deux modèles entraînés sur les vecteurs propres (`V.T @ (w - w_star)`) et en comparant l'erreur quadratique totale accumulée dans les $k$ directions mal déterminées à celle des directions restantes :

<!--en:97e1e654-->
Cette décomposition résume toute l'histoire. Sans régularisation, environ un quart des vecteurs propres concentrent plus de la moitié de l'erreur quadratique totale sur les paramètres : typiquement entre 0,8 et 2,2 contre environ 0,5 seulement sur l'ensemble des autres directions réunies. L'activation de la décroissance des poids divise cette erreur mal déterminée par un facteur de deux à six tout en réduisant légèrement le reste, ne laissant qu'environ 0,3 à 0,5 dans chaque groupe. Même le long des directions mieux déterminées, le bruit d'étiquetage n'est pas négligeable face aux vraies coordonnées, de sorte qu'un rétrécissement d'un facteur 0,5–0,9 élimine encore davantage de bruit que de signal. À titre de vérification rapide, la moitié de l'erreur quadratique totale sur les paramètres augmentée de $\sigma^2/2 = 0.5$ correspond approximativement à la perte de validation observée lors des deux exécutions. En somme, la décroissance des poids a opéré simultanément sur une cinquantaine de directions mal conditionnées le même amortissement sélectif que sur la direction de différence $x_1 - x_2$ de nos deux thermomètres.

<!--en:b41b9fdf-->
Cet éclairage spectral résout également l'énigme laissée en suspens plus haut : pourquoi l'exécution non pénalisée a-t-elle atteint sa plus faible perte de validation après seulement deux ou trois époques ? Sur la perte non pénalisée, chaque pas de gradient contracte l'écart entre la coordonnée courante suivant $\mathbf{v}_j$ et sa solution des moindres carrés d'un facteur $1 - \eta\mu_j$. Après une seule époque de 15 pas à $\eta = 0.05$, une direction de grande valeur propre ($\mu_j = 3.2$) a déjà comblé $1 - 0.84^{15} \approx 93\%$ de son écart, tandis qu'une direction de petite valeur propre ($\mu_j = 0.04$) n'en a comblé que $1 - 0.998^{15} \approx 3\%$. Au bout de deux époques, la descente de gradient a pour l'essentiel convergé suivant les directions bien déterminées tout en ayant à peine bougé le long des directions bruitées, imitant de très près l'estimateur ridge. Cette ressemblance peut être rendue quantitative. En partant de poids proches de zéro, $t$ pas construisent la fraction $1 - (1 - \eta\mu_j)^t$ de la coordonnée des moindres carrés suivant $\mathbf{v}_j$, quantité proche du facteur ridge $\mu_j/(\mu_j + \lambda)$ pour $\lambda \approx 1/(\eta t)$ : tous deux valent presque $1$ lorsque $\mu_j \gg 1/(\eta t)$ et presque $\eta t \mu_j$ lorsque $\mu_j \ll 1/(\eta t)$. Notre meilleur point d'arrêt, entre 30 et 45 pas à $\eta = 0.05$, place $1/(\eta t)$ entre $0.45$ et $0.67$, soit le même ordre de grandeur que la valeur $\lambda = \frac{1}{3}$ prescrite par la loi a priori. Si l'on poursuit toutefois l'entraînement, ces directions mal déterminées absorbent progressivement le bruit des étiquettes et font remonter la perte de validation. L'*arrêt anticipé* (early stopping) constitue donc à part entière une véritable forme de régularisation, qui égale ici la décroissance des poids en exactitude. Il est cependant plus délicat à mettre en œuvre, car le point d'arrêt optimal se déplace avec le taux d'apprentissage et le bruit des mini-lots et doit être surveillé sur des données de validation tout au long de chaque exécution (exercice :exref:`ex_weight-decay-early-stopping`).

<!--en:d52bb9d8-->
## Implémentation concise

<!--en:ca6763fe-->
Comme la décroissance des poids est omniprésente dans l'entraînement des réseaux de neurones, tous les grands frameworks d'apprentissage profond laissent l'optimiseur appliquer la mise à jour de l':eqref:`eq_wd-update`, de sorte que vous n'avez pas besoin de modifier la fonction de perte. Au-delà du confort d'utilisation, cette intégration est sobre en calcul : l'optimiseur parcourt déjà chaque paramètre une fois par pas, si bien que l'application du facteur de décroissance n'ajoute pratiquement aucun surcoût. Les frameworks prennent aussi en charge des règles de mise à jour par paramètre, ce qui nous permet d'appliquer la décroissance aux poids tout en laissant les biais intacts.

<!--en:46a15796-->
Il nous suffit de dériver une sous-classe `WeightDecay` de `d2l.LinearRegression` et de transmettre l'hyperparamètre de décroissance des poids `wd` à l'optimiseur SGD du framework dans `configure_optimizers` (en excluant le paramètre de biais de la décroissance afin que seuls les poids $\mathbf{w}$ soient pénalisés, conformément à l':eqref:`eq_wd-objective`).

<!--en:90d19965-->
Dans Gluon, nous passons directement l'hyperparamètre de décroissance des poids sous le nom `wd` lors de l'instanciation de `Trainer`. Comme Gluon pondère la décroissance de chaque paramètre par son propre attribut `wd_mult`, fixer `wd_mult = 0` sur le biais l'exempte de décroissance.

<!--en:2d516e0f-->
Les optimiseurs PyTorch acceptent un argument `weight_decay`. En répartissant les paramètres en deux groupes, nous appliquons `weight_decay` uniquement à `net.weight` tout en laissant `net.bias` non régularisé. Tout comme dans la :numref:`sec_linear_concise`, nous initialisons les poids selon $\mathcal{N}(0, 0.01^2)$ et le biais à zéro en appliquant `weight_init` une fois que la première passe avant a matérialisé les paramètres de la couche paresseuse.

<!--en:024a5fac-->
Les optimiseurs Keras acceptent un argument `weight_decay` et multiplient chaque variable par $1 - \eta \cdot$ `weight_decay` avant chaque mise à jour. L'appel à `exclude_from_weight_decay` exempte le biais du rétrécissement.

<!--en:a2ebde8c-->
Bien que `optax.sgd` n'intègre pas directement la décroissance des poids, Optax compose les optimiseurs en enchaînant des transformations de gradient. Ici, `add_decayed_weights` ajoute `wd` fois chaque paramètre à son gradient, et `masked` restreint cette transformation aux paramètres vérifiant un prédicat : en l'occurrence les tableaux de plus d'une dimension (la matrice de poids, à l'exclusion du vecteur de biais).

<!--en:e2aa15a0-->
Pour reproduire exactement `train_scratch(lambd, data)`, nous devons remettre à l'échelle les deux hyperparamètres. Comme la perte quadratique intégrée omet notre facteur $\frac{1}{2}$, nous divisons le taux d'apprentissage par deux pour le porter à 0,025 exactement comme dans la :numref:`sec_linear_concise`. Toutefois, le terme de décroissance $\lambda\mathbf{w}$ est injecté à l'intérieur de l'optimiseur au lieu d'être multiplié par le gradient de la perte. Le taux d'apprentissage étant réduit de moitié, la décroissance des poids de l'optimiseur doit donc être doublée à $2\lambda = \frac{2}{3}$ afin que chaque pas conserve exactement le même facteur de contraction $1 - 0.025 \cdot \frac{2}{3} = 1 - \frac{1}{60}$.

<!--en:f3701270-->
La norme des poids obtenue (environ 1,2) reproduit notre exécution programmée à partir de zéro pour $\lambda = \frac{1}{3}$, et la perte de validation (environ le double de la valeur obtenue à partir de zéro) concorde elle aussi dès que l'on tient compte du facteur 2 dans l'erreur quadratique moyenne du framework. Notons que la courbe d'entraînement tracée suit désormais la simple erreur quadratique moyenne plutôt que la perte pénalisée, puisque la décroissance réside dans l'optimiseur et non dans la fonction de perte.

<!--en:7ef42fab-->
Dans la pratique courante, activer la décroissance des poids se résume à passer cet unique hyperparamètre à l'optimiseur. En dehors des bancs d'essai synthétiques, nous connaissons rarement à l'avance le niveau de bruit $\sigma$ ou l'échelle a priori $\tau$, de sorte que $\lambda$ est généralement réglé sur des données de validation parmi plusieurs exécutions candidates. Gardons à l'esprit que notre analyse fondée sur la norme s'applique directement aux modèles linéaires, dont les poids sont les pentes mêmes de la fonction. Pour les fonctions non linéaires, mesurer rigoureusement la complexité est plus subtil : des cadres tels que les espaces de Hilbert à noyau reproduisant (RKHS) étendent les pénalités de norme aux fonctions non linéaires, bien que les méthodes à noyaux classiques passent mal à l'échelle sur les jeux de données massifs. Malgré cela, appliquer la décroissance des poids aux poids des couches de réseaux de neurones demeure l'un des régularisateurs les plus fiables de l'apprentissage profond moderne.

<!--en:30ac03ff-->
## Résumé

<!--en:142c3a5e-->
L'ajout d'une pénalité $\ell_2$ quadratique $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ à l'objectif d'entraînement (tout en laissant le biais $b$ non pénalisé) empêche les modèles de grande dimension d'amplifier le bruit le long de combinaisons de caractéristiques quasi colinéaires. Dans la SGD par mini-lots, cette pénalité multiplie $\mathbf{w}$ par $(1 - \eta\lambda)$ avant chaque pas de gradient – d'où le nom de *décroissance des poids* – et correspond à une estimation du maximum a posteriori sous une loi a priori gaussienne isotrope $w_j \sim \mathcal{N}(0, \tau^2)$ avec $\lambda = \sigma^2/(n\tau^2)$. Alors que les coins vifs d'une pénalité $\ell_1$ poussent certains poids exactement à zéro, la pénalité $\ell_2$ lisse agit comme un filtre directionnel dans la base propre de $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ : multiplier chaque composante des moindres carrés par $\mu_j/(\mu_j + \lambda)$ préserve les directions bien déterminées par les données ($\mu_j \gg \lambda$), amortit fortement les directions bruitées ($\mu_j \ll \lambda$) et annule les directions non observées du noyau ($\mu_j = 0$).

<!--en:2294243a-->
## Exercices

<!--en:f004ea9f-->
1. **La mise à jour $\ell_1$.** Remplacez la pénalité
   $\frac{\lambda}{2}\|\mathbf{w}\|^2$ par $\lambda \sum_j |w_j|$.
    1. Établissez la mise à jour de SGD par mini-lots pour $\mathbf{w}$, en utilisant le sous-gradient $\operatorname{sign}(w_j)$ de l'exercice :exref:`ex_linear-regression-laplace-noise` à la place de la dérivée de $|w_j|$.
    1. Comparez la modification que la pénalité seule apporte à $w_j$ en un pas de cette mise à jour avec celle qu'elle apporte dans la mise à jour de l':eqref:`eq_wd-update`, pour une valeur grande puis petite de $|w_j|$.
    1. La mise à jour de (a) ne fixe presque jamais $w_j$ exactement à zéro. Décomposez-la en un pas de gradient sur $L$ suivi du pas de pénalité, et modifiez le pas de pénalité pour qu'il fixe $w_j$ à zéro chaque fois qu'il ferait changer le signe de $w_j$. Reliez le résultat à la sélection de caractéristiques opérée par le Lasso. Le pas modifié est le *seuillage doux*, c'est-à-dire le pas proximal de la norme $\ell_1$ (:numref:`subsec_mdl-proximal-operators`).

<!--en:45bb8ce5-->
1. **Rétrécissement ou pénalité.** La décroissance des poids peut être appliquée en contractant les poids avant le pas de gradient ou en ajoutant $\frac{\lambda}{2}\|\mathbf{w}\|^2$ à la perte $L$.
    1. Montrez que la mise à jour $\mathbf{w} \leftarrow (1-\eta\lambda)\mathbf{w} - \eta\nabla L$ est identique à un pas de gradient sur la perte pénalisée $L + \frac{\lambda}{2}\|\mathbf{w}\|^2$.
    1. Supposons que le gradient soit remis à l'échelle coordonnée par coordonnée par des constantes fixées $a_j > 0$ avant le pas. Contracter puis avancer donne la première mise à jour ci-dessous, et avancer suivant le gradient pénalisé donne la seconde :

       $$w_j \leftarrow (1-\eta\lambda)\, w_j - \eta a_j \,\partial_{w_j} L
       \qquad \textrm{and} \qquad
       w_j \leftarrow w_j - \eta a_j \left(\partial_{w_j} L + \lambda w_j\right).$$

       Déterminez pour quels $a_j$ les deux coïncident, ainsi que le facteur par lequel la seconde mise à jour contracte $w_j$ lors d'un pas où $\partial_{w_j} L = 0$. De nombreux optimiseurs employés en apprentissage profond remettent le gradient à l'échelle de cette manière. Laquelle des deux mises à jour maintient pour $\lambda$ un taux de décroissance identique pour chaque poids ?

    *Adapté de Simon Prince,
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/),
    problème 9.5.*
   :exlabel:`ex_weight-decay-shrinkage-vs-penalty`

<!--en:790c804a-->
1. [code] **La régression ridge vue comme moindres carrés augmentés.** Centrez les 300 entrées et étiquettes d'entraînement afin d'éliminer le biais, et calculez l'estimateur ridge pour $\lambda = \frac{1}{3}$ de deux manières.
    1. Résolvez directement le système linéaire de l':eqref:`eq_wd-ridge-normal`, par exemple avec `np.linalg.solve`.
    1. Exécutez les moindres carrés ordinaires avec `lstsq` sur $\mathbf{X}$ empilée au-dessus de $\sqrt{n\lambda}\,\mathbf{I}$, et sur les étiquettes $\mathbf{y}$ suivies de $d$ zéros.

    Vérifiez que les deux concordent aux erreurs d'arrondi près et expliquez pourquoi. Comparez ensuite la norme du résultat avec la norme renvoyée par `train_scratch(lambd, data)`, et indiquez les différences entre les deux procédures susceptibles d'expliquer un éventuel écart.

    *Adapté de Hastie, Tibshirani et Friedman,
    [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/),
    exercice 3.12.*
   :exlabel:`ex_weight-decay-augmented-least-squares`

<!--en:293e151d-->
1. [code] **Balayage de $\lambda$.** Entraînez `WeightDecayScratch` sur `data` pour $\lambda \in \{0.01, 0.1, 0.3, 1, 3, 10, 30\}$.
    1. Tracez la perte de validation finale et la norme de $\mathbf{w}$ en fonction de $\lambda$ sur un axe logarithmique, en représentant les valeurs de `train_scratch(0, data)` par des droites horizontales, et indiquez la valeur de $\lambda$ donnant la plus petite perte de validation.
    1. Calculez $\textrm{df}(\lambda)$ pour ces mêmes valeurs à partir des valeurs propres de la :numref:`subsec_wd-shrinkage`, et tracez la perte de validation en fonction de $\textrm{df}(\lambda)$. Comparez l'allure de la courbe à la :numref:`fig_capacity_vs_error`.
    1. La valeur $\lambda = \frac{1}{3}$ suggérée par la loi a priori est-elle proche de la meilleure valeur du balayage ? Générez des données avec un bruit $\sigma = 0.5$ puis avec $\sigma = 2$, recalculez la valeur a priori de $\lambda$ dans chaque cas, et vérifiez si elle suit la meilleure valeur obtenue par balayage.

<!--en:3fb0d4b3-->
1. [code] **Arrêt anticipé face à la décroissance des poids.** L'exécution non pénalisée de cette section atteint sa plus faible perte de validation après deux ou trois époques, à un niveau presque aussi bas que la valeur finale de l'exécution avec $\lambda = \frac{1}{3}$.
    1. En partant de poids proches de zéro, la descente de gradient sur la perte non pénalisée multiplie à chaque pas l'écart entre la coordonnée suivant $\mathbf{v}_j$ et sa valeur des moindres carrés par $1 - \eta\mu_j$, de sorte qu'après $t$ pas elle a construit la fraction $1 - (1 - \eta\mu_j)^t$ de cette coordonnée. Tracez ce facteur en fonction de $\mu_j$ pour les valeurs propres de la :numref:`subsec_wd-shrinkage`, pour $t$ égal à une, deux et cinquante époques de 15 pas à $\eta = 0.05$, à côté du facteur ridge $\mu_j/(\mu_j + \lambda)$ en $\lambda = \frac{1}{3}$. Quelle valeur de $t$ se rapproche le plus de l'estimateur ridge ?
    1. Entraînez `WeightDecayScratch` avec $\lambda = 0$ pendant deux époques et décomposez son erreur suivant les vecteurs propres comme dans la :numref:`subsec_wd-shrinkage`. Comparez l'erreur quadratique dans les $k$ directions mal déterminées et dans le reste aux valeurs affichées dans cette sous-section pour 50 époques à $\lambda = 0$ et à $\lambda = \frac{1}{3}$.
    1. Répétez l'exécution non pénalisée à $\eta = 0.01$ et à $\eta = 0.1$ et relevez la meilleure époque dans `trainer.history`. Expliquez comment elle se déplace, et précisez ce que l'arrêt anticipé exige en pratique contrairement à la pénalité.
   :exlabel:`ex_weight-decay-early-stopping`

<!--en:0f14076e-->
1. [code] **Plus de poids que d'exemples.** ● Générez des données comportant 200 caractéristiques et seulement 20 exemples d'entraînement, de vrais poids égaux à $0.01$, un biais de $0.05$ et un bruit $\sigma = 0.01$, par mini-lots de 5.
    1. Calculez les valeurs propres de $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ pour les 20 entrées d'entraînement. Combien sont nulles, et pourquoi la descente de gradient ne modifie-t-elle jamais les poids suivant leurs vecteurs propres ?
    1. Entraînez le modèle avec $\lambda = 0$ et avec $\lambda = 3$ pendant 30 époques au taux d'apprentissage de 0,01 : une fois à partir de l'initialisation aléatoire de `WeightDecayScratch` et une fois à partir de $\mathbf{w} = \mathbf{0}$ (passez `sigma=0`). Avant l'exécution, prédisez les quatre pertes de validation à partir de la norme des poids initiaux dans les directions indéterminées ; comparez ensuite.
    1. Comparez ces quatre pertes à celle d'un modèle qui prédit $b^*$ partout. Qu'a accompli la décroissance des poids ici, et qu'est-ce qu'aucune valeur de $\lambda$ ne pouvait accomplir ?
   :exlabel:`ex_weight-decay-more-weights`

<!--en:844ede37-->
[Discussions](https://d2l.discourse.group/t/98)

<!--en:caa16659-->
[Discussions](https://d2l.discourse.group/t/99)

<!--en:564dca37-->
[Discussions](https://d2l.discourse.group/t/236)

<!--en:6b4232f4-->
[Discussions](https://d2l.discourse.group/t/17979)

<!--en:c0d49fbb-->
Décroissance des poids et régularisation spectrale<br>
**pénalité ridge ℓ₂ · décroissance multiplicative · parcimonie Lasso ℓ₁ · loi a priori gaussienne MAP · rétrécissement spectral**

<!--en:4119b181-->
::: {.slide title="Pourquoi la sélection de caractéristiques échoue face à la colinéarité"}

<!--en:9cc4c16d-->
[Motivation : la pathologie des deux thermomètres]{.kicker}

<!--en:35b2b139-->
- **Modèle A ($\mathbf{w} = (1, 1)^\top$) :** moyenne deux capteurs $x_1 \approx x_2$ avec $\|\mathbf{w}\|_2^2 = 2$, réduisant de moitié la variance du bruit des capteurs.

<!--en:3f744e10-->
- **Modèle B ($\mathbf{w} = (501, -499)^\top$) :** présente $\|\mathbf{w}\|_2^2 = 500{,}002$ ; ajuste le bruit minuscule de $x_1 - x_2$ et amplifie une dérive de capteur de $2^\circ$ à hauteur de $+1{,}000$.

<!--en:a66da479-->
- **Contrôle continu de la capacité :** pénaliser $\|\mathbf{w}\|_2^2$ conserve les $d$ caractéristiques tout en amortissant continûment les directions mal déterminées.

<!--en:2cf057f6-->
::: {.slide title="La fonction objectif pénalisée en ℓ₂ (régression ridge)"}

<!--en:f724b79a-->
[Risque empirique pénalisé]{.kicker}

<!--en:a2293c59-->
- **Borne de sensibilité de Lipschitz :** borner $\|\mathbf{w}\|_2$ borne $|\mathbf{w}^\top(\mathbf{x} - \mathbf{x}')| \leq \|\mathbf{w}\|_2\|\mathbf{x} - \mathbf{x}'\|_2$.

<!--en:95ba93f3-->
- **Biais non pénalisé et caractéristiques standardisées :** l'ordonnée à l'origine $b$ ne fait que décaler l'unité de référence de la sortie et n'est pas pénalisée ; les caractéristiques doivent être standardisées à une variance unité.

<!--en:a5866a01-->
::: {.slide title="Pourquoi la régularisation ℓ₂ s'appelle « décroissance des poids »"}

<!--en:e991f98c-->
[Rétrécissement multiplicatif à chaque pas]{.kicker}

<!--en:6503debe-->
- **Contraction multiplicative :** avant d'appliquer le pas de gradient sur les données $-\eta\nabla_{\mathbf{w}} L_{\mathcal{B}}$, chaque mise à jour contracte $\mathbf{w}$ vers $\mathbf{0}$ d'un facteur $(1 - \eta\lambda) < 1$.

<!--en:8ea25100-->
- **Décroissance géométrique des directions non sollicitées :** là où $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \mathbf{0}$, les poids décroissent exponentiellement en $(1 - \eta\lambda)^t$.

<!--en:49101ecf-->
::: {.slide title="Géométrie des contraintes : régression ridge ℓ₂ contre parcimonie Lasso ℓ₁"}

<!--en:d00aec2a-->
[Pourquoi le Lasso annule des coordonnées tandis que la régression ridge les garde non nulles]{.kicker}

<!--en:fd70f1b9-->
Par dualité du lagrangien, minimiser $L(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|_p^p$ équivaut à minimiser $L(\mathbf{w})$ dans une boule de norme $\|\mathbf{w}\|_p \leq r$ :

<!--en:e83f8235-->
- **Régression ridge $\ell_2$ (disque lisse $\|\mathbf{w}\|_2 \leq r$) :** les lignes de niveau elliptiques de $L(\mathbf{w})$ centrées en $\hat{\mathbf{w}}$ rencontrent tangentiellement le cercle lisse hors des axes, gardant toutes les coordonnées non nulles et préférant $(1, 1)^\top$ à $(2, 0)^\top$.

<!--en:2a112d62-->
- **Lasso $\ell_1$ (losange anguleux $\|\mathbf{w}\|_1 \leq r$) :** la boule $\ell_1$ définie par $\sum_j |w_j| \leq r$ possède des sommets saillants situés directement sur les axes de coordonnées ; les lignes de niveau heurtent souvent un sommet en premier, posant $w_2 = 0$ (**parcimonie** / sélection de caractéristiques).

<!--en:01998736-->
::: {.slide title="Point de vue bayésien : estimation MAP avec loi a priori gaussienne"}

<!--en:93ba63e2-->
[Établissement probabiliste de λ]{.kicker}

<!--en:47ad64fc-->
- **Distribution a priori gaussienne centrée $w_j \sim \mathcal{N}(0, \tau^2)$ :** maximiser la densité a posteriori conduit à la régression ridge avec $\lambda = \sigma^2 / (n\tau^2)$ ($1/3$ pour $\sigma = 1, n = 300, \tau = 0.1$).

<!--en:e504a23b-->
::: {.slide title="Banc d'essai en grande dimension : 200 caractéristiques, 300 exemples"}

<!--en:e315e401-->
[Protocole expérimental à partir de zéro]{.kicker}

<!--en:c46e546c-->
- **Repères de référence :** l'oracle $(\mathbf{w}^*, b^*)$ atteint $\frac{1}{2}\sigma^2 = 0.50$, tandis que le prédicteur constant $\mathbf{w} = \mathbf{0}$ subit $\frac{1}{2}(\|\mathbf{w}^*\|_2^2 + \sigma^2) = 1.50$.

<!--en:d7956d5f-->
::: {.slide title="Sans régularisation (λ = 0) contre loi a priori (λ = 1/3)"}

<!--en:89652da5-->
[Surapprentissage corrigé par la décroissance des poids]{.kicker}

<!--en:74f6b6bb-->
Pour $\sigma = 1.0, n = 300, \tau = 0.1$, la formule de la loi a priori gaussienne prescrit $\lambda = \sigma^2 / (n\tau^2) = 1 / (300 \times 0.01) = \frac{1}{3}$ :

<!--en:75036030-->
- **Sans pénalité ($\lambda = 0$) :** la perte d'entraînement chute à $\sim 0.25$ (bien sous le plancher de bruit de $0.50$), tandis que la perte de validation grimpe à $1.1$–$1.9$, sans faire mieux que le prédicteur constant trivial à $1.50$.

<!--en:0c756b35-->
- **Avec pénalité ($\lambda = 1/3$) :** la perte de validation se stabilise vers $0.75$–$1.05$ et $\|\hat{\mathbf{w}}\|_2 \approx 1.2$ demeure compacte.

<!--en:993f4194-->
::: {.slide title="Vue spectrale : rétrécissement dans la base propre de XᵀX/n"}

<!--en:680c30fc-->
[Pourquoi la décroissance des poids est un filtrage directionnel]{.kicker}

<!--en:ec37b8fe-->
- **Filtrage adapté à la variance :** préserve les directions bien déterminées ($\mu_j \gg \lambda$), amortit fortement les directions colinéaires bruitées ($\mu_j \ll \lambda$) et annule les directions du noyau ($\mu_j = 0$).

<!--en:665447b2-->
::: {.slide title="Visualiser le facteur de rétrécissement directionnel μ/(μ + λ)"}

<!--en:343e4f78-->
[Filtrage adapté à la variance]{.kicker}

<!--en:3c7644a3-->
- **Seuil à mi-puissance ($\mu_j = \lambda$) :** une direction propre dont la variance empirique des caractéristiques égale $\lambda$ voit son coefficient des moindres carrés réduit de moitié ($\frac{\mu_j}{\mu_j + \lambda} = \frac{1}{2}$).

<!--en:e3497bb9-->
- **Annulation du noyau ($\mu_j = 0$) :** toute direction non observée ($d > n$ ou caractéristiques exactement dupliquées) est ramenée identiquement à $0$.

<!--en:4ac8d736-->
- **Résolution des deux thermomètres :** pour $x_1 \approx x_2$, la direction somme $\mathbf{v}_+ = (1, 1)^\top/\sqrt{2}$ vérifie $\mu_+ \approx 2 \gg \lambda$ (préservée), tandis que la direction différence $\mathbf{v}_- = (1, -1)^\top/\sqrt{2}$ vérifie $\mu_- \approx 10^{-6} \ll \lambda$ (annulée, forçant $\hat{w}_1 \approx \hat{w}_2 \approx 1$).

<!--en:510ac963-->
::: {.slide title="Spectre et décomposition de l'erreur sur les 200 caractéristiques"}

<!--en:f29b11c5-->
[Où se loge l'erreur]{.kicker}

<!--en:6a2c0ce3-->
- **Élimination sélective du bruit :** environ $k \approx 55$ valeurs propres tombent sous $\lambda = 1/3$ ($\operatorname{df} \approx 127$) ; activer $\lambda = 1/3$ réduit l'erreur quadratique dans ces directions bruitées d'un facteur $2\times$–$6\times$.

<!--en:3f1b23b9-->
::: {.slide title="Pourquoi la SGD non régularisée culmine tôt : arrêt anticipé"}

<!--en:136eff50-->
[Dynamique spectrale de la descente de gradient]{.kicker}

<!--en:726e8dea-->
- **Vitesse gouvernée par les valeurs propres :** le long de $\mathbf{v}_j$, chaque pas contracte l'écart à $\hat{w}_{0,j}$ de $(1 - \eta\mu_j)$ ; après 1 époque ($15$ pas à $\eta = 0.05$), $\mu_j = 3.2$ a convergé à $93\%$ alors que $\mu_j = 0.04$ n'a convergé qu'à $3\%$.

<!--en:96c00333-->
- **L'arrêt anticipé comme filtre spectral :** s'arrêter après $T$ pas applique le filtre $1 - (1 - \eta\mu_j)^T \approx \mu_j / (\mu_j + 1/(\eta T))$, imitant la régression ridge sans pénalité.

<!--en:d03d2765-->
::: {.slide title="Implémentation concise : décroissance des poids dans l'optimiseur"}

<!--en:e9edcc83-->
[Groupes de paramètres et masques des frameworks]{.kicker}

<!--en:2b37fcbb-->
- **Exempter le biais :** l'optimiseur applique la décroissance aux poids tout en laissant le biais non pénalisé.

<!--en:ca7208b3-->
::: {.slide title="Ajuster les hyperparamètres quand l'EQM du framework omet 1/2"}

<!--en:40f83385-->
[Vérification de l'entraînement concis]{.kicker}

<!--en:a7b7a9a6-->
Comme l'EQM du framework omet le facteur $\frac{1}{2}$ sur la perte liée aux données, son gradient de données est doublé ($2\nabla L$), tandis que la décroissance des poids au niveau de l'optimiseur ajoute `wd` $\cdot\,\mathbf{w}$ directement au gradient sans passer par la perte :

<!--en:357f75db-->
- **Diviser `lr` par deux, doubler `wd` :** pour préserver à la fois le pas lié aux données $-\eta \nabla L$ et le facteur multiplicatif de décroissance par pas $(1 - \eta\lambda) = 1 - 0.05 \times \frac{1}{3} = 1 - \frac{1}{60}$, on fixe `lr = 0.025` ($\eta/2$) et `wd = 2 * lambd` ($2/3$).

<!--en:cc7c8950-->
- **Même solution :** l'exécution concise retrouve la même norme de poids $\|\hat{\mathbf{w}}\|_2 \approx 1.2$ ; son EQM de validation vaut le double de la perte obtenue à partir de zéro, soit exactement le facteur $\frac{1}{2}$ manquant.

<!--en:7dbe50c1-->
::: {.slide title="Vérification des acquis : lois a priori, rétrécissement et décroissance adaptative"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:807bdf5d-->
Résoudre ces trois questions :

<!--en:d05c6f63-->
1. **Coût du rétrécissement de la vérité :** dans le banc d'essai à 200 caractéristiques ($\|\mathbf{w}^*\|_2^2 = 2.0$, perte de validation en espérance $\frac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + 0.5$), quelle perte de validation subit $\mathbf{w} = 0.8\,\mathbf{w}^*$ ?

<!--en:6849d372-->
2. **Paramètres effectifs en $\lambda = \mu_j$ :** une matrice de design à $10$ caractéristiques a pour valeurs propres $\mu = 2.0$ ($5\times$), $0.5$ ($3\times$) et $0$ ($2\times$). Que vaut $\operatorname{df}(\lambda)$ en $\lambda = 0.5$ ?

<!--en:545920f3-->
3. **Décroissance découplée des poids (AdamW face à la pénalité $\ell_2$) :** si un optimiseur adaptatif préconditionne le gradient de chaque coordonnée par $a_j > 0$, comparer la mise à jour découplée $w_j \leftarrow (1 - \eta\lambda)w_j - \eta a_j \partial_{w_j} L$ à la mise à jour couplée $w_j \leftarrow w_j - \eta a_j (\partial_{w_j} L + \lambda w_j)$. Laquelle fait décroître tous les poids au même rythme indépendamment de $a_j$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:297edb21-->
1. Contracter $\mathbf{w}^*$ de $20\%$ donne $\frac{1}{2}\|(0.8 - 1)\mathbf{w}^*\|_2^2 + 0.5 = \frac{1}{2}(0.04)(2.0) + 0.5 = 0.54$ : seulement $0.04$ au-dessus du plancher oracle $0.50$, alors que l'ajustement non régularisé du bruit coûtait $> 0.70$.

<!--en:9e6a6bf3-->
2. $\operatorname{df}(0.5) = 5 \cdot \frac{2.0}{2.0 + 0.5} + 3 \cdot \frac{0.5}{0.5 + 0.5} + 2 \cdot \frac{0}{0 + 0.5} = 5(0.8) + 3(0.5) + 0 = 5.5$ paramètres effectifs sur $10$.

<!--en:300dc7f0-->
3. La **mise à jour découplée** (`AdamW`) contracte chaque poids du facteur uniforme $(1 - \eta\lambda)$ ; la mise à jour couplée contracte la coordonnée $j$ de $(1 - \eta a_j \lambda)$, sous-pénalisant les coordonnées aux forts gradients passés ($a_j \ll 1$).

<!--en:ba43a2dd-->
::: {.slide title="Résumé et points clés"}

<!--en:d018528e-->
[Résumé]{.kicker}

<!--en:5a8c4df5-->
| Point de vue sur la décroissance des poids | Formulation mathématique | Idée clé / mécanisme |

<!--en:9a18c861-->
| **Optimisation pénalisée** | $\min_{\mathbf{w}, b} L(\mathbf{w}, b) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$ | Borne la pente de Lipschitz $\|\mathbf{w}\|_2$ ; le biais $b$ n'est jamais pénalisé ; les caractéristiques doivent être centrées-réduites |

<!--en:d74fc69a-->
| **Pas multiplicatif de SGD** | $\mathbf{w} \leftarrow (1 - \eta\lambda)\mathbf{w} - \eta \nabla_{\mathbf{w}} L_{\mathcal{B}}$ | Contracte $\mathbf{w}$ vers $\mathbf{0}$ du facteur $1 - \eta\lambda$ à chaque pas avant d'appliquer le gradient des données |

<!--en:00b36fae-->
| **Géométrie des contraintes ($\ell_2$ et $\ell_1$)** | Sphère lisse $\|\mathbf{w}\|_2 \leq r$ face au losange $\|\mathbf{w}\|_1 \leq r$ | La régression ridge $\ell_2$ répartit le poids entre caractéristiques corrélées $(1,1)$ ; le Lasso $\ell_1$ touche les sommets sur les axes (parcimonie) |

<!--en:68a148ea-->
| **Loi a priori bayésienne MAP** | $w_j \sim \mathcal{N}(0, \tau^2),\, \epsilon \sim \mathcal{N}(0, \sigma^2) \Rightarrow \lambda = \frac{\sigma^2}{n\tau^2}$ | La pénalité optimale croît avec le rapport bruit sur signal $\sigma^2/\tau^2$ et décroît en $1/n$ |

<!--en:158b27bf-->
| **Rétrécissement spectral** | $\mathbf{v}_j^\top\hat{\mathbf{w}}_\lambda = \frac{\mu_j}{\mu_j + \lambda}(\mathbf{v}_j^\top\hat{\mathbf{w}}_0)$, $\operatorname{df}(\lambda) = \sum_j \frac{\mu_j}{\mu_j+\lambda}$ | Préserve les directions bien déterminées ($\mu_j \gg \lambda$) et étouffe le bruit mal conditionné ($\mu_j \ll \lambda$) |
