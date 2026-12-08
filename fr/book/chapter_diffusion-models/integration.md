<!--en:0962c676-->
# Échantillonnage par intégration

<!--en:86042f8f-->
Un réseau entraîné le long d'un chemin gaussien prédit, à chaque niveau de bruit $t \in [0, 1]$, la vitesse marginale $\mathbf{u}_t(\mathbf{x})$ (ou, de manière équivalente, le score $\nabla \log p_t(\mathbf{x})$). Pourquoi l'intégration à rebours de ce champ de vecteurs déterministe, depuis $\mathbf{x}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ en $t = 1$ jusqu'à $t = 0$, produit-elle des échantillons distribués selon $p_0$, avec les poids exacts des modes $0.5, 0.3, 0.2$ que manquaient les chaînes de Langevin à niveau de bruit fixe ?

<!--en:a7f344f8-->
Cette garantie découle de l'*équation de continuité* du transport de probabilité. Comme chaque nuage gaussien conditionnel $p_t(\mathbf{x} \mid \mathbf{x}_0)$ vérifie la conservation de la masse sous sa vitesse conditionnelle, la prise de moyenne selon $p(\mathbf{x}_0)$ montre que la densité marginale $p_t$ est transportée par la vitesse moyenne a posteriori $\mathbf{u}_t(\mathbf{x})$. :citet:`song2021score` ont formulé l'échantillonnage déterministe au moyen de cette *équation différentielle ordinaire (EDO) de flot de probabilité* (probability-flow ODE), tandis qu'à l'inverse :citet:`ho2020denoising` échantillonnaient à l'aide d'une chaîne de Markov inverse stochastique ; comme nous le montrerons, chaque pas ancestral de DDPM se décompose au premier ordre en un pas d'Euler de l'EDO de flot de probabilité suivi d'un pas de Langevin au niveau de bruit courant. Dans cette section, nous établissons ces deux échantillonneurs, exprimons l'EDO dans des coordonnées $(\bar{\mathbf{x}}, \bar\sigma)$ indépendantes du chemin et comparons les réseaux entraînés à l'oracle exact sur le mélange à trois modes.

<!--en:ee3537de-->
Chaque section s'exécutant comme un notebook autonome, la cellule ci-dessous reconstruit les éléments nécessaires issus de la :numref:`sec_diffusion-gaussian-paths` : le mélange à trois modes et deux de ses chemins, le chemin à préservation de variance (VP) et le chemin linéaire. Elle définit également les moyennes a posteriori exactes $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ du mélange en tout point et à tout niveau de bruit, que le code nomme `oracle`, comme à la section précédente. Elle réentraîne ensuite deux réseaux, un pour chaque échantillonneur de cette section : un modèle de vitesse sur le chemin linéaire pour le flot, et un modèle de bruit sur le chemin VP pour la chaîne de DDPM. La recette d'entraînement reprend celle de la section précédente avec deux fois moins de pas, vingt mille pas suffisant amplement. Pour s'en assurer, la cellule affiche la perte d'entraînement moyenne sur les mille derniers pas, à comparer aux planchers de la section précédente, soit environ $4.9$ pour la vitesse et $0.54$ pour le bruit. Les deux entraînements réunis prennent environ une minute sur un GPU.

<!--en:3322648f-->
Les deux pertes atteignent leur plancher : ni l'un ni l'autre des réseaux n'a plus grand-chose à apprendre de la régression. Déterminer à quel point ils s'approchent de l'oracle là où cela compte vraiment, c'est-à-dire sur les échantillons générés, fait l'objet de la dernière partie de cette section.

<!--en:f4c9350a-->
## Transport de la masse de probabilité

<!--en:c111e835-->
Commençons par examiner l'action d'un champ de vitesse sur une densité. Considérons un nuage de points distribués selon $p_t$ et laissons chaque point se déplacer pendant un court instant à la vitesse $\mathbf{u}_t(\mathbf{x})$ correspondant à sa position. Aucun point n'étant créé ni détruit, la densité en $\mathbf{x}$ ne peut varier qu'à hauteur de la masse entrante diminuée de la masse sortante. La masse traversant une petite fenêtre par unité de temps est égale au produit de la densité par la vitesse, $p_t \mathbf{u}_t$. Ce que ce flux emporte hors d'une petite boîte entourant $\mathbf{x}$, en bilan net et par unité de volume, correspond à sa divergence $\nabla \cdot (p_t \mathbf{u}_t) = \sum_i \partial (p_t u_{t,i}) / \partial x_i$, et la densité locale diminue exactement à ce rythme. C'est l'*équation de continuité* de la mécanique des fluides :

<!--en:43d1a915-->
Lorsqu'une densité et un champ vérifient cette équation, des points qui suivent le champ conservent à chaque instant la densité du chemin, en avançant comme en reculant dans le temps. La vitesse marginale de la :numref:`sec_diffusion-gaussian-paths` la vérifie-t-elle conjointement avec $p_t$ ?

<!--en:6d8a6d00-->
Prenons d'abord un seul point propre $\mathbf{x}_0$. Ses versions bruitées forment le nuage gaussien $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$, et chaque point du nuage se déplace à la vitesse conditionnelle $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$, où $\boldsymbol\epsilon = (\mathbf{x} - \alpha_t \mathbf{x}_0)/\sigma_t$ est le bruit qui l'a placé en $\mathbf{x}$. Ce champ, notons-le $\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)$, transporte correctement ce nuage individuel : un point qui conserve son bruit $\boldsymbol\epsilon$ se trouve à chaque instant en $\alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$, soit un tirage issu du nuage, de sorte que le nuage et son champ vérifient l'équation de continuité. Or la densité marginale $p_t$ est la moyenne de ces nuages sur les données, et l'équation de continuité est linéaire par rapport à la densité ; prendre la moyenne des équations associées aux nuages fournit donc une équation pour $p_t$ dont le membre de droite contient le flux de masse moyenné. D'après la formule de Bayes, $p(\mathbf{x}_0)\, p_t(\mathbf{x} \mid \mathbf{x}_0) = p_t(\mathbf{x})\, p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$, si bien que ce flux s'écrit

<!--en:bc73525b-->
L'espérance a posteriori au terme intermédiaire n'est autre que la définition même de la vitesse marginale. Ainsi, la masse que l'ensemble des nuages transporte à travers $\mathbf{x}$ est égale au produit de la densité locale par la vitesse marginale, et $p_t$ et $\mathbf{u}_t$ vérifient l'équation de continuité. Les échantillonneurs des sections suivantes reposent sur ce résultat. La :numref:`sec_mdl-flow-matching-transport` en établit la démonstration sous les hypothèses de régularité requises.

<!--en:3115aed0-->
On pourrait objecter que des vitesses moyennées ne produisent pas des trajectoires moyennées, et cette objection est fondée. Les chemins conditionnels (des segments de droite sur le chemin linéaire) passent par tout point à tout instant et se croisent partout, tandis que deux trajectoires d'un même champ ne se rencontrent jamais au même instant, puisqu'un point ne possède qu'une seule vitesse à un instant donné. Un échantillon qui suit $\mathbf{u}_t$ ne suit donc aucun chemin conditionnel. La :numref:`fig_diffusion-crossing-paths` trace ces deux familles de courbes pour un mélange de deux gaussiennes en dimension un : le bruit tracé en orange est associé à un point propre du mode de droite, mais sa trajectoire aboutit dans le mode de gauche. Le raisonnement qui précède ne porte nullement sur les trajectoires individuelles ; il affirme que le champ reproduit la *densité* à chaque instant, et la densité est tout ce dont un échantillonneur a besoin.

<!--en:90fccf45-->
![Chemins conditionnels et trajectoires sur le chemin linéaire, pour un mélange de deux gaussiennes en dimension un. Le temps s'écoule des données en $t = 0$ (en bas) vers le bruit en $t = 1$ (en haut), et le dégradé représente la densité $p_t$. (a) Les chemins conditionnels de neuf paires formées d'un point propre $\mathbf{x}_0$ (croix) et d'un bruit $\boldsymbol\epsilon$ (disque) sont des droites qui se croisent. (b) Les trajectoires du champ marginal $\mathbf{u}_t$ issues de ces neuf mêmes bruits ne se rencontrent jamais. Le bruit orange aboutit dans le mode de droite le long de son chemin conditionnel, mais dans le mode de gauche le long de sa trajectoire.](../img/mdl-diffusion-crossing-paths.svg)

<!--en:d2dd39ce-->
Voilà qui répond à notre question initiale. Résolu exactement, le flot ne peut pas se tromper sur les poids des modes, puisqu'il conserve la masse à chaque instant : la moitié du bruit doit aboutir dans le mode de poids un demi. Les chaînes de Langevin auraient maintenu la distribution des données invariante une fois atteinte, mais rien ne les y transportait à travers les vallées. L'échelle à recuit franchissait ces vallées à ses niveaux grossiers, là où le bruit les comble, mais le nombre de niveaux et de pas nécessaires restait à deviner. Le flot part quant à lui d'une densité connue, la loi normale centrée réduite, et la transporte vers les données avec une garantie théorique. Deux sources d'erreur subsistent néanmoins : nos pas ne font qu'approcher la solution exacte, et notre réseau ne fait qu'approcher le champ. La suite de la section mesure ces deux effets.

<!--en:86fa4127-->
L'échantillonneur tire donc $\mathbf{x}$ selon $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ et résout l'équation différentielle ordinaire

<!--en:62728969-->
À chaque instant, sa solution est un tirage selon $p_t$, et en $t = 0$ un tirage selon la distribution des données. :citet:`song2021score` l'ont baptisée *EDO de flot de probabilité* (:numref:`sec_mdl-probability-flow-ode`). Plus aucun aléa n'intervient après l'instant initial : tout le caractère aléatoire d'un échantillon réside dans son point de départ.

<!--en:8090c07d-->
## Méthode d'Euler sur l'EDO de flot de probabilité

<!--en:5d08d962-->
Une EDO se résout numériquement par une succession de petits pas rectilignes. La *méthode d'Euler* (:numref:`sec_mdl-euler-runge-kutta`) découpe l'intervalle de temps allant de $1$ à $0$ en $K$ pas égaux et, à chacun d'eux, déplace le point en sens inverse de la vitesse : $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/K$ aux instants $t = 1, 1 - 1/K, \ldots, 1/K$. De combien de pas le flot a-t-il besoin ? Il est difficile de raisonner directement sur des données quelconques ; partons donc d'un cas où la réponse est immédiate avant de complexifier progressivement, comme le font :citet:`Nakkiran.Bradley.Zhou.ea.2025`.

<!--en:95c35aa1-->
### D'un point unique à la moyenne des données

<!--en:4e3536d0-->
Supposons les données réduites à un unique point $\mathbf{x}_0$. Sur le chemin linéaire ($\alpha_t = 1 - t$, $\sigma_t = t$), un point $\mathbf{x}$ à l'instant $t$ porte le bruit $\boldsymbol\epsilon = (\mathbf{x} - (1 - t)\mathbf{x}_0)/t$ et se déplace à la vitesse $\boldsymbol\epsilon - \mathbf{x}_0 = (\mathbf{x} - \mathbf{x}_0)/t$. Chaque trajectoire est une droite convergeant vers $\mathbf{x}_0$ à vitesse constante, et un seul pas d'Euler de longueur unité, $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_1(\mathbf{x}) = \mathbf{x}_0$, est exact. Avec deux points de données, le champ devient la moyenne pondérée par les probabilités a posteriori de deux champs rectilignes de ce type, et les trajectoires s'incurvent là où la loi a posteriori bascule d'un point à l'autre (:numref:`subsec_mdl-fm-two-point`).

<!--en:9efebc2a-->
Toute distribution peut être vue comme un mélange de masses ponctuelles, et ses trajectoires s'incurvent partout où la loi a posteriori demeure indécise. Or en $t = 1$, elle est totalement indécise. Un point de bruit pur ne livre aucune information sur le point propre dont il est issu, de sorte que la loi a posteriori se confond avec la loi a priori et

<!--en:bfa66923-->
Un unique pas d'Euler de longueur unité envoie par conséquent tout point de départ sur la moyenne des données. Pour notre mélange, nous pouvons prédire le résultat avant même d'exécuter le moindre code : $0.5\,(-2.5, -1.5) + 0.3\,(2.5, -1.5) + 0.2\,(0, 2.5) = (-0.5, -0.7)$, un point situé au beau milieu des modes, à plus de quatre écarts-types du plus proche. Pour observer l'effet d'un nombre accru de pas, nous appliquons la méthode d'Euler au champ exact du mélange sur le chemin linéaire, `mix.velocity`, à partir de cinq points de départ fixés – l'origine et quatre points situés à une distance $1.5$ de celle-ci – en effectuant un, dix et cent pas.

<!--en:29bfa2e1-->
La colonne à un pas confirme la prédiction : les cinq départs atterrissent tous en $(-0.50, -0.70)$, là où ne se trouve aucune donnée. Dix pas suffisent déjà à placer chaque départ au cœur d'un mode, à moins de $0.2$ environ du point final atteint en cent pas, et systématiquement du côté intérieur, plus près de la moyenne globale des données ; les pas grossiers conservent ainsi une légère trace de l'erreur à un pas. Examinons maintenant *quel* mode chaque point de départ rejoint. L'origine, le départ situé en dessous et celui situé à sa gauche aboutissent tous trois dans le mode le plus lourd, le départ de droite dans le mode de droite, et celui du haut dans le mode supérieur. C'est la conservation de la masse à l'œuvre : la moitié de la loi normale centrée réduite devant finir dans le mode de poids un demi, ce mode capte le bassin de départs le plus vaste, qui englobe ici le centre de la gaussienne. Les points d'arrivée ne s'accumulent pas non plus aux centres des modes : l'origine aboutit en $(-1.98, -1.30)$, à environ un écart-type du centre de son mode. Le flot définit une application déterministe du bruit vers les données, où chaque point de départ produit son propre échantillon.

<!--en:b4103b81-->
### Des coordonnées communes à tous les chemins

<!--en:8f2bb8b1-->
Des pas d'Euler en $t$ dépendent fortement du chemin choisi. Sur le chemin VP, le niveau de bruit vaut encore $\sigma_t = 0.96$ en $t = 0.5$ et n'est descendu qu'à $0.32$ en $t = 0.1$ (:numref:`sec_diffusion-gaussian-paths`) : la première moitié du temps ne retire presque aucun bruit, tandis que les deux tiers du bruit disparaissent au cours des deux cinquièmes suivants. Comme un pas d'Euler en $t$ avance au rythme observé à son point de départ, un grand pas sur une telle courbe commet une erreur considérable (exercice :exref:`ex_integration-coordinates`). L'échantillonneur de notre bibliothèque effectue donc ses pas dans un système de coordonnées où tous les chemins gaussiens prennent la même forme. Divisons le chemin par $\alpha_t$ :

<!--en:d911a327-->
Dans ces coordonnées, les données conservent leur échelle et seul le bruit croît, de $\bar\sigma = 0$ au niveau des données jusqu'à $\bar\sigma = \infty$ pour le bruit pur. Tout chemin se ramène ainsi au chemin à explosion de variance (VE) de la :numref:`sec_diffusion-gaussian-paths`, celui-là même que descendait l'échelle à recuit, et $\bar\sigma$ en mesure le niveau de bruit. :citet:`Karras.Aittala.Aila.ea.2022` échantillonnent tous les chemins de cette manière. Ici, la barre supérieure désigne la division par $\alpha_t$, et non le carré qu'elle représente dans la notation $\bar\alpha_t = \alpha_t^2$ de DDPM (:numref:`tab_diffusion-notation`). Le long d'un chemin conditionnel, $\bar{\mathbf{x}}$ évolue en ligne droite en fonction de $\bar\sigma$ avec une pente égale à $\boldsymbol\epsilon$. Le champ marginal est la moyenne a posteriori de ces pentes, autrement dit la prédiction du bruit :

<!--en:c97c14fa-->
Prendre l'espérance a posteriori de la première équation donne $\bar{\mathbf{x}}_t = \hat{\mathbf{x}}_0 + \bar\sigma_t \hat{\boldsymbol\epsilon}$, si bien qu'un pas d'Euler descendant de $\bar\sigma_t$ à $\bar\sigma_s$ s'écrit $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon} = \hat{\mathbf{x}}_0 + \bar\sigma_s \hat{\boldsymbol\epsilon}$ ; en multipliant par $\alpha_s$, nous obtenons

<!--en:15fd5d90-->
Un pas prédit ainsi le point propre et le bruit, puis les recombine au niveau de bruit suivant. La :numref:`sec_diffusion-samplers` retrouvera cette règle de mise à jour sous le nom de DDIM. Sur le chemin linéaire, elle coïncide exactement avec le pas d'Euler en $t$, comme on le vérifie en substituant $\mathbf{x}_t = (1 - t)\hat{\mathbf{x}}_0 + t\hat{\boldsymbol\epsilon}$ dans $\mathbf{x}_t - (t - s)(\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0)$. Sur d'autres chemins, il s'agit d'une méthode distincte : lorsque les données se réduisent à un point unique, elle est exacte quelle que soit la longueur du pas, là où le pas d'Euler en $t$ sur le chemin VP décrit plus haut s'écarte fortement de la trajectoire (exercice :exref:`ex_integration-coordinates`).

<!--en:df5a835b-->
La fonction `ode_sample` exécute ces pas le long d'une suite de niveaux $\bar\sigma$, calculée par `sigma_bars` à partir de la grille temporelle en $t$ du chemin. Au niveau du bruit pur, $\bar\sigma$ est infini et $\bar{\mathbf{x}}$ n'est pas défini, mais le pas ne requiert que $\hat{\mathbf{x}}_0$ et $\hat{\boldsymbol\epsilon}$, que le prédicteur évalue directement à partir du bruit lui-même ; le premier pas démarre donc directement depuis $\mathbf{x}$.

<!--en:e100c2ed-->
Un échantillonneur a besoin de $\hat{\mathbf{x}}_0$ et $\hat{\boldsymbol\epsilon}$ pour tout couple $(\alpha, \sigma)$, et `make_pred` transforme n'importe quel réseau entraîné en un tel prédicteur. Dans cette section, chaque réseau opère sur son propre chemin, de sorte que `make_pred` se contente de convertir sa prédiction en la paire recherchée. Dans les sections ultérieures, nous ferons tourner un réseau sur la grille d'un autre chemin ; `make_pred` déterminera alors d'abord l'instant du propre chemin du réseau ayant le même log-SNR (par dichotomie dans `time_at`), puis remettra le point à l'échelle correspondante. Un modèle de bruit présente toutefois un angle mort : au bruit pur, $\alpha = 0$, le point propre $\hat{\mathbf{x}}_0 = (\mathbf{x} - \sigma\hat{\boldsymbol\epsilon})/\alpha$ n'est pas défini, ce qui empêche un modèle de bruit d'amorcer un échantillonneur sur le chemin linéaire ; sur le chemin VP, en revanche, $\alpha$ demeure strictement positif, voisin de $0.007$ en $t = 1$, et c'est là que nous l'utilisons.

<!--en:fcd347d3-->
### Le champ appris

<!--en:7d579c3a-->
Le réseau de vitesse entraîné se comporte-t-il comme le champ exact, atterrissant sur la moyenne des données après un seul pas et dans les modes après dix pas ? Nous l'exécutons à partir de $2{,}000$ départs tirés selon la loi normale centrée réduite, pour un, dix et cent pas de `ode_sample`. Deux lignes supplémentaires éclairent la lecture des chiffres : $2{,}000$ tirages issus directement des données (les points gris de la figure) et l'oracle effectuant les dix mêmes pas depuis les mêmes points de départ. Enfin, la cellule compare `ode_sample` muni de l'oracle à la boucle d'Euler explicite utilisant `mix.velocity` : sur le chemin linéaire, les deux effectuent des pas identiques et doivent donc coïncider aux erreurs d'arrondi près.

<!--en:19ba1928-->
Un seul pas ramène tous les points initiaux sur la moyenne des données $\approx (-0.5, -0.7)$ (à une petite erreur d'approximation du réseau de quelques centièmes près en $t = 1$). Dix pas d'Euler séparent bien les trois modes avec des poids proches de $0.5, 0.3, 0.2$, mais laissent $\approx 3\%$ de points égarés (contre de $1.1\%$ à $1.5\%$ pour les vraies données) et resserrent légèrement la dispersion intra-mode ($0.45$ contre de $0.48$ à $0.49$). Exécuter 10 pas d'Euler avec l'oracle exact `oracle` donne les mêmes poids de modes (à $0.003$ près) et une dispersion de $0.46$. Le champ exact contractant les modes presque autant que le réseau, ce resserrement provient du solveur numérique. Les points égarés ont quant à eux une double origine : l'oracle en laisse de $2\%$ à $3\%$, soit plus que les données mais moins que le réseau, de sorte que le solveur et le réseau y contribuent tous deux. Avec 100 pas d'Euler, le réseau appris reproduit la proportion de points égarés ($\approx 1.3\%$), la dispersion et les poids des modes des vraies données à l'erreur de Monte-Carlo près, tandis que `ode_sample` appliqué à l'oracle exact coïncide avec la boucle d'Euler explicite à l'exactitude de la virgule flottante simple précision ($10^{-4}$) près.

<!--en:0dd21ccd-->
## La chaîne ancestrale et l'EDS inverse

<!--en:134342a1-->
DDPM échantillonne autrement : il parcourt la chaîne inverse de la :numref:`fig_diffusion-forward-reverse`, un pas bruité à la fois, de $t = 1$ jusqu'à $t = 0$. Pourquoi une telle succession de pas bruités fonctionne-t-elle, et quel lien entretient-elle avec le flot ?

<!--en:1292cc6b-->
### Le pas ancestral

<!--en:6cde4c64-->
L'inversion d'un petit pas direct est presque gaussienne :cite:`sohl2015deep`, et conditionnellement au point propre elle est exactement gaussienne. Pour $s < t$, la formule de Bayes rend $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ proportionnelle au produit de deux densités gaussiennes en $\mathbf{x}_s$ – le pas direct $q(\mathbf{x}_t \mid \mathbf{x}_s)$ et le bruitage $q(\mathbf{x}_s \mid \mathbf{x}_0)$ – si bien qu'il s'agit d'une loi gaussienne dont la moyenne est linéaire en $\mathbf{x}_t$ et $\mathbf{x}_0$. Le pas de Ho et al. remplace $\mathbf{x}_0$ par $\hat{\mathbf{x}}_0$ dans cette moyenne et injecte un bruit frais de variance $\beta = 1 - \alpha_t^2/\alpha_s^2$, égale à celle qu'ajoute le pas direct de $s$ à $t$. On le qualifie d'*ancestral* parce que chaque $\mathbf{x}_s$ est tiré sachant son parent $\mathbf{x}_t$, à l'image de l'échantillonnage ancestral dans un modèle graphique. Sur le chemin VP, en substituant $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ ainsi que le score $\nabla \log p_t = -\hat{\boldsymbol\epsilon}/\sigma_t$ dans la moyenne puis en simplifiant, le pas s'écrit

<!--en:24bff9d3-->
S'agit-il d'un nouvel échantillonneur ou du précédent auquel on aurait ajouté du bruit ? Il est éclairant de développer $1/\sqrt{1 - \beta} \approx 1 + \beta/2$ en ne conservant que les termes du premier ordre en $\beta$, accompagnés du bruit $\sqrt\beta\, \mathbf{z}$. Le pas se scinde alors en deux contributions :

<!--en:5444b49e-->
Le terme entre crochets correspond au pas de Langevin $\mathbf{x} \leftarrow \mathbf{x} + \frac{h}{2} \nabla \log p + \sqrt{h}\, \boldsymbol\xi$ de la :numref:`sec_diffusion-denoising`, appliqué avec le pas $h = \beta$ à la densité $p_t$ : il laisse $p_t$ invariante et ramène les points égarés vers elle. Le second terme est un pas d'Euler de l'EDO de flot de probabilité de $t$ vers $s$. Sur le chemin VP, en effet, la vitesse marginale vaut $\mathbf{u}_t = -\tfrac12 \beta(t)\, (\mathbf{x} + \nabla \log p_t)$ : c'est l'identité score-vitesse de la :numref:`sec_diffusion-gaussian-paths` avec $\dot\alpha_t/\alpha_t = -\beta(t)/2$ et $\alpha_t^2 + \sigma_t^2 = 1$. Ici, $\beta(t) = 0.1 + 19.9\, t$ désigne le taux du calendrier VP, et sur un petit intervalle on a $\beta \approx \beta(t)\, (t - s)$. Le pas d'Euler allant de $t$ à $s$ déplace donc le point de $-(t - s)\, \mathbf{u}_t = \tfrac12 \beta(t)\, (t - s)\, (\mathbf{x}_t + \nabla \log p_t) \approx \tfrac{\beta}{2} (\mathbf{x}_t + \nabla \log p_t)$, ce qui redonne exactement le second terme. Un pas ancestral se compose ainsi d'un pas de flot et d'une correction de Langevin au niveau de bruit courant. La chaîne accomplit le même transport que l'EDO, tandis que sa composante de Langevin rappelle les points vers $p_t$, ce qui peut corriger une partie des erreurs commises plus tôt ; la :numref:`sec_diffusion-samplers` mesure dans quelle mesure cet effet joue en pratique, et la :numref:`fig_diffusion-two-samplers` y représente côte à côte des trajectoires déterministes et bruitées issues des mêmes points de départ.

<!--en:12dbc865-->
### L'EDS inverse

<!--en:46c430fc-->
En temps continu, ce retournement devient exact. Aucun code de cette section n'a besoin de passer à cette limite, mais la littérature formule volontiers ses échantillonneurs dans ce formalisme, qui mérite donc d'être présenté brièvement. Une *équation différentielle stochastique* (EDS) $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{W}$ est une écriture condensée désignant la limite, lorsque $\Delta t \to 0$, des pas discrets

<!--en:65baf2b6-->
composés d'une *dérive* déterministe $\mathbf{f}$ et d'un bruit gaussien dont la variance croît proportionnellement au pas de temps. La chaîne directe de DDPM est un pas de cette forme avec $\Delta t = 1/T$, $\mathbf{f} = -\tfrac12 \beta(t)\, \mathbf{x}$ et $g^2 = \beta(t)$, puisque $\sqrt{1 - \beta_k} \approx 1 - \beta_k/2$ et $\beta_k \approx \beta(t)\, \Delta t$. :citet:`Anderson.1982` a démontré qu'un tel processus s'inverse, de $t = 1$ vers $t = 0$, au moyen des pas $\mathbf{x} \leftarrow \mathbf{x} - [\mathbf{f} - g^2 \nabla \log p_t(\mathbf{x})]\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}$ dans la limite $\Delta t \to 0$ : à cette limite, ces pas possèdent exactement les mêmes lois marginales $p_t$ que le processus direct. Les articles écrivent ce processus retourné sous la forme d'une EDS parcourue à rebours dans le temps :

<!--en:82da04d9-->
où $d\bar{\mathbf{W}}$ représente le bruit frais injecté à chaque pas rétrograde. Pourquoi l'EDS inverse et l'EDO de flot partagent-elles les mêmes lois marginales ? Leurs pas rétrogrades diffèrent de $\tfrac12 g^2 \nabla \log p_t\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}$, ce qui n'est autre qu'un pas de Langevin de taille $h = g^2 \Delta t$ sur $p_t$, lequel laisse $p_t$ invariante : nous retrouvons en temps continu la décomposition du pas ancestral. Sur le chemin VP, l'EDO figurant à droite a pour champ $\mathbf{u}_t = -\tfrac12 \beta(t)\, (\mathbf{x} + \nabla \log p_t)$, soit l'EDO de flot de probabilité de l':eqref:`eq_diffusion-flow-ode` associée à ce chemin. Les pas inversés s'écrivent $\mathbf{x} + \tfrac12 \beta(t) \Delta t\, \mathbf{x} + \beta(t) \Delta t\, \nabla \log p_t + \sqrt{\beta(t) \Delta t}\, \mathbf{z}$, ce qui correspond au développement du pas ancestral pour $\beta = \beta(t)\, \Delta t$ : au premier ordre, la chaîne ancestrale est la discrétisation la plus simple de l'EDS inverse, à savoir le schéma d'Euler-Maruyama (:numref:`sec_mdl-euler-maruyama`). Entre l'EDO, qui n'ajoute aucun bruit, et l'EDS s'étend toute une famille d'échantillonneurs partageant les mêmes lois marginales : plus un échantillonneur injecte de bruit, plus le terme de score dans sa dérive doit être fort pour compenser l'étalement supplémentaire (:numref:`sec_mdl-time-reversal`, :numref:`fig_mdl-dyn-lambda-family`).

<!--en:7cf3032f-->
La fonction `ancestral_sample` exécute le pas exact – et non son développement au premier ordre – sur n'importe quel chemin et avec tout prédicteur `pred(x, alpha, sigma) -> (x0, eps)`. Elle se déplace vers la moyenne de $\mathbf{x}_s$ sachant $\mathbf{x}_t$ et $\hat{\mathbf{x}}_0$, puis ajoute un bruit de variance $\sigma_t^2 - (\alpha_t/\alpha_s)^2 \sigma_s^2$, égale à celle du pas direct de $s$ à $t$ (qui vaut $\beta$ sur le chemin VP).

<!--en:77c5d3dd-->
Nous exécutons deux cents pas de cette chaîne avec le modèle de bruit, en partant des $2{,}000$ mêmes points initiaux que pour le flot. Ho et al. utilisaient mille pas pour des images ; dans le plan, deux cents suffisent largement.

<!--en:a12f50ed-->
La chaîne retrouve les trois modes avec les bons poids, à l'erreur d'échantillonnage sur $2{,}000$ points près, et sa proportion de points égarés demeure inférieure ou égale à environ un pour cent, tout comme celle du flot à cent pas.

<!--en:05668a05-->
## Échantillons issus des deux échantillonneurs

<!--en:33d87545-->
Jusqu'ici, chaque échantillonneur n'a été exécuté qu'une seule fois sur $2{,}000$ points, un effectif trop modeste pour distinguer une erreur du réseau des fluctuations du tirage. Comparons à présent le réseau et l'oracle dans des conditions rigoureusement identiques : $20{,}000$ points de départ, deux cents pas ancestraux du modèle de bruit et cent pas d'Euler du modèle de vitesse, chaque exécution étant répétée en remplaçant le réseau par `oracle` à partir des mêmes départs et, pour la chaîne, avec les mêmes tirages de bruit injectés. Tout écart entre la ligne d'un réseau et celle de son oracle est alors imputable au seul réseau. À cette taille d'échantillon, l'erreur-type sur le poids d'un mode est d'environ $0.0035$. La cellule compte également les points de départ que le réseau et l'oracle envoient vers des modes différents.

<!--en:294cc471-->
Dans les deux échantillonneurs, le réseau entraîné et l'oracle exact n'envoient que de $0.2\%$ à $0.5\%$ des 20 000 points initiaux vers des modes différents, et chaque poids de mode produit par le réseau se situe à moins de $0.004$ de celui de l'exécution appariée de l'oracle (soit de l'ordre de l'erreur-type binomiale $\approx 0.0035$). Les deux échantillonneurs reproduisent également la dispersion des vraies données (à $0.01$ près) ainsi que leur fraction de points égarés ($\approx 1.1\%$, la queue gaussienne au-delà de $3s$).

<!--en:04b63e24-->
À raison de 100 à 200 pas sur ce mélange, l'EDO déterministe et la chaîne ancestrale stochastique atteignent une exactitude distributionnelle pratiquement identique. Elles se distinguent en revanche par leurs propriétés structurelles : l'EDO de flot de probabilité définit une bijection déterministe et inversible entre le bruit $\mathbf{x}_1$ et la donnée $\mathbf{x}_0$, autorisant l'interpolation latente et l'évaluation exacte de la vraisemblance, tandis que la chaîne ancestrale injecte un bruit de Langevin susceptible d'amortir les erreurs de discrétisation ou de score le long de la trajectoire (:numref:`sec_diffusion-samplers`). Le :numref:`tab_diffusion_models` récapitule la façon dont les principaux modèles génératifs de ce chapitre associent un chemin, une cible et un échantillonneur.

<!--en:7f7788bc-->
:Les modèles de ce chapitre : la cible et le chemin servant à entraîner le réseau, ainsi que l'échantillonneur générant les données.

<!--en:49e62904-->
| modèle | cible et chemin | échantillonneur | section |

<!--en:ba306d9b-->
| modèle de score par débruitage | le score $-\boldsymbol\epsilon/\sigma$, à un seul niveau | dynamique de Langevin | :numref:`sec_diffusion-denoising` |

<!--en:10c9ea6d-->
| réseau de score conditionné par le bruit | le score à chaque palier d'une échelle sur le chemin VE, pondéré par $\tilde\sigma^2$ | dynamique de Langevin avec recuit | :numref:`sec_diffusion-gaussian-paths` |

<!--en:722fa829-->
| DDPM | $\boldsymbol\epsilon$ sur le chemin VP | la chaîne ancestrale ou l'EDO de flot de probabilité | :numref:`sec_diffusion-gaussian-paths`, ici |

<!--en:b4f11a93-->
| flow matching, flot rectifié | $\boldsymbol\epsilon - \mathbf{x}_0$ sur le chemin linéaire | pas d'Euler sur l'EDO de flot de probabilité | :numref:`sec_diffusion-gaussian-paths`, ici |

<!--en:23f12ad9-->
| prédiction de $\mathbf{v}$ | $\mathbf{v}$ sur le chemin cosinus | l'un ou l'autre | :numref:`sec_diffusion-gaussian-paths`, :numref:`sec_diffusion-design-space` |

<!--en:7a36f1cc-->
| EDM | le point propre sur le chemin VE, remis à l'échelle selon le niveau de bruit | un solveur du second ordre de l'EDO de flot de probabilité | :numref:`sec_diffusion-samplers`, :numref:`sec_diffusion-design-space` |

<!--en:c622172e-->
Dans la :numref:`sec_diffusion-images`, nous passons de deux dimensions à des images $28 \times 28$, pour lesquelles aucun oracle exact n'est disponible et où chaque évaluation de fonction exige une passe avant à travers un U-Net convolutif.

<!--en:30ac03ff-->
## Résumé

<!--en:5d8ea303-->
La vitesse marginale $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon \mid \mathbf{x}_t = \mathbf{x}]$ vérifie l'équation de continuité $\partial_t p_t + \nabla \cdot (p_t \mathbf{u}_t) = 0$ conjointement avec la densité marginale $p_t$, de sorte que l'intégration de l'EDO de flot de probabilité $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ de $t = 1$ à $t = 0$ transporte $\mathcal{N}(\mathbf{0}, \mathbf{I})$ sur $p_0$ tout en préservant les poids des modes. Bien qu'un unique pas d'Euler de $t = 1$ à $t = 0$ projette chaque point de départ sur la moyenne des données $\mathbb{E}[\mathbf{x}_0]$, le passage aux coordonnées remises à l'échelle $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$ et $\bar\sigma = \sigma_t/\alpha_t$ ramène tout chemin gaussien à l'EDO commune $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$, dont le pas d'Euler s'écrit $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$. Au premier ordre en la variance du pas $\beta$, le pas ancestral stochastique de DDPM se décompose en ce pas d'Euler du flot de probabilité additionné d'un pas de Langevin sur $p_t$, ce qui correspond à une discrétisation d'Euler-Maruyama de l'EDS inverse d'Anderson.

<!--en:2294243a-->
## Exercices

<!--en:0c014eac-->
1. **Un pas dans deux systèmes de coordonnées.**
    1. Sur le chemin linéaire, montrez que le pas $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$ est égal au pas d'Euler $\mathbf{x}_t - (t - s)\, \mathbf{u}_t(\mathbf{x}_t)$ en $t$.
    1. Supposons les données réduites au seul point $\mathbf{x}_0 = \mathbf{0}$, sur un chemin gaussien quelconque. Montrez que $\hat{\boldsymbol\epsilon} = \mathbf{x}/\sigma_t$, que la trajectoire exacte passant par $\mathbf{x}_t$ s'écrit $\mathbf{x}_s = (\sigma_s/\sigma_t)\, \mathbf{x}_t$, et que le pas de la première question la suit exactement pour tout $s < t$.
    1. Sur le chemin VP, la vitesse marginale associée à cette donnée est $\mathbf{u}_t(\mathbf{x}) = (\dot\sigma_t/\sigma_t)\, \mathbf{x}$, avec $d\sigma_t^2/dt = \beta(t)\, \alpha_t^2$ et $\beta(t) = 0.1 + 19.9\, t$. Effectuez un seul pas depuis $t = 0.5$, où $\alpha_t \approx 0.28$ et $\sigma_t \approx 0.96$, jusqu'à $s = 0.1$, où $\sigma_s \approx 0.32$. Par quel facteur le pas d'Euler en $t$ multiplie-t-il $\mathbf{x}$, et par quel facteur devrait-il le multiplier ? Qu'est-ce que cela suggère quant au choix des coordonnées dans lesquelles un échantillonneur disposant de peu de pas doit opérer ?
   :exlabel:`ex_integration-coordinates`

<!--en:ef6c7b02-->
1. **Le pas ancestral au premier ordre pour des données gaussiennes.** ● Supposons les données distribuées selon $\mathcal{N}(\mathbf{0}, v_0 \mathbf{I})$, de sorte que sur le chemin VP on ait $p_t = \mathcal{N}(\mathbf{0}, v_t \mathbf{I})$ avec $v_t = \alpha_t^2 v_0 + \sigma_t^2$.
    1. Montrez qu'un pas ancestral de l':eqref:`eq_diffusion-ancestral-score` allant de $t$ à $s$, muni du score exact et de $\beta = 1 - \alpha_t^2/\alpha_s^2$, envoie $p_t$ sur $\mathcal{N}\big(\mathbf{0}, (v_s + \delta)\mathbf{I}\big)$ avec $\delta = \beta^2 (1/v_t - 1)/(1 - \beta)$.
    1. Pour quelles données ce pas est-il exact ? La variance obtenue est-elle trop grande ou trop petite pour des données plus étroites que la loi normale centrée réduite, telles qu'une composante du mélange de variance $v_0 = 0.25$ ?
    1. Comment l'erreur accumulée le long de la chaîne évolue-t-elle lorsque la grille est raffinée en deux fois plus de pas, chacun ayant une variance $\beta$ réduite environ de moitié ?
   :exlabel:`ex_gaussian-paths-ancestral-first-order`

<!--en:62048611-->
1. **Taille de pas et retournement gaussien.** ● La chaîne ancestrale utilise des transitions gaussiennes, justifiées pour de petits pas. Cet exercice quantifie ce que signifie « petit ». Notons $\sigma_{t|s}^2 = \sigma_t^2 - (\alpha_t/\alpha_s)^2 \sigma_s^2$ la variance du pas direct allant de $s$ à $t > s$.
    1. Montrez que la transition inverse exacte est le mélange $q(\mathbf{x}_s \mid \mathbf{x}_t) = \mathbb{E}_{\mathbf{x}_0 \mid \mathbf{x}_t}\big[q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)\big]$ et que sa matrice de covariance vaut $\tau^2 \mathbf{I} + c^2\, \textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]$, où $\tau^2 = \sigma_{t|s}^2 \sigma_s^2/\sigma_t^2$ désigne la variance de $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ et $c = \alpha_s \sigma_{t|s}^2/\sigma_t^2$ le coefficient de $\mathbf{x}_0$ dans sa moyenne.
    1. En dimension un, supposons que les données prennent les valeurs $\pm 1$ avec probabilité égale, et fixons $x_t = 0$. Montrez que la loi inverse est le mélange équiprobable de $\mathcal{N}(\pm c, \tau^2)$, qui est bimodal si et seulement si $\zeta^2 = c^2/\tau^2$ est strictement supérieur à un, et que $\zeta^2 = \alpha_s^2 \sigma_{t|s}^2 / (\sigma_t^2 \sigma_s^2)$. Comment $\zeta$ décroît-il lorsque le pas $t - s$ est raffiné ?
    1. Évaluez $\zeta$ sur le chemin VP entre $t = 0.5$ et $s = 0.495$, $0.45$ et $0.3$, ainsi que pour un pas unique reliant $t = 0.3$ à $s = 0$. Quels retournements sont bimodaux ? Que produit une transition gaussienne dotée de la moyenne optimale en $x_t = 0$ dans ce dernier cas, et que devrait-elle produire ?
   :exlabel:`ex_gaussian-paths-gaussian-reversal`

<!--en:b637d11e-->
1. [code] **Instant d'engagement.** ● À quel moment du chemin un échantillon choisit-il son mode ? :citet:`Biroli.Bonnaire.deBortoli.ea.2024` le mesurent par clonage : partez d'un point tiré selon $p_t$, exécutez deux copies de la chaîne inverse avec des bruits indépendants et notez si elles aboutissent dans le même mode.
    1. Tirez $2{,}000$ points propres, bruitez-les en $\mathbf{x}_t$ sur le chemin VP pour $t = 0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1$, et lancez deux copies de `ancestral_sample(pred_eps, x_t, vp, steps, t_start=t)` depuis chacun d'eux avec environ $200\, t$ pas. Tracez la fraction $\varphi(t)$ des paires dont les points d'arrivée ont la même moyenne la plus proche. Vers quelle valeur $\varphi$ tend-elle lorsque $t \to 1$, et pourquoi ?
    1. Soit $\Lambda$ la plus grande valeur propre de la matrice de covariance des données. Biroli et al. définissent l'instant de spéciation par $\alpha_t^2 \Lambda = 1$, moment où le signal le long de la première direction principale cesse de dominer le bruit. Calculez cet instant pour le mélange et comparez-le à votre courbe ainsi qu'à l'échelle à recuit de la :numref:`sec_diffusion-gaussian-paths`, dont les niveaux grossiers fixaient les poids des modes. L'exercice :exref:`ex_mdl-flow-matching-transport-late-decisions` de la :numref:`sec_mdl-flow-matching-transport` et l'exercice :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` de la :numref:`sec_mdl-fokker-planck-probability-flow` traitent la même question pour deux modes en dimension un.
   :exlabel:`ex_gaussian-paths-commitment-time`

<!--en:f35e681c-->
1. **Même rapport, même flot.** ● Soient deux chemins gaussiens dont les coefficients sont reliés par $\alpha^B_t = c_t\, \alpha^A_t$ et $\sigma^B_t = c_t\, \sigma^A_t$ pour une fonction lisse strictement positive $c_t$, de sorte qu'ils possèdent le même log-SNR à chaque instant.
    1. Montrez que $p^B_t(\mathbf{y}) = c_t^{-d}\, p^A_t(\mathbf{y}/c_t)$. Utilisez l'identité score-vitesse de la :numref:`sec_diffusion-gaussian-paths`, $\mathbf{u}_t(\mathbf{x}) = (\dot\alpha_t/\alpha_t)\, \mathbf{x} - \big(\sigma_t \dot\sigma_t - \sigma_t^2 \dot\alpha_t/\alpha_t\big) \nabla \log p_t(\mathbf{x})$, pour établir que $\mathbf{u}^B_t(\mathbf{y}) = (\dot c_t / c_t)\, \mathbf{y} + c_t\, \mathbf{u}^A_t(\mathbf{y}/c_t)$. Déduisez-en que les trajectoires de l'EDO de flot de probabilité sont reliées par $\mathbf{y}_t = c_t\, \mathbf{x}_t$.
    1. Soit $\tau(t)$ une fonction strictement croissante. Montrez que le chemin $p_{\tau(t)}$ est engendré par le champ $\dot\tau(t)\, \mathbf{u}_{\tau(t)}$, avec les mêmes trajectoires que $\mathbf{u}$.
    1. Déterminez le changement de temps $\tau(t)$ pour lequel le chemin cosinus $(\cos\frac{\pi\tau}{2}, \sin\frac{\pi\tau}{2})$ à l'instant $\tau(t)$ possède le même log-SNR que le chemin linéaire à l'instant $t$, et montrez que $c_t = 1/\sqrt{(1 - t)^2 + t^2}$. En quel point du chemin cette remise à l'échelle est-elle maximale ?
    1. Quel est l'effet de l'EDO de flot de probabilité du chemin cosinus sur des données distribuées selon $\mathcal{N}(\mathbf{0}, \mathbf{I})$, et pourquoi ? Qu'en est-il de celle du chemin linéaire sur ces mêmes données ?
   :exlabel:`ex_gaussian-paths-same-ratio-same-flow`

<!--en:709ed053-->
[Discussions](https://d2l.discourse.group/t/36889)

<!--en:b17891ec-->
Intégration en temps inverse : EDO et chaînes ancestrales<br>**équation de continuité · EDO de flot de probabilité · pas d'Euler et moyenne des données · coordonnées indépendantes du chemin · chaîne ancestrale et EDS inverse**

<!--en:acdd0d69-->
::: {.slide title="Pourquoi le suivi d'un champ de vitesse retrouve les poids des modes"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:28a851ed-->
- **Échec de Langevin à niveau fixe :** les scores locaux $\nabla\log p(\mathbf{x})$ laissent $p$ stationnaire une fois atteinte, mais n'engendrent aucun flux global à travers les vallées de $10\text{--}12$ nats séparant les modes.

<!--en:e9eb191e-->
- **Transport continu depuis une loi a priori connue :** l'intégration en temps inverse transporte continûment une loi a priori connue $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ le long de $p_t$ jusqu'à $p_0$.

<!--en:d51d7799-->
- **Conservation de la masse de probabilité :** aucune trajectoire n'étant créée ni détruite, la fraction des départs gaussiens atterrissant dans le mode $k$ est égale à $\pi_k$.

<!--en:98b92a54-->
::: {.slide title="Deux prédicteurs entraînés face à l'oracle exact"}

<!--en:5e7332f1-->
[Protocole expérimental]{.kicker}

<!--en:29220287-->
Pour séparer l'erreur de discrétisation de l'erreur d'approximation du réseau de neurones, deux modèles `TimeMLP(256, 3)` entraînés sont comparés à l'oracle exact `oracle` du mélange :

<!--en:78aeab7a-->
- **Réseau de vitesse sur chemin linéaire (`ema_v`) :** entraîné sur $\boldsymbol\epsilon - \mathbf{x}_0$ le long de $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ ; atteint le plancher théorique de vitesse ($\approx 4.91$).

<!--en:e7103092-->
- **Réseau de bruit sur chemin VP (`ema_eps`) :** entraîné sur $\boldsymbol\epsilon$ le long du calendrier à préservation de variance ; atteint le plancher théorique de bruit ($\approx 0.54$).

<!--en:578bde99-->
- **Oracle a posteriori exact (`oracle`) :** évalue sous forme fermée les moyennes a posteriori $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ du mélange en tout $(\mathbf{x}, \alpha_t, \sigma_t)$.

<!--en:81bee7cd-->
::: {.slide title="Conservation de la masse et équation de continuité"}

<!--en:5ebecffe-->
[Transport de probabilité]{.kicker}

<!--en:18c20a3a-->
- **Vecteur de flux de masse $\mathbf{J}_t = p_t(\mathbf{x})\mathbf{u}_t(\mathbf{x})$ :** mesure la masse de probabilité traversant une surface unitaire par unité de temps ; l'opposé de sa divergence donne le taux d'accroissement de la densité.

<!--en:8cd80059-->
- **Théorème de transport marginal exact :** si $(p_t, \mathbf{u}_t)$ vérifient l'équation de continuité, des particules partant de $\mathbf{x}_1 \sim p_1$ et évoluant selon $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ ont pour densité marginale exacte $\mathbf{x}_t \sim p_t$ pour tout $t \in [0, 1]$.

<!--en:5a7e8b25-->
::: {.slide title="Démonstration : la vitesse marginale vérifie la continuité"}

<!--en:bd547dcc-->
[Des nuages conditionnels à la densité marginale]{.kicker}

<!--en:5476d0df-->
- **Étape 1 : conservation conditionnelle :** pour chaque $\mathbf{x}_0$ fixé, le nuage gaussien $p_t(\mathbf{x} \mid \mathbf{x}_0)$ vérifie $\partial_t p_t(\mathbf{x} \mid \mathbf{x}_0) = -\nabla \cdot \big(p_t(\mathbf{x} \mid \mathbf{x}_0)\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)\big)$.

<!--en:12a5ca55-->
- **Étape 2 : moyennage par la formule de Bayes :** l'identité $p(\mathbf{x}_0)p_t(\mathbf{x} \mid \mathbf{x}_0) = p_t(\mathbf{x})p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$ permet de factoriser $p_t(\mathbf{x})$ hors de l'espérance, donnant $\partial_t p_t = -\nabla \cdot (p_t\mathbf{u}_t)$ par linéarité.

<!--en:c0ff42dd-->
::: {.slide title="Pourquoi les trajectoires de l'EDO ne croisent jamais les droites conditionnelles"}

<!--en:239731d1-->
[Géométrie de l'EDO de flot de probabilité]{.kicker}

<!--en:d7717dce-->
- **Les droites conditionnelles se croisent partout :** les cordes rectilignes $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol\epsilon$ issues de modes différents s'intersectent sur tout $\mathbb{R}^d \times (0, 1)$.

<!--en:9da3e09a-->
- **Les trajectoires marginales de l'EDO ne s'intersectent jamais :** comme $\mathbf{u}_t(\mathbf{x})$ associe un unique vecteur vitesse à chaque $(\mathbf{x}, t)$, l'unicité de Picard-Lindelöf incurve les trajectoires autour des croisements pour former une bijection lisse $\mathcal{N}(\mathbf{0}, \mathbf{I}) \leftrightarrow p_0$.

<!--en:fc540905-->
::: {.slide title="Méthode d'Euler et effondrement sur la moyenne en un seul pas"}

<!--en:f8432f18-->
[Discrétisation de l'EDO de flot de probabilité]{.kicker}

<!--en:183fe896-->
- **Discrétisation d'Euler :** $\mathbf{x}_{t_{k-1}} = \mathbf{x}_{t_k} - \frac{1}{K}\mathbf{u}_{t_k}(\mathbf{x}_{t_k})$ sur $K$ pas.

<!--en:c60ce480-->
- **Pourquoi $K = 1$ s'effondre sur des données générales :** en $t = 1$, $\mathbf{x}_1 = \boldsymbol\epsilon$ est indépendant de $\mathbf{x}_0$, si bien que la moyenne a posteriori coïncide avec la moyenne globale des données $\mathbb{E}[\mathbf{x}_0]$ et qu'un unique saut d'Euler envoie **chaque point de départ** sur $\mathbb{E}[\mathbf{x}_0] = (-0.50, -0.70)$.

<!--en:ab9a783f-->
::: {.slide title="Suivre cinq départs sur 1, 10 et 100 pas d'Euler"}

<!--en:c3906c83-->
[Trajectoires du champ de vitesse exact]{.kicker}

<!--en:fc7bd0f5-->
L'intégration du champ exact du mélange `mix.velocity` depuis cinq points initiaux fixés – l'origine $(0, 0)$ ainsi que $(\pm 1.5, 0), (0, \pm 1.5)$ – illustre comment la courbure multipas partitionne la loi a priori :

<!--en:5ffa2c6d-->
- **1 pas :** les cinq départs s'effondrent à l'identique sur $\mathbb{E}[\mathbf{x}_0] = (-0.50, -0.70)$, dans la vallée vide séparant les modes.

<!--en:cc9c734c-->
- **10 pas face à 100 pas :** dès 10 pas, chaque trajectoire s'est engagée vers un mode (à $\approx 0.2$ de son point final à 100 pas, avec un léger biais vers la moyenne globale).

<!--en:8f664d33-->
- **Bassins d'attraction conservant la masse :** trois des cinq départs (dont l'origine) convergent vers le mode le plus lourd ($\pi_1 = 0.5$ en $(-2.5, -1.5)$), tandis que $(1.5, 0)$ rejoint le mode 2 et $(0, 1.5)$ le mode 3.

<!--en:d7075b8c-->
::: {.slide title="Coordonnées indépendantes du chemin : remise à l'échelle par α_t"}

<!--en:8278fb79-->
[Unifier l'intégration de l'EDO à travers les calendriers de bruit]{.kicker}

<!--en:ba7a3e65-->
- **Coordonnées VE universelles (Karras et al., 2022) :** diviser $\mathbf{x}_t$ par $\alpha_t$ avec le rapport de bruit $\bar\sigma_t = \sigma_t/\alpha_t = e^{-\lambda_t/2}$ absorbe la dérive linéaire, si bien que tout chemin obéit à $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$.

<!--en:23682afb-->
- **Mise à jour d'Euler indépendante du chemin (= DDIM en $\eta = 0$) :** passer de $\bar\sigma_t$ à $\bar\sigma_s$ puis multiplier par $\alpha_s$ donne $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$.

<!--en:beb70719-->
::: {.slide title="Implémenter l'échantillonnage par EDO indépendant du chemin"}

<!--en:9e22d402-->
[Prédicteur universel et boucle d'Euler]{.kicker}

<!--en:f9e034f5-->
Associer `make_pred` (qui convertit toute sortie de réseau en $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ à log-SNR égal) et `ode_sample` permet à tout solveur d'intégrer n'importe quel modèle entraîné sur n'importe quel calendrier :

<!--en:e33a1273-->
- **Traitement du bruit pur ($\alpha_1 = 0, \bar\sigma_1 = \infty$) :** en $t = 1$ sur le chemin linéaire, $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$ est infini, mais la mise à jour $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ ne requiert que $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ évalués en $(\mathbf{x}_1, \alpha_1 = 0, \sigma_1 = 1)$.

<!--en:9ba36eb3-->
- **Pourquoi les modèles de bruit exigent $\alpha_1 > 0$ :** comme `'eps'` reconstruit $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t\hat{\boldsymbol\epsilon})/\alpha_t$, il ne peut démarrer en $\alpha_1 = 0$ ; sur le chemin VP, $\alpha_1 \approx 0.007 > 0$.

<!--en:0f6ba40c-->
- **Équivalence sur le chemin linéaire :** poser $\alpha_s = 1 - s$ et $\sigma_s = s$ donne $\mathbf{x}_s = (1 - s)\hat{\mathbf{x}}_0 + s\hat{\boldsymbol\epsilon} = \mathbf{x}_t - (t - s)(\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0)$, ce qui coïncide avec un pas d'Euler explicite en $t$.

<!--en:434a9f80-->
- **Exactitude pour une donnée à 1 point :** contrairement à Euler en $t$ sur le chemin VP, $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ intègre une donnée réduite à un seul point sans aucune erreur de discrétisation, quelle que soit la taille du pas.

<!--en:0cf4e516-->
::: {.slide title="Échantillonner le champ de vitesse appris en 1, 10 et 100 pas"}

<!--en:4c78025d-->
[Convergence empirique de l'EDO]{.kicker}

<!--en:2ca2669f-->
L'exécution de `ode_sample` sur le réseau de vitesse linéaire entraîné `ema_v` à partir de $2{,}000$ départs gaussiens montre comment l'erreur de discrétisation s'annule lorsque $K$ croît :

<!--en:31673eb0-->
::: {.slide title="Démêler l'erreur de discrétisation de l'erreur du réseau"}

<!--en:a90dec1f-->
[Analyse comparée des exécutions à 10 et 100 pas]{.kicker}

<!--en:07c50e5b-->
- **10 pas d'Euler (MLP entraîné face à l'oracle exact) :** tous deux resserrent la dispersion intra-mode ($0.45$ et $0.46$ contre $0.48\text{--}0.49$ pour les données) ; ce rétrécissement provient donc de la discrétisation du solveur et non de l'erreur du réseau. Les points égarés montent à $\approx 3\%$ (réseau) et $2\text{--}3\%$ (oracle), contre $1.1\text{--}1.5\%$ dans les données.

<!--en:47e7cf2d-->
- **100 pas d'Euler :** retrouve les poids des modes à l'erreur d'échantillonnage près, ainsi que la dispersion ($0.48$) et le taux de points égarés ($\approx 1.3\%$).

<!--en:9d392751-->
::: {.slide title="Échantillonnage ancestral DDPM : décomposition au premier ordre"}

<!--en:29f6544b-->
[Chaîne de Markov inverse stochastique]{.kicker}

<!--en:bd265ff0-->
- **Développement au premier ordre ($1/\sqrt{1-\beta} \approx 1 + \beta/2$) :** décomposer la dérive du pas inverse de DDPM fait apparaître deux mises à jour simultanées.

<!--en:32226540-->
- **Interprétation structurelle :** chaque pas ancestral équivaut à **1 pas d'Euler de l'EDO de flot de probabilité** (transportant $p_t \to p_s$) additionné d'**1 pas MCMC de Langevin** (amortissant les erreurs de dérive).

<!--en:72ff9031-->
::: {.slide title="Temps continu : EDS inverse face à l'EDO de flot de probabilité"}

<!--en:858e602e-->
[Théorème de retournement du temps d'Anderson (1982)]{.kicker}

<!--en:a36fd7ae-->
- **EDS inverse (stochastique) :** discrétisée par la chaîne ancestrale de DDPM ; un bruit brownien frais $g(t)\,d\bar{\mathbf{W}}$ mélange continûment les trajectoires et amortit les erreurs de score.

<!--en:70b7777f-->
- **EDO de flot de probabilité (déterministe) :** supprime $g\,d\bar{\mathbf{W}}$ et divise par deux le terme de score ($g^2 \to \frac{1}{2}g^2$) pour définir une bijection inversible $\mathbf{x}_1 \leftrightarrow \mathbf{x}_0$ partageant exactement les mêmes lois marginales $p_t(\mathbf{x})$.

<!--en:98e69a0e-->
::: {.slide title="Banc d'essai apparié : 20 000 départs face à l'oracle exact"}

<!--en:f8a88645-->
[Chaîne ancestrale contre EDO de flot de probabilité]{.kicker}

<!--en:d2bf15aa-->
Exécution de $200$ pas ancestraux (`ema_eps` sur VP) et de $100$ pas d'Euler de l'EDO (`ema_v` sur le chemin linéaire) depuis $20{,}000$ départs gaussiens partagés $\mathbf{x}_1$, appariés aux exécutions exactes de `oracle` utilisant les mêmes points initiaux et le même bruit injecté :

<!--en:bf6d6c11-->
::: {.slide title="Comparer l'EDO et l'échantillonneur ancestral sur le mélange"}

<!--en:5c0bad45-->
[Interprétation de l'expérience à 20 000 échantillons]{.kicker}

<!--en:fbc777c4-->
Avec $N = 20{,}000$ échantillons, l'erreur-type binomiale sur le poids d'un mode vaut $\sqrt{w(1-w)/N} \approx 0.0035$, ce qui offre un test fin de l'exactitude distributionnelle :

<!--en:61dff380-->
- **Désaccord de mode inférieur à 1 % face à l'oracle exact :** pour $99.5\%$ à $99.8\%$ des $20{,}000$ points de départ, le réseau de neurones entraîné et la moyenne a posteriori analytique exacte envoient la trajectoire vers **exactement le même mode**.

<!--en:bfbca854-->
- **Poids des modes dans la marge du bruit d'échantillonnage :** la chaîne ancestrale à 200 pas comme l'EDO d'Euler à 100 pas reproduisent les poids de modes de l'oracle à $\le 0.004$ près ($\approx 1\,\mathrm{SE}$), la dispersion intra-mode à $0.01$ près et la fraction de points égarés ($\approx 1.1\%$).

<!--en:37500ae2-->
- **Application déterministe face à la correction stochastique :** l'EDO associe de façon déterministe chaque $\mathbf{x}_1$ initial à un unique $\mathbf{x}_0$ (permettant l'inversion et l'interpolation latente en §{sec_diffusion-samplers}), tandis que la chaîne ancestrale injecte un bruit de Langevin à chaque pas.

<!--en:aef88098-->
::: {.slide title="Synthèse : les modèles génératifs du chapitre §{num:chap_diffusion}"}

<!--en:52fa418b-->
[Unifier chemin, cible et échantillonneur]{.kicker}

<!--en:0d4afdef-->
Chaque modèle de diffusion ou de flow matching de la littérature est défini par trois choix modulaires : un chemin direct, une cible de régression et un intégrateur inverse :

<!--en:ffcd8459-->
| Famille de modèles | Chemin direct | Cible d'entraînement | Échantillonneur inverse | Section du chapitre |

<!--en:aad6e6bc-->
| **DSM à un niveau** | Flou fixe $\mathbf{x}_0 + \sigma\boldsymbol\epsilon$ | Score $-\boldsymbol\epsilon/\sigma$ | MCMC de Langevin à $\sigma$ fixe | §{sec_diffusion-denoising} |

<!--en:93922094-->
| **NCSN** (Song et Ermon, 2019) | Échelle VE géométrique $\tilde\sigma_i$ | Score $-\boldsymbol\epsilon/\tilde\sigma_i$ (poids $\tilde\sigma_i^2$) | Échelle de Langevin avec recuit | §{sec_diffusion-gaussian-paths} |

<!--en:b77bb6a7-->
| **DDPM** (Ho et al., 2020) | VP à $\beta$ linéaire ($\alpha_t^2 + \sigma_t^2 = 1$) | Bruit $\boldsymbol\epsilon$ | Chaîne ancestrale (EDS inverse) | §{sec_diffusion-gaussian-paths}–§{num:sec_diffusion-integration} |

<!--en:8c841b56-->
| **Flow matching / Flot rectifié** | Linéaire $(1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ | Vitesse $\boldsymbol\epsilon - \mathbf{x}_0$ | Euler / Heun sur l'EDO de flot | §{sec_diffusion-gaussian-paths}–§{num:sec_diffusion-samplers} |

<!--en:e0f5b193-->
| **Prédiction de $\mathbf{v}$** (Salimans et Ho) | VP cosinus ($\cos\frac{\pi t}{2}, \sin\frac{\pi t}{2}$) | Vitesse angulaire $\mathbf{v} = \alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ | Échantillonneur EDO ou ancestral | §{sec_diffusion-gaussian-paths}, §{sec_diffusion-design-space} |

<!--en:9174e2c5-->
| **EDM** (Karras et al., 2022) | Coordonnées VE $\bar{\mathbf{x}} = \mathbf{x}_0 + \bar\sigma\boldsymbol\epsilon$ | Point propre préconditionné $\hat{\mathbf{x}}_0$ | Heun du 2e ordre sur grille $\bar\sigma^{1/\rho}$ | §{sec_diffusion-samplers}–§{num:sec_diffusion-design-space} |

<!--en:c2d81b72-->
::: {.slide title="Vérification des acquis : transport, pas d'Euler et décomposition d'EDS"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:99f18c36-->
Vérifier la maîtrise de l'intégration en temps inverse et du fonctionnement des échantillonneurs :

<!--en:763156f3-->
1. **Pas d'Euler unique depuis le bruit pur :** sur le mélange à trois modes de moyennes $(-2.5, -1.5)$, $(2.5, -1.5)$, $(0, 2.5)$ et de poids $(0.5, 0.3, 0.2)$, où un seul pas d'Euler $\mathbf{x}_0 = \mathbf{x}_1 - \mathbf{u}_1(\mathbf{x}_1)$ envoie-t-il tout point initial $\mathbf{x}_1$ ?

<!--en:277552ed-->
2. **Amplification d'erreur près du bruit pur :** sur le chemin linéaire, $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - t\hat{\boldsymbol\epsilon})/(1 - t)$. Si un prédicteur de bruit $\hat{\boldsymbol\epsilon}$ commet une erreur $\boldsymbol\delta$ en $t = 0.95$, quelle est l'ampleur de l'erreur induite sur la vitesse $\mathbf{u}_t = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$ ?

<!--en:e37075dc-->
3. **Pourquoi l'EDS inverse et l'EDO de flot partagent les mêmes marginales :** de quel terme diffèrent les pas rétrogrades de l'EDS inverse et de l'EDO de flot de probabilité, et pourquoi ce terme laisse-t-il $p_t$ inchangée ?

<!--en:557b98b6-->
**Réponses :**

<!--en:a0401291-->
1. Comme $\mathbf{u}_1(\mathbf{x}_1) = \mathbf{x}_1 - \mathbb{E}[\mathbf{x}_0]$, tout point de départ $\mathbf{x}_1$ s'effondre sur la moyenne globale des données $\mathbb{E}[\mathbf{x}_0] = 0.5(-2.5, -1.5) + 0.3(2.5, -1.5) + 0.2(0, 2.5) = \mathbf{(-0.50, -0.70)}$.

<!--en:1cd57152-->
2. Comme $\mathbf{u}_t = (\hat{\boldsymbol\epsilon} - \mathbf{x}_t)/(1 - t)$, une erreur $\boldsymbol\delta$ sur $\hat{\boldsymbol\epsilon}$ est amplifiée d'un facteur $1/(1 - t) = 1/0.05 = \mathbf{20\times}$ ($\mathbf{20\,\boldsymbol\delta}$), et diverge en $t = 1$ ($\alpha_1 = 0$).

<!--en:e3350239-->
3. Leurs pas rétrogrades diffèrent de $\frac{1}{2}g(t)^2\nabla \log p_t(\mathbf{x})\,\Delta t + g(t)\sqrt{\Delta t}\,\mathbf{z}$, soit un **pas de Langevin** infinitésimal de pas $h = g(t)^2\Delta t$ dont la loi stationnaire est $p_t$.

<!--en:4ef7ab1b-->
::: {.slide title="Résumé : mécanique de l'intégration en temps inverse"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:90706fd0-->
| Concept / Échantillonneur | Équation mathématique | Garantie structurelle | Comportement pratique |

<!--en:1768ccc8-->
| **Équation de continuité** | $\partial_t p_t = -\nabla \cdot (p_t \mathbf{u}_t)$ | Conserve la masse totale de probabilité | Garantit que $\mathbf{u}_t = \mathbb{E}[\dot{\mathbf{x}}_t \mid \mathbf{x}_t]$ retrouve exactement les poids des modes |

<!--en:b5b44c7a-->
| **EDO de flot de probabilité** | $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ ($t: 1 \to 0$) | Bijection déterministe lisse $\mathbf{x}_1 \leftrightarrow \mathbf{x}_0$ | Échantillons reproductibles, codes latents, vraisemblances exactes |

<!--en:c9604a8b-->
| **Effondrement d'Euler en 1 pas** | $\mathbf{x}_1 - \mathbf{u}_1(\mathbf{x}_1) = \mathbb{E}[\mathbf{x}_0]$ | La tangente en $t = 1$ pointe vers la moyenne globale | Ramène tous les départs sur $\mathbb{E}[\mathbf{x}_0]$ ; les trajectoires courbes exigent $\ge 10$ pas |

<!--en:2733e331-->
| **Coordonnées VE remises à l'échelle** | $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t, \;\bar\sigma = \sigma_t/\alpha_t$ | $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$ sur tout chemin | Pas d'Euler $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ (= DDIM en $\eta = 0$) |

<!--en:e223fbf7-->
| **Pas ancestral DDPM** | $\frac{\mathbf{x}_t + \beta\nabla \log p_t}{\sqrt{1-\beta}} + \sqrt{\beta}\mathbf{z}$ | $= \text{Flow ODE Euler step} + \text{Langevin step}$ | Discrétise l'EDS inverse d'Anderson ; amortit les erreurs de dérive |
