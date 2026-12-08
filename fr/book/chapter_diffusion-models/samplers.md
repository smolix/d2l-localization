<!--en:158dbceb-->
# Échantillonneurs, inversion et édition

<!--en:acaeef46-->
Chaque pas d'un échantillonneur de diffusion évalue une fois le réseau de score ou de vitesse, de sorte que le coût de calcul nécessaire pour générer une image croît linéairement avec le nombre de pas. Dans la :numref:`sec_diffusion-images`, 50 pas d'Euler sur l'EDO de flot de probabilité approchaient la distance de Fréchet (FD) de la chaîne ancestrale à 1000 pas pour un vingtième du coût. Comme la régression d'entraînement de la :numref:`sec_diffusion-gaussian-paths` ne dépend que des distributions marginales de $\mathbf{x}_t$ prises à des instants isolés $t$, et non de distributions conjointes multipas, un même réseau entraîné prend en charge toute une famille continue de processus inverses stochastiques et déterministes :cite:`Song.Meng.Ermon.2020`.

<!--en:78243f30-->
Dans cette section, nous établissons la famille des *modèles implicites de diffusion par débruitage* (denoising diffusion implicit models, DDIM), montrons que son membre déterministe ($\eta = 0$) coïncide avec la méthode d'Euler appliquée à l'EDO de flot de probabilité dans les coordonnées $(\bar{\mathbf{x}}, \bar\sigma)$, et comparons des solveurs du premier ordre (Euler/DDIM), du second ordre (Heun) et multipas (Adams-Bashforth / DPM-Solver++) selon différents budgets d'évaluations et grilles temporelles. Enfin, nous exploitons l'inversibilité de l'EDO déterministe pour l'inversion d'image vers le bruit, l'interpolation latente, l'édition par bruitage partiel et l'inpainting sans réentraînement.

<!--en:ca9307f2-->
## Échantillonneurs déterministes et stochastiques

<!--en:1b424c95-->
Les deux échantillonneurs de la :numref:`sec_diffusion-integration`, la chaîne ancestrale et la méthode d'Euler, interrogent le réseau exactement de la même façon, bien que le premier injecte un bruit frais à chaque pas et le second aucun. En un point $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ d'un chemin gaussien, le réseau fournit une estimation $\hat{\mathbf{x}}_0$ du point propre et une estimation $\hat{\boldsymbol\epsilon}$ du bruit, chacune déterminant l'autre :

<!--en:c68879b7-->
Quelle que soit la grandeur que le réseau a appris à prédire, la fonction `d2l.make_pred` de la :numref:`sec_diffusion-integration` le convertit en une fonction `pred(x, alpha, sigma)` renvoyant cette paire à n'importe quel niveau de bruit, et les échantillonneurs de cette section ne consultent rien d'autre.

<!--en:215a7914-->
### La famille DDIM et la méthode d'Euler

<!--en:e9438683-->
Considérons un instant $t$ et un instant antérieur $s < t$. Un pas d'échantillonneur allant de $t$ à $s$ doit transformer un point distribué comme $\mathbf{x}_t$ en un point distribué comme $\mathbf{x}_s$ ; la régression n'impose aucune autre contrainte. Écrivons $\mathbf{x}_t
= \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$, choisissons une échelle de bruit $\tilde\sigma$ comprise entre $0$ et $\sigma_s$, et posons

<!--en:7072320c-->
avec $\boldsymbol\xi$ indépendant de $\boldsymbol\epsilon$. Les variances des deux termes de bruit ont pour somme $\sigma_s^2$, si bien que, conditionnellement à $\mathbf{x}_0$, le point $\mathbf{x}_s$ suit la bonne loi marginale pour tout choix de $\tilde\sigma$ ; comme en outre $\boldsymbol\epsilon = (\mathbf{x}_t - \alpha_t \mathbf{x}_0) /
\sigma_t$, chaque valeur de $\tilde\sigma$ définit un pas reliant $\mathbf{x}_t$ à $\mathbf{x}_s$. Un échantillonneur remplace alors les quantités inconnues $\mathbf{x}_0$ et $\boldsymbol\epsilon$ par les estimations du réseau :

<!--en:2b3153c0-->
Ce pas transporte au niveau $s$ l'estimation du point propre accompagnée du bruit prédit, tout en remplaçant une fraction de ce bruit par du bruit frais. :citet:`Song.Meng.Ermon.2020` paramètrent cette part de bruit frais par une intensité $\eta \geq 0$ :

<!--en:ffb608c3-->
Ici, $\kappa^2 = \mathrm{SNR}_t / \mathrm{SNR}_s < 1$, où $\mathrm{SNR} =
\alpha^2 / \sigma^2$. Pour $\eta = 1$, $\tilde\sigma^2$ coïncide avec la variance de $\mathbf{x}_s$ sachant $\mathbf{x}_t$ et $\mathbf{x}_0$ sous la chaîne de bruitage de la :numref:`sec_diffusion-gaussian-paths` (exercice :exref:`ex_samplers-forward-step`). Le pas échantillonne alors la loi a posteriori de cette chaîne en substituant les estimations aux vraies valeurs. Pour $\eta = 0$, aucun bruit frais n'est injecté et le pas devient déterministe : c'est le *modèle implicite de diffusion par débruitage* (DDIM), qualifié d'implicite parce qu'il définit ses échantillons par une transformation déterministe du bruit plutôt que par une chaîne de densités de transition.

<!--en:0b73c700-->
La fonction `ddim_sample` exécute la famille DDIM sur la grille `path.grid` avec tout prédicteur `pred(x, alpha, sigma) -> (x0, eps)`, en s'arrêtant à `t_end` (par défaut au niveau des données) afin qu'une boucle externe puisse intervenir sur l'échantillon entre deux niveaux.

<!--en:461df87b-->
Quelle erreur commet un grand pas déterministe ? Prenons des données qui suivent elles-mêmes une loi normale centrée réduite, sur le chemin à préservation de variance. Dans ce cas, $\mathbf{x}_t$ suit une loi normale centrée réduite à tout instant, de sorte qu'un échantillonneur exact devrait laisser la distribution globalement inchangée. Or les estimations exactes valent $\hat{\mathbf{x}}_0 = \alpha_t
\mathbf{x}_t$ et $\hat{\boldsymbol\epsilon} = \sigma_t \mathbf{x}_t$, et un unique grand pas déterministe reliant $t = 1$ à $t = 0$ renvoie $\hat{\mathbf{x}}_0
= \alpha_1 \mathbf{x}_1$ : avec $\alpha_1 \approx 0.0066$, le nuage tout entier s'effondre sur sa moyenne. Le pas maintient en effet l'estimation du bruit figée tout au long de l'enjambée, alors qu'elle varie le long de la trajectoire exacte.

<!--en:27c57093-->
En $\eta = 0$, le pas se réduit à $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 +
\sigma_s \hat{\boldsymbol\epsilon}$, soit exactement la mise à jour qu'effectue `ode_sample` dans la :numref:`sec_diffusion-integration`. Dans les coordonnées $\bar{\mathbf{x}} =
\mathbf{x} / \alpha_t$ et $\bar\sigma_t = \sigma_t / \alpha_t$ introduites dans cette section, il s'écrit

<!--en:bc0b235f-->
c'est-à-dire un pas d'Euler de l'EDO de flot de probabilité $d\bar{\mathbf{x}} / d\bar\sigma =
\hat{\boldsymbol\epsilon}$, le rapport $\kappa$ ci-dessus valant simplement $\bar\sigma_s / \bar\sigma_t$. Sur tout chemin gaussien, DDIM n'est donc autre que la méthode d'Euler, et pour $\eta = 0$ les fonctions `ddim_sample` et `ode_sample` évaluées sur les mêmes niveaux calculent exactement la même transformation dans deux systèmes de coordonnées différents. La :numref:`sec_mdl-ddim-guidance` démontre cette équivalence ainsi que les deux cas extrêmes : une donnée réduite à un point unique est intégrée sans erreur par des pas de longueur arbitraire, car $\hat{\boldsymbol\epsilon}$ demeure alors constant le long de chaque trajectoire, tandis que des données gaussiennes se contractent à chaque pas (:numref:`fig_mdl-dyn-ddim-strides`).

<!--en:548b0480-->
### Bruit frais et grands pas

<!--en:840ca763-->
Puisqu'un même réseau convient à toute valeur de $\eta$, quelle intensité choisir ? En notant $f = \tilde\sigma^2 / \sigma_s^2$, le pas de l':eqref:`eq_diffusion-ddim-step` se réécrit

<!--en:7cb0f626-->
Chaque membre de la famille place l'estimation propre au niveau $s$ de la même manière, tandis qu'une fraction $f$ de la variance du bruit qui l'accompagne est renouvelée. Sur une grille fine, $f$ reste petit même en $\eta = 1$ ; sur une grille de dix pas, l'échantillonneur en $\eta = 1$ remplace la majeure partie du bruit à chaque étape.

<!--en:b0ca4de4-->
Un argument solide plaide en faveur de l'injection de bruit frais. Comme nous l'avons vu dans la :numref:`sec_diffusion-integration`, le pas ancestral se décompose au premier ordre en un pas de Langevin – qui laisse invariante la distribution courante $p_t$ et rappelle vers elle les points égarés – et un pas d'Euler de l'EDO de flot de probabilité ; tout processus inverse qui injecte du bruit tout en préservant les marginales se décompose selon le même principe (:numref:`sec_mdl-time-reversal`). Un échantillonneur stochastique rappelle ainsi continuellement son état vers la distribution du modèle, de sorte qu'une erreur commise à un pas peut être partiellement effacée au suivant. Un échantillonneur déterministe transporte au contraire la moindre erreur jusqu'à la fin.

<!--en:fa20a712-->
Un argument tout aussi solide plaide en sens contraire. Le rappel de Langevin est une propriété asymptotique valable pour de petits pas. Sur un grand pas, la transition inverse exacte s'écarte fortement d'une loi gaussienne (exercice :exref:`ex_gaussian-paths-gaussian-reversal` de la :numref:`sec_diffusion-integration`), et un grand pas stochastique introduit sa propre erreur de forme. L'échantillonneur déterministe devrait donc l'emporter à faible budget d'évaluations ; quant à savoir si l'échantillonneur stochastique prend le dessus lorsque les pas deviennent courts, nous le mesurons sur des images dans la :numref:`subsec_diffusion-samplers-quality`. La :numref:`fig_diffusion-two-samplers` illustre les deux extrémités de la famille sur notre mélange.

<!--en:3536d68d-->
![Les deux extrémités de la famille DDIM sur le mélange à trois modes muni du prédicteur exact, en 200 pas sur le chemin à préservation de variance depuis trois points de départ en $t = 1$ (cercles) jusqu'à $t = 0$ (croix) ; données d'entraînement en gris. (a) En $\eta = 0$, chaque départ suit une courbe lisse vers un mode. (b) En $\eta = 1$, les trajectoires sont brisées, et deux des trois aboutissent ici dans un autre mode qu'en (a) ; la première moitié de chaque chemin, dominée par le bruit, est tracée en estompé. Les deux régimes produisent la même distribution finale en $t = 0$.](../img/mdl-diffusion-two-samplers.svg)

<!--en:bff31552-->
Il convient de bien distinguer deux échantillonneurs stochastiques. La chaîne ancestrale ajoute la variance du pas direct, $\sigma_t^2 - (\alpha_t / \alpha_s)^2
\sigma_s^2$, tandis que le membre $\eta = 1$ ajoute la variance a posteriori, plus petite d'un facteur $\sigma_s^2 / \sigma_t^2$. Tous deux se déplacent vers la même moyenne. La chaîne ancestrale n'appartient donc pas à la famille DDIM : la variance du bruit qu'elle conserve et celle du bruit qu'elle ajoute ont une somme strictement supérieure à $\sigma_s^2$. Laquelle de ces deux variances est la bonne ? Aucune des deux en général. La variance a posteriori est exacte lorsque les données se réduisent à un point unique, puisque $\mathbf{x}_t$ ne laisse alors aucune incertitude sur $\mathbf{x}_0$, tandis que la variance du pas direct est exacte pour des données suivant une loi normale centrée réduite sur le chemin à préservation de variance. Pour des données plus étroites que le bruit, dont la variance par coordonnée est inférieure à un, la meilleure variance gaussienne se situe entre les deux ; pour des données plus étalées, elle peut même dépasser celle du pas direct (exercice :exref:`ex_samplers-optimal-variance`). Sur une grille de mille pas, le rapport entre ces variances est proche de un sauf lors des tout derniers pas, où les deux variances sont infimes, si bien que ce choix importe peu ; sur cinquante pas, la différence devient décisive.

<!--en:4539a4a9-->
## Réduction du nombre de pas

<!--en:4970bfe2-->
Une méthode du premier ordre commet une erreur proportionnelle à la taille de son pas : sauter des pas dégrade donc l'exactitude de manière prévisible. Nous mesurons d'abord cette perte là où nous savons la calculer exactement, avant d'évaluer quelle part en récupèrent des méthodes d'ordre supérieur et un meilleur placement des pas. Un avertissement préalable s'impose : les valeurs numériques que nous obtiendrons sur les images sont propres à un petit modèle particulier et ne se transposeront pas telles quelles au suivant ; la démarche permettant de les établir, en revanche, a une portée générale.

<!--en:e0621817-->
### Saut de pas sur l'exemple fil conducteur

<!--en:724835e1-->
Revenons au mélange à trois modes `mix` de la :numref:`sec_diffusion-denoising`, dont nous savons calculer la moyenne a posteriori – et par conséquent la paire exacte $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ – à chaque niveau de bruit ; `pred_exact` encapsule cette paire dans l'interface attendue par nos échantillonneurs. Nous tirons 20 000 points de départ ainsi qu'autant de points de données, et affichons la *dispersion* (spread) des données, définie comme la distance quadratique moyenne d'un point au centre du mode le plus proche (:numref:`sec_diffusion-denoising`). Chaque mode ayant une variance de $0.25$ par coordonnée, cette dispersion se situe juste en dessous de $0.5$.

<!--en:5d8e08cc-->
Avec le prédicteur exact, tout écart entre un échantillon obtenu en dix pas et un échantillon obtenu en mille pas à partir du même départ provient exclusivement de la longueur des enjambées ; pour une méthode du premier ordre, cet écart doit être divisé par deux chaque fois que le nombre de pas double. Nous exécutons DDIM sur la grille à préservation de variance pour un budget allant de 5 à 1000 pas, et affichons la distance moyenne aux échantillons à mille pas ainsi que la dispersion ; en regard de la dispersion pour $\eta = 0$ figurent celles obtenues pour $\eta = 1$ et pour la chaîne ancestrale à partir des mêmes points initiaux.

<!--en:11c8d4a0-->
Conformément à la théorie, la distance diminue de moitié chaque fois que le nombre de pas double : environ 0,4 à cinq pas, 0,2 à dix pas et 0,04 à cinquante pas, à une échelle où les modes sont espacés d'environ cinq unités. L'erreur possède également un sens systématique : en dix pas, la dispersion des échantillons déterministes tombe à environ 0,38 contre de 0,47 à 0,48 pour les données, et les nuages du panneau de gauche apparaissent visiblement plus resserrés que les données en arrière-plan. Une grande enjambée fige en effet l'estimation du bruit à sa valeur initiale, ce qui, pour des données gaussiennes, retire systématiquement trop de bruit (exercice :exref:`ex_samplers-gaussian-data`) ; or dès que le bruit devient assez faible pour séparer les modes, chaque mode du mélange se comporte localement comme une loi gaussienne de variance $0.25$ par coordonnée.

<!--en:01a4c406-->
Les échantillonneurs stochastiques pèchent quant à eux dans les deux directions. En dix pas, $\eta = 1$ contracte encore davantage les modes, jusqu'à une dispersion d'environ 0,32 tandis que la chaîne ancestrale les étale jusqu'à environ 0,52 au-delà des données réelles. Il peut sembler paradoxal à première vue que $\eta = 1$, qui injecte du bruit, produise une distribution plus étroite que $\eta = 0$, qui n'en ajoute aucun. En réalité, tous les membres de la famille répartissent le même budget $\sigma_s^2$ entre bruit conservé et bruit frais. Pour des données gaussiennes, l'estimation propre et l'estimation du bruit sont toutes deux des multiples strictement positifs de $\mathbf{x}_t$, si bien que le bruit conservé est aligné avec l'estimation propre et accroît sa dispersion par l'intermédiaire d'un terme croisé strictement positif. Le bruit frais, indépendant des deux, n'ajoute que sa propre variance et rien de plus. Transférer le budget du bruit conservé vers le bruit frais, comme le fait $\eta = 1$ sur une grille grossière, resserre par conséquent l'échantillon (l'exercice :exref:`ex_samplers-gaussian-data` le démontre). La chaîne ancestrale conserve autant de bruit que $\eta = 1$, mais y ajoute un bruit frais excédant ce budget : cet excédent conviendrait à des données aussi larges que le bruit, non à un mode plus étroit que lui. Sur des grilles fines, les trois échantillonneurs rejoignent la dispersion exacte des données. Comme une statistique susceptible de se tromper par excès ou par défaut ne permet pas de classer des échantillonneurs selon sa seule valeur, nous utiliserons sur les images une métrique qui pénalise les écarts dans toutes les directions.

<!--en:0d6b50b6-->
### Méthodes du second ordre et grille de pas

<!--en:cf3519d3-->
La méthode d'Euler maintient la pente constante tout au long d'un pas, de sorte que son erreur globale sur l'ensemble de la trajectoire ne décroît que linéairement avec la taille du pas. La méthode de Heun (:numref:`sec_mdl-euler-runge-kutta`) utilise le pas d'Euler comme point d'essai, réévalue la pente en ce point d'essai, puis progresse selon la moyenne des deux pentes :

<!--en:aba03f99-->
Son erreur globale décroît comme le carré de la taille du pas, au prix de deux évaluations par pas. Pour des données suivant une loi normale centrée réduite, l'estimation du bruit vaut $\hat{\boldsymbol\epsilon} = \bar\sigma \bar{\mathbf{x}} / (1 +
\bar\sigma^2)$ et le flot exact multiplie $\bar{\mathbf{x}}$ par $\sqrt{(1 + \bar\sigma_s^2) / (1 + \bar\sigma_t^2)}$. Entre $\bar\sigma_t =
1$ et $\bar\sigma_s = 0.5$, le facteur exact vaut $0.791$ ; le pas d'Euler donne $0.75$ et celui de Heun $0.80$, soit des erreurs respectives de $0.041$ et $0.009$ : l'erreur est réduite d'un facteur quatre environ pour deux fois plus d'évaluations. Deux pas particuliers ne peuvent toutefois pas calculer de seconde pente : en $\bar\sigma = 0$, il ne reste plus aucun bruit à estimer, et un pas partant de $\bar\sigma = \infty$ est de longueur infinie et ne peut s'écrire que sous la forme $\hat{\mathbf{x}}_0 + \bar\sigma_s \hat{\boldsymbol\epsilon}$. Le dernier pas vers $\bar\sigma = 0$ ainsi qu'un éventuel premier pas issu de $\bar\sigma = \infty$ restent donc des pas d'Euler, si bien que `heun_sample` consomme $2n - 1$ évaluations pour $n$ pas, ou $2n - 2$ en partant du bruit pur sur le chemin linéaire.

<!--en:c31e1113-->
L'utilité de cette seconde évaluation dépend étroitement de l'emplacement des pas. Sur un mélange unidimensionnel muni du champ exact, la méthode de Heun sur une grille uniforme s'incline devant celle d'Euler en deçà d'une quarantaine d'évaluations, alors que sur une grille resserrée au voisinage des données elle l'emporte à tous les budgets – tandis que ce même resserrement fait plus que doubler l'erreur de la méthode d'Euler (:numref:`sec_mdl-sampling-learned-dynamics`). :citet:`Karras.Aittala.Aila.ea.2022` ont dissocié deux choix que les échantillonneurs antérieurs confondaient – l'ordre du solveur et la répartition de ses pas – et concentrent les pas vers les données en espaçant uniformément $\bar\sigma^{1/\rho}$ :

<!--en:7a98d71a-->
suivis d'un dernier pas jusqu'à $\bar\sigma = 0$, avec $\bar\sigma_{\max} = 80$, $\bar\sigma_{\min} = 0.002$ et $\rho = 7$ pour des images à valeurs dans $[-1, 1]$. Le choix de la grille appartient en propre à l'échantillonneur, indépendamment du chemin d'entraînement, puisque `make_pred` convertit n'importe quel niveau de bruit dans l'horloge interne du réseau. La fonction `edm_grid` renvoie ces niveaux et `heun_sample` effectue des pas de Heun sur toute liste de niveaux fournie. Nous affichons ci-dessous la grille à dix pas associée à trois choix : espacement uniforme en temps sur le chemin à préservation de variance, espacement uniforme en temps sur le chemin linéaire, et grille de Karras et al., que nous appellerons grille EDM d'après le titre de leur article, *Elucidating the Design Space of Diffusion-Based Generative Models*.

<!--en:7c7180ce-->
Des grilles uniformes en temps présentent des profils radicalement différents en $\bar\sigma$. La grille à préservation de variance consacre quatre de ses dix pas à la plage allant de $152$ à $6.1$ et rejoint les données directement depuis $0.34$. La grille linéaire franchit tout l'intervalle au-dessus de $9$ en un seul pas depuis l'infini, puis répartit sept pas entre $4$ et $0.11$. La grille EDM démarre à $80$, consacre elle aussi quatre pas au-dessus de $4$, et concentre ses trois derniers niveaux en dessous de $0.12$. Déterminer quelle répartition convient le mieux à un modèle donné ne se lit pas directement sur ces chiffres ; nous le mesurons plus bas sur les images.

<!--en:298b0b39-->
### Intégrateurs exponentiels et solveurs multipas

<!--en:536b5947-->
La méthode de Heun paie son second ordre d'une deuxième évaluation par pas. Une voie plus économe part des coordonnées mêmes que nous utilisons depuis le début – et il s'avère que nous l'empruntions déjà sans le dire. Dans les coordonnées $\mathbf{x}$, l'EDO de flot de probabilité comporte une partie linéaire en $\mathbf{x}$ qui ne doit rien au réseau : sur le chemin à préservation de variance, par exemple, la dérive contracte $\mathbf{x}$ au taux $\tfrac12\beta(t)$ quel que soit le score, où $\beta(t)$ désigne le taux du calendrier de bruit. La solution exacte de cette partie linéaire est une décroissance exponentielle, ici le facteur $\alpha_t$, que la division par $\alpha_t$ élimine exactement. L'équation restante, $d\bar{\mathbf{x}} /
d\bar\sigma = \hat{\boldsymbol\epsilon}$, ne fait plus intervenir que le réseau. Intégrer analytiquement la partie linéaire pour n'approcher que le terme issu du réseau constitue le principe même d'un *intégrateur exponentiel* :cite:`Zhang.Chen.2023,Lu.Zhou.Bao.ea.2022`. DDIM, qui maintient $\hat{\boldsymbol\epsilon}$ constant sur le pas, en est le membre du premier ordre : le changement de coordonnées qui ramenait DDIM à la méthode d'Euler contenait déjà l'idée maîtresse de ces solveurs. Les membres d'ordre supérieur ne diffèrent que par la façon dont ils font varier $\hat{\boldsymbol\epsilon}$ au cours du pas. DPM-Solver :cite:`Lu.Zhou.Bao.ea.2022` l'évalue une seconde fois au point milieu du pas exprimé en $\log \bar\sigma$ (exercice :exref:`ex_samplers-dpm-solver`).

<!--en:779a3e66-->
On peut toutefois faire l'économie de cette seconde évaluation. Le pas précédent ayant déjà évalué $\hat{\boldsymbol\epsilon}$ au niveau que nous venons de quitter, une méthode *multipas* réutilise cette valeur en extrapolant linéairement $\hat{\boldsymbol\epsilon}$ à partir des deux dernières estimations jusqu'au milieu du pas courant. En notant $\Delta = \bar\sigma_s - \bar\sigma_t$ le pas courant, $\Delta'$ le pas précédent, et $\hat{\boldsymbol\epsilon}_t$, $\hat{\boldsymbol\epsilon}'$ les estimations évaluées à leurs points de départ respectifs, le pas d'Adams-Bashforth du second ordre s'écrit

<!--en:cbc435ea-->
Lorsque l'estimation du bruit ne varie pas d'un pas au suivant, cette mise à jour se réduit à DDIM ; sinon, le terme correctif suit cette variation pour une seule évaluation par pas. Le tout premier pas, dépourvu d'estimation antérieure, reste un pas d'Euler, tout comme le pas suivant immédiatement un départ en $\bar\sigma = \infty$, pour lequel $\Delta'$ est infini. DPM-Solver++(2M) :cite:`Lu.Zhou.Bao.ea.2025` applique le même principe à l'estimation de l'image propre en extrapolant par rapport à $\log \bar\sigma$ ; ce solveur et ses variantes constituent le choix habituel pour un budget de dix à vingt-cinq évaluations. La fonction `multistep_sample` applique la mise à jour ci-dessus le long de toute liste de niveaux.

<!--en:e2465226-->
### Qualité en fonction du nombre d'évaluations sur des images

<!--en:f5619541-->
Sur des images, le champ de vitesse est appris. Nous entraînons le U-Net conditionnel par classe de la :numref:`sec_diffusion-images` (environ 1,2 million de paramètres) sur la vitesse du chemin linéaire pendant dix mille mises à jour, soit quelques minutes sur un GPU. Un dixième de ses étiquettes sont remplacées par l'étiquette nulle, et nous échantillonnons à partir de la moyenne mobile de ses poids. Cet unique réseau servira dans tout le reste de la section. Les échantillonneurs sans guidage ($\gamma = 1$ ci-dessous) interrogent chaque classe à parts égales (l'échantillon $i$ recevant la classe $i$ modulo 10), les échantillonneurs guidés ($\gamma > 1$) évaluent en outre l'étiquette nulle, tandis que l'inversion et l'édition attribuent à chaque image sa propre étiquette.

<!--en:604989db-->
Nous évaluons 1000 échantillons par leur distance de Fréchet (FD) à 1000 images de test dans l'espace des caractéristiques de `d2l.FeatureCNN` (:numref:`sec_diffusion-images`). À cet effectif, deux sous-ensembles d'images réelles affichent déjà entre eux une FD légèrement inférieure à 1, avec des fluctuations de 0,15 à 0,2 d'un tirage d'images à l'autre (:numref:`subsec_diffusion-fd-reference`). Chaque mesure est donc répétée sur trois tirages de 1000 images de bruit, partagés entre tous les échantillonneurs afin d'apparier chaque comparaison, et résumée par sa moyenne plus ou moins la demi-étendue ; le plancher compare quant à lui les images de test à trois autres sous-ensembles réels. Un écart inférieur aux demi-étendues n'est pas significatif. La fonction `fd_runs` accepte également une échelle de guidage $\gamma$, dont nous nous servirons à la sous-section suivante ; $\gamma = 1$ correspond au champ conditionnel ordinaire.

<!--en:2e1878d0-->
Le plancher s'établit autour de 0,9. Le premier tableau tranche la question laissée en suspens plus haut, sur le chemin à préservation de variance muni de pas uniformes en temps, de sorte que DDIM avec $\eta = 0$ correspond à la méthode d'Euler sur la première grille affichée précédemment. Si le bruit frais corrigeait effectivement les erreurs qu'un échantillonneur déterministe conserve jusqu'au bout, $\eta = 1$ et la chaîne ancestrale devraient rattraper $\eta = 0$ à mesure que les pas raccourcissent, puis le dépasser avant mille pas.

<!--en:fe584eee-->
Ils s'en rapprochent, mais ne le dépassent jamais. Jusqu'à deux cents pas, $\eta = 0$ obtient à chaque budget une FD inférieure d'un tiers à près de moitié à celle de $\eta = 1$, bien au-delà des demi-étendues ; à mille pas, les trois méthodes terminent à moins de 0,2 environ les unes des autres, entre 1,3 et 1,5. Sur ce modèle, l'ajout de bruit frais n'a jamais aidé : à aucun budget un échantillonneur stochastique n'a battu $\eta = 0$ au-delà de la marge d'incertitude, et à mille pas la chaîne ancestrale fait tout juste jeu égal avec lui. Jusqu'à cent pas, c'est même la chaîne ancestrale qui perd le plus, affichant une FD de 8 à 11 environ en cinquante pas – pire que DDIM en dix pas (à peine plus de 5). Sa variance héritée du pas direct conviendrait à des données aussi étalées que le bruit, mais un vêtement est presque entièrement déterminé dès que le bruit devient faible, si bien que cet excès de variance doit se traduire par un mouchetage granuleux, que rendront visible les planches d'images à la fin de la sous-section suivante. DDIM évolue lui-même d'à peine un dixième au-delà de cent pas, et dès cinquante pas il s'approche à environ un tiers de point de la chaîne à mille pas pour un vingtième des évaluations : c'est le résultat central établi par :citet:`Song.Meng.Ermon.2020`.

<!--en:2c9aa0fb-->
Ce verdict défavorable au bruit frais reste propre à notre petit modèle et ne doit pas être extrapolé aux architectures de grande taille. Sur ImageNet en résolution $64 \times 64$, :citet:`Karras.Aittala.Aila.ea.2022` ont constaté qu'injecter une petite quantité finement ajustée de bruit avant chaque pas de Heun améliorait leur échantillonneur déterministe ; les échantillonneurs prédicteur-correcteur proposés par :citet:`song2021score` intercalent des pas de Langevin entre les pas du solveur pour un bénéfice analogue, et l'échantillonnage Restart :cite:`Xu.Deng.Cheng.ea.2023` réalise ses gains les plus nets aux grands budgets de calcul. Le mécanisme sous-jacent demeure le rappel de Langevin décrit plus haut : sur des données complexes, un grand modèle commet des erreurs que du bruit injecté ultérieurement peut encore résorber, et, pourvu que le nombre de pas soit suffisant, cette correction l'emporte sur la variance supplémentaire apportée par le bruit.

<!--en:687bfc98-->
Le second tableau compte les évaluations du réseau plutôt que les pas, puisque c'est là le coût réel d'un échantillon. Il compare la méthode d'Euler, la méthode de Heun et le solveur multipas pour environ 10 à 100 évaluations sur trois grilles : la grille linéaire, la grille EDM de Karras et al. avec $\rho = 7$, et cette même grille avec $\rho = 3$, qui déplace des niveaux du voisinage des données vers la zone de fort bruit. La méthode de Heun effectue environ moitié moins de pas et, sur les grilles EDM qui démarrent à un niveau fini, consomme une évaluation de moins que le budget nominal.

<!--en:91c99e59-->
Où ces deux tableaux se rejoignent-ils ? La figure rassemble sur un même axe d'évaluations du réseau les échantillonneurs du premier tableau et les trois solveurs évalués sur la grille linéaire.

<!--en:a1410a17-->
Les méthodes du second ordre atteignent les premières le plateau asymptotique de FD du modèle ($\approx 1.1$–$1.3$, situé environ $0.3$ au-dessus du plancher à échantillon fini) : sur la grille linéaire, la méthode de Heun atteint de $\approx 1.2$ à $1.3$ dès 20 évaluations de fonction, le solveur multipas du second ordre y parvient à 50 évaluations, tandis que la méthode d'Euler en exige de 50 à 100.

<!--en:29e9efbe-->
Le placement des pas compte tout autant que l'ordre du solveur. À 10 évaluations, la méthode d'Euler obtient $\approx 3.2$ sur la grille linéaire, $\approx 5$ sur la grille VP et $\approx 6.5$ sur la grille EDM ($\rho = 7$), tandis que la méthode de Heun obtient $\approx 1.6$ sur la grille linéaire contre de $12$ à $15$ sur EDM. Abaisser $\rho$ à $3$ (ce qui déplace les pas du voisinage des données vers le fort bruit) dégrade encore davantage les performances à 10 et 20 évaluations. Au-dessus de $\bar\sigma \approx 4$ (soit plusieurs fois l'écart-type des pixels $\approx 0.7$), l'image bruitée se confond presque avec un pur bruit gaussien et les trajectoires sont quasi rectilignes : la grille linéaire franchit la zone $\bar\sigma > 4$ en deux pas seulement ($\infty \to 9 \to 4$), alors que la grille EDM à 10 pas y consacre quatre pas et n'en laisse plus assez pour le régime intermédiaire où se forme la structure du vêtement.

<!--en:c41b2359-->
### Erreur d'intégration, guidage et choix d'un échantillonneur

<!--en:55bf586a-->
Jusqu'ici, seule la FD a départagé les échantillonneurs ; or la FD évalue un ensemble d'échantillons dans sa globalité. Elle ne dit pas à quelle distance chaque échantillon individuel se trouve du point qu'atteindrait une intégration exacte du champ à partir de la même image de bruit. Pour mesurer ce qu'un solveur perd au-delà de ce que perçoit la FD, nous intégrons chaque image de bruit à l'aide de 200 évaluations de la méthode de Heun en guise de référence, puis mesurons pour chaque solveur la distance en moyenne quadratique par pixel à cette référence.

<!--en:b4bcbdb1-->
Nous menons cette comparaison sur deux champs distincts, car le guidage modifie le champ intégré. Le guidage sans classifieur (:numref:`subsec_diffusion-images-guided`) extrapole de la prédiction non étiquetée vers la prédiction étiquetée selon $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing +
\gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$, de sorte que $\gamma = 1$ redonne le champ conditionnel et que chaque évaluation guidée coûte deux passes dans le réseau. Un champ qui extrapole au-delà de ses deux composantes variant plus rapidement le long d'une trajectoire, nous nous attendons à ce que chaque solveur ait besoin de davantage d'évaluations pour le suivre en $\gamma = 2$.

<!--en:6d2cdeba-->
Or les deux métriques divergent, et ce désaccord est instructif quant à la nature de la FD. À dix évaluations sans guidage, les échantillons de Heun s'écartent davantage de la référence que ceux d'Euler (une distance de 0,12 à 0,13 contre environ 0,1), alors même que leur FD est moitié moindre (environ 1,6 contre environ 3,2). La FD évalue la distribution globale des échantillons et non l'erreur ponctuelle commise sur chacun d'eux : un solveur peut fort bien dessiner un autre vêtement que la trajectoire exacte pour une image de bruit donnée tout en produisant un ensemble parfaitement réaliste.

<!--en:d80aa3e6-->
Comme prévu, le guidage rend le champ plus ardu à suivre. En $\gamma = 2$, la référence elle-même affiche une FD d'environ 2,1 à 2,3 puisque le guidage sacrifie une part de réalisme global au profit de l'accord avec la classe. À vingt évaluations, tous les solveurs restent encore de 0,4 à 1 point au-dessus de cette référence ; à cinquante évaluations, le solveur multipas a rejoint l'intervalle de la référence ou sa bordure, tandis que la méthode de Heun demeure de 0,15 à 0,2 point au-dessus et celle d'Euler d'environ 0,3 point. Les distances ponctuelles ne confirment toutefois qu'en partie cette prédiction : à vingt évaluations, la distance de Heun à la référence s'accroît d'un tiers à la moitié par rapport au cas sans guidage, mais celles d'Euler et du solveur multipas ne bougent que d'un sixième au plus, et à dix comme à vingt évaluations c'est le solveur multipas qui demeure le plus fidèle des trois à la trajectoire de référence. Sous guidage, seul le solveur multipas rejoint donc le plateau en cinquante évaluations (soit cent passes du réseau) ; les méthodes de Heun et d'Euler en réclament davantage, sans que le tableau précise combien.

<!--en:4d59de78-->
L'erreur d'intégration s'observe également à l'œil nu. Nous affichons ci-dessous huit images issues de quatre échantillonneurs à partir des huit mêmes images de bruit et étiquettes : la chaîne ancestrale à 50 pas, DDIM à 10 et à 50 pas, et la méthode de Heun sur la grille linéaire à 20 évaluations.

<!--en:b293731e-->
Les trois lignes déterministes se correspondent colonne par colonne, puisque ces échantillonneurs approchent une même transformation du bruit vers les images ; dix pas gomment des détails fins – tels que les motifs imprimés et les bords nets – sur lesquels s'accordent cinquante pas de DDIM et la méthode de Heun. La ligne ancestrale apparaît quant à elle granuleuse, parsemée de mouchetures sur les fonds comme sur les tissus : c'est l'excès de variance du premier tableau rendu directement visible.

<!--en:5bfc1105-->
Comment choisir dès lors un échantillonneur pour un nouveau modèle que nous n'avons pas encore étalonné ? Fixez un jeu d'images de bruit ainsi qu'une métrique d'évaluation, partez d'un solveur déterministe sur la grille du propre chemin d'entraînement du modèle, puis doublez le nombre d'évaluations jusqu'à ce que la métrique varie moins que sa dispersion naturelle d'une exécution à l'autre. L'écart résiduel relève alors du modèle lui-même : le mieux qu'un échantillonneur puisse faire est de cesser d'y ajouter sa propre erreur. Sur notre modèle, cette procédure s'arrête là où les courbes du graphique s'aplatissent – vers vingt évaluations pour la méthode de Heun – sans que l'ajout de bruit frais apporte le moindre gain. Sous guidage, elle s'arrête plus tard, autour de cinquante évaluations du solveur multipas, qui, avec une seule évaluation par pas et la plus faible erreur de trajectoire, constitue alors le meilleur choix par défaut. Toute grille empruntée à un article devrait subir le même test avant de supplanter la grille d'entraînement. À dix évaluations, aucun solveur n'a encore atteint le plateau ; l'atteindre en un ou deux pas exige une tout autre famille de modèles (:numref:`sec_diffusion-few-step`).

<!--en:93fd633d-->
## Inversion et édition

<!--en:c51fb937-->
Un échantillonneur déterministe intègre une équation différentielle, et une équation différentielle peut se parcourir dans les deux sens. L'intégrer à rebours associe à chaque image une image de bruit – son *code* – à partir de laquelle l'échantillonneur restitue l'image initiale. Ces codes permettent d'interpoler entre deux images. Le même échantillonneur, démarré depuis une image partiellement bruitée ou contraint à chaque pas, permet également d'éditer et de compléter des images sans aucun réentraînement.

<!--en:5a1fee50-->
### Le code latent

<!--en:676102e7-->
La fonction `ddim_invert` parcourt l'échantillonneur déterministe en montant, depuis une image en $t = 0$ vers le bruit. Chaque pas passe d'un niveau $t$ au niveau supérieur suivant $t' > t$ au moyen du pas d'Euler

<!--en:79434d1b-->
où l'estimation du bruit est lue à l'extrémité inférieure, le seul point dont dispose l'encodeur. Le tout premier pas, situé en $\bar\sigma = 0$ où le prédicteur n'est pas défini, évalue à la place l'image au niveau de bruit du palier suivant.

<!--en:0c6b723d-->
Le décodeur redescend quant à lui en utilisant $\hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_{t'}, \bar\sigma_{t'})$, évalué à l'extrémité supérieure. Les deux estimations différant de la variation de $\hat{\boldsymbol\epsilon}$ sur un pas, l'aller-retour demeure inexact même avec un champ parfait, et son erreur doit décroître avec la taille du pas comme toute erreur du premier ordre. Comme l'aller-retour parcourt un même champ dans les deux sens, son erreur mesure uniquement l'erreur de discrétisation des pas sur ce champ, que celui-ci coïncide ou non avec le champ vrai. Le champ appris pourrait néanmoins varier plus brusquement le long de ses trajectoires qu'un champ exact, auquel cas son aller-retour convergerait plus lentement. Nous encodons puis décodons 100 images de test, chacune munie de sa propre étiquette, en effectuant de 10 à 200 pas sur le chemin linéaire, et soumettons parallèlement les 20 000 points du mélange au même aller-retour avec le champ exact.

<!--en:871a1a0f-->
Les deux allers-retours sont inexacts, et leurs erreurs décroissent régulièrement : entre dix et cent pas, l'erreur en moyenne quadratique est divisée par environ six dans les deux cas – nettement moins que le facteur dix attendu au régime asymptotique du premier ordre – et, au-delà de cinquante pas, l'erreur sur les images diminue au moins aussi vite que sur le mélange. Le champ appris n'est donc pas plus irrégulier le long de ses trajectoires qu'un champ exact : seul subsiste l'effet de discrétisation des pas. À cinquante pas, l'erreur tombe entre 0,05 et 0,06 par pixel sur une plage allant de $-1$ à $1$, et la troisième ligne reproduit fidèlement les originaux ; à dix pas, elle s'élève à environ 0,19 et la deuxième ligne perd des détails tels que le motif à carreaux de la dernière chemise.

<!--en:38a37ed3-->
Les codes obtenus sont moins satisfaisants en eux-mêmes. Leur écart-type vaut environ 0,7 à dix pas et reste encore inférieur à 0,9 à deux cents pas : un code capable de restituer son image est ainsi plus étroit que le bruit initial pour lequel l'échantillonneur a été conçu. Un tel code n'a donc rien d'un tirage typique d'une loi normale centrée réduite, ce qui impose des précautions dès que l'on interpole entre deux codes ou que l'on en tire de nouveaux dans leur voisinage.

<!--en:65e47e36-->
Les méthodes qui éditent de vraies photographies par l'intermédiaire de leurs codes rencontrent une seconde difficulté, indépendante de la première. L'inversion suit la trajectoire d'un premier champ, tandis qu'un échantillonneur guidé intègre un champ différent : repartir du code avec guidage fait donc quitter cette trajectoire et ne restitue plus l'image d'origine. L'inversion à texte nul (null-text inversion) :cite:`Mokady.Hertz.Aberman.ea.2023` corrige ce décalage en optimisant à chaque pas le plongement (embedding) de l'étiquette nulle jusqu'à ce que l'échantillonneur guidé reproduise fidèlement l'image à partir de son code.

<!--en:7c9f7278-->
L'échantillonneur étant une fonction continue de son code, nous pouvons passer continûment d'une image à une autre en interpolant entre leurs codes. Un segment de droite constitue toutefois un mauvais chemin : à mi-parcours entre deux codes de même norme $r$ formant un angle $\omega$, la norme tombe à $r \cos(\omega/2)$, réduite d'un facteur voisin de $\sqrt{2}$ lorsque les codes sont quasi orthogonaux – comme le sont deux images de bruit indépendantes – et le décodeur n'a jamais été amorcé depuis un code aussi court. L'interpolation sphérique suit au contraire le grand cercle reliant les deux codes :

<!--en:52a5422e-->
ce qui préserve la norme des extrémités. Nous décodons huit points intermédiaires entre les codes à 50 pas de deux bottines issues du jeu de test ; l'appartenance à une même classe sur toute la ligne permet au décodeur d'utiliser une unique étiquette.

<!--en:875825fc-->
La silhouette évolue progressivement d'une bottine à l'autre, mais les images centrales ressemblent davantage à une superposition des deux bottines qu'à une troisième chaussure réaliste. L'interpolation sphérique maintient certes les codes sur la bonne sphère de norme, mais rien ne contraint le décodeur à projeter l'arc reliant deux bottines sur une troisième bottine plausible.

<!--en:e3c292ab-->
### Édition par bruitage partiel

<!--en:9490ddbf-->
L'inversion recherche le bruit qui restitue une image à l'identique. Pour éditer une image, nous souhaitons exactement l'inverse : un point de départ qui oublie les détails fins de l'entrée tout en préservant sa composition d'ensemble. :citet:`Meng.He.Song.ea.2022` bruitent donc directement une entrée grossière $\mathbf{y}$, telle qu'une esquisse ou un collage sommaire, par ajout de bruit frais jusqu'à un instant intermédiaire $t_0$ selon $\mathbf{x}_{t_0} = \alpha_{t_0}
\mathbf{y} + \sigma_{t_0} \boldsymbol\epsilon$, puis exécutent l'échantillonneur de $t_0$ jusqu'aux données. Le bruit masque les défauts de l'entrée étrangers aux images réelles, l'échantillonneur les remplace par des textures réalistes, et la disposition globale subsiste. L'instant $t_0$ règle l'équilibre entre fidélité à l'entrée et réalisme. Jusqu'où la qualité de ce compromis peut-elle aller ?

<!--en:86d978e1-->
Nos entrées grossières sont les dix images moyennes par classe – des silhouettes floues auxquelles ne ressemble aucun vêtement réel – chacune bruitée cent fois jusqu'à $t_0 \in \{0.3,
0.5, 0.7, 1\}$ puis intégrée à rebours en 25 pas de DDIM sous l'étiquette de sa classe. Nous affichons la distance quadratique par pixel à l'entrée (fidélité) ainsi que la FD des 1000 sorties (réalisme), la ligne $t_0 = 0$ correspondant aux entrées initiales.

<!--en:c3e8b8ef-->
Les entrées brutes affichent une FD de 85 à 87 ; à mesure que $t_0$ augmente, la distance à l'entrée s'accroît tandis que la FD diminue. En $t_0 = 0.3$, les sorties sont plus nettes que les images moyennes mais restent marbrées, avec une FD voisine de 30 comparable à celle de la chaîne ancestrale à dix pas, bien loin de tout échantillonneur déterministe. En $0.5$, elles évoquent des vêtements aux textures étranges (FD de 11 à 12). Ce n'est qu'en $0.7$ que la FD, autour de 4, rejoint celle des échantillonneurs déterministes à dix pas, mais seuls le contour général et la posture survivent alors de l'entrée initiale. En $t_0 = 1$, toute trace de l'entrée a disparu : chaque sortie est un nouvel échantillon de sa classe, doté d'une FD inférieure à 2, et comme les deux expériences partent des mêmes tirages de bruit, les lignes $0.7$ et $1$ se ressemblent fréquemment. Pour une entrée aussi rudimentaire qu'une moyenne de classe, le réalisme n'apparaît ainsi qu'à un niveau $t_0$ qui ne laisse subsister que peu de chose de l'entrée.

<!--en:d8ef96b5-->
### Inpainting

<!--en:6eeabbd8-->
Supposons maintenant connue une partie seulement d'une image – sa moitié supérieure, par exemple – et demandons au modèle d'en compléter le reste. Notons $\mathbf{m}$ le masque valant un sur les pixels connus et $\mathbf{y}$ leurs valeurs. À chaque niveau de bruit, nous savons à quoi doivent ressembler les pixels connus de $\mathbf{x}_s$ : $\alpha_s
\mathbf{y}$ augmenté d'un bruit d'échelle $\sigma_s$. L'inpainting par remplacement :cite:`song2021score,Lugmayr.Danelljan.Romero.ea.2022` effectue donc chaque pas de l'échantillonneur normalement, puis écrase les pixels connus par une copie fraîchement bruitée de $\mathbf{y}$ au nouveau niveau :

<!--en:cfa8c511-->
Ce remplacement reste une approximation. Chaque pas déplace tous les pixels comme si les pixels connus étaient libres, avant de les réécrire avec un bruit indépendant de l'endroit où le pas les avait menés. Les pixels inconnus ne prennent connaissance des pixels imposés qu'au travers de l'évaluation suivante du réseau sur l'image recomposée, de sorte que l'échantillonneur ne tire pas exactement selon la loi conditionnelle sachant les pixels observés. La fonction `inpaint` exécute l'échantillonneur un pas à la fois afin d'intercaler cette réécriture.

<!--en:15bf8d07-->
Nous conservons la moitié supérieure de huit images de test et demandons trois complétions pour chacune à partir de bruits différents, sous l'étiquette propre de chaque image. Les lignes successives présentent les moitiés connues, les trois complétions générées et les images originales.

<!--en:a08b45c5-->
La plupart des complétions prolongent la moitié connue en un vêtement plausible de sa classe, tout en variant nettement d'un tirage de bruit à l'autre. Le caractère approché de la méthode se trahit toutefois à la jonction : sur plusieurs complétions – le plus visiblement sur les chemises – la moitié inférieure adopte une texture ou une teinte légèrement différente de la moitié supérieure (l'exercice :exref:`ex_samplers-repaint` quantifie ce raccord et le corrige).

<!--en:89226247-->
Tous les échantillonneurs étudiés dans cette section intégraient le même champ entraîné et ne différaient que par leur manière de le parcourir. Quant au champ lui-même, nous l'avons accepté tel quel : il provenait d'une erreur quadratique non pondérée sur une cible choisie à l'avance. La section suivante examine pourquoi cette perte est légitime, et ce que modifient les choix de la cible, du chemin et de la pondération.

<!--en:30ac03ff-->
## Résumé

<!--en:6469307d-->
Comme l'entraînement ne dépend que de la distribution marginale de $\mathbf{x}_t$ à chaque instant $t$, un seul réseau entraîné prend en charge toute la famille d'échantillonneurs DDIM paramétrée par l'intensité de stochasticité $\eta \ge 0$. En $\eta = 0$, DDIM est déterministe et coïncide avec la méthode d'Euler appliquée à l'EDO de flot de probabilité $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$ dans les coordonnées remises à l'échelle $(\bar{\mathbf{x}}, \bar\sigma) = (\mathbf{x}/\alpha_t, \sigma_t/\alpha_t)$. Sur notre modèle Fashion-MNIST, les solveurs d'EDO déterministes surpassent systématiquement les échantillonneurs stochastiques ($\eta = 1$ et la chaîne ancestrale) aux budgets petits et modérés : la méthode de Heun du second ordre sur la grille linéaire rejoint le plateau de FD du modèle en environ 20 évaluations, tandis que le solveur multipas d'Adams-Bashforth du second ordre atteint le plateau sous guidage en 50 évaluations à raison d'une seule évaluation par pas. Parcourir l'EDO déterministe en sens inverse (`ddim_invert`) associe toute image à un code de bruit latent, permettant l'interpolation latente sphérique, l'édition d'images par bruitage partiel et l'inpainting par remplacement sans réentraînement.

<!--en:2294243a-->
## Exercices

<!--en:9856a47d-->
1. **Le pas direct et le membre markovien.** ● Conditionnellement à $\mathbf{x}_0$, tirez $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t
       \boldsymbol\epsilon$ ainsi que $\mathbf{x}_s$ selon l':eqref:`eq_diffusion-ddim-family` avec le même $\boldsymbol\epsilon$.
    1. Calculez la moyenne et la matrice de covariance de $\mathbf{x}_t$ sachant $\mathbf{x}_s$ et $\mathbf{x}_0$ par conditionnement de la loi gaussienne conjointe.
    1. Montrez que cette moyenne dépend de $\mathbf{x}_0$ sauf lorsque $\tilde\sigma$ prend sa valeur correspondant à $\eta = 1$, que la loi conditionnelle coïncide alors avec le pas direct $\mathbf{x}_t = (\alpha_t / \alpha_s) \mathbf{x}_s +
       \sqrt{\sigma_t^2 - (\alpha_t / \alpha_s)^2 \sigma_s^2}\,
       \boldsymbol\nu$ de la chaîne de bruitage de la :numref:`sec_diffusion-gaussian-paths`, et déduisez-en que cette chaîne est le seul membre de la famille dont le processus direct soit markovien.
    1. Montrez qu'en posant $\tilde\sigma = 0$ à chaque pas, le processus direct s'écrit $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t
       \boldsymbol\epsilon$ avec un unique vecteur $\boldsymbol\epsilon$ partagé par tous les instants. Pourquoi la régression d'entraînement ne peut-elle pas distinguer ces différents processus directs ?
   :exlabel:`ex_samplers-forward-step`

<!--en:3dd5c07c-->
1. **Données gaussiennes.** Supposons les données unidimensionnelles et distribuées selon $\mathcal{N}(0, v)$.
    1. Dans les coordonnées $(\bar x, \bar\sigma)$, montrez que l'estimation exacte du bruit vaut $\hat\epsilon = \bar\sigma \bar x / (v + \bar\sigma^2)$, qu'un pas déterministe allant de $\bar\sigma$ à $\bar\sigma'$ multiplie $\bar x$ par $(v + \bar\sigma \bar\sigma') / (v +
       \bar\sigma^2)$, et que le flot exact le multiplie par $\sqrt{(v +
       \bar\sigma'^2) / (v + \bar\sigma^2)}$.
    1. Montrez que le facteur multiplicatif du pas discret ne dépasse jamais le facteur exact, avec égalité uniquement pour $\bar\sigma' = \bar\sigma$. Qu'est-ce que cela implique pour la variance des échantillons déterministes de données gaussiennes sur une grille quelconque ?
    1. Considérez maintenant un membre quelconque de la famille de l':eqref:`eq_diffusion-ddim-step` avec $0 \leq \eta \leq 1$ et des estimations exactes. Exprimez la variance de $x_s$ après un pas issu de $x_t \sim \mathcal{N}(0, \alpha_t^2 v +
       \sigma_t^2)$ en fonction de $c = \sqrt{\sigma_s^2 -
       \tilde\sigma^2}$, puis montrez à l'aide de l'inégalité de Cauchy-Schwarz qu'elle demeure inférieure à la variance exacte $\alpha_s^2 v + \sigma_s^2$ et décroît lorsque $\eta$ augmente. Lesquelles des dispersions affichées dans cette section ce résultat explique-t-il ?
    1. Prenez $v = 0.25$, la variance d'une coordonnée d'un mode de `mix`. Calculez l'écart-type $s$ des échantillons déterministes issus de $x_1
       \sim \mathcal{N}(0, 1)$ sur les grilles à préservation de variance comportant 200, 50, 20, 10 et 5 pas. Comparez $2s^2$, la dispersion d'un nuage bidimensionnel ayant cet écart-type par coordonnée, à la valeur $0.5$ des données et aux dispersions affichées dans cette section. L'approximation par un mode gaussien isolé prédit-elle exactement la contraction du mélange, la surestime-t-elle ou la sous-estime-t-elle ?
   :exlabel:`ex_samplers-gaussian-data`

<!--en:934801a8-->
1. [extended] **Un échantillonneur du second ordre en log-SNR.** ●● DPM-Solver-2 :cite:`Lu.Zhou.Bao.ea.2022` franchit l'intervalle de $\bar\sigma$ à $\bar\sigma'$ en deux évaluations, la seconde étant placée au point milieu $\bar\sigma_m = \sqrt{\bar\sigma \bar\sigma'}$ en échelle $\log \bar\sigma$ : $\bar{\mathbf{x}}_m = \bar{\mathbf{x}} + (\bar\sigma_m - \bar\sigma)\,
   \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$ puis $\bar{\mathbf{x}}' = \bar{\mathbf{x}} + (\bar\sigma' - \bar\sigma)\,
   \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_m, \bar\sigma_m)$.
    1. Posons $h = \log(\bar\sigma / \bar\sigma')$. Écrivez la variation exacte de $\bar{\mathbf{x}}$ sur le pas comme une intégrale de $\hat{\boldsymbol\epsilon}$ le long de la trajectoire, et montrez que l'erreur locale de cette mise à jour est en $O(\bar\sigma h^3)$ tandis que celle du pas d'Euler est en $O(\bar\sigma h^2)$. Vous supposerez que $\hat{\boldsymbol\epsilon}$ est une fonction lisse de $\log \bar\sigma$ le long de la trajectoire et lipschitzienne par rapport à $\mathbf{x} =
       \bar{\mathbf{x}} / \sqrt{1 + \bar\sigma^2}$, donc de constante de Lipschitz d'ordre $1/\bar\sigma$ en $\bar{\mathbf{x}}$ aux grandes valeurs de $\bar\sigma$.
    1. Implémentez cette mise à jour à l'aide de l'interface `pred(x, alpha, sigma)`, en posant $\alpha = 1 / \sqrt{1 + \bar\sigma^2}$ et $\sigma = \bar\sigma
       \alpha$, et effectuez le dernier pas vers $\bar\sigma = 0$ par la méthode d'Euler. Comparez-la à `ode_sample`, `heun_sample` et `multistep_sample` pour environ 11, 21 et 51 évaluations, sur le mélange muni de `pred_exact` selon la distance à une référence à 1000 pas, et sur les images selon la FD.
    1. Répétez l'expérience avec des niveaux uniformément espacés en $\log \bar\sigma$ entre 80 et 0,002. Quelle combinaison de solveur et de grille l'emporte à chaque budget ?
   :exlabel:`ex_samplers-dpm-solver`

<!--en:512c2a12-->
1. **La variance inverse optimale.** ● Un pas stochastique allant de $t$ à $s$ se déplace vers la moyenne a posteriori $\alpha_s \hat{\mathbf{x}}_0 + \sigma_s \kappa
   \hat{\boldsymbol\epsilon}$ et ajoute un bruit gaussien de variance $v$ par coordonnée. :citet:`ho2020denoising` ont testé la variance du pas direct et la variance a posteriori ; :citet:`Bao.Li.Zhu.ea.2022` ont déterminé la variance optimale $v$ pour des données quelconques. Supposons les estimations exactes, et notons $\bar e_t =
   \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2 / d$ l'erreur par coordonnée de l'estimation exacte du bruit à l'instant $t$ en dimension $d$.
    1. La première question de l'exercice :exref:`ex_gaussian-paths-gaussian-reversal` de la :numref:`sec_diffusion-integration` montre que la vraie transition inverse $q(\mathbf{x}_s \mid \mathbf{x}_t)$ a pour matrice de covariance $\tau^2
       \mathbf{I} + c^2 \textrm{Cov}(\mathbf{x}_0 \mid \mathbf{x}_t)$, où $c$ désigne le coefficient de $\mathbf{x}_0$ dans la moyenne de $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$. Écrivez cette moyenne sous la forme $\alpha_s \mathbf{x}_0 + \sigma_s \kappa \boldsymbol\epsilon$ avec $\boldsymbol\epsilon = (\mathbf{x}_t - \alpha_t
       \mathbf{x}_0)/\sigma_t$, et déduisez-en que $\tau^2 = \tilde\sigma^2$ (la variance a posteriori) et que $c = k = \alpha_s - \sigma_s \kappa\,
       \alpha_t / \sigma_t$. Quelle est la moyenne de la vraie transition inverse ?
    1. Montrez que la valeur de $v$ minimisant l'espérance de la divergence KL de $q(\mathbf{x}_s \mid \mathbf{x}_t)$ vers le pas gaussien vaut $v^\star = \tilde\sigma^2 + k^2 \bar\sigma_t^2 \bar e_t$, et que $\bar e_t = 1 - \sigma_t^2\, \mathbb{E}\|\nabla \log
       p_t(\mathbf{x}_t)\|^2 / d$, de sorte que $v^\star$ se déduit du seul score.
    1. Montrez que $v^\star$ coïncide avec la variance a posteriori lorsque les données se réduisent à un point unique, et avec la variance du pas direct lorsque les données suivent une loi normale centrée réduite sur le chemin à préservation de variance.
    1. (Facultatif, code.) Estimez $\bar e_t$ sur le mélange muni de `pred_exact` sur la grille à préservation de variance à 50 pas, et comparez la dispersion de 20 000 échantillons issus du pas stochastique pour chacune des trois variances.
   :exlabel:`ex_samplers-optimal-variance`

<!--en:cbf31aa2-->
1. [code] **Inpainting avec harmonisation.** ● Les complétions produites par `inpaint` peuvent présenter une rupture avec la moitié connue le long de la frontière.
    1. Mesurez cette démarcation par la différence absolue moyenne entre les lignes 13 et 14 des complétions, rapportée à la même quantité mesurée sur les images de test réelles.
    1. RePaint :cite:`Lugmayr.Danelljan.Romero.ea.2022` permet aux deux moitiés d'échanger de l'information : après chaque pas descendant de $t$ à $s$, l'algorithme rebruite le résultat jusqu'à $t$ au moyen du pas direct puis répète le pas inverse, $r$ fois par niveau. Implémentez cette méthode pour $r \in \{1, 5, 10\}$ sur 50 niveaux et mesurez de nouveau la démarcation. Quel est le coût en évaluations de chaque répétition ?
    1. Tirez cinq complétions d'une même image de test pour chaque valeur de $r$. Quel est leur degré de variété ?
   :exlabel:`ex_samplers-repaint`

<!--en:ec7506f3-->
1. [code] **Édition vers une autre classe.** Utilisez le modèle conditionnel par classe de cette section et pilotez-le à l'aide de `d2l.make_pred(d2l.cfg(ema, c, gamma), lin, 'velocity')`, où `c` contient une étiquette par image.
    1. Bruitez 100 images de test de pantalons jusqu'à $t_0 \in \{0.3, 0.5, 0.7, 0.9\}$ puis intégrez à rebours en 25 pas de DDIM vers l'étiquette des robes, pour $\gamma = 1$ et $\gamma = 2$. Indiquez la fraction des sorties classées comme robes par `cnn` ainsi que la distance quadratique par pixel à l'entrée, comme dans la cellule d'édition.
    1. En partant d'un bruit pur, échantillonnez avec l'étiquette des pantalons et $\gamma = 1$ de $t = 1$ jusqu'à $t^*$, puis basculez sur l'étiquette des robes avec chacune des deux échelles de la question (a) jusqu'à $t = 0$ (`ddim_sample` accepte `t_start` et `t_end`), pour $t^* \in \{0.3, 0.5, 0.7, 0.9\}$. Tracez la fraction d'images classées comme robes en fonction de $t^*$, en regard de la courbe de (a) tracée en fonction de $t_0$, et comparez-les à l'instant d'engagement étudié à l'exercice :exref:`ex_gaussian-paths-commitment-time` de la :numref:`sec_diffusion-integration` sur le mélange.
    1. Montrez qu'avec un réseau exact, les deux expériences menées à même $\gamma$ et pour $t_0 = t^*$ produisent des sorties de même distribution. Quels écarts subsistent entre les deux courbes observées, et quelle en est l'origine ?

    *La partie (a) est adaptée du cours Berkeley CS180/280A, [Project 5A](https://cal-cs180.github.io/fa25/hw/proj5/parta.html) (automne 2025), section 1.7.3.*
   :exlabel:`ex_samplers-class-edit`

<!--en:98daaf49-->
[Discussions](https://d2l.discourse.group/t/36890)

<!--en:98ceeff4-->
Échantillonneurs de diffusion rapides, inversion et édition<br>**famille DDIM (η) · solveurs d'EDO de Heun et multipas · placement de la grille · inversion d'EDO et Slerp · édition par bruitage partiel · inpainting**

<!--en:83d68880-->
::: {.slide title="Pourquoi un seul réseau entraîné sert à de multiples échantillonneurs"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:ee74887b-->
- **L'entraînement ne dépend que des marginales à instant fixe $p_t(\mathbf{x}_t)$ :** la perte de régression ne fait jamais intervenir la transition conjointe $q(\mathbf{x}_s, \mathbf{x}_t \mid \mathbf{x}_0)$ entre deux niveaux de bruit $s < t$.

<!--en:4a488913-->
- **Familles inverses non markoviennes (Song, Meng et Ermon, 2020) :** toute transition de $t \to s$ qui préserve la marginale $\mathcal{N}(\alpha_s\mathbf{x}_0, \sigma_s^2\mathbf{I})$ est compatible avec le prédicteur entraîné $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$.

<!--en:bd3829ad-->
- **Trois leviers pour accélérer l'échantillonnage :** la stochasticité $\eta$, les solveurs d'EDO d'ordre supérieur (Heun / multipas) et le placement de la grille de pas ($\bar\sigma_i$).

<!--en:927163f2-->
::: {.slide title="La famille DDIM : répartir le budget de bruit"}

<!--en:b72e0277-->
[Pas inverses préservant les lois marginales]{.kicker}

<!--en:b973674d-->
- **Préservation des marginales pour tout $\tilde\sigma \in [0, \sigma_s]$ :** conditionnellement à $\mathbf{x}_0$, les termes orthogonaux de bruit conservé et de bruit frais ont des variances vérifiant $(\sigma_s^2 - \tilde\sigma^2) + \tilde\sigma^2 = \sigma_s^2$.

<!--en:d9e6501c-->
- **Paramètre de stochasticité DDIM $\eta \ge 0$ :** gradue $\tilde\sigma$ relativement à l'écart-type a posteriori direct à l'aide du rapport $\kappa = \bar\sigma_s/\bar\sigma_t < 1$.

<!--en:e231c8f4-->
::: {.slide title="Comparer DDIM (η = 0, 1) et la chaîne ancestrale"}

<!--en:7b41db4e-->
[EDO déterministe face aux chaînes stochastiques]{.kicker}

<!--en:0891a3fa-->
Choisir $\eta = 0$, $\eta = 1$ ou la variance ancestrale de Ho et al. définit trois processus inverses distincts à partir des mêmes prédictions $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ du réseau :

<!--en:23630098-->
- **$\eta = 0$ (DDIM déterministe = EDO d'Euler) :** $\tilde\sigma = 0$, d'où $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$, soit $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon}$ – un pas d'Euler exact de $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$.

<!--en:90054787-->
- **$\eta = 1$ (DDIM à variance a posteriori) :** $\tilde\sigma^2 = \sigma_s^2(1 - \kappa^2)$ est la variance conditionnelle exacte de $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ (exacte lorsque la donnée se réduit à un point unique).

<!--en:e45ea57b-->
- **Chaîne ancestrale :** utilise la variance plus élevée du pas direct $\sigma_t^2(1 - \kappa^2) = (\sigma_t^2/\sigma_s^2)\tilde\sigma_{\eta=1}^2$ (exacte pour des données $\mathcal{N}(\mathbf{0}, \mathbf{I})$ sur le chemin VP).

<!--en:06b4d705-->
::: {.slide title="Erreur de pas du premier ordre sur le mélange 2D" layout="tight"}

<!--en:b3f03045-->
[Prédicteur exact selon le budget de pas]{.kicker}

<!--en:3d5ba352-->
Exécuter DDIM ($\eta = 0, 1$) et la chaîne ancestrale munis du prédicteur exact `pred_exact` depuis $20{,}000$ départs pour $N \in \{5, 10, 20, 50, 200, 1000\}$ pas isole purement l'erreur de discrétisation :

<!--en:a7467eb7-->
- **Convergence du premier ordre en $O(1/N)$ :** la distance moyenne $L_2$ des échantillons en $\eta = 0$ à la trajectoire à 1000 pas diminue de moitié chaque fois que $N$ double ($0.40$ à $5$ pas $\to$ $0.21$ à $10$ $\to$ $0.04$ à $50$).

<!--en:e13a16b0-->
- **Contraction systématique des modes à pas grossiers :** en $N = 10$ pas, DDIM déterministe ($\eta = 0$) contracte la dispersion intra-mode à **$0.38$** (contre $0.48$ pour les vraies données), car maintenir $\hat{\boldsymbol\epsilon}$ constant sur une enjambée retire trop de bruit.

<!--en:a93e9303-->
::: {.slide title="Erreur de pas du premier ordre sur le mélange 2D (suite)" layout="tight"}

<!--en:b3f03045-2-->
[Prédicteur exact selon le budget de pas]{.kicker}

<!--en:f0d504a6-->
- **Pourquoi $\eta = 1$ contracte encore davantage ($0.32$) :** remplacer le bruit conservé corrélé $\hat{\boldsymbol\epsilon}$ par un bruit frais orthogonal $\boldsymbol\xi$ supprime le terme croisé strictement positif avec $\hat{\mathbf{x}}_0$, tandis que la chaîne ancestrale gonfle excessivement la dispersion jusqu'à **$0.52$**.

<!--en:03f24b62-->
::: {.slide title="Intégration du second ordre : prédicteur-correcteur de Heun"}

<!--en:b7783c2c-->
[Réduire l'erreur de discrétisation de O(h) à O(h²)]{.kicker}

<!--en:540d9aaa-->
- **Moyenne trapézoïdale des pentes :** effectue un pas d'essai d'Euler vers $\bar{\mathbf{x}}'$ puis moyenne les pentes initiale et finale ($2$ NFE/pas), abaissant l'erreur locale de $O(\Delta^2)$ à $O(\Delta^3)$.

<!--en:c81a22c5-->
- **Vérification quantitative sur $\mathcal{N}(\mathbf{0}, \mathbf{I})$ ($\bar\sigma: 1 \to 0.5$) :** le facteur exact vaut $0.7906$ ; Euler donne $0.7500$ (erreur $-0.0406$), tandis que Heun donne $0.8000$ (erreur $+0.0094$, soit $4.3\times$ plus faible).

<!--en:df160eb3-->
::: {.slide title="Intégrateurs exponentiels et solveurs multipas"}

<!--en:9d90d635-->
[Exactitude du second ordre pour une seule évaluation par pas]{.kicker}

<!--en:f3b32664-->
- **Coordonnées d'intégrateur exponentiel ($\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$) :** intègre analytiquement la dérive linéaire pour ne laisser que $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$, pilotée uniquement par le réseau de neurones.

<!--en:fa9977c7-->
- **Adams-Bashforth du 2e ordre (`multistep_sample` / DPM-Solver++) :** réutilise la pente mémorisée $\hat{\boldsymbol\epsilon}'$ du pas précédent $\Delta'$ pour extrapoler linéairement au point milieu à raison de **1 NFE par pas**.

<!--en:7d1a2af9-->
::: {.slide title="Placement de la grille : linéaire contre VP contre EDM"}

<!--en:e636bdeb-->
[Où un solveur doit-il concentrer ses évaluations ?]{.kicker}

<!--en:d014ea05-->
Karras et al. (2022) ont découplé la **grille de pas d'échantillonnage** $\{\bar\sigma_0, \ldots, \bar\sigma_N\}$ du calendrier d'entraînement en proposant la **grille EDM** polynomiale, espacée uniformément en $\bar\sigma^{1/\rho}$ ($\bar\sigma_{\max} = 80, \bar\sigma_{\min} = 0.002, \rho = 7$) :

<!--en:221b167d-->
- **Contraste d'allocation en $\bar\sigma = \sigma/\alpha$ :** sur un budget de 10 pas, les grilles VP et EDM dépensent $4$ pas à très fort bruit ($\bar\sigma > 4$, là où l'image est quasi gaussienne et les trajectoires rectilignes), alors que la grille linéaire saute $\infty \to 9 \to 4$ et place **$7$ de ses $10$ pas dans la bande critique $\bar\sigma \in [0.11, 4.0]$ où se forme la structure**.

<!--en:479480f9-->
::: {.slide title="Échantillonneurs déterministes contre stochastiques sur des vêtements"}

<!--en:f61326be-->
[Banc d'essai empirique selon le nombre de pas]{.kicker}

<!--en:3a9c6776-->
Sur le U-Net conditionnel par classe entraîné sur Fashion-MNIST, évaluation de la FD sur 1000 échantillons à travers trois tirages de bruit appariés (moyenne $\pm$ demi-étendue ; plancher réel-contre-réel voisin de $0.9$, demi-étendue de $0.15$–$0.2$) :

<!--en:de1648c2-->
- **DDIM déterministe ($\eta = 0$) domine à tout budget $\le 200$ pas :** abaisse la FD d'un tiers à près de moitié par rapport à $\eta = 1$ entre $10$ et $200$ pas, et approche dès $50$ pas ($\approx 1.7$–$1.8$) le plateau à $1{,}000$ pas ($\approx 1.3$).

<!--en:9ec3b90f-->
- **Pourquoi la chaîne ancestrale échoue à $\le 100$ pas :** sa variance de pas direct $\sigma_t^2(1 - \kappa^2)$ injecte beaucoup trop de bruit sur grille grossière, donnant $\mathrm{FD} \approx 8$–$11$ à $50$ pas (pire que DDIM à 10 pas, autour de $5.4$) et ne rejoignant $\eta = 0$ qu'à $1{,}000$ pas.

<!--en:b62e53aa-->
::: {.slide title="Ordre du solveur et grille de pas à nombre d'évaluations égal"}

<!--en:46fccc65-->
[Banc d'essai d'Euler, de Heun et du solveur multipas]{.kicker}

<!--en:6c65ad2f-->
Comparer Euler, Heun ($2$ NFE/pas) et le solveur multipas d'Adams-Bashforth du 2e ordre ($1$ NFE/pas) à **nombre d'évaluations du réseau (NFE)** égal sur trois grilles met en évidence la forte interaction entre placement des pas et ordre du solveur :

<!--en:287de2eb-->
::: {.slide title="Convergence de la FD selon le nombre d'évaluations du réseau"}

<!--en:fbaeacd5-->
[Atteindre le plateau asymptotique du modèle]{.kicker}

<!--en:cd0329d5-->
Tracer la FD en fonction du nombre total d'évaluations du réseau en axes log-log montre la rapidité avec laquelle chaque solveur sature le plafond asymptotique de qualité du modèle ($\mathrm{FD} \approx 1.15$–$1.30$) :

<!--en:0e455f05-->
- **20 évaluations suffisent avec Heun du 2e ordre :** sur la grille linéaire, Heun atteint $\mathrm{FD} \approx 1.2$–$1.3$ en seulement $20$ évaluations ($11$ pas), égalant $1{,}000$ pas ancestraux pour **$1/50\text{th}$ du calcul**.

<!--en:0f6bc60d-->
- **50 évaluations en multipas, 50 à 100 pour Euler :** le solveur multipas atteint $\approx 1.2$–$1.3$ dès $50$ évaluations sur la grille linéaire, là où Euler demeure encore à $\approx 1.4$–$1.5$.

<!--en:c9a3263b-->
- **Pourquoi les grilles EDM restent en retrait à $10$–$20$ NFE ici :** consacrer $40\%$ des pas à $\bar\sigma > 4$ dégarnit le régime intermédiaire où se forment les vêtements $28 \times 28$.

<!--en:b6849935-->
::: {.slide title="Erreur de trajectoire face à la FD sous guidage (γ = 1, 2)"}

<!--en:a684a361-->
[Comparaison des solveurs à une référence à 200 NFE]{.kicker}

<!--en:d5c4a253-->
Une FD plus basse traduit-elle toujours une plus faible erreur d'intégration de l'EDO image par image ? Mesure de la distance en moyenne quadratique (RMS) par pixel par rapport à une référence de Heun à 200 NFE, en parallèle de la FD en $\gamma = 1$ (conditionnel non guidé) et $\gamma = 2$ (CFG) :

<!--en:f9e1a285-->
- **FD distributionnelle face à l'exactitude ponctuelle des trajectoires :** à $10$ NFE ($\gamma = 1$), Heun présente une erreur RMS ponctuelle *plus élevée* qu'Euler ($0.12$–$0.13$ contre environ $0.1$) mais **une FD moitié moindre** (environ $1.6$ contre environ $3.2$) ; Euler floute les images vers la moyenne, tandis que Heun dessine des vêtements nets qui dépassent légèrement la trajectoire exacte.

<!--en:66920238-->
- **Sous guidage ($\gamma = 2$), le solveur multipas l'emporte :** extrapoler $(1-\gamma)\mathbf{u}_\varnothing + \gamma\mathbf{u}_c$ raidit l'EDO ; le multipas du 2e ordre obtient la plus faible erreur RMS de trajectoire tout en atteignant le plateau de FD en $\gamma = 2$ dès $50$ évaluations.

<!--en:fead584f-->
::: {.slide title="Visualiser les artefacts des échantillonneurs à bruit partagé"}

<!--en:36b77850-->
[Convergence déterministe contre mouchetage ancestral]{.kicker}

<!--en:6b03ffdb-->
Générer huit vêtements à partir exactement du même bruit initial $\mathbf{z}$ et des mêmes étiquettes de classe avec quatre échantillonneurs rend le tableau quantitatif immédiatement lisible :

<!--en:4c0fab78-->
- **Ligne 1 (ancestral, 50 pas) :** l'excès de variance du pas direct laisse un mouchetage poivre et sel visible sur les arrière-plans et les tissus.

<!--en:07fdb450-->
- **Ligne 2 (DDIM, 10 pas) :** lisse les motifs fins et le contour des cols.

<!--en:83d39a60-->
- **Lignes 3 et 4 (DDIM 50 pas contre Heun 20 NFE) :** concordent colonne par colonne en posture, ombrage et détails nets, confirmant leur convergence commune vers la même application d'EDO déterministe.

<!--en:56d0473d-->
::: {.slide title="Protocole pratique de sélection d'un échantillonneur"}

<!--en:ddfced43-->
[Comment régler l'échantillonnage pour un nouveau modèle]{.kicker}

<!--en:1e410eda-->
Le nombre optimal de pas dépendant de la résolution, du calendrier d'entraînement et de l'échelle de guidage $\gamma$, appliquer un protocole de doublement apparié lors du déploiement d'un nouveau modèle :

<!--en:88b1ce0e-->
1. **Figer des graines de bruit appariées et une métrique étalonnée :** tirer un tenseur fixe de bruit de validation $\mathbf{Z}$ ($n \ge 1{,}000$) et mesurer la FD face au plancher de référence réel-contre-réel au même effectif $n$.

<!--en:c9793c4d-->
2. **Démarrer en mode déterministe sur la grille d'entraînement d'origine :** utiliser Heun du 2e ordre (pour $\gamma = 1$) ou un solveur multipas du 2e ordre / DPM-Solver++(2M) (sous guidage $\gamma > 1$) sur la grille du chemin d'entraînement.

<!--en:d0b27102-->
3. **Doubler le NFE jusqu'à stabilisation dans la marge inter-graines :** dès que doubler les évaluations ($10 \to 20 \to 50 \to 100$) fait varier la FD de moins que l'étendue entre graines, l'erreur de discrétisation du solveur est négligeable, et tout écart résiduel au plancher réel relève de la capacité ou de l'entraînement du modèle.

<!--en:3b9842a6-->
::: {.slide title="Inversion déterministe par EDO : de l'image au code latent"}

<!--en:95218bad-->
[Parcourir l'EDO de flot de probabilité dans le sens direct]{.kicker}

<!--en:2b3bfc29-->
L'EDO de flot de probabilité étant déterministe et réversible, intégrer des pas d'Euler en montant de $t = 0$ vers $1$ (`ddim_invert`) encode toute image réelle $\mathbf{x}_0$ en un code de bruit latent $\mathbf{z} = \mathbf{x}_1$ :

<!--en:35d96e43-->
::: {.slide title="Analyser l'erreur d'inversion aller-retour et la norme du code"}

<!--en:27f9d156-->
[Pourquoi les codes inversés sont plus étroits que N(0, I)]{.kicker}

<!--en:b6a4250b-->
- **Décalage local des pentes :** Euler direct ($t \to t'$) évalue $\hat{\boldsymbol\epsilon}$ à l'extrémité inférieure $t$, tandis qu'Euler inverse ($t' \to t$) évalue $\hat{\boldsymbol\epsilon}$ à l'extrémité supérieure $t'$.

<!--en:b4cb1a1f-->
- **Erreur de discrétisation et non rugosité du champ :** lorsque le nombre de pas passe de $10 \to 50 \to 200$, l'erreur quadratique moyenne aller-retour chute de plus de $100\times$ ($\approx 0.035 \to \approx 0.003 \to 0.0002$), aussi bien sur le U-Net que sur l'oracle 2D exact.

<!--en:54f5ad84-->
- **Contraction de la norme des codes (`std` $\approx 0.7$–$0.85 < 1$) :** le schéma d'Euler direct sous-amplifie la variance sur les trajectoires courbes.

<!--en:05f31c43-->
::: {.slide title="Interpolation sphérique (Slerp) dans l'espace latent"}

<!--en:919a23ac-->
[Cheminer continûment entre deux images réelles]{.kicker}

<!--en:c3acfe97-->
Pourquoi ne pas interpoler linéairement ($(1 - u)\mathbf{z}_0 + u\mathbf{z}_1$) entre deux codes de bruit inversés $\mathbf{z}_0, \mathbf{z}_1 \in \mathbb{R}^{784}$ ?

<!--en:50f414de-->
- **Risque d'effondrement de la norme en grande dimension :** deux vecteurs gaussiens indépendants en dimension $d = 784$ sont quasi orthogonaux ($\omega \approx \pi/2$) de norme $r \approx \sqrt{d}$. Leur milieu linéaire $\frac{1}{2}(\mathbf{z}_0 + \mathbf{z}_1)$ est de norme $r / \sqrt{2} \approx 0.71\,r$, complètement hors de la coquille $\mathcal{N}(\mathbf{0}, \mathbf{I})$ sur laquelle le débruiteur a été entraîné.

<!--en:583f37ca-->
- **Interpolation linéaire sphérique (Slerp) :** tourne le long du grand cercle de rayon constant $r$ reliant $\mathbf{z}_0$ et $\mathbf{z}_1$ sous l'angle $\cos\omega = \frac{\mathbf{z}_0^\top \mathbf{z}_1}{\|\mathbf{z}_0\|\|\mathbf{z}_1\|}$ :
  $$\mathbf{z}_u = \frac{\sin\big((1 - u)\omega\big)\,\mathbf{z}_0 + \sin(u\omega)\,\mathbf{z}_1}{\sin\omega}, \qquad u \in [0, 1]$$

<!--en:a65a007d-->
::: {.slide title="Édition par bruitage partiel (SDEdit)" layout="tight"}

<!--en:817483fd-->
[Arbitrer entre fidélité à l'entrée et réalisme de l'échantillon]{.kicker}

<!--en:b5bc8d8d-->
À partir d'une esquisse grossière ou d'un composite flou $\mathbf{y}$ (ici les 10 silhouettes moyennes par classe, $\mathrm{FD} \approx 87$), **SDEdit** (Meng et al., 2022) bruite $\mathbf{y}$ jusqu'à un instant intermédiaire $t_0 \in (0, 1]$ puis intègre à rebours de $t_0$ jusqu'à $0$ :

<!--en:cc6d139e-->
- **Petit $t_0 = 0.3$ (haute fidélité, faible réalisme) :** maintient une faible erreur quadratique par pixel à l'entrée ($\approx 0.02$), mais le bruit est trop léger pour effacer le flou artificiel ($\mathrm{FD} \approx 30$).

<!--en:e0d7ade2-->
- **Compromis optimal $t_0 = 0.7$ :** le bruit efface le flou de haute fréquence tandis que $\alpha_{0.7} = 0.3$ préserve la posture et la silhouette globales, synthétisant des textures nettes ($\mathrm{FD} \approx 4$).

<!--en:6a14dc9b-->
- **Bruit complet $t_0 = 1.0$ :** oublie totalement $\mathbf{y}$ ($\mathrm{FD}$ inférieure à $2$).

<!--en:cf2dca5a-->
::: {.slide title="Édition par bruitage partiel (SDEdit) (suite)"}

<!--en:817483fd-2-->
[Arbitrer entre fidélité à l'entrée et réalisme de l'échantillon]{.kicker}

<!--en:7e58945b-->
À mesure que $t_0$ croît, la distance à l'entrée $\mathbf{y}$ augmente tandis que la FD diminue :

<!--en:53c32f85-->
::: {.slide title="Inpainting par remplacement sans réentraînement"}

<!--en:96b81cd3-->
[Conditionner sur des observations partielles de pixels]{.kicker}

<!--en:0a69ec22-->
Étant donné des pixels connus $\mathbf{y}$ sur un masque binaire $\mathbf{m} \in \{0, 1\}^{28 \times 28}$ (ici la moitié supérieure d'une image), l'**inpainting par remplacement** (Song et al., 2021) exécute des pas DDIM ordinaires et réécrit la zone masquée à chaque niveau $s$ par une copie fraîchement bruitée de $\mathbf{y}$ :

<!--en:45c76bff-->
- **Aucun réentraînement requis :** différents tirages de bruit initial engendrent diverses complétions plausibles de la moitié inférieure.

<!--en:42d2eda1-->
- **Limite au raccord :** le pas non masqué et la réécriture s'effectuant séparément, des ruptures de texture peuvent apparaître à la jonction de la ligne 14 (corrigées par les allers-retours de rééchantillonnage de RePaint ; Lugmayr et al., 2022).

<!--en:567c26bf-->
::: {.slide title="Vérification des acquis : DDIM, Heun et géométrie de Slerp"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:6b539ce5-->
Vérifier la maîtrise des solveurs de diffusion rapides et de l'inversion déterministe :

<!--en:8ef7ae23-->
1. **Fraction de bruit renouvelée en $\eta = 1$ :** sur une grille VP à 10 pas, le premier pas descend de $\bar\sigma_t = 152$ à $\bar\sigma_s = 59$. Comme $\mathrm{SNR} = 1/\bar\sigma^2$, quelle fraction $f = 1 - \mathrm{SNR}_t/\mathrm{SNR}_s$ de la variance du bruit au niveau $s$ est remplacée par du bruit frais $\boldsymbol\xi$ lorsque $\eta = 1$ ?

<!--en:5ccbe724-->
2. **Pourquoi l'échantillonnage ancestral mouchette les images à 50 pas :** pourquoi la chaîne ancestrale à 50 pas produit-elle des images granuleuses ($\mathrm{FD} \approx 8$–$11$) alors que DDIM à 50 pas ($\eta = 0$) est net ($\mathrm{FD} \approx 1.7$–$1.8$), bien que les deux fassent jeu égal à $1{,}000$ pas ?

<!--en:7b1b1db8-->
3. **Quand l'inversion aller-retour DDIM est-elle exacte ?** Sous un oracle de vitesse exact, pour quelle distribution de données `ddim_sample(ddim_invert(x0))` est-il exact en $1$ seul pas, et pourquoi l'interpolation linéaire entre deux codes $\mathbf{z}_0, \mathbf{z}_1$ échoue-t-elle ?

<!--en:557b98b6-->
**Réponses :**

<!--en:bf7b2738-->
1. $\kappa^2 = \mathrm{SNR}_t / \mathrm{SNR}_s = (\bar\sigma_s / \bar\sigma_t)^2 = (59 / 152)^2 \approx 0.151$, de sorte que $f = 1 - \kappa^2 \approx \mathbf{84.9\%}$ de la variance du bruit est remplacée par du bruit frais.

<!--en:e459bb30-->
2. La chaîne ancestrale injecte la variance du pas direct $\sigma_t^2(1 - \kappa^2) = (\sigma_t^2/\sigma_s^2)\tilde\sigma_{\eta=1}^2$. Sur une grille à 50 pas à faible bruit, $\sigma_t^2/\sigma_s^2 \gg 1$, ce qui réinjecte un bruit excessif alors que le vêtement est déjà presque figé ; à $1{,}000$ pas, $\sigma_t^2/\sigma_s^2 \approx 1$.

<!--en:b916dd2e-->
3. L'inversion est exacte en 1 pas lorsque $\hat{\boldsymbol\epsilon}$ est constant le long des trajectoires (une donnée réduite à un point unique). Pour deux codes orthogonaux de norme $r$, le milieu linéaire $\frac{1}{2}(\mathbf{z}_0 + \mathbf{z}_1)$ voit sa norme chuter à $r/\sqrt{2} \approx 0.71r$, hors de la coquille gaussienne unitaire.

<!--en:077f6107-->
::: {.slide title="Résumé : échantillonneurs rapides, inversion et édition"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:2749fff8-->
| Méthode / Outil | Règle de mise à jour en $(\bar{\mathbf{x}}, \bar\sigma) = (\mathbf{x}/\alpha, \sigma/\alpha)$ | Ordre et coût par pas | Résultat empirique clé et rôle |

<!--en:3b9db009-->
| **DDIM ($\eta = 0$)** | $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon}_t$ | 1er ordre ($O(h)$), 1 NFE | Euler exact sur l'EDO de flot ; exige $50$–$100$ NFE pour atteindre le plateau |

<!--en:b2f79ceb-->
| **DDIM stochastique ($\eta > 0$)** | $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sqrt{\sigma_s^2 - \tilde\sigma^2}\hat{\boldsymbol\epsilon} + \tilde\sigma\boldsymbol\xi$ | EDS du 1er ordre, 1 NFE | $\eta = 1$ utilise la variance a posteriori ; derrière $\eta = 0$ à $\le 200$ pas |

<!--en:dd654f99-->
| **Méthode de Heun** | Moyenne des pentes d'Euler initiale et d'essai | 2e ordre ($O(h^2)$), 2 NFE | Atteint le plateau asymptotique de FD en **$20$ NFE** sur grille linéaire |

<!--en:ab614edd-->
| **Multipas (AB2 / DPM++)** | $\bar{\mathbf{x}}_t + \Delta\big(\hat{\boldsymbol\epsilon}_t + \frac{\Delta}{2\Delta'}(\hat{\boldsymbol\epsilon}_t - \hat{\boldsymbol\epsilon}')\big)$ | 2e ordre ($O(h^2)$), 1 NFE | Réutilise la pente précédente ; meilleur solveur sous CFG ($\gamma = 2$) |

<!--en:8689de0c-->
| **Inversion DDIM et Slerp** | Euler direct $t: 0 \to 1$ ; arc de grand cercle | Erreur aller-retour en $O(h)$ | Encode les images réelles en codes de bruit $\mathbf{z}$ en préservant $\|\mathbf{z}\|$ |

<!--en:4258547b-->
| **SDEdit et inpainting** | Départ en $t_0 \in (0, 1)$ ou réécriture sur masque $\mathbf{m}$ | Sans réentraînement | $t_0$ arbitre entre fidélité et réalisme ; la réécriture du masque complète les zones manquantes |
