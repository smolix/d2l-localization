<!--en:a8bb76ca-->
# Débruitage et fonction de score

<!--en:75d7c82e-->
Un réseau entraîné en erreur quadratique apprend l'espérance conditionnelle de sa cible sachant son entrée (:numref:`sec_gan_beyond`). Lorsque nous corrompons une donnée propre $\mathbf{x}_0 \sim p$ par un bruit gaussien isotrope $\sigma \boldsymbol\epsilon$ pour former $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma \boldsymbol\epsilon$, le débruiteur optimal au sens des moindres carrés est donc la moyenne a posteriori $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$. D'après la *formule de Tweedie* :cite:`Robbins.1956,Miyasawa.1961,Efron.2011`, cette moyenne a posteriori est directement déterminée par le gradient de la log-densité des données bruitées, $\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$, appelé fonction de *score*. De plus, :citet:`Vincent.2011` a montré qu'entraîner un réseau par régression sur le score du noyau de perturbation gaussien ajuste $\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$ sans nécessiter l'accès à la densité sous-jacente $p$ des données.

<!--en:15fee751-->
Apprendre le score plutôt que la densité elle-même permet de contourner la constante de normalisation inextricable qu'imposent les modèles fondés sur l'énergie, tout en fournissant le champ de vecteurs requis pour engendrer des échantillons par MCMC fondé sur le gradient, telle la dynamique de Langevin. Dans cette section, nous introduisons d'abord un mélange de gaussiennes bidimensionnel sur lequel la densité, le score et la moyenne a posteriori admettent une expression exacte à tout niveau de bruit. Nous utilisons ce banc d'essai pour vérifier la formule de Tweedie, comprendre pourquoi un modèle de score entraîné à un unique niveau de bruit $\sigma$ ne peut restituer simultanément la structure locale des modes et leurs poids globaux, avant d'appliquer enfin le débruitage à un seul niveau de bruit aux images de Fashion-MNIST.

<!--en:5a419206-->
## L'exemple fil conducteur

<!--en:d04fb858-->
Nous souhaitons disposer d'une loi sur laquelle chaque grandeur de ce chapitre soit connue exactement à tout niveau de bruit, afin de pouvoir confronter chaque champ appris et chaque échantillonneur à la vérité terrain. Un mélange de gaussiennes dans le plan fera l'affaire. Le nôtre comporte trois composantes de moyennes $(-2.5, -1.5)$, $(2.5, -1.5)$ et $(0, 2.5)$, de poids de mélange $\pi_k = 0.5, 0.3, 0.2$ et d'écart-type commun $s = 0.5$ par coordonnée. Les modes étant bien séparés au regard de leur largeur, la densité creuse de profondes vallées entre eux, et l'inégalité des poids offre aux échantillonneurs matière à se tromper.

<!--en:372928da-->
Le *score* d'une densité $p$ est le gradient de son logarithme, $\nabla \log p(\mathbf{x})$, champ de vecteurs dirigé dans le sens où la densité croît le plus vite. Pour le mélange $p(\mathbf{x}) = \sum_k \pi_k\, \mathcal{N}(\mathbf{x}; \boldsymbol\mu_k, s^2\mathbf{I})$, il s'écrit

<!--en:f139bcdd-->
Chaque composante attire le point vers sa propre moyenne, et ces forces de rappel sont pondérées par les *responsabilités* $r_k(\mathbf{x})$, probabilités a posteriori que $\mathbf{x}$ provienne de la composante $k$ (:numref:`fig_diffusion-score-field`). Les poids $\pi_k$ n'interviennent qu'à travers ces responsabilités. Au voisinage d'un mode, l'une des responsabilités est proche de un quels que soient les poids : ceux-ci ne modifient donc le score que dans les vallées, là où résident très peu de points. Cette remarque paraît anodine, mais elle décidera de ce qu'un modèle de score est capable d'apprendre.

<!--en:5cf19119-->
![Le score est le gradient de la log-densité. À gauche : une densité bimodale en dimension un (en haut) et son score (en bas), nul aux deux modes ainsi qu'au fond de la vallée qui les sépare. À droite : l'exemple fil conducteur, avec sa densité représentée par des courbes de niveau ombrées et son champ de score par des flèches pointant vers les modes (longueurs des flèches écrêtées).](../img/mdl-diffusion-score-field.svg)

<!--en:2642f573-->
Le bruit laisse invariant le caractère gaussien d'un mélange : ajouter un bruit gaussien d'écart-type $\sigma$ à un tirage ajoute $\sigma^2$ à la variance de chaque composante, remplaçant $s^2$ par $s^2 + \sigma^2$, de sorte que la densité, le score et la moyenne a posteriori conservent une forme analytique fermée à tout niveau de bruit. La classe ci-dessous évalue ces trois quantités ; son argument `alpha`, facteur d'échelle appliqué au point propre, reste fixé à un jusqu'à la section suivante.

<!--en:deb00be0-->
Tout au long du chapitre, les échantillonneurs sur ce mélange sont évalués à l'aune des mêmes critères : la log-vraisemblance négative moyenne de leurs points sous la vraie densité, et trois indicateurs calculés par `summary`. Les *poids des modes* dénombrent chaque point auprès de la moyenne la plus proche. Les *points égarés* (strays) mesurent la fraction de points situés à une distance supérieure à $3s = 1.5$ de toutes les moyennes. La *dispersion* (spread) est la distance quadratique moyenne des points restants à la moyenne la plus proche ; comme elle écarte les points égarés, elle ne peut jamais excéder $(3s)^2 = 2.25$, et un échantillonneur beaucoup trop étalé se trahit avant tout par ses points égarés.

<!--en:9a67eaa1-->
Pour comparer visuellement des nuages de points 2D en complément de ces bilans numériques, `scatter_panels` trace un ou plusieurs ensembles d'échantillons côte à côte sur des axes partagés (en superposant éventuellement un jeu de données de référence `data` en gris clair) :

<!--en:b01a27a7-->
Que devrait afficher un échantillonneur parfait ? Les poids $0.5$, $0.3$ et $0.2$, au bruit d'échantillonnage près. En dimension deux, le carré de la distance d'un tirage gaussien à sa moyenne suit une loi exponentielle de moyenne $2s^2 = 0.5$ : une fraction $e^{-(3s)^2/(2s^2)} = e^{-4.5} \approx 1\%$ des points s'égare donc, et la dispersion des autres se situe légèrement sous $0.5$. Nous le vérifions sur 2000 tirages, qui constituent le jeu d'entraînement des expériences bidimensionnelles de cette section.

<!--en:866ab11a-->
Les tirages affichent exactement les valeurs prédites : ce sont les cibles visées par tout échantillonneur sur ce mélange. La log-vraisemblance négative appelle toutefois une mise en garde. Environ $2.5$ nats par point correspond à l'entropie du mélange : aucun modèle de densité n'obtient en moyenne un score plus bas sur des données fraîches, et les points issus d'un échantillonneur exact obtiennent environ cette valeur sous $p$. Pour un échantillonneur, il s'agit d'une cible à rejoindre et non d'une borne à battre : des points agglutinés au centre des modes obtiennent moins, et des points égarés dans les vallées obtiennent davantage.

<!--en:7c167b7d-->
## Le débruiteur optimal

<!--en:97ee1d18-->
La régression évoquée en ouverture admet deux cibles naturelles : le point propre et un vecteur pointant vers lui. L'identité qui relie leurs minimiseurs constitue le résultat central de cette section.

<!--en:c64fb05a-->
### Le bruit et la cible de régression

<!--en:8ceacdf9-->
Fixons un niveau de bruit $\sigma > 0$, tirons un point propre $\mathbf{x}_0 \sim p$ ainsi qu'un bruit issu de la loi normale centrée réduite $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, et formons le point bruité $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma \boldsymbol\epsilon$. Sa densité $p_\sigma$ est la densité des données lissée par une gaussienne de largeur $\sigma$, strictement positive et lisse partout même lorsque $p$ ne l'est pas. Un débruiteur $D$ est entraîné à minimiser $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$. L'erreur quadratique étant minimisée par l'espérance conditionnelle de la cible sachant l'entrée – propriété rappelée dès l'ouverture de cette section (:numref:`sec_gan_beyond`) –, le débruiteur optimal est la *moyenne a posteriori* $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$, c'est-à-dire la moyenne des points propres susceptibles d'avoir engendré $\tilde{\mathbf{x}}$, chacun pondéré par sa vraisemblance de l'avoir fait.

<!--en:27ec3d73-->
Cette même régression peut viser une autre cible. Sachant le point propre, le point bruité suit une loi gaussienne centrée en lui, et le score de cette densité conditionnelle s'écrit

<!--en:01bd9008-->
vecteur qui pointe du point bruité vers le point propre. Le *score matching par débruitage* (denoising score matching) ajuste un champ de vecteurs $\mathbf{s}_{\boldsymbol\theta}$ sur cette cible par régression :cite:`Vincent.2011` :

<!--en:d6e52403-->
Le minimiseur est à nouveau une moyenne conditionnelle, cette fois du score conditionnel, et le théorème de Vincent l'identifie : *le score des données bruitées est la moyenne a posteriori du score conditionnel*,

<!--en:55cd4860-->
La démonstration tient en deux lignes de formule de Bayes. La densité bruitée est la densité propre convoluée avec le bruit, $p_\sigma(\tilde{\mathbf{x}}) = \int p(\mathbf{x}_0)\, p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)\, d\mathbf{x}_0$. Dérivons sous le signe intégral, réécrivons le gradient du noyau comme le produit du noyau par le gradient de son logarithme, puis divisons par $p_\sigma(\tilde{\mathbf{x}})$ :

<!--en:88f14be5-->
La fraction n'est autre que la formule de Bayes pour la distribution a posteriori $p(\mathbf{x}_0 \mid \tilde{\mathbf{x}})$, de sorte que le membre de droite est la moyenne a posteriori du score conditionnel, ce qui établit l':eqref:`eq_diffusion-posterior-mean-score`. Rien dans ces deux lignes n'a utilisé le caractère gaussien du bruit ; les conditions autorisant la dérivation sous l'intégrale sont détaillées dans la :numref:`sec_mdl-denoising-score-matching`.

<!--en:f74c7fc4-->
La régression sur des cibles définies paire par paire ajuste donc le score de $p_\sigma$, densité que nous n'avons jamais eu besoin d'écrire. C'est toute la raison pour laquelle ce chapitre peut entraîner des modèles génératifs par simple régression : nous ne savons pas évaluer le score des données, mais nous savons évaluer celui du bruit que nous avons nous-mêmes ajouté.

<!--en:bc53a216-->
### La formule de Tweedie

<!--en:40d693bf-->
Les deux régressions – sur le point propre et sur $-\boldsymbol\epsilon/\sigma$ – ont des cibles reliées par la transformation $\mathbf{x}_0 \mapsto (\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2$, qui est affine à $\tilde{\mathbf{x}}$ fixé ; leurs minimiseurs, deux espérances conditionnelles, sont donc reliés par cette même transformation. En isolant la moyenne a posteriori, on obtient la *formule de Tweedie* :cite:`Efron.2011`,

<!--en:701440a2-->
Le meilleur débruiteur effectue un pas de taille $\sigma^2$ dans le sens du score de la densité bruitée (:numref:`fig_mdl-dyn-tweedie`). Un débruiteur, un score et un prédicteur de bruit ne sont ainsi que trois écritures d'une même moyenne a posteriori :

<!--en:8f3284ac-->
Un réseau entraîné à prédire l'une quelconque de ces trois quantités fournit immédiatement les deux autres.

<!--en:5bfb0b69-->
Le cas le plus élémentaire éclaire l'effet de ce pas. Supposons les données gaussiennes, $\mathcal{N}(\boldsymbol\mu, v\mathbf{I})$. Alors $p_\sigma = \mathcal{N}(\boldsymbol\mu, (v + \sigma^2)\mathbf{I})$ a pour score $-(\tilde{\mathbf{x}} - \boldsymbol\mu)/(v + \sigma^2)$, et la formule de Tweedie donne

<!--en:b9a9329e-->
Le débruiteur contracte l'écart bruité à la moyenne d'un facteur $v/(v + \sigma^2)$, et la variance a posteriori par coordonnée vaut $v\sigma^2/(v + \sigma^2)$. Pour $v = s^2 = 0.25$ et $\sigma = 0.3$, ce facteur vaut $0.74$, et l'erreur quadratique par coordonnée s'abaisse de $\sigma^2 = 0.09$ à $0.066$. Loin des vallées, la moyenne a posteriori de l'exemple fil conducteur se réduit à cette contraction vers la moyenne la plus proche ; sur l'ensemble des deux coordonnées d'un point, le débruitage devrait donc ramener l'erreur quadratique de $0.18$ à environ $0.13$.

<!--en:c2060065-->
### Un score appris

<!--en:9935cb26-->
Un score appris atteint-il ce débruiteur optimal ? Pour le vérifier, il nous faut un réseau, et ce chapitre emploie un même petit MLP pour toutes ses expériences en dimension deux. Outre les coordonnées du point, il reçoit des sinus et cosinus du niveau de bruit (et, dès la section suivante, d'un instant $t \in [0, 1]$ le long d'un chemin reliant les données au bruit). Ici, le niveau est fixe et ces caractéristiques demeurent constantes. À partir de la section suivante, un unique réseau couvre tous les niveaux et doit distinguer des niveaux voisins : les fréquences s'échelonnent donc de 1 à 64 radians par unité de $t$, de sorte que les composantes les plus rapides décrivent une dizaine de périodes sur $[0, 1]$. Les encodages positionnels de la :numref:`sec_positional-information`, conçus pour des positions entières de jetons se chiffrant en milliers, resteraient presque constants ou linéaires sur cet intervalle. Les générateurs en peu d'étapes de la :numref:`sec_diffusion-few-step` abaissent à nouveau ces fréquences, pour une raison qui y sera précisée.

<!--en:9ffdeccd-->
Une unique boucle d'entraînement sert pour tout le chapitre : Adam sur un mini-lot frais accompagné d'un bruit frais à chaque pas. Elle maintient également une moyenne mobile exponentielle (EMA) des poids, qui prend toute son importance à partir de la :numref:`sec_diffusion-images` ; sa chaîne de documentation détaille les autres options.

<!--en:cc58a369-->
Pour notre mélange, un réseau à deux couches cachées de 128 unités minimise l':eqref:`eq_diffusion-dsm` durant 2000 pas, chacun portant sur 256 des 2000 points d'entraînement avec un bruit renouvelé, et nous conservons le score appris comme fonction du seul point.

<!--en:e4b2a173-->
À $\sigma = 0.3$, nous bruitons 20 000 nouveaux points et comparons trois estimations du point propre : le point bruité lui-même, la moyenne a posteriori exacte et le pas de Tweedie calculé avec le score appris.

<!--en:42e51d7d-->
La moyenne a posteriori exacte abaisse l'erreur quadratique de $0.18$ à environ $0.13$, conformément à la prédiction gaussienne, et le pas de Tweedie fondé sur le score appris s'en approche à environ un pour cent près. Après 2000 pas sur 2000 points, le réseau constitue un débruiteur quasi optimal, et par conséquent un score exploitable.

<!--en:65c52458-->
En tant que score, la qualité est un peu moins flatteuse qu'il n'y paraît. Le score n'entre dans le débruiteur que multiplié par $\sigma^2 = 0.09$, et, en espérance, le surcroît d'erreur du pas de Tweedie par rapport à la moyenne a posteriori vaut exactement $\sigma^4$ fois l'erreur quadratique moyenne commise sur le score – le terme croisé s'annulant puisque l'erreur de la moyenne a posteriori est centrée sachant $\tilde{\mathbf{x}}$. L'écart d'environ $0.001$ traduit ainsi une erreur de score $\tfrac12\mathbb{E}\|\hat{\mathbf{s}} - \nabla \log p_\sigma\|^2$ d'environ $0.06$. Un débruiteur peut sembler presque parfait alors que son score présente encore un écart visible ; or c'est bien le score que suit un échantillonneur.

<!--en:24331c68-->
### Scores et constantes de normalisation

<!--en:931ccc28-->
Pourquoi apprendre un score plutôt qu'une densité ? Un réseau à sortie scalaire $E_{\boldsymbol\theta}$, appelée *énergie*, définit une densité par l'intermédiaire d'un *modèle fondé sur l'énergie*,

<!--en:91603da5-->
La constante de normalisation est ce qui confère un sens à l'apprentissage : la masse totale étant fixée, élever la densité sur les points d'entraînement l'abaisse nécessairement ailleurs. Malheureusement, $Z_{\boldsymbol\theta}$ est une intégrale sur tout l'espace d'entrée qui varie à chaque mise à jour, et le gradient de la log-vraisemblance fait intervenir $\nabla_{\boldsymbol\theta} \log Z_{\boldsymbol\theta} = -\mathbb{E}_{p_{\boldsymbol\theta}}[\nabla_{\boldsymbol\theta} E_{\boldsymbol\theta}]$, espérance qu'il faut estimer en échantillonnant selon le modèle, en pratique à l'aide d'une chaîne de Markov. Le score, lui, ignore totalement $Z_{\boldsymbol\theta}$, puisque $Z_{\boldsymbol\theta}$ ne dépend pas de $\mathbf{x}$ : $\nabla_{\mathbf{x}} \log p_{\boldsymbol\theta} = -\nabla_{\mathbf{x}} E_{\boldsymbol\theta}$.

<!--en:ea31d3ae-->
On compare un champ $\mathbf{s}$ aux données au moyen de la *divergence de Fisher*, distance quadratique moyenne entre les deux champs là où résident les données :

<!--en:5f365f80-->
Cette expression contient le score inconnu des données, que l'*identité de Hyvärinen* :cite:`Hyvarinen.2005` élimine par intégration par parties : à une constante additive près, $D_{\mathrm{F}}$ vaut $\mathbb{E}_{p}[\tfrac12\|\mathbf{s}\|^2 + \nabla \cdot \mathbf{s}]$, moyenne sur les données dépourvue de constante de normalisation comme de chaîne de Markov (:numref:`sec_mdl-score-matching`). Son second terme, $\nabla \cdot \mathbf{s}$, trace de la jacobienne de $\mathbf{s}$, exige toutefois une passe arrière par dimension d'entrée, coût prohibitif pour des images. Le débruitage supprime également ce surcoût : d'après le théorème de Vincent, l':eqref:`eq_diffusion-dsm` est égale à la divergence de Fisher vers $p_\sigma$ à une constante près.

<!--en:1dbdba49-->
## Limites d'un niveau de bruit unique

<!--en:9f81cb71-->
Un débruiteur entraîné à un seul niveau de bruit fournit le score d'une seule loi lissée, $p_\sigma$. Pour échantillonner selon $p$, c'est le score de $p$ que nous voudrions : la première question consiste donc à savoir quel $\sigma$ retenir.

<!--en:4c99c160-->
### Choix du niveau de bruit

<!--en:883be293-->
Un faible niveau de bruit pose deux problèmes. Le premier est d'ordre statistique. Pour des données admettant une densité lisse, comme notre exemple fil conducteur, la cible $-\boldsymbol\epsilon/\sigma$ croît en $1/\sigma$ tandis que le score moyen vers lequel elle pointe demeure borné : à petit $\sigma$, la cible est donc essentiellement constituée de bruit et le réseau l'ajuste mal. Même le score exact laisse subsister dans la perte la variance de la cible autour de sa moyenne conditionnelle, et en dimension $d$ ce plancher croît comme $d/\sigma^2$ lorsque $\sigma$ diminue (:numref:`sec_mdl-denoising-score-matching`). Une perte de débruitage qui plafonne nettement au-dessus de zéro n'est donc nullement le signe d'un mauvais réseau.

<!--en:2db2f752-->
Le second problème touche surtout les images, dont on pense qu'elles se concentrent au voisinage d'un ensemble de faible dimension au sein de l'espace des pixels :cite:`Bengio.Courville.Vincent.2013`. Prenons le cas extrême de données portées par une droite dans le plan. Le bruit épaissit cette droite en une bande transversalement à laquelle $p_\sigma$ est une gaussienne de variance $\sigma^2$, de sorte que le score transversal vaut $-\tilde{x}_2/\sigma^2$ à la distance signée $\tilde{x}_2$ de la droite (exercice :exref:`ex_denoising-data-on-a-line`). Sa pente, $-1/\sigma^2$, diverge lorsque $\sigma \to 0$. Transversalement à la bande, la cible $-\epsilon_2/\sigma$ coïncide exactement avec ce score, si bien que la difficulté n'y vient pas du bruit : le réseau doit représenter un champ qui se raidit en falaise à la traversée des données, tandis que, le long de la droite, les cibles ne sont pratiquement que du bruit.

<!--en:1b0d2c5e-->
Un fort niveau de bruit souffre du défaut inverse. La régression est bien conditionnée, mais sa solution est le score de $p_\sigma$, et non celui de $p$. Pour une unique composante gaussienne $\mathcal{N}(\boldsymbol\mu, s^2\mathbf{I})$ en dimension $d$, les deux scores valent respectivement $-(\mathbf{x} - \boldsymbol\mu)/(s^2 + \sigma^2)$ et $-(\mathbf{x} - \boldsymbol\mu)/s^2$, et la moyenne sous $p$ du carré de la norme de leur écart donne le biais

<!--en:fddbf6a0-->
Ce biais croît d'abord comme $\sigma^4$. Pour $s = 0.5$ et $d = 2$, il vaut $0.0004$ en $\sigma = 0.05$, $0.28$ en $\sigma = 0.3$ et $2.6$ en $\sigma = 1$, et le mélange bien séparé affiche presque les mêmes valeurs. Rapporté à l'amplitude du score propre, $\tfrac12 \mathbb{E}_p\|\nabla \log p\|^2 = d/(2s^2)$, il s'écrit $(\sigma^2/(s^2 + \sigma^2))^2$ et ne dépend plus que de $\sigma/s$. En moyenne quadratique, le score lissé reste à moins de $10\%$ du score propre tant que $\sigma < s/3 \approx 0.17$ : c'est donc aux alentours de ce seuil que le biais devrait commencer à peser.

<!--en:17233bb2-->
Entre ces deux écueils doit exister un meilleur niveau de compromis. Nous entraînons un réseau à chacun des sept niveaux échelonnés de $0.05$ à $1$, sur deux graines, et estimons la divergence de Fisher de l':eqref:`eq_diffusion-esm` de chacun par rapport au score propre sur 20 000 points de test, en regard du biais du score lissé exact.

<!--en:1bb1199e-->
L'erreur apprise dessine une courbe en U. Sur la droite, elle épouse la courbe de biais à environ $0.1$ près à partir de $\sigma = 0.5$ : les réseaux ajustent fidèlement leurs cibles lissées, mais ces cibles sont biaisées. Sur la gauche, elle remonte bien que le biais s'annule, car les cibles sont dominées par le bruit, au point que la seconde graine fait varier certaines erreurs de moitié ou davantage. Le meilleur compromis se situe entre $\sigma = 0.1$ et $0.2$ – soit un à deux cinquièmes de la largeur des composantes, au voisinage du seuil $s/3$ issu de l'analyse du biais – pour une erreur d'environ $0.15$ à $0.25$. Telle est la règle pour un niveau unique : mesurer $\sigma$ à l'échelle des données, et le choisir aussi petit que le réseau parvient encore à l'ajuster.

<!--en:787bf668-->
### Cécité aux poids des modes

<!--en:da5fd3bc-->
Une erreur de $0.2$ en divergence de Fisher paraît modeste, mais modeste par rapport à quoi ? Comparons l'exemple fil conducteur à une copie équipondérée de ses modes. Un modèle affecté de ces poids erronés perd $0.07$ nat de vraisemblance par point, valeur de leur divergence de Kullback-Leibler. Son score, en revanche, ne diffère du vrai score qu'à travers les responsabilités de l':eqref:`eq_diffusion-mixture-score`, lesquelles ne s'écartent que dans les vallées où $p$ est quasi nulle : la divergence de Fisher, qui moyenne sous $p$, s'en aperçoit à peine.

<!--en:2e897aa0-->
Nous calculons ces deux divergences par quadrature sur une grille $721 \times 721$ plutôt que par échantillonnage – car l'intégrande de Fisher se concentre dans les vallées où tombent très peu de tirages de Monte-Carlo –, puis répétons la comparaison lorsque les deux mélanges sont lissés par un même niveau de bruit.

<!--en:2c45aac2-->
Entre les deux mélanges propres, la divergence de Fisher vaut environ $10^{-5}$ – quatre ordres de grandeur sous les erreurs des réseaux entraînés, dont aucune n'est descendue sous $0.1$ –, alors que la divergence KL vaut $0.07$ nat. Un modèle de score entraîné au voisinage des données propres est donc incapable d'apprendre les poids : un champ doté de mauvais poids s'ajuste tout aussi bien qu'un champ doté des bons poids (:numref:`sec_mdl-fisher-divergence` ; exercice :exref:`ex_mdl-divergences-distances-score-blindness` de la :numref:`sec_mdl-scores`). Un score peut être excellent près des données tout en ignorant tout de la fréquence relative de chaque mode.

<!--en:70fc4225-->
Le bruit rend les poids visibles. À mesure que $\sigma$ augmente, les composantes s'étalent dans les vallées (:numref:`fig_diffusion-noise-ladder`), les responsabilités diffèrent là où $p_\sigma$ porte de la masse, et la divergence de Fisher remonte vers $10^{-3}$ en $\sigma = 0.5$ puis $10^{-2}$ en $\sigma = 1$, tandis que la divergence KL varie à peine. Même en $\sigma = 1$, cette divergence de Fisher demeure plus de dix fois inférieure à la moindre erreur du balayage : le bruit seul ne rend donc pas les poids faciles à apprendre. Ce qu'il change avant tout, c'est que les chaînes peuvent désormais franchir les vallées.

<!--en:2e457a0d-->
![L'exemple fil conducteur lissé par un bruit gaussien d'écart-type $\sigma$ croissant ; les croix repèrent les moyennes des composantes. À mesure que $\sigma$ augmente, les vallées séparant les modes se comblent, jusqu'à ne plus laisser en $\sigma = 2$ qu'une unique bosse étalée.](../img/mdl-diffusion-noise-ladder.svg)

<!--en:55a61c67-->
### Échantillonnage à l'aide d'un score

<!--en:e7291aa6-->
Un score suffit à tirer des échantillons, et le procédé le plus simple pour y parvenir a plus d'un siècle. Paul Langevin a écrit en 1908 une équation de ce type pour décrire une particule plongée dans un fluide, soumise à une force de dérive et heurtée aléatoirement par les molécules environnantes. Sous forme discrète, la *dynamique de Langevin* part d'un point quelconque et itère

<!--en:f0f7975e-->
avec un petit pas $h$. La dérive fait remonter le point le long de la log-densité, tandis que le bruit l'empêche de s'effondrer sur un mode. À la limite du temps continu, $p$ est la loi stationnaire dès que $\mathbf{s} = \nabla \log p$ (:numref:`sec_mdl-langevin-sampling`), et une chaîne exécutée assez longtemps oublie son point de départ. La mise à jour discrète introduit un léger biais : pour une gaussienne de variance $v$, sa variance stationnaire vaut $v/(1 - h/(4v))$, soit un excès de cinq pour cent pour nos composantes à $h = 0.05$. Rien dans l'itération ne faisant appel à une densité, n'importe quel champ de vecteurs peut la piloter, y compris un réseau entraîné qui ne dérive d'aucun potentiel.

<!--en:e6993ce0-->
Nous initialisons 2000 chaînes selon $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$, de façon que chaque mode en reçoive environ un tiers, et exécutons 2000 pas à $h = 0.05$ avec cinq champs : le score exact de $p$ ; les scores exacts de $p_\sigma$ en $\sigma = 1$ et en $\sigma = 0.3$, affichés sous les noms `p_1` et `p_0.3` ; et les deux réseaux du balayage entraînés à $\sigma = 0.3$, utilisés comme s'ils représentaient le score de $p$. Le champ exact à $0.3$ étant celui que les réseaux ont été entraînés à imiter, il permet de distinguer dans leur comportement ce qui relève du niveau de bruit et ce qui relève de leurs propres erreurs.

<!--en:3b3a0aa3-->
Avec le score exact de $p$, les chaînes devraient-elles aboutir aux poids $0.5$, $0.3$ et $0.2$ ? Oui, à condition que 2000 pas suffisent à faire oublier l'état initial. Les chaînes à $\sigma = 1$ devraient quant à elles échantillonner $p_\sigma$, dont les composantes ont une variance $s^2 + \sigma^2 = 1.25$ par coordonnée, cinq fois celle de $p$. Le calcul de l'échantillonneur parfait, en remplaçant $2s^2$ par $2 \cdot 1.25$, prédit $e^{-2.25/2.5} \approx 41\%$ de points égarés et une dispersion proche de $1$, soit seulement le double environ de celle des données.

<!--en:c8a5226a-->
Le score exact de $p$ conduit bien chaque chaîne dans un mode avec la bonne dispersion locale, mais les poids des modes restent figés à leurs proportions initiales ($\approx 1/3$ chacun). Les vallées séparant les modes culminant 10 à 12 nats au-dessus des modes en $-\log p$, le temps moyen d'échappement de Kramers est de l'ordre de $10^6$ pas pour $h = 0.05$ (exercice :exref:`ex_denoising-escaping-mode`) : 2000 pas ne permettent aucun mélange entre modes. À l'inverse, en $\sigma = 1$, le bruit comble les vallées, ce qui permet aux chaînes de se mélanger et de retrouver les vrais poids ($0.5, 0.3, 0.2$), mais elles échantillonnent alors la loi étalée $p_1$ (de variance par composante $s^2 + \sigma^2 = 1.25$, donnant $\approx 41\%$ de points égarés et une dispersion voisine de $1$).

<!--en:da97d00d-->
Les réseaux entraînés à $\sigma = 0.3$ approchent le score de $p_{0.3}$ (variance par composante de $0.34$, $\approx 4\%$ de points égarés et dispersion $\approx 0.6$). Bien que le score exact de $p_{0.3}$ ne franchisse pratiquement pas ses barrières de 7 à 9 nats en 2000 pas (déplaçant le mode principal d'au plus $0.03$), les réseaux appris transfèrent davantage de masse d'un mode à l'autre, car leurs erreurs d'approximation dans les vallées pauvres en données y créent des couloirs artificiels de dérive.

<!--en:f7f7c739-->
Un niveau de bruit unique se heurte ainsi à un compromis fondamental : un petit $\sigma$ préserve la finesse des modes mais piège les chaînes et laisse la divergence de Fisher aveugle aux poids des modes, tandis qu'un grand $\sigma$ mélange rapidement les chaînes entre modes mais n'échantillonne qu'une densité fortement lissée. La :numref:`sec_diffusion-gaussian-paths` lève ce dilemme en opérant un recuit à travers tous les niveaux de bruit, du plus grossier au plus fin.

<!--en:8b205eab-->
## Débruitage d'images

<!--en:204e861a-->
Que subsiste-t-il de tout cela hors du plan ? Rien dans la perte de débruitage ne dépend de la dimension des données : elle s'applique donc telle quelle aux images. Ce que nous perdons, c'est l'étalon exact : la moyenne a posteriori d'images naturelles ne pouvant être calculée exactement, nous comparons le réseau au meilleur débruiteur calculable, à savoir un débruiteur linéaire. Nous utilisons Fashion-MNIST (:numref:`sec_fashion_mnist`), dont les pixels sont ramenés dans $[-1, 1]$ – chargés et affichés par deux petites fonctions utilitaires –, avec un bruit d'écart-type $\sigma = 0.5$. Le réseau empile quatre convolutions $3 \times 3$ à 32 canaux munies d'activations SiLU, entraînées par la même boucle que le réseau de score durant 600 pas sur des mini-lots de 128 images avec un bruit renouvelé à chaque pas. Nous l'entraînons deux fois, à partir de deux graines distinctes, afin d'accompagner chaque résultat d'une seconde exécution indépendante. Comme il prédit le bruit $\boldsymbol\epsilon$, sa sortie divisée par $-\sigma$ fournit d'après l':eqref:`eq_diffusion-three-predictions` un score des images bruitées en dimension $784$, obtenu sans jamais écrire la moindre densité, et $\tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}$ donne l'image débruitée.

<!--en:e276f188-->
Ces fonctions utilitaires étant en place, nous chargeons les images de Fashion-MNIST ramenées dans $[-1, 1]$, définissons l'objectif de prédiction de bruit `noise_loss` à $\sigma = 0.5$, puis entraînons deux graines du débruiteur convolutif à quatre couches durant 600 pas à l'aide de `d2l.train_regression` :

<!--en:54cf8736-->
La perte – l'erreur quadratique par pixel commise sur le bruit prédit – se stabilise au voisinage de $0.12$ pour les deux graines, loin au-dessus de zéro. Multipliée par $\sigma^2 = 0.25$, elle correspond à l'erreur quadratique de l'image débruitée, soit environ $0.03$ par pixel ; l'évaluation ci-dessous le confirme sur des images que le réseau n'a jamais vues.

<!--en:5d429226-->
Passons à la référence : le meilleur débruiteur *linéaire*. Si les images suivaient une loi gaussienne de moyenne $\boldsymbol\mu$ et de covariance $\boldsymbol\Sigma$, la formule de Tweedie redonnerait la contraction du cas gaussien étudié plus haut, appliquée le long de chaque vecteur propre de $\boldsymbol\Sigma$ avec son facteur propre $\lambda/(\lambda + \sigma^2)$ :

<!--en:c8bc8e0b-->
Ce *filtre de Wiener* conserve les directions selon lesquelles les images varient davantage que le bruit et atténue les autres ; c'est le meilleur débruiteur affine pour toute loi possédant cette moyenne et cette covariance (exercice :exref:`ex_denoising-linear-denoiser`). Nous estimons $\boldsymbol\mu$ et $\boldsymbol\Sigma$ sur les 60 000 images d'entraînement et comparons l'erreur quadratique par pixel de l'entrée bruitée, du filtre de Wiener et des deux réseaux sur 1000 images de test ; à côté de chaque moyenne, la cellule affiche son erreur type sur les images. Les lignes de la figure montrent successivement les images propres, leurs versions bruitées, la sortie du filtre et celle du premier réseau.

<!--en:2296cf05-->
L'entrée bruitée présente une erreur quadratique par pixel de $\sigma^2 = 0.25$, le filtre linéaire optimal de Wiener atteint $\approx 0.045$, et les deux réseaux convolutifs à quatre couches descendent à $\approx 0.031$ (soit une erreur inférieure de $30\%$, séparée par plus de 20 erreurs types). Tandis que le filtre de Wiener contracte chaque image vers un unique sous-espace linéaire global en laissant subsister des contours flous et du grain résiduel en arrière-plan, le réseau convolutif projette les points bruités vers la variété non linéaire des images de vêtements (comparer à l'exercice :exref:`ex_denoising-data-on-a-line`). Comme la moyenne a posteriori moyenne néanmoins toutes les images propres compatibles avec $\tilde{\mathbf{x}}$, les fines textures de haute fréquence détruites par le bruit restent remplacées par une moyenne lisse. Transformer un débruiteur en un générateur préservant la netteté exige d'intégrer à travers plusieurs niveaux de bruit (:numref:`sec_diffusion-gaussian-paths` et :numref:`sec_diffusion-integration`).

<!--en:30ac03ff-->
## Résumé

<!--en:bc779829-->
Minimiser l'erreur quadratique de débruitage $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$ pour $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ restitue la moyenne a posteriori $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$. D'après le théorème de Vincent et la formule de Tweedie, $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$, de sorte que prédire le point propre $\hat{\mathbf{x}}_0$, le bruit $\hat{\boldsymbol\epsilon}$ ou le score $\hat{\mathbf{s}} = -\hat{\boldsymbol\epsilon}/\sigma$ ne constitue que trois reparamétrisations affines d'une seule et même espérance conditionnelle. Apprendre le score évite à la fois la constante de normalisation inextricable $Z_{\boldsymbol\theta}$ des modèles fondés sur l'énergie et la trace jacobienne $\nabla \cdot \mathbf{s}$ du score matching explicite. Un niveau de bruit unique $\sigma$ se heurte toutefois à un compromis sévère : un petit $\sigma$ engendre des cibles de forte variance, des gradients abrupts au voisinage des variétés de données de faible dimension, une cécité de la divergence de Fisher aux poids des modes et des chaînes de Langevin incapables de se mélanger, tandis qu'un grand $\sigma$ assure un mélange rapide et retrouve les poids des modes, mais n'échantillonne que la densité fortement lissée $p_\sigma$.

<!--en:2294243a-->
## Exercices

<!--en:1ad13b34-->
1. **Apprendre sans normalisation.** Considérez le modèle unidimensionnel
   $\tilde{p}(x) = \exp(-E(x))$ où $E(x) = (x - \mu)^2 / (2 \tau^2)$, ajusté
   sur des données $x_1, \ldots, x_n$ prenant au moins deux valeurs distinctes.
    1. Maximisez $\sum_i \log \tilde{p}(x_i)$ par rapport à $\mu$ et $\tau$ sans
       normaliser. À quoi ressemble $\tilde{p}$ loin des données à mesure que
       l'objectif s'approche de sa borne supérieure ?
    1. Recommencez avec le modèle normalisé $\tilde{p} / Z$. Quel terme de
       l'objectif empêche la dégénérescence observée à la première question, et
       quel est le maximiseur ?
    1. Une énergie neuronale se termine habituellement par une couche linéaire
       dotée d'un biais de sortie $c$. Montrez que la densité normalisée de
       l':eqref:`eq_diffusion-ebm` ne dépend pas de $c$. Quel est l'effet sur
       $c$ d'une montée de gradient appliquée uniquement à
       $-\sum_i E_{\boldsymbol{\theta}}(\mathbf{x}_i)$ ?
   :exlabel:`ex_denoising-learning-without-normalization`

<!--en:6e8f9333-->
1. [code] **Estimer la constante de normalisation.** Une méthode directe pour
   calculer la constante de normalisation
   $Z = \int e^{-E(\mathbf{x})}\, d\mathbf{x}$ d'une énergie est
   l'échantillonnage préférentiel (:numref:`sec_mdl-bayes-importance`) : tirez
   $\mathbf{x}_1, \ldots, \mathbf{x}_n$ selon une loi de proposition $q$ et
   faites la moyenne des poids $w_i = e^{-E(\mathbf{x}_i)} / q(\mathbf{x}_i)$,
   dont l'espérance vaut $Z$. Prenez $E(\mathbf{x}) = \|\mathbf{x} - \mathbf{m}\|^2 / 2$,
   de sorte que la loi cible est $\mathcal{N}(\mathbf{m}, \mathbf{I})$ à une
   constante de normalisation près, et choisissez pour loi de proposition
   $q = \mathcal{N}(\mathbf{0}, \mathbf{I})$.
    1. Établissez la relation
       $w / Z = \exp(\mathbf{m}^\top \mathbf{x} - \|\mathbf{m}\|^2 / 2)$ et
       montrez, à l'aide de la fonction génératrice des moments d'une
       gaussienne, que $\mathbb{E}_q[w / Z] = 1$ et
       $\mathbb{E}_q[(w / Z)^2] = \exp(\|\mathbf{m}\|^2)$. Déduisez-en que
       l'erreur type relative de l'estimateur à $n$ échantillons vaut
       $\sqrt{(e^{\|\mathbf{m}\|^2} - 1) / n}$. Combien d'échantillons faut-il
       pour atteindre une erreur relative de $0.1$ lorsque
       $\|\mathbf{m}\|^2 = 20$ ?
    1. Soit $\mathbf{m}$ le vecteur dont toutes les composantes valent un en
       dimension $d$, de sorte que la proposition n'est décalée que d'un seul
       écart-type sur chaque coordonnée. Avec $n = 10^5$, estimez $Z$ pour
       $d \in \{2, 4, 8, 16, 32\}$, rapportez le quotient de l'estimation par la
       vraie valeur $Z = (2\pi)^{d/2}$ ainsi que la *taille d'échantillon
       effective* $(\sum_i w_i)^2 / \sum_i w_i^2$, et comparez ces deux quantités
       aux prédictions de la première question (la taille d'échantillon effective
       devrait avoisiner $n\, e^{-\|\mathbf{m}\|^2}$). Pourquoi dépasse-t-elle sa
       prédiction dès que $d$ est grand, et qu'est-ce que cela implique quant à
       son emploi comme outil de diagnostic ?
    1. Une image comporte des centaines de milliers de coordonnées. Qu'indiquent
       vos résultats sur l'estimation de la constante de normalisation d'un
       modèle d'images fondé sur l'énergie, et sur son entraînement par maximum
       de vraisemblance ?
   :exlabel:`ex_denoising-log-normal-weight`

<!--en:da1e0253-->
1. **Données portées par une droite.** Supposons les données concentrées sur le
   premier axe de coordonnées de $\mathbb{R}^2$, $\mathbf{x}_0 = (u, 0)$ où
   $u \sim q$ pour une densité lisse strictement positive $q$ sur $\mathbb{R}$,
   si bien que $p$ n'admet pas de densité sur $\mathbb{R}^2$.
    1. Montrez que
       $p_\sigma(\tilde{\mathbf{x}}) = q_\sigma(\tilde{x}_1)\, \mathcal{N}(\tilde{x}_2;\, 0, \sigma^2)$,
       où $q_\sigma$ désigne la convoluée de $q$ par $\mathcal{N}(0, \sigma^2)$,
       et écrivez le score $\nabla \log p_\sigma$.
    1. Montrez que la seconde composante du score a un carré moyen égal à
       $1 / \sigma^2$ sous $p_\sigma$ et une pente $-1 / \sigma^2$ en
       $\tilde{x}_2$. Que deviennent ces deux quantités lorsque $\sigma \to 0$,
       et qu'est-ce que cela signifie pour un réseau chargé de représenter le
       score à faible niveau de bruit ?
    1. Appliquez la formule de Tweedie de l':eqref:`eq_diffusion-tweedie`. Quel
       effet le débruiteur optimal produit-il sur chaque coordonnée de
       $\tilde{\mathbf{x}}$, et quelle opération géométrique réalise-t-il ?
    1. Supposons désormais les données portées par un sous-espace vectoriel de
       dimension $k$ de $\mathbb{R}^d$. Calculez le carré moyen de la composante
       du score orthogonale à ce sous-espace.
   :exlabel:`ex_denoising-data-on-a-line`

<!--en:4a6fae78-->
1. **Données à deux points et plancher de perte.** Soit
   $p = \tfrac12 \delta_{-1} + \tfrac12 \delta_{+1}$ en dimension un, bruitée au
   niveau $\sigma$.
    1. Calculez la moyenne a posteriori $\mathbb{E}[x_0 \mid \tilde{x}]$ par la
       formule de Bayes et montrez qu'elle vaut
       $\tilde{x} + \sigma^2 \frac{d}{d\tilde{x}} \log p_\sigma(\tilde{x})$,
       conformément à la formule de Tweedie de l':eqref:`eq_diffusion-tweedie`.
    1. Que renvoie le débruiteur optimal en $\tilde{x} = 0$ ? Pourquoi est-ce la
       meilleure réponse au sens de l'erreur quadratique alors même qu'il ne
       s'agit pas d'une valeur propre possible ?
    1. Écrivez le minimum de l':eqref:`eq_diffusion-dsm` sous la forme
       $\frac{1}{2 \sigma^4}\, \mathbb{E}\big[\operatorname{tr} \textrm{Cov}(\mathbf{x}_0 \mid \tilde{\mathbf{x}})\big]$,
       et montrez qu'il est strictement positif pour toute loi de données qui
       n'est pas concentrée en un point unique.
    1. Pour la loi à deux points, exprimez ce minimum comme une intégrale
       unidimensionnelle sur $\tilde{x}$ et évaluez-le par quadrature pour
       $\sigma \in \{0.25, 0.5, 1, 2\}$. Multipliez chaque valeur par
       $2\sigma^2$ afin de l'exprimer dans les unités de la perte de prédiction
       du bruit. Expliquez pourquoi ce plancher rééchelonné tend vers zéro
       lorsque $\sigma \to 0$, ainsi que lorsque $\sigma \to \infty$.
   :exlabel:`ex_denoising-regression-identity`

<!--en:440462d9-->
1. [code] **Le meilleur débruiteur linéaire.**
    1. Montrez que le filtre de Wiener de l':eqref:`eq_diffusion-wiener`
       minimise $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$ parmi
       toutes les applications affines $D$ pour toute loi de données de moyenne
       $\boldsymbol{\mu}$ et de covariance $\boldsymbol{\Sigma}$, et que son
       erreur quadratique par pixel vaut
       $\frac{1}{d} \sum_i \sigma^2 \lambda_i / (\lambda_i + \sigma^2)$, où
       $\lambda_1, \ldots, \lambda_d$ désignent les valeurs propres de
       $\boldsymbol{\Sigma}$.
    1. Calculez cette prédiction à $\sigma = 0.5$ à partir de `Sigma` et
       comparez-la à l'erreur affichée pour `x_lin`.
    1. Comptez les valeurs propres de `Sigma` supérieures à $\sigma^2$ pour
       $\sigma \in \{0.25, 0.5, 1\}$, et tracez quelques-uns des vecteurs
       propres associés sous forme d'images. Que conserve le filtre à chaque
       niveau de bruit ?
   :exlabel:`ex_denoising-linear-denoiser`

<!--en:10b2f440-->
1. [code] **S'échapper d'un mode.** ● Modélisez en dimension un la vallée
   séparant les deux modes inférieurs de l'exemple fil conducteur par le mélange
   équipondéré de $\mathcal{N}(-2.5, 0.25)$ et $\mathcal{N}(2.5, 0.25)$, de
   potentiel $U = -\log p$, dont les puits se situent en $a = \pm 2.5$ et la
   barrière en $b = 0$. Lorsque la hauteur de barrière $\Delta U = U(b) - U(a)$
   est grande devant un, la formule de Kramers :cite:`Kramers.1940` donne le
   temps moyen mis par la diffusion $dX = -\tfrac12 U'(X)\, dt + dW$ – limite en
   temps continu de l':eqref:`eq_diffusion-langevin` – pour passer d'un puits à
   l'autre :

   $$
   \tau \approx \frac{4 \pi}{\sqrt{U''(a)\, |U''(b)|}}\, e^{\Delta U}.
   $$

    1. Calculez $\Delta U$, $U''(a)$ et $U''(b)$, puis convertissez $\tau$ en un
       nombre de pas de Langevin pour $h = 0.05$.
    1. Le mode 3 de l'exemple fil conducteur se situe à une distance d'environ
       $4.7$ du mode 1 (comme du mode 2), plus proche que la distance $5$
       séparant les deux modes inférieurs. Évaluez $U = -\log p$ pour l'exemple
       fil conducteur le long du segment reliant ces deux moyennes, relevez-y la
       hauteur de barrière et estimez de même le temps de franchissement. Sur
       2000 chaînes, combien devraient passer du mode 1 au mode 3 en 2000 pas ?
    1. Reprenez la première question pour $p_\sigma$ en $\sigma = 0.3$ et en
       $\sigma = 1$, en interprétant le résultat comme un simple ordre de
       grandeur lorsque $\Delta U$ est petit, et servez-vous-en pour expliquer
       les poids observés sur les chaînes à $\sigma = 1$. Sur 2000 chaînes,
       combien devraient franchir la barrière en 2000 pas à $\sigma = 0.3$, et
       la ligne affichée pour `p_0.3` le confirme-t-elle ? Les réseaux entraînés
       à $\sigma = 0.3$ déplacent au moins deux fois plus de masse : qu'est-ce
       que cela révèle sur le champ appris entre les modes ?
   :exlabel:`ex_denoising-escaping-mode`

<!--en:772a15d3-->
[Discussions](https://d2l.discourse.group/t/36818)

<!--en:71093565-->
Débruitage et fonction de score<br>**moyenne a posteriori · score matching par débruitage · formule de Tweedie · cécité de la divergence de Fisher · dynamique de Langevin**

<!--en:3ef19b18-->
::: {.slide title="Pourquoi le débruitage ouvre la voie à la modélisation générative"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:1120a81f-->
Retirer un bruit gaussien $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ par moindres carrés enseigne à un réseau la géométrie locale des données :

<!--en:e12220ce-->
- **Projection sur une variété non linéaire :** au niveau de bruit $\sigma = 0.5$ ($\textrm{MSE} = 0.25$ par pixel), un réseau convolutif à 4 couches ramène l'erreur de test sur Fashion-MNIST à **$0.031$**, battant de $30\%$ le filtre linéaire optimal de Wiener $784 \times 784$ ($0.045$).

<!--en:78c0e6f9-->
- **Débruitage $\iff$ estimation du score :** d'après la formule de Tweedie, le débruiteur optimal au sens des moindres carrés $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ vaut $\tilde{\mathbf{x}} + \sigma^2\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$ : sa correction appliquée à $\tilde{\mathbf{x}}$ est $\sigma^2$ fois le score.

<!--en:351dd1ce-->
- **La question du niveau unique :** si un débruiteur apprend implicitement le champ de vecteurs du score $\nabla \log p_\sigma$, peut-on engendrer de nouvelles images en remontant ce champ à partir du bruit ?

<!--en:e6bc2db5-->
::: {.slide title="Le champ de score pointe dans le sens croissant de la log-densité"}

<!--en:6f665dee-->
[Banc d'essai fil conducteur : mélange gaussien 2D]{.kicker}

<!--en:e9f668a6-->
Pour confronter les débruiteurs et échantillonneurs appris à une vérité terrain exacte, on utilise un mélange de gaussiennes à trois modes dans $\mathbb{R}^2$ de moyennes $(-2.5, -1.5)$, $(2.5, -1.5)$, $(0, 2.5)$, de poids $\pi_k = (0.5, 0.3, 0.2)$ et de largeur $s = 0.5$ :

<!--en:3dd2d4c6-->
- **Champ de score exact :** le score $\nabla_{\mathbf{x}} \log p(\mathbf{x})$ pondère l'attraction de chaque mode par sa responsabilité a posteriori $r_k(\mathbf{x}) = \pi_k \mathcal{N}(\mathbf{x}; \boldsymbol\mu_k, s^2\mathbf{I}) / p(\mathbf{x})$ :
  $$\nabla_{\mathbf{x}} \log p(\mathbf{x}) = \sum_{k=1}^3 r_k(\mathbf{x})\,\frac{\boldsymbol\mu_k - \mathbf{x}}{s^2}$$

<!--en:286adea1-->
- **Convolution gaussienne explicite :** l'ajout d'un bruit isotrope $\sigma\boldsymbol\epsilon$ fait simplement passer la variance de chaque composante de $s^2$ à $s^2 + \sigma^2$.

<!--en:ed58121c-->
- **Où résident les poids des modes :** près du mode $k$, $r_k(\mathbf{x}) \approx 1$ indépendamment de $\pi_k$ ; les poids du mélange ne modifient le score *que* dans les vallées de faible densité séparant les modes.

<!--en:e9608744-->
::: {.slide title="Critères quantitatifs sur le mélange à trois modes" layout="tight"}

<!--en:56ead355-->
[Évaluation des échantillonneurs 2D]{.kicker}

<!--en:1fa2f4e7-->
- **Poids des modes (`weights`) :** fraction de points rattachés à chaque mode selon la moyenne la plus proche ; un échantillonneur bien calibré retrouve $[0.500, 0.300, 0.200]$ à l'erreur binomiale près ($\pm 0.011$).

<!--en:c632a9b6-->
- **Fraction de points égarés (`stray`) :** points situés à plus de $3s = 1.5$ de tout centre de mode ; pour une gaussienne 2D, le carré de la distance radiale suit une loi exponentielle de queue $e^{-4.5} \approx 1.1\%$.

<!--en:c42a7a46-->
- **Dispersion intra-mode (`spread`) :** distance quadratique moyenne des points non égarés à leur moyenne la plus proche ($\approx 2s^2 = 0.50$, plafonnée à $2.25$).

<!--en:fac4bb31-->
- **Log-vraisemblance négative (`NLL`) :** l'entropie exacte du mélange vaut $\approx 2.47$ nats/point (cible à rejoindre, car s'effondrer au centre des modes abaisse artificiellement la NLL).

<!--en:7c8fa86d-->
Chaque expérience 2D de ce chapitre évalue les nuages de points engendrés à l'aune de quatre repères exacts sur $2{,}000$ tirages :

<!--en:728256bb-->
::: {.slide title="Le débruitage aux moindres carrés apprend la moyenne a posteriori"}

<!--en:45f2af35-->
[Débruitage optimal]{.kicker}

<!--en:037f21fa-->
- **Décomposition orthogonale :** en conditionnant par rapport à $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$, le terme croisé s'annule par espérance itérée.

<!--en:398c6b50-->
- **Débruiteur optimal au sens de Bayes :** en tout point $\tilde{\mathbf{x}}$, l'erreur quadratique admet pour unique minimiseur la **moyenne a posteriori** $D^\star(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$.

<!--en:44a0d5b6-->
::: {.slide title="Score matching par débruitage : l'identité de Vincent"}

<!--en:6424cbc4-->
[Des scores conditionnels au score marginal]{.kicker}

<!--en:17998d6f-->
- **Score conditionnel connu :** pour $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_0, \sigma^2\mathbf{I})$, le score conditionnel vaut $\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0) = (\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2 = -\boldsymbol\epsilon/\sigma$.

<!--en:43f62f46-->
- **Théorème de Vincent (2011) :** dériver $p_\sigma(\tilde{\mathbf{x}}) = \int p(\mathbf{x}_0)p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)\,d\mathbf{x}_0$ montre que $\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}}) = \mathbb{E}[-\boldsymbol\epsilon/\sigma \mid \tilde{\mathbf{x}}]$, de sorte qu'une régression sur $-\boldsymbol\epsilon/\sigma$ ajuste exactement $\nabla\log p_\sigma$.

<!--en:ea77baab-->
::: {.slide title="Formule de Tweedie et dictionnaire des prédictions"}

<!--en:1f70213d-->
[Équivalence entre débruiteur, score et bruit]{.kicker}

<!--en:2bbae4ac-->
Le score conditionnel $(\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2$ étant une fonction affine de $\mathbf{x}_0$ à $\tilde{\mathbf{x}}$ fixé, le passage à l'espérance conditionnelle livre la **formule de Tweedie** :

<!--en:6be1e3a0-->
- **Interprétation géométrique :** le débruiteur optimal effectue un pas déterministe de taille $\sigma^2$ dans le sens croissant du score de la densité lissée $p_\sigma$.

<!--en:03869b06-->
- **Trois paramétrisations équivalentes :** tout prédicteur entraîné détermine immédiatement les deux autres :
  $$\hat{\mathbf{x}}_0(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} + \sigma^2 \hat{\mathbf{s}}(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}(\tilde{\mathbf{x}})$$

<!--en:ee2459a9-->
::: {.slide title="Exemple résolu : contraction analytique sur des gaussiennes"}

<!--en:a112197e-->
[Formule de Tweedie sous forme fermée]{.kicker}

<!--en:c3812658-->
- **Contraction de James-Stein / Wiener :** pour $\mathbf{x}_0 \sim \mathcal{N}(\boldsymbol\mu, v\mathbf{I})$, le pas de Tweedie contracte l'écart bruité vers le centre du mode $\boldsymbol\mu$ selon le rapport variance du signal sur variance totale $v/(v + \sigma^2)$.

<!--en:fc440a5e-->
- **Test quantitatif ($v = s^2 = 0.25, \sigma = 0.3$) :** le facteur de contraction vaut $0.25/0.34 = \mathbf{0.735}$, réduisant la MSE des points 2D de $27\%$, de $2\sigma^2 = 0.180$ à $0.132$.

<!--en:f2561cf5-->
::: {.slide title="Vérifier le pas de Tweedie avec un MLP de score entraîné"}

<!--en:63718f6d-->
[Vérification empirique]{.kicker}

<!--en:336b9541-->
On entraîne un MLP à 2 couches (`TimeMLP(128, 2)`) sur $J_{\mathrm{DSM}}$ à $\sigma = 0.3$ durant $2{,}000$ pas d'Adam, puis on évalue la formule de Tweedie sur $20{,}000$ nouveaux tirages de test :

<!--en:ab343583-->
**Amplification masquée des erreurs de score :** le surcroît de MSE de débruitage par rapport à la moyenne a posteriori exacte vaut $\mathbb{E}\|\sigma^2(\hat{\mathbf{s}} - \nabla \log p_\sigma)\|^2 = \sigma^4\,\mathbb{E}\|\hat{\mathbf{s}} - \nabla \log p_\sigma\|^2$. Comme $\sigma^4 = 0.0081$, un infime écart de débruitage de $0.001$ dissimule une **erreur de score de Fisher de $0.06$**.

<!--en:a5894893-->
::: {.slide title="Pourquoi apprendre un score plutôt qu'une densité d'énergie ?"}

<!--en:14024a29-->
[Contourner la fonction de partition]{.kicker}

<!--en:e8c1f945-->
Un modèle fondé sur l'énergie (EBM) définit une densité $p_{\boldsymbol\theta}(\mathbf{x}) = \exp(-E_{\boldsymbol\theta}(\mathbf{x})) / Z_{\boldsymbol\theta}$ à l'aide d'un réseau scalaire $E_{\boldsymbol\theta}(\mathbf{x})$ :

<!--en:9488f6b3-->
- **Constante de normalisation inextricable $Z_{\boldsymbol\theta}$ :** garantir une masse totale de probabilité égale à $1$ impose d'intégrer sur tout $\mathbb{R}^d$ :
  $$Z_{\boldsymbol\theta} = \int \exp(-E_{\boldsymbol\theta}(\mathbf{x}))\,d\mathbf{x}$$

<!--en:6e5b0f41-->
- **Gradients de vraisemblance coûteux :** maximiser $\log p_{\boldsymbol\theta}(\mathbf{x})$ requiert $\nabla_{\boldsymbol\theta} \log Z_{\boldsymbol\theta} = -\mathbb{E}_{p_{\boldsymbol\theta}}[\nabla_{\boldsymbol\theta} E_{\boldsymbol\theta}]$, ce qui exige un échantillonnage MCMC onéreux au sein de chaque pas de gradient.

<!--en:0617697d-->
- **Invariance du score :** dériver $\log p_{\boldsymbol\theta}(\mathbf{x})$ par rapport à $\mathbf{x}$ élimine complètement $\log Z_{\boldsymbol\theta}$ : $\nabla_{\mathbf{x}} \log p_{\boldsymbol\theta}(\mathbf{x}) = -\nabla_{\mathbf{x}} E_{\boldsymbol\theta}(\mathbf{x})$.

<!--en:0eefbf5a-->
::: {.slide title="Comparaison de trois objectifs de score matching"}

<!--en:38e40ada-->
[De la divergence de Fisher au débruitage]{.kicker}

<!--en:7f0c7fa7-->
- **Divergence de Fisher exacte $D_{\mathrm{F}}(p, \mathbf{s}_{\boldsymbol\theta}) = \frac{1}{2}\mathbb{E}_p[\|\mathbf{s}_{\boldsymbol\theta} - \nabla\log p\|^2]$ :** objectif idéal, mais incalculable car le vrai score des données $\nabla\log p(\mathbf{x})$ est inconnu.

<!--en:2cc56934-->
- **Score matching explicite (Hyvärinen, 2005) :** élimine $\nabla\log p$ par intégration par parties, mais la divergence jacobienne $\nabla \cdot \mathbf{s}_{\boldsymbol\theta}$ exige $O(d)$ passes arrière.

<!--en:8c9e7cba-->
- **Score matching par débruitage (Vincent, 2011) :** régression rapide sur le bruit en $O(1)$ passe quelle que soit la dimension $d$, échangeant la trace jacobienne contre un biais de lissage maîtrisable à l'échelle $\sigma$.

<!--en:ce3974ee-->
::: {.slide title="Le dilemme du niveau de bruit unique : variance face au biais"}

<!--en:2f10aa11-->
[Compromis statistique en σ]{.kicker}

<!--en:d3c3c6ee-->
- **Petit $\sigma$ (explosion de la variance des cibles) :** la cible conditionnelle $-\boldsymbol\epsilon/\sigma$ a une variance $d/\sigma^2 \to \infty$ lorsque $\sigma \to 0$, ce qui gonfle la variance de l'estimateur et piège les chaînes dans des modes locaux.

<!--en:2adad3df-->
- **Grand $\sigma$ (biais de lissage) :** la régression est bien conditionnée, mais $\nabla\log p_\sigma$ sous-estime la netteté du score propre $\nabla\log p$ (le biais grimpe de $0.0004$ en $\sigma = 0.05$ à $2.6$ en $\sigma = 1.0$).

<!--en:2d197043-->
::: {.slide title="Gradients pathologiques près des variétés de faible dimension"}

<!--en:fa49430c-->
[Dégénérescence géométrique à petit σ]{.kicker}

<!--en:d6ef6ace-->
- **Épaississement gaussien anisotrope :** pour des données portées par la droite 1D $x_2 = 0$ dans $\mathbb{R}^2$, le score tangentiel $\partial_{\tilde{x}_1}\log q_\sigma$ est en $O(1)$ tandis que le score normal vaut $-\tilde{x}_2/\sigma^2$.

<!--en:6b2f9ba6-->
- **Falaise transversale à la variété :** lorsque $\sigma \to 0$, le réseau doit ajuster une falaise normale infiniment raide (de pente $-1/\sigma^2$) tout en moyennant un bruit tangentiel d'ordre $O(1/\sigma)$ le long de la variété.

<!--en:3d178259-->
::: {.slide title="La courbe en U de l'erreur d'estimation du score selon σ" layout="tight"}

<!--en:9c65169a-->
[Balayage empirique biais-variance]{.kicker}

<!--en:a7878d09-->
Entraîner des modèles `TimeMLP` sur sept niveaux de bruit $\sigma \in [0.05, 1.0]$ et évaluer leur divergence de Fisher par rapport au score propre $\nabla \log p$ fait apparaître une courbe en U classique :

<!--en:8d45cc92-->
- **Régime dominé par le biais ($\sigma \ge 0.5$) :** les deux graines d'entraînement suivent à environ $0.1$ près la courbe analytique du biais de lissage : le réseau apprend fidèlement $\nabla \log p_\sigma$, mais $p_\sigma \neq p$.

<!--en:c4305295-->
- **Régime dominé par la variance ($\sigma < 0.1$) :** le biais de lissage s'annule, mais le bruit des cibles en $1/\sigma$ fait brusquement rebondir l'erreur de test et creuse l'écart entre graines.

<!--en:faa58119-->
- **Zone optimale à niveau unique :** l'erreur est minimale vers $\sigma \approx s/3 \in [0.1, 0.2]$ (autour de $0.15$ à $0.25$).

<!--en:060fd76a-->
::: {.slide title="Pourquoi la divergence de Fisher est aveugle aux poids des modes"}

<!--en:6c3b1909-->
[Limite structurelle des scores locaux]{.kicker}

<!--en:9e937740-->
Comparons le vrai mélange $\pi = (0.5, 0.3, 0.2)$ à un mélange équipondéré $\pi_{\textrm{eq}} = (1/3, 1/3, 1/3)$ par quadrature numérique 2D sur une grille $721 \times 721$ :

<!--en:7cee7047-->
- **Quatre ordres de grandeur sous l'erreur du réseau :** en $\sigma = 0$, la divergence KL vaut $0.069$ nat, alors que la divergence de Fisher n'est que de **$1.5 \times 10^{-5}$** (contre $\ge 0.15$ pour le meilleur MLP entraîné).

<!--en:d594db06-->
- **Explication :** au cœur de chaque mode $k$, $\nabla \log p(\mathbf{x}) \approx (\boldsymbol\mu_k - \mathbf{x})/s^2$ ne dépend pas de $\pi_k$ ; les scores ne diffèrent que dans les vallées vides où $p(\mathbf{x}) \approx 0$.

<!--en:3bd2d2ca-->
::: {.slide title="Dynamique de Langevin : échantillonner avec le seul champ de score"}

<!--en:bf0c0444-->
[MCMC guidé par le score]{.kicker}

<!--en:8a10a542-->
- **Invariance stationnaire et inflation du pas :** lorsque $h \to 0$ avec $\mathbf{s} = \nabla\log p$, la dérive ascendante équilibre le bruit brownien pour laisser $p(\mathbf{x})$ invariante (tandis qu'un pas fini $h$ gonfle la variance à $v/(1 - h/4v)$).

<!--en:9f75ce68-->
- **Goulot d'étranglement de Kramers :** franchir une vallée de hauteur $\Delta U \approx 10\text{--}12$ nats entre deux modes requiert un temps moyen $\tau \propto e^{\Delta U} \approx 10^6$ pas.

<!--en:58752f33-->
::: {.slide title="Chaînes de Langevin sur champs de score exacts et appris"}

<!--en:044dfbc9-->
[Test empirique de mélange]{.kicker}

<!--en:d876b96e-->
En initialisant $2{,}000$ chaînes selon $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$ ($\approx 1/3$ par mode), on exécute $2{,}000$ pas de Langevin ($h = 0.05$) sur cinq champs de score :

<!--en:1e99b2d4-->
::: {.slide title="Diagnostiquer l'échec de l'échantillonnage à niveau unique"}

<!--en:2767482d-->
[Mélange et netteté]{.kicker}

<!--en:75dc3015-->
- **Score propre exact ($\nabla\log p$) :** produit des modes nets ($\text{spread} \approx 0.50, \text{strays} = 1\text{--}2\%$), mais les vallées de $10\text{--}12$ nats piègent les chaînes dans leurs proportions initiales d'environ un tiers chacune.

<!--en:c5a1b13a-->
- **Score fortement lissé ($\nabla\log p_{1.0}$) :** comble les vallées et retrouve des poids proches des vraies valeurs $[0.5, 0.3, 0.2]$, mais double la dispersion intra-mode à $\approx 0.97$ ($\text{strays} = 41\text{--}42\%$).

<!--en:bb254374-->
- **Scores MLP appris ($\sigma = 0.3$) :** restent bloqués par des barrières de $7\text{--}9$ nats ; la dérive observée entre modes provient vraisemblablement des erreurs d'approximation dans les vallées vides.

<!--en:88f5b598-->
::: {.slide title="Débruitage en grande dimension : réseaux convolutifs face à Wiener"}

<!--en:3f92be53-->
[Passage aux images de vêtements en dimension 784]{.kicker}

<!--en:ebefc0d0-->
- **Sous-espace linéaire face à variété courbe ($\sigma = 0.5$ sur Fashion-MNIST) :** le filtre optimal de Wiener $784 \times 784$ contracte chaque composante PCA d'un facteur $\lambda_i/(\lambda_i + \sigma^2)$ ($\textrm{MSE} = 0.045$), tandis que le réseau convolutif à 4 couches projette sur la variété non linéaire des vêtements ($\textrm{MSE} \approx 0.031$, inférieur de plus de 20 erreurs types).

<!--en:eaa50c97-->
- **Pourquoi débruiter en un pas ne suffit pas à générer :** à fort niveau de bruit, $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ moyenne tous les vêtements compatibles en un rendu flou.

<!--en:44a7f100-->
::: {.slide title="Vérification des acquis : formule de Tweedie et échelles de bruit"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:8e1c2299-->
Vérifier l'intuition sur trois calculs fondamentaux du score matching :

<!--en:0768e674-->
1. **Convertir le bruit en score et en point propre :** au niveau de bruit $\sigma = 0.5$, un réseau prédicteur de bruit produit $\hat{\boldsymbol\epsilon} = (0.6, -0.3)$ pour l'entrée bruitée $\tilde{\mathbf{x}} = (1.0, 1.0)$. Quels sont le score induit $\hat{\mathbf{s}}(\tilde{\mathbf{x}})$ et l'estimation débruitée de Tweedie $\hat{\mathbf{x}}_0(\tilde{\mathbf{x}})$ ?

<!--en:0fa7d9f6-->
2. **Calculer le biais de lissage :** pour une composante gaussienne 2D de largeur $s = 0.5$ ($d = 2$), que vaut le biais analytique de Fisher $\frac{1}{2}\mathbb{E}_p\|\nabla \log p_\sigma - \nabla \log p\|^2$ en $\sigma = 0.5$, et vers quelle limite tend-il lorsque $\sigma \to \infty$ ?

<!--en:2c1fc5a8-->
3. **Compromis du niveau unique :** pourquoi aucun niveau de bruit unique $\sigma$ ne peut-il fournir simultanément des poids globaux exacts entre modes et des échantillons locaux nets sous la dynamique de Langevin ?

<!--en:557b98b6-->
**Réponses :**

<!--en:df93b0f2-->
1. **Score :** $\hat{\mathbf{s}} = -\hat{\boldsymbol\epsilon}/\sigma = \mathbf{(-1.2, 0.6)}$. **Point débruité :** $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon} = \tilde{\mathbf{x}} + \sigma^2\hat{\mathbf{s}} = (1, 1) - (0.3, -0.15) = \mathbf{(0.7, 1.15)}$.

<!--en:4e961506-->
2. **Biais en $\sigma = s = 0.5$ :** $\frac{d\sigma^4}{2s^2(s^2+\sigma^2)^2} = \frac{2(0.0625)}{2(0.25)(0.5)^2} = \mathbf{1.0}$. Lorsque $\sigma \to \infty$, $\nabla \log p_\sigma \to \mathbf{0}$, de sorte que le biais sature à la norme complète du score propre $d/(2s^2) = \mathbf{4.0}$.

<!--en:2dd8e481-->
3. À petit $\sigma$, les vallées de faible densité isolent les modes ($D_{\mathrm{F}}$ est aveugle aux poids et l'échappement de Kramers prend $\sim 10^6$ pas) ; à grand $\sigma$, les vallées se comblent et les chaînes se mélangent, mais les échantillons stationnaires suivent la densité étalée $p_\sigma$.

<!--en:017ce887-->
::: {.slide title="Résumé : débruitage, scores et limites d'un niveau unique"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:09fa3c65-->
| Concept / Outil | Forme mathématique | Comportement / Complexité | Rôle en diffusion générative |

<!--en:70b09eb8-->
| **Débruiteur MSE optimal** | $D^\star(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ | Moyenne a posteriori des points propres | Remplace le jeu antagoniste par une régression directe |

<!--en:d2f73785-->
| **Score matching par débruitage** | $\frac{1}{2}\mathbb{E}\big[\|\mathbf{s}_{\boldsymbol\theta}(\mathbf{x}_0 + \sigma\boldsymbol\epsilon) + \boldsymbol\epsilon/\sigma\|^2\big]$ | Passe arrière en $O(1)$ ; sans $Z_{\boldsymbol\theta}$ ni trace jacobienne | Ajuste le score marginal lissé $\nabla \log p_\sigma(\tilde{\mathbf{x}})$ |

<!--en:259e8aa8-->
| **Formule de Tweedie** | $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} + \sigma^2\hat{\mathbf{s}} = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}$ | Transformation affine reliant $\hat{\mathbf{x}}_0$, $\hat{\mathbf{s}}$ et $\hat{\boldsymbol\epsilon}$ | Unifie débruiteur, prédicteur de bruit et modèle de score |

<!--en:d309a924-->
| **Régime à petit $\sigma$** | Cible $-\boldsymbol\epsilon/\sigma$, pente normale $-1/\sigma^2$ | Plancher de perte $\propto d/\sigma^2$ ; temps de Kramers $\propto e^{\Delta U}$ | Modes locaux nets, mais chaînes piégées et poids manqués |

<!--en:96111313-->
| **Régime à grand $\sigma$** | Densité lissée $p_\sigma = p * \mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$ | Biais de score $\propto \sigma^4$ ; variance par mode $s^2 + \sigma^2$ | Mélange global rapide entre modes, mais échantillons flous |

<!--en:17cab15e-->
| **Suite (chemins de §{sec_diffusion-gaussian-paths})** | $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ ($t \in [0, 1]$) | Recuit du bruit pur ($t=1$) vers les données ($t=0$) | Allie mélange à grande échelle et netteté à fine échelle |
