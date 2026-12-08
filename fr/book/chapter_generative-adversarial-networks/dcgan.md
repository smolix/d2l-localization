<!--en:49b70a11-->
# Génération antagoniste d'images

<!--en:0ce6b095-->
Le perceptron multicouche de la :numref:`sec_basic_gan` produisait des silhouettes Fashion-MNIST $28 \times 28$ reconnaissables, mais ses textures demeuraient granuleuses parce que les couches entièrement connectées ignorent la localité spatiale. Générer une image RVB $64 \times 64$ exige de synthétiser $12{,}288$ valeurs de pixels à partir d'un vecteur latent à 100 dimensions. Deux questions se posent alors :

<!--en:c7caa376-->
1. Quelles architectures convolutives s'entraînent de manière stable pour la génération antagoniste d'images ?

<!--en:a86b90d2-->
2. Comment évaluer et comparer quantitativement des générateurs d'images lorsqu'aucune vraisemblance n'est disponible ?

<!--en:dda3900e-->
Les générateurs et discriminateurs convolutifs ont permis pour la première fois de passer les GAN à l'échelle des images naturelles grâce au réseau antagoniste génératif convolutif profond (DCGAN) introduit par :citet:`Radford.Metz.Chintala.2015`. Bien que les modèles de diffusion (:numref:`chap_diffusion`) soient depuis devenus l'approche de référence pour la synthèse d'images généraliste, les discriminateurs convolutifs et les métriques d'évaluation dans l'espace des caractéristiques restent au cœur des segmenteurs d'images modernes et des générateurs distillés en un pas (:numref:`sec_gan_beyond`).

<!--en:223f61a6-->
Dans cette section, nous menons l'entraînement sur un jeu de données de 40 597 sprites Pokémon $64 \times 64$. Nous implémentons d'abord l'architecture DCGAN classique de 2015, puis nous construisons une architecture convolutive minimaliste sans normalisation inspirée de R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024`. En entraînant cette architecture sans normalisation sous trois objectifs (perte logistique classique non pénalisée, perte logistique classique munie des pénalités $R_1 + R_2$ et perte d'appariement relativiste munie des pénalités $R_1 + R_2$), nous vérifions si les pénalités de gradient centrées en zéro (:numref:`sec_gan_convergence`) peuvent remplacer la normalisation par lots et les autres heuristiques architecturales. Nous implémentons ensuite les métriques standard d'évaluation dans l'espace des caractéristiques, à savoir la distance de Fréchet (FID), la distance d'Inception à noyau (KID) ainsi que la précision et le rappel des $k$ plus proches voisins, avant d'étudier l'interpolation dans l'espace latent et le surapprentissage du discriminateur.

<!--en:f34a8962-->
## L'architecture DCGAN

<!--en:9a2ac32a-->
DCGAN :cite:`Radford.Metz.Chintala.2015` conserve l'objectif logistique non saturant classique de la :numref:`sec_basic_gan` et stabilise l'entraînement convolutif grâce à un ensemble de conventions architecturales :

<!--en:5de4940a-->
- Le suréchantillonnage spatial dans le générateur fait appel à des *convolutions transposées* (convolutions à pas fractionnaire), tandis que le sous-échantillonnage dans le discriminateur utilise des convolutions à pas plutôt que des couches de pooling.

<!--en:1f14b42f-->
- Une *normalisation par lots* est appliquée après chaque convolution, à l'exception de la couche de sortie du générateur et de la couche d'entrée du discriminateur.

<!--en:fcfb6174-->
- Le générateur emploie des activations cachées ReLU et une activation de sortie $\tanh$ (adaptée aux valeurs de pixels dans $[-1, 1]$), tandis que le discriminateur utilise partout des activations leaky ReLU ($\text{slope} = 0.2$) afin d'éviter les zones mortes de gradient nul.

<!--en:416195ca-->
- Les poids sont initialisés selon $\mathcal{N}(0, 0.02^2)$, et Adam utilise un momentum réduit $\beta_1 = 0.5$.

<!--en:2c3850f5-->
### Le jeu de données de sprites Pokémon

<!--en:1f2c9537-->
Notre jeu de données rassemble 40 597 sprites RVB couvrant 721 espèces de Pokémon issus de [pokemondb.net](https://pokemondb.net/sprites), redimensionnés en $64 \times 64$ et ramenés dans $[-1, 1]$. Comme l'intégralité du jeu de données tient en mémoire, `load_pokemon` le décode en un unique tenseur.

<!--en:5e89459f-->
Une permutation fixe met de côté un dixième des images, qui ne servent jamais à l'entraînement. Elles constituent l'échantillon réel de référence face auquel les images générées sont évaluées et permettent de vérifier si le critique attribue des scores plus élevés à ses images d'entraînement qu'à des images inédites. Le découpage s'effectuant par image et non par espèce, des variantes d'une même espèce peuvent figurer des deux côtés, si bien qu'un générateur recopiant un sprite d'entraînement peut tout de même tomber près d'une variante mise de côté.

<!--en:53d12cd4-->
### Convolutions transposées et normalisation par lots

<!--en:7944a414-->
Pour suréchantillonner une carte de caractéristiques $1 \times 1$ à 100 canaux en une image $64 \times 64$, DCGAN recourt aux *convolutions transposées* (:numref:`sec_transposed_conv`). Une convolution transposée de taille de noyau $k$, de pas (stride) $s$ et de remplissage (padding) $p$ transforme une grille spatiale $n \times n$ en une sortie de côté

<!--en:699a7d9e-->
Avec $k = 4, s = 2, p = 1$, chaque couche double la résolution spatiale ($n \to 2n$) ; pour la couche initiale ($k = 4, s = 1, p = 0$), une entrée $1 \times 1$ s'étend en $4 \times 4$. Inversement, une convolution à pas avec $k = 4, s = 2, p = 1$ divise par deux la résolution spatiale.

<!--en:4f1346b0-->
Comme l'illustre la :numref:`fig_gan_dcgan`, le générateur DCGAN enchaîne cinq convolutions transposées à travers les résolutions $1 \to 4 \to 8 \to 16 \to 32 \to 64$, réduisant de moitié le nombre de canaux à chaque étage avant de produire 3 canaux RVB. Le discriminateur reflète cette hiérarchie au moyen de convolutions à pas jusqu'à un unique logit $1 \times 1$.

<!--en:f3bfbf48-->
![L'architecture DCGAN :cite:`Radford.Metz.Chintala.2015` (pour une largeur de base de 512 canaux et des noyaux $4 \times 4$). Le générateur transforme un vecteur latent 100D en une image RVB $64 \times 64$ par convolutions transposées ; le critique inverse cette hiérarchie par convolutions à pas. La normalisation par lots est appliquée dans chaque bloc, hormis la couche de sortie du générateur et le bloc d'entrée du critique.](../img/mdl-gan-dcgan.svg)

<!--en:261594fc-->
L'empilement de quatre étages `G_block` suivis d'une convolution transposée finale et de `tanh` forme `net_G`, tandis que quatre étages `D_block` (sans normalisation par lots dans le premier bloc) et une convolution $4 \times 4$ forment `net_D` ; une passe avant sur deux vecteurs latents à 100 dimensions vérifie la forme de leurs sorties :

<!--en:d589dd62-->
### Entraînement avec la perte classique

<!--en:6065b2da-->
La boucle `d2l.train_gan` de la :numref:`sec_basic_gan`, qui alterne un pas de régression logistique du critique et un pas non saturant du générateur, s'applique telle quelle aux images. Nous reprenons les réglages de DCGAN avec un mini-lot plus grand, 256 images au lieu des 128 de l'article : taux d'apprentissage $2 \cdot 10^{-4}$, $\beta_1 = 0.5$ et noyaux de convolution tirés selon $\mathcal{N}(0, 0.02^2)$. Les facteurs d'échelle de la normalisation par lots sont initialisés selon $\mathcal{N}(1, 0.02^2)$ et les décalages à zéro, conformément au code publié par les auteurs.

<!--en:46765edb-->
Nous échantillonnons à partir d'une moyenne des poids récents du générateur plutôt qu'à partir de ses derniers poids. `EMA` maintient une moyenne mobile exponentielle des paramètres, mise à jour après chaque pas selon

<!--en:df4704de-->
de sorte que le poids d'un pas antérieur diminue de moitié tous les $n_{1/2}$ pas, période appelée *demi-vie*. Comme les itérés du jeu tournent autour de l'équilibre (:numref:`sec_gan_convergence`), leur moyenne se situe plus près de celui-ci que les itérés eux-mêmes. Les statistiques de normalisation par lots ne sont pas des paramètres : la moyenne les copie depuis le réseau actif. Ces valeurs copiées correspondant aux poids actifs et non aux poids moyennés, nous les réestimons à l'issue de l'entraînement.

<!--en:55993539-->
Les expériences suivantes de cette section effectuent cette moyenne sur 32 000 images, soit une demi-vie de 500 pas pour une taille du lot de 64. Avec une taille du lot de 256, ces mêmes 32 000 images représentent 125 pas, soit moins d'un vingtième des 2840 pas de cette exécution (20 époques de 142 pas).

<!--en:fb1ae5b0-->
La perte du critique affichée est la somme des deux moyennes sur le lot de la :numref:`sec_basic_gan`, qui vaut $2 \log 2 \approx 1.39$ à l'équilibre ; la perte du générateur y vaudrait quant à elle $\log 2 \approx 0.69$.

<!--en:1b036a95-->
La cellule suivante réestime les statistiques de normalisation par lots du modèle moyenné en faisant tourner le générateur moyenné en mode entraînement sur 100 nouveaux lots de codes latents. Les moyennes glissantes s'estompent au taux de 0,1 par lot, si bien que les valeurs initialement copiées conservent un poids de $0.9^{100} \approx 3 \cdot 10^{-5}$, autrement dit négligeable.

<!--en:058a2619-->
Nous échantillonnons ensuite en mode évaluation afin que chaque image ne dépende que de son propre code latent.

<!--en:29851e2c-->
Les sprites générés présentent des silhouettes et des palettes de couleurs variées sur fond blanc, quoique avec des textures légèrement tachetées. Remarquons que la perte du discriminateur ($\sim 0.25\text{--}0.45$) demeure nettement inférieure à $2\log 2 \approx 1.39$ sans provoquer d'effondrement des modes.

<!--en:b69ac394-->
## Une architecture de base sans normalisation

<!--en:e7113128-->
Au fil des années qui ont suivi DCGAN, les GAN d'images à grande échelle ont accumulé de nombreux stabilisateurs architecturaux (StyleGAN2 :cite:`Karras.Laine.Aittala.ea.2020` combinait dix techniques distinctes). R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` a démontré qu'une fois l'objectif régularisé par les pénalités de gradient $R_1 + R_2$ et la perte d'appariement relativiste, ces artifices architecturaux ad hoc peuvent être supprimés. En particulier, omettre la normalisation par lots dans le discriminateur est indispensable lorsqu'on utilise $R_1$ et $R_2$, car la normalisation par lots couple les échantillons au sein d'un mini-lot et fausse le calcul du gradient par rapport à l'entrée pour chaque échantillon pris individuellement.

<!--en:bdd2d929-->
### Architecture et initialisation fan-in

<!--en:075c9db5-->
Nous construisons une architecture convolutive minimaliste (:numref:`fig_gan_backbone`) dépourvue de couches de normalisation et de $\tanh$ en sortie :

<!--en:9d929955-->
- Le générateur concatène un tenseur constant appris de taille $4 \times 4 \times 128$ à une projection linéaire de $z$ ($4 \times 4 \times 100$, complétée d'éventuels canaux supplémentaires servant au conditionnement par classe dans la :numref:`sec_gan_conditional`), puis suréchantillonne quatre fois ($4 \to 8 \to 16 \to 32 \to 64$) par interpolation bilinéaire suivie d'une convolution $3 \times 3$ et d'une activation leaky ReLU ($\text{slope} = 0.2$). Le suréchantillonnage bilinéaire suivi d'une convolution $3 \times 3$ évite les artefacts en damier causés par le recouvrement irrégulier des convolutions transposées (:numref:`fig_gan_transposed_overlap`) :cite:`Odena.Dumoulin.Olah.2016`.

<!--en:5fc2d4d5-->
- Le critique reflète cette structure au moyen de convolutions $3 \times 3$, d'activations leaky ReLU et d'un sous-échantillonnage bilinéaire jusqu'à une carte de caractéristiques $4 \times 4$ notée $\phi(x)$, suivie d'une tête linéaire.

<!--en:cfc66be1-->
- Afin de préserver la variance des activations d'une couche à l'autre sans normalisation par lots, tous les poids emploient l'initialisation fan-in de He :cite:`He.Zhang.Ren.ea.2015` adaptée à leaky ReLU de pente $0.2$, soit une variance $2 / ((1 + 0.2^2)\,n_{\mathrm{in}})$.

<!--en:871cea05-->
![L'architecture convolutive sans normalisation. Le générateur combine une constante apprise $4 \times 4 \times 128$ et un vecteur latent projeté, puis applique quatre étages de suréchantillonnage bilinéaire, de convolution $3 \times 3$ et de leaky ReLU. Le critique reflète cette hiérarchie par sous-échantillonnage bilinéaire jusqu'à une tête linéaire.](../img/mdl-gan-backbone.svg)

<!--en:d0e859ce-->
![Nombres de recouvrements d'une convolution transposée de pas 2. Chaque pixel d'entrée applique une copie du noyau sur la sortie, et chaque nombre compte les empreintes recouvrant ce pixel de sortie, loin des bords. Deux empreintes voisines sont encadrées. Avec un noyau $3 \times 3$ (à gauche), les comptes alternent parmi 4, 2 et 1, de sorte que même des poids constants dessinent un damier. Avec un noyau $4 \times 4$ (à droite), dont la taille est multiple du pas, chaque pixel est recouvert quatre fois.](../img/mdl-gan-transposed-overlap.svg)

<!--en:16d92ecf-->
Le critique est le symétrique du générateur. Quatre étages composés d'une convolution, d'une activation leaky ReLU et d'un sous-échantillonnage bilinéaire réduisent une image $64 \times 64$ en $4 \times 4$, puis une convolution de mélange et une tête linéaire renvoient un score unique.

<!--en:7267de97-->
Le générateur compte $\sim 2.8\text{M}$ paramètres et le critique $\sim 1.6\text{M}$ paramètres.

<!--en:33e620a8-->
## Comparaison contrôlée des fonctions de perte

<!--en:ec05deb8-->
### Trois branches expérimentales

<!--en:f7aa79a4-->
Nous entraînons l'architecture sans normalisation à trois reprises à partir de poids initiaux identiques avec Adam ($\beta_1 = 0, \beta_2 = 0.99, \text{lr} = 2 \times 10^{-4}$), une taille du lot de 64, des retournements horizontaux aléatoires et une moyenne mobile exponentielle ($\text{half-life} = 500$ pas), en ne faisant varier que l'objectif d'entraînement :

<!--en:07a5188f-->
où $L(D)$ désigne soit la perte logistique classique (`d2l.gan_loss_D`), soit la perte d'appariement relativiste (`d2l.rpgan_loss_D`), le générateur utilisant la perte non saturante correspondante :

<!--en:8e72bae3-->
| branche | perte du critique | pénalité de gradient | pas |

<!--en:c298424f-->
| `NS` | logistique classique | $\gamma = 0$ (aucune) | 6000 |

<!--en:1896ad0d-->
| `NS + R1 + R2` | logistique classique | $\gamma = 10$ | 12 000 |

<!--en:5e99d714-->
| `RpGAN + R1 + R2` | appariement relativiste | $\gamma = 10$ | 12 000 |

<!--en:61fe43a0-->
La comparaison des deux premières branches isole l'effet de la pénalité de gradient $R_1 + R_2$ (la branche non pénalisée est arrêtée à 6000 pas car elle s'effondre bien avant) ; la comparaison de la deuxième et de la troisième branche isole l'effet du classement par paires (l'exercice :exref:`ex_dcgan-penalty-weight-resolution` analyse la mise à l'échelle de $\gamma$ avec la résolution d'image). Deux fonctions auxiliaires enregistrées accompagnent la boucle d'entraînement : `sample_real` tire des mini-lots aléatoires avec retournements horizontaux, et `pair_stats` calcule l'exactitude de classement par paires $\hat P(D(x) > D(x'))$ ainsi que le poids moyen de rang relativiste $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$.

<!--en:1360b763-->
En JAX, nous compilons d'abord `r3gan_step` afin de regrouper `d2l.critic_step` et `d2l.generator_step` en un seul appel compilé par JIT à chaque itération d'entraînement :

<!--en:5ac5a855-->
La boucle enregistrée `train_r3gan` alterne `d2l.critic_step` et `d2l.generator_step` de la :numref:`sec_gan_convergence` sur des lots réels retournés aléatoirement et met à jour le générateur EMA après chaque pas. Le pas du critique renvoie les moyennes sur le lot de $R_1$ et $R_2$, de sorte que la raideur du critique sur les images réelles, $\mathbb{E}_x\|\nabla_x D(x)\|^2$, est enregistrée dans chaque branche (avec le poids $\gamma = 0$ dans la première). Tous les 250 pas, la boucle applique également `pair_stats` à 256 nouvelles paires :

<!--en:38e55f80-->
`train_arm` construit les deux réseaux à partir de la même graine aléatoire dans chaque branche, les entraîne et renvoie l'écart entraînement-test du critique, c'est-à-dire la différence entre son score moyen sur 1024 images d'entraînement et sur 1024 images mises de côté.

<!--en:31fa408d-->
Un pas pénalisé est plus coûteux qu'un pas non pénalisé, car la pénalité dérive une seconde fois le gradient d'entrée du critique. À l'issue de chaque exécution, nous affichons la perte et la pénalité du critique, moyennées sur les huit relevés des 2000 derniers pas, ainsi que l'écart entraînement-test.

<!--en:5c279c0f-->
Les deux critiques pénalisés se stabilisent modérément sous leur valeur d'équilibre ($1.04$ contre $2\log 2 \approx 1.39$ pour la perte logistique classique ; $0.47\text{--}0.51$ contre $\log 2 \approx 0.69$ pour l'appariement), tandis que le critique non pénalisé descend à $0.57\text{--}0.58$.

<!--en:690cf827-->
### Courbes d'entraînement et échantillons générés

<!--en:72bd2f80-->
Le tracé tous les 250 pas de la norme au carré du gradient d'entrée du critique $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$, de l'exactitude de classement par paires $\hat P(D(x) > D(x'))$ et du poids de rang relativiste $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$ met en évidence la façon dont la pénalité de gradient stabilise l'entraînement :

<!--en:2c9526bf-->
Sans $R_1 + R_2$, la norme au carré du gradient du critique grimpe de deux ordres de grandeur (atteignant $1\text{--}8$ contre $\sim 0.01$ pour les critiques pénalisés). Bien que les trois critiques ordonnent correctement $> 90\%$ des paires, les critiques pénalisés conservent une marge de score modérée ($w_{\mathrm{Rp}} \in [0.25, 0.40]$, ce qui correspond à une différence médiane de logits d'environ $0.7$), alors que le critique non pénalisé abaisse $w_{\mathrm{Rp}}$ sous $0.15$.

<!--en:a759f42e-->
Pour comparer visuellement la qualité des échantillons, nous définissons d'abord une fonction auxiliaire `tile_images` qui assemble un lot d'images à valeurs dans $[-1, 1]$ en une unique grille ramenée dans $[0, 1]$ :

<!--en:a9dec851-->
Évaluons à présent les quatre générateurs EMA (DCGAN et les trois branches sans normalisation) sur les mêmes 64 vecteurs latents `z_show` et disposons leurs sorties en grilles $8 \times 8$ :

<!--en:ee7a24ce-->
Sans normalisation par lots ni pénalités de gradient, la branche `NS` subit un effondrement complet des modes (produisant une texture grise uniforme pour les 64 codes latents ; voir l'exercice :exref:`ex_dcgan-rerun-arm-classic-loss`). L'ajout de $R_1 + R_2$ (`NS + R1 + R2` et `RpGAN + R1 + R2`) empêche cet effondrement et génère des silhouettes de sprites variées et centrées sur des fonds blancs nets.

<!--en:ae892e27-->
## Métriques d'évaluation quantitative

<!--en:c70106dc-->
L'inspection visuelle repère aisément un effondrement catastrophique, mais comparer deux générateurs fonctionnels exige des métriques quantitatives. L'évaluation standard des GAN plonge $n$ images réelles et $n$ images générées à travers un extracteur de caractéristiques préentraîné $\phi(x) \in \mathbb{R}^d$, puis mesure l'écart entre les deux lois empiriques de caractéristiques au moyen des distances analytiques de la :numref:`sec_gan_objectives`.

<!--en:cbb2d481-->
### FID et KID

<!--en:81b55e3e-->
1. **Distance de Fréchet Inception (FID)** :cite:`Heusel.Ramsauer.Unterthiner.ea.2017` : ajuste des lois gaussiennes multivariées $\mathcal{N}(\mu_p, \Sigma_p)$ et $\mathcal{N}(\mu_q, \Sigma_q)$ aux nuages de caractéristiques réelles et générées, puis calcule le carré de la distance de Wasserstein-2 entre elles :cite:`Dowson.Landau.1982,Givens.Shortt.1984` :

   $$
   \begin{aligned}
   \mathrm{FID}
   &= \big\| \mu_p - \mu_q \big\|^2 \\
   &\quad + \operatorname{tr}\!\Big( \Sigma_p + \Sigma_q
   - 2 \big( \Sigma_p^{1/2}\, \Sigma_q\, \Sigma_p^{1/2} \big)^{1/2} \Big).
   \end{aligned}
   $$
   :eqlabel:`eq_gan_fid`

   La FID ne dépend que des deux premiers moments de la distribution des caractéristiques, et son estimateur par substitution de la covariance empirique présente un biais strictement positif en $O(1/n)$ à taille d'échantillon finie (exercice :exref:`ex_dcgan-measure-finite-sample-bias`).

<!--en:1143fbfe-->
2. **Distance Inception à noyau (KID)** :cite:`Binkowski.Sutherland.Arbel.ea.2018` : calcule l'estimateur sans biais du carré de la divergence maximale en moyenne (`d2l.mmd2_unbiased`, :numref:`sec_gan_objectives`) à l'aide du noyau polynomial cubique $k(u, v) = (u^\top v / d + 1)^3$, qui compare les moments des caractéristiques jusqu'à l'ordre trois (exercice :exref:`ex_dcgan-moments-fid-kid`) :

   $$
   \begin{aligned}
   \widehat{\mathrm{MMD}}^2
   &= \frac{1}{n_p(n_p-1)} \sum_{i \neq i'} k\big(\phi(x_i), \phi(x_{i'})\big) \\
   &\quad + \frac{1}{n_q(n_q-1)} \sum_{j \neq j'} k\big(\phi(x'_j), \phi(x'_{j'})\big) \\
   &\quad - \frac{2}{n_p n_q} \sum_{i,j} k\big(\phi(x_i), \phi(x'_j)\big).
   \end{aligned}
   $$
   :eqlabel:`eq_gan_kid`

<!--en:cd64a997-->
### Un réseau extracteur de caractéristiques

<!--en:ccb9c3b6-->
Les bancs d'essai standards calculent la FID et la KID à partir des caractéristiques de dimension 2048 d'un réseau Inception-v3 préentraîné sur ImageNet ou des caractéristiques auto-supervisées de DINOv2 :cite:`Stein.Cresswell.Hosseinzadeh.ea.2023,Oquab.Darcet.Moutakanni.ea.2024`. Pour que ce notebook reste autonome, nous entraînons un classifieur CIFAR-10 léger à 3 blocs `d2l.FeatureCNN` (:numref:`subsec_utils_feature_cnn`) à la résolution $32 \times 32$ pendant 15 époques et utilisons son avant-dernière couche de dimension 128 en guise de $\phi$ (en sous-échantillonnant les sprites $64 \times 64$ en $32 \times 32$ par un pooling par moyenne $2 \times 2$).

<!--en:450419b5-->
En utilisant `batched` pour maîtriser l'empreinte mémoire lors de l'évaluation, nous chargeons CIFAR-10, entraînons `d2l.FeatureCNN` à la résolution $32 \times 32$ avec des décalages aléatoires de 4 pixels et vérifions son exactitude de classification sur le jeu de test :

<!--en:49a641c9-->
### Précision et rappel

<!--en:64be1072-->
Une distance scalaire unique telle que la FID ou la KID confond deux modes de défaillance distincts : une *faible fidélité* (génération d'images irréalistes hors du support de $p$) et une *faible couverture* (abandon de modes, faute de couvrir certaines régions de $p$). :citet:`Kynkaanniemi.Karras.Laine.ea.2019` les dissocient à l'aide de boules des $K$ plus proches voisins dans l'espace des caractéristiques. Autour de chaque caractéristique réelle $\phi(x_i)$, notons $B(\phi(x_i), r_i)$ la boule euclidienne atteignant son $K$-ième plus proche voisin réel ; définissons de manière analogue $B(\phi(x'_j), r'_j)$ parmi les caractéristiques générées (nous prenons $K = 3$). Alors :

<!--en:fe8ec8eb-->
La *précision* est la fraction d'échantillons générés qui tombent dans le support estimé des caractéristiques réelles, tandis que le *rappel* est la fraction d'échantillons réels couverts par le support estimé des caractéristiques générées. Lorsqu'un générateur s'effondre sur une sortie unique, ses rayons $r'_j$ aux $K$ plus proches voisins se réduisent à zéro, ce qui fait tomber le rappel à $0$.

<!--en:a6739e5e-->
### Évaluation des expériences

<!--en:7ed020bf-->
Nous évaluons $n = 4{,}059$ échantillons de chaque générateur, issus de sa moyenne mobile, par rapport aux 4059 sprites mis de côté. Chaque générateur est évalué sur deux tirages de codes latents, de sorte que la seconde ligne indique la sensibilité du score au seul renouvellement des échantillons. Comme seuil plancher, nous comparons entre eux deux sous-ensembles disjoints de 4059 images d'entraînement : tout écart entre eux provient du bruit d'estimation et, pour la FD, du biais à échantillon fini. Comme le réseau de caractéristiques est le nôtre, nous appelons ces scores FD et $\mathrm{MMD}^2$ plutôt que FID et KID ; ils ne sont pas comparables aux valeurs publiées, qui utilisent en outre douze fois plus d'échantillons. L'architecture de base étant dépourvue de tanh, nous tronquons ses sorties avant l'évaluation ; les deux dernières colonnes rapportent les fractions de valeurs brutes de pixels supérieures à $+1$ et inférieures à $-1$.

<!--en:d3c3cc72-->
Chaque ensemble de caractéristiques est comparé à celui des sprites mis de côté ; la première ligne indique le seuil plancher.

<!--en:97919362-->
Ce tableau met en lumière plusieurs enseignements clés :

<!--en:4e846ab4-->
1. **Seuil plancher réel contre réel :** deux ensembles disjoints de $4{,}059$ sprites réels obtiennent $\text{FD} \approx 0.2$ (en raison du biais de covariance à échantillon fini), $\widehat{\mathrm{MMD}}^2 \approx 0.000$, ainsi qu'une précision et un rappel de $0.95$. L'évaluation d'un second tirage de codes latents fait varier la FD d'au plus $\leq 0.2$.

<!--en:2caff9c3-->
2. **Effondrement face à l'entraînement pénalisé :** la variante `NS` non pénalisée qui s'effondre obtient $\text{FD} \approx 64\text{--}72$ avec $\text{recall} = 0.00$ et $\text{precision} \leq 0.07$. L'ajout de $R_1 + R_2$ réduit la FD d'un ordre de grandeur ($\sim 3.5\text{--}5.5$) et porte la précision à $\sim 0.35\text{--}0.4$ et le rappel à $\sim 0.4$.

<!--en:9afe1c5e-->
3. **Sensibilité à l'espace des caractéristiques (DCGAN face à l'architecture pénalisée) :** bien que l'architecture de base pénalisée produise des contours visuels plus nets et des fonds blancs propres en $64 \times 64$, le DCGAN de 2015 atteint une FD ($\sim 2$) et une $\widehat{\mathrm{MMD}}^2$ plus faibles dans les caractéristiques $32 \times 32$ de notre classifieur CIFAR-10, où le sous-échantillonnage $2 \times 2$ lisse les taches de haute fréquence du DCGAN. Les métriques dans l'espace des caractéristiques reflètent toujours les invariances et la résolution du réseau extracteur sous-jacent.

<!--en:ee96e2fa-->
## Interpolation latente et surapprentissage du critique

<!--en:33782492-->
### Interpolation dans l'espace latent

<!--en:b788f25a-->
Pour vérifier que le générateur a appris une application régulière des codes latents vers les images plutôt que de mémoriser des gabarits discrets, nous interpolons linéairement entre 64 paires de vecteurs latents, $z_t = (1 - t)z_0 + t z_1$ pour $t \in [0, 1]$, et comparons les images générées $G(z_t)$ aux fondus enchaînés pixel par pixel $(1 - t)G(z_0) + t G(z_1)$.

<!--en:2955f868-->
Les interpolants latents intermédiaires conservent la même précision dans l'espace des caractéristiques ($\sim 0.35\text{--}0.38$) que des tirages aléatoires du générateur et évoluent continûment en forme et en couleur, tandis que les fondus enchaînés pixel par pixel produisent des surimpressions fantomatiques dont la précision chute de moitié ($\sim 0.18\text{--}0.21$).

<!--en:603b81a4-->
### Surapprentissage du critique et augmentation sans fuite

<!--en:42f4e159-->
Avec $1.6\text{M}$ de paramètres et $36{,}538$ sprites d'entraînement, le critique voit chaque image d'entraînement environ 20 fois en 12 000 pas. Les critiques pénalisés présentent un écart de score très faible entre entraînement et validation ($+0.02$ à $+0.05$ face à une marge réel contre généré de $\sim 0.7$ ; exercice :exref:`ex_dcgan-scale-free-overfitting-statistic`). Sur des jeux de données plus petits ou des entraînements plus longs, cependant, la mémorisation par le discriminateur peut dégrader la FID :cite:`Karras.Aittala.Hellsten.ea.2020`. Le remède standard, l'augmentation adaptative du discriminateur (ADA, proposée par :citet:`Karras.Aittala.Hellsten.ea.2020`) et DiffAugment :cite:`Zhao.Liu.Lin.ea.2020`, applique des augmentations inversibles *sans fuite* (non-leaking) à la fois aux images réelles et générées au sein du graphe de gradient (tandis que l'augmentation des seules images réelles, comme nos retournements horizontaux, entraîne le générateur à reproduire la distribution augmentée ; exercice :exref:`ex_dcgan-augmentation-leaks`).

<!--en:30ac03ff-->
## Résumé

<!--en:c913f398-->
Le DCGAN stabilise l'entraînement antagoniste convolutif sous la perte logistique classique grâce aux convolutions transposées et à pas supérieur à un, à la normalisation par lots, à une initialisation des poids de faible variance ($\sigma = 0.02$) et à Adam avec $\beta_1 = 0.5$. La suppression de la normalisation par lots et des stabilisateurs architecturaux provoque l'effondrement complet de la perte logistique non pénalisée, tandis que l'ajout de pénalités de gradient centrées en zéro ($R_1 + R_2$) amortit les gradients du critique de deux ordres de grandeur et permet d'entraîner de manière fiable une architecture minimaliste à rééchantillonnage bilinéaire. La moyenne mobile exponentielle des poids du générateur atténue encore davantage les oscillations minimax, à condition de recalibrer les statistiques courantes de normalisation par lots lorsqu'elles sont présentes. Enfin, l'évaluation quantitative des images compare les nuages de caractéristiques réelles et générées au moyen de la distance de Fréchet (:eqref:`eq_gan_fid`), de la distance Inception à noyau (:eqref:`eq_gan_kid`), ainsi que de la précision et du rappel aux $K$ plus proches voisins, toujours étalonnés par rapport à un seuil plancher réel contre réel à échantillon fini.

<!--en:2294243a-->
## Exercices

<!--en:079b218a-->
1. **Poids de la pénalité de gradient et résolution d'image.** Comme $\nabla_x D(x)$ a la dimension de l'inverse d'une longueur, le poids de pénalité $\gamma$ dépend de la résolution de l'image et de l'échelle des pixels.
    1. Soit $U$ l'opérateur qui suréchantillonne une image $x$ de taille $64 \times 64$ en $128 \times 128$ en répliquant chaque pixel en un bloc $2 \times 2$, et soit $A$ l'opérateur qui moyenne chaque bloc $2 \times 2$ de sorte que $D' = D \circ A$ vérifie $D'(Ux) = D(x)$. Exprimez $\|\nabla D'(Ux)\|^2$ en fonction de $\|\nabla D(x)\|^2$, et déterminez le poids de pénalité $\gamma'$ qui rend la pénalité en $128 \times 128$ égale à celle en $64 \times 64$.
    1. Comment faut-il redimensionner $\gamma$ si les valeurs de pixels sont normalisées dans $[0, 1]$ au lieu de $[-1, 1]$ ?
    1. Reliez votre résultat en (a) à l'heuristique $\gamma \propto r^2 / B$ (pour une résolution $r$ et une taille du lot $B$) employée dans StyleGAN2-ADA :cite:`Karras.Aittala.Hellsten.ea.2020`.
   :exlabel:`ex_dcgan-penalty-weight-resolution`

<!--en:25d1f16f-->
1. [code] **Statistiques invariantes d'échelle du surapprentissage du critique.** Pour comparer la mémorisation du critique entre des objectifs ayant des échelles de scores différentes, :citet:`Karras.Aittala.Hellsten.ea.2020` définissent

   $$
   \begin{aligned}
   r_v &= \frac{\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{holdout}}]}{\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{generated}}]}, \\
   r_t &= \mathbb{E}\big[\operatorname{sign}(D_{\textrm{train}})\big].
   \end{aligned}
   $$

    1. Montrez que $r_v$ est invariant par toute transformation affine strictement positive $D \mapsto aD + c$ ($a > 0$), tandis que l'écart brut $\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{holdout}}]$ est multiplié par $a$ et que $r_t$ dépend du décalage $c$.
    1. Pour un critique par appariement invariant par translation, sous quelles transformations de $D$ la quantité $\mathbb{E}[\operatorname{sign}(D_{\textrm{train}} - D_{\textrm{holdout}})]$ est-elle invariante, et quelle valeur prend-elle lorsque les scores d'entraînement et de validation suivent des lois identiques ?
    1. Modifiez `train_arm` pour renvoyer `net_D` et calculez $r_v$ ainsi que $\mathbb{E}[\operatorname{sign}(D_{\textrm{train}} - D_{\textrm{holdout}})]$ sur 1024 images pour chacune des trois variantes.
   :exlabel:`ex_dcgan-scale-free-overfitting-statistic`

<!--en:9cc0a1eb-->
1. [code] **Biais à échantillon fini de la FID face à la KID.**
    1. Calculez la FD réel contre réel et $\widehat{\mathrm{MMD}}^2$ entre deux ensembles disjoints de $n$ sprites d'entraînement pour $n \in \{250, 500, 1000, 2000, 4059\}$ sur cinq découpages aléatoires chacun.
    1. Ajustez une régression linéaire de la FD en fonction de $1/n$ et extrapolez vers $1/n \to 0$ (:citet:`Chong.Forsyth.2020`). Quelle est l'ampleur du biais à échantillon fini en $n = 500$ et en $n = 4{,}059$ ?
    1. Répétez l'ajustement linéaire en $1/n$ pour le générateur `RpGAN + R1 + R2` face aux sprites mis de côté. Sachant que la pente en $1/n$ dépend de la covariance des caractéristiques du générateur, expliquez comment le biais à échantillon fini pour un petit $n$ peut inverser le classement de deux générateurs.
   :exlabel:`ex_dcgan-measure-finite-sample-bias`

<!--en:8021cfc2-->
1. [code] **Initialisation des poids et effondrement de modes.** ● Définissez la diversité d'échantillonnage comme la distance moyenne par paires dans l'espace des caractéristiques des images générées sur `z_show`, divisée par la distance moyenne par paires dans l'espace des caractéristiques de 64 sprites mis de côté.
    1. Enregistrez la diversité d'échantillonnage et $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$ tous les 500 pas pendant 5000 pas pour la variante `NS` non pénalisée sous l'initialisation fan-in de He et sous l'initialisation $\mathcal{N}(0, \sigma^2)$ avec $\sigma \in \{0.01, 0.02, 0.05\}$. Le pic de norme du gradient du critique précède-t-il la chute de diversité ?
    1. Répétez l'expérience avec l'initialisation fan-in sur trois graines aléatoires et mesurez de combien le pas d'effondrement varie d'une graine à l'autre.
   :exlabel:`ex_dcgan-rerun-arm-classic-loss`

<!--en:abbb7a5b-->
1. **Moments capturés par la FID et la KID.** ●
    1. Développez le noyau cubique de la KID $k(u, v) = (u^\top v / d + 1)^3$ par la formule du binôme pour montrer que la $\mathrm{MMD}^2(p, q)$ en population vaut

       $$\sum_{j=1}^{3} \binom{3}{j} d^{-j}\, \big\| \mathbb{E}_p[u^{\otimes j}] - \mathbb{E}_q[u^{\otimes j}] \big\|_F^2,$$

       et compare ainsi les trois premiers moments de la distribution des caractéristiques.
    1. En 1D ($d = 1$), calculez la FID en population et la $\mathrm{MMD}^2$ à noyau cubique entre $p = \mathcal{N}(0, 1)$ et (i) une loi exponentielle décalée $X - 1$ avec $X \sim \textrm{Exp}(1)$ (moyenne $0$, variance $1$, asymétrie $2$), puis (ii) le mélange symétrique $\tfrac12\mathcal{N}(-a, 1 - a^2) + \tfrac12\mathcal{N}(a, 1 - a^2)$ ($0 < a < 1$).
   :exlabel:`ex_dcgan-moments-fid-kid`

<!--en:bce0717a-->
1. **Augmentations de données sans fuite.** ● Soit $F$ l'opérateur de retournement horizontal et $T_\rho r = (1 - \rho)r + \rho\,F_\# r$ la loi obtenue en retournant les échantillons tirés de $r$ avec probabilité $\rho$.
    1. Lorsque seules les images réelles sont retournées avec $\rho = \tfrac12$ (comme dans `sample_real`), le générateur est entraîné vers $T_{1/2} p$. Si une fraction $\alpha$ des vrais sprites sont orientés à gauche sans équivalent orienté à droite, quelle fraction des échantillons produits par un générateur optimal seront orientés à droite ?
    1. Lorsque $T_\rho$ est appliqué à la fois aux images réelles et générées à l'intérieur du critique, utilisez $F^2 = I$ pour montrer que $T_\rho q = T_\rho p \implies q = p$ dès que $\rho \neq \tfrac12$ (*sans fuite*, selon :citet:`Karras.Aittala.Hellsten.ea.2020`), tandis qu'en $\rho = \tfrac12$ toute loi partageant la densité symétrisée par retournement de $p$ est indiscernable de $p$.
   :exlabel:`ex_dcgan-augmentation-leaks`

<!--en:0168d7f7-->
[Discussions](https://d2l.discourse.group/t/36812)

<!--en:2f3e9583-->
GAN convolutifs profonds et stabilisation architecturale<br>**convolutions transposées · conventions DCGAN · moyenne mobile exponentielle et recalibrage BatchNorm · architecture R3GAN sans normalisation · FID, KID et précision/rappel**

<!--en:35b9cdb9-->
::: {.slide title="Passer des vecteurs plats aux images RVB 64×64"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:a3111a77-->
Les générateurs MLP denses (§{sec_basic_gan}) ignorent la localité 2D et produisaient des silhouettes $28 \times 28$ granuleuses ; synthétiser des images RVB $64 \times 64$ est plus ardu :

<!--en:e10682ad-->
- **Synthèse spatiale en grande dimension :** une image RVB $64 \times 64$ comporte $3 \times 64 \times 64 = 12{,}288$ valeurs de pixels corrélées, générées à partir d'un tirage latent à $100$ dimensions $z \sim \mathcal{N}(0, I_{100})$.

<!--en:53247227-->
- **Jeu de données de référence ($40{,}597$ sprites Pokémon) :** redimensionnés en $64 \times 64$ et ramenés dans $[-1, 1]$, répartis en $36{,}538$ sprites d'entraînement et $4{,}059$ sprites de test mis de côté pour l'évaluation quantitative.

<!--en:fc02691c-->
- **Deux questions directrices :** (1) les pénalités de gradient centrées en zéro ($R_1 + R_2$) remplacent-elles BatchNorm et les stabilisateurs architecturaux ? (2) comment évaluer la fidélité d'image et la couverture des modes sans vraisemblance ?

<!--en:a24e26c4-->
::: {.slide title="Suréchantillonnage spatial par convolutions transposées"}

<!--en:b6eae6dc-->
[Doublement de résolution]{.kicker}

<!--en:ad1ec1ba-->
- **Hiérarchie de doublement de résolution :** l'étage 1 ($k = 4, s = 1, p = 0$) projette $1 \times 1 \to 4 \times 4$ ; les étages 2 à 5 ($k = 4, s = 2, p = 1$) doublent la largeur spatiale selon $4 \to 8 \to 16 \to 32 \to 64$.

<!--en:b76a100f-->
- **Écueil des artefacts en damier (Odena et al., 2016) :** lorsque la taille de noyau $k$ n'est pas divisible par le pas $s$ (p. ex. $k = 3, s = 2$), des pixels de sortie adjacents reçoivent un nombre alterné de recouvrements ($2, 1, 2, 1$), imprimant des artefacts en damier.

<!--en:e453b079-->
::: {.slide title="L'architecture DCGAN de 2015 et ses stabilisateurs"}

<!--en:fc0cea51-->
[Conventions architecturales]{.kicker}

<!--en:9fa67d90-->
Radford, Metz et Chintala (2015) ont stabilisé la perte logistique non saturante non pénalisée au moyen de cinq conventions architecturales :

<!--en:2bac0b35-->
1. **Hiérarchie entièrement convolutive :** remplacer toutes les couches de pooling et couches denses par des convolutions transposées dans $G$ ($512 \to 256 \to 128 \to 64 \to 3$) et des convolutions à pas dans $D$.

<!--en:1a348546-->
2. **Normalisation par lots :** normaliser les activations après chaque convolution, *sauf* à la couche de sortie du générateur et au bloc d'entrée du discriminateur.

<!--en:fc065211-->
3. **Activations, initialisation et Adam :** ReLU + $\tanh$ en sortie dans $G$ ; leaky ReLU ($\text{slope} = 0.2$) partout dans $D$ ; poids tirés selon $\mathcal{N}(0, 0.02^2)$ ; Adam avec momentum réduit $\beta_1 = 0.5$.

<!--en:e8e90be1-->
::: {.slide title="Implémenter les blocs générateur et critique de DCGAN" only="pytorch"}

<!--en:5a2cf839-->
[Construction du code]{.kicker}

<!--en:bcce77dd-->
::: {.slide title="Implémenter les blocs générateur et critique de DCGAN" only="jax"}

<!--en:5a2cf839-2-->
[Construction du code]{.kicker}

<!--en:2b40cbf8-->
Initialisation de DCGAN : noyaux tirés selon $\mathcal{N}(0, 0.02^2)$, échelles de BatchNorm selon $\mathcal{N}(1, 0.02^2)$ et moyennes glissantes de facteur d'oubli $0.9$ :

<!--en:0a270180-->
::: {.slide title="Implémenter les blocs générateur et critique de DCGAN (suite)" only="jax"}

<!--en:5a2cf839-3-->
[Construction du code]{.kicker}

<!--en:53de967e-->
Le bloc générateur suréchantillonne par convolution transposée ; le bloc critique sous-échantillonne par convolution à pas :

<!--en:6859f9b8-->
::: {.slide title="Implémenter les blocs générateur et critique de DCGAN (réseaux)" only="jax"}

<!--en:5a2cf839-4-->
[Construction du code]{.kicker}

<!--en:ad26929f-->
L'empilement des blocs transforme un vecteur latent à 100 dimensions en une image RVB $64 \times 64$, puis la ramène à un score unique :

<!--en:19d942e0-->
::: {.slide title="Moyenne mobile des poids (EMA) et recalibrage BatchNorm" only="pytorch"}

<!--en:b5f00f5b-->
[Amortissement des orbites rotationnelles]{.kicker}

<!--en:2bc5bedd-->
Comme les itérés de gradient minimax orbitent autour de l'équilibre (§{sec_gan_convergence}), leur centre de masse se trouve plus près de la solution que le dernier itéré. On échantillonne donc à partir d'une **moyenne mobile exponentielle (EMA)** des paramètres du générateur :

<!--en:c4f2d78e-->
- **Paramétrage par demi-vie ($n_{1/2}$ pas, $\beta = 2^{-1/n_{1/2}}$) :**
  $$\bar{\theta} \leftarrow \beta\,\bar{\theta} + (1 - \beta)\,\theta$$
  La demi-vie est fixée à $32{,}000$ images ($n_{1/2} = 125$ pas pour une taille du lot de $256$ ; $500$ pas pour une taille du lot de $64$).

<!--en:9d2a1a2b-->
- **Écueil : statistiques BatchNorm obsolètes :** copier les moyennes et variances glissantes du réseau actif crée un décalage avec les poids moyennés $\bar{\theta}$. Après l'entraînement, $100$ nouveaux lots sont passés en mode `train()` ($0.9^{100} \approx 3 \times 10^{-5}$) afin de recalibrer les tampons BatchNorm pour $\bar{\theta}$.

<!--en:a2c4041d-->
::: {.slide title="Moyenne mobile des poids (EMA) et recalibrage BatchNorm" only="jax"}

<!--en:b5f00f5b-2-->
[Amortissement des orbites rotationnelles]{.kicker}

<!--en:2bc5bedd-2-->
Comme les itérés de gradient minimax orbitent autour de l'équilibre (§{sec_gan_convergence}), leur centre de masse se trouve plus près de la solution que le dernier itéré. On échantillonne donc à partir d'une **moyenne mobile exponentielle (EMA)** des paramètres du générateur :

<!--en:c4f2d78e-2-->
- **Paramétrage par demi-vie ($n_{1/2}$ pas, $\beta = 2^{-1/n_{1/2}}$) :**
  $$\bar{\theta} \leftarrow \beta\,\bar{\theta} + (1 - \beta)\,\theta$$
  La demi-vie est fixée à $32{,}000$ images ($n_{1/2} = 125$ pas pour une taille du lot de $256$ ; $500$ pas pour une taille du lot de $64$).

<!--en:9d2a1a2b-2-->
- **Écueil : statistiques BatchNorm obsolètes :** copier les moyennes et variances glissantes du réseau actif crée un décalage avec les poids moyennés $\bar{\theta}$. Après l'entraînement, $100$ nouveaux lots sont passés en mode `train()` ($0.9^{100} \approx 3 \times 10^{-5}$) afin de recalibrer les tampons BatchNorm pour $\bar{\theta}$.

<!--en:b432368a-->
::: {.slide title="Moyenne mobile des poids (EMA) et recalibrage BatchNorm (suite)" only="jax"}

<!--en:b5f00f5b-3-->
[Amortissement des orbites rotationnelles]{.kicker}

<!--en:d80c2dfa-->
`average` effectue une mise à jour compilée : chaque paramètre de la copie est rapproché du modèle actif et le reste de l'état, comme les statistiques BatchNorm, est copié :

<!--en:93e63b94-->
::: {.slide title="Résultats d'entraînement de DCGAN sur les sprites Pokémon"}

<!--en:14bf9eab-->
[Référence sur 20 époques]{.kicker}

<!--en:7beed333-->
L'entraînement de DCGAN pendant $20$ époques ($2{,}840$ pas avec une taille du lot de $256$, $\text{lr} = 2 \times 10^{-4}, \beta_1 = 0.5$) sous la perte logistique non saturante classique produit des sprites variés et reconnaissables :

<!--en:3169b1fd-->
- **Inspection visuelle :** les sprites générés présentent des silhouettes et des palettes de couleurs diversifiées sur fond blanc, mais avec des textures tachetées à haute fréquence.

<!--en:d0193b27-->
- **Perte du critique sous l'équilibre :** bien que `loss_D` ($\sim 0.25\text{--}0.45$) reste nettement sous le niveau de tirage aléatoire $2\log 2 \approx 1.39$, la normalisation par lots et l'initialisation $\mathcal{N}(0, 0.02^2)$ préviennent l'effondrement des modes.

<!--en:ae811728-->
::: {.slide title="Pourquoi retirer BatchNorm ? L'architecture minimaliste R3GAN"}

<!--en:9ca574c2-->
[Des heuristiques aux objectifs pénalisés]{.kicker}

<!--en:3f445209-->
- **Pourquoi supprimer BatchNorm pour $R_1 + R_2$ ?** La normalisation par lots couple tous les échantillons d'un mini-lot, ce qui invalide le calcul indépendant des gradients d'entrée par échantillon $\nabla_{x_i} D(x_i)$ pénalisés par $R_1$ et $R_2$.

<!--en:c1c99b0b-->
- **Architecture minimaliste sans normalisation (inspirée de R3GAN, Huang et al., 2024) :**
  - **Rééchantillonnage bilinéaire + convolutions $3 \times 3$ :** remplace les convolutions transposées ou à pas $4 \times 4$ afin d'éviter les artefacts en damier.
  - **Aucune couche de normalisation ni $\tanh$ en sortie :** $G$ ($2.8\text{M}$ paramètres, partant d'une constante apprise $4 \times 4 \times 128$ + $z$ projeté) et $D$ ($1.6\text{M}$ paramètres) utilisent tous deux leaky ReLU ($\text{slope} = 0.2$) avec l'initialisation fan-in de He $\mathrm{Var}(w) = \frac{2}{(1 + 0.2^2)\,n_{\mathrm{in}}}$.

<!--en:b461d260-->
::: {.slide title="Implémenter le générateur sans normalisation" layout="tight"}

<!--en:ccb020e5-->
[Architecture en code]{.kicker}

<!--en:49cc584e-->
- **Tronc 4×4 + 4 étages bilinéaires :** concatène un tenseur constant appris $4 \times 4 \times 128$ à un vecteur latent projeté, puis suréchantillonne par interpolation bilinéaire + convolutions $3 \times 3$ + leaky ReLU :

<!--en:dc0074ae-->
::: {.slide title="Implémenter le générateur sans normalisation (code)" layout="tight"}

<!--en:ccb020e5-2-->
[Architecture en code]{.kicker}

<!--en:2940236e-->
::: {.slide title="Implémenter le critique sans normalisation" layout="tight"}

<!--en:ccb020e5-3-->
[Architecture en code]{.kicker}

<!--en:66aaa1ab-->
- **Lignes de lot indépendantes :** symétrique de $G$ avec quatre étages de convolution $3 \times 3$, leaky ReLU et sous-échantillonnage bilinéaire jusqu'à une carte de caractéristiques $4 \times 4$ notée $\phi(x)$, sans BatchNorm :

<!--en:6259aa2e-->
::: {.slide title="Implémenter le critique sans normalisation (code)" layout="tight"}

<!--en:ccb020e5-4-->
[Architecture en code]{.kicker}

<!--en:5fcdb130-->
::: {.slide title="Ablation contrôlée à trois branches sur l'objectif"}

<!--en:0663da23-->
[Protocole expérimental]{.kicker}

<!--en:32e84cac-->
Entraînement à trois reprises de l'architecture sans normalisation à partir de poids initiaux identiques (Adam $\beta_1 = 0$, $\beta_2 = 0.99$, $\text{lr} = 2 \times 10^{-4}$, taille du lot $64$, retournements horizontaux, demi-vie EMA de $500$ pas), en modifiant un seul composant de l'objectif à la fois :

<!--en:8162d4c0-->
| Branche expérimentale | Perte du critique $L(D)$ | Pénalité de gradient $\frac{\gamma}{2}(R_1 + R_2)$ | Pas d'entraînement | Hypothèse testée |

<!--en:fa0fcd32-->
| **`NS`** | Logistique classique (`gan_loss_D`) | $\gamma = 0$ (aucune) | $6{,}000$ | L'architecture nue s'entraîne-t-elle sans BatchNorm ni pénalités ? |

<!--en:fdf2ee61-->
| **`NS + R1 + R2`** | Logistique classique (`gan_loss_D`) | $\gamma = 10$ | $12{,}000$ | Les pénalités centrées en zéro $R_1 + R_2$ remplacent-elles BatchNorm ? |

<!--en:35dbe314-->
| **`RpGAN + R1 + R2`** | Appariement relativiste (`rpgan_loss_D`) | $\gamma = 10$ | $12{,}000$ | Le classement par paires améliore-t-il la perte logistique pénalisée ? |

<!--en:01dba6a4-->
::: {.slide title="Raideur du critique, exactitude par paires et poids de rang" layout="tight"}

<!--en:2b547e79-->
[Courbes de dynamique d'entraînement]{.kicker}

<!--en:b0b9dd59-->
Le suivi tous les $250$ pas de $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$, de l'exactitude de classement par paires $\hat{P}(D(x) > D(x'))$ et du poids de rang relativiste $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$ explique pourquoi l'exécution non pénalisée s'effondre :

<!--en:dd7363ec-->
- **Raideur du critique ($\mathbb{E}_x\|\nabla_x D\|^2$, à gauche) :** sans $R_1 + R_2$, la norme du gradient du critique grimpe d'un facteur $100\times$ ($1\text{--}8$ contre $\sim 0.01$ pour les deux branches pénalisées).

<!--en:273f7849-->
- **Exactitude face au poids de rang (au milieu et à droite) :** les trois critiques ordonnent correctement $> 90\%$ des paires, si bien que l'exactitude de classement seule n'alerte pas de l'effondrement. Toutefois, le critique non pénalisé abaisse $w_{\mathrm{Rp}}$ sous $0.15$, tandis que les critiques pénalisés maintiennent une marge modérée sur les logits ($w_{\mathrm{Rp}} \in [0.25, 0.40]$, différence médiane $\approx 0.7$).

<!--en:b8b95539-->
::: {.slide title="Comparaison visuelle : les pénalités évitent l'effondrement"}

<!--en:2112c738-->
[Grilles de sprites générés]{.kicker}

<!--en:21457778-->
Évaluation des quatre générateurs EMA sur les mêmes $64$ vecteurs latents `z_show` :

<!--en:89c9a9fc-->
- Sans BatchNorm ni $R_1 + R_2$, la branche non pénalisée `NS` s'effondre complètement sur une texture grise uniforme, alors que les deux branches pénalisées (`NS + R1 + R2` et `RpGAN + R1 + R2`) produisent des silhouettes de sprites nettes et diversifiées sur fond blanc propre.

<!--en:c6e73c89-->
::: {.slide title="Évaluation dans l'espace des caractéristiques : FID et KID" layout="tight"}

<!--en:f0159241-->
[Métriques quantitatives de qualité]{.kicker}

<!--en:54199155-->
Pour comparer quantitativement des générateurs, les images réelles et générées sont plongées via un extracteur de caractéristiques préentraîné $\phi(x) \in \mathbb{R}^d$ afin de calculer des distances analytiques entre lois de caractéristiques :

<!--en:24f70f07-->
- **Fréchet Inception Distance (FID ; Heusel et al., 2017) :** ajuste des gaussiennes $\mathcal{N}(\mu_p, \Sigma_p)$ et $\mathcal{N}(\mu_q, \Sigma_q)$ aux caractéristiques réelles et générées et calcule leur distance $W_2$ au carré :
  $$\mathrm{FID} = \|\mu_p - \mu_q\|^2 + \operatorname{tr}\!\Big(\Sigma_p + \Sigma_q - 2\big(\Sigma_p^{1/2}\Sigma_q\Sigma_p^{1/2}\big)^{1/2}\Big)$$
  Capte les deux premiers moments ; présente un biais de covariance à échantillon fini strictement positif en $O(1/n)$.

<!--en:cd71c20c-->
- **Kernel Inception Distance (KID ; Bińkowski et al., 2018) :** estimateur sans biais $\widehat{\mathrm{MMD}}^2$ à noyau polynomial cubique $k(u, v) = (u^\top v / d + 1)^3$ (compare les moments jusqu'au 3e ordre ; sans biais quelle que soit la taille d'échantillon $n$).

<!--en:1b1c670f-->
::: {.slide title="Évaluation dans l'espace des caractéristiques : FID et KID (Code)" layout="tight"}

<!--en:f0159241-2-->
[Métriques quantitatives de qualité]{.kicker}

<!--en:787c5433-->
::: {.slide title="Fidélité et couverture : précision et rappel par k plus proches voisins" layout="tight"}

<!--en:20d5e8e3-->
[Estimation du support par k-NN]{.kicker}

<!--en:bd718e29-->
Une distance unique telle que la FID ou la KID confond une **faible fidélité des échantillons** (artefacts irréalistes) et une **faible couverture des modes** (abandon de modes). Kynkäänniemi et al. (2019) les dissocient à l'aide de boules des $K$ plus proches voisins ($K = 3$) dans l'espace des caractéristiques :

<!--en:0b363998-->
- Autour de chaque caractéristique réelle $\phi(x_i)$, tracer la boule euclidienne $B(\phi(x_i), r_i)$ atteignant son $K$-ième plus proche voisin réel ; définir $B(\phi(x'_j), r'_j)$ de façon analogue parmi les caractéristiques générées :
  $$\mathrm{precision} = \frac{1}{n_q}\sum_{j=1}^{n_q}\mathbb{1}\!\left[\phi(x'_j) \in \bigcup_i B\big(\phi(x_i), r_i\big)\right]$$
  $$\mathrm{recall} = \frac{1}{n_p}\sum_{i=1}^{n_p}\mathbb{1}\!\left[\phi(x_i) \in \bigcup_j B\big(\phi(x'_j), r'_j\big)\right]$$

<!--en:9b53153e-->
- Lorsqu'un générateur s'effondre sur une sortie unique, ses rayons vérifient $r'_j \to 0$, ce qui entraîne **$\mathrm{recall} \to 0$**.

<!--en:b718d984-->
::: {.slide title="Fidélité et couverture : précision et rappel par k plus proches voisins (Code)" layout="tight"}

<!--en:20d5e8e3-2-->
[Estimation du support par k-NN]{.kicker}

<!--en:e5215078-->
::: {.slide title="Évaluer les expériences face à un plancher réel contre réel" layout="tall-output"}

<!--en:8ac029fe-->
[Évaluation sur 4059 sprites]{.kicker}

<!--en:5bed6823-->
À partir des caractéristiques 128D du classifieur CIFAR-10 à 3 blocs `FeatureCNN` (sprites $64 \times 64$ sous-échantillonnés en $32 \times 32$ par pooling par moyenne), on évalue $n = 4{,}059$ échantillons générés face aux $4{,}059$ sprites mis de côté sur deux tirages latents indépendants :

<!--en:03af1577-->
- **1. Plancher réel contre réel :** deux ensembles réels disjoints obtiennent $\mathrm{FD} \approx 0.18$ (biais de covariance à échantillon fini), $\widehat{\mathrm{MMD}}^2 \approx 0.000$, et une précision ainsi qu'un rappel de $0.95$.

<!--en:b563e641-->
::: {.slide title="Évaluer les expériences face à un plancher réel contre réel (suite)"}

<!--en:8ac029fe-2-->
[Évaluation sur 4059 sprites]{.kicker}

<!--en:335de6ba-->
- **2. Effondrement face aux variantes pénalisées :** la variante `NS` non pénalisée obtient $\mathrm{FD} \approx 64\text{--}72$ avec $\mathrm{recall} = 0.00$ ; l'ajout de $R_1 + R_2$ divise la FD par dix ($\sim 3.5\text{--}5.5$) et rétablit la précision à $\sim 0.35\text{--}0.4$ et le rappel à $\sim 0.4$.

<!--en:2da0588a-->
- **3. Invariance du réseau extracteur :** comme le pooling $2 \times 2$ en amont de `FeatureCNN` en $32 \times 32$ lisse les taches de haute fréquence du DCGAN, celui-ci obtient la plus faible FD ($\sim 2.0$) bien qu'il paraisse plus tacheté en $64 \times 64$.

<!--en:db5473ce-->
::: {.slide title="Interpolation dans l'espace latent face aux fondus pixel par pixel"}

<!--en:76209c44-->
[Tester la régularité de la variété]{.kicker}

<!--en:59b3813b-->
Pour vérifier que `RpGAN + R1 + R2` apprend une variété d'images régulière plutôt que de mémoriser des gabarits discrets, on interpole linéairement entre $64$ paires de codes latents, $z_t = (1 - t)z_0 + t z_1$ ($t \in [0, 1]$), et on compare $G(z_t)$ aux fondus enchaînés pixel par pixel $(1 - t)G(z_0) + t G(z_1)$ :

<!--en:97326296-->
- **Transitions sur la variété :** les pas latents intermédiaires conservent toute la précision à 3 plus proches voisins du générateur ($\sim 0.35\text{--}0.38$) et évoluent continûment en forme et en couleur sans saut discret.

<!--en:542afbe6-->
- **Fondus hors de la variété :** les mélanges pixel par pixel créent des surimpressions fantomatiques dont la précision dans l'espace des caractéristiques chute de moitié ($\sim 0.18\text{--}0.21$).

<!--en:f14e1a83-->
::: {.slide title="Surapprentissage du critique et augmentation sans fuite"}

<!--en:3573544c-->
[Écueil de généralisation à faible volume de données]{.kicker}

<!--en:d16ea3fa-->
- **Risque de surapprentissage sur petit jeu de données :** sous $R_1 + R_2$, l'écart du critique entre entraînement et validation reste infime ($+0.02\text{--}0.05$) sur $36{,}538$ sprites, mais des jeux plus restreints exigent une augmentation de données pour éviter la mémorisation par le critique.

<!--en:d5350e55-->
- **Pourquoi augmenter uniquement les images réelles fuit :** appliquer un retournement aléatoire $T_\rho$ aux seules images réelles entraîne $G$ à reproduire $T_\rho p$ (générant des copies orientées à droite de sprites strictement orientés à gauche).

<!--en:791eb4be-->
- **Augmentation sans fuite (ADA / DiffAugment) :** appliquer une transformation inversible $T_\rho$ ($\rho \neq \frac{1}{2}$) à la fois aux images réelles **et** générées à l'intérieur de $D$, de sorte que $T_\rho q = T_\rho p \implies q = p$.

<!--en:1d3250fe-->
::: {.slide title="Vérification des acquis : convolutions, métriques et retournements"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:8bc0297f-->
Vérifier la maîtrise des architectures de GAN convolutifs et des métriques d'évaluation :

<!--en:9738d455-->
1. **Mise à l'échelle de $\gamma$ avec la résolution :** soit une image $x$ de taille $64 \times 64$ suréchantillonnée en $128 \times 128$ par réplication de chaque pixel en un bloc $2 \times 2$ ($Ux$), et un critique $128 \times 128$ défini par $D'(Ux) = D(x)$ qui moyenne en retour chaque bloc $2 \times 2$. Comment $\|\nabla D'(Ux)\|^2$ se compare-t-il à $\|\nabla D(x)\|^2$, et comment $\gamma'$ doit-il varier avec la résolution $r$ pour laisser la pénalité invariante ?

<!--en:1fc8339e-->
2. **Diagnostic des modes de défaillance par la précision et le rappel :** le générateur A obtient $(\text{precision}, \text{recall}) = (0.78, 0.01)$, tandis que le générateur B obtient $(\text{precision}, \text{recall}) = (0.12, 0.68)$. Quel mode de défaillance présente chaque générateur ?

<!--en:557b98b6-->
**Réponses :**

<!--en:b2c4dafe-->
1. Comme chaque pixel de $x$ est réparti sur $4$ pixels de $Ux$ affectés chacun d'un poids $\frac{1}{4}$, on a $\|\nabla D'(Ux)\|^2 = 4 \cdot \frac{1}{16}\|\nabla D(x)\|^2$ $= \mathbf{\frac{1}{4}\|\nabla D(x)\|^2}$. Pour maintenir la pénalité invariante lorsque la résolution double, le poids doit quadrupler : **$\gamma' = 4\gamma \propto r^2$**.

<!--en:8e071ade-->
2. **Le générateur A** affiche une forte précision mais un rappel quasi nul : il souffre d'**effondrement de modes** (produisant des échantillons réalistes issus d'un seul ou de quelques modes). **Le générateur B** affiche une faible précision mais un rappel élevé : il couvre largement le support des données mais produit de nombreuses **images aberrantes bruitées et de faible fidélité**.

<!--en:ffd482b1-->
::: {.slide title="Vérification des acquis : convolutions, métriques et retournements (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:1d3a1a7c-->
3. **Fuite par retournements horizontaux :** soit une fraction $\alpha$ de vrais sprites orientés vers la gauche sans équivalent orienté vers la droite, tous les autres sprites étant symétriques par réflexion. Si seules les images réelles d'entraînement sont retournées avec probabilité $\frac{1}{2}$, quelle fraction des échantillons produits par un générateur optimal seront orientés vers la droite ?

<!--en:23db34b8-->
**Réponse :**

<!--en:9731ed3c-->
3. Le générateur reproduit la distribution symétrisée par retournement $T_{1/2}p$, dans laquelle la moitié de la masse asymétrique $\alpha$ orientée à gauche est retournée vers la droite : une fraction **$\alpha / 2$** des échantillons générés seront donc orientés vers la droite.

<!--en:4ae564a6-->
::: {.slide title="Résumé : GAN convolutifs et évaluation d'images"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:c1d616dd-->
- **Des heuristiques DCGAN à R3GAN :** le rééchantillonnage bilinéaire associé à des convolutions $3 \times 3$ élimine les artefacts en damier des convolutions transposées, tandis que la suppression de BatchNorm maintient l'indépendance des lignes d'un lot pour calculer exactement les pénalités de gradient $R_1 + R_2$ par échantillon.

<!--en:98821b57-->
- **Moyenne mobile exponentielle (EMA) des poids :** lisse les orbites minimax rotationnelles ($\bar{\theta} \leftarrow \beta\bar{\theta} + (1-\beta)\theta$) ; exige $100$ passes fraîches en mode `train()` pour recalibrer les tampons de normalisation par lots lorsque BatchNorm est présent.

<!--en:abe10f69-->
- **Métriques complémentaires dans l'espace des caractéristiques :** étalonner la **FID** par rapport au plancher réel contre réel en $+O(1/n)$, utiliser la **KID** pour des comparaisons sans biais à $n$ fini, et rapporter la **précision et le rappel aux $K$ plus proches voisins** afin de dissocier fidélité et couverture des modes.
