<!--en:5b1cad36-->
# Génération en peu d'étapes

<!--en:1c229abd-->
Un modèle de diffusion tire un échantillon en sollicitant son réseau encore et encore. Les échantillonneurs de la :numref:`sec_diffusion-samplers` ont ramené le millier d'appels de la chaîne ancestrale à une cinquantaine environ, et les modèles latents de la :numref:`sec_diffusion-latent` ont réduit le coût de chaque appel ; mais cinquante reste cinquante, alors que le générateur d'un GAN (:numref:`chap_gans`) n'en exigeait qu'un seul. Pourquoi ne pas effectuer un unique grand pas ? Cela échoue, et non faute d'un bon réseau : même avec le champ de vitesse exact, un seul pas d'Euler de l'EDO de flot de probabilité envoie tout point de départ sur la moyenne des données (:numref:`sec_diffusion-integration`). Pour un mélange de trois amas, ce point tombe entre les amas, là où ne réside aucune donnée.

<!--en:850f78ed-->
Une vitesse indique à l'échantillonneur dans quelle direction avancer ; un pas unique a besoin de savoir où il aboutira. Nous demandons donc au réseau d'apprendre la solution de l'EDO plutôt que son second membre, c'est-à-dire une application associant à un point pris à un instant donné l'endroit où se trouve sa trajectoire à un instant antérieur. :citet:`Song.Dhariwal.Chen.ea.2023` ont appris le saut direct vers les données en distillant un modèle de diffusion entraîné, l'*enseignant*, dans un nouveau réseau, l'*élève*, qu'ils ont appelé *modèle de cohérence*. :citet:`Geng.Deng.Bai.ea.2025` ont appris des sauts sur un intervalle quelconque à partir des seules données et ont baptisé leur méthode *MeanFlow*. L'entraînement demeure une régression à un seul réseau, et un même bruit produit toujours le même échantillon, de sorte qu'un élève peut être comparé image par image à son enseignant. La :numref:`sec_gan_beyond` a emprunté une autre voie en entraînant des générateurs en un pas face à un critique ; nous y reviendrons en fin de section. Voyons d'abord où pèchent un pas ou quelques pas d'Euler, avant d'établir une perte commune aux deux méthodes et d'entraîner des modèles élèves sur l'exemple fil conducteur ainsi que sur Fashion-MNIST.

<!--en:521b2d3b-->
## Grands pas d'Euler

<!--en:a9700a6f-->
Sur un champ exact, un grand pas d'Euler commet une seule erreur : il suit la tangente alors que la trajectoire s'incurve. En $t = 1$, cette erreur est aussi grande qu'elle peut l'être : depuis n'importe quel point de départ, la vitesse pointe vers la moyenne des données, et un pas de longueur unité y atterrit directement (:numref:`sec_diffusion-integration`). Les pas suivants repartent de points qui ont commencé à s'engager vers un mode et visent mieux, mais chacun coupe encore à travers la courbe.

<!--en:4d26998e-->
### Pas d'Euler sur le champ exact

<!--en:54548251-->
La :numref:`sec_diffusion-integration` a présenté les résultats pour un, dix et cent pas ; qu'en est-il pour deux et quatre pas ? `mix.velocity` évalue le champ exact du mélange, `d2l.make_pred` le convertit au format de prédicteur qu'intègre `d2l.ode_sample`, et nous exécutons la méthode d'Euler avec 1, 2, 4 et 10 pas à partir des mêmes 20 000 départs gaussiens. Les lignes à deux et quatre pas constituent la référence que les modèles élèves de cette section devront battre.

<!--en:1fe83372-->
Un seul pas place tous les échantillons sur la moyenne $(-0.5, -0.7)$, que `summary` comptabilise comme point aberrant et rattache au mode le plus proche, qui est aussi le plus lourd : d'où les poids 1/0/0. Deux pas atteignent les modes mais laissent environ un quart des échantillons égarés entre eux, avec des poids d'environ 0,64/0,22/0,14 au lieu de 0,5/0,3/0,2. Le premier demi-pas vise toujours la moyenne, située au plus près du mode principal, lequel capte ainsi un surplus de masse. Quatre pas laissent encore environ 6,5 % d'échantillons aberrants, et dix pas environ 2 %, contre environ 1 % pour les données elles-mêmes. Avec un champ exact, tout cet excédent provient de l'erreur de discrétisation du pas.

<!--en:e53c3e6a-->
### Reflow

<!--en:f9300b8c-->
Pourquoi les trajectoires s'incurvent-elles au juste ? Chaque exemple d'entraînement relie par un segment rectiligne un point de données à un vecteur de bruit tiré indépendamment, mais les segments issus d'exemples différents se croisent. Là où ils se croisent, le champ moyenne leurs directions, et les trajectoires intégrales, qui ne peuvent se croiser, contournent ces intersections (:numref:`sec_mdl-rectified-flow`). La courbure provient ainsi de l'appariement entre le bruit et les données, et non de la fonction de perte.

<!--en:2dce239f-->
*Reflow* :cite:`Liu.Gong.Liu.2022` modifie cet appariement. Il associe chaque vecteur de bruit à l'échantillon qu'un modèle déjà entraîné atteint à partir de lui, puis réentraîne le réseau sur ces nouvelles paires. Chaque nouveau segment est la corde d'une trajectoire de l'ancien modèle ; or, comme ces trajectoires ne se croisent jamais, leurs cordes se croisent rarement. La :numref:`subsec_mdl-reflow` démontre qu'un Reflow mené avec le champ exact préserve la distribution des données sans jamais accroître le coût de transport, et sur le jeu des deux lunes, un seul pas d'Euler du modèle rectifié fait aussi bien que de nombreux pas du modèle initial.

<!--en:b6af0b58-->
Un champ appris affaiblit toutefois cette garantie. Les nouvelles paires aboutissent aux échantillons du modèle et non aux données réelles, si bien que le modèle issu de Reflow hérite des erreurs du modèle d'origine : sur les deux lunes, il reproduit les échantillons initiaux avec leurs défauts (:numref:`subsec_mdl-reflow`), et un modèle d'images transmet de la même manière chaque imperfection de ses échantillons. Chaque passe coûte en outre un entraînement complet, et les meilleurs résultats en un pas obtenus par :citet:`Liu.Gong.Liu.2022` provenaient malgré tout d'une distillation finale du modèle rectifié. La suite de cette section modifie ce que produit le réseau plutôt que la manière d'apparier les données.

<!--en:a37a065d-->
## Applications de flot

<!--en:40ace210-->
Un modèle de vitesse indique la direction que prend une trajectoire ; une application de flot (flow map) indique son point d'arrivée.

<!--en:269eef68-->
### L'intégrale de la vitesse

<!--en:1c48246f-->
Intégrons l'EDO de flot de probabilité $d\mathbf{x}_\tau / d\tau =
\mathbf{u}_\tau(\mathbf{x}_\tau)$ à partir d'un point $\mathbf{x}$ pris à l'instant $t$ en remontant jusqu'à un instant antérieur $s \leq t$. Le point d'arrivée définit l'*application de flot* $\Phi_{t \to s}(\mathbf{x})$. Pour un champ lipschitzien en $\mathbf{x}$, l'application de flot exacte est une bijection (:numref:`sec_mdl-vector-fields-trajectories`), et l'échantillonneur recherché n'est autre que $\Phi_{1 \to 0}$.

<!--en:55ce71ad-->
Intégrer l'EDO le long de la trajectoire $\mathbf{x}_\tau$ passant par $\mathbf{x}_t$ exprime l'application de flot sous la forme d'un déplacement,

<!--en:3c363139-->
où $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ désigne la *vitesse moyenne* le long de la trajectoire entre les deux instants. La méthode d'Euler la remplace par la vitesse au point de départ, $\mathbf{u}_t(\mathbf{x}_t)$, au prix d'une erreur qui croît avec la taille du pas (:numref:`sec_mdl-euler-runge-kutta`). Sur un intervalle de longueur nulle, les deux coïncident, $\bar{\mathbf{u}}(\mathbf{x}, t, t) =
\mathbf{u}_t(\mathbf{x})$, de sorte qu'un réseau prédisant $\bar{\mathbf{u}}$ est un modèle de vitesse muni d'une entrée supplémentaire : l'instant d'arrivée.

<!--en:332f2d8a-->
Le cas le plus simple met en lumière ce que sait la vitesse moyenne et qu'ignore la vitesse instantanée. Supposons les données unidimensionnelles et gaussiennes, de moyenne $m$ et d'écart-type $\varsigma$. Alors $x_t$ est gaussienne de moyenne $(1 - t)\,
m$ et d'écart-type $k_t = \sqrt{(1 - t)^2 \varsigma^2 + t^2}$. En dimension un, les trajectoires ne peuvent se dépasser : le flot conserve donc le quantile de chaque point, lequel est fixé pour une gaussienne par la position centrée réduite $(x - (1 - t) m) / k_t$. L'application de flot est par conséquent affine :

<!--en:230810bd-->
Pour $m = 2$ et $\varsigma = 0.5$, le saut complet $\Phi_{1 \to 0}(x) = 2 +
0.5\, x$ envoie un bruit gaussien centré réduit sur la loi des données $\mathcal{N}(2, 0.5^2)$, avec pour vitesse moyenne $\bar{u}(x, 0, 1) = 0.5\, x - 2$. Or la vitesse au départ vaut $u_1(x) = x - 2$, et son pas d'Euler renvoie 2 pour tout $x$. La vitesse moyenne ne retranche que la moitié du bruit, car l'autre moitié de sa dispersion doit subsister pour former la dispersion des données.

<!--en:2feb08c7-->
Comment un réseau peut-il apprendre $\Phi$ alors que personne ne peut lui en fournir les valeurs ? Grâce à une identité que seule vérifie la véritable application de flot, convertie en fonction de perte. Il existe une identité pour chaque façon de faire varier les deux instants le long d'une trajectoire (:numref:`fig_diffusion-flow-map`). Soit $\mathbf{x}_\tau$ la trajectoire passant par $\mathbf{x}$ à l'instant $t$, et soient $s \leq r \leq t$.

<!--en:30435d4c-->
L'identité *compositionnelle* exprime que deux sauts successifs équivalent à un seul, $\Phi_{r \to s}(\Phi_{t \to r}(\mathbf{x})) = \Phi_{t \to s}(\mathbf{x})$. Une perte fondée sur elle ne requiert aucune dérivée, seulement l'évaluation du modèle en un instant intermédiaire, et sa cible est aussi précise que les sauts plus courts dont elle se compose. La distillation progressive :cite:`Salimans.Ho.2022` et les modèles à raccourcis :cite:`Frans.Hafner.Levine.ea.2025` s'appuient sur elle.

<!--en:c9cf5b9f-->
L'identité *lagrangienne* fixe le point de départ et déplace le point d'arrivée. L'image du point se déplace alors avec le champ, telle une particule matérielle, $\partial_s \Phi_{t \to s}(\mathbf{x}) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}))$. Une perte construite sur elle exige la vitesse au point d'atterrissage du saut. Or un exemple d'entraînement ne fournit sa vitesse conditionnelle qu'en son propre point $\mathbf{x}_t$ ; un enseignant doit donc fournir la vitesse au point d'arrivée, à moins que l'application de flot elle-même ne la fournisse (exercice :exref:`ex_few-step-lagrangian`).

<!--en:843e9b63-->
L'identité *eulérienne* fixe l'instant d'arrivée et fait glisser le point de départ le long de la trajectoire : tous les points d'une même trajectoire sont envoyés au même endroit,

<!--en:f41aab77-->
Une perte fondée sur cette identité ne requiert qu'un produit jacobienne-vecteur ainsi que la vitesse au point de départ – là où l'exemple d'entraînement en dispose d'une –, et sa cible ne fait intervenir qu'un seul couple d'instants, sans instant intermédiaire ni pas de discrétisation.

<!--en:e4d43372-->
Dans l'exemple gaussien, les trois identités se vérifient à la main : les rapports $k_s / k_t$ se composent par multiplication ; le point $\Phi_{t \to s}(x)$, suivi lorsque $s$ varie, conserve sa position centrée réduite et évolue donc comme un point transporté par le flot ; enfin, cette position centrée réduite demeure constante le long d'une trajectoire.

<!--en:e2ccd38d-->
![L'application de flot. À gauche : trajectoires de l'EDO de flot de probabilité pour un mélange unidimensionnel de deux gaussiennes, du bruit en $t = 1$ (en haut) vers les données en $t = 0$ (en bas) ; la corde reliant $(\mathbf{x}_t, t)$ à $(\mathbf{x}_s, s)$ représente un saut de l'application de flot. À droite, le long d'une trajectoire : deux sauts passant par $r$ équivalent à un seul (identité compositionnelle) ; départ fixé en $t$ et arrivée mobile (identité lagrangienne) ; arrivée fixée en $s$ et départ mobile (identité eulérienne).](../img/mdl-diffusion-flow-map.svg)

<!--en:2324de23-->
Jointe à la condition au bord en $s = t$, où l'application se réduit à l'identité et où sa dérivée par rapport à $s$ coïncide avec la vitesse, chacune de ces trois identités caractérise entièrement l'application de flot. Elles ne diffèrent que par ce que la perte doit évaluer. La composition est la plus simple ; l'identité eulérienne est la seule à ne nécessiter ni instant intermédiaire ni vitesse au point d'arrivée du saut, demandant en échange un produit jacobienne-vecteur. Les modèles de cohérence et MeanFlow exploitent tous deux l'identité eulérienne ; :citet:`Boffi.Albergo.VandenEijnden.2025` classent l'ensemble des méthodes en peu d'étapes selon l'identité qu'elles imposent.

<!--en:b6303e1c-->
### Modèles de cohérence

<!--en:0dd99107-->
La première méthode d'application de flot ne conservait que le saut jusqu'aux données. Un *modèle de cohérence* :cite:`Song.Dhariwal.Chen.ea.2023` est un réseau $f(\mathbf{x}, t)$ entraîné à prédire $\Phi_{t \to 0}(\mathbf{x})$ à tout instant. Sa condition d'entraînement impose que la sortie demeure invariante lorsque l'entrée glisse le long d'une trajectoire, $\frac{d}{dt} f(\mathbf{x}_t, t) = \mathbf{0}$ avec $f(\mathbf{x}, 0) = \mathbf{x}$, soit l'identité eulérienne de l':eqref:`eq_diffusion-eulerian` évaluée en $s = 0$.

<!--en:3eae2600-->
Dans la *distillation de cohérence*, Song et al. font effectuer à l'enseignant un pas d'EDO entre deux instants voisins d'une grille et exigent que les sorties de l'élève en ces deux points coïncident. La sortie à l'instant antérieur sert de cible ; elle est maintenue fixe et évaluée à l'aide d'une moyenne mobile des poids de l'élève. Lorsque la grille s'affine, la différence divisée par le pas tend vers la dérivée ci-dessus, utilisée directement par :citet:`Lu.Song.2025`. L'*entraînement de cohérence* se passe d'enseignant : il remplace la vitesse de l'enseignant par la vitesse $\boldsymbol\epsilon - \mathbf{x}_0$ du segment rectiligne propre à chaque exemple d'entraînement, c'est-à-dire la vitesse conditionnelle du flow matching.

<!--en:72593339-->
Une seule évaluation d'un modèle de cohérence produit un échantillon. Une seconde évaluation ne permet pas de sauter de $t = 1$ à $t = 0.5$, car le modèle ne connaît que l'extrémité finale des trajectoires. Il procède donc par *rebruitage* : l'échantillon est ramené en $t = 0.5$ à l'aide d'un nouveau tirage de bruit indépendant, $\mathbf{x}_{0.5} = 0.5\, \mathbf{x}_0 + 0.5\,
\boldsymbol\epsilon'$, puis renvoyé vers les données à partir d'une zone où les trajectoires s'incurvent moins. Une application de flot paramétrée par les deux instants n'a nul besoin de rebruitage : deux évaluations correspondent à deux sauts le long d'une même trajectoire, et l'échantillon final continue de ne dépendre que du bruit initial.

<!--en:5ed1008e-->
### Vitesse moyenne et identité de MeanFlow

<!--en:234bb6b8-->
Exprimer l'application de flot au moyen de la vitesse moyenne de l':eqref:`eq_diffusion-flow-map` transforme l'identité eulérienne en cible de régression. Multiplions la vitesse moyenne par la longueur de son intervalle – ce qui redonne l'intégrale de la vitesse – puis dérivons par rapport à $t$ le long de la trajectoire à $s$ fixé :

<!--en:e534d2e7-->
La règle de dérivation d'un produit appliquée au membre de gauche fournit l'*identité de MeanFlow* établie par :citet:`Geng.Deng.Bai.ea.2025`,

<!--en:6b4c4de3-->
La vitesse moyenne est égale à la vitesse au point de départ, corrigée par le taux de variation de cette moyenne lorsque le point de départ glisse le long de la trajectoire. En substituant l':eqref:`eq_diffusion-flow-map` dans l':eqref:`eq_diffusion-eulerian`, on vérifie que les deux identités sont équivalentes. La dérivée totale s'écrit $\partial_t \bar{\mathbf{u}} + (\nabla_{\mathbf{x}} \bar{\mathbf{u}})\,
\mathbf{u}_t$, soit le produit jacobienne-vecteur du réseau $(\mathbf{x}, t)
\mapsto \bar{\mathbf{u}}(\mathbf{x}, s, t)$ le long du vecteur tangent $(\mathbf{u}_t, 1)$, que la différenciation automatique en mode direct calcule simultanément avec la sortie pour un coût comparable à celui d'une passe arrière. Un pas d'entraînement coûte ainsi environ une passe arrière de plus qu'un pas d'un modèle de vitesse classique, plus une évaluation de l'enseignant lorsqu'il y en a un.

<!--en:1d0eabaf-->
Cette identité devient une fonction de perte en effectuant la régression du réseau sur son membre de droite, évalué à partir du réseau lui-même et maintenu figé. La vitesse marginale $\mathbf{u}_t$ n'est pas directement connue, mais deux substituts le sont. Un enseignant fournit son estimation $\hat{\mathbf{u}}$ de $\mathbf{u}_t(\mathbf{x}_t)$. En l'absence d'enseignant, la vitesse conditionnelle $\boldsymbol\epsilon - \mathbf{x}_0$ de l'exemple d'entraînement en tient lieu, pour la raison même qui assure la validité du flow matching. La cible dépend en effet de manière affine de la vitesse, tant directement qu'à travers le vecteur tangent du produit jacobienne-vecteur. Moyennée sur tous les exemples susceptibles d'avoir engendré $\mathbf{x}_t$, elle coïncide donc avec la cible où $\mathbf{u}_t(\mathbf{x}_t)$ remplace la vitesse conditionnelle, et l'erreur quadratique admet précisément cette espérance conditionnelle pour minimiseur. En notant $\mathbf{u}_{\textrm{ref}}$ la vitesse retenue, appelée *vitesse de référence*, la perte en un point d'entraînement s'écrit

<!--en:7879cfa7-->
où $\mathrm{sg}$, l'*arrêt de gradient* (stop-gradient), signale une quantité traitée comme constante lors de la dérivation de la perte. Cet opérateur est indispensable à la validité de l'argument de moyennage qui précède, lequel ne vaut que si les paramètres du réseau n'interviennent dans la perte qu'à travers la prédiction. Si l'on dérivait à travers la cible, le réseau pourrait abaisser la perte en déformant la matrice jacobienne présente dans la cible – ce qui modifie la dispersion de la cible d'un exemple à l'autre – au lieu de satisfaire l'identité (exercice :exref:`ex_few-step-stop-gradient`). De toutes les étapes du raisonnement, c'est celle qu'une réimplémentation omet le plus facilement, puisque les deux versions du code ne diffèrent que par un unique appel d'arrêt de gradient.

<!--en:80bf9430-->
L'appel correspondant est `.detach()`.

<!--en:d31efb89-->
L'appel correspondant est `jax.lax.stop_gradient`.

<!--en:15b4f873-->
Cette perte laisse deux choix ouverts : l'origine de $\mathbf{u}_{\textrm{ref}}$, et le fait que l'instant d'arrivée $s$ soit libre ou fixé à zéro. Les principales méthodes se répartissent selon les quatre combinaisons correspondantes, même si certaines imposent l'identité autrement que par cette perte précise et que chacune y apporte ses propres raffinements détaillés dans la :numref:`sec_diffusion-further-reading`.

<!--en:ea0749c3-->
| vitesse $\mathbf{u}_{\textrm{ref}}$ | un seul instant, $s = 0$ | deux instants, $s \leq t$ |

<!--en:f75485aa-->
| $\hat{\mathbf{u}}$ d'un enseignant | distillation de cohérence | distillation d'application de flot :cite:`Kim.Lai.Liao.ea.2024` |

<!--en:5773ffa6-->
| $\boldsymbol\epsilon - \mathbf{x}_0$ de l'exemple | entraînement de cohérence | MeanFlow |

<!--en:438ccfea-->
En $s = 0$, l':eqref:`eq_diffusion-flow-map` s'écrit $f(\mathbf{x}, t) =
\mathbf{x} - t\, \bar{\mathbf{u}}(\mathbf{x}, 0, t)$, de sorte que la case supérieure gauche correspond à la distillation de cohérence sous la forme en temps continu proposée par :citet:`Lu.Song.2025`. `flow_map_error` implémente l':eqref:`eq_diffusion-flow-map-loss` par exemple sur le chemin linéaire pour les quatre variantes : le réseau `u` calcule $\bar{\mathbf{u}}$, `teacher=None` sélectionne la vitesse conditionnelle, et la fonction appelante tire les instants puis calcule la moyenne.

<!--en:e9216092-->
La dérivée par rapport à $t$ traverse les caractéristiques temporelles du réseau, raison pour laquelle les applications de flot emploient des fréquences plus lentes que dans le reste du chapitre. Une caractéristique $\sin(\omega t)$ ayant pour dérivée $\omega \cos(\omega t)$, chacune entre dans la cible multipliée par sa pulsation. Tandis que les autres réseaux observent $t$ à des fréquences allant jusqu'à 64 (:numref:`sec_diffusion-denoising`), les applications de flot passent `time_freqs=slow`, soit des fréquences comprises entre $10^{-4}$ et un, définies dans le code ci-dessous sous le nom `slow`. De hautes fréquences introduisent de grands facteurs multiplicatifs dans la dérivée (un code plongeant $1000\, t$ la multiplie jusqu'à mille), une source d'instabilité signalée par :citet:`Lu.Song.2025` pour les modèles de cohérence.

<!--en:e394de6f-->
Une application de flot transporte $\mathbf{x}_t$ en $\mathbf{x}_s$ d'un seul saut, $\mathbf{x}_s = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s,
t)$ ; un échantillonneur en peu d'étapes découpe donc $[0, 1]$ en intervalles égaux et franchit chacun d'un saut.

<!--en:4436e780-->
En remplaçant $\bar{\mathbf{u}}$ par la vitesse instantanée $\mathbf{u}_t$, cette même fonction exécute la méthode d'Euler, si bien qu'un unique échantillonneur sert à la fois pour l'enseignant et pour l'élève. Les sauts ne s'effectuent toutefois que dans un seul sens : toutes les pertes de cette section tirent $s \leq t$, de sorte qu'inverser un échantillon – comme la :numref:`sec_diffusion-samplers` a inversé l'EDO – exigerait d'entraîner également l'application dans le sens opposé.

<!--en:3bac0a19-->
Pour l'expérience sur les images menée à la fin de la sous-section suivante, l'élève démarre comme une copie du U-Net de l'enseignant. L'écart temporel $t - s$ y entre par son propre plongement temporel suivi d'une transformation linéaire initialisée à zéro et ajoutée au plongement du U-Net, de sorte qu'à l'initialisation $\bar{\mathbf{u}}(\mathbf{x}, s, t)
= \hat{\mathbf{u}}(\mathbf{x}, t)$, la vitesse de l'enseignant.

<!--en:21765bae-->
## Entraînement d'applications de flot

<!--en:6dd0082b-->
### Le mélange à trois modes

<!--en:a5a2604c-->
Cette perte fonctionne-t-elle en pratique, et l'origine de la vitesse de référence a-t-elle une incidence ? Le mélange permet de répondre à ces deux questions, car son champ exact nous indique ce qu'affiche un échantillonneur parfait. L'enseignant est un modèle de vitesse entraîné comme dans la :numref:`sec_diffusion-gaussian-paths` : un `TimeMLP` faisant passer le point et les caractéristiques sinusoïdales de $t$ à travers des couches de largeur 256, entraîné ici pendant 20 000 pas.

<!--en:f26a1270-->
Trois modèles élèves occupent trois cases du :numref:`tab_diffusion-flow-map-methods`. Tous sont des `TimeMLP` recevant l'instant de départ $t$ et la durée $t - s$, entraînés comme l'enseignant à six reprises chacun (graines 2 à 7), afin de distinguer une propriété intrinsèque d'une méthode d'un aléa lié à une exécution isolée. L'élève de cohérence tire $t$ uniformément, fixe $s = 0$ et utilise la vitesse de l'enseignant. L'élève de distillation d'application de flot tire deux instants uniformes, retient le plus petit comme $s$ et utilise lui aussi la vitesse de l'enseignant ; l'élève MeanFlow tire ses instants de la même manière mais n'utilise aucun enseignant. La quatrième case, l'entraînement de cohérence, n'a pas besoin d'un élève dédié : chacun de ses deux ingrédients – un seul instant et la vitesse de l'exemple – est déjà testé séparément par l'un des autres élèves.

<!--en:b55f9ce4-->
À quelles valeurs de perte faut-il s'attendre ? La cible d'un élève distillé est une fonction déterministe du point et des instants, si bien que sa perte peut tendre vers zéro. La cible de MeanFlow fait en revanche intervenir deux fois la vitesse propre de chaque exemple, une fois comme $\mathbf{u}_{\textrm{ref}}$ et une fois comme direction du vecteur tangent ; sa perte ne peut donc descendre sous la variance conditionnelle de cette cible entre exemples distincts partageant le même point et les mêmes instants.

<!--en:02d839cd-->
Les élèves distillés terminent près de zéro, autour de 0,03 pour l'élève à deux instants et entre 0,06 et 0,08 pour l'élève de cohérence. MeanFlow termine entre 76 et 85 sur ses six exécutions, soit environ mille fois la perte de l'élève de cohérence. L'essentiel de cette valeur correspond vraisemblablement au plancher irréductible lié au désaccord entre exemples qu'aucun réseau ne peut supprimer ; la cellule ne mesurant pas ce plancher, ce chiffre renseigne peu sur la qualité de l'élève. Les entraînements de MeanFlow se jugent à leurs échantillons, non à leur perte.

<!--en:7e0e784e-->
Tous les modèles partent à présent des 20 000 points de l'expérience d'Euler : l'enseignant avec cinquante pas d'Euler, l'élève de cohérence avec un saut ou deux accompagnés d'un rebruitage en $t = 0.5$, et les élèves à deux instants avec un, deux ou quatre sauts. Un tirage direct issu du mélange montre ce qu'afficherait un échantillonneur parfait. Chaque ligne du tableau indique d'abord le plus grand écart sur les trois poids pour chaque exécution – six valeurs pour un élève dans l'ordre de ses graines, une seule pour les données et pour l'enseignant. Elle donne ensuite, sous forme d'intervalle sur les exécutions, la proportion de points aberrants (situés à plus de trois écarts-types du centre de chaque mode) ainsi que la dispersion intra-mode, mesurée par la distance quadratique moyenne des échantillons non aberrants au centre de leur mode (:numref:`sec_diffusion-denoising`).

<!--en:14aa570c-->
Dès la première évaluation, chaque exécution de chaque élève répartit ses échantillons sur les trois modes avec des poids à moins de 0,007 de 0,5/0,3/0,2. Un tirage réel de 20 000 points s'en écartant de 0,004 à 0,005 : un seul saut restitue donc les poids à la précision du bruit d'échantillonnage près, et l'élève distillé à deux instants maintient cette précision à deux et quatre sauts. Le tirage réel produit environ 1 % de points aberrants – la queue de chaque gaussienne au-delà de trois écarts-types – et l'enseignant à cinquante pas environ 1,5 %. Les deux élèves distillés présentent environ 2 % de points aberrants après une seule évaluation tout en préservant la dispersion des données, de 0,45 à 0,46 contre 0,47. Une deuxième évaluation ramène leur taux de points aberrants au niveau de l'enseignant ou en dessous, qu'elle procède par rebruitage (1,2 % à 1,5 %) ou par un second saut déterministe (1,0 % à 1,1 %). Sur le mélange, le rebruitage n'entraîne aucun coût décelable par ces chiffres ; ce que préserve le second saut déterministe, c'est l'appariement bijectif de chaque échantillon avec son bruit initial. MeanFlow laisse environ 4 % de points aberrants après un saut, et son graphique révèle un second défaut : les modes sont trop resserrés, avec une dispersion de 0,31 à 0,34 après un saut et de 0,35 à 0,40 après deux et quatre sauts. C'est également pour cette raison que ses quatre sauts ne produisent pas plus de points aberrants que les données elles-mêmes.

<!--en:74d1d19f-->
Les six exécutions montrent aussi où une expérience unique induirait en erreur. Les poids de l'élève distillé restent à moins de 0,006 à deux et quatre sauts lors de chaque exécution. Ceux de MeanFlow n'ont pas cette régularité : après quatre sauts, une ou deux exécutions sur six s'écartent de 0,013 à 0,023 – soit deux à six fois l'écart d'un tirage réel –, tandis que les autres demeurent sous 0,010. Les poids de MeanFlow après plusieurs sauts dépendent donc de l'exécution d'entraînement, si bien qu'un seul essai ne suffit pas à les caractériser, contrairement à ceux de l'élève distillé.

<!--en:46f9bd89-->
Dans cet onglet, l'exécution qui dérive est celle de la graine 6, cinquième colonne du tableau, avec un écart de 0,023 après quatre sauts.

<!--en:3d45b42b-->
Dans cet onglet, les exécutions qui dérivent sont celles des graines 3 et 6, deuxième et cinquième colonnes du tableau, avec des écarts de 0,020 et 0,013 après quatre sauts. L'exécution de la graine 3 présente déjà un écart de 0,012 après deux sauts.

<!--en:5873a2dc-->
La comparaison circonscrit l'origine de ce défaut. Les deux élèves à deux instants partagent la même architecture, les mêmes couples d'instants et le même nombre de mises à jour, et ne diffèrent que par la vitesse injectée dans la cible. Or leurs dispersions ne se chevauchent jamais : chaque exécution distillée surpasse chaque exécution de MeanFlow de plus de 0,1 après un saut et d'au moins 0,06 après deux et quatre sauts, alors que l'étendue des six exécutions d'un même élève ne dépasse pas 0,013 (distillé) et environ 0,04 (MeanFlow). Dans cette expérience, la contraction des modes résulte donc bien de l'entraînement sur les vitesses conditionnelles des exemples. Les exécutions n'expliquent pas directement pourquoi une cible bruitée aboutit à une application trop contractée plutôt que trop dispersée. Un élève n'ayant appris qu'une partie du terme correctif de l':eqref:`eq_diffusion-meanflow` se comporte partiellement comme un pas d'Euler, et les grands pas d'Euler contractent précisément les modes de cette manière (:numref:`sec_diffusion-samplers`), mais il s'agit là d'une interprétation plausible et non d'un théorème. Sur le mélange, disposer d'un enseignant vaut la peine : s'entraîner à partir des seules données économise l'entraînement de l'enseignant, mais impose à l'élève de moyenner une cible beaucoup plus bruitée.

<!--en:e44c6205-->
### Fashion-MNIST

<!--en:5a8b5886-->
L'enseignant pour les images est un U-Net de vitesse non conditionnel, `UNet(ch=64)`, comptant environ 1,2 million de paramètres et entraîné pendant 10 000 mises à jour avec les caractéristiques temporelles lentes, puisque l'élève est initialisé comme sa copie. `train_regression` renvoie une moyenne mobile des poids aux côtés du réseau entraîné, et c'est ce réseau moyenné qui joue le rôle d'enseignant.

<!--en:fd0aba3f-->
Nous évaluons 1000 échantillons au moyen de la distance de Fréchet (FD) de la :numref:`sec_diffusion-images` face à 1000 images de test : la distance entre deux gaussiennes ajustées aux caractéristiques extraites des deux ensembles par un classifieur Fashion-MNIST. Elle se lit par rapport au plancher mesuré entre deux sous-ensembles disjoints de 1000 images de test.

<!--en:caed21cb-->
L'élève est `UNetFlowMap`, défini plus haut à partir d'une copie de l'enseignant et entraîné avec la vitesse de l'enseignant en laissant les deux instants libres. La moitié des couples vérifient $s = t$, où la cible coïncide avec la vitesse instantanée de l'enseignant : l'élève démarrant comme l'enseignant, ces couples lui évitent d'oublier le champ de vitesse pendant qu'il apprend à effectuer de longs sauts. L'autre moitié tire $s < t$ comme sur le mélange. Partant de poids déjà entraînés, l'élève apprend au taux de $2 \cdot 10^{-4}$ pendant 5000 mises à jour sur des lots de 128 images, soit la moitié des 10 000 mises à jour de l'enseignant. Nous entraînons deux élèves issus du même enseignant, avec les graines 2 et 3, afin d'apprécier la part de variabilité propre à l'entraînement.

<!--en:07c8f955-->
À partir des mêmes 1000 images de bruit, l'enseignant effectue de 1 à 50 pas d'Euler tandis que chaque élève effectue 1, 2 ou 4 sauts, et nous traçons la FD en fonction du nombre d'évaluations du réseau. L'unique pas de l'enseignant devant atterrir sur l'image moyenne – équivalent en espace pixel de l'échec observé sur le mélange –, sa FD devrait y dépasser de très loin tous les autres points.

<!--en:f9f09d61-->
La FD de l'enseignant chute d'environ 145 à 170 en un pas d'Euler et environ 80 en deux pas, à environ 7 en dix pas et environ 2,6 en cinquante pas, face à un plancher d'environ 0,8. À faible budget, les élèves se situent bien en dessous de cette courbe : un seul saut obtient 11 à 12, soit quatre à cinq fois la FD de l'enseignant à cinquante pas ; deux sauts valent près du double de celle-ci, et quatre sauts 1,4 à 1,5 fois, valeur proche de celle qu'atteint l'enseignant en vingt pas. Lu horizontalement sur le graphique, le score de deux sauts d'un élève se situe entre dix et vingt pas d'Euler de l'enseignant, et celui d'un seul saut entre quatre et dix pas. Les deux élèves s'accordent à moins d'un dixième de leur FD à chaque budget, de sorte que ces conclusions valent indifféremment pour l'un ou l'autre.

<!--en:265c9156-->
Un élève distillé pouvant au mieux reproduire l'EDO de son enseignant, sa limite asymptotique est la FD de l'EDO exacte de l'enseignant – que cinquante pas d'Euler approchent par valeurs supérieures – et non le plancher des données réelles. Nos exécutions ne disent pas quelle part de l'écart résiduel relève de la durée d'entraînement. Chaque élève a vu 640 000 images ; les modèles élèves publiés dans la littérature sont entraînés sur bien davantage d'exemples et s'approchent beaucoup plus de leur enseignant dès le premier pas :cite:`Song.Dhariwal.Chen.ea.2023,Lu.Song.2025`.

<!--en:448f60f6-->
Les lignes de la figure ci-dessous sont générées à partir des huit mêmes images de bruit : l'enseignant avec cinquante puis deux pas d'Euler, suivi de l'élève de la graine 2 avec un puis deux sauts.

<!--en:cef5a803-->
Les lignes se correspondent colonne par colonne. Deux pas d'Euler de l'enseignant dessinent des moyennes grisâtres de vêtements – traduction en pixels de l'échec sur le mélange – qui, dans certaines colonnes, n'appartiennent même pas à la catégorie de vêtement produite en cinquante pas. À partir du même bruit, l'élève dessine dès la première évaluation le vêtement même de l'enseignant dans presque toutes les colonnes. Ce qu'un saut unique perd relève des détails : motifs et rayures s'estompent, un contour devient par endroits irrégulier et quelques taches apparaissent. Un second saut rapproche la plupart des colonnes du résultat obtenu en cinquante pas par l'enseignant.

<!--en:b01123f9-->
## Appariement de distributions

<!--en:b53f5081-->
Une application de flot reste limitée par les trajectoires dont elle apprend : un élève distillé par l'EDO de son enseignant, et un élève entraîné à partir des seules données par la fidélité avec laquelle il estime le champ exact – ce qui, sur le mélange, s'est traduit par une dispersion trop étroite.

<!--en:744ba2b7-->
L'autre voie consiste à entraîner un générateur en un seul pas $g_{\boldsymbol\theta}(\mathbf{z})$ afin d'apparier une distribution plutôt qu'une trajectoire. Ajusté par erreur quadratique sur les échantillons d'un enseignant, un tel générateur produit des moyennes floues : un réseau incapable de reproduire en une seule passe le long calcul itératif de l'enseignant traite plusieurs vecteurs de bruit comme semblables, et l'erreur quadratique récompense la moyenne de leurs images (:numref:`sec_gan_beyond`). Cette section présentait également deux remèdes : un critique confronté à des images réelles :cite:`Sauer.Lorenz.Blattmann.ea.2023`, et la distillation par appariement de distributions :cite:`Yin.Gharbi.Zhang.ea.2024`, qui ne requiert aucun critique. Cette dernière rebruite les échantillons du générateur selon $\mathbf{x}_t = (1 - t)\,
g_{\boldsymbol\theta}(\mathbf{z}) + t\, \boldsymbol\epsilon$, puis abaisse la divergence de Kullback-Leibler entre leur loi $q_{\boldsymbol\theta, t}$ et celle des données bruitées $p_t$. Son gradient s'écrit

<!--en:75b29f79-->
Ce gradient est la différence entre le score de l'élève et celui de l'enseignant, de sorte qu'un pas de descente déplace chaque échantillon bruité vers les régions où les données concentrent davantage de masse que n'y en place l'élève. L'enseignant fournit $\nabla \log p_t$, puisque sur le chemin linéaire le score est une fonction affine de la vitesse (:numref:`sec_diffusion-gaussian-paths`), tandis qu'un second modèle de diffusion, entraîné conjointement sur les propres échantillons de l'élève, fournit $\nabla \log q_{\boldsymbol\theta, t}$ (:numref:`fig_diffusion-dmd`). Un tel élève est borné par la distribution de son enseignant plutôt que par ses trajectoires ; seule une perte incorporant directement des images réelles – un critique, comme en distillation antagoniste ou adjoint à l'appariement de distributions :cite:`Yin.Gharbi.Park.ea.2024` – permet à un élève de surpasser son enseignant (:numref:`sec_gan-further-reading`). Aucune de ces deux variantes n'étant entraînée le long des trajectoires de l'EDO, l'échantillon produit par le générateur pour un vecteur de bruit donné n'a aucune raison de coïncider avec celui de l'enseignant, et l'inversion comme l'édition d'images via l'EDO cessent de s'appliquer.

<!--en:7248aa96-->
![Distillation par appariement de distributions. L'élève transforme un bruit $\mathbf{z}$ en échantillon en un seul pas, puis cet échantillon est bruité jusqu'à un instant $t$. L'enseignant figé fournit le score $\nabla \log p_t$ des données bruitées en $\mathbf{x}_t$. Un second modèle de diffusion, entraîné en parallèle sur les échantillons de l'élève (en orange), fournit le score $\nabla \log q_{\boldsymbol\theta, t}$ des échantillons bruités. La différence entre ces deux scores forme le gradient transmis à l'élève (en rouge).](../img/mdl-diffusion-dmd.svg)

<!--en:8995d7f6-->
Le choix de la méthode découle du budget d'inférence. À cinquante évaluations, un enseignant couplé à un bon solveur n'a nul besoin d'un second entraînement. Lorsque la latence prime, il convient de distiller à partir de l'enseignant une application de flot à deux instants : sur Fashion-MNIST, deux de ses sauts se sont hissés entre dix et vingt pas d'Euler de l'enseignant. En l'absence d'enseignant, MeanFlow entraîne une application de flot à partir des seules données, mais sur le mélange, avec la simple erreur quadratique utilisée ici, il a produit des modes trop resserrés ; la recette publiée repondère la perte (exercice :exref:`ex_few-step-stop-gradient`). L'appariement de distributions, avec ou sans critique, atteint lui aussi un seul pas, mais renonce à l'application bijective du bruit vers l'échantillon qu'exigent l'inversion et l'édition.

<!--en:467d7b29-->
Ces deux voies partent d'un même objet : un chemin continu le long duquel une vitesse ou un score est défini. Ni l'un ni l'autre n'existe lorsque $\mathbf{x}$ est une séquence de jetons discrets, objet de la :numref:`sec_diffusion-discrete`.

<!--en:30ac03ff-->
## Résumé

<!--en:da278d8b-->
Un unique pas d'Euler de l'EDO de flot de probabilité entre $t = 1$ et $t = 0$ écrase tout point de départ sur la moyenne des données $\mathbb{E}[\mathbf{x}_0]$ parce qu'il suit la tangente initiale d'une trajectoire incurvée. Une application de flot $\Phi_{t \to s}(\mathbf{x}_t) = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ prédit au contraire le déplacement intégré le long de la trajectoire de l'EDO par l'intermédiaire de la vitesse moyenne $\bar{\mathbf{u}}$, et la dérivation par rapport à $t$ conduit à l'identité eulérienne ou de MeanFlow $\bar{\mathbf{u}} = \mathbf{u}_t - (t - s)\, \frac{d}{dt}\bar{\mathbf{u}}$, qui s'entraîne au moyen d'un unique produit jacobienne-vecteur en mode direct et d'une cible munie d'un arrêt de gradient. Croiser le choix de la vitesse de référence $\mathbf{u}_{\textrm{ref}}$ (un enseignant préentraîné $\hat{\mathbf{u}}$ face à la vitesse conditionnelle $\boldsymbol\epsilon - \mathbf{x}_0$) avec le domaine temporel ($s = 0$ face à $s \le t$) unifie la distillation de cohérence, l'entraînement de cohérence, la distillation d'application de flot et MeanFlow. Sur le mélange à trois modes et sur Fashion-MNIST, la distillation d'application de flot à partir d'un enseignant préserve la dispersion intra-mode et égale 10 à 20 pas d'Euler de l'enseignant en 2 à 4 sauts de l'élève, tandis que MeanFlow sans enseignant, entraîné par simple erreur quadratique sur les vitesses bruitées par exemple, contracte les modes du mélange.

<!--en:2294243a-->
## Exercices

<!--en:3e4abab7-->
1. **Un et deux pas d'Euler.**
    1. Un unique pas de l'échantillonneur déterministe allant du bruit pur jusqu'à $t = 0$ renvoie $\mathbb{E}[\mathbf{x}_0]$ quel que soit le point de départ et quel que soit le chemin (:numref:`sec_diffusion-integration`). En va-t-il de même pour un pas d'Euler effectué en variable $t$, $\mathbf{x} - \mathbf{u}_1(\mathbf{x})$, sur le chemin cosinus $\alpha_t = \cos\frac{\pi t}{2}$, $\sigma_t = \sin\frac{\pi t}{2}$ ? Que renvoie ce pas, et pourquoi un pas d'Euler en $t$ dépend-il du chemin alors qu'un pas en $\bar\sigma$ n'en dépend pas ?
    1. Supposons que les données soient constituées des deux points $\pm a$ en dimension un, équiprobables, sur le chemin linéaire. Montrez que $\mathbb{E}[x_0 \mid x_t = x] = a \tanh\big(a (1 - t) x / t^2\big)$ et que deux pas d'Euler de longueur $\tfrac12$ envoient un point de départ $x$ sur $a \tanh(a x)$. La :numref:`subsec_mdl-fm-two-point` présente le flot exact associé à cet exemple.
    1. Pour $a = 2$, quelle fraction des échantillons obtenus en deux pas se situe à moins de $0.1$ d'un point de données ? Où l'application de flot exacte $\Phi_{1 \to 0}$ envoie-t-elle $x$ ?
   :exlabel:`ex_few-step-one-step-mean`

<!--en:e8965bb6-->
1. [code] **Reflow sur le mélange.** ● Reflow :cite:`Liu.Gong.Liu.2022` réentraîne un modèle de vitesse sur des paires formées d'un vecteur de bruit et de l'échantillon que le modèle courant produit à partir de lui.
    1. Tirez 20 000 vecteurs de bruit, intégrez l'enseignant de cette section à l'aide de cinquante pas d'Euler, puis entraînez un nouveau `TimeMLP` sur ces paires avec la perte de vitesse et les réglages de l'enseignant.
    1. Indiquez les poids des modes et le taux de points aberrants du nouveau modèle à 1, 2, 4 et 10 pas d'Euler, ainsi que l'écart moyen de ses trajectoires à cinquante pas par rapport à leurs cordes, en regard des mêmes grandeurs pour l'enseignant.
    1. Lesquelles des erreurs de l'enseignant Reflow élimine-t-il, desquelles hérite-t-il et lesquelles ajoute-t-il ? Quel serait l'effet d'une seconde passe de Reflow sur chacune d'elles ?
   :exlabel:`ex_few-step-reflow`

<!--en:c31bae40-->
1. **La perte lagrangienne.** ● :citet:`Boffi.Albergo.VandenEijnden.2025` entraînent des applications de flot à l'aide de l'identité lagrangienne.
    1. Substituez l':eqref:`eq_diffusion-flow-map` dans $\partial_s
       \Phi_{t \to s}(\mathbf{x}) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}))$ et établissez une identité vérifiée par $\bar{\mathbf{u}}$ faisant intervenir la vitesse au point d'arrivée du saut.
    1. Pourquoi la vitesse conditionnelle $\boldsymbol\epsilon - \mathbf{x}_0$ ne peut-elle pas être utilisée dans cette identité, rendant nécessaire un modèle de vitesse ? Montrez que la propre vitesse instantanée de l'application de flot $\bar{\mathbf{u}}(\cdot, s, s)$ peut en tenir lieu, de sorte qu'un unique réseau s'entraîne de lui-même.
    1. [code] Entraînez un tel élève sur le mélange et comparez-le à l'élève MeanFlow tant en taux de points aberrants qu'en coût de calcul par pas d'entraînement.
   :exlabel:`ex_few-step-lagrangian`

<!--en:48baa9c3-->
1. [code] **L'arrêt de gradient et la pondération.** Deux détails de l':eqref:`eq_diffusion-flow-map-loss` déterminent son minimiseur.
    1. Copiez `flow_map_error` dans une cellule et supprimez l'arrêt de gradient appliqué à la cible. Entraînez l'élève MeanFlow sur le mélange avec cette perte modifiée et indiquez ses poids en un pas, son taux de points aberrants et sa dispersion. Écrivez explicitement le gradient de la perte lorsque la cible est dérivée, et identifiez le terme supprimé par l'arrêt de gradient. Que peut modifier le réseau pour abaisser cette perte sans satisfaire l':eqref:`eq_diffusion-meanflow` ?
    1. Song et al. évaluent plutôt la cible à l'aide d'une moyenne mobile des poids de l'élève. Implémentez cette variante avec `d2l.EMA` et comparez les résultats.
    1. La recette ImageNet de MeanFlow :cite:`Geng.Deng.Bai.ea.2025` divise l'erreur quadratique $e$ de chaque exemple par $e + c$ maintenu figé, avec une petite constante $c$, de sorte que le gradient coïncide avec celui de $\log(e + c)$. L'erreur quadratique est minimisée par l'espérance conditionnelle de la cible ; au voisinage de quelle grandeur la perte repondérée place-t-elle son minimiseur ? En l'absence d'enseignant, les cibles associées à un point bruité du mélange se répartissent entre les trois modes : prévoyez les poids des modes des échantillons en un saut, puis entraînez l'élève MeanFlow avec cette pondération et $c = 10^{-3}$ pour vérifier votre prédiction.
    1. Sur une image $28 \times 28$, $e$ additionne 784 erreurs quadratiques. Expliquez pourquoi elle varie alors beaucoup moins d'un exemple à l'autre pour un même couple $(s, t)$ qu'en dimension deux, de sorte que le poids agit principalement comme une pondération selon les instants. Que vous apprend l'expérience sur le mélange à propos de la recette appliquée aux images, et que ne vous apprend-elle pas ?
   :exlabel:`ex_few-step-stop-gradient`

<!--en:57410adb-->
1. [code] **Un élève guidé.** ● Le guidage sans classifieur, tel qu'étudié dans la :numref:`subsec_diffusion-images-guided`, évalue le réseau deux fois par pas. :citet:`Meng.Rombach.Gao.ea.2023` distillent la vitesse guidée dans un unique réseau, divisant déjà par deux le coût de chaque pas avant même toute réduction du nombre de pas. Entraînez le U-Net conditionné par la classe de la :numref:`sec_diffusion-images` avec `time_freqs=slow`, comme l'a été l'enseignant d'images de cette section, puis distillez-le dans un élève à deux instants dont la vitesse de référence $\mathbf{u}_{\textrm{ref}}$ est la vitesse guidée $\tilde{\mathbf{u}}$, soit `d2l.cfg(teacher, c, 2.0)`, pour des étiquettes aléatoires $c$ transmises en entrée à l'élève.
    1. Comparez la FD ainsi que le taux d'accord entre la classe prédite et la classe demandée pour l'enseignant à cinquante pas d'Euler guidés et pour l'élève à un, deux et quatre sauts.
    1. Combien d'évaluations du réseau coûte chaque échantillon dans chacun des cas ?
    1. Meng et al. fournissent également à l'élève l'échelle de guidage en entrée. Comment tireriez-vous ces échelles au cours de l'entraînement, et qu'offre alors un tel élève qu'un élève distillé à valeur fixe $\gamma = 2$ ne permet pas ?
   :exlabel:`ex_few-step-guided-student`

<!--en:8b826e5b-->
1. **Apparier des distributions bruitées.** ● La distillation par appariement de distributions :cite:`Yin.Gharbi.Zhang.ea.2024` entraîne un générateur en un pas $\mathbf{x} = g_{\boldsymbol\theta}(\mathbf{z})$ suivant le gradient de l':eqref:`eq_diffusion-dmd-gradient`, où $q_{\boldsymbol\theta, t}$ désigne la loi des échantillons bruités $\mathbf{x}_t$.
    1. Établissez l':eqref:`eq_diffusion-dmd-gradient`. Pourquoi le terme issu de la dépendance directe de $q_{\boldsymbol\theta, t}$ elle-même par rapport à $\boldsymbol\theta$ s'annule-t-il ?
    1. En dimension un, prenez un générateur de la forme $m + b z$ avec $b > 0$ et des données suivant $\mathcal{N}(\mu, v)$. Exprimez explicitement $D_{\textrm{KL}}(q_t \,\|\, p_t)$ sur le chemin linéaire, et montrez que $m = \mu$, $b^2 = v$ en est l'unique minimiseur pour tout $t < 1$.
    1. Supposons que les données suivent $\tfrac12 \mathcal{N}(-2, 0.25) + \tfrac12 \mathcal{N}(2, 0.25)$. Évaluez $D_{\textrm{KL}}(q_t \,\|\, p_t)$ par quadrature numérique sur une grille de couples $(m, b)$ pour $t \in \{0.1, 0.3, 0.5, 0.9\}$, et localisez le minimiseur à chaque instant $t$. Pourquoi le minimum est-il proche de $\log 2$ lorsque $t$ est petit ? Reliez ce constat à l'omission de modes dans les GAN (:numref:`subsec_gan_mode_dropping`) ainsi qu'à la fusion des modes sous l'effet du bruit (exercice :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` de la :numref:`sec_mdl-fokker-planck-probability-flow`). Qu'apporte une pondération privilégiant les grandes valeurs de $t$ pour un générateur gaussien, et que ne pourra jamais lui apporter aucune pondération ?
   :exlabel:`ex_few-step-matching-noised`

<!--en:5903b8ca-->
[Discussions](https://d2l.discourse.group/t/36893)

<!--en:27c0d252-->
Génération en peu d'étapes : applications de flot, cohérence et distillation<br>**trajectoires d'EDO incurvées · Rectified Flow et Reflow · applications de flot et vitesse moyenne · identité de MeanFlow · modèles de cohérence · DMD**

<!--en:e9910006-->
::: {.slide title="Pourquoi un modèle de diffusion standard ne peut-il pas générer en un seul pas ?"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:2feb9d48-->
- **Vitesse $\neq$ déplacement :** un réseau de vitesse $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t)$ prédit la tangente instantanée $d\mathbf{x}_t/dt$ à l'instant $t$, et non la corde menant à $t = 0$.

<!--en:37249119-->
- **La courbure des trajectoires provoque un dépassement tangentiel :** même avec le champ exact $\mathbf{u}_t$, un saut d'Euler en 1 pas depuis $t = 1$ suit $\mathbf{u}_1(\mathbf{x}_1) = \mathbf{x}_1 - \mathbb{E}[\mathbf{x}_0]$ et écrase tous les échantillons sur la moyenne globale $\mathbb{E}[\mathbf{x}_0]$.

<!--en:831c010a-->
- **Deux voies vers 1 à 4 pas :** redresser ou intégrer les trajectoires par **Reflow / applications de flot**, ou apparier directement les densités par **DMD / ADD**.

<!--en:974c824b-->
::: {.slide title="Quantifier l'échec d'Euler en peu d'étapes sur le champ exact"}

<!--en:9da8fb83-->
[1, 2, 4 et 10 pas d'Euler sur le mélange 2D]{.kicker}

<!--en:89bd23a5-->
Exécuter la méthode d'Euler sur le champ de vitesse exact du mélange `mix.velocity` à partir de $20{,}000$ départs gaussiens établit la référence que les générateurs en peu d'étapes doivent surpasser :

<!--en:bf5a1771-->
- **1 pas d'Euler :** écrase $100\%$ des départs sur $(-0.5, -0.7)$ dans la vallée vide entre les modes (`weights` $[1, 0, 0]$, $100\%$ de points aberrants).

<!--en:ebe49c62-->
- **2 pas d'Euler :** sépare trois amas, mais laisse **$\approx 25\%$ de points aberrants** et fausse fortement les poids des modes à **$[0.64, 0.22, 0.14]$** (contre $[0.50, 0.30, 0.20]$), car le premier demi-pas attire tous les points vers $(-0.5, -0.7)$, au plus près du mode 1.

<!--en:d60f8ae8-->
- **4 contre 10 pas d'Euler :** les points aberrants restent à $\approx 6.5\%$ en $4$ pas avant de descendre à $\approx 2\%$ en $10$ pas ($\approx 1\%$ dans les vraies données).

<!--en:44fb27e0-->
::: {.slide title="Rectified Flow et Reflow : redresser les trajectoires"}

<!--en:76f3c8c6-->
[Réapparier le bruit et les données le long des cordes de l'EDO]{.kicker}

<!--en:628e3c59-->
- **Pourquoi des cordes indépendantes incurvent l'EDO :** des segments tirés indépendamment $(1-t)\mathbf{x}_0 + t\boldsymbol\epsilon$ se croisent partout, contraignant les trajectoires marginales de l'EDO (qui ne peuvent se croiser) à s'incurver autour des intersections.

<!--en:0efdcd20-->
- **Reflow (Liu, Gong et Liu, 2022) :** apparie chaque bruit $\mathbf{z}$ avec l'extrémité de l'EDO de l'enseignant $\hat{\mathbf{x}}_0 = \Phi_{1 \to 0}(\mathbf{z})$ pour obtenir des cordes quasi sans croisement, au prix toutefois de la génération complète d'un jeu de données synthétique et de l'héritage des erreurs de l'enseignant.

<!--en:085dfa47-->
::: {.slide title="Applications de flot et champ de vitesse moyenne"}

<!--en:46254f66-->
[Apprendre la solution de l'EDO plutôt que sa dérivée]{.kicker}

<!--en:dbfea6e7-->
Au lieu de redresser les trajectoires en réappariant les données, il est possible d'entraîner un réseau à prédire directement l'**application de flot** $\Phi_{t \to s}(\mathbf{x}_t)$, c'est-à-dire le point exact où la trajectoire de l'EDO passant par $(\mathbf{x}_t, t)$ parvient à l'instant $s \le t$ :

<!--en:ac2a95af-->
- **Vitesse moyenne $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ :** moyenne temporelle de la vitesse le long de la trajectoire incurvée sur $[s, t]$.

<!--en:9f8c486b-->
- **Condition au bord à pas nul ($s \to t$) :** lorsque $s \to t$, la vitesse moyenne se réduit à la vitesse instantanée :
  $$\bar{\mathbf{u}}(\mathbf{x}_t, t, t) = \mathbf{u}_t(\mathbf{x}_t)$$

<!--en:c4cd88ab-->
- **Échantillonnage en un ou plusieurs pas :** une seule évaluation $\mathbf{x}_1 - \bar{\mathbf{u}}(\mathbf{x}_1, 0, 1)$ saute directement du bruit aux données.

<!--en:887b2032-->
::: {.slide title="Exemple détaillé : application de flot exacte sur des données gaussiennes 1D"}

<!--en:1a2b1e35-->
[Pourquoi la vitesse moyenne préserve la dispersion là où Euler l'écrase]{.kicker}

<!--en:dd4c9df7-->
- **Préservation exacte des quantiles :** pour $x_0 \sim \mathcal{N}(2, 0.5^2)$ avec $k_t = \sqrt{0.25(1-t)^2 + t^2}$, l'EDO 1D conserve la coordonnée centrée réduite entre $t=1$ ($k_1 = 1$) et $s=0$ ($k_0 = 0.5$).

<!--en:0d139b3f-->
- **Saut d'Euler en 1 pas ($u_1(x) = x - 2$) :** atterrit en $x - (x - 2) = \mathbf{2}$, écrasant la variance à zéro.

<!--en:2ed7c331-->
- **Saut d'application de flot en 1 pas ($\bar{u}(x, 0, 1) = 0.5x - 2$) :** atterrit en $x - (0.5x - 2) = \mathbf{2 + 0.5x} \sim \mathcal{N}(2, 0.5^2)$.

<!--en:68a9a2e7-->
::: {.slide title="Trois identités différentielles caractérisant les applications de flot"}

<!--en:66b729a6-->
[Formulations compositionnelle, lagrangienne et eulérienne]{.kicker}

<!--en:84e2afd4-->
- **1. Compositionnelle (semi-groupe) :** $\Phi_{r \to s}(\Phi_{t \to r}(\mathbf{x}_t)) = \Phi_{t \to s}(\mathbf{x}_t)$, utilisant deux passes de l'élève en $r$ sans aucune dérivée (distillation progressive, modèles à raccourcis).

<!--en:89007d56-->
- **2. Lagrangienne (extrémité mobile $s$) :** $\partial_s \Phi_{t \to s}(\mathbf{x}_t) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}_t))$, évaluant la vitesse $\mathbf{u}_s$ au point d'arrivée $\Phi_{t \to s}(\mathbf{x}_t)$.

<!--en:81563c96-->
- **3. Eulérienne (départ mobile $t$) :** $\partial_t \Phi_{t \to s} + (\nabla_{\mathbf{x}}\Phi_{t \to s})\mathbf{u}_t = \mathbf{0}$, évaluant la vitesse $\mathbf{u}_t$ au point de départ $\mathbf{x}_t$ via 1 JVP en mode direct (modèles de cohérence, MeanFlow).

<!--en:766b5296-->
::: {.slide title="Modèles de cohérence : apprendre le saut vers t = 0"}

<!--en:91947990-->
[Imposer l'invariance le long des trajectoires]{.kicker}

<!--en:65d67025-->
- **Extrémité fixée $s = 0$ (Song et al., 2023) :** impose $f_{\boldsymbol\theta}(\mathbf{x}_t, t) = \Phi_{t \to 0}(\mathbf{x}_t)$ le long de chaque trajectoire avec la condition au bord $f_{\boldsymbol\theta}(\mathbf{x}_0, 0) = \mathbf{x}_0$.

<!--en:ea2fc585-->
- **Pourquoi l'échantillonnage multi-étapes exige un rebruitage stochastique :** comme $f_{\boldsymbol\theta}$ ne saute que vers $s = 0$, une deuxième étape doit rebruiter $\hat{\mathbf{x}}_0$ en $t = 0.5$ avec un bruit neuf $\boldsymbol\epsilon'$, perdant ainsi la bijection déterministe de l'EDO.

<!--en:58d1ab89-->
::: {.slide title="Établir l'identité de MeanFlow à deux instants"}

<!--en:90b806c5-->
[Cible de régression exacte pour la vitesse moyenne]{.kicker}

<!--en:e176a08d-->
- **Dérivation d'un produit (Geng et al., 2025) :** dériver $(t - s)\,\bar{\mathbf{u}}(\mathbf{x}_t, s, t) = \int_s^t \mathbf{u}_\tau(\mathbf{x}_\tau)\,d\tau$ par rapport à $t$ à $s$ fixé fournit une cible explicite de point fixe pour $\bar{\mathbf{u}}$.

<!--en:51f93131-->
- **Un unique JVP en mode direct :** le long de $d\mathbf{x}_t/dt = \mathbf{u}_t$, la dérivée totale $\frac{d}{dt}\bar{\mathbf{u}} = \partial_t\bar{\mathbf{u}} + (\nabla_{\mathbf{x}}\bar{\mathbf{u}})\mathbf{u}_t$ se réduit à un JVP selon la tangente $(\mathbf{u}_t, 1)$.

<!--en:117e3ad0-->
::: {.slide title="La perte unifiée d'application de flot et la règle d'arrêt de gradient"}

<!--en:a43f5721-->
[Quatre méthodes en peu d'étapes réunies en une seule équation]{.kicker}

<!--en:d243c163-->
- **Unification 2×2 :** choisir un enseignant $\hat{\mathbf{u}}_{\boldsymbol\phi}$ ou la vitesse conditionnelle $\boldsymbol\epsilon - \mathbf{x}_0$, et $s = 0$ ou $s \le t$, redonne la **distillation de cohérence**, la **distillation d'application de flot**, l'**entraînement de cohérence** et **MeanFlow**.

<!--en:c81eeecb-->
- **Arrêt de gradient obligatoire $\mathrm{sg}[\cdot]$ :** figer $\boldsymbol\theta$ à l'intérieur de la cible empêche l'élève de minimiser la variance en écrasant $\nabla_{\mathbf{x}}\bar{\mathbf{u}}_{\boldsymbol\theta}$.

<!--en:266e9593-->
::: {.slide title="Implémenter l'erreur d'application de flot et les plongements temporels lents" layout="tight"}

<!--en:63942fb9-->
[Éviter l'instabilité du JVP dans les caractéristiques temporelles]{.kicker}

<!--en:ff3ca392-->
Dans le code, `flow_map_error` évalue simultanément $\bar{\mathbf{u}}_{\boldsymbol\theta}$ et sa dérivée directionnelle $d\bar{\mathbf{u}}_{\boldsymbol\theta}/dt$ en un seul appel `jvp` :

<!--en:94fc7b67-->
::: {.slide title="Implémenter l'erreur d'application de flot et les plongements temporels lents (suite)" layout="tight"}

<!--en:63942fb9-2-->
[Éviter l'instabilité du JVP dans les caractéristiques temporelles]{.kicker}

<!--en:9a939d0b-->
- **Pourquoi les applications de flot emploient des fréquences sinusoïdales lentes (`slow = (1e-4, 1.0)`) :**
  - Dériver $\sin(\omega t)$ par rapport à $t$ multiplie la caractéristique par sa pulsation : $\frac{d}{dt}\sin(\omega t) = \omega\cos(\omega t)$.
  - Les plongements standard de diffusion utilisent des pulsations $\omega$ allant jusqu'à $64$ ou $1{,}000$, ce qui amplifie de $64\times$ à $1{,}000\times$ les gradients du JVP dans la cible et déstabilise l'entraînement de cohérence (Lu et Song, 2025). Restreindre $\omega \le 1.0$ maintient les dérivées temporelles en $O(1)$.

<!--en:886854c4-->
::: {.slide title="Entraîner trois élèves en peu d'étapes sur le mélange 2D"}

<!--en:90d5136c-->
[Comparer la distillation au MeanFlow sans enseignant]{.kicker}

<!--en:eb5ae780-->
À l'aide d'un enseignant `TimeMLP` entraîné sur 20 000 pas, six graines aléatoires (`seeds 2..7`) sont entraînées pour trois types d'élèves : `consistency` ($s = 0$, enseignant), `distillation` ($s \le t$, enseignant) et `MeanFlow` ($s \le t$, sans enseignant) :

<!--en:e51530de-->
- **Pourquoi les pertes distillées tendent vers $0$ tandis que MeanFlow plafonne vers $\approx 80$ :**
  - Les élèves distillés effectuent une régression sur une fonction déterministe de $(\mathbf{x}_t, s, t)$ fournie par l'enseignant, atteignant $\approx 0.03$–$0.08$.
  - MeanFlow substitue la vitesse conditionnelle bruitée par exemple $\boldsymbol\epsilon - \mathbf{x}_0$ à la fois dans $\mathbf{u}_{\textrm{ref}}$ et dans la tangente du JVP $(\mathbf{u}_{\textrm{ref}}, 1)$, engendrant un important plancher irréductible de variance conditionnelle ($\approx 76$–$85$).

<!--en:bd038e9f-->
::: {.slide title="Évaluer les élèves en peu d'étapes sur le mélange 2D"}

<!--en:c785151a-->
[1, 2 et 4 évaluations sur six graines d'entraînement]{.kicker}

<!--en:e042bd6e-->
Évaluation des 18 réseaux élèves entraînés sur $20{,}000$ départs gaussiens face à l'enseignant à 50 pas d'Euler et aux données réelles :

<!--en:8c984381-->
::: {.slide title="Évaluer les élèves en peu d'étapes sur le mélange 2D (résultats)" layout="tall-output"}

<!--en:c785151a-2-->
[1, 2 et 4 évaluations sur six graines d'entraînement]{.kicker}

<!--en:250b2c66-->
Erreur sur les poids des modes pour chacune des six graines, fraction d'échantillons aberrants entre les modes et dispersion intra-mode :

<!--en:08c5edb8-->
::: {.slide title="Analyser le défaut de contraction des modes sans enseignant"}

<!--en:e3258ce8-->
[Pourquoi disposer d'une vitesse d'enseignant préentraîné en vaut la peine]{.kicker}

<!--en:5dc9d79a-->
Comparer les six graines indépendantes de `distillation` à deux instants face à `MeanFlow` sans enseignant isole l'effet exact du remplacement de la vitesse marginale de l'enseignant $\hat{\mathbf{u}}_t(\mathbf{x}_t)$ par $\boldsymbol\epsilon - \mathbf{x}_0$ :

<!--en:e65bc74c-->
| Méthode et budget de pas | Erreur max. sur les poids (6 graines) | Fraction aberrante ($>3s$) | Dispersion intra-mode | Observation clé |

<!--en:e607fb1d-->
| **Vraies données du mélange** | $0.005$ (bruit d'échantillonnage) | $1.1\%$ | **$0.474$** | *(Référence exacte)* |

<!--en:f3d8be69-->
| **Enseignant (50 pas d'Euler)** | $0.003$ | $1.5\%$ | **$0.46$** | Épouse étroitement la loi des données |

<!--en:764444a3-->
| **Cohérence ($s=0$), 1 saut** | $0.002$–$0.006$ | $1.9\%$–$2.1\%$ | **$0.453$–$0.463$** | Poids et dispersion précis dès 1 pas |

<!--en:e482c9f9-->
| **Distillation ($s \le t$), 1 / 2 / 4 sauts** | $0.001$–$0.006$ (toutes graines) | $2.0\% \to \mathbf{1.0\%}$ | **$0.45$–$0.47$** | Préserve la dispersion et la bijection |

<!--en:cf5191fe-->
| **MeanFlow (sans enseignant), 1 / 4 sauts** | $\le 0.007 \to$ jusqu'à $\mathbf{0.02}$ | $\approx 4\% \to \approx 1\%$ | **$0.31$–$0.34 \to 0.35$–$0.39$** | **Contracte la dispersion des modes de $\approx 30\%$ (1 saut), $15$–$25\%$ (4 sauts)** |

<!--en:36470879-->
**Pourquoi des tangentes JVP bruitées contractent la dispersion :** lorsque $\boldsymbol\epsilon - \mathbf{x}_0$ pilote la tangente du JVP, la forte variance du terme correctif $(t - s)\,d\bar{\mathbf{u}}/dt$ conduit l'élève à sous-estimer la correction de courbure, revenant partiellement à un grand pas d'Euler qui rétrécit la variance des modes.

<!--en:182acf08-->
::: {.slide title="Distiller un élève U-Net en peu d'étapes sur Fashion-MNIST" layout="tight"}

<!--en:d93768c7-->
[Conditionnement sur l'écart temporel initialisé à zéro]{.kicker}

<!--en:97f31606-->
Pour distiller le U-Net de vitesse Fashion-MNIST à $1.2\text{M}$ paramètres en une application de flot à deux instants `UNetFlowMap`, l'élève est initialisé comme une copie exacte de l'enseignant et l'écart temporel $t - s$ est injecté à travers une **couche linéaire initialisée à zéro** :

<!--en:b94f7df2-->
::: {.slide title="Distiller un élève U-Net en peu d'étapes sur Fashion-MNIST (suite)" layout="tight"}

<!--en:d93768c7-2-->
[Conditionnement sur l'écart temporel initialisé à zéro]{.kicker}

<!--en:52a70e40-->
- **Démarrage à chaud sur la vitesse de l'enseignant :** comme `self.gap` est initialisé à zéro, $\bar{\mathbf{u}}_{\boldsymbol\theta}(\mathbf{x}_t, s, t) = \hat{\mathbf{u}}_{\textrm{teacher}}(\mathbf{x}_t, t)$ au pas $0$.

<!--en:69df9fb3-->
- **Ancrage diagonal à 50 % ($s = t$) :** la moitié de chaque mini-lot pose $s = t$ (où la cible se réduit à la vitesse instantanée de l'enseignant $\hat{\mathbf{u}}_{\textrm{teacher}}$) afin que l'élève n'oublie jamais le champ tangentiel tout en apprenant les grands sauts $s < t$ sur $5{,}000$ mises à jour.

<!--en:9e3f80c5-->
::: {.slide title="Euler sur l'enseignant face aux sauts de l'élève sur Fashion-MNIST" layout="tight"}

<!--en:b5aa76d0-->
[Évolution de la FD de 1 à 50 évaluations]{.kicker}

<!--en:3962846e-->
L'évaluation de l'enseignant ($1$ à $50$ pas d'Euler) et de deux élèves distillés (`seed 2, 3` à $1, 2, 4$ sauts) sur $1{,}000$ images de bruit partagées met en évidence un gain massif à faible nombre d'étapes :

<!--en:64785e68-->
- **1 évaluation :** Euler sur l'enseignant s'écrase sur la moyenne grise du jeu de données ($\mathrm{FD} \approx 160$), tandis que 1 saut de l'élève atteint **$\mathrm{FD} \approx 11.5$** ($14\times$ plus bas).

<!--en:e149c5d1-->
- **2 évaluations :** Euler sur l'enseignant obtient $\mathrm{FD} \approx 80$, tandis que 2 sauts de l'élève descendent à **$\mathrm{FD} \approx 4.5$ à $5$** (surpassant 10 pas de l'enseignant autour de $7$).

<!--en:ab9f30bf-->
- **4 évaluations :** l'élève atteint **$\mathrm{FD} \approx 3.7$**, égalant 20 pas d'Euler de l'enseignant ($3.5$ à $4$) et s'approchant à un facteur $1.4\times$ de l'enseignant à 50 pas ($2.6$).

<!--en:14e677c8-->
::: {.slide title="Préservation des trajectoires : Euler sur l'enseignant face à l'élève"}

<!--en:3a98bc9d-->
[Comparer l'enseignant à 50 pas, à 2 pas et l'élève à 1 ou 2 sauts]{.kicker}

<!--en:c15b83d0-->
`UNetFlowMap` suit l'EDO déterministe de l'enseignant, de sorte que chaque colonne part du même bruit $\mathbf{z}_i$ et génère le **même vêtement** :

<!--en:7cc92fc9-->
- **Ligne 1 contre ligne 2 (enseignant à 50 contre 2 pas d'Euler) :** deux pas d'Euler produisent des silhouettes fantomatiques floues et peu contrastées qui échouent souvent à fixer la bonne catégorie de vêtement.

<!--en:959aea82-->
- **Ligne 3 contre ligne 4 (élève à 1 contre 2 sauts) :** même un **saut unique** (ligne 3) restitue la silhouette et la teinte du vêtement produit en 50 pas par l'enseignant dans presque chaque colonne ; **deux sauts** (ligne 4) affinent les contours et les textures jusqu'à une qualité proche de l'enseignant.

<!--en:a8767445-->
::: {.slide title="Distillation par appariement de distributions (DMD) et critiques"}

<!--en:dca14e55-->
[Apparier les densités marginales plutôt que les trajectoires de l'EDO]{.kicker}

<!--en:bc57c726-->
- **Distillation par appariement de distributions (DMD ; Yin et al., 2024) :** rebruite les échantillons synthétiques produits en 1 pas $\mathbf{x}_t = (1-t)g_{\boldsymbol\theta}(\mathbf{z}) + t\boldsymbol\epsilon$ et suit l'écart de scores de la divergence KL inverse à travers les niveaux de bruit $t$.

<!--en:77e23247-->
- **Compromis face aux applications de flot :** l'ajout d'un critique antagoniste sur images réelles (ADD / DMD2) permet de surpasser la FD de l'enseignant en 1 pas, mais abandonne la bijection déterministe $\mathbf{z} \leftrightarrow \mathbf{x}_0$ des trajectoires de l'EDO.

<!--en:a5c4b78c-->
::: {.slide title="Vérification des acquis : applications de flot, MeanFlow et arrêt de gradient"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:1a4350d9-->
Vérifier la compréhension des identités d'application de flot et de la distillation en peu d'étapes :

<!--en:6177c482-->
1. **Vérifier l'identité de MeanFlow sur des gaussiennes 1D :** pour $x_0 \sim \mathcal{N}(2, 0.5^2)$ en $s = 0, t = 1$, on a trouvé $\bar{u}(x, 0, 1) = 0.5x - 2$ et la vitesse instantanée $u_1(x) = x - 2$. D'après l'identité de MeanFlow $\bar{u} = u_1 - (1 - 0)\frac{d}{dt}\bar{u}$, que doit valoir la dérivée totale $\frac{d}{dt}\bar{u}(x_t, 0, t)$ en $t = 1$ ?

<!--en:d0546e71-->
2. **Pourquoi les poids des modes à deux pas biaisent vers le mode principal :** sur le mélange 2D de poids $(0.5, 0.3, 0.2)$, pourquoi 2 pas d'Euler sur le champ de vitesse exact attribuent-ils un poids de $0.64$ au mode 1 au lieu de $0.50$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:ffb1ef36-->
1. D'après l'identité de MeanFlow, $\frac{d}{dt}\bar{u} = u_1(x) - \bar{u}(x, 0, 1) = (x - 2) - (0.5x - 2) = \mathbf{0.5\,x}$. (Directement : le long d'une trajectoire, $\bar{u}(x_t, 0, t) = (x_t - x_0)/t$, d'où $\frac{d}{dt}\bar{u} = (u_t - \bar{u})/t = 0.5x$ en $t = 1$.)

<!--en:c15c69e6-->
2. En $t = 1$, le premier demi-pas dirige chaque point vers la moyenne globale des données $\mathbb{E}[\mathbf{x}_0] = (-0.5, -0.7)$, géométriquement la plus proche du mode le plus lourd $(-2.5, -1.5)$, poussant ainsi un excédent de masse dans le bassin d'attraction du mode 1 en $t = 0.5$.

<!--en:951704c8-->
::: {.slide title="Vérification des acquis : applications de flot, MeanFlow et arrêt de gradient (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:96b8286c-->
3. **Préserver l'appariement bruit-image à 2 évaluations :** parmi un modèle de cohérence ($s = 0$), une application de flot à deux instants ($s \le t$) et un générateur en 1 pas distillé de façon antagoniste, lequel produit en 2 évaluations un échantillon qui demeure une fonction purement déterministe du bruit initial $\mathbf{z}$ ?

<!--en:23db34b8-->
**Réponse :**

<!--en:8f6ac6ae-->
3. **Seule l'application de flot à deux instants ($\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$) :** elle compose deux sauts déterministes $\Phi_{0.5 \to 0}(\Phi_{1 \to 0.5}(\mathbf{z}))$ le long de la même trajectoire de l'EDO, tandis que les modèles de cohérence et les générateurs en 1 pas doivent réinjecter un bruit aléatoire indépendant $\boldsymbol\epsilon'$ en $t = 0.5$.

<!--en:2bd73df3-->
::: {.slide title="Résumé : paradigmes de génération en peu d'étapes"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:48593f33-->
| Méthode | Sortie et domaine du réseau | Prérequis d'entraînement | Mécanisme multi-étapes | Atout principal et limite |

<!--en:e0c8e903-->
| **Solveur d'EDO d'Euler** | Vitesse instantanée $\mathbf{u}_t(\mathbf{x}_t)$ | Régression CFM standard | $K$ pas tangentiels | S'écrase sur $\mathbb{E}[\mathbf{x}_0]$ en $K = 1$ ; exige $20$–$50$ évaluations |

<!--en:3864e296-->
| **Reflow (Rectified Flow)** | Vitesse instantanée $\mathbf{u}_t(\mathbf{x}_t)$ | Réentraîner sur les paires $(\hat{\mathbf{x}}_0, \mathbf{z})$ | Pas d'Euler redressés | Redresse les cordes, mais hérite des erreurs de l'enseignant |

<!--en:572a9391-->
| **Distillation de cohérence** | Extrémité $\Phi_{t \to 0}(\mathbf{x}_t)$ ($s = 0$) | Enseignant préentraîné + 1 JVP | Rebruitage stochastique en $t'$ | Fort saut en 1 pas ; le 2e pas requiert un bruit neuf $\boldsymbol\epsilon'$ |

<!--en:25529e5c-->
| **Distillation d'application de flot** | Vitesse moyenne $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ | Enseignant préentraîné + 1 JVP | Sauts déterministes $t \to r \to s$ | Préserve la dispersion et la bijection ($2$ sauts $\approx 15$ pas d'Euler) |

<!--en:bdb0ff6f-->
| **MeanFlow** | Vitesse moyenne $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ | Sans enseignant ($\boldsymbol\epsilon - \mathbf{x}_0$) + 1 JVP | Sauts déterministes $t \to r \to s$ | Économise l'enseignant, mais la tangente bruitée contracte les modes |

<!--en:c5c2f7a5-->
| **DMD / Antagoniste (ADD)** | Générateur en 1 pas $g_{\boldsymbol\theta}(\mathbf{z})$ | Enseignant + score synthétique / critique | Rebruitage si $>1$ pas | Peut égaler ou battre la FD de l'enseignant en 1 pas ; perd l'inversibilité EDO |
