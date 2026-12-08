<!--en:27f116f9-->
# Diffusion pour les images

<!--en:9cb27159-->
La régression de vitesse, l'EDO de flot de probabilité et la chaîne ancestrale de la :numref:`sec_diffusion-gaussian-paths` et de la :numref:`sec_diffusion-integration` s'appliquent en toute dimension $d$. Passer du plan ($d = 2$) aux images Fashion-MNIST de taille $28 \times 28$ ($d = 784$) introduit quatre briques pratiques :

<!--en:25684d19-->
1. **Architecture :** un U-Net multi-résolution :cite:`Ronneberger.Fischer.Brox.2015,ho2020denoising` combinant un goulot d'étranglement grossier en $7 \times 7$ pour capter la structure globale de l'image et des connexions de saut à pleine résolution pour préserver les détails spatiaux fins, conditionné par des plongements de temps et de classe dans chaque bloc résiduel.

<!--en:1503cba9-->
2. **Recette d'entraînement :** une moyenne mobile exponentielle (EMA) des paramètres du modèle ainsi qu'un *dropout d'étiquette* (label dropout) aléatoire pendant l'entraînement, afin qu'un unique réseau apprenne simultanément les champs de vitesse conditionnel et non conditionnel.

<!--en:b70055c9-->
3. **Évaluation :** la distance de Fréchet (FD) :cite:`Heusel.Ramsauer.Unterthiner.ea.2017` entre les distributions de caractéristiques réelles et générées extraites par un classifieur dédié au domaine, étalonnée par rapport à son plancher de référence à taille d'échantillon finie.

<!--en:579cb42d-->
4. **Guidage :** le *guidage sans classifieur* (CFG) :cite:`Dhariwal.Nichol.2021,Ho.Salimans.2022`, qui extrapole le long de la différence entre les prédictions conditionnelle et non conditionnelle afin d'arbitrer entre diversité des échantillons et typicité de la classe.

<!--en:4b6d1696-->
Nous implémentons et évaluons ces quatre composantes sur Fashion-MNIST à l'aide d'un U-Net à 1,2M de paramètres entraînable sur un seul GPU.

<!--en:eaad75ed-->
## Le U-Net de débruitage

<!--en:bddf861d-->
### Connexions de saut, résolutions et plongement temporel

<!--en:d786d18b-->
Le réseau de la :numref:`sec_diffusion-gaussian-paths`, `TimeMLP`, recevait un point et un instant et renvoyait un point de même dimension. Un réseau pour l'image respecte ce même contrat : une image bruitée $\mathbf{x}_t$ et l'instant $t$ en entrée, une prédiction de même forme en sortie – ici la vitesse. Les convolutions conviennent naturellement aux images, mais empiler des convolutions $3 \times 3$ à pleine résolution ne fait dépendre chaque pixel de sortie que d'une étroite fenêtre de l'entrée, alors qu'à fort bruit le réseau doit décider à l'échelle de l'image entière si une tache floue correspond à une chaussure ou à un sac.

<!--en:ad467f8a-->
Le U-Net opère à plusieurs résolutions. Un encodeur divise deux fois la résolution par deux, passant de $28 \times 28$ à $14 \times 14$ puis à $7 \times 7$, tout en doublant une fois le nombre de canaux, de 64 à 128, de sorte qu'une convolution $3 \times 3$ au niveau le plus bas embrasse la quasi-totalité de l'image ; un décodeur suréchantillonne ensuite la représentation jusqu'en $28 \times 28$. À lui seul, le goulot d'étranglement perdrait les détails fins – le bord d'une manche ou les rayures d'une basket –, si bien qu'à chaque résolution le décodeur reçoit également les cartes de caractéristiques de l'encodeur à cette même résolution, concaténées aux siennes. Ces *connexions de saut* (skip connections) confèrent au réseau sa silhouette en U (:numref:`fig_diffusion-unet`). Ronneberger et al. l'ont conçu pour segmenter des structures sur des images de microscopie, tâche exigeant une étiquette par pixel : une sortie de la taille de l'entrée qui dépende à la fois du contexte global de l'image et du détail local en chaque pixel. Un modèle de débruitage requiert exactement la même propriété.

<!--en:74a12e60-->
![Le U-Net de cette section. Deux étages de sous-échantillonnage, un goulot d'étranglement en $7 \times 7$ et deux étages de suréchantillonnage, munis de connexions de saut concaténant les caractéristiques de l'encodeur à celles du décodeur à même résolution. Le temps et l'étiquette de classe sont plongés, traversent un petit MLP et sont ajoutés à l'intérieur de chaque bloc.](../img/mdl-diffusion-unet.svg)

<!--en:ffc3e4b4-->
Un seul réseau débruite à tous les niveaux de bruit, alors que la prédiction optimale change profondément selon le niveau : près de $t = 0$, l'image propre coïncide presque avec l'entrée ; en $t = 1$, elle ne peut être estimée que comme une moyenne sur de nombreuses images. Le temps est donc injecté dans chaque bloc. La fonction `d2l.time_embedding` de la :numref:`sec_diffusion-denoising` transforme $t$ en sinus et cosinus à 64 fréquences réparties géométriquement de 1 à 64 radians par unité de temps. On reconnaît la construction des encodages positionnels de la :numref:`sec_positional-information`, avec des fréquences calibrées pour des instants compris entre 0 et 1 plutôt que pour des positions allant jusqu'à plusieurs milliers, afin que des niveaux de bruit proches reçoivent des caractéristiques nettement distinctes. Un MLP à deux couches les combine en un unique vecteur, et chaque bloc ajoute une projection apprise de ce vecteur à ses cartes de caractéristiques, à raison d'un biais par canal.

<!--en:02724180-->
Chaque bloc applique deux convolutions $3 \times 3$ précédées d'une normalisation par groupes, insère entre elles une projection du plongement de conditionnement et conserve une connexion résiduelle contournant l'ensemble. La normalisation par groupes calcule ses statistiques sur des groupes de canaux au sein d'une même image ; contrairement à la normalisation par lots, elle ne mélange donc pas les statistiques d'images prises à des niveaux de bruit différents.

<!--en:eb29fac0-->
`d2l.Conv` enveloppe `nnx.Conv` avec des poids et biais tirés selon $U(-a, a)$ où $a = 1/\sqrt{\textrm{fan-in}}$, à l'image de `d2l.Linear` pour les couches denses, en remplacement de l'initialisation normale de LeCun à biais nuls utilisée par défaut dans Flax.

<!--en:bf715ecd-->
Le U-Net descend jusqu'en $7 \times 7$ au moyen de deux convolutions de pas 2, puis remonte par suréchantillonnage au plus proche voisin jusqu'à la taille de chaque connexion de saut.

<!--en:e36c3e4b-->
Où un tel réseau concentre-t-il ses paramètres, et où dépense-t-il ses opérations ? Une convolution $3 \times 3$ compte le même nombre de poids à toute résolution mais s'exécute une fois par pixel, si bien qu'une même couche coûte seize fois plus cher en $28 \times 28$ qu'en $7 \times 7$. Nous construisons le réseau avec 64 canaux à pleine résolution et dix classes, puis comptabilisons paramètres et opérations à chaque étage.

<!--en:5f11c1a9-->
Les deux étages inférieurs concentrent les quatre cinquièmes des paramètres pour seulement les deux cinquièmes des opérations arithmétiques ; l'étage à pleine résolution ne détient qu'un sixième des paramètres mais absorbe plus de la moitié des calculs. En $7 \times 7$, le goulot d'étranglement rassemble 38 % des poids pour 8 % des multiplications-additions. La profondeur à basse résolution est bon marché, raison pour laquelle un U-Net place ses couches les plus larges tout en bas. Une évaluation complète du réseau coûte environ un quart de milliard de multiplications-additions, ordre de grandeur à garder présent à l'esprit lorsque nous compterons le nombre d'évaluations nécessaires pour générer un échantillon.

<!--en:7d6a41f2-->
Il s'agit délibérément d'un U-Net dépouillé. Ses 1,2 million de paramètres ne représentent qu'un trentième des 35,7 millions du modèle CIFAR-10 entraîné par :citet:`ho2020denoising`. Ce dernier opère à quatre résolutions avec deux blocs résiduels par étage, en y ajoutant de l'auto-attention en $16 \times 16$ ainsi que du dropout ; son code publié initialise en outre à zéro la dernière convolution de chaque bloc afin que celui-ci démarre comme l'identité le long de sa branche résiduelle. Nous n'utilisons aucun de ces raffinements, et les échantillons ci-dessous n'en demeurent pas moins des vêtements clairement reconnaissables. Depuis 2024, la plupart des grands générateurs d'images ont remplacé le U-Net par un transformeur opérant sur les patchs d'une image compressée et conditionné par une instruction textuelle plutôt que par une classe (:numref:`sec_diffusion-latent`) ; tout le reste de cette section s'y transpose tel quel.

<!--en:8dbecdbc-->
### Conditionnement par une classe

<!--en:bdc05c46-->
Une étiquette de classe constitue une entrée supplémentaire, et le U-Net dispose déjà d'un point d'injection naturel : le vecteur de plongement que chaque bloc ajoute à ses caractéristiques. Une table comportant un vecteur appris par classe fournit le plongement de l'étiquette, ajouté aux caractéristiques temporelles en amont du MLP. Cette table possède une ligne supplémentaire associée à l'*étiquette nulle* $\varnothing$ (ici d'indice 10), qui signifie « aucune classe fournie ».

<!--en:c6f1203e-->
Au cours de l'entraînement, nous remplaçons chaque étiquette par l'étiquette nulle avec une probabilité de $0.1$, opération appelée *dropout d'étiquette*. Cet unique réseau apprend dès lors deux prédictions : $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, c)$, la vitesse propre aux images de la classe $c$, et $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, \varnothing)$, la vitesse globale sur l'ensemble de Fashion-MNIST, entraînée sur un exemple sur dix. Pourquoi apprendre à un réseau à ignorer l'étiquette qu'on lui fournit ? Le guidage étudié en fin de section (:numref:`subsec_diffusion-images-guided`) a besoin d'une prédiction sans étiquette servant de référence à la prédiction conditionnelle, et le dropout d'étiquette la fournit au sein du même réseau pour un surcoût quasi nul. :citet:`Ho.Salimans.2022` ont constaté que des taux de dropout de $0.1$ et $0.2$ fonctionnent mieux que $0.5$ : une ligne de base requiert moins de données que les prédictions conditionnelles qu'elle épaule.

<!--en:a9246ac1-->
Un échantillonneur intègre un champ ne dépendant que de $(\mathbf{x}, t)$. La fonction `conditional` fige les étiquettes $c$ d'un lot et transforme le réseau en le champ $(\mathbf{x}, t) \mapsto \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t, c)$.

<!--en:da03adbc-->
## Entraînement et échantillonnage

<!--en:d3627ede-->
### La perte et le coût de calcul

<!--en:675be86d-->
La fonction de perte reprend celle de la :numref:`sec_diffusion-gaussian-paths` en remplaçant les points du plan par des images. Nous tirons une image propre $\mathbf{x}_0$ à valeurs dans $[-1, 1]$ munie de son étiquette, un instant $t$ uniforme sur $[0, 1]$ ainsi qu'un bruit $\boldsymbol{\epsilon}$, puis formons $\mathbf{x}_t = (1 - t)\, \mathbf{x}_0 + t\, \boldsymbol{\epsilon}$ sur le chemin linéaire. La sortie du réseau est ajustée par régression sur la vitesse conditionnelle $\boldsymbol{\epsilon} - \mathbf{x}_0$, en moyennant l'erreur quadratique sur l'ensemble des pixels. Le seul ajout est le dropout d'étiquette, appliqué par `batch_fn` à chaque lot de 128 images.

<!--en:3a912870-->
La fonction `d2l.train_regression` de la :numref:`sec_diffusion-denoising` optimise cette perte avec Adam et renvoie le réseau entraîné, une moyenne mobile de ses poids ainsi que l'historique des pertes. Nous employons un taux d'apprentissage constant de $10^{-3}$ pendant 15 000 mises à jour ; :citet:`ho2020denoising` s'entraînaient au taux de $2 \cdot 10^{-4}$ pendant 800 000 mises à jour, soit plus de cinquante fois davantage.

<!--en:cc23ff34-->
Dans cette section, l'entraînement constitue la partie la moins coûteuse. Il fait passer $15{,}000 \times 128
\approx 1.9$ million d'images en passes avant et arrière à travers le réseau. Les échantillons générés plus bas, dont certains mobilisent mille étapes chacun, totalisent environ 20 millions d'évaluations : trois fois et demie le volume arithmétique de l'entraînement, en comptant une passe arrière pour deux passes avant. Tirer des échantillons d'un modèle de diffusion peut ainsi coûter plus cher que de lui apprendre à les générer, et une part essentielle de la suite du chapitre vise à réduire cette facture. Sur une carte RTX 4090, toute la section s'exécute en moins d'une heure ; sur processeur central (CPU), elle demanderait de nombreuses heures. Un lecteur ne disposant pas de GPU pourra évaluer 1000 échantillons au lieu de 5000 et comparer le score obtenu à la valeur de référence calculée ci-dessous pour 1000 images.

<!--en:b3078e83-->
La perte par pixel, moyennée par tranches de 100 mises à jour, descend d'environ 0,5 à environ 0,2 – accomplissant l'essentiel de sa baisse dès le premier millier d'itérations. Elle se stabilise nettement au-dessus de zéro car son plancher correspond à la variance conditionnelle de la cible de vitesse (:numref:`sec_diffusion-gaussian-paths`) : lorsque $t$ est grand, de nombreuses images propres demeurent compatibles avec une même image bruitée.

<!--en:04def3e0-->
### Échantillons et prédictions intermédiaires

<!--en:5662be3d-->
Pour échantillonner, `d2l.make_pred` (:numref:`sec_diffusion-integration`) convertit un champ de vecteurs en prédicteur de l'image propre et du bruit, puis `d2l.ode_sample` intègre l'EDO de flot de probabilité de $t = 1$ jusqu'à $t = 0$, ici en 50 pas d'Euler. `generate` reçoit le champ en argument – `conditional` par défaut, un autre champ sous guidage – et tire par paquets $n$ images, la $i$-ème appartenant à la classe $i \bmod 10$. Son bruit initial provient d'une graine fixée à 0 sauf mention contraire, de sorte que deux appels partageant la même graine ne diffèrent que par ce que nous modifions explicitement entre eux.

<!--en:124974fe-->
Chaque colonne présente quatre échantillons d'une même classe. La plupart sont des représentants aisément reconnaissables de la classe demandée, variés dans leurs coupes, leurs motifs et leurs nuances ; quelques-uns sont mal formés, et les chemises, pulls et manteaux restent délicats à distinguer les uns des autres, tout comme parmi les images réelles.

<!--en:2edc7e6d-->
À chaque niveau de bruit, un échantillonneur pose au réseau la même question : quelle image propre se cache derrière celle-ci ? Pour visualiser ce qu'il parvient encore à discerner selon le niveau, la première ligne ci-dessous bruite une image de test – une bottine – en six instants du chemin linéaire. La deuxième ligne affiche l'image propre $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, c)$ qu'implique la prédiction du réseau en chacun de ces instants, connaissant l'étiquette. Nous pouvons prévoir les deux extrémités de cette deuxième ligne. En $t = 0$, l'entrée est l'image elle-même. En $t = 1$, ce n'est plus que du bruit pur, et un réseau entraîné par erreur quadratique prédit la moyenne a posteriori (:numref:`sec_diffusion-denoising`) sachant la seule information restante, l'étiquette : l'image moyenne d'entraînement de cette classe. Les deux premières lignes numériques affichées indiquent la distance en moyenne quadratique par pixel séparant chaque $\hat{\mathbf{x}}_0$ d'une part de l'image réelle, d'autre part de cette moyenne de classe.

<!--en:b00d9f06-->
La troisième ligne suit l'échantillonneur lui-même. Partant d'un bruit neuf, il effectue les 50 pas d'Euler de `euler50` vers une bottine et enregistre en $t = 1, 0.8, \ldots, 0.2$ l'image propre implicite prédite par le réseau en chemin. La colonne $t = 0$ contient l'échantillon achevé, et la dernière ligne numérique indique la distance de chaque prédiction intermédiaire à cet échantillon final.

<!--en:ada20c17-->
Les deux extrémités confirment notre prédiction : en $t = 1$, l'estimation se situe à moins de 0,07 de la bottine moyenne et à plus de 0,4 de l'image initiale. Aux niveaux intermédiaires, le réseau distingue mieux le signal que nos propres yeux : en $t = 0.6$, la bottine est difficile à deviner dans le bruit, mais la prédiction en restitue déjà la silhouette et se tient à moins de 0,2 de cette bottine précise contre plus de 0,4 de la bottine moyenne. Les détails s'effacent en premier, la silhouette en dernier.

<!--en:0232c0a7-->
Un échantillonneur parcourt ces niveaux en sens inverse, et la troisième ligne montre l'effet de cette progression. En $t = 1$, la prédiction n'est que la bottine moyenne floue, distante de 0,3 à 0,4 du futur échantillon. Dès $t = 0.6$, elle s'en approche entre 0,12 et 0,14 et possède déjà son contour définitif, alors même que l'état courant dont elle est issue se compose encore de six parts de bruit pour quatre parts de bottine. Les étapes restantes affinent les bords et ajoutent le modelé et la texture. Un échantillon fige sa forme tôt et sa surface tard ; l'exercice :exref:`ex_image-diffusion-guidance-interval` met cette propriété à profit.

<!--en:16751782-->
### La moyenne mobile

<!--en:79b7a0c8-->
Nous avons tiré nos échantillons à l'aide de `ema`, une moyenne mobile des poids, et non à partir des poids issus de la toute dernière mise à jour. À taux d'apprentissage constant, les itérés d'Adam ne se stabilisent pas : chaque mise à jour porte le bruit aléatoire de son mini-lot, de sorte que les itérés gravitent en nuage autour d'un bon bassin et qu'une moyenne des itérés récents se rapproche davantage de son centre :cite:`Polyak.Juditsky.1992`. La classe `d2l.EMA` de la :numref:`sec_dcgan` maintient une moyenne mobile exponentielle : après chaque mise à jour, elle déplace légèrement la moyenne vers les poids courants,

<!--en:7b84e9b9-->
de façon que les poids vieux de $n_{1/2}$ mises à jour pèsent moitié moins que les poids courants ; $n_{1/2}$ est la *demi-vie*. Nous prenons $n_{1/2} = 1000$, ce qui comble 0,07 % de l'écart à chaque mise à jour. Les articles et les bibliothèques spécifient plutôt le *facteur d'oubli* $2^{-1/n_{1/2}}$, égal ici à 0,9993 : savoir passer de l'un à l'autre est donc précieux.

<!--en:cae34e39-->
La demi-vie doit être adaptée à la durée de l'entraînement. Trop courte, la moyenne conserve le bruit des derniers pas ; trop longue, elle incorpore des poids précoces encore éloignés de la bonne région. :citet:`ho2020denoising` emploient un facteur de 0,9999 – soit une demi-vie d'environ 7000 mises à jour sur un entraînement de 800 000 itérations. Mesurer l'apport concret de cette moyenne mobile sera notre premier test dès que nous disposerons d'une métrique quantitative.

<!--en:9492db63-->
## Mesure de la qualité des échantillons

<!--en:d4afab61-->
### Distance de Fréchet dans un espace de caractéristiques apprises

<!--en:7f521943-->
Une grille de quarante échantillons permet de juger à l'œil si les images générées paraissent plausibles. Elle ne saurait en revanche indiquer si 5000 échantillons présentent la diversité attendue, s'il y a trop de sacs et trop peu de sandales, ni départager deux modèles visuellement convaincants. Pour cela, il nous faut une grandeur numérique comparant la distribution des échantillons générés à celle des images réelles.

<!--en:ea00bf76-->
L'espace des pixels se prête mal à une telle comparaison : décaler une basket de deux pixels déplace fortement l'image en distance euclidienne sans rien changer à ce qu'elle représente. Nous comparons donc les images dans l'espace des caractéristiques d'un classifieur, où des images de contenu similaire demeurent proches. La *distance de Fréchet* (FD) introduite par :citet:`Heusel.Ramsauer.Unterthiner.ea.2017` ajuste deux lois gaussiennes $\mathcal{N}(\boldsymbol{\mu}_p, \boldsymbol{\Sigma}_p)$ et $\mathcal{N}(\boldsymbol{\mu}_q, \boldsymbol{\Sigma}_q)$ aux caractéristiques extraites respectivement des images réelles et générées, puis calcule le carré de la distance de Wasserstein-2 entre ces deux lois, introduite dans la :numref:`sec_dcgan` :

<!--en:21a52f9e-->
Le premier terme augmente lorsque l'échantillon moyen s'écarte de l'image réelle moyenne – par exemple lorsqu'une classe est générée trop fréquemment – et le second lorsque la dispersion diffère – par exemple si tous les manteaux générés se ressemblent. Les deux termes ne s'annulent simultanément que si les deux gaussiennes coïncident.

<!--en:1fdd92fe-->
Les scores publiés dans la littérature, appelés FID, reposent sur les caractéristiques d'un réseau Inception entraîné sur ImageNet. Comme dans la :numref:`sec_dcgan`, nous entraînons plutôt notre propre extracteur : `d2l.FeatureCNN` (:numref:`subsec_utils_feature_cnn`), un petit classifieur convolutif à 128 caractéristiques entraîné sur Fashion-MNIST pendant 15 époques en dupliquant trois fois le canal de niveaux de gris. Cet extracteur étant propre à notre expérience, nous désignons ce score par FD et ne le comparons jamais aux valeurs FID publiées ailleurs. `fashion_feature_cnn` entraîne ce réseau et `fd_features` extrait les caractéristiques par paquets de 1000 images, tandis que la tête de classification attribue une classe à chaque image.

<!--en:97bde827-->
L'extracteur classe correctement environ 93 % des images de test, preuve que ses caractéristiques séparent bien les catégories. La fonction `fd_and_agreement` calcule la FD d'un ensemble d'échantillons par rapport à des caractéristiques de référence, accompagnée de leur *accord de classe*, c'est-à-dire la fraction d'échantillons que l'extracteur affecte effectivement à la classe demandée. Nous évaluons ainsi 5000 échantillons face aux 5000 premières images de test.

<!--en:ee36f89d-->
Les échantillons obtiennent une FD d'environ 0,8 et l'extracteur rattache près de 90 % d'entre eux à la classe demandée. Une FD de 0,8 est-elle satisfaisante ? Ce chiffre dépend à la fois de l'extracteur de caractéristiques et du nombre d'images évaluées ; pris isolément, il ne signifie rien. La sous-section suivante lui associe une échelle de référence.

<!--en:826428ab-->
### Une valeur de référence pour la distance de Fréchet

<!--en:b9b4ebcb-->
Deux ensembles disjoints d'images réelles présentent eux aussi une FD strictement positive. Leurs moyennes empiriques et leurs covariances diffèrent sous l'effet de l'échantillonnage, et l'estimateur par substitution de l':eqref:`eq_diffusion-fd` souffre d'un biais strictement positif – concentré principalement dans le terme de trace – approximativement proportionnel à $1/n$ pour $n$ images par ensemble. Afin d'en mesurer l'ampleur, nous évaluons cinq sous-ensembles disjoints d'images réelles d'entraînement face aux $n$ premières images de test (qui servent de référence pour nos échantillons), pour $n = 1{,}000$ puis pour $n = 5{,}000$. Nous appelons le résultat obtenu la *valeur de référence* de la FD à cette taille d'échantillon. Si le biais décroît bien en $1/n$, la valeur à 5000 images doit valoir environ un cinquième de celle mesurée à 1000 images. Juste à côté, nous affichons la distance d'Inception à noyau (KID) proposée par :citet:`Binkowski.Sutherland.Arbel.ea.2018`, un estimateur sans biais du carré de la divergence maximale en moyenne (MMD) à noyau cubique sur ces mêmes caractéristiques (:numref:`sec_dcgan`), dont l'espérance entre deux ensembles d'images réelles est nulle pour tout $n$.

<!--en:cecc3788-->
La prédiction se vérifie : la valeur de référence s'établit juste en dessous de 0,9 pour 1000 images et autour de 0,17 pour 5000 images, soit cinq fois moins. La KID est exempte d'un tel biais, mais demeure bruitée : à 1000 images, ses cinq réalisations s'étalent sur plusieurs centièmes de part et d'autre de zéro, rendant une mesure isolée peu informative, et à 5000 images sur quelques millièmes. La littérature rapportant essentiellement la FD, ce chapitre fait de même et corrige son biais par comparaison à la référence plutôt que par une formule analytique.

<!--en:3a84d934-->
Dans toute la suite du chapitre, les comparaisons de FD s'effectuent exclusivement à nombre d'images identique et avec le même réseau extracteur. Deux FD calculées sur 5000 images et différant de moins d'environ 0,05 – l'étendue observée sur les cinq ensembles réels – sont considérées comme équivalentes ; à 1000 images, cette marge d'incertitude va de 0,15 à 0,2. Les sections suivantes affichent systématiquement cette valeur de référence à côté de leurs scores sous le nom de *plancher*, score qu'atteindrait en moyenne un générateur parfait.

<!--en:3fba772a-->
Nos échantillons, autour de 0,8 – soit près de cinq fois la valeur de référence à 5000 images –, laissent apparaître un écart qui mesure l'erreur propre de notre modèle. Pourtant, deux ensembles de 1000 images réelles obtiennent l'un face à l'autre un score du même ordre : une distance de Fréchet citée sans le nombre d'images associé est dénuée de sens.

<!--en:21555037-->
Munis de cette échelle, nous pouvons désormais quantifier le gain procuré par la moyenne mobile des poids et examiner si un échantillonneur à mille étapes surpasse cinquante pas d'Euler. L'échantillonneur à mille étapes est la chaîne ancestrale de la :numref:`sec_diffusion-integration`, exécutée sur le chemin à préservation de la variance défini par :citet:`ho2020denoising`. Que notre réseau ait été entraîné sur le chemin linéaire n'y fait pas obstacle : `make_pred` détermine sur le chemin d'origine du réseau l'instant de même rapport signal sur bruit et applique la remise à l'échelle correspondante, permettant à tout réseau entraîné de servir sur n'importe quel chemin. La comparaison est appariée : les trois échantillonneurs partent exactement du même bruit initial afin d'éliminer toute fluctuation liée au tirage du bruit, et nous répétons l'expérience sur trois tirages indépendants.

<!--en:54aab2c8-->
Sur trois graines partagées de bruit initial, nous générons à présent 5000 images à partir des poids EMA avec `euler50`, des poids finaux bruts `net` avec `euler50`, ainsi que des poids EMA avec `ancestral1000`, en comparant leurs distances de Fréchet face à `f_test[:5000]` :

<!--en:942f7279-->
Sur ce réseau, les poids de la dernière mise à jour font systématiquement moins bien que leur moyenne mobile lors de chaque tirage, avec une pénalité de 0,4 à 0,6 tandis que la FD de la moyenne mobile ne varie que de quelques centièmes d'un tirage à l'autre. L'ampleur exacte de la dégradation dépend de l'endroit précis du nuage où s'est arrêtée la dernière itération, et un autre entraînement s'arrêterait ailleurs. Moyenner sur les quelques derniers milliers de mises à jour réduit considérablement cette part de hasard, ce qui justifie pleinement d'échantillonner à partir des poids EMA. Quant à la chaîne à mille étapes, elle abaisse la FD de 0,1 à 0,2 par rapport à cinquante pas d'Euler, là encore sur chaque tirage. Modifiant simultanément le chemin, l'échantillonneur et le nombre de pas, elle mesure l'effet conjoint des trois choix plutôt que celui d'un seul. Le gain reste modeste au regard d'un nombre d'évaluations multiplié par vingt ; dans la suite, nos mesures reposeront donc sur cinquante pas d'Euler.

<!--en:07cf17f8-->
## Guidage

<!--en:0dcbe776-->
### Formule de Bayes appliquée aux scores

<!--en:67bec9f5-->
Nos échantillons conditionnels appartiennent déjà à leur classe dans près de 90 % des cas. Certains s'en écartent néanmoins : les chemises, les pulls et les manteaux restaient difficiles à distinguer. Le curseur évoqué dans l'introduction demande davantage, à savoir un échantillonneur qui suive l'étiquette de plus près que ne le fait le réseau entraîné. Pour comprendre d'où un tel échantillonneur peut provenir, examinons l'effet d'une étiquette sur un score. À l'instant $t$, la formule de Bayes s'écrit $p_t(\mathbf{x} \mid c) = p_t(\mathbf{x})\, p_t(c \mid \mathbf{x})
/ p(c)$, où $p_t(c \mid \mathbf{x})$ désigne la probabilité qu'une image bruitée $\mathbf{x}$ à l'instant $t$ provienne d'une image propre de la classe $c$, et où $p(c)$ disparaît dans le gradient du logarithme :

<!--en:ca5f46d7-->
Le score de la classe est égal au score de l'ensemble des données augmenté du gradient de la log-probabilité d'un classifieur. Le *guidage par classifieur* (classifier guidance) :cite:`Dhariwal.Nichol.2021` fournit ce second terme à l'aide d'un classifieur distinct $p_{\boldsymbol{\phi}}(c \mid \mathbf{x}, t)$ et le multiplie par une *échelle de guidage* (guidance scale) $\gamma$ :

<!--en:32135e85-->
Pour $\gamma = 1$, nous retrouvons la formule de Bayes ; :citet:`Dhariwal.Nichol.2021` ont constaté que les échantillons correspondaient bien mieux à leur classe lorsque $\gamma > 1$. Le classifieur doit être entraîné sur des images bruitées, car l'échantillonneur évalue son gradient en $\mathbf{x}_t$, là où un classifieur entraîné sur des images propres fournit des gradients dénués de sens. L'annexe étudie cette règle sur un mélange unidimensionnel (:numref:`sec_mdl-ddim-guidance`) ; l'exercice :exref:`ex_image-diffusion-clean-classifier-guide` l'applique à nos images.

<!--en:22de41d2-->
### Guidage sans classifieur

<!--en:89b3fdea-->
Le guidage par classifieur nécessite un second réseau entraîné sur des images bruitées, avec ses propres erreurs. :citet:`Ho.Salimans.2022` lisent au contraire l':eqref:`eq_diffusion-bayes-score` de droite à gauche :

<!--en:b62c7d66-->
Le gradient du classifieur est la différence entre le score conditionnel et le score non conditionnel, et un réseau entraîné avec dropout d'étiquette fournit les deux. En reportant ses deux scores $\mathbf{s}_c$ et $\mathbf{s}_\varnothing$ dans l':eqref:`eq_diffusion-classifier-guidance`, on obtient le score guidé $\tilde{\mathbf{s}} = \mathbf{s}_\varnothing + \gamma(\mathbf{s}_c -
\mathbf{s}_\varnothing)$ : il s'agit d'un guidage par classifieur dans lequel le classifieur demeure implicite au sein du réseau.

<!--en:32b2b65f-->
Notre réseau prédit des vitesses et non des scores, mais en un point fixé $(\mathbf{x}, t)$, la vitesse est une fonction affine du score. Sur le chemin linéaire, le dictionnaire de la :numref:`sec_diffusion-gaussian-paths` donne

<!--en:e4a1fedd-->
Le terme $-\mathbf{x}/(1-t)$ ne dépend pas de l'étiquette, et la somme des poids $1 - \gamma$ et $\gamma$ vaut un ; ce terme traverse donc la combinaison sans être modifié, et la vitesse guidée s'exprime par la même combinaison des deux vitesses :

<!--en:c3eb457a-->
La fonction `cfg` calcule cette règle. Elle évalue le réseau sur un lot doublé contenant les images une première fois avec leurs étiquettes et une seconde fois avec l'étiquette nulle, de sorte qu'un échantillon guidé coûte deux évaluations par pas. Pour $\gamma = 1$, la règle se réduit au champ conditionnel, et `cfg` renvoie `conditional(net, c)` sans évaluer la seconde moitié du lot.

<!--en:6434549f-->
L'argument d'affinité vaut pour toutes les cibles du dictionnaire (exercice :exref:`ex_image-diffusion-equivalent-guidance`). :citet:`Ho.Salimans.2022` écrivent cette règle sous la forme $(1 + w)\, \mathbf{u}_c - w\, \mathbf{u}_\varnothing$, de sorte que leur paramètre $w$ correspond à notre $\gamma - 1$. La :numref:`fig_diffusion-guidance` illustre la règle sur notre exemple fil conducteur : pour $\gamma > 1$, la prédiction guidée se situe sur la droite passant par la prédiction non conditionnelle et la prédiction conditionnelle, au-delà de cette dernière.

<!--en:9d8b1dd2-->
![Guidage sans classifieur sur le mélange à trois modes à un niveau de bruit fixé. Depuis un point bruité $\mathbf{x}_t$, les flèches pointent vers la moyenne a posteriori $\hat{\mathbf{x}}_0^{\varnothing}$ de l'ensemble des données, vers la moyenne a posteriori $\hat{\mathbf{x}}_0^{c}$ sachant le mode supérieur, et vers la prédiction guidée $\hat{\mathbf{x}}_0^{\varnothing} + \gamma(\hat{\mathbf{x}}_0^{c} - \hat{\mathbf{x}}_0^{\varnothing})$ pour $\gamma = 2$, au-delà de $\hat{\mathbf{x}}_0^{c}$. Les lignes de niveau représentent la densité bruitée globale et celle du mode supérieur.](../img/mdl-diffusion-guidance.svg)

<!--en:2677961d-->
Pour observer l'effet de $\gamma$ sur les échantillons, nous générons 5000 échantillons pour chacune de sept échelles à partir du même bruit. La FD mesure dans quelle mesure ils couvrent la distribution des images réelles, tandis que l'accord de classe mesure la fidélité avec laquelle ils respectent leurs étiquettes.

<!--en:a6f3d16a-->
Sans conditionnement de classe ($\gamma = 0$), l'accord de classe est de $10\%$ (le niveau du hasard) et la FD monte à de $2.7$ à $2.8$, soit plus du triple de la FD conditionnelle en $\gamma = 1$ ($\approx 0.8$, avec près de $90\%$ d'accord de classe). Afin de distinguer la part de la hausse de FD en $\gamma = 0$ imputable au déséquilibre des proportions de classes de celle due à la dégradation de la qualité des images au sein de chaque classe, la cellule suivante compare le terme de moyenne $\|\boldsymbol{\mu}_p - \boldsymbol{\mu}_q\|^2$ de l':eqref:`eq_diffusion-fd`, examine l'histogramme des classes générées et calcule la FD de 5000 images d'entraînement réelles rééchantillonnées selon les proportions de classes obtenues en $\gamma = 0$.

<!--en:9db787f1-->
Bien que l'échantillonneur non conditionnel surproduise des pulls (de $13\%$ à $14\%$) et sous-produise des sandales (de $6\%$ à $7\%$), imposer ce même biais de classes aux images réelles n'augmente la FD que de $0.2$ à $0.3$ (passant de $0.19$ à une valeur comprise entre $0.4$ et $0.5$), ce qui représente moins d'un sixième de l'écart de FD de $1.9$ entre $\gamma = 1$ et $\gamma = 0$. Le reste de l'écart provient du fait que le champ non conditionnel $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$, entraîné sur seulement $10\%$ des mini-lots à travers les dix classes simultanément, génère davantage de vêtements mal formés ou ambigus. Comme l':eqref:`eq_diffusion-cfg` peut se réécrire $\mathbf{u}_c + (\gamma - 1)(\mathbf{u}_c - \mathbf{u}_\varnothing)$, toute erreur affectant la référence non conditionnelle $\mathbf{u}_\varnothing$ se répercute dans les échantillons guidés avec le poids $1 - \gamma$.

<!--en:547a8e94-->
Augmenter $\gamma$ au-delà de $1$ met en évidence le compromis entre diversité et typicité. Un guidage modéré ($\gamma = 1.25$) accroît l'accord de classe d'environ cinq points de pourcentage (jusqu'à de $93\%$ à $94\%$) sans augmenter la FD au-delà de la variabilité d'une exécution à l'autre. Pour $\gamma \ge 1.5$, l'accord de classe dépasse $96\%$ (franchissant $99\%$ en $\gamma = 3$ et $4$, soit plus que l'exactitude du classifieur sur les images de test réelles), tandis que la FD s'élève régulièrement jusqu'à de $5.5$ à $6$ à mesure que la diversité intra-classe s'effondre sur des prototypes canoniques à fort contraste :

<!--en:42aa12da-->
En pratique, les systèmes de génération d'images à partir de texte utilisent de fortes échelles de guidage, car un utilisateur humain évalue chaque image individuellement selon le respect de l'instruction générative (prompt) et la netteté visuelle, plutôt que d'estimer la covariance d'un lot de 5000 échantillons.

<!--en:776ca69c-->
### La distribution suivie par un échantillonneur guidé

<!--en:005395f5-->
En $\gamma = 1$, l'échantillonneur tire selon la classe, et en $\gamma = 0$, selon l'ensemble des images ; à toute autre échelle, la règle de l':eqref:`eq_diffusion-cfg` n'a jamais été établie à partir d'une distribution. Cherchons-en néanmoins une. Le score guidé $\nabla \log p_t(\mathbf{x}) + \gamma\, \nabla \log p_t(c \mid \mathbf{x})$ est le gradient du logarithme de la densité *inclinée* (tilted)

<!--en:cc8fa6e1-->
Pour $\gamma > 1$, la probabilité du classifieur est élevée à une puissance supérieure à un, ce qui déplace la masse vers les images pour lesquelles le classifieur est le plus certain ; de manière équivalente, une partie de la densité non conditionnelle est retranchée par division, ce qui éloigne les échantillons des régions que la classe partage avec les autres.

<!--en:1a3ce173-->
Quelle est l'ampleur de cet effet ? Le cas le plus élémentaire permet d'y répondre sous forme fermée. Supposons les images de la classe $c$ distribuées selon $\mathcal{N}(\boldsymbol{\mu}_c, s^2\mathbf{I})$, et schématisons l'ensemble des images par une gaussienne plus large $\mathcal{N}(\mathbf{0}, S^2\mathbf{I})$, avec $S^2 > s^2$. C'est l'hypothèse la plus forte de cette section, puisqu'un mélange de dix classes n'a rien d'une gaussienne ; mais c'est aussi celle qui rend tous les calculs exacts. Le logarithme d'une densité gaussienne étant quadratique, l'inclinaison des images propres, $\gamma \log p(\mathbf{x} \mid c) + (1 - \gamma) \log
p(\mathbf{x})$ à une constante près, est encore le logarithme d'une gaussienne. En regroupant ses termes quadratiques et linéaires, nous obtenons l'inverse de la variance $1/v$ ainsi que la moyenne :

<!--en:2cdbfb4e-->
L'inverse de la variance de la classe est compté $\gamma$ fois et celui de l'ensemble des images est retranché $\gamma - 1$ fois. Pour $\gamma > 1$, le résultat dépasse $1/s^2$ de $(\gamma - 1)(1/s^2 - 1/S^2) > 0$, et le facteur devant $\boldsymbol{\mu}_c$ est strictement supérieur à un : le guidage resserre la classe et l'écarte de la moyenne globale des images. En dimension un, avec $\mu_c = 1$, $s = 0.5$ et $S^2 = 2$, l'échelle $\gamma = 4$ réduit l'écart-type de la classe de 0,5 à 0,26 et déplace sa moyenne de 1 à 1,10. C'est, résumé en une formule, l'arbitrage entre variété et typicité.

<!--en:0fe954d4-->
L'échantillonneur guidé aboutit-il au moins à cette gaussienne plus étroite ? Non, et l'écart est considérable. En dimension un, la vitesse guidée de cet exemple est affine en $x$ à tout instant $t$, de sorte que l'EDO de flot de probabilité transporte une gaussienne sur une gaussienne, dont la moyenne et la variance s'intègrent exactement. Il s'avère que l'échantillonneur dépasse largement l'inclinaison statique elle-même : parti d'un bruit pur avec $\gamma = 4$, il termine avec une moyenne de 1,23 et un écart-type de 0,02 ; c'est une classe contractée plus de vingt fois, à moins d'un dixième de la largeur de la gaussienne inclinée.

<!--en:01b6eb13-->
La densité inclinée en $t = 0$ n'est pas la distribution que suit l'échantillonneur, parce que les densités inclinées en $t > 0$ n'en sont pas les versions bruitées, pas plus qu'elles ne sont celles d'aucune autre distribution propre. Une densité obtenue par ajout d'un bruit gaussien de variance $\sigma_t^2$ ne saurait présenter une courbure plus prononcée que le bruit lui-même : aucune valeur propre de $-\nabla^2 \log p_t$ ne dépasse $1/\sigma_t^2$ (la :numref:`sec_mdl-denoising-score-matching` en donne la démonstration). Sur le chemin linéaire, $\sigma_t = t$, et les deux gaussiennes demeurent gaussiennes, de variances $(1 - t)^2 s^2 + t^2$ et $(1 - t)^2 S^2 + t^2$. Le même calcul qu'en $t = 0$ montre que l'inclinaison viole cette borne au voisinage de $t = 1$ dès que $\gamma > S^2/(S^2 - s^2)$, ce qui vaut $8/7$ dans notre exemple. Pour $\gamma = 1.5$, la borne est franchie pour tout $t$ supérieur à 0,47 et, pour $\gamma = 4$, pour tout $t$ supérieur à 0,24 (exercice :exref:`ex_image-diffusion-gaussian-guidance`). Sur une grande partie de sa trajectoire, l'échantillonneur guidé suit donc des champs qui contractent l'espace plus fortement que ne le peut la moindre distribution bruitée, et cette attraction se cumule de pas en pas. L'annexe aboutit au même constat pour deux classes en dimension un (:numref:`sec_mdl-ddim-guidance`).

<!--en:c4e169c6-->
Puisque la difficulté se concentre à fort niveau de bruit, :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` y désactivent le guidage et ne guident que dans une plage intermédiaire de niveaux de bruit, conservant ainsi l'essentiel du gain en accord de classe au prix d'une perte moindre en variété ; l'exercice :exref:`ex_image-diffusion-guidance-interval` teste cette approche sur notre modèle. :citet:`Karras.Aittala.Kynkaanniemi.ea.2024` modifient quant à eux la référence : ils remplacent la prédiction non conditionnelle par une version plus petite ou moins entraînée du modèle conditionnel, dont les erreurs ressemblent à celles du modèle guidé, de sorte que l'extrapolation élimine les erreurs plutôt que la variété.

<!--en:6c1f8028-->
Tout cela reste coûteux. Chaque échantillon guidé ci-dessus a exigé cent évaluations du réseau, soit cinquante pas d'un lot doublé, et la chaîne à mille pas n'a fait guère mieux que cinquante pas. Déterminer jusqu'à quel point on peut réduire ce nombre d'évaluations fait l'objet de la :numref:`sec_diffusion-samplers`.

<!--en:30ac03ff-->
## Résumé

<!--en:50d58468-->
Un U-Net de débruitage associe des couches de goulot d'étranglement à basse résolution, qui capturent le contexte global en concentrant l'essentiel des paramètres pour une fraction des opérations arithmétiques, à des connexions de saut à pleine résolution qui préservent des contours spatiaux nets, tout en injectant des plongements de temps et de classe dans chaque bloc résiduel. Échantillonner à partir d'une moyenne mobile exponentielle (EMA) des poids réduit nettement la distance de Fréchet par rapport au dernier itéré d'Adam, tandis que la distance de Fréchet elle-même comporte un biais strictement positif à échantillon fini en $O(1/n)$ et doit toujours être interprétée à l'aune du plancher de référence mesuré entre deux ensembles réels disjoints de même taille $n$. Enfin, le dropout aléatoire d'étiquette entraîne les champs conditionnel et non conditionnel au sein d'un seul réseau afin que le guidage sans classifieur (CFG) $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing + \gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$ puisse piloter la génération : des échelles modérées ($\gamma \approx 1.25$) améliorent l'accord de classe sans dégrader la FD, alors que des échelles plus élevées ($\gamma > 1.5$) sacrifient la diversité des échantillons au profit de la typicité, car à fort bruit les scores inclinés contractent la variance plus brusquement que toute densité convoluée par un noyau gaussien.

<!--en:2294243a-->
## Exercices

<!--en:09f1c585-->
1. **Règles de guidage équivalentes.** Supposons que les deux vitesses du réseau soient exactes, de sorte que, d'après le dictionnaire de la :numref:`sec_diffusion-gaussian-paths`, ce soient des fonctions affines des scores $\nabla \log p_t(\mathbf{x} \mid c)$ et $\nabla \log p_t(\mathbf{x})$, et que le classifieur corresponde exactement à la probabilité a posteriori de classe $p_t(c \mid \mathbf{x})$ des images bruitées.
    1. Montrez que le guidage par classifieur de l':eqref:`eq_diffusion-classifier-guidance` à l'échelle $\gamma$ et le guidage sans classifieur de l':eqref:`eq_diffusion-cfg` à la même échelle $\gamma$ produisent la même vitesse guidée.
    1. Chaque cible du dictionnaire (le bruit, l'image propre, le score, $\mathbf{v}$ et la vitesse) est, à $(\mathbf{x}, t)$ fixé, une fonction affine $a(\mathbf{x}, t) + b(t)\, \hat{\mathbf{x}}_0$ de la moyenne a posteriori $\hat{\mathbf{x}}_0$. Montrez qu'appliquer la règle à l'une quelconque des cibles puis effectuer la conversion produit la même prédiction guidée que si vous l'appliquiez à n'importe quelle autre cible. Quelle propriété des poids $1 - \gamma$ et $\gamma$ cet argument utilise-t-il ?
    1. La règle resterait-elle identique pour toutes les cibles si un réseau prédisait $\hat{\mathbf{x}}_0$ tronqué à l'intervalle $[-1, 1]$ ?
   :exlabel:`ex_image-diffusion-equivalent-guidance`

<!--en:a99b47e4-->
1. [code] **Un classifieur d'images propres comme guide.** ● Le guidage par classifieur requiert un classifieur d'images bruitées, mais on peut également orienter la génération à l'aide d'un classifieur d'images propres appliqué à l'estimation de l'image propre fournie par le réseau.
    1. Indiquez l'exactitude du réseau de caractéristiques `cnn` sur des images de test bruitées en $\mathbf{x}_t$ aux instants $t \in \{0.25, 0.5, 0.75\}$ du chemin linéaire. En quoi ces valeurs d'exactitude expliquent-elles la nécessité d'un classifieur entraîné sur des images bruitées ?
    1. Utilisez plutôt la moyenne a posteriori $\hat{\mathbf{x}}_0(\mathbf{x}_t)$ de la prédiction non conditionnelle (`cfg(ema, c, 0.0)`) comme entrée du classifieur, et ajoutez $\gamma\, \nabla_{\mathbf{x}_t} \log p_{\textrm{cnn}}(c \mid \hat{\mathbf{x}}_0(\mathbf{x}_t))$ au score non conditionnel, converti en vitesse à l'aide du dictionnaire. Échantillonnez 1000 images pour $\gamma \in \{1, 3, 10\}$ avec 50 pas d'Euler.
    1. Évaluez les échantillons avec `fd_and_agreement`. L'accord de classe est désormais mesuré par le réseau même qui a guidé l'échantillonneur. Entraînez un second `d2l.FeatureCNN` avec une autre graine aléatoire et évaluez également les échantillons avec celui-ci. Que révèle cette comparaison quant à l'utilisation d'un même classifieur à la fois pour guider et pour évaluer ?
   :exlabel:`ex_image-diffusion-clean-classifier-guide`

<!--en:5d8c457d-->
1. [code] **Guidage sur un intervalle restreint.** :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` n'appliquent le guidage que dans un intervalle donné de niveaux de bruit et posent $\gamma = 1$ ailleurs. En mesurant le niveau de bruit par $\bar\sigma_t = \sigma_t / \alpha_t$, ils ont observé que $0.28 < \bar\sigma_t \leq 2.9$ donnait les meilleurs résultats pour l'un de leurs modèles sur ImageNet.
    1. Déterminez les instants $t$ du chemin linéaire pour lesquels $\bar\sigma_t$ vaut $0.28$ et $2.9$.
    1. Écrivez une variante de `cfg` qui n'applique l'échelle $\gamma$ que lorsque $t$ appartient à un intervalle donné. Pour $\gamma = 4$, calculez la FD et l'accord de classe sur 5000 échantillons lorsque le guidage est activé sur l'intervalle à fort bruit, l'intervalle intermédiaire ou l'intervalle à faible bruit, puis comparez ces résultats au guidage à chaque pas ainsi qu'au cas $\gamma = 1$.
    1. Quel intervalle explique l'essentiel du gain en accord de classe, et lequel explique l'essentiel de la hausse de la FD ? Reliez votre réponse à l'instant auquel un échantillon s'engage vers sa classe, étudié à l'exercice :exref:`ex_gaussian-paths-commitment-time` de la :numref:`sec_diffusion-integration`, ainsi qu'à la troisième ligne de la bande de prédictions de cette section. L'exercice :exref:`ex_mdl-score-matching-diffusion-flow-guidance-levels` de la :numref:`sec_mdl-score-matching-diffusion-flow` pose la même question pour deux classes en dimension un.
   :exlabel:`ex_image-diffusion-guidance-interval`

<!--en:b2ffc7b5-->
1. [code] **Connexions de saut.** Écrivez une variante de `UNet` dépourvue de ses deux connexions de saut, dans laquelle `up1` et `up0` ne reçoivent que les caractéristiques suréchantillonnées, de sorte que leurs largeurs d'entrée soient réduites à `2 * ch` et `ch`.
    1. Avant l'entraînement, prédisez à quels instants $t$ les connexions de saut jouent un rôle décisif et à quels instants leur effet est négligeable.
    1. Entraînez les deux réseaux pendant 5000 mises à jour. Sur 1000 images de test, calculez l'erreur quadratique de l'image propre induite par la vitesse de chaque réseau, $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \hat{\mathbf{u}}$, aux instants $t \in \{0.1, 0.3, 0.5, 0.7, 0.9\}$, et tracez les deux courbes.
    1. Comparez la FD de 5000 échantillons issus de chaque réseau. La courbe d'erreur de la question (b) permet-elle de prédire cet écart ?
   :exlabel:`ex_image-diffusion-skip-connections`

<!--en:556a8987-->
1. [code] **Seuillage de l'image prédite.** ● Sur le chemin linéaire, la vitesse guidée induit une image propre $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \tilde{\mathbf{u}}$. :citet:`saharia2022photorealistic` attribuent la saturation des échantillons observée aux grandes échelles de guidage à des prédictions $\hat{\mathbf{x}}_0$ qui sortent de la plage des données.
    1. Pour $\gamma \in \{1, 4, 16\}$, enregistrez à chaque pas d'Euler la fraction des pixels de $\hat{\mathbf{x}}_0$ situés hors de $[-1, 1]$ et tracez-la en fonction de $t$. À quel endroit du chemin la prédiction quitte-t-elle cette plage, et comment $\gamma$ modifie-t-il ce comportement ?
    1. Le *seuillage statique* écrête $\hat{\mathbf{x}}_0$ sur $[-1, 1]$ avant le pas ; le *seuillage dynamique* fixe, pour chaque image, $m$ au maximum entre $1$ et le 99,5e centile de $|\hat{\mathbf{x}}_0|$, écrête sur $[-m, m]$ puis divise par $m$. Réécrivez le pas d'Euler afin de construire la vitesse à partir d'une prédiction $\hat{\mathbf{x}}_0$ seuillée, et implémentez ces deux méthodes.
    1. Définissez la *saturation* d'un ensemble d'images comme la fraction de ses pixels égaux à $1$ après écrêtage. Comparez la saturation, la FD et l'accord de classe des trois échantillonneurs pour $\gamma \in \{4, 8, 16\}$.
   :exlabel:`ex_image-diffusion-thresholding`

<!--en:0281106a-->
1. **Guidage sur des classes gaussiennes.** ● Reprenez les classes gaussiennes de cette section : la classe $c$ distribuée selon $\mathcal{N}(\boldsymbol{\mu}_c, s^2 \mathbf{I})$ et l'ensemble des images selon $\mathcal{N}(\mathbf{0}, S^2 \mathbf{I})$ avec $S^2 > s^2$, bruitées le long du chemin linéaire.
    1. Établissez l'inverse de la variance et la moyenne de la gaussienne inclinée en $t = 0$ donnés dans le texte. Montrez ensuite qu'à tout instant $t$, le score guidé $\gamma \nabla \log p_t(\mathbf{x} \mid c) + (1 - \gamma) \nabla \log p_t(\mathbf{x})$ est le score d'une loi gaussienne, déterminez sa variance et montrez qu'elle passe sous $t^2$ au voisinage de $t = 1$ si et seulement si $\gamma > S^2/(S^2 - s^2)$.
    1. En dimension un, avec $\mu_c = 1$, $s^2 = 0.25$ et $S^2 = 2$, la vitesse guidée est affine en $x$ à tout instant $t$. Écrivez les EDO gouvernant la moyenne et la variance, intégrez-les à partir de $\mathcal{N}(0, 1)$ en $t = 0.999$ jusqu'à $t = 0$ pour $\gamma \in \{1, 2, 4\}$, et vérifiez le point final annoncé dans le texte pour $\gamma = 4$ (moyenne de 1,23 et écart-type de 0,02). Comparez chaque point final à la gaussienne inclinée en $t = 0$, et expliquez la différence à l'aide de la borne de courbure établie dans le texte.
    1. L'astuce de troncature de l'exercice :exref:`ex_conditional-biggan-s-truncation-trick` de la :numref:`sec_gan_conditional`, appliquée au générateur $\boldsymbol{\mu}_c + s \mathbf{z}$, ainsi que l'échantillonnage selon $p(\mathbf{x} \mid c)^{1/T}$ à une température $T < 1$, resserrent également la classe. Laquelle de ces trois méthodes déplace aussi la moyenne de la classe, et pourquoi ?
   :exlabel:`ex_image-diffusion-gaussian-guidance`

<!--en:9040a6a3-->
[Discussions](https://d2l.discourse.group/t/36822)

<!--en:9e3bef89-->
Architectures, évaluation et guidage en diffusion d'images<br>**U-Net multi-échelle · conditionnement temporel et par classe · poids EMA · distance de Fréchet et plancher en 1/n · guidage sans classifieur (CFG)**

<!--en:25e570af-->
::: {.slide title="Passer du plan 2D à la diffusion sur des images en dimension 784"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:22e08607-->
- **1. U-Net multi-résolution :** champ récepteur global $28 \times 28$ à fort bruit ($t \to 1$) et connexions de saut à pleine résolution à faible bruit ($t \to 0$).

<!--en:7427e074-->
- **2. Poids EMA et dropout d'étiquette :** l'EMA amortit le bruit de SGD par mini-lot ; un dropout aléatoire d'étiquette à $10\%$ entraîne les champs conditionnel et non conditionnel dans un seul réseau.

<!--en:1c29789e-->
- **3. FD étalonnée et guidage sans classifieur (CFG) :** évaluer $5{,}000$ échantillons par rapport au plancher réel contre réel en $1/n$, et extrapoler de $\mathbf{u}_\varnothing$ vers $\mathbf{u}_c$ à l'échelle $\gamma$.

<!--en:36c69910-->
::: {.slide title="Le U-Net de débruitage conditionné par le temps et la classe"}

<!--en:09abd9eb-->
[Architecture multi-résolution]{.kicker}

<!--en:86b2dd18-->
Un empilement de convolutions $3 \times 3$ à pleine résolution exigerait $14$ couches rien que pour qu'un pixel dispose d'un champ récepteur couvrant $28$ pixels. Le **U-Net** (Ronneberger et al., 2015 ; Ho et al., 2020) associe un contexte global grossier à des connexions de saut spatialement fines :

<!--en:bb4570c4-->
- **Hiérarchie encodeur-décodeur :** deux convolutions de pas 2 divisent deux fois la résolution par deux ($28 \times 28 \to 14 \times 14 \to 7 \times 7$) tout en doublant les canaux ($64 \to 128$), de sorte qu'un noyau $3 \times 3$ au goulot d'étranglement couvre l'essentiel de l'image.

<!--en:38d191d7-->
- **Connexions de saut à pleine résolution :** concaténer les cartes de caractéristiques de l'encodeur aux étages du décodeur préserve les contours nets que le goulot d'étranglement $7 \times 7$ flouterait.

<!--en:55215043-->
- **Conditionnement par bloc (`UNetBlock`) :** GroupNorm (8 groupes, évitant tout mélange entre niveaux de bruit au sein d'un lot) + SiLU + conv $3 \times 3$, ajoutant une projection linéaire du plongement temps-classe sous forme de biais par canal.

<!--en:98d1d8d2-->
::: {.slide title="Où résident les paramètres face à où sont dépensés les FLOP" layout="tight"}

<!--en:4c8ebbdd-->
[Profil matériel et calculatoire du U-Net]{.kicker}

<!--en:10657333-->
- **La basse résolution détient la capacité :** les étages $14 \times 14$ et $7 \times 7$ regroupent **$80\%$ des $1.20\text{M}$ de paramètres** ($38\%$ dans le goulot $7 \times 7$ pour à peine $8\%$ du calcul).

<!--en:0fe553bc-->
- **La pleine résolution domine l'arithmétique :** les blocs $28 \times 28$ ne contiennent que $18\%$ des poids mais absorbent **$57\%$ des $266\text{M}$ de MAC** (environ $15\times$ plus de calcul par poids qu'en $7 \times 7$).

<!--en:5df76a3a-->
::: {.slide title="Où résident les paramètres face à où sont dépensés les FLOP (code)" layout="tight"}

<!--en:4c8ebbdd-2-->
[Profil matériel et calculatoire du U-Net]{.kicker}

<!--en:98dd7f3c-->
::: {.slide title="Conditionnement conjoint par dropout aléatoire d'étiquette"}

<!--en:0c4b2635-->
[Un seul réseau, deux champs de vecteurs]{.kicker}

<!--en:25d3f0c2-->
- **Jeton d'étiquette nulle ($\varnothing = 10$) :** dans chaque mini-lot de $128$ images, $10\%$ des étiquettes de classe sont remplacées aléatoirement par $\varnothing = 10$, ligne 11 d'une table de plongement de taille $11 \times$ `emb_dim`.

<!--en:f9592cff-->
- **Représentation partagée :** un unique U-Net apprend simultanément la vitesse conditionnelle par classe $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, c)$ ($90\%$) et la vitesse non conditionnelle $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$ ($10\%$) sans aucun paramètre supplémentaire.

<!--en:6b50668d-->
::: {.slide title="Coût d'entraînement face au coût d'échantillonnage en diffusion d'images"}

<!--en:7d5862c2-->
[Dynamique d'entraînement et budget de calcul]{.kicker}

<!--en:fe621354-->
Entraînement du U-Net à $1.2\text{M}$ de paramètres avec Adam ($\text{lr} = 10^{-3}$, taille du lot $128$, demi-vie EMA de $1{,}000$) pendant $15{,}000$ mises à jour :

<!--en:7e73cb0f-->
- **Convergence rapide vers le plancher de vitesse :** l'erreur quadratique moyenne par pixel sur la vitesse chute de $\approx 0.50$ à $\approx 0.20$ dès les $1{,}000$ premiers pas avant de plafonner au plancher de variance conditionnelle.

<!--en:24926406-->
- **Pourquoi l'échantillonnage peut coûter plus cher que l'entraînement :** $15{,}000$ mises à jour traitent $1.92\text{M}$ d'images d'entraînement ($\approx 5.8\text{M}$ de passes équivalentes avant), tandis que la génération des bancs d'évaluation de $5{,}000$ images de cette section exige **$\approx 20\text{M}$ d'évaluations du U-Net** ($3.5\times$ l'arithmétique de l'entraînement).

<!--en:25db1b55-->
::: {.slide title="Génération de vêtements conditionnée par la classe en 50 pas"}

<!--en:9f10895f-->
[Échantillons de l'EDO par Euler]{.kicker}

<!--en:bf08903e-->
L'intégration du champ de vitesse du U-Net EMA en $50$ pas d'Euler (`ode_sample` sur le chemin linéaire) génère $40$ vêtements conditionnés par leur classe (une classe par colonne) :

<!--en:70b9faee-->
::: {.slide title="Trajectoire du grossier au fin : la forme tôt, les détails tard"}

<!--en:8ab5eb2b-->
[Inspecter l'image propre implicite au fil du temps]{.kicker}

<!--en:365fdf67-->
La vitesse détermine une moyenne a posteriori d'image propre $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbf{x}_t - t\,\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, c)$ ; comparer le bruitage direct (lignes 1 et 2) à une trajectoire inverse en 50 pas (ligne 3) révèle à quel moment la structure se fige :

<!--en:cb3268f5-->
- **Au bruit pur ($t = 1.0$) :** ne connaissant que l'étiquette *« bottine »*, la prédiction optimale au sens des moindres carrés $\hat{\mathbf{x}}_0$ est la bottine moyenne floue de la classe ($\textrm{RMS} = 0.07$ par rapport à la moyenne de classe).

<!--en:e64aeea2-->
- **La silhouette se fixe dès $t = 0.6$ :** alors même que l'état $\mathbf{x}_{0.6}$ contient encore $60\%$ de bruit gaussien, $\hat{\mathbf{x}}_0$ a déjà verrouillé la silhouette finale de l'échantillon ($\textrm{RMS} \le 0.14$ par rapport à l'échantillon achevé en $t = 0$).

<!--en:f8ee7c61-->
- **Étapes tardives ($t < 0.4$) :** affinent les contours haute fréquence, les ombrages et la texture.

<!--en:5de347cc-->
::: {.slide title="Moyenne mobile exponentielle (EMA) des poids du modèle"}

<!--en:98c991a7-->
[Stabiliser les itérés du gradient stochastique]{.kicker}

<!--en:e5f7e7a0-->
- **Paramétrisation par demi-vie ($n_{1/2} = 1{,}000$) :** les poids datant de $1{,}000$ mises à jour pèsent moitié moins que l'itéré courant ($\beta_{\textrm{EMA}} \approx 0.9993$), amortissant les fluctuations aléatoires des mini-lots $(t, \boldsymbol\epsilon)$.

<!--en:18509400-->
- **Adapter $n_{1/2}$ au budget :** une demi-vie trop courte conserve le bruit de SGD ; trop longue, elle retient des poids initiaux sous-entraînés.

<!--en:31317eb0-->
::: {.slide title="Évaluer des distributions d'échantillons : la distance de Fréchet"}

<!--en:41fe8f78-->
[Distance de Wasserstein-2 dans les caractéristiques d'un classifieur]{.kicker}

<!--en:2fbbd520-->
La distance euclidienne dans l'espace des pixels échoue à mesurer la qualité perceptuelle (décaler une basket de 2 pixels engendre une énorme erreur $L_2$). La **distance de Fréchet (FD)** (Heusel et al., 2017) ajuste deux gaussiennes $\mathcal{N}(\boldsymbol\mu_p, \boldsymbol\Sigma_p)$ et $\mathcal{N}(\boldsymbol\mu_q, \boldsymbol\Sigma_q)$ aux caractéristiques de dimension $128$ extraites par un classifieur dédié au domaine (`FeatureCNN`, environ $93\%$ d'exactitude en test) :

<!--en:75b2886b-->
::: {.slide title="Étalonner la FD : le plancher en 1/n à échantillon fini" layout="tight"}

<!--en:3d3b2cd3-->
[Pourquoi les valeurs brutes de FD exigent une échelle de référence]{.kicker}

<!--en:041cac57-->
- **Pourquoi des ensembles réels disjoints obtiennent un score $> 0$ :** les covariances empiriques fluctuent en $O(1/\sqrt{n})$, créant un biais positif en $+O(1/n)$ à travers le terme $(\boldsymbol\Sigma_p^{1/2}\boldsymbol\Sigma_q\boldsymbol\Sigma_p^{1/2})^{1/2}$.

<!--en:32be8d4e-->
- **Deux règles d'or :** (1) ne jamais comparer des FD calculées sur des tailles d'échantillon $n$ différentes (le plancher réel est divisé par $5\times$, passant de $0.87$ pour $n = 1{,}000$ à $0.17$ pour $n = 5{,}000$) ; (2) ignorer les écarts inférieurs au bruit inter-graines ($\pm 0.05$ pour $n = 5{,}000$).

<!--en:e3c3ff6f-->
::: {.slide title="Étalonner la FD : le plancher en 1/n à échantillon fini (code)" layout="tight"}

<!--en:3d3b2cd3-2-->
[Pourquoi les valeurs brutes de FD exigent une échelle de référence]{.kicker}

<!--en:06e62637-->
::: {.slide title="Ablation appariée : poids EMA face à la chaîne à 1000 étapes"}

<!--en:998be979-->
[Mesurer l'apport de l'EMA et du nombre de pas sur un bruit partagé]{.kicker}

<!--en:233c1a32-->
Sur trois tirages partagés de $5{,}000$ tenseurs de bruit : 50 pas d'Euler sur les poids EMA (`ema`) et sur le dernier itéré brut (`net`), face à 1000 étapes ancestrales VP (via `make_pred`) :

<!--en:1b1b39f0-->
- **L'EMA procure un gain net d'environ $\approx +0.5$ en FD :** sur chaque tirage, les poids finaux bruts obtiennent $\approx 1.3$–$1.5$ contre $\approx 0.8$ pour l'EMA, tandis que l'EMA ne fluctue que de $\pm 0.02$ d'une graine de bruit à l'autre.

<!--en:5cb91fc9-->
- **La chaîne ancestrale à 1000 étapes gagne $\approx 0.15$ en FD :** atteint $\approx 0.65$ de FD pour **$20\times$ le coût de calcul** de 50 pas d'Euler (motivant l'étude des solveurs rapides d'ordre supérieur de §{sec_diffusion-samplers}).

<!--en:f51c25ee-->
::: {.slide title="Formule de Bayes sur les scores et guidage par classifieur"}

<!--en:1d6f8365-->
[Orienter la génération vers une classe]{.kicker}

<!--en:e2747968-->
Comment pousser les échantillons plus fortement vers la classe $c$ que ne le fait la distribution conditionnelle standard $p_t(\mathbf{x} \mid c)$ ? Écrire la formule de Bayes au niveau de bruit $t$, $p_t(\mathbf{x} \mid c) = p_t(\mathbf{x})\,p_t(c \mid \mathbf{x}) / p(c)$, puis appliquer $\nabla_{\mathbf{x}} \log(\cdot)$ élimine la probabilité a priori $p(c)$ :

<!--en:1a255709-->
- **Guidage par classifieur (Dhariwal et Nichol, 2021) :** amplifie le gradient de log-vraisemblance d'un classifieur externe sensible au bruit $p_{\boldsymbol\phi}(c \mid \mathbf{x}, t)$ par une **échelle de guidage** $\gamma \ge 0$ :
  $$\tilde{\mathbf{s}}(\mathbf{x}, t, c) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) + \gamma\,\nabla_{\mathbf{x}} \log p_{\boldsymbol\phi}(c \mid \mathbf{x}, t)$$

<!--en:63c46422-->
- **Limite du guidage par classifieur externe :** impose d'entraîner séparément un classifieur conditionné par le bruit $p_{\boldsymbol\phi}(c \mid \mathbf{x}_t, t)$ sur tout $t \in [0, 1]$, et remonter $\nabla_{\mathbf{x}} \log p_{\boldsymbol\phi}$ peut exploiter des directions antagonistes du classifieur.

<!--en:4d6090d8-->
::: {.slide title="Guidage sans classifieur (CFG) : orientation implicite"}

<!--en:bc98af52-->
[Éliminer le classifieur externe]{.kicker}

<!--en:d5b0bfed-->
- **Gradient implicite du classifieur par Bayes (Ho et Salimans, 2022) :** inverse la formule de Bayes de sorte que $\nabla_{\mathbf{x}}\log p_t(c \mid \mathbf{x}) = \mathbf{s}_c(\mathbf{x}, t) - \mathbf{s}_\varnothing(\mathbf{x}, t)$.

<!--en:e3a4437b-->
- **Invariance universelle dans le dictionnaire :** comme $(1 - \gamma) + \gamma = 1$, exactement la même extrapolation linéaire s'applique à l'identique aux prédictions de $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol\epsilon}$, $\hat{\mathbf{v}}$, du score et de la vitesse.

<!--en:4726b46f-->
::: {.slide title="Géométrie et implémentation par lots du CFG"}

<!--en:ae0c2513-->
[Extrapolation au-delà de la moyenne conditionnelle]{.kicker}

<!--en:0cb15296-->
Pour $\gamma > 1$, $\hat{\mathbf{x}}_0^\gamma = \hat{\mathbf{x}}_0^\varnothing + \gamma(\hat{\mathbf{x}}_0^c - \hat{\mathbf{x}}_0^\varnothing)$ extrapole au-delà de la moyenne a posteriori de la classe :

<!--en:bf8f983a-->
- **Lot doublé à chaque pas :** pour $\gamma \neq 1$, `cfg` concatène $[\mathbf{x}, \mathbf{x}]$ avec les étiquettes $[c, \varnothing]$, doublant le coût de calcul par pas ($100$ passes de U-Net pour $50$ pas d'Euler).

<!--en:175d3d29-->
::: {.slide title="Compromis du guidage : diversité contre typicité"}

<!--en:960e6173-->
[5000 échantillons par échelle de guidage γ, bruit partagé]{.kicker}

<!--en:31495441-->
Le guidage échange la couverture de la distribution (FD) contre le respect de la classe :

<!--en:d678f042-->
- **$\gamma = 0$ :** accord au niveau du hasard (10 %), FD proche de $2.7$.

<!--en:1f1e380d-->
- **$\gamma \approx 1$ :** FD minimale (environ $0.8$) ; accord proche de $90\%$, voisin des $93\%$ atteints par le réseau de caractéristiques sur les images de test réelles.

<!--en:96589553-->
- **$\gamma \ge 3$ :** accord supérieur à $99\%$, mais la FD monte à $4$–$6$ à mesure que les échantillons s'effondrent sur des prototypes de classe.

<!--en:084d5e4a-->
::: {.slide title="Visualiser le régime non conditionnel (γ = 0) face au régime guidé (γ = 4)" layout="tight"}

<!--en:41a539e2-->
[Prototypes canoniques contre échantillons ambigus]{.kicker}

<!--en:96ef21b9-->
Les $40$ mêmes bruits initiaux en $\gamma = 0$ (à gauche) et $\gamma = 4$ (à droite) montrent pourquoi un $\gamma$ élevé est souvent préféré malgré une FD dégradée :

<!--en:b5cc4ca2-->
::: {.slide title="Diagnostiquer la dégradation de la FD en régime non conditionnel (γ = 0)" layout="code"}

<!--en:f267ca21-->
[Déséquilibre des classes contre qualité intra-classe]{.kicker}

<!--en:6ba71050-->
Pourquoi la FD non conditionnelle ($\gamma = 0$, $\mathrm{FD} \approx 2.75$) est-elle plus de trois fois supérieure à la FD conditionnelle ($\gamma = 1$, $\mathrm{FD} \approx 0.82$) ? Test de l'hypothèse d'un biais dans les proportions de classes :

<!--en:c773f584-->
- **Le déséquilibre des classes explique moins d'un sixième de l'écart :** bien que $\gamma = 0$ surproduise des pulls ($13\%$–$14\%$) et sous-produise des sandales ($6\%$–$7\%$), rééchantillonner $5{,}000$ images réelles selon cet histogramme biaisé n'augmente la FD réelle que de $0.2$–$0.3$ (de $0.19$ à $0.4$–$0.5$).

<!--en:4d2c2f69-->
- **La cause véritable (plus des cinq sixièmes de l'écart) :** entraîné sur seulement $10\%$ des mini-lots sans indice de classe, $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$ produit davantage de vêtements hybrides et ambigus, et ses erreurs entrent dans chaque pas guidé avec le poids $(1 - \gamma)$.

<!--en:e7b6226a-->
::: {.slide title="Théorie : pourquoi les trajectoires d'EDO guidées dépassent l'inclinaison"}

<!--en:5394b5a0-->
[Analyse exacte sur des classes gaussiennes]{.kicker}

<!--en:18771401-->
- **Inclinaison statique face au dépassement dynamique de l'EDO ($\mu_c = 1, s = 0.5, S^2 = 2, \gamma = 4$) :**
  - En $t = 0$, la densité inclinée statique $\tilde{p}_0 \propto p_0^{1-\gamma}p_0(\cdot \mid c)^\gamma$ réduit la largeur d'un facteur $2\times$ ($0.50 \to 0.26$) et décale la moyenne à $1.10$.
  - L'intégration de l'EDO guidée de $t = 1 \to 0$ contracte la largeur **d'environ $23\times$ jusqu'à $0.02$** et décale la moyenne à $1.23$.

<!--en:14115144-->
::: {.slide title="Pourquoi le guidage à fort bruit viole la borne de courbure"}

<!--en:b9009d37-->
[Incohérence du chemin et remèdes récents]{.kicker}

<!--en:7561e99f-->
- **Plafond de courbure d'une convolution gaussienne :** toute densité marginale valide $p_t = p_0 * \mathcal{N}(\mathbf{0}, \sigma_t^2\mathbf{I})$ vérifie $-\nabla^2\log p_t(\mathbf{x}) \preceq (1/\sigma_t^2)\mathbf{I}$.

<!--en:6dc208c6-->
- **Violation à fort bruit :** pour $\gamma > S^2/(S^2 - s^2) = 8/7$, la précision guidée $1/v_t$ dépasse $1/t^2$ près de $t = 1$ (violant la borne sur tout $t \in (0.24, 1]$ en $\gamma = 4$).

<!--en:3920e360-->
- **Remèdes modernes :** n'appliquer $\gamma > 1$ que sur un **intervalle de guidage** intermédiaire (Kynkäänniemi et al., 2024) ou recourir à l'**autoguidage** par rapport à un modèle conditionnel plus faible (Karras et al., 2024).

<!--en:7ce32aa6-->
::: {.slide title="Vérification des acquis : champs récepteurs, planchers de FD et CFG"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:31f6717f-->
Vérifier la maîtrise de l'architecture U-Net, de l'étalonnage de la distance de Fréchet et du guidage sans classifieur :

<!--en:4574e17f-->
1. **Sous-échantillonnage du U-Net et champ récepteur :** chaque convolution $3 \times 3$ élargit le champ récepteur d'un pixel de $2$ pixels ($1 + 2k$ après $k$ couches). Combien de couches $k$ faut-il pour couvrir $28$ pixels à pleine résolution par rapport au goulot d'étranglement $7 \times 7$ ?

<!--en:f1e25516-->
2. **Comparaison de FD pour différentes tailles d'échantillon :** le modèle A obtient $\mathrm{FD} = 0.85$ sur $n = 1{,}000$ images ; le modèle B obtient $\mathrm{FD} = 0.80$ sur $n = 5{,}000$ images (avec le même `FeatureCNN`). Quel modèle est le plus proche de la distribution réelle ?

<!--en:f5d5ea52-->
3. **Calcul de guidage gaussien :** pour une classe $\mathcal{N}(1, 0.5^2)$ au sein de $\mathcal{N}(0, 2)$ à l'échelle de guidage $\gamma = 2$, quelles sont la variance inclinée statique $v$, l'écart-type $\sqrt{v}$ et la moyenne ?

<!--en:557b98b6-->
**Réponses :**

<!--en:164913dd-->
1. En $28 \times 28$, $1 + 2k \ge 28 \implies \mathbf{k = 14}$ couches. En $7 \times 7$ (où chaque site couvre un patch $4 \times 4$), $1 + 2k \ge 7 \implies \mathbf{k = 3}$ couches.

<!--en:86297328-->
2. **Le modèle A est nettement meilleur :** pour $n = 1{,}000$, le plancher de référence réel-contre-réel vaut $\approx 0.87$, si bien que le modèle A ($0.85$) est indiscernable des données réelles. Pour $n = 5{,}000$, le plancher réel tombe à $\approx 0.17$, de sorte que le modèle B ($0.80$) se situe près de $5\times$ au-dessus du plancher.

<!--en:5ca8b4f9-->
3. $1/v = \gamma/s^2 - (\gamma - 1)/S^2 = 2/0.25 - 1/2 = 7.5 \implies v = 2/15 \approx 0.133$ (**largeur $\sqrt{v} \approx \mathbf{0.37} < 0.5$**), et **$\text{mean} = \gamma v / s^2 = 2(2/15)/0.25 \approx \mathbf{1.07} > 1$**.

<!--en:3da1e225-->
::: {.slide title="Résumé : diffusion d'images, évaluation et guidage"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:70902993-->
| Composant | Mécanisme / Formule | Résultat quantitatif sur Fashion-MNIST | Recommandation pratique |

<!--en:335f1564-->
| **U-Net de débruitage** | Encodeur-décodeur $28 \to 14 \to 7$ + connexions de saut | $80\%$ des paramètres à basse rés. ; $57\%$ des MAC en $28 \times 28$ | Concentrer les canaux à basse résolution ; utiliser GroupNorm |

<!--en:01ea7032-->
| **EMA des poids** | $\bar{\boldsymbol\theta} \leftarrow \bar{\boldsymbol\theta} + (1 - 2^{-1/n_{1/2}})(\boldsymbol\theta - \bar{\boldsymbol\theta})$ | Réduit la FD de **$0.4$–$0.6$** par rapport au dernier itéré | Toujours échantillonner avec les poids EMA ($n_{1/2} \approx 10^3$–$10^4$) |

<!--en:b4ea6e86-->
| **Distance de Fréchet (FD)** | $\|\boldsymbol\mu_p - \boldsymbol\mu_q\|^2 + \operatorname{tr}(\boldsymbol\Sigma_p + \boldsymbol\Sigma_q - 2(\boldsymbol\Sigma_p^{1/2}\boldsymbol\Sigma_q\boldsymbol\Sigma_p^{1/2})^{1/2})$ | Le plancher réel chute de $5\times$, de $0.87$ ($1\text{k}$) à $0.17$ ($5\text{k}$) | Toujours indiquer la taille $n$ et le plancher réel-contre-réel |

<!--en:6cf6f186-->
| **Dropout d'étiquette** | Remplacer l'étiquette $c \leftarrow \varnothing$ avec $p_{\textrm{drop}} = 0.1$ | Entraîne conjointement $\mathbf{u}_c$ ($90\%$) et $\mathbf{u}_\varnothing$ ($10\%$) | $p_{\textrm{drop}} \in [0.1, 0.2]$ suffit pour la référence non conditionnelle |

<!--en:917d3a02-->
| **Guidage sans classifieur** | $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing + \gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$ | $\gamma = 1.25$ porte l'accord de $89\% \to 94\%$ à FD stable | $\gamma \approx 1.25$ modéré pour la FD ; $\gamma > 2$ pour la typicité |
