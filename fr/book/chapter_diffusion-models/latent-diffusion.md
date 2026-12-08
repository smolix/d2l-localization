<!--en:15ae8a37-->
# Diffusion latente et transformeurs

<!--en:d62ada5c-->
Exécuter un modèle de diffusion directement dans l'espace des pixels impose d'évaluer le réseau de débruitage sur chaque pixel à chaque pas d'échantillonnage. Si des images en niveaux de gris de taille $28 \times 28$ ne contiennent que $784$ valeurs, une photographie RVB de $512 \times 512$ en compte $786{,}432$, et, comme l'a montré la :numref:`subsec_diffusion-design-space-scales`, la plupart de ces dimensions de haute fréquence portent des textures fines imperceptibles à l'œil. La *diffusion latente* :cite:`Rombach.Blattmann.Lorenz.ea.2022` dissocie la compression perceptuelle de la génération sémantique : un autoencodeur variationnel comprime d'abord chaque image en une grille spatiale de plus faible dimension composée de *variables latentes*, puis le modèle de diffusion s'entraîne et échantillonne dans cet espace latent pour une fraction des opérations en virgule flottante (FLOP) par pas, en n'exécutant le décodeur qu'une seule fois par échantillon généré.

<!--en:7c154fd2-->
Une seconde évolution architecturale remplace le U-Net convolutif par un *transformeur de diffusion* (diffusion transformer, DiT) :cite:`Peebles.Xie.2023`, qui traite l'image ou la grille latente comme une séquence de jetons (tokens) de patchs modulés par une normalisation adaptative de couche (`adaLN-Zero`). Dans cette section, nous entraînons un autoencodeur convolutif régularisé par divergence KL sur Fashion-MNIST, appliquons le flow matching en vitesse sur ses représentations latentes de taille $7 \times 7 \times 4$, diagnostiquons le compromis entre distorsion du décodeur et modélisabilité de l'espace latent :cite:`Dieleman.2025`, puis comparons les architectures U-Net et DiT à différentes échelles de calcul.

<!--en:6a9d3aa9-->
## Compression perceptuelle

<!--en:f46e8f27-->
### Le coût des pixels

<!--en:90d14b59-->
Chaque pas d'échantillonnage évalue le réseau sur l'image entière. Une convolution applique son noyau en chaque pixel, de sorte que le coût d'un U-Net croît linéairement avec le nombre de pixels ; l'attention compare chaque position à toutes les autres, si bien que son coût croît comme le carré de ce nombre. Une image couleur de $512 \times 512$ renferme $512 \cdot 512 \cdot 3 = 786{,}432$ nombres, et un échantillonneur à cinquante pas sollicite chacun d'eux cinquante fois. Or la plupart de ces nombres ne décrivent que des détails fins. Exprimons une image dans une base de Fourier : le nombre de fréquences inférieures ou égales à $k$ cycles par image croît comme $k^2$, de sorte que l'essentiel des coordonnées appartient aux hautes fréquences, alors que dans la :numref:`subsec_diffusion-design-space-scales` la puissance spectrale des images de Fashion-MNIST chutait de trois ordres de grandeur entre un et quatorze cycles par image. Ces nombreuses coordonnées fines ne portent qu'une infime part de l'énergie de l'image.

<!--en:eab3eae3-->
La théorie débit-distorsion nous fournit le vocabulaire approprié pour décider de ce qu'il convient d'écarter : pour chaque niveau de distorsion, la fonction débit-distorsion indique le nombre minimal de bits par image qu'exige un code (:numref:`subsec_mdl-rate-distortion`). Savoir quels bits échappent à l'observateur relève toutefois de la perception humaine et non de l'erreur quadratique, et :citet:`Rombach.Blattmann.Lorenz.ea.2022` y ont répondu par l'observation : un modèle de vraisemblance d'images naturelles consacre la majeure partie de son budget de bits à l'extrémité de faible distorsion de la courbe, sur des détails que personne ne perçoit. Ils confient donc cette *compression perceptuelle* à un autoencodeur, et réservent la *compression sémantique* – la modélisation de ce que montre l'image – au modèle de diffusion. L'autoencodeur de Stable Diffusion projette ainsi une image de $512 \times 512 \times 3$ sur une représentation latente de $64 \times 64 \times 4$, soit 48 fois moins de nombres. Chaque pas de diffusion opère sur cette représentation latente, et le décodeur ne s'exécute qu'une fois par échantillon.

<!--en:147e8a54-->
Qu'est-ce qui caractérise une bonne représentation latente ? Elle doit conserver assez d'information pour que le décodeur restitue fidèlement l'image, tout en demeurant facile à apprendre pour le modèle de diffusion – deux exigences antagonistes, puisqu'un code latent qui mémoriserait chaque pixel reconstruirait l'image à la perfection mais serait tout aussi difficile à modéliser que les pixels eux-mêmes. :citet:`Dieleman.2025` distingue les trois grandeurs de cet arbitrage : le *débit* (rate) mesure le nombre de valeurs de la représentation latente, la *distorsion* quantifie ce que perd le décodeur, et la *modélisabilité* (modelability) exprime la qualité qu'atteint un modèle génératif entraîné sur ces variables latentes. Notre autoencodeur comprime 784 valeurs en une grille $7 \times 7$ à quatre canaux, soit un débit de 196 nombres (:numref:`fig_diffusion-latent-pipeline`).

<!--en:77f4f66a-->
![Diffusion latente. L'encodeur projette une image vers une représentation latente plus compacte, le modèle de diffusion s'entraîne et échantillonne dans cet espace latent, puis le décodeur reconvertit la représentation latente échantillonnée en image. En haut : l'autoencodeur de cette section, passant de $28 \times 28 \times 1$ (784 valeurs) à $7 \times 7 \times 4$ (196). En bas : celui de Stable Diffusion, passant de $512 \times 512 \times 3$ (786 432) à $64 \times 64 \times 4$ (16 384).](../img/mdl-diffusion-latent-pipeline.svg)

<!--en:add4c25c-->
### L'autoencodeur

<!--en:e8fc9287-->
La modélisabilité étant la moins intuitive des trois grandeurs, précisons ce qu'un modèle de diffusion attend d'une représentation latente. Il lui faut une échelle connue, sur laquelle est étalonné le bruit du chemin gaussien ; l'absence de valeurs aberrantes isolées ; et la propriété que des codes latents voisins se décodent en images similaires, afin qu'un point latent légèrement imprécis donne malgré tout une image plausible. Un autoencodeur entraîné uniquement à reconstruire ne garantit rien de tout cela : rien ne l'empêche de stocker ses codes à une échelle de mille, ni de décoder deux codes voisins en une chaussure et une chemise.

<!--en:d40c20e7-->
L'autoencodeur variationnel :cite:`Kingma.Welling.2014` apporte une réponse simultanée à ces trois besoins. L'encodeur prédit une moyenne $\boldsymbol\mu$ et un écart-type $\mathbf{s}$ pour chacune des 196 coordonnées latentes, le code latent est tiré selon $\mathbf{z} = \boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi$ où $\boldsymbol\xi$ suit une loi normale centrée réduite, et le décodeur transforme $\mathbf{z}$ en une reconstruction $\hat{\mathbf{x}}$. La perte ajoute à l'erreur de reconstruction un terme rappelant chaque coordonnée latente vers une loi normale centrée réduite :

<!--en:b35f2e80-->
Cette somme n'est autre que la divergence de Kullback-Leibler $D_{\mathrm{KL}}\big(\mathcal{N}(\boldsymbol\mu, \mathrm{diag}(\mathbf{s}^2))
\,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I})\big)$, le terme de régularisation de la borne inférieure de l'évidence (:numref:`sec_mdl-latent-em-elbo`), dont $\beta$ est le poids (à ne pas confondre avec les $\beta_k$ du calendrier de bruit). Au regard de nos trois exigences, cette pénalité remplit un double office : en attirant chaque $\mu_j$ vers zéro et chaque $s_j$ vers un, elle fixe l'échelle et pénalise les valeurs aberrantes ; en tirant $\mathbf{z}$ avec un bruit d'amplitude $\mathbf{s}$ durant l'entraînement, elle expose le décodeur à des codes qui fluctuent d'environ $\mathbf{s}$, l'obligeant à les décoder de manière cohérente, ce qui répond à la troisième exigence.

<!--en:e4dd6f0c-->
L'intensité de cet effet dépend du choix de $\beta$. Avec $\beta = 10^{-4}$, la valeur retenue ici, la reconstruction garde la priorité : ce poids suffit à fixer l'échelle et à empêcher le bruit de l'encodeur de s'effondrer vers zéro, mais il demeure bien trop faible pour contraindre des représentations latentes voisines à se décoder de façon semblable. Reste à savoir si cela nuit réellement à la génération, ce que nous mesurerons plus loin.

<!--en:64af9974-->
Les autoencodeurs des systèmes à grande échelle y ajoutent d'autres ingrédients. Ils sont le plus souvent entraînés avec un critique évaluant des patchs d'image et avec une perte perceptuelle, car l'erreur quadratique moyenne les textures plausibles en un flou uniforme (:numref:`sec_gan_beyond`) ; un autoencodeur récent de grande taille, ViTok-v2, a toutefois abandonné le critique au profit d'une perte perceptuelle fixe lors du passage à l'échelle :cite:`Hansen-Estruch.Chen.Ramanujan.ea.2026`. Le nôtre n'a besoin ni de l'un ni de l'autre, puisqu'il conserve le quart des valeurs d'une petite image en niveaux de gris sur fond noir, là où celui de Stable Diffusion n'en retient qu'un quarante-huitième d'une photographie couleur. D'autres autoencodeurs quantifient la représentation latente en jetons discrets :cite:`Esser.Rombach.Ommer.2021,Chang.Zhang.Jiang.ea.2022`, produisant un code borné sans échelle à calibrer, directement exploitable par la diffusion masquée (:numref:`sec_diffusion-discrete`).

<!--en:e00a796f-->
Notre autoencodeur empile les blocs résiduels du U-Net, dépourvus de plongement (embedding) temporel, aux largeurs 64 et 128 ; son encodeur divise deux fois la résolution par deux jusqu'à une grille $7 \times 7$ fournissant une moyenne et une log-variance par canal latent, et son décodeur en reproduit la structure en miroir.

<!--en:2e80b005-->
Nous l'entraînons pendant 20 000 mises à jour à l'aide de `d2l.train_regression` (:numref:`sec_diffusion-denoising`), qui applique Adam à une fonction de perte et renvoie le modèle entraîné, une moyenne mobile de ses poids ainsi que l'historique des pertes. Le taux d'apprentissage décroissant jusqu'à zéro selon un profil cosinus, il n'est pas nécessaire de moyenner les poids finaux. Un mot sur le coût de calcul avant de commencer : cette section entraîne deux autoencodeurs et quatorze modèles de diffusion pendant 20 000 mises à jour chacun, ce qui représente environ une heure et demie de calcul sur un GPU RTX 4090, et beaucoup plus sur processeur (CPU).

<!--en:1cc1ca62-->
La première ligne affiche huit images de test, et la seconde la sortie du décodeur évaluée sur leurs moyennes latentes.

<!--en:97f0e3e5-->
Les reconstructions se distinguent à peine des originaux. Pour les quantifier, nous utilisons la distance de Fréchet (FD) de la :numref:`sec_diffusion-images`, c'est-à-dire la distance entre les lois gaussiennes ajustées aux caractéristiques extraites de deux ensembles d'images par un petit classifieur, `d2l.FeatureCNN`. Deux ensembles d'images réelles différant eux aussi sous l'effet de l'échantillonnage, nous affichons en guise de *plancher* la FD mesurée entre deux sous-ensembles disjoints de 5000 images de test. Toutes les FD de cette section portent sur 5000 images ; avec 1000 images, ce plancher serait environ cinq fois plus élevé (:numref:`subsec_diffusion-fd-reference`).

<!--en:1e0ba686-->
À l'aide de `fd`, nous encodons et décodons maintenant par lots les 5000 images de test restantes `X_test[5000:]` afin de mesurer simultanément l'erreur quadratique de reconstruction par pixel et la distance de Fréchet de reconstruction `fd_rec` :

<!--en:03882441-->
Les reconstructions obtiennent une FD comprise entre 0,6 et 0,8 face au plancher de 0,17 pour une erreur quadratique d'environ 0,004 par pixel. Cette valeur mesure la distorsion de l'autoencodeur, mais aussi le score qu'obtiendrait un modèle latent parfait : si le modèle de diffusion tirait des représentations latentes suivant exactement la loi produite par l'encodeur, le décodeur les transformerait en de telles reconstructions, au léger bruit de l'encodeur près. Tous les modèles latents ci-dessous seront évalués à l'aune de cette valeur. Il s'agit toutefois d'un repère et non d'une borne inférieure stricte, pour une raison que le test de perturbation mettra bientôt en évidence.

<!--en:960b0453-->
Nous encodons une fois pour toutes le jeu d'entraînement et affichons l'écart-type des variables latentes, la moyenne des écarts-types $\mathbf{s}$ prédits par l'encodeur, ainsi que l'excès d'aplatissement (kurtosis) sur l'ensemble des valeurs latentes – nul pour une loi normale et élevé en présence de quelques valeurs extrêmes.

<!--en:d619b862-->
Les variables latentes présentent un écart-type légèrement inférieur à un ; nous les multiplions donc par un facteur $c$ voisin de 1,05 afin de les ramener à la variance unitaire du bruit du chemin, tandis que l'excès d'aplatissement est proche de zéro ou négatif, confirmant l'absence de queues lourdes. Deux des trois exigences sont ainsi remplies. L'écart-type propre de l'encodeur se situe entre 0,02 et 0,03 : durant l'entraînement, le décodeur n'a donc vu chaque code perturbé que d'environ 3 % de la dispersion totale des variables latentes, et presque jamais de plus d'un dixième. La troisième exigence – que des codes latents légèrement erronés se décodent en images plausibles – est précisément celle que ce terme KL très faible n'assure pas.

<!--en:8aa0cf44-->
## Diffusion dans l'espace latent

<!--en:5c74e200-->
### La même régression appliquée aux variables latentes

<!--en:a0951d82-->
Une fois l'autoencodeur figé, seules les données changent, ce qui fait tout l'attrait de l'approche : tout l'édifice construit dans les sections précédentes se transpose tel quel. À chaque lot, nous tirons à nouveau les variables latentes de 128 images d'entraînement, $\mathbf{z}_0 =
c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi)$, selon la loi de l'encodeur, comme le font :citet:`Rombach.Blattmann.Lorenz.ea.2022`. Nous entraînons le modèle sur le chemin linéaire de la :numref:`sec_diffusion-gaussian-paths` en formant $\mathbf{z}_t = (1 - t)\,\mathbf{z}_0 + t\,\boldsymbol\epsilon$ et en régressant la sortie du réseau sur la vitesse $\boldsymbol\epsilon - \mathbf{z}_0$.

<!--en:b9148a39-->
Le facteur d'échelle joue un rôle essentiel, car le chemin mélange les données à un bruit de variance unitaire. Des variables latentes d'écart-type cinq décaleraient le log-SNR à chaque instant de $\log 25$ (exercice :exref:`ex_latent-scale-factor`), et c'est pour cette raison que Stable Diffusion multiplie ses codes latents par 0,18215. Le réseau employé est le U-Net de la :numref:`sec_diffusion-images` doté de quatre canaux d'entrée et de sortie, une même fonction `loss_fn` servant aussi bien aux images qu'aux représentations latentes.

<!--en:72605a81-->
À titre de référence, nous entraînons le même U-Net directement sur les pixels. Les deux entraînements comptent 20 000 mises à jour, soit le double du budget de la :numref:`sec_diffusion-samplers`, car les transformeurs étudiés plus bas exigent des entraînements plus longs et ce modèle en pixels leur servira également de référence.

<!--en:cda5c60c-->
La fonction `sample` tire 5000 échantillons à partir d'un bruit fixé au moyen de 50 pas d'Euler de `d2l.ode_sample` (:numref:`sec_diffusion-integration`), tandis que `decode` annule le facteur d'échelle et décode les variables latentes. La première ligne ci-dessous présente des échantillons du modèle en pixels, et la seconde les échantillons décodés du modèle latent.

<!--en:ad554a23-->
Les deux lignes montrent des vêtements aisément reconnaissables. Le modèle latent obtient une FD d'environ 2 (de 2,0 à 2,2), contre environ 1,5 pour le modèle en pixels. Tous deux étant non conditionnels, comme l'ensemble des modèles de cette section, aucun d'eux ne peut être comparé directement au score conditionnel par classe de 0,8 obtenu dans la :numref:`sec_diffusion-images`.

<!--en:f3f6c787-->
Quelle économie le modèle latent a-t-il permise ? La fonction `train_step_gflops` compte les opérations en virgule flottante d'un pas d'entraînement – passes avant et arrière sur 128 entrées – exprimées en milliards (GFLOP).

<!--en:139c4f5e-->
Évaluer `train_step_gflops` sur le U-Net latent à quatre canaux (`latent_shape`) et sur le U-Net en pixels à un seul canal (`image_shape`) permet de comparer directement leur coût arithmétique par pas :

<!--en:5aa239c7-->
Le U-Net latent requiert une douzaine de GFLOP environ par pas, contre près de

<!--en:b90c7543-->
200. Chaque évaluation du réseau latent, durant l'entraînement comme à chaque pas d'échantillonnage, coûte ainsi moins d'un dixième des opérations arithmétiques.

<!--en:b4719f82-->
### Tolérance du décodeur et erreur du modèle

<!--en:b66ef335-->
Le modèle latent est donc beaucoup moins coûteux, mais légèrement moins performant : sa FD vaut environ 1,4 fois celle du modèle en pixels et près du triple de celle des reconstructions. Dans la terminologie de Dieleman, un débit de 196 nombres s'accompagne d'une distorsion de 0,6 à 0,8 et l'écart séparant ce niveau de celui des échantillons générés mesure la modélisabilité. D'où provient cet écart ? Deux explications se présentent naturellement. Soit le modèle latent tire des codes qui s'écartent de la distribution de l'encodeur, auquel cas l'erreur lui est propre ; soit il tire des codes à peine décalés, mais qu'un décodeur habitué durant l'entraînement à des perturbations d'à peine 3 % de la dispersion globale transforme en images dégradées. La faiblesse de la pondération KL rend cette seconde hypothèse plausible.

<!--en:aa30e078-->
Pour départager ces deux pistes, nous construisons un décodeur tolérant aux codes imprécis, vérifions qu'il l'est effectivement, puis entraînons des modèles de diffusion sur ses représentations latentes : si l'intolérance du décodeur était responsable de l'écart, les échantillons générés devraient se rapprocher des reconstructions. Notre candidat est un second autoencodeur, entraîné avec un poids KL dix fois supérieur. Le test consiste à décoder des variables latentes volontairement perturbées : les moyennes latentes des 5000 autres images de test additionnées d'un bruit gaussien d'amplitude $\sigma$ fois l'écart-type des variables latentes. Prédisons le résultat avant l'expérience : ce second encodeur brouillant davantage ses codes, son décodeur devrait tolérer de plus fortes erreurs mais reconstruire moins finement.

<!--en:b2f1ae2c-->
La fonction `perturbed_decodes` affiche l'écart-type propre de l'encodeur rapporté à l'écart-type global des variables latentes, l'erreur quadratique et la FD de reconstruction, puis, pour chaque valeur de $\sigma$, la variation quadratique moyenne de l'image décodée ainsi que sa FD.

<!--en:41722e85-->
Les deux prédictions se vérifient. Le poids décuplé conduit l'encodeur à brouiller chaque code d'environ un cinquième de la dispersion des variables latentes – soit sept fois plus qu'auparavant – et ses reconstructions perdent environ 0,3 point de FD. À une perturbation égale à la moitié de la dispersion, la FD du décodeur faiblement régularisé bondit au-delà de 3, tandis que celle du décodeur tolérant demeure voisine de 1,3. Pourtant, les images décodées varient presque autant dans les deux cas : de 0,053 à 0,055 par pixel contre de 0,061 à 0,062. Le terme KL renforcé n'a donc pas appris au décodeur à ignorer une erreur de code ; il lui a appris à décoder un code erroné en un vêtement différent mais plausible, ce que récompense précisément la distance de Fréchet.

<!--en:9578d355-->
L'affichage réserve également une petite surprise. Pour les deux autoencodeurs, l'ajout d'un léger bruit abaisse la FD en dessous de celle des reconstructions (en $\sigma = 0.1$ pour les deux, et plus encore en $\sigma = 0.3$ pour l'autoencodeur tolérant), bien que les images décodées s'éloignent des originaux. Une explication vraisemblable est que le décodage de la moyenne exacte de chaque code produit une image légèrement trop lisse – une moyenne sur les codes vus par le décodeur à l'entraînement – et qu'un peu de bruit restitue une partie de la variété des images réelles, hypothèse qu'aucune cellule ne teste ici. Quoi qu'il en soit, ces chiffres tranchent le point essentiel : la FD de reconstruction constitue un repère, et non une borne inférieure infranchissable pour un modèle latent.

<!--en:bae8cb07-->
Ce décodeur plus tolérant produit-il pour autant de meilleurs échantillons ? La fonction `latent_unet_fd` applique la recette précédente aux représentations latentes d'un autoencodeur donné – un U-Net latent entraîné sur 20 000 mises à jour et échantillonné en 50 pas d'Euler – puis renvoie la FD des échantillons décodés. Nous en entraînons deux par autoencodeur, à partir de deux graines aléatoires distinctes.

<!--en:54d1facf-->
La réponse est négative. Chaque U-Net latent entraîné avec le poids KL décuplé obtient un moins bon score que chacun de ceux entraînés avec le poids faible, l'écart atteignant environ un demi-point (de 0,4 à 0,8). C'est au moins deux fois et demie l'écart observé entre les deux graines d'un même réglage, et les échantillons du second autoencodeur se situent eux aussi plus loin au-dessus de leurs propres reconstructions. Si l'intolérance du décodeur était en cause, le décodeur tolérant aurait réduit cet écart ; il ne l'a fait dans aucune exécution. Le test de perturbation apporte un second indice : un bruit égal à la moitié de la dispersion latente ne coûte au décodeur tolérant qu'une FD d'environ 1,3 alors que les modèles de diffusion entraînés sur ses représentations latentes culminent entre 2,6 et 2,8. Ainsi, quelle que soit la nature des erreurs commises par ces modèles, il ne s'agit pas d'un léger bruit aléatoire autour des bons codes latents : leurs erreurs sont plus amples, ou d'une tout autre nature. À notre échelle, l'écart provient bien de l'erreur propre du modèle de diffusion latente.

<!--en:91ed84dd-->
Cela ne dédouane pas pour autant l'autoencodeur. Le même U-Net, entraîné selon le même protocole, a obtenu des résultats nettement inférieurs sur les variables latentes d'un encodeur que sur celles de l'autre : c'est donc bien l'encodeur qui détermine la difficulté de la tâche confiée au modèle latent. Nous retrouvons là la modélisabilité au sens de Dieleman, une propriété intrinsèque de l'autoencodeur que seul l'entraînement d'un modèle de diffusion permet de mesurer. Le poids KL constitue dès lors un véritable choix de conception, et c'est ici la faible valeur qui s'impose : renforcer le terme KL a dégradé à la fois les reconstructions et les échantillons générés. L'exercice :exref:`ex_latent-bottleneck` explore des valeurs encore plus extrêmes de ce poids dans les deux directions.

<!--en:cb29a3e1-->
Qu'est-ce qui rend alors un espace latent facile à modéliser ? Les travaux menés depuis 2024 mettent moins l'accent sur le poids KL que sur la nature des représentations apprises. REPA :cite:`Yu.Kwak.Jang.ea.2025` ajoute une perte alignant les états cachés du modèle de diffusion sur les caractéristiques d'un encodeur d'images préentraîné tel que DINOv2, ce qui permet d'atteindre une qualité d'échantillonnage donnée plusieurs fois plus vite. Les autoencodeurs de représentations :cite:`Zheng.Ma.Tong.ea.2026` vont plus loin encore en supprimant purement et simplement l'encodeur régularisé par KL : un encodeur préentraîné figé fournit la représentation latente, et seul un décodeur est entraîné pour l'inverser. Bien qu'un tel espace latent comporte beaucoup plus de canaux qu'un code compressif – ce que le raisonnement précédent porterait à son passif – un modèle de diffusion l'apprend pourtant plus aisément. Dans ces espaces, des points proches représentent des objets sémantiquement semblables plutôt que des pixels semblables : une représentation organisée selon le sens semble ainsi importer davantage qu'un code simplement compact et lisse.

<!--en:04c835a6-->
En résolution $28 \times 28$, le compromis n'a rien d'avantageux : le modèle en pixels est déjà peu coûteux, l'autoencodeur exige son propre entraînement et les échantillons latents obtiennent de moins bons scores.

<!--en:cde99bc9-->
## L'architecture à base de transformeur

<!--en:db77d44f-->
Le U-Net intègre par construction les hypothèses inductives d'un réseau convolutif : les pixels voisins comptent le plus, et les mêmes caractéristiques peuvent apparaître en tout point de l'image. Le transformeur de vision de la :numref:`sec_vision-transformer` impose moins d'hypothèses : en classification d'images, il reste en retrait face aux réseaux convolutifs lorsqu'il est entraîné sur peu de données, mais les surpasse dès lors qu'il est préentraîné à grande échelle. :citet:`Peebles.Xie.2023` se sont demandé s'il en allait de même pour la diffusion.

<!--en:6a7dc2cc-->
### Patchs et jetons

<!--en:932a4099-->
Le DiT lit son entrée de la même manière que le transformeur de vision. Il découpe l'image en patchs de taille $p \times p$, projette chacun d'eux vers un vecteur de dimension $d$ par une transformation linéaire (une convolution dont la taille de noyau et le pas valent $p$), ajoute un plongement positionnel appris, puis fait passer les jetons à travers des blocs de transformeur à pré-normalisation (:numref:`sec_transformer-block`). Pour $p = 4$, une image $28 \times 28$ devient une séquence de 49 jetons de 16 pixels chacun ; sur nos variables latentes avec $p = 1$, chacune des 49 positions de la grille constitue un jeton de quatre valeurs.

<!--en:7e320bf6-->
La sortie diffère en revanche de celle d'un classifieur. Un débruiteur devant renvoyer une prédiction de même forme que son entrée, le DiT projette chaque jeton par une couche linéaire finale vers les valeurs de son patch, puis réassemble les patchs. Chaque jeton prédit ainsi la vitesse de son propre patch, éclairé via l'attention par tous les autres. Avec un jeton par pixel, l'image compterait 16 fois plus de jetons, et le mécanisme d'attention coûterait 256 fois plus cher.

<!--en:e09b131b-->
### Normalisation adaptative de couche

<!--en:750ea5db-->
Le transformeur doit également recevoir l'instant $t$, et éventuellement une étiquette de classe. Le U-Net de la :numref:`sec_diffusion-images` résolvait ce problème en ajoutant une projection apprise des plongements du temps et de l'étiquette aux cartes de caractéristiques de chaque bloc, à raison d'un décalage par canal. La normalisation adaptative de couche conserve ce décalage et lui adjoint un facteur d'échelle ainsi qu'une porte.

<!--en:fa367693-->
Une normalisation de couche standardise chaque jeton puis applique un facteur d'échelle et un décalage appris. Dans la *normalisation adaptative de couche*, le facteur d'échelle $\mathbf{a}$ et le décalage $\mathbf{b}$ sont calculés à partir du vecteur de conditionnement $\mathbf{c}$ – somme d'un plongement temporel et d'un plongement d'étiquette – lequel détermine également une *porte* $\mathbf{g}$ modulant la sortie de chaque sous-couche. Un bloc calcule ainsi

<!--en:44a699ba-->
où $\mathrm{LN}$ est dépourvue de paramètres affines propres et où les six vecteurs proviennent d'une seule couche linéaire appliquée à $\mathrm{SiLU}(\mathbf{c})$, partagée par tous les jetons d'une même image. Un petit produit matriciel par image suffit donc à amplifier ou atténuer chaque caractéristique de chaque sous-couche, différemment à chaque niveau de bruit.

<!--en:74ae89a3-->
Cette couche linéaire est initialisée à zéro, d'où le nom *adaLN-Zero*. Toutes les portes sont alors nulles, chaque bloc calcule l'application identité, et la couche finale, elle aussi initialisée à zéro, renvoie zéro. L'entraînement démarre ainsi d'un réseau prédisant partout une vitesse nulle, chaque bloc entrant progressivement en action à mesure que ses portes croissent (:numref:`fig_diffusion-dit-block`). De tous les détails du bloc, cette initialisation des portes à zéro est l'élément essentiel à retenir. :citet:`Peebles.Xie.2023` ont comparé ce mécanisme à l'ajout de la condition sous forme de jetons supplémentaires, à l'attention croisée vers la condition et à la normalisation adaptative de couche sans portes : sur les quatre variantes, adaLN-Zero a produit les meilleurs échantillons. L'exercice :exref:`ex_latent-zero-gate` illustre l'effet de cette initialisation nulle sur les deux mille premières mises à jour.

<!--en:8fce95cf-->
Un instant ou une étiquette se résume à un seul vecteur par image, ce qui convient parfaitement à la normalisation adaptative de couche. Une légende textuelle forme en revanche une séquence de vecteurs, un par jeton issu d'un encodeur de texte figé, pour laquelle l'attention croisée constitue la voie naturelle. Dans l'*attention croisée*, les $m$ jetons d'image fournissent les requêtes tandis que les $n$ jetons de légende fournissent les clés et les valeurs, de sorte que la sortie comporte une ligne par jeton d'image et conserve la géométrie de l'image :cite:`Rombach.Blattmann.Lorenz.ea.2022` ; le DiT multimodal proposé par :citet:`Esser.Kulal.Blattmann.ea.2024` réunit quant à lui les jetons d'image et de légende en une seule séquence conjointe. Omettre aléatoirement la légende durant l'entraînement fait de la légende vide l'étiquette nulle du guidage sans classifieur (:numref:`subsec_diffusion-images-guided`).

<!--en:b5a2fb8a-->
![Le transformeur de diffusion. À gauche : des patchs $4 \times 4$ deviennent 49 jetons munis de positions apprises. Au centre : un bloc DiT ; la condition $\mathbf{c}$, somme des plongements de temps et d'étiquette, fixe un décalage, une échelle et une porte pour chaque sous-couche, les portes étant initialisées à zéro. À droite : une normalisation adaptative de couche finale et une couche linéaire initialisée à zéro projettent chaque jeton vers son patch.](../img/mdl-diffusion-dit-block.svg)

<!--en:1a2041f2-->
La classe `DiTBlock` construit ce bloc à partir du `ViTBlock` de la :numref:`sec_vision-transformer`, en utilisant `ada` comme transformation linéaire de modulation.

<!--en:acf5df53-->
La classe `DiT` y ajoute le plongement de patchs, les positions apprises, les plongements de temps et d'étiquette, ainsi que la normalisation adaptative de couche et la couche linéaire finales.

<!--en:d3e06193-->
Nous construisons un DiT de largeur 256 et de profondeur 6 à quatre têtes d'attention, puis lui soumettons un lot de huit images et instants.

<!--en:f84afe55-->
Comme annoncé, la sortie avant entraînement est identiquement nulle. Ce DiT compte 7,39 millions de paramètres, soit six fois plus que le U-Net, et pourtant l'expérience de passage à l'échelle ci-dessous montre que les deux réseaux effectuent à peu près le même volume d'opérations arithmétiques par pas. La différence tient à la manière dont chacun emploie ses poids : une convolution réutilise un petit nombre de poids sur une multitude de positions spatiales, tandis que le DiT applique de grandes matrices de poids à seulement 49 jetons.

<!--en:aedce44e-->
### Passage à l'échelle avec le budget de calcul

<!--en:d952acb2-->
Le transformeur est-il supérieur au U-Net ? À taille fixée, la question n'admet pas de réponse universelle, puisqu'un réseau plus grand de l'une ou l'autre famille l'emporte sur un réseau plus petit. Ce qui compte, c'est le rythme auquel chacun progresse lorsqu'il grandit. :citet:`Peebles.Xie.2023` ont entraîné des DiT de quatre tailles combinées à trois tailles de patchs. À nombre fixé de pas d'entraînement, la FID diminuait régulièrement à mesure qu'augmentait le coût arithmétique par passe avant, que cette hausse vienne d'un réseau plus large ou de patchs plus fins. Leur plus grand modèle, entraîné pendant sept millions de pas, a établi un nouveau record de FID sur ImageNet conditionnel par classe en résolution $256 \times 256$.

<!--en:d503c5f7-->
Nous reproduisons cette mesure à notre échelle pour les deux familles d'architectures. Deux DiT croissent simultanément en largeur et en profondeur, en conservant 64 dimensions par tête comme dans la plupart des modèles de l'article : DiT-S (largeur 128, profondeur 4, deux têtes) et DiT-M, le modèle défini ci-dessus. Deux U-Net doublent leur nombre de canaux, passant de `ch=32` à la configuration `ch=64` du modèle en pixels précédent. Chaque réseau est entraîné directement sur les pixels avec la même perte et le même protocole pendant 20 000 mises à jour, deux fois à partir de graines distinctes, et nous mesurons sa taille par le nombre de FLOP d'un pas d'entraînement.

<!--en:c191b609-->
Nous traçons la FD moyenne des deux exécutions de chaque modèle en fonction de ses FLOP par pas, en échelle doublement logarithmique.

<!--en:d99ede63-->
Chacun des écarts commentés ci-dessous dépasse au moins le double de la dispersion entre les deux exécutions de chaque modèle concerné, ce qui permet d'en tirer trois conclusions solides. La première constitue une surprise : DiT-S compte autant de paramètres que le U-Net `ch=64` – 1,26 million contre 1,20 million – mais affiche une FD trois fois plus élevée ; quant à DiT-M, doté de six fois plus de paramètres, il reste encore derrière lui. Sur des vêtements en résolution $28 \times 28$, les biais inductifs intégrés à une convolution valent davantage qu'une multiplication par six du nombre de paramètres.

<!--en:c6692f6d-->
À budget de calcul égal, le U-Net conserve l'avantage aux deux niveaux, quoique de moins loin. À faible budget, le U-Net `ch=32`, à environ 50 GFLOP par pas, obtient une FD voisine de 2,5 tandis que DiT-S, avec un tiers d'opérations en moins, se situe entre 4,5 et 4,9. Aux alentours de 200 GFLOP, le U-Net atteint environ 1,5 et DiT-M entre 1,7 et 1,9. Le transformeur progresse toutefois plus vite lorsqu'on l'agrandit : multiplier le calcul par 5,8 divise la FD du DiT par un facteur de 2,5 à 2,8 alors que quadrupler le calcul ne divise celle du U-Net que par environ 1,65. Sa droite sur le graphique présente bien la pente la plus marquée.

<!--en:3ceb1ea8-->
Les lignes ci-dessous montrent les huit premiers échantillons générés par DiT-S, DiT-M et les deux U-Net à partir du même bruit initial.

<!--en:4bc12576-->
Les quatre modèles dessinent le plus souvent le même vêtement dans chaque colonne, puisque chacun intègre une EDO associant une image donnée à un bruit donné ; dans une ou deux colonnes seulement, la nature même du vêtement bascule. À l'examen de ces huit colonnes, bien peu d'indices laisseraient deviner que la première ligne affiche une FD triple de celle de la dernière : la distance de Fréchet compare des milliers d'échantillons à travers les caractéristiques d'un classifieur, là où nos yeux n'en comparent que huit.

<!--en:ab886351-->
Nos quatre points expérimentaux ne sauraient démontrer à eux seuls l'affirmation qui a imposé le transformeur à grande échelle, à savoir qu'il continue de s'améliorer sur plusieurs ordres de grandeur de calcul par la simple augmentation de sa largeur et de sa profondeur. Cette tendance est celle établie par Peebles et Xie, non la nôtre : notre graphique montre une pente plus raide, mais pas encore de croisement. Au-delà de cette loi d'échelle, l'attrait du transformeur tient à ce que son arithmétique repose sur de grands produits matriciels denses, permettant de réutiliser directement les techniques mises au point pour entraîner les grands modèles de langage.

<!--en:84e1dd3c-->
## Choix de la représentation et de l'architecture

<!--en:b4a2cb96-->
Les deux volets de cette section se rejoignent dans une dernière expérience. Le transformeur apporte-t-il un gain dans l'espace latent ? Nous entraînons DiT-M sur les variables latentes avec des patchs de taille 1, de sorte qu'il traite 49 jetons, exactement comme sur les pixels, et dépense le même volume d'opérations par pas – soit de douze à dix-sept fois celui du U-Net latent.

<!--en:9f37d6f5-->
Le DiT-M latent obtient une FD d'environ 2 (de 1,8 à 2,2), comparable à celle des U-Net latents (de 1,9 à 2,2), et se stabilise comme eux à environ trois fois la FD de reconstruction. L'espace latent n'aide pas davantage le transformeur ici : à budget de calcul égal, le DiT-M latent ne fait pas mieux que le DiT-M en pixels, et le meilleur modèle en pixels surpasse tous les modèles latents de la section.

<!--en:ce7fc6ea-->
Dans quel cas l'espace latent justifie-t-il alors le recours à un autoencodeur ? Son gain croît avec le nombre de pixels, tandis que ses coûts – la distorsion de l'autoencodeur et un problème de modélisation plus ardu – n'en dépendent guère. En résolution $512 \times 512$, un U-Net opérant sur l'espace latent de Stable Diffusion travaille sur 64 fois moins de positions spatiales, et son coût arithmétique diminue dans des proportions similaires : notre U-Net en pixels exigeait de 13 à 18 fois plus de calcul que le U-Net latent pour seize fois plus de positions. Cette économie se répète à chaque mise à jour d'entraînement et à chacun des cinquante pas d'échantillonnage ; à une telle résolution, elle l'emporte largement sur le coût de l'autoencodeur.

<!--en:8626af46-->
Pour un transformeur, le bilan arithmétique se pose autrement. Avec des patchs de taille 2 sur l'espace latent $64 \times 64 \times 4$, un DiT voit 1024 jetons ; avec des patchs de taille 16 directement sur les pixels, il voit exactement les mêmes 1024 jetons pour un coût presque identique (exercice :exref:`ex_latent-compression-arithmetic`). L'autoencodeur n'économise donc aucun jeton au transformeur : son rôle est de remplacer un plongement linéaire de $16 \cdot 16 \cdot 3 =
768$ valeurs brutes de pixels par une représentation non linéaire apprise. Or une projection linéaire d'autant de coordonnées résiste mal au bruit, qui remplit uniformément les 768 dimensions alors que l'image propre réside au voisinage d'une variété de dimension bien moindre. Deux architectures récentes contournent cet obstacle pour des transformeurs en pixels : :citet:`Li.He.2026` conservent de grands patchs mais prédisent directement l'image propre plutôt que le bruit ou la vitesse (exercice :exref:`ex_latent-large-patches`), tandis que les transformeurs en sablier (hourglass transformers) :cite:`Crowson.Baumann.Birch.ea.2024` reprennent la structure multirésolution du U-Net et restreignent l'attention à un voisinage local aux niveaux fins, de sorte que leur coût ne croît plus que linéairement avec le nombre de pixels.

<!--en:00e49096-->
En résumé : pour des images à basse résolution où la diffusion dans l'espace des pixels tient dans le budget de calcul, diffusez directement les pixels à l'aide d'un U-Net. Pour des images à haute résolution, diffusez les représentations latentes issues d'un autoencodeur légèrement régularisé par KL – en traitant l'autoencodeur comme un maillon à part entière du pipeline génératif, qui gouverne à la fois la distorsion de reconstruction et la modélisabilité latente – et adoptez une architecture DiT lors du passage à grande échelle de calcul.

<!--en:30ac03ff-->
## Résumé

<!--en:df3b398f-->
La diffusion latente comprime les images au moyen d'un autoencodeur régularisé par divergence KL vers une grille spatiale de dimension réduite, remet les variables latentes à l'échelle d'un écart-type unitaire, puis exécute la régression habituelle de diffusion ou de flow matching dans cet espace latent. L'autoencodeur arbitre entre débit (dimension latente), distorsion (FD de reconstruction) et modélisabilité (facilité avec laquelle le modèle de diffusion apprend la distribution latente) : augmenter le poids KL $\beta$ rend le décodeur plus tolérant à des perturbations aléatoires des codes latents, mais dégrade simultanément la qualité de reconstruction et la FD des échantillons générés. Du côté du réseau de débruitage lui-même, un transformeur de diffusion (DiT) segmente l'image ou la grille latente en jetons de patchs et injecte le conditionnement via `adaLN-Zero`, une normalisation adaptative de couche munie de portes résiduelles initialisées à zéro. À faible budget de calcul sur des images $28 \times 28$, le U-Net convolutif surpasse le DiT à FLOP égaux, tandis que le DiT présente une pente d'amélioration plus marquée lorsque le budget de calcul par pas augmente.

<!--en:2294243a-->
## Exercices

<!--en:59096950-->
1. **L'échelle des variables latentes.** Le chemin linéaire mélange les données à un bruit de variance unitaire.
    1. Supposons que chaque coordonnée latente ait un écart-type $\varsigma$ au lieu de un. Montrez que son rapport signal sur bruit à l'instant $t$ vaut $\varsigma^2 (1 - t)^2 / t^2$, de sorte que le log-SNR est décalé de $\log \varsigma^2$ à tout instant.
    1. À quel instant une variable latente d'écart-type $\varsigma = 5$ présente-t-elle le même rapport signal sur bruit qu'une variable latente d'écart-type $\varsigma = 1$ en $t = \tfrac12$ ? Quelle fraction d'instants d'entraînement tirés uniformément tombe alors dans le régime où le signal domine encore le bruit ?
    1. [code] Entraînez le U-Net latent sur des variables latentes multipliées par $5c$ au lieu de $c$, et comparez la FD après décodage. Reliez ce résultat au décalage du calendrier de bruit avec la résolution (:numref:`subsec_diffusion-design-space-scales`).
   :exlabel:`ex_latent-scale-factor`

<!--en:cf232065-->
1. **Nombre de jetons à haute résolution.** L'autoencodeur de Stable Diffusion projette une image de $512 \times 512 \times 3$ vers une grille latente de $64 \times 64 \times 4$.
    1. Combien de jetons un DiT traite-t-il avec des patchs de taille 2 sur l'espace latent, et avec des patchs de taille 16 directement sur les pixels ? Combien de valeurs numériques chaque jeton transporte-t-il dans chacun des deux cas ?
    1. Un bloc DiT de largeur $d$ possède environ $12 d^2$ poids, et un pas d'entraînement coûte environ six FLOP par poids et par jeton, auxquels s'ajoute l'attention. Estimez le nombre de FLOP d'un pas d'entraînement sur un lot de taille 256 pour un DiT de largeur 1152 et de profondeur 28 opérant sur les variables latentes avec une taille de patch de 2. Quelle est la part représentée par l'attention ?
    1. Répétez cette estimation pour des patchs de taille 16 sur les pixels. Quelle part du coût d'un pas l'autoencodeur économise-t-il au transformeur, et combien économise-t-il à un U-Net dont le coût croît proportionnellement au nombre de positions spatiales ?
   :exlabel:`ex_latent-compression-arithmetic`

<!--en:2883ca35-->
1. [code] **Largeur et poids KL de l'autoencodeur.** Le débit et le poids KL constituent les deux réglages principaux de l'autoencodeur.
    1. Entraînez des autoencodeurs dotés de 2, 4 et 8 canaux latents, et indiquez pour chacun sa FD de reconstruction ainsi que la FD décodée d'un U-Net latent entraîné sur ses représentations. Lequel de ces deux chiffres varie le plus, et l'écart qui les sépare se referme-t-il lorsque la dimension latente augmente ? Qu'est-ce que cela suggère au sujet des quatre canaux de l'autoencodeur de Stable Diffusion et des 16 canaux ou plus adoptés par les architectures ultérieures ?
    1. Étendez le test de perturbation latente de cette section à $\beta \in \{0, 10^{-2}\}$, en affichant également l'écart-type des variables latentes, l'écart-type prédit par l'encodeur et l'excès d'aplatissement. Pour $\beta = 0$, rien n'ancre l'échelle des variables latentes autour de un : pourquoi le facteur de remise à l'échelle $c$ les rend-il malgré tout utilisables ?
    1. Entraînez des U-Net latents sur ces deux nouveaux autoencodeurs. La hiérarchie observée dans le texte – un poids KL plus faible produisant de meilleurs échantillons – se prolonge-t-elle jusqu'à $\beta = 0$ ?
   :exlabel:`ex_latent-bottleneck`

<!--en:4a9dd609-->
1. [code] **Pourquoi initialiser à zéro.** Remplacez l'initialisation à zéro des couches `ada` dans `d2l.DiTBlock` et `d2l.DiT` par l'initialisation par défaut du framework.
    1. Affichez l'ordre de grandeur de la sortie du réseau non entraîné pour chacune des deux initialisations.
    1. Entraînez les deux modèles DiT-M pendant 2000 mises à jour et tracez l'évolution de leurs pertes. Expliquez la différence observée à partir du comportement d'application identité à l'initialisation.
   :exlabel:`ex_latent-zero-gate`

<!--en:8b81a146-->
1. **L'attention croisée vue comme une table de consultation.** Des jetons d'image $\mathbf{Y} \in \mathbb{R}^{m \times d}$ interrogent des jetons de légende $\mathbf{X} \in \mathbb{R}^{n \times d}$ : les requêtes valent $\mathbf{Q} = \mathbf{Y}\mathbf{W}_q$, les clés $\mathbf{K} = \mathbf{X}\mathbf{W}_k$ et les valeurs $\mathbf{V} = \mathbf{X}\mathbf{W}_v$, la couche renvoyant $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d})\,\mathbf{V}$.
    1. Montrez que chaque position de l'image reçoit une combinaison convexe des vecteurs de valeurs de la légende. Dans le cas d'une légende vide réduite à un seul jeton, montrez que toutes les positions reçoivent le même vecteur, de sorte que la prédiction non conditionnelle utilisée par le guidage perçoit l'attention croisée comme un décalage constant appris.
    1. Supposons que les valeurs soient au contraire calculées à partir de l'image, $\mathbf{V} = \mathbf{Y}\mathbf{W}_v$. Quel problème de dimensions survient lorsque $m \neq n$, et que calculerait une telle couche lorsque $m = n$ ?
    1. Dans l'attention croisée, les clés et valeurs de la légende ne dépendent pas de $\mathbf{x}_t$ ; dans un DiT multimodal, les jetons de légende sont mis à jour par les jetons d'image à chaque bloc. Pour une légende de 77 jetons, 1024 jetons d'image et 50 pas d'échantillonnage avec guidage, quels calculs relatifs à la légende un modèle à attention croisée peut-il n'effectuer qu'une seule fois par échantillon, et quelle fraction des calculs sur jetons d'un DiT multimodal est consacrée à la légende ?

    *La partie (b) est adaptée du cours CMU 10-423/623, [Generative AI](https://www.cs.cmu.edu/~mgormley/courses/10423/), devoir 4, exercice 2.3 (printemps 2026).*
   :exlabel:`ex_latent-cross-attention`

<!--en:52bc1f44-->
1. [code] **Grands patchs et prédiction de l'image propre.** ● Entraînez `DiT` directement sur les pixels avec `patch_size=7`, de sorte que chacun de ses 16 jetons regroupe 49 valeurs de pixels, à la largeur 32 avec une seule tête et à la largeur 256, pendant 10 000 mises à jour dans chaque cas. Testez pour chaque largeur deux paramétrisations de sortie sous la même perte en vitesse : soit le réseau prédit directement la vitesse, soit il prédit $\hat{\mathbf{x}}_0$ et la vitesse est reconstruite par $(\mathbf{x}_t - \hat{\mathbf{x}}_0)/t$, en tronquant $t$ inférieurement à $0.05$.
    1. Présentez la FD des quatre modèles dans un tableau $2 \times 2$.
    1. La prédiction de l'image propre améliore-t-elle les résultats à la largeur 32, où chaque jeton transporte davantage de valeurs que le réseau ne compte de canaux, et cet écart se résorbe-t-il à la largeur 256 ?
    1. Expliquez ce comportement à l'aide de l'argument développé dans la :numref:`sec_diffusion-design-space` : une image réside au voisinage d'un sous-ensemble de dimension bien inférieure à son nombre de pixels, tandis que le bruit occupe toutes les dimensions. Comparez vos conclusions aux résultats établis par :citet:`Li.He.2026`.
   :exlabel:`ex_latent-large-patches`

<!--en:babfd9db-->
[Discussions](https://d2l.discourse.group/t/36892)

<!--en:74e0d6a5-->
Diffusion latente et transformeurs de diffusion (DiT)<br>**compression perceptuelle (VAE) · débit-distorsion-modélisabilité · remise à l'échelle latente · jetons de patchs et adaLN-Zero · passage à l'échelle U-Net contre DiT**

<!--en:06d6c5fe-->
::: {.slide title="Pourquoi la diffusion dans l'espace des pixels se heurte à un mur de calcul"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:71e64ad8-->
- **Croissance spatiale quadratique et quartique :** une image $512 \times 512 \times 3$ compte $786{,}432$ valeurs ($1{,}000\times$ plus qu'en $28 \times 28$) ; l'auto-attention croît en $(HW)^2$ sur chacun des $50$ pas d'échantillonnage.

<!--en:69aae63c-->
- **Bits de haute fréquence imperceptibles :** la majorité des dimensions en pixels codent un grain fin à peine perceptible par l'œil humain.

<!--en:b407520e-->
- **Deux avancées clés :** comprimer les images en représentations latentes via un autoencodeur perceptuel (Rombach et al., 2022) et remplacer les U-Net par des transformeurs de diffusion sur jetons de patchs (Peebles et Xie, 2023).

<!--en:ed6a8906-->
::: {.slide title="Compression perceptuelle face à la compression sémantique"}

<!--en:fc943e9d-->
[Le pipeline de diffusion latente]{.kicker}

<!--en:1d75dc3c-->
La diffusion latente factorise la génération d'images en un **autoencodeur perceptuel** figé $(\mathcal{E}, \mathcal{D})$ et un **modèle de diffusion latente** entraîné sur $\mathbf{z}_0 = \mathcal{E}(\mathbf{x}_0)$ :

<!--en:69a89b46-->
- **Taux de compression spatiale :**
  - *Banc d'essai Fashion-MNIST :* $28 \times 28 \times 1$ ($784$ pixels) $\to$ $7 \times 7 \times 4$ ($196$ variables latentes, compression $4\times$, $16\times$ moins de positions spatiales).
  - *Stable Diffusion :* $512 \times 512 \times 3$ ($786{,}432$ valeurs) $\to$ $64 \times 64 \times 4$ ($16{,}384$ variables latentes, **compression $48\times$**, $64\times$ moins de positions spatiales).

<!--en:1291462e-->
- **Le triple compromis (Dieleman, 2025) :**
  - **Débit :** nombre de dimensions latentes ($196$).
  - **Distorsion :** erreur de reconstruction du décodeur $\mathcal{D}(\mathcal{E}(\mathbf{x}_0))$ par rapport à $\mathbf{x}_0$.
  - **Modélisabilité :** facilité avec laquelle le modèle de diffusion apprend la distribution latente.

<!--en:d14041c3-->
::: {.slide title="Régulariser l'espace latent de l'autoencodeur"}

<!--en:52b08bb2-->
[Pourquoi un autoencodeur ordinaire échoue pour la diffusion]{.kicker}

<!--en:9621ce66-->
- **Trois exigences pour un espace latent diffusable :** (1) échelle unitaire adaptée à $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, (2) absence de valeurs aberrantes à queues lourdes et (3) variété de décodage lisse via $\mathbf{z} = \boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi$.

<!--en:30d38158-->
- **Pondération KL légère ($\beta = 10^{-4}$) :** ancre l'échelle près de $1$ et empêche le bruit de l'encodeur de s'annuler ($s_j \to 0$) tout en préservant des reconstructions nettes.

<!--en:9638303a-->
::: {.slide title="Implémenter l'autoencodeur régularisé par KL" only="pytorch"}

<!--en:b6fd9d82-->
[Encodeur et décodeur convolutifs résiduels]{.kicker}

<!--en:80aa98bc-->
La classe `Autoencoder` sous-échantillonne $28 \times 28 \times 1 \to 14 \times 14 \to 7 \times 7 \times 8$ (scindés en $4$ canaux de moyenne et $4$ canaux de log-variance bornée) et reproduit cette hiérarchie en miroir dans le décodeur :

<!--en:35f34d55-->
::: {.slide title="Implémenter l'autoencodeur régularisé par KL" only="jax"}

<!--en:b6fd9d82-2-->
[Encodeur et décodeur convolutifs résiduels]{.kicker}

<!--en:80aa98bc-2-->
La classe `Autoencoder` sous-échantillonne $28 \times 28 \times 1 \to 14 \times 14 \to 7 \times 7 \times 8$ (scindés en $4$ canaux de moyenne et $4$ canaux de log-variance bornée) et reproduit cette hiérarchie en miroir dans le décodeur :

<!--en:83ebf44d-->
::: {.slide title="Reconstructions de l'autoencodeur et référence de distorsion"}

<!--en:b8fc1ea1-->
[Mesure de la qualité de reconstruction sur Fashion-MNIST]{.kicker}

<!--en:0147e25e-->
Entraînement du modèle convolutif résiduel `Autoencoder` ($2.4\text{M}$ de paramètres) sur $20{,}000$ mises à jour d'Adam avec décroissance cosinus en $\beta = 10^{-4}$, puis évaluation de $5{,}000$ reconstructions de test face au plancher de FD réel-contre-réel sur $5{,}000$ images ($0.17$) :

<!--en:0a8301ac-->
**La référence de reconstruction ($\mathrm{FD} \approx 0.65$–$0.80$) :** si un modèle de diffusion latente générait exactement la distribution latente de l'encodeur, le décodage de ses échantillons atteindrait cette FD de reconstruction.

<!--en:21be4406-->
::: {.slide title="Étalonner l'échelle latente et l'aplatissement des queues"}

<!--en:b0a9ba84-->
[Alignement sur le calendrier de bruit à variance unitaire]{.kicker}

<!--en:cabf546c-->
- **Facteur d'échelle indispensable $c = 1/\mathrm{std}(\mathbf{z})$ :** des variables latentes non normalisées d'écart-type $\varsigma$ décalent le log-SNR de $+\log \varsigma^2$ (pour $\varsigma \approx 5.5$, Stable Diffusion applique $c = 0.18215$ afin d'éviter un décalage de $+3.4\text{ nat}$).

<!--en:44b2f62c-->
- **Queues sous-gaussiennes :** un excès d'aplatissement $\le 0$ confirme que la pénalité KL a éliminé les valeurs aberrantes à queues lourdes.

<!--en:8554a7bc-->
::: {.slide title="U-Net en pixels face au U-Net latent : qualité et FLOP"}

<!--en:2c554576-->
[Exécuter le même flow matching dans l'espace latent]{.kicker}

<!--en:d005019c-->
Sur les variables latentes remises à l'échelle $\mathbf{z}_0 = c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi) \in \mathbb{R}^{4 \times 7 \times 7}$, la perte de régression de vitesse $\mathbb{E}\|\mathbf{u}_{\boldsymbol\theta}(\mathbf{z}_t, t) - (\boldsymbol\epsilon - \mathbf{z}_0)\|^2$ et l'échantillonneur d'EDO d'Euler à 50 pas s'appliquent sans modification :

<!--en:ba370568-->
- **Réduction de calcul $>13\times$ par pas :** le U-Net latent (entrée $7 \times 7$) n'exige qu'environ **$\approx 12$–$15\text{ GFLOP}$** par pas d'entraînement, contre **$\approx 200\text{ GFLOP}$** pour le U-Net en pixels (entrée $28 \times 28$).

<!--en:8df8678b-->
- **L'écart de modélisabilité en $28 \times 28$ :** les échantillons latents décodés obtiennent $\mathrm{FD} \approx 2.0$–$2.2$, contre $\approx 1.5$ pour le U-Net en pixels et $\approx 0.7$ pour les reconstructions de l'autoencodeur.

<!--en:bbed38e7-->
::: {.slide title="Diagnostiquer l'écart latent : erreur du décodeur ou de la diffusion"}

<!--en:61ec7853-->
[Test d'un poids KL 10× plus fort (β = 10⁻³)]{.kicker}

<!--en:e1b3f5d6-->
Pourquoi les échantillons de diffusion latente décodés plafonnent-ils à $\mathrm{FD} \approx 2.0$ alors que les reconstructions atteignent $\approx 0.7$ ? Comparaison de deux hypothèses concurrentes en entraînant un second autoencodeur `ae_10` avec un poids KL $10\times$ supérieur ($\beta = 10^{-3}$) :

<!--en:654a0d37-->
- **Hypothèse A : intolérance du décodeur :** en $\beta = 10^{-4}$, l'encodeur ne brouille les codes que de $\mathbf{s}/\mathrm{std}(\boldsymbol\mu) \approx 3\%$, si bien que le décodeur pourrait dégrader des points latents légèrement hors variété produits par le modèle de diffusion.

<!--en:376d8efb-->
- **Hypothèse B : erreur de modélisation de la diffusion latente :** le U-Net de diffusion commet lui-même d'importantes erreurs distributionnelles sur le code latent comprimé $7 \times 7 \times 4$.

<!--en:f248b576-->
::: {.slide title="Tolérance aux perturbations face à la qualité de bout en bout"}

<!--en:822f9bb4-->
[Le compromis de modélisabilité de Dieleman en pratique]{.kicker}

<!--en:7bb97652-->
L'entraînement de deux U-Net latents (graines 10 et 11) sur les représentations de chaque autoencodeur tranche entre les deux hypothèses :

<!--en:2bf3e612-->
- **$\beta = 10^{-3}$ rend le décodeur robuste au bruit aléatoire :** ajouter un bruit gaussien $\sigma = 0.5$ aux variables latentes de test réelles ne dégrade `ae_10` qu'à $\mathrm{FD} \approx 1.3$ (tandis que le décodeur en $\beta = 10^{-4}$ bondit à $\mathrm{FD} > 3.0$).

<!--en:b866529e-->
- **Pourtant, $\beta = 10^{-3}$ dégrade les échantillons de diffusion de bout en bout ($\mathrm{FD} \approx 2.7$ contre $2.1$) :** puisqu'une perturbation aléatoire de $50\%$ sur `ae_10` ne coûte que $1.3$ de FD alors que les U-Net latents entraînés atteignent environ $2.7$, l'écart provient bien de **l'erreur de modélisation de la diffusion latente**, et non de la fragilité du décodeur.

<!--en:aac03969-->
- **À retenir :** maintenir un poids KL léger ($\beta = 10^{-4}$) dans l'autoencodeur afin de préserver la netteté des reconstructions et la modélisabilité des canaux latents.

<!--en:57c617a3-->
::: {.slide title="Transformeurs de diffusion (DiT) : découper les images en patchs"}

<!--en:8a135cce-->
[Remplacer les convolutions par l'attention séquentielle]{.kicker}

<!--en:7d317e6c-->
- **Segmentation en jetons de patchs (`PatchEmbedding`) :** une convolution $p \times p$ de pas $p$ découpe $H \times W \times C$ en $L = (H/p)(W/p)$ jetons de dimension $d$ ($L = 49$ pour des pixels $28 \times 28$ en $p = 4$, ou des variables latentes $7 \times 7$ en $p = 1$).

<!--en:5729466a-->
- **Attention quadratique gouvernée par $p$ :** l'auto-attention croît en $L^2 = (HW/p^2)^2$ ($p = 1$ sur des pixels $28 \times 28$ coûte $256\times$ plus de FLOP d'attention que $p = 4$).

<!--en:41441b5d-->
- **Tête linéaire de recomposition :** projette chaque jeton $\mathbb{R}^d \to \mathbb{R}^{p^2 C}$ et le redimensionne en $(H, W, C)$.

<!--en:0fbf0bc5-->
::: {.slide title="Conditionner les transformeurs via adaLN-Zero"}

<!--en:e48edd75-->
[Normalisation adaptative de couche à portes initialisées à zéro]{.kicker}

<!--en:3532f00a-->
Comment le temps $t$ et l'étiquette de classe $y$ doivent-ils piloter chaque bloc de transformeur ? Peebles et Xie (2023) ont montré que la **normalisation adaptative de couche à portes initialisées à zéro (`adaLN-Zero`)** surpasse l'attention croisée et la concaténation de jetons :

<!--en:423d4fee-->
- **Six vecteurs de modulation par bloc :** une couche linéaire appliquée à $\mathrm{SiLU}(\mathbf{c})$ produit $(\mathbf{b}_1, \mathbf{a}_1, \mathbf{g}_1, \mathbf{b}_2, \mathbf{a}_2, \mathbf{g}_2) \in \mathbb{R}^{6d}$, partagés par les $L$ jetons.

<!--en:c1659b5b-->
- **Initialisation à l'identité (`Zero`) :** initialiser à **zéro** les couches linéaires `ada` et la projection finale fixe $\mathbf{g}_1 = \mathbf{g}_2 = \mathbf{0}$, de sorte que chaque bloc démarre exactement comme l'application identité et que le réseau non entraîné renvoie $\mathbf{0}$ partout.

<!--en:8d50322e-->
::: {.slide title="Implémenter DiTBlock avec adaLN-Zero"}

<!--en:4ec82074-->
[Étendre ViTBlock par une modulation initialisée à zéro]{.kicker}

<!--en:92d2889c-->
`DiTBlock` désactive les paramètres affines intégrés de `LayerNorm` et prédit six vecteurs de modulation `(shift1, scale1, gate1, shift2, scale2, gate2)` à partir du vecteur de conditionnement `c` :

<!--en:79db20af-->
::: {.slide title="Conditionnement textuel : attention croisée face au DiT multimodal"}

<!--en:398b9960-->
[Conditionner sur des séquences de jetons de longueur variable]{.kicker}

<!--en:396204d2-->
- **Consultation par attention croisée (Rombach et al., 2022) :** les jetons d'image fournissent les requêtes $\mathbf{Q}$ ; les plongements textuels figés fournissent les clés et valeurs $\mathbf{K}, \mathbf{V}$ (précalculées une seule fois par instruction générative hors de la boucle de 50 pas).

<!--en:559a431e-->
- **DiT multimodal conjoint (MM-DiT ; Esser et al., 2024) :** concatène $m$ jetons d'image et $n$ jetons de texte en une séquence unique de longueur $m + n$ soumise à une auto-attention bidirectionnelle dans chaque bloc.

<!--en:a8b2540f-->
::: {.slide title="Vérifier les dimensions, les paramètres et l'initialisation nulle du DiT"}

<!--en:53a01b93-->
[Réutilisation des poids : convolutions contre transformeurs]{.kicker}

<!--en:9c1ed749-->
Le passage d'un lot de $8$ images dans le `DiT` à 6 blocs de largeur 256 (`patch_size = 4`, $4$ têtes) vérifie la forme des jetons et l'initialisation exactement nulle :

<!--en:b3a95bd7-->
- **Pourquoi DiT-M compte $6\times$ plus de paramètres ($7.39\text{M}$) que le U-Net ($1.20\text{M}$) à FLOP comparables :** à pleine résolution, les convolutions du U-Net réutilisent un petit noyau $3 \times 3$ sur $28 \times 28 = 784$ positions spatiales, tandis que le DiT applique de grandes matrices denses $d \times 4d$ à seulement $L = 49$ jetons de patchs.

<!--en:770691a6-->
::: {.slide title="Passage à l'échelle : U-Net face au DiT en diffusion sur pixels"}

<!--en:9edbf7d9-->
[Paramètres et GFLOP par pas sur Fashion-MNIST]{.kicker}

<!--en:670991ae-->
Entraînement sur pixels de deux tailles de transformeur (`DiT-S` : largeur 128, profondeur 4 ; `DiT-M` : largeur 256, profondeur 6) et de deux largeurs de U-Net (`ch = 32` et `ch = 64`) pendant $20{,}000$ mises à jour sur deux graines chacune :

<!--en:604d1fe0-->
- **À petite échelle, le biais inductif convolutif l'emporte :** `DiT-S` ($1.26\text{M}$ de paramètres) égale `U-Net 64` ($1.20\text{M}$ de paramètres) en nombre de poids mais affiche une **FD $3\times$ plus élevée** ($\approx 4.7$ contre $1.5$).

<!--en:245fa1af-->
- **Pente de progression plus raide pour le DiT :** multiplier le calcul du DiT par $5.8\times$ divise sa FD par **$2.7\times$** ($4.7 \to 1.8$), tandis que multiplier celui du U-Net par $4\times$ ne divise sa FD que par **$1.65\times$** ($2.5 \to 1.5$).

<!--en:9c1b06dd-->
::: {.slide title="Visualiser les échantillons selon l'architecture et l'échelle"}

<!--en:9f804295-->
[Comparaison de DiT-S, DiT-M, U-Net 32 et U-Net 64]{.kicker}

<!--en:60d6d44f-->
Huit échantillons issus du même bruit initial à travers les quatre modèles en pixels montrent l'alignement de leurs trajectoires d'EDO :

<!--en:728a8c96-->
- **Même application d'EDO :** dans presque chaque colonne, les deux DiT et les deux U-Net envoient le même bruit initial vers le même vêtement et la même posture, car tous quatre approchent la même EDO de flot de probabilité.

<!--en:440f6e4f-->
- **Pourquoi l'œil humain a besoin de la FD :** alors que 8 vignettes semblent visuellement proches entre la ligne 1 (`DiT-S`, $\mathrm{FD} \approx 4.7$) et la ligne 4 (`U-Net 64`, $\mathrm{FD} \approx 1.5$), la FD calculée sur $5{,}000$ échantillons détecte les distorsions subtiles de contours et la dérive de covariance.

<!--en:6845be1f-->
::: {.slide title="Combiner espace latent et transformeurs : quand chacun l'emporte" layout="tight"}

<!--en:f15aef4a-->
[Matrice de décision architecturale]{.kicker}

<!--en:b69861f9-->
- **Basse résolution ($\le 64^2$) :** privilégier un **U-Net en pixels** ; les FLOP sur pixels restent peu coûteux et évitent l'écart de modélisabilité de l'autoencodeur ($\mathrm{FD} \approx 1.5$ contre $2.0$).

<!--en:8e1e9424-->
- **Haute résolution ($512^2+$) à grande échelle :** privilégier un **DiT latent ($p=2$)** ; réduit le nombre de positions spatiales d'un facteur $64\times$ tandis que les jetons du transformeur passent efficacement à l'échelle avec les GFLOP.

<!--en:70b94762-->
- **DiT en pixels à grands patchs (Li et He, 2026) :** prédire l'image propre $\hat{\mathbf{x}}_0$ afin d'éliminer par projection le bruit orthogonal de grande dimension.

<!--en:8c44d4c2-->
::: {.slide title="Combiner espace latent et transformeurs : quand chacun l'emporte (code)" layout="tight"}

<!--en:f15aef4a-2-->
[Matrice de décision architecturale]{.kicker}

<!--en:0d017295-->
::: {.slide title="Vérification des acquis : mise à l'échelle latente, adaLN-Zero et jetons"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:560552b6-->
Vérifier la maîtrise des autoencodeurs de diffusion latente et des transformeurs de diffusion :

<!--en:14ca7d79-->
1. **Facteur d'échelle $0.18215$ de Stable Diffusion :** Stable Diffusion multiplie les variables latentes de son autoencodeur par $c = 0.18215$ avant d'ajouter un bruit gaussien de variance unitaire. Quel était l'écart-type brut $\varsigma$ des variables latentes, et de combien de nats l'omission de $c$ décalerait-elle le log-SNR $\lambda_t$ ?

<!--en:3ef0e43b-->
2. **Initialisation à zéro partielle dans un DiT :** supposons que la porte `ada` de chaque `DiTBlock` démarre à zéro et que la modulation de la norme finale démarre elle aussi à zéro, *sauf* la couche linéaire finale `self.out`, initialisée aléatoirement de façon standard. Que renvoie le DiT non entraîné à l'instant $t$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:80cf7ccb-->
1. L'écart-type brut valait $\varsigma = 1 / 0.18215 \approx \mathbf{5.49}$ (variance $\varsigma^2 \approx 30.1$). Omettre $c$ gonfle la variance du signal d'un facteur $30\times$ à tout instant $t$, décalant $\lambda_t$ vers le haut de $+\log(30.1) \approx \mathbf{+3.4\text{ nats}}$.

<!--en:d5a47a12-->
2. Chaque `DiTBlock` calcule exactement l'identité ($\mathbf{g}_1 = \mathbf{g}_2 = \mathbf{0}$), si bien que le réseau renvoie `self.out(self.ln(patch(x) + pos))` – une projection linéaire **non nulle** des patchs d'entrée normalisés, totalement **indépendante du temps $t$**.

<!--en:a993a288-->
::: {.slide title="Vérification des acquis : mise à l'échelle latente, adaLN-Zero et jetons (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:e5b470e9-->
3. **Nombre de jetons et coût d'attention en $1024 \times 1024$ :** avec un autoencodeur sous-échantillonnant d'un facteur $8\times$ et des patchs latents $2 \times 2$ ($p = 2$), combien de jetons $L$ un DiT traite-t-il sur une image $1024 \times 1024$ par rapport à $512 \times 512$, et par quel facteur le coût de l'auto-attention augmente-t-il ?

<!--en:23db34b8-->
**Réponse :**

<!--en:cf736bda-->
3. La grille latente est de taille $128 \times 128 \times 4$, de sorte que $p = 2$ produit $L = 64^2 = \mathbf{4{,}096\text{ tokens}}$ ($4\times$ les $1{,}024$ jetons à $512^2$), ce qui multiplie le coût quadratique $O(L^2)$ de l'auto-attention par **$16\times$**.

<!--en:aa6b5dac-->
::: {.slide title="Résumé : diffusion latente et architectures à base de transformeurs"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:32bcc062-->
| Composant / Concept | Forme mathématique / architecturale | Résultat empirique en §{sec_diffusion-latent} | Recommandation de conception |

<!--en:5d245b9b-->
| **Autoencodeur perceptuel** | $\frac{1}{d}\|\mathbf{x} - \hat{\mathbf{x}}\|^2 + \frac{\beta}{d_z}D_{\mathrm{KL}}(\mathcal{N}(\boldsymbol\mu, \mathbf{s}^2) \,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I}))$ | $\beta = 10^{-4}$ donne $\mathrm{FD}_{\textrm{rec}} \approx 0.7$, aplatissement $\le 0$ | Garder un poids KL léger ($\beta \approx 10^{-4}$) pour préserver la modélisabilité |

<!--en:1df2d269-->
| **Remise à l'échelle latente** | $\mathbf{z}_0 = c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi), \quad c = 1 / \mathrm{std}(\mathbf{z})$ | $c \approx 1.05$ ici ($c = 0.18215$ dans Stable Diffusion) | Indispensable pour aligner la variance latente sur le bruit unitaire $\boldsymbol\epsilon$ |

<!--en:8ff1bbb8-->
| **U-Net latent ($7 \times 7 \times 4$)** | Flow matching standard en vitesse sur $\mathbf{z}_t$ | Réduit le coût par pas de **$13\text{--}17\times$** ($200 \to 12\text{ GFLOP}$) | Essentiel pour les modèles convolutifs haute résolution ($512^2+$) |

<!--en:760381f0-->
| **Découpage en patchs du DiT** | Conv. de pas $p$ $\to L = (H/p)(W/p)$ jetons | $p = 4$ projette $28 \times 28$ en $L = 49$ jetons ($16$ pixels chacun) | Choisir $p$ pour équilibrer l'attention quadratique $O(L^2)$ et la taille d'un patch |

<!--en:c0a32bca-->
| **Modulation `adaLN-Zero`** | $\mathbf{X} + \mathbf{g} \odot f\big(\mathrm{LN}(\mathbf{X}) \odot (\mathbf{1} + \mathbf{a}) + \mathbf{b}\big)$ | Sortie initiale identiquement $\mathbf{0}$ ; stabilise les DiT profonds | Initialiser à zéro toutes les portes de conditionnement et la couche finale |

<!--en:0fbe1911-->
| **Échelle U-Net face au DiT** | Hiérarchie convolutive face aux jetons isotropes | Le U-Net gagne à $\le 200\text{ GFLOP}$ ; pente plus raide pour le DiT | Utiliser un U-Net à petit budget ; passer au DiT à grande échelle de calcul |
