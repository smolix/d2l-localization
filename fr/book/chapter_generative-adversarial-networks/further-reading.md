<!--en:7902ddfd-->
# Lectures complémentaires

<!--en:34c6c7c0-->
Cette section relie les concepts fondamentaux du chapitre (estimation de rapports de densités, formulations par divergences, objectifs relativistes, pénalités de gradient et post-entraînement antagoniste) à la littérature plus large et aux implémentations open source.

<!--en:2683e95e-->
## Points d'entrée recommandés et dépôts de code

<!--en:e2cac79e-->
1. **Convergence locale et pénalités de gradient :** :citet:`Mescheder.Geiger.Nowozin.2018` démontrent le théorème de convergence locale cité dans la :numref:`sec_gan_convergence`, établissant que les pénalités de gradient centrées en zéro ($R_1$ et $R_2$) stabilisent les mises à jour de gradient alternées au voisinage de l'équilibre, là où l'écrêtage des poids et les pénalités centrées en un (WGAN-GP) échouent. Leur [dépôt sur la stabilité des GAN](https://github.com/LMescheder/GAN_stability) inclut des implémentations du Dirac-GAN et des régularisateurs $R_1$/$R_2$.

<!--en:16e9e296-->
2. **Référence GAN modernisée (R3GAN) :** :citet:`Huang.Gokaslan.Kuleshov.ea.2024` associent la perte d'appariement relativiste aux pénalités $R_1 + R_2$ et à des blocs convolutifs modernes, montrant qu'un objectif bien régularisé rend superflus bon nombre des stabilisateurs architecturaux ad hoc des premiers GAN ([dépôt officiel de R3GAN](https://github.com/brownvc/R3GAN)).

<!--en:971361fe-->
3. **Métriques d'évaluation (précision, rappel, FID, KID) :** :citet:`Kynkaanniemi.Karras.Laine.ea.2019` introduisent les métriques de précision et de rappel aux $k$ plus proches voisins de la :numref:`subsec_gan_precision_recall`, dissociant la fidélité des échantillons de la couverture des modes. Le [dépôt StyleGAN3](https://github.com/NVlabs/stylegan3) :cite:`Karras.Aittala.Laine.ea.2021` fournit des implémentations de référence à pleine échelle de la FID, de la KID, de la précision et du rappel.

<!--en:fda0b759-->
4. **Distillation antagoniste de modèles de diffusion :** DMD2 :cite:`Yin.Gharbi.Park.ea.2024` combine la distillation de scores par adéquation de distributions avec un discriminateur entraîné face à des images réelles, permettant à un générateur élève en une seule étape de surpasser son modèle de diffusion enseignant à plusieurs étapes.

<!--en:e9b7586f-->
5. **Visualisation interactive et synthèses historiques :** le [tutoriel NIPS 2016](https://arxiv.org/abs/1701.00160) :cite:`Goodfellow.2016` et la [liste de bonnes pratiques ganhacks](https://github.com/soumith/ganhacks) résument les premières heuristiques d'entraînement des GAN, tandis que [GAN Lab](https://poloclub.github.io/ganlab/) :cite:`Kahng.Thorat.Chau.ea.2018` visualise dans le navigateur la dynamique 2D du générateur et du discriminateur. Dans un banc d'essai à grande échelle, :citet:`Lucic.Kurach.Michalski.ea.2018` démontrent que de nombreux objectifs antagonistes (:numref:`sec_gan_objectives`) atteignent une FID comparable à budget égal de réglage des hyperparamètres.

<!--en:9a32726f-->
## Objectifs et dynamique minimax

<!--en:0ad069d1-->
- **Schémas de codage des GAN aux moindres carrés (LSGAN) :** la :numref:`sec_gan_objectives` a montré que le discriminateur des moindres carrés 0–1 évalue $\tfrac14 \chi^2(p \,\|\, m)$. :citet:`Mao.Li.Xie.ea.2017` analysent des étiquettes cibles générales $b$ (réel), $a$ (généré) et $c$ (cible du générateur), montrant qu'au critique optimal l'objectif du générateur se réduit à $\tfrac14 (a + b - 2c)^2 + \tfrac14 (b - a)^2 \chi^2(p \,\|\, m)$, soit un multiple strictement positif de la même divergence du $\chi^2$ dès que $b \neq a$.

<!--en:66c091ce-->
- **Activations de sortie pour les $f$-GAN :** pour garantir que la sortie $t$ du critique appartienne au domaine où la conjuguée convexe $f^*(t)$ est finie (:numref:`sec_gan_objectives`), :citet:`Nowozin.Cseke.Tomioka.2016` appliquent à la sortie brute $v$ du réseau des activations $t(v)$ adaptées au domaine : l'identité pour la divergence KL directe, $-e^{-v}$ pour la divergence KL inverse ($t < 0$) et $\log 2 - \mathrm{softplus}(-v)$ pour celle de Jensen–Shannon ($t < \log 2$).

<!--en:5d940e57-->
- **Divergences relativistes générales :** :citet:`Jolicoeur-Martineau.2020` démontre que la valeur optimale étalonnée de l'objectif d'appariement relativiste (:numref:`sec_gan_relativistic`) définit une divergence valide pour toute fonction de gain concave $\ell$ vérifiant $\ell(0) = 0$, $\ell'(0) \neq 0$ et $\sup_{t > 0} \ell(t) > 0$.

<!--en:83ff3113-->
- **Algorithmes d'optimisation pour les problèmes minimax bilinéaires :** sur le problème bilinéaire $\min_\theta \max_\psi \theta\psi$, la descente de gradient simultanée de pas $h$ amplifie la distance à l'origine d'un facteur $\sqrt{1 + h^2}$ par itération. La méthode d'*extragradient* :cite:`Korpelevich.1976` évalue le gradient en un point d'essai anticipé, contractant la distance d'un facteur $\sqrt{1 - h^2 + h^4} < 1$ pour $0 < h < 1$. La *descente de gradient optimiste* :cite:`Daskalakis.Ilyas.Syrgkanis.ea.2018` approche cette anticipation à l'aide du gradient de l'itération précédente, et le momentum négatif :cite:`Gidel.Askari-Hemmat.Pezeshki.ea.2019` stabilise les mises à jour alternées. Tandis que ces méthodes modifient l'optimiseur, les GAN d'images à grande échelle modifient plutôt l'objectif au moyen des pénalités de gradient $R_1$/$R_2$ (:numref:`sec_gan_convergence`).

<!--en:6dbea5a1-->
## Écarts fixes face aux écarts appris

<!--en:cef17807-->
Peut-on entraîner directement un générateur par rapport à une distance fixe à deux échantillons sans réseau critique ? Les réseaux génératifs par adéquation de moments (Generative Moment Matching Networks) :cite:`Li.Swersky.Zemel.2015` minimisent une MMD à noyau fixe (:numref:`sec_gan_objectives`), l'estimation implicite du maximum de vraisemblance (IMLE) :cite:`Li.Malik.2018` associe chaque exemple réel à son plus proche échantillon généré pour prévenir l'abandon de modes, et les générateurs de Wasserstein par tranches (Sliced Wasserstein) :cite:`Deshpande.Zhang.Schwing.2018` moyennent des distances de transport optimal 1D selon des projections aléatoires. Sur les images naturelles, toutefois, les noyaux fixes dans l'espace des pixels et les projections aléatoires peinent à saisir les écarts perceptuels, ce qui motive l'apprentissage antagoniste du noyau dans MMD-GAN :cite:`Li.Chang.Cheng.ea.2017,Binkowski.Sutherland.Arbel.ea.2018`.

<!--en:acd8039a-->
## Architectures, espaces de caractéristiques et efficacité en données

<!--en:cff84a2d-->
- **Évolution architecturale (2015–2021) :** entre DCGAN :cite:`Radford.Metz.Chintala.2015` et R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024`, les avancées architecturales ont porté sur la stabilité d'entraînement et la synthèse à haute résolution : croissance progressive :cite:`Karras.Aila.Laine.ea.2017`, normalisation spectrale et auto-attention dans SAGAN et BigGAN :cite:`Miyato.Kataoka.Koyama.ea.2018,Zhang.Goodfellow.Metaxas.ea.2019,Brock.Donahue.Simonyan.2019`, ainsi que le réseau de projection latente, la modulation/démodulation de style et le rééchantillonnage sans repliement spectral de StyleGAN :cite:`Karras.Laine.Aila.2019,Karras.Laine.Aittala.ea.2020,Karras.Aittala.Laine.ea.2021`.

<!--en:65c9d879-->
- **Espaces de caractéristiques et écueils des métriques :** :citet:`Kynkaanniemi.Karras.Aittala.ea.2023` montrent que les caractéristiques d'Inception-v3 sont fortement façonnées par les frontières de classes d'ImageNet, tandis que les caractéristiques auto-supervisées de DINOv2 s'alignent mieux sur les jugements perceptuels humains :cite:`Stein.Cresswell.Hosseinzadeh.ea.2023,Karras.Aittala.Kynkaanniemi.ea.2024`. En outre, un redimensionnement d'images sujet au repliement spectral peut fausser la FID :cite:`Parmar.Zhang.Zhu.2022`, et le biais à échantillon fini de la FID varie en $O(1/n)$ avec une pente dépendante du modèle :cite:`Chong.Forsyth.2020`.

<!--en:4d1bda5c-->
- **Caractéristiques préentraînées dans le critique :** Projected GAN :cite:`Sauer.Chitta.Muller.ea.2021` et StyleGAN-T :cite:`Sauer.Karras.Laine.ea.2023` placent des têtes discriminatrices légères au-dessus d'architectures visuelles préentraînées figées, accélérant ainsi la convergence ; dans ce cas, l'évaluation doit toujours recourir à un extracteur de caractéristiques indépendant.

<!--en:caecb887-->
- **Amortissement des pénalités de gradient :** comme $R_1$ et $R_2$ exigent une rétropropagation du second ordre à travers le critique, StyleGAN2 n'évalue la pénalité qu'une fois tous les 16 mini-lots (*régularisation paresseuse*, proposée par :citet:`Karras.Laine.Aittala.ea.2020`), tandis que le post-entraînement de grands modèles de diffusion vidéo approche $R_1$ par différences finies sous de petites perturbations gaussiennes des entrées :cite:`Lin.Xia.Ren.ea.2025`.

<!--en:42142a37-->
- **Augmentation de données sans fuite :** sur les petits jeux de données, les critiques mémorisent rapidement les images d'entraînement (:numref:`sec_dcgan`). L'augmentation adaptative du discriminateur (ADA) :cite:`Karras.Aittala.Hellsten.ea.2020` et DiffAugment :cite:`Zhao.Liu.Lin.ea.2020` appliquent des transformations inversibles *sans fuite* à la fois aux images réelles et générées dans le graphe de gradient, empêchant le surapprentissage du critique sans altérer la distribution cible.

<!--en:84f41cf8-->
## Conditionnement, traduction d'images et systèmes hybrides modernes

<!--en:2a5e6f9e-->
- **Couches de modulation des caractéristiques :** la modulation affine par canal $a(c) \odot h + b(c)$ de la :numref:`sec_gan_conditional` se retrouve sous la forme de la normalisation par lots conditionnelle :cite:`De-Vries.Strub.Mary.ea.2017`, de FiLM :cite:`Perez.Strub.De-Vries.ea.2018`, de la normalisation par instance adaptative (AdaIN) pour le transfert de style :cite:`Huang.Belongie.2017` et de SPADE à variation spatiale pour la synthèse d'images sémantique :cite:`Park.Liu.Wang.ea.2019`.

<!--en:d13d9eec-->
- **Traduction d'image à image appariée et non appariée :** Pix2pix :cite:`Isola.Zhu.Zhou.ea.2017` associe un générateur U-Net à un discriminateur au niveau des patchs (PatchGAN) afin d'affiner la netteté des reconstructions $L_1$. CycleGAN :cite:`Zhu.Park.Isola.ea.2017` étend la traduction aux domaines non appariés en imposant une cohérence cyclique ($F(G(x)) \approx x$), bien que des applications cycliquement cohérentes puissent dissimuler de l'information source dans des perturbations stéganographiques de haute fréquence lorsque les domaines diffèrent en entropie :cite:`Chu.Zhmoginov.Sandler.2017`.

<!--en:900beb96-->
- **Segmenteurs visuels, distillation en peu d'étapes et vocodeurs :** dans les segmenteurs visuels (VQGAN, ViTok), les pertes antagonistes du décodeur échangent du PSNR pixel par pixel contre une meilleure qualité perceptuelle de reconstruction :cite:`Esser.Rombach.Ommer.2021,Hansen-Estruch.Yan.Chung.ea.2025,Hansen-Estruch.Chen.Ramanujan.ea.2026`. En distillation de modèles de diffusion, LADD :cite:`Sauer.Boesel.Dockhorn.ea.2024` (utilisé dans FLUX.1-schnell, :citet:`BlackForestLabs.2024`) et SDXL-Lightning :cite:`Lin.Wang.Yang.2024` appliquent des discriminateurs directement dans l'espace latent ou par patchs, tandis que MeanFlow :cite:`Geng.Deng.Bai.ea.2025` et les modèles de cohérence en temps continu :cite:`Lu.Song.2025` explorent des objectifs de régression en peu d'étapes sans critique. En synthèse vocale, RAF :cite:`Lee.Choi.2026` améliore BigVGAN :cite:`Lee.Ping.Ginsburg.ea.2023` grâce à l'objectif d'appariement relativiste de la :numref:`sec_gan_relativistic`.

<!--en:d598dcf4-->
- **Modèles à vraisemblance comme critiques implicites (DDO) :** l'optimisation discriminative directe (Direct Discriminative Optimization) :cite:`Zheng.Chen.Chen.ea.2025` affine un modèle à vraisemblance ou de diffusion $q_\theta$ par rapport à une copie de référence figée $q_{\textrm{ref}}$ en paramétrant directement le critique comme le rapport de log-vraisemblance $D_\theta(x) = \beta \log(q_\theta(x) / q_{\textrm{ref}}(x))$, éliminant ainsi tout réseau discriminateur distinct (exercice :exref:`ex_adversarial-losses-ddo-plays-log-loss`).

<!--en:78ea4de4-->
[Discussions](https://d2l.discourse.group/t/36874)
