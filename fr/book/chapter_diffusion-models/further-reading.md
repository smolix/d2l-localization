<!--en:7902ddfd-->
# Lectures complémentaires

<!--en:243f93d1-->
Cette section rassemble des monographies, des tutoriels, des implémentations de référence et des articles fondateurs prolongeant les méthodes développées dans ce chapitre.

<!--en:21b2a03a-->
## Monographies, cours et code

<!--en:08face5d-->
- [*The Principles of Diffusion Models*](https://arxiv.org/abs/2510.21890) :cite:`Lai.Song.Kim.ea.2025` établit les modèles de diffusion suivant les approches variationnelle, fondée sur le score et fondée sur le flot, et montre comment elles se rejoignent.

<!--en:7dd3f191-->
- Les [notes de cours, conférences et travaux pratiques](https://diffusion.csail.mit.edu/) du cours 6.S184 du MIT :cite:`Holderrieth.Erives.2025` couvrent le flow matching, les transformeurs de diffusion latente et la diffusion discrète.

<!--en:7224b94e-->
- [*Diffusion Meets Flow Matching*](https://diffusionflow.github.io/) :cite:`Gao.Hoogeboom.Heek.ea.2024` illustre à l'aide de figures interactives l'équivalence entre DDIM et l'échantillonneur d'Euler en flow matching à un reparamétrage du calendrier près.

<!--en:94286aad-->
- [*Flow Matching Guide and Code*](https://arxiv.org/abs/2412.06264) :cite:`Lipman.Havasi.Holderrieth.ea.2024` et sa [bibliothèque](https://github.com/facebookresearch/flow_matching) fournissent des démonstrations complètes ainsi qu'un code de référence pour la :numref:`sec_diffusion-gaussian-paths`.

<!--en:ecb3c42c-->
- [*Step-by-Step Diffusion*](https://arxiv.org/abs/2406.08929) :cite:`Nakkiran.Bradley.Zhou.ea.2025` établit les échantillonneurs déterministes et stochastiques (:numref:`sec_diffusion-integration` et :numref:`sec_diffusion-samplers`) à partir des probabilités élémentaires, sans calcul stochastique.

<!--en:292b57c7-->
- Le [blog](https://sander.ai/) de Sander Dieleman analyse le débruitage dans l'espace fréquentiel :cite:`Dieleman.2024`, les représentations latentes :cite:`Dieleman.2025`, les applications de flot :cite:`Dieleman.2026`, ainsi que la diffusion continue face à la diffusion discrète pour le langage :cite:`Dieleman.2026b`.

<!--en:f4863c1d-->
- Parmi les implémentations de référence figurent le [dépôt officiel de DDPM](https://github.com/hojonathanho/diffusion) :cite:`ho2020denoising`, le [dépôt Score SDE](https://github.com/yang-song/score_sde_pytorch) :cite:`song2021score` et le [dépôt MDLM](https://github.com/kuleshov-group/mdlm) :cite:`Sahoo.Arriola.Schiff.ea.2024`.

<!--en:c50e15d7-->
- Le [cours *Deep Generative Models*](https://kuleshov-group.github.io/dgm-website/) :cite:`Kuleshov.2023`, le [tutoriel sur les modèles fondés sur le score](https://yang-song.net/blog/2021/score/) de Yang Song :cite:`Song.2021`, l'article [*What Are Diffusion Models ?*](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) de Lilian Weng :cite:`Weng.2021` et :citet:`Luo.2022` proposent des synthèses accessibles sur le score matching et la diffusion variationnelle.

<!--en:bad89039-->
Cinq articles originaux sont particulièrement fondateurs : :citet:`Karras.Aittala.Aila.ea.2022` (EDM) dissocient l'échantillonneur, le préconditionnement et le calendrier de bruit ; :citet:`Esser.Kulal.Blattmann.ea.2024` (Stable Diffusion 3) associent le flot rectifié à des transformeurs de diffusion multimodaux ; :citet:`Lu.Zhou.Bao.ea.2025` (DPM-Solver++) analysent les solveurs d'ordre élevé sous guidage ; :citet:`Lu.Song.2025` (sCM) stabilisent à grande échelle les modèles de cohérence en temps continu ; enfin, :citet:`Sahoo.Arriola.Schiff.ea.2024` (MDLM) donnent une formulation épurée de la diffusion discrète masquée. Des sujets connexes sont traités dans la :numref:`sec_gan-further-reading` (distillation antagoniste et par appariement de distributions, évaluation FID) ainsi que dans la :numref:`sec_mdl-dynamics-further-reading` (intégrateurs exponentiels, bornes d'erreur sur le score et ponts de Schrödinger).

<!--en:0bde3a80-->
## Modèles fondés sur l'énergie et score matching

<!--en:358d6d8c-->
**Entraînement des modèles fondés sur l'énergie.** :citet:`Song.Kingma.2021` passent en revue l'entraînement par maximum de vraisemblance des densités non normalisées. La divergence contrastive initialise de courtes chaînes MCMC sur les données :cite:`Hinton.2002`, ce qui empêche le mélange entre modes séparés (:numref:`sec_diffusion-denoising`), tandis que la divergence contrastive persistante conserve les états des chaînes d'une mise à jour des paramètres à la suivante :cite:`Tieleman.2008,Du.Mordatch.2019`.

<!--en:2edb1f15-->
**Estimation contrastive par rapport au bruit.** Plutôt que d'éliminer la constante de normalisation par dérivation, :citet:`Gutmann.Hyvarinen.2012` la traitent comme un paramètre apprenable et entraînent le modèle par régression logistique face à une distribution de bruit connue.

<!--en:49172c91-->
**Limites du score matching.** L'insensibilité de la divergence de Fisher aux poids des modes séparés par des vallées de faible densité (:numref:`sec_diffusion-denoising`) est analysée par :citet:`Wenliang.Kanagawa.2020`, et :citet:`Koehler.Heckett.Risteski.2022` encadrent l'efficacité statistique du score matching à l'aide de constantes isopérimétriques.

<!--en:843ff3c7-->
**Heuristiques d'échelles de bruit.** :citet:`Song.Ermon.2020` ont formulé quatre règles pratiques pour les échelles géométriques de bruit (:numref:`sec_diffusion-gaussian-paths`) : caler le niveau de bruit maximal sur la distance maximale entre paires d'exemples d'entraînement, choisir des niveaux adjacents suffisamment proches pour que leurs couronnes de forte probabilité se chevauchent (exercice :exref:`ex_gaussian-paths-ladder-spacing` de la :numref:`sec_diffusion-gaussian-paths`), ajuster le pas de Langevin et appliquer une moyenne mobile exponentielle aux poids.

<!--en:43c71512-->
**Méthodes bayésiennes empiriques.** La formule de Tweedie trouve son origine dans l'estimation bayésienne empirique :cite:`Robbins.1956`, et :citet:`Efron.2011` en a popularisé l'emploi pour corriger le biais de sélection dans l'estimation en grande dimension.

<!--en:6b534ab1-->
## Réseaux pour l'image et guidage

<!--en:f06c3c9d-->
**Architectures U-Net à grande échelle.** :citet:`Dhariwal.Nichol.2021` (ADM) ont enrichi le U-Net de DDPM d'une attention multi-résolution, d'un rééchantillonnage résiduel et d'une normalisation par groupes adaptative. :citet:`Karras.Aittala.Lehtinen.ea.2024` (EDM2) ont repensé le U-Net afin de préserver les amplitudes des activations et des poids, et ont introduit la reconstruction a posteriori de moyennes mobiles exponentielles à partir de points de sauvegarde périodiques.

<!--en:6f1d843b-->
**Guidage sans saturation.** De fortes échelles de guidage peuvent saturer l'intensité des pixels (exercice :exref:`ex_image-diffusion-thresholding` de la :numref:`sec_diffusion-images`). :citet:`Sadat.Hilliges.Weber.2025` décomposent la correction de guidage en composantes parallèle et orthogonale à la prédiction conditionnelle, en amortissant la composante parallèle afin d'éviter la saturation.

<!--en:8ecba538-->
**Conditionnement spatial.** ControlNet :cite:`Zhang.Rao.Agrawala.2023` conditionne un modèle texte-image préentraîné sur des cartes spatiales (contours, profondeur, pose) à l'aide d'une copie entraînable de l'encodeur reliée par des couches initialisées à zéro.

<!--en:d3bea0c1-->
## Évaluation, mémorisation et généralisation

<!--en:a8fd78b6-->
**Alignement avec l'instruction générative.** Comme la distance de Fréchet mesure la proximité entre distributions plutôt que le respect de l'instruction générative (prompt), CLIPScore :cite:`Hessel.Holtzman.Forbes.ea.2021` évalue la similarité image-légende dans un espace de plongement conjoint, tandis que GenEval :cite:`Ghosh.Hajishirzi.Schmidt.2023` vérifie le nombre, la position et les attributs des objets à l'aide d'un détecteur d'objets.

<!--en:26873971-->
**Mémorisation.** :citet:`Carlini.Hayes.Nasr.ea.2023` extraient des quasi-doublons d'images d'entraînement à partir de grands modèles texte-image, et :citet:`Biroli.Bonnaire.deBortoli.ea.2024` mettent en évidence des régimes dynamiques distincts dans le processus inverse correspondant à l'engagement vers une classe (spéciation) et à la mémorisation d'un point d'entraînement (effondrement).

<!--en:f95f5085-->
**Généralisation des modèles de débruitage.** Bien que le minimiseur empirique exact de l'objectif de débruitage mémorise tout jeu d'entraînement fini, :citet:`Bertrand.Gagneux.Massias.ea.2025` montrent que le bruit présent dans la cible ne suffit pas à expliquer la généralisation. Des modèles de débruitage entraînés sur des sous-ensembles disjoints apprennent des champs de score quasiment identiques :cite:`Kadkhodaie.Guth.Simoncelli.ea.2024`, largement gouvernés par la localité et l'équivariance convolutives :cite:`Kamb.Ganguli.2025` ; voir la synthèse proposée par :citet:`Massias.Bertrand.2026`.

<!--en:d29b7e35-->
## Échantillonneurs, édition et problèmes inverses

<!--en:f945cc79-->
**Solveurs pour l'échantillonnage guidé.** De grandes échelles de guidage déstabilisent les solveurs d'ordre élevé fondés sur la prédiction du bruit (exercice :exref:`ex_samplers-dpm-solver` de la :numref:`sec_diffusion-samplers`). DPM-Solver++ :cite:`Lu.Zhou.Bao.ea.2025` paramètre alors les mises à jour multipas en fonction de l'estimation de l'image propre, et UniPC :cite:`Zhao.Bai.Rao.ea.2023` y ajoute une étape correctrice sans surcoût d'évaluation.

<!--en:278a52df-->
**Stochasticité dans les solveurs d'EDO.** :citet:`Karras.Aittala.Aila.ea.2022` injectent une faible quantité de bruit avant chaque pas de Heun, tandis que l'échantillonnage Restart :cite:`Xu.Deng.Cheng.ea.2023` alterne intégration déterministe de l'EDO et sauts de bruit direct plus amples afin de contracter l'erreur de discrétisation accumulée.

<!--en:c02f2f27-->
**Inversion exacte.** Comme l'inversion DDIM (:numref:`sec_diffusion-samplers`) accumule une erreur de discrétisation sous guidage sans classifieur, l'inversion à texte nul :cite:`Mokady.Hertz.Aberman.ea.2023` optimise le plongement non conditionnel autour d'une trajectoire non guidée, tandis qu'EDICT :cite:`Wallace.Gokul.Naik.2023` recourt à des transformations affines couplées pour garantir une inversibilité exacte.

<!--en:d5ace9b1-->
**Problèmes inverses sans réentraînement.** Pour des problèmes inverses linéaires tels que le défloutage ou la super-résolution, Diffusion Posterior Sampling (DPS) :cite:`Chung.Kim.Mccann.ea.2023` approche le gradient de vraisemblance de la mesure en la moyenne a posteriori $\hat{\mathbf{x}}_0(\mathbf{x}_t)$, et DDRM :cite:`Kawar.Elad.Ermon.ea.2022` opère dans le domaine spectral de l'opérateur de mesure.

<!--en:01e8f000-->
## Calendriers, pondération et vraisemblance

<!--en:d3bf9c07-->
**Variances inverses apprises.** Parallèlement au calendrier cosinus (:numref:`sec_diffusion-gaussian-paths`), :citet:`Nichol.Dhariwal.2021` paramètrent la variance inverse comme une interpolation apprise entre $\tilde\beta_k$ et $\beta_k$, entraînée sur la borne variationnelle.

<!--en:ad9f0f6f-->
**Pondération Min-SNR.** :citet:`Hang.Gu.Li.ea.2023` pondèrent l'erreur quadratique sur l'image propre par $\min(\mathrm{SNR}_t, \gamma)$ (ce qui revient à pondérer l'erreur sur le bruit par $\min(1, \gamma e^{-\lambda})$), évitant ainsi que les étapes à faible bruit ne dominent les mises à jour de gradient.

<!--en:189c8f12-->
**Optimisation de la vraisemblance.** Les modèles de diffusion variationnels (VDM) :cite:`Kingma.Salimans.Poole.ea.2021` optimisent le calendrier de bruit de manière à minimiser la variance de l'estimateur de l'ELBO ; :citet:`Song.Durkan.Murray.ea.2021` établissent le calendrier de pondération de vraisemblance pour le score matching en temps continu ; enfin, :citet:`Zheng.Lu.Chen.ea.2023` améliorent l'entraînement et l'évaluation de la vraisemblance exacte pour l'EDO de flot de probabilité.

<!--en:6e0a285c-->
## Espaces latents, texte et vidéo

<!--en:2b27eb53-->
**Conditionnement textuel.** Les grands modèles texte-image se conditionnent sur des encodeurs de texte figés tels que CLIP :cite:`radford2021learning` ou T5 :cite:`raffel2020exploring` par attention croisée (:numref:`sec_diffusion-latent`) ou par auto-attention conjointe image-texte :cite:`Esser.Kulal.Blattmann.ea.2024` ; :citet:`saharia2022photorealistic` ont montré qu'augmenter la taille de l'encodeur textuel améliore davantage l'alignement avec l'instruction que d'agrandir le U-Net.

<!--en:e46427f5-->
**Alignement de représentations et autoencodeurs.** REPA :cite:`Yu.Kwak.Jang.ea.2025` accélère l'entraînement des DiT latents en alignant leurs états cachés intermédiaires sur un encodeur visuel préentraîné. Les autoencodeurs à compression profonde (DC-AE) :cite:`Chen.Cai.Chen.ea.2025` poussent le sous-échantillonnage spatial au-delà d'un facteur $8\times$, tandis que les autoencodeurs de représentation :cite:`Zheng.Ma.Tong.ea.2026` associent un encodeur sémantique figé (tel que DINO) à un décodeur appris.

<!--en:f2481849-->
**Génération de vidéos.** Les modèles de diffusion vidéo mobilisent des autoencodeurs spatiotemporels 3D ainsi qu'une attention factorisée ou conjointe sur l'espace et le temps :cite:`Ho.Salimans.Gritsenko.ea.2022,Blattmann.Dockhorn.Kulal.ea.2023,Polyak.Zohar.Brown.ea.2024`.

<!--en:0456db4f-->
## Génération en peu d'étapes

<!--en:90de5be8-->
**Distillation progressive et distillation du guidage.** La distillation progressive :cite:`Salimans.Ho.2022` divise itérativement par deux le nombre d'étapes d'un enseignant et a introduit la prédiction de $\mathbf{v}$ pour garantir la stabilité numérique à faible SNR. :citet:`Meng.Rombach.Gao.ea.2023` distillent le guidage sans classifieur en une seule passe conditionnée par l'échelle de guidage $\gamma$.

<!--en:510cb2e1-->
**Cohérence et applications de flot à grande échelle.** L'entraînement de cohérence amélioré (iCT) :cite:`Song.Dhariwal.2024` s'affranchit de l'enseignant en temps discret, tandis que sCM :cite:`Lu.Song.2025` stabilise l'entraînement de cohérence en temps continu à l'échelle d'ImageNet au moyen de chemins trigonométriques et d'une normalisation des tangentes. MeanFlow amélioré :cite:`Geng.Lu.Wu.ea.2026` effectue directement la régression sur les vitesses instantanées, et :citet:`Boffi.Albergo.VandenEijnden.2025` analysent l'autodistillation à travers les identités eulérienne, lagrangienne et compositionnelle des applications de flot.

<!--en:cc839eee-->
## Diffusion discrète

<!--en:ccc7c374-->
**Noyaux alternatifs et remasquage.** Le flow matching discret :cite:`Gat.Remez.Shaul.ea.2024` formule la génération discrète au moyen de chemins de probabilité sur le simplexe. Les noyaux de corruption uniformes autorisent la révision des jetons à toute étape, et :citet:`Sahoo.Deschenaux.Gokaslan.ea.2025` relient la diffusion discrète uniforme à une diffusion gaussienne seuillée. ReMDM :cite:`Wang.Schiff.Sahoo.ea.2025` introduit le remasquage dans la diffusion absorbante, et :citet:`Kim.Shah.Kontonis.ea.2025` mettent en évidence l'effet déterminant du démasquage ordonné par la confiance sur des tâches de raisonnement telles que le Sudoku.

<!--en:badadf1b-->
**Modèles de langage par diffusion.** LLaDA :cite:`Nie.Zhu.You.ea.2025` entraîne à partir de zéro un modèle de langage par diffusion masquée de 8 milliards de paramètres (8B), tandis que Dream :cite:`Ye.Xie.Zheng.ea.2025` part d'un modèle autorégressif préentraîné. La diffusion par blocs :cite:`Arriola.Gokaslan.Chiu.ea.2025` combine génération autorégressive d'un bloc à l'autre et diffusion parallèle au sein de chaque bloc, et Fast-dLLM :cite:`Wu.Zhang.Xue.ea.2026` y adjoint la réutilisation du cache KV (:numref:`sec_kv-cache`). :citet:`Zheng.Chen.Mao.ea.2025` avertissent que l'échantillonnage Gumbel-max en précision 32 bits abaisse artificiellement la température d'échantillonnage, embellissant la perplexité générative rapportée au détriment de l'entropie des échantillons.

<!--en:224e09cf-->
## Post-entraînement et applications au-delà de la vision et du texte

<!--en:6f051c20-->
**Apprentissage par renforcement et optimisation des préférences.** DDPO :cite:`Black.Janner.Du.ea.2024` et Flow-GRPO :cite:`Liu.Liu.Liang.ea.2025` appliquent des mises à jour par gradient de politique (:numref:`sec_rl_sequences`) aux transitions inverses stochastiques des modèles de diffusion et de flot. Diffusion-DPO :cite:`Wallace.Dang.Rafailov.ea.2024` adapte l'optimisation directe des préférences en substituant l'ELBO de diffusion à la log-vraisemblance incalculable du modèle.

<!--en:aafea46a-->
**Audio, robotique et protéines.** DiffWave :cite:`Kong.Ping.Huang.ea.2021` applique la diffusion aux formes d'onde audio brutes. Les politiques par diffusion :cite:`Chi.Feng.Du.ea.2023` modélisent des trajectoires multimodales d'actions robotiques conditionnées par des observations visuelles, évitant l'effondrement sur la moyenne propre à la régression directe de politique par erreur quadratique. Enfin, les modèles multimodaux de protéines :cite:`Campbell.Yim.Barzilay.ea.2024` diffusent conjointement des coordonnées atomiques 3D continues et des séquences discrètes d'acides aminés.

<!--en:f75d086a-->
[Discussions](https://d2l.discourse.group/t/36894)
