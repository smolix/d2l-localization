<!--en:98cdb6cb-->
# Modèles de diffusion

<!--en:ae2dba21-->
Les générateurs antagonistes du :numref:`chap_gans` nécessitaient un second réseau, un discriminateur ou critique, car un générateur transformant du bruit en données ne dispose d'aucune cible de régression directe. Les modèles de diffusion et de *flow matching* construisent une cible de régression en corrompant progressivement chaque exemple d'entraînement par du bruit gaussien. Inverser un petit pas de bruit gaussien revient alors à estimer l'espérance conditionnelle de la donnée propre sachant l'observation bruitée.

<!--en:0904a9bc-->
Cette perspective réunit trois courants de recherche : la thermodynamique hors d'équilibre et les modèles probabilistes de diffusion par débruitage (DDPM) :cite:`sohl2015deep,ho2020denoising`, la modélisation générative par score (score-based generative modeling) :cite:`song2019generative,song2021score`, ainsi que le flow matching et les interpolants stochastiques :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023`. Dans chacune de ces trois formulations, un unique réseau de neurones apprend à prédire la donnée propre (ou, de manière équivalente, le bruit ajouté, le score $\nabla_{\mathbf{x}} \log p_t(\mathbf{x})$ ou la vitesse le long du chemin) à tout niveau de bruit $t \in [0, 1]$, puis un échantillonneur numérique intègre ces prédictions à rebours, du bruit pur en $t = 1$ jusqu'aux données en $t = 0$.

<!--en:d29c91cc-->
Remplacer l'objectif minimax antagoniste par une régression lève trois limitations des GAN : l'entraînement ne requiert qu'un seul réseau optimisé par erreur quadratique, la perte de régression pondérée fournit une borne variationnelle sur la log-vraisemblance (ainsi qu'une log-vraisemblance exacte via l'EDO de flot de probabilité), et l'objectif de vraisemblance pénalise les modes manquants. Tout au long de ce chapitre, notre formulation par défaut régresse la vitesse le long du chemin linéaire $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ :cite:`Esser.Kulal.Blattmann.ea.2024`, parallèlement au prédicteur de bruit de DDPM sur le chemin à préservation de variance.

<!--en:bcfb3e03-->
Les trois premières sections développent l'intégralité du socle mathématique et algorithmique sur un mélange bidimensionnel de trois gaussiennes, dont la densité exacte, le score, la moyenne a posteriori et le champ de vitesse s'expriment sous forme fermée. La :numref:`sec_diffusion-images` passe aux images de Fashion-MNIST en introduisant le U-Net conditionné en temps, l'évaluation par distance de Fréchet et le guidage sans classifieur (classifier-free guidance). Les quatre sections suivantes étudient l'échantillonneur (:numref:`sec_diffusion-samplers`), la borne de vraisemblance et l'espace de conception (:numref:`sec_diffusion-design-space`), la diffusion latente et les architectures à base de transformeurs (:numref:`sec_diffusion-latent`), puis la distillation en peu d'étapes par applications de flot (:numref:`sec_diffusion-few-step`). Enfin, la :numref:`sec_diffusion-discrete` étend la diffusion aux jetons (tokens) discrets en remplaçant le bruit gaussien par le masquage de jetons. Les démonstrations mathématiques plus détaillées figurent au :numref:`chap_mdl-dynamics`, et des tutoriels externes, cours et implémentations de référence sont rassemblés dans la :numref:`sec_diffusion-further-reading`.

<!--en:ff904380-->
Modèles génératifs par diffusion et par flots<br>**débruitage et scores · chemins de probabilité gaussiens · intégration d'EDO et d'EDS · U-Net et DiT · échantillonneurs rapides · masquage discret**

<!--en:76656029-->
::: {.slide title="Pourquoi la diffusion remplace le jeu minimax antagoniste"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:14851172-->
Un générateur projetant un bruit aléatoire vers les données ne dispose d'aucune cible de supervision directe, ce qui contraint les GAN à entraîner un discriminateur concurrent. La corruption gaussienne progressive crée une cible de régression explicite à chaque niveau de bruit :

<!--en:69e4cf4b-->
- **Régression à un seul réseau :** corrompre un exemple d'entraînement $\mathbf{x}_0$ en $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ permet à un unique réseau de régresser directement le point propre, le bruit ajouté, le score ou la vitesse par erreur quadratique.

<!--en:d614b1a5-->
- **Vraisemblances exactes et bornes :** la perte de débruitage pondérée borne la log-vraisemblance négative $-\log p_{\boldsymbol\theta}(\mathbf{x}_0)$, tandis que l'EDO déterministe de flot de probabilité fournit des log-densités exactes par changement de variables.

<!--en:9b7f684b-->
- **Garantie de couverture des modes :** minimiser l'espérance de la log-vraisemblance négative $\mathbb{E}_p[-\log p_{\boldsymbol\theta}] = H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$ pénalise fortement l'oubli du moindre mode des données.

<!--en:62dbfe0d-->
::: {.slide title="Chemins gaussiens et horloge commune du log-SNR"}

<!--en:7dd17f06-->
[Corruption directe et conventions temporelles]{.kicker}

<!--en:3958f321-->
Chaque modèle continu de ce chapitre interpole entre les données propres en $t = 0$ et un bruit gaussien centré réduit $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ en $t = 1$ :

<!--en:4e3aa045-->
- **Chemin linéaire (choix par défaut du flow matching) :** $\alpha_t = 1 - t$ et $\sigma_t = t$, déplaçant chaque paire d'entraînement à vitesse conditionnelle constante $\dot{\mathbf{x}}_t = \boldsymbol\epsilon - \mathbf{x}_0$.

<!--en:e712d695-->
- **Chemin à préservation de variance (VP, DDPM) :** $\alpha_t^2 + \sigma_t^2 = 1$, préservant une variance unitaire au long de $T = 1{,}000$ pas directs discrets.

<!--en:46f3992f-->
- **Horloge canonique du log-SNR :** $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ décroît de $+\infty$ en $t = 0$ à $-\infty$ en $t = 1$ ; les échantillonneurs intègrent toujours à rebours de $t = 1$ à $t = 0$.

<!--en:172b8637-->
::: {.slide title="Une seule moyenne a posteriori unifie quatre cibles de régression"}

<!--en:75ce520f-->
[Le socle mathématique]{.kicker}

<!--en:552bed7f-->
L'erreur quadratique étant minimisée par l'espérance conditionnelle sachant l'entrée, l'entraînement sur des cibles par exemple retrouve la moyenne a posteriori $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ :

<!--en:0c6810e1-->
- **Identité de Tweedie :** la moyenne a posteriori du point propre et la moyenne a posteriori du bruit $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$ déterminent le score de la densité marginale $p_t$ :
  $$\nabla_{\mathbf{x}_t} \log p_t(\mathbf{x}_t) = -\frac{\hat{\boldsymbol\epsilon}(\mathbf{x}_t)}{\sigma_t}$$

<!--en:e7977c67-->
- **Équivalence affine des cibles :** comme $\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0 + \sigma_t \hat{\boldsymbol\epsilon}$, la prédiction propre $\hat{\mathbf{x}}_0$, le bruit $\hat{\boldsymbol\epsilon}$, le score $\nabla \log p_t$ et la vitesse marginale $\mathbf{u}_t = \dot\alpha_t \hat{\mathbf{x}}_0 + \dot\sigma_t \hat{\boldsymbol\epsilon}$ sont des reparamétrisations affines les uns des autres.

<!--en:e8d2cc35-->
- **Intégration en temps inverse :** un solveur numérique d'EDO ou d'EDS intègre $\mathbf{u}_t(\mathbf{x})$ depuis $\mathbf{x}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ jusqu'à $\mathbf{x}_0$.

<!--en:9f3d2260-->
::: {.slide title="Traduire les conventions temporelles dans la littérature"}

<!--en:7c962db8-->
[Lire les articles de diffusion et de flow matching]{.kicker}

<!--en:19cde150-->
Les articles sur la diffusion placent les données propres en $t = 0$, tandis que de nombreux articles de flow matching inversent l'horloge et placent le bruit en $t = 0$ :

<!--en:9dc1a6ff-->
- **Convention du livre (standard en diffusion) :** les données propres sont en $t = 0$ ($\mathbf{x}_0$), le bruit pur en $t = 1$ ($\mathbf{x}_1 = \boldsymbol\epsilon$), et la génération intègre de $t = 1$ vers $t = 0$.

<!--en:9df74f98-->
- **Conversion des articles de flow matching :** remplacer leur temps $t_{\textrm{FM}}$ par $1 - t$, associer leur bruit initial $\mathbf{x}_0^{\textrm{FM}}$ à $\boldsymbol\epsilon$ et leur donnée cible $\mathbf{x}_1^{\textrm{FM}}$ à $\mathbf{x}_0$, puis inverser le signe de chaque vecteur vitesse ($\mathbf{v}_t^{\textrm{FM}} = -\mathbf{u}_{1-t}$).

<!--en:c84ca325-->
- **Vérification rapide par le log-SNR :** toujours vérifier si l'instant $t = 0.8$ d'un article correspond à un fort SNR ($\lambda > 0$, majoritairement des données) ou à un faible SNR ($\lambda < 0$, majoritairement du bruit).

<!--en:7818f8e3-->
::: {.slide title="Bancs d'essai fil conducteur du chapitre §{num:chap_diffusion}"}

<!--en:f3f40f68-->
[Ancrage empirique]{.kicker}

<!--en:12d83417-->
Chaque résultat théorique et chaque choix architectural sont testés sur des bancs d'essai contrôlés disposant de références exactes ou de métriques calibrées :

<!--en:675e2b20-->
- **Mélange gaussien 2D à trois modes (§{sec_diffusion-denoising}–§{num:sec_diffusion-integration}, §{sec_diffusion-design-space}, §{sec_diffusion-few-step}) :** poids $(0.5, 0.3, 0.2)$ et largeur $s = 0.5$, où densité exacte, score, moyenne a posteriori, vitesse et entropie ($\approx 2.5$ nats) sont connus sous forme fermée.

<!--en:8cfbe205-->
- **Pixels et variables latentes Fashion-MNIST (§{sec_diffusion-images}–§{num:sec_diffusion-few-step}) :** images $28 \times 28$ dans $[-1, 1]$ et représentations latentes de VAE $7 \times 7 \times 4$, évaluées par la distance de Fréchet (FD) face au plancher de référence réel-contre-réel à échantillon fini.

<!--en:086ba720-->
- **Séquences de jetons discrets (§{sec_diffusion-discrete}) :** paires sur grille $32 \times 32$ quantifiée et vêtements binaires de 784 jetons corrompus par masquage de jetons $[\textrm{M}]$.

<!--en:abec5550-->
::: {.slide title="Plan du chapitre §{num:chap_diffusion} : du score matching aux jetons"}

<!--en:123f19cf-->
[Guide d'étude]{.kicker}

<!--en:61afbee2-->
- **§§{sec_diffusion-denoising}–§{num:sec_diffusion-integration} Théorie fondamentale :** score matching par débruitage, formule de Tweedie, chemins gaussiens ($\lambda_t$) et transport inverse par EDO/EDS (un perceptron multicouche entraîné reproduit les poids de l'oracle 2D exact à $0.004$ près).

<!--en:a2ad194e-->
- **§§{sec_diffusion-images}–§{num:sec_diffusion-design-space} Images, solveurs rapides et espace de conception :** U-Net + CFG ($\approx 90\%$ d'accord de classe), solveurs de Heun et multipas à 20 NFE, ELBO continue ($w(\lambda) \equiv 1$) et préconditionnement EDM.

<!--en:1d327088-->
- **§§{sec_diffusion-latent}–§{num:sec_diffusion-discrete} Espace latent, génération en peu d'étapes et jetons discrets :** autoencodeurs KL + DiT `adaLN-Zero` ($>10\times$ moins de FLOP), distillation d'applications de flot à deux temps ($2$ sauts égalent $15$ pas d'Euler) et diffusion masquée absorbante ($0.17$ bpp).
