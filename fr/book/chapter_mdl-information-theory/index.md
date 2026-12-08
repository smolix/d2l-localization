<!--en:e436e849-->
# Théorie de l'information et divergences

<!--en:6ef8edf1-->
La plupart des modèles de cet ouvrage sont entraînés en minimisant une perte d'entropie croisée : celle-ci traduit l'objectif informel consistant à attribuer une probabilité élevée aux résultats observés en une fonction objectif lisse adaptée à la descente de gradient. Mais que mesure réellement cette valeur numérique ? Lorsqu'un modèle de langage affiche 1,2 nat par caractère, jusqu'où cette perte pourrait-elle théoriquement descendre, et que comparons-nous lorsque nous remplaçons l'entropie croisée par la pénalité KL d'un autoencodeur variationnel ou par le critique d'un réseau antagoniste génératif ?

<!--en:666cb776-->
Claude Shannon répondit à ces questions en 1948 en s'interrogeant sur l'efficacité maximale avec laquelle un message peut traverser une ligne bruitée. Sa mesure de l'imprévisibilité, l'*entropie*, fixe le plancher absolu sous lequel l'entropie croisée d'aucun modèle ne peut descendre (:numref:`subsec_info_theory_basics`). Trois conséquences irrigueront tout l'apprentissage profond. Premièrement, l'entropie croisée dépasse l'entropie des données de la *divergence KL* des données vers le modèle, laquelle ne s'annule que lorsque les deux lois coïncident. Deuxièmement, la perte totale d'un modèle exprimée en bits correspond littéralement à la taille d'un fichier compressé à deux bits de surcoût près, conférant à la perplexité d'un modèle de langage (:numref:`subsec_perplexity`) une signification opérationnelle directe. Troisièmement, des critiques appris ne fournissent que des bornes inférieures sur les divergences et l'information partagée : en apprentissage contrastif, identifier le bon partenaire parmi $N$ candidats certifie au plus $\log N$ nats, et des critiques antagonistes trop faibles (:numref:`sec_gan_objectives`) peuvent faire paraître proches des distributions pourtant éloignées.

<!--en:75196a36-->
Le chapitre s'articule en trois parties. La première développe l'entropie et l'entropie croisée (:numref:`sec_mdl-information_theory`), puis relie directement la perte logarithmique à la compression sans perte et à la perplexité (:numref:`sec_mdl-coding-compression`). La deuxième examine une défaillance majeure des divergences fondées sur des rapports de densités (:numref:`sec_mdl-divergences-distances`) : dès que les échantillons du modèle ne recouvrent pas le support des données, la divergence KL explose et les $f$-divergences bornées saturent avec un gradient nul. Comparer les espérances de fonctions test lisses ou des coûts de transport optimal (:numref:`sec_mdl-test-functions-transport`) rétablit des gradients informatifs, tandis que l'alignement des pentes de la log-densité (:numref:`sec_mdl-scores`) permet de comparer des modèles non normalisés sans fonction de partition inextricable. La troisième partie étudie les couples de variables aléatoires à travers l'information mutuelle, l'inégalité de traitement des données, l'inégalité de Fano et le goulot d'étranglement de l'information (:numref:`sec_mdl-mutual-information`), avant d'aboutir à l'estimation sur échantillons et à InfoNCE (:numref:`sec_mdl-mi-estimation`) ; ces deux dernières sections peuvent se lire de façon autonome sitôt après la :numref:`sec_mdl-information_theory` si vous préférez réserver le transport et les scores pour le :numref:`chap_gans` et le :numref:`chap_diffusion`.

<!--en:6168ab04-->
Nous supposons connues l'inégalité de Jensen (:numref:`chap_mdl-optimization`), les lois conditionnelles et le maximum de vraisemblance (:numref:`chap_mdl-probability-statistics`). Les codes correcteurs d'erreurs, la complexité de Kolmogorov et la géométrie de l'information font l'objet d'un tour d'horizon dans la :numref:`sec_mdl-information-theory-further-reading`.

<!--en:bb63df72-->
Théorie de l'information et divergences<br>**entropie · entropie croisée · codage de source · f-divergences · transport optimal · scores · information mutuelle**

<!--en:a1b635eb-->
::: {.slide title="Pourquoi entraîner les modèles avec l'entropie croisée ?"}

<!--en:d19f72f6-->
[Questions centrales du chapitre §{num:chap_mdl-information-theory}]{.kicker}

<!--en:4220ee9e-->
- **Que mesure la valeur d'une perte ?** Toute perte d'entropie croisée se scinde en un plancher irréductible lié aux données et un écart de divergence positif : $\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q) \ge H(P)$.

<!--en:f8366967-->
- **Pourquoi la perte logarithmique est-elle une taille de fichier ?** Le codage arithmétique compresse $n$ symboles sous $q(x_i \mid x_{<i})$ en $n\,\textrm{CE}_2(P, Q) + 2$ bits.

<!--en:0ba6ec15-->
- **Que faire lorsque la divergence KL explose ?** Le transport optimal ($W_1$), la MMD à noyau et le score matching comparent des distributions à partir des seuls échantillons ou des seules pentes.

<!--en:7eb76565-->
::: {.slide title="Trois théorèmes fondamentaux pour la pratique"}

<!--en:787799c2-->
[Piliers mathématiques]{.kicker}

<!--en:5e149f89-->
- **Inégalité de Gibbs (§{sec_mdl-information_theory}) :** $D_{\textrm{KL}}(P \| Q) \ge 0$ ($= 0 \iff P = Q$), de sorte qu'aucun classifieur ne peut descendre sous l'entropie conditionnelle des étiquettes $H(Y \mid X)$.

<!--en:5c3a99c4-->
- **Codage de source (§{sec_mdl-coding-compression}) :** l'inégalité de Kraft ($\sum_i 2^{-\ell_i} \le 1$) et le codage arithmétique transforment tout LLM causal en compresseur sans perte.

<!--en:efa94483-->
- **Critiques variationnels (§§{sec_mdl-divergences-distances}–§{num:sec_mdl-mi-estimation}) :** $f$-GAN et InfoNCE minorent les divergences et l'information mutuelle à partir d'échantillons ; la borne InfoNCE plafonne à $\log N$ nats pour une taille du lot $N$.

<!--en:6045bd7e-->
::: {.slide title="Plan du chapitre §{num:chap_mdl-information-theory} : sept sections reliées"}

<!--en:00be04d1-->
[Architecture du chapitre]{.kicker}

<!--en:466fc526-->
- **Volet 1 : perte logarithmique, codage et perplexité (§§{sec_mdl-information_theory}–§{num:sec_mdl-coding-compression}) :** surprise, entropie de Shannon, plancher de Gibbs, lissage des étiquettes, distillation, inégalité de Kraft, codage arithmétique, MDL, AEP et perplexité.

<!--en:c2ba23fe-->
- **Volet 2 : divergences, transport et scores (§§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}) :** $f$-divergences, inégalité de Pinsker, $f$-GAN, IPM, MMD à noyau, distance de Wasserstein $W_1$, transport de Sinkhorn, identité de Stein, score matching et KSD.

<!--en:69a456db-->
- **Volet 3 : dépendance et bornes contrastives (§§{sec_mdl-mutual-information}–§{num:sec_mdl-mi-estimation}) :** information mutuelle, inégalité de traitement des données, inégalité de Fano, goulot d'étranglement de l'information, plus proches voisins KSG, plafond de McAllester-Stratos et InfoNCE.

<!--en:c98d44c1-->
::: {.slide title="Choisir une comparaison de lois selon l'accès disponible"}

<!--en:34675d55-->
[Guide pratique de décision]{.kicker}

<!--en:03a980b7-->
- **Densité normalisée $q_{\boldsymbol{\theta}}(\mathbf{x}) > 0$ :** minimiser la **divergence KL directe** $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$ par maximum de vraisemblance (couverture des modes).

<!--en:98fc89e4-->
- **Cible non normalisée $\tilde{p}(\mathbf{z}, \mathbf{x})$ et densité $q_{\boldsymbol{\theta}}$ calculable :** minimiser la **divergence KL inverse** $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P)$ par inférence variationnelle / ELBO (recherche de mode).

<!--en:c8340f17-->
- **Générateur implicite d'échantillons ou modèle à énergie :** recourir à la **MMD à noyau** ou à **Wasserstein $W_1$** lorsque seuls des échantillons sont accessibles, ou à la **divergence de Fisher** / **KSD** lorsque seul le score $-\nabla_{\mathbf{x}}E_{\boldsymbol{\theta}}$ est calculable.

<!--en:0abd062d-->
::: {.slide title="Bancs d'essai fils conducteurs et parcours de lecture"}

<!--en:2aa2f8db-->
[Comment parcourir ce chapitre]{.kicker}

<!--en:8e50e6b0-->
Chaque borne théorique de ce chapitre est mise à l'épreuve sur des bancs d'essai concrets et reproductibles :

<!--en:7076359f-->
- **Bancs d'essai discrets :** la source dyadique $(\tfrac12, \tfrac14, \tfrac18, \tfrac18)$, le couple asymétrique $P = (0.6, 0.3, 0.1)$ face à $Q = (0.2, 0.5, 0.3)$, le bit inversé ($\delta = 0.1$) et la compression caractère par caractère de *The Time Machine*.

<!--en:3fb67706-->
- **Bancs d'essai continus :** gaussiennes décalées et mises à l'échelle $\mathcal{N}(0, 1)$ face à $\mathcal{N}(d, \sigma^2)$, mélanges gaussiens bimodaux (répartition $70/30$) et couple gaussien bivarié corrélé à $\rho = 0.9$ et $\rho = 0.99$.

<!--en:832e47e3-->
- **Trois parcours modulaires :**
  1. **Perte logarithmique et modèles de langage (§§{sec_mdl-information_theory}–§{num:sec_mdl-coding-compression}) :** lecture directe pour l'apprentissage supervisé et la perplexité.
  2. **Comparaisons pour la modélisation générative (§§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}) :** socle indispensable pour les GAN, le flow matching et les modèles de diffusion.
  3. **Dépendance et apprentissage contrastif (§§{sec_mdl-mutual-information}–§{num:sec_mdl-mi-estimation}) :** autonome après §{sec_mdl-information_theory} ; lecture directe pour les VAE, SimCLR et CLIP.
