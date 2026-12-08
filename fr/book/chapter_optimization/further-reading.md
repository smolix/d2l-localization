<!--en:7902ddfd-->
# Lectures complémentaires

<!--en:c6951c42-->
Cette section rassemble les ouvrages de référence, articles de synthèse et travaux récents qui prolongent les méthodes étudiées dans ce chapitre. Les démonstrations mathématiques des taux de convergence cités dans le texte figurent dans le :numref:`chap_mdl-optimization` (accompagnées de références théoriques complémentaires dans la :numref:`sec_mdl-optimization-further-reading`), l'optimisation automatisée des hyperparamètres est traitée dans le :numref:`chap_hyperopt` et les systèmes d'entraînement distribué multi-accélérateurs sont abordés dans le :numref:`chap_performance`.

<!--en:7e6a74bc-->
## Ouvrages de référence, synthèses et guides pratiques

<!--en:af678677-->
* **Optimisation convexe et numérique :** :citet:`Boyd.Vandenberghe.2004` (*[Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)*) constituent la référence incontournable sur le conditionnement, la descente de gradient, la méthode de Newton (:numref:`sec_gd`) et la descente de plus forte pente en norme générale (:numref:`sec_muon`). :citet:`Nocedal.Wright.2006` (Numerical Optimization) proposent un exposé complet des méthodes de Newton, quasi-Newton, à recherche linéaire et à régions de confiance.

<!--en:06a2b213-->
* **Optimisation stochastique :** :citet:`Bottou.Curtis.Nocedal.2018` (*[Optimization Methods for Large-Scale Machine Learning](https://arxiv.org/abs/1606.04838)*) passent en revue les boules de bruit du gradient stochastique, la décroissance du pas (:numref:`sec_sgd`) et la réduction de variance.

<!--en:982305cd-->
* **Guides interactifs et manuels de praticiens :** l'article de Gabriel Goh *[Why Momentum Really Works](https://distill.pub/2017/momentum/)* (Distill, 2017) propose des visualisations interactives de l'amortissement critique et de la loi d'accélération en $\sqrt{\kappa}$ (:numref:`sec_momentum`) ; le billet de Jeremy Bernstein *[Deriving Muon](https://jeremybernste.in/writing/deriving-muon)* et :citet:`Bernstein.Newhouse.2024` unifient la descente de plus forte pente sur différentes boules de norme (:numref:`sec_muon`) ; le guide d'EleutherAI *[Practitioner's Guide to Maximal Update Parameterization](https://blog.eleuther.ai/mutransfer/)* détaille les vérifications de coordonnées de $\mu\text{P}$ (:numref:`sec_scaling`) ; enfin, le *[Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)* de Google Research :cite:`Godbole.Dahl.Gilmer.ea.2023` formalise la distinction entre hyperparamètres scientifiques, de nuisance et fixes employée tout au long de la :numref:`sec_test_models` et de la :numref:`sec_practice`.

<!--en:efa04b17-->
## Paysage de la fonction de perte

<!--en:d26423de-->
### Visualisation des paysages de perte en grande dimension et connectivité des modes

<!--en:522ac3f4-->
Les coupes de basse dimension des surfaces de perte des réseaux de neurones peuvent être trompeuses si les directions de perturbation ne sont pas normalisées filtre par filtre afin d'éliminer les invariances d'échelle liées à l'homogénéité positive ($c\,\mathbf{W}_1$ et $c^{-1}\mathbf{W}_2$ calculent le même réseau ReLU). À l'aide de tranches normalisées par filtre, :citet:`Li.Xu.Taylor.ea.2018` ont montré que les connexions résiduelles (:numref:`sec_resnet`) transforment des surfaces accidentées et non convexes en bassins réguliers.

<!--en:2382e906-->
Bien que l'interpolation linéaire entre deux réseaux entraînés indépendamment franchisse une barrière de perte élevée, :citet:`Garipov.Izmailov.Podoprikhin.ea.2018` et :citet:`Draxler.Veschgini.Salmhofer.ea.2018` ont mis en évidence la **connectivité des modes** : de simples courbes affines par morceaux comportant un seul coude relient des minimums indépendants le long de chemins où la perte d'entraînement comme de test demeure uniformément basse. :citet:`Entezari.Sedghi.Saukh.ea.2022` et :citet:`Ainsworth.Hayase.Srinivasa.2023` ont démontré qu'après alignement des unités cachées par symétrie de permutation (:numref:`sec_gd`), la barrière linéaire entre réseaux larges disparaît presque entièrement.

<!--en:47554bb1-->
### Minimums plats et minimisation sensible à l'acuité (SAM)

<!--en:d8f23678-->
Motivée par l'hypothèse selon laquelle les minimums plus plats généralisent mieux, la **minimisation sensible à l'acuité** (SAM, Sharpness-Aware Minimization) :cite:`Foret.Kleiner.Mobahi.ea.2021` minimise la perte au pire cas dans une boule $\ell_2$ autour des poids courants en effectuant un pas de perturbation par montée de gradient avant d'évaluer le gradient de descente (au prix d'un coût en gradients doublé, $2\times$, par mise à jour). Notons toutefois que l'acuité brute mesurée par la hessienne n'est pas invariante par reparamétrage couche par couche :cite:`Dinh.Pascanu.Bengio.ea.2017`.

<!--en:afb51542-->
## Méthodes classiques du second ordre et à réduction de variance

<!--en:31c92eb8-->
### Méthodes quasi-Newton, recherche linéaire et régions de confiance

<!--en:e5c00a49-->
Les **méthodes quasi-Newton** approchent l'inverse de la hessienne $\mathbf{H}^{-1}$ à partir de paires sécantes successives $(\mathbf{x}_{t+1} - \mathbf{x}_t, \mathbf{g}_{t+1} - \mathbf{g}_t)$ en n'utilisant que des gradients du premier ordre. L'algorithme BFGS à mémoire limitée (**L-BFGS**, :citet:`Liu.Nocedal.1989`) stocke les $m$ paires les plus récentes en mémoire $O(md)$ et constitue la méthode de prédilection pour les problèmes réguliers déterministes (:numref:`subsec_mdl-quasi-newton`), bien qu'il soit sensible aux différences de gradients entre mini-lots. La **recherche linéaire** (qui choisit dynamiquement $\eta_t$ par vérification de décroissance suffisante d'Armijo) et les **méthodes des régions de confiance** (:numref:`subsec_mdl-trust-region` ; voir :citet:`Kovalev.2025` pour une analyse de Muon par régions de confiance) excellent de même en optimisation déterministe.

<!--en:332f8348-->
### Optimisation sans hessienne et méthode de Newton sans points selles

<!--en:77d9f5b1-->
Pour appliquer des méthodes du second ordre aux réseaux profonds sans former explicitement la hessienne $d \times d$, l'**optimisation sans hessienne** :cite:`Martens.2010` résout approximativement $\mathbf{H}\mathbf{d} = -\mathbf{g}$ par gradient conjugué à l'aide de produits hessienne-vecteur (:numref:`subsec_mdl-hvp`) sur la matrice de Gauss-Newton semi-définie positive, tandis que la méthode **Newton sans points selles** (Saddle-Free Newton) :cite:`Dauphin.Pascanu.Gulcehre.ea.2014` préconditionne par $|\mathbf{H}|^{-1}$ sur un sous-espace de Krylov de petite dimension afin que les directions de courbure négative repoussent les itérés au lieu de les attirer.

<!--en:c6c4d065-->
### Taux de convergence stochastiques et réduction de variance

<!--en:13a971b4-->
Pour des objectifs convexes généraux, la SGD par mini-lots atteint le taux optimal au sens du minimax en $O(1/\sqrt{T})$ :cite:`Nemirovski.Yudin.1983` (:numref:`subsec_mdl-fixed-budget-rates`), tandis que sur des objectifs réguliers non convexes elle garantit $\min_{t \le T} \mathbb{E}[\|\nabla f(\mathbf{x}_t)\|^2] = O(1/\sqrt{T})$ :cite:`Ghadimi.Lan.2013` (:numref:`subsec_mdl-nonconvex-sgd`). Le moyennage des itérés de Polyak-Ruppert :cite:`Polyak.Juditsky.1992` atteint la covariance asymptotique optimale (:numref:`subsec_practice-weight-averaging`). Sur des jeux de données finis, **SVRG** :cite:`Johnson.Zhang.2013` (:numref:`sec_mdl-variance-reduction`) élimine la boule de bruit stationnaire grâce à des variables de contrôle périodiques calculées sur l'ensemble complet des données, bien que l'augmentation de données et l'évolution rapide des représentations limitent son efficacité en apprentissage profond.

<!--en:50312ace-->
## Optimiseurs matriciels et structurels

<!--en:97ac58c1-->
* **Gradient naturel, K-FAC et SOAP :** le **gradient naturel** :cite:`Amari.1998` préconditionne les mises à jour par l'inverse de la matrice d'information de Fisher afin de mesurer la longueur des pas dans l'espace des distributions de sortie. **K-FAC** :cite:`Martens.Grosse.2015` approche les blocs de Fisher couche par couche par des produits de Kronecker entre covariances des entrées et covariances des gradients de sortie (:numref:`subsec_mdl-preconditioning-ladder`), tandis que **SOAP** :cite:`Vyas.Morwani.Zhao.ea.2024` exécute Adam dans la base propre des préconditionneurs gauche et droit de Shampoo :cite:`Gupta.Koren.Singer.2018`.

<!--en:5efd2c20-->
* **Comprendre et passer Muon à l'échelle :** :citet:`Wang.Zhang.Li.ea.2025` attribuent l'accélération de Muon par rapport à AdamW aux projections de mémoire associative (matrices de valeur et de sortie de l'attention et matrices du MLP) sur les caractéristiques rares, en écho à l'avantage d'Adam sur la SGD pour les jetons rares :cite:`Kunstner.Chen.Lavington.ea.2023,Kunstner.Yadav.Milligan.ea.2024` ; par ailleurs, :citet:`Shah.Polloreno.Stratos.ea.2025` observent que Muon demeure économe en données à des tailles du lot plus élevées qu'AdamW. **Scion** :cite:`Pethick.Xie.Antonakopoulos.ea.2025` étend la descente de plus forte pente en norme d'opérateur à toutes les couches (y compris aux plongements et aux têtes de lecture) sans retomber sur AdamW.

<!--en:88a4ea64-->
* **Orthogonalisation efficace et distribuée :** **Polar Express** :cite:`Amsel.Persson.Musco.ea.2026` et :citet:`Cesista.You.Jordan.2025` optimisent pas par pas les coefficients polynomiaux de Newton-Schulz (:numref:`fig_opt_ns_maps`), :citet:`Kim.Oh.2026` analysent la convergence sous une orthogonalisation inexacte en $q$ étapes, et **Dion** :cite:`Ahn.Xu.Abreu.ea.2025` orthogonalise des approximations de faible rang du momentum afin de réduire les communications entre accélérateurs lors d'un entraînement partitionné.

<!--en:aa166138-->
## Calendriers, moyennage et bancs d'essai à grande échelle

<!--en:1080d580-->
* **Redémarrages chauds, optimisation sans calendrier et soupes de modèles :** le recuit cosinus a initialement été introduit avec des redémarrages chauds périodiques (**SGDR**, :citet:`Loshchilov.Hutter.2016`), permettant des **ensembles d'instantanés** (snapshot ensembles) :cite:`Huang.Li.Pleiss.ea.2017` qui moyennent les prédictions sur plusieurs cycles, tandis que les **soupes de modèles** (model soups) :cite:`Wortsman.Ilharco.Gadre.ea.2022` moyennent directement les poids de modèles affinés à partir d'une initialisation commune. Les méthodes **Schedule-Free SGD et AdamW** :cite:`Defazio.Yang.Mehta.ea.2024` éliminent le choix préalable d'un horizon $T$ en évaluant les gradients en une interpolation entre l'itéré courant et la moyenne cumulée des itérés.

<!--en:13afdcce-->
* **Rampes de taille du lot et lois d'échelle :** :citet:`Malladi.Lyu.Panigrahi.ea.2022` établissent des règles complètes de mise à l'échelle par EDS des paramètres de moments d'Adam $(\beta_1, \beta_2, \epsilon)$ lorsque la taille du lot augmente ; :citet:`Zhang.Morwani.Vyas.ea.2024` et :citet:`Merrill.Arora.Groeneveld.ea.2025` montrent que la taille du lot critique croît principalement avec le nombre de jetons traités plutôt qu'avec la taille du modèle ; enfin, :citet:`Dey.Gosal.Chen.ea.2023`, :citet:`Bi.Chen.Chen.ea.2024` et :citet:`Meta.2025` documentent le transfert des hyperparamètres à travers les échelles dans les modèles de langage en production.

<!--en:44a96548-->
* **Bancs d'essai et protocoles d'évaluation des optimiseurs :** les gains apparents procurés par de nouveaux optimiseurs (tels que LARS/LAMB :cite:`You.Gitman.Ginsburg.2017` ou NorMuon :cite:`Li.Liu.Liang.ea.2026`) s'amenuisent souvent, voire disparaissent, dès lors que les hyperparamètres de nuisance de la méthode de référence sont réglés avec le même effort :cite:`Nado.Gilmer.Shallue.ea.2021,Schmidt.Schneider.Hennig.2021,Wen.Hall.Ma.ea.2025`. Des bancs d'essai normalisés tels qu'**AlgoPerf** :cite:`Dahl.Schneider.Nado.ea.2023,Kasimbeg.Schneider.Eschenhagen.ea.2025`, les suites d'évaluation sur modèles de langage :cite:`Semenov.Pagliardini.Jaggi.2025` et la piste d'optimisation du **NanoGPT speedrun** :cite:`Jordan.2024,Jordan.2026` imposent des budgets explicites de réglage ainsi que des seuils de significativité statistique. Enfin, le **journal de bord public d'entraînement d'OPT-175B** :cite:`zhang2022opt` offre un témoignage quotidien non filtré des pics de perte en cours d'entraînement, des retours à des points de sauvegarde antérieurs et des reprises sur panne matérielle à grande échelle.

<!--en:744960d2-->
[Discussions](https://d2l.discourse.group/t/36851)
