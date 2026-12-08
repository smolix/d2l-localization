<!--en:c4c997a5-->
# Recettes d'entraînement modernes pour les réseaux convolutifs

<!--en:ab7bab8c-->
Tout au long de ce chapitre, nous avons veillé à maintenir constante la procédure d'entraînement au sein de chaque section afin que les écarts d'exactitude puissent être attribués à l'architecture. Même dans ces conditions contrôlées, le simple changement du taux d'apprentissage de crête a déplacé l'exactitude de VGG de 1,5 point de pourcentage (:numref:`sec_blocks`). Les bancs d'essai publiés sont souvent bien moins contrôlés : un réseau nouvellement proposé est entraîné avec les toutes dernières astuces d'optimisation et de régularisation, puis comparé à une référence classique dont l'exactitude est recopiée d'un article rédigé plusieurs années plus tôt. Quelle part d'une percée annoncée provient réellement de la *recette d'entraînement* (l'optimiseur, le calendrier du taux d'apprentissage, l'augmentation de données, la régularisation et la durée d'entraînement) plutôt que de l'architecture elle-même ?

<!--en:ef4de680-->
ResNet-50, l'homologue plus profond du ResNet-18 que nous avons construit dans la :numref:`sec_resnet`, apporte une réponse frappante. Sans modifier une seule couche de l'architecture de 2015, :citet:`wightman2021resnet` ont réentraîné ResNet-50 selon les pratiques du début des années 2020 et ont porté son exactitude top-1 sur ImageNet de 76,1 % à 80,4 %, soit un bond de 4,3 points imputable uniquement à la recette d'entraînement. Ce gain égale ou dépasse les améliorations revendiquées par nombre d'architectures inédites publiées dans l'intervalle. Par conséquent, lorsqu'un article revendique un avantage de deux points sur une référence entraînée avec une recette datée, il est impossible de savoir si le mérite revient à l'architecture ou à la recette.

<!--en:a50801f9-->
Dans cette section, nous examinons ce qui a évolué entre 2015 et 2022, implémentons chaque ingrédient fondamental en quelques lignes de code et entraînons un même ResNet-18 selon une recette classique et selon une recette moderne afin d'observer directement la différence. Aucune de ces techniques n'est propre aux convolutions : exactement la même boîte à outils alimente l'entraînement moderne des transformeurs, ce qui en fait un socle général de la pratique contemporaine de l'apprentissage profond.

<!--en:b7d3f81b-->
## Des recettes d'entraînement de 2015 à 2022

<!--en:8981fbca-->
La recette ResNet originale de 2015 était déjà soigneusement réglée : SGD avec momentum (:numref:`sec_efficient_cnns`), décroissance des poids, décroissance par paliers du taux d'apprentissage (deux divisions par 10) et recadrage aléatoire accompagné de retournements horizontaux :cite:`He.Zhang.Ren.ea.2016`. Au cours des années suivantes, les chercheurs ont réexaminé chaque maillon de cette chaîne, d'abord isolément puis au sein de combinaisons systématiques à grande échelle :cite:`He.Zhang.Zhang.ea.2019,wightman2021resnet`. Le :numref:`tab_recipe_2015_2022` met en regard la référence de 2015 et une recette représentative du début des années 2020 ; nous détaillons et implémentons immédiatement ci-dessous chacune de ces nouvelles composantes.

<!--en:a9e73cbd-->
:Une recette ImageNet de 2015 et une recette représentative à haute exactitude du début des années 2020. La colonne la plus récente ne constitue pas une norme universelle ; les meilleures recettes varient encore selon le modèle et le budget de calcul.

<!--en:5025cb3a-->
| Ingrédient | Recette de 2015 | Recette de 2022 |

<!--en:7bd86666-->
| Optimiseur | SGD avec momentum | AdamW ou LAMB ; la SGD bien réglée reste compétitive |

<!--en:f5c33644-->
| Calendrier | décroissance par paliers (diviser par 10 deux fois) | décroissance cosinus avec échauffement linéaire |

<!--en:87e49180-->
| Augmentation | recadrages aléatoires, retournements horizontaux | RandAugment, Mixup, CutMix, effacement aléatoire |

<!--en:8548bff3-->
| Régularisation | décroissance des poids | + lissage des étiquettes, profondeur stochastique |

<!--en:0db7158c-->
| Durée | 90 époques | 300 à 600 époques |

<!--en:d1275538-->
| Poids évalués | poids finaux | moyenne mobile exponentielle des poids |

<!--en:bbf1305c-->
Deux observations sont essentielles à la lecture du :numref:`tab_recipe_2015_2022`. Premièrement, ses lignes interagissent étroitement au lieu d'agir isolément. Une augmentation de données et une régularisation plus fortes rendent l'objectif d'entraînement plus difficile à ajuster, ce qui exige en retour bien davantage d'époques d'entraînement et explique pourquoi la durée des calendriers est passée de 90 époques à 300–600. L'intensité de la régularisation et la durée d'entraînement doivent croître de concert : accumuler une forte augmentation sur un entraînement court *dégrade* fréquemment l'exactitude par rapport à une recette plus légère.

<!--en:ace742e2-->
Deuxièmement, la ligne consacrée à l'optimiseur reflète un éventail élargi d'options plutôt qu'une prescription uniforme. Les optimiseurs adaptatifs tels qu'Adam (étudiés en détail au :numref:`chap_optimization`) normalisent le gradient de chaque paramètre par une estimation mobile de son amplitude afin que chaque coordonnée soit mise à jour approximativement à l'échelle du taux d'apprentissage. Les implémentations classiques intégraient la décroissance des poids au gradient avant ce rééchelonnement, déformant par inadvertance la pénalité. *AdamW* :cite:`Loshchilov.Hutter.2019` découple la décroissance des poids du pas de gradient adaptatif en contractant directement chaque poids d'une fraction égale au produit du taux d'apprentissage par le coefficient de décroissance : un correctif net qui a rendu les optimiseurs adaptatifs compétitifs face à une SGD bien réglée sur les bancs d'essai de vision. (LAMB est une variante d'AdamW adaptée aux grands lots. Le ResNet-50 à 80,4 % évoqué plus haut a été entraîné avec lui pendant 600 époques, avec une perte d'entropie croisée binaire et sans moyennage des poids. Nous n'en aurons pas besoin ici.)

<!--en:fd526baf-->
## Implémentation des ingrédients

<!--en:98edfcd0-->
Chaque ingrédient moderne ne demande que quelques lignes de code. Ci-dessous, nous implémentons le lissage des étiquettes, les calendriers cosinus avec échauffement, Mixup, la profondeur stochastique et le moyennage exponentiel des poids. (Nous omettons RandAugment :cite:`cubuk2020randaugment`, qui applique des suites aléatoires de transformations d'image standard à une intensité réglée, car en pratique on l'invoque via un appel à une bibliothèque de prétraitement dont l'intérêt réside dans le réglage plutôt que dans l'implémentation.)

<!--en:b3b9e624-->
### Lissage des étiquettes

<!--en:c65e6b69-->
Sous l'entropie croisée standard avec des cibles one-hot, la perte sur un exemple correctement classé continue de décroître sans borne à mesure que le logit de la vraie classe tend vers $+\infty$. Comme aucun vecteur fini de logits ne minimise l'objectif, le réseau est poussé sans relâche vers une confiance extrême et mal calibrée. Le *lissage des étiquettes* :cite:`Szegedy.Vanhoucke.Ioffe.ea.2016` tempère ce comportement en remplaçant la cible one-hot rigide par une distribution adoucie qui attribue un poids $1-\epsilon$ à la vraie classe $y$ et répartit $\epsilon$ uniformément sur l'ensemble des $K$ classes. En notant $p_k$ les probabilités softmax prédites, la perte par exemple devient

<!--en:5e7af1ed-->
Le premier terme est l'entropie croisée ordinaire pondérée par $1-\epsilon$, tandis que le second pénalise toute probabilité de classe poussée vers zéro. La perte atteint son minimum en $p_y = 1-\epsilon+\epsilon/K$ et $p_k = \epsilon/K$ pour $k \neq y$, ce qui correspond à une marge finie et bien définie entre logits. Observons ce qu'il advient d'une prédiction correcte déjà très confiante sous une entropie croisée non lissée puis lissée :

<!--en:5c2a9cce-->
Avec $\epsilon = 0.1$, la perte bondit de 0,0001 à 0,67. Pour trois classes, la perte lissée minimale possible vaut environ 0,29 et est atteinte lorsque le logit gagnant devance les autres d'environ 3,3. Une marge de 10 est donc pénalisée pour excès de confiance, ce qui inverse le gradient afin de ramener les logits extrêmes vers un écart modéré plutôt que de les écarter davantage.

<!--en:67ba5751-->
### Calendriers cosinus avec échauffement

<!--en:8df91990-->
Les calendriers traditionnels par paliers maintiennent le taux d'apprentissage constant pendant des dizaines d'époques avant de le diviser brusquement par 10, introduisant ainsi les époques de chute comme hyperparamètres supplémentaires à régler. Le choix moderne par défaut :cite:`Loshchilov.Hutter.2016` nous est déjà familier depuis AlexNet (:numref:`sec_alexnet`) : un *échauffement* (warmup) linéaire de 0 jusqu'au taux de crête $\eta_0$ sur $t_\textrm{w}$ pas, suivi d'une *décroissance* lisse en demi-cosinus jusqu'à 0 au pas $T$. Outre qu'il prévient toute divergence initiale, l'échauffement laisse aux statistiques mobiles de normalisation par lots et aux moments des optimiseurs adaptatifs le temps de se stabiliser avant le début des pas de pleine amplitude, tandis que la décroissance cosinus élimine tout seuil brusque de réduction. Ci-dessous, nous traçons `step_decay` (30 époques, avec un échauffement de deux époques) aux côtés de `d2l.cosine_warmup` (45 époques, échauffement de trois époques) à raison de 79 mini-lots par époque, soit exactement les horizons employés dans notre expérience plus loin dans cette section.

<!--en:1c567062-->
### Mixup

<!--en:d8821c75-->
*Mixup* :cite:`zhang2018mixup` régularise un classifieur en l'entraînant sur des combinaisons convexes de paires d'exemples d'entraînement. Pour chaque mini-lot, il tire un coefficient de mélange $\lambda \sim \mathrm{Beta}(\alpha, \alpha)$ et associe chaque exemple $i$ à un partenaire $j$ issu d'une permutation aléatoire, construisant

<!--en:b675a511-->
où $\mathbf{y}_i$ et $\mathbf{y}_j$ sont des vecteurs de classe one-hot, de sorte que $\tilde{\mathbf{y}}$ est une distribution cible adoucie. Comme l'entropie croisée est linéaire par rapport à sa distribution cible, la perte vis-à-vis de $\tilde{\mathbf{y}}$ est égale à la somme pondérée par $\lambda$ des entropies croisées par rapport à $y_i$ et $y_j$, plus simple et plus rapide à évaluer. Encourager les prédictions à interpoler linéairement entre paires d'exemples décourage une mémorisation abrupte au voisinage des points individuels. Pour les petites valeurs usuelles ($\alpha \in [0.1, 0.2]$), la loi Bêta se concentre près de 0 et de 1, perturbant légèrement la plupart des mini-lots tout en mélangeant fortement quelques-uns d'entre eux. Ci-dessous, nous implémentons `mixup` avec un unique $\lambda$ partagé par mini-lot et l'enregistrons dans `d2l` en vue de sa réutilisation dans la :numref:`sec_convnext`.

<!--en:5a3a29de-->
Pour visualiser clairement cet effet, nous mélangeons un mini-lot de vêtements Fashion-MNIST avec $\alpha = 2$, valeur qui concentre $\lambda$ au voisinage de 0,5 (l'entraînement utilise un $\alpha$ bien plus petit). La rangée supérieure montre les images originales et la rangée inférieure leurs mélanges superposés.

<!--en:0ac1df1d-->
Comme Mixup engendre des surimpressions fantomatiques qui n'apparaissent jamais dans de vraies photographies, *CutMix* :cite:`yun2019cutmix` effectue à la place un mélange spatial : il découpe un patch rectangulaire dans une image, le colle sur une autre et mélange les étiquettes proportionnellement à l'aire du patch, préservant ainsi le réalisme local de chaque pixel. De nombreuses recettes modernes de vision alternent aléatoirement entre Mixup et CutMix d'un mini-lot à l'autre (voir les exercices ci-dessous).

<!--en:8d5fe393-->
### Profondeur stochastique

<!--en:4faa31ef-->
Tandis que le dropout (:numref:`sec_dropout`) annule aléatoirement des activations individuelles pendant l'entraînement, la *profondeur stochastique* :cite:`huang2016stochasticdepth` désactive aléatoirement des branches résiduelles entières : avec une probabilité $p$, la branche résiduelle d'un bloc est contournée afin que le bloc transmette directement son entrée, entraînant de fait un ensemble de sous-réseaux moins profonds. Les connexions résiduelles rendent cette opération sûre, car le raccourci identité assure toujours la circulation du signal. Pour un bloc calculant $\mathbf{x} + f(\mathbf{x})$, la profondeur stochastique remplace la branche par

<!--en:81025784-->
Tout comme dans le dropout inversé, la mise à l'échelle par $1/(1-p)$ maintient inchangée l'espérance de la sortie de la branche pendant l'entraînement, de sorte qu'aucun rééchelonnement n'est requis lors de l'évaluation. Les implémentations modernes tirent $b$ indépendamment pour chaque exemple du mini-lot (`drop_path` ci-dessous, enregistré dans `d2l` pour ConvNeXt). En créant une sous-classe de `d2l.Residual` (:numref:`sec_resnet`), nous désactivons la branche résiduelle juste avant l'addition du raccourci ; lorsqu'on fait passer 1000 entrées aléatoires à travers le bloc en mode entraînement avec $p = 0.5$, environ la moitié des sorties doivent coïncider exactement avec $\mathrm{ReLU}(\mathbf{x})$.

<!--en:245ba973-->
MXNet conserve le mode d'entraînement dans un indicateur global que `npx.dropout` consulte lors de l'exécution du réseau, y compris au sein d'un réseau compilé par hybridation. La fonction `drop_path` en MXNet correspond à un dropout avec un seul tirage par exemple et ne prend donc pas d'argument `training`.

<!--en:e3bef312-->
Dans les architectures profondes, la probabilité d'abandon $p$ croît généralement linéairement de 0 dans le tout premier bloc jusqu'à un maximum de 0,1–0,5 dans le bloc le plus profond. Remarquons que le masquage par exemple évalue tout de même chaque branche avant d'annuler les exemples écartés, de sorte qu'il régularise sans accélérer l'entraînement ; la formulation originale par mini-lot tire une seule variable $b$ par bloc et peut sauter complètement l'évaluation des branches désactivées afin d'économiser du calcul.

<!--en:51464ebd-->
### Moyennage des poids

<!--en:1f45044f-->
La dernière ligne du :numref:`tab_recipe_2015_2022` améliore la généralisation pour un surcoût pratiquement nul. En fin d'entraînement, le bruit des mini-lots fait rebondir les paramètres autour du fond d'un bassin de faible perte, si bien que moyenner les itérés récents rapproche davantage du centre du bassin que n'importe quel point de sauvegarde isolé. Alors que le *moyennage stochastique des poids* (SWA) :cite:`Izmailov.Podoprikhin.Garipov.ea.2018` calcule une moyenne uniforme d'instantanés tardifs de l'entraînement, les recettes modernes de vision entretiennent couramment une *moyenne mobile exponentielle* (EMA), soit exactement la même récurrence que celle utilisée par la normalisation par lots pour ses statistiques mobiles (:numref:`sec_batch_norm`). Après chaque pas de l'optimiseur, une *copie fantôme* $\bar{\theta}$ des paramètres entraînables incorpore les derniers poids $\theta$ avec un facteur d'oubli $\rho$ :

<!--en:707dbcc2-->
Les paramètres vieux de $k$ pas reçoivent un poids $(1-\rho)\rho^k$, ce qui confère un horizon effectif de moyennage d'environ $1/(1-\rho)$ pas (100 pas pour $\rho = 0.99$). L'optimisation continue de mettre à jour $\theta$ normalement, tandis que l'évaluation lui substitue $\bar{\theta}$. (Comme les statistiques mobiles de normalisation par lots sont des tampons et non des poids entraînables, un exercice ci-dessous examine la meilleure manière de les associer aux poids EMA.) Pour visualiser le compromis lié à $\rho$, suivons un poids synthétique unique qui croît de 0 à 1 en 50 pas puis oscille de manière bruitée autour de 1.

<!--en:18a8712b-->
Pour $\rho = 0.9$ (horizon d'environ 10 pas), le poids fantôme suit la rampe avec un retard d'environ 10 pas puis amortit fortement le bruit. Pour $\rho = 0.99$ (horizon d'environ 100 pas), la trajectoire est plus lisse encore, mais accuse un tel retard qu'elle demeure environ 20 % en dessous de 1 après 200 pas. Cela illustre l'écueil principal de l'EMA : dès que $1/(1-\rho)$ est grand devant la durée totale d'exécution, la copie fantôme reste à la traîne des poids en cours d'amélioration et fait moins bien que le point de sauvegarde final. De très grands coefficients tels que 0,999 ou 0,9999 sont donc réservés aux entraînements longs.

<!--en:c75ec7c4-->
## Deux recettes sur un même réseau

<!--en:2887d925-->
Assemblons maintenant ces briques et menons un test comparatif direct sur une architecture unique maintenue fixe : le ResNet-18 de la :numref:`sec_resnet`, reconstruit à partir de `d2l.Residual` avec l'initialisation de He (:numref:`sec_numerical_stability`). Nous entraînons les modèles sur un sous-ensemble aléatoire de 10 000 images Fashion-MNIST redimensionnées en $96 \times 96$ (partagé par les deux recettes au sein de chaque exécution) : utiliser moins d'exemples d'entraînement amplifie le rôle de la régularisation tout en gardant rapides les expériences répétées. Les deux recettes calculent directement leur calendrier par pas à partir de `lr` et `num_steps`.

<!--en:fea68a3a-->
Les deux modèles partagent exactement la même architecture et le même découpage d'entraînement tout en changeant complètement la recette d'optimisation et de régularisation. La *recette A* reflète la pratique de 2015 : SGD avec un momentum de 0,9 et une décroissance couplée des poids de $5 \times 10^{-4}$, taux d'apprentissage de crête de 0,05 précédé de deux époques d'échauffement linéaire puis divisé d'un facteur 10 à 60 % et à 85 % de l'entraînement, perte d'entropie croisée ordinaire et 30 époques. (Le court échauffement de deux époques est une stabilisation moderne mineure, introduite pour la SGD à grands mini-lots par :citet:`Goyal.Dollar.Girshick.ea.2017` : sans lui, la SGD avec normalisation par lots à 0,05 divergeait dès l'époque 1 dans environ un tiers de nos exécutions.) Notre *recette moderne compacte* emploie AdamW avec une décroissance des poids de 0,05 ainsi qu'un taux d'apprentissage de crête de 0,002 avec trois époques d'échauffement et une décroissance cosinus, le lissage des étiquettes ($\epsilon = 0.1$), Mixup ($\alpha = 0.2$) et 45 époques (reflétant l'horizon plus long qu'exige la régularisation moderne). Afin de contenir le temps de calcul, elle écarte RandAugment, CutMix, la profondeur stochastique et l'EMA, évaluant ainsi un sous-ensemble sobre du menu complet.

<!--en:f5fb9f2a-->
Ne nous laissons pas tromper par le facteur 100 qui sépare les deux valeurs de décroissance des poids (0,05 face à $5 \times 10^{-4}$). La contraction fractionnaire effective par pas vaut le produit du taux d'apprentissage par la décroissance des poids : au taux de crête, cela donne $0.002 \times 0.05 = 10^{-4}$ pour AdamW contre $0.05 \times 5 \times 10^{-4} = 2.5 \times 10^{-5}$ pour la SGD, valeur que le momentum amplifie jusqu'à un facteur dix, rendant en réalité la décroissance effective de la SGD plus forte. Enfin, les deux recettes évaluent la perte de validation à l'aide de l'entropie croisée ordinaire sur des images de validation non mélangées ; le lissage des étiquettes et Mixup ne modifient que l'objectif d'entraînement.

<!--en:78e3dda8-->
Nous entraînons d'abord la recette A pendant 30 époques et l'évaluons sur l'intégralité du jeu de validation de 10 000 images.

<!--en:325c0fac-->
Nous entraînons ensuite exactement la même architecture sur exactement le même sous-ensemble d'entraînement pendant 45 époques à l'aide de la recette moderne compacte.

<!--en:8a5de035-->
Le :numref:`tab_recipe_results` indique la plage d'exactitude de validation obtenue sur des exécutions répétées (chacune tirant un nouveau sous-ensemble de 10 000 images, une nouvelle initialisation et un nouvel ordre des mini-lots).

<!--en:8c39c630-->
:Le même ResNet-18 sous les deux recettes (10 000 images d'entraînement Fashion-MNIST en $96 \times 96$ ; exactitude de validation, plage observée sur des exécutions répétées).

<!--en:156e6023-->
| Recette | Époques | Exactitude de validation |

<!--en:ce822964-->
| A (2015) : SGD, échauffement, décroissance par paliers | 30 | 89–90,5 % |

<!--en:55920dc8-->
| Moderne compacte : AdamW, cosinus, lissage, Mixup | 45 | 90,5–91 % |

<!--en:3710cf17-->
Sur chaque exécution appariée portant sur le même sous-ensemble de 10 000 images, `ModernRecipe` devance `ClassicRecipe` de 0,5 à 1,5 point de pourcentage (alors même qu'elle omet RandAugment, CutMix, la profondeur stochastique et l'EMA). Trois enseignements pratiques accompagnent cette comparaison :

<!--en:f3391242-->
1. **Comparaisons groupées et études d'ablation :** comme l'optimiseur, le calendrier, la perte, l'augmentation et le budget d'époques ont changé simultanément, seule une ablation facteur par facteur (exercice :exref:`ex_training-recipes-ablation`) permet d'isoler quel ingrédient a le plus contribué ; en outre, comme les taux d'apprentissage optimaux diffèrent d'un facteur $25\times$ entre AdamW ($0.002$) et la SGD ($0.05$), tout remplacement d'optimiseur impose de régler à nouveau le taux d'apprentissage.

<!--en:6ca54307-->
2. **Ne jamais comparer les pertes brutes d'entraînement entre recettes :** sous `ClassicRecipe`, la perte d'entraînement plonge vers zéro tandis que la perte de validation rebondit à 0,4–0,5 à mesure que les logits deviennent trop confiants ; sous `ModernRecipe`, la perte de validation descend sous 0,4 alors que la perte d'entraînement demeure *supérieure* à la perte de validation parce que Mixup et le lissage des étiquettes évaluent un objectif d'entraînement adouci et mélangé.

<!--en:fc4d6290-->
3. **Interpréter les classements publiés :** comme les seules recettes d'entraînement déplacent un ResNet-50 fixe de $>4$ points sur ImageNet :cite:`wightman2021resnet`, revendiquer un gain de 1 point par rapport à une référence recopiée d'un article plus ancien confond la recette et l'architecture. Même à recettes appariées, le bruit du jeu de test et l'ambiguïté multi-objets d'ImageNet :cite:`Recht.Roelofs.Schmidt.ea.2019,beyer2020imagenetreal` font que le transfert vers la détection ou la segmentation constitue souvent un critère plus discriminant de la qualité d'une ossature que des écarts inférieurs au point sur le score top-1 d'ImageNet.

<!--en:30ac03ff-->
## Résumé

<!--en:9f75b629-->
Entre 2015 et le début des années 2020, les recettes d'entraînement des réseaux convolutifs ont évolué sur tous les plans : optimiseurs adaptatifs à décroissance découplée des poids (AdamW, LAMB), calendriers cosinus avec échauffement, RandAugment/Mixup/CutMix, lissage des étiquettes, profondeur stochastique, horizons d'entraînement prolongés et moyennage des poids par EMA. L'une de ces recettes (LAMB, calendrier cosinus, RandAugment combiné à Mixup et CutMix, profondeur stochastique, 600 époques et aucun moyennage des poids) a porté un ResNet-50 inchangé de 76,1 % à 80,4 % sur ImageNet. Chaque ingrédient ne requiert que quelques lignes de code, et un sous-ensemble compact améliore de manière fiable ResNet-18 sur `FashionMNIST10k`. Dans la :numref:`sec_convnext`, nous maintenons désormais fixe cette recette moderne pour moderniser pas à pas l'architecture ResNet elle-même.

<!--en:2294243a-->
## Exercices

<!--en:73308c8d-->
1. **Entropie croisée binaire et Mixup.** :citet:`wightman2021resnet` entraînent les classifieurs ImageNet avec une entropie croisée binaire (en traitant chacune des $K$ classes comme une tâche indépendante de classification binaire sigmoïde) plutôt qu'avec une entropie croisée softmax à $K$ classes. Expliquez pourquoi des sorties sigmoïdes indépendantes s'associent naturellement à Mixup et CutMix lorsqu'une image mélangée contient simultanément des objets appartenant à deux classes distinctes.

<!--en:266b1851-->
1. [code] **CutMix.** CutMix :cite:`yun2019cutmix` tire $\lambda \sim \mathrm{Beta}(1, 1) = \mathrm{Uniform}(0, 1)$ et colle un patch rectangulaire aléatoire extrait d'une image partenaire mélangée couvrant une fraction d'aire cible $1 - \lambda$. Implémentez `cutmix` comme variante directement substituable à `mixup`, en mélangeant les étiquettes one-hot selon la fraction *exacte* de pixels conservés après rognage du rectangle aux bords de l'image. Entraînez `ModernRecipe` sur `FashionMNIST10k` une première fois avec CutMix à la place de Mixup, puis une seconde fois en alternant aléatoirement entre Mixup et CutMix à chaque mini-lot, et comparez l'exactitude de validation au :numref:`tab_recipe_results`.

<!--en:7be79003-->
1. [code] **Horizon de moyennage des poids (EMA).** Intégrez la classe `EMA` à `ModernRecipe` en mettant à jour les poids fantômes après chaque pas de l'optimiseur et en évaluant l'exactitude de validation à l'aide des paramètres fantômes. Balayez le facteur $\rho \in \{0.9, 0.99, 0.999\}$ dans l':eqref:`eq_ema`. Reliez la valeur de $\rho$ offrant les meilleures performances à l'horizon effectif $1/(1-\rho)$ ainsi qu'au nombre total de pas ($45 \times 79 = 3{,}555$), et expliquez comment gérer les statistiques mobiles de normalisation par lots lors de l'évaluation des poids EMA.

<!--en:26db2a61-->
1. [code] **Ablation facteur par facteur de la recette.** ● Dans le :numref:`tab_recipe_results`, `ModernRecipe` devance `ClassicRecipe` de 0,5 à 1,5 point de pourcentage lorsque les cinq ingrédients changent simultanément.
    1. Exécutez cinq fois chacune des recettes `ClassicRecipe` et `ModernRecipe` sur `FashionMNIST10k` afin d'estimer l'écart-type de l'exactitude de validation d'une exécution à l'autre.
    1. En partant de `ModernRecipe`, ramenez un ingrédient à la fois à son équivalent de `ClassicRecipe` : (i) supprimer Mixup, (ii) supprimer le lissage des étiquettes, (iii) remplacer l'échauffement cosinus par `step_decay`, (iv) remplacer AdamW par la SGD avec momentum (en réglant à nouveau le taux d'apprentissage de crête à $0.05$), et (v) raccourcir l'entraînement de 45 à 30 époques. Quelles modifications individuelles dépassent le seuil de bruit entre exécutions ?
    1. Complétez le tableau $2 \times 2$ croisant l'optimiseur (SGD ou AdamW) $\times$ le calendrier (`step_decay` ou `cosine_warmup`) avec Mixup et lissage des étiquettes activés. L'optimiseur et le calendrier interagissent-ils ?
   :exlabel:`ex_training-recipes-ablation`

<!--en:b10df53f-->
1. [code] **Profondeur stochastique dans la recette.** ● Notre recette moderne compacte a écarté la profondeur stochastique. Réintégrez-la dans `ResNet18` :
    1. Étendez `StochasticResidual` afin de prendre en charge les blocs de sous-échantillonnage de pas 2 dotés de raccourcis $1 \times 1$, et construisez `ResNet18` avec des probabilités d'abandon croissant linéairement de $0$ au bloc 1 jusqu'à $p_{\max}$ au bloc 8. Quelle est l'espérance du nombre de branches résiduelles actives par passe avant en fonction de $p_{\max}$ ?
    1. Balayez $p_{\max} \in \{0.1, 0.2, 0.5\}$ sous `ModernRecipe` sur `FashionMNIST10k` (en comparant à $p_{\max} = 0$). Pourquoi un réseau peu profond de 8 blocs tire-t-il moins profit d'une grande valeur de $p_{\max}$ qu'un réseau de 50 ou 100 blocs ?
    1. Implémentez la variante par mini-lot proposée par :citet:`huang2016stochasticdepth`, qui tire une unique variable de Bernoulli $b$ par bloc et évite complètement d'évaluer la branche résiduelle lorsque $b = 0$. En $p_{\max} = 0.5$, comparez la fraction théorique de branches sautées à la réduction mesurée du temps réel d'entraînement.

<!--en:1bf530dd-->
[Discussions](https://d2l.discourse.group/t/36761)

<!--en:8e1d1a79-->
Recettes d'entraînement modernes pour les réseaux convolutifs<br>**AdamW · échauffement cosinus · lissage des étiquettes · Mixup et CutMix · profondeur stochastique · moyennage des poids par EMA**

<!--en:967ae85e-->
::: {.slide title="Pourquoi les gains attribués à l'architecture proviennent souvent de la recette"}

<!--en:41a9af55-->
[Motivation et confusion dans les bancs d'essai]{.kicker}

<!--en:38eafcaf-->
- **Le retour de ResNet-50 (Wightman et al., 2021) :** moderniser la recette d'entraînement fait passer un ResNet-50 de 2015 *inchangé* de **$76.1\%$ à $80.4\%$** (+4,3 points) sur ImageNet, à l'aide de LAMB, d'une perte BCE, de RandAugment/Mixup/CutMix et de 600 époques.

<!--en:ea9cc06f-->
- **Règle scientifique :** toujours comparer les architectures sous des recettes d'entraînement appariées ; un gain de 1–2 points sur une référence non réentraînée confond l'effet de la recette et celui de l'architecture.

<!--en:47d63efd-->
::: {.slide title="Évolution des recettes d'entraînement en vision (2015 face à 2022)"}

<!--en:12640fed-->
[Le menu de la recette moderne]{.kicker}

<!--en:620a13b1-->
- **Données et passe avant :** RandAugment + Mixup + CutMix + profondeur stochastique (`drop_path`).

<!--en:c48ef72c-->
- **Objectif et optimiseur :** lissage des étiquettes ($\epsilon = 0.1$) + AdamW ou LAMB (décroissance découplée des poids) + échauffement linéaire et décroissance en demi-cosinus sur 300–600 époques.

<!--en:eff40975-->
- **Point de sauvegarde :** souvent une moyenne mobile exponentielle (EMA) fantôme $\bar{\boldsymbol{\theta}}_T$ ; l'exécution de ResNet-50 à $80.4\%$ n'en utilisait pas.

<!--en:b09bebf5-->
::: {.slide title="Décroissance découplée des poids dans AdamW face à la SGD couplée"}

<!--en:9d99e476-->
[Mécanique de l'optimiseur]{.kicker}

<!--en:cf6dabdc-->
- **Pourquoi la pénalité L2 échoue dans Adam :** diviser $\lambda \boldsymbol{\theta}_t$ par $\sqrt{\hat{\mathbf{v}}_t}$ contracte *moins* les poids à fort gradient.

<!--en:e1d8c97f-->
- **Comparer différents optimiseurs :** comparer la décroissance fractionnaire par pas $\eta_0 \lambda$ ($0.002 \times 0.05 = 10^{-4}$ pour AdamW).

<!--en:ae58226a-->
::: {.slide title="Lissage des étiquettes : borner les marges optimales entre logits"}

<!--en:f2895473-->
[Régularisation de la perte]{.kicker}

<!--en:4066a510-->
Sous l'entropie croisée one-hot standard ($-\log p_y$), pousser la perte vers zéro force le logit de la vraie classe $z_y \to +\infty$, engendrant des prédictions trop confiantes et mal calibrées :

<!--en:0c324d55-->
- **Distribution cible adoucie :** le *lissage des étiquettes* (Szegedy et al., 2016) place une probabilité $1 - \epsilon$ sur la vraie classe $y$ et répartit $\epsilon$ uniformément entre les $K$ classes ($\epsilon / K$ chacune) :
  $$l_\epsilon(\mathbf{p}, y) = -(1 - \epsilon)\log p_y - \frac{\epsilon}{K} \sum_{k=1}^K \log p_k$$

<!--en:c63fe72c-->
- **Écart optimal fini entre logits :** le minimum est atteint lorsque $p_y^* = 1 - \epsilon + \epsilon/K$ et $p_k^* = \epsilon/K$ ($k \neq y$), ce qui correspond à la marge finie exacte $z_y^* - z_k^* = \log\bigl(1 + \frac{K(1-\epsilon)}{\epsilon}\bigr)$ (par exemple $\approx 3.33$ pour $K=3, \epsilon=0.1$).

<!--en:20733a37-->
- **Pénalisation de l'excès de confiance :** sur les logits $(10, 0, 0)$, $\epsilon=0.1$ relève la perte de $0.0001$ à $0.67$, ramenant en arrière les logits extrêmes :

<!--en:a4e33015-->
::: {.slide title="Décroissance par paliers et décroissance cosinus avec échauffement linéaire"}

<!--en:3f8bdcbc-->
[Calendriers du taux d'apprentissage]{.kicker}

<!--en:f56fcb4e-->
Tracer le calendrier par paliers de 30 époques face au calendrier cosinus avec échauffement de 45 époques illustre pourquoi les recettes modernes ont abandonné les chutes discrètes par paliers :

<!--en:cda8041a-->
- **Échauffement ($0 \le t < t_{\textrm{w}}$) :** fait croître linéairement $\eta_t = \eta_0 \cdot (t / t_{\textrm{w}})$, laissant aux statistiques mobiles de BatchNorm et aux seconds moments $\hat{\mathbf{v}}_t$ d'AdamW le temps de s'équilibrer avant les pas de pleine amplitude.

<!--en:c2642ee2-->
- **Décroissance en demi-cosinus ($t_{\textrm{w}} \le t \le T$) :**
  $$\eta_t = \frac{\eta_0}{2}\left(1 + \cos\frac{\pi(t - t_{\textrm{w}})}{T - t_{\textrm{w}}}\right)$$
  Supprime le réglage des époques de chute et décroît régulièrement jusqu'à $0$ au pas $T$.

<!--en:dc7cd99a-->
::: {.slide title="Mixup et CutMix : mélanger exemples et étiquettes"}

<!--en:3593950d-->
[Augmentation de données]{.kicker}

<!--en:f5eb25af-->
- **Combinaisons convexes ($\lambda \sim \mathrm{Beta}(\alpha, \alpha)$) :** Mixup fusionne les images entières ; CutMix colle un patch rectangulaire d'aire $1-\lambda$ et mélange les étiquettes proportionnellement à l'aire.

<!--en:f8066232-->
::: {.slide title="Visualiser Mixup et le comparer à CutMix"}

<!--en:71b43dec-->
[Géométrie de l'augmentation]{.kicker}

<!--en:e1585c10-->
Pendant l'entraînement, $\alpha = 0.2$ concentre $\lambda$ près de $0$ et de $1$ ; le tracé ci-dessous utilise $\alpha = 2.0$ ($\lambda \approx 0.5$) afin que les mélanges superposés de vêtements soient clairement visibles :

<!--en:61e293f8-->
- **Frontières de décision linéaires :** contraint les prédictions du réseau à évoluer linéairement d'une classe à l'autre au lieu d'osciller brusquement hors de la variété d'entraînement.

<!--en:5bb91583-->
- **CutMix (Yun et al., 2019) :** comme le mélange alpha global crée des surimpressions fantomatiques, CutMix colle un patch rectangulaire de fraction d'aire $1 - \lambda$ extrait de $\mathbf{x}_j$ sur $\mathbf{x}_i$ et mélange les étiquettes selon l'aire exacte du patch, préservant les statistiques locales des pixels.

<!--en:67a18c6f-->
::: {.slide title="Profondeur stochastique : désactiver des branches résiduelles entières"}

<!--en:f8bf7148-->
[Régularisation structurelle]{.kicker}

<!--en:a5b18102-->
- **Ensemble implicite de profondeurs :** désactive des branches résiduelles entières par exemple selon un calendrier linéaire $p_\ell = (\ell/L)p_{\max}$.

<!--en:5cbb04ea-->
- **Préservation de l'espérance :** le facteur $1/(1-p_\ell)$ maintient $\mathbb{E}[\mathbf{x}_{\ell+1}] = \mathbf{x}_\ell + f(\mathbf{x}_\ell)$, de sorte que $b \equiv 1$ à l'évaluation.

<!--en:b313c488-->
::: {.slide title="Implémenter et vérifier `drop_path`"}

<!--en:122bdc92-->
[Code de la profondeur stochastique]{.kicker}

<!--en:0e46f917-->
::: {.slide title="Implémenter et vérifier `drop_path` (suite)"}

<!--en:122bdc92-2-->
[Code de la profondeur stochastique]{.kicker}

<!--en:596e3671-->
Tirer un masque de Bernoulli par exemple (`shape = (B, 1, 1, 1)`) et faire passer 1000 entrées dans `StochasticResidual(p=0.5)` confirme que la moitié des exemples contournent la branche et coïncident exactement avec $\textrm{ReLU}(\mathbf{X})$ :

<!--en:5de347cc-->
::: {.slide title="Moyenne mobile exponentielle (EMA) des poids du modèle"}

<!--en:9570a38b-->
[Moyennage des itérés]{.kicker}

<!--en:5bd29606-->
À l'approche de la convergence, le bruit des mini-lots fait rebondir les itérés $\boldsymbol{\theta}_t$ de SGD ou d'AdamW contre les parois d'une vallée plate de perte. Entretenir une copie fantôme non entraînable $\bar{\boldsymbol{\theta}}_t$ lisse cette oscillation :

<!--en:b95c5816-->
- **Mise à jour EMA après chaque pas de l'optimiseur :**
  $$\bar{\boldsymbol{\theta}}_t \leftarrow \rho\,\bar{\boldsymbol{\theta}}_{t-1} + (1 - \rho)\,\boldsymbol{\theta}_t$$

<!--en:d2c9e65f-->
- **Horizon mémoire effectif $1/(1-\rho)$ :** l'itéré $\boldsymbol{\theta}_{t-k}$ porte le poids $(1-\rho)\rho^k$.

<!--en:c8a46f64-->
- **Écueil (horizon face à la durée d'exécution) :** pour $\rho = 0.99$ (horizon de $100$ pas), la trajectoire fantôme reste $20\%$ en dessous d'une rampe de 50 pas même au pas 200. Toujours choisir $1/(1-\rho) \ll T$ (par exemple $\rho = 0.9999$ uniquement pour des exécutions de $>50{,}000$ pas).

<!--en:9b9ffadb-->
::: {.slide title="Expérience contrôlée : un même ResNet-18 sous deux recettes"}

<!--en:b2dd487e-->
[Comparaison directe]{.kicker}

<!--en:5ff67b96-->
- **Même ResNet-18 de 11,2M sur `FashionMNIST10k` :** compare `ClassicRecipe` (30 époques, SGD $\eta_0=0.05$, chutes par paliers, entropie croisée 1-hot) à `ModernRecipe` (45 époques, AdamW $\eta_0=0.002$, échauffement cosinus, Mixup $0.2$, lissage des étiquettes $0.1$).

<!--en:a31b360e-->
- **Résultat :** `ModernRecipe` l'emporte sur chaque exécution appariée de **+0,5 à +1,5 point de pourcentage** ($90.5\text{--}91.0\%$ contre $89.0\text{--}90.5\%$).

<!--en:c4ffaa83-->
::: {.slide title="Implémenter les pas d'entraînement classique et moderne" except="tensorflow"}

<!--en:bf90e49c-->
[Implémentation des recettes]{.kicker}

<!--en:1d35e97e-->
`ClassicRecipe` et `ModernRecipe` partagent `ResNet18` et ne diffèrent que par deux méthodes :

<!--en:34f62700-->
::: {.slide title="Implémenter les recettes : calendrier et décroissance couplée des poids" only="tensorflow"}

<!--en:bf90e49c-2-->
[Implémentation des recettes]{.kicker}

<!--en:1d35e97e-2-->
`ClassicRecipe` et `ModernRecipe` partagent `ResNet18` et ne diffèrent que par deux méthodes :

<!--en:399c317b-->
::: {.slide title="Implémenter les pas d'entraînement classique et moderne" only="tensorflow"}

<!--en:9d4a1416-->
::: {.slide title="Trajectoire de référence : 30 époques de la recette classique A"}

<!--en:187bcb15-->
[Courbe d'entraînement de la recette classique]{.kicker}

<!--en:6636b2c2-->
Sous `ClassicRecipe` (30 époques, entropie croisée non lissée sans Mixup), la perte d'entraînement plonge vers zéro tandis que la perte de validation rebondit à $0.4\text{--}0.5$ à mesure que les logits deviennent trop confiants :

<!--en:7fc5bb6f-->
::: {.slide title="Écueil de diagnostic : ne jamais comparer les pertes brutes d'entraînement"}

<!--en:7d41d3bb-->
[Lecture des courbes de recette]{.kicker}

<!--en:596a47ef-->
L'examen des courbes d'entraînement et de validation de `ModernRecipe` met en évidence un piège de diagnostic fréquent :

<!--en:cf9543d0-->
- **Pourquoi `train_loss > val_loss` sous `ModernRecipe` :** `train_loss` est évaluée sur des images mélangées par Mixup avec des cibles lissées (dont le minimum théorique est minoré nettement au-dessus de $0$), alors que `val_loss` est l'entropie croisée ordinaire calculée sur des images de validation intactes non mélangées.

<!--en:26cbd97e-->
- **Meilleure calibration :** sous `ClassicRecipe`, la perte d'entraînement atteint $\approx 0$ tandis que la perte de validation trop confiante rebondit à $0.4\text{--}0.5$ ; `ModernRecipe` maintient la perte de validation sous $0.4$.

<!--en:7dbd1c20-->
::: {.slide title="Interpréter les classements : ablations et décalage de distribution"}

<!--en:ca3f2751-->
[Méthodologie des bancs d'essai]{.kicker}

<!--en:4178ac9b-->
- **1. Toujours régler à nouveau le taux d'apprentissage lors d'un changement d'optimiseur :** AdamW ($\eta_0 = 0.002$) et la SGD ($\eta_0 = 0.05$) diffèrent d'un facteur $25\times$.

<!--en:6dcbe7d2-->
- **2. Décalage de distribution d'ImageNet-V2 (Recht et al., 2019) :** abaisse tous les modèles de $11\text{--}14\%$ tout en préservant linéairement leur classement relatif.

<!--en:d3cba3a4-->
- **3. Transfert en aval :** lorsque le score top-1 sur ImageNet approche son plancher multi-étiquettes, évaluer les ossatures en détection et segmentation sur COCO.

<!--en:c5697f19-->
::: {.slide title="Vérification des acquis : logits lissés, EMA et décroissance des poids"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:e2a1fdec-->
Vérifier la maîtrise des mécanismes des recettes modernes à l'aide de ces trois calculs :

<!--en:e442ab94-->
1. **Écart optimal entre logits sous lissage des étiquettes :** pour $K = 10$ classes et $\epsilon = 0.1$, quelle probabilité $p_y^*$ le lissage des étiquettes attribue-t-il à la vraie classe, quelle probabilité $p_k^*$ à chacune des 9 classes incorrectes, et quelle est la différence optimale entre logits $z_y^* - z_k^* = \log(p_y^* / p_k^*)$ ?

<!--en:ffe9ea88-->
2. **Horizon EMA face au nombre d'époques :** dans l'expérience de 45 époques sur `FashionMNIST10k` ($79$ pas/époque, $T = 3{,}555$ pas au total), sur combien d'époques porte le moyennage d'une EMA de facteur $\rho = 0.999$, et pourquoi cela peut-il pénaliser l'exactitude finale de validation ?

<!--en:d6f3adc5-->
3. **Écueil EMA + BatchNorm :** lors du remplacement des poids par les poids fantômes EMA $\bar{\boldsymbol{\theta}}$ au moment de l'évaluation, pourquoi les statistiques mobiles $(\hat{\mu}, \hat{\sigma}^2)$ de BatchNorm peuvent-elles être légèrement décalées, et comment corriger ce défaut ?

<!--en:557b98b6-->
**Réponses :**

<!--en:fa7dfd6c-->
1. $p_y^* = 1 - 0.1 + 0.1/10 = 0.91$, et $p_k^* = 0.1/10 = 0.01$ pour chacune des 9 autres classes. L'écart optimal entre logits vaut $\log(0.91 / 0.01) = \log(91) \approx \mathbf{4.51}$ (contre $\infty$ sans lissage).

<!--en:7e314645-->
2. La fenêtre effective vaut $1/(1 - 0.999) = 1{,}000$ pas $\approx \mathbf{12.7\text{ epochs}}$ (plus d'un tiers de l'ensemble de l'exécution de 45 époques), ce qui tire la moyenne vers des poids initiaux encore sous-entraînés.

<!--en:3b92e61b-->
3. Les tampons `moving_mean` et `moving_var` de BatchNorm ont été accumulés à partir des poids courants $\boldsymbol{\theta}_t$ avec $\rho_{\text{BN}} = 0.9$ (fenêtre de 10 pas), et non à partir des poids lissés $\bar{\boldsymbol{\theta}}_t$. Il suffit soit d'entretenir des copies fantômes EMA des tampons de BN, soit d'effectuer une passe avant sur des lots d'entraînement en gelant $\bar{\boldsymbol{\theta}}$ afin de recalculer des statistiques de BN fraîches.

<!--en:489f0ab3-->
::: {.slide title="Résumé : points clés sur les recettes d'entraînement modernes"}

<!--en:d018528e-->
[Résumé]{.kicker}

<!--en:08d2d255-->
| Ingrédient | Formulation mathématique | Rôle pratique et règle de réglage |

<!--en:39bd2fd3-->
| **AdamW** | $\boldsymbol{\theta}_{t+1} = (1 - \eta_t \lambda)\boldsymbol{\theta}_t - \eta_t \hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ | Découple la contraction des poids $\eta_t \lambda$ de la normalisation adaptative du gradient ; taux d'apprentissage de base $\sim 25\times$ plus petit que pour la SGD |

<!--en:d9fa35ad-->
| **Échauffement cosinus** | Rampe linéaire $0 \to \eta_0$ sur $t_{\textrm{w}}$, puis $\frac{\eta_0}{2}(1 + \cos\frac{\pi(t-t_{\textrm{w}})}{T-t_{\textrm{w}}})$ | Évite la divergence initiale de BN/Adam et élimine le réglage des seuils de chute par paliers |

<!--en:8b1ff5e7-->
| **Lissage des étiquettes** | $l_\epsilon = -(1-\epsilon)\log p_y - \frac{\epsilon}{K}\sum_k \log p_k$ | Borne l'écart optimal entre logits à $\log(1 + K(1-\epsilon)/\epsilon)$, améliorant la calibration |

<!--en:82cac13a-->
| **Mixup / CutMix** | $\tilde{\mathbf{x}} = \lambda \mathbf{x}_i + (1-\lambda)\mathbf{x}_j$, $\tilde{\mathbf{y}} = \lambda \mathbf{y}_i + (1-\lambda)\mathbf{y}_j$ | Régularise les trajectoires inter-classes ; exige des horizons d'entraînement plus longs (300–600 époques sur ImageNet) |

<!--en:6fb2a641-->
| **Profondeur stochastique** | $\mathbf{x} + \frac{b}{1-p}f(\mathbf{x})$ avec $b \sim \mathrm{Bernoulli}(1-p)$ par exemple | Désactive des branches résiduelles entières à l'entraînement ; $p_\ell$ croît linéairement de $0$ à $p_{\max}$ avec la profondeur |

<!--en:23b98033-->
| **EMA des poids** | $\bar{\boldsymbol{\theta}}_t \leftarrow \rho \bar{\boldsymbol{\theta}}_{t-1} + (1-\rho)\boldsymbol{\theta}_t$ | Amortit les oscillations de fin d'entraînement à coût d'inférence nul ; maintenir l'horizon $1/(1-\rho) \ll T$ |
