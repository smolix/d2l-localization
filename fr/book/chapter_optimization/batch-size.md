<!--en:cadd2e6d-->
# Taille du lot

<!--en:2bacf06e-->
En pratique, la taille du mini-lot $b$ est souvent choisie de manière à remplir la mémoire de l'accélérateur, puis laissée inchangée. Pourtant, dès que nous répartissons l'entraînement sur plusieurs GPU ou que nous arbitrons entre la durée réelle d'entraînement et le budget total de calcul en FLOP, une question fondamentale se pose : si nous doublons la taille du mini-lot $b$ (doublant ainsi le calcul parallèle par pas), l'entraînement atteint-il la perte cible en deux fois moins de pas ?

<!--en:169b74b1-->
Dans la :numref:`sec_sgd`, nous avons vu qu'un mini-lot de $b$ exemples réduit la variance d'échantillonnage du gradient à $\operatorname{tr}(\boldsymbol{\Sigma})/b$. Il en découle deux régimes distincts :

<!--en:62d29a2a-->
1. **Régime des petits lots (dominé par le bruit) :** lorsque le bruit d'échantillonnage dépasse le véritable gradient, doubler $b$ divise par deux la variance du bruit, ce qui autorise un taux d'apprentissage plus élevé réduisant de moitié le nombre de pas requis $S(b)$ tout en gardant constant le nombre total d'exemples traités $E(b) = b\,S(b)$ (*mise à l'échelle linéaire parfaite*).

<!--en:1c4d282c-->
2. **Régime des grands lots (dominé par la courbure) :** dès que $b$ est suffisamment grand pour que le gradient de mini-lot approche fidèlement le véritable gradient sur l'ensemble complet des données, augmenter encore $b$ n'apporte plus que des réductions décroissantes de $S(b)$ tout en multipliant linéairement le coût en données et en calcul $E(b)$.

<!--en:754e990d-->
:citet:`McCandlish.Kaplan.Amodei.ea.2018` ont montré que la transition entre ces deux régimes se produit à la **taille du lot critique** $b_{\text{crit}}$, prédite par l'**échelle de bruit du gradient** $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$. Dans cette section, nous construisons un estimateur à deux tailles du lot pour $b_{\text{noise}}$, établissons la frontière de compromis entre nombre de pas et volume de données ainsi que les règles de mise à l'échelle du taux d'apprentissage pour la SGD ($\eta \propto b$) et pour Adam ($\eta \propto \sqrt{b}$), puis testons ces deux prédictions sur `TinyLM` et `FashionCNN`.

<!--en:0bfe3da5-->
## Échelle de bruit du gradient

<!--en:dd283bf6-->
### Signal, bruit et estimateur à deux tailles du lot

<!--en:a7bb4e29-->
Notons $\nabla f(\mathbf{x})$ le gradient exact sur le jeu de données complet et $\hat{\mathbf{g}}_b$ un gradient de mini-lot moyenné sur $b$ exemples indépendants, de matrice de covariance des gradients par exemple $\boldsymbol{\Sigma}$. Comme $\mathbb{E}[\hat{\mathbf{g}}_b] = \nabla f$ et $\mathbb{E}[\|\hat{\mathbf{g}}_b - \nabla f\|^2] = \operatorname{tr}(\boldsymbol{\Sigma})/b$, l'espérance de la norme au carré du gradient de mini-lot se décompose en une puissance du signal $\|\nabla f\|^2$ augmentée d'une puissance du bruit $\operatorname{tr}(\boldsymbol{\Sigma})/b$ :

<!--en:d8fc180b-->
La puissance du signal et la puissance du bruit sont égales à l'**échelle simple de bruit du gradient** :cite:`McCandlish.Kaplan.Amodei.ea.2018` :

<!--en:c165652c-->
Nous pouvons estimer à la fois $\operatorname{tr}\boldsymbol{\Sigma}$ et $\|\nabla f\|^2$ sans parcourir tout le jeu de données en mesurant la moyenne de la norme au carré du gradient $N_b = \mathbb{E}[\|\hat{\mathbf{g}}_b\|^2]$ pour deux tailles du lot $b_{\text{s}} < b_{\text{l}}$ et en résolvant le système linéaire deux-deux de l':eqref:`eq_sqnorm-bias` :

<!--en:829be3bc-->
Nous chargeons tout d'abord WikiText-103 et Fashion-MNIST sur l'accélérateur et définissons les échantillonneurs aléatoires de mini-lots `sample_fashion(b)` et `sample_lm(b)` :

<!--en:395800a5-->
À l'aide de ces échantillonneurs, nous enregistrons dans `d2l` la fonction auxiliaire d'entropie croisée `ce_loss`, la norme au carré du gradient sur l'ensemble des paramètres `grad_sq_norm` et l'estimateur à deux tailles du lot `noise_scale` :

<!--en:4249b65b-->
Évaluons à présent `noise_scale` sur `TinyLM` ($b_{\text{s}} = 8, b_{\text{l}} = 256$) à l'initialisation, puis de nouveau après $500$ pas d'Adam ($\eta = 3 \times 10^{-3}$) :

<!--en:1fd356fa-->
L'échelle de bruit d'un réseau convolutif sur des images croît-elle de la même manière ? Nous répétons la mesure sur `FashionCNN`, avec les valeurs par défaut $b_{\text{s}} = 16$ et $b_{\text{l}} = 2{,}048$ images, à l'initialisation puis après $200$ pas d'Adam ($\eta = 0.004$, soit le taux qu'utilise le balayage ci-dessous pour $b = 256$) :

<!--en:9c4ab989-->
Sur `TinyLM` à l'initialisation, chaque fenêtre réclame le même ajustement unigramme grossier, de sorte que le signal $\|\nabla f\|^2$ est élevé et que $b_{\text{noise}} \approx 2$ séquences. Une fois les statistiques fréquentes d'octets apprises (au pas $500$), $\|\nabla f\|^2$ chute tandis que la variance inter-séquences $\operatorname{tr}\boldsymbol{\Sigma}$ persiste, faisant croître $b_{\text{noise}}$ d'un facteur supérieur à dix pour atteindre $\sim 50\text{--}150$ séquences.

<!--en:47ce57dd-->
`FashionCNN` se comporte différemment. Ses dix classes étant équilibrées, un réseau non entraîné ne trouve aucun ajustement sur lequel toutes les images s'accordent, et l'échelle de bruit est de l'ordre de $100$ images dès le premier pas. Au cours des $200$ pas, l'estimation évolue de moins d'un facteur deux, dans un sens ou dans l'autre selon l'exécution, et demeure de l'ordre de $100$ images.

<!--en:5183c8d4-->
## Taille du lot, efficacité par pas et mise à l'échelle du taux d'apprentissage

<!--en:33ca62ec-->
### Taille de pas optimale et frontière d'efficacité

<!--en:c4201e54-->
En prenant l'espérance de la borne de descente $L$-régulière $f(\mathbf{x} - \eta\hat{\mathbf{g}}_b) - f(\mathbf{x}) \le -\eta\nabla f^\top \hat{\mathbf{g}}_b + \frac{L}{2}\eta^2\|\hat{\mathbf{g}}_b\|^2$ et en y substituant l':eqref:`eq_sqnorm-bias`, nous obtenons

<!--en:9dfd9547-->
La minimisation du membre de droite par rapport à $\eta$ fournit la taille de pas optimale $\eta_{\text{opt}}(b)$ ainsi que la diminution garantie en un pas :

<!--en:2485581c-->
*(Remplacer le majorant scalaire de régularité $L\mathbf{I}$ par la hessienne locale $\mathbf{H}$ conduit exactement aux mêmes expressions avec l'échelle de bruit pondérée par la courbure $\operatorname{tr}(\mathbf{H}\boldsymbol{\Sigma}) / (\nabla f^\top\mathbf{H}\nabla f)$ :cite:`McCandlish.Kaplan.Amodei.ea.2018`, dont $b_{\text{noise}}$ dans l':eqref:`eq_noise-scale` constitue un substitut sans hessienne.)*

<!--en:b16a653f-->
Comme chaque pas de taille du lot $b$ accomplit une fraction $(1 + b_{\text{noise}}/b)^{-1}$ du progrès d'un pas exact sur le lot complet, atteindre une perte cible nécessitant $S_{\min}$ pas en lot complet demande $S(b)$ pas et un total de $E(b) = b\,S(b)$ exemples d'entraînement :

<!--en:9f953a45-->
où $E_{\min} = b_{\text{noise}} S_{\min}$ désigne le budget minimal de données atteint dans la limite des petits lots $b \ll b_{\text{noise}}$. À la **taille du lot critique** $b_{\text{crit}} = b_{\text{noise}}$, le nombre de pas comme le nombre d'exemples valent deux fois leur minimum théorique ($S = 2S_{\min}, E = 2E_{\min}$), marquant le coude de la frontière de Pareto $((E/E_{\min} - 1)(S/S_{\min} - 1) = 1$).

<!--en:f2fe8d67-->
### Mise à l'échelle linéaire ou en racine carrée du taux d'apprentissage

<!--en:dcf4be1b-->
Lorsqu'on augmente la taille du lot de $b_0$ à $b$ dans le régime dominé par le bruit ($b_0, b \ll b_{\text{noise}}$), comment le taux d'apprentissage $\eta$ doit-il évoluer ?

<!--en:2d22cced-->
* **SGD et momentum (mise à l'échelle linéaire) :** d'après l':eqref:`eq_best-step`, lorsque $b \ll b_{\text{noise}}$, $\eta_{\text{opt}}(b) \approx \frac{b}{L b_{\text{noise}}} \propto b$. De façon équivalente, $k$ pas de taille $\eta_0$ sur une taille du lot $b_0$ correspondent à un seul pas de taille $k\eta_0$ sur une taille du lot $k b_0$ tout en préservant le plancher de bruit stationnaire $\propto \eta / b$ :cite:`Goyal.Dollar.Girshick.ea.2017,Smith.Kindermans.Ying.ea.2018`.

<!--en:720c7ef6-->
* **Adam et AdamW (mise à l'échelle en racine carrée) :** dans le régime dominé par le bruit où le gradient d'une coordonnée possède une moyenne $\bar{g}$ et un écart-type $\sigma / \sqrt{b}$, Adam normalise le gradient par son échelle RMS $\sqrt{\hat{v}_t} \approx \sigma / \sqrt{b}$, produisant une dérive par pas $-\eta(\sqrt{b}/\sigma)\bar{g}$ et un bruit de pas $-\eta z$ ($z \sim \mathcal{N}(0, 1)$). Comme le dénominateur $\sigma/\sqrt{b}$ fournit déjà un facteur $\sqrt{b/b_0}$, reproduire la dérive et la variance cumulée de $k = b/b_0$ petits pas en un seul grand pas exige de mettre $\eta$ à l'échelle selon $\sqrt{b/b_0}$ :cite:`Malladi.Lyu.Panigrahi.ea.2022` :

<!--en:8470d842-->
Une fois que $b$ dépasse $b_{\text{crit}}$, le bruit du gradient ne domine plus le dénominateur et le taux d'apprentissage optimal sature à la limite déterministe imposée par la courbure au lieu de continuer à croître avec $b$ :cite:`Shallue.Lee.Antognini.ea.2019`.

<!--en:62c64e47-->
## Vérification empirique : nombre de pas vers la cible et règles d'échelle

<!--en:9e42aae0-->
Pour mesurer le nombre de pas $S(b)$ requis afin d'atteindre une perte cible fixée hors échantillon, nous définissons d'abord `eval_loss` pour évaluer `ce_loss` sur les tenseurs de validation par blocs de $4{,}096$ exemples :

<!--en:85cfdc94-->
Le dispositif d'arrêt `train_to_target` vérifie `eval_loss` tous les `eval_every` pas au sein de `d2l.train_steps` et renvoie le nombre de pas auquel `target` est atteint (ou `inf` si `max_steps` est épuisé) :

<!--en:e0019e25-->
Nous exécutons d'abord `train_to_target` sur `TinyLM` (perte cible de validation de $1.9$ nat/octet) pour $b \in \{4, 16, 64, 256\}$ séquences à partir d'une initialisation commune, en mettant le taux d'apprentissage d'Adam à l'échelle selon $\eta = 0.003\sqrt{b / 64}$ :

<!--en:6937fccb-->
Nous répétons ce balayage du nombre de pas vers la cible sur `FashionCNN` (perte cible de $0.35$) pour $b \in \{8, 32, 128, 512, 2048\}$ images, en mettant à l'échelle $\eta = 0.004\sqrt{\min(b, 512)/256}$ jusqu'à $b = 512$ :

<!--en:ab6caecc-->
Comme $S(b) = S_{\min}(1 + b_{\text{crit}}/b)$ dépend linéairement de $1/b$, `fit_steps` extrait le plancher asymptotique de pas $S_{\min}$ ainsi que la taille du lot critique empirique $b_{\text{crit}}$ pour les deux modèles par moindres carrés pondérés :

<!--en:e9818edb-->
Normaliser le nombre d'exemples $E(b) = b\,S(b)$ de chaque exécution par $E_{\min} = b_{\text{crit}} S_{\min}$ et son nombre de pas par $S_{\min}$ permet de représenter les deux modèles face à la frontière de Pareto universelle de l':eqref:`eq_steps-examples` :

<!--en:f7017527-->
Les deux architectures se placent au voisinage de la courbe universelle $(E/E_{\min} - 1)(S/S_{\min} - 1) = 1$ (un point proche de $E = E_{\min}$ se situe sur la paroi raide de la courbe, où une légère imprécision sur le nombre de pas mesuré le déplace fortement vers le haut ou vers le bas), avec des tailles du lot critiques ajustées $b_{\text{crit}} \sim 100$ séquences pour `TinyLM` et $b_{\text{crit}} \sim 200\text{--}400$ images pour `FashionCNN`. Pour `TinyLM`, l'ajustement concorde avec l'estimation à deux lots de $b_{\text{noise}}$ mesurée plus haut, légèrement inférieure à $100$ séquences. Pour `FashionCNN`, il est deux à quatre fois supérieur à l'estimation d'environ $100$ images : l'échelle de bruit simple néglige la courbure et fournit donc l'ordre de grandeur de $b_{\text{crit}}$ plutôt que sa valeur exacte.

<!--en:dbd79c7e-->
Enfin, nous vérifions directement les règles de mise à l'échelle linéaire ($\eta \propto b$) et en racine carrée ($\eta \propto \sqrt{b}$) du taux d'apprentissage de l':eqref:`eq_lr-rules` sur `FashionCNN` pour un budget de données fixé à $12{,}800$ images ($1/5$ d'époque). La fonction auxiliaire `final_loss_at` exécute `d2l.lr_sweep` pendant `num_examples // b` pas à la taille du lot `b` et renvoie les pertes finales moyennées sur le dernier quart de chaque exécution :

<!--en:898e4ff2-->
Sous la SGD avec momentum ($\beta = 0.9$), multiplier la taille du lot par $8\times$ de $b = 8$ à $b = 64$ sur la grille `sgd_lrs` décale le taux d'apprentissage optimal vers la droite d'un facteur $4\text{--}8\times$ (pour $b = 64$, la perte finale est presque plate entre $\eta = 0.05$ et $0.1$) :

<!--en:cf749ca5-->
À l'inverse, multiplier la taille du lot par $64\times$ de $b = 2$ à $b = 128$ sous Adam sur la grille `adam_lrs` ne décale le taux d'apprentissage optimal que d'un facteur $4\text{--}8\times$ ($2$ à $3$ crans de grille d'un facteur $2\times$), ce qui correspond bien à $\sqrt{64} = 8\times$ plutôt qu'à $64\times$ :

<!--en:439f8d23-->
### Procédure pratique de sélection de la taille du lot

<!--en:de13f5a4-->
1. **Saturer d'abord les unités arithmétiques du matériel :** augmentez $b$ au moins jusqu'à ce que le temps d'exécution par pas commence à croître linéairement avec $b$ (:numref:`sec_sgd`).

<!--en:23ea1577-->
2. **Estimer $b_{\text{noise}}$ après l'échauffement :** mesurez `noise_scale` après la chute initiale de la perte (par exemple après quelques centaines de pas d'entraînement), car $b_{\text{noise}}$ peut être très faible à l'initialisation puis croître de $1\text{--}2$ ordres de grandeur au cours de l'entraînement, comme observé sur `TinyLM` (ce qui motive les rampes progressives de taille du lot dans les grands préentraînements tels que GPT-3 :cite:`brown2020language`).

<!--en:e9f0228a-->
3. **Positionner $b$ par rapport à $b_{\text{crit}} \approx b_{\text{noise}}$ :** lorsque le calcul ou les données constituent le goulot d'étranglement, choisissez $b \lesssim 0.3\,b_{\text{crit}}$ ; lorsque le temps réel sur des accélérateurs parallèles est critique, choisissez $b \approx b_{\text{crit}}$ (où $S = 2S_{\min}$ et $E = 2E_{\min}$), et évitez $b \gg b_{\text{crit}}$.

<!--en:01eccfbd-->
4. **Mettre $\eta$ à l'échelle selon l':eqref:`eq_lr-rules` :** adaptez $\eta \propto b$ pour la SGD avec ou sans momentum et $\eta \propto \sqrt{b}$ pour AdamW jusqu'à $b_{\text{crit}}$, en l'associant à un échauffement linéaire (:numref:`subsec_scheduler-warmup`).

<!--en:30ac03ff-->
## Résumé

<!--en:3bc7148b-->
L'**échelle de bruit du gradient** $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ repère la taille du lot à laquelle la puissance du bruit d'échantillonnage égale la puissance du signal, et peut être estimée en ligne sans parcourir l'intégralité du jeu de données à partir des normes au carré du gradient mesurées pour deux tailles du lot $b_{\text{s}} < b_{\text{l}}$ (:eqref:`eq_sqnorm-bias`). Avec des taux d'apprentissage réglés, le nombre de pas $S(b)$ et le nombre d'exemples $E(b) = b\,S(b)$ requis pour atteindre une perte cible obéissent au compromis hyperbolique $S(b)/S_{\min} = 1 + b_{\text{crit}}/b$ et $E(b)/E_{\min} = 1 + b/b_{\text{crit}}$ autour du coude $b_{\text{crit}} \approx b_{\text{noise}}$, séparant un régime de petits lots économe en données ($b \ll b_{\text{crit}}$) d'un régime de grands lots saturé en nombre de pas ($b \gg b_{\text{crit}}$). En dessous de $b_{\text{crit}}$, le taux d'apprentissage optimal croît linéairement ($\eta \propto b$) pour la SGD avec ou sans momentum, et selon la racine carrée ($\eta \propto \sqrt{b}$) pour Adam et AdamW, avant de plafonner une fois que $b$ dépasse $b_{\text{crit}}$.

<!--en:2294243a-->
## Exercices

<!--en:788c2e66-->
1. **Augmentation de la taille du lot à taux d'apprentissage inchangé.** À l'aide de l':eqref:`eq_noisy-step` et de l':eqref:`eq_best-step`, montrez que si $\eta$ est maintenu fixe à $\eta_0 = \eta_{\text{opt}}(b_0)$ tandis que la taille du lot est portée à $b > b_0$, le gain garanti sur un pas s'améliore d'un facteur $2 - (1 + b_{\text{noise}}/b)/(1 + b_{\text{noise}}/b_0) < 2$, sans jamais dépasser le double même lorsque $b \to \infty$.
   :exlabel:`ex_batch-size-fixed-rate`

<!--en:6bb1aa02-->
1. **Taille du lot optimale en temps réel ou optimale pour le budget de calcul.** Si un pas à la taille du lot $b$ prend un temps réel $t(b) = t_0(1 + b/b_{\text{sat}})$, utilisez l':eqref:`eq_steps-examples` pour établir la taille du lot $b^\star$ qui minimise le temps réel total $T(b) = t(b)S(b)$ et calculez son surcoût en données $E(b^\star)/E_{\min}$.
   :exlabel:`ex_batch-size-time-optimal-compute-optimal`

<!--en:6b6b083c-->
1. [code] **Évolution du signal et du bruit au cours de l'entraînement.** Modifiez `noise_scale` afin de renvoyer séparément $\operatorname{tr}\boldsymbol{\Sigma}$, $\|\nabla f\|^2$ et leur rapport $b_{\text{noise}}$, suivez ces trois grandeurs sur `TinyLM` aux pas $0, 25, 50, 100, 200, 500, 1000, 2000, 3000$, et vérifiez que la croissance d'un facteur $100\times$ de $b_{\text{noise}}$ résulte principalement de la chute du signal $\|\nabla f\|^2$ plutôt que d'une hausse de $\operatorname{tr}\boldsymbol{\Sigma}$.
   :exlabel:`ex_batch-size-noise-scale-over-training`

<!--en:718b1d9a-->
1. [code] **Mise à l'échelle au-delà de la taille du lot critique.** Étendez le balayage du nombre de pas vers la cible sur `TinyLM` de la :numref:`subsec_batch-size-steps` jusqu'à $b = 1{,}024$ en comparant la règle en racine carrée $\eta \propto \sqrt{b}$ au plafonnement de $\eta$ à sa valeur pour $b = 256$, puis expliquez pourquoi continuer à augmenter $\eta$ au-dessus de $b_{\text{crit}}$ dégrade la convergence.
   :exlabel:`ex_batch-size-past-elbow`

<!--en:27eaf5d4-->
[Discussions](https://d2l.discourse.group/t/36765)

<!--en:d8dc56bb-->
Taille du lot, échelle de bruit du gradient et taille du lot critique<br>**puissance du signal et du bruit · estimateur à deux lots · frontière de Pareto pas-exemples · taille du lot critique · règles d'échelle linéaire et en √b**

<!--en:b719757b-->
::: {.slide title="Quand doubler la taille du lot divise-t-il par deux le nombre de pas ?"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:ad38c601-->
- **Petit lot ($b: 4 \to 16$, $4\times$) :** régime dominé par le bruit ; le moyennage réduit la variance d'échantillonnage $\operatorname{tr}(\boldsymbol{\Sigma})/b$, procurant **$\approx 3\times$ moins de pas** pour un coût en données quasi constant ($\approx 1.1\text{--}1.3\times E(4)$).

<!--en:43fbae7a-->
- **Grand lot ($b: 64 \to 256$, $4\times$) :** régime dominé par la courbure ; les gradients de mini-lot coïncident déjà avec $\nabla f$, n'offrant plus qu'**$\approx 2\times$ moins de pas** tout en doublant le coût en données et en FLOP.

<!--en:96eb71f5-->
- **Le coude ($b_{\text{crit}} \approx b_{\text{noise}}$) :** gouverné par l'échelle de bruit du gradient $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ (McCandlish et al., 2018).

<!--en:263794ad-->
::: {.slide title="Puissance du signal, puissance du bruit et échelle de bruit du gradient"}

<!--en:797916de-->
[Le rapport signal sur bruit d'un mini-lot]{.kicker}

<!--en:4195f4ab-->
- **Décomposition de l'espérance de la norme au carré :**
  $$\mathbb{E}\big[\|\hat{\mathbf{g}}_b\|^2\big] = \underbrace{\|\nabla f\|^2}_{\text{Signal power}} + \underbrace{\frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}}_{\text{Noise power}}$$

<!--en:fe05393a-->
- **Échelle simple de bruit du gradient :** la taille du lot pour laquelle la puissance du bruit égale celle du signal :
  $$b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$$

<!--en:743d8572-->
- Pour $b \ll b_{\text{noise}}$, $\hat{\mathbf{g}}_b$ est essentiellement constitué de bruit d'échantillonnage ; pour $b \gg b_{\text{noise}}$, $\hat{\mathbf{g}}_b \approx \nabla f$.

<!--en:07aa677e-->
::: {.slide title="Un estimateur à deux lots pour b_noise sans passe complète"}

<!--en:027e1295-->
[Estimation en ligne de l'échelle de bruit]{.kicker}

<!--en:19b86129-->
- Calculer directement $\|\nabla f\|^2$ exigerait une passe complète sur le jeu de données.

<!--en:754f274c-->
- À la place, on mesure la norme quadratique moyenne du gradient $N_b = \mathbb{E}[\|\hat{\mathbf{g}}_b\|^2]$ pour deux tailles de mini-lot $b_{\text{s}} < b_{\text{l}}$ et l'on résout le système linéaire $2 \times 2$ donné par $N_b = \|\nabla f\|^2 + \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$ :
  $$\operatorname{tr}\boldsymbol{\Sigma} \approx \frac{N_{b_{\text{s}}} - N_{b_{\text{l}}}}{1/b_{\text{s}} - 1/b_{\text{l}}}$$

<!--en:add7615f-->
- La norme du signal vaut alors $\|\nabla f\|^2 \approx \frac{b_{\text{l}} N_{b_{\text{l}}} - b_{\text{s}} N_{b_{\text{s}}}}{b_{\text{l}} - b_{\text{s}}}$. Par exemple, si $N_{16} = 0.50$ et $N_{2048} = 0.103$, alors $\operatorname{tr}\boldsymbol{\Sigma} \approx 6.4$, $\|\nabla f\|^2 \approx 0.10$ et $b_{\text{noise}} \approx 64$.

<!--en:713ef73f-->
::: {.slide title="Croissance de b_noise au cours de l'entraînement sur TinyLM"}

<!--en:1494161b-->
[Évolution dynamique de l'échelle de bruit]{.kicker}

<!--en:cb84686c-->
- Mesure de `noise_scale` sur `TinyLM` ($b_{\text{s}} = 8, b_{\text{l}} = 256$ séquences) avant et après $500$ pas d'Adam ($\eta = 3 \times 10^{-3}$) :
  - **À l'initialisation (pas 0) :** $b_{\text{noise}} \approx 2$ séquences. Comme chaque fenêtre non entraînée réclame le même réajustement global des fréquences d'octets, le signal cohérent $\|\nabla f\|^2$ est considérable.
  - **Après 500 pas :** $b_{\text{noise}}$ croît d'un facteur **$>30\times$ jusqu'à $\sim 50\text{--}150$ séquences** à mesure que $\|\nabla f\|^2$ diminue tandis que le désaccord inter-séquences $\operatorname{tr}\boldsymbol{\Sigma}$ persiste.

<!--en:aa9de17e-->
::: {.slide title="Taille de pas optimale et progrès par pas en présence de bruit"}

<!--en:8d7a0212-->
[La borne de descente bruitée]{.kicker}

<!--en:0088a06a-->
- **Borne de descente $L$-régulière bruitée :**
  $$\mathbb{E}[f(\mathbf{x} - \eta\hat{\mathbf{g}}_b)] - f(\mathbf{x}) \le -\eta\|\nabla f\|^2 + \frac{L}{2}\eta^2\|\nabla f\|^2\Big(1 + \frac{b_{\text{noise}}}{b}\Big)$$

<!--en:622e330d-->
- **Taille de pas optimale et gain garanti par pas :**
  $$\eta_{\text{opt}}(b) = \frac{1}{L\,(1 + b_{\text{noise}}/b)}, \quad \Delta f_{\text{opt}}(b) = \frac{\|\nabla f\|^2}{2L\,(1 + b_{\text{noise}}/b)}$$

<!--en:f02ba678-->
- En $b = b_{\text{noise}}$, $\eta_{\text{opt}}$ et $\Delta f_{\text{opt}}$ valent tous deux **exactement la moitié** de leurs valeurs en lot complet ($b \to \infty$).

<!--en:f3a41488-->
::: {.slide title="Frontière de Pareto pas-données et taille du lot critique"}

<!--en:7bcf4b44-->
[Loi universelle de compromis]{.kicker}

<!--en:b548adb0-->
- **Nombre de pas $S(b)$ et d'exemples $E(b) = b\,S(b)$ ($E_{\min} = b_{\text{crit}}S_{\min}$) :**
  $$\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b}, \qquad \frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$$

<!--en:b8c8314d-->
- **Petit lot ($b = 0.1\,b_{\text{crit}}$) :** $11\,S_{\min}$ pas, mais seulement $1.10\,E_{\min}$ données.

<!--en:4d16c020-->
- **Coude critique ($b = b_{\text{crit}}$) :** équilibre à **$2\,S_{\min}$ pas et $2\,E_{\min}$ données**.

<!--en:13532b42-->
- **Lot surdimensionné ($b = 10\,b_{\text{crit}}$) :** économise $<50\%$ des pas par rapport à $b_{\text{crit}}$ pour une facture en données multipliée par $5.5\times$ ($11\,E_{\min}$).

<!--en:cfd6e915-->
::: {.slide title="Pourquoi la SGD suit une règle linéaire (η ∝ b) sous b_crit"}

<!--en:7a9e2359-->
[Règle d'échelle linéaire pour les optimiseurs non normalisés]{.kicker}

<!--en:59405d5a-->
- **Limite des petits lots ($b \ll b_{\text{noise}}$) :**
  $$\eta_{\text{opt}}(b) = \frac{1}{L\,(1 + b_{\text{noise}}/b)} \approx \frac{b}{L\,b_{\text{noise}}} \implies \eta(b) = \frac{b}{b_0}\eta_0$$

<!--en:31a689fa-->
- **Équivalence des trajectoires et du plancher de bruit (Goyal et al., 2017) :** $k = b/b_0$ petits pas à $(\eta_0, b_0)$ équivalent à un pas à $(k\eta_0, kb_0)$ tout en maintenant constants $\eta/b$ (et la perte excédentaire $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$).

<!--en:f36d7d5d-->
- **Saturation au-delà de $b_{\text{crit}}$ :** pour $b \gg b_{\text{crit}}$, $\eta_{\text{opt}} \to 1/L$ ; prolonger l'échelle linéaire au-delà de $b_{\text{crit}}$ viole la condition $\eta < 2/L$.

<!--en:75643f1f-->
::: {.slide title="Pourquoi Adam suit une règle en racine carrée (η ∝ √b) sous b_crit"}

<!--en:03b6e839-->
[Règle d'échelle en racine carrée pour les optimiseurs adaptatifs]{.kicker}

<!--en:d2a0edf1-->
Pourquoi **Adam / AdamW** exige-t-il une **mise à l'échelle en racine carrée** $\eta(b) = \sqrt{b/b_0}\,\eta_0$ plutôt qu'une mise à l'échelle linéaire dans le régime dominé par le bruit (Malladi et al., 2022) ?

<!--en:253ba539-->
- Considérons une coordonnée dont le gradient de mini-lot a pour moyenne exacte $\bar{g}$ et pour bruit d'échantillonnage $z\,\frac{\sigma}{\sqrt{b}}$ ($z \sim \mathcal{N}(0, 1)$) avec $\frac{\sigma}{\sqrt{b}} \gg |\bar{g}|$.

<!--en:d16b6c14-->
- **Le dénominateur d'Adam varie déjà avec $\sqrt{b}$ :** comme $\sqrt{\hat{v}_t} \approx \sqrt{\bar{g}^2 + \sigma^2/b} \approx \frac{\sigma}{\sqrt{b}}$, la division par $\sqrt{\hat{v}_t}$ amplifie déjà automatiquement la dérive du signal d'un facteur $\sqrt{b}$ :
  $$\Delta x_t \approx -\eta\,\frac{\bar{g} + z\,\sigma/\sqrt{b}}{\sigma/\sqrt{b}} = \underbrace{-\eta\,\frac{\sqrt{b}}{\sigma}\,\bar{g}}_{\text{Deterministic drift}} \;-\; \underbrace{\eta\,z}_{\text{Unit-variance step noise}}$$

<!--en:d180120e-->
- **Reproduire $k = b/b_0$ petits pas en $1$ grand pas :** sur $k$ petits pas à $(\eta_0, b_0)$, la dérive cumulée vaut $k \cdot \eta_0\frac{\sqrt{b_0}}{\sigma}\bar{g}$ et la variance cumulée du bruit vaut $k\,\eta_0^2$. Un seul pas à la taille du lot $b = k b_0$ reproduit **à la fois** la dérive cumulée et la variance cumulée lorsque :
  $$\eta(b) = \sqrt{k}\,\eta_0 = \sqrt{\frac{b}{b_0}}\;\eta_0$$

<!--en:5ffde008-->
::: {.slide title="Échelle empirique du nombre de pas vers la cible sur TinyLM"}

<!--en:ea2b44d4-->
[Balayage sur modèle de langage]{.kicker}

<!--en:5814ab3c-->
- Entraînement de `TinyLM` avec Adam ($\eta = 0.003\sqrt{b/64}$) jusqu'à une perte de validation hors échantillon de $1.9$ nat pour $b \in \{4, 16, 64, 256\}$ séquences :
  - **$b = 4 \to 16$ ($4\times$) :** le nombre de pas diminue d'environ **$3\times$** ($\approx 4{,}000 \to 1{,}200$), suivant de près la droite en pointillés de mise à l'échelle parfaite ($S \propto 1/b$).
  - **$b = 64 \to 256$ ($4\times$) :** le nombre de pas ne diminue plus que d'environ **$2\times$** ($\approx 430 \to 215$), doublant le nombre total de séquences traitées ($\approx 27{,}000 \to 55{,}000$) lorsque $b$ franchit $b_{\text{crit}} \sim 100$.

<!--en:0946aceb-->
::: {.slide title="Échelle empirique du nombre de pas vers la cible sur FashionCNN"}

<!--en:e864ea36-->
[Balayage sur classifieur d'images]{.kicker}

<!--en:2a3e27f0-->
- Entraînement de `FashionCNN` avec Adam jusqu'à une perte de $0.35$ pour $b \in \{8, 32, 128, 512, 2048\}$ images :
  - **$b = 8 \to 32 \to 128$ :** réduction quasi linéaire du nombre de pas (de $2{,}300\text{--}3{,}000$ pas à environ $700$, puis environ $240$) avec une hausse modérée du coût total en exemples ($\sim 19{,}000\text{--}32{,}000$ images).
  - **$b = 512 \to 2{,}048$ ($4\times$) :** n'économise qu'environ un tiers des pas ($\approx 120 \to 80$) tout en triplant presque la facture en données jusqu'à $163{,}840$ images.

<!--en:252d2a8d-->
::: {.slide title="Ajuster S_min et b_crit par moindres carrés en 1/b"}

<!--en:cafa72dc-->
[Extraction de la taille du lot critique]{.kicker}

<!--en:353e1abf-->
- Comme $S(b) = S_{\min}\!\left(1 + \frac{b_{\text{crit}}}{b}\right) = S_{\min} + (S_{\min}b_{\text{crit}})\frac{1}{b}$ est linéaire en $1/b$, une régression linéaire pondérée extrait directement les deux asymptotes à partir des nombres de pas :
  - **Ordonnée à l'origine :** plancher minimal de pas en lot complet $S_{\min}$.
  - **Pente / ordonnée à l'origine :** taille du lot critique empirique $b_{\text{crit}}$.

<!--en:af54f005-->
- Les valeurs ajustées ($b_{\text{crit}} \sim 80\text{--}110$ séquences sur `TinyLM` et $b_{\text{crit}} \sim 200\text{--}350$ images sur `FashionCNN`) concordent en ordre de grandeur avec l'estimateur à deux lots de l'échelle de bruit du gradient $b_{\text{noise}}$.

<!--en:8f8f847c-->
::: {.slide title="Superposition sur la courbe de Pareto normalisée universelle"}

<!--en:0bdf4442-->
[Frontière entre pas et exemples]{.kicker}

<!--en:6714c7de-->
- Éliminer $b / b_{\text{crit}}$ entre $\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b}$ et $\frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$ (où $E_{\min} = b_{\text{crit}}S_{\min}$) donne une hyperbole indépendante de l'architecture :
  $$\left(\frac{E}{E_{\min}} - 1\right)\left(\frac{S}{S_{\min}} - 1\right) = 1$$

<!--en:242f807a-->
- Normaliser `TinyLM` et `FashionCNN` par leurs paramètres ajustés $(S_{\min}, E_{\min})$ superpose les deux modèles sur cette unique courbe :
  - **Branche supérieure gauche ($b \ll b_{\text{crit}}$) :** sobre en données ($E \approx E_{\min}$), nombreux pas séquentiels.
  - **Coude ($b = b_{\text{crit}}$) :** $(2E_{\min}, 2S_{\min})$.
  - **Branche inférieure droite ($b \gg b_{\text{crit}}$) :** le nombre de pas sature ($S \approx S_{\min}$) tandis que le coût en données explose.

<!--en:2f9104b8-->
::: {.slide title="Vérifier la règle d'échelle linéaire (η ∝ b) pour la SGD"}

<!--en:e4d53194-->
[SGD avec momentum sur FashionCNN]{.kicker}

<!--en:dd7a785c-->
- Pour un budget fixe de $E = 12{,}800$ images ($1/5$ d'époque), balayage de la SGD avec momentum ($\beta = 0.9$) sur une grille géométrique de raison $2$ pour $b = 8$ ($1{,}600$ pas) et $b = 64$ ($200$ pas) :
  - Multiplier la taille du lot par **$8\times$ ($8 \to 64$)** décale la courbe de perte en U ainsi que son taux d'apprentissage optimal vers la droite d'un facteur **$4\text{--}8\times$** ($0.0125 \to 0.05\text{--}0.10$).
  - Laisser $\eta$ inchangé à $0.0125$ en passant à $b = 64$ bride sévèrement l'exécution de $200$ pas.

<!--en:4739626c-->
::: {.slide title="Vérifier la règle en racine carrée (η ∝ √b) pour Adam"}

<!--en:83198386-->
[Adam sur FashionCNN pour une hausse de lot de 64×]{.kicker}

<!--en:362b9bed-->
- Pour le même budget de $12{,}800$ images, augmentation de la taille du lot d'un facteur **$64\times$ ($b = 2 \to 128$)** sous Adam sur une grille de $13$ points de raison $2$ :
  - **Sans mise à l'échelle ($1\times$) :** $\eta$ est $4\text{--}8\times$ trop petit pour $b = 128$, perdant environ $0.1$ nat.
  - **Règle en racine carrée ($\sqrt{64} = 8\times = 2^3$, $+3$ crans de grille) :** tombe sur l'optimum empirique ($\eta = 0.0064$) ou à un cran de grille près.
  - **Règle linéaire ($64\times = 2^6$, $+6$ crans de grille) :** dépasse l'optimum jusque sur la paroi droite instable : la perte est la pire des trois, et à ce taux ou un cran au-dessus elle stagne à $\log 10 \approx 2.3$, si bien que le réseau n'apprend rien.

<!--en:c8d6d134-->
::: {.slide title="Rampes dynamiques de taille du lot et recette pratique de sélection"}

<!--en:f3151170-->
[Guide d'ingénierie]{.kicker}

<!--en:edf89931-->
- **Pourquoi augmenter progressivement $b$ au cours de l'entraînement ?** Comme $b_{\text{noise}}$ peut croître d'un facteur $10\text{--}100\times$ entre le pas 0 et le milieu de l'entraînement, les entraînements à grande échelle augmentent $b$ dynamiquement (p. ex. Llama 3 : $4\text{M} \to 16\text{M}$ jetons).

<!--en:0ab6a809-->
- **Protocole de sélection en quatre étapes :**
  1. Choisir $b \ge b_{\text{sat}}$ afin de saturer les unités matricielles du GPU.
  2. Mesurer $b_{\text{noise}}$ après l'échauffement vers les pas $300\text{--}500$.
  3. Choisir $b \lesssim 0.3\,b_{\text{crit}}$ (limité par le calcul) ou $b \approx b_{\text{crit}}$ (limité par le temps réel).
  4. Adapter $\eta \propto b$ (SGD) ou $\eta \propto \sqrt{b}$ (AdamW) avec un échauffement linéaire.

<!--en:7427cffb-->
::: {.slide title="Vérification des acquis : estimateur à deux lots et règles d'échelle"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:c6382487-->
Déterminez la prédiction quantitative associée à chaque scénario de taille du lot :

<!--en:644e8189-->
1. **Estimateur à deux lots :** au pas $500$, la mesure des normes quadratiques moyennes du gradient en $b_{\text{s}} = 10$ et $b_{\text{l}} = 100$ donne $N_{10} = 1.0$ et $N_{100} = 0.19$. Que valent $\operatorname{tr}\boldsymbol{\Sigma}$, $\|\nabla f\|^2$ et $b_{\text{noise}}$ ?

<!--en:ce4492b4-->
2. **Ajout de GPU près de $b_{\text{crit}}$ :** `TinyLM` s'entraîne avec AdamW à $b = 64$ et $\eta = 3 \times 10^{-3}$ lorsque $b_{\text{crit}} = 100$. Si l'on double la taille du lot à $b = 128$ sur deux GPU, quel taux d'apprentissage la règle en racine carrée recommande-t-elle, de quel facteur le nombre de pas $S(b)$ diminue-t-il et de quel facteur le volume total de données $E(b)$ augmente-t-il ?

<!--en:3e4d835d-->
3. **Pourquoi l'échauffement est indispensable à grand $b$ :** si $b_{\text{crit}} = 256$ à mi-entraînement, pourquoi ne peut-on pas appliquer dès le pas $t = 1$, sans échauffement, le taux d'apprentissage majoré d'un facteur $\sqrt{256/16} = 4\times$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:1fcd5d43-->
1. $\operatorname{tr}\boldsymbol{\Sigma} = \frac{1.0 - 0.19}{1/10 - 1/100} = \frac{0.81}{0.09} =$ **$9.0$** ; $\|\nabla f\|^2 = 0.19 - \frac{9.0}{100} =$ **$0.10$** ; et **$b_{\text{noise}} = \frac{9.0}{0.10} = 90$**.

<!--en:1f81038b-->
2. La règle en racine carrée donne **$\eta = \sqrt{2} \times 3 \times 10^{-3} \approx 4.24 \times 10^{-3}$**. Le nombre de pas diminue d'un facteur $\frac{1 + 100/64}{1 + 100/128} = \frac{2.5625}{1.78125} \approx$ **$1.44\times$** (soit $69\%$ du temps réel sur 2 GPU), tandis que le volume total de données traitées augmente d'un facteur $\frac{1 + 128/100}{1 + 64/100} = \frac{2.28}{1.64} \approx$ **$1.39\times$ ($+39\%$ de données)**.

<!--en:b41602a6-->
3. Au pas $t = 0$, $b_{\text{noise}}(0) \approx 2 \ll 256$, si bien que $b = 256$ se trouve initialement loin dans le régime dominé par la courbure ($b \gg b_{\text{noise}}(0)$), où un taux d'apprentissage multiplié par $4\times$ dépasse le plafond initial de stabilité.

<!--en:c660a564-->
::: {.slide title="Résumé : échelle de bruit du gradient et taille du lot critique"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:70ad3065-->
| Grandeur / loi | Formule mathématique | Régime / comportement d'échelle | Implication pratique |

<!--en:0802a335-->
| **Norme quadratique de mini-lot** | $\mathbb{E}\|\hat{\mathbf{g}}_b\|^2 = \|\nabla f\|^2 + \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$ | Puissance du signal $+\; 1/b$ puissance du bruit | Permet d'estimer $\operatorname{tr}\boldsymbol{\Sigma}$ et $\|\nabla f\|^2$ avec deux tailles du lot $b_{\text{s}} < b_{\text{l}}$ |

<!--en:69e5acbb-->
| **Échelle de bruit du gradient** | $b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$ | Peut croître de $10\text{--}100\times$ pendant l'entraînement quand $\|\nabla f\|^2$ baisse | Prédicteur sans hessienne de la taille du lot critique $b_{\text{crit}}$ |

<!--en:0110c915-->
| **Courbe de Pareto pas-données** | $\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b},\; \frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$ | Hyperbole universelle $(E/E_{\min}-1)(S/S_{\min}-1) = 1$ | En $b = b_{\text{crit}}$, $S = 2S_{\min}$ et $E = 2E_{\min}$ ; rendements décroissants au-delà de $b_{\text{crit}}$ |

<!--en:ed60f0a8-->
| **Échelle du taux pour la SGD** | $\eta(b) = \frac{b}{b_0}\,\eta_0$ ($b \ll b_{\text{crit}}$) | Croissance linéaire jusqu'à $b_{\text{crit}}$, puis saturation à $1/L$ | Fait correspondre $k$ petits pas à $1$ grand pas à plancher de bruit $\eta/b$ constant |

<!--en:9dab49bd-->
| **Échelle du taux pour AdamW** | $\eta(b) = \sqrt{\frac{b}{b_0}}\,\eta_0$ ($b \ll b_{\text{crit}}$) | Croissance en racine carrée car $\sqrt{\hat{v}_t} \approx \sigma/\sqrt{b}$ apporte $\sqrt{b}$ | À associer à un échauffement linéaire (ou une rampe de taille du lot) vu le faible $b_{\text{noise}}(0)$ |
