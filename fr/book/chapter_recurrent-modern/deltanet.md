<!--en:a7514c01-->
# La règle delta

<!--en:8c450eec-->
Les mémoires matricielles additives de la :numref:`sec_matrix-state` stockent chaque nouvelle paire en ajoutant $\mathbf{v}_t \mathbf{k}_t^\top$ à ce qui se trouve déjà dans $\mathbf{S}_{t-1}$. Cela fonctionne tant que chaque clé n'est associée qu'une seule fois. Le texte et le code réels *réassocient* fréquemment les clés : un programme affecte `rate = 0.05` puis met à jour `rate = 0.07` ; un récit déplace un personnage de Paris à Rome. Avec des écritures additives, interroger une clé qui a été écrite deux fois renvoie la somme de son ancienne et de sa nouvelle valeur, et des mises à jour répétées ensevelissent la dernière valeur sous des valeurs périmées. Comment une mémoire matricielle de taille fixe peut-elle écraser la valeur stockée sous une clé ?

<!--en:dbcf1af4-->
La réponse consiste à *lire avant d'écrire* : calculer ce que la mémoire prédit actuellement pour $\mathbf{k}_t$ ($\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$) et n'écrire que l'erreur de prédiction $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$. Cette *règle delta* :cite:`Widrow.Hoff.1960,Schlag.Irie.Schmidhuber.2021` effectue un pas en ligne de descente de gradient sur la perte quadratique de rappel $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ au cours de la passe avant. Ci-dessous, nous établissons la géométrie de projection de la règle delta, mesurons à la fois son gain de réassociation et son coût d'érosion du signal sur des clés aléatoires par rapport à des clés corrélées, la combinons avec une décroissance scalaire dans `GatedDeltaNet` :cite:`Yang.Kautz.Hatamizadeh.2024` évalué au moyen d'une résolution triangulaire par blocs :cite:`Yang.Wang.Zhang.ea.2024`, et concluons par une vision unifiée des mémoires séquentielles comme solveurs de régression en ligne.

<!--en:addf4128-->
## Écritures additives

<!--en:eddc9cf6-->
### Une clé écrite deux fois

<!--en:a29e2b5a-->
Quantifions d'abord comment les écritures additives échouent lorsqu'une clé est réassociée. Si une clé unitaire $\mathbf{k}$ est écrite $R$ fois avec les valeurs $\mathbf{v}^{(1)}, \ldots, \mathbf{v}^{(R)}$, une mémoire additive renvoie leur somme non pondérée :

<!--en:cff7d725-->
plus l'interférence entre clés $\sum_i (\mathbf{k}_i^\top \mathbf{k})\mathbf{v}_i$. Une décroissance scalaire $a_t \in (0, 1)$ atténue les anciennes valeurs par rapport aux plus récentes, mais elle estompe indistinctement *toutes* les clés du même âge, effaçant des faits écrits une seule fois aussi vite que les valeurs périmées de clés réassociées (exercice :exref:`ex_dn-decay`).

<!--en:f3e9a211-->
Afin d'isoler la réassociation de l'interférence entre clés, `overwrite_recall` teste 8 clés mutuellement orthonormées dans $\mathbb{R}^{64}$, en écrivant chaque clé $R \in \{1, 2, 4, 8\}$ fois avec des valeurs tirées d'un dictionnaire unitaire de 32 vecteurs et en mesurant la fréquence à laquelle le plus proche voisin de $\mathbf{S}\mathbf{k}$ dans ce dictionnaire coïncide avec la dernière valeur $\mathbf{v}^{(R)}$.

<!--en:b915f5a8-->
Même en l'absence totale d'interférence entre les 8 clés orthonormées dans $\mathbb{R}^{64}$, le rappel additif chute de $1.00$ pour $R = 1$ à $0.51$ pour $R = 2$ (un tirage à pile ou face entre les deux valeurs sommées) et à $0.21$ pour $R = 8$ (exercice :exref:`ex_dn-order`).

<!--en:8acc7bc5-->
## Les écritures comme pas de gradient

<!--en:bb340002-->
### La règle delta

<!--en:f57461fa-->
Pour remplacer la valeur associée à $\mathbf{k}_t$ tout en perturbant le moins possible les autres directions, nous mesurons l'erreur quadratique de prédiction de la mémoire sur la paire entrante $(\mathbf{k}_t, \mathbf{v}_t)$ :

<!--en:1e62642d-->
et nous effectuons un pas de descente de gradient $\mathbf{S}_t = \mathbf{S}_{t-1} - \beta_t \nabla_{\mathbf{S}} \ell_t(\mathbf{S}_{t-1})$ de taille de pas (*intensité d'écriture*) $\beta_t$ :

<!--en:d9cace69-->
C'est la *règle delta* :cite:`Widrow.Hoff.1960,Schlag.Irie.Schmidhuber.2021` : lire la prédiction courante $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$, puis ajouter la correction de rang un $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$. Remarquez que ce pas de gradient a lieu *à l'intérieur de la passe avant* sur chaque jeton, aussi bien à l'entraînement qu'à l'inférence. Pour une clé unitaire $\|\mathbf{k}_t\| = 1$, interroger $\mathbf{k}_t$ immédiatement après l':eqref:`eq_dn-delta` renvoie $\mathbf{S}_t \mathbf{k}_t = (1 - \beta_t)\hat{\mathbf{v}}_t + \beta_t \mathbf{v}_t$, soit un remplacement exact lorsque $\beta_t = 1$ et une combinaison convexe lorsque $\beta_t \in (0, 1)$. (En revanche, l'écriture additive $\mathbf{v}_t \mathbf{k}_t^\top$ correspond à un pas de montée de gradient sur l'alignement linéaire $\mathbf{v}_t^\top \mathbf{S}\mathbf{k}_t$, qui ne possède aucun point de saturation.)

<!--en:76991b4b-->
### La matrice de transition

<!--en:1fe3a9c3-->
Factoriser $\mathbf{S}_{t-1}$ dans l':eqref:`eq_dn-delta` met en évidence la transition matricielle appliquée à la mémoire existante :

<!--en:32eb5d1a-->
Pour une clé unitaire $\mathbf{k}_t$, la matrice symétrique $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ laisse invariant tout sous-espace orthogonal à $\mathbf{k}_t$ (valeur propre $1$) et multiplie la direction $\mathbf{k}_t$ par la valeur propre $1 - \beta_t$ (:numref:`fig_dn-geometry`) :

<!--en:a57359f2-->
- $\beta_t = 0$ : identité (aucune écriture) ;

<!--en:1f04d7b4-->
- $\beta_t \in (0, 1)$ : contraction partielle selon $\mathbf{k}_t$ ;

<!--en:fe753b0e-->
- $\beta_t = 1$ : projection orthogonale $\mathbf{I} - \mathbf{k}_t \mathbf{k}_t^\top$, qui efface complètement la composante selon $\mathbf{k}_t$ avant d'écrire $\mathbf{v}_t \mathbf{k}_t^\top$ ;

<!--en:e62cd025-->
- $\beta_t = 2$ : réflexion de Householder $\mathbf{I} - 2\mathbf{k}_t \mathbf{k}_t^\top$ (valeur propre $-1$), qui inverse le signe selon $\mathbf{k}_t$.

<!--en:c79aec36-->
![La transition $\mathbf{I} - \beta\mathbf{k}\mathbf{k}^\top$ agissant sur un vecteur $\mathbf{s}$ dans le plan engendré par une clé unitaire $\mathbf{k}$ et une direction orthogonale. La composante selon $\mathbf{k}$ est multipliée par $1 - \beta$ : conservée pour $\beta = 0$, réduite de moitié pour $\beta = 0.5$, supprimée pour $\beta = 1$ et inversée pour $\beta = 2$. La composante orthogonale reste inchangée.](../img/mdl-modernrnn-delta-geometry.svg)

<!--en:aec4f32b-->
Deux conséquences découlent de la valeur propre $1 - \beta_t\|\mathbf{k}_t\|^2$ :

<!--en:bcc7b4af-->
1. **Des clés de norme unité empêchent l'instabilité :** avec $\|\mathbf{k}_t\| = 1$ et $\beta_t \in [0, 2]$, toutes les valeurs propres de la transition appartiennent à $[-1, 1]$, si bien que les états mémoire homogènes n'explosent jamais géométriquement.

<!--en:cbc20745-->
2. **Des valeurs propres négatives permettent le comptage modulo 2 (parité) :** lorsque $\beta_t \in [0, 1]$, toutes les valeurs propres de la transition sont positives ou nulles, ce qui, en précision finie, ne permet pas de suivre la parité sur des longueurs de séquence arbitraires :cite:`Grazzi.Siems.Franke.ea.2025`. Étendre $\beta_t$ jusqu'à $2$ autorise des réflexions (valeur propre $-1$) qui font basculer un état stocké à chaque jeton compté, calculant ainsi la parité exacte à toute longueur. La :numref:`subsec_dn-state-tracking` teste si une couche entraînée découvre cette solution.

<!--en:c0e1690e-->
### Le coût de la correction

<!--en:1d613e91-->
Sur des clés orthonormées, $\beta_t = 1$ efface les valeurs périmées des clés réassociées sans toucher à aucune autre clé. Que se passe-t-il lorsque $n > d_k$ ou que les clés sont des vecteurs unitaires aléatoires, de sorte que deux clés distinctes $\mathbf{k}_i$ et $\mathbf{k}_t$ présentent un recouvrement non nul $\mathbf{k}_t^\top \mathbf{k}_i$ ? Chaque pas delta ultérieur le long de $\mathbf{k}_t$ projette hors de la mémoire la composante selon $\mathbf{k}_t$ de $\mathbf{v}_i \mathbf{k}_i^\top$, réduisant à chaque pas le signal stocké pour la clé $i$ d'un facteur $1 - (\mathbf{k}_t^\top \mathbf{k}_i)^2 \approx 1 - 1/d_k$ : après $m$ écritures ultérieures, seule une fraction $(1 - 1/d_k)^m \approx e^{-m/d_k}$ du signal d'une ancienne paire survit.

<!--en:7e6fe857-->
Pour observer quand l'effacement ciblé est bénéfique et quand il devient pénalisant, `delta_rule(beta)` implémente les écritures delta en ligne et `correction_cost` mesure à la fois l'erreur quadratique de lecture et le rappel par plus proche voisin en largeur $d = 64$, sur plusieurs cycles d'écriture et plusieurs niveaux de corrélation entre clés :

<!--en:1441e30b-->
Nous comparons quatre règles de mémoire (`additive`, `delta, β = 1`, `delta, β = 0.5` et `least squares` hors ligne, où `np.linalg.lstsq` minimise simultanément $\sum_{s} \|\mathbf{S}\mathbf{k}_s - \mathbf{v}_s\|^2$ sur toutes les paires) dans trois régimes : (1) 8 clés orthonormées écrites 4 fois chacune, (2) $n \in \{32, 64, 128, 256\}$ clés unitaires aléatoires indépendantes écrites une seule fois et (3) 64 clés corrélées ($\rho = 0.5$) écrites une seule fois :

<!--en:d27535cd-->
Le tableau met en lumière le compromis propre à la projection en ligne :

<!--en:9033da41-->
- **Réassociation (`8 orthonormal keys, 4 writes`) :** `delta` atteint un rappel de $1.00$ aussi bien à $\beta = 1$ qu'à $\beta = 0.5$ (erreur quadratique de $0.00$ et $0.33$), tandis que `additive` et `least squares` non pondéré font la moyenne des 4 valeurs associées à chaque clé et plafonnent à $0.28$.

<!--en:359c6209-->
- **Clés corrélées (`64 keys, ρ = 0.5`) :** comme toutes les clés partagent une direction commune, `additive` empile chaque valeur sur cette composante partagée (erreur quadratique $5.82$, rappel $0.54$), tandis que `delta` soustrait la prédiction le long de la direction partagée avant d'écrire (rappel $0.77$ à $\beta = 1$ et $0.89$ à $\beta = 0.5$).

<!--en:ed75b2fa-->
- **Clés indépendantes encombrées (`128 keys`, `256 keys`) :** ici, `delta, β = 1` présente une erreur quadratique plus faible que `additive` ($1.06$ contre $1.99$ pour $n = 128$), mais un rappel par plus proche voisin *inférieur* ($0.53$ contre $0.96$). Pourquoi ? Parce que contracter les anciennes lectures vers $\mathbf{0}$ abaisse leur erreur quadratique vers $\|\mathbf{0} - \mathbf{v}_j\|^2 = 1$ tout en érodant le signal des premières paires par rapport aux plus récentes. Utiliser un pas plus doux $\beta = 0.5$ rétablit à la fois une erreur quadratique plus faible ($0.67$) et un rappel nettement supérieur ($0.82$), ce qui motive le choix de faire de $\beta_t$ une porte dépendante de l'entrée afin que le réseau puisse employer $\beta_t \approx 1$ pour écraser une clé réassociée et un $\beta_t$ plus petit lorsqu'il accumule des faits.

<!--en:e86329ae-->
## Gated DeltaNet

<!--en:8fbf6ef5-->
### Décroissance et correction

<!--en:dfe58852-->
Comme la règle delta ne modifie $\mathbf{S}_{t-1}$ que le long de la clé courante $\mathbf{k}_t$, les directions orthogonales aux clés récentes ne s'estompent jamais d'elles-mêmes. *Gated DeltaNet* :cite:`Yang.Kautz.Hatamizadeh.2024` combine une décroissance scalaire dépendante de l'entrée $a_t \in (0, 1)$ (pour l'oubli global) avec la mise à jour directionnelle de rang un de la règle delta (pour l'écrasement ciblé des clés) :

<!--en:5e0c0ee7-->
Les deux portes remplissent des fonctions distinctes, et leurs réglages conjoints offrent à la couche trois manières de traiter une nouvelle paire (:numref:`fig_dn-gate-modes`). Lorsque $a_t$ est proche de zéro, la couche purge tout ce qu'elle a stocké et ne conserve que la nouvelle paire, ce qui constitue la bonne réponse lors d'un changement de sujet. Avec $a_t \approx 1$ et $\beta_t = 1$, elle remplace la valeur associée à la clé courante tout en laissant intactes les clés orthogonales, comme dans le test de réassociation ci-dessus. Avec $a_t \approx 1$ et un petit $\beta_t$, elle ne déplace la lecture que partiellement vers la nouvelle valeur, de sorte que plusieurs écritures sous des clés voisines sont moyennées au lieu que la dernière l'emporte seule.

<!--en:ea903058-->
![Un pas de Gated DeltaNet sur une mémoire $2 \times 2$ selon trois réglages de ses portes. Les flèches représentent les lectures selon la clé courante $\mathbf{k}_t$ (en bleu) et selon une clé orthogonale (en violet), avant le pas (en tirets) et après (en trait plein). Une décroissance $a_t$ proche de zéro purge la mémoire et seule la nouvelle paire subsiste. Avec $a_t \approx 1$, une intensité d'écriture $\beta_t = 1$ remplace la valeur sous $\mathbf{k}_t$ par $\mathbf{v}_t$ sans toucher à l'autre clé, tandis qu'un petit $\beta_t$ ne rapproche que partiellement la lecture de $\mathbf{v}_t$.](../img/mdl-modernrnn-gated-delta-modes.svg)

<!--en:5dbd7fcc-->
### Calcul par blocs

<!--en:1e26dab2-->
Comme la transition $a_t(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)$ est une matrice $d_k \times d_k$ plutôt qu'un scalaire, un balayage naïf jeton par jeton multiplierait des matrices $d_k \times d_k$ pour un coût en $O(T d_k^3)$. :citet:`Yang.Wang.Zhang.ea.2024` ont montré comment évaluer l':eqref:`eq_dn-gated` par blocs de taille $m$ grâce à la *représentation WY*. Réécrivons l':eqref:`eq_dn-gated` sous la forme d'une mise à jour additive avec décroissance $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{u}_t \mathbf{k}_t^\top$, de *valeur corrigée effective* $\mathbf{u}_t = \beta_t(\mathbf{v}_t - a_t \mathbf{S}_{t-1}\mathbf{k}_t)$. À l'intérieur d'un bloc de longueur $m$ partant d'un état initial $\mathbf{S}_0$, développer $a_t \mathbf{S}_{t-1}\mathbf{k}_t = \gamma_t \mathbf{S}_0 \mathbf{k}_t + \sum_{s < t} L_{ts}(\mathbf{k}_s^\top \mathbf{k}_t)\mathbf{u}_s$ (où $L_{ts} = \prod_{r=s+1}^t a_r$ et $\gamma_t = \prod_{r=1}^t a_r$) produit un système linéaire $m \times m$ strictement triangulaire inférieur pour les valeurs corrigées $\mathbf{u}_1, \ldots, \mathbf{u}_m$ du bloc :

<!--en:03c87c24-->
Comme le second membre est affine en $\mathbf{S}_0$, `delta_rule_writes` résout le système $m \times m$ triangulaire inférieur à diagonale unité $\mathbf{M} = \mathbf{I} + \textrm{diag}(\boldsymbol{\beta})\,\textrm{tril}_{-1}(\mathbf{L} \odot \mathbf{K}\mathbf{K}^\top)$ en parallèle sur tous les blocs et toutes les têtes pour deux seconds membres, $\mathbf{W} = \mathbf{M}^{-1}(\boldsymbol{\beta} \odot \mathbf{V})$ et $\mathbf{Z} = \mathbf{M}^{-1}((\boldsymbol{\beta} \odot \boldsymbol{\gamma}) \odot \mathbf{K})$, de sorte que $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ dès que $\mathbf{S}_0$ est connu.

<!--en:38c5a861-->
Substituer $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ dans l'état de fin de bloc $\mathbf{S}_m = \gamma_m \mathbf{S}_0 + \mathbf{U}^\top \mathbf{D}\mathbf{K}$ (où $\mathbf{D}$ est la matrice diagonale des décroissances jusqu'à la fin du bloc) exprime la transition d'un bloc à l'autre comme une récurrence matricielle affine sur les $T / m$ blocs :

<!--en:82ede4ce-->
Balayer $(\mathbf{A}, \mathbf{W}^\top \mathbf{D}\mathbf{K})$ sur les $T / m$ blocs ne coûte que $(T/m) d_k^3$ opérations (ce qui équivaut aux produits matriciels intra-bloc en $O(T d_k^2)$ lorsque $m \approx d_k$), après quoi $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ et toutes les sorties $\mathbf{Y}$ s'obtiennent en un seul produit matriciel par lots.

<!--en:90e5770f-->
Pour vérifier `chunked_delta_rule`, nous implémentons d'abord la référence séquentielle jeton par jeton `delta_rule_recurrent` :

<!--en:1e07fc2a-->
Comparons maintenant `chunked_delta_rule` pour des tailles de bloc $m \in \{16, 64\}$ à `delta_rule_recurrent` sur une séquence aléatoire de longueur $T = 256$ avec des clés normalisées à l'unité :

<!--en:1a831ded-->
L'algorithme par blocs concorde avec la récurrence au niveau des jetons à une erreur relative d'environ $\sim 10^{-7}$ près.

<!--en:2cdc020d-->
### La couche

<!--en:f9495a07-->
`GatedDeltaNet` hérite de `d2l.GatedLinearAttention` (:numref:`sec_matrix-state`), en ajoutant uniquement la projection d'intensité d'écriture `W_beta` ($\beta_{t,h} = \sigma(\mathbf{w}_{\beta,h}^\top \mathbf{x}_t + b_{\beta,h}) \in (0, 1)$ par tête) et en redéfinissant `memory` pour appeler `chunked_delta_rule`. Tous les autres composants (convolution causale de largeur 4, requêtes et clés normalisées en norme $\ell_2$, décroissance scalaire par tête, normalisation RMS par tête et porte de sortie SiLU) restent identiques.

<!--en:08491a83-->
### Réassociation

<!--en:b55ef495-->
Une couche `GatedDeltaNet` entraînée parvient-elle à écraser des clés réassociées là où `GatedLinearAttention` peine ? Nous testons un `SeqLM` à un seul bloc ($d = 64$, 4 têtes de dimension 16, échelles temporelles initiales de décroissance $[256, 2048]$) sur `d2l.associative_recall` avec 16 clés tirées parmi 128 et des valeurs tirées parmi 16, où 8 des 16 clés sont réassociées à une nouvelle valeur seulement 2 écritures après leur association initiale (`num_rebound=8, gap=2`). Maintenir un écart aussi court garantit que les deux associations ont presque le même âge, de sorte qu'une décroissance globale fondée sur l'âge ne peut pas aisément séparer la nouvelle valeur de l'ancienne sans oublier du même coup les clés écrites une seule fois. (Nous utilisons un seul bloc car un modèle additif à deux blocs peut approcher un pas delta en profondeur ; voir l'exercice :exref:`ex_dn-rebinding`.)

<!--en:5a3d9dae-->
En utilisant `recall_by_kind` pour séparer l'exactitude sur les clés réassociées (`rebound`) de celle sur les clés écrites une seule fois (`~rebound`), nous entraînons deux graines de `GatedLinearAttention` et de `GatedDeltaNet` sur la tâche de réassociation à 16 paires :

<!--en:f35b0ad3-->
L'ajout de la tête `W_beta` à 260 paramètres fait passer le rappel sur les clés réassociées d'environ $0.9$ (`gated linear attention`) à $0.96$ ou davantage (`Gated DeltaNet`), ramenant les clés réassociées à moins d'environ $2$ points de pourcentage des clés écrites une seule fois.

<!--en:7df486a6-->
### Suivi d'état

<!--en:74e16226-->
Toutes les expériences menées jusqu'ici demandaient à une mémoire d'enregistrer une information pour la restituer plus tard. Une exigence bien différente consiste à *suivre* un état que chaque jeton est susceptible de modifier : quel gobelet cache la bille après une suite d'échanges, si des guillemets sont ouverts ou, dans le cas le plus simple, si le nombre de uns lus jusque-là est pair ou impair. La parité ne requiert qu'un seul bit d'état : un 1 le bascule et un 0 le laisse intact. Rien n'a besoin d'être conservé longtemps, mais rien ne peut non plus être manqué, car un seul bit omis fausse toutes les réponses ultérieures.

<!--en:5c22d934-->
Un GRU résout cette tâche comme le ferait un programme. Ses portes voient l'état précédent $\mathbf{h}_{t-1}$, de sorte qu'un pas peut calculer « basculer si l'entrée vaut 1 ». Les récurrences linéaires de ce chapitre ont renoncé à cette dépendance au profit de l'entraînement parallèle : leurs décroissances et leurs écritures ne dépendent que de l'entrée (:numref:`sec_linear-recurrence`). Pour inverser un bit stocké, une telle récurrence doit multiplier une coordonnée de son état par un nombre strictement négatif ; or la décroissance $\mathbf{z}_t \in (0, 1)$ d'un minGRU peut contracter une coordonnée mais jamais en changer le signe. La règle delta subit la même restriction tant que son intensité d'écriture provient d'une sigmoïde, car la transition de l':eqref:`eq_dn-transition` possède alors une valeur propre $1 - \beta_t \in (0, 1)$ le long de la clé. Avec $\beta_t \in (0, 2)$, la valeur propre peut atteindre $-1$. Une couche qui écrit une valeur $\mathbf{v}$ avec $\beta_t = 2$ sous une clé fixe $\mathbf{k}$ à chaque 1, et n'écrit rien sur un 0, modifie sa lecture selon $\mathbf{S}_t\mathbf{k} = 2\mathbf{v} - \mathbf{S}_{t-1}\mathbf{k}$ à chaque 1. En partant d'une mémoire vide, la lecture alterne entre $2\mathbf{v}$ et $\mathbf{0}$, ce qui donne exactement la parité.

<!--en:1841b126-->
La construction existe donc, mais l'entraînement la découvre-t-il ? Nous entraînons un `d2l.SeqLM` de deux blocs et de largeur 64 – la profondeur employée par :citet:`Grazzi.Siems.Franke.ea.2025` pour cette tâche – sur des chaînes aléatoires de 64 bits afin de prédire, à chaque pas, la parité des bits lus jusque-là. Nous le testons ensuite sur des chaînes de 256 bits, ce qui distingue un modèle ayant appris la règle d'un modèle qui s'est contenté de mémoriser les longueurs vues à l'entraînement. Quatre mélangeurs s'affrontent : un GRU, un minGRU, `GatedDeltaNet` et `GatedDeltaNetReflect`, qui double la sigmoïde de l'intensité d'écriture tout en gardant le reste de la couche identique. Si le raisonnement ci-dessus est juste, le GRU et la couche à $\beta_t \in (0, 2)$ devraient répondre juste à chaque position, y compris au-delà de la longueur d'entraînement, tandis que le minGRU et la règle delta à sigmoïde devraient échouer et retomber au niveau du hasard de $0.5$ dès que les chaînes dépassent la longueur d'entraînement.

<!--en:504dc123-->
Nous entraînons deux exécutions de chaque mélangeur et rapportons l'exactitude sur les positions 1–64, longueurs vues à l'entraînement, ainsi que sur les positions 65–256 :

<!--en:89905f1c-->
Le GRU est exact à toutes les positions lors des deux exécutions, aux longueurs d'entraînement comme au-delà. Ce n'est le cas ni du minGRU ni de la règle delta à sigmoïde. Sur les 64 premières positions, ils se maintiennent au-dessus du hasard – légèrement au-dessus de $0.5$ pour le minGRU et vers $0.75$ à $0.8$ pour Gated DeltaNet –, mais aucun des deux n'a appris la règle : au-delà de la position 64, tous deux répondent à $0.50$, soit à pile ou face. Doubler l'intensité d'écriture change la donne : `GatedDeltaNetReflect` atteint $1.00$ aux longueurs d'entraînement et conserve cette exactitude jusqu'à 256 bits. C'est le résultat habituel et non une paire d'exécutions chanceuses : sur une cinquantaine d'exécutions supplémentaires, toutes sauf une ont généralisé de la sorte, et l'exception obtenait encore environ $0.9$ au-delà de la position 64. La linéarité n'est donc pas l'obstacle. Ce à quoi les récurrences linéaires ont renoncé, c'est une mise à jour qui dépend de l'état ; la capacité d'une mémoire matricielle à suivre malgré tout un état est tranchée par l'intervalle des valeurs propres de sa transition. Le minGRU ne dispose ni de valeur propre négative ni de porte voyant son état. Un second bloc ne fournit pas le signe manquant, et le modèle échoue.

<!--en:c4603589-->
La réflexion demeure toutefois délicate. Une sigmoïde doublée ne fait qu'approcher $\beta_t = 2$, si bien que chaque basculement contracte aussi légèrement le bit stocké, et une exécution qui reste en deçà de 2 perd en exactitude sur les longues chaînes (exercice :exref:`ex_dn-parity`). Un suivi d'état plus exigeant, tel que suivre plusieurs gobelets au fil de leurs échanges, nécessite plus d'une réflexion par jeton.

<!--en:31afd808-->
## La mémoire vue comme une régression

<!--en:e4d09b7e-->
Avec un pas de recul, chaque mémoire matricielle de ce chapitre, tout comme l'attention softmax, peut s'interpréter comme l'ajustement à la volée d'un prédicteur de régression reliant les clés $\mathbf{K}_t \in \mathbb{R}^{t \times d_k}$ aux valeurs $\mathbf{V}_t \in \mathbb{R}^{t \times d_v}$ au fil de la lecture de la séquence :cite:`Wang.Shi.Fox.2025`. Le minimiseur exact au sens des moindres carrés linéaires de $\sum_{s \le t} \|\mathbf{S}\mathbf{k}_s - \mathbf{v}_s\|^2$ s'écrit :

<!--en:4251c516-->
où $(\mathbf{K}_t^\top \mathbf{K}_t)^{-1}$ est remplacée par la pseudo-inverse lorsque $t < d_k$. Observons les deux facteurs de l':eqref:`eq_dn-least-squares` (:numref:`tab_dn-regression`) :

<!--en:7943d2dd-->
- **L'attention linéaire** ne conserve que le premier facteur, le moment croisé non normalisé $\mathbf{V}_t^\top \mathbf{K}_t = \sum_{s \le t} \mathbf{v}_s \mathbf{k}_s^\top$, en omettant l'inverse de Gram $(\mathbf{K}_t^\top \mathbf{K}_t)^{-1}$ qui décorrèle les clés chevauchantes.

<!--en:af53bcef-->
- **La règle delta** effectue à chaque jeton un pas en ligne de gradient stochastique en direction de l':eqref:`eq_dn-least-squares`, tandis que **Gated DeltaNet** ajoute une décroissance des poids ($a_t < 1$) avant chaque pas. Remplacer le pas de gradient explicite par le pas proximal implicite $\arg\min_{\mathbf{S}} \frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ fournit le pas normalisé $\beta_t / (1 + \beta_t\|\mathbf{k}_t\|^2)$ de Longhorn :cite:`Liu.Wang.Wu.ea.2024` (exercice :exref:`ex_dn-implicit`), tandis que propager explicitement $(\mathbf{K}_t^\top \mathbf{K}_t + \lambda\mathbf{I})^{-1}$ conduit aux moindres carrés récursifs (exercice :exref:`ex_dn-rls`).

<!--en:83f55fe6-->
- **L'attention softmax** effectue une régression à noyau *non paramétrique* de Nadaraya–Watson (:numref:`sec_attention-pooling`) au moment de la requête sur l'ensemble des paires stockées, évitant toute compression paramétrique au prix d'un cache KV en $O(t)$.

<!--en:ab92c337-->
L'ajustement exact peut également être tenu à jour une paire à la fois. Chaque paire modifie $\mathbf{K}_t^\top \mathbf{K}_t$ du terme de rang un $\mathbf{k}_t\mathbf{k}_t^\top$, de sorte que la formule de Sherman–Morrison (:numref:`subsec_mdl-block-matrices`) met à jour l'inverse sans nouvelle inversion matricielle. Il s'agit des moindres carrés récursifs : cette méthode transporte un second état de taille $d_k \times d_k$ à côté de la mémoire (exercice :exref:`ex_dn-rls`).

<!--en:c87f7ae0-->
:Les mémoires vues comme des régressions sur les paires lues jusque-là.

<!--en:99d76f8d-->
| Mémoire | Ce qu'elle ajuste | Comment | État |

<!--en:e898c6e8-->
| Attention softmax | moyenne pondérée par noyau de toutes les valeurs | au moment de la requête | toutes les paires |

<!--en:496a3722-->
| Attention linéaire | $\mathbf{V}^\top\mathbf{K}$, moindres carrés sans correction des clés | une addition par paire | $d_v \times d_k$ |

<!--en:bb77d212-->
| Gated linear attention | idem, pondéré vers les paires récentes | une addition par paire | $d_v \times d_k$ |

<!--en:1e980258-->
| Règle delta | moindres carrés, de façon approchée | un pas de gradient par paire | $d_v \times d_k$ |

<!--en:c5cb210f-->
| Gated DeltaNet | moindres carrés avec décroissance des poids, de façon approchée | un pas de gradient par paire | $d_v \times d_k$ |

<!--en:de31b8ab-->
Dans toutes ces architectures, l'apprentissage opère à deux échelles de temps : les *poids rapides* de l'état $\mathbf{S}_t$ ajustent les associations clé–valeur du contexte courant lors de la passe avant, tandis que les *poids lents* du réseau ($\mathbf{W}_{qkv}, \mathbf{W}_a, \mathbf{W}_\beta, \ldots$) sont entraînés sur l'ensemble des séquences par rétropropagation afin de produire des clés, des valeurs, des requêtes et des tailles de pas qui rendent cet ajustement en ligne efficace. Même avec une règle d'écriture optimale, une matrice $d_v \times d_k$ possède cependant un rang fini et une capacité finie en bits ; la :numref:`sec_hybrids` mesure cette limite stricte et montre comment l'entrelacement d'une petite fraction de couches d'attention complète permet de la lever.

<!--en:30ac03ff-->
## Résumé

<!--en:644547ce-->
Comme les mémoires matricielles additives superposent chaque écriture effectuée sous une même clé, interroger une clé réassociée renvoie la somme de ses anciennes et nouvelles valeurs. La règle delta lit la prédiction courante $\mathbf{S}_{t-1}\mathbf{k}_t$ avant d'écrire et n'ajoute que la correction d'erreur $\beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$, soit un pas en ligne de descente de gradient sur $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ dont la transition $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ contracte sélectivement la mémoire selon $\mathbf{k}_t$. Si l'effacement ciblé surpasse les écritures additives dès que les clés sont réassociées ou corrélées, un effacement agressif ($\beta_t = 1$) peut éroder les premiers signaux lorsque de nombreuses clés aléatoires se chevauchent. `GatedDeltaNet` associe une intensité d'écriture dépendante de l'entrée $\beta_t$ à une décroissance scalaire par tête $a_t$ et évalue la récurrence par blocs parallèles grâce à une résolution triangulaire inférieure (`delta_rule_writes`) suivie d'un balayage au niveau des blocs (`chunked_delta_rule`), retrouvant de manière fiable les clés réassociées en rappel associatif.

<!--en:2294243a-->
## Exercices

<!--en:abdd1c3b-->
1. **L'ordre n'a pas d'importance.** Montrez que la mémoire additive après une suite d'écritures ne dépend pas de l'ordre de ces écritures. Déduisez-en qu'aucune règle de lecture, aussi ingénieuse soit-elle, ne peut retrouver la dernière de $R$ valeurs écrites sous une même clé à partir de la seule mémoire additive, et calculez le rappel qu'atteint la meilleure règle lorsque les $R$ valeurs sont distinctes. Comment évolue le rappel mesuré après huit écritures lorsque le dictionnaire passe de 32 à 1024 valeurs, et pourquoi ?
   :exlabel:`ex_dn-order`

<!--en:00fc44cb-->
1. [code] **La décroissance au lieu de la correction.** Dotez l'écriture additive de `overwrite_recall` d'une décroissance constante, $\mathbf{S} \leftarrow a\mathbf{S} +
   \mathbf{v}\mathbf{k}^\top$.
    1. Pour $R = 2, 4, 8$, déterminez la plus grande décroissance $a$ pour laquelle la dernière valeur est rappelée au moins 95 % du temps. Pourquoi la réponse dépend-elle du nombre d'écritures séparant deux écritures d'une même clé, et pourquoi une décroissance plus faible ne nuit-elle jamais dans ce test ?
    1. Remplacez maintenant les clés orthonormées par 16 clés unitaires aléatoires en largeur 64. Réécrivez 8 d'entre elles $R$ fois comme précédemment, écrivez les 8 autres une seule fois au début, et mesurez le rappel des deux types de clés à la fin. Quelle règle d'écriture convient aux deux types de clés ?
   :exlabel:`ex_dn-decay`

<!--en:e3c84f91-->
1. **Le pas implicite.** Montrez que le minimiseur de $\tfrac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 +
   \tfrac{\beta}{2}\|\mathbf{S}\mathbf{k} - \mathbf{v}\|^2$ est $\mathbf{S}_{t-1} - \frac{\beta}{1 + \beta\|\mathbf{k}\|^2}
   (\mathbf{S}_{t-1}\mathbf{k} - \mathbf{v})\mathbf{k}^\top$. (Indication : annulez le gradient et multipliez le résultat par $\mathbf{k}$ afin de déterminer d'abord $\mathbf{S}\mathbf{k}$.) Donnez les valeurs propres de sa transition et montrez que ce pas ne rappelle exactement la nouvelle paire qu'à la limite $\beta \to \infty$.
   :exlabel:`ex_dn-implicit`

<!--en:8eea3d19-->
1. [code] **Moindres carrés récursifs.** Un ajustement par moindres carrés régularisés, qui tend vers l':eqref:`eq_dn-least-squares` lorsque $\lambda \to 0$, peut être mis à jour une paire à la fois si la mémoire conserve également $\mathbf{P}_t =
   (\mathbf{K}_t^\top \mathbf{K}_t + \lambda\mathbf{I})^{-1}$.
    1. Utilisez la formule de Sherman–Morrison de la :numref:`subsec_mdl-block-matrices` pour établir les mises à jour de $\mathbf{P}_t$ et de $\mathbf{S}_t$ après l'arrivée d'une nouvelle paire, et montrez que la mise à jour de $\mathbf{S}_t$ est une règle delta qui écrit le long de $\mathbf{P}_t\mathbf{k}_t$ au lieu de $\mathbf{k}_t$. Combien de nombres l'état contient-il désormais, contre $d_v d_k$ pour la règle delta ?
    1. Implémentez cette méthode et comparez-la à la règle delta sur le test d'écrasement. Pourquoi les moindres carrés récursifs, qui réalisent pourtant le meilleur ajustement global de toutes les paires, rappellent-ils mal la dernière valeur ? Comment y remédier ?
   :exlabel:`ex_dn-rls`

<!--en:78302446-->
1. [code] **Parité.** ● L'intensité d'écriture de `GatedDeltaNet` étant une sigmoïde, la valeur propre $1 - \beta_t$ de sa transition le long de la clé appartient à $(0, 1)$. En remplaçant $\sigma(\cdot)$ par $2\sigma(\cdot)$, elle appartient à $(-1, 1)$.
    1. Même dans ce cas, une couche entraînée ne peut qu'approcher $\beta_t = 2$. Dans la construction de parité de la :numref:`subsec_dn-state-tracking`, posez $\beta = 2 - \epsilon$ sur chaque jeton compté, et montrez qu'après $n$ jetons comptés la lecture vaut $\big(1 - (\epsilon - 1)^n\big)\mathbf{v}$. À quelle vitesse l'écart entre les lectures après un nombre impair et après un nombre pair d'occurrences décroît-il ? Pour $\epsilon = 0.01$, au bout de combien de jetons comptés cet écart passe-t-il sous 1 % de $\|\mathbf{v}\|$, et qu'est-ce que cela implique pour une lecture en précision finie ?
    1. La :numref:`subsec_dn-state-tracking` a testé ses modèles à quatre fois la longueur d'entraînement. Réentraînez `Gated DeltaNet, 2σ` et testez-le sur des chaînes de 1024 et de 4096 bits. À quelle longueur l'exactitude commence-t-elle à chuter, et cette longueur est-elle cohérente avec votre réponse à la première question ?
   :exlabel:`ex_dn-parity`

<!--en:23506d47-->
1. [code] **Autres voies vers la réassociation.** L'expérience de réassociation avait figé trois choix afin que seule la règle d'écriture puisse corriger une valeur. Relâchez-les un par un et expliquez chaque résultat.
    1. Désactivez la décroissance de l'attention linéaire à portes en redéfinissant sa méthode `decays` (qui renvoie $\log a_t$) pour qu'elle renvoie des zéros de même forme, de sorte que tous les $a_t = 1$, puis réentraînez le modèle. Comment évolue son rappel sur les clés réécrites et sur les clés écrites une seule fois ?
    1. Rétablissez la décroissance et laissez chaque réécriture survenir à n'importe quelle position ultérieure (`gap=None` dans `task`). L'écart entre les deux couches diminue-t-il ? Expliquez ce comportement à partir de l'âge respectif des deux valeurs.
    1. Entraînez les deux couches avec deux blocs au lieu d'un seul. Comment deux couches additives peuvent-elles s'associer pour corriger une valeur ?
   :exlabel:`ex_dn-rebinding`

<!--en:e74aae10-->
[Discussions](https://d2l.discourse.group/t/36784)

<!--en:6f6e76f7-->
La règle delta et Gated DeltaNet<br>**correction d'erreur lire-avant-d'écrire · géométrie de projection de Householder · résolution triangulaire WY par blocs · la mémoire comme régression en ligne**

<!--en:149202ac-->
::: {.slide title="Pourquoi les mémoires matricielles additives échouent sur les clés réassociées"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:6ba14efa-->
Les programmes et les récits mettent constamment à jour leur état (`rate = 0.05` $\to$ `rate = 0.07`, ou un personnage voyageant de Paris à Rome). Lorsqu'une clé unitaire $\mathbf{k}$ est écrite $R$ fois avec les valeurs $\mathbf{v}^{(1)}, \ldots, \mathbf{v}^{(R)}$, une mémoire additive renvoie leur superposition non pondérée :

<!--en:cb551021-->
Test de $8$ clés mutuellement orthonormées dans $\mathbb{R}^{64}$ (interférence nulle entre clés) écrites chacune $R \in \{1, 2, 4, 8\}$ fois :

<!--en:aa850fde-->
Même avec $8\times$ plus de dimensions que de clés, le rappel additif de la dernière valeur s'effondre à un tirage à pile ou face ($0.51$) dès $R = 2$ et à $0.21$ pour $R = 8$. Une décroissance globale $a_t < 1$ n'estompe les anciennes valeurs qu'en faisant vieillir indistinctement *toutes* les clés.

<!--en:046c7199-->
::: {.slide title="La règle delta : un pas de gradient en ligne sur la perte de rappel"}

<!--en:f42cfda6-->
[Lire avant d'écrire]{.kicker}

<!--en:6c14dae3-->
- **Lire avant d'écrire :** lit d'abord la prédiction $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$, puis écrit le résidu d'erreur pondéré $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$.

<!--en:6002e646-->
- **Remplacement exact à $\beta_t = 1$ :** pour $\|\mathbf{k}_t\| = 1$, on obtient $\mathbf{S}_t \mathbf{k}_t = \mathbf{v}_t$ en un seul pas.

<!--en:e1d289da-->
::: {.slide title="Géométrie de projection de la matrice de transition delta"}

<!--en:7e4ea30e-->
[Effacement directionnel]{.kicker}

<!--en:30cb410d-->
Factoriser $\mathbf{S}_{t-1}$ dans la mise à jour delta fait apparaître la matrice de transition d'état multipliée à droite :

<!--en:12dd69bc-->
Pour une clé unitaire $\|\mathbf{k}_t\| = 1$, $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ admet la valeur propre **$1$** sur le sous-espace $\mathbf{k}_t^\perp$ de dimension $(d_k - 1)$ et la valeur propre **$1 - \beta_t$** le long de $\mathbf{k}_t$ :

<!--en:1e237e32-->
- **$\beta_t = 0$ :** identité $\mathbf{I}$ (mémoire inchangée).

<!--en:c73bdf92-->
- **$\beta_t \in (0, 1)$ :** contraction partielle selon $\mathbf{k}_t$.

<!--en:c91fd284-->
- **$\beta_t = 1$ :** projection orthogonale $\mathbf{I} - \mathbf{k}_t\mathbf{k}_t^\top$ (efface complètement $\mathbf{k}_t$ avant d'écrire $\mathbf{v}_t \mathbf{k}_t^\top$).

<!--en:37a8eb53-->
- **$\beta_t = 2$ :** réflexion de Householder $\mathbf{I} - 2\mathbf{k}_t\mathbf{k}_t^\top$ (valeur propre $-1$, inversant le signe selon $\mathbf{k}_t$).

<!--en:c8f2b5b0-->
::: {.slide title="Stabilité des clés unitaires et réflexions de parité de Householder"}

<!--en:add1fec0-->
[Propriétés spectrales]{.kicker}

<!--en:560229c2-->
- **Normalisation $\ell_2$ obligatoire des clés :** selon $\mathbf{k}_t$, la valeur propre $\lambda_{\mathbf{k}} = 1 - \beta_t\|\mathbf{k}_t\|^2$ ne demeure dans $[-1, 1]$ pour $\beta_t \in [0, 2]$ que lorsque $\|\mathbf{k}_t\| = 1$.

<!--en:c175820e-->
- **Les valeurs propres négatives débloquent la parité :** des décroissances strictement positives $a_t > 0$ ne peuvent pas compter modulo $2$ ; à $\beta_t = 2$, la réflexion de Householder ($\lambda_{\mathbf{k}} = -1$) fait basculer la lecture $\mathbf{0} \leftrightarrow 2\mathbf{v}$.

<!--en:37abad06-->
::: {.slide title="Le coût caché de la correction : l'érosion du signal"}

<!--en:c035ecef-->
[Clés aléatoires encombrées]{.kicker}

<!--en:047642b0-->
- **Contraction collatérale :** chaque clé unitaire aléatoire ultérieure $\mathbf{k}_s$ présente un recouvrement quadratique espéré de $1/d_k$ avec $\mathbf{k}_i$, contractant $\mathbf{v}_i$ d'un facteur $1 - 1/d_k$ par pas.

<!--en:3068966a-->
- **Décroissance par encombrement :** après $m = 2d_k$ écritures aléatoires avec $\beta = 1$, les premiers signaux s'érodent jusqu'à $e^{-2} \approx 13.5\%$.

<!--en:d926a87d-->
::: {.slide title="Évaluer quatre règles d'écriture dans trois régimes" layout="code"}

<!--en:b8ef1134-->
[Additif contre delta contre moindres carrés]{.kicker}

<!--en:c4fb8137-->
Comparaison de `additive`, `delta, β = 1`, `delta, β = 0.5` et `least squares` hors ligne ($\mathbf{S}^\star = \mathbf{V}^\top \mathbf{K}(\mathbf{K}^\top \mathbf{K})^+$, ajustant toutes les paires simultanément) en largeur $d = 64$ :

<!--en:f14e0e5a-->
::: {.slide title="Quand l'effacement ciblé aide, et pourquoi βt doit être appris"}

<!--en:2cc16424-->
[Interprétation du tableau des règles d'écriture]{.kicker}

<!--en:ab32d595-->
Le banc d'essai met en évidence trois régimes distincts qui justifient l'apprentissage d'une porte $\beta_t \in (0, 1)$ dépendante de l'entrée :

<!--en:ff529376-->
1. **Réassociation de clés (`8 orthonormal keys, 4 writes`) :** `delta` ($\beta = 1$ ou $0.5$) atteint un **rappel de $1.00$** sur la dernière valeur, tandis que `additive` et `least squares` non pondéré moyennent les $4$ valeurs associées à chaque clé ($0.28$).

<!--en:de46967a-->
2. **Clés corrélées (`64 keys, ρ = 0.5`) :** `additive` empile chaque valeur sur la direction partagée des clés (erreur $5.82$, rappel $0.54$), alors que `delta` soustrait la prédiction dans cette direction partagée avant d'écrire (rappel **$0.89$** à $\beta = 0.5$).

<!--en:ba406d64-->
3. **Clés indépendantes encombrées (`128 keys`, `256 keys`) :** à $n = 128$, `delta, β = 1` affiche une erreur quadratique *plus faible* que `additive` ($1.06$ contre $1.99$) mais un rappel *moins bon* ($0.53$ contre $0.96$), car contracter les anciennes lectures vers $\mathbf{0}$ plafonne l'erreur quadratique près de $\|\mathbf{0} - \mathbf{v}_j\|^2 = 1$ tout en érodant les premiers signaux. Réduire le pas de moitié à $\beta = 0.5$ rétablit un **rappel de $0.82$** pour une **erreur quadratique de $0.67$**.

<!--en:2141b3e2-->
::: {.slide title="Gated DeltaNet : décroissance globale et écrasement ciblé"}

<!--en:3792beea-->
[La récurrence Gated DeltaNet]{.kicker}

<!--en:954507c4-->
- **Trois modes de fonctionnement (Yang et al., 2024) :**
  1. **Purge globale ($a_t \to 0$) :** efface toute la matrice aux changements de sujet.
  2. **Mise à jour ciblée d'une clé ($a_t \approx 1, \beta_t \to 1$) :** écrase $\mathbf{k}_t$ tout en préservant $\mathbf{k}_t^\perp$.
  3. **Accumulation douce ($a_t \approx 1, \beta_t \approx 0.2$) :** écriture associative à faible érosion.

<!--en:fdc094b9-->
::: {.slide title="Évaluation par blocs via résolution triangulaire inférieure (forme WY)"}

<!--en:39be9e78-->
[Système triangulaire intra-bloc]{.kicker}

<!--en:5ced0d7e-->
- **Représentation WY :** réécrit la récurrence delta sous la forme $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{u}_t \mathbf{k}_t^\top$ avec des valeurs corrigées $\mathbf{u}_t$.

<!--en:55dac04e-->
- **Résolution triangulaire $m \times m$ parallèle :** résout $\mathbf{M}\mathbf{W} = \boldsymbol{\beta} \odot \mathbf{V}$ et $\mathbf{M}\mathbf{Z} = (\boldsymbol{\beta} \odot \boldsymbol{\gamma}) \odot \mathbf{K}$ en parallèle sur tous les blocs pour obtenir $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$.

<!--en:fbc50197-->
::: {.slide title="Balayage matriciel inter-blocs et vérification numérique"}

<!--en:eceb3ce9-->
[Vérification de l'algorithme par blocs]{.kicker}

<!--en:b8891f38-->
Substituer $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ dans l'état de fin de bloc produit une récurrence matricielle affine sur les $T/m$ blocs :

<!--en:7941f9e5-->
- **Complexité équilibrée :** composer $\mathbf{A}^{(c)}$ sur $T/m$ blocs coûte $(T/m)d_k^3$ FLOP, égalant les produits matriciels intra-bloc en $O(T d_k^2)$ dès que la taille de bloc vérifie $m \approx d_k$.

<!--en:a0132ae6-->
::: {.slide title="Implémenter GatedDeltaNet comme sous-classe directe de GLA"}

<!--en:597bc086-->
[Conception orientée objet épurée]{.kicker}

<!--en:9c8d1db4-->
Comme `GatedLinearAttention` (§{sec_matrix-state}) a isolé sa récurrence d'état dans `memory(X, Q, K, V, log_a)`, `GatedDeltaNet` n'ajoute qu'une seule projection linéaire `W_beta` ($d \to h$) et redéfinit `memory` :

<!--en:c98a55d1-->
Tous les autres composants (convolution causale de largeur 4, requêtes et clés normalisées en $\ell_2$, initialisation log-uniforme des décroissances par tête, RMSNorm par tête et porte de sortie SiLU) sont hérités tels quels.

<!--en:383f1923-->
::: {.slide title="Expérience de réassociation de clés : écrasements à court intervalle"}

<!--en:edf40355-->
[Résultats du banc d'essai de réassociation]{.kicker}

<!--en:c17b2812-->
Comparaison d'un modèle `GatedLinearAttention` à 1 bloc et d'un modèle `GatedDeltaNet` à 1 bloc ($d = 64$, $4$ têtes de $16 \times 16$) sur le rappel associatif à $16$ paires, où $8$ des $16$ clés sont réassociées à une nouvelle valeur seulement **`gap=2` écritures après leur association initiale** :

<!--en:81718780-->
- **Pourquoi `gap=2` isole la règle delta :** lorsqu'une clé est écrasée seulement $2$ paires après sa première écriture, les deux associations ont presque le même âge ; la décroissance globale $a_t$ ne peut donc pas estomper l'ancienne valeur sans effacer aussi les clés écrites une seule fois auparavant.

<!--en:f18a6bdc-->
- **Écrasement fiable :** l'ajout de la projection `W_beta` à $260$ paramètres porte l'exactitude sur les clés réassociées à **$0.96$ ou plus** selon les exécutions, devant `GatedLinearAttention` (environ $0.9$) et à environ $2$ points de l'exactitude en écriture unique.

<!--en:667d2e70-->
::: {.slide title="Pourquoi tester 1 bloc : la profondeur approche un pas delta"}

<!--en:ed9152e6-->
[Interaction multicouche]{.kicker}

<!--en:20632a06-->
- **Deux couches additives émulent un pas delta :** le bloc 1 (`GLA`) peut interroger $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}^{(1)}\mathbf{k}_t$ dans le flux résiduel afin que le bloc 2 (`GLA`) écrive $(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$.

<!--en:4cb86c2b-->
- **Pourquoi le delta intra-couche l'emporte :** `GatedDeltaNet` effectue la lecture avant écriture à l'intérieur de *chaque couche* pour un nombre arbitraire $R$ de réassociations, libérant les couches profondes pour le raisonnement.

<!--en:ac5f68bf-->
::: {.slide title="Le pas delta proximal implicite (Longhorn)"}

<!--en:63b3626e-->
[Stabilité inconditionnelle sans normalisation des clés]{.kicker}

<!--en:a7ae83c3-->
- **Objectif proximal implicite (Liu et al., 2024) :** minimise $\frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|_F^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ au *nouvel* état $\mathbf{S}_t$.

<!--en:6d44d6ad-->
- **Stabilité inconditionnelle :** valeur propre directionnelle $\frac{1}{1 + \beta_t\|\mathbf{k}_t\|^2} \in (0, 1)$ quels que soient $\|\mathbf{k}_t\|$ et $\beta_t > 0$.

<!--en:56b68b56-->
::: {.slide title="Unifier les mélangeurs de séquences comme solveurs de régression en ligne"}

<!--en:f8ac5a25-->
[Vue par régression au moment du test]{.kicker}

<!--en:a7c172a4-->
- **Poids rapides ($\mathbf{S}_t$) :** résolvent en contexte une régression linéaire $\mathbf{S}_t \mathbf{k}_s \approx \mathbf{v}_s$ sur les jetons $1\ldots t$ durant la passe avant.

<!--en:b0062406-->
- **Poids lents ($\theta$) :** entraînés par AdamW en boucle externe pour façonner $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t, a_t, \beta_t)$.

<!--en:337a5401-->
::: {.slide title="Taxonomie des mémoires séquentielles vues comme algorithmes de régression"}

<!--en:de5cfb1c-->
[Tableau des régressions]{.kicker}

<!--en:c760839b-->
| Mémoire séquentielle | Objectif / estimateur de régression en contexte | Mise à jour en ligne par paire $(\mathbf{k}_t, \mathbf{v}_t)$ de jeton | État conservé |

<!--en:f2a5d482-->
| **Attention linéaire** | Moment croisé non normalisé $\mathbf{V}_t^\top \mathbf{K}_t$ (omet $(\mathbf{K}_t^\top\mathbf{K}_t)^{-1}$) | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:b7ec41c0-->
| **Gated Linear Attention** | Moment croisé à pondération exponentielle | $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:0881a85e-->
| **DeltaNet** | SGD en ligne sur $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ | $\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:df73f627-->
| **Gated DeltaNet** | SGD en ligne avec décroissance $a_t \in (0, 1)$ | $\mathbf{S}_t = a_t\mathbf{S}_{t-1}(\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t\mathbf{v}_t\mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:392b9550-->
| **Longhorn (pas implicite)** | Pas proximal $\min_{\mathbf{S}} \frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ | Règle delta à pas normalisé $\frac{\beta_t}{1 + \beta_t\|\mathbf{k}_t\|^2}$ | $d_v \times d_k$ |

<!--en:5b253289-->
| **Moindres carrés récursifs** | Régression ridge exacte $\mathbf{V}_t^\top\mathbf{K}_t(\mathbf{K}_t^\top\mathbf{K}_t + \lambda\mathbf{I})^{-1}$ | Mise à jour de Sherman–Morrison selon $\mathbf{P}_t\mathbf{k}_t$ | $d_v d_k + d_k^2$ |

<!--en:e3054842-->
| **Attention softmax** | Régression à noyau non paramétrique de Nadaraya–Watson | Ajoute $(\mathbf{k}_t, \mathbf{v}_t)$ au cache ; évalue à la requête | $t \times (d_k + d_v)$ |

<!--en:d9a85aa2-->
::: {.slide title="Vérification des acquis : transitions delta et résolutions par blocs"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:b1fef131-->
Vérifier la maîtrise de la règle delta à l'aide de ces trois questions :

<!--en:88f4dcb5-->
1. Soit $\mathbf{S}_{t-1}\mathbf{k}_t = \hat{\mathbf{v}}_t$. Si l'on applique la règle delta avec une clé unitaire $\|\mathbf{k}_t\| = 1$ et une intensité d'écriture $\beta_t = 0.5$, que renvoie une lecture immédiate $\mathbf{S}_t \mathbf{k}_t$, et qu'advient-il de $\mathbf{S}_t \mathbf{q}$ pour toute requête $\mathbf{q} \perp \mathbf{k}_t$ ?

<!--en:a8e0db03-->
2. Pourquoi la mise à jour proximale implicite (Longhorn) remplace-t-elle $\beta_t$ par $\tilde{\beta}_t = \beta_t / (1 + \beta_t\|\mathbf{k}_t\|^2)$, et pourquoi un pas implicite ne peut-il pas calculer la parité exacte ?

<!--en:7e6824e2-->
3. Dans `chunked_delta_rule`, pourquoi la matrice du système intra-bloc $\mathbf{M} = \mathbf{I} + \textrm{diag}(\boldsymbol{\beta})\,\textrm{tril}_{-1}(\mathbf{L} \odot \mathbf{K}\mathbf{K}^\top)$ est-elle triangulaire inférieure à diagonale unité ?

<!--en:557b98b6-->
**Réponses :**

<!--en:cf367c97-->
1. $\mathbf{S}_t \mathbf{k}_t = (1 - 0.5)\hat{\mathbf{v}}_t + 0.5\mathbf{v}_t = \mathbf{\tfrac{1}{2}(\hat{\mathbf{v}}_t + \mathbf{v}_t)}$ (moyenne à mi-chemin) ; pour $\mathbf{q} \perp \mathbf{k}_t$, $\mathbf{k}_t^\top \mathbf{q} = 0$, d'où $\mathbf{S}_t \mathbf{q} = \mathbf{\mathbf{S}_{t-1}\mathbf{q}}$ (**strictement inchangé**).

<!--en:4117543a-->
2. Résoudre $\mathbf{S} - \mathbf{S}_{t-1} + \beta_t(\mathbf{S}\mathbf{k}_t - \mathbf{v}_t)\mathbf{k}_t^\top = \mathbf{0}$ utilise la prédiction *après mise à jour* $\mathbf{S}\mathbf{k}_t$, donnant la valeur propre directionnelle $1 - \tilde{\beta}_t\|\mathbf{k}_t\|^2 = \frac{1}{1 + \beta_t\|\mathbf{k}_t\|^2} \in (0, 1)$ pour tout $\beta_t > 0$, ce qui évite tout dépassement sans normaliser les clés mais exclut les valeurs propres négatives ($\lambda = -1$) nécessaires aux réflexions de parité.

<!--en:a5193fad-->
3. Parce que la causalité garantit que la valeur corrigée $\mathbf{u}_t$ au pas $t$ ne dépend que des écritures antérieures $s < t$ au sein du bloc ($\textrm{tril}_{-1}$ a des zéros sur et au-dessus de la diagonale, de sorte que $\mathbf{M}$ porte des $1$ sur sa diagonale).

<!--en:8c964813-->
::: {.slide title="Résumé : la règle delta et Gated DeltaNet"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:ed4ad812-->
| Concept / composant | Forme mathématique | Capacité clé et compromis |

<!--en:dc754dcf-->
| **La règle delta** | $\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ | Pas de gradient en ligne sur $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ ; lit avant d'écrire |

<!--en:41170557-->
| **Géométrie de transition** | $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ ($\|\mathbf{k}_t\| = 1$) | Valeur propre $1$ sur $\mathbf{k}_t^\perp$, $1 - \beta_t$ selon $\mathbf{k}_t$ (projection à $\beta=1$, réflexion à $\beta=2$) |

<!--en:7ec0b203-->
| **Coût d'érosion du signal** | $(1 - 1/d_k)^m \approx e^{-m/d_k}$ après $m$ écritures aléatoires | Un $\beta_t = 1$ agressif érode les anciennes clés chevauchantes ; apprendre $\beta_t \in (0, 1)$ équilibre les deux |

<!--en:7b244eb5-->
| **Gated DeltaNet** | $\mathbf{S}_t = a_t\mathbf{S}_{t-1}(\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t\mathbf{v}_t\mathbf{k}_t^\top$ | Combine décroissance globale par tête $a_t$ et écrasement ciblé $\beta_t$ ($0.96+$ en réassociation) |

<!--en:7bb2223d-->
| **Algorithme WY par blocs** | Résolution triangulaire $\mathbf{M}\mathbf{W}, \mathbf{M}\mathbf{Z}$ + balayage inter-blocs | Évalue les transitions $d_k \times d_k$ en $O(T d_k^2)$ via des produits matriciels parallèles sur Tensor Cores |
