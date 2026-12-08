<!--en:59c23e2b-->
# Multi-GPU à partir des premiers principes

<!--en:05736597-->
Tous nos entraînements jusqu'ici n'ont utilisé qu'un seul GPU, bien que notre station de travail en compte quatre. La manière la plus simple d'exploiter l'ensemble des $k$ GPU est le *parallélisme de données* : confier à chaque GPU une réplique complète du modèle ainsi qu'une fraction $1/k$ de chaque mini-lot, additionner les gradients obtenus entre les GPU au moyen d'un *all-reduce*, puis appliquer exactement la même mise à jour des paramètres sur chaque carte.

<!--en:a71dde4f-->
Sur notre station de travail, les communications inter-GPU empruntent le bus PCIe 4.0 en transitant par la DRAM de l'hôte (:numref:`subsec_hw-interconnects`), ce qui plafonne chaque liaison à un débit nominal de 32 Go/s – environ $30\times$ moins vite que la mémoire embarquée de 1 To/s d'une carte. Un second GPU ne peut raccourcir un pas que si le calcul qu'il prend en charge dure plus longtemps que l'échange des gradients (et le surcoût d'émission côté hôte) qu'il introduit. Dans cette section, nous construisons le parallélisme de données à la main, établissons l'algorithme de *all-reduce en anneau* employé par les bibliothèques de communications collectives et formulons un modèle de coût qui prédit la durée d'un pas multi-GPU à partir de constantes mesurées séparément. Nous mettons ce modèle à l'épreuve avec LeNet sur Fashion-MNIST, dont les pas très brefs exposent crûment les coûts fixes de l'hôte et des communications.

<!--en:6f57d25f-->
En PyTorch, nous activons également les multiplications matricielles en tf32 et le réglage automatique des convolutions cuDNN afin que les noyaux à formes fixes tournent à leur vitesse de régime permanent :

<!--en:6bd38a5b-->
## Trois façons de découper

<!--en:abd15161-->
Un modèle et son mini-lot peuvent être répartis entre plusieurs périphériques de trois manières fondamentales (:numref:`fig_splitting`) :

<!--en:80373bdc-->
* **Le parallélisme de données** réplique le modèle sur chaque périphérique, découpe le mini-lot entre les périphériques et additionne les gradients une fois par pas. Il s'applique à tout modèle qui tient sur un seul GPU, même si chaque périphérique conserve la totalité des $16N$ octets de l'état d'entraînement d'Adam en fp32 (:numref:`sec_memory_precision`).

<!--en:b0c529d2-->
* **Le parallélisme de pipeline** répartit l'empilement des couches entre les périphériques, en transmettant les activations vers l'avant et les gradients vers l'arrière aux frontières entre étages (exercice :exref:`ex_mg-pipeline`).

<!--en:81c691df-->
* **Le parallélisme de tenseurs** découpe les matrices de poids individuelles entre les périphériques (à l'image d'AlexNet réparti sur deux GPU de 3 Go en 2012 :cite:`Krizhevsky.Sutskever.Hinton.2012`), ce qui impose plusieurs communications par couche (exercice :exref:`ex_mgp-tensor` de la :numref:`sec_sharding`).

<!--en:10cc3507-->
![Trois façons de répartir un modèle sur deux périphériques, les cellules de chaque périphérique étant représentées dans leur propre couleur : répliquer le modèle et découper le lot (parallélisme de données) ; découper l'empilement des couches (parallélisme de pipeline) ; découper la largeur de chaque couche (parallélisme de tenseurs).](../img/mdl-perf-splitting.svg)

<!--en:5b69a774-->
## Le parallélisme de données à la main

<!--en:3dd20e5e-->
Un pas de parallélisme de données sur $k$ périphériques comporte quatre étapes (:numref:`fig_data_parallel`) : découper le mini-lot en $k$ fragments égaux ; calculer le gradient de chaque fragment sur son propre périphérique ; additionner les $k$ gradients via un all-reduce afin que chaque périphérique dispose de la somme ; enfin, appliquer une mise à jour identique des paramètres sur chaque périphérique. Comme toutes les répliques partent de paramètres identiques et appliquent des mises à jour identiques, elles demeurent synchronisées sans jamais avoir à recopier les poids.

<!--en:e294a3f3-->
![Un pas de parallélisme de données sur deux GPU. Découper le mini-lot, exécuter une passe avant et une passe arrière identiques sur chaque réplique, additionner les gradients au moyen d'un all-reduce, puis appliquer partout la même mise à jour.](../img/mdl-perf-data-parallel.svg)

<!--en:be48cf4e-->
### Le modèle et les données

<!--en:4cdae828-->
Nous écrivons LeNet (:numref:`sec_lenet`, avec activations ReLU et initialisation de He) sous la forme d'une fonction prenant une liste explicite de tenseurs de paramètres afin de rendre visible chaque copie entre périphériques. Ses 61 706 paramètres fp32 occupent 247 Ko, et les 60 000 images d'entraînement de Fashion-MNIST occupent 188 Mo – un volume assez modeste pour conserver une copie complète du jeu de données sur chaque GPU, de sorte que le chargement depuis l'hôte n'interfère jamais avec nos mesures.

<!--en:707c5cc7-->
Nous vérifions qu'au moins deux GPU sont disponibles, répliquons la partition d'entraînement de Fashion-MNIST sur les deux périphériques (`train_data`) et tirons une initialisation unique partagée des paramètres `base` pour toutes les expériences qui suivent :

<!--en:284f4fee-->
En JAX, les tableaux multi-périphériques sont placés sur un *maillage* (mesh) nommé de périphériques au moyen de `NamedSharding` et `PartitionSpec` (`P('data')` *partitionne* (shards) le premier axe le long de l'axe `'data'` du maillage ; `P()` réplique le tableau complet sur chaque périphérique).

<!--en:24c16821-->
### Diffusion et all-reduce

<!--en:56eaa878-->
La *diffusion* (broadcast) copie une seule fois les paramètres initiaux vers chaque périphérique ; l'opération *all-reduce* additionne un tenseur par périphérique et dépose le total sur chacun d'eux.

<!--en:e8dd4a50-->
Nous écrivons un all-reduce simple *en étoile* (le périphérique 0 rassemble et additionne tous les tenseurs, puis renvoie la somme aux autres).

<!--en:ed1ea4a6-->
Nous utilisons `jax.shard_map` associé à `jax.lax.psum` (qui délègue l'opération à NCCL).

<!--en:7b090196-->
Nous pouvons tester `allreduce` en plaçant `[1.0, 1.0]` sur le périphérique 0 et `[2.0, 2.0]` sur le périphérique 1, puis en vérifiant que les deux périphériques reçoivent bien la somme élément par élément `[3.0, 3.0]` :

<!--en:e6ff71be-->
### Le pas parallèle sur les données

<!--en:b61d3f92-->
Avec $k$ fragments de taille égale, la moyenne des $k$ gradients de la perte moyenne par fragment est exactement égale au gradient sur le mini-lot complet (exercice :exref:`ex_mg-normalization`). Comme chaque appel à all-reduce paie une latence fixe quelle que soit la taille du message, nous concaténons les 10 tenseurs de gradients de LeNet en un unique vecteur plat et n'effectuons qu'un seul all-reduce par pas. Passer `communicate=False` omet le all-reduce afin de pouvoir chronométrer le pur calcul sur les périphériques.

<!--en:6b9ff784-->
### Vérification sur un pas

<!--en:9bca71b5-->
Avant le moindre chronométrage, nous vérifions qu'un pas de parallélisme de données sur deux GPU produit exactement la même mise à jour des paramètres qu'un pas sur un seul GPU portant sur les mêmes 256 exemples (en arithmétique fp32 stricte afin que les écarts d'algorithmes de convolution sous tf32 ne masquent pas des bogues tels qu'un oubli de division par $k$).

<!--en:429026e7-->
Les mises à jour à un GPU et à deux GPU concordent à l'erreur d'arrondi fp32 près (~$10^{-7}$).

<!--en:d5c96c4c-->
## Le all-reduce en anneau

<!--en:af82eaaf-->
Un all-reduce en étoile fait transiter tout le trafic par le périphérique 0, obligeant ce nœud central à envoyer et à recevoir $(k-1)S$ octets pour un gradient de taille $S$. La charge du nœud central augmente à chaque ajout de périphérique, alors que chacun des autres périphériques ne traite que $S$ octets dans chaque sens (:numref:`fig_star_vs_ring`, à gauche).

<!--en:46a1ceb4-->
![Trafic d'un all-reduce en étoile et d'un all-reduce en anneau pour $k = 4$. Le nœud central de l'étoile envoie et reçoit $(k-1)S$ octets ; dans un anneau, chaque périphérique envoie et reçoit $2(k-1)S/k$ octets, soit moins de $2S$ quel que soit $k$.](../img/mdl-perf-star-vs-ring.svg)

<!--en:8fc151ff-->
Le *all-reduce en anneau* :cite:`Patarasuk.Yuan.2009,Sergeev.Del-Balso.2018` supprime ce nœud central. Il dispose les $k$ périphériques selon un anneau logique et répartit uniformément le trafic entre eux, en découpant le gradient de $S$ octets de chaque périphérique en $k$ blocs de $S/k$ octets et en exécutant deux phases de $k - 1$ étapes chacune (:numref:`fig_ring_allreduce`) :

<!--en:319ceb4a-->
1. **Reduce-scatter :** à chacune des $k - 1$ étapes, chaque périphérique envoie un bloc à son successeur et additionne le bloc reçu de son prédécesseur à sa copie locale. Au bout de $k - 1$ étapes, chaque périphérique détient la somme complète d'un bloc distinct.

<!--en:2c314b1d-->
2. **All-gather :** au cours de $k - 1$ étapes supplémentaires, les blocs achevés circulent autour de l'anneau jusqu'à ce que chaque périphérique détienne l'ensemble des $k$ blocs sommés.

<!--en:58410af4-->
Chaque périphérique émet $(k-1)S/k$ octets par phase, soit au total

<!--en:8d2c9861-->
Le trafic par périphérique vaut $S$ pour $k = 2$ et demeure strictement inférieur à $2S$ quel que soit le nombre de périphériques rejoignant l'anneau. De surcroît, les deux phases servent indépendamment l'une de l'autre : l'entraînement partitionné (:numref:`sec_sharding`) recourt au reduce-scatter pour répartir les gradients sommés et au all-gather pour reconstituer les poids partitionnés.

<!--en:9c031675-->
![All-reduce en anneau sur quatre GPU, détaillé étape par étape. La phase de reduce-scatter accumule un bloc par périphérique le long de l'anneau ; la phase de all-gather distribue ensuite les blocs achevés. Chaque case indique combien des quatre contributions contient un bloc, de sorte qu'un bloc portant 4 est complet. Une case encadrée désigne le bloc reçu par un GPU lors de cette étape, et l'anneau du dernier panneau montre quel GPU envoie vers lequel.](../img/mdl-perf-ring-allreduce.svg)

<!--en:ddb14c22-->
Nous implémentons cet anneau à deux phases en NumPy, en suivant à la fois les blocs accumulés sur chaque périphérique et le total d'octets émis `sent` par périphérique :

<!--en:77aaad12-->
Tester `ring_allreduce` sur des vecteurs aléatoires de 1024 flottants pour $k \in \{2, 4, 8, 16\}$ périphériques confirme que chacun reçoit la somme exacte tout en émettant $2(k-1)S/k$ octets :

<!--en:4d58eb34-->
Bien que le volume d'octets par périphérique reste borné par $2S$, un anneau exécute $2(k-1)$ sauts séquentiels dont chacun paie une latence de démarrage par saut. Pour de petits messages sur un grand nombre de GPU, les bibliothèques collectives basculent vers des algorithmes en arbre de profondeur $\log_2 k$ (exercice :exref:`ex_mg-latency`).

<!--en:a0b49ef3-->
## Coût des communications et passage à l'échelle

<!--en:c1c8b928-->
### Modèle de coût d'un pas

<!--en:6778fe69-->
D'après le modèle latence-bande passante :cite:`Hockney.1994,Thakur.Rabenseifner.Gropp.2005`, chaque appel à all-reduce paie une latence fixe de démarrage $\alpha$ augmentée d'un temps $\beta_{\textrm{link}}$ par octet envoyé par chaque périphérique (l'inverse de la *bande passante de bus* du all-reduce). Sans recouvrement, un pas exécuté sur $k$ périphériques pour un lot global $B$ avec $c$ appels à all-reduce prend un temps

<!--en:373725b9-->
où $c = 0$ pour $k = 1$. Un second périphérique ne raccourcit le pas que si $t_{\textrm{compute}}(B) - t_{\textrm{compute}}(B/2) > c\alpha + S\,\beta_{\textrm{link}}$.

<!--en:57c2f1e9-->
### Latence et bande passante du all-reduce

<!--en:4955fec1-->
Nous mesurons $\alpha$ à l'aide d'un all-reduce portant sur 1 flottant et $\beta_{\textrm{link}}$ à l'aide d'un all-reduce portant sur $2^{26}$ flottants (268 Mo) entre deux GPU :

<!--en:c49eb477-->
Pour vérifier si l':eqref:`eq_dp_cost` prédit correctement le gain de la fusion des gradients, nous appliquons le all-reduce aux 10 tenseurs de gradients de LeNet ($S = 247$ Ko au total) séparément ($c = 10$), puis concaténés en un unique vecteur plat ($c = 1$), deux durées qui doivent différer de $9\alpha$ :

<!--en:5ebeb0fe-->
Pour un gradient de 247 Ko, 9 enveloppes de messages supplémentaires ($9\alpha$) coûtent plus cher que l'intégralité des octets qu'elles transportent – raison pour laquelle les bibliothèques de parallélisme de données en production regroupent les petits gradients dans de grands compartiments avant de communiquer (:numref:`sec_multi_gpu_concise`).

<!--en:7de54855-->
### LeNet sur un et deux GPU

<!--en:1e23d648-->
Avant d'exécuter LeNet sur deux GPU, profilons son travail local sur un seul GPU pour un mini-lot de 256 exemples :

<!--en:e997b6f6-->
Le GPU demeure inactif pendant la majeure partie du pas : pour une taille du lot de 256, LeNet est limité par le surcoût de lancement, de sorte que la durée de son pas se confond avec le temps d'émission de l'hôte $h_{\textrm{step}}$. En conséquence, diviser le lot par deux de 256 à 128 sur un seul GPU ne modifie presque pas la durée du pas, tandis que piloter deux GPU depuis un unique fil hôte prend environ $2 h_{\textrm{step}}$ (:numref:`fig_one_launcher`) :

<!--en:c32b8cd2-->
Intégrer le plancher d'émission d'un hôte unique $k\,h_{\textrm{step}}$ aux côtés du temps de calcul sur le périphérique $t_{\textrm{dev}}(B/k)$ affine l':eqref:`eq_dp_cost` sous la forme

<!--en:3d2e3ee2-->
![Un pas limité par l'hôte sur deux GPU, illustré par un hôte unique qui émet le travail du GPU 0 puis celui du GPU 1. Chaque GPU reste inactif pendant que l'hôte sert l'autre, si bien qu'un pas composé de noyaux très courts dure environ $2h_{\textrm{step}}$ de temps hôte plus l'échange.](../img/mdl-perf-one-launcher.svg)

<!--en:52a3b2b4-->
Pour tester ces deux prédictions de bout en bout, nous écrivons une boucle d'entraînement `train` qui exécute une époque par permutation d'exemples pré-générée dans `orders` et renvoie la durée moyenne d'un pas (hors première époque) ainsi que l'exactitude de validation :

<!--en:baaf108c-->
Exécutons maintenant `train` sur 5 époques pour une taille du lot globale de 256 sur $k \in \{1, 2\}$ GPU et comparons la durée mesurée du pas à deux GPU `t_step[2]` à la prédiction naïve de l':eqref:`eq_dp_cost` ainsi qu'au modèle à lanceur unique de l':eqref:`eq_dp_one-launcher` :

<!--en:81bfecd0-->
Les deux exécutions atteignent la même exactitude de test, et l':eqref:`eq_dp_one-launcher` prédit fidèlement le ralentissement à deux GPU : pour un lot de 256, l'échange des gradients de LeNet est dérisoire (environ 0,1 ms), et le véritable goulet d'étranglement consiste à alimenter deux GPU depuis un seul lanceur sur l'hôte.

<!--en:a925d5e9-->
### Passages à l'échelle fort et faible, et mini-lots plus grands

<!--en:3271f9db-->
Les bancs d'essai multi-GPU obéissent à l'une de deux conventions : le *passage à l'échelle fort* maintient le lot global $B$ fixe lorsque $k$ croît (dans le but de terminer le même pas plus vite), tandis que le *passage à l'échelle faible* maintient fixe le lot par GPU $b$, de sorte que le lot global croît en $kb$ (dans le but de multiplier par $k\times$ le débit en exemples/s, bien que des lots globaux plus grands modifient la dynamique d'optimisation, :numref:`sec_batch_size`). Le passage à l'échelle fort relève de la *loi d'Amdahl* :cite:`Amdahl.1967` : la part du pas qui ne se parallélise pas – ici le lanceur hôte et l'échange des gradients – plafonne l'accélération quel que soit le nombre de GPU ajoutés. Le passage à l'échelle faible relève de la *loi de Gustafson* :cite:`Gustafson.1988` : lorsque la quantité de travail croît avec le nombre de processeurs, la part séquentielle s'amenuise relativement au calcul total, et le débit peut continuer de progresser.

<!--en:d63a11c9-->
D'après l':eqref:`eq_dp_one-launcher`, un second GPU améliore le débit en passage à l'échelle faible ($2\,t(1)/t(2) > 1$) dès que

<!--en:8b28db30-->
Un second GPU n'apporte jamais aucun gain tant que $t_{\textrm{dev}}(b) \le h_{\textrm{step}}$ ; dès que $t_{\textrm{dev}}(b)$ dépasse largement $2h_{\textrm{step}}$ et le temps d'échange, le facteur d'accélération tend vers 2. Vérifions-le pour $b \in \{256, 4096, 32768\}$ exemples par GPU :

<!--en:2a68a27e-->
À $b = 256$, le second GPU ne procure aucune accélération ; à $b = 32{,}768$, le travail sur le périphérique l'emporte largement sur $2h_{\textrm{step}}$ et sur l'échange des 247 Ko de gradients, doublant presque le débit comme prédit.

<!--en:30ac03ff-->
## Résumé

<!--en:2259d3b8-->
Le parallélisme de données réplique le modèle sur $k$ périphériques, calcule les gradients sur une fraction $1/k$ du mini-lot par périphérique et additionne ces gradients via un all-reduce avant la mise à jour. Le all-reduce en anneau décompose cette somme en un reduce-scatter suivi d'un all-gather, émettant $2(k-1)S/k < 2S$ octets par périphérique en $2(k-1)$ sauts. Notre modèle de coût d'un pas dans l':eqref:`eq_dp_one-launcher` réunit le temps de calcul sur le périphérique, le surcoût d'émission d'un hôte unique $k\,h_{\textrm{step}}$, la latence par appel $c\alpha$ et le coût de bande passante $2(k-1)S\beta_{\textrm{link}}/k$, expliquant à la fois pourquoi la concaténation de petits tenseurs de gradients économise $9\alpha$ et pourquoi un second GPU n'accélère l'entraînement qu'à partir du moment où le calcul local par GPU dure plus longtemps que l'émission hôte et les communications réunies.

<!--en:2294243a-->
## Exercices

<!--en:3664279c-->
1. **Parallélisme de données contre parallélisme de pipeline.** Considérez un empilement de $L$ couches linéaires sans biais de largeur $d$ en fp32, entraîné sur deux GPU avec une taille du lot $B$. Le parallélisme de données applique un all-reduce à tous les gradients des poids ; un parallélisme de pipeline à deux étages (:numref:`fig_splitting`) place $L/2$ couches sur chaque GPU et transmet $B \times d$ activations à l'aller et gradients au retour à travers la coupure.
    1. Décomptez le nombre d'octets transférés par pas dans chaque schéma, évaluez-les pour $L = 32, d = 4096, B = 256$, et déterminez la condition sur $(B, L, d)$ pour que le parallélisme de données déplace moins d'octets.
    1. Lorsque le lot est découpé en $m$ micro-lots de pipeline :cite:`Huang.Cheng.Bapna.ea.2019`, établissez la fraction de bulle (temps d'inactivité) de chaque GPU dans un pipeline à deux étages et évaluez-la pour $m = 1$ et $m = 8$.
   :exlabel:`ex_mg-pipeline`

<!--en:7d330d70-->
2. **Normalisation des gradients.** Comparez deux recettes de calcul du gradient en parallélisme de données sur $k$ fragments d'un lot de $B$ exemples : la recette A additionne les pertes par exemple sur chaque périphérique, additionne les gradients entre périphériques, puis divise par $B$ ; la recette B prend la moyenne des pertes par exemple sur chaque périphérique, puis la moyenne des $k$ gradients des périphériques.
    1. Montrez que les deux recettes fournissent exactement le gradient moyen sur le lot complet lorsque tous les fragments contiennent $B/k$ exemples.
    1. Pour un modèle de langage moyennant la perte sur les jetons, supposez que deux fragments contiennent respectivement 3000 et 1000 jetons. Déterminez le poids relatif que la recette B attribue à un jeton de chaque fragment, puis modifiez la recette B afin qu'elle demeure exacte lorsque les nombres de jetons sont inégaux.
   :exlabel:`ex_mg-normalization`

<!--en:4a712844-->
3. **Accélération en passage à l'échelle fort.** Modélisez le temps de calcul d'un fragment par $t_{\textrm{compute}}(s) = t_0 + s\,t_1$ et négligez $\alpha$, de sorte que d'après l':eqref:`eq_dp_cost`, pour un lot global fixe $B$ :
   $$t_{\textrm{step}}(k) = t_0 + \frac{B\,t_1}{k} + \frac{2(k-1)}{k}\,S\,\beta_{\textrm{link}}.$$
    1. Montrez que l'accélération en passage à l'échelle fort $R(k) = t_{\textrm{step}}(1) /
       t_{\textrm{step}}(k) > 1$ est vérifiée pour un entier $k > 1$ si et seulement si elle l'est pour tout $k > 1$, et déterminez $\lim_{k \to \infty} R(k)$.
    1. Pour $N = 11.2$ millions de paramètres fp32, $t_0 = 2$ ms, $t_1 = 0.2$ ms/exemple et $B = 256$, évaluez $R(2)$, $R(4)$ et $\lim_{k \to \infty} R(k)$ pour des bandes passantes de bus de 20 Go/s et de 5 Go/s, puis déterminez la bande passante minimale du bus permettant d'obtenir une accélération.
    1. Recalculez $R(4)$ et $\lim_{k \to \infty} R(k)$ à 5 Go/s lorsque les gradients sont transmis en bf16 ($S$ divisé par deux).

<!--en:af35d421-->
4. [code] **All-reduce en anneau à la main.** ●
    1. Pour $k$ périphériques détenant chacun $S$ octets, comparez le volume total d'octets déplacés ainsi que les octets émis et reçus par le périphérique le plus sollicité entre un all-reduce en étoile et un all-reduce en anneau. Prédisez le rapport de leurs durées lorsque les $k$ liaisons bidirectionnelles fonctionnent simultanément, puis lorsque tous les transferts se partagent séquentiellement un unique bus commun.
    1. Implémentez `ring_allreduce(data)` en PyTorch à l'aide de `chunk` et de copies explicites `.to()`, vérifiez-le par rapport à `allreduce` pour $k \in \{2, 3, 4\}$, et chronométrez les deux méthodes sur 64 millions de flottants par périphérique à $k = 2$ et $k = 4$.

<!--en:62688d4b-->
4. [code] **All-reduce en anneau à la main.** ●
    1. Pour $k$ périphériques détenant chacun $S$ octets, comparez le volume total d'octets déplacés ainsi que les octets émis et reçus par le périphérique le plus sollicité entre un all-reduce en étoile et un all-reduce en anneau. Prédisez le rapport de leurs durées lorsque les $k$ liaisons bidirectionnelles fonctionnent simultanément, puis lorsque tous les transferts se partagent séquentiellement un unique bus commun.
    1. Implémentez `ring_allreduce` à l'intérieur de `jax.shard_map` à l'aide de `jax.lax.ppermute` et `jax.lax.axis_index`, vérifiez-le par rapport à `jax.lax.psum` pour $k \in \{2, 4\}$, et chronométrez-le sur 64 millions de flottants par périphérique.

<!--en:635629a4-->
5. **Latence dans le all-reduce.** ● Si un saut de $n$ octets prend un temps $\alpha_{\textrm{hop}} + n\,\beta_{\textrm{link}}$, un all-reduce en anneau à $2(k-1)$ étapes dure
   $$t_{\textrm{ring}} = 2(k-1)\left(\alpha_{\textrm{hop}} + \frac{S}{k}\,\beta_{\textrm{link}}\right),$$
   tandis qu'un all-reduce par arbre binaire (somme montante puis diffusion descendante en $2\log_2 k$ étapes de $S$ octets) dure
   $$t_{\textrm{tree}} = 2\log_2 k \left(\alpha_{\textrm{hop}} + S\,\beta_{\textrm{link}}\right).$$
    1. Comparez la croissance en fonction de $k$ des termes de latence et de bande passante de chaque algorithme. Pour $k = 8$, $\alpha_{\textrm{hop}} = 10$ µs et une bande passante de bus de 20 Go/s, déterminez la taille de message seuil $S$ en deçà de laquelle l'arbre est plus rapide.
    1. À $k = 2$, exprimez la taille de message à demi-performance $S_{1/2}$ (pour laquelle la latence fixe égale le temps de transfert) en fonction de $\alpha$ et $\beta_{\textrm{link}}$, évaluez-la à partir de vos mesures de la :numref:`subsec_mg-accounting` et comparez-la aux tailles des compartiments de gradients de la :numref:`sec_multi_gpu_concise`.
   :exlabel:`ex_mg-latency`

<!--en:50e76aef-->
[Discussions](https://d2l.discourse.group/t/36791)

<!--en:8fa21526-->
Communications collectives distribuées et parallélisme de données à partir de zéro<br>**taxonomie du parallélisme · diffusion et all-reduce · all-reduce en anneau · modèle de coût d'un pas · passages à l'échelle fort et faible**

<!--en:6036df64-->
::: {.slide title="Quand un second GPU raccourcit-il réellement un pas ?"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:0130dcac-->
- **Le dividende de calcul :** répartir un mini-lot de $B$ exemples sur $k$ GPU ramène le travail local avant et arrière de chaque GPU à $B/k$ exemples.

<!--en:a88ab654-->
- **La taxe de communication et d'émission :** les $k$ GPU doivent additionner leurs gradients de $S$ octets via PCIe ($\le 32\text{ GB/s}$ contre $1\text{ TB/s}$ en DRAM locale), et une boucle hôte mono-fil paie $k \cdot h_{\textrm{step}}$.

<!--en:6b7ec50b-->
- **Condition de rentabilité :** un second GPU n'accélère un pas **que si et seulement si** le temps de calcul économisé dépasse le transfert inter-GPU augmenté du surcoût de lancement.

<!--en:f97bd025-->
::: {.slide title="Trois façons de répartir l'entraînement entre périphériques"}

<!--en:35e676d9-->
[Taxonomie du parallélisme]{.kicker}

<!--en:0c46952d-->
- **Parallélisme de données (DP) :** réplique le modèle complet ($16N$ octets pour Adam en `fp32`) sur chaque GPU, découpe le mini-lot le long de l'axe du lot et échange les gradients une fois par pas via un **all-reduce**.

<!--en:1733e9c3-->
- **Parallélismes de pipeline et de tenseurs (PP / TP) :** découpent la profondeur du modèle (étages de couches) ou sa largeur (matrices de poids individuelles) entre les GPU lorsqu'un modèle ne tient pas sur une carte, en échangeant les activations aux frontières des couches.

<!--en:b2f1f30a-->
::: {.slide title="Anatomie d'un pas d'entraînement parallèle sur les données"}

<!--en:58145270-->
[Parallélisme de données]{.kicker}

<!--en:a3376b57-->
- **Quatre étapes par pas :** (1) découper le mini-lot de $B$ exemples en $k$ fragments disjoints de $B/k$ exemples ; (2) exécuter indépendamment la passe avant et la passe arrière sur chaque GPU ; (3) additionner les $k$ gradients locaux via un **all-reduce** ; (4) appliquer la même mise à jour d'optimiseur sur chaque GPU.

<!--en:e0992976-->
- **Invariant de synchronisme des poids :** toutes les répliques partant des mêmes paramètres diffusés initialement et recevant des mises à jour identiques, leurs poids restent indéfiniment égaux sans nouvelle diffusion.

<!--en:5c85d900-->
::: {.slide title="Primitives collectives : diffusion et all-reduce"}

<!--en:c1bde34a-->
[Primitives collectives]{.kicker}

<!--en:e8e87cfb-->
Le parallélisme de données s'appuie sur deux opérations de communication collective entre $k$ périphériques :

<!--en:a48921b1-->
- **`broadcast(params, devices)` :** copie une seule fois les paramètres initiaux du modèle depuis le périphérique $0$ vers l'ensemble des $k$ périphériques au début de l'entraînement.

<!--en:7fd2e9d9-->
- **`allreduce(grads)` :** additionne un tenseur $x_j$ issu de chaque périphérique $j \in \{0, \ldots, k-1\}$ et dépose la somme complète $\sum_{j=0}^{k-1} x_j$ sur **chaque** périphérique.

<!--en:c7b24d55-->
::: {.slide title="Moyenne exacte des gradients sur k fragments égaux"}

<!--en:8a5e0542-->
[Invariant mathématique]{.kicker}

<!--en:250ec16c-->
- **Diviser par $k$ est impératif :** chaque périphérique calculant le gradient $\mathbf{g}_j$ d'une perte locale moyennée sur $B/k$ exemples et `allreduce` calculant leur **somme**, diviser par $k$ restitue le gradient global exact.

<!--en:fcab0862-->
- **Bogue silencieux en cas d'oubli :** omettre le facteur $1/k$ multiplie silencieusement le taux d'apprentissage par $k$ ($k\eta$), dégradant la convergence sans provoquer d'erreur.

<!--en:0f836653-->
::: {.slide title="Vérification des gradients sur un pas : 1 GPU contre 2 GPU"}

<!--en:2796e9c9-->
[Discipline de vérification]{.kicker}

<!--en:44de2b4d-->
Avant de chronométrer une boucle multi-GPU, on exécute un pas de SGD sur $B = 256$ images Fashion-MNIST sur $1$ GPU puis sur $2$ GPU (en `float32` strict sans arrondi `tf32`) à partir des mêmes poids initiaux :

<!--en:449a1999-->
Les mises à jour des paramètres à un GPU et à deux GPU concordent à la précision machine `float32` près ($\sim 10^{-7}$ face à une amplitude de mise à jour de $\sim 10^{-2}$), prouvant que le découpage en fragments, la normalisation de la perte, le all-reduce et la division par $1/k$ sont exacts.

<!--en:4265deab-->
::: {.slide title="Pourquoi le all-reduce en étoile s'engorge sur le périphérique central"}

<!--en:03d92745-->
[Topologie étoile contre anneau]{.kicker}

<!--en:26ed6763-->
- **All-reduce en étoile ($O(kS)$ au centre) :** le périphérique $0$ collecte $(k-1)$ tenseurs de gradients de taille $S$, les additionne et renvoie $(k-1)$ copies ($12\text{ GB}$ émis/reçus à $k=4$ pour $S=4\text{ GB}$).

<!--en:c1434770-->
- **All-reduce en anneau ($< 2S$ par GPU) :** les $k$ GPU font circuler des blocs de taille $S/k$ sur un anneau logique en $2(k-1)$ étapes, émettant chacun $\frac{2(k-1)}{k}S$ octets ($6\text{ GB}$ à $k=4$).

<!--en:c48463af-->
- **Optimalité en bande passante :** le trafic par GPU dans l'anneau reste borné sous $2S$ même lorsque $k \to \infty$.

<!--en:c07dd61c-->
::: {.slide title="All-reduce en anneau : reduce-scatter suivi de all-gather"}

<!--en:fd58ed5e-->
[All-reduce en anneau]{.kicker}

<!--en:f45c6ee7-->
- **Deux phases de $k - 1$ étapes sur des blocs de taille $S/k$ :**
  1. **Reduce-scatter ($k-1$ sauts) :** chaque GPU envoie un bloc $S/k$ à son voisin sur l'anneau et additionne le bloc entrant dans son tampon local ; après $k-1$ sauts, chaque GPU détient la **somme complète d'un fragment unique de taille $1/k$**.
  2. **All-gather ($k-1$ sauts) :** les fragments achevés de taille $S/k$ circulent le long de l'anneau sans addition jusqu'à ce que chaque GPU possède les $k$ fragments sommés.

<!--en:4b347960-->
::: {.slide title="Vérification du trafic en anneau (< 2S) et du nombre de sauts séquentiels"}

<!--en:e400b837-->
[Simulation de l'anneau]{.kicker}

<!--en:c44b87b5-->
Chacune des $2(k-1)$ étapes de l'anneau transmet un bloc de $S/k$ octets par GPU, soit un volume total émis par GPU de $\frac{2(k-1)}{k} S < 2S$ :

<!--en:25a8f556-->
- **Compromis bande passante contre latence :** l'anneau est optimal en bande passante pour les grands tenseurs ($S$ indépendant de $k$ lorsque $k$ croît), mais exécute $2(k-1)$ sauts séquentiels (payant chacun la latence $\alpha_{\textrm{hop}}$). Pour les petits messages sur de nombreux GPU, NCCL bascule sur des arbres en $2\log_2 k$ sauts.

<!--en:327b9a1f-->
::: {.slide title="Modèle de coût latence-bande passante d'un pas parallèle"}

<!--en:d5c9f8ce-->
[Modèle de coût du pas]{.kicker}

<!--en:0399a6cd-->
Selon le modèle latence-bande passante de Hockney, chaque appel à all-reduce paie une latence fixe de démarrage $\alpha$ plus un temps de transfert $\beta_{\textrm{link}}$ par octet émis par périphérique (inverse de la *bande passante de bus* du all-reduce) :

<!--en:d6c28674-->
- **$t_{\textrm{compute}}(B/k)$ :** durée locale des passes avant, arrière et optimiseur sur un fragment de $B/k$ exemples.

<!--en:76af33da-->
- **$c\,\alpha$ :** surcoût fixe de démarrage cumulé sur $c$ appels distincts à all-reduce par pas ($c = 0$ lorsque $k = 1$).

<!--en:50128092-->
- **$\frac{2(k-1)}{k} S \beta_{\textrm{link}}$ :** temps de transfert des $S$ octets totaux de gradients par GPU.

<!--en:0cca0108-->
- **Quand $k = 2$ bat $k = 1$ :** un second GPU ne raccourcit le pas que si $t_{\textrm{compute}}(B) - t_{\textrm{compute}}(B/2) > c\alpha + S\beta_{\textrm{link}}$.

<!--en:e786ebde-->
::: {.slide title="Mesurer la latence collective α et la bande passante β_link"}

<!--en:37794ebb-->
[Calibrage de la liaison]{.kicker}

<!--en:e844cf9e-->
On calibre $\alpha$ avec un all-reduce de 1 flottant ($4\text{ B}$) et $\beta_{\textrm{link}}$ avec un all-reduce de $2^{26}$ flottants ($268\text{ MB}$) entre deux RTX 4090 :

<!--en:df4de7d7-->
- **Pourquoi la bande passante de bus reste bien sous $32\text{ GB/s}$ :** les RTX 4090 grand public n'ayant ni NVLink ni accès pair-à-pair PCIe, chaque octet inter-GPU remonte le bus PCIe vers la DRAM hôte avant de redescendre en PCIe vers le GPU destinataire.

<!--en:52d411b4-->
::: {.slide title="Pourquoi il faut concaténer les petits tenseurs de gradients"}

<!--en:c132dbe1-->
[Enveloppes contre octets]{.kicker}

<!--en:b7f6d050-->
LeNet possède $10$ tenseurs de paramètres (5 poids, 5 biais) totalisant $61{,}706$ paramètres `float32` ($S = 247\text{ KB}$). Leur appliquer un all-reduce un par un ($c = 10$) plutôt qu'après concaténation en un seul vecteur plat ($c = 1$) déplace exactement les mêmes $247\text{ KB}$ :

<!--en:541113b8-->
**Le prix réside dans les enveloppes ($9\alpha$) :** pour un gradient de $247\text{ KB}$, $S\beta_{\textrm{link}} \lesssim 100\,\mu\text{s}$, de sorte que lancer $9$ all-reduce supplémentaires coûte davantage en latence de démarrage que le transfert de tous les octets du gradient. Toujours fusionner ou compartimenter les petits gradients avant de communiquer.

<!--en:17ac7de7-->
::: {.slide title="Profilage de LeNet : un pas mono-GPU limité par le lancement"}

<!--en:fa4587d3-->
[Profil du pas local]{.kicker}

<!--en:f803ccc6-->
Avant de chronométrer LeNet sur deux GPU pour une taille du lot globale $B = 256$, on profile son calcul local (`communicate=False`) sur un seul GPU :

<!--en:b8ff765a-->
- **L'émission par l'hôte domine :** le GPU n'est occupé que pendant une faible fraction du pas ; à $B = 256$, LeNet est **limité par le surcoût de lancement**, si bien que la durée de son pas mono-GPU est dictée par $h_{\textrm{step}}$ plutôt que par l'arithmétique GPU.

<!--en:803b901b-->
::: {.slide title="Le goulet du lanceur unique : le travail de l'hôte double"}

<!--en:b30a8bf2-->
[Plafond d'émission hôte]{.kicker}

<!--en:c3e0796f-->
- **Diviser par deux un lot limité par le lancement ne fait rien gagner :** sur $1$ GPU, $b = 128$ prend quasiment le même temps $h_{\textrm{step}}$ que $b = 256$.

<!--en:1405e196-->
- **Un seul fil hôte pilotant $k$ GPU :** lorsqu'une unique boucle Python émet les noyaux vers le GPU 0 puis vers le GPU 1, le temps de lancement hôte croît en $k \cdot h_{\textrm{step}}$.

<!--en:c67dc654-->
::: {.slide title="Prédire et mesurer le ralentissement de LeNet sur deux GPU"}

<!--en:a1c34195-->
[Explication du ralentissement]{.kicker}

<!--en:f281d737-->
Remplacer $t_{\textrm{compute}}(B/k)$ par $\max(k\,h_{\textrm{step}},\, t_{\textrm{dev}}(B/k))$ rend compte simultanément de l'émission mono-fil côté hôte et de l'exécution sur le périphérique :

<!--en:0fbb5176-->
Au lot global $B = 256$, deux GPU tournent **près de $2\times$ plus lentement** qu'un seul GPU – non pas à cause de l'échange des $247\text{ KB}$ de gradients ($\sim 0.1\text{ ms}$), mais parce que l'unique lanceur hôte met un temps $2h_{\textrm{step}}$ à distribuer le travail aux deux cartes.

<!--en:35e03507-->
::: {.slide title="Conventions de passage à l'échelle fort et faible"}

<!--en:c8157c1f-->
[Lois d'échelle]{.kicker}

<!--en:941bd99a-->
- **Passage à l'échelle fort (lot global $B$ fixe, $b = B/k$) :** préserve exactement la statistique des gradients et vise à diviser par $k\times$ la durée d'un pas, mais réduit la part de calcul par GPU face aux communications quand $k$ augmente.

<!--en:4b5af0f2-->
- **Passage à l'échelle faible (lot par GPU $b$ fixe, $B = kb$) :** maintient constant le calcul par GPU afin d'atteindre un débit multiplié par $k\times$ ($\text{examples/s}$), sous réserve de la taille du lot critique $b_{\textrm{noise}}$.

<!--en:4d0e9f05-->
::: {.slide title="Franchir le seuil de passage à l'échelle avec des mini-lots plus grands"}

<!--en:215ac1d4-->
[Amortissement des surcoûts]{.kicker}

<!--en:389de016-->
Porter la taille du lot par GPU $b$ de $256 \to 4{,}096 \to 32{,}768$ propulse le temps d'exécution périphérique $t_{\textrm{dev}}(b)$ au-delà de $2h_{\textrm{step}}$ et de l'échange des gradients $\alpha + S\beta_{\textrm{link}}$ :

<!--en:7d12281b-->
- **Trois régimes nets :** à $b = 256$, $t_{\textrm{dev}} \ll h_{\textrm{step}}$ (aucun gain) ; à $b = 4{,}096$, $t_{\textrm{dev}}$ commence à dépasser $h_{\textrm{step}}$ ; à $b = 32{,}768$, le calcul GPU domine l'émission hôte comme le all-reduce de $247\text{ KB}$, offrant une **accélération en échelle faible de $\sim 2\times$ ($1.97\text{--}1.98\times$)** sur deux GPU.

<!--en:692ecd07-->
::: {.slide title="Vérification des acquis : trafic all-reduce et accélération multi-GPU"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:e8e390cf-->
Utiliser le modèle de coût multi-GPU pour répondre à deux questions concrètes de passage à l'échelle :

<!--en:694faba1-->
1. Un GPT de 1 milliard de paramètres ($N = 10^9$, gradients `float32` $S = 4\text{ GB}$) est entraîné sur $k = 8$ GPU. Combien d'octets le GPU le plus sollicité émet-il par pas lors d'un **all-reduce en étoile** par rapport à un **all-reduce en anneau** ?

<!--en:3dda73ed-->
2. Si un pas de ce GPT de 1 milliard de paramètres traite globalement $32{,}768$ jetons ($6N\text{ FLOPs/token}$) à la cadence effective de $35\text{ TFLOP/s}$ par GPU en `bfloat16`. Sans recouvrement des communications, quelle est l'accélération en passage à l'échelle fort de $k = 2$ GPU par rapport à $1$ GPU lorsque la bande passante de bus inter-GPU vaut (a) $10\text{ GB/s}$ contre (b) $2.5\text{ GB/s}$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:d54608a4-->
1. **Le centre de l'étoile émet $(k-1)S = 7 \times 4 = \mathbf{28\text{ GB}}$** (et reçoit $28\text{ GB}$). **L'anneau émet $\frac{2(k-1)}{k}S = \frac{14}{8} \times 4 = \mathbf{7\text{ GB}}$ par GPU** ($4\times$ moins de trafic maximal par carte, strictement $< 2S = 8\text{ GB}$).

<!--en:c882b4d1-->
2. **Temps de calcul sur 1 GPU :** $\frac{6 \times 10^9 \times 32{,}768}{3.5 \times 10^{13}} \approx \mathbf{5.6\text{ s}}$. **Temps de calcul sur 2 GPU :** $2.8\text{ s}$, plus $S\beta_{\textrm{link}}$ ($k=2$ envoie $\frac{2(1)}{2}S = 4\text{ GB}$) :
   - **(a) À $10\text{ GB/s}$ :** $t_{\textrm{comm}} = 0.4\text{ s} \implies t_{\textrm{step}}(2) = 3.2\text{ s} \implies \textrm{Speedup} = 5.6 / 3.2 = \mathbf{1.75\times}$.
   - **(b) À $2.5\text{ GB/s}$ :** $t_{\textrm{comm}} = 1.6\text{ s} \implies t_{\textrm{step}}(2) = 4.4\text{ s} \implies \textrm{Speedup} = 5.6 / 4.4 = \mathbf{1.27\times}$.

<!--en:4e361800-->
::: {.slide title="Résumé : opérations collectives, anneau et modèles de coût"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:81b0acd6-->
| Concept / mécanisme | Forme mathématique / règle | Valeur / comportement | Rôle à l'entraînement multi-GPU |

<!--en:64aa1861-->
| **Parallélisme de données** | $\mathbf{g} = \frac{1}{k}\sum_{j=1}^k \mathbf{g}_j$ | Réplique l'état $16N$ sur $k$ GPU | Découpe le lot $B$ en $k$ fragments de $B/k$ ; somme les gradients 1 fois/pas |

<!--en:ecbfabea-->
| **Test sur un pas** | $\|\Delta \boldsymbol{\theta}_{k=2} - \Delta \boldsymbol{\theta}_{k=1}\|_\infty$ | $\le 10^{-7}$ en vrai `fp32` | Détecte l'oubli du facteur $1/k$ ou les erreurs de découpage |

<!--en:7db98ac0-->
| **All-reduce en anneau** | Reduce-scatter + All-gather | $\frac{2(k-1)}{k}S < 2S$ octets/GPU | Répartit uniformément le trafic entre $k$ GPU en $2(k-1)$ sauts |

<!--en:8814ff88-->
| **Modèle de coût du pas** | $\max(kh_{\textrm{step}}, t_{\textrm{dev}}) + c\alpha + \frac{2(k-1)}{k}S\beta_{\textrm{link}}$ | $\beta_{\textrm{link}} = 1 / \textrm{bus BW}$ | Prédit quand l'ajout de GPU accélère ou ralentit un pas |

<!--en:c4cdbb08-->
| **Fusion des gradients** | Concaténer $c$ tenseurs $\to 1$ tampon | Économise la latence $(c - 1)\alpha$ | Élimine le coût fixe de démarrage par tenseur sur les petits gradients |

<!--en:934a4b19-->
| **Échelle forte ou faible** | $B$ fixe contre $b = B/k$ fixe | Gain $t(1)/t(k)$ contre $k t(1)/t(k)$ | Distingue l'accélération d'un pas fixe de la hausse du débit global |
