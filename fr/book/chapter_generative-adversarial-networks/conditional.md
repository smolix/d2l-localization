<!--en:ed404131-->
# Génération conditionnelle

<!--en:e739237a-->
Les générateurs de la :numref:`sec_basic_gan` et de la :numref:`sec_dcgan` sont *non conditionnels* : ils tirent des échantillons aléatoires selon la loi marginale des données $p(x)$ sans aucun moyen de spécifier une classe souhaitée, une instruction générative (prompt) textuelle ou une image d'entrée. Peu après l'article fondateur sur les GAN, :citet:`Mirza.Osindero.2014` ont introduit les *GAN conditionnels* (cGAN) en fournissant une variable de conditionnement $c$ à la fois au générateur $G(z, c)$ et au discriminateur $D(x, c)$.

<!--en:2b358c20-->
Dans cette section, nous abordons trois questions :

<!--en:1b4716f0-->
1. Quel objectif la formulation conditionnelle optimise-t-elle, et qu'estime son critique optimal ?

<!--en:2485cd2c-->
2. Comment incorporer la variable de conditionnement $c$ dans les architectures du générateur et du discriminateur ?

<!--en:6a67092f-->
3. Comment évaluer séparément un générateur conditionnel sous l'angle de l'alignement avec la condition, de la fidélité des échantillons et de la diversité intra-classe ?

<!--en:b3c7601a-->
Nous illustrons ces concepts en entraînant et en évaluant un générateur conditionné par la classe sur les 10 classes de CIFAR-10.

<!--en:0ce06c5c-->
## L'objectif conditionnel

<!--en:4f64c329-->
### Le critique conditionnel optimal

<!--en:54935a72-->
Soient des paires données-condition $(x, c) \sim p(x, c)$ tirées selon la loi conjointe des données, où $c$ peut être une étiquette de classe discrète, un plongement (embedding) textuel ou une image. Pour respecter la loi marginale $p(c)$ des conditions, nous échantillonnons $c \sim p(c)$ à partir des données réelles et générons $x' = G(z, c) \sim q(\cdot \mid c)$, ce qui induit la loi conjointe générée $q(x, c) = p(c)\,q(x \mid c)$. L'objectif conditionnel à perte logarithmique applique la formulation binaire classique à perte logarithmique (:numref:`sec_basic_gan`) aux paires $(x, c)$ :

<!--en:20a56e03-->
Comme l'optimisation ponctuelle par rapport à $D(x, c)$ est identique au développement non conditionnel sur l'espace produit $\mathcal{X} \times \mathcal{C}$, le critique conditionnel optimal est le log-rapport des densités conjointes, dont la marginale commune $p(c)$ s'élimine :

<!--en:f356be1b-->
Ainsi, pour chaque condition $c$, le critique optimal calcule le log-rapport de densités entre les lois conditionnelles $p(\cdot \mid c)$ et $q(\cdot \mid c)$. En reportant $D^\star(x, c)$ dans l':eqref:`eq_gan_cond_V`, nous obtenons l'espérance de la divergence de Jensen–Shannon conditionnelle :

<!--en:c0b2e78e-->
Cette quantité atteint son minimum global $-2\log 2$ si et seulement si $q(\cdot \mid c) = p(\cdot \mid c)$ pour toute condition $c$ vérifiant $p(c) > 0$.

<!--en:6c81ef3a-->
### Adéquation conditionnelle face à l'adéquation marginale

<!--en:79313072-->
Faire coïncider chaque tranche conditionnelle $q(\cdot \mid c) = p(\cdot \mid c)$ est une exigence strictement plus forte que faire coïncider la loi marginale des images $q(x) = p(x)$. Supposons par exemple qu'un générateur sur CIFAR-10 produise des images réalistes mais décale cycliquement toutes les étiquettes de classe ($q(\cdot \mid c) = p(\cdot \mid c + 1)$). Comme les 10 classes ont la même probabilité a priori $p(c) = 1/10$, sa loi marginale d'images $q(x)$ coïncide exactement avec $p(x)$, atteignant la divergence non conditionnelle minimale $\mathrm{JS}(p(x), q(x)) = 0$. Dans l'objectif conditionnel de l':eqref:`eq_gan_cond_value`, en revanche, chaque tranche est comparée à une classe erronée ($\mathrm{JS}(p(\cdot \mid c), p(\cdot \mid c+1)) \approx \log 2$), ce qui conduit à une divergence conditionnelle quasi maximale (exercice :exref:`ex_conditional-verify-decomposition-eqref-eq`).

<!--en:8e6a9bfe-->
Inversement, notons que chaque condition $c$ est pondérée par sa fréquence a priori $p(c)$ dans l':eqref:`eq_gan_cond_value` : une condition rare de probabilité $p(c) = \epsilon$ contribue au plus pour $2\epsilon \log 2$ à l'objectif, si bien que les jeux de données déséquilibrés requièrent souvent un échantillonnage équilibré entre classes afin d'éviter que le générateur n'ignore les classes rares.

<!--en:e71cd5ff-->
## Architectures de conditionnement

<!--en:b4a755be-->
### Trois mécanismes de conditionnement

<!--en:1489fc3c-->
La :numref:`fig_gan_conditioning` illustre les trois principaux moyens d'injecter une condition $c$ dans un générateur ou un discriminateur :

<!--en:2cac0d6b-->
1. La *concaténation* :cite:`Mirza.Osindero.2014` projette $c$ en un vecteur de plongement $e_c$ et le concatène au vecteur latent $z$ (ou le diffuse spatialement avant de le concaténer aux cartes de caractéristiques).

<!--en:f9729191-->
2. La *modulation de caractéristiques* met à l'échelle et décale chaque canal d'une carte de caractéristiques intermédiaire $h$ au moyen de fonctions apprises de $c$ : $a(c) \odot h + b(c)$. Lorsque $h$ est préalablement normalisée, on obtient la *normalisation par lots conditionnelle* :cite:`De-Vries.Strub.Mary.ea.2017,Brock.Donahue.Simonyan.2019` (ou AdaIN / FiLM), qui injecte la condition à chaque résolution du générateur.

<!--en:6a3fc184-->
3. La *tête de discriminateur à projection* :cite:`Miyato.Koyama.2018` calcule le produit scalaire entre un plongement de classe $e_c$ et le vecteur de caractéristiques agrégé $\phi(x)$ du discriminateur, puis lui ajoute un score non conditionnel $\psi_0(x)$.

<!--en:bd62b65d-->
![Trois mécanismes de conditionnement pour les GAN. À gauche : la concaténation accole un plongement $e_c$ à l'entrée ou à la carte de caractéristiques. Au milieu : la modulation de caractéristiques applique par canal une mise à l'échelle et un décalage dépendant de la condition, $a(c) \odot h + b(c)$. À droite : la tête de discriminateur à projection calcule $e_c^\top \phi(x) + \psi_0(x)$.](../img/mdl-gan-conditioning.svg)

<!--en:fb0a902f-->
Ci-dessous, nous implémentons `Modulate` à l'aide de tables de plongement de mise à l'échelle et de décalage par classe initialisées à $a(c) = 1$ et $b(c) = 0$ (la transformation identité), puis nous vérifions qu'un pas de gradient sur la classe 3 ne met à jour que la ligne 3 des tables de plongement.

<!--en:2a668a57-->
Avant d'exécuter la couche, nous pouvons prédire deux propriétés. À l'initialisation, la sortie doit être égale à l'entrée, quelle que soit la classe. En outre, un pas de gradient sur un lot ne sollicitant que la classe 3 (chat, dans l'ordre CIFAR-10 utilisé ci-dessous) doit modifier uniquement la ligne 3 de chaque table et aucune autre, car une lecture dans une table de plongement ne rétropropage le gradient qu'aux lignes consultées. La vérification effectue un tel pas vers la cible jouet $2h + 1$.

<!--en:d4edd026-->
### Établissement de la tête de projection par la règle de Bayes

<!--en:d143b536-->
En appliquant la règle de Bayes $p(x \mid c) = p(c \mid x)p(x)/p(c)$ au numérateur et au dénominateur de l':eqref:`eq_gan_cond_dstar` (avec la loi a priori commune $p(c)$), le critique conditionnel optimal se décompose en deux termes :

<!--en:aaed50b8-->
Le premier terme mesure l'*alignement de classe* (le log-rapport des lois a posteriori de classe réelle et générée en $x$), tandis que le second mesure le *réalisme non conditionnel de l'échantillon*. Si nous modélisons ces deux lois a posteriori de classe comme des classifieurs softmax partageant une même représentation $\phi(x)$, à savoir $p(c \mid x) \propto \exp(u_c^\top \phi(x))$ et $q(c \mid x) \propto \exp(w_c^\top \phi(x))$, leur log-rapport s'écrit $(u_c - w_c)^\top \phi(x)$ à une différence de log-fonctions de partition près, indépendante de $c$. En absorbant cette différence de log-partition ainsi que $\log(p(x)/q(x))$ dans une unique tête scalaire $\psi_0(x)$ et en posant $e_c = u_c - w_c$, nous obtenons le *discriminateur à projection* proposé par :citet:`Miyato.Koyama.2018` (exercice :exref:`ex_conditional-projection-derivation-modeled-both` ; à comparer avec le GAN à classifieur auxiliaire de l'exercice :exref:`ex_conditional-auxiliary-classifier-bias`) :

<!--en:c8f97d50-->
## Génération conditionnée par la classe sur CIFAR-10

<!--en:5170f39f-->
Nous entraînons à présent un générateur conditionné par la classe sur les 50 000 images d'entraînement étiquetées de taille $32 \times 32$ de CIFAR-10 (5000 par classe, chargées via `d2l.load_cifar10_arrays`).

<!--en:51e47f10-->
### Générateur conditionnel et critique à projection

<!--en:07c14769-->
Nous étendons `d2l.Generator` et `d2l.Discriminator` (:numref:`sec_dcgan`) à la résolution $32 \times 32$ :

<!--en:f811f55b-->
- `CondGenerator` transmet un plongement de classe 64D de variance unitaire, diffusé à la forme $4 \times 4 \times 64$, dans l'emplacement d'entrée `extra` du générateur (l'exercice :exref:`ex_conditional-modulated-generator` compare cette concaténation en entrée à des couches `Modulate` placées dans chaque bloc).

<!--en:6221a3fa-->
- `ProjectionCritic` somme spatialement la carte de caractéristiques $4 \times 4$ `self.phi(x)` afin d'obtenir $\phi(x)$ et évalue $e_c^\top \phi(x) + \psi_0(\phi(x))$ (:eqref:`eq_gan_cond_projection`), en initialisant $e_c = 0$ pour que le critique démarre comme un discriminateur non conditionnel.

<!--en:6a749dc1-->
L'initialiseur par défaut de `nnx.Embed` tire des coefficients d'écart-type égal à l'inverse de la racine carrée de la dimension de plongement, soit un huitième ici ; le code demande donc explicitement une variance unitaire.

<!--en:a72af257-->
`ProjectionCritic` implémente l':eqref:`eq_gan_cond_projection`. La méthode `phi` de la classe de base renvoie la carte de caractéristiques $4 \times 4$ après la convolution de mélange ; la sommer sur les positions spatiales fournit $\phi(x)$. Une tête linéaire appliquée à $\phi(x)$ calcule $\psi_0(x)$ et remplace la tête de base, qui lisait la carte aplatie, tandis qu'une table stocke un plongement $e_c$ par classe. Cette table étant initialisée à zéro, le critique démarre comme un critique non conditionnel et apprend le terme d'étiquette à partir des données.

<!--en:9d02a473-->
### Entraînement par paires de même classe

<!--en:5d6ec6c9-->
Nous entraînons les réseaux avec `d2l.train_r3gan` (:numref:`sec_dcgan`) pendant 15 000 pas avec une taille du lot de 128 et un poids de pénalité de gradient $\gamma = 0.5$. Dans chaque mini-lot, les images générées sont conditionnées sur les étiquettes de classe exactes $y$ du mini-lot réel, de sorte que la perte d'appariement relativiste $\log \sigma(D(x, c) - D(x', c))$ compare systématiquement une image réelle et une image générée appartenant à la *même* classe $c$. Notons que, les comparaisons s'effectuant exclusivement à l'intérieur d'une même classe, $D(x, c)$ est invariant par translation à une constante additive indépendante $\zeta_c$ près par classe (exercice :exref:`ex_conditional-critic-classifier`) ; l'exactitude de classement par paires hors échantillon enregistrée $\hat P(D(x, c) > D(x', c))$ sur 512 paires de test est invariante à ces décalages par classe.

<!--en:d32ff5a8-->
Nous moyennons les journaux d'entraînement sur les 5000 derniers pas, ainsi que l'exactitude par paires sur les 2000 premiers pas.

<!--en:27fd4e53-->
Le tracé des trajectoires complètes de `loss_D`, `loss_G` et de l'exactitude hors échantillon `accuracy` sur l'ensemble des 15 000 pas montre à quelle vitesse le critique à projection et le générateur conditionnel se stabilisent dans un régime d'équilibre :

<!--en:4d181d02-->
Après un régime transitoire initial, la perte d'appariement du critique se stabilise autour de $0.52$ (en dessous de $\log 2 \approx 0.69$) et l'exactitude de classement sur des paires de test de même classe s'établit autour de $0.80$.

<!--en:99eed541-->
### Échantillons conditionnés par la classe

<!--en:04f38785-->
Ci-dessous, nous générons 9 échantillons pour chacune des 10 classes de CIFAR-10 à partir de `ema_G`.

<!--en:48639466-->
Chaque panneau $3 \times 3$ reflète les caractéristiques visuelles de la classe demandée (par exemple des ciels et plans d'eau bleus pour les avions et les navires, un feuillage vert pour les grenouilles et les cerfs, ou un arrière-plan routier pour les automobiles et les camions) tout en faisant varier la pose et les couleurs sur les 9 tirages latents.

<!--en:cb526ed2-->
## Évaluation d'un générateur conditionnel

<!--en:64c5d380-->
Un générateur conditionnel peut échouer selon trois axes distincts :

<!--en:7056caee-->
1. *Classe erronée* (mauvais alignement avec la condition),

<!--en:d2f76664-->
2. *Images irréalistes* (faible fidélité des échantillons), ou

<!--en:f6058389-->
3. *Manque de diversité intra-classe* (abandon de modes à l'intérieur de chaque classe).

<!--en:78fb2bb0-->
Comme le résume le :numref:`tab_gan_cond_failures`, aucune métrique unique ne capte simultanément ces trois modes de défaillance. Nous combinons donc un *classifieur arbitre* (mesurant l'alignement de classe) avec des distances marginales dans l'espace des caractéristiques (FD et $\mathrm{MMD}^2$) ainsi qu'avec la précision et le rappel des $K$ plus proches voisins *par classe*.

<!--en:facee8cb-->
:Sensibilité des métriques d'évaluation aux modes de défaillance de la génération conditionnelle.

<!--en:d36f18a9-->
| mode de défaillance | alignement de classe | FD marginale, $\mathrm{MMD}^2$ | précision par classe | rappel par classe |

<!--en:230c9e5b-->
| classe erronée | détecte | aveugle | détecte | détecte |

<!--en:1c44a041-->
| faible fidélité d'image | partiel | détecte | détecte | partiel |

<!--en:a8524791-->
| faible diversité intra-classe | aveugle (peut récompenser) | détecte | aveugle (peut récompenser) | détecte |

<!--en:bab203cd-->
### Classifieur arbitre et alignement de classe

<!--en:1eb61772-->
Nous entraînons le classifieur CIFAR-10 à 3 blocs `d2l.FeatureCNN` (:numref:`sec_dcgan`) pendant 15 époques en guise d'arbitre indépendant (atteignant $\sim 78\%$ d'exactitude en test) et exploitons à la fois ses prédictions de classe et son avant-dernière couche de caractéristiques à 128 dimensions (128D).

<!--en:917af285-->
Nous générons 500 images par classe à l'aide de `ema_G` et comparons l'exactitude de classification de l'arbitre sur les images générées – appelée *alignement* – à son exactitude sur les images de test réelles de chaque classe.

<!--en:20f4dc22-->
La mise en tableau de `align` en regard de l'exactitude `cls_acc` de l'arbitre sur les images de test réelles pour chacune des 10 classes montre dans quelle mesure `ema_G` respecte l'étiquette de classe demandée :

<!--en:7c9f67de-->
L'alignement de classe moyen sur les 10 classes s'établit à $0.72\text{--}0.74$, soit seulement $4\text{--}6$ points de pourcentage en dessous de l'exactitude de l'arbitre sur les vraies images de test CIFAR-10 ($0.78$).

<!--en:3ae56a00-->
### Fidélité et diversité intra-classe

<!--en:d855dd35-->
Ensuite, nous scindons les 1000 images de test par classe en un ensemble de référence de 500 images (`f_real`) et un ensemble témoin réel de 500 images (`f_real2`), puis nous calculons la FD et la $\mathrm{MMD}^2$ marginales (`d2l.fid_score`, `d2l.kid_score`) ainsi que la précision et le rappel $K$-NN par classe (`d2l.precision_recall` avec $K = 3$).

<!--en:985d3d63-->
Comparons maintenant la distance marginale entre caractéristiques (`d2l.fid_score`) et la MMD au carré (`d2l.kid_score`) par rapport à l'ensemble de référence `f_real` pour le témoin réel de test `f_real2` et pour deux tirages générés (`f_gen`, `f_gen2`), tout en vérifiant la proportion `out_of_range` de valeurs brutes de pixels hors plage :

<!--en:08ac7b78-->
En FD, l'ensemble généré se situe dix à douze fois plus loin de la référence que le témoin réel, et le second tirage déplace la FD de moins d'un dixième : cet écart est donc imputable au générateur et non aux fluctuations du tirage. En $\mathrm{MMD}^2$, le témoin réel est nul au bruit d'échantillonnage près tandis que l'ensemble généré se situe autour de 0,11. Environ une valeur brute sur cent sort de $[-1, 1]$ avant écrêtage, de sorte que cet écrêtage modifie très peu de pixels et ne masque presque rien.

<!--en:fc910fb2-->
Ces distances condensent tous les écarts en un seul nombre. La précision et le rappel par classe distinguent deux types d'écarts : les images générées qui ne ressemblent à aucune image réelle de leur classe, et les images réelles qui ne ressemblent à aucune image générée. Autour de chaque vecteur de caractéristiques, traçons une boule allant jusqu'à son troisième plus proche voisin au sein de son propre ensemble (:numref:`subsec_gan_precision_recall`). La *précision* est la fraction des images générées de la classe $c$ qui tombent dans au moins une boule réelle de la classe $c$, et le *rappel* est la fraction des images réelles de la classe $c$ qui tombent dans au moins une boule générée. La cellule calcule ces deux quantités pour chaque classe par rapport à la référence, affiche leur moyenne sur les classes ainsi que la classe la moins bien couverte, et termine par la variance intra-classe des caractéristiques, moyennée sur les caractéristiques et les classes.

<!--en:7d35c04e-->
La précision par classe est en réalité *plus élevée* sur les images générées ($0.90$) que sur le témoin réel ($0.85$), ce qui indique que les caractéristiques générées se logent bien à l'intérieur des amas réels de chaque classe ; à l'inverse, le rappel par classe est nettement inférieur ($0.58$ contre $0.83$, accompagné d'une variance intra-classe des caractéristiques réduite d'environ 20 %), montrant que le générateur se concentre près des modes de chaque classe au lieu d'en couvrir toute la diversité.

<!--en:5d356e2d-->
### Une référence de prototypes proches du centroïde

<!--en:7f22bbd9-->
Pour comprendre pourquoi un fort alignement et une haute précision peuvent masquer un manque de diversité, nous construisons une *référence par prototypes* en sélectionnant, dans chaque classe, les 100 images du témoin réel dont les caractéristiques sont les plus proches du centroïde de leur classe, puis nous les comparons à 100 images aléatoires du témoin réel et à 100 images générées par classe.

<!--en:230c5340-->
Comme prévu dans le :numref:`tab_gan_cond_failures`, les prototypes les plus proches du centroïde atteignent un alignement quasi parfait (environ $0.9$, supérieur à celui d'images réelles aléatoires) et une excellente précision (environ $0.97$), mais souffrent d'un rappel fortement dégradé (moins de $0.4$ contre environ $0.85$) et d'une FD détériorée (environ $3$ contre $0.43$) parce que leur covariance de caractéristiques est artificiellement contractée. L'*astuce de troncature* de BigGAN échange délibérément du rappel contre davantage de précision et d'alignement en tronquant la loi latente $z$ vers zéro (exercice :exref:`ex_conditional-biggan-s-truncation-trick`).

<!--en:30ac03ff-->
## Résumé

<!--en:52809c78-->
Conditionner conjointement le générateur $G(z, c)$ et le critique $D(x, c)$ sur $c \sim p(c)$ conduit au critique optimal par tranche $D^\star(x, c) = \log(p(x \mid c)/q(x \mid c))$ et minimise la divergence conditionnelle espérée $\mathbb{E}_{c \sim p(c)}[2\,\mathrm{JS}(p(\cdot \mid c), q(\cdot \mid c))] - 2\log 2$. L'application de la règle de Bayes décompose $D^\star(x, c)$ en un terme d'alignement de classe $\log(p(c \mid x)/q(c \mid x))$ et un terme de réalisme non conditionnel $\log(p(x)/q(x))$, ce qui motive la tête de discriminateur à projection $D(x, c) = e_c^\top \phi(x) + \psi_0(x)$ :cite:`Miyato.Koyama.2018`. Évaluer un générateur conditionnel impose de dissocier l'alignement avec la condition (au moyen d'un classifieur arbitre indépendant), la fidélité des échantillons (précision par classe) et la diversité intra-classe (rappel par classe et distances entre caractéristiques). En l'absence de métrique de rappel, un générateur qui n'émet que des prototypes canoniques de chaque classe peut obtenir un excellent alignement au sens du classifieur et une précision élevée tout en effondrant la diversité intra-classe.

<!--en:2294243a-->
## Exercices

<!--en:db791930-->
1. [code] **Deux tranches gaussiennes de densités connues.** Soit $c \in \{1, 2\}$ équiprobable avec $p(\cdot \mid 1) = \mathcal{N}(-2, 1)$ et $p(\cdot \mid 2) = \mathcal{N}(2, 1)$, et supposons $q(\cdot \mid 1) = \mathcal{N}(0, 1)$ tandis que $q(\cdot \mid 2) = \mathcal{N}(2, 1)$.
    1. Calculez la valeur théorique de l':eqref:`eq_gan_cond_value` par quadrature numérique 1D.
    1. Entraînez un petit critique MLP sur $(x, \text{one\_hot}(c))$ pour maximiser l':eqref:`eq_gan_cond_V`, vérifiez que son objectif à convergence coïncide avec (a) et tracez $D(x, c)$ en regard du log-rapport exact des densités de l':eqref:`eq_gan_cond_dstar` sur les deux tranches.
    1. Supposons maintenant que le générateur permute les deux classes : $q(\cdot \mid 1) = \mathcal{N}(2, 1)$ et $q(\cdot \mid 2) = \mathcal{N}(-2, 1)$. Calculez à la fois la valeur conditionnelle de l':eqref:`eq_gan_cond_value` et la valeur marginale non conditionnelle (en ignorant $c$), puis vérifiez ces résultats par l'entraînement.
   :exlabel:`ex_conditional-verify-decomposition-eqref-eq`

<!--en:7d7c767b-->
1. **Expressivité de la tête de discriminateur à projection.** L'établissement de l':eqref:`eq_gan_cond_projection` supposait une carte de caractéristiques $\phi(x)$ partagée par $p(c \mid x)$ et $q(c \mid x)$.
    1. Si $p(c \mid x) \propto \exp(u_c^\top \phi_p(x))$ et $q(c \mid x) \propto \exp(w_c^\top \phi_q(x))$ emploient des cartes de caractéristiques distinctes, montrez que le critique optimal résultant conserve la forme à projection de l':eqref:`eq_gan_cond_projection` sur le vecteur de caractéristiques concaténé $(\phi_p(x), \phi_q(x))$.
    1. Pour $K$ classes discrètes, montrez que *toute* fonction $D(x, c)$ peut s'écrire sous la forme $e_c^\top \phi(x) + \psi_0(x)$ dès que $\dim(\phi(x)) \geq K$.
   :exlabel:`ex_conditional-projection-derivation-modeled-both`

<!--en:ef429280-->
1. [short-code] **Utilisation du critique à projection comme classifieur.** Le critique à projection entraîné `net_D` attribue dix scores $S_{ic} = D(x_i, c)$ à chaque image $x_i$.
    1. À l'aide de l':eqref:`eq_gan_cond_bayes`, exprimez $D^\star(x, c) - D^\star(x, c')$ en fonction de $p(c \mid x)$ et de $q(c \mid x)$. Pourquoi $\arg\max_c D^\star(x, c)$ diffère-t-il du classifieur de Bayes $\arg\max_c p(c \mid x)$ ?
    1. Comme l'appariement de même classe laisse subsister un décalage arbitraire $\zeta_c$ par classe dans $D(x, c)$, estimez $\hat\zeta_c$ par le score moyen du critique sur les images générées de la classe $c$, puis comparez l'exactitude de classification sur `test_X` de la règle brute $\arg\max_c S_{ic}$ à celle corrigée du décalage $\arg\max_c (S_{ic} - \hat\zeta_c)$.
    1. Pourquoi l'exactitude du critique corrigé du décalage doit-elle tendre vers celle d'un tirage aléatoire uniforme ($1/10$) lorsque $q(\cdot \mid c) \to p(\cdot \mid c)$ ?
   :exlabel:`ex_conditional-critic-classifier`

<!--en:26eefb5b-->
1. [code] **Générateur modulé face à la concaténation en entrée.** ● Construisez un générateur conditionnel dans lequel l'information de classe est injectée par une couche `Modulate` après chaque bloc convolutif plutôt que par concaténation en entrée.
    1. À l'initialisation ($a(c) = 1, b(c) = 0$), la sortie du générateur modulé est indépendante de $c$. Décrivez comment des gradients non nuls par rapport à $a(c)$ et $b(c)$ apparaissent dès le premier pas du générateur à partir du critique à projection.
    1. Entraînez le générateur modulé ainsi que `CondGenerator` pendant 4000 pas sur deux graines aléatoires chacun, puis comparez leur alignement de classe moyen et leur rappel par classe.
   :exlabel:`ex_conditional-modulated-generator`

<!--en:a6b90c4f-->
1. [code] **L'astuce de troncature et le compromis précision-rappel.** L'astuce de troncature :cite:`Brock.Donahue.Simonyan.2019` échantillonne chaque coordonnée latente selon une loi normale centrée réduite tronquée à $[-\tau, \tau]$.
    1. Pour un vecteur latent à 100 dimensions (100D) et $\tau \in \{0.5, 1, 2\}$, calculez l'espérance de la norme au carré $\mathbb{E}[\|z\|^2]$ sous échantillonnage tronqué et comparez-la à $\mathbb{E}[\|z\|^2] = 100$ durant l'entraînement.
    1. Évaluez `ema_G` sous échantillonnage tronqué pour $\tau \in \{0.5, 1, 2, \infty\}$ et relevez l'alignement de classe, la précision et le rappel par classe ainsi que la FD par rapport à `f_real`. Vérifiez que diminuer $\tau$ échange du rappel contre un meilleur alignement et une précision accrue, rapprochant le générateur du régime de prototypes proches du centroïde.

   *Adapté de Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), exercice 15.6.*
   :exlabel:`ex_conditional-biggan-s-truncation-trick`

<!--en:42930edb-->
1. **Biais du GAN à classifieur auxiliaire (AC-GAN).** ● Un modèle AC-GAN :cite:`Odena.Olah.Shlens.2017` entraîne un classifieur auxiliaire $C(c \mid x)$ et ajoute l'entropie croisée $-\mathbb{E}_{c \sim p(c), x \sim q(\cdot \mid c)}[\log C(c \mid x)]$ à la perte du générateur.
    1. Montrez que cette perte auxiliaire du générateur est égale à

       $$\mathbb{E}_{x \sim q}\Big[H\big(q(\cdot \mid x)\big) + D_{\textrm{KL}}\big(q(\cdot \mid x) \,\|\, C(\cdot \mid x)\big)\Big].$$

    1. Lorsque $C(c \mid x) = p(c \mid x)$ et que les classes se chevauchent ($H(p(\cdot \mid x)) > 0$), expliquez pourquoi la minimisation de ce terme incite le générateur à éviter les régions de chevauchement de la loi des données, réduisant ainsi la diversité intra-classe par rapport au discriminateur à projection (:eqref:`eq_gan_cond_bayes`).
   :exlabel:`ex_conditional-auxiliary-classifier-bias`

<!--en:042792e0-->
[Discussions](https://d2l.discourse.group/t/36813)

<!--en:909a12ea-->
Génération conditionnelle et discriminateurs à projection<br>**jeu minimax conditionnel · divergence JS par tranche · modulation de caractéristiques · tête de projection de Miyato-Koyama · évaluation alignement contre diversité**

<!--en:fb5c23a8-->
::: {.slide title="Pourquoi un GAN non conditionnel ne peut pas obéir à une classe"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:bfaa8ce0-->
Les générateurs non conditionnels tirent des échantillons aléatoires selon la loi marginale des images $p(x)$ sans aucun mécanisme permettant de demander une classe particulière $c$ (p. ex. *« oiseau »* ou *« navire »*), une légende textuelle ou une image source :

<!--en:6bf88dcc-->
- **Adéquation marginale $\neq$ alignement conditionnel :** si un générateur CIFAR-10 à 10 classes produit des images réalistes mais décale cycliquement chaque étiquette : $q(x \mid c) = p(x \mid c + 1 \bmod 10)$.

<!--en:3611b1b4-->
- Comme les $10$ classes ont la même probabilité a priori $p(c) = \frac{1}{10}$, sa loi marginale $q(x) = \sum_c p(c)q(x \mid c) = p(x)$ épouse **parfaitement** les données ($\mathrm{JS}(p(x), q(x)) = 0$), alors même que chaque requête de classe renvoie le mauvais objet.

<!--en:2cd9bbb1-->
- **Solution (Mirza et Osindero, 2014) :** fournir la condition $c$ **à la fois** au générateur $G(z, c)$ et au discriminateur $D(x, c)$.

<!--en:bd9fbf4b-->
::: {.slide title="Le jeu minimax conditionnel sur les paires (x, c)"}

<!--en:9d5e7bff-->
[Formulation et critique optimal]{.kicker}

<!--en:5bccc0d5-->
- **Paires conjointes réelles face aux paires générées :** comparaison des paires réelles $(x, c) \sim p(x, c)$ aux paires générées où $c \sim p(c)$ est tirée selon la marginale réelle et $x' = G(z, c) \sim q(\cdot \mid c)$.

<!--en:403e39c7-->
- **Simplification de la loi a priori commune $p(c)$ :** l'optimisation ponctuelle sur $\mathcal{X} \times \mathcal{C}$ élimine $p(c)$ au numérateur et au dénominateur, restituant le log-rapport exact des densités par tranche.

<!--en:2e5f5ca0-->
::: {.slide title="Divergence JS conditionnelle espérée et classes rares"}

<!--en:78372514-->
[Valeur en population et déséquilibre de classes]{.kicker}

<!--en:f6117c1e-->
- **Un jeu indépendant par tranche de condition $c$ :** atteint le minimum global $-2\log 2$ si et seulement si $q(\cdot \mid c) = p(\cdot \mid c)$ pour tout $c$ vérifiant $p(c) > 0$ (détectant immédiatement tout décalage cyclique des étiquettes).

<!--en:31399d60-->
- **Écueil des classes rares :** la tranche $c$ étant pondérée par $p(c)$, une classe rare de probabilité $p(c) = 10^{-3}$ contribue au plus pour $0.0014$ nats, ce qui motive un échantillonnage de mini-lots équilibré entre classes.

<!--en:85134e03-->
::: {.slide title="Trois mécanismes architecturaux de conditionnement"}

<!--en:cbef823d-->
[Conditionnement du générateur et du critique]{.kicker}

<!--en:7a360cf7-->
1. **Concaténation (Mirza et Osindero, 2014) :** plonger $c \mapsto e_c$ et concaténer au vecteur latent $z$, ou diffuser sur les cartes de caractéristiques spatiales (p. ex. $4 \times 4 \times d_e$).

<!--en:102e4b8e-->
2. **Modulation de caractéristiques (BatchNorm conditionnelle / AdaIN / FiLM) :** appliquer par canal une mise à l'échelle et un décalage $a(c) \odot h + b(c)$ dépendant de la condition après les convolutions du générateur.

<!--en:d6aed7b0-->
3. **Tête de discriminateur à projection (Miyato et Koyama, 2018) :** calculer le produit scalaire $e_c^\top \phi(x) + \psi_0(x)$ entre un plongement de classe $e_c$ et le vecteur de caractéristiques agrégé $\phi(x)$ du critique.

<!--en:f3f7d2da-->
::: {.slide title="Couche de modulation de caractéristiques par canal"}

<!--en:c3a5cd44-->
[Initialisation identité et gradients creux]{.kicker}

<!--en:9f6973f1-->
`Modulate` stocke des tables de plongement d'échelle $a(c)$ et de décalage $b(c)$ par classe, initialisées à la transformation identité $a(c) = \mathbf{1}, b(c) = \mathbf{0}$. Comme une lecture de plongement ne rétropropage le gradient qu'aux lignes lues dans le mini-lot, un pas sur la classe $3$ ne met à jour que la ligne $3$ :

<!--en:d2f8e103-->
::: {.slide title="Établir la tête de projection par la règle de Bayes"}

<!--en:ce3837d9-->
[Décomposition de Miyato et Koyama]{.kicker}

<!--en:9f4a3cb5-->
- **Décomposition additive :** la règle de Bayes scinde le log-rapport conditionnel en **alignement de classe** $\log(p(c \mid x)/q(c \mid x))$ et **réalisme non conditionnel** $\log(p(x)/q(x))$.

<!--en:4ea7dc66-->
- **Tête par produit scalaire (Miyato et Koyama, 2018) :** modéliser $p(c \mid x)$ et $q(c \mid x)$ par des classifieurs softmax sur les caractéristiques $\phi(x)$ du critique rend leur log-rapport linéaire en $\phi(x)$ avec le plongement de classe $e_c = u_c - w_c$.

<!--en:0d6fb44b-->
::: {.slide title="Discriminateur à projection contre classifieur auxiliaire"}

<!--en:18c987fe-->
[Pourquoi ne pas forcer une entropie de classe faible ?]{.kicker}

<!--en:a9c3c324-->
- **Biais de réduction d'entropie du modèle AC-GAN (Odena et al., 2017) :** minimiser $H(q(\cdot \mid x'))$ pénalise le générateur lorsqu'il place des échantillons là où les vraies classes se chevauchent ($H(p(\cdot \mid x)) > 0$), contractant la diversité intra-classe vers des prototypes canoniques exagérés.

<!--en:1e6c7fcd-->
- **Critique à projection sans biais :** estime $\log(p(c \mid x)/q(c \mid x))$, qui s'annule en $q(\cdot \mid c) = p(\cdot \mid c)$ sans forcer l'entropie conditionnelle à s'annuler.

<!--en:3c373d43-->
::: {.slide title="Implémenter CondGenerator et ProjectionCritic"}

<!--en:2dc21d1a-->
[Architecture de base CIFAR-10 32×32]{.kicker}

<!--en:79229161-->
::: {.slide title="Implémenter CondGenerator et ProjectionCritic (suite)"}

<!--en:2dc21d1a-2-->
[Architecture de base CIFAR-10 32×32]{.kicker}

<!--en:0ddda4d5-->
Vérification des dimensions : le générateur transforme des vecteurs latents à 100 dimensions et des étiquettes en images RVB $32 \times 32$, et le critique renvoie un score par image :

<!--en:085ecbfa-->
::: {.slide title="Appariement relativiste de même classe sur CIFAR-10"}

<!--en:0dd06fbe-->
[Protocole d'entraînement et invariance par décalage]{.kicker}

<!--en:bc23c4d9-->
Entraînement de `CondGenerator` et `ProjectionCritic` sur $50{,}000$ images CIFAR-10 ($32 \times 32$) pendant $15{,}000$ pas via `train_r3gan` (taille du lot $128$, $\gamma = 0.5$), en appariant chaque image réelle à une image générée de la **même classe $c$** :

<!--en:2d66ed17-->
- **Perte d'appariement de même classe :** $-\mathbb{E}_{c}[\log \sigma(D(x, c) - D(x', c))]$ se stabilise près de $0.52$ (sous $\log 2 \approx 0.69$), avec une exactitude de classement hors échantillon de même classe autour de $0.80$.

<!--en:a8e9e47a-->
- **Invariance par décalage propre à chaque classe :** comme les comparaisons n'ont lieu qu'au sein de chaque classe $c$, translater $D(x, c) \mapsto D(x, c) + \zeta_c$ d'une constante arbitraire $\zeta_c$ dépendant de la classe laisse la perte d'appariement inchangée.

<!--en:8ac61b3d-->
::: {.slide title="Échantillons CIFAR-10 conditionnés par la classe"}

<!--en:251414b2-->
[Visualisation des 10 classes demandées]{.kicker}

<!--en:f92e0b4b-->
Génération de $9$ tirages latents aléatoires pour chacune des $10$ classes CIFAR-10 demandées à partir du générateur à moyenne mobile exponentielle `ema_G` :

<!--en:e5968fe0-->
::: {.slide title="Trois axes de défaillance orthogonaux à l'évaluation"}

<!--en:f7ca5205-->
[Taxonomie d'évaluation]{.kicker}

<!--en:fa42de42-->
- **Axe 1 : classe erronée ($q(\cdot \mid c) = p(\cdot \mid c')$) :** détectée immédiatement par un **classifieur arbitre** indépendant, alors que la distance de Fréchet marginale (FD) et la $\mathrm{MMD}^2$ y sont totalement aveugles si le mélange marginal coïncide.

<!--en:b32225f8-->
- **Axe 2 : faible fidélité d'échantillon (flou / artefacts) :** détectée par la **FD marginale** et la **précision des $K$ plus proches voisins par classe**.

<!--en:8e3ffc59-->
- **Axe 3 : faible diversité intra-classe (effondrement sur des prototypes) :** l'exactitude de l'arbitre et la précision *récompensent* en réalité les prototypes canoniques ; le **rappel des $K$ plus proches voisins par classe** est indispensable pour déceler l'abandon de modes au sein de la classe $c$.

<!--en:69c92dd6-->
::: {.slide title="Mesurer l'alignement de classe avec un CNN arbitre" layout="tall-output"}

<!--en:5c465d26-->
[Axe 1 : alignement avec la condition]{.kicker}

<!--en:fcb77a4b-->
Entraînement du classifieur CIFAR-10 à 3 blocs `FeatureCNN` (avec retournements horizontaux et décalages de 4 pixels) pendant $15$ époques comme arbitre indépendant ($78\%$ d'exactitude en test) et évaluation de son exactitude sur $500$ images générées par classe :

<!--en:a484acf4-->
- **Proximité avec les photographies réelles :** l'alignement moyen sur les $10$ classes atteint **$0.72\text{--}0.74$**, soit seulement $4\text{--}6$ points de pourcentage sous l'exactitude de l'arbitre sur les images de test CIFAR-10 réelles ($0.78$).

<!--en:1c353cef-->
- Tant sur les images réelles que générées, *chat* ($0.51\text{--}0.58$) est la classe la plus difficile et *automobile/navire/camion* ($\ge 0.79$) figurent parmi les plus faciles.

<!--en:c71b18e0-->
::: {.slide title="Distances marginales de caractéristiques face au témoin réel"}

<!--en:c9b0e3eb-->
[Axe 2 : adéquation de la loi marginale]{.kicker}

<!--en:9614ffd7-->
La partition des $10{,}000$ images de test CIFAR-10 en un ensemble de référence de $5{,}000$ images (`f_real`, $500$ par classe) et un témoin réel de $5{,}000$ images (`f_real2`, $500$ par classe) étalonne les $5{,}000$ images générées dans l'espace de caractéristiques 128D de l'arbitre :

<!--en:1742ec37-->
- L'ensemble généré obtient $\mathrm{FD} \approx 1.6\text{--}2.0$ ($10\text{--}12\times$ le témoin réel à échantillon fini situé à $\approx 0.15$) et $\mathrm{MMD}^2 \approx 0.11$, un second tirage latent déplaçant la FD de $< 0.1$. Moins de $1\%$ des sorties brutes du générateur tombent hors de $[-1, 1]$ avant écrêtage.

<!--en:4d55e56d-->
::: {.slide title="Précision et rappel par classe sur CIFAR-10"}

<!--en:b25ff3f4-->
[Axe 3 : couverture intra-classe]{.kicker}

<!--en:c2033cd1-->
Calculer la précision et le rappel à 3 plus proches voisins (3-NN) **séparément au sein de chaque classe $c$** par rapport aux $500$ images de test de référence de la classe $c$ dissocie le réalisme individuel de la diversité intra-classe :

<!--en:934b30f2-->
- **Précision supérieure au témoin réel ($0.90$ contre $0.85$) :** les caractéristiques générées résident au cœur de haute densité de chaque amas de classe réel.

<!--en:c4c4d1ad-->
- **Rappel plus faible ($0.58$ contre $0.83$) et variance intra-classe réduite de $20\%$ :** environ $42\%$ des images de test réelles n'ont aucun voisin généré dans leur boule 3-NN, ce qui montre que le générateur se concentre près des modes canoniques au lieu de couvrir toute la diversité de chaque classe.

<!--en:7edc716d-->
::: {.slide title="Le piège des prototypes : l'alignement récompense l'effondrement"}

<!--en:5c23d9ff-->
[Référence par prototypes proches du centroïde]{.kicker}

<!--en:43892040-->
Pour prouver qu'un fort alignement au classifieur et une haute précision peuvent masquer un effondrement de la diversité, on construit une **référence par prototypes** en sélectionnant les $100$ images du témoin réel par classe les plus proches du centroïde des caractéristiques de leur classe :

<!--en:11111af9-->
**Le paradoxe des prototypes :** ne retenir que les $100$ images réelles les plus canoniques par classe porte l'**alignement de classe** à $\approx 0.9$ (surpassant des images réelles aléatoires à $\approx 0.8$) et la **précision** à $\approx 0.97$, tout en effondrant le **rappel** de $\approx 0.85 \to \approx 0.37$ et en dégradant la **FD** d'un facteur sept ($0.43 \to \approx 3$). L'*astuce de troncature* de BigGAN exploite délibérément ce compromis en tronquant $z \in [-\tau, \tau]$.

<!--en:ad79f5b3-->
::: {.slide title="Vérification des acquis : critiques conditionnels et métriques"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:3d0bf752-->
Questions de compréhension sur les architectures et l'évaluation des GAN conditionnels :

<!--en:31ef847f-->
1. **Comparer les scores du critique entre classes :** après un entraînement RpGAN par paires de même classe sur CIFAR-10, le critique à projection affiche un score moyen de $+4.2$ sur les chats réels et de $-1.5$ sur les camions réels. Cela signifie-t-il que le critique juge les chats plus réalistes que les camions ?

<!--en:4d23db7f-->
2. **Effet de la troncature latente ($\tau \downarrow$) :** l'astuce de troncature de BigGAN échantillonne chaque coordonnée latente selon une loi normale centrée réduite tronquée à $[-\tau, \tau]$. Lorsque $\tau$ diminue de $\infty$ vers $0.5$, dans quel sens évoluent l'alignement de classe, la précision par classe, le rappel par classe et la FD ?

<!--en:557b98b6-->
**Réponses :**

<!--en:bb8aa35a-->
1. **Non.** Comme l'appariement de même classe n'évalue que des différences $D(x, c) - D(x', c)$ au sein d'une même classe $c$, ajouter un décalage arbitraire $\zeta_c$ propre à chaque classe laisse l'objectif inchangé. Les scores de classes différentes ne partagent pas d'échelle commune.

<!--en:60d05002-->
2. Tronquer $z$ ramène les échantillons générés vers le centroïde de haute densité de chaque classe, imitant la **référence par prototypes proches du centroïde** : **l'alignement de classe et la précision augmentent**, tandis que **le rappel par classe chute** et que **la FD se dégrade (augmente)**.

<!--en:11d1870d-->
::: {.slide title="Vérification des acquis : critiques conditionnels et métriques (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:48824d90-->
3. **Utiliser le critique comme classifieur a posteriori :** pourquoi un critique conditionnel optimal corrigé du décalage $D^\star(x, c) = \log(p(x \mid c)/q(x \mid c))$ doit-il retomber à l'exactitude d'un tirage aléatoire ($1/10$) à mesure que le générateur converge ($q(\cdot \mid c) \to p(\cdot \mid c)$) ?

<!--en:23db34b8-->
**Réponse :**

<!--en:4e490368-->
3. D'après la règle de Bayes, $D^\star(x, c) - D^\star(x, c')$ $= \log \frac{p(c \mid x)}{p(c' \mid x)} - \log \frac{q(c \mid x)}{q(c' \mid x)}$. Lorsque $q(\cdot \mid c) \to p(\cdot \mid c)$, la loi a posteriori générée rejoint la vraie loi a posteriori et $D^\star(x, c) \to 0$ pour toute classe $c$.

<!--en:1c6494ff-->
::: {.slide title="Résumé : GAN conditionnels et évaluation"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:5f6d474b-->
| Composant / Métrique | Forme mathématique | Invariant clé ou angle mort | Rôle pratique dans les GAN conditionnels |

<!--en:ee7b7bc0-->
| **Jeu conditionnel à perte log** | $\max_D V = \mathbb{E}_c[2\,\mathrm{JS}(p(\cdot \mid c), q(\cdot \mid c))] - 2\log 2$ | Critique optimal $D^\star(x, c) = \log \frac{p(x \mid c)}{q(x \mid c)}$ | Aligne chaque tranche conditionnelle $q(\cdot \mid c) = p(\cdot \mid c)$ |

<!--en:3c33657f-->
| **Couche de modulation** | $\mathrm{Modulate}(h, c) = a(c) \odot h + b(c)$ | Init. $a = \mathbf{1}, b = \mathbf{0}$ (identité) ; gradients creux par ligne | Injecte classe, légende ou pas de temps à chaque bloc du générateur |

<!--en:807e8f79-->
| **Tête de critique à projection** | $D(x, c) = e_c^\top \phi(x) + \psi_0(x)$, $\;e_c = u_c - w_c$ | Déduite de $\log\frac{p(c \mid x)}{q(c \mid x)} + \log\frac{p(x)}{q(x)}$ | Critique conditionnel sans biais (évite le biais d'entropie AC-GAN) |

<!--en:f0a4cc2e-->
| **Appariement RpGAN de même classe** | $-\mathbb{E}_c[\log\sigma(D(x, c) - D(x', c))]$ | Invariant aux décalages par classe $D(x, c) + \zeta_c$ | Suivre l'exactitude par paires de test $\hat{P}(D(x,c) > D(x',c))$ |

<!--en:de48a264-->
| **Alignement arbitre et précision** | $\hat{P}(\text{referee}(G(z, c)) = c)$ et couverture par boules réelles 3-NN | Aveugle à l'effondrement intra-classe (favorise les prototypes) | Mesure le respect de la classe et le réalisme par échantillon |

<!--en:8f74ecf3-->
| **Rappel 3-NN par classe et FD** | Fraction du jeu de test réel de classe $c$ couverte par les boules générées | Sensible à la taille d'échantillon $n$ | Détecte l'abandon de modes intra-classe et l'effondrement sur prototypes |
