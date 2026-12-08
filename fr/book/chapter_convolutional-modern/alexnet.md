<!--en:166ede32-->
# AlexNet et les représentations d'images apprises

<!--en:9aae5d5b-->
À la :numref:`sec_lenet`, LeNet entraînait chaque étape de son pipeline, des filtres convolutifs jusqu'au classifieur final, de bout en bout à partir des pixels bruts. Pourtant, pendant les deux décennies qui ont suivi les résultats obtenus par LeCun en 1989, la vision par ordinateur dominante a séparé l'extraction de caractéristiques de la classification : des descripteurs conçus à la main tels que SIFT :cite:`Lowe.2004`, SURF :cite:`Bay.Tuytelaars.Van-Gool.2006`, HOG :cite:`Dalal.Triggs.2005` et les sacs de mots visuels :cite:`Sivic.Zisserman.2003` transformaient les pixels en vecteurs de caractéristiques fixes qui alimentaient ensuite un classifieur linéaire ou à noyau. Comme la perte d'entraînement ne mettait à jour que le classifieur et jamais les caractéristiques, les progrès reposaient sur l'ingénierie manuelle des caractéristiques.

<!--en:40e28344-->
Le tournant s'est produit lors du défi ImageNet de 2012 (1000 catégories d'objets évaluées selon l'*erreur top-5*, c'est-à-dire la proportion d'images de validation dont la vraie étiquette ne figure pas parmi les cinq premières prédictions du modèle). *AlexNet* :cite:`Krizhevsky.Sutskever.Hinton.2012` a entraîné de bout en bout un réseau convolutif à huit couches sur les pixels bruts. Sa soumission au concours, un ensemble de sept réseaux de ce type, a fait chuter d'un seul bond l'erreur top-5 de 26,2 % (pour le meilleur pipeline conçu à la main) à 15,3 %, et un seul réseau atteignait déjà environ 18 %. Sur le plan architectural, AlexNet est un LeNet passé à l'échelle ; son triomphe soudain renvoie donc directement à trois catalyseurs qui ont convergé en 2012 : un jeu de données étiqueté d'un million d'images (ImageNet), des GPU assez rapides pour entraîner des dizaines de millions de poids en quelques jours plutôt qu'en plusieurs mois, et des pratiques de modélisation déterminantes (activations ReLU, dropout et augmentation de données) qui ont rendu les réseaux profonds entraînables et résistants à la mémorisation.

<!--en:b4c8f338-->
## Caractéristiques apprises, données et matériel

<!--en:fd231cf1-->
Qu'a découvert la rétropropagation sur ImageNet qui avait échappé aux descripteurs conçus à la main ? La :numref:`fig_filters` montre les 96 noyaux appris de taille $11 \times 11$ de la première couche convolutive d'AlexNet : des détecteurs de contours orientés et de fréquences côtoient des taches à opposition de couleurs, découverts uniquement en minimisant la perte de classification puis combinés par les couches plus profondes en textures, parties d'objets et catégories d'objets.

<!--en:32ac17c4-->
![Les 96 noyaux de la première couche convolutive d'AlexNet, appris sur ImageNet. Reproduction avec l'aimable autorisation accordée par :citet:`Krizhevsky.Sutskever.Hinton.2012`.](../img/filters.png)

<!--en:983bf7f9-->
### Données et matériel

<!--en:dd27076e-->
Des modèles comptant 60 millions de paramètres mémorisent rapidement de petits bancs d'essai tels que PASCAL VOC (environ $10^4$ images). Le jeu d'entraînement ImageNet de 2012 :cite:`Deng.Dong.Socher.ea.2009,russakovsky2015imagenet` fournissait 1,2 million de photographies étiquetées réparties en 1000 catégories, et AlexNet a démultiplié la diversité effective des exemples grâce à l'augmentation de données : l'extraction de recadrages aléatoires de taille $224 \times 224$ et de symétries horizontales à partir d'images $256 \times 256$ (jusqu'à $32 \cdot 32 \cdot 2 = 2{,}048$ vues par photographie).

<!--en:9cc6347b-->
Le matériel a fourni l'autre moitié de cette percée. La convolution d'un filtre sur chaque position spatiale et chaque canal exécute des millions de multiplications-additions indépendantes : exactement la charge de travail pour laquelle les processeurs graphiques (GPU) ont été conçus, grâce à des centaines de cœurs parallèles reliés à une mémoire à large bande passante. Chacun des deux GPU NVIDIA GTX 580 utilisés pour AlexNet délivrait environ 1,6 TFLOPS et 192 Go/s de bande passante mémoire, contre environ 0,2 TFLOPS et 20 Go/s pour un CPU quadri-cœur de la même époque. Une passe avant d'AlexNet sur une image RVB $224 \times 224$ coûte environ $10^9$ multiplications-additions ; en comptant une passe arrière au double de la passe avant et 2 FLOP par multiplication-addition, 90 époques sur 1,2 million d'images exigent

<!--en:9993a536-->
soit cinq à six jours sur deux GTX 580 à l'aide des noyaux CUDA spécialisés de Krizhevsky ([cuda-convnet](https://code.google.com/archive/p/cuda-convnet/)), contre bien plus d'un mois sur un CPU.

<!--en:d8a63500-->
## L'architecture AlexNet

<!--en:be22b458-->
La :numref:`fig_alexnet` compare côte à côte LeNet (:numref:`sec_lenet`) et la variante d'AlexNet que nous entraînons plus loin sur Fashion-MNIST. Tous deux suivent le même schéma général, un empilement d'étapes convolutives alimentant une tête de classification dense, mais AlexNet agrandit chaque dimension et modernise trois composants essentiels : la fonction d'activation, le pooling et la régularisation.

<!--en:e76f9d90-->
![LeNet tel que construit à la :numref:`sec_lenet` (à gauche) et AlexNet tel que construit dans cette section (à droite), tous deux pour des images Fashion-MNIST monocanal et dix classes ; l'entrée se trouve en bas. AlexNet est plus profond et plus large, utilise des activations ReLU et du max-pooling, et régularise ses couches denses par dropout.](../img/arch-alexnet.svg)

<!--en:38ff34c9-->
### Profondeur, largeur, ReLU et dropout

<!--en:01994f99-->
AlexNet fait passer LeNet de cinq couches paramétrées à huit : cinq convolutions et trois couches denses (:numref:`fig_alexnet`). Comme des entrées de taille $224 \times 224$ sont huit fois plus larges que des vignettes $28 \times 28$, la couche 1 utilise un noyau $11 \times 11$ avec un pas de 4, la couche 2 un noyau $5 \times 5$ et les couches 3 à 5 des noyaux $3 \times 3$, avec un max-pooling recouvrant $3 \times 3$ de pas 2 après la première, la deuxième et la cinquième convolution. Le nombre de canaux passe de 96 à 384 (contre 6 et 16 dans LeNet), et les deux couches denses cachées s'élargissent à 4096 unités chacune (contre 120 et 84). Notre implémentation omet deux particularités historiques de 2012 : la répartition des couches sur deux GPU de 3 Go et la normalisation locale de la réponse (remplacée par la normalisation par lots à la :numref:`sec_batch_norm`).

<!--en:58e3b4f0-->
Trois choix de modélisation rendent ce réseau plus vaste pleinement efficace. Les deux premiers proviennent d'AlexNet lui-même ; le troisième constitue notre mise à jour :

<!--en:1f8fbf30-->
1. **Activations ReLU :** remplacer les sigmoïdes saturantes (dont la dérivée $\le 1/4$ atténue les gradients profonds d'un facteur $4^{-K}$) par $\textrm{ReLU}(x) = \max(x, 0)$ maintient une dérivée égale à 1 sur les unités actives, ce qui permet d'atteindre 25 % d'erreur d'entraînement sur CIFAR-10 six fois plus vite qu'avec $\tanh$ :cite:`Krizhevsky.Sutskever.Hinton.2012`.

<!--en:acd2e8d2-->
2. **Dropout :** l'application d'un dropout ($p = 0.5$, :numref:`sec_dropout`) après chacune des deux couches denses de 4096 unités empêche la tête de classification de mémoriser le jeu d'entraînement.

<!--en:8ce5e2f1-->
3. **Initialisation de He :** AlexNet tirait ses poids selon une loi gaussienne d'écart-type fixe 0,01. Nous la remplaçons par l'initialisation établie trois ans plus tard par :citet:`He.Zhang.Ren.ea.2015` pour les réseaux à ReLU. Comme la fonction ReLU annule environ la moitié de ses entrées, nous tirons les poids selon $\mathcal{N}(0, 2/n_{\textrm{in}})$ (:numref:`subsec_he_init`, avec $n_{\textrm{in}} = c_{\textrm{i}} k^2$ pour les convolutions) et initialisons les biais à zéro.

<!--en:04ec5e6e-->
`init.MSRAPrelu('in', 0)` tire des poids normaux de variance $2/n_\textrm{in}$, soit l'initialisation de He pour une ReLU (une PReLU de pente 0). Le réseau est un `HybridSequential`, et `hybridize()` le compile en un unique graphe.

<!--en:ef1062f1-->
Les couches paresseuses (lazy) ne possèdent aucun poids tant que le premier mini-lot n'a pas fixé leurs formes. Comme pour LeNet, le `Trainer` appelle ensuite `weight_init` du modèle sur chaque couche.

<!--en:8a38b88f-->
Chaque couche reçoit son propre initialiseur, car un initialiseur Keras sans graine fixée renvoie les mêmes valeurs à chaque appel.

<!--en:b97d36cf-->
Les couches NNX tirent leurs poids dès le constructeur ; chaque couche reçoit donc l'initialiseur.

<!--en:b95a4310-->
Pour vérifier que notre code correspond bien à la :numref:`fig_alexnet`, nous faisons passer une image factice monocanal de taille $224 \times 224$ dans `layer_summary` et inspectons la forme de chaque tenseur de sortie.

<!--en:caa71645-->
Chaque dimension concorde avec les formules de la :numref:`sec_padding`. La convolution initiale de pas 4 envoie 224 sur $\lfloor (224 - 11)/4 \rfloor + 1 = 54$, et chaque couche de max-pooling recouvrant $3 \times 3$ de pas 2 envoie $n$ sur $\lfloor (n - 3)/2 \rfloor + 1$ ($54 \to 26 \to 12 \to 5$). Comme les convolutions intermédiaires avec remplissage préservent les dimensions spatiales, la dernière étape convolutive s'aplatit en un vecteur de $256 \times 5 \times 5 = 6400$ éléments destiné à la tête de classification dense.

<!--en:51e9e5ff-->
### Paramètres et multiplications-additions

<!--en:5cfc6b21-->
Les formes des couches étant confirmées, nous pouvons dénombrer les paramètres et le coût arithmétique exactement comme pour LeNet (:numref:`sec_lenet`) : une couche convolutive réutilise chacun de ses $c_\textrm{i} c_\textrm{o} k^2$ poids à chaque position spatiale de sortie, tandis qu'une couche entièrement connectée multiplie chaque poids une seule fois par exemple. Le :numref:`tab_alexnet_cost` résume les résultats obtenus pour notre AlexNet monocanal à dix classes.

<!--en:565b1a22-->
:Paramètres et multiplications-additions par exemple des couches d'AlexNet, pour une image monocanal $224 \times 224$ et dix classes. Les couches de pooling, d'activation et de dropout n'ont aucun paramètre.

<!--en:ca5784dc-->
| couche | sortie | paramètres | multiplications-additions |

<!--en:26751744-->
| convolution $11\times11$, 1 à 96, pas 4 | 96@54×54 | $11{,}712$ | $33.9$M |

<!--en:be50f70f-->
| convolution $5\times5$, 96 à 256 | 256@26×26 | $614{,}656$ | $415.3$M |

<!--en:d3af0869-->
| convolution $3\times3$, 256 à 384 | 384@12×12 | $885{,}120$ | $127.4$M |

<!--en:011e42b9-->
| convolution $3\times3$, 384 à 384 | 384@12×12 | $1{,}327{,}488$ | $191.1$M |

<!--en:265c9f4b-->
| convolution $3\times3$, 384 à 256 | 256@12×12 | $884{,}992$ | $127.4$M |

<!--en:73625dfb-->
| entièrement connectée, 6400 à 4096 | 4096 | $26{,}218{,}496$ | $26.2$M |

<!--en:9ee71496-->
| entièrement connectée, 4096 à 4096 | 4096 | $16{,}781{,}312$ | $16.8$M |

<!--en:6b2a11c6-->
| entièrement connectée, 4096 à 10 | 10 | $40{,}970$ | $0.04$M |

<!--en:651e3113-->
| total | | $46{,}764{,}746$ | $938.1$M |

<!--en:942fa9c7-->
La répartition entre paramètres et calcul est encore plus déséquilibrée que dans LeNet. Les cinq couches convolutives ne représentent que 8 % des 47 millions de paramètres d'AlexNet, mais exécutent 95 % de ses multiplications-additions. À l'inverse, les trois couches entièrement connectées mobilisent 92 % des paramètres (environ 170 Mo en virgule flottante 32 bits) tout en n'effectuant que 5 % des opérations arithmétiques. Par rapport aux 61 706 paramètres et aux 416 520 multiplications-additions par image de LeNet, AlexNet multiplie le nombre de paramètres par environ $760\times$ et le volume de calcul par $2{,}250\times$. Sur ImageNet (3 canaux RVB et 1000 classes), le modèle complet atteint environ 60 millions de paramètres, toujours massivement concentrés dans ces mêmes couches denses.

<!--en:f22fafe5-->
## Entraînement sur Fashion-MNIST

<!--en:b739f70b-->
L'entraînement d'AlexNet sur ImageNet prend plusieurs heures sur un GPU moderne et nécessite un jeu de données d'environ 150 Go ainsi qu'un pipeline de lecture rapide pour alimenter ce GPU en continu. Nous l'entraînons donc sur Fashion-MNIST afin que les expériences restent interactives. Comme les images natives $28 \times 28$ de Fashion-MNIST sont trop petites pour survivre à une première couche $11 \times 11$ de pas 4 suivie de trois étapes de pooling, nous les suréchantillonnons en $224 \times 224$ au moyen de l'argument `resize` de `d2l.FashionMNIST`. Dans une application réelle, un suréchantillonnage d'un facteur 64 n'ajoute aucune information visuelle tout en démultipliant les calculs ; nous n'acceptons ici ce surcoût que pour exécuter sans modification l'architecture AlexNet.

<!--en:1e998ac0-->
Nous entraînons le modèle par SGD par mini-lots pendant 10 époques (un tiers des 30 époques de LeNet) avec une taille du lot égale à 128. Grâce aux activations ReLU, les gradients se propagent sans l'atténuation propre aux sigmoïdes, de sorte qu'un taux d'apprentissage bien inférieur à la valeur 2,0 utilisée pour LeNet fonctionne sans difficulté.

<!--en:be465fee-->
### Calendrier du taux d'apprentissage

<!--en:9a3afc3c-->
Un taux d'apprentissage fixe est rarement optimal aux deux extrémités de l'entraînement. Au début, lorsque les poids sont aléatoires, un pas trop grand risque de déstabiliser l'optimisation ; vers la fin, un pas élevé fait osciller les paramètres autour d'un minimum au lieu de les y laisser converger. Les auteurs originaux d'AlexNet géraient cette décroissance à la main, en divisant le taux d'apprentissage par 10 chaque fois que l'erreur de validation plafonnait. Nous adoptons plutôt un calendrier régulier et automatique devenu un standard moderne, et nous réutiliserons exactement ce même calendrier dans tout le reste du chapitre afin de comparer équitablement tous les modèles. Plus précisément, un *échauffement* (warmup) linéaire fait croître le taux d'apprentissage de 0 jusqu'à sa valeur de crête $\eta_0$ au cours des $t_\textrm{w}$ premières itérations, suivi d'une décroissance en demi-cosinus qui le ramène à 0 à la dernière itération $T$ :

<!--en:b960d7fa-->
En $t = t_\textrm{w}$, le terme cosinus vaut 1 et $\eta_t = \eta_0$ ; à mi-parcours de la décroissance, le taux descend à $\eta_0/2$ ; et en $t = T$, il atteint 0. Un échauffement progressif nous permet d'employer un taux d'apprentissage de crête plus élevé qu'il ne serait prudent de le faire dès l'itération 1. Nous entraînons ici AlexNet avec un taux de crête $\eta_0 = 0.03$ (chaque architecture de la :numref:`sec_blocks` utilise de même le plus grand taux de crête auquel son entraînement reste fiable). Ci-dessous, `cosine_warmup` calcule le facteur multiplicatif du calendrier à l'itération $t$ ; nous l'enregistrons dans `d2l` pour le réutiliser tout au long du chapitre, et nous étudierons systématiquement les calendriers du taux d'apprentissage à la :numref:`sec_scheduler`. La :numref:`fig_cosine_warmup` illustre l'allure de ce calendrier.

<!--en:a3913f2f-->
![Calendrier du taux d'apprentissage utilisé tout au long de ce chapitre. Un échauffement linéaire fait monter le taux de 0 jusqu'à sa valeur de crête $\eta_0$ sur les $t_\textrm{w}$ premières itérations, ici le premier dixième de l'entraînement. Le demi-cosinus de l':eqref:`eq_cosine_warmup` le ramène ensuite à 0 à l'itération finale $T$, en passant par $\eta_0/2$ à mi-parcours de la décroissance.](../img/arch-cosine-warmup.svg)

<!--en:5a96159f-->
`AlexNet` met à jour ce calendrier après chaque mini-lot : `num_steps` indique le nombre total d'itérations $T$ sur l'ensemble de l'exécution, et l'échauffement couvre le premier dixième de l'entraînement (une époque sur dix).

<!--en:6f605338-->
### Comparaison avec LeNet

<!--en:672d7973-->
Avant de lancer la boucle d'entraînement, il est utile de fixer nos attentes. Fashion-MNIST n'a ni l'échelle d'un jeu de données ni la complexité visuelle nécessaires pour solliciter les 47 millions de paramètres d'AlexNet ; nous ne devons donc nous attendre qu'à un gain d'exactitude modeste par rapport à LeNet : l'objectif est ici de vérifier l'implémentation, d'examiner son profil de calcul et d'observer ce qu'apprend la première couche. Pour rendre cet examen possible, nous enregistrons les 96 noyaux initiaux de la première couche avant le début de l'entraînement afin de mesurer précisément comment l'optimisation les modifie.

<!--en:62f70a0f-->
Une fois les noyaux initiaux $11 \times 11$ mémorisés dans `K0`, nous ajustons `AlexNet` sur le jeu de données Fashion-MNIST redimensionné `data` pendant 10 époques.

<!--en:ec13376c-->
Après 10 époques, AlexNet atteint environ 91 % d'exactitude de validation, avec une perte d'entraînement proche de 0,22 et une perte de validation proche de 0,25. Comme le calendrier cosinus réduit progressivement le taux d'apprentissage vers zéro durant les dernières époques, l'exactitude fluctue de moins d'un point de pourcentage en fin de parcours, ce qui fait de la dernière époque un résumé fiable de l'exécution. Comparé aux quelque 88 à 90 % obtenus par LeNet après 30 époques, AlexNet prend une avance d'un ou deux points de pourcentage en trois fois moins d'époques, au prix de $2{,}250\times$ plus d'opérations arithmétiques par image ; et même ce gain modeste tient autant à ses activations ReLU, à son initialisation de He et à son calendrier du taux d'apprentissage qu'à sa capacité accrue.

<!--en:041edcb8-->
### La première couche apprise

<!--en:438c0f44-->
Alors que les noyaux $5 \times 5$ de LeNet étaient trop petits pour être interprétés visuellement (:numref:`sec_lenet`), les 96 noyaux de taille $11 \times 11$ d'AlexNet sont suffisamment grands pour être lus directement comme de petites images, ainsi que nous l'avons vu sur ImageNet à la :numref:`fig_filters`. Pour observer ce que notre modèle a appris sur Fashion-MNIST, nous soustrayons les poids aléatoires initiaux `K0` des noyaux entraînés de la première couche et traçons chaque différence de poids selon sa propre échelle de niveaux de gris.

<!--en:54055dc7-->
Dix époques ne déplacent les poids de la première couche que d'environ 4 % de leur amplitude initiale ; tracer directement les noyaux entraînés bruts ressemblerait donc encore largement au bruit aléatoire de départ. Les *mises à jour des poids*, en revanche, présentent une structure très nette : des dégradés réguliers de luminosité et de larges barres orientées, équivalents basse fréquence des filtres de contours nets observés sur ImageNet à la :numref:`fig_filters`. L'absence des deux autres composantes (contours fins à haute fréquence et taches colorées) découle directement des données d'entrée : nos images sont en niveaux de gris, et un suréchantillonnage d'un facteur huit ne laisse aucun détail réel plus fin qu'environ huit pixels, ce qu'un noyau $11 \times 11$ perçoit comme un dégradé progressif. En somme, la première couche s'adapte fidèlement aux statistiques spatiales de son jeu de données.

<!--en:22605a92-->
Enfin, rappelons d'après le :numref:`tab_alexnet_cost` que 92 % des paramètres d'AlexNet résident dans son imposante tête entièrement connectée, qui contribue peu aux calculs mais exige un fort dropout pour freiner la mémorisation. Dans la section suivante, nous verrons comment construire systématiquement des architectures profondes à partir de blocs réutilisables, et nous nous demanderons si cette gigantesque tête dense est réellement indispensable.

<!--en:30ac03ff-->
## Résumé

<!--en:661ef86f-->
Les représentations visuelles apprises de bout en bout ont surpassé les pipelines de caractéristiques conçus à la main lorsque trois facteurs se sont conjugués en 2012 : des jeux de données étiquetés à grande échelle (ImageNet), des GPU massivement parallèles capables d'entraîner des dizaines de millions de paramètres en quelques jours et des composants d'entraînement modernes (activations ReLU, dropout et augmentation de données). En passant le schéma de base de LeNet à l'échelle grâce à ces outils, la soumission d'AlexNet au concours ImageNet a ramené l'erreur top-5 de 26,2 % à 15,3 %. Le bilan couche par couche révèle une asymétrie frappante : le corps convolutif exécute 95 % des calculs tandis que la tête dense concentre 92 % des paramètres. Sur Fashion-MNIST, qui ne peut exploiter une capacité aussi vaste, AlexNet devance LeNet d'un à deux points de pourcentage en un tiers des époques, pour environ $2{,}250\times$ plus de calculs par image.

<!--en:2294243a-->
## Exercices

<!--en:4665b383-->
1. **Bilan de mémoire et de calcul.** Étendez le :numref:`tab_alexnet_cost` à la mémoire requise par `AlexNet` en virgule flottante 32 bits.
    1. Calculez le nombre d'activations stockées lors de la passe avant d'une image $224 \times 224$, couche par couche, en comptant la sortie de chaque couche convolutive, de pooling et entièrement connectée. Où se concentre la mémoire des activations, et où se concentre celle des paramètres ?
    1. Pendant l'entraînement, les paramètres, leurs gradients et les activations mémorisées pour tout un mini-lot doivent tenir en mémoire. À partir de quelle taille du lot la mémoire des activations dépasse-t-elle celle des paramètres et de leurs gradients ?
    1. Reprenez le décompte des paramètres du :numref:`tab_alexnet_cost` pour la version ImageNet (3 canaux d'entrée, 1000 classes, entrées $227 \times 227$ de sorte que la dernière étape convolutive soit de taille $6 \times 6$ au lieu de $5 \times 5$), et comparez votre total aux 60 millions de paramètres annoncés par :citet:`Krizhevsky.Sutskever.Hinton.2012`.
   :exlabel:`ex_alexnet-memory-compute-ledger`

<!--en:41667d5b-->
1. **Champs récepteurs des premières couches.** Un empilement de couches de tailles de noyau $k_i$ et de pas $s_i$ confère à une unité située à son sommet un champ récepteur de côté $r = 1 + \sum_{i} (k_i - 1) \prod_{j<i} s_j$ (:numref:`sec_padding`). En comptant chaque couche de max-pooling avec sa propre taille de noyau et son propre pas, calculez le champ récepteur d'une unité après chacune des cinq couches convolutives de `AlexNet`. Quelle fraction du côté $224 \times 224$ de l'entrée chaque champ récepteur couvre-t-il, et existe-t-il une couche convolutive dont une unité voit l'image entière ?

<!--en:9479cb04-->
1. **Intensité arithmétique.** ● L'*intensité arithmétique* d'une couche est le nombre de multiplications-additions qu'elle effectue par octet de paramètres lu en mémoire. À l'aide du :numref:`tab_alexnet_cost` :
    1. Calculez l'intensité arithmétique de chaque couche de `AlexNet` pour un lot de 1 image et pour un lot de 128 images (en supposant chaque paramètre lu une seule fois par lot).
    1. Considérez un accélérateur qui exécute 10 multiplications-additions pendant le temps nécessaire à la lecture d'un octet en mémoire, où chaque couche prend le maximum entre son temps de calcul et son temps de lecture des paramètres. Est-ce le doublement du débit de calcul ou le doublement de la bande passante mémoire qui accélère le plus l'inférence sur une seule image ($B = 1$) ? Lequel accélère le plus l'entraînement pour $B = 128$ ?

<!--en:2593248d-->
1. [code] **Taille du lot, débit et mémoire.** ● Entraînez `AlexNet` comme dans cette section en ne faisant varier que la taille du lot.
    1. À l'aide de l'exercice :exref:`ex_alexnet-memory-compute-ledger`, prédisez la plus grande taille du lot d'entraînement qui tient dans la mémoire de votre GPU.
    1. En partant d'une taille du lot égale à 32 et en la doublant successivement, déterminez la plus grande taille du lot qui s'entraîne sans saturation mémoire et expliquez la cause principale de tout écart avec votre prédiction.
    1. Mesurez le débit d'entraînement (images/seconde) pour au moins quatre tailles du lot jusqu'à cette limite. Au-delà de quelle taille du lot le débit plafonne-t-il, et pourquoi ?

<!--en:96178d0b-->
[Discussions](https://d2l.discourse.group/t/75)

<!--en:e8b31413-->
[Discussions](https://d2l.discourse.group/t/76)

<!--en:85e75fe7-->
[Discussions](https://d2l.discourse.group/t/276)

<!--en:5de5d3ba-->
[Discussions](https://d2l.discourse.group/t/18001)

<!--en:84c209f6-->
AlexNet et les représentations d'images apprises<br>**caractéristiques de bout en bout · données et GPU · ReLU et dropout · bilan paramètres-calcul · échauffement cosinus**

<!--en:2c07535b-->
::: {.slide title="Les pipelines de vision conçus à la main ont plafonné sur ImageNet"}

<!--en:00b15d4f-->
[Motivation et verrou historique]{.kicker}

<!--en:0b37144d-->
- **Descripteurs figés (années 1990–2011) :** SIFT/HOG + SVM ne mettaient à jour que le classifieur linéaire, figeant les caractéristiques et plafonnant à **26,2 % d'erreur top-5** sur ImageNet.

<!--en:f5026552-->
- **Percée d'AlexNet en 2012 :** 8 couches entraînées de bout en bout à partir des pixels sur 1,2M d'images, abaissant l'erreur top-5 à **15,3 %** (ensemble de sept réseaux ; un seul réseau $\approx 18\%$).

<!--en:fc35e159-->
- **Trois catalyseurs :** données à l'échelle du million d'images, parallélisme GPU et optimisation ReLU non saturante.

<!--en:80dfeb4e-->
::: {.slide title="La rétropropagation découvre des contours orientés et des taches de couleur"}

<!--en:3d101cf0-->
[Représentations apprises]{.kicker}

<!--en:8e157bb0-->
La seule minimisation de la perte d'entropie croisée conduit les premières couches convolutives à apprendre des filtres spatiaux analogues à la vision biologique et aux ondelettes classiques :

<!--en:c0d75130-->
- **Filtres de première couche ($11\times 11$) :** les 96 noyaux appris se répartissent naturellement en détecteurs orientés de contours et de fréquences de type Gabor et en taches à opposition de couleurs.

<!--en:a0d26948-->
- **Composition hiérarchique :** les couches plus profondes assemblent ces primitives locales en textures (couche 2), parties d'objets (couches 3–4) et gabarits de catégories entières (couche 5).

<!--en:8a5db882-->
- **Caractéristiques adaptées à la tâche :** contrairement à SIFT, chaque poids de filtre s'adapte conjointement avec le classifieur pour séparer les frontières de classes propres au jeu de données.

<!--en:45db8300-->
::: {.slide title="Catalyseur 1 : échelle d'ImageNet et augmentation à la volée"}

<!--en:cefd1cad-->
[Données et capacité]{.kicker}

<!--en:6dbc0cb9-->
- **Échelle d'ILSVRC-2012 :** $1.2 \times 10^6$ images d'entraînement réparties en $1{,}000$ catégories ($\sim 1{,}200$ par classe).

<!--en:adbb222c-->
- **Augmentation géométrique :** les recadrages aléatoires $224 \times 224$ et retournements horizontaux à partir d'images $256 \times 256$ engendrent $32^2 \times 2 = 2{,}048$ vues par image.

<!--en:45dadd71-->
- **Perturbation photométrique par ACP :** perturbe les intensités RVB selon les vecteurs propres du jeu de données pour assurer l'invariance à l'éclairage.

<!--en:dad0ddf7-->
::: {.slide title="Catalyseur 2 : débit des GPU et budget arithmétique"}

<!--en:ebc9fa4f-->
[Passage à l'échelle matériel]{.kicker}

<!--en:54722b4a-->
- **Coût par image :** une passe avant en $224 \times 224$ exécute $\approx 10^9$ MAC ($2 \times 10^9$ FLOP).

<!--en:17fc5dc9-->
- **Budget d'entraînement sur 90 époques :** en comptant les passes arrière ($3\times$ la passe avant) sur $1.2\textrm{M}$ d'images, le total atteint $\approx 6.5 \times 10^{17}$ FLOP.

<!--en:280a848f-->
- **CPU face au GPU :** deux GPU GTX 580 ($1.6\textrm{ TFLOPS}$, $192\textrm{ GB/s}$ chacun) ramènent un calcul CPU de bien plus d'un mois ($\approx 38$ jours au débit de crête) à **5–6 jours**.

<!--en:120aaa9f-->
::: {.slide title="Comparer LeNet et AlexNet côte à côte"}

<!--en:d3f1407c-->
[Architecture globale]{.kicker}

<!--en:5b2044e8-->
AlexNet conserve le schéma global de LeNet, un corps convolutif d'extraction de caractéristiques alimentant une tête de classification entièrement connectée, tout en augmentant la profondeur, la largeur et la résolution d'entrée :

<!--en:0e31cc44-->
- **Sous-échantillonnage initial rapide :** comme les entrées $224\times 224$ comptent $64\times$ plus de pixels que des vignettes $28\times 28$, la couche 1 utilise un noyau $11\times 11$ de pas 4, suivi d'un max-pooling $3\times 3$ de pas 2.

<!--en:c467659f-->
- **Corps à trois convolutions :** une convolution $5\times 5$ et un deuxième max-pooling alimentent trois convolutions $3\times 3$ consécutives avec remplissage (384 $\to$ 384 $\to$ 256 canaux) avant un dernier max-pooling.

<!--en:0bede016-->
- **Large tête de classification :** les caractéristiques $256\times 5\times 5$ aplaties alimentent deux couches denses de 4096 unités avec dropout ($p=0.5$).

<!--en:c661283a-->
::: {.slide title="LeNet et AlexNet : comparaison architecturale"}

<!--en:5ee09b97-->
[Améliorations structurelles]{.kicker}

<!--en:3c73d9cc-->
- **Changement d'échelle :** la résolution d'entrée croît de $64\times$ ($28^2 \to 224^2$), les paramètres de $760\times$ ($61.7\textrm{K} \to 46.8\textrm{M}$) et les MAC de $2{,}250\times$ ($0.42\textrm{M} \to 938\textrm{M}$).

<!--en:1d9e1095-->
- **Primitives modernisées :** le MaxPool recouvrant $3 \times 3$ de pas 2 remplace AvgPool ; la fonction **ReLU** non saturante remplace la sigmoïde ; le **dropout ($p=0.5$)** régularise les deux couches denses de 4096 unités.

<!--en:ea73def2-->
::: {.slide title="Catalyseur 3 : ReLU et dropout, avec initialisation de He"}

<!--en:b93e3b0f-->
[Optimisation et régularisation]{.kicker}

<!--en:948d8324-->
- **1. ReLU non saturante :** la pente active $\textrm{ReLU}'(x) = 1$ pour $x>0$ élimine l'atténuation sigmoïde en $4^{-K}$ (convergence $6\times$ plus rapide).

<!--en:0fd172b3-->
- **2. Mise à l'échelle de variance de He (2015, mise à jour adoptée ici) :** $W \sim \mathcal{N}(0, 2/(c_\textrm{i} k^2))$ compense l'annulation de la moitié des activations par ReLU ; l'AlexNet original utilisait $\mathcal{N}(0, 0.01^2)$.

<!--en:36bbc3db-->
- **3. Dropout ($p=0.5$) :** annule la moitié des 4096 unités denses à l'entraînement (en multipliant les unités conservées par $2\times$).

<!--en:c799eb72-->
::: {.slide title="Implémenter AlexNet en code"}

<!--en:c79b0487-->
[Définition du modèle]{.kicker}

<!--en:8257720e-->
Cinq couches convolutives, trois max-poolings recouvrants et deux couches denses régularisées par dropout :

<!--en:b276ceb6-->
::: {.slide title="Suivre les formes spatiales à travers l'encodeur" layout="tall-output"}

<!--en:517b8f22-->
[Vérification des formes]{.kicker}

<!--en:3194ce35-->
Le passage d'un tenseur factice $(1, 1, 224, 224)$ dans `layer_summary` confirme la contraction des dimensions spatiales à mesure que le nombre de canaux augmente :

<!--en:4eeeaf0d-->
- **Module d'entrée de pas 4 :** envoie $224 \to \lfloor(224 - 11)/4\rfloor + 1 = 54$, produisant $96 \times 54 \times 54$.

<!--en:702e7ebe-->
- **Poolings recouvrants $3\times 3$ de pas 2 :** chaque pooling envoie le côté $n \to \lfloor(n - 3)/2\rfloor + 1$, réduisant la résolution selon $54$ $\to$ $26$ $\to$ $12$ $\to$ $5$.

<!--en:b287cb7b-->
- **Convolutions avec remplissage :** le remplissage $p = (k-1)/2$ ($p=2$ pour $5\times 5$, $p=1$ pour $3\times 3$) préserve les dimensions spatiales entre deux poolings.

<!--en:b5797e25-->
- **Frontière d'aplatissement :** la carte finale $256 \times 5 \times 5$ s'aplatit en $6{,}400$ caractéristiques par image.

<!--en:ed660c11-->
::: {.slide title="Bilan couche par couche des paramètres et du calcul"}

<!--en:e859c495-->
[Comptabilité des ressources]{.kicker}

<!--en:cc83ab10-->
Une couche convolutive réutilise chacun de ses $c_{\textrm{i}} c_{\textrm{o}} k^2$ poids sur l'ensemble des $h_{\textrm{o}} w_{\textrm{o}}$ pixels de sortie, tandis qu'une couche dense n'utilise chaque poids qu'une seule fois par image :

<!--en:fab4af05-->
| Couche | Forme de sortie | Paramètres ($c_{\textrm{i}} c_{\textrm{o}} k^2 + c_{\textrm{o}}$) | Multiplications-additions ($h_{\textrm{o}} w_{\textrm{o}} c_{\textrm{i}} c_{\textrm{o}} k^2$) |

<!--en:5b763994-->
| Conv1 ($11\times 11$, $1\to 96$, $s=4$) | $96 \times 54 \times 54$ | $11{,}712$ | $33.9\text{M}$ |

<!--en:09037f70-->
| Conv2 ($5\times 5$, $96\to 256$, $p=2$) | $256 \times 26 \times 26$ | $614{,}656$ | $415.3\text{M}$ |

<!--en:2d348c4f-->
| Conv3 ($3\times 3$, $256\to 384$, $p=1$) | $384 \times 12 \times 12$ | $885{,}120$ | $127.4\text{M}$ |

<!--en:6fa3c807-->
| Conv4 ($3\times 3$, $384\to 384$, $p=1$) | $384 \times 12 \times 12$ | $1{,}327{,}488$ | $191.1\text{M}$ |

<!--en:dd023610-->
| Conv5 ($3\times 3$, $384\to 256$, $p=1$) | $256 \times 12 \times 12$ | $884{,}992$ | $127.4\text{M}$ |

<!--en:09fc5a21-->
| Dense1 ($6400 \to 4096$) + Dense2 ($4096 \to 4096$) | $4096 \to 4096$ | $26.22\text{M} + 16.78\text{M}$ | $26.2\text{M} + 16.8\text{M}$ |

<!--en:5c071ebf-->
| Dense3 ($4096 \to 10$) | $10$ | $40{,}970$ | $0.04\text{M}$ |

<!--en:be16500f-->
| **Total** | | **$46{,}764{,}746$** | **$938.1\text{M}$** |

<!--en:8a603cad-->
::: {.slide title="L'asymétrie marquée entre paramètres et calcul"}

<!--en:2fc3255e-->
[Goulot d'étranglement système]{.kicker}

<!--en:f7aeca79-->
- **Convolutions (8 % des paramètres, 95,4 % des MAC) :** cinq couches convolutives contiennent $3.72\textrm{M}$ de poids ($15\textrm{ MB}$), mais exécutent $895.1\textrm{M}$ de MAC.

<!--en:bc6d642b-->
- **Tête dense (92 % des paramètres, 4,6 % des MAC) :** concentre $43.04\textrm{M}$ de poids ($172\textrm{ MB}$) pour seulement $43.0\textrm{M}$ de MAC ($0.25$ MAC/octet à $B=1$, fortement limitée par la bande passante mémoire).

<!--en:b6a88d6e-->
::: {.slide title="Calendrier cosinus du taux d'apprentissage avec échauffement linéaire"}

<!--en:28b05c62-->
[Calendrier d'optimisation]{.kicker}

<!--en:035dd722-->
- **Échauffement ($t < t_\textrm{w}$) :** montée linéaire $0 \to \eta_0$ sur $T/10$ itérations.

<!--en:5c26eb66-->
- **Décroissance en demi-cosinus :** réduction régulière $\eta_t \to 0$ jusqu'à l'itération $T$.

<!--en:bc018297-->
::: {.slide title="Mettre à jour le calendrier à chaque mini-lot"}

<!--en:455c6b5d-->
[Configuration de l'optimiseur]{.kicker}

<!--en:a874b7e2-->
Mise à jour de $\eta_t$ après chaque mini-lot ($T = 10 \times 469 = 4{,}690$ itérations pour 10 époques pour une taille du lot de 128) et un taux d'apprentissage de crête $\eta_0 = 0.03$ :

<!--en:6587f722-->
Comme ReLU évite l'atténuation du gradient en $4^{-K}$ des sigmoïdes de LeNet, AlexNet s'entraîne régulièrement au taux de crête $\eta_0 = 0.03$ sans nécessiter la valeur élevée $\eta = 2.0$ de LeNet.

<!--en:b49371ea-->
::: {.slide title="Entraîner AlexNet sur Fashion-MNIST suréchantillonné"}

<!--en:3078e51d-->
[Résultats expérimentaux]{.kicker}

<!--en:ff419ecc-->
Suréchantillonnage des images Fashion-MNIST de $28\times 28$ à $224\times 224$ afin qu'elles traversent le module d'entrée de pas 4 et les trois étapes de pooling, suivi d'un entraînement sur 10 époques :

<!--en:dd76aa9c-->
- **Convergence plus rapide que LeNet :** AlexNet atteint $\approx 91\%$ d'exactitude de validation en 10 époques (un tiers des 30 époques de LeNet), avec une perte d'entraînement $\approx 0.22$ et une perte de validation $\approx 0.25$.

<!--en:567ddc7c-->
- **Pourquoi le suréchantillonnage n'est qu'une commodité expérimentale :** suréchantillonner d'un facteur $64\times$ n'ajoute aucune information visuelle tout en multipliant le calcul par $2{,}250\times$ par rapport à LeNet ; sur un jeu de données simple à 10 classes, l'avance de 1–2 points d'exactitude provient autant de ReLU, de l'initialisation de He et de la décroissance cosinus que de la capacité du modèle.

<!--en:e398de76-->
::: {.slide title="Ce que la première couche a appris sur Fashion-MNIST"}

<!--en:947e1e93-->
[Inspection des mises à jour des poids]{.kicker}

<!--en:868db9c2-->
La soustraction des poids aléatoires initiaux `K0` aux filtres $11\times 11$ entraînés de la première couche montre comment la représentation s'adapte aux statistiques du jeu de données :

<!--en:365da7d2-->
- **Faible déplacement relatif :** dix époques ne déplacent les poids de la première couche que de $\approx 4\%$ de leur norme initiale selon He, si bien que les tracés bruts paraissent encore bruités.

<!--en:b4de2b17-->
- **Mises à jour basse fréquence structurées :** les différences $\mathbf{K}_{\text{trained}} - \mathbf{K}_0$ forment des rampes de luminosité lisses et de larges barres orientées.

<!--en:3b501b73-->
- **Une résolution adaptée aux données :** comme le suréchantillonnage $8\times$ d'images $28\times 28$ en niveaux de gris ne contient aucun détail réel plus fin que 8 pixels, les filtres $11\times 11$ apprennent des dégradés doux plutôt que les contours nets d'ImageNet.

<!--en:cd77233b-->
::: {.slide title="Vérification des acquis : champs récepteurs et bilan mémoire"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:3aa51f18-->
Résoudre ces deux questions d'architecture et de systèmes :

<!--en:f2645529-->
1. **Intensité arithmétique de la première couche :** Conv1 possède $11{,}712$ paramètres float32 ($46.8\text{ KB}$) et exécute $33.9\text{M}$ de multiplications-additions par image ; Dense1 possède $26.22\text{M}$ de paramètres float32 ($104.9\text{ MB}$) et exécute $26.22\text{M}$ de multiplications-additions. Quel est le nombre de multiplications-additions par octet de poids lu pour Conv1 et pour Dense1 lorsque la taille du lot vaut $B=1$ ?

<!--en:544642c2-->
2. **Calcul de la taille spatiale de sortie :** pour une image RVB $227\times 227$ (comme dans l'AlexNet complet sur ImageNet) fournie à Conv1 ($11\times 11$, pas 4, remplissage 0), quelle grille spatiale entre dans le premier max-pooling, et quelle est la taille du vecteur aplati après le troisième max-pooling ?

<!--en:557b98b6-->
**Réponses :**

<!--en:7a13a8ed-->
1. **Conv1 :** $33.9\text{M} / 46.8\text{ KB} \approx 724$ MAC/octet (fortement limitée par le calcul). **Dense1 :** $26.22\text{M} / 104.9\text{ MB} = 0.25$ MAC/octet (intensité arithmétique près de $2{,}900\times$ inférieure, fortement limitée par la bande passante mémoire).

<!--en:e0f3aa8d-->
2. Conv1 envoie $227 \to \lfloor(227 - 11)/4\rfloor + 1 = 55$. Les poolings $3\times 3$ suivants de pas 2 envoient $55$ $\to$ $27$ $\to$ $13$ $\to$ $6$, si bien que la carte de caractéristiques finale $256\times 6\times 6$ s'aplatit en $9{,}216$ unités (portant Dense1 à $9216 \times 4096 = 37.7\text{M}$ de poids).

<!--en:7f134bd0-->
::: {.slide title="Résumé : points clés à retenir sur AlexNet"}

<!--en:d018528e-->
[Résumé]{.kicker}

<!--en:93d75aff-->
| Concept / composant | Forme mathématique / structurelle | Rôle et enseignement système |

<!--en:b561cecf-->
| **Apprentissage de représentations de bout en bout** | La rétropropagation met à jour Conv1–Conv5 conjointement avec Dense1–3 | La soumission d'AlexNet a réduit l'erreur top-5 sur ImageNet de 26,2 % à 15,3 %, supplantant SIFT/HOG |

<!--en:bbacd6a5-->
| **ReLU avec initialisation de He (2015)** | $\max(x, 0)$ avec $W \sim \mathcal{N}(0, 2/(c_{\textrm{i}}k^2))$ | Une dérivée égale à $1$ sur les unités actives évite l'atténuation sigmoïde en $4^{-K}$ |

<!--en:56d23347-->
| **Max-pooling recouvrant** | Fenêtre $3\times 3$, pas $2$ : $n \mapsto \lfloor(n-3)/2\rfloor + 1$ | Sous-échantillonne $224$ $\to$ $54$ $\to$ $26$ $\to$ $12$ $\to$ $5$ tout en conservant les plus fortes activations |

<!--en:e1879c70-->
| **Répartition calcul / paramètres** | Convs : 3,7M param. (8 %), 895M MAC (95 %)<br>Tête dense : 43,0M param. (92 %), 43M MAC (5 %) | Les convolutions réutilisent les poids dans l'espace ; la tête dense alourdit la mémoire et exige un dropout($0.5$) |

<!--en:a6c4c949-->
| **Calendrier cosinus avec échauffement** | Rampe linéaire jusqu'à $\eta_0$ sur $t_{\textrm{w}}$, puis $\frac{\eta_0}{2}(1 + \cos\frac{\pi(t-t_{\textrm{w}})}{T-t_{\textrm{w}}})$ | Stabilise les premiers poids aléatoires et permet aux derniers itérés de converger proprement |
