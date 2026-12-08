<!--en:472a0b2c-->
# Flow matching et transport optimal

<!--en:45ee1652-->
Les échantillonneurs de la section précédente évaluent le score une fois par itération, soit un millier de fois pour la chaîne rétrograde et quelques dizaines de fois pour ses pas déterministes. S'il leur faut autant d'étapes, c'est parce que les trajectoires reliant le bruit aux données s'incurvent, et qu'un solveur ne peut suivre une trajectoire courbe que par petits tronçons. Personne n'a conçu ces trajectoires : elles découlaient du processus de bruitage. Pourrions-nous choisir nous-mêmes le chemin allant du bruit aux données, et en retenir un le long duquel un solveur puisse effectuer de grands pas ?

<!--en:d3cf585e-->
Imaginons deux points de données situés en $-2$ et $+2$, ainsi qu'un nuage de bruit gaussien devant aboutir sur eux. Si chaque particule se déplaçait en ligne droite à vitesse constante vers son point cible, un unique pas d'Euler de longueur unité l'y amènerait exactement. Mais un champ de vitesse n'est qu'une seule fonction de la position et du temps : des particules destinées à des points distincts traversent le même endroit, où le champ ne peut pointer que dans une seule direction.

<!--en:666805ff-->
Le flow matching :cite:`Lipman.Chen.BenHamu.ea.2022` et le flot rectifié (rectified flow) :cite:`Liu.Gong.Liu.2022` font précisément ce choix : ils prescrivent le chemin et n'apprennent que la vitesse qui déplace la masse le long de celui-ci. Savoir quels chemins sont les moins coûteux est une question beaucoup plus ancienne, celle du *transport optimal*. Gaspard Monge l'a formulée en 1781 à propos du déplacement d'un tas de terre vers un remblai, et pour un coût quadratique le mouvement le moins coûteux s'avère être exactement celui que nous venons de souhaiter : chaque particule parcourant une ligne droite à vitesse constante :cite:`McCann.1997,Benamou.Brenier.2000`.

<!--en:dbeef422-->
Une simple régression suffit à entraîner la vitesse de tout chemin assemblé à partir de briques élémentaires, car cette vitesse est une moyenne sur des particules et la méthode des moindres carrés apprend précisément des moyennes (:numref:`sec_mdl-flow-matching`). Des segments rectilignes n'empêchent toutefois pas le flot global de s'incurver. Réapparier le bruit et les données redresse ce flot (:numref:`sec_mdl-rectified-flow`), et le transport optimal précise la cible visée par ce réappariement (:numref:`sec_mdl-ot-connection`). Deux parties peuvent attendre une seconde lecture : les conversions entre score, bruit et vitesse qui suivent la définition du chemin gaussien à la :numref:`sec_mdl-score-velocity-dictionary`, ainsi que la comparaison des solveurs de la :numref:`sec_mdl-sampling-learned-dynamics`.

<!--en:bbd7cd40-->
::: {.callout-important title="Une seule horloge"}

<!--en:ea79e332-->
Le temps s'écoule comme à la section précédente, depuis les données en $t = 0$ jusqu'au bruit, désormais placé en $t = 1$. Cette convention vaut aussi bien pour les scores que pour les vitesses : l'entraînement bruite les données dans le sens direct du temps, et chaque échantillonneur intègre à rebours de $t = 1$ jusqu'à $t = 0$.

<!--en:6040110b-->
Les articles sur le flow matching cités dans cette section, ainsi que leur code, font courir le temps en sens inverse, du bruit en $0$ aux données en $1$ (:numref:`fig_mdl-dyn-time-conventions`). Pour comparer une formule aux leurs, remplacez leur $t$ par $1 - t$, lisez leur bruit $\mathbf{x}_0$ comme notre $\boldsymbol{\epsilon}$ et leurs données $\mathbf{x}_1$ comme notre $\mathbf{x}_0$, puis inversez le signe de toutes les vitesses.

<!--en:dda09edd-->
![Une seule horloge face à celle des articles. Cet ouvrage (en haut) place les données en $t = 0$ et le bruit en $t = 1$, bruite les données dans le sens croissant du temps et échantillonne en intégrant un score ou une vitesse de $1$ vers $0$. Les articles sur le flow matching (en bas) placent le bruit en $0$ et les données en $1$, puis échantillonnent dans le sens direct. Les densités aux extrémités sont identiques ; le changement de variable $t \mapsto 1 - t$ convertit une horloge en l'autre et inverse le signe de chaque vitesse.](../img/mdl-dyn-time-conventions.svg)

<!--en:8ded8d2d-->
Les données sont notées $\mathbf{x}_0 \sim p_0$, et $p_t$ désigne un chemin de densités reliant $p_0$ au bruit $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$. Un échantillon issu de l'extrémité de bruit porte deux noms : $\boldsymbol{\epsilon}$ lorsqu'il s'agit d'un bruit gaussien, comme à la section précédente, et $\mathbf{x}_1$ dans les énoncés relatifs aux couplages, valables pour deux lois extrémales quelconques.

<!--en:88d3a2a1-->
## Flow matching

<!--en:151e5647-->
### Chemins de probabilités et champs de vitesse

<!--en:3446f349-->
Les modèles de diffusion héritaient leur chemin d'un processus de bruitage et devaient ensuite apprendre le score pour inverser ce processus. Ici, le chemin est laissé à notre libre choix. Un **chemin de probabilités** est une famille de densités $(p_t)_{t \in [0, 1]}$ telle que $p_0$ soit la loi des données et $p_1$ celle du bruit. Un champ de vitesse $\mathbf{u}_t$ *réalise* ce chemin si le couple vérifie l'équation de continuité de la :numref:`sec_mdl-continuity-equation`, selon laquelle une densité transportée par un champ de vitesse varie à raison du flux net entrant de masse,

<!--en:3c8c5ff5-->
Dès lors, pour un champ lipschitzien, intégrer $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x})$ à partir d'un tirage de $p_1$ en $t = 1$ jusqu'à $t = 0$ produit un échantillon de $p_t$ à tout instant, et un échantillon des données en $t = 0$. Prêtons attention au sens : le champ pointe dans la direction du bruitage, des données vers le bruit, et l'échantillonneur progresse à contre-courant. Si un réseau $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ approche $\mathbf{u}_t$, la génération se ramène à la résolution d'une EDO à partir du bruit. Un tel modèle n'est autre qu'un flot normalisant continu (:numref:`sec_mdl-continuous-normalizing-flows`) parcouru à rebours du temps : son application de flot de $t = 1$ vers $t = 0$ constitue le générateur. Le flow matching l'entraîne sans jamais résoudre l'EDO une seule fois. L'objectif naturel est la **perte de flow matching**

<!--en:0aaf1a93-->
Il s'agit de l'erreur quadratique moyenne du réseau par rapport à la vitesse exacte, moyennée sur le temps et sur le nuage. Telle quelle, cette perte est inutilisable, car elle effectue une régression sur un champ que nous ne savons pas évaluer : $\mathbf{u}_t$ dépend de la distribution complète des données.

<!--en:2b033149-->
Nous construisons donc le chemin à partir de composantes explicites. Soit $\mathbf{z}$, tirée selon une loi $q$, une variable de conditionnement représentant soit un point de données, soit une paire formée d'un point de bruit et d'un point de données. Pour chaque valeur de $\mathbf{z}$, choisissons une petite tache mobile de densité $p_t(\mathbf{x} \mid \mathbf{z})$ concentrée sur le point de données en $t = 0$ et aboutissant dans le bruit en $t = 1$ : étalée sur toute la loi du bruit si $\mathbf{z}$ est un point de données seul, ou concentrée sur son point de bruit attitré si $\mathbf{z}$ est une paire. Chaque tache s'accompagne d'une vitesse $\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$ connue sous forme fermée. Le chemin global est le mélange de ces taches, $p_t(\mathbf{x}) = \int p_t(\mathbf{x} \mid \mathbf{z})\, q(\mathbf{z})\, d\mathbf{z}$, et nous notons $\mathbf{x}_t$ une particule tirée selon ce mélange : on tire $\mathbf{z}$ selon $q$, puis un point de sa tache à l'instant $t$. Quelle vitesse transporte ce mélange ? Toute la section repose sur la réponse suivante.

<!--en:6a93b6e6-->
**Proposition (la vitesse marginale est une moyenne a posteriori).** *Supposons que pour chaque $\mathbf{z}$ la densité $p_t(\cdot \mid \mathbf{z})$ soit strictement positive et continûment différentiable en $(\mathbf{x}, t)$, qu'elle vérifie l'équation de continuité $\partial_t p_t(\mathbf{x} \mid \mathbf{z}) = -\nabla \cdot \left( p_t(\mathbf{x} \mid \mathbf{z})\, \mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \right)$ pour une vitesse continûment différentiable, et que les intégrales ci-dessous soient dérivables sous le signe somme. Définissons sur $\{p_t > 0\}$ la* **vitesse marginale**

<!--en:61b78b70-->
*Alors $(p_t, \mathbf{u}_t)$ vérifie l'équation de continuité.*

<!--en:8201c7b6-->
La vitesse du nuage au point $\mathbf{x}$ est la moyenne des vitesses des taches susceptibles d'avoir déposé une particule en $\mathbf{x}$, pondérées chacune par la probabilité a posteriori qu'elles en soient effectivement l'origine.

<!--en:dd59372e-->
**Démonstration.** Dérivons le mélange sous le signe intégral, remplaçons par l'équation de continuité conditionnelle et sortons l'opérateur divergence de l'intégrale :

<!--en:3d01c677-->
La dernière étape multiplie et divise par $p_t(\mathbf{x})$ et reconnaît l':eqref:`eq_mdl-marginal-velocity`. $\blacksquare$

<!--en:56b07787-->
Là où une seule tache passe, la vitesse marginale coïncide avec la vitesse de cette tache. Là où plusieurs taches se superposent, elle en prend la moyenne, et c'est précisément cette mise en moyenne qui va incurver le flot.

<!--en:f1bbddbd-->
### Le théorème de flow matching conditionnel

<!--en:2e0b99fc-->
La cible de l':eqref:`eq_mdl-fm-loss` est la moyenne a posteriori donnée par l':eqref:`eq_mdl-marginal-velocity` d'une quantité que nous savons calculer pour chaque échantillon. D'après le lemme de régression (:numref:`sec_mdl-denoising-score-matching`), une régression par moindres carrés sur une cible individuelle ajuste son espérance conditionnelle. Nous pouvons donc effectuer directement la régression sur la vitesse individuelle par échantillon : c'est exactement ce que réalise la perte de **flow matching conditionnel** (conditional flow matching, CFM) :

<!--en:63905023-->
Elle ne requiert qu'un tirage de $(t, \mathbf{z}, \mathbf{x})$ ainsi que la vitesse conditionnelle sous forme fermée.

<!--en:49e2a7bf-->
**Théorème (la perte CFM entraîne le champ marginal).** *Soit $\mathbf{u}_t$ la vitesse marginale de l':eqref:`eq_mdl-marginal-velocity` et supposons que $\mathbb{E}\|\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\|^2 < \infty$. Alors*

<!--en:7d3f7fea-->
*où $C$ est indépendant de $\boldsymbol{\theta}$. En particulier, les deux objectifs ont les mêmes gradients et les mêmes minimiseurs* :cite:`Lipman.Chen.BenHamu.ea.2022,Tong.Fatras.Malkin.ea.2023`.

<!--en:9d114d28-->
**Démonstration.** Appliquons le lemme de régression avec $X = (\mathbf{x}, t)$, où $\mathbf{x} \sim p_t(\cdot \mid \mathbf{z})$, et $Y = \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$, qui est de carré intégrable par hypothèse. La loi de $X$ est donnée par $t \sim \mathcal{U}[0,1]$ et $\mathbf{x} \sim p_t$, et l'espérance conditionnelle de $Y$ sachant $X$ n'est autre que la vitesse marginale, d'après sa définition à l':eqref:`eq_mdl-marginal-velocity`. Le lemme décompose alors $\mathcal{L}_{\mathrm{CFM}}$ en $\mathbb{E}\| \mathbf{u}_{\boldsymbol{\theta}}(X) - \mathbf{u}_t(\mathbf{x}) \|^2 = \mathcal{L}_{\mathrm{FM}}$ et $C = \mathbb{E}\| Y - \mathbf{u}_t(\mathbf{x}) \|^2$, terme qui ne dépend pas de $\boldsymbol{\theta}$. $\blacksquare$

<!--en:b944b624-->
La démonstration tient en une ligne parce que le lemme fait tout le travail, et le théorème n'exige aucune hypothèse sur le chemin au-delà d'une cible de carré intégrable. Il affirme uniquement que la régression possède le bon minimiseur. Le fait que ce minimiseur transporte effectivement $p_1$ sur $p_0$ lorsqu'on l'intègre de $t = 1$ à $t = 0$ est garanti par la proposition précédente. La constante $C$ est la variance conditionnelle de la cible : elle mesure à quel point les vitesses individuelles traversant un même point se contredisent, de sorte que la perte CFM d'un champ parfait vaut $C$, et non zéro. Nous appelons $C$ le *plancher* de la perte. Le score matching par débruitage possède exactement la même structure, le score du noyau de bruitage jouant le rôle de quantité individuelle et le score marginal celui de moyenne a posteriori.

<!--en:ab65d449-->
Aucun solveur n'apparaît dans cette perte, et aucune trajectoire n'est intégrée durant l'entraînement. Le modèle de la :numref:`sec_mdl-neural-odes`, entraîné à travers dix pas d'Euler, atteignait ses cibles en dix pas mais les manquait dès qu'on l'intégrait plus finement : il s'était ajusté à un programme à dix étapes. Ce qu'ajuste la présente régression, c'est un champ continu, et le nombre de pas est choisi librement a posteriori.

<!--en:fdbff87d-->
### Score, bruit et vitesse

<!--en:e34501f4-->
La proposition sur la vitesse marginale réclame des taches conditionnelles de vitesse connue, et nous n'en avons encore précisé aucune. La première famille est déjà en notre possession : les chemins gaussiens de la section précédente sont des chemins de probabilités de ce type, et sur eux la vitesse n'a rien d'un objet nouveau. Supposons qu'un réseau ait été entraîné à prédire le bruit, comme le sont les modèles de diffusion. Faut-il lancer un second entraînement pour obtenir une vitesse ? Nullement. Le score, le bruit, le point débruité et la vitesse sont tous des fonctions affines d'une seule et même moyenne a posteriori : un réseau ayant appris le bruit a appris du même coup les trois autres.

<!--en:bfb0f5b5-->
Conditionnons par un point de données, $\mathbf{z} = \mathbf{x}_0$, et considérons le chemin

<!--en:ab90d30d-->
de coefficients lisses $(\alpha_t, \sigma_t)$ vérifiant $(\alpha_0, \sigma_0) = (1, 0)$ et $(\alpha_1, \sigma_1) = (0, 1)$. La tache centrée en $\alpha_t \mathbf{x}_0$ a pour largeur $\sigma_t$ : en $t = 0$ c'est le point de données, en $t = 1$ le bruit. On reconnaît le noyau de bruitage de la section précédente, dont l'extrémité de bruit est placée en $t = 1$.

<!--en:0e8b071d-->
Commençons par le cas le plus élémentaire : des données gaussiennes $x_0 \sim \mathcal{N}(0, s_0^2)$ en dimension un le long du chemin cosinus $\alpha_t = \cos\frac{\pi t}{2}$, $\sigma_t = \sin\frac{\pi t}{2}$. La loi marginale est $\mathcal{N}(0, s_t^2)$ avec $s_t^2 = \alpha_t^2 s_0^2 + \sigma_t^2$, le score vaut $-x/s_t^2$ et la vitesse s'écrit $u_t(x) = (\dot{s}_t/s_t)\, x$ : un nuage gaussien se contente de se dilater ou de se contracter (exercice :exref:`ex_mdl-flow-matching-transport-kinetic-energy`). Pour $s_0 = 2$ en $t = \tfrac12$, nous obtenons $s_t^2 = 2.5$, et une particule située en $x$ a pour vitesse $-0.94\, x$. Le champ pointe vers l'intérieur car le bruitage contracte ce nuage, faisant passer sa largeur de $2$ en $t = 0$ à $1$ en $t = 1$. Un échantillonneur remonte ce champ à contre-courant et dilate de nouveau le nuage jusqu'à la largeur $2$. Pour $s_0 = 1$, chaque $p_t$ est la gaussienne centrée réduite et le nuage reste immobile : $u \equiv 0$.

<!--en:794b3b72-->
**Proposition (identité score-vitesse).** *Pour le chemin gaussien de l':eqref:`eq_mdl-gaussian-path`, à tout instant $t$ tel que $\alpha_t, \sigma_t > 0$ et sur $\{p_t > 0\}$, la vitesse marginale est une fonction affine du score marginal :*

<!--en:0c7fccc5-->
La vitesse est la somme d'un multiple de la position et d'un multiple du score, et le calendrier de bruit fixe à lui seul ces deux coefficients. Les données n'interviennent qu'à travers le score. Le crochet précédant le score vaut $\sigma_t^2\, \frac{d}{dt} \log(\sigma_t/\alpha_t)$, quantité strictement positive dès que le rapport bruit sur signal croît, comme c'est le cas sur tous les chemins que nous employons. L'identité peut alors s'inverser pour exprimer le score, si bien que chacun des deux champs détermine entièrement l'autre.

<!--en:280ae437-->
**Démonstration.** Montrons que les deux membres sont des fonctions affines d'une même moyenne a posteriori, $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$. Dériver le chemin fournit la vitesse conditionnelle $\dot{\mathbf{x}}_t = \dot{\alpha}_t \mathbf{x}_0 + \dot{\sigma}_t \boldsymbol{\epsilon}$, avec $\boldsymbol{\epsilon} = (\mathbf{x} - \alpha_t \mathbf{x}_0)/\sigma_t$. En prenant la moyenne a posteriori conformément à l':eqref:`eq_mdl-marginal-velocity`,

<!--en:060c3062-->
De son côté, le score marginal est la moyenne a posteriori des scores des noyaux gaussiens, ce qui correspond à la formule de Tweedie établie à la section précédente. Le noyau $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$ ayant pour score $(\alpha_t \mathbf{x}_0 - \mathbf{x})/\sigma_t^2$, nous avons

<!--en:3e784aba-->
Reporter cette expression de $\hat{\mathbf{x}}_0$ dans la vitesse et regrouper les termes en $\mathbf{x}$ et en $\nabla \log p_t$ livre l':eqref:`eq_mdl-score-velocity`. $\blacksquare$

<!--en:a3a0f932-->
Deux cas particuliers méritent d'être explicités. Sur un chemin à préservation de variance, $\alpha_t^2 + \sigma_t^2 = 1$, d'où $\sigma_t \dot{\sigma}_t = -\alpha_t \dot{\alpha}_t$, et le coefficient devant le score se réduit à $\dot{\alpha}_t/\alpha_t$ : $\mathbf{u}_t(\mathbf{x}) = \frac{\dot{\alpha}_t}{\alpha_t}\big(\mathbf{x} + \nabla \log p_t(\mathbf{x})\big)$. Pour l'EDS à préservation de variance de la section précédente, $\alpha_t = \exp\big(-\tfrac12 \int_0^t \beta(s)\, ds\big)$, de sorte que $\dot{\alpha}_t/\alpha_t = -\tfrac12 \beta(t)$ et la vitesse vaut $-\tfrac12 \beta(t) \big(\mathbf{x} + \nabla \log p_t(\mathbf{x})\big)$. On retrouve exactement la vitesse du flot de probabilité $\mathbf{f} - \tfrac12 g^2 \nabla \log p_t$ (:numref:`sec_mdl-continuity-equation`) pour $\mathbf{f} = -\tfrac12 \beta\, \mathbf{x}$ et $g^2 = \beta$. Sur ce chemin, la vitesse du flow matching et l'EDO de flot de probabilité définissent exactement le même champ sur la même horloge. Le chemin cosinus de l'exemple gaussien préserve lui aussi la variance, ce qui permet d'y vérifier la formule : $\nabla \log p_t = -x/s_t^2$ donne $\frac{\dot\alpha_t}{\alpha_t}(1 - 1/s_t^2)\, x = \alpha_t \dot{\alpha}_t (s_0^2 - 1)\, x / s_t^2$, soit précisément le taux d'étirement $\dot{s}_t/s_t$ trouvé plus haut.

<!--en:e8848e47-->
Sur le chemin rectiligne $\alpha_t = 1 - t$, $\sigma_t = t$, que nous utiliserons dans tout le reste de la section, l'identité s'écrit $\mathbf{u}_t(\mathbf{x}) = -\big(\mathbf{x} + t\, \nabla \log p_t(\mathbf{x})\big)/(1 - t)$.

<!--en:20278f14-->
Cette même moyenne a posteriori sous-tend les différentes cibles sur lesquelles les réseaux sont entraînés en pratique (:numref:`tab_mdl-score-noise-velocity`).

<!--en:12301ce5-->
:Cibles d'entraînement d'un réseau sur un chemin gaussien. Chaque ligne indique la quantité prédite par le réseau, la moyenne a posteriori qu'elle estime et sa formule de conversion à partir du score. Le terme de $\mathbf{v}$-prédiction provient de la littérature ; sur le chemin cosinus, sa cible $\alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ vaut $2/\pi$ fois la cible de vitesse.

<!--en:ebe37e77-->
| Prédiction du réseau | Moyenne a posteriori | À partir du score $\mathbf{s} = \nabla \log p_t$ |

<!--en:bfe51d11-->
| score $\mathbf{s}_{\boldsymbol{\theta}}$ | $\nabla \log p_t(\mathbf{x})$ | $\mathbf{s}$ |

<!--en:e69a4837-->
| bruit $\hat{\boldsymbol{\epsilon}}$ | $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t = \mathbf{x}]$ | $-\sigma_t\, \mathbf{s}$ |

<!--en:d7f1b1bc-->
| point débruité $\hat{\mathbf{x}}_0$ | $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ | $(\mathbf{x} + \sigma_t^2\, \mathbf{s})/\alpha_t$ |

<!--en:12bf8309-->
| vitesse $\mathbf{u}_{\boldsymbol{\theta}}$ | $\mathbb{E}[\dot{\mathbf{x}}_t \mid \mathbf{x}_t = \mathbf{x}]$ | l'identité de l':eqref:`eq_mdl-score-velocity` |

<!--en:eabd397e-->
| $\mathbf{v}$-prédiction $\hat{\mathbf{v}}$ | $\mathbb{E}[\alpha_t \boldsymbol{\epsilon} - \sigma_t \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ | $-\tfrac{\sigma_t}{\alpha_t}\, \mathbf{x} - \sigma_t\, \tfrac{\alpha_t^2 + \sigma_t^2}{\alpha_t}\, \mathbf{s}$ |

<!--en:213e5aa6-->
Chaque ligne étant une fonction affine dépendante de $t$ de la même moyenne a posteriori, un réseau entraîné sur l'une quelconque de ces lignes définit immédiatement toutes les autres. Savoir quelle ligne est la plus facile à apprendre est une question distincte, liée à la variance des cibles d'entraînement aux deux extrémités du chemin (exercice :exref:`ex_mdl-flow-matching-transport-target-conditioning`). Un prédicteur de bruit est donc aussi un champ de vitesse : les échantillonneurs de cette section s'y appliquent directement après la conversion du :numref:`tab_mdl-score-noise-velocity`.

<!--en:5fa852f0-->
### Exemple : deux points en dimension un

<!--en:ad7ffbae-->
Avant de comparer différents chemins, traitons complètement un exemple explicite. Pour le jeu de données à deux points évoqué en ouverture, tous les objets introduits jusqu'ici possèdent une expression fermée, qui met à nu l'échec que la :numref:`sec_mdl-rectified-flow` viendra corriger. Les données valent $x_0 = \pm a$ avec probabilité $\tfrac12$ chacune, pour $a = 2$ : ce sont les deux modes du mélange fil rouge du chapitre dépourvus de leur largeur. Le bruit suit $\epsilon \sim \mathcal{N}(0, 1)$, tiré indépendamment de $x_0$. Nous choisissons le chemin gaussien $\alpha_t = 1 - t$ et $\sigma_t = t$, qui relie chaque point de données à son point de bruit par un segment parcouru à vitesse constante : $x_t = (1 - t)\, x_0 + t\, \epsilon$, de vitesse $\dot{x}_t = \epsilon - x_0$.

<!--en:a7bf46bd-->
Prenons le point de données pour variable de conditionnement, $\mathbf{z} = x_0$. Sachant $x_0$, la position $x_t$ suit la loi $\mathcal{N}((1 - t)\, x_0, t^2)$, de densité strictement positive pour $t > 0$, si bien que la proposition sur la vitesse marginale s'applique. Éliminer $\epsilon = (x - (1 - t)\, x_0)/t$ permet d'exprimer la vitesse en fonction de la position courante : $u_t(x \mid x_0) = (x - x_0)/t$. Parcourue à rebours du temps, la particule se dirige tout droit vers son point de données à la vitesse exacte qui l'y fait atterrir en $t = 0$.

<!--en:45fa611d-->
Pour moyenner cette vitesse, il nous faut la loi a posteriori de $x_0$ en un point $x$. Le rapport des cotes a posteriori de $+a$ contre $-a$ en $x$ est égal au rapport des deux densités gaussiennes. Dans l'exposant, les termes $x^2$ et $(1 - t)^2 a^2$ se simplifient et seul survit le terme croisé, de sorte que le rapport des cotes vaut $\exp\big(2 (1 - t)\, a x / t^2\big)$ et la moyenne a posteriori s'écrit $\mathbb{E}[x_0 \mid x_t = x] = a \tanh\big((1 - t)\, a x / t^2\big)$. La vitesse marginale est par conséquent

<!--en:5107564b-->
Parcouru à rebours du temps, le nuage situé en $x$ se dirige vers la moyenne des deux cibles pondérées par leur plausibilité respective depuis $x$, à la vitesse requise pour arriver à l'heure. En $(t, x) = (0.5, 0.5)$, la vitesse vaut $-2.86$ ; en $(0.7, -1)$, elle vaut $0.97$. Trois propriétés se lisent directement sur l':eqref:`eq_mdl-two-point-velocity`, et la :numref:`fig_mdl-dyn-two-point-flow` illustre les deux premières.

<!--en:185924fb-->
* **En $t = 1$, le champ vaut $u_1(x) = x$.** L'échantillon de bruit ne porte aucune information sur sa cible, si bien que la moyenne a posteriori se réduit à la moyenne des données, égale à $0$. Un unique pas d'Euler de $t = 1$ à $t = 0$, $x \mapsto x - u_1(x)$, envoie *chaque* échantillon en $0$. Ce phénomène vaut pour n'importe quelle loi de données sous couplage indépendant : $\mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \boldsymbol{\epsilon} = \mathbf{x}] = \mathbf{x} - \mathbb{E}[\mathbf{x}_0]$, de sorte qu'un seul pas du champ exact écrase tous les points sur la moyenne des données.

<!--en:c34cdaf6-->
* **L'origine commence par attirer, puis repousse.** Lorsque $t$ décroît, l'échantillonneur progresse à l'opposé de $u_t$ : une pente strictement positive à l'origine attire donc les particules vers $0$, tandis qu'une pente strictement négative les en écarte. Or cette pente vaut $\partial_x u_t(0) = \big(1 - (1 - t)\, a^2/t^2\big)/t$ : $+0.56$ en $t = 0.9$, zéro en $t^* = 2\sqrt{2} - 2 \approx 0.83$ (racine de $(1 - t)\, a^2 = t^2$), $-0.31$ en $t = 0.8$ et $-14$ en $t = 0.5$. Les particules proches de $0$ dérivent d'abord vers l'origine jusqu'à ce que $t$ descende en $t^*$, et ne bifurquent vers un mode que plus tard : le flot choisit tardivement son mode. Loin de l'origine, la fonction $\tanh$ sature et $u_t \approx (x \mp a)/t$, retrouvant la vitesse conditionnelle elle-même.

<!--en:a517602b-->
* **Le plancher de perte s'accumule près du bruit.** La cible $\epsilon - x_0$ a pour carré moyen $a^2 + 1 = 5$. Sur ce total, $C = \mathbb{E}_t \mathbb{E}_x \textrm{Var}(x_0 \mid x_t)/t^2 \approx 2.0$ provient du plancher irréductible, avec $\textrm{Var}(x_0 \mid x_t = x) = a^2 \operatorname{sech}^2\big((1 - t)\, a x/t^2\big)$, et les $3.0$ restants correspondent au carré moyen de la vitesse marginale. La quasi-totalité de $C$ provient de $t > 0.5$, là où les deux taches se chevauchent et où la position ne permet pas encore de savoir vers quel point se dirige la particule. En dessous de $t = 0.4$, l'ambiguïté est levée et seul un millième environ du plancher s'y accumule, bien que la vitesse conditionnelle $(x - x_0)/t$ y croisse sans borne (exercice :exref:`ex_mdl-flow-matching-transport-late-decisions`).

<!--en:36cab35f-->
![Deux points de données en $\pm 2$ et un bruit gaussien centré réduit sous couplage indépendant ; l'échantillonnage remonte du bruit en $t=1$ (à droite) vers les données en $t=0$ (à gauche). (a) Trajectoires du flot marginal exact superposées aux bandes à un écart-type des deux taches conditionnelles : tant que $t$ n'est pas descendu à $t^*=0.83$, toutes les trajectoires convergent vers $0$, et celles parties près de $0$ ne bifurquent vers un mode qu'en dessous de $t\approx 0.6$. (b) La vitesse $u_t(x)$ vaut $x$ en $t=1$, sa pente à l'origine devient négative et raide lorsque $t$ diminue, et elle tend vers $(x\mp 2)/t$ loin de l'origine.](../img/mdl-dyn-two-point-flow.svg)

<!--en:5ca1050f-->
La cellule évalue d'abord la pente à l'origine par différence finie aux trois instants mentionnés dans la deuxième propriété. Elle met ensuite la première propriété à l'épreuve et examine l'effet d'un nombre accru de pas : elle intègre le champ exact de $t = 1$ à $t = 0$ en $1$, $2$, $4$ et $8$ pas d'Euler égaux à partir de l'ensemble de la loi du bruit, puis affiche la fraction de masse atterrissant à moins de $0.1$ d'un point de données ainsi que la moyenne finale de $|x|$. La loi du bruit étant représentée par une grille fine pondérée par la densité gaussienne, rien dans la sortie n'est aléatoire.

<!--en:58c770fb-->
Les pentes affichées concordent exactement avec la formule. Après un seul pas d'Euler, aucune masse ne se trouve près d'un point de données et la moyenne de $|x|$ vaut $0$ : tous les échantillons tombent sur la moyenne des données. Le souhait formulé en ouverture échoue donc dès son premier test : chaque trajectoire conditionnelle a beau être rectiligne, le flot marginal est courbe, et l'unique grand pas que nous espérions effectuer écrase tous les échantillons sur la moyenne.

<!--en:dce1163b-->
Ajouter quelques pas répare vite les dégâts : deux pas amènent un peu plus d'un tiers de la masse sur les points de données, quatre la totalité à environ un pour cent près, et huit la quasi-totalité. Si peu de pas suffisent, c'est parce que le dernier pas de toute grille aboutit sur la moyenne a posteriori $a \tanh(\cdot)$, qui vaut $\pm a$ partout où les pas précédents ont suffisamment éloigné la particule de l'origine (exercice :exref:`ex_mdl-flow-matching-transport-late-decisions`). Mais économiser des pas était justement notre objectif initial. Comment coupler le bruit aux données afin que le flot lui-même devienne rectiligne – et qu'un seul pas suffise – fait l'objet de la :numref:`sec_mdl-rectified-flow`.

<!--en:ff5472b8-->
## Flot rectifié

<!--en:f7239a13-->
### Chemins rectilignes et croisements

<!--en:952d2453-->
L'exemple à deux points utilisait des chemins conditionnels rectilignes. En dimension $d$, la même construction associe un échantillon de données $\mathbf{x}_0$ à un échantillon de bruit $\boldsymbol{\epsilon}$, tirés indépendamment, et les relie par un segment de droite parcouru à vitesse constante :

<!--en:da05c4ed-->
La vitesse conditionnelle ne dépend pas de $t$, et la perte CFM de l':eqref:`eq_mdl-cfm-loss` devient l'objectif du **flot rectifié** :cite:`Liu.Gong.Liu.2022,Lipman.Chen.BenHamu.ea.2022`

<!--en:b2c0e0bd-->
L'entraînement tire des données et du bruit, interpole linéairement entre eux et effectue une régression sur leur différence. Tout l'algorithme tient en cela. Son nom anticipe la suite : *rectifié* signifie redressé, et c'est bien rectiligne que devient le flot une fois le couplage corrigé. Le flot issu de paires indépendantes, comme nous venons de le constater, ne l'est pas.

<!--en:48140606-->
Un point technique mérite d'être précisé. Avec un bruit gaussien, nous pourrions conditionner par $\mathbf{x}_0$ seul, comme dans l'exemple à deux points, et la proposition sur la vitesse marginale s'appliquerait directement. Conditionner par la paire complète est ce qui nous permettra ensuite de modifier le couplage ; mais à paire fixée, un point glissant le long d'un segment n'admet pas de densité, de sorte que la proposition ne s'applique pas telle quelle. Sa conclusion demeure néanmoins vraie, par le même calcul appliqué à l'espérance $\mathbb{E}\,\varphi(\mathbf{x}_t)$ d'une fonction test lisse $\varphi$ (exercice :exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`).

<!--en:1d8565b0-->
Pourquoi le flot s'incurve-t-il ? Deux segments qui se croisent en $(\mathbf{x}, t)$ fournissent à la moyenne a posteriori de l':eqref:`eq_mdl-marginal-velocity` deux directions différentes (:numref:`fig_mdl-dyn-fm-paths`). Une fonction ne prenant qu'une seule valeur en chaque point, le champ en fait la moyenne. Or une EDO dont le champ est lipschitzien en $\mathbf{x}$ admet une unique trajectoire passant par chaque point (:numref:`sec_mdl-ode-existence-uniqueness`), si bien que deux trajectoires du flot appris ne peuvent jamais se rencontrer : là où les segments se croisent, les trajectoires s'écartent l'une de l'autre en s'incurvant.

<!--en:5b6d87aa-->
![Trois paires données-bruit en dimension un reliées par des segments rectilignes (en pointillés), dont deux se croisent (×). Aux points de croisement, la vitesse marginale moyenne leurs directions, de sorte que les trajectoires de son flot (traits pleins), parcourues du bruit en $t = 1$ vers les données en $t = 0$, s'incurvent sans jamais se couper. Chaque trajectoire aboutit sur un point de données différent de celui de son segment initial, et les trajectoires arrivent dans le même ordre qu'au départ.](../img/mdl-dyn-fm-paths.svg)

<!--en:2ec1e4c0-->
L'objectif visé est un champ dont les trajectoires soient des droites parcourues à vitesse constante. Un tel champ demeure constant le long de chaque trajectoire, rendant exact un unique pas d'Euler de n'importe quelle longueur. Le couplage indépendant est bien loin de cet idéal. Comme la perte est déjà minimisée par le bon champ et que les segments individuels sont aussi droits qu'ils peuvent l'être, la seule liberté qu'il reste à modifier est le choix du point de bruit associé à chaque point de données.

<!--en:2cca61cc-->
### Exemple : les deux croissants

<!--en:d38f3796-->
L'exemple à deux points disposait d'une formule explicite, et celle-ci montrait qu'un seul pas échoue. De combien de pas un réseau de neurones entraîné a-t-il besoin sur des données dépourvues de formule fermée ? Prenons le jeu des deux croissants entrelacés dans le plan, entraînons-y un petit réseau et comptons. Pour évaluer la qualité des échantillons produits, nous utilisons le **carré de la distance d'énergie** :cite:`Szekely.Rizzo.2013` entre deux lois $P$ et $Q$ admettant des moments d'ordre un finis,

<!--en:dbff5550-->
où $X, X' \sim P$ et $Y, Y' \sim Q$ sont indépendants. Cette quantité compare la distance moyenne entre un point de $P$ et un point de $Q$ aux distances moyennes internes à chacune des deux lois. Székely et Rizzo appellent cette expression elle-même la distance d'énergie ; nous parlons ici de son carré car c'est sa racine carrée qui définit une distance au sens métrique. Il s'agit du carré d'une MMD (:numref:`sec_mdl-ipm-mmd`), qui ne s'annule que si $P = Q$. Nous l'estimons à partir de deux échantillons au moyen de la U-statistique sans biais, et tous les scores cités ci-dessous désignent ce carré de distance.

<!--en:c925cdd1-->
La cellule construit les données, normalisées pour avoir une moyenne nulle et une variance unité sur chaque coordonnée, un échantillon de validation mis de côté de $2{,}048$ points, ainsi qu'un tableau de bruit `z_eval` réutilisé par toutes les comparaisons ultérieures. Elle évalue ensuite deux références face à l'échantillon de validation : un nouvel échantillon issu de la vraie loi des données, et une masse ponctuelle placée à la moyenne des données, qui correspond au résultat d'un unique pas d'Euler du champ exact.

<!--en:b3a1d975-->
Deux échantillons tirés de la même loi obtiennent un score situé à quelques millièmes de zéro, ce qui indique le pouvoir de résolution de la métrique pour cette taille d'échantillon. La masse ponctuelle obtient un score d'environ $0.9$.

<!--en:31aa1892-->
Le modèle est un petit réseau à activation tanh qui prend $(\mathbf{x}, t)$ en entrée et renvoie une vitesse ; la fonction `field` l'évalue. La fonction `train_rf` accepte en argument un générateur de paires afin que nous puissions modifier le couplage par la suite. Elle renvoie le réseau entraîné ainsi que sa perte moyennée sur les $500$ derniers mini-lots – car un mini-lot isolé fluctue – et sur les deux coordonnées, de sorte que la valeur affichée correspond à $\mathcal{L}_{\mathrm{RF}}/2$.

<!--en:4f1cdea5-->
La première exécution couple le bruit et les données indépendamment. D'après le théorème CFM, sa perte ne peut descendre jusqu'à zéro, et le niveau auquel elle plafonne mesure l'intensité des croisements entre segments. Le plancher $C$ est la variance conditionnelle de $\boldsymbol{\epsilon} - \mathbf{x}_0$ sachant $\mathbf{x}_t$, moyennée sur $t$. Pouvons-nous le connaître avant même d'entraîner le moindre réseau ? Pour un jeu d'entraînement fini, oui, sans aucun réseau. Sachant $\mathbf{x}_t$, la loi a posteriori de $\mathbf{x}_0$ attribue à chaque point d'entraînement $\mathbf{x}_0'$ un poids proportionnel à $\exp\big(-\|\mathbf{x}_t - (1 - t)\, \mathbf{x}_0'\|^2 / 2t^2\big)$. Comme la cible s'écrit $\boldsymbol{\epsilon} - \mathbf{x}_0 = (\mathbf{x}_t - \mathbf{x}_0)/t$, sa variance conditionnelle est égale à la variance a posteriori de $\mathbf{x}_0$ divisée par $t^2$. La fonction `pairing_floor` moyenne cette quantité sur $4{,}000$ tirages de $(t, \mathbf{x}_0, \boldsymbol{\epsilon})$ puis divise le résultat par deux, puisque `train_rf` rapporte la perte par coordonnée.

<!--en:710c0a25-->
Ce plancher vaut environ $1.37$ par coordonnée, avec une fluctuation sur la deuxième décimale d'un tirage à l'autre. Un réseau parfait s'arrêterait exactement là. Le nôtre dispose de deux couches cachées de $256$ unités et de $10{,}000$ itérations portant chacune sur un mini-lot de $2{,}048$ paires pour s'en approcher.

<!--en:ec4da3ff-->
La perte se stabilise autour de $1.4$ par coordonnée, à quelques centièmes seulement du plancher. Une perte de $1.4$ ne traduit donc nullement un mauvais ajustement : sa quasi-totalité provient du désaccord entre segments sécants, qu'aucun réseau ne peut supprimer. En vertu du théorème CFM, seul l'excédent au-dessus du plancher constitue l'erreur propre du champ appris.

<!--en:e7dbdad2-->
Ces quelques centièmes ne sont toutefois pas aussi négligeables qu'il y paraît. La cible a un carré moyen égal à $2$ par coordonnée – un provenant du bruit et un des données normalisées – dont $1.37$ appartient au plancher. Le champ marginal lui-même n'a donc qu'un carré moyen d'environ $0.6$, et son erreur relative représente quelques pour cent de cette valeur. Nous retrouverons la trace de cette erreur dans les échantillons générés.

<!--en:3a8c6386-->
L'échantillonnage intègre $\dot{\mathbf{x}} = \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ de $t = 1$ jusqu'à $0$ par la méthode d'Euler (:numref:`sec_mdl-euler-runge-kutta`) : $K$ pas de longueur $1/K$, dont chacun retranche $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)/K$ aux instants $t = 1, 1 - 1/K, \ldots, 1/K$. La fonction `euler_path` renvoie la trajectoire complète, de forme `(steps + 1, n, 2)`, dont la dernière ligne fournit l'échantillon généré.

<!--en:424e78e0-->
Un seul pas du champ exact produirait la masse ponctuelle dont le score valait $0.9$. Pour le champ entraîné, la cellule intègre le tableau de bruit `z_eval` en $K = 1, 2, 4, \ldots, 64$ pas et trace le carré de la distance d'énergie aux données de validation en échelle log-log. L'estimateur étant sans biais, il peut prendre des valeurs légèrement négatives à la limite de résolution de la métrique ; le graphique les tronque à $10^{-3}$.

<!--en:619894fe-->
Un seul pas obtient un score de $0.7$ à $0.75$, du même ordre de grandeur que la masse ponctuelle en la moyenne ($0.9$) : le réseau a appris, quoique imparfaitement, l'effondrement opéré par le champ exact en $t = 1$. Deux pas descendent entre $0.16$ et $0.19$, quatre entre $0.03$ et $0.04$, huit autour de $0.01$ ou moins, et à partir de seize pas le score demeure à quelques millièmes de zéro. Cette décroissance correspond à l'élimination de l'erreur de discrétisation d'Euler. Ce qui subsiste au-delà est l'erreur du champ appris, aussi faible que ce que la métrique peut discerner avec $2{,}048$ points. Augmenter le nombre de pas améliore le résultat, comme il se doit pour un champ ajusté sans solveur ; à l'inverse, le champ entraîné à travers dix pas d'Euler à la :numref:`sec_mdl-neural-odes` se dégradait lorsqu'on raffinait son pas d'intégration.

<!--en:8ca61300-->
Un score global reste un simple nombre, et il vaut la peine d'observer visuellement ce qu'il résume. La cellule suivante affiche les nuages générés en $1$, $2$, $8$ et $32$ pas, placés à côté des données de validation.

<!--en:4ad3186c-->
Un pas produit un amas autour de la moyenne, et deux pas une bande inclinée. Huit pas déploient le nuage en deux croissants, tout en laissant de nombreux points éparpillés entre eux. Trente-deux pas nettoient la plupart de ces points parasites et dessinent deux croissants bien séparés, semblables aux données du dernier panneau. En les observant côte à côte avec les vraies données, on remarque toutefois qu'ils sont légèrement plus épais et qu'il subsiste quelques points isolés dans les interstices. Augmenter encore le nombre de pas ne les fait pas disparaître : ces défauts appartiennent au champ appris et non au solveur ; ils constituent la traduction visuelle des quelques centièmes séparant la perte de son plancher.

<!--en:17b2f67b-->
Le score numérique peine à détecter ces fines imperfections. Comme il compare des distances moyennes entre points, il renseigne sur l'emplacement global de la masse bien avant de refléter la netteté des contours, si bien qu'un score atteignant le seuil de résolution de la métrique ne garantit pas des échantillons aussi nets que les données originales. Ce qu'un plus grand nombre de pas élimine bel et bien, en revanche, c'est l'erreur du solveur – au prix, selon cette métrique, de seize à trente-deux évaluations du réseau par échantillon. Tel est le coût de la courbure introduite dans le flot par le couplage indépendant.

<!--en:e53c3e6a-->
### Reflow

<!--en:a61f04d2-->
Puisque c'est le couplage indépendant qui incurve le flot, le modèle entraîné lui-même permet d'en construire un meilleur. Intégrons son EDO à partir de nouveaux tirages de bruit et associons chaque point de bruit $\boldsymbol{\epsilon}$ au point d'arrivée $\hat{\mathbf{x}}_0(\boldsymbol{\epsilon})$ auquel il aboutit. Les trajectoires d'un même flot ne se croisant jamais, ces nouvelles paires se croisent beaucoup moins que des paires indépendantes. Réentraîner la même architecture sur ces nouvelles paires s'appelle **Reflow** :cite:`Liu.Gong.Liu.2022`.

<!--en:69c5947e-->
Ce réappariement risque-t-il de dégrader quoi que ce soit ? Il pourrait altérer les lois marginales aux extrémités, ou coupler des points plus éloignés qu'auparavant. Il ne fait ni l'un ni l'autre. L'ampleur des déplacements imposés par un couplage se mesure par son *coût de transport* $\mathbb{E}\, c(\mathbf{x}_1 - \mathbf{x}_0)$, espérance sur les paires d'une fonction convexe $c$ du déplacement, telle que le carré de sa norme. Dans l'énoncé qui suit, les majuscules désignent des trajectoires aléatoires : $\mathbf{X}_t$ est le segment rectiligne associé à une paire, et $\mathbf{Z}_t$ la trajectoire du flot issue du même point de bruit.

<!--en:22dfd93f-->
**Proposition (Reflow préserve les lois marginales et abaisse le coût de transport).** *Soit $(\mathbf{X}_0, \mathbf{X}_1)$ une paire formée d'un point de données et d'un point de bruit admettant des moments d'ordre deux finis, posons $\mathbf{X}_t = (1 - t) \mathbf{X}_0 + t \mathbf{X}_1$, notons $\mathbf{u}_t$ la vitesse marginale de ce chemin rectiligne, et soit $\mathbf{Z}_t$ la solution de $\dot{\mathbf{Z}}_t = \mathbf{u}_t(\mathbf{Z}_t)$ intégrée à rebours du temps depuis l'extrémité de bruit, $\mathbf{Z}_1 = \mathbf{X}_1$. Supposons que $\mathbf{X}_t$ admette une densité strictement positive pour tout $t > 0$ et que $\mathbf{u}_t$ soit continûment différentiable et lipschitzienne en $\mathbf{x}$ de constante indépendante de $t$, de sorte que ce flot soit bien défini. Alors : (i) $\mathbf{Z}_t$ a même loi que $\mathbf{X}_t$ pour tout $t$, et en particulier $\mathbf{Z}_0 \sim p_0$ ; (ii) pour toute fonction convexe $c$,*

<!--en:f59a3811-->
**Démonstration.** (i) La loi de $\mathbf{X}_t$ vérifie l'équation de continuité associée à $\mathbf{u}_t$, d'après la proposition sur la vitesse marginale appliquée à $\mathbf{z} = (\mathbf{X}_0, \mathbf{X}_1)$ sous sa forme faible couvrant les masses ponctuelles (exercice :exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`). La loi de $\mathbf{Z}_t$ la vérifie également, puisque $\mathbf{Z}_t$ évolue le long du champ $\mathbf{u}_t$. Toutes deux coïncident avec $p_1$ en $t = 1$, or deux solutions de l'équation de continuité pour un tel champ qui coïncident à un instant coïncident à tout instant. Ce résultat d'unicité est la seule étape que nous ne démontrons pas intégralement ici : la :numref:`sec_mdl-probability-flow-ode` en a donné la preuve pour des densités lisses strictement positives, où les deux log-densités varient au taux $-\nabla \cdot \mathbf{u}_t$ le long de chaque trajectoire, et nous l'admettons sous forme faible. (ii) Écrivons le déplacement comme une intégrale temporelle et appliquons deux fois l'inégalité de Jensen :

<!--en:50702307-->
La première inégalité est l'inégalité de Jensen appliquée à la moyenne temporelle. L'égalité utilise (i) pour remplacer $\mathbf{Z}_t$ par $\mathbf{X}_t$, puis la définition de la vitesse marginale. La dernière inégalité est l'inégalité de Jensen conditionnelle. $\blacksquare$

<!--en:9f16d6fb-->
Pour $c = \|\cdot\|^2$, la dernière étape retranche exactement la variance conditionnelle, de sorte que le coût diminue d'au moins le plancher de l'ancien couplage : $\mathbb{E}\|\mathbf{Z}_1 - \mathbf{Z}_0\|^2 \le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 - C$. Le plancher $C$, qui gênait l'entraînement initial, mesure précisément l'économie minimale garantie par une passe de Reflow. Là où aucun segment ne se croise, le plancher est nul et le réappariement n'a plus rien à gagner.

<!--en:716e7bdf-->
Les hypothèses de régularité de l'énoncé sont plus fortes que ce qu'autorisent nos exemples. Pour le modèle à deux points, comme pour tout jeu d'entraînement fini couplé indépendamment à un bruit gaussien, le champ marginal est lipschitzien sur $[\delta, 1]$ pour tout $\delta > 0$, mais pas jusqu'en $t = 0$ : la pente $-14$ observée en $t = 0.5$ croît sans borne lorsque $t \to 0$. La démonstration couvre alors le flot jusqu'à l'instant $\delta$ seulement : elle établit (i) pour $t \ge \delta$, et (ii) sous la forme $\mathbb{E}\, c\big((\mathbf{Z}_1 - \mathbf{Z}_\delta)/(1 - \delta)\big) \le \mathbb{E}\, c(\mathbf{X}_1 - \mathbf{X}_0)$. Nous ne justifions pas ici le passage à la limite $\delta \to 0$, et en ce sens les exemples qui suivent débordent du cadre strict de la proposition.

<!--en:6c3d8e88-->
Sur l'exemple à deux points, la conclusion se vérifie directement à la main. Un flot en dimension un préservant l'ordre, une passe de Reflow associe chaque point de bruit $\epsilon$ à $a \operatorname{sign}(\epsilon)$ (exercice :exref:`ex_mdl-flow-matching-transport-reflow-two-points`). Ce nouveau couplage coûte $a^2 - 2a\sqrt{2/\pi} + 1 = 1.81$ contre $a^2 + 1 = 5$ pour le couplage indépendant, et ses segments ne se croisent jamais : la seconde passe vérifie donc $C = 0$, et son champ s'intègre exactement en un seul pas d'Euler.

<!--en:4ab5f51f-->
Sur les deux croissants, la cellule tire $8{,}192$ nouveaux points de bruit, intègre le modèle entraîné sur $32$ pas afin d'obtenir leurs points d'arrivée, puis entraîne un second réseau avec `train_rf` sur ces paires fixes.

<!--en:d387454c-->
La perte de Reflow descend sous le millième, là où le premier entraînement plafonnait à $1.4$ : les nouveaux segments ne se croisent donc presque plus jamais. Un champ sans croisements étant quasi constant le long de ses trajectoires, quelques pas d'Euler devraient désormais suffire. La cellule suivante échantillonne les deux modèles en $1$, $2$ et $32$ pas à partir du même tableau de bruit.

<!--en:c1449198-->
Elle affiche également la moyenne du carré de la longueur des anciennes et des nouvelles paires, c'est-à-dire le coût borné par la proposition. Les anciennes paires coûtent $4$ : le bruit et les données normalisées ont chacun une variance unité sur chacune des deux coordonnées, et pour des tirages indépendants les variances s'additionnent. Le plancher du couplage indépendant, sommé sur les deux coordonnées, vaut le double de la valeur par coordonnée affichée plus haut, soit environ $2.75$. Pour le flot marginal exact, la proposition garantit donc de nouvelles paires dont le coût n'excède pas $1.25$ environ.

<!--en:c7d30a77-->
Un unique pas d'Euler du modèle après Reflow obtient le même score que trente-deux pas du modèle initial : un ou deux millièmes tout au plus, soit le seuil de résolution de la métrique, là où un seul pas du modèle initial culminait vers $0.7$. Il n'aurait pas pu faire mieux : entraîné à reproduire les points d'arrivée à $32$ pas du premier réseau, le réseau issu de Reflow hérite de l'erreur d'approximation du premier modèle en même temps que de ses échantillons.

<!--en:5d8cf2cf-->
Le carré moyen de la longueur des paires chute de $4$ à environ $0.3$, bien en dessous de la borne garantie de $1.25$. La marge provient de la toute première étape de la démonstration : l'inégalité de Jensen appliquée à la moyenne temporelle est loin d'être serrée sur les trajectoires fortement incurvées du premier flot.

<!--en:af54696b-->
La rectitude des trajectoires se mesure elle aussi directement, par l'écart moyen de chaque trajectoire à $32$ pas par rapport à la corde reliant ses deux extrémités.

<!--en:56fef9d5-->
Les trajectoires initiales s'écartent d'environ un quart d'unité de leur corde : elles commencent par plonger vers la moyenne – là où un pas d'Euler unique les abandonnait – avant de bifurquer tardivement vers les croissants. Après Reflow, elles restent à moins d'un demi-centième de leur corde, soit environ cinquante fois plus près, ce qui explique qu'un seul pas suffise désormais. Reflow redresse un flot, mais ne le rend pas optimal pour autant : en dimension supérieure à un, un flot peut être parfaitement droit et sans croisement tout en déplaçant la masse sur une distance plus grande que nécessaire.

<!--en:6380f076-->
## Transport optimal et rectitude

<!--en:c7e4097a-->
### Couplages et distance de Wasserstein

<!--en:edf38578-->
Reflow a abaissé le coût de transport. Jusqu'où ce coût peut-il descendre, et le flot associé au couplage le moins coûteux est-il rectiligne ? Rappelons le vocabulaire de la :numref:`sec_mdl-optimal-transport`. Un **couplage** $\pi$ de $p_0$ et $p_1$ est une loi conjointe sur les paires admettant ces deux marginales, autrement dit un plan précisant quelle quantité de masse voyage de chaque point source vers chaque point cible. La **distance de Wasserstein d'ordre 2** correspond au coût du plan le plus économique pour la distance quadratique,

<!--en:cd8383e7-->
où $\Pi(p_0, p_1)$ désigne l'ensemble des couplages. Ainsi, $W_2^2$ est le plus petit déplacement quadratique moyen permettant de transformer une loi en l'autre.

<!--en:8dd3b85e-->
À quoi ressemble le plan le moins coûteux ? Lorsque l'une des deux lois admet une densité et que toutes deux possèdent des moments d'ordre deux finis, ce plan est unique et ne scinde jamais la masse : il est donné par une application déterministe issue de la loi à densité. Dans notre cadre, cette loi est celle du bruit $p_1$, et l'application envoyant le bruit sur les données est le gradient d'une fonction convexe, appelée *application de Brenier*. C'est le théorème de Brenier :cite:`Brenier.1991`, que nous citons sans démonstration. Les données elles-mêmes n'ont nullement besoin d'admettre une densité : l'exemple à deux points n'en a pas, pas plus qu'un jeu d'entraînement fini tel que nos $8{,}192$ points des deux croissants. Sur la droite réelle, le théorème se visualise immédiatement : la dérivée d'une fonction convexe d'une variable étant croissante au sens large, l'application optimale préserve l'ordre des points.

<!--en:0b33fa13-->
Le cas le plus simple est celui d'une gaussienne en dimension un, avec des données $\mathcal{N}(m, s^2)$, $s > 0$, et un bruit $\mathcal{N}(0, 1)$. Le couplage trié envoie chaque quantile sur le même quantile, $x_0 = m + s\epsilon$, pour un coût $\mathbb{E}(m + s\epsilon - \epsilon)^2 = m^2 + (s - 1)^2$. Le couplage indépendant coûte quant à lui $\mathbb{E}(\epsilon - x_0)^2 = m^2 + 1 + s^2$. En dimension un, le couplage trié est optimal pour tout coût convexe : si deux paires se croisent, échanger leurs cibles ne peut qu'abaisser ou maintenir le coût (exercice :exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`d de la :numref:`sec_mdl-test-functions-transport`). Par conséquent,

<!--en:bd729f9e-->
Cette distance sépare nettement le coût de translation de la moyenne du coût de changement d'échelle de la largeur. Entre $\mathcal{N}(0, 4)$ et $\mathcal{N}(0, 1)$, elle vaut $1$, contre $5$ pour des paires indépendantes (panneaux (a) et (b) de la :numref:`fig_mdl-dyn-couplings-energy`) : le couplage indépendant gaspille quatre cinquièmes de son coût à faire se croiser des masses en sens opposés.

<!--en:f0bc16ce-->
Cela explique où aboutissent les trajectoires de la :numref:`fig_mdl-dyn-fm-paths`. En dimension un, les trajectoires d'un flot ne peuvent se croiser ; le flot préserve donc l'ordre, or l'unique couplage préservant l'ordre est le couplage optimal. Sur une droite, une seule passe de Reflow atteint par conséquent le transport optimal (exercice :exref:`ex_mdl-flow-matching-transport-reflow-two-points`).

<!--en:12016509-->
En dimension deux, l'absence de croisement ne suffit plus. Faisons tourner un nuage gaussien centré réduit autour de l'origine d'un quart de tour en un temps unité, au moyen du champ associant au point $(\xi_1, \xi_2)$ la vitesse $\tfrac{\pi}{2}\, (-\xi_2, \xi_1)$. Aucune trajectoire n'en croise une autre, et le nuage termine exactement dans sa loi de départ, si bien que $W_2^2(p_0, p_1) = 0$. Pourtant, chaque particule se déplace, à la vitesse $\tfrac{\pi}{2}\|\mathbf{x}\|$. C'est un manège : tout le monde voyage, mais la foule dans son ensemble ne bouge pas d'un pouce (panneau (c) de la :numref:`fig_mdl-dyn-couplings-energy`).

<!--en:8580af6b-->
Remplacer les arcs de cercle par leurs cordes ne corrige pas ce gaspillage. Associons chaque $\mathbf{x}_0$ à son image par quart de tour $\mathbf{R}\mathbf{x}_0$ et relions-les par un segment de droite. Les segments $\big((1 - t)\mathbf{I} + t\mathbf{R}\big)\mathbf{x}_0$ ne se croisent jamais, car cette matrice est inversible pour tout $t$, et chacun est parcouru à vitesse constante. On a donc $C = 0$ et Reflow laisse ce couplage totalement inchangé, alors qu'il coûte $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$ pour une distance optimale $W_2^2 = 0$. Sur une droite, se croiser est la seule façon de gaspiller du mouvement ; dans le plan, un couplage peut être rectiligne, exempt de tout croisement, et néanmoins sous-optimal. Le théorème de Brenier désigne précisément ce qui lui fait défaut : une application optimale est le gradient d'une fonction convexe, or un quart de tour n'est le gradient d'aucun potentiel, puisque la différentielle d'un gradient est une matrice symétrique tandis que $\mathbf{R}$ ne l'est pas.

<!--en:a1f4e0bf-->
![Trois façons de déplacer une gaussienne. (a) Couplage indépendant entre les données $\mathcal{N}(0,4)$ en $t=0$ et le bruit $\mathcal{N}(0,1)$ en $t=1$, tracé pour dix quantiles régulièrement espacés ($0.05, 0.15, \ldots, 0.95$) : les segments se croisent et le déplacement quadratique moyen vaut $5$. (b) Le couplage trié $x_0=2\epsilon$ ne se croise jamais et coûte $1$, soit le carré de la distance de Wasserstein. (c) Un nuage gaussien centré réduit dans le plan soumis à une rotation d'un quart de tour. Les arcs de rotation (en pointillés) ont une énergie cinétique égale à $\pi^2/2$. Les cordes reliant chaque point à son quart de tour (flèches) sont droites, ne se croisent jamais et coûtent $4$. Le nuage ayant même loi finale qu'au départ, $W_2^2=0$ : en dimension deux, un couplage rectiligne sans croisement n'est pas nécessairement optimal.](../img/mdl-dyn-couplings-energy.svg)

<!--en:888ad0c6-->
Un couplage ne retient que le point d'arrivée de chaque particule. Comment facturer le mouvement accompli en chemin ? Considérons une particule allant de $\mathbf{x}_1$ à $\mathbf{x}_0$ en un temps unité le long d'une trajectoire quelconque $\mathbf{x}_t$. D'après l'inégalité de Jensen appliquée à la moyenne temporelle,

<!--en:3655d4a6-->
avec égalité uniquement si le vecteur vitesse demeure constant. L'intégrale du carré de la vitesse est minimale le long de la ligne droite parcourue à allure constante, et elle pénalise le moindre détour comme la moindre variation d'allure. Sa moyenne sur l'ensemble des particules définit l'**énergie cinétique** d'un flot, $\int_0^1 \mathbb{E}\|\mathbf{u}_t(\mathbf{x}_t)\|^2\, dt$. Le manège circulaire possède ainsi une énergie cinétique égale à $(\pi/2)^2\, \mathbb{E}\|\mathbf{x}\|^2 = \pi^2/2 \approx 4.9$, intégralement dépensée en pure perte.

<!--en:84d234af-->
L'énergie cinétique permet également de classer différents flots partageant les mêmes lois extrémales. Comparons trois flots reliant les données $\mathcal{N}(0, 4)$ au bruit $\mathcal{N}(0, 1)$ : le flot rectiligne issu du couplage trié, le flot marginal des segments rectilignes sous couplage indépendant, et le chemin cosinus de la :numref:`sec_mdl-score-velocity-dictionary`. Lequel est le plus économe, et un flot assemblé à partir de segments droits bat-il nécessairement un chemin qui ne l'est pas ? Tous trois ayant des marginales gaussiennes $\mathcal{N}(0, s_t^2)$, leur vitesse s'écrit $(\dot{s}_t/s_t)\, x$ et leur énergie cinétique vaut $\int_0^1 \dot{s}_t^2\, dt$ (exercice :exref:`ex_mdl-flow-matching-transport-kinetic-energy`). La cellule vérifie d'abord les deux coûts de couplage, $5$ et $1$, en triant des échantillons.

<!--en:05e0cd24-->
Le flot rectiligne trié est le moins coûteux, avec une énergie cinétique égale à $W_2^2 = 1$. La surprise vient du classement des deux autres : les segments droits du couplage indépendant engendrent un flot marginal coûtant $1.86$, soit davantage que le chemin cosinus ($1.23$). Sa variance $s_t^2 = 4(1 - t)^2 + t^2$ commence en effet par diminuer lorsque $t$ descend de $1$ à $0.8$, avant de repartir à la hausse, obligeant les particules à se contracter vers l'intérieur puis à ressortir. Des segments conditionnels rectilignes associés à un mauvais couplage ne font pas un flot rectiligne.

<!--en:1fe155e5-->
### Le théorème de Benamou-Brenier

<!--en:2ad9cd9e-->
Le plus économique de nos trois flots coûtait exactement $W_2^2$, le coût du meilleur couplage. Ce n'est nullement une coïncidence propre aux gaussiennes : le flot le moins coûteux reliant deux lois coûte toujours exactement autant que le couplage le moins coûteux, et c'est précisément le flot qui transporte chaque paire de ce couplage optimal en ligne droite à vitesse constante. C'est le résultat le plus profond de la section : il relie le problème statique de l':eqref:`eq_mdl-w2`, qui apparie des extrémités, aux objets continus qu'entraîne le flow matching.

<!--en:2fc42dfc-->
**Théorème (Benamou-Brenier).** *Soient $p_0$ et $p_1$ deux lois ayant des moments d'ordre deux finis, dont l'une – ici le bruit $p_1$ – admet une densité. Disons qu'un couple $(p_t, \mathbf{u}_t)$ est admissible si $\mathbf{u}_t$ est continûment différentiable et lipschitzienne en $\mathbf{x}$ de constante indépendante de $t$, et si le couple vérifie l'équation de continuité avec pour extrémités $p_0$ et $p_1$. (i) Tout couple admissible a une énergie cinétique supérieure ou égale à $W_2^2(p_0, p_1)$. (ii) Relions par des segments rectilignes les paires d'un couplage optimal : si la vitesse marginale de ce chemin est admissible, son énergie cinétique vaut exactement $W_2^2(p_0, p_1)$, de sorte qu'en prenant le minimum sur les couples admissibles,* :cite:`Benamou.Brenier.2000`

<!--en:8a28541d-->
La condition de régularité de (ii) est satisfaite, par exemple, lorsque l'application de Brenier est un difféomorphisme lisse dont la différentielle et son inverse sont bornées. Sans cette hypothèse, l'égalité subsiste à condition de prendre le minimum sur les solutions faibles de l'équation de continuité à vitesse de carré intégrable. Nous ne démontrons pas cette version générale, bien que nos exemples en relèvent : le champ optimal pour les deux points a une pente en $1/t$ et n'est donc pas admissible au sens strict.

<!--en:aa1b2b0f-->
**Démonstration.** Encadrons la borne inférieure de l'énergie cinétique par $W_2^2$ par en dessous et par au-dessus. L'étape II fournit la minoration (i), et l'étape III établit (ii).

<!--en:e6608e07-->
I. *Tout flot définit un couplage.* Soit $\mathbf{Z}_t$ la solution de $\dot{\mathbf{Z}}_t = \mathbf{u}_t(\mathbf{Z}_t)$ intégrée à rebours du temps à partir de $\mathbf{Z}_1 \sim p_1$. En vertu du résultat d'unicité invoqué dans la proposition sur Reflow, $\mathbf{Z}_t \sim p_t$ pour tout $t$, de sorte que $(\mathbf{Z}_0, \mathbf{Z}_1)$ forme un couplage de $p_0$ et $p_1$.

<!--en:9d3d2c87-->
II. *Minoration.* Le coût de ce couplage est au moins égal à $W_2^2$, et l'inégalité de Jensen appliquée à la moyenne temporelle le majore par l'énergie cinétique :

<!--en:95e42b41-->
III. *Majoration.* Prenons un couplage optimal $\pi^\star$ et son interpolation rectiligne $\mathbf{X}_t = (1 - t)\mathbf{X}_0 + t\mathbf{X}_1$, de vitesse marginale $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t = \mathbf{x}]$. D'après la version faible de la proposition sur la vitesse marginale, ce couple vérifie l'équation de continuité avec les bonnes marginales aux extrémités, et par l'inégalité de Jensen conditionnelle son énergie cinétique vérifie

<!--en:f57ac540-->
Les deux bornes se rejoignent. $\blacksquare$

<!--en:f402ec81-->
Que nous dit ce théorème au sujet du modèle génératif ? Entraînons un flot rectifié sur un couplage optimal, et le vœu formulé en ouverture se trouve exaucé : le plancher de perte est nul, le champ exact demeure constant le long de chaque trajectoire, et un unique pas d'Euler de longueur unité l'intègre sans la moindre erreur. Ces deux propriétés correspondent aux cas d'égalité de la démonstration, dont nous avions déjà rencontré les deux inégalités dans la proposition sur Reflow. Lorsque le flot d'un couplage optimal est admissible, il atteint la borne inférieure : l'inégalité de l'étape III devient alors une égalité et la variance conditionnelle s'annule, ce qui signifie que les segments d'un couplage optimal ne se croisent pas. De même, l'inégalité de Jensen de l'étape II n'est une égalité que si chaque particule conserve un vecteur vitesse constant : tout flot optimal déplace donc ses particules en ligne droite à vitesse constante. La réciproque est fausse, comme l'a illustré le quart de tour : un flot peut être droit, sans croisement et exact en un seul pas sans être le moins coûteux ; il n'atteint $W_2^2$ que si son couplage sous-jacent est lui-même optimal (exercice :exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`).

<!--en:4566db42-->
Le couplage optimal constitue donc la cible idéale, et la pratique en propose deux approximations. Reflow réapparie les extrémités à l'aide du modèle lui-même. Un couplage par *transport optimal sur mini-lot* :cite:`Tong.Fatras.Malkin.ea.2023,Pooladian.BenHamu.DomingoEnrich.ea.2023` ne nécessite quant à lui aucun modèle préalablement entraîné : avant chaque pas de gradient, il réapparie les points de bruit et de données présents dans le mini-lot selon l'affectation minimisant la somme des distances au carré. L'exercice :exref:`ex_mdl-flow-matching-transport-minibatch-ot` entraîne le modèle des deux croissants avec cet appariement et mesure son effet sur le plateau de perte, sur le score en un pas et sur la longueur des paires. Aucune des deux méthodes ne découvre toutefois le véritable couplage optimal des deux lois : un plan calculé sur un mini-lot reste tributaire de la taille du lot, tandis que Reflow s'arrête dès qu'il rencontre un couplage sans croisement – optimal ou non, comme l'a montré le quart de tour – tout en héritant au passage des erreurs du premier réseau.

<!--en:eba4c8e0-->
## Échantillonnage avec un champ appris

<!--en:b534fa50-->
Redresser le flot est une première façon d'économiser des appels au réseau. La seconde consiste à mieux exploiter chaque appel : employer un solveur d'ordre supérieur, ou concentrer les pas de temps là où les trajectoires évoluent réellement. Cette voie est ouverte aussi bien à un score appris qu'à une vitesse apprise, puisque l'EDO de flot de probabilité de la :numref:`sec_mdl-score-based-generative-modeling` convertit tout score en champ de vitesse – et même, sur un chemin à préservation de variance, exactement en le champ qu'apprendrait le flow matching. Un échantillon coûte une évaluation du champ par étage du solveur, et toute la question est de savoir comment dépenser au mieux un budget fixé d'évaluations. Menons une expérience sur un champ dépourvu de toute erreur d'apprentissage, afin que chaque erreur observée soit imputable au seul solveur.

<!--en:cd2ad25d-->
La méthode de Heun est d'ordre deux, mais évalue le champ deux fois par pas. Vaut-elle ces deux évaluations ? Prenons l'EDO de flot de probabilité munie du score *exact* du mélange fil rouge – deux composantes centrées en $\pm 2$ de variance $0.25$ – sous le calendrier à préservation de variance où $\beta(t)$ croît linéairement de $0.1$ à $20$. La cellule intègre de $t = 1$ à $t = 0$ avec le schéma d'Euler et avec la méthode de Heun (:numref:`sec_mdl-euler-runge-kutta`), puis compare les points finaux issus de $8{,}000$ points initiaux à une solution de référence calculée par Heun en $800$ pas. Les deux méthodes reçoivent exactement les mêmes budgets de $10$ à $80$ évaluations du champ (ligne NFE du tableau affiché, pour « nombre d'évaluations de la fonction »), répartis sur deux grilles temporelles : des pas uniformes en $t$, et la grille *quadratique* $t_k = (1 - k/K)^2$ pour $k = 0, \ldots, K$, dont les pas se resserrent à l'approche des données en $t = 0$. L'erreur de Heun décroissant comme le carré du pas et celle d'Euler linéairement avec le pas, Heun doit nécessairement l'emporter pour un budget suffisant. Dix évaluations suffisent-elles ?

<!--en:3df3dc47-->
Sur la grille uniforme, les ordres de convergence respectifs se lisent bien dans les vitesses de décroissance : chaque doublement du budget divise l'erreur d'Euler par deux environ, et celle de Heun par un facteur grimpant d'environ trois vers quatre. À coût égal, pourtant, Heun s'incline à $10$ évaluations (environ $0.08$ contre $0.04$ pour Euler) ainsi qu'à $20$ (près de $0.03$ contre $0.02$), et ne prend l'avantage qu'à partir de $40$. Sur la grille quadratique, en revanche, Heun l'emporte pour tous les budgets, et dès $10$ évaluations son erreur, d'environ $0.03$, descend sous celle d'Euler sur l'une ou l'autre grille. Euler évolue à rebours : la grille quadratique fait plus que doubler son erreur. Sur ce champ et à petit budget, c'est donc la grille temporelle qui décide du vainqueur.

<!--en:9faa611e-->
Comment une méthode du premier ordre peut-elle battre une méthode du second ordre ? L'erreur finale est une somme d'erreurs locales signées commises à chaque pas, et des erreurs de signes opposés peuvent se compenser. La cellule suivante mesure l'ampleur de cette compensation. Elle relève l'erreur du $k$-e pas grossier issu d'un point de la trajectoire exacte, puis la multiplie par la sensibilité du point final à une perturbation introduite à cet instant, lue sur une trajectoire voisine du flot exact. Ce produit $c_k$ représente au premier ordre la contribution de ce pas à l'erreur finale. La cellule affiche deux tableaux : la fraction $|\sum_k c_k| / \sum_k |c_k|$ qui survit à la sommation, et le cumul $\sum_k |c_k|$ avant toute compensation, moyennés sur les points de départ. Sa dernière ligne indique quelle fraction de la longueur totale de chaque trajectoire est parcourue entre $t = 1$ et $t = 0.5$.

<!--en:8352b3bd-->
Arrivées en $t = 0.5$, les trajectoires ont parcouru moins d'un dixième de leur longueur totale, car pendant l'essentiel de cette première moitié la loi bruitée demeure proche de $\mathcal{N}(0, 1)$, dont le score compense presque exactement la dérive. Des pas uniformes en $t$ gaspillent ainsi la moitié du budget sur ce seul dixième du trajet, ce qui motive précisément l'emploi d'une grille resserrée.

<!--en:76ee7482-->
Les fractions survivantes expliquent l'avance d'Euler sur grille uniforme. À pas égaux, seul un huitième environ des erreurs par pas d'Euler survit au point final, quel que soit le budget, contre plus de la moitié pour Heun. Avant compensation, les erreurs locales d'Euler sont pourtant bien les plus grandes : leurs cumuls dans le second tableau dépassent le double de ceux de Heun à tous les budgets. Si une fraction comparable avait survécu, Euler aurait perdu partout. Son avance repose entièrement sur une compensation de signes, propriété accidentelle de ce champ particulier sur cette grille précise, et non vertu intrinsèque du schéma. La grille quadratique fait disparaître cet avantage : environ un tiers des erreurs par pas d'Euler y survit, contre un quart à deux cinquièmes pour Heun.

<!--en:9d6a2105-->
De façon surprenante, la grille quadratique ne modifie pratiquement rien d'autre. Les cumuls d'erreurs absolues y sont presque insensibles : pour Heun à $10$ évaluations, le cumul vaut $0.13$ à pas égaux contre $0.125$ sur la grille quadratique, et les deux valeurs restent à quelques pour cent l'une de l'autre à tous les budgets. Le cumul d'Euler est même légèrement inférieur sur la grille quadratique – d'environ un septième à $10$ évaluations et d'un dixième à $80$ – alors même que son erreur finale fait plus que doubler. Resserrer les pas près des données n'a donc réduit que marginalement la somme brute des erreurs locales ; ce qu'il a bouleversé, c'est la part de ces erreurs qui s'annule mutuellement, au profit de Heun et au détriment d'Euler. La grille quadratique est en effet plus grossière au départ qu'il n'y paraît : son pas à l'instant $t$ vaut environ $2\sqrt{t}$ fois le pas uniforme, plus court en dessous de $t = 1/4$ mais plus long au-dessus.

<!--en:6ab163b0-->
Les échantillonneurs employés pour les modèles d'images concentrent eux aussi leurs pas vers l'extrémité des données et règlent empiriquement l'intensité de ce resserrement :cite:`Karras.Aittala.Aila.ea.2022`, comme l'expose la :numref:`sec_diffusion-samplers`. Nos tableaux montrent pourquoi cette mesure empirique est incontournable : comparer deux solveurs sur une seule grille revient avant tout à qualifier cette grille.

<!--en:b822572d-->
Deux questions demeurent ouvertes. Personne ne sait calculer à faible coût le couplage optimal exact en grande dimension ; Reflow et le réappariement par mini-lot ne font que s'en approcher. Quant à la question qui ouvrait le chapitre – jusqu'à combien de pas un modèle peut-il descendre – elle se tranche encore expérimentalement pour chaque nouveau champ : le nombre de pas et leur placement s'ajustent par l'essai plutôt que par le calcul théorique. Le :numref:`chap_diffusion` reprend ces deux questions dans le cadre de la génération d'images.

<!--en:30ac03ff-->
## Résumé

<!--en:bf785e3e-->
Le chemin reliant le bruit aux données peut être choisi librement. La vitesse qui le réalise est la moyenne a posteriori des vitesses des trajectoires individuelles, de sorte que le flow matching conditionnel l'entraîne par moindres carrés, au-dessus d'un plancher de perte $C$ mesurant le désaccord entre trajectoires sécantes. Tous les modèles de cette section et de la précédente s'entraînent selon ce principe : ils ajustent l'espérance conditionnelle d'une cible individuelle connue sous forme fermée, puis échantillonnent à l'aide d'un solveur. Sur un chemin gaussien, le score, le bruit et la vitesse sont tous fonctions affines d'une même moyenne a posteriori, permettant de lire un unique réseau sous l'une quelconque de ces formes. Des chemins conditionnels rectilignes engendrent un flot courbe partout où leurs segments se croisent ; Reflow réapparie chaque bruit avec le point d'arrivée produit par le flot lui-même, n'augmente jamais le coût de transport et permet, sur les deux croissants, à un unique pas d'Euler d'égaler trente-deux pas initiaux. Ce coût ne peut descendre sous le carré de la distance de Wasserstein, énergie cinétique minimale de tout flot reliant les deux lois extrémales, qu'un mouvement rectiligne à vitesse constante n'atteint que sous un couplage optimal. Enfin, le nombre de pas requis par un champ dépend aussi de leur placement temporel, car la grille détermine la proportion des erreurs par pas qui se compensent : sur le champ exact du mélange fil rouge, la méthode de Heun s'incline devant Euler en deçà d'environ $40$ évaluations sur grille uniforme, mais l'emporte à tous les budgets sur une grille resserrée près des données.

<!--en:2294243a-->
## Exercices

<!--en:107a5b9d-->
1. **Interpolants stochastiques.** ● :citet:`Albergo.Boffi.VandenEijnden.2023` écrivent les chemins de cette section et de la précédente sous la forme $\mathbf{x}_t = a_t \mathbf{x}_0 + b_t \mathbf{x}_1 + c_t \mathbf{w}$, où $(\mathbf{x}_0, \mathbf{x}_1)$ est tiré selon un couplage de $p_0$ et $p_1$, $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ est indépendant des deux extrémités, et les calendriers lisses vérifient $a_0 = b_1 = 1$ ainsi que $a_1 = b_0 = c_0 = c_1 = 0$. Lorsque $p_1$ est gaussienne, les chemins de diffusion et de flot rectifié correspondent au cas unilatéral $c \equiv 0$ ; le terme latent $c_t \mathbf{w}$ permet de construire des chemins bilatéraux entre deux lois arbitraires $p_0$ et $p_1$.
    1. Posez $\mathbf{z} = (\mathbf{x}_0, \mathbf{x}_1, \mathbf{w})$ dans la vitesse marginale de l':eqref:`eq_mdl-marginal-velocity`. Montrez qu'elle vaut $\mathbb{E}[\dot{a}_t \mathbf{x}_0 + \dot{b}_t \mathbf{x}_1 + \dot{c}_t \mathbf{w} \mid \mathbf{x}_t = \mathbf{x}]$, et écrivez la perte CFM correspondante selon l':eqref:`eq_mdl-cfm-loss`.
    1. Donnez les calendriers qui restituent le flot rectifié de l':eqref:`eq_mdl-rf-path` ainsi que le chemin cosinus, dont les coefficients de données et de bruit valent $\cos \tfrac{\pi t}{2}$ et $\sin \tfrac{\pi t}{2}$, tous deux à extrémités indépendantes avec $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$.
    1. Pour $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$, des extrémités indépendantes et $c_t > 0$, montrez que l'interpolant possède exactement la même vitesse marginale que l'interpolant vérifiant $c \equiv 0$ et $\sqrt{b_t^2 + c_t^2}$ à la place de $b_t$.
    1. Pour $c_t > 0$, montrez que $\nabla \log p_t(\mathbf{x}) = -\mathbb{E}[\mathbf{w} \mid \mathbf{x}_t = \mathbf{x}] / c_t$. Qu'apporte ce bruit intérieur lorsque $p_1$ est une distribution quelconque plutôt qu'une loi gaussienne ?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-stochastic-interpolants`

<!--en:8dd8e4b1-->
1. **Décisions tardives.** Reprenez l'exemple à deux points avec des données en $\pm a$.
    1. Attribuez au point $+a$ le poids $w$ et au point $-a$ le poids $1 - w$. Reprenez l'établissement de l':eqref:`eq_mdl-two-point-velocity` et montrez que la moyenne a posteriori devient $a \tanh\big((1 - t)\, a x/t^2 + \tfrac12 \log\tfrac{w}{1 - w}\big)$. Où aboutit désormais un unique pas d'Euler allant de $t = 1$ à $t = 0$ ?
    1. Pour des poids égaux, montrez que $\partial_x u_t(0) = \big(1 - (1 - t)\, a^2/t^2\big)/t$ et que, lorsque $t$ décroît, l'origine passe d'attractive à répulsive à l'instant $t^* = \tfrac12\big(\sqrt{a^4 + 4a^2} - a^2\big)$, qui vaut $2\sqrt{2} - 2 \approx 0.83$ pour $a = 2$. Comment se comporte $t^*$ lorsque $a \to \infty$ et lorsque $a \to 0$ ? Interprétez ces deux limites.
    1. Montrez que loin de l'origine la pente $\partial_x u_t$ tend vers $1/t$, et qu'un pas d'Euler allant de $t = h$ jusqu'à $t = 0$ atterrit exactement sur $\pm a$ à partir de tout point où la fonction $\tanh$ est saturée. Quelle région du flot limite donc un solveur à pas fixe, et à quels instants ?
    1. Le plancher vaut $C = \mathbb{E}_t \mathbb{E}_x \textrm{Var}(x_0 \mid x_t)/t^2$ avec $\textrm{Var}(x_0 \mid x_t = x) = a^2 \operatorname{sech}^2\big((1 - t)\, a x/t^2\big)$. Montrez que $C \le a^2 + 1$. Expliquez ensuite pourquoi les instants proches de $t = 0$ ne contribuent presque pas à $C$ bien que la vitesse conditionnelle $(x - x_0)/t$ n'y soit pas bornée. Utilisez le fait que la densité de $x_t$ près de $0$ est d'ordre $e^{-(1 - t)^2 a^2/2t^2}/t$.
   :exlabel:`ex_mdl-flow-matching-transport-late-decisions`

<!--en:f06f2ee0-->
1. **Énergie cinétique des chemins gaussiens.**
    1. Montrez que si $p_t = \mathcal{N}(0, s_t^2)$ en dimension un, la vitesse $u_t(x) = (\dot{s}_t/s_t)\, x$ vérifie l'équation de continuité et que son énergie cinétique vaut $\int_0^1 \dot{s}_t^2\, dt$. Pourquoi un nuage gaussien n'a-t-il besoin d'aucune autre vitesse ?
    1. Pour des données $\mathcal{N}(0, 4)$ et un bruit $\mathcal{N}(0, 1)$, explicitez $s_t$ pour les trois flots évalués dans la cellule de code : le flot rectiligne du couplage trié, le flot marginal des segments rectilignes sous couplage indépendant, et le chemin cosinus. Montrez que les deux premières énergies cinétiques valent exactement $1$ et $5 - \pi$.
    1. Reprenez le couplage indépendant pour des données $\mathcal{N}(0, 1)$. Montrez que son flot marginal possède une énergie cinétique égale à $2 - \pi/2 \approx 0.43$ bien que $W_2^2 = 0$. Quel couplage a un coût nul, et quel est son flot ?
   :exlabel:`ex_mdl-flow-matching-transport-kinetic-energy`

<!--en:0f77541c-->
1. [code] **Une passe de Reflow sur deux points.** Considérez les données $\pm a$, le bruit $\mathcal{N}(0, 1)$, le couplage indépendant et le flot marginal de l':eqref:`eq_mdl-two-point-velocity` issu de l'exemple à deux points.
    1. À l'aide de la proposition de préservation de l'ordre de la :numref:`subsec_mdl-flow-order` et par symétrie, montrez que l'application de flot allant de $t = 1$ à $t = 0$ est $\epsilon \mapsto a \operatorname{sign}(\epsilon)$, de sorte qu'une seule passe de Reflow produit le couplage trié.
    1. Montrez que son coût vaut $a^2 - 2a\sqrt{2/\pi} + 1$, soit environ $1.81$ pour $a = 2$, contre $a^2 + 1 = 5$ pour le couplage indépendant, et expliquez pourquoi ce coût est égal à $W_2^2$.
    1. Montrez que les segments issus de Reflow $(1 - t)\, a \operatorname{sign}(\epsilon) + t\, \epsilon$ ne se croisent jamais, si bien que le plancher de la seconde passe vaut $C = 0$, et explicitez son champ de vitesse. Un unique pas d'Euler sur ce champ est-il exact ?
    1. Intégrez ce champ sous forme fermée par RK4 à partir de $20{,}000$ tirages gaussiens en $t = 1$ jusqu'en $t = 10^{-3}$ (la pente du champ croissant en $1/t$, arrêtez-vous juste avant $0$), puis vérifiez les points d'arrivée et le coût de transport.
    1. Le plancher du couplage indépendant vaut $C \approx 2.03$ pour $a = 2$. Calculez-le par quadrature numérique à partir de la formule de la partie (d) de l'exercice :exref:`ex_mdl-flow-matching-transport-late-decisions`, et déterminez l'instant au-dessus duquel s'accumule $99\%$ de ce plancher. Vérifiez la borne $\mathbb{E}\|\mathbf{Z}_1 - \mathbf{Z}_0\|^2 \le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 - C$ de la proposition sur Reflow. Quelle marge laisse-t-elle ici ?
   :exlabel:`ex_mdl-flow-matching-transport-reflow-two-points`

<!--en:cd1a4b95-->
1. [code] **Couplage par transport optimal sur mini-lot.** Remplacez `independent_pairs` par un échantillonneur qui tire chaque mini-lot par blocs de $256$ points de bruit et $256$ points de données et réapparie chaque bloc selon l'affectation minimisant la somme des distances au carré (`scipy.optimize.linear_sum_assignment` sur la matrice de coût $256 \times 256$), puis entraînez le modèle à l'aide de `train_rf`.
    1. Relevez le plateau de perte, le carré de la distance d'énergie à $1$, $2$, $8$ et $32$ pas, ainsi que la longueur quadratique moyenne des paires avant et après réappariement. Comparez ces résultats au couplage indépendant et à Reflow.
    1. Montrez qu'un point de bruit réapparié suit toujours une loi gaussienne centrée réduite et qu'un point de données réapparié suit toujours la loi des données, de sorte que le champ marginal continue de transporter $p_1$ vers $p_0$.
    1. Expliquez pourquoi cet appariement par mini-lot ne constitue pas un couplage optimal des deux distributions complètes, et décrivez ce qui se produit lorsque la taille des blocs augmente. Laquelle des deux méthodes de réappariement requiert un modèle préalablement entraîné, et laquelle hérite des erreurs de ce modèle ?
   :exlabel:`ex_mdl-flow-matching-transport-minibatch-ot`

<!--en:0d3460ff-->
1. **Conditionnement des cibles de prédiction.** Considérez le chemin gaussien de l':eqref:`eq_mdl-gaussian-path` pour des données unidimensionnelles $x_0 \sim \mathcal{N}(0, 1)$ le long du chemin cosinus.
    1. Calculez, en fonction de $t$, les variances des cibles d'entraînement échantillonnées figurant dans le :numref:`tab_mdl-score-noise-velocity` : le score conditionnel $-\epsilon/\sigma_t$, le bruit $\epsilon$, le point débruité $x_0$, la vitesse $\dot{\alpha}_t x_0 + \dot{\sigma}_t \epsilon$ et la $\mathbf{v}$-cible $\alpha_t \epsilon - \sigma_t x_0$. Lesquelles explosent, et à quelle extrémité du chemin ?
    1. Un réseau entraîné à prédire le bruit produit $\hat{\epsilon}$ avec une erreur $\delta$. Montrez que la prédiction induite du point débruité $(x - \sigma_t \hat{\epsilon})/\alpha_t$ porte l'erreur $\sigma_t \delta/\alpha_t$, et que le bruit induit par une prédiction du point débruité entachée d'une erreur $\delta$ porte l'erreur $\alpha_t \delta/\sigma_t$. À quelle extrémité du chemin chacune de ces erreurs est-elle amplifiée ?
    1. Montrez que sur le chemin cosinus, la cible de vitesse vaut $\pi/2$ fois la $\mathbf{v}$-cible – de sorte que la $\mathbf{v}$-prédiction équivaut à une prédiction de vitesse – et que la vitesse induite par une prédiction de bruit porte l'erreur $\pi\delta/(2\alpha_t)$. Quelles paramétrisations maintiennent l'erreur bornée aux deux extrémités ?
    1. Les formules de conversion du :numref:`tab_mdl-score-noise-velocity` valent pour toute loi de données. Vérifiez numériquement l':eqref:`eq_mdl-score-velocity` sur le mélange $\tfrac12 \mathcal{N}(-2, 0.25) + \tfrac12 \mathcal{N}(2, 0.25)$ le long du chemin cosinus en $t = 0.4$. Sur une grille de points $x$, calculez la vitesse marginale une première fois comme moyenne a posteriori de $\dot{\alpha}_t x_0 + \dot{\sigma}_t \epsilon$ en pondérant chaque composante par sa probabilité a posteriori, et une seconde fois à partir du score du mélange bruité. Les deux résultats doivent coïncider aux erreurs d'arrondi près. Quelles quantités du calcul changent lorsque les poids du mélange passent à $0.8$ et $0.2$, et lesquelles restent inchangées ?
   :exlabel:`ex_mdl-flow-matching-transport-target-conditioning`

<!--en:9d04625d-->
1. **Reflow préserve les lois marginales et peut stagner.**
    1. Démontrez en détail la partie (i) de la proposition sur Reflow pour le chemin rectiligne, dont les lois conditionnelles sont des masses ponctuelles. Pour une fonction test lisse $\varphi$ à support compact, montrez que $\frac{d}{dt}\mathbb{E}\,\varphi(\mathbf{X}_t) = \mathbb{E}\big[\nabla\varphi(\mathbf{X}_t) \cdot \mathbf{u}_t(\mathbf{X}_t)\big]$, qui est la formulation faible de l'équation de continuité. Où utilise-t-on la propriété d'espérance totale (propriété de la tour), et où intervient l'hypothèse de Lipschitz ?
    1. Notons $\pi_k$ le couplage obtenu après $k$ passes de Reflow. Montrez que la suite $\mathbb{E}_{\pi_k}\|\mathbf{x}_1 - \mathbf{x}_0\|^2$ est décroissante au sens large et minorée par $W_2^2$, donc convergente.
    1. Montrez que si une passe ne modifie rien, $\pi_{k+1} = \pi_k$, alors $C = 0$ pour $\pi_k$. Identifiez ce point fixe en dimension un.
    1. En dimension deux, associez chaque $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ à $\mathbf{R}\mathbf{x}_0$, où $\mathbf{R}$ désigne la rotation d'un quart de tour. Montrez que les segments $\big((1 - t)\mathbf{I} + t\mathbf{R}\big)\mathbf{x}_0$ ne se croisent jamais (la matrice étant inversible pour tout $t$ puisque ses valeurs propres valent $(1 - t) \pm \mathrm{i}\, t$), de sorte que $C = 0$ et que Reflow ne modifie rien, alors que le coût vaut $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$ contre $W_2^2 = 0$. Pour quelles matrices $\mathbf{A}$ la transformation linéaire $\mathbf{x} \mapsto \mathbf{A}\mathbf{x}$ est-elle le gradient d'une fonction convexe, et définit-elle par conséquent un couplage optimal entre $\mathcal{N}(\mathbf{0}, \mathbf{I})$ et son image ?
   :exlabel:`ex_mdl-flow-matching-transport-reflow-fixed-points`

<!--en:c6fa5d85-->
1. [code] **Un échantillonneur stochastique pour un modèle de flow matching.** ●
    1. Sur le chemin rectiligne $\alpha_t = 1 - t$, $\sigma_t = t$, inversez l':eqref:`eq_mdl-score-velocity` afin d'obtenir $\nabla \log p_t(\mathbf{x}) = -\big(\mathbf{x} + (1 - t)\, \mathbf{u}_t(\mathbf{x})\big)/t$.
    1. Montrez que pour tout $g \ge 0$, l'EDS $d\mathbf{X} = \big[\mathbf{u}_t(\mathbf{X}) - \tfrac12 g^2 \nabla \log p_t(\mathbf{X})\big] dt + g\, d\bar{\mathbf{W}}$, intégrée de $t = 1$ jusqu'à $t = 0$ avec un mouvement brownien $\bar{\mathbf{W}}$ parcouru à rebours du temps, possède les lois marginales $p_t$. Posez $\tau = 1 - t$, écrivez l'équation de Fokker-Planck en $\tau$ et utilisez l'identité $\nabla \cdot (p \nabla \log p) = \Delta p$. Pourquoi le terme de score intervient-il ici avec un signe moins ? Un champ de vitesse entraîné définit ainsi toute une famille d'échantillonneurs stochastiques.
    1. Implémentez cet échantillonneur par le schéma d'Euler-Maruyama sur le champ entraîné des deux croissants, pour $g \in \{0, \tfrac12, 1\}$ et $K \in \{8, 32, 128\}$ pas. Évaluez le score aux seuls instants $t = 1, 1 - 1/K, \ldots, 1/K$, car il présente une singularité en $t = 0$, et relevez le carré de la distance d'énergie obtenu pour chaque configuration. Quelle valeur de $g$ requiert le moins de pas pour une qualité donnée, et l'ajout de bruit aide-t-il pour $K = 8$ ?
    1. Répétez l'expérience sur le champ obtenu après Reflow. Expliquez, à partir de la rectitude de ses trajectoires, pourquoi aucun échantillonneur stochastique en un seul pas ne peut égaler son échantillonneur déterministe en un pas.
   :exlabel:`ex_mdl-flow-matching-transport-stochastic-sampler`

<!--en:8d978bc2-->
[Discussions](https://d2l.discourse.group/t/36869)

<!--en:de8e941a-->
Flow matching, flots rectifiés et transport optimal<br>**chemins de probabilités · flow matching conditionnel · dictionnaire score-vitesse · Reflow · transport optimal de Wasserstein**

<!--en:b6ff0af8-->
::: {.slide title="Pourquoi les échantillonneurs de diffusion exigent-ils tant de pas ?"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:4e7e144b-->
- **Trajectoires de diffusion courbes :** les trajectoires de l'EDO de flot de probabilité issues d'un bruitage OU ou VP-SDE s'incurvent au fil du temps. Sur le mélange étudié ici, elles parcourent plus de $90\%$ de leur longueur sous $t = 0.5$, imposant 20 à 50 pas au solveur.

<!--en:d758b261-->
- **Idéal rectiligne à vitesse constante :** si les particules suivent $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\mathbf{x}_1$ sans croisements ($\dot{\mathbf{x}}_t = \mathbf{x}_1 - \mathbf{x}_0$), un **unique** pas d'Euler ($h = 1$) est exact à $100\%$.

<!--en:30fadf6b-->
- **Paradigme du flow matching :** prescrire directement $p_t$ et ajuster $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ sur les vitesses individuelles par régression aux moindres carrés.

<!--en:b1b57b59-->
::: {.slide title="Convention temporelle : données en t = 0 et bruit en t = 1"}

<!--en:50236848-->
[Horloge unifiée du chapitre]{.kicker}

<!--en:ccf7df02-->
Pour comparer la diffusion par score (§{sec_mdl-score-matching-diffusion-flow}) et le flow matching (§{sec_mdl-flow-matching-transport}) exactement sur le même pied, cet ouvrage conserve **une seule horloge** : les données $\mathbf{x}_0 \sim p_0$ sont en $t = 0$, et le bruit gaussien centré réduit $\mathbf{x}_1 = \boldsymbol{\epsilon} \sim p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ est en $t = 1$.

<!--en:230e31fe-->
- **L'échantillonnage intègre de $t = 1$ vers $t = 0$ :** la vitesse $\mathbf{u}_t(\mathbf{x})$ pointe dans le sens direct du bruitage ($t: 0 \to 1$), si bien qu'un pas d'Euler génératif retranche $\Delta t\,\mathbf{u}_t(\mathbf{x})$.

<!--en:ea5879c0-->
- **Correspondance avec les articles sur le flow matching :** la littérature plaçant le bruit en $t = 0$ et les données en $t = 1$ s'obtient en posant $t \mapsto 1 - t$, en échangeant $(\mathbf{x}_0, \mathbf{x}_1)$ et en inversant la vitesse $\mathbf{u} \mapsto -\mathbf{u}$.

<!--en:46f0cd6c-->
::: {.slide title="Chemins de probabilités et champ de vitesse marginal"}

<!--en:49a0efea-->
[Formulation du flow matching]{.kicker}

<!--en:ead67c6c-->
Un champ de vitesse $\mathbf{u}_t: \mathbb{R}^d \to \mathbb{R}^d$ **réalise** un chemin de probabilités $(p_t)_{t \in [0, 1]}$ reliant $p_0$ à $p_1$ si le couple vérifie l'équation de continuité $\partial_t p_t + \nabla \cdot (p_t\,\mathbf{u}_t) = 0$. Comment construire $(p_t, \mathbf{u}_t)$ lorsque $p_0$ n'est connue qu'à travers des échantillons ?

<!--en:483186a9-->
- **Assembler $p_t$ à partir de taches conditionnelles :** soit $\mathbf{z} \sim q$ une variable de conditionnement (un point de données $\mathbf{x}_0$, ou une paire couplée $(\mathbf{x}_0, \mathbf{x}_1)$), associée à une densité conditionnelle explicite $p_t(\mathbf{x} \mid \mathbf{z})$ de vitesse connue $\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$ vérifiant $\partial_t p_t(\mathbf{x} \mid \mathbf{z}) = -\nabla\cdot\big(p_t(\mathbf{x} \mid \mathbf{z})\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\big)$.

<!--en:d5ed02ce-->
- **Proposition (la vitesse marginale est une moyenne a posteriori) :** le mélange $p_t(\mathbf{x}) = \int p_t(\mathbf{x} \mid \mathbf{z})q(\mathbf{z})\,d\mathbf{z}$ vérifie l'équation de continuité $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ avec la **vitesse marginale** :
  $$\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\!\left[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \,\middle|\, \mathbf{x}_t = \mathbf{x}\right] = \int \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\,\frac{p_t(\mathbf{x} \mid \mathbf{z})\,q(\mathbf{z})}{p_t(\mathbf{x})}\,d\mathbf{z}$$

<!--en:2b3c177e-->
- **Démonstration en une ligne :** dériver sous l'intégrale donne $\partial_t p_t(\mathbf{x}) = -\nabla\cdot\int p_t(\mathbf{x} \mid \mathbf{z})\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})q(\mathbf{z})\,d\mathbf{z} = -\nabla\cdot\big(p_t(\mathbf{x})\mathbf{u}_t(\mathbf{x})\big)$.

<!--en:c630b1e8-->
::: {.slide title="Le théorème de flow matching conditionnel (CFM)"}

<!--en:43edd1f9-->
[Entraînement sans simulation]{.kicker}

<!--en:4b266ef8-->
Comme la vitesse marginale est la moyenne a posteriori $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x}]$, le lemme de régression identifie les objectifs marginal et conditionnel à une constante plancher $C$ près :

<!--en:8576d6b7-->
- **Plancher de variance dû aux croisements $C$ :** $C = \mathbb{E}[\operatorname{Var}(\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t)]$ s'annule ($C = 0$) si et seulement si les trajectoires d'échantillons distincts ne se croisent jamais.

<!--en:09cb8b65-->
::: {.slide title="Dictionnaire score-vitesse sur les chemins gaussiens"}

<!--en:42c84e26-->
[Unification de la diffusion et du flow matching]{.kicker}

<!--en:e794630f-->
Sur tout chemin gaussien $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}$, le score $\mathbf{s}$, le bruit $\hat{\boldsymbol{\epsilon}}$, le point débruité $\hat{\mathbf{x}}_0$ et la vitesse $\mathbf{u}_t$ se déduisent les uns des autres par transformation affine :

<!--en:deb85976-->
- **Une unique moyenne a posteriori :** apprendre $\mathbf{s}_{\boldsymbol{\theta}}$, $\hat{\boldsymbol{\epsilon}} = -\sigma_t\mathbf{s}$, $\hat{\mathbf{x}}_0 = (\mathbf{x} + \sigma_t^2\mathbf{s})/\alpha_t$ ou $\mathbf{u}_{\boldsymbol{\theta}}$ revient à estimer exactement la même espérance conditionnelle sous-jacente.

<!--en:06c1d693-->
::: {.slide title="Solution analytique complète : deux points de données en ±2"}

<!--en:9dc306cb-->
[Flow matching analytique]{.kicker}

<!--en:fc682c88-->
Soient deux points de données $x_0 \in \{-a, +a\}$ ($a = 2$, probabilité $\frac{1}{2}$ chacun) couplés **indépendamment** à un bruit $\epsilon \sim \mathcal{N}(0, 1)$ le long du chemin rectiligne $x_t = (1 - t)x_0 + t\epsilon$ ($\dot{x}_t = \epsilon - x_0 = \frac{x_t - x_0}{t}$) :

<!--en:c37df62b-->
- **Vitesse marginale exacte :** d'après la formule de Bayes, $\mathbb{E}[x_0 \mid x_t = x] = a\tanh\!\big(\frac{(1-t)ax}{t^2}\big)$, d'où :
  $$u_t(x) = \frac{x - a\tanh\!\big(\frac{(1-t)ax}{t^2}\big)}{t}$$

<!--en:7442a4e5-->
- **Choix tardif du mode ($t^* = 2\sqrt{2} - 2 \approx 0.83$) :** la pente à l'origine vaut $\partial_x u_t(0) = \frac{1}{t}\big(1 - \frac{(1-t)a^2}{t^2}\big)$. De $t = 1$ jusqu'à $t^* = 0.83$, $\partial_x u_t(0) > 0$ attire les particules *vers* $x = 0$ ; ce n'est qu'en dessous de $t^* = 0.83$ que l'origine les repousse vers $\pm 2$.

<!--en:974f7053-->
::: {.slide title="Pourquoi un seul pas d'Euler écrase les paires indépendantes en 0"}

<!--en:b1785a1c-->
[Effondrement en 1 pas]{.kicker}

<!--en:a6025d39-->
En $t = 1$, un tirage de bruit $\mathbf{x}_1 = \boldsymbol{\epsilon}$ ne contient aucune information sur son partenaire de données $\mathbf{x}_0$ tiré indépendamment, de sorte que $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_1 = \mathbf{x}] = \mathbb{E}[\mathbf{x}_0]$ et $\mathbf{u}_1(\mathbf{x}) = \mathbf{x} - \mathbb{E}[\mathbf{x}_0]$. Un unique pas d'Euler de longueur $1$ allant de $t = 1$ à $t = 0$ envoie donc **chaque** échantillon sur la moyenne des données $\mathbf{x} - \mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\mathbf{x}_0] = \mathbf{0}$ :

<!--en:ac4adb7a-->
::: {.slide title="Flot rectifié : des segments droits qui se croisent"}

<!--en:3d6d655b-->
[Pourquoi le flot marginal s'incurve]{.kicker}

<!--en:6b62505a-->
Le **flot rectifié** couple $\mathbf{x}_0 \sim p_0$ et $\boldsymbol{\epsilon} \sim p_1$ le long de segments rectilignes parcourus à vitesse constante $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$ et entraîne $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ par moindres carrés sur la différence constante $\boldsymbol{\epsilon} - \mathbf{x}_0$ :

<!--en:96f0d904-->
- **Segments sécants face aux flots d'EDO sans croisement :** lorsque deux segments rectilignes $(\mathbf{x}_0, \boldsymbol{\epsilon})$ et $(\mathbf{x}_0', \boldsymbol{\epsilon}')$ se croisent en $(\mathbf{x}, t)$, ils réclament deux vitesses distinctes.

<!--en:fc2ebf4f-->
- **La mise en moyenne crée la courbure :** le champ marginal $\mathbf{u}_t(\mathbf{x})$ moyenne les vitesses qui se croisent. Comme une EDO lipschitzienne possède une trajectoire unique passant par chaque point, les trajectoires intégrées ne peuvent se croiser : elles **s'incurvent pour s'éviter** et échangent leurs extrémités.

<!--en:3cc041e9-->
::: {.slide title="Banc d'essai des deux croissants et distance d'énergie au carré"}

<!--en:8c0c25b7-->
[Évaluation de la qualité d'échantillonnage 2D]{.kicker}

<!--en:48748b9e-->
Pour évaluer le flow matching dans $\mathbb{R}^2$, on normalise $8{,}192$ points d'entraînement issus de la loi des deux croissants et on mesure l'écart à $2{,}048$ points de validation au moyen du **carré de la distance d'énergie** :

<!--en:4d073528-->
- **Étalonnage de la métrique :** deux échantillons indépendants de taille $2{,}048$ issus de la vraie distribution obtiennent un score à quelques millièmes de zéro, tandis que l'effondrement de tous les points sur la moyenne $\mathbf{0}$ (produit par 1 pas d'Euler du champ indépendant exact) donne $\approx 0.9$.

<!--en:40f3d9ed-->
::: {.slide title="Prédire le plancher de perte CFM avant l'entraînement"}

<!--en:59d9b795-->
[Le plancher de variance des croisements]{.kicker}

<!--en:87bead3e-->
Avant d'entraîner le moindre réseau de neurones, il est possible de calculer exactement le plancher irréductible de perte CFM $C = \frac{1}{2}\mathbb{E}_{t, \mathbf{x}_t}\big[\operatorname{Var}(\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \mathbf{x}_t)\big]$ par coordonnée en moyennant la variance a posteriori de $\mathbf{x}_0$ sur les $8{,}192$ points du jeu d'entraînement :

<!--en:9116056d-->
- **Près de 70 % de la variance totale de la cible appartient au plancher :** comme les segments indépendants se croisent massivement entre les deux croissants et $\mathcal{N}(\mathbf{0}, \mathbf{I})$, $C \approx 1.37$ sur le moment d'ordre deux total $2.00$ par coordonnée provient d'un désaccord irréductible de croisement.

<!--en:c6f89555-->
::: {.slide title="Entraîner un flot rectifié sur des paires indépendantes"}

<!--en:7767e746-->
[Atteinte du plateau de croisement]{.kicker}

<!--en:e8475b34-->
Entraînement d'un perceptron multicouche (MLP) `tanh` à 2 couches cachées (256 unités par couche) avec Adam et décroissance cosinus du taux d'apprentissage sur $10{,}000$ mini-lots de $2{,}048$ paires indépendantes $(\mathbf{x}_0, \boldsymbol{\epsilon})$ :

<!--en:bb537e50-->
- **Pourquoi une perte de $1.4$ traduit un bon ajustement :** d'après le théorème CFM, $\mathcal{L}_{\text{CFM}}(\boldsymbol{\theta}) = \mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) + C$. La perte finale du réseau ($\approx 1.40$) ne dépasse que de quelques centièmes le plancher théorique $C \approx 1.37$, soit $\mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) \approx 0.03$ par coordonnée.

<!--en:12e273c9-->
::: {.slide title="Qualité d'échantillonnage selon le nombre de pas d'Euler"}

<!--en:86481fc6-->
[Discrétisation face à l'erreur du champ]{.kicker}

<!--en:69b78d3c-->
Intégration à rebours de $t = 1$ à $t = 0$ du champ de vitesse entraîné $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ sur $2{,}048$ points de bruit pour $K \in \{1, 2, 4, 8, 16, 32, 64\}$ pas d'Euler :

<!--en:8d70307b-->
- **Effondrement en 1 pas ($K = 1$, $\mathcal{E}^2 \approx 0.7$) :** reproduit l'effondrement théorique vers la moyenne des données $\mathbf{0}$.

<!--en:03452278-->
- **Pénalité de courbure ($K = 16\text{–}32$, $\mathcal{E}^2 \le 0.01$) :** suivre les trajectoires courbes induites par le couplage indépendant exige 16 à 32 évaluations du réseau par échantillon.

<!--en:eccfed89-->
::: {.slide title="Visualiser 1, 2, 8 et 32 pas d'Euler sur les deux croissants"}

<!--en:f84d987b-->
[Erreur du solveur et erreur du réseau]{.kicker}

<!--en:8bc0d1c0-->
Tracer les nuages de points générés selon le nombre de pas permet de séparer l'erreur de discrétisation du solveur de l'erreur d'approximation du réseau :

<!--en:370ccd58-->
Passer de $K = 1$ à $K = 8$ déploie l'amas central en deux croissants, et $K = 32$ élimine l'essentiel des points intermédiaires (supprimant l'erreur de troncature d'Euler). La légère épaisseur résiduelle des croissants et les quelques points isolés restant à $K = 32$ persistent même avec davantage de pas : ils proviennent de l'excédent de perte de régression ($\approx 0.03$) au-dessus du plancher $C$.

<!--en:bae04127-->
::: {.slide title="Reflow : redresser les flots par réappariement"}

<!--en:8bda1188-->
[Réappariement du flot rectifié]{.kicker}

<!--en:1788e907-->
**Reflow** intègre l'EDO entraînée depuis le bruit $\mathbf{Z}_1 = \mathbf{X}_1 \sim p_1$ jusqu'à $t = 0$ pour former des paires déterministes $(\mathbf{Z}_0, \mathbf{Z}_1)$, puis réentraîne le modèle sur leurs cordes rectilignes :

<!--en:8763b38d-->
- **Préservation des marginales et baisse du coût :** appliquer l'inégalité de Jensen sur le temps puis sur la loi a posteriori $\mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t]$ garantit une baisse de tout coût de transport convexe et élimine les croisements de segments ($C \to 0$).

<!--en:4e998bd2-->
::: {.slide title="Une passe de Reflow abaisse la perte de 1,4 à moins de 0,001"}

<!--en:c2b6acda-->
[Élimination des croisements de segments]{.kicker}

<!--en:2bd0eb15-->
Génération de $8{,}192$ paires couplées $(\hat{\mathbf{x}}_0(\boldsymbol{\epsilon}), \boldsymbol{\epsilon})$ en intégrant le premier réseau sur $32$ pas d'Euler, suivie du réentraînement de la même architecture sur ces extrémités réappariées :

<!--en:2aa9d14e-->
- **Disparition du plancher de croisement :** comme les trajectoires du flot déterministe de l'EDO ne se croisent jamais, les cordes rectilignes reliant $\boldsymbol{\epsilon}$ à $\hat{\mathbf{x}}_0(\boldsymbol{\epsilon})$ ne se coupent presque plus dans l'espace-temps, faisant chuter le plancher de perte de $1.37$ à moins de $0.001$.

<!--en:9ba6ce66-->
::: {.slide title="Après une passe de Reflow, 1 pas égale 32 pas"}

<!--en:b060e29e-->
[Mesure de Reflow sur les deux croissants]{.kicker}

<!--en:1e5e5c14-->
Comparaison du réseau initial et du réseau issu de Reflow pour $K \in \{1, 2, 32\}$ pas d'Euler ainsi que sur le coût quadratique de déplacement des paires :

<!--en:1bb33926-->
- **Accélération 32x à l'inférence :** un **unique pas d'Euler** du réseau après Reflow atteint la même distance d'énergie au carré ($\le 0.002$, seuil de résolution de la métrique) que $32$ pas du modèle initial, tandis que la longueur quadratique moyenne des paires diminue d'un facteur $13\times$ environ ($\approx 4.0 \to \approx 0.3$, bien sous la borne théorique $4.00 - 2.75 = 1.25$).

<!--en:d7a8fb2c-->
::: {.slide title="Mesurer la rectitude des trajectoires par l'écart à la corde"}

<!--en:3db9fce9-->
[Redressement géométrique]{.kicker}

<!--en:fb969edc-->
De combien les trajectoires de l'EDO à $32$ pas s'écartent-elles du segment de droite (la corde) reliant leur point de départ bruité $\mathbf{Z}_1$ à leur point d'arrivée généré $\mathbf{Z}_0$ ?

<!--en:7afeeb92-->
- **Trajectoires environ 50x plus droites :** les trajectoires initiales plongent vers l'origine $\mathbf{0}$ avant de bifurquer vers les croissants (écart moyen à la corde de $0.25$), tandis que les trajectoires après Reflow suivent des lignes quasi droites (écart moyen à la corde $\approx 0.005$).

<!--en:cd92c348-->
::: {.slide title="Transport optimal, distance de Wasserstein et rotations"}

<!--en:a240bc11-->
[Couplages statiques et dynamiques]{.kicker}

<!--en:c50b132c-->
Un **couplage** $\pi \in \Pi(p_0, p_1)$ est une loi conjointe de marginales $p_0$ et $p_1$, et le carré de la **distance de Wasserstein d'ordre 2** est le déplacement quadratique moyen minimal sur l'ensemble des couplages :

<!--en:af709b4f-->
- **Tri monotone 1D face au carrousel d'un quart de tour 2D :** en 1D, préserver l'ordre sans croisement suffit à garantir l'optimalité ($W_2^2(\mathcal{N}(0, 1), \mathcal{N}(m, s^2)) = m^2 + (s - 1)^2 = 1$ pour $m=0, s=2$, contre $5$ pour des paires indépendantes).

<!--en:88bed06c-->
- **Pourquoi l'absence de croisement ne suffit pas dans $\mathbb{R}^d$ ($d \ge 2$) :** coupler $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ avec sa rotation de $90^\circ$ notée $\mathbf{R}\mathbf{x}_0$ produit des segments rectilignes $((1-t)\mathbf{I} + t\mathbf{R})\mathbf{x}_0$ qui **ne se croisent jamais** ($C = 0$, point fixe de Reflow), mais coûtent $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$ alors que $W_2^2 = 0$. D'après le **théorème de Brenier**, un transport optimal doit être le gradient d'une fonction convexe $\nabla\psi$ (matrice symétrique pour sa jacobienne), tandis que $\mathbf{R} \ne \mathbf{R}^\top$ comporte une composante rotationnelle.

<!--en:95acb3f1-->
::: {.slide title="Théorème : transport optimal dynamique (Benamou-Brenier)"}

<!--en:1cd6fdda-->
[Borne inférieure sur l'énergie cinétique]{.kicker}

<!--en:c914b350-->
Comment la distance de Wasserstein statique $W_2^2(p_0, p_1)$ est-elle reliée aux champs de vitesse continus $\mathbf{u}_t(\mathbf{x})$ appris par le flow matching ?

<!--en:d9071ba9-->
**Théorème (Benamou-Brenier, 2000) :** parmi tous les couples admissibles $(p_t, \mathbf{u}_t)$ solutions de l'équation de continuité $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ reliant $p_0$ à $p_1$, l'**énergie cinétique** minimale est égale à $W_2^2(p_0, p_1)$ :
$$W_2^2(p_0, p_1) = \min_{(p_t, \mathbf{u}_t)} \int_0^1 \int_{\mathbb{R}^d} \|\mathbf{u}_t(\mathbf{x})\|^2\,p_t(\mathbf{x})\,d\mathbf{x}\,dt$$
et elle est atteinte en déplaçant chaque paire $(\mathbf{x}_0, \mathbf{x}_1)$ du couplage optimal de Brenier $\pi^\star$ en ligne droite à vitesse constante ($C = 0$, intégration exacte en $1$ pas d'Euler).

<!--en:687e3afa-->
::: {.slide title="Ordre du solveur et placement de la grille à budget égal"}

<!--en:f1752f58-->
[Euler face à Heun sur l'EDO de flot de probabilité]{.kicker}

<!--en:79c06b55-->
Lorsqu'on échantillonne une EDO courbe de flot de probabilité avec un budget serré de $10$ à $80$ évaluations du champ (NFE), la méthode de **Heun** d'ordre 2 ($2$ NFE/pas) bat-elle toujours le schéma d'**Euler** d'ordre 1 ($1$ NFE/pas) ?

<!--en:14aecf94-->
- **Sensibilité à la grille :** sur une **grille uniforme**, Euler bat Heun à 10 et 20 NFE. Sur une **grille quadratique** $t_k = (1 - k/K)^2$ resserrée près des données en $t = 0$, Heun gagne à tous les budgets et abaisse l'erreur à 10 NFE vers $0.034$.

<!--en:773d83c4-->
::: {.slide title="Pourquoi Euler domine sur grille uniforme : compensation d'erreurs" layout="tall-output"}

<!--en:d30a4c4f-->
[Diagnostic des erreurs par pas]{.kicker}

<!--en:e721b421-->
Décomposer l'erreur finale en contributions signées par pas $c_k$ propagées jusqu'en $t = 0$ révèle l'interaction entre placement de la grille et ordre du solveur :

<!--en:550e3d76-->
- **L'essentiel du mouvement survient tard :** les trajectoires parcourent $>90\%$ de leur longueur sous $t = 0.5$ ; près de $t = 1$, la loi est proche de $\mathcal{N}(0, 1)$, si bien que des pas uniformes dépensent la moitié du budget NFE au-dessus de $t = 0.5$ pour $<10\%$ du trajet.

<!--en:264a8207-->
- **Compensation accidentelle des signes :** les erreurs absolues cumulées d'Euler $\sum_k |c_k|$ valent au moins $2\times$ celles de Heun sur les deux grilles, mais des signes opposés en annulent $88\%$ sur la grille uniforme (part survivante $0.12$). Resserrer les pas près de $t = 0$ redonne l'avantage à l'exactitude en $O(h^2)$ de Heun.

<!--en:774f5804-->
::: {.slide title="Vérification des acquis : flow matching, Reflow et transport"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:250ced7e-->
Vérification de la maîtrise du flow matching conditionnel, de Reflow et du transport optimal :

<!--en:20923ef6-->
1. **Un pas d'Euler sous couplage indépendant :** pour un jeu de données dans $\mathbb{R}^d$ de moyenne $\boldsymbol{\mu} = (3, -1)$ couplé indépendamment à $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ suivant $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$, où un unique pas d'Euler de $t = 1$ à $t = 0$ utilisant la vitesse marginale exacte $\mathbf{u}_1(\mathbf{x})$ envoie-t-il chaque point de bruit ?

<!--en:10a07107-->
2. **Optimalité de Reflow en 1D :** pour des données 1D $p_0$ et un bruit gaussien $p_1$, pourquoi **une seule** passe de Reflow exact atteint-elle toujours le couplage de transport optimal exact au sens de $W_2$ avec un plancher de perte $C = 0$ ?

<!--en:57f423aa-->
3. **Points fixes de Reflow en 2D :** donner un exemple de couplage 2D entre $p_0 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ et $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ dont les segments rectilignes ne se croisent jamais ($C = 0$, donc invariant par Reflow) bien que son coût de transport soit strictement supérieur à $W_2^2(p_0, p_1) = 0$.

<!--en:fa6dac62-->
::: {.slide title="Vérification des acquis : flow matching, Reflow et transport (suite)"}

<!--en:26a317d8-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:0c1d6ab0-->
1. En $t = 1$, $\mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \boldsymbol{\epsilon} = \mathbf{x}] = \mathbf{x} - \mathbb{E}[\mathbf{x}_0] = \mathbf{x} - \boldsymbol{\mu}$. Un unique pas d'Euler $\mathbf{x} - 1 \cdot \mathbf{u}_1(\mathbf{x}) = \boldsymbol{\mu} = (3, -1)$ rabat chaque point sur la moyenne des données.

<!--en:daf4f6b1-->
2. En 1D, les trajectoires d'une EDO lipschitzienne ne peuvent se croiser, de sorte que l'application de flot $\Phi_{1 \to 0}$ est strictement croissante (monotone). Or en 1D, l'unique application monotone est le couplage par tri des quantiles, qui est le gradient d'une fonction convexe et minimise tout coût de transport convexe ($W_2^2$).

<!--en:652cb388-->
3. Le couplage par rotation de $90^\circ$ défini par $\mathbf{x}_1 = \mathbf{R}\mathbf{x}_0$ avec $\mathbf{R} = \left(\begin{smallmatrix}0 & -1 \\ 1 & 0\end{smallmatrix}\right)$ : la matrice $(1-t)\mathbf{I} + t\mathbf{R}$ est inversible pour tout $t \in [0, 1]$ (valeurs propres $(1-t) \pm \mathrm{i}t \ne 0$), si bien que les segments ne se croisent jamais ($C = 0$), alors que $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4 > W_2^2 = 0$.

<!--en:12176db9-->
::: {.slide title="Résumé : flow matching, Reflow et transport optimal"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:f500b488-->
| Concept ou théorème | Forme mathématique | Rôle en modélisation générative et systèmes |

<!--en:2afa6355-->
| **Vitesse marginale** | $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\big[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x}\big]$ | La moyenne a posteriori des vitesses par échantillon vérifie $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ |

<!--en:8fcff639-->
| **Théorème CFM** | $\mathcal{L}_{\text{CFM}}(\boldsymbol{\theta}) = \mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) + C$ | Entraîne $\mathbf{u}_{\boldsymbol{\theta}}$ par moindres carrés sans simulation ; le plancher $C$ mesure les croisements |

<!--en:dc2082bc-->
| **Identité score-vitesse** | $\mathbf{u}_t(\mathbf{x}) = \frac{\dot{\alpha}_t}{\alpha_t}\mathbf{x} - (\sigma_t\dot{\sigma}_t - \sigma_t^2\frac{\dot{\alpha}_t}{\alpha_t})\nabla\log p_t$ | Convertit tout prédicteur de bruit ou de score de diffusion en vitesse de flot sans réentraînement |

<!--en:249131f9-->
| **Flot rectifié et Reflow** | $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$, réappariement $(\mathbf{Z}_0, \mathbf{Z}_1)$ | Élimine les croisements ($C \to 0$), abaisse le coût $\mathbb{E}\,c(\mathbf{Z}_1 - \mathbf{Z}_0)$ et permet la génération en 1 pas d'Euler |

<!--en:75e8328f-->
| **Théorème de Benamou-Brenier** | $W_2^2(p_0, p_1) = \min_{(p_t, \mathbf{u}_t)} \int_0^1 \mathbb{E}_{p_t}\|\mathbf{u}_t\|^2\,dt$ | L'énergie cinétique minimale vaut $W_2^2$, atteinte par les applications de Brenier rectilignes à vitesse constante |
