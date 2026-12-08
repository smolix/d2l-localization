<!--en:25a68c1e-->
# Dynamique : équations différentielles et flots génératifs

<!--en:5b5ca6dc-->
Un réseau résiduel ajoute une petite mise à jour à son entrée à chaque couche, la descente de gradient déplace les poids pas à pas vers le bas de la perte, et un modèle de diffusion transforme du bruit en une image le long d'un champ de vecteurs appris. Tous trois discrétisent des équations différentielles, c'est-à-dire des règles précisant la vitesse d'évolution d'un état. Deux questions pratiques s'imposent aussitôt : jusqu'à quel point un échantillonneur peut-il réduire son nombre de pas, et comment apprendre la vitesse ou la direction du score à partir de simples images d'exemple ?

<!--en:557aa4ba-->
Ajouter progressivement du bruit aux images d'entraînement répond à la seconde question en partant de la fin. Bien que chaque particule bruitée erre de façon imprévisible, la densité de l'ensemble du nuage évolue de manière déterministe, et inverser cette évolution reconvertit un bruit gaussien en données. Les chapitres précédents s'arrêtent au seuil de cette machinerie : la rétropropagation dérive un graphe de calcul fixe plutôt que la solution d'une EDO, les probabilités statiques ne suivent pas des densités en mouvement, et les accroissements browniens d'ordre $\sqrt{\Delta t}$ mettent en défaut la règle ordinaire de dérivation en chaîne.

<!--en:67dc6f1b-->
Le chapitre se déploie en trois étapes. Premièrement, les EDO déterministes font évoluer des états individuels de manière exacte et numérique : le mode à décroissance la plus rapide plafonne le taux d'apprentissage de la descente de gradient ainsi que le pas de tout solveur explicite de Runge-Kutta (:numref:`sec_mdl-euler-runge-kutta`), tandis que des trajectoires de transport plus rectilignes permettent une génération en peu de pas (:numref:`sec_mdl-rectified-flow`). Chemin faisant, les EDO linéaires forcées livrent la récurrence des modèles à espace d'états (:numref:`subsec_mdl-ode-driven-linear`, :numref:`sec_ssm`), et les réseaux résiduels profonds (:numref:`sec_resnet`) conduisent aux EDO neuronales ainsi qu'aux flots normalisants continus (:numref:`sec_mdl-neural-odes-cnf`). Deuxièmement, le calcul stochastique répare la règle de dérivation en chaîne (:numref:`sec_mdl-sdes`) et suit l'évolution de la densité d'un nuage grâce à l'équation de Fokker-Planck, montrant que le retournement du temps ne requiert que le *score* $\nabla \log p_t$ (:numref:`sec_mdl-fokker-planck-probability-flow`). Troisièmement, une régression par moindres carrés sur des paires bruitées ou interpolées apprend directement le score ou la vitesse marginale sans disposer d'étiquettes exactes du champ (:numref:`sec_mdl-score-matching-diffusion-flow`, :numref:`sec_mdl-flow-matching-transport`).

<!--en:518ab661-->
Les lecteurs qui souhaitent rejoindre directement le :numref:`chap_diffusion` peuvent omettre en première lecture la méthode de l'état adjoint continu (:numref:`sec_mdl-adjoint-method`) ainsi que le lien avec le transport optimal (:numref:`sec_mdl-ot-connection`). La plupart des expériences de ce chapitre testent les échantillonneurs sur des champs de vecteurs connus sous forme fermée afin d'isoler proprement les erreurs de discrétisation. Nous supposons connus la réduction des endomorphismes en valeurs et vecteurs propres (:numref:`sec_mdl-eigendecompositions`), les matrices jacobiennes (:numref:`subsec_mdl-jacobian`) et le conditionnement gaussien, sans recourir à la théorie de la mesure.

<!--en:5f1d3268-->
## Notations {.unnumbered}

<!--en:a2267486-->
Le :numref:`tab_mdl-dyn-notation` répertorie les symboles qui reviennent d'une section à l'autre. Chaque section rappelle ceux dont elle a besoin et définit localement les lettres qu'elle n'emploie qu'une seule fois. Lorsqu'une lettre du tableau porte deux significations, sa ligne précise où chacune s'applique.

<!--en:78248bb3-->
:Notations du chapitre sur la dynamique.

<!--en:969fc472-->
| Symbole | Signification | Première utilisation |

<!--en:812595bb-->
| $\mathbf x(t)\in\mathbb R^d$, $\dot{\mathbf x}$ | état et sa dérivée temporelle | :numref:`sec_mdl-odes-solvers` |

<!--en:b5c29849-->
| $\mathbf x_0$ | état à $t=0$ : point de départ d'une trajectoire ; pour un processus de bruitage, un point de données | :numref:`sec_mdl-odes-solvers` |

<!--en:ad7aa4f0-->
| $\mathbf f(\mathbf x,t)$ | champ de vecteurs d'une EDO ; dérive d'une EDS | :numref:`sec_mdl-odes-solvers` ; :numref:`sec_mdl-sdes` |

<!--en:ffce713d-->
| $\Phi_t$; $\Phi_{s\to t}$ | flot, $\Phi_t(\mathbf x_0)=\mathbf x(t)$ ; application envoyant l'état à l'instant $s$ sur l'état à l'instant $t$ | :numref:`sec_mdl-odes-solvers` |

<!--en:5ba1410a-->
| $L$ | constante de Lipschitz de $\mathbf f$ | :numref:`sec_mdl-odes-solvers` |

<!--en:eaf73320-->
| $T$ | instant final (horizon) | :numref:`sec_mdl-odes-solvers` |

<!--en:1d00be30-->
| $\mathbf A$; $\lambda_j=a_j+\mathrm i\,b_j$; $\mathbf V$, $\boldsymbol\Lambda$ | matrice d'un champ linéaire $\dot{\mathbf x}=\mathbf A\mathbf x$ ; ses valeurs propres ; matrice des vecteurs propres et matrice diagonale des valeurs propres | :numref:`sec_mdl-odes-solvers` |

<!--en:4fe1fce3-->
| $\lambda$ | valeur propre de $\mathbf A$ ou d'une jacobienne ; pour les échantillonneurs à temps inversé, facteur $\lambda g$ de l'amplitude de bruit injectée | :numref:`sec_mdl-odes-solvers` ; :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:6d5a6d1a-->
| $\mathbf K$ | matrice $\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ de la rotation $\dot{\mathbf x}=\mathbf K\mathbf x$ | :numref:`sec_mdl-odes-solvers` |

<!--en:0435ba08-->
| $\mathbf J$ | matrice jacobienne de $\mathbf f$ | :numref:`sec_mdl-odes-solvers` |

<!--en:010cff50-->
| $\mathbf x^\star$ | point fixe d'un champ, $\mathbf f(\mathbf x^\star)=\mathbf 0$ ; pour un flot de gradient, point critique de la perte | :numref:`sec_mdl-odes-solvers` |

<!--en:f0264de4-->
| $\mathbf u(t)$, $\mathbf B$ | entrée et sa matrice associée dans $\dot{\mathbf x}=\mathbf A\mathbf x+\mathbf B\mathbf u(t)$ | :numref:`sec_mdl-odes-solvers` |

<!--en:39bf118f-->
| $h$, $t_n=nh$, $\mathbf x_n$ | taille de pas (notée $\Delta t$ dans la :numref:`sec_mdl-sdes` et la :numref:`sec_mdl-fokker-planck-probability-flow`), grille temporelle, état en $t_n$ (exact ou itéré d'un solveur) | :numref:`sec_mdl-odes-solvers` ; :numref:`sec_mdl-euler-runge-kutta` |

<!--en:1ec22aa7-->
| $\bar{\mathbf A}$, $\bar{\mathbf B}$ | pas exact à entrée maintenue constante sur $h$, $\mathbf x_{n+1}=\bar{\mathbf A}\mathbf x_n+\bar{\mathbf B}\mathbf u_n$ | :numref:`sec_mdl-odes-solvers` |

<!--en:13ffa0e2-->
| $R(z)$, $z=h\lambda$ | fonction de stabilité d'un solveur | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:faee3d21-->
| $\varepsilon_n$ | erreur globale $\lVert\mathbf x_n-\mathbf x(t_n)\rVert$ | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:abda2338-->
| $\mathcal L$, $\eta$, $\mathbf H$ | perte, taux d'apprentissage, hessienne | :numref:`sec_mdl-odes-solvers` ; :numref:`sec_mdl-euler-runge-kutta` |

<!--en:303f859c-->
| $N$ | nombre de pas jusqu'à l'instant final : pas du solveur $n=1,\ldots,N$ avec $Nh=T$ (les deux premières sections notent aussi $n$ ce nombre) ; dans la :numref:`sec_mdl-score-matching-diffusion-flow`, désigne également les niveaux de bruit $t=1,\ldots,N$ de DDPM | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:cd91af6e-->
| $\boldsymbol\theta$ | paramètres du réseau | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:80068c08-->
| $\mathbf a(t)$ | état adjoint | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:7240586f-->
| $p_t$ | densité de l'état à l'instant $t$ | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:4bc87d8f-->
| $\boldsymbol\epsilon$ | dans la :numref:`sec_mdl-neural-odes-cnf`, vecteur sonde aléatoire de l'estimateur de trace ; à partir de la :numref:`sec_mdl-sdes`, bruit gaussien centré réduit dans $\mathbf x_t=\alpha_t\mathbf x_0+\sigma_t\boldsymbol\epsilon$, que la :numref:`sec_mdl-flow-matching-transport` note aussi $\mathbf x_1$, extrémité de bruit | :numref:`sec_mdl-neural-odes-cnf` ; :numref:`sec_mdl-sdes` |

<!--en:5d65b758-->
| $\mathbf X_t$ ($X_t$ en dimension un) | état d'un processus stochastique à l'instant $t$, qui est une variable aléatoire ; $\mathbf x$ désigne une valeur qu'elle prend | :numref:`sec_mdl-sdes` |

<!--en:67e1a8a6-->
| $\mathbf W_t$ | mouvement brownien | :numref:`sec_mdl-sdes` |

<!--en:38783c60-->
| $g$, $g(t)$; $\mathbf G$ | amplitude du bruit d'une EDS (coefficient de diffusion), constante ou dépendante du temps ; matrice de bruit | :numref:`sec_mdl-sdes` |

<!--en:7745aba9-->
| $\theta$ | taux de rappel du processus d'OU $dX=-\theta X\,dt+g\,dW$ ; dans l'exemple scalaire de la :numref:`sec_mdl-neural-odes-cnf`, paramètre de $\dot x=\theta x$ | :numref:`sec_mdl-neural-odes-cnf` ; :numref:`sec_mdl-sdes` |

<!--en:b708859e-->
| $\alpha_t$, $\sigma_t$ | facteur de moyenne et écart-type de $\mathbf X_t$ sachant $\mathbf X_0$ ; $\sigma_t$ est le niveau de bruit | :numref:`sec_mdl-sdes` |

<!--en:9116a1ed-->
| $\phi$ | fonction lisse de l'état : fonction du lemme d'Itô et fonction test sous-jacente à l'équation de Fokker-Planck (ailleurs, un angle) | :numref:`sec_mdl-sdes` |

<!--en:fcaf06cd-->
| $\psi$ | champ scalaire lisse dans les rappels d'analyse vectorielle | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d47a0041-->
| $\mathbf s_t=\nabla\log p_t$; $\mathbf s_{\boldsymbol\theta}$ | score ; score appris | :numref:`sec_mdl-fokker-planck-probability-flow` ; :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0d1ec1c3-->
| $\mathbf u_t$; $\mathbf u_{\boldsymbol\theta}$ | vitesse transportant $p_t$ (vitesse du flot de probabilité), sans rapport avec l'entrée $\mathbf u(t)$ ; vitesse apprise | :numref:`sec_mdl-fokker-planck-probability-flow` ; :numref:`sec_mdl-flow-matching-transport` |

<!--en:89139d0b-->
| $\mathbf j$ | courant de probabilité | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:fff21276-->
| $\bar t=T-t$ | horloge inversée | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:2518d8d3-->
| $w_k$, $r_k(\mathbf x)$, $v_k$ | poids du mélange, responsabilités, variances des composantes | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d7526930-->
| $\beta(t)$; $\beta_t$, $\bar\alpha_t$ | taux de l'EDS à préservation de variance ; calendrier de bruit de DDPM, valant environ $\beta(t)$ fois le pas (noté $\beta_k$ dans la :numref:`sec_mdl-sdes`), et son produit cumulé $\bar\alpha_t=\prod_{s\le t}(1-\beta_s)$, qui correspond à $\alpha_t^2$ | :numref:`sec_mdl-sdes` ; :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:c6687a99-->
| $\bar{\mathbf x}_t$, $\bar\sigma_t$ | coordonnées DDIM : point remis à l'échelle $\mathbf x_t/\sqrt{\bar\alpha_t}$ et rapport bruit sur signal associé $\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}$ | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0175a508-->
| $w(t)$; $\gamma$ | poids du niveau de bruit $t$ dans la perte ; échelle de guidage | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:32b140c1-->
| $\pi$ | couplage : loi conjointe de paires données-bruit, aussi appelée appariement | :numref:`sec_mdl-flow-matching-transport` |

<!--en:cc94fe75-->
| $\mathrm i$, $\mathbf I$ | unité imaginaire (en romain), matrice identité | partout |

<!--en:109c4cb5-->
Dynamique : équations différentielles, flots stochastiques et transport<br>**EDO et solveurs · EDO neuronales · EDS d'Itô · EDP de Fokker-Planck · score matching · flow matching**

<!--en:525812b2-->
::: {.slide title="Pourquoi l'apprentissage profond a besoin de la dynamique continue"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:739b4546-->
- **Architectures et optimiseurs vus comme des pas d'Euler :** un bloc ResNet $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}(\mathbf{x}_l)$ ($h=1$) et la descente de gradient $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla\mathcal{L}$ ($h=\eta$) sont des pas d'Euler explicites d'une EDO, plafonnés par $\eta < 2/\lambda_{\max}(\mathbf{H})$.

<!--en:d38a9c2d-->
- **Échantillonnage génératif par inversion du bruit :** l'ajout d'impulsions browniennes ($\sim \sqrt{dt}$) lisse $p_t(\mathbf{x})$ de façon déterministe selon l'EDP de Fokker-Planck, que l'on peut inverser depuis $\mathcal{N}(\mathbf{0}, \mathbf{I})$ vers $p_{\text{data}}$.

<!--en:52e627fa-->
::: {.slide title="Feuille de route mathématique en trois étapes du chapitre §{num:chap_mdl-dynamics}"}

<!--en:c8dfc67f-->
[Architecture du chapitre]{.kicker}

<!--en:6cc56c3f-->
- **Étape 1 : EDO déterministes et flots (§§{sec_mdl-odes-solvers}–§{num:sec_mdl-neural-odes-cnf}) :** unicité de Cauchy-Lipschitz (Picard-Lindelöf), exponentielle de matrice $e^{\mathbf{A}t}$, stabilité de Runge-Kutta $R(h\lambda)$, EDO adjointe continue et formule de trace de Liouville $\frac{d}{dt}\log p_t = -\operatorname{tr}\mathbf{J}$.

<!--en:fd6d1ff6-->
- **Étape 2 : calcul stochastique et flot de densité (§§{sec_mdl-sdes}–§{num:sec_mdl-fokker-planck-probability-flow}) :** variation quadratique $(dW)^2 = dt$, lemme d'Itô, noyaux gaussiens d'OU, EDP de Fokker-Planck, EDS rétrograde d'Anderson et EDO de flot de probabilité.

<!--en:6aa66c40-->
- **Étape 3 : apprentissage de champs génératifs (§§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}) :** score matching par débruitage de Vincent, formule de Tweedie, DDPM/DDIM, flow matching conditionnel et Reflow.

<!--en:23ef19e0-->
::: {.slide title="Exemples de référence concrets servant de fil conducteur"}

<!--en:05adf916-->
[Fil conducteur pédagogique]{.kicker}

<!--en:eee4fa07-->
- **EDO linéaires et raides :** le puits spiral plan ($\lambda = -0.5 \pm \mathrm{i}$) et la décroissance raide à deux modes ($\mathrm{diag}(-50, -1)$) testent $e^{\mathbf{A}t}$, l'ordre de RK4, l'état adjoint et les plafonds de pas explicites.

<!--en:0f0792e5-->
- **Bancs d'essai stochastiques et multimodaux :** l'EDS d'Ornstein-Uhlenbeck ($dX = -\theta X\,dt + g\,dW$) et le mélange gaussien bimodal testent les noyaux de transition exacts, les scores, les EDS rétrogrades et les pas d'échantillonnage de DDIM.

<!--en:83aba0c8-->
- **Banc d'essai de transport 2D :** le jeu des deux croissants couplé à $\mathcal{N}(\mathbf{0}, \mathbf{I})$ teste les croisements de segments, le plancher irréductible $C$ du CFM et le redressement par Reflow.

<!--en:3cbdd1b1-->
::: {.slide title="Équations unificatrices : particules, densités et inversion"}

<!--en:39418420-->
[Dictionnaire fondamental]{.kicker}

<!--en:9e3e68f4-->
- **EDS directe et rétrograde :** $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ s'inverse en temps selon $d\mathbf{X} = [\mathbf{f} - g^2\nabla\log p_t]\,dt + g\,d\bar{\mathbf{W}}$.

<!--en:30d78ab6-->
- **EDO déterministe de flot de probabilité :** $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\nabla\log p_t(\mathbf{x})$ partage toutes les lois marginales $p_t(\mathbf{x})$.

<!--en:ea5f1305-->
- **Identité clé :** réécrire $\tfrac12 g^2\Delta p_t = \nabla\cdot(p_t \cdot \tfrac12 g^2\nabla\log p_t)$ transforme la diffusion laplacienne en un transport déterministe le long du champ de score.

<!--en:09587a8c-->
::: {.slide title="Prérequis et parcours de lecture du chapitre §{num:chap_mdl-dynamics}"}

<!--en:123f19cf-->
[Guide d'étude]{.kicker}

<!--en:dcabe51c-->
- **Prérequis mathématiques :** éléments propres et normes spectrales (§{chap_mdl-linear-algebra}), jacobiennes à plusieurs variables, divergence et intégration par parties (§{chap_mdl-calculus}), espérances conditionnelles gaussiennes (§{chap_mdl-probability-statistics}). Aucune théorie de la mesure n'est requise.

<!--en:f4de0fea-->
- **Parcours optimisation et modèles à espace d'états (§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}) :** couvre la discrétisation exacte par bloqueur d'ordre zéro des modèles à espace d'états (Mamba/S4), la croissance transitoire non normale avec momentum et la raideur numérique en descente de gradient.

<!--en:07b6eb34-->
- **Parcours direct vers les modèles de diffusion et de flots :** lire **§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}** pour les flots et les solveurs de Runge-Kutta, **§{sec_mdl-sdes}** pour le lemme d'Itô et le noyau d'Ornstein-Uhlenbeck, **§{sec_mdl-fokker-planck-probability-flow}** pour les EDS à temps inversé et l'EDO de flot de probabilité, puis **§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}** pour le score matching et le flow matching.

<!--en:6fc2ec71-->
- **Approfondissements facultatifs :** en première lecture orientée vers la génération d'images, il est possible d'omettre la méthode de l'état adjoint continu (**§{sec_mdl-neural-odes-cnf}**) ainsi que la théorie du transport optimal de Wasserstein (**§{sec_mdl-flow-matching-transport}**).
