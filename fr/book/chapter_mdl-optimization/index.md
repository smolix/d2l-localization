<!--en:16ebb42e-->
# Optimisation

<!--en:38ad263e-->
Chaque réseau de neurones de cet ouvrage est entraîné par la même boucle
fondamentale : calculer le gradient de la perte, faire un pas dans la direction
opposée, et recommencer. Dans le :numref:`chap_optimization`, nous avons
observé empiriquement l'effet du momentum, des pas adaptatifs
et des programmes de taux d'apprentissage sur cette boucle pour des réseaux
réels, laissant trois questions en suspens. Pourquoi existe-t-il un plafond
strict sur le taux d'apprentissage ? Pourquoi un pas prudemment maintenu sous
ce plafond peut-il malgré tout n'avancer qu'à une lenteur décourageante ? Et
pourquoi le bruit affectant le gradient empêche-t-il l'entraînement de se
stabiliser exactement au minimum ?

<!--en:8b34c7c6-->
La théorie de l'optimisation relie chacune de ces questions à la géométrie de
l'objectif. La courbure la plus forte fixe le plus grand pas stable ; le
rapport entre la courbure la plus forte et la courbure la plus plate gouverne
le nombre d'itérations ; et la convexité décide si un point stationnaire est
globalement optimal. Tout au long de ce chapitre, nous revenons à la cuvette
étroite $\tfrac12(x_1^2 + 1000\,x_2^2)$, mille fois plus raide dans une
direction que dans l'autre : un pas suffisamment petit pour rester stable face
à la paroi abrupte déplace à peine l'itéré le long du fond plat de la vallée.
Tandis que le :numref:`chap_optimization` met l'accent sur la pratique et les
mesures expérimentales, ce chapitre fournit les démonstrations autonomes et la
géométrie sous-jacente.

<!--en:209bc91b-->
Le chapitre s'articule en trois parties. Avec des gradients exacts, la
:numref:`sec_mdl-gradient-based-optimization` établit le plafond sur le pas
ainsi que le nombre d'itérations requis, et montre comment le
momentum remplace le rapport de courbures par sa racine carrée, tandis que la
:numref:`sec_mdl-convexity` détermine quand les points stationnaires sont des
minimums globaux ; entre les deux, la :numref:`sec_mdl-curvature-methods`
présente les méthodes de Newton, quasi-Newton et à région de confiance qui
modélisent activement la courbure. En passant aux gradients bruités, la
:numref:`sec_mdl-stochastic-gradient-methods` explique pourquoi la SGD à pas
constant bute sur un plancher de bruit proportionnel au pas, et la
:numref:`sec_mdl-adaptive-stochastic-methods` met à l'épreuve le rééchelonnement
coordonnée par coordonnée ainsi qu'AdamW face à la méthode de la boule lourde.
Enfin, la :numref:`sec_mdl-constrained-optimization-duality` et la
:numref:`sec_mdl-lagrangian-duality` développent les conditions KKT, les
projections, les pas proximaux et la dualité sous-tendant les budgets de norme
(:numref:`sec_weight_decay`), puis la
:numref:`sec_mdl-numerical-stability-conditioning` analyse la précision en
virgule flottante, l'annulation catastrophique et le conditionnement
(:numref:`sec_numerics`).

<!--en:a64aa2fc-->
Nous supposons familiers les gradients et les hessiennes
(:numref:`sec_mdl-multivariable_calculus`) ainsi que les décompositions
spectrales (:numref:`sec_mdl-eigendecompositions`). Comme les pertes des
réseaux profonds ne sont globalement ni lisses ni convexes, nos théorèmes
servent de modèles locaux dont chaque section précise explicitement les
limites ; les méthodes de points intérieurs et d'éclatement d'opérateurs sont
présentées dans la :numref:`sec_mdl-optimization-further-reading`.

<!--en:5f1d3268-->
## Notations {.unnumbered}

<!--en:b82469ac-->
Dans tout ce chapitre, nous adoptons les conventions résumées dans le
:numref:`tab_mdl-opt-notation`. Chaque section rappelle les symboles dont elle
fait le plus grand usage, et toute notation propre à une section unique est
introduite lors de sa première apparition.

<!--en:a81b9720-->
:Symboles du chapitre sur l'optimisation. Une étoile $\star$ désigne un optimum et un astérisque $*$ une conjuguée convexe. Les matrices sont notées en gras.

<!--en:204b3fa2-->
| Symbole | Signification |

<!--en:49e186c6-->
| $f$, $\ell(\mathbf{w})$ | fonction objectif ; perte d'entraînement vue comme fonction des poids |

<!--en:df138c29-->
| $\mathbf{x}^\star$, $f^\star$ | un minimiseur et la valeur minimale associée |

<!--en:24179639-->
| $\nabla f$, $\nabla^2 f$, $\mathbf{g}_k$ | gradient, hessienne ; gradient (ou gradient stochastique) utilisé à l'étape $k$ |

<!--en:c5aa368b-->
| $L$, $\mu$ | constantes de régularité de Lipschitz du gradient et de forte convexité, $\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$ |

<!--en:95d715eb-->
| $\kappa = L/\mu$ ; $\kappa(\mathbf{A})$ | nombre de conditionnement du problème ; d'une matrice, $\sigma_{\max}(\mathbf{A})/\sigma_{\min}(\mathbf{A})$ |

<!--en:ed4d4734-->
| $\lambda_i$, $\lambda_{\max}(\mathbf{A})$ | valeurs propres d'une hessienne ou de la matrice $\mathbf{A}$ d'une forme quadratique |

<!--en:e8b62e6e-->
| $\eta$, $\beta$ | taille de pas (taux d'apprentissage) ; coefficient de momentum |

<!--en:fea0fdff-->
| $k$, $t$ | indice d'itération ; pas de l'optimiseur dans les méthodes adaptatives |

<!--en:87b65958-->
| $\epsilon$ | exactitude cible ; dans Adam, constante maintenant le dénominateur non nul |

<!--en:d63c6b79-->
| $n$, $d$, $\mathcal{B}$, $b$ | nombre d'exemples ; nombre de variables ; un mini-lot et sa taille |

<!--en:5aaef151-->
| $\boldsymbol{\Sigma}$ | matrice de covariance d'un gradient individuel |

<!--en:78ad6c38-->
| $\mathbf{m}_t$, $\mathbf{v}_t$ ; $\beta_1$, $\beta_2$ | estimations des premier et second moments dans Adam ; leurs facteurs de décroissance |

<!--en:d73d4dd2-->
| $\mathbf{P}$ | préconditionneur : le pas s'écrit $-\eta\,\mathbf{P}^{-1}\mathbf{g}$ |

<!--en:4f3048e3-->
| $g_i$, $h_j$ | contraintes d'inégalité $g_i(\mathbf{x}) \le 0$ ; contraintes d'égalité $h_j(\mathbf{x}) = 0$ |

<!--en:ca9eefa8-->
| $\lambda$, $\nu$ | multiplicateurs des contraintes d'inégalité et d'égalité ; $\lambda$ pondère aussi le terme de régularisation $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ |

<!--en:ff8754d1-->
| $\mathcal{L}$, $q$ | lagrangien ; fonction duale |

<!--en:4cce05c1-->
| $p^\star$, $d^\star$ | valeurs optimales des problèmes primal et dual |

<!--en:0578cae4-->
| $f^*$ | conjuguée convexe de $f$ |

<!--en:a986ab6b-->
| $\Pi_C$, $\mathrm{prox}_\psi$ | projection euclidienne sur un ensemble $C$ ; opérateur proximal associé à $\psi$ |

<!--en:d6b729a4-->
| $u$, $\varepsilon_{\mathrm{mach}}$ | unité d'arrondi et epsilon machine d'un format à virgule flottante, $u = \varepsilon_{\mathrm{mach}}/2$ |

<!--en:4901a14e-->
Mathématiques pour l'apprentissage profond : optimisation<br>**Régularité · nombre de conditionnement · momentum · courbure · convexité · bruit stochastique · préconditionnement · dualité · analyse numérique**

<!--en:6c116032-->
::: {.slide title="Trois questions laissées ouvertes par toute boucle d'entraînement"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:5e9d67b7-->
- **Pourquoi existe-t-il un plafond strict sur la taille de pas ?** Franchir $2/L$ selon la direction la plus raide fait dépasser la paroi opposée de la vallée et augmente la perte.

<!--en:127c121a-->
- **Pourquoi les pas stables avancent-ils si lentement ?** Lorsque les courbures diffèrent d'un facteur $\kappa = L/\mu$, la paroi la plus abrupte plafonne $\eta$ tandis que la direction la plus plate stagne.

<!--en:35f258cb-->
- **Pourquoi le bruit de mini-lot s'arrête-t-il au-dessus de $f^\star$ ?** La SGD à pas constant s'établit dans une boule de bruit stationnaire où l'excès de perte est $\propto \eta\sigma^2/b$.

<!--en:ee854171-->
::: {.slide title="Le banc d'essai fil rouge : une vallée mal conditionnée"}

<!--en:311edefe-->
[Fil conducteur]{.kicker}

<!--en:1bc16447-->
Chaque théorème est éprouvé sur $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ ($\mu = 1, L = 1000, \kappa = 1000$) :

<!--en:278d6061-->
- **Mise à l'échelle au premier ordre :** la descente de gradient à pas fixe demande $6{,}908$ pas ($O(\kappa)$), tandis que la boule lourde et l'accélération de Nesterov demandent entre $315$ et $508$ pas ($O(\sqrt{\kappa})$).

<!--en:c7a78c17-->
- **Préconditionnement face à une rotation :** la méthode de Newton exacte termine en $1$ pas. Sur axes alignés, Adam atteint $f < 10^{-8}$ en $22$ à $48$ pas (contre $6{,}160$ pas pour la descente de gradient), mais une rotation de $45^\circ$ met en échec le rééchelonnement diagonal.

<!--en:09955639-->
- **Plancher de bruit stochastique :** la SGD à pas constant ($\eta = 10^{-3}, \sigma^2 = 1$) plafonne à une perte de $7.5 \times 10^{-4}$.

<!--en:df538ea7-->
::: {.slide title="Architecture du chapitre §{num:chap_mdl-optimization} : trois grandes parties"}

<!--en:99e0030a-->
[Plan du chapitre]{.kicker}

<!--en:e26d048f-->
- **Partie I : gradients exacts et géométrie (§{sec_mdl-gradient-based-optimization} à §{num:sec_mdl-convexity}) :** lemme de descente sous $L$-régularité, loi en $\kappa$ contre $\sqrt{\kappa}$ avec momentum, Newton, BFGS, régions de confiance et garanties de convexité.

<!--en:f19071c4-->
- **Partie II : méthodes stochastiques et adaptatives (§{sec_mdl-stochastic-gradient-methods} à §{num:sec_mdl-adaptive-stochastic-methods}) :** loi de variance en $1/b$, planchers de bruit stationnaires, programmes de Robbins-Monro, AdamW et préconditionnement matriciel (K-FAC, Muon).

<!--en:d86b44fa-->
- **Partie III : contraintes, dualité et analyse numérique (§{sec_mdl-constrained-optimization-duality} à §{num:sec_mdl-numerical-stability-conditioning}) :** conditions KKT, projections, méthode proximale ISTA, dualité de Fenchel et conditionnement en virgule flottante.

<!--en:8a49cc84-->
::: {.slide title="Quantités mathématiques fondamentales et notations"}

<!--en:edb10563-->
[Référence des notations]{.kicker}

<!--en:77ffc341-->
- **Courbure et conditionnement :**
  - $L$, $\mu$ : plafond de régularité et plancher de forte convexité, $\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$.
  - $\kappa = L/\mu$ : nombre de conditionnement du problème ; pour une matrice $\mathbf{A}$, $\kappa(\mathbf{A}) = \sigma_{\max}(\mathbf{A})/\sigma_{\min}(\mathbf{A})$.
  - $\mathbf{P}$ : matrice de préconditionnement transformant le pas en $-\eta \mathbf{P}^{-1}\mathbf{g}_k$.

<!--en:931f118c-->
- **État stochastique et adaptatif :**
  - $\boldsymbol{\Sigma}$, $b$ : covariance des gradients individuels et taille du mini-lot (puissance du bruit $\operatorname{tr}\boldsymbol{\Sigma}/b$).
  - $\mathbf{m}_t, \mathbf{v}_t$ : moyennes mobiles des premier et second moments, de facteurs de décroissance $\beta_1, \beta_2$.

<!--en:982b93c9-->
- **Contraintes, dualité et opérateurs :**
  - $g_i(\mathbf{x}) \le 0$, $h_j(\mathbf{x}) = 0$ : contraintes d'inégalité et d'égalité associées aux multiplicateurs $\lambda_i \ge 0$ et $\nu_j$.
  - $\mathcal{L}$, $q$, $p^\star$, $d^\star$ : lagrangien, fonction duale, optimum primal et optimum dual ($d^\star \le p^\star$).
  - $f^*$, $\Pi_C$, $\mathrm{prox}_\psi$ : conjuguée convexe, projection euclidienne sur $C$ et opérateur proximal.

<!--en:bbf53d98-->
- **Précision en virgule flottante :**
  - $\varepsilon_{\mathrm{mach}} = 2^{-p}$, $u = 2^{-p-1}$ : epsilon machine et unité d'arrondi pour une mantisse à $p$ bits.

<!--en:15d021a2-->
::: {.slide title="Comment parcourir ce chapitre"}

<!--en:123f19cf-->
[Guide d'étude]{.kicker}

<!--en:b0bf7ff5-->
- **Socle essentiel (§{sec_mdl-gradient-based-optimization} et §{sec_mdl-convexity}) :** commencer ici pour le plafond de pas $2/L$, l'accélération en $\sqrt{\kappa}$ par momentum, les minorations tangentes, l'inégalité de Jensen et les vitesses de convergence globale.

<!--en:cd160025-->
- **Piliers de l'apprentissage profond (§{sec_mdl-stochastic-gradient-methods} et §{sec_mdl-adaptive-stochastic-methods}) :** lire ensuite pour les planchers de bruit de la SGD, les programmes cosinus et WSD, l'invariance d'échelle d'Adam, AdamW découplé et Muon.

<!--en:a87c8e25-->
- **Approfondissements à la carte (§{sec_mdl-curvature-methods}, §{sec_mdl-constrained-optimization-duality} à §{num:sec_mdl-numerical-stability-conditioning}) :** consulter pour L-BFGS et les régions de confiance, les conditions KKT, projections et ISTA, la dualité de Fenchel et la stabilité numérique en `bf16`.
