<!--en:4c69064d-->
# Réseaux antagonistes génératifs

<!--en:ff27bff3-->
Supposons que nous tirions un vecteur aléatoire de dimension 100, $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, et que nous le fassions passer à travers un réseau de neurones $G(\mathbf{z})$ pour générer une image. Écrire un tel réseau générateur ne prend que quelques lignes de code ; l'entraîner constitue le véritable défi. Contrairement aux classifieurs ou aux modèles de langage autorégressifs, qui maximisent la log-vraisemblance des étiquettes ou des jetons observés, un générateur direct définit une distribution implicite sur les images sans densité explicite $q(\mathbf{x})$ à maximiser. Comment entraîner un modèle génératif lorsqu'on sait échantillonner selon lui, mais qu'on ne peut pas évaluer sa vraisemblance ?

<!--en:9cc971e5-->
Nous avons déjà vu comment un classifieur peut comparer deux distributions à partir de leurs seuls échantillons. Lors de la correction du décalage des covariables dans la :numref:`subsec_covariate-shift-correction`, nous avions entraîné un classifieur binaire à distinguer les entrées d'entraînement des entrées de test, et son logit optimal restituait le logarithme du rapport de densités entre les deux lois. :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` ont érigé cette comparaison à deux échantillons en principe d'entraînement génératif : dans un *réseau antagoniste génératif* (GAN), un *discriminateur* (ou *critique*) $D$ est entraîné à distinguer les données réelles des échantillons générés, tandis que le *générateur* $G$ est entraîné à produire des échantillons que le discriminateur ne parvient pas à différencier des données réelles. Grâce aux gradients du discriminateur, le générateur apprend où ses échantillons sont surreprésentés ou sous-représentés par rapport à la distribution des données, sans qu'aucune des deux densités ne soit jamais écrite explicitement.

<!--en:3a0ca300-->
Bien que les modèles de diffusion et de flow matching (:numref:`chap_diffusion`) aient largement supplanté les GAN autonomes pour la synthèse d'images généraliste, les objectifs antagonistes demeurent une brique essentielle des systèmes génératifs modernes : ils servent à entraîner les autoencodeurs latents sous-jacents aux modèles de diffusion latente, les vocodeurs audio neuronaux, ainsi que les générateurs en une étape distillés à partir de modèles de diffusion enseignants à plusieurs étapes.

<!--en:97299268-->
Ce chapitre développe la modélisation antagoniste en trois étapes. Nous commençons par les objectifs et les divergences : la :numref:`sec_basic_gan` établit le discriminateur optimal sous perte logarithmique, sa divergence de Jensen–Shannon associée et la perte non saturante du générateur ; la :numref:`sec_gan_objectives` généralise ce cadre aux $f$-divergences et aux métriques de probabilité intégrales (divergence maximale en moyenne et distance de Wasserstein-1) ; et la :numref:`sec_gan_relativistic` introduit les critiques relativistes par paires (RpGAN) fondés sur le classement de Bradley–Terry. Ensuite, la :numref:`sec_gan_convergence` étudie la dynamique d'entraînement minimax sur le Dirac-GAN, en montrant pourquoi les mises à jour non régularisées tournent en orbite ou divergent en spirale et comment les pénalités de gradient centrées en zéro ($R_1$ et $R_2$) stabilisent la recette R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024`. Enfin, la :numref:`sec_dcgan` et la :numref:`sec_gan_conditional` adaptent à la synthèse d'images les architectures convolutives et conditionnées par projection aux côtés des métriques d'évaluation dans l'espace des caractéristiques (FID, KID, ainsi que précision et rappel aux $k$ plus proches voisins), tandis que la :numref:`sec_gan_beyond` explique comment les critiques antagonistes évitent le flou de moyenne conditionnelle dans la distillation de modèles de diffusion, les segmenteurs d'images et les vocodeurs vocaux.

<!--en:5f1d3268-->
## Notations {.unnumbered}

<!--en:12d973c1-->
Le :numref:`tab_gan_notation` récapitule les notations employées tout au long de ce chapitre. Les divergences et les entropies sont exprimées en nats et suivent le :numref:`chap_mdl-information-theory` : $D_{\textrm{KL}}$ désigne la divergence de Kullback–Leibler, $\mathrm{JS}$ la divergence de Jensen–Shannon, $H$ l'entropie différentielle ou discrète, et $H_b(t)$ l'entropie binaire d'une loi de Bernoulli de paramètre $t$.

<!--en:bdf56af1-->
:Notations employées dans ce chapitre.

<!--en:e31ebed0-->
| symbole | signification | première apparition | notation courante alternative |

<!--en:800c3ddf-->
| $p$, $q$, $m = \tfrac12(p + q)$ | densités des données, du générateur et du mélange équilibré | :numref:`sec_basic_gan` | $p_{\textrm{data}}$, $p_g$ |

<!--en:3f5823cd-->
| $x \sim p$, $x' \sim q$; $y \in \{0, 1\}$ | échantillon réel, échantillon généré et étiquette de source ($1$ = réel) | :numref:`sec_basic_gan` | |

<!--en:a1a1f280-->
| $z \in \mathbb{R}^{d_z}$, $G$ | vecteur latent et réseau générateur ($x' = G(z)$) | :numref:`sec_basic_gan` | |

<!--en:86426113-->
| $D$; $V(D)$ | logit de réalisme du critique/discriminateur ; fonction de valeur minimax | :numref:`sec_basic_gan` | |

<!--en:4ad45273-->
| $\rho = p/q$, $\lambda = \log(p/q)$ | rapport de densités et logarithme du rapport de densités | :numref:`sec_basic_gan` | |

<!--en:b3a5ee6c-->
| $w_{\textrm{sat}}$, $w_{\textrm{ns}}$, $w_{\textrm{Rp}}$ | poids par échantillon du gradient du générateur (saturant, non saturant, relativiste) | :numref:`sec_basic_gan`, :numref:`sec_gan_relativistic` | |

<!--en:36ed181b-->
| $\eta = p/(p + q)$ | probabilité a posteriori de Bayes de la classe $P(y = 1 \mid x)$ | :numref:`sec_gan_objectives` | |

<!--en:6dccf4fe-->
| $\ell$, $L(\eta)$, $\Delta_\ell(p, q)$ | gain de marge, risque de Bayes conditionnel et gain sur le risque de Bayes | :numref:`sec_gan_objectives` | |

<!--en:c0a0882c-->
| $D_f(p \,\|\, q)$; $k(x, x')$ | $f$-divergence associée à la fonction convexe $f$ ; noyau défini positif | :numref:`sec_gan_objectives` | |

<!--en:a28ded29-->
| $\Phi(D)$, $d_{\mathrm{Rp}}(p, q)$ | objectif d'appariement relativiste et divergence d'appariement | :numref:`sec_gan_relativistic` | |

<!--en:c7f6845e-->
| $R_1$, $R_2$; $\gamma$ | pénalités de gradient centrées en zéro sur échantillons réels et générés ; poids de pénalité | :numref:`sec_gan_convergence` | |

<!--en:27a93164-->
| $c$, $e_c$, $\phi(x)$ | variable de conditionnement, plongement de condition et représentation en caractéristiques | :numref:`sec_dcgan`, :numref:`sec_gan_conditional` | |

<!--en:61f230be-->
Réseaux antagonistes génératifs<br>**estimation implicite de densité · jeux minimax à deux échantillons · $f$-divergences et IPM · dynamique rotationnelle et pénalités de gradient · génération conditionnelle et critiques perceptuels**

<!--en:84462dec-->
::: {.slide title="Entraîner des générateurs implicites sans vraisemblance"}

<!--en:86e68ef5-->
[Problème central]{.kicker}

<!--en:42ff4ccf-->
Un **générateur implicite** tire un vecteur latent $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_z})$ ($d_z = 100$) et produit une image $\mathbf{x}' = G(\mathbf{z}) \in \mathbb{R}^{d_x}$ en une seule passe avant, définissant une procédure d'échantillonnage sans densité explicite calculable $q(\mathbf{x})$ à maximiser :

<!--en:65e2309c-->
- **Support sur une variété de basse dimension :** projeter $100$ coordonnées latentes vers $784$ (Fashion-MNIST) ou $12{,}288$ ($64 \times 64$ RVB) pixels concentre les échantillons générés sur une surface mince dépourvue de densité de Lebesgue.

<!--en:885abde9-->
- **Pourquoi la vraisemblance est trompeuse (Theis et al., 2016) :** mélanger la vraie densité à $99\%$ de bruit, $\tilde{p} = 0.01\,p_{\textrm{data}} + 0.99\,p_{\textrm{noise}}$, vérifie $\log \tilde{p}(\mathbf{x}) \ge \log p_{\textrm{data}}(\mathbf{x}) - \log 100$, soit un écart d'au plus $4.6$ nats par rapport au modèle optimal (sur des milliers de nats pour des images), tout en produisant $99\%$ de pur bruit.

<!--en:c68320d4-->
- **Idée clé :** remplacer l'évaluation de la vraisemblance par un **critique à deux échantillons** appris $D$ qui inspecte directement les échantillons générés.

<!--en:94639566-->
::: {.slide title="Classification à deux échantillons et estimation du rapport de densités"}

<!--en:fa562a5e-->
[Le mécanisme fondamental]{.kicker}

<!--en:7d022792-->
Goodfellow et al. (2014) ont transformé la classification binaire à deux échantillons en un principe d'entraînement génératif en opposant un **générateur** $G$ à un **discriminateur (critique)** $D$ :

<!--en:f1fa3993-->
- **Jeu équilibré à deux échantillons :** étiqueter les tirages réels $x \sim p$ par $y = 1$ et les tirages générés $x' = G(z) \sim q$ par $y = 0$, chacun avec une probabilité a priori $\frac{1}{2}$.

<!--en:798e5da2-->
- **Le critique optimal restitue le logarithme du rapport de densités :** minimiser la perte logarithmique binaire donne la probabilité a posteriori de Bayes $\sigma(D^\star(x)) = \frac{p(x)}{p(x) + q(x)}$, de sorte que le logit optimal vaut :
  $$D^\star(x) = \log \frac{p(x)}{q(x)} = \lambda(x)$$

<!--en:88707ffb-->
- **Des gradients sans densités :** la rétropropagation à travers $D$ pousse les échantillons générés $x' = G(z)$ dans le sens croissant de $\nabla_x D(x')$, déplaçant la masse de probabilité des régions surreprésentées ($q > p \implies D^\star < 0$) vers les régions sous-représentées ($p > q \implies D^\star > 0$).

<!--en:c2d36363-->
::: {.slide title="Trois axes de conception de tout jeu antagoniste"}

<!--en:69ffac88-->
[Cadre unificateur]{.kicker}

<!--en:657ede69-->
- **Pourquoi le minimax classique sature :** lorsque les échantillons générés manquent le support des données, $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$ plafonne à $\mathrm{JS}(p, q) = \log 2 \approx 0.6931$ nats avec un gradient quasi nul.

<!--en:5dfbaa42-->
- **Trois modifications orthogonales :** chaque objectif de GAN modifie ce qu'estime le critique ($D^\star(\lambda)$ face à une fonction témoin $T$), la façon dont les échantillons sont évalués (individuellement ou par paires de Bradley–Terry) ou la régularisation des gradients du critique ($R_1 + R_2$).

<!--en:90fe55c9-->
- **Recette R3GAN modernisée (Huang et al., 2024) :** associe le classement par paires (`RpGAN`) aux pénalités centrées en zéro $R_1 + R_2$ afin d'amortir la dynamique rotationnelle sans BatchNorm.

<!--en:adf10ab6-->
::: {.slide title="Plan du chapitre §{num:chap_gans} : théorie, dynamique et systèmes"}

<!--en:88710d83-->
[Feuille de route architecturale et mathématique]{.kicker}

<!--en:f8aad7b5-->
- **Partie I : objectifs et divergences (§§{sec_basic_gan}–§{num:sec_gan_relativistic}) :** de l'estimation du rapport de densités par perte logarithmique ($D^\star = \log(p/q)$) et des poids non saturants ($2\,D_{\textrm{KL}}(m \,\|\, p)$) aux $f$-divergences, aux IPM ($W_1$, MMD) et à l'appariement relativiste ($d_{\mathrm{Rp}}$).

<!--en:5d265cc3-->
- **Partie II : dynamique et convergence (§{sec_gan_convergence}) :** pourquoi les pas minimax non pénalisés tournent en orbite ou divergent en spirale sur le Dirac-GAN, et comment les pénalités centrées en zéro $R_1 + R_2$ déplacent les valeurs propres du jacobien dans le demi-plan gauche ouvert.

<!--en:03c5e235-->
- **Partie III : images, conditionnement et applications (§§{sec_dcgan}–§{num:sec_gan_beyond}) :** DCGAN face aux architectures sans normalisation, FID/KID et précision/rappel aux $K$ plus proches voisins, critiques à projection et distillation de modèles de diffusion (ADD/DMD2).

<!--en:72b72fbb-->
::: {.slide title="Bancs d'essai fil rouge et guide d'étude"}

<!--en:05adf916-->
[Fil conducteur pédagogique]{.kicker}

<!--en:2d86ef20-->
- **Gaussiennes et mélanges 2D à densité exacte (§{sec_basic_gan}–§{num:sec_gan_relativistic}) :** confronter les logits du critique à $\lambda(x) = \log(p(x)/q(x))$ analytique et mesurer l'ajustement du générateur en nats exacts de $D_{\textrm{KL}}(q \,\|\, p)$ et de $\mathrm{JS}(p, q)$.

<!--en:ea8a9616-->
- **Grille $5 \times 5$ de 25 gaussiennes (§{sec_gan_convergence}) :** déterminer séparément si le classement par paires ou les pénalités de gradient $R_1 + R_2$ éliminent l'abandon de modes.

<!--en:4e8f8ee1-->
- **Synthèse d'images et synthèse conditionnelle (§{sec_basic_gan}, §{sec_dcgan}–§{num:sec_gan_conditional}) :** Fashion-MNIST ($28 \times 28$), sprites Pokémon ($64 \times 64$) et CIFAR-10 à 10 classes ($32 \times 32$).

<!--en:9c0b1285-->
- **Régression bimodale et distillation (§{sec_gan_beyond}) :** banc d'essai à deux bandes $x = c \pm 1 + 0.05\,\xi$ doté d'un enseignant de débruitage analytique exact.

<!--en:e9d832ba-->
::: {.slide title="Vérification des acquis : repères sur la formulation antagoniste"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:d36a1bfa-->
Tester l'intuition sur trois scénarios fondamentaux issus de cette vue d'ensemble du chapitre :

<!--en:ba1c76c2-->
1. **Interprétation du logit d'un critique optimal :** un critique optimal sous perte logarithmique renvoie $D^\star(x_1) = 1.2$ au point $x_1$ et $D^\star(x_2) = -2.0$ au point $x_2$. Que vaut le rapport de densités $p(x)/q(x)$ en chaque point, et au voisinage de quel point le générateur doit-il réduire sa densité d'échantillonnage ?

<!--en:97370dc0-->
2. **Diagnostic de trois modes de défaillance :** au cours de l'entraînement, on observe : (a) les échantillons générés restent loin des données et les gradients du générateur sont presque nuls ; (b) les deux pertes oscillent près de l'équilibre tandis que les échantillons générés parcourent un cycle ; (c) demander un *« oiseau »* renvoie systématiquement le même oiseau canonique. Quel mécanisme du chapitre répond à chaque symptôme ?

<!--en:557b98b6-->
**Réponses :**

<!--en:0ece88d0-->
1. Comme $D^\star(x) = \log(p(x)/q(x))$, on a $p(x_1)/q(x_1) = e^{1.2} \approx \mathbf{3.32}$ (les données réelles y sont $3.3\times$ plus denses) et $p(x_2)/q(x_2) = e^{-2.0} \approx \mathbf{0.135}$ (le générateur y est $\approx 7.4\times$ trop dense). Le générateur doit déplacer de la masse de probabilité depuis **$x_2$** vers **$x_1$**.

<!--en:11e01bae-->
2. **(a)** Employer une **perte non saturante du générateur** (§{sec_basic_gan}) ou un critique régulier/pénalisé (§{sec_gan_objectives}) afin que les échantillons rejetés ($D(x') \ll 0$) conservent un poids de gradient unitaire. **(b)** Ajouter des **pénalités de gradient centrées en zéro $R_1 + R_2$** (§{sec_gan_convergence}) et une moyenne mobile exponentielle (**EMA**, §{sec_dcgan}) pour amortir la dynamique minimax rotationnelle. **(c)** Mesurer le **rappel aux $K$ plus proches voisins par classe** (§{sec_gan_conditional}) pour détecter un effondrement de modes intra-classe masqué par un fort alignement de classifieur.

<!--en:a8dec3da-->
::: {.slide title="Résumé : notations fondamentales et synthèse du chapitre"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:203ebc5e-->
- **Cadre à deux échantillons et log-rapport :** les tirages réels $x \sim p$ et générés $x' = G(z) \sim q$ forment le mélange équilibré $m = \frac{1}{2}(p + q)$, avec pour cible du critique optimal $\lambda(x) = \log(p(x)/q(x))$ et la probabilité a posteriori de Bayes $\eta(x) = \sigma(\lambda(x))$.

<!--en:6a8cae73-->
- **Poids par échantillon du générateur :** repondèrent $\nabla_\theta D(G_\theta(z))$ par $w_{\textrm{sat}} = \sigma(D(x'))$, $w_{\textrm{ns}} = \sigma(-D(x'))$ ou le poids invariant par translation $1 - w_{\textrm{Rp}} = \mathbb{E}_p[\sigma(D(x) - D(x'))]$.

<!--en:be63adec-->
- **Amortissement à l'équilibre :** les pénalités centrées en zéro $R_1 + R_2 = \frac{\gamma}{2}(\mathbb{E}_p\|\nabla_x D\|^2 + \mathbb{E}_q\|\nabla_{x'} D\|^2)$ s'annulent en $q = p$ ($\nabla_x D^\star = \mathbf{0}$) tout en stabilisant les trajectoires minimax.
