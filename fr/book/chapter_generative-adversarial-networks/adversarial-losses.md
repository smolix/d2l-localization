<!--en:459023a5-->
# Pertes antagonistes au-delà des GAN

<!--en:406dbd51-->
Lorsqu'il s'agit de prédire un unique scalaire tel que le prix d'une maison, minimiser l'erreur quadratique moyenne (perte $L_2$) constitue la pratique habituelle. Sur des problèmes de génération conditionnelle d'images, comme la super-résolution (associer une vignette basse résolution $c$ à une image haute résolution $x$) ou la traduction d'esquisse en photographie (pix2pix ; :citet:`Isola.Zhu.Zhou.ea.2017`), les pertes de régression pixel par pixel $L_2$ et $L_1$ produisent en revanche des sorties floues. De multiples textures haute résolution distinctes sont en effet compatibles avec une même entrée basse résolution, et minimiser l'erreur quadratique pixel par pixel contraint le réseau à renvoyer leur moyenne conditionnelle $\mathbb{E}[x \mid c]$, un flou qui n'appartient à aucune des images nettes plausibles. Associer à la perte de régression un discriminateur $D(x, c)$ évaluant le réalisme de la sortie pour la condition $c$ restitue des détails nets de haute fréquence.

<!--en:dcf38e64-->
Ce mécanisme explique pourquoi les pertes antagonistes demeurent largement employées alors même que les modèles de diffusion et de flow matching (:numref:`chap_diffusion`) ont supplanté les GAN autonomes pour la synthèse générale d'images. Un discriminateur appris intervient toujours dans l'entraînement des générateurs en un pas distillés à partir de modèles de diffusion multipas, des autoencodeurs d'images (segmenteurs visuels) sur lesquels opèrent les modèles de diffusion latente, ainsi que des vocodeurs audio neuronaux reconstruisant des formes d'onde vocales à partir de spectrogrammes. Dans cette section, nous analysons l'effet de moyennage conditionnel sur un problème minimal de régression bimodale, démontrons pourquoi la distillation en un pas depuis un enseignant de débruitage à fort bruit s'effondre sur la moyenne conditionnelle en l'absence de discriminateur, puis passons en revue le rôle des pertes antagonistes dans les pipelines génératifs contemporains.

<!--en:0682ddb2-->
## Moyennes conditionnelles et cibles multimodales

<!--en:b39714c3-->
### Décomposition par la moyenne conditionnelle

<!--en:2feda223-->
Soit $g(c)$ un prédicteur déterministe de $x$ sachant la condition $c$, et notons $\mu(c) = \mathbb{E}[x \mid c]$ la moyenne conditionnelle. Ajouter et retrancher $\mu(c)$ à l'intérieur de $\mathbb{E}[\|x - g(c)\|^2]$ annule le terme croisé $2\,\mathbb{E}[\langle x - \mu(c), \mu(c) - g(c) \rangle] = 0$ (par espérance itérée conditionnellement à $c$), laissant apparaître la décomposition orthogonale :

<!--en:f8046c22-->
Le premier terme est la variance conditionnelle irréductible $\operatorname{Var}(x \mid c)$, et le second la distance quadratique entre $g(c)$ et $\mu(c)$. L'erreur quadratique admet ainsi pour unique minimiseur la moyenne conditionnelle $g^\star(c) = \mu(c)$. Lorsque $p(x \mid c)$ est unimodale et concentrée, $\mu(c)$ constitue une cible représentative ; lorsque $p(x \mid c)$ est multimodale, $\mu(c)$ tombe dans la région de faible densité séparant les modes. Remplacer la perte $L_2$ par la perte $L_1$ $\mathbb{E}[|x - g(c)|]$ ne fait que substituer à la moyenne conditionnelle la médiane conditionnelle coordonnée par coordonnée (exercice :exref:`ex_adversarial-losses-mean-and-median`), laquelle se situe tout autant hors du support d'une loi bimodale symétrique.

<!--en:edaf0e92-->
### Un banc d'essai bimodal à deux bandes

<!--en:2ee4f377-->
Considérons une distribution conditionnelle unidimensionnelle avec $c \sim \textrm{Uniform}[-1, 1]$ et deux bandes de données parallèles séparées par un couloir vide :

<!--en:e642bce1-->
La moyenne conditionnelle $\mu(c) = c$ suit l'axe du couloir vide à mi-chemin des bandes $x = c \pm 1$, atteignant $\mathbb{E}[(x - \mu(c))^2] = 1 + 0.05^2 = 1.0025$. À l'inverse, un prédicteur qui s'engage sur la bande supérieure $g(c) = c + 1$ subit une erreur quadratique de $\tfrac12(0) + \tfrac12(2^2) + 0.05^2 = 2.0025$ – soit exactement le double. L'erreur quadratique pénalise donc le choix franc d'un mode valide des données.

<!--en:0c1f6341-->
Un discriminateur conditionnel $D(x, c)$, en revanche, estime le log-rapport de densités (:numref:`sec_gan_conditional`) :

<!--en:9f2cb398-->
Dans le couloir vide où $p(x, c) \approx 0$, $D^\star(x, c)$ est fortement négatif, de sorte que minimiser la perte antagoniste non saturante $-\log \sigma(D(\hat x, c))$ pousse le prédicteur $\hat x = g(c)$ vers l'une des bandes de données de forte densité.

<!--en:4b6ff38c-->
Nous vérifions ce phénomène en entraînant deux perceptrons multicouches identiques à 2 couches cachées $\tanh$ (`g_mse` et `g_adv`) à partir des mêmes poids initiaux : `g_mse` minimise l'erreur quadratique, tandis que `g_adv` est entraîné face à un discriminateur Leaky ReLU $D(x, c)$ à l'aide de `d2l.gan_loss_D` et `d2l.gan_loss_G` (:numref:`sec_gan_convergence`).

<!--en:72917b8c-->
Le premier réseau élève minimise l'erreur quadratique avec l'optimiseur Adam, son taux d'apprentissage décroissant selon un profil cosinus de 0,01 à zéro en 2000 pas. Point n'est besoin d'expérience pour connaître son point d'arrivée : d'après l':eqref:`eq_beyond_condmean`, il doit épouser la droite $x = c$, à une unité de chacune des deux bandes. Il sert de témoin pour le second réseau.

<!--en:d37088af-->
Le second élève joue le jeu en perte logarithmique, au moyen des fonctions `d2l.gan_loss_D` et `d2l.gan_loss_G` de la :numref:`sec_gan_convergence`. À chaque itération, le critique effectue un pas de régression logistique opposant les paires réelles $(x, c)$ aux paires prédites $(\hat x, c)$, puis l'élève effectue un pas sur $-\log \sigma\big(D(\hat x, c)\big)$ face au critique mis à jour. La prédiction entre dans le jeu accompagnée du bruit d'observation des données, $\hat x = g(c) + 0.05\,\xi'$ avec un tirage frais $\xi' \sim \mathcal{N}(0, 1)$, afin que les deux distributions ne diffèrent que par l'emplacement de leur masse et non par leur régularité. Un jeu minimax progressant plus lentement qu'une régression directe, cet élève bénéficie de 8000 pas ; le modèle par erreur quadratique a déjà convergé au bout de 2000 pas, et prolonger son entraînement ne le déplacerait plus.

<!--en:9e6ab311-->
Trois indicateurs résument chaque élève sur une grille de 201 entrées : la distance moyenne de sa courbe à la bande la plus proche, sa distance moyenne à la moyenne conditionnelle $x = c$, et la fraction des entrées pour lesquelles la courbe s'écarte de plus de 0,25 des deux bandes à la fois.

<!--en:b4bb506a-->
Tracer les deux courbes apprises contenues dans `curves` par-dessus l'échantillon d'entraînement `(c_data, x_data)` et la moyenne conditionnelle en pointillés $x = c$ rend immédiatement visible le contraste entre régression et entraînement antagoniste :

<!--en:c38bd3ff-->
Conformément à l'analyse, le modèle par erreur quadratique `g_mse` suit la moyenne conditionnelle $\mu(c) = c$ au milieu du couloir vide (à environ une unité de chaque bande, avec $100\%$ des prédictions hors des bandes). Le modèle antagoniste `g_adv` s'engage quant à lui franchement sur des bandes de données valides (à quelques centièmes de la bande la plus proche en moyenne, avec au plus $2\%$ des points traversant le couloir).

<!--en:331c5c23-->
Observons ici le compromis fondamental entre perception et distorsion :cite:`Blau.Michaeli.2017` : même un échantillonneur stochastique idéal $\hat x \sim p(x \mid c)$ présente une erreur quadratique moyenne égale à $2\,\operatorname{Var}(x \mid c)$ – soit le double de l'EQM (ou $3\text{ dB}$ de moins en PSNR) de la moyenne conditionnelle floue $\mu(c)$ (exercice :exref:`ex_adversarial-losses-perfect-sampler`). En outre, comme une fonction déterministe $g(c)$ ne peut renvoyer qu'une seule valeur par entrée $c$, couvrir simultanément les *deux* bandes exige de fournir une variable latente stochastique $z$ aux côtés de $c$ : $\hat x = g(c, z)$ (exercice :exref:`ex_adversarial-losses-latent-bit`).

<!--en:e69310a1-->
## Discriminateurs en distillation de diffusion

<!--en:938213a4-->
### Les débruiteurs comme moyennes conditionnelles

<!--en:7d7322b2-->
Les modèles de diffusion et de flow matching (:numref:`chap_diffusion`) entraînent par erreur quadratique un réseau débruiteur à prédire la donnée propre $x_0$ à partir d'une observation bruitée $x_\tau = x_0 + \tau\xi$ ($\xi \sim \mathcal{N}(0, I)$). D'après l':eqref:`eq_beyond_condmean`, le débruiteur optimal calcule la moyenne conditionnelle a posteriori $\mathbb{E}[x_0 \mid x_\tau]$ (:numref:`sec_diffusion-denoising`). Aux grands niveaux de bruit $\tau$, de nombreuses images propres sont compatibles avec $x_\tau$, si bien que $\mathbb{E}[x_0 \mid x_\tau]$ est une moyenne floue ; les échantillonneurs multipas évitent de renvoyer cette moyenne en enchaînant de nombreux petits pas depuis le fort bruit jusqu'à $\tau \to 0$.

<!--en:0b297d0a-->
Lorsqu'on *distille* un enseignant de diffusion multipas en un générateur élève rapide à un seul pas (:numref:`sec_diffusion-few-step`), une approche courante consiste à ajouter un bruit $\tau\xi$ à la sortie $\hat x$ de l'élève puis à régresser $\hat x$ vers l'estimation débruitée $\mathbb{E}[x_0 \mid \hat x + \tau\xi]$ fournie par l'enseignant figé. À fort bruit $\tau$, cependant, cette cible débruitée de l'enseignant est elle-même une moyenne conditionnelle – qui ramène inexorablement l'élève en un pas vers une moyenne floue si aucun critique antagoniste n'est adjoint.

<!--en:e4f571a9-->
### Distillation sous forme fermée sur le banc d'essai à deux bandes

<!--en:99930088-->
Sur le problème à deux bandes de l':eqref:`eq_beyond_twoband`, l'enseignant de débruitage optimal au sens de Bayes au niveau de bruit $\tau$ s'exprime sous forme fermée. Sachant une observation bruitée $\tilde x = x + \tau\xi$ issue d'un point de la bande $b \in \{-1, +1\}$, on a $\tilde x \mid c, b \sim \mathcal{N}(c + b, \tau^2 + 0.05^2)$. Par la formule de Bayes, le log-rapport de cotes a posteriori de $b = +1$ par rapport à $b = -1$ vaut $2(\tilde x - c)/(\tau^2 + 0.05^2)$, d'où le centre de bande moyen a posteriori :

<!--en:4e6b54b8-->
Munissons à présent chaque élève $g(c, z)$ d'une variable latente gaussienne unidimensionnelle $z \sim \mathcal{N}(0, 1)$ lui donnant la capacité de couvrir les deux bandes, et comparons trois objectifs d'entraînement pour un bruit d'enseignant $\tau = 2$ :

<!--en:6d009697-->
1. *Régression seule* : minimisation de $\|\hat x - \operatorname{stop\_grad}(\text{teacher}(\hat x + \tau\xi, c, \tau))\|^2$. Comme la pente de l':eqref:`eq_beyond_teacher` par rapport à $\tilde x$ est au plus $(\tau^2 + 0.05^2)^{-1} \approx \tfrac14 < 1$ en $\tau = 2$, l'équation de point fixe $u = \mathbb{E}_\xi[\tanh((u + \sqrt{\tau^2 + 0.05^2}\,\xi)/(\tau^2 + 0.05^2))]$ vérifiée par l'écart $u = g(c, z) - c$ admet pour unique point fixe contractant $u = 0$ (le couloir vide).

<!--en:0df62ab1-->
2. *Critique seul* : entraînement de $g(c, z)$ face à un discriminateur conditionnel $D(x, c)$ au moyen de `d2l.gan_loss_D` et `d2l.gan_loss_G`.

<!--en:6cfad6c8-->
3. *Critique + régression* : somme à poids égaux de la perte antagoniste et de la perte de régression vers l'enseignant (comme dans la distillation antagoniste de diffusion, ADD ; :citet:`Sauer.Lorenz.Blattmann.ea.2023`).

<!--en:f689ab33-->
Un élève définit désormais une distribution de sorties en chaque condition $c$. La fonction `band_shares` l'évalue sur les 201 entrées de la première expérience et sur 64 quantiles régulièrement espacés de la variable latente, puis renvoie la distance moyenne à la bande la plus proche ainsi que les parts des sorties situées à moins de 0,25 de la bande supérieure et de la bande inférieure.

<!--en:caa1cc83-->
Chaque configuration d'élève est entraînée sur trois graines aléatoires. Pour une graine donnée, les trois élèves partent des mêmes poids initiaux et observent les mêmes données.

<!--en:b2ba4445-->
Les résultats moyennés sur les trois graines confirment l'analyse de point fixe :

<!--en:7663dd9c-->
- *La régression vers l'enseignant à fort bruit* fait s'effondrer $100\%$ des sorties dans le couloir vide (à environ une unité de chaque bande), en ignorant totalement la variable latente $z$.

<!--en:2cb0e85b-->
- *Le critique seul* et *Critique + régression* placent tous deux $98\text{--}99\%$ des sorties directement sur les deux bandes de données (distance moyenne de quelques centièmes, toujours inférieure à $0.1$), en répartissant équitablement la masse de probabilité ($\sim 49\% / 49\%$) entre la bande supérieure et la bande inférieure grâce à la variable latente $z$. Comme les bandes sont très fines ($\sigma = 0.05$), la pente de rappel du critique optimal ($\delta / 0.05^2 = 400\delta$) domine aisément la faible attraction centripète exercée par l'enseignant à fort bruit.

<!--en:5b6daf8c-->
### Distillation, autoencodeurs et vocodeurs à grande échelle

<!--en:ae959f06-->
Cette alliance d'un ancrage par régression ou perte perceptuelle et d'un discriminateur antagoniste se retrouve dans trois grandes familles de systèmes génératifs modernes :

<!--en:f2960c5f-->
1. **Distillation antagoniste de diffusion (ADD et DMD2) :** ADD :cite:`Sauer.Lorenz.Blattmann.ea.2023` entraîne un générateur d'images en un pas en combinant une perte de régression vers un enseignant de débruitage et un discriminateur construit sur des caractéristiques figées de DINOv2, retrouvant exactement la hiérarchie de notre expérience (la régression seule vers l'enseignant produit des images floues, tandis que l'ajout du discriminateur génère des échantillons nets en un seul pas). La distillation par appariement de distributions (DMD ; :citet:`Yin.Gharbi.Zhang.ea.2024`) exploite la différence entre le score d'un enseignant figé $\nabla_x \log p_\tau$ et le score d'un modèle de diffusion ajusté à la distribution générée $\nabla_x \log q_\tau$ pour descendre le gradient de $D_{\textrm{KL}}(q_\tau \,\|\, p_\tau)$. Nous avons déjà rencontré cette différence : $\nabla_x \log p_\tau - \nabla_x \log q_\tau = \nabla_x \lambda_\tau$ n'est autre que le gradient par rapport à l'entrée du critique optimal $\lambda_\tau = \log(p_\tau/q_\tau)$ entre les distributions bruitées. La mise à jour du générateur de DMD équivaut donc à la descente de divergence KL inverse non pondérée ($w = 1$) de l'exercice :exref:`ex_gan-generator-weight-divergences`, où la pente du critique est fournie par deux réseaux de score au lieu d'un discriminateur. Les deux distributions étant bruitées, leurs supports se recouvrent à tout niveau de bruit $\tau > 0$, réalisant le bruit d'instance de la :numref:`subsec_gan_disjoint_supports`. DMD2 :cite:`Yin.Gharbi.Park.ea.2024` y adjoint un discriminateur antagoniste face aux images réelles afin de permettre à l'élève en un pas de surpasser la qualité de son enseignant.

<!--en:f4fd6c32-->
2. **Autoencodeurs d'images latentes (segmenteurs visuels) :** les modèles de diffusion latente (:numref:`sec_diffusion-latent`) compriment les images dans un espace latent de dimension réduite à l'aide d'un autoencodeur (tel que VQGAN ou le VAE de Stable Diffusion ; :citet:`Esser.Rombach.Ommer.2021,Rombach.Blattmann.Lorenz.ea.2022`). Comme le code latent comprimé sous-détermine les textures locales fines, l'entraînement du décodeur par des pertes pixel par pixel $L_1/L_2$ et perceptuelle (LPIPS) est complété par un discriminateur par patchs (PatchGAN) garantissant des textures haute fréquence nettes.

<!--en:5984b9f1-->
3. **Vocodeurs vocaux neuronaux :** les chaînes de synthèse vocale prédisent généralement un mel-spectrogramme (qui spécifie l'amplitude fréquentielle trame par trame mais écarte la phase) puis recourent à un vocodeur tel que HiFi-GAN :cite:`Kong.Kim.Bae.2020` pour inverser ce spectrogramme en forme d'onde audio. Comme l'espérance d'une sinusoïde $\sin(\omega n + \vartheta)$ par rapport à une phase inconnue $\vartheta \sim \textrm{Uniform}[-a, a]$ voit son amplitude multipliée par $\sin(a)/a$ – s'annulant complètement lorsque $\vartheta \sim \textrm{Uniform}[-\pi, \pi]$ (exercice :exref:`ex_adversarial-losses-phase`) – une régression directe sur la forme d'onde s'effondre vers le silence ; HiFi-GAN combine donc une perte $L_1$ sur le mel-spectrogramme et une perte d'appariement de caractéristiques sur les activations des discriminateurs avec des discriminateurs temporels multipériodes et multiéchelles.

<!--en:75054aad-->
## Comparaison des objectifs antagonistes de ce chapitre

<!--en:6f0e4e44-->
Le :numref:`tab_gan_games` synthétise les six formulations antagonistes étudiées au fil de ce chapitre selon trois axes : ce qu'estime le critique optimal, la manière dont il évalue les entrées et la régularisation appliquée à la classe de fonctions du critique.

<!--en:f65f7f1c-->
:Synthèse des objectifs antagonistes analysés dans ce chapitre.

<!--en:8d2e8696-->
| objectif | estimation du critique optimal | règle d'évaluation | contrainte / régularisation du critique | comportement sur supports disjoints (au critique optimal) |

<!--en:3cf54432-->
| perte logarithmique / $f$-GAN (:numref:`sec_basic_gan`, :numref:`sec_gan_objectives`) | $\log(p/q)$ ou $f'(p/q)$ | classification sur échantillon unique | sans contrainte | sature |

<!--en:46b71a03-->
| perte charnière (:numref:`sec_gan_objectives`) | $\operatorname{sign}\log(p/q)$ | classification à marge | sans contrainte (ou norme spectrale) | sature (linéaire jusqu'à $2/\kappa$ avec un critique $\kappa$-lipschitzien) |

<!--en:77c406fa-->
| MMD (:numref:`sec_gan_objectives`) | $p - q$ lissé par noyau (témoin) | différence des moyennes | boule unité d'un RKHS | gradient non nul dans la largeur de bande $s$ du noyau |

<!--en:b5b7d8b0-->
| Wasserstein-1 (:numref:`sec_gan_objectives`) | potentiel de Kantorovich | différence des moyennes | boule 1-lipschitzienne (p. ex. WGAN-GP) | pente unitaire quelle que soit la séparation |

<!--en:6bbbfc5b-->
| RpGAN (:numref:`sec_gan_relativistic`) | $\log(p/q) + c$ | classement par paires de Bradley–Terry | sans contrainte | sature |

<!--en:b5da4a4c-->
| R3GAN : RpGAN + $R_1 + R_2$ (:numref:`sec_gan_convergence`) | $\log(p/q)$ filtré passe-bas sous l'échelle $2\sqrt{\gamma}$ | classement par paires de Bradley–Terry | pénalité de gradient d'entrée centrée en zéro sur $p$ et $q$ | interpolation lisse à travers les lacunes grâce au réseau pénalisé |

<!--en:e6bc5681-->
Par rapport aux modèles itératifs de diffusion et de flot (:numref:`chap_diffusion`), les générateurs antagonistes offrent une inférence en une seule passe et des sorties nettes sur les problèmes inverses sous-déterminés, en contrepartie de quatre difficultés inhérentes : (i) l'absence d'évaluation explicite de la vraisemblance, (ii) une dynamique minimax couplée à deux réseaux nécessitant le réglage de pénalités de gradient, (iii) une faible pénalisation intrinsèque de l'abandon de modes (:numref:`subsec_gan_mode_dropping`) et (iv) d'éventuelles instabilités d'entraînement à grande échelle :cite:`Brock.Donahue.Simonyan.2019`. Dans le prochain chapitre (:numref:`chap_diffusion`), nous aborderons les modèles de diffusion et de flow matching, qui remplacent l'entraînement minimax par un débruitage itératif multipas.

<!--en:30ac03ff-->
## Résumé

<!--en:1481ad4d-->
Minimiser l'erreur quadratique $\mathbb{E}[\|x - g(c)\|^2]$ conduit un prédicteur vers la moyenne conditionnelle $\mu(c) = \mathbb{E}[x \mid c]$ (:eqref:`eq_beyond_condmean`), qui fait la moyenne entre des modes distincts dès que la cible $x$ est ambiguë sachant $c$. Associer au prédicteur un discriminateur conditionnel $D(x, c)$ estimant $\log(p(x, c)/q(x, c))$ pénalise les prédictions situées dans les couloirs de faible densité entre modes et contraint les sorties à demeurer sur la variété des données, au prix d'une hausse allant jusqu'au double de l'EQM ($3\text{ dB}$ en PSNR) en échange du réalisme perceptuel :cite:`Blau.Michaeli.2017`. Comme un débruiteur de diffusion calcule lui aussi la moyenne a posteriori $\mathbb{E}[x_0 \mid x_\tau]$, distiller un générateur en un pas par régression directe sur un débruiteur à fort niveau de bruit contracte les prédictions vers une moyenne floue, à moins d'y adjoindre un critique antagoniste. Pour la même raison, les discriminateurs antagonistes demeurent des briques essentielles des autoencodeurs d'images latents, des vocodeurs neuronaux de parole et des générateurs de diffusion distillés en un pas.

<!--en:2294243a-->
## Exercices

<!--en:83b06ae0-->
1. **Compromis perception-distorsion d'un échantillonneur idéal.** Soit $\hat x \sim p(x \mid c)$ tiré indépendamment de $x$ sachant $c$, de sorte que le prédicteur épouse exactement la véritable loi conditionnelle $p(x \mid c)$ :cite:`Blau.Michaeli.2017`.
    1. À l'aide de l':eqref:`eq_beyond_condmean`, démontrez que $\mathbb{E}\big[(x - \hat x)^2\big] = 2\, \mathbb{E}\big[(x - \mu(c))^2\big]$. Combien de décibels de PSNR ($10 \log_{10}(x_{\max}^2 / \text{MSE})$) un échantillonneur exact perd-il par rapport à la moyenne conditionnelle $\mu(c)$ ?
    1. Sur la loi à deux bandes de l':eqref:`eq_beyond_twoband`, comparez l'erreur quadratique espérée de l'échantillonneur exact à celle de $\mu(c) = c$ ($1.0025$) et à celle du prédicteur monobande $g(c) = c + 1$ ($2.0025$). Lequel des trois est indiscernable des données réelles pour un critique optimal $D(x, c)$ ?
    1. Soit $x \sim \mathcal{N}(0, 1)$ et $c = x + \tau\xi$ avec $\xi \sim \mathcal{N}(0, 1)$ indépendant. Montrez que le prédicteur linéaire déterministe $\hat x = c / \sqrt{1 + \tau^2}$ reproduit la loi marginale $\mathcal{N}(0, 1)$ de $x$, puis calculez le rapport entre son EQM et celle de la moyenne conditionnelle $\mathbb{E}[x \mid c]$ pour $\tau \in \{0.1, 1, 10\}$.
   :exlabel:`ex_adversarial-losses-perfect-sampler`

<!--en:b3aa28dc-->
1. [code] **Moyenne conditionnelle contre médiane conditionnelle ($L_2$ face à $L_1$).** Minimiser l'erreur absolue $\mathbb{E}[|x - g(c)|]$ produit une médiane conditionnelle $x_{\textrm{med}}(c)$ vérifiant $P(x \leq x_{\textrm{med}}(c) \mid c) = \tfrac12$.
    1. Si le décalage $b$ dans l':eqref:`eq_beyond_twoband` prend les valeurs $(-1, 0, +1)$ avec les probabilités $(\tfrac13, \tfrac13, \tfrac13)$ ou $(\tfrac14, \tfrac14, \tfrac12)$, déterminez la moyenne conditionnelle et la médiane conditionnelle dans chaque cas et précisez si chacune se situe sur une bande de données.
    1. Sur le problème à deux bandes muni d'une loi a priori asymétrique $P(b = +1) = r$, calculez la moyenne conditionnelle en fonction de $r$, montrez que pour $r = \tfrac34$ la médiane conditionnelle se trouve sur la bande supérieure et caractérisez le risque $L_1$ à travers le couloir $g(c) - c \in (-1, 1)$ lorsque $r = \tfrac12$.
    1. Entraînez une copie de `g_mse` avec la perte $L_1$ dans les configurations de (a) et (b), puis comparez les courbes apprises à vos prédictions analytiques.
   :exlabel:`ex_adversarial-losses-mean-and-median`

<!--en:66b6e921-->
1. [code] **Ajout d'une variable latente binaire.** ● Enrichissez l'élève de la :numref:`subsec_gan_beyond_capacity` d'une variable latente binaire uniforme indépendante $z \in \{-1, +1\}$ telle que $\hat x = g(c, z)$, tandis que le critique continue d'évaluer des paires $(x, c)$.
    1. Entraînez un élève par erreur quadratique et un autre de manière antagoniste, puis vérifiez à quelles bandes sont associés $z = -1$ et $z = +1$. Pourquoi l'élève entraîné par erreur quadratique ignore-t-il $z$ ?
    1. L'estimation implicite du maximum de vraisemblance (IMLE, :citet:`Li.Malik.2018`) minimise $\mathbb{E}_{(c, x)}[\min_{z \in \{-1, +1\}} (g(c, z) - x)^2]$ sans recourir à un critique. Entraînez un élève avec cette perte et expliquez pourquoi le fait de prendre le minimum sur $z$ pour chaque point de données force les deux états latents à couvrir des bandes distinctes.
   :exlabel:`ex_adversarial-losses-latent-bit`

<!--en:8ff341bf-->
1. **Optimisation discriminative directe (DDO).** La méthode DDO :cite:`Zheng.Chen.Chen.ea.2025` affine un modèle à vraisemblance $q_\theta$ par rapport à une copie de référence figée $q_{\textrm{ref}}$ en paramétrant directement le critique comme le log-rapport de vraisemblance $D_\theta(x) = \log(q_\theta(x) / q_{\textrm{ref}}(x))$ et en minimisant la perte logistique du discriminateur $J(\theta) = -\mathbb{E}_{x \sim p}[\log \sigma(D_\theta(x))] - \mathbb{E}_{x \sim q_{\textrm{ref}}}[\log \sigma(-D_\theta(x))]$ à partir de $\theta = \theta_{\textrm{ref}}$.
    1. Montrez que si $q_\theta = p$, alors $D_\theta(x)$ est égal au critique optimal $D^\star(x)$ entre $p$ et $q_{\textrm{ref}}$.
    1. En utilisant $\mathbb{E}_{x \sim q_\theta}[\nabla_\theta \log q_\theta(x)] = 0$, montrez qu'à l'initialisation ($\theta = \theta_{\textrm{ref}}$, où $D_\theta(x) = 0$), le gradient $\nabla_\theta J(\theta)$ vaut $\tfrac12$ fois le gradient de la log-vraisemblance négative $-\nabla_\theta \mathbb{E}_{x \sim p}[\log q_\theta(x)]$.
   :exlabel:`ex_adversarial-losses-ddo-plays-log-loss`

<!--en:0463b050-->
1. **Ambiguïté de phase et moyennage de formes d'onde dans les vocodeurs de parole.** Modélisez une trame audio unique de longueur $N$ par une sinusoïde $x_n = \sin(\omega n + \vartheta)$ pour $n = 0, \ldots, N - 1$, où la pulsation $\omega$ est connue d'après le spectrogramme et la phase $\vartheta \sim \textrm{Uniform}[-a, a]$ ($0 < a \leq \pi$) est non observée.
    1. Montrez que la forme d'onde moyenne conditionnelle $\mathbb{E}_\vartheta[x_n] = \frac{\sin a}{a}\sin(\omega n)$ voit son amplitude atténuée d'un facteur $\frac{\sin a}{a}$ (s'annulant jusqu'au silence lorsque $a = \pi$).
    1. Pour $\omega = 2\pi k / N$ ($0 < k < N/2$), montrez que les modules $|\hat x_m|$ de la transformée de Fourier discrète (TFD) sont indépendants de $\vartheta$.
    1. Si deux trames adjacentes sont générées avec des phases indépendantes $\vartheta_1 \neq \vartheta_2$, les pertes sur le module de la TFD par trame sont nulles sur chaque trame prise isolément. Quel artefact apparaît à la frontière entre trames, et pourquoi un discriminateur de forme d'onde dans le domaine temporel le détecte-t-il ?
   :exlabel:`ex_adversarial-losses-phase`

<!--en:58234517-->
[Discussions](https://d2l.discourse.group/t/36814)

<!--en:17e6e862-->
Pertes antagonistes au-delà des GAN autonomes<br>**flou de la moyenne conditionnelle · compromis perception-distorsion · distillation de diffusion (ADD et DMD2) · critiques par patchs VQGAN · vocodeurs vocaux HiFi-GAN**

<!--en:6090b2ea-->
::: {.slide title="Pourquoi la régression pixel par pixel floute les cibles multimodales"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:4cb40cad-->
- **L'échec par moyennage des pertes ponctuelles :** sur des tâches admettant plusieurs sorties plausibles $x$ pour une même condition $c$ (super-résolution, inpainting, inversion de spectrogramme), minimiser $L_2$ ou $L_1$ pixel par pixel contraint un prédicteur $g(c)$ à renvoyer la **moyenne conditionnelle** ou la médiane – un flou étranger à tous les modes.

<!--en:bf221b7d-->
- **Où les critiques antagonistes restent indispensables aujourd'hui :** (1) distillation de diffusion en un pas (ADD / SDXL-Turbo, DMD2), (2) autoencodeurs d'images latentes (VQGAN, VAE de Stable Diffusion) et (3) vocodeurs vocaux neuronaux (HiFi-GAN).

<!--en:06099f1c-->
::: {.slide title="Décomposition orthogonale par la moyenne conditionnelle"}

<!--en:b0b2c77d-->
[Pourquoi L₂ moyenne l'ambiguïté]{.kicker}

<!--en:d2dd9303-->
- **Unique minimiseur $L_2$ :** ajouter et retrancher $\mu(c) = \mathbb{E}[x \mid c]$ élimine le terme croisé par espérance itérée, prouvant que $g^\star(c) = \mu(c)$ pixel par pixel.

<!--en:450633a9-->
- **Vide intermodal :** lorsque $p(x \mid c)$ est bimodale, la moyenne conditionnelle $\mu(c)$ ($L_2$) comme la médiane conditionnelle ($L_1$) tombent dans la région vide de faible densité séparant les modes.

<!--en:a1298380-->
::: {.slide title="Le banc d'essai bimodal à deux bandes"}

<!--en:ee6baa3f-->
[Banc d'essai analytique minimal]{.kicker}

<!--en:9fe79ca6-->
- **Moyenne conditionnelle $\mu(c) = c$ (couloir vide) :** se situe à $20\sigma$ de toute donnée réelle, tout en atteignant l'EQM minimale possible de **$1.0025$**.

<!--en:233bdf6d-->
- **Prédicteur engagé sur une bande $g(c) = c + 1$ :** produit toujours des données valides, mais subit une EQM de **$2.0025$** ($2\times$ plus élevée).

<!--en:c4dcf445-->
- **Critique antagoniste $D(x, c)$ :** pénalise le couloir vide ($D^\star = \log(p/q) \ll 0$) et repousse les prédictions sur une bande valide.

<!--en:4d33cce4-->
::: {.slide title="Entraîner un prédicteur par erreur quadratique face à un prédicteur antagoniste" only="pytorch"}

<!--en:ab269957-->
[Comparaison contrôlée en code]{.kicker}

<!--en:1b7a5132-->
Entraînement de deux MLP $\tanh$ identiques à 2 couches cachées (`g_mse` et `g_adv`, $1 \to 32 \to 32 \to 1$) depuis les mêmes poids initiaux. `g_adv` ajoute le bruit d'observation des données $0.05\,\xi'$ et s'entraîne face à un critique Leaky ReLU $D(x, c)$ via `gan_loss_D` et `gan_loss_G` :

<!--en:54069185-->
::: {.slide title="Entraîner un prédicteur par erreur quadratique face à un prédicteur antagoniste" only="jax"}

<!--en:ab269957-2-->
[Comparaison contrôlée en code]{.kicker}

<!--en:1b7a5132-2-->
Entraînement de deux MLP $\tanh$ identiques à 2 couches cachées (`g_mse` et `g_adv`, $1 \to 32 \to 32 \to 1$) depuis les mêmes poids initiaux. `g_adv` ajoute le bruit d'observation des données $0.05\,\xi'$ et s'entraîne face à un critique Leaky ReLU $D(x, c)$ via `gan_loss_D` et `gan_loss_G` :

<!--en:dd8e650d-->
::: {.slide title="Entraîner un prédicteur par erreur quadratique face à un prédicteur antagoniste (suite)" only="jax"}

<!--en:ab269957-3-->
[Comparaison contrôlée en code]{.kicker}

<!--en:22c8e2db-->
`g_adv` s'entraîne au contraire face au critique, à raison d'un pas de `gan_loss_D` et d'un pas de `gan_loss_G` par lot :

<!--en:fbd0cff8-->
::: {.slide title="Résultats sur les deux bandes : couloir vide contre choix d'un mode"}

<!--en:63718f6d-->
[Vérification empirique]{.kicker}

<!--en:14420d0a-->
L'évaluation des deux prédicteurs entraînés sur $201$ entrées $c \in [-1, 1]$ confirme la prédiction analytique :

<!--en:3b845f42-->
- **Élève par erreur quadratique (`g_mse`) :** suit la moyenne conditionnelle $x = c$ au fond du couloir vide (à environ une unité de chaque bande ; $100\%$ des prédictions hors des bandes).

<!--en:0a78c00c-->
- **Élève antagoniste (`g_adv`) :** s'engage sur une bande de données valide (à quelques centièmes de la bande la plus proche en moyenne ; au plus $2\%$ des points hors des bandes là où la courbe continue change de branche).

<!--en:8539f679-->
::: {.slide title="Le compromis perception-distorsion"}

<!--en:01e6b853-->
[Théorème de Blau et Michaeli]{.kicker}

<!--en:a85af4e7-->
- **Facteur exact de 2 sur l'EQM :** pour un échantillonneur stochastique idéal $\hat{x} \sim p(x \mid c)$ épousant exactement la loi conditionnelle des données ($q = p$), l'erreur quadratique moyenne vaut **le double** de celle de la moyenne conditionnelle $\mu(c)$ ($2.0050$ contre $1.0025$).

<!--en:602c76fe-->
- **Pénalité de 3 dB en PSNR (Blau & Michaeli, 2018) :** un réalisme perceptuel parfait coûte intrinsèquement jusqu'à $10\log_{10} 2 \approx 3.01\text{ dB}$ de PSNR par rapport à la moyenne conditionnelle floue.

<!--en:f1f165ff-->
::: {.slide title="Ambiguïté de la cible face à la capacité du modèle"}

<!--en:f59cc544-->
[Pourquoi une variable latente est indispensable]{.kicker}

<!--en:b3045020-->
- **1. Ambiguïté intrinsèque de la cible (incertitude aléatoire) :** comme $c$ ne contient aucun bit d'information sur le signe de la bande $b \in \{-1, +1\}$, *aucune* fonction déterministe $g(c)$, quelles que soient sa largeur ou sa profondeur, ne peut couvrir les deux bandes pour un même $c$.

<!--en:201aae48-->
- **2. Limite de capacité du modèle :** même lorsqu'une transformation déterministe existe (telle qu'une EDO de diffusion), un petit réseau en 1 pas moyenne les transitions abruptes sous une régression $L_2$.

<!--en:c75a42b1-->
- **Aiguillage par variable latente stochastique :** doter l'élève de $z \sim \mathcal{N}(0, 1)$ permet à $\hat{x} = g(c, z)$ de répartir équitablement $z > 0$ et $z < 0$ vers chacune des deux bandes.

<!--en:949d1c4f-->
::: {.slide title="Débruiteurs de diffusion et distillation en un pas"}

<!--en:1df56169-->
[Pourquoi les enseignants à fort bruit produisent du flou]{.kicker}

<!--en:c4d150e9-->
- **Faible bruit ($\tau \ll 1$) contre fort bruit ($\tau \gg 1$) :** à faible bruit, $x_\tau = x_0 + \tau\xi$ détermine quasi uniquement $x_0$, rendant $\mathbb{E}[x_0 \mid x_\tau]$ net ; à fort bruit, de multiples images propres correspondent à $x_\tau$, faisant de $\mathbb{E}[x_0 \mid x_\tau]$ une moyenne floue.

<!--en:266be1fa-->
- **Écueil de la distillation en un pas :** régresser directement un élève en 1 pas $\hat{x} = g(c, z)$ vers un enseignant figé à fort bruit $\mathbb{E}[x_0 \mid \hat{x} + \tau\xi]$ ramène l'élève droit sur la moyenne conditionnelle.

<!--en:feb446c3-->
::: {.slide title="Enseignant de débruitage explicite sur les deux bandes"}

<!--en:f3d2431d-->
[Modèle analytique de distillation]{.kicker}

<!--en:e29d8ef3-->
- **Enseignant a posteriori exact :** d'après la formule de Bayes appliquée à $\tilde{x} = x + \tau\xi$, le débruiteur optimal applique $\tanh$ avec une pente $(\tau^2 + 0.05^2)^{-1}$.

<!--en:672be39e-->
- **Contraction vers le couloir vide en $\tau = 2$ :** comme la pente vérifie partout $\le (4.0025)^{-1} \approx 0.25 < 1$, l'équation de point fixe $u = \mathbb{E}_\xi[\tanh(\frac{u + \sqrt{\tau^2 + 0.05^2}\xi}{\tau^2 + 0.05^2})]$ contracte toute valeur latente $z$ vers l'unique point fixe $u^\star = 0$ (le couloir vide).

<!--en:c430154b-->
::: {.slide title="Implémenter la distillation en un pas avec un critique" only="pytorch"}

<!--en:29b545ed-->
[Expérience en code]{.kicker}

<!--en:c3a96431-->
`train_student` entraîne un élève stochastique $g(c, z)$ ($z \sim \mathcal{N}(0, 1)$) à l'aide soit de la perte de régression vers l'enseignant de débruitage figé ($\tau = 2.0$), soit d'un critique antagoniste $D(x, c)$, soit de la somme des deux (`critic + regression`) :

<!--en:b59b0c70-->
::: {.slide title="Implémenter la distillation en un pas avec un critique (suite)" only="pytorch"}

<!--en:29b545ed-2-->
[Expérience en code]{.kicker}

<!--en:d9e5a56b-->
Chaque itération met à jour le critique (s'il est actif), puis déplace l'élève en fonction du critique et de l'estimation figée de l'enseignant :

<!--en:1d14a85a-->
::: {.slide title="Implémenter la distillation en un pas avec un critique" only="jax"}

<!--en:29b545ed-3-->
[Expérience en code]{.kicker}

<!--en:c3a96431-2-->
`train_student` entraîne un élève stochastique $g(c, z)$ ($z \sim \mathcal{N}(0, 1)$) à l'aide soit de la perte de régression vers l'enseignant de débruitage figé ($\tau = 2.0$), soit d'un critique antagoniste $D(x, c)$, soit de la somme des deux (`critic + regression`) :

<!--en:4f28f33a-->
::: {.slide title="Implémenter la distillation en un pas avec un critique (suite)" only="jax"}

<!--en:29b545ed-4-->
[Expérience en code]{.kicker}

<!--en:020c80e4-->
La perte de l'élève ajoute le terme du critique à $\lambda$ fois l'erreur quadratique vis-à-vis de l'estimation figée de l'enseignant :

<!--en:584ea3e5-->
::: {.slide title="Résultats de distillation : le critique restaure les deux bandes"}

<!--en:e0a190f8-->
[Comparaison sur trois graines]{.kicker}

<!--en:843bf78e-->
L'évaluation des trois configurations d'élèves sur $201$ entrées $c$ et $64$ quantiles latents $z$ à travers trois graines aléatoires confirme l'analyse de point fixe :

<!--en:a45a6e16-->
- **1. Régression seule vers l'enseignant :** concentre $100\%$ des sorties dans le couloir vide (à environ une unité de chaque bande), en ignorant $z$.

<!--en:85381cda-->
- **2. Critique seul et Critique + régression :** placent tous deux **$98\text{--}99\%$** des sorties directement sur les deux bandes de données (à quelques centièmes près), en partageant équitablement la masse de probabilité ($\sim 49\% / 49\%$) entre bandes supérieure et inférieure via $z$. La largeur d'une bande étant $\sigma = 0.05$, la force de rappel abrupte du critique ($\sim \delta / 0.05^2 = 400\delta$) domine largement la faible attraction centripète de l'enseignant à fort bruit ($\delta \approx 0.008$).

<!--en:afb0ad76-->
::: {.slide title="Distillation antagoniste de diffusion (ADD & DMD2)"}

<!--en:687b319b-->
[Distillation en un pas de modèles de fondation]{.kicker}

<!--en:931595da-->
- **ADD / SDXL-Turbo (Sauer et al., 2023) :** associe une régression par erreur quadratique vers l'estimation débruitée d'un enseignant de diffusion figé à un discriminateur conditionnel bâti sur les caractéristiques visuelles figées de **DINOv2**.

<!--en:8b8239cf-->
- **DMD et DMD2 (Yin et al., 2024) :** DMD soustrait au score d'un enseignant figé $\nabla_x \log p_\tau$ le score de la distribution générée $\nabla_x \log q_\tau$ pour déplacer les échantillons de l'élève selon $\nabla_x \log(p_\tau/q_\tau)$ (le gradient exact d'un critique optimal en perte logarithmique), tandis que DMD2 ajoute un critique GAN sur images réelles afin d'éviter l'abandon de modes.

<!--en:db65c1d0-->
::: {.slide title="Segmenteurs d'images latentes (VQGAN) et PatchGAN"}

<!--en:8ca7697f-->
[Autoencodeurs pour la diffusion latente]{.kicker}

<!--en:9edad0bb-->
- **Compression spatiale latente 8× :** les modèles de diffusion latente (Stable Diffusion, Flux) compriment des images $H \times W \times 3$ en une grille latente compacte via un autoencodeur (VQGAN ou KL-VAE ; Esser et al., 2021 ; Rombach et al., 2022).

<!--en:c36c9bf1-->
- **Trois pertes complémentaires pour le décodeur :**
  1. **$L_1$/$L_2$ pixel par pixel** ancre les couleurs de basse fréquence et la composition globale.
  2. **Perte perceptuelle LPIPS** aligne les statistiques de caractéristiques intermédiaires de VGG.
  3. **Critique PatchGAN** évalue des patchs locaux $N \times N$ pour imposer des textures haute fréquence nettes.

<!--en:7218a351-->
::: {.slide title="Vocodeurs vocaux (HiFi-GAN) et ambiguïté de phase"}

<!--en:d4eded27-->
[Pourquoi la régression sur forme d'onde s'effondre vers le silence]{.kicker}

<!--en:23e647dd-->
- **Échec de la régression temporelle $L_2$ sur forme d'onde :** un mel-spectrogramme spécifie l'amplitude fréquentielle $\omega$ mais écarte la phase $\vartheta \sim \textrm{Uniform}[-\pi, \pi]$ ($a = \pi$), si bien que la forme d'onde moyenne conditionnelle est **un silence complet** ($\frac{\sin\pi}{\pi} = 0$).

<!--en:27d20fce-->
- **HiFi-GAN (Kong et al., 2020) :** associe une perte $L_1$ sur mel-spectrogramme à des critiques temporels multipériodes et multiéchelles sur la forme d'onde pour imposer une phase cohérente d'une trame à l'autre.

<!--en:ae8c7044-->
::: {.slide title="Synthèse : tous les jeux antagonistes du chapitre §{num:chap_gans}"}

<!--en:cb8a9aab-->
[Comparaison des six formulations]{.kicker}

<!--en:6de1bfa1-->
| Formulation antagoniste | Estimation du critique optimal | Mécanisme d'évaluation | Contrainte / Pénalité du critique | Gradient à supports disjoints (en $D^\star$) |

<!--en:df74f260-->
| **Logistique / $f$-GAN (§{sec_basic_gan}–§{num:sec_gan_objectives})** | $\log(p/q)$ ou $f'(p/q)$ | Classification d'échantillons isolés | Sans contrainte | Sature ($\mathrm{JS} = \log 2$) |

<!--en:d4917dfe-->
| **Charnière (§{sec_gan_objectives})** | $\operatorname{sign}(\log(p/q))$ | Classification à marge | Sans contrainte ou norme spectrale | Sature (linéaire jusqu'à $2/\kappa$ sous $\kappa$-Lip) |

<!--en:0f68cdd7-->
| **MMD (§{sec_gan_objectives})** | $p - q$ lissé par noyau | Différence de moyennes | Boule unité de RKHS (sans réseau critique) | Non nul à l'échelle de largeur de bande $s$ |

<!--en:bab1d83b-->
| **Wasserstein-1 (§{sec_gan_objectives})** | Potentiel de Kantorovich | Différence de moyennes | Boule 1-lipschitzienne (WGAN-GP) | Pente unitaire constante à toute distance |

<!--en:4b844a0e-->
| **RpGAN (§{sec_gan_relativistic})** | $\log(p/q) + c$ | Classement par paires de Bradley–Terry | Sans contrainte | Sature ($d_{\mathrm{Rp}} = \log 2$) |

<!--en:7be209f3-->
| **R3GAN (§{sec_gan_convergence}–§{num:sec_gan_conditional})** | $\log(p/q)$ filtré passe-bas sous l'échelle $2\sqrt{\gamma}$ | Classement par paires de Bradley–Terry | $R_1 + R_2$ centrée en zéro sur $p, q$ | Interpolation lisse via critique amorti |

<!--en:e7534d5d-->
::: {.slide title="Vérification des acquis : flou, distillation et phase"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:2456dca4-->
Vérifier la maîtrise du flou par moyenne conditionnelle et du rôle des pertes antagonistes dans les pipelines génératifs modernes :

<!--en:bb6e08c1-->
1. **Coût en PSNR d'un échantillonnage exact :** d'après l'identité de Blau et Michaeli $\mathbb{E}[\|x - \hat{x}\|^2] = 2\,\mathbb{E}[\|x - \mu(c)\|^2]$ pour un échantillonneur idéal $\hat{x} \sim p(x \mid c)$, combien de décibels de rapport signal sur bruit crête ($\mathrm{PSNR} = 10\log_{10}(x_{\max}^2 / \mathrm{MSE})$) un générateur parfaitement réaliste perd-il par rapport à la moyenne conditionnelle floue $\mu(c)$ ?

<!--en:dcc5edb1-->
2. **Incertitude partielle de phase dans un vocodeur :** dans le modèle sinusoïdal par trame $x_n = \sin(\omega n + \vartheta)$ de phase $\vartheta \sim \textrm{Uniform}[-\pi/2, \pi/2]$, à quelle fraction de l'amplitude réelle une régression temporelle $L_2$ contracte-t-elle le signal ? Quel artefact survient si un vocodeur minimise uniquement l'erreur sur le module de la TFD trame par trame sans critique temporel ?

<!--en:557b98b6-->
**Réponses :**

<!--en:b8ddbd7a-->
1. Doubler l'EQM réduit $\mathrm{PSNR} = 10\log_{10}(x_{\max}^2 / \mathrm{MSE})$ de $10\log_{10}(2) \approx \mathbf{3.01\text{ dB}}$.

<!--en:23bd1023-->
2. Pour $a = \pi / 2$, l'amplitude est multipliée par $\frac{\sin(\pi/2)}{\pi/2} = \mathbf{\frac{2}{\pi} \approx 0.637}$. Minimiser uniquement l'erreur sur le module de la TFD laisse la phase $\vartheta_k$ de chaque trame indépendante, provoquant des **clics de discontinuité de phase** à chaque frontière de trame qu'un discriminateur temporel pénalise immédiatement.

<!--en:ef20a051-->
::: {.slide title="Vérification des acquis : flou, distillation et phase (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:ac121b30-->
3. **Choisir le bon paradigme d'entraînement :** parmi (a) le préentraînement à partir de zéro d'un modèle de fondation texte-vers-image généraliste, (b) la distillation d'un modèle de diffusion à 50 pas en un générateur à 1 pas et (c) l'entraînement du décodeur d'un segmenteur d'images pour la diffusion latente, quelles tâches font aujourd'hui appel à un critique antagoniste ?

<!--en:23db34b8-->
**Réponse :**

<!--en:e49cd810-->
3. **(a)** repose sur la régression multipas par diffusion ou flow matching (pour une couverture complète des modes et un passage à l'échelle stable), tandis que **(b)** la distillation de diffusion en un pas (ADD/DMD2) et **(c)** les décodeurs d'autoencodeurs latents (VQGAN/SD-VAE) associent tous deux des ancrages par régression ou perte perceptuelle à un **critique antagoniste** afin d'éviter le flou de la moyenne conditionnelle.

<!--en:ef74c836-->
::: {.slide title="Résumé : pertes antagonistes au-delà des GAN"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:1c43dba2-->
| Application / Concept | Identité mathématique clé | Pourquoi la régression seule échoue | Rôle du critique antagoniste |

<!--en:116309ae-->
| **Décomposition par la moyenne conditionnelle** | $\mathbb{E}[(x - g(c))^2] = \mathrm{Var}(x \mid c)$ $+ \mathbb{E}[(\mu(c) - g(c))^2]$ | L'unique minimiseur $L_2$ $\mu(c) = \mathbb{E}[x \mid c]$ moyenne les modes distincts | Pénalise les couloirs de faible densité ($D^\star = \log\frac{p}{q} \ll 0$) pour imposer le choix d'un mode |

<!--en:7e9007a9-->
| **Compromis perception-distorsion** | $\mathrm{MSE}(\hat{x} \sim p(\cdot \mid c)) = 2\,\mathrm{MSE}(\mu(c))$ | Optimiser le PSNR ou l'EQM ($-3\text{ dB}$ pour des tirages exacts) favorise les moyennes floues | Échange la distorsion ponctuelle contre le réalisme distributionnel ($q(x \mid c) = p(x \mid c)$) |

<!--en:e4173a6e-->
| **Distillation de diffusion en 1 pas** | $D_\tau^\star(x_\tau) = \mathbb{E}[x_0 \mid x_\tau]$ (moyenne a posteriori de l'enseignant) | À fort bruit, les cibles de l'enseignant contractent l'élève en 1 pas sur la moyenne conditionnelle | ADD et DMD2 allient régression vers l'enseignant ou le score et critique de caractéristiques sur images réelles |

<!--en:7be03784-->
| **Segmenteurs d'images (VQGAN / VAE)** | $\mathcal{L}_{L_1} + \lambda_{\textrm{perc}}\mathcal{L}_{\textrm{LPIPS}}$ $+ \lambda_{\textrm{adv}}\mathcal{L}_{\textrm{PatchGAN}}$ | La compression latente $8\times$ laisse les textures locales fines ambiguës sous $L_1$/LPIPS | Le critique PatchGAN impose des textures haute fréquence nettes sur des patchs locaux |

<!--en:8bc862a1-->
| **Vocodeurs vocaux (HiFi-GAN)** | $\mathbb{E}_\vartheta[\sin(\omega n + \vartheta)] = \frac{\sin a}{a}\sin(\omega n)$ | La phase inconnue ($a = \pi$) annule les prédictions temporelles $L_2$ en un silence ($0$) | Des critiques temporels multipériodes et multiéchelles imposent l'amplitude et la continuité de phase |
