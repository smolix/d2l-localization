<!--en:a7b5ef60-->
# Chemins gaussiens : diffusion et flow matching

<!--en:e59b98e2-->
Comme l'a montré la :numref:`sec_diffusion-denoising`, un niveau de bruit unique $\sigma$ ne peut assurer simultanément le mélange entre modes et la netteté de la génération : lorsque $\sigma$ est petit, les chaînes de Langevin restent piégées dans leur mode initial, tandis que lorsque $\sigma$ est grand, elles passent d'un mode à l'autre mais échantillonnent une densité fortement floutée. Le remède consiste à relier la distribution des données en $t = 0$ à une gaussienne centrée réduite en $t = 1$ le long d'un *chemin gaussien* continu $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$, puis à redescendre d'un bruit fort jusqu'à un bruit nul.

<!--en:43450d3c-->
Les modèles probabilistes de diffusion par débruitage (DDPM) :cite:`ho2020denoising`, les modèles fondés sur le score :cite:`song2019generative,song2021score` et le flow matching :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023` entraînent tous par régression aux moindres carrés un unique réseau conditionné par le temps sur l'ensemble des niveaux $t \in [0, 1]$. Comme chaque cible d'entraînement usuelle (le point propre $\mathbf{x}_0$, le bruit $\boldsymbol\epsilon$, le score $\nabla \log p_t(\mathbf{x}_t)$, la vitesse $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$ et la vitesse angulaire $\mathbf{v} = \alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$) est une fonction affine de $\mathbf{x}_t$ et de la moyenne a posteriori $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$, un réseau entraîné sur l'une quelconque de ces cibles détermine toutes les autres. Dans cette section, nous définissons les chemins gaussiens usuels ainsi que leur horloge commune donnée par le rapport signal sur bruit logarithmique (log-SNR), vérifions l'échantillonnage de Langevin avec recuit sur des scores exacts, établissons le flow matching conditionnel et le dictionnaire de conversion entre cibles, puis confrontons nos réseaux entraînés au plancher de perte exact sur le mélange à trois modes.

<!--en:117b7e12-->
## Chemins allant des données au bruit

<!--en:3c6efd83-->
Pour parcourir continûment tous les niveaux de bruit, il faut d'abord les ordonner les uns à la suite des autres et indexer chacun par un instant.

<!--en:253436b9-->
### Signal, bruit et log-SNR

<!--en:befcb7b0-->
Le point bruité de la section précédente, $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$, devient un chemin dès que $\sigma$ croît avec le temps. Ce chemin maintient les données à leur taille initiale et laisse le bruit croître jusqu'à ce que les données deviennent négligeables. Sa variance croît sans borne, d'où son nom de chemin *à explosion de la variance* (VE). Un réseau opérant sur ce chemin reçoit des entrées dont l'amplitude croît avec le bruit, si bien qu'un même jeu de poids doit traiter des entrées d'ordre unité et, dans le modèle d'images CIFAR-10 de Song et Ermon, des entrées cinquante fois plus grandes. La plupart des modèles réduisent donc l'amplitude des données à mesure que le bruit augmente, maintenant ainsi chaque entrée proche d'une échelle unitaire. Un *chemin gaussien* est un couple de fonctions $\alpha_t$ et $\sigma_t$ définies sur $t \in [0, 1]$ qui forme le point bruité

<!--en:cef8d225-->
à partir de $(\alpha_0, \sigma_0) = (1, 0)$. Contrairement au chemin VE, les deux chemins couramment utilisés aboutissent au bruit pur, $(\alpha_1, \sigma_1) = (0, 1)$, ou s'en approchent étroitement.

<!--en:8c9c9e7e-->
Le chemin *à préservation de la variance* (VP) de DDPM :cite:`ho2020denoising` maintient $\alpha_t^2 + \sigma_t^2 = 1$, de sorte que des données de variance unitaire conservent une variance unitaire. Un taux $\beta(t) = \beta_{\min} + (\beta_{\max} - \beta_{\min})\, t$, croissant linéairement de $\beta_{\min} = 0.1$ à $\beta_{\max} = 20$, règle la vitesse à laquelle il oublie les données. Au cours de chaque intervalle infinitésimal $dt$, le signal perd la fraction $\beta(t)\, dt$ de sa variance, si bien que la fraction survivante est l'exponentielle de l'opposé du taux intégré :

<!--en:ab10fa46-->
Les valeurs $0.1$ et $20$ n'ont rien d'arbitraire. Il s'agit des variances de la première et de la dernière étape de DDPM, $10^{-4}$ et $0.02$, multipliées par ses $1{,}000$ étapes, et la sous-section suivante montre comment ces étapes discrètes deviennent un taux continu. À l'extrémité du chemin, $\bar\alpha_1 = e^{-10.05} \approx 4 \cdot 10^{-5}$, valeur suffisamment proche du bruit pur pour tout usage pratique. Suivi au cours du temps, un point du chemin VP décrit un processus d'Ornstein-Uhlenbeck, c'est-à-dire une marche aléatoire rappelée vers l'origine (:numref:`sec_mdl-ornstein-uhlenbeck`), sur une horloge qui s'accélère : la force de rappel et la variance du bruit sont toutes deux proportionnelles à $\beta(t)$, deux cents fois plus grand à la fin qu'au départ.

<!--en:163cbdaa-->
Le chemin *linéaire* du flow matching et du flot rectifié :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023` trace un segment de droite reliant chaque point propre à son bruit :

<!--en:8c23b723-->
C'est le chemin le plus simple qui aboutisse exactement au bruit pur, chaque exemple parcourant sa droite à vitesse constante. Cette simplicité en a fait le chemin du modèle par défaut de ce chapitre ainsi que de nombreux générateurs d'images depuis 2024 :cite:`Esser.Kulal.Blattmann.ea.2024`.

<!--en:f286d3e4-->
Quand deux chemins, évalués à des instants différents, transmettent-ils exactement la même information à un modèle de débruitage ? Ce qu'un modèle de débruitage peut inférer à partir de $\mathbf{x}_t$ ne dépend que du rapport entre signal et bruit, mesuré par le *log-SNR* $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$. Pour s'en convaincre, multiplions un point bruité par $c = 1/(\alpha_t + \sigma_t)$. La somme des coefficients de $c\alpha_t \mathbf{x}_0 + c\sigma_t \boldsymbol\epsilon$ vaut un : le résultat est donc un point du chemin linéaire, pris à l'instant $\sigma_t/(\alpha_t + \sigma_t)$, présentant le même rapport signal sur bruit. Multiplier par un scalaire connu ne faisant perdre aucune information, le point remis à l'échelle porte exactement la même information que $\mathbf{x}_t$.

<!--en:3f7ff6f1-->
Deux chemins lus à des instants de même $\lambda$ renferment ainsi la même information sur le point propre, et le log-SNR constitue une horloge universelle partagée par tous les chemins. Elle décroît de $+\infty$ sur les données jusqu'à $-\infty$ sur le bruit pur. Le chemin linéaire parcourt tout cet intervalle, tandis que le chemin VP s'arrête vers $\lambda = -10$. Choisir un chemin revient dès lors à choisir la vitesse d'écoulement de cette horloge, ce qui détermine où l'entraînement et l'échantillonnage passent leur temps.

<!--en:ae0b988f-->
`GaussianPath` stocke $\alpha_t$ et $\sigma_t$, calcule le log-SNR et tire $\mathbf{x}_t$. Ses constructeurs définissent le chemin VP, le chemin linéaire ainsi qu'un troisième chemin, le chemin cosinus, que nous rencontrerons plus bas.

<!--en:fb556c3a-->
En $t = 0.5$, le chemin linéaire contient signal et bruit à parts égales, soit $\lambda = 0$. Où en est alors le chemin VP ?

<!--en:8dc7e12e-->
À mi-parcours temporel, le chemin VP n'est déjà presque plus que du bruit, avec $\alpha = 0.28$ et $\lambda \approx -2.5$, et en $t = 0.9$ il ne conserve que deux pour cent du signal contre dix pour cent sur le chemin linéaire. Il franchit $\lambda = 0$ vers $t = 0.26$ et passe ainsi les trois quarts de sa durée là où le bruit domine (:numref:`fig_diffusion-paths`).

<!--en:247b1a8c-->
![Deux chemins gaussiens sur une même horloge. (a) Le coefficient de signal $\alpha_t$ (trait plein) et le coefficient de bruit $\sigma_t$ (pointillés) du chemin à préservation de la variance, pour $\beta(t)$ croissant de $0.1$ à $20$, ainsi que du chemin linéaire. (b) Leur log-SNR $\lambda_t$, tronqué à $[-10, 10]$. Le chemin à préservation de la variance bascule beaucoup plus tôt dans le régime dominé par le bruit.](../img/mdl-diffusion-paths.svg)

<!--en:0828cb12-->
Pour de petites images, ce découpage gaspille des ressources. :citet:`Nichol.Dhariwal.2021` ont observé que sur des images de $32$ et $64$ pixels de côté, le dernier tronçon du calendrier de DDPM apporte peu, car l'image a disparu bien avant $t = 1$. Leur *chemin cosinus* pose $\alpha_t = \cos\frac{\pi t}{2}$, à un léger décalage près au voisinage des données, et $\sigma_t = \sin\frac{\pi t}{2}$. C'est encore un chemin VP, mais son coefficient $\bar\alpha_t$ décroît presque linéairement au milieu du parcours tout en variant lentement aux deux extrémités, de sorte que moins de temps est consacré au régime où l'image s'est déjà évanouie.

<!--en:d3d09605-->
::: {.callout-important title="L'horloge"}

<!--en:3405696a-->
Dans tout cet ouvrage, les données se situent en $t = 0$ et le bruit en $t = 1$, et chaque échantillonneur redescend de $t = 1$ jusqu'à $0$. Les articles de flow matching inversent le sens du temps (:numref:`fig_mdl-dyn-time-conventions`) : remplacez leur $t$ par $1 - t$, lisez leur bruit $\mathbf{x}_0$ comme notre $\boldsymbol\epsilon$ et leurs données $\mathbf{x}_1$ comme notre $\mathbf{x}_0$, et inversez le signe de chaque vitesse.

<!--en:d41b94e3-->
Les articles sur la diffusion notent les mêmes grandeurs selon plusieurs conventions. Le :numref:`tab_diffusion-notation` sert d'aide-mémoire : il récapitule les symboles employés dans la suite du chapitre ainsi que les notations courantes de la littérature. On pourra le sauter en première lecture et s'y reporter lorsqu'une notation d'article prête à confusion.

<!--en:4c3b244e-->
:Notation du chapitre sur la diffusion. Les sections suivantes introduisent quelques symboles supplémentaires au fil des besoins.

<!--en:2b476dec-->
| symbole | signification | notation dans les articles |

<!--en:def4f6de-->
| $t \in [0, 1]$ | temps le long du chemin : données en $0$, bruit en $1$ | données en $t = 1$ en flow matching ; indice d'étape entier dans DDPM |

<!--en:d072ade3-->
| $\mathbf{x}_0$, $\boldsymbol\epsilon$, $\mathbf{x}_t$ | un point propre, un bruit gaussien centré réduit, le point bruité | $\mathbf{x}_1$ pour les données, $\mathbf{x}_0$ pour le bruit en flow matching |

<!--en:088543ae-->
| $\alpha_t$, $\sigma_t$ | coefficients de signal et de bruit du chemin | $\sqrt{\bar\alpha_t}$, $\sqrt{1 - \bar\alpha_t}$ dans DDPM, où $\alpha_t$ désigne $1 - \beta_t$ |

<!--en:18f265d1-->
| $\bar\alpha_t = \alpha_t^2$, $\beta(t)$ | carré du coefficient de signal du chemin VP, son taux | |

<!--en:14ea50d1-->
| $k$, $T$, $\beta_k$ | étape de la chaîne DDPM, nombre d'étapes, variance ajoutée à l'étape $k$ | $t$ au lieu de $k$ |

<!--en:da3d49e5-->
| $\lambda_t$ | log-SNR, $\log(\alpha_t^2 / \sigma_t^2)$ | $-\gamma(t)$ dans VDM |

<!--en:8a878b57-->
| $\sigma$, $\tilde\sigma_i$ | niveau de bruit du chemin VE ; échelon $i$ d'une échelle de bruit | $\sigma_i$ au lieu de $\tilde\sigma_i$ |

<!--en:18056bbe-->
| $p_t$, $\nabla \log p_t$ | densité de $\mathbf{x}_t$, son score | |

<!--en:15afdbac-->
| $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol\epsilon}$ | moyennes a posteriori de $\mathbf{x}_0$ et $\boldsymbol\epsilon$ sachant $\mathbf{x}_t$ ; indicées par $\boldsymbol\theta$, prédictions d'un réseau | $D_{\boldsymbol\theta}$ (modèle de débruitage), $\boldsymbol\epsilon_{\boldsymbol\theta}$ |

<!--en:4b025bf8-->
| $\mathbf{u}_t$, $\mathbf{u}_{\boldsymbol\theta}$ | vitesse marginale du chemin ; réseau qui la prédit | $u_t$, $v_t$ en flow matching, avec le signe opposé |

<!--en:f4675ca1-->
| $\mathbf{v}$ | $\alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$, cible de la prédiction de $\mathbf{v}$ | |

<!--en:37344ce8-->
| $\pi_k$, $\boldsymbol\mu_k$, $s$ | poids, moyennes et écart-type des composantes du mélange (ici $k$ indexe les composantes) | |

<!--en:a14e6867-->
### La chaîne DDPM

<!--en:ffadd2bb-->
Le chemin VP n'est pas né sous la forme d'un chemin continu. :citet:`ho2020denoising` ont défini une chaîne de Markov de $T$ petites étapes dont chacune contracte légèrement le point et lui ajoute un peu de bruit,

<!--en:e0b3ac0d-->
avec des vecteurs gaussiens centrés réduits indépendants $\boldsymbol\epsilon_k$ et des variances par étape $\beta_k \in (0, 1)$. Chaque étape envoie une variance unitaire sur une variance unitaire et, les bruits étant gaussiens et indépendants, la composition de $k$ étapes se ramène à un unique tirage,

<!--en:e5d22fe0-->
où le signal survivant est le produit des facteurs de toutes les étapes écoulées (la :numref:`sec_mdl-ddpm-discretized-sde` détaille la récurrence). Cette formule explicite explique pourquoi l'entraînement ne simule jamais la chaîne pas à pas : n'importe quel $\mathbf{x}_k$ s'obtient en un seul tirage gaussien à partir de $\mathbf{x}_0$.

<!--en:212aee69-->
Plaçons les étapes aux instants $t_k = k/T$ et choisissons $\beta_k = 1 - \bar\alpha_{t_k} / \bar\alpha_{t_{k-1}}$. Le produit se télescope en $\bar\alpha_{t_k}$, si bien que la chaîne n'est autre que le chemin VP lu sur une grille. Sur une grille fine, $\beta_k \approx \beta(t_k)/T$ : les variances par étape et le taux continu représentent donc une seule et même grandeur, rapportée tantôt à une étape et tantôt à l'unité de temps. La :numref:`fig_diffusion-forward-reverse` illustre la chaîne directe ainsi que la chaîne inverse parcourue lors de la génération.

<!--en:be27e92e-->
![Modèle graphique d'un modèle de diffusion. Le processus direct (en haut) est une chaîne de Markov fixée de transitions gaussiennes allant des données $\mathbf{x}_0$ au bruit $\mathbf{x}_T$ ; le processus inverse (en bas) est une chaîne apprise de transitions gaussiennes dont un réseau prédit les moyennes.](../img/mdl-diffusion-forward-reverse.svg)

<!--en:403f6572-->
`grid` énumère $\alpha$ et $\sigma$ en des instants régulièrement espacés allant du bruit vers les données, grille par défaut des échantillonneurs de ce chapitre.

<!--en:b92badcf-->
Quelles variances par étape notre chemin donne-t-il pour $T = 1000$ ? D'après $\beta_k \approx \beta(t_k)/T$, nous attendons environ $10^{-4}$ lors de la première étape et $0.02$ lors de la dernière. La grille énumérant les instants à partir de l'extrémité bruitée, ses premières valeurs correspondent à la dernière étape.

<!--en:ab9e594f-->
Les pas croissent de $1.1 \cdot 10^{-4}$ à $0.0198$, tout près du calendrier linéaire de Ho et al. qui s'étend de $10^{-4}$ à $0.02$. Au bout de mille étapes, un facteur $\sqrt{\bar\alpha_T} \approx 0.007$ des données survit encore.

<!--en:4d881b37-->
### Recuit à travers les niveaux de bruit

<!--en:465970f9-->
Parcourir de nombreux niveaux de bruit accomplit-il ce qu'un niveau unique ne pouvait réaliser ? Les scores du mélange flouté étant connus exactement, nous pouvons tester cette idée avant même d'entraîner le moindre réseau, en redescendant le chemin VE de la section précédente. Nous exécutons la mise à jour de Langevin $\mathbf{x} \leftarrow \mathbf{x} + \tfrac{h}{2}\nabla \log p(\mathbf{x}) + \sqrt{h}\,\boldsymbol\xi$ de la :numref:`sec_diffusion-denoising`, avec un bruit gaussien renouvelé $\boldsymbol\xi$, en descendant une *échelle* de dix niveaux de bruit $\tilde\sigma_i$ régulièrement espacés en échelle logarithmique de $3$ jusqu'à $0.05$. Chaque échelon effectue $100$ pas sur le score exact en repartant du point atteint à l'échelon précédent. Son pas $h_i = 0.1\, \tilde\sigma_i^2$ diminue comme le carré du niveau de bruit, de sorte que l'amplitude du bruit injecté à chaque pas, $\sqrt{h_i} \approx 0.3\, \tilde\sigma_i$, reste une fraction constante du flou courant.

<!--en:0ba4115e-->
L'expérience témoin dépense le même budget de $1{,}000$ pas intégralement au niveau le plus fin, avec le pas $h = 0.05$ de la section précédente. Ce pas est deux cents fois plus grand que celui de l'échelle au même niveau, offrant ainsi au témoin toutes les chances de franchir une vallée. Tous deux partent des mêmes $2{,}000$ points tirés selon $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$. Si l'intuition est juste, l'échelle doit aboutir près des poids $0.5$, $0.3$ et $0.2$, et le témoin près d'un tiers sur chaque mode.

<!--en:01b045a9-->
L'échelle atterrit à environ $0.03$ des vrais poids, avec un à deux pour cent de points aberrants éloignés de tous les modes, contre environ un pour cent dans les données elles-mêmes. Le témoin reproduit la bonne dispersion autour de chaque mode mais conserve les proportions de ses points de départ, environ un tiers chacun. Les proportions globales se décident aux niveaux grossiers, là où la densité lissée ne comporte plus de vallées ; les niveaux fins se contentent d'affiner chaque mode. Un modèle de diffusion répartit le travail de la même façon le long de son chemin. Aucun réseau n'ayant pris part à ce test, l'expérience valide le principe à lui seul : tout défaut qui surviendra par la suite sera imputable au réseau.

<!--en:ecf581e1-->
Cette *dynamique de Langevin avec recuit* constituait l'échantillonneur du premier générateur de cette famille, le réseau de score conditionné par le bruit proposé par :citet:`song2019generative`. Un unique réseau reçoit le niveau de bruit en entrée et s'entraîne par score matching par débruitage à chaque échelon de l'échelle, avec le poids $\tilde\sigma_i^2$ (:numref:`sec_mdl-score-based-generative-modeling`). Ses niveaux, tailles de pas et nombres d'itérations étaient réglés manuellement, opération délicate en grande dimension (exercice :exref:`ex_gaussian-paths-ladder-spacing`). Un chemin continu remplace ces dix échelons par un continuum que le réseau doit apprendre tout entier.

<!--en:11f4f331-->
## Régression sur le champ marginal

<!--en:ff244abe-->
Un unique réseau doit opérer en tout point du chemin. Déterminons d'abord ce qu'il doit y apprendre, puis trouvons une régression capable de le lui enseigner sans connaître la réponse exacte.

<!--en:784ef711-->
### Cibles conditionnelles et champs marginaux

<!--en:846890c0-->
Le réseau de la section précédente apprenait, à un niveau de bruit fixé, le score et par là même, via la formule de Tweedie, la moyenne a posteriori du point propre, $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$. À chaque instant, cet unique objet fournit le score et indique à un point bruité dans quelle direction se déplacer. Il dépend toutefois de la distribution complète des données et demeure inconnu. Conditionnons en outre par rapport au point propre, et le problème devient trivial : sachant $\mathbf{x}_0$, la meilleure estimation de $\mathbf{x}_0$ n'est autre que $\mathbf{x}_0$ lui-même.

<!--en:700fa94a-->
Un échantillonneur devant savoir dans quelle direction déplacer un point bruité, demandons directement cette grandeur au réseau. Un point propre donné et un tirage de bruit donné se déplacent avec la *vitesse conditionnelle* $\dot{\mathbf{x}}_t = \dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$, réduite sur le chemin linéaire au vecteur constant $\boldsymbol\epsilon - \mathbf{x}_0$. De nombreux couples passent par un même point $\mathbf{x}$ à l'instant $t$, chacun poursuivant sa propre direction, et le nuage dans son ensemble s'y déplace avec leur vitesse moyenne,

<!--en:8ea71d08-->
appelée *vitesse marginale*. Là où un seul point propre a pu engendrer $\mathbf{x}$, elle coïncide avec la vitesse associée à ce point ; là où plusieurs l'ont pu, elle en est la moyenne pondérée par la vraisemblance a posteriori de chacun.

<!--en:c50f192d-->
Pour le mélange, ce champ se calcule exactement. Sachant le mode, $\mathbf{x}_0$ et $\boldsymbol\epsilon$ sont conjointement gaussiens avec $\mathbf{x}_t$, de sorte que leurs moyennes conditionnelles dépendent linéairement de $\mathbf{x}_t$, et `velocity` en prend la moyenne sur les modes pondérée par leurs probabilités a posteriori.

<!--en:c7c18f28-->
Pour des données réelles, nous ne pouvons pas calculer ce champ analytiquement, mais nous pouvons l'apprendre. Les moindres carrés restituant l'espérance conditionnelle, on apprend une espérance conditionnelle en effectuant la régression sur la quantité placée sous l'espérance. C'est ainsi que le score matching par débruitage a retrouvé le score. Appliquée à la vitesse, cette régression définit la perte de *flow matching conditionnel*, qui ne diffère de la régression sur le champ marginal inconnu que par une constante $C$ indépendante du réseau :

<!--en:83f84269-->
Les deux membres possédant le même minimiseur, un réseau entraîné sur les vitesses individuelles par exemple apprend la vitesse marginale (la :numref:`sec_mdl-flow-matching` en donne la démonstration). Nous n'avons jamais besoin de connaître $\mathbf{u}_t$ pour l'apprendre, pas plus que le modèle de débruitage n'avait besoin du score. La :numref:`fig_diffusion-blueprint` illustre ces deux points de vue sur le mélange. À $\mathbf{x}_t = \mathbf{x}$ fixé, la vitesse conditionnelle $\boldsymbol\epsilon - \mathbf{x}_0$ du chemin linéaire vaut $(\mathbf{x} - \mathbf{x}_0)/t$, et la figure représente son opposé, c'est-à-dire la direction suivie par un échantillonneur.

<!--en:42e2bbc2-->
![Points de vue conditionnel et marginal du chemin linéaire sur le mélange, calculés exactement. (a) Chemin conditionnel d'un point propre $\mathbf{x}_0$ issu du mode principal : cercles de rayon $2\sigma_t$ autour de $\alpha_t\mathbf{x}_0$ en cinq instants allant de $0$ à $1$. (b) Chemin marginal : lignes de niveau de $p_t$ aux mêmes instants. (c) Champ conditionnel $-(\mathbf{x} - \mathbf{x}_0)/t$ en $t = 0.5$, pointant vers cet unique point. (d) Champ marginal $-\mathbf{u}_{0.5}(\mathbf{x})$, moyenne a posteriori des champs conditionnels.](../img/mdl-diffusion-blueprint.svg)

<!--en:9dfdc739-->
`target` calcule la cible par exemple sur n'importe quel chemin, et l'entraînement ci-dessous lui demande la vitesse. `rates` lui fournit $\dot\alpha_t$ et $\dot\sigma_t$ par différenciation automatique en mode direct, évitant d'écrire à la main les dérivées de chaque chemin. Les autres types de cibles, ainsi que `x0_eps`, qui reconvertit une prédiction quelconque en $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$, seront abordés à la sous-section suivante.

<!--en:66bb77c0-->
Toute la méthode tient désormais en une cellule. Chaque itération tire $512$ nouveaux points du mélange, accompagnés chacun d'un instant et d'un bruit, puis entraîne par régression `TimeMLP` – le petit réseau de la section précédente recevant le point et les caractéristiques sinusoïdales du temps – sur la vitesse conditionnelle du chemin linéaire. L'entraînement exécute $40{,}000$ pas d'Adam avec un taux d'apprentissage à décroissance cosinus et maintient une moyenne mobile des poids de demi-vie égale à $700$ pas. Ces poids moyennés lissent les fluctuations des dernières itérations ; ce sont eux que nous évaluons ci-dessous. Chaque lot étant fraîchement tiré, il n'existe aucun jeu d'entraînement fini à mémoriser, contrairement aux $2{,}000$ points fixés de la section précédente (l'exercice :exref:`ex_gaussian-paths-memorization` examine ce qui se produit en présence d'un jeu fini). Chaque réseau s'entraîne en une à deux minutes sur un GPU.

<!--en:7f25a388-->
Chaque point de la courbe moyenne $400$ pas. La perte se stabilise au voisinage de $5$ en quelques milliers d'itérations, bien au-dessus de zéro. Le réseau est-il bloqué ? Nous allons voir qu'aucun réseau ne peut faire sensiblement mieux.

<!--en:af092958-->
### Cibles équivalentes

<!--en:787aa193-->
Le réseau de DDPM prédit le bruit, tandis que d'autres prédisent le point propre. Ce choix modifie-t-il ce qu'apprend le réseau ? À $\mathbf{x}_t$ fixé, il ne s'agit pas de grandeurs indépendantes. En prenant l'espérance conditionnelle a posteriori des deux membres de l':eqref:`eq_diffusion-gaussian-path`, on obtient $\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0 + \sigma_t \hat{\boldsymbol\epsilon}$ avec $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$, si bien que l'un détermine immédiatement l'autre.

<!--en:174daa88-->
Le score offre un troisième visage de ce même objet. La formule de Tweedie vue à la section précédente stipule que $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla \log p_\sigma(\tilde{\mathbf{x}})$ pour $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$. Appliquons-la en faisant jouer à $\alpha_t \mathbf{x}_0$ le rôle du point propre et à $\sigma_t$ celui du niveau de bruit : il vient $\alpha_t \hat{\mathbf{x}}_0 = \mathbf{x}_t + \sigma_t^2 \nabla \log p_t(\mathbf{x}_t)$, d'où l'expression du score

<!--en:a1bb298f-->
Le score pointe de $\mathbf{x}_t$ vers la moyenne a posteriori mise à l'échelle, et s'obtient en divisant la prédiction du bruit par $-\sigma_t$.

<!--en:bc3c1057-->
La vitesse marginale de l':eqref:`eq_diffusion-marginal-velocity` vaut $\dot\alpha_t \hat{\mathbf{x}}_0 + \dot\sigma_t \hat{\boldsymbol\epsilon}$, et l'élimination de $\hat{\mathbf{x}}_0$ entre cette relation et le score fournit l'identité score-vitesse

<!--en:dfb44afe-->
Sur le chemin linéaire, où $\dot\alpha_t = -1$ et $\dot\sigma_t = 1$, elle s'écrit

<!--en:ccc4dfbd-->
La vitesse est la somme d'un multiple connu du point et d'un multiple connu du score, tous deux fixés par le chemin : un modèle de vitesse n'est autre qu'un modèle de score déguisé.

<!--en:0d89d092-->
Nombre de modèles d'images recourent à une cinquième cible, la *prédiction de $\mathbf{v}$* :cite:`Salimans.Ho.2022`, définie par $\mathbf{v} = \alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$. Sur un chemin VP, on peut poser $\alpha_t = \cos\phi_t$ et $\sigma_t = \sin\phi_t$, auquel cas $\mathbf{v} = d\mathbf{x}_t/d\phi_t$ représente la vitesse par unité d'angle plutôt que par unité de temps. Sur le chemin cosinus sans son léger décalage, $\phi_t = \pi t/2$, et $\mathbf{v}$ vaut $2/\pi$ fois la vitesse temporelle (exercice :exref:`ex_gaussian-paths-v-to-velocity`). Salimans et Ho l'ont introduite pour les échantillonneurs à très faible nombre d'étapes, qui interrogent surtout le réseau à bas rapport signal sur bruit : dans ce régime, une prédiction du bruit ne restitue le point propre qu'après division par un petit $\alpha_t$, tandis que $\mathbf{v}$ le fournit sans la moindre division.

<!--en:dabe2726-->
Les cinq cibles sont toutes des fonctions affines de $\mathbf{x}_t$ et d'une unique moyenne a posteriori, à coefficients ne dépendant que du chemin et de l'instant. Nous appelons *oracle* cette moyenne a posteriori exacte – le prédicteur qu'apprendrait un réseau parfait quelle que soit sa cible – et *dictionnaire* l'ensemble des formules de conversion entre cibles. Le :numref:`tab_mdl-score-noise-velocity` dresse ce dictionnaire au complet. `target` le lit dans un sens, de $(\mathbf{x}_0, \boldsymbol\epsilon)$ vers une cible de type quelconque, tandis que `x0_eps`, définie juste au-dessus, le lit en sens inverse, d'une prédiction quelconque vers $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$. Un réseau entraîné sur une cible détermine donc toutes les autres, tout comme le fait un réseau entraîné sur un autre chemin dès lors qu'on l'interroge à l'instant de même log-SNR.

<!--en:43947d35-->
Observons ce dictionnaire à l'œuvre en un point précis. Pour le mélange, `oracle` renvoie les valeurs exactes de $\hat{\mathbf{x}}_0$ et $\hat{\boldsymbol\epsilon}$, ce qui permet à n'importe quelle perte ou échantillonneur de l'utiliser à la place d'un réseau. Au point $(0.5, -0.5)$ du chemin VP en $t = 0.5$, où $\alpha = 0.28$ et $\sigma = 0.96$, nous affichons chacune des cinq cibles. La dernière ligne remet le point à l'échelle par le facteur $1/(\alpha + \sigma)$ afin de le projeter sur le chemin linéaire au même log-SNR, en $t = 0.773$, puis y évalue le champ exact `velocity` – une tout autre formule appliquée en un autre point. Elle doit renvoyer $\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$, valeur que les deux premières lignes permettent de calculer à l'avance.

<!--en:7d695d89-->
Le point propre est prédit en $(0.29, -0.98)$, à l'intérieur du triangle formé par les trois moyennes $(-2.5, -1.5)$, $(2.5, -1.5)$ et $(0, 2.5)$ et loin de chacune d'elles, car pour $\alpha = 0.28$ la distribution a posteriori reste répartie sur les trois modes. Le score s'obtient en divisant la prédiction du bruit par $-0.96$, et le champ du chemin linéaire renvoie bien $(0.15, 0.75) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$. Cinq cibles sur deux chemins découlent d'une seule et même moyenne a posteriori.

<!--en:3f0cfe1d-->
Quelle cible convient-il alors d'entraîner ? Pour un réseau atteignant l'oracle, ce choix serait indifférent. Un réseau réel ne l'atteint pas, et deux considérations pratiques tranchent. Premièrement, un prédicteur de bruit ne renseigne plus du tout sur le point propre au niveau de bruit pur, où $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ divise par zéro ; sa place est donc sur un chemin dont $\alpha_t$ demeure strictement positif, tel que VP. Deuxièmement, les cibles pondèrent différemment les instants. Sur le chemin linéaire, la perte sur la vitesse équivaut à la perte sur le bruit pondérée par $1/(1 - t)^2$ et à la perte sur le point propre pondérée par $1/t^2$ (exercice :exref:`ex_gaussian-paths-prediction-targets`), de sorte que des erreurs quadratiques égales sur la vitesse imposent de faibles erreurs sur le bruit près de l'extrémité bruitée et de faibles erreurs sur le point propre près des données. En pratique, trois combinaisons dominent : la vitesse sur le chemin linéaire, $\mathbf{v}$ sur un chemin cosinus et le bruit sur un chemin VP. Aucune des trois n'est erronée, et le dictionnaire assure la conversion de l'une à l'autre.

<!--en:364e2a34-->
La *perte simple* de DDPM :cite:`ho2020denoising` effectue la régression sur le bruit,

<!--en:e3539b04-->
Le score conditionnel par exemple, associé à la densité gaussienne $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$ de $\mathbf{x}_t$ sachant $\mathbf{x}_0$, vaut $-\boldsymbol\epsilon/\sigma_t$ : la perte simple correspond donc au score matching par débruitage à chaque niveau, pondéré par $\sigma_t^2$ (:numref:`sec_mdl-ddpm-discretized-sde`). Ho et al. l'ont établie à partir d'une borne variationnelle sur la vraisemblance avant d'abandonner les poids de la borne sur $t$, constatant que les échantillons générés étaient visuellement meilleurs sans eux. Notre second modèle adopte le choix de DDPM – la cible de bruit sur le chemin VP – sans rien changer d'autre.

<!--en:8b6bf4ab-->
Si les deux réseaux se sont correctement entraînés, le dictionnaire affirme qu'ils renferment la même moyenne a posteriori malgré la différence de leurs chemins et de leurs cibles. Le plancher de perte nous permet de le vérifier.

<!--en:576df726-->
### Le plancher de perte

<!--en:43d1e1e1-->
Pourquoi la perte sur la vitesse s'est-elle stabilisée près de $5$ ? Toute cible renferme la réalisation particulière du bruit propre à son exemple, qu'aucun réseau ne peut deviner à partir du seul $\mathbf{x}_t$. Même l'oracle conserve comme erreur résiduelle la variance conditionnelle de la cible, moyennée le long du chemin. Ce *plancher de perte*, déjà rencontré à la section précédente pour un niveau de bruit unique, n'est autre que la constante $C$ de l':eqref:`eq_diffusion-cfm-loss`. Une fois $\mathbf{x}_t$ fixé, le bruit s'écrit $(\mathbf{x}_t - \alpha_t \mathbf{x}_0)/\sigma_t$, de sorte que toute cible est de la forme $c_t \mathbf{x}_0$ plus une fonction de $\mathbf{x}_t$, et son plancher à l'instant $t$ vaut

<!--en:d848d5fb-->
Le point propre correspond à $c_t = 1$, le bruit à $c_t = -\alpha_t/\sigma_t$ et la vitesse du chemin linéaire à $c_t = -1/t$. Les cibles ne se distinguent que par le facteur d'amplification qu'elles appliquent à une même variance a posteriori.

<!--en:7112c213-->
Au voisinage des données, nous pouvons prédire analytiquement cette valeur. En $t = 0.1$, les modes restent très éloignés à l'échelle du bruit, si bien que la distribution a posteriori se comporte comme celle d'un mode gaussien isolé, de variance $s^2 \sigma_t^2 / (\alpha_t^2 s^2 + \sigma_t^2)$ par coordonnée. Multipliée par $c_t^2$ et sommée sur les deux coordonnées, cette expression donne le plancher de bruit $2\alpha_t^2 s^2/(\alpha_t^2 s^2 + \sigma_t^2)$ ainsi que le plancher de vitesse $2 s^2/(\alpha_t^2 s^2 + \sigma_t^2)$ sur le chemin linéaire où $\sigma_t = t$. Pour $s = 0.5$, le chemin VP ($\alpha = 0.95$, $\sigma = 0.32$) présente un plancher de bruit d'environ $1.37$, et le chemin linéaire ($\alpha = 0.9$, $\sigma = 0.1$) un plancher de vitesse de $2.35$.

<!--en:e2a625ea-->
La cellule estime chaque plancher sur un million de tirages, en trois instants précis ainsi qu'en moyenne sur $t$, accompagné de son erreur type. La perte de tout réseau se décompose exactement en la somme du plancher et de l'écart quadratique moyen entre sa prédiction et celle de l'oracle, car l'erreur résiduelle de l'oracle est non corrélée avec toute fonction de $\mathbf{x}_t$. La cellule mesure donc directement l'excédent du réseau moyenné au-dessus du plancher par cette distance à l'oracle (colonne `excess`), en affichant juste à côté la perte d'entraînement moyennée sur les $1{,}000$ derniers pas (colonne `train loss`). La dernière ligne interroge le réseau de vitesse comme un prédicteur de bruit sur le chemin VP : `eps_from_velocity` projette chaque point sur le chemin linéaire au même log-SNR, y sollicite le réseau de vitesse, puis convertit sa réponse en $\hat{\boldsymbol\epsilon}$ à l'aide de `x0_eps`.

<!--en:7f80245f-->
Les planchers mesurés en $t = 0.1$ concordent avec notre estimation analytique unimodale à $0.01$ près. Le long du chemin, les deux planchers évoluent en sens opposés : le plancher de bruit est maximal près de $t = 0$ (où un faible bruit est indiscernable de la variance intra-mode) et descend jusqu'à $0.002$ en $t = 0.9$, tandis que le plancher de vitesse grimpe jusqu'à $\approx 9$ en $t = 0.9$ avant de rejoindre $\operatorname{tr}\textrm{Cov}[\mathbf{x}_0]$ en $t = 1$ (exercice :exref:`ex_gaussian-paths-loss-floor`). En moyenne sur $t \sim U(0, 1)$, les deux planchers diffèrent d'un ordre de grandeur ($0.54$ pour le bruit contre $4.9$ pour la vitesse) sous l'effet conjugué du facteur d'échelle $c_t^2$ de la cible et des horloges distinctes des deux chemins.

<!--en:da58ebf7-->
Les deux réseaux entraînés atteignent leur plancher théorique : l'erreur quadratique moyenne par rapport à l'oracle exact (`excess`) n'est que de $0.0002$ pour le réseau de bruit et de $0.001$ pour le réseau de vitesse, valeurs nettement inférieures à l'erreur type de Monte-Carlo affectant l'estimation du plancher lui-même. De surcroît, lorsque le réseau de vitesse du chemin linéaire est interrogé comme prédicteur de bruit sur le chemin VP via `eps_from_velocity`, il obtient exactement la même perte ($0.540$) et le même excédent ($0.0002$) que le réseau entraîné directement sur la cible de bruit VP. Les deux réseaux ont appris la même moyenne a posteriori sous-jacente. (Une cible de score brute $-\boldsymbol\epsilon/\sigma_t$ divise le plancher de bruit par $\sigma_t^2$ et diverge lorsque $t \to 0$, raison pour laquelle les réseaux de score pondèrent l'objectif DSM par $\sigma_t^2$, ce qui le ramène à la prédiction du bruit.) Transformer ces champs appris en échantillons fait l'objet de la :numref:`sec_diffusion-integration`.

<!--en:30ac03ff-->
## Résumé

<!--en:759327f9-->
Un chemin gaussien $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ interpole entre les données propres en $t = 0$ et un bruit gaussien en $t = 1$, et tous ces chemins partagent une horloge canonique définie par le rapport signal sur bruit logarithmique $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$. Le recuit à travers les niveaux de bruit résout le dilemme d'un niveau unique, car les forts niveaux de bruit fixent les poids globaux des modes à travers les vallées lissées tandis que les faibles niveaux de bruit affinent localement chaque mode. Effectuer la régression sur les cibles conditionnelles par exemple ($\mathbf{x}_0$, $\boldsymbol\epsilon$, $-\boldsymbol\epsilon/\sigma_t$, $\mathbf{v}$ ou $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$) entraîne un réseau à prédire l'espérance conditionnelle correspondante sachant $\mathbf{x}_t$ ; ces cinq cibles étant des fonctions affines de $\mathbf{x}_t$ et de $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$, un unique prédicteur entraîné les détermine toutes les cinq sur n'importe quel chemin gaussien. Enfin, tout objectif de régression par exemple présente un plancher de perte strictement positif $c_t^2\, \mathbb{E}\operatorname{tr}\textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]$ issu de la réalisation non observée du bruit, de sorte que l'exactitude d'un prédicteur se mesure par son excédent de perte au-dessus de ce plancher plutôt que par la valeur brute de sa perte d'entraînement.

<!--en:2294243a-->
## Exercices

<!--en:30930e21-->
1. **De $\mathbf{v}$ à la vitesse.** Au point $\mathbf{x} = (0.5, -0.5)$ du chemin VP en $t = 0.5$, où $\alpha_t = 0.28$ et $\sigma_t = 0.96$, le texte a affiché la prédiction exacte $\hat{\mathbf{v}} = (-0.15, 0.88)$.
    1. Sur un chemin VP, $\alpha_t^2 + \sigma_t^2 = 1$. Montrez que $\hat{\mathbf{x}}_0 = \alpha_t \mathbf{x} - \sigma_t \hat{\mathbf{v}}$ et $\hat{\boldsymbol\epsilon} = \sigma_t \mathbf{x} + \alpha_t \hat{\mathbf{v}}$, puis retrouvez à la main les valeurs affichées de $\hat{\mathbf{x}}_0$ et $\hat{\boldsymbol\epsilon}$. L'arrondi des entrées à deux décimales introduit un écart d'environ $0.01$.
    1. Écrivez $\alpha_t = \cos\phi_t$ et $\sigma_t = \sin\phi_t$. Montrez que la vitesse vaut $\mathbf{u}_t = \dot\phi_t\, \mathbf{v}$, de sorte que $\mathbf{v}$ représente la vitesse par unité d'angle, et déduisez-en le facteur $2/\pi$ propre au chemin cosinus.
    1. Pour le chemin VP étudié dans cette section, montrez que $\dot\phi_t = \beta(t)\, \alpha_t / (2 \sigma_t)$. Évaluez cette quantité en $t = 0.5$ et retrouvez la vitesse affichée $(-0.22, 1.29)$ à partir de $\hat{\mathbf{v}}$, à la précision de l'arrondi de la première question près.
   :exlabel:`ex_gaussian-paths-v-to-velocity`

<!--en:78362d2f-->
1. **Cibles de vitesse, de bruit et de point propre.** Sur le chemin linéaire, prenez l'espérance a posteriori de $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$.
    1. Montrez que la vitesse marginale est égale à la fois à $(\mathbf{x} - \hat{\mathbf{x}}_0)/t$ et à $(\hat{\boldsymbol\epsilon} - \mathbf{x})/(1 - t)$.
    1. D'après la première question, une erreur commise sur $\hat{\mathbf{x}}_0$ se répercute sur la vitesse divisée par $t$, et une erreur commise sur $\hat{\boldsymbol\epsilon}$ divisée par $1 - t$. Près de quelle extrémité du chemin chacune de ces prédictions constitue-t-elle une mauvaise source pour estimer la vitesse, et comment cela explique-t-il qu'un modèle de bruit ne soit jamais interrogé en $\alpha = 0$ ? (L'exercice :exref:`ex_mdl-flow-matching-transport-target-conditioning` de la :numref:`sec_mdl-flow-matching-transport` étudie la propagation des erreurs entre toutes les cibles sur le chemin cosinus.)
    1. Montrez que la perte sur la vitesse associée à $\mathbf{u}_{\boldsymbol\theta} = (\mathbf{x} - \hat{\mathbf{x}}_{0,\boldsymbol\theta})/t$ équivaut à la perte sur le point propre $\mathbb{E}\|\hat{\mathbf{x}}_{0,\boldsymbol\theta} - \mathbf{x}_0\|^2$ pondérée par $1/t^2$, et que la perte sur la vitesse associée à $\mathbf{u}_{\boldsymbol\theta} = (\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \mathbf{x})/(1 - t)$ équivaut à la perte sur le bruit pondérée par $1/(1 - t)^2$. Quels instants le flow matching privilégie-t-il par rapport à chacune de ces deux pertes non pondérées ?
   :exlabel:`ex_gaussian-paths-prediction-targets`

<!--en:ee1080ed-->
1. [code] **Le plancher de perte.** Utilisez `oracle` et `floor_and_excess`.
    1. Tracez le plancher de la cible de vitesse sur le chemin linéaire et celui de la cible de bruit sur le chemin VP en fonction de $t$ sur une grille de $(0, 1)$. Où chacun atteint-il son maximum ? La perte d'entraînement affichée est une moyenne sur $1{,}000$ mini-lots de $512$ points ; estimez son erreur type à partir de `losses_v`, et comparez-la à l'écart entre la perte d'entraînement affichée et le plancher.
    1. Soit $\boldsymbol\Sigma$ la matrice de covariance du mélange, de valeurs propres $\kappa_1, \kappa_2$. Pour des données gaussiennes possédant cette même covariance, montrez que le plancher de vitesse sur le chemin linéaire à l'instant $t$ vaut $\sum_i \kappa_i / \big((1 - t)^2 \kappa_i + t^2\big)$. Ajoutez cette courbe au graphique et expliquez pourquoi elle ne peut se situer en dessous du plancher du mélange. Pourquoi les deux planchers coïncident-ils aux deux extrémités du chemin ?
    1. La cible de score $-\boldsymbol\epsilon/\sigma_t$ admet pour plancher celui de la cible de bruit divisé par $\sigma_t^2$. Évaluez-le sur le chemin VP en $t = 0.01$, $0.1$ et $0.5$, et expliquez pourquoi aucun réseau n'est entraîné directement sur cette cible avec $t$ uniforme sur $(0, 1)$.
    1. La perte d'entraînement du modèle de bruit vaut environ un dixième de celle du modèle de vitesse. Est-il pour autant meilleur ? Aux instants VP $t \in \{0.1, 0.5, 0.9\}$, mesurez l'erreur de chaque réseau par rapport à l'oracle dans une unité commune, $\mathbb{E}\|\hat{\mathbf{x}}_0 - \hat{\mathbf{x}}_0^\star\|^2$, où $\hat{\mathbf{x}}_0^\star$ provient de `oracle`. Convertissez `ema_eps` à l'aide de `vp.x0_eps`, et `ema_v` à l'aide de `eps_from_velocity` suivi de $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$. Utilisez les facteurs $c_t$ introduits dans le texte pour expliquer pourquoi les pertes brutes diffèrent autant. Quelle comparaison permet réellement de départager les deux modèles : les pertes brutes, leurs excédents au-dessus des planchers, ou les erreurs exprimées dans une unité commune ?

    *La question (d) est adaptée du cours CMU 10-799, [Homework 2](https://kellyyutonghe.github.io/10799S26/assets/pdf/hw2.pdf) (printemps 2026), question 3(a).*
   :exlabel:`ex_gaussian-paths-loss-floor`

<!--en:c888bbb3-->
1. **Espacement de l'échelle de bruit en grande dimension.** ● Supposons que les données se réduisent à un unique point placé à l'origine de $\mathbb{R}^d$, de sorte que $p_{\tilde\sigma} = \mathcal{N}(\mathbf{0}, \tilde\sigma^2 \mathbf{I})$, et considérons une échelle géométrique de raison $q = \tilde\sigma_{i-1}/\tilde\sigma_i > 1$.
    1. Montrez que $r = \|\mathbf{x}\|$ pour $\mathbf{x} \sim p_{\tilde\sigma}$ vérifie $\mathbb{E}[r^2] = d\tilde\sigma^2$ et $\textrm{Var}[r^2] = 2d\tilde\sigma^4$, et déduisez-en que $r$ suit approximativement la loi $\mathcal{N}(\tilde\sigma\sqrt d, \tilde\sigma^2/2)$ lorsque $d$ est grand.
    1. Une chaîne quittant l'échelon $i - 1$ avec un échantillon issu de $p_{\tilde\sigma_{i-1}}$ aborde l'échelon $i$ à un rayon appartenant, avec grande probabilité, à l'intervalle $\tilde\sigma_{i-1}(\sqrt d \pm 3/\sqrt 2)$. Montrez que $p_{\tilde\sigma_i}$ attribue à cet intervalle la masse $\Phi\big(\sqrt{2d}(q - 1) + 3q\big) - \Phi\big(\sqrt{2d}(q - 1) - 3q\big)$, où $\Phi$ désigne la fonction de répartition de la loi normale centrée réduite. Pourquoi une masse proche de zéro signifie-t-elle que la chaîne entame l'échelon dans une région où le réseau n'a pratiquement vu aucune entrée d'entraînement ?
    1. :citet:`Song.Ermon.2020` choisissent $q$ de façon que cette masse vaille environ un demi. Déterminez $q$ pour $d = 3072$, la dimension des images de CIFAR-10, et comptez le nombre d'échelons nécessaires de $\tilde\sigma = 50$ jusqu'à $0.01$. Comparez avec les $232$ échelons utilisés par leur modèle sur CIFAR-10.
    1. L'échelon supérieur doit également être assez grossier pour fusionner les modes. Deux composantes gaussiennes équipondérées centrées en $\pm\mu$ et de variance $v$ ne forment plus qu'un seul mode si et seulement si $\mu^2 \le v$ (exercice :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` de la :numref:`sec_mdl-fokker-planck-probability-flow`). Appliquez ce critère aux deux modes inférieurs du mélange afin d'estimer le niveau de bruit auquel ils fusionnent, et comparez-le au niveau supérieur de l'échelle fixé à $3$.
   :exlabel:`ex_gaussian-paths-ladder-spacing`

<!--en:827c8cfd-->
5. [code] **L'optimum exact mémorise.** Un jeu d'entraînement fini constitue lui-même une distribution de probabilité – un mélange uniforme de masses ponctuelles – dont le champ de vitesse exact est connu. :citet:`Bertrand.Gagneux.Massias.ea.2025` partent du constat qu'intégrer ce champ exact depuis le bruit reproduit à l'identique les points d'entraînement, et cherchent à comprendre pourquoi les réseaux entraînés généralisent au lieu de mémoriser.
    1. Tirez $64$ points du mélange et entraînez `TimeMLP(256, 3)` avec `regression_loss(linear, 'velocity')` sur des lots tirés exclusivement parmi ces points.
    1. `d2l.GaussianMixture(points.tolist(), [1/64] * 64, 0.0)` représente la distribution empirique (passez également l'argument `device`), et sa méthode `velocity` fournit le champ exact pour $t > 0$. Intégrez ce champ exact ainsi que le réseau entraîné à partir des mêmes $2{,}000$ départs gaussiens centrés réduits, à l'aide de $100$ pas rectilignes $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/100$ en $t = 1, 0.99, \ldots, 0.01$. Pour les deux ensembles d'échantillons obtenus, tracez l'histogramme de la distance au point d'entraînement le plus proche.
    1. Lequel des deux champs reproduit le jeu d'entraînement, et lequel génère de nouveaux points ? Bertrand et al. soutiennent que ce n'est pas le bruit présent dans les cibles de régression qui fait généraliser le réseau. Répétez les deux premières questions avec $1{,}024$ points d'entraînement et décrivez l'évolution des deux histogrammes.
   :exlabel:`ex_gaussian-paths-memorization`

<!--en:fca5f435-->
5. [code] **L'optimum exact mémorise.** Un jeu d'entraînement fini constitue lui-même une distribution de probabilité – un mélange uniforme de masses ponctuelles – dont le champ de vitesse exact est connu. :citet:`Bertrand.Gagneux.Massias.ea.2025` partent du constat qu'intégrer ce champ exact depuis le bruit reproduit à l'identique les points d'entraînement, et cherchent à comprendre pourquoi les réseaux entraînés généralisent au lieu de mémoriser.
    1. Tirez $64$ points du mélange et entraînez `TimeMLP(256, 3)` avec `regression_loss(linear, 'velocity')` sur des lots tirés exclusivement parmi ces points.
    1. `d2l.GaussianMixture(points.tolist(), [1/64] * 64, 0.0)` représente la distribution empirique, et sa méthode `velocity` fournit le champ exact pour $t > 0$. Intégrez ce champ exact ainsi que le réseau entraîné à partir des mêmes $2{,}000$ départs gaussiens centrés réduits, à l'aide de $100$ pas rectilignes $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/100$ en $t = 1, 0.99, \ldots, 0.01$. Pour les deux ensembles d'échantillons obtenus, tracez l'histogramme de la distance au point d'entraînement le plus proche.
    1. Lequel des deux champs reproduit le jeu d'entraînement, et lequel génère de nouveaux points ? Bertrand et al. soutiennent que ce n'est pas le bruit présent dans les cibles de régression qui fait généraliser le réseau. Répétez les deux premières questions avec $1{,}024$ points d'entraînement et décrivez l'évolution des deux histogrammes.
   :exlabel:`ex_gaussian-paths-memorization`

<!--en:d430f574-->
[Discussions](https://d2l.discourse.group/t/36888)

<!--en:790b9f7c-->
Chemins de probabilité gaussiens : diffusion et flow matching<br>**calendriers VP, linéaire et cosinus · horloge log-SNR · échelle de Langevin avec recuit · flow matching conditionnel · dictionnaire des cibles · planchers de perte**

<!--en:e9c23ed7-->
::: {.slide title="Pourquoi faut-il un continuum de niveaux de bruit ?"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:c9abeec0-->
- **Le bruit fort ($\sigma \gg s$) résout les poids globaux :** lorsque le flou gaussien comble les vallées de $10\text{--}12$ nats entre les modes, les trajectoires établissent les vraies proportions $0.5 / 0.3 / 0.2$ des modes.

<!--en:2a165f12-->
- **Le bruit faible ($\sigma \ll s$) résout la géométrie locale :** lorsque $\sigma \to 0$, $\nabla\log p_\sigma \to \nabla\log p$, concentrant les points vers le centre de chaque mode.

<!--en:fd62e17e-->
- **Chemin continu unificateur :** interpoler $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ sur $t \in [0, 1]$ et entraîner **un seul réseau conditionné par le temps** à toutes les échelles.

<!--en:0f8fd40c-->
::: {.slide title="Dynamique de Langevin avec recuit sur les scores exacts"}

<!--en:ab836e82-->
[Validation du principe avant tout entraînement]{.kicker}

<!--en:54c11b0e-->
Avant d'entraîner le moindre réseau, le recuit multi-échelle est testé à l'aide des scores exacts du mélange $\nabla \log p_{\tilde\sigma}$ le long d'une échelle géométrique de 10 niveaux de bruit $\tilde\sigma_i \in [3.0, 0.05]$ ($100$ pas par niveau, taille de pas $h_i = 0.1\tilde\sigma_i^2$) :

<!--en:9adaa085-->
- **Un seul niveau fin ($1{,}000$ pas à $\tilde\sigma = 0.05$) :** les chaînes restent piégées dans leurs modes initiaux et renvoient des poids équiprobables $\approx [0.33, 0.33, 0.33]$.

<!--en:f82645c9-->
- **Dix niveaux avec recuit ($10 \times 100$ pas) :** les niveaux grossiers mélangent à travers les vallées lissées et les niveaux fins affinent chaque mode, restituant $[0.50, 0.30, 0.20]$ à $\pm 0.03$ près avec $\approx 1.5\%$ de points aberrants.

<!--en:8f8e15ee-->
- **Pourquoi passer d'une échelle discrète à un chemin continu :** régler à la main les niveaux discrets $\tilde\sigma_i$ et les pas $h_i$ en grande dimension est fragile ; un chemin continu $t \in [0, 1]$ remplace l'échelle par une EDO ou une EDS régulière.

<!--en:b19a953c-->
::: {.slide title="Chemins de probabilité gaussiens : VE, VP et linéaire"}

<!--en:c6d70f98-->
[Calendriers d'interpolation directe]{.kicker}

<!--en:124fd6f7-->
Tandis que le chemin à explosion de la variance (VE) $\tilde{\mathbf{x}}_t = \mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ laisse la norme des entrées croître d'un facteur cinquante, les calendriers modernes réduisent le coefficient de signal $\alpha_t$ à mesure que le bruit $\sigma_t$ augmente afin de maintenir les entrées en $O(1)$ :

<!--en:c9cd8648-->
- **Préservation de la variance (VP / DDPM) :** impose $\alpha_t^2 + \sigma_t^2 = 1$ via un taux de bruit linéaire $\beta(t) = 0.1 + 19.9t$ :
  $$\bar\alpha_t = \alpha_t^2 = \exp\!\Big(-\int_0^t \beta(r)\,dr\Big)$$

<!--en:b689d64e-->
- **Chemin linéaire (flow matching / flot rectifié) :** relie $\mathbf{x}_0$ à $\boldsymbol\epsilon$ par un segment de droite parcouru à vitesse constante sur $t \in [0, 1]$ : $\alpha_t = 1 - t$ et $\sigma_t = t$.

<!--en:187b8cae-->
::: {.slide title="L'horloge partagée : le rapport signal sur bruit logarithmique"}

<!--en:7a28b62e-->
[Équivalence entre calendriers]{.kicker}

<!--en:810385e5-->
- **Remise à l'échelle exacte sur le chemin linéaire :** diviser $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ par $\alpha_t + \sigma_t$ ($c = 1/(\alpha_t + \sigma_t)$) projette sur le chemin linéaire à l'instant $t_{\textrm{lin}} = \sigma_t/(\alpha_t + \sigma_t)$ de même log-SNR $\lambda_t$.

<!--en:c8d4a14b-->
- **Calendrier = reparamétrage temporel :** tous les chemins gaussiens parcourent exactement la même famille de distributions indexée par $\lambda \in (-\infty, +\infty)$ et ne diffèrent que par la vitesse de leur horloge.

<!--en:5603f1a9-->
::: {.slide title="Comparer en code les horloges VP, linéaire et cosinus"}

<!--en:27488ad1-->
[Cadence des calendriers]{.kicker}

<!--en:5387826d-->
Évaluer `GaussianPath.vp()` et `GaussianPath.linear()` en $t \in \{0.1, 0.5, 0.9\}$ montre à quel point ils répartissent différemment le temps sur l'axe du log-SNR :

<!--en:ebf2f702-->
**Pourquoi Nichol et Dhariwal (2021) ont introduit le calendrier cosinus :** le chemin VP à $\beta$ linéaire franchit $\lambda_t = 0$ (signal et bruit égaux) dès $t \approx 0.26$, passant $74\%$ de son temps là où le bruit domine. Le **chemin cosinus** $\alpha_t \approx \cos(\pi t / 2)$ répartit la décroissance du log-SNR bien plus uniformément sur $[0, 1]$.

<!--en:6d0cc269-->
::: {.slide title="La chaîne de Markov DDPM est le chemin VP lu sur une grille"}

<!--en:afbfa960-->
[Processus direct en temps discret]{.kicker}

<!--en:f064a467-->
Ho et al. (2020) ont défini DDPM comme une chaîne de Markov à $T$ étapes contractant l'état d'un facteur $\sqrt{1 - \beta_k}$ et injectant un bruit gaussien indépendant $\sqrt{\beta_k}\,\boldsymbol\epsilon_k$ à chaque étape $k = 1, \ldots, T$ :

<!--en:68ddb002-->
- **Loi marginale explicite à $k$ étapes :** les variances de gaussiennes indépendantes s'additionnant, la composition de $k$ étapes se télescope en un tirage direct à partir de $\mathbf{x}_0$ avec $\bar\alpha_k = \prod_{j=1}^k (1 - \beta_j)$ :
  $$\mathbf{x}_k = \sqrt{\bar\alpha_k}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_k}\,\boldsymbol\epsilon$$

<!--en:b44a98ac-->
- **Entraînement sans simulation de chaîne :** l'entraînement ne simule jamais $k$ étapes séquentielles : tout $\mathbf{x}_k$ s'échantillonne en $O(1)$ à partir de $(\mathbf{x}_0, \boldsymbol\epsilon)$.

<!--en:fc190140-->
::: {.slide title="Champs de vitesse conditionnelle face à la vitesse marginale"}

<!--en:49a0efea-->
[Formulation du flow matching]{.kicker}

<!--en:b6a4afd3-->
- **Vitesse conditionnelle $\dot{\mathbf{x}}_t = \dot\alpha_t\mathbf{x}_0 + \dot\sigma_t\boldsymbol\epsilon$ :** vitesse associée à une paire unique ($\boldsymbol\epsilon - \mathbf{x}_0$ sur le chemin linéaire) ; les cordes issues de paires distinctes se croisent dans tout l'espace.

<!--en:e743313d-->
- **Champ de vitesse marginale $\mathbf{u}_t(\mathbf{x})$ :** moyenne a posteriori des vitesses de toutes les trajectoires passant par $(\mathbf{x}, t)$, définissant un champ de vecteurs univoque qui transporte $p_t$.

<!--en:e02863a8-->
::: {.slide title="Visualiser les champs conditionnel et marginal"}

<!--en:b511f6e4-->
[Schéma géométrique sur le mélange 2D]{.kicker}

<!--en:4a7ceddf-->
Sur le mélange à trois modes, le chemin conditionnel associé à un seul point $p_t(\mathbf{x} \mid \mathbf{x}_0)$ ainsi que le champ complet de vitesse marginale $\mathbf{u}_t(\mathbf{x})$ se tracent sous forme analytique :

<!--en:6cf2eeb2-->
- **(a) Chemin conditionnel :** cercles en expansion de rayon $2\sigma_t$ centrés en $\alpha_t\mathbf{x}_0$ pour un unique point de données $\mathbf{x}_0$.

<!--en:25d7c4dd-->
- **(b) Densité marginale $p_t$ :** lorsque $t$ croît de $0$ à $1$, les trois modes étroits fusionnent en une unique gaussienne centrée réduite $\mathcal{N}(\mathbf{0}, \mathbf{I})$.

<!--en:621b6423-->
- **(c) Champ conditionnel $-(\mathbf{x} - \mathbf{x}_0)/t$ :** pointe en ligne droite vers cet unique exemple d'entraînement $\mathbf{x}_0$.

<!--en:c18b19b5-->
- **(d) Champ marginal $-\mathbf{u}_t(\mathbf{x})$ :** moyenne sur tous les points propres possibles pondérés par $p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$, convergeant régulièrement vers les trois modes.

<!--en:e0c02b4c-->
::: {.slide title="Régression par flow matching conditionnel (CFM)"}

<!--en:fd47286a-->
[Entraîner sans connaître le champ marginal]{.kicker}

<!--en:d360e3a3-->
- **Identité du flow matching conditionnel (Lipman et al., 2022) :** conditionner par rapport à $\mathbf{x}_t$ scinde la perte en l'erreur sur le champ marginal augmentée d'un plancher de variance $C$ indépendant de $\boldsymbol\theta$.

<!--en:77d1a4a2-->
- **Gradients identiques :** comme $\nabla_{\boldsymbol\theta} C = \mathbf{0}$, la SGD sur des paires aléatoires $(\mathbf{x}_0, \boldsymbol\epsilon)$ possède exactement le même gradient en espérance qu'une régression sur l'oracle inconnu $\mathbf{u}_t(\mathbf{x}_t)$.

<!--en:aa14f0c8-->
::: {.slide title="Entraîner un réseau de vitesse en cinq lignes de code"}

<!--en:5e1f4461-->
[Implémentation et convergence]{.kicker}

<!--en:7ec8f50e-->
L'entraînement de `TimeMLP(256, 3)` sur le chemin linéaire tire à la volée des lots de $512$ points du mélange, des instants uniformes $t \sim U(0, 1)$ et du bruit $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ pendant $40{,}000$ pas d'Adam :

<!--en:0075f2ce-->
- **Cible par exemple :** sur le chemin linéaire, `path.target('velocity', x0, eps, t)` se réduit à `eps - x0`.

<!--en:6797a842-->
- **Caractéristiques temporelles sinusoïdales :** `TimeMLP` plonge $t \in [0, 1]$ selon des fréquences géométriques allant de $1$ à $64\,\text{rad}$ afin de bien séparer des niveaux de bruit voisins.

<!--en:f07a8405-->
- **Pourquoi la perte plafonne-t-elle vers $4.9$ ?** La courbe d'entraînement chute rapidement puis s'aplatit bien au-dessus de zéro : non pas parce que l'optimisation stagne, mais en raison du plancher de variance irréductible $C$.

<!--en:6734bd4c-->
::: {.slide title="Le dictionnaire des cibles : cinq vues d'un même oracle"}

<!--en:5c6ea3ae-->
[Score, bruit, point propre, v et vitesse]{.kicker}

<!--en:3cd3cdc1-->
- **Un oracle a posteriori unique, cinq systèmes de coordonnées :** par linéarité de l'espérance conditionnelle, les moyennes a posteriori $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ et $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$ déterminent chacune des cinq cibles :
  - **Score :** $\nabla\log p_t(\mathbf{x}_t) = -\hat{\boldsymbol\epsilon}/\sigma_t$
  - **Vitesse angulaire :** $\hat{\mathbf{v}} = \alpha_t\hat{\boldsymbol\epsilon} - \sigma_t\hat{\mathbf{x}}_0$
  - **Vitesse marginale :** $\mathbf{u}_t = \dot\alpha_t\hat{\mathbf{x}}_0 + \dot\sigma_t\hat{\boldsymbol\epsilon}$

<!--en:c80048fb-->
::: {.slide title="L'identité score-vitesse à travers les chemins"}

<!--en:7ce64d8a-->
[Relier les modèles de score et le flow matching]{.kicker}

<!--en:884f5937-->
- **Chemin linéaire ($\alpha_t = 1 - t, \sigma_t = t$) :** $\mathbf{u}_t(\mathbf{x}) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0 = -\frac{\mathbf{x} + t\nabla\log p_t(\mathbf{x})}{1 - t}$.

<!--en:7fcb7149-->
- **Chemin VP ($\alpha_t^2 + \sigma_t^2 = 1$) :** $\mathbf{u}_t(\mathbf{x}) = -\frac{1}{2}\beta(t)\big(\mathbf{x} + \nabla\log p_t(\mathbf{x})\big)$.

<!--en:1d837a58-->
- **À retenir :** les réseaux de vitesse en flow matching et les modèles de diffusion fondés sur le score apprennent exactement le même objet exprimé dans des coordonnées différentes.

<!--en:67e46e69-->
::: {.slide title="Vérifier le dictionnaire des cibles en un point unique"}

<!--en:8b60e5c1-->
[Conversion entre chemins dans le code]{.kicker}

<!--en:83f3e74a-->
En $\mathbf{x} = (0.5, -0.5)$ sur le chemin VP à l'instant $t = 0.5$ ($\alpha_t = 0.28, \sigma_t = 0.96$), l'oracle exact `oracle` du mélange est interrogé pour les cinq cibles, puis le point est projeté sur le chemin linéaire :

<!--en:547993ad-->
::: {.slide title="Conditionnement numérique : quelle cible pour quel chemin ?"}

<!--en:9124a48a-->
[Différences numériques et de pondération]{.kicker}

<!--en:e1aacb23-->
- **Singularité de division par zéro au bruit pur ($\alpha_1 = 0$) :** la prédiction du bruit (`'eps'`) reconstruit $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t\hat{\boldsymbol\epsilon})/\alpha_t$, divisant par $\alpha_t \to 0$ sur les calendriers atteignant exactement le bruit pur (`'eps'` requiert donc un chemin VP vérifiant $\alpha_1 \approx 0.007 > 0$).

<!--en:45fc0d25-->
- **Vitesse et prédiction de $\mathbf{v}$ bien conditionnées :** la vitesse linéaire ($\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\hat{\mathbf{u}}$) et la prédiction de $\mathbf{v}$ cosinus ($\hat{\mathbf{x}}_0 = \alpha_t\mathbf{x}_t - \sigma_t\hat{\mathbf{v}}$) reconstruisent $\hat{\mathbf{x}}_0$ sans jamais diviser par $\alpha_t$.

<!--en:3f84af8c-->
::: {.slide title="Perte simple de DDPM face à la pondération du score matching"}

<!--en:e80f6bb1-->
[Unification historique]{.kicker}

<!--en:06b82d3c-->
Chaque grande famille historique de modèles génératifs par diffusion correspond au choix d'un chemin, d'une cible du dictionnaire et d'une pondération temporelle :

<!--en:c8778e0b-->
| Famille de modèles génératifs | Chemin direct | Cible de régression | Lien avec le score matching par débruitage |

<!--en:9e9beb07-->
| **NCSN** (Song et Ermon, 2019) | VE ($\alpha_t = 1, \tilde\sigma_i$) | Score $-\boldsymbol\epsilon/\tilde\sigma_i$ | Pondéré par $\tilde\sigma_i^2$, donnant la perte $\mathbb{E}\|\tilde\sigma_i\mathbf{s}_{\boldsymbol\theta} + \boldsymbol\epsilon\|^2$ |

<!--en:8ef92214-->
| **DDPM** (Ho et al., 2020) | VP ($\alpha_t^2 + \sigma_t^2 = 1$) | Bruit $\boldsymbol\epsilon$ | $L_{\textrm{simple}} = \mathbb{E}\|\boldsymbol\epsilon - \boldsymbol\epsilon_{\boldsymbol\theta}(\mathbf{x}_t, t)\|^2 = \mathbb{E}\big[\sigma_t^2\|\mathbf{s}_{\boldsymbol\theta} + \boldsymbol\epsilon/\sigma_t\|^2\big]$ |

<!--en:9d0564c8-->
| **Prédiction de $\mathbf{v}$** (Salimans et Ho, 2022) | VP cosinus ($\cos\frac{\pi t}{2}$) | Vitesse angulaire $\mathbf{v} = \alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ | Égale à $(2/\pi)\,\mathbf{u}_t$ ; bien conditionnée en $\alpha_1 = 0$ |

<!--en:b0307b42-->
| **Flow matching** (Lipman et al., 2022) | Linéaire ($1 - t, t$) | Vitesse $\boldsymbol\epsilon - \mathbf{x}_0$ | Égale à $\frac{1}{(1-t)^2}\|\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon\|^2$ ; vitesse constante sur segments droits |

<!--en:36de75c4-->
::: {.slide title="Planchers analytiques de perte selon les cibles et les instants"}

<!--en:4517f4a7-->
[Pourquoi les pertes d'entraînement n'atteignent jamais zéro]{.kicker}

<!--en:780cff5e-->
- **Toute cible s'écrit $c_t\mathbf{x}_0 + f(\mathbf{x}_t)$ à $\mathbf{x}_t$ fixé :** le plancher irréductible de toute cible vaut donc $c_t^2$ multiplié par la trace de la covariance a posteriori.

<!--en:0d58c2e7-->
- **Expliquer l'écart de plateau d'un facteur $9\times$ ($4.91$ contre $0.54$) :** la vitesse linéaire ($c_t = -1/t$) plafonne vers $\approx 4.91$ tandis que le bruit VP ($c_t = -\alpha_t/\sigma_t$) plafonne vers $\approx 0.54$, car les cibles sont amplifiées par des facteurs $c_t^2$ distincts et les deux chemins évoluent sur des horloges différentes.

<!--en:e362f24d-->
::: {.slide title="Mesurer l'excédent de perte au-dessus du plancher de l'oracle exact"}

<!--en:00cefcbf-->
[Vérification de l'équivalence entre chemins]{.kicker}

<!--en:5f5fdec9-->
Sur $10^6$ tirages de Monte-Carlo, la perte du réseau entraîné de vitesse linéaire (`ema_v`) et celle du réseau de bruit VP (`ema_eps`) se décomposent en la somme du plancher exact de l'oracle et de l'excédent d'erreur du réseau $\mathbb{E}\|\text{net} - \text{oracle}\|^2$ :

<!--en:fdec55ee-->
**Les deux réseaux apprennent exactement la même moyenne a posteriori :** leurs excédents d'erreur par rapport à l'oracle sont $\le 0.001$ (inférieurs à l'erreur type de Monte-Carlo), et interroger le réseau de vitesse linéaire en tant que prédicteur de bruit VP via `eps_from_velocity` reproduit `ema_eps` à quatre décimales près (perte de $0.540$, excédent de $0.0002$).

<!--en:c479528d-->
::: {.slide title="Piège : comparer les pertes brutes d'entraînement entre cibles distinctes"}

<!--en:3761e17b-->
[Diagnostics pratiques]{.kicker}

<!--en:826bb660-->
Comme le plancher de perte varie en $c_t^2$, la lecture directe des pertes brutes d'entraînement en diffusion et en flow matching comporte trois pièges diagnostiques contre-intuitifs :

<!--en:ea419047-->
- **Piège 1 : plateau élevé $\neq$ sous-apprentissage :** une perte de vitesse en flow matching plafonnant à $4.9$ et une perte de bruit DDPM plafonnant à $0.54$ se situent *toutes deux* à moins de $0.001$ de l'oracle bayésien optimal.

<!--en:3ece2ef1-->
- **Piège 2 : perte brute plus basse $\neq$ meilleur modèle :** l'écart d'un facteur $9\times$ entre $4.9$ et $0.54$ provient du facteur d'amplification $c_t^2$ ($1/t^2$ contre $\alpha_t^2/\sigma_t^2$) et de la différence d'horloge entre les deux chemins. Des modèles entraînés sur des cibles ou des calendriers distincts doivent être comparés dans une **unité cible commune** (telle que $\mathbb{E}\|\hat{\mathbf{x}}_0 - \mathbf{x}_0\|^2$ à log-SNR $\lambda$ identique) ou selon la qualité de leurs échantillons.

<!--en:7811cdc7-->
- **Piège 3 : mémorisation sur un jeu de données fini :** l'optimum empirique sur un petit jeu de données de $N$ points coïncide avec la moyenne a posteriori exacte de $N$ masses de Dirac, qui mémorise littéralement les exemples d'entraînement (exercice 17.2.5) ; les réseaux de neurones généralisent parce que le biais inductif de leur architecture lisse spatialement le champ de vitesse.

<!--en:16e1ee8b-->
::: {.slide title="Vérification des acquis : horloge log-SNR et conversions de cibles"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:9db8c264-->
Vérifier la maîtrise des chemins de probabilité gaussiens et du dictionnaire des cibles :

<!--en:be4d8ffe-->
1. **Instant d'équilibre moitié signal, moitié bruit ($\lambda_t = 0$) :** à quel instant $t \in [0, 1]$ la variance du signal égale-t-elle celle du bruit ($\alpha_t^2 = \sigma_t^2$, soit $\lambda_t = 0$) sur le chemin linéaire par rapport au chemin VP vérifiant $\log \bar\alpha_t = -(0.1t + 9.95t^2)$ ?

<!--en:93edb066-->
2. **Remise à l'échelle d'un chemin à l'autre :** en $t = 0.5$, le chemin VP a pour coefficients $\alpha_{0.5} = 0.28$ et $\sigma_{0.5} = 0.96$. Quel instant $t_{\textrm{lin}}$ du chemin linéaire présente le même log-SNR, et par quel scalaire $c$ faut-il multiplier un point VP $\mathbf{x}_{0.5}$ pour le projeter sur le chemin linéaire ?

<!--en:d6e71d06-->
3. **Planchers de bruit aux extrémités :** sur le mélange 2D ($d = 2$), pourquoi le plancher de prédiction du bruit sur le chemin VP tend-il vers $2$ lorsque $t \to 0$ et vers $0$ lorsque $t \to 1$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:52fd2ea3-->
1. **Linéaire :** $1 - t = t \implies \mathbf{t = 0.50}$. **VP :** $\bar\alpha_t = 0.5 \implies 0.1t + 9.95t^2 = \log 2 \approx 0.693 \implies \mathbf{t \approx 0.26}$ (le chemin VP passe $74\%$ de sa durée dans le régime dominé par le bruit).

<!--en:df941d4a-->
2. **Instant linéaire correspondant :** $t_{\textrm{lin}} = \frac{\sigma}{\alpha + \sigma} = \frac{0.96}{0.28 + 0.96} \approx \mathbf{0.773}$, avec le facteur d'échelle $c = \frac{1}{\alpha + \sigma} = \frac{1}{1.24} \approx \mathbf{0.806}$.

<!--en:4bd08c7b-->
3. Lorsque $t \to 1$, $\mathbf{x}_t \approx \boldsymbol\epsilon$, de sorte que $\boldsymbol\epsilon$ est connu presque exactement ($\text{floor} \to \mathbf{0}$). Lorsque $t \to 0$, l'infime bruit $\sigma_t\boldsymbol\epsilon$ est indiscernable de la dispersion intra-mode, si bien que $\hat{\boldsymbol\epsilon} \to \mathbf{0}$ et $\mathbb{E}\|\boldsymbol\epsilon - \mathbf{0}\|^2 = d = \mathbf{2}$.

<!--en:ceceb553-->
::: {.slide title="Résumé : chemins gaussiens et cibles équivalentes"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:d35f4855-->
| Concept / Chemin | Définition mathématique | Propriété clé / Invariant | Rôle pratique en diffusion |

<!--en:5d475d12-->
| **Préservation de la variance (VP)** | $\mathbf{x}_t = \sqrt{\bar\alpha_t}\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\boldsymbol\epsilon$ | $\alpha_t^2 + \sigma_t^2 = 1$ ; chaîne DDPM discrète sur grille | Maintient à variance unitaire des entrées de variance unitaire ; $\alpha_1 \approx 0.007 > 0$ |

<!--en:37badb4d-->
| **Chemin linéaire (flow matching)** | $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ | Chemins conditionnels rectilignes ; vitesse $\boldsymbol\epsilon - \mathbf{x}_0$ | Atteint exactement le bruit pur $(\alpha_1 = 0, \sigma_1 = 1)$ à vitesse constante |

<!--en:3a3111df-->
| **Horloge log-SNR** | $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ | Monotone décroissante de $+\infty$ à $-\infty$ | Horloge canonique alignant tous les chemins gaussiens via $c = 1/(\alpha_t + \sigma_t)$ |

<!--en:8b54fe1f-->
| **Flow matching conditionnel** | $\mathbb{E}\big[\|\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t) - (\dot\alpha_t\mathbf{x}_0 + \dot\sigma_t\boldsymbol\epsilon)\|^2\big]$ | Égal à l'erreur marginale $\mathbb{E}\|\mathbf{u}_{\boldsymbol\theta} - \mathbf{u}_t\|^2 + C$ | Apprend la vitesse marginale $\mathbf{u}_t(\mathbf{x})$ à partir de paires individuelles |

<!--en:d2b0ed5f-->
| **Dictionnaire des cibles** | $\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon}, \nabla \log p_t, \hat{\mathbf{v}}, \mathbf{u}_t$ | Toutes affines en $\mathbf{x}_t$ et $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ | Convertit tout prédicteur entraîné d'une cible et d'un calendrier à l'autre |

<!--en:20419ccb-->
| **Plancher de perte irréductible** | $c_t^2\,\mathbb{E}[\operatorname{tr}\mathrm{Cov}(\mathbf{x}_0 \mid \mathbf{x}_t)]$ | $\approx 0.54$ (bruit VP) contre $\approx 4.9$ (vitesse linéaire) | Explique les hauts plateaux de perte ; classer selon l'excédent sur le plancher |
