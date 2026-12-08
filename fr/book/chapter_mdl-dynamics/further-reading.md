<!--en:7902ddfd-->
# Lectures complémentaires

<!--en:e3a1d72f-->
Sept sections nous ont conduits de la trajectoire d'un seul point à un flot transformant du bruit en données, tout en croisant bon nombre de questions sans s'y arrêter. Quelle intégrale stochastique décrit le bruit d'un système physique ? Que devient l'état adjoint lorsque le modèle est lui-même une EDS ? Chacune des rubriques ci-dessous reprend l'une de ces questions et indique où se trouve sa réponse.

<!--en:25736441-->
La pratique des modèles de diffusion relève du :numref:`chap_diffusion` et de ses lectures complémentaires (:numref:`sec_diffusion-further-reading`), si bien qu'une méthode traitée là-bas reçoit ici un simple renvoi, sans plus. Ce qui reste est d'ordre mathématique. Nous lirions trois rubriques en priorité : les intégrateurs exponentiels, qui expliquent en partie pourquoi un échantillonneur de diffusion se contente de peu de pas ; les flots de gradient de Wasserstein, qui précisent quelle fonctionnelle une densité en diffusion fait décroître ; et les ponts de Schrödinger, équivalent stochastique d'un couplage optimal. Les autres rubriques répondent à des questions que le lecteur se posera ou non. S'arrêter à la :numref:`sec_mdl-flow-matching-transport` ne fait manquer aucun outil utilisé dans la suite du livre.

<!--en:86e5b87a-->
## Solveurs

<!--en:96f8e5b4-->
### Intégrateurs exponentiels

<!--en:85c914c1-->
L'EDO de flot de probabilité du processus VP muni d'un score appris (:numref:`sec_mdl-score-based-generative-modeling`), $\dot{\mathbf x}=-\tfrac12\beta\,\mathbf x-\tfrac12\beta\,\mathbf s_{\boldsymbol\theta}(\mathbf x,t)$, est semi-linéaire : elle additionne un terme linéaire connu sous forme fermée et une partie apprise. Un pas de Runge-Kutta discrétise les deux à la fois, de sorte que le terme linéaire s'ajoute à son erreur et, par la limite de stabilité de la :numref:`sec_mdl-stiffness-implicit`, bride sa taille de pas, aussi lisse que soit la partie apprise. C'est un gaspillage, puisque le terme linéaire sait se résoudre exactement. Un intégrateur exponentiel traite la partie apprise comme l'entrée d'une équation linéaire forcée (:numref:`subsec_mdl-ode-driven-linear`) : la formule de variation des constantes transporte exactement l'état à travers le terme linéaire, et seule l'intégrale de la partie apprise fait l'objet d'une approximation.

<!--en:a0ad20ba-->
Maintenons la partie apprise constante sur toute la durée du pas : nous retrouvons exactement le bloqueur d'ordre zéro de cette sous-section, avec la sortie du réseau en guise d'entrée. Le pas serait exact si cette sortie ne variait pas, et il est d'ordre un parce qu'elle varie. Le chapitre a déjà effectué ce pas une fois sans le nommer : diviser par $\sqrt{\bar\alpha_t}$ à la :numref:`sec_mdl-ddim-guidance` éliminait le terme linéaire, et DDIM maintient constante la prédiction de bruit sur tout un pas d'échantillonnage. DDIM n'est autre que l'intégrateur exponentiel du premier ordre.

<!--en:6ddb12f6-->
Les échantillonneurs de cette famille diffèrent selon la sortie qu'ils maintiennent constante (le score, la prédiction de bruit ou la prédiction du point débruité) et selon l'horloge choisie. Les méthodes d'ordre supérieur remplacent la constante par un polynôme ajusté sur plusieurs prédictions. :citet:`Hochbruck.Ostermann.2010` dressent un panorama de cette théorie. Les échantillonneurs de diffusion construits sur cette base comprennent DEIS :cite:`Zhang.Chen.2023` et DPM-Solver :cite:`Lu.Zhou.Bao.ea.2022`. Ce dernier fait l'objet de l'exercice :exref:`ex_samplers-dpm-solver` de la :numref:`sec_diffusion-samplers`, et ses successeurs sont recensés à la :numref:`sec_diffusion-further-reading`. Pour une EDS, la même idée conduit au schéma d'Euler-Maruyama exponentiel de l'exercice :exref:`ex_mdl-sdes-exact-vp-discretization` de la :numref:`sec_mdl-sdes`.

<!--en:c8d19ae2-->
### Intégration géométrique et schéma saute-mouton

<!--en:a097bea8-->
Sur un oscillateur sans frottement, le schéma d'Euler explicite gagne de l'énergie à chaque pas tandis que le schéma d'Euler implicite en perd, de sorte qu'à long terme le premier s'emballe et le second s'immobilise. Une méthode d'ordre plus élevé ne fait que retarder cette dérive. L'*intégration géométrique* attend tout autre chose d'un schéma numérique : qu'il préserve une structure géométrique du flot exact, qu'il suive ou non la trajectoire de très près. Une méthode *symplectique*, telle qu'Euler symplectique ou le schéma saute-mouton (leapfrog), préserve l'aire dans le plan position-momentum, tout comme le fait le flot exact (avec davantage de coordonnées, cette aire devient un volume).

<!--en:3c680ab6-->
L'analyse d'erreur rétrograde montre alors qu'une telle méthode suit, à une erreur exponentiellement petite en $1/h$ près, le flot exact associé à une énergie légèrement modifiée. Son erreur sur la vraie énergie demeure par conséquent bornée sur des temps très longs au lieu de croître avec l'horizon. L'exercice :exref:`ex_mdl-odes-solvers-symplectic-euler` de la :numref:`sec_mdl-euler-runge-kutta` détermine cette énergie modifiée pour Euler symplectique sur l'oscillateur : ses ensembles de niveau sont des ellipses proches des cercles de l'énergie exacte. La descente de gradient relève de la même analyse en remplaçant l'énergie par une perte, et le terme qu'elle ajoute à la perte correspond au régularisateur implicite du gradient mis en évidence par :citet:`Barrett.Dherin.2021` (exercice :exref:`ex_mdl-odes-solvers-implicit-gradient-regularization` de la même section). :citet:`Hairer.Lubich.Wanner.2006` développent l'ensemble de cette théorie.

<!--en:88e5e63d-->
Le schéma saute-mouton est également l'intégrateur au cœur de l'échantillonnage de Monte-Carlo hamiltonien :cite:`Duane.Kennedy.Pendleton.ea.1987,Neal.2011`. Cet échantillonneur propose un déplacement lointain en simulant une particule sans frottement dont l'énergie potentielle est l'opposé de la log-densité cible, puis l'accepte ou le rejette selon la règle de Metropolis (:numref:`sec_mdl-bayes-mcmc`). Ce grand déplacement a de bonnes chances d'être accepté parce que l'erreur en énergie du schéma saute-mouton reste bornée. Et comme un pas saute-mouton est réversible et préserve le volume, la règle d'acceptation se contente de comparer deux énergies sans nécessiter de déterminant jacobien.

<!--en:77bb31eb-->
## Modèles en temps continu

<!--en:1902d89b-->
### Flots à déterminant peu coûteux

<!--en:0bb35516-->
Les flots normalisants discrets contraignent chaque couche afin que le déterminant de sa jacobienne soit peu coûteux à évaluer, et la :numref:`sec_mdl-continuous-normalizing-flows` a mentionné la contrainte habituelle – une jacobienne triangulaire – sans préciser comment une couche l'obtient. Une couche de couplage :cite:`dinh2014nice,dinh2017density` laisse la moitié des coordonnées inchangées et décale puis met à l'échelle l'autre moitié au moyen de fonctions de la première moitié. Sa jacobienne est triangulaire, et la couche s'inverse par une simple soustraction suivie d'une division. Comme une seule couche ne modifie que la moitié de l'état, nous en empilons un grand nombre en échangeant le rôle des deux moitiés d'une couche à la suivante.

<!--en:dbec08fc-->
Un réseau résiduel inversible :cite:`Behrmann.Grathwohl.Chen.ea.2019` impose une contrainte d'une autre nature. Un bloc résiduel correspond à un pas d'Euler (:numref:`sec_mdl-neural-odes`), et une branche résiduelle dont la constante de Lipschitz est strictement inférieure à un rend ce pas inversible, tout comme l'est le flot d'un champ lipschitzien (:numref:`subsec_mdl-ode-flow-map`). La jacobienne conserve une forme générale, et son log-déterminant est estimé à l'aide de la série entière de l'exercice :exref:`ex_mdl-odes-solvers-residual-logdet` de la :numref:`sec_mdl-neural-odes-cnf`. :citet:`Papamakarios.Nalisnick.Rezende.ea.2021` passent en revue ces différentes familles ainsi que les compromis propres à chacune.

<!--en:7b17430b-->
### Solveurs réversibles et flots régularisés

<!--en:c4a80ee0-->
La méthode de l'état adjoint de la :numref:`sec_mdl-adjoint-method` économise de la mémoire en reconstruisant les états directs lors de la passe rétrograde, et un flot contractant amplifie l'erreur d'arrondi de cette reconstruction. Cette reconstruction souffre d'une seconde source d'erreur, qui n'a même pas besoin de contraction. Un pas rétrograde du solveur est proche de la réciproque d'un pas direct, mais n'en est pas exactement la réciproque. Les états reconstruits au retour ne coïncident donc pas exactement avec ceux parcourus à l'aller, et le gradient obtenu n'est pas celui du calcul effectivement exécuté. Un solveur réversible est conçu de façon que chaque pas puisse s'inverser algébriquement, ce qui supprime cette seconde erreur. Les erreurs d'arrondi restent néanmoins amplifiées, si bien que pour un champ raide la sauvegarde sélective des activations (checkpointing) demeure le choix le plus sûr ; :citet:`Kidger.2022` (chap. 5) compare les deux approches.

<!--en:6153f544-->
Un flot entraîné par maximum de vraisemblance n'a aucune raison d'être peu coûteux à intégrer : la vraisemblance dépend de l'endroit où aboutit chaque point, et non du chemin emprunté. :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` pénalisent par conséquent l'énergie cinétique $\int\mathbb{E}\|\mathbf f_{\boldsymbol\theta}\|^2\,dt$ au cours de l'entraînement. Entre deux extrémités fixées, la trajectoire rectiligne parcourue à vitesse constante minimise l'énergie cinétique ; cette pénalité redresse donc les trajectoires, et un solveur parcourt un chemin droit en très peu de pas. Le flow matching poursuit le même objectif au moyen de ses cibles de régression rectilignes et du couplage entre bruit et données (:numref:`sec_mdl-ot-connection`).

<!--en:b9a0c8c8-->
### Équations différentielles latentes et contrôlées

<!--en:2a366507-->
Les modèles de ce chapitre envoient un état initial sur un état final. Une série temporelle, telle que le dossier médical d'un patient, arrive à des instants irréguliers, et un modèle adapté devrait intégrer chaque observation au fil de l'eau. Une EDO latente :cite:`Rubanova.Chen.Duvenaud.2019` n'accomplit que la moitié de ce programme : elle encode les observations en un unique état initial puis décode la trajectoire à n'importe quel ensemble d'instants, de sorte qu'une observation arrivant ultérieurement ne peut infléchir la trajectoire en cours.

<!--en:91cbfb6c-->
Une équation différentielle contrôlée neuronale :cite:`Kidger.Morrill.Foster.ea.2020` permet à chaque observation d'agir. Elle pilote l'état directement par le chemin de données interpolé $\mathbf X_t$, selon $d\mathbf z=\mathbf f_{\boldsymbol\theta}(\mathbf z)\,d\mathbf X_t$, où $\mathbf f_{\boldsymbol\theta}$ est à valeurs matricielles. L'équation présente la forme d'une EDS où les données remplacent la trajectoire brownienne, mais comme le chemin interpolé est lisse, l'intégrale est une intégrale ordinaire. Son pas d'Euler, $\mathbf z_{n+1}=\mathbf z_n+\mathbf f_{\boldsymbol\theta}(\mathbf z_n)(\mathbf X_{n+1}-\mathbf X_n)$, n'est autre qu'un réseau récurrent qui lit les accroissements des données.

<!--en:5a42a7b9-->
### Les transformeurs comme particules en interaction

<!--en:80d6cc3a-->
Un réseau résiduel fait évoluer un seul état par pas d'Euler (:numref:`sec_mdl-neural-odes`). Un transformeur déplace simultanément tous les jetons d'une séquence, et le mécanisme d'attention fait dépendre la vitesse de chaque jeton de la position des autres. Les jetons se comportent ainsi comme des particules en interaction. :citet:`Geshkovski.Letrouit.Polyanskiy.ea.2023` étudient ce système dans un modèle idéalisé où la normalisation par couche maintient chaque jeton sur la sphère unité, et montrent que les jetons se regroupent en amas à mesure que la profondeur croît. La seule différence avec le cadre du chapitre tient au fait que le champ de vecteurs dépend lui-même de la densité qu'il transporte, de sorte que l'équation de continuité cesse d'être linéaire en la densité.

<!--en:1842496b-->
## Bruit

<!--en:30de2a42-->
### Flots de gradient de Wasserstein

<!--en:e36d2003-->
Un point suivant un flot de gradient fait décroître sa perte (:numref:`sec_mdl-gd-as-solver`). La densité d'une diffusion évolue elle aussi de façon déterministe, selon l'équation de Fokker-Planck. Fait-elle décroître une quantité ? Oui, lorsque la dérive est un gradient, $\mathbf f=-\nabla V$, et que $g$ est constant. La densité fait alors décroître l'énergie libre $\mathcal F(p)=\int Vp\,d\mathbf x+\tfrac{g^2}2\int p\log p\,d\mathbf x$. Le premier terme est l'énergie potentielle moyenne, minimale lorsque toute la masse se concentre au fond du puits de $V$. Le second est l'opposé de l'entropie, minimal lorsque la masse s'étale. La dérive favorise le premier terme et le bruit le second ; tous deux s'équilibrent à la densité stationnaire, proportionnelle à $e^{-2V/g^2}$.

<!--en:ae635dea-->
La direction de plus forte descente dépend de la manière dont on mesure les distances, et ici la distance entre deux densités doit être la distance de Wasserstein d'ordre 2, qui mesure le coût de transport de l'une vers l'autre. Le pas d'Euler implicite de la :numref:`sec_mdl-gd-as-solver` montre où intervient cette distance : pour une fonction convexe de perte, il minimise $\mathcal L(\mathbf x)+\tfrac1{2\eta}\|\mathbf x-\mathbf x_k\|^2$. Le schéma JKO :cite:`Jordan.Kinderlehrer.Otto.1998` transpose exactement ce pas en remplaçant les points par des densités et le carré de la distance euclidienne par le coût de transport, $p_{k+1}=\arg\min_p\,\mathcal F(p)+\tfrac1{2\eta}W_2^2(p,p_k)$. Lorsque $\eta\to0$, ses itérés convergent vers la solution de l'équation de Fokker-Planck.

<!--en:b007d2c8-->
La dynamique de Langevin est le cas essentiel à retenir. Sa dérive vaut la moitié du score de sa cible et son bruit vérifie $g=1$ (:numref:`sec_mdl-langevin-sampling`). Notons $p_\infty$ la densité cible, afin de réserver $p$ à la densité du nuage de particules. Alors $V=-\tfrac12\log p_\infty$, et l'énergie libre vaut $\tfrac12D_{\textrm{KL}}(p\,\|\,p_\infty)$. Un nuage de particules de Langevin effectue donc une descente de gradient sur sa divergence KL par rapport à la cible, la distance étant mesurée au sens du transport optimal. C'est la raison pour laquelle le transport, de l'équation de continuité à la formulation de Benamou-Brenier :cite:`Benamou.Brenier.2000`, réapparaît sans cesse tout au long du chapitre.

<!--en:00509409-->
### Bruit physique et théorème de Wong-Zakai

<!--en:ce3236a7-->
La :numref:`sec_mdl-ito-integral` définit l'intégrale d'Itô par évaluation à l'extrémité gauche et souligne que la règle du point milieu, qui définit l'intégrale de Stratonovitch, conserve la règle ordinaire de dérivation en chaîne. Laquelle des deux décrit un système physique ? Le bruit présent dans un système physique n'est pas une trajectoire brownienne : il possède une courte mémoire et une trajectoire lisse, et pour une trajectoire lisse il n'existe qu'une seule intégrale, l'intégrale ordinaire. :citet:`Wong.Zakai.1965` ont démontré que lorsque de telles trajectoires régulières convergent vers un mouvement brownien, les solutions des équations différentielles ordinaires correspondantes convergent vers la solution au sens de Stratonovitch. En dimension un, l'interprétation de Stratonovitch de $dX=f\,dt+g\,dW$ équivaut à l'équation d'Itô munie de la dérive corrigée $f+\tfrac12g\,\partial_xg$.

<!--en:c76997b9-->
Les deux interprétations coïncident pour le bruit additif des modèles de diffusion. Pour un bruit multiplicatif, elles diffèrent, et le théorème indique comment choisir. Une équation idéalisant un bruit physique lisse se lit au sens de Stratonovitch. Un modèle construit en temps discret, dont le coefficient ne peut anticiper l'accroissement aléatoire qu'il multiplie, se lit au sens d'Itô, et un pas de descente de gradient stochastique appartient à cette seconde catégorie.

<!--en:5ec6a72e-->
### La descente de gradient stochastique vue comme une EDS

<!--en:980ad8bf-->
La descente de gradient correspond au schéma d'Euler explicite appliqué au flot de gradient (:numref:`sec_mdl-gd-as-solver`). De quelle équation continue la descente de gradient stochastique est-elle la discrétisation ? Le gradient sur un mini-lot est égal au gradient complet augmenté d'un bruit dont la covariance $\boldsymbol\Sigma$ décroît en $1/B$ en fonction de la taille du lot $B$. :citet:`Li.Tai.E.2017` proposent l'EDS $d\boldsymbol\theta=-\nabla\mathcal L\,dt+\sqrt{\eta}\,\boldsymbol\Sigma^{1/2}d\mathbf W$. Effectuons un pas d'Euler-Maruyama de longueur $\eta$ : celui-ci multiplie le coefficient de bruit par un second facteur $\sqrt\eta$, et le résultat reproduit exactement un pas de descente de gradient stochastique de taux d'apprentissage $\eta$.

<!--en:8af7bb48-->
Le taux d'apprentissage intervient donc à deux titres : comme longueur du pas et à l'intérieur de l'amplitude du bruit. Lorsque $\boldsymbol\Sigma$ est partout égal à un même multiple $c\,\mathbf I$ de l'identité, la formule d'énergie libre ci-dessus s'applique avec $V=\mathcal L$ et $g^2=\eta c$, pondérant ainsi l'entropie face à la perte. En ce sens, le taux d'apprentissage joue le rôle d'une température. Sur une perte quadratique, les itérés convergent vers la loi gaussienne stationnaire d'un processus d'Ornstein-Uhlenbeck (:numref:`sec_mdl-ornstein-uhlenbeck`), dont la variance croît avec le rapport $\eta/B$. :citet:`Mandt.Hoffman.Blei.2017` exploitent cette propriété pour utiliser la descente de gradient stochastique comme échantillonneur approché de la loi a posteriori. Cette modélisation suppose de petits taux d'apprentissage et un bruit de gradient approximativement gaussien, deux hypothèses qui peuvent être mises en défaut en pratique.

<!--en:a5f93a21-->
### EDS neuronales

<!--en:e056f93e-->
Que devient la méthode de l'état adjoint lorsque le modèle appris est lui-même une EDS, dotée d'une dérive apprise et d'une amplitude de bruit apprise $g$ ? Elle devient une EDS rétrograde pilotée par la même trajectoire brownienne, laquelle doit être stockée ou régénérée à partir de sa graine aléatoire :cite:`Li.Wong.Chen.ea.2020`. La fonction de perte change également. La sortie d'un tel modèle étant aléatoire, il n'est plus possible de comparer un unique point final à une cible unique : le signal d'entraînement est une divergence entre les lois de trajectoires entières, ou un discriminateur chargé de les comparer :cite:`Kidger.2022`.

<!--en:b376600f-->
Le théorème de Girsanov :cite:`Oksendal.2003` donne cette divergence sous forme fermée pour deux processus partageant la même amplitude $g$ et de dérives respectives $\mathbf f$ et $\mathbf f'$. La divergence KL entre les lois de leurs trajectoires est égale à la divergence KL entre leurs lois initiales augmentée de $\tfrac12\int\mathbb{E}\|\mathbf f-\mathbf f'\|^2/g^2\,dt$, où l'espérance porte sur les trajectoires du premier processus. L'hypothèse d'égalité sur $g$ est indispensable : deux processus ayant des coefficients de diffusion $g$ distincts se distinguent à coup sûr sur une seule réalisation grâce à sa variation quadratique (:numref:`sec_mdl-quadratic-variation`), et la divergence KL entre leurs lois sur l'espace des trajectoires est alors infinie.

<!--en:68bbb405-->
Les lois des états finaux ne peuvent différer davantage que les lois des trajectoires complètes, en vertu de l'inégalité de traitement des données de la :numref:`subsec_mdl-f-div-data-processing`. Appliquée à la dérive rétrograde exacte et à la dérive rétrograde apprise d'un modèle de diffusion, la formule de Girsanov fournit ainsi directement la borne de vraisemblance que l'exercice :exref:`ex_mdl-score-matching-diffusion-flow-likelihood-bound` de la :numref:`sec_mdl-score-matching-diffusion-flow` établit sans passer par les lois de trajectoires.

<!--en:88b03294-->
## Générateurs appris

<!--en:08b536d0-->
L'essentiel des prolongements du chapitre dans cette direction est enseigné au :numref:`chap_diffusion`. Les cibles de prédiction, les pondérations de perte et les calendriers de bruit sont traités à la :numref:`sec_diffusion-design-space`, où le logarithme du rapport signal sur bruit, égal à $-2\log\bar\sigma_t$ dans les notations de la :numref:`sec_mdl-ddim-guidance`, organise l'espace des choix :cite:`Kingma.Salimans.Poole.ea.2021`. La génération en une ou quelques étapes fait l'objet de la :numref:`sec_diffusion-few-step`. Quatre sujets dépassent le cadre de ces deux chapitres.

<!--en:941c0c9a-->
### Score matching par tranches

<!--en:b796e83f-->
La :numref:`sec_mdl-score-matching` a écarté le score matching implicite en raison du coût de calcul de sa trace, tout en mentionnant une issue qu'elle n'a pas empruntée : l'estimateur de Hutchinson, qui ne requiert qu'un produit vecteur-jacobienne par direction aléatoire. Entraînée à l'aide de cet estimateur, la méthode porte le nom de score matching par tranches (sliced score matching) :cite:`Song.Garg.Shi.ea.2019`. Elle apprend directement le score des données elles-mêmes, sans aucun niveau de bruit à choisir. Un modèle de diffusion n'a toutefois aucun usage de cet avantage : il a besoin des scores des données bruitées à tous les niveaux de bruit, et le score matching par débruitage les fournit sans aucune trace à estimer, raison pour laquelle le débruitage s'est imposé comme la norme.

<!--en:dd71487c-->
### Erreur sur le score et erreur d'échantillonnage

<!--en:c5634f2d-->
Presque tous les échantillonneurs de ce chapitre utilisaient un score exact, alors qu'un score appris n'est exact nulle part. Quelle précision doit-il atteindre ? Être bon en moyenne, sans plus. :citet:`Chen.Chewi.Li.ea.2023` majorent la distance en variation totale entre la loi des données et la sortie de l'EDS rétrograde discrétisée par la somme de trois termes, dont chacun a déjà été rencontré séparément dans le chapitre. La distance entre $p_T$ et la loi gaussienne à partir de laquelle démarre l'échantillonneur décroît en $e^{-T}$, tandis que l'erreur de discrétisation croît avec la dimension et diminue avec le pas de temps ; la :numref:`sec_mdl-time-reversal` a mesuré ces deux contributions. Le troisième terme est la racine de l'erreur quadratique moyenne commise sur le score sous la loi des données bruitées, c'est-à-dire précisément ce que mesure une perte de débruitage au-dessus de son plancher irréductible. Le théorème affirme qu'aucune autre source d'erreur n'intervient, et ses hypothèses sont légères : un moment d'ordre deux fini pour les données et des scores lipschitziens pour les densités bruitées. L'unimodalité n'est nullement requise, si bien que les distributions bimodales qui mettaient en échec la dynamique de Langevin à la :numref:`sec_mdl-langevin-sampling` sont pleinement couvertes.

<!--en:77190567-->
### Ponts de Schrödinger et transport entropique

<!--en:14cbdb7b-->
En 1931, Schrödinger posa une question portant sur un nuage de particules. Un nuage diffusant librement est observé sous une certaine forme à l'instant initial, puis sous une autre forme très improbable à un instant ultérieur : quel est le chemin le plus vraisemblable par lequel il s'y est rendu ? Pour un grand nuage de particules indépendantes, la probabilité d'observer le nuage suivre une autre loi de trajectoires décroît exponentiellement, à un taux gouverné par la divergence KL de cette loi par rapport à la diffusion libre. La réponse est donc la loi sur l'espace des trajectoires qui minimise la divergence KL vers la diffusion libre parmi toutes celles ayant les deux lois marginales imposées. On l'appelle le *pont de Schrödinger*.

<!--en:636411c2-->
Plaçons ce pont en regard du couplage par mini-lot de la :numref:`sec_mdl-ot-connection`. Ce couplage résout un problème d'affectation exacte sur chaque mini-lot, et le générateur qu'il entraîne est une EDO. Le pont de Schrödinger couple quant à lui ses deux extrémités selon le plan de transport optimal à régularisation entropique, calculé par les itérations de Sinkhorn de la :numref:`subsec_mdl-sinkhorn` :cite:`Cuturi.2013,Peyre.Cuturi.2019`, et son générateur est une EDS. Lorsque le bruit de la diffusion libre tend vers zéro, ce plan converge vers un plan de transport optimal.

<!--en:309ef511-->
Comparé à un modèle de diffusion, le pont de Schrödinger constitue un problème plus difficile. Un modèle de diffusion fixe son processus direct, n'apprend que le processus rétrograde et n'atteint sa loi a priori qu'approximativement. Le pont relie exactement deux lois données en temps fini, de sorte que les deux directions doivent être apprises conjointement. :citet:`DeBortoli.Thornton.Heng.ea.2021` ajustent alternativement les diffusions directe et rétrograde, la première itération de cette alternance coïncidant avec l'entraînement d'un modèle de diffusion standard. :citet:`Albergo.Boffi.VandenEijnden.2023` obtiennent quant à eux les deux types de générateurs, EDO et EDS, sans avoir à résoudre un problème de pont. Prenons des échantillons $\mathbf x_0$ et $\mathbf x_1$ issus de deux distributions quelconques ainsi qu'un vecteur gaussien indépendant $\mathbf w$ : le chemin $a_t\mathbf x_0+b_t\mathbf x_1+c_t\mathbf w$, où $c_t$ s'annule aux deux extrémités, possède des lois marginales qu'une EDO ou toute une famille d'EDS peuvent engendrer (exercice :exref:`ex_mdl-score-matching-diffusion-flow-stochastic-interpolants` de la :numref:`sec_mdl-flow-matching-transport`).

<!--en:ea666aec-->
### Couplages rectilignes et couplages optimaux

<!--en:c1e1db73-->
Un couplage laissé invariant par Reflow présente des trajectoires rectilignes qui ne se croisent pas, mais en dimension supérieure à un il n'est pas nécessairement optimal. L'exemple de la :numref:`sec_mdl-ot-connection` associe à chaque point d'un nuage gaussien son image par une rotation d'un quart de tour. Les segments ne se croisent jamais, et leur coût vaut pourtant $4$ là où $W_2^2=0$. Ce que possède ce couplage et que n'a pas un couplage optimal, c'est une composante de rotation : le champ de vitesse d'un flot optimal est un gradient :cite:`Benamou.Brenier.2000`, tandis qu'un champ faisant tourner un nuage autour de l'origine ne l'est pas.

<!--en:9c6d535b-->
:citet:`Liu.2022` restreint par conséquent le champ de vitesse à un gradient $\nabla\phi_t$ et avance que les couplages laissés invariants par ce Reflow restreint sont les couplages optimaux. Cet énoncé requiert toutefois des hypothèses plus fortes qu'il n'y paraît. :citet:`Hertrich.Chambolle.Delon.2025` le démontrent lorsque le nuage en transit recouvre tout l'espace à chaque instant, et construisent des contre-exemples dans lesquels le nuage se compose de morceaux disjoints. Cette restriction ne clôt donc pas la question laissée ouverte à la :numref:`sec_mdl-ot-connection` : comment découvrir un couplage optimal par le seul entraînement.

<!--en:77fc72da-->
## Ressources générales sur la dynamique et les flots génératifs

<!--en:d87a6a53-->
Un avertissement s'impose avant d'ouvrir les références ci-dessous : les notes et le cours du MIT, le guide sur le flow matching ainsi que les deux articles fondateurs sur le flow matching font courir le temps depuis le bruit en $0$ jusqu'aux données en $1$, tandis que ce chapitre adopte la convention inverse (:numref:`fig_mdl-dyn-time-conventions`).

<!--en:cd0bff15-->
**Ouvrages et notes de cours**

<!--en:89d51682-->
- [Nonlinear Dynamics and Chaos — Steven Strogatz](https://www.stevenstrogatz.com/books/nonlinear-dynamics-and-chaos-with-applications-to-physics-biology-chemistry-and-engineering) : une introduction géométrique aux flots, aux points fixes et à leur stabilité, correspondant à la matière de la :numref:`sec_mdl-odes-solvers`.

<!--en:a70411fb-->
- [On Neural Differential Equations — Patrick Kidger (2022)](https://arxiv.org/abs/2202.02435) : une monographie complète consacrée aux EDO neuronales ainsi qu'aux équations différentielles contrôlées et stochastiques, exposant en détail la machinerie adjointe de la :numref:`sec_mdl-neural-odes-cnf` et prodiguant des conseils pratiques pour choisir parmi les solveurs de la :numref:`sec_mdl-euler-runge-kutta`.

<!--en:5157c74d-->
- [Applied Stochastic Differential Equations — Särkkä & Solin](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf) : une présentation tournée vers les applications du calcul d'Itô, des EDS et de l'équation de Fokker-Planck couvrant la :numref:`sec_mdl-sdes` et la :numref:`sec_mdl-fokker-planck-probability-flow` ; les auteurs mettent à disposition le PDF complet.

<!--en:bdd1055b-->
- [Stochastic Differential Equations: An Introduction with Applications — Bernt Øksendal](https://link.springer.com/book/10.1007/978-3-642-14394-6) : un ouvrage de référence rigoureux sur le mouvement brownien, l'intégrale d'Itô et la théorie d'existence sous-jacents à la :numref:`sec_mdl-sdes`.

<!--en:cc2b7925-->
- [Numerical Solution of Stochastic Differential Equations — Kloeden & Platen](https://link.springer.com/book/10.1007/978-3-662-12616-5) : la référence classique sur les schémas d'Euler-Maruyama, de Milstein et d'ordre supérieur ainsi que leurs ordres de convergence fort et faible, en complément de la partie simulation de la :numref:`sec_mdl-sdes`.

<!--en:21d945a4-->
- [An Introduction to Flow Matching and Diffusion Models (MIT 6.S184 lecture notes) — Holderrieth & Erives](https://diffusion.csail.mit.edu/docs/lecture-notes.pdf) : des notes de cours autonomes qui établissent les modèles de diffusion et le flow matching à partir des EDS et de l'équation de continuité, en complément de la :numref:`sec_mdl-score-matching-diffusion-flow` et de la :numref:`sec_mdl-flow-matching-transport`.

<!--en:e59c5bd6-->
**Cours et tutoriels**

<!--en:296e4fea-->
- [MIT 6.S184: Generative AI with Stochastic Differential Equations](https://diffusion.csail.mit.edu/) : cours magistraux, diapositives et travaux pratiques construisant un modèle de diffusion à partir des premiers principes selon l'itinéraire allant de la :numref:`sec_mdl-fokker-planck-probability-flow` à la :numref:`sec_mdl-flow-matching-transport`, diffusés sous licence libre.

<!--en:d927865f-->
- [Understanding Diffusion Models: A Unified Perspective — Calvin Luo (2022)](https://arxiv.org/abs/2208.11970) : établit côte à côte les points de vue variationnel et fondé sur le score des modèles de diffusion, en lien avec la :numref:`sec_mdl-score-matching-diffusion-flow`.

<!--en:594ec7b6-->
- [Flow Matching Guide and Code — Lipman et al. (2024)](https://arxiv.org/abs/2412.06264) : un guide de référence détaillé sur le flow matching accompagnant la :numref:`sec_mdl-flow-matching-transport`, associé à la bibliothèque PyTorch [`facebookresearch/flow_matching`](https://github.com/facebookresearch/flow_matching).

<!--en:d63f4e40-->
**Articles fondateurs**

<!--en:c066a683-->
- [Neural Ordinary Differential Equations — Chen et al. (NeurIPS 2018)](https://arxiv.org/abs/1806.07366) : paramètre la dynamique d'un réseau sous forme d'EDO et l'entraîne par la méthode de l'état adjoint, comme à la :numref:`sec_mdl-neural-odes-cnf`.

<!--en:813c7ef8-->
- [Generative Modeling by Estimating Gradients of the Data Distribution — Song & Ermon (NeurIPS 2019)](https://arxiv.org/abs/1907.05600) : génération fondée sur le score combinant score matching par débruitage et échantillonnage de Langevin recuit, en lien avec la :numref:`sec_mdl-score-matching-diffusion-flow`.

<!--en:2265ceb8-->
- [Denoising Diffusion Probabilistic Models — Ho, Jain & Abbeel (NeurIPS 2020)](https://arxiv.org/abs/2006.11239) : la formulation DDPM en temps discret que la :numref:`sec_mdl-score-matching-diffusion-flow` interprète comme une EDS discrétisée.

<!--en:cdc87fc5-->
- [Score-Based Generative Modeling through SDEs — Song et al. (ICLR 2021)](https://arxiv.org/abs/2011.13456) : unifie le score matching et la diffusion sous forme d'EDS directe et rétrograde et introduit l'EDO de flot de probabilité de la :numref:`sec_mdl-fokker-planck-probability-flow`.

<!--en:30f50e8f-->
- [Denoising Diffusion Implicit Models — Song, Meng & Ermon (ICLR 2021)](https://arxiv.org/abs/2010.02502) : l'échantillonneur déterministe DDIM de la :numref:`sec_mdl-score-matching-diffusion-flow`, qui réutilise un modèle DDPM entraîné en réduisant le nombre de pas.

<!--en:4f139db9-->
- [Flow Matching for Generative Modeling — Lipman et al. (ICLR 2023)](https://arxiv.org/abs/2210.02747) : entraînement sans simulation de flots continus par régression de champs de vecteurs conditionnels, correspondant à la méthode de la :numref:`sec_mdl-flow-matching-transport`.

<!--en:b2ee27b6-->
- [Flow Straight and Fast: Rectified Flow — Liu, Gong & Liu (ICLR 2023)](https://arxiv.org/abs/2209.03003) : chemins d'interpolation rectilignes et procédure Reflow pour l'échantillonnage en peu de pas, étudiés à la :numref:`sec_mdl-flow-matching-transport`.

<!--en:959bee44-->
**Blogs et explications visuelles**

<!--en:47132f47-->
- [Generative Modeling by Estimating Gradients of the Data Distribution — Yang Song](https://yang-song.net/blog/2021/score/) : une présentation illustrée par l'auteur reliant score matching, dynamique de Langevin et formulation par EDS de la :numref:`sec_mdl-score-matching-diffusion-flow`.

<!--en:15e13d3e-->
- [What are Diffusion Models ? – Lilian Weng](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) : un panorama des modèles de diffusion allant de DDPM aux EDS de score et au guidage, mis à jour jusqu'en 2024, en complément de la :numref:`sec_mdl-score-matching-diffusion-flow`.

<!--en:de445ead-->
- [Perspectives on Diffusion — Sander Dieleman](https://sander.ai/2023/07/20/perspectives.html) : montre comment un modèle de diffusion est simultanément un débruiteur, un estimateur de score, un solveur d'EDS rétrograde et un flot, conformément au dictionnaire de la :numref:`sec_mdl-score-velocity-dictionary`.

<!--en:b5b5d4a7-->
- [The Annotated Diffusion Model — Hugging Face](https://huggingface.co/blog/annotated-diffusion) : une implémentation PyTorch commentée ligne par ligne de DDPM reliant les mathématiques de la :numref:`sec_mdl-score-matching-diffusion-flow` à du code exécutable.

<!--en:48a210aa-->
[Discussions](https://d2l.discourse.group/t/36870)
