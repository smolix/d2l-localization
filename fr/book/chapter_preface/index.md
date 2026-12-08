<!--en:3c0e38c7-->
# Préface

<!--en:468f88d3-->
## Préface de la deuxième édition

<!--en:4cd42ef5-->
Avec le recul, la première édition semble avoir été écrite dans un autre monde. Le texte, les illustrations et le code étaient produits à la main, les guides de style étaient appliqués avec zèle par les coauteurs et l'ajout d'un nouveau framework exigeait le savoir-faire d'experts talentueux, en l'occurrence Anirudh Dagar (PyTorch et JAX) et Yuan Tang (TensorFlow). À mesure que l'ouvrage dépassait les 1000 pages et attirait des centaines de tickets GitHub, de propositions de fusion (PR) et de commentaires sur Discourse, maintenir l'ensemble à jour est devenu un travail à plein temps. Aussi, lorsque tous les auteurs ont poursuivi leur route vers d'autres horizons, le livre est resté en l'état pendant une demi-décennie. Bon nombre de ses principes fondateurs, tels qu'un code accessible, l'enseignement par l'exemple et le format fondé sur des notebooks, ont résisté à l'épreuve du temps. Ils demeurent aussi actuels qu'en 2020. Environ la moitié de son contenu a bien vieilli, tandis que d'autres parties ont depuis été supplantées par des problèmes, des techniques et des applications bien plus passionnants. Très peu du code, au-delà de l'architecture de la bibliothèque D2L, a particulièrement bien survécu, tant le matériel et l'outillage logiciel associé ont connu des progrès considérables.

<!--en:5da87d86-->
Deux événements survenus en 2026 m'ont poussé à reprendre ce projet et à voir si D2L pouvait être « remis à neuf ». Tout d'abord, j'ai reçu la demande d'un éditeur grec souhaitant savoir si j'accepterais que l'ouvrage soit traduit et imprimé en grec. Cela m'a montré que, même cinq ans après nos dernières améliorations, ce livre conservait suffisamment de valeur pour que quelqu'un veuille en imprimer une véritable nouvelle édition. Ensuite, comme nous l'avons tous constaté avec l'essor rapide de l'IA agentique, les outils d'Anthropic, d'OpenAI et de Google ont rendu infiniment plus aisées des mises à jour et des réparations d'ampleur qui auraient été inabordables auparavant. Ils m'ont permis d'actualiser le code pour les frameworks modernes, d'intégrer les tickets et les PR GitHub en attente, de passer en revue les signalements de bogues et les commentaires sur les fils Discourse, et de vérifier puis corriger la cohérence du code, de la rédaction, des expériences et des mathématiques. La chaîne éditoriale a elle aussi été modernisée : l'ouvrage s'appuie désormais sur [Quarto](https://quarto.org) et [uv](https://docs.astral.sh/uv/), et les forums de discussion sont hébergés sur les propres serveurs de [Discourse](https://d2l.discourse.group). Disposer d'agents m'a également permis de m'assurer que tous les frameworks offrent des performances comparables sur les mêmes problèmes, c'est-à-dire sans plus de régressions liées à une compilation JIT mal employée, à des différences d'initialisation, à des calendriers d'optimisation divergents ou au recours à des graines aléatoires « magiques ». C'est un luxe que nous n'aurions pas pu nous offrir auparavant, mais qui améliore sensiblement la qualité pédagogique en illustrant d'un bout à l'autre les bonnes pratiques propres à chaque framework.

<!--en:5e8f780f-->
Parallèlement à cette refonte de l'infrastructure, le contenu lui-même a profondément évolué. Avec plus de 3000 pages au format PDF, l'ouvrage a dépassé le cadre d'un seul volume et s'organise désormais en parties modulaires. [Fondamentaux](../chapter_basics/index.qmd) développe les bases essentielles de l'apprentissage profond et a été conçu comme un support autonome pour un cours d'introduction. [Sujets avancés](../chapter_advanced/index.qmd) vous conduit au plus près de l'état de l'art dans de nombreux domaines, notamment l'[optimisation](../chapter_optimization/index.qmd), les [modèles à espace d'états](../chapter_recurrent-modern/index.qmd), les [transformeurs](../chapter_transformers/index.qmd), l'[apprentissage par renforcement](../chapter_reinforcement-learning/index.qmd), les [GAN](../chapter_generative-adversarial-networks/index.qmd) et les [modèles de diffusion](../chapter_diffusion-models/index.qmd), sans prétendre épuiser chacun d'eux en profondeur. Une telle exhaustivité serait d'ailleurs impossible face à l'explosion des connaissances dans chacune de ces disciplines. [Mathématiques pour l'apprentissage profond](../chapter_mathematics-for-deep-learning/index.qmd) s'est considérablement étoffé pour couvrir plus largement la [diffusion et les flots](../chapter_mdl-dynamics/index.qmd), la [théorie de l'information](../chapter_mdl-information-theory/index.qmd) et l'[optimisation](../chapter_mdl-optimization/index.qmd). Cette partie peut tout à fait servir de manuel pour un cours d'introduction aux mathématiques du domaine et fournit le socle souvent tenu pour acquis à la lecture d'articles de recherche (ou de certains chapitres de ce livre). Je tiens à exprimer ma gratitude à Rasool Fakoor pour sa contribution aux chapitres sur l'apprentissage par renforcement et la diffusion.

<!--en:2921bcf7-->
Il reste encore beaucoup à accomplir. La partie [Modèles de langage](../chapter_language-models/index.qmd) reste à écrire, et l'ouvrage ne couvre pas encore la vision par ordinateur moderne (la partie Modèles d'images est reprise de la première édition), l'infographie, l'audio, la parole ou l'apprentissage semi-supervisé, pas plus qu'il ne propose un traitement approfondi des agents. Avec un peu de temps, beaucoup de jetons et une bonne dose de relecture critique, ces derniers (les agents) m'aideront à achever le premier (le livre). Cela devrait également permettre de maintenir l'ouvrage à jour au fil des nouvelles découvertes scientifiques et de l'invention de nouvelles techniques.

<!--en:12544c61-->
*Alex Smola, novembre 2026*

<!--en:f8105d57-->
## Préface de la première édition

<!--en:d55e23c5-->
Il y a quelques années à peine, on ne comptait pas encore de légions de chercheurs en apprentissage profond développant des produits et services intelligents au sein des grandes entreprises et des jeunes pousses. Lorsque nous sommes entrés dans ce domaine, l'apprentissage automatique ne faisait pas la une des quotidiens. Nos parents n'avaient aucune idée de ce qu'était l'apprentissage automatique, et encore moins des raisons qui pouvaient nous le faire préférer à une carrière en médecine ou en droit. L'apprentissage automatique était une discipline universitaire exploratoire dont la portée industrielle se limitait à un cercle restreint d'applications concrètes, telles que la reconnaissance vocale et la vision par ordinateur. De surcroît, nombre de ces applications exigeaient tant de connaissances métier qu'on les considérait souvent comme des domaines entièrement distincts dont l'apprentissage automatique n'était qu'un modeste rouage. À cette époque, les réseaux de neurones – précurseurs des méthodes d'apprentissage profond auxquelles ce livre est consacré – passaient généralement pour dépassés.

<!--en:477fd141-->
Pourtant, en l'espace de quelques années seulement, l'apprentissage profond a pris le monde par surprise, propulsant des avancées rapides dans des domaines aussi variés que la vision par ordinateur, le traitement automatique des langues, la reconnaissance automatique de la parole, l'apprentissage par renforcement et l'informatique biomédicale. Plus encore, le succès de l'apprentissage profond sur tant de tâches d'intérêt pratique a même catalysé de nouveaux développements en apprentissage automatique théorique et en statistique. Forts de ces progrès, nous savons désormais concevoir des voitures capables de conduire avec plus d'autonomie que jamais (quoique moins que certaines entreprises ne voudraient vous le faire croire), des systèmes de dialogue qui aident à corriger du code en posant des questions de clarification et des agents logiciels battant les meilleurs joueurs humains du monde à des jeux de plateau tels que le go, un exploit que l'on croyait encore éloigné de plusieurs décennies. D'ores et déjà, ces outils exercent une influence grandissante sur l'industrie et la société, transformant la réalisation cinématographique comme le diagnostic médical et jouant un rôle croissant dans les sciences fondamentales, de l'astrophysique à la modélisation du climat, à la prédiction météorologique et à la biomédecine.

<!--en:7fd586dc-->
*Aston Zhang, Zach Lipton, Mu Li et Alex Smola, 2021*

<!--en:c9dfe567-->
## À propos de cet ouvrage

<!--en:6e4bdc5c-->
Cet ouvrage est le fruit de notre volonté de rendre l'apprentissage profond accessible en vous enseignant au même endroit les *concepts*, le *contexte* et le *code*.

<!--en:bc1c9331-->
### Un support unique alliant code, mathématiques et HTML

<!--en:67f95cfd-->
Pour qu'une technologie informatique déploie tout son potentiel, elle doit être bien comprise, bien documentée et soutenue par des outils mûrs et soigneusement maintenus. Les idées essentielles doivent être clairement dégagées afin de réduire au minimum le temps nécessaire pour former de nouveaux praticiens. Des bibliothèques éprouvées doivent automatiser les tâches courantes, et des exemples de code limpides doivent permettre aux praticiens de modifier, d'appliquer et d'étendre aisément les modèles standard selon leurs besoins.

<!--en:d078b25b-->
Les applications web dynamiques en offrent un parallèle éclairant. Bien que des entreprises telles qu'Amazon aient mis au point avec succès des applications web adossées à des bases de données dès les années 1990, le potentiel plus large de cette technologie au service des entrepreneurs créatifs ne s'est pleinement libéré que lorsque des frameworks web puissants et bien documentés ont vu le jour au cours de la décennie suivante.

<!--en:765e3149-->
Concrétiser le potentiel de l'apprentissage profond soulève des défis particuliers, car la moindre application réunit plusieurs disciplines. Appliquer l'apprentissage profond exige de comprendre simultanément (i) les raisons qui conduisent à formuler un problème d'une certaine manière ; (ii) la forme mathématique d'un modèle donné ; (iii) les algorithmes d'optimisation qui ajustent ce modèle aux données ; (iv) les principes statistiques qui indiquent quand nos modèles sont susceptibles de généraliser à des données inédites, ainsi que les méthodes pratiques permettant de vérifier qu'ils ont effectivement généralisé ; et (v) les techniques d'ingénierie nécessaires pour entraîner efficacement des modèles, déjouer les pièges du calcul numérique et tirer le meilleur parti du matériel disponible. Réunir en un seul lieu l'esprit critique requis pour formuler les problèmes, les mathématiques permettant de les résoudre et les outils logiciels servant à implémenter ces solutions représente un défi considérable. Notre ambition dans ce livre est d'offrir une ressource unifiée qui permette aux futurs praticiens de monter rapidement en compétence.

<!--en:d3a46cea-->
Lorsque nous avons lancé ce projet d'ouvrage, aucune ressource ne parvenait simultanément (i) à rester à jour, (ii) à couvrir l'étendue de l'apprentissage automatique moderne avec une profondeur technique suffisante et (iii) à entrelacer l'exposé rigoureux attendu d'un manuel universitaire avec le code propre et exécutable attendu d'un tutoriel pratique. On trouvait quantité d'exemples de code illustrant l'emploi d'un framework particulier d'apprentissage profond (par exemple des calculs matriciels élémentaires dans TensorFlow) ou l'implémentation d'architectures précises (telles que LeNet, AlexNet ou ResNet) dispersés dans des billets de blog et des dépôts GitHub. Toutefois, ces exemples montraient généralement *comment* implémenter une méthode tout en passant sous silence *pourquoi* certains choix algorithmiques avaient été retenus. Des articles interactifs, comme ceux publiés sur [Distill](http://distill.pub) ou sur des blogs personnels, exploraient visuellement certains sujets choisis, mais n'abordaient que des aspects isolés du domaine et manquaient souvent de code associé. Parallèlement, les manuels d'apprentissage profond déjà parus – tels que l'ouvrage publié par :citet:`Goodfellow.Bengio.Courville.2016`, qui dresse un panorama complet des fondements de l'apprentissage profond – ne reliaient pas leurs développements mathématiques à des implémentations fonctionnelles, laissant souvent le lecteur démuni pour franchir le pas entre la théorie et le code. De surcroît, trop de ressources pédagogiques restaient verrouillées derrière les accès payants de plateformes commerciales de cours.

<!--en:77f09e2d-->
Nous avons donc entrepris de créer une ressource qui (i) soit librement accessible à tous ; (ii) offre une profondeur technique suffisante pour servir de tremplin vers le métier de chercheur ou d'ingénieur en apprentissage automatique appliqué ; (iii) inclue du code exécutable montrant concrètement aux lecteurs *comment* résoudre les problèmes en pratique ; (iv) permette des mises à jour rapides, tant par nous-mêmes que par l'ensemble de la communauté ; et (v) s'accompagne d'un [forum de discussion](https://d2l.discourse.group/c/5) favorisant les échanges interactifs autour des détails techniques et des questions ouvertes.

<!--en:2fdf61b3-->
Ces objectifs entraient souvent en tension. Les équations, les théorèmes et les références bibliographiques s'écrivent et se composent idéalement en LaTeX. Le code s'exprime le plus naturellement en Python. Et les pages web reposent directement sur HTML et JavaScript. Qui plus est, nous souhaitions que le contenu soit tout aussi accessible sous forme de notebooks exécutables, de livre imprimé, de PDF téléchargeable et de site web interactif. Comme aucune chaîne de publication existante ne répondait à l'ensemble de ces exigences, nous avons conçu la nôtre (:numref:`sec_how_to_contribute`). Notre choix s'est porté sur GitHub pour héberger les sources et coordonner les contributions de la communauté ; sur Markdown comme format source unique mêlant prose, équations et code, à partir duquel les notebooks Jupyter sont engendrés automatiquement ; sur Quarto comme moteur de rendu ; et sur Discourse comme plateforme d'échanges. Bien qu'aucun système ne soit parfait, ces choix établissent un équilibre efficace entre des exigences concurrentes. Nous pensons que *Dive into Deep Learning* a été le premier ouvrage publié à l'aide d'une chaîne éditoriale aussi intégrée.

<!--en:27b0d331-->
### Apprentissage par la pratique

<!--en:cdf06e42-->
De nombreux manuels présentent les concepts dans un ordre strictement séquentiel, traitant chaque sujet dans ses moindres détails avant de passer au suivant. Par exemple, le manuel classique rédigé par :citet:`Bishop.2006` approfondit chaque thème à un point tel que le simple fait d'atteindre le chapitre consacré à la régression linéaire demande déjà un investissement non négligeable. Si les spécialistes apprécient précisément cet ouvrage pour son exhaustivité, une telle architecture en limite l'accessibilité comme texte d'initiation pour les débutants.

<!--en:6dc8f980-->
Dans ce livre, nous enseignons la plupart des concepts *au moment opportun*. Autrement dit, vous découvrez les idées nouvelles à l'instant même où elles deviennent nécessaires pour atteindre un objectif concret et pratique. Si nous consacrons un bref chapitre d'ouverture aux prérequis indispensables tels que l'algèbre linéaire et les probabilités – tout en proposant une annexe mathématique complète pour une étude plus poussée –, nous tenons à ce que vous éprouviez la satisfaction d'entraîner votre premier modèle fonctionnel avant de vous préoccuper de développements théoriques plus abstraits.

<!--en:2c6f7130-->
Hormis quelques notebooks préliminaires offrant une initiation accélérée au socle mathématique de base, chaque chapitre suivant introduit un ensemble maîtrisable de notions nouvelles accompagnées d'exemples fonctionnels autonomes sur des jeux de données réels. Cette démarche a posé un défi d'organisation : certains modèles auraient pu logiquement être regroupés dans un même notebook, tandis que d'autres idées s'enseignent mieux en exécutant plusieurs modèles à la suite. Malgré cela, s'en tenir au principe *un exemple fonctionnel, un notebook* présente un avantage pratique majeur : il vous facilite autant que possible le lancement de vos propres projets de recherche ou d'ingénierie en vous appuyant directement sur notre code. Il vous suffit de copier un notebook et de commencer à le modifier.

<!--en:9e130586-->
Tout au long de l'ouvrage, nous entremêlons code exécutable et fondements théoriques selon les besoins. En règle générale, nous préférons mettre un outil entre vos mains avant d'en détailler tous les rouages, quitte à approfondir la théorie une fois que vous l'avez vu à l'œuvre. Ainsi, nous utilisons la *descente de gradient stochastique* pour entraîner nos premiers modèles bien avant d'analyser pourquoi elle se montre si efficace. Cette approche donne rapidement aux praticiens les moyens de résoudre des problèmes, au prix modeste de vous demander de faire confiance en chemin à quelques-uns de nos choix pédagogiques.

<!--en:9087e740-->
Nous enseignons également les concepts fondamentaux de l'apprentissage profond en partant de zéro. Bien souvent, nous soulevons le capot pour examiner dans le détail des mécanismes que les frameworks modernes d'apprentissage profond masquent d'ordinaire à l'utilisateur. C'est particulièrement vrai dans les chapitres fondamentaux, où nous voulons que vous compreniez tout ce qui se déroule à l'intérieur d'une couche, d'une fonction de perte ou d'un optimiseur. Dans ces cas-là, nous présentons régulièrement deux implémentations côte à côte : une première construite de zéro à l'aide des seules opérations tensorielles élémentaires et de la différentiation automatique, puis une seconde version concise écrite avec les API de haut niveau d'un framework d'apprentissage profond. Une fois le fonctionnement interne d'un composant expliqué de bout en bout, nous nous appuyons sur son implémentation de haut niveau dans les chapitres suivants.

<!--en:02bb71cd-->
### Contenu et organisation

<!--en:c15a8c5a-->
L'ouvrage s'ouvre sur trois courts chapitres introductifs : la page :numref:`chap_installation` détaille la mise en place d'un environnement permettant d'exécuter le code, la page :numref:`chap_notation` résume nos conventions mathématiques et la page :numref:`chap_introduction` dresse un panorama de l'apprentissage profond. Le reste du livre s'organise en sept parties, dont les deux parties centrales – Fondamentaux et Sujets avancés – sont cartographiées dans la :numref:`fig_book_org`.

<!--en:eb0b5fab-->
![Organisation de l'ouvrage. Une flèche allant d'un chapitre à un autre signifie que le second s'appuie sur le premier ; la flèche reliant la partie Fondamentaux à la partie Sujets avancés indique que chaque chapitre avancé s'appuie sur les Fondamentaux. Les parties Modèles de langage, Modèles d'images et Grenier ne sont pas représentées.](../img/front-book-org.svg)

<!--en:579bc886-->
![Organisation de l'ouvrage. Une flèche allant d'un chapitre à un autre signifie que le second s'appuie sur le premier ; la flèche reliant la partie Fondamentaux à la partie Sujets avancés indique que chaque chapitre avancé s'appuie sur les Fondamentaux. Les parties Modèles de langage, Modèles d'images et Grenier ne sont pas représentées.](../img/front-book-org-staging.svg)

<!--en:8d86b3f8-->
* **Fondamentaux**.
Au :numref:`chap_preliminaries`, nous vous mettons rapidement à niveau sur les prérequis pratiques de l'apprentissage profond appliqué : stocker et manipuler des données sous forme de tenseurs, calculer automatiquement des dérivées et raisonner sur les probabilités et l'incertitude. Ensuite, le :numref:`chap_regression` et le :numref:`chap_classification` ajustent des modèles linéaires aux données et introduisent les trois ingrédients de base de presque toutes les méthodes de cet ouvrage : un modèle paramétré, une fonction de perte qui mesure ses erreurs et un algorithme d'optimisation qui réduit cette perte. Le :numref:`chap_perceptrons` ajoute des couches cachées afin de construire des réseaux profonds et s'interroge sur les raisons pour lesquelles des modèles dotés d'autant de paramètres parviennent malgré tout à généraliser à de nouvelles données. Le :numref:`chap_computation` aborde alors la mécanique logicielle de l'apprentissage profond : comment assembler des modèles à partir de modules réutilisables, les initialiser, les sauvegarder et les accélérer sur les GPU. Les trois derniers chapitres de cette partie intègrent directement la structure du domaine au sein de l'architecture : les réseaux de neurones convolutifs (CNN) du :numref:`chap_cnn` et du :numref:`chap_modern_cnn` exploitent les symétries spatiales des images, tandis que les modèles séquentiels récurrents du :numref:`chap_rnn` capturent l'ordre séquentiel du texte et des séries temporelles. Il est préférable de lire les cinq premiers chapitres dans l'ordre ; ensuite, les chapitres consacrés aux images et aux séquences peuvent s'aborder indépendamment les uns des autres.

<!--en:bd4cacde-->
* **Sujets avancés**.
Ces chapitres s'appuient sur les bases de la partie Fondamentaux pour développer les architectures et les méthodes d'entraînement employées aujourd'hui à la pointe du domaine. Ils peuvent se lire selon plusieurs parcours, les flèches de la :numref:`fig_book_org` indiquant les dépendances entre chapitres. Là où la partie Fondamentaux traite largement les optimiseurs, les calendriers du taux d'apprentissage et la taille du lot comme des recettes éprouvées, le :numref:`chap_optimization` examine pourquoi ils fonctionnent et comment ils doivent s'adapter lorsque les modèles montent en échelle. Le :numref:`chap_attention` introduit les mécanismes d'*attention*, qui permettent à chaque position d'une séquence d'extraire directement de l'information depuis n'importe quelle autre position, et le :numref:`chap_transformers` empile ces couches pour former les architectures de transformeurs au cœur des grands modèles de langage modernes. Le :numref:`chap_modern_rnn` revisite la récurrence à travers les modèles à espace d'états, qui maintiennent un état de taille fixe tout en s'entraînant en parallèle sur toutes les positions d'une séquence. Le :numref:`chap_performance` analyse ce qui limite la vitesse d'un pas d'entraînement sur un seul GPU comme sur plusieurs GPU, en prenant un transformeur pour fil conducteur. Le :numref:`chap_reinforcement_learning` et le :numref:`chap_deep_rl` passent de l'apprentissage supervisé à des agents apprenant à partir de récompenses par interaction avec un environnement, en commençant par des problèmes tabulaires assez petits pour être résolus exactement avant de passer à l'échelle grâce aux réseaux de neurones. Enfin, le :numref:`chap_gans` et le :numref:`chap_diffusion` s'attaquent à la modélisation générative : synthétiser de nouvelles données soit par un jeu minimax entre un générateur et un discriminateur, soit en apprenant à inverser itérativement un processus de corruption.

<!--en:75dc5fa1-->
* **Modèles de langage et Modèles d'images**.
[La partie Modèles de langage, actuellement en préparation, étendra les méthodes de la partie Sujets avancés aux grands modèles de langage modernes. En attendant que ses chapitres soient prêts, elle accueille les deux chapitres de traitement automatique des langues de la première édition : le préentraînement de plongements lexicaux et de BERT (:numref:`chap_nlp_pretrain`), ainsi que leur application à l'analyse de sentiments et à l'inférence en langage naturel (:numref:`chap_nlp_app`).]{.content-hidden when-profile="staging"}[La partie Modèles de langage, actuellement en préparation, étend les méthodes de la partie Sujets avancés aux grands modèles de langage modernes : encodeurs, plongements et recherche documentaire (:numref:`chap_lm_encoders`), préentraînement (:numref:`chap_lm_pretraining`), réglage fin (:numref:`chap_lm_finetuning`), alignement par préférences et récompenses vérifiables (:numref:`chap_lm_rl`), agents (:numref:`chap_lm_agents`) et service d'inférence efficace (:numref:`chap_lm_serving`).]{.content-visible when-profile="staging"} La partie Modèles d'images (:numref:`chap_cv`) couvre la détection d'objets, la segmentation sémantique et le transfert neuronal de style ; reprise de la première édition, elle doit faire l'objet d'une refonte prochaine.

<!--en:2f126fdd-->
* **Mathématiques pour l'apprentissage profond**.
Cette annexe développe les fondements mathématiques sous-jacents au texte principal. Tandis que les chapitres principaux énoncent chaque résultat mathématique accompagné de son intuition, ils renvoient ici pour les démonstrations complètes, les développements et un éclairage approfondi. Le :numref:`chap_mdl-linear-algebra` traite des projections géométriques, des décompositions spectrales et de la décomposition en valeurs singulières ; le :numref:`chap_mdl-calculus` développe le calcul différentiel à plusieurs variables, les gradients et les mécanismes de la différentiation automatique. Le :numref:`chap_mdl-optimization` établit les garanties théoriques qui expliquent les comportements empiriques observés au :numref:`chap_optimization`, par exemple pourquoi la courbure impose une borne supérieure au taux d'apprentissage. Le :numref:`chap_mdl-probability-statistics` aborde l'estimation statistique, l'inférence bayésienne et les bornes de généralisation ; le :numref:`chap_mdl-information-theory` explique ce que mesure l'entropie croisée et comment comparer des lois de probabilité au moyen de divergences et du transport optimal ; enfin, le :numref:`chap_mdl-dynamics` développe les équations différentielles et les processus stochastiques à l'œuvre derrière les modèles génératifs par diffusion et par flots. Les lecteurs déjà à l'aise avec un thème peuvent en sauter le chapitre ou s'y reporter comme référence ; pour tous les autres, cette annexe a été conçue comme un manuel d'introduction autonome.

<!--en:344d1818-->
* **Outils pour l'apprentissage profond**.
Le :numref:`chap_appendix_tools` présente les pratiques concrètes d'ingénierie : exécuter les notebooks du livre en local ou dans des environnements hébergés dans le nuage, choisir et provisionner du matériel GPU, passer à l'échelle par l'entraînement distribué, déployer des modèles en production et contribuer à cet ouvrage. Il fournit également la documentation de référence de l'API de la bibliothèque `d2l` (:numref:`sec_d2l`).

<!--en:3c985ab8-->
* **Grenier**.
La dernière partie conserve des chapitres issus de la première édition qui ne sont plus activement développés dans celle-ci, consacrés aux processus gaussiens, à l'optimisation des hyperparamètres et aux systèmes de recommandation (du :numref:`chap_gp` au :numref:`chap_recsys`).

<!--en:96104f9f-->
### Code

<!--en:b3a3b264-->
La plupart des sections de cet ouvrage comportent du code exécutable. Nous sommes convaincus que nombre d'intuitions essentielles en apprentissage profond s'acquièrent avant tout par l'expérimentation directe : modifier légèrement le code et observer comment évoluent les résultats. Dans l'idéal, une théorie mathématique englobante nous indiquerait à l'avance le comportement de chaque ajustement architectural ou d'hyperparamètre. En pratique, toutefois, les praticiens de l'apprentissage profond doivent souvent avancer plus vite que la théorie formelle. Malgré des progrès rapides, des explications théoriques complètes de l'efficacité de nombreuses techniques demeurent hors de portée : les mathématiques requises pour caractériser des réseaux fortement non linéaires sont ardues, la généralisation repose fréquemment sur des propriétés structurelles des données réelles qui résistent à une formalisation élémentaire et l'étude théorique systématique des architectures modernes court encore derrière les découvertes empiriques. À mesure que la théorie de l'apprentissage profond mûrira, nous nous réjouissons d'intégrer des éclairages formels plus profonds dans les prochaines éditions de cet ouvrage.

<!--en:c86f10a2-->
Notre code est proposé dans un maximum de quatre frameworks d'apprentissage profond, chacun présenté dans son propre onglet interactif. La partie Fondamentaux et l'annexe Mathématiques pour l'apprentissage profond sont implémentées en PyTorch, JAX, TensorFlow et MXNet, tandis que la partie Sujets avancés est implémentée en PyTorch et JAX. La page :numref:`chap_installation` vous aide à choisir un framework et à configurer un environnement fonctionnel. Chaque notebook commence par une cellule standard d'importations partagées, détaillée à la :numref:`sec_preamble`. Afin de garder le texte concis, nous n'affichons cette cellule de préambule qu'une seule fois à cet endroit, ce qui permet aux sections suivantes d'entrer directement dans le vif du code propre au sujet étudié.

<!--en:bb3d4b26-->
Pour éviter de répéter du code utilitaire d'un chapitre à l'autre, nous rassemblons les fonctions et classes réutilisables dans la bibliothèque légère `d2l`. Tout au long de l'ouvrage, les blocs de code marqués par `#@save` (tels que des fonctions auxiliaires, des classes de base ou des importations standard) sont définis et expliqués une seule fois dans le texte, tout en étant enregistrés dans le paquet `d2l` afin que les chapitres ultérieurs puissent les appeler directement via `d2l`. Un répertoire complet de ces fonctions et classes figure à la :numref:`sec_d2l`. Le noyau indépendant du framework de la bibliothèque `d2l` ne requiert que les importations Python standard suivantes :

<!--en:4b9cff6b-->
Vous lisez l'édition MXNet de cet ouvrage. Les implémentations MXNet sont disponibles pour la partie Fondamentaux et pour l'annexe Mathématiques pour l'apprentissage profond. La partie Sujets avancés, qui s'ouvre avec le :numref:`chap_optimization`, est implémentée en PyTorch et en JAX ; vous pouvez donc basculer vers l'un ou l'autre de ces onglets lors de la lecture des chapitres avancés. Nous exécutons le code MXNet à l'aide de la version MXNet 2.0 figée dans la configuration d'environnement de la page :numref:`chap_installation` ; si vous rencontrez des incompatibilités de versions, veuillez utiliser cet environnement figé. Le moteur MXNet de la bibliothèque `d2l` ajoute les importations suivantes :

<!--en:d3fadea1-->
Vous lisez l'édition PyTorch de cet ouvrage, qui fournit des implémentations pour l'ensemble des chapitres. Nous exécutons le code à l'aide de la version de PyTorch figée dans la configuration d'environnement de la page :numref:`chap_installation`. Comme les frameworks d'apprentissage profond évoluent rapidement, nous vous recommandons d'utiliser cet environnement figé si vous rencontrez la moindre incompatibilité avec une version plus récente. Le moteur PyTorch de la bibliothèque `d2l` ajoute les importations suivantes :

<!--en:6a407cc8-->
Vous lisez l'édition TensorFlow de cet ouvrage. Les implémentations TensorFlow sont disponibles pour la partie Fondamentaux et pour l'annexe Mathématiques pour l'apprentissage profond. La partie Sujets avancés, qui s'ouvre avec le :numref:`chap_optimization`, est implémentée en PyTorch et en JAX ; vous pouvez donc basculer vers l'un ou l'autre de ces onglets lors de la lecture des chapitres avancés. Nous exécutons le code à l'aide de la version de TensorFlow figée dans la configuration d'environnement de la page :numref:`chap_installation` ; comme les frameworks d'apprentissage profond évoluent rapidement, nous vous recommandons d'utiliser cet environnement figé en cas d'incompatibilité avec une version plus récente. Le moteur TensorFlow de la bibliothèque `d2l` ajoute les importations suivantes :

<!--en:25e699d6-->
Vous lisez l'édition JAX de cet ouvrage, qui fournit des implémentations pour la partie Fondamentaux, la partie Sujets avancés et l'annexe Mathématiques pour l'apprentissage profond. JAX fonctionne par transformation de fonctions numériques Python pures, qu'il différentie, compile et vectorise automatiquement. Tout au long du livre, nous définissons les modèles de réseaux de neurones à l'aide du module `nnx` de Flax et les entraînons avec les optimiseurs d'Optax. Nous exécutons le code à l'aide des versions de l'écosystème JAX figées dans la configuration d'environnement de la page :numref:`chap_installation` ; ces bibliothèques évoluant rapidement, nous vous recommandons d'utiliser cet environnement figé en cas d'incompatibilité avec une version plus récente. Le moteur JAX de la bibliothèque `d2l` ajoute les importations suivantes :

<!--en:3b7e757c-->
### Public visé

<!--en:3d43c720-->
Cet ouvrage s'adresse aux étudiants de licence, de master et de doctorat, aux ingénieurs logiciels ainsi qu'aux chercheurs qui souhaitent acquérir une maîtrise solide et pratique de l'apprentissage profond moderne. Comme nous construisons chaque notion depuis la base, aucune connaissance préalable en apprentissage profond ou en apprentissage automatique n'est requise. Expliquer rigoureusement les méthodes de l'apprentissage profond fait appel à la fois aux mathématiques et à la programmation, mais nous ne supposons qu'un bagage élémentaire en algèbre linéaire, en analyse, en probabilités et en Python. Si vous avez besoin de rafraîchir vos connaissances sur l'un de ces prérequis mathématiques – ou si vous désirez explorer la théorie plus en profondeur –, l'annexe [Mathématiques pour l'apprentissage profond](../chapter_mathematics-for-deep-learning/index.qmd) couvre la quasi-totalité des outils mathématiques employés dans ce livre. Dans les chapitres principaux, nous privilégions systématiquement la clarté de l'intuition et les idées directrices plutôt que la généralité mathématique formelle.

<!--en:ab2899ee-->
Si vous souhaitez approfondir encore davantage les fondements mathématiques, nous vous recommandons chaleureusement plusieurs ouvrages classiques : *Linear Analysis*, rédigé par :citet:`Bollobas.1999`, traite en profondeur d'algèbre linéaire et d'analyse fonctionnelle ; *All of Statistics* :cite:`Wasserman.2013` propose une introduction concise et limpide à l'inférence statistique ; enfin, le [manuel](https://www.amazon.com/Introduction-Probability-Chapman-Statistical-Science/dp/1138369918) et le [cours](https://projects.iq.harvard.edu/stat110/home) de probabilités de Joe Blitzstein sont des joyaux pédagogiques. Enfin, si vous débutez en Python, nous vous conseillons de suivre un [tutoriel Python](http://learnpython.org/) interactif avant de plonger dans le code.

<!--en:334b5836-->
### Notebooks, site web, GitHub et forum

<!--en:1cb5fffd-->
Tous les notebooks exécutables de cet ouvrage peuvent être téléchargés depuis le [site D2L.ai](https://d2l.ai) ainsi que depuis notre [dépôt GitHub](https://github.com/smolix/d2l-neu). Nous animons également un forum communautaire actif à l'adresse [d2l.discourse.group](https://d2l.discourse.group/c/5) ; chaque fois que vous vous posez une question sur une section du livre, vous trouverez au bas du notebook correspondant un lien direct vers son fil de discussion.

<!--en:37aeb2c1-->
## Remerciements

<!--en:2ea4ef65-->
Nous sommes redevables aux centaines de contributeurs des éditions anglaise et chinoise, dont les retours précieux ont grandement enrichi cet ouvrage. À l'origine, ce livre a été implémenté avec MXNet comme framework principal. Nous remercions Anirudh Dagar et Yuan Tang d'avoir adapté la majeure partie du premier code MXNet vers PyTorch et TensorFlow respectivement. À partir de juillet 2021, nous avons repensé et réimplémenté cet ouvrage en PyTorch, MXNet et TensorFlow en retenant PyTorch comme framework principal. Nous remercions Anirudh Dagar d'avoir adapté la majeure partie du code PyTorch plus récent vers JAX. Nous remercions également Gaosheng Wu, Liujun Hu, Ge Zhang et Jiehang Xie, de Baidu, d'avoir adapté la majeure partie du code PyTorch récent vers PaddlePaddle pour l'édition chinoise. Nous remercions enfin Shuai Zhang d'avoir intégré la feuille de style LaTeX de l'éditeur à la génération du PDF.

<!--en:5a5a5764-->
Sur GitHub, nous remercions chacun des contributeurs de la première édition d'avoir contribué à l'améliorer au bénéfice de tous. Leurs identifiants GitHub ou leurs noms sont (sans ordre particulier) :
alxnorden, avinashingit, bowen0701, brettkoonce, Chaitanya Prakash Bapat,
cryptonaut, Davide Fiocco, edgarroman, gkutiel, John Mitro, Liang Pu,
Rahul Agarwal, Mohamed Ali Jamaoui, Michael (Stu) Stewart, Mike Müller,
NRauschmayr, Prakhar Srivastav, sad-, sfermigier, Sheng Zha, sundeepteki,
topecongiro, tpdi, vermicelli, Vishaal Kapoor, Vishwesh Ravi Shrimali, YaYaB, Yuhong Chen,
Evgeniy Smirnov, lgov, Simon Corston-Oliver, Igor Dzreyev, Ha Nguyen, pmuens,
Andrei Lukovenko, senorcinco, vfdev-5, dsweet, Mohammad Mahdi Rahimi, Abhishek Gupta,
uwsd, DomKM, Lisa Oakley, Bowen Li, Aarush Ahuja, Prasanth Buddareddygari, brianhendee,
mani2106, mtn, lkevinzc, caojilin, Lakshya, Fiete Lüer, Surbhi Vijayvargeeya,
Muhyun Kim, dennismalmgren, adursun, Anirudh Dagar, liqingnz, Pedro Larroy,
lgov, ati-ozgur, Jun Wu, Matthias Blume, Lin Yuan, geogunow, Josh Gardner,
Maximilian Böther, Rakib Islam, Leonard Lausen, Abhinav Upadhyay, rongruosong,
Steve Sedlmeyer, Ruslan Baratov, Rafael Schlatter, liusy182, Giannis Pappas,
ati-ozgur, qbaza, dchoi77, Adam Gerson, Phuc Le, Mark Atwood, christabella, vn09,
Haibin Lin, jjangga0214, RichyChen, noelo, hansent, Giel Dops, dvincent1337, WhiteD3vil,
Peter Kulits, codypenta, joseppinilla, ahmaurya, karolszk, heytitle, Peter Goetz, rigtorp,
Tiep Vu, sfilip, mlxd, Kale-ab Tessera, Sanjar Adilov, MatteoFerrara, hsneto,
Katarzyna Biesialska, Gregory Bruss, Duy–Thanh Doan, paulaurel, graytowne, Duc Pham,
sl7423, Jaedong Hwang, Yida Wang, cys4, clhm, Jean Kaddour, austinmw, trebeljahr, tbaums,
Cuong V. Nguyen, pavelkomarov, vzlamal, NotAnotherSystem, J-Arun-Mani, jancio, eldarkurtic,
the-great-shazbot, doctorcolossus, gducharme, cclauss, Daniel-Mietchen, hoonose, biagiom,
abhinavsp0730, jonathanhrandall, ysraell, Nodar Okroshiashvili, UgurKap, Jiyang Kang,
StevenJokes, Tomer Kaftan, liweiwp, netyster, ypandya, NishantTharani, heiligerl, SportsTHU,
Hoa Nguyen, manuel-arno-korfmann-webentwicklung, aterzis-personal, nxby, Xiaoting He, Josiah Yoder,
mathresearch, mzz2017, jroberayalas, iluu, ghejc, BSharmi, vkramdev, simonwardjones, LakshKD,
TalNeoran, djliden, Nikhil95, Oren Barkan, guoweis, haozhu233, pratikhack, Yue Ying, tayfununal,
steinsag, charleybeller, Andrew Lumsdaine, Jiekui Zhang, Deepak Pathak, Florian Donhauser, Tim Gates,
Adriaan Tijsseling, Ron Medina, Gaurav Saha, Murat Semerci, Lei Mao, Levi McClenny, Joshua Broyde,
jake221, jonbally, zyhazwraith, Brian Pulfer, Nick Tomasino, Lefan Zhang, Hongshen Yang, Vinney Cavallo,
yuntai, Yuanxiang Zhu, amarazov, pasricha, Ben Greenawald, Shivam Upadhyay, Quanshangze Du, Biswajit Sahoo,
Parthe Pandit, Ishan Kumar, HomunculusK, Lane Schwartz, varadgunjal, Jason Wiener, Armin Gholampoor,
Shreshtha13, eigen-arnav, Hyeonggyu Kim, EmilyOng, Bálint Mucsányi, Chase DuBois, Juntian Tao,
Wenxiang Xu, Lifu Huang, filevich, quake2005, nils-werner, Yiming Li, Marsel Khisamutdinov,
Francesco « Fuma » Fumagalli, Peilin Sun, Vincent Gurgul, qingfengtommy, Janmey Shukla, Mo Shan,
Kaan Sancak, regob, AlexSauer, Gopalakrishna Ramachandra, Tobias Uelwer, Chao Wang, Tian Cao,
Nicolas Corthorn, akash5474, kxxt, zxydi1992, Jacob Britton, Shuangchi He, zhmou, krahets, Jie-Han Chen,
Atishay Garg, Marcel Flygare, adtygan, Nik Vaessen, bolded, Louis Schlessinger, Balaji Varatharajan,
atgctg, Kaixin Li, Victor Barbaros, Riccardo Musto, Elizabeth Ho, azimjonn, Guilherme Miotto, Alessandro Finamore,
Joji Joseph, Anthony Biel, Zeming Zhao, shjustinbaek, gab-chen, nantekoto, Yutaro Nishiyama, Oren Amsalem,
Tian-MaoMao, Amin Allahyar, Gijs van Tulder, Mikhail Berkov, iamorphen, Matthew Caseres, Andrew Walsh,
pggPL, RohanKarthikeyan, Ryan Choi et Likun Lei.

<!--en:0bec82b4-->
Nous remercions Amazon Web Services, et tout particulièrement Wen-Ming Ye, George Karypis, Swami Sivasubramanian, Peter DeSantis, Adam Selipsky et Andrew Jassy, pour leur soutien généreux tout au long de la rédaction de cet ouvrage. Sans le temps mis à notre disposition, les ressources, les échanges avec nos collègues et leurs encouragements constants, ce livre n'aurait pas vu le jour. Lors de la préparation de l'ouvrage en vue de sa parution, Cambridge University Press nous a apporté un accompagnement remarquable. Nous remercions notre éditeur David Tranah pour son aide et son grand professionnalisme.

<!--en:dc84a00f-->
### Contributeurs de la deuxième édition

<!--en:3945e89f-->
Notre reconnaissance va également aux nombreux membres de la communauté qui ont signalé des errata, suggéré des clarifications mathématiques et pédagogiques, corrigé des liens brisés et des bogues dans le code ou soumis des propositions de fusion sur GitHub et sur le forum de discussion au cours des quatre dernières années, parmi lesquels Abhishek Gupta (\@abhishek-gupta2707), Akshaya Bali (\@akshayabali), Alankrit (\@alankrit02), Alexhead (\@Alexhead), Amirhossein (\@amirhosein-mesbah), Andrey (\@v4lproik), Andrii Oriekhov (\@andriyor), Ankit Kumar Singh (\@ankitkumarsingh19091995), Ashwinpathak20 (\@ashwinpathak20), Avinash (\@avinashscs), Baptiste (\@baptiste-pasquier), Basti564 (\@Basti564), Berke (\@berkeoral), Bhavesh Laddagiri (\@bhaveshladdagiri), Bjoernenz (\@bjoernenz), Brian Bartoldson (\@bartoldson), Catalin (\@catalin-sipos), Chaitanya (\@chaitanyab2001), Cuong V. Nguyen (\@ncv), Daniel (\@dakenf), Daniel (\@dani2442), Danishjeet Singh (\@danishjeet), dark_master (\@Dark_Master), Dd3607 (\@Dd3607), Denis Kazakov (\@Denis-Kazakov), Dilip (\@DilipSCU), doc_karl (\@Doc_Karl), DomonkosNagy (\@DomonkosNagy), Dongryeol Lee (\@dongryeol-lee), Dr.rer.nat (\@Dr.rer.nat), Duc (\@nguyenduc1102), Ebad Sayed (\@ebadsayed), Elvis (\@elvisesp), Emmett (\@emmett9001), EnesBerkSak (\@EnesBerkSak), Eurus (\@Eurus-Holmes), Evan (\@evanmiller), Evgenii (\@kaiser179), Fardin (\@fardinabbasi), Fenilgandhi (\@fenilgandhi), Fredrick (\@FriskyFred), Fzyzcjy (\@fzyzcjy), Georgy (\@goshik92), Glenn (\@glennmatlin), GoodMan (\@GoodMan666), Hannes (\@hannesdornbusch), Haocong Wang (\@HaocongWang), HappyB1rd (\@HappyB1rd), Harsh (\@Harsh8604), HenryJia (\@HenryJia), Himanshu (\@himanshurawlani), HyeongjinKim (\@HyeongjinKim), Inaki (\@InakiLPP), James (\@james-Howard), Jayanth (\@jayanthjayanth), Jcbl1 (\@jcbl1), Jiawei He (\@h-jiawei), Jinyang (\@jinyangyuan), Joe (\@joekakone), Jon (\@jontonsoup4), Jonathan (\@JonathanRayner), Juanlu (\@Juanlu001), Juha (\@kamiju), kishan_kc (\@Kishan_KC), L. Jia (\@L.Jia), Legin (\@Legin2022), Lieven (\@lievengovaerts), Lin (\@Lin13579), Lockon (\@Lockon007), Lorenzoh (\@lorenzoh), Luohao (\@luohao-brian), Mahmood (\@mahmood-taghavi), Manimaran (\@Manimaran-T), Marc (\@MarcBresson), Mark (\@Mark1001), Martin (\@mjirik), Matthieu (\@matthieubulte), Mhamed (\@mhamedbenhadj), Michael (\@michael-fonder), Mieszko (\@Mieszko4), Minato (\@Minato-namikaze), Moises (\@moises-b2), MrDiver (\@MrDiver), Noam (\@noamgot), Notplus (\@notplus), OvO (\@OvO), Pan (\@pan-x-c), Phumtawan (\@Phumtawan), Piotrek (\@piotrek-k), prajwal_pitlehra (\@Prajwal_Pitlehra), Qaq (\@qaq), Ranis (\@ranisalt), Robert (\@robert-abc), Saketh (\@sakethram), Sam (\@SamFancher), Satvik (\@Satvik-Garg), Sepehr (\@sepehr-gh), Sepehr (\@sepehrnoey), Shichao (\@shichaoy), Shiva (\@shiva-sankaran), Smsxgz (\@smsxgz), Sravan (\@sravan-s), Stest2012 (\@stest2012), Tirth (\@Tirth27), Tushar (\@tusharmaurya), Verify (\@verify-code), Victor (\@victor-iyi), Wj (\@wj-Mcat), Xinyu (\@xinyu-dev) et Yibo (\@yibotongxue).

<!--en:dcd4d01d-->
Nous remercions en outre les lecteurs suivants pour leur participation active, leurs retours et leurs discussions techniques sur le forum et le dépôt :

<!--en:51702d68-->
Amritansh (\@Amritansh), Angad (\@Angad_Sandhu), anh_tuan_bui (\@Anh_Tuan_Bui), arijit_das (\@Arijit_Das), Artyom (\@artyompal), carlos_arriaga (\@Carlos_Arriaga), Daniel, David (\@d_c), Fan (\@Fan_Gu), Hanker (\@Hanker), Igor (\@igormorgado), Jeet (\@Jeet), Jonathan (\@jonathan-code-r), mahmoud_taha (\@Mahmoud_Taha), Marios (\@marios_g), Mark (\@Mark_Hall), max_ah (\@Max_Ah), Maxe (\@Maxe), Mugen (\@Mugen), Nishant (\@Nishant_Thakur), Porter (\@Porter), Raj (\@Raj), Rling (\@Rling) et Sansui (\@Sansui).

<!--en:dda32b61-->
[Discussions](https://d2l.discourse.group/t/18)

<!--en:db81ad28-->
[Discussions](https://d2l.discourse.group/t/20)

<!--en:dedd2dcd-->
[Discussions](https://d2l.discourse.group/t/186)

<!--en:ef35fe23-->
[Discussions](https://d2l.discourse.group/t/17963)

<!--en:473ac740-->
::: {.slide title="Le socle logiciel de D2L"}

<!--en:e6227312-->
Les notebooks D2L s'appuient sur des importations et des fonctions auxiliaires partagées issues du paquet `d2l`. Les blocs marqués par `#@save` y sont exportés afin que les notebooks suivants puissent se concentrer sur les modèles plutôt que de répéter du code de mise en place. L'en-tête de la bibliothèque se résume à des importations, le module étant lié au nom `d2l` :

<!--en:2cd285c2-->
::: {.slide title="Importations propres à chaque framework"}

<!--en:c01956d1-->
Chaque onglet de moteur importe la bibliothèque tensorielle, les couches de réseaux de neurones, les transformations de données et les utilitaires employés dans tout l'ouvrage. L'espace de noms public `d2l` demeure uniforme tandis que l'implémentation s'adapte à l'onglet choisi.

<!--en:6a7286e9-->
::: {.slide title="Comment lire les notebooks suivants"}

<!--en:7b48f6d3-->
- `#@save` indique que le code intègre la bibliothèque réutilisable `d2l`.

<!--en:761e50f3-->
- `#@tab` signale du code propre à un moteur pour MXNet, PyTorch, TensorFlow ou JAX.

<!--en:1af7d3e0-->
- La plupart des chapitres enseignent des algorithmes ; cette préface précise d'où proviennent les noms et importations partagés.
