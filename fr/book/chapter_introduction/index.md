<!--en:1cfabb9f-->
# Introduction

<!--en:e76b887f-->
Jusqu'à une période récente, presque tous les programmes informatiques avec lesquels vous interagissiez au cours d'une journée ordinaire étaient codés sous la forme d'un ensemble rigide de règles dictant leur comportement. Supposons que nous voulions écrire une application pour faire fonctionner une boutique en ligne. Après quelques heures de réflexion autour d'un tableau blanc, nous pourrions arrêter les grandes lignes d'une architecture fonctionnelle : les utilisateurs interagissent avec la boutique via un navigateur ou une application mobile ; une base de données assure le suivi des stocks, des paniers et des commandes passées ; et, au cœur du système, la *logique métier* énonce les règles associant à chaque événement prévu l'action correspondante. Lorsqu'un client clique pour ajouter un article à son panier, le programme insère une ligne reliant l'identifiant de cet utilisateur à celui du produit. Nous passons en revue les cas limites (que se passe-t-il si quelqu'un valide un panier vide ?), corrigeons quelques bogues lors des tests et mettons le système en production *avant même* d'avoir vu le moindre vrai client. Lorsque vous êtes en mesure de formuler des règles explicites qui fonctionnent $100\%$ du temps, inutile de vous soucier d'apprentissage automatique.

<!--en:55cc3f8d-->
Par chance pour la communauté de l'apprentissage automatique, bien des tâches que nous aimerions automatiser ne se plient pas si aisément à l'ingéniosité humaine. Imaginez revenir devant ce tableau blanc entouré des meilleurs programmeurs que vous connaissiez pour vous attaquer à l'un des problèmes suivants :

<!--en:3ec5ac63-->
* Écrire un programme qui prédit le temps du lendemain à partir de données géographiques, d'images satellitaires et d'une fenêtre glissante d'observations passées.

<!--en:5996621b-->
* Écrire un programme qui reçoit une question rédigée en texte libre et y répond avec justesse, en écrivant et en exécutant du code lorsque la réponse exige un calcul.

<!--en:9f64000b-->
* Écrire un programme qui identifie chaque piéton et chaque véhicule dans une scène de rue et délimite précisément la silhouette de chacun.

<!--en:733eb713-->
* Écrire un programme qui recommande des livres ou des morceaux de musique susceptibles de plaire à un utilisateur, puisés parmi des millions de candidats qu'il n'aurait jamais découverts par lui-même.

<!--en:6f5db7ca-->
* Écrire un programme qui prédit la structure tridimensionnelle dans laquelle se replie une protéine à partir de sa seule séquence d'acides aminés.

<!--en:f002efdf-->
Pour chacune de ces tâches, même des programmeurs d'exception peineraient à rédiger des règles explicites en partant de zéro. Parfois, la régularité sous-jacente évolue au fil du temps, de sorte que tout système performant doit s'adapter en continu. Plus souvent encore, la relation entre entrées et sorties, qu'il s'agisse du lien entre pixels bruts et contours d'objets ou entre séquences d'acides aminés et géométries repliées, dépend de millions d'interactions subtiles dont nous ne savons pas formuler consciemment les règles, alors même que nos yeux et nos oreilles résolvent la tâche sans effort.

<!--en:6691fdac-->
L'*apprentissage automatique* (machine learning) est l'étude des algorithmes qui s'améliorent dans l'accomplissement d'une tâche grâce à l'expérience, typiquement sous la forme de données d'observation ou d'interactions avec un environnement. Tandis qu'une boutique régie par des règles fixes se comporte exactement de la même manière face à son millionième client que face au premier tant qu'un développeur n'en réécrit pas le code, un système d'apprentissage automatique affine son comportement à partir des données. Cet ouvrage enseigne les fondements et la pratique de l'*apprentissage profond* (deep learning) : la famille de méthodes d'apprentissage multicouches qui porte les avancées contemporaines en traitement du langage, en vision, en parole, en sciences et en prise de décision.

<!--en:c49056db-->
## Un exemple introductif

<!--en:b6eafc55-->
Supposons que vous montiez en voiture, lanciez *« Hey Siri »* et demandiez l'itinéraire vers le café le plus proche. En une ou deux secondes, le téléphone s'active, transcrit votre requête, choisit un trajet et estime votre heure d'arrivée. Ce bref échange mobilise déjà plusieurs modèles d'apprentissage automatique.

<!--en:212742dd-->
Arrêtons-nous sur la toute première étape : réagir à un *mot d'activation* (wake word) tel que *« Alexa »*, *« OK Google »* ou *« Hey Siri »* (:numref:`fig_wake_word`). Imaginez-vous assis au calme devant un ordinateur et un éditeur de code, chargé d'écrire de toutes pièces un détecteur de mot d'activation. Chaque seconde, le microphone d'un téléphone enregistre environ $16{,}000$ nombres (ou $44{,}100$ en qualité CD audio), chacun mesurant l'amplitude de la pression acoustique à un instant donné. Quelle règle explicite pourrait associer de façon fiable un tableau d'une seconde contenant $16{,}000$ nombres bruts à $\{\textrm{yes}, \textrm{no}\}$ à travers des voix, des accents, des pièces et des bruits de circulation différents ? Si vous séchez, rassurez-vous : personne ne sait écrire cette règle à la main non plus.

<!--en:67d44c1b-->
![Les deux modèles derrière une requête vocale. Un petit modèle de détection du mot d'activation sur le téléphone écoute en continu et répond oui ou non. Dès qu'il se déclenche, un grand modèle d'assistant hébergé dans un centre de données traite la requête proprement dite. Tous deux sont entraînés selon la même recette.](../img/wake-word.svg)

<!--en:75046faf-->
Voici l'astuce. Même si nous sommes incapables d'énoncer la règle reliant les ondes sonores aux mots, nous savons étiqueter sans effort des exemples par nous-mêmes. Nous pouvons donc constituer un *jeu de données* réunissant des milliers de courts extraits audio associés à des étiquettes indiquant si chaque extrait contient ou non le mot d'activation. Au lieu de coder en dur un détecteur, nous écrivons un programme souple dont le comportement d'entrée-sortie est gouverné par des *paramètres* numériques ajustables, comparables à des boutons de réglage que l'on peut tourner. Une fois les paramètres fixés, ce programme est appelé un *modèle* ; l'ensemble des applications accessibles en tournant les boutons constitue une *famille de modèles* ; et le métaprogramme qui ajuste les boutons à l'aide des données est un *algorithme d'apprentissage*.

<!--en:8a6ee67e-->
Convenablement choisie, une même famille de modèles pourrait reconnaître *« Alexa »* pour un certain réglage de ses boutons et *« Abricot »* pour un autre. Avec des réglages aléatoires, bien entendu, elle ne reconnaît ni l'un ni l'autre. L'*entraînement* est la boucle itérative par laquelle les données guident les paramètres vers des valeurs utiles (:numref:`fig_ml_loop`) :

<!--en:00ab0fb7-->
1. Initialiser aléatoirement les paramètres du modèle, qui part ainsi sans aucune connaissance.

<!--en:af8386a3-->
1. Tirer un échantillon d'exemples du jeu de données (extraits audio associés à leurs étiquettes $\{\textrm{yes}, \textrm{no}\}$).

<!--en:3d939e9d-->
1. Ajuster légèrement les paramètres afin que les prédictions du modèle se rapprochent des étiquettes sur ces exemples.

<!--en:89b61ac8-->
1. Répéter les étapes 2 et 3 jusqu'à ce que les performances cessent de progresser.

<!--en:3d381678-->
![Un processus d'entraînement typique.](../img/ml-loop.svg)

<!--en:cb8cdf62-->
Vous pouvez concevoir ce paradigme comme une *programmation par les données*. Fait remarquable, si l'on revient à la :numref:`fig_wake_word`, c'est exactement cette même recette qui anime les deux extrémités de votre requête vocale : le minuscule détecteur de mot d'activation fonctionnant en continu pour quelques milliwatts sur le téléphone (doté d'une centaine de milliers de paramètres) et l'assistant conversationnel hébergé dans un centre de données (doté de centaines de milliards de paramètres), capable de répondre à des questions ouvertes, de traduire des langues ou de corriger des bogues logiciels.

<!--en:a48d4684-->
## Composants essentiels

<!--en:d1d8ad46-->
Prédire des étiquettes connues à partir d'entrées, comme dans la détection d'un mot d'activation, s'appelle l'*apprentissage supervisé*. À travers l'apprentissage supervisé et tous les autres paradigmes étudiés dans ce livre, quatre ingrédients fondamentaux reviennent systématiquement :

<!--en:d284bd84-->
1. Des **données** à partir desquelles apprendre.

<!--en:afe3a480-->
1. Un **modèle** précisant comment les entrées sont transformées en sorties.

<!--en:51479f24-->
1. Une **fonction objectif** quantifiant la qualité des prédictions du modèle.

<!--en:12867292-->
1. Un **algorithme d'optimisation** ajustant les paramètres du modèle pour améliorer l'objectif.

<!--en:3e600d96-->
### Données

<!--en:3140127f-->
Un jeu de données est une collection d'*exemples* (aussi appelés *points de données*, *observations* ou *échantillons*). Chaque exemple comporte des attributs numériques appelés *caractéristiques* (features, ou encore *entrées* / *covariables*) et, dans les problèmes supervisés, une cible désignée appelée l'*étiquette*.

<!--en:29b09686-->
Il arrive que tous les exemples possèdent le même nombre de caractéristiques, formant alors un vecteur de longueur fixe dont la taille est la *dimension* de l'entrée. Une photographie couleur de $200 \times 200$ pixels contient $200 \times 200 \times 3 = 120{,}000$ valeurs d'intensité lumineuse réparties sur les canaux rouge, vert et bleu ; le dossier d'admission d'un patient à l'hôpital peut rassembler un vecteur fixe de constantes vitales, d'analyses biologiques et de diagnostics afin de prédire la survie à 30 jours. Les vecteurs de taille fixe sont commodes, mais une grande partie du monde réel refuse de tenir dans un cadre rigide. Les photographies du Web présentent toutes sortes de résolutions et de formats, et les avis de clients vont de deux mots (*« quelle horreur ! »*) à plusieurs pages. En pratique, nous découpons le texte en *jetons* (tokens) discrets (mots ou sous-mots) et représentons chaque document comme une séquence de longueur variable d'identifiants de jetons. L'un des atouts majeurs de l'apprentissage profond réside dans l'aisance avec laquelle les architectures modernes traitent directement des images, des signaux audio et des textes de longueur variable.

<!--en:499e4aaa-->
Tant la quantité que la qualité des données comptent. Les réseaux profonds expressifs s'épanouissent à grande échelle : les modèles de langage contemporains sont entraînés sur des corpus de l'ordre de dix billions ($10^{13}$) de jetons, là où des hypothèses simplificatrices rigides peuvent céder la place à une riche structure apprise. Mais le volume ne sauve jamais des données corrompues ou non représentatives (*à données biaisées, résultats biaisés*). Un classifieur de lésions cutanées entraîné exclusivement sur des peaux claires échouera dangereusement sur des peaux foncées, et un outil de tri de candidatures entraîné sur des décisions d'embauche historiques biaisées automatisera involontairement les préjugés du passé sans qu'aucun ingénieur ne l'ait voulu. S'interroger sur ce que couvre un jeu de données, et sur qui il laisse de côté, fait partie intégrante de la conception du système et non d'une réflexion après coup.

<!--en:768d2c33-->
### Modèles

<!--en:e6dd3c3e-->
Un *modèle* est la transformation informatique paramétrée qui convertit des entrées d'un certain type en prédictions d'un autre type. Les modèles d'apprentissage profond enchaînent de bas en haut de nombreuses couches paramétrées alternant transformations linéaires et non linéaires, ce qui donne son nom à l'apprentissage *profond*, et leur échelle s'étend de deux nombres définissant une droite jusqu'aux centaines de milliards de *poids* d'un grand modèle de langage de pointe.

<!--en:b87496fa-->
### Fonctions objectifs

<!--en:98becc78-->
Pour donner un sens mathématique à l'idée de « s'améliorer avec l'expérience », il nous faut une mesure scalaire de l'erreur appelée *fonction objectif* (ou, puisque par convention les valeurs les plus basses sont les meilleures, *fonction de perte*). Pour des cibles numériques continues, la perte de référence est l'*erreur quadratique*, c'est-à-dire le carré de l'écart entre la prédiction et la vérité. En classification, ce qui nous intéresse en définitive est souvent le taux d'erreur (la proportion d'exemples mal classés), mais celui-ci varie de façon discontinue lorsque les paramètres bougent et n'offre donc aucune pente régulière à suivre. Nous minimisons à la place une perte *de substitution* dérivable, le plus souvent l'*entropie croisée*, qui pénalise le modèle dès qu'il attribue une faible probabilité à la vraie classe (:numref:`chap_mdl-information-theory`).

<!--en:c7585c80-->
Point essentiel, ramener la perte à zéro sur les exemples ayant servi à régler les paramètres ne garantit nullement l'exactitude sur de nouvelles entrées. Ce qui importe est la *généralisation* à des exemples inédits. Tout comme un étudiant qui apprend par cœur les annales de l'année précédente peut échouer à un examen final comportant de nouvelles questions, un modèle de grande capacité peut mémoriser les particularités accidentelles de ses exemples d'entraînement : c'est le *surapprentissage* (overfitting). C'est pourquoi nous divisons les données entre un *jeu d'entraînement* servant à ajuster les paramètres et un *jeu de test* mis de côté (complété, en pratique, par un *jeu de validation* dédié à la sélection de modèles) réservé exclusivement à la mesure de la capacité de généralisation du modèle appris.

<!--en:3167aa86-->
### Algorithmes d'optimisation

<!--en:12a2d45d-->
Disposant de données, d'une famille de modèles et d'une fonction de perte, il nous faut un algorithme capable de rechercher de bonnes valeurs de paramètres. Presque tous les modèles de cet ouvrage sont entraînés par des variantes de la *descente de gradient* : à chaque itération, nous calculons comment une infime variation de chaque paramètre modifierait la perte et avançons dans la direction de plus forte décroissance. Comme moyenner ce calcul sur des millions ou des billions d'exemples d'entraînement à chaque pas serait d'une lenteur rédhibitoire, nous l'estimons à chaque mise à jour sur un petit *mini-lot* (minibatch) d'exemples tirés au hasard. Cet algorithme est la *descente de gradient stochastique* (SGD), dont les variantes adaptatives modernes (:numref:`chap_optimization`) entraînent tous les réseaux profonds que nous rencontrerons. Une fois l'entraînement terminé et les poids figés, exécuter le modèle en passe avant sur de nouvelles entrées s'appelle l'*inférence*.

<!--en:0670d7f4-->
## Grandes familles de problèmes d'apprentissage automatique

<!--en:9ea154fa-->
Munis de ces quatre composants, parcourons les principales formulations de problèmes que vous rencontrerez au fil de l'ouvrage.

<!--en:5866c371-->
### Apprentissage supervisé

<!--en:aa1746c8-->
En apprentissage supervisé, un jeu de données formé de paires caractéristique-étiquette enseigne à un algorithme d'apprentissage à produire un modèle associant à de nouvelles entrées des étiquettes prédites (:numref:`fig_supervised_learning`) ou, en termes probabilistes, estimant la loi conditionnelle de l'étiquette sachant les caractéristiques. Un éventail remarquablement vaste de décisions concrètes entre dans ce moule, du diagnostic de tumeurs sur des scanners médicaux à la prévision de la demande électrique de l'heure suivante.

<!--en:3ff881f1-->
![Apprentissage supervisé.](../img/supervised-learning.svg)

<!--en:03dbe744-->
#### Régression

<!--en:be771d9b-->
Chaque fois que la cible est un nombre continu, répondant à la question *combien ?*, la tâche relève de la *régression*. Considérons l'estimation du prix de vente d'un logement à partir de `[square footage, bedrooms, bathrooms, walk-minutes to downtown]` : par exemple `[600, 1, 1, 60]` à Manhattan contre `[3000, 4, 3, 10]` à Pittsburgh. Prédire la durée d'hospitalisation d'un patient, le temps d'une intervention chirurgicale ou les précipitations des six prochaines heures obéit au même schéma. Comme des facteurs non mesurés introduisent toujours de la variabilité, les prédictions tombent rarement pile sur la cible ; minimiser l'erreur quadratique revient, comme nous le verrons, à modéliser ces résidus par un bruit gaussien.

<!--en:d01a300d-->
#### Classification

<!--en:09a4e4fd-->
Chaque fois que la cible est choisie parmi un ensemble discret de catégories, répondant à la question *laquelle ?*, la tâche relève de la *classification* : *binaire* lorsqu'il y a deux classes (`{cat, dog}` ou `{benign, malignant}`) et *multiclasse* au-delà (comme les chiffres `{0, ..., 9}`). Plutôt que d'émettre une étiquette rigide par tout ou rien, les classifieurs produisent une distribution de probabilité sur l'ensemble des classes, exprimant un degré de confiance étalonné ($90\%$ chat, $10\%$ chien) qui se prête à un entraînement régulier par entropie croisée.

<!--en:6064a337-->
Des probabilités ne constituent toutefois pas encore des décisions, car toutes les erreurs n'ont pas du tout le même coût. Supposons que vous aperceviez un champignon dans votre jardin (:numref:`fig_death_cap`) et qu'un classifieur photographique estime à $0.2$ la probabilité qu'il s'agisse d'une amanite phalloïde mortelle ($80\%$ de chances qu'il soit inoffensif).

<!--en:5d69aee3-->
![Amanite phalloïde : ne pas consommer !](../img/death-cap.jpg)

<!--en:9eaef2d4-->
Retenir la classe la plus probable reviendrait à dire *« mangez-le »*, et vous seriez bien imprudent d'obéir. Un dîner savoureux ne vaut pas un risque de $20\%$ d'insuffisance hépatique aiguë : la perte espérée si vous le mangez ($0.2 \times \infty + 0.8 \times 0 = \infty$) écrase le léger regret de jeter un bon champignon ($0.8$). Une décision rationnelle pondère les probabilités prédites par les coûts asymétriques des actions. Ici, cette prudence vous sauve la vie, car la :numref:`fig_death_cap` montre bel et bien une amanite phalloïde.

<!--en:3987a4fa-->
La classification multiclasse s'étend également à de très vastes ensembles d'étiquettes. Au fond, un *modèle de langage* moderne n'est autre qu'un classifieur multiclasse sur un vocabulaire d'environ $100{,}000$ jetons, qui répond de manière répétée à une seule question : *étant donné le texte déjà produit, quel jeton vient ensuite ?* (:numref:`fig_next_token`). Tirer un jeton selon cette distribution, l'ajouter à l'instruction générative (prompt) et recommencer permet d'engendrer jeton par jeton une prose cohérente, des équations ou du code.

<!--en:5d3e8610-->
![La prédiction du jeton suivant vue comme une classification. Étant donné le début du texte, le modèle attribue une probabilité à chaque jeton de son vocabulaire. Sur environ 100 000 classes, les cinq plus probables sont représentées.](../img/intro-next-token.svg)

<!--en:04d35b6f-->
#### Détection, segmentation et étiquetage multiple

<!--en:453454ed-->
La classification à étiquette unique suppose qu'une seule catégorie résume toute l'entrée. Même un classifieur chat-contre-chien quasi parfait se retrouve pris au dépourvu devant une illustration des *Musiciens de Brême* (:numref:`fig_stackedanimals`), montrant un coq perché sur un chat debout sur un chien lui-même juché sur un âne.

<!--en:a502972b-->
![Un âne, un chien, un chat et un coq.](../img/stackedanimals.png)

<!--en:330dde0a-->
Quelle sortie attendons-nous réellement face à une scène complexe ? Si nous cherchons uniquement à savoir *quelles* catégories apparaissent sans nous soucier de leur emplacement, la *classification multi-étiquette* (ou *étiquetage*) prédit une probabilité binaire indépendante pour chaque étiquette candidate (`donkey`, `dog`, `cat`, `rooster`). En vision par ordinateur (:numref:`chap_cv`), nous souhaitons toutefois le plus souvent récupérer aussi la structure spatiale : la *détection d'objets* prédit une boîte englobante et une catégorie pour chaque animal pris individuellement, la *segmentation d'instances* délimite des masques précis au pixel près même là où un animal en recouvre un autre, et les modèles multimodaux vision-langage décrivent directement leur agencement en langue naturelle.

<!--en:ab022012-->
#### Recherche d'information, classement et recommandation

<!--en:d6f582f0-->
En recherche et extraction d'information, l'objectif est d'évaluer des candidats par rapport à une requête afin de placer en tête les éléments les plus pertinents, qu'il s'agisse d'ordonner des pages web ou d'extraire des passages de référence d'un fonds documentaire pour permettre à un modèle de langage d'ancrer ses réponses[\ (:numref:`chap_lm_encoders`)]{.content-visible when-profile="staging"}. Les *systèmes de recommandation* y ajoutent la *personnalisation* : associer des millions de films, de morceaux ou de produits aux goûts de chacun en exploitant à la fois des retours explicites (notes en étoiles) et des signaux implicites (clics, durée de visionnage, pistes passées).

<!--en:addcbf98-->
Des systèmes de recommandation purement prédictifs recèlent des pièges subtils. Les retours d'expérience sont *censurés*, car les utilisateurs notent bien plus volontiers les films qu'ils ont adorés ou détestés que ceux qu'ils ont jugés moyens. Pire encore, les recommandations déployées modifient ce que les utilisateurs voient ensuite, engendrant des *boucles de rétroaction* dans lesquelles les articles populaires accumulent des clics simplement parce qu'ils ont été mis en avant, ce qui pousse un modèle réentraîné à les promouvoir davantage encore.

<!--en:ba4ada25-->
#### Apprentissage sur des séquences

<!--en:13f22608-->
La régression et la classification d'images traitent les entrées successives comme indépendantes : sitôt un exemple évalué, le modèle l'oublie. Or la parole, le texte, la vidéo ou les flux de constantes vitales en soins intensifs sont des *séquences de longueur variable* dont le sens réside dans l'ordre temporel et le contexte à longue portée. Les problèmes *séquence à séquence* transforment une séquence d'entrée en une séquence de sortie dont la longueur et l'alignement peuvent différer considérablement :

<!--en:6ca186f5-->
* **Reconnaissance et synthèse automatiques de la parole.** Une phrase prononcée (:numref:`fig_speech`) s'étend sur des dizaines de milliers d'échantillons audio par seconde pour une poignée seulement de caractères écrits, sans alignement terme à terme entre échantillons et lettres ; la synthèse vocale parcourt cette transformation en sens inverse.

<!--en:154c83e4-->
![Un enregistrement audio et sa transcription, échantillonné 44 100 fois par seconde comme sur un disque compact. Chaque mot prononcé couvre des milliers d'échantillons d'amplitude, de sorte qu'il n'existe pas de correspondance terme à terme entre l'entrée et la sortie.](../img/intro-speech.svg)

<!--en:68973f62-->
* **Traduction automatique et traitement des langues.** Traduire d'une langue à une autre réordonne les propositions de manière non monotone. L'allemand, par exemple, est célèbre pour rejeter les verbes en fin de proposition :

<!--en:fcf027e4-->
Alors qu'il y a dix ans encore la transcription vocale, la traduction, le résumé automatique et le dialogue exigeaient chacun une chaîne de traitement sur mesure, les architectures séquentielles modernes (:numref:`chap_rnn` au :numref:`chap_modern_rnn`) permettent à un unique modèle préentraîné d'assurer l'ensemble de ces tâches.

<!--en:ea7fbd91-->
### Apprentissage non supervisé et apprentissage autosupervisé

<!--en:2eca5a1a-->
Les étiquettes annotées par des humains sont coûteuses et liées à une tâche particulière ; les textes bruts, les images, les enregistrements audio et les mesures scientifiques abondent. L'*apprentissage non supervisé* s'interroge sur la structure que l'on peut extraire des seules données non étiquetées :

<!--en:cd243ed4-->
* **Partitionnement et estimation de sous-espaces :** regrouper des photos ou des comportements d'achat en groupes cohérents sans catégories prédéfinies, ou déterminer des coordonnées de basse dimension (*analyse en composantes principales* et variétés non linéaires) résumant les degrés de liberté essentiels d'observations de grande dimension.

<!--en:42c30caf-->
* **Apprentissage de représentations :** réaliser le plongement de symboles discrets ou d'objets multimodaux sous forme de vecteurs d'un espace euclidien afin que les relations sémantiques deviennent géométriques, ce qu'illustrent classiquement des analogies entre vecteurs telles que `"Rome"` $-$ `"Italy"` $+$ `"France"` $\approx$ `"Paris"`.

<!--en:0a544d15-->
* **Modélisation générative :** tandis qu'un modèle *discriminatif* associe une étiquette à des données de grande dimension (une photo en entrée, `"cat"` en sortie), un modèle *génératif* apprend suffisamment bien la distribution des données pour synthétiser de nouveaux échantillons réalistes (:numref:`fig_discriminative_generative`). À la suite des premières percées réalisées grâce aux *autoencodeurs variationnels* :cite:`Kingma.Welling.2014,rezende2014stochastic`, aux *réseaux antagonistes génératifs* :cite:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` et aux *flots normalisants* :cite:`dinh2014nice,dinh2017density`, les modèles *de diffusion* et de *flow matching* :cite:`sohl2015deep,song2019generative,ho2020denoising,song2021score` engendrent aujourd'hui des images à haute résolution, du son, de la vidéo et des structures moléculaires en apprenant à transformer pas à pas un bruit aléatoire en données structurées.

<!--en:012ecf64-->
![Un modèle discriminatif associe une étiquette à des données ; un modèle génératif associe des données à une description.](../img/intro-generative.svg)

<!--en:33fede0b-->
Plus décisif encore aura été l'*apprentissage autosupervisé*, qui fabrique ses cibles de supervision directement à partir de données non étiquetées : prédire le jeton suivant d'un texte du Web, compléter des mots masqués :cite:`Devlin.Chang.Lee.ea.2018` ou reconstruire des patchs d'image masqués :cite:`he2022masked`. Prédire chaque jeton suivant sur des billions de mots contraint un unique réseau à intérioriser la syntaxe, des connaissances sur le monde, la structure du code et des schémas de raisonnement sans la moindre étiquette manuelle. Entraîner une fois un tel *modèle de base* polyvalent s'appelle le *préentraînement* ; l'adapter ensuite par *réglage fin* (fine-tuning) supervisé, alignement sur les préférences humaines et accès à des outils transforme une même architecture préentraînée en classifieur, en assistant ou en agent autonome de programmation (:numref:`fig_pretrain_adapt`).

<!--en:ed1bdfea-->
![Préentraîner une fois, adapter maintes fois. Un même modèle est préentraîné sur des textes du Web en prédisant le jeton suivant, sans étiquettes. Le réglage fin sur des exemples étiquetés, l'apprentissage à partir de préférences humaines et l'accès à des outils transforment le modèle de base obtenu en classifieur, en assistant ou en agent.](../img/intro-pretrain-adapt.svg)

<!--en:000d2863-->
### Interaction avec un environnement

<!--en:d74bea3c-->
L'apprentissage supervisé et le préentraînement autosupervisé opèrent *hors ligne* : les données sont recueillies une fois dans le monde réel, puis l'apprentissage se déroule en vase clos (:numref:`fig_data_collection`).

<!--en:93f15e40-->
![Collecte de données auprès d'un environnement en vue d'un apprentissage supervisé.](../img/data-collection.svg)

<!--en:7f91dc0a-->
Dès qu'un modèle est déployé dans le monde réel, cependant, cette séparation commode vole en éclats. Les environnements évoluent naturellement avec le temps, et des adversaires ou des utilisateurs réagissent au modèle lui-même. Les expéditeurs de pourriels conçoivent leurs messages expressément pour déjouer le filtre antispam de la veille, provoquant un *décalage de distribution* entre les données d'entraînement et celles rencontrées en production.

<!--en:9debc782-->
### Apprentissage par renforcement et agents

<!--en:7f5906fd-->
Lorsqu'un système doit choisir des *actions* dont les conséquences modifient les états futurs du monde, nous entrons dans le cadre de l'*apprentissage par renforcement* (:numref:`fig_rl-environment`). À chaque pas de temps, un *agent* reçoit une *observation*, choisit une *action* conformément à sa *politique* et perçoit une *récompense* scalaire tandis que l'environnement bascule vers un nouvel état.

<!--en:0ead0ea0-->
![L'interaction entre l'apprentissage par renforcement et un environnement.](../img/rl-environment.svg)

<!--en:a32a08ed-->
L'apprentissage par renforcement profond a d'abord frappé l'imagination du grand public en maîtrisant les jeux Atari directement à partir des pixels :cite:`mnih2015human` et en battant le champion du monde humain de go :cite:`Silver.Huang.Maddison.ea.2016`. Aujourd'hui, il occupe également une place centrale dans le post-entraînement des modèles de langage : les réponses candidates sont évaluées soit par des modèles appris de préférences humaines :cite:`Christiano.Leike.Brown.ea.2017,ouyang2022training`, soit par des vérificateurs automatisés qui exécutent des tests unitaires ou contrôlent des démonstrations mathématiques :cite:`DeepSeekAI.2025`. Doté d'*outils* externes (exécution de commandes système, lecture de fichiers, interrogation de moteurs de recherche) au sein d'une boucle observation-action à plusieurs tours, un modèle de langage devient un *agent* autonome[\ (:numref:`chap_lm_agents`)]{.content-visible when-profile="staging"}.

<!--en:00bf9ce3-->
L'apprentissage par renforcement se heurte à trois difficultés absentes de l'apprentissage supervisé classique : l'*attribution du crédit* (lorsqu'une partie d'échecs s'achève par une victoire ou une défaite au bout de 60 coups, quel coup antérieur mérite les éloges ou le blâme ?), l'*observabilité partielle* (les observations peuvent dissimuler une partie de l'état véritable du monde), et la tension entre *exploitation* (engranger des récompenses grâce à la meilleure stratégie connue) et *exploration* (essayer des actions moins familières susceptibles de s'avérer meilleures). Des cas particuliers féconds apparaissent lorsque l'état complet est observé, comme dans les *processus de décision markoviens*, lorsque les actions ne modifient pas les états futurs, cas des *bandits contextuels*, ou lorsqu'il n'existe aucun état, cas des *bandits manchots à plusieurs bras*.

<!--en:44c050db-->
## Le chemin vers l'apprentissage profond

<!--en:ddfa0db6-->
Si les architectures actuelles sont récentes, l'ambition mathématique d'apprendre à partir de données bruitées plonge ses racines loin dans l'histoire des sciences : le calcul des probabilités de Bernoulli, la méthode des moindres carrés de Legendre et Gauss :cite:`Legendre.1805`, la théorie de l'information de Shannon, la formulation par Turing en 1950 de l'intelligence des machines :cite:`Turing.1950` et l'hypothèse de Hebb sur le renforcement synaptique :cite:`Hebb.1949`. Librement inspirés des circuits biologiques :cite:`McCulloch.Pitts.1943`, les premiers *réseaux de neurones* ont posé deux piliers durables : alterner transformations linéaires et non-linéarités élément par élément à travers un empilement de *couches*, et dériver l'ensemble de la pile de bout en bout grâce à la règle de dérivation en chaîne, procédé connu sous le nom de *rétropropagation du gradient* :cite:`Rumelhart.Hinton.Williams.ea.1988`.

<!--en:cf1c96dc-->
Pourtant, entre 1995 et 2005 environ, les réseaux de neurones ont largement cédé le terrain aux méthodes à noyaux, aux arbres de décision et aux modèles graphiques, qui offraient de meilleures garanties théoriques et s'entraînaient de façon fiable sur de petits jeux de données (les 150 iris de Fisher datant de 1936 figuraient encore régulièrement dans les articles, et les 60 000 chiffres de MNIST passaient pour un jeu « volumineux »). Ce qui a renversé ce verdict, c'est l'explosion sur plusieurs décennies des données numériques issues du Web et de capteurs bon marché, conjuguée au calcul massivement parallèle sur des GPU initialement conçus pour le jeu vidéo (:numref:`tab_intro_decade`). Comme la puissance de calcul a crû bien plus vite que la bande passante ou la capacité mémoire, des réseaux de neurones riches en paramètres entraînés par de multiples passes de SGD par mini-lots ont tiré un parti idéal du matériel, redonnant vie à une tout autre échelle aux idées fondatrices des réseaux convolutifs :cite:`LeCun.Bottou.Bengio.ea.1998`, des récurrences à portes :cite:`Hochreiter.Schmidhuber.1997` et du Q-learning :cite:`Watkins.Dayan.1992`.

<!--en:f067db93-->
:Jeux de données, plus grands modèles entraînés sur ceux-ci et quantité de calcul consacrée à un entraînement, en ordres de grandeur. La taille des jeux de données est exprimée en exemples (fleurs, chiffres, images) ou en jetons.

<!--en:fcb90698-->
|Année|Jeu de données|Plus grand modèle entraîné (paramètres)|Calcul par entraînement (opérations en virgule flottante)|

<!--en:08c499e6-->
|1970|Iris, $10^2$ fleurs|$10^1$|$10^5$|

<!--en:5c703224-->
|1998|MNIST, $10^5$ chiffres manuscrits|$10^5$|$10^{13}$|

<!--en:f280313d-->
|2012|ImageNet, $10^6$ images étiquetées|$10^8$|$10^{18}$|

<!--en:f9bbba85-->
|2020|Texte du Web, $10^{11}$ jetons|$10^{11}$|$10^{23}$|

<!--en:6470e9b6-->
|2025|Texte du Web, $10^{13}$ jetons|$10^{12}$|$10^{26}$|

<!--en:e62ce758-->
Le changement d'échelle brut ne suffisait pas à lui seul ; plusieurs avancées algorithmiques et logicielles ont déverrouillé l'apprentissage profond moderne :

<!--en:b8f6c47f-->
* **Hiérarchies visuelles apprises de bout en bout.** En 2012, AlexNet, un réseau convolutif à huit couches entraîné sur deux GPU grand public, a ramené le taux d'erreur top-5 sur ImageNet d'environ $26\%$ à $15\%$ :cite:`Krizhevsky.Sutskever.Hinton.2012` (bientôt abaissé sous la barre des $3\%$ :cite:`Hu.Shen.Sun.2018`). Des filtres appris directement sur les pixels ont surpassé des décennies de chaînes de vision conçues à la main, épaulés par des techniques de régularisation telles que le *dropout* :cite:`Bishop.1995,Srivastava.Hinton.Krizhevsky.ea.2014`.

<!--en:35007a73-->
* **L'attention et le transformeur.** Les *mécanismes d'attention* :cite:`Bahdanau.Cho.Bengio.2014` ont affranchi les modèles séquentiels de l'obligation de comprimer des entrées arbitrairement longues dans un unique vecteur de taille fixe, agissant à la place comme une consultation adressable par le contenu et apprise par gradient. Construit exclusivement autour de l'attention, le *transformeur* :cite:`Vaswani.Shazeer.Parmar.ea.2017` a unifié la modélisation à travers le langage :cite:`Devlin.Chang.Lee.ea.2018,brown2020language`, la vision :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021,liu2021swin`, la parole :cite:`gulati2020conformer` et la prise de décision :cite:`chen2021decision`.

<!--en:883d4d1b-->
* **Modèles de fondation, alignement et raisonnement.** Le préentraînement par prédiction du jeton suivant sur des corpus à l'échelle du Web :cite:`brown2020language,hoffmann2022training`, suivi de l'alignement sur les préférences :cite:`Christiano.Leike.Brown.ea.2017,ouyang2022training` et de l'apprentissage par renforcement face à des vérificateurs de code et de mathématiques :cite:`DeepSeekAI.2025`, a transformé les modèles de langage en assistants polyvalents et en agents capables de raisonner en plusieurs étapes.

<!--en:bad8b7bc-->
* **Synthèse générative profonde.** L'entraînement antagoniste :cite:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` et le débruitage itératif par *modèles de diffusion* :cite:`sohl2015deep,ho2020denoising,song2021score` ont rendu courante la synthèse photoréaliste d'images, de son et de vidéo à partir de descriptions textuelles :cite:`Rombach.Blattmann.Lorenz.ea.2022,ramesh2022hierarchical,saharia2022photorealistic`.

<!--en:d90bc2f3-->
* **Systèmes distribués et frameworks ouverts.** Les algorithmes d'entraînement distribué coordonnent désormais des milliers d'accélérateurs au sein d'une même exécution, tandis que des frameworks impératifs proches de NumPy dotés de différentiation automatique et de compilation (PyTorch, JAX et TensorFlow) ont condensé en une demi-douzaine de lignes lisibles de Python ce qui représentait en 2014 un devoir de doctorat d'une semaine à Carnegie Mellon.

<!--en:1aadffc1-->
## L'essence de l'apprentissage profond

<!--en:c71bd424-->
Ce qui distingue en définitive l'apprentissage profond des chaînes de traitement classiques, c'est l'*apprentissage de représentations de bout en bout*. Avant 2012, appliquer l'apprentissage automatique à la vision ou à la parole signifiait consacrer des années à concevoir manuellement des extracteurs de caractéristiques propres au domaine, tels que les détecteurs de contours de Canny :cite:`Canny.1987` ou les descripteurs SIFT :cite:`Lowe.2004`, avant de transmettre leurs sorties figées à un classifieur peu profond. L'apprentissage profond remplace toute cette chaîne par des couches différentiables ajustées conjointement en vue de l'objectif final. L'abandon de l'ingénierie manuelle de caractéristiques propres à chaque discipline a également aboli les cloisons entre domaines : des variantes des mêmes architectures fondamentales traduisent aujourd'hui la parole :cite:`Xiong.Wu.Alleva.ea.2018`, prévoient la météo mondiale à dix jours en quelques secondes et prédisent la structure tridimensionnelle de plus de deux cents millions de protéines répertoriées, une percée couronnée par la moitié du prix Nobel de chimie 2024.

<!--en:95e8fd9f-->
Tout aussi frappant est le *passage à l'échelle prévisible* (:numref:`fig_scaling_schematic`). Lorsque la taille du modèle, le volume du jeu de données et le budget de calcul d'entraînement croissent de concert, la perte d'entropie croisée décrit en échelle logarithmique une frontière régulière en loi de puissance :cite:`kaplan2020scaling,hoffmann2022training`. Le passage à l'échelle est ainsi devenu une discipline d'ingénierie quantitative plutôt qu'un pari à l'aveugle, illustrant ce que Rich Sutton (2019) a appelé l'*amère leçon* (bitter lesson) : les méthodes générales d'apprentissage et de recherche qui passent à l'échelle avec la puissance de calcul finissent systématiquement par surpasser les approches bâties autour d'heuristiques humaines codées à la main. Bien entendu, le changement d'échelle ne se conçoit pas tout seul ; élaborer des architectures qui exploitent efficacement la mémoire et le calcul, ainsi que des objectifs qui induisent un comportement fiable, motive les parties Sujets avancés et Modèles de langage de cet ouvrage.

<!--en:93f9240c-->
![Schéma de principe d'une loi d'échelle. Perte en fonction du calcul d'entraînement sur des axes logarithmiques pour des modèles de taille croissante ; chaque modèle finit par plafonner, et l'enveloppe inférieure de la famille, c'est-à-dire le meilleur modèle pour chaque budget, forme une droite. Les axes ne portent que des puissances de dix car la figure est un croquis ; des courbes mesurées figurent dans la :numref:`sec_scaling-laws`.](../img/intro-scaling.svg)

<!--en:b1396687-->
Le déploiement en conditions réelles invite néanmoins à l'humilité. Alors même que des véhicules autonomes opèrent commercialement dans plusieurs villes, l'autonomie complète partout demeure difficile en raison de la *longue traîne* : ces situations de circulation rares, d'une sur un million, sans équivalent proche dans les journaux d'entraînement. Plus largement, les systèmes d'IA ne tiennent ni de la magie ni d'une conscience naissante ; ce sont des modèles statistiques optimisant des objectifs choisis par des humains sur des données finies recueillies par des humains. Lorsque des modèles filtrent des demandes de prêt, épaulent des cliniciens ou automatisent des tâches cognitives courantes, les questions décisives sont concrètes : *qui a choisi l'objectif, que couvraient les données d'entraînement, et comment le système se comporte-t-il face à une entrée extérieure à son expérience ?*

<!--en:00317141-->
Dès l'origine, les progrès de l'apprentissage profond ont été accélérés par une culture de partage ouvert : publication des architectures, diffusion en libre accès des bibliothèques et des poids des modèles, mise à disposition de code reproductible par-delà les frontières entre monde académique et industrie. C'est dans cet esprit que chaque chapitre de ce livre associe directement les fondements mathématiques à des notebooks exécutables. Mettons-nous au travail.

<!--en:30ac03ff-->
## Résumé

<!--en:0fb64fe8-->
L'apprentissage automatique construit des programmes dont le comportement s'améliore grâce aux données et à l'interaction plutôt que par des règles écrites à la main. Toute formulation réunit quatre ingrédients : des données, un modèle paramétré, une fonction objectif (ou fonction de perte) et un algorithme d'optimisation (presque toujours une variante par mini-lots de la descente de gradient stochastique), évalués sur des données mises de côté afin de mesurer la généralisation. À travers l'apprentissage supervisé (régression, classification, perception spatiale structurée, classement et transduction de séquences), le préentraînement non supervisé et autosupervisé, la modélisation générative et l'apprentissage par renforcement, l'apprentissage profond se distingue par sa capacité à apprendre *de bout en bout* des représentations multicouches à partir d'entrées brutes. Porté par des jeux de données à l'échelle du Web, le calcul parallèle sur GPU, des lois d'échelle prévisibles et des frameworks open source de différentiation automatique, un socle unifié d'architectures anime désormais l'IA moderne à travers le langage, la vision, les sciences et les agents autonomes.

<!--en:2294243a-->
## Exercices

<!--en:f0b0f7cd-->
1. **Règles face à l'apprentissage.** Quelles parties du code que vous écrivez actuellement pourraient être « apprises », c'est-à-dire améliorées par apprentissage en déterminant automatiquement des choix de conception présents dans votre programme ? Votre code comporte-t-il des choix heuristiques (tels qu'un seuil réglé à la main ou une règle de priorité) ?
    1. Formulez l'une de ces décisions comme une application reliant des entrées à des sorties, et décrivez une entrée sur laquelle l'heuristique échoue.
    1. Quelles données et quelles étiquettes pourriez-vous recueillir pour apprendre à la place le comportement souhaité, quelle fonction objectif minimiseriez-vous lors de l'entraînement, et comment évalueriez-vous le modèle appris par rapport à l'heuristique ?

<!--en:65eafc15-->
1. **Formulations de problèmes.** Rattachez chacune des tâches ci-dessous à l'une des formulations présentées dans ce chapitre (*régression*, *classification*, *classification multi-étiquette*, *détection d'objets*, *apprentissage séquence à séquence*, *partitionnement* ou *apprentissage par renforcement*), et précisez si le modèle apprend à partir d'une étiquette, d'une récompense ou ni de l'une ni de l'autre :
    1. Estimer le prix de revente d'une voiture d'occasion à partir de son âge, de son kilométrage et de son modèle.
    1. Tracer une boîte englobante et associer une étiquette de catégorie autour de chaque panneau de signalisation sur une image de caméra embarquée.
    1. Attribuer à chaque courriel entrant du service client l'ensemble des gammes de produits, choisies dans une liste fixe, concernées par ce message.
    1. Rédiger en un paragraphe le résumé d'un article de presse.
    1. Regrouper des gènes selon leurs profils d'expression à travers de nombreuses expériences lorsqu'aucun groupe n'est défini à l'avance.
    1. Ajuster le chauffage d'un bâtiment toutes les dix minutes afin de réduire la consommation d'énergie tout en maintenant le confort des pièces, en apprenant uniquement à partir des relevés énergétiques et des signalements d'inconfort qui suivent chaque réglage.

<!--en:b8824945-->
1. **Seuil de décision.** Un classifieur produit la probabilité $p$ qu'un champignon soit une amanite phalloïde. Consommer une amanite phalloïde entraîne une perte $L > 0$, et jeter un champignon comestible entraîne une perte de $1$. Consommer un champignon comestible et jeter une amanite phalloïde n'entraînent aucune perte.
    1. Établissez, en fonction de $L$, le seuil sur $p$ au-dessus duquel jeter le champignon présente une perte espérée inférieure à celle de le consommer.
    1. Calculez ce seuil pour $L = 1$ et pour $L = 1000$, puis comparez chaque seuil à la règle consistant simplement à choisir la classe la plus probable.

<!--en:2ae58ead-->
1. **Algorithmes, données et calcul.** À partir du :numref:`tab_intro_decade`, où $n$ désigne la taille du jeu de données (en exemples ou en jetons), $p$ le nombre de paramètres du plus grand modèle et $c$ le volume de calcul d'un entraînement en opérations en virgule flottante :
    1. Pour chaque ligne, calculez le nombre de paramètres par donnée $p/n$ et le volume de calcul par paramètre $c/p$, puis décrivez l'évolution de ces rapports entre 1970 et 2025.
    1. Un transformeur dense qui traite chaque jeton une seule fois effectue environ $6p$ opérations par jeton ($2p$ lors de la passe avant et $4p$ lors de la passe arrière), soit environ $6pn$ opérations par passe sur les données. Confrontez cette estimation aux lignes 2020 et 2025, et expliquez pourquoi elle sous-estime de plusieurs ordres de grandeur la ligne ImageNet de 2012 (un réseau convolutif entraîné sur environ 90 passes d'images).
    1. Une méthode comparant chaque paire d'exemples d'entraînement (comme le font les méthodes à noyaux exactes) stocke une matrice $n \times n$ et requiert un nombre d'opérations de l'ordre de $n^2$. Pour chaque ligne, calculez la mémoire nécessaire pour stocker une matrice $n \times n$ à raison de 4 octets par élément, identifiez la première ligne pour laquelle cette matrice ne tient plus dans un téraoctet ($10^{12}$ octets), et expliquez pourquoi ces tendances ont favorisé les réseaux de neurones profonds.

<!--en:e37e9ae4-->
1. **Entraînement de bout en bout.** Considérez un système d'aide à la conduite composé de trois étages : un réseau de perception entraîné à étiqueter chaque pixel de la caméra comme véhicule, piéton ou arrière-plan (évalué selon la proportion de pixels mal étiquetés), suivi d'un planificateur de trajectoire et d'un contrôleur réglés à la main.
    1. Décrivez une erreur d'étiquetage de pixels du réseau de perception qui modifie à peine la proportion globale de pixels mal classés mais conduit le planificateur à choisir une trajectoire dangereuse.
    1. Si le planificateur et le contrôleur étaient eux aussi des réseaux de neurones entraînés conjointement de bout en bout avec le réseau de perception, quelles données et quel objectif unique faudrait-il réunir, et pourquoi des ingénieurs peuvent-ils malgré tout préférer conserver des étages modulaires ?

<!--en:5d56df07-->
1. **Prédiction du jeton suivant et préentraînement.** Considérez un modèle de langage doté d'un vocabulaire de $100{,}000$ jetons préentraîné sur des textes du Web.
    1. Précisez la formulation du problème, l'entrée, la sortie et la fonction de perte dans la terminologie de ce chapitre, et expliquez pourquoi aucun étiquetage manuel n'a été nécessaire.
    1. Indiquez une tâche que le modèle peut accomplir à l'issue du seul préentraînement, ainsi qu'une tâche qui exige un réglage fin ultérieur ou un alignement sur les préférences.

<!--en:7a69672a-->
1. **Boucles de rétroaction dans les systèmes de recommandation.** Supposons qu'un système de recommandation soit entraîné sur les clics de l'année écoulée, déployé pendant un an, puis réentraîné sur les clics recueillis au cours de cette année de déploiement.
    1. Expliquez en quoi les nouvelles données d'entraînement diffèrent d'un échantillon sans biais des préférences des utilisateurs, en donnant un exemple d'article que ces données surestimeront et un exemple d'article qu'elles sous-estimeront.
    1. Proposez une expérience en ligne durant l'année de déploiement permettant de détecter et de mesurer cette boucle de rétroaction.

<!--en:50fa08d5-->
[Discussions](https://d2l.discourse.group/t/22)
