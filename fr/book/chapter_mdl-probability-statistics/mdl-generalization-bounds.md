<!--en:aa79663f-->
# Convergence uniforme et généralisation

<!--en:5367ada9-->
La section précédente a montré comment assortir d'une barre d'erreur une moyenne calculée à partir de données. Un classifieur évalué sur 10 000 images mises de côté présente une erreur réelle située à moins d'environ 1,4 point de pourcentage de son erreur de test, au niveau de confiance de 95 %. Cette garantie repose sur une condition facile à négliger : le classifieur doit être fixé *avant* le tirage des images de test. En pratique, nous procédons rarement ainsi. Nous entraînons de nombreuses configurations, examinons leurs scores de validation et retenons la meilleure. Le score que nous annonçons appartient au vainqueur d'un concours, et ce vainqueur est en partie la configuration qui a eu le plus de chance sur l'échantillon.

<!--en:e3a4c85d-->
Le :numref:`chap_classification_generalization` a introduit ce problème ainsi que le remède proposé par Vapnik et Chervonenkis :cite:`Vapnik.Chervonenkis.1971` : exiger une garantie valable simultanément pour toutes les fonctions candidates, de manière à couvrir d'office celle que l'algorithme d'apprentissage sélectionnera. Lorsque la liste de candidats est finie, la borne ne s'élargit qu'avec le logarithme du nombre de candidats. Nous rappelons brièvement ici ce résultat pour les classes finies et l'accompagnons d'une expérience concrète qui montre à quel point la chance offre de marge de sélection : lancez 100 fois chacune de 1000 pièces équilibrées et gardez celle qui a donné le plus de faces. Combien de faces affiche-t-elle ?

<!--en:54d68adb-->
Le cœur de cette section réside toutefois dans les classes infinies de fonctions que nous entraînons réellement. Pour celles-ci, une idée plus récente mesure la richesse d'une classe par son aptitude à ajuster de pures étiquettes tirées à pile ou face : sa *complexité de Rademacher* (Rademacher complexity). Cette mesure explique pourquoi la capacité d'un modèle linéaire dépend de la norme de ses poids plutôt que du nombre de ses paramètres, et révèle aussi où la convergence uniforme atteint sa limite : devant des modèles assez souples pour ajuster des étiquettes aléatoires, tels les réseaux profonds étudiés dans le corps du livre. Dans la dernière partie, nous reprenons l'expérience de double descente de la :numref:`subsec_double_descent` sur un modèle suffisamment simple pour que chaque rouage du mécanisme se calcule sous forme analytique fermée.

<!--en:0024ab22-->
## Convergence uniforme

<!--en:0d42aa0c-->
Évaluer un modèle fixe sur un jeu de test et entraîner un algorithme d'apprentissage ne diffèrent que par l'ordre de deux opérations : choisir la fonction et tirer l'échantillon. Nous mesurons ici à quel point l'inversion de cet ordre fausse le score, et combien de données supplémentaires il nous faut dès lors que le choix dépend de l'échantillon.

<!--en:e2cfd7e7-->
### La meilleure d'un grand nombre de pièces

<!--en:60c5decf-->
Formulons d'abord la garantie relative à une fonction unique avec les notations que nous emploierons tout au long de cette section. Un échantillon $S=\{(\mathbf x_1,y_1),\ldots,(\mathbf x_n,y_n)\}$ est constitué de $n$ tirages indépendants issus d'une distribution inconnue, et une fonction de perte $\ell$ à valeurs dans $[0,1]$ évalue chaque prédiction, par exemple la perte 0-1, qui vaut $1$ en cas d'erreur et $0$ sinon.

<!--en:43122124-->
Le *risque empirique* d'une fonction $f$ est sa perte moyenne sur l'échantillon, $\hat R(f)=\frac1n\sum_{i=1}^n\ell(f(\mathbf x_i),y_i)$, tandis que son *risque* est son espérance de perte sur un nouveau tirage, $R(f)=\mathbb{E}[\ell(f(\mathbf x),y)]$. (Pour la perte 0-1, il s'agit de l'erreur empirique $\epsilon_\mathcal{S}(f)$ et de l'erreur réelle $\epsilon(f)$ du texte principal.) Lorsque $f$ est fixée avant le tirage de $S$, $\hat R(f)$ est la moyenne de $n$ termes indépendants dans $[0,1]$ d'espérance $R(f)$. L'inégalité de Hoeffding (:numref:`sec_mdl-concentration-generalization`) majore donc $P(|\hat R(f)-R(f)|\ge t)$ par $2e^{-2nt^2}$. En fixant cette probabilité d'échec à $\delta=0.05$ et en résolvant en $t$, on obtient la demi-largeur $\sqrt{\log(2/\delta)/(2n)}$, appelée rayon de Hoeffding dans le texte principal. Pour $n=10{,}000$, cela donne $0.0136$, soit les 1,4 point de pourcentage cités plus haut.

<!--en:650361e3-->
Un algorithme d'apprentissage inverse l'ordre des opérations. Il parcourt une classe $\mathcal F$ de fonctions et renvoie le prédicteur $\hat f$ qui présente le plus petit risque empirique $\hat R$ sur l'échantillon observé. Chaque $\hat R(f)$ fluctue autour de son risque réel $R(f)$, et l'apprenant retient naturellement une fonction dont la fluctuation aléatoire s'est trouvée favorable. Comme $\hat R(\hat f)$ est le minimum d'un grand nombre de quantités fluctuantes, une inégalité valable individuellement pour chaque fonction fixe $f$ ne le couvre plus.

<!--en:431042e8-->
Notre expérience de lancers de pièces montre toute l'ampleur que peut prendre cet effet de sélection. Supposons que nous lancions $m=100$ fois chacune de $k=1{,}000$ pièces équilibrées. Pour une seule pièce désignée à l'avance, l'inégalité de Hoeffding au seuil $\delta=0.05$ autorise un écart de $\sqrt{\log 40/200}=0.136$ sur la proportion de faces, de sorte que cette pièce tombe entre 37 et 63 faces avec une probabilité d'au moins 95 % (la probabilité exacte vaut 99,3 %). La meilleure des 1000 pièces ne bénéficie d'aucune garantie semblable. Répétons l'expérience 2000 fois et mesurons jusqu'où s'écarte la pièce gagnante et à quelle fréquence elle s'échappe de la bande associée à une pièce unique.

<!--en:b11c94e4-->
Lors d'une réalisation typique, la meilleure pièce affiche 66 faces, et neuf fois sur dix elle tombe entre 64 et 69 faces. Elle sort de la bande d'une pièce unique dans 96 % à 97 % des essais : une garantie valable pour toute pièce désignée à l'avance échoue donc presque à chaque coup pour la pièce choisie après coup. Aucune de ces pièces n'est truquée. La gagnante s'écarte de 16 points de pourcentage simplement parce que nous avons inspecté 1000 fluctuations aléatoires et conservé la plus grande.

<!--en:da2dd7ac-->
La :numref:`fig_mdl-gen-best-of-many` en rend la raison manifeste. N'importe quelle pièce prise isolément franchit le bord supérieur de la bande avec la probabilité $0.0033$, événement rare en soi ; parmi 1000 pièces, en revanche, on s'attend à ce qu'environ $3.3$ le fassent. Une queue de distribution qu'une seule pièce n'atteint presque jamais se peuple abondamment dès que l'on lance un millier de pièces.

<!--en:f40b6f2c-->
![Histogramme attendu de la proportion de faces pour 1000 pièces équilibrées lancées 100 fois chacune, représenté en échelle logarithmique. Bien que la bande de Hoeffding à 95 % pour une pièce unique couvre 99 % des pièces, on attend environ 3,3 pièces au-dessus de son bord supérieur, et la meilleure pièce se situe typiquement près de 0,66. La bande plus large obtenue par borne de l'union sur l'ensemble des 1000 pièces couvre bien la meilleure pièce.](../img/mdl-prob-gen-best-of-many.svg)

<!--en:d5b4d039-->
La sélection de modèle sur un jeu de validation reproduit exactement la même expérience sous d'autres noms : chaque configuration est une pièce, et chaque exemple de validation est un lancer. Les configurations évaluées en validation partagent les mêmes exemples et ont des erreurs réelles distinctes, contrairement à nos pièces équilibrées indépendantes, mais la borne que nous établissons maintenant n'exige ni indépendance entre candidats ni égalité des moyennes.

<!--en:1b67ed81-->
Comment obtenir dès lors une garantie qui couvre encore la fonction retenue ? Supposons que le plus grand écart sur l'ensemble de la classe,

<!--en:a8287891-->
soit au plus égal à $t$. Alors le risque empirique de chaque fonction demeure à moins de $t$ de son risque réel, et il en va en particulier ainsi pour la fonction choisie par l'algorithme d'apprentissage. Les majorations de ce supremum s'appellent des bornes de *convergence uniforme* :cite:`Vapnik.Chervonenkis.1971`. Choisir après avoir vu les données redevient sûr dès lors que la garantie couvre simultanément tous les candidats avant l'arrivée des données, puisque quel que soit le candidat retenu, il est déjà couvert (:numref:`fig_mdl-gen-uniform-sup`).

<!--en:19bf688f-->
![Convergence uniforme. Le risque empirique $\hat R(f)$ (en orange) reste à une distance au plus $t$ du risque réel $R(f)$ (en bleu) simultanément pour toutes les fonctions de la classe. L'algorithme d'apprentissage choisit le minimiseur $\hat f$ du risque empirique, situé dans un creux sous le risque réel. La bande couvrant également cette fonction, on a $R(\hat f)\le\hat R(\hat f)+t$.](../img/mdl-prob-gen-uniform-sup.svg)

<!--en:3af55a6f-->
### Classes finies et borne de l'union

<!--en:7ff93c45-->
Le cadre le plus simple est celui d'une liste finie de candidats fixée à l'avance, telle une grille prédéfinie de configurations d'hyperparamètres. Dans ce cas, le texte principal a déjà énoncé le résultat au :numref:`chap_classification_generalization`, et sa démonstration tient en deux lignes. L'inégalité de Hoeffding majore par $2e^{-2nt^2}$ la probabilité qu'une fonction fixe $f$ s'écarte d'au moins $t$. En appliquant la borne de l'union (:numref:`sec_mdl-concentration-generalization`) à l'ensemble des $|\mathcal F|$ candidats, la probabilité que *l'un quelconque* d'entre eux s'écarte d'au moins $t$ est majorée par $2|\mathcal F|e^{-2nt^2}$. En égalant cette probabilité totale d'échec à $\delta$ et en résolvant en $t$, nous obtenons notre premier théorème de convergence uniforme : pour une perte à valeurs dans $[0,1]$ et un échantillon i.i.d. de taille $n$, avec probabilité d'au moins $1-\delta$,

<!--en:77248975-->
Comparé à l'évaluation d'une seule fonction fixe, le choix parmi $|\mathcal F|$ candidats ajoute simplement $\log|\mathcal F|$ sous la racine carrée, et rien de plus.

<!--en:c8457aa8-->
Sur notre expérience de pièces, poser $|\mathcal F|=1{,}000$ et $n=100$ donne une demi-largeur égale à $\sqrt{\log(2{,}000/0.05)/200}=0.230$, de sorte qu'avec une probabilité d'au moins 95 % chaque pièce, gagnante comprise, tombe entre 27 et 73 faces. La borne est certes prudente : la probabilité exacte qu'au moins une pièce sorte de l'intervalle de 27 à 73 faces vaut environ 0,17 %, bien en deçà du budget de 5 %. La quasi-totalité de ce relâchement d'un facteur 30 provient de l'inégalité de Hoeffding appliquée à une seule pièce, qui quitte cette plage avec une probabilité de $1.7\times10^{-6}$ là où Hoeffding autorise $5\times10^{-5}$ ; la borne de l'union elle-même est presque optimale pour des événements rares indépendants. Prudente ou non, cette bande est valide, alors que celle d'une pièce unique ne l'était pas.

<!--en:f5523c2f-->
Pour un jeu de validation de 10 000 exemples, le texte principal relève les demi-largeurs obtenues : $0.014$ pour une seule fonction et $0.030$ pour un million. Résoudre l':eqref:`eq_mdl-finite-class` par rapport à la taille d'échantillon $n$ rend le coût de l'exploration plus transparent :

<!--en:387316c5-->
Chaque unité supplémentaire de $\log|\mathcal F|$ exige $1/(2t^2)$ exemples de plus. Pour une tolérance $t=0.01$, doubler le nombre de modèles candidats coûte $\log 2/(2\cdot 10^{-4})\approx3{,}500$ exemples de validation supplémentaires.

<!--en:c5452f15-->
Cette dépendance logarithmique est un cadeau direct de la queue exponentielle de Hoeffding. Si nous avions utilisé à la place l'inégalité de Tchebychev (en notant qu'une perte à valeurs dans $[0,1]$ a une variance d'au plus $\tfrac14$), la même borne de l'union aurait donné $t=\sqrt{|\mathcal F|/(4n\delta)}$. Pour 2000 configurations sur 10 000 exemples au seuil $\delta=0.05$, Tchebychev donne $t=1$, couvrant toute l'étendue de la perte sans rien nous apprendre, tandis que Hoeffding donne $t=0.024$.

<!--en:a950a4c0-->
La démonstration repose dès sa toute première ligne sur une hypothèse cruciale : la classe de candidats $\mathcal F$ doit être fixée avant le tirage de l'échantillon. Le classement public d'un banc d'essai viole cette hypothèse chaque fois qu'une nouvelle soumission est choisie après examen des scores de test des soumissions précédentes :cite:`Dwork.Feldman.Hardt.ea.2015`. Dès lors que les candidats s'adaptent au jeu d'évaluation, la garantie d'erreur se dégrade d'un ordre $\sqrt{\log k/n}$ pour $k$ candidats fixes à un ordre $\sqrt{k/n}$ pour un vote majoritaire adaptatif construit à partir de $k$ prédicteurs aléatoires (exercice :exref:`ex_mdl-concentration-generalization-leaderboard-attack`).

<!--en:8376d04b-->
## Complexité de Rademacher

<!--en:975406ed-->
Les classes de fonctions que nous entraînons en pratique sont infinies. Chaque vecteur de poids $\mathbf w\in\mathbb{R}^d$ définit un classifieur linéaire distinct, et une borne de l'union sur une infinité d'événements est triviale. La théorie classique de l'apprentissage contourne cette difficulté soit en approchant la classe par un nombre fini de représentants (nombres de recouvrement), soit en comptant combien d'étiquetages distincts elle peut réaliser sur $n$ points (la dimension VC, esquissée dans le :numref:`chap_classification_generalization`). Nous adoptons ici une approche plus directe :cite:`Bartlett.Mendelson.2002`, qui pose une question opérationnelle que tout praticien peut tester : dans quelle mesure la classe peut-elle s'ajuster à du bruit pur ?

<!--en:893148e5-->
Les deux résultats centraux de cette section figurent dans cette partie : le théorème de convergence uniforme (:eqref:`eq_mdl-rademacher-bound`) et la borne de complexité $Br/\sqrt n$ pour les modèles linéaires bornés en norme (:eqref:`eq_mdl-linear-rademacher`). L'unique étape subtile réside dans l'argument de symétrisation au cœur de la démonstration du premier.

<!--en:eebb0e93-->
### Corrélation avec des signes aléatoires

<!--en:6db7a048-->
Si une classe de fonctions peut s'ajuster à des étiquettes dépourvues de tout signal, elle peut tout aussi aisément s'ajuster au bruit présent dans de vraies étiquettes, et son risque empirique ne nous renseigne alors guère sur son risque réel. Pour tester la capacité d'une classe à mémoriser du bruit, nous lui soumettons des étiquettes aléatoires fictives. Soient $\varepsilon_1,\ldots,\varepsilon_n$ des signes aléatoires équilibrés et indépendants, prenant chacun la valeur $+1$ ou $-1$ avec probabilité $\tfrac12$ ; on les appelle *variables de Rademacher* (Rademacher variables). Pour un vecteur de signes donné $\boldsymbol\varepsilon$, la moyenne $\frac1n\sum_i\varepsilon_if(\mathbf x_i)$ mesure le degré de corrélation de $f$ avec ces signes sur l'échantillon, et le supremum sur $f\in\mathcal F$ mesure la meilleure corrélation que la classe puisse atteindre.

<!--en:3d9f4acc-->
**Définition.** La *complexité de Rademacher empirique* d'une classe $\mathcal F$ de fonctions à valeurs réelles sur les points d'échantillon $S=(\mathbf x_1,\ldots,\mathbf x_n)$ est l'espérance de la meilleure corrélation que la classe atteint avec des signes aléatoires,

<!--en:7e4707d5-->
et sa *complexité de Rademacher* $\mathfrak R_n(\mathcal F)=\mathbb{E}_S[\widehat{\mathfrak R}_S(\mathcal F)]$ est la moyenne de cette quantité sur des échantillons aléatoires de taille $n$.

<!--en:4ae16202-->
Une classe capable d'épouser n'importe quelle configuration de signes obtient un score élevé, tandis qu'une classe disposant de peu de liberté obtient un score proche de zéro. Le plafond exact dépend de l'image des fonctions. Si toute fonction $f\in\mathcal F$ prend ses valeurs dans $[-1,1]$, alors chaque corrélation vaut au plus $1$, et la classe de *toutes* les fonctions à valeurs dans $[-1,1]$ atteint $1$ sur des points distincts en posant $f(\mathbf x_i)=\varepsilon_i$ pour chaque configuration de signes. Pour une classe à valeurs dans $[0,1]$, la complexité maximale possible vaut $\tfrac12$ : le meilleur choix fixe $f(\mathbf x_i)=1$ partout où $\varepsilon_i=+1$ et $0$ ailleurs, ce qui donne la proportion de signes positifs, dont la moyenne vaut $\tfrac12$. Une classe non bornée, telle que les fonctions linéaires que nous étudierons sous peu, ne connaît pas un tel plafond : si elle peut interpoler toutes les configurations de signes sur l'échantillon, sa complexité est au moins égale à $1$, et peut être plus grande encore.

<!--en:65c2aae9-->
Pour fixer les ordres de grandeur, considérons la classe non triviale la plus simple : les deux fonctions constantes $\{+1,-1\}$. Sa meilleure corrélation avec un vecteur de signes vaut $\max(\bar\varepsilon,-\bar\varepsilon)=|\bar\varepsilon|$, où $\bar\varepsilon$ désigne la moyenne empirique des signes. Pour $n=2$, les quatre configurations équiprobables $(+,+),(+,-),(-,+),(-,-)$ donnent $|\bar\varepsilon|=1,0,0,1$, d'où $\widehat{\mathfrak R}_S=\tfrac12$. Pour $n=4$, la somme des signes vaut $\pm4$ avec probabilité $\tfrac2{16}$, $\pm2$ avec probabilité $\tfrac8{16}$ et $0$ sinon, ce qui donne $\widehat{\mathfrak R}_S=\tfrac38$. Lorsque $n$ est grand, $\bar\varepsilon$ suit approximativement une loi normale de moyenne $0$ et de variance $1/n$, de sorte que $\widehat{\mathfrak R}_S\approx\sqrt{2/(\pi n)}$ ; pour $n=100$, la valeur exacte est $0.0796$, contre $0.0798$ par l'approximation normale. Même une classe réduite à deux fonctions présente une corrélation avec le bruit d'ordre $1/\sqrt n$, tout simplement parce que la moyenne de $n$ signes aléatoires fluctue à cette échelle. En revanche, un singleton $\{f\}$ a une complexité égale à $0$ : en l'absence de tout choix, $\mathbb{E}[\frac1n\sum_i\varepsilon_if(\mathbf x_i)]=0$.

<!--en:f47f10d7-->
Pour une classe linéaire, la meilleure corrélation admet une interprétation géométrique limpide, esquissée dans la :numref:`fig_mdl-gen-rademacher` : il s'agit de la norme d'une somme signée des vecteurs d'entrée, divisée par $n$. Nous le démontrerons sous peu dans la :numref:`subsec_mdl-linear-class`.

<!--en:e954f19e-->
![Complexité de Rademacher d'une classe linéaire pour huit vecteurs unitaires du plan et la classe des fonctions linéaires de norme unité. (a) Pour une configuration de signes donnée, les disques pleins désignent $+1$ et les cercles vides $-1$. La meilleure corrélation est atteinte par le vecteur de poids unitaire $\mathbf w^*$ aligné avec la somme signée $\mathbf s=\sum_i\varepsilon_i\mathbf x_i$, et vaut $\|\mathbf s\|/n=0.27$. (b) Distribution exacte de la meilleure corrélation sur les 256 configurations de signes. Sa moyenne, la complexité de Rademacher empirique, vaut 0,316 contre la borne $Br/\sqrt n=0.354$ établie dans le texte.](../img/mdl-prob-gen-rademacher.svg)

<!--en:f2e9129f-->
Une classe finie à valeurs dans $[-1,1]$ vérifie le *lemme de Massart*, $\widehat{\mathfrak R}_S(\mathcal F)\le\sqrt{2\log|\mathcal F|/n}$ (exercice :exref:`ex_mdl-concentration-generalization-massart-l1`), de sorte que sa complexité ne croît que logarithmiquement avec le nombre de fonctions. Plus généralement, la complexité de Rademacher mesure la liberté avec laquelle une classe peut varier sur les points mêmes de l'échantillon, indépendamment du nombre de ses paramètres ou de ses éléments.

<!--en:a2d98617-->
### Le théorème de convergence uniforme

<!--en:c0368e92-->
Nous sommes maintenant en mesure de montrer que la complexité de Rademacher contrôle le plus grand écart entre risque empirique et risque réel sur l'ensemble de la classe. Une légère distinction d'écriture s'impose au préalable, car prédictions et pertes appartiennent à des classes de fonctions différentes. La *classe de prédicteurs* $\mathcal F$ contient les modèles que nous ajustons, tandis que les quantités dont nous comparons les moyennes sont les pertes. Nous définissons donc la *classe de pertes*

<!--en:d38e7f64-->
dont les fonctions prennent leurs valeurs dans $[0,1]$. En notant $z=(\mathbf x,y)$ un exemple étiqueté, posons $R(g)=\mathbb{E}[g(z)]$ et $\hat R_S(g)=\frac1n\sum_ig(z_i)$ pour $g\in\mathcal G$. Le risque d'un prédicteur n'est autre que le risque de sa fonction de perte associée.

<!--en:6262cf92-->
**Proposition (convergence uniforme via la complexité de Rademacher)** :cite:`Bartlett.Mendelson.2002`. *Soit $S=(z_1,\ldots,z_n)$ un échantillon i.i.d. et soit $\mathcal G$ une classe de fonctions à valeurs dans $[0,1]$. Alors, avec une probabilité d'au moins $1-\delta$,*

<!--en:e1bcacc5-->
Remarquons que cette borne présente exactement la même structure en trois termes que la borne pour une classe finie : le risque empirique sur l'échantillon d'entraînement, un terme de complexité mesurant la richesse de la classe, et un terme de confiance qui apparaîtrait même pour une unique fonction fixée. Ici, le terme de richesse vaut le double de l'aptitude de la classe à s'ajuster à des signes aléatoires.

<!--en:dc1ff9dc-->
**Démonstration.** Nous majorons d'abord l'espérance de l'écart dans le pire cas, $\mathbb{E}_S\bigl[\sup_g(R(g)-\hat R_S(g))\bigr]\le2\mathfrak R_n(\mathcal G)$, en trois étapes ; l'énoncé à haute probabilité s'ensuit par concentration.

<!--en:50bc79b0-->
I. *Échantillon fantôme.* Introduisons une copie indépendante $S'=(z'_1,\ldots,z'_n)$ de l'échantillon $S$, qui sert purement d'artifice analytique au sein de la démonstration. Comme $R(g)=\mathbb{E}_{S'}[\hat R_{S'}(g)]$, et comme le supremum d'une espérance est toujours inférieur ou égal à l'espérance du supremum, nous obtenons

<!--en:e9708118-->
Le risque inconnu sur la population a été remplacé par le risque empirique sur un nouvel échantillon indépendant.

<!--en:6e399da0-->
II. *Échange de signes.* Échanger $z_i$ et $z'_i$ laisse la loi conjointe de $(S,S')$ strictement inchangée, puisque les deux points sont tirés indépendamment selon la même loi. Or cet échange change le signe de la $i$-ème différence $g(z'_i)-g(z_i)$ simultanément pour toute fonction $g\in\mathcal G$. Par conséquent, pour tout choix fixé de signes $\varepsilon_1,\ldots,\varepsilon_n\in\{-1,+1\}$, multiplier la $i$-ème différence par $\varepsilon_i$ ne modifie pas le membre de droite de l':eqref:`eq_mdl-symmetrization`. Prendre la moyenne sur des signes aléatoires le laisse également inchangé :

<!--en:41b59aef-->
III. *Séparation.* Puisque le supremum d'une somme est au plus égal à la somme des supremums, le membre de droite est majoré par

<!--en:b18ef4ec-->
car $-\boldsymbol\varepsilon$ suit la même loi que $\boldsymbol\varepsilon$, ce qui rend les deux espérances égales à $\mathfrak R_n(\mathcal G)$. C'est de cette séparation que provient le facteur $2$.

<!--en:c06c8e6e-->
Pour passer de l'espérance à une borne à haute probabilité, posons $\Phi(S)=\sup_g(R(g)-\hat R_S(g))$. Remplacer un seul point d'échantillon $z_i$ modifie chaque risque empirique $\hat R_S(g)$ d'au plus $1/n$ (puisque $g$ prend ses valeurs dans $[0,1]$), et modifie donc le supremum $\Phi(S)$ d'au plus $1/n$. L'*inégalité de McDiarmid* :cite:`McDiarmid.1989`, qui généralise l'inégalité de Hoeffding des sommes à toute fonction qu'aucune entrée individuelle ne peut faire varier fortement, donne alors $P(\Phi-\mathbb{E}\Phi\ge t)\le e^{-2nt^2}$ (exercice :exref:`ex_mdl-concentration-generalization-mcdiarmid-s-inequality`). En égalant le membre de droite à $\delta$ et en combinant avec $\mathbb{E}\Phi\le2\mathfrak R_n(\mathcal G)$, on obtient l':eqref:`eq_mdl-rademacher-bound`. $\blacksquare$

<!--en:b40be63d-->
L'intuition sous-jacente à cet argument de *symétrisation* est remarquablement limpide. L'échantillon fantôme tient lieu de population. Comme les points réels et fantômes sont échangeables, permuter n'importe quelle paire ne change rien en loi, et une fois ces permutations rendues aléatoires, il ne subsiste que des tirages à pile ou face : l'écart dans le pire cas entre risque d'entraînement et risque réel est gouverné par la capacité de la classe à poursuivre des signes aléatoires.

<!--en:48dc4a70-->
Un détail pratique demeure. Le théorème énonce la borne en fonction de la complexité en espérance $\mathfrak R_n(\mathcal G)$, alors que sur un jeu de données réel nous ne pouvons évaluer que la complexité empirique $\widehat{\mathfrak R}_S(\mathcal G)$ sur l'échantillon disponible. Comme la modification d'un seul point d'échantillon déplace aussi $\widehat{\mathfrak R}_S(\mathcal G)$ d'au plus $1/n$, une seconde application de l'inégalité de McDiarmid permet de substituer $\widehat{\mathfrak R}_S(\mathcal G)$ à $\mathfrak R_n(\mathcal G)$ dans l':eqref:`eq_mdl-rademacher-bound`, au prix d'un élargissement du terme de confiance à $3\sqrt{\log(2/\delta)/(2n)}$. Nos vérifications numériques ci-dessous utilisent cette forme empirique.

<!--en:0615e51f-->
Il est toujours instructif de tester un théorème à ses cas extrêmes. Pour un singleton, $\mathfrak R_n=0$ et l':eqref:`eq_mdl-rademacher-bound` se réduit directement à l'inégalité de Hoeffding unilatérale. Pour une classe finie, le lemme de Massart retrouve la forme de l':eqref:`eq_mdl-finite-class`, mais avec des constantes moins serrées : pour 2000 configurations sur 10 000 exemples, le terme de complexité vaut à lui seul $2\sqrt{2\log 2000/n}=0.078$, contre une demi-largeur totale de $0.024$ pour la borne de l'union. La complexité de Rademacher paie une pénalité d'un facteur constant sur les classes finies, en échange d'une prise en charge directe des classes infinies. Pour les classifieurs binaires, le dénombrement des étiquetages réalisables sur $n$ points majore $\mathfrak R_n$ par une constante fois $\sqrt{d_{\mathrm{VC}}\log n/n}$ :cite:`boucheron2005theory`, où $d_{\mathrm{VC}}$ désigne la dimension VC présentée dans le corps du livre, c'est-à-dire le plus grand nombre de points sur lesquels la classe peut réaliser tous les étiquetages possibles.

<!--en:c8ad57b7-->
À l'extrême opposé, toute classe de pertes à valeurs dans $[0,1]$ vérifie $\mathfrak R_n(\mathcal G)\le\tfrac12$. En cas d'égalité, le terme de complexité $2\mathfrak R_n(\mathcal G)$ vaut $1$, et la borne devient triviale, autorisant n'importe quel risque jusqu'à 100 %. Pour des classifieurs binaires à valeurs dans $\{-1,+1\}$ munis de la perte 0-1 $g(\mathbf x,y)=(1-yf(\mathbf x))/2$, la complexité de la classe de pertes et celle de la classe de prédicteurs sont liées par un rapport exact de un à deux. En développant la corrélation, on obtient $\sum_i\varepsilon_ig(z_i)=\tfrac12\sum_i\varepsilon_i+\tfrac12\sum_i(-\varepsilon_iy_i)f(\mathbf x_i)$. La première somme est d'espérance nulle et ne dépend pas de $f$, tandis que pour des étiquettes fixées $y_i\in\{-1,+1\}$, les produits $-\varepsilon_iy_i$ sont à nouveau des signes aléatoires équilibrés indépendants. En prenant le supremum puis l'espérance, il vient

<!--en:67c564ee-->
Par conséquent, si une classe de prédicteurs binaires peut épouser toutes les configurations de signes sur l'échantillon, nous avons $\widehat{\mathfrak R}_S(\mathcal F)=1$, le double de la complexité des pertes vaut $1$, et le théorème de convergence uniforme ne garantit rien de mieux qu'un taux d'erreur inférieur à 100 %.

<!--en:5946db08-->
### La classe linéaire

<!--en:9430ba2d-->
Un théorème de généralisation n'est utile que dans la mesure où nous savons évaluer son terme de complexité sur les classes qui nous intéressent réellement. Pour les prédicteurs linéaires dont la norme des poids est bornée, le calcul tient en quatre lignes, et son résultat est étonnamment indépendant de la dimension des entrées.

<!--en:6afe7784-->
**Proposition (complexité de Rademacher d'une classe linéaire bornée en norme).** *Soit $\mathcal F=\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle :
\|\mathbf w\|_2\le B\}$ et supposons que chaque entrée de l'échantillon vérifie $\|\mathbf x_i\|_2\le r$. Alors*

<!--en:80a2f5f6-->
**Démonstration.** Le supremum intérieur admet une expression explicite. Par linéarité du produit scalaire et d'après l'inégalité de Cauchy-Schwarz, le maximum est atteint par le vecteur de poids $\mathbf w$ de norme $B$ pointant dans la direction de la somme signée :

<!--en:179161aa-->
En prenant l'espérance par rapport à $\boldsymbol\varepsilon$, on obtient l'égalité annoncée dans la proposition. Pour établir la majoration, on invoque la concavité de la racine carrée ($\mathbb{E}\|\cdot\|\le\sqrt{\mathbb{E}\|\cdot\|^2}$) et l'on développe le carré de la norme :

<!--en:034cc58d-->
Tous les termes croisés s'annulent car des signes équilibrés indépendants vérifient $\mathbb{E}[\varepsilon_i\varepsilon_j]=0$ pour $i\ne j$. En multipliant par $B/n$, on obtient $Br/\sqrt n$. $\blacksquare$

<!--en:213392f6-->
Le panneau (a) de la :numref:`fig_mdl-gen-rademacher` illustre la première étape de cette démonstration : quelle que soit la configuration de signes, le vecteur de poids optimal s'aligne simplement sur la somme signée des entrées.

<!--en:5c54286f-->
Fait remarquable, une seule étape de cette démonstration introduit un relâchement. Comme l'identité $\mathbb{E}\|\sum_i\varepsilon_i\mathbf x_i\|^2=\sum_i\|\mathbf x_i\|^2$ est exacte, tout l'écart provient du remplacement de la norme moyenne de la somme signée par sa norme quadratique moyenne. Cette inégalité est serrée dès que la norme varie peu d'une configuration de signes à l'autre. Pour les huit points de la figure, l'écart relatif est de 11 % ($0.316$ contre $0.354$). En dimension deux, une somme signée d'un grand nombre de vecteurs unitaires bien répartis se comporte comme un vecteur gaussien bidimensionnel, dont la norme moyenne vaut $\sqrt\pi/2\approx0.89$ fois la norme quadratique moyenne ; l'écart reste donc voisin de 11 % quel que soit $n$. En dimension vingt, en revanche, la norme de la somme signée se concentre étroitement autour de sa moyenne quadratique en vertu du phénomène de coquille mince étudié dans la :numref:`subsec_mdl-thin-shell`, et l'écart tombe à environ 1 %.

<!--en:97a7a577-->
Observons ce qui est absent de l':eqref:`eq_mdl-linear-rademacher` : la dimension d'entrée $d$ n'y figure aucunement. Elle n'intervient qu'indirectement à travers $B$ et $r$. Dans cette borne, la capacité d'un modèle linéaire est gouvernée par le produit de la norme de ses poids et du rayon des entrées, qu'il opère sur dix variables ou sur un million. Cela fournit une motivation théorique limpide à la décroissance des poids (:numref:`sec_weight_decay`) : maintenir $\|\mathbf w\|$ petit réduit la classe de fonctions qui contient le modèle entraîné. Ce comportement indépendant de la dimension ne se limite d'ailleurs pas aux modèles linéaires : un réseau ReLU à deux couches dont les poids de sortie ont une norme $\ell_1$ au plus égale à $B_1$ et dont les vecteurs de poids cachés ont une norme $\ell_2$ au plus égale à $B_2$ possède une complexité de Rademacher majorée par $2B_1B_2r/\sqrt n$, quelle que soit sa largeur (exercice :exref:`ex_mdl-generalization-bounds-two-layer-norm-bound`).

<!--en:ec80e8a3-->
Un lecteur attentif pourra soulever une objection naturelle : la proposition exige de fixer le rayon $B$ *avant* d'observer les données, alors que la norme d'un vecteur de poids entraîné n'est connue qu'*après* l'entraînement. Cette objection est légitime, et une borne de l'union sur une échelle géométrique de rayons la lève. Appliquons le théorème à chaque rayon $B_j=2^j$ avec une probabilité d'échec $\delta_j=\delta/(j(j+1))$ (dont la somme vaut $\delta$), puis évaluons la borne au plus petit $B_j$ contenant le vecteur de poids ajusté. Pour $\|\mathbf w\|>1$, cela coûte au plus un facteur $2$ sur le terme de complexité et ajoute une légère pénalité en $\sqrt{\log\log\|\mathbf w\|/n}$ (exercice :exref:`ex_mdl-concentration-generalization-margin-bound`).

<!--en:6ea4c509-->
Il reste un maillon à franchir pour transformer l':eqref:`eq_mdl-linear-rademacher` en une borne de généralisation pour les classifieurs linéaires. Le théorème de convergence uniforme requiert la complexité de la classe de *pertes* $\mathcal G$, alors que notre proposition a majoré celle de la classe de *prédicteurs* $\mathcal F$. Une perte lipschitzienne assure le pont entre les deux.

<!--en:35cd9970-->
**Lemme (contraction)** :cite:`Boucheron.Lugosi.Massart.2013`. *Soient $\phi_1,\ldots,\phi_n:\mathbb{R}\to\mathbb{R}$ des fonctions chacune $L$-lipschitzienne. Alors, pour toute classe de fonctions $\mathcal F$ et tous points $\mathbf x_1,\ldots,\mathbf x_n$,*

<!--en:41a6b654-->
En termes simples, composer une classe de fonctions avec des transformations qui dilatent les distances d'au plus un facteur $L$ multiplie sa complexité de Rademacher par au plus $L$. Autoriser des fonctions $\phi_i$ distinctes est précisément ce qu'exige une perte supervisée : pour l'exemple $i$, $\phi_i$ est l'application $u\mapsto\ell(u,y_i)$ à étiquette $y_i$ fixée. Aucune condition de centrage n'est requise, car ajouter une constante $c$ à $\phi_i$ décale la somme de $c\,\varepsilon_i$, dont l'espérance est nulle. Nous admettons le lemme de contraction sans démonstration.

<!--en:802b4f9f-->
Le théorème de convergence uniforme exige également des pertes bornées dans $[0,1]$. Or les pertes d'entraînement usuelles telles que la perte charnière et la perte logistique ne sont pas bornées : sur notre classe linéaire bornée en norme, elles peuvent atteindre environ $1+Br$, de sorte qu'appliquer le théorème directement imposerait de diviser par ce maximum et de majorer une perte rééchelonnée. Un choix plus net pour l'analyse consiste à utiliser une perte bornée d'emblée : la *perte rampe* (ramp loss) appliquée à la marge de classification $u=yf(\mathbf x)$,

<!--en:699da616-->
La perte rampe vaut $1$ en cas d'erreur ($u\le0$), tombe à $0$ dès que la prédiction est correcte avec une marge d'au moins $\gamma$ ($u\ge\gamma$), et interpole linéairement entre les deux. Elle majore partout la perte 0-1 et est $(1/\gamma)$-lipschitzienne, comme le montre la :numref:`fig_mdl-gen-ramp-margin`.

<!--en:3a4471fa-->
![La perte rampe $\phi_\gamma$ (en bleu) en fonction de la marge $u=yf(\mathbf{x})$, accompagnée de la perte 0-1 $\mathbf{1}\{u\le0\}$ (en tirets). Les deux coïncident sauf pour $0<u<\gamma$ (zone grisée), où la prédiction est correcte avec une marge inférieure au seuil et où la rampe décroît avec une pente $-1/\gamma$.](../img/mdl-prob-gen-ramp-margin.svg)

<!--en:b17f9931-->
Notons $\hat R_\gamma(\mathbf w)=\frac1n\sum_i\phi_\gamma(y_i\langle\mathbf w,\mathbf x_i\rangle)$ la perte rampe empirique sur l'échantillon. Lorsque chaque entrée vérifie $\|\mathbf x\|\le r$, la combinaison du lemme de contraction et de notre proposition sur la classe linéaire majore la complexité de la classe de pertes par $Br/(\gamma\sqrt n)$. En reportant cette borne dans l':eqref:`eq_mdl-rademacher-bound`, nous obtenons une *borne de marge* (margin bound) : avec une probabilité d'au moins $1-\delta$, simultanément pour tout $\mathbf w$ vérifiant $\|\mathbf w\|\le B$,

<!--en:a1badb83-->
Le membre de gauche est le taux réel d'erreur de classification, tandis que le membre de droite additionne la perte rampe d'entraînement et deux termes calculables. Pour apprécier l'ordre de grandeur de ces nombres, prenons une configuration illustrative avec $Br/\gamma=10$, $n=50{,}000$ et $\delta=0.05$ (en choisissant ce rapport plutôt qu'en le mesurant sur un jeu de données particulier). Le terme de complexité vaut $0.089$ et le terme de confiance $0.005$, soit un total de $0.095$. Ainsi, avec $B=10\gamma/r$ fixé à l'avance, tout classifieur linéaire de la classe qui sépare son jeu d'entraînement avec une marge $\gamma$ présente, au niveau de confiance de 95 %, un taux d'erreur réel garanti inférieur à $9.5\%$. À l'inverse, forcer un modèle linéaire à s'ajuster à des étiquettes aléatoires avec une marge $\gamma$ fait grimper $Br/\gamma$ : au-delà de $Br/\gamma\approx10.6$, la somme des deux termes de pénalité dépasse $0.1$, et au voisinage de $Br/\gamma\approx110$, le seul terme de complexité atteint $1$, ce qui rend la borne triviale.

<!--en:6129f6ce-->
### La complexité de Rademacher en chiffres

<!--en:4b2cb5ac-->
Comme l':eqref:`eq_mdl-linear-rademacher` exprime la complexité de Rademacher empirique d'une classe linéaire sous la forme d'une norme euclidienne moyenne, nous pouvons l'estimer directement en moyennant sur des vecteurs de signes aléatoires. C'est ce que nous faisons ci-dessous pour 50 points de norme unité en dimensions $d=2$, $20$ et $1{,}000$. Notre analyse de l'écart prédit une estimation inférieure d'environ 11 % à la borne $Br/\sqrt n=1/\sqrt{50}$ en dimension deux, et à moins d'environ 1 % de cette borne dès la dimension vingt.

<!--en:90c584b1-->
L'estimation de Monte-Carlo s'établit autour de $0.125$ dans le plan et entre $0.139$ et $0.141$ en dimensions 20 et 1000, tout contre la borne $0.141$, exactement comme annoncé. Multiplier la dimension par cinquante, de 20 à 1000, laisse la complexité inchangée.

<!--en:6e331220-->
À l'extrémité opposée du spectre se trouve une classe suffisamment riche pour *interpoler*, c'est-à-dire reproduire exactement n'importe quelle attribution d'étiquettes sur l'échantillon d'entraînement. Considérons les moindres carrés sur $p=2n$ variables gaussiennes centrées réduites, où la matrice de caractéristiques $\boldsymbol\Phi\in\mathbb{R}^{n\times p}$ contient en lignes les vecteurs de caractéristiques des $n$ points. À l'aide du pseudo-inverse introduit dans la :numref:`subsec_mdl-pseudoinverse`, la solution $\mathbf w=\boldsymbol\Phi^+\boldsymbol\varepsilon$ fournit l'interpolant de norme minimale pour chaque vecteur de signes $\boldsymbol\varepsilon$, atteignant par construction une corrélation égale à $1$ sur toute configuration. Notre proposition indique quelle taille doit avoir une boule de poids pour contenir tous ces ajustements : toute classe qui interpole toutes les configurations de signes vérifie nécessairement $\widehat{\mathfrak R}_S\ge1$, tandis que l':eqref:`eq_mdl-linear-rademacher` la majore par $Br/\sqrt n$, de sorte que toute boule englobant tous les interpolants doit satisfaire $Br/\sqrt n\ge1$. À quelle distance de ce plancher les ajustements effectifs se situent-ils ? Nous ajustons ci-après 2000 vecteurs de signes aléatoires, comparons la norme de leurs poids à la prédiction théorique $\sqrt{n/(p-n-1)}$ (établie à l'exercice :exref:`ex_mdl-concentration-generalization-fitting-random-signs`), et évaluons $Br/\sqrt n$ pour la plus petite boule qui les contient tous.

<!--en:3bee8755-->
Chaque ajustement possède une norme de poids proche de $1$, et les lignes de $\boldsymbol\Phi$ ont une norme moyenne voisine de $\sqrt p=10$, ce qui place un ajustement typique à $\|\mathbf w\|r/\sqrt n\approx1.4$. Sur 2000 configurations de signes, la plus grande norme de poids se situe entre $1.3$ et $1.8$ et la ligne la plus longue entre $11$ et $12.5$, si bien que la boule englobant les 2000 ajustements vérifie $Br/\sqrt n$ compris entre $2$ et $3$. Interpoler du bruit pur ne requiert donc qu'une norme de 1,5 à 3 fois supérieure au plancher théorique : la borne linéaire $Br/\sqrt n$ demeure presque serrée même dans le régime où elle cesse d'être informative.

<!--en:7b58756d-->
Le même calcul s'applique directement aux réseaux de neurones. Considérons la classe de tous les classifieurs qu'une architecture donnée peut représenter. Dès que l'entraînement sur des signes aléatoires $\boldsymbol\varepsilon$ trouve une fonction qui coïncide avec eux en presque tout point, le supremum dans l':eqref:`eq_mdl-rademacher` est proche de $1$ pour ce vecteur $\boldsymbol\varepsilon$ ; si cela se produit pour des vecteurs de signes typiques, la complexité de Rademacher elle-même est proche de $1$. Dans la :numref:`subsec_random_labels`, un MLP s'est ajusté sans erreur d'entraînement à des étiquettes aléatoires sur ses images, reproduisant les expériences de classification d'images menées par :citet:`zhang2021understanding`. (Ces expériences ne testaient qu'un petit nombre d'étiquetages à dix classes ; il s'agit donc d'un indice empirique plutôt que d'une démonstration formelle.) Le double de la complexité de la classe de pertes est alors proche de $1$, et l':eqref:`eq_mdl-rademacher-bound` autorise n'importe quelle erreur de test. Pourtant, ce même réseau généralise bien lorsqu'on l'entraîne sur de vraies étiquettes. Ce qui gouverne son erreur de test échappe donc à toute borne dans le pire cas portant sur la classe entière de fonctions : cela dépend des données, de l'optimiseur et de la solution précise atteinte par l'entraînement. Pour comprendre ce mécanisme, tournons-nous vers un modèle où la solution apprise s'analyse sous forme explicite.

<!--en:205cc8f0-->
## Interpolation et double descente

<!--en:9b28a140-->
Dans la :numref:`subsec_double_descent`, nous avons fait varier la largeur $h$ d'un réseau dont la couche cachée restait figée à son initialisation aléatoire. L'erreur de test présentait un pic brutal en $h=n$, seuil exact où l'interpolation devenait possible pour la première fois et où la plus petite valeur singulière de la représentation cachée s'effondrait, avant de redescendre lorsque $h$ continuait de croître. Nous recréons ici cette construction sur des données synthétiques où chaque pièce du mécanisme se calcule explicitement, en ajoutant deux ingrédients au récit du corps du livre : une formule explicite des poids ajustés en fonction des valeurs singulières, et une décomposition de l'erreur de test entre la part imputable à la vraie cible et celle imputable au bruit d'étiquetage. Les caractéristiques sont $\boldsymbol\phi(\mathbf x)=\mathrm{ReLU}(\mathbf V\mathbf x)$ avec une matrice aléatoire figée $\mathbf V$, ce que l'on appelle un modèle à *caractéristiques aléatoires* (random features) :cite:`Rahimi.Recht.2007`, et nous n'ajustons que la tête linéaire de sortie $\mathbf w$. En première lecture, vous pouvez sauter cette partie sans perdre le fil du chapitre.

<!--en:40c58eab-->
### L'interpolant de norme minimale

<!--en:311f313e-->
Pour comprendre pourquoi le seuil d'interpolation $p=n$ adopte un comportement aussi spectaculaire, écrivons la solution sous forme explicite. Avec $p$ caractéristiques et $n$ points d'entraînement, empilons les vecteurs de caractéristiques d'entraînement en lignes dans $\boldsymbol\Phi\in\mathbb{R}^{n\times p}$, puis ajustons $\mathbf w=\boldsymbol\Phi^+\mathbf y$. En deçà de $p=n$, il s'agit des moindres carrés ordinaires ; au-delà de $p=n$, c'est l'interpolant de plus petite norme euclidienne.

<!--en:47cc6269-->
L'interpolant de norme minimale n'est pas un choix arbitraire parmi les nombreux interpolants : c'est celui que trouve l'entraînement. Le gradient de la perte quadratique, $\boldsymbol\Phi^\top(\boldsymbol\Phi\mathbf w-\mathbf y)$, est une combinaison linéaire des vecteurs de caractéristiques d'entraînement, si bien que la descente de gradient initialisée en $\mathbf w=\mathbf 0$ ne quitte jamais l'espace des lignes de $\boldsymbol\Phi$. L'unique interpolant appartenant à cet espace des lignes est $\boldsymbol\Phi^+\mathbf y$, et la descente de gradient y converge sans la moindre pénalisation de la norme. Cette préférence d'un optimiseur pour une solution particulière parmi plusieurs qui ajustent les données tout aussi bien est appelée son *biais implicite* (implicit bias).

<!--en:349521ab-->
La décomposition en valeurs singulières éclaire les trois régimes : en deçà, au niveau et au-delà du seuil. Supposons que $\boldsymbol\Phi$ soit de plein rang $q=\min(n,p)$ et admette la décomposition en valeurs singulières $\boldsymbol\Phi=\sum_{i=1}^q\sigma_i\mathbf u_i\mathbf v_i^\top$, avec $\sigma_1\ge\cdots\ge\sigma_q>0$. La solution par pseudo-inverse s'écrit alors

<!--en:61f45455-->
Chaque composante de $\mathbf y$ suivant un vecteur singulier à gauche $\mathbf u_i$ est divisée par sa valeur singulière $\sigma_i$, de sorte que la plus petite valeur singulière $\sigma_{\min}=\sigma_q$ agit comme le plus puissant amplificateur. Toute composante de $\mathbf y$ portée par $\mathbf u_q$ entre dans $\mathbf w$ amplifiée d'un facteur $1/\sigma_{\min}$, et cette amplification frappe aussi bien le bruit d'étiquetage que la part de la vraie cible mal approchée par les caractéristiques.

<!--en:31217cda-->
Lorsque $p<n$, les prédictions ajustées $\boldsymbol\Phi\mathbf w$ projettent simplement $\mathbf y$ sur le sous-espace de dimension $p$ engendré par les $\mathbf u_i$, laissant le reste sous forme de résidu d'entraînement. En $p=n$, toutefois, ces $n$ directions engendrent tout $\mathbb{R}^n$ : l'ajustement devient exact et aucun résidu ne subsiste pour absorber la composante mal représentée. Une matrice carrée aléatoire de caractéristiques ReLU est presque sûrement inversible, mais rarement *bien* conditionnée : sa plus petite valeur singulière est typiquement minuscule et, d'après l'analyse du nombre de conditionnement menée dans la :numref:`subsec_mdl-condition-number`, la solution s'envole très loin le long de $\mathbf v_q$. L'ajout de caractéristiques au-delà de $p=n$ offre à la matrice davantage de latitude pour engendrer $\mathbb{R}^n$, et $\sigma_{\min}$ remonte.

<!--en:3f81429f-->
Passé le seuil, la norme de la solution ne peut que décroître à mesure que nous ajoutons des caractéristiques, pourvu que les familles de caractéristiques soient emboîtées (le modèle à $(p+1)$ caractéristiques conserve les $p$ précédentes et en ajoute une nouvelle). Cela découle de l'argument de remplissage par zéro exposé dans la :numref:`subsec_double_descent` : attribuer un poids nul à la nouvelle caractéristique transforme l'interpolant de norme minimale à $p$ caractéristiques en un interpolant valide à $(p+1)$ caractéristiques de même norme, de sorte que la nouvelle norme minimale ne peut être supérieure. Remarquons que cette monotonie repose sur l'interpolation exacte. En deçà de $p=n$, l'ajustement par moindres carrés n'interpole pas, et sa norme *croît* en réalité avec $p$ : dans le balayage ci-dessous, elle passe d'environ $0.5$ en $p=2$ à près de $2$ en $p=15$.

<!--en:c33a0f68-->
Notre borne pour la classe linéaire suggère une quantité naturelle à suivre tout au long du balayage : le *produit de capacité* $\|\mathbf w\|\cdot\max_i\|\boldsymbol\phi(\mathbf x_i)\|/\sqrt n$, qui correspond à $Br/\sqrt n$ pour la plus petite boule contenant les poids ajustés. Nous l'empruntons à titre purement diagnostique, et non comme une borne formelle, car ce balayage utilise la perte quadratique sur des cibles de régression non bornées plutôt qu'une perte de classification bornée. Au-delà du seuil, le rayon des caractéristiques croît comme $\sqrt p$ tandis que $\|\mathbf w\|$ diminue, si bien que le comportement résultant du produit n'a rien d'évident a priori.

<!--en:2e47432d-->
### Un balayage de double descente

<!--en:e42d6931-->
Observons ces quantités évoluer conjointement sur un problème concret. Nous tirons $n=40$ points d'entraînement issus d'un modèle enseignant linéaire $y=\langle\boldsymbol\beta,\mathbf x\rangle$ en dimension $d=15$, avec $\|\boldsymbol\beta\|=1$ et un bruit d'étiquetage gaussien d'écart-type $0.1$. Nous construisons des caractéristiques aléatoires ReLU emboîtées et ajustons la tête linéaire via `pinv`, ce qui fournit les moindres carrés en deçà de $p=40$ et l'interpolant de norme minimale au-delà. Nous faisons varier $p$ de $2$ à $400$, en incluant $p=39$, $40$ et $41$ afin de résoudre finement le pic au seuil. Pour chaque valeur de $p$, nous enregistrons la MSE de test, la MSE d'entraînement, $\|\mathbf w\|$, $\sigma_{\min}$ et le produit de capacité, ainsi que les deux composantes de l'erreur de test analysées dans la :numref:`subsec_mdl-benign-overfitting` : la *partie propre* (l'erreur de test obtenue en ajustant des étiquettes sans bruit) et la *partie de bruit* (l'erreur de test supplémentaire injectée par le bruit d'étiquetage). Prendre la médiane sur 20 essais indépendants assure la lisibilité des courbes.

<!--en:0fc6fdc4-->
La figure ci-dessous trace les médianes de la MSE de test, de la norme de la solution et du produit de capacité en échelle logarithmique.

<!--en:8540aa71-->
Le tableau ci-dessous détaille l'ensemble des quantités pour sept nombres représentatifs de caractéristiques. Ses deux dernières colonnes relèvent de la :numref:`subsec_mdl-benign-overfitting`, et la dernière ligne indique la référence classique consistant à ajuster les moindres carrés directement sur les entrées brutes.

<!--en:72a78b8b-->
Ce tableau se lit au mieux selon trois régimes : en deçà du seuil, au seuil et au-delà.

<!--en:94b8a861-->
*En deçà du seuil*, le modèle se comporte de façon classique, avec moins de paramètres que de points d'entraînement. Son erreur de test commence par descendre d'environ $1$ en $p=2$ à environ $0.65$–$0.85$ vers $p=15$, puis remonte lorsque $p$ s'approche de $40$, dessinant la courbe en U classique. Deux mises en garde s'imposent avant toute comparaison avec ce régime. Premièrement, même à son optimum, cet ajustement classique reste médiocre : les cibles sont de variance $1$ (l'erreur de la prédiction constante égale à zéro), si bien que le minimum de la courbe en U n'élimine guère plus d'un tiers de la variance. Deuxièmement, il existe un modèle classique bien meilleur. Comme le vrai modèle enseignant est linéaire dans les 15 entrées brutes, les moindres carrés ordinaires sur ces entrées brutes présentent une erreur de test moyenne égale à $0.01\cdot15/(40-15-1)\approx0.006$ (la variance du bruit multipliée par $d/(n-d-1)$ pour $d=15$), ce que confirme la dernière ligne de la sortie. Le modèle à caractéristiques aléatoires est pénalisé par construction : il doit reconstruire une fonction linéaire à partir de crêtes ReLU, ce pour quoi quarante points sont nettement insuffisants.

<!--en:2a9de28e-->
*Au seuil*, trois colonnes évoluent de concert. L'erreur d'entraînement s'effondre de quelques fois $10^{-3}$ en $p=38$ à environ $10^{-28}$, soit une interpolation exacte à la précision en virgule flottante près. Simultanément, la plus petite valeur singulière chute aux alentours de $0.01$–$0.04$, plusieurs fois plus bas qu'en $p=38$ ou $p=42$. Comme l':eqref:`eq_mdl-svd-interpolant` divise par $\sigma_{\min}$, la solution explose : $\|\mathbf w\|$ bondit entre $10$ et $30$, et la MSE de test culmine entre $10$ et $70$, soit un à deux ordres de grandeur au-dessus du minimum de la courbe en U. Ces fourchettes sont larges car le pic est à queue lourde, exactement comme pour une matrice gaussienne carrée où $\mathbb{E}[1/\sigma_{\min}^2]=\infty$ ; même une médiane sur 20 essais fluctue sensiblement d'une exécution à l'autre.

<!--en:4046b56c-->
*Au-delà du seuil*, tout ce qui s'était emballé redescend. La plus petite valeur singulière remonte à environ $2.8$ en $p=400$. Comme le garantit l'argument de remplissage par zéro, $\|\mathbf w\|$ décroît de façon monotone lors de chaque essai (et pas seulement en médiane), pour atteindre environ $0.4$. La MSE de test l'accompagne dans sa baisse, tombant à environ $0.2$ en $p=80$ et à $0.04$–$0.07$ en $p=400$. Dans le même temps, une colonne devient totalement muette : l'erreur d'entraînement demeure nulle (à la précision machine près) partout au-delà de $p=40$, de sorte qu'aucun critère fondé sur la perte d'entraînement ne peut distinguer $p=42$ de $p=400$, alors même que leurs erreurs de test diffèrent de plus d'un ordre de grandeur. La norme de la solution, $\sigma_{\min}$ et le produit de capacité les départagent tous nettement.

<!--en:e1f9c350-->
Que démontre donc réellement ce balayage ? Moins que l'allure spectaculaire de la courbe ne pourrait le laisser croire au premier coup d'œil. Au sein de la famille emboîtée de caractéristiques aléatoires, le modèle le plus large surpasse tous les modèles plus étroits, y compris le meilleur modèle sous-paramétré, d'un facteur d'environ dix, bien au-delà du point où il mémorise la totalité du bruit d'étiquetage. C'est un phénomène authentique et surprenant. Il n'en reste pas moins battu d'un autre facteur dix par les moindres carrés ordinaires appliqués aux entrées brutes. Savoir si un modèle interpolant peut surpasser un petit modèle bien spécifié est une tout autre question, et la réponse est ici négative.

<!--en:8fd4a639-->
Le produit de capacité culmine entre 10 et 35 en $p=40$ avant de redescendre vers $1.2$–$1.3$ en $p=400$. Il épouse la forme de la courbe de test, mais nous ne devons pas le prendre pour un certificat de généralisation : aucun théorème de cette section ne couvre une perte quadratique non bornée, ce produit n'est pas invariant par changement d'échelle des cibles, et $B$ a été lu sur la solution ajustée au lieu d'être fixé avant l'observation des données.

<!--en:206b889c-->
Enfin, notons que le bruit d'étiquetage n'est *pas* la cause du pic. Relancer le balayage avec `noise = 0` produit un pic de hauteur presque identique, et le tableau explique pourquoi : en $p=40$, la partie propre de l'erreur de test surpasse déjà la partie de bruit, souvent de plusieurs facteurs. Comme un modèle enseignant linéaire ne peut s'écrire sous forme de combinaison finie de caractéristiques ReLU, c'est l'erreur d'approximation le long de $\mathbf u_q$ que divise $\sigma_{\min}$. Si nous remplaçons l'enseignant par une combinaison linéaire exacte des dix premières caractéristiques et supprimons le bruit, le pic disparaît complètement (exercice :exref:`ex_mdl-generalization-bounds-square-case`).

<!--en:fdd6b019-->
### Surapprentissage bénin

<!--en:f1bc5ab2-->
Une énigme demeure. En $p=400$, le modèle interpole chaque étiquette d'entraînement bruitée avec un résidu nul, tout en atteignant la plus faible erreur de test de tout le balayage. Pourquoi l'ajustement du bruit cause-t-il si peu de dégâts dans ce régime ?

<!--en:9e2591f8-->
Nous pouvons y répondre en scindant l'erreur de test en deux parties calculables. Écrivons les étiquettes d'entraînement bruitées sous la forme $\mathbf y=\mathbf y_0+\boldsymbol\xi$, où $\mathbf y_0$ désigne les étiquettes sans bruit et $\boldsymbol\xi$ un bruit indépendant de variance $\sigma_\xi^2=0.01$ par exemple. Par linéarité du pseudo-inverse, $\mathbf w=\boldsymbol\Phi^+\mathbf y_0+\boldsymbol\Phi^+\boldsymbol\xi$, de sorte que les prédictions de test se décomposent en $\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\mathbf y_0+\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\boldsymbol\xi$. Comme $\boldsymbol\xi$ est d'espérance nulle, le terme croisé s'annule en espérance, laissant une décomposition exacte de la MSE de test moyenne sur $n_{\mathrm{te}}$ points de test :

<!--en:759513ff-->
Les colonnes `clean` et `noise` de notre tableau affichent ces deux termes. En $p=40$, la partie de bruit vaut environ $1$ à $4$ (cent fois ou davantage la variance $0.01$ du bruit d'étiquetage), et la partie propre est plus élevée encore. Dès $p=42$, la partie de bruit retombe à quelques dixièmes, en $p=80$ à environ $0.02$, et en $p=400$ juste en dessous de $0.01$. Sur ce même intervalle, la partie propre chute d'environ 8 à 60 au pic jusqu'à environ $0.05$ en $p=400$, si bien que l'essentiel du gain au-delà du seuil provient d'une meilleure approximation de la cible.

<!--en:24508430-->
Pourquoi la division par de petites valeurs singulières, mécanisme même qui engendrait la flambée en $p=40$, devient-elle presque inoffensive en $p=400$ ? D'après l':eqref:`eq_mdl-svd-interpolant`, une composante de bruit suivant $\mathbf u_i$ entre dans les poids multipliée par $1/\sigma_i$ suivant $\mathbf v_i$, et décale une prédiction de test proportionnellement à la composante des caractéristiques de test suivant $\mathbf v_i$. En utilisant $\|\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\|_F^2=\sum_i\|\boldsymbol\Phi_{\mathrm{te}}\mathbf v_i\|^2/\sigma_i^2$ ainsi que $\sigma_i^2=\|\boldsymbol\Phi\mathbf v_i\|^2$, la partie de bruit prend pour $p\ge n$ la forme éclairante

<!--en:d7d7a973-->
soit la variance du bruit multipliée par le rapport moyen, sur chaque direction singulière à droite $\mathbf v_i$, entre l'énergie quadratique moyenne des caractéristiques de test et celle des caractéristiques d'entraînement. Une très petite valeur singulière $\sigma_i$ n'est source de difficultés que lorsque les entrées de test portent une énergie substantielle dans cette même direction. En $p=n$, une valeur minuscule de $\sigma_{\min}$ est un accident géométrique des quarante points d'entraînement : suivant $\mathbf v_q$, les caractéristiques de test sont typiquement des milliers de fois plus grandes en moyenne quadratique que celles d'entraînement. En $p=400$, au contraire, une petite valeur singulière $\sigma_i$ signale une direction dans laquelle les caractéristiques sont faibles aussi bien sur les points d'entraînement que sur les points de test. Les deux dernières colonnes du tableau le confirment : `ratio_q` (suivant $\mathbf v_q$) ne vaut qu'environ $2$, et `ratio` (moyenné sur toutes les directions) se situe juste en dessous de $1$, si bien que le petit dénominateur est compensé par un petit numérateur. C'est en ce sens que le surapprentissage est qualifié de *bénin* (benign overfitting). Notons que bénin signifie *borné*, et non nul : en $p=400$, les prédictions conservent approximativement la variance d'une étiquette d'entraînement bruitée individuelle.

<!--en:2c3e834c-->
:citet:`Bartlett.Long.Lugosi.Tsigler.2020` précisent ce phénomène pour la régression linéaire au moyen de deux rangs effectifs de la matrice de covariance des entrées, que l'exercice :exref:`ex_mdl-concentration-generalization-benign-spectra` calcule directement. Dans les réseaux de neurones profonds, les caractéristiques elles-mêmes sont apprises et leur spectre évolue tout au long de l'entraînement, si bien qu'une théorie issue des premiers principes capable de prédire l'erreur de test d'un réseau entraîné reste hors de portée. Toutes les bornes formelles établies dans cette section portent sur la pire fonction d'une classe choisie avant d'observer les données, alors que le prédicteur déployé est la solution précise trouvée par un optimiseur. Combler cet écart par des garanties dépendant de l'algorithme et des données plutôt que de la seule classe de fonctions constitue la grande question ouverte que laisse cette section.

<!--en:30ac03ff-->
## Résumé

<!--en:ef788a32-->
Une borne de concentration pour une fonction unique fixée avant l'observation des données ne couvre pas un modèle retenu parce qu'il a obtenu le meilleur score sur l'échantillon. La convergence uniforme comble cette lacune en majorant simultanément l'erreur d'estimation de toutes les fonctions de la classe. Pour une classe finie $\mathcal F$, l'inégalité de Hoeffding et la borne de l'union y parviennent au prix de $\log|\mathcal F|/(2t^2)$ exemples supplémentaires à tolérance $t$. Pour les classes infinies, la symétrisation à l'aide d'un échantillon fantôme ramène l'écart dans le pire cas à la corrélation avec des signes aléatoires, ajoutant au risque empirique le double de la complexité de Rademacher de la classe de pertes. Pour les modèles linéaires bornés en norme ($\|\mathbf w\|_2\le B$, $\|\mathbf x_i\|_2\le r$), cette complexité vaut au plus $Br/\sqrt n$, indépendamment de la dimension. La convergence uniforme atteint sa limite sur les classes assez flexibles pour interpoler des configurations arbitraires de signes, telles que les réseaux profonds capables d'ajuster des étiquettes aléatoires, où la borne devient triviale. Notre balayage à caractéristiques aléatoires illustre pourquoi la généralisation peut malgré tout réussir dans ce régime : l'erreur de test culmine là où $\sigma_{\min}$ s'effondre et redescend à mesure que l'interpolant de norme minimale se contracte, propriétés qui relèvent de la solution apprise plutôt que de la classe entière de fonctions.

<!--en:2294243a-->
## Exercices

<!--en:a03642eb-->
1. **Inégalité de McDiarmid.** ● L'inégalité établie par :citet:`McDiarmid.1989`
   étend celle de Hoeffding des sommes aux fonctions à *différences bornées*.
   Supposons que la modification du seul $i$-ème argument de $g(x_1,\ldots,x_n)$
   déplace sa valeur d'au plus $c_i$, et que $X_1,\ldots,X_n$ soient
   indépendantes. Alors

   $$P\bigl(g(X_1,\ldots,X_n)-\mathbb{E}[g(X_1,\ldots,X_n)]\ge t\bigr)\le\exp\left(-\frac{2t^2}{\sum_{i=1}^n c_i^2}\right),$$

   et la même borne vaut pour la queue inférieure. Admettez cet énoncé ;
   sa démonstration repose sur les martingales.
    1. Retrouvez à partir de ce résultat l'inégalité de Hoeffding pour une moyenne de variables indépendantes
       $X_i\in[a_i,b_i]$.
    1. Soit $\Phi(S)=\sup_{g\in\mathcal G}\bigl(R(g)-\hat R_S(g)\bigr)$ pour une
       classe de pertes $\mathcal G$ à valeurs dans $[0,1]$. Montrez que $\Phi$ est à
       différences bornées avec $c_i=1/n$. Combinez l'inégalité de McDiarmid avec la
       borne de symétrisation $\mathbb{E}_S[\Phi(S)]\le 2\mathfrak R_n(\mathcal G)$
       du texte pour établir l':eqref:`eq_mdl-rademacher-bound`.
    1. Pour des données dans $[0,1]$, la moyenne empirique est à différences bornées $1/n$.
       Construisez un échantillon de taille impaire $n$ dans $[0,1]$ pour lequel la modification d'un seul
       point déplace la médiane empirique de $1$. Qu'est-ce que cela implique quant à l'emploi de
       l'inégalité de McDiarmid pour placer une barre d'erreur sur l'estimation bootstrap
       de la médiane dans la :numref:`sec_mdl-statistics` ?
   :exlabel:`ex_mdl-concentration-generalization-mcdiarmid-s-inequality`

<!--en:89033090-->
1. **Lemme de Massart et boules $\ell_1$.** ● Le lemme de Massart pour les classes
   finies et la complexité de Rademacher des classes linéaires bornées en norme $\ell_1$
   reposent sur une même majoration de l'espérance du maximum de variables sous-gaussiennes.
    1. Soient $Z_1,\ldots,Z_N$ des variables centrées et sous-gaussiennes de paramètre de variance
       $\sigma^2$, c'est-à-dire vérifiant
       $\mathbb{E}[e^{\lambda Z_j}]\le e^{\lambda^2\sigma^2/2}$ pour tout
       $\lambda$, mais pas nécessairement indépendantes. Montrez que
       $\mathbb{E}[\max_j Z_j]\le\sigma\sqrt{2\log N}$ en majorant
       $e^{\lambda \mathbb{E}[\max_j Z_j]}$ par $\sum_j \mathbb{E}[e^{\lambda Z_j}]$ puis en
       optimisant sur $\lambda>0$. Déduisez-en le lemme de Massart,
       $\widehat{\mathfrak R}_S(\mathcal F)\le\sqrt{2\log|\mathcal F|/n}$,
       pour une classe finie à valeurs dans $[-1,1]$.
    1. Soit $\mathcal F=\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle:
       \|\mathbf w\|_1\le B\}$ avec $\|\mathbf x_i\|_\infty\le r$ pour tout $i$.
       Suivez la démonstration de l':eqref:`eq_mdl-linear-rademacher`, en remplaçant Cauchy-Schwarz par la
       dualité $\sup_{\|\mathbf w\|_1\le B}\langle\mathbf w,\mathbf
       v\rangle=B\|\mathbf v\|_\infty$, et montrez
       que $\widehat{\mathfrak R}_S(\mathcal F)\le Br\sqrt{2\log(2d)/n}$.
       Pourquoi la dimension $d$ apparaît-elle désormais, et pourquoi seulement de manière logarithmique ?
    1. Supposons que les entrées appartiennent à $\{-1,+1\}^d$ et que le vecteur de poids cible
       possède $k$ composantes non nulles, toutes égales à $\pm1$. Comparez la borne
       de (b) à l':eqref:`eq_mdl-linear-rademacher`, chacune évaluée avec le plus petit
       rayon $B$ contenant la cible. Pour quelles valeurs de $k$ la borne $\ell_1$
       est-elle plus petite lorsque $d=10^4$ ?
   :exlabel:`ex_mdl-concentration-generalization-massart-l1`

<!--en:0eb0b0ad-->
1. **Borne de marge.** ● Soit $\mathcal F=\{\mathbf x\mapsto\langle\mathbf
   w,\mathbf x\rangle:\|\mathbf w\|_2\le B\}$ avec $\|\mathbf x\|_2\le r$,
   soient des étiquettes $y\in\{-1,+1\}$, et faisons agir la perte rampe
   $\phi_\gamma(u)=\min\{1,\max\{0,1-u/\gamma\}\}$, pour $\gamma>0$ fixé,
   sur la marge $u=yf(\mathbf x)$.
    1. Montrez que $\phi_\gamma(yf(\mathbf x))$ est supérieure ou égale à la perte 0-1
       $\mathbf 1\{yf(\mathbf x)\le 0\}$ et que $\phi_\gamma$ est
       $(1/\gamma)$-lipschitzienne. Montrez que multiplier chaque prédiction
       $f(\mathbf x_i)$ par une étiquette fixée $y_i$ laisse
       $\widehat{\mathfrak R}_S(\mathcal F)$ inchangée.
    1. Combinez (a), le lemme de contraction (:eqref:`eq_mdl-contraction`),
       l':eqref:`eq_mdl-rademacher-bound` et
       l':eqref:`eq_mdl-linear-rademacher` pour obtenir l':eqref:`eq_mdl-margin-bound`.
       Pour $n=50{,}000$ et $\delta=0.05$, déterminez le plus grand rapport $Br/\gamma$
       pour lequel la somme des termes de complexité et de confiance reste inférieure à
       $0.1$.
    1. La borne s'applique à un rayon $B$ fixé avant le tirage des données,
       alors que la norme d'un vecteur de poids entraîné n'est connue qu'après coup.
       Appliquez la borne au rayon $B_j=2^j$ et au seuil de confiance
       $\delta_j=\delta/(j(j+1))$ pour tout $j\ge1$, puis prenez une borne de l'union
       sur $j$. Énoncez la borne vérifiée par un vecteur de poids satisfaisant
       $\|\mathbf w\|>1$ choisi après observation des données. Montrez que la liberté
       de choisir le rayon coûte au plus un facteur $2$ sur le terme de complexité
       et un terme supplémentaire d'ordre $\sqrt{\log\log\|\mathbf w\|/n}$.
   :exlabel:`ex_mdl-concentration-generalization-margin-bound`

<!--en:4f5adf8b-->
1. [code] **Ajustement de signes aléatoires.** ● La deuxième cellule de la
   :numref:`subsec_mdl-coin-flips-code` ajuste $2{,}000$ vecteurs de signes
   $\boldsymbol\varepsilon\in\{-1,+1\}^n$ par
   $\mathbf w=\boldsymbol\Phi^+\boldsymbol\varepsilon$ sur $p=2n$ caractéristiques
   gaussiennes centrées réduites et mesure la norme des solutions obtenues.
    1. Soit $p<n$ et supposons $\boldsymbol\Phi$ de plein rang colonne. Montrez que
       la corrélation $\frac1n\sum_i\varepsilon_i(\boldsymbol\Phi\mathbf w)_i$
       a pour espérance $p/n$ par rapport aux signes. La matrice
       $\boldsymbol\Phi\boldsymbol\Phi^+$ est un projecteur orthogonal.
    1. Soit $p>n$, soit $r$ la plus grande norme de ligne de $\boldsymbol\Phi$, et
       soit $B$ assez grand pour que la classe $\{\|\mathbf w\|\le B\}$
       contienne un interpolant de chaque vecteur de signes. Expliquez pourquoi
       $Br/\sqrt n$ ne peut alors être inférieur à $1$. Pour une matrice gaussienne centrée réduite
       $\boldsymbol\Phi$ avec $p>n+1$, on a
       $\mathbb{E}[(\boldsymbol\Phi\boldsymbol\Phi^\top)^{-1}]=\mathbf I_n/(p-n-1)$.
       Utilisez cette identité pour prédire l'ordre de grandeur typique de $\|\mathbf w\|$, ainsi que la
       valeur typique du produit de $\|\mathbf w\|$ par une norme de ligne typique de
       $\boldsymbol\Phi$ divisé par $\sqrt n$, en fonction de $p$ et
       $n$.
    1. Réexécutez la cellule avec $n=50$ pour $p\in\{10,25,45,55,100,400,1000\}$
       (pour $p<n$, affichez la corrélation au lieu de la norme) et comparez
       aux résultats de (a) et (b). Que devient la mesure de capacité de (b) lorsque
       $p\to\infty$, et pourquoi la version utilisant la plus grande norme de ligne reste-t-elle
       supérieure à $1$ ?
   :exlabel:`ex_mdl-concentration-generalization-fitting-random-signs`

<!--en:dbecd714-->
1. [code] **Attaque contre un tableau de classement.** ●● Un tableau de classement publie la perte 0-1 de
   chaque vecteur d'étiquettes soumis sur un jeu de retenue de $n=4{,}000$ exemples munis
   d'étiquettes $\mathbf y\in\{0,1\}^n$. L'*attaque par dopage* proposée par
   :citet:`Blum.Hardt.2015` n'utilise aucune connaissance de la tâche : soumettez $k$
   vecteurs d'étiquettes uniformément aléatoires, conservez ceux dont la perte publiée vaut au plus
   $\tfrac12$, puis soumettez leur vote majoritaire coordonnée par coordonnée. Sur de nouvelles données,
   ce vote majoritaire a une perte égale à $\tfrac12$.
    1. Implémentez l'attaque pour un vecteur $\mathbf y$ uniformément aléatoire et
       $k\in\{10,30,100,300,1000,3000\}$, puis relevez la perte publiée du
       vote majoritaire. Comparez son écart à $\tfrac12$ avec la
       déviation qu'autorise l':eqref:`eq_mdl-finite-class` pour une
       famille préenregistrée de $k+1$ modèles au niveau $\delta=0.05$. À partir de quel $k$
       l'attaque dépasse-t-elle cette déviation, et quelle hypothèse de la
       proposition viole-t-elle ?
    1. :citet:`Blum.Hardt.2015` démontrent que la perte publiée vaut
       $\tfrac12-\Omega(\sqrt{k/n})$, sans expliciter la constante. Établissez-la
       heuristiquement à l'aide d'approximations gaussiennes : estimez l'excès moyen
       d'accord avec $\mathbf y$ d'un vecteur conservé, puis la
       probabilité que la majorité d'environ $k/2$ tels vecteurs tombe juste
       sur une coordonnée donnée. Comparez la constante obtenue aux mesures
       de (a).
    1. Le mécanisme *Ladder* introduit par :citet:`Blum.Hardt.2015` ne publie un nouveau
       score que lorsqu'une soumission améliore le meilleur score publié de plus
       d'un pas $\eta$, l'arrondit au multiple de $\eta$ le plus proche, et répète sinon
       le score précédent. Face au mécanisme Ladder, l'attaquant ne peut
       conserver que les vecteurs ayant fait baisser le score publié. Implémentez les deux volets pour
       $\eta\in\{0.005,0.01\}$ et $k\in\{100,1000,3000\}$. Jusqu'où en dessous de
       $\tfrac12$ descend désormais le vote majoritaire, et comment cela se compare-t-il
       à la déviation de (a) ?
   :exlabel:`ex_mdl-concentration-generalization-leaderboard-attack`

<!--en:dcb17416-->
1. [code] **Le cas carré.** ● Utilisez le balayage de l'expérience de double descente
   de la :numref:`subsec_mdl-double-descent-example`.
    1. Montrez à partir des normes enregistrées que la monotonie par emboîtement échoue en deçà
       du seuil, et expliquez pourquoi l'argument de remplissage par zéro ne s'y applique
       pas.
    1. En $p=n$, décomposez $\mathbf w$ selon l':eqref:`eq_mdl-svd-interpolant`.
       Indiquez, en médiane sur les essais, le coefficient
       $|\langle\mathbf u_n,\mathbf y\rangle|/\sigma_{\min}$ associé à la plus petite
       direction singulière à côté de $\|\mathbf w\|$. Quelle part de la norme
       cette unique direction porte-t-elle ?
    1. Relancez le balayage avec `noise = 0`. Remplacez ensuite l'enseignant par une cible
       $y=\langle\mathbf c,\boldsymbol\phi_{1:10}(\mathbf x)\rangle$ qui soit une
       combinaison exacte des dix premières caractéristiques, avec $\|\mathbf c\|=1$
       et sans bruit. Décrivez les deux courbes obtenues. Dans chaque cas, que divise
       $\sigma_{\min}$ ? Pourquoi l'interpolant de norme minimale se *dégrade*-t-il
       lorsqu'on ajoute des caractéristiques quand la cible n'en utilise que dix ?
    1. Ajoutez un bruit d'étiquetage d'écart-type $0.1$ à la cible de (c).
       Où l'erreur de test est-elle désormais maximale, comment ce pic se compare-t-il à
       la variance du bruit, et où l'erreur est-elle minimale ?
   :exlabel:`ex_mdl-generalization-bounds-square-case`

<!--en:149b7556-->
1. [extended] **Spectres bénins.** ●●
   :citet:`Bartlett.Long.Lugosi.Tsigler.2020` caractérisent les cas où l'interpolant de norme minimale en régression linéaire présente
   un faible excès de risque, mécanisme que la
   :numref:`subsec_mdl-benign-overfitting` décrit qualitativement. Soit
   $\mathbf x\sim\mathcal N(\mathbf 0,\boldsymbol\Sigma)$ avec
   $\boldsymbol\Sigma=\operatorname{diag}(\lambda_1,\ldots,\lambda_p)$ et
   $\lambda_1\ge\lambda_2\ge\cdots$, soit
   $y=\langle\boldsymbol\theta^*,\mathbf x\rangle+\xi$ avec
   $\xi\sim\mathcal N(0,\sigma^2)$, empilons $n<p$ entrées d'entraînement dans
   $\mathbf X\in\mathbb R^{n\times p}$, et posons
   $\hat{\boldsymbol\theta}=\mathbf X^+\mathbf y$. L'excès de risque vaut
   $(\hat{\boldsymbol\theta}-\boldsymbol\theta^*)^\top\boldsymbol\Sigma
   (\hat{\boldsymbol\theta}-\boldsymbol\theta^*)$.
    1. Montrez que son espérance par rapport au bruit est la somme d'un terme de biais
       $\boldsymbol\theta^{*\top}(\mathbf I-\mathbf P)\boldsymbol\Sigma
       (\mathbf I-\mathbf P)\boldsymbol\theta^*$, où
       $\mathbf P=\mathbf X^+\mathbf X$, et d'un terme de variance
       $\sigma^2\operatorname{tr}\bigl((\mathbf X^+)^\top\boldsymbol\Sigma
       \mathbf X^+\bigr)$. Implémentez ces deux termes ; aucun jeu de test n'est nécessaire.
    1. Les rangs effectifs introduits dans l'article sont
       $\rho_k=\sum_{i>k}\lambda_i/\lambda_{k+1}$ et
       $\varrho_k=\bigl(\sum_{i>k}\lambda_i\bigr)^2/\sum_{i>k}\lambda_i^2$. En notant
       $k^*$ le plus petit indice $k$ tel que $\rho_k\ge bn$, le terme de variance est d'ordre
       $\sigma^2(k^*/n+n/\varrho_{k^*})$ à des constantes près ; prenez $b=1$. Utilisez
       $n=100$, $\sigma=1$, cinq directions fortes de valeur propre $\lambda_i=1$ portant
       un vecteur $\boldsymbol\theta^*$ de norme unité, et $q$ directions faibles
       de valeur propre $\lambda_i=1/q$ chacune, pour $q\in\{100,300,10^3,3\cdot10^3,10^4\}$.
       Comparez la variance mesurée à $\sigma^2(k^*/n+n/\varrho_{k^*})$. Que
       se passe-t-il en $q=100$, et pourquoi ?
    1. Répétez l'expérience avec des spectres en loi de puissance $\lambda_i=i^{-\alpha}$ tronqués à
       $p=40n$, pour $\alpha\in\{0.5,1,2\}$, $\boldsymbol\theta^*=\mathbf e_1$
       et $n\in\{50,100,200,400\}$. Pour quels spectres l'excès de risque
       décroît-il avec $n$ ? Pour les autres, est-ce le biais ou la variance qui
       est en défaut, et comment $\rho_0/n$, $k^*/n$ et $n/\varrho_{k^*}$ le révèlent-ils ?
   :exlabel:`ex_mdl-concentration-generalization-benign-spectra`

<!--en:ff65f71d-->
1. **Des normes, non des largeurs : un réseau à deux couches.** ●● Soient
   $\mathcal F_1=\{\mathbf x\mapsto\mathrm{ReLU}(\langle\mathbf v,\mathbf x\rangle):\|\mathbf v\|_2\le B_2\}$
   et
   $\mathcal F_2=\{\mathbf x\mapsto\sum_{j=1}^hw_j\,\mathrm{ReLU}(\langle\mathbf v_j,\mathbf x\rangle):\|\mathbf w\|_1\le B_1,\ \|\mathbf v_j\|_2\le B_2\}$,
   évaluées sur des points vérifiant $\|\mathbf x_i\|\le r$.
    1. Montrez que $\widehat{\mathfrak R}_S(\mathcal F_1)\le B_2r/\sqrt n$.
    1. Montrez que $\mathcal F_2$ est incluse dans $B_1$ fois l'enveloppe convexe de
       $\mathcal F_1\cup(-\mathcal F_1)$, et que le passage à l'enveloppe convexe d'une
       classe ne modifie pas sa complexité de Rademacher empirique. Indication :
       $\sum_jw_jf_j=\|\mathbf w\|_1\sum_j\frac{|w_j|}{\|\mathbf w\|_1}(\pm f_j)$.
    1. En utilisant $0\in\mathcal F_1$, montrez que
       $\mathbb{E}_{\boldsymbol\varepsilon}\sup_{f\in\mathcal F_1}|\sum_i\varepsilon_if(\mathbf x_i)|\le2n\,\widehat{\mathfrak R}_S(\mathcal F_1)$,
       et concluez que $\widehat{\mathfrak R}_S(\mathcal F_2)\le2B_1B_2r/\sqrt n$.
    1. La largeur $h$ n'apparaît pas dans la borne. Qu'indique cette borne
       au sujet de la décroissance des poids sur les deux couches ? Pourquoi n'explique-t-elle pas
       l'expérience à étiquettes aléatoires de la :numref:`subsec_random_labels` ?
   :exlabel:`ex_mdl-generalization-bounds-two-layer-norm-bound`

<!--en:05c394e3-->
[Discussions](https://d2l.discourse.group/t/36863)

<!--en:30f784c5-->
Bornes de généralisation, symétrisation et complexité de Rademacher<br>**convergence uniforme · borne de l'union · symétrisation par échantillon fantôme · complexité de Rademacher · bornes de marge · double descente et surapprentissage bénin**

<!--en:dcb2c367-->
::: {.slide title="La meilleure de 1000 pièces équilibrées affiche 66 faces"}

<!--en:81f68873-->
[Motivation et biais de sélection]{.kicker}

<!--en:dc098f08-->
- **Une pièce désignée à l'avance ($m = 100$ lancers) :** d'après l'inégalité de Hoeffding, une pièce équilibrée tombe dans l'intervalle $50 \pm 13.6$ faces ($[37, 63]$) avec probabilité d'au moins $95\%$ ($99.3\%$ exactement).

<!--en:67fec8a6-->
- **Sélectionner la gagnante parmi $k = 1{,}000$ pièces équilibrées :** bien que chaque pièce dépasse $63$ faces avec probabilité $0.0033$ seulement, sur $1{,}000$ pièces on s'attend à ce qu'environ $3.3$ franchissent ce seuil.

<!--en:464dbc26-->
- **Une pure fluctuation prend l'apparence d'un signal :** la pièce gagnante affiche typiquement **$66$ faces** ($[64, 69]$ dans $90\%$ des essais) alors même que toutes les pièces sont parfaitement équilibrées.

<!--en:d3f8992d-->
::: {.slide title="Simuler la malédiction du vainqueur en sélection de modèle"}

<!--en:63718f6d-->
[Vérification empirique]{.kicker}

<!--en:3a274c7d-->
Répéter $2{,}000$ fois l'expérience des $1{,}000$ pièces montre que la bande de confiance à $95\%$ d'une pièce unique échoue presque à chaque fois ($96\%\text{--}97\%$) lorsqu'on l'applique au vainqueur choisi après coup :

<!--en:a07ccea9-->
- **Les jeux de validation sont des tournois de pile ou face :** chaque configuration d'hyperparamètres ou point de sauvegarde est une pièce, et chaque exemple de validation est un lancer.

<!--en:5a42a8cb-->
- **Inversion de l'ordre entre choix et échantillonnage :** lorsqu'on choisit $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$ *après* avoir observé l'échantillon $S$, on récolte systématiquement la fluctuation vers le bas la plus favorable.

<!--en:e6cfd0f2-->
::: {.slide title="De la concentration ponctuelle à la convergence uniforme"}

<!--en:0c02929b-->
[Le supremum sur une classe de fonctions]{.kicker}

<!--en:a10bcbcd-->
- **Pourquoi les bornes ponctuelles échouent :** comme $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$ dépend de $S$, il sélectionne systématiquement le creux le plus prononcé du risque empirique.

<!--en:7408f311-->
- **Remède de la convergence uniforme :** majorer simultanément le supremum sur toutes les fonctions $f \in \mathcal{F}$ certifie chaque candidat, y compris $\hat{f}(S)$.

<!--en:8f014ddb-->
::: {.slide title="Classes finies de fonctions et borne de l'union"}

<!--en:31179a44-->
[Coût logarithmique de la recherche]{.kicker}

<!--en:ccfb2568-->
- **Pénalité logarithmique d'exploration :** grâce à la queue exponentielle de Hoeffding, explorer $\lvert\mathcal{F}\rvert$ modèles fixes sur $n = 10{,}000$ exemples élargit modérément la bande à $95\%$ de $\pm 1.36\%$ ($1$ modèle) à $\pm 2.38\%$ ($2{,}000$ modèles) et $\pm 2.96\%$ ($10^6$ modèles).

<!--en:fe5849fc-->
- **Effondrement des queues polynomiales :** avec la queue en $1/n$ de Tchebychev, une borne de l'union sur $2{,}000$ modèles produit une borne triviale de $\pm 100\%$.

<!--en:a9fd9b2e-->
::: {.slide title="Piège : les classements adaptatifs brisent la borne de l'union"}

<!--en:e7a166e0-->
[Requêtes non adaptatives et adaptatives]{.kicker}

<!--en:f46833e8-->
- **Ensemble non adaptatif ($\sqrt{\log k / n}$) :** fixer les $k$ candidats *avant* de consulter les scores d'évaluation préserve la borne logarithmique de l'union, même pour $k = 10^6$.

<!--en:dab51e40-->
- **Attaque adaptative de Blum-Hardt ($\sqrt{k / n}$) :** consulter le classement après chaque soumission permet à un attaquant d'envoyer $k$ vecteurs aléatoires tirés à pile ou face, de garder ceux dont l'erreur est $\le 1/2$ et de prendre leur vote majoritaire, abaissant l'erreur mesurée à $\frac{1}{2} - \Omega(\sqrt{k/n})$ alors que l'erreur réelle reste à $50\%$.

<!--en:b9e878a6-->
::: {.slide title="Complexité de Rademacher : corrélation avec un bruit de pile ou face"}

<!--en:5d7ff5c0-->
[Mesurer les classes infinies de fonctions]{.kicker}

<!--en:2a1ad40f-->
- **Mesure opérationnelle de richesse :** quantifie l'aptitude de $\mathcal{F}$ à s'aligner sur des signes aléatoires équiprobables $\varepsilon_i \in \{\pm 1\}$ évalués aux entrées observées $S$.

<!--en:1bd004a0-->
- **Trois paliers de capacité :** un singleton $\{f\}$ vérifie $\widehat{\mathfrak{R}}_S = 0$ ; deux constantes $\{\pm 1\}$ donnent $\mathbb{E}|\bar{\varepsilon}| \approx \sqrt{2/(\pi n)}$ ; une classe pulvérisante à valeurs dans $[-1, 1]$ atteint $\widehat{\mathfrak{R}}_S = 1.0$.

<!--en:e75129ea-->
::: {.slide title="Spectre de la complexité de Rademacher selon les classes"}

<!--en:10de9d42-->
[Des singletons aux classes pulvérisantes]{.kicker}

<!--en:38ba7ba4-->
La complexité de Rademacher varie continûment de zéro pour une fonction fixe jusqu'à $1$ pour une classe capable de mémoriser n'importe quel motif de signes sur $S = (\mathbf{x}_1, \dots, \mathbf{x}_n)$ :

<!--en:b3baa3b6-->
| Classe de fonctions $\mathcal{F}$ | Complexité de Rademacher empirique $\widehat{\mathfrak{R}}_S(\mathcal{F})$ | Comportement en fonction de $n$ |

<!--en:a10b91ed-->
| **Classe singleton** $\{f\}$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \varepsilon_i f(\mathbf{x}_i)\bigr] = 0$ | Identiquement $0$ (aucune sélection) |

<!--en:c18b5387-->
| **Deux constantes** $\{+1, -1\}$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\lvert\bar{\varepsilon}\rvert\bigr] \approx \sqrt{\frac{2}{\pi n}}$ | Décroît à la vitesse $O(n^{-1/2})$ |

<!--en:7e9d822a-->
| **Classe finie** dans $[-1, 1]$ | $\le \sqrt{\frac{2\log\lvert\mathcal{F}\rvert}{n}}$ (**lemme de Massart**) | Logarithmique en $\lvert\mathcal{F}\rvert$, $O(\sqrt{\log\lvert\mathcal{F}\rvert / n})$ |

<!--en:0b0a9e1e-->
| **Classe binaire VC** dans $\{-1, +1\}$ | $\le C\sqrt{\frac{d_{\mathrm{VC}}\log n}{n}}$ | Contrôlée par la dimension VC $d_{\mathrm{VC}}$ |

<!--en:263b612a-->
| **Toutes les fonctions** vers $[0, 1]$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \mathbf{1}\{\varepsilon_i = +1\}\bigr] = \frac{1}{2}$ | Constante $\frac{1}{2}$ (aucune généralisation) |

<!--en:98fb6b89-->
| **Toutes les fonctions** vers $[-1, 1]$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \varepsilon_i^2\bigr] = 1$ (sur des $\mathbf{x}_i$ distincts) | Constante $1$ (mémorisation complète) |

<!--en:e51ea401-->
::: {.slide title="Théorème : convergence uniforme via la complexité de Rademacher"}

<!--en:c29774f2-->
[Borne de généralisation pour les classes infinies]{.kicker}

<!--en:84db3e25-->
Pour borner le risque de généralisation, on applique la complexité de Rademacher à la **classe de pertes à valeurs dans $[0, 1]$** $\mathcal{G} = \{z = (\mathbf{x}, y) \mapsto \ell(f(\mathbf{x}), y) : f \in \mathcal{F}\}$. Avec probabilité d'au moins $1 - \delta$ sur un échantillon i.i.d. $S$ de taille $n$, simultanément pour toute $g \in \mathcal{G}$ :

<!--en:7940ea2f-->
- **Forme empirique dépendante des données :** appliquer une seconde fois l'inégalité de McDiarmid remplace l'espérance $\mathfrak{R}_n(\mathcal{G})$ par la quantité empirique calculable $\widehat{\mathfrak{R}}_S(\mathcal{G})$, au prix d'un élargissement du terme de confiance à $3\sqrt{\frac{\log(2/\delta)}{2n}}$.

<!--en:aa8ec4b0-->
- **Relation exacte en classification binaire $0\text{--}1$ :** pour des prédicteurs $f(\mathbf{x}) \in \{-1, +1\}$ et des étiquettes $y \in \{-1, +1\}$, la perte $0\text{--}1$ vaut $g(\mathbf{x}, y) = \frac{1 - yf(\mathbf{x})}{2}$. Comme $-\varepsilon_i y_i$ suit exactement la même loi que $\varepsilon_i$, on a $\widehat{\mathfrak{R}}_S(\mathcal{G}) = \frac{1}{2}\widehat{\mathfrak{R}}_S(\mathcal{F})$ et $2\widehat{\mathfrak{R}}_S(\mathcal{G}) = \widehat{\mathfrak{R}}_S(\mathcal{F})$.

<!--en:0ac40014-->
::: {.slide title="Démonstration par symétrisation : échantillon fantôme et échanges de signes"}

<!--en:6e807739-->
[L'argument de symétrisation en trois étapes]{.kicker}

<!--en:ad28734e-->
- **1. Échantillon fantôme $S'$ :** sortir l'espérance $R(g) = \mathbb{E}_{S'}[\hat{R}_{S'}(g)]$ du supremum grâce à l'inégalité de Jensen.

<!--en:4535b4c8-->
- **2. Échanges de signes échangeables ($z_i \leftrightarrow z'_i$) :** multiplier chaque différence $g(z'_i) - g(z_i)$ par un signe de Rademacher indépendant $\varepsilon_i \in \{\pm 1\}$ et scinder le supremum en $2\,\mathfrak{R}_n(\mathcal{G})$.

<!--en:0909e3a4-->
::: {.slide title="Géométrie de la complexité de Rademacher des modèles linéaires"}

<!--en:f9f2b37f-->
[Prédicteurs linéaires bornés en norme]{.kicker}

<!--en:2977f42f-->
- **Classe linéaire bornée en norme :** considérons $\mathcal{F} = \bigl\{\mathbf{x} \mapsto \langle\mathbf{w}, \mathbf{x}\rangle : \|\mathbf{w}\|_2 \le B\bigr\}$ sur des entrées vérifiant $\|\mathbf{x}_i\|_2 \le r$.

<!--en:e25908f2-->
- **Supremum interne exact par Cauchy-Schwarz :** par linéarité du produit scalaire, $\frac{1}{n}\sum_{i=1}^n \varepsilon_i \langle\mathbf{w}, \mathbf{x}_i\rangle = \bigl\langle\mathbf{w},\, \frac{1}{n}\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\bigr\rangle$ atteint son maximum lorsque $\mathbf{w}^*$ s'aligne sur la somme vectorielle signée $\mathbf{s} = \sum_{i=1}^n \varepsilon_i \mathbf{x}_i$ :
  $$\widehat{\mathfrak{R}}_S(\mathcal{F}) = \frac{B}{n}\,\mathbb{E}_{\boldsymbol{\varepsilon}}\Biggl[\Biggl\|\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\Biggr\|_2\Biggr]$$

<!--en:ddb902b2-->
::: {.slide title="Complexité de Rademacher linéaire indépendante de la dimension"}

<!--en:6ec931cf-->
[Établir R_S(F) <= B r / sqrt(n)]{.kicker}

<!--en:8866d33b-->
Majorer l'espérance de la norme euclidienne de $\mathbf{s} = \sum_{i=1}^n \varepsilon_i \mathbf{x}_i$ par sa moyenne quadratique via l'inégalité de Jensen ($\mathbb{E}\|\mathbf{s}\|_2 \le \sqrt{\mathbb{E}\|\mathbf{s}\|_2^2}$) fournit une borne supérieure explicite :

<!--en:73042baa-->
- **Orthogonalité des signes indépendants :** chaque terme croisé $i \neq j$ s'annule car $\mathbb{E}[\varepsilon_i \varepsilon_j] = \mathbb{E}[\varepsilon_i]\mathbb{E}[\varepsilon_j] = 0$, tandis que $\varepsilon_i^2 = 1$.

<!--en:e1efa9d1-->
- **Absence complète de la dimension ambiante $d$ :** que $\mathbf{x}_i$ vive dans $\mathbb{R}^{10}$ ou dans $\mathbb{R}^{10^6}$, la complexité ne dépend que du produit de normes $Br$, ce qui justifie la **décroissance des poids $L_2$**.

<!--en:0434993d-->
- **Extension aux réseaux ReLU à deux couches :** pour $f(\mathbf{x}) = \sum_{j=1}^h w_j \mathrm{ReLU}(\langle\mathbf{v}_j, \mathbf{x}\rangle)$ avec $\|\mathbf{w}\|_1 \le B_1$ et $\|\mathbf{v}_j\|_2 \le B_2$, on a $\widehat{\mathfrak{R}}_S \le \frac{2B_1 B_2 r}{\sqrt{n}}$ indépendamment de la largeur cachée $h$.

<!--en:91f775f7-->
::: {.slide title="Lemme de contraction de Talagrand et bornes de marge"}

<!--en:fcd56210-->
[Des scores réels au risque de classification]{.kicker}

<!--en:6b666fb0-->
- **Perte rampe $\phi_\gamma(u)$ :** majore partout la perte échelon $0\text{--}1$ et est $(1/\gamma)$-lipschitzienne sur $[0, \gamma]$.

<!--en:d4aa5625-->
- **Contraction de Talagrand :** multiplie la complexité de Rademacher linéaire $Br/\sqrt{n}$ par $1/\gamma$, démontrant qu'une grande marge normalisée $\gamma / B$ garantit une faible erreur de test en toute dimension $d$.

<!--en:a7b4efd2-->
::: {.slide title="Vérification par Monte-Carlo de la complexité indépendante de la dimension"}

<!--en:fae9edc0-->
[Complexité de Rademacher empirique en code]{.kicker}

<!--en:53cf799e-->
Moyenner le supremum exact $\frac{B}{n}\bigl\|\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\bigr\|_2$ sur $2{,}000$ vecteurs de signes aléatoires pour $n = 50$ vecteurs unitaires ($B = r = 1$) dans les dimensions $d \in \{2, 20, 1000\}$ confirme la théorie :

<!--en:6720488c-->
- **Pourquoi la borne se resserre en grande dimension :** la seule inégalité de la démonstration est celle de Jensen, $\mathbb{E}\|\mathbf{s}\|_2 \le \sqrt{\mathbb{E}\|\mathbf{s}\|_2^2}$. En $d = 2$, la norme moyenne d'un vecteur gaussien 2D vaut $\frac{\sqrt{\pi}}{2} \approx 0.89$ fois sa norme quadratique moyenne ($0.125$ contre $0.141$) ; pour $d \ge 20$, la concentration de la norme sur une coquille mince (§{sec_mdl-concentration-generalization}) rend $\|\mathbf{s}\|_2$ quasi constante d'une configuration de signes à l'autre, réduisant l'écart à $< 1\%$.

<!--en:bfa308da-->
::: {.slide title="Où s'arrête la convergence uniforme : ajuster des étiquettes aléatoires"}

<!--en:f80ab8e6-->
[La frontière de l'interpolation]{.kicker}

<!--en:2b3b1b3f-->
Que se passe-t-il lorsqu'une famille de modèles est surparamétrée ($p = 2n = 100$ caractéristiques gaussiennes centrées réduites pour $n = 50$ points) et peut interpoler tout vecteur de signes aléatoires $\boldsymbol{\varepsilon} \in \{\pm 1\}^n$ via $\mathbf{w} = \boldsymbol{\Phi}^+\boldsymbol{\varepsilon}$ ?

<!--en:af31ef88-->
- **Interpoler le bruit impose $Br/\sqrt{n} \ge 1$ :** comme $\boldsymbol{\Phi}\mathbf{w} = \boldsymbol{\varepsilon}$ atteint une corrélation égale à $1$ pour chaque configuration de signes, toute boule de poids $\|\mathbf{w}\|_2 \le B$ contenant ces interpolants vérifie $\widehat{\mathfrak{R}}_S(\mathcal{F}) \ge 1$ et $Br/\sqrt{n} \approx 2.4 > 1$.

<!--en:ed69113e-->
- **L'énigme des étiquettes aléatoires de Zhang et al. (2017) :** comme les réseaux de neurones profonds peuvent s'ajuster à des étiquettes aléatoires avec une erreur d'entraînement nulle, on a $2\mathfrak{R}_n(\mathcal{G}) \approx 1$ pour la classe non contrainte associée à l'architecture, ce qui rend triviales les bornes de convergence uniforme sur la classe entière : la généralisation dépend de la solution particulière sélectionnée par l'optimiseur.

<!--en:1ed47356-->
::: {.slide title="Interpolation de norme minimale et spectre de la SVD"}

<!--en:6ad125e8-->
[Mécanisme analytique de la double descente]{.kicker}

<!--en:98e51cd5-->
- **Pourquoi le cas $p = n$ explose :** au seuil d'interpolation $p = n$, le résidu s'annule et une matrice aléatoire carrée présente une très petite valeur singulière $\sigma_n \ll 1$, ce qui fait exploser $1/\sigma_n$ et $\|\mathbf{w}\|_2$.

<!--en:c4e6987a-->
- **Pourquoi le régime $p \gg n$ se rétablit :** l'ajout de caractéristiques relève $\sigma_n$ et réduit de façon monotone la norme de l'interpolant de norme minimale ($\|\mathbf{w}_{p+1}\|_2 \le \|\mathbf{w}_p\|_2$).

<!--en:68684069-->
::: {.slide title="Simuler la double descente sur des caractéristiques ReLU aléatoires"}

<!--en:7c26f661-->
[Les trois régimes en code]{.kicker}

<!--en:3010b370-->
- **Configuration ($n = 40, d_{\mathrm{in}} = 15, \sigma_\xi = 0.1$) :** faire varier $p \in [2, 400]$ caractéristiques ReLU aléatoires emboîtées sur $20$ essais retrace la courbe complète de double descente.

<!--en:20253ebb-->
- **Régime sous-paramétré ($p < 40$) :** courbe en U classique atteignant un creux vers $p = 15$ ($\mathrm{MSE} \approx 0.7$) avant de remonter à l'approche du seuil tandis que $\|\mathbf{w}\|_2$ augmente.

<!--en:5e3740f1-->
- **Pic d'interpolation ($p = n = 40$) et seconde descente ($p > 40$) :** la MSE de test bondit vers $10\text{--}70$ en $p = 40$, un à deux ordres de grandeur au-dessus du minimum de la courbe en U, puis redescend de façon monotone jusqu'à $\approx 0.06$ en $p = 400$ à mesure que $\|\mathbf{w}\|_2$ se réduit à $0.4$.

<!--en:cca2c9a5-->
::: {.slide title="Décortiquer le tableau du balayage de double descente"}

<!--en:0be10957-->
[Valeurs singulières, normes et références]{.kicker}

<!--en:f047046f-->
L'examen des neuf indicateurs pour $p \in \{15, 38, 40, 42, 50, 80, 400\}$ met en évidence trois nuances essentielles :

<!--en:554ca998-->
- **L'erreur d'entraînement est aveugle au-delà de $p = 40$ :** pour tout $p \ge 40$, la MSE d'entraînement est nulle à la précision machine ($\sim 10^{-28}$), alors que la MSE de test diminue d'un facteur supérieur à $100\times$ entre $p = 40$ et $400$, suivie par $\sigma_{\min}$ ($0.02 \to 2.8$) et $\|\mathbf{w}\|_2$ ($10$–$30 \to 0.4$).

<!--en:d946dd92-->
- **La mauvaise spécification de la cible suffit à déclencher le pic :** même en $p = 40$, l'erreur sans bruit `clean` dépasse l'erreur `noise`, car un modèle enseignant linéaire est mal approché par $40$ crêtes ReLU suivant $\mathbf{u}_n$.

<!--en:8d50675e-->
- **Les petits modèles bien spécifiés gardent l'avantage :** bien que $p = 400$ batte tout modèle ReLU plus étroit, les moindres carrés ordinaires appliqués directement aux $15$ entrées brutes atteignent $\mathrm{MSE} \approx 0.006$, soit encore $10\times$ moins.

<!--en:a2b8ee5f-->
::: {.slide title="Décomposition biais-variance des ajustements interpolants"}

<!--en:ea128bdb-->
[Erreur propre et erreur de bruit]{.kicker}

<!--en:3fce2bad-->
- **Linéarité de $\boldsymbol{\Phi}^+$ :** écrire $\mathbf{w} = \boldsymbol{\Phi}^+\mathbf{y}_0 + \boldsymbol{\Phi}^+\boldsymbol{\xi}$ sépare l'erreur d'approximation de la cible sans bruit de l'amplification du bruit d'étiquetage.

<!--en:190e17de-->
- **Rapport moyen d'énergie :** pour $p \ge n$, l'erreur due au bruit vaut $\sigma_\xi^2$ multiplié par le rapport moyen d'énergie entre caractéristiques de test et d'entraînement sur les $n$ directions singulières.

<!--en:eafb138c-->
::: {.slide title="Pourquoi le surapprentissage devient bénin à grande largeur (p >> n)"}

<!--en:607e82dc-->
[Rapports d'énergie des caractéristiques entre test et entraînement]{.kicker}

<!--en:49638831-->
- **Seuil $p = n = 40$ (catastrophique) :** $\mathbf{v}_n$ correspond à un pincement accidentel sur les $40$ points d'entraînement ($\sigma_{\min}^2/n \approx 10^{-5}$) alors que les entrées de test portent une énergie d'ordre $O(1)$, donnant un rapport d'énergie de $\sim 10^4\times$.

<!--en:5532095f-->
- **Limite large $p = 400$ (surapprentissage bénin) :** le bruit d'étiquetage est absorbé dans des directions de faible variance où les entrées de test ont *elles aussi* de faibles projections, maintenant le rapport moyen d'énergie à $\approx 0.9\times$.

<!--en:0b4839fe-->
::: {.slide title="Diagnostic ou certificat : limites des bornes uniformes"}

<!--en:a201c34f-->
[Ce que la théorie certifie et ce qui reste ouvert]{.kicker}

<!--en:184dea20-->
Comment concilier la borne de marge de Rademacher $\frac{Br}{\gamma\sqrt{n}}$ avec le balayage empirique de double descente ?

<!--en:ac3e4c9f-->
- **Pourquoi $B$ ne peut pas être injecté tel quel a posteriori :** la borne de Rademacher linéaire impose de fixer le rayon de norme $B$ *avant* d'observer $S$. Pour couvrir une norme $\|\hat{\mathbf{w}}\|_2$ dépendant des données, la **minimisation du risque structurel** applique une borne de l'union sur une échelle géométrique de rayons $B_j = 2^j$ avec des budgets d'échec $\delta_j = \frac{\delta}{j(j+1)}$ ($\sum_{j=1}^\infty \delta_j = \delta$), au prix d'au plus un facteur $2$ sur $\|\hat{\mathbf{w}}\|_2$ et d'un terme de confiance en $O\bigl(\sqrt{\frac{\log\log\|\hat{\mathbf{w}}\|_2}{n}}\bigr)$.

<!--en:de987bf8-->
- **Quand le produit de capacité sert de diagnostic plutôt que de borne :** dans ce balayage de régression, $\|\hat{\mathbf{w}}\|_2 r/\sqrt{n}$ suit le pic puis la descente de la MSE de test ($15 \to 1.2$), indiquant dans *quelle* sous-classe atterrit l'interpolant de norme minimale, même si la perte quadratique non bornée sort du cadre du théorème à perte dans $[0, 1]$.

<!--en:1f7befbc-->
- **La frontière ouverte de la théorie de l'apprentissage profond :** la convergence uniforme majore la *pire* fonction d'une classe $\mathcal{F}$ fixée à l'avance, tandis que l'entraînement surparamétré moderne s'appuie sur le **biais implicite de l'optimiseur** (p. ex. norme minimale ou marge maximale) pour sélectionner une solution bénigne au sein d'une classe assez vaste pour mémoriser le bruit.

<!--en:a6fa62f5-->
::: {.slide title="Comparer les cadres d'analyse de la généralisation"}

<!--en:c9af3aca-->
[Modèle unique, famille finie, marge linéaire, régime interpolant]{.kicker}

<!--en:13735e1a-->
| Cadre | Mesure de complexité | Borne / échelle de l'écart de généralisation | Condition clé ou limite |

<!--en:a8f3986d-->
| **Modèle unique fixé** $\{f\}$ | $\mathfrak{R}_n = 0$ | $\sqrt{\frac{\log(2/\delta)}{2n}}$ | $f$ doit être fixé *avant* le tirage du jeu de test $S$ |

<!--en:3da97a0d-->
| **Famille finie de candidats** $\mathcal{F}$ | $\log\lvert\mathcal{F}\rvert$ | $\sqrt{\frac{\log(2\lvert\mathcal{F}\rvert/\delta)}{2n}}$ | La famille $\mathcal{F}$ doit être non adaptative (sans retour de classement) |

<!--en:48726893-->
| **Classe infinie générale** $\mathcal{G}$ | $2\,\mathfrak{R}_n(\mathcal{G})$ | $2\,\mathfrak{R}_n(\mathcal{G}) + \sqrt{\frac{\log(1/\delta)}{2n}}$ | Requiert des pertes bornées dans $[0, 1]$ et des données i.i.d. |

<!--en:8f2cadbb-->
| **Classifieur linéaire à marge** | $\frac{Br}{\gamma\sqrt{n}}$ | $\hat{R}_\gamma(\mathbf{w}) + \frac{2Br}{\gamma\sqrt{n}} + \sqrt{\frac{\log(1/\delta)}{2n}}$ | Indépendant de la dimension ; trivial dès que $Br/\gamma \gtrsim \sqrt{n}$ |

<!--en:6bbb9297-->
| **Réseau ReLU à deux couches** | $\frac{2B_1 B_2 r}{\sqrt{n}}$ | Contrôlé par les normes de chemins $\ell_1 \times \ell_2$ | Indépendant de la largeur, mais les normes entraînées dépassent souvent $\sqrt{n}$ |

<!--en:da427d51-->
| **Interpolant de norme minimale** | $\sigma_{\min}(\boldsymbol{\Phi})$ et rangs effectifs | Erreur de bruit $\frac{\sigma_\xi^2}{n}\sum_i \frac{\|\boldsymbol{\Phi}_{\mathrm{te}}\mathbf{v}_i\|^2/n_{\mathrm{te}}}{\|\boldsymbol{\Phi}\mathbf{v}_i\|^2/n}$ | Dépendant de l'algorithme ; pic en $p = n$, bénin pour $p \gg n$ |

<!--en:81c25b55-->
::: {.slide title="Vérification des acquis : convergence uniforme et double descente"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:6b1fc529-->
1. **Coût en échantillons du doublement d'une grille d'hyperparamètres :** à l'aide de la borne de l'union pour classe finie $n = \frac{\log(2/\delta) + \log\lvert\mathcal{F}\rvert}{2t^2}$, combien d'exemples de validation supplémentaires faut-il pour maintenir une tolérance $t = 0.01$ chaque fois que l'on double le nombre de modèles candidats $\lvert\mathcal{F}\rvert$ ?

<!--en:68165fb2-->
2. **Complexité de Rademacher d'un classifieur interpolant :** supposons qu'une famille de classifieurs binaires $\mathcal{F} \subseteq \{\pm 1\}^{\mathcal{X}}$ puisse pulvériser (c.-à-d. réaliser toute configuration de signes $\boldsymbol{\varepsilon} \in \{\pm 1\}^n$ sur) le jeu d'entraînement $S$. Que valent $\widehat{\mathfrak{R}}_S(\mathcal{F})$ et la borne de risque $0\text{--}1$ de Rademacher correspondante ?

<!--en:3db094a8-->
3. **Distinguer deux ajustements à erreur d'entraînement nulle :** dans le balayage à caractéristiques aléatoires, $p = 42$ et $p = 400$ atteignent tous deux une MSE d'entraînement $\approx 10^{-28}$. Citer trois quantités issues de l'analyse SVD qui distinguent leur comportement en généralisation.

<!--en:557b98b6-->
**Réponses :**

<!--en:58e81bc1-->
1. Doubler $\lvert\mathcal{F}\rvert$ ajoute $\log 2 \approx 0.693$ à $\log\lvert\mathcal{F}\rvert$, ce qui requiert $\frac{\log 2}{2(0.01)^2} \approx 3{,}466$ exemples de validation supplémentaires, quelle que soit la taille initiale de la famille.

<!--en:89419820-->
2. Comme $\mathcal{F}$ reproduit exactement chaque $\boldsymbol{\varepsilon}$, on a $\widehat{\mathfrak{R}}_S(\mathcal{F}) = 1$. Pour la classe de pertes $0\text{--}1$ $\mathcal{G}$, il vient $\widehat{\mathfrak{R}}_S(\mathcal{G}) = \frac{1}{2}\widehat{\mathfrak{R}}_S(\mathcal{F}) = \frac{1}{2}$, de sorte que la pénalité de complexité $2\widehat{\mathfrak{R}}_S(\mathcal{G}) = 1.0$ ($100\%$) rend la borne triviale.

<!--en:15266594-->
3. De $p = 42$ à $p = 400$ : (1) la norme de la solution $\|\mathbf{w}\|_2$ diminue de $\sim 5$ à $0.4$ ; (2) la plus petite valeur singulière $\sigma_{\min}$ remonte de $\sim 0.08$ à $2.8$ ; et (3) le rapport d'énergie entre caractéristiques de test et d'entraînement suivant $\mathbf{v}_{\min}$ chute de $\sim 500$–$800$ à $\sim 2$.

<!--en:058097ff-->
::: {.slide title="Résumé : généralisation et double descente"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:f932efc8-->
| Concept | Forme mathématique | Rôle en statistique et en apprentissage profond |

<!--en:141689ba-->
| **Convergence uniforme** | $\sup_{f \in \mathcal{F}} \lvert\hat{R}_S(f) - R(f)\rvert \le t$ | Protège la sélection de modèle dépendant des données $\hat{f} = \operatorname{argmin}_f \hat{R}_S(f)$ |

<!--en:a9e7841d-->
| **Borne de l'union (classe finie)** | $\lvert\hat{R}_S(f) - R(f)\rvert \le \sqrt{\frac{\log(2\lvert\mathcal{F}\rvert/\delta)}{2n}}$ | Explorer $\lvert\mathcal{F}\rvert$ modèles fixés ne coûte que $\log\lvert\mathcal{F}\rvert$ grâce aux queues exponentielles |

<!--en:e422bab1-->
| **Complexité de Rademacher** | $\widehat{\mathfrak{R}}_S(\mathcal{F}) = \mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\sup_{f \in \mathcal{F}} \frac{1}{n}\sum_i \varepsilon_i f(\mathbf{x}_i)\bigr]$ | La symétrisation par échantillon fantôme ramène l'écart de généralisation à l'ajustement de signes aléatoires |

<!--en:574ed392-->
| **Bornes linéaires et de marge** | $\widehat{\mathfrak{R}}_S(\mathcal{F}) \le \frac{Br}{\sqrt{n}}$ ; $R_{0\text{--}1} \le \hat{R}_\gamma + \frac{2Br}{\gamma\sqrt{n}} + \sqrt{\frac{\log(1/\delta)}{2n}}$ | La capacité dépend du produit de normes $Br/\gamma$, non de la dimension $d$ |

<!--en:53b2afa5-->
| **Pic d'interpolation SVD** | $\mathbf{w} = \boldsymbol{\Phi}^+\mathbf{y} = \sum_{i=1}^q \frac{\langle\mathbf{u}_i, \mathbf{y}\rangle}{\sigma_i}\mathbf{v}_i$ | L'effondrement de $\sigma_{\min}$ en $p = n$ fait exploser $\|\mathbf{w}\|_2$ et l'erreur de test |

<!--en:829a33b5-->
| **Surapprentissage bénin** | $\text{Noise MSE} = \frac{\sigma_\xi^2}{n}\sum_{i=1}^n \frac{\|\boldsymbol{\Phi}_{\mathrm{te}}\mathbf{v}_i\|^2/n_{\mathrm{te}}}{\|\boldsymbol{\Phi}\mathbf{v}_i\|^2/n}$ | Pour $p \gg n$, le bruit est absorbé dans des directions de faible énergie où les caractéristiques de test sont aussi petites |
