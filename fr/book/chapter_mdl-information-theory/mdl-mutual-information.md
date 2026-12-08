<!--en:101c63b8-->
# Information mutuelle

<!--en:e42daee2-->
Les sections précédentes comparaient deux distributions portant sur la même variable, telles qu'une distribution de données et un modèle. De nombreuses questions en apprentissage profond portent au contraire sur un couple de variables : une image et sa légende, deux recadrages d'une même photographie, ou une phrase et sa traduction. Que nous apprend une variable sur l'autre ?

<!--en:0443e33a-->
La mesure classique de dépendance, le coefficient de corrélation, ne détecte que les relations linéaires. Considérons $X\sim\mathcal N(0,1)$ et posons $Y=X^2+0.3\,\epsilon$, où $\epsilon\sim\mathcal N(0,1)$ est un bruit indépendant. Comme $X^3$ est symétrique autour de zéro, $\textrm{Cov}(X,Y)=\mathbb{E}[X^3]=0$, de sorte que la corrélation entre $X$ et $Y$ est nulle. Pourtant, $X$ détermine presque entièrement $Y$ : une fois $X$ connu, $Y$ ne fluctue plus que d'un bruit d'écart-type $0.3$, alors que prise isolément $Y$ s'étale environ de $0$ à $9$. La grandeur que nous définissons dans cette section capte aisément cette dépendance : en fait, elle attribue à ce couple davantage d'information partagée qu'à un couple gaussien bivarié de corrélation $0.9$.

<!--en:c98899c8-->
Ce que nous recherchons, c'est une mesure qui s'annule si et seulement si deux variables sont indépendantes, croît à mesure que leur dépendance se renforce, et demeure inchangée lorsque l'une ou l'autre des variables est réexprimée dans un autre système de coordonnées. Nous disposons déjà exactement de l'outil requis pour la construire : la divergence KL $D_{\textrm{KL}}(P\|Q)$ de la :numref:`sec_mdl-information_theory`, qui d'après l'inégalité de Gibbs est toujours positive et ne s'annule que lorsque $P=Q$. En prenant pour $P$ la vraie loi conjointe du couple et pour $Q$ la loi produit que suivrait ce couple si ses composantes étaient indépendantes, nous obtenons l'*information mutuelle* $I(X;Y)$.

<!--en:3d10eb95-->
Définir l'information mutuelle est immédiat ; tout son intérêt réside dans ce qui en découle. Nous établissons trois résultats fondamentaux. Premièrement, appliquer un traitement à une variable ne peut accroître son information mutuelle avec quoi que ce soit d'autre, de sorte qu'aucune couche d'un réseau de neurones ne porte plus d'information sur l'entrée que la couche située au-dessous d'elle. Deuxièmement, un classifieur ne peut atteindre un taux d'erreur donné que si son entrée véhicule une quantité minimale d'information sur l'étiquette. Troisièmement, la perte de test de tout modèle probabiliste certifie directement un minorant de cette information. Nous abordons ensuite les deux questions fondatrices de Shannon (quelle quantité d'information un canal bruité peut transmettre et quelle quantité minimale un compresseur avec perte doit conserver), ainsi qu'une troisième question issue de la compression : que doit conserver une représentation apprise ? Tout au long de cette section, nous supposons les lois sous-jacentes connues ; estimer l'information mutuelle à partir des seuls échantillons est un problème plus ardu que nous traiterons à la :numref:`sec_mdl-mi-estimation`.

<!--en:b2cdb548-->
Comme précédemment, nous travaillons en nats, où $1$ bit $=\ln 2\approx0.693$ nat. Tous les logarithmes sont népériens ; nous écrivons $\log$ dans les formules générales et $\ln$ lors des évaluations numériques. Nous notons l'entropie binaire $H_b(p)=-p\log p-(1-p)\log(1-p)$.

<!--en:fe0861fb-->
## Mesures de dépendance

<!--en:5668d440-->
Afin de garder un ancrage concret à chaque définition, nous évaluons d'abord chacune d'elles sur une même table de probabilités $2 \times 2$, qui nous servira d'exemple fil conducteur dans toute la section.

<!--en:5c4e12c1-->
### Entropie conjointe et entropie conditionnelle

<!--en:eeb1e15c-->
Soit $X$ un bit équilibré, et soit $Y$ une copie de $X$ inversée avec probabilité $\delta=0.1$. Nous pouvons interpréter $X$ comme un bit émis sur une ligne bruitée et $Y$ comme le bit reçu, ou bien lire $Y$ comme une étiquette binaire et $X$ comme une caractéristique bruitée qui concorde avec elle $90\%$ du temps. La table étant symétrique, rien dans ce qui suit ne dépend de l'interprétation retenue. En indexant les lignes par $x\in\{0,1\}$ et les colonnes par $y\in\{0,1\}$, la distribution de probabilité conjointe s'écrit

<!--en:984850c3-->
et la sommation des lignes et des colonnes donne les marginales $p_X=p_Y=(\tfrac12,\tfrac12)$. Nous appellerons ce couple le *bit inversé*. Dans toute la suite, les indices désignent les variables d'une loi, et nous les omettons dès que les arguments suffisent à lever toute ambiguïté, comme pour la loi conditionnelle $p(y\mid x)$.

<!--en:09415ac1-->
Au-delà des entropies individuelles $H(X)$ et $H(Y)$, un couple de variables aléatoires possède deux entropies naturelles, toutes deux introduites à la :numref:`subsec_mdl-joint-conditional-entropy`. L'*entropie conjointe* est l'entropie du couple vu comme une unique variable aléatoire (comportant ici quatre issues) :

<!--en:a08f5161-->
Pour notre table, $H(X,Y)=-2(0.45\ln0.45)-2(0.05\ln0.05)=1.018$ nat. C'est davantage que les $0.693$ nat d'un seul bit équilibré, mais moins que les $1.386$ nat de deux bits équilibrés indépendants.

<!--en:b22fd943-->
L'*entropie conditionnelle* mesure la surprise qui subsiste en $Y$ une fois $X$ connu. C'est l'entropie moyenne des lignes conditionnelles $p(y\mid x)=p_{X,Y}(x,y)/p_X(x)$ :

<!--en:6e1c3fb8-->
Pour le bit inversé, les deux lignes valent $(0.9,0.1)$ et $(0.1,0.9)$, chacune d'entropie $H_b(0.1)=0.325$ nat, d'où $H(Y\mid X)=0.325$ nat. Même après observation de $X$, $Y$ conserve encore $0.325$ de ses $0.693$ nat initiaux de surprise.

<!--en:cd05760f-->
Remarquons que ces trois nombres vérifient $1.018=0.693+0.325$. C'est la règle de chaînage $H(X,Y)=H(X)+H(Y\mid X)$ de la :numref:`subsec_mdl-joint-conditional-entropy` : la surprise du couple est égale à la surprise en $X$ augmentée de la surprise additionnelle en $Y$ une fois $X$ connu.

<!--en:7dc55780-->
### Information mutuelle

<!--en:6b7f5b0a-->
L'entropie conditionnelle capte la part de surprise en $Y$ que $X$ ne parvient pas à expliquer. Ce que nous voulons à présent, c'est la part que les deux variables partagent. Si $X$ et $Y$ étaient indépendantes, leur loi conjointe serait le produit de leurs marginales, $P_X \otimes P_Y$, plaçant $p_X(x)\,p_Y(y)$ dans chaque cellule. L'*information mutuelle* est la divergence KL de la loi conjointe réelle vers ce produit indépendant :

<!--en:e68b25e0-->
Pour le bit inversé, le produit des marginales attribue $0.25$ à chaque cellule. Le rapport entre la probabilité conjointe et le produit indépendant vaut donc $0.45/0.25=1.8$ sur la diagonale, là où $X$ et $Y$ concordent, et $0.05/0.25=0.2$ hors de la diagonale, là où ils diffèrent. La moyenne des log-rapports sous la loi conjointe donne

<!--en:245c58e4-->
Les concordances surviennent $1.8$ fois plus souvent que ne le prédit l'indépendance, et les discordances cinq fois moins souvent ; l'information mutuelle n'est autre que l'espérance du logarithme de ce facteur. Comme une divergence KL mesure également le surcroît de longueur de code entraîné par l'usage d'un modèle erroné (:numref:`sec_mdl-coding-compression`), $I(X;Y)$ représente le nombre de nats gaspillés par paire par un code qui traite $X$ et $Y$ comme indépendantes. Nous rencontrons exactement cette pénalité dans la :numref:`sec_diffusion-discrete`, lorsqu'un réseau prédit indépendamment deux jetons masqués.

<!--en:98c5546c-->
Nous pouvons également lire l':eqref:`eq_mdl-mut_ent_def` ligne par ligne dans la table. Diviser le numérateur et le dénominateur par $p_X(x)$ transforme le rapport en $p(y\mid x)/p_Y(y)$, réécrivant l'espérance sur les couples comme la moyenne sur $x$ de la divergence KL entre la loi conditionnelle et la loi marginale de $Y$ :

<!--en:e9d68ba3-->
Sous cette forme, l'information mutuelle mesure de combien, en moyenne, l'observation de $x$ écarte la distribution de $Y$ de sa loi marginale. Pour le bit inversé, chaque ligne conditionnelle, $(0.9,0.1)$ ou $(0.1,0.9)$, se situe à $0.9\ln1.8+0.1\ln0.2=0.368$ nat de la marginale $(0.5,0.5)$. Ce point de vue asymétrique est particulièrement naturel lorsque les deux variables jouent des rôles distincts, tels que l'entrée et la sortie d'un encodeur bruité, et nous y reviendrons à la :numref:`sec_mdl-information-bottleneck`.

<!--en:48512817-->
**Proposition (propriétés de l'information mutuelle).** *Pour tout couple $(X,Y)$, $I(X;Y)=I(Y;X)\ge0$, avec égalité si et seulement si $X$ et $Y$ sont indépendantes. Lorsque les entropies mises en jeu sont finies,*

<!--en:b650beb7-->
**Démonstration.** Échanger $X$ et $Y$ laisse le rapport de l':eqref:`eq_mdl-mut_ent_def` inchangé, ce qui établit la symétrie. La positivité et le cas d'égalité découlent immédiatement de l'inégalité de Gibbs appliquée à $P_{X,Y}$ et $P_X \otimes P_Y$ : la divergence KL est positive et s'annule si et seulement si $p_{X,Y}(x,y) = p_X(x)\,p_Y(y)$ partout, ce qui est la définition même de l'indépendance. Pour obtenir les identités d'entropie, scindons le logarithme du rapport en trois termes et passons à l'espérance :

<!--en:cebdd00f-->
Y substituer la règle de chaînage dans ses deux ordres, $H(X,Y) = H(Y) + H(X \mid Y)=H(X)+H(Y\mid X)$, fournit les deux autres expressions. $\blacksquare$

<!--en:40bc1030-->
Ainsi, $X$ en dit exactement autant sur $Y$ que $Y$ en dit sur $X$. La dernière identité interprète l'information mutuelle comme une réduction d'incertitude : observer $X$ abaisse la surprise en $Y$ de $H(Y)$ à $H(Y\mid X)$ (pour le bit inversé, de $0.693$ à $0.325$ nat). La positivité entraîne également l'inégalité de sous-additivité $H(X,Y)\le H(X)+H(Y)$, avec égalité uniquement en cas d'indépendance : un couple ne recèle jamais plus de surprise que ses composantes prises séparément. La :numref:`fig_mdl-mi-overlap` illustre visuellement ces relations ; chaque identité de la proposition n'est qu'une manière différente de lire l'aire de l'intersection.

<!--en:23273e6a-->
![L'information mutuelle $I(X;Y)$ vue comme le recouvrement des entropies $H(X)$ et $H(Y)$ : les croissants représentent les entropies conditionnelles $H(X\mid Y)$ et $H(Y\mid X)$, la réunion représente l'entropie conjointe $H(X,Y)$, et les trois expressions équivalentes de $I(X;Y)$ se lisent directement sur les aires.](../img/mdl-it-mi-overlap.svg)

<!--en:59ef5d84-->
La fonction `mutual_information` ci-dessous implémente l'écriture sous forme de divergence pour toute table conjointe discrète, et nous la réutiliserons tout au long de la section. La cellule vérifie également l'identité $I(X;Y) = H(Y) - H(Y\mid X)$ en calculant la moyenne des entropies des lignes.

<!--en:28d26b1e-->
Les deux expressions renvoient $0.3681$ nat, soit $0.531$ bit : une copie inversée une fois sur dix transmet malgré tout un peu plus d'un demi-bit au sujet de l'original.

<!--en:1e69c8a0-->
### Le couple gaussien

<!--en:5e9063de-->
Jusqu'ici, nous avons manipulé des tables discrètes, alors que la plupart des variables de l'apprentissage profond (activations, gradients et plongements) sont continues. Un cas continu se prête à un calcul intégralement explicite : la loi gaussienne bivariée. Elle constituera notre second exemple fil conducteur et servira de socle tant à la courbe débit-distorsion qu'au goulot d'étranglement de l'information plus loin dans cette section. Pour des densités continues, les entropies discrètes font place aux entropies différentielles $h$ de la :numref:`subsec_mdl-differential-entropy`, lesquelles peuvent être négatives et dépendent des unités de mesure. La définition de l'information mutuelle par la divergence KL échappe à ces deux défauts. Comme l'algèbre de la règle de chaînage n'a jamais reposé sur le caractère discret des variables, $I(X;Y)=h(X)+h(Y)-h(X,Y)=h(Y)-h(Y\mid X)$ dès que ces grandeurs sont finies, où $h(Y\mid X)$ désigne l'entropie différentielle de la densité conditionnelle $p(y\mid x)$, moyennée sur $x$.

<!--en:e8e3b1c9-->
**Proposition (information mutuelle gaussienne).** *Si $(X, Y)$ suit une loi gaussienne bivariée de variances $\sigma_X^2,\sigma_Y^2>0$ et de coefficient de corrélation $\rho$, avec $\rho^2<1$, alors*

<!--en:66c57ba9-->
**Démonstration.** Utilisons $I(X;Y)=h(Y)-h(Y\mid X)$. Une variable gaussienne de variance $\sigma^2$ a pour entropie différentielle $\tfrac12\log(2\pi e\sigma^2)$ (:numref:`subsec_mdl-gaussian-max-entropy`), de sorte que $h(Y)=\tfrac12\log(2\pi e\sigma_Y^2)$. Conditionnellement à $X=x$, $Y$ demeure gaussienne de variance $\sigma_Y^2(1-\rho^2)$, indépendamment de $x$. Il s'agit de la variance du résidu subsistant après soustraction de la meilleure prédiction linéaire de $Y$ à partir de $X$, et pour un couple gaussien bivarié ce résidu est indépendant de $X$ (:numref:`subsec_mdl-mvn-conditioning`). Par conséquent, $h(Y\mid X)=\tfrac12\log\big(2\pi e\sigma_Y^2(1-\rho^2)\big)$, et la différence donne $-\tfrac12\log(1-\rho^2)$. $\blacksquare$

<!--en:dcab4b28-->
Le résultat ne dépend que de $1-\rho^2$, la fraction de la variance de $Y$ laissée inexpliquée par $X$. Remarquons que les unités de $Y$ se sont simplifiées : un premier aperçu de l'invariance par changement de coordonnées démontrée à la :numref:`sec_mdl-mi-nonlinear-correlation`.

<!--en:0c118726-->
Lorsque $\rho = 0$, les variables sont indépendantes et $I(X;Y) = 0$. Lorsque $\rho \to \pm 1$, la densité conjointe s'écrase sur une droite et $I(X;Y) \to \infty$. Entre ces deux extrêmes, $\rho = 0.5$ donne $0.144$ nat, $\rho = 0.9$ donne $0.830$ nat, et $\rho = 0.99$ donne $1.959$ nat. La loi gaussienne bivariée à marginales suivant la loi normale centrée réduite et de corrélation $\rho=0.9$ réapparaîtra tout au long de cette section ; nous l'appellerons le *couple gaussien en $\rho=0.9$*.

<!--en:4b21b2dd-->
Comme le montre la limite $\rho \to \pm 1$, l'information mutuelle peut effectivement être infinie. Ce phénomène se présentera à deux reprises par la suite : pour les couches déterministes d'un réseau de neurones et pour l'encodeur du goulot d'étranglement de l'information. Si $Y=X$ pour une variable aléatoire continue $X$, connaître $X$ fixe $Y$ avec une infinité de décimales, et il en va de même chaque fois que $Y$ est une fonction déterministe de $X$ qui ne prend aucune valeur isolée avec probabilité strictement positive. À l'inverse, une information mutuelle infinie est impossible lorsque $Y$ est discrète d'entropie finie : on a alors $I(X;Y)=H(Y)-H(Y\mid X)\le H(Y)$ quel que soit $X$, où $H(Y\mid X)$ moyenne l'entropie de $p(\cdot\mid x)$ sur $x$. Pour une variable $X$ suivant la loi normale centrée réduite, par exemple, le signe de $X$ porte exactement $\ln 2$ nat. Ce même plafond borne la divergence de Jensen-Shannon de la :numref:`sec_basic_gan` à $\ln 2$ : comme établi dans cette section, elle est égale à l'information mutuelle entre un échantillon et l'étiquette binaire identifiant sa source.

<!--en:b4dc2f6a-->
### Information mutuelle ponctuelle

<!--en:5f9e5e7b-->
L'information mutuelle prend la moyenne sur tous les couples d'issues, ce qui masque quelles paires particulières portent la dépendance. Or c'est souvent une paire précise qui nous intéresse : voir le mot *new* rend-il le mot suivant *york* beaucoup plus probable que par simple hasard ? Le terme sous la somme de l':eqref:`eq_mdl-mut_ent_def` y répond directement. Il s'agit de l'*information mutuelle ponctuelle* (pointwise mutual information),

<!--en:197f55d6-->
qui compare la fréquence d'apparition de la paire particulière $(x, y)$ à celle qu'elle aurait si $X$ et $Y$ étaient indépendantes. Une pmi strictement positive indique que les deux issues s'attirent (elles cooccurrent plus souvent que ne le prédit le hasard), une pmi strictement négative indique qu'elles se repoussent, et $I(X;Y) = \mathbb{E}_{(x,y) \sim P_{X,Y}}[\textrm{pmi}(x,y)]$ mesure leur attraction moyenne. Pour le bit inversé, la pmi vaut $\ln1.8=+0.588$ sur les deux cellules concordantes et $\ln0.2=-1.609$ sur les deux cellules discordantes, soit exactement les logarithmes dont nous avons pris la moyenne plus haut.

<!--en:cf3a3aaf-->
L'information mutuelle ponctuelle est un outil classique du traitement automatique des langues :cite:`Church.Hanks.1990`, où elle permet de distinguer les *collocations*, c'est-à-dire les paires de mots qui vont naturellement ensemble, des mots qui cooccurrent simplement parce que chacun des deux est fréquent. Supposons que nous comptions les paires de mots consécutifs (bigrammes) dans un petit corpus et relevions combien de fois chacun des mots *new*, *machine* et *the* est suivi de *york*, *learning* ou *day* :

<!--en:79e8a1bc-->
| effectif | york | learning | day |

<!--en:800fba53-->
| **new** | 38 | 3 | 9 |

<!--en:b25b4118-->
| **machine** | 1 | 46 | 3 |

<!--en:cc61eb68-->
| **the** | 11 | 21 | 168 |

<!--en:6333785b-->
Les effectifs bruts sont trompeurs ici. « The day » est de loin la paire la plus fréquente ($168$ occurrences contre $38$ pour « new york ») tout simplement parce que *the* et *day* sont tous deux des mots très courants. Le code ci-dessous divise chaque fréquence conjointe par le produit des deux fréquences marginales correspondantes, affiche la pmi obtenue pour quatre paires et renvoie l'information mutuelle de la table complète.

<!--en:caa3d330-->
Une fois corrigées des fréquences marginales, les véritables collocations remontent en tête : « new york » obtient un score de $1.52$ nat et « machine learning » de $1.37$, tandis que la paire fréquente « the day » n'atteint que $0.34$. De son côté, « the york » présente un score négatif de $-1.11$ nat, apparaissant environ trois fois moins souvent que ne le prédirait l'indépendance. L'information mutuelle de la table, égale à $0.41$ nat, résume la force moyenne avec laquelle le premier mot contraint le second. Cette même correction par les marginales réapparaît dans les plongements lexicaux appris ([:numref:`sec_word2vec`]{.content-hidden when-profile="staging"}[:numref:`sec_lm_word_embeddings`]{.content-visible when-profile="staging"}) : en entraînant un modèle skip-gram à distinguer les paires observées de mots voisins de $K$ paires aléatoires, nous factorisons implicitement la matrice des informations mutuelles ponctuelles décalées, $\textrm{pmi}(x,y)-\log K$ :cite:`Levy.Goldberg.2014`, comme l'établit l'exercice :exref:`ex_mdl-mutual-information-negative-sampling-pmi` de la :numref:`sec_mdl-mi-estimation`.

<!--en:84bb4f3c-->
### Information mutuelle et corrélation

<!--en:0e5d3d2c-->
Le coefficient de corrélation $\rho(X,Y)=\textrm{Cov}(X,Y)/(\sigma_X\sigma_Y)$ de la :numref:`sec_mdl-joint-distributions` ne détecte que la dépendance linéaire : avoir $\rho(X,Y)=0$ n'implique nullement l'indépendance. L'information mutuelle, au contraire, s'annule si et seulement si les variables sont indépendantes. Revenir à notre exemple d'ouverture rend cette différence tangible.

<!--en:a3b51e4e-->
Soient $X \sim \mathcal{N}(0, 1)$ et $Y = X^2 + 0.3\,\epsilon$ avec $\epsilon \sim \mathcal{N}(0,1)$ indépendant, un couple de corrélation $\rho=0$. Écrire $I(X;Y)=h(Y)-h(Y\mid X)$ permet d'évaluer l'information mutuelle au moyen d'intégrales unidimensionnelles. Conditionnellement à $X=x$, le seul aléa qui subsiste en $Y$ est le bruit additif, et translater une distribution de la constante connue $x^2$ laisse l'entropie différentielle inchangée, de sorte que $h(Y\mid X)=h(0.3\,\epsilon)=\tfrac12\ln(2\pi e\cdot0.09)=0.215$ nat. Avant de calculer numériquement $h(Y)$, nous pouvons la majorer analytiquement : $Y$ a pour variance $\textrm{Var}(X^2)+0.09=2.09$ et, parmi toutes les densités de variance fixée, la gaussienne maximise l'entropie différentielle (:numref:`subsec_mdl-gaussian-max-entropy`), ce qui donne $h(Y)\le\tfrac12\ln(2\pi e\cdot2.09)=1.79$ nat et donc $I(X;Y)\le1.79-0.215=1.57$ nat. Comme la densité marginale de $Y$ est un mélange continu sur $x$, $p_Y(y)=\int\mathcal N(x;0,1)\,\mathcal N(y;x^2,0.09)\,dx$, dépourvu d'expression analytique fermée, nous l'intégrons numériquement afin d'obtenir $h(Y)$.

<!--en:52ac87e2-->
Le couple partage $1.141$ nat. Cette valeur se situe nettement sous notre majorant gaussien de $1.57$ nat parce que la densité de $Y$, concentrée près de zéro et dotée d'une longue queue à droite, est loin d'être gaussienne. Dans le même temps, elle dépasse les $0.830$ nat du couple gaussien en $\rho=0.9$, alors même que sa corrélation linéaire est nulle. La :numref:`fig_mdl-mi-corr-vs-mi` compare côte à côte ces trois situations.

<!--en:a69280fc-->
![Trois couples comparés sous l'angle de la corrélation et de l'information mutuelle. (a) Un couple gaussien de corrélation $0.9$. (b) $Y=X^2+0.3\epsilon$, dont la corrélation s'annule par symétrie bien que $X$ détermine presque entièrement $Y$ ; noter l'échelle verticale différente en (b). (c) Un couple indépendant. La corrélation est incapable de distinguer (b) de (c), tandis que l'information mutuelle classe (b) au-dessus de (a).](../img/mdl-it-mi-corr-vs-mi.svg)

<!--en:190ed4d7-->
Corrélation et information mutuelle diffèrent sur un second point fondamental : leur comportement sous un changement de coordonnées. Mesurer une température en degrés Fahrenheit plutôt qu'en degrés Celsius, ou enregistrer un prix sur une échelle logarithmique, ne change strictement rien à ce que cette variable révèle sur le reste ; une mesure rigoureuse de dépendance se doit donc de rester invariante.

<!--en:c93a9b4c-->
**Proposition (invariance par reparamétrage).** *Soient $\phi$ et $\psi$ deux applications inversibles agissant sur les valeurs de $X$ et de $Y$. Alors $I(\phi(X);\psi(Y))=I(X;Y)$.*

<!--en:23df772b-->
**Démonstration.** Pour des variables discrètes, des applications inversibles ne font que réétiqueter les issues : la loi conjointe de $(\phi(X), \psi(Y))$ attribue aux issues réétiquetées les mêmes probabilités que celle de $(X, Y)$, laissant la somme de l':eqref:`eq_mdl-mut_ent_def` inchangée. Pour des variables continues, nous démontrons ici le cas régulier afin d'en dégager le mécanisme ; la :numref:`subsec_mdl-dpi` lèvera l'hypothèse de régularité. Supposons $\phi$ et $\psi$ continûment dérivables d'inverses continûment dérivables, et effectuons le changement de variables $(x, y) \mapsto (\phi(x), \psi(y))$. La densité conjointe du couple transformé au point $(\phi(x),\psi(y))$ vaut $p_{X,Y}(x,y)\,|\det D\phi(x)|^{-1}|\det D\psi(y)|^{-1}$, tandis que les deux densités marginales acquièrent respectivement les facteurs $|\det D\phi(x)|^{-1}$ et $|\det D\psi(y)|^{-1}$. Ces facteurs jacobiens se simplifient dans le rapport de densités, de sorte que l'intégrande de l':eqref:`eq_mdl-mut_ent_def` prend la même valeur aux points correspondants et que son espérance demeure inchangée. Un ensemble de points exceptionnels de probabilité nulle, tel que l'origine pour $x\mapsto x^3$, n'affecte pas l'intégrale. $\blacksquare$

<!--en:94da0b0b-->
L'entropie différentielle ne jouit pas de cette invariance, son facteur jacobien n'ayant rien avec quoi se simplifier, raison pour laquelle $h$ dépend des unités. La corrélation, quant à elle, n'est préservée que par les transformations affines (au signe près). Appliquer la bijection $x\mapsto x^3$ à la première coordonnée du couple gaussien en $\rho=0.9$, par exemple, laisse l'information mutuelle fixée à $0.830$ nat, tandis que la corrélation chute de $0.9$ à $3\rho/\sqrt{15}=0.697$ (puisque $\mathbb{E}[X^3Y]=3\rho$ et $\textrm{Var}(X^3)=15$ pour $X$ suivant la loi normale centrée réduite). L'information mutuelle demande si deux variables portent de l'information l'une sur l'autre dans *n'importe quel* système de coordonnées, et non si elles ont la particularité de s'aligner le long d'une droite.

<!--en:49768418-->
## Traitement et prédiction

<!--en:c38ba4fc-->
Établissons à présent les trois résultats annoncés en introduction. Les deux premiers sont des limites fondamentales : traiter des données ne peut créer d'information, et une prédiction exacte en exige une quantité minimale. Tous deux découlent d'une même identité, la règle de chaînage pour l'information mutuelle. Le troisième résultat transforme la perte d'entropie croisée de tout modèle probabiliste en un minorant direct de l'information portée par son entrée.

<!--en:f53934d2-->
### Information mutuelle conditionnelle et règle de chaînage

<!--en:5397a8eb-->
Prolongeons d'une étape l'exemple du bit inversé. Supposons que $Z$ soit obtenu en inversant $Y$ une seconde fois, indépendamment, avec probabilité $0.2$ : un bit équilibré transmis à travers deux lignes bruitées en série, ou une étiquette suivie d'une caractéristique bruitée puis d'une copie bruitée de cette caractéristique (:numref:`fig_mdl-it-bsc-chain`). Deux inversions en série agissent comme une unique inversion : le bit arrive inversé si et seulement si exactement l'une des deux lignes l'inverse, ce qui se produit avec probabilité $0.1\cdot0.8+0.9\cdot0.2=0.26$. Le couple $(X,Z)$ est donc un bit inversé de paramètre $\delta=0.26$, ce qui donne $I(X;Z)=\ln2-H_b(0.26)=0.120$ nat. La seconde ligne bruitée a effacé les deux tiers des $0.368$ nat que portait $Y$.

<!--en:22e280fd-->
![Deux inversions en série : un bit équilibré $X$ est inversé avec probabilité $0.1$ pour donner $Y$, et $Y$ est inversé avec probabilité $0.2$ pour donner $Z$ ; les deux inversions se composent en une unique inversion de probabilité $0.26$. La seconde inversion détruit les deux tiers de l'information, et $I(X;Z\mid Y)=0$ exprime que $Z$ ne sait rien de plus sur $X$ que ce que $Y$ sait déjà.](../img/mdl-it-bsc-chain.svg)

<!--en:d1a95bb9-->
En présence de trois variables, une question nouvelle se pose : quelle quantité d'information $X$ et $Y$ partagent-elles une fois $Z$ déjà connu ? Tout comme l'entropie, l'information mutuelle possède une version conditionnelle :

<!--en:873d43c4-->
où $H(X\mid Y,Z)$ désigne l'entropie conditionnelle de $X$ sachant le couple $(Y,Z)$. Écrire chaque entropie conditionnelle comme une espérance et regrouper les logarithmes conduit à l'écriture sous forme de divergence $I(X; Y \mid Z) = \mathbb{E}_{z}\big[D_{\textrm{KL}}(P_{X,Y \mid z}\,\|\, P_{X \mid z} \otimes P_{Y \mid z})\big]$, qui n'est autre que l'information mutuelle ordinaire moyennée sur les lois conditionnelles associées à chaque valeur de $z$. Étant une espérance de divergences KL, $I(X; Y \mid Z)$ est toujours positive, et ne s'annule que si et seulement si $X$ et $Y$ sont conditionnellement indépendantes sachant $Z$.

<!--en:852dd854-->
Cette définition nous permet de scinder en deux parties l'information que le couple $(Y,Z)$ porte sur $X$. Retrancher et ajouter $H(X\mid Z)$ dans $I(X;Y,Z)=H(X)-H(X\mid Y,Z)$ donne

<!--en:4e9e1e79-->
Cette identité est la *règle de chaînage pour l'information mutuelle*, et elle reste valable en toute généralité lorsque chaque terme s'écrit sous forme de divergence KL. En clair, ce que $(Y,Z)$ révèle sur $X$ est égal à ce que révèle $Z$ augmenté de ce qu'ajoute $Y$ une fois $Z$ connu. Nous pouvons tout aussi bien conditionner par rapport à $Y$ en premier. Pour nos deux inversions en série, les deux ordres décomposent le même total de deux façons. Comme $Z$ est engendré à partir de $Y$ et d'un bruit indépendant, une fois $Y$ connu, $Z$ n'apporte plus rien sur $X$ : $I(X;Z\mid Y)=0$, de sorte qu'en plaçant $Y$ en premier nous obtenons $I(X;Y,Z)=I(X;Y)+0=0.368$ nat. Placer $Z$ en premier décompose ces mêmes $0.368$ nat sous la forme $I(X;Z)+I(X;Y\mid Z)=0.120+I(X;Y\mid Z)$, ce qui laisse $I(X;Y\mid Z)=0.248$ nat. Ici, conditionner par rapport à $Z$ a réduit ce que $Y$ révèle sur $X$, parce que $Z$ détient déjà une partie de cette information. Comme nous allons le voir dès la sous-section suivante, le conditionnement peut toutefois aussi *accroître* l'information mutuelle.

<!--en:d2282988-->
### L'inégalité de traitement des données

<!--en:3f8a6e7a-->
Dans un réseau de neurones, chaque couche cachée est calculée à partir de la couche située au-dessous d'elle, elle-même calculée à partir de l'entrée. Un tel traitement peut-il jamais créer sur l'entrée une information que la couche précédente ne contenait pas déjà ? Pour nos deux lignes bruitées, la réponse était négative, et la raison ne tient nullement au cas particulier des bits.

<!--en:c14ceaab-->
Trois variables aléatoires $X, Y, Z$ forment une *chaîne de Markov*, notée $X \to Y \to Z$, lorsque $Z$ ne dépend de $(X, Y)$ qu'à travers $Y$, autrement dit $p(z \mid x, y) = p(z \mid y)$. C'est exactement la structure d'un traitement séquentiel : $Y$ est produit à partir de $X$ (une mesure, une carte de caractéristiques ou une couche cachée), puis $Z$ est calculé à partir de $Y$ seul, éventuellement avec un nouvel aléa indépendant. De manière équivalente, $X$ et $Z$ sont conditionnellement indépendantes sachant $Y$, de sorte que $I(X; Z \mid Y) = 0$.

<!--en:0280bcdf-->
**Proposition (inégalité de traitement des données).** *Si $X \to Y \to Z$ est une chaîne de Markov et que les entropies mises en jeu sont finies, alors*

<!--en:62d792b6-->
*avec égalité si et seulement si $I(X; Y \mid Z) = 0$, c'est-à-dire si et seulement si $X \to Z \to Y$ est également une chaîne de Markov* :cite:`Cover.Thomas.1999`.

<!--en:29c52487-->
**Démonstration.** Développons $I(X; Y, Z)$ par la règle de chaînage dans les deux ordres :

<!--en:cbde2c4e-->
Par la propriété de Markov, le dernier terme s'annule, laissant $I(X; Z) = I(X; Y) - I(X; Y \mid Z) \leq I(X; Y)$, puisque l'information mutuelle conditionnelle est positive. Il y a égalité si et seulement si $I(X; Y \mid Z) = 0$. $\blacksquare$

<!--en:77a85d9d-->
Aucun traitement appliqué à $Y$, qu'il soit déterministe ou aléatoire, ne peut accroître l'information qu'elle porte sur $X$. Pour nos deux inversions en série, l'inégalité s'écrit simplement $0.120 \le 0.368$.

<!--en:16d0730e-->
Remarquons que cette inégalité repose strictement sur la structure de chaîne de Markov, et non sur le conditionnement en général : hors d'une chaîne de Markov, conditionner peut faire naître une dépendance là où il n'en existait aucune. Supposons que $X$ et $Y$ soient deux bits équilibrés indépendants et que $Z = X \oplus Y$ soit leur ou exclusif. Marginalement, $X$ et $Y$ ne partagent aucune information ; pourtant, dès que $Z$ est révélé, $Y$ détermine $X$ intégralement. Le code ci-dessous calcule les informations mutuelles tant pour les deux inversions en série que pour ce triplet XOR.

<!--en:c543dbf4-->
Pour les deux inversions, $I(X; Z \mid Y) = 0$ confirme numériquement la propriété de Markov, et les deux décompositions par la règle de chaînage de $I(X; Y, Z)$ donnent bien $0.3681$ nat. Pour le ou exclusif, conditionner par rapport à $Z$ fait bondir l'information mutuelle entre $X$ et $Y$ de $0$ jusqu'à la valeur maximale d'un bit, $\ln2=0.693$ nat.

<!--en:e556ae03-->
Dans quel cas un traitement ne perd-il aucune information ? D'après la proposition, l'égalité a lieu si et seulement si $X\to Z\to Y$ est aussi une chaîne de Markov, ce qui signifie que $Z$ conserve tout ce que $Y$ nous apprend sur $X$. Une transformation inversible $Z=g(Y)$ y parvient évidemment, puisque $Y$ peut être reconstruit à partir de $Z$. Mais une application peut également écarter une partie de $Y$ sans perdre la moindre information sur $X$, pourvu que ce qu'elle écarte n'ait aucun lien avec $X$. Par exemple, le nombre total de piles dans une suite de lancers de pièce préserve tout ce que la suite révèle sur le biais de la pièce, car l'ordre des lancers ne porte aucune information sur ce biais. Tout résumé $T(Y)$ jouissant de cette propriété (de sorte que $p(x \mid y)$ ne dépend de $y$ qu'à travers $T(y)$, et donc que $I(X;T(Y))=I(X;Y)$) est appelé une *statistique exhaustive* (sufficient statistic). Les statistiques exhaustives d'une famille exponentielle (:numref:`sec_mdl-exponential-family`) sont précisément des résumés de cette nature, où $Y$ joue le rôle des données et $X$ celui du paramètre $\theta$ (muni d'une loi a priori afin que $I(\theta;Y)$ soit bien définie).

<!--en:68b7cba0-->
L'inégalité de traitement des données elle-même ne requiert ni entropies finies ni densités. Comme l'information mutuelle est une divergence KL et qu'aucune transformation des données, aléatoire ou déterministe, ne peut accroître une divergence KL (la :numref:`subsec_mdl-f-div-data-processing` le démontre sur les ensembles dénombrables, et le résultat vaut en toute généralité), l'exercice :exref:`ex_mdl-mutual-information-dpi-from-f-divergence` en tire une démonstration générale de l'inégalité. Appliquer successivement l'inégalité à une bijection puis à sa réciproque fournit également l'invariance par reparamétrage de la :numref:`sec_mdl-mi-nonlinear-correlation` sans aucune hypothèse de régularité.

<!--en:2e54e127-->
Appliquée aux réseaux profonds, l'inégalité de traitement des données prête aisément à contresens. Les couches d'un réseau forment une chaîne de Markov $X \to Z_1 \to Z_2 \to \cdots$, de sorte que $I(X; Z_\ell)$ ne peut croître avec la profondeur $\ell$. D'ici la fin de cette section, notons désormais $Y$ une étiquette de prédiction plutôt que la variable intermédiaire d'une chaîne. Tout ce qu'un réseau sait de l'étiquette doit transiter par l'entrée, si bien que $Y \to X \to Z_1 \to Z_2 \to \cdots$ forme également une chaîne de Markov et que $I(Y; Z_\ell)$ ne peut pas non plus croître avec $\ell$. Aucune architecture ne saurait faire surgir sur l'étiquette une information absente de l'entrée, et aucune couche ultérieure ne peut récupérer une information qu'une couche antérieure a jetée.

<!--en:d40c7a80-->
Cela ne signifie *pas* que la profondeur soit inutile. Les couches cachées n'ajoutent aucune information sur l'étiquette ; elles réorganisent l'information existante afin qu'une couche finale simple puisse la lire directement. Supposons que l'étiquette $Y$ soit un bit équilibré, et que l'entrée $X \in \mathbb{R}^2$ suive la loi uniforme sur le cercle de rayon $1$ lorsque $Y=0$ et sur le cercle de rayon $2$ lorsque $Y=1$. L'entrée détermine exactement l'étiquette, de sorte que $I(Y;X)=\ln2$, mais aucune droite ne sépare deux cercles concentriques. Le meilleur classifieur linéaire place sa frontière de décision tangentiellement au cercle intérieur : il classe correctement tout le cercle intérieur, ainsi que le tiers du cercle extérieur situé au-delà de la droite, atteignant une exactitude de $2/3$. Appliquons maintenant une unique caractéristique non linéaire $Z=\|X\|^2$, qui ne prend que les valeurs $1$ et $4$. Un simple seuil placé entre elles classe parfaitement chaque point, bien que $I(Y;Z)=\ln2$ ne dépasse nullement $I(Y;X)$. La transformation n'a ajouté aucune information, mais l'a rendue intégralement lisible de manière linéaire. L'exercice :exref:`ex_mdl-mutual-information-usable-information` formalise une notion d'information exploitable qui ne comptabilise que ce qu'une famille restreinte de classifieurs est capable d'extraire.

<!--en:1ad93300-->
Une dernière mise en garde s'impose au sujet de la chaîne d'entrée $X \to Z_1 \to Z_2 \to \cdots$. Pour une couche déterministe, $H(Z_\ell\mid X)=0$. Si la représentation est discrète ou quantifiée, $I(X;Z_\ell)$ se réduit simplement à l'entropie $H(Z_\ell)$ ; si elle est continue, $I(X;Z_\ell)$ est typiquement infinie (:numref:`subsec_mdl-mi-gaussian`). En tant que mesure de ce qu'une couche conserve de son entrée, $I(X;Z_\ell)$ n'a donc de sens que lorsque la couche injecte du bruit ou produit une sortie discrète.

<!--en:4968dd42-->
### Inégalité de Fano

<!--en:91fffbba-->
Une prédiction exacte exige de l'information mutuelle. Un classifieur qui atteint $5\%$ d'erreur sur $1{,}000$ classes doit recevoir une entrée portant l'essentiel de l'entropie de l'étiquette, et l'inégalité de Fano nous indique exactement quelle quantité est requise.

<!--en:cefdef4c-->
**Proposition (inégalité de Fano).** *Soit $Y$ une variable prenant ses valeurs dans un ensemble à $k$ éléments, soit $\hat Y=g(X)$ un estimateur quelconque de $Y$ calculé à partir de $X$ et prenant ses valeurs dans ce même ensemble, et soit $P_e=P(\hat Y\ne Y)$ sa probabilité d'erreur. Alors*

<!--en:37450ab4-->
Le membre de gauche admet une interprétation limpide en termes de codage, comme coût de réparation de l'estimation $\hat Y$ : il faut $H_b(P_e)$ nats pour indiquer si $\hat Y$ est erronée et, chaque fois qu'elle l'est (avec probabilité $P_e$), au plus $\log(k-1)$ nats pour préciser laquelle des $k-1$ autres étiquettes est la bonne. Quiconque dispose à la fois de l'estimation et de sa réparation connaît exactement $Y$, de sorte que cette réparation ne peut coûter moins que l'incertitude sur $Y$ laissée par $\hat Y$, laquelle, par traitement des données, est au moins égale à l'incertitude laissée par $X$.

<!--en:2448cdd3-->
La démonstration convertit cette intuition en une borne exacte grâce à un unique artifice : une variable indicatrice signalant la survenue d'une erreur. Tout le reste découle de la règle de chaînage.

<!--en:116d0fb8-->
**Démonstration.** Soit $W = \mathbf{1}\{\hat Y \neq Y\}$ l'indicatrice d'erreur. Développons de deux manières $H(W, Y \mid \hat Y)$, l'incertitude résiduelle portant conjointement sur l'erreur et sur la vraie étiquette sachant l'estimation. D'une part, $W$ est entièrement déterminée par $(Y,\hat Y)$ et n'ajoute donc aucune entropie, si bien que $H(W, Y \mid \hat Y) = H(Y \mid \hat Y)$. D'autre part, la règle de chaînage donne $H(W, Y \mid \hat Y) = H(W \mid \hat Y) + H(Y \mid W, \hat Y)$, dont nous majorons séparément chacun des deux termes :

<!--en:a03058b1-->
* Le conditionnement ne peut accroître l'entropie, puisque $H(W)-H(W\mid\hat Y)=I(W;\hat Y)\ge0$. Par conséquent, $H(W \mid \hat Y) \leq H(W) = H_b(P_e)$.

<!--en:b4727a8a-->
* Lorsque $W=0$, l'étiquette coïncide avec $\hat Y$ et ne présente aucune incertitude. Lorsque $W=1$ (ce qui survient avec probabilité $P_e$), l'étiquette doit être l'une des $k-1$ valeurs distinctes de $\hat Y$, de sorte que son entropie vaut au plus $\log(k-1)$. En prenant la moyenne sur $W$, on obtient $H(Y \mid W, \hat Y) \leq P_e \log(k-1)$.

<!--en:87d032b9-->
En réunissant ces deux majorations, il vient $H(Y\mid\hat Y)\le H_b(P_e)+P_e\log(k-1)$. Enfin, comme $\hat Y$ est calculé uniquement à partir de $X$, le triplet $Y \to X \to \hat Y$ forme une chaîne de Markov, et l'inégalité de traitement des données donne $I(Y; \hat Y) \leq I(Y; X)$, ou de manière équivalente $H(Y \mid \hat Y) \geq H(Y \mid X)$. $\blacksquare$

<!--en:f278d399-->
Notons que le décompte des $k-1$ étiquettes restantes à la seconde étape repose sur le fait que $\hat Y$ prend ses valeurs dans le même ensemble d'étiquettes. Si le classifieur est autorisé à répondre « abstention », il faut remplacer $\log(k-1)$ par $\log k$, sans quoi l'inégalité énoncée tombe en défaut : pour un bit équilibré $Y$ indépendant de $X$ et un classifieur qui s'abstient systématiquement, $P_e=1$ et le membre de gauche devient $H_b(1)+\ln1=0$, valeur strictement inférieure à $H(Y\mid X)=\ln2$.

<!--en:9b230c79-->
Dans le cas le plus simple, la borne de Fano est exacte. Pour le bit inversé muni de l'estimateur $\hat Y=X$, nous avons $P_e=0.1$ et $k=2$, de sorte que le membre de gauche vaut $H_b(0.1)+0.1\ln1=0.325$, égal à $H(Y\mid X)$.

<!--en:1b828271-->
Aucun classifieur, quels que soient son architecture ou son procédé d'entraînement, ne peut battre la borne de Fano. Pour $1{,}000$ classes équilibrées, $H(Y)=\ln1000=6.91$ nats ; isoler $I(X;Y)$ dans l':eqref:`eq_mdl-fano` indique l'information mutuelle minimale requise pour atteindre chaque taux d'erreur visé.

<!--en:a594b16d-->
Descendre à $5\%$ d'erreur exige au moins $6.36$ des $6.91$ nats d'entropie de l'étiquette ($92\%$ du total), et même un classifieur qui se trompe une fois sur deux a besoin de $2.76$ nats, soit les deux cinquièmes du total.

<!--en:eee66f95-->
### Le certificat de perte

<!--en:44130fe4-->
L'inégalité de Fano convertit un taux d'erreur de classification en un minorant de l'information mutuelle. Un modèle de langage, toutefois, n'est pas évalué par un taux d'erreur binaire ; comme presque tout modèle entraîné par maximum de vraisemblance, il affiche plutôt une perte d'entropie croisée. Or cette perte fournit elle aussi un minorant de l'information mutuelle, et sa démonstration tient en trois lignes.

<!--en:e01c2f93-->
**Proposition (une perte certifie de l'information).** *Soit $q(y\mid x)$ un modèle quelconque de l'étiquette sachant l'entrée, de perte d'entropie croisée $L=\mathbb{E}[-\log q(Y\mid X)]$ sous $P_{X,Y}$. Alors*

<!--en:00387ed3-->
*et, pour $k$ classes équilibrées, $I(X;Y)\ge\log k-L$.*

<!--en:7d2fe50e-->
**Démonstration.** Par définition, $I(X;Y)=H(Y)-H(Y\mid X)$. Pour chaque $x$, l'entropie croisée de $q(\cdot\mid x)$ sous $p(\cdot\mid x)$ excède la vraie entropie conditionnelle de $p(\cdot\mid x)$ de la quantité $D_{\textrm{KL}}(p(\cdot\mid x)\,\|\,q(\cdot\mid x))\ge0$ (:numref:`sec_mdl-information_theory`). Prendre la moyenne sur $x$ donne $H(Y\mid X)\le L$, et retrancher cette inégalité de $H(Y)$ achève la démonstration. $\blacksquare$

<!--en:407f8237-->
Comme la perte évaluée sur un jeu de test mis de côté estime $L$, la perte de test de tout classifieur ou modèle de langage certifie directement un minorant de l'information portée par son entrée. Par exemple, un classifieur à $10$ classes équilibrées présentant une perte de test de $0.3$ nat certifie que son entrée véhicule au moins $\ln10-0.3=2.0$ des $2.30$ nats de l'étiquette. La borne demeure valide même si le modèle est mal calibré ou médiocrement entraîné ; un modèle plus faible certifie simplement un minorant plus modeste. Il s'agit de la borne variationnelle due à :citet:`Barber.Agakov.2003` où un classifieur joue le rôle de décodeur, et la :numref:`sec_mdl-mi-variational-bounds` l'étend à une plus large famille d'estimateurs d'information mutuelle.

<!--en:fddc9ba5-->
Ce certificat est exact si et seulement si $q(y\mid x)$ coïncide avec la vraie loi conditionnelle $p(y\mid x)$. Sur le bit inversé, un modèle qui prédit $\hat Y=X$ avec un niveau de confiance $c$ subit une perte espérée $L=-0.9\log c-0.1\log(1-c)$, que nous évaluons ci-dessous pour quatre niveaux de confiance.

<!--en:b5bf877e-->
Seul le modèle calibré ($c=0.9$) certifie la totalité des $0.368$ nat. Un modèle trop confiant ($c=0.99$) paie une lourde pénalité à chacune de ses erreurs et ne certifie que $0.22$ nat, tandis qu'un modèle manquant de confiance ($c=0.6$) n'en certifie que $0.14$. Pourtant, les quatre modèles font exactement les mêmes prédictions dures et se trompent $10\%$ du temps, si bien que l'inégalité de Fano, qui ne voit que le taux d'erreur, certifie la totalité des $0.368$ nat pour chacun d'eux. La perte d'entropie croisée inspecte également les probabilités prédites, et pénalise le défaut de calibration. Ces deux résultats majorent la même entropie conditionnelle $H(Y\mid X)$ (Fano par un taux d'erreur, le certificat par une perte), transformant chaque majorant en un minorant de $I(X;Y)$. En réalité, les deux sont plus étroitement liés encore qu'il n'y paraît : l'exercice :exref:`ex_mdl-mutual-information-certificate-and-fano` montre que la borne de Fano n'est autre que le certificat de perte d'un modèle particulier, et qu'un classifieur bien calibré qui sait reconnaître quand il est incertain peut certifier strictement davantage.

<!--en:a19060e9-->
## Communication et compression

<!--en:dfe25c75-->
Shannon a posé deux questions d'ingénierie fondatrices dont les réponses s'avèrent être respectivement un maximum et un minimum d'information mutuelle : quelle quantité d'information un canal bruité peut transporter de manière fiable, et quelle quantité minimale d'information un compresseur avec perte doit conserver. Les lecteurs principalement intéressés par l'apprentissage de représentations peuvent parcourir rapidement la capacité du canal en première lecture ; la théorie débit-distorsion est en revanche essentielle, car la dernière partie de cette section s'appuie directement sur elle.

<!--en:0efd7e03-->
### Capacité du canal

<!--en:8a9e12e9-->
Quelle quantité d'information peut survivre à une ligne de communication qui inverse chaque bit indépendamment avec probabilité $\delta$ ? Un *canal* sans mémoire est défini par une loi conditionnelle $p(y\mid x)$ appliquée indépendamment à chaque symbole d'entrée, chaque symbole émis comptant pour une utilisation du canal. Notre bit inversé est exactement un tel canal, d'entrée $X$ et de sortie $Y$. Bien que le bruit du canal soit fixé, l'émetteur reste libre de choisir la loi d'entrée $p(x)$. La *capacité* du canal est l'information mutuelle maximale atteignable sur l'ensemble des lois d'entrée possibles, mesurée en nats par utilisation :

<!--en:56bb54e2-->
Un émetteur qui transmet presque uniquement des zéros sous-exploite le canal, puisqu'une telle entrée ne porte d'emblée que peu d'entropie. Le théorème du codage de canal de Shannon confère à cette grandeur son sens opérationnel. En définissant le *débit* d'un code comme le nombre de nats de message transmis par utilisation du canal, Shannon a démontré qu'en codant conjointement de longs blocs de symboles, on peut transmettre de manière fiable (avec une probabilité d'erreur aussi faible qu'on le souhaite) à tout débit strictement inférieur à $C$, tandis qu'une communication fiable est impossible à tout débit strictement supérieur à $C$ :cite:`Shannon.1948,Cover.Thomas.1999`. Nous énonçons ce théorème sans démonstration.

<!--en:6cbd7c60-->
Pour le canal à inversion de bit, appelé *canal binaire symétrique* (binary symmetric channel), le calcul de la capacité tient en une ligne. Écrivons $I(X;Y)=H(Y)-H(Y\mid X)$. Chaque ligne de $p(y\mid x)$ est égale à $(1-\delta,\delta)$ à l'ordre près, de sorte que $H(Y\mid X)=H_b(\delta)$ quelle que soit la loi d'entrée. Par ailleurs, $H(Y)\le\ln2$, avec égalité si et seulement si $Y$ suit la loi uniforme. Comme $P(Y=1)=\delta+P(X=1)(1-2\delta)$, dès que $\delta\ne\tfrac12$, la sortie est uniforme si et seulement si l'entrée est uniforme. Il s'ensuit que

<!--en:1625d486-->
atteinte pour une entrée uniforme. En $\delta=0.1$, on retrouve les $0.368$ nat de notre bit inversé (dont l'entrée était déjà uniforme) ; pour les deux lignes en série ($\delta=0.26$), la capacité tombe à $0.120$ nat. En $\delta=\tfrac12$, la sortie est indépendante de l'entrée et la capacité s'annule. En $\delta=1$, la capacité remonte à la pleine valeur $\ln2$ nat, puisqu'un récepteur sachant que chaque bit est inversé n'a qu'à l'inverser à nouveau : le bruit ne détruit d'information que dans la mesure où le récepteur ne peut le prédire. Le code ci-dessous fait d'abord varier la loi d'entrée pour le canal $\delta=0.1$, puis fait varier la probabilité d'inversion $\delta$ sous une entrée uniforme.

<!--en:fd72b7d0-->
Une entrée qui n'envoie un $1$ que $10\%$ du temps n'a que $H_b(0.1)=0.325$ nat à offrir et n'en fait passer que $0.146$, soit les deux cinquièmes de ce qu'atteint l'entrée uniforme. Le panneau gauche de la :numref:`fig_mdl-it-capacity-rd` trace la capacité en fonction de $\delta$. Les réseaux de neurones renferment leurs propres canaux : le dropout efface une caractéristique avec probabilité $\alpha$ et la laisse passer sinon, et l'exercice :exref:`ex_mdl-information-theory-binary-channels` montre qu'une caractéristique binaire peut y faire transiter au plus $(1-\alpha)\ln2$ nat.

<!--en:f3270016-->
![Les deux courbes opérationnelles de Shannon, en nats. À gauche : la capacité $C=\ln2-H_b(\delta)$ du canal binaire symétrique, où figurent le bit inversé ($\delta=0.1$) et les deux inversions en série ($\delta=0.26$) ; un canal qui inverse avec probabilité $1/2$ ne transmet rien, tandis qu'un canal qui inverse toujours transmet la totalité de $\ln2$. À droite : la fonction débit-distorsion gaussienne d'une source de variance $\sigma_X^2=1$ ; le débit diverge lorsque $D\to0$ et s'annule dès que $D$ atteint la variance de la source.](../img/mdl-it-capacity-rd.svg)

<!--en:f485ea58-->
### Débit-distorsion

<!--en:e0a42511-->
La compression sans perte exige $H(X)$ nats par symbole (:numref:`sec_mdl-coding-compression`), ce qui signifie qu'un code exact sans perte pour une source continue demanderait une infinité de nats. En pratique, une reconstruction approchée suffit généralement : un codec d'image peut perturber légèrement les pixels, et une représentation apprise peut délibérément écarter des détails superflus. Supposons que nous choisissions une mesure de *distorsion* positive $d(x,\hat x)\ge0$ évaluant la fidélité avec laquelle $\hat x$ reconstruit $x$, et que nous tolérions une distorsion moyenne d'au plus $D$. Combien de nats par échantillon faut-il au minimum ? La *fonction débit-distorsion* (rate-distortion function) répond à cette question par l'information mutuelle minimale qu'un encodeur $p(\hat x\mid x)$ doit conserver pour respecter le budget de distorsion :

<!--en:7d71cff4-->
Un budget de distorsion plus exigeant réclame davantage d'information. Le théorème débit-distorsion de Shannon fait pendant au théorème du codage de canal, le débit mesurant désormais le nombre de nats dépensés par échantillon de la source : des codes par blocs opérant à tout débit strictement supérieur à $R(D)$ peuvent atteindre une distorsion moyenne $D$, tandis qu'aucun code de débit inférieur à $R(D)$ n'y parvient :cite:`Shannon.1959`.

<!--en:ebfc90b1-->
En pratique, il est souvent plus commode de remplacer la contrainte dure de distorsion par une pénalité, en minimisant $I(X;\hat X)+\lambda\,\mathbb{E}[d(X,\hat X)]$ sur l'ensemble des encodeurs pour un multiplicateur $\lambda>0$. Chaque encodeur correspond à un point du plan distorsion-débit situé sur ou au-dessus de la courbe $R(D)$, et l'objectif pénalisé reste constant le long des droites de pente $-\lambda$. Comme $R(D)$ est convexe, le minimum est atteint là où une droite de pente $-\lambda$ vient tangenter la courbe par en dessous : un $\lambda$ plus élevé sélectionne une distorsion plus faible au prix d'un débit plus important. Le goulot d'étranglement de l'information de la :numref:`sec_mdl-information-bottleneck` s'énonce exactement sous cette forme lagrangienne.

<!--en:db6dcac7-->
**Proposition (débit-distorsion gaussienne).** *Pour une source $X\sim\mathcal N(0,\sigma_X^2)$ munie de l'erreur quadratique $d(x,\hat x)=(x-\hat x)^2$,*

<!--en:32b03cfb-->
Inverser cette formule par rapport à la distorsion donne $D=\sigma_X^2 e^{-2R}$ : chaque bit supplémentaire de débit ($\ln2$ nat) divise l'erreur quadratique par quatre.

<!--en:babea475-->
**Démonstration.** L'établissement du minorant constitue l'étape principale et s'appuie sur un unique résultat de la :numref:`subsec_mdl-gaussian-max-entropy` : parmi toutes les densités de variance $s^2$, la gaussienne maximise l'entropie différentielle à la valeur $\tfrac12\log(2\pi e s^2)$, fonction croissante de $s^2$. Considérons un encodeur quelconque vérifiant $\mathbb{E}[(X-\hat X)^2]\le D$. Alors

<!--en:3fa9d5f6-->
La deuxième égalité tient au fait que retrancher la valeur connue $\hat X$ ne fait que translater la densité conditionnelle sans modifier son entropie. La première inégalité utilise le fait que le conditionnement ne peut accroître l'entropie, et la seconde applique le majorant gaussien d'entropie maximale, puisque l'erreur de reconstruction $X-\hat X$ a une variance au plus égale à $\mathbb{E}[(X-\hat X)^2]\le D$. Lorsque $D\ge\sigma_X^2$, un encodeur constant qui ne transmet rien et renvoie systématiquement la moyenne $0$ respecte déjà le budget, de sorte que $R(D)=0$.

<!--en:54a2851c-->
Il reste à construire un encodeur qui atteigne effectivement cette borne pour $D<\sigma_X^2$. Posons $\sigma_X^2=1$ et ajoutons un bruit gaussien indépendant : $Z=X+\sigma\epsilon$ avec $\epsilon\sim\mathcal N(0,1)$ et $\sigma>0$. On a alors $\textrm{Cov}(X,Z)=1$ et $\textrm{Var}(Z)=1+\sigma^2$, ce qui donne un carré de corrélation $\rho_{XZ}^2=1/(1+\sigma^2)$. Appliquer l':eqref:`eq_mdl-gaussian_mi` fournit l'information mutuelle conservée par cet encodeur :

<!--en:930c035d-->
Reconstruisons maintenant $X$ à l'aide de l'espérance conditionnelle $\hat X=\mathbb{E}[X\mid Z]=Z/(1+\sigma^2)$, régression linéaire optimale de $X$ sur $Z$ de pente $\textrm{Cov}(X,Z)/\textrm{Var}(Z)$. Son erreur quadratique moyenne est la variance conditionnelle $D=1-1/(1+\sigma^2)=\sigma^2/(1+\sigma^2)$, qui balaye tout l'intervalle $(0,1)$ lorsque $\sigma$ varie. Comme $\hat X$ s'obtient par un simple changement d'échelle inversible de $Z$, nous avons $I(X;\hat X)=\tfrac12\log(1+\sigma^{-2})=\tfrac12\log(1/D)$. Pour une variance générale $\sigma_X^2$, il suffit de rééchelonner $X$ et $\hat X$. $\blacksquare$

<!--en:b7a7aa6a-->
L'encodeur utilisé dans cette démonstration (un signal entaché d'un bruit gaussien indépendant) est appelé *canal gaussien* de rapport signal sur bruit $\sigma^{-2}$, et l':eqref:`eq_mdl-gaussian-channel` en donne la capacité (exercice :exref:`ex_mdl-mutual-information-gaussian-channel`). Le processus direct de bruitage d'un modèle de diffusion (:numref:`chap_diffusion`) est précisément un canal de ce type : quelle que soit la loi des données, une coordonnée bruitée à un rapport signal sur bruit $s$ porte au plus $\tfrac12\log(1+s)$ nat sur sa valeur propre initiale. Le code ci-dessous simule cet encodeur sur un million d'échantillons pour $\sigma^2=1/9$, $1$ et $3$ (correspondant à $D=0.1$, $0.5$ et $0.75$) et vérifie son erreur quadratique.

<!--en:e0c725cf-->
Les erreurs quadratiques empiriques coïncident avec $D$ à quelques millièmes près : une distorsion $D=0.1$ coûte $1.15$ nat par échantillon, $D=0.5$ coûte $0.35$ nat (un demi-bit), et $D=0.75$ coûte $0.14$ nat.

<!--en:5defefa6-->
Gardons à l'esprit que cet encodeur bruité atteint $R(D)$ en tant qu'information mutuelle, et non encore comme taille effective de fichier. Un code concret doit associer les échantillons à des chaînes binaires discrètes, et ne s'approche de la courbe débit-distorsion qu'en codant conjointement de longs blocs d'échantillons. Tout code scalaire qui quantifie un échantillon à la fois demeure strictement au-dessus de la courbe. L'exemple le plus simple consiste à ne garder que le signe de $X$ : il dépense $\ln2=0.693$ nat et reconstruit $\pm\sqrt{2/\pi}$ (la moyenne de $|X|$), subissant une erreur quadratique de $1-2/\pi=0.363$, alors que la courbe débit-distorsion n'exige que $0.506$ nat pour cette même distorsion.

<!--en:2bc2a9e3-->
Le panneau droit de la :numref:`fig_mdl-it-capacity-rd` trace la courbe complète. Lorsque $D\to0$, le débit requis grimpe sans limite (reflétant l'information infinie contenue dans la copie exacte d'une variable continue) et retombe à $0$ dès que $D$ atteint $\sigma_X^2$. Cette montée abrupte au voisinage de $D=0$ explique pourquoi les générateurs d'images modernes compriment les images avant de les modéliser : les détails les plus fins et presque imperceptibles des pixels absorbent l'immense majorité des bits, raison pour laquelle la :numref:`sec_diffusion-latent` les délègue à un autoencodeur.

<!--en:e756e257-->
## Le goulot d'étranglement de l'information

<!--en:2a9ea7e5-->
Une bonne représentation doit conserver ce qui prédit l'étiquette et écarter le reste. À première vue, écarter quoi que ce soit peut sembler contre-productif, puisque l'inégalité de traitement des données nous enseigne que jeter de l'information ne peut jamais améliorer le prédicteur optimal de Bayes. En pratique, toutefois, les détails superflus ont un coût bien réel. La photographie d'un chien encode également l'éclairage, la pelouse et l'endroit précis du cadre où se tient le chien. Stocker toutes ces nuances coûte des nats supplémentaires, et un classifieur entraîné sur un nombre fini d'images peut aisément les confondre avec de véritables indices prédictifs de l'étiquette. Le goulot d'étranglement de l'information formalise ce compromis à l'aide de deux informations mutuelles : c'est un problème débit-distorsion dans lequel l'étiquette elle-même définit la distorsion.

<!--en:d301883b-->
### L'objectif du goulot d'étranglement

<!--en:edcfbabd-->
Soit $Z$ une représentation d'une entrée $X$ engendrée par un encodeur stochastique $p(z\mid x)$, et soit $Y$ l'étiquette cible. Lorsque $Z$ est continue, l'encodeur doit être stochastique, car une application déterministe conduirait typiquement à $I(X;Z)=\infty$ (:numref:`subsec_mdl-mi-gaussian`). Le *goulot d'étranglement de l'information* (information bottleneck) :cite:`Tishby.Pereira.Bialek.1999` recherche une représentation $Z$ qui conserve aussi peu d'information que possible sur $X$ tout en préservant autant d'information que possible sur $Y$ :

<!--en:0b1b220c-->
Ici, $I(X;Z)$ représente le débit (la quantité d'information que la représentation garde au sujet de l'entrée), tandis que $I(Y;Z)$, pondérée par $\beta>0$, mesure l'information qu'elle conserve au sujet de l'étiquette. Comme l'encodeur n'observe que $X$, les variables forment une chaîne de Markov $Y\to X\to Z$, et l'inégalité de traitement des données impose $I(Y; Z) \leq \min\{I(X; Y),\, I(X; Z)\}$. Une représentation ne peut jamais en savoir plus sur l'étiquette que l'entrée elle-même, et ne saurait bien prédire sans conserver d'information sur l'entrée.

<!--en:634e091e-->
Le multiplicateur $\beta$ règle ce compromis, et ses deux régimes extrêmes se comprennent aisément. Dès que $\beta\le1$, ne rien conserver est optimal : d'après l'inégalité ci-dessus, $I(X;Z)-\beta I(Y;Z)\ge(1-\beta)\,I(X;Z)\ge0$, et un encodeur constant qui ignore complètement $X$ réalise $I(X;Z)=I(Y;Z)=0$. Lorsque l'encodeur constant est optimal, nous disons que le goulot d'étranglement *s'effondre*. À l'inverse, lorsque $\beta$ devient grand, le terme lié à l'étiquette domine et l'encodeur préserve tout ce qui aide à prédire $Y$. À cette limite, $I(Y;Z)$ tend vers son plafond $I(X;Y)$, et la représentation s'approche d'une *statistique exhaustive minimale* : le résumé le plus grossier de $X$ qui prédise encore $Y$ aussi bien que $X$ lui-même. Bien entendu, lorsque l'encodeur est restreint à une famille paramétrique (comme l'est tout réseau de neurones), il peut s'arrêter en deçà de ce plafond.

<!--en:b183f06e-->
**Proposition (le goulot d'étranglement vu comme problème débit-distorsion).** *Si $Y\to X\to Z$ est une chaîne de Markov, alors*

<!--en:7ed4580c-->
**Démonstration.** Développons $I(Y;X,Z)$ par la règle de chaînage dans les deux ordres : $I(Y;Z)+I(Y;X\mid Z)=I(Y;X)+I(Y;Z\mid X)$. La propriété de Markov donne $I(Y;Z\mid X)=0$. Écrire l'information mutuelle conditionnelle restante sous forme de divergence KL fournit $I(Y;X\mid Z)=\mathbb{E}_{(x,z)}\big[D_{\textrm{KL}}(p(y\mid x,z)\,\|\,p(y\mid z))\big]$, et la propriété de Markov simplifie $p(y\mid x,z)$ en $p(y\mid x)$. $\blacksquare$

<!--en:0870d5ca-->
Substituer l':eqref:`eq_mdl-ib-as-rd` dans l'objectif transforme l':eqref:`eq_mdl-ib_lagrangian` en $I(X;Z)+\beta\,\mathbb{E}[d(X,Z)]-\beta I(X;Y)$, avec la distorsion $d(x,z)=D_{\textrm{KL}}(p(y\mid x)\,\|\,p(y\mid z))$. Comme le dernier terme $\beta I(X;Y)$ ne dépend pas de l'encodeur, le goulot d'étranglement de l'information est très exactement la formulation lagrangienne d'un problème débit-distorsion. Au lieu de demander au concepteur de façonner à la main une métrique de distorsion, c'est l'étiquette qui la fournit automatiquement : un code $z$ est une représentation fidèle de $x$ dès lors qu'il prédit $Y$ avec la même précision que $x$. Contrairement au cadre débit-distorsion ordinaire, toutefois, cette distorsion dépend elle-même de l'encodeur à travers $p(y\mid z)$, ce qui rend l'optimisation nettement plus délicate.

<!--en:208ec15c-->
### Le goulot d'étranglement de l'information gaussien

<!--en:246ec7e3-->
Dans un cadre particulier, toutes les grandeurs du goulot d'étranglement de l'information se résolvent analytiquement :cite:`Chechik.Globerson.Tishby.ea.2005`. Prenons pour $(X, Y)$ notre couple gaussien en $\rho = 0.9$, pour lequel $I(X; Y) = 0.830$ nat, et utilisons l'encodeur à bruit additif de la :numref:`subsec_mdl-rate-distortion` :

<!--en:65f444da-->
paramétré uniquement par l'échelle de bruit $\sigma$. Le débit $I(X;Z)$ est déjà donné par l':eqref:`eq_mdl-gaussian-channel`. Du côté de l'étiquette, $\textrm{Cov}(Y,Z)=\textrm{Cov}(Y,X)=\rho$ et $\textrm{Var}(Z)=1+\sigma^2$, de sorte que $\rho_{YZ}^2=\rho^2/(1+\sigma^2)$. Appliquer l':eqref:`eq_mdl-gaussian_mi` fournit les deux informations mutuelles :

<!--en:0e917b0d-->
Lorsque $\sigma$ décroît de $\infty$ à $0$, la représentation passe continûment d'une ignorance totale de $X$ à une connaissance exacte de $X$, et son information sur l'étiquette s'élève de $0$ jusqu'au plafond de traitement des données égal à $0.830$ nat.

<!--en:0e17b955-->
Pour visualiser directement ce compromis, notons $u=I(X;Z)$ le débit (en réservant la lettre $R$ à la fonction débit-distorsion $R(D)$). Inverser l':eqref:`eq_mdl-gaussian-ib-info` donne $\sigma^{-2}=e^{2u}-1$, d'où $1/(1+\sigma^2)=1-e^{-2u}$, ce qui exprime directement l'information sur l'étiquette en fonction du débit :

<!--en:dec7cfba-->
La dérivée décroît de façon monotone de $\rho^2$ en $u=0$ vers $0$, de sorte que la courbe est strictement concave. Quittant l'origine avec la pente $\rho^2=0.81$, le premier nat d'information sur l'entrée achète au plus $0.81$ nat d'information sur l'étiquette, puis chaque nat supplémentaire offre des rendements décroissants à mesure que $I(Y;Z)$ s'approche de $I(X;Y)$. :citet:`Chechik.Globerson.Tishby.ea.2005` ont démontré que, pour un couple gaussien, aucun encodeur, linéaire ou non linéaire, ne peut dépasser cette courbe, qui constitue par conséquent la frontière optimale exacte ; nous admettons ce résultat sans démonstration. Pour toute valeur choisie de $\beta$, le minimiseur du lagrangien sélectionne un unique *point de fonctionnement* le long de cette frontière.

<!--en:4390507e-->
**Proposition (point de fonctionnement et effondrement).** *Dans le goulot d'étranglement gaussien avec $\rho^2<1$, le lagrangien $u-\beta\,I(Y;Z)$ est convexe en $u$, de dérivée $1-\beta\rho^2$ en $u=0$. Pour $\beta\le1/\rho^2$, son minimum est atteint en $u=0$, correspondant à l'encodeur constant. Pour $\beta>1/\rho^2$, le minimiseur et son information sur l'étiquette valent*

<!--en:bb9b312d-->
**Démonstration.** Comme $I(Y;Z)$ est concave en $u$, le lagrangien $u-\beta I(Y;Z)$ est convexe, de dérivée $1-\beta\rho^2/(\rho^2+(1-\rho^2)e^{2u})$. En $u=0$, cette dérivée vaut $1-\beta\rho^2$. Dès que $\beta\rho^2\le1$, la dérivée est positive en $u=0$ et strictement croissante, si bien que le minimum sur $u\ge0$ est atteint en $u=0$. Sinon, annuler la dérivée donne $\rho^2+(1-\rho^2)e^{2u}=\beta\rho^2$, soit $e^{2u}=\rho^2(\beta-1)/(1-\rho^2)$. Substituer $\rho^2e^{-2u}=(1-\rho^2)/(\beta-1)$ dans $I(Y;Z)=-\tfrac12\log(1-\rho^2+\rho^2e^{-2u})$ fournit la seconde expression. $\blacksquare$

<!--en:1ba7e94f-->
Plus haut, l'argument général de traitement des données garantissait l'effondrement pour $\beta\le1$. Pour le couple gaussien en $\rho=0.9$, l'effondrement persiste en réalité jusqu'à $\beta\le1/\rho^2=1.235$. Sous ce seuil, chaque nat de débit ajoute $1$ à l'objectif tout en ne le réduisant que d'au plus $\beta\rho^2\le1$, puisque la pente de la frontière n'excède jamais sa valeur initiale $\rho^2$. Au-dessus du seuil, augmenter $\beta$ fait glisser le point de fonctionnement vers le haut de la frontière en direction du plafond : $\beta=2$ donne un débit $u^*=\tfrac12\ln(0.81/0.19)=0.725$ nat et $0.484$ nat d'information sur l'étiquette, tandis que $\beta=16$ atteint respectivement $2.079$ et $0.798$ nats. La :numref:`fig_mdl-ib-tradeoff` trace cette frontière et ses points de fonctionnement dans le *plan d'information*, avec le débit $I(X;Z)$ en abscisse et l'information sur l'étiquette $I(Y;Z)$ en ordonnée.

<!--en:1dd2c63d-->
![Le plan d'information du goulot d'étranglement gaussien pour $\rho = 0.9$. La frontière concave retrace la plus grande valeur atteignable de $I(Y;Z)$ à chaque débit $I(X;Z)$ ; la zone grisée située au-dessus est inaccessible, et le plafond en tirets marque la limite de traitement des données $I(X;Y) = -\tfrac{1}{2}\log(1-\rho^2) \approx 0.830$ nat. La frontière quitte l'origine avec la pente $\rho^2$, et le multiplicateur sélectionne le point où la pente vaut $1/\beta$ ; pour $\beta\le1/\rho^2\approx1.23$, ce point s'effondre à l'origine.](../img/mdl-it-ib-tradeoff.svg)

<!--en:f205f04a-->
Une transition de phase aussi nette mérite d'être vérifiée numériquement : la proposition prédit que l'encodeur optimal ne conserve rien en $\beta=1.2$ mais retient déjà de l'information en $\beta=1.25$. Ci-dessous, nous minimisons directement le lagrangien sur une grille de $4{,}001$ échelles de bruit sans recourir à la solution analytique.

<!--en:2d026be7-->
La recherche sur grille et la solution analytique concordent au millième de nat près, confirmant le seuil d'effondrement à l'endroit exact prédit par la proposition : en $\beta=1.2$, l'encodeur constant est optimal, tandis qu'en $\beta=1.25$ l'encodeur conserve déjà $0.032$ nat. Remarquons que ce même encodeur d'échelle de bruit $\sigma$ atteint également la courbe débit-distorsion $R(D)$ pour l'erreur quadratique en $D=\sigma^2/(1+\sigma^2)$. La théorie débit-distorsion juge l'encodeur à sa capacité à reconstruire $X$, tandis que le goulot d'étranglement de l'information le juge à sa capacité à prédire $Y$.

<!--en:d8c7a5d0-->
### Le goulot d'étranglement variationnel de l'information

<!--en:0bfdcea0-->
Pour un couple gaussien, nous pouvions calculer analytiquement les deux informations mutuelles de l'objectif du goulot d'étranglement. Sur des données réelles, nous ne savons calculer ni l'une ni l'autre, car la vraie loi conjointe est inconnue : nous n'observons que des échantillons $(x,y)$ associés à un encodeur $p(z\mid x)$ de notre choix. Le *goulot d'étranglement variationnel de l'information* :cite:`Alemi.Fischer.Dillon.ea.2017` rend l'objectif entraînable en remplaçant chacune des deux informations mutuelles par une borne calculable estimable à partir d'échantillons.

<!--en:c3497264-->
Pour le terme relatif à l'étiquette, nous disposons déjà de la borne voulue. Introduisons un décodeur $q(y\mid z)$ (un classifieur prédisant l'étiquette à partir de la représentation) de perte d'entropie croisée $L_Z=\mathbb{E}[-\log q(Y\mid Z)]$. Appliquer le certificat de perte de l':eqref:`eq_mdl-info-certificate` au couple $(Z,Y)$ fournit aussitôt $I(Y;Z)\ge H(Y)-L_Z$.

<!--en:48219d90-->
Comme nous cherchons à *minimiser* le débit $I(X;Z)$, il nous faut en revanche un majorant de celui-ci. Écrivons le débit sous la forme conditionnelle de l':eqref:`eq_mdl-mi-conditional-form`, $I(X;Z)=\mathbb{E}_x\big[D_{\textrm{KL}}(p(z\mid x)\,\|\,p(z))\big]$. Si l'encodeur $p(z\mid x)$ est connu, la marginale agrégée $p(z)$ ne l'est pas, puisqu'elle moyenne $p(z\mid x)$ sous la distribution inconnue des données. Remplaçons $p(z)$ par une densité a priori fixe quelconque $r(z)$ de notre choix, telle qu'une loi normale centrée réduite. En utilisant l'identité $\log\frac{p(z\mid x)}{r(z)}=\log\frac{p(z\mid x)}{p(z)}+\log\frac{p(z)}{r(z)}$ et en prenant l'espérance sur $x$ et sur $z$, nous obtenons

<!--en:3b2c638d-->
Tout désaccord entre notre loi a priori choisie $r$ et la vraie marginale $p(z)$ ne peut que gonfler ce majorant du débit ; l'exercice :exref:`ex_mdl-mutual-information-vae-rate` calcule explicitement cet écart pour un encodeur gaussien. Réunir les deux bornes montre que le terme KL au membre de gauche de l':eqref:`eq_mdl-vib-rate-bound` augmenté de $\beta L_Z$ majore l'objectif du goulot d'étranglement de l':eqref:`eq_mdl-ib_lagrangian` à la constante $\beta H(Y)$ près. Comme ces deux termes sont de simples espérances sur les exemples d'entraînement, un réseau de neurones peut minimiser directement cette borne par descente de gradient stochastique.

<!--en:17f259a8-->
Quiconque a déjà entraîné un autoencodeur variationnel reconnaîtra aussitôt le membre de gauche de l':eqref:`eq_mdl-vib-rate-bound`. Un autoencodeur variationnel (:numref:`sec_diffusion-latent`) repose très exactement sur cette même construction, l'entrée tenant lieu de sa propre étiquette : un encodeur $p(z\mid x)$, une loi a priori fixe $r(z)$, et un décodeur qui reconstruit $x$ à partir de $z$ au lieu de prédire une étiquette de classe distincte. Sa perte d'entraînement additionne l'erreur de reconstruction et une pénalité KL pondérée. Lue sous notre éclairage, cette pénalité KL est un majorant du débit, plafonnant le nombre de nats que le code latent peut mémoriser au sujet de l'entrée, tandis que l'erreur de reconstruction joue le rôle de distorsion. Seul change l'emplacement du coefficient de compromis : l':eqref:`eq_mdl-ib_lagrangian` multiplie l'information préservée par $\beta$, alors qu'un autoencodeur variationnel place son poids devant le terme de débit KL, de sorte qu'un fort poids KL là-bas correspond à un petit $\beta$ ici.

<!--en:951b1d19-->
La perte d'entropie croisée du décodeur et la divergence KL vers une loi a priori sont les deux seules grandeurs de cette section évaluables à partir des seuls échantillons, fournissant un minorant d'une information mutuelle et un majorant d'une autre. Toutes les autres valeurs que nous avons calculées supposaient connue la loi conjointe, ce dont nous ne disposons jamais pour des images ou des textes réels. Dans la :numref:`sec_mdl-mi-estimation`, nous examinons dans quelle mesure l'information mutuelle peut être estimée à partir d'échantillons seuls.

<!--en:30ac03ff-->
## Résumé

<!--en:4fd3ebe5-->
L'information mutuelle est la divergence KL entre une loi conjointe et le produit de ses lois marginales, $I(X;Y)=D_{\textrm{KL}}(P_{X,Y}\,\|\,P_X\otimes P_Y)$ ; elle s'annule si et seulement si $X$ et $Y$ sont indépendantes et demeure invariante par reparamétrage inversible de chacune des variables. Contrairement à la corrélation linéaire, elle détecte les dépendances non linéaires, attribuant $1.14$ nat au couple $X$ et $Y=X^2+0.3\epsilon$ alors même que leur corrélation est nulle. D'après l'inégalité de traitement des données, un traitement séquentiel ne peut jamais créer d'information, bien que les couches d'un réseau de neurones puissent réagencer l'information existante pour la rendre plus facile à extraire par un classifieur. L'inégalité de Fano convertit tout taux d'erreur cible en une exigence minimale d'information mutuelle, et la perte d'entropie croisée $L$ de tout modèle probabiliste certifie $I(X;Y)\ge H(Y)-L$. La capacité du canal et la fonction débit-distorsion de Shannon apparaissent respectivement comme le maximum de l'information mutuelle sur les lois d'entrée et son minimum sur les encodeurs avec perte. Enfin, le goulot d'étranglement de l'information $\min I(X;Z)-\beta I(Y;Z)$ formule l'apprentissage de représentations comme un problème débit-distorsion dont la distorsion est dictée par l'étiquette : sur un couple gaussien, il s'effondre tant que $\beta$ ne dépasse pas $1/\rho^2$ et, sous sa forme variationnelle, sa pénalité de débit devient le régularisateur KL familier d'un autoencodeur variationnel.

<!--en:2294243a-->
## Exercices

<!--en:b9514c15-->
1. [code] **Paires rares et PMI.** L'information mutuelle ponctuelle de l':eqref:`eq_mdl-pmi_def` corrige les effectifs de cooccurrence en tenant compte de la fréquence individuelle des deux mots (:numref:`subsec_mdl-pmi`).
    1. Montrez que $\textrm{pmi}(x, y) \leq \min\{-\log p_X(x), -\log p_Y(y)\}$. Dans quel cas chacune de ces deux bornes est-elle atteinte ?
    1. Enrichissez `counts` d'un quatrième premier mot *sri* et d'un quatrième second mot *lanka* n'apparaissant que dans le bigramme « sri lanka », avec un effectif de $2$. Recalculez la pmi de « new york », « machine learning », « the day » et « sri lanka », puis répétez l'opération avec un effectif de $1$. Les effectifs nuls donnent $\textrm{pmi} = -\infty$ et font renvoyer `nan` à `(p * pmi).sum()` ; restreignez donc les sommes aux cellules non nulles, comme le fait `mutual_information`.
    1. Comparez les contributions $p_{X,Y}(x, y)\,\textrm{pmi}(x, y)$ de « new york » et de « sri lanka » à $I(X;Y)$. Ajoutez ensuite $1$ à chaque effectif et recalculez les deux valeurs de pmi. Lequel de ces scores utiliseriez-vous pour classer des collocations, et pourquoi ?
   :exlabel:`ex_mdl-mutual-information-rare-pairs`

<!--en:967370ca-->
1. **Information et information exploitable.** Une étiquette $Y$ est un bit équilibré. Sachant $Y = 0$, l'entrée $X \in \mathbb{R}^2$ suit la loi uniforme sur le cercle de rayon $1$, et sachant $Y = 1$, elle suit la loi uniforme sur le cercle de rayon $2$. Une représentation calcule $Z = \|X\|^2$.
    1. Montrez que $I(Y;Z) = I(Y;X) = \ln 2$, bien que $x \mapsto \|x\|^2$ ne soit pas inversible. Quelle condition d'égalité de l'inégalité de traitement des données de la :numref:`subsec_mdl-dpi` est ici vérifiée ?
    1. Montrez qu'aucun classifieur linéaire $\hat y = \mathbf{1}(\mathbf{w}^\top \mathbf{x} + b > 0)$ ne classe correctement toutes les entrées, alors qu'un simple seuil sur $Z$ y parvient.
    1. Les couches d'un réseau forment une chaîne de Markov $X \to Z_1 \to Z_2 \to \cdots$. Montrez que l'erreur du meilleur classifieur (sans restriction de famille) lisant $Z_\ell$ ne peut pas diminuer lorsque $\ell$ augmente. L'exactitude d'un classifieur linéaire ajusté sur $Z_\ell$ augmente pourtant souvent avec $\ell$. Pourquoi n'y a-t-il aucune contradiction ?
    1. :citet:`Xu.Zhao.Song.ea.2020` mesurent l'information qu'une famille $\mathcal{V}$ de prédicteurs $q(y \mid x)$ est capable d'extraire. Posons $H_{\mathcal{V}}(Y \mid X) = \inf_{q \in \mathcal{V}} \mathbb{E}[-\log q(Y \mid X)]$, et notons $H_{\mathcal{V}}(Y)$ le même infimum pris sur les prédicteurs de $\mathcal{V}$ qui ignorent leur entrée. L'*information exploitable* est définie par

       $$I_{\mathcal{V}}(X \to Y) = H_{\mathcal{V}}(Y) - H_{\mathcal{V}}(Y \mid X).$$

       Soit $\mathcal{V}$ la famille de la régression logistique sur l'entrée considérée. Montrez que $I_{\mathcal{V}}(X \to Y) = 0$ et $I_{\mathcal{V}}(Z \to Y) = \ln 2$. Pour $X$, utilisez le fait que la perte logistique espérée est convexe en $(\mathbf{w}, b)$ et invariante par rotation de $\mathbf{w}$. Quelle inégalité de la :numref:`subsec_mdl-dpi` la grandeur $I_{\mathcal{V}}$ met-elle en défaut ?
   :exlabel:`ex_mdl-mutual-information-usable-information`

<!--en:d6f095fe-->
1. **Synergie et diagramme de Venn.** Soient $X$ et $Y$ deux bits équilibrés indépendants et soit $Z = X \oplus Y$ leur ou exclusif, pour lesquels la section a obtenu $I(X;Y) = 0$ et $I(X;Y \mid Z) = \ln 2$.
    1. Lesquelles des chaînes de Markov $X \to Z \to Y$, $X \to Y \to Z$ et $Y \to X \to Z$ sont vérifiées ? Qu'affirme dès lors l'inégalité de traitement des données au sujet de ce triplet ?
    1. Dans une version à trois variables de la :numref:`fig_mdl-mi-overlap`, l'aire commune aux trois disques correspondrait à l'*information d'interaction* $I(X;Y;Z) = I(X;Y) - I(X;Y \mid Z)$. Démontrez que $I(X;Y;Z) = H(X) + H(Y) + H(Z) - H(X,Y) - H(X,Z) - H(Y,Z) + H(X,Y,Z)$, et déduisez-en que $I(X;Y;Z)$ est symétrique en ses trois arguments.
    1. Évaluez $I(X;Y;Z)$ pour le triplet de la question (a) ainsi que pour trois copies $X = Y = Z$ d'un même bit équilibré. Qu'impliquent ces deux valeurs pour une représentation des entropies par un diagramme à trois disques ?

   *Adapté de Thomas M. Cover et Joy A. Thomas, [Elements of Information Theory, 2e éd.](https://www.wiley.com/en-us/Elements+of+Information+Theory%2C+2nd+Edition-p-9780471241959), exercice 2.25, et de David J. C. MacKay, [Information Theory, Inference, and Learning Algorithms](https://www.inference.org.uk/itprnn/book.pdf), exercice 8.8.*
   :exlabel:`ex_mdl-mutual-information-synergy-conditioning-can-create`

<!--en:da4042cd-->
1. [code] **Traitement des données à partir des $f$-divergences.** Pour tout canal $\kappa$ associant à une entrée une sortie aléatoire, et pour tout couple de distributions $P$ et $Q$ sur l'entrée, les distributions de sortie vérifient $D_f(P\kappa\,\|\,Q\kappa)\le D_f(P\,\|\,Q)$ pour toute $f$-divergence (:numref:`subsec_mdl-f-div-data-processing`). La divergence KL et $\chi^2(P\|Q)=\sum_x p(x)^2/q(x)-1$ en sont deux exemples.
    1. Soit $X\to Y\to Z$ une chaîne de Markov. Prenez $P=P_{X,Y}$, $Q=P_X\otimes P_Y$, ainsi que le canal $\kappa$ qui envoie $(x,y)$ sur $(x,z)$ avec $z\sim p(z\mid y)$. Montrez que $P\kappa=P_{X,Z}$ et $Q\kappa=P_X\otimes P_Z$, puis déduisez-en que $I(X;Z)\le I(X;Y)$.
    1. Quel volet de la proposition de traitement des données établie dans cette section cette démonstration ne fournit-elle pas ?
    1. Pour les deux inversions en série, de probabilités $0.1$ et $0.2$, calculez la divergence KL et la divergence du $\chi^2$ de chaque table conjointe par rapport au produit de ses marginales, avant puis après la seconde inversion.
    1. Montrez que, pour une entrée équilibrée traversant le canal à inversion de probabilité $\delta$, on a $\chi^2(P_{X,Y}\,\|\,P_X\otimes P_Y)=(1-2\delta)^2$, et vérifiez vos valeurs numériques de la question (c). Déduisez-en qu'une inversion supplémentaire de probabilité $\delta'$ multiplie cette divergence par $(1-2\delta')^2$, soit ici par $0.36$. Le rapport $I(X;Z)/I(X;Y)$ obtenu en (c) est-il égal à ce même facteur ?
   :exlabel:`ex_mdl-mutual-information-dpi-from-f-divergence`

<!--en:6c786c14-->
1. **Fano et une réciproque.** ● L'inégalité de Fano de l':eqref:`eq_mdl-fano` minore l'erreur de tout estimateur $\hat Y = g(X)$ d'une étiquette $Y$ à $k$ valeurs.
    1. Soit $\hat Y(x) = \arg\max_y p(y \mid x)$ l'étiquette la plus probable. Montrez que sa probabilité d'erreur vérifie $P_e \leq 1 - e^{-H(Y \mid X)}$. Minorez $\max_y p(y \mid x)$ par $\sum_y p(y \mid x)^2=\mathbb{E}[p(Y\mid X)\mid X=x]$, puis appliquez une fois l'inégalité de Jensen à $\mathbb{E}[p(Y\mid X)]=\mathbb{E}\big[e^{\log p(Y\mid X)}\big]$.
    1. Une observation $X$ porte $I(X;Y) = 9$ nats au sujet d'une étiquette équilibrée $Y$ à $10{,}000$ classes. Utilisez l':eqref:`eq_mdl-fano` et la question (a) pour encadrer l'erreur du meilleur classifieur. L'inégalité de l':eqref:`eq_mdl-fano` n'admettant pas de solution analytique en $P_e$, résolvez-la numériquement. Qu'indique la largeur de cet intervalle quant à la possibilité de prédire un taux d'erreur aval à partir d'une seule valeur d'information mutuelle ?
   :exlabel:`ex_mdl-mutual-information-fano-converse`

<!--en:e39471f2-->
1. **Le certificat de perte et Fano.** Un classifieur portant sur $k=10$ classes équilibrées présente une erreur de test $P_e=0.08$ et une perte de test $L=0.30$ nat.
    1. Combien de nats de $I(X;Y)$ l'inégalité de Fano de l':eqref:`eq_mdl-fano` certifie-t-elle, et combien le certificat de perte de l':eqref:`eq_mdl-info-certificate` en certifie-t-il ?
    1. Pour tout estimateur $\hat Y=g(X)$ de probabilité d'erreur $P_e$, considérons le modèle $q(y\mid x)$ qui attribue la probabilité $1-P_e$ à $y=g(x)$ et répartit uniformément $P_e$ sur les $k-1$ autres étiquettes. Montrez que sa perte d'entropie croisée vaut $H_b(P_e)+P_e\log(k-1)$, et concluez que l'inégalité de Fano n'est autre que le certificat de perte de ce modèle. Auquel des quatre modèles évalués à la :numref:`subsec_mdl-loss-certificate` correspond-il ?
    1. Le classifieur de la question (a) affiche une perte plus faible que le modèle construit en (b) à partir de ses décisions. Comment ses niveaux de confiance doivent-ils se comporter pour que cela se produise ? Exhibez un couple $(X,Y)$ à étiquette binaire ainsi qu'un modèle de taux d'erreur $P_e$ qui certifie strictement plus que l'inégalité de Fano.
   :exlabel:`ex_mdl-mutual-information-certificate-and-fano`

<!--en:814ffd62-->
1. **Canaux binaires.** ● Travaillez en nats avec l'entropie binaire $H_b$.
    1. Un *canal en Z* transmet $0$ sans altération et transforme $1$ en $0$ avec probabilité $\tfrac12$. Calculez $I(X;Y)=H(Y)-H(Y\mid X)$ en fonction de $a=P(X=1)$, et montrez qu'elle atteint son maximum en $a=\tfrac25$, où elle vaut $\ln\tfrac54$ nat. Pourquoi la loi d'entrée optimale émet-elle le symbole peu fiable moins d'une fois sur deux, mais pas jamais non plus ?
    1. Une caractéristique prend les valeurs $\pm 1$ et traverse un dropout de taux $\alpha$, qui la remplace par $0$ avec probabilité $\alpha$ et la rééchelonne sinon. Montrez que ce *canal binaire à effacement* a pour capacité $(1 - \alpha)\ln2$ nat.
    1. Déterminez la probabilité d'inversion $\delta$ pour laquelle le canal binaire symétrique a la même capacité que le dropout de taux $\alpha = 0.5$. Pourquoi un bit inversé ampute-t-il davantage la capacité qu'un bit effacé ?
   :exlabel:`ex_mdl-information-theory-binary-channels`

<!--en:2eb79670-->
1. **Le canal gaussien.** Soit $Y=X+N$ avec un bruit $N\sim\mathcal N(0,\sigma_N^2)$ indépendant de $X$, l'entrée étant soumise à la contrainte de puissance $\mathbb{E}[X^2]\le P$.
    1. Montrez que $I(X;Y)=h(Y)-h(N)$ pour toute entrée admettant une densité.
    1. Parmi les densités de variance $s^2$, la gaussienne possède la plus grande entropie différentielle, égale à $\tfrac12\log(2\pi e s^2)$. Déduisez-en que $h(Y)\le\tfrac12\log\big(2\pi e(P+\sigma_N^2)\big)$, et concluez que la capacité vaut $C=\tfrac12\log(1+P/\sigma_N^2)$, atteinte par une entrée gaussienne.
    1. Évaluez $C$ pour des rapports signal sur bruit $P/\sigma_N^2=1,10,100$, en nats puis en bits. Montrez qu'à fort rapport signal sur bruit, chaque doublement de $P$ ajoute environ $\tfrac12\ln2$ nat, soit un demi-bit.
    1. Un modèle de diffusion remplace une coordonnée $X$ des données, normalisée de sorte que $\mathbb{E}[X^2]=1$, par $\sqrt{a}\,X+\sqrt{1-a}\,\epsilon$ avec $0<a<1$ et $\epsilon\sim\mathcal N(0,1)$ indépendant. Montrez que la coordonnée bruitée porte au plus $\tfrac12\log\frac{1}{1-a}$ nat au sujet de $X$, quelle que soit la loi de $X$, et évaluez cette borne en $a=0.5$ et en $a=0.01$. Pour quelles données est-elle atteinte ?
   :exlabel:`ex_mdl-mutual-information-gaussian-channel`

<!--en:5157012c-->
1. **Le majorant du débit d'un autoencodeur variationnel.** Soit $X\sim\mathcal N(0,1)$, soit l'encodeur $Z=X+\sigma\epsilon$ comme à la :numref:`subsec_mdl-gaussian-bottleneck`, de sorte que $p(z\mid x)=\mathcal N(z;x,\sigma^2)$, et soit la loi a priori $r=\mathcal N(0,1)$. Utilisez la formule $D_{\textrm{KL}}\big(\mathcal N(\mu,s^2)\,\|\,\mathcal N(0,1)\big)=\tfrac12(\mu^2+s^2-1-\log s^2)$.
    1. Calculez chacun des trois termes de l':eqref:`eq_mdl-vib-rate-bound` et vérifiez l'identité. De combien de nats la pénalité KL surestime-t-elle le débit en $\sigma=1$ ?
    1. Rééchelonnez le code en posant $Z'=Z/\sqrt{1+\sigma^2}$. Montrez que $I(X;Z')=I(X;Z)$ et que la borne devient alors une égalité.
    1. Le débit ne dépend pas des unités du code, contrairement à la borne. Quelle loi a priori $r$ transforme la borne en égalité pour un encodeur donné ? Quel effet supplémentaire la minimisation de la pénalité KL exerce-t-elle dès lors sur le code, au-delà de la réduction de son débit ?
   :exlabel:`ex_mdl-mutual-information-vae-rate`

<!--en:d2e9212f-->
[Discussions](https://d2l.discourse.group/t/36836)

<!--en:95fa049a-->
Information mutuelle et goulot d'étranglement de l'information<br>**dépendance · PMI · traitement des données · inégalité de Fano · capacité du canal · débit-distorsion · IB**

<!--en:7beee3f5-->
::: {.slide title="Pourquoi la corrélation manque les dépendances non linéaires"}

<!--en:acee9d16-->
[Motivation : corrélation nulle, forte information]{.kicker}

<!--en:c2c68ba5-->
La corrélation linéaire $\rho(X, Y) = \frac{\textrm{Cov}(X, Y)}{\sigma_X \sigma_Y}$ ne détecte que les relations rectilignes. Soient $X \sim \mathcal{N}(0, 1)$ et la parabole bruitée $Y = X^2 + 0.3\epsilon$ avec $\epsilon \sim \mathcal{N}(0, 1)$ :

<!--en:473fc21f-->
- Comme $X^3$ est symétrique autour de zéro, $\textrm{Cov}(X, Y) = \mathbb{E}[X^3] = 0$ $\implies$ $\rho(X, Y) = 0$, alors même que connaître $X$ fixe $Y$ à un écart-type $0.3$ près et partage **$1.14\text{ nats}$**, davantage que la gaussienne bivariée en $\rho = 0.9$ ($0.83\text{ nats}$).

<!--en:d33e01db-->
::: {.slide title="Entropie conjointe et conditionnelle sur le bit inversé"}

<!--en:7b67a4e4-->
[Exemple fil conducteur : canal binaire symétrique]{.kicker}

<!--en:cd2d76cd-->
Soit $X \in \{0, 1\}$ un bit équilibré ($H(X) = \ln 2 \approx 0.693\text{ nats}$) inversé avec probabilité $\delta = 0.1$ pour donner $Y$ :

<!--en:502e9476-->
- **Entropie conditionnelle et entropie conjointe :** chaque ligne vérifie $H(Y \mid X = x) = H_b(0.1) = 0.325\text{ nats}$, d'où $H(X, Y) = 0.693 + 0.325 = 1.018\text{ nats}$ et $I(X; Y) = 0.693 - 0.325 = 0.368\text{ nats}$.

<!--en:acb783c7-->
::: {.slide title="Information mutuelle : divergence KL à l'indépendance"}

<!--en:55623f5d-->
[Définition fondamentale]{.kicker}

<!--en:3c47a1ee-->
Si $X$ et $Y$ étaient indépendantes, leur loi conjointe serait le produit de leurs marginales $P_X \otimes P_Y$. L'**information mutuelle** est la divergence KL de la vraie loi conjointe vers ce produit indépendant :

<!--en:0275e927-->
- **Calcul sur le bit inversé ($\delta = 0.1$) :** le produit indépendant place $0.25$ dans chaque cellule, de sorte que $p_{X,Y}/(p_X p_Y)$ vaut $0.45/0.25 = 1.8$ sur la diagonale concordante (poids $0.9$) et $0.05/0.25 = 0.2$ hors diagonale (poids $0.1$) :
  $$I(X; Y) = 0.9\ln 1.8 + 0.1\ln 0.2 = 0.529 - 0.161 = 0.368\text{ nats} \approx 0.531\text{ bits}$$

<!--en:c24932c4-->
- **Point de vue KL conditionnel (ligne par ligne) :** comme $\frac{p_{X,Y}(x, y)}{p_X(x)p_Y(y)} = \frac{p(y \mid x)}{p_Y(y)}$, $I(X; Y) = \mathbb{E}_{x \sim P_X}\big[D_{\textrm{KL}}(p(y \mid x) \,\|\, p_Y(y))\big]$ mesure de combien l'observation de $x$ écarte $Y$ de sa loi marginale a priori $p_Y$.

<!--en:1af8dd7c-->
::: {.slide title="Symétrie, positivité et recouvrement des entropies"}

<!--en:f311954a-->
[Identités fondamentales]{.kicker}

<!--en:874ca09c-->
Comment l'information mutuelle se relie-t-elle aux entropies individuelles, conjointe et conditionnelles ?

<!--en:8b315f4f-->
- **Positivité et indépendance :** d'après l'inégalité de Gibbs, $I(X; Y) = I(Y; X) \ge 0$, et $I(X; Y) = 0 \iff P_{X,Y} = P_X \otimes P_Y$ ($X$ et $Y$ sont indépendantes).

<!--en:4e8dc7c7-->
- **Trois décompositions équivalentes en entropie :** développer $\log\frac{p(x,y)}{p(x)p(y)}$ donne :
  $$I(X; Y) = H(X) + H(Y) - H(X, Y)$$
  $$I(X; Y) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X)$$

<!--en:78aafe80-->
- **Réduction d'incertitude :** sur le bit inversé, observer $X$ réduit l'incertitude sur $Y$ de $0.693 - 0.325 = 0.368\text{ nats}$.

<!--en:d7544852-->
::: {.slide title="Vérifier en code l'information mutuelle discrète"}

<!--en:da8d42f3-->
[Forme KL et réduction d'entropie]{.kicker}

<!--en:e344bb1e-->
L'évaluation conjointe de la formule par divergence KL et de la réduction d'entropie conditionnelle $H(Y) - H(Y \mid X)$ sur la table $2 \times 2$ du bit inversé confirme $I(X; Y) = 0.3681\text{ nats}$ ($0.531\text{ bits}$) :

<!--en:25395426-->
::: {.slide title="Vérifier en code l'information mutuelle discrète (suite)"}

<!--en:da8d42f3-2-->
[Forme KL et réduction d'entropie]{.kicker}

<!--en:6c5248e1-->
Une fois la table conjointe et les deux fonctions auxiliaires définies, les marginales donnent $H(Y \mid X)$, et les deux voies de calcul de $I(X; Y)$ concordent :

<!--en:29ba9d06-->
::: {.slide title="Information mutuelle d'un couple gaussien bivarié"}

<!--en:4b8bedf4-->
[Formule analytique exacte en espace continu]{.kicker}

<!--en:689b667d-->
Pour un couple gaussien bivarié $(X, Y)$ de corrélation $\rho \in (-1, 1)$, conditionner par rapport à $X$ réduit la variance de $Y$ de $\sigma_Y^2$ à $\sigma_Y^2(1 - \rho^2)$ :

<!--en:57ef379b-->
- **Loi de la variance inexpliquée :** ne dépend que de $1 - \rho^2$ ($0$ nat en $\rho = 0$, $0.830$ nat en $\rho = 0.9$, $1.959$ nat en $\rho = 0.99$, et $\infty$ lorsque $\rho \to \pm 1$).

<!--en:198eacca-->
::: {.slide title="Information mutuelle ponctuelle et collocations"}

<!--en:bbafe2a7-->
[Attraction locale et répulsion]{.kicker}

<!--en:1a59ea52-->
Tandis que $I(X; Y)$ prend la moyenne sur tous les couples d'issues, le log-rapport associé à une paire particulière $(x, y)$ est l'**information mutuelle ponctuelle** :

<!--en:3affe2db-->
- Diviser par les fréquences marginales $p_X(x)p_Y(y)$ sépare les véritables collocations lexicales (*new york*, *machine learning*) des mots qui cooccurrent simplement parce qu'ils sont tous deux fréquents (the day) :

<!--en:7d465a73-->
::: {.slide title="Évaluer l'IM non linéaire sur la parabole bruitée"}

<!--en:f19f3738-->
[Quadrature 1D face au majorant gaussien]{.kicker}

<!--en:f5909264-->
Pour $X \sim \mathcal{N}(0, 1)$ et $Y = X^2 + 0.3\epsilon$ ($\rho = 0$), conditionner par rapport à $X = x$ ne laisse que le bruit gaussien additif $0.3\epsilon$, d'où $h(Y \mid X) = \tfrac12\ln(2\pi e \cdot 0.09) = 0.215\text{ nats}$, tandis que la quadrature numérique 1D de $p_Y(y)$ donne $h(Y) = 1.356\text{ nats}$ et $I(X; Y) = 1.141\text{ nats}$ :

<!--en:dd051826-->
::: {.slide title="Invariance par reparamétrage sous les bijections"}

<!--en:d70da6fe-->
[Indépendance aux coordonnées]{.kicker}

<!--en:c80c449c-->
Contrairement à l'entropie différentielle $h(X)$ (qui se décale avec les unités) ou à la corrélation linéaire $\rho(X, Y)$ (qui varie sous des déformations non linéaires), l'information mutuelle est invariante sous toute transformation inversible des variables :

<!--en:f3dc5902-->
- **Pourquoi les jacobiens se simplifient :** pour des difféomorphismes $\tilde{x} = \phi(x)$ et $\tilde{y} = \psi(y)$, la densité conjointe se transforme selon $p_{\tilde{X},\tilde{Y}}(\tilde{x}, \tilde{y}) = p_{X,Y}(x, y)|\det D\phi(x)|^{-1}|\det D\psi(y)|^{-1}$, et le produit des marginales $p_{\tilde{X}}(\tilde{x})p_{\tilde{Y}}(\tilde{y})$ acquiert exactement les deux mêmes facteurs jacobiens, lesquels se simplifient dans le rapport $\frac{p_{\tilde{X},\tilde{Y}}}{p_{\tilde{X}}p_{\tilde{Y}}}$.

<!--en:94cb1038-->
- **Démonstration concrète sur le couple gaussien $\rho = 0.9$ :** appliquer la bijection cubique $X \mapsto X^3$ laisse $I(X^3; Y) = I(X; Y) = 0.830\text{ nats}$ totalement inchangée, tandis que la corrélation linéaire chute de $\rho = 0.900$ à $\frac{\mathbb{E}[X^3 Y]}{\sqrt{\textrm{Var}(X^3)\textrm{Var}(Y)}} = \frac{3\rho}{\sqrt{15}} = 0.697$.

<!--en:8b20a5b6-->
::: {.slide title="Information mutuelle conditionnelle et règle de chaînage"}

<!--en:000b53ac-->
[Décompositions à trois variables]{.kicker}

<!--en:606a4192-->
Quelle quantité d'information $X$ et $Y$ partagent-elles une fois une troisième variable $Z$ observée ?

<!--en:a9802757-->
- **Information mutuelle conditionnelle :**
  $$I(X; Y \mid Z) = H(X \mid Z) - H(X \mid Y, Z) \ge 0$$
  qui vaut $\mathbb{E}_z[D_{\textrm{KL}}(P_{X,Y\mid z} \| P_{X\mid z}\otimes P_{Y\mid z})]$ et s'annule si et seulement si $X \perp Y \mid Z$.

<!--en:59e2e25b-->
- **Règle de chaînage pour l'information mutuelle :**
  $$I(X; Y, Z) = I(X; Z) + I(X; Y \mid Z) = I(X; Y) + I(X; Z \mid Y)$$

<!--en:9400d48e-->
- **Deux inversions en série ($\delta_1 = 0.1, \delta_2 = 0.2 \implies \delta = 0.26$) :** $I(X; Y, Z) = 0.368 = 0.120 + 0.248\text{ nats}$.

<!--en:8f4cb2a6-->
::: {.slide title="L'inégalité de traitement des données (DPI)"}

<!--en:16ea4e4a-->
[Un traitement séquentiel ne peut pas créer d'information]{.kicker}

<!--en:c11f3f68-->
Trois variables forment une **chaîne de Markov** $X \to Y \to Z$ si $Z$ ne dépend de $(X, Y)$ qu'à travers $Y$ ($p(z \mid x, y) = p(z \mid y)$, ou de manière équivalente $I(X; Z \mid Y) = 0$).

<!--en:82a7d2dc-->
**Théorème (inégalité de traitement des données) :** si $X \to Y \to Z$ est une chaîne de Markov, alors
$$I(X; Z) \le I(X; Y)$$
avec égalité si et seulement si $I(X; Y \mid Z) = 0$ (c'est-à-dire que $X \to Z \to Y$ est également une chaîne de Markov).

<!--en:d7df146b-->
- **Démonstration en deux lignes par la règle de chaînage :** développer $I(X; Y, Z)$ dans les deux ordres :
  $$\begin{aligned} I(X; Z) + I(X; Y \mid Z) &= I(X; Y, Z) = I(X; Y) + \underbrace{I(X; Z \mid Y)}_{= 0 \text{ (Markov)}} \\ \implies I(X; Z) &= I(X; Y) - \underbrace{I(X; Y \mid Z)}_{\ge 0} \le I(X; Y) \quad \blacksquare \end{aligned}$$

<!--en:53c747b4-->
- **Statistiques exhaustives :** l'égalité $I(X; T(Y)) = I(X; Y)$ a lieu si et seulement si $T(Y)$ conserve tout ce que $Y$ révèle sur $X$ ($p(x \mid y) = p(x \mid T(y))$, par exemple le nombre total de piles pour estimer le biais d'une pièce).

<!--en:1c9ffe2f-->
::: {.slide title="Conditionner n'est pas traiter : la synergie du XOR"}

<!--en:af0f3f9e-->
[Quand le conditionnement augmente l'IM]{.kicker}

<!--en:8905644d-->
L'inégalité $I(X; Y \mid Z) \le I(X; Y)$ est vraie au sein d'une chaîne de Markov $X \to Y \to Z$, mais *pas* en général. Si $X, Y$ sont deux bits équilibrés indépendants et $Z = X \oplus Y$, observer $Z$ fait bondir leur information partagée de $0$ à $\ln 2 = 0.693\text{ nats}$ :

<!--en:fefa4e5b-->
::: {.slide title="Ce que font les couches profondes : l'information exploitable"}

<!--en:478ba0ba-->
[Interpréter la DPI en apprentissage profond]{.kicker}

<!--en:cc3a9c8e-->
Le long d'un réseau à propagation avant $Y \to X \to Z_1 \to Z_2 \to \cdots$, l'inégalité de traitement des données garantit :

<!--en:7c81ec36-->
- **Pourquoi la profondeur aide :** les couches cachées ne peuvent pas créer d'information de Shannon nouvelle, mais elles démêlent des variétés concentriques (par exemple $Z_1 = \|X\|_2^2 \in \{1, 4\}$) afin qu'une lecture linéaire restreinte $\mathcal{V}$ puisse extraire la totalité de $\ln 2$ nat (**information exploitable**).

<!--en:40185af0-->
::: {.slide title="Inégalité de Fano : prédire exige de l'information"}

<!--en:bdb5f4d8-->
[Minorer l'erreur de classification]{.kicker}

<!--en:a3abf1c7-->
Quelle quantité d'information mutuelle $I(X; Y)$ une entrée $X$ doit-elle porter sur une étiquette $Y$ à $k$ classes pour qu'*un* classifieur $\hat{Y} = g(X) \in \{1, \ldots, k\}$ atteigne une probabilité d'erreur $P_e = \Pr(\hat{Y} \neq Y)$ ?

<!--en:d5cf21ad-->
**Théorème (inégalité de Fano) :** pour toute cible $Y$ à $k$ classes et tout estimateur $\hat{Y} = g(X) \in \{1, \ldots, k\}$ de taux d'erreur $P_e = \Pr(\hat{Y} \neq Y)$,
$$H_b(P_e) + P_e \log(k - 1) \ge H(Y \mid X) = H(Y) - I(X; Y)$$

<!--en:f6fe6a32-->
- **Intuition par le codage (réparer $\hat{Y}$) :** pour reconstruire $Y$ à partir de $\hat{Y}$, on transmet $H_b(P_e)$ nats indiquant si $\hat{Y}$ s'est trompé, plus au plus $\log(k-1)$ nats précisant laquelle des $k-1$ autres classes s'est produite en cas d'erreur (probabilité $P_e$).

<!--en:8942ac01-->
::: {.slide title="Démonstration en trois étapes de l'inégalité de Fano"}

<!--en:b5050e3a-->
[Indicatrice d'erreur et règle de chaînage]{.kicker}

<!--en:a5cd4e08-->
Soit $W = \mathbf{1}\{\hat{Y} \neq Y\} \in \{0, 1\}$ l'indicatrice binaire d'erreur ($P(W = 1) = P_e$). Développer l'entropie conditionnelle $H(W, Y \mid \hat{Y})$ selon les deux ordres :

<!--en:72f63103-->
- **Étape 1 ($W$ est une fonction déterministe de $Y$ et $\hat{Y}$) :**
  $$H(W, Y \mid \hat{Y}) = H(Y \mid \hat{Y}) + \underbrace{H(W \mid Y, \hat{Y})}_{= 0} = H(Y \mid \hat{Y})$$

<!--en:f3a8d82e-->
- **Étape 2 (développer selon $W$ d'abord et majorer chaque terme) :**
  $$H(W, Y \mid \hat{Y}) = \underbrace{H(W \mid \hat{Y})}_{\le H(W) = H_b(P_e)} + \underbrace{H(Y \mid W, \hat{Y})}_{= (1-P_e)\cdot 0 + P_e H(Y \mid W=1, \hat{Y}) \le P_e \log(k-1)}$$

<!--en:1d01ebcc-->
- **Étape 3 (appliquer le traitement des données à $Y \to X \to \hat{Y}$) :** comme $I(Y; \hat{Y}) \le I(Y; X)$, on obtient $H(Y \mid X) \le H(Y \mid \hat{Y}) \le H_b(P_e) + P_e \log(k - 1)$. $\blacksquare$

<!--en:1adb090d-->
::: {.slide title="Le certificat de perte de test : I(X ; Y) ≥ H(Y) − L"}

<!--en:8ea1d6d6-->
[Certificat variationnel de Barber-Agakov]{.kicker}

<!--en:9a1ac2c9-->
Alors que l'inégalité de Fano repose sur le taux d'erreur binaire $P_e$, tout prédicteur probabiliste $q(y \mid x)$ de perte d'entropie croisée hors échantillon $L = \mathbb{E}_{(x,y) \sim P_{X,Y}}[-\log q(y \mid x)]$ certifie directement un minorant de $I(X; Y)$ :

<!--en:2e08dc2e-->
::: {.slide title="Les deux courbes de Shannon : capacité et débit-distorsion"}

<!--en:ca5d986f-->
[Extrémiser l'information mutuelle]{.kicker}

<!--en:3200c44b-->
Les deux limites opérationnelles fondamentales établies par Shannon pour la communication et la compression avec perte sont deux problèmes d'extremum duaux portant sur l'information mutuelle :

<!--en:dbde9b07-->
- **Capacité du canal (à gauche) :** fixer le canal bruité $p(y \mid x)$ et *maximiser* sur la loi d'entrée de l'émetteur : $C = \max_{p(x)} I(X; Y)$.

<!--en:6371804c-->
- **Débit-distorsion (à droite) :** fixer la source $p(x)$ et *minimiser* sur l'encodeur avec perte $p(\hat{x} \mid x)$ sous la contrainte de distorsion $D$ : $R(D) = \inf_{p(\hat{x} \mid x): \mathbb{E}[d(X, \hat{X})] \le D} I(X; \hat{X})$.

<!--en:59c37705-->
::: {.slide title="Capacité du canal binaire symétrique"}

<!--en:bdc88c69-->
[Maximiser sur les lois d'entrée]{.kicker}

<!--en:4417ed13-->
Pour un canal binaire symétrique inversant indépendamment chaque bit transmis avec probabilité $\delta \in [0, 1]$, chaque ligne de $p(y \mid x)$ a pour entropie $H_b(\delta)$, si bien que $I(X; Y) = H(Y) - H_b(\delta)$ est maximisée lorsque $Y$ (et donc $X$) suit la loi uniforme ($\tfrac12, \tfrac12$) :

<!--en:3e0b5023-->
::: {.slide title="Débit-distorsion gaussienne : 1 bit divise par deux l'erreur quadratique racine"}

<!--en:ff022d96-->
[Minimiser sur les encodeurs avec perte]{.kicker}

<!--en:8a735c16-->
Pour une source gaussienne $X \sim \mathcal{N}(0, \sigma_X^2)$ sous distorsion quadratique $\mathbb{E}[(X - \hat{X})^2] \le D < \sigma_X^2$, la fonction débit-distorsion s'écrit :

<!--en:a6b4c083-->
- **Démonstration du minorant :**
  $$\begin{aligned} I(X; \hat{X}) &= h(X) - h(X - \hat{X} \mid \hat{X}) \ge h(X) - h(X - \hat{X}) \\ &\ge \tfrac12\log(2\pi e\sigma_X^2) - \tfrac12\log(2\pi e D) = \tfrac12\log(\sigma_X^2/D). \end{aligned}$$

<!--en:dacee9a1-->
- **Atteinte de la borne par le canal gaussien additif :** coder $Z = X + \sigma\epsilon$ et reconstruire la moyenne a posteriori $\hat{X} = \mathbb{E}[X \mid Z] = \frac{\sigma_X^2}{\sigma_X^2 + \sigma^2}Z$ :

<!--en:25032209-->
::: {.slide title="Le goulot d'étranglement de l'information comme débit-distorsion"}

<!--en:7785b855-->
[Apprentissage de représentations pertinentes pour la tâche]{.kicker}

<!--en:775cbdfe-->
Le long de la chaîne $Y \to X \to Z$, le **goulot d'étranglement de l'information** (Tishby et al., 1999) arbitre entre débit de compression et information préservée sur l'étiquette :

<!--en:fe9e26ce-->
- **Identité débit-distorsion :** $I(Y; Z) = I(X; Y) - \mathbb{E}[D_{\textrm{KL}}(p(y \mid x) \| p(y \mid z))]$, et l'encodeur s'effondre toujours ($I(X; Z) = 0$) dès que $\beta \le 1$.

<!--en:18d47a00-->
::: {.slide title="Solution analytique du goulot d'étranglement gaussien"}

<!--en:f3999d7e-->
[Frontière concave et transition de phase]{.kicker}

<!--en:58bd9e8f-->
Pour le couple gaussien bivarié $(X, Y)$ de corrélation $\rho = 0.9$ ($I(X; Y) = 0.830\text{ nats}$) et l'encodeur additif $Z = X + \sigma\epsilon$, noter le débit $u = I(X; Z) = \tfrac12\log(1 + \sigma^{-2})$ fournit la frontière optimale exacte :

<!--en:d5cf71e6-->
- **Courbe concave dans le plan d'information :**
  $$I(Y; Z) = -\frac{1}{2}\log\Big(1 - \rho^2\big(1 - e^{-2u}\big)\Big)$$

<!--en:eaafdacf-->
- **Transition de phase en $\beta_c = 1/\rho^2$ :** la frontière quitte $(0, 0)$ avec la pente $\frac{dI(Y;Z)}{du}\big|_{u=0} = \rho^2 = 0.81$. Pour tout $\beta \le 1/\rho^2 \approx 1.235$, l'encodeur optimal **s'effondre** ($u^* = 0$).

<!--en:da41a32d-->
- **Point de fonctionnement pour $\beta > 1/\rho^2$ :**
  $$u^* = \frac{1}{2}\log\frac{\rho^2(\beta - 1)}{1 - \rho^2}$$

<!--en:a5abeba0-->
::: {.slide title="Vérifier la transition de phase du goulot d'étranglement et le VIB"}

<!--en:bb361bb0-->
[Recherche sur grille et autoencodeurs variationnels]{.kicker}

<!--en:3a09721b-->
Une recherche sur grille portant sur $4{,}001$ échelles de bruit $\sigma$ confirme l'effondrement en $\beta = 1.20$ et l'amorçage en $\beta = 1.25$ :

<!--en:a03ce4b3-->
- **Goulot d'étranglement variationnel (VIB) et VAE :** lorsque $p(z)$ est inconnue, la remplacer par une loi a priori $r(z) = \mathcal{N}(0, I)$ majore le débit via $\mathbb{E}_x[D_{\textrm{KL}}(p(z \mid x) \| r(z))] = I(X; Z) + D_{\textrm{KL}}(p(z) \| r(z)) \ge I(X; Z)$, soit exactement le régularisateur KL d'un autoencodeur variationnel.

<!--en:ec8af6e0-->
::: {.slide title="Vérification des acquis : canaux en cascade, capacité et IB"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:e140a4fa-->
Résoudre ces trois problèmes :

<!--en:90ca82e6-->
1. **Deux lignes bruitées en série :** un bit équilibré $X$ traverse un canal à inversion de paramètre $\delta_1 = 0.1$ pour donner $Y$, puis $Y$ traverse un canal à inversion indépendant de paramètre $\delta_2 = 0.2$ pour donner $Z$. Que valent $I(X; Y)$, $I(X; Z)$, $I(X; Z \mid Y)$ et $I(X; Y \mid Z)$ ?

<!--en:10a664c4-->
2. **Capacité du canal binaire symétrique :** pourquoi un canal binaire symétrique de probabilité d'inversion $\delta = 1.0$ possède-t-il la même capacité ($\ln 2\text{ nats}$) qu'un canal sans bruit ($\delta = 0$), tandis que $\delta = 0.5$ donne une capacité nulle $0$ ?

<!--en:82db2a1b-->
3. **Point de fonctionnement du goulot d'étranglement gaussien :** pour le couple gaussien en $\rho = 0.9$ ($\rho^2 = 0.81$), calculer le débit optimal $u^* = I(X; Z)^*$ et l'information préservée sur l'étiquette $I(Y; Z)^*$ pour le multiplicateur de compromis $\beta = 2$.

<!--en:29b5f4fc-->
::: {.slide title="Vérification des acquis : canaux en cascade, capacité et IB (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:61ccedf4-->
1. **Inversions en cascade :** $I(X; Y) = \ln 2 - H_b(0.1) = 0.368\text{ nats}$. La probabilité d'inversion composée vaut $0.1(0.8) + 0.9(0.2) = 0.26$, d'où $I(X; Z) = \ln 2 - H_b(0.26) = 0.120\text{ nats}$. Par la chaîne de Markov $X \to Y \to Z$, $I(X; Z \mid Y) = 0$, et la règle de chaînage donne $I(X; Y \mid Z) = 0.368 - 0.120 = 0.248\text{ nats}$.

<!--en:1c996b23-->
2. **Capacité du canal binaire symétrique :** $C(\delta) = \ln 2 - H_b(\delta)$. En $\delta = 1$, chaque bit est inversé de façon déterministe ($H_b(1) = 0$) et il suffit au récepteur de l'inverser à nouveau ; en $\delta = 0.5$, la sortie est une pièce équilibrée indépendante de l'entrée ($H_b(0.5) = \ln 2 \implies C = 0$).

<!--en:7fa4c5a5-->
3. **IB gaussien en $\beta = 2$ :** comme $\beta = 2 > 1/0.81 = 1.235$, $u^* = \tfrac12\ln\frac{0.81(1)}{0.19} = 0.725\text{ nats}$, et $I(Y; Z)^* = \tfrac12\ln\frac{1}{2(0.19)} = 0.484\text{ nats}$.

<!--en:58236a55-->
::: {.slide title="Résumé : information mutuelle et goulots d'étranglement"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:aa4f0aae-->
| Concept / théorème | Formule mathématique | Invariance / borne clé | Rôle en apprentissage profond |

<!--en:ee62a718-->
| **Information mutuelle** | $I(X; Y) = D_{\textrm{KL}}(P_{X,Y} \| P_X \otimes P_Y)$ | $I(\phi(X); \psi(Y)) = I(X; Y)$ sous bijections | Mesure en nats toute dépendance non linéaire |

<!--en:b2b0f861-->
| **IM gaussienne** | $I(X; Y) = -\tfrac12\log(1 - \rho^2)$ | Ne dépend que de la variance inexpliquée $1-\rho^2$ | Référence exacte ; diverge quand $\rho \to \pm 1$ ($Y = X$) |

<!--en:a02b1212-->
| **IM ponctuelle (PMI)** | $\textrm{pmi}(x, y) = \log\frac{p(x,y)}{p(x)p(y)}$ | $\mathbb{E}_{P_{X,Y}}[\textrm{pmi}] = I(X; Y)$ ; $\mathbb{E}_{P_X\otimes P_Y}[e^{\textrm{pmi}}] = 1$ | Tri de collocations TAL ; critique optimal Word2Vec et InfoNCE |

<!--en:ee010d62-->
| **Traitement des données** | $X \to Y \to Z \implies I(X; Z) \le I(X; Y)$ | Écart $I(X; Y \mid Z) \ge 0$ (0 ssi statistique exhaustive) | Les couches ne créent pas d'info sur l'étiquette ; elles la rendent lisible |

<!--en:25ba3240-->
| **Fano et certificat de perte** | $H_b(P_e) + P_e\log(k-1) \ge H(Y \mid X)$ ; $I \ge H(Y) - L$ | Valable pour tout classifieur $\hat{Y} = g(X)$ ou modèle $q(y \mid x)$ | Certifie l'information minimale d'entrée via l'exactitude ou la NLL |

<!--en:b457bcb6-->
| **Capacité et débit-distorsion** | $C = \max_{p(x)} I(X; Y)$ ; $R(D) = \min_{\mathbb{E}d \le D} I(X; \hat{X})$ | CBS : $\ln 2 - H_b(\delta)$ ; RD gaussienne : $\tfrac12\log(\sigma_X^2/D)$ | Limites fondamentales des canaux bruités et autoencodeurs avec perte |

<!--en:d145d996-->
| **Goulot d'étranglement (IB)** | $\min_{p(z\mid x)} I(X; Z) - \beta I(Y; Z)$ | Effondrement gaussien si $\beta \le 1/\rho^2$ ; débit VIB $\le \mathbb{E}[D_{\textrm{KL}}(p \| r)]$ | Compression orientée tâche ; explique le régularisateur KL des VAE |
