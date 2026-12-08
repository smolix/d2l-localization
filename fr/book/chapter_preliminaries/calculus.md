<!--en:5ed86b2f-->
# Calcul différentiel

<!--en:4220625a-->
Dans la Grèce antique, Archimède a calculé l'aire d'un disque en y inscrivant des polygones réguliers dont le nombre de côtés croît vers $n \to \infty$ (:numref:`fig_circle_area`) : à mesure que les triangles s'affinent, leur hauteur tend vers $r$ et la somme de leurs bases s'approche de la circonférence $2\pi r$, ce qui donne l'aire $\frac{1}{2} r (2\pi r) = \pi r^2$. Approcher des grandeurs courbes par de petits morceaux linéaires à la limite des pas infinitésimaux est à l'origine tant du calcul intégral que du *calcul différentiel*.

<!--en:6972b253-->
![Polygones réguliers à 4, 5, 6 et 8 côtés inscrits dans un cercle. À mesure que le nombre de côtés augmente, l'aire du polygone tend vers l'aire du disque.](../img/polygon-circle.svg)

<!--en:4737c3fd-->
En apprentissage profond, le calcul différentiel est le moteur de l'*optimisation*. Entraîner un modèle revient à ajuster ses paramètres afin de minimiser une fonction de perte scalaire qui mesure à quel point le modèle s'écarte de ses exemples d'entraînement. Avec des millions ou des milliards de paramètres, sonder chaque paramètre par tâtonnements exigerait des millions de passes avant à chaque mise à jour. Au lieu de cela, la *dérivée* indique le taux instantané de variation de la perte par rapport à chaque paramètre ; rassembler toutes les dérivées partielles dans le vecteur *gradient* identifie la direction de plus forte croissance, et la *règle de la chaîne* assemble les gradients à travers des couches imbriquées en une seule passe arrière.

<!--en:5fdcc53c-->
Dans cette section, nous développons les dérivées, les gradients et la règle de la chaîne sur un exemple fil conducteur de régression linéaire suffisamment petit pour que chaque valeur numérique se vérifie à la main. À la :numref:`sec_autograd`, nous verrons comment les frameworks d'apprentissage profond automatisent ces calculs pour des programmes quelconques.

<!--en:da5733be-->
## Dérivées

<!--en:410f022f-->
### La dérivée comme limite

<!--en:c07f7586-->
Supposons qu'un modèle à un seul paramètre prédise la valeur constante $w$ pour chaque exemple, et que nous l'évaluions sur trois exemples d'entraînement d'étiquettes $1$, $1$ et $0$. La somme des erreurs quadratiques donne

<!--en:1f3f0fd4-->
En $w = 1$, la perte vaut $L(1) = 1$ :

<!--en:49143084-->
Pour observer comment $L(w)$ réagit à une petite perturbation $h \neq 0$, évaluons le taux d'accroissement $\frac{L(1+h) - L(1)}{h}$ lorsque $h$ diminue de $10^{-1}$ à $10^{-5}$ :

<!--en:4dbac01b-->
Développer $L(1+h) = 1 + 2h + 3h^2$ montre que $\frac{L(1+h) - L(1)}{h} = 2 + 3h \to 2$ quand $h \to 0$. Formellement, pour $f: \mathbb{R} \rightarrow \mathbb{R}$, la *dérivée* de $f$ en $x$ est la limite

<!--en:8965ea4d-->
Géométriquement, le taux d'accroissement est la pente de la *droite sécante* passant par $P = (x, f(x))$ et $Q = (x+h, f(x+h))$ ; lorsque $h \to 0$, la sécante pivote jusqu'à devenir la *droite tangente* en $P$ de pente $f'(x)$ (:numref:`fig_calc_secant_tangent`).

<!--en:fc6c518d-->
![Le taux d'accroissement $(f(x+h)-f(x))/h$ est la pente de la sécante passant par $P$ et $Q$. Lorsque $h \to 0$, $Q$ glisse vers $P$ et la sécante tend vers la tangente en $P$, de pente $f'(x)$.](../img/calculus-secant-tangent.svg)

<!--en:440f161e-->
Toutes les fonctions ne sont pas dérivables partout : $|x|$ présente un point anguleux en $x = 0$ (pente $-1$ à gauche, $+1$ à droite). Pire encore, l'exactitude discrète de classification est plate ($f'(x) = 0$) presque partout et saute de façon discontinue lorsqu'une prédiction bascule, ne fournissant aucun signal de gradient. C'est pourquoi l'entraînement des classifieurs minimise des pertes de substitution lisses telles que l'entropie croisée (:numref:`fig_calc_surrogate`).

<!--en:0c1ae89c-->
![L'erreur 0–1 ($1$ pour une prédiction erronée, $0$ pour une prédiction exacte) et une perte de substitution lisse, tracées en fonction d'un score $z$ strictement positif lorsque le classifieur a raison. L'erreur 0–1 est plate de part et d'autre de son saut, si bien que sa pente ne renseigne en rien. La perte de substitution décroît partout et indique aux paramètres dans quel sens évoluer.](../img/calculus-surrogate-loss.svg)

<!--en:f6f622c0-->
### Règles de dérivation

<!--en:7edc5a78-->
Étant donné $y = f(x)$, nous notons $f'(x) = y' = \frac{dy}{dx} = \frac{df}{dx} = \frac{d}{dx} f(x) = Df(x)$. Les dérivées élémentaires usuelles sont

<!--en:d202ca95-->
et les combinaisons de fonctions dérivables $f, g$ obéissent aux règles

<!--en:91fc6fb9-->
La :numref:`fig_calc_product_rule` illustre géométriquement la règle du produit à l'aide de l'aire d'un rectangle de côtés $f(x) \times g(x)$ (les démonstrations complètes figurent à la :numref:`sec_mdl-single_variable_calculus`). Appliquer ces règles à $L(w) = 3w^2 - 4w + 2$ donne immédiatement $L'(w) = 6w - 4$, d'où $L'(1) = 2$.

<!--en:05e15158-->
![La règle du produit vue comme la variation d'aire d'un rectangle. Lorsque $x$ augmente de $h$, les côtés $f(x)$ et $g(x)$ s'allongent d'environ $f'(x) h$ et $g'(x) h$, et l'aire s'accroît de deux fines bandes et d'un coin d'aire $f'(x) g'(x) h^2$, négligeable pour $h$ petit.](../img/calculus-product-rule.svg)

<!--en:aa98099f-->
### Approximation linéaire du premier ordre et minimums

<!--en:ecac162d-->
Multiplier $\frac{f(x+h) - f(x)}{h} \approx f'(x)$ par $h$ donne l'*approximation linéaire du premier ordre*

<!--en:973eeb45-->
Comme $L'(1) = 2 > 0$, diminuer $w$ abaisse la perte. Faire un pas à l'opposé de la dérivée selon $w \leftarrow w - \eta L'(w)$ avec un pas $\eta = 0.1$ déplace $w$ de $1$ à $1 - 0.1(2) = 0.8$ et fait passer $L$ de $1$ à $L(0.8) = 0.72$, valeur proche de la prédiction linéaire $1 + 2(-0.2) = 0.60$ (l'écart de $0.12$ provient de la courbure quadratique négligée $3h^2$). En tout minimum local d'une fonction lisse, la tangente est nécessairement horizontale ($f'(x) = 0$) ; résoudre $L'(w) = 6w - 4 = 0$ fournit l'unique minimiseur global $w^* = 2/3$, qui est la moyenne empirique des trois étiquettes $1, 1, 0$.

<!--en:4658ee63-->
## Dérivées partielles et gradients

<!--en:7133f178-->
### Dérivées partielles

<!--en:74b944d0-->
Associons maintenant à notre problème à trois exemples les entrées scalaires $0$, $1$ et $2$ couplées aux étiquettes $1$, $1$ et $0$, et ajustons une droite affine $w_1 + w_2 \cdot \textrm{input}$ :

<!--en:7dbf47ff-->
Pour une fonction de plusieurs variables $y = f(x_1, \ldots, x_n)$, la *dérivée partielle* par rapport à $x_i$ ne perturbe que la coordonnée $i$ tout en maintenant toutes les autres variables fixes :

<!--en:279daf91-->
En $(w_1, w_2) = (1, 0)$, maintenir $w_2 = 0$ fixe donne $L(w_1, 0) = 3w_1^2 - 4w_1 + 2$, d'où $\frac{\partial L}{\partial w_1}(1, 0) = 2$ ; maintenir $w_1 = 1$ fixe donne $L(1, w_2) = 5w_2^2 + 4w_2 + 1$, de dérivée $10w_2 + 4$, d'où $\frac{\partial L}{\partial w_2}(1, 0) = 4$ (:numref:`fig_calc_partial_slices`).

<!--en:991c3fdd-->
![La perte $L(w_1, w_2)$ du modèle affine au voisinage de $\mathbf{w} = (1, 0)$ (point noir). Fixer $w_2 = 0$ découpe la courbe orange, qui est la perte du modèle constant ; fixer $w_1 = 1$ découpe la courbe verte. Leurs tangentes au point considéré (en tirets) ont pour pentes $\partial L / \partial w_1 = 2$ et $\partial L / \partial w_2 = 4$.](../img/calculus-partial-slices.svg)

<!--en:4716713d-->
Sous forme matricielle (:numref:`sec_linear-algebra`), écrire chaque exemple comme une ligne $(1, \textrm{input}_i)$ de $\mathbf{X}$ donne

<!--en:29578a16-->
Nous pouvons vérifier numériquement ces dérivées partielles en définissant `line_loss(w)` ainsi qu'une fonction auxiliaire de différences finies `numerical_gradient(f, w, h=1e-6)` qui perturbe une coordonnée de `w` à la fois de $h = 10^{-6}$ en `float64` :

<!--en:c3351956-->
Évaluer `numerical_gradient(line_loss, w)` en $\mathbf{w} = (1, 0)$ retrouve nos dérivées partielles analytiques $(2, 4)$ à l'erreur de troncature $O(h) \approx 10^{-6}$ près :

<!--en:f69ccbce-->
Notons que `numerical_gradient` exige $n$ évaluations supplémentaires de $f$ pour $n$ paramètres, ce qui devient rédhibitoire lorsque $n = 10^8$.

<!--en:72af8e7f-->
### Limites de précision numérique des différences finies

<!--en:94c23282-->
Les différences finies souffrent également d'une perte de chiffres significatifs en virgule flottante lorsque $h$ est trop petit. En précision finie (epsilon machine $\epsilon \approx 2.2 \times 10^{-16}$ en `float64`, $\epsilon \approx 1.2 \times 10^{-7}$ en `float32`), soustraire deux nombres presque égaux $f(x+h) - f(x)$ efface les chiffres de poids fort par *annulation catastrophique* (catastrophic cancellation) puis divise par $h$ le résidu d'arrondi d'ordre $\sim \epsilon$. Ainsi, l'*erreur de troncature* ($\propto h$) et l'*erreur d'arrondi* ($\propto \epsilon / h$) s'opposent :

<!--en:950c97dc-->
Afin de comparer l'arithmétique NumPy sur 64 bits au format en virgule flottante sur 32 bits utilisé par défaut en apprentissage profond, convertissons la grille de pas `h` en un tenseur `float32` nommé `h32` :

<!--en:17a8b425-->
Évaluons maintenant `quotient_error(loss, 1, 2, ...)` en $w = 1$ (où la dérivée exacte vaut $L'(1) = 2$) sur l'ensemble des $61$ tailles de pas en `float64` (`h`) et en `float32` (`h32`), en superposant la droite d'erreur de troncature $3h$ et l'asymptote d'arrondi $\epsilon / h$ en `float32` :

<!--en:0937cbaa-->
Équilibrer $3h \approx \epsilon / h$ place le pas optimal en $h^* \approx \sqrt{\epsilon / 3}$, ce qui fait perdre la moitié des chiffres du format (meilleure erreur $\sim 10^{-8}$ vers $h \approx 10^{-8}$ en `float64`, et $\sim 10^{-4}$ vers $h \approx 10^{-4}$ en `float32`). La dérivation analytique par la règle de la chaîne évite aussi bien le coût en $O(n)$ que la perte de précision en $\sqrt{\epsilon}$, cantonnant les différences finies en `float64` à la vérification de gradients dans les tests unitaires.

<!--en:4f6e3e89-->
### Le gradient et la plus forte pente descendante

<!--en:14b6cb3a-->
Concaténer les $n$ dérivées partielles de $f: \mathbb{R}^n \to \mathbb{R}$ forme le vecteur *gradient* $\nabla_{\mathbf{x}} f(\mathbf{x}) = (\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n})^\top$ (de même forme que $\mathbf{x}$), qui généralise l':eqref:`eq_calculus-linear-1d` à des perturbations simultanées $\mathbf{h} \in \mathbb{R}^n$ :

<!--en:5c5f70c8-->
Pour un pas $\mathbf{h} = t\mathbf{d}$ de longueur $t > 0$ le long d'un vecteur unitaire $\mathbf{d}$ ($\|\mathbf{d}\|_2 = 1$), l':eqref:`eq_dot_cos` donne $f(\mathbf{x} + t\mathbf{d}) - f(\mathbf{x}) \approx t\,\|\nabla f(\mathbf{x})\|\cos\theta$. Ainsi, $\nabla f(\mathbf{x})$ pointe dans la direction de *plus forte pente ascendante* ($\theta = 0^\circ$), $-\nabla f(\mathbf{x})$ pointe dans la direction de *plus forte pente descendante* ($\theta = 180^\circ$) et $\nabla f(\mathbf{x})$ est orthogonal à la ligne de niveau passant par $\mathbf{x}$ ($\theta = 90^\circ$) (:numref:`fig_calc_gradient_field`).

<!--en:b4eb400a-->
![Lignes de niveau de la perte $L(w_1, w_2)$ du modèle affine. Les gradients (rouge) sont perpendiculaires à la ligne de niveau passant par leur point de base et pointent vers l'amont. À partir de $\mathbf{w} = (1, 0)$ (point noir), la descente de gradient avec $\eta = 0.1$ (orange) s'élance le long de $-\nabla L$, qui ne vise pas directement le minimum, et progresse en zigzag vers lui.](../img/calculus-gradient-field.svg)

<!--en:5b0e695d-->
Cela motive la *descente de gradient*, $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$ : en partant de $\mathbf{w} = (1, 0)$ avec un taux d'apprentissage $\eta = 0.1$, un pas mène à $(1, 0) - 0.1(2, 4) = (0.8, -0.4)$, réduisant la perte de $1.0$ à $0.4$. Pourquoi la direction de plus forte pente zigzague-t-elle à travers la vallée dans la :numref:`fig_calc_gradient_field` au lieu de pointer droit vers le minimum global $\mathbf{w}^* = (7/6, -1/2)$ ? Parce que « la plus forte pente » se mesure par unité de longueur euclidienne $\|\mathbf{h}\|_2$, laquelle dépend des unités choisies sur chaque axe : étirer l'axe d'une caractéristique aplatit ses lignes de niveau et dévie $-\nabla L$ loin du minimum, raison pour laquelle le centrage-réduction des caractéristiques (:numref:`sec_pandas`) et le préconditionnement de la courbure (:numref:`chap_optimization`) jouent un rôle si décisif en pratique.

<!--en:dba3e234-->
### Identités de calcul matriciel

<!--en:48b96484-->
Trois identités de gradient par rapport à un vecteur (:numref:`sec_mdl-matrix-calculus`) nous permettent de dériver des expressions vectorielles sans développer les coordonnées :

<!--en:43c872a0-->
En développant $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2 = \mathbf{w}^\top(\mathbf{X}^\top\mathbf{X})\mathbf{w} - 2(\mathbf{X}^\top\mathbf{y})^\top\mathbf{w} + \mathbf{y}^\top\mathbf{y}$ puis en appliquant ces règles, nous obtenons

<!--en:67a5b0f2-->
En d'autres termes, chaque composante du gradient est le double du produit scalaire entre la colonne de caractéristique correspondante de $\mathbf{X}$ et le vecteur des résidus $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ ; à l'optimum $\nabla L(\mathbf{w}^*) = \mathbf{0}$, les erreurs de prédiction sont orthogonales à chaque caractéristique.

<!--en:ce6ecec8-->
## La règle de la chaîne

<!--en:6f8e0b0d-->
Les réseaux profonds composent de nombreuses couches imbriquées $y = f_L(f_{L-1}(\cdots f_1(\mathbf{x})\cdots))$ ; dériver de telles compositions sans les développer repose sur la *règle de la chaîne*.

<!--en:ec5a11eb-->
Pour des fonctions scalaires $z = f(u)$ et $u = g(x)$, les taux de variation se multiplient : $\frac{dz}{dx} = \frac{dz}{du}\frac{du}{dx}$. Plus généralement, si $z = f(u_1, \ldots, u_m)$ où chaque $u_j = g_j(x_1, \ldots, x_n)$, les taux se multiplient le long de chaque chemin $x_i \to u_j \to z$ puis s'additionnent sur tous les chemins parallèles :

<!--en:04b6fd58-->
où $\mathbf{J} \in \mathbb{R}^{m \times n}$ est la *matrice jacobienne* de $\mathbf{u}$ par rapport à $\mathbf{x}$, d'éléments $J_{ji} = \frac{\partial u_j}{\partial x_i}$. Pour une application affine $\mathbf{u} = \mathbf{A}\mathbf{x} - \mathbf{y}$, la matrice jacobienne vaut simplement $\mathbf{J} = \mathbf{A}$.

<!--en:c0949c8c-->
Un petit exemple mérite d'être résolu à la main. Posons $z = u^2 + v$ avec $u = x_1 x_2$ et $v = x_2^2$, évalué en $(x_1, x_2) = (1, 2)$. L'entrée $x_2$ rejoint $z$ par deux chemins, l'un passant par $u$ et l'autre par $v$ (:numref:`fig_calc_chain_paths`). Chaque chemin apporte le produit de ses dérivées locales et les deux contributions s'additionnent : $\partial z / \partial x_2 = 4 \cdot 1 + 1 \cdot 4 = 8$.

<!--en:02554915-->
![La règle de la chaîne pour $z = u^2 + v$ avec $u = x_1 x_2$ et $v = x_2^2$ en $(x_1, x_2) = (1, 2)$. Chaque case indique la valeur d'une variable (noir) et la dérivée de $z$ par rapport à elle (rouge), et chaque flèche rouge porte une dérivée locale. Les dérivées se multiplient le long d'un chemin et s'additionnent là où deux chemins convergent, comme en $x_2$.](../img/calculus-parallel-dag.svg)

<!--en:f63a3677-->
En décomposant notre perte linéaire $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ en deux étapes, à savoir (1) les résidus internes $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ de jacobienne $\mathbf{J} = \mathbf{X}$ et (2) la norme quadratique externe $L = \|\mathbf{r}\|^2$ de gradient $\nabla_{\mathbf{r}} L = 2\mathbf{r}$, la règle de la chaîne multivariée retrouve $\nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r})$ en deux passes :

<!--en:6936402f-->
La *passe avant* calcule $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ et $L = \mathbf{r}^\top\mathbf{r}$ ; la *passe arrière* (*rétropropagation*, backpropagation) multiplie $2\mathbf{r}$ par $\mathbf{X}^\top$, calculant ainsi le gradient exact par rapport à tous les paramètres pour un coût comparable à celui d'une évaluation avant. À la :numref:`sec_autograd`, nous confierons cette passe arrière mécanique au moteur de différentiation automatique du framework.

<!--en:30ac03ff-->
## Résumé

<!--en:825f904e-->
La dérivée $f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$ fournit la pente de la tangente ainsi que l'approximation linéaire locale $f(x+h) \approx f(x) + f'(x)h$. Pour $f: \mathbb{R}^n \to \mathbb{R}$, le gradient $\nabla_{\mathbf{x}} f(\mathbf{x})$ rassemble toutes les dérivées partielles, vérifie $f(\mathbf{x}+\mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h}$ et pointe dans la direction de plus forte pente ascendante (perpendiculairement aux lignes de niveau), ce qui motive la descente de gradient $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$. Contrairement aux différences finies, qui coûtent $O(n)$ évaluations et perdent de la précision par annulation catastrophique ($\sim \sqrt{\epsilon}$), la règle de la chaîne multivariée $\nabla_{\mathbf{x}} z = \mathbf{J}^\top \nabla_{\mathbf{u}} z$ propage à rebours les gradients exacts depuis la perte jusqu'à l'ensemble des paramètres en une seule passe arrière, la *rétropropagation*.

<!--en:2294243a-->
## Exercices

<!--en:11ffcb1a-->
1. **Dériver $x^x$ lorsque la base et l'exposant varient tous deux.** Pour $x > 0$, considérez la fonction $f(x) = x^x$, dans laquelle $x$ figure à la fois dans la base et dans l'exposant.
    1. Expliquez pourquoi appliquer uniquement la règle des puissances (en traitant l'exposant comme constant pour obtenir $x \cdot x^{x-1} = x^x$) et appliquer uniquement la règle de l'exponentielle (en traitant la base comme constante pour obtenir $x^x \log x$) sont toutes deux erronées.
    1. Réécrivez $x^x = e^{x \log x}$ puis appliquez la règle de la chaîne et la règle du produit pour déterminer $f'(x)$. Remarquez que la véritable dérivée est la *somme* des deux réponses naïves de la partie 1 ; expliquez pourquoi à l'aide de la règle de la chaîne à deux variables appliquée à $g(u, v) = u^v$ le long de $u = x, v = x$.

<!--en:e70f34e9-->
1. **Pourquoi l'erreur quadratique conduit à la moyenne et l'erreur absolue à la médiane.** Supposons qu'un modèle à un seul paramètre prédise la valeur constante $w \in \mathbb{R}$ pour $n$ exemples d'entraînement portant les étiquettes scalaires $y_1, \ldots, y_n$.
    1. Dérivez la somme des erreurs quadratiques $L_2(w) = \sum_{i=1}^n (w - y_i)^2$ par rapport à $w$, annulez la dérivée et démontrez que l'unique minimiseur est la *moyenne* empirique $w^* = \frac{1}{n}\sum_{i=1}^n y_i$.
    1. Considérez à présent la somme des erreurs absolues $L_1(w) = \sum_{i=1}^n |w - y_i|$. Montrez qu'en tout point $w$ distinct des étiquettes $y_i$, la dérivée $L_1'(w)$ est égale au nombre d'étiquettes strictement inférieures à $w$ diminué du nombre d'étiquettes strictement supérieures à $w$. En quelles valeurs de $w$ la dérivée $L_1'(w)$ cesse-t-elle d'exister ? Déduisez-en que $L_1(w)$ est minimisée par toute *médiane* empirique de $\{y_1, \ldots, y_n\}$.
    1. Pour les quatre étiquettes $\{1, 1, 0, 10\}$, calculez le minimiseur de $L_2$ (moyenne) et le minimiseur de $L_1$ (médiane). Qu'advient-il de chaque minimiseur si la valeur aberrante $10$ est corrompue en $100$ ?

<!--en:8d227e94-->
1. **Gradient de la norme euclidienne.** Calculez le gradient $\nabla_{\mathbf{x}} f(\mathbf{x})$ de la norme euclidienne non élevée au carré $f(\mathbf{x}) = \|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^n x_i^2}$ pour tout vecteur non nul $\mathbf{x} \neq \mathbf{0}$, et vérifiez que $\|\nabla_{\mathbf{x}} f(\mathbf{x})\|_2 = 1$ partout où il est défini. Qu'advient-il du gradient à l'origine $\mathbf{x} = \mathbf{0}$, et pourquoi ?

<!--en:5253e0cf-->
1. **Stabilité du pas de la descente de gradient.** Considérez la minimisation de la cuvette quadratique isotrope $f(\mathbf{x}) = \|\mathbf{x}\|_2^2$ par la mise à jour de descente de gradient $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta \nabla f(\mathbf{x}_k)$ de taux d'apprentissage $\eta > 0$.
    1. En partant de $\mathbf{x}_0 = (1, 1)^\top$, calculez $\mathbf{x}_1$ ainsi que la nouvelle valeur de l'objectif $f(\mathbf{x}_1)$ après un seul pas pour trois choix du taux d'apprentissage : $\eta = 0.1$, $\eta = 1.0$ et $\eta = 2.0$.
    1. Exprimez $\mathbf{x}_{k+1}$ sous forme explicite en fonction de $\mathbf{x}_k$ et de $\eta$. Pour quel intervalle de taux d'apprentissage $\eta > 0$ un pas de descente de gradient fait-il diminuer strictement $f(\mathbf{x})$ depuis tout point de départ non nul $\mathbf{x}_k \neq \mathbf{0}$ ? Quelle valeur particulière de $\eta$ saute directement au minimum global $\mathbf{x}^* = \mathbf{0}$ en un seul pas, et que se passe-t-il lorsque $\eta > 1$ ?
    1. Caractérisez les points stationnaires $\mathbf{x}$ en lesquels un pas de descente de gradient laisse le vecteur de paramètres inchangé ($\mathbf{x}_{k+1} = \mathbf{x}_k$), tant pour $f(\mathbf{x}) = \|\mathbf{x}\|_2^2$ que pour un objectif dérivable général $f$.

<!--en:2aa487b4-->
1. [code] **Différences centrées face aux différences décentrées à droite.** ● La *différence finie à droite* $\frac{f(x+h) - f(x)}{h}$ étudiée dans cette section présente une erreur de troncature en $O(h)$. La *différence finie centrée* symétrique

   $$\frac{f(x+h) - f(x-h)}{2h}$$

   évalue $f$ en $x+h$ et en $x-h$ de façon à annuler les termes quadratiques qui produisaient le terme en $O(h)$. Écrivez une version à différences centrées de `quotient_error` et évaluez-la sur notre grille logarithmique de valeurs de $h$ en `float64` :
    1. Pour la perte quadratique $L(w) = 3w^2 - 4w + 2$ en $w = 1$, tracez sur les mêmes axes log-log les courbes d'erreur des différences à droite et des différences centrées. Pourquoi l'erreur des différences centrées tombe-t-elle directement au niveau de l'epsilon machine ($\sim 10^{-16}$) dès un grand pas $h = 10^{-1}$ sur une fonction quadratique ?
    1. Répétez maintenant la comparaison sur une fonction non quadratique, $f(x) = e^x$ en $x = 0$ (où $f'(0) = 1$). Comparez la pente de la branche de troncature aux grands $h$ de la courbe centrée à la branche de pente $1$ des différences à droite, identifiez le pas optimal $h^*$ ainsi que l'erreur minimale atteignable par chaque méthode, puis expliquez ces deux résultats à l'aide du développement de Taylor $e^{\pm h} = 1 \pm h + \frac{h^2}{2} \pm \frac{h^3}{6} + \cdots$.

<!--en:d457ddb3-->
1. [code] **Vérification de gradients en `float64` face à `float32`.** ● Bien que les différences finies soient beaucoup trop lentes pour l'entraînement, les différences finies centrées constituent l'étalon-or des tests unitaires de gradients établis à la main ou de noyaux personnalisés.
    1. Écrivez une fonction `central_gradient(f, x, h=1e-5)` qui estime $\nabla f(\mathbf{x})$ pour $f: \mathbb{R}^n \to \mathbb{R}$ par différences centrées. Utilisez-la en `float64` pour tester l'identité du gradient d'une forme quadratique $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ sur une matrice aléatoire *non symétrique* $\mathbf{A}$ de taille $5 \times 5$ en un vecteur aléatoire $\mathbf{x} \in \mathbb{R}^5$, et relevez l'erreur relative maximale sur les cinq coordonnées.
    1. Exécutez maintenant le même contrôle face à la formule *erronée* $2\mathbf{A}\mathbf{x}$ (erreur courante commise lorsqu'on oublie que $\mathbf{A}$ n'est pas symétrique). Quelle est désormais l'ampleur de l'erreur relative ?
    1. Répétez enfin le contrôle de la formule exacte $(\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ en `float32` sur 32 bits à l'aide des tenseurs du framework pour $h \in \{10^{-1}, 10^{-2}, \ldots, 10^{-6}\}$. Quelle valeur de $h$ atteint la plus petite erreur relative en `float32`, pourquoi diffère-t-elle de l'optimum $h^* \approx 10^{-4}$ des différences à droite, et quel seuil d'erreur relative sépare nettement en `float32` une implémentation exacte d'un gradient bogué ?

<!--en:f162ccbe-->
[Discussions](https://d2l.discourse.group/t/32)

<!--en:c02ea5db-->
[Discussions](https://d2l.discourse.group/t/33)

<!--en:6e9d2b15-->
[Discussions](https://d2l.discourse.group/t/197)

<!--en:1575f8ea-->
[Discussions](https://d2l.discourse.group/t/17969)

<!--en:0cc0fd39-->
Calcul différentiel : dérivées, gradients, jacobiennes et règle de la chaîne<br>**approximations linéaires locales · pentes des tangentes · plus forte pente · graphes de calcul · limites des différences finies**

<!--en:9b0361c4-->
::: {.slide title="Pourquoi l'analyse guide l'apprentissage : la boussole de l'optimisation"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:b0b2ea51-->
- **Des substituts lisses remplacent l'exactitude 0–1 plate :** une fonction en escalier a une pente nulle presque partout ; des pertes lisses (entropie croisée, EQM) offrent une tangente locale $f(x+h) \approx f(x) + f'(x)h$.

<!--en:7233b752-->
- **Un seul gradient face à $d+1$ sondages aveugles :** perturber un par un $d = 10^9$ poids exige $10^9$ passes avant, tandis que $\nabla_{\mathbf{w}}\mathcal{L}$ indique la montée sur les $d$ coordonnées en une seule passe arrière.

<!--en:83777c05-->
::: {.slide title="De la pente des sécantes à la dérivée"}

<!--en:bd012d73-->
[Analyse à une variable]{.kicker}

<!--en:fbf2101b-->
- La **dérivée** $f'(x)$ est le taux de variation instantané, limite de la **pente de la sécante** reliant $(x, f(x))$ à $(x+h, f(x+h))$ lorsque $h \to 0$ :
  $$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

<!--en:fd6e97a0-->
- Sur $L(w) = 3w^2 - 4w + 2$ en $w = 1$, développer $L(1+h) = 1 + 2h + 3h^2$ donne $\frac{L(1+h)-L(1)}{h} = 2 + 3h \to 2$ :

<!--en:2de1039e-->
::: {.slide title="Visualiser la tangente comme approximation linéaire locale"}

<!--en:2e4fe053-->
[Linéarité locale]{.kicker}

<!--en:9b1d2771-->
- **Développement de Taylor du premier ordre au voisinage de $a$ :**
  $$f(x) \approx f(a) + f'(a)(x - a)$$
  En $w = 1$ ($L(1) = 1$, $L'(1) = 2$), la droite tangente s'écrit $T(w) = 1 + 2(w - 1) = 2w - 1$.

<!--en:53adeff8-->
- **Pourquoi la linéarité locale justifie la descente de gradient :** pour un petit pas $\Delta w = -\eta L'(w)$ de taux d'apprentissage $\eta > 0$ :
  $$L\big(w - \eta L'(w)\big) \approx L(w) - \eta \big[L'(w)\big]^2 < L(w)$$

<!--en:c87398d1-->
- Partir de $w = 1$ avec $\eta = 0.1$ donne $w = 1 - 0.1(2) = 0.8$, abaissant $L$ de $1.0$ à $0.72$ (prédiction linéaire : $0.60$). Poser $L'(w^*) = 6w^* - 4 = 0$ localise le minimum global $w^* = 2/3$.

<!--en:d422adfc-->
::: {.slide title="Règles élémentaires de dérivation et règle du produit"}

<!--en:8761149c-->
[Dérivation analytique]{.kicker}

<!--en:65cfcb23-->
| Fonction | Dérivée $\frac{d}{dx}$ | Règle | Formule |

<!--en:3ae81821-->
| Constante $C$ | $0$ | **Linéarité** | $(\alpha u + \beta v)' = \alpha u' + \beta v'$ |

<!--en:48112488-->
| Puissance $x^n$ | $n x^{n-1}$ | **Produit** | $(u\,v)' = u'v + u\,v'$ |

<!--en:3def97e7-->
| Exponentielle $e^x$ | $e^x$ | **Quotient** | $(u/v)' = (u'v - u\,v')/v^2$ |

<!--en:df4c84c5-->
| Logarithme $\ln x$ | $1/x$ | **$3w^2 - 4w + 2$** | $3(2w) - 4(1) = 6w - 4$ |

<!--en:f94a93c3-->
- **Géométrie de la règle du produit :** accroître un rectangle $f(x)g(x)$ d'un pas $h$ ajoute deux bandes $g(x)f'(x)h + f(x)g'(x)h$ ainsi qu'un coin en $O(h^2)$ qui disparaît quand $h \to 0$.

<!--en:ef667715-->
::: {.slide title="Dérivées partielles : découper une surface à plusieurs variables"}

<!--en:a36b8745-->
[Analyse à plusieurs variables]{.kicker}

<!--en:f0c122a0-->
- Pour $f: \mathbb{R}^n \to \mathbb{R}$, la **dérivée partielle** $\frac{\partial f}{\partial x_i}$ maintient toutes les coordonnées fixes sauf $x_i$, mesurant la pente d'une coupe 1D :
  $$\frac{\partial f}{\partial x_i} = \lim_{h \to 0} \frac{f(x_1, \ldots, x_i + h, \ldots, x_n) - f(x_1, \ldots, x_n)}{h}$$

<!--en:9747374f-->
- Sur la perte linéaire $L(w_1, w_2) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ en $\mathbf{w} = (1, 0)$, les coupes donnent $L(w_1, 0) = 3w_1^2 - 4w_1 + 2$ et $L(1, w_2) = 5w_2^2 + 4w_2 + 1$, d'où $\frac{\partial L}{\partial w_1} = 2$ et $\frac{\partial L}{\partial w_2} = 4$ :

<!--en:4ea1b61f-->
::: {.slide title="Le vecteur gradient : plus forte pente et lignes de niveau"}

<!--en:3353e0e3-->
[Géométrie du gradient]{.kicker}

<!--en:74437d8b-->
- Empiler les $n$ dérivées partielles forme le **gradient** $\nabla_{\mathbf{x}} f(\mathbf{x}) = \big[\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n}\big]^\top \in \mathbb{R}^n$.

<!--en:0f24fd93-->
- Par Cauchy-Schwarz, le taux de variation directionnel le long d'un vecteur unitaire $\mathbf{u}$ formant un angle $\theta$ avec $\nabla f(\mathbf{x})$ vaut $D_{\mathbf{u}} f(\mathbf{x}) = \nabla f(\mathbf{x})^\top \mathbf{u} = \|\nabla f(\mathbf{x})\|_2 \cos\theta$ :
  - **Plus forte pente ascendante ($\theta = 0^\circ$) :** $\nabla f(\mathbf{x})$ pointe directement vers l'amont.
  - **Plus forte pente descendante ($\theta = 180^\circ$) :** $-\nabla f(\mathbf{x})$ pointe directement vers l'aval.
  - **Orthogonalité aux lignes de niveau ($\theta = 90^\circ$) :** $D_{\mathbf{u}} f = 0$ le long des courbes $f(\mathbf{x}) = c$.

<!--en:17539517-->
::: {.slide title="Approximation linéaire multivariée et pas de descente de gradient"}

<!--en:106df48d-->
[Optimisation du premier ordre]{.kicker}

<!--en:8cf03165-->
Perturber simultanément les $n$ coordonnées de $\boldsymbol{\epsilon} \in \mathbb{R}^n$ additionne les variations linéaires sur chaque axe :

<!--en:8a82567b-->
- **Décroissance locale garantie :** choisir le pas de descente de gradient $\boldsymbol{\epsilon} = -\eta \nabla_{\mathbf{x}} f(\mathbf{x})$ avec un petit taux d'apprentissage $\eta > 0$ donne :
  $$f\big(\mathbf{x} - \eta \nabla_{\mathbf{x}} f(\mathbf{x})\big) \approx f(\mathbf{x}) - \eta \big\|\nabla_{\mathbf{x}} f(\mathbf{x})\big\|_2^2 \le f(\mathbf{x})$$

<!--en:2421b398-->
- Tant que $\nabla_{\mathbf{x}} f(\mathbf{x}) \neq \mathbf{0}$ et que $\eta$ est assez petit pour que l'approximation linéaire reste valide, chaque pas diminue strictement $f$.

<!--en:623ff18a-->
- **Pourquoi la descente de gradient zigzague :** sur le modèle linéaire en $\mathbf{w}_0 = [1, 0]^\top$, $\nabla L(\mathbf{w}_0) = [2, 4]^\top$. Un pas avec $\eta = 0.1$ met à jour :
  $$\mathbf{w}_1 = \begin{bmatrix} 1 \\ 0 \end{bmatrix} - 0.1 \begin{bmatrix} 2 \\ 4 \end{bmatrix} = \begin{bmatrix} 0.8 \\ -0.4 \end{bmatrix}, \quad L(\mathbf{w}_1) = 0.40 < 1.0$$

<!--en:37669c17-->
- Comme $-\nabla L$ est perpendiculaire aux lignes de niveau *elliptiques* au lieu de viser le centre $\mathbf{w}^* = [7/6, -1/2]^\top$, la trajectoire descend la vallée en zigzag.

<!--en:a3bdabb4-->
::: {.slide title="La règle de la chaîne à plusieurs variables et les graphes orientés acycliques"}

<!--en:f5f26c40-->
[Compositions et graphes]{.kicker}

<!--en:073f9d6b-->
- **Règle de la chaîne sur un seul chemin :** lorsque $z = f(u)$ et $u = g(x)$, les sensibilités locales se multiplient le long de la chaîne d'arêtes $x \to u \to z$ :
  $$\frac{dz}{dx} = \frac{dz}{du}\frac{du}{dx}$$

<!--en:c1ea5a0b-->
- **Règle de la chaîne multivariée sur un graphe :** lorsque $y = f(\mathbf{u})$ dépend de nœuds intermédiaires $u_1, \ldots, u_m$ et que chaque $u_i = g_i(\mathbf{x})$ dépend des entrées $x_1, \ldots, x_n$ :
  $$\frac{\partial y}{\partial x_j} = \sum_{i=1}^m \frac{\partial y}{\partial u_i} \frac{\partial u_i}{\partial x_j} \quad \Longleftrightarrow \quad \nabla_{\mathbf{x}} y = \mathbf{J}^\top \nabla_{\mathbf{u}} y$$

<!--en:3f877869-->
- **Règle graphique :** multiplier les poids des arêtes (dérivées locales) le long de chaque chemin orienté reliant $x_j$ à $y$, puis **sommer sur tous les chemins parallèles**.

<!--en:ef967a43-->
::: {.slide title="Exemple résolu : sommer des chemins parallèles sur un graphe de calcul"}

<!--en:554e0ed7-->
[Règle de la chaîne en action]{.kicker}

<!--en:f5ceab83-->
Pour $z = u^2 + v$ avec $u = x_1 x_2$ et $v = x_2^2$ en $(x_1, x_2) = (1, 2)$ :

<!--en:701e3104-->
- **Passe avant (bleu) :** $u = 2,\; v = 4 \implies z = 2^2 + 4 = 8$.

<!--en:0f568de6-->
- **Passe arrière (rouge) :** les adjoints amont valent $\frac{\partial z}{\partial u} = 2u = 4$ et $\frac{\partial z}{\partial v} = 1$ :
  $$\frac{\partial z}{\partial x_1} = 4 \cdot 2 = 8, \quad \frac{\partial z}{\partial x_2} = 4(1) + 1(4) = 8$$

<!--en:6098f9b6-->
- Réutiliser $\frac{\partial z}{\partial u} = 4$ évite tout développement symbolique de $z(x_1, x_2)$.

<!--en:710b680e-->
::: {.slide title="Identités de calcul matriciel et jacobiennes de fonctions vectorielles"}

<!--en:08e5232d-->
[Calcul vectoriel et matriciel]{.kicker}

<!--en:ed87852b-->
| Expression | Fonction $f(\mathbf{x})$ | Gradient / jacobienne | Application en apprentissage profond |

<!--en:f7baacb3-->
| **Forme linéaire** | $\mathbf{a}^\top \mathbf{x}$ | $\nabla_{\mathbf{x}}(\mathbf{a}^\top \mathbf{x}) = \mathbf{a}$ | Neurone linéaire $\mathbf{w}^\top \mathbf{x} + b$ |

<!--en:0569b947-->
| **Forme quadratique** | $\mathbf{x}^\top \mathbf{A} \mathbf{x}$ | $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ | Termes hessiens ($2\mathbf{A}\mathbf{x}$ si $\mathbf{A} = \mathbf{A}^\top$) |

<!--en:1cd38ae2-->
| **Norme $L_2$ au carré** | $\|\mathbf{x}\|_2^2 = \mathbf{x}^\top \mathbf{x}$ | $\nabla_{\mathbf{x}}\|\mathbf{x}\|_2^2 = 2\mathbf{x}$ | Décroissance des poids et résidus d'EQM |

<!--en:ad10c17c-->
| **Moindres carrés** | $\|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2$ | $\nabla_{\mathbf{w}} L = 2\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ | Gradient sur lot en régression linéaire |

<!--en:441ef7f1-->
| **Fonction vectorielle** | $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ | $\mathbf{J}_{\mathbf{f}}(\mathbf{x}) \in \mathbb{R}^{m \times n},\; (\mathbf{J}_{\mathbf{f}})_{ij} = \frac{\partial f_i}{\partial x_j}$ | Composition de couches : $\mathbf{J}_{\mathbf{f} \circ \mathbf{g}} = \mathbf{J}_{\mathbf{f}}\mathbf{J}_{\mathbf{g}}$ |

<!--en:4c9b0701-->
Pour toute application affine $\mathbf{u} = \mathbf{A}\mathbf{x} + \mathbf{b}$, $\mathbf{J}_{\mathbf{u}}(\mathbf{x}) = \mathbf{A}$, de sorte que rétropropager $\nabla_{\mathbf{u}} y$ multiplie par $\mathbf{A}^\top$ : $\nabla_{\mathbf{x}} y = \mathbf{A}^\top \nabla_{\mathbf{u}} y$.

<!--en:dc5877d2-->
::: {.slide title="De la règle de la chaîne à la rétropropagation : produits vecteur-jacobienne"}

<!--en:37c3ee3d-->
[Passes avant et arrière]{.kicker}

<!--en:abcf1fe8-->
- **Graphe à deux étages ($\mathbf{w} \to \mathbf{r} \to L$) :** la passe avant calcule $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ et $L = \|\mathbf{r}\|_2^2$.

<!--en:2c7c60c4-->
- **VJP arrière :** propage $\nabla_{\mathbf{r}} L = 2\mathbf{r}$ en $\nabla_{\mathbf{w}} L = \mathbf{X}^\top (2\mathbf{r})$ en $O(mn)$ FLOPs :

<!--en:67634904-->
::: {.slide title="Pourquoi ne pas simplement utiliser les différences finies numériques ?"}

<!--en:01e101ba-->
[Dérivation numérique face à la dérivation analytique]{.kicker}

<!--en:2a67ea66-->
Approcher $f'(x) \approx \frac{f(x+h) - f(x)}{h}$ souffre de **deux défauts rédhibitoires** en apprentissage profond :

<!--en:45c0f3f8-->
1. **La courbe numérique en V :**
   - **Pas $h$ trop grand :** l'erreur de troncature de Taylor croît en $O(h)$ (ou $O(h^2)$ par différences centrées).
   - **Pas $h$ trop petit :** soustraire deux flottants presque égaux $f(x+h) - f(x)$ efface les bits de mantisse (**annulation catastrophique**, erreur $\sim \epsilon / h$, plafonnant `float32` à $\sim 4$ chiffres valides).

<!--en:b6cf0bff-->
2. **Explosion du coût en $O(d)$ :** perturber $d = 10^9$ poids exige **$10^9 + 1$ passes avant** par pas, alors que la différentiation automatique inverse (§{sec_autograd}) ne prend qu'**une seule passe arrière**.

<!--en:8e717126-->
::: {.slide title="Vérification des acquis : gradients, lignes de niveau et règle de la chaîne"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:fc0740c9-->
1. **Géométrie du gradient :** en $\mathbf{x} = (1, 2)$, $\nabla f(\mathbf{x}) = [3, -4]^\top$. Quels sont le vecteur unitaire $\mathbf{u}^*$ de **plus forte pente descendante**, le taux $D_{\mathbf{u}^*} f(\mathbf{x})$ et un vecteur tangent à la ligne de niveau ?

<!--en:db4a526f-->
2. **Piège du calcul matriciel :** pour la matrice non symétrique $\mathbf{A} = [[1, 2], [0, 1]]$ et $\mathbf{x} = [1, 1]^\top$, que vaut $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x})$ ? Pourquoi $2\mathbf{A}\mathbf{x}$ est-il faux ?

<!--en:f068524e-->
3. **Passage à l'échelle des réseaux profonds :** pour $d = 10^8$ paramètres, combien de passes avant les différences centrées exigent-elles par pas face à la rétropropagation ?

<!--en:557b98b6-->
**Réponses :**

<!--en:13e7aad7-->
1. $\|\nabla f\|_2 = 5 \implies \mathbf{u}^* = \mathbf{[-3/5,\, 4/5]^\top}$ avec un taux $-\|\nabla f\|_2 = \mathbf{-5}$. Vecteur tangent : $\mathbf{[4, 3]^\top}$ ($3(4) - 4(3) = 0$).

<!--en:c9c83500-->
2. $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x} = \mathbf{[4, 4]^\top}$ (comme $\mathbf{A} \neq \mathbf{A}^\top$, $2\mathbf{A}\mathbf{x} = [6, 2]^\top$ omet le terme transposé issu de la règle du produit).

<!--en:06c13fb1-->
3. Les différences centrées demandent **$2d = 2 \times 10^8$ passes avant** ; la rétropropagation n'exige que **1 passe avant + 1 passe arrière** ($\approx 2\text{--}3\times$ une passe avant).

<!--en:0ce49791-->
::: {.slide title="Résumé : objets différentiels, formes, géométrie et rôles en optimisation"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:4db68606-->
| Objet différentiel | Formule | Forme | Sens géométrique | Rôle en apprentissage profond |

<!--en:3d998d7e-->
| **Dérivée** $f'(x)$ | $\lim_{h \to 0} \frac{f(x+h)-f(x)}{h}$ | `()` | Pente de la tangente en $x$ | Approximation linéaire 1D $f(x+h) \approx f(x) + f'(x)h$ |

<!--en:66674809-->
| **Dérivée partielle** $\frac{\partial f}{\partial x_i}$ | Dérivée à $x_{j \neq i}$ fixés | `()` | Pente de la coupe selon l'axe $i$ | Sensibilité de la perte à un seul poids $w_i$ |

<!--en:4d8c76bd-->
| **Gradient** $\nabla_{\mathbf{x}} f(\mathbf{x})$ | $[\partial f/\partial x_1, \ldots, \partial f/\partial x_n]^\top$ | **`(n,)`** | Pointe vers l'amont $\perp$ lignes de niveau | Pas de descente $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla_{\mathbf{w}}\mathcal{L}$ |

<!--en:2d9a0cbf-->
| **Jacobienne** $\mathbf{J}_{\mathbf{f}}(\mathbf{x})$ | $(\mathbf{J}_{\mathbf{f}})_{ij} = \partial f_i / \partial x_j$ | **`(m, n)`** | Application linéaire locale $\mathbf{J}\mathbf{h}$ | Matrice de sensibilité d'une couche à l'autre |

<!--en:8b4f33b9-->
| **Règle de la chaîne (VJP)** | $\nabla_{\mathbf{x}} y = \mathbf{J}_{\mathbf{u}}(\mathbf{x})^\top \nabla_{\mathbf{u}} y$ | `(n,)` | Somme sur tous les chemins du graphe | Rétropropagation en mode inverse (§{sec_autograd}) |

<!--en:bde749dc-->
| **Différence finie** | $\frac{f(x+h)-f(x-h)}{2h}$ | $2d$ éval. | Pente de la sécante sur $[x-h, x+h]$ | Contrôle unitaire des gradients en `float64` |
