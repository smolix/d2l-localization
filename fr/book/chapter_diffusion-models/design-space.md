<!--en:846cfc4f-->
# Vraisemblance, pondération et espace de conception

<!--en:1251f191-->
Dans les sections précédentes, nous avons entraîné des modèles de diffusion et de flow matching par erreur quadratique non pondérée sur des cibles de bruit ou de vitesse, puis nous les avons évalués à travers leurs échantillons. Contrairement aux modèles antagonistes du :numref:`chap_gans`, les modèles de diffusion attribuent également des densités de probabilité aux points de données : :citet:`sohl2015deep` et :citet:`ho2020denoising` ont montré que la chaîne de Markov inverse définit un modèle à variables latentes dont la borne inférieure de l'évidence (ELBO) se décompose en une somme pondérée de régressions de prédiction du bruit à travers les niveaux de bruit, tandis que l'équation différentielle ordinaire (EDO) de flot de probabilité définit une log-vraisemblance exacte via la formule de changement de variables instantané :cite:`song2021score`.

<!--en:f1341191-->
En outre, :citet:`Kingma.Salimans.Poole.ea.2021` et :citet:`Kingma.Gao.2023` ont montré qu'une fois exprimé en fonction du rapport signal sur bruit logarithmique $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$, tout objectif standard de diffusion et de flow matching se ramène à la même intégrale de l'erreur de prédiction du bruit pondérée par une fonction $w(\lambda)$. Parallèlement à cette pondération de la perte, :citet:`Karras.Aittala.Aila.ea.2022` (EDM) ont identifié le préconditionnement d'entrée-sortie et la distribution des niveaux de bruit d'entraînement comme des axes de conception indépendants. Dans cette section, nous établissons l'ELBO discrète et continue, comparons les vraisemblances exactes par le flot et les bornes sur le mélange à trois modes, unifions les objectifs publiés par leurs pondérations implicites $w(\lambda)$ en log-SNR et menons une étude d'ablation contrôlée à un facteur sur Fashion-MNIST.

<!--en:f4fd67ad-->
## La borne de vraisemblance

<!--en:a0d2ecd0-->
Écrivons d'abord la chaîne de la :numref:`sec_diffusion-gaussian-paths` comme un modèle génératif et majorons sa log-vraisemblance négative ; la régression du bruit apparaîtra alors d'elle-même.

<!--en:d5fa52ba-->
### La chaîne comme modèle à variables latentes

<!--en:ed2f0518-->
L'étape $k$ de la chaîne directe contracte le point courant et ajoute du bruit, $\mathbf{x}_k = \sqrt{1 - \beta_k}\, \mathbf{x}_{k-1} + \sqrt{\beta_k}\, \boldsymbol\epsilon_k$, et les étapes se composent en un seul tirage gaussien, $\mathbf{x}_k = \alpha_k \mathbf{x}_0 + \sigma_k \boldsymbol\epsilon$ avec $\alpha_k^2 = \prod_{j \le k}(1 - \beta_j)$ et $\sigma_k^2 = 1 - \alpha_k^2$ : le chemin à préservation de la variance (VP) aux instants $t_k = k/T$. Nous notons $q$ les distributions de cette chaîne directe. Le modèle génératif la parcourt à rebours au moyen d'étapes gaussiennes apprises,

<!--en:6ea44d1c-->
avec $p(\mathbf{x}_T) = \mathcal{N}(\mathbf{0}, \mathbf{I})$, une moyenne $\boldsymbol\mu_{\boldsymbol\theta}$ calculée par un réseau et des variances fixées $\nu_k$ ($\sigma_k$ demeure l'échelle de bruit du chemin).

<!--en:dfe8309f-->
La densité de $\mathbf{x}_0$ est cette loi conjointe intégrée sur les variables latentes $\mathbf{x}_{1:T}$, une intégrale sur $T$ copies de l'espace des données que nous ne pouvons pas calculer. Toute distribution $q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)$ sur les variables latentes la transforme en espérance, $p_{\boldsymbol\theta}(\mathbf{x}_0) = \mathbb{E}_{q}\big[p_{\boldsymbol\theta}(\mathbf{x}_{0:T}) / q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big]$, et comme le logarithme est concave, le logarithme d'une moyenne est supérieur ou égal à la moyenne des logarithmes (inégalité de Jensen). Pour la log-vraisemblance négative, cela fournit une borne supérieure,

<!--en:c5e598b9-->
Il s'agit de la *borne inférieure de l'évidence* (ELBO) de l'inférence variationnelle (:numref:`sec_mdl-latent-em-elbo`) affectée du signe opposé. Dans la plupart des modèles à variables latentes, $q$ doit être apprise pour s'approcher de la vraie distribution a posteriori ; ici, la chaîne directe la fournit et rien n'y est appris. L'écart dans l'inégalité vaut $D_{\textrm{KL}}\big(q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \,\|\, p_{\boldsymbol\theta}(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big)$, de sorte que la borne est exacte lorsque la chaîne inverse apprise, sachant $\mathbf{x}_0$, retrace fidèlement la chaîne directe. En moyenne sur les données, la borne est supérieure ou égale à l'entropie croisée $\mathbb{E}_{p}[-\log p_{\boldsymbol\theta}(\mathbf{x}_0)] = H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$, si bien qu'un modèle qui omet un mode est pénalisé sur chacun des points de ce mode.

<!--en:db15ae47-->
Pour comparer les deux chaînes, nous substituons leurs factorisations, le produit ci-dessus pour $p_{\boldsymbol\theta}$ et $q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) = \prod_k q(\mathbf{x}_k \mid \mathbf{x}_{k-1})$, ce qui scinde la borne en un terme par étape :

<!--en:3e30ae1d-->
Le $k$-ième terme ne peut pas encore se lire comme une divergence, car l'étape apprise va de $\mathbf{x}_k$ vers $\mathbf{x}_{k-1}$ tandis que l'étape directe va dans l'autre sens. La formule de Bayes inverse l'étape directe. Par la propriété de Markov, celle-ci ne change pas lorsque nous conditionnons également par rapport à $\mathbf{x}_0$, d'où

<!--en:9e32b743-->
Après substitution pour $k \ge 2$, les rapports de marginales se télescopent, $\prod_{k=2}^{T} q(\mathbf{x}_{k-1} \mid \mathbf{x}_0) / q(\mathbf{x}_k \mid \mathbf{x}_0) = q(\mathbf{x}_1 \mid \mathbf{x}_0) / q(\mathbf{x}_T \mid \mathbf{x}_0)$, et le numérateur simplifie l'étape directe restante en $k = 1$. Chaque logarithme restant est, en espérance, une divergence :

<!--en:f21b9390-->
Le *terme a priori* $L_T$ vérifie que la chaîne aboutit à la gaussienne dont part l'échantillonneur, les *termes de débruitage* $L_{k-1}$ comparent chaque étape apprise à la *distribution a posteriori du processus direct*, l'inversion de l'étape $k$ pour un point non bruité connu, et le *terme de reconstruction* $L_0$ évalue la dernière étape. Le conditionnement par rapport à $\mathbf{x}_0$ rend cette distribution a posteriori du processus direct calculable : produit de deux gaussiennes en $\mathbf{x}_{k-1}$, à savoir l'étape directe et $q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)$, elle est gaussienne (l'exercice :exref:`ex_design-space-forward-posterior` effectue la mise sous forme canonique),

<!--en:8a58f511-->
La moyenne est une moyenne pondérée des positions où le point non bruité et le point bruité placent $\mathbf{x}_{k-1}$, et la variance est inférieure à celle de l'étape directe $\beta_k$ : connaître les deux extrémités resserre le point intermédiaire.

<!--en:c88c9d42-->
Le terme a priori et les termes de débruitage comparent des gaussiennes, de sorte qu'une seule formule suffit à les évaluer. Pour des gaussiennes isotropes en dimension $d$,

<!--en:22acdd36-->
cas particulier de la formule de la :numref:`subsec_gan_fit`. La première partie pénalise une variance erronée, la seconde une moyenne erronée, mesurée en unités de la seconde variance.

<!--en:583b8091-->
Quelle est l'ampleur de chaque terme ? Le plus petit cas peut se traiter à la main. Prenons une seule coordonnée, des données tirées de $\mathcal{N}(0, 1)$, une chaîne de $T = 2$ étapes avec $\beta_1 = \beta_2 = \tfrac12$, de sorte que $\alpha_1^2 = \tfrac12$ et $\alpha_2^2 = \tfrac14$, ainsi que les meilleures moyennes apprises possibles. Le terme a priori compare l'extrémité de la chaîne $\mathcal{N}(\alpha_2 x_0, \tfrac34)$ à $\mathcal{N}(0, 1)$ et vaut $x_0^2/8 + 0.019$, soit $0.144$ en moyenne : deux grandes étapes laissent subsister une part importante de $x_0$. La distribution a posteriori directe de la seconde étape a pour moyenne $\tfrac{\sqrt 2}{3}(x_0 + x_2)$ et pour variance $\tilde\beta_2 = \tfrac13$, et la meilleure étape apprise remplace $x_0$ dans cette moyenne par sa meilleure estimation à partir de $x_2$, qui demeure incertaine à hauteur d'une variance de $\tfrac34$. Avec $\nu_k = \beta_k$, la variance propre de l'étape directe, l'espérance de la borne vaut

<!--en:38306be6-->
soit la véritable log-vraisemblance négative de $\mathcal{N}(0, 1)$ : pour des données gaussiennes et ces variances, deux étapes suffisent déjà à rendre la borne exacte. Le terme de reconstruction est le plus simple à vérifier. Sachant $x_1$, le point non bruité reste incertain avec une variance de $\tfrac12$, qui n'est autre que $\nu_1$, d'où $L_0 = \tfrac12 \log(2\pi \cdot \tfrac12) + \tfrac12 = 1.072$. Avec $\nu_2 = \tilde\beta_2$ à la place, $L_1$ monte à $0.25$ et la borne à $1.466$. La raison mérite d'être retenue. La distribution a posteriori directe connaît $x_0$, de sorte que sa variance est faible ; l'étape apprise à partir de $x_2$ ne le connaît pas, et sa variance doit inclure cette incertitude supplémentaire. Pour $T = 1000$, le terme a priori est presque nul, chaque étape est petite et les termes de débruitage portent le signal d'entraînement.

<!--en:a64206d7-->
### De la borne à la régression pondérée

<!--en:6fe9c849-->
Chaque terme de débruitage compare deux gaussiennes dont les variances ne dépendent pas du réseau ; d'après l':eqref:`eq_diffusion-gauss-kl`, seule la distance entre les moyennes fait donc intervenir $\boldsymbol\theta$ :

<!--en:f9421773-->
où la constante s'annule pour $\nu_k = \tilde\beta_k$ : chaque étape demande au réseau la moyenne de la distribution a posteriori du processus direct.

<!--en:87610964-->
Le réseau n'a pas besoin de produire directement cette moyenne. En substituant $\mathbf{x}_0 = (\mathbf{x}_k - \sigma_k \boldsymbol\epsilon)/\alpha_k$ dans l':eqref:`eq_diffusion-posterior` et en utilisant $\sigma_k^2 = \beta_k + (1 - \beta_k)\sigma_{k-1}^2$, les coefficients de $\mathbf{x}_k$ se regroupent en $1/\sqrt{1 - \beta_k}$ et la moyenne devient

<!--en:09f5e99e-->
Tout ici sauf $\boldsymbol\epsilon$ est connu d'un réseau qui reçoit $\mathbf{x}_k$ et $k$ ; nous lui faisons donc prédire le bruit et formons sa moyenne de la même manière,

<!--en:f6c18877-->
si bien que la différence des deux moyennes est un multiple de l'erreur sur le bruit :

<!--en:773c3093-->
Chaque terme de la borne est la régression du bruit de la :numref:`sec_diffusion-gaussian-paths` à un niveau donné, affectée d'un poids qui, pour $\nu_k = \tilde\beta_k$, vaut $\beta_k / (2(1 - \beta_k)\sigma_{k-1}^2)$. Au cours de l'étape $k$, le rapport signal sur bruit $\alpha_k^2/\sigma_k^2$ diminue d'un facteur $\sigma_k^2 / ((1 - \beta_k)\sigma_{k-1}^2) = 1 + \beta_k/((1 - \beta_k)\sigma_{k-1}^2)$, de sorte qu'en posant $\lambda_k = \log(\alpha_k^2/\sigma_k^2)$, le poids s'écrit

<!--en:72a3a39d-->
La borne pondère chaque étape selon la baisse de log-SNR qu'elle induit. La cellule affiche les deux poids le long de notre chaîne VP ($T = 1000$), à côté de la moitié du pas de log-SNR.

<!--en:70dfbb6d-->
Là où les étapes sont petites, le poids pour $\nu_k = \tilde\beta_k$ est égal à la moitié du pas de log-SNR, et le poids pour $\nu_k = \beta_k$ ne s'en écarte qu'au tout début. Tous deux sont maximaux lors des premières étapes, là où le log-SNR chute le plus vite : le double des demi-pas affichés donne $0.78$ en $k = 2$ et $0.157$ en $k = 10$. Aucune grille à pas de temps égaux n'y échappe. Même un $\beta$ constant abaisse le log-SNR d'au moins $\log(k/(k-1))$ à l'étape $k$, soit $\log 2 \approx 0.69$ en $k = 2$ et $\log(10/9) \approx 0.105$ en $k = 10$ ; notre $\beta$ croît le long de la chaîne, et nos premières étapes chutent davantage encore. Passé les quelques premières dizaines d'étapes, les deux poids restent proches de $0.01$ ou en dessous. La perte simple de la :numref:`sec_diffusion-gaussian-paths`,

<!--en:886be93e-->
avec $k$ uniforme sur $\{1, \ldots, T\}$, fixe chaque poids à un et néglige ainsi les étapes les moins bruitées par rapport à la borne. :citet:`ho2020denoising` ont constaté qu'elle produit néanmoins de meilleurs échantillons. Ces étapes renferment les détails les plus fins d'une image (:numref:`subsec_diffusion-design-space-scales`), qu'une vraisemblance comptabilise intégralement mais qu'un observateur remarque à peine.

<!--en:e9ed5cb8-->
Lorsque les pas tendent vers zéro, la somme pondérée devient une intégrale sur le log-SNR,

<!--en:e2b46504-->
où $\mathbf{x}_\lambda$ désigne le point du chemin de log-SNR $\lambda$ :cite:`Kingma.Salimans.Poole.ea.2021`, depuis $\lambda_{\max}$ au plus faible niveau de bruit jusqu'à $\lambda_{\min}$ à l'extrémité du chemin. Autrement dit, la borne est l'erreur sur le bruit intégrée sur le log-SNR avec un poids égal à un, augmentée des deux termes aux extrémités. Le passage à la limite exige des pas petits en $\lambda$, ce qui fait défaut à la grille de la chaîne du côté des données : de la première étape à la deuxième, le log-SNR chute de plus de $\log 2$, quelle que soit la valeur de $T$. À cet endroit, la borne de la chaîne est lâche (exercice :exref:`ex_design-space-weights-of-the-bound`).

<!--en:12482cc8-->
### Une mesure numérique sur le mélange

<!--en:63ba440e-->
Deux grandeurs numériques mesurent la vraisemblance d'un réseau entraîné. La borne de l':eqref:`eq_diffusion-elbo-continuous` relève du processus inverse stochastique. L'EDO de flot de probabilité de la :numref:`sec_diffusion-integration` est une application déterministe du bruit vers les données, et sa densité découle d'un changement de variables. Pour le champ exact, les deux coïncident ; pour un réseau entraîné, ce n'est pas nécessairement le cas. Nous entraînons un prédicteur de bruit sur le chemin VP avec la recette du mélange de la :numref:`sec_diffusion-gaussian-paths` pendant $20{,}000$ pas.

<!--en:225f161a-->
Le long d'une trajectoire de $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$, la log-densité varie au taux $-\nabla \cdot \mathbf{u}_t$ : là où le flot écarte les points les uns des autres, la densité diminue. C'est le changement de variables instantané de la :numref:`sec_mdl-continuous-normalizing-flows`. En intégrant depuis un point de données à un instant petit $t_{\min}$ jusqu'à $t = 1$, où la densité est une gaussienne centrée réduite, on obtient

<!--en:d39b2bd2-->
`pf_nll` intègre conjointement le point et sa divergence accumulée sur 100 pas resserrés vers les données, là où le champ varie le plus vite. Elle utilise la méthode classique de Runge-Kutta d'ordre quatre (:numref:`sec_mdl-euler-runge-kutta`), apparentée à la méthode de Heun de la :numref:`sec_diffusion-samplers`, qui évalue le champ quatre fois par pas. La vitesse provient de la prédiction du bruit par les formules de conversion de la :numref:`sec_diffusion-gaussian-paths`. La divergence est la trace de la matrice jacobienne $2 \times 2$, soit une dérivée en mode direct par coordonnée ; en dimension $d$, cela représente $d$ dérivées par évaluation, raison pour laquelle une image requiert un estimateur moins coûteux (exercice :exref:`ex_design-space-hutchinson`). Nous partons de $t_{\min} = 0.001$, où le bruit vaut environ $1\%$ du signal, et prenons comme référence la prédiction exacte du bruit du mélange.

<!--en:3835c530-->
Nous tirons maintenant 20 000 points de test de `mix` et exécutons `pf_nll` sur les 4000 premiers à la fois avec le prédicteur de bruit exact `eps_exact` et avec le réseau entraîné `ema`, en comparant leurs log-vraisemblances négatives par flot de probabilité à la vraie valeur `-mix.log_prob(test)` :

<!--en:735e69e5-->
Le flot du champ exact reproduit la valeur réelle de 2,5 nats par point à environ quatre décimales près, ce qui valide l'intégrateur. La log-vraisemblance négative du réseau entraîné s'en approche à quelques millièmes de nat près, une différence appariée dont l'erreur type est d'environ un millième. Le réseau a appris la densité elle-même, et pas seulement à en tirer des échantillons.

<!--en:57f2db83-->
La borne a besoin de ses deux termes aux extrémités. Le terme a priori vaut environ $\tfrac12 \alpha_1^2 \|\mathbf{x}_0\|^2 \approx 2 \cdot 10^{-4}$ nats. La dernière étape produit une gaussienne centrée en $\hat{\mathbf{x}}_0$ de variance $e^{-\lambda_{\max}} = \sigma^2/\alpha^2$ correspondant au plus petit niveau de bruit, et puisque $\mathbf{x}_0 - \hat{\mathbf{x}}_0 = (\sigma/\alpha)(\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon)$,

<!--en:6354cc87-->
Nous pouvons prévoir la répartition avant que la cellule ne l'affiche. En deux dimensions, à un niveau de bruit de $0.01$, la première partie vaut environ $-7.3$ nats, soit la constante de normalisation logarithmique d'une gaussienne très étroite. La seconde vaut environ $1$, la moitié de l'erreur quadratique espérée d'un réseau incapable de distinguer un bruit aussi faible de la variation propre des données, d'où $L_0 \approx -6.3$. Si la borne totale avoisine 2,5 nats, l'intégrale seule doit valoir environ $2.5 + 6.3 \approx 8.8$ nats. Aucune des deux parties n'est une vraisemblance ; seule leur somme en majore une.

<!--en:647d8fe1-->
`bound` estime l'intégrale par Monte-Carlo, avec $\lambda$ uniforme et stratifié. Déterminer la borne à $0.01$ nat près demande quelques millions d'évaluations du réseau. La différence entre deux prédicteurs en exige beaucoup moins lorsque tous deux voient les mêmes points, niveaux et bruits, car l'essentiel de la variance de Monte-Carlo leur est alors commun et s'annule (:numref:`subsec_mdl-paired-comparisons`) ; `bound` évalue donc une liste de prédicteurs sur des tirages partagés.

<!--en:872fd08e-->
La cellule confirme la prédiction : une intégrale d'environ 8,75 nats et des termes aux extrémités d'environ $-6.3$. Pour le champ exact, l'écart entre la borne et la vraie log-vraisemblance négative, apparié point par point sur l'ensemble des 20 000 points de test, est nul à son erreur type de $0.015$ près ; avec le meilleur prédicteur possible, la borne continue ne présente donc aucun écart à cette précision. La borne du réseau se situe environ un demi-centième de nat au-dessus de celle du champ exact, une différence appariée résolue au demi-millième près. Les deux mesures concordent : sur le mélange, ce réseau s'approche à moins d'un demi-centième de nat du maximum de vraisemblance.

<!--en:54f9595e-->
### La perte simple face à la borne

<!--en:2d5f8698-->
Ce résultat ne répond pas encore à la question initiale. Avec une capacité abondante, toute pondération couvrant l'ensemble des niveaux possède le même minimiseur, à savoir la prédiction exacte du bruit, de sorte que n'importe laquelle s'approcherait autant de l'optimum. La pondération ne peut importer que lorsque le réseau est trop petit pour être exact partout ; elle décide alors de l'endroit où se loge l'erreur. Nous entraînons donc des prédicteurs de bruit selon deux pondérations, la perte simple et celle propre à la borne ($\lambda$ uniforme, que `bound_loss` tire via `time_at`), à pleine largeur ainsi qu'avec 32 unités cachées, à partir de deux graines aléatoires chacune. Chacun des huit modèles reçoit 10 000 pas, la moitié du budget du modèle précédent, afin que l'expérience reste abordable. Avant de lire le résultat, nous pouvons l'anticiper. À pleine largeur, les deux pondérations devraient quasiment coïncider. À 32 unités, le modèle pondéré par la borne devrait obtenir la borne la plus basse, puisque c'est précisément ce sur quoi il est entraîné. La perte simple consacre bien moins de tirages aux points presque propres et davantage aux niveaux bruités, que traversent tout échantillon et toute trajectoire du flot, si bien qu'elle peut l'emporter sur ces critères.

<!--en:fcf88413-->
Chaque modèle est évalué de trois manières : par la borne et par la vraisemblance du flot, chacune mesurée comme différence appariée par rapport au champ exact sur les points de test, ainsi que par ses échantillons, tirés par la chaîne ancestrale à partir d'un bruit partagé et évalués sous la vraie densité. Pour les échantillons, nous indiquons leur log-vraisemblance négative moyenne sous la vraie densité et la fraction de points aberrants, situés à plus de trois écarts-types de chaque mode ; les données elles-mêmes obtiennent environ 2,47 nats et 1 %.

<!--en:928b5178-->
À pleine largeur, la pondération importe peu. Les quatre modèles se tiennent à moins de deux centièmes de nat du champ exact selon les deux mesures, et leurs échantillons sont indiscernables, avec des fractions de points aberrants proches de celle des données. Chaque pondération prend toutefois déjà l'avantage sur sa propre mesure, d'un à cinq millièmes de nat sur la borne et d'un demi-centième à un centième sur le flot. À 32 unités, l'écart se creuse et gagne les échantillons. Le modèle pondéré par la borne obtient la borne la plus basse, d'un à deux centièmes de nat. La perte simple, qui n'est pourtant une borne sur aucune vraisemblance, offre néanmoins une meilleure vraisemblance par le flot, avec une log-vraisemblance négative inférieure d'un à deux centièmes, ainsi que de meilleurs échantillons : une log-vraisemblance négative des échantillons plus basse de deux à six centièmes et moins de points aberrants, environ 1,5 à 1,8 % contre 2,0 à 2,3 %. Sur ce mélange, l'entraînement sur la borne n'a pas conféré au petit réseau sa meilleure vraisemblance. L'explication probable est celle que nous avions anticipée, à savoir la répartition des tirages : un $\lambda$ uniforme sur $[-10.05, 9.12]$ place environ $7/19$, soit plus d'un tiers, des tirages de la borne au-dessus de $\lambda = 2$, là où le point est presque non bruité, tandis qu'un $t$ uniforme sur notre chemin VP n'y consacre qu'environ un dixième.

<!--en:b7e9512b-->
La réponse à la question initiale est donc négative, avec une nuance. La perte simple n'est pas la borne de vraisemblance, mais l'intégrande de cette borne sous un autre poids. Avec une capacité abondante, le poids déplace l'une ou l'autre vraisemblance d'un centième de nat tout au plus ; à faible capacité, il arbitre entre une meilleure borne d'un côté, et une meilleure vraisemblance par le flot accompagnée de meilleurs échantillons de l'autre.

<!--en:b77ff78d-->
## Les objectifs vus comme des pondérations

<!--en:9e8895f3-->
La borne pondère également chaque unité de log-SNR, la perte simple chaque étape de la chaîne, et le flow matching effectue une régression de vitesse sur un autre chemin. Exprimés dans une variable commune, il s'agit d'un seul et même objectif muni de trois pondérations.

<!--en:16a96aed-->
### La forme en log-SNR

<!--en:bb35f8a3-->
Chacune de nos fonctions de perte tire un instant $t$, forme $\mathbf{x}_t$ et calcule l'erreur quadratique sur une cible. À $\mathbf{x}_t$ fixé, toute cible est une fonction affine de la prédiction du bruit, avec une pente scalaire qui ne dépend que de $t$, de sorte que chaque erreur quadratique s'écrit $c(t)\, \|\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon\|^2$ pour un facteur $c(t)$ fixé par la cible et le chemin. Le changement de variable de $t$ vers $\lambda$ conduit à la forme établie par :citet:`Kingma.Gao.2023`,

<!--en:73d84973-->
où $p(t)$ est la densité des instants d'entraînement. Une perte est ainsi entièrement décrite par une seule fonction : l'importance qu'elle accorde à l'erreur sur le bruit à chaque niveau de log-SNR. La borne de l':eqref:`eq_diffusion-elbo-continuous` correspond à la pondération $w \equiv 1$.

<!--en:448409c4-->
L'espérance sous l'intégrale ne dépend pas du chemin : au même $\lambda$, deux chemins portent le même point bruité à un facteur d'échelle près (:numref:`sec_diffusion-gaussian-paths`), si bien que le réseau fait face au même problème de prédiction. Un calendrier de bruit n'intervient donc dans $\mathcal{L}_w$ qu'à travers la pondération et les bornes $\lambda_{\min}$ et $\lambda_{\max}$ ; pour la borne de vraisemblance, des calendriers partageant les mêmes extrémités donnent la même perte :cite:`Kingma.Salimans.Poole.ea.2021`.

<!--en:ada8b379-->
Comme plus petit exemple explicite, prenons la perte sur le bruit avec $t$ uniforme sur le chemin linéaire, soit $c = p = 1$. On y a $\sigma_t/\alpha_t = t/(1 - t) = e^{-\lambda/2}$, d'où $t = 1/(1 + e^{\lambda/2})$ et $|dt/d\lambda| = \tfrac18 \operatorname{sech}^2(\lambda/4)$. La pondération $w(\lambda) = \tfrac14 \operatorname{sech}^2(\lambda/4)$ forme une bosse centrée en $\lambda = 0$, là où signal et bruit sont d'égale intensité, qui décroît comme $e^{-|\lambda|/2}$ des deux côtés.

<!--en:d1c27fb2-->
### Pondérations des objectifs publiés

<!--en:fc11ddbc-->
Les autres objectifs requièrent deux conversions. Sur le chemin VP, la cible $\mathbf{v}$ introduite par :citet:`Salimans.Ho.2022` vérifie $\hat{\mathbf{v}} - \mathbf{v} = (\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon)/\alpha_t$, d'où $c = 1/\alpha_t^2 = 1 + e^{-\lambda}$. La vitesse sur le chemin linéaire vérifie la même relation, avec alors $1/\alpha_t = 1 + e^{-\lambda/2}$. Pour un $t$ uniforme, on obtient les pondérations suivantes, chacune à un facteur constant près (l'exercice :exref:`ex_design-space-implied-weighting` les établit). La ligne EDM, qui tire ses propres niveaux, utilise l'échelle des données $\sigma_{\mathrm{data}}$, définie avec EDM plus loin.

<!--en:da256756-->
| objectif | chemin et niveaux de bruit | $w(\lambda)$ |

<!--en:c3891fb2-->
| borne (ELBO) | tout chemin | $1$ |

<!--en:b4980c9a-->
| bruit, DDPM | VP, $\beta$ linéaire, $t$ uniforme | $\lvert dt/d\lambda\rvert$ |

<!--en:578f4130-->
| bruit | linéaire, $t$ uniforme | $\operatorname{sech}^2(\lambda/4)$, une bosse en $\lambda = 0$ |

<!--en:710fa150-->
| bruit | cosinus, $t$ uniforme | $\operatorname{sech}(\lambda/2)$ |

<!--en:6028811a-->
| $\mathbf{v}$ | cosinus, $t$ uniforme | $e^{-\lambda/2}$ |

<!--en:878d5ddc-->
| vitesse (flow matching) | linéaire, $t$ uniforme | $e^{-\lambda/2}$ |

<!--en:8974faf6-->
| EDM | $\log(\sigma_t/\alpha_t) \sim \mathcal{N}(-1.2, 1.2^2)$ | $\mathcal{N}(\lambda; 2.4, 2.4^2)\,(e^{-\lambda} + \sigma_{\mathrm{data}}^2)$ |

<!--en:fec6f9e5-->
Un calcul algébrique de ce genre comporte aisément une erreur de facteur ; faisons donc vérifier par l'ordinateur deux lignes du tableau ainsi que le pic de la pondération DDPM. `weighting` calcule $w(\lambda)$ pour $t$ uniforme sans la moindre algèbre : le facteur $c(t)$ est le carré de la pente d'une cible par rapport au bruit prédit, fournie par `x0_eps` et `target` à $\mathbf{x}_t$ fixé, et $d\lambda/dt$ s'obtient par dérivation automatique en mode direct, comme dans `rates`.

<!--en:6469e729-->
La pondération de la vitesse coïncide avec $e^{-\lambda/2}$ sur toutes les décimales affichées, et la pondération de $\mathbf{v}$ suit la même courbe multipliée par $0.64$ de $\lambda = -8$ à $4$. La constante, égale à $0.642$ du côté bruité, vaut $2 \cdot 1.008/\pi$. Notre chemin cosinus est celui proposé par :citet:`Nichol.Dhariwal.2021`, $\alpha_t \propto \cos\big(\tfrac{\pi}{2}(t + 0.008)/1.008\big)$, muni d'un léger décalage de $0.008$ et remis à l'échelle pour démarrer à un, de sorte que son angle progresse légèrement moins vite que celui de $\cos\frac{\pi t}{2}$. Ce décalage n'importe que là où le point est presque propre, endroit où le rapport diminue pour atteindre $0.62$ en $\lambda = 6$ et $0.53$ en $\lambda = 8$. À une constante multiplicative et à cette extrémité peu bruitée près, la prédiction de $\mathbf{v}$ sur le chemin cosinus et le flow matching sur le chemin linéaire constituent donc le même objectif :cite:`Gao.Hoogeboom.Heek.ea.2024`. La perte sur le bruit le long du chemin VP culmine en $\lambda = -0.9$, légèrement du côté bruité du point d'équilibre entre signal et bruit. Les modèles de vitesse et de bruit de la :numref:`sec_diffusion-gaussian-paths` diffèrent par leur pondération, et non par ce qu'ils apprennent (:numref:`fig_diffusion-weightings`).

<!--en:dd2a113f-->
![Les objectifs de diffusion vus comme des pondérations de l'erreur sur le bruit en fonction du rapport signal sur bruit logarithmique $\lambda$. (a) $w(\lambda)$ en échelle logarithmique : la borne est plate, la perte sur le bruit le long du chemin VP à $\beta$ linéaire culmine près de $\lambda \approx -1$, la prédiction de $\mathbf{v}$ et le flow matching partagent la courbe $e^{-\lambda/2}$, et la pondération d'EDM (avec $\sigma_{\mathrm{data}} = 0.5$ comme dans l'article) forme une bosse. (b) Densité de $\lambda$ sous $t$ uniforme sur les trois chemins, ainsi que sous les instants logit-normaux proposés par :citet:`Esser.Kulal.Blattmann.ea.2024` sur le chemin linéaire.](../img/mdl-diffusion-weightings.svg)

<!--en:846b6517-->
Lesquelles de ces pondérations sont des bornes de vraisemblance ? Étonnamment, plus d'une. Une pondération égale à un en dessous d'un certain seuil $\mu$ et nulle au-dessus est la borne de l':eqref:`eq_diffusion-elbo-continuous` pour des données bruitées jusqu'au log-SNR $\mu$ : de telles données entament le chemin en $\mu$, de sorte que seuls les niveaux inférieurs à $\mu$ subsistent dans leur borne. Une pondération décroissante en $\lambda$ est un mélange à poids positifs de telles fonctions en escalier. Une telle perte $\mathcal{L}_w$ constitue par conséquent la borne pour des données augmentées d'un bruit gaussien de niveau aléatoire :cite:`Kingma.Gao.2023`. Pour $w = e^{-\lambda/2}$, la densité de mélange, $-w'(\mu) = \tfrac12 e^{-\mu/2}$, croît vers les faibles valeurs de log-SNR : la prédiction de $\mathbf{v}$ et le flow matching correspondent ainsi à un entraînement par vraisemblance sur des données bruitées à un niveau aléatoire, le plus souvent élevé. Ils entraînent la structure grossière qui survit à un bruit fort et n'accordent qu'un faible poids aux détails les plus fins, lesquels dominent pourtant la vraisemblance. La perte sur le bruit de DDPM et la pondération d'EDM présentent toutes deux un pic et ne constituent nullement des bornes de ce type.

<!--en:08a7608c-->
### La distribution temporelle comme échantillonnage préférentiel

<!--en:30949ba4-->
Les instants d'entraînement n'entrent dans l':eqref:`eq_diffusion-weighted-loss` qu'à travers le produit $w(\lambda) = 2c\, p\, |dt/d\lambda|$. En principe, la densité des instants d'entraînement et la pondération relèvent de deux choix distincts : pour $\lambda$ tiré selon toute densité $p(\lambda)$ couvrant le domaine,

<!--en:d596c229-->
selon l'identité d'échantillonnage préférentiel (importance sampling) de la :numref:`sec_mdl-bayes-importance`, de sorte que $p(\lambda)$ ne modifie que la variance de l'estimateur. Ce choix n'en demeure pas moins important. Un $t$ uniforme sur le chemin VP à $\beta$ linéaire consacre près de la moitié de ses tirages en dessous de $\lambda = -3$ (panneau (b) de la :numref:`fig_diffusion-weightings`), là où l'intégrande de la borne est faible : $\mathbf{x}_t$ s'y confond presque avec le bruit lui-même, qu'il est dès lors facile de prédire. :citet:`Nichol.Dhariwal.2021` ont adopté le chemin cosinus pour cette raison. Afin d'estimer la borne elle-même, ils en ont également tiré les étapes par échantillonnage préférentiel (exercice :exref:`ex_design-space-weights-of-the-bound`).

<!--en:f4a1e89d-->
En pratique, personne ne divise par $p(\lambda)$, si bien qu'une distribution temporelle est une pondération déguisée. Un choix courant est la loi *logit-normale* introduite par :citet:`Esser.Kulal.Blattmann.ea.2024`, $t = 1/(1 + e^{-(m + s n)})$ avec $n \sim \mathcal{N}(0, 1)$ : le centre $m$ déplace les instants le long du chemin, l'étalement $s$ règle leur concentration, et $m = 0$ les regroupe autour de $t = \tfrac12$. Utilisée sans division en $m = 0$, elle multiplie la pondération de la perte par une bosse centrée au milieu du chemin.

<!--en:d6330026-->
## L'espace de conception

<!--en:a22fd4be-->
Un article sur la diffusion fixe un chemin, une cible, une pondération, les niveaux d'entraînement, un réseau et un échantillonneur. :citet:`Karras.Aittala.Aila.ea.2022` ont dissocié ces choix et montré que la plupart d'entre eux peuvent être effectués indépendamment, ce qui nous permet de les comparer un par un.

<!--en:4347bbe1-->
L'un de ces choix, la cible, semble avoir disparu dans la sous-section précédente, où chaque cible s'est muée en une pondération de la même erreur sur le bruit. Le point de vue de la pondération indique quelle fonction minimise une perte donnée. Il ne dit rien de la difficulté qu'éprouve un réseau fini à représenter cette fonction, ni de l'amplification de l'erreur lorsqu'une sortie est convertie en une autre. Deux pertes partageant la même pondération peuvent dès lors entraîner des réseaux différents (la dernière question de l'exercice :exref:`ex_design-space-implied-weighting` examine cet écart), et ce que l'on demande au réseau de prédire garde toute son importance.

<!--en:9e162eeb-->
### Le tableau d'EDM

<!--en:0417e37d-->
Dans les colonnes définies par Karras et al., qui nomment leur propre méthode EDM, trois modèles du :numref:`tab_diffusion_models` ainsi qu'EDM lui-même se résument comme suit :

<!--en:6f21075b-->
| méthode | entraînement : chemin, niveaux, pondération | sortie du réseau | échantillonneur |

<!--en:fae3b5a9-->
| DDPM | VP, $\beta$ linéaire, $t$ uniforme, perte simple | bruit | chaîne ancestrale, 1000 étapes |

<!--en:94398cef-->
| NCSN | $\mathbf{x}_0 + \sigma\boldsymbol\epsilon$, échelle géométrique de $\sigma$, poids $\sigma^2$ | score | dynamique de Langevin avec recuit |

<!--en:f2a6dd45-->
| flow matching | linéaire, $t$ uniforme | vitesse | Euler ou solveur d'EDO adaptatif |

<!--en:f6561eeb-->
| EDM | $\log \bar\sigma \sim \mathcal{N}(-1.2, 1.2^2)$, poids $1/c_{\mathrm{out}}^2$ | image propre préconditionnée | Heun sur la grille $\rho = 7$ |

<!--en:b9134297-->
NCSN :cite:`song2019generative` (:numref:`sec_mdl-score-based-generative-modeling`) ne remet jamais les données à l'échelle ($\alpha = 1$), selon le point de vue *à explosion de la variance*. EDM opère dans ces coordonnées sur n'importe quel chemin, $\bar{\mathbf{x}} = \mathbf{x}/\alpha$ avec le niveau de bruit $\bar\sigma = \sigma/\alpha$, tout comme le fait `ode_sample`.

<!--en:6837bc90-->
La nouvelle colonne introduite par EDM est cette paramétrisation : ce que produit le réseau, et la manière dont son entrée et sa sortie sont mises à l'échelle. Deux considérations la gouvernent. La première tient à l'échelle. Le réseau $F$ partage ses poids à travers tous les niveaux de bruit ; il doit donc recevoir des entrées et produire des sorties de variance unitaire à chaque niveau. Pour des données centrées d'écart-type $\sigma_{\mathrm{data}}$, le modèle de débruitage s'écrit

<!--en:18a3f227-->
et s'entraîne sur $\|D - \mathbf{x}_0\|^2$ avec le poids $1/c_{\mathrm{out}}^2$, ce qui confère également à $F$ une cible de variance unitaire (l'exercice :exref:`ex_design-space-edm-preconditioning` établit les coefficients). À faible bruit, le modèle de débruitage transmet directement son entrée ($c_{\mathrm{skip}} \to 1$, $c_{\mathrm{out}} \to 0$) et $F$ se contente de la corriger ; à fort bruit, la sortie est l'estimation de $F$ mise à l'échelle des données ($c_{\mathrm{skip}} \to 0$, $c_{\mathrm{out}} \to \sigma_{\mathrm{data}}$). Pour des données non centrées, le calcul reste valable en remplaçant $\sigma_{\mathrm{data}}$ par la moyenne quadratique, puisque chaque variance y devient alors un moment d'ordre deux autour de zéro. Karras et al. emploient $\sigma_{\mathrm{data}} = 0.5$ pour leurs images naturelles ; nous mesurons cette valeur sur nos propres données ci-dessous.

<!--en:57e688b3-->
L'argument d'échelle éclaire aussi le défaut d'un prédicteur de bruit brut. Celui-ci convertit sa sortie en image non bruitée en divisant par le coefficient de signal, $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ ; or, sur le chemin VP, $\alpha_1 \approx 0.007$, si bien qu'au voisinage du bruit pur la division amplifie l'erreur sur le bruit d'un facteur d'environ 150. La perte sur le bruit, presque satisfaite dans ce régime en recopiant simplement l'entrée, n'a aucune raison d'abaisser son erreur sous la fraction de un sur 150 qu'exige cette division. EDM ne divise jamais par un petit nombre.

<!--en:7e510ca4-->
La seconde considération porte sur ce qu'un réseau fini est capable de représenter. Une image réside au voisinage d'un ensemble de dimension bien inférieure à son nombre de pixels, tandis que le bruit remplit toutes les dimensions. À fort bruit, lorsque le réseau doit produire une image entière à partir d'un signal infime, l'image propre constitue la sortie la plus simple à représenter : on a alors $c_{\mathrm{skip}} \to 0$ et $F$ prédit une image propre mise à l'échelle ; à faible bruit, $F$ prédit un multiple du bruit, soit une légère correction apportée à son entrée. :citet:`Li.He.2026` poussent cet argument à sa limite : des transformeurs opérant sur de grands patchs de pixels échouent à prédire le bruit ou la vitesse, mais parviennent à prédire l'image propre.

<!--en:95b3ab72-->
`EDM` enveloppe un réseau $F(\mathbf{x}, t)$ dans ce préconditionnement exprimé dans les coordonnées d'un chemin ($c_{\mathrm{in}} \bar{\mathbf{x}} = \mathbf{x}/n$ avec $n^2 = \sigma^2 + \alpha^2 \sigma_{\mathrm{data}}^2$, quantité finie même en $\alpha = 0$) et prédit l'image propre ; `edm_loss` tire les niveaux log-normaux et applique le poids. Karras et al. fournissent également au réseau le niveau de bruit sous la forme $\tfrac14 \log \bar\sigma$. Notre classe `EDM` transmet l'instant $t$ du chemin, à l'instar de tous les autres modèles de ce chapitre, afin que les comparaisons ci-dessous ne modifient que la sortie.

<!--en:57930892-->
### Niveaux de bruit et échelles spatiales de l'image

<!--en:ca5a8afc-->
Qu'efface un niveau de bruit donné dans une image ? Sous une transformée de Fourier bidimensionnelle orthonormée, un bruit blanc d'écart-type $\sigma$ présente une puissance $\sigma^2$ à chaque fréquence, tandis que les images concentrent leur puissance dans les basses fréquences ; une fréquence est masquée dès que la puissance du bruit dépasse celle de l'image. La cellule trace la puissance des images de test, moyennée sur des anneaux de rayon $r$ cycles par image, face à trois niveaux de bruit.

<!--en:c802195a-->
La puissance de l'image chute de trois ordres de grandeur entre un et quatorze cycles par image. Un bruit d'écart-type $\sigma = 0.1$ demeure partout en dessous, $\sigma = 0.3$ masque les anneaux à partir d'environ 9 cycles par image, et $\sigma = 1$ à partir d'environ 4. L'ajout de bruit agit ainsi comme un filtre passe-bas dont la fréquence de coupure s'abaisse à mesure que $\sigma$ croît, et l'échantillonnage progresse du grossier vers le fin : les étapes à fort bruit fixent la silhouette d'un vêtement, les dernières étapes sa texture :cite:`Dieleman.2024`.

<!--en:6a735f81-->
Ce même point de vue explique pourquoi un calendrier de bruit dépend de la résolution. En $56 \times 56$ avec le même bruit par pixel, moyenner chaque bloc $2 \times 2$ restitue l'image $28 \times 28$ tandis que la moyenne des quatre valeurs de bruit ramène la variance à $\sigma^2/4$ : pour la structure grossière, le rapport signal sur bruit a quadruplé, si bien qu'un calendrier réglé à une résolution donnée devient trop facile à une résolution supérieure. :citet:`Hoogeboom.Heek.Salimans.2023` abaissent $\lambda_t$ du logarithme du rapport des nombres de pixels (exercice :exref:`ex_design-space-resolution-schedule`, :numref:`fig_diffusion-schedules`).

<!--en:d362d8b2-->
![Calendriers de bruit sur l'horloge du log-SNR : $\lambda_t$ en fonction de $t$ pour les chemins VP à $\beta$ linéaire, cosinus et linéaire, ainsi que le chemin cosinus décalé pour un côté multiplié par quatre ($\lambda_t - \log 16$). Le chemin VP s'arrête à $\lambda \approx -10$, les autres à $-\infty$. La bande indique le log-SNR auquel le bruit masque l'image au-delà de 6 cycles par image sur Fashion-MNIST.](../img/mdl-diffusion-schedules.svg)

<!--en:34ace9e9-->
Le moyennage par blocs amplifie également tout signal résiduel laissé à la fin d'un calendrier. Notre chemin VP s'achève à $\lambda \approx -10$, où la moyenne des 784 pixels présente un rapport signal sur bruit d'au plus $784\, e^{-10} \approx 0.04$, bien trop faible pour être exploité. Le calendrier de Stable Diffusion s'arrêtait à un log-SNR d'environ $-5$ sur des représentations latentes de $64 \times 64$ valeurs par canal, où la moyenne d'un canal atteint $4096\, e^{-5} \approx 28$. Le modèle apprenait à s'appuyer sur cette luminosité résiduelle et, comme son échantillonneur démarrait d'un bruit de moyenne nulle, il ne parvenait pas à générer d'images très claires ni très sombres :cite:`Lin.Liu.Li.ea.2024`.

<!--en:54be2b45-->
### Comparaisons à un facteur

<!--en:7bc87fae-->
Nous pouvons à présent tester ces choix sur des images, un facteur à la fois. La référence est la recette de la :numref:`sec_diffusion-images`, la vitesse sur le chemin linéaire avec $t$ uniforme, et chaque ligne suivante modifie un seul élément :

<!--en:5021597c-->
| ligne | modification par rapport à la référence |

<!--en:3f5d6a23-->
| `t logit-normal` | instants logit-normaux avec $m = 0$, $s = 1$, le choix proposé par :citet:`Esser.Kulal.Blattmann.ea.2024` |

<!--en:b7266e7d-->
| `t logit-normal, m = -0.5` | même loi, centrée en $t \approx 0.38$, plus près des données |

<!--en:84eb6986-->
| `cosine path, v` | $\mathbf{v}$ sur le chemin cosinus, soit le même objectif que la référence d'après le tableau des pondérations |

<!--en:4d3eb97f-->
| `t at EDM's levels` | niveaux de bruit log-normaux d'EDM, servant de témoin pour la ligne suivante |

<!--en:2f9bbdbc-->
| `EDM, clean image` | image propre préconditionnée d'EDM, avec ses niveaux et sa pondération |

<!--en:e48d361a-->
Chaque modèle est un `d2l.UNet` non conditionnel à 64 canaux, entraîné pendant 5000 mises à jour, soit un tiers du budget de la :numref:`sec_diffusion-images`, à partir de deux graines aléatoires ; la référence, le témoin et EDM, dont la comparaison est la plus délicate à interpréter, en reçoivent quatre. Tous sont échantillonnés à partir des mêmes 5000 images de bruit par la méthode de Heun et évalués au moyen de la distance de Fréchet (FD) face à 5000 images de test. L'échantillonneur soulève une question d'équité. L'article original d'EDM échantillonne sur sa grille $\rho = 7$, mais pour un modèle entraîné avec des instants uniformes, la :numref:`sec_diffusion-samplers` a constaté que cette grille ne surpassait pas la grille linéaire à ce budget. Elle pourrait néanmoins convenir à un modèle entraîné aux niveaux d'EDM, ce que la ligne témoin nous permet de vérifier. Une comparaison sur une seule grille risquant ainsi de favoriser une recette, chaque modèle est échantillonné sur les deux : la grille d'EDM (49 évaluations) et la grille linéaire (48). La cellule mesure d'abord les pixels, afin de déterminer $\sigma_{\mathrm{data}}$ pour EDM, ainsi que le plancher de la :numref:`subsec_diffusion-fd-reference`, la FD entre deux ensembles d'images réelles.

<!--en:ad2a398a-->
Fashion-MNIST est majoritairement composé d'un fond noir : les pixels ont une moyenne de $-0.43$ et une moyenne quadratique de $0.83$, bien au-dessus de la valeur $0.5$ de l'article, et la cellule transmet cette valeur mesurée à `EDM`. Deux ensembles de 5000 images réelles obtiennent l'un par rapport à l'autre un score légèrement inférieur à $0.2$.

<!--en:558a9e89-->
`logit_normal_loss` reprend `regression_loss` en remplaçant les instants uniformes par des instants logit-normaux. Sur le chemin linéaire, $\bar\sigma = t/(1 - t)$, d'où $\log \bar\sigma = m + s n$ : avec $m = -1.2$ et $s = 1.2$, le modèle de vitesse s'entraîne aux niveaux log-normaux d'EDM, et la ligne correspondante ne diffère d'EDM que par la paramétrisation et la pondération. C'est également une loi logit-normale centrée encore plus près des données que la ligne $m = -0.5$, autour de $t \approx 0.23$.

<!--en:000ebe4f-->
La boucle entraîne chaque recette, échantillonne chaque modèle sur les deux grilles à partir du même bruit et affiche, pour chaque ligne et chaque grille, la FD moyenne sur les graines suivie de la FD de chaque graine entre parenthèses. Nous pouvons anticiper un résultat avant l'exécution : la perte en $\mathbf{v}$ sur le chemin cosinus étant l'objectif de référence exprimé dans d'autres coordonnées, elle ne devrait pas faire moins bien.

<!--en:ec06881c-->
À 5000 mises à jour (un quart du budget de 20 000 pas que nous utiliserons pour la diffusion latente dans la :numref:`sec_diffusion-latent`), ce tableau mesure la qualité des échantillons tôt dans l'entraînement sur plusieurs graines et deux grilles d'échantillonnage :

<!--en:f77f3b0c-->
1. **Sensibilité à la grille d'échantillonnage :** chaque modèle de vitesse entraîné sur le chemin linéaire (y compris le témoin entraîné aux niveaux de bruit d'EDM) obtient une FD inférieure de $0.3$ à $1.3$ sur la grille linéaire par rapport à la grille d'EDM, tandis que le modèle EDM préconditionné est insensible au choix de la grille. S'entraîner aux niveaux d'EDM ne suffit pas, à lui seul, à rendre sa grille préférable.

<!--en:3b9a57ca-->
2. **Distribution des niveaux de bruit d'entraînement :** centrer les instants d'entraînement logit-normaux en $m = 0$ ($t = 0.5$) dégrade la FD de $1.1$ à $1.3$ sur la grille d'EDM ($0.5$ à $0.75$ sur la grille linéaire) par rapport à un $t$ uniforme. Décaler le centre de la loi logit-normale vers les données ($m = -0.5$, $t \approx 0.38$) ou utiliser les niveaux d'EDM ($m = -1.2$, $t \approx 0.23$) élimine ce déficit.

<!--en:d393d409-->
3. **Cible et préconditionnement :** sur la grille linéaire, la recette de vitesse de référence, la prédiction de $\mathbf{v}$ sur le chemin cosinus et EDM atteignent des intervalles de FD qui se chevauchent d'une graine à l'autre.

<!--en:720c53b4-->
Voici les échantillons de la première graine sur la grille d'EDM, à raison d'une ligne par recette dans l'ordre du tableau, générés à partir des dix mêmes images de bruit :

<!--en:3dfb4f58-->
Dans la plupart des colonnes, les six recettes dessinent le même vêtement à partir du même bruit et ne diffèrent que par les détails ; ce n'est que dans quelques colonnes que le vêtement change de catégorie. Les recettes apprennent quasiment la même application du bruit vers l'image, comme on peut l'attendre d'une même moyenne a posteriori apprise sous différentes pondérations.

<!--en:380c91a7-->
La perte de test par niveau de bruit localise l'origine du déficit du modèle logit-normal centré. La cellule l'évalue aux côtés de la référence à des niveaux de bruit individuels, sur les mêmes 2000 images de test et tirages de bruit.

<!--en:a380813f-->
En $t = \tfrac12$, où tombent la plupart de ses instants d'entraînement, le modèle logit-normal surpasse légèrement la référence (une perte de 127 contre 131) ; en $t = 0.01$, il fait nettement moins bien (environ 670 à 700 contre 420 à 440). Il tire moins d'un instant d'entraînement sur trois mille en dessous de $t = 0.03$, là où des instants uniformes en tirent trois sur cent ; or les dernières étapes de tout échantillonneur sollicitent ces niveaux pour fixer les détails fins. Esser et al. ont choisi ce centre pour les représentations latentes d'images beaucoup plus grandes ; d'après l'argument d'échelle ci-dessus, une image $28 \times 28$ fixe sa structure à un niveau de bruit moindre, et la ligne décalée déplace précisément les niveaux d'entraînement vers cette zone.

<!--en:87a4e31b-->
### Choix d'une recette

<!--en:00eb6a2c-->
Pour un nouveau modèle, trois règles de conception se dégagent de notre analyse :

<!--en:4754eb46-->
1. **Choisir une cible bien conditionnée sur un chemin atteignant le bruit pur ($\alpha_1 = 0$) :** la prédiction de la vitesse sur le chemin linéaire, la prédiction de $\mathbf{v}$ sur le chemin cosinus et le préconditionnement EDM restent bien mis à l'échelle aux deux extrémités de $[0, 1]$, tandis que la prédiction brute du bruit divise par $\alpha_t \to 0$ lors de la reconstruction de $\hat{\mathbf{x}}_0$ à fort bruit.

<!--en:60be8586-->
2. **Placer les niveaux d'entraînement là où se forme la structure spatiale :** pour des images $28 \times 28$, un $t$ uniforme ou une loi logit-normale décalée vers les faibles bruits ($m < 0$) surpasse une loi logit-normale centrée en $t = 0.5$ ; lorsque la résolution de l'image augmente d'un facteur $r$, il convient d'abaisser le log-SNR de $\log r^2$ (:numref:`subsec_diffusion-design-space-scales`).

<!--en:c79081ca-->
3. **Choisir la pondération de la perte pour les échantillons, et non pour la borne :** la pondération $w(\lambda) \equiv 1$ entraîne la borne de vraisemblance et consacre une grande part de son effort aux détails fins à faible bruit. Les pondérations qui atténuent les valeurs élevées de log-SNR, telles que $w(\lambda) = e^{-\lambda/2}$ (flow matching et prédiction de $\mathbf{v}$), sont celles qui produisent en pratique de bons échantillons d'images :cite:`Kingma.Gao.2023`. Sur notre mélange, la pondération de la borne n'a même pas donné au petit réseau sa meilleure vraisemblance par le flot.

<!--en:4b2b8d49-->
Le choix par défaut de ce chapitre, la régression de vitesse sur le chemin linéaire avec $t$ uniforme intégrée sur la grille linéaire, satisfait à ces critères sans hyperparamètres supplémentaires. Dans la :numref:`sec_diffusion-latent`, nous verrons comment éviter de dépenser des évaluations du réseau sur les détails haute fréquence des pixels en déplaçant la diffusion dans un espace latent appris.

<!--en:30ac03ff-->
## Résumé

<!--en:711539b9-->
Inverser la chaîne directe d'ajout de bruit définit un modèle à variables latentes dont la log-vraisemblance négative est majorée par l'ELBO, une somme d'erreurs de prédiction du bruit pondérées par la moitié de la baisse de log-SNR par étape $\tfrac12(\lambda_{k-1} - \lambda_k)$, de limite en temps continu $\frac12 \int \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}\|^2\, d\lambda$. Plus généralement, tout objectif standard de diffusion et de flow matching peut s'écrire en coordonnées log-SNR sous la forme $\mathcal{L}_w = \frac12 \int w(\lambda)\, \mathbb{E}\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \boldsymbol\epsilon\|^2\, d\lambda$, où les pondérations monotones décroissantes $w(\lambda)$ correspondent à des bornes de vraisemblance sur des données augmentées par du bruit ; en particulier, le flow matching sur le chemin linéaire et la prédiction de $\mathbf{v}$ sur le chemin cosinus partagent $w(\lambda) \propto e^{-\lambda/2}$. Sur le mélange à trois modes, un réseau entraîné reproduit la log-vraisemblance négative de l'oracle exact à $0.005$ nat près tant selon l'ELBO continue que selon la formule de changement de variables de l'EDO de flot de probabilité, tandis qu'à capacité restreinte $w(\lambda) \equiv 1$ fournit une ELBO plus serrée alors que la régression du bruit non pondérée procure de meilleures vraisemblances par le flot et moins d'échantillons aberrants. Enfin, le préconditionnement EDM met à l'échelle les entrées du réseau, les connexions de saut et les cibles afin qu'elles aient une variance unitaire à travers tous les niveaux de bruit et, comme le bruit blanc agit à la manière d'un filtre passe-bas sur les images naturelles, multiplier la résolution d'une image par un facteur $r$ impose d'abaisser le calendrier de log-SNR de $2 \log r$.

<!--en:2294243a-->
## Exercices

<!--en:ea86337d-->
1. [code] **Les poids de la borne.** ● Soit $\omega_k$ le poids intervenant dans l':eqref:`eq_diffusion-lt-eps`.
    1. Calculez $\omega_k$ pour $\nu_k = \beta_k$ et pour $\nu_k = \tilde\beta_k$ à chaque étape $k = 2, \ldots, 1000$ de la chaîne VP et tracez les deux courbes sur un axe logarithmique. Quelle fraction de $\sum_k \omega_k$ repose sur les étapes $k \le 20$ pour chacun des deux choix ? Quelle fraction la perte simple y place-t-elle ?
    1. Évaluez la borne de la chaîne de l':eqref:`eq_diffusion-elbo-terms` sur le mélange avec le prédicteur de bruit exact, $\nu_k = \tilde\beta_k$, et le terme de reconstruction du texte au niveau de bruit de l'étape 1. Comparez-la à la vraie log-vraisemblance négative et à la borne continue du texte. D'après l'exemple à deux étapes étudié dans le texte, quelles étapes devraient selon vous contribuer le plus à l'excédent, et pourquoi ?
    1. Une estimation par mini-lot de la borne de la chaîne tire $k$ uniformément. :citet:`Nichol.Dhariwal.2021` tirent plutôt $k$ avec une probabilité $p_k$ proportionnelle à la moyenne quadratique de la valeur par échantillon de $L_{k-1}$ et divisent le terme tiré par $p_k$. Pourquoi cela réduit-il la variance de l'estimateur ? Quelles étapes un tel échantillonneur tirerait-il le plus souvent sur le mélange ?
   :exlabel:`ex_design-space-weights-of-the-bound`

<!--en:2c7944c6-->
1. **La pondération implicite.** Utilisez l':eqref:`eq_diffusion-weighted-loss`.
    1. Montrez que la perte sur la vitesse le long du chemin linéaire avec $t$ uniforme vérifie $w(\lambda) \propto e^{-\lambda/2}$, et que la perte en $\mathbf{v}$ sur le chemin cosinus $\alpha_t = \cos\frac{\pi t}{2}$, $\sigma_t = \sin\frac{\pi t}{2}$ admet la même pondération.
    1. Montrez que la perte sur le bruit le long du chemin cosinus avec $t$ uniforme vérifie $w(\lambda) \propto \operatorname{sech}(\lambda/2)$, et calculez $w$ pour la perte sur le bruit ainsi que pour la perte en $\mathbf{v}$ sur le chemin VP à $\beta$ linéaire `vp`.
    1. Lesquelles de ces pondérations sont monotones en $\lambda$ ? Quels niveaux de bruit la perte sur le bruit le long du chemin VP sous-pondère-t-elle par rapport à la perte en $\mathbf{v}$ sur le même chemin, et de quel facteur lors de sa dernière étape ?
    1. (Code.) D'après la première question, la perte en $\mathbf{v}$ sur le chemin cosinus et la perte sur la vitesse le long du chemin linéaire définissent un seul objectif ; pourtant, la comparaison du texte entraîne deux réseaux distincts avec elles. Évaluez les deux modèles de la première graine issus de cette comparaison à des niveaux de bruit individuels, comme le fait la dernière cellule de la comparaison, après avoir converti les deux sorties en prédictions de bruit au même $\lambda$ à l'aide de `make_pred`. À quels niveaux diffèrent-ils ? Les deux chemins fournissent au réseau le même point à des échelles différentes : quelle échelle possède l'entrée de chaque chemin en $t = 1/2$, et comment cette différence peut-elle expliquer ce que vous observez ?
   :exlabel:`ex_design-space-implied-weighting`

<!--en:4a91eff7-->
1. [code] **Vraisemblances en grande dimension.** ● En dimension $d$, la divergence exacte dans `pf_nll` requiert $d$ dérivées en mode direct par évaluation. Remplacez-la par l'estimateur de trace de Hutchinson $\mathbf{r}^\top (\partial \mathbf{u}/\partial \mathbf{x})\, \mathbf{r}$ de la :numref:`sec_mdl-neural-odes-cnf` avec un unique vecteur de Rademacher $\mathbf{r}$ par pas, ce qui ne demande qu'une seule dérivée :cite:`Grathwohl.Chen.Bettencourt.ea.2018`.
    1. Montrez que l'estimateur résultant de $\log p$ est sans biais. La variance d'une sonde est établie dans la première question de l'exercice :exref:`ex_mdl-odes-solvers-hutchinson-variance` de la :numref:`sec_mdl-neural-odes-cnf` ; mesurez l'écart-type de l'estimation par point sur le mélange, et comparez-le à l'écart de quelques millièmes de nat entre le réseau entraîné et le champ exact. Combien de sondes par pas, ou combien de points, faut-il pour résoudre cet écart ?
    1. Appliquez cet estimateur au modèle de référence de la comparaison (la vitesse sur le chemin linéaire) sur 100 images de test, après avoir ajouté à chaque pixel un bruit uniforme de la largeur d'un niveau de gris, soit $2/255$. Exprimez le résultat en bits par dimension, $\big(-\log p(\mathbf{x})/d + \log 127.5\big)/\log 2$, ce qui compte le nombre de bits par pixel de l'image codée sur 8 bits. Une densité uniforme sur les 256 niveaux de gris obtient exactement 8 bits ; un modèle fonctionnel obtient nettement moins, quelques bits tout au plus, et une valeur proche de 8 ou supérieure trahit généralement l'oubli de $\log 127.5$ ou une erreur de signe. Qu'est-ce que 15 000 mises à jour changeraient ?
   :exlabel:`ex_design-space-hutchinson`

<!--en:063a1299-->
1. **Résolution et calendrier de bruit.** Notons $\mathrm{SNR}_t = \alpha_t^2/\sigma_t^2$ pour des données de variance unitaire par pixel.
    1. Montrez que multiplier les données par une constante $\kappa$ multiplie par $\kappa^2$ le rapport des variances du signal et du bruit dans $\mathbf{x}_t$ à tout instant $t$.
    1. Suréchantillonnez chaque image à $28 r \times 28 r$ pixels en répétant chaque pixel dans un bloc $r \times r$, puis bruitez la grande image avec le même calendrier. Montrez que moyenner l'image bruitée sur les blocs restitue l'image d'origine au rapport $r^2\, \mathrm{SNR}_t$.
    1. Pour $r = 32$, soit une image $896 \times 896$, calculez $r^2\, \mathrm{SNR}_1$ pour `vp`, et déterminez l'instant du chemin $28 \times 28$ présentant le même rapport. Qu'implique ce résultat pour un modèle $896 \times 896$ entraîné avec ce calendrier et dont l'échantillonneur part d'un bruit pur ?
    1. Quel décalage de $\lambda_t$ permet à la grande image moyennée de parcourir les mêmes rapports que le modèle $28 \times 28$ ? Comparez-le au décalage proposé par :citet:`Hoogeboom.Heek.Salimans.2023`.
    1. (Code.) Suréchantillonnez Fashion-MNIST en $56 \times 56$ par répétition de pixels, puis entraînez-y deux fois la recette de référence de la comparaison, une fois sur le chemin linéaire et une fois avec $\lambda_t$ décalé de $-\log 4$, à partir de deux graines chacune. Ce décalage améliore-t-il le score au-delà de la dispersion entre graines, comme la quatrième question le laisse prévoir ?
   :exlabel:`ex_design-space-resolution-schedule`

<!--en:23666b3c-->
1. **La distribution a posteriori du processus direct.** Établissez l':eqref:`eq_diffusion-posterior`.
    1. Écrivez

       $$q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) \propto q(\mathbf{x}_k \mid \mathbf{x}_{k-1})\, q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)$$

       comme un produit de deux gaussiennes en $\mathbf{x}_{k-1}$, additionnez leurs précisions et combinez leurs moyennes proportionnellement aux précisions.
    1. Montrez que $\tilde\beta_k \le \beta_k$, avec égalité si et seulement si $\sigma_{k-1}^2 = 1$. À quel endroit de la chaîne $\tilde\beta_k$ est-il nettement inférieur à $\beta_k$ ?
    1. Dans l'exemple à deux étapes du texte, supposons que les données suivent $\mathcal{N}(0, a^2)$. Montrez que la variance $\nu_2$ qui minimise la borne est $\mathrm{Var}(x_1 \mid x_2)$, et qu'elle tend vers $\tilde\beta_2$ lorsque $a \to 0$ et vaut $\beta_2$ en $a = 1$, les deux choix retenus par :citet:`ho2020denoising`.
   :exlabel:`ex_design-space-forward-posterior`

<!--en:fbc3f79d-->
1. **Le préconditionnement d'EDM.** ● Soit $\mathbf{x}_0$ centré de variance par coordonnée $\sigma_{\mathrm{data}}^2$, indépendant du bruit.
    1. Choisissez $c_{\mathrm{in}}$ de sorte que l'entrée $c_{\mathrm{in}}(\mathbf{x}_0 + \bar\sigma\boldsymbol\epsilon)$ de $F$ ait une variance unitaire. En écrivant la cible d'entraînement de $F$ sous la forme $(\mathbf{x}_0 - c_{\mathrm{skip}}\, \bar{\mathbf{x}})/c_{\mathrm{out}}$, choisissez $c_{\mathrm{skip}}$ pour minimiser sa variance, puis $c_{\mathrm{out}}$ pour ramener cette variance à un. Vérifiez que le résultat correspond à l':eqref:`eq_diffusion-edm-precond`. Reprenez le calcul en remplaçant les variances par les moments d'ordre deux pour des données de moyenne non nulle, et montrez que $\sigma_{\mathrm{data}}$ devient la moyenne quadratique.
    1. Montrez que la perte $\|D - \mathbf{x}_0\|^2 / c_{\mathrm{out}}^2$ vaut $\|F - \textrm{target}\|^2$, et qu'exprimée comme perte sur le bruit, elle est égale à l'erreur sur le bruit multipliée par $(e^{-\lambda} + \sigma_{\mathrm{data}}^2)/\sigma_{\mathrm{data}}^2$.
    1. Avec $\log \bar\sigma \sim \mathcal{N}(-1.2, 1.2^2)$, montrez que la pondération d'EDM vérifie $w(\lambda) \propto \mathcal{N}(\lambda; 2.4, 2.4^2)\, (e^{-\lambda} + \sigma_{\mathrm{data}}^2)$. Où se situe son maximum ? :citet:`Kingma.Gao.2023` la rendent monotone en la maintenant constante à sa valeur maximale pour tout $\lambda$ situé en dessous de ce pic. D'après le théorème établi dans le texte, que devient alors l'objectif d'EDM grâce à cette modification ?
   :exlabel:`ex_design-space-edm-preconditioning`

<!--en:c9739d21-->
[Discussions](https://d2l.discourse.group/t/36891)

<!--en:0d841739-->
Vraisemblance, pondération et espace de conception de la diffusion<br>**borne variationnelle (ELBO) · pondérations log-SNR w(λ) · vraisemblance par EDO de flot de probabilité · préconditionnement EDM · mise à l'échelle selon la résolution**

<!--en:4281c7c2-->
::: {.slide title="Quel lien unit la régression du bruit au maximum de vraisemblance ?"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:a61dd408-->
- **1. Borne variationnelle (ELBO) :** Sohl-Dickstein et al. (2015) et Ho et al. (2020) ont montré que la chaîne inverse est un modèle à variables latentes dont la NLL est majorée par des erreurs pondérées de prédiction du bruit.

<!--en:c4e1be51-->
- **2. Vraisemblance par EDO de flot de probabilité :** Song et al. (2021) ont intégré $-\nabla \cdot \mathbf{u}_t(\mathbf{x}_t)$ le long de la trajectoire déterministe de l'EDO pour obtenir la log-densité exacte $\log p_{\boldsymbol\theta}(\mathbf{x}_0)$.

<!--en:092fc48b-->
- **3. Pondération $w(\lambda)$ en log-SNR :** Kingma et Gao (2023) ont démontré que tout objectif de diffusion et de flot se ramène à $\frac{1}{2}\int w(\lambda)\,\mathbb{E}\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \boldsymbol\epsilon\|^2\,d\lambda$.

<!--en:c410087f-->
::: {.slide title="La chaîne inverse comme modèle à variables latentes (ELBO)"}

<!--en:37bbea7c-->
[Borne supérieure variationnelle sur la log-vraisemblance négative]{.kicker}

<!--en:309c4dd4-->
- **Écart de Jensen exact :** l'écart de la borne vaut $D_{\textrm{KL}}\big(q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \,\|\, p_{\boldsymbol\theta}(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big)$, et s'annule lorsque la chaîne inverse coïncide avec la vraie distribution a posteriori inversée en temps.

<!--en:a95eaeed-->
- **Pénalité d'omission de modes :** en moyenne sur $p(\mathbf{x}_0)$, $\mathbb{E}_p[L(\mathbf{x}_0)] \ge H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$, ce qui inflige une forte pénalité pour tout mode omis.

<!--en:7e0bcafe-->
::: {.slide title="Télescoper l'ELBO en divergences KL par étape"}

<!--en:f7e11043-->
[Termes a priori, de débruitage et de reconstruction]{.kicker}

<!--en:2fc0c7b3-->
- **Télescopage de Bayes :** réécrire $q(\mathbf{x}_k \mid \mathbf{x}_{k-1}, \mathbf{x}_0)$ via la formule de Bayes élimine les marginales intermédiaires pour $k = 2, \ldots, T$.

<!--en:2f71a1eb-->
- **Distribution a posteriori gaussienne calculable :** le conditionnement aux deux extrémités $(\mathbf{x}_0, \mathbf{x}_k)$ fait de $q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) = \mathcal{N}(\tilde{\boldsymbol\mu}_k, \tilde\beta_k\mathbf{I})$ une gaussienne exacte avec $\tilde\beta_k = \beta_k\sigma_{k-1}^2/\sigma_k^2 < \beta_k$.

<!--en:1a7300f4-->
::: {.slide title="Exemple détaillé : ELBO exacte à deux étapes sur des données N(0, 1)"}

<!--en:348c8689-->
[Vérification analytique de chaque terme]{.kicker}

<!--en:83f3a18f-->
Soit des données issues d'une loi normale centrée réduite $1\text{D}$ $x_0 \sim \mathcal{N}(0, 1)$, une chaîne à $T = 2$ étapes avec $\beta_1 = \beta_2 = \frac{1}{2}$ ($\alpha_1^2 = \frac{1}{2}, \alpha_2^2 = \frac{1}{4}$), des prédicteurs optimaux de moyenne a posteriori et une variance inverse $\nu_k = \beta_k$ :

<!--en:003b251a-->
- **Exactitude en deux étapes :** même avec des pas géants $\beta_k = 0.5$, la somme égale l'entropie différentielle exacte $\frac{1}{2}\log(2\pi e) \approx 1.419$ nats de $\mathcal{N}(0, 1)$.

<!--en:1442141e-->
- **Pourquoi $\nu_2 = \beta_2 = \frac{1}{2}$ surpasse ici $\nu_2 = \tilde\beta_2 = \frac{1}{3}$ :** la distribution a posteriori directe $q(x_1 \mid x_2, x_0)$ connaît $x_0$ (sa variance conditionnelle vaut donc $\tilde\beta_2 = \frac{1}{3}$), tandis que l'étape inverse $p_{\boldsymbol\theta}(x_1 \mid x_2)$ ne connaît *pas* $x_0$ ; fixer $\nu_2 = \tilde\beta_2$ sous-estime la vraie variance inverse et gonfle la borne à $1.466$ nats.

<!--en:58db2a50-->
::: {.slide title="De la divergence KL gaussienne à la régression pondérée en log-SNR"}

<!--en:30ed93cd-->
[Établir l'intégrale de l'ELBO en temps continu]{.kicker}

<!--en:16fe3620-->
- **Le poids de l'ELBO vaut la moitié de la chute de log-SNR :** pour $\nu_k = \tilde\beta_k$, le poids KL gaussien de chaque étape se simplifie en $\frac{1}{2}(e^{\lambda_{k-1} - \lambda_k} - 1) \approx \frac{1}{2}(\lambda_{k-1} - \lambda_k)$.

<!--en:aceb3a82-->
- **Limite en temps continu ($T \to \infty$, Kingma et al., 2021) :** la somme de Riemann sur $\Delta\lambda_k$ converge vers une intégrale invariante au calendrier de bruit, dotée d'une pondération plate $w(\lambda) \equiv 1$.

<!--en:141494df-->
::: {.slide title="Inspecter les poids discrets de l'ELBO le long de la chaîne VP"}

<!--en:40785f49-->
[Pourquoi DDPM a abandonné les poids variationnels]{.kicker}

<!--en:f730876f-->
L'évaluation des poids discrets $\omega_k$ de l'ELBO pour $\nu_k = \beta_k$ et $\nu_k = \tilde\beta_k$ aux côtés de $\frac{1}{2}(\lambda_{k-1} - \lambda_k)$ sur la chaîne VP à $T = 1{,}000$ révèle une asymétrie extrême vers $k \to 0$ :

<!--en:03fe670d-->
- **Pic massif de pondération près des données propres ($k \le 10$) :** comme $\sigma_k^2$ part près de zéro, le log-SNR chute de $\approx 0.78$ en $k = 2$ et de $\approx 0.16$ en $k = 10$, contre environ $0.01$–$0.02$ pour $k \ge 100$.

<!--en:a030dcb4-->
- **Pourquoi $L_{\textrm{simple}}$ fixe tous les poids à $1$ :** la véritable ELBO concentre environ un cinquième de son poids sur les 20 premières des 1000 étapes ($k \le 20$), soit près de dix fois la part que leur accorde une pondération uniforme, alors que ces étapes correspondent à des perturbations de pixels imperceptibles à faible bruit ; une pondération uniforme concentre la capacité sur les niveaux de bruit intermédiaires où se forme la structure globale de l'image.

<!--en:6a08f491-->
::: {.slide title="Vraisemblance exacte par le flot face à l'ELBO continue"}

<!--en:4dcc0c27-->
[Mesurer la densité apprise par rapport à la référence de 2,47 nats]{.kicker}

<!--en:11f9d680-->
Le long de toute trajectoire de l'EDO de flot de probabilité $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$, la log-densité évolue selon la formule de changement de variables instantané $d\log p_t(\mathbf{x}_t)/dt = -\nabla \cdot \mathbf{u}_t(\mathbf{x}_t)$ :

<!--en:c6e4ee17-->
**À moins de $0.005$ nat du maximum de vraisemblance :** l'intégration de `pf_nll` par RK4 à 100 pas et l'estimation de l'ELBO continue stratifiée `bound` confirment que le MLP entraîné reproduit le champ analytique exact du mélange à **$0.002$–$0.005$ nat** près.

<!--en:7bfce0e4-->
::: {.slide title="Goulot d'étranglement de capacité : pondération ELBO face à la perte simple"}

<!--en:5809455f-->
[Quand la pondération de la perte importe-t-elle ?]{.kicker}

<!--en:7c226828-->
Avec une capacité abondante (`width = 256`), toute pondération strictement positive atteint l'oracle exact. Lorsque la capacité est restreinte (`width = 32`), la pondération décide de l'endroit où se loge l'erreur d'approximation :

<!--en:eeed3623-->
- **Pour `width = 32`, chaque pondération l'emporte sur son propre objectif :** un $\lambda$ uniforme (`bound`) atteint une ELBO inférieure de $0.01$–$0.02$ nat car il place $>35\%$ des tirages d'entraînement en $\lambda > 2$ (données presque non bruitées).

<!--en:f59480e4-->
- **La perte simple l'emporte sur la vraisemblance du flot et les échantillons :** un $t$ uniforme (`simple`) place $90\%$ des tirages dans le régime de transport bruité ($\lambda < 2$), produisant de meilleures vraisemblances exactes par l'EDO (`flow - exact`) et moins d'échantillons aberrants ($1.6\%$ contre $2.2\%$).

<!--en:5a8d2c84-->
::: {.slide title="Unifier tous les objectifs par la pondération w(λ) en log-SNR"}

<!--en:1ce34103-->
[La forme intégrale canonique (Kingma et Gao, 2023)]{.kicker}

<!--en:8b74b111-->
- **ELBO continue ($w(\lambda) = 1$) :** plate à toutes les échelles ; entraîne la borne de vraisemblance sur les données propres.

<!--en:153bde80-->
- **Flow matching et prédiction de $\mathbf{v}$ cosinus ($w(\lambda) = e^{-\lambda/2}$) :** monotone décroissante ; équivaut à une ELBO sur des données augmentées par du bruit.

<!--en:e22abeaf-->
- **Perte simple DDPM, bruit linéaire et EDM :** bosses en cloche concentrées sur la structure perceptuelle à SNR intermédiaire (ne constituent pas des bornes de vraisemblance).

<!--en:cbff5474-->
::: {.slide title="Vérifier l'identité entre flow matching et prédiction de v"}

<!--en:ab304e64-->
[Vérification de w(λ) par différenciation automatique]{.kicker}

<!--en:7aeff404-->
Le calcul numérique de $w(\lambda) = 2\,c(t)\,|dt/d\lambda|$ par différenciation automatique en mode direct confirme que la régression de vitesse sur le chemin linéaire et la prédiction de $\mathbf{v}$ sur le chemin cosinus partagent exactement la même pondération $e^{-\lambda/2}$ :

<!--en:53294845-->
::: {.slide title="Pourquoi les pondérations monotones sont des bornes de vraisemblance"}

<!--en:207e7df2-->
[Interprétation par données bruitées et échantillonnage temporel]{.kicker}

<!--en:676be692-->
- **Base de fonctions en escalier :** une pondération en escalier $w_\mu(\lambda) = \mathbf{1}\{\lambda \le \mu\}$ est l'ELBO continue exacte pour des données préalablement bruitées jusqu'au niveau de log-SNR $\mu$.

<!--en:848fb639-->
- **$w(\lambda)$ monotone décroissante = mélange de bornes (Kingma et Gao, 2023) :** toute fonction vérifiant $w'(\lambda) \le 0$ se décompose sous la forme $\int w_\mu(\lambda)\,(-w'(\mu))\,d\mu$, soit une moyenne d'ELBO sur des données augmentées par du bruit.

<!--en:5db3897b-->
- **L'échantillonnage temporel $p(t)$ comme multiplicateur :** tirer $\operatorname{logit}(t) \sim \mathcal{N}(m, s^2)$ multiplie $w(\lambda)$ par une courbe en cloche en $\lambda$ centrée en $\lambda = -2m$ (sur le chemin linéaire où $\lambda = -2\operatorname{logit} t$).

<!--en:363d7217-->
::: {.slide title="L'espace de conception EDM et le préconditionnement du réseau"}

<!--en:f0925f8f-->
[Entrées, connexions de saut et cibles à variance unitaire]{.kicker}

<!--en:33213342-->
- **Normalisation exacte à variance unitaire (Karras et al., 2022) :** avec $n = \sqrt{\bar\sigma^2 + \sigma_{\mathrm{data}}^2}$, poser $c_{\mathrm{in}} = 1/n$, $c_{\mathrm{skip}} = \sigma_{\mathrm{data}}^2/n^2$ et $c_{\mathrm{out}} = \bar\sigma\sigma_{\mathrm{data}}/n$ normalise à une variance unitaire aussi bien les entrées du réseau que les cibles d'entraînement sur $\bar\sigma \in [0.002, 80]$.

<!--en:b8dce2d1-->
- **Interpolation adaptative de la cible :** fait passer continûment $F_{\boldsymbol\theta}$ de la prédiction des données propres $\mathbf{x}_0/\sigma_{\mathrm{data}}$ à fort bruit vers $-\boldsymbol\epsilon$ à faible bruit.

<!--en:854aede5-->
::: {.slide title="Implémenter le préconditionnement EDM et la perte log-normale"}

<!--en:2b9c6183-->
[Envelopper tout chemin dans des coordonnées à variance unitaire]{.kicker}

<!--en:457d9dc1-->
Dans les coordonnées du chemin $\mathbf{x} = \alpha\mathbf{x}_0 + \sigma\boldsymbol\epsilon$, le dénominateur de normalisation $n = \sqrt{\sigma^2 + (\alpha\sigma_{\mathrm{data}})^2}$ demeure strictement positif même lorsque $\alpha_1 = 0$ :

<!--en:4914589b-->
::: {.slide title="Implémenter le préconditionnement EDM et la perte log-normale (suite)"}

<!--en:2b9c6183-2-->
[Envelopper tout chemin dans des coordonnées à variance unitaire]{.kicker}

<!--en:c0bc0f44-->
`edm_loss` tire des niveaux de bruit log-normaux $\bar\sigma$ et pondère chaque erreur quadratique par $1/c_{\mathrm{out}}^2$ :

<!--en:10fe255f-->
::: {.slide title="Pourquoi le bruit blanc agit comme un filtre passe-bas spatial" layout="tight"}

<!--en:3d6f8902-->
[Spectre de puissance de Fourier des images naturelles]{.kicker}

<!--en:b01a6590-->
Sous une transformée de Fourier 2D orthonormée (`fft2`), un bruit gaussien isotrope $\sigma\boldsymbol\epsilon$ présente une puissance espérée plate $\sigma^2$ sur toutes les fréquences spatiales $k$, tandis que les images naturelles et de vêtements suivent une décroissance abrupte en loi de puissance :

<!--en:c71aef0c-->
- **Décroissance spectrale de trois ordres de grandeur :** de $k = 1$ à $14$ cycles par image sur Fashion-MNIST, la puissance du signal chute d'un facteur $1{,}000\times$.

<!--en:fb35c2a7-->
- **Coupure du SNR dépendante de la fréquence :**
  - À $\sigma = 1.0$, le bruit noie toutes les fréquences $k \ge 4$ cycles/image (ne laissant subsister que la silhouette globale grossière).
  - À $\sigma = 0.3$, les fréquences $k \ge 9$ cycles/image sont masquées.
  - À $\sigma = 0.1$, le signal domine sur l'ensemble des $14$ anneaux fréquentiels.

<!--en:3cfe02bc-->
::: {.slide title="Mise à l'échelle selon la résolution et fuite en fin de calendrier"}

<!--en:ed51feab-->
[Décaler le log-SNR de 2 log r aux résolutions supérieures]{.kicker}

<!--en:a53030b6-->
Comme les pixels voisins sont fortement corrélés, passer d'une résolution d'image $H \times W$ à $(rH) \times (rW)$ modifie profondément le SNR effectif de la structure spatiale grossière :

<!--en:d9fba5dd-->
- **Gain de SNR par moyennage de blocs ($r^2\times$) :** moyenner un bloc de $r \times r$ pixels préserve le signal grossier tout en divisant par $r^2$ la variance du bruit indépendant par pixel, ce qui décale le log-SNR grossier vers le haut de $+2\log r$.

<!--en:ef44c4c5-->
- **Décalage du calendrier selon la résolution (Hoogeboom et al., 2023) :** pour que la structure grossière continue de se former au même instant $t$, décaler le calendrier vers le bas selon $\lambda_t^{(r)} = \lambda_t^{(1)} - 2\log r$ (p. ex., $-\log 16 \approx -2.77$ pour un côté multiplié par $4\times$).

<!--en:8f952d7a-->
- **Fuite de luminosité en fin de calendrier (Lin et al., 2024) :** arrêter un calendrier en $\lambda_1 = -5$ sur une grille $64 \times 64$ laisse sur la moyenne du canal un $\mathrm{SNR} = 4096\,e^{-5} \approx 28$, empêchant un départ depuis un bruit centré de générer des images très sombres ou très claires.

<!--en:9f4ddae2-->
::: {.slide title="Étude d'ablation contrôlée à un facteur sur Fashion-MNIST"}

<!--en:f0fca970-->
[Tester les distributions temporelles, les cibles et les grilles]{.kicker}

<!--en:cf2c37dc-->
À partir de la recette de référence (vitesse sur chemin linéaire, $t \sim U(0, 1)$, U-Net à 64 canaux, $5{,}000$ mises à jour), un seul axe de conception varie par ligne sur 2 à 4 graines d'entraînement, et la FD de Heun sur 5000 échantillons est évaluée à la fois sur la grille d'EDM ($\rho = 7$) et sur la grille linéaire :

<!--en:380353a1-->
::: {.slide title="Diagnostiquer la carence à faible bruit de la loi logit-normale"}

<!--en:eff9785e-->
[Pourquoi des instants logit-normaux centrés pénalisent les vêtements 28×28]{.kicker}

<!--en:63d18fa7-->
Pourquoi le centrage des instants d'entraînement logit-normaux en $m = 0$ ($t = 0.5$) a-t-il dégradé la FD de $+0.5$ à $+1.3$, alors qu'un décalage du centre vers $m = -0.5$ ($t \approx 0.38$) ou vers la valeur d'EDM $m = -1.2$ ($t \approx 0.23$) a rétabli la meilleure qualité ?

<!--en:72f1b51a-->
- **Carence dans le régime des détails fins ($t \le 0.03$) :** une loi logit-normale standard ($m = 0, s = 1$) place $< 1/3000$ de ses tirages d'entraînement sous $t = 0.03$ (contre $3\%$ pour un $t$ uniforme), faisant bondir la perte de vitesse en test à $t = 0.01$ de **$430$ à $690$**.

<!--en:9bc31ffb-->
- **Dépendance à la résolution :** les grands modèles latents en $512^2$ ont besoin de $m = 0$ car la haute résolution amplifie le SNR grossier ; les petites images $28 \times 28$ forment leur structure à plus faible bruit ($m < 0$).

<!--en:2d7a029d-->
::: {.slide title="Choisir une recette de diffusion : trois règles de conception"}

<!--en:3feb0d15-->
[Synthèse des résultats empiriques et théoriques]{.kicker}

<!--en:f0b78cbc-->
Lors de la configuration d'une recette de diffusion ou de flow matching sur un nouveau domaine ou à une nouvelle résolution, trois règles gouvernent l'espace de conception :

<!--en:4a5788e4-->
1. **Choisir une cible bien conditionnée sur un chemin atteignant le bruit pur ($\alpha_1 = 0$) :** la prédiction de vitesse sur le chemin linéaire, la prédiction de $\mathbf{v}$ sur le chemin cosinus et le préconditionnement EDM restent bien mis à l'échelle aux deux bornes de $[0, 1]$, évitant à la fois l'explosion par division lorsque $\alpha_1 \to 0$ et la fuite de luminosité ($\lambda_1 > -\infty$).

<!--en:eec46856-->
2. **Placer les niveaux de bruit d'entraînement là où se forme la structure spatiale :** les petites images $28 \times 28$ requièrent un $t$ uniforme ou une loi logit-normale décalée vers les faibles bruits ($m < 0$) ; lorsque la résolution linéaire est multipliée par $r$, décaler le calendrier de log-SNR vers le bas de $2\log r$.

<!--en:53295774-->
3. **Choisir la pondération de la perte $w(\lambda)$ pour les échantillons, et non pour la borne :** une pondération plate $w(\lambda) \equiv 1$ (`bound`) entraîne la borne de vraisemblance ; les pondérations qui atténuent les forts log-SNR, comme $w(\lambda) = e^{-\lambda/2}$ (flow matching ou prédiction de $\mathbf{v}$), sont celles qui donnent de bons échantillons en pratique (Kingma et Gao, 2023). Sur le mélange, la pondération de la borne n'a même pas conféré au petit réseau sa meilleure vraisemblance par le flot.

<!--en:6cb6e02d-->
::: {.slide title="Vérification des acquis : décomposition de l'ELBO, pondérations et résolution"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:d4ef7bc2-->
Vérifier la maîtrise de la borne de vraisemblance et de l'espace de conception de la diffusion :

<!--en:235bd789-->
1. **Pourquoi $L_0$ peut être négatif en espace continu :** pour des données 2D ($d = 2$) au rapport de bruit minimal $e^{-\lambda_{\max}} = \sigma_{\min}^2/\alpha_{\min}^2 = 10^{-4}$ où l'erreur irréductible sur le bruit vaut $\mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2 \approx 2$, que vaut le terme de reconstruction $L_0 = \frac{d}{2}\log(2\pi e^{-\lambda_{\max}}) + \frac{1}{2}\mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2$ ?

<!--en:dae5616d-->
2. **Identifier les bornes de vraisemblance valides :** sur le chemin linéaire avec $t \sim U(0, 1)$, la perte sur le bruit vérifie $w(\lambda) \propto \operatorname{sech}^2(\lambda/4)$ tandis que la perte sur la vitesse vérifie $w(\lambda) \propto e^{-\lambda/2}$. Laquelle constitue une borne de vraisemblance valide sur des données augmentées par du bruit, et pourquoi ?

<!--en:557b98b6-->
**Réponses :**

<!--en:f58a381b-->
1. $L_0 = \log(2\pi \times 10^{-4}) + \frac{1}{2}(2) \approx -7.37 + 1.00 = \mathbf{-6.37\text{ nats}}$ (un terme de log-densité différentielle). Ajouté à l'intégrale mesurée en log-SNR ($\approx +8.75$ nats ; pour la valeur effective $e^{-\lambda_{\max}} \approx 1.1 \times 10^{-4}$ de la cellule, les termes aux bornes valent $\approx -6.3$ nats), le total de la borne s'établit à $\approx \mathbf{+2.47\text{ nats}}$.

<!--en:cf754d6a-->
2. **La perte sur la vitesse ($w(\lambda) \propto e^{-\lambda/2}$) :** comme $e^{-\lambda/2}$ est **monotone décroissante** en $\lambda$, il s'agit d'un mélange à poids positifs d'ELBO en escalier sur des données augmentées par du bruit ; $\operatorname{sech}^2(\lambda/4)$ présente un pic en $\lambda = 0$.

<!--en:bddada72-->
::: {.slide title="Vérification des acquis : décomposition de l'ELBO, pondérations et résolution (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:052be68a-->
3. **Décalage des calendriers entre résolutions :** si un calendrier de log-SNR $\lambda_t$ est réglé pour des images $28 \times 28$, de combien d'unités de log-SNR faut-il décaler $\lambda_t$ pour des images $56 \times 56$ et pour des images $112 \times 112$ ?

<!--en:23db34b8-->
**Réponse :**

<!--en:d4c14d15-->
3. Décaler vers le bas de $\log(r^2) = 2\log r$ : pour $56 \times 56$ ($r = 2$), décaler de **$-\log 4 \approx -1.39$** ; pour $112 \times 112$ ($r = 4$), décaler de **$-\log 16 \approx -2.77$**.

<!--en:47e475e6-->
::: {.slide title="Résumé : vraisemblance, pondération et espace de conception"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:62f50a9a-->
| Axe de conception | Formulation mathématique | Résultat théorique / empirique clé | Règle pratique de conception |

<!--en:b8b5e132-->
| **ELBO discrète et continue** | $\frac{1}{2}\int_{\lambda_{\min}}^{\lambda_{\max}} \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}\|^2\,d\lambda + L_T + L_0$ | Le poids par étape vaut $\frac{1}{2}(\lambda_{k-1} - \lambda_k)$ ; $w(\lambda) \equiv 1$ | Exacte à $0.005$ nat près face à la NLL exacte sur le mélange 2D |

<!--en:2d53b279-->
| **NLL par EDO de flot de probabilité** | $\log p_1(\mathbf{x}_1) + \int_{t_{\min}}^1 \nabla \cdot \mathbf{u}_t(\mathbf{x}_t)\,dt$ | Log-densité exacte via la trace jacobienne ($\text{RK4}$) | Utiliser l'estimateur de trace de Hutchinson $\mathbf{r}^\top(\nabla\mathbf{u}_t)\mathbf{r}$ en grande dimension $d$ |

<!--en:51878abe-->
| **Pondération canonique $w(\lambda)$** | $w(\lambda) = 2\,c(t)\,p(t)\,|dt/d\lambda|$ | Flow matching et $\mathbf{v}$ cosinus partagent $w(\lambda) \propto e^{-\lambda/2}$ | Un $w(\lambda)$ monotone décroissant favorise la FD perceptuelle des échantillons |

<!--en:77c44d3d-->
| **Préconditionnement EDM** | $c_{\mathrm{skip}}\bar{\mathbf{x}} + c_{\mathrm{out}}F_{\boldsymbol\theta}(c_{\mathrm{in}}\bar{\mathbf{x}}; \bar\sigma)$ | Normalise la variance de l'entrée et de la cible à $1$ sur $\bar\sigma$ | Mesurer la moyenne quadratique $\sigma_{\mathrm{data}}$ du jeu de données ($0.83$ sur Fashion-MNIST) |

<!--en:4771741c-->
| **Décalage de résolution du calendrier** | $\lambda_t^{(r)} = \lambda_t^{(1)} - 2\log r$ | Le pooling $r \times r$ amplifie le SNR grossier d'un facteur $r^2$ | Décaler les niveaux de bruit d'entraînement vers le haut quand la résolution croît |
