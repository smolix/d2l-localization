<!--en:db139de8-->
# Score matching et modèles de diffusion

<!--en:9cebfb25-->
Nous savons comment transformer un bruit gaussien en données : il suffit d'intégrer l'EDS à rebours en temps ou l'EDO de flot de probabilité. Toutes deux n'exigent qu'une seule quantité en retour, le score $\nabla\log p_t$ des données bruitées en chaque point visité. Pour le mélange bimodal de la section précédente, une formule nous le fournissait. Les images, elles, sont livrées sous forme d'échantillons, sans formule. Ici, les échantillons sont 4096 tirages issus de ce mélange, qui tiennent lieu de jeu d'entraînement d'images. Il nous faut apprendre un champ que nous ne pouvons évaluer en aucun point.

<!--en:fe14b46a-->
Ajuster une densité par maximum de vraisemblance puis la dériver n'aide pas, car une densité souple, définie comme l'exponentielle de la sortie d'un réseau, exige une constante de normalisation, c'est-à-dire une intégrale sur tout l'espace. Aapo Hyvärinen a observé en 2005 que le score n'a besoin d'aucune constante de normalisation et qu'une intégration par parties élimine de l'objectif le score inconnu des données :cite:`Hyvarinen.2005`. Pascal Vincent a remarqué quelque chose d'encore plus simple :cite:`Vincent.2011` : le score des données bruitées est la moyenne, sur tous les points propres susceptibles d'avoir produit un point bruité, de la direction qui ramène vers le point propre. Cette direction est connue pour chaque paire d'entraînement, de sorte que les moindres carrés ordinaires suffisent à apprendre le score à partir des seuls échantillons.

<!--en:70b63969-->
C'est ainsi que l'on entraîne les modèles de diffusion : leur perte usuelle, « prédire le bruit que l'on a ajouté », n'est autre que cette régression affectée d'une pondération particulière. Leurs deux échantillonneurs les plus connus, DDPM et DDIM, n'introduisent pas non plus de nouvelles équations : chacun discrétise une équation dont nous disposons déjà. Une gaussienne unidimensionnelle transforme chaque affirmation en un nombre vérifiable à la main avant de la mettre à l'épreuve sur le mélange.

<!--en:685ac24e-->
Aucun réseau n'est entraîné dans cette section. Nous apprenons le score à un seul niveau de bruit par moindres carrés, à l'aide d'un modèle assez petit pour être résolu exactement. Les échantillonneurs sont ensuite analysés sur le score exact du mélange, afin que chaque erreur mesurée soit propre à l'échantillonneur : d'abord à un unique niveau de bruit, ce qui s'avère insuffisant, puis à tous les niveaux simultanément. Une seule fois, vers la fin, un échantillonneur s'exécute sur des scores ajustés par moindres carrés à chaque niveau. Les réseaux et leurs erreurs font l'objet du :numref:`chap_diffusion`, qui s'appuie sur trois résultats établis ici : le théorème de Vincent, l'identification de DDPM avec l'EDS à préservation de variance de la :numref:`sec_mdl-sdes` et celle de DDIM avec la méthode d'Euler. La démonstration de l'identité de Hyvärinen et la sous-section consacrée au guidage peuvent être omises en première lecture.

<!--en:10879995-->
## Apprentissage du score

<!--en:dfd823bd-->
Nous cherchons un champ de vecteurs $\mathbf{s}_{\boldsymbol{\theta}}$, en pratique un réseau à $d$ entrées et $d$ sorties, qui approche le score des données alors que nous ne disposons que d'échantillons. La première tâche consiste à construire un objectif qui compare le modèle au champ véritable et que nous puissions évaluer à partir d'échantillons.

<!--en:b73880d9-->
### Un objectif sans constante de normalisation

<!--en:401c0cfd-->
La manière la plus souple pour un réseau de neurones de définir une densité passe par une énergie : un *modèle à base d'énergie* s'écrit $p_{\boldsymbol{\theta}}(\mathbf{x}) = e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}/Z_{\boldsymbol{\theta}}$ avec un réseau $E_{\boldsymbol{\theta}}$ et la constante de normalisation $Z_{\boldsymbol{\theta}} = \int e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\, d\mathbf{x}$ :cite:`LeCun.Chopra.Hadsell.ea.2006`. Le maximum de vraisemblance requiert $\nabla_{\boldsymbol{\theta}} \log Z_{\boldsymbol{\theta}}$, une intégrale en dimension $d$ qui change à chaque mise à jour de $\boldsymbol{\theta}$. Le score par rapport à $\mathbf{x}$ n'y est pas sensible : $Z_{\boldsymbol{\theta}}$ est constante en $\mathbf{x}$, de sorte que $\nabla_{\mathbf{x}} \log p_{\boldsymbol{\theta}} = -\nabla_{\mathbf{x}} E_{\boldsymbol{\theta}}$.

<!--en:f0c1265e-->
Nous comparons donc des champs plutôt que des densités. En notant $\nabla\log p$ le score des données, l'objectif de **score matching explicite** est la distance quadratique moyenne entre les deux champs, pondérée par la distribution des données :

<!--en:04c6cab0-->
Cet objectif s'annule exactement lorsque le champ du modèle coïncide avec le score des données partout où celles-ci ont de la masse. Lorsque $\mathbf{s}_{\boldsymbol{\theta}}$ est le score d'une densité $q$, on retrouve la divergence de Fisher de la :numref:`sec_mdl-fisher-divergence`, qui examine également ce qu'une telle divergence perçoit et ce qui lui échappe. Ici, $\mathbf{s}_{\boldsymbol{\theta}}$ peut être n'importe quel champ de vecteurs, car un réseau à $d$ sorties n'a aucune raison d'être le gradient d'une fonction. L'objectif a éliminé la constante de normalisation, mais il contient encore $\nabla \log p$, précisément le champ que nous ignorons. L'intégration par parties de Hyvärinen le fait disparaître.

<!--en:8cf629a0-->
**Proposition (identité de Hyvärinen).** *Soient $p$ une densité lisse strictement positive et $\mathbf{s}_{\boldsymbol{\theta}}$ un champ de vecteurs lisse tels que $p(\mathbf{x})\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \to \mathbf{0}$ lorsque $\|\mathbf{x}\| \to \infty$, toutes les espérances ci-dessous étant supposées finies. Alors*

<!--en:65751b4b-->
*où $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \sum_i \partial s_i / \partial x_i$ désigne la divergence et $C = \tfrac12\mathbb{E}_p\|\nabla\log p\|^2$ ne dépend pas de $\boldsymbol{\theta}$.*

<!--en:cf5f4716-->
**Démonstration.** Développons le carré dans l':eqref:`eq_mdl-esm-objective`. Le terme $\tfrac12 \mathbb{E}\|\nabla \log p\|^2$ est la constante $C$, le terme $\tfrac12 \mathbb{E}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2$ figure tel quel dans l':eqref:`eq_mdl-hyvarinen`, et il reste à transformer le terme croisé. En dimension un,

<!--en:e5c63501-->
et une intégration par parties avec le terme de bord $\left[ s_{\boldsymbol{\theta}} \, p \right]_{-\infty}^{\infty} = 0$ laisse $+\int s_{\boldsymbol{\theta}}'(x)\, p(x)\, dx = \mathbb{E}_p[s_{\boldsymbol{\theta}}']$. C'est l'identité de Stein $\mathbb{E}_p[s_{\boldsymbol{\theta}}' + s_{\boldsymbol{\theta}}\, (\log p)'] = 0$ de la :numref:`sec_mdl-stein-discrepancy` : la dérivée est passée de la densité inconnue au modèle. En dimension $d$, appliquons la même étape à chaque coordonnée $i$, en remplaçant $s_{\boldsymbol{\theta}}$ par $s_i$ et $p'$ par $\partial_i p$, et en intégrant d'abord par rapport à $x_i$ ; le théorème de Fubini l'autorise sous les hypothèses d'intégrabilité annoncées. En sommant sur $i$, le terme croisé devient $\mathbb{E}_p[\sum_i \partial_i s_i] = \mathbb{E}_p[\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}]$. $\blacksquare$

<!--en:72ae5495-->
Chaque terme du membre de droite de l':eqref:`eq_mdl-hyvarinen` est une espérance sous $p$ d'une quantité évaluable pour un modèle donné ; une moyenne empirique permet donc de l'estimer, sans $Z_{\boldsymbol{\theta}}$ ni $\nabla \log p$. Ce membre de droite est appelé **score matching implicite**.

<!--en:2ca6f65d-->
Un exemple gaussien montre comment l'identité opère. Supposons que les données suivent $x \sim \mathcal{N}(0, v)$, de score $-x/v$, et prenons le modèle à un paramètre $s_w(x) = -x/w$. Alors $\tfrac12 s_w^2 + s_w' = x^2/(2w^2) - 1/w$, de sorte que l'objectif implicite vaut $J(w) = v/(2w^2) - 1/w$. Sa dérivée $-v/w^3 + 1/w^2$ s'annule en $w = v$ : sans jamais voir le score des données, l'objectif restitue malgré tout la variance. La constante concorde également. Au minimum, $J(v) = -1/(2v)$ et $C = \tfrac12\mathbb{E}[x^2/v^2] = 1/(2v)$, si bien que l'objectif explicite y vaut $J(v) + C = 0$, comme il se doit lorsque le modèle coïncide avec les données.

<!--en:6d182166-->
En pratique, l'espérance est remplacée par une moyenne sur un échantillon. Remplaçons $v$ dans $J$ par la moyenne de $x^2$ sur 10 000 tirages issus de $\mathcal{N}(0, 2)$ et minimisons sur une grille de valeurs de $w$. Le minimiseur est alors cette moyenne empirique, dont l'erreur type vaut $v\sqrt{2/10^4} \approx 0.03$ : nous devrions observer $2$ à quelques centièmes près.

<!--en:cad539c3-->
C'est bien ce que nous observons. Les deux termes de l':eqref:`eq_mdl-hyvarinen` agissent en sens contraire, et le cas gaussien illustre comment. Le terme de divergence $-1/w$ favorise un champ dirigé vers l'intérieur au voisinage des échantillons, formant un puits là où se trouvent les données, et le récompense d'autant plus que ce puits est raide. La norme au carré $x^2/(2w^2)$ empêche le champ de croître sans borne. L'équilibre s'établit exactement à la vraie variance.

<!--en:5c2dacbc-->
Le score matching implicite présente deux limites. La démonstration exige que le terme de bord s'annule ; pour des données à support dans un intervalle borné, ce n'est pas le cas et l'objectif implicite sélectionne alors un mauvais champ. La seconde limite est son coût. La divergence est la trace de la matrice jacobienne, $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \operatorname{tr}\, (\partial \mathbf{s}_{\boldsymbol{\theta}} / \partial \mathbf{x})$. Son calcul exact demande une passe arrière par ligne de la jacobienne, soit $d$ passes au total, alors que $d$ se compte en millions pour des images. L'estimateur de Hutchinson (:numref:`sec_mdl-continuous-normalizing-flows`) remplace la trace par un produit vecteur-jacobienne par direction aléatoire, mais au prix d'une variance supplémentaire. Le score matching par débruitage évite complètement la trace.

<!--en:18db6ce8-->
### Score matching par débruitage

<!--en:79f92d90-->
Nous voulons un objectif sans trace, et nous voulons connaître le score là où un échantillonneur en aura besoin, y compris en des points proches des données mais hors de celles-ci. Apparier le score des données *bruitées* répond simultanément aux deux exigences. Perturbons chaque échantillon par un bruit gaussien d'échelle $\sigma$ :

<!--en:8659b431-->
La loi marginale bruitée $p_\sigma(\tilde{\mathbf{x}}) = \int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})\, p(\mathbf{x})\, d\mathbf{x}$ est la densité des données lissée par une gaussienne, et elle se rapproche de $p$ lorsque $\sigma$ diminue. Son score est tout aussi inconnu que celui des données. Le score de la loi *conditionnelle*, en revanche, découle immédiatement du logarithme d'une densité gaussienne :

<!--en:03b7c231-->
Ce vecteur pointe de l'observation bruitée vers l'échantillon propre qui l'a engendrée, et nous le connaissons pour chaque paire générée. Le **score matching par débruitage** (denoising score matching, DSM) l'utilise comme cible de régression :

<!--en:dbdca5c0-->
Cette perte demande au réseau de prédire, à partir du seul point bruité, la direction menant vers un point propre qu'il ne voit pas. La cible dépend du point propre, tandis que le score recherché ne dépend que du point bruité. Les moindres carrés relient les deux parce qu'ils estiment la moyenne conditionnelle de la cible. Le lemme suivant énonce cette propriété élémentaire, sur laquelle reposent à la fois la présente section et la suivante, qui l'appliquera à un champ de vitesse.

<!--en:fa16efec-->
**Lemme (régression vers la moyenne conditionnelle).** *Soit $(X, Y)$ un couple aléatoire tel que $\mathbb{E}\|Y\|^2 < \infty$, et posons $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$. Alors, pour toute fonction mesurable $\mathbf{v}$ vérifiant $\mathbb{E}\|\mathbf{v}(X)\|^2 < \infty$,*

<!--en:ce9cbddd-->
*Le second terme ne dépend pas de $\mathbf{v}$ : minimiser une perte aux moindres carrés par rapport à la cible bruitée $Y$ équivaut, à une constante additive près, à la minimiser par rapport à la moyenne conditionnelle $\mathbf{m}(X)$.*

<!--en:5886cf1f-->
**Démonstration.** Insérons $\pm\mathbf{m}(X)$ et développons. Le terme croisé vaut $2\, \mathbb{E}\left[ (\mathbf{v}(X) - \mathbf{m}(X))^\top (\mathbf{m}(X) - Y) \right]$. Par la propriété d'espérance itérée $\mathbb{E}[Z] = \mathbb{E}[\mathbb{E}[Z \mid X]]$ (:numref:`sec_mdl-joint-distributions`), nous pouvons d'abord moyenner sur $Y$ à $X$ fixé, et $\mathbb{E}[\mathbf{m}(X) - Y \mid X] = \mathbf{0}$ annule le terme croisé. $\blacksquare$

<!--en:78250d33-->
**Proposition (théorème de Vincent).** *Supposons le noyau de bruitage $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$ différentiable par rapport à $\tilde{\mathbf{x}}$, de sorte que l'on puisse permuter le gradient et l'intégrale sur $\mathbf{x}$ (ces deux propriétés sont vérifiées pour le noyau gaussien), et supposons que la cible DSM ainsi que $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})$ admettent des moments d'ordre deux finis. Alors*

<!--en:b4fc0540-->
*où $C$ est indépendant de $\boldsymbol{\theta}$. Le membre de droite est l'objectif explicite de l':eqref:`eq_mdl-esm-objective` pour $p_\sigma$ : sur les données bruitées, le score matching par débruitage et le score matching explicite ont donc les mêmes minimiseurs et les mêmes gradients.*

<!--en:14934b7c-->
**Démonstration.** Appliquons le lemme avec $X = \tilde{\mathbf{x}}$ et $Y = \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$. Il reste à identifier la moyenne conditionnelle de $Y$, et cette identification constitue le cœur du théorème : *le score marginal est la moyenne a posteriori des scores conditionnels*. En exprimant la loi a posteriori $p(\mathbf{x} \mid \tilde{\mathbf{x}})$ par la formule de Bayes puis en permutant gradient et intégrale, on obtient

<!--en:54573144-->
La démonstration n'a utilisé aucune propriété de la loi gaussienne au-delà de sa différentiabilité, ni aucune hypothèse sur la loi des données : pour un jeu d'entraînement fini, l'intégrale est une somme et le théorème renvoie le score du jeu d'entraînement lissé. Cela entraîne une conséquence instructive. Un réseau qui atteindrait le minimum à chaque niveau de bruit, associé à un échantillonneur suivant son score sans erreur, restituerait uniquement les points d'entraînement et rien d'autre (l'exercice :exref:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor` étudie la limite $\sigma\to0$). Un modèle qui produit de nouveaux échantillons les doit donc à une régression qui s'arrête avant son minimum, et non à l'objectif lui-même ; la :numref:`sec_diffusion-further-reading` recense ce que l'on sait des conditions dans lesquelles cela se produit. On choisit un bruit gaussien parce que son score conditionnel dans l':eqref:`eq_mdl-dsm-target` n'est autre que le bruit lui-même, multiplié par $-1/\sigma$. Prédire le score et prédire le bruit $\boldsymbol{\epsilon}$ constituent dès lors la même tâche, et un réseau $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ qui prédit le bruit définit le modèle de score $\mathbf{s}_{\boldsymbol{\theta}} = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}/\sigma$. C'est cette formulation par *prédiction du bruit* qu'adoptent les modèles de diffusion.

<!--en:ada92ade-->
**Exemple : le cas gaussien.** Reprenons des données $x \sim \mathcal{N}(0, v)$, bruitées au niveau $\sigma$. La loi marginale bruitée est $p_\sigma = \mathcal{N}(0, v + \sigma^2)$, de score $-\tilde x/(v + \sigma^2)$. La formule de Bayes pour deux gaussiennes donne la loi a posteriori du point propre :

<!--en:c8653e1f-->
soit une contraction du point bruité vers la moyenne des données, avec une dispersion indépendante de $\tilde x$. Chaque affirmation de cette sous-section se traduit par une formule explicite. La moyenne conditionnelle de la cible $Y = (x - \tilde x)/\sigma^2$ vaut $\big(\tfrac{v}{v + \sigma^2} - 1\big)\tilde x/\sigma^2 = -\tilde x/(v + \sigma^2)$, c'est-à-dire le score marginal, conformément au théorème de Vincent. La meilleure erreur quadratique moyenne possible, second terme de l':eqref:`eq_mdl-regression-lemma`, est la variance a posteriori de la cible, $\textrm{Var}(x \mid \tilde x)/\sigma^4 = \tfrac{1}{\sigma^2} - \tfrac{1}{v + \sigma^2}$. Pour $v = 1$ et $\sigma = 0.5$, ce plancher vaut $4 - 0.8 = 3.2$, et la moyenne a posteriori du point propre est $0.8\,\tilde x$. Une simulation de Monte-Carlo sur 100 000 paires vérifie ces deux valeurs.

<!--en:684af425-->
La meilleure fonction de régression présente une erreur quadratique moyenne de $3.2$ sur les cibles, et non de $0$, car de nombreux points propres peuvent expliquer un même point bruité et la régression ne peut renvoyer que leur moyenne. Ici, une perte de $3.2$ correspond à un ajustement parfait, tandis qu'une perte nulle est impossible. La pente $0.80$ est le facteur de contraction $v/(v+\sigma^2)$. Aucune de ces deux observations n'est propre au cas gaussien.

<!--en:5d6882e7-->
Cette pente est un cas particulier de la *formule de Tweedie*, publiée par Robbins qui l'attribua à Tweedie :cite:`Robbins.1956,Efron.2011`. En réarrangeant l'identité de Vincent $\mathbb{E}[(\mathbf{x} - \tilde{\mathbf{x}})/\sigma^2 \mid \tilde{\mathbf{x}}] = \nabla \log p_\sigma(\tilde{\mathbf{x}})$, nous obtenons

<!--en:38b03cfb-->
Au sens de l'erreur quadratique, le meilleur débruiteur déplace le point bruité d'un pas de taille $\sigma^2$ dans la direction du score des données bruitées (:numref:`fig_mdl-dyn-tweedie`). Pour la gaussienne, cela s'écrit $\tilde x - \sigma^2 \tilde x/(v + \sigma^2) = 0.8\,\tilde x$, soit exactement la pente que nous venons de mesurer.

<!--en:6628d1c0-->
![Formule de Tweedie pour le mélange $\tfrac12\mathcal{N}(-2, 0.5^2) + \tfrac12\mathcal{N}(2, 0.5^2)$ bruité à $\sigma = 0.5$. Une observation bruitée $\tilde{x}$ se situe dans la vallée de faible densité de la loi bruitée $p_\sigma$. La loi a posteriori du point propre est bimodale mais asymétrique, et le pas $\tilde{x} + \sigma^2 \nabla \log p_\sigma(\tilde{x})$ aboutit sur sa moyenne $\hat{x}_0 = \mathbb{E}[x \mid \tilde{x}]$, le débruiteur optimal.](../img/mdl-dyn-tweedie.svg)

<!--en:d81e5331-->
Le plancher est lui aussi général. À l'optimum, l'erreur quadratique moyenne $2J_{\mathrm{DSM}}$ vaut $\mathbb{E}\|Y - \mathbf{m}(X)\|^2$, soit la variance a posteriori moyenne de la cible et le *risque de Bayes* de la régression. Pour le calculer, appliquons le lemme de l':eqref:`eq_mdl-regression-lemma` au champ nul $\mathbf{v} = \mathbf{0}$, ce qui donne $\mathbb{E}\|Y\|^2 = \mathbb{E}\|\mathbf{m}(X)\|^2 + \mathbb{E}\|Y - \mathbf{m}(X)\|^2$. En dimension $d$, la cible $Y = -\boldsymbol{\epsilon}/\sigma$ vérifie $\mathbb{E}\|Y\|^2 = d/\sigma^2$ et sa moyenne conditionnelle est le score, d'où

<!--en:999664a0-->
Dans le cas gaussien, on retrouve bien $\tfrac{1}{\sigma^2} - \tfrac{1}{v + \sigma^2}$. Une perte observée en pratique contient en outre l'erreur propre à l'ajustement : c'est donc à ce plancher, et non à zéro, qu'il convient de la comparer.

<!--en:1cb8de53-->
Ce plancher révèle aussi ce qui se dégrade à très faible niveau de bruit. Pour des données admettant une densité lisse, il croît comme $d/\sigma^2$ lorsque $\sigma \to 0$. La cible $-\boldsymbol{\epsilon}/\sigma$ devient grande alors que le score, qui en est la moyenne conditionnelle, conserve une norme quadratique moyenne finie. Un unique niveau de bruit très faible conduit ainsi à une régression mal conditionnée, dont les cibles sont essentiellement composées de bruit.

<!--en:69becc2c-->
La formule de Tweedie indique où le meilleur débruiteur envoie un point bruité. En la dérivant une seconde fois, on mesure à quelle vitesse cette réponse varie avec le point bruité, ce qui borne la courbure maximale d'une densité bruitée. Nous n'utiliserons cette borne qu'une seule fois, dans la dernière sous-section, lorsqu'un échantillonneur est orienté vers une classe donnée, mais sa démonstration tient ici en quelques lignes tandis que la loi a posteriori est sous nos yeux.

<!--en:42709db5-->
**Proposition (courbure d'une densité bruitée).** *Pour toute distribution de données et tout $\sigma > 0$,*

<!--en:586cf582-->
*de sorte qu'aucune valeur propre de $-\nabla^2 \log p_\sigma$ ne dépasse $1/\sigma^2$.*

<!--en:17714a0d-->
**Démonstration.** D'après la formule de Tweedie de l':eqref:`eq_mdl-tweedie`, $\nabla \log p_\sigma(\tilde{\mathbf{x}}) = (\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] - \tilde{\mathbf{x}})/\sigma^2$ ; il suffit donc de dériver la moyenne a posteriori $\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \int \mathbf{x}\, p(\mathbf{x} \mid \tilde{\mathbf{x}})\, d\mathbf{x}$. La loi a posteriori dépend de $\tilde{\mathbf{x}}$ via la formule de Bayes, qui donne $\nabla_{\tilde{\mathbf{x}}} \log p(\mathbf{x} \mid \tilde{\mathbf{x}}) = \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) - \nabla \log p_\sigma(\tilde{\mathbf{x}}) = (\mathbf{x} - \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}])/\sigma^2$. En dérivant sous le signe intégral à l'aide de $\nabla p = p\, \nabla \log p$, la matrice jacobienne de la moyenne a posteriori vaut

<!--en:f434c58a-->
En retranchant la jacobienne $\mathbf{I}$ de $\tilde{\mathbf{x}}$ puis en divisant par $\sigma^2$, nous obtenons l':eqref:`eq_mdl-noised-curvature`. Une matrice de covariance étant semi-définie positive, la borne en découle. $\blacksquare$

<!--en:345fc9f6-->
Une densité bruitée ne peut pas présenter une courbure plus prononcée que celle de son propre bruit : aucun de ses pics n'est plus étroit que la gaussienne qui l'a lissée. Pour des données gaussiennes, le membre de droite de l':eqref:`eq_mdl-noised-curvature` vaut $-\tfrac{1}{\sigma^2} + \tfrac{v}{\sigma^2 (v + \sigma^2)} = -\tfrac{1}{v + \sigma^2}$, soit la courbure de $\log \mathcal{N}(0, v + \sigma^2)$, comme attendu.

<!--en:e4407508-->
### Un score par moindres carrés en dimension un

<!--en:a1aa3900-->
Une loi gaussienne possède un score linéaire, qu'un modèle à un seul paramètre suffit à représenter. Les moindres carrés sur des paires bruitées permettent-ils aussi de retrouver un score non linéaire ? Prenons pour données le mélange de la section précédente, $p = \tfrac12 \mathcal{N}(-2, 0.5^2) + \tfrac12 \mathcal{N}(2, 0.5^2)$, bruité à $\sigma = 0.5$. Le bruitage ajoute $\sigma^2$ à la variance de chaque composante, de sorte que $p_\sigma$ reste un mélange dont chaque composante a pour variance $0.25 + 0.25 = 0.5$. Comme établi à la :numref:`sec_mdl-score-function`, un mélange symétrique de moyennes $\pm\mu$ et de variance commune $v$ par composante a pour score $(\mu \tanh(\mu x/v) - x)/v$. Avec $\mu = 2$ et $v = 0.5$, la courbe cible est

<!--en:048cd611-->
Au voisinage de chaque mode, elle est proche de $-(\tilde x \mp 2)/0.5$, le score linéaire d'une composante isolée. Entre les deux modes, elle croît d'environ $-2.9$ en $\tilde x = -0.45$ à $+2.9$ en $\tilde x = 0.45$, repoussant les points hors de la vallée.

<!--en:9499493c-->
Notre modèle n'est pas un réseau de neurones : c'est une combinaison linéaire de 17 caractéristiques fixes, à savoir seize bosses gaussiennes de largeur $0.6$ centrées sur $[-4.5, 4.5]$ auxquelles s'ajoute l'identité $x$. Nous faisons ce choix parce que minimiser la perte DSM de l':eqref:`eq_mdl-dsm-loss` se ramène alors aux moindres carrés ordinaires sur les paires $(\tilde x, -\epsilon/\sigma)$, que `np.linalg.lstsq` résout exactement : tout écart entre l'ajustement et le vrai score provient de l'erreur d'échantillonnage, sans qu'aucun optimiseur ne puisse être mis en cause. Tirer du bruit ne coûte rien ; chacun des 4096 points propres est donc bruité quatre fois. Nous ajustons le modèle sur ces 16 384 paires, le comparons au score analytique et évaluons les deux loin hors des données, en $x = 8$. Les erreurs quadratiques moyennes affichées correspondent à $2J_{\mathrm{DSM}}$, la quantité décomposée par le lemme de régression.

<!--en:11ca79b0-->
La figure montre tout ce que voit la régression : un nuage de cibles $-\epsilon/\sigma$ qui s'étale sur plusieurs unités pour chaque $\tilde x$. Au milieu de ce nuage passe sa moyenne conditionnelle, le score de $p_\sigma$, sur laquelle vient se superposer l'ajustement par moindres carrés. Les valeurs affichées suivent le lemme de régression. Le plancher théorique de l':eqref:`eq_mdl-dsm-floor`, ici $\tfrac{1}{\sigma^2} - \mathbb{E}_{p_\sigma}(\nabla\log p_\sigma)^2$ calculé par quadrature, vaut $2.11$ : c'est la dispersion verticale quadratique moyenne du nuage autour de la courbe. L'ajustement et le score exact affichent tous deux une erreur quadratique moyenne à moins d'un dixième de ce plancher et concordent entre eux à environ un centième près. Ni l'un ni l'autre n'a de raison de tomber exactement sur $2.11$, car chacun est une moyenne sur un échantillon fini de paires, qui fluctue d'un tirage au suivant. Ce qui sépare l'ajustement du score exact est l'*excès de risque*, premier terme du lemme : il est de l'ordre de $0.01$, soit moins de 1 % du plancher.

<!--en:7fab15e8-->
La dernière valeur illustre la limite de la méthode. Aucune paire bruitée ne tombe au-delà de $|\tilde x| \approx 5$, de sorte qu'en $x = 8$ l'ajustement dépend entièrement de l'extrapolation des fonctions de base. La valeur affichée peut aussi bien tomber près de la valeur exacte $-12$ qu'en être très éloignée, et un seul ajustement ne permet pas de savoir à quoi s'attendre. Répétons donc l'expérience vingt fois, avec de nouvelles données et un nouveau bruit à chaque essai. Nous relevons l'erreur quadratique moyenne du score exact, pour mesurer l'ampleur des fluctuations d'un échantillon à l'autre, ainsi que la valeur ajustée en deux points : en $x = 1$, sur le flanc du mode de droite où les paires abondent, et en $x = 8$, où il n'y en a aucune.

<!--en:b3dc2877-->
Sur ces vingt tirages, l'erreur quadratique moyenne du score exact présente un écart-type compris entre $0.03$ et $0.05$. Un seul échantillon de paires ne détermine donc le plancher qu'à quelques centièmes près (l'exercice :exref:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor` retrouve cet ordre de grandeur à partir d'un unique échantillon). En $x = 1$, les vingt ajustements restent à environ deux dixièmes du score exact $+2.0$. En $x = 8$, ils s'étalent sur plusieurs dizaines d'unités et prennent les deux signes : pour certains tirages, le score ajusté est strictement positif et pointe à l'opposé des données. La régression n'a aucun avis sur une région où elle n'a observé aucune paire, mais elle y renvoie malgré tout un nombre. Les moindres carrés ne contraignent l'ajustement que là où tombent des paires ; un échantillonneur initialisé loin des données y rencontre donc un champ arbitraire.

<!--en:942f660d-->
## Échantillonnage à l'aide d'un score

<!--en:8428f227-->
Les échantillonneurs de la section précédente exigent le score à chaque niveau de bruit d'un processus direct. Même en ne disposant du score qu'à un seul niveau, ou du score exact de $p$ elle-même, nous pouvons encore tirer des échantillons par une méthode qui ne fait appel à aucun processus direct. Elle porte le nom de Paul Langevin, qui décrivit en 1908 le mouvement d'une particule dans un fluide par la somme d'une force et d'impulsions aléatoires.

<!--en:9c98222f-->
### Dynamique de Langevin

<!--en:2f47ba16-->
Imaginons une particule qui dérive vers le haut de la log-densité tout en étant bousculée par du bruit. La dérive l'attire vers les régions de forte densité, tandis que le bruit l'empêche de s'effondrer sur un mode. La **dynamique de Langevin** est l'EDS

<!--en:e3ebc585-->
dont la dérive est la moitié du score et dont le bruit est un mouvement brownien standard $\mathbf{W}$. L'affirmation centrale est que $p$ en constitue la loi stationnaire.

<!--en:057214b1-->
Pour la gaussienne $p = \mathcal{N}(0, v)$, de score $-x/v$, nous le savons déjà. L':eqref:`eq_mdl-langevin` s'écrit alors $dX = -\tfrac{X}{2v}\, dt + dW$, soit un processus d'Ornstein-Uhlenbeck. Un processus OU $dX = -\theta X\, dt + g\, dW$ admet pour loi stationnaire $\mathcal{N}(0, g^2/(2\theta))$ (:numref:`sec_mdl-ornstein-uhlenbeck`), et ici $\theta = 1/(2v)$ et $g = 1$ redonnent bien la variance $v$. La proposition suivante étend ce résultat aux cibles lisses dont le score croît au plus linéairement.

<!--en:fb9bc8e8-->
**Proposition (stationnarité).** *Soit $p$ une densité lisse strictement positive dont le score $\nabla \log p$ est localement lipschitzien et croît au plus linéairement, de sorte que l':eqref:`eq_mdl-langevin` admette une unique solution non explosive et que son équation de Fokker-Planck possède une unique solution pour chaque densité initiale. Si $\mathbf{X}_0 \sim p$, alors $\mathbf{X}_t \sim p$ pour tout $t \ge 0$.*

<!--en:ecb486c2-->
**Démonstration.** Pour une EDS $d\mathbf{X} = \mathbf{b}\, dt + d\mathbf{W}$ à diffusion unitaire, la densité $q_t$ de $\mathbf{X}_t$ satisfait l'équation de Fokker-Planck $\partial_t q = -\nabla \cdot (q\, \mathbf{b}) + \tfrac12 \Delta q$ (:numref:`sec_mdl-fokker-planck`). Substituons $\mathbf{b} = \tfrac12 \nabla \log p$ et $q = p$, puis utilisons $p\, \nabla \log p = \nabla p$ :

<!--en:dfd7d3d9-->
Ainsi, $q_t \equiv p$ résout l'équation pour la densité initiale $p$. L'unicité transforme « $p$ résout l'équation » en « la loi de $\mathbf{X}_t$ est $p$ ». $\blacksquare$

<!--en:d1c0df54-->
La dérive transporte la masse vers les sommets de la log-densité au rythme exact où le bruit l'étale. La stationnarité ne dit encore rien d'une chaîne issue d'un autre point de départ, or un échantillonneur part toujours d'ailleurs. Pour des cibles vérifiant les hypothèses de la proposition, lisses et strictement positives avec un score à croissance au plus linéaire, la loi de $\mathbf{X}_t$ converge bel et bien vers $p$ quel que soit le point de départ :cite:`Roberts.Tweedie.1996`. Nous ne le démontrons pas. Le temps que prend cette convergence est une tout autre affaire, que l'expérience ci-dessous se charge de mesurer.

<!--en:0a7df5c6-->
Pour échantillonner, nous discrétisons. Le pas d'Euler-Maruyama appliqué à l':eqref:`eq_mdl-langevin` avec un pas de temps $h$ définit l'**échantillonneur de Langevin**

<!--en:4f35355f-->
qui ne requiert qu'un score $\mathbf{s}$, exact ou appris. La chaîne discrétisée n'hérite pas exactement de la stationnarité de l'EDS. Pour la gaussienne, le pas se réduit à la récurrence linéaire $x \leftarrow (1 - \tfrac{h}{2v})\, x + \sqrt{h}\, \xi$, dont la variance stationnaire $V$ vérifie $V = (1 - \tfrac{h}{2v})^2 V + h$. On en tire $V = v/(1 - h/(4v))$ : l'échantillonneur surestime la variance d'environ $h/4$ (l'exercice :exref:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity` mesure ce biais).

<!--en:eeefe5b4-->
Une gaussienne n'a qu'un seul mode, et un mode unique masque la difficulté. Confions à l'échantillonneur le mélange asymétrique de la :numref:`sec_mdl-time-reversal`, $p = 0.8\, \mathcal{N}(-2, 0.5^2) + 0.2\, \mathcal{N}(2, 0.5^2)$, en lui fournissant le score exact de $p$, et non un ajustement, afin que tout dysfonctionnement soit imputable au seul échantillonneur. Un cinquième de la masse de $p$ se situe à droite de zéro, et $\mathbb{E}X^2 = 4 + 0.25 = 4.25$ quels que soient les poids. Nous faisons tourner 10 000 chaînes pendant 2000 pas de taille $h = 0.01$, à trois reprises : depuis une distribution initiale étalée $\mathcal{N}(0, 3^2)$, depuis la moyenne de gauche et depuis la moyenne de droite. Avant de lire la sortie, devinez quelle fraction des chaînes issues du départ étalé termine à droite de zéro, et combien de chaînes parties d'un mode terminent dans l'autre.

<!--en:e796afd2-->
Sur les 10 000 chaînes parties du mode lourd, environ une sur deux cents a terminé de l'autre côté. Parmi celles parties du mode léger, c'est le cas d'environ une sur quarante ou cinquante. Dans la vallée, la densité est infime et la dérive ramène vers le mode d'origine de la chaîne. Franchir le col exige une série rare d'impulsions de bruit dans la même direction, et le temps d'attente croît exponentiellement avec la hauteur de la barrière de potentiel $-\log p$.

<!--en:32ceb6e2-->
Les deux fractions diffèrent, comme il se doit. À l'équilibre, autant de masse circule de gauche à droite que de droite à gauche ; le mode léger, qui ne porte qu'un quart de la masse du mode lourd, doit donc céder ses chaînes quatre fois plus volontiers. Les taux de transition de l'échantillonneur sont à peu près dans le bon rapport, mais ils sont beaucoup trop faibles. Un système à deux états oublie ses proportions initiales à une vitesse donnée par la somme de ses deux taux de transition, or les deux fractions affichées totalisent environ $0.03$ par exécution. Une erreur sur les proportions n'est donc divisée par $e$ que tous les $2{,}000/0.03 \approx 67{,}000$ pas, soit plus de trente fois la durée de notre simulation.

<!--en:e2c48d04-->
Cela éclaire tout autrement la première ligne de sortie. Le moment d'ordre deux coïncide avec $4.25$ à quelques centièmes près, soit l'erreur d'échantillonnage de 10 000 chaînes (le biais de pas $h/4 \approx 0.0025$ est bien en deçà). Chaque chaîne a atteint l'équilibre à l'intérieur du mode dans lequel elle est tombée. Mais près de la moitié des chaînes terminent à droite de zéro, là où $p$ ne concentre qu'un cinquième de sa masse. La distribution initiale étant symétrique, chaque chaîne glisse dans le mode situé de son côté de la vallée et n'en ressort pratiquement jamais. Les proportions finales sont celles du départ, et non celles de $p$ (la :numref:`sec_diffusion-denoising` mesure le même aveuglement avec un score appris sur trois modes).

<!--en:587a7600-->
Le temps nécessaire à une chaîne pour oublier son point de départ s'appelle son *temps de mélange*. La lenteur du mélange est une propriété intrinsèque de l'EDS : réduire le pas de temps n'y remédie pas, cela ne fait qu'éliminer le biais de discrétisation.

<!--en:9bdd861c-->
### Limites d'un niveau de bruit unique

<!--en:2d4b4db7-->
Un score évalué à un seul niveau de bruit a désormais échoué de trois manières. Là où aucune paire bruitée n'est tombée, le score appris est arbitraire. Même muni du score exact, l'échantillonneur de Langevin ne franchit presque jamais la vallée séparant les modes. Enfin, ses échantillons conservent les proportions du départ : près de la moitié de la masse atterrit dans un mode qui n'en contient qu'un cinquième. Ce troisième échec n'est pas imputable au seul échantillonneur. Là où un mélange de modes bien séparés possède de la masse, son score se confond presque avec celui du mode le plus proche, quels que soient les poids (:numref:`sec_mdl-fisher-divergence`) : à faible bruit, le score n'encode pratiquement pas les proportions entre modes.

<!--en:9685c48e-->
L'échantillonneur à rebours de la :numref:`sec_mdl-time-reversal` affrontait le même mélange asymétrique depuis un départ tout aussi symétrique et ramenait pourtant quatre cinquièmes de la masse à gauche. Il disposait de ce qui manque à la dynamique de Langevin : le score à chaque niveau de bruit. Ses proportions se sont fixées aux niveaux de bruit intermédiaires, là où les deux composantes se recouvrent encore tandis que leurs attractions diffèrent déjà, de sorte que les poids décident de la direction prise par chaque particule.

<!--en:f91203c6-->
Une suite décroissante de niveaux de bruit lève simultanément les trois limites. Pour un grand $\sigma$, la densité bruitée ne comporte plus de vallée et les paires bruitées couvrent toute la région visitée par l'échantillonneur. Dans le cas du mélange symétrique, chaque composante de $p_\sigma$ a pour variance $0.25 + \sigma^2$, et la densité devient unimodale dès que l'écart-type par composante atteint la distance $2$ séparant le centre de chaque moyenne (exercice :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` de la section précédente), c'est-à-dire pour $\sigma \ge 1.94$. Des poids inégaux comblent la vallée plus tôt encore. À mesure que $\sigma$ diminue, les détails réapparaissent, et un échantillonneur qui a déjà réparti sa masse entre les deux modes n'a plus qu'à l'affiner localement.

<!--en:ab960d69-->
La *dynamique de Langevin recuite* (annealed Langevin dynamics) :cite:`song2019generative` exécute l'échantillonneur le long d'une telle suite, chaque niveau disposant de son propre score. L'exercice :exref:`ex_mdl-score-matching-diffusion-flow-annealing` libère ainsi les chaînes piégées dans un mode, et la :numref:`sec_diffusion-gaussian-paths` montre qu'une telle suite restitue des poids inégaux. Choisir les niveaux un par un laisse toutefois deux questions en suspens : comment les espacer, et comment passer de l'un au suivant. Un processus direct tranche les deux à la fois : il fournit un continuum de niveaux de bruit, et son processus inverse constitue directement l'échantillonneur.

<!--en:56a53d9a-->
## Scores à travers les niveaux de bruit

<!--en:eeb352c8-->
Désormais, le modèle est un unique champ $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ qui reçoit le niveau de bruit comme seconde entrée et que l'on entraîne à tous les niveaux simultanément à l'aide de la perte de la sous-section suivante. Les échantillonneurs sont les deux processus dont nous sommes partis : l'EDS à rebours en temps de la :numref:`sec_mdl-time-reversal` et l'EDO de flot de probabilité de la :numref:`sec_mdl-probability-flow-ode`.

<!--en:b561bbb5-->
### Processus directs et perte conditionnée par le bruit

<!--en:48334e94-->
Le score matching par débruitage (DSM) requiert la loi conditionnelle du point bruité sachant le point propre, et exige que cette loi soit gaussienne afin que la cible soit explicite. Toute EDS dont la dérive est linéaire en $\mathbf{x}$ et dont l'amplitude du bruit ne dépend pas de $\mathbf{x}$ possède des noyaux de transition gaussiens, comme l'a montré la :numref:`sec_mdl-ornstein-uhlenbeck` pour le processus OU. Les deux processus directs usuels de la :numref:`sec_mdl-sdes` appartiennent à cette famille, et leurs noyaux s'écrivent d'un seul tenant sous la forme

<!--en:6151b804-->
Le coefficient $\alpha_t$ atténue le signal et $\sigma_t$ fixe l'échelle du bruit. Les deux processus ne diffèrent que par ces deux quantités.

<!--en:b5a1a6b8-->
* L'EDS **à explosion de variance (VE)** $d\mathbf{X} = \sqrt{\tfrac{d}{dt}\sigma^2(t)}\; d\mathbf{W}$, avec $\sigma^2(t)$ strictement croissante et $\sigma(0) = 0$, ajoute du bruit sans contracter les données : $\alpha_t = 1$ et $\sigma_t = \sigma(t)$. C'est la version continue de la suite de niveaux de bruit parcourue par la dynamique de Langevin recuite.

<!--en:550938de-->
* L'EDS **à préservation de variance (VP)** est un processus d'Ornstein-Uhlenbeck à taux dépendant du temps,

  $$
  d\mathbf{X} = -\tfrac12 \beta(t)\, \mathbf{X}\, dt + \sqrt{\beta(t)}\; d\mathbf{W},
  $$

  avec $\alpha_t = e^{-\frac12 \int_0^t \beta(r)\, dr}$ et $\sigma_t^2 = 1 - \alpha_t^2$, de sorte que des données de variance unitaire conservent une variance égale à 1 à tout instant $t$ (:numref:`sec_mdl-sdes`).

<!--en:dacf9567-->
La suite de la section travaille avec le processus VP. Le processus VE réapparaîtra une fois, sous la forme du système de coordonnées dans lequel DDIM prend une écriture élémentaire.

<!--en:9328ca53-->
Le noyau étant gaussien à chaque instant $t$, le score conditionnel vaut $-\boldsymbol{\epsilon}/\sigma_t$ et le DSM s'applique niveau par niveau. En moyennant sur les niveaux avec un poids $w(t) > 0$, nous obtenons la **perte DSM conditionnée par le bruit**

<!--en:6d73fc52-->
où $t$ est tiré uniformément sur l'intervalle d'entraînement. Chaque tirage de $(t, \mathbf{x}_0, \boldsymbol{\epsilon})$ fournit une paire de régression. C'est cette perte qu'utilise tout le reste de la section. Le choix de la pondération, que nous examinons maintenant, peut être laissé de côté en première lecture.

<!--en:449328d0-->
La pondération détermine quels niveaux le réseau sert le mieux, et non ce qu'il apprend. Pour toute fonction $w$ strictement positive, le minimiseur théorique est $\mathbf{s}(\cdot, t) = \nabla \log p_t$ à chaque instant $t$, en vertu du théorème de Vincent appliqué niveau par niveau, pourvu que le réseau ait la capacité de le représenter. Ce que modifie la pondération, c'est l'ampleur de la contribution de chaque niveau. D'après l':eqref:`eq_mdl-dsm-floor`, le plancher au niveau $t$ vaut $d/\sigma_t^2 - \mathbb{E}\|\nabla \log p_t\|^2$, qui croît comme $d/\sigma_t^2$ lorsque $\sigma_t$ est petit. Une perte non pondérée est donc dominée par ses niveaux les moins bruités.

<!--en:6dc1a85b-->
Deux pondérations sont classiques. Le modèle en temps discret de la sous-section suivante adopte $w(t) = \sigma_t^2$, ce qui compense cette croissance afin que chaque niveau contribue à la perte avec le même ordre de grandeur.

<!--en:c84501fa-->
La *pondération de vraisemblance* $w = g^2$, égale au carré du coefficient de diffusion de l'EDS directe, est celle sous laquelle l'erreur de score contrôle une vraisemblance. Intégrée sur les niveaux avec ce poids, l'erreur quadratique du score majore la divergence KL entre les données et le modèle défini par l'EDS à rebours en temps, à un terme près mesurant l'écart entre $p_T$ et la gaussienne initiale de l'échantillonneur (exercice :exref:`ex_mdl-score-matching-diffusion-flow-likelihood-bound`). Or la perte que nous pouvons calculer ajoute le plancher à cette erreur, et sous la pondération de vraisemblance ce plancher devient problématique : pour le processus VP, $g^2 = \beta$ et le plancher pondéré croît comme $d/t$ lorsque $t \to 0$, de sorte que son intégrale jusqu'à $t = 0$ est infinie. On fait donc démarrer l'intervalle d'entraînement en un petit instant $\varepsilon > 0$ (exercice :exref:`ex_mdl-score-matching-diffusion-flow-weightings`).

<!--en:561f34bf-->
La génération n'exige aucun outil nouveau : les deux échantillonneurs s'exécutent simplement en remplaçant le score exact par le champ appris. Pour une EDS directe $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\, dt + g(t)\, d\mathbf{W}$ sur $[0, T]$, nous partons de la gaussienne qui approche $p_T$ et intégrons soit l'EDS à rebours en temps (:numref:`sec_mdl-time-reversal`), soit l'EDO de flot de probabilité (:numref:`sec_mdl-probability-flow-ode`), de $t = T$ jusqu'à $0$ :

<!--en:34cb312c-->
où $\bar{\mathbf{W}}$ désigne un mouvement brownien parcouru à rebours en temps. Pour le processus VP, $\mathbf{f} = -\tfrac12 \beta \mathbf{x}$ et $g^2 = \beta$.

<!--en:4a477ee6-->
Un modèle génératif est ainsi un triplet : un processus direct, un score appris et un échantillonneur. La :numref:`fig_mdl-dyn-noising-denoising` illustre ces trois éléments à l'œuvre en dimension deux, en pendant des densités directe et inverse de la :numref:`fig_mdl-dyn-forward-reverse`.

<!--en:ea695284-->
![Distribution des deux croissants soumise au processus direct VP aux instants réduits $t/T = 0$, $0.02$ et $1$ (ligne du haut, de gauche à droite), se rapprochant d'une gaussienne isotrope. La ligne du bas parcourt les mêmes marginales en sens inverse, de droite à gauche ; les courtes flèches indiquent la direction du score exact $\nabla\log p_t$ des données bruitées. À fort bruit, le score ramène vers l'origine ; à faible bruit, il pointe vers les données.](../img/mdl-dyn-noising-denoising.svg)

<!--en:02d00894-->
### DDPM et l'EDS à préservation de variance

<!--en:a5c9afc2-->
Le modèle probabiliste de diffusion par débruitage (Denoising Diffusion Probabilistic Model, DDPM) :cite:`ho2020denoising` est formulé en temps discret et ressemble à première vue à une construction distincte. Il comporte trois volets : une chaîne de bruitage, une perte et un échantillonneur, dont chacun s'avère correspondre à un objet déjà rencontré. La chaîne est une chaîne de Markov de $N = 1000$ étapes de bruitage gouvernée par un calendrier $\beta_1, \ldots, \beta_N \in (0, 1)$,

<!--en:9bd9454b-->
qui contracte légèrement l'état et ajoute un peu de bruit à chaque étape. Dans cette sous-section et la suivante, $t$ indexe les niveaux, $t = 0, 1, \ldots, N$, le niveau $t$ correspondant à l'instant $t\, \Delta$ de l'EDS avec $\Delta = T/N$.

<!--en:416208ec-->
Quel lien unit cette chaîne à l'EDS-VP ? En posant $\beta_t = \beta((t-1)\Delta)\, \Delta$, l'étape coïncide au premier ordre en $\beta_t$ avec le pas d'Euler-Maruyama $(1 - \tfrac12 \beta_t)\, \mathbf{x}_{t-1} + \sqrt{\beta_t}\, \boldsymbol{\epsilon}_t$ de l'EDS-VP. Mieux encore, comme l'a montré la :numref:`sec_mdl-euler-maruyama` à taux constant, chaque étape est une transition *exacte* du processus VP sur un intervalle de longueur presque identique. Entre deux instants quelconques, le noyau VP garde la même forme qu'à partir de l'instant $0$, l'intégrale de $\beta$ étant simplement prise entre ces deux instants. Sur un intervalle tel que $\int \beta(r)\, dr = -\log(1 - \beta_t)$, le coefficient de moyenne du noyau vaut $e^{-\frac12 \int \beta} = \sqrt{1 - \beta_t}$ et la variance vaut $1 - (1 - \beta_t) = \beta_t$, soit exactement la loi conditionnelle de l':eqref:`eq_mdl-ddpm-forward` sachant $\mathbf{x}_{t-1}$. Pour le plus grand pas du calendrier standard, $\beta_t = 0.02$, un tel intervalle vérifie $\int \beta = 0.0202$ au lieu de $0.02$. La chaîne DDPM n'est donc autre que le processus VP observé à des instants discrets, et la loi de $\mathbf{x}_t$ sachant $\mathbf{x}_0$ est un noyau VP issu de l'instant $0$. C'est le résultat essentiel à retenir de cette sous-section ; la perte d'entraînement de DDPM en découle en deux lignes. Dans les notations propres à DDPM, cette marginale se vérifie aussi directement sur la chaîne, sans passer par l'EDS.

<!--en:e18c61b2-->
**Proposition (marginale en $\bar{\alpha}$).** *Posons $\bar{\alpha}_t = \prod_{s=1}^{t} (1 - \beta_s)$. Alors, conditionnellement à $\mathbf{x}_0$,*

<!--en:1d6a08de-->
**Démonstration.** Raisonnons par récurrence sur $t$ ; le cas $t = 0$ est vérifié avec $\bar\alpha_0 = 1$. Supposons l':eqref:`eq_mdl-ddpm-marginal` vraie au rang $t - 1$ et substituons-la dans l':eqref:`eq_mdl-ddpm-forward` :

<!--en:b15edeeb-->
où $\boldsymbol{\epsilon}'$ et $\boldsymbol{\epsilon}_t$ suivent des lois gaussiennes centrées réduites indépendantes. Une somme de gaussiennes indépendantes est gaussienne et sa variance est la somme des variances, $(1 - \beta_t)(1 - \bar{\alpha}_{t-1}) + \beta_t = 1 - (1 - \beta_t)\bar{\alpha}_{t-1} = 1 - \bar{\alpha}_t$, tandis que $(1 - \beta_t)\bar{\alpha}_{t-1} = \bar{\alpha}_t$. $\blacksquare$

<!--en:69cb532b-->
Dans les notations de noyau de la sous-section précédente, DDPM correspond à $\alpha_t = \sqrt{\bar{\alpha}_t}$ et $\sigma_t = \sqrt{1 - \bar{\alpha}_t}$. L'entraînement ne simule donc jamais la chaîne pas à pas : il saute directement à n'importe quel niveau en une seule étape grâce à l':eqref:`eq_mdl-ddpm-marginal`, et comme le noyau est gaussien, le DSM s'applique immédiatement avec le score conditionnel $-\boldsymbol{\epsilon}/\sigma_t$. Paramétrons le modèle de score à l'aide d'un réseau de prédiction du bruit, $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) / \sigma_t$. Il vient alors

<!--en:486594bc-->
de sorte que la *perte simple* de DDPM, $\tfrac12\mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}} \| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) \|^2$, coïncide avec la perte DSM conditionnée par le bruit de l':eqref:`eq_mdl-ncsm-loss` munie du poids $w(t) = \sigma_t^2 = 1 - \bar{\alpha}_t$. « Prédire le bruit ajouté » revient exactement au score matching par débruitage pondéré de façon à compenser la croissance en $1/\sigma_t^2$ du plancher : chaque niveau contribue ainsi une perte d'ordre $d$. (Avertissement aux lecteurs de :cite:`ho2020denoising` : cet article note $\alpha_t$ la quantité $1 - \beta_t$, alors que notre $\alpha_t$ désigne le coefficient de signal $\sqrt{\bar\alpha_t}$, et sa perte simple omet notre facteur $\tfrac12$.)

<!--en:ce3bfc89-->
Le troisième volet est l'échantillonneur. L'*échantillonnage ancestral* descend les niveaux de $N$ jusqu'à $1$ selon

<!--en:f135fc94-->
sans ajout de bruit au dernier pas. Au premier ordre en $\beta_t$, on retrouve $\mathbf{x}_t + \tfrac12 \beta_t \mathbf{x}_t + \beta_t \mathbf{s}_{\boldsymbol{\theta}} + \sqrt{\beta_t}\, \boldsymbol{\xi}$, c'est-à-dire le pas d'Euler-Maruyama de l'EDS inverse de l':eqref:`eq_mdl-score-samplers` pour le processus VP. Ce modèle a initialement été établi par une tout autre voie :cite:`sohl2015deep,ho2020denoising`, comme borne inférieure sur la log-vraisemblance d'un modèle à variables latentes, approche suivie à la :numref:`sec_diffusion-design-space` et qui aboutit à la même régression affectée d'un poids différent à chaque niveau.

<!--en:c15f9050-->
Les échantillonneurs ci-dessous utilisent le calendrier standard, linéaire en $\beta_t$ de $10^{-4}$ à $0.02$ sur $N = 1000$ niveaux. Le processus VP étant conçu pour des données de variance unitaire, nous utilisons désormais le mélange *standardisé* : divisé par $\sqrt{4.25}$, avec des modes en $\pm 2/\sqrt{4.25} = \pm 0.970$ et un écart-type par composante égal à $0.243$. Avant tout échantillonnage, examinons le calendrier lui-même. Nous affichons $\bar\alpha_t$ à trois niveaux ainsi que, au premier et au dernier niveau, le rapport bruit sur signal $\sqrt{(1 - \bar\alpha_t)/\bar\alpha_t}$, dont la sous-section suivante fera sa variable de temps.

<!--en:61faaf07-->
Le signal s'estompe lentement au début, puis complètement à la fin. En $t = 100$, $\bar{\alpha} = 0.897$ et la loi bruitée demeure bimodale, avec des modes en $\pm\sqrt{0.897} \cdot 0.970 = \pm 0.92$ et un écart-type par composante de $\sqrt{0.897 \cdot 0.243^2 + 0.103} = 0.39$. En $t = N$, $\bar\alpha_N \approx 4 \times 10^{-5}$ et l'échantillon suit une loi normale centrée réduite quelles qu'aient été les données initiales. Du premier au dernier niveau, le rapport bruit sur signal passe de $0.01$ à $157$, gagnant quatre ordres de grandeur.

<!--en:178a0882-->
## Échantillonnage déterministe et guidage

<!--en:de3cc786-->
L'échantillonnage ancestral appelle le réseau une fois par niveau, soit $N = 1000$ fois par échantillon. Le même réseau peut-il produire des échantillons en beaucoup moins d'appels ? DDIM y parvient, grâce à une propriété des solveurs d'EDO. Nous l'établissons d'abord sur des scores exacts, puis nous exécutons une fois DDIM sur des scores ajustés avant d'examiner ce que suit un échantillonneur lorsqu'on l'oriente vers une classe.

<!--en:b633571d-->
### Modèles implicites de diffusion par débruitage (DDIM)

<!--en:92be2562-->
L'EDO de flot de probabilité étant déterministe et lisse, une grille grossière de niveaux devrait suffire à l'intégrer. Les modèles implicites de diffusion par débruitage (denoising diffusion implicit models, DDIM) :cite:`Song.Meng.Ermon.2020` concrétisent cette idée au moyen d'une mise à jour qui réutilise le réseau entraîné à prédire le bruit tout en sautant des niveaux. Au niveau $t$, l'estimation du bruit fournie par le réseau donne une estimation de l'échantillon propre en inversant la marginale de l':eqref:`eq_mdl-ddpm-marginal` :

<!--en:f56f70f6-->
Pour rejoindre n'importe quel niveau antérieur $t' < t$, DDIM reconstruit l'échantillon à partir de cette estimation du point propre et de la *même* estimation du bruit, affectées des coefficients du niveau $t'$ :

<!--en:e38095ca-->
Cette mise à jour est déterministe : aucun nouveau bruit n'y est injecté. Lue littéralement, elle déplace un échantillon le long de la courbe directe $\sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\,\boldsymbol{\epsilon}$ associée au couple $(\hat{\mathbf{x}}_0, \boldsymbol{\epsilon}_{\boldsymbol{\theta}})$. Mais un réseau entraîné par moindres carrés renvoie la moyenne conditionnelle $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$, et non le bruit précis qui a engendré cet échantillon, si bien que cette estimation évolue d'un niveau au suivant. Quelle équation DDIM intègre-t-il donc réellement, et quelle erreur commet un grand pas ?

<!--en:16aa4b71-->
Un changement de coordonnées répond d'un coup aux deux questions. Divisons par $\sqrt{\bar\alpha_t}$. Le point rééchelonné $\bar{\mathbf{x}}_t = \mathbf{x}_t/\sqrt{\bar{\alpha}_t}$ vaut $\mathbf{x}_0 + \bar\sigma_t \boldsymbol{\epsilon}$ avec $\bar\sigma_t = \sqrt{(1 - \bar{\alpha}_t)/\bar{\alpha}_t}$, le rapport bruit sur signal que nous avons affiché avec le calendrier. Dans ces coordonnées, le processus VP devient un processus VE : les données propres additionnées d'un bruit d'échelle $\bar\sigma$, qui croît de $0.01$ au premier niveau jusqu'à $157$ au dernier. Le calendrier détermine uniquement quelles valeurs de $\bar\sigma$ la grille visite. Sur $\bar{\mathbf{x}}_t$ et $\bar\sigma_t$, la barre signale le point rééchelonné et son niveau de bruit ; la barre sur $\bar\alpha_t$ provient de la notation de DDPM et a un tout autre sens.

<!--en:897a729c-->
**Proposition (DDIM est la méthode d'Euler).** *Dans les coordonnées $(\bar\sigma, \bar{\mathbf{x}})$, la mise à jour DDIM de l':eqref:`eq_mdl-ddim-update` s'écrit*

<!--en:2544ed25-->
*soit un pas d'Euler de l'EDO $d\bar{\mathbf{x}}/d\bar\sigma = \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$. Si $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ coïncide avec la prédiction exacte du bruit $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$, cette EDO est l'EDO de flot de probabilité du processus VP exprimée dans les coordonnées $(\bar\sigma, \bar{\mathbf{x}})$.*

<!--en:907bf4ea-->
**Démonstration.** L'étape (i) est purement algébrique ; le fond réside dans (ii) et (iii), qui montrent que l'EDO de flot de probabilité prend bien cette forme dans les nouvelles coordonnées. Dans (ii), $t$ désigne le temps continu de l'EDS.

<!--en:9db20bb9-->
(i) Divisons l':eqref:`eq_mdl-ddim-update` par $\sqrt{\bar\alpha_{t'}}$ et substituons $\hat{\mathbf{x}}_0 = \bar{\mathbf{x}}_t - \bar\sigma_t \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ : il vient $\bar{\mathbf{x}}_{t'} = \hat{\mathbf{x}}_0 + \bar\sigma_{t'}\boldsymbol{\epsilon}_{\boldsymbol{\theta}} = \bar{\mathbf{x}}_t + (\bar\sigma_{t'} - \bar\sigma_t)\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$.

<!--en:5f8a23af-->
(ii) Effectuons le changement de variables dans l'EDO de flot de probabilité VP $d\mathbf{x}/dt = -\tfrac12\beta\mathbf{x} - \tfrac12\beta\nabla_{\mathbf{x}}\log p_t$ de l':eqref:`eq_mdl-score-samplers`, avec $\alpha_t = \sqrt{\bar\alpha(t)}$ et $\bar\alpha(t) = e^{-\int_0^t\beta}$. Notons $\bar p_t$ la densité de $\bar{\mathbf{x}}_t$ ; alors $\nabla_{\mathbf{x}}\log p_t = \nabla_{\bar{\mathbf{x}}}\log\bar p_t/\sqrt{\bar\alpha}$. Comme $d\sqrt{\bar\alpha}/dt = -\tfrac12\beta\sqrt{\bar\alpha}$, les termes de contraction s'annulent et $d\bar{\mathbf{x}}/dt = -\tfrac{\beta}{2\bar\alpha}\nabla\log\bar p_t$. Puisque $\bar\sigma^2 = 1/\bar\alpha - 1$, nous avons $d\bar\sigma/dt = \beta/(2\bar\alpha\bar\sigma)$, et la division membre à membre donne $d\bar{\mathbf{x}}/d\bar\sigma = -\bar\sigma\, \nabla \log \bar p(\bar{\mathbf{x}})$.

<!--en:a6d8c079-->
(iii) La formule de Tweedie pour le noyau $\mathcal{N}(\mathbf{x}_0, \bar\sigma^2\mathbf{I})$ s'écrit $\mathbb{E}[\mathbf{x}_0 \mid \bar{\mathbf{x}}] = \bar{\mathbf{x}} + \bar\sigma^2\nabla\log\bar p$, d'où $\mathbb{E}[\boldsymbol{\epsilon} \mid \bar{\mathbf{x}}] = (\bar{\mathbf{x}} - \mathbb{E}[\mathbf{x}_0\mid\bar{\mathbf{x}}])/\bar\sigma = -\bar\sigma\nabla\log\bar p$, qui est le membre de droite de (ii). Conditionner par rapport à $\bar{\mathbf{x}}_t$ équivaut à conditionner par rapport à $\mathbf{x}_t$. $\blacksquare$

<!--en:e4cceada-->
DDIM est par conséquent un solveur du premier ordre de l'EDO de flot de probabilité, dans une horloge où le niveau de bruit joue le rôle du temps. Son erreur est celle d'Euler : un pas maintient $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ figé alors que la prédiction exacte $\hat{\boldsymbol{\epsilon}}$ évolue le long de la trajectoire. Deux corollaires illustrent les cas extrêmes de cette erreur.

<!--en:385f5529-->
**Corollaire (une masse ponctuelle est intégrée sans erreur).** *Si les données se réduisent à un unique point $\mathbf{x}_0$, tout pas de DDIM muni de la prédiction exacte $\hat{\boldsymbol{\epsilon}}$ retombe exactement sur la trajectoire du flot de probabilité, quelle que soit sa longueur.* Ici $\hat{\boldsymbol{\epsilon}} = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$, et le long d'une solution de $d\bar{\mathbf{x}}/d\bar\sigma = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$ le rapport $(\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$ demeure constant. Or un pas d'Euler appliqué à un second membre constant est exact.

<!--en:0c5be765-->
**Corollaire (contraction des données gaussiennes).** *Pour des données $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, le flot exact est l'identité, mais un pas de DDIM muni de la prédiction exacte du bruit multiplie chaque échantillon par*

<!--en:e9d3fda4-->
*facteur strictement inférieur à $1$ pour tout pas de longueur strictement positive.* Le processus VP laisse de telles données invariantes : la marginale reste $\mathcal{N}(\mathbf{0}, \mathbf{I})$ à chaque niveau, le score vaut $-\mathbf{x}$ et la dérive du flot de probabilité $-\tfrac12 \beta \mathbf{x} - \tfrac12 \beta (-\mathbf{x})$ s'annule, de sorte qu'aucun échantillon du flot exact ne bouge. Par la formule de Tweedie, $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \sqrt{1 - \bar\alpha_t}\, \mathbf{x}_t$, et la substitution dans l':eqref:`eq_mdl-ddim-update` fournit ce facteur. Poser $\bar\alpha_t = \cos^2\phi_t$ le transforme en le cosinus de l'angle parcouru. Dans les coordonnées surlignées, la solution exacte vérifie $\bar{\mathbf{x}} \propto \sqrt{1 + \bar\sigma^2}$, de sorte que $\hat{\boldsymbol{\epsilon}} = \bar\sigma\bar{\mathbf{x}}/(1 + \bar\sigma^2)$ varie le long de la trajectoire : le maintenir figé sur tout un pas retranche trop de signal, dans la proportion ci-dessus.

<!--en:b2f47474-->
Le corollaire donne le facteur associé à un seul pas. Sur une trajectoire complète d'échantillonnage, ces facteurs se multiplient ; nous en calculons le produit pour 10, 50 et 999 pas régulièrement espacés du calendrier DDPM, 999 pas parcourant un à un ses 1000 niveaux. Quelle part de cette erreur subsiste sur des données non gaussiennes ? Pour le voir, nous exécutons DDIM sur le mélange standardisé muni de sa prédiction exacte du bruit $\hat{\epsilon} = -\sqrt{1 - \bar\alpha_t}\, \nabla \log p_t$, où la loi bruitée au niveau $t$ possède des modes en $\pm\sqrt{\bar\alpha_t}\, m$ et une variance par composante $\bar\alpha_t v_0 + 1 - \bar\alpha_t$, avec les valeurs propres $m = 0.970$ et $v_0 = 0.243^2$. Nous comparons 10 et 50 pas à 999 pas à partir des mêmes tirages initiaux selon deux critères : la distance moyenne entre points finaux appariés et la statistique de Kolmogorov-Smirnov (KS) des deux échantillons, c'est-à-dire l'écart maximal entre leurs fonctions de répartition empiriques.

<!--en:77b278ab-->
Dix pas contractent des données gaussiennes de variance unitaire du facteur $0.832$, cinquante pas du facteur $0.964$ et 999 pas du facteur $0.998$. Ces facteurs sont déterministes et mesurent la seule erreur d'Euler, puisque la prédiction du bruit est exacte. Multiplier le nombre de pas par cinq ramène le défaut de $0.17$ à $0.04$, conformément au comportement d'une méthode du premier ordre. Le mélange se comporte de la même façon : dix pas aboutissent en moyenne à $0.08$ du résultat à 999 pas, sur une échelle où les modes se situent en $\pm 0.97$, et la statistique de KS vaut elle aussi $0.08$. Cinquante pas ramènent ces deux quantités à environ $0.02$. La :numref:`fig_mdl-dyn-ddim-strides` illustre les deux expériences.

<!--en:1f4cadbb-->
![(a) Chaque paire directe $(x_0,\epsilon)$ du mélange standardisé possède sa propre courbe ; la paire bleue a traversé la vallée. À partir de la même extrémité bruitée, DDIM muni de la prédiction exacte du bruit suit l'EDO de flot de probabilité (10 pas, points ; 999 pas, un par niveau, tirets) jusque dans l'autre mode : il ne voit jamais la courbe individuelle de l'échantillon. (b) Pour des données gaussiennes de variance unitaire, le flot exact est l'identité (tirets) ; dix pas de DDIM munis de la prédiction exacte du bruit contractent chaque échantillon du facteur $0.83$, soit l'erreur d'Euler annoncée par le corollaire gaussien.](../img/mdl-dyn-ddim-strides.svg)

<!--en:10554afc-->
Le panneau (a) tranche la lecture littérale de la mise à jour : l'échantillon suit la trajectoire du flot de probabilité issue de son extrémité bruitée, et non la courbe directe qui l'a produit. DDIM constitue l'extrémité déterministe de la famille des processus inverses (:numref:`sec_mdl-time-reversal`), dont les membres réinjectent une quantité choisie de bruit tout en partageant les mêmes marginales instantanées que le processus direct, si bien qu'un unique réseau entraîné leur sert à tous. La :numref:`sec_diffusion-samplers` compare ces différents choix.

<!--en:39894750-->
### DDIM sur des scores ajustés

<!--en:e5d281c8-->
Jusqu'ici, chaque échantillonneur recevait le score exact. Apprenons-en maintenant un pour échantillonner avec lui sur les données mêmes qui ont mis en échec la dynamique de Langevin : les deux modes standardisés en $-m$ et $+m$, repondérés de sorte que celui de gauche porte $0.8$ de la masse et celui de droite $0.2$.

<!--en:90df1cc6-->
Nous reprenons le modèle à 17 caractéristiques fixes qui fonctionnait à un seul niveau, mais nous l'ajustons désormais séparément à chacun des 50 niveaux visités par une exécution de DDIM à 50 pas. À chaque niveau, nous bruitons quatre fois 4096 tirages propres et régressons le bruit $\epsilon$ sur les caractéristiques du point bruité, évaluées en $\sqrt{4.25}\, x_t$ afin que les bosses couvrent les données standardisées comme elles couvraient les données d'origine. Une légère décroissance des poids (:numref:`sec_weight_decay`) régularise les bosses qu'aucune paire n'atteint à un niveau donné : les moindres carrés ordinaires laisseraient leurs poids arbitraires, comme en $x = 8$ précédemment, tandis que la pénalité les ramène à zéro. Nous exécutons ensuite DDIM deux fois à partir du bruit de la cellule précédente, sur la prédiction exacte du bruit du mélange asymétrique et sur la prédiction ajustée. Si la régression à tous les niveaux apprend bien ce qu'un niveau unique ne pouvait saisir, les deux lignes afficheront un mode léger de masse $0.2$.

<!--en:5dc41536-->
C'est bien le cas : toutes deux placent un cinquième des échantillons dans le mode léger, à un ou deux centièmes près, là où la dynamique de Langevin munie du score exact à un seul niveau en laissait près de la moitié. L'échantillonneur ajusté n'a jamais vu ni densité, ni score, ni le nombre $0.2$ : il n'a vu que des points bruités et le bruit qui les avait engendrés.

<!--en:30f1d632-->
Comme les deux lignes partent du même bruit, ce qu'elles ont en commun relève de l'erreur de l'échantillonneur et ce qui les sépare relève de l'erreur d'ajustement. Elles partagent un mode léger inférieur de quelques centièmes à $0.97$ et un mode lourd légèrement trop étroit, d'environ $0.23$ contre $0.243$. Avec la prédiction exacte du bruit, la seule erreur est celle d'Euler : c'est donc l'erreur propre à cinquante pas. Son ampleur correspond à ce que laissait prévoir le corollaire gaussien, une contraction de quelques pour cent là où cinquante pas multipliaient des données gaussiennes par $0.964$. L'ajustement ajoute une erreur visible qui lui est propre : un mode léger d'écart-type compris entre $0.25$ et $0.28$, contre environ $0.24$ pour la ligne exacte. Les deux modes ne différant que par leur part des données, cet excès vient de là : les moindres carrés consacrent leurs 17 poids aux régions riches en paires, or seul un cinquième des paires tombe dans le mode léger. Les statistiques de KS le confirment : chaque ligne se situe à quelques centièmes de nouveaux tirages issus des données, et les deux lignes ne sont pas plus éloignées l'une de l'autre.

<!--en:6a1ccf6a-->
Un véritable modèle de diffusion n'ajuste pas chaque niveau séparément : son réseau reçoit le niveau en entrée et partage ses poids entre tous les niveaux (exercice :exref:`ex_mdl-score-matching-diffusion-flow-learned-noise`). La régression, l'échantillonneur et les deux sources d'erreur demeurent identiques.

<!--en:52a214ed-->
### Guidage par la formule de Bayes

<!--en:bf738c32-->
Un échantillonneur associé à $p$ restitue toutes les sortes d'exemples que contient $p$. Bien souvent, nous n'en voulons qu'une seule : les images d'une classe donnée, ou celles qui correspondent à une légende. Le *guidage* oriente l'échantillonneur vers une classe $y$ en modifiant le score qu'il suit. La :numref:`sec_diffusion-images` construit des échantillonneurs guidés et les évalue sur des images. Nous retenons ici les deux faits que notre mélange permet de vérifier à la main : le guidage n'est autre que la formule de Bayes appliquée aux scores, et pour un facteur d'échelle supérieur à un, l'échantillonneur suit des densités qu'aucune distribution de données bruitées ne peut produire.

<!--en:bc1aded3-->
Sur le mélange standardisé à poids égaux, désignons par $y$ « le mode de droite », de sorte que nous souhaitions échantillonner uniquement la classe $\mathcal{N}(m, v_0)$, avec $m = 0.970$ et $v_0 = 0.243^2$. Au niveau de bruit $t$, la formule de Bayes $p_t(\mathbf{x} \mid y) \propto p_t(\mathbf{x})\, p_t(y \mid \mathbf{x})$ devient additive sur les scores, car l'évidence $p(y)$ ne dépend pas de $\mathbf{x}$ :

<!--en:1cd41e75-->
Le score conditionnel est la somme du score inconditionnel et du gradient de la log-probabilité d'un classifieur, et tous les échantillonneurs de cette section fonctionnent tels quels lorsqu'on le leur fournit. Le **guidage par classifieur** (classifier guidance) :cite:`Dhariwal.Nichol.2021` tire le second terme d'un classifieur $p_{\boldsymbol{\phi}}(y \mid \mathbf{x}, t)$ entraîné sur des entrées bruitées et le multiplie par une **échelle de guidage** $\gamma$ :

<!--en:983d47be-->
Pour $\gamma = 1$, on retrouve la formule de Bayes. Pour $\gamma > 1$, le champ guidé est le score d'une densité *inclinée* qui élève la probabilité du classifieur à une certaine puissance. Le **guidage sans classifieur** (classifier-free guidance, CFG) :cite:`Ho.Salimans.2022` lit l':eqref:`eq_mdl-guidance-bayes` de droite à gauche, $\nabla \log p_t(y \mid \mathbf{x}) = \nabla \log p_t(\mathbf{x} \mid y) - \nabla \log p_t(\mathbf{x})$, et se passe ainsi de classifieur : il lui suffit d'un modèle de score conditionnel $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, y)$ et d'un modèle inconditionnel $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing)$, qu'un seul et même réseau peut fournir (:numref:`subsec_diffusion-images-guided`) :

<!--en:0e102b10-->
ce qui s'écrit de façon équivalente $(1 - \gamma)\, \mathbf{s}_\varnothing + \gamma\, \mathbf{s}_y$ et extrapole, lorsque $\gamma > 1$, au-delà du score conditionnel.

<!--en:f38285fc-->
Un fait limite toutefois l'interprétation du régime $\gamma > 1$ : en général, la densité inclinée $\tilde p_t$ n'est la marginale bruitée d'*aucune* distribution propre. En effet, $p_t$ est la loi de $\sqrt{\bar\alpha_t}\, \mathbf{x}_0$ bruitée à l'échelle $\sigma_t$ ; d'après la borne de courbure de l':eqref:`eq_mdl-noised-curvature`, aucune valeur propre de $-\nabla^2 \log p_t$ ne dépasse donc $1/\sigma_t^2$, quelles que soient les données. Élever le classifieur à la puissance $\gamma$ ajoute de la courbure, principalement à mi-chemin entre les classes. Pour notre mélange, la borne y est violée dès que $\gamma > 1 + v_0 v_t/(\sigma_t^2 m^2)$, où $v_t = \bar\alpha_t v_0 + \sigma_t^2$ est la variance d'une classe bruitée (exercice :exref:`ex_mdl-score-matching-diffusion-flow-guided-marginals`). Ce seuil vaut $1.0625$ aux niveaux les plus bruités et $1.09$ en $t = 100$. Pour $\gamma = 3$, la borne n'est respectée que sur une dizaine des mille niveaux, les moins bruités, et pour $\gamma = 10$ sur moins encore.

<!--en:084b533d-->
Pourquoi est-ce important ? Si les densités inclinées étaient les marginales bruitées d'une même distribution propre, une chaîne inverse guidée par leurs scores aboutirait sur cette distribution, comme elle le faisait pour $p$. Ce n'est pas le cas : rien ne nous dit donc d'avance où aboutit une chaîne guidée. Regardons-le expérimentalement. Nous exécutons la chaîne ancestrale de la :numref:`sec_mdl-ddpm-discretized-sde` sur les scores exacts – le score inconditionnel du mélange et le score conditionnel à la classe, celui de l'unique gaussienne $\mathcal{N}(\sqrt{\bar\alpha_t}\, m,\ v_t)$ – combinés selon l':eqref:`eq_mdl-cfg` pour $\gamma \in \{1, 3, 10\}$.

<!--en:5350a944-->
Pour $\gamma = 1$, la chaîne restitue fidèlement la classe : toute la masse se trouve à droite de zéro, là où le mélange inconditionnel n'en plaçait que la moitié, et la moyenne comme l'écart-type approchent à environ $0.01$ près les valeurs exactes $0.970$ et $0.243$. Pour $\gamma = 3$ et $10$, il ne reste plus de masse à transférer d'un mode à l'autre : le guidage déplace alors le mode lui-même, jusqu'à environ $1.03$ puis entre $1.07$ et $1.08$, en l'éloignant de la frontière entre classes. L'écart-type, lui, varie à peine et reste à moins de $5\%$ environ de $0.24$.

<!--en:911bafa3-->
C'est là que se manifeste la violation de la borne. Au niveau propre, huit écarts-types séparent les deux classes et le classifieur est quasi certain : la densité inclinée s'y confond donc avec la classe elle-même, de moyenne $0.970$ quel que soit $\gamma$. Une chaîne qui suivrait les marginales d'un unique processus direct aboutirait sur cette loi. Or, pour $\gamma = 3$ et $10$, la nôtre termine environ $0.06$ et $0.1$ plus à droite, parce que les densités dont elle suit les scores n'appartiennent à aucun processus direct commun. Ce décalage se forme aux niveaux intermédiaires, là où les classes bruitées se chevauchent (exercice :exref:`ex_mdl-score-matching-diffusion-flow-guidance-levels`). Un guidage avec $\gamma > 1$ repousse ainsi les échantillons loin de l'autre classe, au-delà de la position réelle de la classe cible. Une classe réduite à un seul mode gaussien a peu de diversité à perdre ; sur des images, cette perte devient mesurable (:numref:`subsec_diffusion-images-guided`).

<!--en:4baa454f-->
Guidé ou non, chaque échantillonneur de cette section évalue le score un grand nombre de fois parce que ses trajectoires sont courbes. Le corollaire gaussien a montré que même les données les plus simples les incurvent dans l'horloge de DDIM. Nous avions choisi le processus direct pour ses noyaux gaussiens sans jamais nous demander si ses trajectoires étaient faciles à suivre. Quelles trajectoires reliant le bruit aux données sont rectilignes ?

<!--en:30ac03ff-->
## Résumé

<!--en:de6ef577-->
Un score ne nécessite aucune constante de normalisation et, pour des données bruitées, il coïncide avec l'espérance conditionnelle d'une cible connue pour chaque paire d'entraînement, $-\boldsymbol{\epsilon}/\sigma$. Les moindres carrés sur des paires bruitées permettent donc de l'apprendre à partir des seuls échantillons, et leur perte converge vers le plancher de variance a posteriori plutôt que vers zéro. Un seul niveau de bruit ne suffit pas : loin des données, l'ajustement est arbitraire, et la dynamique de Langevin conserve les proportions de son point de départ, laissant près de la moitié de ses échantillons dans un mode qui n'en contient qu'un cinquième. Dès lors qu'on dispose des scores à chaque niveau d'un processus direct, les deux échantillonneurs les plus connus discrétisent des équations que nous avions déjà établies. DDPM correspond à l'EDS à préservation de variance observée à des instants discrets, avec pour perte le score matching par débruitage pondéré par $\sigma_t^2$. DDIM correspond à la méthode d'Euler appliquée à l'EDO de flot de probabilité dans les coordonnées $(\bar\sigma, \bar{\mathbf{x}})$, exacte pour une masse ponctuelle et trop contractive pour des données gaussiennes. Exécuté sur des scores ajustés par moindres carrés à chaque niveau, DDIM a retrouvé les poids $0.8$ et $0.2$ qu'un niveau unique ne pouvait pas restituer. Le guidage n'est autre que la règle de Bayes appliquée aux scores et, pour $\gamma > 1$, il suit des densités dont la courbure est plus prononcée que celle de n'importe quelle densité bruitée.

<!--en:2294243a-->
## Exercices

<!--en:ca210c8e-->
1. [code] **Biais de discrétisation de Langevin.** Pour la cible gaussienne
   $p = \mathcal{N}(0, v)$, l'échantillonneur de Langevin de l':eqref:`eq_mdl-langevin`
   de pas $h$ s'écrit comme la récurrence linéaire
   $x \leftarrow (1 - \tfrac{h}{2v})\, x + \sqrt{h}\, \xi$.
    1. Déterminez les pas pour lesquels la récurrence admet une loi
       stationnaire, calculez sa variance et développez le biais au premier ordre
       en $h$.
    1. Traitez chaque mode du mélange dans la cellule définissant `langevin`
       comme une gaussienne séparée de variance
       $v = 0.25$, et prédisez la valeur stationnaire de $\mathbb{E}[X^2]$ pour
       $h \in \{0.01, 0.1, 0.25, 0.5\}$. Comparez chaque biais prédit à l'erreur-type
       de Monte-Carlo d'une estimation issue de 10 000 chaînes. Exécutez ensuite
       `langevin` pendant 2000 pas pour chacune de ces tailles de pas à partir des
       points initiaux `rng.normal(0.0, 3.0, 10000)` de `warm`. À partir de quelle
       taille de pas l'expérience résout-elle le biais ?
    1. L'algorithme de Langevin ajusté par Metropolis :cite:`Roberts.Tweedie.1996`
       supprime ce biais grâce à un test d'acceptation-rejet qui requiert le rapport
       de densités $p(\mathbf{x}') / p(\mathbf{x})$. Pourquoi un échantillonneur qui ne dispose que
       d'un réseau de score entraîné $\mathbf{s}_{\boldsymbol{\theta}}$ ne peut-il pas appliquer
       ce test directement ?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity`

<!--en:16a83b42-->
1. [code] **Sortir d'un mode par recuit.** Dans la cellule définissant
   `langevin`, les chaînes initialisées dans l'un des modes de
   $0.8\, \mathcal{N}(-2, 0.5^2) + 0.2\, \mathcal{N}(2, 0.5^2)$ y restent piégées,
   et l'initialisation étalée laisse près de la moitié de la masse à droite. La dynamique
   de Langevin recuite exécute d'abord l'échantillonneur sur des densités lissées $p_\sigma$,
   ici le mélange dont les composantes ont pour variance $0.25 + \sigma^2$, le long de la
   suite décroissante de niveaux de bruit $\sigma = 2, 1, 0.5, 0.25, 0.1, 0$.
    1. À poids égaux, $p_\sigma$ ne présente aucune vallée pour $\sigma \ge 1.94$, comme
       l'a établi le texte. Avec les poids $0.8$ et $0.2$, la vallée se referme
       plus tôt. Comptez les changements de signe de `mixture_score` avec
       `ws=(0.8, 0.2)` sur une grille fine afin de trouver le plus petit $\sigma$ dépourvu
       de vallée. Quels niveaux de la suite n'ont pas de vallée ?
    1. Exécutez $300$ pas de `langevin` à chaque niveau de la suite, en passant
       la variance des composantes $0.25 + \sigma^2$ comme argument `var`, pour 10 000 chaînes
       initialisées en $-2$ puis pour 10 000 chaînes initialisées en $+2$. Effectuez l'expérience
       une première fois avec le pas fixe $h = 0.01$ et une seconde fois avec
       $h = 0.04\, (0.25 + \sigma^2)$, qui vaut $0.01$ en $\sigma = 0$.
       Indiquez la fraction de chaînes vérifiant $X > 0$ à la fin de chacune des
       quatre exécutions. Quelle règle de pas oublie l'état initial ? Sa fraction s'approche
       de la cible $0.2$ sans l'atteindre tout à fait. Calculez la masse de
       $p_\sigma$ à droite de zéro à chaque niveau et précisez à quel niveau
       les proportions se sont figées.
    1. :citet:`song2019generative` mettent à l'échelle le pas de chaque niveau par
       $\sigma^2$. Utilisez le facteur de contraction de la récurrence linéaire de
       l'exercice :exref:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity`
       pour expliquer pourquoi le pas fixe échoue aux grands niveaux de bruit.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-annealing`

<!--en:73e4404d-->
1. [code] **Le plancher du risque de Bayes.** ● La cellule qui ajuste `w_ls` affiche
   l'erreur quadratique moyenne de l'ajustement et celle du score exact, toutes deux moyennées sur
   les mêmes 16 384 paires bruitées, ainsi que le plancher théorique calculé par quadrature.
    1. Le texte déduit le plancher de l':eqref:`eq_mdl-dsm-floor`, le risque de Bayes
       de la régression, à partir du lemme pris en $\mathbf{v} = \mathbf{0}$. Utilisez
       la formule de Tweedie (:eqref:`eq_mdl-tweedie`) pour montrer qu'il vaut également
       $\mathbb{E}\, \operatorname{tr} \textrm{Cov}[\mathbf{x} \mid \tilde{\mathbf{x}}] / \sigma^4$,
       et vérifiez que les deux expressions coïncident lorsque
       $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, v \mathbf{I})$. Comment se comporte ce
       plancher lorsque $\sigma \to 0$ pour des données admettant une densité lisse, et qu'en est-il
       pour un jeu d'entraînement constitué de $n$ points distincts ? Que renvoie le débruiteur
       optimal du jeu d'entraînement à cette limite ?
    1. La moyenne affichée pour le score exact ne coïncide pas exactement avec le plancher. Calculez son erreur-type
       de deux manières : à partir des 16 384 erreurs quadratiques par paire comme si elles étaient
       indépendantes, puis à partir des 4096 moyennes calculées sur les quatre copies bruitées
       de chaque point propre. Pourquoi ces deux valeurs diffèrent-elles, et laquelle s'accorde avec
       `errs.std()`, l'écart-type sur vingt tirages indépendants affiché par
       le texte ? La valeur affichée est-elle compatible avec le plancher théorique
       de la population ? Expliquez ensuite pourquoi l'ajustement et le score exact, évalués sur les
       mêmes paires, diffèrent l'un de l'autre de bien moins que cette erreur-type.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor`

<!--en:f6fde0c2-->
1. **Pondérations à travers les niveaux de bruit.** ● Considérez la VP-SDE dotée du calendrier
   linéaire $\beta(t) = \beta_{\min} + t\, (\beta_{\max} - \beta_{\min})$ sur
   $[0, 1]$, avec $\beta_{\min} = 0.1$ et $\beta_{\max} = 20$, de sorte que
   $\bar{\alpha}(t) = \exp\big(-\beta_{\min} t - \tfrac12 (\beta_{\max} - \beta_{\min}) t^2\big)$
   et $\sigma_t^2 = 1 - \bar{\alpha}(t)$. Supposons que les données dans $\mathbb{R}^d$
   admettent une densité lisse et que $\mathbb{E} \| \nabla \log p_t \|^2$
   reste bornée lorsque $t \to 0$. Notons $R(t)$ le risque de Bayes de la
   perte DSM conditionnée par le bruit de l':eqref:`eq_mdl-ncsm-loss` au niveau $t$, c'est-à-dire le
   plancher de l':eqref:`eq_mdl-dsm-floor` où $\sigma_t$ remplace $\sigma$.
    1. Montrez que $R(t) \approx d / (\beta_{\min} t)$ lorsque $t \to 0$.
    1. Déterminez le comportement de $w(t)\, R(t)$ lorsque $t \to 0$ pour $w = 1$, pour
       la pondération de DDPM $w = \sigma_t^2$, et pour la pondération de vraisemblance
       $w = g^2 = \beta(t)$. Pour quelles pondérations l'intégrale
       $\int_0^1 w(t)\, R(t)\, dt$ est-elle finie, et quels niveaux de bruit
       chaque pondération privilégie-t-elle ?
    1. L'entraînement tire $t$ uniformément sur $[\varepsilon, 1]$. Pour la pondération
       de vraisemblance, montrez que le moment d'ordre deux de $w(t)\, R(t)$ sous ce
       tirage croît comme $1/\varepsilon$.
       :citet:`Song.Durkan.Murray.ea.2021` (section 5.1) tirent plutôt $t$ selon
       la densité proportionnelle à $\beta(t) / \sigma_t^2$ sur
       $[\varepsilon, 1]$ et multiplient le terme DSM au niveau tiré par
       $c\, \sigma_t^2$, avec la constante
       $c = \tfrac{1}{1 - \varepsilon} \int_\varepsilon^1 \beta(r) / \sigma_r^2\, dr$.
       Montrez que cet estimateur est sans biais pour la perte pondérée par la vraisemblance
       et que sa valeur à l'optimum, $c\, \sigma_t^2\, R(t)$, reste
       bornée lorsque $t \to 0$.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-weightings`

<!--en:5a8efb9c-->
1. [code] **Guidage selon le niveau de bruit.** ● Dans la cellule définissant
   `cfg_sample`, faire passer $\gamma$ de $1$ à $10$ déplace la moyenne des
   échantillons guidés d'environ $0.97$ jusqu'à une valeur comprise entre $1.07$ et $1.08$.
    1. Le texte affirme qu'au niveau non bruité, la densité inclinée coïncide avec la
       classe elle-même. Vérifiez-le. Au dernier niveau de la chaîne, $t = 0$ dans
       `cfg_sample`, la probabilité a posteriori de la classe du mode de droite est une fonction
       logistique de $x$. Écrivez-la et calculez par quadrature la moyenne de la
       densité inclinée proportionnelle à $p_t(x)\, p_t(y \mid x)^{\gamma}$ à
       ce niveau pour $\gamma \in \{1, 3, 10\}$. À quelle distance de $m$ se situe chaque moyenne,
       et à quelle distance se situent les moyennes affichées ?
    1. Modifiez `cfg_sample` afin d'utiliser $\gamma = 10$ uniquement sur les pas
       $t \ge 500$, uniquement sur $200 \le t < 500$, ou uniquement sur $t < 200$, et
       $\gamma = 1$ sur les autres. Quelle plage de niveaux de bruit produit le
       décalage ? Reliez votre réponse à la séparation
       $\sqrt{\bar{\alpha}_t}\, m / \sqrt{v_t}$ entre les deux classes bruitées,
       où $m$ et $v_0$ correspondent aux variables `m` et `v0`, et
       $v_t = \bar{\alpha}_t\, v_0 + 1 - \bar{\alpha}_t$ est la variance bruitée
       de chaque composante, soit la variable `v` de `cfg_sample`.
    1. :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` constatent sur des modèles d'images que
       le guidage est néfaste à fort niveau de bruit, largement superflu à faible
       niveau de bruit et bénéfique entre les deux. Quels aspects de ce comportement
       l'exemple unidimensionnel reproduit-il, et lesquels ne peut-il pas
       illustrer ?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-guidance-levels`

<!--en:ca7f414d-->
1. **Densités guidées et marginales bruitées.** ● Le champ guidé
   de l':eqref:`eq_mdl-cfg` pour $\gamma > 1$ est le score de la densité inclinée
   $\tilde{p}_t(\mathbf{x}) \propto p_t(\mathbf{x})\, p_t(y \mid \mathbf{x})^{\gamma}$.
   Appelons marginale bruitée au niveau $t$ toute densité qui est la loi de
   $\sqrt{\bar{\alpha}_t}\, \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}$,
   avec $\sigma_t^2 = 1 - \bar{\alpha}_t$, pour une certaine loi propre de
   $\mathbf{x}_0$.
    1. Appliquez l':eqref:`eq_mdl-noised-curvature` à la variable propre
       $\sqrt{\bar{\alpha}_t}\, \mathbf{x}_0$ pour montrer qu'une marginale bruitée
       $p_t$ vérifie

       $$\nabla^2 \log p_t(\mathbf{x}) = -\frac{\mathbf{I}}{\sigma_t^2} + \frac{\bar{\alpha}_t}{\sigma_t^4} \textrm{Cov}\left[ \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x} \right].$$

       Déduisez-en qu'aucune valeur propre de $-\nabla^2 \log p_t$ ne dépasse
       $1 / \sigma_t^2$, quelle que soit la distribution propre.
    1. Dans `cfg_sample`, les deux classes bruitées sont
       $\mathcal{N}(\pm \sqrt{\bar{\alpha}_t}\, m, v_t)$, où $m$ et $v_0$
       désignent les variables `m` et `v0`, et
       $v_t = \bar{\alpha}_t\, v_0 + \sigma_t^2$ est la variance bruitée
       des composantes. L'étiquette $y$ désigne la classe de droite. Montrez que
       $-(\log \tilde{p}_t)''(x) = 1/v_t + (\gamma - 1)\, a_t^2\, \varsigma(a_t x)\, (1 - \varsigma(a_t x))$,
       où $a_t = 2 \sqrt{\bar{\alpha}_t}\, m / v_t$ et
       $\varsigma(u) = 1 / (1 + e^{-u})$ est la fonction logistique.
    1. Trouvez le plus petit $\gamma$ pour lequel $\tilde{p}_t$ viole la borne de
       (a) en un certain point $x$. Évaluez-le aux niveaux $t = 0$, $100$ et $500$ de
       `alpha_bar`, et déterminez sa limite lorsque $t \to N$. Qu'indiquent ces valeurs
       quant aux densités suivies par la chaîne de `cfg_sample` pour
       $\gamma = 3$ ?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-guided-marginals`

<!--en:3eeb069e-->
1. **Erreur de score et vraisemblance.** ●● Avec la pondération de vraisemblance
   $w = g^2$, la perte de score en population majore la divergence de Kullback-Leibler
   des données vers le modèle, selon le théorème 1 établi par
   :citet:`Song.Durkan.Murray.ea.2021`. Cet article démontre la borne à l'aide de mesures
   sur l'espace des trajectoires ; le présent exercice l'établit à partir de l'équation de Fokker-Planck de
   la :numref:`sec_mdl-fokker-planck`, en suivant
   :citet:`Lu.Zheng.Bao.ea.2022`, qui empruntent cette voie pour l'EDS (leur
   proposition C.1) et pour l'EDO de flot de probabilité (leur théorème 3.1).
   Soit l'EDS directe
   $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{W}$ de
   marginales $p_t$ sur $[0, T]$. En temps inversé $\bar t = T - t$, le retournement
   exact et le modèle s'écrivent

   $$\begin{aligned}d\mathbf{x} &= \left[ -\mathbf{f} + g^2\, \nabla \log p_t \right] d\bar t + g\, d\mathbf{B}_{\bar t}, \\ d\mathbf{x} &= \left[ -\mathbf{f} + g^2\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t) \right] d\bar t + g\, d\mathbf{B}_{\bar t},\end{aligned}$$

   évalués en $t = T - \bar t$. La première équation a pour marginales $p_t$ ; la seconde,
   initialisée selon une loi a priori $\pi$ en $\bar t = 0$, a pour marginales $q_t$. Supposons que
   toutes les densités soient lisses et strictement positives, et décroissent assez vite pour autoriser chaque
   intégration par parties.
    1. Écrivez les deux équations de Fokker-Planck en $\bar t$ sous la forme
       $\partial_{\bar t} \rho = -\nabla \cdot (\rho\, \mathbf{u})$ et identifiez
       les vitesses $\mathbf{u}_p$ et $\mathbf{u}_q$.
    1. Montrez que
       $\frac{d}{d\bar t} D_{\textrm{KL}}(p_t \,\|\, q_t) = \mathbb{E}_{p_t}\left[ (\mathbf{u}_p - \mathbf{u}_q)^\top \nabla \log (p_t / q_t) \right]$.
    1. Majorez le membre de droite par
       $\tfrac12 g^2\, \mathbb{E}_{p_t} \| \mathbf{s}_{\boldsymbol{\theta}} - \nabla \log p_t \|^2$,
       intégrez par rapport à $\bar t$ et obtenez

       $$\begin{aligned}D_{\textrm{KL}}(p_0 \,\|\, q_0) &\le D_{\textrm{KL}}(p_T \,\|\, \pi) \\ &\quad + \frac12 \int_0^T g(t)^2\, \mathbb{E}_{p_t} \left\| \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t) - \nabla \log p_t(\mathbf{x}) \right\|^2 dt.\end{aligned}$$

       Sous quelle condition sur $q_t$ la borne sur la dérivée est-elle atteinte ?
    1. Reprenez (a) et (b) pour l'EDO de flot de probabilité où
       $\mathbf{s}_{\boldsymbol{\theta}}$ remplace le score. Quel terme
       ayant rendu (c) possible fait désormais défaut, et pourquoi la perte de score ne suffit-elle plus
       à elle seule à majorer $D_{\textrm{KL}}(p_0 \,\|\, q_0)$ ?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-likelihood-bound`

<!--en:eef13283-->
1. [extended] **Prédiction apprise du bruit.** ●● La cellule définissant
   `fit_eps` apprend la prédiction du bruit à l'aide de 17 caractéristiques fixes et d'un
   ajustement distinct à chacun des $50$ niveaux. Un modèle de diffusion emploie un unique réseau pour
   tous les niveaux. Construisez-le sur les mêmes données, les tirages `draw(size)` du
   mélange standardisé asymétrique, avec le calendrier de bruit `beta` et
   `alpha_bar` de DDPM.
    1. Dans le framework de votre onglet, entraînez un réseau de prédiction de bruit
       $\epsilon_{\boldsymbol{\theta}}(x_t, t)$ prenant en entrée $(x_t, t/1000)$ et comportant
       deux couches cachées de $64$ unités tanh, avec l'optimiseur Adam au taux d'apprentissage
       $3\times10^{-3}$ pendant 4000 pas sur des lots de $256$ nouveaux tirages, pour
       la perte simple où $t$ est tiré uniformément parmi les 1000 niveaux. Calculez la
       racine de la moyenne quadratique de son erreur par rapport à la prédiction exacte du bruit
       `eps_hat(xt, a, ws)` sur des échantillons de $p_t$ à plusieurs niveaux $t$, et faites
       de même pour les caractéristiques ajustées du texte aux niveaux pour lesquels elles ont été
       ajustées. Où chacune des deux erreurs est-elle la plus élevée ?
    1. Échantillonnez avec `ddim` à partir du bruit `z` pour $K = 10$ et $K = 50$, ainsi
       qu'avec le pas ancestral de la :numref:`sec_mdl-ddpm-discretized-sde`,
       c'est-à-dire la boucle de `cfg_sample` en remplaçant le score guidé par le score du
       réseau. Comparez chaque jeu d'échantillons à `x_exact`, `x_fit` et
       `x_true` selon la masse du mode minoritaire, la largeur des deux modes
       et `ks`. Quel échantillonneur est le plus sensible à l'erreur de (a), et à
       quel pas de cet échantillonneur l'erreur s'introduit-elle ?
    1. Réentraînez le réseau avec les poids par niveau correspondant à $w = 1$ et à
       la pondération de vraisemblance $w = \beta$, autrement dit en multipliant la perte de bruit au
       niveau $t$ par $w(t) / (1 - \bar{\alpha}_t)$, puis reprenez (a)
       et (b). L'exercice :exref:`ex_mdl-score-matching-diffusion-flow-weightings`
       prédit quels niveaux chaque pondération favorise : les erreurs observées concordent-elles ?

   Le rendu attendu consiste en un tableau regroupant les statistiques de (b) pour chaque pondération et
   chaque échantillonneur, accompagné d'un tracé de l'erreur de (a) en fonction de $t$.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-learned-noise`

<!--en:796c9793-->
[Discussions](https://d2l.discourse.group/t/36840)

<!--en:4c36f03c-->
Score matching par débruitage et modèles de diffusion fondés sur le score<br>**théorèmes de Hyvärinen et de Vincent · formule de Tweedie · mélange de Langevin · DDPM et DDIM · guidage sans classifieur**

<!--en:85a36436-->
::: {.slide title="Comment apprendre un champ de score impossible à évaluer ?"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:41e3fbf0-->
Les deux processus génératifs inverses, l'EDS à rebours en temps d'Anderson et l'EDO de flot de probabilité, ne requièrent qu'une seule quantité inconnue : le score $\nabla_{\mathbf{x}}\log p_t(\mathbf{x})$ de la distribution des données bruitées.

<!--en:d193abc5-->
- **Pourquoi le maximum de vraisemblance bloque sur les modèles à base d'énergie :** paramétrer une densité souple $p_{\boldsymbol{\theta}}(\mathbf{x}) = \frac{e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}}{Z_{\boldsymbol{\theta}}}$ exige la constante de normalisation $Z_{\boldsymbol{\theta}} = \int_{\mathbb{R}^d} e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\,d\mathbf{x}$, incalculable en grande dimension.

<!--en:d70a001b-->
- **Le score élimine la constante de normalisation :** dériver $\log p_{\boldsymbol{\theta}}(\mathbf{x})$ par rapport à l'**état $\mathbf{x}$** annule $\log Z_{\boldsymbol{\theta}}$ :
  $$\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) = \nabla_{\mathbf{x}}\log p_{\boldsymbol{\theta}}(\mathbf{x}) = -\nabla_{\mathbf{x}}E_{\boldsymbol{\theta}}(\mathbf{x})$$

<!--en:7bcc9184-->
- **Le paradoxe de l'entraînement :** l'objectif de **score matching explicite (ESM)** s'écrit $J_{\text{ESM}}(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{\mathbf{x}\sim p}\big[\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) - \nabla\log p(\mathbf{x})\|^2\big]$, mais seuls $n = 4{,}096$ échantillons $\mathbf{x}_i \sim p$ sont disponibles et $\nabla\log p(\mathbf{x}_i)$ ne peut être évalué en aucun point.

<!--en:704030a0-->
::: {.slide title="Score matching implicite : intégration par parties"}

<!--en:fefa6f64-->
[Identité de Hyvärinen (2005)]{.kicker}

<!--en:c7792de2-->
Développer le carré dans $J_{\text{ESM}}(\boldsymbol{\theta})$ et intégrer par parties le terme croisé $-\int \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \cdot (\nabla\log p(\mathbf{x}))\,p(\mathbf{x})\,d\mathbf{x} = -\int \mathbf{s}_{\boldsymbol{\theta}} \cdot \nabla p\,d\mathbf{x}$ transfère la dérivée de la densité inconnue $p$ vers le réseau $\mathbf{s}_{\boldsymbol{\theta}}$ :

<!--en:9d533eba-->
- **Mécanisme géométrique :** minimiser $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) < 0$ crée un **puits** convergent ($\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}$ négatif) sur les échantillons observés, tandis que la pénalité quadratique $\frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2$ empêche ce puits de devenir infiniment raide.

<!--en:6c9350e5-->
- **Goulet d'étranglement calculatoire :** évaluer la divergence $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \operatorname{tr}(\partial\mathbf{s}_{\boldsymbol{\theta}}/\partial\mathbf{x})$ exige $d$ passes arrière par exemple d'entraînement (des millions de passes par image).

<!--en:8770c1e8-->
::: {.slide title="Vérifier le score matching implicite sur une gaussienne 1D"}

<!--en:a7f9a231-->
[Vérification élémentaire]{.kicker}

<!--en:702bf32a-->
Pour des données $x \sim \mathcal{N}(0, v)$ et le modèle linéaire $s_w(x) = -x/w$, l'objectif implicite vaut $J(w) = \mathbb{E}[\frac{1}{2}s_w^2 + s_w'] = \frac{v}{2w^2} - \frac{1}{w}$, dont la dérivée $-\frac{v}{w^3} + \frac{1}{w^2} = 0$ retrouve $w = v$ à partir des seuls échantillons :

<!--en:d5c3d4c9-->
::: {.slide title="Lemme de régression : les moindres carrés estiment E[Y | X]"}

<!--en:509d03bc-->
[Identité fondamentale]{.kicker}

<!--en:08c77b39-->
Pour tout couple $(X, Y)$ d'espérance conditionnelle $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$, l'espérance itérée élimine le terme croisé :

<!--en:b989c76b-->
- **Conséquence sans calcul de trace :** régresser $\mathbf{v}(X)$ sur une cible bruitée $Y$ par échantillon possède **exactement les mêmes gradients et le même minimiseur** qu'une régression sur la moyenne conditionnelle incalculable $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$.

<!--en:1798ab3b-->
::: {.slide title="Score matching par débruitage et théorème de Vincent"}

<!--en:8efde7a9-->
[Apprentissage du score sans trace]{.kicker}

<!--en:757be9c9-->
Chaque échantillon propre $\mathbf{x} \sim p$ est perturbé par un bruit gaussien d'échelle $\sigma$ : $\tilde{\mathbf{x}} = \mathbf{x} + \sigma\boldsymbol{\epsilon}$ ($\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$), soit $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) = \mathcal{N}(\tilde{\mathbf{x}}; \mathbf{x}, \sigma^2\mathbf{I})$. Si le score marginal $\nabla\log p_\sigma(\tilde{\mathbf{x}})$ est inconnu, le **score conditionnel** est connu sous forme fermée pour chaque paire d'entraînement :

<!--en:48df4255-->
- **Identité de Vincent (score marginal = moyenne a posteriori des scores conditionnels) :** par la formule de Bayes,
  $$\mathbb{E}\!\left[\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) \,\middle|\, \tilde{\mathbf{x}}\right] = \int \frac{\nabla_{\tilde{\mathbf{x}}}p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}\frac{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})p(\mathbf{x})}{p_\sigma(\tilde{\mathbf{x}})}\,d\mathbf{x} = \frac{\nabla_{\tilde{\mathbf{x}}}\int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})p(\mathbf{x})\,d\mathbf{x}}{p_\sigma(\tilde{\mathbf{x}})} = \nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}})$$

<!--en:cfabf417-->
- **Théorème (Vincent, 2011) :** d'après le lemme de régression, la perte de **score matching par débruitage (DSM)**
  $$J_{\text{DSM}}(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{\mathbf{x}, \boldsymbol{\epsilon}}\!\left[\left\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x} + \sigma\boldsymbol{\epsilon}) + \frac{\boldsymbol{\epsilon}}{\sigma}\right\|^2\right] = \frac{1}{2}\mathbb{E}_{\tilde{\mathbf{x}} \sim p_\sigma}\!\left[\left\|\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) - \nabla\log p_\sigma(\tilde{\mathbf{x}})\right\|^2\right] + C$$
  apprend $\nabla\log p_\sigma$ par moindres carrés ordinaires **sans aucune trace jacobienne**.

<!--en:8dac1ee7-->
::: {.slide title="Formule de Tweedie et plancher non nul de la perte DSM"}

<!--en:45f2af35-->
[Débruitage optimal]{.kicker}

<!--en:667f5262-->
Réarranger l'identité de Vincent $\nabla\log p_\sigma(\tilde{\mathbf{x}}) = \mathbb{E}\!\left[\frac{\mathbf{x} - \tilde{\mathbf{x}}}{\sigma^2} \,\middle|\, \tilde{\mathbf{x}}\right]$ fournit la **formule de Tweedie** pour l'estimateur MMSE du point propre $\hat{\mathbf{x}}_0(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}]$ :

<!--en:e817eb86-->
- **Formule de Tweedie :**
  $$\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\,\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}})$$

<!--en:29737b0b-->
- **Prédiction du bruit ($\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$) :** paramétrer $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})/\sigma$ rend le score matching identique à la prédiction du bruit ajouté $\boldsymbol{\epsilon}$.

<!--en:868b1f4c-->
- **Plancher irréductible de la perte DSM ($2J_{\text{DSM}}^\star$) :** poser $\mathbf{v} = \mathbf{0}$ dans le lemme de régression donne :
  $$\mathbb{E}\!\left[\left\|-\frac{\boldsymbol{\epsilon}}{\sigma} - \nabla\log p_\sigma(\tilde{\mathbf{x}})\right\|^2\right] = \frac{d}{\sigma^2} - \mathbb{E}_{p_\sigma}\|\nabla\log p_\sigma\|^2$$

<!--en:5b022c88-->
::: {.slide title="Vérifier le plancher DSM et la borne de courbure"}

<!--en:66fbf18e-->
[Cas gaussien et courbure]{.kicker}

<!--en:d264d32b-->
Pour des données gaussiennes $x \sim \mathcal{N}(0, v)$ avec $v = 1$ et un bruit $\sigma = 0.5$, la marginale bruitée est $p_\sigma = \mathcal{N}(0, 1.25)$, le débruiteur optimal de Tweedie contracte par $\frac{v}{v+\sigma^2}\tilde{x} = 0.8\,\tilde{x}$, et le plancher irréductible d'erreur quadratique moyenne vaut $\frac{1}{\sigma^2} - \frac{1}{v+\sigma^2} = 4 - 0.8 = 3.2 > 0$ :

<!--en:b2e6ec1f-->
**Borne de courbure de toute densité bruitée :** dériver une seconde fois la formule de Tweedie par rapport à $\tilde{\mathbf{x}}$ démontre :
$$\nabla^2\log p_\sigma(\tilde{\mathbf{x}}) = -\frac{\mathbf{I}}{\sigma^2} + \frac{1}{\sigma^4}\operatorname{Cov}[\mathbf{x} \mid \tilde{\mathbf{x}}] \quad \Longrightarrow \quad -\nabla^2\log p_\sigma(\tilde{\mathbf{x}}) \preceq \frac{1}{\sigma^2}\mathbf{I}$$
Aucun pic d'une densité lissée à l'échelle $\sigma$ ne peut présenter une courbure plus forte que le noyau gaussien $\mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$ qui l'a lissée.

<!--en:952b36b0-->
::: {.slide title="Ajuster un score bimodal courbe par moindres carrés"}

<!--en:e18bfdaf-->
[Expérience sur mélange 1D]{.kicker}

<!--en:52594469-->
Sur $4{,}096$ tirages de $p = \frac{1}{2}\mathcal{N}(-2, 0.5^2) + \frac{1}{2}\mathcal{N}(2, 0.5^2)$ bruités quatre fois chacun à $\sigma = 0.5$ ($16{,}384$ paires), l'ajustement de 17 fonctions de base fixes par `np.linalg.lstsq` sur $y = -\epsilon/\sigma$ reconstitue le score exact $4\tanh(4\tilde{x}) - 2\tilde{x}$ :

<!--en:9eb9eec6-->
::: {.slide title="Ajuster un score bimodal courbe par moindres carrés (suite)"}

<!--en:e18bfdaf-2-->
[Expérience sur mélange 1D]{.kicker}

<!--en:61a64320-->
Bien que le nuage des cibles $-\epsilon/\sigma$ se disperse verticalement avec une variance $\approx 2.11$ (le plancher théorique), sa moyenne conditionnelle coïncide avec la courbe exacte du score, et l'ajustement par moindres carrés atteint un excès de risque de seulement $0.01$.

<!--en:1cbd73c5-->
::: {.slide title="Risque d'extrapolation hors du support des paires d'entraînement"}

<!--en:ea196aad-->
[Variance hors support]{.kicker}

<!--en:45131209-->
Répéter l'ajustement par moindres carrés sur 20 tirages indépendants des données et du bruit met en évidence une limite fondamentale du score matching à un seul niveau :

<!--en:90684651-->
- **Précis à l'intérieur du support ($x = 1$) :** là où les paires bruitées abondent, les 20 ajustements restent à $\pm 0.2$ du vrai score $+2.0$.

<!--en:4aabbecc-->
- **Arbitraire dans les queues lointaines ($x = 8$) :** comme aucune paire d'entraînement ne tombe au-delà de $|\tilde{x}| \approx 5$, la perte de régression n'exerce aucun contrôle en $x = 8$ ; le score ajusté oscille sur plusieurs dizaines d'unités et change même de signe (pointant *à l'opposé* des données).

<!--en:0eb40958-->
::: {.slide title="Échantillonner avec un seul score : dynamique de Langevin"}

<!--en:3d8de7e6-->
[MCMC guidé par le score]{.kicker}

<!--en:b9dd1749-->
Étant donné un champ de score $\nabla\log p(\mathbf{x})$ à un unique niveau de bruit, la **dynamique de Langevin** remonte la log-densité tout en injectant un bruit brownien unitaire qui évite l'effondrement sur un mode :

<!--en:343e4161-->
- **Proposition ($p$ est la distribution stationnaire) :** substituer la dérive $\mathbf{b} = \frac{1}{2}\nabla\log p$, la diffusion unitaire $g = 1$ et $q_t = p$ dans l'équation de Fokker-Planck donne :
  $$\partial_t q_t = -\nabla \cdot \left(\frac{1}{2}p\,\nabla\log p\right) + \frac{1}{2}\Delta p = -\frac{1}{2}\nabla\cdot(\nabla p) + \frac{1}{2}\Delta p = 0$$

<!--en:9989a89b-->
- **Biais de variance dû au pas de temps :** sur $p = \mathcal{N}(0, v)$, la récurrence discrète $x_{k+1} = (1 - \frac{h}{2v})x_k + \sqrt{h}\xi_k$ admet pour variance stationnaire $V = \frac{v}{1 - h/(4v)} \approx v + \frac{h}{4}$, surestimant la vraie variance en $O(h)$.

<!--en:77ddc27c-->
::: {.slide title="Pourquoi Langevin à un seul niveau échoue sur des données multimodales"}

<!--en:7ea3c2a9-->
[Goulet d'étranglement du mélange entre modes]{.kicker}

<!--en:60f90a36-->
Que se passe-t-il lorsqu'on exécute $10{,}000$ chaînes de Langevin pendant $2{,}000$ pas ($h = 0.01$) avec le **score exact** du mélange asymétrique $p = 0.8\,\mathcal{N}(-2, 0.5^2) + 0.2\,\mathcal{N}(2, 0.5^2)$ ?

<!--en:095426d4-->
- **Piégeage exponentiel par la vallée :** franchir la vallée de faible densité autour de $x = 0$ à contre-courant de la dérive de rappel requiert une suite exponentiellement rare d'impulsions de bruit ($0.5\%$ de taux de sortie du mode lourd, $2$–$2.5\%$ du mode léger ; la relaxation du mélange prend $\sim 67{,}000$ pas).

<!--en:8f6c5281-->
- **Proportions erronées entre modes ($0.48$ contre $0.20$) :** les chaînes issues d'une loi initiale symétrique $\mathcal{N}(0, 3^2)$ glissent simplement vers le mode le plus proche et y restent piégées, conservant la répartition initiale $50/50$ au lieu des poids $80/20$ des données.

<!--en:5f9ddf53-->
::: {.slide title="Comment un bruit multi-échelle résout les trois défaillances"}

<!--en:2cbc2217-->
[Score matching conditionné par le bruit]{.kicker}

<!--en:7248639d-->
Entraîner un unique réseau de score conditionné par le temps $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ sur un continuum de niveaux de bruitage gaussien $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}$ corrige les trois défauts du score matching à un seul niveau :

<!--en:5b61374d-->
1. **Absence de région vide à fort bruit :** pour un grand $\sigma_t$, la densité bruitée remplit tout l'espace où démarre l'échantillonneur.

<!--en:77f5f2bb-->
2. **Disparition de la barrière ($\sigma \ge 1.94$) :** dès que la variance par composante vérifie $0.25 + \sigma^2 \ge \mu^2 = 4$, la vallée bimodale laisse place à une unique courbe en cloche unimodale.

<!--en:65af7374-->
3. **Proportions exactes entre modes :** lorsque le bruit décroît au cours de l'échantillonnage inverse, la ligne de partage du score aux niveaux intermédiaires $\sigma_t$ répartit les particules exactement selon les poids du mélange $(0.8, 0.2)$.

<!--en:295c4ca9-->
::: {.slide title="Perte DSM conditionnée par le bruit et pondérations des niveaux"}

<!--en:c73ccb7c-->
[Entraînement sur tous les niveaux]{.kicker}

<!--en:d6533f4c-->
Moyenne de la perte DSM sur les niveaux de bruit $t \sim \mathcal{U}[\varepsilon, T]$ avec une fonction de pondération $w(t) > 0$ :

<!--en:9c6ed8c2-->
- **Trois schémas de pondération :** sans poids $w(t) = 1$, le plancher explose en $d/\sigma_t^2$ ; la perte **DDPM simple** $w(t) = \sigma_t^2$ égalise le plancher à $d = O(1)$ sur tous les niveaux ($\tfrac12\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}\|^2$) ; la pondération de **vraisemblance** $w(t) = g(t)^2$ borne la divergence KL de l'EDS inverse.

<!--en:5795d9e0-->
::: {.slide title="DDPM est l'EDS à préservation de variance en temps discret"}

<!--en:94d4e0b3-->
[Relier discret et continu]{.kicker}

<!--en:f1fb2243-->
Le **modèle probabiliste de diffusion par débruitage (DDPM)** exécute une chaîne de Markov de $N = 1000$ étapes suivant un calendrier $\beta_1, \ldots, \beta_N \in [10^{-4}, 0.02]$ :

<!--en:00a0dbb3-->
- **Transition exacte de l'EDS-VP :** chaque pas de DDPM est une transition *exacte* de l'EDS-VP $d\mathbf{X} = -\frac{1}{2}\beta(s)\mathbf{X}\,ds + \sqrt{\beta(s)}\,d\mathbf{W}$ sur un intervalle vérifiant $\int \beta(s)\,ds = -\log(1 - \beta_t) \approx \beta_t$.

<!--en:deeeb2d8-->
- **Saut direct vers n'importe quel niveau :** l'entraînement ne simule jamais les 1000 étapes de la chaîne ; il tire directement $\mathbf{x}_t$ à partir de $\mathbf{x}_0$ en temps $O(1)$, tandis que le rapport bruit sur signal $\bar{\sigma}_t = \sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$ croît de $0.01$ à $157$.

<!--en:423f39bb-->
::: {.slide title="Perte simple de DDPM et échantillonneur ancestral d'EDS inverse"}

<!--en:14d08712-->
[Prédiction du bruit et échantillonnage]{.kicker}

<!--en:015aed61-->
Paramétrer le modèle de score par un réseau de prédiction du bruit $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) / \sigma_t$ ($\sigma_t = \sqrt{1 - \bar{\alpha}_t}$) unifie l'entraînement et l'échantillonnage DDPM avec les EDS fondées sur le score :

<!--en:49ce4262-->
- **Perte DDPM « prédire le bruit » :** substituer $\mathbf{s}_{\boldsymbol{\theta}} = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}/\sigma_t$ dans la perte DSM conditionnée par le bruit avec le poids $w(t) = \sigma_t^2 = 1 - \bar{\alpha}_t$ élimine le facteur $1/\sigma_t^2$ :
  $$\frac{1}{2}\sigma_t^2\left\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \frac{\boldsymbol{\epsilon}}{\sigma_t}\right\|^2 = \frac{1}{2}\left\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right\|^2$$

<!--en:4b3d0aff-->
- **Échantillonnage ancestral comme schéma d'Euler-Maruyama inverse :** descendre de $t = N$ à $1$ via
  $$\mathbf{x}_{t-1} = \frac{\mathbf{x}_t + \beta_t\,\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)}{\sqrt{1 - \beta_t}} + \sqrt{\beta_t}\,\boldsymbol{\xi}_t \approx \mathbf{x}_t + \left(\frac{1}{2}\beta_t\mathbf{x}_t + \beta_t\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right) + \sqrt{\beta_t}\,\boldsymbol{\xi}_t$$
  correspond au premier ordre en $\beta_t$ à la discrétisation d'Euler-Maruyama de l'EDS-VP inverse d'Anderson ($1{,}000$ évaluations du réseau par échantillon généré).

<!--en:59523ac5-->
::: {.slide title="DDIM : échantillonnage déterministe rapide par Euler explicite"}

<!--en:cf502968-->
[Sauter des niveaux via l'EDO de flot]{.kicker}

<!--en:1466e929-->
**DDIM** prédit $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}_{\boldsymbol{\theta}})/\sqrt{\bar{\alpha}_t}$ et saute directement à un niveau antérieur $t' < t$. Dans les coordonnées rééchelonnées $\bar{\mathbf{x}}_t = \mathbf{x}_t/\sqrt{\bar{\alpha}_t}$ et $\bar{\sigma}_t = \sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$ :

<!--en:9e12dd92-->
- **Pas exact d'Euler explicite :** DDIM effectue un pas d'Euler explicite d'ordre 1er sur l'EDO de flot de probabilité VP $\frac{d\bar{\mathbf{x}}}{d\bar{\sigma}} = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$, autorisant 20–50 pas déterministes.

<!--en:822e4d54-->
::: {.slide title="Erreur de pas DDIM : masses ponctuelles face à la contraction gaussienne"}

<!--en:802972f9-->
[Analyse de l'erreur de troncature DDIM]{.kicker}

<!--en:6f61b8af-->
Comme DDIM est un solveur d'Euler du premier ordre dans l'horloge $\bar{\sigma}$, son erreur de pas dépend de la courbure de $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ le long de la trajectoire du flot de probabilité :

<!--en:ae187f07-->
- **Exact sur une masse ponctuelle unique :** lorsque $p_0 = \delta_{\mathbf{x}_0}$, $\hat{\boldsymbol{\epsilon}} = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar{\sigma}$ demeure constant le long du rayon exact, de sorte qu'**un seul pas DDIM de longueur quelconque est exact**.

<!--en:3f9af5c2-->
- **Contractant sur des données $\mathcal{N}(\mathbf{0}, \mathbf{I})$ :** le flot exact est l'identité, mais figer $\hat{\boldsymbol{\epsilon}} = \sqrt{1-\bar{\alpha}_t}\mathbf{x}_t$ sur tout un pas contracte chaque échantillon du facteur :
  $$\sqrt{\bar{\alpha}_t\bar{\alpha}_{t'}} + \sqrt{(1-\bar{\alpha}_t)(1-\bar{\alpha}_{t'})} = \cos(\phi_t - \phi_{t'}) < 1$$
  où $\bar{\alpha}_t = \cos^2\phi_t$ ($0.832\times$ en 10 pas, $0.964\times$ en 50 pas).

<!--en:6af1bc06-->
::: {.slide title="Mesurer la contraction et la convergence des pas DDIM"}

<!--en:60ed9f76-->
[10, 50 et 999 pas]{.kicker}

<!--en:18501b5f-->
Comparaison de 10, 50 et 999 (un par niveau) pas DDIM régulièrement espacés avec la prédiction exacte du bruit $\hat{\epsilon} = -\sqrt{1-\bar{\alpha}_t}\nabla\log p_t$ sur des données $\mathcal{N}(0, 1)$ et sur le mélange bimodal standardisé :

<!--en:0a53831d-->
- **Convergence d'Euler du premier ordre :** passer de $10$ à $50$ pas (pas $5\times$ plus fin) divise l'erreur de contraction gaussienne par $4.7\times$ ($1 - 0.832 = 0.168 \to 1 - 0.964 = 0.036$) et réduit l'écart final sur le mélange d'environ $0.08$ à environ $0.015$.

<!--en:a6df0def-->
::: {.slide title="DDIM sur des scores aux moindres carrés retrouve les poids des modes"}

<!--en:89b09f02-->
[Apprentissage multi-niveau de bout en bout]{.kicker}

<!--en:f2e9fb3a-->
Ajustement du modèle linéaire à 17 caractéristiques par moindres carrés régularisés à chacun des $50$ niveaux de bruit visités par un échantillonneur DDIM à 50 pas sur le mélange asymétrique $0.8 / 0.2$ :

<!--en:d7086db5-->
**La régression multi-niveau résout la pondération des modes :** là où Langevin à un seul niveau muni du score *exact* laissait $48\%$ des échantillons dans le mode léger, DDIM en 50 pas sur des scores *ajustés par moindres carrés* retrouve la vraie masse de $20\%$ du mode léger à un ou deux centièmes près et suit la trajectoire DDIM à score exact à une distance de KS de quelques centièmes.

<!--en:0f3c9b85-->
::: {.slide title="Guidage avec et sans classifieur par la formule de Bayes"}

<!--en:a4a59926-->
[Orientation conditionnelle]{.kicker}

<!--en:79cc1b91-->
Par la formule de Bayes, $\nabla\log p_t(y \mid \mathbf{x}) = \mathbf{s}_y - \mathbf{s}_\varnothing$. Le **guidage sans classifieur (CFG)** amplifie cette différence inter-classes par l'échelle de guidage $\gamma \ge 1$ :

<!--en:9aea8e3c-->
- **Violation de la borne de courbure ($\gamma > 1$) :** dès que $\gamma$ est grand, $-\nabla^2\log\tilde{p}_t$ dépasse la borne universelle $1/\sigma_t^2$ de toute véritable densité bruitée, ce qui resserre le mode final et le décale vers l'extérieur.

<!--en:3d9a63eb-->
::: {.slide title="Mesurer le décalage du mode sous forte échelle de guidage"}

<!--en:dd02b6e1-->
[Expérience de guidage]{.kicker}

<!--en:29f62c69-->
Exécution de la chaîne inverse ancestrale à 1000 étapes vers le mode de droite ($y = \mathcal{N}(+0.970, 0.243^2)$) pour les échelles de guidage $\gamma \in \{1, 3, 10\}$ :

<!--en:dc29e42e-->
À $\gamma = 1$ (formule de Bayes exacte), la chaîne retrouve exactement la moyenne $0.970$ et l'écart-type $0.243$ de la classe. À $\gamma = 3$ et $\gamma = 10$, l'extrapolation linéaire repousse les échantillons *loin* du mode opposé de gauche, déplaçant la moyenne finale vers l'extérieur à $1.03$ puis $1.08$.

<!--en:54fd97ba-->
::: {.slide title="Vérification des acquis : score matching, DDIM et guidage"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:00903f92-->
Tester la compréhension du score matching et des échantillonneurs de diffusion :

<!--en:8dfdd261-->
1. **Perte DSM non nulle :** un réseau de score de grande capacité est entraîné sur des données de dimension $d = 100$ au niveau de bruit $\sigma = 0.1$, et la perte DSM $2J_{\text{DSM}}$ plafonne près de $9{,}800$. Cette valeur élevée traduit-elle un sous-apprentissage ?

<!--en:c5957d32-->
2. **Débruiteur de Tweedie :** pour une observation bruitée $\tilde{\mathbf{x}}$ à l'échelle $\sigma = 0.5$ où le score appris vaut $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = (+4, -2)$, quelle est l'estimée MMSE $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ ?

<!--en:3a916364-->
3. **Combinaison linéaire CFG :** dans le guidage sans classifieur d'échelle $\gamma = 7.5$, quels coefficients affectent le score conditionnel $\mathbf{s}_y$ et le score inconditionnel $\mathbf{s}_\varnothing$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:1b79ae84-->
1. **Non.** D'après le lemme de régression, le plancher irréductible du risque de Bayes vaut $\frac{d}{\sigma^2} - \mathbb{E}\|\nabla\log p_\sigma\|^2 = \frac{100}{0.01} - \mathbb{E}\|\nabla\log p_\sigma\|^2 = 10{,}000 - \mathbb{E}\|\nabla\log p_\sigma\|^2$. Une perte de $9{,}800$ peut correspondre à un ajustement globalement optimal.

<!--en:e7974a6b-->
2. D'après la formule de Tweedie, $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} + \sigma^2 \mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} + 0.25\,(4, -2) = \tilde{\mathbf{x}} + (1, -0.5)$.

<!--en:dee76533-->
3. $\tilde{\mathbf{s}} = (1 - \gamma)\mathbf{s}_\varnothing + \gamma\mathbf{s}_y = -6.5\,\mathbf{s}_\varnothing + 7.5\,\mathbf{s}_y$ (une extrapolation linéaire au-delà de $\mathbf{s}_y$ à l'opposé de $\mathbf{s}_\varnothing$).

<!--en:0e956392-->
::: {.slide title="Résumé : score matching et échantillonneurs de diffusion"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:ac413e33-->
| Méthode / théorème | Formule mathématique | Rôle et caractéristiques pratiques |

<!--en:274f0faa-->
| **Identité de Hyvärinen (ISM)** | $\mathbb{E}_p\big[\frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2 + \nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}\big] + C$ | Élimine le score inconnu $\nabla\log p$, mais coûte $O(d)$ passes arrière pour $\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}$ |

<!--en:a38de083-->
| **Théorème de Vincent (DSM)** | $\frac{1}{2}\mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}}\big\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \boldsymbol{\epsilon}/\sigma_t\big\|^2$ | Régression sans trace sur $-\boldsymbol{\epsilon}/\sigma_t$ ; plancher optimal $\frac{d}{\sigma_t^2} - \mathbb{E}\|\nabla\log p_t\|^2$ |

<!--en:8979db5a-->
| **Formule de Tweedie** | $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\nabla\log p_\sigma(\tilde{\mathbf{x}})$ | Convertit tout prédicteur de score ou de bruit en débruiteur MMSE du point propre |

<!--en:f5b8f8ac-->
| **Processus direct et perte DDPM** | $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}$, $w(t) = \sigma_t^2$ | Transitions discrètes exactes de l'EDS-VP ; le poids $\sigma_t^2$ compense le plancher en $1/\sigma_t^2$ |

<!--en:47d4fb7d-->
| **Pas déterministe DDIM** | $\bar{\mathbf{x}}_{t'} = \bar{\mathbf{x}}_t + (\bar{\sigma}_{t'} - \bar{\sigma}_t)\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ | Euler explicite sur l'EDO de flot de probabilité VP en coordonnées $(\bar{\sigma}, \bar{\mathbf{x}})$ |

<!--en:31944f5b-->
| **Guidage sans classifieur** | $\tilde{\mathbf{s}} = (1 - \gamma)\mathbf{s}_\varnothing + \gamma\mathbf{s}_y$ | Amplifie la direction de classe via la formule de Bayes ; $\gamma > 1$ viole la borne $1/\sigma_t^2$ |
