<!--en:5710f2e9-->
# Calendriers de taux d'apprentissage

<!--en:4abce262-->
Dans toutes les sections précédentes, nous avons maintenu le taux d'apprentissage $\eta$ constant tout au long de l'entraînement, et nous avons constaté à deux reprises pourquoi une taille de pas fixe est sous-optimale. Sous la SGD par mini-lots (:numref:`sec_sgd`), un taux d'apprentissage constant enferme l'itéré dans une boule de bruit stationnaire de variance $O(\eta\sigma^2 / \lambda)$ : diviser $\eta$ par deux réduit de moitié le plancher de bruit mais double le nombre de pas transitoires requis pour l'atteindre. Sous des optimiseurs normalisés tels qu'AdamW (:numref:`sec_adam`) et Muon (:numref:`sec_muon`), l'amplitude des mises à jour demeure en $O(\eta)$ même lorsque le gradient tend vers zéro, empêchant l'itéré de se stabiliser en un minimum tant que $\eta$ n'est pas réduit.

<!--en:d8330be0-->
Les recettes d'entraînement modernes lèvent ce dilemme à l'aide d'un **calendrier de taux d'apprentissage** $\eta_t$ qui varie au fil des pas $t = 0, \ldots, T-1$. Presque tous les calendriers contemporains associent deux phases : une rampe initiale d'**échauffement** croissant de zéro jusqu'à un taux d'apprentissage maximal $\eta_0$, suivie d'une phase de **décroissance** vers zéro. Dans cette section, nous analysons d'abord la décroissance du taux d'apprentissage dans la vallée quadratique bruitée en fonction de deux grandeurs : le **budget cumulé de taux d'apprentissage** $B_T = \sum_{t=0}^{T-1}\eta_t$ et le **taux d'apprentissage final** $\eta_T$. Nous comparons ensuite les calendriers constant, cosinus et échauffement-plateau-décroissance (WSD) sur `TinyLM`, montrons pourquoi l'échauffement linéaire évite l'instabilité des premiers pas aux forts taux maximaux, puis illustrons comment embrancher de courtes phases de décroissance depuis un plateau à taux constant produit des points de sauvegarde compétitifs pour plusieurs horizons d'entraînement.

<!--en:3164e2fa-->
## Décroissance du taux d'apprentissage dans la vallée bruitée

<!--en:a753909b-->
Considérons une seule coordonnée de la vallée quadratique de courbure $\lambda > 0$, soumise à un bruit de gradient centré $\xi_t$ de variance $\sigma^2$, sous des tailles de pas variables dans le temps $\eta_t$ :

<!--en:189ec525-->
Sur $t$ pas, l'espérance déterministe se contracte d'un facteur $\prod_{s < t}(1 - \eta_s\lambda) \approx e^{-\lambda B_t}$, où

<!--en:479420d8-->
désigne le **budget cumulé de taux d'apprentissage** (l'aire sous la courbe du taux d'apprentissage jusqu'au pas $t$). Pourvu que $\eta_t$ varie lentement à l'échelle de la fenêtre de relaxation locale $1/(\eta_t\lambda)$, la variance suit la boule de bruit instantanée $\eta_t\sigma^2 / (2\lambda)$, ce qui conduit à la décomposition de l'erreur quadratique moyenne

<!--en:43f5eb09-->
L':eqref:`eq_scheduler-bias-noise` met en évidence les deux exigences auxquelles doit satisfaire tout calendrier à horizon fini sur $T$ pas :

<!--en:486172f7-->
1. **Un budget cumulé $B_T$ suffisant :** le budget total $B_T = \sum_{t=0}^{T-1}\eta_t$ doit être assez grand pour que le biais initial $e^{-2\lambda_{\min} B_T} x_0^2$ s'efface le long de la direction la plus plate.

<!--en:37db9dbb-->
2. **Un faible taux d'apprentissage final $\eta_T$ assorti d'un budget restant suffisant :** le taux final $\eta_T$ doit décroître vers zéro assez lentement pour que le bruit injecté aux pas intermédiaires $s$ soit contracté par le budget restant $R_s = \sum_{u=s}^{T-1}\eta_u \gtrsim 1/\lambda_{\min}$.

<!--en:239590c3-->
Trois familles paramétriques classiques de calendriers sont la décroissance constante par morceaux (par paliers), la décroissance exponentielle et la décroissance polynomiale :

<!--en:e01b7652-->
avec un facteur de décroissance $\gamma \in (0, 1)$, une échelle de temps $\tau > 0$ et un exposant $\alpha > 0$. La simulation de $1{,}000$ exécutions indépendantes de SGD sur la vallée $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$ pendant $T = 3{,}000$ pas illustre comment le budget cumulé $B_T$ et le taux final $\eta_T$ gouvernent la convergence, et pourquoi une décroissance exponentielle trop rapide fige le bruit :

<!--en:4f317f74-->
Le taux constant ($\eta = 0.1$) plafonne au niveau de sa boule de bruit stationnaire ($0.25 + 0.016 \approx 0.27$). Les décroissances polynomiales d'exposants $\alpha = 1/2$ ($\eta_T \approx 0.036$) et $\alpha = 1$ ($\eta_T \approx 0.0033$) suivent l':eqref:`eq_scheduler-bias-noise` jusqu'à $0.09\text{--}0.10$ et $0.011\text{--}0.012$ respectivement. À l'inverse, la décroissance exponentielle ($\gamma = 0.98$) atteint un taux final de $10^{-27}$ mais se fige pourtant à une erreur quadratique moyenne de $0.12\text{--}0.13$ : comme son budget restant après le pas $s$ ne vaut que $R_s \approx \eta_s / (1-\gamma) = 50\eta_s$, le bruit injecté dès que $\eta_s \lesssim 0.1$ ($R_s \lambda_1 \lesssim 1$) n'est plus jamais contracté, laissant une variance figée égale à $(1-\gamma)\sigma^2 / (4\lambda_1^2) = 0.125$ (exercice :exref:`ex_scheduler-frozen-noise`).

<!--en:e3170ea4-->
## Profils de décroissance sur un modèle de langage

<!--en:6259c3db-->
Pour un budget fixé de $T$ pas, deux profils de décroissance dominent l'apprentissage profond contemporain :

<!--en:45f3cabb-->
* **La décroissance cosinus** :cite:`Loshchilov.Hutter.2016`, qui suit une demi-arche de cosinus depuis le taux maximal $\eta_0$ en $t = 0$ jusqu'au taux final $\eta_T$ en $t = T$ :
  $$
  \eta_t = \eta_T + \frac{\eta_0 - \eta_T}{2}\left(1 + \cos\frac{\pi t}{T}\right).
  $$
  :eqlabel:`eq_scheduler-cosine`
  Lorsque $\eta_T = 0$, la décroissance cosinus possède un budget cumulé $B_T = \frac{1}{2}\eta_0 T$ (soit la moitié du budget d'un taux constant $\eta_0$).

<!--en:0c893ccf-->
* **Le profil plateau-puis-décroissance (décroissance linéaire tardive)**, qui maintient le taux maximal $\eta_0$ constant jusqu'au pas $t_{\text{decay}}$ (ici $0.8\,T = 1{,}600$) avant de décroître linéairement jusqu'à $0$ sur les derniers $20\%$ de l'entraînement, préservant ainsi $90\%$ du budget à taux constant ($B_T = 0.9\,\eta_0 T$) tout en terminant à $\eta_T = 0$.

<!--en:5d67e08d-->
Pour comparer les calendriers constant, cosinus et plateau-puis-décroissance ($\eta_0 = 3 \times 10^{-3}, T = 2{,}000$) avec AdamW ($\lambda = 0$) sur `TinyLM`, nous chargeons d'abord `WikiText103` et définissons le constructeur du modèle `tiny_lm(seed)` ainsi que l'enveloppe d'optimiseur piloté par calendrier `adamw(model, schedule)` :

<!--en:a5249acd-->
Nous définissons ensuite les fonctions de calendrier `constant`, `cosine` et `stable_decay` (qui maintient $\eta_0$ jusqu'à `decay_start=1600` avant de décroître linéairement vers zéro en $T = 2{,}000$), ainsi que l'enveloppe de rampe linéaire `warmup` :

<!--en:ad966520-->
Nous entraînons maintenant `TinyLM` sous chacun des trois profils de décroissance sur deux graines aléatoires, en relevant le budget cumulé $B_T$ ainsi que la perte de validation au pas $1{,}500$ (avant le début de la décroissance tardive) et au pas $2{,}000$ :

<!--en:1cc804ed-->
Au pas $1{,}500$, la décroissance cosinus est en tête car son taux d'apprentissage est déjà retombé à $15\%$ du pic, amortissant les oscillations de haute fréquence. Toutefois, entre les pas $1{,}600$ et $2{,}000$, lorsque `stable_decay` ramène linéairement $\eta_t \to 0$, sa perte chute brusquement d'environ $\sim 0.10$ nat, terminant $0.05\text{--}0.06$ nat sous le calendrier constant et environ $\sim 0.05$ nat devant la décroissance cosinus, qui ne disposait que de la moitié du budget cumulé de parcours ($B_T = 3.0$ contre $5.4$). Remarquez que comparer des points de sauvegarde avant l'achèvement de la décroissance du taux d'apprentissage peut inverser le véritable classement final :cite:`Wen.Hall.Ma.ea.2025`.

<!--en:efe37dc7-->
## Échauffement du taux d'apprentissage

<!--en:856a410f-->
Tandis que la décroissance stabilise l'itéré en fin d'entraînement, l'**échauffement du taux d'apprentissage** sécurise les tout premiers pas en faisant croître $\eta_t$ linéairement de $0$ à $\eta_0$ sur $W$ pas (typiquement $1\%\text{--}5\%$ de $T$).

<!--en:97a923be-->
Pourquoi cet échauffement est-il nécessaire ? Premièrement, sous Adam (:numref:`sec_adam`), le pas $1$ déplace chaque coordonnée de $\pm\eta_0$ sur la foi d'un unique mini-lot, avant que la moyenne de momentum $\mathbf{m}_t$ et la moyenne du moment d'ordre deux $\mathbf{v}_t$ n'aient accumulé des statistiques sur plusieurs lots. Sur `TinyLM`, où les matrices de poids linéaires initiales vérifient $\text{RMS}(\mathbf{W}_0) \approx 0.045$, un démarrage à froid à $\eta_0 = 0.03$ modifie chaque poids d'environ $\sim 67\%$ de son amplitude initiale dès le pas $1$, dégradant l'initialisation et figeant l'entraînement autour de $2.8$ nats. Deuxièmement, comme établi dans la :numref:`subsec_gd-edge-of-stability`, élever graduellement $\eta_t$ abaisse progressivement le plafond d'acuité ($2/\eta_t$ pour la descente de gradient, environ $38/\eta_t$ sur l'acuité préconditionnée pour Adam), guidant le réseau vers une région assez plate pour tolérer le taux d'apprentissage maximal :cite:`Goyal.Dollar.Girshick.ea.2017,Kalra.Barkeshli.2024`.

<!--en:5d7ef394-->
Ajouter une rampe linéaire de $20$ pas (`warmup(peak, 20)`, soit à peine $1\%$ de l'entraînement de $2{,}000$ pas) plafonne la variation relative initiale des poids à environ $10\%$ et rétablit l'entraînement à $\eta_0 = 0.03$, abaissant la perte finale de validation d'environ un nat complet. Pour mesurer pas à pas la variation des poids, `linear_weights` extrait les matrices de poids 2D hors plongements de `TinyLM` :

<!--en:e5bf3f66-->
À l'aide de `relative_change` qui calcule $\|\Delta\mathbf{W}\|_{\text{RMS}} / \|\mathbf{W}\|_{\text{RMS}}$ aux pas $1, 5, 20,$ et $100$, nous comparons un démarrage à froid à $\eta_0 = 0.03$ et un échauffement linéaire de $20$ pas sur une durée totale de $2{,}000$ pas :

<!--en:8b0d4a42-->
## Échauffement-plateau-décroissance (WSD) et embranchement de points de sauvegarde

<!--en:d22546de-->
La décroissance cosinus de l':eqref:`eq_scheduler-cosine` impose de fixer l'horizon total $T$ avant même le pas $1$ : les points de sauvegarde intermédiaires se trouvent encore à des taux d'apprentissage élevés, et prolonger l'entraînement au-delà de $T$ oblige à redémarrer ou à raccorder des calendriers. Associer un court échauffement à un plateau constant au taux maximal suivi d'une courte décroissance finale donne le calendrier **échauffement-plateau-décroissance** (WSD, warmup-stable-decay) :cite:`Hu.Tu.Han.ea.2024,Hagele.Bakouch.Kosson.ea.2024`.

<!--en:44746d67-->
Sur le plan géométrique, :citet:`Wen.Li.Wang.ea.2024` modélisent la trajectoire WSD à l'aide d'un paysage en **vallée fluviale** (:numref:`fig_opt_river_valley`) : durant le plateau à taux élevé, l'itéré oscille d'une paroi transversale raide à l'autre tout en progressant rapidement vers l'aval le long du lit longitudinal plat ; la courte décroissance finale amortit les oscillations transversales (qui présentent une forte courbure $\lambda_{\text{steep}}$ et n'exigent donc qu'un faible budget restant $R \gtrsim 1/\lambda_{\text{steep}}$) et dépose directement l'itéré au fond de la vallée.

<!--en:a21ee9d1-->
![La géométrie en vallée fluviale du calendrier échauffement-plateau-décroissance (WSD) : le plateau élevé et constant progresse rapidement vers l'aval tout en oscillant entre les parois transversales raides, puis une courte branche de décroissance se stabilise vite au fond de la vallée.](../img/mdl-opt-river-valley.svg)

<!--en:95837b38-->
### Embranchement depuis le plateau

<!--en:925a34f3-->
Comme la phase de plateau ne dépend pas de l'horizon cible $T$, nous pouvons maintenir un unique entraînement continu en plateau et **embrancher** un court refroidissement linéaire ($250$ pas) à partir de n'importe quel point de sauvegarde. Tout d'abord, `branch(model, optimizer, schedule)` clone à la fois les poids du modèle et les accumulateurs de moments $(\mathbf{m}_t, \mathbf{v}_t)$ d'AdamW afin de poursuivre l'entraînement sous un calendrier de refroidissement `schedule` :

<!--en:f004487e-->
Exécutons à présent un plateau à taux constant de $2{,}000$ pas sur `TinyLM`, embranchons des décroissances linéaires de $250$ pas aux pas $500, 1{,}000,$ et $1{,}500$, puis comparons la branche $1{,}000 \to 1{,}250$ à un entraînement dédié de $1{,}250$ pas planifié dès l'origine :

<!--en:ae937b7c-->
Chaque branche de refroidissement fait chuter nettement la perte de validation sous le niveau du plateau continu ($0.05\text{--}0.06$ nat aux pas $1{,}250$ et $1{,}750$), et la branche $1{,}000 \to 1{,}250$ égale un entraînement dédié de $1{,}250$ pas planifié dès le départ, livrant ainsi des modèles finalisés à trois horizons d'entraînement en $2{,}250$ pas cumulés au lieu de $3{,}750$.

<!--en:30ac03ff-->
## Résumé

<!--en:96185357-->
Un calendrier de taux d'apprentissage $\eta_t$ est gouverné par son **budget cumulé de taux d'apprentissage** $B_T = \sum_{t=0}^{T-1}\eta_t$, qui fixe la distance parcourue par l'itéré le long des directions plates, et par son **taux d'apprentissage final** $\eta_T$, qui détermine le plancher de bruit final pourvu que le budget restant $R_s \gtrsim 1/\lambda$ décroisse assez lentement pour amortir le bruit antérieur. Sur `TinyLM`, faire décroître le taux d'apprentissage jusqu'à zéro en fin d'entraînement élimine l'agitation de pas en $O(\eta)$ d'AdamW à taux constant et abaisse la perte de validation de $0.05\text{--}0.06$ nat. L'**échauffement linéaire** sur les premiers $1\%\text{--}5\%$ des pas empêche les sauts initiaux surdimensionnés d'Adam avant la stabilisation de $(\mathbf{m}_t, \mathbf{v}_t)$ et maintient la trajectoire sous le plafond d'acuité. Enfin, le calendrier **échauffement-plateau-décroissance (WSD)** maintient $\eta_0$ constant après l'échauffement et ne décroît que sur les derniers $10\%\text{--}20\%$ des pas, préservant environ $90\%$ du budget de parcours tout en permettant d'embrancher de courtes phases de refroidissement depuis n'importe quel point de sauvegarde intermédiaire.

<!--en:2294243a-->
## Exercices

<!--en:e4d528b8-->
1. [code] **Bruit figé sous décroissance exponentielle.** Sous $\eta_s = \eta_0\gamma^s$ de budget restant $R_s \approx \eta_s/(1-\gamma)$, intégrez $\sum_{s} \eta_s^2 \sigma^2 e^{-2\lambda R_s}$ afin de montrer que la variance asymptotique figée selon la courbure $\lambda$ vaut $(1-\gamma)\sigma^2 / (4\lambda^2)$ lorsque $2\lambda\eta_0 \gg 1-\gamma$. Vérifiez cette prédiction avec `sgd_valley` pour $\gamma \in \{0.98, 0.99, 0.995\}$.
   :exlabel:`ex_scheduler-frozen-noise`

<!--en:b48ecab0-->
1. [code] **Décroissance constante par morceaux.** Utilisez l':eqref:`eq_scheduler-bias-noise` pour concevoir un calendrier constant par morceaux à $3$ paliers sur $3{,}000$ pas dans `sgd_valley` et comparez sa distance quadratique moyenne finale à celle de la décroissance polynomiale d'exposant $\alpha = 1$ (environ $0.01$).
   :exlabel:`ex_scheduler-step-decay`

<!--en:e52cc944-->
1. [code] **Calendriers partageant le même budget cumulé $B_T$ et le même taux final $\eta_T$.** ● Comparez la décroissance linéaire sur tout l'horizon $\eta_t = \eta_0(1 - t/T)$ et la décroissance cosinus de l':eqref:`eq_scheduler-cosine` avec $\eta_T = 0$ (qui vérifient toutes deux $B_T = \eta_0 T / 2$ et $\eta_T = 0$) dans `sgd_valley` ($\eta_0 = 0.4, T = 3{,}000$), et expliquez pourquoi la décroissance cosinus termine à une distance finale inférieure en comparant leurs budgets restants $R_t$ au voisinage de $t \approx T$.
   :exlabel:`ex_scheduler-same-two-numbers`

<!--en:f989084b-->
1. [code] **Durée d'échauffement et taux maximal tolérable.** ● Sur `TinyLM`, faites varier la durée d'échauffement linéaire parmi $W \in \{2, 5, 10, 20, 50\}$ pas pour $\eta_0 = 0.03$, comparez la durée minimale d'échauffement stable à la fenêtre du moment d'ordre un d'Adam $1/(1-\beta_1) = 10$, et déterminez de combien un échauffement de $20$ pas relève le taux d'apprentissage maximal $\eta_0$ entraînable.
   :exlabel:`ex_scheduler-warmup-length`

<!--en:f1e21689-->
[Discussions](https://d2l.discourse.group/t/1080)

<!--en:88321651-->
[Discussions](https://d2l.discourse.group/t/1081)

<!--en:f7595d76-->
Calendriers de taux d'apprentissage : échauffement, décroissance cosinus et WSD<br>**budget cumulé B_T et taux final η_T · bruit figé · échauffement linéaire · décroissance cosinus · échauffement-plateau-décroissance et embranchement**

<!--en:af70dffc-->
::: {.slide title="Pourquoi le taux d'apprentissage doit croître au début et décroître à la fin"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:5b00265b-->
- **Risque initial ($t = 1..W$) :** sous AdamW à froid, le pas 1 déplace chaque coordonnée de $\pm\eta_0$ à partir d'un seul mini-lot bruité avant que $(\mathbf{m}_t, \mathbf{v}_t)$ ne se remplissent et avant d'entrer dans un bassin plat ($\lambda_{\max} \le 2/\eta_0$).

<!--en:2ee9820c-->
- **Risque final ($t \to T$) :** un taux constant $\eta_0$ enferme la SGD dans une boule de bruit $\frac{\eta\sigma^2}{2\lambda b}$ et contraint AdamW comme Muon à continuer d'effectuer des pas en $O(\eta_0)$.

<!--en:3738bb95-->
- **Remède par calendrier :** rampe linéaire $0 \to \eta_0$, maintien d'un haut plateau de parcours $B_T$, puis décroissance $\eta_T \to 0$.

<!--en:315c4ec0-->
::: {.slide title="Décomposition biais-variance sous un calendrier η_t"}

<!--en:61faab46-->
[Modèle analytique dans la vallée bruitée]{.kicker}

<!--en:2c7a5d93-->
- **Récurrence quadratique bruitée à pas variable :**
  $$\mathbb{E}\big[x_t^2\big] \approx \underbrace{e^{-2\lambda B_t}\,x_0^2}_{\text{Travel term}} + \underbrace{\frac{\eta_t\,\sigma^2}{2\lambda}}_{\text{Noise ball}}, \quad B_t = \sum_{s=0}^{t-1} \eta_s$$

<!--en:929499f2-->
- **Budget cumulé $B_T = \sum_{t<T} \eta_t$ :** l'aire sous la courbe du taux d'apprentissage efface exponentiellement le biais initial en $e^{-2\lambda B_T}$.

<!--en:a39bd6bc-->
- **Taux final $\eta_T$ :** fixe le plancher de bruit final $\frac{\eta_T\sigma^2}{2\lambda}$ à condition que $\eta_t$ décroisse assez lentement ($R_s \gtrsim 1/\lambda_{\min}$).

<!--en:254fb9ec-->
::: {.slide title="Familles paramétriques classiques de décroissance et leurs budgets"}

<!--en:55a6f810-->
[Quatre calendriers dans la vallée]{.kicker}

<!--en:569ed923-->
- Comparaison de quatre calendriers sur $T = 3{,}000$ pas dans la vallée bruitée ($\lambda_1 = 0.2, \lambda_2 = 4.0, \sigma^2 = 1$) :
  - **Constant ($\eta_t = 0.1$) :** budget considérable ($B = 300$), stagne sur la boule de bruit stationnaire ($\approx 0.27\text{--}0.29$).
  - **Polynomial $\alpha = 1/2$ et $\alpha = 1$ :** budgets de $200.2$ et $48.2$ ; suivent proprement la boule de bruit instantanée jusqu'à $\approx 0.09\text{--}0.10$ et $\approx 0.011\text{--}0.012$.
  - **Exponentiel ($0.4 \times 0.98^t$) :** le budget fini $B_\infty = 20$ efface $x_0$, mais **se fige à une variance de $0.125$** malgré $\eta_T \approx 10^{-27}$.

<!--en:473862e5-->
::: {.slide title="1000 trajectoires dans la vallée : pourquoi la décroissance exponentielle se fige"}

<!--en:63718f6d-->
[Vérification empirique]{.kicker}

<!--en:3cf3bcee-->
- Moyenne de $1{,}000$ trajectoires indépendantes dans la vallée bruitée sur $T = 3{,}000$ pas :
  - **Constant ($\eta = 0.1$) :** plafonne sur sa boule de bruit stationnaire ($\approx 0.27\text{--}0.29$).
  - **Polynomial $\alpha = 1/2$ et $\alpha = 1$ :** suivent fidèlement la boule de bruit instantanée jusqu'à $0.09\text{--}0.10$ et $0.011\text{--}0.012$ respectivement.
  - **Exponentiel ($\gamma = 0.98$) :** bien qu'il atteigne $\eta_T \approx 10^{-27}$, l'itéré **se fige à une distance quadratique moyenne de $0.12\text{--}0.13$** dès le pas $250$.

<!--en:1a7e2b85-->
::: {.slide title="Le bruit n'est éliminé que par le budget encore à venir (R_s)"}

<!--en:6ddd2ffc-->
[Le mécanisme du bruit figé]{.kicker}

<!--en:6ac2ad2e-->
- **Budget restant après le pas $s$ ($R_s = \sum_{u > s} \eta_u$) :**
  $$\mathbb{E}\big[x_T^2\big] \approx e^{-2\lambda B_T}x_0^2 + \sigma^2 \sum_{s=0}^{T-1} \eta_s^2\,e^{-2\lambda R_s}$$

<!--en:4438107c-->
- **Épuisement géométrique de la queue :** sous $\eta_s = \eta_0\gamma^s$, $R_s \approx \frac{\eta_s}{1-\gamma}$. Dès que $\eta_s < \frac{1-\gamma}{2\lambda_1} = 0.05$, on a $2\lambda_1 R_s < 1$ et toute contraction ultérieure s'arrête.

<!--en:bf3910cf-->
- **Variance figée exacte :** $\mathbb{E}[x_\infty^2]_{\text{exp}} \approx \frac{(1-\gamma)\sigma^2}{4\lambda^2} = 0.125$.

<!--en:9fd7eee3-->
::: {.slide title="Profils modernes de calendriers à horizon fini"}

<!--en:7461345e-->
[Constant, cosinus et décroissance tardive]{.kicker}

<!--en:8fa51742-->
Sur un budget fixé de $T = 2{,}000$ pas avec un taux d'apprentissage maximal $\eta_0 = 3 \times 10^{-3}$, comparaison de trois profils à horizon fini :

<!--en:08ea7d1d-->
- **1. Constant ($\eta_t = \eta_0$) :** aire rectangulaire $B_T = \eta_0 T = 6.0$, taux final $\eta_T = 3 \times 10^{-3}$.

<!--en:2892d3d6-->
- **2. Décroissance cosinus (Loshchilov et Hutter, 2016) :**
  $$\eta_t = \frac{\eta_0}{2}\left(1 + \cos\frac{\pi t}{T}\right)$$
  Demi-arche symétrique offrant **la moitié du budget** ($B_T = 0.5\,\eta_0 T = 3.0$) et $\eta_T = 0$.

<!--en:64c730b8-->
- **3. Plateau-puis-décroissance (décroissance linéaire tardive) :** maintient $\eta_0$ jusqu'en $t_{\text{decay}} = 0.8\,T = 1{,}600$, puis décroît linéairement jusqu'à $0$ (**$90\%$ du budget, soit $B_T = 5.4$**, $\eta_T = 0$).

<!--en:80ba28d4-->
::: {.slide title="Évaluation des profils de décroissance sur TinyLM"}

<!--en:d23f395d-->
[Pas 1500 face au pas 2000]{.kicker}

<!--en:ae322feb-->
- Entraînement de `TinyLM` avec AdamW ($\lambda = 0$) sur deux graines et évaluation de la perte de validation au pas $1{,}500$ et au pas $2{,}000$ :
  - **Au pas $1{,}500$ (avant la décroissance tardive) :** la décroissance cosinus mène ($1.58\text{--}1.59$ contre $1.61$) car $\eta_{1500}$ est déjà descendu à $15\%$ de $\eta_0$, amortissant le bruit de pas.
  - **Au pas $2{,}000$ (une fois la décroissance tardive achevée) :** entre les pas $1{,}600$ et $2{,}000$, `stable_decay` chute fortement d'environ **$\sim 0.10$ nat** jusqu'à **$1.51$ nat**, devançant le régime constant de $0.05\text{--}0.06$ nat et la décroissance cosinus d'environ $\sim 0.05$ nat.

<!--en:a16c1b99-->
::: {.slide title="Pourquoi la décroissance tardive l'emporte et pourquoi comparer à mi-parcours trompe"}

<!--en:d6f81460-->
[Budget de parcours et plancher de bruit]{.kicker}

<!--en:d56e7c9d-->
- **Pourquoi la décroissance tardive surpasse le cosinus à budget de calcul limité :** maintenir $\eta_0$ sur $80\%$ des pas préserve **$90\%$ du budget de parcours** ($B_T = 5.4$ contre $3.0$ pour le cosinus) tout en finissant à $\eta_T = 0$ ($1.51$ contre $1.56$ nat).

<!--en:774d3b15-->
- **Ne jamais classer des calendriers à mi-course avant le refroidissement :** au pas $1{,}500$, les poids non refroidis du plateau subissent une agitation en $O(\eta_0)$ qui disparaît dès que le refroidissement linéaire sur $400$ pas ramène $\eta_t \to 0$ (Wen et al., 2025).

<!--en:e9c3974e-->
::: {.slide title="Pourquoi les forts taux maximaux échouent à froid : le premier pas d'Adam"}

<!--en:926a4d22-->
[Mécanisme de l'échauffement du taux d'apprentissage]{.kicker}

<!--en:8887e1df-->
- **Saut par le signe non moyenné au pas 1 :** en $t = 1$, Adam déplace chaque poids de $\pm\eta_0$ à partir d'un seul lot. Sur `TinyLM` ($\text{RMS}(\mathbf{W}_0) \approx 0.045$), un démarrage à froid à $\eta_0 = 0.03$ fait sauter les poids de **$67\%$ de leur amplitude initiale** dès le pas 1.

<!--en:3952423e-->
- **Rampe linéaire de 20 pas ($\eta_t = \eta_0\min(1, \frac{t+1}{W})$) :** démarre à $\eta_0/20 = 0.0015$ (pas relatif de $3.3\%$), laissant $\mathbf{m}_t, \mathbf{v}_t$ se remplir sur $\tau_1 = 10$ pas tout en orientant la trajectoire sous $2/\eta_t$.

<!--en:179a0eb8-->
::: {.slide title="Un échauffement de 20 pas sauve l'entraînement à η₀ = 0,03"}

<!--en:12b6631c-->
[Démarrage à froid face à une rampe linéaire]{.kicker}

<!--en:9690755e-->
- Comparaison d'un démarrage à froid et d'un échauffement linéaire de $20$ pas ($1\%$ de $2{,}000$ pas) à $\eta_0 = 0.03$ depuis des poids initiaux identiques :
  - **Démarrage à froid :** la variation relative des poids $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$ atteint **$0.67$ ($67\%$)** au pas 1 ; le réseau stagne autour de $2.8\text{--}2.9$ nats.
  - **Rampe linéaire de 20 pas :** plafonne la variation relative des poids à **$0.03$** au pas 1 et à $\le 0.10$ aux pas 5 à 20, abaissant la perte finale de validation de **plus d'un nat complet** ($\approx 1.77$ nat).

<!--en:fa30c425-->
::: {.slide title="Règles pratiques pour la durée d'échauffement et le réglage du taux maximal"}

<!--en:0a2dcd86-->
[Configuration de la rampe initiale]{.kicker}

<!--en:a5089bb1-->
L'échauffement sauve un taux d'apprentissage maximal agressif $\eta_0 = 0.03$ de l'échec au démarrage à froid, mais notons que $\eta_0 = 0.03$ avec échauffement ($\approx 1.77$ nat) termine malgré tout plus haut que $\eta_0 = 0.003$ ($1.56$ nat) :

<!--en:b9362f4f-->
| Paramètre de conception | Règle empirique d'ingénierie | Justification quantitative |

<!--en:1cd838aa-->
| **Durée d'échauffement $W$** | **$1\%\text{--}5\%$ du nombre total de pas $T$** (et toujours $W \ge \frac{2}{1-\beta_1} = 20$ pas) | Laisse à l'accumulateur $\mathbf{m}_t$ ($\tau_1 = 10$) et à l'échelle initiale $\mathbf{v}_t$ d'Adam le temps d'agréger plusieurs lots |

<!--en:d5740d9c-->
| **Budget cédé par l'échauffement** | $\Delta B = \frac{W}{2}\,\eta_0$ (**$<0.5\%\text{--}2.5\%$ de $B_T$**) | Pour $W = 20, T = 2{,}000, \eta_0 = 0.03$, le déficit triangulaire vaut $9.5\eta_0 = 0.285$ sur $B_T = 60$ ($0.48\%$) |

<!--en:25736e5f-->
| **Taux d'apprentissage maximal $\eta_0$** | Balayer $\eta_0$ par facteurs de $2\text{--}3\times$ **avec échauffement actif** | L'optimum $\eta_0^\star$ se situe typiquement $3\text{--}10\times$ sous le plus grand taux stabilisable par échauffement |

<!--en:543e5d39-->
::: {.slide title="Décroissance cosinus face au profil échauffement-plateau-décroissance (WSD)"}

<!--en:703321c6-->
[Horizon fixe ou arrêt à tout instant]{.kicker}

<!--en:9ea1a362-->
- **La décroissance cosinus impose de fixer $T$ dès le pas 0 :** ne consomme que $50\%$ du budget maximal de parcours ($B_T = 0.5\eta_0 T$) et ne peut être prolongée sans rééchauffer le taux d'apprentissage.

<!--en:2b870512-->
- **Échauffement-plateau-décroissance (WSD, Hu et al., 2024) :**
  - Maintient un plateau constant $\eta_0$ (**sans horizon prédéfini**, $85\text{--}90\%$ du budget de parcours).
  - Embranche une courte phase de refroidissement de $10\text{--}20\%$ depuis **n'importe quel** point de sauvegarde du plateau pour livrer des modèles finalisés à plusieurs budgets de jetons en un seul entraînement.

<!--en:4a12d68c-->
::: {.slide title="La géométrie en vallée fluviale du calendrier WSD"}

<!--en:6c8fe828-->
[Interprétation géométrique du paysage]{.kicker}

<!--en:81b7439a-->
- Wen et al. (2024) expliquent l'efficacité de WSD par une **surface de perte en vallée fluviale** :
  - **Plateau à taux élevé ($\eta_t = \eta_0$) :** l'itéré oscille rapidement entre les parois transversales raides de la vallée ($\lambda_{\text{steep}}$) tout en progressant vite vers l'aval le long du lit longitudinal plat ($\lambda_{\text{flat}} \ll \lambda_{\text{steep}}$).
  - **Courte branche de refroidissement ($\eta_t \to 0$) :** comme les oscillations transversales s'effectuent selon des directions de forte courbure ($\lambda_{\text{steep}} \gg 1$), un modeste budget restant $R \gtrsim 1/\lambda_{\text{steep}}$ ($10\text{--}20\%$ de $T$) suffit à les amortir et à déposer l'itéré au fond de la vallée.

<!--en:d707a0b9-->
::: {.slide title="Implémenter l'embranchement d'un point de sauvegarde : cloner l'état d'Adam"}

<!--en:d1bca0b8-->
[Préservation des moments de l'optimiseur]{.kicker}

<!--en:3a6abe98-->
Lorsqu'on embranche un court refroidissement depuis un point de sauvegarde du plateau au pas $s$, il est impératif de cloner **à la fois les paramètres du modèle et l'état de l'optimiseur $(\mathbf{m}_s, \mathbf{v}_s, s)$** :

<!--en:855e2efc-->
**Erreur fréquente de reprise :** démarrer une branche de refroidissement avec une instance `AdamW` fraîchement initialisée ($\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$) déclenche au pas 1 des sauts par le signe non moyennés de $\pm\eta_s$ qui dégradent les poids du plateau.

<!--en:a48e070c-->
::: {.slide title="Modèles multi-horizons issus d'un seul entraînement en plateau"}

<!--en:1291916d-->
[Vérification du refroidissement à tout instant]{.kicker}

<!--en:848cff4a-->
- Exécution d'un unique plateau à taux constant de $2{,}000$ pas ($\eta_0 = 3 \times 10^{-3}$) sur `TinyLM` avec embranchement de refroidissements linéaires de $250$ pas aux pas $500, 1{,}000,$ et $1{,}500$ :
  - Chaque refroidissement de $250$ pas abaisse nettement la perte de validation sous le plateau continu ($0.05\text{--}0.06$ nat aux pas $1{,}250$ et $1{,}750$).
  - La branche $1{,}000 \to 1{,}250$ ($1.58\text{--}1.60$ nat) égale à $<0.01$ nat près un entraînement dédié de $1{,}250$ pas planifié dès le pas 0, fournissant $3$ modèles finalisés en $2{,}250$ pas au lieu de $3{,}750$.

<!--en:49a2aadc-->
::: {.slide title="Vérification des acquis : bruit figé, échauffement et embranchement WSD"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:e11b553d-->
Résolvez quantitativement chacune de ces questions de conception de calendrier :

<!--en:7dabf4dd-->
1. **Bruit figé sous décroissance exponentielle :** sur une fonction quadratique 1D de courbure $\lambda = 0.2$ et de variance de bruit $\sigma^2 = 1$, la décroissance exponentielle $\eta_t = 0.4 \times \gamma^t$ avec $\gamma = 0.98$ s'est figée à la variance $\frac{(1-\gamma)\sigma^2}{4\lambda^2} = 0.125$. Que devient cette variance figée si l'on ralentit la décroissance à $\gamma = 0.995$ ?

<!--en:cc099a97-->
2. **Cosinus ou décroissance tardive sur une quadratique rapide :** sur `TinyLM` ($2{,}000$ pas), la décroissance linéaire tardive a battu le cosinus car `TinyLM` avait besoin du budget de parcours supplémentaire ($B_T = 5.4$ contre $3.0$). Quel calendrier termine le plus bas sur une quadratique bruitée 1D qui atteint déjà sa boule de bruit en $20$ pas ?

<!--en:94c739e9-->
3. **Économie de calcul par embranchement WSD :** on souhaite obtenir des points de sauvegarde refroidis et évalués aux horizons $T_1 = 1{,}000$, $T_2 = 2{,}000$ et $T_3 = 3{,}000$ pas, chacun terminé par un refroidissement linéaire de $300$ pas. Combien de pas d'entraînement au total exigent trois entraînements cosinus séparés par rapport à un plateau WSD assorti de trois branches ?

<!--en:a6be1d16-->
::: {.slide title="Vérification des acquis : bruit figé, échauffement et embranchement WSD (réponses)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:e10b28bf-->
1. Pour $\gamma = 0.995$, $1 - \gamma = 0.005$ ($4\times$ plus petit que $0.02$), si bien que la variance asymptotique figée diminue d'un facteur **$4\times$ jusqu'à $\frac{0.005}{4 \times 0.04} = 0.03125$**.

<!--en:ffb88dd0-->
2. **La décroissance cosinus.** Une fois le biais initial $e^{-2\lambda B_t}x_0^2$ effacé (au bout de $20$ pas), seul compte l'amortissement final du bruit, or la décroissance cosinus consacre bien plus de pas à de faibles taux d'apprentissage vers la fin de l'exécution.

<!--en:c4cfe229-->
3. Trois exécutions cosinus indépendantes coûtent $1{,}000 + 2{,}000 + 3{,}000 =$ **$6{,}000$ pas** ; un unique plateau WSD jusqu'au pas $2{,}700$ complété par trois branches de refroidissement de $300$ pas aux pas $700, 1{,}700, 2{,}700$ coûte $2{,}700 + 3 \times 300 =$ **$3{,}600$ pas ($40\%$ de calcul économisé)**.

<!--en:e8a96859-->
::: {.slide title="Résumé : calendriers de taux d'apprentissage, échauffement et WSD"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:074a75b9-->
| Concept de calendrier | Forme mathématique / invariant | Budget et comportement final | Règle pratique |

<!--en:7201e3a0-->
| **Décomposition biais-bruit** | $\mathbb{E}[x_t^2] \approx e^{-2\lambda B_t}x_0^2 + \frac{\eta_t\sigma^2}{2\lambda}$ | Le budget $B_t = \sum_{s<t}\eta_s$ efface le départ ; $\eta_T$ fixe le plancher | Exige à la fois un grand $B_T$ et une décroissance lente ($R_s \gtrsim 1/\lambda$) |

<!--en:6d793563-->
| **Piège exponentiel** | $\eta_t = \eta_0\gamma^t,\quad R_s \approx \frac{\eta_s}{1-\gamma}$ | Fige le bruit à $\frac{(1-\gamma)\sigma^2}{4\lambda^2}$ dès que $\eta_s \lesssim \frac{1-\gamma}{2\lambda}$ | Éviter une décroissance géométrique rapide sans plancher ni queue polynomiale |

<!--en:6c3f84c5-->
| **Échauffement linéaire** | $\eta_t = \eta_0\min\!\left(1, \frac{t+1}{W}\right)$ | Empêche le saut de poids de $67\%$ au pas 1 sous AdamW | Rampe sur $W \sim 1\%\text{--}5\%$ des pas (toujours $\ge \frac{2}{1-\beta_1} = 20$) |

<!--en:03f95063-->
| **Décroissance cosinus** | $\eta_t = \eta_T + \frac{\eta_0-\eta_T}{2}\left(1 + \cos\frac{\pi t}{T}\right)$ | Budget $B_T = 0.5\,\eta_0 T$ (pour $\eta_T = 0$) | Standard pour les entraînements à horizon fixe $T$ connu à l'avance |

<!--en:5d43ef22-->
| **Échauffement-plateau-décroissance (WSD)** | Plateau constant $\eta_0$, puis refroidissement linéaire ou cosinus | Budget $B_T \approx 0.9\,\eta_0 T$ ; embranchement à tout instant | Embrancher des refroidissements de $10\text{--}20\%$ (en copiant poids + $\mathbf{m}, \mathbf{v}$) |
