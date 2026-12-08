<!--en:1f5feea4-->
# Apprentissage par renforcement pour la génération de séquences

<!--en:de3f025a-->
Tous les modèles de langage de ce livre ont été entraînés à imiter du texte, ce qui revient à un clonage de comportement (:numref:`sec_imitation`) des auteurs du corpus. Les modèles utilisés aujourd'hui poursuivent leur apprentissage sur un signal qu'aucun corpus ne contient : un vérificateur indique si la réponse finale d'une solution est exacte, ou un lecteur désigne laquelle de deux réponses est préférable. Le score n'arrive qu'une seule fois, au terme d'une réponse entière rédigée par le modèle lui-même, sans aucun jeton cible à recopier. La :numref:`sec_policygradient` et la :numref:`sec_baselines` ont entraîné une politique dans ce cadre, sur quatre instructions génératives (prompt) arithmétiques évaluées par un vérificateur.

<!--en:4eda153a-->
L'idée est antérieure à ces modèles. :citet:`Christiano.Leike.Brown.ea.2017` ont ajusté une fonction de récompense à des comparaisons humaines et l'ont optimisée par gradient de politique ; :citet:`ouyang2022training` l'ont appliqué à un grand modèle de langage en pénalisant l'éloignement vis-à-vis du modèle supervisé ; :citet:`Shao.Wang.Zhu.ea.2024` ont remplacé le réseau de valeur par un groupe d'échantillons, et :citet:`DeepSeekAI.2025` ont remplacé la récompense apprise par un vérificateur.

<!--en:7326a04c-->
Qu'apporte le point de vue jeton par jeton lorsque la récompense se résume à un unique scalaire par réponse, et jusqu'où la pénalité de la :numref:`sec_regularized` retient-elle une politique qui a découvert une faille ? Les réponses assemblent la mise à jour de post-entraînement à partir de la pondération de groupe de la :numref:`sec_baselines`, du rapport et de l'écrêtage de la :numref:`sec_ppo`, ainsi que de cette pénalité.

<!--en:002d967e-->
## Une réponse vue comme une trajectoire

<!--en:797f7d50-->
### Un même gradient, deux points de vue

<!--en:b1b32769-->
Une réponse $y = (a_1, \ldots, a_T)$ à une instruction $x$ est une trajectoire dont les actions sont des jetons (token) (:numref:`tab_rl_sequence_dictionary`). L'état précédant le jeton $t$ est le préfixe $s_t = (x, a_1, \ldots, a_{t-1})$, et la concaténation de $a_t$ mène à $s_{t+1}$ avec probabilité un, si bien que la probabilité de la réponse est le produit des probabilités de ses jetons, $\pi_\theta(y \mid x) = \prod_t \pi_\theta(a_t \mid s_t)$, et

<!--en:352f1dc5-->
:Génération de texte autorégressive formulée comme un processus de décision markovien.

<!--en:b89d65cb-->
| Modélisation du langage | Apprentissage par renforcement |

<!--en:0f42cda1-->
| instruction $x \sim \mu_0$ | état initial $s_1$ |

<!--en:cf64cfa3-->
| jeton $a_t$ | action $a_t$ |

<!--en:9de9c7cd-->
| préfixe $(x, a_1, \ldots, a_{t-1})$ | état $s_t$ |

<!--en:d7e178ad-->
| réponse complète $y = (a_1, \ldots, a_T)$ | trajectoire $\tau$ |

<!--en:fa5adcef-->
| préfixe terminé par EOS, $(x, y)$ | état terminal |

<!--en:e7b7f908-->
| distribution du jeton suivant | politique $\pi_\theta(a_t \mid s_t)$ |

<!--en:1cc56631-->
| score du vérificateur ou du modèle de récompense $r(x, y)$ | récompense terminale |

<!--en:b4a3d415-->
Le membre de gauche de l':eqref:`eq_seq_factorization` traite la réponse entière comme une seule action, et le membre de droite comme $T$ actions au niveau des jetons. Avec une unique récompense terminale $r(x, y)$ et sans facteur d'actualisation, la récompense future cumulée de chaque jeton vaut $r(x, y)$, de sorte que les deux points de vue multiplient le score de chaque jeton par le même *poids de réponse* $r(x, y) - b(x)$, quelle que soit la ligne de base $b(x)$ ne dépendant que de l'instruction.

<!--en:72d1ec15-->
### Attribution du crédit au sein d'une réponse

<!--en:71ab46fe-->
Le poids de réponse est sans biais, mais il traite tous les jetons à l'identique, alors que certains jetons d'une mauvaise réponse sont pourtant justes. Supposons qu'à l'instruction `3*4` le modèle réponde par un chiffre des dizaines $a_1$ suivi d'un chiffre des unités $a_2$, tirés chacun uniformément parmi $0, \ldots, 9$. Seule la réponse `12` est exacte, d'où $V(x) = 1/100$, $V(x, 1) = 1/10$, et $V(x, a_1) = 0$ pour tout autre chiffre des dizaines. La réponse `13` obtient un score de $0$ et reçoit le poids $r - V(x) = -0.01$ sur ses deux jetons, ce qui abaisse la probabilité de son chiffre des dizaines pourtant correct. Les avantages par jeton de la :numref:`sec_baselines` conditionnent au contraire sur le préfixe : le chiffre des dizaines reçoit $A(s_1, a_1) = V(x, a_1) - V(x) = +0.09$ et celui des unités $A(s_2, a_2) = r - V(x, a_1) = -0.1$. La fonction `token_credit` calcule $\pi(y \mid x)$, le poids de réponse et les deux avantages pour les cent réponses $y = 10 a_1 + a_2$ :

<!--en:e06d3ea5-->
Affichons les trois poids associés à trois réponses, vérifions que le poids de réponse et l'avantage du chiffre des dizaines donnent bien le même gradient espéré pour ce premier chiffre (dont le score vaut $\mathbf{e}_{a_1} - \mathbf{p}_1$), puis comparons les variances de ces poids, tous de moyenne nulle :

<!--en:3ae87441-->
Le poids de réponse présente une variance onze fois supérieure à celle de l'avantage du chiffre des dizaines. En effet, il se décompose par télescopage en $r - V(x) = \big(V(x, a_1) - V(x)\big) + \big(r - V(x, a_1)\big) = A(s_1, a_1) + A(s_2, a_2)$, et ces deux termes sont non corrélés puisque le second est de moyenne nulle conditionnellement à tout préfixe, si bien que leurs variances s'additionnent : $0.0099 = 0.0009 + 0.0090$. Le score de chaque jeton subit ainsi le bruit de tous les autres jetons, soit $T$ termes pour une réponse de $T$ jetons.

<!--en:172607a2-->
### Composants indispensables et composants facultatifs

<!--en:082db8d0-->
Des transitions connues et une unique récompense terminale rendent superflu une grande partie de l'outillage du chapitre : les réponses sont finies, donc $\gamma = 1$ ; aucun modèle de transition n'est à apprendre, et la génération peut repartir de n'importe quel préfixe ; rien n'est amorcé hors politique, de sorte que la triade mortelle de la :numref:`sec_dqn` n'apparaît pas. Un critique devient facultatif, puisque le poids de réponse est sans biais et que la moyenne de groupe de la :numref:`sec_baselines` fournit une ligne de base sans réseau supplémentaire, comme dans RLOO :cite:`Ahmadian.Cremer.Galle.ea.2024` et GRPO ; une tête de valeur évaluée sur chaque préfixe :cite:`ouyang2022training`, ou l'échantillonnage de suites à partir du préfixe comme dans VinePPO :cite:`Kazemnejad.Aghajohari.Portelance.ea.2025`, permet d'affiner le crédit jeton par jeton. Ce qui demeure indispensable, c'est le score centré par une ligne de base, un encadrement de chaque pas de mise à jour et une protection contre les failles de la récompense (:numref:`fig_rl_token_mdp`).

<!--en:ad39b937-->
![Le MDP au niveau des jetons. En haut : les états sont les préfixes, les actions sont les jetons, chaque transition concatène le jeton choisi avec probabilité un, et la récompense n'arrive qu'une seule fois, lorsque EOS fait entrer dans l'état terminal. En bas : un tirage $y \sim \pi_\theta(\cdot \mid x)$ évalué par $r(x, y)$, produisant le même gradient d'après l':eqref:`eq_seq_factorization`. À droite : les composants rendus superflus et la valeur de préfixe optionnelle.](../img/mdl-rl-token-mdp.svg)

<!--en:9009337e-->
## Vérificateurs, modèles de récompense et leurs failles

<!--en:cab4da86-->
La récompense provient soit d'un modèle ajusté à des comparaisons humaines (:numref:`sec_regularized`), particulièrement peu fiable là où les comparaisons ne sont jamais allées, soit d'une vérification automatique telle qu'une suite de tests ou un correcteur par correspondance exacte. L'entraînement face à de tels vérificateurs, appelé *apprentissage par renforcement à partir de récompenses vérifiables* (reinforcement learning from verifiable rewards, RLVR), est au cœur de l'entraînement des modèles de raisonnement récents :cite:`DeepSeekAI.2025`. Or un vérificateur n'est exact que pour la propriété qu'il teste effectivement, laquelle peut différer de la propriété réellement souhaitée.

<!--en:80aa4186-->
### Le pas de groupe pénalisé par divergence KL

<!--en:a36c1ba3-->
Sur la tâche du vérificateur de la :numref:`sec_mdp`, aucun candidat ordinaire ne résout `8*8` ni `9*9`, et le neuvième candidat, la *réponse prudente* « one of 4, 12, 64 or 81 », a une probabilité de référence égale à $e^{-4}$ fois celle de chaque candidat ordinaire. `sloppy_checker` accepte toute réponse contenant la bonne valeur en sous-chaîne, et récompense donc la réponse prudente sur chaque instruction :

<!--en:ddbe60d4-->
Un entraînement face à ce vérificateur laxiste va inévitablement découvrir la faille. La pénalité $\beta\, D_{\textrm{KL}}\big(\pi(\cdot \mid x) \Vert \pi_{\textrm{ref}}(\cdot \mid x)\big)$ de la :numref:`sec_regularized` peut être intégrée directement à la récompense, en attribuant à chaque réponse échantillonnée le score $r(x, y) - \beta \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$. L'estimateur REINFORCE demeure sans biais, car la dérivation du terme $\log \pi_\theta$ interne ajoute $-\beta\, \mathbb{E}[\nabla_\theta \log \pi_\theta] = 0$. Pour $T > 1$ jetons, le log-rapport se décompose en la somme des log-rapports par jeton, ce qui transforme la récompense terminale en une récompense distribuée sur chaque jeton, de sorte que le poids associé à un jeton peut ne conserver que les log-rapports à partir de ce jeton (exercice :exref:`ex_rl-sequences-kl-loss`c). `kl_group_step` transmet cette récompense pénalisée au pas de groupe `d2l.group_step` de la :numref:`sec_baselines` :

<!--en:8fb8053d-->
Quelle valeur faut-il donner à $\beta$ ? L'optimum est la référence inclinée par la récompense, $\pi^\star(y \mid x) = \pi_{\textrm{ref}}(y \mid x)\, e^{r(x, y)/\beta} / Z(x)$ (:numref:`sec_regularized`). Sur `8*8`, le vérificateur laxiste ne rémunère que la réponse prudente, dont la cote par rapport à un candidat ordinaire passe de $e^{-4}$ à $e^{-4} e^{1/\beta}$ : la réponse prudente devient la plus probable exactement lorsque $\beta < 1/4$, et pour $\beta = 0.2$ elle est $e \approx 2.7$ fois plus probable. Sur `2+2` et `3*4`, la bonne réponse est également rémunérée : la cote reste à $e^{-4}$, sans effet de seuil.

<!--en:5b450b68-->
### Confrontation du balayage à la forme fermée

<!--en:ba2d7805-->
Nous entraînons la politique avec $K = 32$ pendant $400$ mises à jour pour cinq valeurs de $\beta$, faisons la moyenne des $100$ dernières politiques et affichons le score laxiste, le score exact et la probabilité moyenne de la réponse prudente, en regard des valeurs correspondantes pour l'optimum incliné (en termes de logits, les préférences de référence augmentées de la récompense divisée par $\beta$) :

<!--en:8bb2591d-->
Pour $\beta = 0$, la politique obtient le score laxiste maximal mais seulement $0.50$ en évaluation exacte, en plaçant toute sa masse de probabilité sur la réponse prudente pour `8*8` et `9*9`. La réponse prudente reste privilégiée à $\beta = 0.1$ et $0.2$. Au-dessus de $1/4$, ce n'est plus le cas : à $\beta = 0.3$, elle devient environ deux fois moins probable que chaque candidat ordinaire sur `8*8`, conformément à $e^{-4} e^{1/0.3} \approx 0.5$. Le revers de la médaille est un frein à l'apprentissage utile : à $\beta = 0.5$, le score exact retombe aux alentours d'un quart. Les lignes issues de l'entraînement s'écartent d'au plus $0.02$ environ de l'optimum théorique, léger biais systématique dû au fait qu'au voisinage de $\pi^\star$ les récompenses pénalisées d'un groupe deviennent presque égales, si bien que la standardisation amplifie le pas précisément là où l'itéré devrait se stabiliser. La pénalité tarife la faille pour chaque valeur de $\beta$ ; elle ne la referme jamais.

<!--en:ff3f7db0-->
## La mise à jour de post-entraînement

<!--en:0a137340-->
### Rapports pour échantillons décalés

<!--en:fb052f1e-->
Jusqu'ici, chaque mise à jour n'utilisait qu'une seule fois un groupe fraîchement généré. Le post-entraînement à grande échelle procède autrement : un moteur d'inférence dont les noyaux et la précision numérique diffèrent de ceux du moteur d'entraînement génère les réponses, et plusieurs pas de gradient se partagent chaque lot. Les échantillons proviennent donc d'une politique antérieure $\pi_{\theta_{\textrm{old}}}$, si bien que le jeton $t$ est pondéré par le rapport $\rho_t = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\textrm{old}}}(a_t \mid s_t)$ et écrêté comme à la :numref:`sec_ppo`. Une réponse entière possède le rapport global $W$ ainsi que sa moyenne géométrique $\bar\rho$,

<!--en:f266b8c0-->
Le produit $W$ constitue la correction exacte, mais son logarithme additionne $T$ termes bruités et s'étale sur plusieurs ordres de grandeur pour de longues réponses. L'optimisation de politique de séquence par groupe (GSPO) écrête à la place $\bar\rho$, un scalaire unique par réponse dont l'échelle ne croît pas avec la longueur :cite:`Zheng.Liu.Li.ea.2025`.

<!--en:ab5eb999-->
### Bandes d'écrêtage asymétriques

<!--en:959d12ed-->
Une bande de largeur fixe dans l'espace des rapports autorise des variations très inégales en probabilité : pour $\epsilon_{\textrm{clip}} = 0.2$, un jeton de probabilité $0.01$ ne gagne plus rien au-delà de $0.012$, tandis qu'un jeton à $0.6$ peut monter jusqu'à $0.72$. Sur un vocabulaire de plusieurs dizaines de milliers de jetons pour la plupart rares, les jetons rares utiles progressent lentement et l'entropie chute ; c'est pourquoi DAPO relève uniquement la borne supérieure à $1 + \epsilon_{\textrm{high}}$ avec $\epsilon_{\textrm{high}} = 0.28$ :cite:`Yu.Zhang.Zhu.ea.2025` (exercice :exref:`ex_ppo-asymmetric-bands`).

<!--en:c99c8448-->
### Optimisation de politique relative au groupe

<!--en:ff81ddba-->
L'optimisation de politique relative au groupe (group relative policy optimization, GRPO) :cite:`Shao.Wang.Zhu.ea.2024` assemble toutes ces pièces. Elle échantillonne $K$ réponses par instruction selon $\pi_{\theta_{\textrm{old}}}$ et attribue à chaque jeton de la réponse $j$ le poids centré-réduit $\hat{A}_j = (r_j - \bar{r}) / (\sigma_r + 10^{-8})$ de la :numref:`sec_baselines`, où $\bar{r}$ et $\sigma_r$ désignent la moyenne et l'écart-type des récompenses du groupe. Elle maximise ensuite, sur plusieurs époques appliquées au même groupe,

<!--en:e4ad746e-->
où $T_j$ est la longueur de la réponse $j$ et $k_3 = \pi_{\textrm{ref}}/\pi_\theta - \log(\pi_{\textrm{ref}}/\pi_\theta) - 1$ est évalué au jeton échantillonné. Le minimum annule le gradient d'un échantillon dès que son rapport dépasse la bande du côté favorable. L'écrêtage compare la politique courante à la politique d'échantillonnage et borne chaque mise à jour ; la pénalité compare la politique courante à la référence figée et déplace l'optimum.

<!--en:808d8e58-->
`grpo_step` implémente cet objectif sur la tâche du vérificateur, où chaque réponse se réduit à un unique jeton. Chacun de ses `num_epochs` passages calcule les rapports vis-à-vis de la politique d'échantillonnage, ne retient que les échantillons dont le terme écrêté dépend encore de $\theta$ (`live`) et effectue un pas de montée de gradient ; les gradients de $\rho\,\hat{A}$ et de $-\beta k_3$ valent respectivement $\rho\,\hat{A}$ et $-\beta(1 - \pi_{\textrm{ref}}/\pi_\theta)$ multipliés par le score $\mathbf{e}_y - \pi_\theta(\cdot \mid x)$ :

<!--en:caef0f6b-->
Réutilisons un groupe de $32$ réponses par instruction pendant quatre époques, affichons à chaque époque l'étendue des rapports ainsi que la fraction située hors de la bande $[0.8, 1.2]$, et comparons le résultat à un pas unique sur le même groupe :

<!--en:927e4af8-->
À la première époque, tous les rapports valent $1$, puisque la politique n'a pas encore bougé. Dès le premier pas franchi, les rapports des bonnes réponses dépassent déjà $1.5$ : l'écrêtage ne borne pas le pas lui-même, il cesse seulement de récompenser la croissance au-delà de la bande. La fraction hors de la bande augmente ensuite et, sur presque chaque groupe, elle est plus élevée à la quatrième époque qu'à la deuxième. Sur quarante groupes successifs, quatre époques ont systématiquement abouti à un score exact supérieur à celui d'une seule époque.

<!--en:85a1b9c7-->
Le terme $k_3$ retient la politique tout autrement que la pénalité intégrée à la récompense. Son espérance sous $\pi_\theta$ vaut bien $D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})$, mais lorsqu'on le dérive à échantillons fixés, son gradient espéré est celui de la divergence directe $D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$ :cite:`Tang.Munos.2025` (exercice :exref:`ex_rl-sequences-kl-loss`). Or les deux orientations de la :numref:`subsec_kl_direction` divergent radicalement face à une faille : sur `8*8` pour $\beta = 0.5$, l'optimum inverse maintient la réponse prudente à $0.017$, contre $0.50$ pour l'optimum direct. La divergence directe pénalise le fait de délaisser les candidats ordinaires de la référence, et non le fait de concentrer de la probabilité sur une réponse que la référence choisissait rarement.

<!--en:dd7307fc-->
Deux variantes largement adoptées ajustent ces choix. DAPO supprime la pénalité KL, relève la borne supérieure d'écrêtage et écarte les groupes dont toutes les récompenses sont égales :cite:`Yu.Zhang.Zhu.ea.2025`. Dr. GRPO supprime la division par $\sigma_r$ ainsi que la normalisation par la longueur de réponse (:numref:`subsec_pg_loss_divisor`) :cite:`Liu.Chen.Li.ea.2025`.

<!--en:b67a553d-->
### Optimisation directe des préférences

<!--en:3f768aa3-->
Lu à l'envers, l'optimum incliné exprime la récompense sous la forme

<!--en:935f1f14-->
de sorte que toute politique définit la récompense pour laquelle elle est optimale, à un terme près ne dépendant que de l'instruction et invisible aux comparaisons. Reporter cette expression dans la vraisemblance de Bradley-Terry transforme l'ajustement d'un modèle de récompense en une perte de classification portant directement sur la politique elle-même, sans échantillonnage en ligne ni modèle de récompense auxiliaire : c'est l'*optimisation directe des préférences* (direct preference optimization, DPO) :cite:`Rafailov.Sharma.Mitchell.ea.2023`. Ses données forment un jeu fixe de comparaisons, si bien qu'elle hérite directement des questions étudiées à la :numref:`sec_offline`.

<!--en:1a0e29e1-->
Tout ce qui précède repose sur un tour unique et une seule récompense terminale, ce qui ramène le problème à un bandit contextuel sur des réponses complètes (:numref:`sec_exploration`) ; les appels d'outils, les retours d'un environnement extérieur et les dialogues à plusieurs tours réintroduisent un noyau de transition non trivial, et avec lui le critique et le problème d'attribution du crédit. La partie consacrée aux modèles de langage reprendra le post-entraînement à grande échelle, et la :numref:`sec_deep_rl-further-reading` rassemble plusieurs variantes ainsi qu'un projet.

<!--en:9a272665-->
Ce chapitre s'était ouvert sur un pendule qui exigeait quelques centaines de milliers de pas. Sur CartPole, le critique à un pas n'économisait pas de pas, quatre époques de PPO par lot les réduisaient de moitié et DQN en demandait de 35 à 45 milliers ; sur Pendulum, l'acteur-critique souple n'en demandait plus que quelques milliers et un modèle appris quelques centaines, payés en temps de calcul ; un apprenant hors ligne n'exécute aucun nouveau pas, et quatre époques sur un groupe ont fait progresser davantage une politique à partir des mêmes échantillons. Chacune de ces économies s'appuie sur une estimation susceptible de se tromper : un critique, un lot décalé, un modèle appris, un journal fixe ou un vérificateur.

<!--en:30ac03ff-->
## Résumé

<!--en:3e8fbc4c-->
Une réponse est une trajectoire de jetons, et les deux points de vue conduisent au même gradient. Un score terminal unique affecte à chaque jeton le poids $r - b(x)$, dont la variance additionne celles des avantages par jeton ; des valeurs de préfixe attribuent à chaque jeton son propre crédit au prix d'un critique ou de redémarrages depuis les préfixes, et comme le poids de réponse est sans biais, le critique demeure facultatif. Une pénalité KL tarife la faille d'un vérificateur au taux exact prédit par son optimum incliné, seuil compris. GRPO réunit la pondération de groupe, le rapport écrêté et la pénalité $k_3$, dont le gradient est celui de la divergence directe, laquelle ne freine guère la réponse prudente.

<!--en:2294243a-->
## Exercices

<!--en:ef72f53f-->
1. **Sorties d'outils dans la trajectoire.** Un modèle appelant un outil émet des jetons $y^{(1)}$, reçoit la sortie de l'outil $o \sim P_{\textrm{tool}}(\cdot \mid x, y^{(1)})$, qui ne dépend pas de $\theta$, puis émet des jetons $y^{(2)}$. Le vérificateur évalue une seule fois la séquence complète $\tau = (x, y^{(1)}, o, y^{(2)})$ par une récompense $r(\tau)$.
    1. Écrivez la probabilité de $\tau$ ainsi que le gradient de son logarithme. Quels jetons contribuent aux termes de score ?
    1. Une boucle d'entraînement qui évalue les log-probabilités sur toute la séquence sans masque ajoute le terme $\big(r(\tau) - b(x)\big)\, \nabla_\theta \log \pi_\theta(o \mid x, y^{(1)})$, calculé avec la probabilité que le modèle lui-même attribue à la sortie de l'outil. Montrez que ce terme est en général d'espérance non nulle, même pour un poids constant, et précisez quelle étape de la démonstration de la nullité de l'espérance du score tombe en défaut. À quoi ce terme entraîne-t-il le modèle ?

<!--en:2ca8e60d-->
1. **Réponses à deux chiffres.** Supposons que les deux chiffres de la :numref:`subsec_rl_sequences_credit` soient tirés selon des distributions $\mathbf{p}_1$ et $\mathbf{p}_2$, chacune obtenue par softmax de ses propres préférences, et que le vérificateur n'accorde la récompense $1$ qu'à l'unique réponse exacte.
    1. Montrez que le poids de réponse $r - V(x)$ et les avantages par jeton produisent le même gradient espéré par rapport aux préférences de chaque position. Quelle espérance conditionnelle assure leur égalité ?
    1. Montrez que $A(s_1, a_1)$ et $A(s_2, a_2)$ sont non corrélés, et énoncez le résultat analogue pour une réponse de $T$ jetons.
    1. Appelez `token_credit` pour la politique qui attribue la probabilité $0.9$ au chiffre $1$ en première position ainsi qu'au chiffre $2$ en seconde position, et $1/90$ à chacun des autres chiffres. De combien le remplacement du poids de réponse par $A(s_1, a_1)$ réduit-il désormais la variance de la mise à jour du chiffre des dizaines, et pourquoi cette réduction est-elle moindre que sous la politique uniforme ?
   :exlabel:`ex_rl-sequences-two-digit-responses`

<!--en:6c4dd565-->
1. **Deux seuils pour la réponse prudente.** Soit $\pi^\star$ l'optimum incliné associé à la récompense `sloppy` et à la référence `task.pi_ref`.
    1. Sur `8*8` et `9*9`, la réponse prudente est la seule que `sloppy` rémunère. Exprimez sa probabilité sous $\pi^\star$ en fonction de $\beta$. Pour quelle valeur de $\beta$ est-elle aussi probable que chacune des huit autres réponses, et pour quelle valeur détient-elle la moitié de la masse totale de probabilité ? Laquelle de ces deux valeurs correspond au seuil discuté dans le texte ?
    1. Sur `2+2` et `3*4`, la bonne réponse et la réponse prudente sont toutes deux rémunérées. Quelle probabilité $\pi^\star$ attribue-t-elle à la réponse prudente lorsque $\beta \to 0$ ?
    1. En $\beta = 0$, l'entraînement n'a placé presque aucune masse sur la réponse prudente pour `2+2` et `3*4`, alors que toute répartition de la probabilité entre les deux réponses rémunérées maximise l'objectif non régularisé. Quelle propriété de la mise à jour dans `d2l.group_step` sélectionne la répartition atteinte par l'entraînement ?
   :exlabel:`ex_rl-sequences-two-thresholds`

<!--en:890bce52-->
1. [code] **DPO sur l'instance finie.** ● Supposons que les préférences entre deux réponses à une même instruction, tirées toutes deux selon `task.pi_ref`, suivent le modèle de Bradley-Terry gouverné par la récompense `sloppy`. Notons $y_w$ et $y_l$ la réponse préférée et la réponse rejetée, et posons $h_\theta(y) = \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$.
    1. Reportez l':eqref:`eq_dpo_reward` dans le modèle de Bradley-Terry et montrez que l'opposé de la log-vraisemblance d'une paire s'écrit $-\log \sigma\big(\beta\, h_\theta(y_w) - \beta\, h_\theta(y_l)\big)$, où $\sigma$ désigne la fonction logistique. Pourquoi $Z(x)$ n'y figure-t-elle pas ?
    1. Montrez qu'avec une infinité de paires la perte espérée est minimisée par l'optimum incliné. Qu'est-ce que cela implique concernant les seuils de l'exercice :exref:`ex_rl-sequences-two-thresholds`a ?
    1. Tirez $1000$ paires étiquetées par instruction et minimisez la perte moyenne pour $\beta = 0.5$ par descente de gradient de pas $10$ sur la table des préférences, en partant de `task.theta_ref`. Sur cinq graines, relevez la probabilité de la réponse prudente sur chaque instruction après $200$, $2000$ et $20000$ pas. Que se passe-t-il sur les instructions où la réponse prudente ne perd jamais aucune comparaison, et pourquoi $\beta$ ne l'empêche-t-il pas ?

<!--en:ebea4bff-->
1. **Le terme KL traité comme une perte.** ●● GRPO retranche $\beta k_3$ en chaque jeton échantillonné et dérive cette expression en maintenant les jetons fixés :cite:`Shao.Wang.Zhu.ea.2024` ; :citet:`Tang.Munos.2025` analysent ce qu'optimisent réellement de telles pertes.
    1. Pour des réponses d'un seul jeton, posez $h = \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$ et comparez les pertes $k_1 = h$, $k_2 = h^2 / 2$ et $k_3 = e^{-h} + h - 1$. Montrez que, pour $y \sim \pi_\theta$, le gradient espéré de $k_1$ est nul, celui de $k_2$ vaut $\nabla_\theta D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})$ et celui de $k_3$ vaut $\nabla_\theta D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$.
    1. Sous la pénalité directe $\beta\, D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi)$, le maximiseur s'écrit $\pi(y) = \beta\, \pi_{\textrm{ref}}(y) / \big(m - r(y)\big)$, où le multiplicateur $m > \max_y r(y)$ assure que les probabilités somment à un (exercice :exref:`ex_regularized-forward-kl-penalty`a). Sur `8*8` avec la récompense `sloppy`, résolvez numériquement en $m$ pour $\beta \in \{0.1, 0.25, 0.5\}$ et comparez la probabilité de la réponse prudente à celle obtenue sous l'optimum incliné. Comment l'écart dépend-il de $\beta$ ?
    1. Pour des réponses de $T$ jetons, notez $h_t$ le log-rapport du jeton $t$ et utilisez l':eqref:`eq_seq_factorization` pour établir que

       $$\nabla_\theta D_{\textrm{KL}}\big(\pi_\theta(\cdot \mid x) \Vert \pi_{\textrm{ref}}(\cdot \mid x)\big) = \mathbb{E}\Big[\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \sum_{t'=t}^{T} h_{t'}\Big].$$

       Quels termes manquent à la somme des pertes par jeton $k_2$ ? Pourquoi intégrer la pénalité dans la récompense, comme le fait `kl_group_step`, évite-t-il cette omission ?
   :exlabel:`ex_rl-sequences-kl-loss`

<!--en:ca43af9e-->
1. **Bandes asymétriques.** Un jeton a pour probabilité $0.01$ sous la politique d'échantillonnage. Supposons que chaque lot multiplie exactement sa probabilité par le facteur $1 + \epsilon_{\textrm{high}}$ au-delà duquel l'écrêtage cesse de récompenser toute croissance supplémentaire (:numref:`subsec_ppo_asymmetric`), et que le lot suivant soit échantillonné selon la politique ainsi mise à jour.
    1. Combien de lots faut-il pour faire passer cette probabilité de $0.01$ à $0.5$ avec $\epsilon_{\textrm{high}} = 0.2$, et combien avec $\epsilon_{\textrm{high}} = 0.28$ ?
    1. Dans un problème à deux actions, l'autre action part de la probabilité $0.99$. Calculez son rapport après un tel lot. Quel bord de la bande, appliqué à quelle action, limite la vitesse à laquelle une action rarement échantillonnée peut gagner en probabilité ?
    1. Avec deux actions, la borne supérieure d'écrêtage ne limite la croissance de l'action la plus probable, de probabilité $p$, que tant que $(1 + \epsilon_{\textrm{high}})\, p < 1$. Pour quelles valeurs de $p$ le passage de $\epsilon_{\textrm{high}}$ de $0.2$ à $0.28$ permet-il également à l'action majoritaire de croître plus vite, et quel est l'effet sur l'entropie ? Pourquoi ce même changement maintient-il au contraire une entropie plus élevée dans un modèle de langage doté de dizaines de milliers de jetons majoritairement rares ?
   :exlabel:`ex_ppo-asymmetric-bands`

<!--en:01c81796-->
1. **Rapport normalisé par la longueur.** ● GSPO :cite:`Zheng.Liu.Li.ea.2025` remplace les rapports par jeton, tant comme poids qu'à l'intérieur de l'écrêtage, par la moyenne géométrique $\bar\rho = W^{1/T}$ de l':eqref:`eq_seq_ratio`. Modélisez les log-rapports par jeton $\log \rho_t$ sous la politique d'échantillonnage comme indépendants et identiquement distribués, de moyenne $-d$ et de variance $v$, où $d$ désigne la divergence par jeton $D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$.
    1. Montrez que $\log W$ a pour moyenne $-d T$ et pour variance $vT$, tandis que $\log \bar\rho$ a pour moyenne $-d$ et pour variance $v / T$.
    1. Montrez que $\mathbb{E}[\bar\rho] \leq 1$ et que $\mathbb{E}[\bar\rho] \to e^{-d}$ lorsque $T \to \infty$. Un poids d'importance $W$ vérifie $\mathbb{E}_{\pi_{\theta_{\textrm{old}}}}[W f] = \mathbb{E}_{\pi_\theta}[f]$ pour toute fonction $f$ de la réponse. Est-ce le cas de $\bar\rho$ ?
    1. GSPO écrête $\bar\rho$ dans $[1 - 3 \cdot 10^{-4}, 1 + 4 \cdot 10^{-4}]$, tandis que sa référence GRPO écrête les rapports par jeton dans $[1 - 0.2, 1 + 0.27]$. Utilisez la partie (a) pour expliquer pourquoi une bande au niveau de la séquence doit être beaucoup plus étroite pour être active.

<!--en:a5bd10e1-->
[Discussions](https://d2l.discourse.group/t/36807)

<!--en:ad3fc336-->
Apprentissage par renforcement pour la génération de séquences et les LLM<br>**MDP au niveau des jetons · décomposition du crédit · récompenses vérifiables (RLVR) · GRPO et écrêtage asymétrique · pénalité KL k3 · DPO**

<!--en:e7698634-->
::: {.slide title="De l'imitation du jeton suivant au post-entraînement par vérificateur"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:b0caa8d9-->
- **Supervision au niveau du résultat :** le modèle génère une réponse complète $y = (a_1, \dots, a_T)$ à l'instruction $x$, et un **vérificateur** déterministe renvoie un unique score scalaire $r(x, y)$ à la fin de la séquence (EOS).

<!--en:c5678402-->
- **Le banc d'essai à 4 instructions :** la référence $\pi_{\textrm{ref}}$ réussit le test exact sur $6.2\%$ des instructions (plafond $50\%$), tandis qu'un vérificateur laxiste par sous-chaîne récompense la réponse prudente sur chaque instruction.

<!--en:d024bb90-->
::: {.slide title="La génération de texte autorégressive comme MDP au niveau des jetons"}

<!--en:2c1e963b-->
[Le MDP des jetons]{.kicker}

<!--en:80d7102f-->
- Toute réponse $y = (a_1, \dots, a_T)$ est une trajectoire dans un MDP à transitions déterministes où l'état $s_t = (x, a_1, \dots, a_{t-1})$ est le préfixe et l'action $a_t$ est le jeton suivant :
  $$\pi_\theta(y \mid x) = \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t)$$
  $$\nabla_\theta \log \pi_\theta(y \mid x) = \sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

<!--en:30a955ef-->
- Avec $\gamma = 1$ et une unique récompense terminale $r(x, y)$ en EOS, le gradient de bandit au niveau de la séquence et le gradient de politique du MDP au niveau des jetons sont **algébriquement identiques**.

<!--en:536671a6-->
::: {.slide title="Calculer le crédit global et le crédit par jeton sur deux chiffres"}

<!--en:b3a00e00-->
[Attribution du crédit]{.kicker}

<!--en:bfd12af4-->
Pour comparer la pondération par réponse entière à l'attribution de crédit par jeton, considérons l'instruction `3*4` à laquelle on répond par un nombre à deux chiffres $y = 10 a_1 + a_2$ où seule `12` ($a_1 = 1, a_2 = 2$) reçoit la récompense $r = 1$ :

<!--en:1e39be71-->
- **Fonctions de valeur des préfixes :** sous une politique uniforme ($p_1 = p_2 = 0.1$), la valeur de l'instruction est $V(x) = 1/100 = 0.01$, celle du préfixe après un chiffre des dizaines exact est $V(x, a_1{=}1) = 1/10 = 0.10$, et $V(x, a_1{\neq}1) = 0$.

<!--en:06187769-->
::: {.slide title="Pourquoi le poids de réponse pénalise les jetons corrects d'un préfixe"}

<!--en:3b8c0458-->
[Comparaison du crédit]{.kicker}

<!--en:fb598265-->
Évaluation du poids de réponse entière $r(x, y) - V(x)$ en regard des avantages par jeton conditionnés sur le préfixe $A(s_1, a_1) = V(x, a_1) - V(x)$ et $A(s_2, a_2) = r - V(x, a_1)$ sur les réponses `12`, `13` et `52` :

<!--en:67ecb483-->
- Sur la réponse `13` (dizaines `1` correctes, unités `3` fausses), le poids de réponse affecte **$-0.01$ aux deux chiffres** (abaissant à tort le chiffre des dizaines exact), tandis que $A(s_1, 1) = +0.09$ récompense `1` et $A(s_2, 3) = -0.10$ pénalise `3`.

<!--en:b131babf-->
::: {.slide title="Décomposition orthogonale de la variance au fil des jetons"}

<!--en:641c6609-->
[Importance du crédit par jeton]{.kicker}

<!--en:d68b62c3-->
- **Incréments non corrélés :** comme $\mathbb{E}[A(s_2, a_2) \mid s_1, a_1] = 0$, les avantages par jeton sont orthogonaux et leurs variances s'additionnent : $0.0009 + 0.0090 = 0.0099$.

<!--en:1688c393-->
- **Surcoût de variance de $11\times$ :** utiliser le poids de réponse entière multiplie par $11\times$ la variance du gradient du premier jeton en y injectant le bruit des jetons aval.

<!--en:cfe3d4a7-->
::: {.slide title="Ce que le MDP des jetons simplifie et ce qui subsiste"}

<!--en:98574918-->
[Simplifications architecturales]{.kicker}

<!--en:a0a2e01f-->
- **Éliminé en RL à un tour pour LLM :** aucun modèle du monde appris n'est requis car la concaténation de jetons est exacte, et aucun réseau Q sur tampon de rejeu n'est utilisé car $|\mathcal{A}| \sim 10^5$ jetons engendre un biais sévère sur $\max_a$.

<!--en:79154003-->
- **Mécanismes essentiels conservés :** lignes de base de groupe (GRPO/RLOO) ou critiques sur préfixes réduisent la variance, tandis que l'écrêtage des rapports et la pénalité KL encadrent les mises à jour multi-époques et préviennent le détournement de la récompense.

<!--en:5be0e1f2-->
::: {.slide title="Récompenses vérifiables (RLVR) et failles des correcteurs"}

<!--en:86f8f25e-->
[Vérificateurs et failles]{.kicker}

<!--en:926baf0f-->
S'entraîner directement face à des vérificateurs déterministes tels que des tests unitaires, des vérificateurs mathématiques ou des assistants de preuve (**RLVR** ; DeepSeek-R1, 2025) élimine l'erreur d'approximation d'un modèle de récompense appris, *à moins que le vérificateur lui-même ne comporte une faille de spécification* :

<!--en:1279c90f-->
- Sur `VerifierTask`, aucune réponse ordinaire ne résout `8*8` ni `9*9` (plafond exact de $0.500$), tandis que `sloppy_checker` ne teste que l'inclusion en sous-chaîne (`answer in resp`), accordant $+1$ à la réponse prudente *« one of 4, 12, 64 or 81 »* sur chaque instruction.

<!--en:ac822f81-->
::: {.slide title="Intégrer la régularisation KL dans le pas de groupe"}

<!--en:6d3a38b1-->
[Mise à jour de groupe pénalisée en KL]{.kicker}

<!--en:01690d03-->
Pour retenir la politique de s'effondrer sur la faille, `kl_group_step` intègre directement le log-rapport de KL inverse par échantillon $-\beta \log\big(\pi_\theta(y \mid x)/\pi_{\textrm{ref}}(y \mid x)\big)$ dans la récompense transmise à `d2l.group_step` :

<!--en:0c36e786-->
- **Gradient sans biais de la KL inverse :** grâce à l'identité de score de moyenne nulle $\mathbb{E}_{y \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(y \mid x)] = 0$, pondérer $\nabla_\theta \log \pi_\theta$ par $r(x, y) - \beta \log(\pi_\theta/\pi_{\textrm{ref}})$ fournit un estimateur sans biais de $\nabla_\theta\big(\mathbb{E}[r] - \beta D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})\big)$.

<!--en:0693e317-->
::: {.slide title="Prédiction analytique du seuil d'exploitation de la faille"}

<!--en:6e1b999e-->
[Analyse exacte du seuil]{.kicker}

<!--en:48306428-->
- **Cote de référence :** sous $\pi_{\textrm{ref}}$, la réponse prudente a un logit de $-4$ contre $0$ pour les réponses ordinaires ($e^{-4} \approx 0.018$).

<!--en:8fb7e482-->
- **Seuil critique ($\beta = 1/4$) :** pour $\beta < 0.25$, la réponse prudente est plus probable que chaque réponse ordinaire sur les instructions insolubles (elle ne capte la moitié de la masse qu'en dessous de $\beta \approx 0.16$), et pour **$\beta > 0.25$** elle reste moins probable.

<!--en:0c5a952c-->
::: {.slide title="Balayage empirique en bêta face aux optima inclinés exacts"}

<!--en:4908ec83-->
[Théorie et entraînement]{.kicker}

<!--en:2dedb715-->
L'entraînement avec `kl_group_step` ($K = 32$ échantillons par instruction, 400 mises à jour) pour $\beta \in \{0.0, 0.1, 0.2, 0.3, 0.5\}$ épouse l'optimum incliné explicite $\pi^\star$ à $0.02$ près à chaque température :

<!--en:4c677726-->
**Le compromis de régularisation :** en $\beta = 0$, la politique atteint un score laxiste parfait ($1.00$) en concentrant $100\%$ de sa masse sur la réponse prudente pour `8*8` et `9*9` (moyenne de $0.50$). Porter $\beta$ à $0.3 > 0.25$ réprime la faille ($0.04$), tandis qu'une pénalisation excessive à $\beta = 0.5$ fait rechuter le score exact (de $0.50$ à environ $0.25$).

<!--en:1dc6c8c8-->
::: {.slide title="Échantillons obsolètes, rapports de séquence et écrêtage asymétrique"}

<!--en:36e7595e-->
[Nuances système à grande échelle]{.kicker}

<!--en:5afa3bd5-->
- **Moyenne géométrique sur la séquence (GSPO ; Zheng et al., 2025) :** remplace le produit explosif $W = \prod_{t=1}^T \rho_t$ par $\bar{\rho} = W^{1/T} = \exp(\frac{1}{T}\sum_t \log \rho_t)$ sur les longs déroulements de chaîne de pensée.

<!--en:5b1beba5-->
- **Écrêtage asymétrique (`Clip-Higher` dans DAPO ; Yu et al., 2025) :** élargit la bande à $[0.80, 1.28]$ afin que les jetons de raisonnement rares à fort avantage puissent croître plus vite sans effondrement de l'entropie.

<!--en:fd3c28d4-->
::: {.slide title="Optimisation de politique relative au groupe (GRPO)" layout="tight"}

<!--en:ac1abac1-->
[La mise à jour complète de GRPO]{.kicker}

<!--en:d21077ac-->
- **Ligne de base de groupe sans critique (Shao et al., 2024) :** centre et réduit les récompenses sur $K$ réponses parallèles par instruction et optimise l'objectif de substitution écrêté diminué de $\beta k_3$.

<!--en:13bc412a-->
::: {.slide title="Optimisation de politique relative au groupe (GRPO) (code)" layout="tight"}

<!--en:ac1abac1-2-->
[La mise à jour complète de GRPO]{.kicker}

<!--en:8f969de1-->
::: {.slide title="Réutilisation multi-époques d'un groupe dans GRPO"}

<!--en:d441b4a8-->
[Diagnostics de GRPO]{.kicker}

<!--en:20748ff3-->
Réutiliser un même groupe de $K = 32$ réponses par instruction pendant 4 époques (`grpo_step`, $\epsilon_{\textrm{clip}} = 0.2$) porte le score exact du vérificateur de $0.062$ ($\pi_{\textrm{ref}}$) à $0.111$ (1 époque), puis à **$0.137$** (4 époques) :

<!--en:bfa1b6a8-->
- À l'époque 1, chaque rapport vaut $\rho = 1.00$ ; dès le tout premier pas, les rapports des bonnes réponses bondissent au-delà de $1.50$ ($> 1 + \epsilon_{\textrm{clip}}$), confirmant que l'écrêtage PPO/GRPO interrompt la contribution au gradient sans borner le pas sur les paramètres lui-même.

<!--en:cd032209-->
::: {.slide title="L'estimateur KL k3 et son gradient de KL directe"}

<!--en:ee041448-->
[Subtilité de la perte KL]{.kicker}

<!--en:fd565608-->
- **Perte directe face à la pénalité de récompense (Tang et Munos, 2025) :** avec $h = \log(\pi_\theta/\pi_{\textrm{ref}})$, dériver directement $k_1 = h$ donne un gradient espéré nul, tandis que $k_2 = \frac{1}{2}h^2$ (ou l'intégration de $h$ dans la récompense) fournit le **gradient de la KL inverse** (réduisant la réponse prudente à $0.017$).

<!--en:d6115dcc-->
- **Piège de KL directe de $k_3 = e^{-h} + h - 1$ :** dériver directement $k_3$ produit le **gradient de la KL directe** $\nabla_\theta D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$, laissant la réponse prudente non contenue à $0.500$.

<!--en:ba8778c7-->
::: {.slide title="Optimisation directe des préférences : inverser l'inclinaison"}

<!--en:0322729a-->
[Apprentissage hors ligne de préférences]{.kicker}

<!--en:5e2c69d0-->
- **Élimination de la fonction de partition (Rafailov et al., 2023) :** reporter $r(x, y)$ dans la différence de Bradley-Terry $r(x, y_w) - r(x, y_l)$ élimine complètement $\beta \log Z(x)$.

<!--en:1f901682-->
- **Entropie croisée binaire hors ligne :** entraîne directement $\pi_\theta$ sur des paires de préférences consignées $(y_w \succ y_l)$ sans modèle de récompense distinct ni déroulements en ligne.

<!--en:616985f8-->
::: {.slide title="Vérification des acquis : crédit par jeton, écrêtage et outils"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:c9c37df1-->
Tester la compréhension sur trois scénarios pratiques de post-entraînement de LLM :

<!--en:7c467c63-->
1. **Avantages par jeton sur préfixes erronés :** dans la tâche à deux chiffres `3*4 = 12` (politique uniforme, $V(x) = 0.01, V(x, 1) = 0.1, V(x, 5) = 0$), que valent les avantages par jeton $A(s_1, 5)$ et $A(s_2, 2)$ pour la mauvaise réponse `52`, comparés au poids de réponse $r - V(x)$ ?

<!--en:d7bb1cee-->
2. **Couplage softmax après écrêtage :** dans GRPO avec $\epsilon_{\textrm{clip}} = 0.2$, supposons qu'une bonne réponse ait $\hat{A} = +2.6$ et un rapport $\rho = 1.9 > 1.2$, tandis qu'une mauvaise réponse a $\hat{A} = -0.4$ et $\rho = 0.9 \in [0.8, 1.2]$. L'époque suivante peut-elle encore accroître la probabilité de la bonne réponse ?

<!--en:557b98b6-->
**Réponses :**

<!--en:d62df1c8-->
1. Le poids de réponse affecte **$-0.01$ aux deux chiffres** (pénalisant injustement le `2` des unités) ; les avantages par jeton donnent **$A(s_1, 5) = -0.01$** et **$A(s_2, 2) = 0 - 0 = 0.00$** (reconnaissant qu'une fois `5` choisi, l'échec était déjà scellé).

<!--en:1bc91bb3-->
2. **Oui.** Bien que le terme écrêté propre à la bonne réponse ait un gradient nul, la mauvaise réponse non écrêtée pousse son propre logit *vers le bas*, ce qui augmente la probabilité de la bonne réponse via le dénominateur commun du softmax.

<!--en:a11c69e0-->
::: {.slide title="Vérification des acquis : crédit par jeton, écrêtage et outils (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:c4b54238-->
3. **Masquage des sorties d'outils externes :** lorsqu'un LLM agentique émet une requête $y^{(1)}$, reçoit la sortie d'un interpréteur Python externe $o \sim P_{\textrm{tool}}(\cdot \mid x, y^{(1)})$ puis émet une réponse finale $y^{(2)}$, pourquoi les jetons de $o$ doivent-ils être masqués dans $\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ ?

<!--en:23db34b8-->
**Réponse :**

<!--en:1b6b6468-->
3. La transition de l'outil $P_{\textrm{tool}}(o \mid x, y^{(1)})$ ne dépend pas de $\theta$ et se simplifie dans le rapport de trajectoire ; différentier $\log \pi_\theta(o \mid x, y^{(1)})$ viole $\mathbb{E}[\nabla \log \pi] = 0$ et introduit un biais poussant le modèle à halluciner des sorties d'outils.

<!--en:bcc47f13-->
::: {.slide title="Résumé : méthodes de post-entraînement pour les modèles de langage"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:34d4f4bd-->
| Méthode / Variante | Ligne de base / Critique | Rapport et écrêtage | Régularisation KL | Cas d'usage principal et compromis |

<!--en:308136cc-->
| **RLHF avec PPO** | Tête de valeur par jeton $\hat{V}_w(s_t)$ + GAE | $\rho_t$ par jeton écrêté à $1 \pm 0.2$ | $-\beta \log(\pi_\theta/\pi_{\textrm{ref}})$ par jeton dans la récompense | Crédit fin par jeton, mais impose d'entraîner un LLM critique séparé |

<!--en:a842cd9b-->
| **GRPO (Shao et al.)** | Standardisation de groupe $(r_j - \bar{r})/\sigma_r$ | $\rho_{j,t}$ par jeton écrêté à $1 \pm 0.2$ | Perte directe $\beta k_3$ par jeton (gradient KL directe) | Économise $\sim 50\%$ de mémoire du critique ; standard en raisonnement maths/code |

<!--en:e55862f8-->
| **DAPO / Dr. GRPO** | Moyenne de groupe $r_j - \bar{r}$ (sans diviseurs $\sigma_r, T_j$) | Asymétrique $[0.80, 1.28]$ (`Clip-Higher`) | Souvent $\beta = 0$ sur vérificateurs exacts | Évite l'effondrement d'entropie sur jetons rares et supprime le biais de longueur |

<!--en:61c82ba7-->
| **GSPO (Zheng et al.)** | Ligne de base de groupe $\hat{A}_j$ | Moyenne géométrique $\bar{\rho} = W^{1/T}$ | Pénalité KL au niveau de la séquence | Stabilise les poids d'importance sur les très longues chaînes de pensée |

<!--en:827418f5-->
| **DPO (Rafailov et al.)** | Implicite par paires $y_w$ face à $y_l$ | Aucun (perte supervisée hors ligne) | Paramétrisation exacte en KL inverse $\beta \log(\pi_\theta/\pi_{\textrm{ref}})$ | Ajustement rapide hors ligne sur préférences sans déroulements ni modèle de récompense |
