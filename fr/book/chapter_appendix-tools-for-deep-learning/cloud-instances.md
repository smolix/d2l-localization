<!--en:48166296-->
# Informatique en nuage

<!--en:f354a725-->
La plupart des lecteurs exécutent les notebooks de ce livre sur un ordinateur portable, un GPU de bureau ou un service hébergé tel que Colab (:numref:`sec_hosted_notebooks`). Tôt ou tard, un projet dépasse ces trois options : le prétraitement dure plus longtemps qu'une session hébergée, un modèle exige 80 GB de mémoire d'accélérateur, ou une expérience mobilise plusieurs GPU simultanément. La réponse habituelle consiste à louer une machine à l'heure, ce qui soulève deux questions : quelle machine louer et combien coûtera un résultat mené à terme ? Et comment travailler sur une machine susceptible de disparaître à tout instant ?

<!--en:e15a7879-->
Les tarifs évoluent chaque mois ; les chiffres ci-dessous constituent donc des exemples datés et non un catalogue. Deux principes leur survivent : on choisit une machine selon son coût par résultat achevé plutôt que selon son tarif horaire, et l'on traite toute instance louée comme jetable, en copiant tout ce qui compte vers un stockage durable avant sa suppression. Les notebooks du livre demandent un matériel modeste : ils sont exécutés sur des cartes RTX 4090 de 24 GB et la plupart utilisent moins de 8 GB, de sorte qu'une location de 24 GB suffit pour chaque notebook mono-GPU. Seules les sections multi-GPU du :numref:`chap_performance` requièrent plus d'une carte.

<!--en:0b494136-->
## Le marché de la location

<!--en:039d70c2-->
### Trois catégories de fournisseurs

<!--en:30316478-->
La location de GPU est proposée par trois types d'entreprises, qui se distinguent moins par le matériel lui-même que par les services qui l'entourent et par l'opérateur qui l'exploite (:numref:`fig_tools_cloud_spectrum`).

<!--en:f33c04bb-->
![Les offres en nuage arbitrent entre intégration gérée et gouvernance d'un côté, dispersion des prix et responsabilité opérationnelle de l'autre.](../img/tools-cloud-spectrum.svg)

<!--en:6c780629-->
* **Les hyperscalers** tels qu'AWS, Google Cloud et Microsoft Azure vendent des GPU au sein d'un nuage complet : gestion des identités, réseaux virtuels, stockage géré et l'ensemble des services connexes. Leurs prix GPU à la demande sont les plus élevés, et les plus grandes instances exigent souvent une demande de quota ou un contact commercial. Ils conviennent aux travaux dont les données résident déjà dans ce nuage, aux activités soumises à des exigences de conformité et aux entraînements intégrés à un système géré plus vaste. Google loue également des TPU, qui exécutent le code JAX de ce livre ; une puce v5e coûte 1,20 dollar de l'heure en novembre 2026.

<!--en:0444c838-->
* **Les spécialistes GPU** tels que Lambda, Nebius, Voltage Park et CoreWeave louent des accélérateurs dotés d'une interconnexion rapide et d'images logicielles pour l'apprentissage automatique, sans guère plus. En novembre 2026, un H100 coûte environ de 2 à 6 dollars par heure-GPU dans cette catégorie, et Lambda, Nebius ainsi que Voltage Park permettent à un nouveau compte d'en lancer un sans passer par un service commercial. Cette catégorie convient aux entraînements conséquents qui n'ont pas besoin des autres services d'un hyperscaler.

<!--en:821cbf86-->
* **Les places de marché** (marketplaces) telles que Vast.ai et RunPod agrègent des machines issues de nombreux opérateurs indépendants, y compris des GPU grand public que les grands nuages ne proposent pas. Elles affichent les tarifs horaires les plus bas : en novembre 2026, une RTX 4090 de 0,30 à 0,50 dollar de l'heure et un H100 à partir d'environ 1,80 dollar. La qualité varie selon l'annonce : la fiabilité de l'hôte, la vitesse du disque et la qualité du réseau diffèrent d'un hôte à l'autre, et le code s'exécute sur la machine d'un inconnu. Cela convient aux travaux pratiques et aux données publiques, mais est inapproprié pour toute donnée sensible, à moins d'exécuter la tâche sur une offre de centre de données vérifié telle que le Secure Cloud de RunPod.

<!--en:e7ccf5d8-->
### Aperçu tarifaire daté

<!--en:2a678855-->
Les tarifs varient selon la région, la disponibilité, la durée d'engagement et l'hôte. Le :numref:`tab_cloud_prices` illustre l'écart entre les catégories ; vérifiez les tarifs en vigueur avant de réserver.

<!--en:6a1855b9-->
:Aperçu des tarifs de location GPU à la demande, par GPU (novembre 2026)

<!--en:03395bfe-->
| Fournisseur (catégorie) | Option GPU économique | ≈ USD/h | 1× H100 80 GB ≈ USD/h |

<!--en:abed5e1b-->
| Vast.ai (place de marché) | RTX 4090 24 GB | 0,30–0,50 | 1,80–2,40 |

<!--en:55559b2c-->
| RunPod (place de marché) | RTX 4090 24 GB | 0,34–0,89 | 1,99–3,99 |

<!--en:a5ceef48-->
| Lambda (spécialiste) | A100 40 GB | 1,99 | 3,29–4,29 |

<!--en:59e0af8d-->
| Nebius (spécialiste) | RTX PRO 6000 96 GB | 1,80 | 4,50 |

<!--en:cd8e0177-->
| Voltage Park (spécialiste) | H100 80 GB (seul tarif affiché) | 1,99 | 1,99 |

<!--en:364ebbcb-->
| AWS (hyperscaler) | L4 24 GB (g6.xlarge) | 0,80 | 6,88 (p5) |

<!--en:14e4eafc-->
| Azure (hyperscaler) | T4 16 GB (NC4as T4 v3) | 0,53 | 6,98 (NC40ads H100 v5, 94 GB) |

<!--en:90ef12ac-->
| Google Cloud (hyperscaler) | L4 24 GB (g2-standard-4) | 0,71 | ≈ 11 (A3 à 8 GPU) |

<!--en:4e94d595-->
Les fourchettes de RunPod vont des hôtes communautaires à son offre en centre de données. L'instance H100 mono-GPU d'Azure embarque le H100 NVL de 94 GB. Google Cloud ne vend le H100 à la demande que sous forme de machine à 8 GPU, avec un prix indiqué par GPU.

<!--en:a6cce338-->
Deux nuances s'imposent. Premièrement, le prix des nœuds multi-GPU évolue à peu près linéairement avec le nombre de GPU, mais pas leur interconnexion : une machine 8×H100 reliée par NVLink est un tout autre outil que huit cartes en PCIe, et les entraînements intensifs en communications (:numref:`sec_training_systems`) révèlent nettement l'écart. Deuxièmement, une génération plus récente n'est pas toujours moins coûteuse par unité de travail : en novembre 2026, les instances B200 coûtent environ de 7 à 14 dollars par heure-GPU et ne deviennent rentables que lorsqu'une tâche exploite leur mémoire accrue et leur débit FP8/FP4.

<!--en:3b626a76-->
### Coût par résultat achevé

<!--en:af6755f3-->
Le tarif horaire n'est que la part la plus visible d'un total qui comprend également le temps de configuration, le temps d'inactivité pendant le débogage, le stockage qui continue d'être facturé après l'exécution, les frais de *trafic sortant* (egress) et le temps d'ingénierie. Un GPU plus rapide et plus cher à l'heure peut donc réduire le coût d'une expérience *achevée*. Le modèle ci-dessous détermine lequel de trois GPU de place de marché termine une tâche au moindre coût lorsque celle-ci prend huit heures sur le plus lent. Réexécutez-le avec vos propres hypothèses :

<!--en:d4185e1b-->
Les factures s'élèvent à 5,40 dollars, 8,60 dollars et 9,92 dollars, ce qui avantage la carte bon marché sur la facture brute. Une demi-heure de temps d'ingénieur porte les totaux à 35,40 dollars, 38,60 dollars et 39,92 dollars, bien plus proches mais dans le même ordre. Si la carte lente nécessite un cycle de débogage d'une demi-heure de plus que la rapide, son total dépasse 65 dollars et l'ordre s'inverse : le nombre de cycles d'itération a donc autant sa place dans le modèle de coût que le prix horaire. L'ampleur de la charge compte plus encore : un *réglage fin* (fine-tuning) par LoRA d'un modèle 7B peut prendre quelques heures sur un GPU grand public, tandis que le préentraînement d'un petit modèle de langage peut exiger des milliers d'heures-GPU. Estimez la charge de travail avant de comparer de faibles écarts de tarif horaire.

<!--en:89cb8cd2-->
Deux postes de coût passent facilement inaperçus :

<!--en:870a1ee4-->
* **La capacité spot et interruptible** bénéficie souvent d'une remise de moitié ou davantage et convient aux tâches qui sauvegardent des *points de contrôle* (checkpoint) et reprennent proprement (:numref:`sec_training_systems`), mais non aux sessions interactives ni aux exécutions sans point de contrôle. AWS prévient deux minutes à l'avance, Google Cloud accorde par défaut un délai d'arrêt d'au plus 30 secondes, et une instance interruptible Vast.ai s'arrête en tuant ses processus dès qu'une enchère supérieure survient. Testez la reprise avant le long calcul, et non pendant celui-ci.

<!--en:4031bbf8-->
* **Les frais de trafic sortant.** En novembre 2026, AWS et Azure facturent environ 0,09 dollar par GB envoyé vers Internet au-delà des 100 premiers GB mensuels. Télécharger quotidiennement un point de contrôle de 140 GB pendant un mois coûte environ 370 dollars, soit davantage que de faire tourner une RTX 4090 de place de marché en continu (720 heures à 0,44 dollar, soit environ 320 dollars). Conservez données et calcul dans la même région et privilégiez les fournisseurs qui ne facturent pas le trafic sortant, dont RunPod, lorsqu'un flux de travail déplace des artefacts volumineux.

<!--en:a45e3f3e-->
## Travailler sur une machine louée

<!--en:181ce5c9-->
### Configuration et vérifications de l'instance

<!--en:444ebe16-->
Une nouvelle instance est une machine inconnue, et les premières minutes passées dessus décident si l'on peut lui confier un long calcul. Partez de l'image d'apprentissage profond courante du fournisseur, où les pilotes, CUDA et le moteur de conteneurs sont préinstallés ; une image système nue exige une installation qu'il faudra aussi reproduire par la suite. Connectez-vous au moyen du tunnel SSH de la :numref:`sec_interactive_development`, qui fonctionne de la même façon chez tous les fournisseurs, ou avec Visual Studio Code Remote SSH. Lancez les tâches longues sous `tmux` afin qu'une coupure SSH n'interrompe pas l'entraînement, et vérifiez d'abord la machine :

<!--en:501c4493-->
Un court *test de fumée* (smoke test) – faire passer un lot dans le modèle, puis écrire et relire un point de contrôle – détecte des anomalies qui échappent aux indicateurs d'état du fournisseur : pilotes défaillants, disques pleins, montages en lecture seule et jeux de données transmis trop lentement pour alimenter le GPU.

<!--en:3be3f75a-->
### Instances jetables, résultats durables

<!--en:58d2e1d2-->
Une instance louée peut être préemptée, planter ou être supprimée par erreur, et le travail qui s'y exécute doit survivre à ces trois éventualités.

<!--en:3c76535a-->
![Provisionner le calcul, se connecter de façon sécurisée, sauvegarder des points de contrôle vers un stockage durable et supprimer la machine virtuelle ; reprendre depuis ce stockage sur une machine de remplacement.](../img/tools-cloud-lifecycle.svg)

<!--en:1d06494e-->
Le flux de travail de la :numref:`fig_tools_cloud_lifecycle` dissocie la durée de vie de la machine de celle du travail. Le code est conservé dans Git et cloné sur l'instance. Les données et les points de contrôle sont copiés vers un stockage objet durable (S3, GCS ou le service de volumes du fournisseur) selon une fréquence pilotée par la tâche. La perte de l'instance ne coûte alors au plus que le travail effectué depuis le dernier point de contrôle, et une machine de remplacement reprend à partir du stockage.

<!--en:a4f4c885-->
Lorsque l'expérience s'achève, supprimez tout ce qui est facturé : l'instance, ses disques et instantanés, les adresses IP réservées et les compartiments devenus inutiles. Configurez une alerte de facturation dès le premier jour. Un GPU inactif est facturé au même tarif qu'un GPU occupé. Comme les alertes accusent un retard sur la consommation réelle, c'est le quota GPU du compte qui borne la perte en cas de fuite d'identifiants.

<!--en:ace9a186-->
Nous savons désormais choisir une machine louée d'après le coût d'un résultat achevé et préserver le travail lorsque la machine défaille. Un GPU occupé la majeure partie des jours de l'année finit par coûter plus cher à louer qu'à acheter, et la :numref:`sec_hardware_buyers` examine quel matériel acquérir.

<!--en:30ac03ff-->
## Résumé

<!--en:822c7fbc-->
La plupart des notebooks de ce livre nécessitent moins de 8 GB de mémoire GPU et chaque notebook mono-GPU tient sur une carte de 24 GB, de sorte que les factures de location importantes surviennent principalement à l'échelle des modèles de langage. Le marché des GPU en nuage couvre les hyperscalers, les spécialistes GPU et les places de marché, offrant un écart de prix d'un facteur plusieurs fois supérieur pour un silicium identique, assorti de niveaux très différents d'intégration gérée, de fiabilité et de confiance opérationnelle. Comparez toujours les machines selon le coût total par résultat achevé plutôt que selon le prix horaire affiché, en tenant compte de la configuration, des cycles de débogage, du stockage persistant, du trafic sortant et du temps d'ingénierie. La capacité spot réduit les factures de calcul pour les tâches dotées de points de contrôle et capables de redémarrer, tout en restant inadaptée au travail interactif ou sans sauvegarde, et les frais de trafic sortant inter-nuages pénalisent rapidement les transferts répétés de points de contrôle volumineux. Traitez chaque instance louée comme jetable : démarrez à partir d'une image préconfigurée, connectez-vous via un tunnel SSH sous `tmux`, transférez régulièrement les points de contrôle vers un stockage durable et supprimez chaque ressource facturable dès la fin de l'exécution.

<!--en:2294243a-->
## Exercices

<!--en:c409e02e-->
1. [code] **Pic mémoire et taille du lot.** La plupart des notebooks du livre restent sous 8 GB de mémoire GPU, de sorte qu'une carte de 24 GB du :numref:`tab_cloud_prices` laisse de la marge pour un lot plus grand. Exécutez le réglage fin d'encodeur de [:numref:`sec_natural-language-inference-bert`]{.content-hidden when-profile="staging"}[:numref:`sec_lm_bert`]{.content-visible when-profile="staging"} sur un GPU, par exemple dans un notebook hébergé (:numref:`sec_hosted_notebooks`), une première fois avec sa taille du lot nominale et une seconde fois avec la moitié. Relevez le pic de chacune des trois vues de la mémoire GPU de la :numref:`fig_bg_allocator` pour les deux exécutions.
    1. Laquelle des trois vues détermine si une exécution tient sur une carte, et pourquoi ?
    1. Ajustez le pic de cette vue par une fonction affine de la taille du lot et prédisez le plus grand lot tenant sur une carte de 24 GB et sur une carte de 80 GB. Quelle partie de la mémoire l'ordonnée à l'origine représente-t-elle ?
    1. Exécutez une taille du lot intermédiaire entre vos deux essais, ou la prédiction pour 24 GB si vous disposez d'une telle carte, et comparez le pic mesuré à la prédiction linéaire.
   :exlabel:`ex_cloud-instances-peak-memory`

<!--en:b16ce611-->
1. **Frontière de confiance.** Une tâche de réglage fin lit ses données d'entraînement depuis un stockage objet à l'aide d'une clé d'accès enregistrée sur l'instance, et écrit ses points de contrôle sur le disque local de l'instance.
    1. Les données proviennent d'un jeu de données public et la tâche tourne chez un hôte de place de marché. Outre le jeu de données, que peut lire ou modifier l'opérateur de l'hôte pendant l'exécution ? Lesquels de ces éléments importent bien que les données soient publiques ? Pourquoi le chiffrement du disque de l'instance ne les protège-t-il pas vis-à-vis de l'opérateur de l'hôte ?
    1. Les données sont des dossiers médicaux hospitaliers et la tâche est déplacée chez un hyperscaler. Quelles parties peuvent encore lire les données et les points de contrôle pendant l'exécution ? Au-delà des mesures techniques, que faut-il mettre en place avant de pouvoir téléverser ces dossiers ?

<!--en:95619864-->
1. [code] **Temps d'ingénierie dans le modèle de coût.** Dans `#cloud-instances-cost-model`, la colonne `complete` ajoute `setup_hours * engineer_per_hour` à la facture.
    1. Expliquez pourquoi ce terme ne peut pas modifier le classement du GPU le moins cher, quelle que soit la valeur de `engineer_per_hour`, tant que `setup_hours` est identique pour les trois GPU.
    1. Un ingénieur qui attend les résultats ou surveille l'exécution y consacre une fraction $f$ de `wall_hours`. Ajoutez ce temps valorisé à `engineer_per_hour` dans `complete` et déterminez la valeur de $f$ pour laquelle le H100 et la RTX 4090 ont le même coût. À combien de minutes d'attention durant l'exécution de 8 heures sur la RTX 4090 cette valeur correspond-elle ?
    1. Supprimez les deux termes d'ingénierie. Quelle valeur de `relative_speed` faudrait-il au H100 pour égaler la RTX 4090 sur la seule facture ?
    1. Relevez les prix à la demande actuels des trois GPU sur l'une des places de marché du :numref:`tab_cloud_prices`, notez la date et recalculez la fraction d'équilibre $f$. Varie-t-elle de plus d'un facteur deux ?
   :exlabel:`ex_cloud-instances-engineering-time`

<!--en:47408d3e-->
1. [code] **Script de test de fumée.** Écrivez un script qu'une machine louée doit réussir avant une longue exécution. Il entraîne un petit modèle de votre choix sur `d2l.FashionMNIST` et s'interrompt avec un message explicite dès la première vérification en échec.
    1. Implémentez quatre vérifications : l'accélérateur indiqué sur la ligne de commande est visible ; le répertoire des points de contrôle dispose d'un nombre donné d'octets libres ; un pas d'entraînement s'exécute sur l'accélérateur ; et un point de contrôle écrit avec `d2l.save_checkpoint` puis relu avec `d2l.load_checkpoint` reproduit exactement chaque tenseur des paramètres et de l'optimiseur.
    1. Ajoutez une cinquième vérification comparant le nombre de lots par seconde fournis par l'itérateur de données au nombre de pas d'entraînement par seconde que le modèle soutient sur un lot déjà présent sur l'accélérateur. Pourquoi ces deux débits doivent-ils être mesurés séparément ?
    1. Provoquez chaque défaillance sur votre propre machine : demandez plus d'espace libre que le disque n'en possède, passez le répertoire des points de contrôle en lecture seule et ralentissez l'itérateur avec un `time.sleep` à chaque lot. Exécutez le test en lecture seule avec un utilisateur non superutilisateur, car le superutilisateur root ignore les permissions de répertoire. Sans ce script, à quel moment chaque défaillance se serait-elle manifestée lors d'un calcul de 8 heures écrivant un point de contrôle toutes les heures ? Laquelle n'aurait jamais arrêté l'exécution ?
   :exlabel:`ex_cloud-instances-smoke-test`

<!--en:c4992092-->
1. **NVLink ou PCIe.** ● Deux fournisseurs proposent huit H100 au même tarif par heure-GPU. Un nœud relie les GPU par NVLink, l'autre uniquement par PCIe 5.0. Une tâche en parallélisme de données entraîne un transformeur de $N$ paramètres avec des gradients en BF16, de sorte que $S = 2N$ octets interviennent dans le temps de communication (:numref:`sec_multi_gpu`). Chaque GPU traite $b$ jetons par pas, ce qui coûte $6Nb$ FLOPs (:numref:`sec_scaling-laws`). Prenez comme bande passante de bus $1/\beta_\textrm{link}$ le débit nominal par sens, soit 450 GB/s pour NVLink et 64 GB/s pour PCIe, et supposez que les deux nœuds soutiennent 40 % des 989 TFLOPS de calcul BF16 dense du H100. Supposez que les communications ne recouvrent pas le calcul.
    1. Pour $N = 1.3 \times 10^9$, calculez la durée d'un pas sur chaque nœud pour $b = 16{,}384$ et pour $b = 4{,}096$. De quelle fraction le prix du nœud PCIe doit-il baisser pour égaler le nœud NVLink en coût par jeton ?
    1. Le rapport entre temps de communication et temps de calcul ne dépend pas de $N$, car ces deux durées croissent proportionnellement à ce nombre (:numref:`sec_hardware`). Sur chaque nœud, déterminez le nombre de jetons par GPU et par pas pour lequel la communication prend autant de temps que le calcul.
    1. L'accumulation de gradients (:numref:`subsec_mp-accumulation`) ne communique qu'une fois tous les $N_{\textrm{accumulation}}$ micro-lots. Comment modifie-t-elle le seuil que vous avez trouvé, et que change-t-elle à l'entraînement ?

<!--en:5e51df06-->
1. **Redémarrages sur capacité spot.** ● Une tâche nécessite $T$ heures de calcul. Sur une capacité spot, les interruptions surviennent selon un processus de Poisson de temps moyen $M$ entre deux interruptions. Après chaque interruption, une instance de remplacement met $R$ heures à démarrer et la tâche repart de zéro. La capacité spot coûte une fraction $q$ du prix à la demande, et le temps de redémarrage est également facturé. Aucune interruption ne survient pendant le démarrage d'une instance de remplacement, et le temps réel espéré pour terminer vaut

   $$\mathbb{E}[T_{\textrm{wall}}] = \left(e^{T/M} - 1\right)(M + R).$$

   Le problème :exref:`ex_hosted-notebooks-checkpoint-interval`b de la :numref:`sec_hosted_notebooks` établit la formule correspondante lorsqu'une interruption peut aussi frapper la restauration ; le facteur $M + R$ y devient $M e^{R/M}$.
    1. Pour $T = 8$ h, $R = 0.25$ h et $q = 0.5$, calculez le coût spot espéré exprimé comme fraction du coût à la demande pour $M = 24$, $8$ et $4$ h.
    1. Soit $R \ll M$ et $q = 0.5$. Montrez que la capacité spot est moins chère en espérance exactement lorsque $T$ est inférieur à un multiple fixe de $M$, et calculez ce multiple.
    1. Supposons maintenant que la tâche écrive un point de contrôle toutes les $\tau = \sqrt{2 \delta
       M}$ heures de calcul, soit l'intervalle établi par :citet:`Young.1974` au problème :exref:`ex_hosted-notebooks-checkpoint-interval`a, où chaque écriture dure $\delta$ heures. Une interruption ne fait perdre que le travail accompli depuis le dernier point de contrôle. Appliquez la formule de $\mathbb{E}[T_{\textrm{wall}}]$ à un segment de longueur $\tau + \delta$, et déterminez la plus grande valeur de $q$ pour laquelle la capacité spot est moins chère en espérance lorsque $\delta = 2$ min, $R = 0.25$ h et $M = 24$, $8$, $4$, $2$ et $1$ h.
   :exlabel:`ex_cloud-instances-spot-restart`

<!--en:6f2f5d3a-->
[Discussions](https://d2l.discourse.group/t/36843)

<!--en:f2f65b97-->
Informatique en nuage : catégories de location GPU, coût par résultat achevé et résilience spot<br>**hyperscalers, spécialistes et places de marché · coût par résultat · NVLink face à PCIe · reprises spot · frais de trafic sortant · machines virtuelles jetables**

<!--en:de0a669e-->
::: {.slide title="Quand un projet dépasse les environnements locaux et hébergés"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:734e2594-->
- **Trois limites imposant la location en nuage :** (1) l'entraînement dépasse les sessions ou quotas hébergés de 12 heures ; (2) le réglage fin complet ou les longs contextes exigent $80\text{--}96\text{ GB}$ de HBM ; (3) le passage à l'échelle multi-GPU requiert $450\text{--}900\text{ GB/s}$ en NVLink.

<!--en:e804ab1e-->
- **Deux règles durables en nuage :** choisir les instances selon le **coût total par résultat achevé** (jamais le seul prix horaire affiché) et traiter chaque machine virtuelle louée comme **jetable**.

<!--en:d723510d-->
::: {.slide title="Trois catégories de fournisseurs d'accélérateurs en nuage"}

<!--en:e2ad9d75-->
[Le marché de la location]{.kicker}

<!--en:dd8c7c00-->
Les fournisseurs de GPU à la location se distinguent moins par le silicium que par les services gérés environnants, la dispersion tarifaire et la frontière de confiance opérationnelle :

<!--en:e8ac7f97-->
- **Hyperscalers (AWS, GCP, Azure) :** nuage d'entreprise complet (IAM, VPC, conformité, stockage géré, TPU GCP à $\sim\$1.20/\text{hr}$ pour v5e) ; tarifs GPU à la demande les plus élevés et approbations de quotas.

<!--en:b59ef5fb-->
- **Spécialistes GPU (Lambda, Nebius, Voltage Park, CoreWeave) :** interconnexion multi-GPU rapide et images d'apprentissage automatique préconfigurées avec lancement en libre-service ($\sim\$2\text{--}6/\text{hr}$ par H100).

<!--en:6c93e948-->
- **Places de marché (Vast.ai, RunPod) :** agrègent des hôtes en centre de données et communautaires, y compris des RTX 4090 grand public ($\sim\$0.30\text{--}0.89/\text{hr}$) et des H100 dès $\sim\$1.80/\text{hr}$.

<!--en:10c7c72f-->
::: {.slide title="Frontières de confiance, conformité et isolation de l'hôte"}

<!--en:601ce421-->
[Architecture de sécurité]{.kicker}

<!--en:7ecdfc55-->
- **Hôtes communautaires sur place de marché :** des opérateurs tiers disposent d'un accès physique et superutilisateur à l'hyperviseur ; le chiffrement disque ne protège ni les clés ni les poids qui résident en clair en RAM/VRAM durant l'exécution.

<!--en:a6d9c34a-->
- **Centres de données vérifiés et hyperscalers :** recourir à des offres certifiées et à des jetons d'accès à portée restreinte et courte durée de vie pour les poids propriétaires, et exiger un accord **BAA** signé (avec contrôles VPC/KMS) avant tout envoi de données réglementées (HIPAA).

<!--en:0373268b-->
::: {.slide title="Aperçu daté des tarifs GPU à la demande (nov. 2026)"}

<!--en:bfe6f3da-->
[Écart de marché]{.kicker}

<!--en:fb0600b7-->
- **Dispersion tarifaire de $3\times\text{--}5\times$ à silicium identique :** un H100 de 80 GB se loue $\$1.80\text{--}3.99/\text{hr}$ sur les places de marché, $\$1.99\text{--}4.50/\text{hr}$ chez les spécialistes GPU et $\$6.88\text{--}11.00/\text{hr}$ chez les hyperscalers.

<!--en:241a3eaf-->
- **Palier d'entrée à 24 GB :** les RTX 4090 des places de marché ($\$0.30\text{--}0.89/\text{hr}$) et les L4 des hyperscalers ($\$0.71\text{--}0.80/\text{hr}$) couvrent le réglage fin mono-GPU et l'évaluation pour une facture minimale.

<!--en:e379b70b-->
::: {.slide title="Pourquoi les interconnexions multi-GPU n'ont pas un prix linéaire"}

<!--en:0090f05f-->
[Arithmétique des interconnexions]{.kicker}

<!--en:62986f88-->
- **NVLink ($450\text{ GB/s}$) face à PCIe 5.0 ($64\text{ GB/s}$) sur $8\times\text{H100}$ :** à $395.6\text{ TFLOP/s}$ soutenus, la communication égale le calcul à $b_{\text{balance}} \approx 513$ jetons/GPU en NVLink contre $3{,}606$ jetons/GPU en PCIe ($W = 8$).

<!--en:a0b439f4-->
- **Impact à $b = 4{,}096$ jetons/GPU :** NVLink n'ajoute qu'environ $\sim 13\%$ de surcoût temporel, tandis que PCIe ajoute **$88\%$ de surcoût** à moins d'être amorti par accumulation de gradients.

<!--en:5101a0ef-->
::: {.slide title="Coût total par résultat achevé face au tarif horaire"}

<!--en:1bd8ba3a-->
[Économie des expériences]{.kicker}

<!--en:448750b8-->
- **Facture directe du nuage :** inclut la durée réelle d'exécution $T_{\text{wall}}$, les heures de configuration $T_{\text{setup}}$, le stockage persistant $C_{\text{store}}$ (facturé même à l'arrêt) et le trafic sortant $C_{\text{egress}}$.

<!--en:99a068aa-->
- **Temps d'ingénierie ($p_{\text{eng}}$) :** les cycles de configuration et de débogage ainsi que la fraction d'attention consacrée à l'attente $f \cdot T_{\text{wall}}$ pèsent souvent plus lourd que la facture GPU brute.

<!--en:58f05932-->
::: {.slide title="Modéliser le coût d'une expérience selon la gamme de GPU" layout="tight"}

<!--en:0553b36a-->
[Modèle de coût exécutable]{.kicker}

<!--en:0a3ed353-->
Comparons une RTX 4090 de place de marché ($\$0.40/\text{hr}$), un A100 80 GB ($\$1.20/\text{hr}$) et un H100 ($\$2.50/\text{hr}$) sur une tâche prenant 8 heures sur la 4090 :

<!--en:f724decc-->
- **Facture seule :** la 4090 l'emporte ($\$5.40$ contre $\$8.60$ et $\$9.92$) car son prix horaire $6.25\times$ inférieur fait plus que compenser l'accélération $3\times$ du H100.

<!--en:ff31fbf0-->
- **Avec 0,5 h de configuration à $\$60/\text{hr}$ :** les coûts totaux convergent vers **$\$35.40$ contre $\$38.60$ et $\$39.92$** ; un coût fixe de configuration décale les trois options d'autant, réduisant l'écart à moins de $\$5$.

<!--en:7b5ccff9-->
::: {.slide title="Modéliser le coût d'une expérience selon la gamme de GPU (code)" layout="tight"}

<!--en:0553b36a-2-->
[Modèle de coût exécutable]{.kicker}

<!--en:4cb1c5cb-->
::: {.slide title="Quand un GPU plus cher revient moins cher au total"}

<!--en:304bac5c-->
[Analyse du seuil de rentabilité]{.kicker}

<!--en:7ed72f16-->
- **1. Un cycle supplémentaire de débogage de 30 min ($\$30+$) :** fait passer une exécution de 8 heures sur RTX 4090 de $\$35.40$ à plus de $\$65$, rendant le H100 en 2,67 heures ($\$39.92$) nettement plus économique.

<!--en:8d7bb770-->
- **2. Le seuil de 7 minutes d'attention ($f \approx 1.4\%$) :** comme le H100 économise $5.33\text{ hours}$ de temps réel pour seulement $\$4.52$ de plus sur la facture, dès que l'attente sur l'exécution de 8 heures mobilise ne serait-ce que **$6.8\text{ minutes}$** d'attention d'ingénieur à $\$60/\text{hr}$, le H100 l'emporte.

<!--en:5e0c7e77-->
::: {.slide title="Économie de la capacité spot et interruptible"}

<!--en:125427aa-->
[Calcul préemptible]{.kicker}

<!--en:62cdd198-->
- **Explosion exponentielle sans points de contrôle :** si un calcul de $8\text{ h}$ repart de zéro après des interruptions poissoniennes ($M = 4\text{ h}$, $R = 0.25\text{ h}$), le temps réel espéré atteint $27.2\text{ h}$, coûtant **$1.70\times$ plus cher** qu'à la demande malgré une remise spot de $50\%$.

<!--en:99e13f47-->
- **Ne jamais lancer de tâches sans point de contrôle ni de sessions interactives en direct sur des machines virtuelles spot.**

<!--en:e23b326e-->
::: {.slide title="Comment les points de contrôle rendent le spot rentable"}

<!--en:1616a06c-->
[Exécutions spot résilientes]{.kicker}

<!--en:2821b1ff-->
Lorsqu'un script d'entraînement écrit un point de contrôle durable de durée $\delta$ toutes les $\tau^* = \sqrt{2\delta M}$ heures, chaque interruption fait perdre au plus $\tau^*$ de progression au lieu de l'exécution entière :

<!--en:f9c3bf53-->
- **Espérance du temps réel par segment :** chaque segment de longueur $\tau^* + \delta$ s'achève en un temps réel espéré :
  $$\mathbb{E}[T_{\text{seg}}] = \left(e^{(\tau^* + \delta)/M} - 1\right)(M + R)$$

<!--en:b419726d-->
- Comme $(\tau^* + \delta) / M \ll 1$, l'explosion exponentielle disparaît ($e^x - 1 \approx x + x^2/2$).

<!--en:ee9f3aaf-->
- **Impact concret ($T = 8\text{ h}$, $\delta = 2\text{ min}$, $R = 15\text{ min}$) :**
  - Même lorsque les interruptions surviennent toutes les $M = 4\text{ hours}$ en moyenne, sauvegarder un point de contrôle toutes les $\tau^* \approx 31\text{ minutes}$ maintient le surcoût total assez bas pour que les instances spot restent moins chères qu'à la demande pour tout rapport de prix $q \lesssim 0.80$.

<!--en:3159c391-->
::: {.slide title="La facture cachée : trafic sortant et stockage inactif"}

<!--en:ec6c7757-->
[Coûts de stockage et de réseau]{.kicker}

<!--en:e51e2639-->
- **Le choc des frais de trafic sortant ($\sim\$0.09/\text{GB}$) :** télécharger un point de contrôle de $140\text{ GB}$ une fois par jour pendant 30 jours ($4.2\text{ TB}$) coûte **$\approx\$370$ de frais de sortie**, soit plus que la location continue 24/7 d'une RTX 4090 sur une place de marché pendant tout le mois.

<!--en:6682e559-->
- **Trois règles défensives :** colocaliser calcul et stockage objet dans la même région en nuage, utiliser un stockage sans frais de sortie (p. ex. R2 ou RunPod) pour les flux inter-nuages et supprimer immédiatement les volumes NVMe détachés.

<!--en:95fc5039-->
::: {.slide title="Vérification dès la première minute et test de fumée"}

<!--en:7012bfd8-->
[Prise en main de l'instance]{.kicker}

<!--en:b73e2bc2-->
- **Vérification du démarrage et du shell :** démarrer dans `tmux new -s train`, exécuter `nvidia-smi` et `df -h`, et vérifier la visibilité CUDA du framework avant de lancer de longues tâches.

<!--en:e6f83c1b-->
- **Test de fumée automatisé en 60 secondes :** vérifier (1) la VRAM GPU libre, (2) le point de montage en écriture des points de contrôle (détecte les disques en lecture seule avant l'heure 1), (3) 1 pas avant/arrière avec aller-retour bit à bit d'un point de contrôle, et (4) un débit du chargeur de données en lots/s $>$ pas GPU/s.

<!--en:e96e2fdf-->
::: {.slide title="Calcul jetable, artefacts durables"}

<!--en:9ff61899-->
[Cycle de vie opérationnel]{.kicker}

<!--en:d0c050b9-->
Séparer la durée de vie des travaux de recherche de celle d'une machine virtuelle particulière :

<!--en:bce3864c-->
- **Provisionner et cloner :** démarrer depuis une image standard d'apprentissage profond, se connecter par tunnel SSH et exécuter `git clone` sur le dépôt.

<!--en:2546d4b7-->
- **Synchroniser les points de contrôle hors de l'instance :** pousser périodiquement les points de contrôle et les journaux vers un stockage objet durable (S3, GCS, R2) afin que la perte de la machine virtuelle ne fasse perdre au plus qu'un intervalle de sauvegarde.

<!--en:c36f99b1-->
- **Démantèlement et garde-fous :** supprimer la machine virtuelle, les disques temporaires, les instantanés et les adresses IP réservées dès la fin du calcul. Configurer une **alerte de facturation** dès le 1er jour et maintenir des **quotas GPU de compte** serrés afin qu'une clé d'API divulguée ne puisse pas lancer 100 GPU durant la nuit.

<!--en:06f5b97a-->
::: {.slide title="Vérification des acquis : économie et fiabilité en nuage"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:cd25949f-->
Tester la compréhension des systèmes en nuage sur ces trois problèmes :

<!--en:73127adc-->
1. Lors du profilage mémoire du réglage fin de BERT selon la taille du lot, le pic de mémoire active suit $M(B) = 1.8\text{ GiB} + 0.15\text{ GiB} \cdot B$, tandis que la réserve retenue par l'allocateur à cache est supérieure de $10\%$. Que représente l'ordonnée à l'origine de $1.8\text{ GiB}$, et quelle métrique mémoire détermine si une exécution provoque un dépassement de mémoire (OOM) sur une carte de 24 GB ?

<!--en:11def560-->
2. Sans test de fumée préalable, à quel moment un répertoire de points de contrôle en lecture seule (`/mnt/ckpt`) se révélerait-il lors d'un entraînement de 8 heures sauvegardant toutes les heures ? Et qu'en est-il d'un disque réseau lent fournissant 2 lots/s à un GPU capable de 10 pas/s ?

<!--en:bb8a30fa-->
3. Hors temps d'ingénierie, quelle valeur de `relative_speed` faudrait-il au H100 ($\$2.50/\text{hr}$) dans `#cloud-instances-cost-model` pour égaler la RTX 4090 ($\$0.40/\text{hr}$) sur la seule facture du nuage ?

<!--en:7babdaf6-->
::: {.slide title="Vérification des acquis : économie et fiabilité en nuage (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:7b95968f-->
1. **L'ordonnée à l'origine de $1.8\text{ GiB}$** correspond à la mémoire indépendante du lot (paramètres, gradients, états de l'optimiseur et contexte CUDA). C'est **la mémoire réservée par l'allocateur ou le pic alloué rapporté à la VRAM physique** qui détermine les dépassements OOM.

<!--en:45812d13-->
2. Le répertoire en lecture seule fait planter le calcul **au bout de 1 heure d'exécution** lors de la première sauvegarde (gaspillant une heure de calcul). Le chargeur de données lent **ne lève jamais d'erreur** : il sous-alimente silencieusement le GPU à $20\%$ d'utilisation pour un coût multiplié par $5\times$.

<!--en:068a3a0f-->
3. Pour égaler la facture de $\$5.40$ de la 4090 ($\$3.40$ de calcul GPU après $\$2.00$ de stockage et de sortie), il faut $(8.0 / s + 0.5) \times 2.50 = 3.40$ $\implies$ $8.0 / s = 0.86$ $\implies$ **`relative_speed` $\approx 9.3\times$**.

<!--en:7b4c9b7d-->
::: {.slide title="Résumé : ingénierie des accélérateurs en nuage"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:42251f8e-->
| Domaine de décision | Approche naïve | Pratique d'ingénierie système |

<!--en:ad38497f-->
| **Choix de la catégorie de fournisseur** | Toujours choisir l'offre au plus bas $\$/\text{hr}$ | Adapter la catégorie à la frontière de confiance : places de marché pour les données publiques, spécialistes ou hyperscalers pour les données privées ou réglementées |

<!--en:5bfd6b42-->
| **Choix d'un nœud multi-GPU** | Louer $8\times\text{H100}$ en PCIe au même prix qu'en NVLink | Vérifier la bande passante d'interconnexion ($450\text{ GB/s}$ en NVLink contre $64\text{ GB/s}$ en PCIe) face au lot de jetons par pas $b$ |

<!--en:15399a0b-->
| **Comparaison des coûts** | Comparer le tarif horaire de location GPU $p_{\text{gpu}}$ | Comparer le **coût par résultat achevé** incluant durée réelle, cycles de configuration et débogage, stockage, trafic sortant et temps d'ingénierie |

<!--en:2db76214-->
| **Machines virtuelles spot / interruptibles** | Lancer de longues tâches ou sessions interactives sans points de contrôle | N'utiliser le spot qu'avec des points de contrôle automatisés ($\tau^* = \sqrt{2\delta M}$) et des scripts de reprise testés |

<!--en:73eb592a-->
| **Transferts de données et points de contrôle** | Télécharger à répétition des points de contrôle de 100+ GB entre nuages | Colocaliser calcul et stockage dans une même région ou recourir à des fournisseurs sans frais de sortie |

<!--en:ca8e9552-->
| **Cycle de vie de l'instance** | Stocker le code et les seuls points de contrôle sur le disque local de la VM | Traiter les VM comme jetables : Git pour le code, `tmux` et test de fumée au démarrage, synchronisation vers un stockage objet, suppression de toutes les ressources |
