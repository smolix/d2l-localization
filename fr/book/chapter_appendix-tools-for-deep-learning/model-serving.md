<!--en:6d566a4e-->
# Service de modèles

<!--en:d8564eaf-->
Les modèles de langage étudiés dans ce livre généraient du texte dans un notebook, une *instruction générative* (prompt) à la fois, pour la seule personne qui exécutait la cellule. Supposons maintenant qu'une centaine de collègues envoient des requêtes au même modèle de langage quand bon leur semble. Si le GPU leur répond l'un après l'autre à raison de deux secondes par requête, le dernier collègue attend plus de trois minutes. Que faut-il changer pour passer du simple appel d'un modèle à sa mise en service ?

<!--en:4b845d92-->
Le service de modèles fait travailler un même accélérateur sur de nombreuses requêtes simultanément. Générer un *jeton* (token) lit les poids ainsi que le cache clés-valeurs depuis la mémoire (:numref:`sec_hardware_buyers`). Comme toutes les requêtes partagent les mêmes poids, un moteur qui fait progresser de nombreuses requêtes au cours du même pas ne lit les poids qu'une seule fois pour l'ensemble d'entre elles, à condition que la mémoire puisse accueillir le cache de chaque requête active. Nous commençons par les métriques de latence perceptibles par les utilisateurs, passons en revue les moteurs locaux et serveurs disponibles en novembre 2026, puis détaillons les techniques qui rendent ces moteurs rapides.

<!--en:8e52e143-->
## Charges de travail et métriques de latence

<!--en:94a4c9ff-->
L'utilisateur d'un assistant conversationnel perçoit deux délais : l'attente avant l'apparition du premier mot et le rythme d'affichage des mots suivants. Le premier est le **temps jusqu'au premier jeton** (TTFT), mesuré à partir de l'arrivée de la requête. Sur un serveur au repos, il est dominé par le *pré-remplissage* (prefill), qui traite en parallèle tous les jetons de l'instruction générative et est limité par le calcul. Le second est le **temps par jeton généré** (TPOT), dominé par le *décodage* (decode), qui produit un jeton par séquence et par pas et est limité par la bande passante mémoire. Le débit global – le nombre de jetons par seconde sommé sur tous les utilisateurs – s'établit en compromis avec ces deux latences.

<!--en:776644ad-->
![Le pré-remplissage de l'instruction est parallèle et souvent limité par le calcul ; le décodage autorégressif avance d'un jeton par séquence et sollicite les transferts mémoire.](../img/tools-prefill-decode.svg)

<!--en:bb6f6412-->
Les métriques déterminantes dépendent de la charge de travail, et celle-ci dicte le choix de l'outil :

<!--en:112f3221-->
:Charges de travail de service et points de départ recommandés (en novembre 2026)

<!--en:8d76a1b1-->
| Charge de travail | Priorité d'optimisation | Point de départ |

<!--en:763f96de-->
| Assistant personnel sur machine locale | simplicité, confidentialité | Ollama / LM Studio (llama.cpp), MLX sur Mac |

<!--en:4f415ada-->
| Évaluation par lots hors ligne | débit par dollar | vLLM en mode hors ligne |

<!--en:10d53be5-->
| API dédiée à une application | exploitabilité | vLLM derrière un léger proxy authentifié |

<!--en:72e8b470-->
| Service multi-utilisateur ou agentique | débit utile sous objectif SLO | vLLM ou SGLang, puis NVIDIA Dynamo à grande échelle |

<!--en:1776ee70-->
| Débit maximal sur parc NVIDIA fixe | débit par GPU | TensorRT-LLM |

<!--en:179436d5-->
Un objectif de niveau de service (SLO) fixe une cible de latence, par exemple un TTFT inférieur à 1 s. Le *débit utile* (goodput) – le taux de requêtes terminées ayant également respecté leur cible de latence – constitue la véritable métrique de production. En situation de surcharge, le débit brut peut augmenter alors même que le débit utile s'effondre, car les requêtes s'accumulent en file d'attente jusqu'à dépasser leurs délais cibles.

<!--en:f9145fc0-->
## Service local

<!--en:8aed1fd9-->
Sur un ordinateur portable ou une station de travail mono-utilisateur, les deux questions essentielles sont de savoir si le modèle tient en mémoire et à quelle vitesse il répond. De nombreux outils d'inférence locale s'appuient sur **llama.cpp** et son format de fichier **GGUF**, et les dépôts communautaires publient couramment des conversions GGUF des modèles à poids ouverts. On accède le plus souvent à llama.cpp par l'intermédiaire d'une interface englobante :

<!--en:aff32ff0-->
* **Ollama** s'appuie sur llama.cpp ainsi que, sur puce Apple, sur MLX. La commande `ollama run qwen3:8b` télécharge, met en cache et sert un modèle en exposant une API compatible OpenAI à l'adresse `http://localhost:11434/v1`.

<!--en:3137bd3e-->
* **LM Studio** propose les mêmes moteurs derrière une interface graphique, en permettant de régler la proportion du modèle déportée sur le GPU.

<!--en:ea40b5fd-->
* **MLX** est le cadre de calcul matriciel d'Apple. Son paquet `mlx-lm` exécute et soumet à un réglage fin des modèles sur puce Apple, et l'organisation `mlx-community` sur Hugging Face publie des milliers de modèles convertis.

<!--en:7bed0d9f-->
Parmi les quantifications GGUF courantes figurent `Q4_K_M` (environ 4,9 bits par poids), `Q5_K_M` (environ 5,7) et `Q8_0` (environ 8,5). Pour les 8,2 milliards de paramètres de Qwen3-8B, `Q4_K_M` donne $8.2 \times 10^9 \times 4.9 / 8
\approx 5.0$ GB, valeur proche des 5,2 GB téléchargés par Ollama pour `qwen3:8b`. Cette moyenne de 4,9 bits a été mesurée sur Llama 3.1 8B, et `Q4_K_M` conserve en précision supérieure une part des tenseurs qui dépend du modèle. Le cache d'un contexte complet de 32 768 jetons en bf16 ajoute pratiquement autant de mémoire supplémentaire. Les formats à plus grand nombre de bits préservent généralement mieux la qualité ; mesurez cet effet sur votre propre tâche. La vitesse de décodage étant plafonnée par la bande passante mémoire divisée par le nombre d'octets lus par jeton, chaque bit additionnel coûte à la fois en vitesse et en mémoire. Une règle empirique courante consiste à retenir le plus grand modèle dont les poids quantifiés tiennent en mémoire en laissant la place nécessaire au cache, puis le format au nombre de bits le plus élevé qui continue d'y tenir.

<!--en:ba7a933e-->
## Moteurs serveurs

<!--en:2dd63b8c-->
### Moteurs libres et pile NVIDIA

<!--en:518ac29a-->
Un serveur partagé a besoin d'un moteur capable d'ordonnancer conjointement les requêtes. Pour un serveur GPU libre, **vLLM** fournit en une seule commande la mise en lots continue, la gestion paginée du cache KV, la mise en cache de préfixes, le parallélisme tensoriel, la prise en charge des modèles quantifiés et un serveur compatible OpenAI :

<!--en:4c2eaadf-->
**SGLang** en est l'équivalent le plus proche. Son mécanisme *RadixAttention* :cite:`Zheng.Yin.Xie.ea.2024` organise les clés et valeurs mises en cache dans un arbre radix partagé entre requêtes, ce qui s'avère précieux lorsque de nombreuses requêtes partagent de longs préfixes : dialogue muni d'une instruction système commune, recherche documentaire sur un même corpus ou arbres d'appels d'agents. Ces deux projets évoluent rapidement et prennent en charge plusieurs familles d'accélérateurs ; évaluez-les tous deux sur vos propres distributions de longueur d'instruction et de concurrence avant d'arrêter un choix.

<!--en:469cf17d-->
Les outils de NVIDIA échangent la portabilité contre des optimisations spécifiques au matériel. **TensorRT-LLM** exécute des modèles sur PyTorch à l'aide de noyaux optimisés par NVIDIA, ce qui peut accroître le débit en régime permanent au prix d'une mise en place plus lourde. **Dynamo** coordonne de nombreux GPU et nœuds de calcul en s'appuyant sur vLLM, SGLang ou TensorRT-LLM comme moteurs d'exécution. Il dissocie le pré-remplissage et le décodage sur des groupes de GPU distincts et achemine chaque requête selon la charge des travailleurs ainsi que la part de son préfixe déjà présente dans leur cache. Ces outils prennent tout leur sens à l'échelle d'un centre de données ; sur quelques GPU, vLLM ou SGLang employés seuls restent plus simples.

<!--en:70576e59-->
### Une API cliente commune

<!--en:31d9815b-->
Une application ne devrait pas nécessiter de réécriture lorsqu'elle passe d'un ordinateur portable à un serveur. Comme bon nombre de ces outils implémentent l'API de complétion conversationnelle d'OpenAI, le même code client peut cibler une instance locale d'Ollama, votre serveur vLLM ou un fournisseur commercial moyennant un simple changement de l'URL de base et du nom du modèle :

<!--en:9bc909dd-->
Des serveurs acceptant les mêmes requêtes peuvent néanmoins y répondre différemment : la segmentation en jetons, les paramètres d'échantillonnage par défaut, la gestion des sorties structurées, le comportement en diffusion continue et le décompte des jetons varient d'un moteur à l'autre. Conservez un petit test de conformité et relancez-le avant tout changement de moteur.

<!--en:d7830a37-->
## Techniques des moteurs d'inférence

<!--en:fd3ff5d4-->
Quatre techniques composables expliquent l'essentiel de la vitesse de ces moteurs.

<!--en:a5e13069-->
**Mise en lots continue.** Un lot statique attend son élément le plus lent. La *mise en lots continue* (continuous batching) admet de nouvelles requêtes et retire celles qui viennent de s'achever entre deux pas de décodage, maintenant ainsi le lot presque plein en permanence :

<!--en:62053be5-->
![Deux emplacements de lot servant des requêtes de 5, 2, 7 et 3 jetons générés, comme dans l'ordonnanceur simplifié ci-dessous. La mise en lots statique complète chaque lot jusqu'à son membre le plus long ; la mise en lots continue remplit tout emplacement libéré dès le pas suivant et termine en 9 pas au lieu de 12.](../img/tools-continuous-batching.svg)

<!--en:08e1a195-->
L'ordonnanceur minimal ci-dessous en résume le principe en quelques lignes. L'exercice :exref:`ex_model-serving-arrivals` l'étend en y intégrant des instants d'arrivée et un budget mémoire :

<!--en:142f2586-->
**Cache KV paginé.** Le cache clés-valeurs de chaque séquence active croît avec sa longueur. Le mécanisme PagedAttention de vLLM :cite:`Kwon.Li.Zhuang.ea.2023` l'alloue par blocs de taille fixe, à la manière de la mémoire virtuelle, éliminant presque totalement la fragmentation qui plafonnait autrefois la taille du lot. Le dimensionnement mémoire en découle directement : la mémoire du GPU doit contenir les poids *ainsi que* le cache de toutes les séquences simultanées. Un modèle qui tient aisément pour une requête isolée peut donc saturer la mémoire sous forte concurrence.

<!--en:ce8ea209-->
**Mise en cache de préfixes.** Lorsque deux requêtes partagent un même préfixe segmenté en jetons (même instruction système, même document de référence), les clés et valeurs correspondantes peuvent être calculées une seule fois puis réutilisées :

<!--en:fd767b0c-->
![Un cache de préfixes réutilise l'état KV uniquement lorsque les préfixes segmentés en jetons coïncident, puis calcule le suffixe propre à chaque requête.](../img/tools-prefix-cache.svg)

<!--en:a9671e2b-->
Certaines API commerciales facturent moins cher les jetons d'entrée servis depuis le cache, selon des règles propres à chaque fournisseur. Placer le contenu stable et partagé en amont de la partie variable d'une instruction générative économise alors aussi bien de l'argent que du temps de pré-remplissage.

<!--en:761e9843-->
**Décodage spéculatif et quantification.** Un petit modèle brouillon propose plusieurs jetons d'affilée, que le modèle cible vérifie en une seule passe parallèle. Ce *décodage spéculatif* (speculative decoding) accélère la génération lorsque la majorité des propositions sont acceptées, tout en préservant exactement la loi de distribution du modèle cible. La quantification réduit quant à elle le volume d'octets lus lors du décodage : moins d'octets par poids procurent davantage de jetons par seconde, jusqu'à ce que la qualité se dégrade aux très faibles largeurs binaires. Les cœurs tensoriels NVIDIA récents prennent en charge FP8 (à partir des générations Hopper et Ada) et NVFP4 (à partir de Blackwell), tandis que vLLM et SGLang chargent également des poids AWQ sur 4 bits. Les formats GGUF jouent le même rôle en local.

<!--en:b10e1541-->
## Exploitation en production

<!--en:f5398fb9-->
Un moteur écoutant sur un port reste dépourvu des garde-fous indispensables à un service partagé. Placez l'authentification, TLS et la limitation de débit dans un proxy frontal, sans jamais exposer directement le port du moteur. Le contrôle d'admission doit rejeter ou mettre en file d'attente les requêtes *avant* l'épuisement de la mémoire, et non après une erreur de dépassement mémoire. Propagez les annulations clientes afin que les générations abandonnées cessent immédiatement de consommer du calcul. Mesurez le TTFT, le TPOT et la latence de bout en bout via les quantiles p50 et p95 sous des profils d'arrivée réalistes, plutôt qu'en moyenne dans une boucle fermée de clients. Évitez par défaut de journaliser les instructions brutes. Figez conjointement les versions du modèle, du segmenteur, de la quantification et du moteur : un serveur plus rapide qui répond différemment constitue un système différent, si bien que tout déploiement doit être conditionné à la qualité sur la tâche autant qu'à la latence.

<!--en:e0a2b9d7-->
Vous savez désormais estimer si un modèle ainsi que les caches de ses utilisateurs tiennent sur une carte, et quel moteur essayer en premier. La manière optimale dont un serveur doit admettre et ordonner les requêtes sous forte charge demeure une question ouverte, que les simulateurs des exercices vous proposent d'explorer.

<!--en:30ac03ff-->
## Résumé

<!--en:bcb43b23-->
La latence du service de modèles se scinde entre un pré-remplissage limité par le calcul, qui fixe le temps jusqu'au premier jeton (TTFT), et un décodage limité par la bande passante mémoire, qui fixe le temps par jeton généré (TPOT) ; choisissez le moteur adapté à la charge de travail, depuis Ollama, LM Studio ou MLX en local jusqu'à vLLM ou SGLang pour des services partagés, et TensorRT-LLM associé à Dynamo sur de grands parcs NVIDIA. La quantification aux formats GGUF en local et en AWQ, FP8 ou NVFP4 sur serveur convertit directement les octets économisés sur les poids en une génération de jetons plus rapide, jusqu'au seuil où la qualité se dégrade aux très faibles précisions. Les moteurs modernes associent mise en lots continue, caches KV paginés, mise en cache de préfixes et décodage spéculatif, tandis que l'agencement des instructions côté client détermine la part d'état de préfixe réutilisable. Bien que l'API de complétion conversationnelle compatible OpenAI assure la portabilité du code client entre serveurs locaux et serveurs en nuage, de subtiles divergences de comportement justifient toujours un petit test de conformité avant de changer de moteur. Enfin, la capacité mémoire doit accueillir simultanément les poids du modèle et le cache KV de chaque utilisateur actif, et toute mise en production exige un contrôle d'admission, la propagation des annulations clientes, le suivi des latences de queue ainsi que le verrouillage conjoint des versions du modèle et du moteur.

<!--en:2294243a-->
## Exercices

<!--en:6088e58b-->
1. **Limites de la taille du lot.** La commande `vllm serve Qwen/Qwen3-8B` sert un modèle comportant $L = 36$ couches et $H_\textrm{kv} = 8$ têtes clés-valeurs de dimension $d_h = 128$, dont les poids bf16 occupent $B_w = 16.4$ GB. Son cache est également stocké en bf16. Servez ce modèle sur un H100 SXM, dont la bande passante mémoire vaut $\beta = 3.35$ TB/s et dont la cadence dense en bf16 atteint 989 TFLOP/s (:numref:`tab_gpu_specs`). Un pas de décodage lit les poids une seule fois pour l'ensemble du lot ainsi que le cache de chaque séquence active. Pour $b$ séquences détenant chacune $n$ jetons en cache, le pas – et donc le temps par jeton généré de chaque séquence – dure environ

   $$t(b) = \frac{B_w + b\, n\, B_\textrm{kv}}{\beta},$$

   où $B_\textrm{kv}$ désigne la taille du cache par jeton.
    1. Chaque couche stocke un vecteur clé et un vecteur valeur par tête clés-valeurs et par jeton, soit $B_\textrm{kv} = 2 \cdot L \cdot H_\textrm{kv} \cdot
       d_h \cdot (\textrm{bytes per element})$ (:numref:`sec_kv-cache`). Calculez $B_\textrm{kv}$. Évaluez le TPOT et le débit $b / t(b)$ pour $n = 2048$ et $b \in \{1, 8, 64, 256\}$. Vers quelle valeur tend le débit lorsque $b$ croît, et quel terme de $t(b)$ la détermine ? Comptez 2 FLOPs par paramètre et par jeton pour les 8,2 milliards de paramètres, puis vérifiez à l'aide de la cadence bf16 que le pas à $b = 256$ demeure limité par le trafic mémoire.
    1. Un service interactif garantit un TPOT d'au plus 20 ms. Quelle est la plus grande taille du lot qu'il puisse exécuter ? Quelle taille du lot une tâche d'évaluation hors ligne du :numref:`tab_serving_workloads` choisirait-elle à la place, et pourquoi ?
    1. Supposons que le moteur consacre 72 GB de la carte aux poids et au cache, et que les séquences contiennent en moyenne 2048 jetons. Avant l'apparition des caches paginés, les serveurs réservaient une région contiguë par requête pour sa longueur maximale. Combien de séquences tiennent lorsque chacune réserve la valeur `--max-model-len` de 32 768 jetons ? Quelle fraction du cache réservé contient alors effectivement des états de jetons ? :citet:`Kwon.Li.Zhuang.ea.2023` ont mesuré de 20,4 % à 38,2 % sur de tels systèmes. Pourquoi votre fraction est-elle plus basse ? Combien de séquences tiennent lorsque le cache est alloué par blocs de 16 jetons ? Majorer la mémoire gaspillée par les blocs partiellement remplis.
    1. Quelle limite fixe la taille du lot du service interactif sous chacun des deux schémas d'allocation : la mémoire ou la cible de TPOT ?
   :exlabel:`ex_model-serving-batch-limits`

<!--en:20d06a0f-->
1. [code] **Test de conformité.** La :numref:`subsec_model-serving-contract` recommande d'exécuter un petit test de conformité avant de changer de moteur.
    1. Écrivez une fonction `conformance(base_url, model)` utilisant le client `openai` de la :numref:`subsec_model-serving-contract` qui exécute quatre vérifications et indique lesquelles réussissent. Chaque vérification exige en outre un champ `content` non vide. Premièrement, deux requêtes identiques à température 0 renvoient exactement le même texte. Deuxièmement, une requête avec `max_tokens=8` se termine avec `finish_reason` égal à `"length"` et déclare au plus 8 jetons générés dans `usage`. Troisièmement, une requête demandant au modèle de compter de 1 à 20 avec `stop=["7"]` renvoie un texte ne contenant pas le chiffre 7. Quatrièmement, une requête diffusée en flux continu à température 0 avec `stream_options={"include_usage": True}` produit des fragments dont le contenu concaténé et le champ `usage` final sont égaux à ceux de la même requête sans diffusion continue. Exécutez ce test sur Ollama avec un petit modèle tel que `qwen3:0.6b`, exécutable sur CPU, puis sur un second serveur compatible OpenAI de votre choix. Quelles vérifications échouent, et pourquoi ?
    1. Sur un serveur vLLM, la première vérification réussit tant que le serveur est au repos, mais échoue occasionnellement pendant que d'autres clients lui envoient des requêtes. Aucun tirage aléatoire n'a pourtant lieu à température 0. Expliquez cette défaillance.
    1. Deux serveurs chargent le même modèle avec le même segmenteur et reçoivent exactement les mêmes messages, mais annoncent des valeurs de `usage.prompt_tokens` qui diffèrent de quelques jetons. Citez deux causes possibles. Pourquoi un tel écart importe-t-il pour un client au-delà de la seule facturation ?

<!--en:269bd065-->
1. [code] **Cache de préfixes pour un agent.** Un agent de programmation appelle un modèle 30 fois. La première instruction contient une instruction système et un contexte de dépôt totalisant 20 000 jetons. Chaque instruction suivante répète l'instruction précédente et y ajoute 1000 jetons : la réponse précédente du modèle et le résultat d'un outil.
    1. Combien de jetons d'instruction le moteur doit-il pré-remplir sur l'ensemble des 30 appels sans mise en cache de préfixes, et combien avec un cache conservant toutes les instructions antérieures ? Un fournisseur facture les jetons mis en cache au dixième de son tarif d'entrée normal. Quelle fraction de la facture d'entrée sans cache subsiste alors ?
    1. vLLM ne met en cache que des blocs complets et indexe chaque bloc par un hachage combinant la clé du bloc précédent et les identifiants des jetons propres au bloc. Implémentez ce mécanisme avec des blocs de 16 jetons sous la forme d'une fonction `prefill_tokens(cache, tokens)` qui renvoie le nombre de jetons à calculer et ajoute les nouveaux blocs complets à l'ensemble `cache`. Simulez l'agent à l'aide d'identifiants de jetons aléatoires et comparez le résultat à votre décompte de la première sous-question. Pourquoi la clé d'un bloc inclut-elle celle du bloc précédent ?
    1. Le framework d'agent inscrit l'heure courante, à la seconde près, dès la première ligne de l'instruction système. Relancez la simulation. Où conviendrait-il plutôt de placer cet horodatage ?
    1. Une application de recherche documentaire place trois documents parmi 50 à la suite d'une instruction système partagée, par ordre de pertinence. Deux requêtes récupèrent les trois mêmes documents mais dans un ordre différent. Quels blocs la seconde requête réutilise-t-elle ? Proposez un ordre qui accroît la réutilisation et précisez ce à quoi il renonce.

<!--en:59bb69c7-->
1. [code] **Arrivées et budget mémoire.** ● Étendez la cellule construisant `timeline` en un simulateur dont l'horloge avance par pas de décodage. La requête $i$ arrive au pas $a_i$, comporte une instruction de $P_i$ jetons et génère $T_i$ jetons, à raison d'un par pas à compter de son pas d'admission. Le serveur exécute au plus 64 séquences et conserve au plus 32 768 jetons de cache, chaque séquence occupant en cache son instruction augmentée des jetons générés jusque-là. Tirez les arrivées selon un processus de Poisson de taux $\lambda$ requêtes par pas, tirez $P_i$ uniformément entre 100 et 1000, et définissez $T_i$ comme un plus une variable exponentielle de moyenne 200, arrondie à l'entier inférieur et plafonnée à `max_tokens = 1024`. Mesurez le temps jusqu'au premier jeton en nombre de pas, entre l'arrivée et le premier jeton généré.
    1. Admettez les requêtes selon la règle premier arrivé, premier servi dès que le cache peut contenir l'instruction augmentée de `max_tokens`, soit le maximum dont une requête puisse jamais avoir besoin. Rejetez toute requête entrante lorsque 50 requêtes attendent déjà. Pour $\lambda \in \{0.05, 0.1, 0.15, 0.2\}$, indiquez le nombre de jetons générés par pas, les quantiles p50 et p95 du TTFT ainsi que la fraction rejetée.
    1. Admettez au contraire une requête dès que le cache peut accueillir son instruction plus un seul jeton. Lorsque les séquences actives dépassent la capacité du cache, préemptez la dernière requête admise, libérez son cache et replacez-la en tête de file d'attente afin qu'elle recalcule son cache lors de sa réadmission. Répétez les mesures. Le simulateur ne compte aucun temps pour le pré-remplissage. Quelle ressource ce recalcul consomme-t-il sur un serveur réel, et quelle ressource un déport du cache vers la mémoire CPU consommerait-il à la place ? Comment la prise en compte du coût de pré-remplissage modifierait-elle votre comparaison avec la première sous-question ?
    1. Ordonnez la file d'attente selon le nombre de jetons restants, du plus court au plus long, et exécutez les deux règles d'admission à $\lambda = 0.2$. Comparez cet ordre à la règle premier arrivé, premier servi sur le p95 du TTFT de l'ensemble des requêtes ainsi que sur celui des 5 % de requêtes ayant les sorties les plus longues.
    1. Un serveur connaît `max_tokens` mais ignore $T_i$. Selon quel critère pourrait-il alors ordonner la file d'attente, et quelle part du gain observé à la troisième sous-question peut-on espérer conserver ?
   :exlabel:`ex_model-serving-arrivals`

<!--en:da8f655b-->
1. **Échantillonnage spéculatif.** ● Dans le décodage spéculatif introduit par :citet:`Leviathan.Kalman.Matias.2023`, un modèle brouillon de loi du jeton suivant $q$ propose un jeton $x \sim q$, et le modèle cible, de loi du jeton suivant $p$, l'accepte avec probabilité $\min(1, p(x) / q(x))$. En cas de rejet, le jeton est tiré selon la loi résiduelle

   $$p'(x) = \frac{\max(0, p(x) - q(x))}{\sum_{x'} \max(0, p(x') - q(x'))}.$$

    1. Montrez que le jeton émis suit exactement la loi $p$ et que la probabilité d'acceptation vaut $\beta = \sum_x \min(p(x), q(x))$.
    1. À chaque tour, le modèle brouillon propose séquentiellement $\gamma$ jetons, puis une passe unique du modèle cible les évalue tous simultanément. Le modèle cible émet les jetons acceptés jusqu'au premier rejet, suivis d'un jeton supplémentaire tiré selon $p'$ après un rejet ou selon $p$ lorsque les $\gamma$ jetons ont tous été acceptés. Soit $\alpha$ la moyenne de la probabilité d'acceptation $\beta$ de la première sous-question sur les positions d'une séquence, en supposant chaque jeton brouillon accepté indépendamment avec probabilité $\alpha$. Montrez qu'un tour émet en espérance $(1 - \alpha^{\gamma + 1}) / (1 - \alpha)$ jetons. Un pas du brouillon prend une fraction $c$ de la durée d'un pas cible, et la passe d'évaluation dure un pas cible. Établissez l'accélération espérée par rapport au décodage ordinaire, puis déterminez la valeur optimale de $\gamma$ pour $c = 0.05$ et $\alpha \in \{0.6, 0.8, 0.9\}$.
    1. La passe d'évaluation ne dure un seul pas cible que tant qu'elle reste limitée par le trafic mémoire. Un serveur décode conjointement $b$ séquences, chacune évaluant $\gamma + 1$ positions par tour. En négligeant le cache, avec des poids stockés en bf16 et à raison de 2 FLOPs par paramètre et par jeton, au-delà de quelle taille de lot $b$ cette passe devient-elle limitée par le calcul sur le H100 de l'exercice :exref:`ex_model-serving-batch-limits` pour $\gamma = 4$ ? Qu'est-ce que cela implique pour le décodage spéculatif sur un serveur chargé par rapport à un utilisateur unique ?

<!--en:5335d342-->
1. [extended] **Débit utile sous charge.** ●● Transformez votre simulateur de l'exercice :exref:`ex_model-serving-arrivals` afin que son horloge progresse en secondes plutôt qu'en pas de décodage, pour Qwen3-8B servi sur le H100 de l'exercice :exref:`ex_model-serving-batch-limits` avec 72 GB consacrés aux poids et au cache paginé. Un pas traite $p$ jetons d'instruction ainsi qu'un jeton pour chacune des $b$ séquences en cours de décodage, lesquelles totalisent $K$ jetons en cache. En notant $N$ le nombre de paramètres, $F$ la cadence dense en bf16 et en reprenant les notations de l'exercice :exref:`ex_model-serving-batch-limits`, le pas dure

   $$t_\textrm{step} = \max\left(\frac{2N(p + b)}{F}, \frac{B_w + K B_\textrm{kv}}{\beta}\right),$$

   en négligeant les FLOPs des scores d'attention. Les requêtes arrivent selon un processus de Poisson de taux $\lambda$ requêtes par seconde, avec des longueurs d'instruction uniformes entre 500 et 4000 jetons, et des longueurs générées égales à un plus une variable exponentielle de moyenne 250, arrondies à l'entier inférieur et plafonnées à 2048. Une requête compte dans le débit utile lorsque son TTFT vaut au plus 1 s et que son TPOT, défini comme l'intervalle moyen entre ses jetons générés, vaut au plus 50 ms.
    1. Pré-remplissez intégralement chaque instruction admise en un seul pas. Estimez le taux de saturation à partir de $t_\textrm{step}$ avant de simuler. Balayez ensuite $\lambda$ d'une charge faible jusqu'à bien au-delà de la saturation, puis tracez le débit total et le débit utile en requêtes par seconde. À quel taux le débit utile culmine-t-il, et comment ce pic se compare-t-il à votre estimation ?
    1. Le pré-remplissage complet d'une longue instruction retarde le jeton suivant de toutes les séquences en cours de décodage. Implémentez le pré-remplissage découpé :cite:`Agrawal.Kedia.Panwar.ea.2024`, qui plafonne à un budget donné le nombre total de jetons traités par pas – jetons de décodage inclus – et répartit une instruction sur plusieurs pas. Répétez le balayage pour des budgets de 512, 2048 et 8192 jetons. Quel budget maximise le débit utile ? Comment la réponse dépend-elle des deux SLO ?
    1. Ajoutez un contrôle d'admission qui rejette une requête dès que sa cible de TTFT ne peut plus être tenue. Comment modifie-t-il le débit utile au-delà de la saturation ? Expliquez pourquoi, en son absence, le débit utile s'effondre tandis que le débit brut demeure élevé.
    1. Supposons que chaque client abandonne sa requête au bout de 10 s et la renvoie une unique fois. Comparez le débit utile lorsque le serveur poursuit la génération des requêtes abandonnées et lorsqu'il les annule.
    1. Indiquez le plus grand taux d'arrivée pour lequel au moins 90 % de l'ensemble des requêtes entrantes respectent simultanément les deux SLO – en comptant les requêtes rejetées comme des échecs – ainsi que la configuration permettant de l'atteindre.

<!--en:75a07f82-->
[Discussions](https://d2l.discourse.group/t/36847)

<!--en:fbd44802-->
Service de modèles : pré-remplissage et décodage, mise en lots continue, PagedAttention et SLO<br>**TTFT et TPOT · débit utile · GGUF et AWQ/FP8 · vLLM et SGLang · mise en lots continue · PagedAttention · cache de préfixes · décodage spéculatif**

<!--en:925423d1-->
::: {.slide title="Des notebooks mono-utilisateur au service multi-utilisateur"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:bbb39ad7-->
- **Pourquoi le traitement séquentiel s'effondre :** exécuter l'une après l'autre 100 requêtes de deux secondes fait attendre le 100e utilisateur **plus de 3 minutes** tout en relisant les poids 100 fois séparément ($98\%$ d'inactivité des unités arithmétiques).

<!--en:f16e4aae-->
- **Pourquoi la mise en lots dynamique transforme le décodage :** faire progresser conjointement $b$ utilisateurs simultanés ne lit les $16.4\text{ GB}$ de poids du modèle **qu'une seule fois par pas** pour l'ensemble des $b$ utilisateurs, multipliant le débit par $30\text{--}50\times$.

<!--en:ce006152-->
::: {.slide title="Deux phases de génération : pré-remplissage et décodage"}

<!--en:0a9c33e3-->
[Anatomie de la charge]{.kicker}

<!--en:5f8df57e-->
Toute requête générative traverse deux régimes de calcul physiquement distincts, qui correspondent directement aux deux métriques de latence ressenties à l'usage :

<!--en:0bd5a4e7-->
- **1. Pré-remplissage de l'instruction $\to$ temps jusqu'au premier jeton (TTFT) :**
  - Traite en parallèle les $p$ jetons de l'instruction pour remplir le cache KV initial.
  - Forte intensité arithmétique (**limité par le calcul**) ; fixe l'attente avant l'apparition du premier mot.

<!--en:79e9d361-->
- **2. Décodage autorégressif $\to$ temps par jeton généré (TPOT) :**
  - Génère un nouveau jeton par séquence active et par pas.
  - Faible intensité arithmétique (**limité par la bande passante mémoire**) ; fixe la cadence de lecture en flux continu ($\text{tok/s} = 1/\text{TPOT}$).

<!--en:4e0e602c-->
::: {.slide title="SLO de latence, débit brut et débit utile"}

<!--en:bb40f9ca-->
[Métriques de production]{.kicker}

<!--en:cc5cde65-->
- **Objectifs de niveau de service (SLO) :** encadrent à la fois le temps jusqu'au premier jeton (p. ex. $\text{TTFT} \le 1.0\text{ s}$) et le temps par jeton généré ($\text{TPOT} \le 50\text{ ms}$, soit $\ge 20\text{ tok/s}$ par utilisateur).

<!--en:b3ee6d35-->
- **Débit utile face au débit brut :** en cas de surcharge, la file d'attente explose si bien que **le débit utile (requêtes/s conformes aux SLO) s'effondre vers zéro**, alors même que le débit brut en jetons/s reste collé près de $100\%$ de sa crête.

<!--en:f211de96-->
::: {.slide title="Adapter la pile de service à la charge de travail (nov. 2026)"}

<!--en:ec4fd786-->
[Panorama des moteurs]{.kicker}

<!--en:8221a62b-->
- **Local et lots hors ligne :** utiliser **Ollama / LM Studio** (`llama.cpp` GGUF) ou **MLX** pour un usage local confidentiel, et **vLLM en mode hors ligne** pour maximiser le nombre de jetons par dollar sur l'évaluation de jeux de données.

<!--en:ef593be1-->
- **API en ligne et parcs de centres de données :** utiliser **vLLM** ou **SGLang** (arbre de préfixes RadixAttention) pour les services multi-utilisateurs à faible latence, et **NVIDIA Dynamo + TensorRT-LLM** pour les grappes multi-nœuds désagrégées.

<!--en:32def55e-->
::: {.slide title="Moteurs de service local et quantification GGUF"}

<!--en:faa801e1-->
[Inférence mono-utilisateur]{.kicker}

<!--en:472fe4f7-->
- **Empreintes GGUF de Qwen3-8B ($8.2\text{B}$) :** `Q4_K_M` ($\sim 4.9\text{ bits/w}$) occupe $\sim 5.2\text{ GB}$, `Q5_K_M` occupe $\sim 5.8\text{ GB}$ et `Q8_0` occupe $\sim 8.7\text{ GB}$.

<!--en:73b8563b-->
- **Capacité, vitesse et cache KV :** des poids sur 4 bits doublent presque la vitesse de décodage pour un lot de taille 1 par rapport à 8 bits, tout en laissant sur une carte de 16 GB l'espace requis par un cache KV BF16 de 32K ($\sim 4.8\text{ GB}$).

<!--en:1ee27c3c-->
::: {.slide title="Arithmétique du décodage par lots et plafond du TPOT"}

<!--en:240528a6-->
[Modèle roofline multi-utilisateur]{.kicker}

<!--en:9ba668f9-->
- **Qwen3-8B (BF16) sur H100 ($\beta = 3.35\text{ TB/s}$, $n = 2{,}048$) :** faire passer $b$ de $1 \to 64$ n'augmente le TPOT que d'un facteur $2.1\times$ ($5.0 \to 10.7\text{ ms}$) tout en multipliant le débit par **$30\times$** ($201 \to 6{,}000\text{ tok/s}$).

<!--en:fb596ed5-->
- **Plafond SLO et cache KV :** un SLO de TPOT à $20\text{ ms}$ plafonne la taille du lot à $b_{\max} = 167$ ($8{,}350\text{ tok/s}$), s'approchant du plafond imposé par le cache KV $\beta/(n B_{\text{kv}}) \approx 11{,}090\text{ tok/s}$.

<!--en:3e94836c-->
::: {.slide title="Moteurs serveurs : vLLM, SGLang, TensorRT-LLM, Dynamo"}

<!--en:1951c28f-->
[Architectures multi-utilisateurs]{.kicker}

<!--en:b3d9f40a-->
- **vLLM et SGLang :** vLLM standardise PagedAttention, la mise en lots continue et le service compatible OpenAI (`vllm serve`) ; **RadixAttention** dans SGLang stocke les caches KV dans un arbre radix adapté aux agents multi-tours.

<!--en:b040a898-->
- **TensorRT-LLM et NVIDIA Dynamo :** TensorRT-LLM compile des noyaux FP8/NVFP4 ajustés au matériel, tandis que Dynamo désagrège **le pré-remplissage et le décodage sur des groupes de GPU distincts** avec un routage sensible aux préfixes.

<!--en:56561445-->
::: {.slide title="Contrat d'API OpenAI et tests de conformité"}

<!--en:64d679f3-->
[Portabilité du code client]{.kicker}

<!--en:8c938eaf-->
Comme les moteurs locaux et serveurs implémentent le schéma Chat Completions d'OpenAI, les applications clientes passent d'une instance Ollama locale à une grappe vLLM en nuage en ne modifiant que `base_url` et `model` :

<!--en:2297e73e-->
- **Pourquoi des schémas d'API identiques divergent malgré tout à l'exécution :**
  - Des différences d'espaces dans les gabarits Jinja de dialogue ou de jetons BOS décalent `usage.prompt_tokens` et consomment différemment le budget de contexte.
  - Les blocs de statistiques en flux continu (`stream_options`), la troncature sur les chaînes `stop` et les moteurs grammaticaux de sorties structurées varient selon le serveur.
  - **Non-déterminisme lié à la taille du lot :** même à `temperature=0`, un serveur vLLM chargé regroupe les requêtes en lots de formes variables, modifiant l'ordre des réductions flottantes au point de faire basculer des égalités quasi parfaites sur l'argmax.

<!--en:651358c8-->
::: {.slide title="Mise en lots continue : éliminer le gaspillage du remplissage statique"}

<!--en:315be2e8-->
[Technique moteur 1]{.kicker}

<!--en:beca1164-->
La mise en lots statique verrouille $b$ requêtes ensemble jusqu'à la fin de la génération la plus longue, gaspillant des emplacements GPU dès que les réponses courtes se terminent plus tôt :

<!--en:e2374378-->
- **Ordonnancement à l'échelle de l'itération (mise en lots continue) :**
  - À l'issue de *chaque pas de décodage*, le moteur repère les séquences ayant émis `<eos>` ou atteint `max_tokens`.
  - Les séquences achevées sortent immédiatement en libérant leurs blocs de cache KV, et les requêtes en attente intègrent le lot dès le pas suivant.

<!--en:f04035e4-->
- **Résultat sur des requêtes de `[5, 2, 7, 3]` jetons générés avec 2 emplacements :** la mise en lots continue achève les quatre requêtes en **9 pas de décodage au lieu de 12** ($25\%$ de pas en moins ; le taux d'occupation des emplacements grimpe de $71\%$ à $94\%$).

<!--en:9c345563-->
::: {.slide title="Simuler en code un ordonnanceur de mise en lots continue"}

<!--en:86fa69b7-->
[Ordonnanceur exécutable]{.kicker}

<!--en:956d53cb-->
Dix lignes de Python suffisent à exprimer l'automate à états d'une boucle de mise en lots continue à l'échelle de l'itération :

<!--en:24d8be3d-->
- **Remplissage pas à pas des emplacements :**
  - Le pas 1 démarre avec `(5, 2)`. Au bout de 2 pas, la requête de 2 jetons s'achève (il reste `(3,)`) et la requête de 7 jetons occupe aussitôt l'emplacement 2 (`(3, 7)`).
  - Lorsque la première requête se termine au pas 5, la dernière requête de 3 jetons rejoint celle de 7 jetons à qui il en reste 4 (`(4, 3)`), ne laissant que 1 pas final à simple occupation.

<!--en:0a78e147-->
::: {.slide title="PagedAttention et dimensionnement de la capacité du cache KV"}

<!--en:993f397d-->
[Technique moteur 2]{.kicker}

<!--en:e64996d6-->
- **Gaspillage de la réservation contiguë (`max_len=32,768`) :** réserve $4.83\text{ GB/seq}$ sur les $55.6\text{ GB}$ de VRAM libre d'un H100, ne logeant que **$b = 11$ séquences** tout en laissant vide $93.7\%$ de la mémoire KV réservée pour $n = 2{,}048$.

<!--en:065fdfad-->
- **PagedAttention (blocs virtuels de 16 jetons) :** alloue à la demande des blocs de $2.36\text{ MB}$ ($< 0.7\%$ de perte interne), multipliant la capacité simultanée par **$16.7\times$ jusqu'à $b = 184$ séquences**, de sorte que le SLO de TPOT à $20\text{ ms}$ ($b = 167$) devient la première contrainte active.

<!--en:ae76088e-->
::: {.slide title="Mise en cache de préfixes et structuration des instructions"}

<!--en:8cc6044e-->
[Technique moteur 3]{.kicker}

<!--en:724274b8-->
Lorsque plusieurs requêtes partagent exactement la même séquence initiale de jetons (instructions système, exemples en contexte ou fichiers d'un dépôt), la **mise en cache de préfixes** réutilise les blocs KV précalculés sans relancer le pré-remplissage :

<!--en:d13f2600-->
- **Hachage chaîné des blocs :** chaque bloc de 16 jetons est indexé par $\text{hash}(\text{parent\_block\_key}, \text{token\_ids})$, car l'auto-attention causale fait dépendre la représentation de chaque jeton de tous les jetons qui le précèdent.

<!--en:adcaf5c9-->
- **Agent de programmation sur 30 tours (contexte initial de $20\text{K}$ + $1\text{K}$ ajouté par tour) :**
  - Sans cache, le pré-remplissage calcule $\sum_{k=0}^{29} (20 + k)\text{K} = \mathbf{1{,}035{,}000\text{ tokens}}$.
  - Avec cache de préfixes, il ne calcule que $20\text{K} + 29 \times 1\text{K} = \mathbf{49{,}000\text{ tokens}}$ (**$21\times$ moins de travail de pré-remplissage**).

<!--en:ec27b42a-->
- **Règle de conception des instructions :** ne jamais placer un horodatage à la seconde dès la ligne 1 d'une instruction système, sous peine d'invalider toute la chaîne de hachage dès le bloc 0. Reléguer les métadonnées volatiles à la *fin* de l'instruction.

<!--en:a89d9df7-->
::: {.slide title="Décodage spéculatif et quantification sur serveur"}

<!--en:8f14c006-->
[Technique moteur 4]{.kicker}

<!--en:99ef6cb8-->
- **Brouillon et vérification parallèle :** un petit modèle brouillon $q$ (coût $c \ll 1$) propose $\gamma$ jetons ; une seule passe du modèle cible $p$ vérifie les $\gamma+1$ jetons en parallèle tout en préservant exactement la distribution cible (accélération de $2.80\times$ pour $\alpha=0.8, \gamma=4, c=0.05$).

<!--en:82cb739c-->
- **Limite sur serveur chargé :** la vérification parallèle n'est gratuite que tant qu'elle reste limitée par la mémoire ; sur H100 ($I^* \approx 295$), tout lot $b > 295/(\gamma+1) = 59$ bascule en régime limité par le calcul.

<!--en:cd977368-->
::: {.slide title="Pré-remplissage découpé, contrôle d'admission et exploitation"}

<!--en:804dd38b-->
[Fiabilité en production]{.kicker}

<!--en:b1542776-->
- **Pré-remplissage découpé :** fractionne les longues instructions de 16K en budgets fixes par pas (p. ex. $2{,}048$ jetons/pas) et y greffe les jetons de décodage actifs afin que les rafales de pré-remplissage ne fassent jamais bondir le TPOT.

<!--en:b4716b67-->
- **Admission, annulation et verrouillage conjoint :** rejeter tôt les arrivées lorsque la file d'attente compromet le SLO de TTFT, interrompre les flux HTTP déconnectés, placer en frontal un proxy gérant TLS, authentification et quotas, et figer ensemble `(model_sha, tokenizer, quant, engine)`.

<!--en:d16e92a8-->
::: {.slide title="Vérification des acquis : cache KV, mise en lots et réutilisation de préfixes"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:a2fc0fd0-->
Tester les calculs de dimensionnement du service de modèles sur ces trois scénarios :

<!--en:9a741ecd-->
1. Dans un service de génération augmentée par récupération (RAG), une instruction système partagée de 2000 jetons est suivie de 3 documents extraits d'un corpus de 50 documents. La requête 1 récupère `[Doc A, Doc B, Doc C]` et la requête 2 récupère `[Doc B, Doc A, Doc C]`. Avec un cache de préfixes par blocs hachés, quels blocs KV la requête 2 réutilise-t-elle, et comment augmenter le taux de succès du cache ?

<!--en:040a11d1-->
2. Sur un H100 servant Qwen3-8B (contexte moyen $n = 2{,}048$, budget mémoire de $72\text{ GB}$), le service impose un SLO $\text{TPOT} \le 20\text{ ms}$ ($b_{\max,\text{SLO}} = 167$). Entre une allocation contiguë `max_model_len=32768` ($b_{\max,\text{mem}} = 11$) et PagedAttention ($b_{\max,\text{mem}} = 184$), quelle contrainte limite la taille du lot dans chaque cas ?

<!--en:557b98b6-->
**Réponses :**

<!--en:e857af46-->
1. La requête 2 ne réutilise **que l'instruction système de 2000 jetons**. Comme `Doc B` occupe la position 2001 à la place de `Doc A`, tous les hachages de blocs changent à partir du jeton 2001. Trier les documents récupérés selon un **ordre canonique d'identifiant** (`[Doc A, Doc B, Doc C]`) autorise la réutilisation complète du préfixe commun dès que deux sous-ensembles partagent leurs premiers documents, au prix d'un éventuel biais positionnel lié à l'ordre de pertinence.

<!--en:609faaad-->
2. Sous **réservation contiguë**, c'est **la capacité mémoire qui sature en premier** ($11 \ll 167$, sous-exploitant le GPU). Sous **PagedAttention**, la mémoire accueille $184$ séquences : c'est donc **le SLO de latence TPOT à $20\text{ ms}$ qui s'active en premier** à $b = 167$.

<!--en:a2cd1cc1-->
::: {.slide title="Vérification des acquis : cache KV, mise en lots et préfixes (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:4b0228ef-->
3. Pour un décodage spéculatif ayant un coût de brouillon $c = 0.05$, un taux d'acceptation $\alpha = 0.8$ et $\gamma = 4$ jetons proposés, quelle est l'accélération espérée par rapport au décodage standard de lot 1 ?

<!--en:23db34b8-->
**Réponse :**

<!--en:19f1302a-->
3. Nombre espéré de jetons par tour $= (1 - 0.8^5) / (1 - 0.8)$ $= 0.67232 / 0.2 = \mathbf{3.362\text{ tokens}}$ en une durée $1 + 4(0.05) = \mathbf{1.20\text{ target steps}}$, soit une **accélération de $\mathbf{2.80\times}$**.

<!--en:40b7a0d2-->
::: {.slide title="Résumé : systèmes de service de modèles"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:9096ab99-->
| Composant du service | Principe physique ou algorithmique | Règle d'ingénierie en production |

<!--en:986a80e3-->
| **Pré-remplissage et décodage** | Le pré-remplissage est parallèle et limité par le calcul (fixe le TTFT) ; le décodage est séquentiel et limité par la bande passante (fixe le TPOT) | Optimiser le pré-remplissage via cœurs tensoriels et cache de préfixes ; optimiser le décodage via mise en lots et quantification |

<!--en:6c5590a7-->
| **Passage à l'échelle du décodage groupé** | $t(b) = (B_w + b \, n \, B_{\text{kv}}) / \beta$ | La mise en lots amortit la lecture des poids $B_w$ jusqu'à ce que le trafic du cache KV $b \, n \, B_{\text{kv}}$ ou le SLO de TPOT plafonne $b$ |

<!--en:09713019-->
| **Mise en lots continue** | Retire les séquences achevées et remplit les emplacements libres à chaque pas de décodage | Élimine les bulles de remplissage statique et relève le taux d'occupation du GPU |

<!--en:e99d33b4-->
| **PagedAttention** | Alloue le cache KV à la demande par blocs virtuels de 16 jetons | Élimine $\sim 90\%+$ du gaspillage de réservation contiguë, multipliant la capacité de lot simultané par $> 10\times$ |

<!--en:0f1b10f1-->
| **Mise en cache de préfixes** | Réutilise les blocs KV partageant la même chaîne de hachage | Placer les instructions système statiques et le contexte canonique *avant* les horodatages dynamiques ou la question de l'utilisateur |

<!--en:f5d4a93f-->
| **Débit utile et admission** | La surcharge gonfle les files d'attente : le débit utile s'effondre bien que le débit brut reste élevé | Combiner pré-remplissage découpé, contrôle d'admission précoce fondé sur le TTFT et propagation des annulations clientes |
