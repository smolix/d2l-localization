<!--en:89775820-->
# Performances de calcul

<!--en:549c6289-->
Jusqu'ici, nous avons entraîné chaque modèle en écrivant le réseau, en lançant la boucle d'entraînement et en patientant, prenant la durée d'un pas et l'occupation mémoire comme des données immuables. Cette attitude cesse d'être tenable lorsqu'une exécution prend des jours, qu'un modèle ne tient plus sur la carte ou qu'un second GPU ralentit l'entraînement au lieu de l'accélérer. Reprenons le GPT de la :numref:`sec_gpt`, rendu deux fois plus large afin de fournir davantage de travail au GPU. Diviser le nombre d'opérations arithmétiques d'un pas d'entraînement par la cadence de crête du GPU donne la durée minimale théorique de ce pas ; pourtant, le pas mesuré dure plusieurs fois plus longtemps. Où passe le reste du temps ?

<!--en:9065c484-->
Les architectes des ordinateurs se sont heurtés à cette question bien avant l'apprentissage profond. Dès les années 1990, la vitesse des processeurs avait tellement distancé celle de leur mémoire que nombre de programmes passaient l'essentiel de leur temps à attendre les données. En 2009, Williams, Waterman et Patterson en ont résumé la conséquence dans le modèle *roofline* :cite:`Williams.Waterman.Patterson.2009` : un programme ne s'exécute pas plus vite que ne le permettent ses unités arithmétiques, ni plus vite que la mémoire ne peut lui livrer les octets dont il a besoin. Un GPU piloté depuis Python ajoute une troisième limite : le coût côté hôte lié à l'émission de chaque opération. Identifier laquelle de ces trois limites freine un pas détermine quelle modification l'accélérera. Ce point de vue éclaire plusieurs choix effectués dans les chapitres précédents, comme l'emploi de grands mini-lots et de formats numériques sur 16 bits (:numref:`sec_numerics`), et fournit une méthode générale : compter les opérations arithmétiques et les octets d'un pas, prédire sa durée, la mesurer, puis expliquer l'écart.

<!--en:c6fc2e2b-->
Tout repose sur la :numref:`sec_perf_model`, qui introduit l'*intensité arithmétique* (le nombre de FLOP effectués par octet déplacé) et met cette méthode en pratique. La section consacrée au matériel (:numref:`sec_hardware`) explique d'où viennent la puissance arithmétique de crête et la bande passante mémoire. La compilation (:numref:`sec_compilation`) et les techniques de gestion mémoire de la :numref:`sec_memory_precision` constituent les outils mono-GPU que la plupart des praticiens emploient au quotidien. Trois sections ajoutent ensuite plusieurs GPU : le parallélisme de données étudié à partir des premiers principes (:numref:`sec_multi_gpu`) puis en pratique (:numref:`sec_multi_gpu_concise`), suivi du *partitionnement* (sharding) des poids, des gradients et de l'état de l'optimiseur entre les cartes (:numref:`sec_sharding`) afin de pouvoir entraîner des modèles plus volumineux que la mémoire d'un seul GPU. Enfin, l'étude de cas (:numref:`sec_fast_transformer`) revient au GPT évoqué plus haut sur un puis quatre GPU et rend compte de la durée de son pas à la milliseconde près.

<!--en:db7377ea-->
Nous supposons que vous savez chronométrer du code sur GPU et relever son pic d'utilisation mémoire (:numref:`sec_use_gpu`), que vous connaissez les formats bf16 et tf32 (:numref:`sec_numerics`), et que vous avez déjà rencontré le modèle GPT ainsi que son cache clé-valeur (:numref:`sec_gpt`, :numref:`sec_kv-cache`). Toutes les mesures proviennent d'un même hôte équipé de quatre cartes RTX 4090, sous PyTorch 2.11 et JAX 0.12. Sur votre machine, les durées différeront ; les décomptes de FLOP et d'octets, eux, ne changeront pas, pas plus que la méthode qui les transforme en prédictions.

<!--en:d3fc9c8f-->
Performances de calcul : modèles roofline, matériel, compilateurs et passage à l'échelle multi-GPU<br>**intensité arithmétique · bornes roofline et de lancement · mémoire et précision · fusion et graphes CUDA · communications collectives et FSDP**

<!--en:9cfc653f-->
::: {.slide title="Quatre goulets d'étranglement gouvernent le temps et la capacité d'entraînement"}

<!--en:acc8203e-->
[Le problème central]{.kicker}

<!--en:83f99cd3-->
- **Calcul ($P$) contre bande passante ($\beta$) :** les grands GEMM $8192^2$ en `bf16` saturent les cœurs tensoriels près de $165\text{ TFLOP/s}$, tandis que les additions élément par élément ($I = 0.25$) plafonnent à $0.25\text{ TFLOP/s}$.

<!--en:c1bba8c6-->
- **Lancement par l'hôte ($h$) :** émettre des noyaux en mode immédiat depuis Python coûte $10\text{--}100\,\mu\text{s}$ par opération, laissant le GPU inactif entre des appels d'une microseconde.

<!--en:98072254-->
- **Capacité mémoire ($C$) :** un GPT de 1 milliard de paramètres avec Adam en `fp32` consomme $16N \approx 15.1\text{ GiB}$ sur une carte de $24\text{ GiB}$ avant même de stocker les activations d'un seul jeton.

<!--en:d4347d14-->
::: {.slide title="Le modèle temporel à trois planchers et le point de crête roofline"}

<!--en:fdea0be7-->
[Modèle analytique unificateur]{.kicker}

<!--en:37d5a07f-->
- **Intensité arithmétique ($I = \textrm{FLOPs}/\textrm{bytes}$) :** mesure le nombre d'opérations effectuées par octet transféré entre la DRAM hors puce et les registres ou la SRAM sur puce.

<!--en:f13f4db5-->
- **Point de crête ($I^* = P/\beta$) :** abscisse où le plafond de bande passante $I\beta$ rejoint le plafond de calcul $P$ ($I^* \approx 164\text{ FLOP/B}$ en `bf16` sur RTX 4090 ; $\sim 295$ sur H100).

<!--en:81da9a50-->
- **Passage à l'échelle multi-GPU :** répartir le calcul sur $k$ GPU ajoute la latence et le temps de transfert des opérations collectives $\alpha + \frac{2(k-1)}{k}S\beta_{\textrm{link}}$.

<!--en:f822e7b2-->
::: {.slide title="Cinq constantes matérielles caractérisent l'hôte de référence" only="pytorch"}

<!--en:58ad8689-->
[Machine de référence]{.kicker}

<!--en:64333825-->
- **Calcul et bande passante ($P, \beta, I^*$) :** quatre RTX 4090 de $24\text{ GiB}$ délivrent $P = 165.2\text{ TFLOP/s}$ (`bf16`) et une bande passante DRAM $\beta = 1.01\text{ TB/s}$ ($I^* \approx 164\text{ FLOP/B}$).

<!--en:aa13136d-->
- **Lancement hôte ($h$) :** l'émission d'une opération unique coûte $\sim 13\,\mu\text{s}$.

<!--en:c64da95f-->
- **Liaison inter-GPU ($\beta_{\textrm{link}}$) :** les all-reduce PCIe 4.0 relayés par l'hôte tournent à $\sim 2.4\text{ GB/s}$ de bande passante effective ($0.42\text{ ns/B}$).

<!--en:07e28794-->
::: {.slide title="Cinq constantes matérielles caractérisent l'hôte de référence" only="jax"}

<!--en:58ad8689-2-->
[Machine de référence]{.kicker}

<!--en:64333825-2-->
- **Calcul et bande passante ($P, \beta, I^*$) :** quatre RTX 4090 de $24\text{ GiB}$ délivrent $P = 165.2\text{ TFLOP/s}$ (`bf16`) et une bande passante DRAM $\beta = 1.01\text{ TB/s}$ ($I^* \approx 164\text{ FLOP/B}$).

<!--en:8931d8c6-->
- **Lancement hôte ($h$) :** l'émission non compilée par JIT d'une opération unique coûte $50\text{--}100\,\mu\text{s}$.

<!--en:c64da95f-2-->
- **Liaison inter-GPU ($\beta_{\textrm{link}}$) :** les all-reduce PCIe 4.0 relayés par l'hôte tournent à $\sim 2.4\text{ GB/s}$ de bande passante effective ($0.42\text{ ns/B}$).

<!--en:84b25b7f-->
::: {.slide title="Feuille de route architecturale du chapitre §{num:chap_performance}"}

<!--en:ddfd1d8f-->
[Structure du chapitre]{.kicker}

<!--en:044ce76f-->
- **§{sec_perf_model}–§{num:sec_hardware} Modèle roofline et matériel :** intensité arithmétique, chronométrage synchronisé, hiérarchie mémoire, SM, cœurs tensoriels et invariant de balayage de $20\text{ ms}$.

<!--en:c521751c-->
- **§{sec_compilation}–§{num:sec_memory_precision} Compilateurs et mémoire :** traçage symbolique, fusion d'opérateurs ($9\times$), graphes CUDA, état Adam en $16N$, `bf16`, rematérialisation et accumulation.

<!--en:cfd0074a-->
- **§{sec_multi_gpu}–§{num:sec_fast_transformer} Multi-GPU et étude de cas :** all-reduce en anneau, compartimentage DDP, partitionnement ZeRO/FSDP et accélération pas à pas de $6\times$ sur GPT.

<!--en:83b000ef-->
::: {.slide title="Comment étudier ce chapitre"}

<!--en:123f19cf-->
[Guide d'étude]{.kicker}

<!--en:e740867f-->
- **Toujours prédire avant de mesurer :** avant d'exécuter une cellule de banc d'essai, poser par écrit les FLOP, les octets déplacés et le plancher prédit $\max(h, \textrm{FLOPs}/P, \textrm{bytes}/\beta)$. Lorsqu'une mesure s'écarte de l'estimation sur papier, la différence révèle un transfert mémoire non comptabilisé, une barrière hôte cachée ou une contention des SM.

<!--en:51ab4ecd-->
- **Vérifier d'abord l'équivalence numérique :** une optimisation qui altère silencieusement les gradients, les statistiques de normalisation par lots ou le masque causal est un bogue, non une accélération. Chaque section associe les mesures de vitesse à des vérifications de gradients sur un pas (`allclose`) et à des seuils de perte de validation de bout en bout.

<!--en:6ba34608-->
**À suivre (§{sec_perf_model} Le modèle de performance) :** définition de l'intensité arithmétique, construction de la borne roofline, pièges du chronométrage asynchrone et profilage d'un pas complet d'entraînement de MLP.
