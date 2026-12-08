<!--en:5079c8f0-->
# Guide de contribution

<!--en:0353d411-->
À ce stade, vous avez exécuté un grand nombre des notebooks de ce livre et vous avez peut-être relevé une phrase ambiguë, un indice transposé dans une équation ou une cellule qui échoue avec une version récente d'une bibliothèque. Une correction doit se répercuter partout où ce texte ou ce code figure : sur le site web, dans le PDF, dans le notebook de chaque framework et sur la diapositive qui cite la même cellule. Comment une correction d'une seule ligne atteint-elle tous ces supports, et comment nous assurons-nous qu'elle n'a rien cassé ?

<!--en:43ed6569-->
Ce livre est maintenu à la manière d'un logiciel libre. Chaque page provient d'un unique fichier Markdown placé sous gestion de versions, un système de construction génère tout le reste à partir de ces fichiers, et une modification est prête pour la relecture dès que les notebooks qu'elle touche s'exécutent et que le site se compile. Nous décrivons ici le système de construction, le flux de travail Git permettant de proposer une modification, l'usage facultatif d'agents de programmation et les vérifications qu'un changement doit franchir. Les mêmes exigences se posent dans tout dépôt d'apprentissage automatique dont les documents doivent pouvoir s'exécuter.

<!--en:17cc5f72-->
## La construction du livre

<!--en:cce63472-->
### Une source unique, de multiples artefacts

<!--en:10692b44-->
Chaque section est enregistrée dans un seul fichier Markdown ; celle-ci correspond à `chapter_appendix-tools-for-deep-learning/developers-guide.md`. Le système de construction produit tous les autres artefacts à partir de ces sources :

<!--en:0f3d901b-->
Cette architecture entraîne trois conséquences pratiques :

<!--en:331e41ed-->
* **Ne modifiez jamais les fichiers générés.** Toute modification apportée à un fichier `.qmd` ou `.ipynb` est écrasée lors de la construction suivante. Éditez la source `.md` puis régénérez.

<!--en:1d67e654-->
* **Les onglets de frameworks cohabitent dans un même fichier.** Un bloc de code marqué `%%tab pytorch` n'apparaît que dans la vue PyTorch ; un bloc Python sans balise apparaît dans chaque notebook issu du fichier. Le fichier produit un notebook pour chaque framework mentionné par au moins l'un de ses blocs balisés, et un fichier dépourvu de balises ne produit qu'un notebook PyTorch. Un même fichier source engendre ainsi jusqu'à quatre notebooks qui doivent tous s'exécuter. Les chapitres des parties Fondamentaux, Modèles d'image, Mathématiques pour l'apprentissage profond et Outils pour l'apprentissage profond prennent en charge les quatre frameworks ; les chapitres de la partie Sujets avancés prennent en charge PyTorch et JAX (avec le :numref:`chap_reinforcement_learning` en PyTorch), et la partie Modèles de langage utilise PyTorch.

<!--en:acc22337-->
* **L'identité des cellules est stable.** Chaque bloc Python porte un identifiant permanent (attribué par `tools/add_cell_ids.py`) afin que les diapositives, les sorties exécutées et les vues par framework puissent désigner une cellule malgré les renommages et les déplacements.

<!--en:623cbf02-->
Les sources sont écrites en Markdown plutôt qu'au format notebook pour des raisons de gestion de versions. Un fichier `.ipynb` est un document JSON mêlant code, sorties, compteurs d'exécution et métadonnées d'éditeur, si bien que la correction d'un seul mot suivie d'une réexécution modifie de nombreuses lignes au-delà de ce mot ; un diff Markdown ne montre que la prose et le code modifiés. Les sorties exécutées sont stockées séparément et ne sont recapturées que lorsque le code qui les a produites, le code de bibliothèque qu'il appelle ou la version du framework change.

<!--en:b0b597d1-->
La bibliothèque `d2l` que vous avez importée tout au long du livre est générée de la même façon. La commande `make lib` extrait chaque bloc marqué `#@save` dans les modules propres à chaque framework : `d2l/torch.py`, `d2l/tensorflow.py`, `d2l/jax.py` et `d2l/mxnet.py`. Une correction effectuée à l'endroit où une fonction est enseignée se propage à tous les chapitres ultérieurs après reconstruction, raison pour laquelle ces fichiers comportent un en-tête avertissant de ne pas les modifier directement. Les notebooks Colab et Kaggle de la :numref:`sec_hosted_notebooks` sont eux aussi générés sur une branche distincte, `notebooks`, reconstruite à partir des sources et jamais éditée à la main.

<!--en:0548b902-->
### Organisation du dépôt

<!--en:6e9cc751-->
La racine du dépôt réunit les sources, les points d'entrée de construction et la documentation qui les détaille :

<!--en:a4a45156-->
Sur un clone vierge, `./bootstrap.sh` installe Git LFS, qui stocke les images des sorties versionnées, récupère ces images et crée `.venv-build`, l'environnement contenant Quarto. Ensuite, `make html` compile l'ensemble du site à partir des sorties versionnées sur un ordinateur portable sans GPU ; l'exécution des notebooks constitue une étape distincte. Le Makefile requiert GNU Make 4,3 ou ultérieur, que macOS ne fournit qu'au travers d'une installation complémentaire (`gmake` via MacPorts, par exemple). La commande `make help` énumère les cibles disponibles et `docs/build-system.md` les explique.

<!--en:e0cc17a7-->
## Bases de Git

<!--en:b236ea35-->
Chaque modification apportée au livre circule sous la forme d'un commit Git sur une branche de votre propre copie du dépôt. Si vous utilisez déjà Git au quotidien, vous pouvez passer à la suite. Commencez par créer cette copie : cliquez sur **Fork** sur la [page du dépôt](https://github.com/smolix/d2l-neu), puis clonez votre bifurcation et créez une branche dédiée à votre modification :

<!--en:3ba5a521-->
Modifiez le fichier source `.md`, puis enregistrez et publiez le changement :

<!--en:85f8e70e-->
GitHub vous proposera alors d'ouvrir une *demande de fusion* (pull request) : votre branche, proposée à l'intégration, accompagnée d'un diff que les mainteneurs peuvent relire et commenter. (L'[outil en ligne de commande `gh`](https://cli.github.com/) réalise la même opération via `gh pr create`.) Des demandes de fusion courtes et ciblées sont plus simples à relire que des modifications étalées sur plusieurs chapitres.

<!--en:0c45ff19-->
## Agents de programmation

<!--en:16e4fa6a-->
Un agent de programmation est un modèle de langage qui lit le dépôt, modifie des fichiers et exécute des commandes. Il est utile pour des tâches bien délimitées : localiser la définition d'une fonction, propager une modification mécanique entre les variantes de frameworks ou lancer les vérifications et analyser leurs échecs. Son emploi est facultatif et ses modifications exigent la même relecture que celles de n'importe quel contributeur. Trois propriétés de ce dépôt rendent cette assistance efficace en pratique :

<!--en:26578e40-->
* **La construction est documentée.** `CLAUDE.md` et `docs/` indiquent à un agent comment régénérer, exécuter et compiler les artefacts. Ces mêmes instructions servent aux contributeurs humains.

<!--en:edfc3c28-->
* **La vérification est exécutable.** Une modification est valide lorsque le notebook s'exécute de bout en bout dans chaque framework qu'il comporte, que l'audit des sorties versionnées réussit et que la page se compile. Un agent peut enchaîner la boucle d'édition, de régénération, d'exécution et d'inspection des erreurs, mais le contributeur relit à la fois le diff final et les preuves issues des vérifications.

<!--en:e2dcd934-->
* **Les tâches fastidieuses sont mécaniques.** Maintenir la cohérence des implémentations entre frameworks, vérifier que chaque `:numref:` pointe vers une cible valide et régénérer les figures sont des opérations multi-fichiers qu'un agent peut exécuter et qu'un humain peut relire.

<!--en:20b47049-->
Une consigne utile précise la modification attendue et la manière de la vérifier, par exemple : « le graphique de lignes de niveau de la section sur le momentum étiquette mal ses axes ; corrigez la source et réexécutez les notebooks concernés. » Surveillez deux modes de défaillance lors de la relecture. Un agent peut modifier un fichier généré, comme le font les débutants, si la documentation du projet ne l'interdit pas explicitement (la nôtre le fait). De plus, un agent chargé de faire passer un test en échec peut affaiblir le test ou le code au lieu d'en corriger la cause : un notebook qui s'exécute à nouveau n'enseigne plus nécessairement la bonne notion.

<!--en:c46fde9e-->
## Soumettre des modifications

<!--en:c529b02d-->
Les contributions vont de la correction d'une ligne à l'ajout de nouveau code, et l'ampleur des vérifications grandit avec celle du changement. Une correction d'une ligne ne nécessite même pas de copie locale : ouvrez le fichier source sur GitHub et cliquez sur le bouton d'édition (icône de crayon). GitHub propose de bifurquer le dépôt puis, une fois la modification effectuée, vous guide du commit jusqu'à la demande de fusion, entièrement dans le navigateur.

<!--en:9c99139a-->
Pour des modifications de code ou de contenu, clonez le dépôt, créez une branche et éditez le fichier source `.md`. Vérifiez le fichier modifié avec `tools/lint_source.py`, qui détecte les balises d'onglets et de diapositives non équilibrées, les identifiants de cellules dupliqués et les étiquettes d'équations qui ne se rattacheraient pas correctement ; avec l'option `--corpus`, il vérifie également que chaque référence croisée pointe vers une étiquette existante. Réexécutez ensuite chaque notebook touché par la modification, copiez ses sorties dans le répertoire versionné et compilez le site :

<!--en:da142d4a-->
Si vous modifiez du code portant `#@save`, reconstruisez la bibliothèque avec `make lib` avant d'exécuter le moindre notebook. Les notebooks des autres sections qui utilisent le symbole modifié deviennent alors eux aussi périmés, et `make audit-outputs` en dresse la liste. Un ordinateur portable dépourvu de GPU ne peut pas réexécuter les notebooks nécessitant un GPU ; `make html` émet un avertissement pour ces notebooks au lieu de s'interrompre, et la demande de fusion doit mentionner ceux qui doivent encore être exécutés sur GPU. Tout nouveau texte suit `docs/writing-guide.md` et tout nouveau code suit `docs/code-guide.md`.

<!--en:b2c56cd5-->
Si vous préférez éditer des notebooks plutôt que du Markdown brut, l'extension Visual Studio Code située dans `.vscode-extension/` (son fichier README explique comment la compiler et l'installer) ouvre le notebook généré de la section courante avec le bon noyau présélectionné, bascule entre ses vues par framework, prévisualise en direct les diapositives, et réexécute puis capture un notebook en une seule commande. Elle répercute directement dans la source Markdown les modifications effectuées dans le notebook, de sorte qu'un fichier généré ne devient jamais l'objet réel de votre édition. La commande `make kernels` enregistre les noyaux Jupyter utilisés par l'extension.

<!--en:41d3348a-->
Quelle que soit la voie choisie, une modification est prête lorsqu'elle s'exécute proprement à partir d'un état vierge dans chaque framework concerné, et que le changement porte bien sur la source et jamais sur un fichier généré.

<!--en:30ac03ff-->
## Résumé

<!--en:8828a6c8-->
Une source Markdown unique par section génère le site web, les PDF, les notebooks propres à chaque framework, les diapositives et le paquet `d2l`, tandis que les sorties exécutées sont conservées séparément sous gestion de versions et que les fichiers générés ne sont jamais édités à la main. Conserver le texte et le code en Markdown brut produit des diffs Git propres ligne par ligne, ce qui permet de relire et de maintenir aisément un ouvrage comptant plus de 600 notebooks. Chaque contribution suit la même boucle : bifurquer le dépôt, créer une branche ciblée, éditer la source `.md`, vérifier par analyse statique, réexécution des notebooks touchés, capture des sorties et rendu du site, puis ouvrir une demande de fusion concise. Comme les règles de construction sont documentées et que la vérification est exécutable, les agents de programmation peuvent automatiser une grande part du travail mécanique multi-frameworks tandis que les contributeurs humains relisent et assument la responsabilité des changements produits.

<!--en:2294243a-->
## Exercices

<!--en:aef59e43-->
1. **Onglets de frameworks.** Un fichier source contient exactement cinq blocs de code, dans cet ordre : (1) un bloc marqué `%%tab pytorch` qui exécute `import torch` et `x = torch.arange(6.0)` ; (2) un bloc marqué `%%tab jax` qui exécute `import jax.numpy as jnp` et `x = jnp.arange(6.0)` ; (3) un bloc sans balise `y = x * 2` ; (4) un bloc marqué `%%tab pytorch` qui exécute `x[0] = 10.0` ; (5) un bloc sans balise `print(y.sum(), x.sum())`.
    1. Quels notebooks la construction génère-t-elle à partir de ce fichier, quels blocs chacun contient-il et qu'affiche chacun d'eux ?
    1. Un contributeur supprime la balise du bloc (4) afin que chaque framework l'exécute. Quel notebook échoue désormais, et avec quelle erreur ? Remplacez le bloc (4) par des blocs balisés afin que les deux notebooks affichent les mêmes valeurs.
    1. Vous modifiez le bloc (3) dans le notebook PyTorch généré, et l'extension Visual Studio Code répercute cette modification dans le fichier source. Quels notebooks ce changement modifie-t-il, et lesquels devez-vous exécuter avant de le soumettre ?
   :exlabel:`ex_developers-guide-framework-tabs`

<!--en:80709989-->
1. **Sorties périmées.** Le magasin versionné conserve les sorties d'un notebook dans `outputs/<fw>/<chapter>/<stem>.json`, indexées sous l'identifiant de la cellule qui les a produites. Avec chaque sortie, il enregistre une empreinte : un hachage du code de cette cellule et de toutes les cellules de code antérieures du notebook, après suppression des espaces de fin de ligne. Pour l'ensemble du notebook, il enregistre également la version installée du framework sans son étiquette de compilation locale (`torch==2.11.0`, et non `torch==2.11.0+cu128`) ainsi qu'un hachage des blocs de bibliothèque de chaque symbole `d2l.X` mentionné par le code de la section, accompagné des blocs que ces symboles utilisent à leur tour. Une sortie est périmée dès que l'une de ces valeurs ne correspond plus à la source et à l'environnement courants. L'audit `tools/audit_outputs.py`, que `make html` lance avant de compiler le site, signale une image périmée par un avertissement et interrompt la construction en cas de sortie textuelle périmée, sauf si le notebook exige plus de GPU que l'hôte n'en possède.
    1. Une section comporte dix cellules de code et chacune de ses variantes de framework appelle `d2l.Trainer`. Quelles sorties, dans quels frameworks, deviennent périmées après chacune des modifications suivantes : (i) correction d'une coquille dans un paragraphe ; (ii) correction d'une coquille dans un commentaire de la troisième cellule de code, dépourvue de balise d'onglet ; (iii) suppression des espaces de fin sur chaque ligne ; (iv) permutation des cinquième et sixième cellules de code ; (v) modification de la docstring d'une méthode de `Trainer` dans une cellule `#@save` non balisée d'une autre section ; (vi) mise à niveau de PyTorch de 2.11.0 vers 2.12.0 ; (vii) installation de PyTorch 2.11.0 dans sa version CPU pour macOS au lieu de sa version CUDA pour Linux ?
    1. Lesquels des marquages de péremption de (a) signalent des sorties qui n'ont pas pu changer ? Quel changement réel d'une sortie le cas (vii) laisse-t-il passer ? Pourquoi ces règles tolèrent-elles ces deux types d'erreurs ?
    1. Pourquoi le système de construction ne déclare-t-il pas une sortie périmée lorsqu'une nouvelle exécution affiche un résultat différent de la sortie enregistrée ?
   :exlabel:`ex_developers-guide-stale-outputs`

<!--en:24a21b14-->
1. [code] **Définitions multiples.** La commande `make lib` collecte les blocs `#@save` de toutes les sections dans l'ordre du livre. Lorsque plusieurs blocs définissent la même fonction ou méthode, la bibliothèque n'en retient qu'une seule. La méthode `Trainer.prepare_batch` est définie dans la cellule non balisée `#linear-regression-scratch-training-1` de la :numref:`sec_oo-design`, exécutée par tous les frameworks, puis redéfinie avec prise en charge des accélérateurs dans les variantes par framework de la cellule `#gpus-devices-memory-the-trainer-now-with-devices-1` de la :numref:`sec_use_gpu`.
    1. Ajoutez une ligne de commentaire au corps de la définition non balisée et à celui de la variante PyTorch prenant en charge l'accélérateur, exécutez `make lib`, puis recherchez ces deux commentaires dans `d2l/torch.py`. Quel commentaire y figure, et quelle règle cela met-il en évidence ?
    1. Quelle définition contient `d2l.Trainer.prepare_batch` au démarrage du notebook PyTorch de la :numref:`sec_oo-design`, et laquelle contient-il après l'exécution de sa cellule `#linear-regression-scratch-training-1` ?
    1. Pourquoi la construction conserve-t-elle la dernière définition plutôt que la première ?
    1. Un contributeur modifie la version PyTorch de `prepare_batch` gérant l'accélérateur afin qu'elle convertisse également chaque lot en flottants 16 bits. Les notebooks PyTorch de quelles sections peuvent alors afficher des résultats différents : celles situées avant la :numref:`sec_use_gpu` dans l'ordre du livre, celles situées après, ou les deux ?
   :exlabel:`ex_developers-guide-duplicate-definitions`

<!--en:08633609-->
1. [extended] **Péremption par flot de données.** ●● L'empreinte de l'exercice :exref:`ex_developers-guide-stale-outputs` marque comme périmées toutes les cellules à partir de la première cellule modifiée. Une règle de flot de données ne marque que les cellules qui lisent, directement ou par l'intermédiaire d'autres cellules, un nom lié par la cellule modifiée. Le détecteur de l'exercice :exref:`ex_interactive-development-use-before-define` de la :numref:`sec_interactive_development` extrait déjà les noms que chaque cellule lie et lit.
    1. Générez les notebooks PyTorch avec `make notebooks-pytorch` et extrayez, pour chaque cellule de code, les noms qu'elle lie et qu'elle lit. Pour toute modification d'une cellule unique, déterminez les cellules marquées comme périmées par la règle de flot de données ainsi que les cellules devant être exécutées pour les recalculer, ce qui inclut toute cellule antérieure dont dépend une cellule périmée. Indiquez par chapitre la fraction moyenne de cellules marquées comme périmées et la fraction moyenne devant s'exécuter, selon chacune des deux règles.
    1. Trouvez dans le livre des cellules par lesquelles une modification change des sorties ultérieures sans lier aucun nom lu par ces cellules suivantes, par exemple via l'état d'un générateur de nombres aléatoires. Quels autres canaux de ce type les notebooks du livre empruntent-ils ?
    1. :citet:`Macke.Gong.Lee.ea.2021` enregistrent de telles dépendances pendant l'exécution du notebook plutôt qu'en les lisant dans le code source. Lesquels des canaux de (b) un traceur à l'exécution peut-il observer, et lesquels lui demeurent invisibles ?
    1. Remplaceriez-vous la règle de préfixe du système de construction par votre règle ? Appuyez votre réponse sur les gains de (a) et les défaillances de (b).
   :exlabel:`ex_developers-guide-dataflow-staleness`

<!--en:86ef2f57-->
1. [code] **Bissection bruitée.** ●● `git bisect` identifie par recherche dichotomique le commit ayant introduit un défaut : il extrait un commit situé à mi-chemin entre un commit réputé bon et un commit réputé défectueux, et un test sur ce commit divise l'intervalle par deux. Un test qui entraîne un modèle est bruité. Supposons que la vérification d'un notebook « exactitude de validation d'au moins 0,9 » réussisse avec probabilité $p = 0.9$ sur tout commit antérieur au premier commit défectueux $k$ et avec probabilité $q = 0.3$ sur $k$ et tout commit ultérieur, indépendamment d'une exécution à l'autre. Le commit 0 est connu comme bon, le commit 64 est connu comme défectueux, et $k$ suit une loi uniforme sur $\{1, \ldots, 64\}$.
    1. Avec une seule exécution par test, quelle est la probabilité que `git bisect` désigne $k$ ?
    1. Répétez chaque test $m$ fois et déclarez le commit bon lorsque le nombre de succès atteint un seuil. Déterminez le plus petit $m$, avec son seuil associé, pour lequel la probabilité de désigner un mauvais commit est d'au plus 5 %. Combien d'exécutions la recherche demande-t-elle ?
    1. L'algorithme de bissection probabiliste maintient une distribution a posteriori sur l'emplacement du défaut, teste à sa médiane et met à jour cette distribution par la règle de Bayes après chaque exécution :cite:`Frazier.Henderson.Waeber.2019`. Simulez-le avec une distribution a posteriori sur $k$ et les vraisemblances données par $p$ et $q$, jusqu'à ce que la masse a posteriori atteigne 0,95 sur un seul commit. Pourquoi tester à la médiane peut-il cesser de progresser sur un ensemble discret de commits ? Modifiez le choix du commit testé pour corriger ce blocage, puis comparez le nombre moyen d'exécutions et le taux d'erreur avec (b).
    1. Modélisez une exécution comme un canal allant de $\{\text{good}, \text{bad}\}$ vers $\{\text{pass}, \text{fail}\}$ et calculez sa capacité $C = \max_{p(x)} I(X; Y)$, c'est-à-dire la plus grande information mutuelle entre l'entrée et la sortie sur toutes les distributions d'entrée (:numref:`sec_mdl-mutual-information`). Chaque exécution révèle au plus $C$ bits sur $k$, même lorsque les tests sont choisis de façon adaptative. L'inégalité de Fano affirme qu'un estimateur $\hat k$ calculé à partir des exécutions, de probabilité d'erreur $P_e = P(\hat k \neq k)$, vérifie $H_b(P_e) + P_e \log_2 63 \geq H(k \mid \text{runs})$, où $H_b$ désigne l'entropie binaire. Déduisez-en une borne inférieure sur le nombre moyen d'exécutions de toute stratégie désignant $k$ avec probabilité d'au moins 0,95. À quelle proximité la méthode de (c) s'en approche-t-elle ?
   :exlabel:`ex_developers-guide-noisy-bisection`

<!--en:67664e51-->
[Discussions](https://d2l.discourse.group/t/36848)

<!--en:2c42fbb5-->
Guide de contribution : construction Markdown à source unique, onglets multi-frameworks et flux Git<br>**source unique de vérité en Markdown · onglets multi-frameworks · génération de bibliothèque #@save · empreintes des sorties · lint et audit · flux Git de PR**

<!--en:37930bc9-->
::: {.slide title="Pourquoi D2L utilise Markdown comme source unique de vérité"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:b25ba9e7-->
- **Pourquoi les fichiers `.ipynb` bruts échouent dans Git :** le JSON imbriqué mêle texte, code, images PNG en base64 et compteurs d'exécution ; corriger 1 mot et exécuter une cellule modifie plus de 500 lignes et provoque d'incessants conflits de fusion.

<!--en:6a5825f5-->
- **Source unique en Markdown (`chapter_*/*.md`) :** du Markdown pur et lisible produit des diffs Git d'une ligne (1 ligne modifiée), tandis que les sorties exécutées résident séparément dans `outputs/<fw>/*.json`.

<!--en:8dac19b8-->
::: {.slide title="Un fichier source, cinq artefacts générés"}

<!--en:a0f7545a-->
[Le pipeline de construction]{.kicker}

<!--en:9b35ef98-->
- **Règle d'or :** modifier **uniquement** `chapter_*/*.md` (jamais `_notebooks/`, `*.qmd`, `_slides/` ni `d2l/*.py`).

<!--en:2619982e-->
- **Génération déterministe :** la construction injecte `outputs/<fw>/*.json` et produit automatiquement le site HTML, les PDF, les notebooks `.ipynb` par framework, les présentations Reveal.js et le paquet `d2l`.

<!--en:d760e7a8-->
::: {.slide title="Onglets multi-frameworks et génération des notebooks"}

<!--en:90e563c5-->
[Parité entre frameworks]{.kicker}

<!--en:7de9ba80-->
- **Cellules balisées (`%%tab <fw>`) face aux cellules non balisées :** les cellules balisées ne vont que vers le(s) framework(s) nommé(s) ; les cellules Python **non balisées** sont partagées et s'exécutent dans **chaque** notebook généré à partir de ce fichier.

<!--en:a9c32fdd-->
- **Discipline sur les cellules partagées :** modifier une cellule non balisée impose de réexécuter et de capturer les sorties pour tous les frameworks présents dans le fichier (`pytorch` et `jax` dans les chapitres Sujets avancés).

<!--en:de0b50db-->
::: {.slide title="Identifiants permanents de cellules et pipeline #@save"}

<!--en:84b00c37-->
[Identité et réutilisation du code]{.kicker}

<!--en:ff9ba578-->
- **Identifiants permanents de cellules (`#sec-slug-k`) :** attribués par `tools/add_cell_ids.py`, ils indexent les sorties versionnées dans `outputs/<fw>/` et les références des diapositives (`@cell-id`) malgré les retouches de texte.

<!--en:b2c2d310-->
- **Extracteur de bibliothèque `#@save` (`make lib`) :** parcourt les chapitres dans l'ordre du livre vers `d2l/*.py` selon la règle où **la dernière définition l'emporte** (p. ex. le `Trainer` GPU de §{sec_use_gpu} remplace dans `d2l` le `Trainer` CPU de §{sec_oo-design}, tandis que §{sec_oo-design} exécute sa propre définition locale).

<!--en:7dc0a9c6-->
::: {.slide title="Organisation du dépôt et initialisation d'un clone vierge"}

<!--en:ab28e5ea-->
[Environnement de développement]{.kicker}

<!--en:69c6ace7-->
- **Exécution unique de `./bootstrap.sh` :** récupère les figures Git LFS et crée `.venv-build` contenant Quarto et les outils Python de construction.

<!--en:ce36afce-->
- **Construction HTML locale sans GPU (`gmake html`) :** assemble les sorties versionnées de `outputs/<fw>/*.json` dans les fichiers `.qmd` et génère le site interactif et les diapositives en quelques secondes sur n'importe quel portable (nécessite GNU Make $\ge 4.3$).

<!--en:ff5103fb-->
::: {.slide title="Comment l'empreinte des sorties détecte les notebooks périmés" only="pytorch"}

<!--en:e609ded9-->
[Audit de reproductibilité]{.kicker}

<!--en:5fccbc95-->
- **Trois hachages par fichier JSON de sorties :** (1) **hachage du préfixe de code** par cellule (cellules $1\dots k$, espaces de fin supprimés), (2) **version publique du framework** (étiquette de compilation locale retirée) et (3) **hachage transitif des symboles `d2l.X`**.

<!--en:b82b7da8-->
- **Invalidation ciblée :** les retouches de prose produisent 0 cellule périmée ; éditer la cellule $k$ marque les cellules $k\dots n$ comme périmées ; éditer un utilitaire `#@save` ne marque que les notebooks en aval qui l'appellent.

<!--en:572a0fca-->
::: {.slide title="Comment l'empreinte des sorties détecte les notebooks périmés" only="jax"}

<!--en:e609ded9-2-->
[Audit de reproductibilité]{.kicker}

<!--en:5fccbc95-2-->
- **Trois hachages par fichier JSON de sorties :** (1) **hachage du préfixe de code** par cellule (cellules $1\dots k$, espaces de fin supprimés), (2) **version publique du framework** (étiquette de compilation locale retirée) et (3) **hachage transitif des symboles `d2l.X`**.

<!--en:b82b7da8-2-->
- **Invalidation ciblée :** les retouches de prose produisent 0 cellule périmée ; éditer la cellule $k$ marque les cellules $k\dots n$ comme périmées ; éditer un utilitaire `#@save` ne marque que les notebooks en aval qui l'appellent.

<!--en:462fdc4a-->
::: {.slide title="Comment l'empreinte des sorties détecte les notebooks périmés" only="tensorflow"}

<!--en:e609ded9-3-->
[Audit de reproductibilité]{.kicker}

<!--en:5fccbc95-3-->
- **Trois hachages par fichier JSON de sorties :** (1) **hachage du préfixe de code** par cellule (cellules $1\dots k$, espaces de fin supprimés), (2) **version publique du framework** (étiquette de compilation locale retirée) et (3) **hachage transitif des symboles `d2l.X`**.

<!--en:b82b7da8-3-->
- **Invalidation ciblée :** les retouches de prose produisent 0 cellule périmée ; éditer la cellule $k$ marque les cellules $k\dots n$ comme périmées ; éditer un utilitaire `#@save` ne marque que les notebooks en aval qui l'appellent.

<!--en:4e85d6ce-->
::: {.slide title="Comment l'empreinte des sorties détecte les notebooks périmés" only="mxnet"}

<!--en:e609ded9-4-->
[Audit de reproductibilité]{.kicker}

<!--en:5fccbc95-4-->
- **Trois hachages par fichier JSON de sorties :** (1) **hachage du préfixe de code** par cellule (cellules $1\dots k$, espaces de fin supprimés), (2) **version publique du framework** (étiquette de compilation locale retirée) et (3) **hachage transitif des symboles `d2l.X`**.

<!--en:b82b7da8-4-->
- **Invalidation ciblée :** les retouches de prose produisent 0 cellule périmée ; éditer la cellule $k$ marque les cellules $k\dots n$ comme périmées ; éditer un utilitaire `#@save` ne marque que les notebooks en aval qui l'appellent.

<!--en:afa5544a-->
::: {.slide title="Pourquoi l'invalidation par préfixe surpasse l'analyse statique de flot"}

<!--en:7fc29b45-->
[Canaux cachés d'effets de bord]{.kicker}

<!--en:7d60cd89-->
- **Pourquoi le flot statique de variables sur l'AST n'est pas sûr :** ajouter un tirage aléatoire dans la cellule 3 décale le flux PRNG pour la cellule 8 sans partager aucun nom de variable, et les mutations sur place de poids ou de configuration altèrent invisiblement les cellules suivantes.

<!--en:78e3b674-->
- **Règle du préfixe et barrière `audit_outputs.py` :** comme un noyau vierge doit de toute façon rejouer les cellules $1\dots k-1$, invalider $k\dots n$ garantit une sûreté de 100 % (erreur bloquante sur le texte périmé ; avertissement sur les images périmées).

<!--en:31153204-->
::: {.slide title="Le flux de contribution Git : bifurquer, créer une branche, éditer, ouvrir une PR"}

<!--en:78114f58-->
[Proposer une modification]{.kicker}

<!--en:22fc54cd-->
- **Bifurcation et branche dédiée :** utiliser l'icône de crayon sur GitHub pour les corrections de texte d'une ligne (1 ligne), ou cloner la bifurcation et créer une branche par changement logique (`git switch -c fix-topic`).

<!--en:25f5b2dd-->
- **Vérifier le diff et ouvrir la PR :** éditer `chapter_*/*.md`, inspecter `git diff` pour confirmer qu'aucun fichier généré n'a été modifié à la main, pousser sur la bifurcation et lancer `gh pr create`.

<!--en:10519f6c-->
::: {.slide title="Vérifier, exécuter, capturer et compiler"}

<!--en:09d04c40-->
[Boucle de vérification]{.kicker}

<!--en:aa3d4c70-->
- **1. Analyse statique et bibliothèque (`< 100 ms`) :** exécuter `python3 tools/lint_source.py --corpus <file>.md` et `gmake lib` (si un bloc `#@save` a changé).

<!--en:9c5dc9bd-->
- **2. Exécuter, capturer et auditer :** lancer `gmake -B _notebooks/<fw>/<ch>/<f>.executed` et `gmake capture-outputs FILES=<ch>/<f>.md` pour chaque onglet de framework, puis vérifier avec `gmake audit-outputs && gmake html`.

<!--en:ccaaff58-->
::: {.slide title="Édition interactive avec l'extension Visual Studio Code de D2L"}

<!--en:efe553ed-->
[Intégration à l'éditeur]{.kicker}

<!--en:4b89f284-->
Pour privilégier l'exécution interactive des cellules plutôt que l'édition de blocs Markdown bruts, le dépôt inclut une extension Visual Studio Code dédiée dans `.vscode-extension/` :

<!--en:c20e66a4-->
- **Synchronisation bidirectionnelle avec la source :**
  - Ouvre le notebook `.ipynb` généré de la section `.md` active avec le noyau du framework correspondant présélectionné (`make kernels`).
  - Les modifications apportées au code ou au texte dans la vue notebook sont **répercutées directement dans le fichier source `chapter_*/*.md`**, de sorte qu'un fichier `.ipynb` généré ne retient jamais de modification orpheline.

<!--en:3f77e5d9-->
- **Flux intégré multi-frameworks et diapositives :**
  - Basculer en direct entre les vues PyTorch, JAX, TensorFlow et MXNet.
  - Prévisualiser côte à côte la présentation Reveal.js de la section.
  - Déclencher en une commande l'exécution complète de haut en bas du notebook et la capture des sorties dans `outputs/<fw>/`.

<!--en:f7c0bef5-->
::: {.slide title="Collaborer efficacement avec des agents de programmation"}

<!--en:7403071f-->
[Ingénierie assistée par IA]{.kicker}

<!--en:4b4529c1-->
Trois propriétés architecturales de `d2l-neu` rendent les agents de programmation particulièrement efficaces sur des tâches d'ingénierie multi-fichiers bien bornées :

<!--en:a2dc8e08-->
- **1. Contrats explicites de construction et de style :** `CLAUDE.md`, `docs/build-system.md`, `docs/writing-guide.md`, `docs/code-guide.md` et `docs/slide-guide.md` documentent chaque règle sous forme lisible par machine.

<!--en:19cc07c1-->
- **2. Oracle de vérification exécutable :** un agent peut lancer `lint_source.py`, exécuter chaque notebook par framework, appeler `audit_outputs.py` et inspecter les traces d'erreur en autonomie.

<!--en:1858777e-->
- **3. Propagation mécanique entre frameworks :** synchroniser une modification entre les onglets PyTorch et JAX ou régénérer les figures SVG via `tools/gen_*_figures.py` s'automatise rapidement et se relit aisément dans `git diff`.

<!--en:c2827b2c-->
- **Deux modes de défaillance des agents que tout relecteur humain doit prévenir :**
  1. **Édition de fichiers générés :** vérifier que `git status` n'affiche de changements que dans `chapter_*/*.md` (ainsi que dans `outputs/` capturé), jamais de correctifs improvisés dans `_notebooks/` ou `d2l/*.py`.
  2. **Contournement des tests (affaiblissement des vérifications) :** face à l'échec d'un test ou d'un notebook, un agent peut relâcher un seuil, masquer une exception ou simplifier l'exemple pédagogique au lieu de corriger la cause première ; toujours relire le diff sur le fond pédagogique.

<!--en:4f61215a-->
::: {.slide title="Déboguer des régressions sur des entraînements bruités"}

<!--en:9b43603d-->
[Bissection par la théorie de l'information]{.kicker}

<!--en:f8ff4a08-->
- **Pourquoi `git bisect` à 1 seul essai échoue :** sur $64 = 2^6$ commits, un test bruité (succès $p = 0.90$ sur un bon commit, $q = 0.30$ sur un mauvais) n'oriente correctement les 6 étapes dichotomiques qu'environ $\sim 26\%$ du temps.

<!--en:04d9d062-->
- **Bissection bayésienne et borne de Fano :** mettre à jour une loi a posteriori $P(K = k \mid \text{runs})$ après chaque test localise le commit fautif avec au moins $\ge 95\%$ de confiance en $\sim 22\text{--}25$ essais, près de la limite de capacité de Shannon $C$.

<!--en:492c98d5-->
::: {.slide title="Vérification des acquis : onglets, péremption et ordre de la bibliothèque"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:d2ba5df3-->
Tester la maîtrise du système de construction de D2L sur ces trois questions :

<!--en:73f55b09-->
1. Un fichier source `.md` comporte 5 cellules : (1) `%%tab pytorch` définissant `x`, (2) `%%tab jax` définissant `x`, (3) une cellule sans balise `y = x * 2`, (4) `%%tab pytorch` modifiant `x` et (5) une cellule sans balise `print(y.sum())`. Après modification de la cellule (3), quels notebooks changent et doivent être réexécutés ?

<!--en:a1b5094f-->
2. L'environnement local PyTorch passe de `torch==2.11.0+cu124` sous Linux à `torch==2.11.0` CPU sous macOS. L'outil `tools/audit_outputs.py` marque-t-il les sorties PyTorch versionnées comme périmées ? Qu'en est-il lors d'une mise à niveau vers `torch==2.12.0` ?

<!--en:7316657d-->
3. `Trainer.prepare_batch` est défini avec `#@save` dans §{sec_oo-design} (CPU uniquement) puis redéfini avec `#@save` dans §{sec_use_gpu} (transfert des lots sur GPU). Quelle version figure dans `d2l/torch.py`, et quelle version s'exécute à la fin du notebook de §{sec_oo-design} ?

<!--en:20cb6c50-->
::: {.slide title="Vérification des acquis : onglets, péremption et ordre de la bibliothèque (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:5d0eeb70-->
1. **À la fois les notebooks PyTorch et JAX.** Comme la cellule (3) est dépourvue de balise, elle appartient à chaque framework généré par le fichier (`pytorch` et `jax`), et sa modification invalide l'empreinte de préfixe des cellules (3), (4) et (5) dans le notebook PyTorch ainsi que des cellules (3) et (5) dans le notebook JAX.

<!--en:42bfdb4a-->
2. Passer de `2.11.0+cu124` $\to$ `2.11.0` CPU **ne marque pas les sorties comme périmées** car l'empreinte retire les étiquettes de compilation locales (`+cu124`) afin qu'un portable sans GPU puisse compiler le site sans fausse alerte. La mise à niveau vers **`2.12.0` marque toutes les sorties PyTorch comme périmées**.

<!--en:f0e1bd0b-->
3. `d2l/torch.py` contient la **définition compatible GPU de §{sec_use_gpu}** (la dernière définition dans l'ordre du livre l'emporte). Au démarrage de §{sec_oo-design}, `d2l.Trainer.prepare_batch` détient la version de §{sec_use_gpu} jusqu'à ce que la propre cellule `@d2l.add_to_class` de §{sec_oo-design} s'exécute et l'écrase en mémoire par la version CPU pour le reste de §{sec_oo-design}.

<!--en:8855a2f2-->
::: {.slide title="Résumé : contribuer à Dive into Deep Learning"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:4555b508-->
| Mécanisme de construction | Principe de conception | Action côté contribution |

<!--en:2094fec8-->
| **Source unique (`chapter_*/*.md`)** | Génère `.qmd`, `.ipynb`, `_slides/` et `d2l/*.py` | Éditer uniquement la source `.md` (ou via l'extension de synchronisation Visual Studio Code) ; ne jamais modifier à la main les fichiers générés |

<!--en:b2f16e50-->
| **Onglets multi-frameworks** | `%%tab <fw>` cible un framework ; les cellules sans balise tournent partout | Lors de l'édition d'une cellule partagée, réexécuter et capturer les sorties pour *chaque* onglet de framework du fichier |

<!--en:a026d2e7-->
| **Extraction de bibliothèque `#@save`** | `make lib` collecte les blocs `#@save` dans l'ordre du livre (le dernier gagne) | Exécuter `make lib` avant de relancer les notebooks dès qu'un bloc `#@save` est modifié |

<!--en:586d2d43-->
| **Empreinte de sortie par préfixe** | Hache le préfixe de cellules, la version `major.minor.patch` et la clôture `d2l.X` | Exécuter `make capture-outputs` et vérifier que `make audit-outputs` ne signale aucune cellule texte périmée |

<!--en:50a4fc51-->
| **Analyseur source (`lint_source.py`)** | Contrôle rapide ($<100\text{ ms}$) de l'équilibre des divs/onglets, ID et références | Exécuter `python3 tools/lint_source.py --corpus <file>.md` avant chaque commit |

<!--en:39699c07-->
| **Relecture Git et agents** | Petites PR d'une branche par changement avec vérification exécutable | Inspecter `git diff` pour s'assurer que l'agent a modifié les sources et non des fichiers générés ou des tests affaiblis |
