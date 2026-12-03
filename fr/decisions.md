# Decisions log: Français (fr)

Binding like a verified glossary entry (TRANSLATING.md §7). The lexicon below has one line per English term and sense, `- english / variant (sense) → term — note`; a work file shows only the lines whose English occurs in its unit. `l10n apply` appends a section per unit after the lexicon; each chapter's editorial pass folds them in with `bin/l10n fold fr <lines>` (DESIGN.md §5).

## Lexicon

<!-- l10n:lexicon -->
- accuracy / precision / recall → l'exactitude / la précision / le rappel
- array → le tableau
- banded matrix → la matrice bande
- batch / minibatch → le lot / le mini-lot
- bias (layer parameter or statistical) → le biais; unbiased → sans biais
- built-in → intégré (couche intégrée)
- code (program text) → le code
- deep learning → l'apprentissage profond
- dense layer (fully connected) → la couche dense; la couche entièrement connectée
- derive (a formula) → établir, obtenir, déduire — dériver = differentiate
- dropout / pooling / momentum / softmax → le dropout / le pooling / le momentum / le softmax
- edge (in an image) → le contour — image border = le bord; graph edge = l'arête
- edge map → la carte de contours
- embedding → le plongement (les plongements)
- entry / element (of a matrix, vector, or tensor) → l'élément; elementwise → élément par élément
- expectation / mean → l'espérance / la moyenne
- feature / feature map → la caractéristique / la carte de caractéristiques
- fine-tuning → le réglage fin; verb → affiner
- flatten → aplatir
- framework → le framework (les frameworks)
- image (2D pixel array) → l'image
- input / output → l'entrée / la sortie
- kernel (convolution, kernel methods, null space, GPU) → le noyau (les noyaux)
- locality → la localité
- machine learning → l'apprentissage automatique
- notebook (Jupyter) → le notebook (les notebooks)
- ODE / SDE → l'équation différentielle ordinaire (EDO) / stochastique (EDS)
- on-policy / off-policy → on-policy (sous la politique courante) / hors politique
- optimizer → l'optimiseur (la SGD, l'optimiseur Adam)
- overfitting / underfitting → le surapprentissage / le sous-apprentissage
- padding / stride → le remplissage / le pas
- parameter / hyperparameter → le paramètre / l'hyperparamètre
- patch (image region) → le patch (les patchs)
- post-training → le post-entraînement
- pretraining → le préentraînement; verb → préentraîner
- reshape → redimensionner
- sparse (matrix/array) vs. sparsity (model/solution) → creux, creuse (matrice creuse) vs. la parcimonie
- stack (layers or data structure) → la pile; empiler
- standard normal distribution → la loi normale centrée réduite
- token / tokenization → le jeton / la segmentation en jetons (verb: segmenter en jetons)
- transformer (architecture common noun) → le transformeur
- vertical → vertical
- window → la fenêtre (fenêtre glissante, fenêtre de contexte)
<!-- l10n:lexicon-end -->
