# Dive into Deep Learning (2nd Edition) — French Master Glossary (`fr`)

Source-traceable English → French (`fr`) terminology reference and 2026-12-02 academic verification log for `d2l-neu` in `d2l-localization`.

## Summary of the 2026-12-02 Overhaul

- **Total concepts**: `1216` (`0` unresolved — all 25 previously `unresolved` concepts resolved).
- **Status breakdown**: `183` `verified_external`, `1` `verified_d2l`, `22` `invariant`, `1010` `proposed`, `0` `unresolved`.
- **Entries updated or newly verified in this sweep**: `112` entries aligned with `fr/style.md` (§1–§13), `fr/decisions.md` (`43` seeded core entries), `fr/strings.yml`, and French university textbooks and lecture notes from [Mines Paris – PSL / Inria (Azencott, 2022)](http://cazencott.info/dotclear/public/lectures/IntroML_Azencott_2022.pdf), [CNAM RCP209 Réseaux convolutifs](https://cedric.cnam.fr/vertigo/cours/ml2/sessions/session10-reseaux-convolutifs/course.html) & [Optimisation](https://cedric.cnam.fr/vertigo/Cours/ml2/sessions/session09-optimisation/course.html), [Sorbonne Université LPSM Statistique mathématique (Guyader)](https://perso.lpsm.paris/~aguyader/files/teaching/StatMath.pdf), [Collège de France (Mallat)](https://www.college-de-france.fr/fr/agenda/cours/apprentissage-face-la-malediction-de-la-grande-dimension/descente-de-gradient-et-reseaux-de-neurones), [École Polytechnique CSC_51054_EP](https://synapses.polytechnique.fr/catalogue/2026-2027/ue/565/CSC-51054-EP-apprentissage-profond), [DataFranca Lexique IA](https://datafranca.org/wiki/Normalisation_par_lots), and [Sorbonne Paris Nord Algèbre linéaire (Cuvelier)](https://www.math.univ-paris13.fr/~cuvelier/docs/Enseignements/MACS1/AnaNumI/25-26/rappels_Algebre_Lineaire_2x1.pdf).

## 1. Core Disambiguations & 2026-12-02 Unifications

| English Term | Preferred (`fr`) | Disambiguated / Rejected Forms | Rationale & Attestation |
| :--- | :--- | :--- | :--- |
| `machine learning` / `deep learning` | **apprentissage automatique** / **apprentissage profond** | ✗ apprentissage machine, ✗ deep learning (in prose) | France academic standard ([Mines Paris – PSL](http://cazencott.info/dotclear/public/lectures/IntroML_Azencott_2022.pdf), [Collège de France](https://www.college-de-france.fr/fr/agenda/cours/apprentissage-face-la-malediction-de-la-grande-dimension/descente-de-gradient-et-reseaux-de-neurones)) |
| `token` / `embedding` / `fine-tuning` / `transformer` | **jeton** / **plongement** / **réglage fin** / **transformeur** | Settled loans kept for `dropout`, `pooling`, `prompt`, `momentum`, `softmax`, `patch` | Aligned with `fr/style.md` §3.1, [École Polytechnique](https://synapses.polytechnique.fr/catalogue/2026-2027/ue/565/CSC-51054-EP-apprentissage-profond), and [DataFranca](https://datafranca.org/wiki/Normalisation_par_lots) |
| `sparse` (matrix) vs. `sparsity` (model) | **creux, creuse** (`matrice creuse`) vs. **parcimonie** | ✗ motif de parcimonie (`structure creuse`) | Numerical linear algebra vs. statistical modeling (`fr/style.md` §8.1 & §12; [Sorbonne Paris Nord](https://www.math.univ-paris13.fr/~cuvelier/docs/Enseignements/MACS1/AnaNumI/25-26/rappels_Algebre_Lineaire_2x1.pdf)) |
| `edge` (image / border / graph) & `entry` | **contour** (`carte de contours`) / **bord** / **arête** & **élément** | ✗ bord for image edge, ✗ coefficient for matrix entry | Sense separation (`fr/style.md` §8.1; [CNAM RCP209](https://cedric.cnam.fr/vertigo/cours/ml2/sessions/session10-reseaux-convolutifs/course.html)) |
| `standard normal` & `consistent estimator` | **loi normale centrée réduite** & **estimateur convergent** | ✗ estimateur consistant (false friend) | Standard French mathematical statistics ([Sorbonne LPSM](https://perso.lpsm.paris/~aguyader/files/teaching/StatMath.pdf), `fr/style.md` §8.2 & §12) |

## 2. Complete Changelog of Resolved, Reconciled & Verified Entries

| Concept ID | English | Previous (`fr`) | Updated Preferred (`fr`) | Status Transition |
| :--- | :--- | :--- | :--- | :--- |
| `feature` | feature | caractéristique | **caractéristique** | `proposed → verified_external` |
| `label` | label | étiquette | **étiquette** | `proposed → verified_external` |
| `epoch` | epoch | époque | **époque** | `proposed → verified_external` |
| `dot-product` | dot product | produit scalaire | **produit scalaire** | `proposed → verified_external` |
| `eigenvalue` | eigenvalue | valeur propre | **valeur propre** | `proposed → verified_external` |
| `eigenvector` | eigenvector | vecteur propre | **vecteur propre** | `proposed → verified_external` |
| `singular-value-decomposition` | singular value decomposition | décomposition en valeurs singulières | **décomposition en valeurs singulières** | `proposed → verified_external` |
| `linear-algebra` | linear algebra | algèbre linéaire | **algèbre linéaire** | `proposed → verified_external` |
| `linear-transformation` | linear transformation | transformation linéaire | **transformation linéaire** | `proposed → verified_external` |
| `probability-distribution` | probability distribution | distribution de probabilité | **distribution de probabilité** | `proposed → verified_external` |
| `probability-density` | probability density | densité de probabilité | **densité de probabilité** | `proposed → verified_external` |
| `expectation` | expectation | espérance | **espérance** | `proposed → verified_external` |
| `variance` | variance | variance | **variance** | `proposed → verified_external` |
| `covariance` | covariance | covariance | **covariance** | `proposed → verified_external` |
| `normal-distribution` | normal distribution | loi normale | **loi normale** | `proposed → verified_external` |
| `bernoulli-distribution` | Bernoulli distribution | loi de Bernoulli | **loi de Bernoulli** | `proposed → verified_external` |
| `poisson-distribution` | Poisson distribution | loi de Poisson | **loi de Poisson** | `proposed → verified_external` |
| `bayes-theorem` | Bayes' theorem | théorème de Bayes | **théorème de Bayes** | `proposed → verified_external` |
| `likelihood` | likelihood | vraisemblance | **vraisemblance** | `proposed → verified_external` |
| `softmax` | softmax | softmax | **softmax** | `proposed → invariant` |
| `accuracy` | accuracy | exactitude | **exactitude** | `proposed → verified_external` |
| `precision` | precision | précision | **précision** | `proposed → verified_external` |
| `recall` | recall | rappel | **rappel** | `proposed → verified_external` |
| `multilayer-perceptron` | multilayer perceptron | perceptron multicouche | **perceptron multicouche** | `proposed → verified_external` |
| `overfitting` | overfitting | surapprentissage | **surapprentissage** | `proposed → verified_external` |
| `underfitting` | underfitting | sous-apprentissage | **sous-apprentissage** | `proposed → verified_external` |
| `convolution` | convolution | convolution | **convolution** | `proposed → verified_external` |
| `convolutional-neural-network` | convolutional neural network | réseau de neurones convolutif | **réseau de neurones convolutif** | `proposed → verified_external` |
| `stride` | stride | pas | **pas** | `proposed → verified_external` |
| `padding` | padding | remplissage | **remplissage** | `proposed → verified_external` |
| `pretraining` | pretraining | préentraînement | **préentraînement** | `proposed → verified_external` |
| `token` | token | jeton | **jeton** | `proposed → verified_external` |
| `transformer` | transformer | transformeur | **transformeur** | `proposed → verified_external` |
| `bert` | BERT | BERT | **BERT** | `proposed → invariant` |
| `autoencoder` | autoencoder | autoencodeur | **autoencodeur** | `proposed → verified_external` |
| `reinforcement-learning` | reinforcement learning | apprentissage par renforcement | **apprentissage par renforcement** | `proposed → verified_external` |
| `q-learning` | Q-learning | Q-learning | **Q-learning** | `verified_external → invariant` |
| `convex-function` | convex function | fonction convexe | **fonction convexe** | `proposed → verified_external` |
| `convex-optimization` | convex optimization | optimisation convexe | **optimisation convexe** | `proposed → verified_external` |
| `saddle-point` | saddle point | point selle | **point selle** | `proposed → verified_external` |
| `momentum` | momentum | momentum | **momentum** | `proposed → invariant` |
| `adam` | Adam | Adam | **Adam** | `proposed → invariant` |
| `adagrad` | AdaGrad | AdaGrad | **AdaGrad** | `proposed → invariant` |
| `rmsprop` | RMSProp | RMSProp | **RMSProp** | `proposed → invariant` |
| `word2vec` | word2vec | word2vec | **word2vec** | `proposed → invariant` |
| `bleu` | BLEU | BLEU | **BLEU** | `proposed → invariant` |
| `confidence-interval` | confidence interval | intervalle de confiance | **intervalle de confiance** | `proposed → verified_external` |
| `hypothesis-testing` | hypothesis testing | test d'hypothèse | **test d'hypothèse** | `proposed → verified_external` |
| `law-of-large-numbers` | law of large numbers | loi des grands nombres | **loi des grands nombres** | `proposed → verified_external` |
| `cumulative-distribution-function` | cumulative distribution function | fonction de répartition | **fonction de répartition** | `proposed → verified_external` |
| `log-likelihood` | log-likelihood | log-vraisemblance | **log-vraisemblance** | `proposed → verified_external` |
| `exponential-distribution` | exponential distribution | loi exponentielle | **loi exponentielle** | `proposed → verified_external` |
| `uniform-distribution` | uniform distribution | loi uniforme | **loi uniforme** | `proposed → verified_external` |
| `sufficient-statistic` | sufficient statistic | statistique suffisante | **statistique suffisante** | `proposed → verified_external` |
| `fisher-information` | Fisher information | information de Fisher | **information de Fisher** | `proposed → verified_external` |
| `null-hypothesis` | null hypothesis | hypothèse nulle | **hypothèse nulle** | `proposed → verified_external` |
| `condition-number` | condition number | nombre de conditionnement | **nombre de conditionnement** | `proposed → verified_external` |
| `supervised-learning` | supervised learning | apprentissage supervisé | **apprentissage supervisé** | `proposed → verified_external` |
| `convolutional-layer` | convolutional layer | couche convolutive | **couche convolutive** | `proposed → verified_external` |
| `feature-map` | feature map | carte de caractéristiques | **carte de caractéristiques** | `proposed → verified_external` |
| `adamw` | AdamW | AdamW | **AdamW** | `proposed → invariant` |
| `shampoo` | Shampoo | Shampoo | **Shampoo** | `proposed → invariant` |
| `muon` | Muon | Muon | **Muon** | `proposed → invariant` |
| `linear-independence` | linear independence | indépendance linéaire | **indépendance linéaire** | `proposed → verified_external` |
| `covariance-matrix` | covariance matrix | matrice de covariance | **matrice de covariance** | `proposed → verified_external` |
| `gelu` | GELU | GELU | **GELU** | `proposed → invariant` |
| `positive-definite-matrix` | positive definite matrix | matrice définie positive | **matrice définie positive** | `proposed → verified_external` |
| `symmetric-matrix` | symmetric matrix | matrice symétrique | **matrice symétrique** | `proposed → verified_external` |
| `orthogonal-matrix` | orthogonal matrix | matrice orthogonale | **matrice orthogonale** | `proposed → verified_external` |
| `vector-space` | vector space | espace vectoriel | **espace vectoriel** | `proposed → verified_external` |
| `subspace` | subspace | sous-espace | **sous-espace** | `proposed → verified_external` |
| `quadratic-form` | quadratic form | forme quadratique | **forme quadratique** | `proposed → verified_external` |
| `least-squares` | least squares | moindres carrés | **moindres carrés** | `proposed → verified_external` |
| `orthonormal-basis` | orthonormal basis | base orthonormée | **base orthonormée** | `proposed → verified_external` |
| `unbiased-estimator` | unbiased estimator | estimateur sans biais | **estimateur sans biais** | `proposed → verified_external` |
| `consistent-estimator` | consistent estimator | estimateur convergent | **estimateur convergent** | `proposed → verified_external` |
| `adaln-zero` | adaLN-Zero | adaLN-Zero | **adaLN-Zero** | `proposed → invariant` |
| `large-language-model` | large language model | grand modèle de langage | **grand modèle de langage** | `proposed → verified_external` |
| `ddpm` | DDPM | DDPM | **DDPM** | `proposed → invariant` |
| `ddim` | DDIM | DDIM | **DDIM** | `proposed → invariant` |
| `cholesky-decomposition` | Cholesky decomposition | décomposition de Cholesky | **décomposition de Cholesky** | `proposed → verified_external` |
| `hyperband` | Hyperband | Hyperband | **Hyperband** | `proposed → invariant` |
| `infonce` | InfoNCE | InfoNCE | **InfoNCE** | `proposed → invariant` |
| `rmsnorm` | RMSNorm | RMSNorm | **RMSNorm** | `proposed → invariant` |
| `alibi` | ALiBi | ALiBi | **ALiBi** | `proposed → invariant` |
| `reflow` | Reflow | Reflow | **Reflow** | `proposed → invariant` |
| `mamba` | Mamba | Mamba | **Mamba** | `proposed → invariant` |
| `input` | input | *(unresolved)* | **entrée** | `unresolved → verified_external` |
| `output` | output | *(unresolved)* | **sortie** | `unresolved → verified_external` |
| `parameter` | parameter | *(unresolved)* | **paramètre** | `unresolved → verified_external` |
| `window` | window | *(unresolved)* | **fenêtre** | `unresolved → proposed` |
| `patch` | patch | *(unresolved)* | **patch** | `unresolved → verified_d2l` |
| `edge` | edge | *(unresolved)* | **contour** | `unresolved → verified_external` |
| `stack` | stack | *(unresolved)* | **empiler** | `unresolved → proposed` |
| `framework` | framework | *(unresolved)* | **framework** | `unresolved → proposed` |
| `program-code` | code | *(unresolved)* | **code** | `unresolved → proposed` |
| `dense-layer` | dense layer | *(unresolved)* | **couche dense** | `unresolved → verified_external` |
| `vertical` | vertical | *(unresolved)* | **vertical** | `unresolved → proposed` |
| `jupyter-notebook` | notebook | *(unresolved)* | **notebook** | `unresolved → proposed` |
| `image` | image | *(unresolved)* | **image** | `unresolved → verified_external` |
| `locality` | locality | *(unresolved)* | **localité** | `unresolved → proposed` |
| `element` | entry | *(unresolved)* | **élément** | `unresolved → verified_external` |
| `edge-map` | edge map | *(unresolved)* | **carte de contours** | `unresolved → proposed` |
| `flatten` | flatten | *(unresolved)* | **aplatir** | `unresolved → proposed` |
| `banded-matrix` | banded matrix | *(unresolved)* | **matrice bande** | `unresolved → verified_external` |
| `built-in` | built-in | *(unresolved)* | **intégré** | `unresolved → proposed` |
| `deep-learning` | deep learning | *(unresolved)* | **apprentissage profond** | `unresolved → verified_external` |
| `machine-learning` | machine learning | *(unresolved)* | **apprentissage automatique** | `unresolved → verified_external` |
| `array` | array | *(unresolved)* | **tableau** | `unresolved → proposed` |
| `optimizer` | optimizer | *(unresolved)* | **optimiseur** | `unresolved → verified_external` |
| `post-training` | post-training | *(unresolved)* | **post-entraînement** | `unresolved → verified_external` |
| `standard-normal-distribution` | standard normal distribution | *(unresolved)* | **loi normale centrée réduite** | `unresolved → verified_external` |
