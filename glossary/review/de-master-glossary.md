# Dive into Deep Learning (2nd Edition) — German Master Glossary (`de`)

Source-traceable English → German (`de`) terminology reference and 2026-12-02 academic verification log for `d2l-neu` in `d2l-localization`.

## Summary of the 2026-12-02 Overhaul

- **Total concepts**: `1216` (`0` unresolved — all 25 previously `unresolved` concepts resolved).
- **Status breakdown**: `162` `verified_external`, `1` `verified_d2l`, `23` `invariant`, `1030` `proposed`, `0` `unresolved`.
- **Entries updated or newly verified in this sweep**: `153` entries aligned with `de/style.md` (§1–§12), `de/decisions.md` (`1,343` folded lexicon entries), all `234` translated chapters in `de/book/`, and German/Swiss university lecture scripts from [HHU Düsseldorf Deep Learning Glossar](https://eidl-skript-131e30.pages.cs.uni-duesseldorf.de/glossar/), [TUM Analysis 2 (2025)](https://www.math.cit.tum.de/fileadmin/w00ccg/math/_my_direct_uploads/analysis2_2025_public.pdf), [TUM Lineare Algebra für Informatik (Kemper)](https://www.math.cit.tum.de/fileadmin/w00ccg/algebra/people/kemper/lectureNotes/LA_Inf.pdf), [ETH Zürich Lineare Algebra (Gutknecht)](https://igl.ethz.ch/teaching/linear-algebra/la2018/LAS11_script.pdf), [ETH Zürich Wahrscheinlichkeitsrechnung und Statistik (Meier)](https://stat.ethz.ch/~meier/teaching/skript-intro/skript-MAVT2016.pdf), [KIT Numerische Methoden](https://wwwalt.math.kit.edu/iana2/lehre/numaetit2014s/media/skript_2014.pdf), and [RUB Statistische Lerntheorie und Maschinelles Lernen](https://www.ruhr-uni-bochum.de/lmi/lehre/ml_ss18/skript.pdf).

## 1. Core Disambiguations & 2026-12-02 Unifications

| English Term | Preferred (`de`) | Disambiguated / Rejected Forms | Rationale & Attestation |
| :--- | :--- | :--- | :--- |
| `CNN` vs. `convolution` / `convolutional layer` | **konvolutionäres neuronales Netz** vs. **Faltung** / **Faltungsschicht** | ✗ Faltungsnetz, ✗ konvolutionäre Schicht, ✗ Netzwerk | Author ruling (`de/style.md` §3.1, §8.2, §10.12) |
| `kernel` (convolution / kernel method / linear map) | **Faltungskern** (`Kern`) / **Kernel** (`Kernel-Funktion`) / **Kern** (`Nullraum`) | ✗ Kernfunktion for kernel methods | Author ruling (`de/style.md` §8.1, §8.2, §10.11); short `Kern` / `Kernel` added to `alternatives` |
| `Pre-Training` / `Post-Training` / `Fine-Tuning` | **Pre-Training** / **Post-Training** / **Fine-Tuning** | ✗ Vortraining, ✗ Nachtraining, ✗ Feinabstimmung (as nouns) | Author ruling (`de/style.md` §3.5, §8.2, §10.10); verbs `vortrainieren`, `feinabstimmen` |
| `Reinforcement Learning` & `PPO` | **Reinforcement Learning** & **Proximal Policy Optimierung** | `PPO` retained where abbreviated | Author ruling (`author-ruling-de-rl-ppo-2026-11-26`, `de/style.md` §8.2, §10.21–22) |
| Slavic proper names (`Markov`, `Kolmogorov`, `Chebyshev`) | **Markov**, **Kolmogorov**, **Chebyshev** | ✗ Markow, ✗ Kolmogorow, ✗ Tschebyscheff | Author ruling (`de/style.md` §6, §8.2, §10.7); fixed 4 remaining `Tschebyscheff` in `de/book/` |
| Legacy `d2l-de-source` (2020 MT) | Replaced by university attestations | ✗ unedited `d2l-ai/d2l-de` MT provenance | Re-attested all 10 entries via [ETH Zürich](https://stat.ethz.ch/~meier/teaching/skript-intro/skript-MAVT2016.pdf), [TUM](https://www.math.cit.tum.de/fileadmin/w00ccg/algebra/people/kemper/lectureNotes/LA_Inf.pdf), [KIT](https://wwwalt.math.kit.edu/iana2/lehre/numaetit2014s/media/skript_2014.pdf), [RUB](https://www.ruhr-uni-bochum.de/lmi/lehre/ml_ss18/skript.pdf), and [HHU](https://eidl-skript-131e30.pages.cs.uni-duesseldorf.de/glossar/) |

## 2. Complete Changelog of Resolved, Reconciled & Verified Entries

| Concept ID | English | Previous (`de`) | Updated Preferred (`de`) | Status Transition |
| :--- | :--- | :--- | :--- | :--- |
| `prediction` | prediction | Vorhersage | **Vorhersage** | `verified_d2l → verified_external` |
| `mean-squared-error` | mean squared error | Mittlerer quadratischer Fehler | **mittlerer quadratischer Fehler** | `proposed (lowercase leading adj)` |
| `stochastic-gradient-descent` | stochastic gradient descent | stochastischer Gradientenabstieg | **stochastischer Gradientenabstieg** | `proposed → verified_external` |
| `partial-derivative` | partial derivative | partielle Ableitung | **partielle Ableitung** | `proposed → verified_external` |
| `chain-rule` | chain rule | Kettenregel | **Kettenregel** | `proposed → verified_external` |
| `dot-product` | dot product | Skalarprodukt | **Skalarprodukt** | `proposed → verified_external` |
| `matrix-multiplication` | matrix multiplication | Matrizenmultiplikation | **Matrizenmultiplikation** | `proposed → verified_external` |
| `eigenvalue` | eigenvalue | Eigenwert | **Eigenwert** | `proposed → verified_external` |
| `eigenvector` | eigenvector | Eigenvektor | **Eigenvektor** | `proposed → verified_external` |
| `singular-value-decomposition` | singular value decomposition | Singulärwertzerlegung | **Singulärwertzerlegung** | `proposed → verified_external` |
| `linear-algebra` | linear algebra | lineare Algebra | **lineare Algebra** | `verified_d2l → verified_external` |
| `identity-matrix` | identity matrix | Einheitsmatrix | **Einheitsmatrix** | `proposed → verified_external` |
| `determinant` | determinant | Determinante | **Determinante** | `proposed → verified_external` |
| `orthogonal` | orthogonal | Orthogonal | **orthogonal** | `proposed (lowercase leading adj)` |
| `positive-definite` | positive definite | Positiv definit | **positiv definit** | `proposed (lowercase leading adj)` |
| `probability` | probability | Wahrscheinlichkeit | **Wahrscheinlichkeit** | `verified_d2l → verified_external` |
| `random-variable` | random variable | Zufallsvariable | **Zufallsvariable** | `proposed → verified_external` |
| `probability-distribution` | probability distribution | Wahrscheinlichkeitsverteilung | **Wahrscheinlichkeitsverteilung** | `proposed → verified_external` |
| `probability-density` | probability density | Wahrscheinlichkeitsdichte | **Wahrscheinlichkeitsdichte** | `proposed → verified_external` |
| `conditional-probability` | conditional probability | bedingte Wahrscheinlichkeit | **bedingte Wahrscheinlichkeit** | `verified_d2l → verified_external` |
| `independence` | independence | Unabhängigkeit | **Unabhängigkeit** | `verified_d2l → verified_external` |
| `standard-deviation` | standard deviation | Standardabweichung | **Standardabweichung** | `proposed → verified_external` |
| `covariance` | covariance | Kovarianz | **Kovarianz** | `proposed → verified_external` |
| `gaussian-distribution` | Gaussian distribution | Gauß-Verteilung | **Gauß-Verteilung** | `proposed → verified_external` |
| `normal-distribution` | normal distribution | Normalverteilung | **Normalverteilung** | `proposed → verified_external` |
| `bernoulli-distribution` | Bernoulli distribution | Bernoulli-Verteilung | **Bernoulli-Verteilung** | `proposed → verified_external` |
| `poisson-distribution` | Poisson distribution | Poisson-Verteilung | **Poisson-Verteilung** | `proposed → verified_external` |
| `bayes-theorem` | Bayes' theorem | Satz von Bayes | **Satz von Bayes** | `verified_d2l → verified_external` |
| `dropout` | dropout | Dropout | **Dropout** | `proposed → verified_external` |
| `model-selection` | model selection | Modellauswahl | **Modellauswahl** | `verified_d2l → verified_external` |
| `batch-normalization` | batch normalization | Batchnormalisierung | **Batchnormalisierung** | `proposed → verified_external` |
| `recurrent-neural-network` | recurrent neural network | Rekurrentes neuronales Netz | **rekurrentes neuronales Netz** | `proposed (lowercase leading adj)` |
| `transformer` | transformer | Transformer | **Transformer** | `proposed → invariant` |
| `bert` | BERT | BERT | **BERT** | `proposed → invariant` |
| `convex-function` | convex function | konvexe Funktion | **konvexe Funktion** | `proposed → verified_external` |
| `convex-optimization` | convex optimization | konvexe Optimierung | **konvexe Optimierung** | `proposed → verified_external` |
| `saddle-point` | saddle point | Sattelpunkt | **Sattelpunkt** | `proposed → verified_external` |
| `hessian` | Hessian | Hesse-Matrix | **Hesse-Matrix** | `proposed → verified_external` |
| `jacobian` | Jacobian | Jacobi-Matrix | **Jacobi-Matrix** | `proposed → verified_external` |
| `adam` | Adam | Adam | **Adam** | `proposed → invariant` |
| `adagrad` | AdaGrad | AdaGrad | **AdaGrad** | `proposed → invariant` |
| `rmsprop` | RMSProp | RMSProp | **RMSProp** | `proposed → invariant` |
| `lagrange-multiplier` | Lagrange multiplier | Lagrange-Multiplikator | **Lagrange-Multiplikator** | `proposed → verified_external` |
| `word2vec` | word2vec | Word2Vec | **Word2Vec** | `proposed → invariant` |
| `bleu` | BLEU | BLEU-Wert | **BLEU-Wert** | `proposed → invariant` |
| `principal-component-analysis` | principal component analysis | Hauptkomponentenanalyse | **Hauptkomponentenanalyse** | `proposed → verified_external` |
| `empirical-risk-minimization` | empirical risk minimization | empirische Risikominimierung | **empirische Risikominimierung** | `proposed → verified_external` |
| `confidence-interval` | confidence interval | Konfidenzintervall | **Konfidenzintervall** | `proposed → verified_external` |
| `hypothesis-testing` | hypothesis testing | Hypothesentest | **Hypothesentest** | `proposed → verified_external` |
| `central-limit-theorem` | central limit theorem | zentraler Grenzwertsatz | **zentraler Grenzwertsatz** | `proposed → verified_external` |
| `law-of-large-numbers` | law of large numbers | Gesetz der großen Zahlen | **Gesetz der großen Zahlen** | `proposed → verified_external` |
| `out-of-distribution` | out-of-distribution | Außerhalb der Verteilung | **außerhalb der Verteilung** | `proposed (lowercase leading adj)` |
| `negative-log-likelihood` | negative log-likelihood | Negative Log-Likelihood | **negative Log-Likelihood** | `proposed (lowercase leading adj)` |
| `exponential-distribution` | exponential distribution | Exponentialverteilung | **Exponentialverteilung** | `proposed → verified_external` |
| `uniform-distribution` | uniform distribution | Gleichverteilung | **Gleichverteilung** | `proposed → verified_external` |
| `independent-and-identically-distributed` | independent and identically distributed | Unabhängig und identisch verteilt | **unabhängig und identisch verteilt** | `proposed (lowercase leading adj)` |
| `null-hypothesis` | null hypothesis | Nullhypothese | **Nullhypothese** | `proposed → verified_external` |
| `variational-inference` | variational inference | Variationsinferenz | **variationelle Inferenz** | `proposed → proposed` |
| `overflow` | overflow | Überlauf | **Überlauf** | `verified_d2l → verified_external` |
| `condition-number` | condition number | Konditionszahl | **Konditionszahl** | `proposed → verified_external` |
| `convex-set` | convex set | konvexe Menge | **konvexe Menge** | `proposed → verified_external` |
| `xavier-initialization` | Xavier initialization | Xavier-Initialisierung | **Xavier-Initialisierung** | `verified_d2l → verified_external` |
| `autoregressive-generation` | autoregressive generation | Autoregressive Generierung | **autoregressive Generierung** | `proposed (lowercase leading adj)` |
| `partially-observable` | partially observable | Teilweise beobachtbar | **teilweise beobachtbar** | `proposed (lowercase leading adj)` |
| `adamw` | AdamW | AdamW | **AdamW** | `proposed → invariant` |
| `shampoo` | Shampoo | Shampoo | **Shampoo** | `proposed → invariant` |
| `muon` | Muon | Muon | **Muon** | `proposed → invariant` |
| `linear-independence` | linear independence | lineare Unabhängigkeit | **lineare Unabhängigkeit** | `proposed → verified_external` |
| `covariance-matrix` | covariance matrix | Kovarianzmatrix | **Kovarianzmatrix** | `proposed → verified_external` |
| `taylor-expansion` | Taylor expansion | Taylor-Entwicklung | **Taylor-Entwicklung** | `proposed → verified_external` |
| `relative-position` | relative position | Relative Position | **relative Position** | `proposed (lowercase leading adj)` |
| `exponential-moving-average` | exponential moving average | Exponentieller gleitender Mittelwert | **exponentieller gleitender Mittelwert** | `proposed (lowercase leading adj)` |
| `gelu` | GELU | GELU | **GELU** | `proposed → invariant` |
| `greedy-decoding` | greedy decoding | gieriges Dekodieren | **Greedy-Dekodierung** | `proposed → proposed` |
| `multivariate-gaussian` | multivariate Gaussian | Multivariate Gauß-Verteilung | **multivariate Gauß-Verteilung** | `proposed (lowercase leading adj)` |
| `positive-semidefinite` | positive semidefinite | Positiv semidefinit | **positiv semidefinit** | `proposed (lowercase leading adj)` |
| `positive-definite-matrix` | positive definite matrix | Positiv definite Matrix | **positiv definite Matrix** | `proposed (lowercase leading adj)` |
| `positive-definite-matrix` | positive definite matrix | positiv definite Matrix | **positiv definite Matrix** | `proposed → verified_external` |
| `symmetric-matrix` | symmetric matrix | symmetrische Matrix | **symmetrische Matrix** | `proposed → verified_external` |
| `diagonal-matrix` | diagonal matrix | Diagonalmatrix | **Diagonalmatrix** | `proposed → verified_external` |
| `orthogonal-matrix` | orthogonal matrix | orthogonale Matrix | **orthogonale Matrix** | `proposed → verified_external` |
| `vector-space` | vector space | Vektorraum | **Vektorraum** | `proposed → verified_external` |
| `quadratic-form` | quadratic form | quadratische Form | **quadratische Form** | `proposed → verified_external` |
| `least-squares` | least squares | kleinste Quadrate | **kleinste Quadrate** | `proposed → verified_external` |
| `ill-conditioned` | ill-conditioned | Schlecht konditioniert | **schlecht konditioniert** | `proposed (lowercase leading adj)` |
| `singular-matrix` | singular matrix | singuläre Matrix | **singuläre Matrix** | `proposed → verified_external` |
| `invertible-matrix` | invertible matrix | invertierbare Matrix | **invertierbare Matrix** | `proposed → verified_external` |
| `pseudoinverse` | pseudoinverse | Pseudoinverse | **Pseudoinverse** | `proposed → verified_external` |
| `orthonormal-basis` | orthonormal basis | Orthonormalbasis | **Orthonormalbasis** | `proposed → verified_external` |
| `singular-value` | singular value | Singulärwert | **Singulärwert** | `proposed → verified_external` |
| `orthogonal-projection` | orthogonal projection | orthogonale Projektion | **orthogonale Projektion** | `proposed → verified_external` |
| `euclidean-norm` | Euclidean norm | euklidische Norm | **euklidische Norm** | `proposed → verified_external` |
| `frobenius-norm` | Frobenius norm | Frobeniusnorm | **Frobeniusnorm** | `proposed → verified_external` |
| `affine-transformation` | affine transformation | Affine Transformation | **affine Transformation** | `proposed (lowercase leading adj)` |
| `affine-transformation` | affine transformation | affine Transformation | **affine Transformation** | `proposed → verified_external` |
| `directional-derivative` | directional derivative | Richtungsableitung | **Richtungsableitung** | `proposed → verified_external` |
| `identically-distributed` | identically distributed | Identisch verteilt | **identisch verteilt** | `proposed (lowercase leading adj)` |
| `relative-entropy` | relative entropy | Relative Entropie | **relative Entropie** | `proposed (lowercase leading adj)` |
| `adaptive-layer-norm` | adaptive layer norm | Adaptive Schichtnormalisierung | **adaptive Schichtnormalisierung** | `proposed (lowercase leading adj)` |
| `adaln-zero` | adaLN-Zero | AdaLN-Zero | **AdaLN-Zero** | `proposed → invariant` |
| `softmax-regression` | softmax regression | Softmax-Regression | **Softmax-Regression** | `verified_d2l → verified_external` |
| `true-positive` | true positive | Richtig positiv | **richtig positiv** | `proposed (lowercase leading adj)` |
| `false-positive` | false positive | Falsch positiv | **falsch positiv** | `proposed (lowercase leading adj)` |
| `true-negative` | true negative | Richtig negativ | **richtig negativ** | `proposed (lowercase leading adj)` |
| `false-negative` | false negative | Falsch negativ | **falsch negativ** | `proposed (lowercase leading adj)` |
| `generalization-error` | generalization error | Generalisierungsfehler | **Generalisierungsfehler** | `proposed → verified_external` |
| `in-distribution` | in-distribution | In der Verteilung | **in der Verteilung** | `proposed (lowercase leading adj)` |
| `mean-absolute-error` | mean absolute error | Mittlerer absoluter Fehler | **mittlerer absoluter Fehler** | `proposed (lowercase leading adj)` |
| `fully-connected-layer` | fully connected layer | Vollständig verbundene Schicht | **vollständig verbundene Schicht** | `proposed (lowercase leading adj)` |
| `local-receptive-field` | local receptive field | Lokales rezeptives Feld | **lokales rezeptives Feld** | `proposed (lowercase leading adj)` |
| `random-horizontal-flip` | random horizontal flip | Zufällige horizontale Spiegelung | **zufällige horizontale Spiegelung** | `proposed (lowercase leading adj)` |
| `random-resized-crop` | random resized crop | Zufälliger größenangepasster Ausschnitt | **zufälliger größenangepasster Ausschnitt** | `proposed (lowercase leading adj)` |
| `neural-collaborative-filtering` | neural collaborative filtering | Neuronales kollaboratives Filtern | **neuronales kollaboratives Filtern** | `proposed (lowercase leading adj)` |
| `bayesian-personalized-ranking` | Bayesian personalized ranking | Bayessches personalisiertes Ranking | **bayessches personalisiertes Ranking** | `proposed (lowercase leading adj)` |
| `out-of-vocabulary` | out-of-vocabulary | Außerhalb des Vokabulars | **außerhalb des Vokabulars** | `proposed (lowercase leading adj)` |
| `absolute-position` | absolute position | Absolute Position | **absolute Position** | `proposed (lowercase leading adj)` |
| `ddpm` | DDPM | DDPM | **DDPM** | `proposed → invariant` |
| `ddim` | DDIM | DDIM | **DDIM** | `proposed → invariant` |
| `bayesian-linear-regression` | Bayesian linear regression | Bayessche lineare Regression | **bayessche lineare Regression** | `proposed (lowercase leading adj)` |
| `cholesky-decomposition` | Cholesky decomposition | Cholesky-Zerlegung | **Cholesky-Zerlegung** | `proposed → verified_external` |
| `hyperband` | Hyperband | Hyperband | **Hyperband** | `proposed → invariant` |
| `infonce` | InfoNCE | InfoNCE | **InfoNCE** | `proposed → invariant` |
| `adaptive-step-size` | adaptive step size | Adaptive Schrittweite | **adaptive Schrittweite** | `proposed (lowercase leading adj)` |
| `continuous-normalizing-flow` | continuous normalizing flow | Kontinuierlicher normalisierender Fluss | **kontinuierlicher normalisierender Fluss** | `proposed (lowercase leading adj)` |
| `rmsnorm` | RMSNorm | RMSNorm | **RMSNorm** | `proposed → invariant` |
| `alibi` | ALiBi | ALiBi | **ALiBi** | `proposed → invariant` |
| `reflow` | Reflow | Reflow | **Reflow** | `proposed → invariant` |
| `mamba` | Mamba | Mamba | **Mamba** | `proposed → invariant` |
| `input` | input | *(unresolved)* | **Eingabe** | `unresolved → verified_external` |
| `output` | output | *(unresolved)* | **Ausgabe** | `unresolved → verified_external` |
| `parameter` | parameter | *(unresolved)* | **Parameter** | `unresolved → verified_external` |
| `window` | window | *(unresolved)* | **Fenster** | `unresolved → proposed` |
| `patch` | patch | *(unresolved)* | **Ausschnitt** | `unresolved → proposed` |
| `edge` | edge | *(unresolved)* | **Kante** | `unresolved → proposed` |
| `stack` | stack | *(unresolved)* | **Stapel** | `unresolved → proposed` |
| `framework` | framework | *(unresolved)* | **Framework** | `unresolved → proposed` |
| `program-code` | code | *(unresolved)* | **Code** | `unresolved → proposed` |
| `dense-layer` | dense layer | *(unresolved)* | **vollständig verbundene Schicht** | `unresolved → verified_external` |
| `vertical` | vertical | *(unresolved)* | **vertikal** | `unresolved → proposed` |
| `jupyter-notebook` | notebook | *(unresolved)* | **Notebook** | `unresolved → proposed` |
| `image` | image | *(unresolved)* | **Bild** | `unresolved → verified_external` |
| `locality` | locality | *(unresolved)* | **Lokalität** | `unresolved → proposed` |
| `element` | entry | *(unresolved)* | **Eintrag** | `unresolved → verified_external` |
| `edge-map` | edge map | *(unresolved)* | **Kantenkarte** | `unresolved → proposed` |
| `flatten` | flatten | *(unresolved)* | **abflachen** | `unresolved → proposed` |
| `banded-matrix` | banded matrix | *(unresolved)* | **Bandmatrix** | `unresolved → verified_external` |
| `built-in` | built-in | *(unresolved)* | **eingebaut** | `unresolved → proposed` |
| `deep-learning` | deep learning | *(unresolved)* | **Deep Learning** | `unresolved → verified_external` |
| `machine-learning` | machine learning | *(unresolved)* | **maschinelles Lernen** | `unresolved → verified_external` |
| `array` | array | *(unresolved)* | **Array** | `unresolved → proposed` |
| `optimizer` | optimizer | *(unresolved)* | **Optimierer** | `unresolved → verified_external` |
| `post-training` | post-training | *(unresolved)* | **Post-Training** | `unresolved → verified_d2l` |
| `standard-normal-distribution` | standard normal distribution | *(unresolved)* | **Standardnormalverteilung** | `unresolved → verified_external` |
