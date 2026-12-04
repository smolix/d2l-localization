# Dive into Deep Learning (2nd Edition) — Modern Greek Master Glossary (`el`)

Source-traceable English → Modern Greek (`el`) terminology reference and 2026-12-02 academic verification log for `smolix/d2l-neu` in `d2l-localization`.

## Summary of the 2026-12-02 Overhaul

- **Total concepts**: `1216` (`0` unresolved — all 11 previously `unresolved` concepts resolved).
- **Status breakdown**: `130` `verified_external`, `61` `invariant`, `1025` `proposed`, `0` `unresolved`.
- **Entries updated or newly verified in this sweep**: `210` entries aligned with `el/style.md` (§13–§16), `el/decisions.md` (`1,950` folded lexicon entries), and Greek university curricula/textbooks from [NTUA ECE Course 3319](https://www.ece.ntua.gr/el/education/undergraduate/courses?courseId=3319), [Οικονόμου, Μαλεφάκη & Μπατσίδης (2022)](https://repository.kallipos.gr/handle/11419/8589), [Χαραλάμπους & Φωτιάδης (2015)](https://repository.kallipos.gr/handle/11419/2329), [Μπερμπερίδης, Αμπελιώτης & Μαυροκεφαλίδης (2015)](https://repository.kallipos.gr/handle/11419/2192?locale=el), [Γεωργούλη (2015)](https://repository.kallipos.gr/handle/11419/3382?locale=el), and [NKUA DI AI Lectures 2025](https://cgi.di.uoa.gr/~ys02/dialekseis2025/Introdcution_to_AI_part_1.pdf).

## 1. Core Disambiguations & 2026-12-02 Unifications

| English Term | Preferred (`el`) | Superseded / Rejected Form | Rationale & Attestation |
| :--- | :--- | :--- | :--- |
| `estimator` / `MLE` / `unbiased estimator` | **εκτιμητής** / **εκτιμητής μέγιστης πιθανοφάνειας** / **αμερόληπτος εκτιμητής** | ✗ εκτιμήτρια (as primary) | Attested in [Μπερμπερίδης κ.ά. (2015)](https://repository.kallipos.gr/handle/11419/2192?locale=el); unified across 300+ occurrences in `el/book/` (`el/style.md` §16) |
| `preconditioning` / `preconditioner` / `preconditioned` | **προρρύθμιση** / **προρρυθμιστής** / **προρρυθμισμένος** | ✗ προρυθμισμένος / ✗ προσταθεροποιητής (primary) | Geminate `ρρ` orthography rule (`προ- + ρ-`, `el/style.md` §2 & §16) |
| `well-conditioned` / `ill-conditioned` | **καλής κατάστασης** / **κακής κατάστασης** | ✗ καλώς εξαρτημένος | Paired with `δείκτης κατάστασης` (`condition number`) across linear algebra & optimization chapters |
| `evidence lower bound (ELBO)` | **κάτω φράγμα ένδειξης** | ✗ κάτω φράγμα τεκμηρίου | Unified with `evidence` → `ένδειξη` across variational inference chapters (`el/style.md` §16) |
| `Beta distribution` / `Gamma distribution` | **κατανομή Βήτα** / **κατανομή Γάμμα** | ✗ κατανομή Beta | Attested in [Οικονόμου κ.ά. (2022)](https://repository.kallipos.gr/handle/11419/8589) (`el/style.md` §16) |
| `p-value` | **τιμή p** | ✗ p-τιμή | Greek head-first noun order (`el/style.md` §5.3) & [Οικονόμου κ.ά. (2022)](https://repository.kallipos.gr/handle/11419/8589) |
| `normalizing flow` | **κανονικοποιητική ροή** | ✗ ροή κανονικοποίησης (primary) | Aligned with `el/decisions.md` and generative modeling chapters |
| `translation invariance` / `equivariance` | **αναλλοίωτο ως προς τη μετατόπιση** / **ισομεταβλητότητα ως προς τη μετατόπιση** | ✗ αμεταβλητότητα (primary) | Aligned with CNN chapters and `el/decisions.md` (`el/style.md` §16) |
| `decision boundary` | **όριο απόφασης** | ✗ σύνορο απόφασης (primary) | Aligned with classification chapters and `el/decisions.md` |
| `sampling with replacement` | **δειγματοληψία με επανατοποθέτηση** | ✗ με επανάθεση | Unified across `chapter_preliminaries` and `chapter_mdl-probability-statistics` |
| `half-width` | **ημιπλάτος** (`ημιπλάτη`) | ✗ ημιεύρος (`ημιεύρη`) | Unified across concentration and generalization-bound sections (`el/style.md` §16) |
| `extrapolation` vs. `interpolation` | **παρεκβολή** vs. **παρεμβολή** | ✗ παρέκταση | Symmetric mathematical pair across positional/predictive extrapolation (`el/style.md` §16) |
| `backend` (`el/strings.yml`) | **το backend** | ✗ το υπόβαθρο | `υπόβαθρο` means background; `el/style.md` §5.2 retains `το backend` |

## 2. Complete Changelog of Resolved, Reconciled & Verified Entries

| Concept ID | English | Previous (`el`) | Updated Preferred (`el`) | Status Transition |
| :--- | :--- | :--- | :--- | :--- |
| `linear-regression` | linear regression | γραμμική παλινδρόμηση | **γραμμική παλινδρόμηση** | `proposed → verified_external` |
| `regression` | regression | παλινδρόμηση | **παλινδρόμηση** | `proposed → verified_external` |
| `classification` | classification | ταξινόμηση | **ταξινόμηση** | `proposed → verified_external` |
| `bias` | bias | πόλωση | **πόλωση** | `proposed → verified_external` |
| `loss-function` | loss function | συνάρτηση απώλειας | **συνάρτηση απώλειας** | `proposed → verified_external` |
| `minibatch` | minibatch | μίνι-παρτίδα | **μίνι-παρτίδα** | `proposed → verified_external` |
| `epoch` | epoch | εποχή | **εποχή** | `proposed → verified_external` |
| `gradient-descent` | gradient descent | κατάβαση κλίσης | **κατάβαση κλίσης** | `proposed → verified_external` |
| `stochastic-gradient-descent` | stochastic gradient descent | στοχαστική κατάβαση κλίσης | **στοχαστική κατάβαση κλίσης** | `proposed → verified_external` |
| `learning-rate` | learning rate | ρυθμός μάθησης | **ρυθμός μάθησης** | `proposed → verified_external` |
| `optimization` | optimization | βελτιστοποίηση | **βελτιστοποίηση** | `proposed → verified_external` |
| `gradient` | gradient | κλίση | **κλίση** | `proposed → verified_external` |
| `derivative` | derivative | παράγωγος | **παράγωγος** | `proposed → verified_external` |
| `partial-derivative` | partial derivative | μερική παράγωγος | **μερική παράγωγος** | `proposed → verified_external` |
| `chain-rule` | chain rule | κανόνας της αλυσίδας | **κανόνας της αλυσίδας** | `proposed → verified_external` |
| `backpropagation` | backpropagation | οπισθοδιάδοση | **οπισθοδιάδοση** | `proposed → verified_external` |
| `vector` | vector | διάνυσμα | **διάνυσμα** | `proposed → verified_external` |
| `matrix` | matrix | πίνακας | **πίνακας** | `proposed → verified_external` |
| `tensor` | tensor | τανυστής | **τανυστής** | `proposed → verified_external` |
| `scalar` | scalar | βαθμωτό μέγεθος | **βαθμωτό μέγεθος** | `proposed → verified_external` |
| `transpose` | transpose | αναστροφή | **αναστροφή** | `proposed → verified_external` |
| `dot-product` | dot product | εσωτερικό γινόμενο | **εσωτερικό γινόμενο** | `proposed → verified_external` |
| `eigenvalue` | eigenvalue | ιδιοτιμή | **ιδιοτιμή** | `proposed → verified_external` |
| `eigenvector` | eigenvector | ιδιοδιάνυσμα | **ιδιοδιάνυσμα** | `proposed → verified_external` |
| `singular-value-decomposition` | singular value decomposition | ανάλυση ιδιαζουσών τιμών | **ανάλυση ιδιαζουσών τιμών** | `proposed → verified_external` |
| `linear-transformation` | linear transformation | γραμμικός μετασχηματισμός | **γραμμικός μετασχηματισμός** | `proposed → verified_external` |
| `identity-matrix` | identity matrix | μοναδιαίος πίνακας | **μοναδιαίος πίνακας** | `proposed → verified_external` |
| `determinant` | determinant | ορίζουσα | **ορίζουσα** | `proposed → verified_external` |
| `random-variable` | random variable | τυχαία μεταβλητή | **τυχαία μεταβλητή** | `proposed → verified_external` |
| `conditional-probability` | conditional probability | δεσμευμένη πιθανότητα | **δεσμευμένη πιθανότητα** | `proposed → verified_external` |
| `joint-distribution` | joint distribution | από κοινού κατανομή | **από κοινού κατανομή** | `proposed → verified_external` |
| `marginal-distribution` | marginal distribution | περιθώρια κατανομή | **περιθώρια κατανομή** | `proposed → verified_external` |
| `variance` | variance | διακύμανση | **διακύμανση** | `proposed → verified_external` |
| `standard-deviation` | standard deviation | τυπική απόκλιση | **τυπική απόκλιση** | `proposed → verified_external` |
| `covariance` | covariance | συνδιακύμανση | **συνδιακύμανση** | `proposed → verified_external` |
| `gaussian-distribution` | Gaussian distribution | γκαουσιανή κατανομή | **γκαουσιανή κατανομή** | `proposed → verified_external` |
| `normal-distribution` | normal distribution | κανονική κατανομή | **κανονική κατανομή** | `proposed → verified_external` |
| `bernoulli-distribution` | Bernoulli distribution | κατανομή Bernoulli | **κατανομή Bernoulli** | `proposed → verified_external` |
| `poisson-distribution` | Poisson distribution | κατανομή Poisson | **κατανομή Poisson** | `proposed → verified_external` |
| `bayes-theorem` | Bayes' theorem | θεώρημα του Bayes | **θεώρημα του Bayes** | `proposed → verified_external` |
| `likelihood` | likelihood | πιθανοφάνεια | **πιθανοφάνεια** | `proposed → verified_external` |
| `maximum-likelihood` | maximum likelihood | μέγιστη πιθανοφάνεια | **μέγιστη πιθανοφάνεια** | `proposed → verified_external` |
| `monte-carlo` | Monte Carlo | Monte Carlo | **Monte Carlo** | `proposed → invariant` |
| `cross-entropy` | cross-entropy | διασταυρούμενη εντροπία | **διασταυρούμενη εντροπία** | `proposed → verified_external` |
| `softmax` | softmax | softmax | **softmax** | `proposed → invariant` |
| `neural-network` | neural network | νευρωνικό δίκτυο | **νευρωνικό δίκτυο** | `proposed → verified_external` |
| `activation-function` | activation function | συνάρτηση ενεργοποίησης | **συνάρτηση ενεργοποίησης** | `proposed → verified_external` |
| `overfitting` | overfitting | υπερπροσαρμογή | **υπερπροσαρμογή** | `proposed → verified_external` |
| `underfitting` | underfitting | υποπροσαρμογή | **υποπροσαρμογή** | `proposed → verified_external` |
| `regularization` | regularization | ομαλοποίηση | **ομαλοποίηση** | `proposed → verified_external` |
| `weight-decay` | weight decay | εξασθένηση βαρών | **εξασθένηση βαρών** | `proposed → verified_external` |
| `dropout` | dropout | dropout | **dropout** | `proposed → invariant` |
| `hyperparameter` | hyperparameter | υπερπαράμετρος | **υπερπαράμετρος** | `proposed → verified_external` |
| `batch-normalization` | batch normalization | κανονικοποίηση παρτίδας | **κανονικοποίηση παρτίδας** | `proposed → verified_external` |
| `layer-normalization` | layer normalization | κανονικοποίηση επιπέδου | **κανονικοποίηση επιπέδου** | `proposed → verified_external` |
| `convolution` | convolution | συνέλιξη | **συνέλιξη** | `proposed → verified_external` |
| `convolutional-neural-network` | convolutional neural network | συνελικτικό νευρωνικό δίκτυο | **συνελικτικό νευρωνικό δίκτυο** | `proposed → verified_external` |
| `channel` | channel | κανάλι | **κανάλι** | `proposed → verified_external` |
| `stride` | stride | διασκελισμός | **διασκελισμός** | `proposed → verified_external` |
| `padding` | padding | συμπλήρωση | **συμπλήρωση** | `proposed → verified_external` |
| `pooling` | pooling | συγκέντρωση | **συγκέντρωση** | `proposed → verified_external` |
| `max-pooling` | max pooling | συγκέντρωση μεγίστου | **συγκέντρωση μεγίστου** | `proposed → verified_external` |
| `average-pooling` | average pooling | συγκέντρωση μέσου όρου | **συγκέντρωση μέσου όρου** | `proposed → verified_external` |
| `receptive-field` | receptive field | υποδεκτικό πεδίο | **υποδεκτικό πεδίο** | `proposed → verified_external` |
| `residual-network` | residual network | υπολειμματικό δίκτυο | **υπολειμματικό δίκτυο** | `proposed → verified_external` |
| `recurrent-neural-network` | recurrent neural network | αναδρομικό νευρωνικό δίκτυο | **αναδρομικό νευρωνικό δίκτυο** | `proposed → verified_external` |
| `token` | token | token | **token** | `proposed → invariant` |
| `embedding` | embedding | ενσωμάτωση | **ενσωμάτωση** | `proposed → verified_external` |
| `encoder` | encoder | κωδικοποιητής | **κωδικοποιητής** | `proposed → verified_external` |
| `decoder` | decoder | αποκωδικοποιητής | **αποκωδικοποιητής** | `proposed → verified_external` |
| `teacher-forcing` | teacher forcing | teacher forcing | **teacher forcing** | `proposed → invariant` |
| `perplexity` | perplexity | perplexity | **perplexity** | `proposed → invariant` |
| `attention` | attention | προσοχή | **προσοχή** | `proposed → verified_external` |
| `transformer` | transformer | transformer | **transformer** | `proposed → invariant` |
| `bert` | BERT | BERT | **BERT** | `proposed → invariant` |
| `reinforcement-learning` | reinforcement learning | ενισχυτική μάθηση | **ενισχυτική μάθηση** | `proposed → verified_external` |
| `q-learning` | Q-learning | Q-learning | **Q-learning** | `proposed → invariant` |
| `convex-function` | convex function | κυρτή συνάρτηση | **κυρτή συνάρτηση** | `proposed → verified_external` |
| `convex-optimization` | convex optimization | κυρτή βελτιστοποίηση | **κυρτή βελτιστοποίηση** | `proposed → verified_external` |
| `convexity` | convexity | κυρτότητα | **κυρτότητα** | `proposed → verified_external` |
| `saddle-point` | saddle point | σαγματικό σημείο | **σαγματικό σημείο** | `proposed → verified_external` |
| `hessian` | Hessian | εσσιανός πίνακας | **εσσιανός πίνακας** | `proposed → verified_external` |
| `jacobian` | Jacobian | ιακωβιανός πίνακας | **ιακωβιανός πίνακας** | `proposed → verified_external` |
| `momentum` | momentum | ορμή | **ορμή** | `proposed → verified_external` |
| `adam` | Adam | Adam | **Adam** | `proposed → invariant` |
| `adagrad` | AdaGrad | AdaGrad | **AdaGrad** | `proposed → invariant` |
| `rmsprop` | RMSProp | RMSProp | **RMSProp** | `proposed → invariant` |
| `word2vec` | word2vec | word2vec | **word2vec** | `proposed → invariant` |
| `bleu` | BLEU | BLEU | **BLEU** | `proposed → invariant` |
| `neural-ode` | Neural ODE | Neural ODE | **Neural ODE** | `proposed → invariant` |
| `normalizing-flow` | normalizing flow | ροή κανονικοποίησης | **κανονικοποιητική ροή** | `proposed → proposed` |
| `principal-component-analysis` | principal component analysis | ανάλυση κύριων συνιστωσών | **ανάλυση κύριων συνιστωσών** | `proposed → verified_external` |
| `confidence-interval` | confidence interval | διάστημα εμπιστοσύνης | **διάστημα εμπιστοσύνης** | `proposed → verified_external` |
| `hypothesis-testing` | hypothesis testing | έλεγχος υποθέσεων | **έλεγχος υποθέσεων** | `proposed → verified_external` |
| `bootstrap` | bootstrap | bootstrap | **bootstrap** | `proposed → invariant` |
| `central-limit-theorem` | central limit theorem | κεντρικό οριακό θεώρημα | **κεντρικό οριακό θεώρημα** | `proposed → verified_external` |
| `gpu` | GPU | GPU | **GPU** | `proposed → invariant` |
| `probability-mass-function` | probability mass function | συνάρτηση μάζας πιθανότητας | **συνάρτηση μάζας πιθανότητας** | `proposed → verified_external` |
| `cumulative-distribution-function` | cumulative distribution function | αθροιστική συνάρτηση κατανομής | **αθροιστική συνάρτηση κατανομής** | `proposed → verified_external` |
| `conditional-distribution` | conditional distribution | δεσμευμένη κατανομή | **δεσμευμένη κατανομή** | `proposed → verified_external` |
| `log-likelihood` | log-likelihood | λογαριθμική πιθανοφάνεια | **λογαριθμική πιθανοφάνεια** | `proposed → verified_external` |
| `beta-distribution` | Beta distribution | κατανομή Beta | **κατανομή Βήτα** | `proposed → verified_external` |
| `categorical-distribution` | categorical distribution | κατηγορική κατανομή | **κατηγορική κατανομή** | `proposed → verified_external` |
| `exponential-distribution` | exponential distribution | εκθετική κατανομή | **εκθετική κατανομή** | `proposed → verified_external` |
| `uniform-distribution` | uniform distribution | ομοιόμορφη κατανομή | **ομοιόμορφη κατανομή** | `proposed → verified_external` |
| `random-seed` | random seed | φύτρο τυχαίων αριθμών | **τυχαίος σπόρος** | `proposed → proposed` |
| `p-value` | p-value | p-τιμή | **τιμή p** | `proposed → verified_external` |
| `null-hypothesis` | null hypothesis | μηδενική υπόθεση | **μηδενική υπόθεση** | `proposed → verified_external` |
| `evidence-lower-bound` | evidence lower bound | κάτω φράγμα τεκμηρίου | **κάτω φράγμα ένδειξης** | `proposed → proposed` |
| `log-sum-exp` | log-sum-exp | log-sum-exp | **log-sum-exp** | `proposed → invariant` |
| `convex-set` | convex set | κυρτό σύνολο | **κυρτό σύνολο** | `proposed → verified_external` |
| `weight-initialization` | weight initialization | αρχικοποίηση βαρών | **αρχικοποίηση βαρών** | `proposed → verified_external` |
| `supervised-learning` | supervised learning | επιβλεπόμενη μάθηση | **επιβλεπόμενη μάθηση** | `proposed → verified_external` |
| `unsupervised-learning` | unsupervised learning | μη επιβλεπόμενη μάθηση | **μη επιβλεπόμενη μάθηση** | `proposed → verified_external` |
| `prompt` | prompt | prompt | **prompt** | `proposed → invariant` |
| `encoder-decoder` | encoder-decoder | κωδικοποιητής-αποκωδικοποιητής | **κωδικοποιητής-αποκωδικοποιητής** | `proposed → verified_external` |
| `skip-gram` | skip-gram | skip-gram | **skip-gram** | `proposed → invariant` |
| `feature-map` | feature map | χάρτης χαρακτηριστικών | **χάρτης χαρακτηριστικών** | `proposed → verified_external` |
| `data-augmentation` | data augmentation | επαύξηση δεδομένων | **επαύξηση δεδομένων** | `proposed → verified_external` |
| `euler-maruyama` | Euler-Maruyama | Euler-Maruyama | **Euler-Maruyama** | `proposed → invariant` |
| `preconditioner` | preconditioner | προσταθεροποιητής | **προρρυθμιστής** | `proposed → proposed` |
| `adamw` | AdamW | AdamW | **AdamW** | `proposed → invariant` |
| `shampoo` | Shampoo | Shampoo | **Shampoo** | `proposed → invariant` |
| `muon` | Muon | Muon | **Muon** | `proposed → invariant` |
| `lasso` | Lasso | Lasso | **Lasso** | `proposed → invariant` |
| `null-space` | null space | μηδενόχωρος | **μηδενόχωρος** | `proposed → verified_external` |
| `linear-independence` | linear independence | γραμμική ανεξαρτησία | **γραμμική ανεξαρτησία** | `proposed → verified_external` |
| `covariance-matrix` | covariance matrix | πίνακας συνδιακύμανσης | **πίνακας συνδιακύμανσης** | `proposed → verified_external` |
| `broadcasting` | broadcasting | broadcasting | **broadcasting** | `proposed → invariant` |
| `kv-cache` | KV cache | KV cache | **KV cache** | `proposed → invariant` |
| `vision-transformer` | vision transformer | vision transformer | **vision transformer** | `proposed → invariant` |
| `prefill` | prefill | prefill | **prefill** | `proposed → invariant` |
| `roofline` | roofline | roofline | **roofline** | `proposed → invariant` |
| `gelu` | GELU | GELU | **GELU** | `proposed → invariant` |
| `logit` | logit | logit | **logit** | `proposed → invariant` |
| `softplus` | softplus | softplus | **softplus** | `proposed → invariant` |
| `all-reduce` | all-reduce | all-reduce | **all-reduce** | `proposed → invariant` |
| `checkpointing` | checkpointing | checkpointing | **checkpointing** | `proposed → invariant` |
| `soft-actor-critic` | soft actor-critic | soft actor-critic | **soft actor-critic** | `proposed → invariant` |
| `deep-q-network` | deep Q-network | deep Q-network | **deep Q-network** | `proposed → invariant` |
| `proximal-policy-optimization` | proximal policy optimization | proximal policy optimization | **proximal policy optimization** | `proposed → invariant` |
| `bootstrapping` | bootstrapping | bootstrapping | **bootstrapping** | `proposed → invariant` |
| `positive-definite-matrix` | positive definite matrix | θετικά ορισμένος πίνακας | **θετικά ορισμένος πίνακας** | `proposed → verified_external` |
| `symmetric-matrix` | symmetric matrix | συμμετρικός πίνακας | **συμμετρικός πίνακας** | `proposed → verified_external` |
| `diagonal-matrix` | diagonal matrix | διαγώνιος πίνακας | **διαγώνιος πίνακας** | `proposed → verified_external` |
| `orthogonal-matrix` | orthogonal matrix | ορθογώνιος πίνακας | **ορθογώνιος πίνακας** | `proposed → verified_external` |
| `vector-space` | vector space | διανυσματικός χώρος | **διανυσματικός χώρος** | `proposed → verified_external` |
| `subspace` | subspace | υπόχωρος | **υπόχωρος** | `proposed → verified_external` |
| `inner-product` | inner product | εσωτερικό γινόμενο | **εσωτερικό γινόμενο** | `proposed → verified_external` |
| `quadratic-form` | quadratic form | τετραγωνική μορφή | **τετραγωνική μορφή** | `proposed → verified_external` |
| `residual` | residual | κατάλοιπο | **υπόλοιπο** | `proposed → proposed` |
| `orthonormal-basis` | orthonormal basis | ορθοκανονική βάση | **ορθοκανονική βάση** | `proposed → verified_external` |
| `eigendecomposition` | eigendecomposition | ιδιοανάλυση | **ιδιοανάλυση** | `proposed → verified_external` |
| `singular-value` | singular value | ιδιάζουσα τιμή | **ιδιάζουσα τιμή** | `proposed → verified_external` |
| `orthogonal-projection` | orthogonal projection | ορθογώνια προβολή | **ορθογώνια προβολή** | `proposed → verified_external` |
| `euclidean-norm` | Euclidean norm | ευκλείδεια νόρμα | **ευκλείδεια νόρμα** | `proposed → verified_external` |
| `frobenius-norm` | Frobenius norm | νόρμα Frobenius | **νόρμα Frobenius** | `proposed → verified_external` |
| `estimator-variance` | estimator variance | διακύμανση εκτιμήτριας | **διακύμανση εκτιμητή** | `proposed → verified_external` |
| `unbiased-estimator` | unbiased estimator | αμερόληπτη εκτιμήτρια | **αμερόληπτος εκτιμητής** | `proposed → verified_external` |
| `consistent-estimator` | consistent estimator | συνεπής εκτιμήτρια | **συνεπής εκτιμητής** | `proposed → proposed` |
| `maximum-likelihood-estimator` | maximum likelihood estimator | εκτιμήτρια μέγιστης πιθανοφάνειας | **εκτιμητής μέγιστης πιθανοφάνειας** | `proposed → verified_external` |
| `marginal-likelihood` | marginal likelihood | περιθώρια πιθανοφάνεια | **περιθώρια πιθανοφάνεια** | `proposed → proposed` |
| `log-snr` | log-SNR | log-SNR | **log-SNR** | `proposed → invariant` |
| `adaln-zero` | adaLN-Zero | adaLN-Zero | **adaLN-Zero** | `proposed → invariant` |
| `decision-boundary` | decision boundary | σύνορο απόφασης | **όριο απόφασης** | `proposed → proposed` |
| `leaky-relu` | leaky ReLU | leaky ReLU | **leaky ReLU** | `proposed → invariant` |
| `cross-correlation` | cross-correlation | ετεροσυσχέτιση | **ετεροσυσχέτιση** | `proposed → verified_external` |
| `translation-invariance` | translation invariance | αμεταβλητότητα ως προς τη μετατόπιση | **αναλλοίωτο ως προς τη μετατόπιση** | `proposed → proposed` |
| `spatial-invariance` | spatial invariance | χωρική αμεταβλητότητα | **χωρικό αναλλοίωτο** | `proposed → proposed` |
| `dilation` | dilation | διαστολή | **διαστολή** | `proposed → verified_external` |
| `network-in-network` | network in network | Network in Network | **Network in Network** | `proposed → invariant` |
| `image-patch` | image patch | τεμάχιο εικόνας | **τεμάχιο εικόνας** | `proposed → verified_external` |
| `patch-embedding` | patch embedding | ενσωμάτωση τεμαχίων | **ενσωμάτωση τεμαχίων** | `proposed → verified_external` |
| `ground-truth` | ground truth | ground truth | **ground truth** | `proposed → invariant` |
| `single-shot-multibox-detection` | single shot multibox detection | single shot multibox detection | **single shot multibox detection** | `proposed → invariant` |
| `large-language-model` | large language model | μεγάλο γλωσσικό μοντέλο | **μεγάλο γλωσσικό μοντέλο** | `proposed → verified_external` |
| `marginal-probability` | marginal probability | περιθώρια πιθανότητα | **περιθώρια πιθανότητα** | `proposed → proposed` |
| `aleatoric-uncertainty` | aleatoric uncertainty | αλεατορική αβεβαιότητα | **τυχαία αβεβαιότητα** | `proposed → proposed` |
| `ddpm` | DDPM | DDPM | **DDPM** | `proposed → invariant` |
| `ddim` | DDIM | DDIM | **DDIM** | `proposed → invariant` |
| `diffusion-transformer` | diffusion transformer | diffusion transformer | **diffusion transformer** | `proposed → invariant` |
| `bottleneck` | bottleneck | bottleneck | **bottleneck** | `proposed → invariant` |
| `frechet-inception-distance` | Fréchet Inception Distance | Fréchet Inception Distance | **Fréchet Inception Distance** | `proposed → invariant` |
| `wasserstein-gan` | Wasserstein GAN | Wasserstein GAN | **Wasserstein GAN** | `proposed → invariant` |
| `preconditioning` | preconditioning | προσταθεροποίηση | **προρρύθμιση** | `proposed → proposed` |
| `cholesky-decomposition` | Cholesky decomposition | ανάλυση Cholesky | **ανάλυση Cholesky** | `proposed → verified_external` |
| `log-marginal-likelihood` | log marginal likelihood | λογαριθμική περιθώρια πιθανοφάνεια | **λογαριθμική περιθώρια πιθανοφάνεια** | `proposed → proposed` |
| `hyperband` | Hyperband | Hyperband | **Hyperband** | `proposed → invariant` |
| `information-bottleneck` | information bottleneck | information bottleneck | **information bottleneck** | `proposed → invariant` |
| `infonce` | InfoNCE | InfoNCE | **InfoNCE** | `proposed → invariant` |
| `continuous-normalizing-flow` | continuous normalizing flow | συνεχής ροή κανονικοποίησης | **συνεχής κανονικοποιητική ροή** | `proposed → proposed` |
| `rmsnorm` | RMSNorm | RMSNorm | **RMSNorm** | `proposed → invariant` |
| `alibi` | ALiBi | ALiBi | **ALiBi** | `proposed → invariant` |
| `all-gather` | all-gather | all-gather | **all-gather** | `proposed → invariant` |
| `reduce-scatter` | reduce-scatter | reduce-scatter | **reduce-scatter** | `proposed → invariant` |
| `reflow` | Reflow | Reflow | **Reflow** | `proposed → invariant` |
| `stop-gradient` | stop-gradient | stop-gradient | **stop-gradient** | `proposed → invariant` |
| `mamba` | Mamba | Mamba | **Mamba** | `proposed → invariant` |
| `patch` | patch | τεμάχιο | **τεμάχιο** | `proposed → verified_external` |
| `element` | entry | *(unresolved)* | **στοιχείο** | `unresolved → verified_external` |
| `edge-map` | edge map | *(unresolved)* | **χάρτης ακμών** | `unresolved → verified_external` |
| `flatten` | flatten | *(unresolved)* | **ισοπέδωση** | `unresolved → proposed` |
| `banded-matrix` | banded matrix | *(unresolved)* | **ταινιωτός πίνακας** | `unresolved → proposed` |
| `built-in` | built-in | *(unresolved)* | **ενσωματωμένος** | `unresolved → proposed` |
| `deep-learning` | deep learning | *(unresolved)* | **βαθιά μάθηση** | `unresolved → verified_external` |
| `machine-learning` | machine learning | *(unresolved)* | **μηχανική μάθηση** | `unresolved → verified_external` |
| `array` | array | *(unresolved)* | **πίνακας** | `unresolved → verified_external` |
| `optimizer` | optimizer | *(unresolved)* | **βελτιστοποιητής** | `unresolved → verified_external` |
| `post-training` | post-training | *(unresolved)* | **μετα-εκπαίδευση** | `unresolved → proposed` |
| `standard-normal-distribution` | standard normal distribution | *(unresolved)* | **τυπική κανονική κατανομή** | `unresolved → verified_external` |
