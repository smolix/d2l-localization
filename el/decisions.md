# Decisions log: Ελληνικά (el)

Binding like a verified glossary entry (TRANSLATING.md §7). The lexicon below has one line per English term and sense, `- english / variant (sense) → term — note`; a work file shows only the lines whose English occurs in its unit. `l10n apply` appends a section per unit after the lexicon; each chapter's editorial pass folds them in with `bin/l10n fold el <lines>` (DESIGN.md §5).

## Lexicon

<!-- l10n:lexicon -->
- abstention / abstain → αποχή / απέχω — η αποχή από πρόβλεψη (στη θεωρία αποφάσεων)
- abstraction (software) → αφαίρεση — η αφαίρεση, οι αφαιρέσεις
- adjoint (reverse-mode AD) → συζυγής (παράγωγος / μεταβλητή / διάνυσμα) — συζυγής παράγωγος (βαθμωτή), συζυγής μεταβλητή, συζυγές διάνυσμα εξόδου
- Advanced (book part) → Προχωρημένα θέματα — τα Προχωρημένα θέματα· τίτλος μέρους του βιβλίου (el/strings.yml)
- adversarial distribution → αντιπαραθετική κατανομή — η αντιπαραθετική κατανομή
- affine → αφινικός — αφινική ευθεία, αφινική απεικόνιση
- agentic AI → πρακτορική τεχνητή νοημοσύνη — η πρακτορική τεχνητή νοημοσύνη (με επεξήγηση agentic AI στην πρώτη εμφάνιση)
- aleatoric uncertainty → τυχαία αβεβαιότητα — η τυχαία αβεβαιότητα (σε αντιδιαστολή με την επιστημική αβεβαιότητα· αντί «αλεατορική»)
- align / right-align (broadcasting shapes) → στοίχιση / δεξιά στοίχιση — η στοίχιση σχημάτων (διαφορετική από την ευθυγράμμιση LLM = alignment)
- alignment (LLM / human preferences) → ευθυγράμμιση — η ευθυγράμμιση (διαφορετική από τη στοίχιση ακολουθιών)
- antiderivative → αρχική συνάρτηση — η αρχική συνάρτηση (αόριστο ολοκλήρωμα)
- array → πίνακας — για πίνακες NumPy/τανυστών· γράφουμε «πίνακας τιμών» για table όταν συνυπάρχουν
- Attic (book part) → Σοφίτα — η Σοφίτα· τίτλος μέρους του βιβλίου
- AUC → AUC — η AUC, των AUC (από το «περιοχή», χωρίς -s στον πληθυντικό· el/style.md §5.2)
- augmented design matrix → επαυξημένος πίνακας σχεδιασμού — ο επαυξημένος πίνακας σχεδιασμού
- autograd → autograd — το autograd (ουδέτερο, αμετάβλητο· el/style.md §5.2)
- automatic speech recognition → αυτόματη αναγνώριση ομιλίας — η αυτόματη αναγνώριση ομιλίας
- autoregressive → αυτοπαλίνδρομος — αυτοπαλίνδρομη γλωσσική μοντελοποίηση, αυτοπαλίνδρομο μοντέλο
- backend → backend — το backend, τα backends (el/style.md §5.2· όχι υπόβαθρο, που είναι το background)
- banded matrix → ταινιωτός πίνακας — όρος αριθμητικής γραμμικής άλγεβρας (εναλλ. ζωνικός πίνακας)
- base model → βασικό μοντέλο — το βασικό μοντέλο
- base-rate neglect → παραμέληση του βασικού ποσοστού — η παραμέληση του βασικού ποσοστού
- baseline (model) → μοντέλο αναφοράς — το μοντέλο αναφοράς (π.χ. γραμμικό μοντέλο αναφοράς· διακρίνεται από το κριτήριο αναφοράς = benchmark και το βασικό μοντέλο = base model)
- Basics (book part) → Βασικές αρχές — οι Βασικές αρχές· τίτλος μέρους του βιβλίου (el/strings.yml)
- BatchNorm → BatchNorm — το BatchNorm (ουδέτερο, από το «επίπεδο», αμετάβλητο· el/style.md §5.2)
- benchmark → κριτήριο αναφοράς — το κριτήριο αναφοράς
- bias-variance trade-off → αντιστάθμιση μεροληψίας–διακύμανσης — el/style.md §14
- bin (calibration / histogram) → κάδος — ο κάδος, οι κάδοι βεβαιότητας / αξιοπιστίας (διακρίνεται από το διάστημα = interval και την κλάση = class)
- boilerplate → τυποποιημένος κώδικας — ο τυποποιημένος κώδικας (διαφορετικό από τυπικός = standard)
- Bradley–Terry model → μοντέλο Bradley–Terry — το μοντέλο Bradley–Terry (el/style.md §5.3, §8)
- browser → φυλλομετρητής — ο φυλλομετρητής (el/strings.yml)
- built-in → ενσωματωμένος
- by default → από προεπιλογή — σε API και λογισμικό (όχι «εξ ορισμού», που σημαίνει by definition)
- calculus → απειροστικός λογισμός — ο απειροστικός λογισμός
- calibration / calibrated → βαθμονόμηση / βαθμονομημένος — η βαθμονόμηση πιθανοτήτων, βαθμονομημένη πιθανότητα
- cardinality → πληθάριθμος — ο πληθάριθμος συνόλου
- catastrophic cancellation → καταστροφική ακύρωση — η καταστροφική ακύρωση (ακύρωση κατά την αφαίρεση)
- Cauchy–Schwarz inequality → ανισότητα Cauchy–Schwarz — η ανισότητα Cauchy–Schwarz (χωρίς κενά γύρω από την παύλα)
- censored (statistics) → λογοκριμένος — λογοκριμένη ανατροφοδότηση (διαφορετικό από περικομμένος = truncated)
- centering → κεντράρισμα — το κεντράρισμα (αφαίρεση μέσης τιμής)
- central difference → κεντρική διαφορά — η κεντρική διαφορά
- channel-first / channel-last → διάταξη channel-first / διάταξη channel-last — λατινικοί προσδιοριστικοί όροι μετά το «διάταξη» (el/style.md §5.3), όπως στο «κωδικοποίηση one-hot»
- Chebyshev's inequality → ανισότητα Chebyshev — η ανισότητα Chebyshev (el/style.md §5.3, §8)
- checkpoint → checkpoint — το checkpoint, τα checkpoints (ουδέτερο, σε συμφωνία με το checkpointing στο el/style.md §5.2· αποφεύγεται σύγχυση με το «έλεγχος» = test)
- clamp (values) → περιορίζω / περιορισμός — περιορισμός τιμών σε διάστημα (διαφορετικό από ψαλιδισμός κλίσεων = gradient clipping και αποκοπή = truncation)
- classifier → ταξινομητής — ο ταξινομητής (γραμμικός/νευρωνικός ταξινομητής)
- classifier two-sample test → έλεγχος δύο δειγμάτων με ταξινομητή — ο έλεγχος δύο δειγμάτων με ταξινομητή
- classifier-free guidance → καθοδήγηση χωρίς ταξινομητή — η καθοδήγηση χωρίς ταξινομητή
- closed form → κλειστή μορφή — σε κλειστή μορφή, λύση κλειστής μορφής
- cloud → cloud — το cloud (περιβάλλον cloud, στο cloud· el/style.md §5.2)
- cluster → συστάδα — η συστάδα
- clustering → συσταδοποίηση — η συσταδοποίηση
- co-adaptation → συμπροσαρμογή — η συμπροσαρμογή κρυφών μονάδων (με επεξήγηση co-adaptation στην πρώτη εμφάνιση)
- collinear / collinearity → συγγραμμικός / συγγραμμικότητα — η συγγραμμικότητα, σχεδόν συγγραμμικά χαρακτηριστικά (και πολυσυγγραμμικότητα για multicollinearity)
- column vector → διάνυσμα στήλης — το διάνυσμα στήλης (και «διάνυσμα γραμμής» για row vector)
- component (of a vector) → συνιστώσα — η συνιστώσα, οι συνιστώσες
- concept shift → μετατόπιση εννοιών — η μετατόπιση εννοιών (παράλληλα προς μετατόπιση συμμεταβλητών / μετατόπιση ετικετών)
- conditioning (numerical / matrix) → κατάσταση / αριθμητική κατάσταση — η κατάσταση του μεγέθους βήματος, η αριθμητική κατάσταση πίνακα (σε αντιστοιχία με το κακής κατάστασης = ill-conditioned· διακρίνεται από τη δέσμευση = probabilistic conditioning)
- conditioning (probability) → δέσμευση — η δέσμευση
- confidence (of a prediction) → βεβαιότητα — η βεβαιότητα πρόβλεψης $\hat{p}$ (διακρίνεται από το διάστημα εμπιστοσύνης = confidence interval)
- constant predictor → σταθερό μοντέλο πρόβλεψης — το σταθερό μοντέλο πρόβλεψης
- contiguous → συνεχόμενος — συνεχόμενος πίνακας / buffer στη μνήμη
- contract (API / class) → σύμβαση — η σύμβαση της βασικής κλάσης Module (όχι συμβόλαιο)
- control flow → ροή ελέγχου — η ροή ελέγχου (δυναμική ροή ελέγχου = dynamic control flow)
- convex hull → κυρτό περίβλημα — το κυρτό περίβλημα, τα κυρτά περιβλήματα
- corpus → σώμα κειμένων — το σώμα κειμένων, τα σώματα κειμένων
- cost-sensitive → ευαίσθητος στο κόστος — κατώφλια απόφασης ευαίσθητα στο κόστος, αξιολόγηση ευαίσθητη στο κόστος
- covariate → συμμεταβλητή — η συμμεταβλητή
- Cramér–Rao bound → φράγμα Cramér–Rao — το φράγμα Cramér–Rao (el/style.md §5.3, §8)
- credit assignment → ανάθεση πίστωσης — η ανάθεση πίστωσης
- cross term → μικτός όρος — ο μικτός όρος σε αλγεβρικό ανάπτυγμα
- cross-polytope → διασταυρούμενο πολύτοπο — το διασταυρούμενο πολύτοπο (σφαίρα $\ell_1$)
- DAG → DAG — ο DAG, οι DAG (από το «γράφος», χωρίς -s στον πληθυντικό)
- damp / damping → αποσβένω / απόσβεση — απόσβεση ανεπαρκώς προσδιορισμένων κατευθύνσεων (διαφορετικό από decay = εξασθένηση)
- data curation → επιμέλεια δεδομένων — η επιμέλεια δεδομένων
- data leakage → διαρροή δεδομένων — η διαρροή δεδομένων
- data point → σημείο δεδομένων — το σημείο δεδομένων
- DataFrame → DataFrame — το DataFrame, τα DataFrames (el/style.md §5.2)
- dead ReLU / dead ReLU unit → νεκρή ReLU / νεκρή μονάδα ReLU — η νεκρή ReLU, η νεκρή μονάδα ReLU
- decision boundary → όριο απόφασης — το όριο απόφασης
- decision region → περιοχή απόφασης — η περιοχή απόφασης (σε αντιστοιχία με το όριο απόφασης = decision boundary)
- decorator (Python) → διακοσμητής — ο διακοσμητής
- decouple / decoupled (weight decay) → αποσύζευξη / αποσυζευγμένος — αποσύζευξη της εξασθένησης βαρών (διαφορετικό από detach = αποσυνδέω)
- deep learning → βαθιά μάθηση — η βαθιά μάθηση (el/style.md §5.4, §13.13)
- deferred initializer → αναβαλλόμενος αρχικοποιητής — ο αναβαλλόμενος αρχικοποιητής
- delta update rule → κανόνας ενημέρωσης δέλτα — ο κανόνας ενημέρωσης δέλτα
- derive / derivation → εξάγω / εξαγωγή — εξάγουμε, εξαγάγαμε, εξαγωγή· ποτέ παράγω/παραγωγή (el/style.md §5.4, §14)
- design matrix → πίνακας σχεδιασμού — ο πίνακας σχεδιασμού
- detach / detaching (computational graph) → αποσυνδέω / αποσύνδεση — αποσυνδεδεμένος (detached), συνδεδεμένος (attached)
- deterministic → ντετερμινιστικός — ντετερμινιστική εκτέλεση / σταθερά / δίκτυο (ενιαία αντί «αιτιοκρατικός»)
- dichotomy (VC theory) → διχοτομία — η διχοτομία, οι διχοτομίες
- difference quotient → πηλίκο διαφορών — το πηλίκο διαφορών
- differential calculus → διαφορικός λογισμός — ο διαφορικός λογισμός
- differential entropy → διαφορική εντροπία — η διαφορική εντροπία
- diffusion model → μοντέλο διάχυσης — το μοντέλο διάχυσης
- dimension → διάσταση — η διάσταση, οι διαστάσεις
- dimensionality → διαστατικότητα — η διαστατικότητα
- domain classifier → ταξινομητής τομέα — ο ταξινομητής τομέα
- downcast / downcasting → υποβιβασμός τύπου — υποβιβασμός τύπου δεδομένων (π.χ. float64 σε float32)
- dummy variable → ψευδομεταβλητή — η ψευδομεταβλητή
- eager (allocation / layer) → άμεσος — άμεσο επίπεδο, άμεσα σχήματα, άμεσα (eagerly), σε αντιστοιχία με το άμεση εκτέλεση (eager execution)
- eager execution / eager mode → άμεση εκτέλεση — η άμεση εκτέλεση (σε αντιδιαστολή με τη μεταγλώττιση γράφου/JIT)
- edge detection → ανίχνευση ακμών — el/style.md §9
- edge map → χάρτης ακμών — el/style.md §3
- effective capacity → ενεργή χωρητικότητα — η ενεργή χωρητικότητα μοντέλου (el/style.md §10.1: effective → ενεργός)
- effective number of parameters → ενεργό πλήθος παραμέτρων — το ενεργό πλήθος παραμέτρων $\textrm{df}(\lambda)$
- effective receptive field → ενεργό υποδεκτικό πεδίο — el/style.md §10.1, §14
- eigenbasis → ιδιοβάση — η ιδιοβάση (ορθοκανονική ιδιοβάση)
- eigendirection → ιδιοκατεύθυνση — η ιδιοκατεύθυνση
- eigenspectrum → φάσμα ιδιοτιμών — το φάσμα ιδιοτιμών
- element / entry → στοιχείο — το στοιχείο πίνακα, διανύσματος ή τανυστή
- elementwise → κατά στοιχείο — πράξεις κατά στοιχείο, γινόμενο κατά στοιχείο
- empirical error → εμπειρικό σφάλμα — το εμπειρικό σφάλμα
- ensemble (ML) → σύνολο μοντέλων — το σύνολο μοντέλων, τα σύνολα μοντέλων
- error → σφάλμα — το σφάλμα
- error bar → ράβδος σφάλματος — η ράβδος σφάλματος, οι ράβδοι σφάλματος
- error rate → ποσοστό σφάλματος — το ποσοστό σφάλματος (σε αντιδιαστολή με την ορθότητα = accuracy)
- estimator → εκτιμητής — ο εκτιμητής (αμερόληπτος εκτιμητής = unbiased estimator)
- event (probability) → ενδεχόμενο — το ενδεχόμενο
- evidence (Bayesian) → ένδειξη — η ένδειξη, οι ενδείξεις
- excess loss → πλεονάζουσα απώλεια — η πλεονάζουσα απώλεια (απώλεια πάνω από το κατώφλι θορύβου)
- exclusive-OR / XOR → αποκλειστικό Ή / XOR — το αποκλειστικό Ή (XOR)
- explaining away → αποδυνάμωση εναλλακτικής εξήγησης — η αποδυνάμωση εναλλακτικής εξήγησης
- exploitation (RL) → εκμετάλλευση — εξερεύνηση–εκμετάλλευση (exploration–exploitation)
- expressive power → εκφραστική ισχύς — η εκφραστική ισχύς (el/style.md §10.1: power → ισχύς)
- f-divergence → f-απόκλιση — η f-απόκλιση
- false alarm / false-alarm rate → ψευδής συναγερμός / ποσοστό ψευδών συναγερμών — ο ψευδής συναγερμός, το ποσοστό ψευδών συναγερμών
- false-positive rate / FPR → ποσοστό ψευδώς θετικών — το ποσοστό ψευδώς θετικών (σε αντιστοιχία με το ποσοστό αληθώς θετικών = true-positive rate)
- fan-in / fan-out → fan-in / fan-out — το fan-in, το fan-out (ουδέτερα, σε λατινική γραφή· el/style.md §5.2)
- feature scaling → κλιμάκωση χαρακτηριστικών — η κλιμάκωση χαρακτηριστικών
- feature selection → επιλογή χαρακτηριστικών — η επιλογή χαρακτηριστικών
- feedback loop → βρόχος ανατροφοδότησης — ο βρόχος ανατροφοδότησης
- feedthrough term → όρος απευθείας διέλευσης — σε μοντέλα χώρου καταστάσεων
- fit (statistics / preprocessing) → προσαρμόζω / προσαρμογή — προσαρμογή στατιστικών προεπεξεργασίας στο σύνολο εκπαίδευσης
- flatten → ισοπεδώνω / ισοπέδωση — ισοπεδωμένος (el/style.md §5.4, §14)
- flipped kernel → ανακλασμένος πυρήνας — el/style.md §10.1, §14 (όχι ανεστραμμένος ή ανάστροφος)
- FLOP / FLOPs → FLOP — το FLOP, τα FLOP (ακρωνύμιο, χωρίς -s στον πληθυντικό· el/style.md §5.2)
- flow model → μοντέλο ροής — το μοντέλο ροής
- fluctuation (sampling) → κύμανση — η κύμανση, οι δειγματοληπτικές κυμάνσεις (ώστε η «διακύμανση» να παραμένει αποκλειστικά για το variance)
- fold (cross-validation) → πτυχή — η πτυχή (διασταυρούμενη επικύρωση K πτυχών)· διακρίνεται από το «τμήμα» (slice) και το «μέρος» (panel)
- forward difference → εμπρόσθια διαφορά — η εμπρόσθια διαφορά
- foundation model → θεμελιώδες μοντέλο — το θεμελιώδες μοντέλο
- full-batch gradient descent → κατάβαση κλίσης πλήρους παρτίδας — η κατάβαση κλίσης πλήρους παρτίδας
- fully connected → πλήρως συνδεδεμένος — πλήρως συνδεδεμένο δίκτυο / επίπεδο
- fused (operation / loss) → συγχωνευμένος — συγχωνευμένη απώλεια, συγχωνευμένο LogSumExp
- gate (neural network) → πύλη — η πύλη (πύλη ReLU, πολλαπλασιαστικές πύλες στα LSTM/GRU)
- gather (tensor operation) → gather — η λειτουργία gather (ρήμα: συγκεντρώνω)
- gating → μηχανισμός πυλών — μηχανισμοί πυλών (ή πύλες, σε LSTM, SwiGLU)
- generative adversarial network / GAN → παραγωγικό ανταγωνιστικό δίκτυο — πληθ. παραγωγικά ανταγωνιστικά δίκτυα (GAN)
- generator / data generator (Python / data) → γεννήτρια / γεννήτρια δεδομένων — η γεννήτρια (σε αντιδιαστολή με τον γεννήτορα GAN· el/style.md §10.1)
- Gibbs' inequality → ανισότητα Gibbs — η ανισότητα Gibbs (el/style.md §5.3, §8)
- GPU memory → μνήμη GPU — el/style.md §5.3
- gradient tape → ταινία κλίσεων — η ταινία κλίσεων (το αντικείμενο `t` ως η ταινία `t`)
- gradient-boosted decision trees → δέντρα απόφασης με ενίσχυση κλίσης — τα δέντρα απόφασης με ενίσχυση κλίσης
- grayscale → σε κλίμακα του γκρι — εικόνες σε κλίμακα του γκρι
- grokking → grokking — το grokking (ουδέτερο, σε λατινική γραφή· el/style.md §5.2)
- Gumbel distribution → κατανομή Gumbel — η κατανομή Gumbel (el/style.md §5.3, §8)
- Gumbel-max trick → τέχνασμα Gumbel-max — το τέχνασμα Gumbel-max
- halfspace → ημιχώρος — ο γραμμικός ημιχώρος (halfplane → ημιεπίπεδο)
- hard assignment / soft assignment → σκληρή ανάθεση / μαλακή ανάθεση — η σκληρή ανάθεση, οι μαλακές αναθέσεις
- head (output layer) → κεφαλή — η κεφαλή (κεφαλή πολλαπλών logits)
- heatmap → χάρτης θερμότητας — ο χάρτης θερμότητας
- held-out (fold / set / example) → παρακρατημένος — παρακρατημένη πτυχή, παρακρατημένο σύνολο ελέγχου (για held-out data το γλωσσάριο προτιμά «δεδομένα εκτός εκπαίδευσης»)
- Hessian–vector product → γινόμενο εσσιανού–διανύσματος — το γινόμενο εσσιανού–διανύσματος
- hinge (ReLU / piecewise linear) → άρθρωση — η άρθρωση (άρθρωση ReLU· διακρίνεται από την απώλεια hinge)
- homoscedastic → ομοσκεδαστικός — ομοσκεδαστικός γκαουσιανός θόρυβος
- Image Models (book part) → Μοντέλα εικόνας — τα Μοντέλα εικόνας· τίτλος μέρους του βιβλίου
- immutable → αμετάβλητος — αμετάβλητος τανυστής/πίνακας
- implement → υλοποιώ — υλοποίηση (el/style.md §5.4)
- importance weighting / importance-weighted → στάθμιση σπουδαιότητας / με στάθμιση σπουδαιότητας — η στάθμιση σπουδαιότητας, σταθμισμένος κατά σπουδαιότητα (σε συμφωνία με βάρος σπουδαιότητας = importance weight και δειγματοληψία σπουδαιότητας = importance sampling· η «σημαντικότητα» κρατιέται για το statistical significance)
- imputation / impute → καταλογισμός / καταλογίζω — ο καταλογισμός (στατιστικός όρος, διακρίνεται από τη συμπλήρωση = padding)
- in-place → επιτόπου — μονολεκτικά (el/style.md §2)· επιτόπου ενημέρωση / τροποποίηση
- index (position) → δείκτης — ο δείκτης σε πίνακα ή ακολουθία
- indexing → δεικτοδότηση — η δεικτοδότηση (ακέραια δεικτοδότηση, δεικτοδότηση με λογική μάσκα)
- indicator function → δείκτρια συνάρτηση — η δείκτρια συνάρτηση
- inference (model execution) → συμπερασμός — ο συμπερασμός (el/style.md §10.1)
- inference (statistics) → συμπερασματολογία — η στατιστική συμπερασματολογία (el/style.md §10.1)
- informative missingness → πληροφοριακή έλλειψη τιμών — η πληροφοριακή έλλειψη τιμών (κατ' αναλογία με τον δείκτη έλλειψης τιμών = missingness indicator)
- instance (data example) → στιγμιότυπο — το στιγμιότυπο
- integral calculus → ολοκληρωτικός λογισμός — ο ολοκληρωτικός λογισμός
- interpolator → λύση παρεμβολής / συνάρτηση παρεμβολής — η λύση παρεμβολής (σε γραμμικά συστήματα), η συνάρτηση παρεμβολής (σε κλάσεις υποθέσεων)
- interpretability → ερμηνευσιμότητα — η ερμηνευσιμότητα
- invariant (verification property) → αναλλοίωτη ιδιότητα — η αναλλοίωτη ιδιότητα, οι αναλλοίωτες ιδιότητες (διακρίνεται από το αναλλοίωτο = invariance)
- irreducible (noise / error / loss) → μη αναγώγιμος — μη αναγώγιμος θόρυβος, μη αναγώγιμο κατώφλι θορύβου / απώλειας
- iterable → επαναλήψιμο αντικείμενο — το επαναλήψιμο αντικείμενο
- iterate (optimization) → επαναληπτική προσέγγιση — η επαναληπτική προσέγγιση $\mathbf{w}_t$
- iterator → επαναλήπτης — ο επαναλήπτης
- Jacobian–vector product / JVP → γινόμενο ιακωβιανού–διανύσματος — το γινόμενο ιακωβιανού–διανύσματος (ακρωνύμιο JVP, χωρίς -s στον πληθυντικό)
- JIT compilation → μεταγλώττιση JIT — η μεταγλώττιση JIT (el/style.md §5.3)
- K-fold cross-validation → διασταυρούμενη επικύρωση K πτυχών — η διασταυρούμενη επικύρωση K πτυχών
- kernel method → μέθοδος πυρήνων — οι μέθοδοι πυρήνων (διαφορετικό από τον πυρήνα συνέλιξης)
- knot / joint (polyline / spline) → κόμβος — ο κόμβος (εσωτερικός κόμβος πολυγωνικής γραμμής)
- Kullback–Leibler divergence / KL divergence → απόκλιση Kullback–Leibler — απόκλιση KL
- labeling (assignment of labels) → ετικετοποίηση — η ετικετοποίηση, οι ετικετοποιήσεις
- Language Models (book part) → Γλωσσικά μοντέλα — τα Γλωσσικά μοντέλα· τίτλος μέρους του βιβλίου (el/strings.yml)
- Laplacian → λαπλασιανή — η λαπλασιανή βαθμωτής συνάρτησης
- lazy (initialization / shape inference) → οκνηρός — οκνηρό επίπεδο, οκνηρή συναγωγή σχήματος, οκνηρά (lazily)
- leaf tensor → τανυστής-φύλλο — ο τανυστής-φύλλο
- learning algorithm → αλγόριθμος μάθησης — ο αλγόριθμος μάθησης
- learning-rate scheduler → προγραμματιστής ρυθμού μάθησης — ο προγραμματιστής ρυθμού μάθησης (συμπληρώνει το πρόγραμμα ρυθμού μάθησης = learning-rate schedule)
- leave-one-out (cross-validation) → εξαίρεση ενός — η διασταυρούμενη επικύρωση εξαίρεσης ενός (leave-one-out)
- level curve / contour → καμπύλη στάθμης — η καμπύλη στάθμης
- level set → σύνολο στάθμης — το σύνολο στάθμης
- lifted (points / feature map) → ανυψωμένος — ανυψωμένα σημεία, ανυψωμένος χάρτης χαρακτηριστικών (διακρίνεται από το επαυξημένος = augmented)
- linear collapse → γραμμική κατάρρευση — η γραμμική κατάρρευση
- linearly separable → γραμμικά διαχωρίσιμος — γραμμικά διαχωρίσιμο σύνολο δεδομένων
- locally connected layer → τοπικά συνδεδεμένο επίπεδο
- lock file → αρχείο κλειδώματος — το αρχείο κλειδώματος (el/strings.yml)
- LogSumExp trick → τέχνασμα LogSumExp — το τέχνασμα LogSumExp
- MAC → MAC — το MAC, οι πράξεις MAC (ακρωνύμιο, χωρίς -s στον πληθυντικό· el/style.md §5.2)
- machine epsilon → έψιλον μηχανής — το έψιλον μηχανής
- machine learning → μηχανική μάθηση — η μηχανική μάθηση (el/style.md §5.4, §13.13)
- majority vote → πλειοψηφική ψήφος — η πλειοψηφική ψήφος
- Manhattan distance → απόσταση Manhattan — η απόσταση Manhattan
- mantissa → σημαντικό — το σημαντικό (bits σημαντικού)
- marginalization → περιθωριοποίηση — η περιθωριοποίηση
- Mathematics for Deep Learning (book part) → Μαθηματικά για τη βαθιά μάθηση — τα Μαθηματικά για τη βαθιά μάθηση· τίτλος μέρους του βιβλίου (el/strings.yml)
- mean square → μέσο τετράγωνο — το μέσο τετράγωνο (διακρίνεται από τη ροπή δεύτερης τάξης = second moment και τη διακύμανση = variance)
- memorization / memorize → απομνημόνευση / απομνημονεύω — η απομνημόνευση τυχαίων ετικετών (σε συμφωνία με μοντέλο απομνημόνευσης = memorizer)
- memorizer → μοντέλο απομνημόνευσης — το μοντέλο απομνημόνευσης (lookup-table memorizer → μοντέλο απομνημόνευσης με πίνακα αναζήτησης)
- memory → μνήμη — η μνήμη (υπολογιστή ή μοντέλου)
- memory aliasing → aliasing μνήμης — το aliasing μνήμης· όρος συστημάτων/μνήμης, διαφορετικός από την αναδίπλωση σήματος
- metric (evaluation) → μετρική — η μετρική, οι μετρικές
- micro-batch → μικρο-παρτίδα — η μικρο-παρτίδα (κατ' αναλογία προς τη μίνι-παρτίδα)
- minibatch stochastic gradient descent / minibatch SGD → στοχαστική κατάβαση κλίσης με μίνι-παρτίδες / SGD με μίνι-παρτίδες — ενιαία μορφή με το γλωσσάριο (κατάβαση κλίσης με μίνι-παρτίδες)· όχι «SGD μίνι-παρτίδας/μίνι-παρτίδων»
- minimax → minimax — παίγνιο minimax
- miscalibration → κακή βαθμονόμηση — η κακή βαθμονόμηση
- missingness indicator → δείκτης έλλειψης τιμών — ο δείκτης έλλειψης τιμών (πληθ. δείκτες έλλειψης τιμών)
- misspecified (model) → εσφαλμένα προδιαγεγραμμένος / με εσφαλμένη προδιαγραφή — εσφαλμένη προδιαγραφή μοντέλου
- modality → τροπικότητα — η τροπικότητα (ήχος, ομιλία, εικόνα, κείμενο)
- model class → κλάση μοντέλων — η κλάση μοντέλων (διακρίνεται από την «οικογένεια μοντέλων» για model family)
- model family → οικογένεια μοντέλων — η οικογένεια μοντέλων
- modular arithmetic / modular addition → αριθμητική modulo / πρόσθεση modulo — αριθμητική modulo, πρόσθεση modulo
- module (nn.Module) → module — το module, τα modules (όχι μονάδα, που είναι το unit· el/style.md §10.1, §14)
- monomial → μονώνυμο — το μονώνυμο
- monotonicity → μονοτονία — η μονοτονία (μονότονος)
- MSE → MSE — το MSE (ουδέτερο, από το «μέσο τετραγωνικό σφάλμα», χωρίς -s στον πληθυντικό)
- multinomial distribution → πολυωνυμική κατανομή — η πολυωνυμική κατανομή
- multinomial logistic regression → πολυωνυμική λογιστική παλινδρόμηση — η πολυωνυμική λογιστική παλινδρόμηση
- multiply-add → πράξη πολλαπλασιασμού–πρόσθεσης — οι πράξεις πολλαπλασιασμού–πρόσθεσης
- mutable → μεταβλητός — μεταβλητός τανυστής, μεταβλητό δοχείο
- namespace → χώρος ονομάτων — ο χώρος ονομάτων
- nat (information unit) → nat — το nat, τα nats (μονάδα πληροφορίας με φυσικό λογάριθμο, όπως bit/bits)
- natural language processing → επεξεργασία φυσικής γλώσσας — η επεξεργασία φυσικής γλώσσας
- no free lunch theorem → θεώρημα «δεν υπάρχει δωρεάν γεύμα» — το θεώρημα «δεν υπάρχει δωρεάν γεύμα» (με επεξήγηση no free lunch theorem στην πρώτη εμφάνιση)
- noise floor / loss floor → κατώφλι θορύβου / κατώφλι απώλειας — το κατώφλι θορύβου, το κατώφλι απώλειας (ενιαίο σε όλο το κεφάλαιο· όχι «κατώτατο όριο θορύβου»)
- norm ball → σφαίρα νόρμας — η σφαίρα νόρμας
- notation → συμβολισμός — ο συμβολισμός
- nuisance variable → οχληρή μεταβλητή — η οχληρή μεταβλητή
- object-oriented → αντικειμενοστρεφής — αντικειμενοστρεφής σχεδιασμός (όχι αντικειμενοστραφής)
- offset / shift → μετατόπιση — η μετατόπιση
- one-hot vector / one-hot label → διάνυσμα one-hot / ετικέτα one-hot — el/style.md §5.3
- one-vs-rest → ένα προς όλους — ημιχώρος / ταξινομητής ένα προς όλους (με επεξήγηση one-vs-rest στην πρώτη εμφάνιση)
- optimizer → βελτιστοποιητής — ο βελτιστοποιητής (el/style.md §5.3)
- oracle (parameters / benchmark) → oracle — οι παράμετροι oracle, το κατώφλι oracle (el/style.md §5.2)
- order (of a tensor) → τάξη — η τάξη τανυστή (ndim)· διαφορετική από τη διαστατικότητα (dimensionality) διανύσματος
- ordinal regression → τακτική παλινδρόμηση — η τακτική παλινδρόμηση
- out-of-fold → εκτός πτυχής — κωδικοποίηση εκτός πτυχής (αντίθετα προς εντός δείγματος = in-sample)
- overconfidence / underconfidence → υπερβολική βεβαιότητα / ανεπαρκής βεβαιότητα — μοντέλο με υπερβολική / ανεπαρκή βεβαιότητα
- overparameterized / overparameterization → υπερπαραμετροποιημένος / υπερπαραμετροποίηση — υπερπαραμετροποιημένο δίκτυο / MLP (και υποπαραμετροποιημένος για underparameterized)
- override (method) → επαναορισμός / επαναορίζω — ο επαναορισμός μεθόδου υποκλάσης
- paired comparison → σύγκριση κατά ζεύγη — η σύγκριση κατά ζεύγη, αξιολόγηση κατά ζεύγη
- panel (of a figure) → μέρος — το μέρος (a), (b), (c) (el/style.md §8, §14)
- partial observability → μερική παρατηρησιμότητα — η μερική παρατηρησιμότητα
- partition sum → άθροισμα επιμερισμού — το άθροισμα επιμερισμού (παρονομαστής του softmax)
- patch matrix → πίνακας τεμαχίων — el/style.md §14
- patch size → μέγεθος τεμαχίου — el/style.md §14
- patch tokens → tokens τεμαχίων — el/style.md §14
- patchify → τεμαχισμός σε τεμάχια — el/style.md §14
- patience (early stopping) → υπομονή — η υπομονή, παράθυρο υπομονής (με επεξήγηση patience στην πρώτη εμφάνιση)
- performance regression → υποβάθμιση επιδόσεων — η υποβάθμιση επιδόσεων (διαφορετική από τη στατιστική παλινδρόμηση)
- performative prediction → επιτελεστική πρόβλεψη — η επιτελεστική πρόβλεψη
- permutation invariance → αναλλοίωτο μεταθέσεων — το αναλλοίωτο μεταθέσεων
- permutation symmetry → συμμετρία μεταθέσεων — η συμμετρία μεταθέσεων
- pinball loss → απώλεια pinball — η απώλεια pinball (el/style.md §5.3)
- plug-in (estimator / interval / radius) → αντικατάστασης — κανονικό διάστημα αντικατάστασης, κανονική ακτίνα αντικατάστασης (με επεξήγηση plug-in στην πρώτη εμφάνιση)
- point cloud → νέφος σημείων — το νέφος σημείων (διαφορετικό από το cloud computing = cloud)
- polyline → πολυγωνική γραμμή — η πολυγωνική γραμμή (κατά τμήματα γραμμική)
- poorly determined / well-determined (direction) → ανεπαρκώς προσδιορισμένος / καλά προσδιορισμένος — ανεπαρκώς/καλά προσδιορισμένες κατευθύνσεις
- population distribution → κατανομή πληθυσμού — η κατανομή πληθυσμού
- population error → σφάλμα πληθυσμού — το σφάλμα πληθυσμού
- positive predictive value / PPV → θετική προγνωστική αξία — η θετική προγνωστική αξία
- post-hoc → εκ των υστέρων — εκ των υστέρων κλιμάκωση θερμοκρασίας / επαναβαθμονόμηση (el/style.md §1)
- post-training → μετα-εκπαίδευση — η μετα-εκπαίδευση
- pre-activation → προ-ενεργοποίηση — η προ-ενεργοποίηση νευρώνα
- precision–recall curve → καμπύλη ακρίβειας–ανάκλησης — η καμπύλη ακρίβειας–ανάκλησης
- precondition (optimization) → προρρυθμίζω / προρρύθμιση — προρρύθμιση της κλίσης ανά συντεταγμένη
- predictive policing → προγνωστική αστυνόμευση — η προγνωστική αστυνόμευση
- prefetch / prefetching → προφορτώνω / προφόρτωση — η προφόρτωση παρτίδων στο υπόβαθρο
- preliminaries (chapter title) → προκαταρκτικά — τα προκαταρκτικά· τίτλος κεφαλαίου «Προκαταρκτικά»
- preprocessing → προεπεξεργασία — η προεπεξεργασία (προεπεξεργασία δεδομένων)
- prevalence → επιπολασμός — ο επιπολασμός
- probit model → μοντέλο probit — το μοντέλο probit (el/style.md §5.3)
- product rule (probability) → κανόνας του γινομένου — ο κανόνας του γινομένου
- progress board → πίνακας προόδου — ο πίνακας προόδου (σε πεζό κείμενο· στον κώδικα το `ProgressBoard`)
- proper scoring rule → κατάλληλος κανόνας βαθμολόγησης — ο κατάλληλος κανόνας βαθμολόγησης
- proximal step → εγγύς βήμα — το εγγύς βήμα (proximal operator = εγγύς τελεστής)
- quantile → ποσοστημόριο — το ποσοστημόριο (ποσοστημόριο τάξης q για q-quantile)
- random features → τυχαία χαρακτηριστικά — μοντέλο τυχαίων χαρακτηριστικών (random-features model)
- realization (probability) → υλοποίηση — η υλοποίηση τυχαίας διαδικασίας ή τυχαίας μεταβλητής
- rebinding (Python variable) → επανασύνδεση — η επανασύνδεση ονόματος σε νέο buffer (όχι επαναδέσμευση)
- rectifying activation → ανορθωτική ενεργοποίηση — οι ανορθωτικές ενεργοποιήσεις / μη γραμμικότητες (ReLU, leaky ReLU, GELU)
- reduction (axis reduction) → αναγωγή — η αναγωγή (κατά μήκος αξόνων)· «αθροίσματα χωρίς αναγωγή» για non-reduction sums
- register / registration (framework parameters) → καταχωρίζω / καταχώριση — καταχώριση παραμέτρων (με ι)
- regularization constant → σταθερά ομαλοποίησης — η σταθερά ομαλοποίησης $\lambda$
- reliability diagram → διάγραμμα αξιοπιστίας — το διάγραμμα αξιοπιστίας
- reproducing kernel Hilbert space / RKHS → χώρος Hilbert αναπαράγοντος πυρήνα — χώροι Hilbert αναπαράγοντος πυρήνα (RKHS)
- rescale → επανακλιμακώνω / επανακλιμάκωση — όχι ανακλιμακώνω
- reshape / reshaping → αλλαγή σχήματος — η αλλαγή σχήματος (el/style.md §9)
- reshuffle / reshuffling → εκ νέου ανακάτεμα — το εκ νέου ανακάτεμα (με βάση το shuffle → ανακατεύω στο el/style.md §5.4)
- residual (linear system / regression) → υπόλοιπο — το υπόλοιπο (στην παλινδρόμηση και στα γραμμικά συστήματα)
- ridge (regression / shrinkage) → ridge — παλινδρόμηση ridge, συρρίκνωση ridge, εκτιμητής ridge (el/style.md §5.3)
- ridge function → συνάρτηση κορυφογραμμής — η συνάρτηση κορυφογραμμής $\psi(\mathbf{w}^\top \mathbf{x})$ (διακρίνεται από την παλινδρόμηση ridge = ridge regression)
- RMSE / log-RMSE → RMSE / log-RMSE — το RMSE, το log-RMSE (ουδέτερο, κατ' αναλογία με το MSE, χωρίς -s στον πληθυντικό)
- robust (loss / estimator / statistics) → εύρωστος — εύρωστη απώλεια, εύρωστες εναλλακτικές
- row space → χώρος γραμμών — ο χώρος γραμμών πίνακα (σε αντιστοιχία με τον μηδενόχωρο = null space)
- row-major order → διάταξη κατά γραμμές — η διάταξη κατά γραμμές
- rowwise / row-wise → κατά γραμμές — softmax κατά γραμμές (κατ' αναλογία προς κατά στοιχείο = elementwise και κανονικοποιημένος κατά στήλες = column-normalized)
- rule of three (statistics) → κανόνας του τρία — ο κανόνας του τρία
- sample space → δειγματικός χώρος — ο δειγματικός χώρος
- sanity check → έλεγχος εγκυρότητας — ο έλεγχος εγκυρότητας (ώστε η «ορθότητα» να παραμένει για το accuracy)
- saturation (activation) → κορεσμός — ο κορεσμός (φτάνω σε κορεσμό, χωρίς κορεσμό)
- sawtooth wave → πριονωτό κύμα — το πριονωτό κύμα
- scale invariance → αναλλοίωτο στην κλιμάκωση — το αναλλοίωτο στην κλιμάκωση
- scatter plot → διάγραμμα διασποράς — το διάγραμμα διασποράς
- schedule (learning rate / noise / optimization) → πρόγραμμα — πρόγραμμα ρυθμού μάθησης / θορύβου / βελτιστοποίησης (όχι χρονοδιάγραμμα)
- screening / screening test (medical) → προσυμπτωματικός έλεγχος / εξέταση προσυμπτωματικού ελέγχου — ο προσυμπτωματικός έλεγχος
- secant line → τέμνουσα ευθεία — η τέμνουσα ευθεία (τέμνουσα)
- section → ενότητα — η ενότητα (el/style.md §4, §8)
- seed (PRNG) → σπόρος — ο σπόρος (ακέραιος σπόρος γεννήτριας ψευδοτυχαίων αριθμών· όχι αρχική τιμή, που είναι το initial value)
- semi-supervised learning → ημιεπιβλεπόμενη μάθηση — η ημιεπιβλεπόμενη μάθηση (χωρίς ενωτικό)
- sensitivity (diagnostic) → ευαισθησία — η ευαισθησία
- sentinel (value) → τιμή-φρουρός — η τιμή-φρουρός (κλασικός όρος πληροφορικής)
- serving / model serving → εξυπηρέτηση / εξυπηρέτηση μοντέλων — η εξυπηρέτηση μοντέλων στην παραγωγή
- shape inference / infer (shape) → συναγωγή σχήματος / συνάγω — η συναγωγή σχήματος (διακρίνεται από τον συμπερασμό = model inference και τη συμπερασματολογία = statistical inference)
- shatter / shattering (VC theory) → θρυμματίζω / θρυμματισμός — ο θρυμματισμός· καθιερωμένος όρος στη θεωρία VC (διακρίνεται από το διαχωρίζω = separate)
- shear → διάτμηση — η διάτμηση (γραμμικός μετασχηματισμός)
- shift invariance → αναλλοίωτο στη μετατόπιση — το αναλλοίωτο στη μετατόπιση (σε αντιστοιχία με το αναλλοίωτο στην κλιμάκωση = scale invariance)
- shrinkage factor → παράγοντας συρρίκνωσης — ο παράγοντας συρρίκνωσης $\mu_j / (\mu_j + \lambda)$
- SiLU → SiLU — η SiLU (συνάρτηση ενεργοποίησης)
- simplex (probability simplex) → μονόπλοκο — το μονόπλοκο πιθανοτήτων, κορυφές μονόπλοκου (σε συμφωνία με το γλωσσάριο· όχι σύμπλεγμα, που είναι το simplicial complex)
- singleton axis → μοναδιαίος άξονας — ο μοναδιαίος άξονας (άξονας μήκους 1)
- singular (matrix) → ιδιάζων — ιδιάζων πίνακας (μη αντιστρέψιμος)
- slice (geometric cross-section of a surface) → τομή — η τομή (διαφορετικό από slice πίνακα/τανυστή = τμήμα)
- sliding window → κυλιόμενο παράθυρο — του κυλιόμενου παραθύρου (el/style.md §14)
- smooth maximum → λείο μέγιστο — το λείο μέγιστο
- source distribution → κατανομή πηγής — η κατανομή πηγής
- space folding → αναδίπλωση χώρου — η αναδίπλωση του χώρου (αναδιπλώνω)
- specificity (diagnostic) → ειδικότητα — η ειδικότητα
- spectral theorem → φασματικό θεώρημα — το φασματικό θεώρημα
- split (dataset partition) → υποσύνολο — το υποσύνολο εκπαίδευσης / επικύρωσης (διαφορετικό από τον διαχωρισμό = splitting)
- spread (statistics) → διασπορά — η διασπορά (ώστε η «διακύμανση» να παραμένει για το variance)
- squashing activation → ενεργοποίηση συμπίεσης — οι ενεργοποιήσεις συμπίεσης (σιγμοειδής, tanh)
- stack (software stack) → στοίβα — η στοίβα (στοίβα λογισμικού, στοίβα επιταχυντών· όχι στοίβαξη, που είναι το tensor stacking)
- standard normal distribution → τυπική κανονική κατανομή
- standardization → τυποποίηση — η τυποποίηση, ρήμα: τυποποιώ (μετασχηματισμός σε μηδενική μέση τιμή και μοναδιαία διακύμανση· διαφορετικό από την κανονικοποίηση = normalization)
- state space model → μοντέλο χώρου καταστάσεων — το μοντέλο χώρου καταστάσεων
- steepest ascent → ταχύτερη άνοδος — η ταχύτερη άνοδος
- steepest descent → ταχύτερη κάθοδος — η ταχύτερη κάθοδος
- step function → βηματική συνάρτηση — η βηματική συνάρτηση
- submultiplicative / submultiplicativity → υποπολλαπλασιαστικός / υποπολλαπλασιαστικότητα — υποπολλαπλασιαστική νόρμα, υποπολλαπλασιαστικότητα
- sum rule (probability) → κανόνας του αθροίσματος — ο κανόνας του αθροίσματος
- support (probability distribution) → υποστήριγμα — το υποστήριγμα κατανομής, επικάλυψη υποστηριγμάτων (support overlap)
- surrogate loss → υποκατάστατη απώλεια — η υποκατάστατη απώλεια (ή υποκατάστατη συνάρτηση απώλειας)
- SVM → SVM — η SVM, της SVM (θηλυκό, από το «μηχανή διανυσμάτων υποστήριξης», χωρίς -s στον πληθυντικό· SVM σκληρού περιθωρίου = hard-margin SVM)
- sweep (differentiation pass) → σάρωση — η σάρωση (εμπρόσθια/οπίσθια σάρωση, διακρίνεται από το πέρασμα = pass)
- tabular data → πινακοποιημένα δεδομένα — τα πινακοποιημένα δεδομένα (διαφορετικό από πίνακας = array/matrix)
- tagging → επισήμανση — η επισήμανση
- tangent (forward-mode AD) → εφαπτομενικό διάνυσμα — το εφαπτομενικό διάνυσμα εισόδου
- tangent line → εφαπτόμενη ευθεία — η εφαπτόμενη ευθεία (εφαπτόμενη)
- target distribution → κατανομή στόχου — η κατανομή στόχου
- target encoding → κωδικοποίηση στόχου — η κωδικοποίηση στόχου
- target leakage → διαρροή στόχου — η διαρροή στόχου (παράλληλα προς διαρροή δεδομένων = data leakage)
- teacher model → μοντέλο-δάσκαλος — το μοντέλο-δάσκαλος
- temperature scaling → κλιμάκωση θερμοκρασίας — η κλιμάκωση θερμοκρασίας
- template (visual / weight template) → πρότυπο — το πρότυπο, τα πρότυπα (πρότυπα βαρών $28 \times 28$)
- tensor core → tensor core — το tensor core, τα tensor cores (el/style.md §5.2)
- tent function / tent map → συνάρτηση σκηνής / απεικόνιση σκηνής — η συνάρτηση σκηνής, η απεικόνιση σκηνής
- thinned (subnetwork / network) → αραιωμένος — αραιωμένο υποδίκτυο, αραιωμένες ReLU
- threshold → κατώφλι — το κατώφλι
- time series → χρονοσειρά — οι χρονοσειρές
- Toeplitz matrix → πίνακας Toeplitz — ο πίνακας Toeplitz
- tokenizer → tokenizer — ο tokenizer, οι tokenizers (ή κατατμητής σε tokens στην πρώτη εμφάνιση)
- Tools for Deep Learning (book part) → Εργαλεία για τη βαθιά μάθηση — τα Εργαλεία για τη βαθιά μάθηση· τίτλος μέρους του βιβλίου
- trace (execution trace) → ίχνος εκτέλεσης / ιχνηλατώ — ιχνηλάτηση πράξεων (διαφορετικό από το ίχνος πίνακα)
- Tracker (d2l.Tracker) → Tracker — ο d2l.Tracker (αρσενικό, όπως ο d2l.Trainer· el/style.md §15)
- trade-off → αντιστάθμιση — η αντιστάθμιση (el/style.md §10.1, §14)
- training harness → υποδομή εκπαίδευσης — η υποδομή εκπαίδευσης (διαφορετική από το πλαίσιο = framework)
- training loop → βρόχος εκπαίδευσης — ο βρόχος εκπαίδευσης
- true-positive rate / TPR → ποσοστό αληθώς θετικών — το ποσοστό αληθώς θετικών
- type promotion → προαγωγή τύπων — η προαγωγή τύπων (π.χ. uint8 σε float32)
- undercoverage / undercover (confidence interval) → υποκάλυψη — παρουσιάζει υποκάλυψη, ρίχνει την κάλυψη
- underdetermined → υποκαθορισμένος — υποκαθορισμένο γραμμικό σύστημα / υποκαθορισμένη εξίσωση
- unit (of a network) → μονάδα — η μονάδα, κρυφή μονάδα (el/style.md §10.1)
- unit test → δοκιμή μονάδας — η δοκιμή μονάδας, οι δοκιμές μονάδας
- upstream gradient / downstream gradient → ανάντη κλίση / κατάντη κλίση — η ανάντη κλίση, η κατάντη κλίση (και ανάντη ευαισθησία / σφάλματα· διακρίνεται από την εισερχόμενη κλίση = incoming gradient)
- vacuous (bound) → κενό περιεχομένου — φράγμα κενό περιεχομένου
- vanishing gradient → εξαφανιζόμενη κλίση — η εξαφανιζόμενη κλίση, οι εξαφανιζόμενες κλίσεις (παράλληλα προς εκρηγνυόμενη κλίση = exploding gradient· όχι φθίνουσα κλίση)
- vectorize / vectorization → διανυσματοποιώ / διανυσματοποίηση — διανυσματοποιημένες πράξεις
- vector–Jacobian product / VJP → γινόμενο διανύσματος–ιακωβιανού — το γινόμενο διανύσματος–ιακωβιανού (ακρωνύμιο VJP, χωρίς -s στον πληθυντικό)
- view (tensor memory view) → όψη — η όψη, όψη χωρίς αντιγραφή (zero-copy view· όχι προβολή, που είναι το projection)
- wake word → λέξη αφύπνισης — η λέξη αφύπνισης
- wall-clock time → πραγματικός χρόνος — ο πραγματικός χρόνος εκτέλεσης
- weight clipping / clip (weights) → ψαλιδισμός βαρών / ψαλιδίζω — ψαλιδισμένα βάρη, κατώφλι ψαλιδισμού (κατ' αναλογία προς ψαλιδισμός κλίσεων)
- wheel (Python package) → πακέτο wheel — τα πακέτα wheel
- winner's curse → κατάρα του νικητή — η κατάρα του νικητή
- worker (data loader / parallel process) → διεργασία εργασίας — η διεργασία εργασίας, οι διεργασίες εργασίας (για CPU workers / `num_workers`)
- Xavier initialization → αρχικοποίηση Xavier — η αρχικοποίηση Xavier (παράλληλα προς αρχικοποίηση He = He initialization)
- z-score → z-score — το z-score, τα z-scores (τυποποίηση z-score)
- zero-one error → σφάλμα μηδέν–ένα — το σφάλμα μηδέν–ένα
<!-- l10n:lexicon-end -->

## chapter_advanced/index.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- ill-conditioned / poorly conditioned → κακώς εξαρτημένος — κακώς εξαρτημένη καμπυλότητα, κακώς εξαρτημένα τοπία απώλειας (καθιερωμένος όρος αριθμητικής ανάλυσης)
- maximal update parametrization → παραμετροποίηση μέγιστης ενημέρωσης — η παραμετροποίηση μέγιστης ενημέρωσης ($\mu$P)
- critical batch size → κρίσιμο μέγεθος παρτίδας — το κρίσιμο μέγεθος παρτίδας
- allreduce → allreduce — η πράξη allreduce (συλλογική πράξη επικοινωνίας σε κατανεμημένη εκπαίδευση· el/style.md §5.2)
- sharding → κατακερματισμός — ο κατακερματισμός (sharding) βαρών, κλίσεων και κατάστασης βελτιστοποιητή
- imitation learning → μάθηση μέσω μίμησης — η μάθηση μέσω μίμησης
- actor–critic → δράστης–κριτής — αρχιτεκτονικές δράστη–κριτή (actor–critic· από «ο δράστης, ο κριτής», el/style.md §8)
- vocoder → vocoder — το vocoder, τα vocoders (αμετάβλητο με αγγλικό πληθυντικό -s· el/style.md §5.2)
- velocity field → πεδίο ταχύτητας — το πεδίο ταχύτητας (σε μοντέλα διάχυσης και ταιριάσματος ροής)

## chapter_optimization/index.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- critical batch size → κρίσιμο μέγεθος παρτίδας — το κρίσιμο μέγεθος παρτίδας
- edge of stability → όριο σταθερότητας — το όριο σταθερότητας (στη βελτιστοποίηση· όχι «ακμή», που είναι το edge σε εικόνα/γράφο)
- iterate (optimization) → επαναληπτικό σημείο — το επαναληπτικό σημείο, τα επαναληπτικά σημεία (διακρίνεται από την «επανάληψη» = iteration)
- Maximal Update Parametrization / μP → παραμετροποίηση μέγιστης ενημέρωσης — η παραμετροποίηση μέγιστης ενημέρωσης ($\mu\text{P}$)
- orthogonalization → ορθογωνιοποίηση — η ορθογωνιοποίηση (φασματική ορθογωνιοποίηση, ορθογωνιοποίηση Newton–Schulz)
- proxy model → υποκατάστατο μοντέλο — το υποκατάστατο μοντέλο (μικρό μοντέλο για ρύθμιση υπερπαραμέτρων πριν από τη μεταφορά)
- warmup–stable–decay / WSD → προθέρμανση–σταθερότητα–μείωση — πρόγραμμα προθέρμανσης–σταθερότητας–μείωσης (WSD)

## chapter_optimization/gd.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- edge of stability → όριο ευστάθειας — το όριο ευστάθειας (διαφορετικό από stability ceiling = οροφή ευστάθειας και stability threshold = κατώφλι ευστάθειας)
- progressive sharpening → προοδευτική όξυνση — η προοδευτική όξυνση (ακολουθεί το sharpness → οξύτητα)
- plateau (optimization landscape) → οροπέδιο — το οροπέδιο, τα οροπέδια
- strict saddle point → αυστηρό σαγματικό σημείο — το αυστηρό σαγματικό σημείο
- degenerate critical point → εκφυλισμένο κρίσιμο σημείο — το εκφυλισμένο κρίσιμο σημείο
- stable manifold → ευσταθής πολλαπλότητα — η ευσταθής πολλαπλότητα
- eigenmode → ιδιοτρόπος — ο ιδιοτρόπος, οι ιδιοτρόποι
- contraction factor → παράγοντας συστολής — ο παράγοντας συστολής
- L-smooth / L-smoothness → L-λείος / L-λειότητα — $L$-λεία συνάρτηση, $L$-λειότητα
- ridge (optimization landscape) → κορυφογραμμή — η κορυφογραμμή (γεωμετρική έννοια σε σαγματική επιφάνεια, διαφορετική από παλινδρόμηση ridge)
- basin (of a minimum) → λεκάνη — η λεκάνη (ενός τοπικού ελαχίστου)
- bulk (Hessian eigenvalue spectrum) → κύριος όγκος — ο κύριος όγκος ιδιοτιμών (έναντι ακραίων ιδιοτιμών / outliers)

## chapter_optimization/muon.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- coordinate box (optimization) → πλαίσιο συντεταγμένων — το πλαίσιο συντεταγμένων (σφαίρα $\ell_\infty$· el/style.md §10.1)
- Gram matrix → πίνακας Gram — ο πίνακας Gram (el/style.md §5.3, §8)
- orthogonalize / orthogonalization → ορθογωνιοποιώ / ορθογωνιοποίηση — η ορθογωνιοποίηση, ορθογωνιοποιημένη κλίση
- parameter partitioning → διαμερισμός παραμέτρων — ο διαμερισμός παραμέτρων
- preconditioner (optimization) → προρρυθμιστής — ο προρρυθμιστής (συνεπές με το προρρυθμίζω / προρρύθμιση στο el/decisions.md)
- readout head → κεφαλή ανάγνωσης — η κεφαλή ανάγνωσης (επέκταση του head → κεφαλή)
- sign descent → κατάβαση προσήμου — η κατάβαση προσήμου (παράλληλα προς κατάβαση κλίσης)
- singular vector → ιδιάζον διάνυσμα — το ιδιάζον διάνυσμα, τα ιδιάζοντα διανύσματα

## chapter_optimization/momentum.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- velocity (momentum optimization) → ταχύτητα — η ταχύτητα $\mathbf{v}_t$ (με επεξήγηση velocity στην πρώτη εμφάνιση)
- effective step size → ενεργό μέγεθος βήματος — το ενεργό μέγεθος βήματος $\eta_{\text{eff}}$ (el/style.md §10.1: effective → ενεργός)
- contraction factor → παράγοντας συστολής — ο παράγοντας συστολής ανά βήμα
- stability ceiling → ανώτατο όριο ευστάθειας — το ανώτατο όριο ευστάθειας (stability limit → όριο ευστάθειας, stability threshold → κατώφλι ευστάθειας)
- critical damping → κρίσιμη απόσβεση — η κρίσιμη απόσβεση (overdamped → υπεραποσβεσμένος, critically damped → κρίσιμα αποσβεσμένος, underdamped → υποαποσβεσμένος)
- look-ahead (Nesterov momentum) → προπορεία — σημείο προπορείας (look-ahead point), ορμή Nesterov με προπορεία
- half-life → χρόνος ημιζωής — ο χρόνος ημιζωής
- eigenmode → ιδιοτρόπος — ο ιδιοτρόπος (mode → τρόπος)
- iterate (optimization) → επαναληπτικό σημείο — το επαναληπτικό σημείο
- overshoot → υπέρβαση / υπερβαίνω — υπέρβαση της αρχής των αξόνων / του ελαχίστου
- quadratic bowl → τετραγωνική κοιλότητα — η τετραγωνική κοιλότητα

## chapter_optimization/test-models.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- byte → byte — το byte, τα bytes (μονάδα πληροφορίας, όπως bit/bits και nat/nats)
- shard (dataset file partition) → shard — το shard, τα shards (διακρίνεται από split = υποσύνολο, slice = τμήμα, patch = τεμάχιο)
- landmark (loss reference point) → σημείο αναφοράς — το σημείο αναφοράς (διακρίνεται από benchmark = κριτήριο αναφοράς)
- nuisance parameter / nuisance hyperparameter → παρασιτική παράμετρος / παρασιτική υπερπαράμετρος — καθιερωμένος όρος της στατιστικής
- unigram / bigram → μονόγραμμα / δίγραμμα — το μονόγραμμα, το δίγραμμα
- pre-norm → pre-norm — υπολειμματικό μπλοκ pre-norm (διατηρείται με λατινικούς χαρακτήρες ως καθιερωμένος όρος αρχιτεκτονικής transformer)

## chapter_optimization/lr-scheduler.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- checkpoint → σημείο ελέγχου — το σημείο ελέγχου, τα σημεία ελέγχου (με επεξήγηση checkpoints στην πρώτη εμφάνιση)
- cooldown (learning-rate schedule) → ψύξη — η ψύξη, κλάδος ψύξης (αντίστοιχο της προθέρμανσης = warmup)
- cumulative learning-rate budget → αθροιστικός προϋπολογισμός ρυθμού μάθησης — ο αθροιστικός προϋπολογισμός ρυθμού μάθησης (και υπολειπόμενος προϋπολογισμός = remaining budget)
- iterate (optimization) → σημείο επανάληψης — το σημείο επανάληψης (τρέχον διάνυσμα παραμέτρων $x_t$)
- plateau (optimization / schedule) → οροπέδιο — το οροπέδιο (οροπέδιο σταθερού ρυθμού)
- ramp (learning-rate schedule) → ράμπα — η ράμπα, γραμμική ράμπα προθέρμανσης
- warmup–stable–decay / WSD → προθέρμανση–σταθερή φάση–μείωση / WSD — το πρόγραμμα WSD (ουδέτερο, από το «πρόγραμμα»)

## chapter_optimization/scaling.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- base width → βασικό πλάτος — το βασικό πλάτος αναφοράς $n_{\text{base}}$ στην $\mu\text{P}$
- coherent / incoherent (sum / signs) → σύμφωνος / ασύμφωνος — σύμφωνο άθροισμα, ασύμφωνα τυχαία πρόσημα
- coordinate check → έλεγχος συντεταγμένων — ο έλεγχος συντεταγμένων
- fan-in / fan-out → fan-in / fan-out — το fan-in, το fan-out (ουδέτερα, αμετάβλητα· el/style.md §5.2)
- log–log slope → κλίση log–log — η κλίση log–log (με το λατινικό log–log μετά το «κλίση»· διακρίνεται από το gradient)
- Maximal Update Parametrization / μP → παραμετροποίηση μέγιστης ενημέρωσης / $\mu\text{P}$ — η παραμετροποίηση μέγιστης ενημέρωσης, η $\mu\text{P}$ (θηλυκό από το «παραμετροποίηση»)
- output readout / readout → ανάγνωση εξόδου / ανάγνωση — η ανάγνωση εξόδου, ο πίνακας ανάγνωσης εξόδου
- proxy model → μοντέλο-υποκατάστατο — το μοντέλο-υποκατάστατο (και συντομευμένα «υποκατάστατο» σε διαφάνειες)
- standard parametrization / SP → τυπική παραμετροποίηση / SP — η τυπική παραμετροποίηση, η SP (θηλυκό από το «παραμετροποίηση»)
- width multiplier → πολλαπλασιαστής πλάτους — ο πολλαπλασιαστής πλάτους $m = n / n_{\text{base}}$
- zero-shot → zero-shot — μεταφορά zero-shot (λατινικός προσδιοριστικός όρος μετά το ουσιαστικό· el/style.md §5.3)

## chapter_optimization/practice.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- checkpoint (training) → checkpoint — το checkpoint, τα checkpoints (el/style.md §5.2· σε συμφωνία με checkpointing)
- cooldown / cooldown branch (learning-rate schedule) → ψύξη / κλάδος ψύξης — η ψύξη, ο κλάδος ψύξης σε πρόγραμμα WSD
- EMA → EMA — ο EMA, του EMA (αρσενικό, από το «εκθετικός κινητός μέσος»)
- guard / brake (gradient clipping) → δικλίδα ασφαλείας / φρένο — η δικλίδα ασφαλείας έναντι μόνιμου φρένου
- iterate (optimization) → επανάληψη — οι στοχαστικές επαναλήψεις, εξομάλυνση επαναλήψεων (iterate smoothing)
- plateau (optimization / WSD) → πλατό — το πλατό (σταθερό πλατό προγράμματος WSD)
- spike (loss / gradient) → αιχμή — αιχμή απώλειας, αιχμή κλίσης, ανάκαμψη από αιχμές (spike recovery)
- weight averaging → μέσος όρος βαρών — ο μέσος όρος βαρών (EMA)

## chapter_optimization/adam.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- closure (programming) → closure — το closure, τα closures (όπως το module, το buffer)
- equilibrium norm → νόρμα ισορροπίας — η νόρμα ισορροπίας
- leaky (moving average) → με διαρροή — κινητός μέσος με διαρροή (διακρίνεται από το φθίνων = decaying)
- sign descent → κατάβαση προσήμου — η κατάβαση προσήμου
- spike (loss spike) → αιχμή — η αιχμή απώλειας (διακρίνεται από την αύξηση = rise)
- sweep (hyperparameter) → σάρωση — η σάρωση ρυθμού μάθησης, σαρώνουμε (συνεπές με τη σάρωση διαφορίσεων)
- timescale (decay) → χρονική κλίμακα — η χρονική κλίμακα εξασθένησης

## chapter_optimization/test-models.md#u02 (gemini gemini-4-neon (high), 2026-11-28)

- checkpoint (saved model state) → checkpoint — το checkpoint, τα checkpoints (διακρίνεται από το σύνολο ελέγχου = test set· σύμφωνο με το checkpointing στο el/style.md §5.1)
- trigram → τρίγραμμα — το τρίγραμμα (συνεπές με μονόγραμμα / δίγραμμα)

## chapter_optimization/gd.md#u02 (gemini gemini-4-neon (high), 2026-11-28)

- preconditioned sharpness → προσταθεροποιημένη οξύτητα — η προσταθεροποιημένη οξύτητα (ακολουθεί το preconditioning → προσταθεροποίηση και sharpness → οξύτητα)
- self-stabilization → αυτοσταθεροποίηση — η αυτοσταθεροποίηση

## chapter_optimization/sgd.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- iterate (optimization) → σημείο επανάληψης — το σημείο επανάληψης, τα σημεία επανάληψης (για το διάνυσμα $\mathbf{x}_t$ σε επαναληπτικό αλγόριθμο)
- sampled gradient → δειγματική κλίση — η δειγματική κλίση, οι δειγματικές κλίσεις
- stationary (stochastic optimization) → στάσιμος — στάσιμη διακύμανση, στάσιμη σφαίρα θορύβου, στάσιμη πλεονάζουσα απώλεια
- transient (optimization dynamics) → μεταβατικός — μεταβατική φάση, μεταβατική απόσβεση
- interpolating regime → καθεστώς παρεμβολής — το καθεστώς παρεμβολής
- noise-limited regime → καθεστώς περιορισμού από τον θόρυβο — το καθεστώς περιορισμού από τον θόρυβο
- hardware amortization → απόσβεση υλικού — η απόσβεση υλικού (ρήμα: αποσβένω)
- sample efficiency → αποδοτικότητα δειγμάτων — η αποδοτικότητα δειγμάτων
- finite-population correction factor → συντελεστής διόρθωσης πεπερασμένου πληθυσμού — ο συντελεστής διόρθωσης πεπερασμένου πληθυσμού
- sampling with replacement / sampling without replacement → δειγματοληψία με επανατοποθέτηση / δειγματοληψία χωρίς επανατοποθέτηση — καθιερωμένη στατιστική ορολογία
- valley (loss landscape) → κοιλάδα — η κοιλάδα
- warmup–stable–decay → προθέρμανση–σταθερότητα–μείωση — πρόγραμμα προθέρμανσης–σταθερότητας–μείωσης

## chapter_optimization/scaling.md#u02 (gemini gemini-4-neon (high), 2026-11-28)

- decay timescale → χρονική κλίμακα εξασθένησης — η χρονική κλίμακα εξασθένησης $\tau = 1/(\eta\lambda)$ στον AdamW
- equilibrium norm → νόρμα ισορροπίας — η νόρμα ισορροπίας βαρών
- LayerNorm → LayerNorm — το LayerNorm (ουδέτερο, όπως το BatchNorm· el/style.md §5.2)
- residual branch → υπολειμματικός κλάδος — ο υπολειμματικός κλάδος (σε συμφωνία με υπολειμματικό μπλοκ και υπολειμματική ροή)
- sublayer → υποεπίπεδο — το υποεπίπεδο, τα υποεπίπεδα

## chapter_optimization/batch-size.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- critical batch size → κρίσιμο μέγεθος παρτίδας — το κρίσιμο μέγεθος παρτίδας $b_{\text{crit}}$
- gradient-noise scale → κλίμακα θορύβου κλίσης — η κλίμακα θορύβου κλίσης $b_{\text{noise}}$
- two-batch estimator → εκτιμητής δύο παρτίδων — ο εκτιμητής δύο παρτίδων
- Pareto frontier / Pareto curve → μέτωπο Pareto / καμπύλη Pareto — το μέτωπο Pareto, η καμπύλη Pareto (el/style.md §5.3, §8)
- knee (of a trade-off curve) → γόνατο — το γόνατο του μετώπου Pareto
- regime (optimization / scaling) → καθεστώς — το καθεστώς (καθεστώς μικρών/μεγάλων παρτίδων)
- step floor → κατώφλι βημάτων — το κατώφλι βημάτων $S_{\min}$ (σε αντιστοιχία με το κατώφλι θορύβου/απώλειας)
- batch-size ramp → σταδιακή αύξηση μεγέθους παρτίδας — η σταδιακή αύξηση του μεγέθους παρτίδας
- stopping harness → υποδομή τερματισμού — η υποδομή τερματισμού (σε αντιστοιχία με την υποδομή εκπαίδευσης = training harness)
- stability ceiling → ανώτατο όριο ευστάθειας — το ανώτατο όριο ευστάθειας
- unigram → μονόγραμμα — το μονόγραμμα, τα μονογράμματα
- FLOPs → FLOPs — τα FLOPs (FLOP ως προσδιοριστικό: κόστος δεδομένων και FLOP)

## chapter_optimization/lr-scheduler.md#u02 (gemini gemini-4-neon (high), 2026-11-28)

- river valley (loss landscape) → κοιλάδα ποταμού — τοπίο κοιλάδας ποταμού (με επεξήγηση river valley στην πρώτη εμφάνιση)

## chapter_optimization/momentum.md#u02 (gemini gemini-4-neon (high), 2026-11-28)

- anticipatory damping → προληπτική απόσβεση — η προληπτική απόσβεση (με επεξήγηση anticipatory damping στην πρώτη εμφάνιση)
- noise-to-signal ratio → λόγος θορύβου προς σήμα — ο λόγος θορύβου προς σήμα

## chapter_optimization/sgd.md#u02 (gemini gemini-4-neon (high), 2026-11-28)

- ansatz → δοκιμαστική μορφή — η δοκιμαστική μορφή (ασυμπτωτική δοκιμαστική μορφή)
- square-root scaling → κλιμάκωση τετραγωνικής ρίζας — η κλιμάκωση τετραγωνικής ρίζας ($\eta \propto \sqrt{b}$, παράλληλα προς γραμμική κλιμάκωση = linear scaling)

## chapter_optimization/batch-size.md#u02 (gemini gemini-4-neon (high), 2026-11-28)

- time-optimal → χρονικά βέλτιστος — χρονικά βέλτιστο μέγεθος παρτίδας (παράλληλα προς υπολογιστικά βέλτιστος = compute-optimal)

## chapter_optimization/gd.md#u03 (gemini gemini-4-neon (high), 2026-11-28)

- quadratic convergence → τετραγωνική σύγκλιση — η τετραγωνική σύγκλιση
- diagonal preconditioning / diagonal preconditioner → διαγώνια προσταθεροποίηση / διαγώνιος προσταθεροποιητής — συνεπές με το γλωσσάριο (preconditioning → προσταθεροποίηση, preconditioner → προσταθεροποιητής)
- Wigner's semicircle law → νόμος του ημικυκλίου του Wigner — ο νόμος του ημικυκλίου του Wigner

## chapter_optimization/practice.md#u02 (gemini gemini-4-neon (high), 2026-11-28)

- ablation / ablation study → απαλοιφή / μελέτη απαλοιφής — πειράματα απαλοιφής (ablation)

## chapter_optimization/muon.md#u02 (gemini gemini-4-neon (high), 2026-11-28)

- checkpoint (training) → σημείο ελέγχου — το σημείο ελέγχου
- look-ahead gradient → κλίση προεπισκόπησης — η κλίση προεπισκόπησης (ορμή Nesterov)
- overhead (computational) → επιβάρυνση — η υπολογιστική επιβάρυνση, επιβάρυνση FLOP
- QK-Clip → QK-Clip — ο QK-Clip (διγραμμικός QK-Clip· el/style.md §5.2)

## chapter_optimization/further-reading.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- cosine annealing → ανόπτηση συνημιτόνου — η ανόπτηση συνημιτόνου
- further reading (section title) → περαιτέρω μελέτη — τίτλος ενότητας «Περαιτέρω μελέτη»
- loss surface → επιφάνεια απώλειας — η επιφάνεια απώλειας (σε γεωμετρική χρήση ή σε αντιδιαστολή με το τοπίο απώλειας = loss landscape)
- mode connectivity → συνδεσιμότητα τρόπων — η συνδεσιμότητα τρόπων
- model soup → σούπα μοντέλων — οι σούπες μοντέλων
- Sharpness-Aware Minimization / SAM → ελαχιστοποίηση με επίγνωση της οξύτητας / SAM — η ελαχιστοποίηση με επίγνωση της οξύτητας (SAM)
- snapshot ensemble → σύνολο μοντέλων από στιγμιότυπα — τα σύνολα μοντέλων από στιγμιότυπα
- warm restart → θερμή επανεκκίνηση — οι θερμές επανεκκινήσεις (SGDR)

## chapter_optimization/adam.md#u02 (gemini gemini-4-neon (high), 2026-11-28)

- gain (normalization layer) → απολαβή — η απολαβή (LayerNorm/RMSNorm gain, αντίστοιχο του scale = κλίμακα και shift = μετατόπιση)
- limit cycle → οριακός κύκλος — ο οριακός κύκλος
- master weights → κύρια βάρη — τα κύρια βάρη (σε float32)
- rotational equilibrium → περιστροφική ισορροπία — η περιστροφική ισορροπία

## chapter_mathematics-for-deep-learning/index.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- computation graph → υπολογιστικός γράφος — ο υπολογιστικός γράφος
- concentration inequality → ανισότητα συγκέντρωσης — η ανισότητα συγκέντρωσης
- contrastive learning → αντιθετική μάθηση — η αντιθετική μάθηση (αντιθετική μάθηση αναπαραστάσεων = contrastive representation learning)
- f-divergence → f-απόκλιση — η $f$-απόκλιση, οι $f$-αποκλίσεις
- flow matching → ταίριασμα ροής — το ταίριασμα ροής
- Jensen–Shannon divergence → απόκλιση Jensen–Shannon — η απόκλιση Jensen–Shannon (el/style.md §3, §8)
- phase portrait → φασικό πορτρέτο — το φασικό πορτρέτο, τα φασικά πορτρέτα
- Rademacher complexity → πολυπλοκότητα Rademacher — η πολυπλοκότητα Rademacher (el/style.md §8)
- symplectic leapfrog → συμπλεκτικός ολοκληρωτής leapfrog / συμπλεκτικό leapfrog — αριθμητικός ολοκληρωτής (el/style.md §5.2)

## chapter_mdl-linear-algebra/index.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- defective (matrix) → ελαττωματικός — ελαττωματικός πίνακας, ελαττωματική διάτμηση (πίνακας χωρίς πλήρη βάση ιδιοδιανυσμάτων)
- low-rank adapter → προσαρμογέας χαμηλής τάξης — ο προσαρμογέας χαμηλής τάξης (π.χ. LoRA)
- nearest-mean (classifier / hyperplane) → πλησιέστερης μέσης τιμής — υπερεπίπεδο / ταξινομητής πλησιέστερης μέσης τιμής
- non-normal (matrix / behavior) → μη κανονικός — μη κανονικός πίνακας, μη κανονική συμπεριφορά, μη κανονική αύξηση
- PageRank → PageRank — το PageRank (ουδέτερο, αμετάβλητο· el/style.md §5.2)
- positive definiteness → θετική οριστικότητα — η θετική οριστικότητα (θετικά ορισμένος = positive definite)
- pseudospectrum → ψευδόφασμα — το ψευδόφασμα, τα ψευδοφάσματα ($\varepsilon$-ψευδοφάσματα)
- rank–nullity → τάξη–μηδενικότητα — η σχέση / το θεώρημα τάξης–μηδενικότητας
- spectral stability → φασματική ευστάθεια — η φασματική ευστάθεια

## chapter_mdl-linear-algebra/mdl-geometry-linear-algebraic-ops.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- clip / clipping (numerical) → αποκοπή / αποκόπτω — η αποκοπή τιμών σε διάστημα (π.χ. αποκοπή στο $[-1, 1]$ με την `np.clip`)
- cloud (of points) → νέφος — το νέφος σημείων (γεωμετρική έννοια, διακρίνεται από το υπολογιστικό cloud)
- leading coefficient → κύριος συντελεστής — ο κύριος συντελεστής πολυωνύμου
- origin (coordinate system) → αρχή των αξόνων — η αρχή των αξόνων
- protractor → μοιρογνωμόνιο — το μοιρογνωμόνιο
- Pythagoras' theorem → Πυθαγόρειο θεώρημα — το Πυθαγόρειο θεώρημα (el/style.md §8)
- QR factorization → παραγοντοποίηση QR — η παραγοντοποίηση QR
- signed length / signed distance → προσημασμένο μήκος / προσημασμένη απόσταση — το προσημασμένο μήκος, η προσημασμένη απόσταση
- t-shirt / trousers (Fashion-MNIST) → μπλουζάκι / παντελόνι — τα μπλουζάκια και τα παντελόνια (διακρίνεται από πουκάμισο = shirt, πουλόβερ = pullover, παλτό = coat)
- unit in the last place → μονάδα στο τελευταίο ψηφίο — η μονάδα στο τελευταίο ψηφίο (αριθμητική κινητής υποδιαστολής)

## chapter_tools-for-deep-learning/index.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- accelerator (hardware) → επιταχυντής — ο επιταχυντής, οι επιταχυντές (GPU, TPU κ.λπ.)
- artifact (ML / software) → artifact — το artifact, τα artifacts (δημοσιευμένα βάρη, μοντέλα, σύνολα δεδομένων· el/style.md §5.2)
- cache / cache memory → κρυφή μνήμη — η κρυφή μνήμη (με επεξήγηση cache στην πρώτη εμφάνιση· el/style.md §5.2)
- hosted environment → φιλοξενούμενο περιβάλλον — το φιλοξενούμενο περιβάλλον (π.χ. φιλοξενούμενα σημειωματάρια στο cloud)
- interconnect → διασύνδεση — η διασύνδεση (μεταξύ επιταχυντών ή κόμβων)
- partition (distributed systems) → διαμερίζω / διαμερισμός — διαμερισμός παραμέτρων, ενεργοποιήσεων, δεδομένων και επικοινωνίας
- workload → φόρτος εργασίας — ο φόρτος εργασίας

## chapter_appendix-tools-for-deep-learning/d2l.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- entry (reference / list) → καταχώριση — η καταχώριση (διακρίνεται από το στοιχείο πίνακα/τανυστή = matrix/tensor entry)
- repository (code / Git) → αποθετήριο — το αποθετήριο, αποθετήριο GitHub

## chapter_mdl-linear-algebra/further-reading.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- conductance (Markov chain) → αγωγιμότητα — η αγωγιμότητα αλυσίδας Markov (με επεξήγηση conductance στην πρώτη εμφάνιση)
- contraction (tensor) → συστολή — η συστολή τανυστών, σειρά συστολής (contraction order)
- core tensor → τανυστής-πυρήνας — ο τανυστής-πυρήνας (σε αποσύνθεση Tucker· παράλληλα προς τανυστής-φύλλο = leaf tensor)
- dynamical isometry → δυναμική ισομετρία — η δυναμική ισομετρία (με επεξήγηση dynamical isometry στην πρώτη εμφάνιση)
- partial pivoting → μερική οδήγηση — η μερική οδήγηση (στην απαλοιφή Gauss)
- sketching → sketching — το sketching (ουδέτερο, αμετάβλητο σε λατινική γραφή· el/style.md §5.2)
- spectral gap → φασματικό χάσμα — το φασματικό χάσμα $1-\lambda_2$
- spectral radius → φασματική ακτίνα — η φασματική ακτίνα, οι φασματικές ακτίνες
- tensor train → αλυσίδα τανυστών — η αλυσίδα τανυστών (με επεξήγηση tensor train στην πρώτη εμφάνιση)

## chapter_mdl-linear-algebra/mdl-linear-maps.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- linear map → γραμμική απεικόνιση — η γραμμική απεικόνιση (και «απεικόνιση» για map· καθιερωμένος όρος γραμμικής άλγεβρας, σύμφωνος με το αφινική απεικόνιση στο el/decisions.md και εναλλακτική στο γλωσσάριο)
- running matrix → πίνακας αναφοράς — ο πίνακας αναφοράς (επαναλαμβανόμενο παράδειγμα πίνακα στο κεφάλαιο)
- standard basis → κανονική βάση — η κανονική βάση, τα διανύσματα της κανονικής βάσης
- rank–nullity theorem → θεώρημα τάξης–μηδενικότητας — το θεώρημα τάξης–μηδενικότητας (rank → τάξη, nullity → μηδενικότητα)
- contraction (tensor) → συστολή — η συστολή τανυστών, σειρά συστολών
- orthonormal → ορθοκανονικός — ορθοκανονικές στήλες, ορθοκανονική βάση
- two-sided inverse → αμφίπλευρος αντίστροφος — ο αμφίπλευρος αντίστροφος
- Einstein summation / Einstein notation → άθροιση Einstein / συμβολισμός Einstein — η άθροιση Einstein, ο συμβολισμός Einstein (el/style.md §8)

## chapter_mdl-linear-algebra/mdl-geometry-linear-algebraic-ops.md#u02 (gemini gemini-4-neon (high), 2026-11-28)

- closed under (algebra) → κλειστός ως προς — ιδιότητες κλειστότητας (closure properties)
- Gram–Schmidt process → διαδικασία Gram–Schmidt — η διαδικασία Gram–Schmidt (κλασική διαδικασία Gram–Schmidt = classical Gram–Schmidt)
- invertible (matrix) → αντιστρέψιμος — αντιστρέψιμος πίνακας
- oblique projector → πλάγιος προβολέας — ο πλάγιος προβολέας (έναντι ορθογώνιου προβολέα = orthogonal projector)
- standard basis → κανονική βάση — η κανονική βάση του $\mathbb{R}^d$
- tuple → πλειάδα — η πλειάδα συντεταγμένων
- upper triangular (matrix) → άνω τριγωνικός — άνω τριγωνικός πίνακας

## chapter_mdl-linear-algebra/mdl-spectra-in-practice.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- column-stochastic → κατά στήλες στοχαστικός — κατά στήλες στοχαστικός πίνακας
- damped (PageRank matrix) → αποσβεσμένος — αποσβεσμένος πίνακας Google (χωρίς απόσβεση = undamped)
- diagonalizable → διαγωνιοποιήσιμος — διαγωνιοποιήσιμος πίνακας
- eigenpair → ιδιοζεύγος — το ιδιοζεύγος (ζεύγος ιδιοτιμής και ιδιοδιανύσματος)
- gap ratio → λόγος κενού — ο λόγος κενού $|\lambda_2/\lambda_1|$ στη μέθοδο των δυνάμεων
- Gershgorin disc → δίσκος Gershgorin — ο δίσκος Gershgorin (θεώρημα του Gershgorin = Gershgorin's theorem)
- Jordan block → μπλοκ Jordan — το μπλοκ Jordan, τα μπλοκ Jordan
- modulus (complex number / eigenvalue) → μέτρο — το μέτρο ιδιοτιμής (διακρίνεται από την απόλυτη τιμή = absolute value)
- Perron–Frobenius theorem → θεώρημα των Perron–Frobenius — το θεώρημα των Perron–Frobenius
- Rayleigh quotient → πηλίκο Rayleigh — το πηλίκο Rayleigh
- spectral radius → φασματική ακτίνα — η φασματική ακτίνα $\rho(\mathbf{A})$
- strictly diagonally dominant → αυστηρά διαγωνίως κυρίαρχος — αυστηρά διαγωνίως κυρίαρχος πίνακας
- strictly dominant (eigenvalue) → αυστηρά κυρίαρχος — αυστηρά κυρίαρχη ιδιοτιμή
- transient growth → μεταβατική αύξηση — η μεταβατική αύξηση (συνεπές με μεταβατικός = transient)
- unitary (matrix / eigenbasis) → ορθομοναδιαίος — ορθομοναδιαίος πίνακας, ορθομοναδιαία ιδιοβάση (διακρίνεται από μοναδιαίος = unit)

## chapter_appendix-tools-for-deep-learning/index.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- artifact (ML / software) → τεχνούργημα — το τεχνούργημα, τα τεχνουργήματα (εξωτερικά τεχνουργήματα, τεχνουργήματα ανοιχτών βαρών)
- kernel (Jupyter / GPU / OS) → kernel — το kernel, τα kernels (el/style.md §10.1· διακρίνεται από τον πυρήνα συνέλιξης)
- pinning (version / SHA) → καθήλωση — η καθήλωση εκδόσεων / SHA
- speculative decoding → κερδοσκοπική αποκωδικοποίηση — η κερδοσκοπική αποκωδικοποίηση
- unified memory → ενοποιημένη μνήμη — η ενοποιημένη μνήμη
- workload → φόρτος εργασίας — ο φόρτος εργασίας

## chapter_appendix-tools-for-deep-learning/hosted-notebooks.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- checkpoint (training / saved state) → checkpoint — το checkpoint, τα checkpoints (ουδέτερο, με αγγλικό πληθυντικό -s· σύμφωνο με το checkpointing στο el/style.md §5.1–§5.2)
- coding agent → πράκτορας προγραμματισμού — ο πράκτορας προγραμματισμού (από agent → πράκτορας)
- compute unit → μονάδα υπολογισμού — η μονάδα υπολογισμού, οι μονάδες υπολογισμού (Google Colab)
- container → container — το container, τα containers (ουδέτερο, με αγγλικό πληθυντικό -s· el/style.md §5.2)
- durable storage → μόνιμος χώρος αποθήκευσης / μόνιμη αποθήκευση — χώρος που επιβιώνει μετά τη λήξη συνεδρίας
- free tier / paid tier → δωρεάν βαθμίδα / βαθμίδα επί πληρωμή — η βαθμίδα (αποφεύγεται η επικάλυψη με το επίπεδο = layer)
- hosted notebook → φιλοξενούμενο σημειωματάριο — το φιλοξενούμενο σημειωματάριο (σύμφωνο με το el/strings.yml)
- idempotent → ταυτοδύναμος — ταυτοδύναμο κελί ρύθμισης
- kernel (Jupyter) → kernel — το kernel (el/style.md §10.1· διακρίνεται από τον πυρήνα συνέλιξης)
- mount (filesystem / Drive) → προσαρτώ / προσάρτηση — η προσάρτηση του Drive
- pin (version / runtime) → κλειδώνω / κλείδωμα — κλειδωμένες εκδόσεις βιβλιοθηκών, κλείδωμα έκδοσης περιβάλλοντος εκτέλεσης
- preemption → προεκτόπιση — η προεκτόπιση (ανάκληση εικονικής μηχανής από τον πάροχο)
- quota → ποσόστωση — η ποσόστωση, οι ποσοστώσεις (διακρίνεται από τα όρια χρήσης = usage limits)
- runtime → περιβάλλον εκτέλεσης — το περιβάλλον εκτέλεσης (hosted runtime → φιλοξενούμενο περιβάλλον εκτέλεσης, local runtime → τοπικό περιβάλλον εκτέλεσης)
- scratch disk / scratch space → προσωρινός δίσκος / προσωρινός χώρος — εφήμερος τοπικός χώρος αποθήκευσης
- setup cell → κελί ρύθμισης — το κελί ρύθμισης, τα κελιά ρύθμισης
- software image / container image → είδωλο λογισμικού / είδωλο container — το είδωλο (διακρίνεται από την εικόνα = image ως δεδομένα)
- VM / virtual machine → VM / εικονική μηχανή — η VM, οι VM (θηλυκό από το «μηχανή», χωρίς -s στον πληθυντικό· el/style.md §5.2)

## chapter_appendix-tools-for-deep-learning/developers-guide.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- artifact (build output) → παράγωγο / παράγωγο αρχείο — τα παράγωγα (αρχεία) που παράγει το σύστημα δόμησης
- branch (Git) → κλάδος — ο κλάδος στο Git
- build / build system → δόμηση / σύστημα δόμησης — η δόμηση, το σύστημα δόμησης, επαναδόμηση (rebuild)
- coding agent → πράκτορας προγραμματισμού — ο πράκτορας προγραμματισμού (από πράκτορας = agent)
- commit (Git) → commit — το commit, τα commits (ουδέτερο, αμετάβλητο με πληθυντικό -s· el/style.md §5.2)
- committed output → καταχωρισμένη έξοδος — οι καταχωρισμένες έξοδοι (στο αποθετήριο Git)
- diff (Git) → diff — το diff, τα diffs (ουδέτερο, αμετάβλητο με πληθυντικό -s· el/style.md §5.2)
- fork (Git) → fork — το fork (ουδέτερο, αμετάβλητο· el/style.md §5.2)
- output fingerprinting → αποτύπωμα εξόδων — το αποτύπωμα εξόδων
- pull request / PR → pull request / PR — το pull request, τα pull requests· το PR, τα PR (χωρίς -s στο ακρωνύμιο· el/style.md §5.2)
- repository → αποθετήριο — το αποθετήριο, του αποθετηρίου
- stale (output / notebook / cell) → παρωχημένος — παρωχημένες έξοδοι, παρωχημένα σημειωματάρια, παρωχημένα κελιά
- version control → έλεγχος εκδόσεων — ο έλεγχος εκδόσεων

## chapter_appendix-tools-for-deep-learning/software-ecosystem.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- artifact (model / software) → τεχνούργημα — το τεχνούργημα, τα τεχνουργήματα (εξωτερικά τεχνουργήματα, τεχνούργημα μοντέλου)
- backbone (vision / model) → κορμός — ο κορμός, οι κορμοί όρασης (vision backbones)
- chat template → πρότυπο συνομιλίας — το πρότυπο συνομιλίας
- commit (Git) → commit — το commit, τα commits (ουδέτερο, αμετάβλητο με αγγλικό πληθυντικό -s· el/style.md §5.2)
- contamination (benchmark / test-set) → μόλυνση — η μόλυνση (μόλυνση συνόλου ελέγχου, ανθεκτικό στη μόλυνση)
- leaderboard → πίνακας κατάταξης — ο πίνακας κατάταξης, οι πίνακες κατάταξης
- model card → κάρτα μοντέλου — η κάρτα μοντέλου, οι κάρτες μοντέλων
- pin / pinning (revision / commit) → καθηλώνω / καθήλωση — καθήλωση έκδοσης ή commit (διακρίνεται από το κλείδωμα = lock)
- preprint → προδημοσίευση — η προδημοσίευση, οι προδημοσιεύσεις
- repository → αποθετήριο — το αποθετήριο, τα αποθετήρια
- revision (version control) → αναθεώρηση — η αναθεώρηση, αμετάβλητη αναθεώρηση

## chapter_mdl-linear-algebra/further-reading.md#u02 (gemini gemini-4-neon (high), 2026-11-28)

- core matrix → πίνακας-πυρήνας — ο πίνακας-πυρήνας (σε αποσύνθεση CUR· παράλληλα προς τανυστής-πυρήνας = core tensor)
- leverage score → βαθμολογία μόχλευσης — οι βαθμολογίες μόχλευσης (με επεξήγηση leverage scores στην πρώτη εμφάνιση)
- LoRA / PiSSA / DoRA → LoRA / PiSSA / DoRA — η LoRA, η PiSSA, η DoRA (θηλυκό, από το «προσαρμογή» / «μέθοδος»· el/style.md §5.2)
- multi-head latent attention → λανθάνουσα προσοχή πολλαπλών κεφαλών — η λανθάνουσα προσοχή πολλαπλών κεφαλών (με επεξήγηση multi-head latent attention στην πρώτη εμφάνιση)
- polar factor → πολικός παράγοντας — ο πολικός παράγοντας $\mathbf{U}\mathbf{V}^\top$
- sketch (randomized linear algebra) → sketch — το sketch (ουδέτερο, αμετάβλητο σε λατινική γραφή, σε συμφωνία με το sketching· el/style.md §5.2)
- truncated SVD → περικομμένη SVD — η περικομμένη SVD (από «ανάλυση ιδιαζουσών τιμών»)

## chapter_appendix-tools-for-deep-learning/cloud-instances.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- cloud computing → υπολογιστική στο cloud — η υπολογιστική στο cloud (σύμφωνο με cloud → cloud στο el/decisions.md)
- egress / egress fees → έξοδος δεδομένων / τέλη εξόδου δεδομένων — η έξοδος δεδομένων (με επεξήγηση egress στην πρώτη εμφάνιση), τα τέλη εξόδου δεδομένων
- hyperscaler → hyperscaler — ο hyperscaler, οι hyperscalers (αρσενικό, από το «πάροχος», με αγγλικό πληθυντικό -s· el/style.md §5.2)
- hypervisor → hypervisor — ο hypervisor (αρσενικό, σε λατινική γραφή· el/style.md §5.2)
- instance (cloud VM) → στιγμιότυπο — το στιγμιότυπο (ενοικιαζόμενο στιγμιότυπο, στιγμιότυπο spot· διακρίνεται από snapshot = στιγμιότυπο δίσκου)
- marketplace (cloud GPU) → marketplace — το marketplace, τα marketplaces (ουδέτερο, με αγγλικό πληθυντικό -s· διακρίνεται από rental market = αγορά ενοικίασης· el/style.md §5.2)
- on-demand → κατά απαίτηση — τιμές GPU κατά απαίτηση (με επεξήγηση on-demand στην πρώτη εμφάνιση)
- smoke test / smoke testing → smoke test / smoke testing — το smoke test (ουδέτερο, σε λατινική γραφή· el/style.md §5.2)
- spot (capacity / instance) → spot — χωρητικότητα spot, στιγμιότυπο spot, VM spot (αμετάβλητο μετά το ελληνικό ουσιαστικό· el/style.md §5.3)
- trust boundary → όριο εμπιστοσύνης — το όριο εμπιστοσύνης, τα όρια εμπιστοσύνης
- wall time / wall-clock time → πραγματικός χρόνος — ο πραγματικός χρόνος εκτέλεσης $T_{\text{wall}}$

## chapter_appendix-tools-for-deep-learning/interactive-development.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- kernel (Jupyter / execution process) → kernel — το kernel, τα kernels (ουδέτερο, σε συμφωνία με το GPU/OS kernel στο el/style.md §10.1· διακρίνεται από τον πυρήνα συνέλιξης)
- script (program) → script — το script, τα scripts (ουδέτερο, el/style.md §5.2· αποφεύγεται σύγχυση με το «σενάριο»)
- magic (IPython magic command) → μαγική εντολή — η μαγική εντολή, οι μαγικές εντολές (π.χ. `%debug`, `%timeit`)
- traceback / stack trace → ίχνος στοίβας — το ίχνος στοίβας (συνεπές με stack = στοίβα και trace = ίχνος)
- stack frame → πλαίσιο στοίβας — το πλαίσιο στοίβας
- breakpoint → σημείο διακοπής — το σημείο διακοπής, τα σημεία διακοπής
- port forwarding (SSH) → προώθηση θυρών — η προώθηση θυρών SSH (SSH tunnel → σήραγγα SSH, tunnel over SSH → διοχέτευση μέσω SSH)
- bind (network interface / port) → πρόσδεση / προσδένω — πρόσδεση στο `--ip 127.0.0.1` (διακρίνεται από τη δέσμευση μεταβλητής = variable binding)

## chapter_appendix-tools-for-deep-learning/hardware.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- break-even (hardware cost) → σημείο απόσβεσης — το σημείο απόσβεσης ενοικίασης έναντι αγοράς
- coding agent → πράκτορας προγραμματισμού — ο πράκτορας προγραμματισμού (από «ο πράκτορας», el/style.md §8)
- discrete GPU → διακριτή GPU — η διακριτή GPU, οι διακριτές GPU
- LoRA / QLoRA → LoRA / QLoRA — η LoRA, η QLoRA (θηλυκό, από το «μέθοδος» / «προσαρμογή»· el/style.md §5.2)
- prefill → prefill — το prefill (ουδέτερο, αμετάβλητο με λατινικούς χαρακτήρες, σύμφωνο με το γλωσσάριο· el/style.md §5.2)
- ridge point (roofline model) → σημείο κορυφογραμμής — το σημείο κορυφογραμμής στο μοντέλο roofline
- unified memory → ενοποιημένη μνήμη — η ενοποιημένη μνήμη, συστήματα / μηχανήματα ενοποιημένης μνήμης
- workload → φόρτος εργασίας — ο φόρτος εργασίας
- workstation → σταθμός εργασίας — ο σταθμός εργασίας

## chapter_mdl-linear-algebra/mdl-eigendecomposition.md#u01 (gemini gemini-4-neon (high), 2026-11-28)

- algebraic multiplicity / geometric multiplicity → αλγεβρική πολλαπλότητα / γεωμετρική πολλαπλότητα — η αλγεβρική πολλαπλότητα $a(\lambda)$, η γεωμετρική πολλαπλότητα $g(\lambda)$
- characteristic polynomial → χαρακτηριστικό πολυώνυμο — το χαρακτηριστικό πολυώνυμο $p(\lambda) = \det(\mathbf{A} - \lambda\mathbf{I})$
- diagonalizable / diagonalization / diagonalizability → διαγωνιοποιήσιμος / διαγωνιοποίηση / διαγωνιοποιησιμότητα — διαγωνιοποιήσιμος πίνακας
- eigenpair → ιδιοζεύγος — το ιδιοζεύγος $(\lambda, \mathbf{v})$, τα ιδιοζεύγη
- eigenspace → ιδιοχώρος — ο ιδιοχώρος μιας ιδιοτιμής
- eigen-coordinate / eigen-expansion → ιδιοσυντεταγμένη / ιδιοανάπτυγμα — η ιδιοσυντεταγμένη, το ιδιοανάπτυγμα
- indefinite (matrix / quadratic form) → απροσδιόριστος — απροσδιόριστος πίνακας, απροσδιόριστη τετραγωνική μορφή
- Jordan block / Jordan normal form / real Jordan form → μπλοκ Jordan / κανονική μορφή Jordan / πραγματική μορφή Jordan — el/style.md §5.1, §8
- nilpotent → μηδενοδύναμος — μηδενοδύναμος πίνακας, μηδενοδύναμη μετατόπιση
- normal (matrix) → κανονικός — κανονικός πίνακας (παράλληλα προς μη κανονικός = non-normal)
- orthogonal complement → ορθογώνιο συμπλήρωμα — το ορθογώνιο συμπλήρωμα $\mathbf{v}_1^\perp$
- similar (matrices) / similarity invariant → όμοιος / αναλλοίωτο ομοιότητας — όμοιοι πίνακες, τα αναλλοίωτα ομοιότητας
- superdiagonal → υπερδιαγώνιος — η υπερδιαγώνιος (θηλυκό, όπως η διαγώνιος· el/style.md §2)
- transient growth / transient amplification → μεταβατική αύξηση / μεταβατική ενίσχυση — συνεπές με το transient → μεταβατικός
- trough (quadratic surface) → αύλακα — η αύλακα (παράλληλα προς κοιλότητα = bowl και σάγμα = saddle)

## chapter_mdl-linear-algebra/mdl-geometry-linear-algebraic-ops.md#u03 (gemini gemini-4-neon (high), 2026-11-28)

- Archimedes → Αρχιμήδης — ο Αρχιμήδης (αρχαίο ελληνικό όνομα, el/style.md §8)
- isotropic → ισοτροπικός — ισοτροπική γραμμή βάσης, ισοτροπικά δεδομένα
- positive orthant → θετικός ορθάντης — ο θετικός ορθάντης (με επεξήγηση positive orthant στην πρώτη εμφάνιση)
- radian → ακτίνιο — το ακτίνιο, τα ακτίνια
- retrieval index → ευρετήριο ανάκτησης — το ευρετήριο ανάκτησης (διακρίνεται από index = δείκτης σε πίνακα/ακολουθία)
- tail bound → φράγμα ουράς — το φράγμα ουράς
- unit sphere → μοναδιαία σφαίρα — η μοναδιαία σφαίρα
