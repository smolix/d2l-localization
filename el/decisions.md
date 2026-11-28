# Decisions log: Ελληνικά (el)

Binding like a verified glossary entry (TRANSLATING.md §7). The lexicon below has one line per English term and sense, `- english / variant (sense) → term — note`; a work file shows only the lines whose English occurs in its unit. `l10n apply` appends a section per unit after the lexicon; each chapter's editorial pass folds them in with `bin/l10n fold el <lines>` (DESIGN.md §5).

## Lexicon

<!-- l10n:lexicon -->
- array → πίνακας — για πίνακες NumPy/τανυστών· γράφουμε «πίνακας τιμών» για table όταν συνυπάρχουν
- banded matrix → ταινιωτός πίνακας — όρος αριθμητικής γραμμικής άλγεβρας (εναλλ. ζωνικός πίνακας)
- bias-variance trade-off → αντιστάθμιση μεροληψίας–διακύμανσης — el/style.md §14
- built-in → ενσωματωμένος
- deep learning → βαθιά μάθηση — η βαθιά μάθηση (el/style.md §5.4, §13.13)
- derive / derivation → εξάγω / εξαγωγή — εξάγουμε, εξαγάγαμε, εξαγωγή· ποτέ παράγω/παραγωγή (el/style.md §5.4, §14)
- dimension → διάσταση — η διάσταση, οι διαστάσεις
- edge detection → ανίχνευση ακμών — el/style.md §9
- edge map → χάρτης ακμών — el/style.md §3
- effective receptive field → ενεργό υποδεκτικό πεδίο — el/style.md §10.1, §14
- element / entry → στοιχείο — το στοιχείο πίνακα, διανύσματος ή τανυστή
- error → σφάλμα — το σφάλμα
- exploitation (RL) → εκμετάλλευση — εξερεύνηση–εκμετάλλευση (exploration–exploitation)
- flatten → ισοπεδώνω / ισοπέδωση — ισοπεδωμένος (el/style.md §5.4, §14)
- flipped kernel → ανακλασμένος πυρήνας — el/style.md §10.1, §14 (όχι ανεστραμμένος ή ανάστροφος)
- GPU memory → μνήμη GPU — el/style.md §5.3
- implement → υλοποιώ — υλοποίηση (el/style.md §5.4)
- index (position) → δείκτης — ο δείκτης σε πίνακα ή ακολουθία
- inference (model execution) → συμπερασμός — ο συμπερασμός (el/style.md §10.1)
- inference (statistics) → συμπερασματολογία — η στατιστική συμπερασματολογία (el/style.md §10.1)
- locally connected layer → τοπικά συνδεδεμένο επίπεδο
- machine learning → μηχανική μάθηση — η μηχανική μάθηση (el/style.md §5.4, §13.13)
- memory → μνήμη — η μνήμη (υπολογιστή ή μοντέλου)
- module (nn.Module) → module — το module, τα modules (όχι μονάδα, που είναι το unit· el/style.md §10.1, §14)
- offset / shift → μετατόπιση — η μετατόπιση
- optimizer → βελτιστοποιητής — ο βελτιστοποιητής (el/style.md §5.3)
- panel (of a figure) → μέρος — το μέρος (a), (b), (c) (el/style.md §8, §14)
- patch matrix → πίνακας τεμαχίων — el/style.md §14
- patch size → μέγεθος τεμαχίου — el/style.md §14
- patch tokens → tokens τεμαχίων — el/style.md §14
- patchify → τεμαχισμός σε τεμάχια — el/style.md §14
- post-training → μετα-εκπαίδευση — η μετα-εκπαίδευση
- section → ενότητα — η ενότητα (el/style.md §4, §8)
- sliding window → κυλιόμενο παράθυρο — του κυλιόμενου παραθύρου (el/style.md §14)
- standard normal distribution → τυπική κανονική κατανομή
- Toeplitz matrix → πίνακας Toeplitz — ο πίνακας Toeplitz
- tokenizer → tokenizer — ο tokenizer, οι tokenizers (ή κατατμητής σε tokens στην πρώτη εμφάνιση)
- trade-off → αντιστάθμιση — η αντιστάθμιση (el/style.md §10.1, §14)
- unit (of a network) → μονάδα — η μονάδα, κρυφή μονάδα (el/style.md §10.1)
<!-- l10n:lexicon-end -->
