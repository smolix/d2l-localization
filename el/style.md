# Style guide: Modern Greek (el)

Draft of 2026-11-26 (Fable 5.2), confirmed with author rulings on 2026-11-27
(recorded in §13). Translators read this with every unit (TRANSLATING.md §7–§8).
Each rule has one reason and one example (English → Greek, or ✗ wrong / ✓ right).
Examples marked F, O or S are real sentences from the translation test
`evals/el-conv-layer/` (Fable, Opus, Sonnet).

Order of authority: the decisions log, then this guide, then the glossary. The
glossary says *what* a term is; this guide says *how to choose, place and
inflect* it. On 2026-12-02, the 1,216-concept Greek glossary
(`glossary/terms/el.jsonl`, `glossary/review/el-master-glossary.md`) was
verified against Greek university curricula and open academic textbooks (§11,
§16): externally attested mathematical, statistical, and deep-learning terms
are `verified_external`, Latin-script names and acronyms are `invariant`, and
zero concepts remain `unresolved`.

## 1. Register

**Decision: authorial «εμείς», the reader in the second person plural, standard
Modern Greek (κοινή νεοελληνική).** Reason: this is the register of Greek
university textbooks and lecture notes; the first person plural carries the
book's "we work through this together" tone, and the singular «εσύ» is the tone
of blogs. The pronouns themselves are dropped: the verb ending shows the person.

| English | Greek | Example |
|---|---|---|
| we + action in the text | first person plural, present tense, no «εμείς» | "We implement cross-correlation." → Υλοποιούμε την ετεροσυσχέτιση. ✗ Εμείς υλοποιούμε … |
| "let us", "let's" | «ας» + verb | "Let us look at the gradient." → Ας δούμε την κλίση. |
| "we will see", "we will use" | «θα» + verb, or the present | "Now we see what that formula actually computes." → Τώρα θα δούμε τι υπολογίζει πραγματικά αυτός ο τύπος. (F) |
| "you" = the reader (advice, a question, exercises) | second person plural verb, lower-case, no «εσείς»; never the singular | "Notice that the output shrinks." → Παρατηρήστε ότι η έξοδος συρρικνώνεται. ✗ Παρατήρησε … |
| "you can", "one can" = anyone | «μπορούμε να», or the verb itself | "You can verify this numerically." → Αυτό επαληθεύεται αριθμητικά. |
| "our model", "its input" | the article; «μας», «του» only where the owner matters | "our MLP weights" → τα βάρη του MLP |
| "we recommend", "we believe" | first person plural | "We recommend AdamW." → Συνιστούμε τον AdamW. |
| "we" = people, the field | «οι άνθρωποι», «η έρευνα», «εμείς οι άνθρωποι» | "We humans attend selectively." → Εμείς οι άνθρωποι προσέχουμε επιλεκτικά. |

**Sentence shape** (each point is checkable):

- **Verbs, not noun chains.** At most two genitives in a row. ✗ η αλλαγή του
  σχήματος της εξόδου του επιπέδου ✓ το σχήμα που δίνει το επίπεδο στην έξοδο.
- **Active with «εμείς».** Passive only where the agent does not matter (Το
  μοντέλο προεκπαιδεύτηκε στο ImageNet); no passive with an «από» agent that
  is "we".
- **One «-οντας/-ώντας» participle per sentence at most**, and only with the
  subject of the main verb. English "-ing" clauses become «αν», «όταν», «με»
  + noun, or a second main clause. ✓ Αν από κάθε εικονοστοιχείο αφαιρέσουμε
  τον δεξιό του γείτονα, παίρνουμε μηδέν … (F, for "Subtracting each pixel's
  right-hand neighbor yields zero …").
- **«που» for relative clauses**; «ο οποίος» only after a preposition or
  where «που» would be ambiguous (της οποίας οι τέσσερις μεσαίες στήλες).
- **No indefinite article where Greek needs none**: predicates, headings,
  slide titles. "The input is a matrix" → Η είσοδος είναι πίνακας.
  ✓ Κατασκευή συνθετικής εικόνας με κατακόρυφες ακμές (O)
  ✗ Κατασκευή μιας συνθετικής εικόνας … (F).
- **No katharevousa forms outside fixed mathematical phrases.** Write της
  συνάρτησης, της βάσης, της σύγκλισης (✗ -εως); μπορεί (✗ δύναται); έτσι
  (✗ ούτως). Fixed phrases stay: έστω, άρα, εκ των προτέρων, εκ των υστέρων,
  εξ ορισμού, ως προς, κατά μέσο όρο.
- **No colloquial elision.** Write από το, σε αυτό, και αν (✗ απ' το, σ' αυτό,
  κι αν); for "that is why" write επομένως or για αυτό τον λόγο.

## 2. Orthography

Monotonic orthography, as the current school grammar teaches it.

| Item | Rule | Example |
|---|---|---|
| Accent | Every word of two or more syllables has exactly one accent mark; monosyllables have none, except «ή» (or), and interrogative «πού», «πώς» (also in indirect questions). | δείχνουμε πώς μια συνέλιξη γίνεται … ; το επίπεδο που μαθαίνει ; ή … ή |
| Second accent before an enclitic | A proparoxytone word (stressed on the third phonological syllable from the end) takes a second accent when a post-nominal or post-verbal enclitic pronoun («μου, μας, του, της, τους, το, τον, την») follows. **Never** add a second accent before a proclitic article introducing a following genitive noun phrase (`✓ το μέγεθος της παρτίδας`, `✗ το μέγεθός της παρτίδας`), and count synized `-εια/-οια` endings (`διάρκεια`, `συνέπεια`, `ακρίβεια`, `απώλεια`) as one phonological syllable (`✓ κατά τη διάρκεια της εκπαίδευσης`, `✓ η απώλειά του`). | το εμπρόσθιο πέρασμά της ; οι παράμετροί του ; πολλαπλασιάζοντάς τον (F) |
| Capitals | A capital initial vowel keeps its accent: Έξοδος, Άρα, Όταν, Ήδη, Ύψος. The article «Η» has none; «Ή» is "or". Never set a word, heading or slide title in all capitals (capitals-only text drops accents and cannot be searched); acronyms are the only all-capital words. | ✗ ΣΥΝΕΛΙΞΗ ✗ Εξοδος ✓ Συνέλιξη, Έξοδος |
| Diaeresis | Keep it where the vowels are separate sounds, also on capitals. | δυϊκός, μπεϋζιανός, προϋπόθεση, προϊόν ; ✓ Δυϊκή θεώρηση (F) ✗ Δυική οπτική (O) |
| «ότι» / «ό,τι» | «ότι» = that; «ό,τι» = whatever, with a comma and no space. | Παρατηρήστε ότι … ; ό,τι μαθαίνει το δίκτυο |
| Final -ν | Always kept in τον, έναν, αυτόν, δεν, μην, σαν. In την, στην, αυτήν it is kept before a vowel and before κ, π, τ, ξ, ψ, μπ, ντ, γκ, τσ, τζ, and dropped otherwise. **Before math, code, a reference, a digit or a Latin-script word it is always kept**, because the reader decides how to pronounce the token. | τη συνέλιξη, στη μνήμη, την έξοδο, την κλίση ; την $\mathbf{X}$, την `corr2d`, στην :numref:`sec_padding`, την GPU ; ✗ τη $6 \times 8$ εικόνα |
| Feminine nouns in -ος | They take feminine articles and adjectives; the plural is -οι, -ων, -ους. | η παράμετρος, οι παράμετροι, τις παραμέτρους (✗ οι παράμετρες, ✗ τους παραμέτρους) ; η μέθοδος, η είσοδος, η έξοδος, η παράγωγος, η υπερπαράμετρος, η διάμετρος, η διαγώνιος, η περίοδος |
| Neuter nouns in -ος, -μα | το μέγεθος, του μεγέθους, τα μεγέθη, των μεγεθών; το βάρος, τα βάρη, των βαρών; το διάνυσμα, του διανύσματος, των διανυσμάτων. | τα βάρη του πυρήνα ; το μέτρο των διανυσμάτων |
| Stress shift | Inflection moves the accent; write the inflected form, not the lemma with an ending. | ο πίνακας, των πινάκων ; το επίπεδο, των επιπέδων ; η παράμετρος, των παραμέτρων |
| Fixed spellings | μείγμα, βαθιά μάθηση (της βαθιάς), απευθείας, καταρχάς, εξαρχής, όσον αφορά, ωστόσο, δύο, τρεις, τέσσερις (neuter τρία, τέσσερα), μια (article), μία (the number, when stressed), and geminate `ρρ` when `προ-` joins a `ρ-` stem (`προρρύθμιση`, `προρρυθμιστής`, `προρρυθμισμένος`). | ✗ μίγμα, βαθειάς, απ' ευθείας, δυο, προρύθμιση, προρυθμισμένος |
| Script hygiene | A Greek word contains Greek letters only and a Latin term Latin letters only: never a Latin o, a, v, A, B, E, H, K, M, N, P, T, X inside a Greek word or the Greek look-alike inside GPU, MLP, Adam. μ is U+03BC, never the micro sign U+00B5. | searches and the glossary check fail on mixed-script words |

## 3. Punctuation and typography

| Item | Rule | Example |
|---|---|---|
| Question mark | The Greek question mark is `;`, typed as the ASCII semicolon U+003B (the key on the Greek layout). Never `?` in Greek text and never U+037E. It stands outside code and math. | "Can gradient descent recover the kernel from `(X, Y)`?" → Μπορεί η κατάβαση κλίσης να ανακτήσει τον πυρήνα από το ζεύγος `(X, Y)`; |
| English semicolon | **Never copy an English `;`: in Greek it turns the clause into a question.** Use a full stop, or the ano teleia `·` typed as U+00B7 (not U+0387), attached to the word before it and followed by a space. At most one ano teleia per sentence. | "… in its forward pass; a layer with a kernel of height $h$ …" → … στο εμπρόσθιο πέρασμά της· ένα επίπεδο με πυρήνα ύψους $h$ … (F, O, S) |
| Separator dot | The English slide separator ` · ` (same character, spaces on both sides) is copied as it is. | **2D ετεροσυσχέτιση · ανίχνευση ακμών · im2col** |
| Quotation marks | «…» (U+00AB, U+00BB) without inner spaces; inside them “…”. Never "…" or „…“. The full stop goes outside unless a whole sentence is quoted. Book titles in italics as in the source. | call it a "convolution" → την ονομάζουμε «συνέλιξη» |
| Quotes in attributes | A slide `title="…"` is delimited by ASCII `"`; inside it use «…» only. | `title="Τι σημαίνει «βαθύ»;"` |
| Dash | Never the em dash `—`. Rewrite with a comma, a colon, parentheses or an ano teleia; where a dash is needed, an en dash with spaces ( – ), at most once per paragraph. | ✗ … κατά το εμπρόσθιο πέρασμα — ένας όρος που δανειζόμαστε … (O) ✓ … κατά το εμπρόσθιο πέρασμα· ο όρος είναι δάνειο από τη νευροφυσιολογία (F) |
| Pairs and ranges | En dash without spaces. | ζεύγος εισόδου–εξόδου ; μορφή πίνακα–διανύσματος ; 40–55 |
| Comma | Greek rules: none before «ότι», «πως», «να», «αν» that introduce an object clause; none before «και» in a list; one before «αλλά», «όμως», «ενώ», «επειδή», «ώστε», and around a non-restrictive «που» clause; none after a short fronted adverbial. | ✗ Παρατηρήστε, ότι … ; "Adam, RMSProp, and SGD" → Adam, RMSProp και SGD ; "In this section, we implement …" → Σε αυτή την ενότητα υλοποιούμε … |
| Colon | Lower case after a colon in running text. After a bold lead-in (`**…:**`) keep the capital when a sentence follows, as in the English. | δύο αρχές: την ισομεταβλητότητα και την τοπικότητα ; **Αγκύρωση πάνω αριστερά:** Οι δείκτες … (F) |
| Abbreviations | In body text write them out: για παράδειγμα, δηλαδή, και ούτω καθεξής. Abbreviations without inner spaces (π.χ., δηλ., κ.λπ., κ.ά., βλ., πρβλ.) only inside parentheses, captions, slides and tables. "i.e." → δηλαδή; "e.g." → για παράδειγμα; "cf." → πρβλ.; "etc." → κ.λπ.; "vs." → έναντι (titles), σε σύγκριση με (prose); "&" → και. | ✓ (βλ. :numref:`tab_x`) ✗ π. χ. |
| Spaces | One ordinary space after punctuation, none before `;`, `·`, `:`, `,`, `.` and none before `%`. Do not type no-break or narrow spaces; the build adds them (§12). | 92,3% ; 24 GiB ; 10.000 |
| Emphasis | Keep `*…*` and `**…**` on the corresponding word(s), around the whole inflected word; add none. The English gloss stays outside the markers. | "an *edge map*" → έναν *χάρτη ακμών* (edge map) ; ✗ `*χάρτη*ς` |
| Sentence case | Greek has no title case: capitalise the first word and proper names only, in headings, captions, slide titles and kickers. Names of months and days are capitalised; language and nationality adjectives are not (ο αγγλικός όρος). | "Feature Maps and Receptive Fields" → Χάρτες χαρακτηριστικών και υποδεκτικά πεδία |

**Math and code in a sentence.**

- A symbol or code name takes the article of the noun it stands for: η
  $\mathbf{X}$ (είσοδος), ο $\mathbf{K}$ (πυρήνας), ο $\mathbf{W}$ (πίνακας),
  το $\mathbf{x}$ (διάνυσμα), η $f$ (συνάρτηση), η $p$ (κατανομή), η `corr2d`
  (συνάρτηση), η `Conv2D` (κλάση); a scalar or an unnamed quantity is neuter
  (το $n$, το $k$). Name the noun at the first mention (ο πυρήνας
  $\mathbf{K}$); afterwards the article alone carries case: της $\mathbf{X}$
  με τον $\mathbf{K}$ (F). Record an unusual choice in DECISIONS.
- No Greek ending on a symbol or on code: ✗ `corr2d`-ς.
- A size or dimension follows its noun: πυρήνας $2 \times 2$, είσοδος
  $3 \times 3$, εικόνα $6 \times 8$, χώρος $d$ διαστάσεων. ✗ τον
  $3 \times 3$ τανυστή εισόδου ✓ τον τανυστή εισόδου `X` μεγέθους
  $3 \times 3$ (keep the English order of the protected tokens: see below).
- Protected math is copied as it is, even when it contains English: "the
  $i^{\textrm{th}}$ layer" → το $i^{\textrm{th}}$ επίπεδο. Do not change it
  and do not report it in NOTES.
- Token order: the check compares the order of math, code and references with
  the English. Greek word order is free enough to keep it; restructure before
  reordering, and name the block in NOTES if a reorder is unavoidable. End
  the sentence before a display equation when the Greek verb would have to
  follow it: "… is given by $$…$$ where $n$ is …" → … δίνεται από τη σχέση
  $$…$$ Εδώ $n$ είναι ….
- After a reference or inline math put a space or punctuation, never a letter.

## 4. Cross-references

**The label words are fixed: Ενότητα, Κεφάλαιο, Σχήμα, Πίνακας, Εξίσωση.**
They are Quarto's Greek defaults (`_language-el.yml`: `crossref-sec-prefix`,
`crossref-ch-prefix`, `crossref-fig-title`, `crossref-tbl-title`,
`crossref-eq-prefix`), checked with a test render of Quarto under `lang: el`.
Do not change them in `el/strings.yml`: every article in the translated text
depends on their gender. In particular not «Εικόνα» for figures (it is the
book's word for *image*) and not «Παράγραφος» for sections.

The build prints the word in one fixed form and cannot inflect it. **So a
reference stands only where that form is correct, with the article of the
printed word, and never in the genitive.** Unlike in German, the article is
written: the label prefix shows which word will be printed.

| Label | The build prints | Gender, case | Write |
|---|---|---|---|
| `sec_…`, `subsec_…` | Ενότητα 7.2 | feminine; nominative or accusative | στην :numref:`sec_x`, η :numref:`sec_x`, από την :numref:`sec_x` |
| `chap_…` | Κεφάλαιο 7 | neuter; nominative or accusative | στο :numref:`chap_x`, το :numref:`chap_x` |
| `fig_…`, `img_…` | Σχήμα 7.2.1 | neuter; nominative or accusative | στο :numref:`fig_x`, το :numref:`fig_x` δείχνει … |
| `tab_…`, `table_…` | Πίνακα 7.2.1 (setting in §12) | masculine; **accusative only** | στον :numref:`tab_x`, από τον :numref:`tab_x`, (βλ. :numref:`tab_x`) |
| ``:eqref:`…` `` | Εξίσωση 7.2.1 | feminine; nominative or accusative | την :eqref:`eq_x`, στην :eqref:`eq_x` |
| `§{sec_x}` (slides) | §7.2 | feminine | στην §{sec_x} ; (§{sec_x}) |
| a label without these prefixes (`field_visual`) | look at its `:label:` in the English page (CONTEXT): a figure, a table or a section | as above | … όπως είδαμε στο :numref:`field_visual` (F: it is a figure) |

| English | Greek |
|---|---|
| "In :numref:`sec_why-conv`, we derived …" | Στην :numref:`sec_why-conv` εξαγάγαμε … (F, S) |
| "Figure … counts them" (subject) | Το :numref:`fig_conv_rf_paths` τις μετρά … (F, O) ✗ Η :numref:`fig_conv_rf_paths` τις μετρά (S: prints «Η Σχήμα») |
| "the example of :numref:`fig_correlation`" | στο παράδειγμα από το :numref:`fig_correlation` (F) ✗ στο παράδειγμα του :numref:`fig_correlation` (O: prints «του Σχήμα 7.2.1») |
| "the derivation of :numref:`sec_why-conv`" | στην εξαγωγή που κάναμε στην :numref:`sec_why-conv` (F) ✗ στην παραγωγή της :numref:`sec_why-conv` (O: prints «της Ενότητα 7.1») |
| ":numref:`tab_x` summarizes the results" | Στον :numref:`tab_x` συνοψίζονται τα αποτελέσματα. ✗ Ο :numref:`tab_x` συνοψίζει … (prints «Ο Πίνακα») |
| "the rows of :numref:`tab_x`" | οι γραμμές από τον :numref:`tab_x` |
| "(:numref:`fig_x`)", "(see :numref:`tab_x`)" | (:numref:`fig_x`) ; (βλ. :numref:`tab_x`): a table in parentheses always takes «βλ.» |
| "in :numref:`fig_a` and :numref:`fig_b`" | στο :numref:`fig_a` και στο :numref:`fig_b` (repeat preposition and article) |

- "of" before a reference becomes «από» + accusative, «σε» + accusative, or a
  relative clause (που είδαμε στην …); never «του», «της», «των».
- Do not write a label word of your own: ✗ στο Σχήμα :numref:`fig_x`.
- ``:citet:`…` `` prints the authors and the year (Vaswani κ.ά. (2017)); it
  takes no article. Make it the subject and take the verb's number from the
  English verb: ":citet:`Vaswani.2017` introduced …" → :citet:`Vaswani.2017`
  εισήγαγαν … ; "the model of :citet:`X`" → το μοντέλο που πρότειναν
  :citet:`X`. A ``:cite:`…` `` stands at the end of the clause it supports,
  before the comma or full stop, as in English.
- The book's own shape word is also «σχήμα» (tensor shape, glossary) and its
  matrix word is «πίνακας». The capital and the number mark the reference; if
  both senses meet in one sentence, rephrase the common noun (οι διαστάσεις
  της εξόδου στο :numref:`fig_x`; ο πίνακας τιμών).

## 5. Terminology: Greek term or Latin-script term

### 5.1 How to choose

**Use the Greek term wherever Greek mathematics, statistics, signal processing
or computer-science teaching has one. Keep the English word in Latin script
where Greek technical writing does so. Never transliterate an English term
into Greek letters (✗ τόκεν, ντρόπαουτ, μπατς), and never coin a Greek
compound for a term Greek writing keeps in English.** The glossary decides
each case; for a term without an entry apply the rule, and record the choice
in DECISIONS.

| Case | Rule | Examples |
|---|---|---|
| Established Greek term | Use it and inflect it. | επίπεδο, βάρος, πόλωση, κλίση, συνέλιξη, πυρήνας, απώλεια, ενσωμάτωση, παρτίδα, ρυθμός μάθησης, κατάβαση κλίσης, οπισθοδιάδοση, υπερπροσαρμογή, ομαλοποίηση, προσοχή, πολιτική, ανταμοιβή |
| Kept in Latin script (glossary) | Lower case, with a Greek article, never a Greek ending (§5.2). | token, prompt, dropout, softmax, logit, transformer, perplexity, pipeline, bottleneck, broadcasting, checkpointing, teacher forcing, ground truth, perceptron |
| Names of models, architectures, optimizers, libraries, datasets, metrics; acronyms; code | As in English; never translated in part. | ResNet, BERT, Adam, AdamW, PyTorch, ImageNet, BLEU, ReLU, SGD, MLP, LSTM, GPU, Q-learning, Network in Network |
| Assimilated loans already in Greek dictionaries | Greek letters, as the glossary writes them. | μπλοκ, μάσκα, κανάλι, φίλτρο, μίνι-παρτίδα |

### 5.2 Latin-script nouns: article, gender, number, case

**A Latin-script noun always has its Greek article in running text; the
article carries gender, number and case, and the word itself never changes
except for an English plural -s.** Reason: Greek cannot mark case on a foreign
word, and a bare Latin noun leaves the syntax unreadable.

| Rule | Examples |
|---|---|
| Gender: that of the Greek word the term replaces if there is an obvious one; otherwise neuter. Listed terms are fixed. | το token, το prompt, το dropout, το logit, το softmax, το pipeline, το bottleneck, το perceptron, το broadcasting, το checkpointing, το ground truth ; ο transformer (μετασχηματιστής), ο buffer ; η perplexity, η KV cache (κρυφή μνήμη) |
| Plural: countable common nouns take the English -s; the article shows the rest. | τα tokens, των tokens, τα prompts, τα logits, οι transformers ✗ τα token ✗ τα τόκενς |
| Acronyms never take -s. Gender from the Greek head noun. | το CNN, τα CNN (δίκτυο) ; το MLP, το RNN, το LSTM, το GAN ; η GPU, οι GPU, η CPU (μονάδα) ; η SGD (κατάβαση) ; η ReLU (συνάρτηση) ✗ τα CNNs, οι GPUs |
| Names take an article too, as Greek names do. Models, libraries and datasets are neuter; optimizers masculine; programming languages feminine. | το BERT, του ResNet-18, το PyTorch, το JAX, του Fashion-MNIST ; ο Adam, ο AdamW ; η Python |
| Case is shown by the article only; where no article is possible, add a Greek head noun. | του dropout, με το softmax ; ο ρυθμός dropout ; η συνάρτηση softmax |
| A sentence, heading or bullet does not begin with a lower-case Latin word: begin with the article or a Greek noun. | Το dropout απενεργοποιεί … ; Ο μηχανισμός του dropout |
| No article where Greek would drop it anyway: after «ως», in labels, in table cells, in apposition. | ως token αρχής ; αρχιτεκτονική transformer |

A Latin-script noun not listed: choose by the first rule and record it in
DECISIONS with its gender.

### 5.3 Mixed terms and word order

| Case | Rule | Examples |
|---|---|---|
| Greek head + Latin name or term | Head first, the Latin word after it, no hyphen, no article between. | επίπεδο dropout, μπλοκ transformer, συνάρτηση softmax, απώλεια hinge, κωδικοποίηση one-hot, βελτιστοποιητής Adam, ενεργοποίηση ReLU, μνήμη GPU ✗ dropout επίπεδο, GPU μνήμη, Adam βελτιστοποιητής |
| Greek adjective + Latin noun | Adjective first, agreeing with the fixed gender. | ανεστραμμένο dropout, άγνωστο token, βαθιά CNN |
| Term named after a person | Greek noun + the name in Latin script, uninflected (§8). | αλυσίδα Markov, ανισότητα Jensen, μέθοδος Newton, σταθερά Lipschitz |
| Modifier in the genitive or with a preposition | After the noun, as the glossary writes it. | μέγεθος παρτίδας, χάρτης χαρακτηριστικών, μοντέλο ακολουθίας σε ακολουθία, κατάτμηση σε tokens |
| "1D", "2D", "3D", "4D" | Keep as `1D`, `2D`, `3D`, `4D` everywhere (body text, headings, slides, kickers, captions, tables) when the English uses the short form; do not write it out. Translate "two-dimensional" / "three-dimensional" as δισδιάστατος / τρισδιάστατος only when the English writes it out. | "2D cross-correlation" → ετεροσυσχέτιση 2D (or 2D ετεροσυσχέτιση) ; "4D tensors" → τανυστές 4D ; "two-dimensional cross-correlation" → δισδιάστατη ετεροσυσχέτιση |

### 5.4 Verbs

Greek verbs only; no English stem with a Greek ending and no «κάνω» + English
noun (✗ κάνουμε train, ✗ φιτάρουμε, ✗ τοκενάρουμε).

| English | Greek | Note |
|---|---|---|
| train, pretrain | εκπαιδεύω, προεκπαιδεύω (προεκπαιδευμένο μοντέλο) | |
| learn; learned; learnable | μαθαίνω; που μαθαίνεται / που έμαθε το δίκτυο; εκπαιδεύσιμος | noun always «μάθηση» (✗ εκμάθηση); ✗ μαθημένος πυρήνας (it means "accustomed") ✓ ο πυρήνας που μαθεύτηκε (F, S) |
| fine-tune | κάνουμε λεπτή ρύθμιση του μοντέλου; προσαρμόζουμε με λεπτή ρύθμιση | |
| derive (a formula) | εξάγω: εξάγουμε, εξαγάγαμε, θα εξαγάγουμε, εξαγάγετε; noun εξαγωγή | ✗ παράγω, παραγωγή (too close to παράγωγος and παραγώγιση) |
| sample, draw | αντλούμε δείγμα από την $p$; δειγματοληπτούμε | |
| update, initialize, normalize, regularize | ενημερώνω, αρχικοποιώ, κανονικοποιώ, ομαλοποιώ | |
| overfit, underfit | το μοντέλο υπερπροσαρμόζεται / υποπροσαρμόζεται | |
| tokenize, pad, flatten | κατατέμνω σε tokens; συμπληρώνω (με μηδενικά); ισοπεδώνω | |
| backpropagate | διαδίδω προς τα πίσω | noun οπισθοδιάδοση |
| compute, implement, verify, plot | υπολογίζω, υλοποιώ, επαληθεύω, απεικονίζω γραφικά | |
| cache, shuffle, download, deploy | αποθηκεύω προσωρινά, ανακατεύω, κατεβάζω, θέτω σε λειτουργία | |

### 5.5 The English term in parentheses

Add the English once per page (one numbered section of the book), at the first
occurrence in body text, in plain parentheses, lower case as in the glossary,
outside the emphasis markers: *χάρτης ακμών* (edge map). Check the English page
in CONTEXT: if an earlier unit of the page introduced the term, do not repeat
it.

- Gloss the machine-learning terms the page defines, emphasises or builds on:
  ετεροσυσχέτιση (cross-correlation), υποδεκτικό πεδίο (receptive field),
  συμπλήρωση (padding), διασκελισμός (stride), πόλωση (bias).
- Do not gloss Latin-script terms, school and first-year vocabulary (συνάρτηση,
  πίνακας, διάνυσμα, παράγωγος, πιθανότητα, μέση τιμή), or a term glossed
  earlier on the page.
- With an acronym: συνελικτικό νευρωνικό δίκτυο (convolutional neural network,
  CNN); afterwards write what the English writes (CNN).
- The gloss is the English term only, never an explanation.
- Never in headings, captions, slides, exercises or table cells.

Reason: a Greek reader searches, reads papers and writes code in English, and
the Greek script hides the cognate; once per page keeps the text clean.

## 6. Numbers and units

**Decision (author ruling, 2026-11-27; clarified 2026-12-02): Greek school
usage in prose — decimal comma (`0,5`, `92,3%`) and dot as thousands separator
(`10.000`, `60.000`, `\$64.000`).** Math (`$\eta = 0.03$`, `$\$16{,}000$`),
inline code (`` `0.03` ``) and USD cents (`\$2.50`, `\$0.35`) keep the decimal
point as in the English source, whereas grouped thousands in Greek prose and
markdown tables always use the thousands dot (`\$1.100–1.300`, `\$64.000`;
never `\$1,100`, which reads as `1.1` in Greek and fails `l10n check`).

| Item | Rule | Example |
|---|---|---|
| Decimal | Decimal comma in Greek prose (math, code and USD cents keep `.`). | "a learning rate of 0.03" → ρυθμός μάθησης 0,03 ; "with $\eta = 0.03$" → με $\eta = 0.03$ |
| Thousands | A dot from five digits on (and for grouped four-digit numbers when English has `1,000`, including prose dollar amounts); none in years (`2017`) or ungrouped four-digit numbers (`2048`). Never `10,000` or `10 000` in prose. | "10,000 images" → 10.000 εικόνες ; "\$1,100–1,300" → \$1.100–1.300 ; 2048 ; 60.000 ; 1.000.000 |
| Number words | million → εκατομμύριο, billion → δισεκατομμύριο, trillion → τρισεκατομμύριο; εκατ., δισ. only in tables and slides. | "3 billion parameters" → 3 δισεκατομμύρια παράμετροι |
| Digits or words | As the English. Number words agree in gender: τρεις εποχές, τρία επίπεδα, τέσσερις στήλες, τέσσερα κανάλια, μία πόλωση. | "all 42 output entries" → και στα 42 στοιχεία της εξόδου ; "nine steps" → εννέα βήματα |
| Ordinals | In words (το τρίτο επίπεδο). Where the English has a digit, keep the digit after the noun: "layer 3" → το επίπεδο 3. «3ο», «2η» only in tables. | ✗ στο 3ο επίπεδο for "in layer 3" (the check reports the 3 as missing) |
| Percent | No space before `%`, decimal comma in prose. In words: τοις εκατό. | "an accuracy of 92.3%" → ορθότητα 92,3% |
| Units | Symbols as in the source, with a space; time words become δευτερόλεπτα, λεπτά, ώρες, ημέρες. | 24 GiB, 5 ms ; "3 hours" → 3 ώρες |
| Ranges | En dash without spaces, unit once; with «από» write «έως». | 40–55 ; 45–50% ; από 40 έως 55 |
| Multipliers | In prose «διπλάσιος», «N φορές» + comparative; keep `×` in slides, tables, captions and math. | "about 2× faster" → περίπου δύο φορές ταχύτερο ; slide: 2× ταχύτερο |
| Approximation | περίπου; "an order of magnitude" → μία τάξη μεγέθους. | "roughly 90%" → περίπου 90% |
| Years, decades | "in 2017" → το 2017; "the 2010s" → τη δεκαετία του 2010. | Το ResNet παρουσιάστηκε το 2015. |
| Money | Keep `\$` and USD decimal point for cents (`\$2.50`, `\$0.35`); use `.` for grouped thousands in Greek prose (`\$1.100–1.300`, `\$64.000`; math spans keep `$\$16{,}000$`). | "\$2.50" → \$2.50 ; "\$64,000" → \$64.000 ✗ \$64,000 |

Quantities, signs and orders of magnitude stay exact; do not round or convert.

## 7. What the checker sees

`l10n check` compares each block with its English (`tools/l10n/protect.py`).
For Greek this means:

1. **`;` and `·` are free.** They are not protected; the question mark after
   code or math stays outside the backticks or dollars. Nothing reports an
   English semicolon left in Greek text, a `?` or an em dash: check these
   yourself.
2. **Numbers must reappear digit for digit.** With `check: {decimal: comma,
   thousands: dot}` (§12), `0,5` matches English `0.5`, `10.000` matches
   `10,000`, `1.000.000` matches `1,000,000`, and `\$2.50` stays exact.
3. **A digit attached to a Greek or Latin letter is not a number for the
   check** (3ο, 2η, 3D, F1). An English digit rendered as «3ο» or as a word is
   reported as missing; keep the digit separate.
4. **Protected tokens**: math, code, references, link targets, attributes and
   tags are compared exactly; their order gives a warning that a NOTE
   acknowledges (§3).
5. **Emphasis and brackets must balance**; a kicker with brackets in it keeps
   them: `[Ανίχνευση κατακόρυφων ακμών με K = [1, -1]]{.kicker}`.
6. **No invisible characters**: no no-break space, soft hyphen or direction
   mark; no U+037E or U+0387.
7. **Glossary warnings** match Greek inflected forms ignoring tonos shifts
   (`πίνακας` matches `πινάκων`, `επίπεδο` matches `επιπέδων`). If a false
   match still occurs, keep the correct form and name it in NOTES.

## 8. Names

- **Models, libraries, datasets, companies, hardware, benchmarks:** exactly as
  in English, with a Greek article (§5.2): το Fashion-MNIST, η RTX 4090.
- **People:** Latin script as in the English source, with a Greek article, no
  ending and no title: ο Gauss, του Bayes, οι Rumelhart, Hinton και Williams.
  Reason: citations, searches and code use these forms, and Greek
  transliterations vary (Τσεμπισόφ, Τσεμπίσεφ). Ancient Greek names are
  Greek: Ευκλείδης, Πυθαγόρας.
- **Terms named after people:** Greek noun + bare name, as in the glossary:
  αλυσίδα Markov, ανάπτυγμα Taylor, πολλαπλασιαστής Lagrange, νόρμα Frobenius,
  κατανομή Poisson; with «θεώρημα» the article: θεώρημα του Bayes.
- **Adjectives from names:** Greek, lower case, only those the glossary has:
  γκαουσιανός, μαρκοβιανός, μπεϋζιανός, ευκλείδειος, ιακωβιανός, εσσιανός.
  Do not form new ones (✗ λιπσιτσιανός): write συνεχής κατά Lipschitz.
- **The book:** *Dive into Deep Learning* stays in English; "this book" → το
  βιβλίο αυτό. Titles of other books, courses and assignments stay in English.
- **Languages and places:** Greek (τα αγγλικά, οι ΗΠΑ); programming languages
  stay (η Python).
- **Structure words:** chapter κεφάλαιο, section ενότητα, subsection
  υποενότητα, appendix παράρτημα, part μέρος; Summary → Σύνοψη, Exercises →
  Ασκήσεις, Discussions → Συζητήσεις; Theorem → Θεώρημα, Proposition →
  Πρόταση, Lemma → Λήμμα, Corollary → Πόρισμα, Definition → Ορισμός, Proof →
  Απόδειξη, Remark → Παρατήρηση, Example → Παράδειγμα; "panel (c)" of a figure
  → το μέρος (c), with the Latin letter of the figure.
- **People in general:** the plural or the second person; no slash forms
  (✗ ο/η αναγνώστης/-τρια). Technical roles keep their grammatical gender: ο
  πράκτορας, ο δράστης, ο κριτής, ο γεννήτορας, ο διακριτής.

## 9. Headings, captions, slides, exercises, notes

| Kind | Rule | Example |
|---|---|---|
| `heading` | Sentence case, no full stop, no English gloss. English "-ing + object" becomes a verbal noun + genitive. A heading that names its subject keeps the article; a topic heading has none. A "why/how" heading stays a clause, without `;` unless the English has `?`. | "Edge Detection" → Ανίχνευση ακμών ; "Convolution as Matrix Multiplication" → Η συνέλιξη ως πολλαπλασιασμός πινάκων (F, O) ; "Training the Model" → Εκπαίδευση του μοντέλου |
| `caption` | Sentences or noun phrases without «εμείς»; a full stop exactly when the English caption has one. Keep `(a)`, `(b)`. | "Two-dimensional cross-correlation." → Δισδιάστατη ετεροσυσχέτιση. |
| `slide_title`, `kicker` | Noun phrase in sentence case, as short as the English, no full stop; "&" → και, "vs." → έναντι. | `title="Theoretical vs. Effective Receptive Fields"` → `title="Θεωρητικά έναντι ενεργών υποδεκτικών πεδίων"` (F) ; `[Sliding-Window Inner Products]{.kicker}` → `[Εσωτερικά γινόμενα κυλιόμενου παραθύρου]{.kicker}` (O) |
| `slide_text` | No first person: a verbal noun for an instruction, a third-person sentence where the English is a sentence. One line where the English is one line; end punctuation as in the English. Bold lead-ins keep their bold and colon. | "Reshape `X` and `Y` to 4D tensors …" → Αλλαγή σχήματος των `X` και `Y` σε τανυστές 4D … (the verbal noun is Opus's choice) ✗ Αλλάζουμε το σχήμα των `X` και `Y` … (F, S) ; "**Blind to horizontal edges:** …" → **Τυφλός στις οριζόντιες ακμές:** … |
| `exercise` | Second person plural imperative (aorist stem): Δείξτε, Υπολογίστε, Υλοποιήστε, Σχεδιάστε, Εξηγήστε, Συγκρίνετε, Εξαγάγετε, Επαληθεύστε. Direct questions end in `;`; a polite conditional for "how would you". The bold title is a noun phrase in sentence case. Keep `[code]`, `●` and `:exlabel:`. | "How would you design a blur kernel? Why might you want to use one?" → Πώς θα σχεδιάζατε έναν πυρήνα θόλωσης; Γιατί θα θέλατε να χρησιμοποιήσετε έναν τέτοιο πυρήνα; (S) |
| `tab_note` | Body register. Describe this framework only; never compare frameworks. API names stay in code. A block that is only the "Discussions" link gets the link text Συζητήσεις (✗ left in English, S). | "PyTorch's `nn.LazyLinear(1)` requires only the output dimension." → Η `nn.LazyLinear(1)` του PyTorch χρειάζεται μόνο τη διάσταση εξόδου. |
| `note` | Register of its surroundings. Labels: **Note:** → **Σημείωση:**, **Warning:** → **Προσοχή:**, **Tip:** → **Συμβουλή:**, **Answers:** → **Απαντήσεις:**; "Concept Check" → Έλεγχος κατανόησης. | |
| `table_row` | Noun phrases without article; numbers and units as in §6. | "Training time" → Χρόνος εκπαίδευσης |
| Attribution lines | "*Adapted from …*" → *Προσαρμογή από …*; course, assignment and book titles stay in English. | *Προσαρμογή από το Stanford CS231n, Assignment 2.* |

The cover kicker `[Dive into Deep Learning · §2.1]{.kicker}` is rewritten by the
build; copy it unchanged. The heading «Ασκήσεις» and the link text «Συζητήσεις»
must match `el/strings.yml` exactly (§12): the build finds them by that text.

## 10. Known pitfalls

### 10.1 Words with more than one sense

| English | Sense → Greek | Not |
|---|---|---|
| bias | parameter $b$ → η πόλωση; of an estimator, inductive, implicit, selection → η μεροληψία (αμερόληπτος); social → προκατάληψη | μεροληψία for $b$ |
| kernel | convolution → ο πυρήνας συνέλιξης at first use, then ο πυρήνας; kernel methods → η συνάρτηση πυρήνα, ο πίνακας πυρήνα; GPU or OS code → το kernel | |
| patch, slice, region, window, crop | τεμάχιο (§14); τμήμα; περιοχή; παράθυρο; περικοπή. Five words, five terms. | τμήμα or περιοχή for a patch; ψηφίδα (it reads as "pixel": εικονοψηφίδα) |
| layer, level, plane | το επίπεδο for layer; level → η στάθμη (στάθμη θορύβου) or ο βαθμός; plane, hyperplane → το επίπεδο, το υπερεπίπεδο (context must show which) | στρώμα beside επίπεδο |
| shape, figure | tensor shape → το σχήμα; a figure of the book is only ever the printed «Σχήμα N» (§4); "figure" = number → ο αριθμός | |
| matrix, table, array | ο πίνακας for all three; say πίνακας τιμών or the reference for a table when the sentence also has a matrix | |
| rank, order | matrix rank → η τάξη (χαμηλής τάξης); second-order method → μέθοδος δεύτερης τάξης; sequence order → η σειρά; order of magnitude → η τάξη μεγέθους | βαθμός for rank |
| accuracy, precision, recall | η ορθότητα; η ακρίβεια (also numerical precision); η ανάκληση. "Recall that …" is the verb: Θυμηθείτε ότι … | ακρίβεια for accuracy |
| return | RL → η απόδοση; of a function → επιστρέφω, η επιστρεφόμενη τιμή | |
| performance | of a model → η επίδοση; of code → η ταχύτητα, οι επιδόσεις | απόδοση (it is the RL return) |
| score | attention, ranking → η βαθμολογία; $\nabla \log p$ → το score (συνάρτηση score); F1 → το μέτρο F1 | |
| step, stride | το βήμα (μέγεθος βήματος); ο διασκελισμός | βήμα for stride |
| normalization, regularization, smoothing | η κανονικοποίηση; η ομαλοποίηση; η εξομάλυνση; normal distribution → κανονική κατανομή | mixing them |
| transpose, flip, inverse, reverse | ο ανάστροφος (πίνακας), η αναστροφή; flip of an image → ο κατοπτρισμός, flipped kernel → ο ανακλασμένος πυρήνας; inverse → ο αντίστροφος; reverse process → η αντίστροφη διαδικασία | ανεστραμμένος πυρήνας (O, S) |
| effective | effective receptive field, sample size, horizon → ενεργός; "effective" = works well → αποτελεσματικός; efficient → αποδοτικός | αποτελεσματικό υποδεκτικό πεδίο (S) |
| context | of a language model → τα συμφραζόμενα; framework, box, frame → το πλαίσιο | |
| action, energy | η δράση; η ενέργεια | ενέργεια for an RL action |
| generator | GAN → ο γεννήτορας; random numbers → η γεννήτρια | |
| inference | statistics → η συμπερασματολογία; running a model → ο συμπερασμός | επαγωγή (induction) |
| translation | of an image → η μετατόπιση; of language → η μετάφραση | |
| gradient, slope, inclination | η κλίση for the gradient; a line's slope → η κλίση της ευθείας, with its noun | |
| derivative | η παράγωγος (feminine): η μερική παράγωγος, της παραγώγου | ο παράγωγος |
| unit, module | unit of a network → η μονάδα; a code module → το module (§14) | μονάδα for both |
| edge | of an image or graph → η ακμή; the border of an image or region → το άκρο, το όριο | |
| loss, cost, objective, error, risk | απώλεια, κόστος, αντικειμενική συνάρτηση, σφάλμα, κίνδυνος. Five words, five terms. | merging them |
| learning, training | η μάθηση (ρυθμός μάθησης, βαθιά μάθηση); η εκπαίδευση | εκμάθηση |
| trade-off | η αντιστάθμιση (§14) | αντίτιμο (F), τίμημα (O), αντάλλαγμα (S) |
| power | exponent → η δύναμη; physical, statistical → η ισχύς | |
| argument | of a function → το όρισμα; reasoning → το επιχείρημα | |
| domain | of a function → το πεδίο ορισμού; of data → ο τομέας | |
| mean, expectation | η μέση τιμή; η αναμενόμενη τιμή; "on average" → κατά μέσο όρο | |
| number | a count → το πλήθος (ο αριθμός is also accepted); a number → ο αριθμός | νούμερο |

### 10.2 False friends and near misses

| English | Greek | Not (because) |
|---|---|---|
| eventually | τελικά | ενδεχομένως (= possibly) |
| trivial | τετριμμένος | τριβιακός |
| consistent | συνεπής (estimator); ενιαίος, σταθερός (usage) | συνεπής for "uniform" |
| significant | σημαντικός; statistically → στατιστικά σημαντικός | σημαντικός for "large" every time: μεγάλος, αισθητός |
| arbitrary | αυθαίρετος; "any" → οποιοσδήποτε | |
| billion, trillion | δισεκατομμύριο, τρισεκατομμύριο | δισεκατομμύριο for trillion |
| technically | αυστηρά μιλώντας | τεχνικά |
| dramatically | πολύ, αισθητά | δραματικά |
| efficient, effective | αποδοτικός; αποτελεσματικός | one word for both |

### 10.3 Translationese

| Pattern | Write instead | Example |
|---|---|---|
| "It is important to note that", "Note that" word for word | Drop it, or Σημειώνουμε ότι …; «Αξίζει να σημειωθεί ότι» at most once per page | ✗ Είναι σημαντικό να σημειωθεί ότι η πόλωση δεν ομαλοποιείται. ✓ Η πόλωση δεν ομαλοποιείται. |
| Possessives copied | The article | ✗ το μοντέλο μας εκπαιδεύει τα βάρη του ✓ το μοντέλο εκπαιδεύει τα βάρη |
| "-ing" clauses as «-οντας» chains | «αν», «όταν», «με» + noun | "Using the chain rule, …" ✗ Χρησιμοποιώντας τον κανόνα της αλυσίδας, … (every time) ✓ Με τον κανόνα της αλυσίδας … |
| "based on" as «βασισμένο σε» | που βασίζεται σε, με βάση | ✗ ένα βασισμένο στην προσοχή μοντέλο ✓ ένα μοντέλο που βασίζεται στην προσοχή |
| Adjective stacks before the noun | Genitive or clause after the noun | ✗ ο $1 \times 2$ οριζόντιας διαφοράς πυρήνας ✓ ο πυρήνας οριζόντιας διαφοράς $1 \times 2$ |
| «το οποίο», «η οποία» for every "which" | «που» | ✗ το επίπεδο το οποίο μαθαίνει ✓ το επίπεδο που μαθαίνει |
| "in order to" as «προκειμένου να» | «για να» | |
| "in terms of" | ως προς, συναρτήσει (O) | ✗ σε όρους |
| "we can" every time as «μπορούμε να» | The verb itself | "we can compute" → υπολογίζουμε |
| Inanimate subject + "allows us to", "tells us" | Έτσι μπορούμε να …, Από αυτό βλέπουμε ότι … | ✗ Αυτό μας επιτρέπει να υπολογίσουμε ✓ Έτσι υπολογίζουμε |
| Passive + «από εμάς» | Active | ✗ Η κλίση υπολογίζεται από εμάς ✓ Υπολογίζουμε την κλίση |
| Idioms translated by image | The meaning | "under the hood" → εσωτερικά ; "from scratch" → από την αρχή ; "by hand" → με το χέρι ; "end to end" → από άκρο σε άκρο |
| Title Case, English plural on Greek words, English genitive | Greek forms | ✗ Συνελικτικά Επίπεδα ✗ Adam's |

Logical and mathematical phrases are fixed: because → επειδή, διότι; therefore
→ άρα, επομένως; however → ωστόσο, όμως; only if → μόνο αν; if and only if →
αν και μόνο αν; at most → το πολύ; at least → τουλάχιστον; "let $x$ be …" →
Έστω $x$ …; such that → τέτοιο ώστε; with respect to → ως προς; without loss
of generality → χωρίς βλάβη της γενικότητας; for all → για κάθε; there exists
→ υπάρχει; respectively → αντίστοιχα; almost surely → σχεδόν βεβαίως; i.i.d.
→ ανεξάρτητες και ισόνομες (then i.i.d.); bounded → φραγμένος; smooth →
λείος; converges to → συγκλίνει στο; "up to sign" → με εξαίρεση το πρόσημο.

## 11. Sources

Checked on 2026-11-26: Quarto's `_language-el.yml` in d2l-neu's
`.venv-build` and three test renders under `lang: el` (label words, the
`crossref-tbl-prefix` override, `;`, `·`, «…» and emphasis next to
references); `tools/l10n/protect.py` and `glossary.py` (number, thousands and
inflection matching, run on Greek examples); the three answer sets of
`evals/el-conv-layer/`; `glossary/terms/el.jsonl` and
`glossary/notes/el-review.md`.

Verified on 2026-12-02 against Greek university curricula, lecture notes, and
peer-reviewed open academic textbooks in the Hellenic Academic Libraries
(`glossary/sources/el-academic-2026-12-02.jsonl`):

- **Deep Learning & Neural Networks (NTUA ECE):** [Νευρωνικά Δίκτυα και Βαθιά Μάθηση (Course 3.4.3319.8, Σχολή ΗΜΜΥ ΕΜΠ)](https://www.ece.ntua.gr/el/education/undergraduate/courses?courseId=3319) and [Οδηγός Σπουδών ΗΜΜΥ ΕΜΠ 2025–2026](https://www.ece.ntua.gr/api/files/display?type=documents&itemId=89774465-2dc2-11f1-bbfc-000c296d8b20&filename=odhgos2526.pdf) — attests *βαθιά μάθηση*, *μηχανική μάθηση*, *τανυστές*, *συναρτήσεις ενεργοποίησης*, *κατάβαση κλίσης*, *οπισθοδιάδοση*, *κανονικοποίηση παρτίδας*, *ομαλοποίηση*, *υπερπροσαρμογή*, *υποπροσαρμογή*, *επαύξηση δεδομένων*, *αρχικοποίηση βαρών*, *συνελικτικά νευρωνικά δίκτυα*, *υπολειμματικά δίκτυα*, *επαναληπτικά νευρωνικά δίκτυα*, *συναρτήσεις προσοχής*, *κωδικοποιητής–αποκωδικοποιητής*, *μεγάλα γλωσσικά μοντέλα*, *νευρωνικά δίκτυα γράφων*.
- **Probability & Statistics (Kallipos / UPatras / UoI / AUTh):** Οικονόμου, Π., Μαλεφάκη, Σ., & Μπατσίδης, Α. (2022), [*Πιθανότητες – Στατιστική*](https://repository.kallipos.gr/handle/11419/8589) (ISBN 978-618-5667-85-6, DOI `10.57713/kallipos-101`), [Στοχαστικές Διαδικασίες, Κεφ. 1](http://repfiles.kallipos.gr/html_books/9759/Chapter_1.html), and [AUTh ECE Σημειώσεις Ανάλυσης Δεδομένων](https://elearning-2024.it.auth.gr/pluginfile.php/45179/mod_resource/content/13/NotesDataAnalysisTHMMY.pdf) — attests *τυχαία μεταβλητή*, *συνάρτηση μάζας πιθανότητας*, *πυκνότητα πιθανότητας*, *αθροιστική συνάρτηση κατανομής*, *περιθώρια κατανομή*, *δεσμευμένη πιθανότητα*, *θεώρημα του Bayes*, *ροπογεννήτρια συνάρτηση*, *κατανομή Γάμμα*, *κατανομή Βήτα*, *τυπική κανονική κατανομή*, *μέγιστη πιθανοφάνεια*, *διάστημα εμπιστοσύνης*, *έλεγχος υποθέσεων*, *τιμή p*.
- **Parameter Estimation & Signal Processing (Kallipos / UPatras):** Μπερμπερίδης, Κ., Αμπελιώτης, Δ., & Μαυροκεφαλίδης, Χ. (2015), [*Στοιχεία της θεωρίας εκτίμησης παραμέτρων*](https://repository.kallipos.gr/handle/11419/2192?locale=el) — attests masculine *εκτιμητής* (*αμερόληπτος εκτιμητής*, *εκτιμητής μέγιστης πιθανοφάνειας*), *διακύμανση εκτιμητή*, *πίνακας συνδιακύμανσης*.
- **Linear Algebra (Kallipos / AUTh):** Χαραλάμπους, Χ., & Φωτιάδης, Α. (2015), [*Μια εισαγωγή στη γραμμική άλγεβρα*](https://repository.kallipos.gr/handle/11419/2329) (ISBN 978-960-603-273-8, DOI `10.57713/kallipos-783`) — attests *πίνακας*, *ορίζουσα*, *αντιστρέψιμος πίνακας*, *διανυσματικός χώρος*, *υπόχωρος*, *γραμμική ανεξαρτησία*, *βάση*, *διάσταση*, *τάξη*, *γραμμική απεικόνιση*, *πυρήνας*, *μηδενόχωρος*, *ιδιοτιμή*, *ιδιοδιάνυσμα*, *διαγωνιοποίηση*, *φασματικό θεώρημα*, *εσωτερικό γινόμενο*, *ορθοκανονική βάση*, *ορθογώνια προβολή*, *παραγοντοποίηση LU*.
- **Machine Learning & AI (Kallipos / NKUA DI):** Γεωργούλη, Α. (2015), [*Μηχανική Μάθηση*](https://repository.kallipos.gr/handle/11419/3382?locale=el), and [NKUA DI Τεχνητή Νοημοσύνη Lectures 2025](https://cgi.di.uoa.gr/~ys02/dialekseis2025/Introdcution_to_AI_part_1.pdf) — attests *μηχανική μάθηση*, *επιβλεπόμενη μάθηση*, *μη επιβλεπόμενη μάθηση*, *ενισχυτική μάθηση*, *οπισθοδιάδοση*, *αναγνώριση ομιλίας*, *μηχανική μετάφραση*.

## 12. Settings

`languages.yml`, entry `el` (existing keys of `tools/l10n/config.py` and
`protect.py`):

- `check: {decimal: comma, thousands: dot}`: accepts Greek school usage
  (`0.5` → `0,5`, `92.3%` → `92,3%`, `10,000` → `10.000`, `1,000,000` →
  `1.000.000`) while keeping money (`\$2.50`) and protected math/code intact
  (§6).
- `typography: {nbsp: true}`: the build puts no-break spaces between numbers
  and units (`24 GiB`, `5 ms`); translators type ordinary spaces. Its
  abbreviation rule matches Latin letters only and leaves Greek text alone.
- `dir: ltr`, `cjk_adjacent`, `order`, `numbers`: defaults.

`el/strings.yml` (created by `l10n strings el`; existing mechanism):

- `quarto.crossref-tbl-prefix: "Πίνακα"`: in-text table references print the
  accusative, captions keep «Πίνακας N:» from `crossref-tbl-title`. Tested with
  Quarto under `lang: el`; `fix_crossref_numbers.py` already reads both keys.
- No other `quarto.*` override: Ενότητα, Κεφάλαιο, Σχήμα, Εξίσωση come from
  Quarto's Greek file.
- `book.exercises_heading: "Ασκήσεις"`, `book.discussions_link: "Συζητήσεις"`.
- `pdf.lang: "el"`: to verify at the first PDF build (babel's Greek module
  under XeLaTeX, and Greek glyphs in the PDF fonts; the mono font matters only
  if Greek appears in code).

Implemented in `tools/l10n/`:

- `protect.py`: `decimal: comma` and `thousands: dot` in `CheckOptions`.
- `glossary.py`: Greek tonos-insensitive matching (`πίνακας` matches `πινάκων`).

Optional future lint in `l10n check`: `?`, `—`, U+037E, U+0387 or U+00B5 in
Greek text; an ASCII `;` followed by a lower-case letter; a Latin letter inside
a Greek word; «του», «της», «των» or an article of the wrong gender directly
before a reference; a `tab_` reference not preceded by «τον» or «βλ.».

## 13. Decisions (confirmed 2026-11-27)

Author rulings of 2026-11-27:

1. **Decimal comma and dot-grouped thousands in prose** (§6): **use Greek
   school usage** (`0,5`, `92,3%`, `10.000`), overriding the draft proposal.
   Protected math, code and money (`\$2.50`) keep the point.
2. **Table references in the accusative** through
   `quarto.crossref-tbl-prefix: "Πίνακα"` (§4, §12): **confirmed**.
3. **«Σχήμα» for figures and «σχήμα» for tensor shape** (§4, §10.1):
   **confirmed from Greek scientific literature** — Greek university textbooks
   (Kallipos) and LaTeX `babel` Greek default use «Σχήμα» for figures/diagrams
   in STEM books, while Greek PyTorch/TensorFlow literature uses «σχήμα του
   τανυστή» for tensor shape (distinct from «διαστάσεις» = dimensions/rank and
   «μορφή» = mathematical form). Disambiguate if both meet in one sentence.
4. **Articles before references** (§4): **confirmed**.
5. **Final -ν always kept in δεν and μην, and in την, στην before math, code,
   references, digits and Latin words** (§2): **confirmed**.
6. **Latin-script plurals in -s, acronyms without** (§5.2): **confirmed**.
7. **Genders of names** (models/libraries/datasets neuter, optimizers masculine,
   acronyms by head noun, §5.2): **confirmed**.
8. **People's names in Latin script**, glossary's Greek adjectives (§8):
   **confirmed**.
9. **English gloss in plain parentheses**, once per page, for machine-learning
   terms only (§5.5): **confirmed**.
10. **"1D", "2D", "3D", "4D" kept as in English everywhere** (§5.3): **do not
    write out** when the English writes `2D` / `3D`, overriding the draft
    proposal.
11. **Slides without the first person** (verbal nouns, §9): **confirmed**.
12. **Em dash never; ano teleia at most once per sentence** (§3): **confirmed**.
13. **"derive" → εξάγω, "learning" → μάθηση in every compound, "learned" as a
    relative clause** (§5.4): **confirmed and verified in Greek scientific
    literature** (Kallipos textbooks, Greek edition of Goodfellow/Bengio/Courville
    *Βαθιά Μάθηση*: *βαθιά μάθηση*, *ρυθμός μάθησης*, *εξαγωγή τύπου/εξίσωσης*;
    «εκμάθηση» belongs to pedagogy).
14. **"panel (c)" → το μέρος (c)** and **"vs." → έναντι** in titles (§8, §9):
    **confirmed**.
15. **Money keeps `\$` and `.` for cents (`\$2.50`), while prose thousands use `.` (`\$1.100–1.300`, `\$64.000`)** (§6): **confirmed and clarified 2026-12-02**.

## 14. Glossary updates (applied 2026-11-26 and 2026-11-27)

Changes to existing concepts (`image-patch`, `patch-embedding`, `slice`,
`multilayer-perceptron`) were applied on 2026-11-26; the 14 `unresolved`
concepts (`dense-layer`, `edge`, `framework`, `image`, `input`,
`jupyter-notebook`, `locality`, `output`, `parameter`, `patch`, `program-code`,
`stack`, `vertical`, `window`) were resolved in `glossary/terms/el.jsonl` on
2026-11-27, and the remaining new terms below (plus missing cross-language
terms from `glossary/notes/style-guide-new-concepts.md`) were seeded into the
binding lexicon in `el/decisions.md`.

| Concept | Before | Applied | Reason |
|---|---|---|---|
| patch (`patch` in glossary) | unresolved | **τεμάχιο** (το τεμάχιο, του τεμαχίου, τα τεμάχια, των τεμαχίων); patch matrix → πίνακας τεμαχίων; patch size → μέγεθος τεμαχίου; patch tokens → tokens τεμαχίων; patchify → τεμαχισμός σε τεμάχια | One inflecting word that is not already a term. «περιοχή» is region, «ψηφίδα» reads as pixel, «τμήμα» is slice. |
| image-patch | τμήμα εικόνας | τεμάχιο εικόνας | Follows patch; frees «τμήμα» for slice. |
| patch-embedding | ενσωμάτωση τμήματος | ενσωμάτωση τεμαχίων | Follows patch. |
| slice (note) | "slicing = τεμαχισμός" | slicing → λήψη τμήματος | «τεμαχισμός» now means cutting into patches. |
| multilayer-perceptron (note) | "τα perceptron", invariable | τα perceptrons | One plural rule for Latin-script common nouns (§5.2). |
| sliding window (lexicon) | none | κυλιόμενο παράθυρο | The form Greek statistics uses (κυλιόμενος μέσος); it inflects without the learned participle (του κυλιόμενου παραθύρου). |
| effective receptive field (lexicon) | none | ενεργό υποδεκτικό πεδίο | Agrees with the glossary's ενεργός ορίζοντας and ενεργό μέγεθος δείγματος. |
| flipped kernel (lexicon) | none | ανακλασμένος πυρήνας | «ανεστραμμένος» is taken by inverted dropout, «ανάστροφος» by transpose. |
| trade-off (lexicon) | none | αντιστάθμιση | One term; needed for the bias–variance trade-off as well. |
| flatten (lexicon) | none | ισοπεδώνω, ισοπέδωση, ισοπεδωμένος | Agreement of the three translators. |
| module (`nn.Module`, lexicon) | none | module (το module, τα modules) | «μονάδα» is unit (κρυφή μονάδα). |
| derive, derivation (lexicon) | none | εξάγω, εξαγωγή | §5.4. |
| panel of a figure (lexicon) | none | μέρος | «τμήμα» is slice, «πλαίσιο» is framework and box. |

## 15. Conventions from the translated chapters

(Chapter editors append new cross-chapter convention rules here; single-term
choices go into the lexicon in `el/decisions.md` via `bin/l10n fold el`.)

- **Book part titles** (`front_matter`): Match `el/strings.yml` everywhere («Βασικές αρχές», «Προχωρημένα θέματα», «Γλωσσικά μοντέλα», «Μαθηματικά για τη βαθιά μάθηση», «Μοντέλα εικόνας», «Εργαλεία για τη βαθιά μάθηση», «Σοφίτα»), enclosed in «…» in prose (or `<em>…</em>` when matching HTML emphasis).
- **Prefer «ακόμη» over «ακόμα»** (`front_matter`): Use «ακόμη» consistently in textbook prose and UI strings (`el/strings.yml`).
- **Bare gradient vector symbols take the neuter article** (`chapter_preliminaries`): Bare $\nabla$ expressions ($\nabla f(\mathbf{x})$, $-\nabla L$, $\nabla_{\mathbf{W}} L$, $\nabla \mathbb{E}[\ell]$) take the neuter article («το», «του», from «διάνυσμα»), while the noun «η κλίση» stays feminine («η κλίση $\nabla_{\mathbf{w}} L$», «για τον υπολογισμό του $\nabla_{\mathbf{W}} L$»).
- **Recurring slide kickers** (`chapter_preliminaries`): Render `[Check Your Understanding]{.kicker}` as `[Ελέγξτε την κατανόησή σας]{.kicker}` and `[Key Takeaways]{.kicker}` as `[Βασικά σημεία]{.kicker}` consistently across all chapters.
- **Bit-width modifiers vs. countable «bits»** (`chapter_preliminaries`): Use invariant «bit» in width modifiers («κινητής υποδιαστολής 32 bit», «64 bit», «ακέραιοι 8 bit»), and plural «bits» when countable («24 bits σημαντικού», «μοτίβο bits»).
- **No comma after «π.χ.»** (`chapter_preliminaries`): Unlike English `e.g.,`, omit the comma after «π.χ.» in Greek («(π.χ. απώλεια $\mathcal{L}$)»).
- **Exercise cross-references (`:exref:`)** (`chapter_linear-regression`): Capitalize «Άσκηση» before `:exref:` everywhere, matching the other label words in §4 («στην Άσκηση :exref:`ex_...`», «(Άσκηση :exref:`ex_...`)»; not lowercase «άσκηση :exref:»).
- **Genders of core `d2l` classes** (`chapter_linear-regression`): Keep fixed grammatical genders across chapters when used without «η κλάση»: neuter for `Module`, `DataModule`, `ProgressBoard`, and dataset/model subclasses (`το d2l.Module`, `το DataModule`, `το SyntheticRegressionData`, `το ProgressBoard`); masculine for `Trainer`, `Averager`, and optimizer classes (`ο d2l.Trainer`, `ο Averager`, `ο SGD`); feminine for regression/classification model names whose Greek head noun is feminine (`η LinearRegression`, `η LinearRegressionScratch`).
- **Attribution lines with authors** (`chapter_linear-regression`): Include the Greek article before authors' names in exercise attribution lines («*Προσαρμογή από τον Simon Prince, …*», «*Προσαρμογή από τους Hastie, Tibshirani και Friedman, …*»), following §8.
- **Cross-reference exception for `chap_classification_generalization`** (`chapter_linear-classification`): Despite its `chap_` prefix, `:numref:\`chap_classification_generalization\`` targets a numbered section (`generalization-classification.md`, printing «Ενότητα»), so it always takes the feminine article («στην :numref:\`chap_classification_generalization\`», «στην §{chap_classification_generalization}»), never neuter «στο».
- **Article gender for bare $\mathbb{R}^2$ / $\mathbb{R}^d$** (`chapter_linear-classification`): Bare Euclidean spaces $\mathbb{R}^2$, $\mathbb{R}^d$, $\mathbb{R}^n$ take the masculine article from «χώρος» («στον $\mathbb{R}^2$», «στον $\mathbb{R}^d$»); use neuter «στο» only when the noun «επίπεδο» is explicit («στο επίπεδο $\mathbb{R}^2$»).
- **Additional recurring slide kickers** (`chapter_linear-classification`): Render `[Concept Check]{.kicker}` as `[Έλεγχος κατανόησης]{.kicker}` and `[Section Summary]{.kicker}` as `[Σύνοψη ενότητας]{.kicker}` consistently across all chapters (complementing `[Check Your Understanding]` and `[Summary]` from `chapter_preliminaries`).
- **English glosses inside parentheticals** (`chapter_linear-classification`): Avoid nested parentheses when an English gloss appears inside an existing parenthetical; set the gloss off with commas instead («(ή *ευαισθησία*, sensitivity, και *ποσοστό αληθώς θετικών*, true-positive rate)», «(… η κανονική ακτίνα αντικατάστασης, plug-in, …)»).
- **Source exercise labels in attribution lines** (`chapter_linear-classification`): In `*Προσαρμογή από …*` attribution lines citing English textbooks, keep the English `Exercise N.M` / `Problem N.M` alongside the English book title (matching §9's `Assignment 2` and `chapter_linear-regression`).
- **Sentence case after separators in kickers and headers** (`chapter_multilayer-perceptrons`): Keep lowercase after ` · ` in multi-part slide kickers (`[Διπλή κατάβαση · πείραμα]{.kicker}`) and after ` / ` in table headers (`Έννοια / πράξη`), capitalizing only proper names and acronyms.
- **Recurring `[Check]{.kicker}` slide kicker** (`chapter_multilayer-perceptrons`): Render `[Check]{.kicker}` as `[Έλεγχος]{.kicker}` consistently across Concept Check slides (complementing `[Concept Check]` → `[Έλεγχος κατανόησης]` and `[Check Your Understanding]` → `[Ελέγξτε την κατανόησή σας]`).
- **Bare scalar learning-rate symbols take the neuter article** (`chapter_optimization`): Bare $\eta$ symbols ($\eta$, $\eta_t$, $\eta_0$, $\eta_T$) take the neuter article («το $\eta$», «το $\eta_t$», «του $\eta_0$») consistently across chapters (matching §3 for scalar quantities), while the noun «ο ρυθμός μάθησης» stays masculine («ο ρυθμός μάθησης $\eta$»).
- **Decimal quantities below 1 take plural Latin-script units** (`chapter_optimization`): Fractional/decimal quantities below $1$ take the plural form of countable Latin-script units (`$0.05$ nats`, `$<0.01$ nats`, `$0.1$ nats`), reserving the singular only for $1$ («ένα nat», `$1$ nat»).
- **Fixed genders for normalization layers and `RMS`** (`chapter_optimization`): Keep neuter gender for normalization layer names (`το BatchNorm`, `το LayerNorm`, `το RMSNorm`, from «επίπεδο») and feminine gender for `RMS` (`η RMS`, from «ρίζα μέσου τετραγώνου») across all chapters.
- **Continuation slide titles (`(cont.)`)** (`chapter_appendix-tools-for-deep-learning`): Render `(cont.)` in continuation slide titles as `(συνέχεια)` rather than the abbreviation `(συν.)` consistently across all chapters (`title="Έλεγχος κατανόησης: … (συνέχεια)"`).
- **Slide cover keyword strips** (`chapter_appendix-tools-for-deep-learning`): Start the bold ` · `-separated keyword strip on slide cover lines (`<br>**… · …**`) in lowercase (capitalizing only proper names, acronyms, and code identifiers), matching sentence-case conventions for kickers and table headers.
- **Greek mathematical verb and rounding conventions** (`chapter_mdl-linear-algebra`): Use «αντιμετατίθεμαι» (not «μετατίθεμαι», which means permutation/transposition) for matrix/operator commutation, «φράσσω» (not «φράζω») for mathematical bounding, and «στρογγύλευση» (not «στρογγυλοποίηση») for floating-point rounding.
- **Recurring slide synthesis kickers, pitfall titles, and "Next" footers** (`chapter_convolutional-neural-networks`): Render `[Section Synthesis]{.kicker}` as `[Σύνθεση ενότητας]{.kicker}` (and `[Section & Chapter Synthesis]{.kicker}` as `[Σύνθεση ενότητας και κεφαλαίου]{.kicker}`), `"Systems Pitfall: ..."` slide titles as `"Παγίδα συστημάτων: ..."`, and summary-slide `"**Next (§{...}):**"` footers as `"**Επόμενη ενότητα (§{...}):**"` consistently across all chapters.
- **Fixed genders for positional encoding schemes and attention algorithms/kernels** (`chapter_attention`): Keep feminine gender for positional encoding/extension schemes (`η RoPE`, `η p-RoPE`, `η LongRoPE`, `η ALiBi`, `η NoPE`, `η YaRN`, from «κωδικοποίηση/ενσωμάτωση/μέθοδος») and neuter gender for attention algorithms/kernels (`το FlashAttention`, `το FlexAttention`, `το online softmax`) across all chapters.
- **Split Concept Check answer-slide titles (`(answers)`)** (`chapter_attention`): Render `(answers)` in split Concept Check answer-slide titles as `(απαντήσεις)` in lowercase (`title="Έλεγχος κατανόησης: … (απαντήσεις)"`), parallel to `(συνέχεια)` for `(cont.)`.
- **Bare 1D $\mathbb{R}$ takes the neuter article** (`chapter_mdl-calculus`): While bare Euclidean spaces $\mathbb{R}^2$, $\mathbb{R}^d$, $\mathbb{R}^n$ take the masculine article («στον $\mathbb{R}^n$»), bare 1D $\mathbb{R}$ takes the neuter article from «σύνολο» («στο $\mathbb{R}$», «σε ολόκληρο το $\mathbb{R}$»).
- **Recurring `[Code Verification]{.kicker}` and `[Review & Practice]{.kicker}` slide kickers** (`chapter_mdl-calculus`): Render `[Code Verification]{.kicker}` as `[Επαλήθευση με κώδικα]{.kicker}` and `[Review & Practice]{.kicker}` as `[Επανάληψη και εξάσκηση]{.kicker}` consistently across all chapters.
- **Recurring `[Section Takeaways]{.kicker}` slide kicker** (`chapter_recurrent-neural-networks`): Render `[Section Takeaways]{.kicker}` as `[Βασικά σημεία ενότητας]{.kicker}` (without «της») consistently across all chapters, parallel to `[Σύνοψη ενότητας]` and `[Σύνθεση ενότητας]`.
- **Accent on hyphenated `-γράμμα` compounds** (`chapter_recurrent-neural-networks`): Always accent «γράμμα» in hyphenated $n$-gram forms (`$n$-γράμμα`, `3-γράμμα`, `4-γράμμα`, `5-γράμμα`, matching the glossary), since the two-syllable stem stands after a hyphen; only solid Greek compounds (`μονόγραμμα`, `δίγραμμα`, `τρίγραμμα`) shift the stress onto the prefix.
- **Short abbreviations of normalization layers take the neuter article** (`chapter_convolutional-modern`): Extending the normalization-layer gender rule (`το BatchNorm`, `το LayerNorm`, `το GroupNorm`, `το InstanceNorm`, `το RMSNorm`), use neuter gender for their short layer abbreviations (`το BN`, `το LN`, `το GN`, `το IN`), while standalone acronyms of Greek normalization method phrases stay feminine from «κανονικοποίηση» (`η GRN`, `η LRN`).
- **Three-way sense split for «decay»** (`chapter_recurrent-modern`): Use «εξασθένηση βαρών» for `weight decay` (glossary), «μείωση» for learning-rate/schedule `decay` («συνημιτονοειδής μείωση», «βηματική μείωση»), and «απόσβεση» for state/memory/recurrence `decay` («απόσβεση κατάστασης», «ρυθμός απόσβεσης», «βαθμωτή απόσβεση», «πύλη απόσβεσης»), reserving bare «εξασθένηση» for signal or gradient `attenuation`.
- **Fixed genders for memory acronyms, collective operations, and distributed/compiler systems** (`chapter_computational-performance`): Keep feminine gender for memory-type acronyms (`η DRAM`, `η SRAM`, `η HBM`, `η VRAM`, `η RAM`, `η GDDR6X`, from «μνήμη») and collective communication operations (`η (πράξη) allreduce`, `η all-gather`, `η reduce-scatter`, `η all-to-all`, from «πράξη», except `το broadcast` / `τα broadcasts`), and neuter gender for distributed-training and compiler systems/libraries (`το DDP`, `το FSDP`, `το ZeRO`, `το NCCL`, `το XLA`, `το Inductor`, `το cuBLAS`, `το cuDNN`).
- **Bare parameter symbols take the neuter article** (`chapter_mdl-probability-statistics`): Bare parameter symbols $\theta$, $\hat{\theta}$, $\boldsymbol{\theta}$ take the neuter article («το $\theta$», «του $\hat{\theta}$», «το $\boldsymbol{\theta}$», parallel to «το $\eta$» and «το $\mathbf{x}$» in §3), while the noun «η παράμετρος» stays feminine («η παράμετρος $\theta$»).

## 16. 2026-12-02 Academic Verification & Terminology Rulings

On 2026-12-02, `el/style.md`, `el/strings.yml`, `el/decisions.md`, `glossary/terms/el.jsonl`, and the 175 translated files in `el/book/` were audited end-to-end against the Greek university and Kallipos sources in §11 (`glossary/review/el-master-glossary.md`):

1. **Resolved all 11 `unresolved` glossary concepts** (`0` unresolved remaining across all 1,216 concepts): `element` (`στοιχείο`), `edge-map` (`χάρτης ακμών`), `flatten` (`ισοπέδωση`), `banded-matrix` (`ταινιωτός πίνακας`), `built-in` (`ενσωματωμένος`), `deep-learning` (`βαθιά μάθηση`), `machine-learning` (`μηχανική μάθηση`), `array` (`πίνακας`), `optimizer` (`βελτιστοποιητής`), `post-training` (`μετα-εκπαίδευση`), and `standard-normal-distribution` (`τυπική κανονική κατανομή`).
2. **Unified term families across glossary, lexicon, and book chapters:**
   - **Estimators (`εκτιμητής`, masculine):** Standardize on `ο εκτιμητής` (`αμερόληπτος εκτιμητής`, `συνεπής εκτιμητής`, `εκτιμητής μέγιστης πιθανοφάνειας`, `διακύμανση εκτιμητή`), attested in [Μπερμπερίδης κ.ά. (2015)](https://repository.kallipos.gr/handle/11419/2192?locale=el) and used across 300+ occurrences in `el/book/` (keeping `εκτιμήτρια` only as a passive glossary alternative).
   - **Preconditioning (`προρρύθμιση` / `προρρυθμιστής` / `προρρυθμισμένος`):** Standardize on `προρρ-` with geminate `ρρ` (§2; `✗ προρυθμισμένος`, `✗ προσταθεροποιητής` as primary).
   - **Conditioning (`καλής κατάστασης` / `κακής κατάστασης`):** Standardize on `καλής κατάστασης` (`well-conditioned`) and `κακής κατάστασης` (`ill-conditioned`), paired with `δείκτης κατάστασης` (`condition number`; `✗ καλώς εξαρτημένος`).
   - **Evidence & ELBO (`ένδειξη` / `κάτω φράγμα ένδειξης`):** Unify `evidence lower bound` on `κάτω φράγμα ένδειξης` (matching `evidence` → `ένδειξη`; `✗ κάτω φράγμα τεκμηρίου`).
   - **Probability & sampling unifications:** `κατανομή Βήτα` and `κατανομή Γάμμα` ([Οικονόμου κ.ά., 2022](https://repository.kallipos.gr/handle/11419/8589)), `περιθώρια κατανομή` / `περιθώρια πιθανοφάνεια` ([Στοχαστικές Διαδικασίες, Κεφ. 1](http://repfiles.kallipos.gr/html_books/9759/Chapter_1.html)), `τιμή p`, `τυχαίος σπόρος`, `κανονικοποιητική ροή` (`normalizing flow`), `τυχαία αβεβαιότητα` (`aleatoric uncertainty`), `συχνιστικός` (`frequentist`; `✗ συχνοτιστικός`), `δειγματοληψία με επανατοποθέτηση` (`sampling with replacement`; `✗ με επανάθεση`), `δειγματοληψία με αντίστροφο μετασχηματισμό` (`inverse-transform sampling`), `ημιπλάτος` (`half-width` of confidence intervals/bounds; `✗ ημιεύρος`), `παρεκβολή` (`extrapolation`, parallel to `παρεμβολή`; `✗ παρέκταση`), and masculine `ο VAE, οι VAE` (from `μεταβολικός αυτοκωδικοποιητής`).
   - **UI strings (`el/strings.yml`):** Use `το backend` (not `το υπόβαθρο`, which means "background") in `notebooks.readme`, matching §5.2 and `el/decisions.md`.
