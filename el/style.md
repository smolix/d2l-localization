# Style guide: Modern Greek (el)

Drafted 2026-11-26 (Fable 5.2), confirmed with author rulings on 2026-11-27 (§13),
verified against Greek university curricula and Kallipos open academic textbooks
on 2026-12-02 (§11, §16), and upgraded on 2026-12-09 following the full 235-file
(`35,936`-block) `el/book/` corpus audit at `en-2026.12.02` (§12, §15–§17).
Translators and reviewers read this with every unit (`TRANSLATING.md` §7–§8).
Each rule has one reason and one example (English → Greek, or ✗ wrong / ✓ right).
Examples marked F, O or S are real sentences from the translation test
`evals/el-conv-layer/` (Fable, Opus, Sonnet).

**Order of authority** (`el` pinned to `en-2026.12.02` across `235` in-scope
files / `35,936` translatable blocks):

1. `el/decisions.md` — the folded project lexicon (`2,256` entries) of
   context-specific senses and verified terminology rulings.
2. `el/style.md` — this normative style and language guide.
3. `glossary/terms/el.jsonl` — the `1,216`-concept Greek glossary
   (`glossary/review/el-master-glossary.md`): externally attested mathematical,
   statistical, and deep-learning terms are `verified_external` (`130`),
   Latin-script names and acronyms are `invariant` (`61`), editorial defaults
   are `proposed` (`1,025`), and `0` concepts remain `unresolved`. The glossary
   says *what* a term is; this guide says *how to choose, place and inflect* it.

**Encoding hygiene**: Save all Modern Greek files (`el/book/**/*.md`,
`el/strings.yml`, `el/decisions.md`, `el/style.md`) in **Unicode Normalization
Form C (NFC)** (`check: {decimal: comma, thousands: dot, nfc: error}` in
`languages.yml`).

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
  εξ ορισμού, ως προς, κατά μέσο όρο, αντ' αυτού, επ' αόριστον, παρ' όλα αυτά,
  κατ' αναμενόμενη τιμή.
- **No colloquial elision.** Write από το, σε αυτό, και αν (✗ απ' το, σ' αυτό,
  κι αν); for "that is why" prefer επομένως or για αυτό τον λόγο (avoid
  colloquial `γι' αυτό` and `απ' ό,τι` where `από ό,τι` reads cleanly).

## 2. Orthography

Monotonic orthography, as the current Greek school grammar teaches it, encoded
in precomposed Unicode NFC (`U+0386`–`U+03CE`; never polytonic `U+1F00`–`U+1FFF`
or decomposed combining tonos `U+0301`).

| Item | Rule | Example |
|---|---|---|
| Accent | Every word of two or more syllables has exactly one accent mark; monosyllables have none, except «ή» (or), and interrogative «πού», «πώς» (also in indirect questions). | δείχνουμε πώς μια συνέλιξη γίνεται … ; το επίπεδο που μαθαίνει ; ή … ή |
| Second accent before an enclitic | A proparoxytone word (stressed on the third phonological syllable from the end) takes a second accent on its final syllable when a **post-nominal or post-verbal enclitic pronoun** («μου, σου, του, της, μας, σας, τους, το, τον, την, τη, τα, τις, τες») follows (`✓ οι παράμετροί του`, `✓ η τυπική απόκλισή της`, `✓ το μερίδιό τους`, `✓ συγκρίνετέ τες`). **Never** add a second accent before a **proclitic definite article** introducing a following genitive noun phrase (`✓ το μέγεθος της παρτίδας`, `✓ κατά τη διάρκεια της εκπαίδευσης`, `✗ το μέγεθός της παρτίδας`) or before a **pre-verbal proclitic object pronoun** (`✓ τα οκνηρά επίπεδα μας απαλλάσσουν`). **Hiatus vs. synizesis**: learned abstract nouns in `-εια` (`απώλεια`, `πιθανοφάνεια`, `ακρίβεια`, `διάρκεια`, `συνέπεια`, `συνέχεια`, `ευστάθεια`, `ενέργεια`, `επιφάνεια`, `εμβέλεια`, `επάρκεια`, `μεταμέλεια`) and learned neuters in `-ιο` (`όριο`, `μερίδιο`) pronounce `-ει-α` / `-ι-ο` in hiatus as **two syllables** (proparoxytone) and **do** take the second accent before an enclitic (`✓ η απώλειά του`, `✓ η πιθανοφάνειά τους`, `✓ η διάρκειά της`, `✓ το όριό της`, `✓ το μερίδιό τους`), whereas native synized `-ια` plurals and pronouns (`κανάλια`, `μάτια`, `χέρια`, `κατώφλια`, `παραθυράκια`, `ίδια`) pronounce `-ια` as **one phonological syllable** (`[-ja]`, paroxytone) and take **no** second accent (`✓ τα κανάλια του`, `✓ στα χέρια μας`, `✓ τα μάτια μας`). | το εμπρόσθιο πέρασμά της ; οι παράμετροί του ; πολλαπλασιάζοντάς τον (F) ; η απώλειά του ; τα κανάλια τους |
| Capitals | A capital initial vowel keeps its accent in sentence case: Έξοδος, Άρα, Όταν, Ήδη, Ύψος. The article «Η» has none; «Ή» is "or". Never set a Greek word, heading, kicker or slide title in all capitals (capitals-only Greek drops accents and cannot be searched; if uppercase Greek ever appears in PDF running heads, it must be unaccented, e.g. `ΑΛΓΕΒΡΑ`, never `✗ ΆΛΓΕΒΡΑ`); acronyms (`ΗΠΑ`, `ΘΜΤ`, `ΤΝ`) are the only all-capital Greek tokens. | ✗ ΣΥΝΕΛΙΞΗ ✗ ΆΛΓΕΒΡΑ ✗ Εξοδος ✓ Συνέλιξη, Έξοδος |
| Diaeresis | Keep it where the vowels are separate sounds, also on capitals. | δυϊκός, μπεϋζιανός, προϋπόθεση, προϊόν ; ✓ Δυϊκή θεώρηση (F) ✗ Δυική οπτική (O) |
| «ότι» / «ό,τι» | «ότι» = that; «ό,τι» = whatever, with a comma and no space. | Παρατηρήστε ότι … ; ό,τι μαθαίνει το δίκτυο |
| Final -ν | Always kept in τον, έναν, αυτόν, δεν, μην, σαν, and in the 3rd-person clitic object pronoun την (`✓ τα γλιστρήματα την ρίχνουν`, `✓ υλοποιήστε την χωρίς`). In the feminine articles/demonstratives την, στην, αυτήν it is **kept** before a vowel and before κ, π, τ, ξ, ψ and the voiced-stop/affricate digraphs **μπ, ντ, γκ, τσ, τζ** (`✓ την γκαουσιανή κατανομή`, `✓ στην μπεϋζιανή λογιστική παλινδρόμηση`; `✗ τη γκαουσιανή`, `✗ στη μπεϋζιανή`), and dropped before continuants (`β, γ, δ, ζ, θ, λ, μ, ν, ρ, σ, φ, χ`: `✓ τη συνέλιξη`, `✓ στη μνήμη`). **Before math, code, a reference, a digit or a Latin-script word it is always kept**, because the reader decides how to pronounce the token. | την έξοδο, την κλίση, την γκαουσιανή ; την $\mathbf{X}$, στην `cfg_sample`, στην :numref:`sec_padding`, στην Heun, την GPU ; ✗ τη $6 \times 8$ εικόνα ✗ στη `cfg_sample` ✗ στη Heun |
| Feminine nouns in -ος | They take feminine articles and adjectives; the plural is -οι, -ων, -ους. | η παράμετρος, οι παράμετροι, τις παραμέτρους (✗ οι παράμετρες, ✗ τους παραμέτρους) ; η μέθοδος, η είσοδος, η έξοδος, η παράγωγος, η υπερπαράμετρος, η διάμετρος, η διαγώνιος, η περίοδος |
| Neuter nouns in -ος, -μα | το μέγεθος, του μεγέθους, τα μεγέθη, των μεγεθών; το βάρος, τα βάρη, των βαρών; το διάνυσμα, του διανύσματος, των διανυσμάτων. | τα βάρη του πυρήνα ; το μέτρο των διανυσμάτων |
| Stress shift | Inflection moves the accent; write the inflected form, not the lemma with an ending. | ο πίνακας, των πινάκων ; το επίπεδο, των επιπέδων ; η παράμετρος, των παραμέτρων |
| Fixed spellings | μείγμα, βαθιά μάθηση (της βαθιάς), απευθείας, καταρχάς, εξαρχής, όσον αφορά, ωστόσο, ακόμη (prefer over «ακόμα» across prose and UI strings), δύο, τρεις, τέσσερις (neuter τρία, τέσσερα), μια (article), μία (the number, when stressed), hyphenated `$n$-γράμμα` (`3-γράμμα`, `4-γράμμα`, accented on «γράμμα», vs. solid `μονόγραμμα`, `δίγραμμα`, `τρίγραμμα`), and geminate `ρρ` when `προ-` joins a `ρ-` stem (`προρρύθμιση`, `προρρυθμιστής`, `προρρυθμισμένος`). | ✗ μίγμα, βαθειάς, απ' ευθείας, δυο, προρύθμιση, προρυθμισμένος |
| Script hygiene | A Greek word contains Greek letters only and a Latin term/Roman numeral contains Latin letters only: never a Latin `o, a, v, A, B, E, Z, H, I, K, M, N, O, P, T, Y, X` inside a Greek word, never a Greek look-alike inside `GPU`, `MLP`, `Adam`, and never Greek capital `Ι` (`U+0399`) for Roman numerals `I`, `II`, `III` (`✓ [Ανάλυση σφάλματος II]{.kicker}`, `✗ [Ανάλυση σφάλματος ΙΙ]{.kicker}`). `μ` (including SI `μs` and `μP`) is `U+03BC`, never the micro sign `U+00B5`. | searches and the glossary check fail on mixed-script words |

## 3. Punctuation and typography

| Item | Rule | Example |
|---|---|---|
| Question mark | The Greek question mark is `;`, typed as the ASCII semicolon `U+003B` (the key on the Greek layout). Never `?` in Greek text and never `U+037E`. It stands outside code and math, with no space before it. | "Can gradient descent recover the kernel from `(X, Y)`?" → Μπορεί η κατάβαση κλίσης να ανακτήσει τον πυρήνα από το ζεύγος `(X, Y)`; |
| English semicolon | **Never copy an English `;`: in Greek it turns the clause into a question.** Use a full stop, or the ano teleia `·` typed as `U+00B7` (never `U+0387`), attached to the word before it and followed by a space. **At most one ano teleia per sentence** in running prose, captions and exercises (split multi-clause chains with full stops or colons rather than chaining two or three `·`). | "… in its forward pass; a layer with a kernel of height $h$ …" → … στο εμπρόσθιο πέρασμά της· ένα επίπεδο με πυρήνα ύψους $h$ … (F, O, S) |
| Separator dot | The English slide separator ` · ` (same character `U+00B7`, spaces on both sides) is copied as it is. Keep lowercase after ` · ` in multi-part kickers and cover strips, and after ` / ` in table headers, capitalising only proper names and acronyms. | `[Διπλή κατάβαση · πείραμα]{.kicker}` ; **2D ετεροσυσχέτιση · ανίχνευση ακμών · im2col** |
| Quotation marks | «…» (`U+00AB`, `U+00BB`) without inner spaces; inside them “…”. Never straight `"…"` or German `„…“` in Greek prose. The full stop goes outside unless a whole sentence is quoted. Book titles in italics as in the source. | call it a "convolution" → την ονομάζουμε «συνέλιξη» |
| Quotes in attributes | A slide `title="…"` is delimited by ASCII `"`; inside it use «…» only. | `title="Τι σημαίνει «βαθύ»;"` |
| Dash | **Never the em dash `—` (`U+2014`)**, including inside `Further Reading` link labels (`[Title – Author](url)`, never `[Title — Author](url)`), and never a spaced ASCII hyphen ` - ` in prose. Rewrite parenthetical asides with commas, parentheses, a colon or an ano teleia; where a dash is genuinely needed, use a spaced en dash (` – `, `U+2013`), **at most once per paragraph** (never two ` – ` pairs or lists in one block). | ✗ … κατά το εμπρόσθιο πέρασμα — ένας όρος που δανειζόμαστε … (O) ✓ … κατά το εμπρόσθιο πέρασμα· ο όρος είναι δάνειο από τη νευροφυσιολογία (F) |
| Pairs and ranges | Closed en dash (`–`) without spaces. | ζεύγος εισόδου–εξόδου ; κωδικοποιητής–αποκωδικοποιητής ; 40–55 |
| Comma | Greek rules: none before «ότι», «πως», «να», «αν» that introduce an object clause; none before «και» in a list; **no comma after «π.χ.»** (`(π.χ. απώλεια $\mathcal{L}$)`); one before «αλλά», «όμως», «ενώ», «επειδή», «ώστε», and around a non-restrictive «που» clause; none after a short fronted adverbial. | ✗ Παρατηρήστε, ότι … ; "Adam, RMSProp, and SGD" → Adam, RMSProp και SGD ; "In this section, we implement …" → Σε αυτή την ενότητα υλοποιούμε … |
| Colon | Lower case after a colon in running text. After a bold lead-in (`**…:**`) keep the capital when a sentence follows, as in the English. | δύο αρχές: την ισομεταβλητότητα και την τοπικότητα ; **Αγκύρωση πάνω αριστερά:** Οι δείκτες … (F) |
| Abbreviations | In body text write them out: για παράδειγμα, δηλαδή, και ούτω καθεξής. Abbreviations without inner spaces (`π.χ.`, `δηλ.`, `κ.λπ.`, `κ.ά.`, `βλ.`, `πρβλ.`) only inside parentheses, captions, slides and tables. "i.e." → δηλαδή; "e.g." → για παράδειγμα; "cf." → πρβλ.; "etc." → κ.λπ.; "vs." → έναντι (titles/kickers), σε σύγκριση με (prose); "&" → και. | ✓ (βλ. :numref:`tab_x`) ✗ π. χ. ✗ π.χ., |
| Spaces | One ordinary space after punctuation, none before `;`, `·`, `:`, `,`, `.` and none before `%`. Do not type no-break (`U+00A0`), narrow no-break (`U+202F`), soft-hyphen (`U+00AD`) or zero-width spaces; the build adds non-breaking spaces (§12). | 92,3% ; 24 GiB ; 10.000 |
| Emphasis | Keep `*…*` and `**…**` on the corresponding word(s), around the whole inflected word; add none. The English gloss stays outside the markers. | "an *edge map*" → έναν *χάρτη ακμών* (edge map) ; ✗ `*χάρτη*ς` |
| Sentence case | Greek has no title case: capitalise the first word and proper names only, in headings, captions, slide titles and kickers. Names of months and days are capitalised; language and nationality adjectives are not (ο αγγλικός όρος, γκαουσιανή κατανομή). | "Feature Maps and Receptive Fields" → Χάρτες χαρακτηριστικών και υποδεκτικά πεδία |

**Math and code in a sentence.**

- A symbol or code name takes the article of the noun it stands for: η
  $\mathbf{X}$ (είσοδος), ο $\mathbf{K}$ (πυρήνας), ο $\mathbf{W}$ (πίνακας),
  το $\mathbf{x}$ (διάνυσμα), η $f$ (συνάρτηση), η $p$ (κατανομή), η `corr2d`
  (συνάρτηση), η `Conv2D` (κλάση); a scalar or an unnamed quantity is neuter
  (το $n$, το $k$, το $\eta$, το $\theta$ — see §15.1 for fixed bare-symbol
  genders). Name the noun at the first mention (ο πυρήνας $\mathbf{K}$);
  afterwards the article alone carries case: της $\mathbf{X}$ με τον
  $\mathbf{K}$ (F). Record an unusual choice in DECISIONS.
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
`crossref-eq-prefix`), verified in the live `el.d2l.ai` HTML and XeLaTeX PDF
builds. Do not change them in `el/strings.yml`: every article in the translated
text depends on their gender. In particular not «Εικόνα» for figures (it is the
book's word for *image*) and not «Παράγραφος» for sections.

The build prints the word in one fixed form and cannot inflect it. **So a
reference stands only where that form is correct, with the article of the
printed word, and never in the genitive (`✗ του`, `✗ της`, `✗ των` — including
across line breaks).** Unlike in German, the article is written: the label
prefix shows which word will be printed.

| Label | The build prints | Gender, case | Write |
|---|---|---|---|
| `sec_…`, `subsec_…` | Ενότητα 7.2 | feminine; nominative or accusative | στην :numref:`sec_x`, η :numref:`sec_x`, από την :numref:`sec_x` |
| `chap_…` (except `chap_classification_generalization`, §15.1) | Κεφάλαιο 7 | neuter; nominative or accusative | στο :numref:`chap_x`, το :numref:`chap_x` |
| `chap_classification_generalization` | Ενότητα 4.7 | **feminine** (targets a section, §15.1) | στην :numref:`chap_classification_generalization`, η :numref:`chap_classification_generalization` |
| `fig_…`, `img_…` | Σχήμα 7.2.1 | neuter; nominative or accusative | στο :numref:`fig_x`, το :numref:`fig_x` δείχνει … |
| `tab_…`, `table_…` | Πίνακα 7.2.1 (`el/strings.yml` §12) | masculine; **accusative only** | στον :numref:`tab_x`, από τον :numref:`tab_x`, (βλ. :numref:`tab_x`) |
| ``:eqref:`…` `` | Εξίσωση 7.2.1 | feminine; nominative or accusative | την :eqref:`eq_x`, στην :eqref:`eq_x` |
| ``:exref:`ex_…` `` | number only (`1`, `7.2.3`) | feminine with explicit capitalized **Άσκηση** (§15.1) | στην Άσκηση :exref:`ex_x`, της Άσκησης :exref:`ex_x`, (βλ. Ασκήσεις :exref:`ex_a` και :exref:`ex_b`) |
| `§{sec_x}` (slides) | §7.2 | feminine | στην §{sec_x} ; (§{sec_x}) |
| a label without these prefixes (`field_visual`, `asha`) | look at its `:label:` in the English page (CONTEXT): a figure, a table or a section | as above | … όπως είδαμε στο :numref:`field_visual` (F: it is a figure) |

| English | Greek |
|---|---|
| "In :numref:`sec_why-conv`, we derived …" | Στην :numref:`sec_why-conv` εξαγάγαμε … (F, S) |
| "Figure … counts them" (subject) | Το :numref:`fig_conv_rf_paths` τις μετρά … (F, O) ✗ Η :numref:`fig_conv_rf_paths` τις μετρά (S: prints «Η Σχήμα») |
| "the example of :numref:`fig_correlation`" | στο παράδειγμα από το :numref:`fig_correlation` (F) ✗ στο παράδειγμα του :numref:`fig_correlation` (O: prints «του Σχήμα 7.2.1») |
| "the derivation of :numref:`sec_why-conv`" | στην εξαγωγή που κάναμε στην :numref:`sec_why-conv` (F) ✗ στην παραγωγή της :numref:`sec_why-conv` (O: prints «της Ενότητα 7.1») |
| ":numref:`tab_x` summarizes the results" | Στον :numref:`tab_x` συνοψίζονται τα αποτελέσματα. ✗ Ο :numref:`tab_x` συνοψίζει … (prints «Ο Πίνακα») |
| "the rows of :numref:`tab_x`" | οι γραμμές από τον :numref:`tab_x` |
| "(:numref:`fig_x`)", "(:numref:`tab_x`)" | (:numref:`fig_x`) ; **(βλ. :numref:`tab_x`)**: a `tab_` reference in parentheses **always** takes «βλ.» (`✗ (:numref:\`tab_x\`)`) |
| "in :numref:`fig_a` and :numref:`fig_b`" | στο :numref:`fig_a` και στο :numref:`fig_b` (repeat preposition and article) |

- "of" before `:numref:` or `:eqref:` becomes «από» + accusative, «σε» +
  accusative, or a relative clause (που είδαμε στην …); **never** «του», «της»,
  «των» (watch multi-line exercise/list-item wraps such as `της\n   :eqref:`!).
- Do not write a duplicate label word before `:numref:` or `:eqref:`:
  `✗ στο Σχήμα :numref:\`fig_x\``, `✗ στην Εξίσωση :eqref:\`eq_x\``. By
  contrast, `:exref:` prints only the number and therefore **requires**
  capitalized `Άσκηση` / `Άσκησης` / `Ασκήσεις` before it (§15.1).
- ``:citet:`…` `` prints the authors and the year (`Vaswani κ.ά. (2017)`); it
  takes **no article**. Make it the subject and take the verb's number from the
  English verb: ":citet:`Vaswani.2017` introduced …" → `:citet:\`Vaswani.2017\`
  εισήγαγαν …` ; "the model of :citet:`X`" → `το μοντέλο που πρότειναν
  :citet:\`X\`` (`✗ του :citet:\`X\``, `✗ οι :citet:\`X\``). A ``:cite:`…` ``
  stands at the end of the clause it supports, before the comma or full stop,
  as in English.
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
compound for a term Greek writing keeps in English.** The decisions log and
glossary decide each case; for a term without an entry apply the rule, and
record the choice in DECISIONS.

| Case | Rule | Examples |
|---|---|---|
| Established Greek term | Use it and inflect it. | επίπεδο, βάρος, πόλωση, κλίση, συνέλιξη, πυρήνας, απώλεια, ενσωμάτωση, παρτίδα, ρυθμός μάθησης, κατάβαση κλίσης, οπισθοδιάδοση, υπερπροσαρμογή, ομαλοποίηση, προσοχή, πολιτική, ανταμοιβή |
| Kept in Latin script (glossary) | Lower case (unless proper/invariant), with a Greek article, never a Greek ending (§5.2). | token, prompt, dropout, softmax, logit, transformer, perplexity, pipeline, bottleneck, broadcasting, checkpointing, teacher forcing, ground truth, perceptron, stop-gradient, Reflow, backend |
| Names of models, architectures, optimizers, libraries, datasets, metrics; acronyms; code | As in English; never translated in part. | ResNet, BERT, Adam, AdamW, PyTorch, ImageNet, BLEU, ReLU, SGD, MLP, LSTM, GPU, Q-learning, Network in Network |
| Assimilated loans already in Greek dictionaries | Greek letters, as the glossary writes them. | μπλοκ, μάσκα, κανάλι, φίλτρο, μίνι-παρτίδα |

### 5.2 Latin-script nouns: article, gender, number, case

**A Latin-script noun always has its Greek article in running text; the
article carries gender, number and case, and the word itself never changes
except for an English plural `-s`.** Reason: Greek cannot mark case on a foreign
word, and a bare Latin noun leaves the syntax unreadable. (See §15.2 for the
complete fixed-gender table across acronyms, `d2l` classes, normalization
layers, positional encodings, and systems.)

| Rule | Examples |
|---|---|
| Gender: that of the Greek word the term replaces if there is an obvious one; otherwise neuter. Listed terms are fixed (§15.2). | το token, το prompt, το dropout, το logit, το softmax, το pipeline, το bottleneck, το perceptron, το broadcasting, το checkpointing, το ground truth, το module, το backend, το Reflow ; ο transformer (μετασχηματιστής), ο buffer ; η perplexity, η KV cache (κρυφή μνήμη) |
| Plural: countable common nouns take the English `-s`; the article shows the rest. | τα tokens, των tokens, τα prompts, τα logits, τα modules, τα perceptrons, οι transformers ✗ τα token ✗ τα τόκενς |
| Acronyms never take `-s`. Gender from the Greek head noun (§15.2). | το CNN, τα CNN (δίκτυο) ; το MLP, το RNN, το LSTM, το GAN ; ο VAE, οι VAE (αυτοκωδικοποιητής) ; η GPU, οι GPU, η CPU (μονάδα) ; η SGD (κατάβαση) ; η ReLU (συνάρτηση) ✗ τα CNNs, οι GPUs |
| Names take an article too, as Greek names do. Models, libraries and datasets are neuter; optimizers masculine; programming languages feminine. | το BERT, του ResNet-18, το PyTorch, το JAX, του Fashion-MNIST ; ο Adam, ο AdamW, ο Muon ; η Python |
| Case is shown by the article only; where no article is possible, add a Greek head noun. | του dropout, με το softmax ; ο ρυθμός dropout ; η συνάρτηση softmax |
| A sentence, heading or bullet does not begin with a lower-case Latin word: begin with the article or a Greek noun. | Το dropout απενεργοποιεί … ; Ο μηχανισμός του dropout ; Checkpointing ενεργοποιήσεων |
| No article where Greek would drop it anyway: after «ως», in labels, in table cells, in apposition. | ως token αρχής ; αρχιτεκτονική transformer |

### 5.3 Mixed terms and word order

| Case | Rule | Examples |
|---|---|---|
| Greek head + Latin name or term | Head first, the Latin word after it, no hyphen, no article between. | επίπεδο dropout, μπλοκ transformer, συνάρτηση softmax, απώλεια hinge, κωδικοποίηση one-hot, βελτιστοποιητής Adam, ενεργοποίηση ReLU, μνήμη GPU ✗ dropout επίπεδο, GPU μνήμη, Adam βελτιστοποιητής |
| Greek adjective + Latin noun | Adjective first, agreeing with the fixed gender. | ανεστραμμένο dropout, άγνωστο token, βαθιά CNN |
| Term named after a person | Greek noun + the name in Latin script, uninflected (§8). | αλυσίδα Markov, ανισότητα Jensen, μέθοδος Newton, σταθερά Lipschitz, εξίσωση Fokker–Planck |
| Modifier in the genitive or with a preposition | After the noun, as the glossary writes it. | μέγεθος παρτίδας, χάρτης χαρακτηριστικών, μοντέλο ακολουθίας σε ακολουθία, κατάτμηση σε tokens |
| `1D`, `2D`, `3D`, `4D` | Keep as `1D`, `2D`, `3D`, `4D` everywhere (body text, headings, slides, kickers, captions, tables) when the English uses the short form; do not write it out. Translate "two-dimensional" / "three-dimensional" as δισδιάστατος / τρισδιάστατος only when the English writes it out. | "2D cross-correlation" → ετεροσυσχέτιση 2D (or 2D ετεροσυσχέτιση) ; "4D tensors" → τανυστές 4D ; "two-dimensional cross-correlation" → δισδιάστατη ετεροσυσχέτιση |

### 5.4 Verbs

Greek verbs only; no English stem with a Greek ending and no «κάνω» + English
noun (✗ κάνουμε train, ✗ φιτάρουμε, ✗ τοκενάρουμε).

| English | Greek | Note |
|---|---|---|
| train, pretrain | εκπαιδεύω, προεκπαιδεύω (προεκπαιδευμένο μοντέλο) | |
| learn; learned; learnable | μαθαίνω; που μαθαίνεται / που έμαθε το δίκτυο; εκπαιδεύσιμος | noun always «μάθηση» (✗ εκμάθηση); ✗ μαθημένος πυρήνας (it means "accustomed") ✓ ο πυρήνας που μαθεύτηκε (F, S) |
| fine-tune | κάνουμε λεπτή ρύθμιση του μοντέλου; προσαρμόζουμε με λεπτή ρύθμιση | |
| derive (a formula) | εξάγω: εξάγουμε, εξαγάγαμε, θα εξαγάγουμε, εξαγάγετε; noun εξαγωγή | ✗ παράγω, παραγωγή (too close to παράγωγος and παραγώγιση) |
| commute (matrices/operators); bound | αντιμετατίθεμαι; φράσσω (φραγμένος) | ✗ μετατίθεμαι (= permute/transpose); ✗ φράζω |
| round (floating-point) | στρογγυλεύω; noun στρογγύλευση | ✗ στρογγυλοποίηση |
| sample, draw | αντλούμε δείγμα από την $p$; δειγματοληπτούμε | |
| update, initialize, normalize, regularize | ενημερώνω, αρχικοποιώ, κανονικοποιώ, ομαλοποιώ | |
| overfit, underfit | το μοντέλο υπερπροσαρμόζεται / υποπροσαρμόζεται | |
| tokenize, pad, flatten | κατατέμνω σε tokens; συμπληρώνω (με μηδενικά); ισοπεδώνω | |
| backpropagate | διαδίδω προς τα πίσω | noun οπισθοδιάδοση |
| compute, implement, verify, plot | υπολογίζω, υλοποιώ, επαληθεύω, απεικονίζω γραφικά | |
| cache, shuffle, download, deploy | αποθηκεύω προσωρινά, ανακατεύω, κατεβάζω, θέτω σε λειτουργία | |

### 5.5 English gloss hygiene rules

A Greek reader searches, reads papers and writes code in English, while Greek
script hides cognates. To keep pages clean and searchable without clutter, obey
five strict gloss rules:

1. **First body-prose mention only (at most once per `.md` file / numbered
   section)**: Give the bare English term in plain parentheses at its first
   substantive occurrence in body prose (`paragraph`, `list_item`, or
   framework-specific `tab_note`), outside `*…*` / `**…**` emphasis markers,
   with **no language label** (`✓ έναν *χάρτη ακμών* (edge map)`,
   `✗ (αγγλ. edge map)`). Never repeat the same `(English term)` gloss later in
   the same `.md` file, even across units or framework tabs (`✗` repeating
   `(baseline)`, `(score matching)`, `(inpainting)`, or `(mutable)` twice in
   one file).
2. **Zero added glosses outside body prose**: **Never** add `(English term)`
   glosses in `heading` (`✗ ### Συμπλήρωση εικόνας (inpainting)` →
   `✓ ### Συμπλήρωση εικόνας`, glossing `(inpainting)` in the first body
   paragraph below), `slide_title`, `slide_text`
   (`✗ **Υπογκαουσιανές (sub-Gaussian) ουρές:**` →
   `✓ **Υπογκαουσιανές ουρές:**`), `kicker`, `caption`, `table_row`, or
   `exercise` blocks (`✗ *αντίστροφη ενισχυτική μάθηση* (inverse reinforcement
   learning)` in exercises). Keep a parenthetical in those block kinds **only**
   when it translates or preserves a parenthetical already present in the
   English source (such as canonical uppercase acronyms `(SGD)`, `(ELBO)`,
   `(ViT)` or source qualifiers `(logit)`, `(sparsemax)`, `(nucleus)`).
3. **Lowercase common nouns, comma before acronyms**: Write common-noun glosses
   and acronym expansions in **lower case**, separating the acronym with a
   comma — `*συνελικτικό νευρωνικό δίκτυο* (convolutional neural network, CNN)`,
   `*παραμετροποίηση μέγιστης ενημέρωσης* (maximal update parametrization,
   $\mu$P)`, `*ταχύς μετασχηματισμός Fourier* (fast Fourier transform, FFT)`,
   `*άμεση βελτιστοποίηση προτιμήσεων* (direct preference optimization, DPO)`
   (`✗ (Fast Fourier Transform, FFT)`, `✗ (Model Predictive Control – MPC)`).
   Capitalise only proper names (`Bayes`, `Gaussian`, `Markov`, `Fourier`,
   `Stein`, `Lyapunov`, `Jordan`) and acronyms; afterwards write the bare
   acronym (`CNN`, `DPO`) as in English.
4. **What not to gloss**: Do not gloss terms already kept in Latin script
   (`dropout`, `softmax`, `token`, `Reflow`), school and first-year mathematics
   vocabulary (`συνάρτηση`, `πίνακας`, `διάνυσμα`, `παράγωγος`, `πιθανότητα`,
   `μέση τιμή`), or ad-hoc explanatory phrases (the gloss is the canonical
   singular English term only).
5. **No nested parentheses**: When a first-mention term already stands inside a
   Greek parenthetical, set the English gloss off with commas rather than
   nesting parentheses (`✓ (ή *ευαισθησία*, sensitivity, και *ποσοστό αληθώς
   θετικών*, true-positive rate)`).

## 6. Numbers and units

**Decision (author ruling, 2026-11-27; clarified 2026-12-02): Greek school
usage in prose — decimal comma (`0,5`, `92,3%`, `1,13`) and dot as thousands
separator (`10.000`, `60.000`, `\$64.000`).** Math (`$\eta = 0.03$`,
`$\$16{,}000$`), inline code (`` `0.03` ``), version/standard/course
identifiers (`Python 3.12`, `PCIe 4.0`, `Llama 3.1`, `MIT 18.065`) and USD
cents (`\$2.50`, `\$0.35`, `\$0.30–0.50`) keep the decimal point as in the
English source, whereas grouped thousands in Greek prose, captions, slides and
markdown tables always use the thousands dot (`\$1.100–1.300`, `\$64.000`;
never `\$1,100` and never a stray English decimal point like `✗ ολοκλήρωμα 1.13`
in captions).

| Item | Rule | Example |
|---|---|---|
| Decimal | Decimal comma in Greek prose, captions, slides and tables (`0,03`, `1,13`); math, code, identifiers and USD cents keep `.`. | "a learning rate of 0.03" → ρυθμός μάθησης 0,03 ; "with $\eta = 0.03$" → με $\eta = 0.03$ |
| Thousands | A dot from five digits on (`10.000`, `60.000`, `65.504`, `90.112`, `1.000.000`) and for grouped four-digit numbers when English has `1,000` (including prose dollar amounts); none in years (`2017`) or ungrouped four-digit numbers (`1024`, `2048`, `4096`). Never `10,000` or `10 000` in prose. | "10,000 images" → 10.000 εικόνες ; "\$1,100–1,300" → \$1.100–1.300 ; 2048 ; 60.000 |
| Number words | million → εκατομμύριο, billion → δισεκατομμύριο, trillion → τρισεκατομμύριο; `εκατ.`, `δισ.` only in tables and slides. | "3 billion parameters" → 3 δισεκατομμύρια παράμετροι ; table: `46,8 εκατ.` |
| Digits or words | As the English. Number words agree in gender: τρεις εποχές, τρία επίπεδα, τέσσερις στήλες, τέσσερα κανάλια, μία πόλωση. | "all 42 output entries" → και στα 42 στοιχεία της εξόδου ; "nine steps" → εννέα βήματα |
| Ordinals | In words (το τρίτο επίπεδο). Where the English has a digit, keep the digit after the noun: "layer 3" → το επίπεδο 3. «3ο», «2η» only in tables. | ✗ στο 3ο επίπεδο for "in layer 3" (the check reports `3` as missing) |
| Percent | No space before `%`, decimal comma in prose. In words: τοις εκατό. | "an accuracy of 92.3%" → ορθότητα 92,3% |
| Units & bit-widths | Symbols as in the source (`24 GiB`, `5 ms`, `40 μs` with Greek `μ` `U+03BC`), with a space; time words become δευτερόλεπτα, λεπτά, ώρες, ημέρες. Use invariant `bit` in bit-width modifiers (`κινητής υποδιαστολής 32 bit`, `ακέραιοι 8 bit`) vs. plural `bits` when countable (`24 bits σημαντικού`, `μοτίβο bits`), and plural countable Latin units for positive decimals below `1` (`$0.05$ nats`, `$0.1$ nats` vs. `$1$ nat`). | 24 GiB, 5 ms, 40 μs ; 32 bit ; 16 bits ; $0.05$ nats |
| Ranges | En dash without spaces, unit once; with «από» write «έως». | 40–55 ; 45–50% ; από 40 έως 55 |
| Multipliers | In prose «διπλάσιος», «N φορές» + comparative; keep `×` in slides, tables, captions and math. | "about 2× faster" → περίπου δύο φορές ταχύτερο ; slide: 2× ταχύτερο |
| Approximation | περίπου; "an order of magnitude" → μία τάξη μεγέθους. | "roughly 90%" → περίπου 90% |
| Years, decades | "in 2017" → το 2017; "the 2010s" → τη δεκαετία του 2010. | Το ResNet παρουσιάστηκε το 2015. |
| Money | Keep `\$` and USD decimal point for cents (`\$2.50`, `\$0.35`); use `.` for grouped thousands in Greek prose (`\$1.100–1.300`, `\$64.000`; math spans keep `$\$16{,}000$`). | "\$2.50" → \$2.50 ; "\$64,000" → \$64.000 ✗ \$64,000 |

Quantities, signs and orders of magnitude stay exact; do not round or convert.

## 7. What the checker sees

`l10n check` compares each block with its English (`tools/l10n/protect.py` and
`tools/l10n/glossary.py`). For Greek (`check: {decimal: comma, thousands: dot,
nfc: error}`) this means:

1. **Unicode NFC is enforced (`nfc: error`)**: Decomposed combining accents
   (`U+0301`, `U+0308`) or polytonic precomposed vowels fail the check; always
   emit NFC monotonic Greek.
2. **`;` and `·` are free**: They are not protected tokens; the Greek question
   mark `;` after code or math stands outside backticks or `$…$`. `protect.py`
   does not flag an English semicolon copied into Greek text, an ASCII `?`, an
   em dash `—`, `[κώδικας]` in exercises, or missing final `-ν` — verify all of
   these against §17.
3. **Numbers and known benign checker advisories**: With `decimal: comma` and
   `thousands: dot`, `0,5` matches `0.5`, `10.000` matches `10,000`, and
   `\$2.50` matches `\$2.50`. Three patterns produce expected advisory warnings
   in `l10n check` even when the Greek is normative (do not distort Greek
   numbers to silence them):
   - A decimal-comma or dot-grouped number immediately followed by a clause
     comma or sentence period (`0,2–0,3,`, `1.000, 32`, `90.112.`), where the
     regex lookahead in `protect.py` leaves the comma or dot attached.
   - Compact English `M`/`B` suffixes expanded to spaced Greek abbreviations in
     tables and slides (`46.8M` → `46,8 εκατ.`, `0.1B` → `0,1 δισ.`).
   - Three-decimal MIT course codes (`MIT 18.065`, `MIT 18.335`, `MIT 6.441`),
     whose `.065` / `.335` / `.441` matches the three-digit thousands-dot
     pattern.
4. **Digits attached to letters**: `3ο`, `2η`, `3D`, `F1` are not parsed as
   standalone numbers; rendering English `layer 3` as `3ο επίπεδο` triggers
   `numbers not found: 3`. Keep the separate digit (`το επίπεδο 3`).
5. **Protected tokens**: Math, code, references, link targets, attributes and
   HTML tags must match as multisets (errors on mismatch); reorderings raise a
   warning that an entry in `el/notes/` acknowledges (§3).
6. **Emphasis and brackets must balance**; a kicker containing brackets keeps
   them: `[Ανίχνευση κατακόρυφων ακμών με K = [1, -1]]{.kicker}`.
7. **Glossary matching**: `glossary.py` strips monotonic tonos (`πίνακας`
   matches `πινάκων`) and stems words > 4 letters by up to 2 trailing letters.
   Benign glossary advisories arise only when a sense-specific ruling in §15.4
   or `el/decisions.md` overrides a primary glossary lemma (e.g. Markov
   information `δίαυλος` vs. CNN `κανάλι` in Ch. 37, or DDIM time-step `άλμα`
   vs. CNN `διασκελισμός` in Ch. 38) or when an adjective splits a multi-word
   noun phrase (`το εσωτερικό τους γινόμενο`).

## 8. Names and mathematical environments

- **Models, libraries, datasets, companies, hardware, benchmarks:** exactly as
  in English, with a Greek article (§5.2, §15.2): το Fashion-MNIST, η RTX 4090.
- **People:** Latin script as in the English source, with a Greek article, no
  ending and no title: ο Gauss, του Bayes, οι Rumelhart, Hinton και Williams.
  Reason: citations, searches and code use these forms, and Greek
  transliterations vary (Τσεμπισόφ, Τσεμπίσεφ). Ancient Greek names are
  Greek: Ευκλείδης, Πυθαγόρας.
- **Terms named after people:** Greek noun + bare name, as in the glossary:
  αλυσίδα Markov, ανάπτυγμα Taylor, πολλαπλασιαστής Lagrange, νόρμα Frobenius,
  κατανομή Poisson; with «θεώρημα», «λήμμα», «τύπος», «ολοκλήρωμα» use the
  genitive article where idiomatic (`θεώρημα του Bayes`, `λήμμα του Itô`,
  `τύπος του Tweedie`). Join two-person eponyms in Latin script with an en dash
  (`εξίσωση Fokker–Planck`, `φράγμα Donsker–Varadhan`, `μέθοδος
  Euler–Maruyama`).
- **Adjectives from names:** Greek, lower case, only those the glossary has:
  γκαουσιανός, μαρκοβιανός, μπεϋζιανός, ευκλείδειος, ιακωβιανός, εσσιανός,
  λαγκρανζιανός, οϊλεριανός. Do not coin unattested ones (`✗ λιπσιτσιανός`):
  write `συνεχής κατά Lipschitz`.
- **The book and its parts:** *Dive into Deep Learning* stays in English;
  "this book" → `το βιβλίο αυτό`. Match `el/strings.yml` part titles verbatim
  everywhere, enclosed in «…» in prose (or `<em>…</em>` in HTML blocks):
  «Βασικές αρχές», «Προχωρημένα θέματα», «Γλωσσικά μοντέλα», «Μαθηματικά για τη
  βαθιά μάθηση», «Μοντέλα εικόνας», «Εργαλεία για τη βαθιά μάθηση», «Σοφίτα».
  Titles of external books, courses and assignments stay in English.
- **Languages and places:** Greek (`τα αγγλικά`, `οι ΗΠΑ`); programming
  languages stay (`η Python`).
- **Structure words and mathematical environments:** chapter `κεφάλαιο`,
  section `ενότητα`, subsection `υποενότητα`, appendix `παράρτημα`, part
  `μέρος`; "panel (c)" of a figure → `το μέρος (c)`. Set formal theorem-like
  blocks and proofs with bold Greek headers and a **consistent trailing full
  stop inside the bold span**:
  - *Theorem* → `**Θεώρημα.**` (or `**Θεώρημα (όνομα).**`)
  - *Proposition* → `**Πρόταση.**` (or `**Πρόταση (όνομα).**`)
  - *Lemma* → `**Λήμμα.**`
  - *Corollary* → `**Πόρισμα.**`
  - *Definition* → `**Ορισμός.**`
  - *Assumption* → `**Υπόθεση.**`
  - *Proof* → `**Απόδειξη.**`
  - *Remark* → `**Παρατήρηση.**`
  - *Example* → `**Παράδειγμα.**`
- **People in general:** the plural or the second person; no slash forms
  (`✗ ο/η αναγνώστης/-τρια`). Technical roles keep their grammatical gender: ο
  πράκτορας, ο δράστης, ο κριτής, ο γεννήτορας, ο διακριτής.

## 9. Headings, captions, slides, exercises, notes

| Kind | Rule | Example |
|---|---|---|
| `heading` | Sentence case, no full stop, **zero English glosses** (§5.5). English "-ing + object" becomes a verbal noun + genitive. A heading that names its subject keeps the article (`Το μοντέλο`, `Το εμπρόσθιο πέρασμα`); a topic heading has none (`Γραμμική παλινδρόμηση`, `Υλοποίηση`, `Μέθοδος Newton`, `Perplexity`). Use the locked canonical forms in §15.3 for all recurring headings. | "Edge Detection" → `Ανίχνευση ακμών` ; "Training the Model" → `Εκπαίδευση του μοντέλου` ; `✗ ### Συμπλήρωση εικόνας (inpainting)` → `✓ ### Συμπλήρωση εικόνας` |
| `caption` | Sentences or noun phrases without «εμείς»/«εσείς» and **zero added English glosses**; a full stop exactly when the English caption has one. Keep `(a)`, `(b)` and Greek decimal commas (`1,13`). | "Two-dimensional cross-correlation." → `Δισδιάστατη ετεροσυσχέτιση.` |
| `slide_title`, `kicker` | Compact noun phrase in sentence case, **zero 1st/2nd-person verbs** (except the fixed `[Ελέγξτε την κατανόησή σας]{.kicker}`), **zero added English glosses**, no full stop; `&` → `και`, `vs.` → `έναντι`, `(cont.)` → `(συνέχεια)`, `(answers)` → `(απαντήσεις)` (§15.3). | `title="Theoretical vs. Effective Receptive Fields"` → `title="Θεωρητικά έναντι ενεργών υποδεκτικών πεδίων"` (F) ; `✗ [Πότε καταμετράμε έναντι πότε φράσσουμε]{.kicker}` → `✓ [Καταμέτρηση έναντι φραγής]{.kicker}` |
| `slide_text` | **Telegraphic academic register: no 1st-person plural verbs or «μας» (`✗ έχουμε`, `✗ βλέπουμε`, `✗ μπορούμε`, `✗ θεωρούμε`, `✗ ας δούμε`, `✗ στον σταθμό εργασίας μας`) and no conversational 2nd-person «σας» / «Παρατηρήστε» outside Concept Check prompts.** Use verbal nouns for instructions and 3rd-person claims for statements; **zero added English glosses**; one line where the English is one line; end punctuation as in the English. Bold lead-ins keep their bold and colon. On cover slides, start the `<br>**… · …**` keyword strip in lowercase (capitalising only proper names, acronyms, and code). | "Reshape `X` and `Y` to 4D tensors …" → `Αλλαγή σχήματος των `X` και `Y` σε τανυστές 4D …` (O) `✗ Αλλάζουμε το σχήμα …` |
| `exercise` | Second person plural imperative (aorist stem): Δείξτε, Υπολογίστε, Υλοποιήστε, Σχεδιάστε, Εξηγήστε, Συγκρίνετε, Εξαγάγετε, Επαληθεύστε. Direct questions end in `;`; polite conditional for "how would you". Bold title in sentence case; **zero added English glosses**. **Copy `[code]`, `[extended]`, `●` / `●●`, and `:exlabel:` verbatim** (`✗ [κώδικας]`, `✗ [εκτεταμένη]`). | `1. [code] **Σχεδιασμός πυρήνων.** ● …` ; `1. [extended] **Μέθοδος Monte Carlo πολλαπλών επιπέδων.** ●● …` |
| `tab_note` | Body register. Describe this framework only; never compare frameworks. API names stay in code. Do not repeat a prose English gloss across sibling framework tabs in the same file. A block that is only the "Discussions" link gets the link text `Συζητήσεις`. | "PyTorch's `nn.LazyLinear(1)` requires only the output dimension." → `Η `nn.LazyLinear(1)` του PyTorch χρειάζεται μόνο τη διάσταση εξόδου.` |
| `note` | Register of its surroundings. Labels: `**Note:**` → `**Σημείωση:**`, `**Warning:**` → `**Προσοχή:**`, `**Tip:**` → `**Συμβουλή:**`, `**Answers:**` → `**Απαντήσεις:**` (`**Answer:**` → `**Απάντηση:**`); `**Next (§{…}):**` → `**Επόμενη ενότητα (§{…}):**`. | |
| `table_row` | Concise noun phrases without leading article and **zero added English glosses**; numbers and units as in §6 (`0,03`, `46,8 εκατ.`). | "Training time" → `Χρόνος εκπαίδευσης` |
| Attribution lines | `*Adapted from …*` → `*Προσαρμογή από …*` with the Greek article before authors' names (`*Προσαρμογή από τον Simon Prince, …*`, `*Προσαρμογή από τους Hastie, Tibshirani και Friedman, …*`); keep English book/course titles and English `Exercise N.M` / `Problem N.M` / `Assignment N` labels unchanged. | `*Προσαρμογή από το Stanford CS231n, Assignment 2.*` |

The cover kicker `[Dive into Deep Learning · §2.1]{.kicker}` is rewritten by the
build; copy it unchanged. The heading «Ασκήσεις» and the link text «Συζητήσεις»
must match `el/strings.yml` exactly (§12): the build finds them by that text.

## 10. Known pitfalls

### 10.1 Words with more than one sense

(See §15.4 for chapter-level polysemy splits across CNNs, optimization,
information theory, and continuous-time generative dynamics.)

| English | Sense → Greek | Not |
|---|---|---|
| bias | parameter $b$ → η πόλωση; of an estimator, inductive, implicit, selection, discretization → η μεροληψία (αμερόληπτος); coin bias → η μεροληψία / η πιθανότητα κορόνας; social → προκατάληψη | μεροληψία for $b$ |
| kernel | convolution → ο πυρήνας συνέλιξης at first use, then ο πυρήνας; kernel methods / Markov transition → η συνάρτηση πυρήνα, ο πίνακας πυρήνα, ο πυρήνας μετάβασης; GPU or OS code → το kernel | |
| patch, slice, region, window, crop | τεμάχιο (§14); τμήμα; περιοχή; παράθυρο; περικοπή. Five words, five terms. | τμήμα or περιοχή for a patch; ψηφίδα (it reads as "pixel": εικονοψηφίδα) |
| layer, level, plane | το επίπεδο for layer; level → η στάθμη (στάθμη θορύβου) or ο βαθμός; plane, hyperplane → το επίπεδο, το υπερεπίπεδο (context must show which) | στρώμα beside επίπεδο |
| shape, figure | tensor shape → το σχήμα; a figure of the book is only ever the printed «Σχήμα N» (§4); "figure" = number → ο αριθμός | |
| matrix, table, array | ο πίνακας for all three; say πίνακας τιμών or the reference for a table when the sentence also has a matrix | |
| rank, order | matrix rank → η τάξη (χαμηλής τάξης); second-order method → μέθοδος δεύτερης τάξης; sequence order → η σειρά; order of magnitude → η τάξη μεγέθους | βαθμός for rank |
| accuracy, precision, recall | η ορθότητα; η ακρίβεια (also numerical precision and inverse-covariance precision matrix); η ανάκληση. "Recall that …" is the verb: Θυμηθείτε ότι … | ακρίβεια for accuracy |
| return | RL → η απόδοση; of a function → επιστρέφω, η επιστρεφόμενη τιμή | |
| performance | of a model → η επίδοση; of code/systems → η ταχύτητα, οι επιδόσεις | απόδοση (it is the RL return) |
| score | attention, ranking → η βαθμολογία; $\nabla \log p$ → το score (συνάρτηση score); F1 → το μέτρο F1 | |
| step, stride | optimizer/time step → το βήμα (μέγεθος βήματος); CNN spatial stride → ο διασκελισμός; DDIM multi-step time jump → το άλμα (§15.4) | βήμα for CNN stride |
| channel | CNN feature/image/audio channel → το κανάλι; Markov / Shannon information channel & hardware bus → ο δίαυλος (§15.4) | κανάλι for Shannon/Markov channel |
| normalization, regularization, smoothing | η κανονικοποίηση; η ομαλοποίηση; η εξομάλυνση; normal distribution → κανονική κατανομή | mixing them |
| transpose, flip, inverse, reverse | ο ανάστροφος (πίνακας), η αναστροφή; flip of an image → ο κατοπτρισμός, flipped kernel → ο ανακλασμένος πυρήνας; inverse → ο αντίστροφος; reverse process → η αντίστροφη διαδικασία | ανεστραμμένος πυρήνας (O, S) |
| effective | effective receptive field, sample size, horizon → ενεργός; "effective" = works well → αποτελεσματικός; efficient → αποδοτικός | αποτελεσματικό υποδεκτικό πεδίο (S) |
| context | of a language model → τα συμφραζόμενα (or το συγκείμενο); framework, box, frame → το πλαίσιο | |
| action, energy | η δράση; η ενέργεια | ενέργεια for an RL action |
| generator | GAN → ο γεννήτορας; random numbers → η γεννήτρια | |
| inference | statistics → η συμπερασματολογία; running a model → ο συμπερασμός | επαγωγή (induction) |
| translation | of an image → η μετατόπιση; of language → η μετάφραση | |
| gradient, slope, inclination | η κλίση for the gradient; a line's slope → η κλίση της ευθείας, with its noun | |
| derivative | η παράγωγος (feminine): η μερική παράγωγος, της παραγώγου | ο παράγωγος |
| unit, module | unit of a network → η μονάδα; a code module → το module (§14) | μονάδα for both |
| edge | of an image or graph → η ακμή; the border of an image or region → το άκρο, το όριο (`το όριο ευστάθειας` for *edge of stability*) | |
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
| dramatically | πολύ, αισθητά, δραστικά | δραματικά |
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
→ ανεξάρτητες και ισόνομες (glossed `(i.i.d.)` once in body prose if needed,
never in exercises); bounded → φραγμένος; smooth → λείος; converges to →
συγκλίνει στο; "up to sign" → με εξαίρεση το πρόσημο.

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

## 12. Settings and live build verification

`languages.yml`, entry `el` (`tools/l10n/config.py`, `protect.py`, `build.py`):

- `pinned: en-2026.12.02`, `menu: true`, `bucket: d2l-el`, `hosts: [el.d2l.ai]`,
  `forum: english`, `dir: ltr`.
- `check: {decimal: comma, thousands: dot, nfc: error}`: validates Greek school
  usage (`0.5` → `0,5`, `92.3%` → `92,3%`, `10,000` → `10.000`, `1,000,000` →
  `1.000.000`) while keeping USD cents (`\$2.50`) and protected math/code intact
  (§6), and rejects any non-NFC decomposed Unicode sequence.
- `typography: {nbsp: true}`: the build inserts no-break spaces (`U+00A0`)
  between numbers and units (`24 GiB`, `5 ms`, `40 μs`); translators type
  ordinary ASCII spaces. Its abbreviation rule matches Latin letters only and
  leaves Greek text alone.

`el/strings.yml` (`0` missing keys, `0` untranslated keys across all book,
slide-deck, notebook, and 70 landing-page country strings):

- `quarto.crossref-tbl-prefix: "Πίνακα"`: in-text table references print the
  masculine accusative «Πίνακα», while captions keep nominative «Πίνακας N:»
  from `crossref-tbl-title`. `fix_crossref_numbers.py` reads both keys.
- No other `quarto.*` override: `Ενότητα`, `Κεφάλαιο`, `Σχήμα`, `Εξίσωση` come
  directly from Quarto's `_language-el.yml`.
- `book.exercises_heading: "Ασκήσεις"`, `book.discussions_link: "Συζητήσεις"`.
- `pdf.lang: "el"`, `fonts.pdf.main: "SourceSerif4"`,
  `fonts.pdf.sans: "SourceSans3"`, `fonts.pdf.mono: "Inconsolata"`: **verified
  in the live `el.d2l.ai` HTML, XeLaTeX PDF (full book and part PDFs), and
  Beamer slide builds** — including `babel` Greek hyphenation and LaTeX names
  under XeLaTeX, PDF font `cmap` coverage for Greek text and mathematical glyphs
  (`Δ`, `Ω`, `φ`, etc.), and unaccented uppercase Greek running/part headings
  (`ΑΛΓΕΒΡΑ`, never `ΆΛΓΕΒΡΑ`).

Implemented in `tools/l10n/`:

- `protect.py`: `decimal: comma`, `thousands: dot`, and `nfc: error` in
  `CheckOptions`.
- `glossary.py`: Greek tonos-insensitive matching (`_strip_greek_tonos`, so
  `πίνακας` matches `πινάκων` and `επίπεδο` matches `επιπέδων`).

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
   acronyms by head noun, §5.2, §15.2): **confirmed**.
8. **People's names in Latin script**, glossary's Greek adjectives (§8):
   **confirmed**.
9. **English gloss in plain parentheses**, once per page in body prose, for
   machine-learning terms only (§5.5): **confirmed**.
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

## 15. Normative cross-chapter conventions

Single-term choices go into `el/decisions.md` via `bin/l10n fold el` (never fold
bold slide bullets or prose sentences containing `:` into the lexicon). All
cross-chapter grammatical, structural, heading/kicker, and polysemy conventions
across the 235-file book are consolidated into the four subsections below.

### 15.1 Cross-reference, bare-symbol and quantitative syntax rules

- **Feminine exception for `chap_classification_generalization`**: Despite its
  `chap_` label prefix, `` :numref:`chap_classification_generalization` ``
  targets a numbered section (`generalization-classification.md`, printing
  «Ενότητα»), so it always takes the feminine article (`στην
  :numref:\`chap_classification_generalization\``, `στην
  §{chap_classification_generalization}`), never neuter «στο».
- **Capitalized «Άσκηση» before `:exref:`**: Because `:exref:` prints only the
  exercise number, precede it with capitalized `Άσκηση` / `Άσκησης` /
  `Ασκήσεις` (`στην Άσκηση :exref:\`ex_…\``, `της Άσκησης :exref:\`ex_…\``,
  `(βλ. Ασκήσεις :exref:\`ex_a\` και :exref:\`ex_b\`)`; never lowercase
  `✗ άσκηση :exref:`).
- **Fixed articles on bare mathematical symbols** (when no Greek head noun
  immediately precedes the symbol):
  - **Bare 1D $\mathbb{R}$ vs. Euclidean spaces $\mathbb{R}^2, \mathbb{R}^d,
    \mathbb{R}^n$**: Bare 1D $\mathbb{R}$ takes the **neuter** article from
    «σύνολο» (`στο $\mathbb{R}$`, `σε ολόκληρο το $\mathbb{R}$`), whereas bare
    multidimensional spaces $\mathbb{R}^2$, $\mathbb{R}^d$, $\mathbb{R}^n$ take
    the **masculine** article from «χώρος» (`στον $\mathbb{R}^2$`, `στον
    $\mathbb{R}^d$`, `στον $\mathbb{R}^n$`; use neuter `στο επίπεδο
    $\mathbb{R}^2$` only when «επίπεδο» is written out).
  - **Bare gradient expressions**: Bare $\nabla$ expressions ($\nabla
    f(\mathbf{x})$, $-\nabla L$, $\nabla_{\mathbf{W}} L$, $\nabla
    \mathbb{E}[\ell]$) take the **neuter** article from «διάνυσμα» (`το
    $\nabla f(\mathbf{x})$`, `για τον υπολογισμό του $\nabla_{\mathbf{W}} L$`),
    while `η κλίση $\nabla_{\mathbf{w}} L$` stays feminine.
  - **Bare learning-rate symbols**: Bare $\eta$, $\eta_t$, $\eta_0$, $\eta_T$
    take the **neuter** article (`το $\eta$`, `του $\eta_0$`), while `ο ρυθμός
    μάθησης $\eta$` stays masculine.
  - **Bare parameter symbols**: Bare $\theta$, $\hat{\theta}$,
    $\boldsymbol{\theta}$ take the **neuter** article (`το $\theta$`, `του
    $\hat{\theta}$`, `το $\boldsymbol{\theta}$`), while `η παράμετρος $\theta$`
    stays feminine.

### 15.2 Acronym, loanword and `d2l` class gender table

When used without an explicit Greek head noun, keep these grammatical genders
invariant across every chapter:

| Category | Fixed gender | Canonical examples | Implicit Greek head noun |
|---|---|---|---|
| Neural architectures (generic networks) | Neuter (`το`, pl. `τα`) | `το MLP`, `το CNN`, `το RNN`, `το LSTM`, `το GRU`, `το GAN`, `το U-Net`, `το ResNet`, `το ConvNeXt`, `το ViT`, `το GPT`, `το BERT`, `το Mamba` | δίκτυο / μοντέλο |
| Transformers, VAEs, Diffusion Transformers | Masculine (`ο`, pl. `οι`) | `ο transformer`, `οι transformers`, `ο VAE`, `οι VAE`, `ο DiT` | μετασχηματιστής / αυτοκωδικοποιητής |
| Optimizers & `d2l` training helpers | Masculine (`ο`, pl. `οι`) | `ο Adam`, `ο AdamW`, `ο AdaGrad`, `ο RMSProp`, `ο Muon`, `ο d2l.Trainer`, `ο Averager` (note: method acronym `η SGD` is feminine from «κατάβαση», `ο SGD` when naming the class) | βελτιστοποιητής / εκπαιδευτής |
| `d2l` base, data & board classes | Neuter (`το`, pl. `τα`) | `το d2l.Module`, `το DataModule`, `το SyntheticRegressionData`, `το ProgressBoard`, `το module`, `τα modules`, `το backend` | module / σύνολο / πλαίσιο |
| Regression & classification model classes | Feminine (`η`) | `η LinearRegression`, `η LinearRegressionScratch`, `η SoftmaxRegression` | παλινδρόμηση / ταξινόμηση |
| Normalization layers & layer abbreviations | Neuter (`το`, pl. `τα`) | `το BatchNorm` (`το BN`), `το LayerNorm` (`το LN`), `το GroupNorm` (`το GN`), `το InstanceNorm` (`το IN`), `το RMSNorm`, `το QK-Norm` | επίπεδο |
| Normalization methods, activations & metrics | Feminine (`η`) / Neuter (`το`) | `η GRN`, `η LRN` (κανονικοποίηση) ; `η RMS` (ρίζα μέσου τετραγώνου) ; `η ReLU`, `η GELU`, `η SwiGLU` (συνάρτηση) ; `η μP` (παραμετροποίηση) ; `η FD`, `η FID`, `η MMD`, `η KL` (απόσταση/απόκλιση) ; `η MDP` (διαδικασία) ; `η ODE`, `η SDE`, `η PDE` (εξίσωση) ; `το ELBO` (φράγμα) ; `το MSE`, `το RMSE` (σφάλμα) | head noun of expansion |
| Positional encoding & context-extension schemes | Feminine (`η`) | `η RoPE`, `η p-RoPE`, `η LongRoPE`, `η ALiBi`, `η NoPE`, `η YaRN`, `η LoRA` | κωδικοποίηση / μέθοδος / προσαρμογή |
| Attention kernels & generative procedures | Neuter (`το`) | `το FlashAttention`, `το FlexAttention`, `το online softmax`, `το Reflow`, `το DDPM`, `το DDIM` | kernel / μοντέλο |
| Processors & memory-hierarchy acronyms | Feminine (`η`, pl. `οι`) | `η GPU`, `οι GPU`, `η CPU`, `η TPU` (μονάδα) ; `η RAM`, `η DRAM`, `η SRAM`, `η HBM`, `η VRAM`, `η GDDR6X`, `η KV cache` (μνήμη) | μονάδα / μνήμη |
| Collective communication operations | Feminine (`η`), except `το broadcast` | `η allreduce`, `η all-gather`, `η reduce-scatter`, `η all-to-all` ; `το broadcast`, `τα broadcasts` | πράξη |
| Distributed training & compiler systems | Neuter (`το`) | `το DDP`, `το FSDP`, `το ZeRO`, `το NCCL`, `το XLA`, `το Inductor`, `το cuBLAS`, `το cuDNN` | σύστημα / πακέτο |

### 15.3 Complete canonical recurring section headings, slide titles and `.kicker` table

Use **one** locked Greek form across all 235 files for every recurring section
heading, slide-title pattern, slide footer, and `.kicker` label (resolving all
cross-chapter variant splits found in the 2026-12-09 corpus audit):

#### Recurring section headings (`#` / `##` / `###`)

| English heading | Locked canonical Greek heading | Disallowed variants (`✗`) |
|---|---|---|
| `Summary` | `Σύνοψη` | `Περίληψη` |
| `Exercises` | `Ασκήσεις` (`el/strings.yml`) | |
| `Further Reading` | `Περαιτέρω μελέτη` | `Πρόσθετη βιβλιογραφία` |
| `Resources and Further Reading {.unnumbered}` | `Πηγές και περαιτέρω μελέτη {.unnumbered}` | `Πόροι και περαιτέρω μελέτη {.unnumbered}` |
| `Notation {.unnumbered}` | `Συμβολισμοί {.unnumbered}` (or `Συμβολισμός {.unnumbered}` when singular; prefer `Συμβολισμοί` matching `chapter_notation`) | |
| `Implementation` / `Implementation from Scratch` / `Concise Implementation` | `Υλοποίηση` / `Υλοποίηση από την αρχή` / `Συνοπτική υλοποίηση` | |
| `Training` / `The Training Loop` / `The Training Run` / `Training and Evaluation` | `Εκπαίδευση` / `Ο βρόχος εκπαίδευσης` / `Η εκτέλεση της εκπαίδευσης` / `Εκπαίδευση και αξιολόγηση` | |
| `The Model` / `The Model and the Loss` / `The Layer` / `The Algorithm` | `Το μοντέλο` / `Το μοντέλο και η απώλεια` / `Το επίπεδο` / `Ο αλγόριθμος` | |
| `The Forward Pass` / `The Backward Pass` / `The Gradient` | `Το εμπρόσθιο πέρασμα` / `Το οπίσθιο πέρασμα` / `Η κλίση` | |
| `Activation Checkpointing` | `Checkpointing ενεργοποιήσεων` | `Το checkpointing ενεργοποιήσεων` (topic heading drops article) |
| `Chunked Computation` | `Τμηματικός υπολογισμός` | `Υπολογισμός κατά κομμάτια` |
| `Estimating Mutual Information` | `Εκτίμηση αμοιβαίας πληροφορίας` | `Εκτίμηση της αμοιβαίας πληροφορίας` |
| `Newton's Method` | `Μέθοδος Newton` | `Η μέθοδος Newton` |
| `Perplexity` | `Perplexity` | `Η perplexity` |
| `Reflow` | `Reflow` | `Επαναρροή` |
| `Limits of a Single Noise Level` | `Όρια μιας μεμονωμένης στάθμης θορύβου` | `Τα όρια μίας μόνο στάθμης θορύβου` |
| `Sampling with a Score` | `Δειγματοληψία με χρήση του score` | `Δειγματοληψία με ένα score` |
| `Score-Function and Pathwise Gradients` | `Κλίσεις συνάρτησης score και κατά διαδρομή` | |
| `The Learned Features` | `Τα χαρακτηριστικά που μαθαίνει το δίκτυο` | |

*(Note: `Conditioning` is intentionally split by domain — `Αριθμητική κατάσταση`
in Ch. 36 optimization vs. `Δέσμευση` in Ch. 35 probability; `Operations` is
`Πράξεις` for tensor operations vs. `Λειτουργία στην παραγωγή` in model
serving.)*

#### Recurring slide-title patterns, answer headers and footers

| English slide pattern | Locked canonical Greek form | Disallowed variants (`✗`) |
|---|---|---|
| `title="Concept Check: …"` | `title="Έλεγχος κατανόησης: …"` | `title="Έλεγχος εννοιών: …"` |
| `title="Concept Check: … (answers)"` | `title="Έλεγχος κατανόησης: … (απαντήσεις)"` | `(Απαντήσεις)` |
| `title="… (cont.)"` | `title="… (συνέχεια)"` | `(συν.)` |
| `title="Summary: …"` / `title="Summary & Key Takeaways"` | `title="Σύνοψη: …"` / `title="Σύνοψη και βασικά σημεία"` | |
| `title="Pitfall: …"` / `title="Systems Pitfall: …"` | `title="Παγίδα: …"` / `title="Παγίδα συστημάτων: …"` | |
| `**Answers:**` / `**Answer:**` (on self-check slides) | `**Απαντήσεις:**` / `**Απάντηση:**` | |
| `**Next (§{…}):**` (on summary slides) | `**Επόμενη ενότητα (§{…}):**` | `**Επόμενο (§{…}):**` |

#### Complete canonical recurring slide `.kicker` table

| English `.kicker` | Locked canonical Greek `.kicker` | Disallowed variants (`✗`) |
|---|---|---|
| `[Dive into Deep Learning · §X.Y]{.kicker}` (cover) | copy verbatim (`[Dive into Deep Learning · §X.Y]{.kicker}`) | translating cover kicker |
| `[Check Your Understanding]{.kicker}` | `[Ελέγξτε την κατανόησή σας]{.kicker}` | |
| `[Concept Check]{.kicker}` / `[Check]{.kicker}` / `[Check & Synthesis]{.kicker}` | `[Έλεγχος κατανόησης]{.kicker}` / `[Έλεγχος]{.kicker}` / `[Έλεγχος και σύνθεση]{.kicker}` | |
| `[Key Takeaways]{.kicker}` / `[Section Takeaways]{.kicker}` | `[Βασικά σημεία]{.kicker}` / `[Βασικά σημεία ενότητας]{.kicker}` | `[Κύρια σημεία]{.kicker}`, `[Βασικά σημεία της ενότητας]{.kicker}` |
| `[Summary]{.kicker}` / `[Section Summary]{.kicker}` | `[Σύνοψη]{.kicker}` / `[Σύνοψη ενότητας]{.kicker}` | |
| `[Section Synthesis]{.kicker}` / `[Section & Chapter Synthesis]{.kicker}` | `[Σύνθεση ενότητας]{.kicker}` / `[Σύνθεση ενότητας και κεφαλαίου]{.kicker}` | |
| `[Motivation]{.kicker}` / `[Motivation & Mental Model]{.kicker}` / `[Motivation & Core Mental Model]{.kicker}` | `[Κίνητρο]{.kicker}` / `[Κίνητρο και νοητικό μοντέλο]{.kicker}` / `[Κίνητρο και βασικό νοητικό μοντέλο]{.kicker}` | |
| `[Motivation & Core Problem]{.kicker}` / `[Motivation & Core Question]{.kicker}` | `[Κίνητρο και βασικό πρόβλημα]{.kicker}` / `[Κίνητρο και κεντρικό ερώτημα]{.kicker}` | |
| `[The Central Problem]{.kicker}` / `[Core Definition]{.kicker}` / `[Core Theorem]{.kicker}` | `[Το κεντρικό πρόβλημα]{.kicker}` / `[Βασικός ορισμός]{.kicker}` / `[Κεντρικό θεώρημα]{.kicker}` | `[Θεμελιώδες θεώρημα]{.kicker}` (for *Core Theorem*) |
| `[Study Guide]{.kicker}` / `[Review & Practice]{.kicker}` | `[Οδηγός μελέτης]{.kicker}` / `[Επανάληψη και εξάσκηση]{.kicker}` | |
| `[Chapter Roadmap]{.kicker}` / `[Architectural Roadmap]{.kicker}` | `[Οδικός χάρτης κεφαλαίου]{.kicker}` / `[Αρχιτεκτονικός οδικός χάρτης]{.kicker}` | `[Οδικός χάρτης του κεφαλαίου]{.kicker}` |
| `[Chapter Architecture]{.kicker}` / `[Chapter Structure]{.kicker}` / `[Architecture Overview]{.kicker}` | `[Αρχιτεκτονική κεφαλαίου]{.kicker}` / `[Δομή κεφαλαίου]{.kicker}` / `[Επισκόπηση αρχιτεκτονικής]{.kicker}` | `[Αρχιτεκτονική του κεφαλαίου]{.kicker}` |
| `[Pedagogical Thread]{.kicker}` / `[Running Example]{.kicker}` | `[Παιδαγωγικός άξονας]{.kicker}` / `[Διαρκές παράδειγμα]{.kicker}` | `[Παιδαγωγικό νήμα]{.kicker}` |
| `[Architectural Decision Guide]{.kicker}` / `[Architectural Progression]{.kicker}` / `[Design Trade-Offs]{.kicker}` | `[Οδηγός αρχιτεκτονικών αποφάσεων]{.kicker}` / `[Αρχιτεκτονική εξέλιξη]{.kicker}` / `[Σχεδιαστικές αντισταθμίσεις]{.kicker}` | `[Δομική πορεία]{.kicker}` |
| `[Geometric Intuition]{.kicker}` / `[Concrete Intuition]{.kicker}` | `[Γεωμετρική διαίσθηση]{.kicker}` / `[Συγκεκριμένη διαίσθηση]{.kicker}` | `[Γεωμετρική εποπτεία]{.kicker}` |
| `[Implementation]{.kicker}` / `[From-Scratch Implementation]{.kicker}` / `[Model Implementation]{.kicker}` / `[Module Implementation]{.kicker}` | `[Υλοποίηση]{.kicker}` / `[Υλοποίηση από την αρχή]{.kicker}` / `[Υλοποίηση μοντέλου]{.kicker}` / `[Υλοποίηση του module]{.kicker}` | |
| `[Code Implementation]{.kicker}` / `[Code Architecture]{.kicker}` / `[Code Construction]{.kicker}` / `[Code Primitives]{.kicker}` | `[Υλοποίηση σε κώδικα]{.kicker}` / `[Αρχιτεκτονική κώδικα]{.kicker}` / `[Κατασκευή κώδικα]{.kicker}` / `[Δομικά στοιχεία κώδικα]{.kicker}` | `[Υλοποίηση κώδικα]{.kicker}` |
| `[Empirical Verification]{.kicker}` / `[Numerical Verification]{.kicker}` / `[Code Verification]{.kicker}` / `[Experimental Verification]{.kicker}` | `[Εμπειρική επαλήθευση]{.kicker}` / `[Αριθμητική επαλήθευση]{.kicker}` / `[Επαλήθευση με κώδικα]{.kicker}` / `[Πειραματική επαλήθευση]{.kicker}` | |
| `[Empirical Comparison]{.kicker}` / `[Numerical Comparison]{.kicker}` / `[Frontier Comparison]{.kicker}` | `[Εμπειρική σύγκριση]{.kicker}` / `[Αριθμητική σύγκριση]{.kicker}` / `[Σύγκριση μοντέλων αιχμής]{.kicker}` | |
| `[Empirical Check]{.kicker}` / `[Sanity Check]{.kicker}` / `[Numerical Sanity Check]{.kicker}` | `[Εμπειρικός έλεγχος]{.kicker}` / `[Έλεγχος εγκυρότητας]{.kicker}` / `[Αριθμητικός έλεγχος εγκυρότητας]{.kicker}` | `[Έλεγχος συνέπειας]{.kicker}` |
| `[Experimental Setup]{.kicker}` / `[Experimental Design]{.kicker}` / `[Experimental Evidence]{.kicker}` / `[Numerical Experiment]{.kicker}` / `[Code Experiment]{.kicker}` | `[Πειραματική διάταξη]{.kicker}` / `[Πειραματικός σχεδιασμός]{.kicker}` / `[Πειραματικές ενδείξεις]{.kicker}` / `[Αριθμητικό πείραμα]{.kicker}` / `[Πείραμα κώδικα]{.kicker}` | |
| `[Experimental Benchmark]{.kicker}` / `[Empirical Benchmark]{.kicker}` / `[Language Modeling Benchmark]{.kicker}` | `[Πειραματικό κριτήριο αναφοράς]{.kicker}` / `[Εμπειρικό κριτήριο αναφοράς]{.kicker}` / `[Κριτήριο αναφοράς γλωσσικής μοντελοποίησης]{.kicker}` | |
| `[Quantitative Anchors]{.kicker}` / `[Empirical Anchors]{.kicker}` | `[Ποσοτικά σημεία αναφοράς]{.kicker}` / `[Εμπειρικά σημεία αναφοράς]{.kicker}` | |
| `[Mathematical Formulation]{.kicker}` / `[Mathematical Derivation]{.kicker}` / `[Matrix Formulation]{.kicker}` | `[Μαθηματική διατύπωση]{.kicker}` / `[Μαθηματική εξαγωγή]{.kicker}` / `[Διατύπωση με πίνακες]{.kicker}` | |
| `[Practical Pitfalls]{.kicker}` / `[Numerical Pitfalls]{.kicker}` / `[Nonconvex Pitfalls]{.kicker}` | `[Πρακτικές παγίδες]{.kicker}` / `[Αριθμητικές παγίδες]{.kicker}` / `[Παγίδες μη κυρτότητας]{.kicker}` | `[Παγίδες χωρίς κυρτότητα]{.kicker}` |
| `[Angles in High Dimensions]{.kicker}` / `[Gradient Dynamics]{.kicker}` / `[Per-Coordinate Scaling]{.kicker}` | `[Γωνίες σε υψηλές διαστάσεις]{.kicker}` / `[Δυναμική κλίσεων]{.kicker}` / `[Κλιμάκωση ανά συντεταγμένη]{.kicker}` | `[Γωνίες σε πολλές διαστάσεις]{.kicker}` |
| `[Systems Performance]{.kicker}` / `[Systems Bottleneck]{.kicker}` / `[Controlled Ablation]{.kicker}` / `[Optimizer Configuration]{.kicker}` / `[Link Calibration]{.kicker}` / `[Multivariable Chain Rule]{.kicker}` | `[Επιδόσεις συστημάτων]{.kicker}` / `[Συστημικό bottleneck]{.kicker}` / `[Ελεγχόμενη απαλοιφή]{.kicker}` / `[Ρύθμιση βελτιστοποιητή]{.kicker}` / `[Βαθμονόμηση ζεύξης]{.kicker}` / `[Κανόνας της αλυσίδας πολλών μεταβλητών]{.kicker}` | |

### 15.4 Domain-specific polysemy splits

| English term | Domain / mathematical sense | Canonical Greek rendering |
|---|---|---|
| `channel` | (1) CNN feature, color, or audio channel (Ch. 7–8, 17)<br>(2) Shannon / Markov transition channel in information theory (Ch. 37) and hardware bus (Ch. 13) | (1) **το κανάλι** (`κανάλια εισόδου`, `ανά κανάλι`)<br>(2) **ο δίαυλος** (`δίαυλος $\kappa(y \mid x)$`, `θεώρημα κωδικοποίησης διαύλου`, `δίαυλος PCIe 4.0`; note: binary symmetric/erasure/Z channels in exercises also accept `δυαδικό κανάλι` where paired with `κανάλι Z`, while data-processing theorems use `δίαυλος`) |
| `stride` | (1) Spatial convolution or pooling stride (Ch. 7–8)<br>(2) Multi-level time-grid jump in DDIM / probability-flow ODE sampling (Ch. 17, Ch. 38) | (1) **ο διασκελισμός** (`διασκελισμός 2`)<br>(2) **το άλμα** (`άλμα DDIM`, `συστολή άλματος`, `10 έναντι 50 έναντι 999 αλμάτων`) |
| `decay` | (1) Parameter penalty (`weight decay`)<br>(2) Learning-rate / schedule decrease (`cosine decay`, `step decay`)<br>(3) State, memory, or recurrence exponential damping (`state decay`, `decay gate`)<br>(4) Signal or gradient attenuation | (1) **η εξασθένηση βαρών**<br>(2) **η μείωση** (`συνημιτονοειδής μείωση`, `βηματική μείωση`, `μείωση μεγέθους βήματος`)<br>(3) **η απόσβεση** (`απόσβεση κατάστασης`, `ρυθμός απόσβεσης`, `βαθμωτή απόσβεση`, `πύλη απόσβεσης`)<br>(4) **η εξασθένηση** |
| `conditioning` | (1) Numerical / spectral matrix conditioning (Ch. 36)<br>(2) Probabilistic conditioning on a random variable (Ch. 35)<br>(3) Conditional generation / side-input conditioning (Ch. 16–17) | (1) **η αριθμητική κατάσταση** / **η κατάσταση πινάκων** (`καλής κατάστασης`, `κακής κατάστασης`, `δείκτης κατάστασης`)<br>(2) **η δέσμευση** (`δεσμευμένη κατανομή`, `δεσμευμένη πιθανότητα`)<br>(3) **η εξάρτηση** / **υπό συνθήκη** (`καθοδήγηση χωρίς ταξινομητή`, `ταίριασμα ροής υπό συνθήκη`) |
| `commute` / `bound` / `rounding` | Linear algebra & numerical analysis verbs/nouns (Ch. 33–38) | **αντιμετατίθεμαι** (`✗ μετατίθεμαι` = permute/transpose) ; **φράσσω**, **φραγή**, **φράγμα** (`✗ φράζω`) ; **στρογγύλευση** (`✗ στρογγυλοποίηση`) |
| Information-theory & continuous-time dynamics terms (Ch. 37–38) | Divergence generator, variational MI bounds, tilting, ODE/SDE solvers, stochastic calculus, diffusion/flow transport | **συνάρτηση απόκλισης** ; **φράγμα κριτή**, **φράγμα Barber–Agakov / Donsker–Varadhan / NWJ**, **εκτιμητής KSG** ; **κεκλιμένη κατανομή** ; **εμπρόσθια / οπίσθια μέθοδος Euler**, **δυσκαμψία** (`δύσκαμπτο σύστημα`), **συζυγής κατάσταση** (`συνεχής συζυγής μέθοδος`) ; **διαδικασία Wiener** (`κίνηση Brown`), **τετραγωνική μεταβολή**, **ολοκλήρωμα / ισομετρία / λήμμα του Itô**, **εξίσωση Fokker–Planck**, **ODE ροής πιθανότητας**, **ταίριασμα score με αποθορυβοποίηση**, **ταίριασμα ροής υπό συνθήκη**, **ανορθωμένη ροή** (`Reflow` invariant) |

## 16. 2026-12-02 Academic Verification & 2026-12-09 Full-Corpus Completion

1. **2026-12-02 Academic Verification (`glossary/review/el-master-glossary.md`,
   `glossary/sources/el-academic-2026-12-02.jsonl`)**:
   - **Resolved all `unresolved` glossary concepts** (`0` unresolved remaining
     across all `1,216` concepts in `glossary/terms/el.jsonl`: `130`
     `verified_external`, `61` `invariant`, `1,025` `proposed`), including
     `element` (`στοιχείο`), `edge-map` (`χάρτης ακμών`), `flatten`
     (`ισοπέδωση`), `banded-matrix` (`ταινιωτός πίνακας`), `built-in`
     (`ενσωματωμένος`), `deep-learning` (`βαθιά μάθηση`), `machine-learning`
     (`μηχανική μάθηση`), `array` (`πίνακας`), `optimizer` (`βελτιστοποιητής`),
     `post-training` (`μετα-εκπαίδευση`), and `standard-normal-distribution`
     (`τυπική κανονική κατανομή`).
   - **Unified core term families across glossary, lexicon, and book chapters:**
     - **Estimators (`εκτιμητής`, masculine):** `ο εκτιμητής` (`αμερόληπτος
       εκτιμητής`, `συνεπής εκτιμητής`, `εκτιμητής μέγιστης πιθανοφάνειας`,
       `διακύμανση εκτιμητή`), attested in [Μπερμπερίδης κ.ά. (2015)](https://repository.kallipos.gr/handle/11419/2192?locale=el)
       (keeping `εκτιμήτρια` only as a passive glossary alternative).
     - **Preconditioning (`προρρύθμιση` / `προρρυθμιστής` / `προρρυθμισμένος`):**
       geminate `ρρ` everywhere (§2; `128 / 128` corpus occurrences compliant,
       `0` `*προρύθμιση`).
     - **Conditioning (`καλής κατάστασης` / `κακής κατάστασης`):** paired with
       `δείκτης κατάστασης` (`✗ καλώς εξαρτημένος`).
     - **Evidence & ELBO (`ένδειξη` / `κάτω φράγμα ένδειξης`):** unified across
       all chapters (`✗ κάτω φράγμα τεκμηρίου`).
     - **Probability & sampling unifications:** `κατανομή Βήτα` and `κατανομή
       Γάμμα` ([Οικονόμου κ.ά., 2022](https://repository.kallipos.gr/handle/11419/8589)),
       `περιθώρια κατανομή` / `περιθώρια πιθανοφάνεια` ([Στοχαστικές Διαδικασίες, Κεφ. 1](http://repfiles.kallipos.gr/html_books/9759/Chapter_1.html)),
       `τιμή p`, `τυχαίος σπόρος`, `κανονικοποιητική ροή`, `τυχαία αβεβαιότητα`,
       `συχνιστικός` (`✗ συχνοτιστικός`), `δειγματοληψία με επανατοποθέτηση`
       (`✗ με επανάθεση`), `δειγματοληψία με αντίστροφο μετασχηματισμό`,
       `ημιπλάτος` (`✗ ημιεύρος`), `παρεκβολή` (`✗ παρέκταση`), masculine
       `ο VAE, οι VAE`, and `το backend` in `el/strings.yml` (`notebooks.readme`).
2. **2026-12-09 Full 235-File Corpus Audit & Live Deployment (`en-2026.12.02`)**:
   - Completed translation of **all `235` in-scope files (`35,936` translatable
     blocks at `100.0%`, `0` stale, `0` missing, `0` `l10n check` errors, `0`
     locked-block edits)** in `el/book/` (expanding from the 175 files audited
     on 2026-12-02 through all GAN, Diffusion, Optimization Theory, Probability
     & Statistics, Information Theory, Dynamics, and Tools chapters).
   - Folded `2,256` lexicon entries in `el/decisions.md` (`0` unfolded tail),
     completed all UI and 70 landing-page country strings in `el/strings.yml`
     (`0` untranslated), verified the live `el.d2l.ai` HTML + XeLaTeX PDF +
     Beamer builds (`menu: true`), and standardized `nfc: error` alongside
     `decimal: comma, thousands: dot` in `languages.yml`.

## 17. Carbon Review QA Checklist

Run every item below during Layer 1 (per-section) and Layer 2 (whole-chapter)
editorial reviews before committing edits to `el/book/`:

1. **Protected tokens, exercise tags & Unicode NFC (`0` errors)**:
   - Every `$…$`, `$$…$$`, `` `code` ``, `:numref:`, `:eqref:`, `:exref:`,
     `:cite:`, `:citet:`, `§{…}`, `[…](url)`, `{.kicker}`, and `title="…"` fence
     matches the English block 1-to-1; file is 100% Unicode NFC.
   - Exercise tags `[code]`, `[extended]`, `●` / `●●`, and `:exlabel:` are copied
     verbatim (`✗ [κώδικας]`, `✗ [εκτεταμένη]`).
2. **Greek punctuation & script hygiene**:
   - Direct questions end in `;` (`U+003B`, no space before); zero ASCII `?` in
     Greek text; zero copied English semicolons `;` in declarative clauses; zero
     `U+037E`, `U+0387`, `U+00B5`, `U+00A0`, or `U+202F`.
   - Zero mixed-script Latin/Greek homoglyphs inside words, zero accented
     all-caps Greek (`✗ ΆΛΓΕΒΡΑ`), and zero Greek capital `Ι` (`U+0399`) for
     Roman numerals `I`, `II`, `III`.
   - Guillemets `«…»` have no inner spaces; zero straight `"…"` or outer `“…”`
     in Greek prose; **zero em dashes `—`** (including in `Further Reading` link
     titles, which take ` – `); at most one spaced en dash ` – ` per paragraph
     and at most one ano teleia `·` per running-prose sentence.
3. **Enclitic double accents & hiatus vs. synizesis (§2)**:
   - Every proparoxytone (including non-synized `-εια` and `-ιο` nouns:
     `απώλειά του`, `πιθανοφάνειά τους`, `διάρκειά της`, `ακρίβειά τους`,
     `μερίδιό τους`) carries its second accent before post-nominal/post-verbal
     enclitics (`μου, σου, του, της, μας, σας, τους, το, τον, την, τη, τα, τις,
     τες`).
   - Zero spurious second accents before proclitic genitive articles (`✓ το
     μέγεθος της παρτίδας`, `✓ κατά τη διάρκεια της εκπαίδευσης`) or on synized
     `-ια` plurals (`✓ τα κανάλια τους`, `✓ στα χέρια μας`).
4. **Final `-ν` & geminate `ρρ` (§2)**:
   - `την`, `στην`, `αυτήν` keep `-ν` before vowels, `κ, π, τ, ξ, ψ`, voiced
     stops/affricates **`μπ, ντ, γκ, τσ, τζ`** (`✓ την γκαουσιανή`, `✓ στην
     μπεϋζιανή`), `$math$`, `` `code` `` (`✓ στην \`cfg_sample\``),
     `:numref:`/`:eqref:`, digits, and Latin words (`✓ στην Heun`), and drop `-ν`
     before Greek continuants (`τη συνέλιξη`, `στη μνήμη`; clitic pronoun `την`
     keeps `-ν`).
   - `προρρύθμιση`, `προρρυθμιστής`, `προρρυθμισμένος` keep geminate `ρρ`.
5. **Numbers & cross-references (§4, §6, §15.1)**:
   - Greek prose, captions, slides, and tables use decimal `,` (`0,03`, `1,13`)
     and thousands `.` (`10.000`, `\$64.000`), keeping `.` in math, code,
     versions/courses, and USD cents (`\$2.50`).
   - Zero genitive `του / της / των` before `:numref:` or `:eqref:` (check line
     wraps!); every `tab_` reference takes accusative `στον` / `τον` or
     parenthetical `(βλ. :numref:\`tab_x\`)` (`✗ ο :numref:\`tab_x\``,
     `✗ (:numref:\`tab_x\`)`); `chap_classification_generalization` takes
     feminine `στην` / `η`; `:exref:` takes capitalized `Άσκηση` / `Ασκήσεις`;
     `:citet:` takes no article.
6. **Slide register & English gloss hygiene (§5.5, §9)**:
   - Zero 1st-person plural verbs/pronouns (`έχουμε`, `βλέπουμε`, `μπορούμε`,
     `θεωρούμε`, `ας …`, `μας`) and zero conversational 2nd-person `σας` /
     `Παρατηρήστε` on content slides.
   - English glosses appear **at most once per `.md` file in body prose only**,
     with lowercase common nouns (`(fast Fourier transform, FFT)`), and **zero**
     added `(English)` glosses in headings, slides, kickers, captions, tables,
     or exercises.
7. **Chapter-wide consistency (§8, §15.2–§15.4)**:
   - Recurring headings, slide titles, kickers, and `**Θεώρημα.**` /
     `**Πρόταση.**` / `**Απόδειξη.**` bold periods match §8 and §15.3; acronym
     genders match §15.2; domain splits (`κανάλι` vs. `δίαυλος`, `διασκελισμός`
     vs. `άλμα`, `εξασθένηση βαρών` vs. `μείωση` vs. `απόσβεση`) match §15.4.
