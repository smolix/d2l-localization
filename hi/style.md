# Style guide: Hindi (hi)

Updated 2026-12-02 following two native-speaker reviews (2026-11-27 in §14;
2026-12-02 in §15) and cross-verification against Hindi university instruction
from [NPTEL-NOC IIT Madras / IIIT-Delhi Machine Learning in Hindi](https://nptel.ac.in/courses/106106247),
[C-DAC AI/DL & Linear Algebra Curriculum](https://cdac.in/index.aspx?id=DAC&courseid=97),
and [IIT Kanpur SATHEE AI Study Notes](https://sathee.iitk.ac.in/hi/sathee-railway-exams/rrb-exams/rrb-alp/study-materials/notes/04-general-awareness/science-technology/recent-scientific-advancements-ai-and-it-trends/).
Translators read this with every unit (TRANSLATING.md §7–§8). Each rule has
one reason and one example (English → Hindi, or ✗ wrong / ✓ right). Sentences
marked *fable*, *astra*, *opus* or *sonnet* are quoted from the translation
test `evals/hi-conv-layer/`.

Order of authority: `hi/decisions.md` (injected into every unit's `=== BRIEF ===`),
then this guide, then `glossary/terms/hi.jsonl`. The glossary says *what* a term
is; this guide says *how to choose, spell, combine and inflect*. **A `proposed`
glossary entry never overrides §5.1**: if an entry still holds an obscure Sanskrit
coinage or a half-translated hybrid compound for a university STEM or ML/CS term,
write the English term in Devanagari per §2 and §5.1 and record it in DECISIONS.

The reader is an Indian student, researcher or engineer who knows everyday Hindi
and school arithmetic in Hindi, encounters university linear algebra, probability,
calculus and computer science through English lectures, papers and code (or
bilingual IIT/NPTEL Hindi lectures), and moves back and forth between Hindi
explanations and English documentation. The prose must read like natural Hindi
written by a fluent Indian ML practitioner—neither the artificial Sanskritised
Hindi of government glossaries (`आव्यूह`, `इष्टतमीकरण`, `संभाविता`, `क्रॉस-सहसंबंध`)
nor casual chat Hinglish (`यूज़ करना`, `इम्पॉर्टेंट`, `सिंपल`).

## 1. Register and syntax

**Decision: the authors are हम, the reader is आप, never तुम or तू.** Reason:
हम carries the book's collaborative "we derive this together" voice; तुम talks
down to the reader.

| English | Hindi | Example |
|---|---|---|
| we + action in the text | हम + habitual present (करते हैं) | "We minimize the loss with SGD." → हम SGD से लॉस न्यूनतम करते हैं। |
| "In this section/chapter, we …" (a roadmap) | future (करेंगे) | "In this section, we implement cross-correlation." → इस अनुभाग में हम क्रॉस-कोरिलेशन लागू करेंगे। |
| "we will see", "we will return to" | future | "We will return to this in …" → इस पर हम :numref:`sec_x` में लौटेंगे। |
| "let us", "let's" | आइए, … + subjunctive (देखें) | "Let us look at the gradient." → आइए, ग्रेडिएंट को देखें। |
| "you" = the reader (advice, a question, exercises) | आप + polite forms | "Suppose you want to estimate the price of a house." → मान लें कि आप किसी मकान की कीमत का आकलन करना चाहते हैं। |
| "you can", "one can" = anyone | passive of ability, or हम; no आप | "You can verify this numerically." → इसे संख्यात्मक रूप से जाँचा जा सकता है। |
| "we recommend", "we believe" | हम | "We recommend AdamW." → हम AdamW की सलाह देते हैं। |
| "we" = people, the field | हम मनुष्य, शोधकर्ता | "We humans attend selectively." → हम मनुष्य चुनिंदा चीज़ों पर ही ध्यान देते हैं। |
| "Note that", "Recall that" | ध्यान दें कि …, याद करें कि … | "Recall that $b$ is the bias." → याद करें कि $b$ बायस है। |
| "let $x$ be", "suppose", "consider" | मान लें कि … | "Let the input be a matrix." → मान लें कि इनपुट एक मैट्रिक्स है। |

- **One imperative form: the -एँ/-ें form** (करें, देखें, दिखाएँ, बनाएँ, मान लें),
  in body text, slides and exercises. Not the -इए form (कीजिए, दीजिए, मान
  लीजिए), not the bare infinitive (करना), never करो/कर. Reason: one consistent,
  gender-neutral polite form across prose, slides and exercises:
  ✓ मान लें $\mathbf{X}$ एक $4 \times 4$ इनपुट है।
- **हम takes the masculine plural** (हम देखते हैं), आप likewise (आप देखेंगे).
  No slash forms (✗ देखेंगे/देखेंगी).
- **People are referred to with the honorific plural** where a verb shows it:
  Hinton और उनके सहयोगी … मानते हैं। With ने the verb agrees with the object
  (§4, citations).

**Sentence shape** (each point is checkable):

- **Verb last, and soon.** At most about 25 words in a sentence; split English
  sentences at "which", "where", "so that" (TRANSLATING.md §3 allows splitting
  within a block). A relative clause comes before its noun or as a जो … वह
  pair, not after the noun with जो कि.
  ✗ कर्नेल जो कि डेटा से सीखा गया है, एज को पकड़ता है।
  ✓ डेटा से सीखा गया कर्नेल एज पकड़ता है।
- **Active with हम.** Passive (किया जाता है) only where the agent does not
  matter; never the agent with के द्वारा.
  ✗ ग्रेडिएंट की गणना हमारे द्वारा शृंखला नियम के उपयोग से की जाती है।
  ✓ हम शृंखला नियम से ग्रेडिएंट निकालते हैं।
- **No article.** एक only where the English means "one" or "a certain".
  ✗ दिखाएँगे कि एक कन्वोल्यूशन कैसे एक ही मैट्रिक्स मल्टीप्लिकेशन … बन जाता है (*opus*)
  ✓ दिखाएँगे कि कन्वोल्यूशन कैसे एक ही मैट्रिक्स मल्टीप्लिकेशन … बन जाता है (*fable*)
- **Differential object marking (`को`) — especially with `सीखना` (§15, ruling 7).**
  Ordinary inanimate objects in finite clauses usually take no को: ✗ `Conv2D`
  दोनों पैरामीटरों को दर्ज करता है (*opus*) ✓ `Conv2D` दोनों पैरामीटर रजिस्टर
  करता है (*sonnet*). **Exception with `सीखना`:** when `सीखना` takes a concrete
  mathematical or model object (`कर्नेल`, `वेट`, `पैरामीटर`, `फ़िल्टर`, `एंबेडिंग`,
  `पॉलिसी`, `रिप्रेज़ेंटेशन`)—especially in headings and infinitive phrases—mark
  the object with **को**:
  ✗ `### कर्नेल सीखना` (reads like studying a subject, as in हिंदी सीखना)
  ✓ `### कर्नेल को सीखना` ("Learning a Kernel" — estimating a specific object)
  ✓ डेटा से सीधे कर्नेल को सीखना ; मिनी-बैच SGD से वेट्स को सीखना।
- **At most two of का/की/के in a row.** ✗ नेटवर्क की पहली लेयर के आउटपुट का
  शेप ✓ नेटवर्क की पहली लेयर जो आउटपुट देती है, उसका शेप।
- **Agreement in the perfective.** With ने the verb agrees with an unmarked
  object (हमने लेयर बनाई, हमने कर्नेल बनाया); with को on the object it is
  masculine singular (हमने लेयर को बदला)।
- **Simple tenses.** English simple present → habitual (करता है), not the
  progressive (✗ कर रहा है) unless the English is progressive.
- **Everyday connectives and words**, not officialese: और (तथा only to avoid a
  second और in one phrase), लेकिन, पर, इसलिए, क्योंकि, हालाँकि, यानी, से, सिर्फ़
  or केवल, ज़रूरी, तरीका. Not एवं, किंतु, परंतु, अतएव, अर्थात्, के द्वारा, के माध्यम
  से for plain "by/with", उपरोक्त, तत्पश्चात्. (अतः is allowed in proofs.)
- **No Hinglish for ordinary words.** ✗ यूज़ करना, इम्पॉर्टेंट, सिंपल, डिफ़रेंट,
  रिज़ल्ट, प्रॉब्लम, चेक करना ✓ उपयोग करना, महत्वपूर्ण, सरल, अलग, परिणाम, समस्या,
  जाँचना। English enters only through the term classes of §5.

## 2. Script and spelling

One spelling per word. The standard is the Central Hindi Directorate's
*देवनागरी लिपि तथा हिंदी वर्तनी का मानकीकरण*; the points below are those that
vary in practice.

| Item | Rule | Example |
|---|---|---|
| Unicode form | NFC. Nukta letters are the base letter + U+093C, which is what NFC produces; never the precomposed U+0958–U+095F. | ज़ = ज + ़ ; फ़ = फ + ़ ; ड़ = ड + ़ |
| Invisible characters | None: no ZWJ, ZWNJ, no-break space or soft hyphen (TRANSLATING.md §8). Conjuncts are the font's business. | क्वेरी, सॉफ़्टमैक्स typed plainly |
| Nukta | Always ज़ and फ़ (in English and Perso-Arabic words) and the native ड़, ढ़. Never क़, ख़, ग़. | ✓ ज़रूरी, सफ़ेद, तेज़, सिर्फ़, फ़ीचर, फ़ंक्शन, ऑप्टिमाइज़र, बड़ा, पढ़ना ; ✓ कीमत, कागज़, खुद, बाकी ✗ क़ीमत, काग़ज़, ख़ुद |
| Anusvara for a nasal before a stop | ं, not the half nasal, in Hindi words and in loans. | ✓ संबंध, अंक, हिंदी, टेंसर, एंट्रॉपी, एंबेडिंग, सैंपलिंग, रैंडम ✗ सम्बन्ध, अङ्क, टेन्सर, एम्बेडिंग |
| …except | the half nasal stays (a) before another nasal, य, व, ह (अन्य, सम्मान, जन्म); (b) in loans after ऑ/ॉ (कॉन्टेक्स्ट, कॉन्वेक्स, कॉन्स्ट्रेंड, हॉरिज़ॉन्टल, फ़ॉन्ट); (c) in loans where n meets क, ग, फ़, व at a prefix boundary (एन्कोडर, इन्फ़रेंस, कन्वोल्यूशन, कन्फ़्यूज़न, कन्वर्जेंस, इनवेरिएंस). The glossary spelling decides each term. | ✓ कन्वोल्यूशन, कॉन्वेक्स ✗ कंवोल्यूशन, कॉन्वोल्यूशन |
| Chandrabindu | ँ for a nasal vowel when no vowel sign rises above the headline; ं when one does. In loans only ं. | ✓ जहाँ, पाँच, ऊँचाई, बाएँ, दिखाएँ, हूँ ; में, हैं, नहीं, करें, लेयरों ✗ जहां, पांच, दिखाएं |
| ए, not ये, in verb and plural endings | | ✓ गए, लिए, चाहिए, नई, आएगा ✗ गये, लिये, चाहिये, नयी |
| English vowels | ऑ/ॉ for "loss", "model", "cross"; ऐ/ै for "batch", "map", "random", "matrix". No ऍ/ॅ. | लॉस, मॉडल, क्रॉस, ऑप्टिमाइज़र, कॉलम ; बैच, पैडिंग, रैंडम, मैट्रिक्स, ऐक्टिवेशन |
| English consonants | t, d → ट, ड; th → थ; f → फ़; z and voiced s → ज़; v, w → व; -tion → -शन; -sion → -ज़न; -ing → -िंग. | टोकन, डेटा, थ्रेशोल्ड, फ़िल्टर, नॉर्मलाइज़ेशन, विंडो, कन्फ़्यूज़न, डिफ़्यूज़न, पूलिंग, स्लाइडिंग |
| Fixed spellings | कन्वोल्यूशन / कन्वोल्यूशनल (never कॉन्वोल्यूशन), शृंखला (✗ श्रृंखला), महत्त्व (in महत्त्व सैंपलिंग), अंग्रेज़ी, हिंदी. | शृंखला नियम, महत्त्व सैंपलिंग |
| Word division | Postpositions are separate words after nouns and attached to pronouns; -कर is attached; वाला is separate; ही, भी, तो, तक are separate. | मॉडल में, GPU पर ; उसका, इसमें, हमने ; रखकर ; दो वेट वाला डिटेक्टर |
| Visarga | ः only inside Sanskrit words (अतः, क्रमशः, प्रायः). It is not a colon and a colon is not a visarga. | ✗ उत्तरः ✓ उत्तर: |

## 3. Punctuation and spacing

| Item | Rule | Example |
|---|---|---|
| Sentence end | The danda । (U+0964), set against the last character, one space after. Never a full stop, never the pipe `\|`, never ॥. | "The window fits at four positions." → विंडो चार स्थितियों पर समाती है। |
| ? and ! | As in English; they replace the danda. | क्या ग्रेडिएंट डिसेंट कर्नेल को फिर से पा सकता है? |
| Full stop | Only inside numbers (0.5), Latin abbreviations (et al., vs. inside a name), file names and code. | |
| Danda after a token | Directly after math, code or a reference; tested with the build's pandoc. | … वहाँ $-1$। ; … :numref:`sec_padding` में देखेंगे। ; … करते हैं :cite:`Luo.Li.Urtasun.ea.2016`। |
| Comma | Between items of a list and between clauses where Hindi pauses (before लेकिन, पर, क्योंकि, a जो clause); no comma before और/या in a list. | "Adam, RMSProp, and SGD" → Adam, RMSProp और SGD |
| Colon | As in English, after a lead-in and before a list or a display equation; no space before, one after. | **मुख्य मान्यता:** त्रुटियाँ स्वतंत्र हैं। |
| Semicolon | Only where the English has one and the two halves stay one thought; otherwise a danda. Do not add semicolons to join split sentences. | |
| Dash | The English em dash `—` becomes a comma, a colon or parentheses; where a dash is the only fit, an em dash with a space on each side, at most one pair per sentence. Ranges and pairs keep the en dash of the source (इनपुट–आउटपुट जोड़ा, 40–55). | "the bias—an offset—shifts the plane" → बायस (एक ऑफ़सेट) समतल को खिसकाता है। |
| Hyphen | In repeated and paired Hindi words (एक-एक, अलग-अलग, धीरे-धीरे, प्रविष्टि-दर-प्रविष्टि), in loans the glossary hyphenates (क्रॉस-कोरिलेशन, क्रॉस-एंट्रॉपी, फ़ाइन-ट्यूनिंग, मिनी-बैच, स्लाइडिंग-विंडो अटेंशन), and between a symbol or letter and a suffix-like word (table below). No hyphen between an adjective and its noun. | ✗ लीनियर-रिग्रेशन ✓ लीनियर रिग्रेशन |
| Quotation marks | Type ASCII `"…"`; the build turns them into “…” (tested). Inside them '…'. In a slide `title="…"` the ASCII `"` delimits the attribute, so type “…” (U+201C, U+201D) inside it. | हम क्रॉस-कोरिलेशन को ही "कन्वोल्यूशन" कहते हैं। |
| Parentheses | ASCII `( )`, a space outside, none inside. | क्रॉस-कोरिलेशन (cross-correlation) |
| Abbreviations | Write them out: "e.g." → जैसे, उदाहरण के लिए; "i.e." → यानी; "etc." → आदि; "vs." → बनाम; "cf." → देखें; "std" → मानक विचलन. No Hindi abbreviations with a dot (✗ उदा., इ.). "et al." stays in Latin. English acronyms stay (§5). | |
| Emphasis | Keep `*…*` and `**…**` on the corresponding word(s), around the whole inflected word, never splitting off an ending; add none. The English gloss stays outside the markers. | ✓ *लेयरों* ✗ *लेयर*ों ; `*परिमित अंतर* (finite difference)` |

**Spacing: one ordinary space between Devanagari text and any Latin word,
number, inline math, inline code or reference.** No space before । , ; : ? ! )
or after (. Tested with Pandoc: a reference followed directly by a Devanagari
letter is not recognised, whereas a space or danda works cleanly.

**Postpositions after Latin terms, acronyms, math, code and references** are
separate words, never attached and never hyphenated.

| Case | Rule | Example |
|---|---|---|
| का / की / के | The form follows the noun *after* it (the thing possessed), never the token before it. | $\mathbf{X}$ का शेप, $\mathbf{X}$ की पंक्तियाँ, $\mathbf{X}$ के अवयव ; `corr2d` का आउटपुट ; :numref:`fig_correlation` की गणना |
| में, से, पर, को, तक, ने | Unchanged after any token. | GPU पर, PyTorch में, `X` को, $-\Delta$ से $\Delta$ तक, :numref:`sec_why-conv` में |
| Token as subject of a gendered verb or adjective | Put the token's noun before it and agree with the noun. | मैट्रिक्स $\mathbf{W}$ विरल है। कर्नेल $\mathbf{K}$ खिसकता है। लेयर $i$ … पहुँचती है। |
| Bare symbol, code identifier or model name as subject | Masculine singular. Do not turn the sentence passive to avoid the choice. | $n$ बढ़ता है। BERT … सीखता है। ✓ नीचे `Conv2D` दोनों पैरामीटर रजिस्टर करता है (*sonnet*) |
| Acronyms and Latin names | No English plural -s, no Hindi ending, no apostrophe. Show the plural with a numeral, a quantifier or a head noun. | दो GPU, सभी GPU पर, डीप CNN में ✗ GPUs, GPUओं, CNN्स, Adam's |
| Symbol or number + suffix-like word | Hyphen after math or a letter; ordinals with digits are written solid. | $d$-डाइमेंशनल, $k$-गुना, Q-लर्निंग, n-ग्राम, p-मान ; 10वाँ, 21वीं |
| Latin name + Hindi noun | A space, no hyphen. | Adam ऑप्टिमाइज़र, ReLU ऐक्टिवेशन, GPU मेमोरी, KV कैश, Fashion-MNIST इमेज |

**Order of protected tokens.** Hindi is verb-final and postpositional, so two
tokens of a class sometimes change places. First try the English order (front
the topic, keep the verb last). If natural Hindi needs another order, write
natural Hindi and name the block in NOTES; the check then accepts it. Never
distort a sentence to silence the warning.

## 4. Cross-references and citations

The Hindi build prints the prefix and the number: अध्याय 7, अनुभाग 7.2,
चित्र 7.2.1, तालिका 7.2.1, समीकरण 7.2.1 (configured in `hi/strings.yml`, §11).
Do not write a prefix of your own.

| English | Hindi |
|---|---|
| "In :numref:`sec_why-conv`, we derived …" | :numref:`sec_why-conv` में हमने … व्युत्पन्न किया था। |
| "as shown in :numref:`fig_x`, the loss falls" | जैसा :numref:`fig_x` में दिखाया गया है, लॉस घटता है। |
| "see :numref:`sec_sgd`" | :numref:`sec_sgd` देखें ; in parentheses (:numref:`sec_sgd`) |
| ":numref:`fig_x` shows the kernel" | :numref:`fig_x` में कर्नेल दिखाया गया है। |
| "the experiment of :numref:`subsec_x`" | :numref:`subsec_x` का प्रयोग |
| "We implement :eqref:`eq_corr2d` in `corr2d`." | हम :eqref:`eq_corr2d` को `corr2d` में लागू करते हैं। |
| ":citet:`Vaswani.2017` introduced …" | :citet:`Vaswani.2017` ने … प्रस्तुत किया। |
| "… do :cite:`Luo.2016`." | … करते हैं :cite:`Luo.2016`। |

- ✗ चित्र :numref:`fig_x` में, ✗ अनुभाग :numref:`sec_x` देखें: the prefix would
  print twice.
- **Do not make a reference the subject of a verb that shows gender.** Use में
  and let the verb agree with the thing shown. If a reference must be the
  subject, agree with the printed noun: ✓ :numref:`tab_x` … दिखाती है.

## 5. Terminology architecture: Hindi prose vs. Devanagari STEM/ML loans vs. Latin names

### 5.1 The five term classes and the Compound Cohesion Rule

Both native-speaker reviews (§14, §15) and Hindi university courses from
[NPTEL-NOC (IIT Madras / IIIT-Delhi)](https://nptel.ac.in/courses/106106247),
[C-DAC](https://cdac.in/index.aspx?id=DAC&courseid=97), and
[IIT Kanpur SATHEE](https://sathee.iitk.ac.in/hi/sathee-railway-exams/rrb-exams/rrb-alp/study-materials/notes/04-general-awareness/science-technology/recent-scientific-advancements-ai-and-it-trends/)
converge on two core principles:

1. **Where the Hindi–transliteration boundary sits:** Elementary school
   arithmetic, basic geometry, and everyday operational verbs/nouns stay in
   transparent Hindi (`अवयववार गुणा करते हैं और गुणनफलों को जोड़ते हैं`, `वर्ग त्रुटि`,
   `माध्य`, `औसत`, `प्रायिकता`, `न्यूनतम करना`, `प्रशिक्षण`). By contrast,
   **university-level STEM nouns and adjectives** (linear algebra, multivariable
   calculus, statistical estimation, mathematical optimization) and **all
   ML/DL/CS terms of art** are written as **English words in Devanagari**
   (`मैट्रिक्स`, `वेक्टर`, `स्केलर`, `फ़ंक्शन`, `डेरिवेटिव`, `वेरिएंस`, `कोरिलेशन`,
   `क्रॉस-कोरिलेशन`, `रिग्रेशन`, `लाइकलीहुड`, `ऑप्टिमाइज़ेशन`, `कन्वर्जेंस`, `कॉन्वेक्स`,
   `रैंडम`, `एज`, `इमेज`, `स्लाइडिंग विंडो`, `डीप नेटवर्क`). Obscure CSTT
   Sanskrit coinages (`आव्यूह`, `सदिश`, `अदिश`, `फलन`, `सारणिक`, `अभिलक्षणिक मान`,
   `इष्टतमीकरण`, `संभाविता`, `प्रतिगमन`, `यादृच्छिक`) force Indian technical readers
   to mentally back-translate into English and are **never used as primary terms**.
2. **Compound Cohesion Rule (no translation–transliteration hybrids, §15 rulings 1, 4, 8):**
   A multi-word technical term of art must stay in one register rather than
   translating one half and transliterating the other:
   - ✗ `क्रॉस-सहसंबंध` → ✓ **क्रॉस-कोरिलेशन** (*cross-correlation*)
   - ✗ `खिसकती विंडो` → ✓ **स्लाइडिंग विंडो** (*sliding window*; use verb `खिसकाना` only when *slide* is a finite verb in a clause: `हम कर्नेल को इनपुट पर खिसकाते हैं`)
   - ✗ `गहरे नेटवर्क` / `गहरे CNN` → ✓ **डीप नेटवर्क** / **डीप CNN** / **डीप मॉडल** (*deep network*; use `गहराई` only for the standalone noun *depth*)
   - ✗ `कन्फ़्यूज़न आव्यूह` / `पैच आव्यूह` / `ग्राम आव्यूह` → ✓ **कन्फ़्यूज़न मैट्रिक्स** / **पैच मैट्रिक्स** / **ग्राम मैट्रिक्स**
   - ✗ `फ़ीचर सदिश` / `सदिश क्षेत्र` → ✓ **फ़ीचर वेक्टर** / **वेक्टर फ़ील्ड**
   - ✗ `लॉस फलन` / `ऐक्टिवेशन फलन` → ✓ **लॉस फ़ंक्शन** / **ऐक्टिवेशन फ़ंक्शन**
   - ✗ `बीम खोज` / `लालची डीकोडिंग` / `रैंडम खोज` → ✓ **बीम सर्च** / **ग्रीडी डीकोडिंग** / **रैंडम सर्च**
   - ✗ `अधिकतम पूलिंग` / `वैश्विक औसत पूलिंग` → ✓ **मैक्स पूलिंग** / **ग्लोबल एवरेज पूलिंग**
   - ✗ `बड़ा भाषा मॉडल` / `मास्क्ड भाषा मॉडल` → ✓ **लार्ज लैंग्वेज मॉडल (LLM)** / **मास्क्ड लैंग्वेज मॉडल**
   *(Combining a technical loan with a transparent Class-1 operational word in
   running prose—such as `प्रशिक्षण सेट`, `वैलिडेशन सटीकता`, `परीक्षण त्रुटि`,
   `मैट्रिक्स को वेक्टर से गुणा करना`, `सीखा हुआ कर्नेल`—is natural Hindi and not a
   hybrid coinage.)*

| Class | Rule | Canonical Examples |
|---|---|---|
| **1. Transparent school arithmetic, geometry & operational prose** | Plain, universally understood Hindi words. | जोड़ना / योग, घटाना / अंतर, गुणा करना / गुणनफल, भाग / अनुपात, वर्ग (`वर्ग त्रुटि`), अवयव / अवयववार (`अवयववार गुणा करना`), पंक्ति, स्तंभ, औसत, माध्य, माध्यिका, मानक विचलन, प्रायिकता, संभावना, सटीकता, त्रुटि, शोर, दूरी, प्रमेय, असमिका, समीकरण, शृंखला नियम, परिमित अंतर, स्थानीय / वैश्विक न्यूनतम और अधिकतम, प्रशिक्षण, परीक्षण, उदाहरण, नमूना, चरण, गहराई, चौड़ाई, ऊँचाई, आकार |
| **2. University STEM (linear algebra, calculus, statistical inference, optimization)** | Devanagari transliteration matching IIT/NPTEL Hindi lectures (never CSTT Sanskritisms). | स्केलर, वेक्टर, मैट्रिक्स, टेंसर, मैट्रिक्स मल्टीप्लिकेशन, मैट्रिक्स फ़ैक्टराइज़ेशन, ट्रांसपोज़, डिटर्मिनेंट, ट्रेस, रैंक, नॉर्म, डॉट प्रोडक्ट, इनर / आउटर प्रोडक्ट, वेक्टर स्पेस, सबस्पेस, कॉलम / नल स्पेस, स्टेट / लेटेंट स्पेस, डाइमेंशन, डाइमेंशनलिटी रिडक्शन, ऑर्थोगोनल, ऑर्थोनॉर्मल बेसिस, प्रोजेक्शन, पॉज़िटिव डेफ़िनिट / सेमी-डेफ़िनिट, आइगेनवैल्यू, आइगेनवेक्टर, सिंगुलर वैल्यू डीकंपोज़िशन (SVD), सूडो-इनवर्स, फ़ंक्शन, डेरिवेटिव, पार्शियल डेरिवेटिव, ऑटोमैटिक डिफ़रेंशिएशन, जैकोबियन, हेसियन, वेरिएंस, कोवेरिएंस, कोरिलेशन, क्रॉस-कोरिलेशन, ऑटोकोरिलेशन, रिग्रेशन (`लीनियर / लॉजिस्टिक / रिज / सॉफ़्टमैक्स रिग्रेशन`), लाइकलीहुड (`मैक्सिमम लाइकलीहुड`, `लॉग-लाइकलीहुड`), प्रायर, पोस्टीरियर, नॉर्मल डिस्ट्रिब्यूशन, स्टैंडर्ड नॉर्मल डिस्ट्रिब्यूशन, रैंडम (`रैंडम वेरिएबल`, `रैंडम सैंपल`, `रैंडम वॉक`), एक्सपेक्टेशन (or `प्रत्याशा`), एस्टिमेटर, ऑप्टिमाइज़ेशन (`कॉन्वेक्स / कॉन्स्ट्रेंड / नॉन-कॉन्वेक्स / बेज़ियन ऑप्टिमाइज़ेशन`), कन्वर्जेंस, कॉन्वेक्स फ़ंक्शन / सेट, सैडल पॉइंट, मोमेंटम, लाइन सर्च, प्रीकंडीशनर, हाइपरबोलिक टैंजेंट (tanh), कोसाइन सिमिलैरिटी |
| **3. ML, DL, CV, NLP, RL & systems terms of art** | Devanagari transliteration with strict compound cohesion. | मशीन लर्निंग, डीप लर्निंग, डीप नेटवर्क, न्यूरल नेटवर्क, सुपरवाइज़्ड / अनसुपरवाइज़्ड / सेल्फ़-सुपरवाइज़्ड / कॉन्ट्रास्टिव / रीइन्फ़ोर्समेंट लर्निंग, प्री-ट्रेनिंग, पोस्ट-ट्रेनिंग, फ़ाइन-ट्यूनिंग, इन-कॉन्टेक्स्ट लर्निंग, लेयर (`डेंस लेयर`, `हिडन लेयर`, `कन्वोल्यूशनल लेयर`), वेट (`वेट डिके`, `वेट शेयरिंग`, `वेट टाइइंग`), बायस, लॉस (`लॉस फ़ंक्शन`, `लॉस लैंडस्केप`), ग्रेडिएंट (`ग्रेडिएंट डिसेंट`, `वैनिशिंग / एक्सप्लोडिंग ग्रेडिएंट`, `ग्रेडिएंट क्लिपिंग`), बैच / लेयर / स्पेक्ट्रल नॉर्मलाइज़ेशन, रेगुलराइज़ेशन, जनरलाइज़ेशन, ड्रॉपआउट, ओवरफ़िटिंग, अंडरफ़िटिंग, इमेज, एज (`एज डिटेक्शन`, `एज डिटेक्टर`, `एज मैप`), पैच (`पैच मैट्रिक्स`), स्लाइडिंग विंडो, स्ट्राइड, पैडिंग, डाइलेशन, पूलिंग (`मैक्स / एवरेज / ग्लोबल एवरेज पूलिंग`), रिसेप्टिव फ़ील्ड, ट्रांसलेशन इक्विवेरिएंस / इनवेरिएंस, लोकैलिटी, बाउंडिंग बॉक्स, एंकर बॉक्स, सीक्वेंस (`सीक्वेंस-टू-सीक्वेंस`, `सीक्वेंस मॉडलिंग`), टोकन, टोकनाइज़ेशन, वोकैबुलरी, एंबेडिंग, लैंग्वेज मॉडल (`लार्ज लैंग्वेज मॉडल (LLM)`), अटेंशन (`क्वेरी`, `की`, `वैल्यू`), ट्रांसफ़ॉर्मर, एन्कोडर, डीकोडर, बीम सर्च, ग्रीडी डीकोडिंग, परप्लेक्सिटी, डिफ़्यूज़न मॉडल, फ़्लो मैचिंग, मिक्सचर ऑफ़ एक्सपर्ट्स (MoE), राउटर, रूफ़लाइन मॉडल, अरिथमेटिक इंटेंसिटी, कंप्यूट-बाउंड, मेमोरी-बाउंड, मिक्स्ड / हाफ़ / सिंगल / डबल प्रीसिज़न |
| **4. Everyday computing words** | Settled Devanagari loan; never glossed with `(english)`. | कंप्यूटर, कोड, फ़ाइल, डेटा, डेटासेट, प्रोग्राम, लूप, इंडेक्स, एरे, फ़्रेमवर्क, लाइब्रेरी, मेमोरी, इनपुट, आउटपुट, पैरामीटर, क्लास, विंडो, स्टैक, नोटबुक (`जुपिटर नोटबुक`), बिल्ट-इन |
| **5. Proper names, named models/optimizers, acronyms & code** | Exact Latin script (never transliterated, never translated). | Adam, AdamW, AdaGrad, RMSProp, Muon, Shampoo, Hyperband, ResNet, VGG, BERT, Mamba, PyTorch, JAX, Fashion-MNIST, ImageNet, ReLU, Leaky ReLU, GELU, SwiGLU, RMSNorm, ALiBi, adaLN-Zero, InfoNCE, BLEU, RMSE, GPU, CUDA, HBM, SRAM, DDPM, DDIM, word2vec, GloVe, Lasso, Neural ODE, Wasserstein GAN, im2col |
| **6. Forbidden coinages & hybrids** | Never use in text, slides or headings. | ✗ आव्यूह, सदिश, अदिश, फलन, सारणिक, अभिलक्षणिक मान, इष्टतमीकरण, संभाविता, प्रतिगमन, यादृच्छिक, क्रॉस-सहसंबंध, खिसकती विंडो, गहरे नेटवर्क, लालची खोज/डीकोडिंग, लुप्त होता ग्रेडिएंट, गहन अधिगम, यंत्र अधिगम, तंत्रिका जाल, संवलन, स्थानांतरण समचरता/निश्चरता, ग्रहणशील क्षेत्र, छवि (for image), स्तर (for layer), कुंजी (for attention key) |

### 5.2 Gender of loan nouns

Every Hindi noun has a gender, and compounds take the gender of their final noun:

| Gender | Loans |
|---|---|
| **Masculine** | मॉडल, नेटवर्क, वेट, कर्नेल, टेंसर, वेक्टर, मैट्रिक्स, स्केलर, एरे, ग्रेडिएंट, लॉस, बायस, फ़ीचर, फ़िल्टर, चैनल, पिक्सेल, एज (CV edge), टोकन, बैच, एपॉक, पैरामीटर, इनपुट, आउटपुट, डेटा, डेटासेट, लेबल, स्ट्राइड, मास्क, प्रॉम्प्ट, नॉर्म, स्कोर, लॉजिट, शेप, पैच, कैश, ग्राफ़, स्टैक, एजेंट, ट्रांसफ़ॉर्मर, एन्कोडर, डीकोडर, ऑप्टिमाइज़र, जनरेटर, डिस्क्रिमिनेटर, क्रिटिक, राउटर, अटेंशन, ड्रॉपआउट, सॉफ़्टमैक्स, लर्निंग रेट, शेड्यूल, चेकपॉइंट, फ़ंक्शन, डेरिवेटिव, डिटर्मिनेंट, ट्रेस, ट्रांसपोज़, वेरिएंस, कोवेरिएंस, मोमेंटम, स्पेस, डाइमेंशन; all `-शन` / `-ज़न` nouns (`ऐक्टिवेशन`, `कन्वोल्यूशन`, `कोरिलेशन`, `क्रॉस-कोरिलेशन`, `नॉर्मलाइज़ेशन`, `रेगुलराइज़ेशन`, `जनरलाइज़ेशन`, `ऑप्टिमाइज़ेशन`, `रिग्रेशन`, `प्रोजेक्शन`, `डिफ़्यूज़न`, `प्रीसिज़न`) |
| **Feminine** | लेयर, इमेज, विंडो, क्लास, यूनिट, रैंक, क्वेरी, की (attention key), वैल्यू, आइगेनवैल्यू, मेमोरी, लाइब्रेरी, एंट्रॉपी, लेटेंसी, ट्रैजेक्टरी, परप्लेक्सिटी, लाइकलीहुड, कन्वर्जेंस, कॉन्वेक्सिटी, लोकैलिटी, स्पार्सिटी, वोकैबुलरी, पॉलिसी, सीक्वेंस, नोटबुक, पाइपलाइन, बेसलाइन; all `-इंग` nouns (`पूलिंग`, `पैडिंग`, `सैंपलिंग`, `एंबेडिंग`, `लर्निंग`, `प्री-ट्रेनिंग`, `पोस्ट-ट्रेनिंग`, `फ़ाइन-ट्यूनिंग`, `क्लिपिंग`, `राउटिंग`, `मास्किंग`) |

✓ द्वि-आयामी कन्वोल्यूशनल लेयर अपने इनपुट का सीखे हुए कर्नेल के साथ क्रॉस-कोरिलेशन निकालती है और उसमें एक स्केलर बायस जोड़ती है।

### 5.3 Plural and oblique forms of loans

Loans inflect as Hindi nouns. Never use English plural `-s`/`-es`.

| Noun | Direct plural | Oblique plural | Not |
|---|---|---|---|
| Masculine loan (कर्नेल, मैट्रिक्स, वेक्टर, टोकन, पैरामीटर, एज) | unchanged: दो कर्नेल, दोनों मैट्रिक्स | -ों: कर्नेलों में, मैट्रिक्सों को, पैरामीटरों से | ✗ कर्नेल्स, मैट्रिक्सेज़, टोकन्स, पैरामीटर्स |
| Feminine loan in a consonant (लेयर, इमेज, क्लास, सीक्वेंस) | -ें: लेयरें, इमेजें | -ों: लेयरों में, इमेजों में | ✗ लेयर्स, इमेजेस |
| Feminine loan in -ई (क्वेरी, लाइब्रेरी, पॉलिसी) | -इयाँ: क्वेरियाँ | -इयों: क्वेरियों में | ✗ क्वेरीज़ |
| Loan in -ओ / -ऊ (विंडो, वैल्यू) | unchanged: चारों विंडो | unchanged: विंडो में, सभी वैल्यू में | |
| डेटा | singular mass noun: डेटा उपलब्ध है | डेटा से | ✗ डेटाओं, डेटे |

### 5.4 Verbs

Everyday actions keep Hindi verbs (सीखना, चलाना, बदलना, जोड़ना, घटाना, गुणा
करना, निकालना, जाँचना, खिसकाना). Technical actions use loan noun/adjective +
करना; never an English `-ed` participle (✗ ट्रेन्ड मॉडल, ✗ लर्न करता है).

| English | Hindi | Not |
|---|---|---|
| train | प्रशिक्षित करना; a trained model प्रशिक्षित मॉडल | ट्रेन करना |
| pretrain, fine-tune | प्री-ट्रेन करना, फ़ाइन-ट्यून करना; प्री-ट्रेन किया हुआ मॉडल | पूर्व-प्रशिक्षित |
| learn (a kernel / weights / representation) | को सीखना (`कर्नेल को सीखना`, `वेट्स को सीखना`); learned kernel सीखा हुआ कर्नेल; learnable सीखने योग्य | लर्न करना; bare `कर्नेल सीखना` in headings |
| slide (verb) vs. sliding window (noun) | verb: खिसकाना (`हम कर्नेल को इनपुट पर खिसकाते हैं`); noun: स्लाइडिंग विंडो | `खिसकती विंडो` for the technical noun |
| multiply elementwise and sum products | अवयववार गुणा करना और गुणनफलों को जोड़ना | |
| compute, evaluate | निकालना, गणना करना; का मान निकालना | कंप्यूट करना |
| implement | लागू करना (noun: कार्यान्वयन) | इम्प्लीमेंट करना |
| initialize | इनिशियलाइज़ करना (noun: इनिशियलाइज़ेशन) | आरंभ करना (= to begin) |
| minimize, maximize, optimize | न्यूनतम करना, अधिकतम करना, ऑप्टिमाइज़ करना | इष्टतमीकृत करना |
| normalize, regularize, generalize, quantize | नॉर्मलाइज़ करना, रेगुलराइज़ करना, जनरलाइज़ करना, क्वांटाइज़ करना | सामान्यीकृत करना |
| differentiate, derive (a formula) | अवकलन करना / डेरिवेटिव निकालना; व्युत्पन्न करना | |
| sample (from a distribution) | $p$ से $x$ का नमूना लेना | सैंपल करना |
| update, encode, decode, mask, clip, cache, backpropagate | अपडेट करना, एन्कोड करना, डीकोड करना, मास्क करना, क्लिप करना, कैश करना, बैकप्रॉपैगेट करना | |
| pad, pool | पैडिंग लगाना, पूलिंग करना | पैड करना |
| flatten, stack, reshape, transpose | फ़्लैटन करना (or समतल करना); एक के ऊपर एक रखना / स्टैक करना; शेप बदलना; ट्रांसपोज़ करना | चपटा करना |
| overfit, underfit | मॉडल ओवरफ़िट करता है / अंडरफ़िट करता है | |

### 5.5 The English term in parentheses

**Add the lowercase singular English term once per page (one numbered section
of the book), at its first occurrence in body text, after newly introduced or
multi-syllable technical terms of Class 2 and Class 3, and after Class-1
mathematical terms whose everyday sense does not already show the English term:
`देवनागरी पद (english term)`, outside emphasis markers.** Check `CONTEXT`: if
an earlier unit on the same page already introduced the gloss, do not repeat it.

- **Include on first body mention per page:** `क्रॉस-कोरिलेशन (cross-correlation)`,
  `रिसेप्टिव फ़ील्ड (receptive field)`, `ट्रांसलेशन इक्विवेरिएंस (translation equivariance)`,
  `ट्रांसलेशन इनवेरिएंस (translation invariance)`, `लोकैलिटी (locality)`,
  `स्लाइडिंग विंडो (sliding window)`, `एज मैप (edge map)`, `बैंडेड मैट्रिक्स (banded matrix)`,
  `आइगेनवैल्यू (eigenvalue)`, `मैक्सिमम लाइकलीहुड (maximum likelihood)`,
  `*परिमित अंतर* (finite difference)`.
- **Skip universal short loans and Class-4/5 words** unless that section
  formally introduces and defines the concept for the first time: do not gloss
  `डेटा`, `इनपुट`, `आउटपुट`, `कोड`, `मॉडल`, `लेयर`, `नेटवर्क`, `इमेज`, `वेट`,
  `वेक्टर`, `मैट्रिक्स`, `टेंसर`, `लॉस`, `कर्नेल` on ordinary pages.
- **With an acronym**, give the full term and acronym on first mention as in
  `hi.jsonl` (`स्टोकेस्टिक ग्रेडिएंट डिसेंट (SGD)`, `सिंगुलर वैल्यू डीकंपोज़िशन (SVD)`),
  and afterwards follow the English source (`SGD`, `SVD`).
- **Never** add `(english)` glosses in headings, captions, slide titles, slide
  kickers, slide bullets, table cells or exercises, and keep common nouns inside
  parenthetical glosses lowercase (`क्रॉस-कोरिलेशन (cross-correlation)`,
  `गाउसियन प्रोसेस (Gaussian process)`).

## 6. Numbers and units

**Decision: Latin digits 0–9 everywhere, never Devanagari digits ०–९; the
decimal point and the thousands comma exactly as in the English.**

| Item | Rule | Example |
|---|---|---|
| Decimal, thousands | As in the source. No Indian grouping. | "10,000 images" → 10,000 इमेजें ; 100,000 ✗ 1,00,000 |
| Number words | सौ, हज़ार, मिलियन, बिलियन, ट्रिलियन with the English numeral unchanged. No conversion to लाख, करोड़, अरब. | "3 million parameters" → 3 मिलियन पैरामीटर ✗ 30 लाख |
| Digits or words | Match the English source. Never spell out a digit. | "two hidden layers" → दो हिडन लेयरें ; 10 एपॉक |
| Ordinals | पहला, दूसरा, तीसरा, चौथा, पाँचवाँ … दसवाँ, agreeing with the noun (तीसरी लेयर); above ten, digits + वाँ/वीं/वें. | "the third epoch" → तीसरा एपॉक ; 14वीं लेयर |
| Percent | `%` attached; प्रतिशत only where the English writes "percent". | "45% fewer parameters" → 45% कम पैरामीटर |
| Units | Symbols in Latin as in the source; time words written out become सेकंड, मिनट, घंटे, दिन. | 24 GiB, 5 ms ; "3 hours" → 3 घंटे |
| Ranges & multipliers | Source en dash (`40–55`); `"from a to b"` → `a से b तक`; prose `N गुना` (`लगभग 2 गुना तेज़`), keeping `×` in slides, captions, tables and math. | "for 10 epochs" → 10 एपॉक तक (never के लिए) |

## 7. Names and structure words

- **Models, libraries, datasets, companies, hardware, benchmarks:** Latin, as
  in English (§5.1 Class 5).
- **People, when they act in the text:** Latin script, no honorific title (`Gauss ने …`).
- **Terms named after people:** Devanagari only for names with settled Hindi
  mathematical spellings: न्यूटन, गाउस (गाउसियन), बेज़ (बेज़ियन), मार्कोव, टेलर,
  लाग्रांज (लाग्रांजियन), ऑयलर, यूक्लिड (यूक्लिडीय), बर्नूली, पॉइसन, फूरिये, लाप्लास,
  बेलमैन, जेनसेन, ब्राउनी गति, जैकोबियन, हेसियन, मोंटे कार्लो, इतो. Every other
  personal name stays Latin + space + Devanagari noun: Fisher इन्फ़ॉर्मेशन मैट्रिक्स,
  Wasserstein दूरी, Cholesky डीकंपोज़िशन, Kronecker प्रोडक्ट, Hadamard प्रोडक्ट,
  Nesterov मोमेंटम, Huber लॉस, Xavier इनिशियलाइज़ेशन, He इनिशियलाइज़ेशन.
- **Structure words:** भाग (part), अध्याय (chapter), अनुभाग (section),
  उप-अनुभाग (subsection), परिशिष्ट (appendix), चित्र (figure), तालिका (table),
  समीकरण (equation); Summary → सारांश, Exercises → अभ्यास, Discussions → चर्चा,
  References → संदर्भ; Theorem → प्रमेय, Proposition → प्रतिज्ञप्ति, Lemma → लेम्मा,
  Corollary → उपप्रमेय, Definition → परिभाषा, Proof → उपपत्ति, Remark → टिप्पणी,
  Example → उदाहरण (with the danda `।` or colon `:` placed inside closing bold
  markers: `**प्रमेय 3.2.1।**`, `**प्रतिज्ञप्ति।**`, `**लेम्मा।**`, `**उपप्रमेय।**`,
  `**परिभाषा।**`, `**उपपत्ति।**`).

## 8. Headings, captions, slides, exercises, notes

| Kind | Rule | Example |
|---|---|---|
| `heading` | Concise noun phrase or infinitive phrase, no danda, no English gloss. **Heading fidelity (§15, rulings 6 & 7):** (1) Never pad short structural headings with extra nouns not in the source (`"The Layer"` → `लेयर`, never `✗ लेयर की बनावट`; `"The Operation"` → `संक्रिया`, never `✗ गणना की विधि`). (2) For `"Learning a <Object>"`, always include `को` (`"Learning a Kernel"` → `कर्नेल को सीखना`, never `✗ कर्नेल सीखना`). | "Convolutions for Images" → इमेजों के लिए कन्वोल्यूशन ; "Cross-Correlation" → क्रॉस-कोरिलेशन ; "The Layer" → लेयर ; "Edge Detection" → एज डिटेक्शन ; "Learning a Kernel" → कर्नेल को सीखना ; "Why Depth Helps" → गहराई क्यों मदद करती है? |
| `caption` | Body register without हम and आप; a danda wherever the English caption has a full stop. Keep `(a)`, `(b)`. | "Two-dimensional cross-correlation." → द्वि-आयामी क्रॉस-कोरिलेशन। |
| `slide_title`, `kicker` | Noun phrase, as short as the English, no danda; "vs." → बनाम, "&" → और. | `title="Theoretical vs. Effective Receptive Fields"` → `title="सैद्धांतिक बनाम इफ़ेक्टिव रिसेप्टिव फ़ील्ड"` ; `[Sliding-Window Inner Products]{.kicker}` → `[स्लाइडिंग-विंडो इनर प्रोडक्ट]{.kicker}` |
| `slide_text` | Short statements or noun phrases; no हम, no आप; instructions in the -एँ form; a danda iff the English bullet ends in a full stop. Bold lead-ins keep their bold and colon. | "- **45% fewer parameters:** $27 c^2$ weights instead of $49 c^2$." → - **45% कम पैरामीटर:** $49 c^2$ के बजाय $27 c^2$ वेट। |
| `exercise` | The -एँ imperative; direct questions with ?. Bold lead-in keeps its danda inside bold where English has `.` inside bold. Copy `[code]`, ● and `:exlabel:` unchanged. | "**Hand-designed kernels.** Design some kernels manually." → **हाथ से डिज़ाइन किए गए कर्नेल।** कुछ कर्नेल हाथ से डिज़ाइन करें। |
| `tab_note`, `note`, `table_row` | Surroundings' register; never compare frameworks in `tab_note`. Labels: **टिप्पणी:**, **चेतावनी:**, **सुझाव:**, **उत्तर:**. | |

The cover kicker `[Dive into Deep Learning · §2.1]{.kicker}` is rewritten by the
build; copy it unchanged.

## 9. Known pitfalls

### 9.1 Words with more than one sense

| English | Sense → Hindi | Not |
|---|---|---|
| edge, border | CV image feature → **एज** (एज डिटेक्शन, एज डिटेक्टर, एज मैप, वर्टिकल एज); geometric border/boundary of an array or region → **किनारा / सीमा** (निर्णय सीमा) | किनारा मैप, किनारा संसूचक (§15) |
| image, figure | input/visual image → **इमेज** (इमेजें, इमेजों में, इमेज क्लासिफ़िकेशन, इमेज पैच); numbered book figure → **चित्र** | छवि, तस्वीर; चित्र for pixel data (§14) |
| matrix, vector, scalar | **मैट्रिक्स**, **वेक्टर**, **स्केलर** in prose and all compounds (पैच मैट्रिक्स, बैंडेड मैट्रिक्स, कन्फ़्यूज़न मैट्रिक्स, फ़ीचर वेक्टर, यूनिट वेक्टर) | आव्यूह, सदिश, अदिश (§15) |
| cross-correlation, correlation, covariance, variance | **क्रॉस-कोरिलेशन**, **कोरिलेशन**, **कोवेरिएंस**, **वेरिएंस** | क्रॉस-सहसंबंध, सहसंबंध, सहप्रसरण, प्रसरण (§15) |
| sliding window vs. slide | technical noun → **स्लाइडिंग विंडो** (स्लाइडिंग-विंडो अटेंशन); finite verb → **खिसकाना** | खिसकती विंडो (§15) |
| deep network vs. depth | modifier before technical noun → **डीप नेटवर्क**, **डीप CNN**, **डीप मॉडल**; standalone noun *depth* → **गहराई** | गहरे नेटवर्क, गहरे CNN (§15) |
| random vs. stochastic | **रैंडम** (रैंडम कर्नेल, रैंडम वेरिएबल, रैंडम इनिशियलाइज़ेशन, रैंडम क्रॉप, रैंडम सर्च, रैंडम वॉक); **स्टोकेस्टिक** (स्टोकेस्टिक ग्रेडिएंट डिसेंट, स्टोकेस्टिक प्रोसेस) | यादृच्छिक (§15) |
| function | mathematical and code functions alike → **फ़ंक्शन** (लॉस फ़ंक्शन, ऐक्टिवेशन फ़ंक्शन, ऑब्जेक्टिव फ़ंक्शन, वैल्यू फ़ंक्शन, कर्नेल फ़ंक्शन) | फलन (§15) |
| generalization, normalization, regularization, standardization | **जनरलाइज़ेशन**, **नॉर्मलाइज़ेशन**, **रेगुलराइज़ेशन**, **स्टैंडर्डाइज़ेशन** | सामान्यीकरण (ambiguous across all four!) |
| probability, likelihood | **प्रायिकता**; **लाइकलीहुड** (मैक्सिमम लाइकलीहुड, लॉग-लाइकलीहुड); everyday "likely / chance" → संभावना | संभाविता; संभावना for mathematical probability/likelihood |
| dimension, shape, size, rank, order | **डाइमेंशन** ($d$-डाइमेंशनल, 2D, डाइमेंशनलिटी रिडक्शन); tensor shape → **शेप**; size → **आकार** or **साइज़** (कर्नेल का आकार, बैच साइज़); matrix rank → **रैंक**; derivative/tensor order → **कोटि** | आयाम (= amplitude in Hindi physics) |
| bias, weight | **बायस** (बायस-रहित एस्टिमेटर, इंडक्टिव बायस; social bias → पूर्वाग्रह); **वेट** (वेट डिके, वेट शेयरिंग, वेट टाइइंग, अटेंशन वेट) | अभिनति; भार, वज़न (§14) |
| accuracy, precision, recall | **सटीकता**; PPV metric & floating-point precision → **प्रीसिज़न** (मिक्स्ड प्रीसिज़न, हाफ़ प्रीसिज़न); **रीकॉल**; "Recall that" → याद करें कि | परिशुद्धता for fp16/bf16 |
| query, key, value | Attention Q/K/V → **क्वेरी**, **की**, **वैल्यू**; RL value → **वैल्यू** (वैल्यू फ़ंक्शन); plain numeric value in prose → **मान** | कुंजी for attention key; मूल्य |
| return | RL cumulative return → **रिटर्न** (or प्रतिफल with gloss); Python function return → लौटाना / आउटपुट देना | प्रतिफल for a Python function's return |
| translation | spatial shift → **ट्रांसलेशन** (ट्रांसलेशन इक्विवेरिएंस, ट्रांसलेशन इनवेरिएंस); NLP task → **मशीन ट्रांसलेशन** (or मशीन अनुवाद); language translation → अनुवाद | स्थानांतरण |
| local, locality | CNN principle → **लोकैलिटी**, **लोकल रिसेप्टिव फ़ील्ड**; calculus extrema → **स्थानीय न्यूनतम**, **स्थानीय अधिकतम** | स्थानीयता |

### 9.2 Translationese

| Pattern | Write instead | Example |
|---|---|---|
| "using X", "with X", "via X" as का उपयोग करके every time | से | "Using the chain rule, …" ✗ शृंखला नियम का उपयोग करके ✓ शृंखला नियम से |
| "multiply elementwise and sum the products" | Transparent Class-1 Hindi arithmetic | ✓ उसके नीचे आए इनपुट पैच को $\mathbf{K}$ से अवयववार गुणा करते हैं और गुणनफलों को जोड़ते हैं (*fable*, §15) |
| "It is important to note that" word for word | Drop it, or ध्यान दें कि … at most once per page | ✓ बायस रेगुलराइज़ नहीं होता। |
| Inanimate subject + "tells us", "allows us to" | इससे पता चलता है कि, इससे हम … कर पाते हैं | ✓ इससे पता चलता है कि गहराई मदद करती है। |
| "for 10 epochs" as के लिए | तक | ✗ 10 एपॉक के लिए ✓ 10 एपॉक तक |
| "if …" without तो | यदि/अगर … तो … | यदि $k$ सम है, तो कोई केंद्रीय पिक्सेल नहीं होता। |
| Idioms translated literally | Translate the meaning | "under the hood" → भीतर ; "from scratch" → शुरू से ; "out of the box" → बिना किसी बदलाव के ; "sanity check" → सरसरी जाँच ; "rule of thumb" → मोटा नियम |

Logical and mathematical phrases remain fixed: because → क्योंकि; since …, … →
चूँकि …, इसलिए …; therefore → इसलिए (in proofs अतः); thus → इस प्रकार; however →
लेकिन, हालाँकि; if … then → यदि … तो; if and only if → यदि और केवल यदि; at most →
अधिक से अधिक; at least → कम से कम; "let $x$ be …" → मान लें कि $x$ … है; with
respect to → के सापेक्ष; without loss of generality → व्यापकता खोए बिना;
almost surely → लगभग निश्चित रूप से; i.i.d. → स्वतंत्र और समान रूप से वितरित
(i.i.d.); proportional to → के समानुपाती; up to sign → चिह्न को छोड़कर; nonzero →
शून्येतर.

## 10. Sources and cross-model consistency

### 10.1 Reference sources consulted

1. **Native-speaker evaluations on `evals/hi-conv-layer/`**: Round 1 & 2 (2026-11-27, §14) and Round 3 (2026-12-02, §15, comparing Astra, Carbon, Fable and Neon outputs).
2. **Indian university & national Hindi ML/STEM material**:
   - [NPTEL-NOC IIT Madras / IIIT-Delhi: Machine Learning in Hindi (Course 106106247, Prof. Anubha Gupta)](https://nptel.ac.in/courses/106106247) — lectures on ML fundamentals and Linear Algebra matrices review attesting `मैट्रिक्स`, `वेक्टर`, `वेक्टर स्पेस`, `ट्रांसपोज़`, `डिटर्मिनेंट`, `रैंक`, `ट्रेस`, `ऑर्थोगोनल`, `आइगेनवैल्यू`, `आइगेनवेक्टर`, `सिंगुलर वैल्यू डीकंपोज़िशन`, `फ़ंक्शन`, `डेरिवेटिव`, `लीनियर रिग्रेशन`, `रैंडम फ़ॉरेस्ट`, `ओवरफ़िटिंग`, `हाइपरपैरामीटर`, `फ़ाइन-ट्यूनिंग`, `बैकप्रॉपैगेशन`.
   - [C-DAC (MeitY) PG Diploma AI/DL & Linear Algebra Curriculum in Hindi](https://cdac.in/index.aspx?id=DAC&courseid=97) — attesting `कन्वोल्यूशनल न्यूरल नेटवर्क`, `डीप न्यूरल नेटवर्क`, `रिकरेंट न्यूरल नेटवर्क`, `लॉस फ़ंक्शन`, `ऑप्टिमाइज़र`, `वेक्टर`, `स्केलर`, `ऑर्थोगोनल`, `पॉज़िटिव डेफ़िनिट मैट्रिक्स`, `प्रिंसिपल कंपोनेंट एनालिसिस`, `सैडल पॉइंट`.
   - [IIT Kanpur SATHEE Hindi AI & Deep Learning Study Notes](https://sathee.iitk.ac.in/hi/sathee-railway-exams/rrb-exams/rrb-alp/study-materials/notes/04-general-awareness/science-technology/recent-scientific-advancements-ai-and-it-trends/) — attesting `क्रॉस-एंट्रॉपी लॉस`, `ऑब्जेक्ट डिटेक्शन`, `बाउंडिंग बॉक्स`, `स्लाइडिंग विंडो`, `डीप लर्निंग`, `सटीकता`, `F1 स्कोर`.
3. **Cross-locale parity in `d2l-localization`**: Checked loanword vs. native boundaries against `ko`, `zh-Hans`, `ja`, `es`, and `ar`.

### 10.2 Enforcing consistency across models

In `evals/hi-conv-layer/` (generated on 2026-11-26 before this guide or
`hi/decisions.md` existed), Fable naturally produced `(english)` glosses,
`इमेज`, `एज`, and `लेयर`, whereas other models inherited older CSTT glossary
entries (`छवि`, `किनारा`, `क्रॉस-सहसंबंध`, `आव्यूह`). Three mechanisms now align
all models automatically:
- `glossary/terms/hi.jsonl`: all 1,216 entries resolved (`0` unresolved), with core terms promoted to binding `verified_external` / `invariant` status.
- `hi/decisions.md`: seeded `<!-- l10n:lexicon -->` injected into every unit's `=== BRIEF ===` with explicit positive forms and negative traps.
- `hi/style.md` §5.5 & §8: deterministic rules for once-per-page `(english)` glosses, `को`-marking with `सीखना`, and unpadded headings.

## 11. Settings

- `languages.yml`: `code: hi`, `locale: hi`, `name: हिन्दी`, `dir: ltr`, `forum: english`, `check: {nfc: error}` (`decimal: keep`, `thousands: keep` by default).
- `hi/strings.yml`: complete 100% localized Hindi UI string catalog (`0 to translate`, including Beamer/notebook READMEs and all 70 `l10n.landing.country.*` country names) with `fonts.html.google: ["Noto Sans Devanagari:wght@400;500;700"]`, `fonts.emphasis: "bold"` (since Devanagari has no italic), and full `quarto.*` cross-reference and callout overrides (`अध्याय`, `अनुभाग`, `चित्र`, `तालिका`, `समीकरण`, `परिशिष्ट`, `संदर्भ`, `अभ्यास`, `प्रमेय`, `प्रतिज्ञप्ति`, `लेम्मा`, `उपप्रमेय`, `परिभाषा`, `उपपत्ति`).

## 12. Resolved confirmation items

Items left open in the 2026-11-26 draft are now settled via the two native-speaker reviews and IIT/NPTEL usage:
1. **Imperatives (§1, §8):** `-एँ` form everywhere (`करें`, `दिखाएँ`, `मान लें`).
2. **Class boundary (§5.1):** Class 1 covers transparent school arithmetic/geometry (`गुणा`, `गुणनफल`, `अवयववार`, `माध्य`, `प्रायिकता`); Class 2 (university STEM: `मैट्रिक्स`, `वेक्टर`, `स्केलर`, `फ़ंक्शन`, `वेरिएंस`, `रिग्रेशन`, `लाइकलीहुड`, `ऑप्टिमाइज़ेशन`) and Class 3 (ML/CS terms of art) use Devanagari transliteration with strict compound cohesion.
3. **Number words & digits (§6):** Western digits `0–9` and `मिलियन / बिलियन / ट्रिलियन` preserving source numerals.
4. **Nukta (§2):** `ज़` and `फ़` always; `क़`, `ख़`, `ग़` never.
5. **English gloss (§5.5):** Once per page on first body mention for Class 2/3 technical terms and technical Class-1 phrases (`परिमित अंतर (finite difference)`), skipping short universal loans (`डेटा`, `इनपुट`, `आउटपुट`, `कोड`, `इमेज`, `लेयर`).
6. **`image` & `edge` (§9.1):** `इमेज` (feminine) and `एज` (`एज डिटेक्शन`, `एज मैप`); `चित्र` = Figure; `किनारा / सीमा` = geometric border.
7. **`dimension` (§9.1):** `डाइमेंशन` (`डाइमेंशनलिटी रिडक्शन`, `VC डाइमेंशन`; never `आयाम`).
8. **Floating-point precision (§9.1):** `प्रीसिज़न` (`मिक्स्ड प्रीसिज़न`, `हाफ़ / सिंगल / डबल प्रीसिज़न`).

## 13. Glossary sweep summary (`glossary/terms/hi.jsonl`)

All 1,216 entries in `glossary/terms/hi.jsonl` have been audited and aligned with this guide (see `glossary/review/hi-master-glossary.md`):
- **23 previously `unresolved` entries** filled (`इनपुट`, `आउटपुट`, `पैरामीटर`, `विंडो`, `पैच`, `एज`, `एज मैप`, `स्टैक`, `फ़्लैटन`, `फ़्रेमवर्क`, `कोड`, `डेंस लेयर`, `वर्टिकल`, `जुपिटर नोटबुक`, `अवयव`, `बैंडेड मैट्रिक्स`, `बिल्ट-इन`, `डीप लर्निंग`, `मशीन लर्निंग`, `एरे`, `ऑप्टिमाइज़र`, `पोस्ट-ट्रेनिंग`, `स्टैंडर्ड नॉर्मल डिस्ट्रिब्यूशन`).
- **~300 CSTT Sanskritisms and hybrid compounds** converted to cohesive Devanagari transliterations (`मैट्रिक्स`, `वेक्टर`, `स्केलर`, `फ़ंक्शन`, `क्रॉस-कोरिलेशन`, `स्लाइडिंग विंडो`, `रैंडम`, `रिग्रेशन`, `वेरिएंस`, `कोवेरिएंस`, `लाइकलीहुड`, `ऑप्टिमाइज़ेशन`, `कन्वर्जेंस`, `कॉन्वेक्स`, `आइगेनवैल्यू`, `आइगेनवेक्टर`, `डिटर्मिनेंट`, `ट्रेस`, `ट्रांसपोज़`, `ऑर्थोगोनल`, `स्पेस`, `डाइमेंशन`, `ग्रीडी`, `बीम सर्च`, `मैक्स / एवरेज / ग्लोबल पूलिंग`, `वैनिशिंग / एक्सप्लोडिंग ग्रेडिएंट`, `लार्ज लैंग्वेज मॉडल`, `मिक्सचर ऑफ़ एक्सपर्ट्स`, `कंप्यूट-बाउंड`, `मेमोरी-बाउंड`, `मिक्स्ड प्रीसिज़न`), preserving legacy Hindi forms in `alternatives` where helpful for searchability.

## 14. Decisions (first native-speaker review, 2026-11-27)

Recorded as `author-ruling-hi-2026-11-27`:
1. **Terms of art in Devanagari, never Sanskrit coinages** (`ट्रांसलेशन इक्विवेरिएंस`, `ट्रांसलेशन इनवेरिएंस`, `लोकैलिटी`, `रिसेप्टिव फ़ील्ड`; never `स्थानांतरण समचरता` or `ग्रहणशील क्षेत्र`).
2. **`image` → `इमेज`** in prose and all compounds (`इमेज क्लासिफ़िकेशन`, `इमेज पैच`, `इमेज ऑगमेंटेशन`); `चित्र` reserved for numbered book figures; `छवि` retired.
3. **A `proposed` glossary entry never overrides the transliteration rule.**
4. **English gloss once per page** at first body occurrence (§5.5).
5. **Spelling `कन्वोल्यूशन / कन्वोल्यूशनल`**, not `कॉन्वोल्यूशन`.
6. **`weight` → `वेट`** across all network/sum senses and compounds (`वेट डिके`, `वेट शेयरिंग`, `वेट टाइइंग`, `वेट इनिशियलाइज़ेशन`, `अटेंशन वेट`, `इम्पॉर्टेंस वेट`; never `भार` or `वज़न`).

## 15. Decisions (second native-speaker review & IIT/NPTEL check, 2026-12-02)

A second native Hindi speaker evaluated multi-model passages (`Astra`, `Carbon`,
`Fable`, `Neon`) from `evals/hi-conv-layer/`, and all terminology was verified
against NPTEL IIT Madras / IIIT-Delhi Hindi ML & Linear Algebra lectures, C-DAC
curricula, and IIT Kanpur SATHEE notes (`author-ruling-hi-2026-12-02`):

1. **Ban translation–transliteration hybrid compounds (`Cross-Correlation` → `क्रॉस-कोरिलेशन`):** Half-transliterated, half-translated compounds like `क्रॉस-सहसंबंध` feel unnatural; transliterate technical compounds cohesively (`क्रॉस-कोरिलेशन`, `ऑटोकोरिलेशन`, `कोरिलेशन`).
2. **Computer-vision `edge` → `एज` (`एज डिटेक्शन`, `एज डिटेक्टर`, `एज मैप`):** Fable's `एज (edge)` and `एज मैप` read naturally; reserve `किनारा / सीमा` for geometric borders.
3. **University STEM terms (`आव्यूह` → `मैट्रिक्स`, `सदिश` → `वेक्टर`, `अदिश` → `स्केलर`, `फलन` → `फ़ंक्शन`):** CSTT Sanskritisms like `आव्यूह` are unfamiliar to technical Hindi readers; adopt IIT/NPTEL Devanagari transliterations across linear algebra, calculus, probability/statistics and optimization.
4. **`sliding window` → `स्लाइडिंग विंडो`:** Replace hybrid `खिसकती विंडो` with `स्लाइडिंग विंडो` (attested in IIT Kanpur SATHEE); keep `खिसकाना` for finite verb clauses.
5. **Keep transparent school arithmetic in Hindi:** Idiomatic operational prose such as `अवयववार गुणा करते हैं और गुणनफलों को जोड़ते हैं` ("multiply elementwise and sum the products") is clear and stays in Class 1.
6. **Concise heading fidelity (`The Layer` → `लेयर`):** Do not pad concise headings (`✗ लेयर की बनावट`, `✗ गणना की विधि` → `✓ लेयर`, `✓ संक्रिया`).
7. **`Learning a Kernel` → `कर्नेल को सीखना` (`को` with `सीखना`):** Bare `कर्नेल सीखना` sounds like studying a subject; mark concrete mathematical/model objects of `सीखना` with `को` (`कर्नेल को सीखना`, `वेट्स को सीखना`).
8. **`deep network` → `डीप नेटवर्क`:** Replace hybrid `गहरे नेटवर्क` / `गहरे CNN` with `डीप नेटवर्क` / `डीप CNN` / `डीप मॉडल`; keep `गहराई` for the standalone noun *depth*.
9. **`random` → `रैंडम`:** Replace `यादृच्छिक` with `रैंडम` (`रैंडम कर्नेल`, `रैंडम वेरिएबल`, `रैंडम इनिशियलाइज़ेशन`, `रैंडम सर्च`, `रैंडम क्रॉप`, `रैंडम वॉक`).

## 16. Post-translation 9-gate Carbon editorial QA specification

Every file in `hi/book/` must satisfy all nine automated and editorial gates (`0` errors on `l10n check hi --complete` and `0` `_qa_lint_hi` violations):

1. **Protected-token & structural parity:** Every `$...$`, `$$...$$`, `` `code` ``, `:numref:`, `:eqref:`, `:exref:`, `:cite:`, `:citet:`, `:label:`, `:exlabel:`, `[code]`, `[extended]`, `●`, and Markdown link target matches the English source 1-to-1.
2. **Unicode NFC & clean Devanagari orthography (§2):** Strict Unicode NFC everywhere (`check: {nfc: error}`); zero invisible characters (`ZWJ`, `ZWNJ`, `NBSP`, `SHY`, `BOM`); mandatory `ज़` and `फ़` nuktas in English and Perso-Arabic loans (`फ़ंक्शन`, `फ़ीचर`, `ऑप्टिमाइज़र`, `ज़रूरी`, `सिर्फ़`, `तेज़`) and zero `क़`, `ख़`, `ग़` or precomposed `U+0958–U+095F`; anusvara `ं` before stops in loans (`टेंसर`, `एंबेडिंग`, `सैंपलिंग`, `रैंडम`) with half-nasal preserved in `कन्वोल्यूशन`, `कॉन्वेक्स`, `एन्कोडर`, `इन्फ़रेंस`; `ए` endings (`गए`, `लिए`, `चाहिए`, `नई`, `नए`).
3. **Numbers, units & cross-references (§4, §6):** Western digits `0–9` everywhere (zero Devanagari `०–९`), English decimal `.` and thousands `,` unchanged (`10,000`, `100,000`), `मिलियन / बिलियन / ट्रिलियन` (never `लाख / करोड़`), zero doubled prefixes before `:numref:` / `:eqref:` (`✗ चित्र :numref:\`fig_x\``), and a space separating every MyST role from Devanagari letters.
4. **IIT/NPTEL terminology & Compound Cohesion (§5.1, §9.1):** Zero banned CSTT Sanskritisms (`आव्यूह`, `सदिश`, `अदिश`, `फलन`, `सारणिक`, `अभिलक्षणिक मान`, `इष्टतमीकरण`, `संभाविता`, `प्रतिगमन`, `समष्टि`, `यादृच्छिक`, `छवि`, `आयाम` for dimension) and zero translation–transliteration hybrids (`क्रॉस-सहसंबंध`, `खिसकती विंडो`, `गहरे नेटवर्क`, `बड़ा भाषा मॉडल`, `मास्क्ड भाषा मॉडल`), plus Hindi plural inflection without English `-s` (`✗ लेयर्स`, `✗ पैरामीटर्स`, `✗ टोकन्स` → `✓ लेयरें / लेयरों`, `✓ पैरामीटर / पैरामीटरों`, `✓ टोकन / टोकनों`).
5. **Natural academic register & `-एँ` imperative (§1, §9.2):** Collaborative `हम` and polite `आप` in body prose; uniform `-एँ` imperatives (`करें`, `दिखाएँ`, `मान लें` — never `कीजिए`, `तुम`, `करो`); everyday connectives (`और`, `लेकिन`, `इसलिए`, `यानी`, `से` — never officialese `किंतु`, `परंतु`, `एवं`, `अर्थात्`, `अतएव`, `के द्वारा`, `उपरोक्त`, `तत्पश्चात्`).
6. **Telegraphic slide & caption register (§8):** Zero first- or second-person pronouns/hortatives (`हम`, `हमने`, `हमारा`, `हमारे`, `हमें`, `आप`, `आपका`, `आपके`, `आपको`, `आइए`) inside `slide_title`, `kicker`, `slide_text`, or `caption`; recast conversational slide/caption clauses into concise impersonal noun phrases or `-एँ` imperatives.
7. **English gloss discipline (§5.5):** At most one `(english term)` gloss per technical concept per `.md` file in body prose (`paragraph`, `list_item`, `note`, `tab_note`), placed outside `*...*` / `**...**` with lowercase common nouns (preserving uppercase only on proper eponyms and acronyms), and **zero** added `(english)` glosses in `heading`, `slide_title`, `kicker`, `slide_text`, `caption`, `table_row`, or `exercise`.
8. **Danda & bold mathematical environments (§3, §7):** Body sentences end with danda `।` (`U+0964`, never ASCII `.` after Devanagari); zero dandas in headings, slide titles, or kickers; canonical bold headers `**प्रमेय …।**`, `**प्रतिज्ञप्ति …।**`, `**लेम्मा …।**`, `**उपप्रमेय …।**`, `**परिभाषा …।**`, and `**उपपत्ति।**` (with `।` or `:` inside `**...**`).
9. **Cross-chapter heading, kicker & slide-title uniformity (§8):** Recurring structural headings (`सारांश`, `अभ्यास`, `आगे का अध्ययन`, `संसाधन और आगे का अध्ययन`, `कार्यान्वयन`, `शुरू से कार्यान्वयन`, `संक्षिप्त कार्यान्वयन`, `प्रशिक्षण`, `लेयर`, `हल किया गया उदाहरण`, `प्रशिक्षण मेमोरी`, `संचयी त्रुटि`), slide kickers (`समझ की जाँच`, `अवधारणा जाँच`, `मुख्य बिंदु`, `अनुभवजन्य सत्यापन`, `अध्ययन मार्गदर्शिका`, `शुरू से कार्यान्वयन`, `सरसरी जाँच`), and slide titles (`सारांश और मुख्य बिंदु`, `अवधारणा जाँच: …`, `… (जारी)`, `… (उत्तर)`) use one canonical phrasing book-wide.
