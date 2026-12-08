# Style guide: Ukrainian (uk)

Normative style and language guide for the Ukrainian edition of *Dive into Deep Learning* («Занурення в глибоке навчання»). Use contemporary standard academic Ukrainian (*сучасна українська літературна мова* under *Український правопис 2019*) aimed at readers who know some programming and are learning the mathematics and engineering of deep learning.

## 1. Scope, authority order and locale settings

- **Authority precedence**: Resolve terminology and stylistic questions in the following order:
  1. `uk/decisions.md` — the folded project lexicon of context-specific senses and verified terminology decisions (see `TRANSLATING.md` §7; record new or newly disambiguated term choices in `DECISIONS` with their sense so subsequent chapters reuse them).
  2. `uk/style.md` — this style and language guide.
  3. `glossary/terms/uk.jsonl` — the 1,216-concept glossary (`verified_external` and `invariant` entries are binding; `proposed` entries provide defaults unless `uk/decisions.md` or this guide specifies a sharper context-dependent rendering).
- **Locale configuration** (`languages.yml`, pinned to `en-2026.12.02` across `235` in-scope files / `35,936` translatable blocks): `code: uk`, `dir: ltr`, `check: {decimal: comma, thousands: space, nfc: error}`, `typography: {nbsp: true}`, `pdf.lang: "uk"`.
- **Encoding hygiene**: Save all Ukrainian files in Unicode Normalization Form C (`nfc: error`). Never mix visually similar Latin and Cyrillic letters inside the same word token (no Latin `a`, `c`, `e`, `i`, `o`, `p`, `x`, `y` inside Cyrillic words or vice versa).

## 2. Orthography (*Український правопис 2019*) and eponyms

- **2019 Ukrainian Orthography**:
  - Write *проєкт*, *проєкція*, *проєктувати*, *траєкторія* (never pre-2019 *проект*).
  - Render foreign `h` as `г` (*Український правопис 2019* §122) consistently across mathematical and ML eponyms: *Гессе* / *гессіан*, *Гефдінг* (*нерівність Гефдінга*), *Гойн* (*метод Гойна*), *Гаффман* (*кодування Гаффмана*), *Губер* (*функція втрат Губера*), *Гільберт* (*простір Гільберта*), *Гопфілд* (*мережа Гопфілда*), *Гаусголдер* (*відбиття Гаусголдера*, never Russian-mediated *Хаусхолдера*). Follow §122 Notes for exceptions: mute Romance `h` is omitted (*Адамар* — *добуток Адамара*), and established Pinyin `he` retains `х` (*ініціалізація Хе*).
  - Retain established academic `г` in general scientific loanwords and classical eponyms (*градієнт*, *гіперпараметр*, *регуляризація*, *сигмоїда*, *алгоритм*, *Гаусс*).
  - Preserve standard academic spellings of eponyms and Greek/Latin terms: *Гаусс* / *гауссівський* (with double *сс*, never *Гауса*), *Баєс* / *баєсівський* (never *Байєс*), *Лінделеф* (*теорема Пікара — Лінделефа* per [матеріал КПІ](https://ela.kpi.ua/server/api/core/bitstreams/1f67ba21-f683-437d-9e3d-f5e2e1729132/content), never *Ліндельофа*), *Фур’є*, *Ксав’є*, *гомоскедастичний* / *гетероскедастичний*.
- **Multi-person eponyms vs. single-referent compounds**:
  - Join **multi-person eponyms** with a **spaced em dash** (` — `) per *Український правопис 2019* §161.3: «дивергенція Кульбака — Лейблера», «нерівність Коші — Шварца», «рівняння Фоккера — Планка», «метод Гаусса — Жордана», «теорема Пікара — Лінделефа», «ядрова регресія Надараї — Вотсона», «умови Роббінса — Монро», «графік Роббінса — Монро», «межа Лая — Роббінса» (never join two surnames with a closed en dash `–` or a hyphen `-`).
  - Use a **hyphen** (`-`) in single-place toponyms and single-concept compound nouns: «метод Монте-Карло», «кодувальник-декодувальник», «GPU-пам’ять» (prefer «пам’ять GPU» where genitive word order reads more naturally). Two-component coordinate pairs such as «пара стан–дія» (*state–action pair*) retain a closed en dash as recorded in `uk/decisions.md`.
- **Lowercase eponymous adjectives**:
  - Write adjectives derived from personal names with `-івський` / `-ївський` / `-ський` and possessive-origin adjectives inside fixed scientific terms (`-ів` / `-їв` / `-ин`) in **lower case**: «марковський процес», «марковська властивість», «гауссівський шум», «баєсівський висновок», «евклідова норма», «евклідів простір», «ліпшицева функція», «булева маска», «декартів добуток». Capitalize proper nouns («ланцюг Маркова», «теорема Баєса», «розподіл Гаусса», «нерівність Ліпшиця») and sentence-initial words.
  - Keep original Latin author spellings in bibliographies and credit lines so readers can locate the source.

## 3. Register, voice and anti-calque syntax

- Introduce a worked example with «Розглянемо приклад». Walk through a derivation in the first person plural: “Let us multiply both sides by $x$” → «Помножимо обидві частини рівняння на $x$». The verb ending already identifies the speaker; omit redundant «ми» unless contrast requires it. Use «Розглянемо матрицю» when the authors guide a calculation and «Обчисліть визначник» when the reader performs it ([Тарасенкова та ін., Математика](https://fizmat.sspu.edu.ua/images/Uchebniki/Mathem/6klass/ukr_tarasenkova-im-bogatyrova-osvita-2014-rik_7ea85.pdf)).
- Give exercises in the plural imperative: “Try doubling the batch size. What changes?” → «Спробуйте подвоїти розмір пакета. Що зміниться?» Write «ви» and «ваш» in lower case when addressing readers.
- Name the actor when agency matters: “The optimizer updates the weights” → «Оптимізатор оновлює ваги». When the result matters, use Ukrainian’s concise impersonal `-но` / `-то` form with a direct object in the accusative: “The results are shown in the table” → «Результати наведено в таблиці».
- Prefer a finite verb or infinitive clause to a chain of verbal nouns: “To perform a comparison of the models” → «Щоб порівняти моделі».
- Let Ukrainian govern case, preposition choice and euphony. Write «згідно з означенням» (never *згідно означення*), «відповідно до формули», «залежно від розміру», «пропорційно до кроку», «набуває значення». Alternate *у / в*, *і / й*, and *з / із / зі* naturally for euphony («у цьому розділі», «в іншому випадку», «параметри й ознаки», «зі зростанням глибини»).
- **Avoid calques and non-normative participle constructions**:

| Avoid (calque / non-idiomatic) | Prefer in academic Ukrainian |
|---|---|
| *даний вхід*, *дана модель* (“given / this”) | «заданий вхід», «цей вхід», «розглянута модель» (keep plural noun «дані» for *data*) |
| active participles in *-учий / -ючий / -ачий / -ячий* (*зростаючий обсяг*, *існуючий метод*, *відповідаючий вектор*) | «дедалі більший / зростальний обсяг» або підрядне «обсяг, що зростає»; «наявний / відомий метод»; «відповідний вектор» (adverbial participles in *-учи / -ючи / -ши* are fine when they share the clause’s grammatical subject; lexicalized adjectives such as «значущий», «керівний», «чинний» remain standard) |
| *наступна формула* (pointing immediately below) | «така формула», «наведена нижче формула» (reserve «наступний розділ / крок» for sequence order) |
| *в якості входу / оцінки* | «як вхід», «як оцінку» |
| *так як градієнт зникає* | «оскільки градієнт зникає», «бо градієнт зникає» |
| *значення співпадають*, *співпадіння* | «значення збігаються», «збіг» |
| *вірна відповідь*, *нерівність вірна* | «правильна відповідь», «істинне твердження», «нерівність справедлива / виконується» |
| *по замовчуванню* | «за замовчуванням» або «типово» |
| *при навчанні*, *при $x > 0$*, *при допомозі* | «під час навчання», «за умови $x > 0$ / якщо $x > 0$», «за допомогою» (also avoid repeating filler «при цьому» across consecutive sentences; vary with «водночас», «натомість», «зокрема») |
| *по осі*, *інтегрувати по $x$*, *по формулі* | «уздовж осі / за віссю», «інтегрувати за $x$», «за формулою» |
| *приймати значення*, *приймати участь* | «набувати значення», «брати участь» |

## 4. Punctuation, typography and protected spans

- Use angular guillemets «…» for quotations and German-style „…“ for a quotation nested inside «…». Use the typographic apostrophe (`’`, `U+2019`) inside Ukrainian words («пам’ять», «об’єкт», «зв’язок», «від’ємний», «розв’язок», «Фур’є», «Ксав’є»); never use ASCII `'` inside Ukrainian words, and never replace ASCII `'` inside code spans, math or RST/Quarto roles. Code literals and YAML/HTML attributes retain their original quotation marks.
- **Dash hierarchy**:
  - **Spaced em dash** (` — `): sentence-level copula or parenthetical dash («Епоха — це один повний прохід навчальною вибіркою») and multi-person eponyms (§2).
  - **Closed en dash** (`–`): numeric, index or symbol ranges («3–5 епох», «рядки 10–15»).
  - **Spaced en dash** (` – `): range between multi-word cross-reference labels (`` :numref:`chap_preliminaries` – :numref:`chap_rnn` ``).
  - **Hyphen** (`-`): lexical compounds («кодувальник-декодувальник», «онлайн-додаток», «міні-гра» vs. closed prefix «мініпакет», «псевдомітка», «гіперпараметр», «підпростір» per *Український правопис 2019*).
- Separate Ukrainian prose from Latin identifiers and inline math with ordinary word spaces. Place Ukrainian punctuation outside protected spans, as in «Якщо $x > 0$, градієнт додатний». Preserve the contents of `$...$`, `$$...$$`, inline code, code blocks, citation keys (`:cite:`), link targets and cross-reference roles byte for byte. Recast surrounding prose with a class noun so Ukrainian case endings stay off protected tokens: «у тензорі `X`», «метод `backward`», «параметр `batch_size`».

## 5. Numbers, numeral agreement and units

- **Decimal separator**: Use a decimal comma in running prose, captions, slides and prose table cells: «0,05», «92,5 %», «1,5». In a combined code-and-prose sentence, “Set `lr=0.05` to use a learning rate of 0.05” becomes «Задайте `lr=0.05`, щоб установити швидкість навчання 0,05». Preserve decimal points in protected math (`$0.05$`), version numbers (`Python 3.12`) and code.
- **Thousands grouping (4-digit vs. 5+-digit integers)**:
  - Following ДСТУ ISO 80000-1:2016 (SI/BIPM §5.4.4), write **4-digit integers and calendar years without thousands spaces** in running prose: «1000 класів», «1024 канали», «2048 токенів», «4096 нейронів», «у 2024 році» (space a 4-digit integer only inside a numeric table column where vertical alignment with 5+-digit numbers requires it).
  - Group **integers of 5 or more digits** in triads from the right using ordinary spaces in Markdown source: «10 000 прикладів», «44 100 відліків за секунду», «60 000 зображень». Never retain English thousands commas (`10,000`, `1,024`) in Ukrainian text.
  - Use ordinary spaces in source; the build inserts nonbreaking spaces in grouped numbers and before supported unit symbols (`typography: {nbsp: true}`).
- **Short-scale large numbers and case government**:
  - Use Ukrainian short-scale nouns matching English magnitudes: $10^6$ — «мільйон» («млн»), $10^9$ — «мільярд» («млрд», never *більйон*), $10^{12}$ — «трильйон» («трлн»).
  - **Numeral–noun agreement**: compound integers ending in `1` (except `11`) take nominative singular («21 шар»); `2`, `3`, `4` (except `12–14`) take nominative plural («два шари», «24 параметри»); `5` and above (and `11–19`) take genitive plural («п’ять шарів», «128 каналів»). **Decimal fractions govern the genitive singular** of the counted noun or scale noun: «0,5 секунди», «1,5 мільйона параметрів», «2,4 мільярда токенів» (never *1,5 мільйонів*).
- **Percentages and units**: Separate numbers from `%` and unit symbols with a space in prose («92,5 %», «24 GiB», «16 GB»). Keep the source unit symbol and its capitalization (`GiB`, `MiB`, `GB`, `kHz`, `ms`, `FLOPs`). Leave CSS/Quarto attributes (`width=100%`) and URL percent-escapes untouched.

## 6. English glosses, acronyms and proper names

- **First-mention English gloss (`[ruled 2026-12-01]`)**: At the first substantive use of a key technical term in a section’s body prose, give the Ukrainian term followed by the bare searchable English singular/canonical form in parentheses with **no «англ.» label** — for example, «зворотне поширення похибки (backpropagation)» (never «(англ. backpropagation)»). Use the Ukrainian form alone thereafter.
- **Where glosses are forbidden**: Never add parenthetical English glosses in headings, figure/table captions, slide titles, slide bullets, exercises or table cells. When a term first appears in a heading, place the parenthetical gloss at its first mention in the body prose below. Where a term already stands inside parentheses, separate the English gloss with a semicolon or comma rather than nesting parentheses.
- **Acronyms and proper names**: Introduce a recurring acronym once in body prose, e.g. «стохастичний градієнтний спуск (stochastic gradient descent, SGD)». Keep Latin acronyms (`SGD`, `CNN`, `RNN`, `LSTM`, `GRU`, `MLP`, `GAN`, `VAE`, `ELBO`, `BERT`, `GPT`, `ViT`, `LoRA`, `MDP`, `PPO`, `GPU`, `CPU`, `API`) invariant in Latin script **without hyphenated Cyrillic case endings** — let a Ukrainian class noun or preposition carry the grammar («на GPU», «за допомогою CNN», «у мережі LSTM», never *`GPU-ів`* or *`CNN-ами`*). Preserve the exact spelling and capitalization of `ResNet`, `ImageNet`, `Fashion-MNIST`, `PyTorch`, `MXNet`, `JAX`, `TensorFlow` and API identifiers.

## 7. Block kinds, mathematical environments, headings, captions and slides

### Block-kind matrix

| Block kind | Register and grammatical form | English glosses | Final punctuation |
|---|---|---|---|
| Body `prose` | Academic exposition; 1st-person plural («Розглянемо…», «Помножимо…») or impersonal `-но/-то` («Наведено…») | Allowed once on 1st substantive mention (`(term)`) | Standard sentence period |
| `heading` | Sentence case noun phrase («Навчання моделі», «Підсумки», «Вправи», «Додаткова література») | Never | No final period |
| `caption` | Noun phrase followed by explanatory sentences describing what the reader sees («Залежність втрат від кількості епох») | Never | Match source period convention; renderer supplies «Рисунок X.Y.Z» / «Таблиця X.Y.Z» |
| `slide_title` & `.kicker` | Compact noun phrase; use fixed table below for recurring titles/kickers | Never | No final period |
| `slide_text` | Concise parallel infinitives («Завантажити дані», «Навчити модель», «Оцінити точність») or telegraphic clauses; avoid conversational *ми/ви*; preserve every qualification, quantity and negation | Never (keep canonical Latin acronyms like `SGD`, `ELBO`) | Omit on fragments; keep on full multi-sentence bullets |
| `exercise` | Plural imperative («Спробуйте…», «Обчисліть…», «Покажіть, що…»); lowercase «ви» / «ваш» | Never unless quoting source notation | Standard sentence punctuation |
| `note` / `tab_note` | Direct instructional prose matching framework tabs | Avoid unless introducing a framework-specific concept | Standard sentence period |
| `table_row` | Concise parallel phrases; decimal comma in prose values; preserve math/code cells | Never | No trailing period in cells |

### Mathematical environments

Use consistent bold Ukrainian headers with a trailing period when translating theorem-like blocks and proofs:

- *Theorem* → **Теорема.**
- *Lemma* → **Лема.**
- *Proposition* → **Твердження.** (keep the trailing period consistently)
- *Corollary* → **Наслідок.**
- *Definition* → **Означення.** (always «Означення» for a formal mathematical definition, never «Визначення»)
- *Assumption* → **Припущення.**
- *Proof* → **Доведення.**
- *Example* → **Приклад.**
- *Remark* → **Зауваження.**

### Recurring headings, slide titles and kickers

- When presenting two implementations of the same component, use «реалізація з нуля» (*implementation from scratch*) and «стисла реалізація» (*concise implementation*) consistently in prose and headings. The second uses the framework’s high-level API.
- Use «Відповіді» as the standalone heading for self-check answers. When a self-check slide repeats the question slide’s title with “(answers)”, repeat the translated title and append «(відповіді)». When a slide continues the previous slide under the same title, repeat the translated title and append «(продовження)».
- Use the fixed Ukrainian forms below for recurring slide titles and `.kicker` labels:

| English slide title or kicker | Ukrainian rendering |
|---|---|
| *Concept Check — …* (slide title) / *Concept Check* (kicker) | «Самоперевірка — …» / «Самоперевірка» |
| *Summary — …* (slide title) / *Summary* (kicker) | «Підсумки — …» / «Підсумки» |
| *Summary & Key Takeaways* (slide title) | «Підсумки й основні висновки» |
| *Check Your Understanding* / *Check* (kicker) | «Перевірте своє розуміння» |
| *Key Takeaways* / *Section Takeaways* (kicker) | «Основні висновки» / «Основні висновки підрозділу» |
| *Section Summary* / *Section Synthesis* (kicker) | «Підсумки підрозділу» |
| *Motivation* / *Motivation & Mental Model* (kicker) | «Мотивація» / «Мотивація й інтуїція» |
| *Motivation & Core Problem* / *Motivation & Core Question* (kicker) | «Мотивація й постановка задачі» / «Мотивація й основне запитання» |
| *The Central Problem* / *Core Theorem* (kicker) | «Основна проблема» / «Основна теорема» |
| *Concrete Intuition* / *Practical Pitfalls* / *Review & Practice* (kicker) | «Наочний приклад» / «Практичні застереження» / «Повторення й практика» |
| *Code Verification* / *Numerical Verification* / *Empirical Verification* (kicker) | «Перевірка кодом» / «Чисельна перевірка» / «Емпірична перевірка» |
| *Numerical Experiment* / *Numerical Comparison* / *Empirical Comparison* (kicker) | «Чисельний експеримент» / «Чисельне порівняння» / «Емпіричне порівняння» |
| *Experimental Setup* / *Experimental Benchmark* (kicker) | «Умови експерименту» / «Контрольний тест» |
| *Language Modeling Benchmark* / *Warmup Dynamics* (kicker) | «Контрольний тест мовного моделювання» / «Динаміка початкового нарощування» |

## 8. Book structure, cross-references and interface labels

- Refer to this book as «книжка» (*книжки*, *книжці*) consistently across both chapter prose and `uk/strings.yml` (`notfound.text`, `deck.*`, `slides_index.*`, `pdf.blurb`, `notebooks.readme`, `l10n.landing.*`). Distinguish «частина» (*part*), «розділ» (*chapter*) and «підрозділ» (*section*) where the text refers to the book’s hierarchy.
- Reuse localized part and chapter titles in headings, navigation and links. In a sentence, inflect the category word and keep the quoted title in the nominative, as in *у частині «Поглиблені теми»*.
- Numbered cross-references (`:numref:`) and equation references (`:eqref:`) render with capitalized nominative labels from `uk/strings.yml` («Розділ 2», «Підрозділ 3.4», «Рисунок 6.1.1», «Таблиця 13.2.1», «Додаток 22.1», «Рівняння (6.1.3)»). Never place a bare inflected duplicate noun immediately before `:numref:` or `:eqref:` (avoid *у підрозділі* `` :numref:`sec_x` ``, *на рисунку* `` :numref:`fig_x` ``, or *рівняння* `` :eqref:`eq_x` ``, which render «у підрозділі Підрозділ …» or «рівняння Рівняння …»). Instead:
  - Use the reference directly as a nominative subject or inanimate accusative object where Ukrainian case matches the rendered label (`` :numref:`fig_x` показує … ``, `` :eqref:`eq_x` визначає … ``, `` див. :numref:`sec_x` ``, `` реалізує :eqref:`eq_x` ``).
  - Or place it in parentheses after a descriptive noun phrase that carries the needed case, as in *у розділі про встановлення* (`` :numref:`chap_installation` ``), *модель витрат* (`` :numref:`subsec_mg-accounting` ``), *система лінійних рівнянь* (`` :eqref:`eq_wd-ridge-normal` ``), or after a distinct noun such as *за формулою* `` :eqref:`eq_x` `` / *у співвідношенні* (`` :eqref:`eq_x` ``).
  - Inside list items and exercises, never wrap a continuation line so that `:numref:`, `:eqref:`, `(:numref:…)` or `(:eqref:…)` stands at the start of the line before `.` or `)`: Pandoc parses `@sec-x.` or `(@sec-x)` there as a new list block and splits the item (`tools/lint_source.py`).
- In shell verification examples, describe what the reader sees in the terminal. Distinguish a value returned by a function from the output printed by a command.
- In interface instructions, match the localized labels in `uk/strings.yml` for the book’s own chrome and keep external English UI command labels such as **Restart Kernel and Run All Cells** and **Save & Run All** in their displayed language.

## 9. Canonical terminology and sense disambiguation

### Academic sources and attested baseline rulings

Terminology is verified against contemporary Ukrainian university textbooks, monographs and national standards:
- [Лавренюк (2024), КНУ ім. Тараса Шевченка](https://mechmat.knu.ua/wp-content/uploads/2024/05/alhorytmy-mashynnoho-navchannia.-hlyboki-nejromerezhi-v-zadachakh-mekhaniky-sutsilnykh-seredovyshch.pdf)
- [Єрмоленко та ін. (2024), КНУ](http://atom.knu.ua/books/AI_in_HEP.pdf)
- [Федорін (2022), КПІ ім. Ігоря Сікорського](https://ela.kpi.ua/bitstream/123456789/50934/1/MethodsCompIntell.pdf) and [практикум КПІ (2022)](https://ela.kpi.ua/bitstream/123456789/50933/1/MethodsCompIntellPract.pdf)
- [Наконечний і Зінько (2022), КНУ ФКНК](https://satr.csc.knu.ua/NakjnechnyZinko-2022.pdf)
- [Венгерський і Гутік (2022), ЛНУ ім. Івана Франка](https://new.mmf.lnu.edu.ua/wp-content/uploads/2017/11/Comp_Geom.pdf)
- [Покровський, Савчук та ін. (2021), КПІ](https://ela.kpi.ua/bitstream/123456789/41905/1/TPMS_Pokrovskyi_Savchuk.pdf)
- Bias & intercept usage: [Прикладна статистика (ЗНУ)](https://files.znu.edu.ua/files/Bibliobooks/Inshi59/0043311.pdf) · [Dense-layer lecture (ЖДТУ)](https://learn.ztu.edu.ua/pluginfile.php/443992/mod_resource/content/1/%D0%9B%D0%95%D0%9A%D0%A6%D0%86%D0%AF_15_%D0%A1%D0%A8%D0%86_%D0%A8%D0%90%D0%A0_DENSE.pdf) · [Держстат, З028](https://data.rada.gov.ua/rada/file/f504242n15.pdf)
- Batch & minibatch usage: [Google ML Crash Course](https://developers.google.com/machine-learning/crash-course/linear-regression/hyperparameters?hl=uk) · [KPI, Adam algorithm](https://ela.kpi.ua/bitstream/123456789/54499/1/Honcharuk_magistr.pdf) · [Kharkiv implementation](https://openarchive.nure.ua/server/api/core/bitstreams/168bde50-f03d-4ea8-b5ab-f4833a9ead76/content)

### Core unified domain terms

- **Foundational terms**: *машинне навчання* (`machine learning`), *глибоке навчання* (`deep learning`; *глибинне навчання* is a secondary academic synonym in `uk.jsonl`), *оптимізатор* (`optimizer`), *швидкість навчання* (`learning rate`), *масив* (`array`), *елемент* (`entry` / `element` of a matrix, vector or tensor; *компонента* acceptable for vector coordinates), *стрічкова матриця* (`banded matrix`), *вбудований* (`built-in`), *розгортати* / *розгортання* (`flatten`), *карта країв* (`edge map`), *стандартний нормальний розподіл* (`standard normal distribution`).
- **Unified book-and-glossary forms**:
  - `computational graph` → **граф обчислень** (*обчислювальний граф* is recorded only as a secondary glossary synonym; use *граф обчислень* throughout the book).
  - `evidence lower bound (ELBO)` → **варіаційна нижня межа** (expand on first mention as *варіаційна нижня межа для логарифма маргінальної правдоподібності (ELBO)*).
  - `noise schedule` → **графік зашумлення** (distinct from *розклад шуму* for *noise decomposition*); `Gaussian path` → **гауссівська траєкторія розподілів** (feminine noun — keep feminine agreement on all modifiers and pronouns: *на довільній гауссівській траєкторії*, *уздовж однієї умовної траєкторії*, *на тій самій траєкторії*).
  - `probability simplex` → **симплекс імовірностей**; `effective sample size` → **ефективний обсяг вибірки**.
  - `selective state space model` → **селективна модель простору станів**; `autoregressive generation` → **авторегресійне генерування**.
  - `one-hot encoding` → **кодування одиничними векторами стандартного базису** (singular *одиничний вектор стандартного базису* for a single one-hot vector).
  - `weight tying` → **спільні ваги** (*зв’язування ваг* when naming the operation); `eager execution` → **режим негайного виконання**.
  - `Fréchet Inception Distance` → **відстань Фреше за ознаками Inception**.

### Sense-disambiguation pitfalls

Choose the Ukrainian term strictly by the mathematical operation or quantity described in context:

| English term and context | Canonical Ukrainian rendering |
|---|---|
| `bias` (affine/neural layer) / `intercept` (linear regression) / `bias` (estimator) / `inductive bias` | «параметр зміщення (bias)» → «зміщення» / «вільний член» / «зміщення оцінки» / «індуктивне упередження» |
| `loss` / `cost` / `objective` / `empirical risk` / `error rate` | «функція втрат, втрати» / «функція витрат» / «цільова функція» / «емпіричний ризик» / «частка помилкових передбачень» |
| `accuracy` (classification) vs. `precision` (classification / float / Gaussian) vs. `recall` (classification / memory) | classification `accuracy`: «частка правильних відповідей» (general closeness: «точність передбачень»); positive predictive `precision`: «точність позитивних передбачень» (floating-point: «числова точність»; inverse covariance: «матриця точності / обернена матриця коваріацій»); `recall`: «повнота» (associative memory retrieval: «відновлення») |
| `definition` (formal math statement) vs. `definition` (code / determining a quantity) | «означення» (**Означення.**) vs. «визначення функції / визначення розміру» |
| `convolution kernel` vs. `kernel function` (RKHS / nonparametric) | «ядро згортки розміру $3 \times 3$» vs. «ядрова функція», «ядрова регресія Надараї — Вотсона» |
| `batch` / `minibatch` | «пакет» / «мініпакет» in teaching prose («Розмір пакета задає параметр `batch_size`»; avoid jargon *батч* in book prose) |
| `training set` / `one example` / `sampling` | «навчальна вибірка» (або «навчальний набір даних») / «навчальний приклад» / «вибірка, випадкове відбирання прикладів» |
| `likelihood` vs. `probability` vs. `logit` | «правдоподібність» («максимізуємо логарифмічну правдоподібність») vs. «імовірність / ймовірність події» vs. «логіт» |
| `classification score` vs. `class probability` | «оцінка для класу»; use «імовірність класу» only when normalized or given a probabilistic model |
| `gradient` vs. `partial derivative` vs. `Jacobian` / `Hessian` | «градієнт функції» vs. «частинна похідна за однією координатою» vs. «матриця Якобі (якобіан)» / «матриця Гессе (гессіан)» |
| `return` (reinforcement learning) vs. `return` (function output) | «накопичена винагорода» («дисконтована накопичена винагорода» when discounted) vs. «функція повертає тензор» |
| `policy` / `value function` / `action-value function` (RL) | «стратегія» / «функція цінності» / «функція цінності дії» |
| `dropout` | «випадкове вимкнення нейронів» (never transliterated *дропаут*) |
| `pooling` (`max pooling` / `average pooling`) | «агрегування» («максимальне агрегування», «усереднювальне агрегування»; distinguish from summation «підсумовування») |
| `padding` and `stride` vs. optimizer `step size` vs. sequence `time step` | «доповнення» and «крок згортки / крок агрегування» vs. «довжина кроку / швидкість навчання» vs. «крок за часом» |
| `bidirectional` (architecture / attention vs. left-and-right text context) | «двонапрямний» («двонапрямна мережа», «двонапрямна увага», «двонапрямний кодувальник» — avoid mixing *двоспрямований*) vs. «двобічний контекст» |
| `embedding` (learned vector representation vs. topological manifold embedding) | «векторне подання» (`word embedding` → «векторне подання слова») vs. «вкладення» (geometry / topology) |
| `query` / `key` / `value` (attention) vs. `prompt` (LLM input) | «запит» / «ключ» / «значення» vs. «запит до моделі» (or «підказка» where contrasted directly with attention *queries* in the same passage) |
| `token` / `tokenization` / `tokenizer` | «токен» / «токенізація» / «токенізатор» |
| `pretraining` / `fine-tuning` / `post-training` / `alignment` | «попереднє навчання» / «донавчання» / «післянавчання» / «узгодження моделі» |
| `residual connection` vs. `skip connection` | «залишкове з’єднання» vs. «обхідне з’єднання» |
| `checkpoint` (activation recomputation vs. saved weights file) | «контрольна точка» (activation checkpointing) vs. «збережений стан моделі / контрольна точка моделі» |
| `translation` (spatial / geometric vs. natural language) | «зсув» («інваріантність відносно зсуву») vs. «машинний переклад» |
| `upsampling` (2D vision / CNNs vs. 1D / audio signals) | «збільшення просторової роздільної здатності» vs. «підвищення частоти дискретизації» |

## 10. Pedagogical, experimental and mathematical conventions

- When an explanation of notation depends on English wording, such as the distinction between *a* and *the*, keep the English examples and give their Ukrainian meanings alongside them.
- When an example depends on English sounds, word order or word counts, give the original wording alongside a Ukrainian gloss and state which wording the example analyzes.
- When a caption pairs an input with its derived output, name what was measured when giving a rate or quantity. For an audio recording and its transcript, write «аудіосигнал дискретизовано з частотою 44 100 відліків за секунду».
- When a published test split serves as the validation set in an example, use its published designation in the dataset description and its validation role when reporting results. State both when introducing the reuse.
- For metrics computed on a transformed target, name the scale in the first explanation. Preserve the labels printed by code or shown in figures, and explain any shorthand in those labels.
- In examples with masks, distinguish whether a unit is kept from the value it computes. Describe the probability that several units are kept in terms of their mask states.
- When comparing storage and memory figures for the same model, say what each figure includes. Distinguish the checkpoint size on disk, the memory for weights alone and the memory needed for training. State which allocations a peak measurement excludes.
- When reporting arithmetic costs, identify the counting unit in the prose, slides and tables. In dot products, counting a multiplication and the addition of its product separately gives two FLOPs per MAC. When a cited study labels a multiply–accumulate count as FLOPs, retain the study’s label and identify MAC as its counting unit on first mention.
- When a derivation bounds a squared error and an experiment reports its square root, name the quantity beside each value in the prose, slides and tables.
- When comparing language models that use different tokenizers, express cross-entropy in a common unit such as bits per byte. Identify the tokenization used for each reported perplexity.
- When a benchmark table combines results from different training budgets, identify the number of training steps for each group and specify which results can be compared directly.
- For asynchronous accelerator benchmarks, identify what each timer measures. Distinguish the time the CPU spends submitting work, the time the device spends executing it, and the total elapsed time. State where synchronization falls relative to the timed interval when it affects the measurement.
- When a benchmark reports both model-based probabilities and simulated outcomes, name the exact probability and the observed fraction separately. State the episode step limit when it defines the event being measured.
- When explaining a target that uses a continuation value, state how the mask handles a terminal transition and a trajectory cut short by a time limit or a fixed collection window. If the reported return and the critic’s target use different horizons, identify the horizon for each.
- When reporting a ratio-clipping diagnostic, state whether it counts every ratio outside the interval or only samples whose contribution to the objective was clipped.
- When reporting distances in a feature space, identify the feature extractor. Use FD and squared MMD when the experiment uses its own feature network in place of Inception. Identify the two real subsets used to compute the reference level.
- In numerical sampling benchmarks, identify what each budget counts. Distinguish integration steps, evaluations of the field and network forward passes. When classifier-free guidance uses both conditional and unconditional predictions for one field evaluation, count both forward passes in the compute comparison.
- When comparing time conventions for diffusion and flow matching, identify which endpoint represents data and which represents noise. When reversing the time variable, reverse the sign of the velocity as well.
- When explaining coding with a model distribution, distinguish the expected code length measured by cross-entropy from the excess over the data entropy measured by KL divergence.
- When presenting a variational lower bound, identify the expectations taken under the true distribution and label numerical estimates from finite samples. Include the stated confidence level for any finite-sample guarantee.
