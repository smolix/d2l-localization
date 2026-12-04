# Style guide: Ukrainian (uk)

Draft for native-speaker review, 2026-11-28. Use contemporary standard Ukrainian for readers who know some programming and are learning the mathematics of deep learning. Follow the glossary statuses and decisions log described in TRANSLATING.md §7. Record new term choices with their sense in DECISIONS so the next translator can reuse them.

## Register and grammar

- Introduce a worked example with «Розглянемо приклад». Walk through a derivation in the first person plural. “Let us multiply both sides by $x$” → «Помножимо обидві частини рівняння на $x$». The verb already identifies the speaker.
- Give exercises in the plural imperative. “Try doubling the batch size. What changes?” → «Спробуйте подвоїти розмір пакета. Що зміниться?» Write «ви» and «ваш» in lower case when addressing readers.
- Name the actor when it matters. “The optimizer updates the weights” → «Оптимізатор оновлює ваги». When the result matters, Ukrainian has a concise impersonal form. “The results are shown in the table” → «Результати наведено в таблиці».
- Prefer a verb to a string of abstract nouns. “To perform a comparison of the models” → «Щоб порівняти моделі». Use «цей» for a demonstrative and «дані» for data; avoid the calque «даний» for “given” or “this”. “For a given input” → «Для заданого входу».
- Let Ukrainian govern case and agreement. Write «згідно з означенням», «відповідно до формули», «два шари», «п’ять шарів», «набуває значення» (for a variable or quantity taking a value). Use natural alternation of у/в and і/й, as in «у цьому розділі» and «параметри й ознаки».

## Punctuation and spacing

- Use «…» for quotations and „…“ for a quotation inside one. Use a typographic apostrophe (`’`, `U+2019`) within Ukrainian words («пам’ять», «об’єкт», «зв’язок»). Code literals and YAML/HTML attributes retain their original quotation marks.
- Set a sentence dash off with spaces («Епоха — це один повний прохід навчальною вибіркою»). Join multi-person eponyms with a spaced em dash per *Український правопис 2019* §161.3 («дивергенція Кульбака — Лейблера», «нерівність Коші — Шварца», «рівняння Фоккера — Планка», «метод Гаусса — Жордана»). Use a closed en dash for a numeric or symbol range («3–5 епох»), a spaced en dash between multi-word cross-reference labels (`` :numref:`chap_preliminaries` – :numref:`chap_rnn` ``), and a hyphen in single-concept compounds such as «кодувальник-декодувальник» or «GPU-пам’ять» (prefer «пам’ять GPU» when it reads more easily).
- Separate prose from Latin names and inline math with ordinary word spaces. Put Ukrainian punctuation outside the protected span, as in «Якщо $x > 0$, градієнт додатний». Preserve the contents of math, code, citation keys, link targets and cross-reference roles byte for byte. Recast the surrounding words to supply the case ending, as in «у тензорі `X`».

## English terms and names

- At the first substantive use of a key term in a section’s body prose, give the Ukrainian term followed by the bare searchable English form in parentheses with no «англ.» label (**[ruled 2026-12-01]**), for example «зворотне поширення похибки (backpropagation)» (never «(англ. backpropagation)»). Use the Ukrainian form thereafter. Never add English glosses in headings, captions, slides, exercises or table cells; put the gloss in the body when a term first appears in a heading. Where a term already stands inside parentheses, separate the gloss with a semicolon or comma.
- Introduce a recurring acronym once, for example «стохастичний градієнтний спуск (stochastic gradient descent, SGD)». Keep SGD in Latin script. Preserve the spelling and case of ResNet, ImageNet, PyTorch and API names. A class noun carries the inflection: «у наборі даних ImageNet», «метод `backward`».
- Use established Ukrainian eponyms in running prose («теорема Баєса», «баєсівський висновок», «метод виключення Гаусса», «гауссівський шум»). Keep author spellings in bibliographies and credit lines so readers can locate the source.

## Numbers and units

Write «0,05», «10 000 прикладів», «92,5 %», «24 GiB» in prose. Use ordinary spaces in source. The build supplies nonbreaking spaces in grouped numbers and before supported unit symbols (`typography: {nbsp: true}`). Keep the source unit and its capitalization. In a combined example, “Set `lr=0.05` to use a learning rate of 0.05” becomes «Задайте `lr=0.05`, щоб установити швидкість навчання 0,05». Preserve decimal points in protected math, version numbers and code.

## Headings, captions and slides

Use sentence case and omit the final period in headings: *Training the model* → «Навчання моделі», *Summary* → «Підсумки», *Exercises* → «Вправи», *Further reading* → «Додаткова література». In captions, describe what the reader sees («Залежність втрат від кількості епох»). Let the renderer supply figure and table numbers. Use short parallel verbs on slides («Завантажити дані», «Навчити модель», «Оцінити точність»). Keep every qualification, quantity and negation when shortening a sentence.

## Known pitfalls

Choose by the operation or quantity that the passage describes. The bias terminology follows the published usage recorded below.

| English and context | Ukrainian example |
|---|---|
| bias in an affine layer / bias of an estimator | «додамо до зваженої суми зміщення» / «зміщення оцінки прямує до нуля» |
| loss / error rate | «мінімізуємо функцію втрат» / «обчислимо частку помилкових передбачень» |
| convolution kernel / kernel function | «ядро згортки розміру $3 \times 3$» / «обчислимо значення ядрової функції для пари векторів» |
| training set / one example / sampling | «навчальна вибірка» / «навчальний приклад» / «випадково відбираємо приклади» |
| likelihood / probability | «максимізуємо правдоподібність» / «оцінюємо ймовірність події» |
| gradient / partial derivative | «градієнт функції» / «частинна похідна за однією координатою» |
| classification score / probability | «оцінка для класу»; use «ймовірність класу» only when the source assigns a probabilistic interpretation |
| RL return / a function returns a tensor | «накопичена винагорода» (add «дисконтована» where specified) / «функція повертає тензор» |

## Conventions from the translated chapters

### Book structure, cross-references and interface labels

- Refer to this book as «книжка» in running prose. Distinguish «частина» (part), «розділ» (chapter) and «підрозділ» (section) where the text refers to the book’s structure.
- Reuse localized part and chapter titles in headings, navigation and links. In a sentence, inflect the category word and keep the title intact, as in *у частині «Поглиблені теми»*.
- Numbered cross-references (`:numref:`) and equation references (`:eqref:`) render with capitalized nominative labels from `uk/strings.yml` («Розділ 2», «Підрозділ 3.4», «Рисунок 6.1.1», «Таблиця 13.2.1», «Додаток 22.1», «Рівняння (6.1.3)»). Never place a bare inflected duplicate noun immediately before `:numref:` or `:eqref:` (avoid *у підрозділі* `` :numref:`sec_x` ``, *на рисунку* `` :numref:`fig_x` ``, or *рівняння* `` :eqref:`eq_x` ``, which render «у підрозділі Підрозділ …» or «рівняння Рівняння …»). Instead:
  - Use the reference directly as a nominative subject or inanimate accusative object where Ukrainian case matches the rendered label (`` :numref:`fig_x` показує … ``, `` :eqref:`eq_x` визначає … ``, `` див. :numref:`sec_x` ``, `` реалізує :eqref:`eq_x` ``).
  - Or place it in parentheses after a descriptive noun phrase that carries the needed case, as in *у розділі про встановлення* (`` :numref:`chap_installation` ``), *модель витрат* (`` :numref:`subsec_mg-accounting` ``), *система лінійних рівнянь* (`` :eqref:`eq_wd-ridge-normal` ``), or after a distinct noun such as *за формулою* `` :eqref:`eq_x` `` / *у співвідношенні* (`` :eqref:`eq_x` ``).
  - Inside list items and exercises, never wrap a continuation line so that `:numref:`, `:eqref:`, `(:numref:…)` or `(:eqref:…)` stands at the start of the line before `.` or `)`: Pandoc parses `@sec-x.` or `(@sec-x)` there as a new list block and splits the item (`tools/lint_source.py`).
- In shell verification examples, describe what the reader sees in the terminal. Distinguish a value returned by a function from the output printed by the command.
- In interface instructions, use the labels readers see in the product. Match the localized labels in the book’s interface and keep external command labels such as **Restart Kernel and Run All Cells** and **Save & Run All** in their displayed language.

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

### Pedagogical, experimental and mathematical conventions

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

## Settings and confirmed usage

The locale is `uk`, with left-to-right text, a decimal comma and space grouping (`check: {decimal: comma, thousands: space}`, `typography: {nbsp: true}`).

The author adopted the following published conventions on 2026-11-28.

- Use «Розглянемо матрицю» when the authors guide a calculation and «Обчисліть визначник» when the reader performs it. [Тарасенкова та ін., Математика](https://fizmat.sspu.edu.ua/images/Uchebniki/Mathem/6klass/ukr_tarasenkova-im-bogatyrova-osvita-2014-rik_7ea85.pdf)
- Call the regression intercept «вільний член». Introduce a neural layer’s additive parameter as «параметр зміщення (bias)», then use «зміщення». Use «зміщення оцінки» for statistical bias. [Прикладна статистика](https://files.znu.edu.ua/files/Bibliobooks/Inshi59/0043311.pdf) · [Dense-layer lecture](https://learn.ztu.edu.ua/pluginfile.php/443992/mod_resource/content/1/%D0%9B%D0%95%D0%9A%D0%A6%D0%86%D0%AF_15_%D0%A1%D0%A8%D0%86_%D0%A8%D0%90%D0%A0_DENSE.pdf) · [Держстат, З028](https://data.rada.gov.ua/rada/file/f504242n15.pdf)
- Use «пакет» and «мініпакет» in teaching prose. Write «Розмір пакета задає параметр `batch_size`» beside code. The Kharkiv implementation also uses «батчі» in its description of `DataLoader` workers. [Google ML Crash Course](https://developers.google.com/machine-learning/crash-course/linear-regression/hyperparameters?hl=uk) · [KPI, Adam algorithm](https://ela.kpi.ua/bitstream/123456789/54499/1/Honcharuk_magistr.pdf) · [Kharkiv implementation](https://openarchive.nure.ua/server/api/core/bitstreams/168bde50-f03d-4ea8-b5ab-f4833a9ead76/content)

## Academic verification and terminology rulings (2026-12-02–2026-12-03)

Verified against contemporary Ukrainian university textbooks and monographs — [Лавренюк (2024), КНУ ім. Тараса Шевченка](https://mechmat.knu.ua/wp-content/uploads/2024/05/alhorytmy-mashynnoho-navchannia.-hlyboki-nejromerezhi-v-zadachakh-mekhaniky-sutsilnykh-seredovyshch.pdf), [Єрмоленко та ін. (2024), КНУ](http://atom.knu.ua/books/AI_in_HEP.pdf), [Федорін (2022), КПІ ім. Ігоря Сікорського](https://ela.kpi.ua/bitstream/123456789/50934/1/MethodsCompIntell.pdf) ([практикум](https://ela.kpi.ua/bitstream/123456789/50933/1/MethodsCompIntellPract.pdf)), [Наконечний і Зінько (2022), КНУ ФКНК](https://satr.csc.knu.ua/NakjnechnyZinko-2022.pdf), [Венгерський і Гутік (2022), ЛНУ ім. Івана Франка](https://new.mmf.lnu.edu.ua/wp-content/uploads/2017/11/Comp_Geom.pdf), and [Покровський, Савчук та ін. (2021), КПІ](https://ela.kpi.ua/bitstream/123456789/41905/1/TPMS_Pokrovskyi_Savchuk.pdf) — and unified across all 235 in-scope files (234 translated pages plus the zero-block bibliography page; 35,933 blocks), UI strings (`uk/strings.yml`), `uk/decisions.md`, and `glossary/terms/uk.jsonl`:

- **2019 Ukrainian Orthography (*Український правопис 2019*)**: Use *проєкт*, *проєкція*, *траєкторія* (never pre-2019 *проект*); *гомоскедастичний* / *гетероскедастичний*; *Баєс* / *баєсівський* (never *Байєс*); *Гаусс* / *гауссівський* (*метод виключення Гаусса*, *метод Гаусса — Жордана*); spaced em dash in multi-person eponyms (*Кульбака — Лейблера*, *Коші — Шварца*, *Фоккера — Планка*); and typographic apostrophe `’` (`U+2019`) inside Ukrainian words (*пам’ять*, *об’єкт*, *від’ємний*, *розв’язок*, *Фур’є*, *Ксав’є*).
- **Book self-reference in UI and prose**: Use «книжка» (*книжки*, *книжці*) consistently across both chapter prose and `uk/strings.yml` (`notfound.text`, `deck.*`, `slides_index.*`, `pdf.blurb`, `notebooks.readme`, `l10n.landing.*`).
- **Core ML & DL terms**: *машинне навчання* (`machine learning`), *глибоке навчання* (`deep learning`, with *глибинне навчання* recorded as a secondary academic variant), *оптимізатор* (`optimizer`), *масив* (`array`), *елемент* (`entry` / `element` of a matrix, vector, or tensor; *компонента* acceptable for coordinates), *стрічкова матриця* (`banded matrix`), *вбудований* (`built-in`), *розгортати* / *розгортання* (`flatten`), *карта країв* (`edge map`), *післянавчання* (`post-training`), *стандартний нормальний розподіл* (`standard normal distribution`).
- **Unified book-and-glossary forms**:
  - `computational graph` → **граф обчислень** across all 88 occurrences in `uk/book/` and `uk/decisions.md` (*обчислювальний граф* retained as a secondary academic synonym in `uk.jsonl`).
  - `evidence lower bound (ELBO)` → **варіаційна нижня межа** (expanded on first mention as *варіаційна нижня межа для логарифма маргінальної правдоподібності (ELBO)*).
  - `noise schedule` → **графік зашумлення** (distinct from *розклад шуму* for *noise decomposition*); `Gaussian path` → **гауссівська траєкторія розподілів** (feminine — ensure feminine agreement on modifiers and pronouns: *на довільній гауссівській траєкторії*, *уздовж однієї умовної траєкторії*, *на тій самій траєкторії*).
  - `probability simplex` → **симплекс імовірностей**; `effective sample size` → **ефективний обсяг вибірки**.
  - `selective state space model` → **селективна модель простору станів**; `autoregressive generation` → **авторегресійне генерування**.
  - `one-hot encoding` → **кодування одиничними векторами стандартного базису** (singular *кодування одиничним вектором стандартного базису* for a single label).
  - `weight tying` → **спільні ваги** (*зв’язування ваг* when naming the operation); `eager execution` → **режим негайного виконання**.
  - `upsampling` (in CNNs / vision) → **збільшення просторової роздільної здатності** (*підвищення частоти дискретизації* reserved for 1D/audio signals); `Fréchet Inception Distance` → **відстань Фреше за ознаками Inception**.
- **Full-book style-guide audit & build-lint cleanup (2026-12-03)**: Verified `235 / 235` in-scope files (`35,933 / 35,933` blocks, `0` structural or token-order errors, `0` ASCII apostrophes, `0` pre-2019 *проект* / *Байєс* spellings, `0` unspaced prose percentages, `0` `(англ. …)` labels); populated all 83 `l10n.landing.*` UI and country-name keys in `uk/strings.yml`; fixed all 6 single-*с* `Гауса` occurrences (`2` in `uk/decisions.md`, `4` in `uk/book/`), all 13 remaining `обчислювальний граф` blocks in `backprop.md`, prose decimals/calques, and recurring slide kickers; eliminated all duplicate Ukrainian structure nouns before `:numref:` and `:eqref:`; rewrapped all 66 Pandoc list-splitting cross-reference continuation lines flagged by `d2l-neu/tools/lint_source.py` (`0` source-lint warnings remaining); and added Ukrainian morphological and euphonic variants to `glossary/terms/uk.jsonl`.
