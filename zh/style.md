# Style guide: Simplified Chinese (zh, zh-Hans)

Authoritative translation and editorial review guide for the Simplified Chinese edition of *Dive into Deep Learning* ([d2l.ai](https://d2l.ai/), [`smolix/d2l-neu`](https://github.com/smolix/d2l-neu), live Chinese 2nd edition at [zh.d2l.ai](https://zh.d2l.ai/)). Read this guide alongside `TRANSLATING.md` (§7–§8) before translating or reviewing any unit. Every rule states one decision, one reason, and concrete `English → Chinese` or `✗ wrong / ✓ right` examples grounded in the archived human-edited Chinese edition ([zh-v2.d2l.ai](https://zh-v2.d2l.ai/), [`d2l-ai/d2l-zh`](https://github.com/d2l-ai/d2l-zh); 1st edition archived at [zh-v1.d2l.ai](https://zh-v1.d2l.ai/)), the first-edition English baseline ([en-v2.d2l.ai](https://en-v2.d2l.ai/), [`d2l-ai/d2l-en`](https://github.com/d2l-ai/d2l-en)), the 294-file whole-book alignment audit (`en-2026.12.02`), and the `bin/l10n` Quarto/XeLaTeX/Reveal.js/Beamer/PowerPoint build pipeline.

**Order of authority:** `zh/decisions.md` (the running lexicon), then this guide (`zh/style.md`), then the canonical glossary (`glossary/terms/zh-Hans.jsonl` and `glossary/exports/zh-Hans.md`). Verified glossary entries (`verified_d2l`, `verified_external`, `invariant`) and lexicon entries are binding (`TRANSLATING.md` §7).

**Variety and publishing standard:** Write Mainland Simplified Chinese (`zh-Hans-CN`) in plain, idiomatic modern written Chinese (现代汉语书面语), following [GB/T 15834—2011](http://www.moe.gov.cn/jyb_sjzl/ziliao/A19/201001/t20100115_75611.html) (*标点符号用法*) and GB/T 15835—2011 (*出版物上数字用法*) except where the digital/multi-target `d2l-neu` build specifies an explicit rule below (§2.2, §4). All text must be **Unicode NFC** normalized. Never use classical particles for ornament (`亦`, `故`, `乃`, `便`), spoken filler (`吧`, `啦`, `哦`, `咱们`), internet slang, or Traditional/Taiwan IT vocabulary (§7.4).

## 0. Provenance & Hand-Translated `d2l-zh` (`zh-v2.d2l.ai`) Reuse Protocol

### 0.1 Edition URL Disambiguation

Keep the three Chinese D2L sites strictly distinct in documentation, comments, and reviews:

- **[zh.d2l.ai](https://zh.d2l.ai/)**: Live **Quarto 2nd edition** built from [`smolix/d2l-neu`](https://github.com/smolix/d2l-neu) and `d2l-localization` (`pinned: en-2026.12.02`, `scope: all`, 294 files / 39,272 translatable blocks).
- **[zh-v2.d2l.ai](https://zh-v2.d2l.ai/)** ([`d2l-ai/d2l-zh`](https://github.com/d2l-ai/d2l-zh)): Archived **human-edited v2.0.0 multi-framework Sphinx edition** (139 chapter/section Markdown files, published in print by Posts & Telecom Press / 人民邮电出版社 as *《动手学深度学习》（PyTorch 版）*).
- **[zh-v1.d2l.ai](https://zh-v1.d2l.ai/)**: Archived **MXNet/Gluon 1st edition** (print ancestor of Stratum A prose).

### 0.2 Three Strata Inside `zh-v2.d2l.ai` (`d2l-ai/d2l-zh`)

Auditing all 139 content files (`5,246` aligned paragraph pairs) of [`d2l-ai/d2l-zh`](https://github.com/d2l-ai/d2l-zh) against [`d2l-ai/d2l-en`](https://github.com/d2l-ai/d2l-en) and `en-2026.12.02` reveals three distinct strata that reviewers must treat differently:

1. **Stratum A — Native Chinese Core & Copyedited Print Prose (Emulate & Reuse):** Sections drafted in Chinese for v1 and copyedited by 人民邮电出版社—such as [§2.1 `ndarray`](https://zh-v2.d2l.ai/chapter_preliminaries/ndarray.html), [§3.2 `linear-regression-scratch`](https://zh-v2.d2l.ai/chapter_linear-networks/linear-regression-scratch.html), [§5.1 `model-construction`](https://zh-v2.d2l.ai/chapter_deep-learning-computation/model-construction.html), [§6.2 `conv-layer`](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html), [§6.4 `channels`](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/channels.html), [§7.4 `googlenet`](https://zh-v2.d2l.ai/chapter_convolutional-modern/googlenet.html), [§7.6 `resnet`](https://zh-v2.d2l.ai/chapter_convolutional-modern/resnet.html), [§9.8 `beam-search`](https://zh-v2.d2l.ai/chapter_recurrent-modern/beam-search.html), [Ch. 13 `computer-vision`](https://zh-v2.d2l.ai/chapter_computer-vision/index.html), and [Ch. 14–15 `natural-language-processing-*`](https://zh-v2.d2l.ai/chapter_natural-language-processing-pretraining/index.html)—use crisp topic–comment clauses, natural zero-pronoun subjects, and brisk transitions into code. That is the target voice of [zh.d2l.ai](https://zh.d2l.ai/).
2. **Stratum B — Rushed v2 Back-Translations, Mathematical Errata & Stale MXNet Leaks (Never Copy Forward):** Sections rewritten in English during the 2022 sprint and back-translated under deadline pressure—such as [Preface](https://zh-v2.d2l.ai/chapter_preface/index.html) (containing literal calques and typos like `所需的非常时刻` for *"at the very moment"*, `连续允许几个模型` for *"running several models"*, and `测试深度学习的潜力` for *"Realizing the potential"*), [Ch. 1 `introduction`](https://zh-v2.d2l.ai/chapter_introduction/index.html), [§3.4 `softmax-regression`](https://zh-v2.d2l.ai/chapter_linear-networks/softmax-regression.html), [§4.6 `dropout`](https://zh-v2.d2l.ai/chapter_multilayer-perceptrons/dropout.html), and [§7.5 `batch-norm`](https://zh-v2.d2l.ai/chapter_convolutional-modern/batch-norm.html)—plus the 25 localized terminology, equation, and stale-API defects cataloged in §7.3. Never revert clean 2nd-edition prose back to Stratum B drafts.
3. **Stratum C — Legacy Sphinx Mechanical Conventions (Normalize to Quarto Rules):** Raw `d2l-ai/d2l-zh` `.md` files omit CJK–ASCII spaces (`在ResNet中`), wrap slide highlights in `[**...**]` / `[*...*]`, append `:width:` to figures, attach parenthetical English to `#`/`##` headings (`## 跳元模型（Skip-Gram）`), and occasionally write duplicate nouns before cross-references (`如图 :numref:...`). Always normalize Stratum C mechanics to §2.2–§2.4 and §3.3 before reusing any `d2l-zh` text.

### 0.3 Scope Rule (`DESIGN.md` §3)

Unlike `d2l-ai/d2l-zh`, where translators edited `.md` code cells directly, `d2l-localization` stores **translatable prose blocks only** (`<!--en:HASH-->`). Fenced code blocks, `#` comments inside code cells, standalone display equations (`$$...$$`), and SVG figure labels stay in English and never appear in translation files (`[ruled]`). Translate prose paragraphs, headings, list items, table rows, figure/table captions, `:begin_tab:` notes, callout boxes, slides, kickers, and exercises.

### 0.4 Operational Three-Tier `d2l-zh` Reuse Protocol for Translation & Carbon Review

Across `en-2026.12.02` (`294` files, `39,272` blocks = `19,221` non-slide blocks + `20,051` lecture-slide blocks), `121` files map via direct path or URL redirect to `d2l-ai/d2l-zh` (`117` with substantive paragraph overlap), yielding `1,391` Tier-1 blocks (`en_sim >= 0.75`), `353` Tier-2 blocks (`0.40 <= en_sim < 0.75`), and `37,528` Tier-3 blocks (`en_sim < 0.40` or unmapped). When translating or conducting editorial review with `d2l_zh_aligned_pairs.json.xz`, apply the following three-tier decision rule:

| Alignment Tier | Scope in `en-2026.12.02` | Mandatory Editorial Action |
| :--- | :--- | :--- |
| **Tier 1 (`en_sim >= 0.75`)** | `1,391` blocks: carried-over Ch. 18–19 NLP (`549`), Ch. 20 Computer Vision (`520`), Front Matter & Notation (`68`), plus preserved core definitions, headings, captions, and exercises across *Basics* & *Advanced*. | **Reuse or align to Stratum A `d2l-zh` phrasing**, subject to four hard checks: (1) **`en-2026.12.02` semantic & math primacy**—keep every 2nd-edition equation fix (e.g., `${p_{ji}}/{p_{ki}}$` in `glove.md`), added qualifier, and exact protected token multiset; (2) **reject all §7.3 Stratum B bugs** (never re-inject stale MXNet identifiers like `` `features` `` / `` `output` `` / `` `Trainer` `` from `fine-tuning.md`, `$hs\sqrt{r}$` from `anchor.md`, or `遮蔽语言模型` from `bert.md`); (3) **normalize Stratum C formatting** (apply §2.2 CJK–half-width spacing, strip `[**...**]`, remove English glosses from headings/captions/slides); (4) **keep superior 2nd-edition Chinese** wherever `d2l-zh` is a rough Stratum B front-matter calque (`chapter_preface`). |
| **Tier 2 (`0.40 <= en_sim < 0.75`)** | `353` blocks: reworked 1st-edition paragraphs, split/merged explanations, and updated exercises across *Basics*, *Advanced*, *Math* (`mdl-convexity`), and *Tools*. | **Translate `en-2026.12.02` fresh and complete, anchored to `d2l-zh` terminology and collocations.** Never drop new 2nd-edition clauses by pasting old v1 sentences, but harvest `d2l-zh`'s established noun compounds, measure words, and heading phrasing (`参数绑定` rather than `绑定参数`, `在实践中学习` rather than `边做边学`, `日常生活中的机器学习` / `引导示例` rather than `一个引导示例`). |
| **Tier 3 (`en_sim < 0.40` or unmapped)** | `37,528` blocks: all `20,051` 2nd-edition slide/kicker blocks + `17,477` rewritten *Basics*/*Advanced* blocks, 6 *Mathematics for Deep Learning* chapters, RL/Deep RL/GANs/Diffusion/SSMs, and *Attic* (GP, HPO, RecSys). | **Author directly in Stratum A academic Chinese** following §1–§9, `zh/decisions.md`, and `glossary/terms/zh-Hans.jsonl` (for Ch. 30 Recommender Systems, keep [`d2l-zh/contrib/chapter_recommender-systems`](https://github.com/d2l-ai/d2l-zh/tree/master/contrib/chapter_recommender-systems) domain terms per §11.3). Audit aggressively against LLM translationese (`进行`, unmotivated `被`, calqued `一个`/`一种`, stacked `的`, and `我们的`). |

## 1. Register, Voice, and Sentence Architecture

### 1.1 Authorial `我们` and Reader Address `你`

**Decision: Use authorial `我们` (dropping repeated `我们` across coordinated clauses), address the reader as `你` only where the English genuinely addresses the reader individually, never write `您`, and use bare imperatives without `请` in exercises.**
Reason: `我们` matches [zh-v2.d2l.ai](https://zh-v2.d2l.ai/) Stratum A prose and Mainland university textbooks while carrying the book's collegial *"we derive and build this together"* voice; `您` belongs to customer-service manuals, and [`d2l-zh/STYLE_GUIDE.md`](https://github.com/amikey/d2l-zh/blob/master/STYLE_GUIDE.md) explicitly strips `请` (`"去掉‘请’"`).

| English Pattern | Chinese Rule | Example |
| :--- | :--- | :--- |
| `We` + action in running text | `我们` + verb on the first clause; omit repeated `我们` in subsequent clauses | `"We first construct a convolutional layer and initialize its kernel as a random tensor."` → `我们先构造一个卷积层，并将其卷积核初始化为随机张量。` ([zh-v2 §6.2.4](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html)) |
| `"Now that we understand…, we are ready to see…"` | Drop English verbal scaffolding (`ready to`, `take a moment to parse`); use topic–comment transition | `"Now that we understand how convolutional layers work in theory, we are ready to see how they work in practice."` → `上节我们解析了卷积层的原理，现在我们看看它的实际应用。` ([zh-v2 §6.2](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html)) ✗ `既然我们在理论上理解了……我们现在准备好看看……` |
| `"Let us"`, `"Let's"`, `"We now turn to"` | `我们来…`, `下面…`, `接下来…`, `先看…` | `"We are now ready to implement a 2D convolutional layer based on corr2d."` → ``下面基于上面定义的 `corr2d` 函数实现二维卷积层。`` ([zh-v2 §6.2.2](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html)) ✗ `让我们来看一看吧。` |
| `"We will see"`, `"We will use"` | Bare verb, `会`, or `稍后…将` only for a genuine contrast with later sections | `"Later we will see how to keep the size unchanged by padding…"` → `稍后，我们将看到如何通过在图像边界周围填充零来保持输出大小不变。` ([zh-v2 §6.2.1](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html)) |
| `"In this section / chapter / book, we…"` | `本节`, `本章`, `本书` (+ optional `我们`) | `"In this section, we introduce stochastic gradient descent."` → `本节将详细介绍随机梯度下降。` |
| `"you"` = direct question or advice to the reader | `你` | `"How would you design a blur kernel?"` → `你会如何设计一个模糊卷积核？` |
| `"you can"`, `"one can"`, `"as you can see"` | Zero subject, `可以`, or `如下所示` | `"As you can see, we detect 1 for the edge…"` → ``如下所示，输出 `Y` 中的 1 代表从白色到黑色的边缘……`` ([zh-v2 §6.2.3](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html)) |
| `"our model"`, `"our dataset"` | `该`, `这个`, or bare noun; `我们的` only for an artifact just built in-text | `"our model overfits"` → `这个模型过拟合了` |
| `"we"` = humanity or researchers | `人们`, `我们人类`, `研究者` | `"We humans attend selectively."` → `我们人类会有选择地分配注意力。` |

### 1.2 Sentence Shape (Checkable Structural Rules)

- **Use direct verbs, never empty light-verb wrappers (`进行`, `加以`, `予以`, `做出`).**
  ✗ `对这些预训练参数进行微调` / `对输入进行填充` → ✓ `微调这些预训练参数` / `填充输入`. (Exception: fixed multi-syllable objects that cannot take a bare verb or require `执行`/`做`, e.g., `做互相关运算` or `执行严格卷积运算`.)
- **Avoid gratuitous `被` passives.** Render English passives with active clauses, topic–comment order, or unmarked notional passives: `"is called"` → `称为`; `"is defined as"` → `定义为`; `"is denoted by"` → `记作`; `"is given by"` → `由……给出`.
  ✗ `输出层之前的模型参数被初始化为源模型对应层的参数。` → ✓ `我们将输出层之前的模型参数初始化为源模型对应层的参数。`
- **Cap `的` chains at two per noun phrase.** Convert stacked English `of` phrases into verbs or sequential clauses.
  ✗ `网络的第一层的输出的形状` → ✓ `网络第一层输出的形状`.
- **Unpack long English relative clauses (> 20 Hanzi before `的`).** `TRANSLATING.md` §3 permits splitting or joining sentences within a single `<!--en:...-->` block (never across blocks).
  ✗ `我们在上一节中用学习率 0.1 在 Fashion-MNIST 上训练了 10 轮的模型` → ✓ `上一节的模型以 0.1 的学习率在 Fashion-MNIST 上训练了 10 轮；下面我们来评估它。`
- **Drop calqued `一个` / `一种` articles in headings, definitions, and predicate nominals.** Keep `一个` only where quantity (`1`) is contrasted or when introducing a concrete countable instance in narrative prose; **never** begin a section heading with `一个` or `一种` (`"A Motivating Example"` → `引导示例`, never `一个引导示例`; `"An Example"` → `示例`, never `一个例子`; `"A Small Graph"` → `小型计算图`, never `一个小计算图`).
  ✗ `该竞赛数据集正是 ImageNet 数据集的一个子集；提交结果需要拥有一个 Kaggle 账户。` → ✓ `该竞赛数据集是 ImageNet 数据集的子集；提交结果需注册 Kaggle 账号。`
- **Convert English passive-participle modifiers into natural Chinese noun–verb compounds, not VO imperatives.**
  ✗ `### 绑定参数` (*Tied Parameters*) → ✓ `### 参数绑定` (matching `权重绑定` *weight tying* and [zh-v2 §5.2.3](https://zh-v2.d2l.ai/chapter_deep-learning-computation/parameters.html)).
- **Never join verbs or clauses with `和`.** `和` / `与` join noun phrases; verb phrases and clauses take `并`, `而`, `再`, or a comma `，`.
  ✗ `我们计算损失和更新参数。` → ✓ `我们计算损失并更新参数。`
- **Never attach plural `-们` to inanimate nouns or chain `它们`.** Repeat the noun or use `这些` + noun.
  ✗ `模型们`, `它们的参数和它们的梯度` → ✓ `这些模型`, `各模型的参数及其梯度`.
- **Strip `当……时`, `如果……的话`, and `通过……来` boilerplate where plain clauses suffice.**
  `"By minimizing the loss, we obtain…"` → `最小化损失，即可得到……`.
- **Preserve fixed mathematical Chinese connectives verbatim:**
  - Definitions & setup: `设 $x$ 为…`, `令 $x = …$`, `给定…`, `不妨设…` (*without loss of generality* → `不失一般性`), `记作` (*denoted*).
  - Logic & quantifiers: `若……则……`, `仅当` (*only if*), `当且仅当` (*if and only if*), `使得` (*such that*), `对任意` / `对所有` (*for all*), `存在` (*there exists*), `至多` (*at most*), `至少` (*at least*), `至多相差一个常数因子` (*up to a constant factor*).
  - Derivations & probability: `关于 $x$ 的导数` / `对 $x$ 求导` (*with respect to $x$*), `对两边取期望可得` ([zh-v2 §11.2](https://zh-v2.d2l.ai/chapter_optimization/convexity.html)), `由此可得` / `由此可知`, `分别` (*respectively*, placed before the verb), `独立同分布` (*i.i.d.*), `几乎必然` (*almost surely*), `依概率收敛到` (*converges in probability to*), `在期望意义下` (*in expectation*).
- **Orthographic character standard:** Distinguish `的` (attributive), `地` (adverbial: `对称地居中`), `得` (complement: `收敛得更快`); write `其他` (not `其它`), `图像` (not `图象`), `阈值` (not `阀值`), `账号` (not `帐号`), `黏性` / `鲁棒性`, `做互相关` / `做卷积` vs. `作为` / `称作`.

## 2. Punctuation, Spacing, Emphasis, and Cross-References

### 2.1 Punctuation ([GB/T 15834—2011](http://www.moe.gov.cn/jyb_sjzl/ziliao/A19/201001/t20100115_75611.html))

Use full-width Chinese punctuation in Chinese prose; use half-width ASCII punctuation strictly inside math, code spans, numbers, URLs, Markdown structural prefixes (`# `, `1. `, `- `, `: `), and pure Latin expressions.

| Mark | Rule | Example |
| :--- | :--- | :--- |
| Comma `，` & Period `。` | Full-width `，` and `。` in prose, including after inline math, inline code, or Latin words. Never `.` or `．` as a Chinese full stop; never put full-width `。` or `，` *inside* `$...$` or `$$...$$` (fixes the [zh-v2.d2l.ai §6.3.1](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/padding-and-strides.html) bug). | ``… 是 `X[i:i+h, j:j+w] * K` 的和。`` ; `… $= 19$。` |
| Enumeration comma `、` | `、` between parallel nouns or short phrases (including Latin items), with `和` or `或` before the final item and **no `、` before `和`/`或`**. Omit `、` between adjacent quoted strings (`“猫”“鸡”和“狗”`, [zh-v2 §3.4.1](https://zh-v2.d2l.ai/chapter_linear-networks/softmax-regression.html)). | `"strides, padding, and dilation"` → `步幅、填充和空洞率` ; `"Adam, RMSProp, and SGD"` → `Adam、RMSProp 和 SGD` |
| Colon `：` & Semicolon `；` | Full-width `：` and `；` in prose. A clause ending with `:` before code or a display equation takes `：`; a clause without punctuation before `$$` stays unpunctuated. **Structural exception:** Quarto table-caption blocks starting with `: Caption` MUST retain the leading ASCII colon + space `: ` (§6). | `输出形状分别为 $2 \times 2$ 和 $5 \times 7$：` |
| Question `？` & Exclamation `！` | `？` for direct and rhetorical questions (soften motivation pivots naturally with `呢？`, [zh-v2 §7.5.1](https://zh-v2.d2l.ai/chapter_convolutional-modern/batch-norm.html)). Use `！` only if the English has `!`. | `"Why does this work?"` → `这为什么可行？` |
| Parentheses `（）` vs. `()` | Full-width `（）` around glosses, references, math, or code embedded in Chinese prose, with **no inner spaces** (never write `式(14.5.4)` with half-width parens touching Hanzi). Half-width `()` only inside math/code, figure panel labels `(a)`, or pure Latin strings. | `"black (`0`)"` → ``黑色（`0`）`` ; `子图 (a)` |
| Shape tuples | Wrap symbolic or named tensor shape tuples in inline code or math using **half-width ASCII `(a, b, c)`** per [`d2l-zh/STYLE_GUIDE.md`](https://github.com/amikey/d2l-zh/blob/master/STYLE_GUIDE.md), or use full-width `（批量大小，锚框数量，6）` with full-width commas when written as plain Chinese prose outside backticks. Never mix half-width parens with unquoted Chinese text. | ``形状为 `(批量大小, 时间步数, 词表大小)` `` or `形状为 $(B, T, \lvert\mathcal{V}\rvert)$` |
| Quotation marks `“…”` & `‘…’` | Curved double `“…”` (`U+201C`/`U+201D`) and nested single `‘…’` (`U+2018`/`U+2019`). Never `「」` / `『』`, never straight `"..."` in prose, and watch orientation (`”训练模式“` in [zh-v2 §7.5.1](https://zh-v2.d2l.ai/chapter_convolutional-modern/batch-norm.html) is a bug). Inside `title="..."` slide attributes, use `“…”` only. | `把互相关称为“卷积”` ; `title="“深”是什么意思？"` |
| Book/paper titles `《》` | `《》` for Chinese works or works cited by an established Chinese title (`《动手学深度学习》`, `《时光机器》`, `《计算机器与智能》`). English titles and link texts stay italicized or linked as in the source, without `《》`. | `[Neural Networks and Deep Learning](http://…)` |
| Em dash `——` vs. En dash `–` | Convert most English `—` asides to `，`, `：`, or `（）`; use two-char `——` (`U+2014 U+2014`, unspaced) at most once per paragraph, never single `—` or Pandoc `---`. Use unspaced en dash `–` (`U+2013`) between co-authors/paired concepts (`Nadaraya–Watson`, `偏差–方差分解`) and year/page spans (`1777–1855`). | `偏置（一个偏移量）会平移该超平面` |
| Ellipsis `……` & Middle dot `·` | Two-char `……` (`U+2026 U+2026`) in Chinese prose; keep `\ldots` / `...` in math/code. Use `·` (`U+00B7`) for transliterated names and slide kickers, never bullet `•` (`U+2022`). | `卡尔·弗里德里希·高斯` |

### 2.2 CJK–Half-Width Spacing: One Uniform Rule

**Decision: Put exactly one half-width ASCII space between any Chinese character and any half-width run—a Latin word, an Arabic numeral, inline math `$...$`, inline code `` `...` ``, or a reference token (``:numref:`...` ``, ``:eqref:`...` ``, ``:exref:`...` ``, ``:cite:`...` ``, ``:citet:`...` ``, `§{...}`). Put NO space adjacent to full-width Chinese punctuation (`，。、；：？！（）“”‘’《》——……`).** Markdown emphasis/link delimiters (`*`, `**`, `[`, `]`) are transparent: apply the rule to the characters they enclose.

**Why this departs from `d2l-ai/d2l-zh` raw `.md` files (Stratum C):**
1. **Hard pipeline gate (`tools/l10n/protect.py` & `TRANSLATING.md` §4):** Pandoc's role reader fails when `:numref:` or `$...$` touches a CJK character, so `l10n check` and `l10n apply` **hard-reject** any unit where a reference role or inline math touches Hanzi (`role or inline math touching a CJK character (add a space)`).
2. **Cross-surface visual consistency:** On [zh-v2.d2l.ai](https://zh-v2.d2l.ai/), Sphinx's CSS artificially padded MathJax and `<code>` spans in HTML while leaving Latin words and digits unspaced. In `d2l-neu` ([zh.d2l.ai](https://zh.d2l.ai/)), every unit compiles simultaneously to Quarto HTML, Jupyter/Colab notebooks, Reveal.js slides, editable PowerPoint, Beamer, and XeLaTeX PDFs; typing one space around all half-width runs gives uniform spacing across all six outputs (and `xeCJK` absorbs redundant inter-script spaces cleanly in PDF).
3. **Zero false-positive glossary warnings:** All mixed-script entries in `glossary/terms/zh-Hans.jsonl` carry the spaced canonical form (`Xavier 初始化`, `Frobenius 范数`, `Hadamard 积`, `softmax 回归`, `VC 维`, `KV 缓存`) as `preferred` and retain the unspaced `d2l-zh` form (`Xavier初始化`, etc.) in `alternatives`.

| English | Chinese (`✓` Correct) | Forbidden (`✗`) |
| :--- | :--- | :--- |
| `"In :numref:`sec_why-conv`, we derived…"` | ``在 :numref:`sec_why-conv` 中，我们推导了……`` | ``在:numref:`sec_why-conv`中……`` (hard build error) |
| `"a $28 \times 28$ Fashion-MNIST image"` | `$28 \times 28$ 的 Fashion-MNIST 图像` | `$28 \times 28$的Fashion-MNIST图像` |
| `"(5 parameters total)"` | `（共 5 个参数）` | `（ 共 5 个参数 ）` / `（共5个参数）` |
| `"an accuracy of 92.3%"` | `92.3% 的准确率` | `92.3 % 的准确率` / `92.3%的准确率` |
| `"`Conv2D` registers both parameters"` | `` `Conv2D` 注册了这两个参数 `` | `` `Conv2D`注册了这两个参数 `` |
| `"the Transformer block, GPU memory"` | `Transformer 块`、`GPU 显存` | `Transformer块`、`GPU显存` |

- **No space inside `92.3%` or `180°`**, and **no space touching full-width brackets**: ``黑色（`0`）``, `翻转（$\mathbf{K}'$）`.
- **Symbolic hyphenated modifiers (`$L$-光滑`, `$f$-散度`, `$2$-Wasserstein 距离`):** Keep the ASCII hyphen `-` attached directly between the closing `$` and the Chinese modifier when rendering symbolic mathematical prefixes (`$L$-光滑性`, `$(L_0, L_1)$-松弛光滑性`, `$f$-散度`, `Top-$k$ 路由`)—never write `$s$2` (closing `$` followed immediately by a digit is rejected by `protect.py`).
- **One block, one line (no soft line wraps):** Never insert hard newlines mid-paragraph, mid-caption, or mid-bullet in Chinese; Pandoc converts soft newlines between Hanzi into visible ASCII spaces (`改编自 作业 2`). Keep newlines only where structural (numbered sub-items inside an exercise block).

### 2.3 Emphasis Markers & CommonMark Flanking-Delimiter Guardrails

**Decision: Keep `*...*` and `**...**` on the exact semantic target, never add unprompted emphasis, and ALWAYS place leading/trailing full-width punctuation, quotes, semicolons, and parentheticals OUTSIDE the emphasis markers.**

**Critical CommonMark / Jupyter / Pandoc CJK Parser Trap:** Under CommonMark 0.31.2 flanking-delimiter rules, a closing `**` or `*` preceded by punctuation (`：`, `。`, `；`, `）`, `)`, `”`) **fails to close** if followed immediately by a CJK character (Unicode Category `Lo`, which is neither whitespace nor punctuation), and an opening `**` or `*` followed by punctuation (`“`, `；`, `（`) **fails to open** if preceded immediately by a CJK character!

| Pattern | Correct (`✓` Safe Everywhere) | Broken (`✗` Fails in CommonMark / Colab / Pandoc) |
| :--- | :--- | :--- |
| Bold lead-in + colon | `- **左上角锚点**：从零开始的下标……` | `- **左上角锚点：**从零开始的下标……` |
| Bold exercise title + period | `1. [code] **手工设计卷积核**。设计几个卷积核。` | `1. [code] **手工设计卷积核。**设计几个卷积核。` |
| Bold term + parenthetical before CJK | `**Fréchet Inception 距离**（FID）衡量……` | `**Fréchet Inception 距离（FID）**衡量……` (renders literal `**`!) |
| Bold theorem header + parenthetical | `**命题**（基于 Rademacher 复杂度的一致收敛）。令……` | `**命题（基于 Rademacher 复杂度的一致收敛）**令……` (renders literal `**`!) |
| Punctuation before bold term | `逐点；**成对**损失……` | `逐点**；成对**损失……` (opening `**` before `；` fails!) |
| Quoted emphasized term | `“*卷积*”其实是互相关` | `*“卷积”*其实是互相关` (opening/closing fails!) |
| First-mention gloss | `*边缘图*（edge map）` | `*边缘图（edge map）*` |

*(Note on rendering: Chinese fonts lack true italics. `zh/strings.yml` sets `fonts.emphasis: "bold"`, which renders `*...*` cleanly in bold across HTML, PDFs, and Beamer via `fonts-emphasis.patch` without synthetic oblique shearing. Keep single `*...*` in Markdown where English uses `*...*`.)*

### 2.4 Cross-References and Citations (`xref.py` & Quarto Verified Matrix)

In `d2l-localization`, `zh/strings.yml` configures `xref.ch: "第 {n} 章"`, `xref.sec: "{n} 节"`, `quarto.crossref-fig-prefix: "图"`, `quarto.crossref-tbl-prefix: "表"`, and `quarto.crossref-eq-prefix: "式"`. Because Quarto and `fix_crossref_numbers.py` inject these five prefixes automatically across HTML, `xeCJK` PDF, Reveal.js, Beamer, and PowerPoint, **translators must NEVER write bare `第`, `章`, `节`, `小节`, `图`, `表`, `式`, `等式`, `方程`, or `公式` directly before `:numref:` or `:eqref:`** (doing so produced `如图图7.6.2所示` on [zh-v2.d2l.ai §7.6.2](https://zh-v2.d2l.ai/chapter_convolutional-modern/resnet.html) and `公式 式 5.3`; when naming a specific formula or inequality before `:eqref:`, place `:eqref:` inside full-width parentheses: ``Tweedie 公式（:eqref:`eq_tweedie`）``).

**Critical exception for `:exref:`:** `d2l-neu/tools/exercise_refs.py` expands ``:exref:`...` `` *before* Quarto into a **bare exercise number** (`4` or `[4](#ex_...)`), without reading `quarto.crossref-exr-title`. Therefore, **ALWAYS write `练习 ` before ``:exref:`...` ``**. In coordinated exercise lists (`Exercises 2 and 4`), write either ``练习 :exref:`ex_a` 和练习 :exref:`ex_b` `` (preferred whenever the pair stands as a clause subject) or ``练习 :exref:`ex_a`、:exref:`ex_b` 与 :exref:`ex_c` `` where a single leading `练习 ` unambiguously governs the coordinated numbers.

| Source Token | Chinese Prose Wrapper (`✓`) | Rendered Output | Forbidden (`✗`) |
| :--- | :--- | :--- | :--- |
| ``:numref:`chap_opt` `` | ``在 :numref:`chap_opt` 中`` | `在第 9 章中` | ``在第 :numref:`chap_opt` 章中`` |
| ``:numref:`sec_sgd` `` / `subsec_...` | ``在 :numref:`sec_sgd` 中`` / ``（见 :numref:`sec_sgd`）`` | `在 9.2 节中` / `（见 9.2 节）` | ``在第 :numref:`sec_sgd` 节中`` |
| ``:numref:`fig_corr` `` | ``如 :numref:`fig_corr` 所示`` | `如图 6.2.1 所示` | ``如图 :numref:`fig_corr` 所示`` |
| ``:numref:`tab_x` `` | ``见 :numref:`tab_x` `` | `见表 7.6.1` | ``见表 :numref:`tab_x` `` |
| ``:eqref:`eq_loss` `` | ``由 :eqref:`eq_loss` 可知`` / ``代入 :eqref:`eq_loss` `` | `由 式 3.1.5 可知` / `代入 式 3.1.5` | ``由公式 :eqref:`eq_loss` `` / ``式 :eqref:`eq_loss` `` |
| ``:exref:`ex_x` `` | ``（见练习 :exref:`ex_x`）`` | `（见练习 4）` (`exercise_refs.py` emits bare `4`!) | ``（见 :exref:`ex_x`）`` (renders `（见 4）`) |
| ``:cite:`He.2016` `` | ``残差连接 :cite:`He.2016`。`` (before `，` or `。`) | `残差连接 (He 等, 2016)。` | Placing `:cite:` after `。` |
| ``:citet:`He.2016` `` | ``:citet:`He.2016` 提出了……`` (no `等`, no bare `的` attached) | `He 等 (2016) 提出了……` | ``:citet:`He.2016` 等人`` |
| Slide `§{sec_sgd}` | `见 §{sec_sgd}` (copies `§{...}` range `§{sec_a}–§{num:sec_b}` verbatim) | `见 §9.2` | `:numref:` inside slides |
| Slide `§{num:chap_opt}` | `第 §{num:chap_opt} 章` (**only** `num:` prints a bare number!) | `第 9 章` | Bare `§{num:chap_opt}` without `第…章` |

- **Pandoc list-continuation hazard (`tools/lint_source.py`):** Inside `list_item` and `exercise` blocks, never wrap a continuation line so that `:numref:`, `:eqref:`, `(:numref:...)`, or `(:eqref:...)` stands at the start of a line before `.` or `)`: Pandoc parses `@sec-x.` or `(@sec-x)` at line start as an ordered-list marker and splits the item. Keep each paragraph/sub-item on a single line (§2.2) and always use full-width `（:eqref:...）` in Chinese prose.
- **Unnumbered front-matter references (`chap_preface`, `chap_installation`, `chap_notation`, `chap_introduction`):** Because unnumbered targets print their page title (`前言`, `安装`, `符号`, `引言`), prefer parenthetical ``（见 :numref:`chap_installation`）`` when ``在 :numref:`chap_installation` 中`` would sound abrupt.
- **Hand-written citations on slides:** Keep `(Luo et al., 2016)` in full-width parentheses `（Luo et al., 2016）` as in English.

### 2.5 Math, Code Spans, and Token Order in Sentences

- **Attach clarifying category nouns to bare symbols/identifiers where helpful:** `卷积核 $\mathbf{K}$`, `学习率 $\eta$`, ``张量 `X` ``.
- **Dimensions before nouns:** Include `的` in body prose (`一个 $2 \times 2$ 的卷积核`), and omit `的` on slides (`$2 \times 2$ 卷积核`).
- **Protected math containing English (`$i^{\textrm{th}}$`, `$\text{gap}_{\text{obs}}$`):** Copy every `$...$` token byte-for-byte (`TRANSLATING.md` §4). Write `$i^{\textrm{th}}$ 层` (do not prepend `第`, which would duplicate `-th`, and do not report it in `NOTES`).
- **Natural Chinese modifier-before-noun token reordering:** Chinese places relative/shape modifiers before the head noun (`"the kernel $\mathbf{K}$ of shape $h \times w$"` → `形状为 $h \times w$ 的卷积核 $\mathbf{K}$`). Keep the English token order when Chinese is equally natural; when keeping English order produces translationese, **reorder into idiomatic Chinese and list the block hash in `NOTES`** so `l10n apply` accepts the reorder warning cleanly (`4,973` math reorders and `534` code reorders across the 294-file book are natural Chinese word-order shifts).
- **Display equations (`$$...$$`):** End the preceding Chinese clause cleanly (`由下式给出：` or `满足` without punctuation where English has none) so no main verb dangles after `$$...$$`. Begin post-equation definitions with `其中 $n$ 表示……` (no comma after `其中` for short clauses; never start a post-equation paragraph with lone punctuation or a bare `（:numref:...）。`).
- **Break inline math chains on slides:** Because `.reveal .math.inline` sets `white-space: nowrap`, split multi-step inline chains across separate math spans (`$u = x^2$ $\to$ $y = 3u$`, not `$u = x^2 \to y = 3u$`).

## 3. Terminology Policy

### 3.1 Chinese Term vs. Retained English

**Decision: Use established Mainland Chinese technical terms everywhere they exist; retain original English capitalization for proper names of architectures, optimizers, datasets, hardware, software libraries, and acronyms; retain lowercase Latin only for the small set of standard untranslated ML tokens (`softmax`, `logit`, `im2col`, low-bit dtype tags). Never write casual 中英夹杂 (`计算 loss`, `加一个 layer`, `做 fine-tune`), and never invent Chinese calques for proper names (`Transformer` ✗ `变换器`/`变压器`, `Muon` ✗ `缪子优化器`, `Tensor Core` ✗ `张量核心`).**

| Category | Rule | Examples |
| :--- | :--- | :--- |
| Established Chinese ML/math terms | Always use the Chinese term | `张量`, `层`, `权重`, `偏置`, `损失函数`, `梯度下降`, `过拟合`, `正则化`, `词元`, `嵌入`, `预训练`, `微调`, `后训练`, `汇聚`, `规范化`, `注意力`, `智能体`, `策略`, `回报` |
| Proper names of architectures, methods, optimizers, datasets, metrics, hardware & acronyms | Keep exact English spelling/casing; **never add plural `-s`** (`CNNs` → `CNN`, `GPUs` → `GPU`, `Tensor Cores` → `Tensor Core`) | `Transformer`, `ResNet`, `ConvNeXt`, `ViT`, `BERT`, `GPT`, `Mamba`, `DeltaNet`, `Muon`, `Adam`, `AdamW`, `SwiGLU`, `RoPE`, `ALiBi`, `FlashAttention`, `PagedAttention`, `LoRA`, `QLoRA`, `DPO`, `GRPO`, `GPTQ`, `AWQ`, `SmoothQuant`, `MeanFlow`, `InfoNCE`, `adaLN-Zero`, `ImageNet`, `BLEU`, `FID`, `KID`, `GPU`, `HBM`, `SRAM`, `Tensor Core`, `NVLink` |
| Untranslated lowercase ML tokens & dtype formats | Keep lowercase Latin (code-formatted when naming an API dtype) | `softmax`, `logit` (singular in Chinese even for plural *logits*: `输出 logit` or `logit 值`), `im2col`, `` `bf16` ``, `` `fp16` ``, `` `fp8` ``, `` `tf32` ``, `NF4` |
| Proper name / acronym + Chinese head noun | Latin + 1 space + Chinese head noun (§2.2) | `Transformer 块`, `AdamW 优化器`, `ReLU 激活函数`, `softmax 回归`, `KV 缓存`, `GPU 显存`, `Toeplitz 矩阵`, `Xavier 初始化`, `Roofline 模型` |
| Acronym fidelity | Match the English surface: keep `CNN`/`SGD`/`MLP`/`LLM`/`MoE`/`MDP`/`ODE`/`SDE` where English writes the acronym; write out the Chinese term where English spells the words out | Slide `"Deep CNNs"` → `深层 CNN` (✗ `深层卷积神经网络`, which overflows slide width) |

### 3.2 Continuity with `zh-v2.d2l.ai` (`《动手学深度学习》`) and Harmonized Families

To honor the established voice of [zh-v2.d2l.ai](https://zh-v2.d2l.ai/) and [`d2l-ai/d2l-zh/TERMINOLOGY.md`](https://github.com/d2l-ai/d2l-zh/blob/master/TERMINOLOGY.md) (138 entries audited against all 294 files) while eliminating internal drift across the second edition, this edition locks the following canonical term families (while registering mainstream synonyms in `glossary/terms/zh-Hans.jsonl` `alternatives` so `l10n check` never raises false-positive warnings):

| Concept Family | Canonical Preferred (`zh-Hans`) | First-Mention Gloss & Mainstream Note | Rationale & `TERMINOLOGY.md` Alignment |
| :--- | :--- | :--- | :--- |
| **Pooling (`pooling`)** | **`汇聚`** (`汇聚层`, `最大汇聚`, `平均汇聚`, `全局平均汇聚`, `注意力汇聚`, `兴趣区域汇聚`) | Gloss at Ch. 6 intro as `*汇聚层*（pooling layer，亦称*池化层*）`; `池化` in `alternatives`. | Matches [`TERMINOLOGY.md`](https://github.com/d2l-ai/d2l-zh/blob/master/TERMINOLOGY.md), 周志华《机器学习》, CNCTST national standard, and Ch. 10 `注意力汇聚` (*attention pooling*). Never write `池运算`/`池操作`. |
| **Normalization (`normalization`) vs. Standardization** | **`规范化`** (`批量规范化`, `层规范化`, `组规范化`, `谱规范化`, `均方根层规范化（RMSNorm）`, `前置规范化（Pre-Norm）`, `后置规范化（Post-Norm）`) | Gloss at §7.3 intro as `*批量规范化*（batch normalization，常称*批量归一化*）`; `归一化` in `alternatives`. Reserve **`标准化`** strictly for zero-mean unit-variance $(x-\mu)/\sigma$ (including GRPO `组内标准化优势`), and keep **`归一化常数`** / **`配分函数`** and **`归一化流`** (*normalizing flow*) for probability integration to $1$. | Harmonizes [`TERMINOLOGY.md`](https://github.com/d2l-ai/d2l-zh/blob/master/TERMINOLOGY.md)'s split (`批量规范化` vs. `层归一化`) onto `规范化` across all neural layers ([zh-v2 §7.5](https://zh-v2.d2l.ai/chapter_convolutional-modern/batch-norm.html), [zh-v2 §10.7](https://zh-v2.d2l.ai/chapter_attention-mechanisms/transformer.html)). |
| **Dropout & Skip-gram** | **`暂退法`** (`暂退层`, `暂退概率`), **`跳元模型`** (`连续词袋` for CBOW) | Always gloss on first body use per page: `*暂退法*（dropout）`, `*跳元模型*（skip-gram）`. | Signature [zh-v2.d2l.ai](https://zh-v2.d2l.ai/) terms; enforce consistently so raw `dropout` or legacy `丢弃法` never leaks into prose or captions. |
| **Tokenization (`token`, `vocabulary`, `tokenizer`)** | **`词元`**, **`词表`**, **`词元化`**, **`分词器`** (NLP text/subword) / **`词元化器`** (byte-level or multimodal/visual) | `*词元*（token）`, `*分词器*（tokenizer，跨模态语境亦称*词元化器*）` | Modernizes `TERMINOLOGY.md`'s older `词元分析器` while keeping `词元` and `词表` 100% consistent across all chapters. |
| **Elementwise & Concatenation** | **`按元素`** (`按元素相乘`, paired with `按行`/`按列`); **`连结`** (`concatenate`) | `*连结*（concatenate，亦称拼接）`; `逐元素` and `拼接` in `alternatives`. | 100% consistent in [zh-v2 Notation](https://zh-v2.d2l.ai/chapter_notation/index.html) and Ch. 1–10; `连结` visually contrasts with topological **`连接`** (`残差连接`, `稠密连接`, `全连接`). Keep `拼接` only for RL `轨迹拼接` (*trajectory stitching*), `CutMix`, and piecewise splicing. |
| **Epoch (`epoch`)** | **`轮`** (`训练 10 轮`, `第 3 轮`, `每轮`) | Gloss once in Ch. 2/3 as `*轮*（epoch）`. | Concise, native measure word from `TERMINOLOGY.md` (avoid clumsy `迭代周期`). |
| **Feature map (`feature map`)** | **`特征图`** (CNN spatial tensor) | Reserve `特征映射` strictly for kernel maps $\phi(\mathbf{x})$ (Ch. 21/28). | Fixes [zh-v2.d2l.ai §6.2.6](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html)'s mid-section flip between `特征映射` and `特征图`. |
| **Lazy initialization (`LazyLinear`)** | **`延迟初始化`** | `*延迟初始化*（lazy initialization）` (`延后初始化` in `alternatives` for legacy *deferred*). | Matches modern PyTorch/JAX `Lazy*` semantics in Ch. 5. |
| **Image & Data augmentation** | **`图像增广`**, **`数据增广`** | `*图像增广*（image augmentation，亦称图像增强）` | Matches [`TERMINOLOGY.md`](https://github.com/d2l-ai/d2l-zh/blob/master/TERMINOLOGY.md) and [zh-v2 §13.1](https://zh-v2.d2l.ai/chapter_computer-vision/image-augmentation.html) (`0` `数据增强` leaks). |
| **Representation, MLE & Masked LM** | **`表示学习`** (never `表征学习`), **`最大似然`** (`最大似然估计`, never `极大似然`), **`掩蔽语言模型`** (never `掩码语言模型` or `遮蔽语言模型`), **`分层 softmax`** (never `层序 softmax`), **`挂钟时间`** (never `墙钟时间`) | Gloss once on defining page (`*掩蔽语言模型*（masked language model，MLM）`). | Eliminates cross-chapter synonym drift (including `掩码语言模型` in discrete diffusion and `墙钟时间` in cloud tools). |

### 3.3 Bilingual Glosses (`*术语*（english）`): Block-Kind Hygiene & Deduplication

**Decision: Add the bare lowercase English term in full-width parentheses immediately after the Chinese term (outside `*...*` / `**...**`) at most ONCE per `.md` file in body prose—and NEVER in headings, slide titles, kickers, figure/table captions, or table cells.**

1. **Block-kind permission matrix:**
   - **Allowed (`paragraph`, `list_item` exposition, `tab_note` introducing a framework-specific concept):** At most **once per `.md` file** at the first substantive body mention (`*有限差分*（finite difference）`). If a term first appears in a `#`/`##`/`###` heading, keep the heading pure Chinese (`## 跳元模型`, `## 字节对编码`, `### 注意`—stripping legacy `d2l-zh` heading glosses) and place the parenthetical gloss at its first mention in the body paragraph below!
   - **Strictly forbidden (`heading`, `slide_title`, `kicker`, `caption`, `table_row`):** Never add unprompted English parenthetical glosses (`✗ ## 跳元模型（Skip-Gram）`, `✗ title="第 1 步：注意对齐（Attend）"`, `✗ | 全归约（allreduce） |`, `✗ ![双月分布（two-moons）...]`). Keep Latin acronyms or dataset tags in headings/titles/tables **only** when the English source explicitly writes them (`## 来自 Transformer 的双向编码器表示（BERT）`, `## 单发多框检测（SSD）`, `` **`TinyLM`（WikiText-103）** ``).
   - **Restricted (`slide_text`, `exercise`):** Omit English glosses in slide bullets and exercises whenever the term was already introduced in the section body (`✗ - **未规范化类别分数（logit）**：…` → `✓ - **未规范化类别分数（logit）**` only if `logit` is the retained term; never `- **软阈值化（soft-thresholding）**` on slides). Allow a bare lowercase gloss in `exercise` **only** when an exercise itself coins an italicized concept absent from the main text (`*softmax 汇聚*（softmax pooling）`).
2. **Intra-file deduplication & casing rules:**
   - **Once per file, never twice:** Before adding `（term）`, scan the entire `.md` file; never repeat `（score）`, `（reflow）`, `（dropout）`, or `（layer normalization）` in later subsections of the same file.
   - **Lowercase common nouns, bare English (no language label):** Write `（image augmentation）`, never Title Case `（Image Augmentation）` and never `（英文：image augmentation）` (`protect.py` `GLOSS_LABEL_RE` flags language labels). Preserve capitalization only for proper nouns and acronyms (`（Markov decision process，MDP）`, `（RoPE）`).
   - **Zero nested parentheses:** Never write `（…（…）…）`. Inside an existing parenthetical, separate the English gloss with a full-width comma or semicolon: `"a border of zeros (*padding*)"` → `补上一圈零（*填充*，padding）`.
3. **Do NOT gloss:** Terms already retained in English (`Transformer`, `softmax`, `logit`, `FlashAttention`), elementary math/CS vocabulary (`函数`, `矩阵`, `向量`, `导数`, `概率`, `均值`, `方差`, `数组`), or passing mentions.

## 4. Numbers, Measure Words, Units, and Mathematical Orders

**Decision: Preserve Arabic digits where English uses digits and Chinese numerals where English spells counts out; preserve `.` decimals and `,` thousands separators (`10,000`) as in the English source; convert English verbal `million`/`billion`/`trillion` to `万`/`亿`/`万亿`.**
Reason: `tools/l10n/protect.py` (`check.thousands: keep`) checks Arabic numerals directly against the English block, and figures/code outputs display `0.5` and `10,000`.

| Construct | Rule | Example |
| :--- | :--- | :--- |
| Digits vs. spelled-out counts | Match English. Use `两` before measure words (`两个隐藏层`) and `二` in ordinals/math compounds (`第二轮`, `二维`, `二元`, `二阶`). | `"two hidden layers"` → `两个隐藏层` ; `"(5 parameters)"` → `（5 个参数）` |
| Fixed dimensional/order compounds | Always Chinese numerals in prose compounds (`一维`, `二维`, `三维`, `四维`, `一阶近似`, `二阶导数`, `二次收敛`), except on compact slides/tables where `1D`/`2D`/`3D`/`4D` may stay if space-constrained (`二维互相关` preferred when it fits). Counted tensor/Markov/solver orders with digits or symbols take `阶`: `$k$ 阶张量`, `4 阶张量`. | `"2D cross-correlation"` → `二维互相关` ; `"4th-order tensor"` → `4 阶张量` |
| Decimals & thousands | Copy `0.5`, `10,000`, `200,704` unchanged. | `"10,000 images"` → `10,000 张图像` |
| Verbal `million` / `billion` / `trillion` | Convert to `万` / `亿` / `万亿` without commas (`1 million` = `100 万`, `1 billion` = `10 亿`, `1 trillion` = `1 万亿`; never `兆`, which means $10^6$ in Mainland SI). Because digits change (`1.5` → `15`), **list the block hash in `NOTES`** to acknowledge `l10n check`'s number warning. | `"3 million parameters"` → `300 万个参数` ; `"1.5 billion tokens"` → `15 亿个词元` |
| Percentages & percentage points | Half-width `%` attached to the number (`92.3%`); `"percentage points"` → `个百分点`. | `"0.9 percentage points"` → `0.9 个百分点` |
| Units | Keep international unit symbols with 1 space (`24 GiB`, `5 ms`, `300 GB/s`, `312 TFLOPS`, `2.1 nat/byte`); translate spelled-out time words (`秒`, `分钟`, `小时`, `天`, `年`). | `"3 hours"` → `3 小时` ; `24 GiB` (✗ `24 吉字节`) |
| Numeric ranges | Use full-width wave dash `～` (`U+FF5E`, unspaced) in prose, repeating `%` and `万`/`亿` on both ends per GB/T 15835 (`45%～50%`, `10 万～20 万`). Use en dash `–` for year/page spans (`2017–2026 年`). **Never** use LaTeX `$\sim$` for ranges ($\sim$ means "distributed as"). | `"40–55"` → `40～55` ; `"87–90%"` → `87%～90%` |
| Multipliers & reductions | `"N× larger / as large"` → `是……的 N 倍` or `为原来的 N 倍`; speedups: `速度约为原来的 2 倍` (or `快约 1 倍`—avoid ambiguous bare `快 2 倍` in prose; keep `快 2×` or `2× 加速` on slides/tables). **Never write `减少/缩小 N 倍`**: `"4× smaller"` → `缩小到原来的四分之一` / `减小为原来的 1/4` (`2× smaller` → `减半`). | `"cuts the standard error in half"` → `将标准误减半` |
| Approximations & ordinals | `约` or `大约` before the number (never `约……左右` together); `"an order of magnitude"` → `一个数量级`; ordinals: `第` + numeral + measure word (`第三轮`, `第 3 层`). | `"roughly 90%"` → `约 90%` |

**Standard Measure Words:**
- `个`: `参数`, `超参数`, `样本`, `词元`, `通道`, `卷积核`, `隐藏单元`, `头` (`8 个注意力头`), `专家` (`8 个专家`), `元素`, `位置`, `批量`, `模型`, `类别`, `GPU` (`8 个 GPU` or `8 张 GPU`).
- `层`: network depth (`3 层网络`, `$L$ 层`), vs. `个` when referring to layer objects (`两个隐藏层`, `一个卷积层`).
- `张`: `图像`, `图片`, `照片`, `表`, `幻灯片`, `显卡` (do not mix `张` and `幅` on the same page).
- `轮` (*epochs*), `步` (*time/optimization steps*: `1,000 步`), `次` (*iterations, runs, evaluations, passes*: `10 次迭代`, `200 次独立运行`).
- `维` (`$d$ 维`), `阶` (`二阶`, `$k$ 阶`), `倍` (`4 倍`), `位` (`32 位浮点数`, `8 位无符号整数`), `行` / `列`, `项` (sum/loss terms: `交叉项`, `惩罚项`—never `术语`!), `组`, `对` (`输入–输出对`), `条` (`曲线`, `路径`, `序列`, `规则`), `篇` (`论文`, `文档`), `段` (`文本`, `代码`).

## 5. Proper Names and Eponymous Terms

1. **Models, libraries, datasets, organizations, courses, hardware, benchmarks:** Keep exact English (`Fashion-MNIST`, `RTX 4090`, `Hugging Face`, `Stanford CS231n` — ✗ `斯坦福 CS231n`). Exception: pedagogical toy datasets coined by D2L keep their established [zh-v2.d2l.ai](https://zh-v2.d2l.ai/) names (`时光机器数据集` / `《时光机器》` for *The Time Machine*—never `《时间机器》`, `香蕉检测数据集` for *Banana Detection*, `热狗数据集` for *Hot Dog Recognition*).
2. **People's names in running prose and citations:** Keep Latin script as in the English source, with no honorifics (`教授`, `博士`, `先生`), and **never guess Chinese characters back from romanized names** (`Kaiming He`, `Yann LeCun`, `Srivastava` stay in Latin, avoiding awkward `斯里瓦斯塔瓦等人` in [zh-v2.d2l.ai §4.6.2](https://zh-v2.d2l.ai/chapter_multilayer-perceptrons/dropout.html) and matching `:citet:` output). Even classical names in prose sentences (`Gauss`, `Bayes`, `Fisher`, `Neyman`) stay Latin in running narrative (`Gauss 把最小二乘法建立在概率论基础上`), using Chinese transliterations strictly inside established eponymous mathematical terms below.
3. **Two-Tier Rule for Eponymous Terms:**
   - **Tier 1 — Classical mathematical/statistical household names (transliterated inside terms, joined by unspaced en dash `–` when paired):**
     `高斯` (`高斯分布`, `高斯过程`, `高斯核`), `贝叶斯` (`贝叶斯定理` — never `Bayes定理`, `朴素贝叶斯`), `马尔可夫` (`马尔可夫链`, `马尔可夫决策过程`, `马尔可夫不等式`), `拉格朗日` (`拉格朗日函数`, `拉格朗日乘子`; note Ch. 22 `Lagrange 余项` in `alternatives`), `牛顿` (`牛顿法`, `拟牛顿法`), `泰勒` (`泰勒展开`), `伯努利` (`伯努利分布`), `泊松` (`泊松分布`), `欧拉` (`欧拉法`, `辛欧拉法`), `傅里叶` (`傅里叶变换`), `拉普拉斯` (`拉普拉斯分布`, `拉普拉斯平滑`), `欧几里得` (`欧几里得距离`, `欧氏距离`), `香农` (`香农熵`), `玻尔兹曼` (`玻尔兹曼分布`), `朗之万` (`朗之万动力学`), `雅可比` (`雅可比矩阵`, `雅可比向量积`), `海森` (`海森矩阵`; `黑塞矩阵` in `alternatives`), `利普希茨` (`利普希茨连续`, `利普希茨常数`), `贝尔曼` (`贝尔曼方程`, `贝尔曼最优方程`), `蒙特卡罗` (`蒙特卡罗估计`, `哈密顿蒙特卡罗`; `蒙特卡洛` in `alternatives`), `费希尔` (`费希尔信息矩阵`), `柯西–施瓦茨不等式`, `克拉美–罗下界`, `霍夫丁不等式`, `伯恩斯坦不等式`, `切比雪夫不等式`, `麦克迪尔米德不等式`, `福克–普朗克方程`, `龙格–库塔法`, `里卡蒂递推` (*Riccati recursion*), `薛定谔桥` (*Schrödinger bridge*), `汤普森采样` (*Thompson sampling*), `卡鲁什–库恩–塔克条件` (`KKT 条件`), `格拉姆矩阵` (`Gram 矩阵`), `齐普夫定律`.
   - **East Asian names inside mathematical terms (kanji/hanzi restored):** `伊藤积分` / `伊藤引理` / `伊藤随机微分方程` (*Itô*), `欧拉–丸山格式` (*Euler–Maruyama* — never `马鲁亚马`).
   - **Tier 2 — Matrix products/norms, modern ML/DL methods, and 3-author or recent theorems (keep Latin + 1 space before Chinese head noun):**
     `Jensen 不等式` (**locked across all chapters—never `詹森不等式` or `琴生不等式`**), `Frobenius 范数`, `Hadamard 积`, `Kronecker 积`, `Cholesky 分解`, `Moore–Penrose 伪逆`, `Schur 补`, `Rayleigh 商`, `Toeplitz 矩阵`, `Krylov 子空间`, `Rademacher 复杂度`, `Wasserstein 距离` (`$2$-Wasserstein 距离`, `Wasserstein 梯度流`), `Fisher 散度`, `Pinsker 不等式`, `Welch 界`, `Fermat 引理`, `Rolle 定理`, `Nesterov 加速梯度` (`Nesterov 动量`), `Huber 损失`, `Tikhonov 正则化`, `Xavier 初始化`, `He 初始化` (`Kaiming 初始化`), `Nadaraya–Watson 核回归`, `Bahdanau 注意力`, `Luong 注意力`, `Newton–Schulz 迭代`, `Tweedie 公式`, `Stein 引理` / `Stein 悖论` / `核化 Stein 差异`, `Ornstein–Uhlenbeck 过程`, `McNemar 检验`, `Welch t 检验`, `Bonferroni 校正`, `Benjamini–Hochberg 过程`, `Wald 区间`, `Student t 分布` (`t 分布`), `Eckart–Young–Mirsky 定理`, `Gershgorin 圆盘定理`, `Marchenko–Pastur 定律`, `Benamou–Brenier 定理`, `Donsker–Varadhan 表示`, `Barber–Agakov 下界`, `Ville 不等式`, `Polyak–Łojasiewicz（PL）不等式`, `Woodbury 恒等式`, `Sherman–Morrison 公式`, `Slater 条件`, `Armijo 条件`, `Polyak 平均`.
4. **Book title & mathematical environments:** Keep *Dive into Deep Learning* in English where citing the English edition (or `《动手学深度学习》` on the Chinese landing page/chrome); `"this book"` → `本书` (distinguishing `分篇` *part*, `章` *chapter*, and `节` *section*). Format bold inline theorem-like headers with the period or parenthetical **outside** `**...**` (§2.3): `**定理**。`, `**命题**（名称）。`, `**引理**。`, `**推论**。`, `**定义**。`, `**证明**。`, `**注**。`, `**例**。`.

## 6. Block Kinds, Slides (`<= 720 px`), Captions, Exercises, and Callouts

Every deck in `d2l-neu` builds Reveal.js HTML, editable PowerPoint (`pptx-scripts.patch` measures East Asian Wide glyphs at full CJK width with 1.45×/1.6× line pitch), and XeLaTeX Beamer PDFs, gated at `scrollHeight <= 720 px`.

| Block `kind` | Formatting & Density Rule | Example |
| :--- | :--- | :--- |
| `heading` | Concise noun phrase or verb–object phrase (`训练`, `从零开始实现`, `简洁实现`); no trailing `。`, **no English gloss** (§3.3), no leading `一个`/`一种` (§1.2), no stacked `的`. Questions keep `？`. Avoid 1-character headings (`"The Layer"` → `网络层设计` or `层的定义`, never bare `层`). Preserve trailing `{.unnumbered}` attributes verbatim with 1 preceding ASCII space. | `"Convolutions for Images"` → `图像卷积` ; `"A Motivating Example"` → `引导示例` (✗ `一个引导示例`) |
| `caption` | Body register without `我们`/`你` and **no English gloss**; keep `(a)`, `(b)` panel markers; end with `。` iff the English caption ends with `.`. **CRITICAL Quarto table-caption prefix:** When an English table caption starts with `: Caption…`, **keep the leading ASCII colon + single ASCII space `: ` verbatim** (`: 按数量级划分的数据集……`, NEVER `:按……` without space and NEVER full-width `：`). | `": Three steepest-descent geometries."` → `: 三种范数几何下的最速下降。` (✗ `:三种……`) |
| `slide_title` & `kicker` | Crisp noun/action phrase **≤ 18–20 CJK chars**; no trailing `。`, **no added English gloss**. Follow the fixed recurring table in §9.2 (`"Concept Check: X"` / `"Concept Check — X"` → `概念自测：X`, `"Summary & Key Takeaways"` → `小结与核心要点`, `"Summary: X"` → `小结：X`, `"<Title> (cont.)"` → `<标题>（续）`, `"<Title> (answers)"` → `<标题>（答案）`). Render `"A vs. B"` as `A 与 B` (or `A 对比 B`) and `"&"` as `与`. Copy `verbatim` cover kickers `[Dive into Deep Learning · §N.M]{.kicker}` unchanged (`gen_slides.py` localizes them). | `title="Concept Check — Padding"` → `title="概念自测：填充"` ; `title="Backpropagation (cont.)"` → `title="反向传播（续）"` |
| `slide_text` | Compact statements; drop `我们`, `你`, English glosses, and dispensable `的`/`一个`/`了`; match 1-line English bullets in 1 line (**≤ 24–28 CJK-equiv. chars/line** full-width slide; **≤ 13–15 CJK-equiv. chars/line** inside `::: {.cols}` two-column slides); end with `。` iff the English bullet ends with `.`. Place bold lead-in `：` and `（）` **outside** `**...**` (`- **学习与手工设计**：…`). | `"- **Absorbing the bias:** Appending a ones column reduces the affine map to a single matrix product."` → `- **吸收偏置项**：附加全 1 列可将仿射映射简化为单次矩阵乘法。` |
| `exercise` | Bare imperative without `请` (`证明`, `推导`, `实现`, `计算`, `比较`, `说明`, `验证`); direct questions end with `？`; use `你` where English writes `"you"`; omit English glosses for terms already in the section body (§3.3). Keep `[code]`, `[extended]`, `●` / `●●`, and indented `:exlabel:` unchanged; place `。` outside bold exercise titles (`1. [code] **收缩样本均值**。…`). Render `"Hint:"` / `"Hint for (b):"` as `提示：` / `（b）的提示：` and `"Adapted from…"` as `改编自……`. | `"1. [code] **Shrinking the sample mean.** Extend the simulation…"` → `1. [code] **收缩样本均值**。将正文中的模拟扩展到……` |
| `tab_note` | Body register describing **only** that tab's framework; never compare frameworks (`GEMINI.md` Rule 1); keep API names in inline code. | `"In PyTorch, this method is called permute."` → ``在 PyTorch 中，该方法称为 `permute`。`` |
| `note` / `div_title` | Match surrounding register. Fixed callout labels (`zh/strings.yml`): `**Note:**` → `**注记**：`, `**Caution:**` → `**注意**：`, `**Important:**` → `**重要**：`, `**Warning:**` → `**警告**：`, `**Tip:**` → `**技巧**：` (**never `提示`**, which collides with LLM *prompt* and exercise *Hint*!), `**Answers:**` → `**答案**：`. | `Tip: Exploring Framework APIs.` → `技巧：探索框架 API。` |
| `table_row` | Concise noun phrases; **no added English glosses** (`全归约`, not `全归约（allreduce）`, unless the table explicitly maps bilingual/API names); preserve pipe (`&#124;`) cell count (`protect.py` hard error) and format numbers/units per §4. | `Training time` / `24 GiB` → `训练时间` / `24 GiB` |

## 7. Known Pitfalls, Sense Disambiguations, and `zh-v2.d2l.ai` Errata

### 7.1 Polysemous English Terms (Sense-by-Sense Mandatory Mappings)

| English | Sense → Mandatory Chinese | Never Write (`✗` Collision / Mistranslation) |
| :--- | :--- | :--- |
| **accuracy / precision / recall** | Classification accuracy → `准确率`; positive predictive value → `精确率` (`查准率` in `alternatives`); sensitivity/TPR → `召回率` (`查全率`); floating-point numeric precision → `精度` (`单精度`, `半精度`, `混合精度`, `低精度训练`) | Bare `精度` for classification accuracy or precision |
| **activation** | Layer output values → `激活值` (`活性值` in `alternatives`); nonlinear function → `激活函数`; `"3 nonlinear activations"` (counting operations) → `3 次非线性激活` (note in `NOTES` if `glossary.py` warns) | `激活值` for the function; `激活参数` confusion (`active parameters` in MoE → `激活参数量` / `活跃参数`) |
| **attention pooling vs. attention sink** | Nadaraya–Watson / Ch. 10 weighted value aggregation → `注意力汇聚`; Ch. 11 KV-cache initial-token sink → **`注意力汇点`** | `注意力汇聚` for *attention sink* (fatal Ch. 10/11 collision!); `注意力水槽` |
| **bias** | Layer intercept $b$ → `偏置`; estimator $\mathbb{E}[\hat\theta]-\theta$ → `偏差` (`无偏`, `偏差–方差分解`); architectural assumption → `归纳偏置`; social/dataset → `偏见` | `偏差` for layer $b$; `偏见` for statistical bias |
| **bootstrap / bootstrapping** | Statistical resampling (Ch. 24 / planned Ch. 36) → **`自助法`** (`自助重采样`); RL TD target update from an estimate (Ch. 14) → **`自举`** | Mixing `自助法` and `自举` |
| **bound (`*-bound` systems)** | Roofline hardware bottlenecks (Ch. 13 / Ch. 27): `compute-bound` → **`计算受限`**, `memory-bandwidth-bound` → **`访存带宽受限`** (`访存受限`), `overhead-bound` → **`开销受限`**, `latency-bound` → **`延迟受限`**; mathematical inequality → `上界` / `下界` (`并集界` for *union bound*) | `计算绑定` / `内存绑定` (`绑定` = CPU core affinity); `联盟` for *union bound* |
| **checkpointing** | Saving weights to disk → `检查点` (`保存检查点`); backward-pass activation recomputation (Ch. 13, Ch. 22) → **`激活检查点`** (`激活重计算` / `梯度检查点`) | `模型检查点` for activation recomputation |
| **critic vs. discriminator** | Actor–Critic RL value network (Ch. 15) → `评论员` / `价值评估器` (`演员–评论员`, *Actor–Critic*); WGAN / IPM unconstrained real-valued network (Ch. 16) → **`评判器`**; binary real/fake classifier → **`判别器`** | Calling WGAN's unconstrained critic `判别器` |
| **dense** | `dense layer` → `全连接层` (or `稠密层`); `dense matrix / retrieval / block` → `稠密矩阵` / `稠密检索` / `稠密块` | `密集层` in formal definitions |
| **downsample vs. subsample** | Spatial/temporal resolution reduction (CNN/audio) → **`下采样`**; frequent-word / dataset random subsampling (NLP/statistics) → **`子采样`** | Collapsing both into `下采样` ([zh-v2.d2l.ai §14.3.2](https://zh-v2.d2l.ai/chapter_natural-language-processing-pretraining/word-embedding-dataset.html) bug) |
| **edge vs. border vs. boundary** | Image intensity discontinuity → `边缘` (`边缘检测`, `边缘图`); graph edge → `边`; outer image frame → `图像边界` (`填充一圈零`); classification surface → `决策边界` | `边` for image edges; `边缘` for decision boundary |
| **eigenvector vs. feature vector** | Both are `特征向量` in Chinese! On any page where both appear, gloss both on first use and disambiguate explicitly as `矩阵的特征向量` vs. `样本的特征向量` | Unexplained collision in PCA/spectral ML sections |
| **entry / element / component / term / unit** | Tensor/matrix entry → `元素`; vector coordinate → `分量` (or `元素`); algebraic sum/loss term → `项` (`交叉项`, `正则化项`); neural unit → `单元` (`隐藏单元`) | `条目`/`入口` for matrix entry; `术语` for algebraic *term*! |
| **error vs. mistake / bug** | Quantitative discrepancy → `误差` (`训练误差`, `泛化误差`, `标准误` for *standard error*, `均方误差`); classification error rate → `错误率`; Type I / II error → `第一类错误` / `第二类错误`; code exception/bug → `错误` / `缺陷` | `标准误差` where statistical *standard error* (`标准误`, `se`) is contrasted with population SD (`标准差`) |
| **example / sample / instance** | Dataset observation → `样本` (`训练样本`, modernizing `TERMINOLOGY.md`'s `样例`/`数据示例`); `"for example"` → `例如`; worked pedagogical example → `例子` / `示例`; OOP object → `实例`; random draw verb → `采样` or `抽取` (exception: fixed statistical noun `抽样分布` *sampling distribution*, `抽样误差` *sampling error*) | `取样`; `样本分布` for *sampling distribution* (`抽样分布`!); `绘制` for random variable *draw*! |
| **feature** | ML input/learned representation → `特征` (`特征图`, `特征向量`, `特征工程`); software capability → `功能` / `特性` | `功能` for ML features ([zh-v2.d2l.ai §11.7](https://zh-v2.d2l.ai/chapter_optimization/adagrad.html) bug) |
| **goodput vs. throughput** | Raw tokens/examples per second → `吞吐量`; useful fault-free / SLO-compliant throughput (Ch. 27 `model-serving.md`) → **`有效吞吐量`** (`goodput`) | `好吞吐量` or bare `吞吐量` |
| **hidden vs. latent** | Network layer/RNN state → `隐藏层`, `隐藏状态` (`隐状态`), `隐藏单元`; probabilistic unobserved variable/space (EM, VAE, LDM, MLA) → **`潜在`** (`潜在变量`, `潜在空间`, `潜在扩散模型`, `多头潜在注意力`) | Collapsing `latent` and `hidden` on pages contrasting both |
| **inference** | Running a trained model (Ch. 5, Ch. 13, Ch. 27) → **`推理`** (`推理延迟`, `投机解码`); statistical/Bayesian/causal/NLI reasoning (Ch. 19, Ch. 24, Ch. 28) → **`推断`** (`统计推断`, `贝叶斯推断`, `变分推断`, `自然语言推断`); shape auto-deduction → `自动推断` | `自然语言推理` (D2L locks `自然语言推断`); `贝叶斯推理` |
| **kernel** | Convolution → `卷积核` (`核大小`); kernel methods / GP covariance → `核函数`, `核矩阵`, `核技巧`; Markov transition → `转移核`; GPU / CUDA / OS execution code → **`内核`** (`CUDA 内核`, `内核融合` / `算子融合`, `内核启动`); linear-map null space → `核` (`零空间`) | `内核` for convolution kernel ([zh-v2.d2l.ai §6.2.1](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html) bug); `核函数启动` for GPU *kernel launch* |
| **loss / cost / objective / risk** | Four distinct terms: `损失` (`损失函数`), `代价` (`代价函数`; hardware/cloud financial expense → `成本`, e.g., `推理成本`), `目标函数`, `风险` (`经验风险`, `结构风险`) | Merging `损失`, `代价`, and `风险` |
| **memory** | Host CPU RAM → `内存` (`主存`, `锁页内存` *pinned memory*, `统一内存` *unified memory*); GPU device memory → `显存` (`高带宽显存 HBM`, `显存占用`); recurrent/cognitive memory → `记忆` (`记忆元` in LSTM, `长短期记忆网络`) | `记忆体` (Taiwan usage); bare `显存` for *memory footprint* (`显存占用`) |
| **off-policy vs. offline RL** | `on-policy` / `off-policy` → **`同轨策略`** / **`异轨策略`** (`同策略` / `异策略` in `alternatives`); `offline RL` (Ch. 15) → **`离线强化学习`** | `离线策略` for *off-policy* (collides head-on with `离线强化学习`!) |
| **patch** | Image/spacetime ViT/DiT token region → **`图像块`** (subsequent short reference in the same paragraph: `块`, `分块化` for *patchify*); code diff → `补丁` | `补丁` for ViT *image patch* |
| **preconditioning vs. preprocessing** | Matrix/gradient curvature rescaling (Ch. 9, Ch. 23) → **`预条件`** / **`预条件子`** (*preconditioner*); data cleaning/feature preparation → **`预处理`** (`数据预处理`) | `预处理` / `预处理器` for *preconditioning* ([zh-v2.d2l.ai Ch. 11](https://zh-v2.d2l.ai/chapter_optimization/adam.html) bug) |
| **prefill & decode** | LLM serving prompt pass → **`预填充`** (`分块预填充` *chunked prefill*, `预填充–解码分离` *PD disaggregation*); autoregressive token generation → **`解码`** | `预填` or leaving `prefill` untranslated in prose |
| **return / recall / state (verbs/adjectives)** | RL discounted sum → `回报` (`未来回报` for *reward-to-go*), function output → `返回` / `返回值`; `"recall that"` → `回想一下` / `回顾`; `"state of the art"` → `最先进的` / `当前最优的`; stochastic `"stationary"` → **`平稳`** (never `静止`!) | `回报` for Python `returns`; `州` for `state`; `静止` for stationary process |
| **ridge point (Roofline)** | Roofline knee $I^* = P/\beta$ (Ch. 13.1) → **`屋脊拐点`** (short `拐点`, paired with `Roofline 模型` and `算术强度` *arithmetic intensity*) | `岭点` (confuses with ridge regression `岭回归`) |
| **score / score function** | Stein/Hyvärinen density gradient $\nabla_{\mathbf{x}}\log p(\mathbf{x})$ (Ch. 17, Ch. 25–26) → **`分数函数`** (`去噪分数匹配`, `显式/隐式/切片分数匹配`); Fisher likelihood gradient $\nabla_\theta \log p_\theta$ (Ch. 14, Ch. 24) → **`计分函数`** (`得分函数` in `alternatives`); attention compatibility $a(\mathbf{q},\mathbf{k})$ (Ch. 10) → **`注意力评分函数`** / **`注意力分数`**; benchmark metric → `分数` (`BLEU 分数`, `F1 分数`) | Mixing `得分` and `分数` randomly within one chapter |
| **sharding vs. slicing vs. partition** | Distributed state partitioning (ZeRO/FSDP, Ch. 13, Ch. 27) → **`分片`** (`完全分片数据并行`); tensor indexing `X[1:3]` → **`切片`**; statistical `partition function` $Z(\theta)$ → **`配分函数`** (`对数配分函数` *log-partition function*) | `切片` for sharding; `分区函数` / `分割函数` for *partition function* |
| **smooth vs. smoothing** | Differentiability / Lipschitz gradient curvature (`$L$-smooth`, Ch. 23) → **`光滑`** (`$L$-光滑`, `$(L_0,L_1)$-松弛光滑性`); statistical averaging/regularization (`label smoothing`, `Laplace smoothing`) → **`平滑`** (`标签平滑`, `拉普拉斯平滑`) | Mixing `光滑` and `平滑` in optimization proofs |
| **step size vs. stride vs. learning rate** | Optimization step length → `步长`; convolution/pooling slide interval → `步幅`; gradient multiplier $\eta$ → `学习率` | `步长` for convolution *stride* |
| **total variation (`TV`)** | Probability & information-theory distribution metric $\mathrm{TV}(P, Q)$ (Ch. 16, Ch. 24–25) → **`全变差`** (`全变差距离`); image-processing Rudin–Osher–Fatemi spatial pixel-difference penalty (Ch. 20 `neural-style.md`, matching [zh-v2 §13.12](https://zh-v2.d2l.ai/chapter_computer-vision/neural-style.html)) → **`全变分损失`** / **`全变分去噪`** | Calling probability $\mathrm{TV}(P,Q)$ `全变分` or rewriting image `全变分去噪` to `全变差去噪` |
| **translation** | Spatial shift (Ch. 6) → **`平移`** (`平移不变性`, `平移等变性`); natural language (Ch. 8/10) → **`翻译`** (`机器翻译`) | `翻译不变性` |
| **value** | RL state/action value → `价值` (`状态价值函数`, `动作价值函数`); attention $\mathbf{V}$ or scalar quantity → `值` (`取值`) | `价值` for attention $\mathbf{V}$ |

### 7.2 Anti-Translationese Patterns

| English Calque Trap | Idiomatic Chinese Replacement | Example |
| :--- | :--- | :--- |
| `"Note that"`, `"It is worth noting that"` every paragraph | Drop it, or write `注意，……` (`需要注意的是` at most once per page; never `请注意`) | `"Notice that the output shrinks slightly."` → `注意，输出沿每个轴都略有缩小。` |
| Inanimate subject + `"tells us"`, `"allows us to"` | `由此可见`, `这说明`, `借此我们可以`, `从而能够` | ✗ `这个结果告诉我们深度是有帮助的。` → ✓ `由此可见，增加深度确实有效。` |
| Overused `"based on"` → `基于` | `根据`, `利用`, `按`, `以……为基础` | `"implement Conv2D based on corr2d"` → ``基于 `corr2d` 实现二维卷积层`` or ``利用 `corr2d` 构造……`` |
| `"in terms of"` | `用……表示`, `就……而言`, `按……度量` | `"express … in terms of $\mathbf{Y}$"` → `用 $\mathbf{Y}$ 表示……` |
| `"respectively"` at clause end | Place `分别` **before** the verb or predicate | `"heights and widths are $h$ and $w$, respectively"` → `高度和宽度分别为 $h$ 和 $w$` |
| `"one of the most widely used…"` | `最常用的……之一` | `最常用的优化器之一` |
| `"for 10 epochs"` | `训练 10 轮` | ✗ `为 10 个轮训练` |
| `"telescoping sum"` | `裂项相消` (`裂项相消求和`) | ✗ `望远镜求和` / `望远镜抵消` |
| English idioms translated literally | Translate the technical meaning | `"from scratch"` → `从零开始` ; `"just in time"` → `按需讲授` / `恰逢其时` (✗ `在非常时刻`) ; `"under the hood"` → `在底层` / `在内部` ; `"out of the box"` → `开箱即用` ; `"rule of thumb"` → `经验法则` ; `"sanity check"` → `合理性检查` ; `"cherry-picking"` → `挑拣有利结果` ; `"workhorse"` → `主力方法` / `常用工具` |

### 7.3 Twenty-Five Verifiable Bugs in `zh-v2.d2l.ai` (`d2l-ai/d2l-zh`) Never to Copy Forward

When consulting [zh-v2.d2l.ai](https://zh-v2.d2l.ai/) (`d2l-ai/d2l-zh`) or `d2l_zh_aligned_pairs.json.xz` (`st: "B"` flags) for parallel phrasing, **never** carry over these 25 corpus-verified Stratum B defects:

1. [Notation](https://zh-v2.d2l.ai/chapter_notation/index.html): `‖⋅‖_p : ： L_p 正则` → must be **`$L_p$ 范数`** (not `正则`).
2. [§1.3.1.2](https://zh-v2.d2l.ai/chapter_introduction/index.html): `二项分类` / `多项分类` → must be **`二元分类`** / **`多类分类`**.
3. [§1.3.4](https://zh-v2.d2l.ai/chapter_introduction/index.html): `学分分配（credit assignment）` → must be **`信用分配`** (or `信度分配`).
4. [§2.6.2](https://zh-v2.d2l.ai/chapter_preliminaries/probability.html): `Bayes定理` mixed with `贝叶斯定理` → always **`贝叶斯定理`**.
5. [§3.4.2](https://zh-v2.d2l.ai/chapter_linear-networks/softmax-regression.html): `未规范化的预测（logit）` treated as a lemma → lemma is **`logit`** (gloss `对数几率，即未规范化的预测分数` on first introduction).
6. [§4.7.3](https://zh-v2.d2l.ai/chapter_multilayer-perceptrons/backprop.html): `换位（transposition）` → must be **`转置`**.
7. [§6.2.1](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html): `由内核的高度和宽度决定` → must be **`卷积核`** (not OS `内核`).
8. [§6.2.4](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html): incomplete `边缘检测器足以。` → must be **`边缘检测器就足够了。`**
9. [§6.2.6](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html): `输出的卷积层有时被称为特征映射` → mistranslates *"convolutional layer output"* and flips to `特征图`; write **`卷积层的输出有时称为特征图`**.
10. [§6.5](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/pooling.html): `降低对空间降采样表示的敏感性` → misparses *"and of spatially downsampling representations"*; write **`并对表示进行空间下采样`** / **`同时对表示做空间下采样`**.
11. [§7.6.2](https://zh-v2.d2l.ai/chapter_convolutional-modern/resnet.html) & [§4.7.3](https://zh-v2.d2l.ai/chapter_multilayer-perceptrons/backprop.html): `如图图7.6.2所示` / `计算图图4.7.1` → never prepend `图` before `:numref:`.
12. [§7.7.1](https://zh-v2.d2l.ai/chapter_convolutional-modern/densenet.html): `不需要添加术语，而是将它们连接起来` → algebraic *terms* = **`将各项相加`**, and `concatenate` = **`连结`** (not `添加术语` / `连接`!).
13. [§8.1.1](https://zh-v2.d2l.ai/chapter_recurrent-neural-networks/sequence.html): `静止的（stationary）` → must be **`平稳的`**.
14. [§8.4.4](https://zh-v2.d2l.ai/chapter_recurrent-neural-networks/rnn.html): `调和平均数` for perplexity's *geometric mean* → must be **`几何平均数`**.
15. [§9.2.1](https://zh-v2.d2l.ai/chapter_recurrent-modern/lstm.html): heading `忘记门` vs. body `遗忘门` → always **`遗忘门`**.
16. [§10.4](https://zh-v2.d2l.ai/chapter_attention-mechanisms/bahdanau-attention.html): `注意力集中` / `注意力池` / `注意力池化` drift → always **`注意力汇聚`**.
17. [§11.3–11.10](https://zh-v2.d2l.ai/chapter_optimization/adam.html): `预处理（preconditioning）` / `功能（feature）` → must be **`预条件` / `预条件子`** and **`特征`**.
18. [§12.4–12.5](https://zh-v2.d2l.ai/chapter_computational-performance/hardware.html): `错误共享（false sharing）` and bare `显存（memory footprint）` → must be **`伪共享`** and **`显存占用` / `内存占用`**.
19. [§14.3–14.8](https://zh-v2.d2l.ai/chapter_natural-language-processing-pretraining/bert.html): `下采样` for frequent-word *subsampling* and `训练前准备` for *pretraining* → must be **`子采样`** and **`预训练`**; unify `掩码`/`遮蔽` on **`掩蔽语言模型（MLM）`** and **`掩蔽自注意力`**.
20. [§16.1.1](https://zh-v2.d2l.ai/chapter_appendix-tools-for-deep-learning/jupyter.html): `标记单元格` for *Markdown cell* → must be **`Markdown 单元格`**.
21. [§14.3.3](https://zh-v2.d2l.ai/chapter_natural-language-processing-pretraining/word-embedding-dataset.html): `在索引1、2和3中绘制10个随机变量` (*"draw 10 random variables"*) → must be **`抽取 10 个随机变量`** (mistranslated statistical *draw* as graphic *plot*).
22. [§14.8.5](https://zh-v2.d2l.ai/chapter_natural-language-processing-pretraining/bert.html): `通过掩码下的预测词元mlm_Y的真实标签mlm_Y_hat` → reversed `mlm_Y` (ground-truth labels) and `mlm_Y_hat` (predicted tokens); must write **`结合掩蔽位置上的预测结果 `mlm_Y_hat` 与真实词元标签 `mlm_Y`**`.
23. [§13.4.1](https://zh-v2.d2l.ai/chapter_computer-vision/anchor.html) & [§13.10](https://zh-v2.d2l.ai/chapter_computer-vision/transposed-conv.html): anchor box width typo `$hs\sqrt{r}$` → **`$ws\sqrt{r}$`**; transposed convolution `增加中间张量的高和权重` (*"height and weight"* v1 typo) → **`高和宽`**, and heading `与矩阵变换的联系` → **`与矩阵转置的联系`**.
24. [Ch. 13 `index.md`](https://zh-v2.d2l.ai/chapter_computer-vision/index.html) & [§15.6.1](https://zh-v2.d2l.ai/chapter_natural-language-processing-applications/finetuning-bert.html): `智能滤波器` (*smart filters* = camera filters) → **`智能滤镜`**; chapter-intro `物体检测` / `完全卷积网络` / `样式迁移` → **`目标检测`** / **`全卷积网络`** / **`风格迁移`**; `COLA` → **`CoLA`** and ungrammatical `它的要求判断` → **`它要求判断`**.
25. [§13.2.2](https://zh-v2.d2l.ai/chapter_computer-vision/fine-tuning.html) & [§14.5.2](https://zh-v2.d2l.ai/chapter_natural-language-processing-pretraining/glove.html): untagged MXNet/Gluon identifiers (``成员变量 `features` ``, `` `output` ``, `` `Trainer` 实例 ``) left outside `:begin_tab:` where `en-2026.12.02` is framework-agnostic (`code_token_mismatch_vs_v2`), and v1 GloVe subscript reversal `${p_{ij}}/{p_{ik}}$` corrected to **`${p_{ji}}/{p_{ki}}$`** in `en-2026.12.02`.

### 7.4 Mainland Simplified Chinese vs. Taiwan/HK Usage

In Mainland linear algebra, **`行` is a horizontal row and `列` is a vertical column** (Taiwan usage reverses them—never confuse row/column orientations!). Always use Mainland IT/math terms:

| Mainland (`✓` Use) | Taiwan/HK (`✗` Never Use) | Mainland (`✓` Use) | Taiwan/HK (`✗` Never Use) |
| :--- | :--- | :--- | :--- |
| `网络`, `程序`, `代码` | `网路`, `程式`, `程式码` | `软件`, `硬件`, `内存`, `显存` | `软体`, `硬体`, `记忆体`, `显示记忆体` |
| `信息`, `数据`, `文件`, `字节` | `资讯`, `资料`, `档案`, `位元组` | `默认`, `调用`, `线程`, `链接` | `预设`, `呼叫`, `执行绪`, `连结` (for URL link) |
| `函数`, `变量`, `对象`, `数组`, `字符串` | `函式`, `变数`, `物件`, `阵列` (except hardware `脉动阵列`), `字串` | `算法`, `优化`, `概率`, `标量`, `采样`, `向量` | `演算法`, `最佳化`, `机率`, `纯量`, `取样`, `矢量` (except fixed `矢量化` alt) |

## 8. Canonical Part and Chapter Titles

### 8.1 Active Whole-Book Structure at `en-2026.12.02` (`scope: all`, 294 Files, Ch. 1–30)

At `pinned: en-2026.12.02`, `d2l-neu` ships **294 files** (`293` translated Markdown files in `zh/book/` + `1` zero-block bibliography file `chapter_references/zreferences.md`): the root landing page (`index.md`), **4** unnumbered front-matter pages, **7** part-opener `index.md` pages, and **30** numbered chapters. Repeat these exact `#` headings from `zh/book/**/index.md` everywhere a part or chapter is named:

- **Unnumbered Front Matter (4 files):** `前言` (*Preface*, `chapter_preface`) · `安装` (*Installation*, `chapter_installation`) · `符号` (*Notation*, `chapter_notation`) · `引言` (*Introduction*, `chapter_introduction`).
- **基础篇 (*Basics*, `chapter_basics`, Ch. 1–8, 63 files incl. part index):**
  `1 预备知识` (*Preliminaries*) · `2 线性回归` (*Linear Regression*) · `3 线性分类` (*Linear Classification*) · `4 多层感知机` (*Multilayer Perceptrons*) · `5 深度学习计算` (*Computation*, `chapter_builders-guide`) · `6 卷积神经网络` (*Convolutional Neural Networks*) · `7 现代卷积神经网络` (*Modern Convolutional Neural Networks*) · `8 序列模型` (*Sequence Models*, `chapter_recurrent-neural-networks`).
- **进阶篇 (*Advanced*, `chapter_advanced`, Ch. 9–17, 95 files incl. part index):**
  `9 优化算法` (*Optimization Algorithms*) · `10 注意力` (*Attention*, `chapter_attention`) · `11 Transformer` (*Transformers*) · `12 状态空间模型` (*State Space Models*, `chapter_recurrent-modern`) · `13 计算性能` (*Computational Performance*) · `14 强化学习` (*Reinforcement Learning*) · `15 深度强化学习` (*Deep Reinforcement Learning*) · `16 生成对抗网络` (*Generative Adversarial Networks*) · `17 扩散模型` (*Diffusion Models*).
- **语言模型 (*Language Models*, `chapter_language-models`, Ch. 18–19 transitional v1 NLP profile, 21 files incl. part index):**
  `18 自然语言处理：预训练` (*Natural Language Processing: Pretraining*, 12 files) · `19 自然语言处理：应用` (*Natural Language Processing: Applications*, 8 files).
- **图像模型 (*Image Models*, `chapter_image-models`, Ch. 20 transitional v1 CV profile, 16 files incl. part index):**
  `20 计算机视觉` (*Computer Vision*, `chapter_computer-vision`, 15 files).
- **深度学习数学基础 (*Mathematics for Deep Learning*, `chapter_mathematics-for-deep-learning`, Ch. 21–26 [slide cover source tags `§33–§38`], 58 files incl. part index):**
  `21 线性代数` (*Linear Algebra*, `chapter_mdl-linear-algebra`) · `22 微积分与自动微分` (*Calculus and Automatic Differentiation*, `chapter_mdl-calculus`) · `23 优化` (*Optimization*, `chapter_mdl-optimization`; distinct from Ch. 9 `优化算法`) · `24 概率与统计学习` (*Probability and Statistical Learning*, `chapter_mdl-probability-statistics`) · `25 信息论与散度` (*Information Theory and Divergences*, `chapter_mdl-information-theory`) · `26 动力学：微分方程与生成流` (*Dynamics: Differential Equations and Generative Flows*, `chapter_mdl-dynamics`).
- **深度学习工具 (*Tools for Deep Learning*, `chapter_tools-for-deep-learning`, Ch. 27 [slide cover source tag `§39`], 13 files incl. part index):**
  `27 深度学习工具` (*Tools for Deep Learning*, `chapter_appendix-tools-for-deep-learning`, 12 files).
- **历史归档 (*Attic*, `chapter_attic`, Ch. 28–30, 22 files incl. part index):**
  `28 高斯过程` (*Gaussian Processes*, 4 files) · `29 超参数优化` (*Hyperparameter Optimization*, 6 files) · `30 推荐系统` (*Recommender Systems*, 11 files).

*(Note on dynamic chapter numbers: Quarto's `@@chapters:...@@` and `:numref:` resolve automatically to the active 30-chapter numbering above, while untranslated `verbatim` slide cover kickers `[Dive into Deep Learning · §33]{.kicker}`..`§39` in source files reflect the reserved 42-chapter numbering below and are rewritten at slide-build time by `gen_slides.py`—never hard-code raw chapter integers in prose when ``:numref:`chap_...` `` is used in English!)*

### 8.2 Planned 42-Chapter *Language Models* Expansion Titles (Reference Only)

When the 14 new *Language Models* chapters replace the transitional v1 NLP chapters in a future upstream revision (shifting *Image Models* to Ch. 32, *Mathematics for Deep Learning* to Ch. 33–38, *Tools* to Ch. 39, and *Attic* to Ch. 40–42), use these locked Chinese chapter titles:
`18 使用预训练语言模型` · `19 编码器、嵌入与检索` · `20 语言模型数据` · `21 预训练` · `22 训练与推理硬件` · `23 跨节点并行` · `24 微调` · `25 偏好优化与强化学习` · `26 蒸馏与推理` · `27 智能体与工具调用` · `28 模型压缩` · `29 高效推理` · `30 服务系统` · `31 前沿架构`.

## 9. Canonical Recurring Headings, Slide Titles, Kickers, and Domain Patterns

### 9.1 Canonical Recurring Section Headings

Use one fixed Chinese form for every recurring section heading across all 294 files (eliminating cross-chapter variants such as `获取数据集` vs. `读取数据集`, `训练模型` vs. `训练`, and 3-way splits on `Notation` and `Resources and Further Reading`):

| English Heading | Mandatory Chinese Heading | Disallowed Variants (`✗`) |
| :--- | :--- | :--- |
| `Summary` | `小结` | `总结`, `本章小结` (unless English says *Chapter Summary*) |
| `Exercises` | `练习` | `习题`, `课后练习` |
| `Further Reading` | `延伸阅读` | `扩展阅读`, `进一步阅读` |
| `Resources and Further Reading {.unnumbered}` | `资源与延伸阅读 {.unnumbered}` | `延伸阅读与参考资源`, `参考资源与延伸阅读` |
| `Notation {.unnumbered}` | `符号说明 {.unnumbered}` | `符号约定`, bare `符号` (reserve bare `# 符号` for the front-matter page) |
| `Implementation from Scratch` | `从零开始实现` | `从头开始实现`, `从零实现` (reserve compact `从零实现` for slide `.kicker`) |
| `Concise Implementation` | `简洁实现` | `简明实现` |
| `Reading the Dataset` / `Downloading the Dataset` | `读取数据集` / `下载数据集` | `获取数据集` (unless English is *Obtaining the Dataset*) |
| `Defining the Model` / `The Model` / `Models` | `定义模型` / `模型` / `模型` | `构造模型` (unless English is *Constructing the Model*) |
| `Implementation` / `Model Implementation` | `实现` / `模型实现` | `代码实现` (when English is bare *Implementation*) |
| `The Training Loop` / `Training` | `训练循环` / `训练` | `训练模型` (when English is bare *Training*) |
| `Training and Evaluating the Model` | `训练和评估模型` | `模型的训练与评估` |
| `Prediction` | `预测` | `预测目标` (when English is bare *Prediction*) |
| `Putting It All Together` | `整合代码` | `整合所有组件`, `汇总一切` |
| `Loading Pretrained Word Vectors` | `加载预训练词向量` | `加载预训练的词向量` |

### 9.2 Canonical Recurring Slide Titles and `.kicker` Labels

Across the 294 files (`4,331` `slide_title` blocks and `3,822` `.kicker` blocks), enforce **one** canonical Chinese label per recurring English slide title and kicker (resolving the 149 vs. 80 `概念检验：` / `概念自测：` slide-title split and the `.kicker` splits below):

| English `slide_title` or `[...]{.kicker}` | Mandatory Chinese Rendering | Disallowed Variants (`✗`) |
| :--- | :--- | :--- |
| `title="Concept Check — X"` / `title="Concept Check: X"` | `title="概念自测：X"` | `概念检验：X`, `概念检查：X` |
| `[Concept Check]{.kicker}` | `[概念自测]{.kicker}` | `[检验理解]{.kicker}` (keep distinct from *Check Your Understanding*) |
| `[Check Your Understanding]{.kicker}` / `[Check]{.kicker}` | `[检验理解]{.kicker}` / `[自测]{.kicker}` | `[概念自测]{.kicker}` for *Check Your Understanding* |
| `[Review & Practice]{.kicker}` | `[复习与练习]{.kicker}` | Collapsing into `[检验理解]{.kicker}` |
| `title="Summary & Key Takeaways"` | `title="小结与核心要点"` | `总结与核心要点` |
| `title="Summary — X"` / `title="Summary: X"` | `title="小结：X"` | `总结：X`, `小结 — X` |
| `title="<Title> (answers)"` / `title="<Title> (cont.)"` | `title="<标题>（答案）"` / `title="<标题>（续）"` | Half-width `(答案)` / `(续)`, `(继续)` |
| `[Key Takeaways]{.kicker}` / `[Section Takeaways]{.kicker}` | `[核心要点]{.kicker}` / `[本节要点]{.kicker}` | Mixing `核心要点` and `本节要点` |
| `[Summary]{.kicker}` / `[Section Summary]{.kicker}` / `[Section Synthesis]{.kicker}` | `[小结]{.kicker}` / `[本节小结]{.kicker}` / `[本节综合]{.kicker}` | `[总结]{.kicker}` |
| `[Motivation]{.kicker}` | `[动机]{.kicker}` | `[研究动机]{.kicker}`, `[引言]{.kicker}` |
| `[Motivation & Mental Model]{.kicker}` / `[Motivation & Core Problem]{.kicker}` | `[动机与心智模型]{.kicker}` / `[动机与核心问题]{.kicker}` | `[动机与直觉]{.kicker}` |
| `[The Central Problem]{.kicker}` | `[核心问题]{.kicker}` | `[中心问题]{.kicker}` |
| `[Study Guide]{.kicker}` / `[Pedagogical Thread]{.kicker}` / `[Chapter Roadmap]{.kicker}` | `[学习指南]{.kicker}` / `[教学主线]{.kicker}` / `[本章路线图]{.kicker}` | `[学习路线]{.kicker}` |
| `[Geometric Intuition]{.kicker}` / `[Mathematical Formulation]{.kicker}` | `[几何直觉]{.kicker}` / `[数学表述]{.kicker}` | `[数学形式化]{.kicker}` |
| `[From-Scratch Implementation]{.kicker}` / `[Code Implementation]{.kicker}` / `[Model Implementation]{.kicker}` | `[从零实现]{.kicker}` / `[代码实现]{.kicker}` / `[模型实现]{.kicker}` | `[从头实现]{.kicker}` |
| `[Code Verification]{.kicker}` / `[Numerical Verification]{.kicker}` / `[Empirical Verification]{.kicker}` | `[代码验证]{.kicker}` / `[数值验证]{.kicker}` / `[实验验证]{.kicker}` | `[实证验证]`, `[实证检验]`, `[经验验证]` |
| `[Empirical Comparison]{.kicker}` / `[Language Modeling Benchmark]{.kicker}` | `[实验对比]{.kicker}` / `[语言建模基准]{.kicker}` | `[经验对比]`, `[实证对比]` |

### 9.3 Additional Chapter & Slide Domain Conventions

1. **Architecture chapter & section titles:** Keep Latin proper names singular (`"Transformers"` → `Transformer`, `"Vision Transformer (ViT)"` → `视觉 Transformer（ViT）` in prose, `视觉 Transformer（ViT）` or `视觉 Transformer` in headings matching the English source).
2. **Controlled comparisons on slides and figures:** Preserve the exact controlled quantity from the English source—distinguish `参数量相同` (*matched parameter count*), `激活参数量相同` (*matched active parameters* in MoE), and `每词元浮点运算量（FLOPs）相同` (*matched FLOPs per token*).
3. **Collective communication & distributed systems:** Pair standard Chinese terms with the canonical English collective name once at first body mention per section: `全归约（allreduce）`, `环形全归约（ring allreduce）`, `归约散播（reduce-scatter）`, `全收集（all-gather）`, `全对全通信（all-to-all）`—then use pure Chinese (`全归约`, `归约散播`) in table cells and slides (§3.3). Distinguish per-GPU metrics (`单卡吞吐量`) from cluster-wide metrics (`集群总吞吐量`), and use `流式多处理器（SM）` (never `流多处理器`) and `挂钟时间` (never `墙钟时间`).
4. **LLM serving & quantization:** Pair `预填充` (*prefill*) and `解码` (*decode*); define `首词元时间（time to first token，TTFT）` and `每输出词元时间（time per output token，TPOT）` once at chapter entry and use `TTFT` / `TPOT` thereafter; distinguish `权重量化` (*weight-only quantization*), `激活量化` (*activation quantization*), `KV 缓存量化` (*KV-cache quantization*), `训练后量化（PTQ）`, and `量化感知训练（QAT）`.
5. **Inclusive chapter/section ranges in prose:** Write ``从 :numref:`chap_preliminaries` 到 :numref:`chap_computation` `` (rendering `从第 1 章到第 5 章`) rather than `–` between two `:numref:` roles; for two separate items, write ``:numref:`sec_a` 和 :numref:`sec_b` ``.

## 10. Verified Build & Localization Settings (`languages.yml` & `zh/strings.yml`)

1. **`languages.yml` (`zh` entry):**
   - Active configuration: `name: 简体中文`, `bcp47: zh-Hans`, `scope: all`, `pinned: en-2026.12.02`, `forum: own`, `forum_category: 16`, with standard `CheckOptions` defaults (`dir: ltr`, `check.cjk_adjacent: letters`, `check.thousands: keep`, `check.decimal: keep`, `check.numbers: warning`, `check.order: warning`, `typography` unset).
   - **Recommended `check` addition:** Add `check: {nfc: error}` under `zh:` in `languages.yml` (matching `fr`, `tr`, `vi`, `uk`). All `39,272` blocks in `zh/book/` are verified 100% Unicode NFC (`0` non-NFC blocks), so `nfc: error` prevents future decomposed Latin/diacritic leaks (`Fréchet`, `Itô`, `Łojasiewicz`, `Cramér`, `Schrödinger`) at zero migration cost.
   - **Expected `l10n check` warning profile (`0` errors, `7,247` baseline warnings across 294 files):** `4,973` `math tokens reordered` + `534` `code tokens reordered` + `78` `ref tokens reordered` (all legitimate Chinese modifier-before-head reorderings per §2.5), `330` `numbers not found` (Chinese verbal numeral conversions such as `万`/`亿` or `两`/`减半` per §4), `4` multiline `list markers` alerts, and `1,328` `glossary term not used` alerts triggered mostly by context-sensitive polysemous headwords (`value`, `model`, `example`, `step`, `score`, `state`). Reviewers must keep `0` errors and inspect `numbers not found` / `glossary term not used` warnings for genuine omissions without forcing unnatural token order.
2. **`zh/strings.yml` (`D2L_LOCALE_FILE`):**
   - `0` missing or untranslated keys (`zh_strings_check.txt`: `0 new key(s), 0 removed, 0 to translate`; trim redundant blank lines around `notebooks.cpu_note_mxnet` when editing).
   - **Fonts:** `fonts.html.sans` loads `'Source Sans 3', 'Noto Sans SC', 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', sans-serif` (`fonts.html.google: ["Noto Sans SC:wght@400;500;700"]`); `fonts.pdf.cjk: "Noto Serif CJK SC"`, `fonts.pdf.cjk_sans: "Noto Sans CJK SC"`, `fonts.pdf.cjk_mono: "Noto Sans Mono CJK SC"`; `fonts.emphasis: "bold"` (via `fonts-emphasis.patch`); `pdf.lang: null` (XeLaTeX `xeCJK` handles CJK line breaking and spacing directly without `babel`).
   - **Cross-reference templates (`tools/l10n/xref.py` & `labels.py`):** `xref.sec: "{n} 节"`, `xref.ch: "第 {n} 章"`, `quarto.crossref-fig-prefix: "图"`, `quarto.crossref-tbl-prefix: "表"`, `quarto.crossref-eq-prefix: "式"`, `quarto.callout-tip-title: "技巧"`, `quarto.callout-note-title: "注记"`, `quarto.callout-caution-title: "注意"`.
   - **PowerPoint CJK metrics:** Handled automatically by `tools/l10n/tag-patches/pptx-scripts.patch` using `fonts.pdf.cjk_sans` and East Asian Wide character widths.

## 11. Whole-Book `scope: all` Alignment with `zh-v2.d2l.ai` (*Language Models*, *Image Models*, and *Attic*)

Under `languages.yml` (`DESIGN.md` §13), `zh` sets `scope: all` (all `294` book files, `39,272` translatable blocks at `100.0%` under `pinned: en-2026.12.02`), covering *Language Models* (Ch. 18–19), *Image Models* (Ch. 20), and *Attic* (Ch. 28–30) (`58` prose files + `1` bibliography file) alongside Front Matter, *Basics* (Ch. 1–8), *Advanced* (Ch. 9–17), *Mathematics for Deep Learning* (Ch. 21–26), and *Tools* (Ch. 27) (`235` files). Because *Language Models* and *Image Models* at `en-2026.12.02` carry over first-edition D2L chapters (`870` of `963` non-slide blocks in Ch. 18–20 are Tier-1 matches with `en_sim >= 0.75`!) alongside new second-edition lecture slides and exercises, apply the chapter-specific Stratum A/B/C rules below:

1. **Language Models (`en-2026.12.02` profile: Ch. 18–19 v1 NLP Pretraining & Applications, 21 files incl. part index):**
   - **Ch. 18 Pretraining ([`zh-v2.d2l.ai/chapter_natural-language-processing-pretraining/`](https://zh-v2.d2l.ai/chapter_natural-language-processing-pretraining/index.html), 12 files):** Part title `语言模型`; chapter title `自然语言处理：预训练`; section `#` titles `词嵌入（word2vec）`, `近似训练`, `用于预训练词嵌入的数据集`, `预训练 word2vec`, `全局向量的词嵌入（GloVe）`, `子词嵌入`, `词的相似性和类比任务`, `来自 Transformer 的双向编码器表示（BERT）`, `用于预训练 BERT 的数据集`, `预训练 BERT`.
     - *Keep from `zh-v2` (Stratum A):* `跳元模型` (*skip-gram*), `连续词袋（CBOW）模型`, `中心词` / `上下文词`, `负采样`, `分层 softmax`, `子词嵌入`, `字节对编码（BPE）`, `词的相似性` / `词的类比`.
     - *Filter vs. `zh-v2` (Stratum B & C):* Replace `下采样` (frequent-word *subsampling*) with **`子采样`** (§7.1, §7.3 #19); replace `训练前准备` with **`预训练`**; replace `绘制 10 个随机变量` with **`抽取 10 个随机变量`** (§7.3 #21); keep corrected `mlm_Y_hat` (predictions) vs. `mlm_Y` (ground-truth labels) in `bert.md` (§7.3 #22); keep 2nd-edition corrected GloVe conditional probability subscript order `${p_{ji}}/{p_{ki}}$` in `glove.md` (§7.3 #25); drop plural `-s` in `来自 Transformers` → `来自 Transformer`; unify `掩码`/`遮蔽` on **`掩蔽语言模型（MLM）`** and **`下一句预测（NSP）`**; strip `(Skip-Gram)` / `(Byte Pair Encoding)` from `##` subheadings (§3.3); replace `极大似然估计` in `word2vec.md` with **`最大似然估计`**; and replace half-width `式(...)` in `glove.md` exercises with full-width `（）` (§2.1).
   - **Ch. 19 Applications ([`zh-v2.d2l.ai/chapter_natural-language-processing-applications/`](https://zh-v2.d2l.ai/chapter_natural-language-processing-applications/index.html), 8 files):** Chapter title `自然语言处理：应用`; section `#` titles `情感分析及数据集`, `情感分析：使用循环神经网络`, `情感分析：使用卷积神经网络`, `自然语言推断与数据集`, `自然语言推断：使用注意力`, `针对序列级和词元级应用微调 BERT`, `自然语言推断：微调 BERT`.
     - *Keep from `zh-v2` (Stratum A):* `情感分析`, `自然语言推断` (`前提` / `假设` / `蕴涵` / `矛盾` / `中性`), `斯坦福自然语言推断（SNLI）数据集`, `单文本分类` / `文本对分类`, `序列级` / `词元级`.
     - *Filter vs. `zh-v2` (Stratum B & C):* Fix `COLA` → **`CoLA`** (*Corpus of Linguistic Acceptability*, `语言可接受性语料库`) and ungrammatical `它的要求判断` → `它要求判断给定句子在语法上是否可接受` (§7.3 #24); unify `最大时间汇聚` (*max-over-time pooling*) on **`汇聚`**; strip `(Attending)` / `(Attend)` / `(Compare)` / `(Aggregate)` from `###` headings and `slide_title` attributes in `natural-language-inference-attention.md` (§3.3); and unify `语言表征学习` → **`语言表示学习`** in `index.md`.

2. **Image Models (`chapter_image-models` & `chapter_computer-vision`, Ch. 20, 16 files incl. part index):**
   - **Ch. 20 Computer Vision ([`zh-v2.d2l.ai/chapter_computer-vision/`](https://zh-v2.d2l.ai/chapter_computer-vision/index.html), 15 files + part index):** Part title `图像模型`; chapter title `计算机视觉`; section `#` titles `图像增广`, `微调`, `目标检测和边界框`, `锚框`, `多尺度目标检测`, `目标检测数据集`, `单发多框检测（SSD）`, `区域卷积神经网络（R-CNN）系列`, `语义分割和数据集`, `转置卷积`, `全卷积网络`, `风格迁移`, `实战 Kaggle 比赛：图像分类（CIFAR-10）`, `实战 Kaggle 比赛：狗的品种识别（ImageNet Dogs）`.
     - *Keep from `zh-v2` (Stratum A):* `图像增广`, `微调` (`源模型` / `目标模型`), `边界框` / `真实边界框`, `锚框`, `交并比（IoU）`, `非极大值抑制（NMS）`, `香蕉检测数据集`, `热狗数据集`, `单发多框检测（SSD）`, `区域卷积神经网络（R-CNN）`, `语义分割`, `转置卷积` (`步幅` / `填充`), `全变分损失` / `全变分去噪` (§7.1).
     - *Filter vs. `zh-v2` (Stratum B & C):* Keep `智能滤镜` (not `智能滤波器`), `目标检测` (not `物体检测`), `全卷积网络` (not `完全卷积网络`), and `风格迁移` (not `样式迁移`) in `index.md` (§7.3 #24); keep `$ws\sqrt{r}$` (not `$hs\sqrt{r}$`) in `anchor.md` and `高和宽` / `与矩阵转置的联系` in `transposed-conv.md` (§7.3 #23); **never** copy untagged MXNet `` `features` `` / `` `output` `` / `` `Trainer` `` prose from `zh-v2` `fine-tuning.md` into framework-agnostic 2nd-edition paragraphs (§7.3 #25), while rewriting `被初始化为……进行微调` into crisp active Chinese (§1.2); render *RoI pooling* / *RoI align* as **`兴趣区域汇聚（RoI 汇聚）`** and **`兴趣区域对齐（RoI 对齐）`**; and unify `### 获取数据集` → `### 读取数据集` (`fine-tuning.md`) and `### 一个例子` → `### 示例` (`anchor.md`).

3. **Attic (`chapter_attic`: Ch. 28–30 [planned Ch. 40–42], 22 files incl. part index):**
   - **Ch. 28 Gaussian Processes (`chapter_gaussian-processes`, 4 files) & Ch. 29 Hyperparameter Optimization (`chapter_hyperparameter-optimization`, 6 files):** Added in English v1.0.3 (`en-v2.d2l.ai`) with **no** `zh-v2.d2l.ai` translation. Use canonical titles `高斯过程` (`高斯过程入门`, `高斯过程先验`, `高斯过程推断`; replace `## 一个简单的高斯过程` with `## 简单高斯过程` in `gp-priors.md`) and `超参数优化` (`什么是超参数优化？`, `超参数优化 API`, `异步随机搜索`, `多保真度超参数优化`, `异步逐次减半`), aligning terminology strictly with Ch. 24 (`先验`, `后验推断`, `核函数` / `协方差函数`, `长度尺度`, `边缘似然`, `RBF 核`) and Ch. 9/13 (`超参数优化`, `采集函数`, `当前最优配置` *incumbent*, `多保真度优化`, `逐次减半`, `异步逐次减半`).
   - **Ch. 30 Recommender Systems (`chapter_recommender-systems`, 11 files):** Consult [`d2l-ai/d2l-zh/contrib/chapter_recommender-systems/`](https://github.com/d2l-ai/d2l-zh/tree/master/contrib/chapter_recommender-systems) for baseline domain terms while writing clean second-edition prose: section titles `推荐系统概述`, `MovieLens 数据集`, `矩阵分解`, `AutoRec：基于自编码器的评分预测`, `推荐系统中的个性化排序`, `面向个性化排序的神经协同过滤`, `序列感知推荐系统`, `富含特征的推荐系统`, `因子分解机`, `深度因子分解机`; lock `协同过滤`, `显式反馈` / `隐式反馈` (fixing `zh-v2` Ch. 1's `明确反馈`/`隐性反馈`), `贝叶斯个性化排序（BPR）`, `点击率（CTR）`, `因子分解机（FM）`, and `深度因子分解机（DeepFM）` (and keep `；` outside `**...**` in `ranking.md` per §2.3).

## 12. Phase 2c Whole-Book Carbon Review QA Checklist

Every Phase 2c review worker auditing a chapter bundle in `zh/book/` must execute and verify all 10 checks below before committing:

1. **Three-Tier `d2l-zh` Lookup (`d2l_zh_aligned_pairs.json.xz`):** For every Tier-1 (`s >= 0.75`) and Tier-2 (`0.40 <= s < 0.75`) block in overlapping files (`117` files), compare `zh/book/` against the matched `d2l_zh_clean_prose` paragraph. Restore crisp Stratum A phrasing and collocations where `zh/book/` drifted into LLM translationese (`被`, `进行`, `一个`/`一种`, `我们的`, VO participle calques), while strictly rejecting all `st: "B"` errata (§7.3 #1–#25) and preserving 100% of `en-2026.12.02` equations, qualifiers, and protected tokens.
2. **Quarto Table Caption Prefix (`: `):** Inspect every `caption` block starting with `:` in English (`60` table captions book-wide) and ensure the Chinese block begins with ASCII colon + single ASCII space (`: 按……`, fixing all `59` `:按……` captions).
3. **CommonMark Flanking Delimiters (§2.3):** Ensure zero `**...**` or `*...*` spans start or end with full-width punctuation (`：`, `。`, `；`, `（`, `）`, `“`, `”`) adjacent to CJK characters (fixing all `8` remaining flanking breaks across `further-reading.md`, `dcgan.md`, `mdl-generalization-bounds.md`, `probability.md`, `training-systems.md`, and `ranking.md`).
4. **Cross-Reference Hygiene (§2.4):** Confirm zero duplicate `图`/`表`/`第`/`节`/`式`/`公式` nouns around `:numref:` / `:eqref:`, verify `练习 ` precedes `:exref:` (including unambiguous phrasing on all `7` coordinated `:exref:` pairs), and verify zero line-initial `(:numref:...)` / `(:eqref:...)` tokens in `list_item` / `exercise` blocks.
5. **Bilingual Gloss Hygiene (§3.3):** Remove unprompted parenthetical English glosses from `heading`, `slide_title`, `kicker`, `caption`, and `table_row` blocks (moving first-mention glosses to body prose), trim routine glosses from `slide_text` and `exercise`, lowercase common-noun glosses, and deduplicate all `42` intra-file repeated glosses so each key term is glossed at most once per `.md` file.
6. **Recurring Headings, Slide Titles & Kickers (§9.1–§9.2):** Unify all `Concept Check` slide titles to `概念自测：…` (fixing the `149` `概念检验：` slides), align `[Concept Check]{.kicker}` → `[概念自测]` vs. `[Check Your Understanding]{.kicker}` → `[检验理解]`, unify `[Empirical Verification]{.kicker}` → `[实验验证]`, `[Motivation]{.kicker}` → `[动机]`, `[Key Takeaways]{.kicker}` → `[核心要点]`, and strip leading `一个`/`一种` from headings (`7` headings).
7. **Cross-Chapter Terminology Unification (§3.2, §5, §7.1):** Unify residual `掩码语言模型` → `掩蔽语言模型` (`discrete-diffusion.md`), `墙钟时间` → `挂钟时间` (`hosted-notebooks.md`, `cloud-instances.md`), `詹森不等式`/`琴生不等式` → `Jensen 不等式` (`qlearning.md`, `dqn.md`, `objectives.md`), `极大似然` → `最大似然` (`word2vec.md`, `regularized.md`), `表征学习`/`表征` → `表示学习`/`表示` (`alexnet.md`, `nlp-applications/index.md`, `bert.md`), and `GRPO 组归一化` → `GRPO 组内标准化` (`baselines.md`, `deep-rl.md`).
8. **CJK–Half-Width Spacing & Half-Width Punctuation (§2.1–§2.2):** Confirm one ASCII space at every CJK ↔ Latin/digit/math/code/role boundary, zero spaces touching full-width punctuation, and zero half-width `, . : ; ? ! ( )` touching CJK prose (fixing `式(...)` in `glove.md`).
9. **Slide Viewport Budget (§6):** Keep `slide_title` ≤ 18–20 CJK chars and 1-line `slide_text` bullets ≤ 24–28 CJK-equiv. chars (≤ 13–15 inside `::: {.cols}`), with zero `我们`/`你` chatter on slides.
10. **Pipeline Gate (`l10n check` & Unicode NFC):** Normalize every edited file to Unicode NFC (`check: {nfc: error}`) and verify `0` `l10n check` errors, `0` stale/missing blocks, and `0` locked-block edits.
