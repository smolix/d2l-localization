# Style guide: Simplified Chinese (zh, zh-Hans)

Authoritative translation and editorial guide for the Simplified Chinese edition of *Dive into Deep Learning* ([d2l.ai](https://d2l.ai/), `smolix/d2l-neu`). Read this guide alongside `TRANSLATING.md` (§7–§8) before translating or editing any unit. Every rule states one decision, one reason, and concrete `English → Chinese` or `✗ wrong / ✓ right` examples grounded in the earlier human-edited Chinese edition ([zh-v2.d2l.ai](https://zh-v2.d2l.ai/), [`d2l-ai/d2l-zh`](https://github.com/d2l-ai/d2l-zh); live 2nd edition at [zh.d2l.ai](https://zh.d2l.ai/)), the first-edition English baseline ([en-v2.d2l.ai](https://en-v2.d2l.ai/), [`d2l-ai/d2l-en`](https://github.com/d2l-ai/d2l-en)), the nine-model `conv-layer` evaluation benchmark, and the `bin/l10n` Quarto/XeLaTeX/Reveal.js/Beamer/PowerPoint build pipeline.

**Order of authority:** `zh/decisions.md` (the running lexicon), then this guide (`zh/style.md`), then the canonical glossary (`glossary/terms/zh-Hans.jsonl` and `glossary/exports/zh-Hans.md`). Verified glossary entries (`verified_d2l`, `verified_external`, `invariant`) and lexicon entries are binding (`TRANSLATING.md` §7).

**Variety and publishing standard:** Write Mainland Simplified Chinese (`zh-Hans-CN`) in plain, idiomatic modern written Chinese (现代汉语书面语), following [GB/T 15834—2011](http://www.moe.gov.cn/jyb_sjzl/ziliao/A19/201001/t20100115_75611.html) (*标点符号用法*) and GB/T 15835—2011 (*出版物上数字用法*) except where the digital/multi-target `d2l-neu` build specifies an explicit rule below (§2.2, §4). Never use classical particles for ornament (`亦`, `故`, `乃`, `便`), spoken filler (`吧`, `啦`, `哦`, `咱们`), internet slang, or Traditional/Taiwan IT vocabulary (§7.4).

## 0. Provenance: How to Use `zh-v2.d2l.ai` (`d2l-ai/d2l-zh`)

The earlier Chinese edition (*《动手学深度学习》*, archived at [zh-v2.d2l.ai](https://zh-v2.d2l.ai/) and [zh-v1.d2l.ai](https://zh-v1.d2l.ai/), published in print by Posts & Telecom Press / 人民邮电出版社; [zh.d2l.ai](https://zh.d2l.ai/) now hosts this new second edition) is our primary stylistic and terminological anchor—with one essential caveat discovered by auditing all 16 chapters of [`d2l-ai/d2l-zh`](https://github.com/d2l-ai/d2l-zh) against [`d2l-ai/d2l-en`](https://github.com/d2l-ai/d2l-en):

1. **Emulate Stratum A (Native Chinese Core & Copyedited Prose):** Sections originally drafted in Chinese for v1 and copyedited for print—such as [§2.1 `ndarray`](https://zh-v2.d2l.ai/chapter_preliminaries/ndarray.html), [§3.2 `linear-regression-scratch`](https://zh-v2.d2l.ai/chapter_linear-networks/linear-regression-scratch.html), [§5.1 `model-construction`](https://zh-v2.d2l.ai/chapter_deep-learning-computation/model-construction.html), [§6.2 `conv-layer`](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html), [§6.4 `channels`](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/channels.html), [§7.4 `googlenet`](https://zh-v2.d2l.ai/chapter_convolutional-modern/googlenet.html), [§7.6 `resnet`](https://zh-v2.d2l.ai/chapter_convolutional-modern/resnet.html), and [§9.8 `beam-search`](https://zh-v2.d2l.ai/chapter_recurrent-modern/beam-search.html)—use crisp topic–comment clauses, natural zero-pronoun subjects, and brisk code transitions. That is the voice of this edition.
2. **Filter Out Stratum B (Rushed v2 Back-Translations & Extraction Bugs):** Sections rewritten in English during the 2022 v2 sprint and translated back under deadline pressure—such as [Preface](https://zh-v2.d2l.ai/chapter_preface/index.html), [Ch. 1 `introduction`](https://zh-v2.d2l.ai/chapter_introduction/index.html), [§3.4 `softmax-regression`](https://zh-v2.d2l.ai/chapter_linear-networks/softmax-regression.html), [§4.6 `dropout`](https://zh-v2.d2l.ai/chapter_multilayer-perceptrons/dropout.html), and [§7.5 `batch-norm`](https://zh-v2.d2l.ai/chapter_convolutional-modern/batch-norm.html)—contain English calques and localized terminology bugs (§7.3). Never copy Stratum B errors into the new edition.
3. **Respect `d2l-localization` Scope Rules (`DESIGN.md` §3):** Unlike `d2l-ai/d2l-zh`, where translators edited `.md` code cells directly, `d2l-localization` stores **prose blocks only**. Fenced code blocks, `#` comments inside code cells, standalone display equations (`$$...$$`), and SVG figure labels stay in English and never appear in translation slots (`[ruled]`). Translate prose, headings, list items, table cells, figure/table captions, `:begin_tab:` notes, callout boxes, slides, and exercises.

## 1. Register, Voice, and Sentence Architecture

### 1.1 Authorial `我们` and Reader Address `你`

**Decision: Use authorial `我们` (dropping repeated `我们` across coordinated clauses), address the reader as `你` only where the English genuinely addresses the reader individually, never write `您`, and use bare imperatives without `请` in exercises.**
Reason: `我们` matches [zh.d2l.ai](https://zh.d2l.ai/) and Mainland university textbooks while carrying the book's collegial *"we derive and build this together"* voice; `您` belongs to customer-service manuals, and [`d2l-zh/STYLE_GUIDE.md`](https://github.com/amikey/d2l-zh/blob/master/STYLE_GUIDE.md) explicitly strips `请` (`"去掉‘请’"`).

| English Pattern | Chinese Rule | Example |
| :--- | :--- | :--- |
| `We` + action in running text | `我们` + verb on the first clause; omit repeated `我们` in subsequent clauses | `"We first construct a convolutional layer and initialize its kernel as a random tensor."` → `我们先构造一个卷积层，并将其卷积核初始化为随机张量。` ([§6.2.4](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html)) |
| `"Now that we understand…, we are ready to see…"` | Drop English verbal scaffolding (`ready to`, `take a moment to parse`); use topic–comment transition | `"Now that we understand how convolutional layers work in theory, we are ready to see how they work in practice."` → `上节我们解析了卷积层的原理，现在我们看看它的实际应用。` ([§6.2](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html)) ✗ `既然我们在理论上理解了……我们现在准备好看看……` |
| `"Let us"`, `"Let's"`, `"We now turn to"` | `我们来…`, `下面…`, `接下来…`, `先看…` | `"We are now ready to implement a 2D convolutional layer based on corr2d."` → `下面基于上面定义的 corr2d 函数实现二维卷积层。` ([§6.2.2](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html)) ✗ `让我们来看一看吧。` |
| `"We will see"`, `"We will use"` | Bare verb, `会`, or `稍后…将` only for a genuine contrast with later sections | `"Later we will see how to keep the size unchanged by padding…"` → `稍后，我们将看到如何通过在图像边界周围填充零来保持输出大小不变。` ([§6.2.1](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html)) |
| `"In this section / chapter / book, we…"` | `本节`, `本章`, `本书` (+ optional `我们`) | `"In this section, we introduce stochastic gradient descent."` → `本节将详细介绍随机梯度下降。` |
| `"you"` = direct question or advice to the reader | `你` | `"How would you design a blur kernel?"` → `你会如何设计一个模糊卷积核？` |
| `"you can"`, `"one can"`, `"as you can see"` | Zero subject, `可以`, or `如下所示` | `"As you can see, we detect 1 for the edge…"` → `如下所示，输出 Y 中的 1 代表从白色到黑色的边缘……` ([§6.2.3](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html)) |
| `"our model"`, `"our dataset"` | `该`, `这个`, or bare noun; `我们的` only for an artifact just built in-text | `"our model overfits"` → `这个模型过拟合了` |
| `"we"` = humanity or researchers | `人们`, `我们人类`, `研究者` | `"We humans attend selectively."` → `我们人类会有选择地分配注意力。` |

### 1.2 Sentence Shape (Checkable Structural Rules)

- **Use direct verbs, never empty light-verb wrappers (`进行`, `加以`, `予以`, `做出`).**
  ✗ `对参数进行更新` / `对输入进行填充` → ✓ `更新参数` / `填充输入`. (Exception: fixed multi-syllable objects that cannot take a bare verb or require `执行`/`做`, e.g., `做互相关运算` or `执行严格卷积运算`.)
- **Avoid gratuitous `被` passives.** Render English passives with active clauses, topic–comment order, or unmarked notional passives: `"is called"` → `称为`; `"is defined as"` → `定义为`; `"is denoted by"` → `记作`; `"is given by"` → `由……给出`.
  ✗ `损失被计算，然后梯度被反向传播。` → ✓ `先计算损失，再反向传播梯度。`
- **Cap `的` chains at two per noun phrase.** Convert stacked English `of` phrases into verbs or sequential clauses.
  ✗ `网络的第一层的输出的形状` → ✓ `网络第一层输出的形状`.
- **Unpack long English relative clauses (> 20 Hanzi before `的`).** `TRANSLATING.md` §3 permits splitting or joining sentences within a single `<!--en:...-->` block (never across blocks).
  ✗ `我们在上一节中用学习率 0.1 在 Fashion-MNIST 上训练了 10 轮的模型` → ✓ `上一节的模型以 0.1 的学习率在 Fashion-MNIST 上训练了 10 轮；下面我们来评估它。`
- **Drop calqued `一个` articles.** Keep `一个` only where quantity (`1`) matters or when introducing a concrete countable instance; omit it in definitions and predicate nominals.
  ✗ `一个卷积层是一个将输入与一个卷积核做互相关的层。` → ✓ `卷积层对输入和卷积核做互相关运算，并加上标量偏置来产生输出。`
- **Never join verbs or clauses with `和`.** `和` / `与` join noun phrases; verb phrases and clauses take `并`, `而`, `再`, or a comma `，`.
  ✗ `我们计算损失和更新参数。` → ✓ `我们计算损失并更新参数。`
- **Never attach plural `-们` to inanimate nouns or chain `它们`.** Repeat the noun or use `这些` + noun.
  ✗ `模型们`, `它们的参数和它们的梯度` → ✓ `这些模型`, `各模型的参数及其梯度`.
- **Strip `当……时`, `如果……的话`, and `通过……来` boilerplate where plain clauses suffice.**
  `"By minimizing the loss, we obtain…"` → `最小化损失，即可得到……`.
- **Preserve fixed mathematical Chinese connectives verbatim:**
  - Definitions & setup: `设 $x$ 为…`, `令 $x = …$`, `给定…`, `不妨设…` (*without loss of generality* → `不失一般性`), `记作` (*denoted*).
  - Logic & quantifiers: `若……则……`, `仅当` (*only if*), `当且仅当` (*if and only if*), `使得` (*such that*), `对任意` / `对所有` (*for all*), `存在` (*there exists*), `至多` (*at most*), `至少` (*at least*), `至多相差一个常数因子` (*up to a constant factor*).
  - Derivations & probability: `关于 $x$ 的导数` / `对 $x$ 求导` (*with respect to $x$*), `对两边取期望可得` ([§11.2](https://zh-v2.d2l.ai/chapter_optimization/convexity.html)), `由此可得` / `由此可知`, `分别` (*respectively*, placed before the verb), `独立同分布` (*i.i.d.*), `几乎必然` (*almost surely*), `依概率收敛到` (*converges in probability to*), `在期望意义下` (*in expectation*).
- **Orthographic character standard:** Distinguish `的` (attributive), `地` (adverbial: `对称地居中`), `得` (complement: `收敛得更快`); write `其他` (not `其它`), `图像` (not `图象`), `阈值` (not `阀值`), `账号` (not `帐号`), `黏性` / `鲁棒性`, `做互相关` / `做卷积` vs. `作为` / `称作`.

## 2. Punctuation, Spacing, Emphasis, and Cross-References

### 2.1 Punctuation ([GB/T 15834—2011](http://www.moe.gov.cn/jyb_sjzl/ziliao/A19/201001/t20100115_75611.html))

Use full-width Chinese punctuation in Chinese prose; use half-width ASCII punctuation strictly inside math, code spans, numbers, URLs, and pure Latin expressions.

| Mark | Rule | Example |
| :--- | :--- | :--- |
| Comma `，` & Period `。` | Full-width `，` and `。` in prose, including after inline math, inline code, or Latin words. Never `.` or `．` as a Chinese full stop; never put full-width `。` or `，` *inside* `$...$` or `$$...$$` (fixes the [zh.d2l.ai §6.3.1](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/padding-and-strides.html) bug). | `… 是 X[i:i+h, j:j+w] * K 的和。` ; `… $= 19$。` |
| Enumeration comma `、` | `、` between parallel nouns or short phrases (including Latin items), with `和` or `或` before the final item and **no `、` before `和`/`或`**. Omit `、` between adjacent quoted strings (`“猫”“鸡”和“狗”`, [§3.4.1](https://zh-v2.d2l.ai/chapter_linear-networks/softmax-regression.html)). | `"strides, padding, and dilation"` → `步幅、填充和空洞率` ; `"Adam, RMSProp, and SGD"` → `Adam、RMSProp 和 SGD` |
| Colon `：` & Semicolon `；` | Full-width `：` and `；`. A clause ending with `:` before code or a display equation takes `：`; a clause without punctuation before `$$` stays unpunctuated. | `输出形状分别为 $2 \times 2$ 和 $5 \times 7$：` |
| Question `？` & Exclamation `！` | `？` for direct and rhetorical questions (soften motivation pivots naturally with `呢？`, [§7.5.1](https://zh-v2.d2l.ai/chapter_convolutional-modern/batch-norm.html)). Use `！` only if the English has `!`. | `"Why does this work?"` → `这为什么可行？` |
| Parentheses `（）` vs. `()` | Full-width `（）` around glosses, references, math, or code embedded in Chinese prose, with **no inner spaces**. Half-width `()` only inside math/code, figure panel labels `(a)`, or pure Latin strings. | `"black (`0`)"` → `黑色（`0`）` ; `子图 (a)` |
| Shape tuples | Wrap symbolic or named tensor shape tuples in inline code or math using **half-width ASCII `(a, b, c)`** per [`d2l-zh/STYLE_GUIDE.md`](https://github.com/amikey/d2l-zh/blob/master/STYLE_GUIDE.md), never full-width `（批量大小，词数）`. | ``形状为 `(批量大小, 时间步数, 词表大小)` `` or `形状为 $(B, T, \lvert\mathcal{V}\rvert)$` |
| Quotation marks `“…”` & `‘…’` | Curved double `“…”` (`U+201C`/`U+201D`) and nested single `‘…’` (`U+2018`/`U+2019`). Never `「」` / `『』`, never straight `"..."` in prose, and watch orientation (`”训练模式“` in [§7.5.1](https://zh-v2.d2l.ai/chapter_convolutional-modern/batch-norm.html) is a bug). Inside `title="..."` slide attributes, use `“…”` only. | `把互相关称为“卷积”` ; `title="“深”是什么意思？"` |
| Book/paper titles `《》` | `《》` for Chinese works or works cited by an established Chinese title (`《动手学深度学习》`, `《计算机器与智能》`). English titles and link texts stay italicized or linked as in the source, without `《》`. | `[Neural Networks and Deep Learning](http://…)` |
| Em dash `——` vs. En dash `–` | Convert most English `—` asides to `，`, `：`, or `（）`; use two-char `——` (`U+2014 U+2014`, unspaced) at most once per paragraph, never single `—` or Pandoc `---`. Use unspaced en dash `–` (`U+2013`) between co-authors/paired concepts (`Nadaraya–Watson`, `偏差–方差分解`) and year/page spans (`1777–1855`). | `偏置（一个偏移量）会平移该超平面` |
| Ellipsis `……` & Middle dot `·` | Two-char `……` (`U+2026 U+2026`) in Chinese prose; keep `\ldots` / `...` in math/code. Use `·` (`U+00B7`) for transliterated names and slide kickers, never bullet `•` (`U+2022`). | `卡尔·弗里德里希·高斯` |

### 2.2 CJK–Half-Width Spacing: One Uniform Rule

**Decision: Put exactly one half-width ASCII space between any Chinese character and any half-width run—a Latin word, an Arabic numeral, inline math `$...$`, inline code `` `...` ``, or a reference token (``:numref:`...` ``, ``:eqref:`...` ``, ``:exref:`...` ``, ``:cite:`...` ``, ``:citet:`...` ``, `§{...}`). Put NO space adjacent to full-width Chinese punctuation (`，。、；：？！（）“”‘’《》——……`).** Markdown emphasis/link delimiters (`*`, `**`, `[`, `]`) are transparent: apply the rule to the characters they enclose.

**Why this departs from `d2l-ai/d2l-zh` raw `.md` files:**
1. **Hard pipeline gate (`tools/l10n/protect.py` & `TRANSLATING.md` §4):** Pandoc's role reader fails when `:numref:` or `$...$` touches a CJK character, so `l10n check` and `l10n apply` **hard-reject** any unit where a reference role or inline math touches Hanzi (`role or inline math touching a CJK character (add a space)`).
2. **Cross-surface visual consistency:** On [zh.d2l.ai](https://zh.d2l.ai/), Sphinx's CSS artificially padded MathJax and `<code>` spans in HTML while leaving Latin words and digits unspaced. In `d2l-neu`, every unit compiles simultaneously to Quarto HTML, Jupyter/Colab notebooks, Reveal.js slides, editable PowerPoint, Beamer, and XeLaTeX PDFs; typing one space around all half-width runs gives uniform spacing across all six outputs (and `xeCJK` absorbs redundant inter-script spaces cleanly in PDF).
3. **Zero false-positive glossary warnings:** All mixed-script entries in `glossary/terms/zh-Hans.jsonl` carry the spaced canonical form (`Xavier 初始化`, `Frobenius 范数`, `Hadamard 积`, `softmax 回归`, `VC 维`, `KV 缓存`) as `preferred` and retain the unspaced `d2l-zh` form (`Xavier初始化`, etc.) in `alternatives`.

| English | Chinese (`✓` Correct) | Forbidden (`✗`) |
| :--- | :--- | :--- |
| `"In :numref:`sec_why-conv`, we derived…"` | ``在 :numref:`sec_why-conv` 中，我们推导了……`` | ``在:numref:`sec_why-conv`中……`` (hard build error) |
| `"a $28 \times 28$ Fashion-MNIST image"` | `$28 \times 28$ 的 Fashion-MNIST 图像` | `$28 \times 28$的Fashion-MNIST图像` |
| `"(5 parameters total)"` | `（共 5 个参数）` | `（ 共 5 个参数 ）` / `（共5个参数）` |
| `"an accuracy of 92.3%"` | `92.3% 的准确率` | `92.3 % 的准确率` / `92.3%的准确率` |
| `"`Conv2D` registers both parameters"` | `` `Conv2D` 注册了这两个参数 `` | `` `Conv2D`注册了这两个参数 `` |
| `"the Transformer block, GPU memory"` | `Transformer 块`、`GPU 显存` | `Transformer块`、`GPU显存` |

- **No space inside `92.3%` or `180°`**, and **no space touching full-width brackets**: `黑色（`0`）`, `翻转（$\mathbf{K}'$）`.
- **Symbolic hyphenated modifiers (`$L$-光滑`, `$f$-散度`, `$2$-Wasserstein 距离`):** Keep the ASCII hyphen `-` attached directly between the closing `$` and the Chinese modifier when rendering symbolic mathematical prefixes (`$L$-光滑性`, `$(L_0, L_1)$-松弛光滑性`, `$f$-散度`, `Top-$k$ 路由`)—never write `$s$2` (closing `$` followed immediately by a digit is rejected by `protect.py`).
- **One block, one line (no soft line wraps):** Never insert hard newlines mid-paragraph, mid-caption, or mid-bullet in Chinese; Pandoc converts soft newlines between Hanzi into visible ASCII spaces (`改编自 作业 2`). Keep newlines only where structural (numbered sub-items inside an exercise block).

### 2.3 Emphasis Markers & CommonMark Flanking-Delimiter Guardrails

**Decision: Keep `*...*` and `**...**` on the exact semantic target, never add unprompted emphasis, and ALWAYS place trailing punctuation, quotes, and full-width parentheticals OUTSIDE the emphasis markers.**

**Critical CommonMark / Jupyter / Pandoc CJK Parser Trap:** Under CommonMark's right-flanking delimiter rules, a closing `**` or `*` preceded by punctuation (`：`, `。`, `）`, `)`, `”`) **fails to close** if followed immediately by a CJK character (Unicode Category `Lo`, which is neither whitespace nor punctuation)!

| Pattern | Correct (`✓` Safe Everywhere) | Broken (`✗` Fails in CommonMark / Colab / Pandoc) |
| :--- | :--- | :--- |
| Bold lead-in + colon | `- **左上角锚点**：从零开始的下标……` | `- **左上角锚点：**从零开始的下标……` |
| Bold exercise title + period | `1. [code] **手工设计卷积核**。设计几个卷积核。` | `1. [code] **手工设计卷积核。**设计几个卷积核。` |
| Bold term + parenthetical before CJK | `**随机梯度下降**（SGD）是核心算法` | `**随机梯度下降（SGD）**是核心算法` (renders literal `**`!) |
| Quoted emphasized term | `“*卷积*”其实是互相关` | `*“卷积”*其实是互相关` (opening/closing fails!) |
| First-mention gloss | `*边缘图*（edge map）` | `*边缘图（edge map）*` |

*(Note on rendering: Chinese fonts lack true italics. `zh/strings.yml` sets `fonts.emphasis: "bold"`, which renders `*...*` cleanly in bold across HTML, PDFs, and Beamer via `fonts-emphasis.patch` without synthetic oblique shearing. Keep single `*...*` in Markdown where English uses `*...*`.)*

### 2.4 Cross-References and Citations (`xref.py` & Quarto Verified Matrix)

In `d2l-localization`, `zh/strings.yml` configures `xref.ch: "第 {n} 章"`, `xref.sec: "{n} 节"`, `quarto.crossref-fig-prefix: "图"`, `quarto.crossref-tbl-prefix: "表"`, and `quarto.crossref-eq-prefix: "式"`. Because Quarto and `fix_crossref_numbers.py` inject these five prefixes automatically across HTML, `xeCJK` PDF, Reveal.js, Beamer, and PowerPoint, **translators must NEVER write bare `第`, `章`, `节`, `小节`, `图`, `表`, `式`, or `公式` directly before `:numref:` or `:eqref:`** (doing so produced `如图图7.6.2所示` on [zh-v2.d2l.ai §7.6.2](https://zh-v2.d2l.ai/chapter_convolutional-modern/resnet.html) and `公式 式 5.3`; when naming a specific formula or inequality before `:eqref:`, place `:eqref:` inside full-width parentheses: ``Tweedie 公式（:eqref:`eq_tweedie`）``). **Critical exception for `:exref:`:** `d2l-neu/tools/exercise_refs.py` expands ``:exref:`...` `` *before* Quarto into a **bare exercise number** (`4` or `[4](#ex_...)`), without reading `quarto.crossref-exr-title`. Therefore, **ALWAYS write `练习 ` before ``:exref:`...` ``** (except on the second item of a coordinated pair like ``练习 :exref:`ex_a` 与 :exref:`ex_b` ``).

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

- **Unnumbered front-matter references (`chap_preface`, `chap_installation`, `chap_notation`, `chap_introduction`):** Because unnumbered targets print their page title (`前言`, `安装`, `符号`, `引言`), `在 :numref:\`chap_notation\` 中` (`在符号中` or `（见 :numref:\`chap_notation\`）`) reads cleanly—prefer parenthetical `（见 :numref:\`chap_installation\`）` when `在……中` would sound abrupt.
- **Hand-written citations on slides:** Keep `(Luo et al., 2016)` in full-width parentheses `（Luo et al., 2016）` as in English.

### 2.5 Math, Code Spans, and Token Order in Sentences

- **Attach clarifying category nouns to bare symbols/identifiers where helpful:** `卷积核 $\mathbf{K}$`, `学习率 $\eta$`, ``张量 `X` ``.
- **Dimensions before nouns:** Include `的` in body prose (`一个 $2 \times 2$ 的卷积核`), and omit `的` on slides (`$2 \times 2$ 卷积核`).
- **Protected math containing English (`$i^{\textrm{th}}$`, `$\text{gap}_{\text{obs}}$`):** Copy every `$...$` token byte-for-byte (`TRANSLATING.md` §4). Write `$i^{\textrm{th}}$ 层` (do not prepend `第`, which would duplicate `-th`, and do not report it in `NOTES`).
- **Natural Chinese modifier-before-noun token reordering:** Chinese places relative/shape modifiers before the head noun (`"the kernel $\mathbf{K}$ of shape $h \times w$"` → `形状为 $h \times w$ 的卷积核 $\mathbf{K}$`). Keep the English token order when Chinese is equally natural; when keeping English order produces translationese (as flagged against Opus in `evals/zh-conv-layer/RESULTS.md`), **reorder into idiomatic Chinese and list the block hash in `NOTES`** so `l10n apply` accepts the warning cleanly.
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

### 3.2 Continuity with `zh.d2l.ai` (`《动手学深度学习》`) and Harmonized Families

To honor the established voice of [zh.d2l.ai](https://zh.d2l.ai/) and [`d2l-ai/d2l-zh/TERMINOLOGY.md`](https://github.com/d2l-ai/d2l-zh/blob/master/TERMINOLOGY.md) while eliminating internal drift across the 42-chapter second edition, this edition locks the following canonical term families (while registering mainstream synonyms in `glossary/terms/zh-Hans.jsonl` `alternatives` so `l10n check` never raises false-positive warnings):

| Concept Family | Canonical Preferred (`zh-Hans`) | First-Mention Gloss & Mainstream Note | Rationale |
| :--- | :--- | :--- | :--- |
| **Pooling (`pooling`)** | **`汇聚`** (`汇聚层`, `最大汇聚`, `平均汇聚`, `全局平均汇聚`, `注意力汇聚`) | Gloss at §6.5 intro as `*汇聚层*（pooling layer，亦称*池化层*）`; `池化` in `alternatives`. | Matches [`TERMINOLOGY.md`](https://github.com/d2l-ai/d2l-zh/blob/master/TERMINOLOGY.md), 周志华《机器学习》, CNCTST national standard, and Ch. 10 `注意力汇聚` (*attention pooling*). Never write `池运算`/`池操作`. |
| **Normalization (`normalization`) vs. Standardization** | **`规范化`** (`批量规范化`, `层规范化`, `组规范化`, `谱规范化`, `均方根层规范化（RMSNorm）`, `前置规范化（Pre-Norm）`, `后置规范化（Post-Norm）`) | Gloss at §7.3 intro as `*规范化*（normalization，常称*归一化*）`; `归一化` in `alternatives`. Reserve **`标准化`** strictly for zero-mean unit-variance $(x-\mu)/\sigma$, and keep **`归一化常数`** / **`配分函数`** and **`归一化流`** (*normalizing flow*) for probability mass/density integration to $1$. | Matches [`TERMINOLOGY.md`](https://github.com/d2l-ai/d2l-zh/blob/master/TERMINOLOGY.md), [§7.5](https://zh-v2.d2l.ai/chapter_convolutional-modern/batch-norm.html), and [§10.7](https://zh-v2.d2l.ai/chapter_attention-mechanisms/transformer.html), keeping layer/norm scaling distinct from unit-sum probability normalization and $(x-\mu)/\sigma$ standardization. |
| **Dropout & Skip-gram** | **`暂退法`** (`暂退层`, `暂退概率`), **`跳元模型`** (`连续词袋` for CBOW) | Always gloss on first use per page: `*暂退法*（dropout）`, `*跳元模型*（skip-gram）`. | Signature `zh.d2l.ai` v2 terms; enforce consistently so raw `dropout` does not leak into captions. |
| **Tokenization (`token`, `vocabulary`, `tokenizer`)** | **`词元`**, **`词表`**, **`词元化`**, **`分词器`** (text/NLP) / **`词元化器`** (byte-level or multimodal/visual) | `*词元*（token）`, `*分词器*（tokenizer，跨模态语境亦称*词元化器*）` | `词元` is `d2l-zh`'s standard across Mainland LLM texts; `分词器` fits NLP/LLM pipelines while `词元化器` avoids calling image/audio tokenizers “word segmenters”. |
| **Elementwise & Concatenation** | **`按元素`** (`按元素相乘`, paired with `按行`/`按列`); **`连结`** (`concatenate`) | `*连结*（concatenate，亦称拼接）`; `逐元素` and `拼接` in `alternatives`. | 100% consistent in [Notation](https://zh-v2.d2l.ai/chapter_notation/index.html) and Ch. 2–10; `连结` visually contrasts with topological graph/layer **`连接`** (*connection* in `残差连接`, `稠密连接`, `全连接`). Never translate `concatenate` as `连接` or `串联`. |
| **Epoch (`epoch`)** | **`轮`** (`训练 10 轮`, `第 3 轮`, `每轮`) | Gloss once in Ch. 2/3 as `*轮*（epoch）`. | Concise, native measure word from `TERMINOLOGY.md` (avoid clumsy `迭代周期`). |
| **Feature map (`feature map`)** | **`特征图`** (CNN spatial tensor) | Reserve `特征映射` strictly for kernel maps $\phi(\mathbf{x})$ (Ch. 33/40). | Fixes [zh.d2l.ai §6.2.6](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html)'s mid-section flip between `特征映射` and `特征图`. |
| **Lazy initialization (`LazyLinear`)** | **`延迟初始化`** | `*延迟初始化*（lazy initialization）` (`延后初始化` in `alternatives` for legacy *deferred*). | Matches modern PyTorch/JAX `Lazy*` semantics in Ch. 5.3. |
| **Image augmentation** | **`图像增广`** (and `数据增广`) | `*图像增广*（image augmentation，亦称图像增强）` | Matches [`TERMINOLOGY.md`](https://github.com/d2l-ai/d2l-zh/blob/master/TERMINOLOGY.md) and [§13.1](https://zh-v2.d2l.ai/chapter_computer-vision/image-augmentation.html) consistently. |

### 3.3 Bilingual Glosses (`*术语*（english）`)

**Decision: Add the lowercase English term in full-width parentheses immediately after the Chinese term (outside `*...*`) at most ONCE per numbered section page—never in headings, figure/table captions, slides, exercises, or table cells.**

1. **When to gloss:**
   - Whenever the English introduces a defined concept with emphasis (`*finite difference*` → `*有限差分*（finite difference）`);
   - At the first body occurrence on a page of D2L-specific or contested terms whose English original a reader needs for papers/APIs (`暂退法（dropout）`, `汇聚（pooling）`, `规范化（normalization）`, `词元（token）`, `步幅（stride）`, `感受野（receptive field）`, `注意力汇点（attention sink）`, `预填充（prefill）`, `有效吞吐量（goodput）`, `投机解码（speculative decoding）`, `异轨策略（off-policy）`, `自助法（bootstrap）`).
   - Before adding a gloss, check `=== CONTEXT ===`: if an earlier unit of the **same page** already glossed the term, do not repeat it.
2. **Do NOT gloss:** Terms kept in English (`Transformer`, `softmax`, `logit`), basic mathematics/CS vocabulary (`函数`, `矩阵`, `向量`, `导数`, `概率`, `均值`, `方差`, `数组`), or casual passing mentions.
3. **Formatting combinations:**
   - Term + acronym: `*随机梯度下降*（stochastic gradient descent，SGD）` (full-width comma `，` inside `（）`); thereafter use `SGD` wherever English writes `SGD`.
   - Already parenthesized in English: `"a border of zeros (*padding*)"` → `补上一圈零（*填充*，padding）`.
   - Acronym expansion of a retained English name: `*im2col*（image to columns，图像到列）` or `FlashAttention` (no gloss needed when unexpanded).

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

1. **Models, libraries, datasets, organizations, courses, hardware, benchmarks:** Keep exact English (`Fashion-MNIST`, `RTX 4090`, `Hugging Face`, `Stanford CS231n` — ✗ `斯坦福 CS231n`). Exception: pedagogical toy datasets coined by D2L keep their established `zh.d2l.ai` names (`时光机器数据集` for *The Time Machine*, `香蕉检测数据集` for *Banana Detection*, `热狗数据集` for *Hot Dog Recognition*).
2. **People's names in running prose and citations:** Keep Latin script as in the English source, with no honorifics (`教授`, `博士`, `先生`), and **never guess Chinese characters back from romanized names** (`Kaiming He`, `Yann LeCun`, `Srivastava` stay in Latin, avoiding awkward `斯里瓦斯塔瓦等人` in [zh.d2l.ai §4.6.2](https://zh-v2.d2l.ai/chapter_multilayer-perceptrons/dropout.html) and matching `:citet:` output). Even classical names in prose sentences (`Gauss`, `Bayes`, `Fisher`, `Neyman`) stay Latin in running narrative (`Gauss 把最小二乘法建立在概率论基础上`), using Chinese transliterations strictly inside established eponymous mathematical terms below.
3. **Two-Tier Rule for Eponymous Terms:**
   - **Tier 1 — Classical mathematical/statistical household names (transliterated inside terms, joined by unspaced en dash `–` when paired):**
     `高斯` (`高斯分布`, `高斯过程`, `高斯核`), `贝叶斯` (`贝叶斯定理` — never `Bayes定理`, `朴素贝叶斯`), `马尔可夫` (`马尔可夫链`, `马尔可夫决策过程`, `马尔可夫不等式`), `拉格朗日` (`拉格朗日函数`, `拉格朗日乘子`), `牛顿` (`牛顿法`, `拟牛顿法`), `泰勒` (`泰勒展开`), `伯努利` (`伯努利分布`), `泊松` (`泊松分布`), `欧拉` (`欧拉法`), `傅里叶` (`傅里叶变换`), `拉普拉斯` (`拉普拉斯分布`, `拉普拉斯平滑`), `欧几里得` (`欧几里得距离`, `欧氏距离`), `香农` (`香农熵`), `玻尔兹曼` (`玻尔兹曼分布`), `朗之万` (`朗之万动力学`), `雅可比` (`雅可比矩阵`, `雅可比向量积`), `海森` (`海森矩阵`; `黑塞矩阵` in `alternatives`), `利普希茨` (`利普希茨连续`, `利普希茨常数`), `贝尔曼` (`贝尔曼方程`, `贝尔曼最优方程`), `蒙特卡罗` (`蒙特卡罗估计`, `哈密顿蒙特卡罗`), `费希尔` (`费希尔信息矩阵`), `柯西–施瓦茨不等式`, `克拉美–罗下界`, `霍夫丁不等式`, `伯恩斯坦不等式`, `切比雪夫不等式`, `福克–普朗克方程`, `龙格–库塔法`, `卡鲁什–库恩–塔克条件` (`KKT 条件`), `格拉姆矩阵` (`Gram 矩阵`), `齐普夫定律`.
   - **East Asian names inside mathematical terms (kanji/hanzi restored):** `伊藤积分` / `伊藤引理` / `伊藤随机微分方程` (*Itô*), `欧拉–丸山格式` (*Euler–Maruyama* — never `马鲁亚马`).
   - **Tier 2 — Matrix products/norms, modern ML/DL methods, and 3-author or recent theorems (keep Latin + 1 space before Chinese head noun):**
     `Frobenius 范数`, `Hadamard 积`, `Jensen 不等式`, `Cholesky 分解`, `Toeplitz 矩阵`, `Krylov 子空间`, `Rademacher 复杂度`, `Wasserstein 距离` (`$2$-Wasserstein 距离`), `Total Variation` → `全变分`, `Nesterov 动量`, `Huber 损失`, `Tikhonov 正则化`, `Xavier 初始化`, `He 初始化` (`Kaiming 初始化`), `Nadaraya–Watson 核回归`, `Bahdanau 注意力`, `Luong 注意力`, `Newton–Schulz 迭代`, `Tweedie 公式`, `Stein 引理` / `Stein 悖论` / `核化 Stein 差异`, `McNemar 检验`, `Welch t 检验`, `Bonferroni 校正`, `Benjamini–Hochberg 过程`, `Wald 区间`, `Student t 分布` (`t 分布`), `Eckart–Young–Mirsky 定理`, `Gershgorin 圆盘定理`, `Marchenko–Pastur 定律`, `Benamou–Brenier 定理`, `Donsker–Varadhan 表示`, `Barber–Agakov 下界`, `Ville 不等式`, `Slater 条件`, `Armijo 条件`, `Polyak 平均`.
4. **Book title & structural labels:** Keep *Dive into Deep Learning* in English where citing the English edition (or `《动手学深度学习》` on the Chinese landing page/chrome); `"this book"` → `本书`. Translate structural headings with fixed terms: `前言` (*Preface*), `安装` (*Installation*), `符号` (*Notation*), `引言` (*Introduction*), `小结` (*Summary*), `练习` (*Exercises*), `讨论` (*Discussions*), `延伸阅读` (*Further Reading*), `参考文献` (*References*), `定理` (*Theorem*), `命题` (*Proposition*), `引理` (*Lemma*), `推论` (*Corollary*), `定义` (*Definition*), `证明` (*Proof*), `注` (*Remark*), `例` (*Example*).

## 6. Block Kinds, Slides (`<= 720 px`), Captions, Exercises, and Callouts

Every deck in `d2l-neu` builds Reveal.js HTML, editable PowerPoint (`pptx-scripts.patch` measures East Asian Wide glyphs at full CJK width with 1.45×/1.6× line pitch), and XeLaTeX Beamer PDFs, gated at `scrollHeight <= 720 px`.

| Block `kind` | Formatting & Density Rule | Example |
| :--- | :--- | :--- |
| `heading` | Concise noun phrase or verb–object phrase (`训练模型`, `从零开始实现`, `简洁实现`); no trailing `。`, no English gloss, no stacked `的`. Questions keep `？`. Avoid 1-character headings (`"The Layer"` → `卷积层` or `层的定义`, never bare `层`). | `"Convolutions for Images"` → `图像卷积` ; `"Why Depth Helps"` → `为什么深度有效` |
| `caption` | Body register without `我们`/`你`; keep `(a)`, `(b)` panel markers; end with `。` if and only if the English caption ends with `.`. | `"Two-dimensional cross-correlation. The shaded portions are…"` → `二维互相关运算。阴影部分是……` |
| `slide_title` & `kicker` | Crisp noun/action phrase **≤ 18–20 CJK chars**; no trailing `。`. Render `"A vs. B"` as `A 与 B` (or `A 对比 B`), `"&"` as `与`, `"<Title> (cont.)"` as `<标题>（续）` (full-width parens, no space), `"Summary & Key Takeaways"` as `小结与核心要点`, `"Summary: X"` as `小结：X`, `"Concept Check"` as `概念自测`. Copy cover kickers `[Dive into Deep Learning · §N.M]{.kicker}` unchanged (rewritten by `gen_slides.py`). | `title="The 2D Cross-Correlation Operation"` → `title="二维互相关运算"` ; `title="Backpropagation (cont.)"` → `title="反向传播（续）"` |
| `slide_text` | Compact statements; drop `我们`, `你`, and dispensable `的`/`一个`/`了`; match 1-line English bullets in 1 line (**≤ 24–28 CJK-equiv. chars/line** full-width slide; **≤ 13–15 CJK-equiv. chars/line** inside `::: {.cols}` two-column slides); end with `。` iff the English bullet ends with `.`. Bold lead-in colon goes **outside** `**...**` (`- **学习与手工设计**：…`). | `"- **Absorbing the bias:** Appending a ones column reduces the affine map to a single matrix product."` → `- **吸收偏置项**：附加全 1 列可将仿射映射简化为单次矩阵乘法。` |
| `exercise` | Bare imperative without `请` (`证明`, `推导`, `实现`, `计算`, `比较`, `说明`, `验证`); direct questions end with `？`; use `你` where English writes `"you"`. Keep `[code]`, `[extended]`, `●` / `●●`, and indented `:exlabel:` unchanged; place `。` outside bold exercise titles (`1. [code] **缩小样本均值**。…`). Render `"Hint:"` / `"Hint for (b):"` as `提示：` / `（b）的提示：` and `"Adapted from…"` as `改编自……`. | `"1. [code] **Shrinking the sample mean.** Extend the simulation…"` → `1. [code] **收缩样本均值**。将正文中的模拟扩展到……` |
| `tab_note` | Body register describing **only** that tab's framework; never compare frameworks (`GEMINI.md` Rule 1); keep API names in inline code. | `"In PyTorch, this method is called permute."` → ``在 PyTorch 中，该方法称为 `permute`。`` |
| `note` / `div_title` | Match surrounding register. Fixed callout labels: `**Note:**` → `**注记**：` (or `**注意**：`), `**Warning:**` → `**警告**：`, `**Tip:**` → `**技巧**：` (**never `提示`**, which collides with LLM *prompt* and exercise *Hint*!), `**Answers:**` → `**答案**：`. | `Tip: Exploring Framework APIs.` → `技巧：探索框架 API。` |
| `table_row` | Concise noun phrases; preserve pipe (`&#124;`) cell count (`protect.py` hard error) and format numbers/units per §4. | `Training time` / `24 GiB` → `训练时间` / `24 GiB` |

## 7. Known Pitfalls, Sense Disambiguations, and `zh.d2l.ai` Errata

### 7.1 Polysemous English Terms (Sense-by-Sense Mandatory Mappings)

| English | Sense → Mandatory Chinese | Never Write (`✗` Collision / Mistranslation) |
| :--- | :--- | :--- |
| **accuracy / precision / recall** | Classification accuracy → `准确率`; positive predictive value → `精确率` (`查准率` in `alternatives`); sensitivity/TPR → `召回率` (`查全率`); floating-point numeric precision → `精度` (`单精度`, `半精度`, `混合精度`, `低精度训练`) | Bare `精度` for classification accuracy or precision |
| **activation** | Layer output values → `激活值` (`活性值` in `alternatives`); nonlinear function → `激活函数`; `"3 nonlinear activations"` (counting operations) → `3 次非线性激活` (note in `NOTES` if `glossary.py` warns) | `激活值` for the function; `激活参数` confusion (`active parameters` in MoE → `激活参数量` / `活跃参数`) |
| **attention pooling vs. attention sink** | Nadaraya–Watson / Ch. 10 weighted value aggregation → `注意力汇聚`; Ch. 11 KV-cache initial-token sink → **`注意力汇点`** | `注意力汇聚` for *attention sink* (fatal Ch. 10/11 collision!); `注意力水槽` |
| **bias** | Layer intercept $b$ → `偏置`; estimator $\mathbb{E}[\hat\theta]-\theta$ → `偏差` (`无偏`, `偏差–方差分解`); architectural assumption → `归纳偏置`; social/dataset → `偏见` | `偏差` for layer $b$; `偏见` for statistical bias |
| **bootstrap / bootstrapping** | Statistical resampling (Ch. 36.5) → **`自助法`** (`自助重采样`); RL TD target update from an estimate (Ch. 14.3) → **`自举`** | Mixing `自助法` and `自举` |
| **bound (`*-bound` systems)** | Roofline hardware bottlenecks (Ch. 13 / Ch. 22): `compute-bound` → **`计算受限`**, `memory-bandwidth-bound` → **`访存带宽受限`** (`访存受限`), `overhead-bound` → **`开销受限`**, `latency-bound` → **`延迟受限`**; mathematical inequality → `上界` / `下界` (`并集界` for *union bound*) | `计算绑定` / `内存绑定` (`绑定` = CPU core affinity); `联盟` for *union bound* |
| **checkpointing** | Saving weights to disk → `检查点` (`保存检查点`); backward-pass activation recomputation (Ch. 13.4) → **`激活检查点`** (`激活重计算` / `梯度检查点`) | `模型检查点` for activation recomputation |
| **critic vs. discriminator** | Actor–Critic RL value network (Ch. 15) → `评论员` / `价值评估器` (`演员–评论员`, *Actor–Critic*); WGAN / IPM unconstrained real-valued network (Ch. 16) → **`评判器`**; binary real/fake classifier → **`判别器`** | Calling WGAN's unconstrained critic `判别器` |
| **dense** | `dense layer` → `全连接层` (or `稠密层`); `dense matrix / retrieval / block` → `稠密矩阵` / `稠密检索` / `稠密块` | `密集层` in formal definitions |
| **downsample vs. subsample** | Spatial/temporal resolution reduction (CNN/audio) → **`下采样`**; frequent-word / dataset random subsampling (NLP/statistics) → **`子采样`** | Collapsing both into `下采样` ([zh.d2l.ai §14.3.2](https://zh-v2.d2l.ai/chapter_natural-language-processing-pretraining/word-embedding-dataset.html) bug) |
| **edge vs. border vs. boundary** | Image intensity discontinuity → `边缘` (`边缘检测`, `边缘图`); graph edge → `边`; outer image frame → `图像边界` (`填充一圈零`); classification surface → `决策边界` | `边` for image edges; `边缘` for decision boundary |
| **eigenvector vs. feature vector** | Both are `特征向量` in Chinese! On any page where both appear, gloss both on first use and disambiguate explicitly as `矩阵的特征向量` vs. `样本的特征向量` | Unexplained collision in PCA/spectral ML sections |
| **entry / element / component / term / unit** | Tensor/matrix entry → `元素`; vector coordinate → `分量` (or `元素`); algebraic sum/loss term → `项` (`交叉项`, `正则化项`); neural unit → `单元` (`隐藏单元`) | `条目`/`入口` for matrix entry; `术语` for algebraic *term*! |
| **error vs. mistake / bug** | Quantitative discrepancy → `误差` (`训练误差`, `泛化误差`, `标准误` for *standard error*, `均方误差`); classification error rate → `错误率`; Type I / II error → `第一类错误` / `第二类错误`; code exception/bug → `错误` / `缺陷` | `标准误差` where statistical *standard error* (`标准误`, `se`) is contrasted with population SD (`标准差`) |
| **example / sample / instance** | Dataset item → `样本` (`训练样本`); `"for example"` → `例如`; worked pedagogical example → `例子` / `示例`; random draw verb → `采样` (exception: fixed statistical noun `抽样分布` *sampling distribution*, `抽样误差` *sampling error*) | `取样`; `样本分布` for *sampling distribution* (`抽样分布`!) |
| **feature** | ML input/learned representation → `特征` (`特征图`, `特征向量`, `特征工程`); software capability → `功能` / `特性` | `功能` for ML features ([zh.d2l.ai §11.7](https://zh-v2.d2l.ai/chapter_optimization/adagrad.html) bug) |
| **goodput vs. throughput** | Raw tokens/examples per second → `吞吐量`; useful fault-free / SLO-compliant throughput (Ch. 23.10, Ch. 30, Ch. 39.7) → **`有效吞吐量`** (`goodput`) | `好吞吐量` or bare `吞吐量` |
| **hidden vs. latent** | Network layer/RNN state → `隐藏层`, `隐状态`, `隐藏单元`; probabilistic unobserved variable/space (EM, VAE, LDM, MLA) → **`潜在`** (`潜在变量`, `潜在空间`, `潜在扩散`, `多头潜在注意力`) | Collapsing `latent` and `hidden` on pages contrasting both |
| **inference** | Running a trained model (Ch. 5, Ch. 29–30) → **`推理`** (`推理延迟`, `投机解码`); statistical/Bayesian/causal/NLI reasoning (Ch. 15, Ch. 36) → **`推断`** (`统计推断`, `贝叶斯推断`, `变分推断`, `自然语言推断`); shape auto-deduction → `自动推断` | `自然语言推理` (D2L locks `自然语言推断`); `贝叶斯推理` |
| **kernel** | Convolution → `卷积核` (`核大小`); kernel methods / GP covariance → `核函数`, `核矩阵`, `核技巧`; Markov transition → `转移核`; GPU / CUDA / OS execution code → **`内核`** (`CUDA 内核`, `内核融合` / `算子融合`, `内核启动`); linear-map null space → `核` (`零空间`) | `内核` for convolution kernel ([zh.d2l.ai §6.2.1](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html) bug); `核函数启动` for GPU *kernel launch* |
| **loss / cost / objective / risk** | Four distinct terms: `损失` (`损失函数`), `代价` (`代价函数`; hardware/financial expense → `成本`, e.g., `推理成本`), `目标函数`, `风险` (`经验风险`, `结构风险`) | Merging `损失`, `代价`, and `风险` |
| **memory** | Host CPU RAM → `内存` (`主存`); GPU device memory → `显存` (`高带宽显存 HBM`, `显存占用`); recurrent/cognitive memory → `记忆` (`记忆元` in LSTM, `长短期记忆网络`) | `记忆体` (Taiwan usage); bare `显存` for *memory footprint* (`显存占用`) |
| **off-policy vs. offline RL** | `on-policy` / `off-policy` → **`同轨策略`** / **`异轨策略`** (`同策略` / `异策略` in `alternatives`); `offline RL` (Ch. 15.7) → **`离线强化学习`** | `离线策略` for *off-policy* (collides head-on with `离线强化学习`!) |
| **patch** | Image/spacetime ViT/DiT token region → **`图像块`** (subsequent short reference in the same paragraph: `块`, `分块化` for *patchify*); code diff → `补丁` | `补丁` for ViT *image patch* |
| **preconditioning vs. preprocessing** | Matrix/gradient curvature rescaling (Ch. 9, Ch. 11, Ch. 35) → **`预条件`** / **`预条件子`** (*preconditioner*); data cleaning/feature preparation → **`预处理`** (`数据预处理`) | `预处理` / `预处理器` for *preconditioning* ([zh.d2l.ai Ch. 11](https://zh-v2.d2l.ai/chapter_optimization/adam.html) bug) |
| **prefill & decode** | LLM serving prompt pass → **`预填充`** (`分块预填充` *chunked prefill*, `预填充–解码分离` *PD disaggregation*); autoregressive token generation → **`解码`** | `预填` or leaving `prefill` untranslated in prose |
| **return / recall / state (verbs/adjectives)** | RL discounted sum → `回报`, function output → `返回` / `返回值`; `"recall that"` → `回想一下` / `前面讲过`; `"state of the art"` → `最先进的` / `当前最优的`; stochastic `"stationary"` → **`平稳`** (never `静止`!) | `回报` for Python `returns`; `州` for `state`; `静止` for stationary process |
| **ridge point (Roofline)** | Roofline knee $I^* = P/\beta$ (Ch. 13.1) → **`屋脊拐点`** (short `拐点`, paired with `Roofline 模型` and `算术强度` *arithmetic intensity*) | `岭点` (confuses with ridge regression `岭回归`) |
| **score / score function** | Stein/Hyvärinen density gradient $\nabla_{\mathbf{x}}\log p(\mathbf{x})$ (Ch. 17, Ch. 37–38) → **`分数函数`** (`去噪分数匹配`); Fisher likelihood gradient $\nabla_\theta \log p_\theta$ (Ch. 14.7, Ch. 36.6) → **`计分函数`** (`得分函数` in `alternatives`); attention compatibility $a(\mathbf{q},\mathbf{k})$ (Ch. 10) → **`注意力评分函数`** / **`注意力分数`**; benchmark metric → `分数` (`BLEU 分数`, `F1 分数`) | Mixing `得分` and `分数` randomly within one chapter |
| **sharding vs. slicing vs. partition** | Distributed state partitioning (ZeRO/FSDP, Ch. 13.7, Ch. 23.2) → **`分片`** (`完全分片数据并行`); tensor indexing `X[1:3]` → **`切片`**; statistical `partition function` $Z(\theta)$ → **`配分函数`** | `切片` for sharding; `分区函数` / `分割函数` for *partition function* |
| **smooth vs. smoothing** | Differentiability / Lipschitz gradient curvature (`$L$-smooth`, Ch. 35) → **`光滑`** (`$L$-光滑`); statistical averaging/regularization (`label smoothing`, `Laplace smoothing`) → **`平滑`** (`标签平滑`, `拉普拉斯平滑`) | Mixing `光滑` and `平滑` in optimization proofs |
| **step size vs. stride vs. learning rate** | Optimization step length → `步长`; convolution/pooling slide interval → `步幅`; gradient multiplier $\eta$ → `学习率` | `步长` for convolution *stride* |
| **translation** | Spatial shift (Ch. 6) → **`平移`** (`平移不变性`, `平移等变性`); natural language (Ch. 9/10) → **`翻译`** (`机器翻译`) | `翻译不变性` |
| **value** | RL state/action value → `价值` (`状态价值函数`, `动作价值函数`); attention $\mathbf{V}$ or scalar quantity → `值` | `价值` for attention $\mathbf{V}$ |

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
| English idioms translated literally | Translate the technical meaning | `"from scratch"` → `从零开始` ; `"under the hood"` → `在底层` / `在内部` ; `"out of the box"` → `开箱即用` ; `"rule of thumb"` → `经验法则` ; `"sanity check"` → `合理性检查` ; `"cherry-picking"` → `挑拣有利结果` ; `"workhorse"` → `主力方法` / `常用工具` |

### 7.3 Twenty Verifiable Bugs in `zh.d2l.ai` Never to Copy Forward

When consulting [zh.d2l.ai](https://zh.d2l.ai/) (`d2l-ai/d2l-zh`) for parallel phrasing, **never** carry over these documented v2 defects:
1. [Notation](https://zh-v2.d2l.ai/chapter_notation/index.html): `‖⋅‖_p : ： L_p 正则` → must be **`$L_p$ 范数`** (not `正则`).
2. [§1.3.1.2](https://zh-v2.d2l.ai/chapter_introduction/index.html): `二项分类` / `多项分类` → must be **`二元分类`** / **`多类分类`**.
3. [§1.3.4](https://zh-v2.d2l.ai/chapter_introduction/index.html): `学分分配（credit assignment）` → must be **`信用分配`** (or `信度分配`).
4. [§2.6.2](https://zh-v2.d2l.ai/chapter_preliminaries/probability.html): `Bayes定理` mixed with `贝叶斯定理` → always **`贝叶斯定理`**.
5. [§3.4.2](https://zh-v2.d2l.ai/chapter_linear-networks/softmax-regression.html): `未规范化的预测（logit）` treated as a lemma → lemma is **`logit`** (gloss `对数几率，即未规范化的预测分数` on first introduction).
6. [§4.7.3](https://zh-v2.d2l.ai/chapter_multilayer-perceptrons/backprop.html): `换位（transposition）` → must be **`转置`**.
7. [§6.2.1](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html): `由内核的高度和宽度决定` → must be **`卷积核`** (not OS `内核`).
8. [§6.2.4](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html): incomplete `边缘检测器足以。` → must be **`边缘检测器就足够了。`**
9. [§6.2.6](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html): `输出的卷积层有时被称为特征映射` → mistranslates *"convolutional layer output"* and flips to `特征图`; write **`卷积层的输出有时称为特征图`**.
10. [§6.5](https://zh-v2.d2l.ai/chapter_convolutional-neural-networks/pooling.html): `降低对空间降采样表示的敏感性` → misparses *"and of spatially downsampling representations"*; write **`并对表示进行空间下采样`**.
11. [§7.6.2](https://zh-v2.d2l.ai/chapter_convolutional-modern/resnet.html) & [§4.7.3](https://zh-v2.d2l.ai/chapter_multilayer-perceptrons/backprop.html): `如图图7.6.2所示` / `计算图图4.7.1` → never prepend `图` before `:numref:`.
12. [§7.7.1](https://zh-v2.d2l.ai/chapter_convolutional-modern/densenet.html): `不需要添加术语，而是将它们连接起来` → algebraic *terms* = **`将各项相加`**, and `concatenate` = **`连结`** (not `添加术语` / `连接`!).
13. [§8.1.1](https://zh-v2.d2l.ai/chapter_recurrent-neural-networks/sequence.html): `静止的（stationary）` → must be **`平稳的`**.
14. [§8.4.4](https://zh-v2.d2l.ai/chapter_recurrent-neural-networks/rnn.html): `调和平均数` for perplexity's *geometric mean* → must be **`几何平均数`**.
15. [§9.2.1](https://zh-v2.d2l.ai/chapter_recurrent-modern/lstm.html): heading `忘记门` vs. body `遗忘门` → always **`遗忘门`**.
16. [§10.4](https://zh-v2.d2l.ai/chapter_attention-mechanisms/bahdanau-attention.html): `注意力集中` / `注意力池` / `注意力池化` drift → always **`注意力汇聚`**.
17. [§11.3–11.10](https://zh-v2.d2l.ai/chapter_optimization/adam.html): `预处理（preconditioning）` / `功能（feature）` → must be **`预条件` / `预条件子`** and **`特征`**.
18. [§12.4–12.5](https://zh-v2.d2l.ai/chapter_computational-performance/hardware.html): `错误共享（false sharing）` and bare `显存（memory footprint）` → must be **`伪共享`** and **`显存占用` / `内存占用`**.
19. [§14.3–14.8](https://zh-v2.d2l.ai/chapter_natural-language-processing-pretraining/bert.html): `下采样` for word *subsampling* and `训练前准备` for *pretraining* → must be **`子采样`** and **`预训练`**; unify `masked` on **`掩蔽`** (`掩蔽语言模型`, `掩蔽自注意力`).
20. [§16.1.1](https://zh-v2.d2l.ai/chapter_appendix-tools-for-deep-learning/jupyter.html): `标记单元格` for *Markdown cell* → must be **`Markdown 单元格`**.

### 7.4 Mainland Simplified Chinese vs. Taiwan/HK Usage

In Mainland linear algebra, **`行` is a horizontal row and `列` is a vertical column** (Taiwan usage reverses them—never confuse row/column orientations!). Always use Mainland IT/math terms:

| Mainland (`✓` Use) | Taiwan/HK (`✗` Never Use) | Mainland (`✓` Use) | Taiwan/HK (`✗` Never Use) |
| :--- | :--- | :--- | :--- |
| `网络`, `程序`, `代码` | `网路`, `程式`, `程式码` | `软件`, `硬件`, `内存`, `显存` | `软体`, `硬体`, `记忆体`, `显示记忆体` |
| `信息`, `数据`, `文件`, `字节` | `资讯`, `资料`, `档案`, `位元组` | `默认`, `调用`, `线程`, `链接` | `预设`, `呼叫`, `执行绪`, `连结` (for URL link) |
| `函数`, `变量`, `对象`, `数组`, `字符串` | `函式`, `变数`, `物件`, `阵列` (except hardware `脉动阵列`), `字串` | `算法`, `优化`, `概率`, `标量`, `采样`, `向量` | `演算法`, `最佳化`, `机率`, `纯量`, `取样`, `矢量` (except fixed `矢量化` alt) |

## 8. Canonical Part and Chapter Titles (2nd Edition, Ch. 1–42)

Repeat these exact part and chapter titles everywhere they are named across headings, prose, slides, and tables:

- **Front matter:** `前言` (*Preface*) · `安装` (*Installation*) · `符号` (*Notation*) · `引言` (*Introduction*).
- **基础篇 (*Basics*, Ch. 1–8):** `1 预备知识` · `2 线性回归` · `3 线性分类` · `4 多层感知机` · `5 深度学习计算` (*Computation*) · `6 卷积神经网络` · `7 现代卷积神经网络` · `8 序列模型`.
- **进阶篇 (*Advanced*, Ch. 9–17):** `9 优化算法` · `10 注意力机制` · `11 Transformer` · `12 状态空间模型` · `13 计算性能` · `14 强化学习` · `15 深度强化学习` · `16 生成对抗网络` · `17 扩散模型`.
- **语言模型 (*Language Models*, Ch. 18–31):** `18 使用预训练语言模型` · `19 编码器、嵌入与检索` · `20 语言模型数据` · `21 预训练` · `22 训练与推理硬件` · `23 跨节点并行` · `24 微调` · `25 偏好优化与强化学习` · `26 蒸馏与推理` · `27 智能体与工具调用` · `28 模型压缩` · `29 高效推理` · `30 服务系统` · `31 前沿架构`.
- **图像模型 (*Image Models*, Ch. 32):** `32 计算机视觉`.
- **深度学习数学基础 (*Mathematics for Deep Learning*, Ch. 33–38):** `33 线性代数` · `34 微积分与自动微分` · `35 优化理论` (distinct from Ch. 9 `优化算法`) · `36 概率与统计学习` · `37 信息论与散度` · `38 动力学：微分方程与生成流`.
- **深度学习工具 (*Tools for Deep Learning*, Ch. 39):** `39 深度学习工具`.
- **历史归档 (*Attic*, Ch. 40–42):** `40 高斯过程` · `41 超参数优化` · `42 推荐系统`.

## 9. Conventions from Chapter & Slide Patterns

1. **Recurring section titles:** Fix recurring titles across the whole book: `"Implementation from Scratch"` → `从零开始实现` (`线性回归的从零开始实现`); `"Concise Implementation"` → `简洁实现`; `"Further Reading"` → `延伸阅读`; `"Summary"` → `小结`; `"Exercises"` → `练习`; `"Discussions"` → `讨论`.
2. **Architecture chapter titles:** Keep Latin proper names singular (`"Transformers"` → `Transformer`, `"Vision Transformer (ViT)"` → `视觉 Transformer（ViT）` in prose, `Vision Transformer (ViT)` or `视觉 Transformer` in headings).
3. **Controlled comparisons on slides and figures:** Preserve the exact controlled quantity from the English source—distinguish `参数量相同` (*matched parameter count*), `激活参数量相同` (*matched active parameters* in MoE), and `每词元浮点运算量（FLOPs）相同` (*matched FLOPs per token*).
4. **Collective communication & distributed systems:** Pair standard Chinese terms with the canonical English collective name at first mention per section: `全归约（All-Reduce）`, `环形全归约（Ring All-Reduce）`, `归约散播（Reduce-Scatter）`, `全收集（All-Gather）`, `全对全通信（All-to-All）`. Distinguish per-GPU metrics (`单卡吞吐量`) from cluster-wide metrics (`集群总吞吐量`).
5. **LLM serving & quantization:** Pair `预填充` (*prefill*) and `解码` (*decode*); define `首词元延迟（time to first token，TTFT）` and `每输出词元耗时（time per output token，TPOT）` once at chapter entry and use `TTFT` / `TPOT` thereafter; distinguish `权重量化` (*weight-only quantization*), `激活量化` (*activation quantization*), `KV 缓存量化` (*KV-cache quantization*), `训练后量化（PTQ）`, and `量化感知训练（QAT）`.
6. **Inclusive chapter/section ranges in prose:** Write ``从 :numref:`chap_preliminaries` 到 :numref:`chap_computation` `` (rendering `从第 1 章到第 5 章`) rather than `–` between two `:numref:` roles; for two separate items, write ``:numref:`sec_a` 和 :numref:`sec_b` ``.

## 10. Verified Build & Localization Settings (`languages.yml` & `zh/strings.yml`)

All CJK build features flagged as pending in the 2026-11-26 draft are **implemented and active** in `tools/l10n/`:

1. **`languages.yml` (`zh` entry):** Uses the standard `CheckOptions` defaults (`dir: ltr`, `check.cjk_adjacent: letters`, `check.thousands: keep`, `check.numbers: warning`, `check.order: warning`, `forum: own`, `forum_category: 16`, `typography` unset).
2. **`zh/strings.yml` (`D2L_LOCALE_FILE`):**
   - **Fonts:** `fonts.html.sans` loads `'Source Sans 3', 'Noto Sans SC', 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', sans-serif` (`fonts.html.google: ["Noto Sans SC:wght@400;500;700"]`); `fonts.pdf.cjk: "Noto Serif CJK SC"`, `fonts.pdf.cjk_sans: "Noto Sans CJK SC"`, `fonts.pdf.cjk_mono: "Noto Sans Mono CJK SC"`; `fonts.emphasis: "bold"` (via `fonts-emphasis.patch`); `pdf.lang: null` (XeLaTeX `xeCJK` handles CJK line breaking and spacing directly without `babel`).
   - **Cross-reference templates (`tools/l10n/xref.py` & `labels.py`):**
     - `xref.sec: "{n} 节"` → rewrites section/subsection links to `9.2 节` and `9.1.1 节` across HTML, search index, and XeLaTeX PDFs (while slides retain `§9.2` via `§{sec_...}`).
     - `xref.ch: "第 {n} 章"` → rewrites chapter links, chapter openings, and PDF running heads to `第 3 章`.
     - `quarto.crossref-fig-prefix: "图"`, `quarto.crossref-tbl-prefix: "表"`, `quarto.crossref-eq-prefix: "式"`, `quarto.callout-tip-title: "技巧"`.
   - **PowerPoint CJK metrics:** Handled automatically by `tools/l10n/tag-patches/pptx-scripts.patch` using `fonts.pdf.cjk_sans` and East Asian Wide character widths.
   - **Scope placeholders (`tools/l10n/scope.py`):** `l10n.english_marker: "（英文版）"`, `l10n.chapter_not_translated: "本章尚未翻译，可阅读英文原版："`, `l10n.part_not_translated: "本分篇尚未翻译，各章可阅读英文原版："`.

## 11. Whole-Book `scope: all` Alignment with `zh-v2.d2l.ai` (*Language Models*, *Image Models*, and *Attic*)

Under `languages.yml` (`DESIGN.md` §13), `zh` sets `scope: all` (all `294` book files, `39,272` translatable prose blocks at `100.0%` under `pinned: en-2026.12.02`), covering *Language Models*, *Image Models*, and *Attic* (`58` prose files + `1` legacy library file) alongside Front Matter, *Basics*, *Advanced*, *Mathematics for Deep Learning*, and *Tools* (`235` files). Because *Language Models* (under the `en-2026.12.02` v1 NLP profile) and *Image Models* preserve first-edition D2L chapters alongside new second-edition lecture slides and exercises, those notebooks reuse Stratum A prose and section titles from [`zh-v2.d2l.ai`](https://zh-v2.d2l.ai/) while filtering out all Stratum B glitches documented below:

1. **Language Models (`en-2026.12.02` profile: v1 NLP Pretraining & Applications, 20 files):**
   - **Pretraining ([`zh-v2.d2l.ai/chapter_natural-language-processing-pretraining/`](https://zh-v2.d2l.ai/chapter_natural-language-processing-pretraining/index.html), 11 files):** Part title `语言模型`; chapter title `自然语言处理：预训练`; section titles `词嵌入（word2vec）`, `近似训练`, `用于预训练词嵌入的数据集`, `预训练 word2vec`, `全局向量的词嵌入（GloVe）`, `子词嵌入`, `词的相似性和类比任务`, `来自 Transformer 的双向编码器表示（BERT）`, `用于预训练 BERT 的数据集`, `预训练 BERT`.
     - *Keep from `zh-v2`:* `跳元模型` (*skip-gram*), `连续词袋（CBOW）模型`, `中心词` / `上下文词`, `负采样`, `分层 softmax`, `子词嵌入`, `字节对编码（BPE）`, `词的相似性` / `词的类比`.
     - *Fix vs. `zh-v2`:* Replace §14.3.2 `下采样` (frequent-word *subsampling*) with **`子采样`** (§7.1); replace §14.8 `训练前准备` with **`预训练`**, drop plural `-s` in `来自 Transformers` → `来自 Transformer`, unify `掩码`/`遮蔽` on **`掩蔽语言模型（MLM）`** and **`下一句预测（NSP）`**, and apply §2.2 CJK–ASCII spacing (`预训练 word2vec`, `预训练 BERT`).
   - **Applications ([`zh-v2.d2l.ai/chapter_natural-language-processing-applications/`](https://zh-v2.d2l.ai/chapter_natural-language-processing-applications/index.html), 8 files):** Chapter title `自然语言处理：应用`; section titles `情感分析及数据集`, `情感分析：使用循环神经网络`, `情感分析：使用卷积神经网络`, `自然语言推断与数据集`, `自然语言推断：使用注意力`, `针对序列级和词元级应用微调 BERT`, `自然语言推断：微调 BERT`.
     - *Keep from `zh-v2`:* `情感分析`, `自然语言推断` (`前提` / `假设` / `蕴涵` / `矛盾` / `中性`), `斯坦福自然语言推断（SNLI）数据集`, `单文本分类` / `文本对分类`, `序列级` / `词元级`.
     - *Fix vs. `zh-v2`:* Fix §15.6.1 acronym casing `COLA` → **`CoLA`** (*Corpus of Linguistic Acceptability*, `语言可接受性语料库`), fix ungrammatical `它的要求判断` → `它要求判断给定句子在语法上是否可接受`, and replace `汇聚`/`池化` drift in CNN text classification (`最大时间汇聚` *max-over-time pooling*) consistently with **`汇聚`**.

2. **Image Models (`chapter_image-models` & `chapter_computer-vision`, 16 files):**
   - **Computer Vision ([`zh-v2.d2l.ai/chapter_computer-vision/`](https://zh-v2.d2l.ai/chapter_computer-vision/index.html), 15 files + part index):** Part title `图像模型`; chapter title `计算机视觉`; section titles `图像增广`, `微调`, `目标检测和边界框`, `锚框`, `多尺度目标检测`, `目标检测数据集`, `单发多框检测（SSD）`, `区域卷积神经网络（R-CNN）系列`, `语义分割和数据集`, `转置卷积`, `全卷积网络`, `风格迁移`, `实战 Kaggle 比赛：图像分类（CIFAR-10）`, `实战 Kaggle 比赛：狗的品种识别（ImageNet Dogs）`.
     - *Keep from `zh-v2`:* `图像增广`, `微调` (`源模型` / `目标模型`), `边界框` / `真实边界框`, `锚框`, `交并比（IoU）`, `非极大值抑制（NMS）`, `香蕉检测数据集`, `热狗数据集`, `单发多框检测（SSD）`, `区域卷积神经网络（R-CNN）`, `语义分割`, `转置卷积` (`步幅` / `填充`).
     - *Fix vs. `zh-v2`:* In [`chapter_computer-vision/index.md`](https://github.com/d2l-ai/d2l-zh/blob/master/chapter_computer-vision/index.md), `d2l-zh` wrote `智能滤波器` (*smart filters* = photo filters → **`智能滤镜`**, never signal `滤波器`!), `物体检测` mixed with `目标检测` (unify on **`目标检测`**), `完全卷积网络` (unify on **`全卷积网络`**), and `样式迁移` (unify on **`风格迁移`** matching §13.12). In §13.8 R-CNN, render *RoI pooling* / *RoI align* as **`兴趣区域汇聚（RoI 汇聚）`** and **`兴趣区域对齐（RoI 对齐）`** (never `RoI 池化`), and normalize half-width/unspaced parentheses in §13.13–13.14 titles to `实战 Kaggle 比赛：图像分类（CIFAR-10）`.

3. **Attic (`chapter_attic`: Ch. 40–42, 22 files):**
   - **Ch. 40 Gaussian Processes (`chapter_gaussian-processes`, 4 files) & Ch. 41 Hyperparameter Optimization (`chapter_hyperparameter-optimization`, 6 files):** Added in English v2 (`en-v2.d2l.ai`) with **no** `zh-v2.d2l.ai` translation. Use canonical titles `高斯过程` (`高斯过程入门`, `高斯过程先验`, `高斯过程推断`) and `超参数优化` (`什么是超参数优化？`, `超参数优化 API`, `异步随机搜索`, `多保真度超参数优化`, `异步逐次减半`), aligning terminology strictly with Ch. 36 (`先验`, `后验推断`, `核函数` / `协方差函数`, `边缘似然`, `RBF 核`) and Ch. 9/13 (`超参数优化`, `采集函数`, `多保真度优化`, `逐次减半`, `异步逐次减半`).
   - **Ch. 42 Recommender Systems (`chapter_recommender-systems`, 11 files):** Consult [`d2l-ai/d2l-zh/contrib/chapter_recommender-systems/`](https://github.com/d2l-ai/d2l-zh/tree/master/contrib/chapter_recommender-systems) for baseline domain terms while rewriting prose to modern second-edition standards: section titles `推荐系统概述`, `MovieLens 数据集`, `矩阵分解`, `AutoRec：基于自编码器的评分预测`, `推荐系统中的个性化排序`, `面向个性化排序的神经协同过滤`, `序列感知推荐系统`, `富含特征的推荐系统`, `因子分解机`, `深度因子分解机`; lock `协同过滤`, `显式反馈` / `隐式反馈` (fixing `zh-v2` Ch. 1's `明确反馈`/`隐性反馈`), `贝叶斯个性化排序（BPR）`, `点击率（CTR）`, `因子分解机（FM）`, and `深度因子分解机（DeepFM）`.

4. **Post-Translation `zh-style-sweep` Audit Record (2026-12-03):**
   - Retrofitted `861` blocks across `173` of the `235` in-scope `zh/book/` files (`0` protected-token or anchor regressions; all `20` `en-2026.12.02` bump anchors preserved): unified `《时间机器》` → `《时光机器》` (`41`), `池化` → `汇聚` (`19`), architectural/sequence `归一化` → `规范化` (`84`), `逐元素` → `按元素` (`130`), `数据增强` → `数据增广` (`14`), tensor/sequence `拼接` → `连结` (`86`, preserving RL `轨迹拼接`, `CutMix`, and Huber splicing), prose `dropout` → `暂退法` (`4`), `自然语言推理` → `自然语言推断` (`1`), bare `:exref:` → `练习 :exref:` (`345`), `:eqref:` redundant noun prefixes (`73`), CommonMark flanking-delimiter breaks (`119 → 0`), CJK–ASCII spacing (`12`), `减少/缩小 N 倍` (`6`), plural `logits` (`7`), and `zh/decisions.md` + `glossary/terms/zh-Hans.jsonl` (`36` concepts aligned).

5. **Whole-Book `scope: all` Expansion & `en-2026.12.02` Promotion (2026-12-04):**
   - Set `scope: all` and promoted `zh` to `pinned: en-2026.12.02` across all `294` files (`39,272 / 39,272` blocks, `0` errors, `0` stale, `0` missing, `0` `lint_source.py` issues, `0` CommonMark flanking-delimiter breaks, `0` bare `:exref:`): translated and aligned all `88` open units (`3,359` blocks = `20` updated + `3,339` new), reusing verified Stratum A prose from [`d2l-ai/d2l-zh`](https://github.com/d2l-ai/d2l-zh) across Ch. 18–19 (`20` NLP files) and Ch. 32 (`16` Computer Vision files) while fixing additional `d2l-zh` defects (`绘制 10 个随机变量` → `抽取 10 个随机变量`, reversed `mlm_Y` / `mlm_Y_hat` descriptions in `bert.md`, anchor width typo `$hs\sqrt{r}$` → `$ws\sqrt{r}$` in `anchor.md`, `高和权重` → `高和宽` and `与矩阵变换的联系` → `与矩阵转置的联系` in `transposed-conv.md`, and stripped `[**...**]` slide-highlight brackets), translating second-edition slides, `:begin_tab:` notes, reworked exercises, Ch. 40 Gaussian Processes (`4` files), and Ch. 41 Hyperparameter Optimization (`6` files) from scratch, and rewriting Ch. 42 Recommender Systems (`11` files) with `d2l-zh/contrib` terminology.
