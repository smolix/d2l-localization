# Style guide: Japanese (ja)

Reviewed by a native Japanese speaker (PR #2, 2026-11-27). Translators read
this with every unit (TRANSLATING.md §7–§8). Each rule has one reason and one
example (English → Japanese). §9 records the decisions of the review.

Order of authority: the decisions log, then this guide, then the glossary. The
glossary's verified entries are binding except for the corrections in §7.2
(many `verified_d2l` entries come from the earlier machine-translated edition).

## 1. Register

| Where | Rule | Example |
|---|---|---|
| Body text, list items, tab notes, notes in the body | だ・である (常体); never です・ます. Reason: である is the register of the Japanese technical monographs this book sits beside (the Japanese Goodfellow et al. and Bishop), and it keeps sentences short. | "Linear regression is a single artificial neuron." → 線形回帰は、1 個の人工ニューロンである。 |
| Headings, captions, slides, table cells | Noun phrases (体言止め) or plain form (常体); never です・ます (JTF 1.1.2, 1.1.5). See §6. | "Training the Model" → モデルの訓練 |
| Exercises | Imperative: 〜せよ / 〜を示せ; questions end in 〜か。 (なぜか。). See §6. | "Show that …" → …を示せ。 |

**"We" and "you".** Japanese drops the subject. Do not write 私たちは or あなたは
for the book's "we" and "you".

| English | Japanese | Example |
|---|---|---|
| we + action in the text | no subject, 〜する | "We minimize the loss with SGD." → 損失は SGD で最小化する。 |
| "let us", "let's", "we now turn to" | 〜しよう / 〜してみよう (only where the English invites; not every sentence) | "Let us look at the gradient." → 勾配を見てみよう。 |
| "in this section/chapter/book, we …" | 本節では / 本章では / 本書では + verb | "In this section, we formulate the model." → 本節では、モデルを定式化する。 |
| "our model", "our dataset" | この / その, or nothing | "our model overfits" → このモデルは過学習している |
| "you can", "suppose you want" | no subject; 〜できる / 〜とする | "Suppose you want to estimate the price of a house." → 住宅の価格を見積もりたいとする。 |
| "we recommend", "we believe" (the authors' view) | 本書では〜 / 〜と考えられる | "We recommend AdamW." → 本書では AdamW を勧める。 |
| "we" = people, the field | 私たち, 人間, 研究者 (here it is real content) | "We humans attend selectively." → 私たち人間は、選択的に注意を向ける。 |

Vary sentence endings (〜である, 〜する, 〜だろう, 〜ない, 〜からである) so that a
paragraph is not a run of 〜である。 Use 〜のである sparingly. Never mix in
です・ます.

## 2. Punctuation and spacing

### 2.1 Punctuation

| Item | Rule | Example |
|---|---|---|
| Comma, full stop | Full-width 、 and 。; never ，． or half-width `,` `.` as Japanese punctuation (JTF 1.2.1). | "Here $b$ is the bias." → ここで、$b$ はバイアスである。 |
| Lists in a sentence | 、 between items, also between Latin items; no "and" comma. | "Adam, RMSProp, and SGD" → Adam、RMSProp、SGD |
| Parentheses | Full-width （） around Japanese text, an English gloss, or a reference; no space inside or outside (JTF 2.3.3, 3.3.1). Half-width `()` only where they belong to math, code, a Latin expression, or a panel marker `(a)`. | "(the workhorse optimizer of deep learning)" → （深層学習で最もよく使われるオプティマイザ） |
| Colon | Full-width ： only after a label (a bold lead-in, 例：); no space after it. A colon that introduces a clause, list or equation becomes a sentence ending (JTF 3.2.7). | "**Core assumption:** …" → **中心となる仮定：**… ; "We get the following:" → 次の結果が得られる。 |
| Semicolon, em dash | Not used. Split the sentence, or use 、 or （）. | "the bias—an offset—shifts the plane" → バイアス（オフセット）は平面を平行移動させる |
| Quotation marks | 「」 for quotations, scare quotes and words mentioned as words; 『』 for book titles and for quotes inside 「」. No “ ” in Japanese text. | the "attention" weights → 「アテンション」の重み ; *Deep Learning* (book) → 『Deep Learning』 |
| ? and ! | End body questions with 〜か。 and exclamations with 。 (JTF 3.2.1–3.2.2). ？ is allowed only in a heading or slide title that is a question. | "Why does this work?" → なぜこれでうまくいくのだろうか。 |
| Coordinate compounds | ・ joins parallel items inside one term; no slash inside a term. Between whole terms, a slash stays where the English writes "A / B" (author, 2026-11-27). | "queries, keys, and values" as one notion → クエリ・キー・値 ; "forward / reverse KL" → 順方向 KL / 逆方向 KL |
| Emphasis | Keep `*…*` and `**…**` exactly on the corresponding word(s). Do not replace emphasis with 「」 and do not add any. The English gloss and particles stay outside the markers. A word or sentence mentioned as a word that the English also italicizes keeps both the 「」 and the markers (author, 2026-11-27). | "*regression* predicts …" → *回帰*は…を予測する ; `*重み減衰*（weight decay）` ; "the word *the*" → 「*the*」という語 |

### 2.2 Spacing: one rule

**Put one half-width space between Japanese characters (kanji, kana) and any
half-width run: a Latin word, a number, inline math `$…$`, inline code, or a
reference role (``:numref:`…` ``, ``:eqref:`…` ``, ``:cite:`…` ``, `§{…}`). Put
no space next to full-width punctuation or brackets (、。「」（）：・).**
Markup characters (`*`, `**`, `[`) do not count: look at the characters they
enclose.

Reasons: (1) it is required by the build: tested with the repository's pandoc,
a reference directly followed or preceded by kana or kanji is not recognised
(``:numref:`sec_sgd`で`` fails; ``:numref:`sec_sgd` で`` and
``（:numref:`sec_sgd`）`` work), and a closing `$` followed by a digit breaks
the math; (2) inline math set tight against kanji is hard to read; (3) one rule
for all half-width runs can be checked mechanically. This departs from JTF
2.3.1.1 (no space), which assumes a typesetter adds the gap.

| English | Japanese |
|---|---|
| "updates $\mathbf{w}$ after every minibatch of 256 examples" | 256 個の例からなるミニバッチごとに $\mathbf{w}$ を更新する |
| "ResNet appeared in 2015." | ResNet は 2015 年に登場した。 |
| "as shown in :numref:`fig_x`, the loss falls" | :numref:`fig_x` に示すように、損失は減少する |
| "the KV cache (see :numref:`sec_kv`)" | KV キャッシュ（:numref:`sec_kv`）|
| "an accuracy of 92.3%" | 92.3% の正解率 |
| "`nn.Linear` is a *layer*" | `nn.Linear` は*層*である |

- Digits and Latin letters are always half-width (JTF 2.1.8–2.1.9); katakana is
  always full-width.
- Counters and suffixes follow the same rule: 3 つ, 2 番目, 10 エポック, 2 倍, 第 3 章,
  $d$ 次元.
- Do not write 図, 表, 式 or 節 before a reference role: the build prints the
  prefix. "in :numref:`fig_x`" → ``:numref:`fig_x` では``, not ``図 :numref:`fig_x` では``.
- A citation stands at the end of the clause it supports, before the 、 or 。:
  …を発表した :cite:`Legendre.1805`。

### 2.3 Order of protected tokens

The check requires the protected tokens of a block in the English order, and
Japanese is verb-final. Use particles and topic-fronting to keep the order
before reordering; this is nearly always possible.

"We update $\mathbf{w}$ using the gradient $\mathbf{g}$ and the step size
$\eta$." → $\mathbf{w}$ は、勾配 $\mathbf{g}$ とステップサイズ $\eta$ を使って更新する。

- End the sentence before a display equation and start a new one after it:
  "…is given by $$…$$ where $n$ is…" → …は次の式で与えられる。 $$…$$ ここで、$n$ は…である。
- Math that contains English stays as it is; do not repeat its meaning in
  Japanese. "the $i^{\textrm{th}}$ house" → $i^{\textrm{th}}$ の住宅 (not 「番目」).
- If the English order would give wrong or unreadable Japanese, write correct
  Japanese and report the block in NOTES.

## 3. English terms

### 3.1 The English term in parentheses

Add the English once per page (one numbered section of the book, e.g. all of
"Linear Regression"), at the term's first occurrence in body text, in full-width
parentheses, lower case, as in the glossary. Check the English page in CONTEXT:
if an earlier unit of the page already introduced the term, do not repeat it.

- Gloss terms rendered in kanji or in a mixed form: *汎化*（generalization）,
  *重み減衰*（weight decay）, *方策*（policy）.
- Do not gloss katakana that transliterates the English (ミニバッチ, トークン,
  ドロップアウト), terms left in English, or school vocabulary (関数, 行列, 確率, 平均).
- With an acronym: 多層パーセプトロン（multilayer perceptron、MLP）; afterwards
  write what the English writes (MLP).
- Never in headings, captions, slides, exercises or table cells.

"*stochastic gradient descent* (SGD) updates …" → *確率的勾配降下法*（stochastic
gradient descent、SGD）は…を更新する。 Reason: readers go on to English papers
and documentation; once per page keeps the text clean.

### 3.2 Kanji, katakana or English

| Case | Rule | Examples |
|---|---|---|
| An established kanji term exists | Use it; never a katakana transliteration. | gradient descent → 勾配降下法 (not グラディエントディセント); weight → 重み (not ウェイト); layer → 層; loss → 損失 (not ロス); overfitting → 過学習 |
| Katakana is the established term | Use it; never coin kanji. | ミニバッチ, エポック, ドロップアウト, プーリング, パディング, ストライド, トークン, プロンプト, ファインチューニング, アテンション |
| Proper names of models, architectures, optimizers, libraries, datasets, metrics; acronyms; code | Leave in English. | Transformer, ResNet, BERT, Adam, AdamW, PyTorch, ImageNet, BLEU, ReLU, SGD, MLP, CNN, RNN, LSTM, GPU, KL |
| English name + common noun | English + space + Japanese. | KV キャッシュ, Transformer ブロック, ReLU 関数, Adam オプティマイザ, GPU メモリ, softmax → ソフトマックス (glossary) |

- Katakana compounds are written solid, without spaces or ・:
  ニューラルネットワーク, コンテキストウィンドウ (not コンテキスト ウィンドウ). Reason: this is
  the usage of Japanese ML books; JTF 2.1.7 leaves the choice to the document.
- Verbs: noun + する (正則化する, サンプリングする, 訓練する), not 〜を行う.
- Kana for function words (JTF 2.2.1): こと, とき, ため, もの, できる, たとえば, すなわち,
  および, または, さらに, ただし, なお, すべて, さまざま.

### 3.3 Long-vowel mark

**Drop the final ー of loanwords from English *-er*, *-or*, *-ar* and of the
*-y* words listed here: パラメータ, ハイパーパラメータ, エンコーダ, デコーダ, オプティマイザ,
トークナイザ, スケジューラ, ジェネレータ, フィルタ, コンピュータ, プロセッサ, アダプタ, バッファ, メモリ,
カテゴリ, ライブラリ, レイテンシ. Keep it in キー, エラー, コピー, スカラー, ユーザー, サーバー,
エントロピー, エネルギー.**

Reason: this is the spelling of the Japanese ML literature (パラメータ, レイヤ in
ゼロから作るDeep Learning; エンコーダ, デコーダ, パラメータ in 大規模言語モデル入門) and of
most glossary entries. JTF 2.1.6 prefers パラメーター but accepts field usage and
asks for consistency within a document. Respell glossary entries that differ
(コンピュータービジョン → コンピュータビジョン, フィルター → フィルタ).

## 4. Numbers and units

| Item | Rule | Example |
|---|---|---|
| Digits | Half-width Arabic digits for every quantity and ordinal, also where English spells the number out (JTF 2.2.2). Kanji numerals only in set words: 一方, 一般に, 一部, 唯一, 二乗, 二次関数, 一様分布. | "two hidden layers" → 2 つの隠れ層 ; "the third epoch" → 3 エポック目 |
| Decimal and thousands | `0.5` and `10,000`, as in the source (JTF 2.1.10). | "10,000 images" → 10,000 枚の画像 |
| Number words | 万, 億, 兆 for English number words; no comma with them. | "3 million parameters" → 300 万個のパラメータ ; "1.5 billion tokens" → 15 億トークン |
| Percent | Half-width `%`, attached to the number. | 92.3% |
| Units | Symbols as in the source, with the source's space; never katakana unit names. Time words written out in English become 秒, 分, 時間, 日, 年. | 24 GiB, 5 ms ; "3 hours" → 3 時間 |
| Ranges | 〜 (U+301C) without spaces, unit once at the end; not `-`, `–` or `~` (JTF 3.2.5). Math keeps its own notation. | "40–55" → 40〜55 ; "45–50%" → 45〜50% ; "2017–2024" → 2017〜2024 年 |
| Multipliers | 倍 in running prose; keep `×` in slides, tables, captions and math. | "about 2× faster" → 約 2 倍高速 ; slide: 2× 高速 |
| Approximation | 約 for "about", "roughly", "~"; "an order of magnitude" → 1 桁. | "roughly 90%" → 約 90% |

Quantities, signs and orders of magnitude stay exact; do not round or convert
units or currencies.

## 5. Names

- **Models, libraries, datasets, companies, hardware, benchmarks:** Latin
  script, exactly as in English. "Fashion-MNIST", "RTX 4090", "OpenAI".
- **People:** Latin script, no honorific (no 氏, 博士). "Gauss grounded least
  squares in probability theory." → Gauss は、最小二乗法を確率論で基礎づけた。 Reason:
  citations and searches use the Latin form, and transliterations of less-known
  names are unreliable.
- **Exception: terms named after people** follow the glossary, in katakana:
  ガウス分布, ベイズの定理, ヤコビアン, ヘッセ行列, マルコフ連鎖, ラグランジュ乗数, ランジュバン動力学.
  A name the glossary does not list stays in Latin script, with a space before
  the Japanese (author, 2026-11-27): Tweedie の公式, Armijo 条件, Tikhonov 正則化
  (✗ トゥイーディーの公式).
- **The book:** *Dive into Deep Learning* stays in English; "this book" → 本書.
- **Languages and places:** Japanese (英語, 米国); programming languages stay
  (Python).
- **Structure words:** chapter 章, section 節, subsection 項, appendix 付録,
  Summary → まとめ, Exercises → 演習問題, Discussions → ディスカッション; Proposition 命題,
  Theorem 定理, Lemma 補題, Corollary 系, Definition 定義, Proof 証明.

## 6. Headings, captions, slides, exercises, notes

| Kind | Rule | Example |
|---|---|---|
| `heading` | Noun phrase, no 。, no English gloss. English "-ing + object" becomes object + の + noun. A question keeps its question form. | "The Model and the Loss" → モデルと損失 ; "Training the Model" → モデルの訓練 ; "Why Depth Helps" → なぜ深さが有効か |
| `caption` | The body's だ・である (§1), or a noun phrase where the English caption is one; never です・ます. End with 。 exactly when the English caption ends with a full stop. Keep `(a)`, `(b)`. | "Masks compose by logical AND." → マスクは論理積で合成される。 |
| `slide_title`, `kicker` | Noun phrase, as short as the English; no 。 | `title="The Squared Error Loss Function"` → `title="二乗誤差損失関数"` ; `[Measuring Misfit]{.kicker}` → `[当てはまりの悪さを測る]{.kicker}` |
| `slide_text` | Plain form as in the body, but shorter: end a bullet in 体言止め or a plain verb (〜になる, 〜する), and drop a final である or だ where the bullet reads without it. One line where the English is one line; no 。 after a single-sentence bullet. Bold lead-ins keep their bold and take ：. | "**Absorbing the bias:** Appending a ones column reduces the affine map to a single matrix product." → **バイアスの吸収：**1 の列を追加すると、アフィン写像は 1 つの行列積になる |
| `exercise` | Imperative 〜せよ / 〜を示せ; questions 〜か。 / なぜか。 Hints and remarks inside an exercise in だ・である (**Hint:** → **ヒント：**). A bold title stays bold. Reason: 〜せよ matches the である body and is the form of exercises in Japanese textbooks. | "Show that the errors sum to zero. Why?" → 誤差の和が 0 になることを示せ。それはなぜか。 |
| `tab_note` | だ・である, as the body (§1). Describe this framework only; never compare frameworks. API names stay in code. | "PyTorch's `nn.LazyLinear(1)` requires only the output dimension." → PyTorch の `nn.LazyLinear(1)` に必要なのは、出力次元だけである。 |
| `note` | Plain form everywhere: である in the body, plain form or 体言止め inside a slide. Labels: **Answers:** → **解答：**, **Note:** → **補足：** | "**Answers:**" → **解答：** |
| `table_row` | Noun phrases; numbers and units as in §4. | "Training time" → 訓練時間 |

The cover kicker `[Dive into Deep Learning · §2.1]{.kicker}` is rewritten by the
build; copy it unchanged.

## 7. Known pitfalls

### 7.1 Words with more than one sense

| English | Sense → Japanese | Not |
|---|---|---|
| bias | parameter $b$ → バイアス; of an estimator → 統計的バイアス (then バイアス); inductive bias → 帰納バイアス | 偏見 (only for social bias) |
| kernel | convolution → 畳み込みカーネル, カーネル; covariance / kernel method → カーネル関数; GPU or OS code → カーネル; of a linear map → 核 (null space → 零空間) | 核 for the first three |
| score | $\nabla \log p$ → スコア関数; attention → アテンションスコア; evaluation → スコア | 得点, 楽譜 |
| return | RL → 収益; of a function → 戻り値, 返す | リターン for both |
| value | RL → 価値 (価値関数); attention → 値; a number → 値 | バリュー |
| action, policy, reward | RL → 行動, 方策, 報酬 | アクション, ポリシー, 褒美 |
| sample | a draw from a distribution → サンプル, サンプリングする; statistics → 標本 (標本平均) | 見本 |
| example | a data point → 例, 訓練例 (データ例 where 例 could mean "for example") | 実例 |
| feature | an input variable → 特徴量; in compounds and for learned features → 特徴 (特徴マップ, 特徴ベクトル) | 機能, 特長 |
| embedding | 埋め込み | エンベディング, 埋込 |
| attention | アテンション (自己アテンション, クロスアテンション, マルチヘッドアテンション). Reason: 注意 already means "note, caution" in this book's prose. | 注意, 注目 |
| token | トークン | 字句 |
| logit | ロジット | ログ, 対数 |
| temperature | 温度 | 気温, 体温 |
| loss, cost, objective, error, risk | Five words, five terms: 損失, コスト, 目的関数, 誤差, リスク. Never merge them. | 紛失, 費用 |
| generalization | ML → 汎化 (汎化誤差, 汎化ギャップ); of a formula or model class → 一般化 (一般化線形モデル) | 一般化 for the ML sense |
| overfitting, underfitting | 過学習, 学習不足 | オーバーフィッティング |
| regularization, normalization, standardization | 正則化, 正規化, 標準化; normal distribution → 正規分布 (ガウス分布 for "Gaussian") | mixing them |
| training, learning | train → 訓練 (訓練する, 訓練データ, 訓練損失, 訓練誤差); learn → 学習 (学習率, 教師あり学習); pretraining → 事前学習 (fixed) | トレーニング |
| inference | running a trained model → 推論; statistical inference → 推論; "the layer infers its input size" → 自動的に決まる; estimation → 推定; prediction → 予測 | 推論 for shape inference |
| translation | of an image or a function → 平行移動 (平行移動不変性); of language → 翻訳 | 翻訳不変性 |
| gradient, derivative | 勾配; 導関数 or 微分 | グラデーション, 派生 |
| variance, expectation | 分散, 期待値 | バリアンス, 期待 |
| likelihood, evidence | 尤度; Bayesian evidence → エビデンス (エビデンス下界); marginal likelihood → 周辺尤度 | 可能性, 証拠 |
| state | 状態 | 州 |
| rank, trace, norm | of a matrix → ランク, トレース, ノルム; ranking → ランキング | 順位, 跡, 規範 |
| layer, depth, head | 層, 深さ, ヘッド | レイヤ, 頭 |
| performance | of a model → 性能; of code → 速度 or 計算性能 | パフォーマンス |

### 7.2 Glossary corrections (applied)

These corrections are now in `glossary/terms/ja.jsonl`, with the full review's
188 (`glossary/review/ja.md`); the glossary is authoritative. The list stays here
as a record of the errors the earlier machine-translated edition introduced.

汎化 (not 一般化), 分散 (バリアンス), 期待値 (期待), 連鎖律 (チェーンルール), 平行移動不変性
(翻訳不変性), 相互情報量 (相互情報), 勾配消失 (消失するグラデーション), 勾配爆発 (グラデーションの爆発),
多層パーセプトロン (マルチレイヤパーセプトロン), 確率的勾配降下法 (確率的勾配降下), 層 (レイヤ), 層正規化
(レイヤー正規化), 埋め込み層 (エンベディング レイヤ), 語彙 (ボキャブラリー), 鞍点 (サドルポイント), トレース (跡),
正解 (グラウンド トゥルース), ビームサーチ (ビーム検索), 貪欲探索 (欲張り検索), レイテンシ (遅延), 順伝播
(フォワードパス), 逆伝播 (逆方向の計算過程), 自己アテンション (自己注意), 収益 (リターン), 行動 (アクション),
訓練損失 (トレーニングの損失), 訓練誤差 (学習誤差), ラベルシフト (ラベル shift), コンテキスト長 (文脈長),
Transformer (トランスフォーマー), Adam (アダム).

### 7.3 Translationese

| Pattern | Write instead | Example |
|---|---|---|
| "In this section, we will …" word for word | 本節では + verb, no subject | ✗ このセクションでは、私たちは損失関数を紹介するつもりである。 ✓ 本節では、損失関数を導入する。 |
| Three or more の in a row | A verb or a clause | "the shape of the output of the first layer of the network" ✗ ネットワークの最初の層の出力の形状 ✓ ネットワークの最初の層が出力する形状 |
| Passive carried over | Active with no subject | "The loss is computed and the gradients are then propagated backward." ✗ 損失が計算され、その後、勾配が逆方向に伝播される。 ✓ 損失を計算し、続いて勾配を逆伝播する。 |
| これ, それ, それら chains | Repeat the noun, or drop the pronoun | "This means that it converges." ✗ これは、それが収束することを意味する。 ✓ つまり、この反復は収束する。 |
| Inanimate subject + transitive verb | 〜から / 〜により + わかる, なる | "This result tells us that depth helps." ✗ この結果は、深さが役立つことを私たちに教える。 ✓ この結果から、深さが有効だとわかる。 |
| 〜することができる, 〜を行う | 〜できる, the verb itself | "we can compute" → 計算できる ; "performs the update" → 更新する |
| "Note that", "Recall that" every time as 〜に注意されたい / 〜を思い出そう | なお、〜である。 / 〜であった。 | "Recall that $b$ is the bias." → $b$ はバイアスであった。 |
| Idioms translated by image | The meaning | "to get our feet wet" ✗ 足を濡らすために (the earlier edition) ✓ 手始めに |
| 彼ら, それら for models or data; plural 〜たち | The noun, singular | "they overfit" (models) → これらのモデルは過学習する |
| One long sentence with stacked relative clauses | Two or three sentences within the block | Split at "which", "where", "so that". |

Logical phrases are fixed: because → 〜ため / 〜からである; therefore → したがって;
however → しかし; only if → 〜の場合に限り; if and only if → 〜のとき、かつそのときに限り;
at most → 高々 (in mathematics), 多くても; at least → 少なくとも; "let $x$ be …" → $x$ を…とする; such that →
…を満たす; with respect to → …に関する; without loss of generality → 一般性を失うことなく.

## 8. Sources

- JTF 日本語標準スタイルガイド（翻訳用）第4.0版, 2026-07-25, 日本翻訳連盟
  (https://www.jtf.jp/pdf/jtf_style_guide.pdf): sections cited above, read in
  full for this draft.
- 斎藤康毅『ゼロから作るDeep Learning』, O'Reilly Japan
  (https://www.oreilly.co.jp/books/9784873117584/): table of contents checked
  for terms (パラメータ, レイヤ / 層, 過学習, 誤差逆伝播法, 損失関数, 勾配).
- 山田育矢 監修・著『大規模言語モデル入門』, 技術評論社
  (https://gihyo.jp/book/2023/978-4-297-13633-8): table of contents checked
  (Transformer in Latin script, エンコーダ, デコーダ, 事前学習, ファインチューニング, 埋め込み,
  層正規化; it writes 注意機構 where this guide writes アテンション).
- Goodfellow et al.『深層学習』(KADOKAWA) and Bishop『パターン認識と機械学習』(丸善出版):
  named as である-style monographs from the drafter's knowledge of the books;
  their text was not re-checked for this draft.
- The earlier ja.d2l.ai (`d2l-ai/d2l-ja`, machine-translated): used only as
  evidence of errors to avoid (ウェイト, グラデーション, 翻訳不変性, 足を濡らすために).
- Spacing and emphasis behaviour: tested with the pandoc bundled in d2l-neu's
  `.venv-build` on 2026-11-26.
- Full-book audit (2026-12-03): verified all 235 in-scope files (35,933 blocks)
  against §§1–10 and `ja/decisions.md`, eliminating remaining em dashes,
  semicolons, straight quotes around mentioned phrases, spacing slips, and
  superseded terminology variants (*Tensor Core*, *二値エントロピー*, *2 標本検定*,
  *ニュートン・シュルツ反復*, *ヘフディングの不等式*, *重み共有*, *モジュールツリー*,
  *状態ツリー*, *シーケンシャルコンテナ*), adding `l10n.landing.*` strings to
  `ja/strings.yml`, and recording SOV token reorders in `ja/notes/`.

## 9. Decisions (native-speaker review, 2026-11-27)

A native Japanese speaker reviewed the draft of 2026-11-26 (PR #2). The review
changed the register and the form of exercises and accepted the other points
as proposed.

- **Register** (§1): changed. Body text, list items, tab notes and notes are
  written in だ・である, not です・ます. All rules and examples in this guide
  follow it.

1. **Spaces between Japanese and half-width runs** (§2.2): accepted. One
   half-width space next to every Latin word, number, inline math, inline code
   and reference role, not only where the build requires it.
2. **Long-vowel convention** (§3.3): accepted. ML usage (パラメータ), not JTF and
   Microsoft usage (パラメーター).
3. **アテンション, not 注意機構** (§7.1): accepted, with 自己アテンション in place of the
   glossary's earlier 自己注意.
4. **訓練 for "train", 学習 for "learn"** (§7.1): accepted, in place of the
   glossary's earlier training = 学習.
5. **The glossary corrections in §7.2**: accepted, including those against
   `verified` entries; they are applied in the glossary.
6. **Exercises** (§6): changed. Exercises use the imperative 〜せよ / 〜を示せ and
   questions end in 〜か。, not 〜してください / 〜ですか。
7. **People in Latin script** (§5): accepted, also for Gauss, Bayes and Newton.
8. **Checks:** `l10n check` already accepts a reordered block when a NOTE names
   its anchor (§2.3), and it counts `N×` and en-dash ranges by their digits
   only, so 2 倍 and 40〜55 pass (§4). Whether the Japanese build prints 図, 表,
   式 before references (§2.2) is to be confirmed on the first Japanese build.
9. **Italics:** decided that the Japanese build sets `*…*` in bold (author,
   2026-11-27), since Japanese fonts have no italic. This is build work, not a
   translator rule: translators keep the markers as §2.1 says.
10. **Conflicts from the log compaction** (author, 2026-11-27): acronyms keep
    the §3.1 form 日本語（English、ABBR） at the first mention in body text
    (pages that dropped the English were swept); 「*…*」 is right for an
    italicized word mentioned as a word (§2.1); names the glossary lacks stay
    in Latin script: Tweedie の公式, not トゥイーディー (§5); a slash between
    whole terms where the English has one (§2.1).

## 10. Conventions from the translated chapters

Rules the translators of the first chapters settled in the decisions log.
Single term mappings are in the lexicon, not here. Where a rule below and an
earlier section disagree, the earlier section wins.

### 10.1 Headings and recurring titles

| Rule | Example |
|---|---|
| A chapter or section title that later pages repeat is fixed once and repeated verbatim, in headings, prose, slides and tables. Check the lexicon before rendering a title. | "Further Reading" → 関連文献 on every further-reading page; "Recommended Resources" → 推奨される参考資料; "Resources and Further Reading" → 参考資料と関連文献 |
| Part and chapter titles are translated, not left in English; follow the shortened English title. The cover slide may keep the longer form. | "Computation" → 計算 (cover slide: 深層学習の計算); "Tools for Deep Learning" → 深層学習のためのツール |
| A chapter titled with an architecture name keeps the name, in Latin script and singular. | "Transformers" → Transformer |
| A subtitle after a colon takes full-width ： without spaces. | "Dynamics: Differential Equations and Generative Flows" → ダイナミクス：微分方程式と生成フロー |
| Lists in a title take 、; parallel items inside one term take ・; never a slash. | "Vectors, Angles, and Projections" → ベクトル、角度、射影 ; "Latency–Bandwidth Model" → レイテンシ・帯域幅モデル |
| "X as Y" → Y としての X; "X-Based" → X に基づく. | "Matrices as Linear Maps" → 線形変換としての行列 ; "Score-Based Comparison" → スコアに基づく比較 |
| A section title repeats the chapter's term for its topic rather than a synonym. | "Numerical Solvers" → 数値ソルバ (as in the chapter body) |
| Paired titles keep a visible pair. | "Integral Calculus" → 積分法, with 微分法 |
| The recurring implementation pair is スクラッチ実装 / 簡潔な実装, the same in headings, prose, slides and tables. | "Softmax Regression Implementation from Scratch" → ソフトマックス回帰のスクラッチ実装 |
| Build-only library pages carry 「（ビルド専用、非掲載）」 for "(build-only, unlisted)"; "plumbing" sections are 内部機構. | "Internal Plumbing" → 内部機構 ; "launch plumbing" → 起動処理の内部機構 |

### 10.2 Slides and tables

| Rule | Example |
|---|---|
| A long term has a full form in the body and may take a shorter compound in slides and tables. Use the short form only there. | body 有意性のしきい値 → slide 有意性しきい値 ; body 軟化された逆方向 KL ダイバージェンス → slide 軟化逆方向 KL |
| "X-agnostic / -independent" is X に依存しない in prose and X 非依存 on slides. | 経路に依存しない (prose) / 経路非依存の (slide) |
| Slides and tables use the bare acronym and keep a source abbreviation that prose spells out. | slide MAC, prose 積和演算（multiply-accumulate、MAC） at the first mention (§3.1), then 積和演算 or MAC as the English writes; slide bpb, prose バイトあたりビット数 (with a number: バイトあたり 2.1 ビット) |
| Where the body glosses a term, the slide may keep the English label instead. | body パッチの集合（bag of patches）→ slide Bag-of-Patches |
| A slide heading or mnemonic that the text explains keeps the English token. | LOTUS, EVVE; slide 分割 R-hat, body 分割 $\widehat R$ |
| Width or fraction qualifiers: prose puts the qualifier before the name, tables put it in parentheses after. | prose 1/4 幅の VGG ; table VGG（1/4 幅） |

### 10.3 Names and eponymous terms

- **Glossary first.** An eponymous term in the glossary or lexicon keeps that
  form. Otherwise decide by familiarity in Japanese literature:
- **Well-known in Japanese:** katakana; ・ between co-named people; の before
  定理, 不等式, 補題, 公式, 法則; no の before a head noun such as 過程, 方程式,
  分布, 距離, 法. "Cauchy–Schwarz inequality" → コーシー・シュワルツの不等式 ;
  "Fokker–Planck equation" → フォッカー・プランク方程式 ; "Box–Muller method" → ボックス・ミュラー法.
  Japanese names in kanji: 伊藤の補題, オイラー・丸山法.
- **Less common, recent, or used as a bare label:** Latin script, en dash kept
  between names, half-width space before the Japanese noun or の.
  "Tikhonov regularization" → Tikhonov 正則化 ; "Tweedie's formula" → Tweedie の公式 ;
  "Barber–Agakov bound" → Barber–Agakov 下界 ; Armijo 条件.
- One form per section. Different pages may differ only where the lexicon
  records it (ゲルシュゴリンの円 on the chapter index, Gershgorin の円盤 in the section).
- A bare person name stays Latin (§5): Bellman, Joseph の安定化形式.
- Densities of named laws take 密度, not 分布: パレート密度, コーシー密度. A distribution
  name drops 分布 before another noun: 対数正規密度, ガウスナイーブベイズ.
- Proper names of models, methods, metrics and hyphenated variants stay Latin,
  untranslated, with a Japanese head noun after a space: Pre-Norm, QK-Clip,
  Double DQN, MeanFlow 恒等式, Rectified Flow, Dormand–Prince.
- Code identifiers, class names and source abbreviations stay Latin inside a
  translated term and are used as the English uses them, even when the term
  is spelled out (minGRU, IsoFLOP 等高線, Sandwich-LN; PMI and pmi, KL, DV).

### 10.4 Glosses and acronyms

- §3.1 applies to new terms too: gloss a kanji or mixed rendering once per
  page; also a rendering that is unusual or could be misread, and specialist
  concepts the reader may not know. *肥沃度*（fertility） ; 陳腐化（stale） ;
  エネルギー距離（energy distance）.
- Acronym: 日本語（English、ABBR） once, the full-width 、 inside; afterwards the
  acronym alone, as the English writes it. "high-bandwidth memory (HBM)" →
  広帯域メモリ（high-bandwidth memory、HBM）, then HBM.
- A Latin proper name with an acronym takes only the acronym in parentheses:
  Deep Convolutional GAN（DCGAN）, Kernel Inception Distance（KID）. An
  acronym that is a name and not a Japanese term may take its English
  expansion: MINE（mutual information neural estimation）.
- An eponymous term with an acronym puts the acronym after the names, before
  the head noun: オルンシュタイン・ウーレンベック（OU）過程 ; Donsker–Varadhan（DV）下界.

### 10.5 Spacing inside terms

The §2.2 space applies inside compounds, and it overrides glossary entries
written without it (VC次元 → VC 次元, ODEソルバー → ODE ソルバ).

| Case | Example |
|---|---|
| Latin name or acronym + Japanese noun | He 初期化, F1 スコア, Q 学習, KV キャッシュ, ビジョン Transformer, マルチ GPU, 確率フロー ODE, I/O 律速 |
| Single Latin letter or math + noun | $n$ グラム, f ダイバージェンス, $f$ ダイバージェンス, $\mathbf{v}$ 予測, Top-$k$ ルーティング, $\lambda$ 収益 |
| Parameterised property | $L$ 滑らか, $\mu$ 強凸, $(L_0, L_1)$ 滑らか, $\kappa$ リプシッツ性, $\alpha$ 安定分布 |
| Digit + noun or counter | 2 標本検定, 1 リプシッツ, 3 アトム分布, 2 元対称通信路, 1 段階法, 1 つ抜き交差検証 |
| Inline code inside a term: code in backticks, Japanese modifier before it | デバイス対応の `Trainer` |

### 10.6 Numbers and orders

| Rule | Example |
|---|---|
| Kanji numerals in these set words, in addition to §4: 一次 (approximation), 二次 (bound, convergence, program), 二階 (derivative), 二値, 二峰性. | "first-order approximation" → 一次近似 ; "second derivative" → 二階微分 ; "quadratic convergence" → 二次収束 ; 二次上界 |
| Digits for a counted order: tensor order 階, Markov, solver and Wasserstein order 次. | "third-order tensor" → 3 階テンソル ; "$m$-th order Markov model" → $m$ 次マルコフモデル ; "2-Wasserstein distance" → 2 次ワッサースタイン距離 ; 1 次 / 2 次ソルバ |
| Counts of an operation: term + 数 or 回数. | "MACs" → 積和演算数 ; "number of function evaluations" → 関数評価回数（NFE） |
| A unit whose katakana would be ambiguous stays in Latin script. | "nats per byte" → nat/byte (not ナット) |

### 10.7 Word formation

| Pattern | Rule | Example |
|---|---|---|
| -er / -or loanwords | §3.3 applies to every new word and compound: drop the final ー. Exceptions keep it like ユーザー: ワーカー, ギャザー. | サンプラ, トレーナ, ソルバ, ローダ, ヘッダ, プロファイラ, ラッパ, 損失スケーラ |
| "-limited", "-bound" | X 律速, paired with 計算律速, メモリ律速 | 帯域幅律速, レイテンシ律速, ノイズ律速 |
| "-dominated" | X 支配, usually in parentheses after the regime | 小バッチ（ノイズ支配）領域 |
| "X parallelism" | X 並列 | データ並列, テンソル並列, パイプライン並列 |
| "X-to-Y", "one-vs-rest" | 対 | 系列対系列学習, 1 対他 |
| "-ability" | 〜性 | 可制御性, 可観測性, 置換同変性 |
| Verb from a technical noun | noun + する or 化する; the same noun in every form across prose, slides and exercises | 蒸留 / 蒸留する ; 再ノイズ化する ; patchify → パッチ化 |
| Convergence modes | する-verb | "converges in probability" → 確率収束する |
| Coordinate compound "A–B" | ・ in the English order | 行列・ベクトル積, キー・値ヘッド, 知覚・歪みトレードオフ, 予測子・修正子 |
| Alternatives the English writes "A / B" | keep the slash between whole terms, both halves parallel | 順方向 KL / 逆方向 KL ; 局所誤差 / 大域誤差 |
| A new term next to an existing one | Build it from the glossary parts, in their order, and mirror the existing pattern; do not coin a parallel family. | ソフト最大値 → ハード最大値 ; 信頼上限 → 信頼下限 ; ノイズ除去拡散確率モデル |
| A standard science or engineering term exists | Use it, not katakana. | べき乗則, 桁落ち, 損益分岐点, 経験則; 平方完成, 望遠鏡和 |
| Metaphor | The literal technical term, not the image. | "winner's curse" → 勝者の呪い ; "dead zone" → 不感帯 |
| UI labels | The official localized label in its UI form; a shorter noun form is allowed in prose. | "Restart Kernel and Run All Cells" → カーネルを再起動してすべてのセルを実行 |

### 10.8 Consistency of senses

- Where English uses one word for two concepts, keep two Japanese terms, as
  in §7.1, and check the lexicon's `sense` field before choosing. Examples
  the chapters fixed: 精度 (numeric) vs 適合率 (metric) vs 精度行列; 想起
  (memory recall) vs 再現率 (metric); 通信路 (information theory) vs チャネル (CNN);
  過剰訓練 vs 過学習; 条件性 (numerical) vs 条件付け (probability); 縮約 (tensor) vs
  縮小写像 (RL); 補間 vs 補完; 特徴写像 vs 特徴マップ; 偏り (of a coin) vs バイアス.
- Point vs value: a location takes 点 (極小点, 大域的最小点), a function value 値
  (極小値, 大域的最小値).
- Estimator vs estimate: 推定量 (the function), 推定値 (its value).
- Opposed pairs stay parallel: 上界 / 下界, 行フルランク / 列フルランク,
  主実行可能 / 双対実行可能, 勾配上昇法 / 勾配降下法, 陰的 / 陽的, 二峰性 / 単峰性 / 多峰性.
- A recurring metaphor is one word in prose and slides, chosen so that it
  does not collide with an existing term: "rung" → 段階 (not ステップ), "clock"
  (log-SNR time) → 時計 (not クロック), "strays" → 逸脱サンプル (not 外れ値).
- A chapter's "running example" keeps that chapter's word (通し例 or 共通例題,
  as the lexicon records it).
- Emphasised code-argument words keep the emphasis and are translated inside
  it: `*left*` → *左* (§2.1: no added 「」).

## 11. Academic verification and university terminology rulings (2026-12-02)

Checked on 2026-12-02 against Japanese university curricula, lecture notes, and open mathematical/DL tutorials (`glossary/sources/ja-academic-2026-12-02.jsonl`, `glossary/review/ja-master-glossary.md`):

- **Deep learning & large language model curricula:** [東京大学 松尾・岩澤研究室 Deep Learning 基礎講座](https://weblab.t.u-tokyo.ac.jp/lecture/course-list/deep-learning/), [東京大学 松尾・岩澤研究室 大規模言語モデル講座](https://weblab.t.u-tokyo.ac.jp/lecture/course-list/large-language-model/) (`深層学習`, `機械学習`, `自己アテンション`, `大規模言語モデル`, `事前学習`, `事後学習`), and [Preferred Networks ディープラーニング入門：ニューラルネットワークの基礎](https://tutorials.chainer.org/ja/13_Basics_of_Neural_Networks.html) (`全結合層`, `パラメータ`, `オプティマイザ`, `誤差逆伝播法`, `フレームワーク`).
- **Linear algebra, optimization & probability/statistics:** [京都大学 線形代数学講義資料（関戸）](https://ds.k.kyoto-u.ac.jp/wp-content/uploads/2021/10/slide-03a.pdf) (`帯行列`, `正定値行列`, `固有値`, `固有ベクトル`, `正規直交基底`), [京都大学 RIMS 機械学習における最適化理論（鈴木大慈）](https://www.kurims.kyoto-u.ac.jp/coss/coss2020/suzuki-lecture1.pdf) (`凸関数`, `凸最適化`, `確率的勾配降下法`, `汎化誤差`, `経験リスク最小化`, `ヘッセ行列`, `鞍点`), [PFN 線形代数の基礎](https://tutorials.chainer.org/ja/05_Basics_of_Linear_Algebra.html), [PFN 確率・統計の基礎](https://tutorials.chainer.org/ja/06_Basics_of_Probability_Statistics.html) (`標準正規分布`, `共分散行列`, `最尤推定`), and [東京大学 Python プログラミング入門（NumPy）](https://utokyo-ipp.github.io/5/5-3.html) (`配列`, `組み込み`, `コード`, `ノートブック`).

Book-wide audit and glossary alignment rulings (2026-12-02):

1. **Zero unresolved concepts (`1,216 / 1,216`):** resolved all 25 previously `unresolved` concepts (`入力`, `出力`, `パラメータ`, `ウィンドウ`, `パッチ`, `エッジ`, `スタック`, `フレームワーク`, `コード`, `全結合層`, `垂直`, `ノートブック`, `画像`, `局所性`, `要素`, `エッジマップ`, `平坦化する`, `帯行列`, `組み込み`, `深層学習`, `機械学習`, `配列`, `オプティマイザ`, `事後学習`, `標準正規分布`).
2. **Mechanical normalization of §2.2/§10.5 spacing & §3.3 long vowels (24 concepts):** inserted half-width spaces between Latin/digits and Japanese in all 22 mixed-script glossary `preferred` terms (`Q 学習`, `VC 次元`, `Xavier 初期化`, `He 初期化`, `KV キャッシュ`, `Transformer ブロック`, `ビジョン Transformer`, `拡散 Transformer`, `ニューラル ODE`, `確率フロー ODE`, `ODE ソルバ`, `逆時間 SDE`, `深層 Q ネットワーク`, `p 値`, `n グラム`, `F1 スコア`, `f ダイバージェンス`, `QK 回路`, `OV 回路`, `Top-k ルーティング`, `Transformer エンコーダ`, `Transformer デコーダ`) and dropped final `ー` in `ODE ソルバ` and `数値ソルバ` (and in 3 occurrences of `ラッパ` in `ja/book/`).
3. **Sense & point-vs-value reconciliation (§10.8):** aligned `極小点` / `大域的最小点` (with `極小値` / `大域的最小値` as function-value alternatives), `系列対系列`, `重み共有`, and `サンプリング誤差`, and recorded dual-sense alternatives (`精度` alongside `正解率`, `特徴写像` alongside `特徴マップ`, `通信路` alongside `チャネル`).
