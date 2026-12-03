# Dive into Deep Learning (2nd Edition) — Japanese Master Glossary (`ja`)

Source-traceable English → Japanese (`ja`) terminology reference and 2026-12-02 academic verification log for `d2l-neu` in `d2l-localization`.

## Summary of the 2026-12-02 Overhaul

- **Total concepts**: `1216` (`0` unresolved — all 25 previously `unresolved` concepts resolved).
- **Status breakdown**: `193` `verified_external`, `159` `verified_d2l`, `22` `invariant`, `842` `proposed`, `0` `unresolved`.
- **Entries updated or newly verified in this sweep**: `95` entries aligned with `ja/style.md` (§1–§11), `ja/decisions.md` (`2,996` folded lexicon entries), all `234` translated chapters in `ja/book/`, and Japanese university curricula and open tutorials from [UTokyo Matsuo–Iwasawa Deep Learning](https://weblab.t.u-tokyo.ac.jp/lecture/course-list/deep-learning/) & [LLM Courses](https://weblab.t.u-tokyo.ac.jp/lecture/course-list/large-language-model/), [Kyoto University Linear Algebra (Sekido)](https://ds.k.kyoto-u.ac.jp/wp-content/uploads/2021/10/slide-03a.pdf), [Kyoto University RIMS Optimization for ML (Suzuki)](https://www.kurims.kyoto-u.ac.jp/coss/coss2020/suzuki-lecture1.pdf), [PFN Chainer Tutorials — Linear Algebra](https://tutorials.chainer.org/ja/05_Basics_of_Linear_Algebra.html), [Probability & Statistics](https://tutorials.chainer.org/ja/06_Basics_of_Probability_Statistics.html), & [Neural Networks](https://tutorials.chainer.org/ja/13_Basics_of_Neural_Networks.html), and [UTokyo Python/NumPy Textbook](https://utokyo-ipp.github.io/5/5-3.html).

## 1. Core Disambiguations & 2026-12-02 Unifications

| English Term | Preferred (`ja`) | Secondary / Sense-Specific Forms | Rationale & Attestation |
| :--- | :--- | :--- | :--- |
| `train` vs. `learn` / `pretraining` vs. `post-training` | **訓練** vs. **学習** / **事前学習** vs. **事後学習** | ✗ トレーニング | Native review ruling (`ja/style.md` §7.1, §9.4) and [UTokyo LLM Course](https://weblab.t.u-tokyo.ac.jp/lecture/course-list/large-language-model/) |
| `parameter` / `optimizer` / `solver` / `wrapper` | **パラメータ** / **オプティマイザ** / **ソルバ** / **ラッパ** | `パラメーター`, `オプティマイザー` (secondary) | Dropped final `ー` on `-er`/`-or`/`-ar` loanwords per `ja/style.md` §3.3 & §10.7; fixed 3 remaining `ラッパー` in `ja/book/` |
| Mixed CJK–Latin compounds (`Q-learning`, `VC dimension`, `KV cache`) | **Q 学習**, **VC 次元**, **KV キャッシュ**, **Xavier 初期化** | Unspaced forms kept in `alternatives` | Enforced half-width space across all 22 mixed-script glossary `preferred` terms (`ja/style.md` §2.2 & §10.5) |
| `local minimum` / `global minimum` | **極小点** / **大域的最小点** | `極小値` / `大域的最小値` (function value) | Point vs. value distinction (`ja/style.md` §10.8 & `ja/decisions.md`) |
| `accuracy` / `feature map` / `channel` | **正解率** / **特徴マップ** / **チャネル** | `精度` (numeric) / `特徴写像` (kernel) / `通信路` (info theory) | Sense separation per `ja/style.md` §10.8 |

## 2. Complete Changelog of Resolved, Reconciled & Verified Entries

| Concept ID | English | Previous (`ja`) | Updated Preferred (`ja`) | Status Transition |
| :--- | :--- | :--- | :--- | :--- |
| `matrix-multiplication` | matrix multiplication | 行列積 | **行列積** | `proposed → verified_external` |
| `eigenvalue` | eigenvalue | 固有値 | **固有値** | `proposed → verified_external` |
| `joint-distribution` | joint distribution | 同時分布 | **同時分布** | `proposed → verified_external` |
| `marginal-distribution` | marginal distribution | 周辺分布 | **周辺分布** | `proposed → verified_external` |
| `normal-distribution` | normal distribution | 正規分布 | **正規分布** | `proposed → verified_external` |
| `bayes-theorem` | Bayes' theorem | ベイズの定理 | **ベイズの定理** | `proposed → verified_external` |
| `sequence-to-sequence` | sequence-to-sequence | 系列対系列モデル | **系列対系列** | `proposed → proposed` |
| `transformer` | transformer | Transformer | **Transformer** | `verified_external → invariant` |
| `bert` | BERT | BERT | **BERT** | `proposed → invariant` |
| `q-learning` | Q-learning | Q学習 | **Q 学習** | `verified_external → verified_external` |
| `local-minimum` | local minimum | 極小値 | **極小点** | `proposed → proposed` |
| `global-minimum` | global minimum | 大域的最小値 | **大域的最小点** | `proposed → proposed` |
| `adam` | Adam | Adam | **Adam** | `verified_external → invariant` |
| `adagrad` | AdaGrad | AdaGrad | **AdaGrad** | `verified_external → invariant` |
| `rmsprop` | RMSProp | RMSProp | **RMSProp** | `proposed → invariant` |
| `lagrange-multiplier` | Lagrange multiplier | ラグランジュ乗数 | **ラグランジュ乗数** | `proposed → verified_external` |
| `word2vec` | word2vec | word2vec | **word2vec** | `proposed → invariant` |
| `bleu` | BLEU | BLEU | **BLEU** | `proposed → invariant` |
| `neural-ode` | Neural ODE | ニューラルODE | **ニューラル ODE** | `proposed → proposed` |
| `empirical-risk-minimization` | empirical risk minimization | 経験リスク最小化 | **経験リスク最小化** | `proposed → verified_external` |
| `p-value` | p-value | p値 | **p 値** | `proposed → proposed` |
| `convex-set` | convex set | 凸集合 | **凸集合** | `proposed → verified_external` |
| `xavier-initialization` | Xavier initialization | Xavier初期化 | **Xavier 初期化** | `verified_external → verified_external` |
| `n-gram` | n-gram | nグラム | **n グラム** | `proposed → proposed` |
| `ode-solver` | ODE solver | ODEソルバー | **ODE ソルバ** | `proposed → proposed` |
| `adamw` | AdamW | AdamW | **AdamW** | `proposed → invariant` |
| `shampoo` | Shampoo | Shampoo | **Shampoo** | `proposed → invariant` |
| `muon` | Muon | Muon | **Muon** | `proposed → invariant` |
| `linear-independence` | linear independence | 線形独立 | **線形独立** | `proposed → verified_external` |
| `probability-flow-ode` | probability-flow ODE | 確率フローODE | **確率フロー ODE** | `proposed → proposed` |
| `kv-cache` | KV cache | KVキャッシュ | **KV キャッシュ** | `proposed → proposed` |
| `transformer-block` | transformer block | Transformerブロック | **Transformer ブロック** | `proposed → proposed` |
| `vision-transformer` | vision transformer | ビジョンTransformer | **ビジョン Transformer** | `proposed → proposed` |
| `he-initialization` | He initialization | He初期化 | **He 初期化** | `proposed → proposed` |
| `gelu` | GELU | GELU | **GELU** | `proposed → invariant` |
| `vc-dimension` | VC dimension | VC次元 | **VC 次元** | `verified_external → verified_external` |
| `deep-q-network` | deep Q-network | 深層Qネットワーク | **深層 Q ネットワーク** | `proposed → proposed` |
| `positive-definite-matrix` | positive definite matrix | 正定値行列 | **正定値行列** | `proposed → verified_external` |
| `symmetric-matrix` | symmetric matrix | 対称行列 | **対称行列** | `proposed → verified_external` |
| `vector-space` | vector space | ベクトル空間 | **ベクトル空間** | `proposed → verified_external` |
| `subspace` | subspace | 部分空間 | **部分空間** | `proposed → verified_external` |
| `quadratic-form` | quadratic form | 二次形式 | **二次形式** | `proposed → verified_external` |
| `singular-matrix` | singular matrix | 特異行列 | **特異行列** | `proposed → verified_external` |
| `invertible-matrix` | invertible matrix | 可逆行列 | **可逆行列** | `proposed → verified_external` |
| `orthonormal-basis` | orthonormal basis | 正規直交基底 | **正規直交基底** | `proposed → verified_external` |
| `singular-value` | singular value | 特異値 | **特異値** | `proposed → verified_external` |
| `sampling-error` | sampling error | 標本誤差 | **サンプリング誤差** | `proposed → proposed` |
| `adaln-zero` | adaLN-Zero | adaLN-Zero | **adaLN-Zero** | `proposed → invariant` |
| `f1-score` | F1 score | F1スコア | **F1 スコア** | `proposed → proposed` |
| `generalization-error` | generalization error | 汎化誤差 | **汎化誤差** | `proposed → verified_external` |
| `transformer-encoder` | transformer encoder | Transformerエンコーダ | **Transformer エンコーダ** | `proposed → proposed` |
| `transformer-decoder` | transformer decoder | Transformerデコーダ | **Transformer デコーダ** | `proposed → proposed` |
| `reverse-time-sde` | reverse-time SDE | 逆時間SDE | **逆時間 SDE** | `proposed → proposed` |
| `ddpm` | DDPM | DDPM | **DDPM** | `proposed → invariant` |
| `ddim` | DDIM | DDIM | **DDIM** | `proposed → invariant` |
| `diffusion-transformer` | diffusion transformer | 拡散Transformer | **拡散 Transformer** | `proposed → proposed` |
| `hyperband` | Hyperband | Hyperband | **Hyperband** | `proposed → invariant` |
| `f-divergence` | f-divergence | fダイバージェンス | **f ダイバージェンス** | `proposed → proposed` |
| `infonce` | InfoNCE | InfoNCE | **InfoNCE** | `proposed → invariant` |
| `numerical-solver` | numerical solver | 数値ソルバー | **数値ソルバ** | `proposed → proposed` |
| `qk-circuit` | QK circuit | QK回路 | **QK 回路** | `proposed → proposed` |
| `ov-circuit` | OV circuit | OV回路 | **OV 回路** | `proposed → proposed` |
| `rmsnorm` | RMSNorm | RMSNorm | **RMSNorm** | `proposed → invariant` |
| `alibi` | ALiBi | ALiBi | **ALiBi** | `proposed → invariant` |
| `weight-tying` | weight tying | 重み結合 | **重み共有** | `proposed → proposed` |
| `top-k-routing` | top-k routing | Top-kルーティング | **Top-k ルーティング** | `proposed → proposed` |
| `all-gather` | all-gather | all-gather | **all-gather** | `proposed → invariant` |
| `reduce-scatter` | reduce-scatter | reduce-scatter | **reduce-scatter** | `proposed → invariant` |
| `reflow` | Reflow | Reflow | **Reflow** | `proposed → invariant` |
| `mamba` | Mamba | Mamba | **Mamba** | `proposed → invariant` |
| `input` | input | *(unresolved)* | **入力** | `unresolved → verified_external` |
| `output` | output | *(unresolved)* | **出力** | `unresolved → verified_external` |
| `parameter` | parameter | *(unresolved)* | **パラメータ** | `unresolved → verified_external` |
| `window` | window | *(unresolved)* | **ウィンドウ** | `unresolved → proposed` |
| `patch` | patch | *(unresolved)* | **パッチ** | `unresolved → proposed` |
| `edge` | edge | *(unresolved)* | **エッジ** | `unresolved → proposed` |
| `stack` | stack | *(unresolved)* | **スタック** | `unresolved → proposed` |
| `framework` | framework | *(unresolved)* | **フレームワーク** | `unresolved → verified_external` |
| `program-code` | code | *(unresolved)* | **コード** | `unresolved → verified_external` |
| `dense-layer` | dense layer | *(unresolved)* | **全結合層** | `unresolved → verified_external` |
| `vertical` | vertical | *(unresolved)* | **垂直** | `unresolved → proposed` |
| `jupyter-notebook` | notebook | *(unresolved)* | **ノートブック** | `unresolved → verified_external` |
| `image` | image | *(unresolved)* | **画像** | `unresolved → verified_external` |
| `locality` | locality | *(unresolved)* | **局所性** | `unresolved → proposed` |
| `element` | entry | *(unresolved)* | **要素** | `unresolved → verified_external` |
| `edge-map` | edge map | *(unresolved)* | **エッジマップ** | `unresolved → proposed` |
| `flatten` | flatten | *(unresolved)* | **平坦化する** | `unresolved → proposed` |
| `banded-matrix` | banded matrix | *(unresolved)* | **帯行列** | `unresolved → verified_external` |
| `built-in` | built-in | *(unresolved)* | **組み込み** | `unresolved → verified_external` |
| `deep-learning` | deep learning | *(unresolved)* | **深層学習** | `unresolved → verified_external` |
| `machine-learning` | machine learning | *(unresolved)* | **機械学習** | `unresolved → verified_external` |
| `array` | array | *(unresolved)* | **配列** | `unresolved → verified_external` |
| `optimizer` | optimizer | *(unresolved)* | **オプティマイザ** | `unresolved → verified_external` |
| `post-training` | post-training | *(unresolved)* | **事後学習** | `unresolved → verified_external` |
| `standard-normal-distribution` | standard normal distribution | *(unresolved)* | **標準正規分布** | `unresolved → verified_external` |
