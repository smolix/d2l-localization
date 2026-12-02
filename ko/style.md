# Style guide: Korean (ko)

Authoritative translation and editorial guide for the Korean edition of *Dive into Deep Learning* ([d2l.ai](https://d2l.ai/), `smolix/d2l-neu`). Read this guide alongside `TRANSLATING.md` (§7–§8) before translating or editing any unit. Every rule states one decision, one reason, and concrete `English → Korean` or `✗ wrong / ✓ right` examples grounded in the live Korean first-edition draft ([ko.d2l.ai](https://ko.d2l.ai/) and [d2l-ko.pdf](https://ko.d2l.ai/d2l-ko.pdf)), the upstream Korean repository ([`d2l-ai/d2l-ko`](https://github.com/d2l-ai/d2l-ko)), the first-edition English baseline ([en-v2.d2l.ai](https://en-v2.d2l.ai/) and [classic.d2l.ai](https://classic.d2l.ai/chapter_linear-networks/index.html)), Korean national orthography and mathematical standards ([국립국어원 어문 규범](https://korean.go.kr/kornorms/regltn/regltnView.do), [대한수학회 수학용어사전](https://www.kms.or.kr/mathdict/list.html)), the nine-model `conv-layer` evaluation benchmark, and the `bin/l10n` Quarto/XeLaTeX/Reveal.js/Beamer/PowerPoint build pipeline.

**Order of authority:** `ko/decisions.md` (the running lexicon), then this guide (`ko/style.md`), then the canonical glossary (`glossary/terms/ko.jsonl` and `glossary/exports/ko.md`). Verified glossary entries (`verified_d2l`, `verified_external`, `invariant`) and lexicon entries are binding (`TRANSLATING.md` §7).

**Variety and publishing standard:** Write modern South Korean technical prose (`ko-KR`) adhering to the [National Institute of Korean Language (NIKL) Korean Orthography (`한글 맞춤법`)](https://korean.go.kr/kornorms/regltn/regltnView.do) and [NIKL Loanword Transcription Rules (`외래어 표기법`)](https://korean.go.kr/kornorms/regltn/regltnView.do?regltn_code=0003), except where an entrenched Korean deep learning convention is explicitly locked in §2.1 and §3. Never use North Korean terminology, archaic Sino-Korean calques (`구배`, `역행렬식`, `사상함수` where modern terms exist), mixed casual speech levels (`-해요`, `-거든`), or untranslated English sentences in captions or headings.

## 0. Provenance: How to Use `ko.d2l.ai` and `d2l-ai/d2l-ko`

Auditing live [ko.d2l.ai](https://ko.d2l.ai/) ([d2l-ko.pdf](https://ko.d2l.ai/d2l-ko.pdf), stamped `2020년 01월 05일`, 286 pages) against [`d2l-ai/d2l-ko`](https://github.com/d2l-ai/d2l-ko) (`master`) and [en-v2.d2l.ai](https://en-v2.d2l.ai/) uncovered a critical split across **three provenance strata**:

1. **Live `ko.d2l.ai` is frozen at English `v0.5.0` (Jan 2020, MXNet/Gluon), NOT `d2l-ai/d2l-ko` `master`:** Live [ko.d2l.ai](https://ko.d2l.ai/) covers only frontmatter (`서문`, [이 책의 사용 방법](https://ko.d2l.ai/chapter_how-to-use/how-to-use.html)) and four content chapters (`1. 딥러닝 소개`, `2. 딥러닝 맛보기`, `3. 딥러닝 기초`, `4. 딥러닝 계산`, plus `5. Appendix`). CNNs, Modern CNNs, RNNs, Attention/Transformers, Optimization, Performance, CV, and NLP were never deployed to `ko.d2l.ai`.
2. **Emulate the Voice of Stratum 2 (Human Engineer Prose in Live Ch. 2–4), While Filtering Its Bugs:**
   - **Stratum 1 — Post-edited NMT (`서문` & [Ch. 1 `deep-learning-intro.html`](https://ko.d2l.ai/chapter_introduction/deep-learning-intro.html)):** Contains neural machine translation calques (`구글의 조수` for *Google Assistant*, `상점 보조자` for *shop assistants*, `이메일의 산에서 발굴`), comma-split clauses, and register slips (`제시한다`, `활용하세요`). Do **not** imitate Stratum 1.
   - **Stratum 2 — Human Translation by 김무현, 이경수 & Contributors ([`how-to-use.html`](https://ko.d2l.ai/chapter_how-to-use/how-to-use.html), [Ch. 2 `crashcourse`](https://ko.d2l.ai/chapter_crashcourse/index.html), [Ch. 3 `deep-learning-basics`](https://ko.d2l.ai/chapter_deep-learning-basics/index.html), [Ch. 4 `model-construction`](https://ko.d2l.ai/chapter_deep-learning-computation/model-construction.html), and human-edited [`TERMINOLOGY.md`](https://github.com/d2l-ai/d2l-ko/blob/master/TERMINOLOGY.md)):** Uses warm, collegial `합니다체` (`직접 구현해 보겠습니다`, `살펴보겠습니다`, `정의합니다`) with brisk transitions between math and code. **Adopt this approachable lecture voice**, while strictly avoiding Stratum 2's unedited draft errors (documented in §7.3: calling *regularization* `정규화`, *normal distribution* `표준 분포`, *joint probability* `교차 확률`, inverting *forward propagation* as `역전파(forward propagation)`, leaving figure captions in English, repeating `드롭아웃(dropout)` 26 times on one page, and mismatching particles after parentheticals like `손실(loss)를`).
   - **Stratum 3 — Undeployed Dec 2021 AWS Translate `v0.17.1` Overwrite ([`d2l-ai/d2l-ko` `master`](https://github.com/d2l-ai/d2l-ko), `translator = aws`):** Committed in bulk across 167 chapter files alongside `*_origin.md` tracking files; full of severe MT sense errors (`관절 확률` for *joint probability*, `번역 불변성` for *translation invariance*, `규범` for *norm*, `욕심 많은 검색` for *greedy search*, `음수 샘플링` for *negative sampling*, `변압기` for *Transformer*). **Never** copy prose or unverified terms from `d2l-ko` `master`.
3. **Respect `d2l-localization` Prose-Only Scope (`DESIGN.md` §3):** Fenced code blocks, `#` comments inside code cells, standalone display equations (`$$...$$`), and SVG figure labels stay in English in `smolix/d2l-neu` and do not appear in translation slots. Translate all prose blocks, headings, list items, table cells, figure/table captions, `:begin_tab:` notes, callout boxes, slides, and exercises completely.

## 1. Register (`문체`), Voice, and Korean Sentence Architecture

### 1.1 Speech Levels Across Block Kinds (`합니다체` Body, `하십시오체` Exercises, Compact Slides)

**Decision: Use polite formal `하십시오체/합니다체` (`-합니다`, `-입니다`, `-됩니다`, `-보겠습니다`, `-살펴봅시다`) uniformly across all body prose, list items, framework tab notes, and callout boxes; use formal `하십시오체` imperatives/questions (`-하십시오`, `-해 보십시오`, `-입니까?`) in exercises; and use concise `한다체` (`-한다`, `-된다`, `-이다`) or noun-phrase endings (`명사형 종결`) on slides.**
Reason: `합니다체` matches Stratum 2 of [ko.d2l.ai](https://ko.d2l.ai/chapter_deep-learning-basics/linear-regression-scratch.html), [PyTorch Korea Tutorials](https://tutorials.pytorch.kr/), [Hugging Face Transformers Korean Docs](https://huggingface.co/docs/transformers/ko/glossary), and leading Korean practitioner textbooks (*핸즈온 머신러닝*, *밑바닥부터 시작하는 딥러닝*). Keeping exercises in `하십시오체` avoids jarring mid-page switches to `해라체` (`-하라`) or informal `해요체` (`-해 보세요`), while `한다체`/noun-endings on slides save 2–4 syllables per bullet so text fits the `720 px` projector viewport (§6).

| Block `kind` | Mandatory Ending Style | `✓` Correct Korean | `✗` Forbidden Drift |
| :--- | :--- | :--- | :--- |
| `paragraph`, `list_item`, `tab_note`, `note` | `합니다체` (`-합니다`, `-입니다`, `-보겠습니다`, `-봅시다`); questions `-입니까?` / `-할까요?` (sparingly for gentle rhetorical pivots; default `-입니까?` / `-일까요?` — never mix `-해요` in statements!) | `이 절에서는 확률적 경사 하강법을 살펴보겠습니다.` | `살펴본다.` / `살펴볼게요.` / `살펴보아요.` |
| `exercise` | Formal `하십시오체`: `-하십시오`, `-해 보십시오`, `-보이십시오`, `-구현하십시오`; questions `-무엇입니까?`, `-어떻게 변합니까?`, `-성립합니까?` | `1. [code] **커널 직접 설계하기**. 수평 에지를 검출하는 커널을 설계하십시오.` | `설계하라.` / `설계해 보세요.` |
| `caption` | Standalone phrase without `.` in English → noun phrase (`명사형`, no `.`); full sentence(s) ending with `.` → noun lead-in + `.` + `합니다체` | `2차원 교차 상관 연산. 색칠된 부분은 첫 번째 출력 원소의 계산에 사용된 입력과 커널 원소를 나타냅니다.` | Leaving captions in English (`ko.d2l.ai` Ch. 3 bug) or ending sentences in `-나타낸다.` |
| `heading`, `slide_title`, `table_row` | Concise noun phrase (`명사구`) or `-하기` verbal noun; no trailing `.` | `선형 회귀 처음부터 구현하기` · `가중치 감쇠` | `선형 회귀를 처음부터 구현합니다.` |
| `slide_text` | Fragment bullet (no `.` in English) → compact noun phrase; full-sentence bullet (ends with `.` in English) → `한다체` (`-한다`, `-된다`, `-이다`); slide question → `-인가?` / `-할까?` | `- **편향 흡수**: 1로 채운 열을 추가하면 아핀 변환이 단일 행렬 곱으로 단순화된다.` | `- **편향 흡수**: 1로 채워진 열을 추가하게 되면 아핀 변환을 단일 행렬 곱으로 단순화할 수 있습니다.` (overflows slide) |

### 1.2 Rendering English `"We"` and `"You"` Without Pronoun Clutter

**Decision: Omit `우리는` / `우리가` / `우리의` in ordinary prose (encoding collegial `"we"` in verb endings like `-보겠습니다`, `-봅시다`, `-할 수 있습니다`), and NEVER translate `"you"` as `당신`.**
Reason: Korean is a pro-drop language; repeating `우리는` in every clause is unmistakable English translationese, and `당신` sounds confrontational or awkward in Korean technical writing.

| English Pattern | Korean Rule | Example |
| :--- | :--- | :--- |
| `"We first construct a convolutional layer and initialize its kernel…"` | Zero subject + `-합니다` / `-보겠습니다` | `먼저 합성곱 층을 구성하고 커널을 무작위 텐서로 초기화합니다.` (✗ `우리는 먼저 합성곱 층을 구성하고 우리는…`) |
| `"Let us implement…"`, `"Now let's see…"` | `이제 …을 구현해 보겠습니다.` / `…을 살펴봅시다.` | `"Let us implement a 2D convolutional layer based on corr2d."` → ``이제 앞서 정의한 `corr2d` 함수를 바탕으로 2차원 합성곱 층을 구현해 보겠습니다.`` |
| `"In this section / chapter / book, we…"` | `이 절에서는` / `이 장에서는` / `이 책에서는` + zero subject | `"In this section, we introduce SGD."` → `이 절에서는 확률적 경사 하강법을 소개합니다.` |
| `"our model"`, `"our dataset"` | `이 모델`, `해당 데이터셋`, or bare noun | `"our model overfits"` → `모델이 과적합됩니다` (✗ `우리의 모델이…`) |
| `"you"` / `"you can"` / `"as you can see"` | Zero subject (`확인할 수 있습니다`, `보듯이`) or `독자 여러분` (Preface only) | `"How would you design a blur kernel?"` → `블러 커널을 어떻게 설계하면 될까요?` or (in exercise) `블러 커널을 어떻게 설계할지 설명하십시오.` (✗ `당신은 어떻게…`) |
| `"we"` = human beings (e.g., visual attention) | `사람은` / `인간은` | `"We humans attend selectively."` → `사람은 시각 정보를 선택적으로 주시합니다.` |

### 1.3 Sentence Shape & Mathematical Korean Connectives

- **Ban double passives (`-되어지다`) and gratuitous `-에 의해` passives (`번역투 피동`).** Convert English passives into active Korean clauses or clean lexical `-되다` verbs: `"is called"` → `(이)라 부릅니다` / `(이)라 합니다`; `"is defined as"` → `(으)로 정의합니다` / `(으)로 정의됩니다`; `"is denoted by"` → `(으)로 표기합니다`; `"is given by"` → `다음과 같이 주어집니다`.
  - ✗ `손실이 계산되어지고 그레이디언트가 역전파에 의해 갱신되어집니다.`
  - ✓ `먼저 손실을 계산한 뒤 역전파로 매개변수를 갱신합니다.`
- **Ban empty Sino-Korean light-verb wrappers (`~을 진행하다`, `~에 대한 수행을 하다`).**
  - ✗ `입력에 대해 패딩을 진행합니다` ([ko.d2l.ai §1.3](https://ko.d2l.ai/chapter_introduction/deep-learning-intro.html) MT calque) → ✓ `입력 둘레에 패딩을 추가합니다` / `입력을 패딩합니다`.
- **Cap adnominal `의` chains at two per noun phrase.** Replace stacked English `of` phrases with compound nouns or relative clauses:
  - ✗ `신경망의 첫 번째 층의 출력의 형상` → ✓ `신경망 첫 번째 층의 출력 형상`.
- **Unpack heavy English post-nominal relative clauses (`which...`, `where...`) chronologically.** Within a single `<!--en:...-->` block (`TRANSLATING.md` §3), split an overloaded sentence into two crisp Korean sentences rather than stacking a 40-syllable modifier before a noun (never move content across block markers).
- **Drop calqued indefinite articles (`하나의`).** Omit English `a`/`an` unless the exact count `1` (`단일`, `한 개의`) carries mathematical contrast:
  - ✗ `하나의 합성곱 층은 하나의 입력과 하나의 커널 사이의 교차 상관을 계산하는 하나의 층입니다.`
  - ✓ `합성곱 층은 입력과 커널 사이의 교차 상관 연산을 수행하고 스칼라 편향을 더해 출력을 생성합니다.`
- **Standardize mathematical Korean connectives and derivation formulas:**
  - Setup & definitions: `$x$ 를 …라 하자` (slides/proofs) or `$x$ 를 …라 합시다` / `$x$ 를 …로 두면` (body prose); `주어진 $\mathbf{X}$ 에 대해`; `일반성을 잃지 않고` (*without loss of generality*); `(으)로 표기합니다` (*denoted by*).
  - Logic & quantifiers: `만약 …이면` (*if … then*); `오직 …일 때만` (*only if*); `…이기 위한 필요충분조건은 …입니다` (*if and only if*); `…을 만족하는` (*such that*); `모든 $x$ 에 대해` / `임의의 $x$ 에 대해` (*for all / any*); `적어도 하나 존재합니다` (*there exists*); `기껏해야` / `최대` (*at most*); `적어도` / `최소` (*at least*); `상수 배 차이를 제외하면` (*up to a constant factor*).
  - Calculus, probability & asymptotics: `$x$ 에 대한 미분` / `$x$ 에 대하여 미분하면` (*with respect to $x$*); `양변에 기댓값을 취하면` (*taking expectations on both sides*); `각각` placed **before** the predicate (`높이와 너비가 각각 $h$ 와 $w$ 인 커널`, never at the end of the sentence); `독립 항등 분포(i.i.d.)` (*independent and identically distributed*, `독립 동일 분포` accepted); `거의 확실하게` (*almost surely*); `확률 수렴` (*convergence in probability*); `분포 수렴` (*convergence in distribution*).

## 2. Orthography, Punctuation, Spacing, Particles (`조사`), Emphasis, and Cross-References

### 2.1 NIKL Orthography: `사이시옷` (`제30항`), Loanwords (`외래어 표기법`), and Compound Spacing (`제50항`)

#### A. Deterministic `사이시옷` Rule for `-값` Compounds ([한글 맞춤법 제30항](https://www.korean.go.kr/nkview/nknews/200503/80_3.html))
Attach `사이시옷` (`ㅅ`) before native Korean `값` (`[깝]`) **if and only if** the preceding stem is an established two-syllable open-vowel (무받침) Sino-Korean/native noun. Never attach `ㅅ` after a final consonant (받침) or after 3+ syllable `-화(化)` derivatives:

| Category | Mandatory Standard (`preferred`) | Non-Standard (`alternatives` only) | Rule & NIKL/KMS Authority |
| :--- | :--- | :--- | :--- |
| Open-vowel 2-syllable stem + `값` (**attach `ㅅ`**) | **`고윳값`**, **`특잇값`**, **`기댓값`**, **`최댓값`**, **`최솟값`**, **`절댓값`**, **`근삿값`**, **`초깃값`**, **`대푯값`**, **`임곗값`**, **`경곗값`**, **`결괏값`**, **`함숫값`** | `고유값`, `특이값`, `기대값`, `최대값`, `최소값`, `절대값`, `근사값`, `초기값`, `대표값`, `임계값`, `경계값`, `결과값`, `함수값` | Open vowel + `[깝]` tensing requires `ㅅ` per [NIKL Q&A #311559 (`임곗값`)](https://www.korean.go.kr/front/onlineQna/onlineQnaView.do?mn_id=216&qna_seq=311559&pageIndex=1) and [NIKL Q&A #320064 (`결괏값`)](https://www.korean.go.kr/front/onlineQna/onlineQnaView.do?mn_id=216&qna_seq=320064&pageIndex=1). Fixes `기대값`/`고유값` in `ko.d2l.ai`. |
| Consonant-final (받침) stem + `값` (**no `ㅅ`, solid**) | **`극값`**, **`입력값`**, **`출력값`**, **`손실값`**, **`특성값`**, **`예측값`**, **`실젯값`** (`실제` open vowel → `실젯값`!), **`참값`**, **`중앙값`**, **`평균값`** | `입력 값`, `출력 값`, `손실 값` | Consonant coda (`ㄱ`, `ㄹ`, `ㅇ`, `ㅁ`, `ㄴ`) cannot take `사이시옷`. |
| 3+ syllable `-화` stem + `값` (**no `ㅅ`**) | **`활성화값`** (or `활성화 값`) | ✗ `활성홧값` (forbidden) | Polymorphemic `-화` derivatives never take `사이시옷`. |

#### B. Canonical Loanword Spellings ([외래어 표기법](https://korean.go.kr/kornorms/regltn/regltnView.do?regltn_code=0003))
Always write standard Korean loanword transcriptions (`alternatives` in `ko.jsonl` hold legacy variants only so `l10n check` does not raise false warnings):
- **`노름`** (*norm*, [KMS standard](https://www.kms.or.kr/mathdict/list.html?key=ename&keyword=norm); ✗ `놈` from `ko.d2l.ai` §2.4, ✗ `규범` from cheatsheet MT).
- **`그레이디언트`** (*gradient* $\nabla f$; ✗ `그래디언트` in prose, ✗ `변화도`).
- **`블록`** (*block*; ✗ `블럭` mixed in [ko.d2l.ai §4.1](https://ko.d2l.ai/chapter_deep-learning-computation/model-construction.html)), **`페널티`** (*penalty*; ✗ `패널티`), **`메커니즘`** (*mechanism*; ✗ `메카니즘`), **`브로드캐스팅`** (*broadcasting*; ✗ `브로드케스트`), **`옵티마이저`** (*optimizer*; ✗ `옵티마이져`), **`매개변수`** / **`하이퍼파라미터`** (✗ `파라메터` / `파라매터`).
- **`에포크`** (*epoch*; `에폭` in `alternatives`), **`윈도`** (*window*, [NIKL Q&A #337278](https://www.korean.go.kr/front/onlineQna/onlineQnaView.do?mn_id=216&qna_seq=337278&pageIndex=1); `윈도우` in `alternatives`), **`플로`** in loanword compounds (`플로 매칭`, `옵티컬 플로`; `흐름` in semantic math compounds `정규화 흐름`, `확률 흐름 ODE`, `정류 흐름`), **`인코더` / `디코더`** (✗ `엔코더`), **`로짓`** (*logit*), **`리지`** (*ridge*: `리지 회귀`, `리지 포인트`; `릿지` in `alternatives`), **`푸아송`** (*Poisson*; ✗ `포아송`), **`마르코프`** (*Markov*; ✗ `마코브`), **`프로베니우스`** (*Frobenius*; ✗ `푸로베니우스`), **`헤세 행렬`** (*Hessian matrix*; `헤시안` in `alternatives`), **`야코비 행렬`** (*Jacobian matrix*; `자코비안` in `alternatives`), **`가우스`** in classical math nouns (`가우스 분포`, `가우스 과정`, `가우스 커널`; `가우시안` in `alternatives`).

#### C. Technical Compound Spacing ([한글 맞춤법 제50항](https://korean.go.kr/kornorms/regltn/regltnView.do))
Follow NIKL's word-level spacing principle (`원칙`) for multi-word technical phrases while writing lexicalized 2-morpheme nouns and affixal `-화/-법/-기/-층/-망` derivatives solid:
- **Spaced by word unit (`preferred` in `ko.jsonl`):** `정규 분포`, `표준 정규 분포`, `확률 변수`, `확률 밀도 함수`, `목적 함수`, `손실 함수`, `활성화 함수`, `가중치 감쇠`, `합성곱 신경망`, `순환 신경망`, `경사 하강법`, `확률적 경사 하강법`, `배치 정규화`, `층 정규화`, `잔차 연결`, `어텐션 메커니즘`, `사전 학습`, `미세 조정`, `사후 학습`, `강화 학습`, `검색 증강 생성`. (`ko.jsonl` stores unspaced Article-50 permitted forms like `정규분포`, `손실함수`, `경사하강법`, `배치정규화` in `alternatives`.)
- **Written solid:** `딥러닝`, `머신러닝`, `매개변수`, `하이퍼파라미터`, `합성곱`, `순전파`, `역전파`, `신경망`, `은닉층`, `밀집층`, `합성곱층` / `합성곱 층` (use `합성곱 층` when `합성곱` modifies `층`, `은닉층`/`출력층`/`입력층`/`밀집층` for 2-syllable Sino-Korean roots), `과적합`, `과소적합`, `정칙화`, `정규화`, `표준화`, `초기화`, `양자화`, `병렬화`, `토크나이저`, `옵티마이저`, `트랜스포머`.

### 2.2 Punctuation (Modern Horizontal Korean Typography)

Korean technical publishing uses **half-width ASCII `.`, `,`, `:`, `;`, `?`, `!`, and `()`** with standard Korean trailing spaces—never Chinese/Japanese full-width `，`, `。`, `：`, `（）`, or `、`!

| Mark | Korean Rule | Example |
| :--- | :--- | :--- |
| Period `.` & Comma `,` | Half-width `.` and `,` followed by 1 ASCII space (or end of block). Never put `.` at the end of headings or slide titles. | `먼저 손실을 계산하고, 이어서 매개변수를 갱신합니다.` |
| Parentheses `()` | Half-width `(…)` with **NO space** between the Korean headword and `(`, **NO inner spaces**, and **NO space** before an attached Korean particle (`조사`)! When no particle follows, put 1 space after `)`. | `*드롭아웃*(dropout)을 적용하면` · `확률적 경사 하강법(SGD)은` · `합성곱 신경망(CNN) 아키텍처` |
| Enumeration & Middle dot `·` | Separate 3+ parallel items with `, ` (`패딩, 스트라이드, 팽창` or `패딩, 스트라이드 및 팽창`). Use middle dot `·` (`U+00B7`, unspaced) for tight symmetric pairs (`입력·출력 채널`, `훈련·검증 오차`). | `"strides, padding, and dilation"` → `패딩, 스트라이드, 팽창` |
| Quotation marks | Curved `“…”` (`U+201C`/`U+201D`) for highlighted terms/concepts and `‘…’` (`U+2018`/`U+2019`) for glossed meanings or nested quotes. Inside HTML/Quarto attributes (`title="..."`), use `‘…’` or `“…”`, never straight ASCII `"`! | `이 연산을 흔히 “합성곱”이라 부릅니다.` · `title="‘깊다’는 것은 무슨 뜻일까?"` |
| Ranges `~` & En dash `–` | Wave dash `~` (unspaced) for numeric/percentage ranges in Korean prose (`40~55`, `87%~90%`; never LaTeX `$\sim$`, which means "distributed as"). Unspaced en dash `–` (`U+2013`) for co-author names and paired concepts (`Nadaraya–Watson`, `편향–분산 트레이드오프`, `1777–1855`). | `"87–90%"` → `87%~90%` · `Cauchy–Schwarz 부등식` |
| Em dash `—` | Prefer commas, colons, or parentheses `()` for English `—` parentheticals; if retaining an em dash, surround `—` with spaces (` — `) at most once per paragraph (never Pandoc `---`). | `"the bias—a scalar offset—shifts…"` → `스칼라 오프셋인 편향은 …을 이동시킵니다.` |

### 2.3 Spacing & Phonological Particle (`조사`) Rules Around `$math$`, `` `code` ``, Latin, and `:numref:`

#### A. Pipeline Adjacency Rule (`tools/l10n/protect.py` & Pandoc Safety)
1. **Reference roles and inline math (`cjk_adjacent: letters`):** `tools/l10n/protect.py` and `TRANSLATING.md` §4 **hard-reject** any unit in which a reference token (``:numref:`...` ``, ``:eqref:`...` ``, ``:exref:`...` ``, ``:cite:`...` ``, ``:citet:`...` ``) or inline math (`$...$`) touches a Hangul character directly (and in Pandoc, ``:numref:`fig_x`에서`` turns into `@fig-x에서`, corrupting the reference key!).
   - **Rule:** Always put **one ASCII space** (or ASCII punctuation `(`, `)`, `,`, `.`) between any `:numref:`/`:eqref:`/`:exref:`/`:cite:`/`:citet:` or `$...$` token and any adjacent Hangul character:
     - ✓ ``입력 텐서 $\mathbf{X}$ 와 커널 $\mathbf{K}$ 의 교차 상관``
     - ✓ ``:numref:`sec_sgd` 에서 살펴본 것처럼``
     - ✗ ``입력 텐서 $\mathbf{X}$와`` / ✗ ``:numref:`sec_sgd`에서`` (hard rejected by `l10n apply` / breaks Pandoc!)
   - **Tip to minimize awkward spaced particles after `$math$`:** Place a Korean category noun before `$math$` when natural (`학습률 $\eta$`, `가중치 행렬 $\mathbf{W}$`, `손실 함수 $\mathcal{L}$`), or when a particle follows `$math$`, leave the single required space (`$\mathbf{w}$ 를 갱신합니다`) with the phonologically exact particle below.
2. **Plain Latin words/acronyms & inline code spans:** `protect.py` allows Hangul particles directly after plain Latin words and backticked inline code!
   - **Attach particles directly (no space)** to plain Latin acronyms/names and inline code: `` `corr2d`를 호출하여 ``, `` `X`의 형상 ``, `SGD는`, `PyTorch에서`, `LoRA를`, `GPU로`.
   - **Put 1 ASCII space** between a standalone Latin proper modifier and a following Korean noun: `Transformer 블록`, `AdamW 옵티마이저`, `ReLU 활성화 함수`, `KV 캐시`, `GPU 메모리`, `Xavier 초기화`, `Roofline 모델` (`ko.jsonl` keeps unspaced variants like `KV캐시`, `Xavier초기화` in `alternatives`).
   - **Symbolic hyphenated math prefixes:** Write `$L$-매끄러움` (*$L$-smoothness*), `$f$-발산` (*$f$-divergence*), `$p$-Wasserstein 거리`, `Top-$k$ 라우팅` (the ASCII `-` prevents `$` from touching Hangul; never write `$s$2` with a digit directly touching closing `$`).
   - **No soft line wraps inside a block:** Write each paragraph, bullet, or caption on a single line (except structural sub-lists in exercises).

#### B. Deterministic Korean Particle (`조사`) Allomorph Selection (`은/는`, `이/가`, `을/를`, `와/과`, `으로/로`)
Every two-form Korean particle MUST match the Korean pronunciation of the immediately preceding head element—fixing one of the most pervasive defect classes in [ko.d2l.ai](https://ko.d2l.ai/chapter_deep-learning-basics/linear-regression-scratch.html) (`손실(loss)를`, `은닉층(hidden layer)를`, `놈(norm)와`, `선형 회귀(linear regression)과는`):

| Preceding Element | Phonological Rule | Vowel-Final / `ㄹ`-Coda Examples | Consonant-Final (받침) Examples |
| :--- | :--- | :--- | :--- |
| **Korean noun + `(English)` gloss** | **Parentheses are transparent!** Agree strictly with the **Korean noun before `(`**, NEVER the English inside `(...)`! | `회귀(regression)는`, `가중치(weight)를`, `오차(error)와`, `변수가(variable)` | `손실(loss)을` (✗ `를`), `은닉층(hidden layer)을` (✗ `를`), `노름(norm)과` (✗ `와`), `커널(kernel)로` (`ㄹ` 받침 → `로`!) |
| **Letter-read acronyms (initialisms)** | Follow Korean letter names: vowel-ending (`A,B,C,D,E,F,G,H,I,J,K,O,P,Q,S,T,U,V,W,X,Y,Z`); **`L [엘]` & `R [알]` (`ㄹ` coda → `은/이/을/과/로`)**; **`M [엠]` & `N [엔]` (`ㅁ/ㄴ` coda → `은/이/을/과/으로`)** | `SGD는`, `MLP를`, `GPU가`, `PCA로`, `KV를`, **`RL을`**, **`KL로`** (`ㄹ` takes `로`, never `으로`!) | `CNN은`, `RNN을`, `LLM이`, `LSTM으로`, `GAN과`, `SVM으로` |
| **Word-read acronyms & model names** | Follow established Korean loanword pronunciation | `BERT[버트]는`, `RoPE[로프]를`, `LoRA[로라]가`, `ReLU[렐루]를`, `SwiGLU[스위글루]로`, `PyTorch[파이토치]에서`, `BLEU[블루]를`, `ZeRO[제로]는` | `Adam[아담]은`, `Muon[뮤온]을`, `ResNet[레즈넷]은`, `ImageNet[이미지넷]으로` |
| **Math symbols (`$...$`)** | Follow standard Korean math reading (`x [엑스]`, `y [와이]`, `\theta [세타]`, `\sigma [시그마]` = vowel; **`l [엘]`, `r [알]` = `ㄹ` coda**; **`m [엠]`, `n [엔]`, `\epsilon [엡실론]` = `ㅁ/ㄴ` coda**). For complex formulas, prepend a noun (`식 $…$ 에서`, `행렬 $\mathbf{W}^{(l)}$ 은`) | `$\mathbf{x}$ 를`, `$\mathbf{w}$ 가`, `$\theta$ 는`, `$\eta$ 로`, **`$l$ 로`**, **`$r$ 을`** | `$n$ 은`, `$m$ 개의`, `$\epsilon$ 으로`, `$k$ 는` |
| **Arabic numerals & `%`** | Follow Sino-Korean reading of the **last digit**: open vowel **`2[이], 4[사], 5[오], 9[구]`**; 받침 **`0[영], 1[일], 3[삼], 6[육], 7[칠]`**; **`8[팔]` (`ㄹ` coda → `은/이/을/과/로`)**; `% [퍼센트]` = vowel | `2는`, `4를`, `5와`, `9로`, `92.3%를`, **`8로`** (✗ `8으로`!) | `0은`, `1을`, `3과`, `6이`, `7로`→✗ **`7은`/`7으로`**, `10은`, `256을` |

### 2.4 Emphasis Markers & CommonMark Flanking-Delimiter Guardrails

**Decision: Keep `*...*` and `**...**` on the exact semantic target, never add unprompted emphasis, and ALWAYS place parenthetical glosses, colons, periods, quotes, and Korean particles (`조사`) OUTSIDE `*...*` and `**...**`.**

**Critical CommonMark / Pandoc / Jupyter Parser Trap:** Hangul syllables (`가-힣`) have Unicode Category `Lo` (neither whitespace nor punctuation). Under CommonMark's right-flanking rule, a closing `**` or `*` preceded by punctuation (`)`, `:`, `.`, `?`, `"`, `”`) **fails to close** if followed immediately by a Hangul character—printing literal `**` in HTML, Colab, and PDF!

| Pattern | `✓` Safe Everywhere | `✗` Broken in CommonMark / Pandoc |
| :--- | :--- | :--- |
| Bold term + acronym + particle | `**확률적 경사 하강법**(SGD)은 핵심 알고리즘입니다.` | `**확률적 경사 하강법(SGD)**은…` (renders literal `**`!) |
| First-mention italic gloss + particle | `*드롭아웃*(dropout)을 적용합니다.` | `*드롭아웃(dropout)*을 적용합니다.` (renders literal `*`!) |
| Bold bullet lead-in + colon | `- **좌상단 기준점**: 0부터 시작하는 인덱스를…` | `- **좌상단 기준점:**0부터…` |
| Bold exercise title + period | `1. [code] **표본 평균 수축**. 본문의 시뮬레이션을…` | `1. [code] **표본 평균 수축.**본문의…` |
| Quoted emphasized term | `“*합성곱*”이라 부르지만 실제로는 교차 상관입니다.` | `*“합성곱”*이라 부르지만…` (fails to close!) |

*(Rendering note: Hangul fonts lack true italics, and synthetic oblique shearing degrades readability. `ko/strings.yml` sets `fonts.emphasis: "bold"`, rendering `*...*` cleanly in bold across HTML, XeLaTeX PDFs, and Beamer via `fonts-emphasis.patch`. Keep single `*...*` in Markdown wherever English uses `*...*`.)*

### 2.5 Cross-References, Citations, and the Mandatory Invariable-Particle Rule

In `d2l-localization`, `ko/strings.yml` sets `xref.ch: "{n}장"`, `xref.sec: "{n}절"`, `quarto.crossref-fig-prefix: "그림"`, `quarto.crossref-tbl-prefix: "표"`, `quarto.crossref-eq-prefix: "식"`, and `quarto.crossref-exr-title: "연습 문제"`.

1. **Never write `제`, `장`, `절`, `섹션`, `그림`, `표`, `식`, `방정식`, or `연습 문제` around `:numref:`, `:eqref:`, or `:exref:`**—the build supplies the Korean label automatically!
2. **HARD GRAMMAR RULE — Use ONLY Single-Form (Invariable) Particles After Cross-References:**
   Because `:numref:\`fig_x\`` (`그림 6.2.1` vs `그림 6.2.2`), `:numref:\`tab_x\``, `:eqref:\`eq_x\``, `:exref:\`ex_x\``, and unnumbered chapters (`서문` vs `설치`) expand at build time to strings whose final character may or may not have 받침 (and can renumber in later editions!), **attaching any two-form particle (`은/는`, `이/가`, `을/를`, `와/과`, `으로/로`, `으로부터/로부터`) directly after a reference token is strictly forbidden** (every baseline model in `evals/ko-conv-layer/` failed on this). Always use **invariable single-form particles** (`에서`, `에서는`, `에`, `의`, `부터`, `까지`, `보다`, `처럼`, `도`, `만`) or `참조` / noun wrappers (`및` for coordination):

| Source Token | `✓` Correct Korean Wrapper (Invariable Particle / Noun) | Rendered Output | `✗` Forbidden (Duplicate Noun or Two-Form Particle) |
| :--- | :--- | :--- | :--- |
| ``:numref:`chap_opt` `` | ``:numref:`chap_opt` 에서 다룹니다`` · ``(:numref:`chap_opt` 참조)`` | `9장 에서 다룹니다` · `(9장 참조)` | ``제 :numref:`chap_opt` 장에서`` · ``:numref:`chap_opt` 을`` |
| ``:numref:`sec_sgd` `` | ``:numref:`sec_sgd` 에서 유도한 바와 같이`` | `9.2절 에서 유도한 바와 같이` | ``:numref:`sec_sgd` 절에서`` · ``:numref:`sec_sgd` 과`` |
| ``:numref:`fig_corr` `` | ``:numref:`fig_corr` 에서 보듯이`` · ``:numref:`fig_corr` 에서는 …을 보여 줍니다`` | `그림 6.2.1 에서 보듯이` | ``그림 :numref:`fig_corr``` · ``:numref:`fig_corr` 은/는/이/가/을/를`` |
| ``:numref:`tab_x` `` | ``:numref:`tab_x` 에 정리되어 있습니다`` · ``:numref:`tab_x` 의 결과`` | `표 7.6.1 에 정리되어 있습니다` | ``표 :numref:`tab_x``` · ``:numref:`tab_x` 를`` |
| ``:eqref:`eq_loss` `` | ``:eqref:`eq_loss` 에 대입하면`` · ``:eqref:`eq_loss` 에 의해`` · ``:eqref:`eq_loss` 의 우변을`` | `식 3.1.5 에 대입하면` | ``식 :eqref:`eq_loss``` · ``:eqref:`eq_loss` 를`` · ``:eqref:`eq_loss` 로부터`` |
| ``:exref:`ex_x` `` | ``(:exref:`ex_x` 참조)`` · ``:exref:`ex_x` 에서 확인합니다`` | `(연습 문제 4 참조)` | ``연습 문제 :exref:`ex_x``` · ``:exref:`ex_x` 를`` |
| Two refs coordinated | ``:numref:`fig_a` 및 :numref:`fig_b` 에서`` | `그림 6.2.1 및 그림 6.2.2 에서` | ``:numref:`fig_a` 와/과 :numref:`fig_b` `` |
|Inclusive range | ``:numref:`chap_preliminaries` 부터 :numref:`chap_computation` 까지`` | `1장 부터 5장 까지` | En dash `–` between two `:numref:` roles |
| ``:cite:`He.2016` `` | ``잔차 연결 :cite:`He.2016` 을 도입합니다.`` or clause-end ``…도입했습니다 :cite:`He.2016`.`` | `…도입했습니다 (He 외, 2016).` | Placing `:cite:` after `.` |
| ``:citet:`He.2016` `` | ``:citet:`He.2016` 의 연구에서는 …을 제안했습니다.`` (invariable `의`!) | `He 외 (2016) 의 연구에서는…` | ``:citet:`He.2016` 은/는`` (year digits vary in 받침!) |
| Slide `§{sec_sgd}` | `§{sec_sgd} 참조` (keep `§{sec_a}–§{num:sec_b}` verbatim) | `§9.2 참조` | Using `:numref:` on slides |
| Slide `§{num:chap_opt}` | `§{num:chap_opt}장` (`num:` prints bare number only) | `9장` | Bare `§{num:chap_opt}` without `장` |

### 2.6 Math, Code Spans, Display Equations (`$$...$$`), and Token Reordering

- **Korean SOV word order & `NOTES` token-order declaration:** Korean places modifiers and equations before the main verb (`"We update $\mathbf{w}$ after every minibatch of $B$ examples"` → `$B$ 개의 표본으로 이루어진 미니배치마다 $\mathbf{w}$ 를 갱신합니다`). When natural Korean reverses the order of protected tokens (`$...$`, `` `...` ``, `:numref:`), **reorder into idiomatic Korean and record the block hash in `=== NOTES ===`** (`TRANSLATING.md` §4 & §9) rather than writing distorted English-order Korean.
- **Clauses before and after display equations (`$$...$$`):** Because `$$...$$` sits outside translation blocks, finish the preceding Korean clause cleanly (`다음과 같이 정의됩니다:` when English ends with `:`, or `다음이 성립합니다.` / `다음과 같습니다` matching source punctuation—never leave a Korean verb dangling *after* `$$...$$`!). Start post-equation parameter explanations with `여기서 $n$ 은 표본 수이고…` (never start a post-equation block with a lone comma or particle).
- **Protected math containing English words (`$i^{\textrm{th}}$`, `$\text{softmax}$`):** Copy `$...$` byte-for-byte (`$i^{\textrm{th}}$ 층`; do not add `번째` if `\textrm{th}` is already inside `$...$`).
- **Break multi-step inline math chains on slides:** Split `$u = x^2 \to y = 3u$` into `$u = x^2$ $\to$ $y = 3u$` where English uses separate spans so `.reveal .math.inline` (`white-space: nowrap`) never overflows slide margins.

## 3. Terminology Policy, Canonical Families, and Bilingual Glosses

### 3.1 Institutional Precedence & Retained Latin Identifiers

Follow a strict four-tier Korean authority hierarchy:
1. **Math & Statistics:** [대한수학회 수학용어사전 (KMS)](https://www.kms.or.kr/mathdict/list.html) and [한국통계학회 통계학용어 (KOSHIS)](https://www.koshis.or.kr/space/glossary.php?page=357).
2. **Orthography & Loanwords:** [국립국어원 한글 맞춤법·외래어 표기법 (NIKL)](https://korean.go.kr/kornorms/regltn/regltnView.do).
3. **DL Frameworks & ICT:** [Hugging Face Transformers Korean Glossary](https://huggingface.co/docs/transformers/ko/glossary), [PyTorch Korea Translation Guide](https://github.com/PyTorchKorea/tutorials-kr/blob/master/TRANSLATION_GUIDE.md) (filtering idiosyncratic v1 `변화도`), and [TTA 정보통신용어사전](https://terms.tta.or.kr/main.do).
4. **University Courses & Canonical Korean Textbooks:** SNU/KAIST deep learning lectures, Goodfellow et al. *심층 학습* (JPub), Géron *핸즈온 머신러닝* (Hanbit), Saito *밑바닥부터 시작하는 딥러닝* (Hanbit), and Sutton & Barto *단단한 강화학습* (JPub).

**Korean vs. Latin Script Policy:**
- **Always use Korean terms or naturalized Hangul loanwords** for mathematical, statistical, and general ML concepts (`텐서`, `행렬`, `층`, `가중치`, `편향`, `손실 함수`, `경사 하강법`, `그레이디언트`, `합성곱`, `풀링`, `패딩`, `스트라이드`, `드롭아웃`, `어텐션`, `트랜스포머`, `임베딩`, `토큰`, `사전 학습`, `미세 조정`, `사후 학습`, `정칙화`, `정규화`, `표준화`). Never write casual Konglish in prose (`loss를 줄이다`, `layer를 쌓다`, `fine-tuning하다`).
- **Keep exact English Latin script (no plural `-s`!)** for proper names of architectures, named algorithms/optimizers, activation acronyms, datasets, metrics, hardware, and dtypes: `ResNet`, `AlexNet`, `LeNet`, `VGG`, `NiN`, `GoogLeNet`, `DenseNet`, `ConvNeXt`, `U-Net`, `ViT`, `DiT`, `BERT`, `RoBERTa`, `GPT`, `T5`, `LLaMA`, `DeepSeek`, `Mamba`, `S4`, `HiPPO`, `DeltaNet`, `RetNet`, `GLA`, `Adam`, `AdamW`, `AdaGrad`, `RMSProp`, `Adadelta`, `Yogi`, `Muon`, `K-FAC`, `Shampoo`, `ReLU`, `Leaky ReLU`, `PReLU`, `GELU`, `SiLU`, `SwiGLU`, `RMSNorm`, `QK-Norm`, `adaLN-Zero`, `RoPE`, `ALiBi`, `FlashAttention`, `PagedAttention`, `GQA`, `MQA`, `MLA`, `MoE`, `LoRA`, `QLoRA`, `RLHF`, `DPO`, `PPO`, `TRPO`, `GRPO`, `REINFORCE`, `SARSA`, `DQN`, `SAC`, `CQL`, `GAE`, `DDPM`, `DDIM`, `CFG`, `LDM`, `MeanFlow`, `MINE`, `InfoNCE`, `GPTQ`, `AWQ`, `SmoothQuant`, `ZeRO`, `FSDP`, `NCCL`, `ImageNet`, `Fashion-MNIST`, `BLEU`, `ROUGE`, `FID`, `KID`, `GPU`, `CPU`, `TPU`, `HBM`, `SRAM`, `Tensor Core`, `NVLink`, `CUDA`, `im2col`, `` `bf16` ``, `` `fp16` ``, `` `fp8` ``, `` `tf32` ``, `NF4`.
  - *(Fixes `d2l-ko` transliterations like `아담`, `아다그라드`, `렐루`, `글로벌 벡터`, and [ko.d2l.ai §3.4](https://ko.d2l.ai/chapter_deep-learning-basics/softmax-regression.html)'s half-Latin `Softmax 회귀` → write **`소프트맥스 회귀`** in prose, keeping `` `softmax` `` in code/math!)*
- **Match English acronym granularity:** Where English writes `CNN`, `RNN`, `MLP`, `SGD`, `LLM`, `MDP`, `ODE`, `SDE`, `SVD`, `PCA`, `ELBO`, `KL`, `KV`, keep the uppercase acronym (`심층 CNN`); where English writes the full words (*convolutional neural network*), write the full Korean term (`합성곱 신경망`).

### 3.2 Definitive Rulings on the 15 Disputed Korean Term Families

Every entry below is enforced across `ko/decisions.md` and `glossary/terms/ko.jsonl` (with widespread synonyms stored in `alternatives` to prevent false-positive `l10n check` warnings):

| Concept Family | Canonical Preferred (`ko`) | Accepted `alternatives` & First-Mention Gloss | Pedagogical & Linguistic Rationale |
| :--- | :--- | :--- | :--- |
| **1. `gradient` vs. `slope`** | **`그레이디언트`** ($\nabla f$ vector/tensor) · **`기울기`** (1D line *slope*) · **`경사`** in fixed names (`경사 하강법`, `확률적 경사 하강법`, `켤레 경사법`, `정책 경사`) | `그래디언트`, `기울기` (for gradient compounds in `ko.jsonl` alts), `변화도` | Separates 1D *slope* (`기울기`) from $\nabla_{\mathbf{w}}\mathcal{L}$ (`그레이디언트`) so Ch. 1.4/2.1 never produce `"기울기 $w$ 에 대한 손실의 기울기"`. Obeys NIKL `[ɡreɪdiənt]` (*핸즈온 머신러닝*, *심층 학습*): `그레이디언트 소실`, `그레이디언트 폭주`, `그레이디언트 클리핑`, `그레이디언트 누적`. |
| **2. `parameter` & `hyperparameter`** | **`매개변수`** (`모델 매개변수`, `자연 매개변수`, `재매개변수화`, `활성 매개변수`) · **`하이퍼파라미터`** | `파라미터`, `모수` (Ch. 36 stats) · `초매개변수` | Matches KMS, PyTorch KR, *밑바닥부터 시작하는 딥러닝*, and *심층 학습*; scales cleanly to Ch. 36 `자연 매개변수` and `재매개변수화 트릭` while pairing naturally with `하이퍼파라미터`. Reserve `인자` for Python function *arguments*. |
| **3. `regularization` vs. `normalization` vs. `standardization`** | **`정칙화`** (*regularization*) · **`정규화`** (*normalization*) · **`표준화`** (*standardization*) | `규제` (gloss `*정칙화*(regularization, 규제)` once at §2.7) | Eliminates `ko.d2l.ai` §3.12's fatal collision of `정규화` for both *regularization* and *batch normalization*. `정칙화` matches KMS, [`d2l-ko/TERMINOLOGY.md`](https://github.com/d2l-ai/d2l-ko/blob/master/TERMINOLOGY.md), and `KL 정칙화 강화 학습`. |
| **4. `likelihood`** | **`가능도`** (`로그 가능도`, `최대 가능도 추정`, `음의 로그 가능도`, `주변 가능도`) | `우도` (gloss `*가능도*(likelihood, 우도)` once in Ch. 2/36) | Unanimous modern standard of KMS, KSS, Korean textbooks, and `ko.d2l.ai`. Distinguish *estimator* **`최대 가능도 추정량`** from *estimation* **`최대 가능도 추정`**. |
| **5. `learning` / `training` / `pretraining` / `fine-tuning` / `post-training`** | **`학습`** (paradigms: `지도 학습`, `강화 학습`, `표현 학습`, `문맥 내 학습`) · **`훈련`** (process/splits: `훈련 데이터셋`, `훈련 손실`, `훈련 오차`, `모델을 훈련하다`) · **`사전 학습`** / **`미세 조정`** / **`사후 학습`** (LLM stages; `학습 후 양자화` for PTQ) | `사전 훈련`, `파인튜닝`, `사후 훈련`, `포스트 트레이닝` | Keeps `훈련` (*training*) distinct from `학습` (*learning*) in generalization theory while matching universal Korean LLM usage (`사전 학습`, `미세 조정`, `사후 학습`) in Hugging Face KR and TTA. |
| **6. `feature` & `feature map`** | **`특성`** (`입력 특성`, `특성 벡터`, `특성 공학`, `특성 추출`) · **`특성 맵`** (CNN spatial tensor) · **`특성 사상`** (RKHS kernel map $\phi(\mathbf{x})$) | `특징`, `특징 맵`, `피처`, `피처 맵` (gloss `*특성 맵*(feature map, 특징 맵)` once in §6.2) | Unifies tabular ML (Ch. 2/42), kernel methods (Ch. 33/40), Transformers ([HF KR](https://huggingface.co/docs/transformers/ko/glossary)), and CNNs (Ch. 6–7), while separating spatial `특성 맵` from mathematical $\phi: \mathcal{X}\to\mathcal{H}$ `특성 사상` (and never colliding with `고유벡터` *eigenvector*). |
| **7. `concatenate` vs. `connection` vs. `joint`** | **`이어붙이기`** / verb `이어붙이다` (`concatenate`, `torch.cat`) · **`연결`** (topological *connection*: `완전 연결 층`, `잔차 연결`, `스킵 연결`) · **`결합`** (*joint*: `결합 확률`, `결합 분포`) | `연접` (TTA), `결합`, `컨캐터네이션` | Prevents DenseNet (§7.5) from confusing channel *concatenation* (`이어붙이기`) with topological *skip connections* (`스킵 연결`), and keeps `결합 분포` (*joint distribution*) unambiguous. |
| **8. `projection`** | **`사영`** (linear algebra / convex set orthogonal projection: `직교 사영`, `사영 행렬`, `사영 경사 하강법`) · **`투영`** (neural linear projection layers: `선형 투영`, `출력 투영`, `저랭크 키-값 투영`) | Cross-listed (`투영` / `사영`) | Follows KMS `사영` in Ch. 1.3/33/35 proofs and Hugging Face KR / Transformer convention `투영` for learnable $W_Q, W_K, W_V, W_O$ layers in Ch. 10–11. |
| **9. `preconditioning` vs. `preprocessing`** | **`선조건화`** / **`선조건자`** (*preconditioning* / *preconditioner*, `구조화 선조건자`) · **`전처리`** (*data preprocessing*: `데이터 전처리`) | `전조건화`, `예조건화` | KMS numerical linear algebra standard; fixes `d2l-ko`'s collision of *preconditioning* with data `전처리` and MT `학습`. |
| **10. `forward / backward pass` & `propagation`** | **`순전파`** (*forward propagation / forward pass*) · **`역전파`** (*backpropagation / backward pass*, `시간을 통한 역전파` BPTT) | `순방향 패스`, `역방향 패스`, `순방향 계산` | Idiomatic Korean DL pair; fixes [ko.d2l.ai §3.14.4](https://ko.d2l.ai/chapter_deep-learning-basics/backprop.html)'s critical inversion `역전파(forward propagation)`. |
| **11. Reinforcement learning core** | **`수익`** (*return* $G_t$) · **`탐험` / `활용`** (*exploration / exploitation*) · **`활성 정책` / `비활성 정책`** (*on-policy / off-policy*) · **`오프라인 강화 학습`** (*offline RL*) · **`가치 함수`** / **`행동 가치 함수`** | `리턴`, `이득` · `온폴리시` / `오프폴리시`, `동일 정책` / `이종 정책` | Matches Sutton & Barto *단단한 강화학습*; keeps RL `수익` distinct from Python `반환값`, RL `탐험` distinct from beam `탐색` and RAG `검색`, and *off-policy* (`비활성 정책` / `오프폴리시`) distinct from `오프라인 강화 학습`. |
| **12. `bootstrap` vs. `bootstrapping`** | **`부트스트랩`** (Ch. 36.5 statistical resampling: `부트스트랩 재표집`) · **`부트스트래핑`** (Ch. 14.3 RL TD target update from an estimate) | `부트스트랩법` | Mirrors the clean semantic split between statistical resampling and TD self-updating. |
| **13. Information theory (`surprisal`, `perplexity`, `cross-entropy`)** | **`자기 정보량`** (*surprisal*, gloss `*자기 정보량*(surprisal, 놀람도)`) · **`혼란도`** (*perplexity*, gloss `*혼란도*(perplexity, 퍼플렉시티)`) · **`교차 엔트로피`** (*cross-entropy*) | `놀람도` · `퍼플렉시티` · `크로스 엔트로피` | Standard Korean information theory & NLP terms; replaces MT `서프라이즈`/`놀라움` and `당혹감`. |
| **14. `rank`, `trace`, `norm`, `outer product`** | **`랭크`** (matrix *rank*: `저랭크 근사`, `저랭크 적응` LoRA; gloss `계수(rank)` at Ch. 33 def.) · **`대각합`** (*trace*) · **`노름`** (*norm*) · **`외적`** (*outer product* $\mathbf{u}\mathbf{v}^\top$; specify `벡터곱` when 3D $\mathbf{u}\times\mathbf{v}$ cross product appears) | `계수` (matrix rank) · `트레이스` · `놈` · `텐서곱` | Using `랭크` avoids colliding with polynomial/regression *coefficient* (`계수`) throughout ML chapters while noting KMS `계수` at definition. |
| **15. `lazy initialization`** | **`지연 초기화`** (*lazy initialization*, `LazyLinear`) | `초기화 지연`, `유예 초기화` | Clean modifier–noun order for 2nd-edition PyTorch `Lazy*` modules (updating `ko.d2l.ai` §4.3 `초기화 지연`). |

### 3.3 Bilingual Gloss Policy (`*용어*(english)`)

**Decision: Add the lowercase English original in half-width parentheses immediately after the Korean term (outside `*...*`, with NO preceding space) at most ONCE per numbered section page—never in headings, figure/table captions, slides, exercises, or table cells.**
Reason: Fixes [ko.d2l.ai §3.13 (`dropout.html`)](https://ko.d2l.ai/chapter_deep-learning-basics/dropout.html), which repeated `드롭아웃(dropout)` 26+ times on a single page and cluttered headings like `3.12. 가중치 감쇠 (weight decay)`.

1. **When to gloss:**
   - Whenever the English source introduces a concept in italics (`*receptive field*` → `*수용 영역*(receptive field)`).
   - At the first body mention on a page of a key technical or newly coined 2nd-edition concept (`*정칙화*(regularization)`, `*어텐션 싱크*(attention sink)`, `*프리필*(prefill)`, `*유효 처리량*(goodput)`, `*추측 디코딩*(speculative decoding)`, `*정류 흐름*(rectified flow)`, `*선조건자*(preconditioner)`).
   - Check `=== CONTEXT ===` first: if an earlier unit of the **same page** already glossed the term, do not gloss it again.
2. **Never gloss:** Proper names kept in Latin (`Transformer`, `AdamW`, `LoRA`, `FlashAttention`), elementary math/CS nouns (`행렬`, `벡터`, `함수`, `평균`, `분산`, `배열`, `코드`), or fully naturalized everyday loanwords after their defining section (`데이터셋`, `배치`, `모델`, `테스트`).
3. **Formatting with acronyms:** `*확률적 경사 하강법*(stochastic gradient descent, SGD)` (half-width comma + space inside `()`); use `SGD` thereafter wherever English uses `SGD`. Remember §2.3.B: any following Korean particle agrees with `법` (`**확률적 경사 하강법**(SGD)은`), never with `SGD`!

## 4. Numbers, Counters (`단위 명사`), Units, and Multipliers

**Decision: Keep Arabic digits, `.` decimal points, and `,` thousands separators (`0.5`, `10,000`, `200,704`) as in the English source; convert spelled-out English `million` / `billion` / `trillion` into Korean `만` / `억` / `조` units.**
Reason: `tools/l10n/protect.py` (`check.thousands: keep`) validates numeric literals against the English source, and Korean horizontal STEM texts use `0.5` and `10,000`.

| Construct | Korean Rule | Example |
| :--- | :--- | :--- |
| Digits vs. native/Sino-Korean words | Match English: keep digits where English uses digits; spell out small counts (`두 개의 은닉층`, `세 가지 방법`) where English spells them out (`two`, `three`). Space bound counters (`단위 명사`) after words or digits (`두 개`, `5 개` or attached `5개` — NIKL permits attaching counters directly to Arabic numerals: standardize on **attached `5개`, `10장`, `3층`, `10에포크`, `256바이트`** with digits, and spaced `두 개`, `세 장` with native Korean numerals!). | `"two hidden layers"` → `두 개의 은닉층` · `"(5 parameters)"` → `(매개변수 5개)` |
| Dimensions & derivative/tensor orders | Write Sino-Korean `1차원`, `2차원`, `3차원`, `1차 도함수`, `2차 수렴`, `4차 텐서` in prose (`1D`/`2D`/`3D` allowed on tight slides/tables); with math variables, write `$d$ 차원`, `$k$ 차 텐서` (1 space after `$` per §2.3.A). | `"2D cross-correlation"` → `2차원 교차 상관` · `"$k$th-order tensor"` → `$k$ 차 텐서` |
| Verbal `million` / `billion` / `trillion` | Convert to `만` / `억` / `조` attached to digits (`1 million` = `100만`, `10 million` = `1,000만`, `1 billion` = `10억`, `70 billion` = `700억`, `1 trillion` = `1조`). Because the digit string changes (`1.5 billion` → `15억`), **record the block hash in `=== NOTES ===`**. | `"1.5 billion tokens"` → `15억 개의 토큰` · `"7B model"` → `7B 모델` (keep compact `7B`/`70B` model-size tags unchanged!) |
| Percentages & percentage points | Half-width `%` attached to digits (`92.3%`); `"percentage points"` → `%p` (on slides/tables) or `퍼센트포인트` (in prose). | `"0.9 percentage points"` → `0.9퍼센트포인트` |
| Physical & computing units | Keep SI/IEC unit symbols with 1 preceding space (`24 GiB`, `5 ms`, `300 GB/s`, `312 TFLOPS`, `2.1 nat/byte`); translate English time words (`3시간`, `10초`, `5일`). | `"24 GiB of HBM"` → `24 GiB의 HBM` |
| Ranges & multipliers | Wave dash `~` for numeric ranges (`40~55`, `87%~90%`). `"N× larger / faster"` → `N배 더 크다 / 빠르다` (`약 2배 빠릅니다`). **Never write `N배 줄어든다 / 작아진다`** for reductions: `"4× smaller"` → `1/4로 줄어듭니다` (`"2× smaller"` → `절반으로 줄어듭니다`). | `"cuts standard error in half"` → `표준 오차를 절반으로 줄입니다` |

**Standard Korean Counters (`수량 표현`):**
- `개`: `매개변수`, `표본`, `토큰`, `채널`, `커널`, `은닉 유닛`, `어텐션 헤드`, `전문가(expert)`, `원소`, `클래스`, `GPU` (`GPU 8개` or `8개의 GPU`).
- `장`: `이미지` (`10,000장의 이미지`), `슬라이드`.
- `에포크` (*epochs*: `10에포크 동안 훈련`), `스텝` (*steps*: `1,000스텝`), `회` / `번` (*iterations, runs*: `10회 반복`, `200번의 독립 실행`), `비트` (`16비트 부동소수점`), `배` (`4배`), `개 항` (algebraic *terms* → **`항`**, e.g. `교차항`, `페널티항` — never `용어`!).

## 5. Proper Names and Two-Tier Eponymous Mathematical Terms

1. **People's names in running narrative & citations:** Keep Latin script as in English (`Kaiming He`, `Yann LeCun`, `Vaswani`, `Gauss`, `Bayes`) with no Korean honorifics (`교수`, `박사`), matching `:citet:` output (`He 외 (2016)`).
2. **Tier 1 — Classical mathematical/physical household eponyms (established KMS/NIKL Hangul inside named concepts, joined by unspaced en dash `–` when paired):**
   `가우스` (`가우스 분포`, `가우스 과정`, `가우스 소거법`), `베이즈` / `베이지안` (`베이즈 정리`, `나이브 베이즈`, `베이지안 추론`, `베이지안 최적화`), `마르코프` (`마르코프 연쇄`, `마르코프 결정 과정`, `은닉 마르코프 모델`, `마르코프 부등식`), `라그랑주` (`라그랑주 함수`, `라그랑주 승수`), `뉴턴` (`뉴턴법`, `준뉴턴법`, `뉴턴 스텝`), `테일러` (`테일러 급수`, `테일러 전개`), `베르누이` (`베르누이 분포`), `푸아송` (`푸아송 분포`), `오일러` (`오일러 방법`, `오일러–마루야마 기법`), `푸리에` (`푸리에 변환`), `라플라스` (`라플라스 분포`, `라플라스 스무딩`), `유클리드` (`유클리드 거리`, `유클리드 노름`), `섀넌` (`섀넌 엔트로피`), `볼츠만` (`볼츠만 분포`), `랑주뱅` (`랑주뱅 동역학`), `야코비` (`야코비 행렬`, `야코비–벡터 곱`), `헤세` (`헤세 행렬`), `립시츠` (`립시츠 연속`, `립시츠 상수`), `벨만` (`벨만 방정식`, `벨만 최적 방정식`), `몬테카를로` (`몬테카를로 방법`, `해밀토니안 몬테카를로`), `피셔` (`피셔 정보 행렬`, `피셔 발산`), `코시–슈바르츠 부등식`, `크라메르–라오 하한`, `체비쇼프 부등식`, `포커–플랑크 방정식`, `룽게–쿠타 솔버`, `이토` (`이토 확률미분방정식`, `이토 보조정리`), `그람 행렬` (`Gram 행렬`), `지프의 법칙` (*Zipf's law*), `프로베니우스 노름` (`Frobenius 노름`), `아다마르 곱` (`Hadamard 곱`), `젠센 부등식` (`Jensen 부등식`), `촐레스키 분해` (`Cholesky 분해`), `퇴플리츠 행렬` (`Toeplitz 행렬`).
3. **Tier 2 — Modern ML/DL eponyms, multi-author theorems, and specialized statistical tests (keep Latin + 1 space before Korean head noun):**
   `Xavier 초기화`, `He 초기화` (`Kaiming 초기화`), `Bahdanau 어텐션`, `Luong 어텐션`, `Nadaraya–Watson 커널 회귀`, `Huber 손실`, `Nesterov 모멘텀`, `Tikhonov 정칙화`, `Newton–Schulz 반복`, `Tweedie 공식`, `Stein 불일치` (`커널 Stein 불일치`), `Wasserstein 거리` (`$p$-Wasserstein 거리`), `Rademacher 복잡도`, `VC 차원`, `Krylov 부분공간`, `Hoeffding 부등식`, `Bernstein 부등식`, `McDiarmid 부등식`, `Pinsker 부등식`, `Ville 부등식`, `Eckart–Young–Mirsky 정리`, `Gershgorin 원판 정리`, `Marchenko–Pastur 법칙`, `Benamou–Brenier 정리`, `Donsker–Varadhan 표현`, `Barber–Agakov 하한`, `KKT 조건` (`Karush–Kuhn–Tucker 조건`), `Slater 조건`, `Armijo 조건`, `Polyak 평균`, `Chinchilla 스케일링 법칙`, `Bradley–Terry 모델`, `Benjamini–Hochberg 절차`, `Bonferroni 보정`, `Student t 분포`.
4. **Pedagogical D2L toy datasets:** Translate descriptive D2L dataset names cleanly: `타임머신 데이터셋` (*The Time Machine*), `바나나 검출 데이터셋` (*Banana Detection*), `핫도그 인식 데이터셋` (*Hot Dog Recognition*). Keep benchmark names in Latin (`Fashion-MNIST`, `ImageNet`, `CIFAR-10`, `SNLI`, `CoLA`).

## 6. Block Kinds, Slide Density (`<= 720 px`), Captions, Exercises, and Callouts

Every deck compiles to Reveal.js HTML, editable PowerPoint (`pptx-scripts.patch`), and XeLaTeX Beamer PDFs under a strict `scrollHeight <= 720 px` overflow gate.

| Block `kind` | Korean Formatting & Density Budget | Example |
| :--- | :--- | :--- |
| `heading` | Concise noun phrase (`명사구`) or `-하기`; no trailing `.`, no parenthetical English glosses (`✗ 3.12 가중치 감쇠 (weight decay)` → `✓ 가중치 감쇠`). Keep `{.unnumbered}`. | `"Implementation from Scratch"` → `처음부터 구현하기` · `"Concise Implementation"` → `간결한 구현` |
| `slide_title` & `kicker` | **≤ 18–20 Hangul syllables** (counting 2 ASCII chars ≈ 1 syllable); noun phrase, no `.`. Render `"A vs. B"` as `A 대 B` (or `A와 B 비교`), `"&"` as `및` / `와/과`, `"<Title> (cont.)"` as `<제목> (계속)`, `"Summary & Key Takeaways"` as `요약 및 핵심 정리`, `"Summary: X"` as `요약: X`, `"Concept Check"` as `개념 확인`. Copy cover kickers `[Dive into Deep Learning · §N.M]{.kicker}` verbatim. | `title="The 2D Cross-Correlation Operation"` → `title="2차원 교차 상관 연산"` · `title="Backpropagation (cont.)"` → `title="역전파 (계속)"` |
| `slide_text` | Compact noun endings (fragments) or `한다체` (`-한다`/`-된다`, full sentences); **≤ 26–30 Hangul-equiv. chars/line** on single-column slides and **≤ 14–16 Hangul-equiv. chars/line** inside `::: {.cols}` two-column slides. Colon goes **outside** `**...**` (`- **핵심 아이디어**: …`). | `"- **Local connectivity:** Each unit reads only a small $k\times k$ window."` → `- **지역 연결성**: 각 유닛은 작은 $k \times k$ 윈도만 참조한다.` |
| `caption` | Translate 100% of caption text; keep `(a)`, `(b)` markers; never prepend `그림 X.Y:` (Quarto adds it automatically). | `"Two-dimensional cross-correlation."` → `2차원 교차 상관 연산` |
| `exercise` | Formal `하십시오체` (`-하십시오`, `-해 보십시오`, `-입니까?`). Keep `[code]`, `[extended]`, `●` / `●●`, and `:exlabel:` untouched; place `.` outside bold lead-ins (`1. [code] **커널 설계**. …`). Render `"Hint:"` as `힌트:` and `"Adapted from…"` as `…에서 발췌·수정`. | `"1. Prove that the softmax function is invariant to constant shifts."` → `1. 소프트맥스 함수가 상수 이동에 불변임을 증명하십시오.` |
| `tab_note` | `합니다체`; describe **only** that tab's framework without cross-framework comparisons; keep API identifiers in inline code. | ``PyTorch에서는 이 메서드를 `permute`라 부릅니다.`` |
| `note` / `div_title` | `합니다체`. Fixed callout labels: `**Note:**` → `**참고**:`, `**Warning:**` → `**경고**:`, `**Tip:**` → `**팁**:` (keep distinct from exercise `힌트:` and LLM `프롬프트`!), `**Important:**` → `**중요**:`, `**Caution:**` → `**주의**:`, `**Answers:**` → `**정답**:`. | `팁: 프레임워크 API 탐색하기` |
| `table_row` | Compact noun phrases (**2–7 Hangul syllables** in headers); preserve pipe (`|`) count exactly. | `훈련 시간` · `메모리 사용량 (GiB)` · `정확도 (%)` |

## 7. Known Pitfalls, Sense Disambiguations, Frontier LLM/Systems/Diffusion Terms, and `ko.d2l.ai` Errata

### 7.1 Polysemous English Terms (Mandatory Sense-by-Sense Korean Mappings)

| English Surface | Sense → Mandatory Korean | `✗` Forbidden Collision / Mistranslation |
| :--- | :--- | :--- |
| **accuracy / precision / recall** | Classification accuracy → **`정확도`**; positive predictive value → **`정밀도`**; sensitivity/TPR → **`재현율`**; floating-point numeric precision → **`정밀도`** (`단정밀도`, `반정밀도`, `혼합 정밀도`, `저정밀도`) — gloss `(precision)` vs `(accuracy)` clearly when metrics appear | Translating `accuracy` as `정밀도` or `정확성` |
| **activation** | Layer output tensor → **`활성화값`** (`활성화` in short compounds); nonlinear function → **`활성화 함수`**; MoE `active parameters` → **`활성 매개변수`** (`활성 파라미터`) | `활성홧값` (wrong 사이시옷); confusing `활성화값` with MoE `활성 매개변수` |
| **attention pooling vs. attention sink** | Ch. 10 Nadaraya–Watson / QKV aggregation → **`어텐션 풀링`**; Ch. 11 KV-cache initial-token sink → **`어텐션 싱크`** | Translating *attention sink* as `어텐션 풀링` or literal `어텐션 개수대` |
| **bias** | Layer additive parameter $b$ → **`편향`**; statistical estimator $\mathbb{E}[\hat\theta]-\theta$ → **`편향`** (`불편 추정량` *unbiased estimator*, `편향–분산 트레이드오프`); architectural assumption → **`귀납적 편향`**; social/dataset bias → **`편향`** / **`사회적 편향`** | Calling layer $b$ `오프셋` ([ko.d2l.ai §3.2.4](https://ko.d2l.ai/chapter_deep-learning-basics/linear-regression-scratch.html) drift — reserve `오프셋` for bounding-box/memory offsets!) |
| **bound (`*-bound` systems vs. math)** | Roofline bottlenecks (Ch. 13 / Ch. 22): `compute-bound` → **`연산 병목`** (`연산 제한`), `memory-bandwidth-bound` → **`메모리 대역폭 병목`** (`메모리 병목`), `overhead-bound` → **`오버헤드 병목`**; probability/optimization inequality → **`상한`** (*upper bound*) / **`하한`** (*lower bound*), **`합사건 상한`** (*union bound*, alt `유니언 바운드`) | `계산 바운드` / `메모리 바인딩`; AWS-MT `합계 상한` or `연합 경계` for *union bound* |
| **checkpointing** | Saving model weights → **`체크포인트`** (`체크포인트 저장`); backward-pass activation recomputation (Ch. 13.4) → **`활성화 체크포인팅`** (`그레이디언트 체크포인팅` / `활성화 재계산`) | Calling activation recomputation `모델 체크포인트` |
| **critic vs. discriminator** | Actor–Critic RL value network (Ch. 15) → **`크리틱`** (`액터–크리틱`); WGAN / IPM real-valued network (Ch. 16) → **`크리틱`** (`비평기`); GAN binary real/fake classifier → **`판별자`** (`판별기` in `alternatives`) | Calling WGAN's unconstrained critic `판별자` |
| **dense** | `dense layer` → **`밀집층`** (`완전 연결 층`); `dense matrix / retrieval / block` → **`밀집 행렬`** / **`밀집 검색`** / **`밀집 블록`** (`DenseNet` = `밀집 연결 신경망`) | `조밀층` |
| **downsample vs. subsample** | Spatial/temporal resolution reduction (CNN/ViT) → **`다운샘플링`**; frequent-word / statistical random subsampling (word2vec / Ch. 36) → **`서브샘플링`** (`부분 표집`) | Collapsing both into `다운샘플링` |
| **edge vs. border vs. boundary** | Image intensity discontinuity (CV) → **`에지`** (`에지 검출`, `에지 맵`; `엣지` in alts); graph edge → **`간선`**; outer image border → **`경계`** / **`테두리`**; classification surface → **`결정 경계`** | `모서리` (= corner!) for image edges; `간선` for CV edges |
| **entry / element / component / term / unit** | Tensor/matrix entry or set element → **`원소`** (`요소` in **`원소별`** *elementwise*, alt `요소별`); vector/PCA component → **`성분`** (`주성분 분석`); algebraic sum/loss term → **`항`** (`교차항`, `정칙화항`); neural unit → **`유닛`** (`은닉 유닛`) | `항목` for matrix entry; **`용어` for algebraic *term***! |
| **error** | Training/generalization/approximation discrepancy → **`오차`** (`훈련 오차`, `일반화 오차`, `평균 제곱 오차`); statistical *standard error* → **`표준 오차`** (contrasted with *standard deviation* **`표준 편차`**); classification error rate → **`오류율`** (or `오차율`); Type I / II error → **`제1종 오류`** / **`제2종 오류`**; software exception → **`오류`** / **`에러`** | Confusing `표준 오차` (*SE*) with `표준 편차` (*SD*) |
| **example / sample / instance** | Dataset item → **`표본`** or **`샘플`** (`훈련 샘플` / `훈련 표본`; `미니배치 표본`); `"for example"` → `예를 들어`; worked pedagogical example → **`예제`**; random draw from distribution → **`샘플링`** (`표집` in Ch. 36 stats) | Calling labels `태그(tag)` ([ko.d2l.ai §3.2](https://ko.d2l.ai/chapter_deep-learning-basics/linear-regression-scratch.html) drift — always **`레이블`**!) |
| **goodput vs. throughput** | Raw tokens/examples per second → **`처리량`** (*throughput*); fault-free / SLO-compliant effective throughput (Ch. 23.10, Ch. 30, Ch. 39.7) → **`유효 처리량`** (gloss `*유효 처리량*(goodput)`, alt `굿풋`) | Bare `처리량` for *goodput* |
| **hidden vs. latent** | Neural layer / RNN state → **`은닉`** (`은닉층`, `은닉 상태`, `은닉 표현`); probabilistic unobserved variable/space (EM, VAE, LDM, MLA) → **`잠재`** (`잠재 변수`, `잠재 공간`, `잠재 확산 모델`, `멀티헤드 잠재 어텐션`) | Mixing `은닉층` (*hidden layer*) with `은닉 상태` (*hidden state*) in RNNs |
| **inference** | Running a trained model & statistical/Bayesian/NLI inference → **`추론`** (`모델 추론`, `추론 지연 시간`, `통계적 추론`, `베이지안 추론`, `변분 추론`, `자연어 추론`) | `예측 모드` where D2L 2e specifically discusses LLM *inference* (`추론`) |
| **kernel** | Convolution → **`합성곱 커널`** (`커널 크기`); kernel methods / GP → **`커널 함수`**, **`커널 행렬`**, **`커널 트릭`**; Markov transition → **`전이 커널`**; GPU / CUDA / OS execution function → **`커널`** (`CUDA 커널`, `커널 실행` *kernel launch*, `커널 융합` *kernel fusion*); linear-map null space → **`핵`** (`영공간` *null space*) | `커널 함수 실행` for GPU *kernel launch*; `핵` for convolution kernel |
| **loss / cost / objective / risk** | Keep distinct: **`손실`** (`손실 함수`), **`비용`** (`비용 함수`, `추론 비용`), **`목적 함수`**, **`위험`** (`경험적 위험`, `구조적 위험`) | Merging `위험` (*risk*) and `손실` (*loss*) in Ch. 4/36 |
| **memory** | Host CPU / GPU device memory → **`메모리`** (`시스템 메모리`, `GPU 메모리`, `고대역폭 메모리(HBM)`, **`메모리 사용량`** for *memory footprint*); LSTM cell → **`메모리 셀`** (`장단기 메모리`) | Bare `메모리` for *memory footprint* (`메모리 사용량` / `메모리 점유량`) |
| **ridge point (Roofline)** | Roofline knee $I^* = P/\beta$ (Ch. 13.1) → **`리지 포인트`** (gloss `(ridge point)`, alt `전환점`) | `능선 점` |
| **score / score function** | Stein/Hyvärinen density gradient $\nabla_{\mathbf{x}}\log p(\mathbf{x})$ (Ch. 17, Ch. 37–38) → **`스코어 함수`** (`디노이징 스코어 매칭`); Fisher likelihood gradient $\nabla_\theta \log p_\theta$ (Ch. 14.7, Ch. 36.6) → **`스코어 함수`** (disambiguate at Ch. 36/37 as `우도 스코어 함수 $\nabla_\theta \log p_\theta$` vs `밀도 스코어 함수 $\nabla_{\mathbf{x}}\log p(\mathbf{x})$`); attention compatibility $a(\mathbf{q},\mathbf{k})$ → **`어텐션 스코어 함수`**; evaluation metric → **`점수`** (`BLEU 점수`, `F1 점수`) | Calling Stein density score `점수 함수` |
| **sharding vs. slicing vs. partition** | Distributed state sharding (ZeRO/FSDP, Ch. 13.7, Ch. 23) → **`샤딩`** (`완전 샤딩 데이터 병렬화`); tensor indexing `X[1:3]` → **`슬라이싱`**; statistical `partition function` $Z(\theta)$ → **`분배 함수`** | `분할 함수` for *partition function* (physics/ML standard is `분배 함수`!) |
| **smooth vs. smoothing** | Differentiability / Lipschitz gradient (`$L$-smooth`, Ch. 35) → **`매끄러움`** (`$L$-매끄러움`, `매끄러운 함수`); statistical regularization (`label smoothing`, `Laplace smoothing`) → **`스무딩`** (`레이블 스무딩`, `라플라스 스무딩`; `평활화` in alts) | `평활` for `$L$-smooth` |
| **stationary** | Stochastic process time-invariance (Ch. 8, Ch. 38) → **`정상`** (`정상 과정`, `정상 분포`); gradient zero point → **`정류점`** (*stationary point*) | `정지된` (= stopped/motionless!) for *stationary process* |
| **step size vs. stride vs. learning rate** | Optimization step length → **`스텝 크기`**; convolution/pooling interval → **`스트라이드`**; gradient multiplier $\eta$ → **`학습률`** (never `학습 속도`!) | `보폭` in code-facing CNN chapters (`보폭` in alts only); `학습 속도` from `ko.d2l.ai` §3.1 |
| **translation** | Spatial image shift (Ch. 6) → **`평행이동`** (`평행이동 불변성`, `평행이동 등변성`); natural language (Ch. 9/10) → **`번역`** (`기계 번역`) | **`번역 불변성`** (`d2l-ko` AWS-MT disaster!) |
| **value** | RL state/action value → **`가치`** (`상태 가치 함수`, `행동 가치 함수`); attention $\mathbf{V}$ or numerical quantity → **`값`** (`쿼리, 키, 값`) | `가치` for attention $\mathbf{V}$ |

### 7.2 Modern 2024–2026 LLM, Systems, RL, and Diffusion Standards (Ch. 9–38)

| Domain | Canonical English → Korean Mapping |
| :--- | :--- |
| **Transformers & Context (Ch. 10–12, 18–21, 31)** | `Rotary Position Embedding (RoPE)` → `회전 위치 임베딩(RoPE)` · `ALiBi` → `선형 편향 어텐션(ALiBi)` · `FlashAttention` → `FlashAttention` (`플래시 어텐션`) · `blockwise online softmax` → `블록 단위 온라인 소프트맥스` · `sliding-window attention` → `슬라이딩 윈도 어텐션` · `linear attention` → `선형 어텐션` · `Pre-Norm / Post-Norm` → `사전 정규화(Pre-Norm) / 사후 정규화(Post-Norm)` · `RMSNorm` → `평균 제곱근 층 정규화(RMSNorm)` (thereafter `RMSNorm`) · `QK-Norm` → `쿼리-키 정규화(QK-Norm)` · `KV cache` → `KV 캐시` · `GQA / MQA` → `그룹 쿼리 어텐션(GQA) / 멀티 쿼리 어텐션(MQA)` · `Multi-Head Latent Attention (MLA)` → `멀티헤드 잠재 어텐션(MLA)` · `attention sink` → `어텐션 싱크` · `Mixture of Experts (MoE)` → `전문가 혼합(MoE)` (`라우터`, `활성 매개변수`, `부하 분산 손실`) · `selective state space model` → `선택적 상태 공간 모델(Mamba)` · `parallel associative scan` → `병렬 결합 스캔` · `residual stream` → `잔차 스트림` · `induction head` → `귀납 헤드` |
| **Systems, Hardware & Serving (Ch. 13, 22–23, 28–30)** | `Roofline model` → `Roofline 모델` (`루프라인 모델`) · `arithmetic intensity` → `산술 강도` (`연산 강도`) · `ridge point` → `리지 포인트` · `compute- / memory-bandwidth- / overhead-bound` → `연산 병목 / 메모리 대역폭 병목 / 오버헤드 병목` · `kernel fusion` → `커널 융합` (`연산자 융합`) · `CUDA graph` → `CUDA 그래프` · `mixed-precision training` → `혼합 정밀도 훈련` · `activation checkpointing` → `활성화 체크포인팅` · `Ring All-Reduce / Reduce-Scatter / All-Gather / All-to-All` → `링 올리듀스(Ring All-Reduce) / 리듀스-스캐터(Reduce-Scatter) / 올개더(All-Gather) / 올투올(All-to-All)` · `ZeRO / FSDP` → `무중복 옵티마이저(ZeRO) / 완전 샤딩 데이터 병렬화(FSDP)` · `tensor / pipeline / sequence / context / expert parallelism` → `텐서 / 파이프라인 / 시퀀스 / 컨텍스트 / 전문가 병렬화` · `prefill & decode` → `프리필과 디코드` (`청크 프리필` *chunked prefill*, `프리필–디코드 분리` *PD disaggregation*) · `continuous batching` → `연속 배칭` · `speculative decoding` → `추측 디코딩` (`드래프트 모델`, `타깃 모델`) · `TTFT / TPOT` → `첫 토큰 지연 시간(TTFT) / 출력 토큰당 소요 시간(TPOT)` · `goodput` → `유효 처리량(goodput)` · `PTQ / QAT` → `학습 후 양자화(PTQ) / 양자화 인식 훈련(QAT)` |
| **Alignment, Reasoning, Agents & RL (Ch. 14–15, 24–27)** | `LoRA / QLoRA` → `저랭크 적응(LoRA) / 양자화 저랭크 적응(QLoRA)` · `instruction tuning` → `지시 미세 조정` (`명령어 튜닝`) · `RLHF` → `인간 피드백 기반 강화 학습(RLHF)` · `Direct Preference Optimization (DPO)` → `직접 선호 최적화(DPO)` · `PPO / TRPO` → `근접 정책 최적화(PPO) / 신뢰 영역 정책 최적화(TRPO)` · `Group Relative Policy Optimization (GRPO)` → `그룹 상대 정책 최적화(GRPO)` · `RL with verifiable rewards (RLVR)` → `검증 가능한 보상 기반 강화 학습(RLVR)` · `reward hacking` → `보상 해킹` · `process / outcome reward model` → `과정 보상 모델(PRM) / 결과 보상 모델(ORM)` · `chain-of-thought (CoT)` → `사고의 사슬(CoT)` · `in-context learning (ICL)` → `문맥 내 학습(ICL)` · `tool / function calling` → `도구 호출 / 함수 호출` · `RAG` → `검색 증강 생성(RAG)` · `GAE` → `일반화 어드밴티지 추정(GAE)` · `SAC` → `소프트 액터-크리틱(SAC)` · `Conservative Q-Learning (CQL)` → `보수적 Q-러닝(CQL)` |
| **Diffusion, Flow & Math for DL (Ch. 16–17, 33–38)** | `denoising score matching (DSM)` → `디노이징 스코어 매칭` · `Tweedie's formula` → `Tweedie 공식` · `VP / VE Gaussian path & log-SNR` → `분산 보존(VP) / 분산 폭발(VE) 가우스 경로와 로그 신호 대 잡음비(log-SNR)` · `conditional flow matching (CFM)` → `조건부 플로 매칭` · `probability-flow ODE & reverse-time SDE` → `확률 흐름 상미분방정식(PF-ODE)과 역시간 확률미분방정식` · `DDPM / DDIM` → `디노이징 확산 확률 모델(DDPM) / 디노이징 확산 암묵적 모델(DDIM)` · `classifier-free guidance (CFG)` → `분류기 없는 가이던스(CFG)` · `latent diffusion model & Diffusion Transformer` → `잠재 확산 모델(LDM)과 확산 트랜스포머(DiT)` · `rectified flow & reflow` → `정류 흐름(Rectified Flow)과 리플로(Reflow)` · `consistency model & MeanFlow` → `일관성 모델과 MeanFlow` · `discrete masked diffusion` → `이산 마스크 확산` · `JVP / VJP` → `야코비–벡터 곱(JVP) / 벡터–야코비 곱(VJP)` · `double descent & benign overfitting` → `이중 하강과 양성 과적합` · `IPM & MMD` → `적분 확률 거리(IPM)와 최대 평균 불일치(MMD)` |

### 7.3 Twenty-Two Verifiable Bugs in `ko.d2l.ai` and `d2l-ai/d2l-ko` Never to Copy Forward

1. [ko.d2l.ai §1.1–1.3 (`deep-learning-intro.html`)](https://ko.d2l.ai/chapter_introduction/deep-learning-intro.html): `구글의 조수(assistant)` / `상점 보조자` / `국제 학습 표현 회의(ICLR)` → keep **`Google 어시스턴트`**, **`매장 점원`**, **`ICLR`**.
2. [ko.d2l.ai §2.4 (`d2l-ko.pdf` p. 69)](https://ko.d2l.ai/d2l-ko.pdf): `푸로베니우스 놈(norm)와` → **`프로베니우스 노름과`** (orthography + 받침 particle).
3. [ko.d2l.ai §2.5 (`autograd.html`)](https://ko.d2l.ai/chapter_crashcourse/autograd.html): truncated `배치 정규(normalization)` → **`배치 정규화`**.
4. [ko.d2l.ai §2.6 (`probability.html`)](https://ko.d2l.ai/chapter_crashcourse/probability.html): `교차 확률(joint probability)` and `표준화` for *normalize* → **`결합 확률`** and **`정규화`**.
5. [ko.d2l.ai §2.8 (`sampling.html`)](https://ko.d2l.ai/chapter_crashcourse/sampling.html): `표준 분포(normal distribution)`, `기대값`, `포아송`, `디리치(Dirichlet)` → **`정규 분포`**, **`기댓값`**, **`푸아송`**, **`디리클레(Dirichlet)`**.
6. [ko.d2l.ai §3.1 (`d2l-ko.pdf` p. 112)](https://ko.d2l.ai/d2l-ko.pdf): `학습 속도(learning rate)` → **`학습률`**.
7. [ko.d2l.ai §3.2 (`linear-regression-scratch.html`)](https://ko.d2l.ai/chapter_deep-learning-basics/linear-regression-scratch.html): `태그(tag)` for *label*, `오프셋` mixed with `편향`, `손실(loss)를`, `옵티마이져` → **`레이블`**, **`편향`**, **`손실(loss)을`**, **`옵티마이저`**.
8. [ko.d2l.ai §3.4 (`softmax-regression.html`)](https://ko.d2l.ai/chapter_deep-learning-basics/softmax-regression.html): `선형 회귀(linear regression)과는`, `앤트로피` → **`선형 회귀(linear regression)와는`**, **`엔트로피`**.
9. [ko.d2l.ai §3.8 (`mlp.html`)](https://ko.d2l.ai/chapter_deep-learning-basics/mlp.html): `보편적인 approximator`, `은닉층(hidden layer)를` → **`보편 근사기`**, **`은닉층(hidden layer)을`**.
10. [ko.d2l.ai §3.11 (`underfit-overfit.html`)](https://ko.d2l.ai/chapter_deep-learning-basics/underfit-overfit.html): heading *Overfitting* mistranslated as `부족한 학습 (오버피팅)` → **`과적합`** (*underfitting* = **`과소적합`**).
11. [ko.d2l.ai §3.12 (`weight-decay.html`)](https://ko.d2l.ai/chapter_deep-learning-basics/weight-decay.html): `정규화(regularization)` and `패널티` → **`정칙화`** and **`페널티`**.
12. [ko.d2l.ai §3.13 (`dropout.html`)](https://ko.d2l.ai/chapter_deep-learning-basics/dropout.html): `가우시안 프리어(Gaussian prior)` and 26× repeated `드롭아웃(dropout)` → **`가우스 사전 분포`**, gloss once per page.
13. [ko.d2l.ai §3.14.4 (`backprop.html`)](https://ko.d2l.ai/chapter_deep-learning-basics/backprop.html) & [§4.1 (`model-construction.html`)](https://ko.d2l.ai/chapter_deep-learning-computation/model-construction.html): `역전파(forward propagation)` semantic inversion and `경사 강하법` → **`순전파`** and **`경사 하강법`**.
14. [ko.d2l.ai §3.15 (`numerical-stability-and-init.html`)](https://ko.d2l.ai/chapter_deep-learning-basics/numerical-stability-and-init.html): mixing `그래디언트 소실` / `그래디언트 소멸` and `고유값` → **`그레이디언트 소실`** and **`고윳값`**.
15. [ko.d2l.ai §4.1 (`model-construction.html`)](https://ko.d2l.ai/chapter_deep-learning-computation/model-construction.html): mixing `블럭` and `블록` → always **`블록`**.
16. [`d2l-ai/d2l-ko` `master`](https://github.com/d2l-ai/d2l-ko) AWS-MT: `관절 확률` / `접합 분포` → **`결합 확률`** / **`결합 분포`**.
17. [`d2l-ai/d2l-ko` `master`](https://github.com/d2l-ai/d2l-ko) AWS-MT: `번역 불변성` → **`평행이동 불변성`**.
18. [`d2l-ai/d2l-ko` `master`](https://github.com/d2l-ai/d2l-ko) AWS-MT: `음수 샘플링` → **`네거티브 샘플링`**.
19. [`d2l-ai/d2l-ko` `master`](https://github.com/d2l-ai/d2l-ko) AWS-MT: `욕심 많은 검색` → **`탐욕적 탐색`**.
20. [`d2l-ai/d2l-ko` `master`](https://github.com/d2l-ai/d2l-ko) AWS-MT: `지수 붕괴` & `잔여 블록` → **`지수 감쇠`** & **`잔차 블록`**.
21. [`d2l-ai/d2l-ko` `master`](https://github.com/d2l-ai/d2l-ko) AWS-MT: `스타일 전송` → **`스타일 전이`**.
22. Stanford CS229 Korean cheatsheet external import: `규범` for mathematical *norm* → **`노름`**.

## 8. Canonical Part and Chapter Titles (2nd Edition, Ch. 1–42)

Use these exact titles whenever parts or chapters are named across headings, prose, slides, and tables:

- **앞부분 (*Front matter*):** `서문` (*Preface*) · `설치` (*Installation*) · `표기법` (*Notation*) · `소개` (*Introduction*).
- **기초편 (*Basics*, Ch. 1–8):** `1 예비 지식` · `2 선형 회귀` · `3 선형 분류` · `4 다층 퍼셉트론` · `5 딥러닝 계산` · `6 합성곱 신경망` · `7 현대적 합성곱 신경망` · `8 순환 신경망과 시퀀스 모델`.
- **심화편 (*Advanced*, Ch. 9–17):** `9 최적화 알고리즘` · `10 어텐션 메커니즘` · `11 트랜스포머` · `12 상태 공간 모델` · `13 계산 성능` · `14 강화 학습` · `15 심층 강화 학습` · `16 생성적 적대 신경망` · `17 확산 모델`.
- **언어 모델 (*Language Models*, Ch. 18–31):** `18 사전 학습된 언어 모델 활용` · `19 인코더, 임베딩 및 검색` · `20 언어 모델 데이터` · `21 사전 학습` · `22 훈련 및 추론 하드웨어` · `23 다중 노드 병렬화` · `24 미세 조정` · `25 선호 최적화와 강화 학습` · `26 증류와 추론(Reasoning)` · `27 에이전트와 도구 호출` · `28 모델 압축` · `29 효율적 추론` · `30 서빙 시스템` · `31 최신 아키텍처`.
- **이미지 모델 (*Image Models*, Ch. 32):** `32 컴퓨터 비전`.
- **딥러닝을 위한 수학 (*Mathematics for Deep Learning*, Ch. 33–38):** `33 선형대수` · `34 미적분과 자동 미분` · `35 최적화 이론` · `36 확률과 통계적 학습` · `37 정보 이론과 발산` · `38 동역학: 미분방정식과 생성 흐름`.
- **딥러닝을 위한 도구 (*Tools for Deep Learning*, Ch. 39):** `39 딥러닝을 위한 도구`.
- **보관소 (*Attic*, Ch. 40–42):** `40 가우스 과정` · `41 하이퍼파라미터 최적화` · `42 추천 시스템`.

## 9. Editorial Rulings Resolving Draft Questions (`2026-12-01`)

All open questions from the 2026-11-26 draft (`ko/style.md` §11) and `glossary/review/ko.md` are resolved as follows:
1. **Body register:** `합니다체`; exercises: formal `하십시오체` (`-하십시오`/`-해 보십시오`/`-입니까?`); slides: noun-phrase endings (fragments) and `한다체` (full sentences).
2. **Cross-reference format & particles:** `xref.ch: "{n}장"`, `xref.sec: "{n}절"`, `그림`, `표`, `식`, `연습 문제`; **only single-form invariable particles** (`에서`, `에`, `의`, `부터`, `까지`, `보다`, `처럼`, `도`, `만`, `및`) may follow `:numref:`, `:eqref:`, `:exref:`.
3. **Emphasis styling:** `fonts.emphasis: "bold"` across HTML, PDF, and Beamer; keep punctuation, parentheses, and particles outside `*...*` / `**...**`.
4. **`gradient` vs `slope`:** `그레이디언트` ($\nabla f$) vs `기울기` (1D slope) vs `경사 하강법` / `정책 경사` (`그래디언트` and `기울기` retained in `ko.jsonl` `alternatives`).
5. **`parameter` / `hyperparameter`:** `매개변수` (alt `파라미터`, `모수`) / `하이퍼파라미터` (alt `초매개변수`).
6. **`regularization` / `normalization` / `standardization`:** `정칙화` (alt `규제`) / `정규화` / `표준화`.
7. **`likelihood`:** `가능도` (alt `우도`), distinguishing `추정량` (*estimator*) from `추정` (*estimation*).
8. **`training` / `learning` / LLM stages:** `훈련` (training split/loop/error) vs `학습` (learning paradigms) vs `사전 학습` / `미세 조정` / `사후 학습` (LLM lifecycle).
9. **`feature` / `feature map`:** `특성` / `특성 맵` (alt `특징`, `특징 맵`), with `특성 사상` for RKHS $\phi(\mathbf{x})$.
10. **`concatenate` vs `connection`:** `이어붙이기` (alt `연접`, `결합`) vs topological `연결`.
11. **`projection` & `preconditioning`:** `사영` (subspace/convex) vs `투영` (neural Q/K/V/output layers); `선조건화` / `선조건자` (never `전처리`).
12. **RL & Info Theory:** `수익` (*return*), `탐험`/`활용` (*exploration/exploitation*), `활성 정책`/`비활성 정책` (*on-/off-policy*) vs `오프라인 강화 학습`, `자기 정보량` (*surprisal*), `혼란도` (*perplexity*).

## 10. Verified Build & Localization Settings (`languages.yml` & `ko/strings.yml`)

1. **`languages.yml` (`ko` entry):** Uses standard `CheckOptions` (`code: ko`, `locale: ko`, `name: 한국어`, `bucket: d2l-ko`, `hosts: [ko.d2l.ai]`, `dir: ltr`, `menu: true`, `forum: english`, `check.cjk_adjacent: letters`, `check.thousands: keep`).
2. **`ko/strings.yml` (`D2L_LOCALE_FILE`):**
   - **Fonts:** `fonts.html.sans: "'Source Sans 3', 'Noto Sans KR', 'Pretendard', 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif"`, `fonts.html.google: ["Noto Sans KR:wght@400;500;700"]`, `fonts.pdf.cjk: "Noto Serif CJK KR"`, `fonts.pdf.cjk_sans: "Noto Sans CJK KR"`, `fonts.pdf.cjk_mono: "Noto Sans Mono CJK KR"`, `fonts.emphasis: "bold"`, `pdf.lang: null`.
   - **Cross-reference templates (`tools/l10n/xref.py` & Quarto):** `xref.sec: "{n}절"`, `xref.ch: "{n}장"`, `quarto.crossref-fig-prefix: "그림"`, `quarto.crossref-tbl-prefix: "표"`, `quarto.crossref-eq-prefix: "식"`, `book.exercises_heading: "연습 문제"`, `book.discussions_link: "토론"`.
   - **Scope placeholders (`tools/l10n/scope.py`):** `l10n.english_marker: "(영문판)"`, `l10n.chapter_not_translated: "이 장은 아직 번역되지 않았습니다. 영문 원문을 참고해 주십시오:"`, `l10n.part_not_translated: "이 부는 아직 번역되지 않았습니다. 각 장의 영문 원문을 참고해 주십시오:"`.
