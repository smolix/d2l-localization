# Dive into Deep Learning (2nd Edition) — Korean Master Glossary (`ko`)

Source-traceable English → Korean (`ko`) terminology reference for translating [Dive into Deep Learning](https://d2l.ai/) (`smolix/d2l-neu`) in `d2l-localization`. Combines:
- **All 25 previously `unresolved` core concepts** resolved (`0` unresolved remaining in `glossary/terms/ko.jsonl`);
- **Provenance cleanup** unlocking and overriding machine-translation errors from [`d2l-ai/d2l-ko` `master`](https://github.com/d2l-ai/d2l-ko) (`translator = aws`), unedited Stratum-2 draft errors on [ko.d2l.ai](https://ko.d2l.ai/), and CS229 cheatsheet mistranslations (`규범` for *norm*);
- **Authoritative Korean standards** from [대한수학회 수학용어사전 (KMS)](https://www.kms.or.kr/mathdict/list.html), [한국통계학회 통계학용어 (KOSHIS)](https://www.koshis.or.kr/space/glossary.php?page=357), [국립국어원 한글 맞춤법·외래어 표기법 (NIKL)](https://korean.go.kr/kornorms/regltn/regltnView.do), [Hugging Face Transformers Korean Glossary](https://huggingface.co/docs/transformers/ko/glossary), [PyTorch Korea Translation Guide](https://github.com/PyTorchKorea/tutorials-kr/blob/master/TRANSLATION_GUIDE.md), and [TTA 정보통신용어사전](https://terms.tta.or.kr/main.do);
- **98 second-edition frontier concepts** across *Advanced* (Ch. 9–17: Muon, KV Cache, MoE, Mamba/DeltaNet, Roofline/ZeRO/FSDP, RL/Deep RL/GRPO, GANs, Diffusion/Flow Matching/DiT), *Language Models* (Ch. 18–31: Prefill/Decode, Continuous Batching, Speculative Decoding, LoRA/QLoRA, DPO, RLVR), and *Mathematics for Deep Learning* (Ch. 33–38).

## 1. High-Risk Sense Collisions & `ko.d2l.ai` / `d2l-ko` Disambiguation Matrix

| English Surface | Disambiguated Sense | Preferred (`ko`) | Accepted Alternatives | Forbidden / Collision Trap | Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `gradient` vs. `slope` | Multivariate $\nabla f$ vs. 1D line slope vs. GD | `그레이디언트` / `기울기` / `경사 하강법` | `그래디언트`, `기울기` (in alts), `변화도` | Never `기울기에 대한 기울기` in Ch. 1–2 | [NIKL Norms](https://korean.go.kr/kornorms/regltn/regltnView.do?regltn_code=0003) |
| `parameter` / `hyperparameter` | Model weight / statistical $\theta$ / Python call arg | `매개변수` / `하이퍼파라미터` (call arg: `인자`) | `파라미터`, `모수` / `초매개변수` | Never `파라메터` / `파라매터` | [KMS Math Dict](https://www.kms.or.kr/mathdict/list.html) |
| `regularization` / `normalization` / `standardization` | Penalty / layer or density scaling / $(x-\mu)/\sigma$ | `정칙화` / `정규화` / `표준화` | `규제` (for regularization) | Never `정규화` for *regularization* ([ko.d2l.ai §3.12 bug](https://ko.d2l.ai/chapter_deep-learning-basics/weight-decay.html)) | [d2l-ko TERMINOLOGY.md](https://github.com/d2l-ai/d2l-ko/blob/master/TERMINOLOGY.md) |
| `likelihood` | Statistical likelihood $L(\theta)$ | `가능도` (`최대 가능도 추정량` vs `추정`) | `우도` | Keep estimator (`추정량`) distinct from estimation (`추정`) | [KMS Math Dict](https://www.kms.or.kr/mathdict/list.html) |
| `concatenate` vs. `connection` vs. `joint` | `torch.cat` / network topology / $P(X,Y)$ | `이어붙이기` / `연결` / `결합` | `연접`, `결합` (for concat) | Never `교차 확률` ([ko.d2l.ai §2.6](https://ko.d2l.ai/chapter_crashcourse/probability.html)) or AWS-MT `관절 확률` | [PyTorch KR Guide](https://github.com/PyTorchKorea/tutorials-kr/blob/master/TRANSLATION_GUIDE.md) |
| `norm` | Vector/matrix norm $\|\cdot\|$ | `노름` (`프로베니우스 노름`) | `놈` | Never CS229 cheatsheet `규범` or `푸로베니우스 놈` | [KMS Math Dict](https://www.kms.or.kr/mathdict/list.html?key=ename&keyword=norm) |
| `normal` vs. `standard normal` | $\mathcal{N}(\mu,\sigma^2)$ vs. $\mathcal{N}(0,1)$ | `정규 분포` vs. `표준 정규 분포` | `가우스 분포` | Never `표준 분포` for general normal ([ko.d2l.ai §2.8](https://ko.d2l.ai/chapter_crashcourse/sampling.html)) | [KMS Math Dict](https://www.kms.or.kr/mathdict/list.html) |
| `projection` | Orthogonal subspace vs. Q/K/V/O neural layer | `사영` vs. `투영` | Cross-listed | Keep convex `직교 사영` distinct from attention `선형 투영` | [KMS Math Dict](https://www.kms.or.kr/mathdict/list.html), [HF KR](https://huggingface.co/docs/transformers/ko/glossary) |
| `preconditioning` vs. `preprocessing` | Curvature rescaling vs. data cleaning | `선조건화` / `선조건자` vs. `데이터 전처리` | `전조건화`, `예조건화` | Never `전처리` or AWS-MT `학습` for *preconditioning* | [KMS Math Dict](https://www.kms.or.kr/mathdict/list.html) |
| `translation invariance` | Spatial shift invariance in CNNs | `평행이동 불변성` | `이동 불변성` | Never AWS-MT `번역 불변성` | [KMS Math Dict](https://www.kms.or.kr/mathdict/list.html) |
| `attention pooling` vs. `attention sink` | Ch. 10 value aggregation vs. Ch. 11 KV sink | `어텐션 풀링` vs. `어텐션 싱크` | — | Never collapse *attention sink* into `어텐션 풀링` | [d2l.ai §11.3](https://d2l.ai/chapter_transformers/kv-cache.html) |
| `on-policy` / `off-policy` vs. `offline RL` | Behavior=target policy vs. static dataset RL | `활성 정책` / `비활성 정책` vs. `오프라인 강화 학습` | `온폴리시` / `오프폴리시`, `동일/이종 정책` | Never `오프라인 정책` for *off-policy* | [d2l.ai §15.7](https://d2l.ai/chapter_deep-reinforcement-learning/offline-rl.html) |
| `bootstrap` vs. `bootstrapping` | Ch. 36.5 resampling vs. Ch. 14.3 TD update | `부트스트랩` vs. `부트스트래핑` | `부트스트랩 재표집` | Keep statistical resampling distinct from RL TD updates | [d2l.ai §14.3](https://d2l.ai/chapter_reinforcement-learning/td.html) |
| `compute- / bandwidth- / overhead-bound` | Ch. 13.1 Roofline regimes | `연산 병목` / `메모리 대역폭 병목` / `오버헤드 병목` | `연산 제한`, `메모리 병목` | Never `계산 바운드` / `메모리 바인딩` | [d2l.ai §13.1](https://d2l.ai/chapter_computational-performance/performance-model.html) |

## 2. Resolution of All 25 Previously `unresolved` Concepts in `ko.jsonl`

| Concept ID | English | Preferred (`ko`) | Accepted Alternatives | `check` | Status | Source |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| `input` | input | **입력** | 입력값, 인풋 | `false` | `verified_d2l` | [Source](https://ko.d2l.ai/chapter_deep-learning-basics/linear-regression-scratch.html) |
| `output` | output | **출력** | 출력값, 아웃풋, 결과 | `false` | `verified_d2l` | [Source](https://ko.d2l.ai/chapter_deep-learning-basics/linear-regression-scratch.html) |
| `parameter` | parameter | **매개변수** | 파라미터, 모수 | `true` | `verified_external` | [Source](https://www.kms.or.kr/mathdict/list.html) |
| `window` | window | **윈도** | 윈도우 | `false` | `verified_external` | [Source](https://www.korean.go.kr/front/onlineQna/onlineQnaView.do?mn_id=216&qna_seq=337278&pageIndex=1) |
| `patch` | patch | **패치** | 이미지 패치, 조각 | `false` | `verified_external` | [Source](https://huggingface.co/docs/transformers/ko/glossary) |
| `edge` | edge | **에지** | 엣지, 경계선, 간선 | `false` | `verified_external` | [Source](https://terms.tta.or.kr/main.do) |
| `stack` | stack | **스택** | 쌓기, 적층 | `false` | `verified_d2l` | [Source](https://ko.d2l.ai/chapter_deep-learning-computation/model-construction.html) |
| `framework` | framework | **프레임워크** | — | `true` | `verified_d2l` | [Source](https://ko.d2l.ai/chapter_how-to-use/how-to-use.html) |
| `program-code` | program code | **프로그램 코드** | 코드, 소스 코드 | `false` | `verified_d2l` | [Source](https://ko.d2l.ai/chapter_how-to-use/how-to-use.html) |
| `dense-layer` | dense layer | **밀집층** | 완전 연결 층, 완전연결층, 밀집 계층, 밀집 레이어 | `true` | `verified_d2l` | [Source](https://github.com/d2l-ai/d2l-ko/blob/master/TERMINOLOGY.md) |
| `vertical` | vertical | **수직** | 세로 | `false` | `verified_external` | [Source](https://www.kms.or.kr/mathdict/list.html) |
| `jupyter-notebook` | Jupyter Notebook | **주피터 노트북** | Jupyter Notebook, Jupyter 노트북 | `true` | `verified_d2l` | [Source](https://ko.d2l.ai/chapter_how-to-use/how-to-use.html) |
| `image` | image | **이미지** | 영상, 사진 | `false` | `verified_d2l` | [Source](https://ko.d2l.ai/chapter_deep-learning-basics/softmax-regression.html) |
| `locality` | locality | **지역성** | 국소성 | `true` | `verified_external` | [Source](https://terms.tta.or.kr/main.do) |
| `element` | element | **원소** | 요소, 성분 | `false` | `verified_external` | [Source](https://www.kms.or.kr/mathdict/list.html) |
| `edge-map` | edge map | **에지 맵** | 엣지 맵, 경계선 맵 | `true` | `verified_external` | [Source](https://ko.d2l.ai/) |
| `flatten` | flatten | **평탄화** | 플래튼, 일렬화, 펼치기 | `true` | `verified_external` | [Source](https://github.com/PyTorchKorea/tutorials-kr/blob/master/TRANSLATION_GUIDE.md) |
| `banded-matrix` | banded matrix | **띠행렬** | 띠 행렬, 밴드 행렬, 대역 행렬 | `true` | `verified_external` | [Source](https://www.kms.or.kr/mathdict/list.html) |
| `built-in` | built-in | **내장** | 내장형, 기본 제공 | `false` | `verified_d2l` | [Source](https://ko.d2l.ai/chapter_deep-learning-computation/model-construction.html) |
| `deep-learning` | deep learning | **딥러닝** | 딥 러닝, 심층 학습 | `true` | `verified_d2l` | [Source](https://ko.d2l.ai/) |
| `machine-learning` | machine learning | **머신러닝** | 기계 학습, 기계학습, 머신 러닝 | `true` | `verified_d2l` | [Source](https://ko.d2l.ai/chapter_crashcourse/introduction.html) |
| `array` | array | **배열** | 어레이 | `false` | `verified_d2l` | [Source](https://ko.d2l.ai/chapter_crashcourse/index.html) |
| `optimizer` | optimizer | **옵티마이저** | 최적화기, 최적화 알고리즘 | `true` | `verified_external` | [Source](https://huggingface.co/docs/transformers/ko/glossary) |
| `post-training` | post-training | **사후 학습** | 사후 훈련, 포스트 트레이닝, 학습 후 | `true` | `verified_external` | [Source](https://ko.d2l.ai/) |
| `standard-normal-distribution` | standard normal distribution | **표준 정규 분포** | 표준정규분포, 표준 가우스 분포 | `true` | `verified_external` | [Source](https://www.kms.or.kr/mathdict/list.html) |

## 3. Curated Core & Second-Edition Frontier Terminology (`ko`)

| Concept ID | Preferred (`ko`) | Accepted Alternatives | Status | Notes & Provenance |
| :--- | :--- | :--- | :--- | :--- |
| `1x1-convolutional-layer` | **1×1 합성곱 층** | 1x1 합성곱 층, 1×1 합성곱층 | `proposed` | Pointwise 1×1 convolutional layer 1×1 합성곱 층. |
| `accuracy` | **정확도** | 분류 정확도 | `verified_d2l` | Classification accuracy 정확도 (never 정밀도 or 정확성). ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/softmax-regression.html)) |
| `activation` | **활성화값** | 활성화, 활성값 | `verified_external` | Post-activation output 활성화값 (no 사이시옷). ([Source](https://ko.d2l.ai/)) |
| `activation-checkpointing` | **활성화 체크포인팅** | 그레이디언트 체크포인팅, 활성화 재계산 | `verified_external` | Ch. 13.4 activation recomputation during backward pass. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `activation-function` | **활성화 함수** | 활성화함수, 활성 함수 | `verified_d2l` | Activation function 활성화 함수. ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/mlp.html)) |
| `adadelta` | **Adadelta** | — | `invariant` | Keep optimizer name Adadelta in Latin script. ([Source](https://ko.d2l.ai/)) |
| `adagrad` | **AdaGrad** | — | `invariant` | Keep optimizer name AdaGrad in Latin script (overrides 아다그라드). ([Source](https://ko.d2l.ai/)) |
| `adam` | **Adam** | — | `invariant` | Keep optimizer name Adam in Latin script (overrides 아담). ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/kaggle-house-price.html)) |
| `add-and-norm` | **잔차 연결과 층 정규화** | 더하기와 정규화, Add & Norm | `proposed` | Transformer Add & Norm block 잔차 연결과 층 정규화. |
| `additive-attention` | **가산 어텐션** | 덧셈 어텐션 | `proposed` | Additive (Bahdanau) attention 가산 어텐션. |
| `affine-transformation` | **아핀 변환** | 아핀변환 | `verified_external` | Affine transformation 아핀 변환. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `agent` | **에이전트** | 행위자 | `verified_d2l` | RL / LLM agent 에이전트. ([Source](https://ko.d2l.ai/chapter_crashcourse/introduction.html)) |
| `allreduce` | **올리듀스** | All-Reduce, allreduce, 전역 축약 | `proposed` | Collective all-reduce 올리듀스 (All-Reduce). |
| `amazon-machine-image` | **Amazon 머신 이미지(AMI)** | AMI, 스팟 인스턴스 | `proposed` | AWS EC2 Amazon Machine Image (AMI). |
| `analytical-solution` | **해석적 해** | 닫힌 형식 해, 해석해 | `verified_external` | Closed-form analytical solution 해석적 해. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `anchor-box` | **앵커 박스** | — | `proposed` | Anchor box 앵커 박스. |
| `arithmetic-intensity` | **산술 강도** | 연산 강도 | `proposed` | Ch. 13.1 FLOPs per byte transferred 산술 강도. |
| `aspect-ratio` | **종횡비** | 가로세로비 | `verified_external` | Image/box aspect ratio 종횡비. ([Source](https://terms.tta.or.kr/main.do)) |
| `asynchronous-computation` | **비동기 계산** | 비동기 연산 | `verified_external` | Asynchronous computation 비동기 계산. ([Source](https://terms.tta.or.kr/main.do)) |
| `attention` | **어텐션** | 주의 메커니즘 | `verified_external` | Attention mechanism 어텐션 (AWS-MT 주의력 stripped). ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `attention-cues` | **어텐션 단서** | 주의 단서 | `proposed` | Volitional/nonvolitional attention cues 어텐션 단서. |
| `attention-pooling` | **어텐션 풀링** | — | `proposed` | Attention value aggregation 어텐션 풀링. |
| `attention-scoring-function` | **어텐션 스코어 함수** | 어텐션 점수 함수 | `proposed` | Compatibility function a(q, k) 어텐션 스코어 함수. |
| `attention-sink` | **어텐션 싱크** | — | `verified_external` | Initial-token KV attention sink 어텐션 싱크 (never 어텐션 풀링). ([Source](https://ko.d2l.ai/)) |
| `attention-weight` | **어텐션 가중치** | — | `verified_external` | Normalized attention weight 어텐션 가중치. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `attention-with-linear-biases` | **선형 편향 어텐션** | ALiBi | `proposed` | Ch. 10.4 Attention with Linear Biases (ALiBi). |
| `automatic-differentiation` | **자동 미분** | 자동미분 | `verified_d2l` | Automatic differentiation 자동 미분. ([Source](https://ko.d2l.ai/chapter_crashcourse/autograd.html)) |
| `automatic-parallelism` | **자동 병렬화** | — | `proposed` | Automatic multi-device parallelism 자동 병렬화. |
| `autoregressive-model` | **자기회귀 모델** | 자기 회귀 모델 | `verified_external` | Autoregressive model 자기회귀 모델. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `average-pooling` | **평균 풀링** | 에버리지 풀링 | `verified_external` | Average pooling 평균 풀링. ([Source](https://terms.tta.or.kr/main.do)) |
| `backpropagation` | **역전파** | 오차 역전파, 역방향 전파 | `verified_d2l` | Backpropagation 역전파. ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/backprop.html)) |
| `backpropagation-through-time` | **시간을 통한 역전파** | BPTT | `verified_external` | Backpropagation through time 시간을 통한 역전파 (overrides broken 시간 extraction). ([Source](https://ko.d2l.ai/)) |
| `backward-pass` | **역전파** | 역방향 패스, 역방향 전달 | `verified_d2l` | Backward pass 역전파. ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/backprop.html)) |
| `bahdanau-attention` | **Bahdanau 어텐션** | 바다나우 어텐션, Bahdanau어텐션 | `proposed` | Bahdanau additive attention Bahdanau 어텐션. |
| `batch-matrix-multiplication` | **배치 행렬 곱셈** | 배치 행렬곱 | `proposed` | Batched matmul 배치 행렬 곱셈. |
| `batch-normalization` | **배치 정규화** | 배치정규화 | `verified_external` | Batch normalization 배치 정규화. ([Source](https://terms.tta.or.kr/main.do)) |
| `batch-size` | **배치 크기** | 배치 사이즈 | `verified_d2l` | Batch size 배치 크기. ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/linear-regression-scratch.html)) |
| `bayes-theorem` | **베이즈 정리** | 베이즈의 정리 | `verified_external` | Bayes' theorem 베이즈 정리 (fixes ko.d2l.ai 베이즈 이론). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `beam-search` | **빔 탐색** | 빔 서치 | `verified_external` | Beam search 빔 탐색. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `beam-size` | **빔 크기** | 빔 폭 | `proposed` | Beam width k 빔 크기. |
| `behavior-cloning-dagger` | **행동 복제와 데이터셋 집계 알고리즘(DAgger)** | 행동 클로닝과 DAgger | `proposed` | Ch. 14.5 imitation learning BC and DAgger. |
| `bellman-expectation-optimality-equations` | **벨만 기댓값 방정식과 벨만 최적 방정식** | 벨만 방정식 | `proposed` | Ch. 14.2 Bellman expectation and optimality equations. |
| `benchmarking` | **벤치마킹** | 성능 측정 | `verified_external` | Performance benchmarking 벤치마킹. ([Source](https://terms.tta.or.kr/main.do)) |
| `bert` | **BERT** | — | `invariant` | Keep proper model acronym BERT in Latin script. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `bias` | **편향** | 바이어스 | `verified_d2l` | Additive bias parameter or estimator bias 편향 (오프셋 stripped to offset). ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/linear-regression-scratch.html)) |
| `bias-correction` | **편향 보정** | — | `proposed` | Adam moment bias correction 편향 보정. |
| `bias-variance-tradeoff` | **편향–분산 트레이드오프** | 편향-분산 트레이드오프, 편향-분산 상충 관계 | `verified_external` | Bias–variance tradeoff 편향–분산 트레이드오프. ([Source](https://ko.d2l.ai/)) |
| `bidirectional-recurrent-neural-network` | **양방향 순환 신경망** | BiRNN | `proposed` | Bidirectional RNN 양방향 순환 신경망. |
| `bigram` | **바이그램** | 2-그램 | `proposed` | Bigram 바이그램. |
| `bilinear-interpolation` | **양선형 보간** | 쌍선형 보간 | `verified_external` | Bilinear interpolation 양선형 보간. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `binary-classification` | **이진 분류** | 이항 분류 | `verified_d2l` | Binary classification 이진 분류. ([Source](https://ko.d2l.ai/chapter_crashcourse/introduction.html)) |
| `binary-cross-entropy-loss` | **이진 교차 엔트로피 손실** | 이진 크로스 엔트로피 손실, BCE 손실 | `verified_external` | Binary cross-entropy loss 이진 교차 엔트로피 손실. ([Source](https://github.com/PyTorchKorea/tutorials-kr/blob/master/TRANSLATION_GUIDE.md)) |
| `bleu` | **BLEU** | — | `invariant` | Keep metric acronym BLEU (strip explanatory glosses). ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `block` | **블록** | — | `verified_d2l` | Neural network module 블록 (never 블럭). ([Source](https://ko.d2l.ai/chapter_deep-learning-computation/model-construction.html)) |
| `blockwise-online-softmax` | **블록 단위 온라인 소프트맥스** | — | `proposed` | Ch. 10.5 tiled online softmax rescaling. |
| `bootstrap` | **부트스트랩** | 부트스트랩법, 부트스트랩 재표집 | `verified_external` | Statistical resampling bootstrap 부트스트랩. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `bootstrap-permutation-test-benjamini-hochberg-fdr` | **부트스트랩, 순열 검정 및 Benjamini–Hochberg 거짓 발견율(FDR) 제어** | 부트스트랩, 치환 검정 및 FDR 제어 | `proposed` | Ch. 36.5 resampling inference and multiple testing. |
| `bootstrapping` | **부트스트래핑** | — | `verified_external` | RL TD target self-updating 부트스트래핑. ([Source](https://ko.d2l.ai/)) |
| `bos-token` | **시퀀스 시작 토큰** | 시작 토큰, <bos> 토큰 | `proposed` | Beginning-of-sequence token 시퀀스 시작 토큰. |
| `bounding-box` | **경계 상자** | 바운딩 박스 | `verified_external` | Bounding box 경계 상자 (바운딩 박스 in alternatives). ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `broadcasting` | **브로드캐스팅** | 브로드캐스트 | `verified_external` | Array broadcasting 브로드캐스팅 (fixes ko.d2l.ai 브로드케스트). ([Source](https://github.com/PyTorchKorea/tutorials-kr/blob/master/TRANSLATION_GUIDE.md)) |
| `byte-pair-encoding` | **바이트 쌍 인코딩** | BPE | `verified_external` | Byte-pair encoding 바이트 쌍 인코딩 (BPE). ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `candidate-hidden-state` | **후보 은닉 상태** | — | `proposed` | GRU candidate hidden state 후보 은닉 상태. |
| `candidate-memory-cell` | **후보 메모리 셀** | — | `proposed` | LSTM candidate cell 후보 메모리 셀. |
| `center-word-and-context-word` | **중심 단어와 문맥 단어** | 중심어와 주변어 | `proposed` | word2vec center word and context word 중심 단어와 문맥 단어. |
| `chain-rule` | **연쇄 법칙** | 체인 룰, 연쇄법칙 | `verified_external` | Calculus chain rule 연쇄 법칙. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `channel` | **채널** | — | `verified_d2l` | Feature channel 채널. ([Source](https://ko.d2l.ai/)) |
| `character-level-language-model` | **문자 단위 언어 모델** | 음절 단위 언어 모델 | `proposed` | Character-level language model 문자 단위 언어 모델. |
| `chinchilla-compute-optimal-scaling-law` | **Chinchilla 연산 최적 스케일링 법칙** | 친칠라 스케일링 법칙, 연산 최적 스케일링 법칙 | `proposed` | Ch. 11.6 compute-optimal token/parameter allocation. |
| `classifier-free-guidance` | **분류기 없는 가이던스** | 비분류기 가이던스, CFG | `verified_external` | Ch. 17.4 Classifier-Free Guidance (CFG). ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `clustering` | **군집화** | 클러스터링 | `verified_external` | Clustering 군집화 (클러스터링 in alternatives). ([Source](https://terms.tta.or.kr/main.do)) |
| `co-adaptation` | **공적응** | 상호 적응 | `proposed` | Feature co-adaptation 공적응. |
| `computational-graph` | **계산 그래프** | 연산 그래프 | `verified_external` | Computational graph 계산 그래프 (연산 그래프 in alternatives). ([Source](https://github.com/PyTorchKorea/tutorials-kr/blob/master/TRANSLATION_GUIDE.md)) |
| `compute-bound` | **연산 병목** | 연산 제한 | `proposed` | Compute-bound regime 연산 병목. |
| `compute-bound-bandwidth-bound-overhead-bound` | **연산 병목, 메모리 대역폭 병목 및 오버헤드 병목** | 연산 제한, 대역폭 제한, 오버헤드 제한 | `proposed` | Ch. 13.1 three Roofline execution regimes. |
| `concatenate` | **이어붙이기** | 이어붙이다, 연접, 결합, 연결 | `verified_external` | Tensor concatenation 이어붙이기 (distinct from topological 연결 connection and 결합 분포 joint distribution). ([Source](https://github.com/PyTorchKorea/tutorials-kr/blob/master/TRANSLATION_GUIDE.md)) |
| `concatenation` | **이어붙이기** | 연접, 결합, 연결 | `verified_external` | Tensor concatenation 이어붙이기. ([Source](https://github.com/PyTorchKorea/tutorials-kr/blob/master/TRANSLATION_GUIDE.md)) |
| `condition-number` | **조건수** | — | `verified_external` | Matrix condition number 조건수. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `conditional-flow-matching-v-prediction` | **조건부 플로 매칭과 속도 예측** | 조건부 플로우 매칭 및 v-예측, CFM | `proposed` | Ch. 17.2 Conditional Flow Matching and velocity prediction. |
| `conditional-probability` | **조건부 확률** | 조건부확률 | `verified_external` | Conditional probability 조건부 확률. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `confidence` | **신뢰도** | 확신도 | `verified_external` | Prediction confidence score 신뢰도. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `consistency-model-meanflow-flow-map-distillation` | **일관성 모델, MeanFlow 및 플로 맵 증류** | 컨시스턴시 모델, MeanFlow, 플로 맵 증류 | `proposed` | Ch. 17.8 few-step flow-map distillation. |
| `constrained-optimization` | **제약 조건부 최적화** | 제약 최적화 | `verified_external` | Constrained optimization 제약 조건부 최적화. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `context-variable` | **문맥 변수** | 컨텍스트 변수 | `proposed` | Encoder summary context variable 문맥 변수. |
| `continuous-bag-of-words` | **연속 단어 가방** | CBOW | `proposed` | Continuous bag-of-words 연속 단어 가방 (CBOW). |
| `continuous-batching-chunked-prefill` | **연속 배칭과 청크 프리필** | 지속적 배칭과 분할 프리필 | `proposed` | Ch. 30.2 iteration-level continuous batching and chunked prefill. |
| `convex-function` | **볼록 함수** | 볼록함수 | `verified_external` | Convex function 볼록 함수. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `convex-set` | **볼록 집합** | 볼록집합 | `verified_external` | Convex set 볼록 집합. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `convolution-kernel` | **합성곱 커널** | 컨볼루션 커널, 필터 | `verified_external` | Convolution kernel 합성곱 커널. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `convolution-window` | **합성곱 윈도** | 합성곱 윈도우, 컨볼루션 윈도 | `proposed` | Convolution sliding window 합성곱 윈도. |
| `convolutional-layer` | **합성곱 층** | 합성곱층, 컨볼루션 층 | `verified_external` | Convolutional layer 합성곱 층. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `convolutional-neural-network` | **합성곱 신경망** | 컨볼루션 신경망, CNN | `verified_external` | Convolutional neural network 합성곱 신경망. ([Source](https://terms.tta.or.kr/main.do)) |
| `corpus` | **말뭉치** | 코퍼스 | `verified_external` | Text corpus 말뭉치 (코퍼스 in alternatives). ([Source](https://korean.go.kr/kornorms/regltn/regltnView.do)) |
| `cosine-scheduler` | **코사인 스케줄러** | 코사인 어닐링 스케줄러 | `proposed` | Cosine learning-rate schedule 코사인 스케줄러. |
| `covariate` | **공변량** | 독립 변수 | `verified_external` | Statistical covariate 공변량. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `covariate-shift` | **공변량 이동** | 공변량 변화 | `verified_external` | Covariate shift 공변량 이동 (ko.d2l.ai 공변량 변화 in alternatives). ([Source](https://ko.d2l.ai/)) |
| `credit-assignment` | **신뢰 할당** | 신용 할당, 기여도 할당 | `verified_d2l` | RL credit assignment problem 신뢰 할당. ([Source](https://ko.d2l.ai/chapter_crashcourse/introduction.html)) |
| `critical-batch-size` | **임계 배치 크기** | — | `proposed` | Ch. 9.8 critical batch size b_crit. |
| `cross-correlation` | **교차 상관** | 상호 상관, 교차상관 | `verified_external` | Cross-correlation operation 교차 상관. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `cross-entropy` | **교차 엔트로피** | 크로스 엔트로피 | `verified_external` | Cross-entropy 교차 엔트로피. ([Source](https://terms.tta.or.kr/main.do)) |
| `cross-entropy-loss` | **교차 엔트로피 손실** | 크로스 엔트로피 손실, 교차 엔트로피 손실 함수 | `verified_external` | Cross-entropy loss 교차 엔트로피 손실. ([Source](https://terms.tta.or.kr/main.do)) |
| `cuda-graph` | **CUDA 그래프** | CUDA그래프 | `proposed` | Ch. 13.3 captured CUDA execution graph. |
| `data-parallelism` | **데이터 병렬화** | 데이터 병렬 처리 | `verified_external` | Data parallelism 데이터 병렬화. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `dataset` | **데이터셋** | 데이터 세트, 데이터집합 | `verified_d2l` | Dataset 데이터셋. ([Source](https://ko.d2l.ai/chapter_crashcourse/introduction.html)) |
| `ddpm-ddim` | **디노이징 확산 확률 모델(DDPM)과 디노이징 확산 암묵적 모델(DDIM)** | DDPM 및 DDIM | `proposed` | Ch. 17.5 DDPM and DDIM samplers. |
| `decoder` | **디코더** | 복호화기 | `verified_external` | Decoder 디코더. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `decomposable-attention-model` | **분해 가능 어텐션 모델** | — | `proposed` | Decomposable attention model for NLI 분해 가능 어텐션 모델. |
| `decoupled-weight-decay` | **분리된 가중치 감쇠** | 디커플드 가중치 감쇠 | `proposed` | Ch. 9.5 & 35.5 AdamW decoupled weight decay. |
| `deep-recurrent-neural-network` | **심층 순환 신경망** | — | `proposed` | Stacked multi-layer RNN 심층 순환 신경망. |
| `deferred-initialization` | **유예 초기화** | 초기화 지연, 지연 초기화 | `verified_d2l` | Deferred initialization 유예 초기화 / 지연 초기화. ([Source](https://ko.d2l.ai/chapter_deep-learning-computation/deferred-init.html)) |
| `deltanet-gated-deltanet-hybrid-ssm-attention-architectures` | **DeltaNet, 게이트형 DeltaNet 및 하이브리드 SSM–어텐션 아키텍처** | 델타 규칙, Gated DeltaNet 및 하이브리드 아키텍처 | `proposed` | Ch. 12.7–12.8 Delta rule and hybrid SSM–attention models. |
| `denoising-score-matching-tweedie-s-formula` | **디노이징 스코어 매칭과 Tweedie 공식** | 잡음 제거 스코어 매칭과 트위디 공식 | `proposed` | Ch. 17.1 denoising score matching (DSM) and Tweedie's formula. |
| `dense-block` | **밀집 블록** | — | `proposed` | DenseNet dense block 밀집 블록. |
| `densenet` | **밀집 연결 신경망** | DenseNet | `proposed` | Densely connected convolutional network 밀집 연결 신경망. |
| `detach` | **분리** | 그레이디언트 분리, 디태치 | `verified_d2l` | Detaching from computational graph 분리. ([Source](https://ko.d2l.ai/chapter_crashcourse/autograd.html)) |
| `detach-gradient` | **그레이디언트 분리** | 기울기 분리, 스톱 그레이디언트 | `proposed` | Stop-gradient / detach gradient 그레이디언트 분리. |
| `differentiable` | **미분 가능** | 미분가능 | `verified_external` | Differentiable 미분 가능. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `discrete-masked-diffusion` | **이산 마스크 확산** | 이산 마스킹 확산 | `proposed` | Ch. 17.9 discrete absorbing/masked diffusion. |
| `distribution-shift` | **분포 이동** | 분포 변화 | `verified_external` | Distribution shift 분포 이동. ([Source](https://ko.d2l.ai/)) |
| `dot-product` | **점곱** | 내적, 스칼라곱 | `verified_d2l` | Vector dot product 점곱 (내적 in alternatives). ([Source](https://ko.d2l.ai/chapter_crashcourse/index.html)) |
| `double-descent-benign-overfitting` | **이중 하강과 양성 과적합** | 더블 디센트와 무해한 과적합 | `proposed` | Ch. 36.10 interpolation threshold double descent and benign overfitting. |
| `dropout` | **드롭아웃** | — | `verified_d2l` | Dropout regularization 드롭아웃. ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/dropout.html)) |
| `dynamic-learning-rate` | **동적 학습률** | 학습률 감쇠 | `proposed` | Dynamic learning-rate schedule 동적 학습률. |
| `dynamic-programming` | **동적 계획법** | 다이나믹 프로그래밍 | `verified_external` | Dynamic programming 동적 계획법. ([Source](https://terms.tta.or.kr/main.do)) |
| `eckart-young-mirsky-theorem-pseudospectrum` | **Eckart–Young–Mirsky 정리와 유사 스펙트럼** | 에카르트-영-미르스키 정리와 슈도스펙트럼 | `proposed` | Ch. 33.4–33.5 low-rank SVD optimality and pseudospectrum. |
| `elementwise` | **원소별** | 요소별, 성분별 | `verified_external` | Elementwise operation 원소별 (ko.d2l.ai 요소별 in alternatives). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `elmo-and-gpt` | **ELMo와 생성형 사전 학습(GPT)** | ELMo와 GPT | `proposed` | ELMo and Generative Pre-Training (GPT). |
| `embedding-layer` | **임베딩 층** | 임베딩층, 임베딩 레이어 | `verified_external` | Embedding lookup layer 임베딩 층. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `empirical-risk` | **경험적 위험** | 경험 위험 | `verified_external` | Empirical risk 경험적 위험. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `encoder` | **인코더** | 부호화기 | `verified_external` | Encoder 인코더 (엔코더 deprecated). ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `encoder-decoder-architecture` | **인코더-디코더 아키텍처** | 인코더-디코더 구조 | `verified_external` | Encoder–decoder architecture 인코더-디코더 아키텍처. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `encoder-decoder-attention` | **인코더-디코더 어텐션** | 교차 어텐션, 크로스 어텐션 | `verified_external` | Cross-attention 인코더-디코더 어텐션. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `end-to-end` | **엔드투엔드** | 종단간, 종단 간 | `verified_external` | End-to-end 엔드투엔드 (종단간 in alternatives). ([Source](https://terms.tta.or.kr/main.do)) |
| `entailment-contradiction-neutral` | **함의, 모순, 중립** | — | `proposed` | NLI label triad 함의, 모순, 중립. |
| `entropy` | **엔트로피** | 정보 엔트로피 | `verified_external` | Shannon entropy 엔트로피. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `eos-token` | **시퀀스 종료 토큰** | 종료 토큰, <eos> 토큰 | `proposed` | End-of-sequence token 시퀀스 종료 토큰. |
| `epoch` | **에포크** | 에폭 | `verified_external` | Training pass 에포크 (에폭 in alternatives; AWS-MT 시대 stripped). ([Source](https://korean.go.kr/kornorms/regltn/regltnView.do?regltn_code=0003)) |
| `example` | **표본** | 샘플, 데이터 포인트, 예제 | `verified_d2l` | Individual data instance 표본 / 샘플. ([Source](https://ko.d2l.ai/chapter_crashcourse/introduction.html)) |
| `exhaustive-search` | **완전 탐색** | 전수 탐색 | `proposed` | Exhaustive decoding search 완전 탐색. |
| `expectation-maximization-evidence-lower-bound` | **기댓값 최대화(EM) 알고리즘과 증거 하한(ELBO)** | 기댓값 최대화 알고리즘과 변분 하한 | `verified_external` | Ch. 36.7 EM algorithm and Evidence Lower Bound (ELBO). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `experience-replay-buffer-target-network` | **경험 리플레이 버퍼와 타깃 네트워크** | 경험 재생 버퍼와 목표 신경망 | `proposed` | Ch. 15.4 DQN replay buffer and target network. |
| `exploding-gradient` | **그레이디언트 폭주** | 기울기 폭주, 그래디언트 폭주, 그레이디언트 폭발 | `verified_external` | Exploding gradient 그레이디언트 폭주. ([Source](https://ko.d2l.ai/)) |
| `exploitation` | **활용** | 이용 | `verified_external` | RL exploitation 활용. ([Source](https://ko.d2l.ai/)) |
| `exploration` | **탐험** | — | `verified_external` | RL exploration 탐험 (distinct from tree/beam 탐색 and retrieval 검색). ([Source](https://ko.d2l.ai/)) |
| `exponential-decay` | **지수 감쇠** | 지수적 감쇠 | `verified_external` | Exponential decay 지수 감쇠 (overrides AWS-MT 지수 붕괴). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `exponential-family-log-partition-function` | **지수족과 로그 분배 함수** | 지수 분포족과 로그 분배 함수 | `verified_external` | Ch. 36.4 exponential family and cumulant log-partition function. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `extractive-question-answering` | **추출형 질의응답** | 기계 독해 | `verified_external` | Extractive question answering 추출형 질의응답. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `extrapolation` | **외삽** | 보외법 | `verified_external` | Extrapolation 외삽. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `f-divergence-pinsker-s-inequality` | **$f$-발산과 Pinsker 부등식** | f-발산 및 핀스커 부등식 | `proposed` | Ch. 37.3 f-divergences and Pinsker's inequality. |
| `false-sharing` | **거짓 공유** | 의사 공유 | `verified_external` | CPU cache-line false sharing 거짓 공유. ([Source](https://terms.tta.or.kr/main.do)) |
| `feature` | **특성** | 특징, 피처 | `verified_d2l` | Unified ML/DL feature 특성 (특징/피처 in alternatives; AWS-MT 기능 stripped). ([Source](https://github.com/d2l-ai/d2l-ko/blob/master/TERMINOLOGY.md)) |
| `feature-map` | **특성 맵** | 특징 맵, 피처 맵 | `verified_external` | CNN spatial activation tensor 특성 맵 (특성 사상 reserved for RKHS phi(x)). ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `filter` | **필터** | 여과기 | `verified_external` | Multi-channel convolution filter 필터. ([Source](https://terms.tta.or.kr/main.do)) |
| `fine-tuning` | **미세 조정** | 파인튜닝, 파인 튜닝 | `verified_external` | Fine-tuning 미세 조정 (파인튜닝 in alternatives). ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `first-order-markov-model` | **1차 마르코프 모델** | — | `proposed` | First-order Markov model 1차 마르코프 모델. |
| `fisher-information-matrix-cram-r-rao-lower-bound` | **피셔 정보 행렬과 크라메르–라오 하한** | 피셔 정보 행렬 및 CRLB | `verified_external` | Ch. 36.6 Fisher information matrix and Cramér–Rao lower bound. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `flashattention` | **FlashAttention** | 플래시 어텐션 | `invariant` | Ch. 10.5 IO-aware tiled exact attention FlashAttention. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `focal-loss` | **포컬 손실** | 초점 손실, 스무스 L1 손실 | `proposed` | Focal loss 포컬 손실. |
| `fokker-planck-equation-benamou-brenier-theorem` | **포커–플랑크 방정식과 Benamou–Brenier 정리** | 포커-플랑크 방정식 및 베나무-브레니에 정리 | `proposed` | Ch. 38.5 & 38.7 density evolution PDE and dynamic optimal transport. |
| `forget-gate` | **망각 게이트** | 포겟 게이트 | `proposed` | LSTM forget gate 망각 게이트. |
| `forward-pass` | **순전파** | 순방향 패스, 순방향 전달 | `verified_d2l` | Forward pass 순전파. ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/backprop.html)) |
| `forward-propagation` | **순전파** | 순방향 전파, 순방향 패스 | `verified_d2l` | Forward propagation 순전파. ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/backprop.html)) |
| `fr-chet-inception-distance-kernel-inception-distance` | **Fréchet Inception 거리(FID)와 커널 Inception 거리(KID)** | 프레셰 인셉션 거리와 KID | `proposed` | Ch. 17.4 FID and KID generative metrics. |
| `frobenius-norm` | **프로베니우스 노름** | Frobenius 노름, 프로베니우스 놈 | `verified_external` | Frobenius norm 프로베니우스 노름 (fixes ko.d2l.ai 푸로베니우스 놈). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `frontend-and-backend` | **프런트엔드와 백엔드** | 프론트엔드와 백엔드 | `verified_external` | NIKL standard 프런트엔드와 백엔드. ([Source](https://korean.go.kr/kornorms/regltn/regltnView.do?regltn_code=0003)) |
| `fully-connected-layer` | **완전 연결 층** | 완전연결층, 전결합층, 밀집층 | `verified_d2l` | Fully connected layer 완전 연결 층. ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/mlp.html)) |
| `fully-convolutional-network` | **완전 합성곱 신경망** | FCN | `proposed` | Fully convolutional network 완전 합성곱 신경망. |
| `gated-recurrent-unit` | **게이트형 순환 유닛** | 게이트 순환 유닛, GRU | `proposed` | Gated recurrent unit (GRU) 게이트형 순환 유닛. |
| `gaussian-distribution` | **가우스 분포** | 가우시안 분포, 정규 분포, 정규분포 | `verified_external` | Gaussian distribution 가우스 분포 (가우시안 분포 in alternatives). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `gaussian-kernel` | **가우스 커널** | 가우시안 커널 | `verified_external` | RBF Gaussian kernel 가우스 커널. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `gelu` | **GELU** | 가우스 오차 선형 유닛 | `invariant` | Keep activation acronym GELU in Latin script. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `generalized-advantage-estimation` | **일반화 어드밴티지 추정** | 일반화 이점 추정, GAE | `proposed` | Ch. 15.1 Generalized Advantage Estimation (GAE). |
| `generative-adversarial-network` | **생성적 적대 신경망** | 적대적 생성 신경망, GAN | `verified_external` | Generative adversarial network 생성적 적대 신경망. ([Source](https://terms.tta.or.kr/main.do)) |
| `global-average-pooling` | **전역 평균 풀링** | 글로벌 평균 풀링 | `proposed` | Global average pooling 전역 평균 풀링. |
| `global-interpreter-lock` | **전역 인터프리터 잠금** | GIL | `verified_external` | Python Global Interpreter Lock (GIL). ([Source](https://terms.tta.or.kr/main.do)) |
| `glove` | **GloVe** | — | `invariant` | Keep model name GloVe in Latin script (overrides 글로벌 벡터). ([Source](https://ko.d2l.ai/)) |
| `goodput` | **유효 처리량** | 굿풋 | `proposed` | Ch. 23.10 & 30 fault-free / SLO-compliant effective throughput. |
| `gradient` | **그레이디언트** | 기울기, 그래디언트, 기울기 벡터, 변화도 | `verified_external` | Multivariate derivative vector 그레이디언트 (NIKL standard; 기울기 reserved for 1D slope, both 기울기 and 그래디언트 in alternatives). ([Source](https://ko.d2l.ai/)) |
| `gradient-clipping` | **그레이디언트 클리핑** | 기울기 클리핑, 그래디언트 클리핑 | `verified_external` | Gradient norm clipping 그레이디언트 클리핑. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `gradient-descent` | **경사 하강법** | 경사하강법 | `verified_d2l` | Gradient descent 경사 하강법 (fixes ko.d2l.ai 경사 강하법). ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/linear-regression-scratch.html)) |
| `gradient-noise-scale` | **그레이디언트 잡음 스케일** | 기울기 잡음 스케일 | `proposed` | Ch. 9.8 gradient-noise scale. |
| `gram-matrix` | **그람 행렬** | Gram 행렬 | `verified_external` | Gram matrix 그람 행렬. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `greedy-search` | **탐욕적 탐색** | 그리디 탐색, 탐욕 탐색 | `verified_external` | Greedy decoding search 탐욕적 탐색 (overrides AWS-MT 욕심 많은 검색). ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `ground-truth-bounding-box` | **정답 경계 상자** | 실제 경계 상자, 그라운드 트루스 바운딩 박스 | `proposed` | Ground-truth bounding box 정답 경계 상자. |
| `group-relative-policy-optimization` | **그룹 상대 정책 최적화** | 집단 상대 정책 최적화, GRPO | `proposed` | Ch. 15.8 & Ch. 25 Group Relative Policy Optimization (GRPO). |
| `grouped-query-attention-multi-query-attention` | **그룹 쿼리 어텐션과 멀티 쿼리 어텐션** | 다중 쿼리 어텐션, GQA와 MQA | `verified_external` | Ch. 11.3 GQA and MQA KV-head sharing. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `growth-rate` | **성장률** | — | `proposed` | DenseNet channel growth rate 성장률. |
| `hadamard-product` | **아다마르 곱** | Hadamard 곱, 원소별 곱 | `verified_external` | Elementwise matrix product 아다마르 곱. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `hamiltonian-monte-carlo-langevin-dynamics` | **해밀토니안 몬테카를로(HMC)와 랑주뱅 동역학** | 해밀턴 몬테카를로와 랑주뱅 동역학 | `proposed` | Ch. 36.8 HMC and Langevin MCMC sampling. |
| `hessian-matrix` | **헤세 행렬** | 헤시안 행렬, 헤시안, Hessian 행렬 | `verified_external` | KMS standard 헤세 행렬 (헤시안 in alternatives). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `hidden-layer` | **은닉층** | 은닉 계층, 히든 레이어 | `verified_d2l` | Hidden layer 은닉층. ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/mlp.html)) |
| `hidden-markov-model` | **은닉 마르코프 모델** | 은닉 마르코프 모형, HMM | `verified_external` | Hidden Markov model 은닉 마르코프 모델. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `hidden-representation` | **은닉 표현** | 은닉 표상 | `proposed` | Hidden representation 은닉 표현. |
| `hidden-state` | **은닉 상태** | 히든 스테이트 | `verified_external` | Recurrent/Transformer hidden state 은닉 상태. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `hierarchical-softmax` | **계층적 소프트맥스** | — | `proposed` | Hierarchical softmax 계층적 소프트맥스. |
| `hoeffding-bernstein-mcdiarmid-concentration-inequalities` | **집중 부등식 (Hoeffding, Bernstein, McDiarmid 부등식)** | 집중 부등식 | `proposed` | Ch. 36.9 non-asymptotic concentration inequalities. |
| `hybrid-programming` | **하이브리드 프로그래밍** | 혼합형 프로그래밍 | `proposed` | Hybrid imperative + compiled programming 하이브리드 프로그래밍. |
| `hybridization` | **하이브리드화** | 혼합형 프로그래밍 | `proposed` | Imperative + symbolic hybridization 하이브리드화. |
| `hyperparameter` | **하이퍼파라미터** | 초매개변수, 하이퍼 파라미터 | `verified_d2l` | Hyperparameter 하이퍼파라미터. ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/linear-regression-scratch.html)) |
| `identity-mapping` | **항등 사상** | 항등 매핑 | `verified_external` | Identity mapping 항등 사상. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `identity-matrix` | **단위 행렬** | 단위행렬, 항등 행렬, 항등행렬 | `verified_external` | Identity matrix 단위 행렬. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `iid` | **독립 항등 분포** | 독립 동일 분포, i.i.d. | `verified_external` | Independent and identically distributed 독립 항등 분포. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `image-augmentation` | **이미지 증강** | 데이터 증강, 영상 증강 | `verified_external` | Image augmentation 이미지 증강. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `imperative-programming` | **명령형 프로그래밍** | — | `verified_external` | Imperative programming 명령형 프로그래밍. ([Source](https://terms.tta.or.kr/main.do)) |
| `in-place-operation` | **인플레이스 연산** | 제자리 연산 | `verified_external` | In-place tensor mutation 인플레이스 연산. ([Source](https://github.com/PyTorchKorea/tutorials-kr/blob/master/TRANSLATION_GUIDE.md)) |
| `inception-block` | **Inception 블록** | 인셉션 블록, Inception블록 | `proposed` | GoogLeNet Inception block Inception 블록. |
| `indicator-function` | **지시 함수** | 지시함수, 특성 함수 | `verified_external` | Indicator function 지시 함수. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `induction-head` | **귀납 헤드** | 인덕션 헤드 | `proposed` | Ch. 10.7 in-context pattern-copying induction head. |
| `inductive-bias` | **귀납적 편향** | 귀납 편향 | `verified_external` | Inductive bias 귀납적 편향. ([Source](https://terms.tta.or.kr/main.do)) |
| `inference` | **추론** | 인퍼런스 | `verified_external` | Model or statistical inference 추론. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `input-channel` | **입력 채널** | — | `proposed` | Input channel 입력 채널. |
| `input-gate` | **입력 게이트** | — | `proposed` | LSTM input gate 입력 게이트. |
| `instance-segmentation` | **인스턴스 분할** | 개체 분할 | `proposed` | Instance segmentation 인스턴스 분할. |
| `integral-probability-metric-maximum-mean-discrepancy` | **적분 확률 거리(IPM)와 최대 평균 불일치(MMD)** | 적분 확률 측도와 MMD | `proposed` | Ch. 37.4 IPM and kernel MMD. |
| `internal-covariate-shift` | **내부 공변량 이동** | 내부 공변량 변화 | `proposed` | Internal covariate shift 내부 공변량 이동. |
| `interpolation` | **보간** | 내삽, 보간법 | `verified_external` | Interpolation 보간. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `intersection-over-union` | **교집합 대 합집합 비율** | IoU, 자카드 지수 | `proposed` | Intersection over Union (IoU). |
| `it-sde-it-s-lemma-ornstein-uhlenbeck-process-euler-maruyama` | **이토 확률미분방정식, 이토 보조정리, Ornstein–Uhlenbeck 과정 및 오일러–마루야마 기법** | 이토 SDE, 이토 공식, OU 과정 및 오일러-마루야마 방법 | `proposed` | Ch. 38.4 stochastic calculus and Euler–Maruyama discretization. |
| `jacobian-matrix` | **야코비 행렬** | 자코비안 행렬, 자코비안, Jacobian 행렬 | `verified_external` | KMS standard 야코비 행렬 (자코비안 in alternatives). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `jacobian-vector-product-vector-jacobian-product` | **야코비–벡터 곱(JVP)과 벡터–야코비 곱(VJP)** | 자코비안-벡터 곱과 벡터-자코비안 곱 | `proposed` | Ch. 34.5 forward-mode JVP and reverse-mode VJP. |
| `jensens-inequality` | **젠센 부등식** | Jensen 부등식, 옌센 부등식 | `verified_external` | Jensen's inequality 젠센 부등식. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `joint-distribution` | **결합 분포** | 결합분포 | `verified_external` | Joint distribution 결합 분포 (overrides AWS-MT 접합 분포). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `joint-probability` | **결합 확률** | 결합확률 | `verified_external` | Joint probability 결합 확률 (overrides AWS-MT 관절 확률 and ko.d2l.ai 교차 확률). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `k-step-ahead-prediction` | **k스텝 선행 예측** | k-스텝 예측 | `proposed` | k-step-ahead prediction k스텝 선행 예측. |
| `karush-kuhn-tucker-conditions-slater-s-condition` | **KKT 조건과 Slater 조건** | 카루시-쿤-터커 조건과 슬레이터 조건 | `verified_external` | Ch. 35.6 constrained optimality KKT and Slater's condition. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `kernel-fusion-hbm-on-chip-sram` | **커널 융합, 고대역폭 메모리(HBM) 및 온칩 SRAM** | 연산자 융합, HBM 및 온칩 SRAM | `proposed` | Ch. 13.3 operator/kernel fusion across HBM and SRAM. |
| `kernel-launch` | **커널 실행** | 커널 런치, CUDA 커널 실행 | `verified_external` | GPU CUDA kernel dispatch 커널 실행. ([Source](https://ko.d2l.ai/)) |
| `key` | **키** | — | `verified_external` | Attention key vector 키. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `key-value-store` | **키-값 저장소** | KVStore | `verified_external` | Key-value store 키-값 저장소. ([Source](https://terms.tta.or.kr/main.do)) |
| `kl-divergence` | **KL 발산** | 쿨백-라이블러 발산, KL 다이버전스 | `verified_external` | Kullback–Leibler divergence KL 발산. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `kl-regularized-rl-reward-hacking` | **KL 정칙화 강화 학습과 보상 해킹** | KL 규제 강화 학습과 보상 해킹 | `proposed` | Ch. 15.3 KL-penalized RL alignment and reward hacking. |
| `kv-cache` | **KV 캐시** | KV캐시, 키-값 캐시 | `verified_external` | Autoregressive Transformer key-value cache KV 캐시. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `l-smoothness-l-0-l-1-relaxed-smoothness` | **$L$-매끄러움과 $(L_0, L_1)$-완화된 매끄러움** | L-매끄러움 및 완화된 매끄러움 | `proposed` | Ch. 35.1 Lipschitz gradient smoothness and relaxed smoothness. |
| `label` | **레이블** | 라벨, 정답 레이블 | `verified_d2l` | Supervised target 레이블 (never 태그). ([Source](https://github.com/d2l-ai/d2l-ko/blob/master/TERMINOLOGY.md)) |
| `lagrange-multiplier` | **라그랑주 승수** | 라그랑주 승수법 | `verified_external` | KMS standard 라그랑주 승수. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `lagrangian` | **라그랑주 함수** | 라그랑지안 | `verified_external` | KMS standard 라그랑주 함수. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `language-model` | **언어 모델** | 언어모델 | `verified_external` | Language model 언어 모델. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `laplace-smoothing` | **라플라스 스무딩** | 라플라스 평활화 | `proposed` | Additive Laplace smoothing 라플라스 스무딩. |
| `latency-and-bandwidth` | **지연 시간과 대역폭** | 레이턴시와 대역폭 | `verified_external` | Latency and bandwidth 지연 시간과 대역폭. ([Source](https://terms.tta.or.kr/main.do)) |
| `latent-autoregressive-model` | **잠재 자기회귀 모델** | — | `proposed` | Latent-variable autoregressive model 잠재 자기회귀 모델. |
| `latent-diffusion-model-diffusion-transformer` | **잠재 확산 모델(LDM), 확산 트랜스포머(DiT) 및 adaLN-Zero** | 잠재 확산 모델과 Diffusion Transformer | `proposed` | Ch. 17.7 LDM, DiT, and adaLN-Zero. |
| `layer-normalization` | **층 정규화** | 레이어 정규화, 층정규화 | `verified_external` | Layer normalization 층 정규화. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `lazy-initialization` | **지연 초기화** | 초기화 지연 | `verified_external` | PyTorch Lazy* module initialization 지연 초기화. ([Source](https://github.com/PyTorchKorea/tutorials-kr/blob/master/TRANSLATION_GUIDE.md)) |
| `leaky-average` | **누수 평균** | 지수 가중 이동 평균, EWMA | `proposed` | Exponentially weighted moving average 누수 평균 / 지수 가중 이동 평균. |
| `learning-algorithm` | **학습 알고리즘** | — | `verified_d2l` | Learning algorithm 학습 알고리즘. ([Source](https://ko.d2l.ai/chapter_crashcourse/introduction.html)) |
| `learning-rate` | **학습률** | — | `verified_external` | Learning rate 학습률 (overrides ko.d2l.ai 학습 속도). ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `learning-rate-scheduler` | **학습률 스케줄러** | — | `verified_external` | Learning-rate scheduler 학습률 스케줄러. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `learning-rate-transfer` | **학습률 전이** | — | `proposed` | Ch. 9.9 hyperparameter transfer across widths. |
| `likelihood` | **가능도** | 우도 | `verified_external` | KMS/KSS standard 가능도 (우도 in alternatives). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `line-search` | **선 탐색** | 선탐색, 직선 탐색 | `verified_external` | Line search 선 탐색. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `linear-attention` | **선형 어텐션** | — | `proposed` | Ch. 10.6 kernelized O(T) linear attention. |
| `linear-projection` | **선형 투영** | 선형 사영 | `verified_external` | Learnable linear Q/K/V/O projection 선형 투영 (사영 in alternatives). ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `linear-quadratic-regulator-model-predictive-control` | **선형 이차 조절기(LQR)와 모델 예측 제어(MPC)** | LQR 및 MPC | `proposed` | Ch. 14.6 optimal control LQR and MPC. |
| `linear-regression` | **선형 회귀** | 선형회귀 | `verified_d2l` | Linear regression 선형 회귀. ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/index.html)) |
| `local-minimum` | **국소 최솟값** | 극솟값, 지역 최솟값, 국소 최소값 | `verified_external` | Local minimum 국소 최솟값 (사이시옷 enforced). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `logit` | **로짓** | 로그 오즈, logit, logits | `verified_external` | Unnormalized pre-softmax score 로짓 (NIKL/HF KR standard). ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `long-short-term-memory` | **장단기 메모리** | LSTM | `verified_external` | Long short-term memory 장단기 메모리. ([Source](https://terms.tta.or.kr/main.do)) |
| `loss-function` | **손실 함수** | 손실함수 | `verified_d2l` | Loss function 손실 함수. ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/linear-regression-scratch.html)) |
| `machine-translation` | **기계 번역** | 기계번역 | `verified_d2l` | Machine translation 기계 번역. ([Source](https://ko.d2l.ai/chapter_crashcourse/introduction.html)) |
| `marginalization` | **주변화** | 주변 확률화 | `verified_external` | Marginalization 주변화. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `markdown-cell-and-code-cell` | **마크다운 셀과 코드 셀** | Markdown 셀과 코드 셀 | `proposed` | Jupyter Markdown cell and code cell 마크다운 셀과 코드 셀 (fixes AWS-MT 마크다운 세포). |
| `markov-condition` | **마르코프 조건** | — | `verified_external` | Markov condition 마르코프 조건. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `markov-decision-process` | **마르코프 결정 과정** | 마르코프 의사결정 과정, MDP | `verified_external` | Markov decision process 마르코프 결정 과정 (fixes ko.d2l.ai 마코브 결정 프로세스). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `masked-language-modeling` | **마스크 언어 모델링** | 마스크드 언어 모델, MLM | `verified_external` | Masked language modeling 마스크 언어 모델링. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `masked-softmax` | **마스크드 소프트맥스** | 마스킹된 소프트맥스 | `proposed` | Masked softmax 마스크드 소프트맥스. |
| `masked-softmax-cross-entropy-loss` | **마스크드 소프트맥스 교차 엔트로피 손실** | 마스킹된 소프트맥스 교차 엔트로피 손실 | `proposed` | Masked softmax cross-entropy loss for padded sequences. |
| `matrix` | **행렬** | — | `verified_d2l` | 2D array 행렬. ([Source](https://ko.d2l.ai/chapter_crashcourse/index.html)) |
| `matrix-multiplication` | **행렬 곱셈** | 행렬곱, 행렬 곱 | `verified_external` | Matrix–matrix multiplication 행렬 곱셈. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `matrix-state-recurrence-gated-linear-attention` | **행렬 상태 순환과 게이트형 선형 어텐션** | 행렬 상태 순환 및 GLA | `proposed` | Ch. 12.6 matrix-valued fast-weight recurrences and GLA. |
| `matrix-vector-product` | **행렬-벡터 곱** | 행렬 벡터 곱 | `verified_external` | Matrix–vector product 행렬-벡터 곱. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `max-over-time-pooling` | **시간 축 최대 풀링** | textCNN | `proposed` | 1D global max pooling over time 시간 축 최대 풀링. |
| `max-pooling` | **최대 풀링** | 맥스 풀링 | `verified_external` | Max pooling 최대 풀링. ([Source](https://terms.tta.or.kr/main.do)) |
| `maximal-update-parametrization` | **최대 업데이트 매개변수화** | 최대 업데이트 파라미터화, μP | `proposed` | Ch. 9.9 Maximal Update Parametrization (μP). |
| `maximum-likelihood-estimation` | **최대 가능도 추정** | 최대가능도추정, 최대 우도 추정, 극대 가능도 추정 | `verified_external` | Maximum likelihood estimation 최대 가능도 추정. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `maximum-likelihood-estimator` | **최대 가능도 추정량** | 최대 우도 추정량 | `verified_external` | Estimator random variable 최대 가능도 추정량 (distinct from estimation 추정). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `memory-alignment` | **메모리 정렬** | — | `verified_external` | Cache/word memory alignment 메모리 정렬. ([Source](https://terms.tta.or.kr/main.do)) |
| `memory-bandwidth-bound` | **메모리 대역폭 병목** | 메모리 병목, 대역폭 병목 | `proposed` | Memory-bandwidth-bound regime 메모리 대역폭 병목. |
| `memory-cell` | **메모리 셀** | 기억 셀 | `proposed` | LSTM internal state 메모리 셀. |
| `memory-footprint` | **메모리 사용량** | 메모리 점유량, 메모리 풋프린트 | `verified_external` | Total RAM/VRAM consumed 메모리 사용량. ([Source](https://ko.d2l.ai/)) |
| `mine-infonce` | **상호정보량 신경망 추정(MINE)과 InfoNCE** | MINE 및 InfoNCE | `proposed` | Ch. 37.7 variational mutual information bounds. |
| `minibatch-stochastic-gradient-descent` | **미니배치 확률적 경사 하강법** | 소배치 확률적 경사 하강법, 미니배치 SGD | `verified_d2l` | Minibatch SGD 미니배치 확률적 경사 하강법. ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/linear-regression-scratch.html)) |
| `mixed-precision-training` | **혼합 정밀도 훈련** | 혼합 정밀도 학습 | `verified_external` | Ch. 13.4 bf16/fp16/fp8 mixed-precision training. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `mixture-of-experts-router-active-parameters-load-balancing-loss` | **전문가 혼합, 라우터, 활성 매개변수 및 부하 분산 손실** | 전문가 혼합(MoE), 라우터, 활성 파라미터, 로드 밸런싱 손실 | `verified_external` | Ch. 11.7 sparse Mixture of Experts (MoE) terminology. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `model-family` | **모델족** | 모델 패밀리, 모형족 | `proposed` | Parameterized family of models 모델족. |
| `model-parallelism` | **모델 병렬화** | 모델 병렬 처리 | `verified_external` | Model parallelism 모델 병렬화. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `momentum` | **모멘텀** | 관성법 | `verified_external` | Momentum optimization 모멘텀. ([Source](https://github.com/PyTorchKorea/tutorials-kr/blob/master/TRANSLATION_GUIDE.md)) |
| `moving-average` | **이동 평균** | 이동평균 | `verified_external` | Moving average 이동 평균. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `multi-armed-bandit` | **다중 슬롯머신** | 멀티암드 밴딧, 다중 팔 밴딧 | `verified_external` | Multi-armed bandit 다중 슬롯머신 (멀티암드 밴딧 in alternatives). ([Source](https://ko.d2l.ai/)) |
| `multi-head-latent-attention` | **멀티헤드 잠재 어텐션** | 다중 헤드 잠재 어텐션, MLA | `verified_external` | Ch. 11.3 DeepSeek low-rank KV compression MLA. ([Source](https://huggingface.co/docs/transformers/ko/model_doc/deepseek_v3)) |
| `multi-label-classification` | **다중 레이블 분류** | 멀티레이블 분류 | `verified_external` | Multi-label classification 다중 레이블 분류. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `multiclass-classification` | **다중 클래스 분류** | 다중 분류 | `verified_d2l` | Multiclass classification 다중 클래스 분류. ([Source](https://ko.d2l.ai/chapter_crashcourse/introduction.html)) |
| `multihead-attention` | **멀티헤드 어텐션** | 다중 헤드 어텐션, 멀티 헤드 어텐션 | `verified_external` | Multi-head attention 멀티헤드 어텐션. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `multilayer-perceptron` | **다층 퍼셉트론** | MLP | `verified_d2l` | Multilayer perceptron 다층 퍼셉트론. ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/mlp.html)) |
| `multinomial-distribution` | **다항 분포** | 다항분포 | `verified_external` | Multinomial distribution 다항 분포. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `multiscale-object-detection` | **다중 스케일 객체 검출** | — | `proposed` | Multiscale object detection 다중 스케일 객체 검출. |
| `muon` | **Muon** | — | `invariant` | Keep optimizer proper name Muon in Latin script. ([Source](https://d2l.ai/chapter_optimization/muon.html)) |
| `n-gram` | **n-그램** | 엔그램 | `proposed` | n-gram 언어 모델 n-그램. |
| `nadaraya-watson-kernel-regression` | **Nadaraya–Watson 커널 회귀** | 나다라야-왓슨 커널 회귀, Nadaraya-Watson 커널 회귀 | `proposed` | Nadaraya–Watson nonparametric kernel regression. |
| `natural-language-inference` | **자연어 추론** | NLI | `verified_external` | Natural language inference 자연어 추론. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `negative-log-likelihood` | **음의 로그 가능도** | 음의 로그 우도, 네거티브 로그 가능도 | `verified_external` | Negative log-likelihood (NLL) 음의 로그 가능도. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `negative-sampling` | **네거티브 샘플링** | 부정 샘플링 | `verified_external` | word2vec/contrastive negative sampling 네거티브 샘플링 (overrides AWS-MT 음수 샘플링). ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `neural-machine-translation` | **신경망 기계 번역** | 인공신경망 기계 번역, NMT | `proposed` | Neural machine translation 신경망 기계 번역. |
| `neural-style-transfer` | **신경망 스타일 전이** | 스타일 전이 | `proposed` | Neural style transfer 신경망 스타일 전이 (overrides AWS-MT 스타일 전송). |
| `newton-schulz-iteration` | **Newton–Schulz 반복** | 뉴턴-슐츠 반복, Newton-Schulz 반복 | `proposed` | Ch. 9.6 orthogonalization by Newton–Schulz iteration. |
| `newtons-method` | **뉴턴법** | 뉴턴 방법 | `verified_external` | Newton's method 뉴턴법. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `next-sentence-prediction` | **다음 문장 예측** | NSP | `verified_external` | Next-sentence prediction 다음 문장 예측. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `nin` | **Network in Network** | NiN | `invariant` | Keep architecture proper name Network in Network (overrides broken 네트워크 extraction). ([Source](https://ko.d2l.ai/)) |
| `non-maximum-suppression` | **비최대 억제** | NMS | `proposed` | Non-maximum suppression 비최대 억제. |
| `nonparametric-attention-pooling` | **비모수적 어텐션 풀링** | 비매개변수 어텐션 풀링 | `proposed` | Nonparametric attention pooling 비모수적 어텐션 풀링. |
| `norm` | **노름** | 놈 | `verified_external` | KMS standard 노름 (overrides CS229 cheatsheet 규범 and ko.d2l.ai 놈). ([Source](https://www.kms.or.kr/mathdict/list.html?key=ename&keyword=norm)) |
| `normal-distribution` | **정규 분포** | 정규분포, 가우스 분포, 가우시안 분포 | `verified_external` | Normal distribution 정규 분포 (fixes ko.d2l.ai §2.8 표준 분포). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `normalization` | **정규화** | — | `verified_external` | Normalization 정규화 (distinct from regularization 정칙화 and standardization 표준화). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `normalizing-flow` | **정규화 흐름** | 노멀라이징 플로 | `verified_external` | Invertible density transformation 정규화 흐름. ([Source](https://ko.d2l.ai/)) |
| `object-detection` | **객체 검출** | 물체 검출, 객체 탐지 | `verified_external` | Object detection 객체 검출. ([Source](https://terms.tta.or.kr/main.do)) |
| `objective-function` | **목적 함수** | 목적함수 | `verified_external` | Optimization objective 목적 함수. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `off-policy` | **비활성 정책** | 오프폴리시, 이종 정책 | `verified_external` | Sutton & Barto standard 비활성 정책 (오프폴리시 in alternatives; never 오프라인 정책). ([Source](https://ko.d2l.ai/)) |
| `offline-reinforcement-learning` | **오프라인 강화 학습** | 오프라인 강화학습, 배치 강화 학습 | `verified_external` | Static-dataset offline RL 오프라인 강화 학습. ([Source](https://ko.d2l.ai/)) |
| `offline-rl-conservative-q-learning` | **오프라인 강화 학습과 보수적 Q-러닝(CQL)** | 오프라인 RL 및 CQL | `proposed` | Ch. 15.7 offline RL and Conservative Q-Learning. |
| `offset` | **오프셋** | 변위 | `proposed` | Bounding-box or memory offset 오프셋. |
| `on-policy` | **활성 정책** | 온폴리시, 동일 정책 | `verified_external` | Sutton & Barto standard 활성 정책 (온폴리시 in alternatives). ([Source](https://ko.d2l.ai/)) |
| `one-dimensional-convolution` | **1차원 합성곱** | 1D 합성곱, 1차원 교차 상관 | `proposed` | 1D convolution for text/audio 1차원 합성곱. |
| `one-hot-encoding` | **원-핫 인코딩** | 원핫 인코딩 | `verified_d2l` | One-hot encoding 원-핫 인코딩. ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/softmax-regression.html)) |
| `one-step-ahead-prediction` | **1스텝 선행 예측** | 단일 스텝 예측 | `proposed` | One-step-ahead prediction 1스텝 선행 예측. |
| `optimal-transport-p-wasserstein-distance` | **최적 수송과 $p$-Wasserstein 거리** | 최적 운송과 바서슈타인 거리 | `proposed` | Ch. 37.4 optimal transport and p-Wasserstein distance. |
| `outer-product` | **외적** | 텐서곱 | `verified_external` | Vector outer product u v^T 외적 (specify 벡터곱 for 3D cross product). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `output-channel` | **출력 채널** | — | `proposed` | Output channel 출력 채널. |
| `output-gate` | **출력 게이트** | — | `proposed` | LSTM output gate 출력 게이트. |
| `overfitting` | **과적합** | 오버피팅, 과대적합 | `verified_external` | Overfitting 과적합 (오버피팅/과대적합 in alternatives). ([Source](https://terms.tta.or.kr/main.do)) |
| `overhead-bound` | **오버헤드 병목** | 오버헤드 제한 | `proposed` | Kernel-launch/dispatch overhead-bound regime 오버헤드 병목. |
| `padding` | **패딩** | 제로 패딩 | `verified_external` | Zero/border padding 패딩. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `padding-token` | **패딩 토큰** | <pad> 토큰 | `verified_external` | Padding token 패딩 토큰. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `parallel-associative-scan` | **병렬 결합 스캔** | 병렬 연관 스캔 | `proposed` | Ch. 12.3 parallel prefix scan for linear recurrences. |
| `parameter-server` | **매개변수 서버** | 파라미터 서버 | `proposed` | Distributed parameter server 매개변수 서버. |
| `parameter-tying` | **매개변수 공유** | 파라미터 공유, 가중치 공유, 매개변수 묶기 | `verified_d2l` | Parameter tying / sharing 매개변수 공유. ([Source](https://ko.d2l.ai/chapter_deep-learning-computation/model-construction.html)) |
| `parameterized-relu` | **매개변수화 ReLU** | 파라미터화 ReLU, PReLU | `proposed` | Parameterized ReLU (PReLU) 매개변수화 ReLU. |
| `partial-derivative` | **편미분** | 편도함수 | `verified_external` | Partial derivative 편미분 / 편도함수. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `partition-function` | **분배 함수** | 분배함수, 정규화 상수 | `verified_external` | Statistical-mechanics / probability normalizing constant 분배 함수. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `perplexity` | **혼란도** | 퍼플렉시티 | `verified_external` | Language model perplexity 혼란도 (퍼플렉시티 in alternatives; AWS-MT 당혹감 stripped). ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `pooling` | **풀링** | — | `verified_external` | Spatial/attention pooling 풀링. ([Source](https://terms.tta.or.kr/main.do)) |
| `pooling-layer` | **풀링 층** | 풀링층, 풀링 계층 | `verified_external` | Pooling layer 풀링 층. ([Source](https://terms.tta.or.kr/main.do)) |
| `pooling-window` | **풀링 윈도** | 풀링 윈도우 | `proposed` | Pooling sliding window 풀링 윈도. |
| `port-forwarding` | **포트 포워딩** | 포트 전달 | `verified_external` | SSH port forwarding 포트 포워딩. ([Source](https://terms.tta.or.kr/main.do)) |
| `positional-encoding` | **위치 인코딩** | 포지셔널 인코딩 | `verified_external` | Positional encoding 위치 인코딩. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `positionwise-feed-forward-network` | **위치별 피드포워드 신경망** | 위치별 피드포워드 네트워크, FFN | `verified_external` | Positionwise FFN 위치별 피드포워드 신경망. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `positive-semidefinite` | **양의 준정부호** | 반양정부호 | `verified_external` | Positive semidefinite 양의 준정부호. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `pre-norm-and-post-norm` | **사전 정규화와 사후 정규화** | Pre-Norm과 Post-Norm | `proposed` | Ch. 11.1 Pre-Norm vs. Post-Norm Transformer blocks. |
| `precision` | **정밀도** | 양성 예측도 | `verified_external` | Classification PPV metric 정밀도 (distinct from accuracy 정확도). ([Source](https://terms.tta.or.kr/main.do)) |
| `preconditioner` | **선조건자** | 전조건자, 예조건자, 선조건 행렬 | `verified_external` | Preconditioning matrix/operator 선조건자 (never 전처리기). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `preconditioning` | **선조건화** | 전조건화, 예조건화 | `verified_external` | KMS numerical linear algebra standard 선조건화 (never 전처리 or AWS-MT 학습). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `prefill-decode` | **프리필과 디코드** | 사전 채우기와 디코딩 | `verified_external` | Ch. 11.3 & 22.3 LLM prompt prefill and autoregressive decode stages. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `prefill-decode-disaggregation` | **프리필–디코드 분리** | PD 분리 | `proposed` | Ch. 30.8 disaggregated prefill and decode serving. |
| `principal-component-analysis` | **주성분 분석** | PCA | `verified_external` | Principal component analysis 주성분 분석. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `probability-flow-ode-reverse-time-sde` | **확률 흐름 상미분방정식(PF-ODE)과 역시간 확률미분방정식** | 확률 흐름 ODE와 역시간 SDE | `proposed` | Ch. 17.3 deterministic PF-ODE and reverse-time SDE. |
| `projection-convex` | **사영** | 직교 사영, 투영 | `verified_external` | Euclidean projection onto a convex set 사영. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `qk-circuit-and-ov-circuit` | **QK 회로와 OV 회로** | QK 회로 및 OV 회로 | `proposed` | Ch. 10.7 mechanistic interpretability QK/OV circuits. |
| `quasi-newton-methods-trust-region-methods` | **준뉴턴법과 신뢰 영역 기법** | 의사 뉴턴법과 신뢰 영역 방법, BFGS, L-BFGS | `verified_external` | Ch. 35.2 quasi-Newton and trust-region optimization. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `query` | **쿼리** | 질의 | `verified_external` | Attention query vector 쿼리. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `rademacher-complexity-vc-dimension` | **Rademacher 복잡도와 VC 차원** | 라데마허 복잡도와 VC 차원 | `proposed` | Ch. 36.10 uniform convergence capacity measures. |
| `random-sampling` | **무작위 샘플링** | 랜덤 샘플링, 임의 표집 | `proposed` | Random subsequence sampling 무작위 샘플링. |
| `rank` | **랭크** | 계수, 행렬 계수 | `verified_external` | Matrix rank 랭크 (gloss 계수 at Ch. 33 def; avoids colliding with polynomial coefficient 계수). ([Source](https://ko.d2l.ai/)) |
| `rcnn` | **영역 기반 합성곱 신경망** | R-CNN, Fast R-CNN, Faster R-CNN, Mask R-CNN | `proposed` | Region-based CNN (R-CNN family). |
| `recall` | **재현율** | 민감도 | `verified_external` | Classification sensitivity/recall 재현율. ([Source](https://terms.tta.or.kr/main.do)) |
| `receptive-field` | **수용 영역** | 수용장 | `verified_external` | Receptive field 수용 영역. ([Source](https://terms.tta.or.kr/main.do)) |
| `recommender-system` | **추천 시스템** | — | `verified_d2l` | Recommender system 추천 시스템. ([Source](https://ko.d2l.ai/chapter_crashcourse/introduction.html)) |
| `rectified-flow-reflow` | **정류 흐름과 리플로** | 렉티파이드 플로와 Reflow | `proposed` | Ch. 17.8 Rectified Flow and Reflow straightening. |
| `rectified-linear-unit` | **정류 선형 유닛** | ReLU | `verified_external` | Rectified linear unit 정류 선형 유닛 (ReLU). ([Source](https://ko.d2l.ai/)) |
| `recurrent-layer` | **순환 층** | 순환층 | `proposed` | Recurrent layer 순환 층. |
| `recurrent-neural-network` | **순환 신경망** | RNN | `verified_external` | Recurrent neural network 순환 신경망. ([Source](https://terms.tta.or.kr/main.do)) |
| `reduction` | **축소 연산** | 리덕션, 축약 | `proposed` | Axis reduction operation 축소 연산 / 리덕션. |
| `reference-design-gpu-and-ecc-hbm2` | **레퍼런스 설계 GPU, ECC 메모리 및 HBM2** | 고대역폭 메모리(HBM2) | `proposed` | Reference-design blower GPU, ECC memory, and HBM2. |
| `region-proposal-network` | **영역 제안 신경망** | 영역 제안 네트워크, RPN | `proposed` | Region Proposal Network (RPN). |
| `regularization` | **정칙화** | 규제 | `verified_d2l` | Regularization 정칙화 (규제 in alternatives; 정규화 strictly forbidden). ([Source](https://github.com/d2l-ai/d2l-ko/blob/master/TERMINOLOGY.md)) |
| `reinforce-variance-reduction-baseline` | **REINFORCE 알고리즘과 분산 감소 베이스라인** | REINFORCE 및 기준선 | `proposed` | Ch. 14.7–14.8 policy gradient with baseline. |
| `reinforcement-learning` | **강화 학습** | 강화학습 | `verified_d2l` | Reinforcement learning 강화 학습. ([Source](https://ko.d2l.ai/chapter_crashcourse/introduction.html)) |
| `relativistic-pairing-gan` | **상대론적 페어링 생성적 적대 신경망** | RpGAN | `proposed` | Ch. 16.3 Relativistic Pairing GAN. |
| `relu` | **ReLU** | 정류 선형 유닛 | `invariant` | Keep Latin acronym ReLU (overrides Hangul 렐루). ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/mlp.html)) |
| `representation-learning` | **표현 학습** | 표상 학습 | `verified_external` | Representation learning 표현 학습. ([Source](https://terms.tta.or.kr/main.do)) |
| `reset-gate` | **리셋 게이트** | 초기화 게이트 | `proposed` | GRU reset gate 리셋 게이트. |
| `residual-block` | **잔차 블록** | 레지듀얼 블록 | `verified_external` | Residual block 잔차 블록 (overrides AWS-MT 잔여 블록). ([Source](https://ko.d2l.ai/)) |
| `residual-connection` | **잔차 연결** | 스킵 연결 | `verified_external` | Residual skip connection 잔차 연결 (overrides AWS-MT 잔여 연결). ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `residual-mapping` | **잔차 사상** | 잔차 매핑 | `proposed` | Residual mapping F(x) = H(x) - x 잔차 사상. |
| `residual-network` | **잔차 신경망** | 잔차 네트워크, ResNet | `verified_external` | Residual network 잔차 신경망 (ResNet). ([Source](https://terms.tta.or.kr/main.do)) |
| `residual-stream` | **잔차 스트림** | 레지듀얼 스트림 | `proposed` | Ch. 10.7 Transformer residual stream. |
| `return` | **수익** | 할인 누적 보상, 리턴, 이득 | `verified_external` | RL cumulative return 수익 (distinct from Python 반환값). ([Source](https://ko.d2l.ai/)) |
| `ridge-point` | **리지 포인트** | 전환점, 릿지 포인트 | `proposed` | Ch. 13.1 Roofline knee P / beta 리지 포인트. |
| `ridge-regression` | **리지 회귀** | 릿지 회귀, 능선 회귀, 능형 회귀 | `verified_external` | NIKL loanword standard 리지 회귀 (릿지 회귀/능선 회귀 in alternatives). ([Source](https://korean.go.kr/kornorms/regltn/regltnView.do?regltn_code=0003)) |
| `ring-all-reduce-reduce-scatter-all-gather-all-to-all` | **링 올리듀스, 리듀스-스캐터, 올개더 및 올투올 통신** | Ring All-Reduce, Reduce-Scatter, All-Gather, All-to-All | `proposed` | Ch. 13.7 NCCL collective communication primitives. |
| `ring-synchronization` | **링 동기화** | 링 올리듀스 | `proposed` | Ring synchronization 링 동기화. |
| `rmsnorm` | **RMSNorm** | 평균 제곱근 층 정규화 | `invariant` | Keep layer name RMSNorm in Latin script (strip verbose gloss). ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `rmsnorm-qk-norm` | **평균 제곱근 층 정규화(RMSNorm)와 쿼리-키 정규화(QK-Norm)** | RMSNorm과 QK-Norm | `proposed` | Ch. 11.1 RMSNorm and QK-Norm. |
| `rmsprop` | **RMSProp** | — | `invariant` | Keep optimizer name RMSProp in Latin script (overrides RMS 프롭). ([Source](https://ko.d2l.ai/)) |
| `roi-align` | **관심 영역 정렬** | RoIAlign | `proposed` | Region-of-interest alignment 관심 영역 정렬 (RoIAlign). |
| `roi-pooling` | **관심 영역 풀링** | RoI 풀링 | `proposed` | Region-of-interest pooling 관심 영역 풀링. |
| `roofline-model` | **Roofline 모델** | 루프라인 모델, Roofline모델 | `proposed` | Ch. 13.1 Roofline performance model. |
| `rotary-position-embedding` | **회전 위치 임베딩** | 로터리 위치 임베딩, RoPE | `verified_external` | Ch. 10.4 Rotary Position Embedding (RoPE). ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `runge-kutta-solvers-neural-ode-continuous-adjoint-method` | **룽게–쿠타 솔버, 신경망 상미분방정식(Neural ODE) 및 연속 수반 기법** | 룽게-쿠타 방법, 신경망 ODE 및 수반 상태법 | `proposed` | Ch. 38.2–38.3 ODE solvers, Neural ODEs, and continuous adjoint sensitivity. |
| `saddle-point` | **안장점** | 새들 포인트 | `verified_external` | Saddle point 안장점. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `sampling` | **샘플링** | 표본 추출, 표집 | `verified_d2l` | Random sampling 샘플링 (표본 추출/표집 in alternatives). ([Source](https://ko.d2l.ai/chapter_crashcourse/sampling.html)) |
| `scalar` | **스칼라** | — | `verified_d2l` | 0th-order quantity 스칼라. ([Source](https://ko.d2l.ai/chapter_crashcourse/index.html)) |
| `scale-parameter` | **스케일 매개변수** | 척도 매개변수, 스케일 파라미터 | `proposed` | Normalization scale gamma 스케일 매개변수. |
| `scaled-dot-product-attention` | **스케일드 점곱 어텐션** | 스케일드 내적 어텐션 | `verified_external` | Scaled dot-product attention 스케일드 점곱 어텐션. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `segment-embedding` | **세그먼트 임베딩** | 구간 임베딩 | `verified_external` | BERT segment embedding 세그먼트 임베딩. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `selective-search` | **선택적 탐색** | 영역 제안 | `proposed` | Selective search 선택적 탐색. |
| `selective-state-space-model` | **선택적 상태 공간 모델** | Mamba | `proposed` | Ch. 12.5 input-dependent selective SSM (Mamba). |
| `self-attention` | **셀프 어텐션** | 자기 어텐션 | `verified_external` | Self-attention 셀프 어텐션. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `self-supervised-model` | **자기 지도 모델** | 자기지도 모델, 자율 지도 모델 | `verified_external` | Self-supervised model 자기 지도 모델. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `semantic-segmentation` | **의미론적 분할** | 시맨틱 세그멘테이션 | `verified_external` | Semantic segmentation 의미론적 분할. ([Source](https://terms.tta.or.kr/main.do)) |
| `semantic-textual-similarity` | **의미론적 텍스트 유사도** | 문장 의미 유사도, STS | `proposed` | Semantic Textual Similarity (STS). |
| `sentiment-analysis` | **감성 분석** | 감정 분석, 감성 극성 | `verified_external` | Sentiment analysis 감성 분석. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `sequence-model` | **시퀀스 모델** | 순차 모델 | `proposed` | Sequence model 시퀀스 모델. |
| `sequence-to-sequence` | **시퀀스-투-시퀀스** | seq2seq | `verified_external` | Sequence-to-sequence 시퀀스-투-시퀀스. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `sequence-transduction` | **시퀀스 변환** | — | `proposed` | Sequence-to-sequence transduction 시퀀스 변환. |
| `sequential-block` | **순차 블록** | Sequential 블록 | `verified_d2l` | Sequential container 순차 블록. ([Source](https://ko.d2l.ai/chapter_deep-learning-computation/model-construction.html)) |
| `sequential-partitioning` | **순차 분할** | — | `proposed` | Sequential minibatch partitioning 순차 분할. |
| `shape` | **형상** | 크기, 모양, shape | `verified_external` | Tensor shape 형상 (모양/크기 in alternatives; avoids 그림 figure collision). ([Source](https://github.com/PyTorchKorea/tutorials-kr/blob/master/TRANSLATION_GUIDE.md)) |
| `shift-parameter` | **이동 매개변수** | 시프트 매개변수, 이동 파라미터 | `proposed` | Normalization shift beta 이동 매개변수. |
| `simd` | **단일 명령 다중 데이터** | SIMD | `verified_external` | Single instruction, multiple data (SIMD). ([Source](https://terms.tta.or.kr/main.do)) |
| `single-shot-multibox-detection` | **단일 샷 다중 박스 검출** | SSD | `proposed` | Single Shot Multibox Detection (SSD). |
| `single-text-classification-cola` | **단일 텍스트 분류와 CoLA** | 언어 수용성 말뭉치(CoLA) | `proposed` | Single-text classification and CoLA. |
| `skip-gram` | **스킵그램** | skip-gram, 스킵-그램 | `verified_external` | word2vec skip-gram 스킵그램. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `slicing` | **슬라이싱** | — | `verified_d2l` | Tensor slicing 슬라이싱. ([Source](https://ko.d2l.ai/chapter_crashcourse/index.html)) |
| `sliding-window-attention` | **슬라이딩 윈도 어텐션** | 슬라이딩 윈도우 어텐션, SWA | `verified_external` | Ch. 10.6 local sliding-window attention. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `snli-corpus` | **스탠퍼드 자연어 추론 말뭉치** | SNLI | `proposed` | Stanford Natural Language Inference (SNLI) corpus. |
| `soft-actor-critic-maximum-entropy-rl` | **소프트 액터-크리틱(SAC)과 최대 엔트로피 강화 학습** | SAC 및 최대 엔트로피 RL | `proposed` | Ch. 15.5 Soft Actor–Critic and maximum-entropy RL. |
| `softmax-regression` | **소프트맥스 회귀** | softmax 회귀, Softmax 회귀 | `verified_external` | Softmax regression 소프트맥스 회귀. ([Source](https://ko.d2l.ai/)) |
| `source-language` | **원본 언어** | 소스 언어, 출발어 | `proposed` | Source language 원본 언어. |
| `spatial-invariance` | **공간 불변성** | 공간불변성 | `proposed` | Spatial invariance 공간 불변성. |
| `spectral-normalization` | **스펙트럼 정규화** | — | `proposed` | Ch. 16.7 spectral normalization. |
| `spectral-steepest-descent` | **스펙트럼 노름 최대 경사 하강** | 스펙트럼 최급 강하 | `proposed` | Ch. 9.6 steepest descent under spectral norm. |
| `squashing-function` | **압축 함수** | 스쿼싱 함수 | `proposed` | Bounded S-shaped squashing function 압축 함수. |
| `stale-gradient` | **지연된 그레이디언트** | 오래된 그레이디언트, 스테일 그레이디언트 | `proposed` | Asynchronous stale gradient 지연된 그레이디언트. |
| `standardization` | **표준화** | — | `verified_external` | Zero-mean unit-variance standardization 표준화. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `stationary` | **정상** | 정상성, 정상 과정 | `verified_external` | Stationary stochastic process 정상 (never 정지된). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `statistical-machine-translation` | **통계적 기계 번역** | SMT | `proposed` | Statistical machine translation 통계적 기계 번역. |
| `stein-discrepancy-fisher-divergence` | **Stein 불일치와 피셔 발산** | 스타인 불일치와 피셔 발산, KSD | `proposed` | Ch. 37.5 score-based Stein discrepancy and Fisher divergence. |
| `stochastic-gradient-descent` | **확률적 경사 하강법** | 확률적 경사하강법, SGD | `verified_d2l` | Stochastic gradient descent 확률적 경사 하강법. ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/linear-regression-scratch.html)) |
| `stop-words` | **불용어** | — | `verified_external` | Stop words 불용어. ([Source](https://terms.tta.or.kr/main.do)) |
| `stride` | **스트라이드** | 보폭 | `verified_external` | Convolution/pooling stride 스트라이드 (보폭 in alternatives). ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `structured-preconditioner` | **구조화 선조건자** | 구조화 전조건자, K-FAC, Shampoo | `proposed` | Ch. 35.5 Kronecker/matrix structured preconditioners. |
| `structured-state-space-sequence-model-hippo` | **구조화 상태 공간 시퀀스 모델과 HiPPO** | S4 및 HiPPO | `proposed` | Ch. 12.4 S4/S4D and HiPPO orthogonal polynomial memory. |
| `style-transfer` | **스타일 전이** | 화풍 전이 | `proposed` | Style transfer 스타일 전이 (overrides AWS-MT 스타일 전송). |
| `sublevel-set` | **하위 레벨 집합** | 준수준 집합 | `proposed` | Sublevel set 하위 레벨 집합. |
| `subsampling` | **서브샘플링** | 부분 표집, 하위 샘플링 | `verified_external` | Frequent-word / random subsampling 서브샘플링 (distinct from spatial 다운샘플링). ([Source](https://ko.d2l.ai/)) |
| `subsampling-nlp` | **서브샘플링** | 부분 표집, 하위 샘플링 | `verified_external` | Frequent-word subsampling in word2vec 서브샘플링. ([Source](https://ko.d2l.ai/)) |
| `subword-embedding` | **서브워드 임베딩** | 부분단어 임베딩, fastText | `verified_external` | Subword embedding 서브워드 임베딩. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `supervised-learning` | **지도 학습** | 지도학습 | `verified_d2l` | Supervised learning 지도 학습. ([Source](https://ko.d2l.ai/chapter_crashcourse/introduction.html)) |
| `surprisal` | **자기 정보량** | 놀람도, 서프라이절 | `verified_external` | Self-information -log p(x) 자기 정보량 (overrides AWS-MT 서프라이즈/놀라움). ([Source](https://ko.d2l.ai/)) |
| `swiglu` | **SwiGLU** | — | `invariant` | Ch. 11.1 gated FFN activation SwiGLU. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `symbolic-programming` | **기호형 프로그래밍** | 심볼릭 프로그래밍 | `verified_external` | Symbolic programming 기호형 프로그래밍. ([Source](https://terms.tta.or.kr/main.do)) |
| `symmetric-matrix` | **대칭 행렬** | 대칭행렬 | `verified_external` | Symmetric matrix 대칭 행렬. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `target-language` | **목표 언어** | 타깃 언어, 도착어 | `proposed` | Target language 목표 언어. |
| `teacher-forcing` | **교사 강요** | 티처 포싱 | `proposed` | Teacher forcing training 교사 강요. |
| `temporal-difference-learning-sarsa-q-learning` | **시간차 학습, SARSA 및 Q-러닝** | TD 학습, SARSA, Q-학습 | `proposed` | Ch. 14.3 temporal-difference control methods. |
| `tensor` | **텐서** | — | `verified_d2l` | Arbitrary-order array 텐서. ([Source](https://ko.d2l.ai/chapter_crashcourse/index.html)) |
| `tensor-cores` | **Tensor Core와 시스톨릭 어레이** | 텐서 코어와 시스톨릭 배열, Tensor Core | `proposed` | Matrix-multiply hardware Tensor Core와 시스톨릭 어레이. |
| `test-dataset` | **테스트 데이터셋** | 테스트 세트, 시험 데이터셋 | `verified_d2l` | Test dataset 테스트 데이터셋. ([Source](https://github.com/d2l-ai/d2l-ko/blob/master/TERMINOLOGY.md)) |
| `text-tagging-and-pos` | **텍스트 태깅과 품사 태깅** | 품사 부착, POS 태깅 | `verified_external` | Sequence tagging and POS tagging 텍스트 태깅과 품사 태깅. ([Source](https://korean.go.kr/kornorms/regltn/regltnView.do)) |
| `time-step` | **시간 스텝** | 타임스텝, 시점 | `proposed` | Discrete sequence time step 시간 스텝. |
| `time-to-first-token-time-per-output-token` | **첫 토큰 지연 시간(TTFT)과 출력 토큰당 소요 시간(TPOT)** | TTFT와 TPOT | `proposed` | Ch. 30 & 39.7 LLM serving latency SLO metrics. |
| `token` | **토큰** | — | `verified_external` | Discrete text/visual unit 토큰. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `tokenization` | **토큰화** | — | `verified_external` | Tokenization 토큰화. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `tokenizer` | **토크나이저** | 형태소 분석기 | `verified_external` | Tokenizer 토크나이저. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `total-variation-denoising` | **전변동 잡음 제거** | 총변동 손실, 전변동 손실 | `proposed` | Total variation denoising 전변동 잡음 제거. |
| `trace` | **대각합** | 트레이스 | `verified_external` | Matrix trace 대각합 (overrides broken sentence extraction in ko.jsonl). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `training-dataset` | **훈련 데이터셋** | 훈련 세트, 학습 데이터셋 | `verified_d2l` | Training dataset 훈련 데이터셋. ([Source](https://github.com/d2l-ai/d2l-ko/blob/master/TERMINOLOGY.md)) |
| `transfer-learning` | **전이 학습** | 전이학습 | `verified_external` | Transfer learning 전이 학습. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `transformer` | **트랜스포머** | Transformer | `verified_external` | Transformer architecture 트랜스포머 (AWS-MT 변압기 stripped). ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `transition-layer` | **전이 층** | 전이층, 변환 층 | `proposed` | DenseNet transition layer 전이 층. |
| `translation-invariance` | **평행이동 불변성** | 이동 불변성 | `verified_external` | Spatial translation invariance 평행이동 불변성 (overrides AWS-MT 번역 불변성). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `transpose` | **전치** | 전치 행렬 | `verified_external` | Matrix/tensor transpose 전치. ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `transposed-convolution` | **전치 합성곱** | 트랜스포즈드 컨볼루션 | `verified_external` | Transposed convolution 전치 합성곱. ([Source](https://github.com/PyTorchKorea/tutorials-kr/blob/master/TRANSLATION_GUIDE.md)) |
| `trigram` | **트라이그램** | 3-그램 | `proposed` | Trigram 트라이그램. |
| `truncated-bptt` | **절단된 BPTT** | 절단된 시간을 통한 역전파 | `proposed` | Truncated BPTT 절단된 BPTT. |
| `truncation` | **절단** | 트렁케이션, 자르기 | `verified_external` | Sequence length truncation 절단. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `trust-region-policy-optimization-proximal-policy-optimization` | **신뢰 영역 정책 최적화(TRPO)와 근접 정책 최적화(PPO)** | TRPO와 PPO | `proposed` | Ch. 15.2 TRPO and PPO. |
| `underfitting` | **과소적합** | 언더피팅 | `verified_external` | Underfitting 과소적합 (언더피팅 in alternatives). ([Source](https://terms.tta.or.kr/main.do)) |
| `unigram` | **유니그램** | 1-그램 | `proposed` | Unigram 유니그램. |
| `union-bound` | **합사건 상한** | 유니언 바운드, 불 부등식 | `verified_external` | Boole's inequality 합사건 상한 (fixes AWS-MT 합계 상한). ([Source](https://www.kms.or.kr/mathdict/list.html)) |
| `unknown-token` | **미등록 토큰** | 알 수 없는 토큰, <unk> 토큰 | `proposed` | Out-of-vocabulary <unk> token 미등록 토큰. |
| `unsupervised-learning` | **비지도 학습** | 비지도학습, 자율 학습 | `verified_d2l` | Unsupervised learning 비지도 학습. ([Source](https://ko.d2l.ai/chapter_crashcourse/introduction.html)) |
| `update-gate` | **업데이트 게이트** | 갱신 게이트 | `proposed` | GRU update gate 업데이트 게이트. |
| `upper-confidence-bound-thompson-sampling` | **신뢰 상한(UCB)과 톰슨 샘플링** | UCB 및 Thompson 샘플링 | `proposed` | Ch. 14.4 bandit exploration algorithms. |
| `upsampling-and-downsampling` | **업샘플링과 다운샘플링** | — | `verified_external` | Spatial upsampling and downsampling 업샘플링과 다운샘플링. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `valid-length` | **유효 길이** | — | `proposed` | Non-padded sequence length 유효 길이. |
| `validation-dataset` | **검증 데이터셋** | 검증 세트 | `verified_d2l` | Validation dataset 검증 데이터셋. ([Source](https://github.com/d2l-ai/d2l-ko/blob/master/TERMINOLOGY.md)) |
| `value` | **값** | 밸류 | `verified_external` | Attention value vector 값 (RL value is 가치). ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `vanishing-gradient` | **그레이디언트 소실** | 기울기 소실, 그래디언트 소실 | `verified_external` | Vanishing gradient 그레이디언트 소실 (기울기 소실/그래디언트 소실 in alternatives). ([Source](https://ko.d2l.ai/)) |
| `vector` | **벡터** | — | `verified_d2l` | 1st-order array 벡터 (fixes ko.d2l.ai typo 백터). ([Source](https://ko.d2l.ai/chapter_crashcourse/index.html)) |
| `vectorization` | **벡터화** | — | `verified_d2l` | SIMD array vectorization 벡터화. ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/index.html)) |
| `vocabulary` | **어휘 사전** | 단어 집합, 보캐뷸러리, 어휘집 | `verified_external` | Token vocabulary 어휘 사전. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `vp-ve-gaussian-paths-log-snr` | **분산 보존(VP)/분산 폭발(VE) 가우스 경로와 로그 신호 대 잡음비(log-SNR)** | VP/VE 가우시안 경로 및 log-SNR | `proposed` | Ch. 17.2 diffusion noise schedules and log-SNR. |
| `warmup-period` | **웜업 구간** | 예열 구간 | `proposed` | State warm-up period 웜업 구간. |
| `warmup-stable-decay-schedule` | **웜업–안정–감쇠 스케줄** | WSD 스케줄 | `proposed` | Ch. 9.7 WSD learning-rate schedule. |
| `weight` | **가중치** | 웨이트 | `verified_d2l` | Model weight 가중치 (AWS-MT 무게/중량 stripped). ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/linear-regression-scratch.html)) |
| `weight-decay` | **가중치 감쇠** | 가중치감쇠 | `verified_d2l` | L2 weight decay 가중치 감쇠. ([Source](https://ko.d2l.ai/chapter_deep-learning-basics/weight-decay.html)) |
| `wgan-gp-r1-r2-gradient-penalties` | **그레이디언트 페널티 WGAN(WGAN-GP)과 영중심 그레이디언트 페널티(R1/R2)** | 기울기 페널티 WGAN 및 R1/R2 페널티 | `proposed` | Ch. 16.7 WGAN-GP and R1/R2 gradient penalties. |
| `word-level-tokenization` | **단어 단위 토큰화** | — | `proposed` | Word-level tokenization 단어 단위 토큰화. |
| `word-similarity-and-analogy` | **단어 유사도와 유추** | 단어 유사성 및 유추 과제 | `proposed` | Word similarity and analogy evaluation 단어 유사도와 유추. |
| `word-vector-and-word-embedding` | **단어 벡터와 단어 임베딩** | 워드 임베딩 | `verified_external` | Word vector and word embedding 단어 벡터와 단어 임베딩. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `wordpiece` | **WordPiece** | 워드피스 | `invariant` | WordPiece subword tokenizer. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `xavier-initialization` | **Xavier 초기화** | Xavier초기화, 세이비어 초기화, 글로럿 초기화 | `verified_external` | Xavier/Glorot initialization Xavier 초기화. ([Source](https://ko.d2l.ai/)) |
| `yogi` | **Yogi** | — | `invariant` | Keep optimizer name Yogi in Latin script. ([Source](https://ko.d2l.ai/)) |
| `zero-1-2-3-fully-sharded-data-parallel` | **무중복 옵티마이저(ZeRO)와 완전 샤딩 데이터 병렬화(FSDP)** | ZeRO-1/2/3 및 FSDP | `verified_external` | Ch. 13.7 ZeRO and FSDP state sharding. ([Source](https://huggingface.co/docs/transformers/ko/glossary)) |
| `zero-order-hold-discretization` | **영차 유지 이산화** | ZOH 이산화 | `proposed` | Ch. 12.4 zero-order hold continuous-to-discrete SSM step. |
| `zipfs-law` | **지프의 법칙** | 지프 법칙 | `proposed` | Zipf's power law 지프의 법칙. |
