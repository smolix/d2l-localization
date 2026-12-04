<!--en:b3547dfe-->
# 유틸리티 함수 및 클래스

<!--en:716ee7e7-->
이 절은 책 전반에서 사용하는 유틸리티 함수와 클래스의 실제 구현을 담고 있습니다. `#@save` 표시가 붙은 셀은 `d2l` 패키지로 복사되어 어느 절에서든 `d2l.plot`, `d2l.set_figsize` 등으로 바로 호출할 수 있습니다.

<!--en:d31c7403-->
## 하이퍼파라미터 유틸리티

<!--en:2152a294-->
## 진행 상황 및 플롯 유틸리티

<!--en:b4b4870b-->
이 책에 등장하는 대부분의 플롯은 하나의 좌표축 위에 하나 이상의 곡선을 그리는 `d2l.plot`에서 만들어집니다. 첫 번째 셀은 그림의 출력 형식과 크기(`use_svg_display`, `set_figsize`), 그리고 축의 레이블·범위·스케일(`set_axes`)을 설정합니다. 로그 스케일 축에서는 `set_log_ticks`가 모든 주 눈금(major tick)을 일관된 형식으로 표시합니다.

<!--en:eecf68ce-->
`plot` 코드의 상당 부분은 다양한 형태의 입력을 곡선 리스트라는 통일된 형식으로 정규화하는 역할을 합니다.

<!--en:99808721-->
:numref:`sec_oo-design` 의 `ProgressBoard`는 호출한 스레드에서 바로 그림을 그립니다. `show`는 모든 곡선을 새 그림으로 렌더링하고 노트북 출력에서 동일 보드의 직전 프레임을 교체합니다. 헤드리스(headless) 모드로 실행되는 책 빌드에서는 마지막 호출만 렌더링되므로 실행이 끝난 노트북에는 보드당 하나의 그림만 남습니다. 손실은 왼쪽 축에, 정확도는 오른쪽 보조 축에 그려지며, 두 축을 함께 쓸 때는 범례가 어느 곡선도 가리지 않도록 플롯 위쪽으로 이동합니다. 검증 지점과 점이 하나뿐인 곡선에는 원형 마커를 찍어 1에포크만 실행한 결과도 눈에 잘 보이게 합니다.

<!--en:f857136c-->
`show_trace_2d`는 :numref:`sec_gd` 의 `d2l.train_2d`가 반환하는 2차원 갱신 규칙의 반복 궤적을 목적 함수 `f`의 등고선 위에 그립니다. 표시 윈도는 시작점 $(-5, -2)$ 와 원점의 최솟값을 기본으로 포함하며 궤적이 넓어지면 그에 맞춰 자동으로 확장됩니다. 어느 한 축 방향으로 궤적이 발산하지 않는 한 두 축은 동일한 스케일을 공유합니다.

<!--en:5d93bf09-->
`plot_intervals`는 부트스트랩 오차 막대가 달린 정확도처럼 추정치와 그 구간을 함께 그립니다. `series`는 각 레이블을 `x`와 길이가 같은 세 시퀀스(추정치, 구간 하한, 구간 상한)에 매핑하며 `nan`인 지점은 건너뜁니다. `kind='errorbar'`일 때는 각 추정치를 오차 막대가 달린 마커로 그리되 막대끼리 겹치지 않도록 각 `x` 위치에서 시리즈들을 나란히 비켜 배치하고, `kind='band'`일 때는 반투명 음영 띠가 둘린 실선으로 그립니다. `x`에는 수치나 범주 이름이 올 수 있습니다. `reference`는 무작위 추측 정확도나 0 같은 기준값을 점선 수평선으로 그리고, `xscale`은 `'linear'`, `'log'`, `'log2'`를 받습니다. 시리즈 $i$ 는 색상 `Ci`로 그려지며 호출자가 색상을 맞춘 보조선 등을 덧붙일 수 있도록 좌표축 객체를 반환합니다. `marks`는 보조 추정량 같은 추가 점들을 덧그리는 인자로, 이름을 matplotlib 포맷(`'--'`, `'D'`) 및 시리즈 레이블별 좌표 `(xs, ys)`에 매핑하여 해당 시리즈 색상으로 그리고 범례에는 검은색으로 한 번만 등록합니다.

<!--en:8c7c700c-->
## 강화 학습 유틸리티

<!--en:699fc9ea-->
`run_seeds`는 시드마다 훈련 제너레이터를 한 번씩 실행하고 생성된 곡선들을 `plot_curves`가 기대하는 (seed, step, ...) 형상의 단일 배열로 쌓습니다. 비활성 정책(off-policy) 에이전트는 에포크가 아니라 에피소드마다 결과를 보고하므로 시드별로 완료하는 에피소드 수가 달라지는데, `on_grid`가 이러한 에피소드별 기록을 공통 환경 스텝 격자 위로 보간하여 배열로 쌓고 플롯할 수 있게 해 줍니다.

<!--en:896c846c-->
강화 학습 에이전트의 JAX 구현은 한 번에 상태 하나씩 행동하고 매번 길이가 달라지는 배치로 매개변수를 갱신합니다. 컴파일된 코드는 신경망 구조, 입력 형상, 옵티마이저를 키로 캐싱되므로 재컴파일 횟수를 줄이기 위해 세 가지 보조 도구를 둡니다. `forward_np`는 신경망 구조당 순전파 하나만 컴파일하고 호출할 때마다 현재 매개변수를 읽어 오므로 옵티마이저 스텝 이후에도 재컴파일이 필요 없습니다. `_pad`와 `_bucket`은 배치를 최소 64행 이상의 가장 가까운 2의 거듭제곱 길이로 패딩하여 길이가 다른 배치들 사이에서 컴파일된 갱신 함수를 재사용하며, `padded`는 한 배치에 속한 여러 배열을 함께 패딩하고 실제 유효 행을 가리키는 마스크를 덧붙여 갱신 시 평균 계산에서 패딩 행을 제외할 수 있게 합니다. `shared_adam`은 학습률당 하나의 `optax.adam`을 유지해 같은 학습률로 생성된 에이전트들이 컴파일된 갱신 함수를 공유하게 하며, 일부 실험에서 Adam 대신 쓰는 기본 확률적 경사 하강법(SGD)에 대해서도 `plain_sgd`가 같은 역할을 합니다.

<!--en:5c6c9a8f-->
## 이미지 점수 산정용 특성 신경망

<!--en:614c641d-->
생성 모델 장들은 소규모 CIFAR-10 분류기의 특성 공간에서 생성 이미지의 품질 점수를 매깁니다(:numref:`sec_dcgan`). `load_cifar10_arrays`는 $[-1, 1]$ 구간으로 스케일링된 CIFAR-10 훈련·테스트 이미지와 레이블을 반환합니다. `FeatureCNN`은 각각 배치 정규화, 정류 선형 유닛(ReLU), $2 \times 2$ 최대 풀링으로 구성된 3개의 합성곱 블록 뒤에 전역 평균 풀링과 선형 헤드를 둔 분류기로, `features` 메서드가 풀링된 특성 벡터를 반환하며 `resolution` 인자는 입력을 먼저 리사이즈할 해상도를 지정합니다(축소 시 저역 통과 필터링 적용). `train_feature_cnn`은 무작위 수평 뒤집기와 선택적인 무작위 평행 이동 증강 위에서 원사이클(one-cycle) 학습률 스케줄을 적용한 Adam으로 이 분류기를 훈련합니다.

<!--en:65ea0bc6-->
## 훈련 유틸리티

<!--en:5cefc575-->
다음 레거시 보조 함수들은 하위 호환성을 위해 유지됩니다.

<!--en:6d02b03e-->
`show_heatmaps`는 행렬 하나당 패널 하나씩 색상이 입혀진 격자 셀로 행렬들을 시각화하며, 인자 형상은 (패널 행 수, 패널 열 수, 높이, 너비)입니다. 기본 설정에서는 모든 패널이 단일 색상 스케일과 컬러바 하나를 공유하며, `cbar='each'`를 주면 패널마다 고유 스케일과 컬러바를 붙이고 `cbar=False`를 주면 컬러바를 생략합니다. 눈금은 정수 행·열 인덱스를 표시하며 `xticklabels`와 `yticklabels`로 토큰 이름 등을 붙일 수 있습니다. :numref:`sec_softmax_scratch` 의 혼동 행렬과 :numref:`chap_attention` 의 어텐션 가중치를 그릴 때 사용됩니다.

<!--en:8ef60936-->
## 시퀀스 및 어텐션 유틸리티

<!--en:d129838e-->
### 소규모 어휘 사전을 위한 임베딩 그레이디언트

<!--en:1ef3045b-->
임베딩 조회의 그레이디언트는 각 위치의 그레이디언트를 해당 위치 토큰의 임베딩 행에 더하며, XLA는 이 덧셈을 원자적 연산(atomic operation)으로 수행합니다. 그런데 텍스트 미니배치에서는 공백 문자나 `e`의 바이트처럼 빈도가 높은 소수의 토큰이 수천 개의 위치를 차지합니다. 같은 행에 몰리는 원자적 덧셈들이 서로 순서를 기다리게 되면서 GPU에서는 무작위 토큰일 때보다 수십 배나 오래 걸릴 수 있습니다. 어휘 사전 크기가 최대 1,024 토큰 이하일 때 `Embed`는 동일한 합산을 토큰 원-핫 행렬과 그레이디언트의 단일 행렬 곱셈으로 계산합니다. 그 외의 동작은 일반 `nnx.Embed`와 동일하며, 이 책의 JAX 모델들은 토큰 테이블에 이 클래스를 사용합니다.

<!--en:d06b6a5e-->
## 프레임워크 지원 범위에 관한 참고

<!--en:f2d42956-->
이 절의 레거시 보조 함수들(`train_ch6`, `train_seq2seq`, `predict_seq2seq`, `MaskedSoftmaxCELoss`)은 이번 판에서 도입된 통합 `d2l.Trainer` 클래스 이전의 초기 D2L 구현과 호환성을 맞추기 위해 유지된 것이며 JAX용으로는 제공되지 않습니다. JAX 탭을 읽는 독자의 경우 해당 장들은 처음부터 끝까지 `d2l.Trainer.fit(model, data)`를 사용하며, 배치별 세부 로직은 `Trainer.fit_epoch`와 그 옆에 정의된 `@d2l.add_to_class` 확장에 구현되어 있습니다. `evaluate_accuracy`는 네 프레임워크 모두에 존재합니다. PyTorch와 JAX는 :numref:`sec_test_models` 에서 `evaluate_accuracy(model, batches)`를 정의하며, MXNet과 TensorFlow 탭은 위 코드의 레거시 `evaluate_accuracy(net, data_iter)`를 유지합니다.

<!--en:756f8ff0-->
[토론](https://d2l.discourse.group/t/36849)

<!--en:7d8a4697-->
유틸리티 함수 및 클래스: `d2l` 패키지의 내부 배관 구조<br>**HyperParameters · plot 및 ProgressBoard · 불확실성 대역 · RL 시드 집계 및 JAX JIT 버킷팅 · FeatureCNN · custom_vjp Embed**

<!--en:ac41e0bf-->
::: {.slide title="d2l 라이브러리의 존재 이유와 빌드 방식"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:ec2b78d6-->
- **숨겨진 마법 배제:** `d2l`의 모든 헬퍼(`plot`, `ProgressBoard`, `Trainer`, `FeatureCNN`, `Embed`)는 `#@save`가 붙은 실행 가능한 노트북 셀에 투명하게 정의된다.

<!--en:12f8cbb3-->
- **자동 추출(`make lib`):** 장별 소스에서 직접 `d2l/torch.py`, `d2l/jax.py`, `d2l/tensorflow.py`, `d2l/mxnet.py`를 생성한다.

<!--en:b8f09b09-->
- **현행 헬퍼 대 레거시 헬퍼:** §{sec_utils}는 핵심 PyTorch/JAX 플롯·RL·비전 유틸리티와 레거시 MXNet/TF 루프(`train_ch6`)를 함께 담는다.

<!--en:5b76091b-->
::: {.slide title="생성자 자동 인트로스펙션: HyperParameters"}

<!--en:c834f204-->
[기반 클래스 원리]{.kicker}

<!--en:ba9c4cc4-->
모든 `d2l.Module`, `d2l.DataModule`, `d2l.Trainer`는 `d2l.HyperParameters`를 상속하므로 하위 클래스에서 반복적인 `self.x = x` 보일러플레이트 없이 생성자 인자를 바인딩한다.

<!--en:82a4415a-->
- **스택 프레임 검사(`inspect.currentframe().f_back`):**
  - `inspect.getargvalues(frame)`으로 호출자 `__init__`의 지역 변수 딕셔너리를 읽는다.
  - `'self'`, `'_'`로 시작하는 비공개 이름, `ignore`에 지정된 이름을 걸러 낸다.
  - 정제된 딕셔너리를 `self.hparams`에 저장하고 `setattr(self, k, v)`로 인스턴스 속성에 바인딩한다.

<!--en:229da384-->
::: {.slide title="출판 품질 플로팅: d2l.plot 및 로그 축 포매팅"}

<!--en:d365bbe0-->
[시각화 기본 도구]{.kicker}

<!--en:e38d1696-->
- **유연한 곡선 정규화(`d2l.plot`):** 공유 `X`를 여러 `Y` 곡선에 브로드캐스트하고, `Y is None`이면 인덱스 x축을 추론하며, 곡선이 5개 이상이면 기본 선 스타일 4종을 `C0`–`C9`에 걸쳐 자동 확장한다.

<!--en:8da75a69-->
- **좁은 구간 로그 눈금(`set_log_ticks`):** 좁은 로그 축에서 눈금 레이블이 하나만 남지 않도록 $\text{hi} < 100 \cdot \text{lo}$ 일 때마다 10배 구간당 **$1, 2, 5$ 위치**에 주 눈금을 배치한다.

<!--en:5a8c1cba-->
::: {.slide title="실시간 스트리밍 곡선: ProgressBoard.show 및 _plot"}

<!--en:df56dac6-->
[훈련 텔레메트리]{.kicker}

<!--en:f7e294a5-->
- **손실 및 정확도 이중 축(`_plot`):** 손실은 왼쪽 축(`ax`)에, `'acc'`로 끝나는 시리즈는 오른쪽 보조 축(`ax.twinx()`)에 그리며 상단 통합 범례를 둔다.

<!--en:b2003c72-->
- **단일 점 마커 및 빌드 게이팅(`show`):** 점이 1개뿐이거나 `val_*`인 시리즈에는 `marker='o'`를 찍고, `D2L_NB_CAPTURE=1`일 때는 중간 재렌더링을 건너뛰어 책 빌드에 최종 프레임만 저장한다.

<!--en:1143ae47-->
::: {.slide title="2차원 최적화 궤적과 이미지·히트맵 격자" only="pytorch,jax"}

<!--en:e3a4d4a8-->
[공간 시각화]{.kicker}

<!--en:2f14ccf6-->
- **`show_trace_2d(f, results)`:** 그레이디언트가 등위집합에 직교해 보이도록 동일 종횡비(`set_aspect('equal')`)로 자동 확장된 $100 \times 100$ 등고선 격자 위에서 `f`를 평가한다.

<!--en:f7f0b5bd-->
- **`show_images` 및 `show_heatmaps`:** `d2l.numpy`로 텐서를 변환하고, 4차원 히트맵 격자 `(rows, cols, H, W)`를 **공유 `Normalize(min, max)` 색상 스케일**과 단일 컬러바(`cbar=True`)에 고정한다.

<!--en:c6e3e1d3-->
::: {.slide title="통계적 불확실성 플롯: plot_intervals" only="pytorch"}

<!--en:23d58a44-->
[신뢰 막대 및 대역]{.kicker}

<!--en:77b9e6e4-->
- **포함 관계 검증 및 두 가지 모드(`kind`):** $\text{lo} \le \text{mean} \le \text{hi}$ 를 검증한 뒤 반투명 `fill_between` 대역(`kind='band'`) 또는 선형·로그 공간에서 수평 오프셋된 오차 막대(`kind='errorbar'`)를 그린다.

<!--en:c44b361c-->
- **기준선 및 보조 추정량:** 점선 `reference` 수평선, 범주형 x축 레이블 자동 회전, 보조 `marks` 덧그리기를 지원한다.

<!--en:1b576db0-->
::: {.slide title="강화 학습 시각화와 다중 시드 집계" only="pytorch,jax"}

<!--en:53350ec9-->
[강화 학습 유틸리티]{.kicker}

<!--en:f17039da-->
- **다중 시드 파이프라인(`run_seeds` $\to$ `on_grid` $\to$ `plot_curves`):** 시드별 실행 $K$ 회를 돌리고 가변 길이 에피소드를 인과적 스무딩과 함께 공통 스텝 격자에 보간해 **시드 중앙값**과 **사분위 범위(IQR, 25–75%)** 또는 **최소–최대** 대역을 그린다.

<!--en:6dab85d5-->
- **분포 및 그리드월드:** `plot_hist`는 수익 히스토그램을 겹쳐 그리고 `show_grid`는 탐욕적 정책 $\pi(s)$ 화살표가 포함된 $V(s)$ 히트맵을 렌더링한다.

<!--en:160241a2-->
::: {.slide title="JAX 강화 학습에서 XLA 재컴파일 폭풍 피하기" only="jax"}

<!--en:9626b84e-->
[JAX JIT 엔지니어링]{.kicker}

<!--en:2b0f28ac-->
- **무재컴파일 NumPy 추론(`forward_np`):** `nnx.Module`을 `(graph, tree)`로 한 번만 분리하고 매 스텝 실시간 `get_raw_value()` 리프를 읽어 온다.

<!--en:393009bd-->
- **2의 거듭제곱 배치 버킷팅(`_bucket`, `padded`):** 가변 에피소드 배치를 이진 float32 `mask`와 함께 $\{64, 128, 256, 512, 1024\}$ 로 제로 패딩하여 **최대 5개의 XLA 커널**만으로 길이 $1\dots 1{,}024$ 의 모든 배치를 처리한다.

<!--en:0280ddcc-->
::: {.slide title="FeatureCNN: CIFAR-10 지각적 이미지 품질 점수" only="pytorch,jax"}

<!--en:c4160b29-->
[생성 모델 평가]{.kicker}

<!--en:870baa3f-->
- **검증된 GPU 데이터셋(`load_cifar10_arrays`):** SHA-1 체크섬을 검증하고 픽셀을 $[-1, 1]$ 로 스케일링해 프레임워크 고유 이미지 레이아웃으로 GPU에 직접 적재한다.

<!--en:331fb100-->
- **128차원 지각 특성(`FeatureCNN`):** 입력을 $32 \times 32$ 로 리사이즈한 뒤 3개의 Conv-BN-ReLU-MaxPool 블록($[32, 64, 128]$)을 거쳐 격리된 로컬 PRNG 스트림과 원사이클 Adam으로 15에포크 훈련한다.

<!--en:f3935fd8-->
::: {.slide title="소규모 어휘 사전을 위한 커스텀 VJP 임베딩 그레이디언트" only="jax"}

<!--en:7b6efe39-->
[GPU 커널 경합 해결]{.kicker}

<!--en:2b8f960b-->
- **원자적 scatter-add 병목:** 바이트·문자 단위 모델($V \le 1{,}024$)에서는 `backward()` 중 수천 개의 `' '`나 `'e'` 토큰이 동일한 임베딩 행에 원자적 덧셈 경합을 일으켜 그레이디언트가 $10\text{--}50\times$ 느려진다.

<!--en:02a0f8cf-->
- **원-핫 GEMM 커스텀 VJP(`d2l.Embed`):** $V \le 1{,}024$ 일 때 원자적 scatter-add를 병렬 밀집 텐서 코어 축약(`einsum`)으로 대체하고, $V > 1{,}024$ 이면 `nnx.Embed`로 자동 전환한다.

<!--en:243bd110-->
::: {.slide title="데이터 캐싱, 시퀀스 마스킹 및 레거시 호환성"}

<!--en:d4ed1d1e-->
[I/O 및 프레임워크 지원]{.kicker}

<!--en:bd9e0394-->
- **원자적 SHA-1 데이터셋 캐시(`download_extract`):** `tempfile.mkstemp`로 스트리밍 다운로드한 뒤 1 MB 단위 SHA-1 청크를 `DATA_HUB`와 대조하고 `os.replace`로 원자적 교체를 수행한 다음 `.extracted` 마커를 남긴다.

<!--en:9a0bc8f2-->
- **마스킹 및 레거시 루프:** `sequence_mask`와 `MaskedSoftmaxCELoss`가 패딩 토큰을 0으로 마스킹하며, 레거시 헬퍼(`train_ch6`, `train_seq2seq`)가 기존 MXNet/TF 탭 호환성을 유지한다.

<!--en:5e0c30b8-->
::: {.slide title="개념 점검: d2l 유틸리티 내부 동작" only="jax"}

<!--en:929b7671-->
[이해도 점검]{.kicker}

<!--en:c15f1f46-->
`d2l` 내부의 시스템 및 수치 기법에 대한 이해를 점검해 보자.

<!--en:0c2f1323-->
1. `d2l.ProgressBoard.show()`는 왜 `os.environ.get('D2L_NB_CAPTURE') == '1'`을 확인하고 `final=False`일 때마다 렌더링을 건너뛰는가?

<!--en:7a4580ad-->
2. JAX 강화 학습에서 에이전트가 길이 $n = 19$, $n = 47$, $n = 58$ 인 연속된 세 에피소드 배치에 `d2l.padded(states, actions, rewards)`를 호출했다. 서로 다른 패딩 배열 형상은 몇 개가 생성되며, 반환된 `mask`를 왜 손실 함수에 넘겨야 하는가?

<!--en:d0f6a0a6-->
3. `d2l.Embed`는 왜 어휘 사전 크기가 $1{,}024$ 를 넘으면 원-핫 행렬 곱셈 대신 표준 scatter-add 기반 `nnx.Embed`로 되돌아가는가?

<!--en:034be31e-->
::: {.slide title="개념 점검: d2l 유틸리티 내부 동작 (계속)" only="jax"}

<!--en:929b7671-2-->
[이해도 점검]{.kicker}

<!--en:557b98b6-->
**정답:**

<!--en:80b52324-->
1. 대화형 실행 중에는 `show(final=False)`가 몇 미니배치마다 실시간 SVG 그림을 갱신하지만, 자동 책 빌드(`D2L_NB_CAPTURE=1`) 중에는 중간 재렌더링을 건너뛰어야 에포크마다 수백 번 matplotlib를 돌리는 비용을 아끼고 저장된 출력에 **보드당 깔끔한 최종 그림 하나만** 남길 수 있다.

<!--en:b4e1bc19-->
2. **단 1개 형상(`size = 64`)만 생성된다.** `_bucket(n) = 1 << max(6, (n - 1).bit_length())`가 모든 $n \in [1, 64]$ 를 $64$ 로 올림하므로 XLA는 갱신 스텝을 **단 한 번만** 컴파일한다. 이진 `mask`(유효 행 $0 \dots n-1$ 은 1, 패딩 행 $n \dots 63$ 은 0)는 제로 패딩된 더미 행들이 배치 평균이나 TD 손실을 오염시키지 못하게 막는다.

<!--en:3fc327ed-->
3. 형상 `(B, T, V)`의 원-핫 텐서 $\mathbf{O}$ 를 실체화하면 $O(BTV)$ 메모리와 $O(BTVd)$ FLOPs가 든다. 원자적 경합이 가장 심한 $V = 256\text{--}1024$ 에서는 저렴하지만, 토큰 빈도도 여러 행으로 분산되는 $V = 32{,}000\text{--}128{,}000$ 에서는 감당할 수 없을 만큼 커진다.

<!--en:6d3f6571-->
::: {.slide title="개념 점검: d2l 유틸리티 내부 동작" except="jax"}

<!--en:929b7671-3-->
[이해도 점검]{.kicker}

<!--en:c15f1f46-2-->
`d2l` 내부의 시스템 및 수치 기법에 대한 이해를 점검해 보자.

<!--en:ea8bb0fd-->
`d2l.ProgressBoard.show()`는 왜 `os.environ.get('D2L_NB_CAPTURE') == '1'`을 확인하고 `final=False`일 때마다 렌더링을 건너뛰는가?

<!--en:b09bdd3e-->
**정답:** 대화형 실행 중에는 `show(final=False)`가 몇 미니배치마다 실시간 SVG 그림을 갱신하지만, 자동 책 빌드(`D2L_NB_CAPTURE=1`) 중에는 중간 재렌더링을 건너뛰어야 에포크마다 수백 번 matplotlib를 돌리는 비용을 아끼고 저장된 출력에 **보드당 깔끔한 최종 그림 하나만** 남길 수 있다.

<!--en:9bf3fd5a-->
::: {.slide title="요약: §{num:sec_utils}절 핵심 유틸리티"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:14d9315f-->
| 분류 | 핵심 심볼(`d2l.*`) | 주요 엔지니어링 메커니즘 |

<!--en:292e2397-->
| **인트로스펙션** | `HyperParameters.save_hyperparameters` | 호출자 스택 프레임 `f_back`을 검사해 `__init__` 인자를 `self.hparams`에 자동 바인딩 |

<!--en:e830811c-->
| **플롯 및 좌표축** | `plot`, `set_axes`, `set_log_ticks`, `ProgressBoard` | SVG 출력, 좁은 구간 $1,2,5$ 로그 눈금, 손실·정확도 이중 축, 빌드 시 프레임 게이팅 |

<!--en:e3cb32ee-->
| **공간 및 구간 시각화** | `show_trace_2d`, `show_images`, `show_heatmaps`, `plot_intervals` | 공유 히트맵 색상 정규화, 적응형 등고선 격자, 로그·선형 오차 막대 및 대역 |

<!--en:7c6a2c5d-->
| **RL 및 JAX JIT** | `run_seeds`, `on_grid`, `plot_curves`, `show_grid`, `forward_np`, `padded` | 다중 시드 중앙값·IQR 대역, 그리드월드 정책 화살표, XLA 재사용을 위한 2의 거듭제곱 배치 버킷팅 |

<!--en:c6bbed7a-->
| **비전 및 NLP** | `FeatureCNN`, `Embed`, `sequence_mask`, `download_extract` | CIFAR-10 지각 특성, `@jax.custom_vjp` 원-핫 임베딩 역전파, 원자적 SHA-1 캐시 |
