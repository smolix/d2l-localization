<!--en:216c2dac-->
# 선형 회귀의 간결한 구현

<!--en:3cb13709-->
:numref:`sec_linear_scratch` 에서는 매개변수 할당, 아핀 순전파, 제곱 손실, 역방향 모드 미분, 미니배치 제너레이터, SGD 갱신 스텝에 이르기까지 선형 회귀의 모든 구성 요소를 원시 텐서로부터 직접 구축했습니다. 이어서 :numref:`sec_oo-design` 에서는 이 구성 요소들을 재사용 가능한 기반 클래스(`d2l.Module`, `d2l.DataModule`, `d2l.Trainer`)로 정리하고, `trainer.fit(model, data)`로 훈련한 `LinearRegressionScratch`가 벤치마크 결과를 그대로 재현함을 확인했습니다.

<!--en:491c2121-->
매개변수가 3개뿐인 선형 모델에서는 원시 매개변수 텐서와 갱신 규칙을 손수 작성하고 검증하는 일이 간단했지만, ResNet-50(:numref:`sec_resnet` 참조)이나 GPT(:numref:`sec_gpt` 참조) 같은 현대 아키텍처는 수십 개의 층에 걸친 수백만~수십억 개의 매개변수를 다루며 상태를 유지하는 적응형 옵티마이저로 훈련합니다. 따라서 PyTorch :cite:`Paszke.Gross.Massa.ea.2019`, JAX :cite:`Frostig.Johnson.Leary.2018` (Flax 및 Optax 포함), TensorFlow :cite:`Abadi.Barham.Chen.ea.2016`, MXNet :cite:`Chen.Li.Li.ea.2015` 등의 딥러닝 프레임워크는 하드웨어에 최적화된 층, 수치적으로 검증된 손실 연산, 표준 옵티마이저를 기본으로 제공합니다. 이 절에서는 이러한 고수준 구성 요소를 `d2l.Module`과 `d2l.Trainer`에 끼워 넣어 선형 회귀를 얼마나 간결하게 표현할 수 있는지 살펴봅니다.

<!--en:4d13c0fd-->
## 완전 연결 층

<!--en:64f7f409-->
간결한 구현에서는 서브클래스 `LinearRegression(d2l.Module)`이 출력 유닛이 하나인 프레임워크 내장 완전 연결 층 하나를 감싸며, 가중치는 $\mathcal{N}(0, 0.01^2)$ 에서 초기화하고 편향은 0으로 설정합니다.

<!--en:a8c98ebc-->
PyTorch의 `nn.LazyLinear(1)`은 생성 시점에 출력 차원만 요구하며 첫 번째 순전파에서 입력 특성 수 $d$ 를 자동으로 추론합니다.

<!--en:e7a2cb3c-->
마찬가지로 Gluon의 `nn.Dense(1)`도 첫 번째 미니배치가 통과할 때 입력 차원을 지연 추론합니다.

<!--en:39b2baee-->
Keras의 `layers.Dense(1)` 역시 첫 호출 시 입력 폭을 지연 추론합니다.

<!--en:510d8f4e-->
Flax NNX 층은 생성 시점에 매개변수를 즉시 할당하므로 `nnx.Linear`에는 입력 차원(`num_inputs`, 여기서는 `2`로 설정)과 출력 차원(`1`)을 둘 다 전달합니다.

<!--en:0877220c-->
`LinearRegression`에서는 `forward`조차 따로 정의할 필요가 없습니다. `self.net(X)`에 곧바로 위임하는 :numref:`sec_oo-design` 의 `Module.forward`를 그대로 상속받기 때문입니다.

<!--en:6f5e4337-->
## 손실 함수

<!--en:94bd9db2-->
$(\hat{y} - y)^2 / 2$ 를 직접 작성하는 대신 `loss`를 프레임워크 내장 평균 제곱 오차 연산에 위임합니다. 표준 평균 제곱 오차에는 스크래치 손실에 있었던 계수 $\frac{1}{2}$ 이 없으므로 스크래치 손실값의 두 배가 되며, $\sigma^2 / 2$ 대신 $\sigma^2 = 10^{-4}$ 에서 수렴합니다.

<!--en:0d66f2a1-->
MXNet의 `gluon.loss.L2Loss`에는 이미 계수 $\frac{1}{2}$ 이 포함되어 있으므로 표준 평균 제곱 오차와 맞추기 위해 $2$ 를 곱합니다.

<!--en:8aa0af9a-->
## 옵티마이저

<!--en:73e27925-->
마찬가지로 `configure_optimizers`는 모듈에 등록된 매개변수들과 학습률 `self.lr`에 연결된 프레임워크 내장 미니배치 SGD 옵티마이저를 반환합니다:

<!--en:ae027837-->
## 프레임워크 구성 요소로 훈련하기

<!--en:a5c1ad1c-->
`LinearRegression` 정의가 끝났으므로 훈련 과정은 데이터 모듈, 모델(두 배가 된 MSE 그레이디언트를 상쇄하기 위해 스크래치 학습률 $\eta = 0.03$ 의 절반인 $\eta = 0.015$ 로 설정), `d2l.Trainer(max_epochs=10)`를 인스턴스화한 뒤 `trainer.fit(model, data)`를 호출하는 것으로 끝납니다:

<!--en:0e49b824-->
최종 검증 손실은 처음부터 구현했던 결과와 마찬가지로 이론적 잡음 하한 $\sigma^2 = 10^{-4}$ 의 약 $3\%$ 이내에 안착합니다. 프레임워크 층에서 학습된 가중치 텐서와 편향을 추출하는 작은 보조 메서드 `get_w_b`를 추가하여 $(\mathbf{w}^*, b^*)$ 와 직접 비교해 봅시다:

<!--en:89073002-->
이번에도 $\hat{\mathbf{w}}$ 와 $\hat{b}$ 의 오차는 약 0.001 이내에 머물며 스크래치 실행과 일치합니다. 층을 누가 작성했든 지배적인 오차 원인($1{,}000$ 개 표본에 걸친 레이블 잡음과 $10$ 에포크 후 남은 최적화 거리)은 똑같기 때문입니다.

<!--en:632d52e1-->
지난 세 절에 걸친 모든 검증은 정답 매개변수를 알고 있다는 전제에 기대었지만, 실제 데이터셋에서는 그러한 호사를 누릴 수 없습니다. 이어지는 :numref:`sec_generalization_basics` 에서는 오직 홀드아웃 데이터만으로 모델을 평가하는 방법을 다룹니다.

<!--en:30ac03ff-->
## 요약

<!--en:5350d0e0-->
프레임워크의 고수준 API를 사용하면 선형 회귀는 `loss`를 내장 평균 제곱 오차에 위임하고 `configure_optimizers`를 내장 SGD에 위임하는 `d2l.Module` 서브클래스 안의 단일 밀집층으로 압축됩니다. 표준 평균 제곱 오차는 스크래치 목적 함수의 계수 $\frac{1}{2}$ 을 생략하므로 손실값($\sigma^2 = 10^{-4}$ 에 안착)과 그레이디언트가 모두 두 배가 되며, 따라서 학습률을 $\eta = 0.015$ 로 절반 줄이면 스크래치 구현과 동일한 매개변수 갱신이 재현됩니다. `LinearRegression`이 `d2l.Module` 계약을 만족하므로 데이터 파이프라인이나 훈련 루프를 한 줄도 고치지 않고 `d2l.Trainer`로 곧바로 적합할 수 있습니다.

<!--en:2294243a-->
## 연습 문제

<!--en:762c1537-->
1. [code] **편향이 없는 층**. 편향이 없는 층(모든 프레임워크의 밀집층에는 편향을 끄는 인자가 있습니다)으로 `LinearRegression`을 구성하고 이 절과 동일하게 훈련하십시오.
    1. 훈련하기 전에 :numref:`sec_linear_scratch` 의 기대 제곱 오차 공식을 이용해(평균 제곱 오차의 계수 $2$ 를 고려하여) 검증 손실이 어느 값에서 평탄해질지 예측한 뒤 확인하십시오.
    1. 가중치가 어떤 값으로 수렴하고 $\mathbf{w}^*$ 로부터 얼마나 떨어진 곳에서 멈출지 예측하십시오. 특성들의 평균이 0이므로 누락된 편향은 가중치에 표준 편차 $b^* = 4.2$ 인 레이블 잡음처럼 작용하여 :numref:`subsec_synthetic-regression-data-recovery` 의 추정 오차와 미니배치 SGD의 잡음 공(:numref:`sec_linear_regression` 참조) 양쪽에 모두 들어갑니다. 예측치를 훈련된 가중치의 실제 오차와 비교하십시오.
   :exlabel:`ex_linear-regression-concise-no-bias`

<!--en:ca87da4a-->
1. [code] **다중 출력**. `LinearRegression` 안의 층 출력 폭을 1에서 2로 변경하십시오. `data`를 생성한 뒤 직접 고른 생성 매개변수와 동일한 크기의 잡음을 사용해 `data.X`로부터 계산한 두 번째 레이블 열 $y_2 = \mathbf{x}^\top \mathbf{w}_2^* + b_2^* + \epsilon_2$ 를 `data.y`에 덧붙이십시오.
    1. 두 출력에 대해 합산한 제곱 손실이 출력마다 하나씩인 두 개의 독립적인 선형 회귀로 분리됨을 보이십시오. 이로부터 한 출력에 대해 학습된 매개변수는 다른 출력의 레이블에 의존하지 않음을 도출하십시오.
    1. 프레임워크의 손실 함수는 미니배치 $\mathcal{B}$ 의 표본 수뿐만 아니라 $|\mathcal{B}| \times 2$ 오차 행렬의 모든 원소에 대해 평균을 냅니다. 단일 출력 모델과 비교해 각 출력 매개변수의 그레이디언트가 몇 분의 일로 줄어드는지, 그리고 단일 출력 훈련 실행을 재현하려면 어떤 학습률을 써야 하는지 서술하십시오. 동일한 초기 매개변수와 동일한 미니배치에서 두 모델을 훈련해 이를 확인하십시오.

<!--en:7929096a-->
1. [code] **특성 스케일과 스텝 크기**. `data`를 구성한 뒤 `data.y`는 그대로 둔 채 `data.X`의 첫 번째 열에 100을 곱하여 해당 특성의 생성 가중치가 $0.02$ 가 되도록 만드십시오. :exref:`ex_linear-regression-scratch-stability` 에서 보았듯이 $\eta$ 가 손실 헤세 행렬 $\mathbf{H}$ 의 최대 고윳값 $\mu_{\max}$ 에 대해 $2/\mu_{\max}$ 를 초과하면 경사 하강법은 발산합니다.
    1. `LinearRegression.loss`에 대한 $\mathbf{H}$ 를 구하고 재스케일링 전후의 고윳값들을 추정하십시오.
    1. 재스케일링 전후에 훈련이 발산하지 않는 최대 학습률을 각각 예측하고, 그 주변 학습률들로 훈련하여 두 예측을 확인하십시오.
    1. 새로운 한계 바로 아래의 학습률에서 두 번째 가중치의 오차를 100분의 1로 줄이는 데 몇 번의 갱신이 필요한지 예측하고 실제 측정치와 비교하십시오. 그런 다음 :numref:`sec_pandas` 에서처럼 재스케일링된 특성을 표준화하고 `lr=0.015`가 다시 잘 작동함을 보이십시오.

<!--en:532140ec-->
1. [code] **최적화 오차 대 추정 오차**. ● `num_train`을 $5, 50, 500, 5{,}000$ 으로 각각 설정하고 `batch_size=min(32, num_train)`으로 둔 `SyntheticRegressionData`에서 `lr=0.015`, `max_epochs=10`으로 `LinearRegression`을 훈련하십시오. 각 실행마다 훈련된 가중치와 `data.w`에 저장된 생성 가중치 $\mathbf{w}^*$ 사이의 거리 $\|\hat{\mathbf{w}} - \mathbf{w}^*\|_2$ 를, 복원 절(:numref:`subsec_synthetic-regression-data-recovery` 참조)의 방식으로 같은 훈련 데이터에서 계산한 최소제곱 해의 거리와 비교하십시오.
    1. 각 실행에서의 매개변수 갱신 횟수를 세고 각 `num_train`에서 두 오차의 비율이 그렇게 나타나는 이유를 설명하십시오.
    1. `num_train=5` 실행이 최소제곱 해 오차의 두 배 이내로 들어오기까지 걸리는 에포크 수를 구하십시오.

<!--en:0b6a5df3-->
[토론](https://d2l.discourse.group/t/44)

<!--en:7b39ab9d-->
[토론](https://d2l.discourse.group/t/45)

<!--en:08464b8d-->
[토론](https://d2l.discourse.group/t/204)

<!--en:f95ef81b-->
[토론](https://d2l.discourse.group/t/17977)

<!--en:cbdf3032-->
선형 회귀의 간결한 구현<br>
**프레임워크 층 · 지연 형상 추론 · MSE 손실 스케일링 · 내장 옵티마이저 · Trainer 재사용**

<!--en:94d766df-->
::: {.slide title="왜 스크래치 코드에서 간결한 프레임워크 API로 전환하는가?"}

<!--en:7b7950ad-->
[심층 신경망으로의 확장]{.kicker}

<!--en:63979fb0-->
- **하드웨어 최적화 층**: 수동 `w, b` 할당과 `matmul(X, w) + b`를 프레임워크의 단일 밀집층으로 대체한다.

<!--en:58ce7236-->
- **검증된 손실 및 옵티마이저**: 수동 `squared_loss`와 매개변수 루프를 프레임워크 내장 MSE와 `SGD`로 대체한다.

<!--en:ec52a503-->
- **Trainer 수정 불필요**: 객체 지향 설계 절의 `SyntheticRegressionData`와 `d2l.Trainer`를 그대로 재사용한다.

<!--en:e139fa15-->
::: {.slide title="간결한 모델: 단일 완전 연결 층" except="jax"}

<!--en:352e813a-->
[프레임워크 층 API]{.kicker}

<!--en:eb94e965-->
- **상속된 `forward`와 지연 형상 추론**: `d2l.Module.forward(X)`는 `self.net(X)`에 곧바로 위임하며, 프레임워크 밀집층은 첫 미니배치에서 입력 차원 $d = 2$ 를 자동으로 추론한다.

<!--en:8eac08be-->
::: {.slide title="간결한 모델: 단일 완전 연결 층" only="jax"}

<!--en:352e813a-2-->
[프레임워크 층 API]{.kicker}

<!--en:ea7a10ee-->
- **상속된 `forward`와 즉시 형상 지정**: `d2l.Module.forward(X)`는 `self.net(X)`에 곧바로 위임하며, `nnx.Linear`는 생성 시 매개변수를 할당하므로 입력 차원 $d = 2$ 를 명시적으로 전달한다.

<!--en:1b8d75bb-->
::: {.slide title="매개변수 초기화: 작은 가우스 가중치와 0 편향" only="pytorch"}

<!--en:eb1bfb15-->
[가중치 및 편향 초기화]{.kicker}

<!--en:ba3aa3e2-->
- **지연 층(`LazyLinear`)**: 더미 호출 `model(data.X[:1])`로 형상을 실체화한 뒤 가중치에 `normal_(0, 0.01)`, 편향에 `zeros_`를 적용한다.

<!--en:e2c9a444-->
::: {.slide title="매개변수 초기화: 작은 가우스 가중치와 0 편향" only="tensorflow"}

<!--en:eb1bfb15-2-->
[가중치 및 편향 초기화]{.kicker}

<!--en:003ab0e4-->
- **지연 초기화기(`Dense`)**: 생성 시 `RandomNormal(stddev=0.01)`을 지정하면 첫 미니배치에서 가중치가 실체화되고 편향은 0에서 시작한다.

<!--en:3c42279e-->
::: {.slide title="매개변수 초기화: 작은 가우스 가중치와 0 편향" only="mxnet"}

<!--en:eb1bfb15-3-->
[가중치 및 편향 초기화]{.kicker}

<!--en:f11542b9-->
- **지연 초기화기(`Dense`)**: 생성 시 `init.Normal(0.01)`을 지정하면 첫 미니배치에서 가중치가 실체화되고 편향은 0에서 시작한다.

<!--en:58574123-->
::: {.slide title="매개변수 초기화: 작은 가우스 가중치와 0 편향" only="jax"}

<!--en:eb1bfb15-4-->
[가중치 및 편향 초기화]{.kicker}

<!--en:b35203da-->
- **즉시 할당 층(`nnx.Linear`)**: 생성 시 `num_inputs=2`, `kernel_init=normal(0.01)`, `rngs`로 배열을 바로 할당하며 편향은 0에서 시작한다.

<!--en:3ea06a6a-->
::: {.slide title="프레임워크 MSE 손실과 학습률 절반 축소"}

<!--en:1f879c30-->
[손실 스케일링과 하이퍼파라미터 결합]{.kicker}

<!--en:131b0402-->
- **왜 $\eta$ 를 $0.03$ 에서 $0.015$ 로 줄이는가**: 표준 프레임워크 MSE는 계수 $\frac{1}{2}$ 을 생략하므로 손실값(하한 $\sigma^2 = 10^{-4}$)과 그레이디언트($2\mathbf{g}$)가 모두 2배가 된다. $\eta = 0.015$ 로 줄이면 $-\eta(2\mathbf{g}) = -0.03\mathbf{g}$ 가 되어 스크래치 스텝과 정확히 일치한다.

<!--en:bae01c36-->
::: {.slide title="프레임워크 내장 옵티마이저 설정하기"}

<!--en:291636bc-->
[옵티마이저 추상화]{.kicker}

<!--en:02937ffb-->
- **자동 매개변수 탐색**: 프레임워크가 모듈 트리를 순회해 등록된 모든 매개변수를 수집하므로 옵티마이저에 텐서 리스트를 수동으로 전달할 필요가 없다.

<!--en:aa09aa3b-->
::: {.slide title="프레임워크 구성 요소를 이용한 훈련과 매개변수 복원"}

<!--en:ad59a9d8-->
[종단간 간결 실행]{.kicker}

<!--en:1ec8b0dd-->
`d2l.Trainer(max_epochs=10)`로 `LinearRegression(lr=0.015)`를 적합하면 에포크당 $7\times$ 수렴 속도와 약 $10^{-3}$ 이내의 매개변수 복원이 그대로 재현된다:

<!--en:32f65357-->
- **$\sigma^2 = 10^{-4}$ 하한**: 프레임워크 MSE는 계수 $\frac{1}{2}$ 을 생략하므로 손실이 $\sigma^2 = 10^{-4}$ 에 안착한다(그 제곱근 $\sqrt{10^{-4}} = 0.01 = \sigma$ 은 레이블 단위의 제곱평균제곱근 예측 오차).

<!--en:e16d0b29-->
::: {.slide title="학습된 층 매개변수 추출 및 검증"}

<!--en:7d61e8cc-->
[프레임워크 층 가중치 점검]{.kicker}

<!--en:5f696322-->
- **정답과의 일치**: 가중치와 편향 모두 $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ 의 몇 배 이내로 $(\mathbf{w}^*, b^*)$ 와 일치한다.

<!--en:482f8a71-->
::: {.slide title="3단계 추상화: 스크래치 → 객체 지향 스크래치 → 간결한 구현"}

<!--en:8ec5c9f8-->
[이 장의 단계별 구성]{.kicker}

<!--en:431354f0-->
- **기본 함수**: 원시 텐서 `w, b`, 수동 `linreg` 및 `squared_loss`, 수동 역전파, 단일 패스 `minibatches` 제너레이터

<!--en:34d4069e-->
- **객체 지향 스크래치(`LinearRegressionScratch`)**: 원시 텐서와 커스텀 `SGD(lr=0.03)`를 `d2l.Module`에 감싸 `SyntheticRegressionData`와 `d2l.Trainer`로 훈련

<!--en:8e0b237b-->
- **간결한 구현(`LinearRegression`)**: `DataModule`과 `Trainer`는 그대로 두고 프레임워크 밀집층, 내장 MSE, 내장 `SGD(lr=0.015)`로 교체

<!--en:f0188e78-->
::: {.slide title="개념 확인: 손실 스케일링, 편향 생략 및 다중 출력"}

<!--en:929b7671-->
[이해도 점검]{.kicker}

<!--en:8a6cd163-->
다음 세 질문으로 프레임워크 층과 손실 관례에 대한 이해도를 점검해 보라:

<!--en:8873dcbc-->
1. **간결한 구현의 손실이 2배 높게 수렴하는 이유**: 완전히 같은 합성 데이터 생성기를 썼는데 스크래치 실행은 $5 \times 10^{-5}$ 부근에 안착한 반면 간결한 실행은 왜 $10^{-4}$ 부근에 안착하는가?

<!--en:3086bcab-->
2. **편향 생략(`bias=False`)**: 이 데이터셋($b^* = 4.2$, 평균이 0인 특성 $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$)에서 `LinearRegression`의 편향을 끄면 검증 MSE는 어느 값에 안착하는가?

<!--en:4fd74cfa-->
3. **2출력 MSE 스케일링**: `LinearRegression`이 $1$ 개 대신 $2$ 개의 출력을 예측하면 프레임워크 MSE는 잔차 행렬의 $2|\mathcal{B}|$ 개 원소 전체에 대해 평균을 낸다. 이때 각 출력의 그레이디언트와 동등한 학습률은 어떻게 변하는가?

<!--en:557b98b6-->
**정답**:

<!--en:468759fe-->
1. 프레임워크 MSE는 계수 $\frac{1}{2}$ 없이 $\frac{1}{|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ 을 계산하므로 참 매개변수에서의 기댓값이 $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$ 대신 $\mathbb{E}[\epsilon^2] = \sigma^2 = (0.01)^2 = 10^{-4}$ 이 된다.

<!--en:11312eaf-->
2. $\mathbb{E}[\mathbf{x}] = \mathbf{0}$ 이므로 가중치는 여전히 $\mathbf{w}^* = (2, -3.4)^\top$ 근처로 수렴하지만 모델링되지 않은 절편 $b^* = 4.2$ 가 모든 잔차에 남아 MSE 하한을 $(b^*)^2 + \sigma^2 = 4.2^2 + 10^{-4} \approx 17.64$ 로 끌어올린다.

<!--en:83067e78-->
3. $|\mathcal{B}|$ 대신 $2|\mathcal{B}|$ 로 나누므로 각 출력 매개변수에 대한 그레이디언트가 절반으로 줄어들며, 따라서 학습률을 $\eta = 0.03$ 으로 2배 키우면 단일 출력 스텝 크기가 복원된다.

<!--en:ba43a2dd-->
::: {.slide title="요약 및 핵심 정리"}

<!--en:d018528e-->
[요약]{.kicker}

<!--en:f6e8f2c0-->
| 구성 요소 | 처음부터 구현 | 간결한 프레임워크 구현 | 핵심 불변 조건 / 시사점 |

<!--en:a6b92315-->
| **모델 및 매개변수** | `LinearRegressionScratch` (`self.w`, `self.b`) | `LinearRegression` (프레임워크 밀집층) | `Module.forward(X) -> self.net(X)` 상속 |

<!--en:ddcf88cc-->
| **손실 함수** | $\frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ | 내장 MSE | 계수 생략($1/2 \implies$ 손실과 그레이디언트가 $2\times$ 커짐) |

<!--en:8b6518eb-->
| **옵티마이저 및 스텝 크기** | 커스텀 `SGD`, $\eta = 0.03$ | 내장 `SGD`, $\eta = 0.015$ | $\eta$ 를 절반으로 줄여 동일한 갱신량 $-\eta\nabla L$ 보존 |

<!--en:91431fa0-->
| **잡음 하한 및 복원** | 하한 $\sigma^2/2 = 5 \times 10^{-5}$ | 하한 $\sigma^2 = 10^{-4}$ ($\sqrt{\text{MSE}} = \sigma = 0.01$) | 둘 다 $\sim 3\sigma/\sqrt{n} \approx 10^{-3}$ 이내로 $(\mathbf{w}^*, b^*)$ 복원 |
