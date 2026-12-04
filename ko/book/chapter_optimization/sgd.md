<!--en:8fd1c5f0-->
# 확률적 경사 하강법과 미니배치 경사 하강법

<!--en:f655d9b5-->
:numref:`sec_gd` 에서는 모든 매개변수 업데이트에 목적함수의 정확한 그레이디언트를 사용했으며, 이를 위해서는 매 스텝 전체 학습 세트에 걸쳐 손실을 평가해야 합니다. 딥러닝에서 전체 배치 경사 하강법은 계산 비용 면에서 사실상 불가능합니다. ImageNet의 $1.28$ 백만 장 이미지에서 크기 $256$ 인 미니배치로 ResNet-50을 $90$ 에포크 학습하면 $450{,}000$ 번의 업데이트가 수행되지만 :cite:`Goyal.Dollar.Girshick.ea.2017`, 전체 배치로 $450{,}000$ 스텝을 밟으려면 전체 데이터셋을 $450{,}000$ 번 완주해야 하므로 계산량이 $5{,}000$ 배나 더 듭니다.

<!--en:446ef162-->
그 대신 **확률적 경사 하강법**(stochastic gradient descent, SGD)은 무작위로 추출한 단일 표본이나 $b$ 개의 표본으로 이루어진 작은 **미니배치**(minibatch)에서 그레이디언트를 추정합니다(:numref:`subsec_linear-regression-minibatch-sgd`). 이 추정량은 불편향(unbiased)이며 분산은 $1/b$ 에 비례해 감소하지만, 표본 추출 잡음은 최적화 후반부의 거동을 근본적으로 바꾸어 놓습니다. 고정 학습률 $\eta$ 아래에서 반복해는 점 최소점으로 수렴하지 않고 정상 **잡음 공(noise ball)** 내부에서 요동합니다.

<!--en:a96a3133-->
이 절에서는 그레이디언트 잡음을 불균일한 곡률과 결합합니다. :numref:`sec_optimization-intro` 의 2차원 계곡을 사용하여 각 곡률 방향을 따른 고정 스텝 SGD의 정상 분산을 유도하고, 그로부터 얻어지는 초과 손실(excess loss) 예측을 실제 회귀 데이터셋에서 검증하며, 비복원 추출과 하드웨어 병렬성이 미니배치 선택을 어떻게 형성하는지 살펴본 뒤 학습률 감쇠(:numref:`sec_scheduler`)와 모멘텀(:numref:`sec_momentum`)의 동기를 제시합니다.

<!--en:726e1d90-->
## 확률적 경사 하강법

<!--en:09ceefe5-->
### 표본 추출 그레이디언트와 계곡

<!--en:70986b6a-->
$n$ 개의 학습 표본에 대한 경험적 위험 $f(\mathbf{x}) = \frac{1}{n} \sum_{i=1}^n f_i(\mathbf{x})$ 에서 정확한 그레이디언트는 표본별 그레이디언트의 평균입니다.

<!--en:8670e650-->
단일 표본 SGD는 매 스텝 인덱스 $i \in \{1, \ldots, n\}$ 을 균일 무작위로 추출하여 다음과 같이 업데이트합니다.

<!--en:6acd284e-->
$\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \nabla f(\mathbf{x})$ 이므로 확률적 그레이디언트는 $\nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x}) + \boldsymbol{\xi}$ 로 분해할 수 있으며, 여기서 그레이디언트 잡음 $\boldsymbol{\xi}$ 의 평균은 0입니다.

<!--en:baf9cd19-->
$\boldsymbol{\xi}$ 가 곡률과 어떻게 상호작용하는지 확인하기 위해, 먼저 두 그레이디언트 좌표에 독립적인 영평균 단위분산 가우시안 잡음을 더하는 `sgd_2d`를 정의합니다.

<!--en:48ddbe2b-->
그런 다음 $(-5, -2)$ 에서 $\eta = 0.1$ 로 계곡 $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$(:numref:`sec_optimization-intro`) 위에서 `sgd_2d`를 $300$ 스텝 실행합니다.

<!--en:445a78a4-->
처음 $\sim 100$ 스텝 동안은 결정론적 그레이디언트가 지배하여 반복해가 원점에 다가갑니다. 일단 원점 근처에 이르면 $\|\nabla f(\mathbf{x})\|$ 는 작아지는 반면 잡음 진폭은 일정하게 유지되므로, 반복해는 완만한 축 $x_1$ 을 따라 길게 늘어진 구름 안에 갇힙니다.

<!--en:1f96e2a1-->
### 잡음 공

<!--en:53bc1bf4-->
이 구름의 크기는 해석적으로 계산할 수 있습니다. 곡률이 $\lambda > 0$ 이고 분산이 $\sigma^2$ 인 독립 영평균 그레이디언트 잡음 $\xi_t$ 가 작용하는 고유벡터 방향에서 단일 SGD 스텝은 다음과 같이 진화합니다.

<!--en:270b04d1-->
양변을 제곱하고 기댓값을 취하면($\mathbb{E}[x_t \xi_t] = 0$ 이용) 2차 모멘트 점화식을 얻습니다.

<!--en:1bbcbfde-->
안정적인 임의의 스텝 크기 $0 < \eta < 2/\lambda$ 에서 평균 $\mathbb{E}[x_t]$ 는 0으로 감쇠하고, 2차 모멘트는 결정론적 수축과 잡음 주입이 균형을 이루는 $\mathbb{E}[x_\infty^2] = (1 - \eta\lambda)^2 \mathbb{E}[x_\infty^2] + \eta^2 \sigma^2$ 의 정상 분산으로 수렴합니다.

<!--en:c8f86ee2-->
:eqref:`eq_sgd-noise-ball` 의 결과는 **잡음 공**(noise ball)의 특성을 규정합니다(전체 유한 시간 궤적은 :numref:`subsec_mdl-stochastic-gradients` 에서 유도합니다).

<!--en:d5b94bb6-->
1. **안정성 상한 유지**: $\eta \to 2/\lambda$ 로 갈수록 분모 $(2 - \eta\lambda) \to 0$ 이 되어 분산이 발산합니다.

<!--en:130b7049-->
2. **곡률에 대한 반비례 스케일링**: 정상 분산은 곡률 $\lambda$ 에 반비례합니다. $\sigma^2 = 1$, $\eta = 0.1$ 인 계곡에서 정상 분산은 완만한 좌표 $x_1$ 방향이 $0.1 / (0.2 \times 1.98) \approx 0.2525$($\text{std} \approx 0.50$)이고 가파른 좌표 $x_2$ 방향이 $0.1 / (4 \times 1.6) \approx 0.0156$($\text{std} \approx 0.125$)입니다. 즉, 완만한 방향은 이중고를 겪습니다. 과도기에는 느리게 수렴하고 정상 상태에서는 넓게 요동합니다.

<!--en:fc91a634-->
3. **스텝 크기에 대한 선형 스케일링**: $\eta\lambda \ll 1$ 일 때 학습률 $\eta$ 를 절반으로 줄이면 모든 방향의 정상 분산도 절반으로 줄어들며, 이는 $10{,}000$ 개의 독립 궤적을 시뮬레이션하여 확인할 수 있습니다.

<!--en:0affc5da-->
### 감소하는 학습률

<!--en:0ee29bdd-->
고정 스텝 SGD는 근본적인 상충 관계에 직면합니다. 학습률 $\eta$ 를 줄이면 잡음 공은 $\propto \eta$ 로 줄어들지만 스텝당 수축률 $\eta\lambda$ 가 작아져 초기 수렴이 느려집니다. 잡음 바닥을 제거하려면 시간에 따라 학습률 $\eta_t$ 를 감쇠시켜야 합니다. :citet:`Robbins.Monro.1951` 연구진은 유계된 그레이디언트 분산을 갖는 매끄러운 강볼록 목적함수에서 스텝 크기가 다음 조건을 만족하면 SGD가 정확한 최소화점으로 수렴함을 확립했습니다.

<!--en:8f847d8f-->
첫 번째 조건은 누적 스텝 예산이 무한하여 임의의 초기화로부터 최적점에 도달할 수 있도록 보장하며, 두 번째 조건은 누적 주입 잡음 분산 $\propto \sum_t \eta_t^2$ 이 유한하게 유지되도록 보장합니다. $c > 1/(2\lambda_{\min})$ 인 다항식 스케줄 $\eta_t = c / (t + t_0)$ 는 두 조건을 모두 만족하며 기대 제곱 오차를 $\mathbb{E}[\|\mathbf{x}_t - \mathbf{x}^\star\|^2] = O(1/t)$ 속도로 줄입니다(:numref:`subsec_mdl-step-size-decay`, :exref:`ex_sgd-one-over-t` 참조). $T$ 스텝의 고정 학습 예산 아래에서 실전 딥러닝은 점근적인 $1/t$ 스케줄 대신 코사인, 선형, 또는 웜업–안정–감쇠 스케줄을 사용합니다(:numref:`sec_scheduler`).

<!--en:a300530f-->
## 미니배치

<!--en:1232eb14-->
### 그레이디언트 분산과 배치 크기

<!--en:d3b8bee2-->
미니배치 SGD는 단일 표본 대신 $b$ 개의 표본으로 이루어진 무작위 부분집합 $\mathcal{B}_t$ 에 걸쳐 그레이디언트를 평균 냅니다.

<!--en:179c1b29-->
표본별 그레이디언트 공분산 행렬을 $\boldsymbol{\Sigma}(\mathbf{x}) = \mathbb{E}_i\big[(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))^\top\big]$ 라 하면, 대각합 $\operatorname{tr}\boldsymbol{\Sigma} = \mathbb{E}_i\|\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2$ 은 총 표본별 그레이디언트 분산이 됩니다. 복원 추출로 독립 추출한 $b$ 개의 표본에 대해 평균을 취하면 공분산이 $b$ 로 나누어집니다.

<!--en:cddb18dc-->
:eqref:`eq_sgd-noise-ball` 에 $\sigma^2 \leftarrow \sigma^2 / b$ 를 대입하면 곡률 $\lambda$ 방향의 미니배치 정상 분산을 얻습니다.

<!--en:7feea5a7-->
작은 스텝 영역 $\eta\lambda \ll 1$ 에서 학습률과 배치 크기는 오직 비율 **$\eta / b$**를 통해서만 정상 잡음 공을 지배합니다. 즉, 배치 크기 $b$ 를 두 배로 키우는 것은 학습률 $\eta$ 를 절반으로 줄이는 것과 잡음 바닥에 정확히 동일한 효과를 냅니다.

<!--en:480d07a3-->
### 실제 데이터에서의 초과 손실

<!--en:b3dd1a58-->
잡음 공 내부의 요동은 학습 손실을 최솟값 $f(\mathbf{x}^\star)$ 보다 얼마나 높일까요? 헤세 행렬 $\mathbf{H}$ 의 $k$ 번째 고유벡터(고윳값 $\lambda_k$, 표본별 그레이디언트 분산 $\sigma_k^2$) 방향에서 분산이 $v_k \approx \frac{\eta \sigma_k^2}{2 \lambda_k b}$ 인 정상 변위는 기대 이차 손실에 $\frac{1}{2}\lambda_k v_k$ 만큼 기여합니다.

<!--en:6c3053f2-->
여기서 곡률 $\lambda_k$ 가 정확히 상쇄됨에 주목해 보십시오. 완만한 방향은 더 넓은 반경($\propto 1/\lambda_k$)에 걸쳐 요동하지만, 완만한 방향의 단위 변위가 손실을 높이는 정도는 그만큼 더 작습니다($\propto \lambda_k$). 직교하는 $d$ 개의 고유벡터 전체에 대해 합산하면($\sum_{k=1}^d \sigma_k^2 = \operatorname{tr}\boldsymbol{\Sigma}$) 정상 **초과 손실**(excess loss)을 얻습니다.

<!--en:9671d8be-->
NASA 에어포일 자체 소음 회귀 데이터셋(표준화된 특성 $5$ 개와 표준화된 음압 타깃 $1$ 개를 가진 풍동 측정치 $n = 1{,}500$ 개)에서 :eqref:`eq_sgd-excess-loss` 의 예측을 검증해 봅시다.

<!--en:ff97bc25-->
제곱 손실을 사용하는 선형 회귀(편향을 상수 특성에 대한 $6$ 번째 가중치로 표현)에서는 정확한 헤세 행렬 $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$, 닫힌 형식 최소화점 $\mathbf{w}^\star$, 최대 곡률 $L = \lambda_{\max}(\mathbf{H}) \approx 2.10$, 표본별 그레이디언트 분산 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) \approx 3.24$ 를 직접 계산할 수 있습니다.

<!--en:db43ec2e-->
이 예측치와 경험적 초과 손실을 비교하기 위해 `sgd_runs`는 복원 추출 미니배치 SGD 궤적 `num_runs=400`개를 벡터화하여 시뮬레이션하고, `excess_loss`는 $\frac{1}{2}(\mathbf{w} - \mathbf{w}^\star)^\top \mathbf{H} (\mathbf{w} - \mathbf{w}^\star)$ 를 계산합니다.

<!--en:e0c003da-->
배치 크기 $b = 10$ 으로 $\mathbf{w}^\star$ 에서 출발하여 $\eta \in \{0.05, 0.025\}$ 에서 세 번째 에포크($150$ 스텝) 동안의 `excess_loss` 평균을 구해 $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$ 와 비교합니다.

<!--en:836db8ca-->
$b = 10$ 에서 측정된 초과 손실($\eta = 0.05$ 에서 약 $0.004$, $\eta = 0.025$ 에서 약 $0.002$)은 예측치 $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$ 와 밀접하게 일치합니다. 한편 모델이 모든 학습 표본을 정확히 피팅할 만큼 충분한 용량을 가져 모든 $i$ 에 대해 $\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$ 이 되는 **보간 영역**(interpolating regime)에서는 어떤 일이 일어나는지 주목해 보십시오. 이 극한에서는 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$ 이므로 반복해가 $\mathbf{x}^\star$ 에 다가갈수록 잡음 공이 사라지며, 고정 스텝 SGD도 기하급수적으로 정확한 최소화점에 수렴합니다. 여러 에포크 동안 학습되는 과매개변수화 분류기는 이 보간 영역에 가까워지는 반면, 거대 말뭉치를 단일 패스로 학습하는 대규모 언어 모델은 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) > 0$ 인 잡음 제한 영역(noise-limited regime)에 머뭅니다.

<!--en:197bb3a8-->
### 비복원 추출

<!--en:48966da6-->
실무의 데이터 로더는 미니배치를 복원 추출로 독립 추출하지 않고, 매 에포크 시작 시 데이터셋을 무작위로 섞은 뒤 크기 $b$ 인 서로소 미니배치들로 분할합니다. 크기 $n$ 인 유한 모집단에서 $b$ 개의 서로 다른 표본을 비복원 추출하면 표본별 그레이디언트 오차 사이에 음의 상관관계가 생겨($\sum_{i=1}^n (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})) = \mathbf{0}$ 이므로), 미니배치 그레이디언트 분산 :eqref:`eq_sgd-variance` 에 유한 모집단 보정 계수가 곱해집니다(:exref:`ex_sgd-finite-population` 참조).

<!--en:d40c0ffd-->
$b \ll n$ 일 때($1{,}500$ 개 중 $10$ 개) 이 계수는 1에 매우 가깝고($0.994$), $b = n$ 일 때는 전체 배치 경사 하강법에서 요구되는 대로 분산이 0이 됩니다. 또한 한 에포크 전체에 걸쳐 무작위 재셔플링(random reshuffling)을 수행하면 에포크 내 $n/b$ 개 스텝의 미니배치 그레이디언트 오차가 1차 항에서 서로 상쇄되므로, 작은 학습률에서는 복원 추출보다 더 작은 정상 오차를 달성합니다 :cite:`Mishchenko.Khaled.Richtarik.2020`.

<!--en:beedd71c-->
### 배치 크기와 하드웨어 처리량

<!--en:9ac2de5a-->
$\eta\lambda \ll 1$ 이고 $\eta / b$ 를 일정하게 유지하면, 크기 $b$ 인 미니배치에서 학습률 $\eta$ 로 한 스텝을 밟는 것은 $(1 - \eta\lambda / b)^b \approx 1 - \eta\lambda$ 이므로 기대 오차를 $(1 - \eta\lambda)$ 배 수축시키고 학습률 $\eta / b$ 인 단일 표본 스텝 $b$ 번과 동일한 잡음 공에 도달합니다. 순수하게 표본별 그레이디언트 평가 횟수로만 따지면 이 선형 영역 안에서 $b$ 를 키우는 것은 학습을 빠르게 하지도 느리게 하지도 않습니다.

<!--en:d3283d1c-->
미니배치를 필수적으로 만드는 요인은 **하드웨어 상각**(hardware amortization)입니다. 매 매개변수 업데이트에는 $b$ 와 무관한 고정 Python 디스패치 및 커널 실행 오버헤드가 수반되며, 벡터 프로세서(CPU 및 GPU)는 모델 가중치를 메모리에서 한 번만 읽어 오는 동안 $b$ 개의 표본을 병렬로 평가합니다(:numref:`chap_performance`). 에어포일 데이터셋에서 에포크당 실제 소요 시간(wall-clock time)과 처리된 표본 수 대비 손실을 함께 벤치마킹하기 위해, `train_sgd`는 $\mathbf{w} = \mathbf{0}$ 에서 선형 회귀 미니배치 SGD를 실행하여 매 업데이트 후의 전체 데이터셋 손실과 에포크당 초 단위 시간을 반환합니다.

<!--en:6ab9e743-->
이제 고정 비율 $\eta / b = 0.005$ 에서 $b \in \{1, 10, 100\}$ 에 대해 `train_sgd`를 실행하고, 전체 배치 경사 하강법($\eta = 0.9 < 2/L \approx 0.95$ 에서의 $b = 1{,}500$)과 함께 비교합니다.

<!--en:70bea9ba-->
처리된 총 표본 수($b \times \text{updates}$)에 대해 학습 손실을 그리면 네 배치 크기의 표본 효율성을 한눈에 겹쳐 비교할 수 있습니다.

<!--en:3d53bde8-->
$b = 100$ 개 표본에 대한 업데이트 한 번은 $b = 1$ 에 대한 업데이트 한 번과 실제 소요 시간이 거의 같으므로, $b = 100$ 에포크는 처리된 표본당 정확히 동일한 손실 곡선을 따라가면서도 약 $50\text{--}100\times$ 더 빠릅니다. 또한 선형 스케일링 $\eta \propto b$ 가 어디서 무너지는지도 주목해 보십시오. $\eta / b = 0.005$ 를 유지하면 $b = 100$ 에서 학습률이 $\eta = 0.5$ 까지 올라가 $\eta L = 0.5 \times 2.10 = 1.05$ 가 더 이상 $2$ 에 비해 작지 않게 되며(:eqref:`eq_sgd-noise-ball` 의 분모 $(2 - \eta\lambda)^{-1}$ 을 부풀림), $b \approx 190$ 을 넘어서는 배치 크기는 안정성 상한 $\eta < 2/L \approx 0.95$ 를 위반합니다. 이 임계 배치 크기 전이는 :numref:`sec_batch_size` 에서 체계적으로 분석합니다.

<!--en:30ac03ff-->
## 요약

<!--en:73a77c60-->
미니배치 SGD는 $b$ 개의 표본에서 그레이디언트를 추정하여 표본 추출 분산을 $\operatorname{tr}(\boldsymbol{\Sigma})/b$(비복원 추출 시 $(n-b)/(n-1)$ 배)로 줄이는 동시에 스텝당 디스패치 및 메모리 대역폭 비용을 미니배치 전체에 상각합니다. 고정 학습률 $\eta$ 아래에서 반복해는 곡률 $\lambda$ 방향의 좌표 분산이 $\frac{\eta\sigma^2}{b\lambda(2 - \eta\lambda)} \approx \frac{\eta\sigma^2}{2\lambda b}$ 인 정상 **잡음 공**으로 수렴하며, 가장 완만한 방향에서 가장 넓게 퍼집니다. 모든 모드에 걸쳐 이차 손실 기여도를 합산하면 $\lambda$ 가 상쇄되어 기대 정상 **초과 손실** $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ 가 남으며, 이는 모델이 최적점에서 모든 학습 표본을 완벽히 보간할 때만 사라집니다. $\eta L \ll 1$ 인 동안에는 표본당 과도 전진량과 정상 잡음 바닥 모두 오직 비율 $\eta/b$ 를 통해서만 $\eta$ 와 $b$ 에 의존하다가, $\eta \propto b$ 로 $b$ 를 계속 키워 결정론적 곡률 상한 $\eta < 2/L$ 에 다가가면 이 선형 관계가 깨집니다.

<!--en:2294243a-->
## 연습 문제

<!--en:62bf73a2-->
1. **무작위 데이터셋으로서의 잡음**. 단위분산 가우시안 그레이디언트 잡음을 가진 $f(\mathbf{x}) = 0.1 x_1^2 + 2x_2^2$ 위의 `sgd_2d`가 $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{C})$ 를 따르는 $f(\mathbf{x}, \mathbf{w}) = 0.1 (x_1 - w_1)^2 + 2 (x_2 - w_2)^2$ 에서의 단일 표본 SGD와 동치임을 보이고 공분산 $\mathbf{C}$ 를 구하십시오.
   :exlabel:`ex_sgd-noise-dataset`

<!--en:7a1d1555-->
1. [code] **$1/t$ 스케줄의 상수**. ● 분산이 $\sigma^2$ 인 그레이디언트 잡음과 학습률 $\eta_t = c / (t + t_0)$ 아래에 있는 곡률 $\lambda$ 의 1차원 이차함수에 대해 다음을 수행하십시오.
   :exlabel:`ex_sgd-one-over-t`
    1. $e_t = \mathbb{E}[x_t^2]$ 에 대한 정확한 점화식을 쓰고 점근 가정해(ansatz) $e_t \approx A/t$ 를 대입하여, $c > 1/(2\lambda)$ 일 때 $A = c^2 \sigma^2 / (2 c \lambda - 1)$ 임을 보이십시오. 어떤 $c$ 값이 $A$ 를 최소화합니까?
    1. $\lambda = 0.2, \sigma = 1$ 에서 $e_0 = 25$, $t_0 = 20$, $c \in \{1, 2.5, 5, 10\}$ 으로 $t = 10^6$ 까지 $e_t$ 의 결정론적 점화식을 반복 계산하여 로그–로그 축에 $t\,e_t$ 대 $t$ 를 그리고, 왜 단일 상수 $c$ 가 $\lambda_1 = 0.2$ 와 $\lambda_2 = 4$ 모두에 동시에 최적일 수 없는지 설명하십시오.

<!--en:f290484c-->
1. [code] **유한 모집단 계수와 재셔플링**.
    1. $\mathbf{e}_i = \nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})$ 라 두십시오. $\sum_{i=1}^n \mathbf{e}_i = \mathbf{0}$ 을 사용하여 $\mathbb{E}_{i \neq j}[\mathbf{e}_i^\top \mathbf{e}_j] = -\operatorname{tr}\boldsymbol{\Sigma}/(n - 1)$ 임을 보이고 :eqref:`eq_sgd-finite-population` 의 결과를 유도하십시오. 에어포일 데이터셋의 표본별 그레이디언트 `G`에서 복원 추출과 비복원 추출로 뽑은 $b \in \{10, 100, 500, 1000\}$ 에 대해 이 공식을 실험적으로 검증하십시오.
       :exlabel:`ex_sgd-finite-population`
    1. :exref:`ex_sgd-noise-dataset` 의 분포에서 $n = 100$ 개의 벡터 $\mathbf{w}_i$ 를 추출하고 $\eta \in \{0.1, 0.01\}$ 에서 복원 추출과 에포크별 재셔플링의 20에포크 SGD 궤적을 비교하십시오.
       :exlabel:`ex_sgd-reshuffling`

<!--en:2ed4333a-->
1. [code] **학습 중 그레이디언트 분산의 변화**. ●
   :exlabel:`ex_sgd-variance-training`
    1. 에어포일 선형 모델에서 $\mathbf{w} = \mathbf{0}$ 일 때와 $\mathbf{w} = \mathbf{w}^\star$ 일 때의 $\operatorname{tr}\boldsymbol{\Sigma}$ 를 비교하십시오.
    1. 에어포일 데이터에서 2층 ReLU MLP(은닉 유닛 $64$ 개)를 $10$ 에포크($b = 10, \eta = 0.05$) 동안 학습시키고, 초기화 시점과 학습 이후의 $\operatorname{tr}\boldsymbol{\Sigma}$(`W1`, `b1`, `W2`, `b2`별로 분해)를 비교하십시오.

<!--en:9477e62a-->
1. [code] **배치 크기와 학습률 스케일링**. ● 에어포일 선형 회귀 모델에서 $b = 10$ 일 때 $\eta = 0.05$ 로 고정하고, 선형 스케일링($\eta \propto b$)과 제곱근 스케일링($\eta \propto \sqrt{b}$) 아래에서 $b \in \{1, 10, 100, 1500\}$ 을 테스트하십시오. $L = 2.10$ 을 사용하여 어떤 설정이 발산하는지 설명하고, :eqref:`eq_sgd-noise-ball` 의 공식을 사용해 `H`의 고유벡터 $6$ 개 전체에 걸친 정확한 정상 초과 손실을 계산하여 왜 $b = 100, \eta = 0.5$ 가 $b = 10, \eta = 0.05$ 보다 약간 더 높은 바닥을 갖는지 설명하십시오.
   :exlabel:`ex_sgd-batch-lr`

<!--en:4f71e3ad-->
[토론](https://d2l.discourse.group/t/497)

<!--en:57b439c6-->
[토론](https://d2l.discourse.group/t/1067)

<!--en:b0d9b1a2-->
확률적 경사 하강법과 미니배치 경사 하강법<br>**표본 추출 그레이디언트 · 정상 잡음 공 · Robbins–Monro 감쇠 · 미니배치 분산 · 초과 손실 · 하드웨어 처리량**

<!--en:f7d80d4e-->
::: {.slide title="전체 배치 경사 하강법이 비현실적인 이유"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:ecfa25ed-->
- **전체 배치 비용 폭발**: ImageNet($n = 1.28\text{M}$)에서 $450{,}000$ 번의 업데이트마다 $\nabla f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x})$ 를 평가하려면 데이터셋 전체를 $450{,}000$ 번 순회해야 합니다($b = 256$ 으로 $90$ 에포크 학습할 때보다 연산량이 $5{,}000\times$ 많음).

<!--en:62baf0b6-->
- **미니배치 효율성**($b = 256$): 스텝당 $1/5{,}000$ 의 비용으로 내리막 방향을 추정합니다.

<!--en:bb8d9199-->
- **근본적인 상충 관계**: $b \ll n$ 개의 표본을 추출하면 고정 학습률 반복해를 정상 잡음 공 안에 가두는 **그레이디언트 잡음**이 주입됩니다.

<!--en:4d9a9224-->
::: {.slide title="불편향 표본 그레이디언트와 잡음 분해"}

<!--en:46ec1b9c-->
[확률적 그레이디언트]{.kicker}

<!--en:b20edfdf-->
- **불편향 추정량**: $i \sim \text{Uniform}\{1, \ldots, n\}$ 을 추출하면 $\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \nabla f(\mathbf{x})$ 가 성립합니다.

<!--en:4961d2a9-->
- **신호 대 잡음 분해**:
  $$\nabla f_i(\mathbf{x}_t) = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t, \qquad \mathbb{E}[\boldsymbol{\xi}_t \mid \mathbf{x}_t] = \mathbf{0}$$

<!--en:36725e0a-->
- **$\mathbf{x}^\star$ 에서도 사라지지 않는 잡음**: $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ 인 곳에서도 표본들끼리 의견이 엇갈리면 개별 그레이디언트 $\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$ 이므로 고정 학습률 반복해를 $\mathbf{x}^\star$ 밖으로 끊임없이 밀어냅니다.

<!--en:9e8359a3-->
::: {.slide title="계곡에서의 SGD: 과도 하강에서 잡음 구름까지"}

<!--en:b6f5ea38-->
[계곡 시뮬레이션]{.kicker}

<!--en:d2043201-->
- 계곡 $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$($\lambda_1 = 0.2, \lambda_2 = 4.0$)에 독립 단위분산 가우시안 잡음 $\xi_1, \xi_2 \sim \mathcal{N}(0, 1)$ 을 더하고 $\eta = 0.1$ 로 $300$ 스텝 실행하면 두 단계가 나타납니다.
  1. **과도 단계(1–100스텝)**: 결정론적 그레이디언트 $\|\nabla f(\mathbf{x})\|$ 가 $\boldsymbol{\xi}$ 를 압도하여 반복해를 $(-5, -2)$ 에서 $(0, 0)$ 쪽으로 몰아갑니다.
  2. **정상 단계(100스텝 이후)**: 원점 부근에서 $\|\nabla f(\mathbf{x})\|$ 가 잡음 수준으로 줄어들어 반복해가 완만한 축 $x_1$ 방향으로 길게 늘어진 구름에 갇힙니다.

<!--en:267e1984-->
::: {.slide title="잡음 공의 정상 분산 유도하기"}

<!--en:d187213b-->
[2차 모멘트 점화식]{.kicker}

<!--en:8dfc6501-->
- **1차원 잡음 진화**($x_{t+1} = (1 - \eta\lambda)x_t - \eta\xi_t$): 양변을 제곱하고 기댓값을 취하면($\mathbb{E}[x_t\xi_t] = 0$) 결정론적 수축과 잡음 주입이 분리됩니다.
  $$\mathbb{E}\big[x_{t+1}^2\big] = (1 - \eta\lambda)^2\,\mathbb{E}\big[x_t^2\big] + \eta^2 \sigma^2$$

<!--en:d0335cd1-->
- **정상 균형**($0 < \eta < 2/\lambda$): $\mathbb{E}[x_{t+1}^2] = \mathbb{E}[x_t^2] = \mathbb{E}[x_\infty^2]$ 로 두면 **잡음 공**을 얻습니다.
  $$\mathbb{E}\big[x_\infty^2\big] = \frac{\eta\,\sigma^2}{\lambda\,(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{2\lambda}$$

<!--en:0f26254b-->
::: {.slide title="정상 잡음 공을 지배하는 세 가지 법칙"}

<!--en:f3086122-->
[기하학적 해석]{.kicker}

<!--en:ebec19d4-->
- **1. 안정성 상한 유지**: $\eta \to 2/\lambda$ 로 갈수록 $(2 - \eta\lambda) \to 0$ 이 되어 결정론적 한계(계곡에서는 $\eta < 0.5$)에서 분산이 폭주합니다.

<!--en:df1a209b-->
- **2. 곡률 반비례 스케일링**($\propto 1/\lambda$): 완만한 방향은 과도 감쇠($\eta\lambda$)도 느리고 정상 요동도 더 넓습니다($\lambda_1 = 0.2$ 방향 분산이 $\lambda_2 = 4.0$ 보다 $16\times$ 큼).

<!--en:48aa7909-->
- **3. 선형 $\eta/b$ 스케일링**: $\eta\lambda \ll 1$ 일 때 정상 분산은 $\frac{\eta\sigma^2}{2\lambda b}$ 에 비례하므로 $\eta$ 를 반으로 줄이거나 $b$ 를 두 배로 늘리면 잡음 공이 절반으로 줄어듭니다.

<!--en:bfa50525-->
::: {.slide title="10,000회 시뮬레이션으로 검증한 잡음 공 공식"}

<!--en:63718f6d-->
[실험적 검증]{.kicker}

<!--en:2c6eef42-->
- 계곡($\lambda_1 = 0.2, \lambda_2 = 4.0, \sigma^2 = 1$)에서 $\eta = 0.1$ 과 $\eta = 0.05$ 로 $10{,}000$ 개의 독립 SGD 궤적을 $2{,}000$ 스텝 시뮬레이션하면:
  - $\eta = 0.1$: 측정된 분산이 $\frac{\eta}{\lambda(2-\eta\lambda)} = (0.2525, 0.0156)$ 과 $1\%$ 이내로 일치합니다.
  - $\eta = 0.05$: 완만한 방향의 분산은 $0.1256$ 으로 절반이 되고, 가파른 방향의 분산은 $2 - \eta\lambda_2$ 가 $1.6 \to 1.8$ 로 커지면서 절반보다 약간 더 줄어듭니다($0.0156 \to 0.0069$).

<!--en:b85b14de-->
::: {.slide title="잡음 바닥 제거하기: Robbins–Monro 조건"}

<!--en:1ce1ae4f-->
[감쇠하는 스텝 크기]{.kicker}

<!--en:ca14110b-->
- 잡음 아래에서 정확한 수렴 $\mathbf{x}_t \to \mathbf{x}^\star$ 를 보장하는 **Robbins–Monro 조건(1951)**:
  $$\sum_{t=1}^{\infty} \eta_t = \infty \qquad \text{and} \qquad \sum_{t=1}^{\infty} \eta_t^2 < \infty$$

<!--en:95f182c6-->
- **무한 이동 예산**($\sum \eta_t = \infty$): 임의의 초기화로부터 $\mathbf{x}^\star$ 에 도달함을 보장합니다(조기에 동결되는 기하 감쇠 $\eta_0\gamma^t$ 는 이를 위반함).

<!--en:fc1a40a4-->
- **유한 누적 잡음**($\sum \eta_t^2 < \infty$): 꼬리 분산을 0으로 수축시킵니다($O(1/t)$ MSE 감쇠를 갖는 $\eta_t = \frac{c}{t+t_0}$ 가 이를 달성함).

<!--en:f20670c4-->
::: {.slide title="미니배치 평균화와 1/b 분산 감소 법칙"}

<!--en:9c96161c-->
[미니배치 SGD]{.kicker}

<!--en:198e994a-->
미니배치 SGD는 스텝 $t$ 에서 추출한 $b$ 개의 표본 $\mathcal{B}_t$ 에 걸쳐 그레이디언트를 평균합니다.

<!--en:147ba75f-->
- **표본별 그레이디언트 공분산**: 총 분산이 $\operatorname{tr}\boldsymbol{\Sigma} = \mathbb{E}_i\|\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2$ 인 $\boldsymbol{\Sigma}(\mathbf{x}) = \mathbb{E}_i\big[(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))^\top\big]$ 를 정의합니다.

<!--en:9688de18-->
- **$1/b$ 분산 스케일링**: 복원 추출한 $b$ 개의 독립 표본에 대해 공분산은 $b$ 로 나누어집니다.
  $$\mathbb{E}\big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}_t)}{b}$$

<!--en:d8e155e8-->
- **$\eta / b$ 잡음 공 불변성**: 잡음 공 공식에 $\sigma^2 \leftarrow \sigma^2 / b$ 를 대입하면 $\eta\lambda \ll 1$ 일 때 $\mathbb{E}[x_\infty^2] \approx \frac{\eta}{b}\cdot\frac{\sigma^2}{2\lambda}$ 가 됩니다. 즉, **$b$ 를 두 배로 늘리고 $\eta$ 를 반으로 줄여도 정상 잡음 공은 정확히 동일합니다**.

<!--en:87dbd50d-->
::: {.slide title="정상 초과 손실: 곡률이 상쇄되는 이유"}

<!--en:423e5cf1-->
[학습이 멈추는 지점]{.kicker}

<!--en:7f25f273-->
- **좌표 분산 vs. 손실 곡률**: 고유벡터 $k$(곡률 $\lambda_k$, 잡음 분산 $\sigma_k^2$) 방향의 정상 매개변수 분산은 $v_k \approx \frac{\eta\sigma_k^2}{2\lambda_k b}$ 입니다.

<!--en:50224b03-->
- **정확한 $\lambda_k$ 상쇄**: 이차 손실에서 $\frac{1}{2}\lambda_k$ 를 곱하면 모든 모드에서 $\lambda_k$ 가 상쇄되어 $\frac{1}{2}\lambda_k v_k = \frac{\eta\sigma_k^2}{4b}$ 가 됩니다.

<!--en:015bf6a1-->
- **곡률 무관 총 초과 손실**: $d$ 개 모드 전체를 합산하면($\sum_k \sigma_k^2 = \operatorname{tr}\boldsymbol{\Sigma}$) 다음을 얻습니다.
  $$\mathbb{E}\big[f(\mathbf{x}_\infty)\big] - f(\mathbf{x}^\star) \approx \frac{\eta\,\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$$

<!--en:ffc1f205-->
::: {.slide title="NASA 에어포일 데이터셋에서 초과 손실 검증하기"}

<!--en:c4757c7b-->
[정확한 데이터 측정]{.kicker}

<!--en:c6d27dc6-->
- 표준화된 NASA 에어포일 자체 소음 데이터셋(풍동 표본 $n = 1{,}500$ 개, 특성 $5$ 개 $+ 1$ 편향 $= 6$ 가중치)에서 제곱 손실 선형 회귀는 닫힌 형식의 정확한 헤세 행렬과 최소화점 $\mathbf{w}^\star$ 를 가집니다.
  $$\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$$

<!--en:df5be1be-->
- 최대 고윳값은 $L = \lambda_{\max}(\mathbf{H}) \approx 2.10$ 이며, $\mathbf{w}^\star$ 에서 $1{,}500$ 개의 표본별 그레이디언트 $\mathbf{g}_i = (\mathbf{x}_i^\top\mathbf{w}^\star - y_i)\mathbf{x}_i$ 를 모두 계산하면 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) \approx 3.24$ 가 됩니다.

<!--en:4d263c37-->
::: {.slide title="측정된 초과 손실과 η tr Σ / (4b)의 일치"}

<!--en:1915288f-->
[이론 vs. 실험]{.kicker}

<!--en:42cb59b7-->
- $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) = 3.24$, 배치 크기 $b = 10$ 에서 공식이 예측하는 초과 손실은 다음과 같습니다.
  - $\eta = 0.05$: $f(\mathbf{w}^\star) \approx 0.242$ 위로 $\frac{0.05 \times 3.24}{4 \times 10} \approx 0.0041$.
  - $\eta = 0.025$: $\frac{0.025 \times 3.24}{4 \times 10} \approx 0.0020$.

<!--en:6ae7b80d-->
- 세 번째 에포크 동안 $400$ 개의 독립 미니배치 SGD 실행을 평균 내면 $2 \times 10^{-4}$ 이내로 일치함이 확인됩니다.

<!--en:c57986b6-->
::: {.slide title="보간 영역 vs. 잡음 제한 영역"}

<!--en:e1123082-->
[잡음 공은 언제 사라질까요?]{.kicker}

<!--en:85d7b249-->
초과 손실 공식 $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ 는 $\mathbf{x}^\star$ 에서 표본들이 일치하는지 여부에 따라 근본적으로 다른 두 학습 영역을 드러냅니다.

<!--en:bf8da6ba-->
| 학습 영역 | $\mathbf{x}^\star$ 에서의 표본별 그레이디언트 | 잡음 대각합 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ | 고정 학습률 SGD 거동 | 딥러닝 사례 |

<!--en:6dc0a6f1-->
| **과소매개변수화 / 잡음 레이블 영역** | 표본 간 불일치($\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$, 오직 $\frac{1}{n}\sum_i \nabla f_i(\mathbf{x}^\star) = \mathbf{0}$) | $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) > 0$ | 초과 손실 $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ 에서 정체; **학습률 감쇠 $\eta_t \to 0$ 필수** | 에어포일 회귀; 거대 말뭉치에서의 단일 패스 LLM 사전학습 |

<!--en:e7b9fa1b-->
| **보간 영역** | 모델이 모든 학습 표본을 정확히 피팅(모든 $i$ 에 대해 $\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$) | $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$ | $\mathbf{x}_t \to \mathbf{x}^\star$ 에 따라 잡음 공이 자동 수축; **기하급수적 수렴** | 다중 에포크 동안 손실 0까지 학습된 과매개변수화 분류기 |

<!--en:a7f174fd-->
::: {.slide title="비복원 추출과 무작위 재셔플링"}

<!--en:dfb30e84-->
[실무 데이터 로더]{.kicker}

<!--en:ac1fa555-->
실제 데이터 로더는 복원 추출을 하지 않고, 매 에포크 $n$ 개 표본을 무작위로 섞은 뒤 크기 $b$ 인 서로소 미니배치로 잘라 씁니다.

<!--en:e094aaa5-->
- **유한 모집단 분산 보정**: $n$ 개의 표본별 그레이디언트 오차 합이 0이므로($\sum_{i=1}^n (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})) = \mathbf{0}$), 미니배치 안의 서로 다른 표본들은 미세한 음의 상관관계($\mathbb{E}_{i \neq j}[\mathbf{e}_i^\top \mathbf{e}_j] = -\frac{\operatorname{tr}\boldsymbol{\Sigma}}{n-1}$)를 가져 분산이 다음과 같이 스케일링됩니다.
  $$\mathbb{E}\big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}\cdot\frac{n - b}{n - 1}$$

<!--en:db5bdb52-->
- **극한 확인**: $b = 10, n = 1{,}500$ 에서는 계수가 $0.994 \approx 1$ 이고, $b = n$ 에서는 전체 배치 경사 하강법과 같이 분산이 $0$ 으로 사라집니다.

<!--en:107558b7-->
- **에포크 단위 상쇄**: $n/b$ 스텝의 전체 패스 한 번 동안 무작위 재셔플링은 1차 그레이디언트 오차의 에포크 합을 0으로 강제하여 작은 $\eta$ 에서 정상 잡음 공을 한층 더 줄여 줍니다(Mishchenko et al., 2020).

<!--en:d3382b4a-->
::: {.slide title="하드웨어 상각: 표본 100개의 비용이 표본 1개와 같은 이유"}

<!--en:c3911eda-->
[처리량 벤치마크]{.kicker}

<!--en:90a213a1-->
- 모든 옵티마이저 업데이트는 $b$ 와 무관하게 고정된 Python 디스패치, 자동미분 그래프, 커널 실행 오버헤드 및 가중치 메모리 읽기 비용을 지불합니다.

<!--en:af3a9895-->
- $1{,}500$ 개 표본의 에어포일 데이터셋에서 $\eta / b = 0.005$ 를 고정할 때:
  - $b = 1$($1{,}500$ 회 업데이트/에포크)과 $b = 100$($15$ 회 업데이트/에포크) 모두 *업데이트당* 약 1밀리초가 걸리므로, $b = 100$ 이 **에포크당 $50\text{--}100\times$ 더 빠릅니다**.

<!--en:7298dff2-->
::: {.slide title="표본 효율성과 선형 스케일링 η ∝ b의 붕괴 지점"}

<!--en:f1f4a44f-->
[표본당 전진량]{.kicker}

<!--en:ac28137c-->
- **작은 배치 곡선들이 겹치는 이유**: 고정된 $\eta / b = 0.005$ 와 $\eta\lambda \ll 1$ 에서 학습률 $\eta/b$ 인 스텝 $b$ 번은 $(1 - \eta\lambda/b)^b \approx 1 - \eta\lambda$ 만큼 수축하므로 처리된 표본당 크기 $\eta$ 인 한 스텝과 일치합니다.

<!--en:bc88d1be-->
- **곡률 상한 $2/L$ 부근에서의 붕괴**:
  - $b = 100$ 에서는 $\eta = 0.5$ 가 되어 $\eta L = 0.5 \times 2.10 = 1.05$ 가 잡음 공 분모 $(2 - \eta L)^{-1}$ 을 부풀리며 마지막 에포크 손실을 살짝 높입니다($0.246$ 대비 $0.248$).
  - $b_{\max} = \frac{2/L}{0.005} \approx 190$ 을 넘으면 선형 스케일링이 $\eta < 2/L \approx 0.95$ 를 위반하여 발산합니다.

<!--en:de4be7ab-->
::: {.slide title="개념 점검: 잡음 공, 초과 손실 및 배치 크기"}

<!--en:929b7671-->
[개념 점검]{.kicker}

<!--en:fdbfa154-->
각 미니배치 SGD 시나리오의 결과를 계산해 보십시오.

<!--en:31577dd3-->
1. **배치 크기 4배 확대**: 작은 스텝 영역($\eta\lambda \ll 1$)에서 $\eta$ 를 고정한 채 배치 크기를 $b = 16$ 에서 $b = 64$ 로 늘리면 정상 초과 손실은 몇 배로 변합니까? $\eta$ 도 함께 $4\times$ 키우면 어떻게 됩니까?

<!--en:f0898de7-->
2. **비등방성 잡음 공 vs. 등방성 초과 손실**: 동일한 그레이디언트 잡음 분산 $\sigma_1^2 = \sigma_2^2 = 1$ 을 갖는 계곡($\lambda_1 = 0.2, \lambda_2 = 4.0$)에서 작은 $\eta$ 에 대한 정상 좌표 분산의 비율 $\mathbb{E}[x_{\infty,1}^2] / \mathbb{E}[x_{\infty,2}^2]$ 과 초과 손실 기여도의 비율은 각각 얼마입니까?

<!--en:9fba46c1-->
3. **선형 스케일링 상한**: 손실 곡면의 최대 곡률이 $L = 5.0$ 이고 $b = 8$ 에서 $\eta = 0.02$($\eta/b = 0.0025$)로 튜닝했다면, 선형 스케일링 $\eta = 0.0025\,b$ 는 어떤 배치 크기 $b$ 에서 결정론적 안정성 한계 $2/L$ 에 도달합니까?

<!--en:7715016c-->
::: {.slide title="개념 점검: 잡음 공, 초과 손실 및 배치 크기 (정답)"}

<!--en:929b7671-2-->
[개념 점검]{.kicker}

<!--en:557b98b6-->
**정답:**

<!--en:3122394b-->
1. $\eta$ 를 고정하면 초과 손실 $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$ 가 **$4\times$ 감소**합니다. $\eta$ 도 $4\times$ 로 키우면 $\eta / b$ 가 일정하게 유지되어 초과 손실은 **변하지 않습니다**(대신 $4\times$ 적은 업데이트 만에 바닥에 도달함).

<!--en:e619d524-->
2. 좌표 분산은 $1/\lambda$ 에 비례하므로 $x_1$ 방향이 $\mathbb{E}[x_{\infty,1}^2]/\mathbb{E}[x_{\infty,2}^2] \approx 4.0 / 0.2 =$ **$20\times$ 더 넓지만**, 초과 손실 $\frac{1}{2}\lambda_k \mathbb{E}[x_{\infty,k}^2] \approx \frac{\eta\sigma_k^2}{4b}$ 에서는 $\lambda_k$ 가 상쇄되어 두 축이 **동일하게($1:1$) 기여**합니다.

<!--en:4cecfc85-->
3. 안정성 한계는 $2/L = 2/5.0 = 0.4$ 이며, 선형 스케일링은 **$b = 0.4 / 0.0025 = 160$ 개 표본**에서 이 한계에 도달합니다.

<!--en:faf2dff9-->
::: {.slide title="요약: 확률적 경사 하강법과 미니배치 경사 하강법"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:65666ad7-->
| 물리량 / 법칙 | 수학적 공식 | 스케일링 의존성 | 실무적 함의 |

<!--en:c779ed4a-->
| **미니배치 그레이디언트 분산** | $\mathbb{E}\|\mathbf{g}_t - \nabla f\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}\frac{n-b}{n-1}$ | 분산 $\propto 1/b$; 표준편차 $\propto 1/\sqrt{b}$ | $100\times$ 큰 배치는 그레이디언트 오차 표준편차를 $10\times$ 줄임 |

<!--en:190a72fa-->
| **정상 잡음 공** | $\mathbb{E}[x_\infty^2] = \frac{\eta\sigma^2}{b\lambda(2 - \eta\lambda)} \approx \frac{\eta\sigma^2}{2\lambda b}$ | 비율 $\eta/b$ 에 비례하고 곡률 $\lambda$ 에 반비례 | 완만한 방향이 가장 넓은 매개변수 반경에 걸쳐 요동함 |

<!--en:4f616e47-->
| **정상 초과 손실** | $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ | 곡률 $\lambda_k$ 상쇄; $\eta/b$ 및 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ 에 비례 | 보간 모델($\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)=0$)에서만 소멸; 그 외엔 LR 감쇠 필수 |

<!--en:fb727913-->
| **Robbins–Monro 조건** | $\sum_t \eta_t = \infty,\; \sum_t \eta_t^2 < \infty$ | $\eta_t = c/(t+t_0)$ 일 때 $\mathbb{E}\|\mathbf{x}_t - \mathbf{x}^\star\|^2 = O(1/t)$ | 무한 이동 예산 + 유한 누적 잡음 분산 |

<!--en:1bb7e23e-->
| **선형 스케일링 영역** | $\eta L \ll 2$ 일 때 $\eta(b) \propto b$ | 고정 $\eta/b$ 에서 표본당 전진량과 잡음 바닥이 동일 | $b_{\text{crit}}$(§{sec_batch_size})까지 병렬 하드웨어에 스텝 오버헤드를 상각 |
