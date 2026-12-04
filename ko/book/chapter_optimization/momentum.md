<!--en:69ea020b-->
# 모멘텀

<!--en:8604647f-->
:numref:`sec_gd` 에서는 기본 경사 하강법이 왜 불량 조건의 계곡에서 고전하는지 살펴보았습니다. 가장 가파른 곡률 $\lambda_{\max}$ 가 안정성 상한 $\eta < 2/\lambda_{\max}$ 를 부과하므로, 가장 완만한 방향 $\lambda_{\min}$ 은 스텝당 기껏해야 $O(1/\kappa)$ 만큼만 수축합니다(여기서 $\kappa = \lambda_{\max}/\lambda_{\min}$ 는 조건수). 기본 경사 하강법이 느린 이유는 매 스텝이 순간 그레이디언트 $\mathbf{g}_t$ 하나에만 의존하기 때문입니다. 하지만 최근 그레이디언트들의 이력에는 분명한 기하학적 정보가 담겨 있습니다. 계곡 바닥을 따라서는 연속된 그레이디언트들이 일관되게 같은 방향을 가리키는 반면, 가파른 벽을 가로질러서는 반복해가 양옆으로 지나쳐 흔들리면서 부호가 교대로 뒤집힙니다.

<!--en:06950f0c-->
:citet:`Polyak.1964` 에서는 완만한 방향을 따른 지속적인 성분은 누적되고 가파른 방향을 가로지르는 진동 성분은 상쇄되도록, 과거 그레이디언트들의 지수 가중합인 **속도**(velocity)를 따라 스텝을 밟는 기법을 제안했습니다. 마찰을 이기며 골짜기를 굴러 내려가는 무거운 공에 비유되는 **헤비볼 모멘텀**(heavy-ball momentum)은 매개변수당 속도 버퍼 하나만 추가로 저장하는 대가로 이차 그릇에서의 최악 반복 횟수를 $O(\kappa)$ 에서 $O(\sqrt{\kappa})$ 로 줄여 줍니다.

<!--en:36e5beac-->
이 절에서는 속도 점화식, 유효 스텝 크기 및 기억 시간 척도, 그리고 임계 감쇠를 통한 $\sqrt{\kappa}$ 가속 법칙을 분석합니다. 이어서 전체 배치 소프트맥스 회귀와 `FashionCNN` 미니배치 학습에서 모멘텀을 검증하고, 네스테로프 선행(look-ahead) 모멘텀을 소개한 뒤 $\beta$ 와 $\eta$ 를 튜닝하는 실용 규칙을 확립합니다.

<!--en:dfc60fe6-->
## 모멘텀 기법

<!--en:46752dd1-->
### 속도와 유효 스텝 크기

<!--en:5b5be529-->
스텝 $t$ 의 그레이디언트 $\mathbf{g}_t$(정확한 그레이디언트 또는 미니배치 추정치)가 주어졌을 때, 헤비볼 모멘텀은 $\mathbf{v}_0 = \mathbf{0}$ 으로 초기화된 속도 벡터 $\mathbf{v}_t$ 를 유지하며 다음과 같이 업데이트합니다.

<!--en:e4811ab0-->
여기서 $\beta \in [0, 1)$ 은 모멘텀 계수입니다($\beta = 0$ 이면 기본 경사 하강법으로 환원됨). 점화식을 풀어 쓰면 속도는 모든 과거 그레이디언트의 지수 가중합으로 표현됩니다.

<!--en:7f63dedf-->
이 가중합이 기본 경사 하강법의 안정성 한계 $2/\lambda_2 = 0.5$ 를 넘어서는 $\eta = 0.6$—기본 경사 하강법에서는 $x_2$ 가 스텝당 $1 - 4(0.6) = -1.4$ 배씩 발산하는 영역—에서 계곡 $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$($\lambda_1 = 0.2, \lambda_2 = 4$)의 두 좌표에 어떻게 작용하는지 살펴봅시다. 모멘텀 $\beta = 0.5$ 를 추가하면 궤적이 안정화되며 $20$ 스텝 만에 두 좌표 모두 원점으로부터 $0.01$ 이내로 들어옵니다.

<!--en:ae08f7d7-->
두 가지 극한 사례를 살펴보면 왜 모멘텀이 완만한 좌표를 가속하는 동시에 가파른 좌표를 안정화하는지 이해할 수 있습니다.

<!--en:6c72fa63-->
* **지속적인 그레이디언트(완만한 바닥)**: 연속된 그레이디언트가 거의 일정하게 유지될 때($\mathbf{g}_{t-k} \approx \mathbf{g}$), 속도는 $\mathbf{v}_t \approx (1 + \beta + \beta^2 + \cdots)\mathbf{g} = \frac{1}{1-\beta}\mathbf{g}$ 까지 축적되어 다음 **유효 스텝 크기**(effective step size)를 만듭니다.
  $$\eta_\textrm{eff} = \frac{\eta}{1-\beta}.$$

<!--en:cb56143c-->
* **교번하는 그레이디언트(가파른 벽)**: 연속된 그레이디언트의 부호가 교대로 바뀔 때($\mathbf{g}_{t-k} \approx (-1)^k \mathbf{g}$), 등비급수는 $1 - \beta + \beta^2 - \cdots = \frac{1}{1+\beta}$ 로 합산되어 유효 스텝 크기가 $\frac{\eta}{1+\beta}$ 로 감쇠됩니다.

<!--en:3436c174-->
:numref:`fig_opt_momentum_gain` 에서는 단위 크기의 그레이디언트에 대해 이 두 사례를 보여줍니다.

<!--en:4da29d1d-->
![$\beta = 0.5$ 일 때 단위 그레이디언트 $g_t$(회색 막대)에 대한 속도 $v_t = \beta v_{t-1} + g_t$(파란색). 왼쪽: 같은 부호의 그레이디언트가 누적되어 $v_t$ 가 $1/(1-\beta) = 2$ 에 수렴합니다. 오른쪽: 부호가 교번하는 그레이디언트는 상당 부분 상쇄되어 $v_t$ 가 진폭 $1/(1+\beta) = 2/3$ 인 진동에 안착합니다.](../img/mdl-opt-momentum-gain.svg)

<!--en:e013621c-->
$\eta = 0.6$, $\beta = 0.5$ 일 때 모멘텀은 계곡 바닥을 따른 전진을 $\eta_{\text{eff}} = 0.6 / 0.5 = 1.2$ 로 증폭하는 한편 가파른 벽을 가로지르는 진동은 $0.6 / 1.5 = 0.4 < 0.5$ 로 감쇠시킵니다. 그 결과 곡률 $\lambda$ 에 대한 안정성 상한이 $\eta\lambda < 2$ 에서 $\eta\lambda < 2(1 + \beta)$ 로 높아집니다(:exref:`ex_momentum-stability` 참조).

<!--en:4f710858-->
### $\beta$ 의 시간 척도와 미니배치 잡음

<!--en:97ad41ef-->
가중치 $1, \beta, \beta^2, \ldots$ 의 합이 $1/(1-\beta)$ 이므로 속도는 $\tau = 1/(1-\beta)$ 스텝의 유효 기억 윈도와 $\log(1/2)/\log\beta$ 스텝의 반감기를 가집니다.

<!--en:cec865dd-->
$\beta$ 를 $0.9$ 에서 $0.99$ 로 높이면 기억 지평과 유효 스텝 크기 $\eta_{\text{eff}} = \eta/(1-\beta)$ 가 모두 열 배($10$ 스텝에서 $100$ 스텝으로) 늘어납니다.

<!--en:756f357f-->
확률적 그레이디언트 $\mathbf{g}_t = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t$ 아래에서 $1/(1-\beta)$ 스텝에 걸쳐 평균을 내면 :numref:`sec_sgd` 의 정상 잡음 공이 줄어들까요? 그렇지 않습니다. 각 잡음 섭동 $\boldsymbol{\xi}_t$ 는 가중치 $1$ 로 $\mathbf{v}_t$ 에 들어간 뒤 후속 스텝들에서 $\beta^k$ 로 감쇠하며 $\eta(1 + \beta + \beta^2 + \cdots)\boldsymbol{\xi}_t = \eta_{\text{eff}}\boldsymbol{\xi}_t$ 만큼의 누적 변위를 일으킵니다. 따라서 유효 스텝 크기 $\eta_{\text{eff}} = \eta/(1-\beta)$ 를 일치시키면 모멘텀이 있는 SGD와 없는 SGD는 분산이 거의 동일한 정상 잡음 공에 안착합니다(:exref:`ex_momentum-momentum-under-minibatch-noise` 참조). 그러므로 잡음 제한 실행에서 $\beta$ 를 높일 때는 $\eta_{\text{eff}}$ 가 일정하게 유지되도록 $\eta$ 를 $1 - \beta$ 에 비례해 줄여야 합니다.

<!--en:3834eb8f-->
## 가속과 임계 감쇠

<!--en:7ccb4310-->
고윳값이 $\lambda_{\min} \le \cdots \le \lambda_{\max}$ 이고 조건수가 $\kappa = \lambda_{\max}/\lambda_{\min}$ 인 이차함수에서 어떤 $(\eta, \beta)$ 선택이 최적일까요? :citet:`Polyak.1964` 에서는 다음과 같이 설정하면

<!--en:e5dcb3f6-->
최악의 경우 스텝당 수축 계수로

<!--en:fa1b1dbe-->
를 달성하여, 상대 정확도 $\epsilon$ 에 도달하는 데 필요한 스텝 수를 $\frac{\kappa}{2}\log(1/\epsilon)$ 에서 $\frac{\sqrt{\kappa}}{2}\log(1/\epsilon)$ 으로 줄일 수 있음을 증명했습니다(:numref:`subsec_mdl-momentum-acceleration`).

<!--en:997bd433-->
수축 계수가 왜 $\sqrt{\beta^\star}$ 가 되는지 확인하기 위해, 곡률 $\lambda$ 인 고유벡터 방향의 1차원 속도 업데이트에 $\eta v_t = x_t - x_{t+1}$ 을 대입하면 2차 선형 점화식을 얻습니다.

<!--en:c97db829-->
이 점화식의 특성다항식은 $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$ 입니다. 근과 계수의 관계(Vieta's formulas)에 의해 두 근의 곱은 $z_1 z_2 = \beta$ 입니다. 판별식 $\Delta = (1 + \beta - \eta\lambda)^2 - 4\beta$ 가 양수가 아닐 때마다(즉, 모든 $\beta \ge \beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$ 에서) 두 근은 곡률 $\lambda$ 와 무관하게 동일한 절댓값 $|z_1| = |z_2| = \sqrt{\beta}$ 를 갖는 켤레복소수 쌍을 이룹니다(:numref:`fig_opt_critical_damping`).

<!--en:4b4a7fe1-->
![곡률 $\lambda$ 방향에서 $\beta$ 의 함수로 나타낸 헤비볼 모멘텀의 스텝당 수축 계수. 수렴은 임계 감쇠 임곗값 $\beta_\textrm{c} = (1 - \sqrt{\eta\lambda})^2$ 에서 가장 빠르며, $\beta_\textrm{c}$ 아래에서는 과감쇠되고 $\beta_\textrm{c}$ 위에서는 절댓값 $\sqrt{\beta}$ 로 진동합니다.](../img/mdl-opt-critical-damping.svg)

<!--en:952b3f5a-->
최적 매개변수 :eqref:`eq_momentum-optimal` 의 조건은 가장 완만한 고윳값과 가장 가파른 고윳값의 임계 감쇠 임곗값을 $(1 - \sqrt{\eta^\star\lambda_{\min}})^2 = (\sqrt{\eta^\star\lambda_{\max}} - 1)^2 = \beta^\star$ 로 같게 두어 양극단 모드를 임계 감쇠시키는 동시에, 모든 중간 고윳값 $\lambda \in [\lambda_{\min}, \lambda_{\max}]$ 이 부족 감쇠 복소근 영역에 놓여 $\sqrt{\beta^\star}$ 의 속도로 수축하도록 보장합니다.

<!--en:204174d9-->
계곡 예제($\kappa = 20$)에서 :eqref:`eq_momentum-optimal` 의 공식은 $\eta^\star \approx 0.668, \beta^\star \approx 0.403$ 을 주며, 점근적 수축 계수를 $0.905$ 에서 $\sqrt{\beta^\star} \approx 0.635$ 로 낮추어 상대 오차 $10^{-6}$ 에 도달하는 스텝 수를 $139$ 스텝에서 $40$ 스텝으로 단축합니다.

<!--en:9245e22c-->
네 번째 행($\eta = 0.3, \beta = 0.8$)에 주목해 보십시오. $\beta$ 를 임계 임곗값 $\beta_{\text{c}}$ 보다 훨씬 높게 잡으면 두 좌표 모두 절댓값 $\sqrt{0.8} \approx 0.894$ 인 부족 감쇠 상태가 되어 원점을 지나쳐 맴도는 울림(ringing) 현상이 발생합니다.

<!--en:0981e9c1-->
## 실제 데이터에서의 모멘텀

<!--en:2c4af4d7-->
앞선 분석은 실제 데이터 학습에서 두 가지 뚜렷한 영역을 예측합니다.

<!--en:72ed1371-->
1. **곡률 제한 영역(정확한 그레이디언트, 큰 $\kappa$)**: 모멘텀이 더 큰 유효 스텝 $\eta_{\text{eff}}$ 를 허용하여 필요한 반복 횟수를 큰 폭으로 줄입니다.

<!--en:06afa5d5-->
2. **잡음 제한 영역(작은 미니배치)**: 정상 잡음 바닥이 $\eta_{\text{eff}} = \eta/(1-\beta)$ 에 의해 지배되므로 $\beta = 0.9$ 를 추가하면 비슷한 수렴 속도를 유지한 채 최적 학습률이 $1 - \beta = 0.1$ 배로 낮아집니다.

<!--en:d73ceef7-->
Fashion-MNIST에서 (1) 전체 배치 소프트맥스 회귀($b = 60{,}000$, 정확한 그레이디언트, 음수가 아닌 픽셀 강도로 인해 불량 조건화됨)와 (2) 작은 미니배치($b = 32$)를 사용한 `FashionCNN`(:numref:`subsec_fashioncnn`)에 대해 $\beta = 0$ 과 $\beta = 0.9$ 를 비교하여 두 영역을 모두 검증해 봅시다. 먼저 정규화된 Fashion-MNIST 텐서를 인메모리 `Batches` 로더 안에 넣어 가속기 메모리에 미리 적재합니다.

<!--en:62d3802f-->
다음으로 영(0)으로 초기화된 선형 `softmax_regression` 모델과 모멘텀 매개변수화 SGD 생성자 `make_sgd(beta)`를 정의합니다.

<!--en:e63032a0-->
이제 $\beta \in \{0.0, 0.9\}$ 에서 두 모델 모두 `grids`에 걸쳐 `d2l.lr_sweep`을 실행하고, 각 설정의 최적 학습률, 목표 손실 도달 스텝 수, 최종 손실을 기록합니다.

<!--en:6f291a4e-->
두 예측 모두 정량적으로 정확히 성립합니다.

<!--en:a42eefb1-->
* 전체 배치 **소프트맥스 회귀**에서는 모멘텀 $\beta = 0.9$ 를 추가하면 최적 학습률이 $\eta = 0.125$ 에서 $\eta = 0.4$($\eta_{\text{eff}} = 4.0$, $32\times$ 더 큰 유효 스텝)로 높아지며, 손실 $0.5$ 도달 스텝 수가 $6\times$ 이상 단축되고($625 \to 100$ 스텝) 최종 손실도 $0.472$ 에서 $0.365$ 로 낮아집니다.

<!--en:25d3708d-->
* 소배치 **`FashionCNN`**($b = 32$)에서는 학습이 잡음 제한 영역에 놓입니다. 최적 학습률은 $\beta = 0$ 에서의 $\eta \approx 0.1$–$0.2$ 로부터 $\beta = 0.9$ 에서의 $\eta \approx 0.02$–$0.04$ 로 낮아지며(유효 스텝 $\eta_{\text{eff}}$ 를 $\beta = 0$ 값 대비 2배수 격자 한 칸 이내로 유지하는 $5$–$10$ 배 감소), 두 설정 모두 :numref:`sec_test_models` 의 단일 시드 변동 범위 안에서 손실 $0.3$ 과 최종 손실 $0.26$–$0.30$ 에 도달합니다.

<!--en:b493bcd5-->
## 네스테로프 모멘텀

<!--en:768cf354-->
부족 감쇠 실행($\eta = 0.3, \beta = 0.8$)에서 헤비볼 모멘텀이 최소점을 지나쳐 버린 이유는 속도가 반복해를 막 데려다 놓으려는 지점이 아니라 현재 위치 $\mathbf{x}_t$ 에서 그레이디언트를 평가했기 때문입니다. :citet:`Nesterov.1983` 에서는 **선행 지점(look-ahead point)** $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ 에서 그레이디언트를 평가하는 기법을 제안했습니다(:numref:`fig_opt_nesterov_lookahead`).

<!--en:65de7c87-->
![동일한 반복해와 속도에서 출발한 헤비볼 모멘텀 대 네스테로프 모멘텀의 한 스텝 비교. 헤비볼은 $\mathbf{x}_t$ 에서 그레이디언트를 평가해 오버슈트하는 반면, 네스테로프는 선행 지점 $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ 에서 그레이디언트를 평가하여 즉각적인 복원 보정을 가합니다.](../img/mdl-opt-nesterov-lookahead.svg)

<!--en:814d3202-->
선행 지점에서 그레이디언트를 평가하면 가파른 방향 진동을 억제하는 선제적 감쇠(anticipatory damping)가 도입됩니다. 이론적 보장 범위 역시 헤비볼 모멘텀보다 훨씬 넓습니다. 상수 $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$ 을 사용하면 네스테로프 모멘텀은 이차함수뿐만 아니라 모든 매끄러운 강볼록 함수에서 $\sqrt{\kappa}$ 속도를 달성하며, 증가하는 스케줄 $\beta_t = (t-1)/(t+2)$ 를 사용하면 일반적인 매끄러운 볼록 목적함수에서 최적 수렴 속도인 $O(1/t^2)$ 을 달성합니다 :cite:`Nesterov.2018`(:numref:`subsec_mdl-momentum-acceleration`). 여기서는 상수 $\beta$ 를 사용합니다.

<!--en:db0ef59f-->
실무에서는 대부분의 아키텍처에서 $\beta = 0.9$ 가 강건한 기본값으로 쓰이며, 학습률은 유효 스텝 $\eta_{\text{eff}} = \eta/(1-\beta)$ 를 기준으로 튜닝합니다. 그러나 모멘텀은 여전히 모든 좌표에 단일 스칼라 스텝 크기를 적용합니다. 트랜스포머처럼 층마다 그레이디언트 스케일이 수 자릿수씩 차이나는 경우에는 좌표별 적응적 스케일링이 필요합니다(:numref:`sec_adam`).

<!--en:30ac03ff-->
## 요약

<!--en:c05f895f-->
헤비볼 모멘텀은 기억 지평이 $1/(1-\beta)$ 인 지수 감쇠 속도 $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t$ 를 따라 매개변수를 업데이트하여, 지속적인 그레이디언트 방향은 유효 스텝 $\eta_{\text{eff}} = \eta/(1-\beta)$ 로 증폭하는 한편 부호가 교번하는 방향은 $\eta/(1+\beta)$ 로 감쇠시키고 안정성 상한을 $\eta\lambda < 2(1+\beta)$ 로 높입니다. 조건수가 $\kappa$ 인 이차 그릇에서 양극단 고윳값을 $(\eta^\star, \beta^\star)$ 로 임계 감쇠시키면 반복 복잡도가 $O(\kappa)$ 에서 $O(\sqrt{\kappa})$ 로 낮아집니다. 네스테로프 모멘텀은 선행 지점 $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ 에서 그레이디언트를 평가하여 부족 감쇠 울림을 억제하는 선제적 감쇠를 제공하고 가속 보장을 일반 매끄러운 볼록 함수로 확장합니다. 미니배치 잡음 아래에서 모멘텀은 동일한 유효 스텝 $\eta_{\text{eff}} = \eta/(1-\beta)$ 에 대해 정상 잡음 공을 그대로 유지하므로, 곡률 제한 영역에서는 큰 가속을 제공하지만 잡음 제한 영역에서는 $\eta \propto 1 - \beta$ 스케일링을 요구합니다.

<!--en:2294243a-->
## 연습 문제

<!--en:7c83754d-->
1. [code] **모멘텀과 학습률 격자 탐색**. `f_valley`에서 $\beta \in \{0, 0.25, 0.5, 0.8\}$ 과 $\eta \in \{0.1, 0.3, 0.6, 1.0\}$ 에 걸쳐 최대 $1{,}000$ 스텝까지 `momentum_2d`를 실행하십시오. $\|\mathbf{x}_t\| \le 10^{-3}$ 에 도달하는 스텝 수(또는 발산 여부)를 표로 정리하고, 각 $\eta$ 에서의 경험적 최적치를 $\beta^\star$ :eqref:`eq_momentum-optimal` 및 $\beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$ 와 비교하십시오.
   :exlabel:`ex_momentum-momentum-learning-rate-together`

<!--en:41e3027e-->
1. **속도의 잡음 대 신호 비**. 좌표당 분산이 $\sigma^2$ 인 i.i.d. 영평균 잡음을 갖는 $\mathbf{g}_t = \mathbf{g} + \boldsymbol{\xi}_t$ 에 대해, :eqref:`eq_momentum` 의 $\mathbf{v}_t$ 가 정상 평균 $\mathbf{g}/(1-\beta)$ 와 정상 분산 $\sigma^2/(1-\beta^2)$ 을 가져 속도의 잡음 대 신호 비를 $\sqrt{(1-\beta)/(1+\beta)}$ 배로 줄임을 보이십시오.
   :exlabel:`ex_momentum-velocity-noise`

<!--en:1e1a713e-->
1. **네스테로프 모멘텀의 동치 형태와 안정성**.
    1. 수학적 귀납법을 사용하여 라이브러리 형태인 $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \nabla f(\mathbf{y}_t)$, $\mathbf{y}_{t+1} = \mathbf{y}_t - \eta(\nabla f(\mathbf{y}_t) + \beta\mathbf{v}_t)$ 가 $\mathbf{y}_t = \mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ 로 둔 :eqref:`eq_nesterov` 의 결과와 정확히 동일한 속도를 생성함을 보이십시오.
       :exlabel:`ex_momentum-two-forms-nesterov-momentum`
    1. :eqref:`eq_momentum-recurrence` 에서 $0 \le \beta < 1$ 일 때 $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$ 의 두 근이 단위원 내부에 엄격하게 놓일 필요충분조건이 $0 < \eta\lambda < 2(1+\beta)$ 임을 증명하십시오.
       :exlabel:`ex_momentum-stability`

<!--en:9dc3878e-->
1. **지수 평균 형태의 모멘텀**. :eqref:`eq_momentum` 의 점화식을 Adam(:numref:`sec_adam`)에서 사용하는 정규화된 EMA 형태 $\mathbf{m}_t = \beta\mathbf{m}_{t-1} + (1-\beta)\mathbf{g}_t$, $\mathbf{x}_{t+1} = \mathbf{x}_t - \alpha\mathbf{m}_t$ 와 비교하십시오. $\mathbf{m}_t = (1-\beta)\mathbf{v}_t$ 임을 보여 $\alpha = \eta/(1-\beta) = \eta_{\text{eff}}$ 일 때 두 궤적이 일치함을 증명하십시오.
   :exlabel:`ex_momentum-averaged-form`

<!--en:7487ec2a-->
1. [code] **배치 크기에 따른 미니배치 잡음 아래에서의 모멘텀**. ●
    1. 잡음 섞인 그레이디언트 $g_t = \lambda x_t + \xi_t$ 를 갖는 $f(x) = \frac{\lambda}{2}x^2$ 에서 $\alpha\lambda \in \{0.05, 0.2\}$ 에 대해 스텝 크기 $\alpha$ 인 기본 SGD와 $\eta = (1-\beta)\alpha$ 인 모멘텀($\beta = 0.9$)의 정상 반복해 분산을 비교하십시오.
    1. 유효 스텝 $\eta/(1-\beta) = 0.2$ 를 일치시킨 채 $\beta \in \{0, 0.9\}$, 배치 크기 $b \in \{32, 500, 6000\}$ 에서 `d2l.FashionCNN`을 $1{,}000$ 스텝 학습시키고, 이어서 $b = 6000$ 에서 $\eta$ 를 스윕하여 배치 크기가 곡률 제한 영역에 들어갈 만큼 충분히 커지면 모멘텀이 학습을 가속함을 확인하십시오.
   :exlabel:`ex_momentum-momentum-under-minibatch-noise`

<!--en:e6b11b68-->
[토론](https://d2l.discourse.group/t/1070)

<!--en:3183d2d1-->
[토론](https://d2l.discourse.group/t/1071)

<!--en:93649e9b-->
모멘텀과 네스테로프 가속 그레이디언트<br>**속도 점화식 · 유효 스텝 크기 · 기억 시간 척도 · 임계 감쇠와 √κ 가속 · 네스테로프 선행 보정**

<!--en:67a6068e-->
::: {.slide title="기억 없는 경사 하강법이 계곡에서 고전하는 이유"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:f8aa5735-->
- **기억 없는 $O(\kappa)$ 병목**: $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$($\kappa = 20$)에서 기본 GD는 그레이디언트의 시간적 정렬을 무시하기 때문에 $1\%$ 오차까지 $47$ 스텝($10^{-6}$ 까지 $139$ 스텝)이 걸립니다.
  - **완만한 바닥 방향**($x_1$): 그레이디언트가 **지속적으로 같은 방향**을 가리킵니다.
  - **가파른 벽 방향**($x_2$): 그레이디언트가 매 스텝 **부호를 교대로 바꿉니다**.

<!--en:f6ba3323-->
- **Polyak의 헤비볼 아이디어(1964)**: 지수 감쇠하는 속도 합을 누적하여 바닥 방향 그레이디언트는 보강하고 벽 방향 진동은 상쇄합니다.

<!--en:cbe9da60-->
::: {.slide title="헤비볼 모멘텀: 속도 점화식"}

<!--en:90578f94-->
[업데이트 방정식]{.kicker}

<!--en:6eb13c6c-->
- **속도 업데이트**($\beta \in [0, 1)$, $\mathbf{v}_0 = \mathbf{0}$):
  $$\mathbf{v}_t = \beta\,\mathbf{v}_{t-1} + \mathbf{g}_t, \qquad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\mathbf{v}_t$$

<!--en:e57229d9-->
- **풀어 쓴 기하 급수 이력**:
  $$\mathbf{v}_t = \sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k}$$

<!--en:6b6f9187-->
- **물리적 비유**: 기억 윈도 $\tau = \frac{1}{1-\beta}$ 동안 관성 $\beta$ 와 점성 마찰 $1 - \beta$ 를 받으며 $f(\mathbf{x})$ 를 굴러 내려가는 무거운 공.

<!--en:c0c59793-->
::: {.slide title="발산하던 학습률(η = 0.6)을 안정화하는 모멘텀"}

<!--en:06892055-->
[계곡 궤적]{.kicker}

<!--en:2751cbb9-->
- $\eta = 0.6 > 2/\lambda_2 = 0.5$ 에서 기본 경사 하강법은 매 스텝 $x_2$ 에 $1 - 4(0.6) = -1.4$ 가 곱해져 가파른 벽을 가로질러 격렬하게 발산합니다($1.4^{20} \approx 837$).

<!--en:c4df96af-->
- *정확히 동일한* $\eta = 0.6$ 에 **$\beta = 0.5$**인 헤비볼 모멘텀을 추가하면 가로 방향 벽 진동이 감쇠되어 **$20$ 스텝** 만에 두 좌표 모두 원점의 $1\%$ 이내로 수렴합니다.

<!--en:28f1efb2-->
- **외견상의 역설**: 과거 그레이디언트를 합산하면 계곡 바닥을 따른 총 스텝 길이는 커지는데, 어떻게 동시에 가파른 벽을 *안정화*할 수 있을까요?

<!--en:7f9bd9ad-->
::: {.slide title="지속 성분의 증폭 vs. 교번 성분의 상쇄"}

<!--en:40756f41-->
[유효 스텝 크기]{.kicker}

<!--en:3e80f0a4-->
- **지속적인 바닥 모드**($\mathbf{g}_{t-k} \approx \mathbf{g}$): 등비급수 합 $\sum_{k \ge 0}\beta^k = \frac{1}{1-\beta}$ 이 유효 스텝 **$\eta_{\text{eff}} = \frac{\eta}{1-\beta}$**를 만듭니다($\eta=0.6, \beta=0.5$ 에서 $1.2$).

<!--en:69850254-->
- **교번하는 벽 모드**($\mathbf{g}_{t-k} \approx (-1)^k\mathbf{g}$): 교대급수 합 $\sum_{k \ge 0}(-\beta)^k = \frac{1}{1+\beta}$ 이 스텝을 **$\eta_{\text{alt}} = \frac{\eta}{1+\beta}$**로 감쇠시킵니다($0.4 < 0.5$, 안정).

<!--en:fe9c9156-->
- **확장된 안정성 상한**: $\eta\lambda_{\max} < 2(1+\beta)$ 로 넓어져 기본 GD보다 최대 $\frac{1+\beta}{1-\beta}$ 배 큰 바닥 스텝을 허용합니다.

<!--en:5edae217-->
::: {.slide title="모멘텀이 안정성 상한을 넓히는 원리"}

<!--en:d67b5088-->
[안정성과 최대 가속 배율]{.kicker}

<!--en:b5beaac6-->
부호가 뒤집히는 모드 $x_t \propto (-1)^t$ 는 감쇠된 스텝 크기 $\frac{\eta}{1+\beta}$ 를 겪으므로 안정성 임곗값 $\frac{\eta}{1+\beta}\lambda < 2$ 가 $1 + \beta$ 배 높아집니다.

<!--en:e9fabbcd-->
| 옵티마이저 | 부호 교번 스텝 크기 | 곡률 $\lambda$ 의 안정성 상한 | 계곡 상한 ($\lambda_{\max} = 4$) | 최대 안정 바닥 스텝 $\eta_{\text{eff}}$ |

<!--en:5e33461b-->
| **기본 경사 하강법 ($\beta = 0$)** | $\eta$ | $\eta\lambda < 2$ | $\eta < 0.50$ | $0.50$ |

<!--en:a3595806-->
| **헤비볼 모멘텀 ($\beta$)** | $\frac{\eta}{1 + \beta}$ | **$\eta\lambda < 2(1 + \beta)$** | $\eta < 0.75$ ($\beta = 0.5$) | **$\frac{2(1+\beta)}{(1-\beta)\lambda_{\max}} = 1.50$** ($\beta = 0.5$) |

<!--en:38ec5240-->
- $\beta = 0.5$ 일 때 모멘텀은 기본 경사 하강법의 최대 안정 스텝보다 최대 $\frac{1+\beta}{1-\beta} = 3\times$ 더 큰 계곡 바닥 유효 스텝을 밟을 수 있습니다.

<!--en:eb90c4db-->
::: {.slide title="β의 기억 시간 척도와 반감기"}

<!--en:69562191-->
[지수 기억 지평]{.kicker}

<!--en:63e6d8af-->
- 기하 가중치 $1, \beta, \beta^2, \ldots$ 의 합이 $\frac{1}{1-\beta}$ 이므로 속도는 특성 **기억 윈도**에 걸쳐 그레이디언트를 평균합니다.
  $$\tau = \frac{1}{1 - \beta} \text{ steps}$$

<!--en:a0ba2b60-->
- **반감기**: 그레이디언트 가중치 $\beta^k$ 는 $k_{1/2} = \frac{\ln 0.5}{\ln\beta} \approx 0.693\,\tau$ 스텝 후에 $0.5$ 로 줄어들며, 첫 $\tau$ 스텝이 항상 전체 가중치의 $1 - \beta^{1/(1-\beta)} \approx 1 - e^{-1} \approx 63\text{--}75\%$ 를 차지합니다.

<!--en:1aa8dffe-->
- $\beta$ 를 $0.9 \to 0.99$ 로 바꾸면 $\tau$ 와 $\eta_{\text{eff}}$ 가 모두 **열 배**($10 \to 100$ 스텝)로 커집니다.

<!--en:02b8cece-->
::: {.slide title="미니배치 잡음 아래에서의 모멘텀: 동일한 잡음 바닥"}

<!--en:9ba355d1-->
[확률적 잡음과의 상호작용]{.kicker}

<!--en:600f704d-->
- **단일 잡음 충격 $\boldsymbol{\xi}_t$ 의 누적 충격량**: $\mathbf{v}_{t+k}$ 안에 가중치 $\beta^k$ 로 남아 총 누적 변위에 기여합니다.
  $$-\eta\,(1 + \beta + \beta^2 + \cdots)\,\boldsymbol{\xi}_t = -\frac{\eta}{1 - \beta}\,\boldsymbol{\xi}_t = -\eta_{\text{eff}}\,\boldsymbol{\xi}_t$$

<!--en:bd79a7bc-->
- **동일 $\eta_{\text{eff}}$ 에서는 공짜 잡음 감소 없음**: 모멘텀은 각 잡음 충격을 $\tau = \frac{1}{1-\beta}$ 스텝에 걸쳐 분산시킬 뿐이므로 스텝 크기 $\eta_{\text{eff}}$ 인 기본 SGD와 동일한 정상 분산에 안착합니다.

<!--en:4b82e2b8-->
- **튜닝 규칙**: 잡음 제한 실행에서 $\beta = 0.9$ 를 켤 때는 $\eta$ 를 $1 - \beta = 0.1$ 배로 줄이십시오.

<!--en:f346caa3-->
::: {.slide title="최적 이차 가속: O(κ)에서 O(√κ)로"}

<!--en:b8b673ae-->
[Polyak의 가속 법칙]{.kicker}

<!--en:e23f921f-->
- **Polyak의 최적 튜닝(1964)**:
  $$\eta^\star = \frac{4}{\left(\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}}\right)^2}, \qquad \beta^\star = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^2$$

<!--en:f4d030ad-->
- **$O(\kappa)$ 에서 $O(\sqrt{\kappa})$ 스텝으로**: 수축률이 $\frac{\kappa-1}{\kappa+1} \approx 1 - \frac{2}{\kappa}$(기본 GD)에서 **$\sqrt{\beta^\star} = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1} \approx 1 - \frac{2}{\sqrt{\kappa}}$**로 개선됩니다($\kappa = 1{,}400$ 에서 스텝 수 $37\times$ 단축).

<!--en:6a7365e2-->
- **왜 $\sqrt{\beta}$ 일까요?** $\beta \ge \beta_{\text{c}}(\lambda) = (1-\sqrt{\eta\lambda})^2$ 이면 특성방정식의 두 근 $z_1, z_2$ 가 켤레복소수여서 $z_1 z_2 = \beta \implies |z| = \sqrt{\beta}$ 를 만족하기 때문입니다.

<!--en:235f7ca8-->
::: {.slide title="2차 점화식과 √β 복소근 법칙"}

<!--en:8a09bacf-->
[수축률이 √β와 같아지는 이유]{.kicker}

<!--en:b5780800-->
왜 *모든* 중간 고유모드가 고유 곡률 $\lambda$ 와 무관하게 정확히 동일한 속도 $\sqrt{\beta^\star}$ 로 수축할까요?

<!--en:72a44218-->
- 곡률 $\lambda$ 인 고유벡터 방향($g_t = \lambda x_t$)에서 $x_{t+1} = x_t - \eta(\beta v_{t-1} + \lambda x_t)$ 에 $\eta v_{t-1} = x_{t-1} - x_t$ 를 대입하면 2차 선형 점화식을 얻습니다.
  $$x_{t+1} - (1 + \beta - \eta\lambda)\,x_t + \beta\,x_{t-1} = 0$$

<!--en:ca33077d-->
- **특성다항식**: $x_t = z^t$ 를 대입하면 $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$ 이 되며, 두 근은 근과 계수의 관계 **$z_1 z_2 = \beta$**를 만족합니다.

<!--en:28a82da9-->
- **켤레복소근 영역**: 판별식 $\Delta = (1 + \beta - \eta\lambda)^2 - 4\beta \le 0$ 일 때마다(즉, 모든 $\beta \ge \beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$ 에서) 두 근 $z_1, z_2 = z_1^*$ 는 동일한 절댓값을 갖는 켤레복소수가 됩니다.
  $$|z_1| = |z_2| = \sqrt{z_1 z_2} = \sqrt{\beta}$$

<!--en:e212d813-->
::: {.slide title="과감쇠, 임계 감쇠 및 부족 감쇠 모드"}

<!--en:688a5219-->
[임계 감쇠 기하학]{.kicker}

<!--en:17ef1ef4-->
- **곡률 $\lambda$ 모드의 세 가지 감쇠 영역**:
  - **과감쇠**($\beta < \beta_{\text{c}}$): 서로 다른 두 실근을 가지며 더 큰 근이 진동 없이 느리게 0으로 다가갑니다.
  - **임계 감쇠**($\beta = \beta_{\text{c}} = (1 - \sqrt{\eta\lambda})^2$): 두 근이 $z_1 = z_2 = \sqrt{\beta_{\text{c}}}$ 에서 중근을 이루어 해당 모드에서 가장 빠른 수축을 달성합니다.
  - **부족 감쇠**($\beta > \beta_{\text{c}}$): 복소근이 진동하며 포락선 속도 $\sqrt{\beta}$ 로 감쇠합니다.

<!--en:b6822252-->
- **Polyak의 최적 튜닝 $(\eta^\star, \beta^\star)$**은 $\lambda_{\min}$ 과 $\lambda_{\max}$ 의 임계 임곗값을 일치시킵니다: $(1 - \sqrt{\eta^\star\lambda_{\min}})^2 = (\sqrt{\eta^\star\lambda_{\max}} - 1)^2 = \beta^\star$.

<!--en:6cf99f82-->
::: {.slide title="κ = 20 계곡에서의 정량적 검증"}

<!--en:adf60e20-->
[40스텝 vs. 139스텝]{.kicker}

<!--en:64d83061-->
- 계곡 예제($\lambda_1 = 0.2, \lambda_2 = 4.0, \kappa = 20$)에서:
  - 최적 튜닝은 $\eta^\star \approx 0.668$, $\beta^\star \approx 0.403$ 을 줍니다.
  - 스텝당 수축 계수는 $0.905$(기본 GD)에서 $\sqrt{\beta^\star} \approx 0.635$ 로 낮아집니다.
  - 상대 오차 $10^{-6}$ 까지의 스텝 수가 **$139$ 스텝에서 $40$ 스텝으로 $3.5\times$ 단축**됩니다.

<!--en:72f9cc3a-->
::: {.slide title="β가 임계 감쇠를 초과할 때 나타나는 부족 감쇠 울림"}

<!--en:6c368af7-->
[오버슈트 위험]{.kicker}

<!--en:287e88b7-->
- 두 좌표의 임계 감쇠 임곗값($\beta_{\text{c}}(\lambda_1) = 0.57, \beta_{\text{c}}(\lambda_2) = 0.01$)보다 훨씬 높은 $\eta = 0.3$ 에서 $\beta = 0.8$ 로 설정하면 어떻게 될까요?

<!--en:aec81681-->
- 두 좌표 모두 절댓값 $\sqrt{0.8} \approx 0.894$ 인 깊은 부족 감쇠 복소근 영역에 놓입니다(기본 GD의 $0.905$ 보다 겨우 조금 빠른 수준).

<!--en:09ac7d43-->
- 속도가 $\tau = \frac{1}{1-0.8} = 5$ 스텝치 내리막 추진력을 기억하므로 반복해가 원점을 지나쳐 두 축 모두에서 앞뒤로 울리며 진동합니다.

<!--en:8ff6b868-->
::: {.slide title="실제 데이터의 두 영역: 곡률 제한 vs. 잡음 제한"}

<!--en:eb9c79b3-->
[Fashion-MNIST 실험 검증]{.kicker}

<!--en:5c602bb3-->
이론은 Fashion-MNIST에서 $\beta = 0$ 과 $\beta = 0.9$ 를 비교할 때 상반되는 두 결과를 예측합니다.

<!--en:7e278928-->
- **1. 곡률 제한 영역(전체 배치 소프트맥스 회귀, $b = 60{,}000$)**: 정확한 그레이디언트, 불량 조건의 픽셀 공분산. $\beta = 0.9$ 를 추가하면 최적 유효 스텝이 $32\times$ 커지고($\eta_{\text{eff}}: 0.125 \to 4.0$) 손실 $0.5$ 도달 스텝 수가 **$6.25\times$** 단축됩니다($625 \to 100$ 스텝).

<!--en:19986031-->
- **2. 잡음 제한 영역(`FashionCNN`, 소배치 $b = 32$)**: $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$ 를 유지하기 위해 최적 $\eta$ 가 $\sim 10\times$ 낮아지며($0.2 \to 0.02$), 비슷한 스텝 수와 손실에서 학습을 마칩니다.

<!--en:ead647db-->
::: {.slide title="네스테로프 가속 그레이디언트: 선행 보정"}

<!--en:f3f0260d-->
[선제적 감쇠]{.kicker}

<!--en:8081036d-->
- 왜 부족 감쇠 헤비볼 모멘텀은 오버슈트했을까요? 모멘텀 스텝 $-\eta\beta\mathbf{v}_{t-1}$ 이 반복해를 데려다 놓을 위치가 아니라 현재 위치에서 $\nabla f(\mathbf{x}_t)$ 를 평가했기 때문입니다.

<!--en:8ada0986-->
- **네스테로프 모멘텀**(1983)은 **선행 지점** $\tilde{\mathbf{x}}_t = \mathbf{x}_t - \eta\beta\,\mathbf{v}_{t-1}$ 에서 그레이디언트를 평가합니다.
  $$\mathbf{v}_t = \beta\,\mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta\beta\,\mathbf{v}_{t-1})$$

<!--en:3036a06c-->
- 선행 곡률 평가는 오버슈트가 일어나기 *전에* 속도에 제동을 걸며, 스케줄 $\beta_t = (t-1)/(t+2)$ 와 결합하면 일반 매끄러운 볼록 함수에서 최적 $O(1/t^2)$ 속도를 달성합니다.

<!--en:3af6bc90-->
::: {.slide title="부족 감쇠 울림을 억제하는 네스테로프 선행 보정"}

<!--en:3f8bb317-->
[헤비볼 vs. 네스테로프]{.kicker}

<!--en:d454abae-->
- 계곡에서 정확히 동일한 부족 감쇠 하이퍼파라미터($\eta = 0.3, \beta = 0.8$)로 네스테로프 모멘텀을 실행하면 즉각적인 선제적 감쇠가 확인됩니다.
  - $x_2$ 방향의 가파른 벽 진동이 $20$ 스텝 안에 $|x_2| < 10^{-4}$ 아래로 감쇠합니다(헤비볼에서는 $-0.25$).
  - $x_1$ 방향의 진행 방향 오버슈트도 거의 절반으로 줄어듭니다.

<!--en:48251e3d-->
- 실무에서는 $\beta = 0.9$(헤비볼 또는 네스테로프 선행)가 표준 기본값이며 $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$ 를 통해 튜닝합니다.

<!--en:60ba1718-->
::: {.slide title="개념 점검: 유효 스텝, 시간 척도 및 √κ"}

<!--en:929b7671-->
[개념 점검]{.kicker}

<!--en:5cce3512-->
각 모멘텀 시나리오에 대한 정량적 답안을 구해 보십시오.

<!--en:44281f24-->
1. **$\beta$ 변경 시 $\eta$ 조정**: 미니배치 SGD 실행이 $\beta = 0.9$, $\eta = 0.02$ 에서 잘 학습됩니다. 모멘텀을 $\beta = 0.98$ 로 높일 때 유효 스텝 크기 $\eta_{\text{eff}}$ 와 정상 잡음 공을 유지하려면 어떤 학습률 $\eta$ 를 써야 하며, 기억 윈도 $\tau$ 는 어떻게 변합니까?

<!--en:0e4a1be0-->
2. **$\sqrt{\kappa}$ 가속**: 조건수가 $\kappa = 10{,}000$ 인 이차함수에서 최적 모멘텀 $\beta^\star$ 는 얼마이며, 최적 모멘텀은 최적 기본 경사 하강법 대비 오차를 $10^{-2}$ 배로 줄이는 스텝 수를 몇 배 단축합니까?

<!--en:9b831269-->
3. **배치 크기 전이**: 왜 $\beta = 0.9$ 를 추가했을 때 전체 배치 소프트맥스 회귀($b = 60{,}000$)에서는 스텝 수가 $6\times$ 줄어들었지만 $b = 32$ 인 `FashionCNN`에서는 줄어들지 않았습니까?

<!--en:a5a47016-->
::: {.slide title="개념 점검: 유효 스텝, 시간 척도 및 √κ (정답)"}

<!--en:929b7671-2-->
[개념 점검]{.kicker}

<!--en:557b98b6-->
**정답:**

<!--en:50b29342-->
1. $\beta = 0.9$ 에서 $\eta_{\text{eff}} = \frac{0.02}{1 - 0.9} = 0.2$ 이고 $\tau = 10$ 스텝입니다. $\beta = 0.98$($1 - \beta = 0.02$)에서 $\eta_{\text{eff}} = 0.2$ 를 유지하려면 **$\eta = 0.2 \times 0.02 = 0.004$**($5\times$ 축소)가 필요하며, 기억 윈도는 **$10 \to 50$ 스텝으로 $5\times$ 확대**됩니다.

<!--en:b4b6c3b9-->
2. $\sqrt{\kappa} = 100$ 이므로 **$\beta^\star = (99/101)^2 \approx 0.9608$**이며, 필요 스텝 수는 **$\frac{\kappa}{\sqrt{\kappa}} = \sqrt{\kappa} = 100\times$** 단축됩니다($23{,}000$ 스텝 대비 $\approx 230$ 스텝).

<!--en:0dedd414-->
3. $b = 32$ 에서는 학습이 **잡음 제한 영역**($b \ll b_{\text{crit}}$)에 있어 $\eta_{\text{eff}}$ 가 잡음 공에 막히지만, 전체 배치($b = 60{,}000$)에서는 그레이디언트 잡음이 0인 **곡률 제한 영역**이 되어 모멘텀의 $32\times$ 큰 $\eta_{\text{eff}}$ 가 발휘됩니다.

<!--en:5126529b-->
::: {.slide title="요약: 헤비볼 모멘텀과 네스테로프 모멘텀"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:0382e49d-->
| 개념 / 규칙 | 수학적 표현 | 핵심 성질 | 실무 지침 |

<!--en:90440225-->
| **헤비볼 속도** | $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t,\; \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\mathbf{v}_t$ | $\sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k}$ 로 전개됨 | 기본값 $\beta = 0.9$; 매개변수당 상태 버퍼 1개 추가 |

<!--en:71cf2ec9-->
| **유효 스텝 및 기억 윈도** | $\eta_{\text{eff}} = \frac{\eta}{1-\beta},\quad \tau = \frac{1}{1-\beta}$ | 교번 스텝은 $\frac{\eta}{1+\beta}$ 로 감쇠; 상한 $\eta\lambda < 2(1+\beta)$ | 잡음 아래에서 $\beta$ 변경 시 $\eta \propto (1-\beta)$ 로 스케일링 |

<!--en:ce449060-->
| **임계 감쇠 및 $\sqrt{\kappa}$** | $\beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2,\; \rho^\star = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}$ | $\beta \ge \beta_{\text{c}}$ 에서 복소근의 절댓값 $|z| = \sqrt{\beta}$ | 곡률 제한 스텝 복잡도를 $O(\kappa)$ 에서 $O(\sqrt{\kappa})$ 로 단축 |

<!--en:fc134325-->
| **네스테로프 선행 보정** | $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1})$ | 예측 위치 $\tilde{\mathbf{x}}_t$ 에서 곡률 평가 | 부족 감쇠 울림 억제; Muon(§{sec_muon})의 기반 |
