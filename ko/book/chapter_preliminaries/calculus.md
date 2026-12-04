<!--en:5ed86b2f-->
# 미적분

<!--en:4220625a-->
고대 그리스의 아르키메데스는 원 안에 변의 개수 $n \to \infty$ 를 늘려 가며 정다각형을 내접시켜 원의 넓이를 구했습니다(:numref:`fig_circle_area`). 삼각형들이 점점 가늘어짐에 따라 높이는 반지름 $r$ 에 가까워지고 밑변들의 합은 원주 $2\pi r$ 에 가까워져 넓이 $\frac{1}{2} r (2\pi r) = \pi r^2$ 을 얻게 됩니다. 작은 스텝의 극한에서 굽은 양을 단순한 선형 조각들로 근사하는 이 발상은 적분학과 *미분학*(differential calculus) 모두의 뿌리를 이룹니다.

<!--en:6972b253-->
![원에 내접한 변이 4개, 5개, 6개, 8개인 정다각형. 변의 개수가 늘어날수록 다각형의 넓이는 원의 넓이에 수렴합니다.](../img/polygon-circle.svg)

<!--en:4737c3fd-->
딥러닝에서 미분학은 *최적화*(optimization)의 엔진입니다. 모델을 훈련한다는 것은 모델이 훈련 예제를 얼마나 잘못 맞추는지를 재는 스칼라 손실 함수를 최소화하도록 매개변수를 조정하는 일입니다. 매개변수가 수백만~수십억 개에 달할 때 시행착오로 각 매개변수를 하나씩 건드려 보려면 한 번 갱신할 때마다 수백만 번의 순전파가 필요합니다. 대신 *도함수*(derivative)는 각 매개변수에 대한 손실의 순간 변화율을 알려 주고, 모든 편미분을 모은 *그레이디언트*(gradient) 벡터는 가장 가파른 상승 방향을 짚어 주며, *연쇄 법칙*(chain rule)은 단 한 번의 역전파로 중첩된 층들에 걸친 그레이디언트를 조립합니다.

<!--en:5fdcc53c-->
이 절에서는 모든 숫자를 손으로 직접 검증할 수 있을 만큼 작은 선형 회귀 예제를 통해 도함수, 그레이디언트, 연쇄 법칙을 전개합니다. 이어서 :numref:`sec_autograd` 에서는 딥러닝 프레임워크가 임의의 프로그램에 대해 이 계산을 어떻게 자동화하는지 살펴보겠습니다.

<!--en:da5733be-->
## 도함수

<!--en:410f022f-->
### 극한으로서의 도함수

<!--en:c07f7586-->
매개변수가 하나뿐인 모델이 모든 표본에 대해 상수 값 $w$ 를 예측하며, 레이블이 $1$, $1$, $0$ 인 세 개의 훈련 예제에서 이 모델을 평가한다고 가정합시다. 제곱 오차를 모두 더하면 다음과 같습니다:

<!--en:1f3f0fd4-->
$w = 1$ 에서 손실은 $L(1) = 1$ 입니다:

<!--en:49143084-->
작은 섭동 $h \neq 0$ 에 대해 $L(w)$ 가 어떻게 반응하는지 살펴보기 위해 $h$ 를 $10^{-1}$ 에서 $10^{-5}$ 까지 줄여 가며 차분몫(difference quotient) $\frac{L(1+h) - L(1)}{h}$ 를 계산해 봅니다:

<!--en:4dbac01b-->
$L(1+h) = 1 + 2h + 3h^2$ 을 전개하면 $h \to 0$ 일 때 $\frac{L(1+h) - L(1)}{h} = 2 + 3h \to 2$ 임을 알 수 있습니다. 엄밀하게 $f: \mathbb{R} \rightarrow \mathbb{R}$ 에 대해 점 $x$ 에서의 $f$ 의 *도함수*(미분계수)는 다음 극한으로 정의됩니다:

<!--en:8965ea4d-->
기하학적으로 차분몫은 두 점 $P = (x, f(x))$ 와 $Q = (x+h, f(x+h))$ 를 지나는 *할선*(secant line)의 기울기이며, $h \to 0$ 일 때 할선은 기울기가 $f'(x)$ 인 점 $P$ 에서의 *접선*(tangent line)으로 회전합니다(:numref:`fig_calc_secant_tangent`).

<!--en:fc6c518d-->
![차분몫 $(f(x+h)-f(x))/h$ 는 두 점 $P$ 와 $Q$ 를 지나는 할선의 기울기입니다. $h \to 0$ 에 따라 $Q$ 가 $P$ 로 다가오면 할선은 점 $P$ 에서의 접선으로 바뀌며, 그 접선의 기울기가 $f'(x)$ 입니다.](../img/calculus-secant-tangent.svg)

<!--en:440f161e-->
모든 함수가 모든 점에서 미분 가능한 것은 아닙니다. 예를 들어 $|x|$ 는 $x = 0$ 에서 꺾인 모서리를 가집니다(왼쪽 기울기는 $-1$, 오른쪽 기울기는 $+1$). 더 심각하게도 이산적인 분류 정확도는 거의 모든 곳에서 평평하고($f'(x) = 0$) 예측이 뒤바뀌는 지점에서 불연속적으로 뛰어오르므로 아무런 그레이디언트 신호도 주지 못합니다. 바로 이 때문에 분류기는 교차 엔트로피처럼 매끄러운 대리 손실(surrogate loss)을 최소화하는 방식으로 훈련합니다(:numref:`fig_calc_surrogate`).

<!--en:0c1ae89c-->
![분류기가 맞았을 때 양수가 되는 점수 $z$ 에 대해 그린 0–1 오차(틀린 예측은 $1$, 맞은 예측은 $0$)와 매끄러운 대리 손실. 0–1 오차는 불연속 점프 양옆에서 평평하므로 기울기가 아무 정보도 주지 못하는 반면, 대리 손실은 모든 곳에서 아래로 기울어져 매개변수가 움직여야 할 방향을 알려 줍니다.](../img/calculus-surrogate-loss.svg)

<!--en:f6f622c0-->
### 미분 법칙

<!--en:7edc5a78-->
$y = f(x)$ 가 주어졌을 때 도함수는 $f'(x) = y' = \frac{dy}{dx} = \frac{df}{dx} = \frac{d}{dx} f(x) = Df(x)$ 등으로 표기합니다. 자주 쓰이는 기본 함수의 도함수는 다음과 같으며,

<!--en:d202ca95-->
미분 가능한 두 함수 $f, g$ 의 결합은 다음 법칙을 따릅니다:

<!--en:91fc6fb9-->
:numref:`fig_calc_product_rule` 에서는 가로세로가 $f(x) \times g(x)$ 인 직사각형의 넓이를 통해 곱의 미분법을 기하학적으로 보여 줍니다(전체 증명은 :numref:`sec_mdl-single_variable_calculus` 에 수록되어 있습니다). 이 법칙들을 $L(w) = 3w^2 - 4w + 2$ 에 적용하면 즉시 $L'(w) = 6w - 4$ 를 얻으며, 따라서 $L'(1) = 2$ 입니다.

<!--en:05e15158-->
![직사각형의 넓이로 본 곱의 미분법. $x$ 가 $h$ 만큼 커지면 두 변 $f(x)$ 와 $g(x)$ 는 각각 약 $f'(x) h$ 와 $g'(x) h$ 만큼 늘어나고, 전체 넓이는 얇은 직사각형 띠 두 개와 작은 $h$ 에서 무시할 수 있는 모서리 넓이 $f'(x) g'(x) h^2$ 만큼 증가합니다.](../img/calculus-product-rule.svg)

<!--en:aa98099f-->
### 일차 선형 근사와 최솟값

<!--en:ecac162d-->
$\frac{f(x+h) - f(x)}{h} \approx f'(x)$ 의 양변에 $h$ 를 곱하면 *일차 선형 근사*(first-order linear approximation)를 얻습니다:

<!--en:973eeb45-->
$L'(1) = 2 > 0$ 이므로 $w$ 를 줄이면 손실이 낮아집니다. 스텝 크기 $\eta = 0.1$ 로 도함수 반대 방향으로 이동하는 $w \leftarrow w - \eta L'(w)$ 를 적용하면 $w$ 가 $1$ 에서 $1 - 0.1(2) = 0.8$ 로 이동하고 손실 $L$ 은 $1$ 에서 $L(0.8) = 0.72$ 로 떨어지며, 이는 접선 예측값인 $1 + 2(-0.2) = 0.60$ 에 가깝습니다($0.12$ 의 차이는 생략된 이차 곡률 항 $3h^2$ 입니다). 매끄러운 함수의 모든 국소 최솟값에서는 접선이 수평($f'(x) = 0$)이어야 합니다. $L'(w) = 6w - 4 = 0$ 으로 놓으면 유일한 전역 최소화점인 $w^* = 2/3$, 즉 세 레이블 $1, 1, 0$ 의 표본 평균을 얻습니다.

<!--en:4658ee63-->
## 편미분과 그레이디언트

<!--en:7133f178-->
### 편미분

<!--en:74b944d0-->
이제 표본 세 개짜리 문제에 레이블 $1$, $1$, $0$ 과 짝지어진 스칼라 입력 $0$, $1$, $2$ 를 부여하고 아핀 직선 $w_1 + w_2 \cdot \textrm{input}$ 을 적합시켜 봅시다:

<!--en:7dbf47ff-->
다변수 함수 $y = f(x_1, \ldots, x_n)$ 에 대해 $x_i$ 에 관한 *편미분*(partial derivative)은 나머지 모든 변수를 고정한 채 오직 좌표 $i$ 에만 섭동을 가합니다:

<!--en:279daf91-->
$(w_1, w_2) = (1, 0)$ 에서 $w_2 = 0$ 으로 고정하면 $L(w_1, 0) = 3w_1^2 - 4w_1 + 2$ 이므로 $\frac{\partial L}{\partial w_1}(1, 0) = 2$ 이고, $w_1 = 1$ 로 고정하면 $L(1, w_2) = 5w_2^2 + 4w_2 + 1$(도함수 $10w_2 + 4$)이므로 $\frac{\partial L}{\partial w_2}(1, 0) = 4$ 입니다(:numref:`fig_calc_partial_slices`).

<!--en:991c3fdd-->
![$\mathbf{w} = (1, 0)$(검은 점) 근방에서 직선 모델의 손실 $L(w_1, w_2)$. $w_2 = 0$ 으로 고정하면 상수 모델의 손실인 주황색 곡선이 잘려 나오고, $w_1 = 1$ 로 고정하면 초록색 곡선이 잘려 나옵니다. 검은 점에서 두 곡선에 그은 접선(점선)의 기울기는 각각 $\partial L / \partial w_1 = 2$ 와 $\partial L / \partial w_2 = 4$ 입니다.](../img/calculus-partial-slices.svg)

<!--en:4716713d-->
선형 대수의 행렬–벡터 형식(:numref:`sec_linear-algebra`)으로 각 표본을 $\mathbf{X}$ 의 행 $(1, \textrm{input}_i)$ 로 적으면 다음과 같습니다:

<!--en:29578a16-->
`line_loss(w)`와 함께 `float64` 정밀도에서 한 번에 `w`의 좌표 하나씩을 $h = 10^{-6}$ 만큼 섭동시키는 유한 차분 보조 함수 `numerical_gradient(f, w, h=1e-6)`를 정의하면 이 편미분 값들을 수치적으로 검증할 수 있습니다:

<!--en:c3351956-->
$\mathbf{w} = (1, 0)$ 에서 `numerical_gradient(line_loss, w)`를 평가하면 절단 오차 $O(h) \approx 10^{-6}$ 범위 안에서 해석적 편미분 $(2, 4)$ 가 그대로 재현됩니다:

<!--en:f69ccbce-->
`numerical_gradient`는 매개변수 $n$ 개에 대해 $f$ 를 $n$ 번 추가로 평가해야 하므로 $n = 10^8$ 규모에서는 계산이 불가능해진다는 점에 유의하십시오.

<!--en:72af8e7f-->
### 유한 차분의 수치 정밀도 한계

<!--en:94c23282-->
또한 $h$ 가 지나치게 작으면 유한 차분은 부동 소수점 상쇄 오차를 겪습니다. 유한 정밀도 환경(`float64`에서 기계 엡실론 $\epsilon \approx 2.2 \times 10^{-16}$, `float32`에서 $\epsilon \approx 1.2 \times 10^{-7}$)에서 거의 같은 두 수 $f(x+h) - f(x)$ 를 빼면 앞자리 유효숫자들이 지워지고(*파국적 상쇄*(catastrophic cancellation)), 남은 $\sim \epsilon$ 크기의 반올림 잔차가 다시 $h$ 로 나누어집니다. 따라서 *절단 오차*($\propto h$)와 *반올림 오차*($\propto \epsilon / h$)가 서로 경쟁합니다:

<!--en:950c97dc-->
64비트 NumPy 산술과 딥러닝 기본 형식인 32비트 부동 소수점 형식을 비교하기 위해 스텝 격자 `h`를 `float32` 프레임워크 텐서 `h32`로 형변환합니다:

<!--en:17a8b425-->
이제(정확한 도함수가 $L'(1) = 2$ 인) $w = 1$ 에서 $61$ 개 모든 스텝 크기에 대해 `float64`(`h`)와 `float32`(`h32`) 양쪽으로 `quotient_error(loss, 1, 2, ...)`를 평가하고, 절단 오차 직선 $3h$ 와 `float32` 반올림 점근선 $\epsilon / h$ 를 함께 겹쳐 그립니다:

<!--en:0937cbaa-->
$3h \approx \epsilon / h$ 가 균형을 이루는 최적 스텝은 $h^* \approx \sqrt{\epsilon / 3}$ 에 놓이며, 이때 부동 소수점 형식 유효 자릿수의 절반을 잃게 됩니다(`float64`에서는 $h \approx 10^{-8}$ 에서 최소 오차 $\sim 10^{-8}$, `float32`에서는 $h \approx 10^{-4}$ 에서 최소 오차 $\sim 10^{-4}$). 연쇄 법칙을 통한 해석적 미분은 $O(n)$ 계산 비용과 $\sqrt{\epsilon}$ 정밀도 손실을 모두 피하며, `float64` 유한 차분은 단위 테스트에서 그레이디언트를 검증하는 용도로 남겨 둡니다.

<!--en:4f6e3e89-->
### 그레이디언트와 최대 경사 하강

<!--en:14b6cb3a-->
$f: \mathbb{R}^n \to \mathbb{R}$ 의 $n$ 개 편미분을 모두 모아 쌓으면($\mathbf{x}$ 와 형상이 같은) *그레이디언트* 벡터 $\nabla_{\mathbf{x}} f(\mathbf{x}) = (\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n})^\top$ 가 되며, 이는 :eqref:`eq_calculus-linear-1d` 의 근사를 동시 섭동 $\mathbf{h} \in \mathbb{R}^n$ 으로 일반화합니다:

<!--en:5c5f70c8-->
단위 벡터 $\mathbf{d}$ ($\|\mathbf{d}\|_2 = 1$) 방향으로 길이 $t > 0$ 만큼 이동하는 스텝 $\mathbf{h} = t\mathbf{d}$ 에 대해 :eqref:`eq_dot_cos` 의 관계를 적용하면 $f(\mathbf{x} + t\mathbf{d}) - f(\mathbf{x}) \approx t\,\|\nabla f(\mathbf{x})\|\cos\theta$ 를 얻습니다. 따라서 $\nabla f(\mathbf{x})$ 는 *최대 경사 상승* 방향($\theta = 0^\circ$)을 가리키고, $-\nabla f(\mathbf{x})$ 는 *최대 경사 하강* 방향($\theta = 180^\circ$)을 가리키며, $\nabla f(\mathbf{x})$ 는 점 $\mathbf{x}$ 를 지나는 등위 집합(등고선)에 수직입니다($\theta = 90^\circ$, :numref:`fig_calc_gradient_field`).

<!--en:b4eb400a-->
![직선 모델 손실 $L(w_1, w_2)$ 의 등고선. 그레이디언트(빨간색)는 시작점을 지나는 등고선에 수직이며 오르막 방향을 가리킵니다. $\mathbf{w} = (1, 0)$(검은 점)에서 출발한 $\eta = 0.1$ 경사 하강법(주황색)은 최소점을 곧장 향하지 않는 $-\nabla L$ 을 따라 출발해 지그재그로 최소점에 다가갑니다.](../img/calculus-gradient-field.svg)

<!--en:5b0e695d-->
이로부터 *경사 하강법*(gradient descent) $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$ 가 도출됩니다. $\mathbf{w} = (1, 0)$ 에서 학습률 $\eta = 0.1$ 로 한 스텝 이동하면 $(1, 0) - 0.1(2, 4) = (0.8, -0.4)$ 로 갱신되어 손실이 $1.0$ 에서 $0.4$ 로 줄어듭니다. 그런데 :numref:`fig_calc_gradient_field` 에서 최대 경사 하강 방향은 왜 전역 최소점 $\mathbf{w}^* = (7/6, -1/2)$ 를 곧장 가리키지 않고 골짜기를 가로질러 지그재그로 움직일까요? “가장 가파르다”는 기준이 유클리드 스텝 길이 $\|\mathbf{h}\|_2$ 당 변화량으로 측정되어 각 좌표의 단위에 좌우되기 때문입니다. 특성 축 하나를 늘이면 등고선이 납작해지면서 $-\nabla L$ 이 최소점에서 비스듬히 틀어지며, 바로 이 때문에 실무에서 특성 표준화(:numref:`sec_pandas`)와 곡률 선조건화(:numref:`chap_optimization`)가 그토록 중요합니다.

<!--en:dba3e234-->
### 행렬 미적분 항등식

<!--en:48b96484-->
세 가지 벡터 그레이디언트 항등식(:numref:`sec_mdl-matrix-calculus`)을 사용하면 성분을 일일이 풀어 쓰지 않고도 벡터 식을 바로 미분할 수 있습니다:

<!--en:43c872a0-->
$L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2 = \mathbf{w}^\top(\mathbf{X}^\top\mathbf{X})\mathbf{w} - 2(\mathbf{X}^\top\mathbf{y})^\top\mathbf{w} + \mathbf{y}^\top\mathbf{y}$ 를 전개하고 위 공식들을 적용하면 다음을 얻습니다:

<!--en:67a5b0f2-->
말로 풀면, 그레이디언트의 각 성분은 $\mathbf{X}$ 의 대응 특성 열과 잔차 벡터 $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ 사이 점곱의 두 배입니다. 최적점 $\nabla L(\mathbf{w}^*) = \mathbf{0}$ 에서는 예측 오차가 모든 특성과 직교합니다.

<!--en:ce6ecec8-->
## 연쇄 법칙

<!--en:6f8e0b0d-->
심층 신경망은 수많은 층을 중첩해 합성한 $y = f_L(f_{L-1}(\cdots f_1(\mathbf{x})\cdots))$ 형태를 띱니다. 합성 함수를 일일이 전개하지 않고 미분할 수 있게 해 주는 도구가 바로 *연쇄 법칙*(chain rule)입니다.

<!--en:ec5a11eb-->
스칼라 함수 $z = f(u)$ 와 $u = g(x)$ 에서는 변화율이 서로 곱해집니다: $\frac{dz}{dx} = \frac{dz}{du}\frac{du}{dx}$. 더 일반적으로 $z = f(u_1, \ldots, u_m)$ 이고 각 $u_j = g_j(x_1, \ldots, x_n)$ 일 때는 각 경로 $x_i \to u_j \to z$ 를 따라 변화율을 곱한 뒤 모든 병렬 경로에 대해 더합니다:

<!--en:04b6fd58-->
여기서 $\mathbf{J} \in \mathbb{R}^{m \times n}$ 은 $\mathbf{x}$ 에 대한 $\mathbf{u}$ 의 *야코비 행렬*(Jacobian matrix)이며 각 원소는 $J_{ji} = \frac{\partial u_j}{\partial x_i}$ 입니다. 아핀 사상 $\mathbf{u} = \mathbf{A}\mathbf{x} - \mathbf{y}$ 의 야코비 행렬은 단순히 $\mathbf{J} = \mathbf{A}$ 입니다.

<!--en:c0949c8c-->
작은 예제를 손으로 직접 풀어 볼 가치가 있습니다. $u = x_1 x_2$, $v = x_2^2$ 일 때 $z = u^2 + v$ 를 $(x_1, x_2) = (1, 2)$ 에서 평가해 봅시다. 입력 $x_2$ 는 $u$ 를 거치는 경로와 $v$ 를 거치는 경로 두 갈래로 $z$ 에 도달합니다(:numref:`fig_calc_chain_paths`). 각 경로는 국소 도함수들의 곱만큼 기여하고 두 기여분이 더해져 $\partial z / \partial x_2 = 4 \cdot 1 + 1 \cdot 4 = 8$ 이 됩니다.

<!--en:02554915-->
![$(x_1, x_2) = (1, 2)$ 에서 $u = x_1 x_2$, $v = x_2^2$ 일 때 $z = u^2 + v$ 의 연쇄 법칙. 각 상자는 변수의 값(검은색)과 그 변수에 대한 $z$ 의 미분값(빨간색)을 보여 주며, 빨간색 화살표에는 국소 도함수가 적혀 있습니다. 도함수는 경로를 따라 곱해지고, $x_2$ 에서처럼 두 경로가 만나는 지점에서 더해집니다.](../img/calculus-parallel-dag.svg)

<!--en:f63a3677-->
직선 손실 $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 을 두 단계, 즉 (1) 야코비 행렬이 $\mathbf{J} = \mathbf{X}$ 인 안쪽 잔차 $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ 와 (2) 그레이디언트가 $\nabla_{\mathbf{r}} L = 2\mathbf{r}$ 인 바깥쪽 제곱 노름 $L = \|\mathbf{r}\|^2$ 으로 분해하면, 다변수 연쇄 법칙이 두 번의 패스만으로 $\nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r})$ 를 복원합니다:

<!--en:6936402f-->
*순전파*(forward pass)는 $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ 와 $L = \mathbf{r}^\top\mathbf{r}$ 를 계산하고, *역전파*(backward pass, backpropagation)는 $2\mathbf{r}$ 에 $\mathbf{X}^\top$ 를 곱하여 대략 순전파 한 번 수준의 비용으로 모든 매개변수에 대한 정확한 그레이디언트를 구합니다. 다음 :numref:`sec_autograd` 에서는 이 기계적인 역전파 계산을 프레임워크의 자동 미분 엔진에 맡겨 보겠습니다.

<!--en:30ac03ff-->
## 요약

<!--en:825f904e-->
도함수 $f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$ 는 접선의 기울기와 국소 선형 근사 $f(x+h) \approx f(x) + f'(x)h$ 를 제공합니다. $f: \mathbb{R}^n \to \mathbb{R}$ 에 대해 그레이디언트 $\nabla_{\mathbf{x}} f(\mathbf{x})$ 는 모든 편미분을 모은 벡터로 $f(\mathbf{x}+\mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h}$ 를 만족하며(등고선에 수직인) 최대 경사 상승 방향을 가리켜 경사 하강법 $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$ 의 근거가 됩니다. $O(n)$ 번의 함수 평가가 필요하고 파국적 상쇄($\sim \sqrt{\epsilon}$)로 정밀도를 잃는 유한 차분과 달리, 다변수 연쇄 법칙 $\nabla_{\mathbf{x}} z = \mathbf{J}^\top \nabla_{\mathbf{u}} z$ 는 단 한 번의 역방향 패스(*역전파*)로 손실에서 모든 매개변수까지 정확한 그레이디언트를 역방향 전파합니다.

<!--en:2294243a-->
## 연습 문제

<!--en:11ffcb1a-->
1. **밑과 지수가 모두 변할 때 $x^x$ 미분하기**. $x > 0$ 에 대해 밑과 지수 양쪽에 모두 $x$ 가 등장하는 함수 $f(x) = x^x$ 를 생각해 봅시다.
    1. 거듭제곱 미분법만 적용하는 것(지수를 상수로 취급해 $x \cdot x^{x-1} = x^x$ 를 얻음)과 지수함수 미분법만 적용하는 것(밑을 상수로 취급해 $x^x \log x$ 를 얻음)이 왜 둘 다 틀렸는지 설명하십시오.
    1. $x^x = e^{x \log x}$ 로 다시 쓰고 연쇄 법칙과 곱의 미분법을 적용하여 $f'(x)$ 를 구하십시오. 실제 도함수가 소문제 1에서 구한 두 순진한 답의 *합*이 된다는 점에 주목하고, $u = x, v = x$ 경로를 따라 $g(u, v) = u^v$ 에 이변수 연쇄 법칙을 적용하여 왜 이러한 결과가 나오는지 설명하십시오.

<!--en:e70f34e9-->
1. **제곱 오차가 평균을 내고 절댓값 오차가 중앙값을 내는 이유**. 단일 매개변수 모델이 스칼라 레이블 $y_1, \ldots, y_n$ 을 가진 $n$ 개의 훈련 예제에 대해 상수 값 $w \in \mathbb{R}$ 를 예측한다고 가정합시다.
    1. 제곱 오차 합 $L_2(w) = \sum_{i=1}^n (w - y_i)^2$ 을 $w$ 에 대해 미분하여 도함수를 0으로 놓고, 유일한 최소화점이 표본 *평균* $w^* = \frac{1}{n}\sum_{i=1}^n y_i$ 임을 증명하십시오.
    1. 이제 절댓값 오차 합 $L_1(w) = \sum_{i=1}^n |w - y_i|$ 를 생각해 봅시다. 어느 레이블 $y_i$ 와도 같지 않은 임의의 점 $w$ 에서 도함수 $L_1'(w)$ 가 ‘$w$ 보다 엄격히 작은 레이블의 개수 빼기 $w$ 보다 엄격히 큰 레이블의 개수’와 같음을 보이십시오. $L_1'(w)$ 가 존재하지 않는 $w$ 의 값은 어디입니까? 이로부터 $\{y_1, \ldots, y_n\}$ 의 임의의 표본 *중앙값*이 $L_1(w)$ 를 최소화한다는 결론을 도출하십시오.
    1. 네 개의 레이블 $\{1, 1, 0, 10\}$ 에 대해 $L_2$ 최소화점(평균)과 $L_1$ 최소화점(중앙값)을 각각 구하십시오. 이상치 레이블 $10$ 이 손상되어 $100$ 으로 바뀌면 각 최소화점은 어떻게 변합니까?

<!--en:8d227e94-->
1. **유클리드 노름의 그레이디언트**. 영벡터가 아닌 임의의 벡터 $\mathbf{x} \neq \mathbf{0}$ 에 대해 제곱하지 않은 유클리드 노름 $f(\mathbf{x}) = \|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^n x_i^2}$ 의 그레이디언트 $\nabla_{\mathbf{x}} f(\mathbf{x})$ 를 구하고, 그레이디언트가 존재하는 모든 점에서 $\|\nabla_{\mathbf{x}} f(\mathbf{x})\|_2 = 1$ 임을 확인하십시오. 원점 $\mathbf{x} = \mathbf{0}$ 에서는 그레이디언트에 어떤 일이 일어나며 그 이유는 무엇입니까?

<!--en:5253e0cf-->
1. **경사 하강법의 스텝 크기 안정성**. 학습률 $\eta > 0$ 인 경사 하강법 갱신식 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta \nabla f(\mathbf{x}_k)$ 로 등방성 이차 그릇 함수 $f(\mathbf{x}) = \|\mathbf{x}\|_2^2$ 을 최소화하는 문제를 살펴봅시다.
    1. $\mathbf{x}_0 = (1, 1)^\top$ 에서 출발하여 세 가지 학습률 $\eta = 0.1$, $\eta = 1.0$, $\eta = 2.0$ 각각에 대해 한 스텝 후의 $\mathbf{x}_1$ 과 새로운 목적 함수 값 $f(\mathbf{x}_1)$ 을 계산하십시오.
    1. $\mathbf{x}_{k+1}$ 을 $\mathbf{x}_k$ 와 $\eta$ 에 대한 닫힌 형식(closed form)으로 나타내십시오. 영벡터가 아닌 임의의 시작점 $\mathbf{x}_k \neq \mathbf{0}$ 에서 경사 하강법 스텝이 $f(\mathbf{x})$ 를 엄격히 감소시키는 학습률 $\eta > 0$ 의 범위는 무엇입니까? 단 한 스텝 만에 전역 최소점 $\mathbf{x}^* = \mathbf{0}$ 으로 곧장 도약하는 특별한 $\eta$ 값은 무엇이며, $\eta > 1$ 일 때는 어떤 현상이 벌어집니까?
    1. $f(\mathbf{x}) = \|\mathbf{x}\|_2^2$ 의 경우와 일반적인 미분 가능 목적 함수 $f$ 의 경우 각각에 대해 경사 하강법 스텝이 매개변수 벡터를 변화시키지 않는($\mathbf{x}_{k+1} = \mathbf{x}_k$) 정류점 $\mathbf{x}$ 의 조건을 규명하십시오.

<!--en:2aa487b4-->
1. [code] **중심 차분 대 전방 차분**. ● 이 절에서 분석한 단측 *전방 차분*(forward difference) $\frac{f(x+h) - f(x)}{h}$ 은 절단 오차가 $O(h)$ 입니다. 대칭적인 *중심 차분*(central difference)

   $$\frac{f(x+h) - f(x-h)}{2h}$$

   은 $x+h$ 와 $x-h$ 에서 $f$ 를 평가하여 $O(h)$ 이차 항들이 서로 상쇄되게 만듭니다. 중심 차분 버전의 `quotient_error`를 작성하고 `float64`에서 로그 간격의 $h$ 격자 전체에 걸쳐 평가하십시오.
    1. $w = 1$ 에서 이차 손실 $L(w) = 3w^2 - 4w + 2$ 에 대해 전방 차분과 중심 차분의 오차 곡선을 동일한 로그–로그 축 위에 그리십시오. 이차 함수에서는 왜 $h = 10^{-1}$ 처럼 큰 스텝에서도 중심 차분 오차가 곧장 기계 엡실론($\sim 10^{-16}$) 수준으로 떨어집니까?
    1. 이제 이차 함수가 아닌 $f(x) = e^x$ 에 대해 $x = 0$($f'(0) = 1$)에서 같은 비교를 반복하십시오. 큰 $h$ 영역에서 중심 차분 절단 오차 가지의 기울기를 기울기가 $1$ 인 전방 차분 가지와 비교하고, 각 방법의 최적 스텝 크기 $h^*$ 와 달성 가능한 최소 오차를 찾은 뒤 테일러 전개 $e^{\pm h} = 1 \pm h + \frac{h^2}{2} \pm \frac{h^3}{6} + \cdots$ 를 이용해 두 결과를 설명하십시오.

<!--en:d457ddb3-->
1. [code] **`float64` 대 `float32`에서의 그레이디언트 검증**. ● 유한 차분은 훈련에 쓰기에는 너무 느리지만, 중심 유한 차분은 손으로 유도한 도함수나 커스텀 커널 그레이디언트를 단위 테스트할 때 표준 기준(gold standard)으로 쓰입니다.
    1. 중심 차분으로 $f: \mathbb{R}^n \to \mathbb{R}$ 의 $\nabla f(\mathbf{x})$ 를 추정하는 함수 `central_gradient(f, x, h=1e-5)`를 작성하십시오. 이를 `float64`에서 사용하여 무작위 *비대칭* $5 \times 5$ 행렬 $\mathbf{A}$ 와 무작위 벡터 $\mathbf{x} \in \mathbb{R}^5$ 에서 이차 형식 그레이디언트 항등식 $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ 를 테스트하고, 다섯 좌표에 걸친 최대 상대 오차를 보고하십시오.
    1. 이제($\mathbf{A}$ 가 대칭이 아님을 잊었을 때 흔히 저지르는 실수인) *버그 있는* 공식 $2\mathbf{A}\mathbf{x}$ 에 대해 같은 검증을 실행하십시오. 이때 상대 오차는 얼마나 큽니까?
    1. 마지막으로 프레임워크 텐서를 사용하여 32비트 `float32`에서 $h \in \{10^{-1}, 10^{-2}, \ldots, 10^{-6}\}$ 에 걸쳐 올바른 공식 $(\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ 의 검증을 반복하십시오. `float32`에서 가장 작은 상대 오차를 달성하는 $h$ 는 무엇이며, 왜 전방 차분 최적값인 $h^* \approx 10^{-4}$ 와 다른지, 그리고 `float32`에서 올바른 그레이디언트 구현과 버그 있는 구현을 깔끔하게 구분해 주는 상대 오차 임곗값은 얼마인지 답하십시오.

<!--en:f162ccbe-->
[토론](https://d2l.discourse.group/t/32)

<!--en:c02ea5db-->
[토론](https://d2l.discourse.group/t/33)

<!--en:6e9d2b15-->
[토론](https://d2l.discourse.group/t/197)

<!--en:1575f8ea-->
[토론](https://d2l.discourse.group/t/17969)

<!--en:0cc0fd39-->
미분학: 도함수, 그레이디언트, 야코비 행렬, 연쇄 법칙<br>**국소 선형 근사 · 접선 기울기 · 최대 경사 하강 · 계산 DAG · 유한 차분의 한계**

<!--en:9b0361c4-->
::: {.slide title="미적분이 학습을 이끄는 이유: 최적화의 나침반"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:b0b2ea51-->
- **평평한 0–1 정확도를 대체하는 매끄러운 대리 손실**: 계단 함수 오차는 거의 모든 곳에서 기울기가 0이지만, 매끄러운 손실(교차 엔트로피, MSE)은 국소 접선 $f(x+h) \approx f(x) + f'(x)h$ 를 제공한다.

<!--en:7233b752-->
- **그레이디언트 1회 대 $d+1$ 회 탐색**: 가중치 $d = 10^9$ 개를 하나씩 건드리면 순전파가 $10^9$ 번 필요하지만, $\nabla_{\mathbf{w}}\mathcal{L}$ 은 역전파 한 번으로 $d$ 개 모든 좌표의 오르막 방향을 알려 준다.

<!--en:83777c05-->
::: {.slide title="할선 기울기에서 도함수로"}

<!--en:bd012d73-->
[일변수 미분학]{.kicker}

<!--en:fbf2101b-->
- **도함수** $f'(x)$ 는 순간 변화율, 즉 $h \to 0$ 일 때 $(x, f(x))$ 와 $(x+h, f(x+h))$ 를 잇는 **할선 기울기**의 극한이다:
  $$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

<!--en:fd6e97a0-->
- $w = 1$ 에서 $L(w) = 3w^2 - 4w + 2$ 에 대해 $L(1+h) = 1 + 2h + 3h^2$ 을 전개하면 $\frac{L(1+h)-L(1)}{h} = 2 + 3h \to 2$ 가 된다:

<!--en:2de1039e-->
::: {.slide title="국소 선형 근사로서의 접선 시각화"}

<!--en:2e4fe053-->
[국소 선형성]{.kicker}

<!--en:9b1d2771-->
- **$a$ 근방의 일차 테일러 전개**:
  $$f(x) \approx f(a) + f'(a)(x - a)$$
  $w = 1$ ($L(1) = 1$, $L'(1) = 2$)에서 접선은 $T(w) = 1 + 2(w - 1) = 2w - 1$ 이다.

<!--en:53adeff8-->
- **국소 선형성이 경사 하강법을 정당화하는 이유**: 학습률 $\eta > 0$ 인 작은 스텝 $\Delta w = -\eta L'(w)$ 에 대해:
  $$L\big(w - \eta L'(w)\big) \approx L(w) - \eta \big[L'(w)\big]^2 < L(w)$$

<!--en:c87398d1-->
- $w = 1$ 에서 $\eta = 0.1$ 로 이동하면 $w = 1 - 0.1(2) = 0.8$ 이 되어 $L$ 이 $1.0$ 에서 $0.72$ 로 감소한다(접선 예측값: $0.60$). $L'(w^*) = 6w^* - 4 = 0$ 으로 놓으면 전역 최솟값 $w^* = 2/3$ 를 찾는다.

<!--en:d422adfc-->
::: {.slide title="기본 미분 공식과 곱의 미분법"}

<!--en:8761149c-->
[해석적 미분]{.kicker}

<!--en:65cfcb23-->
| 함수 | 도함수 $\frac{d}{dx}$ | 법칙 | 공식 |

<!--en:3ae81821-->
| 상수 $C$ | $0$ | **선형성** | $(\alpha u + \beta v)' = \alpha u' + \beta v'$ |

<!--en:48112488-->
| 거듭제곱 $x^n$ | $n x^{n-1}$ | **곱의 법칙** | $(u\,v)' = u'v + u\,v'$ |

<!--en:3def97e7-->
| 지수 $e^x$ | $e^x$ | **몫의 법칙** | $(u/v)' = (u'v - u\,v')/v^2$ |

<!--en:df4c84c5-->
| 로그 $\ln x$ | $1/x$ | **$3w^2 - 4w + 2$** | $3(2w) - 4(1) = 6w - 4$ |

<!--en:f94a93c3-->
- **곱의 법칙 기하학**: 직사각형 $f(x)g(x)$ 를 $h$ 만큼 늘이면 두 띠 $g(x)f'(x)h + f(x)g'(x)h$ 와 $h \to 0$ 에서 사라지는 $O(h^2)$ 모서리가 더해진다.

<!--en:ef667715-->
::: {.slide title="편미분: 다변수 곡면 자르기"}

<!--en:a36b8745-->
[다변수 미분학]{.kicker}

<!--en:f0c122a0-->
- $f: \mathbb{R}^n \to \mathbb{R}$ 에 대해 **편미분** $\frac{\partial f}{\partial x_i}$ 는 $x_i$ 를 제외한 모든 좌표를 고정하고 1차원 단면의 기울기를 측정한다:
  $$\frac{\partial f}{\partial x_i} = \lim_{h \to 0} \frac{f(x_1, \ldots, x_i + h, \ldots, x_n) - f(x_1, \ldots, x_n)}{h}$$

<!--en:9747374f-->
- $\mathbf{w} = (1, 0)$ 에서 직선 손실 $L(w_1, w_2) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 의 단면을 자르면 $L(w_1, 0) = 3w_1^2 - 4w_1 + 2$, $L(1, w_2) = 5w_2^2 + 4w_2 + 1$ 이므로 $\frac{\partial L}{\partial w_1} = 2$, $\frac{\partial L}{\partial w_2} = 4$ 이다:

<!--en:4ea1b61f-->
::: {.slide title="그레이디언트 벡터: 최대 경사 상승·하강과 등고선"}

<!--en:3353e0e3-->
[그레이디언트 기하]{.kicker}

<!--en:74437d8b-->
- $n$ 개 편미분을 모두 쌓으면 **그레이디언트** $\nabla_{\mathbf{x}} f(\mathbf{x}) = \big[\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n}\big]^\top \in \mathbb{R}^n$ 이 된다.

<!--en:0f24fd93-->
- 코시–슈바르츠 부등식에 의해 $\nabla f(\mathbf{x})$ 와 각도 $\theta$ 를 이루는 단위 벡터 $\mathbf{u}$ 방향의 변화율은 $D_{\mathbf{u}} f(\mathbf{x}) = \nabla f(\mathbf{x})^\top \mathbf{u} = \|\nabla f(\mathbf{x})\|_2 \cos\theta$ 이다:
  - **최대 경사 상승($\theta = 0^\circ$)**: $\nabla f(\mathbf{x})$ 는 정오르막을 가리킨다.
  - **최대 경사 하강($\theta = 180^\circ$)**: $-\nabla f(\mathbf{x})$ 는 정내리막을 가리킨다.
  - **등고선에 직교($\theta = 90^\circ$)**: 등고선 $f(\mathbf{x}) = c$ 를 따라서는 $D_{\mathbf{u}} f = 0$ 이다.

<!--en:17539517-->
::: {.slide title="다변수 선형 근사와 경사 하강법 스텝"}

<!--en:106df48d-->
[일차 최적화]{.kicker}

<!--en:8cf03165-->
$n$ 개 좌표를 모두 동시에 $\boldsymbol{\epsilon} \in \mathbb{R}^n$ 만큼 섭동시키면 모든 축의 선형 변화량이 합산된다:

<!--en:8a82567b-->
- **보장된 국소 감소**: 작은 학습률 $\eta > 0$ 으로 경사 하강 스텝 $\boldsymbol{\epsilon} = -\eta \nabla_{\mathbf{x}} f(\mathbf{x})$ 를 택하면:
  $$f\big(\mathbf{x} - \eta \nabla_{\mathbf{x}} f(\mathbf{x})\big) \approx f(\mathbf{x}) - \eta \big\|\nabla_{\mathbf{x}} f(\mathbf{x})\big\|_2^2 \le f(\mathbf{x})$$

<!--en:2421b398-->
- $\nabla_{\mathbf{x}} f(\mathbf{x}) \neq \mathbf{0}$ 이고 선형 근사가 유효할 만큼 $\eta$ 가 충분히 작으면 매 스텝 $f$ 가 순감소한다.

<!--en:623ff18a-->
- **경사 하강법이 지그재그로 움직이는 이유**: 직선 모델에서 $\mathbf{w}_0 = [1, 0]^\top$ 일 때 $\nabla L(\mathbf{w}_0) = [2, 4]^\top$ 이며, $\eta = 0.1$ 한 스텝은 다음과 같이 갱신한다:
  $$\mathbf{w}_1 = \begin{bmatrix} 1 \\ 0 \end{bmatrix} - 0.1 \begin{bmatrix} 2 \\ 4 \end{bmatrix} = \begin{bmatrix} 0.8 \\ -0.4 \end{bmatrix}, \quad L(\mathbf{w}_1) = 0.40 < 1.0$$

<!--en:37669c17-->
- $-\nabla L$ 이 중심점 $\mathbf{w}^* = [7/6, -1/2]^\top$ 를 향하는 대신 *타원형* 등고선에 수직이므로 궤적이 골짜기를 따라 지그재그로 내려간다.

<!--en:a3bdabb4-->
::: {.slide title="다변수 연쇄 법칙과 계산 DAG"}

<!--en:f5f26c40-->
[합성과 DAG]{.kicker}

<!--en:073f9d6b-->
- **단일 경로 연쇄 법칙**: $z = f(u)$ 이고 $u = g(x)$ 이면 경로 $x \to u \to z$ 를 따라 국소 민감도가 곱해진다:
  $$\frac{dz}{dx} = \frac{dz}{du}\frac{du}{dx}$$

<!--en:c1ea5a0b-->
- **DAG 위의 다변수 연쇄 법칙**: $y = f(\mathbf{u})$ 가 중간 노드 $u_1, \ldots, u_m$ 에 의존하고 각 $u_i = g_i(\mathbf{x})$ 가 입력 $x_1, \ldots, x_n$ 에 의존할 때:
  $$\frac{\partial y}{\partial x_j} = \sum_{i=1}^m \frac{\partial y}{\partial u_i} \frac{\partial u_i}{\partial x_j} \quad \Longleftrightarrow \quad \nabla_{\mathbf{x}} y = \mathbf{J}^\top \nabla_{\mathbf{u}} y$$

<!--en:3f877869-->
- **그래프 규칙**: $x_j$ 에서 $y$ 로 가는 각 유향 경로를 따라 간선 가중치(국소 도함수)를 곱한 뒤 **모든 병렬 경로에 대해 합산**한다.

<!--en:ef967a43-->
::: {.slide title="예제 풀이: 계산 DAG에서 병렬 경로 합산하기"}

<!--en:554e0ed7-->
[다변수 연쇄 법칙 실습]{.kicker}

<!--en:f5ceab83-->
$(x_1, x_2) = (1, 2)$ 에서 $u = x_1 x_2$, $v = x_2^2$ 일 때 $z = u^2 + v$:

<!--en:701e3104-->
- **순전파(파란색)**: $u = 2,\; v = 4 \implies z = 2^2 + 4 = 8$.

<!--en:0f568de6-->
- **역전파(빨간색)**: 상위 수반 도함수(adjoint)는 $\frac{\partial z}{\partial u} = 2u = 4$ 및 $\frac{\partial z}{\partial v} = 1$:
  $$\frac{\partial z}{\partial x_1} = 4 \cdot 2 = 8, \quad \frac{\partial z}{\partial x_2} = 4(1) + 1(4) = 8$$

<!--en:6098f9b6-->
- $\frac{\partial z}{\partial u} = 4$ 를 재사용하므로 $z(x_1, x_2)$ 를 기호적으로 전개할 필요가 없다.

<!--en:710b680e-->
::: {.slide title="행렬 미적분 항등식과 벡터 함수 야코비 행렬"}

<!--en:08e5232d-->
[벡터 및 행렬 미적분]{.kicker}

<!--en:ed87852b-->
| 표현식 | 함수 $f(\mathbf{x})$ | 그레이디언트 / 야코비 행렬 | 딥러닝 활용 |

<!--en:f7baacb3-->
| **선형 형식** | $\mathbf{a}^\top \mathbf{x}$ | $\nabla_{\mathbf{x}}(\mathbf{a}^\top \mathbf{x}) = \mathbf{a}$ | 선형 뉴런 $\mathbf{w}^\top \mathbf{x} + b$ |

<!--en:0569b947-->
| **이차 형식** | $\mathbf{x}^\top \mathbf{A} \mathbf{x}$ | $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ | 헤세 항($\mathbf{A} = \mathbf{A}^\top$ 이면 $2\mathbf{A}\mathbf{x}$) |

<!--en:1cd38ae2-->
| **제곱 $L_2$ 노름** | $\|\mathbf{x}\|_2^2 = \mathbf{x}^\top \mathbf{x}$ | $\nabla_{\mathbf{x}}\|\mathbf{x}\|_2^2 = 2\mathbf{x}$ | 가중치 감쇠 및 MSE 잔차 |

<!--en:ad10c17c-->
| **최소제곱법** | $\|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2$ | $\nabla_{\mathbf{w}} L = 2\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ | 선형 회귀 배치 그레이디언트 |

<!--en:441ef7f1-->
| **벡터 사상** | $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ | $\mathbf{J}_{\mathbf{f}}(\mathbf{x}) \in \mathbb{R}^{m \times n},\; (\mathbf{J}_{\mathbf{f}})_{ij} = \frac{\partial f_i}{\partial x_j}$ | 층 연쇄: $\mathbf{J}_{\mathbf{f} \circ \mathbf{g}} = \mathbf{J}_{\mathbf{f}}\mathbf{J}_{\mathbf{g}}$ |

<!--en:4c9b0701-->
임의의 아핀 사상 $\mathbf{u} = \mathbf{A}\mathbf{x} + \mathbf{b}$ 에서 $\mathbf{J}_{\mathbf{u}}(\mathbf{x}) = \mathbf{A}$ 이므로, $\nabla_{\mathbf{u}} y$ 를 역방향으로 전파하면 $\mathbf{A}^\top$ 가 곱해진다: $\nabla_{\mathbf{x}} y = \mathbf{A}^\top \nabla_{\mathbf{u}} y$.

<!--en:dc5877d2-->
::: {.slide title="연쇄 법칙에서 역전파로: 벡터–야코비 곱(VJP)"}

<!--en:37c3ee3d-->
[순전파와 역전파]{.kicker}

<!--en:abcf1fe8-->
- **2단계 그래프($\mathbf{w} \to \mathbf{r} \to L$)**: 순전파가 $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ 와 $L = \|\mathbf{r}\|_2^2$ 을 계산한다.

<!--en:2c7c60c4-->
- **역방향 VJP**: $O(mn)$ FLOPs 만에 $\nabla_{\mathbf{r}} L = 2\mathbf{r}$ 를 $\nabla_{\mathbf{w}} L = \mathbf{X}^\top (2\mathbf{r})$ 로 전파한다:

<!--en:67634904-->
::: {.slide title="왜 수치적 유한 차분을 그냥 쓰지 않을까?"}

<!--en:01e101ba-->
[수치 미분 대 해석적 미분]{.kicker}

<!--en:2a67ea66-->
$f'(x) \approx \frac{f(x+h) - f(x)}{h}$ 근사는 딥러닝에서 **두 가지 치명적 결함**을 지닌다:

<!--en:45c0f3f8-->
1. **수치적 V자 오차 곡선**:
   - **너무 큰 $h$**: 테일러 절단 오차가 $O(h)$ 로 커진다(중심 차분은 $O(h^2)$).
   - **너무 작은 $h$**: 거의 같은 부동 소수점 $f(x+h) - f(x)$ 의 뺄셈이 가수부 비트를 지워 버린다(**파국적 상쇄**, 오차 $\sim \epsilon / h$, `float32` 유효 숫자를 $\sim 4$ 자리로 제한).

<!--en:b6cf0bff-->
2. **계산 비용의 $O(d)$ 폭증**: 가중치 $d = 10^9$ 개를 섭동시키려면 스텝당 **순전파가 $10^9 + 1$ 번** 필요하지만, 역방향 모드 자동 미분(§{sec_autograd})은 **역전파 한 번**이면 충분하다.

<!--en:8e717126-->
::: {.slide title="개념 확인: 그레이디언트, 등고선, 연쇄 법칙"}

<!--en:929b7671-->
[이해도 점검]{.kicker}

<!--en:fc0740c9-->
1. **그레이디언트 기하**: $\mathbf{x} = (1, 2)$ 에서 $\nabla f(\mathbf{x}) = [3, -4]^\top$ 일 때 **최대 경사 하강** 단위 벡터 $\mathbf{u}^*$, 변화율 $D_{\mathbf{u}^*} f(\mathbf{x})$, 등고선에 접하는 벡터는 무엇인가?

<!--en:db4a526f-->
2. **행렬 미적분 함정**: 비대칭 행렬 $\mathbf{A} = [[1, 2], [0, 1]]$ 과 $\mathbf{x} = [1, 1]^\top$ 에 대해 $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x})$ 는 무엇이며, 왜 $2\mathbf{A}\mathbf{x}$ 는 틀렸는가?

<!--en:f068524e-->
3. **심층 신경망 규모**: 매개변수 $d = 10^8$ 개일 때 스텝당 중심 차분과 역전파는 각각 순전파가 몇 번 필요한가?

<!--en:557b98b6-->
**정답**:

<!--en:13e7aad7-->
1. $\|\nabla f\|_2 = 5 \implies \mathbf{u}^* = \mathbf{[-3/5,\, 4/5]^\top}$, 변화율은 $-\|\nabla f\|_2 = \mathbf{-5}$ 이다. 접선 벡터: $\mathbf{[4, 3]^\top}$ ($3(4) - 4(3) = 0$).

<!--en:c9c83500-->
2. $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x} = \mathbf{[4, 4]^\top}$($\mathbf{A} \neq \mathbf{A}^\top$ 이므로 $2\mathbf{A}\mathbf{x} = [6, 2]^\top$ 는 전치된 곱의 미분법 항을 놓친다).

<!--en:06c13fb1-->
3. 중심 차분은 **순전파 $2d = 2 \times 10^8$ 번**이 필요하지만, 역전파는 **순전파 1번 + 역전파 1번**(순전파 1회의 $\approx 2\text{--}3\times$ 비용)이면 된다.

<!--en:0ce49791-->
::: {.slide title="요약: 미적분 대상, 형상, 기하 의미, 최적화 역할"}

<!--en:c5a222f8-->
[핵심 정리]{.kicker}

<!--en:4db68606-->
| 미적분 대상 | 수식 | 형상 | 기하학적 의미 | 딥러닝 역할 |

<!--en:3d998d7e-->
| **도함수** $f'(x)$ | $\lim_{h \to 0} \frac{f(x+h)-f(x)}{h}$ | `()` | $x$ 에서의 접선 기울기 | 1D 선형 근사 $f(x+h) \approx f(x) + f'(x)h$ |

<!--en:66674809-->
| **편미분** $\frac{\partial f}{\partial x_i}$ | $x_{j \neq i}$ 고정 시 도함수 | `()` | 축 $i$ 단면 기울기 | 단일 가중치 $w_i$ 에 대한 손실 민감도 |

<!--en:4d8c76bd-->
| **그레이디언트** $\nabla_{\mathbf{x}} f(\mathbf{x})$ | $[\partial f/\partial x_1, \ldots, \partial f/\partial x_n]^\top$ | **`(n,)`** | 등고선에 $\perp$ 인 오르막 | 하강 스텝 $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla_{\mathbf{w}}\mathcal{L}$ |

<!--en:2d9a0cbf-->
| **야코비 행렬** $\mathbf{J}_{\mathbf{f}}(\mathbf{x})$ | $(\mathbf{J}_{\mathbf{f}})_{ij} = \partial f_i / \partial x_j$ | **`(m, n)`** | 국소 선형 사상 $\mathbf{J}\mathbf{h}$ | 층간 민감도 행렬 |

<!--en:8b4f33b9-->
| **연쇄 법칙(VJP)** | $\nabla_{\mathbf{x}} y = \mathbf{J}_{\mathbf{u}}(\mathbf{x})^\top \nabla_{\mathbf{u}} y$ | `(n,)` | 모든 DAG 경로 합산 | 역방향 모드 역전파(§{sec_autograd}) |

<!--en:bde749dc-->
| **유한 차분** | $\frac{f(x+h)-f(x-h)}{2h}$ | 평가 $2d$ 회 | $[x-h, x+h]$ 할선 기울기 | `float64` 단위 테스트 그레이디언트 검증 |
