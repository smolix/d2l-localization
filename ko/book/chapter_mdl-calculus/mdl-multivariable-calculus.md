<!--en:9042de8d-->
# 다변수 미적분학

<!--en:d665c952-->
앞 절에서는 다른 모든 가중치를 고정한 채 손실을 단일 가중치의 함수로 연구했습니다. 실제 훈련은 결코 그렇게 돌아가지 않습니다. 경사 하강법의 모든 스텝은 전체 가중치를 한꺼번에 조금씩 움직이므로, 결합 이동(joint move)에 손실이 어떻게 반응하는지와 어떤 결합 이동이 손실을 가장 빠르게 낮추는지 알아야 합니다. 가중치마다 하나씩 백만 개의 개별 기울기를 따로 들고 있는 것만으로는 두 질문 중 어느 쪽에도 답할 수 없습니다.

<!--en:9609d42b-->
하지만 단 하나의 완만한 가정만 추가되면 그 기울기들이 두 질문 모두에 답해 줍니다. 손실이 미분 가능할 때 *그레이디언트*(gradient)라 불리는 기울기 벡터는 모든 작은 결합 이동의 효과를 일차 근사로 한꺼번에 예측하며 가장 가파르게 증가하는 방향을 가리킵니다. 한 걸음 더 나아가 극소점과 안장점을 구별하려면 곡면이 어떻게 휘는지 측정하는 이계 편도함수의 대칭 표인 *헤세 행렬*(Hessian)이 필요합니다. 이 절에서는 이 두 수학적 대상이 다변수 함수에 대해 무엇을 알려 주는지 전개합니다. 거대한 신경망에서 프로그램이 실제로 어떻게 그레이디언트를 계산하는지는 별개의 문제로, 이어지는 :numref:`sec_mdl-chain-rule-graphs` 에서 다룹니다.

<!--en:e339dc63-->
:numref:`sec_calculus` 에서는 이미 미분 규칙들을 제시하고 그레이디언트를 활용했습니다. 여기서는 :numref:`sec_mdl-single_variable_calculus` 에서 일변수에 대해 그랬듯 이론적 토대를 공급합니다. 즉 선형 근사가 언제 성립하는지와 이계 도함수가 임계점을 어떻게 분류하는지 증명합니다. 다변수 선형 모델과 이계 도함수 판정법이라는 두 결과가 절 전체를 이끌어 갑니다. 접평면에 관한 짧은 소절과 마지막의 라그랑주 승수 부분은 1회독 시 가볍게 건너뛰어도 무방합니다. 절 전반에 걸쳐 $(0, \log 2)$ 에서 평가한 이변수 log-sum-exp 함수 $f(x, y) = \log(e^x + e^y)$ 를 관통 예제로 삼아 각 아이디어를 시험해 볼 것이며, 그 그레이디언트는 익숙한 소프트맥스로 밝혀질 것입니다.

<!--en:b50c0c6c-->
## 편도함수와 그레이디언트

<!--en:7133f178-->
### 편도함수

<!--en:5dc90f87-->
$w_1$ 을 제외한 모든 가중치를 얼려 두면 손실은 일변수 함수가 됩니다. 그 통상적인 도함수가 :numref:`sec_calculus` 에서 배운 *편도함수*(partial derivative) $\partial\ell/\partial w_1$ 입니다. 기하학적으로 이는 오직 $w_1$ 만 변화시켜 얻은 $\ell$ 그래프의 1차원 단면 기울기입니다. 일변수 미적분학에서와 마찬가지로 이 기울기는 $w_1$ 단독의 작은 변화량 $\epsilon_1$ 이 미치는 효과를 예측합니다.

<!--en:75602cac-->
관통 예제 $f(x, y) = \log(e^x + e^y)$ 의 편도함수를 계산해 봅시다. $y$ 를 고정하고 $x$ 에 대해 미분하면 $\partial f/\partial x = e^x/(e^x+e^y)$ 이고, 대칭성에 의해 $\partial f/\partial y = e^y/(e^x+e^y)$ 입니다. 점 $(0, \log 2)$ 에서는 $e^x = 1$, $e^y = 2$ 이므로 $f(0, \log 2) = \log 3 \approx 1.0986$, $\partial f/\partial x = \tfrac13$, $\partial f/\partial y = \tfrac23$ 입니다. 다시 말해 $y$ 만 살짝 키우는 것이 $x$ 만 살짝 키우는 것보다 $f$ 를 두 배 빠르게 높입니다.

<!--en:7a74358f-->
### 미분 가능성과 그레이디언트

<!--en:21c17cf5-->
편도함수는 한 번에 하나씩 각 좌표축 방향의 기울기를 알려 줍니다. 하지만 모든 좌표가 함께 움직일 때, 예컨대 $(0, \log 2)$ 에서 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 만큼 이동할 때 무슨 일이 일어나는지는 자동으로 알려 주지 않습니다. 좌표별 변화량 두 개가 단순히 더해져 $\tfrac13 \cdot 0.01 + \tfrac23 \cdot (-0.03)$ 이 되리라고 짐작하기 쉽지만, 이 추측은 사실 점 근방에서 $f$ 가 어떻게 거동하는지에 관한 강력한 주장이며 별도의 가정을 요구합니다.

<!--en:5cf303bd-->
그 가정은 $\mathbf{w}$ 근방에서 함수 $\ell$ 이 스텝 크기보다 빠르게 사라지는 오차를 제외하고 선형으로 보인다는 것입니다. 엄밀히 말해 다음을 만족하는 선형 변환 $\Lambda$ 가 존재하면 $\ell$ 이 $\mathbf{w}$ 에서 *미분 가능*하다고 합니다.

<!--en:866dcc0f-->
여기서 $o(\|\boldsymbol{\epsilon}\|)$ 는 $\|\boldsymbol{\epsilon}\|$ 로 나누었을 때 $\boldsymbol{\epsilon} \to \mathbf{0}$ 극한에서 0으로 수렴하는 임의의 나머지항을 뜻합니다.

<!--en:5f3438e4-->
그러한 선형 변환 $\Lambda$ 가 존재하기만 하면 편도함수들이 이를 완전히 결정합니다. :eqref:`eq_mdl-differentiable` 에 $\boldsymbol{\epsilon} = h\mathbf{e}_i$ 를 대입하고 양변을 $h$ 로 나눈 뒤 $h \to 0$ 을 취하면 $\Lambda(\mathbf{e}_i) = \partial\ell/\partial w_i$ 가 강제됩니다. $\Lambda$ 가 선형이므로 임의의 결합 스텝 $\boldsymbol{\epsilon}$ 에 대한 작용도 곧바로 고정됩니다.

<!--en:9f29497a-->
편도함수들로 이루어진 이 열벡터 $\nabla_{\mathbf{w}}\ell$ 을 $\ell$ 의 *그레이디언트*(gradient)라 부릅니다. 이를 다시 :eqref:`eq_mdl-differentiable` 에 대입하면 다변수 선형 근사를 얻습니다.

<!--en:036a5e0b-->
일변수 근사 $f(x+\epsilon) \approx f(x) + \epsilon f'(x)$ 와 비교해 보십시오. 스칼라 기울기가 벡터로 바뀌고 통상적인 곱셈이 점곱으로 바뀌었을 뿐 형태는 완전히 동일합니다. 그레이디언트는 스텝과의 점곱이 $\ell$ 의 일차 변화량을 내어 주는 유일한 벡터입니다. 그레이디언트를 이해하는 여러 관점 중에서도 꼭 기억해야 할 핵심이 바로 이것입니다. 이 책 전반에서 그레이디언트는 항상 열벡터로 취급합니다.

<!--en:9064f264-->
$(0, \log 2)$ 에서의 관통 예제로 돌아가면 $\nabla f = [\tfrac13, \tfrac23]^\top$ 입니다. :eqref:`eq_mdl-nabla_use` 에 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 을 대입하면 $f(0.01, \log 2 - 0.03) \approx \log 3 + \tfrac13 \cdot 0.01 - \tfrac23 \cdot 0.03 \approx 1.081946$ 으로 예측됩니다. *모든* 점 $(x, y)$ 에서 $\nabla f$ 의 두 원소가 양수이고 합이 1이 된다는 점에 주목하십시오. log-sum-exp의 그레이디언트는 원소가 $e^x/(e^x+e^y)$ 와 $e^y/(e^x+e^y)$ 인 소프트맥스 $\mathbf{p} = \operatorname{softmax}(x, y)$ 입니다.

<!--en:95cb5786-->
미분 가능성이 왜 편도함수의 단순한 존재 이상을 요구하는지 잠시 짚어 볼 가치가 있습니다. $f(0, 0) = 0$ 인 $f(x, y) = 2xy/(x^2+y^2)$ 을 생각해 봅시다. 두 좌표축 위에서 $f$ 는 항등적으로 0이므로 원점에서의 두 편도함수는 모두 $0$ 이며, 가능한 선형 모델 후보는 상수함수 $0$ 뿐입니다. 그러나 대각선 $x = y \neq 0$ 을 따라서는 원점에 아무리 가까이 다가가도 $f(x, x) = 1$ 이므로 그곳에서 어떤 선형 근사도 성립할 수 없습니다. 여기서 $f$ 는 원점에서 연속조차 아니며, :exref:`ex_mdl-multivariable-calculus-no-gradient` 에서는 연속함수조차 모든 편도함수를 가지면서도 미분 불가능할 수 있음을 보여 줍니다.

<!--en:4bb642c6-->
다행히 :eqref:`eq_mdl-differentiable` 의 정의를 직접 확인해야 하는 경우는 드뭅니다. 편리한 충분조건은 $\mathbf{w}$ 근방에서 모든 편도함수가 존재하고 $\mathbf{w}$ 에서 연속인 것입니다 :cite:`Rudin.1976`. log-sum-exp의 편도함수들은 모든 곳에서 연속이므로 이 함수는 어디서나 미분 가능합니다.

<!--en:00caad63-->
미분 가능성의 정의는 근사 오차가 $o(\|\boldsymbol{\epsilon}\|)$ 임을, 즉 $\|\boldsymbol{\epsilon}\|$ 보다 빠르게 줄어든다는 점만 약속합니다. 실제로는 얼마나 더 빠르게 줄어들까요? 다음 코드 셀을 실행하기 전에 스텝 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 을 10분의 1로 줄일 때 선형 모델의 오차가 몇 분의 1로 줄어들지 추측해 보십시오. 아래 실험은 순수 NumPy로 이를 확인합니다.

<!--en:e161ad41-->
$\|\boldsymbol{\epsilon}\| \approx 0.03$ 에서 선형 모델은 실제 값을 $1.79 \times 10^{-4}$ 차이로(소수점 넷째 자리에서만) 빗나가며, 스텝을 10분의 1로 줄일 때마다 오차는 100분의 1로 줄어듭니다. 이는 오차가 스텝에 대해 이차임을 뜻하며, 미분 가능성 단독으로 보장하는 것보다 훨씬 더 촘촘합니다. 곧 헤세 행렬을 도입하면 이 오차를 정확하게 예측할 수 있게 됩니다(:numref:`subsec_mdl-second-order-taylor`).

<!--en:f2122ebd-->
### 방향 도함수

<!--en:fab1b612-->
지금까지는 작은 스텝을 예측하는 데 그레이디언트를 썼지만, 그레이디언트는 좌표축뿐 아니라 임의의 방향을 따르는 정확한 순간 기울기도 알려 줍니다. 임의의 단위 벡터 $\mathbf{u}$ 를 택해 :eqref:`eq_mdl-nabla_use` 에 $\boldsymbol{\epsilon} = h\mathbf{u}$ 를 대입하고 $h$ 로 나눈 뒤 $h \to 0$ 을 취해 봅시다. $o(\|h\mathbf{u}\|)$ 나머지항이 사라지고 다음이 남습니다.

<!--en:66f78010-->
좌변의 극한은 방향 $\mathbf{u}$ 를 따르는 $\ell$ 의 *방향 도함수*(directional derivative)이며, 우변은 그것이 단순히 $\mathbf{u}$ 위로의 그레이디언트 정사영임을 말해 줍니다. 따라서 단일 벡터 하나가 가능한 모든 방향의 기울기를 한꺼번에 부호화하고 있습니다.

<!--en:5d5cd1b1-->
$(0, \log 2)$ 에서 관통 예제의 세 방향을 살펴보면 가능한 거동 전체가 한눈에 드러납니다. 대각선 $\mathbf{u} = (1, 1)/\sqrt{2}$ 을 따라서는 기울기가 $(\tfrac13 + \tfrac23)/\sqrt{2} = 1/\sqrt{2} \approx 0.707$ 입니다. 사실 $f(x+t, y+t) = \log\bigl(e^t(e^x+e^y)\bigr) = f(x, y) + t$ 이므로 이 기울기는 *모든* 점에서 동일합니다. 대각선을 따라 거리 $\sqrt{2}\,t$ 만큼 이동하면 언제나 $f$ 가 $t$ 만큼 커지기 때문입니다. 그레이디언트 정반대 방향인 $\mathbf{u} = -(1, 2)/\sqrt{5}$ 를 따라가면 기울기가 $-(\tfrac13 + \tfrac43)/\sqrt{5} = -\sqrt{5}/3 \approx -0.745$ 가 됩니다. 마지막으로 $\mathbf{u} = (2, -1)/\sqrt{5}$ 방향의 기울기는 $(\tfrac23 - \tfrac23)/\sqrt{5} = 0$ 이므로 일차 근사 범위에서 $f$ 는 그 방향으로 전혀 변하지 않습니다.

<!--en:a4ad7a20-->
## 그레이디언트의 기하학

<!--en:500b6622-->
### 최대 경사 하강

<!--en:d27dcf6d-->
경사 하강법(:numref:`sec_linear_regression`)은 손실이 가장 빠르게 떨어지는 방향으로 매개변수를 조금 이동시킵니다. :eqref:`eq_mdl-directional-derivative` 에 의하면 정사영 $\mathbf{v}\cdot\nabla\ell$ 이 가능한 한 가장 큰 음수가 되게 하는 단위 벡터 $\mathbf{v}$ 를 찾는 셈입니다. :numref:`sec_calculus` 에서는 $\mathbf{v}$ 와 그레이디언트 사이 각도의 코사인으로부터 이 방향을 확인했는데, 코시–슈바르츠 부등식을 쓰면 훨씬 더 깔끔하게 증명할 수 있을 뿐 아니라 그 방향이 유일함도 확인됩니다.

<!--en:e8815def-->
**명제 (최대 경사 상승과 하강).** *$\nabla \ell \neq \mathbf{0}$ 인 임의의 점에서 모든 단위 벡터 $\mathbf{v}$ 가운데 방향 도함수 $\mathbf{v}\cdot\nabla \ell$ 은 $\mathbf{v} = \nabla\ell/\|\nabla\ell\|$ 에서 최대가 되고 $\mathbf{v} = -\nabla\ell/\|\nabla\ell\|$ 에서 최소가 된다. 따라서 $+\nabla \ell$ 은 최대 경사 상승(steepest ascent) 방향이고 $-\nabla \ell$ 은 최대 경사 하강(steepest descent) 방향이다.*

<!--en:d5b6b0f0-->
**증명.** 코시–슈바르츠 부등식(:numref:`sec_mdl-geometry-linear-algebraic-ops`)에 따르면 $|\mathbf{v}\cdot\mathbf{g}| \le \|\mathbf{v}\|\|\mathbf{g}\|$ 이며, 등호는 $\mathbf{v}$ 와 $\mathbf{g}$ 가 공선(collinear)일 때 그리고 그때에만 성립합니다. 단위 벡터 $\mathbf{v}$ 와 $\mathbf{g} = \nabla \ell$ 에 대해 이는 다음과 같이 적힙니다.

<!--en:e1cca1c3-->
각 경계는 $\nabla \ell$ 과 나란한 단위 벡터에 의해서만 유일하게 달성됩니다. 상한은 $\mathbf{v} = \nabla \ell/\|\nabla \ell\|$ 에서, 하한은 $\mathbf{v} = -\nabla \ell/\|\nabla \ell\|$ 에서 달성됩니다. $\blacksquare$

<!--en:46f8d59e-->
$(0, \log 2)$ 에서의 관통 예제에서 최대 경사 하강 방향은 $-(1, 2)/\sqrt{5}$ 이고 기울기는 $-\|\nabla f\| = -\sqrt{5}/3 \approx -0.745$ 로, 조금 전 계산한 세 기울기 중 가장 큰 음수입니다. $-\nabla_{\mathbf{w}} \ell$ 을 따라 스텝을 내디디면 익숙한 경사 하강법 업데이트가 나옵니다.

<!--en:20cbf4ef-->
이 업데이트가 그레이디언트를 정규화하지 않는다는 점에 주목하십시오. 스텝 길이는 $\eta\|\nabla\ell\|$ 이며, 최소점 근방에서 그레이디언트가 작아짐에 따라 자연스럽게 함께 줄어듭니다.

<!--en:5472a183-->
명제에서 말하는 '단위'가 단위 *유클리드* 길이를 뜻하며, 이는 자연법칙이 아니라 하나의 모델링 선택임을 간과하기 쉽습니다. 만일 스텝의 각 좌표 크기를 최대 1로 제약한다면 최대 경사 하강 스텝은 좌표별로 적용한 $-\operatorname{sign}(\nabla \ell)$ 이 됩니다. $(0, \log 2)$ 에서 그 스텝은 $(-1, -1)$ 이고 기울기는 $-(\tfrac13 + \tfrac23) = -1$ 입니다. 업데이트의 각 좌표를 이동 스케일 추정치로 나누는 Adam 같은 적응형 옵티마이저(:numref:`chap_optimization`)는 유클리드 최대 경사 하강보다 이러한 부호 스텝에 훨씬 더 가깝게 행동합니다. :exref:`ex_mdl-gradient-based-optimization-steepest-other-norms` 에서 다른 노름 아래의 최대 경사 하강을 탐구합니다.

<!--en:73afaf3f-->
### 그레이디언트와 등위집합

<!--en:7da5b9ec-->
스텝 이야기를 전혀 꺼내지 않고도 등고선 지도에서 그레이디언트를 직접 읽어 낼 수 있습니다. $\ell$ 의 *등위집합*(level set)은 $\ell$ 이 고정된 값 $c$ 를 취하는 모든 점의 모임입니다. 등위집합을 따라 이동하면 $\ell$ 이 일정하게 유지되므로 임의의 접선 방향을 따르는 방향 도함수는 0이 되어야 합니다.

<!--en:dde884f0-->
**명제 (그레이디언트는 등위집합에 수직이다).** *$\ell$ 이 $\mathbf{x}$ 에서 미분 가능하다고 하자. 그러면 $\nabla \ell(\mathbf{x})$ 는 $\mathbf{x}$ 를 지나는 등위집합 $\{\mathbf{x}' : \ell(\mathbf{x}') = c\}$ 에 $\mathbf{x}$ 에서 접하는 모든 방향과 직교한다.*

<!--en:2e27f53d-->
**증명.** 벡터 $\mathbf{v}$ 가 $\mathbf{x}$ 에서 등위집합에 *접한다*는 것은 등위집합 안에 놓이고 $\boldsymbol{\gamma}(0) = \mathbf{x}$ 를 만족하는 어떤 미분 가능한 곡선 $\boldsymbol{\gamma}(t)$ 에 대해 $\mathbf{v} = \boldsymbol{\gamma}'(0)$ 임을 뜻합니다. 그러한 곡선을 따라서는 모든 $t$ 에 대해 $\ell(\boldsymbol{\gamma}(t)) = c$ 이므로 $t \mapsto \ell(\boldsymbol{\gamma}(t))$ 의 $t = 0$ 에서의 도함수는 반드시 0이어야 합니다. 일차 근사로 $\boldsymbol{\gamma}(t) = \mathbf{x} + t\mathbf{v} + o(t)$ 이므로 :eqref:`eq_mdl-nabla_use` 에 의해 이 도함수는 $\mathbf{v}\cdot\nabla \ell(\mathbf{x})$ 와 같습니다. 따라서 $\mathbf{v}\cdot\nabla \ell(\mathbf{x}) = 0$ 입니다. $\blacksquare$

<!--en:5183af45-->
관통 예제에서 이를 확인해 봅시다. $(0, \log 2)$ 를 지나는 $f$ 의 등위집합은 곡선 $e^x + e^y = 3$ 입니다. 이를 따라 미분하면 $e^x\,dx + e^y\,dy = 0$ 이므로 $(0, \log 2)$ 에서의 접선 방향은 $(e^y, -e^x) = (2, -1)$ 입니다. 그레이디언트와 점곱을 취하면 $(2, -1)\cdot(\tfrac13, \tfrac23) = 0$ 이 되어 앞서 찾았던 기울기 0 방향임이 확인됩니다.

<!--en:af3ecb54-->
따라서 등고선 지도에서 그레이디언트는 모든 등고선을 직각으로 가로지르며 더 높은 함숫값 쪽을 가리킵니다. 나아가 이웃한 등고선의 값 차이가 $\Delta c$ 이고 간격이 $d$ 라면 가로지르는 기울기가 대략 $\Delta c/d$ 이므로, 등고선이 가장 촘촘하게 밀집한 곳에서 그레이디언트의 길이가 가장 깁니다(:numref:`fig_mdl-cal-gradient-field`).

<!--en:6bb54c29-->
![여러 점에서의 $\nabla \ell$ 과 함께 그린 손실 $\ell$ 의 등고선(회색). 각 그레이디언트는 등고선에 수직이며 더 큰 값 쪽을 가리키고 등고선이 가장 촘촘한 곳에서 가장 깁니다.](../img/mdl-cal-gradient-field.svg)

<!--en:52d86457-->
### 접평면

<!--en:e52694e6-->
선형 근사(:eqref:`eq_mdl-nabla_use`)에서 오차항을 버리고 예측 높이를 $z$ 로 적으면 $\mathbf{x}_0$ 에서 $f$ 의 그래프에 접하는 *접평면*(tangent plane)을 얻습니다.

<!--en:08cb7848-->
$(0, \log 2)$ 에서의 관통 예제에서 이 평면은 $z = \log 3 + \tfrac13 x + \tfrac23 (y - \log 2)$ 입니다. :eqref:`eq_mdl-tangent_plane` 의 방정식을 $\nabla f(\mathbf{x}_0)\cdot(\mathbf{x}-\mathbf{x}_0) - (z - f(\mathbf{x}_0)) = 0$ 으로 다시 쓰면 벡터 $[\nabla f(\mathbf{x}_0), -1]^\top$ 이 $(\mathbf{x}, z)$-공간에서 접평면의 법선 벡터임이 즉시 드러납니다. 여기서 높이 좌표를 버리면 밑평면에서 등위곡선의 법선인 $\nabla f(\mathbf{x}_0)$ 가 남습니다(:numref:`fig_mdl-tangent-plane`).

<!--en:ae25551e-->
![곡면 $z = f(\mathbf{x})$(파란색)와 한 점에서의 접평면(주황색). $[\nabla f, -1]$ 에 음수를 붙인 벡터 $[-\nabla f, 1]$ 이 평면에 수직입니다(검은 화살표). 높이 좌표를 버리면 $\nabla f$ 의 상수배가 남으며, 밑평면에서 이 벡터(주황 화살표)는 해당 점을 지나는 등위곡선(검은색)에 수직입니다.](../img/mdl-cal-tangent-plane.svg)

<!--en:bba23847-->
### 임계점

<!--en:786f5445-->
딥러닝 손실은 너무 복잡해서 닫힌 형태로 최소화할 수 없지만, 선형 모델은 여전히 모든 최소점이 따라야 할 필요조건을 제시하며 경사 하강법은 바로 이 조건이 성립하는 곳에서 멈춥니다. 이 논의 전반에서 $f$ 는 $\mathbb{R}^n$ 전체에서 정의되고 $\mathbf{x}_0$ 에서 미분 가능하다고 가정합시다.

<!--en:063e4186-->
$\nabla f(\mathbf{x}_0) \neq \mathbf{0}$ 이면 $\eta > 0$ 에 대해 $\boldsymbol{\epsilon} = -\eta\nabla f(\mathbf{x}_0)$ 로 두어 그레이디언트 반대 방향으로 발을 내디딜 수 있습니다. :eqref:`eq_mdl-nabla_use` 에 의해 그에 따른 $f$ 의 변화량은 $-\eta\|\nabla f(\mathbf{x}_0)\|^2 + o(\eta)$ 이며, 충분히 작은 모든 $\eta$ 에 대해 엄격히 음수입니다. 따라서 $\mathbf{x}_0$ 은 극소점일 수 없으며, $+\eta$ 로 같은 논증을 반복하면 극대점일 수도 없음을 알 수 있습니다. 그러므로 **임의의 극소점이나 극대점에서는 반드시 $\nabla f(\mathbf{x}_0) = \mathbf{0}$ 이어야 합니다.** 그레이디언트가 0이 되는 점들을 *임계점*(critical point)이라 부릅니다. 이 일차 조건은 필요조건일 뿐 충분조건이 아니며, 다음 예제는 전역 극값을 찾았음을 확신하기 위해 무엇이 더 필요한지 보여 줍니다.

<!--en:547e3db0-->
$x > 0$ 에서는 양의 언덕을, $x < 0$ 에서는 대칭적인 음의 구덩이를 가진 곡면 $\psi(x, y) = x e^{-x^2-y^2}$ 을 생각해 봅시다. 편도함수는 다음과 같습니다.

<!--en:7971326b-->
두 번째 편도함수를 0으로 두면 $x = 0$ 또는 $y = 0$ 이 강제됩니다. $x = 0$ 이면 첫 번째 편도함수가 $e^{-y^2} \neq 0$ 이 되므로 반드시 $y = 0$ 이어야 하고, 그러면 $1 - 2x^2 = 0$ 에서 $x = \pm 1/\sqrt{2}$ 이 나옵니다. 두 임계점의 함숫값은 $\psi(\mp 1/\sqrt{2}, 0) = \mp e^{-1/2}/\sqrt{2} \approx \mp 0.4289$ 입니다.

<!--en:04843eea-->
하지만 $(-1/\sqrt{2}, 0)$ 이 *전역* 최소점이라고 결론지으려면 전역 최솟값이 애초에 존재한다는 사실도 먼저 확인해야 합니다. 반지름 $R = 2$ 인 원판 바깥에서는 지수 감쇠 때문에 $|\psi| \le R e^{-R^2} < 0.04$ 인 반면, 원판 내부에서는 $\psi(-1/\sqrt{2}, 0) \approx -0.43$ 입니다. $\psi$ 는 연속이므로 닫힌 원판 위에서 최솟값을 달성하는데, 그 최솟값이 $-0.04$ 보다 작으므로 원판 경계에 놓일 수 없고 $\mathbb{R}^2$ 전체에서 $\psi$ 의 전역 최소점, 곧 임계점이어야 합니다. 두 후보를 비교하면 $(-1/\sqrt{2}, 0)$ 이 전역 최소점으로 확정되며, 같은 논리로 $(+1/\sqrt{2}, 0)$ 이 전역 최대점으로 확정됩니다. 존재성 점검을 건너뛰면 논리가 무너집니다. $x^3$ 은 임계점이 하나 있지만 어디에도 최솟값이 없습니다.

<!--en:1bd324ae-->
일차 정보만으로는 할 수 없는 일도 주목해 두십시오. 최소점과 최대점 모두 그레이디언트가 0이므로 그레이디언트만으로는 둘을 구분할 수 없습니다. 이를 위해 이계 도함수로 눈을 돌립니다(:numref:`subsec_mdl-second-derivative-test`).

<!--en:02e03698-->
## 헤세 행렬

<!--en:2afa2b9f-->
### 헤세 행렬의 대칭성

<!--en:b49b02b8-->
선형 모델은 일차 거동만 포착합니다. 임계점이 극소점인지, 극대점인지, 아니면 둘 다 아닌지는 곡면이 접평면으로부터 어떻게 휘어 나가는지에 달려 있으며 곡률은 이계 도함수로 측정합니다. $n$ 변수 함수는 $n^2$ 개의 이계 편도함수를 가집니다.

<!--en:0c3bccd8-->
이들을 모아 *헤세 행렬*(Hessian matrix)을 구성합니다.

<!--en:82a7531b-->
$(i, j)$ 원소는 좌표 $x_i$ 를 따라 이동할 때 $j$ 번째 기울기가 얼마나 빨리 변하는지를 측정합니다. 헤세 행렬은 $\nabla^2 f$ 로도 적으며, 함수와 평가 지점이 문맥상 분명할 때는 단순히 $\mathbf{H}$ 로 씁니다.

<!--en:134409d4-->
log-sum-exp에 대해 $(x_1, x_2) = (x, y)$ 로 쓰고 소프트맥스 원소 $p_i = e^{x_i}/(e^{x_1}+e^{x_2})$ 를 한 번 더 미분해 봅시다. 몫 법칙을 적용하면 $i = j$ 일 때 $1$, 그렇지 않을 때 $0$ 인 $\delta_{ij}$ 에 대해 $\partial p_i/\partial x_j = p_i\delta_{ij} - p_ip_j$ 를 얻습니다. 행렬 형태로 적으면 다음과 같습니다.

<!--en:75497027-->
이 $2 \times 2$ 행렬은 $(1, 1)$ 방향의 고윳값 $0$ 과 $(1, -1)$ 방향의 고윳값 $\tfrac49$ 를 가집니다. 고윳값 0은 이미 확인했던 사실과 정확히 들어맞습니다. 대각선 $(1, 1)$ 을 따라서는 $f(x+t, y+t) = f(x, y) + t$ 가 완전히 선형이어서 곡률이 전혀 없기 때문입니다. 양의 준정부호이면서 특이 행렬인 이 헤세 행렬을 이계 도함수 판정법에서 다시 만날 것입니다.

<!--en:92ea69bb-->
헤세 행렬의 $n^2$ 개 원소는 서로 독립이 아닙니다. $f$ 가 두 번 연속 미분 가능할 때마다 미분 순서는 무관하며 헤세 행렬은 대칭이 되는데, 이를 클레로–슈바르츠 정리(Clairaut–Schwarz theorem)라 부릅니다 :cite:`Rudin.1976`. 이 대칭성은 결정적입니다. 스펙트럼 정리(:numref:`sec_mdl-eigendecompositions`)를 통해 실수 고윳값과 직교 고유벡터를 보장함으로써 이계 도함수 판정법을 가능케 하기 때문입니다.

<!--en:103ee04b-->
**명제 (헤세 행렬의 대칭성; 클레로–슈바르츠).** *$\mathbf{x}$ 근방에서 $f$ 의 일계 편도함수들과 혼합 편도함수 $\frac{\partial^2 f}{\partial x_i \partial x_j}$, $\frac{\partial^2 f}{\partial x_j \partial x_i}$ 가 존재하고 혼합 편도함수들이 $\mathbf{x}$ 에서 연속이라 가정하자. 그러면 다음이 성립한다.*

<!--en:ee15da65-->
*모든 $i, j$ 에 대해 이 식이 성립하면 헤세 행렬은 대칭이다: $\mathbf{H}_f = \mathbf{H}_f^\top$.*

<!--en:e3e96e43-->
**증명.** 핵심 아이디어는 두 혼합 편도함수를 *동일한* 양인 대칭 이차 차분의 극한으로 실현하는 것입니다.

<!--en:c6a7b59c-->
이 식은 $i$ 와 $j$ 를 서로 바꾸어도 눈에 보이게 불변입니다. 이제 $\Delta_h$ 를 근처 점에서 평가한 혼합 편도함수로 나타내 봅시다. $h^2\Delta_h = \varphi(h)-\varphi(0)$ 이 되도록 일변수 함수 $\varphi(t) = f(\mathbf{x}+t\mathbf{e}_i+h\mathbf{e}_j) - f(\mathbf{x}+t\mathbf{e}_i)$ 를 정의합니다. 먼저 $\varphi$ 에, 이어서 $\varphi'$ 내부의 일계 편도함수 차이에 $x_j$ 방향으로 평균값 정리(:numref:`sec_mdl-mvt`)를 두 번 적용하면 $0$ 과 $h$ 사이의 수 $\tau$ 와 $\sigma$ 가 존재하여 다음이 성립합니다.

<!--en:272b6d9c-->
따라서 $\mathbf{x}$ 와 $\mathbf{x} + h\mathbf{e}_i + h\mathbf{e}_j$ 를 마주 보는 꼭짓점으로 하고 $\mathbf{x}$ 로부터의 거리가 최대 $\sqrt{2}\,|h|$ 인 정사각형 내부의 어떤 점 $\boldsymbol{\xi}_h$ 에서 $\Delta_h = \frac{\partial^2 f}{\partial x_j \partial x_i}(\boldsymbol{\xi}_h)$ 가 됩니다. $i$ 와 $j$ 의 역할을 맞바꾸어도 $\Delta_h$ 는 그대로 유지되며, 같은 정사각형 안의 또 다른 점에서 $\Delta_h = \frac{\partial^2 f}{\partial x_i \partial x_j}(\boldsymbol{\xi}'_h)$ 를 얻습니다. $h \to 0$ 을 취하면 $\mathbf{x}$ 에서 혼합 편도함수의 연속성에 의해 두 식이 각각 $\mathbf{x}$ 에서의 두 혼합 편도함수로 수렴합니다. 모든 $h$ 에서 두 값이 같으므로 극한도 같아야 합니다. $\blacksquare$

<!--en:11f2dc33-->
연속성 가정은 꼭 필요합니다. 모든 곳에서 혼합 편도함수가 존재하지만 원점에서 연속이 아니어서 두 미분 순서의 값이 어긋나는 함수들이 실제로 존재합니다.

<!--en:1dff931d-->
### 이차 테일러 근사

<!--en:c69bc4fe-->
그레이디언트가 $f$ 의 최적 선형 근사를 제공하듯, 헤세 행렬은 최적 *이차* 근사를 제공합니다. 계수들이 어디서 나오는지 보려면 정확한 이차함수에서 먼저 읽어 내는 편이 좋습니다. $f(x_1, x_2) = a + b_1x_1 + b_2x_2 + c_{11}x_1^{2} + c_{12}x_1x_2 + c_{22}x_2^{2}$ 을 택합시다. 원점에서 함숫값, 그레이디언트, 헤세 행렬(:eqref:`eq_mdl-hess_def`)을 계산하면 다음과 같습니다.

<!--en:07fb403d-->
이 조각들을 조립하면 다항식이 정확히 복원됩니다: $f(\mathbf{x}) = f(\mathbf{0}) + \nabla f(\mathbf{0}) \cdot \mathbf{x} + \tfrac12\mathbf{x}^\top \mathbf{H}_f(\mathbf{0})\, \mathbf{x}$. 인자 $\tfrac12$ 은 단순히 제곱항을 미분할 때 튀어나오는 인자 $2$ 를 상쇄합니다.

<!--en:16751e39-->
일반적인 함수 $f$ 에서는 이 이차식이 더는 정확하지 않지만, $f$ 를 선분 위로 제한하면 얼마나 정확한지 알 수 있습니다. $\mathbf{x}_0$ 과 $\mathbf{x}$ 를 잇는 선분 근방에서 $f$ 가 두 번 연속 미분 가능하다고 합시다. 변위를 $\boldsymbol{\delta} = \mathbf{x} - \mathbf{x}_0$ 으로 쓰고 일변수 단면 $\varphi(t) = f(\mathbf{x}_0 + t\boldsymbol{\delta})$ 를 살펴봅니다. 선형 모델(:eqref:`eq_mdl-nabla_use`)에 의해 일계 도함수는 $\varphi'(t) = \sum_i \frac{\partial f}{\partial x_i}(\mathbf{x}_0 + t\boldsymbol{\delta})\,\delta_i$ 입니다. 합 안의 각 편도함수 역시 미분 가능하므로 같은 단계를 한 번 더 적용하면 이계 도함수를 얻습니다: $\varphi''(t) = \sum_{i,j} \delta_j\frac{\partial^2 f}{\partial x_j\partial x_i}(\mathbf{x}_0 + t\boldsymbol{\delta})\,\delta_i = \boldsymbol{\delta}^\top \mathbf{H}_f(\mathbf{x}_0 + t\boldsymbol{\delta})\,\boldsymbol{\delta}$.

<!--en:ef94d952-->
이제 $0$ 과 $1$ 사이에서 $\varphi$ 에 라그랑주 나머지항을 갖춘 1차 일변수 테일러 정리(:numref:`subsec_mdl-taylor-series`)를 적용하면 어떤 $\tau \in (0, 1)$ 이 존재하여 $\varphi(1) = \varphi(0) + \varphi'(0) + \tfrac12\varphi''(\tau)$ 가 성립합니다. 이를 다시 $f$ 의 언어로 옮기면 다음을 얻습니다.

<!--en:a0630ce3-->
이 항등식은 $\mathbf{x}_0$ 대신 선분 위의 미지의 중간점 $\boldsymbol{\xi}$ 에서 헤세 행렬을 평가하는 대가로 정확히 성립합니다. 이계 편도함수들이 연속이므로 $\mathbf{H}_f(\boldsymbol{\xi})$ 를 $\mathbf{H}_f(\mathbf{x}_0)$ 로 바꾸어도 이차항의 변화는 기껏해야 $\tfrac12\|\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}_f(\mathbf{x}_0)\|\,\|\boldsymbol{\delta}\|^2 = o(\|\boldsymbol{\delta}\|^2)$ 이하입니다. 이로써 *이차 테일러 근사*(second-order Taylor approximation)가 도출됩니다.

<!--en:e7499c49-->
이 이차 모델은 스텝 크기의 제곱보다 빠르게 사라지는 오차만큼만 $f$ 를 빗나가며, 그러한 성질을 가진 유일한 이차식입니다. $f$ 가 세 번 연속 미분 가능할 때마다 오차는 스텝의 삼차항이 됩니다.

<!--en:90c65b03-->
임의의 단일 방향 $\mathbf{v}$ 를 따라 스텝 $t\mathbf{v}$ 를 취하면 이차항 $\tfrac{t^2}{2}\mathbf{v}^\top\mathbf{H}\mathbf{v}$ 가 만들어집니다. 수 $\mathbf{v}^\top\mathbf{H}\mathbf{v} = \tfrac{d^2}{dt^2}f(\mathbf{x}_0 + t\mathbf{v})\big|_{t=0}$ 는 *이계 방향 도함수*(second directional derivative)로, $\mathbf{v}$ 방향 $f$ 단면의 곡률을 측정합니다.

<!--en:7e6611aa-->
이제 첫 번째 코드 셀에서 선형 모델이 남겼던 오차를 설명할 수 있습니다. $(0, \log 2)$ 에서 출발하는 스텝 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 에 대해 헤세 행렬(:eqref:`eq_mdl-lse-hessian`)은 $\tfrac12\boldsymbol{\epsilon}^\top\mathbf{H}\boldsymbol{\epsilon} = \tfrac19(\epsilon_1 - \epsilon_2)^2 = \tfrac19 (0.04)^2 \approx 1.78 \times 10^{-4}$ 의 이차 보정항을 예측하며, 이는 측정된 오차 $1.786 \times 10^{-4}$ 과 매우 잘 들어맞습니다. 코드로 $\mathbf{H}$ 의 고윳값과 예측 오차를 모두 확인해 봅시다.

<!--en:8acdc02d-->
행렬과 두 고윳값 $0$, $\tfrac49$ 모두 :eqref:`eq_mdl-lse-hessian` 의 결과와 일치합니다. 예측 오차 $1.7778 \times 10^{-4}$ 및 $1.7778 \times 10^{-6}$ 은 측정값 $1.786 \times 10^{-4}$ 및 $1.779 \times 10^{-6}$ 과 유효숫자 두세 자리까지 일치합니다. 첫 번째 오차에 남은 약 $10^{-6}$ 의 미세한 잔여분은 삼차항에서 비롯되며, 스텝을 10분의 1로 줄이면 이 잔여분은 대략 1000분의 1로 떨어져 출력 자릿수 아래로 사라집니다.

<!--en:bb925f99-->
log-sum-exp 예제에서는 한 방향이 완전히 평평했습니다. 이번에는 두 방향 모두로 휘는 함수인 기준점 $\mathbf{x}_0 = (-1, 0)$ 에서의 $\psi(x, y) = xe^{-x^2-y^2}$ 을 살펴봅시다. 앞서 계산한 편도함수로부터 $\psi(-1, 0) = -e^{-1}$, $\nabla \psi(-1, 0) = (-e^{-1}, 0)$ 이고, 한 번 더 미분하면 $\mathbf{H}_\psi(-1, 0) = 2e^{-1}\mathbf{I}$ 를 얻습니다. 이를 :eqref:`eq_mdl-second_taylor` 에 대입하면 이차 모델 $q(x, y) = e^{-1}\bigl(-1 - (x+1) + (x+1)^2 + y^2\bigr)$ 이 나옵니다. :numref:`fig_mdl-taylor-quadratic` 에서 보듯 곡면과 이차 근사는 $(-1, 0)$ 근방에서 거의 구별되지 않다가 멀어지면서 갈라집니다.

<!--en:6b6b4742-->
![곡면 $z = xe^{-x^2-y^2}$(파란색)과 기준점 $(-1, 0)$ 에서의 이차 테일러 근사 곡면(주황색). 기준점에서 함숫값, 기울기, 곡률이 모두 일치하므로 근방에서는 거의 구별되지 않다가 멀어지면 분리됩니다.](../img/mdl-cal-taylor-quadratic.svg)

<!--en:c8a7b475-->
이 이차 모델의 오차가 정말 삼차라면 스텝 크기를 두 배로 키울 때 오차는 약 8배로 커져야 합니다. 다음 셀은 $(-1, 0)$ 에서 각 좌표로 $d$ 만큼 이동한 지점들에서 $\psi$ 와 $q$ 를 계산해 이를 점검합니다.

<!--en:db07343c-->
예상대로 기준점에서는 오차가 0이고, 스텝을 $0.05$ 에서 $0.1$ 로 두 배 키우면 오차가 $0.000119$ 에서 $0.000921$ 로 8배 조금 못 미치게 커져 삼차 나머지항과 일치합니다. 매 스텝 이 국소 이차 모델을 적합하고 *그 모델의* 최소점으로 곧바로 점프하는 기법이 바로 뉴턴법으로, :numref:`subsec_mdl-newton` 에서 일변수 경우를 소개했고 :numref:`subsec_gd-newton` 에서 다변수 옵티마이저로 발전시킵니다.

<!--en:9c91f467-->
### 이계 도함수 판정법

<!--en:dc9e1acd-->
임계점 $\mathbf{x}_0$ 에서는 :eqref:`eq_mdl-second_taylor` 의 선형항이 사라집니다. 따라서 $\mathbf{x}_0$ 근방에서 함수는 $o(\|\mathbf{x} - \mathbf{x}_0\|^2)$ 오차를 제외하고 이차항처럼 거동하므로, 곡률이 0이 아닌 한 방향 $\mathbf{v}$ 로 멀어질 때 $f$ 가 오를지 내릴지는 $\mathbf{v}^\top\mathbf{H}\mathbf{v}$ 의 부호가 결정합니다.

<!--en:c8fc0703-->
$\mathbf{H}$ 의 고윳값들은 이러한 부호를 깔끔하게 정리해 줍니다. $\mathbf{H}$ 가 대칭이므로 스펙트럼 정리(:numref:`sec_mdl-eigendecompositions`)는 실수 고윳값 $\lambda_i$ 를 갖는 고유벡터들의 정규직교 기저 $\mathbf{q}_i$ 를 보장합니다. 이 기저로 전개하면 이차 형식은 단순한 가중 제곱합이 됩니다.

<!--en:17c69ad4-->
이 공식에서 국소 기하학을 한눈에 읽을 수 있습니다. 모든 $\lambda_i > 0$ 이면 모든 방향에서 곡률이 엄격히 양수이며 최소 $\lambda_{\min}\|\mathbf{v}\|^2$ 이상입니다. 고윳값 부호가 섞여 있으면 곡면은 어떤 고유벡터 방향으로는 위로 휘고 다른 고유벡터 방향으로는 아래로 휩니다.

<!--en:d90e5c7f-->
**명제 (이차 최적성 조건).** *임계점 $\mathbf{x}_0$ 근방에서 $f$ 가 두 번 연속 미분 가능하다고 하고 $\mathbf{H} = \mathbf{H}_f(\mathbf{x}_0)$ 로 적자.*

<!--en:e2a9cbcb-->
1. *$\mathbf{x}_0$ 이 극소점이면 $\mathbf{H} \succeq 0$ 이다(모든 고윳값이 $\ge 0$).*

<!--en:cb1fc083-->
2. *$\mathbf{H} \succ 0$(모든 고윳값이 $> 0$)이면 $\mathbf{x}_0$ 은 엄격한 극소점이다.*

<!--en:6bd2b7a4-->
3. *$\mathbf{H}$ 가 양과 음 두 부호의 고윳값을 모두 가지면 0인 고윳값의 유무와 관계없이 $\mathbf{x}_0$ 은 극소점도 극대점도 아닌 안장점(saddle point)이다.*

<!--en:c7980fe2-->
*극대점에 대응하는 진술은 $-f$ 에 명제를 적용하면 바로 얻어진다. $\mathbf{H}$ 가 특이 행렬이면서 준정부호이면 경우 2와 경우 3 중 어느 쪽도 해당하지 않아 이계 도함수 판정법으로는 판정할 수 없다.*

<!--en:e74fe08c-->
**증명.** (1) 반대로 어떤 방향 $\mathbf{v}$ 에 대해 $\mathbf{v}^\top\mathbf{H}\mathbf{v} < 0$ 이라 가정해 봅시다. 일변수 단면 $\varphi(t) = f(\mathbf{x}_0 + t\mathbf{v})$ 는 $\varphi'(0) = \nabla f(\mathbf{x}_0)\cdot\mathbf{v} = 0$ 이고 $\varphi''(0) = \mathbf{v}^\top\mathbf{H}\mathbf{v} < 0$ 입니다. 일변수 이계 도함수 판정법에 의해 $\varphi$ 는 $t = 0$ 에서 엄격한 극댓값을 가지므로, $\mathbf{x}_0$ 에 임의로 가까운 곳에서 $f$ 가 $f(\mathbf{x}_0)$ 보다 엄격히 작은 값을 취하게 되어 $\mathbf{x}_0$ 이 극소점이라는 가정에 모순됩니다.

<!--en:268cc3ef-->
(2) 모든 방향에서 동시에 균등하게 나머지항을 통제해야 하므로 세심한 주의가 필요한 단계입니다. $\nabla f(\mathbf{x}_0) = \mathbf{0}$ 인 정확한 테일러 항등식을 쓰면 $\mathbf{x}_0$ 과 $\mathbf{x}_0 + \boldsymbol{\delta}$ 를 잇는 선분 위의 어떤 $\boldsymbol{\xi}$ 에 대해 $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) = \tfrac12 \boldsymbol{\delta}^\top\mathbf{H}_f(\boldsymbol{\xi})\boldsymbol{\delta}$ 입니다. 헤세 행렬을 $\mathbf{H}_f(\boldsymbol{\xi}) = \mathbf{H} + \bigl(\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}\bigr)$ 로 쪼갭시다. :eqref:`eq_mdl-quadform-eig` 에 의해 주항은 $\boldsymbol{\delta}^\top\mathbf{H}\boldsymbol{\delta} \ge \lambda_{\min}\|\boldsymbol{\delta}\|^2$ 을 만족합니다. 이계 편도함수의 연속성에 의해 충분히 작은 모든 $\boldsymbol{\delta}$ 에 대해 $\|\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}\| \le \tfrac12\lambda_{\min}$ 입니다. 두 부등식을 결합하면 충분히 작은 모든 $\boldsymbol{\delta} \neq \mathbf{0}$ 에 대해 $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) \ge \tfrac12\bigl(\lambda_{\min} - \tfrac12\lambda_{\min}\bigr)\|\boldsymbol{\delta}\|^2 = \tfrac14\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$ 이 성립합니다.

<!--en:982c362b-->
(3) $\lambda > 0$ 인 고유벡터 방향을 따라서는 단면 $\varphi$ 가 $\varphi'(0) = 0$, $\varphi''(0) = \lambda > 0$ 을 만족하므로 $\mathbf{x}_0$ 에 임의로 가까운 곳에서 $f$ 가 $f(\mathbf{x}_0)$ 보다 엄격히 큰 값을 취합니다. $\lambda < 0$ 인 고유벡터 방향을 따라서는 엄격히 작은 값을 취합니다. $\blacksquare$

<!--en:38887e85-->
세 진술 가운데 꼭 기억해야 할 핵심이자 증명에 실질적인 공이 들어간 유일한 항목은 두 번째입니다. 판정 불가 사례 역시 단순한 이론적 각주가 아님에 유의하십시오. 영 고유벡터 방향을 따라서는 이차 모델이 완전히 평평하여 고차항이 주도권을 쥡니다. 예를 들어 $x^2 + y^4$ 과 $x^2 - y^4$ 은 원점에서 동일한 헤세 행렬 $\operatorname{diag}(2, 0)$ 을 공유하지만, 전자는 엄격한 최소점을 갖는 반면 후자는 안장점을 가집니다(:exref:`ex_mdl-multivariable-calculus-flat` 에서는 이 현상을 한층 더 밀어붙입니다). :numref:`fig_mdl-cal-second-derivative-test` 에서는 관통 예제들의 이차 모델 위에서 네 가지 경우를 모두 보여 줍니다.

<!--en:c2d40d5c-->
![이차 모델 $\tfrac12\mathbf{v}^\top\mathbf{H}\mathbf{v}$ 의 등고선(회색), 고윳값과 함께 표시한 고유벡터 방향(점선), 하강 화살표 $-\mathbf{H}\mathbf{v}$(빨간색). (a) $\mathbf{H}\succ 0$: 극소점, 모든 하강 화살표가 안쪽을 향함. (b) $\mathbf{H}\prec 0$: 극대점. (c) 부정부호: 안장점, 한 고유벡터를 따라 안으로 들어오고 다른 고유벡터를 따라 밖으로 나감. (d) 특이 준정부호: 영 고유벡터를 따라 이차 모델이 평평하여 이차 정보만으로는 판정 불가.](../img/mdl-cal-second-derivative-test.svg)

<!--en:70d2d1a3-->
:numref:`fig_mdl-cal-second-derivative-test` 에서 패널 (a)는 $(-1/\sqrt{2}, 0)$ 에서의 $\psi$ 헤세 행렬인 $e^{-1/2}\operatorname{diag}(2\sqrt{2}, \sqrt{2})$ 를 보여 주고, 패널 (b)는 $(+1/\sqrt{2}, 0)$ 에서의 그 음수 행렬을 보여 줍니다. 패널 (c)는 헤세 행렬이 $\left(\begin{smallmatrix} 0 & -4 \\ -4 & 0 \end{smallmatrix}\right)$ 인 $x^4 + y^4 - 4xy$ 의 원점을 보여 줍니다. 패널 (d)는 log-sum-exp 헤세 행렬(:eqref:`eq_mdl-lse-hessian`)을 순전히 예시 행렬로만 재사용한 것입니다. log-sum-exp 자체는 그레이디언트인 소프트맥스가 결코 0이 되지 않으므로 임계점이 없습니다.

<!--en:668d5c21-->
이계 도함수 판정법을 수치적으로 구현해 평평한 방향을 가진 함수에 실행하면 어떻게 될까요? 유한 차분으로 만든 헤세 행렬은 거의 절대 정확한 0 고윳값을 내놓지 않으므로, 고윳값을 0으로 간주할 허용 오차(tolerance)를 정해야 합니다. 다음 셀에서 중심 혼합 차분 `fxy`는 $(x-h, y-h)$ 를 기준점으로 하고 스텝을 $2h$ 로 잡은 이차 차분(:eqref:`eq_mdl-second-difference`)입니다.

<!--en:b10167e7-->
$(-1/\sqrt{2}, 0)$ 에서 고윳값은 $0.858$ 과 $1.716$($\sqrt{2}e^{-1/2}$ 및 $2\sqrt{2}e^{-1/2}$ 와 일치)으로 나와 앞서 찾은 전역 최소점을 재확인해 줍니다. $(+1/\sqrt{2}, 0)$ 에서는 두 부호가 모두 뒤집혀 최대점임을 확인합니다. $x^4 + y^4 - 4xy$ 의 원점에서는 고윳값이 $\pm 4$ 가 되어 상승 방향 $(1, -1)$ 과 하강 방향 $(1, 1)$ 이 좌표축에서 회전된 안장점을 줍니다. 교훈을 주는 것은 네 번째 점입니다. $x^2 + y^4$ 의 원점에서 유한 차분은 평평한 방향을 따라 $2h^2 = 2 \times 10^{-8}$ 을 반환하는데, 이 값이 허용 오차 아래에 놓이므로 원점이 실제로는 엄격한 최소점임에도 프로그램은 정당하게 '판정 불가(inconclusive)'를 보고합니다. 이차 정보는 사차 상승을 볼 수 없으며, 허용 오차만이 수치 판정법의 섣부른 오판을 막아 줍니다.

<!--en:f99c801e-->
### 고차원에서의 안장점

<!--en:fd6c0cb3-->
$n$ 차원에서 극소점이 되려면 헤세 행렬의 $n$ 개 고윳값이 모두 음이 아니어야 하고, 비퇴화(nondegenerate) 극소점이 되려면 $n$ 개 모두 엄격히 양수여야 합니다. 무작위 임계점에서 고윳값 부호들이 독립적인 동전 던지기처럼 행동한다면 $n$ 개 모두 양수로 나올 확률은 $2^{-n}$ 으로, $n$ 이 크면 이미 무시할 수 없을 만큼 작습니다.

<!--en:f6774257-->
놀랍게도 이 동전 던지기 어림셈조차 최소점을 만날 확률을 오히려 *과대평가*한 것입니다. 대각 원소의 분산이 비대각 원소 분산의 두 배인 가우스 직교 앙상블(Gaussian orthogonal ensemble)의 무작위 대칭 행렬을 생각해 봅시다. $n = 2$ 에서조차 두 고윳값이 모두 양수일 정확한 확률은 $0.25$ 가 아니라 $(1 - 1/\sqrt{2})/2 \approx 0.146$ 입니다(:exref:`ex_mdl-multivariable-calculus-random-hessians`). 큰 $n$ 에서는 확률이 지수함수보다도 훨씬 빠르게, $\exp\bigl(-\tfrac{\ln 3}{4}n^2\bigr)$ 처럼 감쇠합니다 :cite:`Dean.Majumdar.2006`. 무작위 대칭 행렬의 고윳값들은 서로 밀어내어 거의 절대 0의 한쪽 편으로 몰리지 않기 때문입니다.

<!--en:f3f27090-->
따라서 무작위 고차원 지형에서 전형적인(높은) 함숫값을 갖는 임계점들은 압도적으로 안장점입니다. 함숫값이 낮은 영역에 내려가야만 헤세 행렬이 양의 고윳값 쪽으로 이동하여 극소점들이 지배하기 시작합니다 :cite:`Bray.Dean.2007`. 신경망도 같은 거동을 보입니다. 작은 신경망의 손실 곡면에서 뉴턴법으로 임계점들을 찾아보면 높은 손실의 임계점들은 안장점입니다 :cite:`Dauphin.Pascanu.Gulcehre.ea.2014`. 실용적 관점에서 옵티마이저가 높은 손실에서 정체될 때 나쁜 국소 최솟값에 빠졌을 가능성은 가장 낮습니다. 안장점 근처에서 머뭇거리고 있거나, 더 흔하게는 그레이디언트가 전혀 작지 않은데도 조건수가 나쁜 영역을 힘겹게 건너고 있는 중일 가능성이 큽니다.

<!--en:74573f56-->
## 제약 있는 최적화와 라그랑주 승수

<!--en:92f59f8e-->
지금까지 변수들은 어느 방향으로든 자유롭게 움직일 수 있었습니다. 하지만 많은 머신러닝 문제들은 매개변수를 특정 곡면 위로 제한합니다. 단위 길이로 정규화된 가중치, 합이 1이 되도록 제약된 확률, 원점에서 가장 가까운 곡선 위의 점 등이 그 예입니다. 이 모든 문제에서 목표는 제약 조건 $g(\mathbf{x}) = c$ 아래 $f(\mathbf{x})$ 를 최소화하는 것입니다. 이때는 비제약 조건 $\nabla f = \mathbf{0}$ 이 더는 성립하지 않습니다. 최적의 실행 가능 점(feasible point)에서 $\nabla f$ 자체가 0이 될 필요는 없으며, 제약 곡면 위에 머무르는 이동 방향들에 대해서만 일차 감소를 일으키지 않으면 충분하기 때문입니다. 놀랍게도 $\nabla f = \mathbf{0}$ 을 대체하는 조건은 이계 도함수를 전혀 쓰지 않고 등위집합의 기하학으로부터 곧바로 도출됩니다.

<!--en:20b5305b-->
$f$ 와 $g$ 가 미분 가능하다고 합시다. 실행 가능 점에서 허용되는 무한소 이동은 제약 곡면 $\{g = c\}$ 에 접하는 방향 $\mathbf{v}$ 들입니다. 제약 조건부 극소점 $\mathbf{x}^\star$ 에서는 어떤 허용 이동도 일차 근사에서 $f$ 를 줄일 수 없으므로 모든 접선 방향 $\mathbf{v}$ 에 대해 $\mathbf{v}\cdot\nabla f(\mathbf{x}^\star) \ge 0$ 이어야 합니다. $-\mathbf{v}$ 역시 접선 방향이므로 등호가 성립해야 합니다. 즉 $\nabla f(\mathbf{x}^\star)$ 는 모든 접선 방향과 직교합니다. 앞선 등위집합 명제에 의해 $\nabla g(\mathbf{x}^\star)$ 역시 모든 접선 방향과 직교하므로 두 그레이디언트는 나란히 정렬될 수밖에 없습니다.

<!--en:af1fec9d-->
**명제 (라그랑주 조건).** *$\mathbf{x}^\star$ 를 $\{\mathbf{x} : g(\mathbf{x}) = c\}$ 위에서 $f$ 의 극소점이라 하자. $f$ 가 $\mathbf{x}^\star$ 에서 미분 가능하고, $g$ 가 $\mathbf{x}^\star$ 근방에서 연속 미분 가능하며, $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$ 이라 가정하자. 그러면 라그랑주 승수(Lagrange multiplier)라 불리는 스칼라 $\mu$ 가 존재하여 다음이 성립한다.*

<!--en:f5ce028e-->
**증명.** 증명은 제약 집합에 관한 기하학적 사실 하나에 기댑니다. 마지막 두 가정 아래 $\{g = c\}$ 는 $\mathbf{x}^\star$ 근방에서 매끄러운 곡면을 이루며, $\nabla g(\mathbf{x}^\star)\cdot\mathbf{v} = 0$ 을 만족하는 모든 벡터 $\mathbf{v}$ 는 $\{g = c\}$ 안에 놓이고 $\boldsymbol{\gamma}(0) = \mathbf{x}^\star$ 인 어떤 미분 가능한 곡선 $\boldsymbol{\gamma}$ 의 속도 $\boldsymbol{\gamma}'(0)$ 가 됩니다 :cite:`Rudin.1976`. 그러한 곡선을 따라 일변수 함수 $t \mapsto f(\boldsymbol{\gamma}(t))$ 는 $t = 0$ 에서 극솟값을 가지므로 그곳에서의 도함수가 0이어야 합니다. 등위집합 증명에서와 똑같이 그 도함수는 $\mathbf{v}\cdot\nabla f(\mathbf{x}^\star)$ 와 같습니다. 결과적으로 $\nabla f(\mathbf{x}^\star)$ 는 $\nabla g(\mathbf{x}^\star)$ 에 직교하는 벡터 $\mathbf{v}$ 들이 이루는 초평면 전체와 직교합니다. 그 초평면에 직교하는 벡터는 $\nabla g(\mathbf{x}^\star)$ 의 스칼라배뿐이므로 $\nabla f(\mathbf{x}^\star) = \mu\nabla g(\mathbf{x}^\star)$ 가 성립합니다. $\blacksquare$

<!--en:2568b0a5-->
기하학적으로 제약 최적점에서는 $f$ 와 $g$ 의 그레이디언트가 평행하며, 이는 $\mathbf{x}^\star$ 를 지나는 $f$ 의 등위집합이 제약 곡면에 접함을 뜻합니다. 대수적으로는 :eqref:`eq_mdl-lagrange-condition` 의 방정식 $n$ 개에 제약 조건 $g(\mathbf{x}) = c$ 를 짝지으면 $n + 1$ 개 미지수 $\mathbf{x}$ 와 $\mu$ 에 대한 $n + 1$ 개 연립방정식이 됩니다.

<!--en:6f721060-->
구체적인 예로 쌍곡선 $xy = 1$ 위에서 원점에 가장 가까운 점들을 찾아봅시다. 즉 $g(x, y) = xy = 1$ 제약 아래 $f(x, y) = x^2 + y^2$ 을 최소화하고자 합니다. 그레이디언트는 $\nabla f = (2x, 2y)$, $\nabla g = (y, x)$ 이며 쌍곡선 위의 모든 점에서 $\nabla g \neq \mathbf{0}$ 입니다. 라그랑주 조건은 $2x = \mu y$ 와 $2y = \mu x$ 를 줍니다. 두 번째 식을 첫 번째 식에 대입하면 $4x = \mu^2 x$, 즉 $x(4 - \mu^2) = 0$ 을 얻습니다. $xy = 1$ 위에서는 $x = 0$ 이 불가능하므로 $\mu = \pm 2$ 여야 합니다. $\mu = -2$ 를 택하면 $y = -x$ 가 강제되어 $xy = -x^2 = 1$ 이 되는데 이는 실수해가 없습니다. 결국 $\mu = 2$ 와 $x = y$ 만 남고, 둘 다 $f = 2$ 를 갖는 두 후보 $(1, 1)$ 과 $(-1, -1)$ 을 얻습니다. 각 분지에서 $x \to 0$ 이나 $|x| \to \infty$ 일 때 $f = x^2 + 1/x^2$ 이 한없이 커지므로 전역 최솟값이 반드시 존재해야 하며, 따라서 이 두 점이 실제로 가장 가까운 점들입니다. $(1, 1)$ 에서 원 $x^2 + y^2 = 2$ 는 쌍곡선에 접하며 $\nabla f = (2, 2) = 2\,\nabla g$ 가 성립합니다(:numref:`fig_mdl-lagrange-tangency`).

<!--en:4fce73a6-->
![원점에서 가장 가까운 $xy = 1$ 위의 점. $(1, 1)$ 에서 원 $x^2+y^2=2$ 가 쌍곡선에 접하고 $\nabla f = (2,2) = 2\nabla g$ 이므로 $\mu = 2$ 이며, 대칭해 $(-1,-1)$ 은 화면 바깥에 있습니다. 최적이 아닌 실행 가능 점에서는 두 그레이디언트가 서로 다른 방향을 가리키며 $\nabla f$ 에 제약 곡면을 따르는 성분이 남습니다.](../img/mdl-cal-lagrange-tangency.svg)

<!--en:a8a6a271-->
쌍곡선은 기하학적 그림을 그리기 좋게 해 주지만, 똑같은 도구가 우리를 관통 예제로 곧장 되돌려 놓습니다. $\sum_i p_i = 1$ 제약을 받는 확률 벡터 $\mathbf{p}$ 위에서 $\mathbf{z}\cdot\mathbf{p} - \sum_i p_i\log p_i$ 를 최대화하는 문제를 생각해 봅시다. 라그랑주 조건을 적으면 각 좌표 $i$ 에 대해 $z_i - \log p_i - 1 = \mu$ 가 되어 $p_i \propto e^{z_i}$ 를 얻습니다. 따라서 최적 분포는 소프트맥스이며, 달성되는 최댓값은 log-sum-exp입니다(:numref:`sec_mdl-lagrangian-duality`).

<!--en:d64b21bc-->
정칙성 가정 $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$ 은 빼놓을 수 없습니다. 이 조건이 없으면 라그랑주 승수가 아예 존재하지 않을 수도 있습니다(:exref:`ex_mdl-multivariable-calculus-rayleigh` 에서 깔끔한 반례를 제시합니다). 뒤이어 :numref:`sec_mdl-constrained-optimization-duality` 에서는 KKT 조건을 통해 이 조건을 부등식 제약으로 확장하고, :numref:`sec_mdl-lagrangian-duality` 에서는 쌍대 문제를 전개합니다.

<!--en:f272a6fc-->
이 절의 모든 결과는 그레이디언트가 이미 주어졌다고 가정했습니다. 칠판에 적힌 이변수 공식이라면 손으로 계산하는 일이 식은 죽 먹기지만, 백만 개의 가중치를 가진 신경망에서는 그레이디언트를 효율적으로 구하는 것 자체가 어려운 핵심 문제입니다.

<!--en:30ac03ff-->
## 요약

<!--en:c5a25a9a-->
미분 가능한 함수는 일차 근사에서 스텝과 그레이디언트의 점곱만큼 변하며, 편도함수가 존재한다는 사실만으로는 이것이 보장되지 않습니다. 기하학적으로 음의 그레이디언트는 최대 경사 하강 방향을 가리키고 그레이디언트는 모든 등위집합에 수직으로 섭니다. 한 차수 올라가면 대칭 헤세 행렬이 국소 이차 근사를 정의합니다. 임계점에서 고윳값들의 부호가 극소점, 극대점, 안장점을 구별해 주며, 특이 준정부호 헤세 행렬에서는 판정이 보류됩니다. 변수들이 제약 곡면 $g(\mathbf{x}) = c$ 위로 제한될 때는 등위집합의 기하학이 $\nabla f = \mathbf{0}$ 을 라그랑주 조건 $\nabla f = \mu\nabla g$ 로 대체합니다.

<!--en:2294243a-->
## 연습 문제

<!--en:9541909e-->
1. **그레이디언트 없는 방향 도함수.** $(x, y) \neq (0, 0)$ 일 때 $f(x, y) = x^2 y / (x^2 + y^2)$ 이고 $f(0, 0) = 0$ 이라 합시다.
    1. $f$ 가 원점에서 연속임을 보이십시오.
    1. 원점에서 $f$ 의 두 편도함수와 모든 단위 벡터 $\mathbf{u} = [\cos\theta, \sin\theta]^\top$ 방향의 방향 도함수를 계산하십시오.
    1. 어떤 벡터 $\mathbf{g}$ 도 이 방향 도함수들을 $\mathbf{u}\cdot\mathbf{g}$ 형태로 나타내지 못하며, 따라서 $f$ 가 원점에서 미분 불가능함을 보이십시오. :numref:`subsec_mdl-gradient` 에 나온 미분 가능성 충분조건의 어느 가정이 깨집니까? 이 함수는 본문의 반례 $2xy/(x^2+y^2)$ 이 보여 주지 못하는 어떤 사실을 보여 줍니까?
   :exlabel:`ex_mdl-multivariable-calculus-no-gradient`

<!--en:472b9572-->
1. **길쭉한 그릇의 그레이디언트.** $\kappa \ge 1$ 에 대해 $f(x, y) = x^2 + \kappa y^2$ 이라 합시다. 최소화점은 원점이며 $\kappa$ 는 $f$ 가 $x$ 방향보다 $y$ 방향으로 얼마나 더 강하게 휘는지를 나타냅니다.
    1. $(1, 1)$ 을 지나는 $f$ 의 등위곡선에 접하는 방향을 찾고 $\nabla f(1, 1)$ 과 직교함을 확인한 뒤, $-\nabla f(1, 1)$ 과 $(1, 1)$ 에서 최소화점을 향하는 방향 $-[1, 1]^\top$ 사이의 각도를 계산하십시오. $(x, y) \neq (0, 0)$ 인 점들 가운데 음의 그레이디언트가 정확히 최소화점을 가리키는 점들은 어디입니까?
    1. $(x, y) \neq (0, 0)$ 인 모든 점에 걸쳐 이 각도의 코사인 최솟값과 그때의 점들을 구하십시오(힌트: $\rho = y/x$ 로 두고 $\rho$ 에 대해 최소화하십시오). $\kappa = 10$ 일 때의 값을 계산하십시오. $\kappa$ 가 커질 때 이러한 손실 위의 경사 하강법 스텝에 대해 이 결과가 무엇을 시사합니까?

<!--en:01af43f9-->
1. **평평한 방향.**
    1. 원점을 임계점으로 갖고 그곳에서의 헤세 행렬이 $\operatorname{diag}(2, 0)$ 인 $(x, y)$ 의 함수 세 개를 제시하십시오. 하나는 엄격한 극소점을, 하나는 엄격하지 않은 극소점을, 나머지 하나는 극소점이 아닌 임계점을 가져야 합니다.
    1. 함수 $f(x, y) = (x - y^2)(x - 2y^2)$ 역시 원점에서 헤세 행렬 $\operatorname{diag}(2, 0)$ 을 가집니다. 원점을 지나는 모든 직선 위로 제한한 단면 함수가 원점에서 엄격한 극솟값을 가짐을 보이십시오. 평면에서 $f < 0$ 인 영역을 스케치하고, 그럼에도 원점이 $f$ 의 극소점이 아님을 보이십시오. 몇 개의 방향을 따라 손실을 탐색하여 임계점을 판정하는 방식에 대해 이 결과가 무엇을 시사합니까?
    1. *원숭이 안장*(monkey saddle) $f(x, y) = x^3 - 3xy^2$ 은 원점을 임계점으로 가집니다. 원점에서의 헤세 행렬을 계산하고, $f$ 를 극좌표로 적은 뒤 $f$ 가 감소하는 방향들을 구하십시오. 안장면 $x^2 - y^2$ 과 비교할 때 원점까지의 거리에 따라 $\|\nabla f\|$ 가 어떻게 스케일링됩니까? 두 안장점 근방에서 출발한 경사 하강법에 대해 이 차이가 무엇을 뜻합니까?
   :exlabel:`ex_mdl-multivariable-calculus-flat`

<!--en:31a5798a-->
1. [code] **무작위 헤세 행렬.** ● 극소점이 되려면 헤세 행렬의 $n$ 개 고윳값이 모두 음이 아니어야 하고 비퇴화 극소점이 되려면 모두 양수여야 하는데, 본문의 동전 던지기 어림셈은 후자의 확률을 $2^{-n}$ 으로 두었습니다. 독립 표준 정규 원소를 갖는 $n \times n$ 행렬 $\mathbf{G}$ 로 만든 무작위 대칭 행렬 $\mathbf{A} = (\mathbf{G} + \mathbf{G}^\top)/\sqrt{2}$ 위에서 이 어림셈을 시험해 보십시오.
    1. $n = 2$ 에 대해 $s = (a_{11} + a_{22})/2$, $d = (a_{11} - a_{22})/2$, $a_{12}$ 가 서로 독립인 표준 정규 확률변수이고 $\mathbf{A} \succ 0$ 일 필요충분조건이 $s > \sqrt{d^2 + a_{12}^2}$ 임을 보이십시오. 3차원 표준 정규 분포의 회전 대칭성을 이용해 $P(\mathbf{A} \succ 0)$ 를 정확히 계산하고 $2^{-2}$ 과 비교하십시오.
    1. $n \le 5$ 에 대해서는 $10^6$ 회 추출로, $n = 6$ 에 대해서는 배치 단위로 생성한 $10^7$ 회 추출로 $n = 1, \ldots, 6$ 에 대해 몬테카를로 방식으로 $P(\mathbf{A} \succ 0)$ 를 추정하십시오. $\log 2^{-n}$ 과 함께 $n$ 에 대한 $\log P$ 를 플롯하고 추정치에 $n$ 의 이차식을 적합하십시오. :citet:`Dean.Majumdar.2006` 에서는 큰 $n$ 에 대해 $\log P \approx -\tfrac{\ln 3}{4} n^2$ 임을 증명합니다. 이 계수를 적합된 이차 계수와 비교하십시오. 동전 던지기 어림셈은 최소점 확률을 과대평가합니까, 과소평가합니까? 또한 고윳값의 어떤 성질을 무시하고 있습니까?
    1. 큰 $n$ 에서 $\mathbf{A}$ 의 최소 고윳값은 $-2\sqrt{n}$ 근처에 놓입니다. $n = 5, 10, 20$ 에 대해 $\mathbf{A} + \beta\mathbf{I}$ 의 절반이 양의 정부호가 되는 이동량 $\beta$ 를 찾고 $2\sqrt{n}$ 과 비교하십시오. :citet:`Bray.Dean.2007` 의 무작위 지형에서 임계점의 헤세 행렬은 임계점의 무작위 함숫값이 낮아질수록 커지는 이동량을 가진 이러한 이동 행렬처럼 거동합니다. 여러분의 결과는 낮은 손실의 임계점에 대해 무엇을 시사합니까?
   :exlabel:`ex_mdl-multivariable-calculus-random-hessians`

<!--en:c1f37814-->
1. [extended] **선형 신경망의 안장점.** ●● 고윳값이 $\lambda_1 > \lambda_2 > \cdots > \lambda_n > 0$ 이고 정규직교 고유벡터가 $\mathbf{q}_1, \ldots, \mathbf{q}_n$ 인 대칭 $n \times n$ 행렬을 $\mathbf{A}$ 라 합시다. 은닉 유닛 하나, 입력 가중치 $\mathbf{v}$, 출력 가중치 $\mathbf{u}$ 를 가진 선형 신경망은 $\mathbf{x}$ 를 $\mathbf{u}\mathbf{v}^\top\mathbf{x}$ 로 사상합니다. 백색화된 입력($\mathbb{E}[\mathbf{x}\mathbf{x}^\top] = \mathbf{I}$)과 타깃 $\mathbf{A}\mathbf{x}$ 로 훈련할 때 기대 제곱 오차의 절반은 다음과 같습니다.

   $$\ell(\mathbf{u}, \mathbf{v}) = \tfrac12 \|\mathbf{A} - \mathbf{u}\mathbf{v}^\top\|_F^2.$$

   :citet:`Baldi.Hornik.1989` 에서는 이러한 선형 신경망의 극솟값이 곧 전역 최솟값임을 보였습니다. 이 문제는 임계점 전체 집합을 유도하고, :citet:`Dauphin.Pascanu.Gulcehre.ea.2014` 에서 비선형 신경망에 대해 측정한 손실과 지수(index) 사이의 관계와 비교합니다. 여기서 임계점의 *지수*는 헤세 행렬의 음의 고윳값 비율입니다.
    1. $\nabla_{\mathbf{u}} \ell$ 과 $\nabla_{\mathbf{v}} \ell$ 을 계산하십시오. 임계점이 원점과 $\alpha \neq 0$ 인 점들 $\mathbf{u} = \alpha\mathbf{q}_i$, $\mathbf{v} = (\lambda_i / \alpha)\mathbf{q}_i$ 임을 보이고 각 임계점에서 $\ell$ 을 계산하십시오.
    1. 균형 잡힌 점 $\mathbf{u} = \mathbf{v} = \sqrt{\lambda_i}\,\mathbf{q}_i$ 와 원점에서 $2n \times 2n$ 헤세 행렬의 고윳값들을 계산하십시오(고유벡터 기저에서 헤세 행렬은 $\mathbf{u}$ 와 $\mathbf{v}$ 의 각 $\mathbf{q}_j$ 방향 좌표쌍마다 하나씩 $2 \times 2$ 블록들로 쪼개집니다). 각 임계점에서 몇 개의 고윳값이 음수입니까? $\ell$ 의 대칭성으로 영 고윳값을 설명하고 모든 극솟값이 전역 최솟값임을 결론지으십시오.
    1. $n = 4$, $(\lambda_1, \ldots, \lambda_4) = (4, 3, 2, 1)$ 과 무작위 정규직교 고유벡터 기저를 택하십시오. 서로 다른 스케일의 수많은 무작위 출발점으로부터 뉴턴법을 실행하고 도달하는 모든 임계점의 손실과 지수를 기록하십시오. 원점 이외의 모든 임계점에서 헤세 행렬이 특이 행렬이므로 각 뉴턴 스텝은 최소제곱법으로 계산하십시오. :citet:`Dauphin.Pascanu.Gulcehre.ea.2014` 의 Figure 1처럼 지수에 대해 손실을 플롯하십시오. 뉴턴법이 각 종류의 임계점에 얼마나 자주 도달하며, 작은 무작위 초기화에서 출발한 경사 하강법은 어디로 수렴합니까?
    1. 은닉 유닛 두 개를 두어 $\mathbf{U}$ 와 $\mathbf{V}$ 가 $4 \times 2$ 행렬이 되도록 $\mathbf{u}\mathbf{v}^\top$ 을 $\mathbf{U}\mathbf{V}^\top$ 으로 바꾸십시오. 랭크-1 분석으로부터 임계점들의 손실값을 예측하고 뉴턴법으로 확인하십시오. 임계점들에서 헤세 행렬은 몇 개의 영 고윳값을 가지며 어떤 대칭성이 이를 설명합니까? 지수는 손실의 단조 함수입니까?

<!--en:477fa8f6-->
1. **라그랑주 승수와 레일리 몫.** $\mathbf{A}$ 를 대칭 $n \times n$ 행렬이라 합시다. $g(\mathbf{x}) =
   \|\mathbf{x}\|^2 = 1$ 제약 아래 $f(\mathbf{x}) =
   \mathbf{x}^\top\mathbf{A}\mathbf{x}$ 를 최대화하십시오.
    1. 라그랑주 조건을 적고 그것이 $\mathbf{A}\mathbf{x} = \mu\mathbf{x}$ 가 됨을 보이십시오. 즉 모든 제약 임계점은 단위 고유벡터이고 승수는 그 고윳값입니다.
    1. 모든 제약 임계점에서 $f(\mathbf{x}) = \mu$ 임을 보이십시오. 제약 최댓값이 왜 존재합니까? 최댓값이 $\lambda_{\max}(\mathbf{A})$ 이고 최솟값이 $\lambda_{\min}(\mathbf{A})$ 임을 결론지으십시오.
    1. $\mathbf{A} = \left(\begin{smallmatrix} 2 & 1 \\ 1 & 2 \end{smallmatrix}\right)$ 에 대해 최대화점과 최소화점 및 각각의 함숫값을 구하고, 한 최대화점에서 그 점을 지나는 $f$ 의 등위집합이 단위원에 접함을 확인하십시오.
    1. 단위 구면 위의 모든 점에서 $g(\mathbf{x}) = \|\mathbf{x}\|^2$ 은 라그랑주 명제의 어느 가정을 만족합니까? 이제 $\|\mathbf{x}\|^2 = 0$ 제약 아래 $\mathbf{c} \neq \mathbf{0}$ 인 선형 함수 $\mathbf{c}^\top\mathbf{x}$ 를 최소화하십시오. 최소화점은 무엇이며, 그곳에서 왜 어떤 승수 $\mu$ 도 $\nabla f = \mu\nabla g$ 를 만족하지 못합니까?
   :exlabel:`ex_mdl-multivariable-calculus-rayleigh`

<!--en:a8c7d176-->
[토론](https://d2l.discourse.group/t/413)

<!--en:1ac47d7c-->
[토론](https://d2l.discourse.group/t/1090)

<!--en:f7019250-->
[토론](https://d2l.discourse.group/t/1091)

<!--en:f7019250-2-->
[토론](https://d2l.discourse.group/t/1091)

<!--en:f2a77a06-->
다변수 미적분학<br>**편도함수 · 그레이디언트 · 방향 도함수 · 등위집합 · 헤세 행렬 · 임계점 · 라그랑주 승수**

<!--en:deb05fe5-->
::: {.slide title="수백만 개 가중치의 동시 이동"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:f565375c-->
- **단면에서 결합 스텝으로:** 경사 하강법은 $N = 10^6$ 개 가중치 전체를 동시에 $\boldsymbol{\epsilon} \in \mathbb{R}^N$ 만큼 갱신한다.

<!--en:6b5f5e37-->
- **일차 기울기를 담는 단일 벡터:** 열벡터 **그레이디언트** $\nabla_{\mathbf{w}}\ell$ 은 $\boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell$ 을 통해 모든 작은 결합 이동을 예측하며 최대 경사 상승 방향을 가리킨다.

<!--en:720887e0-->
- **곡면 곡률을 담는 단일 행렬:** 대칭 **헤세 행렬** $\mathbf{H}_\ell$ 은 방향별 휨을 포착하고 극소점과 안장점을 분류한다.

<!--en:242317d8-->
::: {.slide title="편도함수와 Log-Sum-Exp 벤치마크"}

<!--en:965259cb-->
[좌표 단면]{.kicker}

<!--en:57a9f6f1-->
- **좌표 단면 도함수:** $w_i$ 를 제외한 모든 좌표를 고정하면 편도함수 $\partial\ell/\partial w_i$ 가 정의된다.

<!--en:cf40847b-->
- **Log-Sum-Exp $f(x, y) = \log(e^x + e^y)$:** $\frac{\partial f}{\partial x} = \frac{e^x}{e^x+e^y}$ 와 $\frac{\partial f}{\partial y} = \frac{e^y}{e^x+e^y}$ 는 확률 벡터 $\mathbf{p} = \operatorname{softmax}(x, y)$ 를 이룬다.

<!--en:34153e63-->
- **$(0, \log 2)$ 에서:** $f = \log 3$ 이고 $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$ 이다.

<!--en:619a6ab1-->
::: {.slide title="다변수 미분 가능성과 그레이디언트"}

<!--en:2e3fe40a-->
[일차 선형 모델]{.kicker}

<!--en:e28c9c4b-->
- **다변수 미분 가능성:** $\ell(\mathbf{w} + \boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|)$.

<!--en:980d5a1e-->
- **편도함수가 선형 변환을 고정하는 이유:** $\boldsymbol{\epsilon} = h\mathbf{e}_i$ 방향으로 탐색하면 $\Lambda(\mathbf{e}_i) = \partial\ell/\partial w_i$ 가 강제되어 $\Lambda(\boldsymbol{\epsilon}) = \sum_i \epsilon_i \frac{\partial\ell}{\partial w_i}$ 가 된다.

<!--en:0f527002-->
- **$(0, \log 2)$ 에서의 결합 예측:** 스텝 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 은 $\Delta f \approx \tfrac{1}{3}(0.01) + \tfrac{2}{3}(-0.03) = -0.01667$ 을 예측한다.

<!--en:2ed3f7f0-->
::: {.slide title="편도함수 존재만으로 충분하지 않은 이유"}

<!--en:2287b2d2-->
[미분 가능성 함정]{.kicker}

<!--en:31485fc9-->
- **병리적 능선 $f(x, y) = \frac{2xy}{x^2+y^2}$ ($f(0,0)=0$):** 두 좌표축 위에서는 항등적으로 0이지만($\partial_x f(0,0) = \partial_y f(0,0) = 0$), 대각선 $y = x \neq 0$ 위에서는 항상 $1$ 이다.

<!--en:9897e685-->
- **$C^1$ 충분조건:** $\mathbf{w}$ 근방에서 모든 편도함수가 존재하고 $\mathbf{w}$ 에서 **연속**이면 $\mathbf{w}$ 에서 $\ell$ 의 미분 가능성이 보장된다.

<!--en:041912a5-->
::: {.slide title="실증 점검: O(‖ε‖²)로 줄어드는 선형 근사 오차"}

<!--en:1b718c47-->
[수치적 검증]{.kicker}

<!--en:68524fd6-->
미분 가능성은 선형 근사 오차가 $o(\|\boldsymbol{\epsilon}\|)$ 임만 약속하지만, log-sum-exp 같은 매끄러운 함수에서는 스텝 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 을 10배 줄일 때 오차가 100배 줄어든다.

<!--en:6487f384-->
$\|\boldsymbol{\epsilon}\| = 3.2 \times 10^{-2}$ 에서 선형 모델 오차는 $1.786 \times 10^{-4}$ 이며, $\|\boldsymbol{\epsilon}\|$ 을 $10\times$, $100\times$ 줄이면 오차가 $1.779 \times 10^{-6}$, $1.778 \times 10^{-8}$ 로 떨어져 이차 $O(\|\boldsymbol{\epsilon}\|^2)$ 감쇠를 보여 준다.

<!--en:c81fbf5f-->
::: {.slide title="방향 도함수: 임의의 반직선을 따르는 기울기"}

<!--en:4d2b930e-->
[그레이디언트 사영]{.kicker}

<!--en:3328504c-->
- **방향 도함수 공식:** 임의의 단위 벡터 $\mathbf{u}$($\|\mathbf{u}\|_2 = 1$)에 대해 $D_{\mathbf{u}}\ell(\mathbf{w}) = \lim_{h \to 0}\frac{\ell(\mathbf{w}+h\mathbf{u})-\ell(\mathbf{w})}{h} = \mathbf{u}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w})$.

<!--en:47c9c10f-->
- **$\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$ 인 $(0, \log 2)$ 에서의 세 방향:**
  - 이동 방향 $(1, 1)/\sqrt{2}$ 은 $+1/\sqrt{2} \approx +0.707$.
  - 최대 경사 하강 $-(1, 2)/\sqrt{5}$ 은 $-\sqrt{5}/3 \approx -0.745$.
  - 등고선 접선 $(2, -1)/\sqrt{5}$ 은 $0$.

<!--en:2b09798f-->
::: {.slide title="코시–슈바르츠 부등식을 통한 최대 경사 하강"}

<!--en:106df48d-->
[일차 최적화]{.kicker}

<!--en:f33723a9-->
- **방향 기울기의 코시–슈바르츠 상하한:** 임의의 단위 벡터 $\mathbf{v}$($\|\mathbf{v}\|_2 = 1$)에 대해
  $$-\|\nabla \ell\|_2 \le \mathbf{v} \cdot \nabla \ell \le \|\nabla \ell\|_2$$

<!--en:c5c10359-->
- **유일한 최대 경사 방향:** 상한은 $\mathbf{v} = +\nabla \ell / \|\nabla \ell\|_2$(최대 경사 상승)에서, 하한은 $\mathbf{v} = -\nabla \ell / \|\nabla \ell\|_2$(최대 경사 하강)에서 유일하게 달성된다.

<!--en:650d5635-->
- **노름 의존성 (SGD 대 Adam):** '가장 가파르다'는 개념은 스텝을 제약하는 노름에 좌우된다. $\ell_\infty$ 상자 제약 $\|\mathbf{v}\|_\infty \le 1$ 아래에서 최대 경사 하강 스텝은 좌표별 $-\operatorname{sign}(\nabla \ell)$ 이며 Adam의 정규화 업데이트와 매우 닮았다.

<!--en:180fe76d-->
::: {.slide title="등위집합에 직교하는 그레이디언트"}

<!--en:33e43f76-->
[등고선 기하학]{.kicker}

<!--en:a4a0c32b-->
- **등위집합 곡선을 통한 증명:** $\boldsymbol{\gamma}(0) = \mathbf{x}$, 속도 $\mathbf{v} = \boldsymbol{\gamma}'(0)$ 이고 $\{\ell(\mathbf{x}) = c\}$ 안에 놓인 임의의 곡선 $\boldsymbol{\gamma}(t)$ 에 대해 $\ell(\boldsymbol{\gamma}(t)) = c$ 를 미분하면 $0 = \mathbf{v}\cdot\nabla\ell(\mathbf{x})$ 를 얻는다.

<!--en:5a4c17df-->
- **$(0, \log 2)$ 에서의 LSE 확인:** 등위곡선 $e^x + e^y = 3$ 의 접선 $\mathbf{v} = (e^y, -e^x) = (2, -1)$ 은 $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$ 과 직교한다.

<!--en:ad11918a-->
::: {.slide title="손실 곡면의 접평면"}

<!--en:d3267e4f-->
[곡면 선형화]{.kicker}

<!--en:5c66016f-->
- **선형 근사의 그래프:** 일차 전개에서 $o(\|\mathbf{x} - \mathbf{x}_0\|)$ 나머지항을 버리면 $\mathbf{x}_0$ 에서 곡면 $z = f(\mathbf{x})$ 에 접하는 **접평면**이 정의된다.
  $$z = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0) \cdot (\mathbf{x} - \mathbf{x}_0)$$

<!--en:7fcb4898-->
- **3차원 곡면 법선 대 2차원 등고선 법선:** 평면을 $\nabla f(\mathbf{x}_0) \cdot (\mathbf{x} - \mathbf{x}_0) - (z - f(\mathbf{x}_0)) = 0$ 으로 다시 쓰면 $[\nabla f(\mathbf{x}_0), -1]^\top$(또는 $[-\nabla f(\mathbf{x}_0), 1]^\top$)이 $(\mathbf{x}, z)$-공간에서 접평면의 법선임이 드러난다.

<!--en:fa432f02-->
- **수평 단면:** 그 3차원 법선을 밑평면으로 사영해 $z$-성분을 버리면 등위곡선의 법선인 $\nabla f(\mathbf{x}_0)$ 가 남는다.

<!--en:b49993f4-->
::: {.slide title="임계점과 전역 존재성 점검"}

<!--en:1bcd4dc3-->
[일차 최적성]{.kicker}

<!--en:753637cc-->
- **임계점 ($\nabla f(\mathbf{x}_0) = \mathbf{0}$):** $\psi(x, y) = x e^{-x^2 - y^2}$ 에서 $\nabla\psi = \mathbf{0}$ 으로 두면 $y = 0$, $x = \pm 1/\sqrt{2}$($\psi \approx \mp 0.4289$)가 강제된다.

<!--en:20d50000-->
- **전역 존재성 점검이 필수인 이유:** $\nabla f = \mathbf{0}$ 만으로는 최솟값의 존재가 증명되지 않는다($0$ 에서의 $x^3$).

<!--en:b841664c-->
- **콤팩트 원판 상한:** 반지름 $R = 2$ 바깥에서는 $|\psi| \le 2e^{-4} < 0.04$ 이므로 최대·최소 정리가 $(-1/\sqrt{2}, 0)$ 을 전역 최소점으로 보증한다.

<!--en:dad70a1a-->
::: {.slide title="헤세 행렬과 Log-Sum-Exp 곡률"}

<!--en:c0496c30-->
[이계 편도함수]{.kicker}

<!--en:3e5b35a0-->
- **헤세 행렬 원소:** $[\mathbf{H}_f(\mathbf{x})]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}(\mathbf{x})$ 는 축 $i$ 를 따라 이동할 때 기울기 $j$ 가 변하는 속도를 측정한다.

<!--en:135dcc7e-->
- **Log-Sum-Exp 헤세 행렬:** $p_i = e^{x_i}/\sum_k e^{x_k}$ 를 미분하면 $\mathbf{H}_f(\mathbf{x}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ 을 얻는다.

<!--en:b190d2df-->
- **$(0, \log 2)$ 에서의 스펙트럼:** $(1, 1)^\top$ 방향의 고윳값 $0$(평평한 이동 직선)과 $(1, -1)^\top$ 방향의 고윳값 $\tfrac{4}{9}$.

<!--en:02a899d7-->
::: {.slide title="헤세 행렬의 대칭성: 클레로–슈바르츠 정리"}

<!--en:eb70e62e-->
[혼합 편도함수]{.kicker}

<!--en:4f61e472-->
- **클레로–슈바르츠 정리:** 혼합 편도함수 $\partial^2_{ij}f$ 와 $\partial^2_{ji}f$ 가 $\mathbf{x}$ 에서 연속이면 서로 같으므로 $\mathbf{H}_f(\mathbf{x}) = \mathbf{H}_f(\mathbf{x})^\top$ 이다.

<!--en:e775a1aa-->
- **대칭 이차 차분 증명:** 두 미분 순서 모두 $i \leftrightarrow j$ 대칭인 동일한 네 모서리 차분 비율 $\Delta_h$ 의 극한이다.

<!--en:57e24984-->
- **스펙트럼 정리의 결실:** 모든 $C^2$ 헤세 행렬은 실수 고윳값과 정규직교 고유기저를 가진다.

<!--en:eb0abae3-->
::: {.slide title="다변수 이차 테일러 전개"}

<!--en:88aa9790-->
[이차 근사]{.kicker}

<!--en:3d4f3430-->
- **1차원 단면 환원 ($\varphi(t) = f(\mathbf{x}_0 + t\boldsymbol{\delta})$):** $\varphi'(t) = \nabla f\cdot\boldsymbol{\delta}$ 및 $\varphi''(t) = \boldsymbol{\delta}^\top\mathbf{H}_f\boldsymbol{\delta}$.

<!--en:82879b0a-->
- **정확한 라그랑주 형태:** 선분 위의 어떤 $\boldsymbol{\xi}$ 에 대해 $f(\mathbf{x}_0 + \boldsymbol{\delta}) = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top\mathbf{H}_f(\boldsymbol{\xi})\boldsymbol{\delta}$.

<!--en:8fe5c80c-->
- **국소 이차 그릇:** $\mathbf{H}_f(\boldsymbol{\xi})$ 를 $\mathbf{H}_f(\mathbf{x}_0)$ 로 바꾸면 $o(\|\boldsymbol{\delta}\|^2)$ 나머지항이 남는다($C^3$ 함수에서는 $O(\|\boldsymbol{\delta}\|^3)$).

<!--en:9b515222-->
::: {.slide title="헤세 행렬로 선형 모델의 오차 예측하기"}

<!--en:fc917b85-->
[이차 정확도]{.kicker}

<!--en:63962d6f-->
스텝 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 인 $(0, \log 2)$ 의 log-sum-exp에서 이차항 $\tfrac{1}{2}\boldsymbol{\epsilon}^\top \mathbf{H}_f \boldsymbol{\epsilon} = \tfrac{1}{9}(\epsilon_1 - \epsilon_2)^2$ $= \tfrac{1}{9}(0.04)^2$ $\approx 1.7778 \times 10^{-4}$ 은 측정 오차 $1.786 \times 10^{-4}$ 을 유효숫자 두 자리까지(0.5% 이내로) 예측한다.

<!--en:0c325ce8-->
실제 오차와 $\tfrac{1}{2}\boldsymbol{\epsilon}^\top \mathbf{H}_f \boldsymbol{\epsilon}$ 사이의 미세한 잔차($\approx 8 \times 10^{-7}$)는 삼차 테일러 항 $O(\|\boldsymbol{\epsilon}\|^3)$ 이며, $\|\boldsymbol{\epsilon}\|$ 이 10배 줄어들 때 1000배 줄어든다.

<!--en:a055ef9d-->
::: {.slide title="휘어진 곡면과 테일러 이차 그릇 시각화"}

<!--en:a5996e51-->
[3차원 이차 적합]{.kicker}

<!--en:208711af-->
- **$(-1, 0)$ 에서의 $\psi(x, y) = x e^{-x^2 - y^2}$ 이차 모델:** $\psi(-1, 0) = -e^{-1}$, $\nabla \psi(-1, 0) = (-e^{-1}, 0)^\top$, $\mathbf{H}_\psi(-1, 0) = 2e^{-1}\mathbf{I}$ 로부터 이차 테일러 근사식은 다음과 같다.
  $$q(x, y) = e^{-1}\bigl(-1 - (x + 1) + (x + 1)^2 + y^2\bigr)$$

<!--en:e4142b94-->
- **기하학적 일치:** $(-1, 0)$ 근방에서 곡면 $z = \psi(x, y)$(파란색)와 테일러 포물면 $z = q(x, y)$(주황색)는 함숫값, 그레이디언트, 곡률이 모두 일치한다.

<!--en:568bfc03-->
::: {.slide title="테일러 그릇의 삼차 나머지항 스케일링 검증"}

<!--en:8283c3dc-->
[삼차 나머지항]{.kicker}

<!--en:06e1dc4b-->
$(-1, 0)$ 에서 떨어진 $(-1 + d, d)$ 지점들에서 $\psi(x, y)$ 와 이차 근사 $q(x, y)$ 를 계산하면 나머지항이 $O(d^3)$ 으로 스케일링됨이 확인된다.

<!--en:e8bd4623-->
좌표 스텝 $d$ 를 $0.05$ 에서 $0.10$ 으로 두 배 키우면 오차 $|\psi - q|$ 가 거의 $8 = 2^3$ 배($0.000119 \to 0.000921$)로 커진다. 매 스텝 이 국소 이차 모델의 최소화점으로 곧장 점프하는 기법이 다변수 뉴턴법이다.

<!--en:2b9d7c63-->
::: {.slide title="고윳값을 통한 이계 도함수 판정법"}

<!--en:4115ea21-->
[임계점 분류]{.kicker}

<!--en:df1d8a8c-->
임계점 $\nabla f(\mathbf{x}_0) = \mathbf{0}$ 에서 대칭 헤세 행렬 $\mathbf{H} = \mathbf{H}_f(\mathbf{x}_0)$ 의 정규직교 고유기저 $\{(\lambda_i, \mathbf{q}_i)\}$ 로 $\mathbf{v}$ 를 전개하면 이차 형식이 대각화된다.

<!--en:b6fb7f74-->
**명제 ($\nabla f(\mathbf{x}_0) = \mathbf{0}$ 에서의 이차 최적성 조건):**

<!--en:f1a17e96-->
1. **극소점의 필요조건:** $\mathbf{x}_0$ 이 극소점이면 $\mathbf{H} \succeq 0$ 이다(모든 $\lambda_i \ge 0$).

<!--en:5437e4c3-->
2. **엄격한 극소점의 충분조건:** $\mathbf{H} \succ 0$(모든 $\lambda_i > 0$)이면 작은 $\boldsymbol{\delta} \ne \mathbf{0}$ 에 대해 $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) \ge \tfrac{1}{4}\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$ 이므로 $\mathbf{x}_0$ 은 엄격한 극소점이다($\mathbf{H} \prec 0$ 이면 엄격한 극대점).

<!--en:050c2b4f-->
3. **안장점:** $\mathbf{H}$ 가 엄격한 양의 고윳값과 엄격한 음의 고윳값을 모두 가지면 $f$ 가 양의 고유벡터를 따라 오르고 음의 고유벡터를 따라 내려가므로 $\mathbf{x}_0$ 은 **안장점**이다.

<!--en:e1914550-->
::: {.slide title="임계점에서의 네 가지 곡률 영역"}

<!--en:b8d63b39-->
[기하학적 분류]{.kicker}

<!--en:bf2979a1-->
- **(a) $\mathbf{H} \succ 0$ (극소점):** 모든 고윳값이 양수($(-1/\sqrt{2}, 0)$ 에서의 $\psi$); 등고선은 타원이며 $-\mathbf{H}\mathbf{v}$ 가 안쪽을 향한다.

<!--en:9688b44b-->
- **(b) $\mathbf{H} \prec 0$ (극대점):** 모든 고윳값이 음수($(+1/\sqrt{2}, 0)$ 에서의 $\psi$); 곡면이 모든 방향에서 아래로 휜다.

<!--en:cc85f50d-->
- **(c) 부정부호 $\mathbf{H}$ (안장점):** 부호가 섞임($\mathbf{0}$ 에서의 $x^4 + y^4 - 4xy$, $\lambda = \pm 4$); 쌍곡선 등고선이 한 축을 따라 안으로, 다른 축을 따라 밖으로 흐른다.

<!--en:92161b68-->
- **(d) 특이 준정부호 $\mathbf{H}$ (판정 불가):** 영 고윳값이 고차항에 제어권을 넘긴다($x^2 + y^4$ 은 최소점, $x^2 - y^4$ 은 안장점이지만 둘 다 $\mathbf{H}(\mathbf{0}) = \operatorname{diag}(2, 0)$).

<!--en:2ab5fd70-->
::: {.slide title="수치적 분류와 평평한 방향의 함정"}

<!--en:de9e7a8c-->
[유한 차분 헤세 행렬]{.kicker}

<!--en:c3d2a13b-->
중심 이차 차분으로 $2 \times 2$ 헤세 행렬을 계산해 고윳값으로 임계점을 분류할 때는 평평한 사차 방향의 유한 차분 절단 오차를 실제 곡률로 착각하지 않도록 양의 영 허용 오차 `tol`을 두어야 한다.

<!--en:27a54583-->
$(0, 0)$ 의 골짜기 $x^2 + y^4$ 에서 실제 이계 편도함수 $\partial_{yy} f(0, 0)$ 은 $0$ 이지만, 스텝 $h = 10^{-4}$ 인 유한 차분은 $2h^2 = 2 \times 10^{-8} > 0$ 을 반환한다. `tol=1e-6`을 설정하면 이차 판정법이 정당하게 **판정 불가**(inconclusive)로 분류한다.

<!--en:22b609ce-->
::: {.slide title="고차원 지형에서 안장점이 지배적인 이유"}

<!--en:35911c1c-->
[무작위 행렬 이론]{.kicker}

<!--en:4684577f-->
- **무작위 헤세 행렬의 고윳값 반발:** $n$ 차원에서 극소점은 $n$ 개 고윳값이 모두 양수여야 한다. GOE 무작위 대칭 행렬에서는 $P(\mathbf{H} \succ 0) \sim \exp(-\frac{\ln 3}{4}n^2) \ll 2^{-n}$ 이다.

<!--en:2c53a462-->
- **손실 대 지수 (Dauphin et al., 2014):** 높은 손실의 임계점은 압도적으로 안장점(음의 $\lambda_i$ 비율이 높음)인 반면, 극소점은 전역 최소 손실 바닥 부근에 집중된다.

<!--en:4cd049ec-->
::: {.slide title="제약 있는 최적화와 라그랑주 승수"}

<!--en:ef374ef9-->
[제약 곡면]{.kicker}

<!--en:3dc97455-->
- **$\mathbf{x}$ 를 $\{g(\mathbf{x}) = c\}$ 로 제한하기:** 제약 조건부 국소 최적점 $\mathbf{x}^\star$ 에서 제약 곡면에 접하는 임의의 이동 $\mathbf{v}$ 는 $f$ 에 일차 변화를 일으키지 않아야 하므로 $\mathbf{v} \cdot \nabla f(\mathbf{x}^\star) = 0$ 이다.

<!--en:289f71f3-->
- **접점에서 나란해지는 그레이디언트:** $\nabla g(\mathbf{x}^\star) \ne \mathbf{0}$ 이 제약 곡면에 수직이므로 $\nabla g(\mathbf{x}^\star)$ 에 직교하는 모든 벡터는 $\nabla f(\mathbf{x}^\star)$ 에도 직교하여 **라그랑주 조건**이 강제된다.
  $$\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star)$$

<!--en:319f81f9-->
- **풀이 예제 ($xy = 1$ 위의 $\min x^2 + y^2$):** $(2x, 2y) = \mu(y, x)$ 와 $xy = 1$ 을 연립하면 $\mu = 2$ 와 제곱 거리 $2$ 인 최근접점 $\pm(1, 1)$ 을 얻는다.

<!--en:ba3d41c5-->
::: {.slide title="개념 점검: 다변수 미적분학"}

<!--en:b6d9a92f-->
[복습 및 연습]{.kicker}

<!--en:2102d872-->
방향 도함수, 헤세 행렬 고윳값, 라그랑주 승수에 대한 이해를 점검해 보라.

<!--en:f9c4ee5f-->
1. **방향 도함수와 등위집합:** $(0, \log 2)$ 에서 log-sum-exp는 $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$ 을 가진다. 모든 단위 벡터 $\mathbf{u}$ 에 걸쳐 가능한 최대 방향 도함수 $D_{\mathbf{u}}f$ 와 그때의 단위 벡터 $\mathbf{u}$ 는 무엇인가?

<!--en:44261c89-->
2. **헤세 행렬 분류:** $\nabla f(\mathbf{x}_0) = \mathbf{0}$ 이고 $\mathbf{H}_f(\mathbf{x}_0) = \begin{bmatrix} 1 & 3 \\ 3 & 1 \end{bmatrix}$ 라 하자. $\mathbf{x}_0$ 은 극소점, 극대점, 안장점 중 무엇인가?

<!--en:37c65462-->
3. **최대 엔트로피의 라그랑주 승수:** $g(\mathbf{p}) = \sum_i p_i = 1$ 제약 아래 $\mathbf{z} \cdot \mathbf{p} - \sum_i p_i \log p_i$ 를 최대화하면 $z_i - \log p_i - 1 = \mu$ 를 얻는다. 어떤 확률 분포 $\mathbf{p}^\star$ 가 이 해가 되는가?

<!--en:557b98b6-->
**정답:**

<!--en:d4e69fb7-->
1. 코시–슈바르츠 부등식에 의해 최대 방향 도함수는 $\|\nabla f\|_2 = \sqrt{(1/3)^2 + (2/3)^2} = \sqrt{5}/3 \approx 0.745$ 이며 $\mathbf{u} = \nabla f / \|\nabla f\|_2 = \frac{1}{\sqrt{5}}(1, 2)^\top$ 방향에서 달성된다.

<!--en:a0acc007-->
2. $\mathbf{H}_f(\mathbf{x}_0)$ 의 대각합은 $2$ 이고 행렬식은 $1 - 9 = -8 < 0$ 이다($(1,1)^\top$ 방향 고윳값 $\lambda_1 = 4 > 0$, $(1,-1)^\top$ 방향 고윳값 $\lambda_2 = -2 < 0$). 고윳값 부호가 반대이므로 대각 원소가 양수임에도 $\mathbf{x}_0$ 은 **안장점**이다.

<!--en:53acb240-->
3. $z_i - \log p_i - 1 = \mu$ 를 풀면 $p_i = e^{z_i - 1 - \mu} \propto e^{z_i}$ 이고, $\sum_i p_i = 1$ 이 되도록 정규화하면 **소프트맥스** 분포 $p_i^\star = e^{z_i} / \sum_k e^{z_k}$ 를 얻는다.

<!--en:7555a790-->
::: {.slide title="요약: 다변수 미적분학 핵심 도구"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:3eff081a-->
| 수학적 대상 / 규칙 | 공식 및 조건 | 기하학적·딥러닝적 해석 |

<!--en:23f07d28-->
| **다변수 선형 모델** | $\ell(\mathbf{w}+\boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|)$ | 편도함수가 연속($C^1$)일 때 성립; 결합 가중치 이동 예측 |

<!--en:1b16d638-->
| **방향 도함수** | $D_{\mathbf{u}}\ell(\mathbf{w}) = \mathbf{u} \cdot \nabla_{\mathbf{w}}\ell(\mathbf{w})$ ($\|\mathbf{u}\|_2 = 1$) | 반직선 $\mathbf{u}$ 방향 순간 기울기; $[-\|\nabla\ell\|_2, +\|\nabla\ell\|_2]$ 로 유계 |

<!--en:68cf66de-->
| **최대 경사 하강과 등고선** | $\mathbf{u}^\star = -\nabla\ell / \|\nabla\ell\|_2$; $\mathbf{v}_{\text{tangent}} \cdot \nabla\ell = 0$ | $-\nabla\ell$ 은 등위집합 $\{\ell = c\}$ 에 수직으로 내리막을 가리킴 |

<!--en:5ccef131-->
| **대칭 헤세 행렬 $\mathbf{H}_f$** | $[\mathbf{H}_f]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j} = \frac{\partial^2 f}{\partial x_j \partial x_i}$ | 곡면 곡률 포착; log-sum-exp에서는 $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ |

<!--en:d9329394-->
| **이차 테일러 모델** | $f(\mathbf{x}_0+\boldsymbol{\delta}) \approx f(\mathbf{x}_0) + \nabla f\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top\mathbf{H}_f\boldsymbol{\delta}$ | 국소 이차 그릇; 접평면의 $O(\|\boldsymbol{\delta}\|^2)$ 오차 설명 |

<!--en:0045b466-->
| **이계 도함수 판정법** | $\nabla f(\mathbf{x}_0)=\mathbf{0}$ 에서 $\mathbf{v}^\top\mathbf{H}\mathbf{v} = \sum_i \lambda_i (\mathbf{q}_i^\top\mathbf{v})^2$ | $\lambda_i > 0 \Rightarrow$ 엄격 극소; $\lambda_i < 0 \Rightarrow$ 엄격 극대; 부호 혼합 $\Rightarrow$ 안장점 |

<!--en:5a5a07b6-->
| **라그랑주 승수** | $g(\mathbf{x}) = c$ 위에서 $\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star)$ | $f$ 의 등위집합이 제약 곡면에 접함 ($\nabla g(\mathbf{x}^\star) \ne \mathbf{0}$) |
