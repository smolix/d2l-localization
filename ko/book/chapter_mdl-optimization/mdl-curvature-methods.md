<!--en:15e3bac5-->
# 곡률 기법: 뉴턴 방법, 준뉴턴법 및 신뢰 영역

<!--en:01b52458-->
경사 하강법은 최소화하려는 함수의 곡률을 결코 직접 재지 않으며 그저 견뎌 낼 뿐입니다. 가장 가파른 방향이 스텝 크기에 상한을 씌우면 가장 완만한 방향은 기어가게 되고, 반복 횟수는 조건수 $\kappa$ 에 비례해(모멘텀을 추가하면 $\sqrt\kappa$ 에 비례해) 커집니다(:numref:`subsec_mdl-momentum-acceleration`). 이 장의 관통 예제 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 에서는 경사 하강법이 $6{,}908$ 스텝, 모멘텀이 $315$ 스텝 걸렸습니다. 하지만 이 문제는 눈으로만 봐도 단번에 풀 수 있습니다. 그레이디언트의 각 좌표를 고유 곡률($1$ 또는 $1000$)로 나누면 단 한 스텝 만에 최소점에 정확히 안착합니다. 옵티마이저가 곡률을 그저 버텨 내는 대신 적극적으로 반영하면 무엇을 달성할 수 있을까요?

<!--en:151ea6bb-->
고전적인 해답은 경사 하강법보다 한 세기 반이나 앞선 뉴턴 방법(Newton's method)입니다. 매 반복해에서 목적 함수에 이차 근사를 적합하고 그 이차함수의 최소화점으로 곧장 건너뜁니다. 이 절에서는 그 스텝이 얼마나 빠르게 수렴하는지, 비용은 얼마나 드는지, 어디에서 무너지는지, 그리고 이계도함수를 직접 구할 수 없을 때 그레이디언트만으로 곡률 정보를 얼마나 복원할 수 있는지 살펴봅니다. 최소점 근처에서 뉴턴 방법은 놀라울 만큼 빠르지만, 신경망에서는 헤세 행렬을 만드는 비용이 너무 비싸고 비볼록 함수에서는 최소점 못지않게 안장점으로도 쉽게 끌려갑니다. 이어서 두 가지 해법을 다룹니다. 연속된 그레이디언트 차이로부터 곡률을 재구성하는 준뉴턴법(quasi-Newton methods)과, 이차 모델이 실제 함수와 잘 들어맞는 근방 안으로 매 스텝을 제한하는 신뢰 영역 기법(trust-region methods)입니다.

<!--en:f655f1b2-->
심층 신경망 훈련에서는 이러한 고전 기법들이 1차 옵티마이저보다 훨씬 드물게 쓰이며, 그 이유를 솔직히 짚고 넘어갈 가치가 있습니다. 전체 헤세 행렬은 만들기에는 너무 거대하고, 미니배치 잡음은 그레이디언트 차이로 만든 곡률 추정치를 망가뜨립니다. 그럼에도 그 핵심 아이디어들은 딥러닝 곳곳에서 다시 모습을 드러냅니다. Adam의 좌표별 스케일링은 뉴턴 방법의 역헤세 행렬을 대각 행렬로 대신하는 역할을 하며(:numref:`sec_mdl-adaptive-stochastic-methods`), 곡률 행렬에 더하는 감쇠(damping) 항은 신뢰 영역과 똑같은 안정화 역할을 수행합니다. 가장 눈여겨볼 중심 결과는 뉴턴 방법의 이차 수렴(:eqref:`eq_mdl-opt-newton-error`)이며, 준뉴턴법 소절은 1회독 시 건너뛰어도 좋습니다. :numref:`sec_mdl-gradient-based-optimization` 에서는 두 가지 재료, 즉 백트래킹 직선 탐색의 Armijo 조건과 경사 하강법을 멈춰 세웠던 안장점을 가진 시험 함수 $\tfrac12 x^2 + \cos y$ 를 그대로 이어받아 사용합니다.

<!--en:5e0e312d-->
## 뉴턴 방법

<!--en:d80462f5-->
경사 하강법은 현재 지점에서 $f$ 의 선형 근사를 세웁니다. 선형 함수에는 최솟값이 없으므로 알고리즘 스스로 스텝 길이를 정할 수 없어 외부 학습률에 의존해야 합니다. 반면 이차 근사는 위로 휘기만 하면 유일한 최소점을 가지므로 국소 기하학이 스텝 길이를 자동으로 정해 줍니다.

<!--en:7cce7f9c-->
### 뉴턴 스텝

<!--en:90912a05-->
뉴턴 방법은 국소 곡률이 스텝의 방향과 길이를 모두 결정하게 합니다(:numref:`subsec_gd-newton`). $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$ 라 쓰고 변위 $\mathbf{p}$ 에 대한 2차 테일러 전개로 $\mathbf{x}_k$ 근처에서 $f$ 를 근사합시다:

<!--en:d7c7cc92-->
헤세 행렬 $\nabla^2 f(\mathbf{x}_k)$ 가 양의 정부호이면 모델 $m_k$ 는 유일한 최소화점을 갖는 엄격 볼록 그릇이며, 그 최소화점은 $\nabla m_k(\mathbf{p}) = \mathbf{g}_k + \nabla^2 f(\mathbf{x}_k)\,\mathbf{p} = \mathbf{0}$ 으로 구해집니다. 이를 $\mathbf{p}$ 에 대해 풀어 이동하면 **뉴턴 방법**을 얻습니다:

<!--en:fe5c3358-->
![$x_k = 1$ 에서 $f(x) = \tfrac14 x^4 + \tfrac12 x^2$ 위의 뉴턴 스텝 한 번. 모델 $m_k$(점선)는 $x_k$ 에서 $f$ 의 함숫값, 기울기, 곡률을 공유하며 스텝 $p$ 는 모델의 최소화점 $x_{k+1} = \tfrac12$ 로 이동한다. $f$ 의 실제 최소화점은 $x^\star = 0$ 이다.](../img/mdl-opt-newton-model.svg)

<!--en:6ac405c8-->
:numref:`fig_mdl-opt-newton-model` 에서는 1차원에서 이러한 스텝 한 번을 보여 줍니다. :eqref:`eq_mdl-opt-newton-step` 에는 스텝 크기 매개변수가 전혀 등장하지 않는다는 점에 주목하십시오. 역헤세 행렬이 각 방향을 고유 곡률에 맞게 재스케일링해 줍니다. 더 넓게 보면 뉴턴 방향은 양의 정부호 행렬 $\mathbf{P}$ 를 쓴 선조건화 스텝 $\mathbf{d} = -\mathbf{P}^{-1}\nabla f$ 계열에 속합니다(여기서는 $\mathbf{P} = \nabla^2 f$). $\nabla f^\top \mathbf{d} = -\nabla f^\top \mathbf{P}^{-1}\nabla f < 0$ 이므로 이러한 모든 방향은 하강 방향입니다. 사실 뉴턴 방향은 스텝 길이를 유클리드 노름이 아니라 헤세 행렬이 유도하는 노름으로 잴 때의 최급강하 방향에 불과합니다(:exref:`ex_mdl-gradient-based-optimization-show-that-is-de`).

<!--en:d5358fc2-->
양의 정부호 이차함수 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 에서는 테일러 모델이 정확하므로 조건수 $\kappa$ 가 얼마이든 단 한 번의 뉴턴 스텝이 즉시 최소화점에 안착합니다: $\mathbf{x}_1 = \mathbf{x}_0 - \mathbf{A}^{-1}\mathbf{A}\mathbf{x}_0 = \mathbf{0}$. 그 이유는 단순한 행렬 약분보다 훨씬 깊습니다. 뉴턴 방법은 **아핀 불변**(affine-invariant)이어서 좌표계 선택에 따라 궤적이 달라지지 않습니다. 임의의 가역 선형 변수 변환 $\mathbf{x} = \mathbf{T}\mathbf{y}$ 아래에서 $f(\mathbf{T}\mathbf{y})$ 위에 뉴턴 방법을 실행하면 $f$ 에 대한 뉴턴 반복해의 정확한 상(image)이 그대로 나옵니다. 반면 경사 하강법은 직교 행렬이 아닌 모든 $\mathbf{T}$ 아래에서 경로가 바뀌며 직교 행렬의 스칼라 배는 유효 스텝 크기만 재스케일링합니다(:exref:`ex_mdl-gradient-based-optimization-newton-show-that-any`). 어떤 선형 변환을 통하면 임의의 양의 정부호 이차함수를 완벽한 구면으로 바꿀 수 있으므로 조건수는 뉴턴 방법에 아무런 영향을 미치지 못합니다. 뉴턴 방법의 눈에 긴 계곡은 그저 잡아당긴 종이 위에 그린 둥근 그릇일 뿐입니다.

<!--en:ba1c9b52-->
### 이차 수렴

<!--en:33bcb181-->
일반적인 비이차 목적 함수에서는 테일러 모델이 국소 근사일 뿐이므로 한 스텝만으로는 충분하지 않습니다. 대신 놀라운 속도가 살아남습니다. 반복해가 최소화점의 근방에 일단 진입하면 뉴턴 방법은 기하 급수적 수렴보다 훨씬 빠르게 수렴하며, 그 증명에는 미적분학의 기본 정리 외에 거의 아무것도 필요하지 않습니다. 반복 $k$ 에서의 오차를 $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^\star$ 라 표기합시다.

<!--en:6e300e8f-->
**명제 (이차 수렴).** *$\nabla f(\mathbf{x}^\star) = \mathbf{0}$ 이라 하고, $\mathbf{x}^\star$ 주위의 한 공 위에서 헤세 행렬이 $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ 및 $\|\nabla^2 f(\mathbf{x}) - \nabla^2 f(\mathbf{y})\| \le L_2\|\mathbf{x} - \mathbf{y}\|$ 를 만족한다고 가정하자. $\mathbf{x}_k$ 가 이 공 안에 놓이면 다음이 성립한다:*

<!--en:191178d2-->
**증명.** $\nabla^2 f_k = \nabla^2 f(\mathbf{x}_k)$ 로 줄여 쓰자. $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ 이므로 뉴턴 업데이트에서 $\mathbf{x}^\star$ 를 빼면 $\mathbf{e}_{k+1} = \mathbf{e}_k - (\nabla^2 f_k)^{-1}\mathbf{g}_k = (\nabla^2 f_k)^{-1}\big[\nabla^2 f_k\,\mathbf{e}_k - (\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star))\big]$ 을 얻는다. $\mathbf{x}^\star$ 에서 $\mathbf{x}_k$ 까지의 선분을 따라 미적분학의 기본 정리를 적용하면 그레이디언트 차이는 $\int_0^1 \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\,\mathbf{e}_k\,dt$ 로 표현되므로 대괄호 안의 항은 $\int_0^1 \big[\nabla^2 f_k - \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\big]\mathbf{e}_k\,dt$ 가 된다. $\mathbf{x}_k$ 와 $\mathbf{x}^\star + t\mathbf{e}_k$ 사이의 거리가 $(1 - t)\mathbf{e}_k$ 이므로 헤세 행렬의 립시츠 상한으로부터 이 적분의 노름은 최대 $\int_0^1 L_2(1 - t)\|\mathbf{e}_k\|^2\,dt = \tfrac{L_2}{2}\|\mathbf{e}_k\|^2$ 이하이다. 이를 $\|(\nabla^2 f_k)^{-1}\| \le 1/\mu$ 와 결합하면 증명이 완성된다. $\blacksquare$

<!--en:058a3289-->
:eqref:`eq_mdl-opt-newton-error` 에서 뜻하는 바를 읽으려면 양변에 $L_2/(2\mu)$ 를 곱해 보십시오: $\tfrac{L_2}{2\mu}\|\mathbf{e}_{k+1}\| \le \big(\tfrac{L_2}{2\mu}\|\mathbf{e}_k\|\big)^2$. 스케일링된 오차가 매 스텝 제곱됩니다. 이 값이 $1$ 아래에서 출발하면 단조롭게 줄어들며 이후의 모든 반복해가 공 안에 머뭅니다. 일단 $0.1$ 아래로 내려가면 $10^{-2}$, $10^{-4}$, $10^{-8}$ 으로 급강하하여 매 반복마다 정확한 자릿수를 대략 두 배씩 늘립니다. 유효 숫자 한 자리를 얻는 데 약 $1{,}150$ 스텝이 걸리는 관통 예제 위의 경사 하강법과 비교해 보십시오. 다만 단서는 가정 속에 그대로 적혀 있습니다. 이 이차 수렴 속도는 엄격히 국소적이어서 반복해가 이미 $\mathbf{x}^\star$ 에 가까워지기 전까지는 아무것도 보장하지 않습니다.

<!--en:00daebf2-->
$\mathbf{x}^\star$ 에서 멀리 떨어진 곳에서는 헤세 행렬이 양의 정부호이더라도 순수 뉴턴 스텝이 오버슈트할 수 있습니다. 표준 안전장치는 **감쇠**(damping)입니다. 뉴턴 방향 $\mathbf{p}_k = -(\nabla^2 f(\mathbf{x}_k))^{-1}\mathbf{g}_k$ 를 따라 $\mathbf{x}_k + \alpha_k\mathbf{p}_k$ 로 업데이트하되, Armijo 조건 $f(\mathbf{x}_k + \alpha\mathbf{p}_k) \le f(\mathbf{x}_k) + c\,\alpha\,\mathbf{g}_k^\top\mathbf{p}_k$(:numref:`sec_mdl-gradient-based-optimization` 에 나온 Armijo 규칙의 일반 방향 형태)이 성립할 때까지 백트래킹으로 $\alpha_k \le 1$ 을 고릅니다. 양의 정부호 헤세 행렬을 갖는 최소화점 근처에서는 $c < \tfrac12$ 이기만 하면 전체 스텝 $\alpha = 1$ 이 이 검사를 자동으로 통과하므로, 이차 수렴이 일단 시작되면 감쇠는 아무런 추가 비용도 일으키지 않습니다.

<!--en:7040e56b-->
이 예측들을 코드로 검증하기 위해 $d = 5$ 차원의 합성 예제 $n = 200$ 개 위에서 $\ell_2$-정칙화 로지스틱 회귀를 사용합니다:

<!--en:bfbfcef0-->
여기서 이진 레이블 $y_i = \pm 1$ 은 로지스틱 모델에서 표집합니다(고윳값 기호 $\lambda$ 를 비워 두기 위해 가중치 감쇠 계수는 $\nu$ 로 표기합니다). 아래 설정 셀은 스텝 크기 $\eta = 0.5$ 로 경사 스텝 $4{,}000$ 번을 밟아 기준 최적점 $\mathbf{w}^\star$ 도 함께 계산하는데, 여기서 $L = \lambda_{\max}(\mathbf{X}^\top\mathbf{X})/(4n) + \nu$ 가 대략 $0.4$ 이므로 이 스텝 크기는 $2/L$ 보다 충분히 안전합니다(:exref:`ex_mdl-gradient-based-optimization-smoothness-constants`).

<!--en:8280cebb-->
이제 두 예측을 모두 직접 시험할 수 있습니다. 관통 이차함수 $\mathrm{diag}(1, 1000)$ 에서는 단 한 번의 뉴턴 스텝이 최적 고정 스텝 크기의 경사 하강법에 필요했던 $\log 10^6/\log(1001/999) \approx 6{,}908$ 스텝(:numref:`subsec_mdl-momentum-acceleration`)을 대체해야 합니다. 비이차 로지스틱 손실에서는 국소 수렴 단계가 시작된 뒤부터 매 반복마다 그레이디언트 노름의 지수가 대략 두 배씩 커져야 합니다.

<!--en:37274c65-->
두 예측 모두 그대로 맞아떨어집니다. 이차함수에서는 뉴턴 스텝 한 번이 오차를 0으로 몰아가는 반면, 최적 고정 스텝 경사 하강법은 스텝당 $0.998$ 씩만 수축하여 $6{,}908$ 회의 반복을 요구합니다. 로지스틱 손실에서는 그레이디언트 노름이 0.1 남짓에서 출발해 다섯 번째 반복에 이르면 $10^{-8}$ 아래로 떨어지며, 작아진 뒤부터 지수가 대략 두 배씩 뜁니다. 단 여섯 번의 반복 만에 뉴턴 반복해는 기준 최적점과 약 $10^{-15}$ 수준까지 일치하여 기준 해 자체의 정밀도에 도달합니다. 선형 연립방정식 풀이 여섯 번이 경사 스텝 $4{,}000$ 번의 일을 해낸 것입니다.

<!--en:1313a13d-->
### 스텝당 계산 비용

<!--en:28ecbc48-->
안타깝게도 반복 횟수만 비교하는 것은 뉴턴 방법을 과대평가하는 일입니다. 헤세 행렬은 $d^2$ 개의 원소를 담고 있으며 :eqref:`eq_mdl-opt-newton-step` 의 선형 연립방정식을 푸는 데는 일반적으로 스텝당 $O(d^3)$ 번의 연산이 듭니다. $d = 5$ 에서는 이 비용이 무시할 만하지만, 매개변수가 비교적 소박한 $10^8$ 개 수준인 신경망만 되어도 헤세 행렬의 원소가 $10^{16}$ 개에 달해 첫 스텝을 밟기도 전에 정확한 뉴턴 방법은 선택지에서 배제됩니다(:numref:`subsec_gd-newton`). 실용적인 대안들은 아래의 준뉴턴법처럼 그레이디언트로부터 헤세 행렬을 근사하거나, 저렴한 대각 및 구조화 선조건자(:numref:`sec_mdl-adaptive-stochastic-methods`)를 사용합니다.

<!--en:fc55be48-->
### 안장점

<!--en:af739f3f-->
계산 비용만이 뉴턴 방법의 유일한 단점도 아니고 가장 교훈적인 단점도 아닙니다. 뉴턴 스텝은 $\nabla m_k = \mathbf{0}$ 을 풀기 때문에 이차 모델의 정류점이 최소점이든 최대점이든 안장점이든 가리지 않고 그곳으로 건너뜁니다. 원점에 안장점을, $(0, \pi)$ 에 최솟값 $-1$ 을 갖는 :numref:`sec_mdl-gradient-based-optimization` 의 함수 $f(x, y) = \tfrac12 x^2 + \cos y$ 로 돌아가 $(0.5, 0.3)$ 에서 출발해 봅시다. 이곳에서 그레이디언트는 $(0.5, -\sin 0.3) = (0.5, -0.296)$ 이고 헤세 행렬 $\mathrm{diag}(1, -\cos 0.3) = \mathrm{diag}(1, -0.955)$ 는 부정부호입니다. 즉 곡면이 $x$ 를 따라서는 위로 휘고 $y$ 를 따라서는 아래로 휩니다. 크기 $\eta = 1$ 인 기본 경사 스텝과 비교할 때 뉴턴 스텝은 이 점에서 $y$ 를 어느 쪽으로 움직일까요?

<!--en:22e08fab-->
뉴턴의 첫 스텝은 $x$ 를 $0$ 으로, $y$ 를 $0.3 - \tan 0.3 = -0.0093$ 으로 보내고, 둘째 스텝은 $y$ 를 $2.7 \times 10^{-7}$ 로 보냅니다. 뉴턴 특유의 빠른 국소 수렴(여기서는 $y - \tan y \approx -y^3/3$ 이므로 삼차 수렴)이 작동하여 반복해를 곧장 $f = 1$ 인 안장점 $(0, 0)$ 으로 몰아넣고 있는 것입니다. 반면 경사 하강법은 $y$ 를 반대 방향으로 움직여 $0.60$, $1.16$, $2.07$, $2.95$, $3.140$, $3.1416$ 을 거쳐 $f = -1$ 인 최소점 $(0, \pi)$ 에 도달합니다. 더 풍부한 모델이 오히려 더 나쁜 점으로 이끈 셈입니다. $y$ 방향 곡률이 음수이기 때문에 이차 모델의 정류점이 안장점이 되며, 뉴턴 방법은 안장점과 최소점을 구별하지 못합니다. 신뢰 영역(:numref:`subsec_mdl-trust-region`)이 바로 이 결함을 고쳐 줍니다.

<!--en:600a83e4-->
## 준뉴턴법

<!--en:ac09dcdb-->
뉴턴 방법은 명시적인 이계도함수를 요구합니다. 그렇다면 이미 계산하고 있는 그레이디언트들로부터 곡률을 대신 추론할 수는 없을까요? 스텝을 따라 그레이디언트가 급격히 변한다면 목적 함수는 그 방향으로 큰 곡률을 가질 수밖에 없습니다. 이러한 변화를 기록하는 옵티마이저는 이계도함수를 단 한 번도 평가하지 않고도 헤세 행렬의 모델을 점진적으로 조립할 수 있습니다.

<!--en:32d76912-->
### 할선법

<!--en:e901e2b9-->
1차원에서는 아이디어가 즉각적입니다. 최근 두 그레이디언트를 잇는 할선의 기울기가 $f''$ 를 추정합니다:

<!--en:cd360d48-->
이것이 바로 $f''(x_k)$ 를 그레이디언트의 유한 차분으로 대체한 뉴턴 스텝인 **할선법**(secant method)입니다. 최소화점이 $\log 2 \approx 0.6931$ 인 $f(x) = e^x - 2x$ 에서 $x_0 = 0$, $x_1 = 1$ 로 시작해 봅시다. 첫 할선 기울기는 $h_1 = (e - 2) - (1 - 2) = e - 1 \approx 1.718$ 이어서 $x_2 = 1 - (e - 2)/1.718 \approx 0.582$ 를 줍니다. 그 뒤로 오차는 $1.1 \times 10^{-1}$, $1.6 \times 10^{-2}$, $9.3 \times 10^{-4}$, $7.7 \times 10^{-6}$, $3.6 \times 10^{-9}$ 으로 줄어듭니다. 각 오차는 직전 두 오차 곱의 대략 절반이므로(절반이라는 인자는 최소화점에서의 $f'''/(2f'')$ 에서 나옵니다), 정확한 자릿수가 스텝당 $1.6$ 에 수렴하는 배율로 늘어납니다. 뉴턴 방법의 배율 $2$ 보다는 살짝 느리지만 매 반복마다 이계도함수 없이 그레이디언트 한 번만 평가하면 됩니다. 1차원 이차함수 $\tfrac{\lambda}{2}x^2$ 에서는 할선 기울기가 정확히 $\lambda$ 와 같아 $x_1$ 에서 밟는 스텝이 곧장 최소화점에 안착합니다.

<!--en:41130dd9-->
$d$ 차원에서 이에 대응하는 할선 조건은 단일 벡터 방정식 하나뿐이므로 $d \times d$ 행렬을 확정하기에는 턱없이 부족합니다. 한 번의 스텝은 단 한 방향을 따른 곡률만 드러내기 때문입니다. 따라서 나머지 방향들을 채워 넣을 원칙 있는 규칙이 필요합니다.

<!--en:84a54ba0-->
### BFGS

<!--en:84c00ad4-->
**준뉴턴**(quasi-Newton) 기법은 역헤세 행렬의 근사치 $\mathbf{M}_k$ 를 유지하며, 매 스텝이 끝난 뒤 관측된 그레이디언트 변화량을 사용해 이를 갱신합니다. $\mathbf{x}_k$ 에서 $\mathbf{x}_{k+1}$ 로 이동한 뒤 다음 할선 쌍을 기록합니다:

<!--en:f143abb1-->
이차함수 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 에서는 그레이디언트 차이가 $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$ 를 만족하므로 실제 역헤세 행렬은 $\mathbf{y}_k$ 를 다시 $\mathbf{s}_k$ 로 보냅니다. 갱신된 근사 행렬 $\mathbf{M}_{k+1}$ 역시 동일한 **할선 방정식**(secant equation)을 따르도록 요구합시다:

<!--en:5d315373-->
:eqref:`eq_mdl-opt-secant` 의 조건을 만족하는 모든 대칭 행렬 가운데 **BFGS**(Broyden, Fletcher, Goldfarb, Shanno의 머리글자)는 적절히 가중된 프로베니우스 노름에서 직전 추정치 $\mathbf{M}_k$ 에 가장 가까운 행렬을 선택합니다:

<!--en:93da3cbe-->
:eqref:`eq_mdl-opt-bfgs` 의 식을 직접 유도하지 않더라도 이 식이 어떻게 작동하는지는 곧바로 읽어 낼 수 있습니다(간명함을 위해 쌍의 인덱스 $k$ 는 생략합니다). 오른쪽 인자 $\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top$ 은 $\gamma\,\mathbf{s}^\top\mathbf{y} = 1$ 이므로 $\mathbf{y}$ 를 0으로 보내는 한편, $\mathbf{s}$ 와 직교하는 모든 벡터는 그대로 둡니다. 따라서 첫째 항은 $\mathbf{M}_k$ 가 이전에 $\mathbf{y}$ 방향으로 예측했던 내용을 지우고, 둘째 항이 새로운 관측을 기록합니다: $\mathbf{M}_{k+1}\mathbf{y} = \gamma\,\mathbf{s}\,(\mathbf{s}^\top\mathbf{y}) = \mathbf{s}$ 가 되어 할선 방정식을 만족합니다.

<!--en:b0eff1b1-->
그 못지않게 중요한 성질로, 이 업데이트는 양의 정부호성을 보존하여 다음 탐색 방향 $-\mathbf{M}_{k+1}\nabla f(\mathbf{x}_{k+1})$ 이 계속 하강 방향으로 남도록 보장합니다. 영벡터가 아닌 임의의 벡터 $\mathbf{z}$ 에 대해 $\mathbf{w} = (\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top)\mathbf{z}$ 라 놓으면 $\mathbf{z}^\top\mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top\mathbf{M}_k\mathbf{w} + \gamma(\mathbf{s}^\top\mathbf{z})^2$ 입니다. $\mathbf{M}_k \succ 0$ 이고 $\gamma > 0$ 일 때 두 항은 모두 음이 아니며 동시에 0이 될 수 없습니다. $\mathbf{w} = \mathbf{0}$ 이면 $\mathbf{z} = \gamma(\mathbf{s}^\top\mathbf{z})\,\mathbf{y}$ 가 강제되는데 이는 $\mathbf{s}^\top\mathbf{z} \neq 0$ 을 요구하기 때문입니다. 조건 $\gamma > 0$ 은 스텝을 따라 방향 기울기가 증가했음을 뜻하는 **곡률 조건**(curvature condition) $\mathbf{y}_k^\top\mathbf{s}_k > 0$ 입니다. 엄격 볼록 목적 함수에서는 이 조건이 자동으로 성립하며, 일반 목적 함수에서는 Wolfe 조건이라 불리는 두 번째 직선 탐색 검사를 통해 이를 강제합니다 :cite:`Nocedal.Wright.2006`.

<!--en:96d48c84-->
할선 쌍들은 실제 곡률을 얼마나 빨리 복원할까요? $\mathbf{M}_0 = \mathbf{I}$ 와 정확한 직선 탐색 $\alpha = -\mathbf{g}^\top\mathbf{p}/(\mathbf{p}^\top\mathbf{A}\mathbf{p})$ 를 사용해 $(1, 1)$ 에서 2차원 이차함수 $\mathrm{diag}(1, 10)$ 위에 BFGS를 실행하고 매 스텝 후 $\mathbf{x}$ 와 $\mathbf{M}$ 을 함께 살펴봅시다.

<!--en:cd58327d-->
단 한 스텝 만에 $\mathbf{M}_1 \approx \mathrm{diag}(1.009, 0.100)$ 은 방금 탐침한 가파른 방향을 따라 이미 $\mathbf{A}^{-1}$ 에 가까워집니다. 두 번째 스텝 후에는 부동 소수점 반올림 오차 범위 내에서 $\mathbf{M}_2 = \mathbf{A}^{-1}$ 이 되고 $\mathbf{x}_2 = \mathbf{0}$ 에 도달합니다. 이러한 2차원 거동은 일반 차원으로 깔끔하게 확장됩니다. 정확한 직선 탐색을 곁들인 임의의 $d$ 차원 양의 정부호 이차함수 위에서는 각 할선 방정식이 후속 업데이트 이후에도 계속 유지되며 스텝들은 서로 $\mathbf{A}$-켤레($i \neq j$ 일 때 $\mathbf{s}_i^\top\mathbf{A}\mathbf{s}_j = 0$)를 이룹니다. 결국 $d$ 스텝 후 $\mathbf{M}_d\mathbf{A} = \mathbf{I}$ 가 되어 BFGS는 정확한 최소화점에 도달합니다(:exref:`ex_mdl-gradient-based-optimization-bfgs-quadratic`).

<!--en:ffc8f0b3-->
다만 유한 스텝 종료는 정확한 직선 탐색을 곁들인 이차함수에 국한된 성질이므로 일반적인 보장으로 받아들여서는 안 됩니다. 비이차 목적 함수에서는 직선 탐색이 부정확하고, 실제 헤세 행렬이 스텝마다 바뀌며, 확률적 그레이디언트가 $\mathbf{y}_k$ 를 오염시킵니다. 두 미니배치 그레이디언트의 차이는 곡률보다 표본 추출 잡음에 지배되는 경우가 흔하기 때문입니다. 게다가 전체 BFGS는 조밀한 $d \times d$ 행렬을 저장합니다. **L-BFGS**는 가장 최근 $m$ 개의 할선 쌍만 유지하여 결과로 얻어지는 역헤세 근사(스케일링된 항등 행렬에 랭크 최대 $2m$ 인 보정항을 더한 형태)를 $O(md)$ 시간과 메모리만으로 적용함으로써 메모리 비용을 피합니다 :cite:`Liu.Nocedal.1989`. 결정론적 중규모 문제에서는 매우 잘 작동하지만, 매번 새로운 미니배치 잡음이 들어와 그레이디언트 차이를 믿기 어려운 환경에서는 여전히 다루기 까다롭습니다.

<!--en:7422edf9-->
## 신뢰 영역

<!--en:68dacd73-->
뉴턴 방법이 $(0.5, 0.3)$ 에서 길을 잃었던 이유는 한 지점의 도함수들로 만든 국소 이차 모델을 전체 공간 어디에서나 신뢰했기 때문입니다. 그 모델은 그 지점 근처에서만 $f$ 를 정확히 반영합니다. 신뢰 영역 기법은 이 한계를 문자 그대로 받아들입니다. 음의 곡률 방향을 포함한 전체 곡률 정보는 그대로 유지하되, 모델을 신뢰할 수 있는 영역 안으로 스텝 크기를 제한합니다.

<!--en:241c8585-->
### 부분문제

<!--en:1764bdfd-->
$(0.5, 0.3)$ 에서 $\tfrac12 x^2 + \cos y$ 의 이차 모델은 $y$ 방향 곡률이 $-0.955$ 입니다. 아래로 한없이 휘어 내려가므로 비제약 최솟값을 묻는 것 자체가 무의미합니다. **신뢰 영역 기법**(trust-region method)은 그 대신 근사가 유효하다고 믿는 반지름 $\Delta_k$ 인 공 안에서 이차 모델을 최소화합니다:

<!--en:304c8522-->
여기서 $\mathbf{B}_k$ 는 정확한 헤세 행렬이거나 그 대칭 근사 행렬입니다. 연속 함수는 컴팩트 집합 위에서 반드시 최솟값을 달성하므로, $\mathbf{p}$ 를 닫힌 공 안으로 제한하면 $\mathbf{B}_k$ 가 음의 고윳값을 가질 때도 최소화점의 존재가 보장됩니다. 더 나아가 이 제약 문제의 정확한 해는 깔끔한 특성화를 갖습니다.

<!--en:30837a6e-->
**명제 (부분문제의 해).** *$\|\mathbf{p}\| \le \Delta$ 인 스텝 $\mathbf{p}$ 가 :eqref:`eq_mdl-opt-trust-region` 의 해가 될 필요충분조건은 다음을 만족하는 $\tau \ge 0$ 이 존재하는 것이다:*

<!--en:ec7fd0da-->
이 결과는 :citet:`Nocedal.Wright.2006` 의 정리 4.1이며, :exref:`ex_mdl-gradient-based-optimization-trust-region-saddle` 에서 이 조건들의 충분성을 증명합니다. 기하학적으로 신뢰 영역은 $\mathbf{B}$ 의 모든 고윳값에 균일한 이동량 $\tau$ 를 더해 이동된 이차함수를 볼록하게 만듭니다. 두 가지 경우가 나타납니다. $\mathbf{B}$ 가 양의 정부호이고 비제약 뉴턴 스텝이 이미 공 안에 들어오면 $\tau = 0$ 이 되어 그냥 뉴턴 스텝을 밟습니다. 그렇지 않으면 해는 경계 $\|\mathbf{p}\| = \Delta$ 위에 놓이며, $\tau$ 는 $\tau > -\lambda_{\min}(\mathbf{B})$ 구간에서 스칼라 방정식 $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ 의 근이 됩니다(좌변은 $\tau$ 가 커질수록 엄격하게 감소합니다).

<!--en:004edda7-->
이 스칼라 방정식이 근을 갖지 않는 유일한 예외는 $\mathbf{g}$ 가 $\mathbf{B}$ 의 최소 고윳값에 대응하는 고유벡터들과 직교하는 퇴화 사례인 *어려운 경우*(hard case)뿐입니다(:exref:`ex_mdl-gradient-based-optimization-trust-region-saddle` 의 (d)번에서 탐구합니다). :numref:`sec_mdl-constrained-optimization-duality` 에서 보겠지만 이동량 $\tau$ 는 제약 조건 $\tfrac12\|\mathbf{p}\|^2 \le \tfrac12\Delta^2$ 을 강제하는 라그랑주 승수에 불과합니다.

<!--en:4b290ee5-->
반복 사이사이에는 모델이 $f$ 의 실제 감소량을 얼마나 정확히 예측했는지에 따라 반지름 $\Delta_k$ 를 적응적으로 조절합니다. :eqref:`eq_mdl-opt-trust-region` 의 부분문제를 푼 뒤 예측 감소량에 대한 실제 감소량의 비율을 계산합니다:

<!--en:eada3770-->
비율이 $1$ 에 가까우면 이차 모델이 목적 함수와 잘 들어맞았다는 뜻입니다. 아래 구현에서는 $r_k > 0.1$ 일 때마다 스텝을 수락합니다. 이와 별개로 $r_k < \tfrac14$ 이면 반지름을 $\Delta \leftarrow \Delta/4$ 로 줄이고, $r_k > \tfrac34$ 이면서 스텝이 경계 $\|\mathbf{p}_k\| = \Delta_k$ 에 닿았으면 반지름을 두 배로 늘립니다.

<!--en:0cb55930-->
### 안장점에서의 신뢰 영역 스텝

<!--en:e8888092-->
$(0.5, 0.3)$ 에서 $\Delta = 0.5$ 로 신뢰 영역 스텝 한 번을 손으로 직접 계산해 봅시다. 이 지점에서 $\mathbf{g} = (0.5, -0.296)$ 이고 $\mathbf{B} = \mathrm{diag}(1, -0.955)$ 입니다. $\mathbf{B} + \tau\mathbf{I}$ 를 양의 준정부호로 만들려면 $\tau \ge 0.955$ 여야 하므로 $\tau = 0$ 은 불가능하고 스텝은 반드시 공의 경계 위에 놓여야 합니다. 최적성 연립방정식은 $p_1^2 + p_2^2 = 0.25$ 조건 아래 $(1 + \tau)p_1 = -0.5$ 및 $(\tau - 0.955)p_2 = 0.296$ 을 주며, 그 해는 $\tau \approx 1.60$, $\mathbf{p} \approx (-0.19, 0.46)$ 입니다. $(0.31, 0.76)$ 으로 이동하면 $f$ 가 $1.080$ 에서 $0.771$ 로 낮아집니다. 모델은 $0.316$ 감소를 예측했고 실제 감소량은 $0.309$ 이므로 비율은 $r = 0.98$ 이 되어 스텝이 수락되고 반지름은 두 배로 커집니다. 결정적으로 비제약 뉴턴 스텝 $(-0.5, -0.31)$ 이 안장점을 향해 곧장 행진했던 것과 달리, 신뢰 영역 스텝은 모델이 내려가는 음의 곡률 방향을 따라 안장점에서 *멀어지는* 쪽으로 움직입니다.

<!--en:c3ed8ad5-->
이 부분문제 해가 여러 번의 반복에 걸쳐 어디로 이어지는지 확인하기 위해 먼저 `tr_step(g, B, Delta)`를 구현합니다. 이 함수는 $\mathbf{B} \succ \mathbf{0}$ 이고 $\|\mathbf{B}^{-1}\mathbf{g}\| \le \Delta$ 일 때는 비제약 뉴턴 스텝을 반환하고, 그렇지 않을 때는 $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ 가 될 때까지 $\tau$ 에 대해 이분법을 수행합니다:

<!--en:d307f7bd-->
이제 $\mathbf{x} = (0.5, 0.3)$, $\Delta = 0.5$ 에서 시작해 $f_s$ 위에 신뢰 영역 반복을 여섯 번 실행하며 매 스텝의 반복해, 목적 함숫값, 스텝 노름 $\|\mathbf{p}\|$, 이동량 $\tau$, 일치 비율 $r$, 반지름 $\Delta$ 를 출력합니다:

<!--en:11ee997e-->
첫째 행이 앞선 손 계산과 정확히 일치합니다. 반지름은 $0.5$ 에서 $1$ 로, 다시 $2$ 로 두 배씩 커지며, 셋째 스텝(비율 $0.41$)은 반지름 변경 없이 수락됩니다. 세 번째 반복해 $(0.18, 1.75)$ 에 이르면 알고리즘은 헤세 행렬이 양의 정부호인 인력 영역으로 진입합니다. 그다음 반복부터는 비제약 뉴턴 스텝이 $\tau = 0$ 으로 신뢰 영역 공 안에 쏙 들어오므로 기법이 매끄럽게 순수 뉴턴 방법으로 전환되어 $f = -1$ 인 최소점 $(0, \pi)$ 으로 이차 수렴합니다. 여섯 번의 반복이면 충분하며, :numref:`fig_mdl-opt-trust-region-saddle` 에서 두 궤적을 대조합니다.

<!--en:e65c793e-->
![헤세 행렬이 $\mathrm{diag}(1,-0.96)$ 인 $\tfrac12 x^2 + \cos y$ 위의 $(0.5,0.3)$ 에서 출발한 뉴턴 방법과 신뢰 영역 기법. (a) 국소 이차 모델은 안장 곡면을 이룬다. 뉴턴 스텝은 그 정류점으로 이동하는 반면, 반지름 $\Delta = 0.5$ 인 공 위에서 모델을 최소화하면 음의 곡률 방향을 따라 안장점에서 멀어진다. (b) 뉴턴 방법은 $f = 1$ 인 안장점 $(0,0)$ 으로 이차 수렴하는 반면, 신뢰 영역 기법(초기 반지름 함께 표시)은 반지름이 $0.5, 1, 2$ 로 확장됨에 따라 여섯 스텝 만에 $f = -1$ 인 최소점 $(0,\pi)$ 에 도달한다.](../img/mdl-opt-trust-region-saddle.svg)

<!--en:03fa4ae5-->
신뢰 영역 부분문제를 정확히 풀려면 시험하는 각 $\tau$ 값마다 $\mathbf{B}_k + \tau\mathbf{I}$ 를 분해해야 합니다. 대규모 구현에서는 그 대신 스텝당 비용이 그레이디언트 평가 한 번과 거의 같은 헤세–벡터 곱(:numref:`sec_mdl-matrix-calculus-autodiff`)을 사용해 근사적으로 풉니다. 그러한 가속을 곁들이더라도 대규모의 잡음 섞인 딥러닝 목적 함수에서 BFGS나 신뢰 영역 기법이 확률적 경사 하강법을 대체하지는 못합니다.

<!--en:9d50f73c-->
지금까지 $\tfrac12 x^2 + \cos y$ 의 안장점은 두 옵티마이저의 발목을 잡았습니다. 경사 하강법은 직선 $y = 0$ 위의 시작점에서 멈춰 섰고, 뉴턴 방법은 일반적인 시작점에서조차 안장점으로 곧장 달려들었습니다. 신뢰 영역은 탈출에 성공하지만 매번 국소 모델을 실제 목적 함수와 대조해 점검해야 합니다. 그런데 이러한 예방책이 전혀 필요 없는 넓은 함수 부류가 있습니다. 안장점도 없고 가짜 분지도 없으며 모든 정류점이 곧 전역 최소점이 되는 함수들입니다. 그러한 함수들을 판별하는 일이 바로 :numref:`sec_mdl-convexity` 의 주제입니다.

<!--en:30ac03ff-->
## 요약

<!--en:0300390b-->
뉴턴 방법은 매 반복해에서 $f$ 의 국소 이차 모델을 최소화합니다. 조건수와 무관하게 임의의 양의 정부호 이차함수를 단 한 스텝에 풀며, 양의 정부호이고 립시츠 연속인 헤세 행렬을 갖는 최소화점 근처에서는 매 반복마다 오차를 제곱합니다. 그러나 이 속도에는 두 가지 장애물이 따릅니다. 매 스텝 $O(d^2)$ 메모리와 $O(d^3)$ 연산이 들어 신경망이 감당할 수 있는 범위를 훌쩍 넘어서며, 비제약 스텝이 최소점 못지않게 안장점으로도 강하게 끌려갑니다. BFGS는 과거 스텝 및 그레이디언트 차이들로부터 역헤세 행렬을 재구성하여 명시적인 이계도함수를 피하고 $d$ 차원 이차함수에서는 $d$ 스텝 만에 역헤세 행렬을 완전히 복원합니다. 신뢰 영역 기법은 매 스텝을 공 안으로 가두고 $f$ 의 예측 감소량과 실제 감소량을 비교해 그에 따라 공을 넓히거나 줄임으로써 어떤 이차 모델이든 안전하게 사용할 수 있게 만듭니다.

<!--en:2294243a-->
## 연습 문제

<!--en:0cf47e1b-->
1. **재매개변수화와 선조건화.** $\mathbf{T}$ 를 가역 행렬이라 하고 $h(\mathbf{y}) = f(\mathbf{T}\mathbf{y})$ 라 두어 $\mathbf{x} = \mathbf{T}\mathbf{y}$ 가 좌표 변환이 되게 합시다.
    1. $\nabla h$ 와 $\nabla^2 h$ 를 $f$ 의 도함수들로 표현하십시오. $\mathbf{y}_0 = \mathbf{T}^{-1}\mathbf{x}_0$ 에서 시작한 $h$ 의 뉴턴 반복해(:eqref:`eq_mdl-opt-newton-step`)가 $\mathbf{y}_k = \mathbf{T}^{-1}\mathbf{x}_k$ 를 만족함을 보이십시오(단, $\mathbf{x}_k$ 는 $f$ 의 뉴턴 반복해).
    1. 스텝 $\eta$ 로 $h$ 위에 경사 하강법을 실행하고 모든 반복해를 $\mathbf{x}_k = \mathbf{T}\mathbf{y}_k$ 로 다시 사상하십시오. 사상된 반복해가 어떤 양의 정부호 행렬 $\mathbf{P}$ 에 대해 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{P}^{-1} \nabla f(\mathbf{x}_k)$ 를 따름을 보이고 $\mathbf{P}$ 를 구하십시오. :exref:`ex_mdl-gradient-based-optimization-show-that-is-de` 의 (b)번에 의해 이 방향은 노름 $\|\cdot\|_{\mathbf{P}}$ 에서의 최급강하 방향입니다. 좌표 $\mathbf{y}$ 에서 $\|\mathbf{x}\|_{\mathbf{P}}$ 는 무엇입니까?
    1. 뉴턴 소절의 $\kappa = 1000$ 이차함수인 $\mathbf{A} = \mathrm{diag}(1, 1000)$ 을 갖는 $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top \mathbf{A}\,\mathbf{x}$ 에 대해, $\eta = 1$ 인 $h$ 위의 경사 하강법이 한 스텝 만에 최소화점에 도달하게 만드는 대각 행렬 $\mathbf{T}$ 를 구하십시오. 일반적인 양의 정부호 행렬 $\mathbf{A}$ 에 대해 그러한 $\mathbf{T}$ 를 구성하려면 무엇이 필요합니까?
   :exlabel:`ex_mdl-gradient-based-optimization-newton-show-that-any`

<!--en:69a8e86d-->
1. [code] **이차함수 위의 BFGS.** ● $\mathbf{A}$ 가 양의 정부호일 때 $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x} - \mathbf{b}^\top\mathbf{x}$ 라 하고, $\mathbf{M}_0 = \mathbf{I}$ 에서 정확한 직선 탐색과 함께 BFGS(:eqref:`eq_mdl-opt-bfgs`)를 실행합시다.
    1. $\mathbf{p}_k$ 를 따른 정확한 직선 탐색이 $\nabla f(\mathbf{x}_{k+1})^\top\mathbf{p}_k = 0$ 과 $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$ 를 줌을 보이십시오.
    1. 유전 성질(hereditary property)을 보이십시오. 즉 모든 $j < k$ 에 대해 $\mathbf{M}_k\mathbf{y}_j = \mathbf{s}_j$ 이고 스텝 $\mathbf{s}_0, \ldots, \mathbf{s}_{k-1}$, $\mathbf{s}_k$ 들이 서로 $\mathbf{A}$-켤레라면 모든 $j \le k$ 에 대해 $\mathbf{M}_{k+1}\mathbf{y}_j = \mathbf{s}_j$ 임을 증명하십시오(힌트: $j < k$ 일 때 $\mathbf{s}_j^\top\mathbf{y}_k = \mathbf{s}_j^\top\mathbf{A}\mathbf{s}_k = 0$). 이로부터 선형 독립인 $d$ 개의 스텝 후에는 $\mathbf{M}_d\mathbf{A} = \mathbf{I}$ 임을 도출하십시오.
    1. 고윳값이 $1$ 부터 $1000$ 까지 분포하는 무작위 회전된 $d = 6$ 차원 이차함수에서 본문의 BFGS 루프를 실행하십시오. 매 스텝 후 $\max_{j \le k}\|\mathbf{M}_{k+1}\mathbf{y}_j - \mathbf{s}_j\|$ 를 출력하여 반올림 오차 수준에 머묾과 $\mathbf{M}_6 = \mathbf{A}^{-1}$ 임을 확인하십시오. 똑같은 여섯 번의 그레이디언트 평가 후 최적 고정 스텝의 경사 하강법은 최소화점에서 얼마나 떨어져 있습니까?
    1. 대칭 랭크-1 업데이트 $\mathbf{M}_{k+1} = \mathbf{M}_k + \frac{(\mathbf{s} - \mathbf{M}_k\mathbf{y})(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top}{(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top\mathbf{y}}$ 역시 할선 방정식을 만족합니다. $\mathbf{y}^\top\mathbf{s} > 0$ 일 때조차 양의 정부호성을 유지하지 못하는 $2 \times 2$ 예제를 제시하고, 본문의 두 점검 조건 중 어느 것이 깨지는지 설명하십시오.
   :exlabel:`ex_mdl-gradient-based-optimization-bfgs-quadratic`

<!--en:d83e27a0-->
1. [code] **안장점에서의 신뢰 영역.** ● $\mathbf{B} = \mathrm{diag}(1, -1)$ 및 $\mathbf{g} = (\tfrac12, -\tfrac{3}{10})$ 을 갖는 모델 $m(\mathbf{p}) = \mathbf{g}^\top\mathbf{p} + \tfrac12\mathbf{p}^\top\mathbf{B}\mathbf{p}$ 를 생각합시다.
    1. $m$ 이 $\mathbb{R}^2$ 위에서 아래로 유계가 아니며 뉴턴 지점 $-\mathbf{B}^{-1}\mathbf{g} = (-\tfrac12, -\tfrac{3}{10})$ 이 최소점이 아니라 $m$ 의 안장점임을 보이십시오.
    1. 부분문제 명제의 조건들이 충분조건임을 증명하십시오. 즉 $\tau \ge 0$, $\mathbf{B} + \tau\mathbf{I} \succeq \mathbf{0}$, $\tau(\Delta - \|\mathbf{p}\|) = 0$ 과 함께 $(\mathbf{B} + \tau\mathbf{I})\mathbf{p} = -\mathbf{g}$ 이면 $\|\mathbf{q}\| \le \Delta$ 인 모든 벡터가 $m(\mathbf{q}) \ge m(\mathbf{p}) + \tfrac{\tau}{2}(\|\mathbf{p}\|^2 - \|\mathbf{q}\|^2) \ge m(\mathbf{p})$ 를 만족함을 보이십시오(힌트: $\mathbf{p}$ 주위에서 $m(\mathbf{q}) - m(\mathbf{p})$ 를 전개하고 $\mathbf{g} = -(\mathbf{B} + \tau\mathbf{I})\mathbf{p}$ 를 사용하십시오).
    1. $\Delta = \tfrac12$ 에 대해 $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ 위에서 이분법으로 $\tau \ge 1$ 을 찾고(정답은 $\tau \approx 1.65$, $\mathbf{p} \approx (-0.19, 0.46)$), 뉴턴 스텝은 음의 곡률 좌표를 줄이는 반면 이 스텝은 그 좌표를 늘림을 확인하십시오.
    1. $\mathbf{g}$ 를 $(\tfrac12, 0)$ 으로 바꾸십시오. 모든 $\tau > 1$ 에 대해 $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \tfrac12/(1 + \tau) \le \tfrac14$ 이어서 경계 방정식이 $\tau > 1$ 인 해를 갖지 않음을 보이십시오. 공 위의 최소화점들을 직접 구하고($\tau = 1$ 및 $p_2 = \pm\sqrt{\Delta^2 - p_1^2}$ 을 가짐), 그레이디언트가 보지 못하는 음의 곡률 방향을 공이 어떻게 처리하는지 한 문장으로 설명하십시오.
   :exlabel:`ex_mdl-gradient-based-optimization-trust-region-saddle`

<!--en:72a34797-->
[토론](https://d2l.discourse.group/t/36879)

<!--en:171a968a-->
곡률 기법: 뉴턴 방법, 준뉴턴법 및 신뢰 영역<br>**뉴턴 스텝 · 아핀 불변성 · 이차 수렴 · BFGS · 신뢰 영역 부분문제**

<!--en:3cdc8bb0-->
::: {.slide title="곡률 존중하기 대 곡률 모델링하기"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:2d402d5c-->
$(1, 1)$ 에서 출발하는 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ 위에서 곡률을 모델링하면 반복 횟수가 극적으로 달라진다:

<!--en:46a3c113-->
- **경사 하강법($6{,}908$ 스텝):** 단일 스칼라 상한 $L = 1000$ 만 쓰므로 가파른 축이 $\eta < 2/L$ 을 강제하는 동안 완만한 축이 기어간다.

<!--en:0db2f273-->
- **헤비볼 모멘텀($315$ 스텝):** $\mu = 1, L = 1000$ 을 사용해 모드 감쇠율을 $\sqrt{\kappa}$ 로 균등화한다.

<!--en:ead6e19d-->
- **뉴턴 방법($1$ 스텝):** 전체 헤세 행렬 $\nabla^2 f = \mathrm{diag}(1, 1000)$ 을 사용해 각 좌표를 정확한 곡률로 재스케일링한다.

<!--en:b06b5fe4-->
::: {.slide title="2차 테일러 모델과 뉴턴 스텝"}

<!--en:e5b15e13-->
[뉴턴 방법]{.kicker}

<!--en:073b4e08-->
**뉴턴 방법**은 $\mathbf{x}_k$ 주위의 국소 이차 테일러 근사 $m_k(\mathbf{p})$ 를 최소화한다:

<!--en:8e8c69f3-->
- **유일한 그릇 최소점:** $\nabla^2 f(\mathbf{x}_k) \succ \mathbf{0}$ 일 때 $\nabla m_k(\mathbf{p}) = \mathbf{0}$ 으로 놓으면 $\mathbf{x}_{k+1} = \mathbf{x}_k - (\nabla^2 f(\mathbf{x}_k))^{-1}\nabla f(\mathbf{x}_k)$ 를 얻는다.

<!--en:166bbdf5-->
- **자연스러운 단위 스텝:** 역헤세 행렬이 스텝의 방향과 물리적 단위를 모두 자동으로 맞춘다($\eta = 1$).

<!--en:e55b00e6-->
::: {.slide title="선조건화된 최급강하와 기하학"}

<!--en:e5b15e13-2-->
[뉴턴 방법]{.kicker}

<!--en:0e7a74c4-->
임의의 대칭 양의 정부호 선조건자 $\mathbf{P} \succ \mathbf{0}$ 에 대해 스텝 $\mathbf{d} = -\mathbf{P}^{-1}\nabla f(\mathbf{x})$ 는 마할라노비스 노름 $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\mathbf{d}}$ 에서의 최급강하 방향이다:

<!--en:40cefbac-->
- **최적화 계열의 통합:** $\mathbf{P} = \mathbf{I}$ 는 GD를, 대각 $\mathbf{P}$ 는 AdaGrad/Adam을, $\mathbf{P} = \nabla^2 f(\mathbf{x}_k)$ 는 뉴턴 방법을 복원한다.

<!--en:a8ecd584-->
::: {.slide title="조건수를 제거하는 아핀 불변성"}

<!--en:e5b15e13-3-->
[뉴턴 방법]{.kicker}

<!--en:40d8837e-->
$h(\mathbf{y}) = f(\mathbf{T}\mathbf{y})$ 인 임의의 가역 좌표 변환 $\mathbf{x} = \mathbf{T}\mathbf{y}$ 아래에서 그레이디언트와 헤세 행렬은 $\nabla h = \mathbf{T}^\top \nabla f$, $\nabla^2 h = \mathbf{T}^\top \nabla^2 f\,\mathbf{T}$ 로 변환되므로:

<!--en:92314ebd-->
- **완전한 $\kappa$-불변성:** $\mathbf{T} = \mathbf{A}^{-1/2}$ 이 임의의 길쭉한 이차 계곡 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 를 등방성 구면($\kappa = 1$)으로 사상하므로 뉴턴 방법의 궤적은 조건수에 완전히 무감각하다.

<!--en:0fe5252c-->
::: {.slide title="국소 이차 수렴: 오차 분해"}

<!--en:92320639-->
[수렴 증명]{.kicker}

<!--en:ff9d50c3-->
$\nabla f(\mathbf{x}^\star) = \mathbf{0}$ 인 비이차 최소화점 $\mathbf{x}^\star$ 근처에서 오차 $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^\star$ 는 얼마나 빠르게 줄어들까?

<!--en:7b2701b3-->
- **1단계: $\mathbf{x}_k$ 에서의 헤세 행렬로 새 오차 표현:** 뉴턴 업데이트에서 $\mathbf{x}^\star$ 를 빼고 $(\nabla^2 f_k)^{-1}$ 으로 묶어 낸다:
  $$\mathbf{e}_{k+1} = \mathbf{e}_k - (\nabla^2 f_k)^{-1}\mathbf{g}_k = (\nabla^2 f_k)^{-1}\Big[\nabla^2 f_k\,\mathbf{e}_k - \big(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\big)\Big]$$

<!--en:ea1e47b4-->
- **2단계: 미적분학의 기본 정리 적용:** 그레이디언트 차이를 선분 $\mathbf{x}^\star + t\mathbf{e}_k$ 를 따른 헤세 행렬 적분으로 적는다:
  $$\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star) = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\,\mathbf{e}_k\,dt$$

<!--en:0d5d7ed3-->
- **3단계: 적분 내부 결합:** 대괄호 안의 잔차는 $\int_0^1 \big[\nabla^2 f(\mathbf{x}_k) - \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\big]\mathbf{e}_k\,dt$ 가 된다.

<!--en:dd09816c-->
::: {.slide title="국소 이차 수렴: 유효 자릿수 두 배 증가"}

<!--en:92320639-2-->
[수렴 증명]{.kicker}

<!--en:8b88cef0-->
$\mathbf{x}^\star$ 근처에서 $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ 이고 $\nabla^2 f$ 가 $L_2$-립시츠이면 적분 잔차는 최대 $\tfrac{L_2}{2}\|\mathbf{e}_k\|^2$ 이하이다:

<!--en:d82b1cf1-->
- **정확한 자릿수 두 배 증가:** 스케일링된 오차 $\frac{L_2}{2\mu}\|\mathbf{e}_k\| < 10^{-1}$ 이 되면 매 뉴턴 스텝이 오차를 제곱한다($10^{-1} \to 10^{-2} \to 10^{-4} \to 10^{-8} \to 10^{-16}$).

<!--en:6597604e-->
- **감쇠 뉴턴 방법:** $\mathbf{x}^\star$ 에서 멀리 떨어져 있을 때는 $\mathbf{p}_k$ 를 따른 Armijo 백트래킹이 하강을 보장하며 $\mathbf{x}^\star$ 근처에서는 자동으로 $\alpha_k = 1$ 을 수락한다.

<!--en:d6437345-->
::: {.slide title="계곡과 로지스틱 손실에서의 뉴턴 방법"}

<!--en:63718f6d-->
[실험적 검증]{.kicker}

<!--en:0451e1a4-->
$\kappa = 1000$ 이차함수 $\mathrm{diag}(1, 1000)$ 과 $\ell_2$-정칙화 로지스틱 회귀($n = 200$ 개 예제, $d = 5$ 개 가중치, $\nu = 0.1$)에서 뉴턴 방법을 검증한다:

<!--en:09fd8e35-->
- $\kappa = 1000$ 계곡에서는 뉴턴 스텝 $1$ 번이 경사 하강법 $6{,}908$ 스텝을 대체한다.

<!--en:df6d91a3-->
- 비이차 로지스틱 손실에서는 매 스텝 $\|\nabla f\|$ 가 제곱되어($10^{-1}$ $\to$ $10^{-2}$ $\to$ $10^{-3}$ $\to$ $10^{-6}$ $\to$ $10^{-11}$ $\to$ $10^{-17}$) 선형 풀이 $6$ 번으로 경사 하강법 $4{,}000$ 스텝과 일치한다.

<!--en:9313d397-->
::: {.slide title="딥러닝 규모에서 정확한 뉴턴 방법이 실패하는 이유"}

<!--en:bd602953-->
[계산 비용]{.kicker}

<!--en:fe17f1b1-->
- **이차 메모리와 삼차 연산:** $\nabla^2 f(\mathbf{x}_k)$ 저장에는 $O(d^2)$ 메모리가, $(\nabla^2 f_k)\mathbf{p}_k = -\mathbf{g}_k$ 풀이에는 스텝당 $O(d^3)$ FLOPs가 든다.

<!--en:99761b6d-->
- **규모의 벽:** $d = 10^4$ 선형 층($400\text{ MB}$)에서는 감당 가능하지만, $d = 10^8$ ConvNet/ViT는 $40\text{ PB}$ 를, $d = 10^{11}$ LLM은 $10^{33}\text{ FLOPs}$ 를 요구한다.

<!--en:f41441c1-->
- **해법:** 저메모리 준뉴턴 업데이트(L-BFGS)와 대각/크로네커 선조건자.

<!--en:4c7e7f6a-->
::: {.slide title="비볼록 곡면에서의 안장점 끌림 현상"}

<!--en:4585c242-->
[비볼록 함정]{.kicker}

<!--en:c1828f25-->
뉴턴 방법은 $\nabla m_k(\mathbf{p}) = \mathbf{0}$ 으로 건너뛰므로 $\nabla^2 f$ 가 음의 고윳값을 가질 때마다 안장점과 극대점으로 끌려간다:

<!--en:9852ee79-->
- **역방향 스텝:** $(0.5, 0.3)$ 에서의 $f(x,y) = \tfrac12 x^2 + \cos y$ 위에서 $-\sin y$ 를 $f_{yy} = -\cos y < 0$ 으로 나누면 업데이트 부호가 뒤집혀 뉴턴 방법을 안장점 $(0, 0)$ 쪽 오르막으로 끌어당긴다.

<!--en:89279411-->
::: {.slide title="안장점 근처에서의 뉴턴 방법 대 경사 하강법"}

<!--en:4585c242-2-->
[비볼록 함정]{.kicker}

<!--en:561ee039-->
$f(x, y) = \tfrac12 x^2 + \cos y$ 위의 $(0.5, 0.3)$ 에서 두 기법을 나란히 시작해 보면 더 풍부한 국소 모델이 어떻게 더 나쁜 정류점으로 수렴할 수 있는지 드러난다:

<!--en:a6534960-->
뉴턴 방법은 세 스텝 만에 $f = 1$ 인 안장점 $(0, 0)$ 으로 빨려 들어가는 반면, 경사 하강법($\eta = 1$)은 음의 그레이디언트를 따라 내리막으로 내려가 $f = -1$ 인 전역 최소점 $(0, \pi)$ 에 도달한다.

<!--en:96f4d0c5-->
::: {.slide title="그레이디언트로부터 곡률 추론하기: 할선 규칙"}

<!--en:0666593d-->
[준뉴턴법]{.kicker}

<!--en:8d95ab26-->
1차원에서 **할선법**(secant method)은 최근 두 그레이디언트로부터 $f''(x_k)$ 를 추정한다:

<!--en:5edd0033-->
- **초선형 수렴:** 일계도함수만 쓰고도 오차가 $e_{k+1} \approx C e_k e_{k-1}$ 을 따라 매 스텝 정확한 자릿수를 황금비 $\approx 1.618$ 배씩 늘린다.

<!--en:cc0e7763-->
::: {.slide title="다변수 할선 방정식과 BFGS"}

<!--en:0666593d-2-->
[준뉴턴법]{.kicker}

<!--en:bd38ed44-->
$d$ 차원에서 **준뉴턴법**은 대칭 양의 정부호 근사 행렬 $\mathbf{M}_k \approx (\nabla^2 f(\mathbf{x}_k))^{-1}$ 을 유지하며 관측된 스텝 및 그레이디언트 차이로부터 이를 업데이트한다:

<!--en:d1377c59-->
- **할선 방정식:** 이차함수 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 에서는 $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$ 이므로 $\mathbf{M}_{k+1}$ 이 $\mathbf{y}_k$ 를 다시 $\mathbf{s}_k$ 로 사상하도록 요구한다:
  $$\mathbf{M}_{k+1}\,\mathbf{y}_k = \mathbf{s}_k$$

<!--en:b4415e0d-->
- **BFGS 업데이트:** $d$ 개의 방정식만으로는 $d \times d$ 대칭 행렬을 유일하게 정할 수 없으므로 **BFGS**는 $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$ 를 만족하는 대칭 행렬 가운데(가중 프로베니우스 노름에서) $\mathbf{M}_k$ 에 가장 가까운 행렬을 선택한다:
  $$\mathbf{M}_{k+1} = \big(\mathbf{I} - \gamma_k\mathbf{s}_k\mathbf{y}_k^\top\big)\,\mathbf{M}_k\,\big(\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top\big) + \gamma_k\mathbf{s}_k\mathbf{s}_k^\top, \qquad \gamma_k = \frac{1}{\mathbf{y}_k^\top \mathbf{s}_k}$$

<!--en:03b83d92-->
::: {.slide title="BFGS가 양의 정부호성을 보존하는 원리"}

<!--en:0666593d-3-->
[준뉴턴법]{.kicker}

<!--en:d7345a7e-->
$\mathbf{w} = (\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top)\mathbf{z}$ 및 $\gamma_k = 1/(\mathbf{y}_k^\top\mathbf{s}_k)$ 라 하면 BFGS 이차 형식은 다음과 같다:

<!--en:cd00b45e-->
- **지우고 새로 쓰기:** $(\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top)$ 이 $\mathbf{y}_k$ 방향의 기존 예측을 지우고, $+\gamma_k\mathbf{s}_k\mathbf{s}_k^\top$ 이 $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$ 를 새로 기록한다.

<!--en:b9af28c9-->
- **곡률 조건:** $\mathbf{M}_k \succ \mathbf{0}$ 이고(Wolfe 직선 탐색으로 강제되는) $\mathbf{y}_k^\top\mathbf{s}_k > 0$ 일 때마다 $\mathbf{M}_{k+1} \succ \mathbf{0}$ 이 보장된다.

<!--en:fd7c2ef7-->
::: {.slide title="d스텝 만에 정확한 역헤세 행렬을 복원하는 BFGS"}

<!--en:0666593d-4-->
[준뉴턴법]{.kicker}

<!--en:cc93c9a1-->
정확한 직선 탐색과 $\mathbf{M}_0 = \mathbf{I}$ 를 써서 $(1, 1)$ 에서 $\mathbf{A} = \mathrm{diag}(1, 10)$ 을 풀면 BFGS는 1스텝에서 가파른 방향을 탐침하고 $d = 2$ 스텝에서 $\mathbf{A}^{-1} = \mathrm{diag}(1, 0.1)$ 을 정확히 복원한다:

<!--en:85c20af9-->
- **큰 $d$ 를 위한 L-BFGS:** 조밀한 $d \times d$ 행렬 $\mathbf{M}_k$ 저장에는 여전히 $O(d^2)$ 메모리가 든다. **L-BFGS**는 최근 $m$ 개의 쌍 $\{(\mathbf{s}_j, \mathbf{y}_j)\}$ 만 저장하여 $O(md)$ 시간과 메모리로 $\mathbf{M}_k\mathbf{g}_k$ 를 적용한다. 결정론적 문제에는 이상적이지만 $\mathbf{y}_k$ 에 섞이는 미니배치 잡음에는 취약하다.

<!--en:7ec0f921-->
::: {.slide title="신뢰 영역 기법: 모델 반지름 제한하기"}

<!--en:7e615035-->
[신뢰 영역]{.kicker}

<!--en:780aac47-->
뉴턴 방법이 $\tfrac12 x^2 + \cos y$ 의 안장점으로 달려든 이유는 국소 테일러 근사를 $\mathbb{R}^d$ 전체에서 신뢰했기 때문이다. **신뢰 영역 기법**은 음의 곡률 방향을 포함한 전체 이차 모델을 유지하면서 스텝 $\mathbf{p}$ 를 반지름 $\Delta_k$ 인 공 안으로 제한한다:

<!--en:64d48c32-->
- **항상 잘 정의됨:** 닫힌 공 $\{\mathbf{p} : \|\mathbf{p}\| \le \Delta_k\}$ 는 컴팩트하고 $m_k$ 는 연속이므로 $\mathbf{B}_k = \nabla^2 f(\mathbf{x}_k)$ 가 부정부호이거나 음의 정부호일 때도 부분문제의 전역 최소화점이 항상 존재한다.

<!--en:7321c6b9-->
- **안장점 탈출:** 음의 고윳값을 갖는 $\mathbf{B}_k$ 의 임의의 고유벡터 방향을 따라 이차 모델이 아래로 휘므로 공 안에서 $m_k$ 를 최소화하면 자동으로 $\mathbf{p}$ 를 안장점 반대쪽 경계 $\|\mathbf{p}\| = \Delta_k$ 끝까지 밀어낸다.

<!--en:1c175282-->
::: {.slide title="신뢰 영역 공의 최적성 조건"}

<!--en:7e615035-2-->
[신뢰 영역]{.kicker}

<!--en:f761d83d-->
벡터 $\|\mathbf{p}\| \le \Delta$ 가 공 안에서 $m_k(\mathbf{p})$ 를 전역 최소화할 필요충분조건은 다음을 만족하는 $\tau \ge 0$ 이 존재하는 것이다:

<!--en:e254b72c-->
- **내부($\tau = 0$):** $\mathbf{B} \succ \mathbf{0}$ 이고 $\|\mathbf{B}^{-1}\mathbf{g}\| \le \Delta$ 이면 순수 뉴턴 스텝을 밟는다.

<!--en:88b4d0f1-->
- **경계($\tau > -\lambda_{\min}(\mathbf{B})$):** $\mathbf{B} + \tau\mathbf{I} \succ \mathbf{0}$ 및 $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ 가 될 때까지 모든 고윳값을 위로 이동시켜 음의 곡률 방향 부호를 뒤집고 안장점을 탈출한다.

<!--en:2b44a7b4-->
::: {.slide title="신뢰 영역 스텝으로 안장점 탈출하기"}

<!--en:7e615035-3-->
[신뢰 영역]{.kicker}

<!--en:8d156676-->
$f(x,y) = \tfrac12 x^2 + \cos y$ 위의 $\mathbf{x}_0 = (0.5, 0.3)$ 에서 반지름 $\Delta = 0.5$ 로 신뢰 영역 부분문제를 손으로 풀어 보자:

<!--en:d5e5b3dc-->
- **국소 도함수:** $\mathbf{g} = (0.5, -0.296)$ 및 $\mathbf{B} = \mathrm{diag}(1, -0.955)$.

<!--en:f8fa9537-->
- **양의 준정부호 임곗값:** $\mathbf{B} + \tau\mathbf{I} = \mathrm{diag}(1 + \tau,\, \tau - 0.955) \succeq \mathbf{0}$ 을 요구하면 $\tau \ge 0.955 > 0$ 이 강제되므로 스텝은 반드시 경계 $\|\mathbf{p}\| = 0.5$ 위에 놓여야 한다.

<!--en:80912560-->
- **경계 연립방정식:** $p_1^2 + p_2^2 = 0.25$ 아래에서 $(1 + \tau)p_1 = -0.5$ 와 $(\tau - 0.955)p_2 = 0.296$ 을 푼다:
  $$\tau \approx 1.60, \qquad \mathbf{p} \approx (-0.19,\, +0.46), \qquad \mathbf{x}_1 = \mathbf{x}_0 + \mathbf{p} \approx (0.31,\, 0.76)$$

<!--en:72787237-->
- **뉴턴 방법과의 비교:** 비제약 뉴턴 스텝은 안장점 $(0, 0)$ 을 *향해* $(-0.5, -0.31)$ 로 이동한 반면, 이동된 행렬 $(\mathbf{B} + \tau\mathbf{I}) \succ \mathbf{0}$ 은 $p_2$ 의 부호를 뒤집어 안장점에서 *멀어지는* 스텝을 밟아 $f$ 를 $1.080$ 에서 $0.771$ 로 낮춘다.

<!--en:d23d7de4-->
::: {.slide title="일치 비율을 통한 적응적 반지름 제어"}

<!--en:7e615035-4-->
[신뢰 영역]{.kicker}

<!--en:1124b561-->
후보 스텝 $\mathbf{p}_k$ 를 계산한 뒤 알고리즘은 실제 손실 감소량을 이차 모델이 예측한 감소량과 비교한다:

<!--en:01c8610b-->
- 경계 위에서 $r_k > 0.75$ 이면 $\Delta_k$ 를 두 배로 늘리고($0.5 \to 1 \to 2$), 뉴턴 스텝이 공 안에 들어오면($k \ge 3$) $\tau = 0$ 인 순수 뉴턴 방법으로 전환되어 $6$ 스텝 만에 $(0, \pi)$ 에 도달한다.

<!--en:be2f2547-->
::: {.slide title="궤적 비교: 뉴턴 방법 대 신뢰 영역"}

<!--en:7e615035-5-->
[신뢰 영역]{.kicker}

<!--en:ce0b7a3d-->
- **패널 (a): 국소 안장 곡면:** $(0.5, 0.3)$ 에서 이차 모델 $m_0(\mathbf{p})$ 는 쌍곡 안장면이다. 순수 뉴턴 스텝은 원점의 정류점으로 건너뛰는 반면, 공 $\|\mathbf{p}\| \le 0.5$ 안에서 $m_0$ 를 최소화하면 아래로 휘는 $y$ 축을 따라간다.

<!--en:fc66f655-->
- **패널 (b): 전역 궤적:** 신뢰 영역은 두 스텝 만에 부정부호 영역을 탈출해 $\Delta$ 를 확장하고 넷째 스텝부터 순수 뉴턴 스텝($\tau = 0$)을 밟아 전역 최소점 $(0, \pi)$ 로 이차 수렴한다.

<!--en:a4e42d60-->
::: {.slide title="개념 점검: 곡률, 비용 및 감쇠"}

<!--en:26a317d8-->
[개념 점검]{.kicker}

<!--en:ab3740d8-->
2차 기법과 준뉴턴법에 대한 이해를 점검해 보자:

<!--en:e7825b8e-->
1. 뉴턴 방법이 스케일링된 오차 $\frac{L_2}{2\mu}\|\mathbf{e}_k\| = 10^{-1}$ 로 이차 수렴 영역에 진입했다고 하자. $\kappa = 10^3$ 에서의 경사 하강법과 비교할 때 $10^{-8}$ 에 도달하기까지 뉴턴 스텝이 몇 번 필요한가?

<!--en:2a2faf18-->
2. $\mathbf{B} = \mathrm{diag}(1, 4)$, $\mathbf{g} = (1, 4)$, 반지름 $\Delta = 2$ 인 신뢰 영역 부분문제에서 최적 승수 $\tau$ 와 스텝 $\mathbf{p}$ 는 무엇인가?

<!--en:1358f6eb-->
3. 왜 BFGS는 곡률 조건 $\mathbf{y}_k^\top \mathbf{s}_k > 0$ 을 요구하는가?

<!--en:a1c61764-->
**정답:** **(1) 뉴턴 스텝 3회:** 스케일링된 오차가 매 스텝 제곱된다($10^{-1}$ $\to$ $10^{-2}$ $\to$ $10^{-4}$ $\to$ $10^{-8}$). $\kappa = 10^3$ 에서의 경사 하강법은 자릿수 하나당 $\approx 1{,}150$ 스텝, 즉 일곱 자리에 약 **$8{,}050$ 스텝**이 필요하다. **(2) $\tau = 0$ 및 $\mathbf{p} = (-1, -1)$:** 여기서 $\mathbf{B} \succ \mathbf{0}$ 이고 비제약 뉴턴 스텝 $-\mathbf{B}^{-1}\mathbf{g} = (-1, -1)$ 의 노름이 $\sqrt{2} \approx 1.414 < \Delta = 2$ 이므로 공 내부에 엄격히 들어온다. **(3) $\mathbf{M}_{k+1} \succ \mathbf{0}$ 유지:** 이차 형식 $\mathbf{z}^\top\mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top\mathbf{M}_k\mathbf{w} + (\mathbf{s}_k^\top\mathbf{z})^2 / (\mathbf{y}_k^\top\mathbf{s}_k)$ 에서 양의 정부호성이 보존될 필요충분조건이 $\mathbf{y}_k^\top\mathbf{s}_k > 0$ 이기 때문이다.

<!--en:9526d5ca-->
::: {.slide title="요약: 2차 기법과 곡률 기법"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:250c6568-->
| 기법 | 스텝 / 부분문제 | 수렴 속도 | 스텝당 메모리 및 연산 | 딥러닝에서의 역할과 한계 |

<!--en:92089457-->
| **순수 뉴턴 방법** | $\mathbf{p}_k = -(\nabla^2 f_k)^{-1}\mathbf{g}_k$ | 이차 수렴($\|\mathbf{e}_{k+1}\| \le \frac{L_2}{2\mu}\|\mathbf{e}_k\|^2$), 아핀 불변 | $O(d^2)$ 메모리, $O(d^3)$ 풀이 | 큰 $d$ 에서 불가능; 안장점으로 끌려감 |

<!--en:18679a90-->
| **감쇠 뉴턴 방법** | Armijo 직선 탐색을 통한 $\mathbf{x}_k + \alpha_k \mathbf{p}_k$ | $\nabla^2 f_k \succ \mathbf{0}$ 일 때 전역 하강; 국소 이차 수렴($\alpha_k = 1$) | $O(d^2)$ 메모리, $O(d^3)$ 풀이 | $\mathbf{x}^\star$ 밖에서 오버슈트 방지; 여전히 $\nabla^2 f_k \succ \mathbf{0}$ 필요 |

<!--en:052258c2-->
| **BFGS / L-BFGS** | $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$ 를 푸는 랭크-2 업데이트 | 초선형 수렴($d$ 차원 이차함수에서 $d$ 스텝) | BFGS: $O(d^2)$; L-BFGS: $O(md)$ | 결정론적 중규모 적합의 표준; 미니배치 잡음에 민감 |

<!--en:f6373c9a-->
| **신뢰 영역** | $\min_{\|\mathbf{p}\| \le \Delta_k} m_k(\mathbf{p})$ $\iff$ $(\mathbf{B}_k + \tau\mathbf{I})\mathbf{p} = -\mathbf{g}_k$ | 음의 곡률 안장점 탈출; 국소 이차 수렴 | 스텝마다 부분문제 풀이 | 2차 선조건자의 스펙트럼 감쇠($\mathbf{B} + \tau\mathbf{I}$)에 동기 부여 |
