<!--en:3f1a15d6-->
# 기댓값과 그 그레이디언트

<!--en:d285a975-->
지금까지 최소화해 온 거의 모든 손실은 미니배치 예제들, 무작위 드롭아웃 마스크, 또는 입력에 주입된 잡음에 걸친 평균입니다. 무작위성의 원천이 모델 매개변수에 의존하지 않는 한 그러한 평균을 미분하는 일은 간단합니다. 평균의 도함수는 도함수들의 평균과 같으므로 미니배치 경사 하강법이 별도 장치 없이 곧바로 계산해 줍니다. 어려움은 매개변수가 확률 분포 자체를 제어할 때 발생합니다. 변분 오토인코더는 인코더가 출력한 평균과 분산을 가진 분포에서 잠재 코드를 추출하며, 정책 경사 에이전트(:numref:`sec_policygradient`)는 개선하려는 바로 그 정책에서 행동을 샘플링합니다. 두 경우 모두 목적 함수는 매개변수에 따라 분포가 이동하는 샘플들에 대한 기댓값이지만, 일단 추출되고 난 샘플은 그저 숫자 하나일 뿐입니다. 자신을 생성한 매개변수에 대한 기억을 전혀 품고 있지 않습니다.

<!--en:0e647f2b-->
이런 종류의 가장 단순한 문제를 살펴봅시다. $X\sim\mathcal N(\theta,1)$ 을 평균 $\theta$, 분산 1인 정규 확률변수라 하고 기대 제곱 손실을 택합니다.

<!--en:70bed0aa-->
표준 정규 확률변수 $Z$ 에 대해 $X=\theta+Z$ 로 쓰면 닫힌 형태를 즉시 구할 수 있습니다: $\mathbb{E}[(\theta+Z)^2]=\theta^2+2\theta\,\mathbb{E}[Z]+\mathbb{E}[Z^2]$. 여기서 대칭성에 의해 $\mathbb{E}[Z]=0$ 이고 $\mathbb{E}[Z^2]=1$ 입니다(:numref:`subsec_mdl-integration-by-parts`). $\theta=1.5$ 에서 정확한 도함수는 $\ell'(1.5)=3$ 입니다. 하지만 실전에서는 모델이 $X$ 의 샘플은 뽑을 수 있어도 $\ell(\theta)$ 를 닫힌 형태로 평가하지는 못합니다. 그렇다면 오직 샘플들만으로 $\ell'(\theta)$ 를 어떻게 추정할 수 있을까요?

<!--en:b1d3ee51-->
미적분학은 근본적으로 다른 두 가지 답을 내놓습니다. 둘 다 기댓값을 적분(:numref:`sec_mdl-integral_calculus`)으로 표현한 뒤 도함수를 적분 기호 안으로 밀어 넣습니다. 그 지점부터 두 경로가 갈라집니다. *스코어 함수*(score-function) 추정량은 샘플은 그대로 둔 채 확률 밀도를 미분하는 반면, *경로별*(pathwise) 추정량은 잡음 밀도는 그대로 둔 채 샘플을 미분합니다. 어느 기법도 모든 상황에서 우월하지는 않으며, 둘을 비교하는 일(:numref:`subsec_mdl-stochastic-gradient-estimators`)이 이 절의 중심 목표입니다. 미묘한 오류가 스며들기 쉬운 단계가 바로 적분 기호 안으로 도함수를 넣는 과정이므로, 먼저 기댓값을 적분으로 적는 방식을 간략히 되짚고 미분과 적분의 순서 교환이 언제 정당한지부터 확립하겠습니다.

<!--en:9338789b-->
## 적분으로서의 기댓값

<!--en:3b603a20-->
미분에 들어가기 전에 밀도와 기댓값에 관한 표기를 고정합시다. 확률 장(:numref:`sec_mdl-random_variables`)에서 두 개념을 상세히 전개하므로 여기서는 앞 절의 적분 언어로 다시 적기만 합니다. 영역 $\mathcal X$ 위의 확률 **밀도**(density)는 전체 적분이 $1$ 인 음이 아닌 함수입니다.

<!--en:373ce6f4-->
밀도 $p$ 를 갖는 확률변수 $X$ 가 구간 $[a, b]$ 에 떨어질 확률은 그 구간 위에서 $p$ 아래의 넓이인 $P(a\le X\le b)=\int_a^b p(x)\,dx$ 입니다(:numref:`sec_mdl-random_variables`). 밀도는 확률 자체가 아니라 단위 길이당 확률을 재므로 그 값은 $1$ 을 넘을 수 있습니다. 예를 들어 $[0,\tfrac12]$ 위의 균등 밀도는 지지집합 모든 곳에서 함숫값이 $2$ 입니다. 주된 관통 예제는 :numref:`sec_mdl-integral_calculus` 의 가우스 적분으로 정규화되는 밀도 $p(z)=e^{-z^2/2}/\sqrt{2\pi}$ 를 가진 **표준 정규 분포** $\mathcal N(0,1)$ 입니다.

<!--en:d0ccdf79-->
**기댓값**(expectation)은 각 결과에 확률 밀도로 가중치를 부여하여 $X$ 나 함수 $g(X)$ 의 가중 평균을 계산합니다.

<!--en:8826562a-->
기댓값 $\mathbb{E}[g(X)]$ 는 적분이 절대 수렴할 때, 즉 $\int_{\mathcal X}|g(x)|\,p(x)\,dx<\infty$ 일 때마다 잘 정의됩니다. 두꺼운 꼬리 분포는 이 조건을 어길 수 있는데, 예컨대 :exref:`ex_mdl-integral-calculus-heavy-tails` 의 코시 밀도는 유한한 평균을 갖지 않습니다.

<!--en:8228c5e8-->
딥러닝에서 기댓값이 닫힌 형태 수식을 갖는 경우는 드물며, 격자 위 수치 구적법은 꿈도 꿀 수 없는 수천 차원 공간에 사는 일이 흔합니다. 그 대신 $p$ 에서 독립 샘플 $x_1,\ldots,x_n$ 을 뽑아 *몬테카를로*(Monte Carlo) 추정치라 불리는 표본 평균 $\frac1n\sum_{i=1}^n g(x_i)$ 를 만듭니다. 단일 샘플 $g(X)$ 의 표준 편차가 $\sigma$ 이면 몬테카를로 평균은 차원과 무관하게 제곱근 평균 제곱 오차(RMSE) $\sigma/\sqrt n$ 을 가집니다(:numref:`subsec_mdl-monte-carlo`). 이 절의 두 그레이디언트 추정량 모두 이러한 형태의 몬테카를로 평균입니다. 둘 다 동일한 실제 그레이디언트에 대한 불편 추정량(unbiased estimator)이므로 오직 단일 샘플의 산포에서만 차이가 나며, 따라서 단일 샘플 표준 편차 $\sigma$ 가 둘을 비교하는 자연스러운 잣대가 됩니다.

<!--en:e20f990a-->
## 적분 기호 아래의 미분

<!--en:1477f52a-->
### 순서 교환

<!--en:b5602bf7-->
장난감 손실 $\ell(\theta)=\mathbb{E}[X^2]$ 은 매개변수 $\theta$ 에 따라 변하는 적분입니다. 일반적으로 매개변수는 두 곳을 통해 적분에 영향을 미칠 수 있습니다. 미적분학의 기본 정리(:numref:`sec_mdl-integral_calculus`)가 처리하는 적분 구간 끝점을 통해서이거나, 피적분함수 자체를 통해서입니다.

<!--en:56d252b2-->
적분 구간 끝점이 고정되어 있고 피적분함수만 $\theta$ 에 의존할 때는 도함수를 적분 안으로 밀어 넣어 미분합니다.

<!--en:fdc5a885-->
기하학적으로 전체 넓이의 변화율은 높이의 점별 변화율을 적분한 값과 같습니다. 미분과 적분의 이 자리바꿈을 *순서 교환*(swap)이라 부르겠으며 두 그레이디언트 추정량 모두 이에 의존합니다. 언뜻 보기에는 도함수가 차분 몫의 극한이고 적분이 합의 극한이며 유한 합과 차분은 언제나 교환되므로 이 항등식이 무해해 보입니다. 그러나 두 극한의 순서를 바꾸는 일은 결코 자동으로 보장되지 않으며 정칙성 조건을 요구합니다. 유계 $x$ 구간에서는 $\partial_\theta f$ 가 두 변수 모두에 대해 연속이면 충분합니다. 비유계 정의역에서는 $\theta$ 근방의 모든 $\theta'$ 에 대해 $|\partial_\theta f(x,\theta')|$ 를 위에서 누르는 적분 가능한 $x$ 의 함수가 추가로 필요합니다(:cite:`Folland.1999` 에서 증명 없이 인용하는 지배 수렴 정리의 즉각적인 귀결입니다). 정규 밀도를 가진 관통 예제 $f(x,\theta)=x^2p_\theta(x)$ 에서는 가우스 꼬리가 임의의 다항식 성장보다 빠르게 감쇠하므로 그러한 지배 상한 함수가 언제나 존재합니다.

<!--en:a40c20bc-->
### 라이프니츠 규칙

<!--en:e93e67ef-->
적분 구간의 끝점까지 $\theta$ 와 함께 움직일 때는 단순 순서 교환만으로는 불완전하여 틀린 답을 냅니다. 라이프니츠 규칙(Leibniz rule)이 빠진 경계항들을 채워 주며, 내부 변화량과 경계가 쓸고 지나가는 변화량이 단순히 더해집니다(:numref:`fig_mdl-leibniz-boundary`).

<!--en:fe9a187b-->
**명제 (라이프니츠 규칙).** *열린구간 안의 $\theta$ 에 대해 $\{(x,\theta):x\in[a(\theta),b(\theta)]\}$ 를 포함하는 영역에서 $f$ 와 $\partial_\theta f$ 가 연속이고 $a$ 와 $b$ 가 미분 가능하다고 하자. 그러면 다음이 성립한다.*

<!--en:169bec48-->
**증명.** $H(\alpha,\beta,\theta)=\int_\alpha^\beta f(x,\theta)\,dx$ 를 정의합시다. 미적분학의 기본 정리에 의해 $\partial_\beta H=f(\beta,\theta)$, $\partial_\alpha H=-f(\alpha,\theta)$ 이고, 유계 구간 $[\alpha,\beta]$ 위의 순서 교환에 의해 $\partial_\theta H=\int_\alpha^\beta\partial_\theta f\,dx$ 입니다. 세 편도함수가 모두 연속이므로 합성 $\theta\mapsto H(a(\theta),b(\theta),\theta)$ 에 다변수 연쇄 법칙(:numref:`sec_mdl-chain-rule-graphs`)을 적용하면 각각 $a'(\theta)$, $b'(\theta)$, $1$ 의 가중치가 곱해진 세 항이 합쳐집니다. $\blacksquare$

<!--en:c19a50dc-->
![균등 분포 예제인 $[0,\theta]$ 위 $f(x,\theta)=x/\theta$ 의 라이프니츠 규칙. $\theta$ 가 $d\theta$ 만큼 커지면 피적분함수 곡선이 $f(\cdot,\theta+d\theta)$ 로 이동하는 한편(점선; 여기서는 낮아지므로 빗금 친 영역은 줄어든 넓이를 뜻함), 오른쪽 경계가 바깥으로 움직이며 높이 $f(b,\theta)$, 폭 $b'\,d\theta$ 인 띠를 새로 쓸어 담습니다.](../img/mdl-cal-leibniz-boundary.svg)

<!--en:247352ce-->
경계항을 무시하는 일은 사소한 오차에 그치지 않고 도함수의 부호를 통째로 뒤집어 놓을 수 있습니다. $X$ 가 구간 $[0,\theta]$ 위에서 밀도 $1/\theta$ 인 균등 분포를 따른다고 합시다. 평균은 $\mathbb{E}[X]=\int_0^\theta\frac x\theta\,dx=\frac\theta2$ 이므로 실제 도함수는 $+\tfrac12$ 입니다. 피적분함수만 미분하면 $\int_0^\theta-\frac{x}{\theta^2}\,dx=-\tfrac12$ 이 나와 부호가 정반대가 됩니다. 여기에 위끝 경계 기여분 $f(\theta,\theta)\,b'(\theta)=\frac\theta\theta\cdot1=1$ 을 더해야 실제 도함수 $-\tfrac12+1=+\tfrac12$ 이 복원됩니다. 분포의 지지집합이 매개변수에 의존할 때마다 단순 순서 교환 단독으로는 성립하지 않습니다(:exref:`ex_mdl-integral-calculus-moving-support` 에서 $\mathbb{E}[X^2]$ 을 직접 풀어 봅니다).

<!--en:32f61b8d-->
### Log-Integral-Exp

<!--en:0c269f13-->
순서 교환은 log-sum-exp 함수의 연속 대응물도 만들어 냅니다. $\log\int e^{\theta x}p(x)\,dx$ 에 연쇄 법칙 및 :eqref:`eq_mdl-diff-under-integral` 의 공식을 적용하면 다음을 얻습니다.

<!--en:e600e67b-->
우변은 $e^{\theta x}p(x)$ 에 비례하는 지수적으로 *틸팅된*(tilted) 밀도 아래에서의 $x$ 평균입니다. 표준 정규 밀도의 경우 $\theta z-\tfrac12z^2=\tfrac12\theta^2-\tfrac12(z-\theta)^2$ 으로 완전제곱식을 만들면 틸팅된 밀도가 $\mathcal N(\theta,1)$ 이고 $\log\mathbb{E}[e^{\theta Z}]=\theta^2/2$ 임이 드러나며, 그 도함수 $\theta$ 는 실제로 틸팅된 평균과 일치합니다. log-sum-exp의 그레이디언트가 소프트맥스 벡터이듯 log-integral-exp의 그레이디언트는 기댓값입니다. 이 항등식은 :numref:`sec_mdl-exponential-family` 에서 로그 분배 함수의 도함수 $A'(\eta)$ 로 다시 만나게 됩니다.

<!--en:1b3e03ee-->
## 스코어 함수 그레이디언트와 경로별 그레이디언트

<!--en:94ff0dca-->
기대 손실에 순서 교환을 적용하면 적분 $\int g(x)\,\partial_\theta p_\theta(x)\,dx$ 가 나옵니다. 아쉽게도 이 적분은 몬테카를로 샘플링으로 직접 추정할 수 없습니다. $\partial_\theta p_\theta$ 는 확률 밀도가 아니므로(양수와 음수 값을 모두 취하고 전체 적분이 0임) 그로부터 샘플을 뽑을 수 없기 때문입니다. 단순한 항등식 두 개가 이 적분을 샘플로 추정할 수 있는 기댓값 형태로 다시 바꾸어 줍니다.

<!--en:19b0f589-->
### 스코어 함수 추정량

<!--en:1dc30004-->
$p_{\boldsymbol\theta}$ 를 $\boldsymbol\theta$ 로 매개변수화된 밀도라 합시다. $\log p_{\boldsymbol\theta}(x)$ 에 연쇄 법칙을 적용하면 **로그 도함수 항등식**(log-derivative identity)을 얻습니다.

<!--en:56acc4b3-->
말로 풀면 밀도의 그레이디언트는 밀도 자신에 로그 밀도의 그레이디언트를 곱한 것과 같으며, 이 벡터 $\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}$ 를 **스코어**(score)라 부릅니다. 순서 교환이 유효하고 $p_{\boldsymbol\theta}$ 의 지지집합이 $\boldsymbol\theta$ 에 따라 움직이지 않는 한 스코어의 기댓값은 0입니다: $\mathbb{E}[\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]=\int\nabla_{\boldsymbol\theta}p_{\boldsymbol\theta}\,dx=\nabla_{\boldsymbol\theta}\int p_{\boldsymbol\theta}\,dx=\nabla_{\boldsymbol\theta}1=\mathbf 0$. $[0,\theta]$ 위의 균등 밀도는 고정 지지집합이 왜 필수인지 잘 보여 줍니다. 스코어가 $\partial_\theta\log(1/\theta)=-1/\theta$ 이어서 기댓값이 $-1/\theta\ne0$ 인데, $\int_0^\theta p_\theta(x)\,dx=1$ 을 미분할 때 경계항 $p_\theta(\theta)=1/\theta$ 이 함께 붙기 때문입니다. 스코어의 영평균 성질은 피셔 정보(:numref:`sec_mdl-maximum_likelihood`)의 출발점이기도 합니다.

<!--en:07bc2d7f-->
$\boldsymbol\theta$ 에 의존하지 않는 함수 $g(x)$ 를 :eqref:`eq_mdl-log-derivative` 에 곱하고 적분하면 **스코어 함수 항등식**(score-function identity)이 나옵니다.

<!--en:4a3fd967-->
이 항등식은 기대 손실의 그레이디언트를 다시 $p_{\boldsymbol\theta}$ 아래의 기댓값으로 되돌려 놓습니다. 각 샘플의 손실 $g(x)$ 에 $\boldsymbol\theta$ 가 그 샘플의 로그 확률을 얼마나 강하게 높이는지로 가중치를 주는 것입니다. 몬테카를로로 이를 추정하려면 샘플 $x_i\sim p_{\boldsymbol\theta}$ 를 뽑아 $g(x_i)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(x_i)$ 의 평균을 구합니다. 강화 학습에서 이것이 정책 경사 기법(:numref:`sec_policygradient`)의 REINFORCE 추정량입니다 :cite:`Williams.1992`. ($g$ 역시 $\boldsymbol\theta$ 에 직접 의존한다면 곱 법칙에 의해 단순히 항 $\mathbb{E}[\nabla_{\boldsymbol\theta}g(X,\boldsymbol\theta)]$ 가 추가됩니다.)

<!--en:20003492-->
스코어의 평균이 0이므로 ($x$ 와 무관한) 임의의 상수 **베이스라인**(baseline) $b$ 를 $g(X)$ 에서 빼더라도 추정량에 편향이 생기지 않습니다(:numref:`sec_baselines`): $\mathbb{E}[(g(X)-b)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]=\mathbb{E}[g(X)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]$. $b$ 를 잘 고르면 추정치의 분산을 크게 줄일 수 있습니다.

<!--en:973453ba-->
### 경로별 추정량

<!--en:bccdef04-->
두 번째 항등식은 샘플에게 $\boldsymbol\theta$ 에 대한 기억을 되찾아 줍니다. 분포가 $\boldsymbol\theta$ 에 의존하지 않는 보조 잡음 변수 $\mathbf z\sim q$ 에 결정론적 변환 $x=T_{\boldsymbol\theta}(\mathbf z)$ 를 적용하여 $p_{\boldsymbol\theta}$ 의 샘플을 생성할 수 있는 경우가 많습니다. 예컨대 정규 확률변수 $\mathcal N(\mu,\sigma^2)$ 은 $z\sim\mathcal N(0,1)$ 에 대한 단순한 $\mu+\sigma z$ 입니다. 기댓값을 $\mathbf z$ 에 대한 적분으로 다시 쓰면 밀도에서 $\boldsymbol\theta$ 가 완전히 제거되므로 순서 교환이 **경로별 항등식**(pathwise identity)을 내놓습니다.

<!--en:aeefe2e5-->
밀도를 미분하는 대신 이 추정량은 샘플을 관통해 직접 미분합니다. 자동 미분이 $\boldsymbol\theta$ 에서 $T_{\boldsymbol\theta}$ 를 거쳐 $g$ 안으로 들어가는 경로를 추적하는 것입니다. *재매개변수화 트릭*(reparameterization trick)으로 널리 알려진 이 기법이 바로 변분 오토인코더가 가우스 잠재 변수를 통과해 역전파하는 방식입니다 :cite:`Kingma.Welling.2014,rezende2014stochastic`. 추정량 자체의 역사는 더 오래되어 시뮬레이션 문헌에서는 경로별 도함수 및 무한소 섭동 도함수라는 이름으로 오랫동안 사용되어 왔습니다 :cite:`Mohamed.Rosca.Figurnov.ea.2020`. 정당하게 적용하려면 $T_{\boldsymbol\theta}$ 가 $\boldsymbol\theta$ 에 대해 미분 가능하고, 경로를 따라 $g$ 가 미분 가능하며($X$ 가 연속 밀도를 가지면 립시츠 $g$ 로도 충분), 순서 교환을 위한 적분 가능 지배 상한이 존재해야 합니다. $X$ 의 지지집합이 $\boldsymbol\theta$ 에 따라 움직이더라도 밀도 $q$ 가 고정된 $\mathbf z$ 위에서 적분하므로 경계항은 결코 나타나지 않는다는 점에 주목하십시오.

<!--en:a7c17d2f-->
$g$ 의 미분 가능성 요건은 무시해도 되는 기술적 세부 사항이 아닙니다. $X=\theta+z$ 와 함께 양수 $x$ 에서 $1$, 그 외에서 $0$ 인 계단 함수 $g(x)=\mathbf{1}(x>0)$ 을 생각해 봅시다. 실제 기댓값 $\mathbb{E}[g(X)]=P(z>-\theta)$ 의 도함수는 $\varphi(\theta)=e^{-\theta^2/2}/\sqrt{2\pi}$ 이며 $\theta=1.5$ 에서 약 $0.13$ 입니다. 그러나 경로별 샘플 $\partial_\theta\mathbf{1}(\theta+z>0)$ 은 (확률이 0인 사건인) 단일 점 $z=-\theta$ 를 제외한 모든 $z$ 에서 $0$ 이므로 경로별 추정량은 확률 $1$ 로 $0$ 을 반환합니다. 반면 스코어 함수 샘플 $\mathbf{1}(x>0)\,z$ 의 기댓값은 $\int_{-\theta}^\infty z\,\varphi(z)\,dz=\bigl[-\varphi(z)\bigr]_{-\theta}^\infty=\varphi(\theta)$ 가 되어 정확한 도함수를 복원합니다. 스코어 함수 추정량은 $g$ 나 샘플링 단계를 절대 미분하지 않으므로 불연속 손실은 물론 $\boldsymbol\theta$ 에서 샘플로 이어지는 미분 가능 경로가 아예 없는 베르누이·범주형 선택 같은 이산 분포에도 똑같이 잘 적용됩니다.

<!--en:083e36f9-->
### 두 추정량의 비교

<!--en:1ad6927b-->
이제 동일한 도함수에 대한 두 불편 추정량을 손에 넣었으며, $X=\theta+z$ 인 관통 예제 $\ell(\theta)=\mathbb{E}[X^2]$ 은 두 추정량의 분산을 손으로 직접 계산할 수 있을 만큼 단순합니다. 경로별 추정량에서는 단일 샘플이 $\partial_\theta(\theta+z)^2 = 2X$ 를 기여하며 그 분산은 $\textrm{Var}(2X)=4$ 입니다. 스코어 함수 추정량에서는 정규 위치족(location family)의 스코어가 $\partial_\theta\log p_\theta(X)=X-\theta=z$ 이므로 샘플 하나가 $X^2z$(베이스라인 $b$ 사용 시 $(X^2-b)z$)를 기여합니다. $X^2z$ 의 분산을 구하기 위해 모두 스타인 항등식 $\mathbb{E}[g'(Z)]=\mathbb{E}[Z\,g(Z)]$ (:numref:`subsec_mdl-integration-by-parts`)에서 나오는 표준 정규 적률 $\mathbb{E}[z^2]=1$, $\mathbb{E}[z^4]=3$, $\mathbb{E}[z^6]=15$ 를 사용합니다. 대칭성에 의해 이차 적률에서 $z$ 의 모든 홀수 거듭제곱이 사라집니다.

<!--en:e07e4c80-->
평균의 제곱 $(2\theta)^2$ 을 빼면 분산 $\theta^4+14\theta^2+15$ 가 남습니다. 분산을 최소화하는 최적 상수 베이스라인은 $b^\star=\theta^2+3$ 으로 밝혀지며 분산을 $8\theta^2+6$ 으로 낮추어 줍니다(:exref:`ex_mdl-integral-calculus-quartic-estimators`). $\theta=1.5$ 에서 세 단일 샘플 표준 편차는 경로별 추정량이 $2$, 기본 스코어 함수 추정량이 $7.18$, 최적 베이스라인을 쓴 스코어 함수 추정량이 $4.90$ 입니다. 베이스라인이 눈에 띄는 도움을 주지만 모든 $\theta$ 에 대해 $8\theta^2+6>4$ 이므로 이 손실에서는 격차를 완전히 좁히지 못합니다.

<!--en:ebeef0a1-->
단 한 번의 몬테카를로 시뮬레이션으로 세 가지 닫힌 형태 예측을 모두 검증해 봅시다. 경로별 도함수가 단순히 $2x_i$ 이므로 여기서는 자동 미분조차 필요 없습니다. 대수 계산이 맞다면 세 표본 표준 편차는 $2$, $7.18$, $4.90$ 근처에 놓여야 하고, 각 표본 평균은 실제 도함수 $3$ 으로부터 표준 오차 $\mathrm{sd}/\sqrt n$ 몇 배 이내에 들어와야 합니다.

<!--en:e2d6216f-->
전형적인 실행에서 세 평균 모두 $3$ 으로부터 표준 오차 두어 배 이내에 놓이며, 경험적 표준 편차들은 닫힌 형태 예측과 몇 퍼센트 이내로 일치합니다. 고정된 표본 예산에서 경로별 추정치는 기본 스코어 함수 추정치보다 약 $3.6$ 배 더 정확하며, 동치로 기본 스코어 함수 추정량이 같은 정밀도에 도달하려면 대략 13배 많은 샘플이 필요합니다.

<!--en:725435cb-->
그렇다고 해서 경로별 추정량의 분산이 언제나 더 낮다고 결론지으면 큰 오산입니다. 기댓값의 실제 도함수가 $\omega\cos(\omega\theta)e^{-\omega^2/2}$ 인 진동 손실 $g(x)=\sin(\omega x)$ 를 생각해 봅시다. 경로별 샘플 $\omega\cos(\omega X)$ 는 주파수 $\omega$ 에 비례해 커지며 약 $\omega/\sqrt2$ 에 가까운 표준 편차를 갖는 반면, 스코어 함수 샘플 $\sin(\omega X)\,z$ 는 $|\sin|\le1$ 덕분에 표준 편차가 기껏해야 $\sqrt{\mathbb{E}[z^2]}=1$ 이하입니다. 피적분함수가 빠르게 진동할 때마다 함숫값 자체는 유계로 머물러도 도함수는 거대해질 수 있습니다. 이미 뽑아 둔 샘플을 재사용해 $\omega=1$ 과 $\omega=3$ 에서 두 추정량을 비교해 봅시다.

<!--en:c418b70d-->
$\omega=1$ 에서조차 스코어 함수 추정량이 이미 더 작은 산포(약 $0.5$ 대 $0.7$)를 보이며, $\omega=3$ 에서는 세 배 차이(약 $0.7$ 대 $2.1$)로 압승합니다. 두 표본 평균 모두 표준 오차 몇 배 이내에서 정확한 도함수와 일치합니다.

<!--en:c9dee437-->
어느 추정량도 모든 문제에서 우위를 점하지 못합니다. 경로별 추정량은 $g$ 를 미분하므로 $g'$ 이 클 때마다 분산이 커지고, 스코어 함수 추정량은 $g$ 에 스코어를 곱하므로 $g$ 자체가 클 때마다 분산이 커집니다. 두 경우 모두 주어진 정확도에 필요한 샘플 수는 단일 샘플 표준 편차 $\sigma$ 가 결정합니다. $\sigma$ 는 샘플을 추출하는 분포에도 의존하므로 $\sigma$ 를 작게 만드는 제안 분포(proposal distribution)를 고르는 아이디어는 곧바로 중요도 샘플링(importance sampling)으로 이어지며, :numref:`sec_mdl-bayesian-computation` 에서 이를 다룹니다.

<!--en:30ac03ff-->
## 요약

<!--en:d111d520-->
모델의 매개변수가 샘플의 분포를 지배할 때는 몬테카를로 샘플링으로 추정하기 전에 기대 손실의 그레이디언트를 기댓값 형태로 다시 써야 합니다. 이를 수행하는 두 방식 모두 도함수를 적분 안으로 밀어 넣는데, 이 단계에는 적분 가능한 지배 상한이 필요하며 적분 구간의 끝점이 매개변수에 따라 움직일 때마다 라이프니츠 규칙의 경계항들이 함께 붙어야 합니다. 스코어 함수 항등식은 로그 밀도를 미분하며 임의의 손실 $g$ 와 이산 확률변수에 모두 작동하지만 샘플이 $g$ 의 크기에 비례하므로 좋은 베이스라인이 없으면 잡음이 클 수 있습니다. 경로별 항등식은 재매개변수화된 샘플을 관통해 미분하며 미분 가능한 $g$ 를 요구하지만 항상은 아니더라도 훨씬 낮은 분산을 달성하는 경우가 많습니다. 두 추정량 모두 제곱근 평균 제곱 오차 $\sigma/\sqrt n$ 을 가지므로(:numref:`subsec_mdl-monte-carlo`), 주어진 문제에서 어느 쪽이 유리한지는 단일 샘플 표준 편차 $\sigma$ 가 결정합니다.

<!--en:2294243a-->
## 연습 문제

<!--en:dff04ff2-->
1. **움직이는 지지집합.** $\theta>0$ 일 때 $X$ 가 $[0,\theta]$ 위에서 균등 분포를 따른다고 합시다. 그러면 $\ell(\theta)=\mathbb{E}[X^2]=\int_0^\theta \tfrac{x^2}{\theta}\,dx=\tfrac{\theta^2}{3}$ 이고 $\ell'(\theta)=\tfrac{2\theta}{3}$ 입니다.
    1. 라이프니츠 규칙(:eqref:`eq_mdl-leibniz`)으로 $\ell$ 을 미분하십시오. 결과의 어느 부분을 단순 순서 교환(:eqref:`eq_mdl-diff-under-integral`)이 만들어 내며 어느 부분을 놓칩니까?
    1. 지지집합 위에서 $\log p_\theta(x)=-\log\theta$ 입니다. :eqref:`eq_mdl-score-function-gradient` 의 스코어 함수 추정량 $X^2\,\partial_\theta\log p_\theta(X)$ 의 기댓값을 계산하십시오. 이어서 $g$ 가 $[0,\infty)$ 에서 연속이라 합시다. $g(X)\,\partial_\theta\log p_\theta(X)$ 의 평균이 $\mathbb{E}[g(X)]=\int_0^\theta g(x)\,p_\theta(x)\,dx$ 에 적용한 단순 순서 교환(:eqref:`eq_mdl-diff-under-integral`)과 같음을 보이십시오. $\frac{d}{d\theta}\mathbb{E}[g(X)]$ 의 추정치로서 갖는 편향을 $g(\theta)$ 와 $\theta$ 로 나타내십시오.
    1. $[0,1]$ 위 균등 확률변수 $U$ 로 $X=\theta U$ 라 적고 :eqref:`eq_mdl-pathwise-gradient` 의 경로별 추정량 기댓값을 계산하십시오. $X$ 의 지지집합이 $\theta$ 와 함께 움직이는데도 왜 경계항이 필요 없습니까?
   :exlabel:`ex_mdl-integral-calculus-moving-support`

<!--en:65cfcb7c-->
1. [code] **사차 손실에서의 추정량 분산.** ● $X\sim\mathcal N(\theta,1)$ 이라 하고 $X=\theta+z$ 로 쓰며 스코어를 $s(X)=\partial_\theta\log p_\theta(X)=z$ 라 합시다.
    1. $\frac{d}{d\theta}\mathbb{E}[X^4]=4\theta^3+12\theta$ 가 되도록 $g(X)=X^4$ 을 택하십시오. :eqref:`eq_mdl-pathwise-gradient` 에서 단일 샘플 경로별 추정량을, :eqref:`eq_mdl-score-function-gradient` 에서 단일 샘플 스코어 함수 추정량을 유도하십시오. :exref:`ex_mdl-integral-calculus-gaussian-normalizers` 의 (b) 항등식을 사용해 두 추정량 모두 평균이 $4\theta^3+12\theta$ 임을 보이십시오.
    1. 상수 베이스라인 $b$ 에 대해 $(g(X)-b)\,s(X)$ 의 분산이 $b^\star=\mathbb{E}[g(X)s(X)^2]/\mathbb{E}[s(X)^2]$ 에서 최소화됨을 보이십시오. $g(X)=X^2$ 에 대해 $b^\star=\theta^2+3$ 임을 보이고, $\mathbb{E}[z^2]=1$, $\mathbb{E}[z^4]=3$, $\mathbb{E}[z^6]=15$ 를 사용해 본문이 인용한 세 분산 $4$, $\theta^4+14\theta^2+15$, $8\theta^2+6$ 을 유도하십시오.
    1. $g(X)=X^4$ 에 대한 $b^\star$ 를 구하십시오. $\theta\in\{0,1,2\}$ 에서 샘플 $10^6$ 개로 경로별 추정량, 스코어 함수 추정량, 베이스라인을 쓴 스코어 함수 추정량의 표준 편차를 추정하십시오. 어떤 $\theta$ 에서 베이스라인의 이득이 가장 크며, 경로별 추정량과의 격차를 완전히 메우는 경우가 있습니까? $g'$ 과 $g$ 의 크기로부터 대소 순서를 설명하십시오.
    1. $\theta=1.5$ 에서 $g(x)=\mathbf{1}(x>0)$ 을 택하십시오. 본문은 거의 모든 샘플에서 경로별 추정량이 $0$ 인 반면 스코어 함수 추정량 $\mathbf{1}(x>0)\,z$ 는 올바른 평균 $\varphi(\theta)=0.1295$ 를 가짐을 보였습니다. 시뮬레이션으로 둘 다 확인하십시오.
   :exlabel:`ex_mdl-integral-calculus-quartic-estimators`

<!--en:912fec6b-->
1. [extended] **동전 던지기를 통과하는 그레이디언트.** ●● $x$ 가 이산 선택일 때는 $\theta$ 에서 샘플로 이어지는 미분 가능 경로가 없으므로 경로별 추정량이 존재하지 않습니다. Gumbel-softmax :cite:`Jang.Gu.Poole.2017,Maddison.Mnih.Teh.2017` 같은 연속 완화 기법은 미분 가능한 대리 변수를 만들어 내고, 직통 추정기(straight-through estimator) :cite:`Bengio.Leonard.Courville.2013` 는 순전파에서는 하드 샘플을 쓰고 역전파에서는 대리 변수를 씁니다. 두 방식 모두 원래 목적 함수에 대해서는 편향을 가집니다. 이 문제는 그 편향을 측정합니다. :citet:`Tucker.Mnih.Maddison.ea.2017` 에서는 장난감 문제 하나로 이를 잘 보여 줍니다. 단일 베르누이 변수 $b\in\{0,1\}$ 이 로짓 $\theta$ 에 대해 $P(b=1)=\sigma(\theta)$ 를 따르고, 목적 함수는 타깃 $t=0.45$ 에 대한 $\ell(\theta)=\mathbb{E}[(b-t)^2]$ 입니다. $U$ 를 $(0,1)$ 위의 균등 확률변수, $\zeta=\log U-\log(1-U)$ 라 하고, 온도 $\tau>0$ 에 대해 Gumbel-softmax 완화의 2클래스 특수 사례인 $z=\sigma\bigl((\theta+\zeta)/\tau\bigr)$ 라 둡시다.
    1. 닫힌 형태로 $\ell(\theta)$ 와 $\ell'(\theta)$ 를 구하십시오. 어떤 확률 $\sigma(\theta)$ 가 $\ell$ 을 최소화하며 유한한 $\theta$ 가 이를 달성합니까?
    1. 모든 $\tau$ 에 대해 $b=\mathbf{1}(z>\tfrac12)$ 이 $P(b=1)=\sigma(\theta)$ 를 만족함을 보이십시오.
    1. $\ell'(\theta)$ 에 대한 세 가지 단일 샘플 추정량을 구현하십시오. 베이스라인 $\ell(\theta)$ 를 쓴 REINFORCE(:eqref:`eq_mdl-score-function-gradient`), 완화 추정량 $\frac{d}{d\theta}(z-t)^2$, 그리고 손실에는 하드 샘플을 쓰고 도함수에는 완화 샘플을 쓰는 직통 추정량 $2(b-t)\frac{dz}{d\theta}$ 입니다. $\theta\in\{-2,0,2\}$ 및 $\tau\in\{1,0.5,0.1\}$ 에 대해 $\ell'(\theta)$ 와 비교하여 각 추정량의 평균과 표준 편차를 표로 정리하십시오. 각 추정량의 편향은 $\theta$ 와 $\tau$ 에 어떻게 의존합니까?
    1. REINFORCE 베이스라인을 과거 손실의 지수 이동 평균으로 대체하여, 각 $\tau$ 에서의 완화 추정량 및 직통 추정량 그리고 REINFORCE로 $\theta=0$ 에서 스텝 크기 $1$ 로 $5000$ 스텝 동안 $\theta$ 에 대한 확률적 경사 하강법을 실행하십시오. 각 실행을 따라 $\ell(\theta)$ 를 플롯하십시오. $U$ 에 대한 수치 구적법으로 완화 목적 함수 $R_\tau(\theta)=\mathbb{E}[(z-t)^2]$ 을 계산하고 그 최소화점을 완화 실행들이 안착하는 $\theta$ 값들과 비교하십시오. $\tau$ 를 낮추면 완화 추정량의 편향과 분산 사이에 어떤 트레이드오프가 일어납니까?
   :exlabel:`ex_mdl-integral-calculus-coin-flip`

<!--en:bc62d015-->
[토론](https://d2l.discourse.group/t/36878)

<!--en:bc41bda6-->
기댓값과 그 그레이디언트<br>**적분 기호 아래의 미분 · 라이프니츠 규칙 · 스코어 함수(REINFORCE) · 경로별 재매개변수화 · 분산 트레이드오프**

<!--en:7bf6c776-->
::: {.slide title="매개변수가 샘플링 분포를 지배할 때"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:ddd904f1-->
- **매개변수화된 샘플링의 등장:** VAE는 잠재 코드 $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}_{\boldsymbol{\theta}}, \operatorname{diag}(\boldsymbol{\sigma}_{\boldsymbol{\theta}}^2))$ 를 샘플링하고 강화 학습 정책은 행동 $a \sim \pi_{\boldsymbol{\theta}}(a \mid s)$ 를 샘플링한다.

<!--en:d5c84a15-->
- **계산 그래프 단절 장벽:** 추출된 원시 샘플 $x_i \sim p_{\boldsymbol{\theta}}$ 는 $\boldsymbol{\theta}$ 와 이어지는 계산 그래프가 없는 숫자 하나일 뿐이다.

<!--en:c2bd7d0a-->
- **관통 벤치마크:** $X \sim \mathcal{N}(\theta, 1)$ 및 $\ell(\theta) = \mathbb{E}[X^2] = \theta^2 + 1$ 에서 $\theta = 1.5$ 의 실제 기울기는 $\ell'(1.5) = 2\theta = 3$ 이다.

<!--en:9d932056-->
::: {.slide title="적분으로서의 기댓값과 몬테카를로 오차"}

<!--en:c645f0a9-->
[기초]{.kicker}

<!--en:57ff7198-->
- **적분으로서의 기댓값:** $\mathbb{E}_{X \sim p}[g(X)] = \int_{\mathcal{X}} g(x)p(x)\,dx$ 이며 $\hat{\mu}_n = \frac{1}{n}\sum_{i=1}^n g(x_i)$ 로 근사한다.

<!--en:e33e26cd-->
- **차원에 무관한 RMSE ($\sigma/\sqrt{n}$):** 제곱근 평균 제곱 오차는 차원 $d$ 와 무관하게 $\sigma/\sqrt{n}$ 으로 스케일링된다.

<!--en:b0ca989b-->
- **비교 잣대:** 모든 불편 그레이디언트 추정량의 표본 효율은 단일 샘플 표준 편차 $\sigma$ 가 좌우한다.

<!--en:7ecd8cca-->
::: {.slide title="적분 기호 아래의 미분: 순서 교환"}

<!--en:cd018cc7-->
[극한 교환]{.kicker}

<!--en:cf13888c-->
- **내부 순서 교환:** 고정된 지지집합 $\mathcal{X}$ 위에서 $\frac{d}{d\theta}\int_{\mathcal{X}} f(x, \theta)\,dx = \int_{\mathcal{X}} \frac{\partial f}{\partial\theta}(x, \theta)\,dx$ 이다.

<!--en:2a64fffd-->
- **정칙성 조건:** 유계 구간 $[a, b]$ 에서는 $\partial_\theta f$ 의 결합 연속성, 비유계 $\mathbb{R}$ 에서는 적분 가능한 지배 상한 $|\partial_\theta f(x, \theta')| \le M(x)$(가우스 꼬리는 항상 만족).

<!--en:a816b28d-->
::: {.slide title="Log-Integral-Exp와 지수족 틸팅"}

<!--en:995312ec-->
[연속 소프트맥스]{.kicker}

<!--en:30a12eb6-->
- **로그 분배 함수 도함수:** 순서 교환으로 $\log\int e^{\theta x}p(x)\,dx$ 를 미분하면 $\tilde{p}_\theta(x) \propto e^{\theta x}p(x)$ 아래의 틸팅 기댓값 $\mathbb{E}_{X \sim \tilde{p}_\theta}[X]$ 를 얻는다.

<!--en:e84b7451-->
- **표준 정규 점검:** $Z \sim \mathcal{N}(0, 1)$ 에서 $\log\mathbb{E}[e^{\theta Z}] = \tfrac{1}{2}\theta^2$ 의 도함수는 $\theta$ 로, $\tilde{p}_\theta = \mathcal{N}(\theta, 1)$ 의 평균과 일치한다.

<!--en:d1c13cdb-->
::: {.slide title="라이프니츠 규칙: 움직이는 적분 경계"}

<!--en:9f17d24d-->
[움직이는 지지집합]{.kicker}

<!--en:8e640428-->
- **내부 이동 + 쓸고 지나가는 경계:** $a(\theta)$ 와 $b(\theta)$ 가 $\theta$ 와 함께 움직이면 피적분함수 지붕이 수직으로 이동하는 양($\int_a^b \partial_\theta f\,dx$)과 양 끝점이 수평으로 쓸어 담는 양($f(b,\theta)b' - f(a,\theta)a'$)이 함께 전체 넓이를 바꾼다.

<!--en:1ebebf63-->
- **다변수 연쇄 법칙 증명 (§{sec_mdl-chain-rule-graphs}):** $H(\alpha, \beta, \theta) = \int_\alpha^\beta f(x, \theta)\,dx$ 로 둔다. FTC에 의해 $\partial_\beta H = f(\beta, \theta)$, $\partial_\alpha H = -f(\alpha, \theta)$ 이고 유계 순서 교환에 의해 $\partial_\theta H = \int_\alpha^\beta \partial_\theta f\,dx$ 이므로 $\frac{d}{d\theta}H(a(\theta), b(\theta), \theta)$ 가 세 경로 곱을 모두 더한다.

<!--en:dc8fa72c-->
::: {.slide title="경계항을 무시하면 부호가 뒤집히는 이유"}

<!--en:66bdb56c-->
[이동 지지집합 함정]{.kicker}

<!--en:d003adf3-->
- **Uniform$(0, \theta)$ 평균:** $\mathbb{E}[X] = \int_0^\theta \frac{x}{\theta}\,dx = \frac{\theta}{2}$ 의 실제 도함수는 $+\frac{1}{2}$ 이다.

<!--en:be336091-->
- **부호가 틀리는 단순 순서 교환:** 적분 안쪽만 미분하면 $\int_0^\theta -\frac{x}{\theta^2}\,dx = -\frac{1}{2}$ 이 나온다.

<!--en:31bec4da-->
- **라이프니츠 경계항:** 오른쪽 벽이 쓸어 담는 항 $f(\theta, \theta)b'(\theta) = 1 \cdot 1 = +1$ 을 더해야 $-\frac{1}{2} + 1 = +\frac{1}{2}$ 이 복원된다.

<!--en:fd48abe7-->
::: {.slide title="밀도 도함수 자체에서 직접 샘플링할 수 없는 이유"}

<!--en:c0dd27ee-->
[몬테카를로 장벽]{.kicker}

<!--en:ba7c2eb4-->
- **$\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}(x)$ 는 밀도가 아니다:** $\int g(x)\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}(x)\,dx$ 에서 $\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}$ 는 음수 값도 취하며 적분 합이 $\mathbf{0}$ 이다.

<!--en:053f5925-->
- **기댓값으로 되돌아가는 두 가지 탈출구:**
  1. *스코어 함수:* $p_{\boldsymbol{\theta}}(x)$ 를 곱하고 나누기 ($\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}$).
  2. *경로별 기법:* $\mathbf{z} \sim q(\mathbf{z})$ 에 대한 $X = T_{\boldsymbol{\theta}}(\mathbf{z})$ 로 변수 변환.

<!--en:7e2b12f1-->
::: {.slide title="로그 도함수 트릭과 스코어 함수"}

<!--en:72fb7940-->
[스코어 함수 항등식]{.kicker}

<!--en:7a4b0e9f-->
- **REINFORCE 항등식:** $\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}} = p_{\boldsymbol{\theta}}\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}$ 를 쓰면 $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)]$ 를 얻는다.

<!--en:9189fde2-->
- **평균이 0인 스코어:** 고정 지지집합 위에서 $\mathbb{E}[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)] = \mathbf{0}$ 이다($\mathcal{N}(\theta, 1)$ 에서는 $s_\theta(X) = X - \theta = Z$).

<!--en:45f7cbbd-->
- **일반성:** $g(x)$ 를 절대 미분하지 않으므로 이산 행동과 블랙박스 보상에서도 작동한다.

<!--en:b6c73342-->
::: {.slide title="제어 변량 베이스라인을 통한 분산 감소"}

<!--en:f3d2f84c-->
[베이스라인 차감]{.kicker}

<!--en:18cf286f-->
- **불편 베이스라인 차감:** $\mathbb{E}[s_\theta(X)] = 0$ 이므로 임의의 상수 $b$ 에 대해 $g(X)$ 를 $g(X) - b$ 로 바꾸어도 기댓값은 변하지 않는다.

<!--en:25e62144-->
- **최적 상수 베이스라인:** $b^\star = \frac{\mathbb{E}[g(X)s_\theta(X)^2]}{\mathbb{E}[s_\theta(X)^2]}$($g(X) = X^2$ 에서는 $= \theta^2 + 3$)가 분산을 $O(\theta^4)$ 에서 $8\theta^2 + 6 = O(\theta^2)$ 으로 줄인다.

<!--en:137c921f-->
::: {.slide title="경로별(재매개변수화) 추정량"}

<!--en:73f03067-->
[샘플을 관통하는 미분]{.kicker}

<!--en:a38b4a2f-->
- **재매개변수화 ($X = T_{\boldsymbol{\theta}}(\mathbf{z})$, $\mathbf{z} \sim q$):** 매개변수 없는 잡음 $\mathbf{z}$ 로 변수 변환하면 $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{\mathbf{z} \sim q}[\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))]$ 를 얻는다.

<!--en:cb4c414d-->
- **$g$ 를 통과하는 직접 연쇄 법칙:** $\mathbf{x} = \boldsymbol{\mu} + \boldsymbol{\sigma}\odot\mathbf{z}$ 에 대해 역전파가 $g(\boldsymbol{\mu} + \boldsymbol{\sigma}\odot\mathbf{z})$ 를 낮은 분산으로 직접 미분한다.

<!--en:43e28602-->
::: {.slide title="경로별 기법이 실패할 때: 계단 손실과 이산 선택"}

<!--en:ff8d5f64-->
[미분 가능성 경계]{.kicker}

<!--en:acea94ab-->
- **$\theta = 1.5$ 에서의 계단 손실 $g(x) = \mathbf{1}(x > 0)$:** $\Phi(\theta)$ 의 실제 도함수는 $\varphi(1.5) \approx 0.1295$ 이다.

<!--en:be87e9a8-->
- **거의 확실하게 $0$ 을 반환하는 경로별 추정량:** 계단 함수 $\theta \mapsto \mathbf{1}(\theta + z > 0)$ 은 확률 0인 도약점 $z = -\theta$ 외의 모든 곳에서 평평하다.

<!--en:9012c708-->
- **스코어 함수의 성공:** $\mathbb{E}[\mathbf{1}(\theta + Z > 0)Z] = \varphi(\theta) \approx 0.1295$.

<!--en:e220ec5d-->
::: {.slide title="E[X²] 위에서의 해석적 분산 비교"}

<!--en:e8a496ed-->
[정확한 적률 계산]{.kicker}

<!--en:4f532f01-->
- **$\theta = 1.5$ 에서 $\ell(\theta) = \mathbb{E}[X^2]$ 의 정확한 분산:**
  - *경로별 ($2X$):* $\operatorname{Var} = 4 \implies \sigma = 2.000$.
  - *스코어 + 베이스라인 ($b^\star = \theta^2+3$):* $\operatorname{Var} = 8\theta^2+6 \implies \sigma = 4.899$.
  - *기본 REINFORCE ($X^2 Z$):* $\operatorname{Var} = \theta^4+14\theta^2+15 \implies \sigma = 7.181$ ($12.9\times$ 더 큰 분산).

<!--en:86fef3fb-->
::: {.slide title="몬테카를로 검증: 경로별 추정량 대 REINFORCE"}

<!--en:a55ebaca-->
[실증 벤치마크]{.kicker}

<!--en:026d42ef-->
$\theta = 1.5$ 에서 $n = 200{,}000$ 개 샘플을 추출하면 세 추정량 모두 $\ell'(1.5) = 3.0000$ 에 대한 불편 추정량임이 확인되고 정확한 이론적 표준 편차 $2.000$, $7.181$, $4.899$ 가 재현된다.

<!--en:038e4738-->
::: {.slide title="스코어 함수가 경로별 기법을 이길 때: 빠르게 진동하는 손실"}

<!--en:a0923fa5-->
[고주파 영역]{.kicker}

<!--en:bdacecc5-->
경로별 추정량이 항상 스코어 함수 추정량보다 낮은 분산을 가질까? **그렇지 않다.** $\frac{d}{d\theta}\mathbb{E}[\sin(\omega X)] = \omega\cos(\omega\theta)e^{-\omega^2/2}$ 인 진동 손실 $g(x) = \sin(\omega x)$ 를 살펴보자.

<!--en:164bbae1-->
- **$|g'|^2 = O(\omega^2)$ 에 비례하는 경로별 분산:** 경로별 단일 샘플은 $\omega\cos(\omega X)$ 이므로 표준 편차가 주파수에 선형 비례해 $\approx \omega/\sqrt{2}$ 로 자란다.

<!--en:6e3c9384-->
- **$|g|^2 \le 1$ 로 유계인 스코어 함수 분산:** 스코어 단일 샘플은 $\sin(\omega X)\,Z$ 이며, $|\sin(\omega X)| \le 1$ 이므로 $\omega$ 가 아무리 커져도 이차 적률이 최대 $\mathbb{E}[Z^2] = 1$ 이하이다.

<!--en:2376a307-->
::: {.slide title="선택 가이드: 그레이디언트 추정량 고르기"}

<!--en:5d233c39-->
[설계 트레이드오프]{.kicker}

<!--en:0498280d-->
| 성질 / 요건 | 스코어 함수 (REINFORCE) | 경로별 (재매개변수화) | 연속 완화 / 직통 추정기 (예: Gumbel-Softmax) |

<!--en:e17bf90c-->
| **핵심 공식** | $g(X)\,\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)$ | $\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))$ $= \mathbf{J}_{T}^\top \nabla_x g$ | 매끄러운 대리 변수 $z_\tau = \sigma((\theta+\zeta)/\tau)$ 미분 |

<!--en:f363d4a4-->
| **미분 가능한 $g$ 필요?** | **아니오** (계단 함수·블랙박스 보상 가능) | **예** ($g$ 가 미분 가능/립시츠여야 함) | **예** (대리 손실이 미분 가능해야 함) |

<!--en:7d373e79-->
| **이산 $X$ 처리?** | **예** (베르누이, 범주형 행동) | **아니오** (연속 경로 $T_{\boldsymbol{\theta}}(\mathbf{z})$ 없음) | **예** (온도 $\tau$ 에서 이산 선택 근사) |

<!--en:3c989dd4-->
| **편향** | **불편** (고정 지지집합 위) | **불편** (매끄러운 $g$ 위) | **편향 있음** ($\tau \to 0$ 이면 편향은 줄고 분산은 폭발) |

<!--en:30aea8c3-->
| **단일 샘플 분산** | $\|g(X)\|^2$ 에 비례 (베이스라인 $b$ 필요) | $\|\nabla_x g(X)\|^2$ 에 비례 (매끄러운 $g$ 에서 낮음) | 온도 $\tau$ 로 조절 (편향–분산 트레이드오프) |

<!--en:62658bfe-->
::: {.slide title="개념 점검: 기댓값 미분하기"}

<!--en:b6d9a92f-->
[복습 및 연습]{.kicker}

<!--en:02d1b095-->
라이프니츠 규칙, 스코어 함수, 경로별 추정량에 관한 다음 세 문제를 풀어 보라.

<!--en:14ca7ad6-->
1. **이동 지지집합 편향:** $[0, \theta]$ 위에서 밀도가 $p_\theta(x) = 1/\theta$ 인 $X \sim \mathrm{Uniform}(0, \theta)$ 의 스코어는 $\partial_\theta \log(1/\theta) = -1/\theta$ 이다. $\ell(\theta) = \mathbb{E}[X^2] = \theta^2/3$ 에 대해 스코어 함수 추정량 $X^2 \partial_\theta \log p_\theta(X)$ 의 기댓값은 무엇이며 왜 $\ell'(\theta) = 2\theta/3$ 를 빗나가는가?

<!--en:fae67e1c-->
2. **Uniform$(0, \theta)$ 재매개변수화:** 경계항 없이 경로별 추정량이 정확한 불편 도함수 $\ell'(\theta) = 2\theta/3$ 를 내도록 $U \sim \mathrm{Uniform}(0, 1)$ 을 이용해 $X \sim \mathrm{Uniform}(0, \theta)$ 를 어떻게 재매개변수화할 수 있는가?

<!--en:5999e77b-->
3. **고차원에서의 분산 비교:** $\mathbf{X} \sim \mathcal{N}(\boldsymbol{\theta}, \mathbf{I}_d)$ 에 대해 $g(\mathbf{x}) = \|\mathbf{x}\|_2^2$ 일 때 (REINFORCE에 들어가는) $g(\mathbf{X})$ 와 (경로별 추정량에 들어가는) $\nabla_{\mathbf{x}} g(\mathbf{X}) = 2\mathbf{X}$ 의 크기는 차원 $d$ 에 따라 어떻게 스케일링되는가?

<!--en:b908ffa6-->
::: {.slide title="개념 점검: 기댓값 미분하기 (계속)"}

<!--en:b6d9a92f-2-->
[복습 및 연습]{.kicker}

<!--en:557b98b6-->
**정답:**

<!--en:9f92ab87-->
1. $\mathbb{E}[X^2(-1/\theta)] = -\frac{1}{\theta}\frac{\theta^2}{3} = -\frac{\theta}{3}$ 이며, 이는 단순 내부 순서 교환 $\int_0^\theta x^2 \partial_\theta(1/\theta)\,dx$ 와 같고 라이프니츠 위끝 경계항 $f(\theta, \theta)b'(\theta) = \theta^2(1/\theta)(1) = +\theta$ 를 놓친 값이다($-\frac{\theta}{3} + \theta = +\frac{2\theta}{3}$).

<!--en:06a74c08-->
2. 고정 지지집합 $U \in [0, 1]$ 위에서 $X = T_\theta(U) = \theta U$ 로 쓴다. 경로별 추정량은 $\partial_\theta(\theta U)^2 = 2\theta U^2$ 이며 기댓값은 $2\theta\mathbb{E}[U^2] = 2\theta(\tfrac{1}{3}) = \frac{2\theta}{3}$ 이다.

<!--en:0bc27b7f-->
3. 스칼라 손실 $g(\mathbf{X}) = \sum_{j=1}^d X_j^2 = O(d)$ 가 스코어 벡터의 $d$ 개 좌표 전체에 곱해져 REINFORCE 분산은 $O(d^2)$(베이스라인 사용 시 $O(d)$)으로 자라는 반면, 좌표 $k$ 의 경로별 도함수는 단순한 $2X_k$ 이어서 $d$ 와 무관한 $O(1)$ 분산을 유지한다.

<!--en:f477f248-->
::: {.slide title="요약: 기댓값 그레이디언트 핵심 도구"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:b61503d9-->
| 규칙 / 추정량 | 수학적 항등식 | 성립 조건 및 분산 거동 |

<!--en:ed8ed366-->
| **내부 순서 교환** | $\frac{d}{d\theta}\int f(x,\theta)\,dx = \int \frac{\partial f}{\partial \theta}(x,\theta)\,dx$ | 고정 적분 구간; 연속 $\partial_\theta f$ + 적분 가능 지배 상한 |

<!--en:03bb6f7f-->
| **라이프니츠 경계 규칙** | $\frac{d}{d\theta}\int_{a(\theta)}^{b(\theta)} f\,dx = \int_a^b \partial_\theta f\,dx + f(b,\theta)b' - f(a,\theta)a'$ | 적분 끝점 / 지지집합이 $\theta$ 에 따라 움직일 때마다 필수 |

<!--en:165e5227-->
| **Log-Integral-Exp** | $\frac{d}{d\theta}\log\int e^{\theta x}p(x)\,dx = \mathbb{E}_{\tilde{p}_\theta}[X]$ ($\tilde{p}_\theta \propto e^{\theta x}p$) | $\nabla\operatorname{LSE}(\mathbf{z}) = \operatorname{softmax}(\mathbf{z})$ 의 연속 대응물 |

<!--en:e8962950-->
| **스코어 함수 (REINFORCE)** | $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{p_{\boldsymbol{\theta}}}\bigl[(g(X)-b)\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)\bigr]$ | 불연속 $g$ 및 이산 $X$ 적용 가능; 분산이 $\|g-b\|^2$ 에 비례 |

<!--en:0fd2db34-->
| **최적 베이스라인 $b^\star$** | $b^\star = \mathbb{E}[g(X)s_\theta(X)^2] / \mathbb{E}[s_\theta(X)^2]$ | 고정 지지집합 위에서 $\mathbb{E}[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)] = \mathbf{0}$ 이므로 불편성 유지 |

<!--en:763f7804-->
| **경로별 (재매개변수화)** | $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{\mathbf{z}\sim q}\bigl[\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))\bigr]$ | 매끄러운 $g$ 및 연속 $X = T_{\boldsymbol{\theta}}(\mathbf{z})$ 필요; 분산이 $\|\nabla g\|^2$ 에 비례 |
