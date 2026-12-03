<!--en:0962c676-->
# 적분을 통한 샘플링

<!--en:86042f8f-->
가우스 경로를 따라 훈련된 신경망은 모든 잡음 수준 $t \in [0, 1]$ 에서 주변 속도 $\mathbf{u}_t(\mathbf{x})$(또는 동등하게 스코어 $\nabla \log p_t(\mathbf{x})$)를 예측합니다. 이 결정론적 벡터장을 $t = 1$ 의 $\mathbf{x}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 로부터 $t = 0$ 까지 역방향으로 적분하면 왜 고정 수준 랑주뱅 연쇄가 놓쳤던 정확한 모드 가중치 $0.5, 0.3, 0.2$ 를 가진 $p_0$ 분포의 표본이 생성될까요?

<!--en:a7f344f8-->
그 보장은 확률 수송의 *연속 방정식*(continuity equation)에서 나옵니다. 각 조건부 가우스 구름 $p_t(\mathbf{x} \mid \mathbf{x}_0)$ 가 자신의 조건부 속도 아래에서 질량 보존을 만족하므로, 이를 $p(\mathbf{x}_0)$ 에 대해 평균하면 주변 밀도 $p_t$ 가 사후 평균 속도 $\mathbf{u}_t(\mathbf{x})$ 에 의해 수송됨이 밝혀집니다. :citet:`song2021score` 의 연구에서는 이 *확률 흐름 상미분방정식*(probability-flow ODE)을 통한 결정론적 샘플링을 정식화한 반면, :citet:`ho2020denoising` 의 연구에서는 확률적 역방향 마르코프 연쇄를 통해 샘플링했습니다. 잠시 뒤에 보이겠지만 DDPM의 각 *조상 스텝*(ancestral step)은 1차 근사에서 확률 흐름 ODE의 오일러 스텝 하나와 현재 잡음 수준에서의 랑주뱅 스텝 하나의 합으로 분해됩니다. 이 절에서는 두 샘플러를 모두 유도하고, 경로 무관 좌표 $(\bar{\mathbf{x}}, \bar\sigma)$ 로 ODE를 표현한 뒤, 3-모드 혼합 분포 위에서 훈련된 신경망들을 정확한 오라클과 대조합니다.

<!--en:ee3537de-->
각 절은 독립적인 주피터 노트북으로 실행되므로 아래 셀은 :numref:`sec_diffusion-gaussian-paths` 에서 필요한 구성 요소들, 즉 3-모드 혼합 분포와 두 가지 경로인 분산 보존(VP) 경로 및 선형 경로를 다시 구성합니다. 또한 임의의 위치와 잡음 수준에서 혼합 분포의 정확한 사후 평균 쌍 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ 을 반환하는 함수를 앞 절과 같이 `oracle`이라는 이름으로 정의합니다. 이어서 이 절의 두 샘플러를 위해 두 신경망을 새로 훈련합니다. 확률 흐름용으로는 선형 경로 위의 속도 모델을, DDPM 연쇄용으로는 VP 경로 위의 잡음 모델을 훈련합니다. 훈련 레시피는 앞 절과 같되 스텝 수만 절반으로 줄이며, 20,000스텝이면 충분합니다. 이를 확인하기 위해 마지막 1,000스텝의 평균 훈련 손실을 출력하여 앞 절의 하한선(속도는 약 $4.9$, 잡음은 약 $0.54$)과 비교합니다. 두 신경망을 합쳐 단일 GPU에서 약 1분이면 훈련이 끝납니다.

<!--en:3322648f-->
두 손실 모두 하한선에 도달했으므로 회귀 자체에서 두 신경망이 더 배울 여지는 거의 없습니다. 정작 중요한 생성 표본에서 이들이 오라클에 얼마나 근접하는지는 이 절의 마지막 부분에서 살펴봅니다.

<!--en:f4c9350a-->
## 확률 질량의 수송

<!--en:c111e835-->
먼저 속도장이 밀도에 어떤 작용을 하는지부터 살펴봅시다. $p_t$ 를 따라 분포한 점구름을 잡고 각 점이 짧은 시간 동안 현재 위치의 속도 $\mathbf{u}_t(\mathbf{x})$ 로 움직이게 합니다. 어떤 점도 새로 생겨나거나 사라지지 않으므로 위치 $\mathbf{x}$ 의 밀도는 오직 흘러 들어온 질량에서 흘러 나간 질량을 뺀 만큼만 변할 수 있습니다. 작은 창(윈도)을 단위 시간당 통과하는 질량은 밀도와 속도의 곱인 $p_t \mathbf{u}_t$ 입니다. 이 흐름이 $\mathbf{x}$ 주위의 작은 상자 밖으로 단위 부피당 순유출시키는 양은 발산 $\nabla \cdot (p_t \mathbf{u}_t) = \sum_i \partial (p_t u_{t,i}) / \partial x_i$ 이며, 그 지점의 밀도는 정확히 그 비율만큼 감소합니다. 이것이 유체역학의 *연속 방정식*입니다:

<!--en:43d1a915-->
밀도와 벡터장이 이 방정식을 만족하면, 벡터장을 따라 이동하는 점들은 순방향이든 역방향이든 모든 시각에서 경로의 밀도를 그대로 유지합니다. 그렇다면 :numref:`sec_diffusion-gaussian-paths` 의 주변 속도는 $p_t$ 와 함께 이 연속 방정식을 만족할까요?

<!--en:6d8a6d00-->
먼저 깨끗한 점 $\mathbf{x}_0$ 하나만 떼어 놓고 생각해 봅시다. 잡음이 섞인 복사본들은 가우스 구름 $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$ 을 이루며, 구름 속 각 점은 자신을 위치 $\mathbf{x}$ 에 놓은 잡음 $\boldsymbol\epsilon = (\mathbf{x} - \alpha_t \mathbf{x}_0)/\sigma_t$ 에 대해 조건부 속도 $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$ 으로 움직입니다. 이 조건부 벡터장을 $\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)$ 라 부르면 이는 이 단일 구름을 정확히 이동시킵니다. 자신의 잡음 $\boldsymbol\epsilon$ 을 유지하는 점은 모든 시각에 구름의 표본인 $\alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ 에 위치하므로 이 구름과 조건부 벡터장은 연속 방정식을 만족합니다. 주변 밀도 $p_t$ 는 데이터에 대해 이 구름들을 평균 낸 것이고 연속 방정식은 밀도에 대해 선형이므로, 구름들의 방정식을 평균하면 우변에 평균 질량 유속을 갖는 $p_t$ 의 방정식이 얻어집니다. 베이즈 정리에 의해 $p(\mathbf{x}_0)\, p_t(\mathbf{x} \mid \mathbf{x}_0) = p_t(\mathbf{x})\, p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$ 이므로 이 평균 유속은 다음과 같습니다.

<!--en:bc73525b-->
가운데 식의 사후 평균이 바로 주변 속도의 정의입니다. 따라서 모든 구름이 합쳐서 $\mathbf{x}$ 를 가로질러 실어 나르는 질량은 그 지점의 밀도와 주변 속도의 곱이 되며, $p_t$ 와 $\mathbf{u}_t$ 는 연속 방정식을 만족합니다. 이어지는 절들의 모든 샘플러가 바로 이 결과 위에 서 있습니다. :numref:`sec_mdl-flow-matching-transport` 에서 필요한 정칙성 조건과 함께 엄밀한 증명을 제시합니다.

<!--en:3115aed0-->
독자에 따라서는 평균된 속도가 평균된 궤적을 만들지는 않는다고 반론을 제기할 수 있으며, 그 지적은 전적으로 옳습니다. 조건부 경로들(선형 경로에서는 직선들)은 모든 시각에 모든 점을 지나며 공간 곳곳에서 서로 교차하는 반면, 단일 벡터장의 두 궤적은 주어진 시각에 한 점이 오직 하나의 속도만 가지므로 같은 시각에 결코 만날 수 없습니다. $\mathbf{u}_t$ 를 따라가는 표본은 어떤 단일 조건부 경로도 따르지 않습니다. :numref:`fig_diffusion-crossing-paths` 에서는 1차원 2-성분 가우스 혼합 분포에 대해 두 종류의 곡선을 나란히 그립니다. 주황색으로 표시된 잡음은 조건부 경로를 따라가면 오른쪽 모드의 깨끗한 점에 속하지만, 주변 속도장 궤적을 따라가면 왼쪽 모드에 도착합니다. 앞선 논증은 개별 궤적에 대해서는 아무 말도 하지 않으며 오직 벡터장이 매 시각 *밀도*를 재현한다는 것만 보장하는데, 샘플러에게는 밀도만 맞으면 충분합니다.

<!--en:90fccf45-->
![1차원 2-성분 가우스 혼합 분포에 대한 선형 경로 위의 조건부 경로와 주변 속도장 궤적. 시간은 $t = 0$ 의 데이터(아래)에서 $t = 1$ 의 잡음(위)으로 흐르며 음영은 밀도 $p_t$ 를 나타냅니다. (a) 아홉 개의 깨끗한 점 $\mathbf{x}_0$(십자)와 잡음 $\boldsymbol\epsilon$(점) 쌍이 이루는 조건부 경로들은 직선이며 서로 교차합니다. (b) 동일한 아홉 개의 잡음에서 출발한 주변 벡터장 $\mathbf{u}_t$ 의 궤적들은 결코 만나지 않습니다. 주황색 잡음은 조건부 경로를 따라가면 오른쪽 모드에, 주변 궤적을 따라가면 왼쪽 모드에 도착합니다.](../img/mdl-diffusion-crossing-paths.svg)

<!--en:d2dd39ce-->
이로써 도입부의 질문에 답이 나왔습니다. 정확히 풀기만 하면 확률 흐름은 매 순간 질량을 보존하므로 모드 가중치를 틀릴 수 없습니다. 잡음 질량의 절반은 반드시 가중치가 1/2인 모드에 도착해야 합니다. 랑주뱅 연쇄는 데이터 분포에 일단 도달했다면 이를 유지했겠지만 골짜기를 건너 그곳까지 데려다줄 수송력이 없었고, 어닐링 사다리는 잡음이 골짜기를 메운 거친 수준에서 골짜기를 건넜지만 몇 개의 수준과 스텝이 필요한지 어림잡아야 했습니다. 반면 확률 흐름은 정확히 알려진 표준 정규 분포에서 출발해 보장된 수송 법칙으로 질량을 데이터 분포까지 옮겨 놓습니다. 여전히 두 가지 오차 요인이 남아 있습니다. 수치 스텝이 미분방정식의 해를 근사할 뿐이라는 점과 신경망이 벡터장을 근사할 뿐이라는 점입니다. 이 절의 나머지 부분에서는 이 두 오차를 모두 측정합니다.

<!--en:86fa4127-->
요컨대 샘플러는 $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 에서 $\mathbf{x}$ 를 추출하고 다음 상미분방정식(ODE)을 풉니다.

<!--en:62728969-->
모든 시각에서 그 해는 $p_t$ 로부터의 표본이며 $t = 0$ 에서는 데이터로부터의 표본이 됩니다. :citet:`song2021score` 의 연구에서는 이를 *확률 흐름 상미분방정식*(probability-flow ODE)이라 불렀습니다 (:numref:`sec_mdl-probability-flow-ode`). 출발 이후에는 무작위성이 전혀 개입하지 않으며 표본의 모든 무작위성은 오직 출발점에 담겨 있습니다.

<!--en:8090c07d-->
## 확률 흐름 ODE 위의 오일러 방법

<!--en:5d08d962-->
상미분방정식은 수많은 작은 직선 스텝으로 수치 해를 구합니다. *오일러 방법*(Euler's method, :numref:`sec_mdl-euler-runge-kutta`)은 $1$ 에서 $0$ 까지의 시간을 $K$ 개의 등간격 스텝으로 나누고 $t = 1, 1 - 1/K, \ldots, 1/K$ 에서 매번 속도 반대 방향으로 $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/K$ 만큼 점을 옮깁니다. 확률 흐름에는 몇 번의 스텝이 필요할까요? 일반적인 데이터에서는 바로 추론하기 어려우므로 :citet:`Nakkiran.Bradley.Zhou.ea.2025` 의 전개를 따라 답이 자명한 데이터에서 시작해 점차 확장해 보겠습니다.

<!--en:95c35aa1-->
### 단일 점에서 데이터 평균까지

<!--en:4e3536d0-->
데이터가 단일 점 $\mathbf{x}_0$ 하나로 이루어져 있다고 합시다. 선형 경로($\alpha_t = 1 - t$, $\sigma_t = t$)에서 시각 $t$ 의 점 $\mathbf{x}$ 는 잡음 $\boldsymbol\epsilon = (\mathbf{x} - (1 - t)\mathbf{x}_0)/t$ 를 담고 있으며 속도 $\boldsymbol\epsilon - \mathbf{x}_0 = (\mathbf{x} - \mathbf{x}_0)/t$ 로 움직입니다. 모든 궤적은 일정한 속력으로 $\mathbf{x}_0$ 로 곧장 들어가는 직선이며, 길이 1인 단 한 번의 오일러 스텝 $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_1(\mathbf{x}) = \mathbf{x}_0$ 은 정확합니다. 데이터 점이 두 개이면 벡터장은 이러한 두 직선 벡터장의 사후 확률 가중 평균이 되고, 사후 분포가 한 점에서 다른 점으로 넘어가는 경계에서 궤적이 휘어집니다 (:numref:`subsec_mdl-fm-two-point`).

<!--en:9efebc2a-->
임의의 분포는 점 질량들의 혼합이며 사후 분포가 어느 점인지 확신하지 못하는 곳마다 궤적이 휘어집니다. $t = 1$ 에서는 사후 분포가 완전히 미결정 상태입니다. 순수 잡음 점은 자신이 어느 깨끗한 점에서 왔는지 아무 정보도 주지 못하므로 사후 분포는 곧 사전 분포가 되며 다음이 성립합니다.

<!--en:bfa66923-->
따라서 길이 1인 오일러 스텝 한 번은 모든 출발점을 데이터의 전역 평균으로 보냅니다. 이 혼합 분포에서는 코드를 실행해 보기도 전에 그 위치를 예측할 수 있습니다. $0.5\,(-2.5, -1.5) + 0.3\,(2.5, -1.5) + 0.2\,(0, 2.5) = (-0.5, -0.7)$ 로, 모드들 한가운데의 빈 공간이자 가장 가까운 모드에서도 4 표준 편차 이상 떨어진 지점입니다. 스텝 수를 늘리면 어떻게 달라지는지 확인하기 위해 원점과 원점에서 거리 $1.5$ 떨어진 네 점 등 다섯 개의 고정된 출발점에서 선형 경로 위의 정확한 혼합 속도장 `mix.velocity`에 대해 1, 10, 100스텝으로 오일러 방법을 실행해 보겠습니다.

<!--en:29bfa2e1-->
1스텝 열은 예측 그대로 다섯 출발점 모두 데이터가 전혀 없는 $(-0.50, -0.70)$ 에 안착합니다. 10스텝만 되어도 모든 출발점이 모드 안으로 들어가 100스텝 종착점으로부터 약 $0.2$ 이내에 놓이되, 항상 데이터 평균에 약간 더 가까운 안쪽에 위치합니다(거친 스텝에 1스텝 오차의 흔적이 조금 남아 있기 때문입니다). 이제 각 출발점이 *어느* 모드에 도달하는지 살펴봅시다. 원점과 그 아래쪽·왼쪽 출발점은 모두 가장 무거운 모드로 들어가고, 오른쪽 출발점은 오른쪽 모드로, 위쪽 출발점은 위쪽 모드로 들어갑니다. 이것이 질량 보존의 작동 방식입니다. 표준 정규 분포 질량의 절반이 가중치 1/2인 모드에 도착해야 하므로 그 모드가 가우스 중심을 포함한 가장 넓은 출발 영역을 차지합니다. 종착점들이 모드 중심 한복판에 몰리지도 않습니다. 원점은 모드 중심에서 약 1 표준 편차 떨어진 $(-1.98, -1.30)$ 에 도착합니다. 확률 흐름은 잡음에서 데이터로 가는 결정론적 사상이며 각 출발점마다 고유한 표본이 대응됩니다.

<!--en:b4103b81-->
### 모든 경로를 통합하는 좌표계

<!--en:8f2bb8b1-->
$t$ 에 대한 오일러 스텝은 경로 선택에 좌우됩니다. VP 경로에서는 $t = 0.5$ 에서도 잡음 수준이 여전히 $\sigma_t = 0.96$ 이다가 $t = 0.1$ 에 이르면 $0.32$ 로 급락합니다 (:numref:`sec_diffusion-gaussian-paths`). 전반부 절반의 시간 동안에는 잡음이 거의 제거되지 않다가 그다음 2/5의 시간 동안 잡음의 2/3가 한꺼번에 빠지는 셈입니다. $t$ 에 대한 오일러 스텝은 구간 시작점의 변화율로 직진하므로 이처럼 휘어진 곡선 위에서 긴 스텝을 밟으면 크게 빗나갑니다 (:exref:`ex_integration-coordinates` 참조). 그래서 이 책 라이브러리의 샘플러는 모든 가우스 경로가 똑같아 보이는 좌표계에서 스텝을 밟습니다. 경로를 $\alpha_t$ 로 나누어 봅시다:

<!--en:d911a327-->
이 좌표계에서는 데이터가 원래 스케일을 그대로 유지하고 오직 잡음만 데이터의 $\bar\sigma = 0$ 에서 순수 잡음의 $\bar\sigma = \infty$ 까지 자라납니다. 모든 경로가 어닐링 사다리가 걸어 내려왔던 :numref:`sec_diffusion-gaussian-paths` 의 분산 폭발(VE) 경로가 되며, $\bar\sigma$ 가 곧 그 잡음 수준입니다. :citet:`Karras.Aittala.Aila.ea.2022` 의 연구에서는 모든 경로를 이 방식으로 샘플링합니다. 여기서 위줄 표시(bar)는 DDPM의 $\bar\alpha_t = \alpha_t^2$ 에서처럼 제곱이 아니라 $\alpha_t$ 로 나눈 비율을 뜻합니다 (:numref:`tab_diffusion-notation`). 단일 조건부 경로를 따라 $\bar{\mathbf{x}}$ 는 기울기 $\boldsymbol\epsilon$ 인 $\bar\sigma$ 에 대한 직선으로 움직이며, 주변 벡터장은 이 기울기들의 사후 평균인 잡음 예측치가 됩니다:

<!--en:c97c14fa-->
첫 식에 사후 평균을 취하면 $\bar{\mathbf{x}}_t = \hat{\mathbf{x}}_0 + \bar\sigma_t \hat{\boldsymbol\epsilon}$ 이므로 $\bar\sigma_t$ 에서 $\bar\sigma_s$ 로 내려가는 오일러 스텝은 $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon} = \hat{\mathbf{x}}_0 + \bar\sigma_s \hat{\boldsymbol\epsilon}$ 이 되며, 양변에 $\alpha_s$ 를 곱하면 다음을 얻습니다.

<!--en:15fd5d90-->
즉 한 스텝은 깨끗한 점과 잡음을 예측한 뒤 이를 다음 잡음 수준에 그대로 배치합니다. :numref:`sec_diffusion-samplers` 에서는 이 업데이트를 DDIM이라는 이름으로 다시 만납니다. 선형 경로에서는 $\mathbf{x}_t = (1 - t)\hat{\mathbf{x}}_0 + t\hat{\boldsymbol\epsilon}$ 을 $\mathbf{x}_t - (t - s)(\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0)$ 에 대입해 확인할 수 있듯 $t$ 에 대한 오일러 스텝과 정확히 일치합니다. 다른 경로들에서는 서로 다른 수치 해법이 되며, 단일 점으로 이루어진 데이터에 대해 위 VP 스트라이드의 $t$-오일러 스텝이 크게 빗나가는 것과 달리 이 업데이트는 스텝 길이와 무관하게 정확합니다 (:exref:`ex_integration-coordinates` 참조).

<!--en:df5a835b-->
`ode_sample`은 `sigma_bars`가 경로의 $t$-격자로부터 계산한 $\bar\sigma$ 수준 목록을 따라 이 스텝들을 진행합니다. 순수 잡음에서는 $\bar\sigma$ 가 무한대이고 $\bar{\mathbf{x}}$ 가 정의되지 않지만, 업데이트 식에는 예측기가 잡음 자체로부터 계산해 내는 $\hat{\mathbf{x}}_0$ 와 $\hat{\boldsymbol\epsilon}$ 만 필요하므로 첫 스텝도 $\mathbf{x}$ 에서 문제없이 출발합니다.

<!--en:e100c2ed-->
샘플러는 임의의 $(\alpha, \sigma)$ 에서 $\hat{\mathbf{x}}_0$ 와 $\hat{\boldsymbol\epsilon}$ 을 필요로 하며, `make_pred`는 어떤 타깃으로 훈련된 신경망이든 이러한 예측기로 변환해 줍니다. 이 절에서는 각 신경망이 자신이 훈련된 경로 위에서 실행되므로 `make_pred`는 예측치를 쌍으로 변환하기만 합니다. 뒤쪽 절들에서는 한 경로에서 훈련된 신경망을 다른 경로의 격자 위에서 실행하기도 하는데, 그때 `make_pred`는 먼저 이분 탐색(`time_at`)으로 신경망 고유 경로에서 동일한 log-SNR을 갖는 시각을 찾고 점을 해당 경로 스케일로 변환합니다. 잡음 모델에는 한 가지 사각지대가 있습니다. 순수 잡음 $\alpha = 0$ 에서 깨끗한 점 $\hat{\mathbf{x}}_0 = (\mathbf{x} - \sigma\hat{\boldsymbol\epsilon})/\alpha$ 가 정의되지 않으므로 잡음 모델로는 선형 경로 위에서 샘플러를 출발시킬 수 없습니다. 반면 VP 경로에서는 $t = 1$ 에서도 $\alpha$ 가 약 $0.007$ 의 양수로 남으므로 그곳에서 잡음 모델을 사용합니다.

<!--en:fcd347d3-->
### 학습된 벡터장

<!--en:7d579c3a-->
훈련된 속도 신경망도 정확한 벡터장처럼 1스텝 후 데이터 평균에 모이고 10스텝 후 각 모드 안으로 들어갈까요? $2{,}000$ 개의 표준 정규 출발점에서 `ode_sample`을 1, 10, 100스텝으로 실행해 확인해 봅시다. 수치를 쉽게 비교할 수 있도록 두 행을 더 추가합니다. 플롯에 회색 점으로 표시되는 데이터 자체의 표본 $2{,}000$ 개와 동일한 출발점에서 똑같이 10스텝을 밟는 오라클입니다. 마지막으로 오라클을 넣은 `ode_sample`과 `mix.velocity`를 직접 적분하는 기본 오일러 루프를 대조합니다. 선형 경로에서 두 방법은 완전히 동일한 스텝을 밟으므로 반올림 오차 범위 안에서 일치해야 합니다.

<!--en:19ba1928-->
단 한 번의 스텝은 모든 초기 점을 데이터 평균 $\approx (-0.5, -0.7)$ 로 붕괴시킵니다($t = 1$ 에서 신경망의 작은 근사 오차인 수백분의 일 정도만 차이 남). 10회의 오일러 스텝은 가중치 $0.5, 0.3, 0.2$ 근처로 세 모드를 분리하지만 $\approx 3\%$ 의 이탈 표본을 남기고(참 데이터는 $1.1\%$~$1.5\%$) 모드 내 산포를 약간 수축시킵니다($0.48$~$0.49$ 대비 $0.45$). 정확한 `oracle`로 10회의 오일러 스텝을 실행해도 동일한 모드 가중치($0.003$ 이내)와 산포 $0.46$ 이 나옵니다. 정확한 벡터장도 신경망만큼이나 모드를 좁히므로 산포 수축의 원인은 솔버의 이산화 오차입니다. 이탈 표본에는 두 원인이 함께 작용합니다. 오라클은 데이터보다는 많고 신경망보다는 적은 $2\%$~$3\%$ 를 남기므로 솔버와 신경망 양쪽 모두 기여합니다. 100회의 오일러 스텝에서는 학습된 신경망이 몬테카를로 오차 범위 안에서 참 데이터의 이탈 비율($\approx 1.3\%$), 산포, 모드 가중치를 모두 재현하며, 정확한 오라클 위의 `ode_sample`은 명시적 오일러 루프와 단정밀도 부동소수점 정확도($10^{-4}$)까지 일치합니다.

<!--en:0dd21ccd-->
## 조상 연쇄와 역시간 SDE

<!--en:134342a1-->
DDPM은 다른 방식으로 샘플링합니다. :numref:`fig_diffusion-forward-reverse` 의 역방향 연쇄를 $t = 1$ 에서 $t = 0$ 까지 잡음이 섞인 스텝을 한 번에 하나씩 밟으며 내려옵니다. 잡음이 섞인 스텝들의 연쇄가 왜 제대로 작동하며 확률 흐름과는 어떤 관계에 있을까요?

<!--en:1292cc6b-->
### 조상 스텝

<!--en:6cde4c64-->
작은 순방향 스텝의 시간 역전은 가우스 분포에 매우 가까우며 :cite:`sohl2015deep`, 깨끗한 점이 주어지면 정확히 가우스 분포가 됩니다. $s < t$ 일 때 베이즈 정리에 의해 $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ 는 $\mathbf{x}_s$ 에 대한 두 가우스 분포, 즉 순방향 스텝 $q(\mathbf{x}_t \mid \mathbf{x}_s)$ 와 잡음 추가 분포 $q(\mathbf{x}_s \mid \mathbf{x}_0)$ 의 곱에 비례하므로 $\mathbf{x}_t$ 와 $\mathbf{x}_0$ 에 선형인 평균을 갖는 가우스 분포입니다. Ho 외의 스텝은 그 평균의 $\mathbf{x}_0$ 자리에 $\hat{\mathbf{x}}_0$ 를 대입하고 $s$ 에서 $t$ 로 가는 순방향 스텝이 더했던 분산 $\beta = 1 - \alpha_t^2/\alpha_s^2$ 만큼 새로운 잡음을 주입합니다. 그래프 모델의 *조상 샘플링*(ancestral sampling)처럼 각 $\mathbf{x}_s$ 를 부모 노드 $\mathbf{x}_t$ 가 주어졌을 때 추출하기 때문에 *조상*(ancestral) 스텝이라 부릅니다. VP 경로에서 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ 와 스코어 $\nabla \log p_t = -\hat{\boldsymbol\epsilon}/\sigma_t$ 를 평균에 대입해 정리하면 스텝은 다음과 같이 적힙니다.

<!--en:24bff9d3-->
이것은 완전히 새로운 샘플러일까요, 아니면 기존 샘플러에 잡음을 더한 것일까요? $1/\sqrt{1 - \beta} \approx 1 + \beta/2$ 로 전개하여 잡음 $\sqrt\beta\, \mathbf{z}$ 와 함께 $\beta$ 의 1차항까지 남겨 보면 스텝이 두 부분으로 깔끔하게 쪼개집니다:

<!--en:5444b49e-->
대괄호 안은 밀도 $p_t$ 위에서 스텝 크기 $h = \beta$ 로 수행하는 :numref:`sec_diffusion-denoising` 의 랑주뱅 스텝 $\mathbf{x} \leftarrow \mathbf{x} + \frac{h}{2} \nabla \log p + \sqrt{h}\, \boldsymbol\xi$ 로, $p_t$ 를 제자리에 유지하며 이탈한 점들을 다시 그 밀도 쪽으로 끌어당깁니다. 두 번째 항은 $t$ 에서 $s$ 로 거슬러 내려가는 확률 흐름 ODE의 오일러 스텝 1회입니다. VP 경로에서 주변 속도는 $\mathbf{u}_t = -\tfrac12 \beta(t)\, (\mathbf{x} + \nabla \log p_t)$ 이며, 이는 $\dot\alpha_t/\alpha_t = -\beta(t)/2$ 와 $\alpha_t^2 + \sigma_t^2 = 1$ 을 대입한 :numref:`sec_diffusion-gaussian-paths` 의 스코어–속도 항등식입니다. 여기서 $\beta(t) = 0.1 + 19.9\, t$ 는 VP 스케줄의 감쇠율이고 짧은 스텝에서는 $\beta \approx \beta(t)\, (t - s)$ 입니다. 따라서 $t$ 에서 $s$ 로 가는 오일러 스텝은 점을 $-(t - s)\, \mathbf{u}_t = \tfrac12 \beta(t)\, (t - s)\, (\mathbf{x}_t + \nabla \log p_t) \approx \tfrac{\beta}{2} (\mathbf{x}_t + \nabla \log p_t)$ 만큼 이동시키는데, 이것이 바로 두 번째 항입니다. 즉 조상 스텝은 확률 흐름 스텝 하나에 현재 잡음 수준에서의 랑주뱅 보정을 더한 것입니다. 조상 연쇄는 ODE가 하는 일을 그대로 수행하면서 랑주뱅 절반이 점들을 $p_t$ 쪽으로 되돌려 이전 스텝 오차의 일부를 상쇄할 수 있습니다. 실제로도 그런 이점이 나타나는지는 동일한 출발점에서 결정론적 궤적과 확률적 궤적을 나란히 그리는 :numref:`sec_diffusion-samplers`(:numref:`fig_diffusion-two-samplers` 참조)에서 직접 측정합니다.

<!--en:12dbc865-->
### 역시간 SDE

<!--en:46c430fc-->
연속 시간 극한에서는 이 시간 역전이 정확해집니다. 이 절의 코드 구현에 연속 극한이 직접 필요하지는 않지만 논문들이 샘플러를 이 표기법으로 기술하므로 표기 하나를 익혀 둘 가치가 있습니다. *확률미분방정식*(stochastic differential equation, SDE) $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{W}$ 는 $\Delta t \to 0$ 일 때 다음 이산 스텝들의 극한을 줄여 쓴 표기입니다.

<!--en:65baf2b6-->
즉 결정론적 *드리프트*(drift) $\mathbf{f}$ 에 시간 간격에 비례해 분산이 자라는 가우스 잡음을 더한 것입니다. $\sqrt{1 - \beta_k} \approx 1 - \beta_k/2$ 이고 $\beta_k \approx \beta(t)\, \Delta t$ 이므로 DDPM의 순방향 연쇄는 $\Delta t = 1/T$, $\mathbf{f} = -\tfrac12 \beta(t)\, \mathbf{x}$, $g^2 = \beta(t)$ 인 바로 이러한 스텝입니다. :citet:`Anderson.1982` 의 연구에서는 $\Delta t \to 0$ 극한에서 이러한 과정이 $t = 1$ 부터 $t = 0$ 까지 내려가는 스텝 $\mathbf{x} \leftarrow \mathbf{x} - [\mathbf{f} - g^2 \nabla \log p_t(\mathbf{x})]\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}$ 에 의해 시간 역전됨을, 즉 순방향 과정과 동일한 주변 분포 $p_t$ 를 가짐을 보였습니다. 문헌에서는 이 역전 과정을 시간이 거꾸로 흐르는 SDE와 확률 흐름 ODE로 나란히 적습니다.

<!--en:82da04d9-->
여기서 $d\bar{\mathbf{W}}$ 는 매 역방향 스텝마다 주입되는 새로운 잡음을 뜻합니다. 두 방정식은 왜 동일한 주변 분포를 공유할까요? 두 역방향 스텝의 차이는 $\tfrac12 g^2 \nabla \log p_t\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}$ 로, $p_t$ 위에서 스텝 크기 $h = g^2 \Delta t$ 인 랑주뱅 스텝이며 랑주뱅 스텝은 $p_t$ 를 불변으로 유지합니다. 앞서 살펴본 조상 스텝의 분해가 연속 시간에서 그대로 재현된 것입니다. VP 경로에서 오른쪽 ODE는 해당 경로의 확률 흐름 ODE(:eqref:`eq_diffusion-flow-ode`)인 $\mathbf{u}_t = -\tfrac12 \beta(t)\, (\mathbf{x} + \nabla \log p_t)$ 입니다. 역방향 SDE 스텝을 풀어 쓰면 $\mathbf{x} + \tfrac12 \beta(t) \Delta t\, \mathbf{x} + \beta(t) \Delta t\, \nabla \log p_t + \sqrt{\beta(t) \Delta t}\, \mathbf{z}$ 가 되어 $\beta = \beta(t)\, \Delta t$ 인 조상 스텝의 1차 전개와 일치합니다. 즉 조상 연쇄는 1차 근사에서 역시간 SDE의 가장 단순한 이산화인 *오일러–마루야마 기법*(Euler–Maruyama method, :numref:`sec_mdl-euler-maruyama`)입니다. 잡음을 전혀 더하지 않는 ODE와 SDE 사이에는 동일한 주변 분포를 갖는 연속적인 샘플러 계열 전체가 놓여 있습니다. 샘플러가 잡음을 많이 주입할수록 그 여분의 퍼짐을 되돌려 모으는 드리프트 속 스코어 항도 함께 강해집니다 (:numref:`sec_mdl-time-reversal` 및 :numref:`fig_mdl-dyn-lambda-family`).

<!--en:7cf3032f-->
`ancestral_sample`은 1차 근사식이 아니라 정확한 스텝을 임의의 경로와 임의의 예측기 `pred(x, alpha, sigma) -> (x0, eps)` 위에서 수행합니다. $\mathbf{x}_t$ 와 $\hat{\mathbf{x}}_0$ 가 주어졌을 때 $\mathbf{x}_s$ 의 조건부 평균으로 이동한 뒤, $s$ 에서 $t$ 로 가는 순방향 스텝의 분산 $\sigma_t^2 - (\alpha_t/\alpha_s)^2 \sigma_s^2$(VP 경로에서는 $\beta$)을 갖는 잡음을 더합니다.

<!--en:77c5d3dd-->
확률 흐름과 동일한 $2{,}000$ 개의 출발점에서 잡음 모델로 이 연쇄를 200스텝 실행합니다. Ho 외는 이미지에 대해 1,000스텝을 사용했지만 2차원 평면에서는 200스텝이면 충분합니다.

<!--en:a12f50ed-->
조상 연쇄는 $2{,}000$ 개 표본의 표집 오차 범위 안에서 올바른 가중치로 세 모드를 복원하며, 이탈 표본 비율도 100스텝 확률 흐름과 마찬가지로 약 1% 이하로 유지됩니다.

<!--en:05668a05-->
## 두 샘플러의 생성 표본 비교

<!--en:33d87545-->
지금까지는 각 샘플러를 $2{,}000$ 개 점 위에서 한 번씩만 실행했기 때문에 신경망의 오차와 우연한 표집 요동을 구분하기 어려웠습니다. 이제 완전히 동일한 조건에서 신경망과 오라클을 정밀 대조합니다. $20{,}000$ 개의 공유 출발점 위에서 잡음 모델의 조상 스텝 200회와 속도 모델의 오일러 스텝 100회를 실행하고, 같은 출발점(조상 연쇄의 경우 주입되는 잡음까지 동일하게 고정)에서 신경망 자리에 `oracle`을 넣어 각각 반복합니다. 그러면 신경망 행과 오라클 행 사이의 모든 차이는 순전히 신경망의 근사 오차 때문으로 귀속됩니다. 이 표본 크기에서 모드 가중치의 표준 오차는 약 $0.0035$ 입니다. 아래 셀은 신경망과 오라클이 서로 다른 모드로 보낸 출발점의 비율도 함께 셉니다.

<!--en:294cc471-->
두 샘플러 모두에서 훈련된 신경망과 정확한 오라클이 20,000개의 초기점 중 서로 다른 모드로 보낸 비율은 $0.2\%$~$0.5\%$ 에 불과하며, 신경망 실행의 모든 모드 가중치는 쌍을 이룬 오라클 실행과 $0.004$ 이내(이항 표준 오차 $\approx 0.0035$ 수준)에서 일치합니다. 또한 두 샘플러 모두 참 데이터의 산포($0.01$ 이내)와 이탈 비율($3s$ 너머 가우스 꼬리인 $\approx 1.1\%$)을 정확히 맞춥니다.

<!--en:04b63e24-->
혼합 분포에서 100~200스텝을 쓰면 결정론적 ODE와 확률적 조상 연쇄는 사실상 구별할 수 없는 분포 정확도를 달성합니다. 두 방법의 차이는 구조적 성질에 있습니다. 확률 흐름 ODE는 잡음 $\mathbf{x}_1$ 과 데이터 $\mathbf{x}_0$ 사이의 결정론적 가역 전단사 사상을 정의하여 잠재 공간 보간과 정확한 가능도 평가를 가능하게 하는 반면, 조상 연쇄는 궤적을 따라 이산화 오차나 스코어 오차를 감쇠시킬 수 있는 랑주뱅 잡음을 주입합니다 (:numref:`sec_diffusion-samplers`). :numref:`tab_diffusion_models` 에 이 장의 주요 생성 모델들이 각각 경로, 타깃, 샘플러를 어떻게 조합하는지 요약되어 있습니다.

<!--en:7f7788bc-->
:이 장의 생성 모델 요약: 신경망을 훈련하는 타깃·경로와 데이터를 생성하는 샘플러.

<!--en:49e62904-->
| 모델 | 훈련 타깃 및 경로 | 샘플러 | 등장 위치 |

<!--en:ba306d9b-->
| 디노이징 스코어 모델 | 단일 수준에서의 스코어 $-\boldsymbol\epsilon/\sigma$ | 랑주뱅 동역학 | :numref:`sec_diffusion-denoising` |

<!--en:10c9ea6d-->
| 잡음 조건부 스코어 신경망 (NCSN) | VE 경로 사다리의 각 수준 스코어($\tilde\sigma^2$ 가중) | 어닐링된 랑주뱅 동역학 | :numref:`sec_diffusion-gaussian-paths` |

<!--en:722fa829-->
| DDPM | VP 경로 위의 $\boldsymbol\epsilon$ | 조상 연쇄 또는 확률 흐름 ODE | :numref:`sec_diffusion-gaussian-paths`, 본 절 |

<!--en:b4f11a93-->
| 플로 매칭, 정류 흐름 | 선형 경로 위의 $\boldsymbol\epsilon - \mathbf{x}_0$ | 확률 흐름 ODE 위의 오일러 스텝 | :numref:`sec_diffusion-gaussian-paths`, 본 절 |

<!--en:23f12ad9-->
| $\mathbf{v}$-예측 | 코사인 경로 위의 $\mathbf{v}$ | 둘 중 어느 것이나 가능 | :numref:`sec_diffusion-gaussian-paths`, :numref:`sec_diffusion-design-space` |

<!--en:7a36f1cc-->
| EDM | 잡음 수준별로 재스케일된 VE 경로 위의 깨끗한 점 | 확률 흐름 ODE의 2차 솔버 | :numref:`sec_diffusion-samplers`, :numref:`sec_diffusion-design-space` |

<!--en:c622172e-->
:numref:`sec_diffusion-images` 에서는 정확한 오라클이 존재하지 않고 매 함수 평가마다 합성곱 U-Net의 순전파가 필요한 $28 \times 28$ 이미지로 넘어갑니다.

<!--en:30ac03ff-->
## 요약

<!--en:5d8ea303-->
주변 속도 $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon \mid \mathbf{x}_t = \mathbf{x}]$ 는 주변 밀도 $p_t$ 와 함께 연속 방정식 $\partial_t p_t + \nabla \cdot (p_t \mathbf{u}_t) = 0$ 을 만족하므로, 확률 흐름 ODE $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ 를 $t = 1$ 에서 $t = 0$ 까지 적분하면 모드 가중치를 보존하면서 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 을 $p_0$ 로 수송합니다. $t = 1$ 에서 $t = 0$ 으로 한 번에 건너뛰는 단일 오일러 스텝은 모든 출발점을 데이터 평균 $\mathbb{E}[\mathbf{x}_0]$ 로 붕괴시키지만, 재스케일된 좌표 $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$ 와 $\bar\sigma = \sigma_t/\alpha_t$ 에서 작업하면 모든 가우스 경로가 오일러 스텝이 $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$ 인 공통 상미분방정식 $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$ 으로 통합됩니다. 나아가 스텝 분산 $\beta$ 에 대한 1차 근사에서 DDPM의 확률적 조상 스텝은 이 확률 흐름 오일러 스텝과 $p_t$ 위의 랑주뱅 스텝의 합으로 분해되며, 이는 Anderson 역시간 SDE의 오일러–마루야마 이산화에 대응합니다.

<!--en:2294243a-->
## 연습 문제

<!--en:0c014eac-->
1. **두 좌표계에서의 단일 스텝**.
    1. 선형 경로에서 스텝 $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$ 이 $t$ 에 대한 오일러 스텝 $\mathbf{x}_t - (t - s)\, \mathbf{u}_t(\mathbf{x}_t)$ 와 같음을 보이십시오.
    1. 임의의 가우스 경로 위에서 데이터가 단일 점 $\mathbf{x}_0 = \mathbf{0}$ 이라고 합시다. $\hat{\boldsymbol\epsilon} = \mathbf{x}/\sigma_t$ 이고 $\mathbf{x}_t$ 를 지나는 정확한 궤적이 $\mathbf{x}_s = (\sigma_s/\sigma_t)\, \mathbf{x}_t$ 임을 보인 뒤, 첫 번째 문항의 스텝이 모든 $s < t$ 에 대해 이 궤적을 정확히 따라감을 보이십시오.
    1. 이 데이터에 대해 VP 경로의 주변 속도는 $d\sigma_t^2/dt = \beta(t)\, \alpha_t^2$, $\beta(t) = 0.1 + 19.9\, t$ 일 때 $\mathbf{u}_t(\mathbf{x}) = (\dot\sigma_t/\sigma_t)\, \mathbf{x}$ 입니다. $\alpha_t \approx 0.28$, $\sigma_t \approx 0.96$ 인 $t = 0.5$ 에서 $\sigma_s \approx 0.32$ 인 $s = 0.1$ 로 한 스텝을 이동해 보십시오. $t$ 에 대한 오일러 스텝은 $\mathbf{x}$ 에 어떤 배수를 곱하며, 원래는 어떤 배수를 곱해야 합니까? 이 결과는 소수 스텝 샘플러가 어떤 좌표계에서 작동해야 하는지에 대해 무엇을 시사합니까?
   :exlabel:`ex_integration-coordinates`

<!--en:ef6c7b02-->
1. **가우스 데이터에 대한 조상 스텝의 1차 오차**. ● 데이터가 $\mathcal{N}(\mathbf{0}, v_0 \mathbf{I})$ 를 따라 VP 경로 위에서 $v_t = \alpha_t^2 v_0 + \sigma_t^2$ 에 대해 $p_t = \mathcal{N}(\mathbf{0}, v_t \mathbf{I})$ 가 된다고 합시다.
    1. 정확한 스코어와 $\beta = 1 - \alpha_t^2/\alpha_s^2$ 을 사용한 $t$ 에서 $s$ 로의 조상 스텝 1회(:eqref:`eq_diffusion-ancestral-score`)가 $\delta = \beta^2 (1/v_t - 1)/(1 - \beta)$ 에 대해 $p_t$ 를 $\mathcal{N}\big(\mathbf{0}, (v_s + \delta)\mathbf{I}\big)$ 로 보냄을 보이십시오.
    1. 어떤 데이터에서 이 스텝이 정확합니까? 혼합 분포의 단일 성분($v_0 = 0.25$)처럼 표준 정규 분포보다 좁은 데이터의 경우 분산이 너무 커집니까, 아니면 너무 작아집니까?
    1. 격자를 두 배로 촘촘하게 만들어 각 스텝의 $\beta$ 가 약 절반이 되도록 하면 연쇄 전체에 누적되는 오차는 어떻게 변합니까?
   :exlabel:`ex_gaussian-paths-ancestral-first-order`

<!--en:62048611-->
1. **스텝 크기와 가우스 역전 근사**. ● 조상 연쇄는 작은 스텝에서 정당화되는 가우스 전이를 사용하며, 이 문제에서는 스텝이 얼마나 작아야 하는지 측정합니다. $s$ 에서 $t > s$ 로 가는 순방향 스텝의 분산을 $\sigma_{t|s}^2 = \sigma_t^2 - (\alpha_t/\alpha_s)^2 \sigma_s^2$ 으로 표기합시다.
    1. 정확한 역방향 전이가 혼합 분포 $q(\mathbf{x}_s \mid \mathbf{x}_t) = \mathbb{E}_{\mathbf{x}_0 \mid \mathbf{x}_t}\big[q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)\big]$ 이고, $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ 의 분산 $\tau^2 = \sigma_{t|s}^2 \sigma_s^2/\sigma_t^2$ 과 평균 속 $\mathbf{x}_0$ 계수 $c = \alpha_s \sigma_{t|s}^2/\sigma_t^2$ 에 대해 그 공분산이 $\tau^2 \mathbf{I} + c^2\, \textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 임을 보이십시오.
    1. 1차원에서 데이터가 동일 확률로 $\pm 1$ 을 취하고 $x_t = 0$ 이라고 합시다. 정확한 역전이 $\mathcal{N}(\pm c, \tau^2)$ 의 동일 가중치 혼합이며 이 분포가 이봉성(bimodal)을 띨 필요충분조건이 $\zeta^2 = c^2/\tau^2$ 이 1을 초과할 때임을 보이고, $\zeta^2 = \alpha_s^2 \sigma_{t|s}^2 / (\sigma_t^2 \sigma_s^2)$ 임을 유도하십시오. 스텝 폭 $t - s$ 를 잘게 쪼갤 때 $\zeta$ 는 어떻게 줄어듭니까?
    1. VP 경로에서 $t = 0.5$ 로부터 $s = 0.495$, $0.45$, $0.3$ 으로 가는 스텝들과 $t = 0.3$ 에서 $s = 0$ 으로 한 번에 가는 스텝에 대해 $\zeta$ 를 계산하십시오. 어느 역전이 이봉 분포입니까? 마지막 경우 $x_t = 0$ 에서 최적 평균을 가진 단일 가우스 전이는 어떤 분포를 만들며, 원래는 무엇을 만들어야 합니까?
   :exlabel:`ex_gaussian-paths-gaussian-reversal`

<!--en:b637d11e-->
1. [code] **모드 확정 시각(commitment time)**. ● 표본은 경로의 어느 지점에서 자신의 모드를 결정할까요? :citet:`Biroli.Bonnaire.deBortoli.ea.2024` 의 연구에서는 복제(cloning) 실험으로 이를 측정합니다. $p_t$ 의 한 점에서 시작해 독립적인 잡음으로 역방향 연쇄의 복사본 두 개를 실행한 뒤 둘이 같은 모드에서 끝나는지 기록하는 방식입니다.
    1. 깨끗한 점 $2{,}000$ 개를 추출해 $t = 0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1$ 의 VP 경로 위 $\mathbf{x}_t$ 로 잡음을 더한 뒤, 각 점에서 약 $200\, t$ 스텝으로 `ancestral_sample(pred_eps, x_t, vp, steps, t_start=t)` 복사본 두 개를 실행하십시오. 두 종착점이 동일한 최근접 평균을 갖는 쌍의 비율 $\varphi(t)$ 를 플롯으로 그리십시오. $t \to 1$ 일 때 $\varphi$ 는 어떤 값에 수렴하며 그 이유는 무엇입니까?
    1. 데이터 공분산의 최대 고윳값을 $\Lambda$ 라 합시다. Biroli 외는 주성분 방향의 신호가 더 이상 잡음을 압도하지 못하게 되는 시각 $\alpha_t^2 \Lambda = 1$ 을 분화 시각(speciation time)으로 정의합니다. 혼합 분포에 대해 이 값을 계산하고 위에서 그린 곡선 및 거친 수준이 모드 가중치를 결정했던 :numref:`sec_diffusion-gaussian-paths` 의 어닐링 사다리와 비교하십시오. :numref:`sec_mdl-flow-matching-transport` 의 :exref:`ex_mdl-flow-matching-transport-late-decisions` 및 :numref:`sec_mdl-fokker-planck-probability-flow` 의 :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` 에서는 1차원 두 모드에 대해 같은 질문을 다룹니다.
   :exlabel:`ex_gaussian-paths-commitment-time`

<!--en:f35e681c-->
1. **같은 비율, 같은 확률 흐름**. ● 두 가우스 경로의 계수가 매끄러운 양수 함수 $c_t$ 에 대해 $\alpha^B_t = c_t\, \alpha^A_t$, $\sigma^B_t = c_t\, \sigma^A_t$ 관계를 만족하여 모든 시각에서 동일한 log-SNR을 갖는다고 합시다.
    1. $p^B_t(\mathbf{y}) = c_t^{-d}\, p^A_t(\mathbf{y}/c_t)$ 임을 보이십시오. :numref:`sec_diffusion-gaussian-paths` 의 스코어–속도 항등식 $\mathbf{u}_t(\mathbf{x}) = (\dot\alpha_t/\alpha_t)\, \mathbf{x} - \big(\sigma_t \dot\sigma_t - \sigma_t^2 \dot\alpha_t/\alpha_t\big) \nabla \log p_t(\mathbf{x})$ 을 사용해 $\mathbf{u}^B_t(\mathbf{y}) = (\dot c_t / c_t)\, \mathbf{y} + c_t\, \mathbf{u}^A_t(\mathbf{y}/c_t)$ 임을 보이고, 확률 흐름 ODE의 궤적이 $\mathbf{y}_t = c_t\, \mathbf{x}_t$ 로 연결됨을 결론지으십시오.
    1. $\tau(t)$ 가 단조 증가 함수라고 합시다. 경로 $p_{\tau(t)}$ 가 $\mathbf{u}$ 와 동일한 기하학적 궤적을 갖는 벡터장 $\dot\tau(t)\, \mathbf{u}_{\tau(t)}$ 에 의해 생성됨을 보이십시오.
    1. 시각 $\tau(t)$ 에서의 코사인 경로 $(\cos\frac{\pi\tau}{2}, \sin\frac{\pi\tau}{2})$ 가 시각 $t$ 에서의 선형 경로와 같은 log-SNR을 갖게 하는 시간 변환 $\tau(t)$ 를 구하고, $c_t = 1/\sqrt{(1 - t)^2 + t^2}$ 임을 보이십시오. 경로를 따라 어디에서 재스케일링 폭이 가장 큽니까?
    1. 코사인 경로의 확률 흐름 ODE는 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 분포를 따르는 데이터에 어떤 작용을 하며 그 이유는 무엇입니까? 선형 경로의 확률 흐름 ODE는 같은 데이터에 어떤 작용을 합니까?
   :exlabel:`ex_gaussian-paths-same-ratio-same-flow`

<!--en:709ed053-->
[토론](https://d2l.discourse.group/t/36889)

<!--en:b17891ec-->
역시간 적분: 상미분방정식과 조상 연쇄<br>**연속 방정식 · 확률 흐름 ODE · 오일러 스텝과 데이터 평균 · 경로 무관 좌표 · 조상 연쇄와 역시간 SDE**

<!--en:acdd0d69-->
::: {.slide title="속도장을 따라가면 모드 가중치가 복원되는 이유"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:28a851ed-->
- **고정 수준 랑주뱅의 실패**: 국소 스코어 $\nabla\log p(\mathbf{x})$ 는 일단 도달한 $p$ 를 정상 상태로 유지하지만 모드들을 가르는 $10\text{--}12$ nat 골짜기 너머로는 전역 유속을 전혀 만들지 못한다.

<!--en:e9eb191e-->
- **알려진 사전 분포로부터의 연속 수송**: 역시간 적분은 알려진 사전 분포 $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 을 $p_t$ 를 따라 $p_0$ 까지 연속적으로 수송한다.

<!--en:d51d7799-->
- **확률 질량 보존**: 어떤 궤적도 생성되거나 소멸하지 않으므로 모드 $k$ 에 안착하는 가우스 출발점의 비율은 정확히 $\pi_k$ 와 같다.

<!--en:98b92a54-->
::: {.slide title="훈련된 두 예측기와 정확한 오라클"}

<!--en:5e7332f1-->
[실험 설정]{.kicker}

<!--en:29220287-->
이산화 오차와 신경망 근사 오차를 분리하기 위해 훈련된 두 `TimeMLP(256, 3)` 모델을 정확한 혼합 `oracle`과 대조한다:

<!--en:78aeab7a-->
- **선형 경로 속도 신경망 (`ema_v`)**: $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ 을 따라 $\boldsymbol\epsilon - \mathbf{x}_0$ 에 훈련되어 이론적 속도 하한선($\approx 4.91$)에 도달한다.

<!--en:e7103092-->
- **VP 경로 잡음 신경망 (`ema_eps`)**: 분산 보존 스케줄을 따라 $\boldsymbol\epsilon$ 에 훈련되어 이론적 잡음 하한선($\approx 0.54$)에 도달한다.

<!--en:578bde99-->
- **정확한 사후 오라클 (`oracle`)**: 임의의 $(\mathbf{x}, \alpha_t, \sigma_t)$ 에서 닫힌 형태의 혼합 사후 평균 쌍 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ 을 계산한다.

<!--en:81bee7cd-->
::: {.slide title="질량 보존과 연속 방정식"}

<!--en:5ebecffe-->
[확률 수송]{.kicker}

<!--en:18c20a3a-->
- **질량 유속 벡터 $\mathbf{J}_t = p_t(\mathbf{x})\mathbf{u}_t(\mathbf{x})$**: 단위 시간당 단위 면적을 통과하는 확률 질량을 측정하며, 그 음의 발산이 곧 밀도 증가율이다.

<!--en:8cd80059-->
- **정확한 주변 수송 정리**: $(p_t, \mathbf{u}_t)$ 가 연속 방정식을 만족하면 $\mathbf{x}_1 \sim p_1$ 에서 출발해 $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ 로 진화하는 입자들은 모든 $t \in [0, 1]$ 에서 정확한 주변 밀도 $\mathbf{x}_t \sim p_t$ 를 갖는다.

<!--en:5a7e8b25-->
::: {.slide title="증명: 주변 속도는 연속 방정식을 만족한다"}

<!--en:bd547dcc-->
[조건부 구름에서 주변 밀도로]{.kicker}

<!--en:5476d0df-->
- **1단계 — 조건부 질량 보존**: 고정된 각 $\mathbf{x}_0$ 에 대해 가우스 구름 $p_t(\mathbf{x} \mid \mathbf{x}_0)$ 는 $\partial_t p_t(\mathbf{x} \mid \mathbf{x}_0) = -\nabla \cdot \big(p_t(\mathbf{x} \mid \mathbf{x}_0)\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)\big)$ 를 만족한다.

<!--en:12a5ca55-->
- **2단계 — 베이즈 정리 평균**: $p(\mathbf{x}_0)p_t(\mathbf{x} \mid \mathbf{x}_0) = p_t(\mathbf{x})p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$ 로 기댓값 밖으로 $p_t(\mathbf{x})$ 를 묶어 내면 선형성에 의해 $\partial_t p_t = -\nabla \cdot (p_t\mathbf{u}_t)$ 를 얻는다.

<!--en:c0ff42dd-->
::: {.slide title="ODE 궤적이 조건부 직선들과 교차하지 않는 이유"}

<!--en:239731d1-->
[확률 흐름 ODE의 기하학]{.kicker}

<!--en:d7717dce-->
- **곳곳에서 교차하는 조건부 직선**: 서로 다른 모드에서 나온 직선 현 $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol\epsilon$ 들은 $\mathbb{R}^d \times (0, 1)$ 전역에서 교차한다.

<!--en:9da3e09a-->
- **결코 만나지 않는 주변 ODE 궤적**: $\mathbf{u}_t(\mathbf{x})$ 는 각 $(\mathbf{x}, t)$ 에 단일 속도 벡터를 배정하므로 Picard–Lindelöf 유일성에 의해 궤적들이 교차점 주위로 휘어지며 매끄러운 전단사 사상 $\mathcal{N}(\mathbf{0}, \mathbf{I}) \leftrightarrow p_0$ 를 이룬다.

<!--en:fc540905-->
::: {.slide title="오일러 방법과 단일 스텝 평균 붕괴"}

<!--en:f8432f18-->
[확률 흐름 ODE의 이산화]{.kicker}

<!--en:183fe896-->
- **오일러 이산화**: $K$ 개 스텝에 걸쳐 $\mathbf{x}_{t_{k-1}} = \mathbf{x}_{t_k} - \frac{1}{K}\mathbf{u}_{t_k}(\mathbf{x}_{t_k})$ 를 반복한다.

<!--en:c60ce480-->
- **일반적인 데이터에서 $K = 1$ 이 붕괴하는 이유**: $t = 1$ 에서 $\mathbf{x}_1 = \boldsymbol\epsilon$ 은 $\mathbf{x}_0$ 와 독립이므로 사후 평균이 전역 데이터 평균 $\mathbb{E}[\mathbf{x}_0]$ 가 되어 단일 오일러 점프가 **모든 출발점**을 $\mathbb{E}[\mathbf{x}_0] = (-0.50, -0.70)$ 으로 보낸다.

<!--en:ab9a783f-->
::: {.slide title="1, 10, 100 오일러 스텝에서 다섯 출발점 추적하기"}

<!--en:c3906c83-->
[정확한 속도장 궤적]{.kicker}

<!--en:fc7bd0f5-->
원점 $(0, 0)$ 과 $(\pm 1.5, 0), (0, \pm 1.5)$ 의 다섯 고정 초기점에서 정확한 혼합 속도장 `mix.velocity`를 적분하면 다단계 곡률이 사전 분포를 어떻게 분할하는지 드러난다:

<!--en:5ffa2c6d-->
- **1스텝**: 다섯 출발점 모두 모드 사이의 빈 골짜기에 있는 $\mathbb{E}[\mathbf{x}_0] = (-0.50, -0.70)$ 으로 똑같이 붕괴한다.

<!--en:cc9c734c-->
- **10스텝 대 100스텝**: 10스텝이면 모든 궤적이 각자의 모드를 확정한다(전역 평균 쪽으로 살짝 치우친 채 100스텝 종착점의 $\approx 0.2$ 이내에 도달).

<!--en:8f664d33-->
- **질량을 보존하는 끌개 영역**: 원점을 포함한 세 출발점은 가장 무거운 모드($(-2.5, -1.5)$ 의 $\pi_1 = 0.5$)로 흘러가고, $(1.5, 0)$ 은 모드 2로, $(0, 1.5)$ 는 모드 3으로 흘러간다.

<!--en:d7075b8c-->
::: {.slide title="경로 무관 좌표: α_t로 재스케일링하기"}

<!--en:8278fb79-->
[스케줄 전반의 ODE 적분 통합]{.kicker}

<!--en:ba7a3e65-->
- **보편 VE 좌표 (Karras 외, 2022)**: 잡음 비율 $\bar\sigma_t = \sigma_t/\alpha_t = e^{-\lambda_t/2}$ 와 함께 $\mathbf{x}_t$ 를 $\alpha_t$ 로 나누면 선형 드리프트가 흡수되어 모든 경로가 $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$ 을 따른다.

<!--en:23682afb-->
- **경로 무관 오일러 업데이트 ($\eta = 0$ 의 DDIM)**: $\bar\sigma_t$ 에서 $\bar\sigma_s$ 로 이동한 뒤 $\alpha_s$ 를 곱하면 $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ 이 된다.

<!--en:beb70719-->
::: {.slide title="경로 무관 ODE 샘플링 구현하기"}

<!--en:9e22d402-->
[보편 예측기와 오일러 루프]{.kicker}

<!--en:f9e034f5-->
임의의 신경망 출력을 일치된 log-SNR에서 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ 으로 매핑하는 `make_pred`와 `ode_sample`을 결합하면 어떤 솔버든 임의의 스케줄 위에서 훈련된 모델을 적분할 수 있다:

<!--en:e33a1273-->
- **순수 잡음($\alpha_1 = 0, \bar\sigma_1 = \infty$) 처리**: 선형 경로의 $t = 1$ 에서 $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$ 는 무한대이지만, 업데이트 $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ 에는 $(\mathbf{x}_1, \alpha_1 = 0, \sigma_1 = 1)$ 에서 평가한 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ 만 필요하다.

<!--en:9ba36eb3-->
- **잡음 모델에 $\alpha_1 > 0$ 이 필요한 이유**: `'eps'`는 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t\hat{\boldsymbol\epsilon})/\alpha_t$ 로 복원하므로 $\alpha_1 = 0$ 에서 출발할 수 없으며, VP 경로에서는 $\alpha_1 \approx 0.007 > 0$ 이다.

<!--en:0f6ba40c-->
- **선형 경로에서의 동치성**: $\alpha_s = 1 - s$, $\sigma_s = s$ 를 대입하면 $\mathbf{x}_s = (1 - s)\hat{\mathbf{x}}_0 + s\hat{\boldsymbol\epsilon} = \mathbf{x}_t - (t - s)(\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0)$ 이 되어 $t$ 에 대한 명시적 오일러 스텝과 일치한다.

<!--en:434a9f80-->
- **1-점 데이터에서의 정확성**: VP 경로의 $t$-오일러 스텝과 달리 $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ 은 임의의 스텝 크기에서 단일 점 데이터를 이산화 오차 0으로 적분한다.

<!--en:0cf4e516-->
::: {.slide title="1, 10, 100스텝에서 학습된 속도장 샘플링"}

<!--en:4c78025d-->
[실험적 ODE 수렴]{.kicker}

<!--en:2ca2669f-->
$2{,}000$ 개의 가우스 출발점에서 훈련된 선형 속도 신경망 `ema_v`에 `ode_sample`을 실행하면 $K$ 가 커짐에 따라 이산화 오차가 어떻게 사라지는지 확인할 수 있다:

<!--en:31673eb0-->
::: {.slide title="이산화 오차와 신경망 근사 오차 분리하기"}

<!--en:a90dec1f-->
[10스텝 대 100스텝 실행 분석]{.kicker}

<!--en:07c50e5b-->
- **10 오일러 스텝 (훈련된 MLP 대 정확한 오라클)**: 둘 다 모드 내 산포를 좁히므로(데이터 $0.48\text{--}0.49$ 대비 $0.45$ 및 $0.46$) 산포 수축은 신경망 오차가 아니라 솔버 이산화 오차이다. 이탈 표본은 데이터의 $1.1\text{--}1.5\%$ 에서 $\approx 3\%$(신경망) 및 $2\text{--}3\%$(오라클)로 늘어난다.

<!--en:47e7cf2d-->
- **100 오일러 스텝**: 표집 오차 범위 내에서 데이터의 모드 가중치, 산포($0.48$), 이탈 비율($\approx 1.3\%$)과 모두 일치한다.

<!--en:9d392751-->
::: {.slide title="DDPM 조상 샘플링: 1차 전개 분해"}

<!--en:29f6544b-->
[확률적 역방향 마르코프 연쇄]{.kicker}

<!--en:bd265ff0-->
- **1차 전개 ($1/\sqrt{1-\beta} \approx 1 + \beta/2$)**: DDPM 역방향 스텝의 드리프트를 쪼개면 동시에 일어나는 두 업데이트가 드러난다.

<!--en:32226540-->
- **구조적 통찰**: 모든 조상 스텝은 **확률 흐름 ODE의 오일러 스텝 1회**($p_t \to p_s$ 수송)와 **랑주뱅 MCMC 스텝 1회**(이탈 드리프트 오차 감쇠)의 합이다.

<!--en:72ff9031-->
::: {.slide title="연속 시간: 역시간 SDE 대 확률 흐름 ODE"}

<!--en:858e602e-->
[Anderson 시간 역전 정리 (1982)]{.kicker}

<!--en:a36fd7ae-->
- **역시간 SDE (확률적)**: DDPM 조상 연쇄로 이산화되며, 매 순간 새로운 브라운 잡음 $g(t)\,d\bar{\mathbf{W}}$ 가 궤적을 섞고 스코어 오차를 감쇠시킨다.

<!--en:70b7777f-->
- **확률 흐름 ODE (결정론적)**: $g\,d\bar{\mathbf{W}}$ 를 제거하고 스코어 계수를 절반($g^2 \to \frac{1}{2}g^2$)으로 줄여 정확히 동일한 주변 분포 $p_t(\mathbf{x})$ 를 공유하는 가역 전단사 사상 $\mathbf{x}_1 \leftrightarrow \mathbf{x}_0$ 를 정의한다.

<!--en:98e69a0e-->
::: {.slide title="쌍대 벤치마크: 20,000개 출발점 대 정확한 오라클"}

<!--en:f8a88645-->
[조상 연쇄 대 확률 흐름 ODE]{.kicker}

<!--en:d2bf15aa-->
$20{,}000$ 개의 공유 가우스 출발점 $\mathbf{x}_1$ 에서 $200$ 조상 스텝(VP 위의 `ema_eps`)과 $100$ 오일러 ODE 스텝(선형 경로 위의 `ema_v`)을 실행하고, 동일한 초기점 및 주입 잡음을 쓰는 정확한 `oracle` 실행과 1대1로 비교한다:

<!--en:bf6d6c11-->
::: {.slide title="혼합 분포 위에서 ODE와 조상 샘플러 비교하기"}

<!--en:5c0bad45-->
[20,000-표본 실험 해석]{.kicker}

<!--en:fbc777c4-->
$N = 20{,}000$ 개 표본에서 모드 가중치의 이항 표준 오차는 $\sqrt{w(1-w)/N} \approx 0.0035$ 이므로 분포 정확도를 날카롭게 검증할 수 있다:

<!--en:61dff380-->
- **정확한 오라클과 1% 미만의 모드 불일치**: $20{,}000$ 개의 출발점 중 $99.5\%$~$99.8\%$ 에서 훈련된 신경망과 정확한 해석적 사후 평균이 궤적을 **정확히 같은 모드**로 보낸다.

<!--en:bfbca854-->
- **표집 잡음 이내의 모드 가중치**: 200-스텝 조상 연쇄와 100-스텝 오일러 ODE 모두 오라클의 모드 가중치를 $\le 0.004$($\approx 1\,\mathrm{SE}$) 이내, 모드 내 산포를 $0.01$ 이내, 이탈 비율($\approx 1.1\%$)을 정확히 재현한다.

<!--en:37500ae2-->
- **결정론적 사상 대 확률적 보정**: ODE는 각 초기점 $\mathbf{x}_1$ 을 유일한 $\mathbf{x}_0$ 로 결정론적으로 매핑하고(§{sec_diffusion-samplers}의 역변환 및 잠재 보간 가능), 조상 연쇄는 매 스텝 랑주뱅 잡음을 주입한다.

<!--en:aef88098-->
::: {.slide title="종합: §{num:chap_diffusion}장의 생성 모델 계보"}

<!--en:52fa418b-->
[경로, 타깃, 샘플러의 통합]{.kicker}

<!--en:0d4afdef-->
문헌에 등장하는 모든 확산 및 플로 매칭 모델은 순방향 경로, 회귀 타깃, 역방향 적분기라는 세 가지 모듈형 선택으로 결정된다:

<!--en:ffcd8459-->
| 모델 계열 | 순방향 경로 | 훈련 타깃 | 역방향 샘플러 | 장 내 절 |

<!--en:aad6e6bc-->
| **단일 수준 DSM** | 고정 블러 $\mathbf{x}_0 + \sigma\boldsymbol\epsilon$ | 스코어 $-\boldsymbol\epsilon/\sigma$ | 고정 $\sigma$ 랑주뱅 MCMC | §{sec_diffusion-denoising} |

<!--en:93922094-->
| **NCSN** (Song & Ermon, 2019) | 기하 VE 사다리 $\tilde\sigma_i$ | 스코어 $-\boldsymbol\epsilon/\tilde\sigma_i$ (가중치 $\tilde\sigma_i^2$) | 어닐링 랑주뱅 사다리 | §{sec_diffusion-gaussian-paths} |

<!--en:b77bb6a7-->
| **DDPM** (Ho 외, 2020) | 선형-$\beta$ VP ($\alpha_t^2 + \sigma_t^2 = 1$) | 잡음 $\boldsymbol\epsilon$ | 조상 연쇄 (역시간 SDE) | §{sec_diffusion-gaussian-paths}–§{num:sec_diffusion-integration} |

<!--en:8c841b56-->
| **플로 매칭 / 정류 흐름** | 선형 $(1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ | 속도 $\boldsymbol\epsilon - \mathbf{x}_0$ | 흐름 ODE 위의 오일러 / Heun | §{sec_diffusion-gaussian-paths}–§{num:sec_diffusion-samplers} |

<!--en:e0f5b193-->
| **$\mathbf{v}$-예측** (Salimans & Ho) | 코사인 VP ($\cos\frac{\pi t}{2}, \sin\frac{\pi t}{2}$) | 각속도 $\mathbf{v} = \alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ | ODE 또는 조상 샘플러 | §{sec_diffusion-gaussian-paths}, §{sec_diffusion-design-space} |

<!--en:9174e2c5-->
| **EDM** (Karras 외, 2022) | VE 좌표 $\bar{\mathbf{x}} = \mathbf{x}_0 + \bar\sigma\boldsymbol\epsilon$ | 선조건화된 깨끗한 점 $\hat{\mathbf{x}}_0$ | $\bar\sigma^{1/\rho}$ 격자 위의 2차 Heun | §{sec_diffusion-samplers}–§{num:sec_diffusion-design-space} |

<!--en:c2d81b72-->
::: {.slide title="개념 확인: 수송, 오일러 스텝 및 SDE 분해"}

<!--en:929b7671-->
[이해도 점검]{.kicker}

<!--en:99f18c36-->
역시간 적분과 샘플러 작동 원리에 대한 이해를 점검해 보자:

<!--en:763156f3-->
1. **순수 잡음에서의 단일 오일러 스텝**: 평균 $(-2.5, -1.5)$, $(2.5, -1.5)$, $(0, 2.5)$ 와 가중치 $(0.5, 0.3, 0.2)$ 를 갖는 3-모드 혼합 분포에서 오일러 스텝 1회 $\mathbf{x}_0 = \mathbf{x}_1 - \mathbf{u}_1(\mathbf{x}_1)$ 는 임의의 초기점 $\mathbf{x}_1$ 을 어디로 보내는가?

<!--en:277552ed-->
2. **순수 잡음 근처의 오차 증폭**: 선형 경로에서 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - t\hat{\boldsymbol\epsilon})/(1 - t)$ 이다. $t = 0.95$ 에서 잡음 예측기 $\hat{\boldsymbol\epsilon}$ 에 오차 $\boldsymbol\delta$ 가 있다면 속도 $\mathbf{u}_t = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$ 에 발생하는 오차는 얼마나 커지는가?

<!--en:e37075dc-->
3. **역시간 SDE와 확률 흐름 ODE가 주변 분포를 공유하는 이유**: 역시간 SDE와 확률 흐름 ODE의 역방향 스텝은 어떤 항만큼 차이 나며, 왜 그 항은 $p_t$ 를 변화시키지 않는가?

<!--en:557b98b6-->
**정답**:

<!--en:a0401291-->
1. $\mathbf{u}_1(\mathbf{x}_1) = \mathbf{x}_1 - \mathbb{E}[\mathbf{x}_0]$ 이므로 모든 출발점 $\mathbf{x}_1$ 은 전역 데이터 평균 $\mathbb{E}[\mathbf{x}_0] = 0.5(-2.5, -1.5) + 0.3(2.5, -1.5) + 0.2(0, 2.5) = \mathbf{(-0.50, -0.70)}$ 으로 붕괴한다.

<!--en:1cd57152-->
2. $\mathbf{u}_t = (\hat{\boldsymbol\epsilon} - \mathbf{x}_t)/(1 - t)$ 이므로 $\hat{\boldsymbol\epsilon}$ 의 오차 $\boldsymbol\delta$ 는 $1/(1 - t) = 1/0.05 = \mathbf{20\times}$($\mathbf{20\,\boldsymbol\delta}$)로 증폭되며 $t = 1$($\alpha_1 = 0$)에서 발산한다.

<!--en:e3350239-->
3. 두 역방향 스텝은 $\frac{1}{2}g(t)^2\nabla \log p_t(\mathbf{x})\,\Delta t + g(t)\sqrt{\Delta t}\,\mathbf{z}$ 만큼 차이 나며, 이는 정상 분포가 $p_t$ 인 스텝 크기 $h = g(t)^2\Delta t$ 의 미소 **랑주뱅 스텝**이다.

<!--en:4ef7ab1b-->
::: {.slide title="요약: 역시간 적분의 메커니즘"}

<!--en:c5a222f8-->
[핵심 정리]{.kicker}

<!--en:90706fd0-->
| 개념 / 샘플러 | 수학적 방정식 | 구조적 보장 | 실용적 거동 |

<!--en:1768ccc8-->
| **연속 방정식** | $\partial_t p_t = -\nabla \cdot (p_t \mathbf{u}_t)$ | 전체 확률 질량 보존 | $\mathbf{u}_t = \mathbb{E}[\dot{\mathbf{x}}_t \mid \mathbf{x}_t]$ 가 정확한 모드 가중치 복원 |

<!--en:b5b44c7a-->
| **확률 흐름 ODE** | $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ ($t: 1 \to 0$) | 매끄러운 결정론적 전단사 사상 $\mathbf{x}_1 \leftrightarrow \mathbf{x}_0$ | 재현 가능한 표본, 잠재 코드, 정확한 가능도 |

<!--en:c9604a8b-->
| **1-스텝 오일러 붕괴** | $\mathbf{x}_1 - \mathbf{u}_1(\mathbf{x}_1) = \mathbb{E}[\mathbf{x}_0]$ | $t = 1$ 의 접선이 사전 평균을 향함 | 모든 출발점을 $\mathbb{E}[\mathbf{x}_0]$ 로 붕괴; 곡선 경로는 $\ge 10$ 스텝 필요 |

<!--en:2733e331-->
| **재스케일된 VE 좌표** | $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t, \;\bar\sigma = \sigma_t/\alpha_t$ | 임의의 경로에서 $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$ | 오일러 스텝 $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ ($\eta = 0$ 의 DDIM) |

<!--en:e223fbf7-->
| **DDPM 조상 스텝** | $\frac{\mathbf{x}_t + \beta\nabla \log p_t}{\sqrt{1-\beta}} + \sqrt{\beta}\mathbf{z}$ | $= \text{Flow ODE Euler step} + \text{Langevin step}$ | Anderson 역시간 SDE 이산화; 드리프트 오차 감쇠 |
