<!--en:7902ddfd-->
# 더 읽을거리

<!--en:e3a1d72f-->
일곱 절에 걸쳐 점 하나의 궤적에서 출발해 잡음을 데이터로 바꾸는 흐름까지 달려오면서 적지 않은 질문들을 멈추지 않고 지나쳐 왔습니다. 물리계의 잡음을 기술하는 것은 어느 확률 적분일까요? 모델 자체가 SDE일 때 수반 방정식은 어떻게 바뀔까요? 아래의 각 항목이 그러한 질문을 하나씩 집어 들고 어디서 답을 찾을 수 있는지 안내합니다.

<!--en:25736441-->
확산 모델의 실전 기법들은 :numref:`chap_diffusion` 본문과 그 더 읽을거리(:numref:`sec_diffusion-further-reading`)에 속하므로 거기서 다루는 기법에는 짧은 이정표만 남깁니다. 남은 주제는 모두 수학입니다. 세 항목을 가장 먼저 권합니다. 확산 샘플러가 소수 스텝만으로 작동하는 한 가지 비결인 지수 적분기, 확산하는 밀도가 무엇을 따라 내리막을 내려가는지 밝혀 주는 Wasserstein 그레이디언트 흐름, 그리고 최적 짝짓기의 확률적 대응물인 슈뢰딩거 다리입니다. 나머지는 독자에 따라 궁금할 수도, 그렇지 않을 수도 있는 질문들에 답합니다. :numref:`sec_mdl-flow-matching-transport` 에서 멈추더라도 이 책의 나머지 부분이 쓰는 내용 중 놓치는 것은 아무것도 없습니다.

<!--en:86e5b87a-->
## 솔버

<!--en:96f8e5b4-->
### 지수 적분기

<!--en:85c914c1-->
학습된 스코어를 넣은 VP 과정의 확률 흐름 ODE(:numref:`sec_mdl-score-based-generative-modeling`) $\dot{\mathbf x}=-\tfrac12\beta\,\mathbf x-\tfrac12\beta\,\mathbf s_{\boldsymbol\theta}(\mathbf x,t)$ 는 닫힌 형태로 아는 선형 항에 학습된 부분을 더한 반선형(semilinear) 방정식입니다. 통상 룽게–쿠타 스텝은 두 부분을 한꺼번에 이산화하므로 학습된 부분이 아무리 매끄러워도 선형 항이 오차를 보태고 :numref:`sec_mdl-stiffness-implicit` 의 안정성 한계를 통해 스텝 크기를 옭아맵니다. 선형 항은 정확히 풀 수 있으니 낭비입니다. 지수 적분기(exponential integrator)는 학습된 부분을 외부 입력이 있는 선형 방정식(:numref:`subsec_mdl-ode-driven-linear`)의 입력으로 취급하여, 상수 변화법 공식으로 선형 항을 정확히 처리하고 오직 학습된 부분의 적분만 근사합니다.

<!--en:a0ad20ba-->
스텝 동안 학습된 부분을 상수로 고정하면 신경망 출력을 입력으로 삼은 바로 그 소절의 영차 유지가 됩니다. 신경망 출력이 바뀌지 않는다면 스텝이 정확할 것이고 실제로는 바뀌기 때문에 1차가 됩니다. 이 장에서도 이름만 부르지 않았을 뿐 이미 한 번 이 스텝을 밟았습니다. :numref:`sec_mdl-ddim-guidance` 에서 $\sqrt{\bar\alpha_t}$ 로 나누어 선형 항을 소거했고 DDIM은 스트라이드 동안 잡음 예측을 고정했습니다. 즉 DDIM이 바로 1차 지수 적분기입니다.

<!--en:6ddb12f6-->
이 가족의 샘플러들은 어느 출력(스코어, 잡음 예측, 깨끗한 점 예측)을 어느 시계 위에서 고정하는지에서 갈리며 고차 기법들은 상수 대신 여러 예측값을 지나는 다항식을 씁니다. 이론 전반은 :citet:`Hochbruck.Ostermann.2010` 에 정리되어 있고, 이 위에 세워진 확산 샘플러로는 DEIS :cite:`Zhang.Chen.2023` 와 DPM-Solver :cite:`Lu.Zhou.Bao.ea.2022` 가 있습니다(후자는 :numref:`sec_diffusion-samplers` 의 :exref:`ex_samplers-dpm-solver` 에서 다루며 후속 기법들은 :numref:`sec_diffusion-further-reading` 에 실려 있습니다). SDE에서도 똑같은 아이디어가 :numref:`sec_mdl-sdes` 의 :exref:`ex_mdl-sdes-exact-vp-discretization` 에 나온 지수 오일러–마루야마 스텝을 줍니다.

<!--en:c8d19ae2-->
### 기하학적 적분과 리프프로그

<!--en:a097bea8-->
마찰 없는 진동자 위에서 전진 오일러는 매 스텝 에너지를 얻고 후진 오일러는 에너지를 잃어 장기 실행에서 전자는 날아가 버리고 후자는 멈춰 섭니다. 고차 기법을 써 보았자 이 운명을 잠시 늦출 뿐입니다. *기하학적 적분*(geometric integration)은 궤적을 얼마나 바짝 쫓느냐와 별개로 정확한 흐름의 기하학적 구조를 보존할 것을 요구합니다. 심플렉틱 오일러나 리프프로그 같은 *심플렉틱*(symplectic) 기법은 정확한 흐름과 마찬가지로 위치–운동량 평면의 넓이(다차원에서는 부피)를 보존합니다.

<!--en:3c680ab6-->
역방향 오차 분석에 따르면 그러한 기법은 $1/h$ 에 대해 지수적으로 작은 오차 범위 안에서 살짝 다른 에너지의 정확한 흐름을 따릅니다. 따라서 참 에너지 오차가 시간 지평에 따라 커지지 않고 아주 긴 시간 동안 유계로 유지됩니다. :numref:`sec_mdl-euler-runge-kutta` 의 :exref:`ex_mdl-odes-solvers-symplectic-euler` 에서 진동자 위 심플렉틱 오일러가 보존하는 변형 에너지를 구했습니다(등위집합이 참 에너지 원에 가까운 타원입니다). 에너지를 손실로 바꾸면 경사 하강법에도 똑같은 분석이 적용되며 손실에 덧붙는 항이 바로 같은 절 :exref:`ex_mdl-odes-solvers-implicit-gradient-regularization` 에서 다룬 :citet:`Barrett.Dherin.2021` 의 암묵적 그레이디언트 정칙화기입니다. 일반 이론은 :citet:`Hairer.Lubich.Wanner.2006` 에서 전개합니다.

<!--en:88e5e63d-->
리프프로그는 해밀토니안 몬테카를로(HMC) 내부의 적분기이기도 합니다 :cite:`Duane.Kennedy.Pendleton.ea.1987,Neal.2011`. 이 샘플러는 위치 에너지를 타깃의 음의 로그 밀도로 둔 마찰 없는 입자를 시뮬레이션해 먼 이동을 제안하고 메트로폴리스 규칙(:numref:`sec_mdl-bayes-mcmc`)으로 수락·기각합니다. 리프프로그의 에너지 오차가 유계로 머물기에 높은 수락률이 유지되며, 리프프로그 스텝이 가역이고 부피를 보존하므로 야코비 행렬식 없이 두 에너지만 비교하면 됩니다.

<!--en:77bb31eb-->
## 연속 시간 모델

<!--en:1902d89b-->
### 값싼 행렬식을 갖는 흐름

<!--en:0bb35516-->
이산 정규화 흐름은 야코비 행렬식이 값싸게 계산되도록 각 층을 제한하며 :numref:`sec_mdl-continuous-normalizing-flows` 에서는 대표적 제약인 삼각 야코비 행렬을 언급했습니다. 결합 층(coupling layer) :cite:`dinh2014nice,dinh2017density` 은 좌표 절반은 그대로 두고 첫 절반의 함수로 나머지 절반을 이동·스케일링하여 삼각 야코비 행렬을 얻으며 뺄셈과 나눗셈 한 번으로 역변환됩니다. 한 층이 상태 절반만 바꾸므로 층마다 두 절반의 역할을 맞바꾸며 여러 층을 쌓습니다.

<!--en:dbec08fc-->
가역 잔차 신경망 :cite:`Behrmann.Grathwohl.Chen.ea.2019` 은 다른 제약을 둡니다. 잔차 블록은 오일러 스텝이므로(:numref:`sec_mdl-neural-odes`) 분기의 립시츠 상수를 1 미만으로 묶으면 립시츠 벡터장의 흐름처럼(:numref:`subsec_mdl-ode-flow-map`) 스텝이 가역이 됩니다. 야코비 행렬은 일반 형태를 유지하며 로그 행렬식은 :numref:`sec_mdl-neural-odes-cnf` 의 :exref:`ex_mdl-odes-solvers-residual-logdet` 에 나온 거듭제곱급수로 추정합니다. :citet:`Papamakarios.Nalisnick.Rezende.ea.2021` 에서 각 모델 가족과 트레이드오프를 조망합니다.

<!--en:7b17430b-->
### 가역 솔버와 정칙화된 흐름

<!--en:c4a80ee0-->
:numref:`sec_mdl-adjoint-method` 의 수반 기법은 돌아오는 길에 순방향 상태를 재구성해 메모리를 아끼지만 수축 흐름이 반올림 오차를 증폭시킵니다. 재구성에는 수축과 무관한 두 번째 오차도 있습니다. 솔버의 역방향 스텝은 순방향 스텝의 역함수에 가깝지만 정확한 역함수가 아니므로 되돌아온 상태들이 나갈 때의 상태들과 어긋나 실행된 계산의 정확한 그레이디언트가 나오지 않습니다. 가역 솔버(reversible solver)는 각 스텝이 대수적으로 정확히 되돌려지도록 설계해 이 두 번째 오차를 없애지만 반올림 오차 증폭은 여전하므로 강성 벡터장에서는 체크포인팅이 더 안전합니다(:citet:`Kidger.2022` 5장에서 둘을 비교합니다).

<!--en:6153f544-->
가능도만으로 훈련된 흐름은 적분 비용이 저렴할 이유가 없습니다. 가능도는 각 점이 도중에 어떤 길을 거쳤는지가 아니라 어디에 도착했는지에만 의존하기 때문입니다. 그래서 :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` 의 연구에서는 훈련 중 운동 에너지 $\int\mathbb{E}\|\mathbf f_{\boldsymbol\theta}\|^2\,dt$ 에 페널티를 매깁니다. 고정된 양 끝점 사이에서 등속 직선 경로가 최소 운동 에너지를 가지므로 페널티가 경로를 곧게 펴 주어 솔버가 소수 스텝만으로 주파할 수 있게 됩니다. 플로 매칭은 곧은 회귀 타깃과 잡음–데이터 재짝짓기를 통해 같은 목표를 추구합니다(:numref:`sec_mdl-ot-connection`).

<!--en:b9a0c8c8-->
### 잠재 미분방정식과 제어 미분방정식

<!--en:2a366507-->
이 장의 모델들은 초기 상태를 최종 상태로 사상합니다. 반면 환자 의무기록 같은 시계열은 불규칙한 시각에 도착하므로 관측이 들어올 때마다 반영해야 합니다. 잠재 ODE(latent ODE) :cite:`Rubanova.Chen.Duvenaud.2019` 는 절반만 해냅니다. 관측들을 단일 초기 상태로 인코딩한 뒤 원하는 시각 집합에서 궤적을 디코딩하므로 나중에 도착한 관측이 진로를 바꾸지 못합니다.

<!--en:91cbfb6c-->
신경망 제어 미분방정식(neural CDE) :cite:`Kidger.Morrill.Foster.ea.2020` 은 모든 관측이 작용하게 합니다. 행렬값 $\mathbf f_{\boldsymbol\theta}$ 를 써서 보간된 데이터 경로 $\mathbf X_t$ 자체로 상태를 구동합니다: $d\mathbf z=\mathbf f_{\boldsymbol\theta}(\mathbf z)\,d\mathbf X_t$. 브라운 경로 자리에 데이터가 들어간 SDE 꼴이지만 보간 경로가 매끄러워 통상 적분으로 정의되며, 오일러 스텝 $\mathbf z_{n+1}=\mathbf z_n+\mathbf f_{\boldsymbol\theta}(\mathbf z_n)(\mathbf X_{n+1}-\mathbf X_n)$ 은 데이터 증분을 읽는 순환 신경망이 됩니다.

<!--en:5a42a7b9-->
### 상호작용 입자계로서의 트랜스포머

<!--en:80d6cc3a-->
잔차 신경망이 오일러 스텝들로 단일 상태를 옮긴다면(:numref:`sec_mdl-neural-odes`), 트랜스포머는 시퀀스의 모든 토큰을 한꺼번에 옮기며 어텐션이 각 토큰의 속도를 다른 토큰들의 위치에 의존하게 만듭니다. 토큰들이 서로 상호작용하는 입자들인 셈입니다. :citet:`Geshkovski.Letrouit.Polyanskiy.ea.2023` 의 연구에서는 층 정규화가 모든 토큰을 단위구면 위에 묶어 두는 이상화 모델을 분석해 깊이가 깊어질수록 토큰들이 군집으로 모임을 보입니다. 이 장과의 유일한 차이는 벡터장이 자신이 옮기는 밀도 자체에 의존하여 연속 방정식이 더 이상 밀도에 대해 선형이 아니라는 점입니다.

<!--en:1842496b-->
## 잡음

<!--en:30de2a42-->
### Wasserstein 그레이디언트 흐름

<!--en:e36d2003-->
그레이디언트 흐름 위의 점은 손실 내리막을 내려갑니다(:numref:`sec_mdl-gd-as-solver`). 확산 과정의 밀도 역시 포커–플랑크 방정식에 따라 결정론적으로 움직이는데 과연 무언가의 내리막을 내려가는 것일까요? 드리프트가 그레이디언트 $\mathbf f=-\nabla V$ 이고 $g$ 가 상수일 때 그렇습니다. 밀도는 자유 에너지 $\mathcal F(p)=\int Vp\,d\mathbf x+\tfrac{g^2}2\int p\log p\,d\mathbf x$ 를 따라 내려갑니다. 첫째 항은 평균 위치 에너지로 모든 질량이 $V$ 바닥에 모일 때 최소이고, 둘째 항은 음의 엔트로피로 질량이 넓게 퍼질 때 최소입니다. 드리프트가 첫째 항을, 잡음이 둘째 항을 섬기며 둘은 $e^{-2V/g^2}$ 에 비례하는 정상 밀도에서 균형을 이룹니다.

<!--en:ae635dea-->
최급강하 방향은 거리를 어떻게 재느냐에 달려 있으며 여기서 두 밀도 사이의 거리는 한 밀도를 다른 밀도로 수송하는 비용을 재는 Wasserstein-2 거리여야 합니다. :numref:`sec_mdl-gd-as-solver` 의 후진 오일러 스텝이 거리가 개입하는 지점을 보여 줍니다. 볼록 손실에서 후진 오일러는 $\mathcal L(\mathbf x)+\tfrac1{2\eta}\|\mathbf x-\mathbf x_k\|^2$ 을 최소화합니다. JKO 기법 :cite:`Jordan.Kinderlehrer.Otto.1998` 은 점 자리에 밀도를, 제곱 거리 자리에 수송 비용을 넣은 스텝 $p_{k+1}=\arg\min_p\,\mathcal F(p)+\tfrac1{2\eta}W_2^2(p,p_k)$ 이며 $\eta\to0$ 일 때 포커–플랑크 방정식의 해로 수렴합니다.

<!--en:b007d2c8-->
꼭 기억해 둘 사례는 랑주뱅 동역학입니다. 드리프트는 타깃 스코어의 절반이고 잡음은 $g=1$ 입니다(:numref:`sec_mdl-langevin-sampling`). 구름 밀도 $p$ 와 구별하기 위해 타깃을 $p_\infty$ 라 쓰면 $V=-\tfrac12\log p_\infty$ 이고 자유 에너지는 $\tfrac12D_{\textrm{KL}}(p\,\|\,p_\infty)$ 가 됩니다. 즉 랑주뱅 입자 구름은 수송으로 거리를 재는 공간에서 타깃까지의 KL 발산 위에 경사 하강법을 실행합니다. 연속 방정식부터 Benamou–Brenier :cite:`Benamou.Brenier.2000` 에 이르기까지 이 장 내내 수송이 거듭 등장한 까닭이 바로 여기에 있습니다.

<!--en:00509409-->
### 물리적 잡음과 Wong–Zakai 정리

<!--en:ce3236a7-->
:numref:`sec_mdl-ito-integral` 에서는 왼쪽 끝점으로 이토 적분을 정의하면서 통상 연쇄 법칙을 지키는 중점 규칙이 스트라토노비치 적분을 정의한다고 언급했습니다. 물리계의 잡음을 기술하는 쪽은 둘 중 어느 것일까요? 실제 물리계의 잡음은 브라운 경로가 아니라 짧은 기억과 매끄러운 경로를 가지며 매끄러운 경로에서는 통상 적분 단 하나만 존재합니다. :citet:`Wong.Zakai.1965` 의 연구에서는 그러한 매끄러운 잡음 경로들이 브라운 경로에 다가갈 때 통상 미분방정식의 해들이 스트라토노비치 해로 수렴함을 증명했습니다. 1차원에서 $dX=f\,dt+g\,dW$ 의 스트라토노비치 해석은 드리프트가 $f+\tfrac12g\,\partial_xg$ 인 이토 방정식과 같습니다.

<!--en:c76997b9-->
확산 모델의 가산 잡음에서는 두 해석이 일치하지만 승산 잡음에서는 달라지며 이 정리가 선택 기준을 줍니다. 매끄러운 물리적 잡음을 이상화한 방정식은 스트라토노비치로 읽고, 계수가 자신과 곱해질 미래 증분을 볼 수 없는 이산 시간 유래 모델(확률적 경사 하강법의 한 스텝이 대표적)은 이토로 읽습니다.

<!--en:5ec6a72e-->
### SDE로서의 확률적 경사 하강법

<!--en:980ad8bf-->
경사 하강법이 그레이디언트 흐름 위의 전진 오일러라면(:numref:`sec_mdl-gd-as-solver`), 확률적 경사 하강법(SGD)은 무엇의 이산화일까요? 미니배치 그레이디언트는 전체 그레이디언트에 배치 크기 $B$ 에 따라 $1/B$ 로 줄어드는 공분산 $\boldsymbol\Sigma$ 의 잡음을 더한 값입니다. :citet:`Li.Tai.E.2017` 의 연구에서는 SDE $d\boldsymbol\theta=-\nabla\mathcal L\,dt+\sqrt{\eta}\,\boldsymbol\Sigma^{1/2}d\mathbf W$ 를 제안합니다. 길이 $\eta$ 인 오일러–마루야마 스텝을 밟으면 잡음 계수에 또 하나의 $\sqrt\eta$ 가 곱해져 학습률 $\eta$ 인 SGD 한 스텝이 정확히 재현됩니다.

<!--en:8af7bb48-->
따라서 학습률은 스텝 길이로 한 번, 잡음 진폭 안에서 또 한 번 등장합니다. 모든 곳에서 $\boldsymbol\Sigma$ 가 항등 행렬의 상수 배수 $c\,\mathbf I$ 라면 $V=\mathcal L$, $g^2=\eta c$ 로 위 자유 에너지가 적용되어 손실에 맞서 엔트로피에 가중치를 주므로 학습률이 곧 온도 역할을 합니다. 이차 손실 위에서 반복점들은 분산이 비율 $\eta/B$ 에 비례하는 OU 과정(:numref:`sec_mdl-ornstein-uhlenbeck`) 정상 가우스 분포에 안착하며, :citet:`Mandt.Hoffman.Blei.2017` 의 연구에서는 이를 이용해 SGD를 근사 사후 분포 샘플러로 활용합니다(단, 작은 학습률과 거의 가우스인 그레이디언트 잡음을 가정하며 실전에서는 두 가정 모두 깨질 수 있습니다).

<!--en:a5f93a21-->
### 신경망 확률미분방정식

<!--en:e056f93e-->
학습되는 모델 자체가 학습된 드리프트와 학습된 잡음 진폭 $g$ 를 갖는 SDE일 때 수반 방정식은 어떻게 될까요? 난수 시드로부터 저장하거나 재생성한 똑같은 브라운 경로로 구동되는 역방향 SDE가 됩니다 :cite:`Li.Wong.Chen.ea.2020`. 손실 역시 바뀝니다. 출력이 무작위이므로 끝점 하나를 타깃 하나와 직접 비교할 수 없으며, 전체 경로 법칙들 사이의 발산이나 판별자 신경망이 훈련 신호를 맡습니다 :cite:`Kidger.2022`.

<!--en:b376600f-->
기르사노프 정리(Girsanov's theorem) :cite:`Oksendal.2003` 는 똑같은 $g$ 와 서로 다른 드리프트 $\mathbf f$, $\mathbf f'$ 를 갖는 두 과정 사이의 경로 법칙 KL 발산을 닫힌 형태로 줍니다. 초기 분포 간 KL 발산에 첫 과정 경로들에 대한 기댓값 $\tfrac12\int\mathbb{E}\|\mathbf f-\mathbf f'\|^2/g^2\,dt$ 를 더한 값입니다. $g$ 가 같아야 한다는 조건은 뺄 수 없습니다. $g$ 가 다른 두 과정은 경로 단 하나의 이차 변분(:numref:`sec_mdl-quadratic-variation`)만 보아도 즉시 구별되므로 경로 법칙 간 KL 발산이 무한대가 됩니다.

<!--en:68bbb405-->
:numref:`subsec_mdl-f-div-data-processing` 의 데이터 처리 부등식에 의해 끝점 분포들의 차이는 경로 전체 분포들의 차이를 넘지 못합니다. 따라서 확산 모델의 정확한 역방향 드리프트와 학습된 역방향 드리프트에 기르사노프 공식을 적용하면 :numref:`sec_mdl-score-matching-diffusion-flow` 의 :exref:`ex_mdl-score-matching-diffusion-flow-likelihood-bound` 에서 경로 법칙 없이 유도했던 가능도 상한이 바로 얻어집니다.

<!--en:88b03294-->
## 학습된 생성기

<!--en:08b536d0-->
이 방향으로 이어지는 후속 내용 대부분은 :numref:`chap_diffusion` 에서 다룹니다. 예측 타깃, 손실 가중치, 스케줄은 신호 대비 잡음비의 로그(:numref:`sec_mdl-ddim-guidance` 표기로는 $-2\log\bar\sigma_t$)로 선택지들을 정돈하는 :numref:`sec_diffusion-design-space` 에 있고 :cite:`Kingma.Salimans.Poole.ea.2021`, 단일 또는 소수 스텝 생성은 :numref:`sec_diffusion-few-step` 에 있습니다. 네 가지 주제는 두 장 너머에 놓여 있습니다.

<!--en:941c0c9a-->
### 슬라이스 스코어 매칭

<!--en:b796e83f-->
:numref:`sec_mdl-score-matching` 에서는 대각합 계산 비용 때문에 암묵적 스코어 매칭을 제쳐 두면서 무작위 방향당 벡터–야코비 곱 한 번을 쓰는 Hutchinson 추정량을 탈출구로 잠깐 언급했습니다. 그 추정량으로 훈련하는 기법이 슬라이스 스코어 매칭(sliced score matching)입니다 :cite:`Song.Garg.Shi.ea.2019`. 잡음 수준을 고를 필요 없이 원래 데이터 자체의 스코어를 배웁니다. 다만 확산 모델에는 이 장점이 소용없는데, 모든 수준의 잡음 섞인 데이터 스코어가 꼭 필요하고 디노이징 스코어 매칭이 대각합 없이 이를 공급해 주기 때문에 디노이징 방식이 표준으로 자리 잡았습니다.

<!--en:dd71487c-->
### 스코어 오차와 샘플링 오차

<!--en:c5634f2d-->
이 장의 거의 모든 샘플러는 정확한 스코어 위에서 실행되었지만 훈련된 스코어는 어디서도 정확하지 않습니다. 얼마나 좋아야 충분할까요? 평균적으로만 좋으면 충분합니다. :citet:`Chen.Chewi.Li.ea.2023` 의 연구에서는 데이터와 이산화된 역시간 SDE 출력 사이의 전변동 거리를 이미 이 장에서 각각 만났던 세 항의 합으로 상한 잡습니다. 샘플러가 출발하는 가우스 분포와 $p_T$ 사이의 거리는 $e^{-T}$ 처럼 감쇠하고 이산화 오차는 차원에 비례해 커지며 스텝 크기에 따라 줄어듭니다(:numref:`sec_mdl-time-reversal` 에서 둘 다 측정했습니다). 셋째 항은 잡음 섞인 데이터 아래 스코어의 제곱근 평균 제곱 오차, 곧 디노이징 손실이 바닥선 위에서 재는 바로 그 양입니다. 정리는 그 밖에 아무것도 개입하지 않음을 보증하며 요구하는 가정도 데이터의 유한 이차 모멘트와 잡음 밀도 스코어들의 립시츠 성질뿐입니다. 단봉성 가정이 전혀 없으므로 :numref:`sec_mdl-langevin-sampling` 에서 랑주뱅 동역학을 패배시켰던 2모드 분포도 그대로 포괄됩니다.

<!--en:77190567-->
### 슈뢰딩거 다리와 엔트로피 수송

<!--en:14cbdb7b-->
1931년 슈뢰딩거는 입자들에 관한 질문을 하나 던졌습니다. 자유롭게 확산하는 구름을 지금 한 모양으로 관측했다가 나중에 확률적으로 희박한 다른 모양으로 관측했다면, 구름이 거기까지 갔을 가장 그럴듯한 경로 법칙은 무엇일까요? 독립 입자들로 이루어진 큰 구름이 자유 확산이 아닌 다른 경로 법칙을 따르는 모습이 관측될 확률은 자유 확산으로부터 그 법칙까지의 KL 발산 비율로 지수적으로 떨어집니다. 따라서 답은 주어진 두 주변 분포를 맞추는 경로 법칙들 가운데 자유 확산에 KL 발산으로 가장 가까운 법칙이며 이를 *슈뢰딩거 다리*(Schrödinger bridge)라 부릅니다.

<!--en:636411c2-->
:numref:`sec_mdl-ot-connection` 의 미니배치 짝짓기와 나란히 놓아 보십시오. 미니배치 짝짓기는 각 배치 위의 정확한 일대일 할당이고 훈련하는 생성기는 ODE입니다. 반면 슈뢰딩거 다리는 :numref:`subsec_mdl-sinkhorn` 의 싱크혼(Sinkhorn) 반복으로 계산하는 엔트로피 정칙화 최적 수송 계획 :cite:`Cuturi.2013,Peyre.Cuturi.2019` 으로 양 끝을 짝짓고 생성기는 SDE입니다(자유 확산 잡음이 0으로 줄어들면 최적 수송 계획으로 수렴합니다).

<!--en:309ef511-->
확산 모델과 나란히 놓으면 슈뢰딩거 다리가 더 어려운 문제입니다. 확산 모델은 순방향 과정을 고정하고 역방향만 배우며 사전 분포에도 근사적으로만 닿습니다. 반면 다리는 유한 시간 안에 임의의 두 분포 법칙을 정확히 잇기 때문에 양방향을 모두 배워야 합니다. :citet:`DeBortoli.Thornton.Heng.ea.2021` 의 연구에서는 순방향과 역방향 확산을 번갈아 적합하며 첫 라운드가 곧 통상 확산 모델 훈련입니다. 한편 :citet:`Albergo.Boffi.VandenEijnden.2023` 의 연구에서는 다리 문제를 풀지 않고도 ODE와 SDE 두 종류의 생성기에 모두 도달합니다. 임의의 두 분포 표본 $\mathbf x_0$ 및 $\mathbf x_1$ 과 독립 가우스 변수 $\mathbf w$ 에 대해 양 끝에서 $c_t$ 가 0이 되는 경로 $a_t\mathbf x_0+b_t\mathbf x_1+c_t\mathbf w$ 는 ODE나 SDE 가족으로 생성할 수 있는 주변 분포를 갖습니다(:numref:`sec_mdl-flow-matching-transport` 의 :exref:`ex_mdl-score-matching-diffusion-flow-stochastic-interpolants` 참조).

<!--en:ea666aec-->
### 곧은 결합과 최적 결합

<!--en:c1e1db73-->
리플로가 더 이상 바꾸지 못하는 짝짓기는 교차하지 않는 곧은 경로들을 갖지만 2차원 이상에서는 최적이 아닐 수 있습니다. :numref:`sec_mdl-ot-connection` 의 예제는 가우스 구름의 각 점을 90도 회전점과 짝지어 교차 없이 $W_2^2=0$ 인 자리에서 비용 $4$ 를 치렀습니다. 그 짝짓기에는 있고 최적 짝짓기에는 없는 것이 바로 회전입니다. 최적 흐름의 속도장은 그레이디언트 벡터장인 반면 :cite:`Benamou.Brenier.2000` 원점 주위로 구름을 돌리는 벡터장은 그레이디언트가 아닙니다.

<!--en:9c6d535b-->
그래서 :citet:`Liu.2022` 의 연구에서는 속도장을 그레이디언트 $\nabla\phi_t$ 로 제한하면 이 제한된 리플로가 멈추는 고정점이 곧 최적 짝짓기라고 논합니다. 그러나 이 주장에는 추가 가정이 필요합니다. :citet:`Hertrich.Chambolle.Delon.2025` 의 연구에서는 이동 중인 구름이 매 시각 공간 전체를 덮을 때는 참임을 증명하는 한편 구름이 떨어진 조각들로 나뉠 때의 반례들을 제시합니다. 따라서 이 제약만으로는 오직 훈련만으로 최적 짝짓기를 어떻게 찾을 것인가라는 :numref:`sec_mdl-ot-connection` 의 열린 질문이 완전히 해결되지 않습니다.

<!--en:77fc72da-->
## 동역학 및 생성 흐름 일반 참고 자료

<!--en:d87a6a53-->
아래 참고 문헌을 펼치기 전에 한 가지 주의 사항을 일러 둡니다. MIT 강의 노트와 강좌, Flow Matching Guide, 그리고 두 플로 매칭 논문은 $0$ 의 잡음에서 $1$ 의 데이터로 시간을 흘려보내는 반면 이 장은 반대 방향으로 시간을 흘려보냅니다(:numref:`fig_mdl-dyn-time-conventions`).

<!--en:cd0bff15-->
**단행본 및 강의 노트**

<!--en:89d51682-->
- [Nonlinear Dynamics and Chaos — Steven Strogatz](https://www.stevenstrogatz.com/books/nonlinear-dynamics-and-chaos-with-applications-to-physics-biology-chemistry-and-engineering): :numref:`sec_mdl-odes-solvers` 의 주제인 흐름, 고정점, 안정성에 대한 기하학적 입문서입니다.

<!--en:a70411fb-->
- [On Neural Differential Equations — Patrick Kidger (2022)](https://arxiv.org/abs/2202.02435): 신경망 ODE, 제어 미분방정식, 확률미분방정식을 단행본 분량으로 다루며 :numref:`sec_mdl-neural-odes-cnf` 의 수반 기계장치 전체와 :numref:`sec_mdl-euler-runge-kutta` 솔버 선택 지침을 상세히 제시합니다.

<!--en:5157c74d-->
- [Applied Stochastic Differential Equations — Särkkä & Solin](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf): :numref:`sec_mdl-sdes` 및 :numref:`sec_mdl-fokker-planck-probability-flow` 의 내용과 직결되는 이토 미적분학, SDE, 포커–플랑크 방정식을 응용 관점에서 다루며 저자들이 전문 PDF를 공개하고 있습니다.

<!--en:bdd1055b-->
- [Stochastic Differential Equations: An Introduction with Applications — Bernt Øksendal](https://link.springer.com/book/10.1007/978-3-642-14394-6): :numref:`sec_mdl-sdes` 의 수학적 배경인 브라운 운동, 이토 적분, 해의 존재성 이론을 엄밀하게 다룬 표준 참고서입니다.

<!--en:cc2b7925-->
- [Numerical Solution of Stochastic Differential Equations — Kloeden & Platen](https://link.springer.com/book/10.1007/978-3-662-12616-5): :numref:`sec_mdl-sdes` 시뮬레이션 파트의 핵심 참고 문헌으로 오일러–마루야마, 밀스타인 및 고차 수치 기법과 강차수·약차수를 총망라합니다.

<!--en:21d945a4-->
- [An Introduction to Flow Matching and Diffusion Models (MIT 6.S184 lecture notes) — Holderrieth & Erives](https://diffusion.csail.mit.edu/docs/lecture-notes.pdf): SDE와 연속 방정식으로부터 확산 모델과 플로 매칭을 유도하는 완결된 강의 노트로 :numref:`sec_mdl-score-matching-diffusion-flow` 및 :numref:`sec_mdl-flow-matching-transport` 의 좋은 동반 자료입니다.

<!--en:e59c5bd6-->
**강좌 및 튜토리얼**

<!--en:296e4fea-->
- [MIT 6.S184: Generative AI with Stochastic Differential Equations](https://diffusion.csail.mit.edu/): :numref:`sec_mdl-fokker-planck-probability-flow` 에서 :numref:`sec_mdl-flow-matching-transport` 까지 이어지는 경로를 따라 제1원리부터 확산 모델을 구축하는 공개 라이선스 강의, 슬라이드, 실습 자료입니다.

<!--en:d927865f-->
- [Understanding Diffusion Models: A Unified Perspective — Calvin Luo (2022)](https://arxiv.org/abs/2208.11970): :numref:`sec_mdl-score-matching-diffusion-flow` 의 주제와 관련하여 확산 모델의 변분 관점과 스코어 기반 관점을 나란히 유도합니다.

<!--en:594ec7b6-->
- [Flow Matching Guide and Code — Lipman et al. (2024)](https://arxiv.org/abs/2412.06264): :numref:`sec_mdl-flow-matching-transport` 의 플로 매칭을 상세히 정리한 안내서로 PyTorch 라이브러리 [`facebookresearch/flow_matching`](https://github.com/facebookresearch/flow_matching)과 짝을 이룹니다.

<!--en:d63f4e40-->
**기초 논문**

<!--en:c066a683-->
- [Neural Ordinary Differential Equations — Chen et al. (NeurIPS 2018)](https://arxiv.org/abs/1806.07366): :numref:`sec_mdl-neural-odes-cnf` 에서처럼 신경망 동역학을 ODE로 매개변수화하고 수반 기법으로 훈련합니다.

<!--en:813c7ef8-->
- [Generative Modeling by Estimating Gradients of the Data Distribution — Song & Ermon (NeurIPS 2019)](https://arxiv.org/abs/1907.05600): :numref:`sec_mdl-score-matching-diffusion-flow` 의 디노이징 스코어 매칭과 어닐링된 랑주뱅 샘플링으로 스코어 기반 생성을 정립한 논문입니다.

<!--en:2265ceb8-->
- [Denoising Diffusion Probabilistic Models — Ho, Jain & Abbeel (NeurIPS 2020)](https://arxiv.org/abs/2006.11239): :numref:`sec_mdl-score-matching-diffusion-flow` 에서 이산화된 SDE로 해석한 이산 시간 DDPM 정식화입니다.

<!--en:cdc87fc5-->
- [Score-Based Generative Modeling through SDEs — Song et al. (ICLR 2021)](https://arxiv.org/abs/2011.13456): 스코어 매칭과 확산을 순방향·역방향 SDE로 통합하고 :numref:`sec_mdl-fokker-planck-probability-flow` 의 확률 흐름 ODE를 도입합니다.

<!--en:30f50e8f-->
- [Denoising Diffusion Implicit Models — Song, Meng & Ermon (ICLR 2021)](https://arxiv.org/abs/2010.02502): 훈련된 DDPM을 더 적은 스텝으로 재사용하는 :numref:`sec_mdl-score-matching-diffusion-flow` 의 결정론적 샘플러입니다.

<!--en:4f139db9-->
- [Flow Matching for Generative Modeling — Lipman et al. (ICLR 2023)](https://arxiv.org/abs/2210.02747): :numref:`sec_mdl-flow-matching-transport` 의 기법인 조건부 벡터장 회귀를 통한 시뮬레이션 없는 연속 흐름 훈련을 제안합니다.

<!--en:b2ee27b6-->
- [Flow Straight and Fast: Rectified Flow — Liu, Gong & Liu (ICLR 2023)](https://arxiv.org/abs/2209.03003): :numref:`sec_mdl-flow-matching-transport` 의 소수 스텝 샘플링을 위한 직선 보간 경로와 리플로를 소개합니다.

<!--en:959bee44-->
**블로그 및 시각 해설**

<!--en:47132f47-->
- [Generative Modeling by Estimating Gradients of the Data Distribution — Yang Song](https://yang-song.net/blog/2021/score/): 저자가 직접 그림과 함께 스코어 매칭, 랑주뱅 동역학, :numref:`sec_mdl-score-matching-diffusion-flow` 의 SDE 관점을 엮어 설명한 글입니다.

<!--en:15e13d3e-->
- [What are Diffusion Models? — Lilian Weng](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/): :numref:`sec_mdl-score-matching-diffusion-flow` 의 주제와 관련해 DDPM부터 스코어 SDE, 가이던스까지 아우르며 2024년까지 업데이트된 해설 글입니다.

<!--en:de445ead-->
- [Perspectives on Diffusion — Sander Dieleman](https://sander.ai/2023/07/20/perspectives.html): 확산 모델이 어떻게 동시에 디노이저이자 스코어 추정기, 역시간 SDE 솔버, 흐름이 되는지(:numref:`sec_mdl-score-velocity-dictionary` 의 사전) 명쾌하게 보여 줍니다.

<!--en:b5b5d4a7-->
- [The Annotated Diffusion Model — Hugging Face](https://huggingface.co/blog/annotated-diffusion): :numref:`sec_mdl-score-matching-diffusion-flow` 의 수학을 실행 가능한 코드와 한 줄씩 연결하는 DDPM PyTorch 구현 해설입니다.

<!--en:48a210aa-->
[토론](https://d2l.discourse.group/t/36870)
