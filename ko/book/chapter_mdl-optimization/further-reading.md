<!--en:7902ddfd-->
# 더 읽을거리

<!--en:02430e52-->
이 절은 이 장 너머의 주제들을 안내하며 모든 주제의 시급성이 같지는 않습니다. 신경망 훈련과 직접 맞닿아 있는 다섯 가지 주제—안정성의 경계, 반복해 평균, 보간 영역, 피셔 행렬, 안장점 기법—를 각 소제목의 맨 앞에 배치했습니다. 나머지 주제들은 고전 최적화와 수치해석에서 가져온 내용이며 마지막에는 일반 교과서, 강의, 개관 논문을 모았습니다(:numref:`sec_optimization-further-reading` 에서는 훈련의 실전 측면을 개관합니다). 책의 다른 어느 곳도 이 절에 의존하지 않으므로 관심 있는 부분만 골라 읽어도 좋습니다.

<!--en:7edc1d9b-->
## 경사 기법

<!--en:192ccab0-->
### 안정성의 경계에서의 자기 안정화

<!--en:15ea91fa-->
전체 배치 경사 하강법으로 신경망을 훈련하면 놀라운 현상이 벌어집니다. 손실의 첨예도(최대 헤세 고윳값)가 안정성 한계 $2/\eta$ 까지 올라간 뒤 발산하는 대신 그 바로 주위를 맴돕니다 :cite:`Cohen.Kaur.Li.ea.2021`. :numref:`subsec_mdl-edge-of-stability` 의 이차 모델은 첨예도가 $2/\eta$ 를 넘는 순간 왜 최상위 고유모드가 자라나는지 보여 줌으로써 이 거동의 전반부를 설명하지만, 순수 이차 모델은 끝없는 발산을 예측할 뿐 무엇이 첨예도를 다시 끌어내리는지는 설명하지 못합니다. :citet:`Damian.Nichani.Lee.2023` 에서는 테일러 전개에서 최상위 고유벡터 방향의 삼차 항 단 하나만 더 남김으로써 이 수수께끼를 풉니다. 그 방향을 따라 진동이 커지면 이 삼차 결합이 반복해를 첨예도 자체의 그레이디언트 반대 방향으로 밀어냅니다. 그 결과 첨예도가 다시 $2/\eta$ 아래로 내려가 진동이 잦아들고, 이어서 같은 주기가 되풀이됩니다. 삼차 항이 없다면 진동은 그저 제어되지 않은 채 커지기만 할 것입니다.

<!--en:949ee687-->
### 최적 다항식과 켤레 기울기법

<!--en:17086891-->
고윳값이 $[\mu, L]$ 에 놓이고 최소화점이 $\mathbf{0}$ 인 이차함수 $f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 를 최소화한다고 합시다. $k$ 번째 스텝이 그때까지 본 그레이디언트들의 생성 공간 안에 머무는 모든 1차 기법은 $p_k(0) = 1$ 을 만족하는 최대 $k$ 차 다항식 $p_k$ 에 대해 $\mathbf{x}_k = p_k(\mathbf{A})\mathbf{x}_0$ 형태의 반복해를 만듭니다. 이 관점에서 이차함수 위의 빠른 경사 기법을 설계하는 일은 구간 $[\mu, L]$ 전체에서 가능한 한 작아지는 다항식을 고르는 일과 동치입니다. 구간 전체에서 최댓값을 가장 작게 만드는 다항식은 스케일링된 체비쇼프 다항식이며, 그 정점 값은 헤비볼 모멘텀(:numref:`subsec_mdl-momentum-acceleration`)에서 등장했던 바로 그 수축 계수 $\rho = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ 에 대해 $2\rho^k/(1 + \rho^{2k}) \approx 2\rho^k$ 입니다. 차원 $d$ 가 $k$ 에 비해 클 때는 고윳값들이 구간 전체에 퍼질 수 있으므로 이 계열의 어떤 기법도 이 최악 속도를 앞설 수 없습니다. 켤레 기울기법(conjugate gradient method)은 실전에서 그보다도 더 뛰어난 성능을 발휘합니다. $\mu$ 나 $L$ 을 전혀 알 필요 없이 매 스텝 *실제* 행렬 $\mathbf{A}$ 와 시작점 $\mathbf{x}_0$ 에 대해 $f$ 를 최소화하는 다항식을 자동으로 찾아내며, 정확한 산술에서는 최대 $d$ 스텝 안에 종료됩니다. :citet:`Nocedal.Wright.2006`(5장)에서 표준 기법과 선조건화 변형을 모두 유도합니다.

<!--en:35b51398-->
### 준정부호 계획법으로 검증하는 수렴 속도

<!--en:085b6ec1-->
손으로 촘촘한 수렴 속도를 증명하는 일은 까다롭기로 유명합니다. :numref:`subsec_mdl-convergence-rates` 의 손 증명은 스텝당 수축 계수 $1 - \mu/L$ 을 얻었던 반면, 본문에서는 필요 스텝 수를 절반으로 줄이는 정확한 계수 $(1 - \mu/L)^2$ 을 인용했습니다. 그 더 촘촘한 상한은 *성능 추정*(performance estimation)이라 불리는 기법에서 나옵니다. 손으로 기발한 대수적 변형을 찾아 헤매는 대신, :citet:`Drori.Teboulle.2014` 에서는 모든 $L$-매끄러운 볼록 함수에 걸친 알고리즘의 최악 성능을 반복해들과 그레이디언트들의 그람 행렬(모든 쌍별 내적을 모은 표) 위에서의 최적화 문제로 정식화했습니다. 그 문제의 상한을 구하면 작은 준정부호 계획 문제(SDP)로 이어지며 그 쌍대 해가 문자 그대로 사람이 직접 검산할 수 있는 증명을 만들어 냅니다. :citet:`Taylor.Hendrickx.Glineur.2018` 에서도 바로 이 방법으로 제곱된 수축 계수를 얻습니다. 한편 제어 이론 관점을 취한 :citet:`Lessard.Recht.Packard.2016` 에서는 그레이디언트를 오직 $\mu$ 와 $L$ 로만 제약되는 선형 동역학계 내부의 미지 비선형성으로 보아 스텝 수와 무관하게 크기가 고정된 준정부호 계획 문제로 수렴 속도를 보증합니다. 놀랍게도 똑같은 도구가 반례도 찾아내는데, 헤비볼 기법이 수렴에 실패하는 함수(:numref:`subsec_mdl-momentum-acceleration`)를 발견한 비결이 바로 이것입니다.

<!--en:eaaf3ff2-->
## 확률적 및 적응적 기법

<!--en:3b625f59-->
### 고정 스텝에서의 반복해 평균

<!--en:34a54772-->
:numref:`subsec_mdl-stochastic-gradients` 에서 보았듯 고정 스텝 SGD는 스텝 크기 $\eta$ 에 비례하는 잡음 바닥에 안착합니다. 시간에 따라 $\eta$ 를 줄이면 그 바닥은 사라지지만 후반부 전진이 느려지고 스케줄이 튜닝에 민감해집니다. 반복해들을 평균하는 방식은 훨씬 깔끔한 돌파구를 열어 줍니다. 개별 반복해들은 최소점 주위를 계속 튕겨 다니더라도 이동 평균에서는 영평균 잡음이 서로 상쇄되기 때문입니다. :citet:`Polyak.Juditsky.1992` 에서는 $1/k$ 보다 느리게 감쇠하는 스텝 크기로 얻은 반복해들을 평균하면 점근적으로 최적인 공분산을 달성함을 보였습니다. 최소제곱법에 관해 :citet:`Bach.Moulines.2013` 에서는 한 걸음 더 나아가 *고정* 스텝 크기만으로도 이미 충분하여 강볼록성이 없더라도 $n$ 개의 예제 후에 평균 반복해가 $1/n$ 차수의 오차에 도달함을 증명했습니다.

<!--en:d7549745-->
### 보간 영역

<!--en:1535d3a4-->
고전적인 확률적 최적화는 최적점에서도 개별 훈련 예제들이 매개변수를 서로 상충하는 방향으로 잡아당겨 피할 수 없는 잡음 바닥을 만든다고 가정합니다. 현대의 과매개변수화된 신경망은 흔히 이와 전혀 다른 영역에서 작동합니다. 모델이 모든 훈련 예제를 정확히 적합하면 최소화점에서 모든 예제별 그레이디언트가 0이 됩니다. 그러면 잡음 바닥이 사라지고 강볼록 손실 위에서 고정 스텝 SGD가 별도의 분산 감소 기법 없이도 선형 수렴합니다(:numref:`sec_mdl-variance-reduction`). :citet:`Ma.Bassily.Belkin.2018` 에서는 최소제곱법에 대해 이 보간 영역을 분석하고 그 이상 미니배치를 키워도 더 이상 훈련이 빨라지지 않는 임계 배치 크기를 규명했는데, 흥미롭게도 그 임곗값은 그레이디언트 잡음이 아니라 전체 배치 곡률에 대한 예제별 곡률의 비율이 지배합니다. 그레이디언트 분산이 전체 그레이디언트 제곱 노름에 비례해 줄어드는 관련 조건인 *강한 성장 조건*(strong growth condition) 아래에서는 SGD를 가속하여 모멘텀 속도와 맞먹게 만들 수도 있습니다 :cite:`Vaswani.Bach.Schmidt.2019`.

<!--en:dda69add-->
### 피셔 행렬과 가우스–뉴턴 행렬

<!--en:a1e581a9-->
K-FAC(:numref:`subsec_mdl-preconditioning-ladder`) 같은 2차 근사 기법들은 기댓값에서 모델 자신의 예측 분포로부터 레이블을 추출하는 피셔 정보 행렬 $\mathbf{F} = \mathbb{E}[\nabla\log p\,\nabla\log p^\top]$ 을 근사하는 것을 목표로 삼습니다 :cite:`Amari.1998,Martens.Grosse.2015`. 소프트맥스 교차 엔트로피나 제곱 오차 같은 표준 손실에서는 $\mathbf{F}$ 가 가우스–뉴턴 행렬 $\mathbf{J}^\top\mathbf{H}_{\mathrm{out}}\mathbf{J}$(단, $\mathbf{H}_{\mathrm{out}}$ 은 신경망 출력에 대한 손실의 헤세 행렬)와 일치합니다. 더 일반적으로는 신경망 출력이 지수족 가능도(:numref:`sec_mdl-exponential-family`)의 자연 매개변수를 매개변수화할 때마다 이 항등식이 성립합니다. 실무에서 흔히 빠지는 함정은 모델에서 표집하는 대신 정답 데이터셋 레이블들에 걸쳐 같은 외적을 평균하는 *경험적* 피셔 행렬로 대체하는 것입니다. 계산이 더 저렴하고 코드베이스에서도 흔히 "Fisher"라는 이름이 붙지만, 일반적으로는 참 피셔 행렬과도 가우스–뉴턴 행렬과도 같지 않습니다 :cite:`Martens.2020`.

<!--en:afea960d-->
### 거울 하강법

<!--en:e4c6580f-->
AdaGrad의 계량 관점(:numref:`subsec_mdl-per-coordinate`)에서는 스텝 길이를 이차 유클리드 노름으로 측정했습니다. 이 기하학은 모든 방향이 동등해 보이는 $\mathbb{R}^d$ 같은 비제약 공간에는 잘 맞지만, 좌표들이 음이 아니어야 하고 합이 1이어야 해서 곱셈 형태 업데이트가 훨씬 자연스러운 확률 심플렉스 위에서는 어색합니다. 거울 하강법(mirror descent)은 경사 스텝의 근접 형태에 들어 있는 제곱 거리 $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ 을 브레그만 발산(Bregman divergence) $D_\phi(\mathbf{x}, \mathbf{y}) = \phi(\mathbf{x}) - \phi(\mathbf{y}) - \nabla\phi(\mathbf{y})^\top(\mathbf{x} - \mathbf{y})$ 로 대체함으로써 경사 하강법의 기하학을 공간에 맞춥니다 :cite:`Nemirovski.Yudin.1983,Beck.Teboulle.2003`. $\phi$ 로 음의 엔트로피를 택하면 업데이트가 지수화된 그레이디언트 규칙 $x_i \leftarrow x_i e^{-\eta g_i} / \sum_j x_j e^{-\eta g_j}$ 로 바뀝니다. 그레이디언트가 좌표별로 유계일 때 이 선택은 $d$ 차원 심플렉스 위에서 :numref:`subsec_mdl-per-coordinate` 에 정의된 후회(regret)를 사영 경사 하강법의 $\sqrt{d}$ 스케일링에서 훨씬 완만한 $\sqrt{\log d}$ 로 개선합니다.

<!--en:6cf784ca-->
## 제약 조건과 쌍대성

<!--en:ee84a291-->
### 안장점 기법

<!--en:4952e533-->
라그랑주 쌍대성(:numref:`subsec_mdl-strong-duality`)에서 만났던 안장점은 GAN 훈련(:numref:`sec_basic_gan`)을 비롯한 2인 게임의 균형점으로 직접 등장하기도 합니다. 안타깝게도 한 경기자에게는 경사 하강법을, 다른 경기자에게는 경사 상승법을 동시에 적용하는 순진한 전략은 형편없이 작동합니다. 단순한 쌍선형 게임 $xy$ 위에서조차 모든 양의 스텝 크기에 대해 안장점 바깥으로 나선을 그리며 발산합니다(:exref:`ex_mdl-lagrangian-duality-descent-ascent`). 외삽 그레이디언트(extragradient) 기법은 한 발 앞을 내다봄으로써 이 나선을 끊어 냅니다. 시험 스텝을 먼저 밟아 그 선행 지점에서 그레이디언트를 평가한 뒤 원래 반복해에서 그 그레이디언트를 적용하는 것입니다. 립시츠 그레이디언트를 갖는 볼록–오목 문제에서 평균 반복해는 $O(1/k)$ 속도로 수렴합니다 :cite:`Nemirovski.2004`. 낙관적(optimistic) 기법은 이전 스텝의 그레이디언트를 시험 그레이디언트의 저렴한 대리물로 재사용하여 절반의 그레이디언트 비용으로 비슷한 안정화 효과를 거두며, :citet:`Daskalakis.Ilyas.Syrgkanis.ea.2018` 에서는 이 아이디어를 성공적으로 적용해 GAN 훈련을 안정화했습니다.

<!--en:abb5d03e-->
### 문제 부류와 내부점 기법

<!--en:f31a59a4-->
:numref:`subsec_mdl-worked-duals` 에서 손으로 풀었던 쌍대 문제들은 이차 계획 문제(QP)로서 선형 계획법(LP), 이차 계획법(QP), 이차 원뿔 계획법(SOCP), 준정부호 계획법(SDP)으로 이어지는 표준 내포 볼록 최적화 위계 안에 자리합니다. 현대 내부점 기법(interior-point methods)은 이 모든 부류를 다항 시간 안에 높은 정확도로 풀어냅니다. 부등식 $g_i(\mathbf{x}) \le 0$ 을 직접 다루는 대신 매끄러운 로그 장벽 $-\tfrac1s\sum_i \log(-g_i(\mathbf{x}))$ 를 목적 함수에 더하고 $s$ 가 커짐에 따라 비제약 최소화점들을 추적하여 경계를 향한 *중심 경로*(central path)를 그립니다. 이 경로 위의 매 지점에서 양 $-1/(s\,g_i(\mathbf{x}))$ 들은 자동으로 쌍대 실행 가능한 승수를 이루어 $m$ 개의 제약 조건에 대해 $m/s$ 의 쌍대성 간격을 보증합니다. 이는 :numref:`sec_mdl-lagrangian-duality` 에서 손으로 구축했던 최적성 인증서의 자동화 버전에 해당합니다 :cite:`Boyd.Vandenberghe.2004,Nesterov.2018`.

<!--en:26a2b22f-->
### 연산자 분할과 ADMM

<!--en:e35817f6-->
:numref:`subsec_mdl-proximal-operators` 의 근접 경사 스텝은 매끄러운 손실에 단순한 비매끄러운 페널티 하나가 더해진 문제를 다룹니다. 반면 많은 구조적 문제는 두 항 모두 볼록이고 비매끄러울 수 있는 합성 형태 $\min_{\mathbf{x}} f(\mathbf{x}) + h(\mathbf{A}\mathbf{x})$ 를 가지며 그 Fenchel 쌍대 문제는 $\max_{\mathbf{y}} -f^*(-\mathbf{A}^\top\mathbf{y}) - h^*(\mathbf{y})$ 입니다 :cite:`Rockafellar.1970`. 두 항을 분리해 각각 독립적으로 다루기 위해 보조 변수 $\mathbf{z} = \mathbf{A}\mathbf{x}$ 를 도입하고 라그랑주 함수에 이차 페널티 $\tfrac{\tau}{2}\|\mathbf{A}\mathbf{x} - \mathbf{z}\|^2$ 을 더합니다. 먼저 $\mathbf{x}$ 에 대해 최소화하고, 이어서 $\mathbf{z}$ 에 대해 최소화한 뒤($h$ 에 대한 근접 스텝으로 축약됨), 마지막으로 $\mathbf{y}$ 에 대해 쌍대 상승 스텝을 밟으면 모든 $\tau > 0$ 에서 수렴하는 교대 방향 승수법(ADMM)을 얻습니다. :citet:`Boyd.Parikh.Chu.ea.2011` 에서는 이 분할이 어떻게 대규모 최적화 문제를 여러 기계에 자연스럽게 분산시키는지 보이며, :citet:`Parikh.Boyd.2014` 에서는 흔히 쓰이는 정칙화기들과 제약 조건들에 대한 닫힌 형태 근접 연산자 목록을 정리해 제공합니다.

<!--en:a5d96aa1-->
### Frank–Wolfe 기법

<!--en:023bffd4-->
사영 경사 하강법은 매 반복마다 제약 집합 위로 사영해야 합니다. 상자나 $\ell_2$ 공에서는 사영이 아주 쉽지만, 핵 노름 공(특잇값 합이 주어진 상한 이하인 행렬들의 집합) 위에서는 사영 한 번에 전체 SVD 비용이 듭니다. Frank–Wolfe 기법 :cite:`Frank.Wolfe.1956` 은 그 대신 제약 집합 위에서 목적 함수의 선형 근사를 최소화함으로써 사영을 아예 피합니다. 즉 $\mathbf{s}_k = \operatorname{argmin}_{\mathbf{s} \in C} \nabla f(\mathbf{x}_k)^\top\mathbf{s}$ 를 찾고 스텝 크기 $\gamma_k = 2/(k + 2)$ 로 볼록 결합 $\mathbf{x}_{k+1} = (1 - \gamma_k)\mathbf{x}_k + \gamma_k\mathbf{s}_k$ 을 취합니다. 핵 노름 공 위에서 이 선형 부분문제는 그레이디언트의 최상위 특이 벡터 쌍만 있으면 풀리고, 확률 심플렉스 위에서는 가장 작은 단일 좌표를 찾는 일로 축약됩니다. 지름이 $D$ 인 집합 위에서 이 기법은 $O(LD^2/k)$ 속도로 수렴하며, 덤으로 매 스텝 추가 연산 없이도 양 $\nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{s}_k)$ 이 $f(\mathbf{x}_k) - f^\star$ 의 상한을 제공해 줍니다 :cite:`Jaggi.2013`.

<!--en:a567f2b2-->
## 부동 소수점

<!--en:ae19a077-->
### 확률적 반올림 오차 분석

<!--en:0c9c491c-->
:numref:`subsec_mdl-catastrophic-cancellation` 의 최악 합산 오차 상한은 $n$ 개의 항을 순서대로 더할 때 $nu$ 로 선형 증가하지만, 실전에서 측정되는 반올림 오차는 대개 그보다 훨씬 작습니다. 최악 분석은 모든 단일 반올림 오차가 똑같은 적대적 방향으로 민다고 가정하기 때문입니다. :citet:`Higham.Mary.2019` 에서는 그 대신 개별 반올림 오차들을 독립적인 영평균 확률 변수로 모델링하여 실험에서 흔히 관찰되는 무작위 행보 상쇄와 부합하는 $\sqrt{n}\,u$ 차수의 높은 확률 상한을 증명합니다. 그 못지않게 중요한 점으로 이 분석은 낙관적인 $\sqrt{n}\,u$ 거동이 언제 깨지는지도 명확히 밝혀 줍니다. 바로 해당 소절에서 $0.1$ 을 $10^7$ 번 더한 합처럼 긴 구간 동안 덧셈들이 모두 같은 방향으로 반올림되어 반올림 오차들이 강하게 상관될 때입니다.

<!--en:8f03209a-->
### 성장 인자와 반복 정제

<!--en:9bbef36c-->
:numref:`subsec_mdl-conditioning-revisited` 에서는 부분 피벗팅을 곁들인 LU 분해가 실무에서 후방 안정적이라고 언급했습니다. 엄밀히 말하면 그 후방 오차는 $n$ 의 저차 다항식에 $\rho_n u$ 를 곱한 값으로 상한 지어지며, 여기서 *성장 인자*(growth factor) $\rho_n$ 은 소거 도중 생성된 가장 큰 중간 원소 대 $\mathbf{A}$ 의 가장 큰 원소의 비율을 측정합니다. 최악의 경우 Wilkinson의 유명한 병리적 행렬은 $\rho_n$ 을 $2^{n-1}$ 까지 끌어올립니다. 그럼에도 실제 계산에서 마주치는 거의 모든 행렬에서는 $\rho_n$ 이 완만하게 유지되며, 철통같은 보장이 필요하다면 대략 두 배의 산술 연산 비용을 들여 QR 분해로 지수 성장을 완전히 제거할 수 있습니다 :cite:`Higham.2002,Trefethen.Bau.1997`. 모든 곳에서 배정밀도 비용을 치르지 않고도 높은 정확도를 복원하기 위해 혼합 정밀도 반복 정제(iterative refinement)는 fp32로 저렴하게 $\mathbf{A}$ 를 분해하고 fp64로 잔차를 평가한 뒤 저정밀도 인자들을 사용해 보정량을 풉니다(:numref:`sec_mdl-numerical-stability-conditioning` 의 마지막 연습 문제에서 이 기본 루프가 멈추기 전까지 $\mathbf{A}$ 의 조건수가 얼마나 나빠질 수 있는지 규명합니다). 저정밀도 인자들을 일반 선형 연립방정식의 반복 솔버인 GMRES 내부의 선조건자로 대신 사용하면 훨씬 더 심각한 불량 조건 행렬까지 혼합 정밀도 정제를 밀어붙일 수 있습니다 :cite:`Carson.Higham.2018`.

<!--en:06ac78b6-->
## 일반 최적화 참고 자료

<!--en:f3e47eb0-->
**도서**

<!--en:416818bc-->
- [Convex Optimization — Boyd & Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/): 볼록 집합과 볼록 함수, 쌍대성, 내부점 기법을 다루며 무료 [PDF](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)를 제공합니다(:numref:`sec_mdl-convexity`, :numref:`sec_mdl-constrained-optimization-duality`, :numref:`sec_mdl-lagrangian-duality` 의 표준 참고서).

<!--en:3bf8eea1-->
- [Numerical Optimization — Nocedal & Wright (2nd ed., Springer)](https://doi.org/10.1007/978-0-387-40065-5): 직선 탐색, 신뢰 영역, 준뉴턴 및 켤레 기울기법, 제약 최적화를 :numref:`sec_mdl-gradient-based-optimization`, :numref:`sec_mdl-curvature-methods`, :numref:`sec_mdl-constrained-optimization-duality` 보다 깊이 있게 다룹니다.

<!--en:520d06d2-->
- [Lectures on Convex Optimization — Nesterov (2nd ed., Springer)](https://doi.org/10.1007/978-3-319-91578-4): 복잡도 하한과 가속 1차 기법을 다루며 :numref:`sec_mdl-gradient-based-optimization` 및 :numref:`sec_mdl-convexity` 에서 인용한 일반 증명을 수록하고 있습니다.

<!--en:27dd5000-->
- [Optimization for Data Analysis — Wright & Recht (Cambridge, 2022)](https://www.cambridge.org/core/books/optimization-for-data-analysis/C02C3708905D236AA354D1CE1739A6A2): 데이터 분석을 위한 경사, 가속, 확률적, 좌표 기법을 다루며 :numref:`sec_mdl-gradient-based-optimization` 부터 :numref:`sec_mdl-adaptive-stochastic-methods` 까지의 좋은 동반서입니다.

<!--en:59b32a2b-->
- [Accuracy and Stability of Numerical Algorithms — Higham (2nd ed., SIAM)](https://doi.org/10.1137/1.9780898718027): 반올림 오차 분석, 합산, 선형 연립방정식과 최소제곱법의 조건수를 다룹니다(:numref:`sec_mdl-numerical-stability-conditioning`).

<!--en:83560036-->
- [Mathematics for Machine Learning — Deisenroth, Faisal & Ong](https://mml-book.github.io/): 경사 하강법, 제약 최적화, 볼록성에 관한 무료 완결 장을 제공합니다.

<!--en:b3edb95b-->
**강의 및 영상 자료**

<!--en:f47090d9-->
- [Stanford EE364a: Convex Optimization I — Boyd](https://web.stanford.edu/class/ee364a/): Boyd & Vandenberghe 교재의 슬라이드, 과제, 소프트웨어와 [2023년 강의 영상](https://www.youtube.com/playlist?list=PLoROMvodv4rMJqxxviPa4AmDClvcbHi6h)을 제공합니다(:numref:`sec_mdl-convexity`, :numref:`sec_mdl-lagrangian-duality`).

<!--en:f78d1b4d-->
- [CMU 10-725: Convex Optimization — Tibshirani](https://www.stat.cmu.edu/~ryantibs/convexopt/): 부분 그레이디언트, 근접 및 확률적 기법, 쌍대성, ADMM에 관한 기계 학습 중심 슬라이드와 강의록 및 [2016년 가을 학기 강의 영상](https://www.youtube.com/playlist?list=PLjbUi5mgii6AVdvImLB9-Hako68p9MpIC)을 제공합니다(:numref:`sec_mdl-stochastic-gradient-methods`, :numref:`sec_mdl-constrained-optimization-duality`, :numref:`sec_mdl-lagrangian-duality`).

<!--en:ec1d8b8a-->
**튜토리얼, 강의 노트 및 개관 논문**

<!--en:acdfd421-->
- [Why Momentum Really Works — Goh (Distill)](https://distill.pub/2017/momentum/): 볼록 이차함수 위에서의 모멘텀을 대화형 그림으로 보여 줍니다(:numref:`subsec_mdl-momentum-acceleration`).

<!--en:698eab79-->
- [Optimization Methods for Large-Scale Machine Learning — Bottou, Curtis & Nocedal](https://arxiv.org/abs/1606.04838): 대규모 학습을 위한 확률적 경사 기법의 이론을 체계적으로 정리합니다(:numref:`sec_mdl-stochastic-gradient-methods`).

<!--en:444c6f03-->
- [An overview of gradient descent optimization algorithms — Ruder](https://www.ruder.io/optimizing-gradient-descent/): 모멘텀, 네스테로프 가속, AdaGrad, RMSProp, Adam을 나란히 비교합니다(:numref:`sec_mdl-adaptive-stochastic-methods`).

<!--en:8f9c5162-->
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic — Goldberg](https://doi.org/10.1145/103162.103163): IEEE 부동 소수점 형식, 반올림, 상쇄 오차를 다룹니다(:numref:`sec_mdl-numerical-stability-conditioning`).

<!--en:1370a5e9-->
- [Optimization (Chapter 5), Patterns, Predictions, and Actions — Hardt & Recht](https://mlstory.org/optimization.html): 지도 학습에서의 최적화를 간결하게 설명합니다(:numref:`sec_mdl-gradient-based-optimization`, :numref:`sec_mdl-stochastic-gradient-methods`).

<!--en:cce82a9e-->
[토론](https://d2l.discourse.group/t/36861)
