<!--en:e68f4615-->
# 최적 제어, LQR 및 모델 예측 제어

<!--en:25f0563b-->
동적 계획법(:numref:`sec_valueiter`)은 모든 칸에서 벨만 최적 방정식이 성립할 때까지 16개 상태 가치 테이블을 스윕하여 미끄러운 호수를 풀었고, Q-러닝부터 행동 복제에 이르는 이후의 모든 방법도 상태마다 테이블 한 행씩을 유지했습니다. 그런데 :numref:`sec_mdp` 의 차량처럼 상태가 위치, 각도, 속도들로 이루어진 연속 벡터 $\mathbf{x}_t \in \mathbb{R}^d$ 이고 행동이 알려진 동역학 $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ 를 통해 작용하는 연속 제어 입력 $\mathbf{u}_t \in \mathbb{R}^m$ 일 때는 어떻게 될까요? 격자 방식은 규모가 커지면 작동하지 않습니다. $d$ 개 좌표를 각각 $100$ 개 구간으로만 나누어도 $100^d$ 개의 칸이 생기는데, 이것이 Bellman이 명명한 *차원의 저주*(curse of dimensionality)입니다 :cite:`BellmanDPBook`.

<!--en:2d9364b2-->
제어 이론은 :citet:`Kalman.1960` 의 대수적 관찰에서 출발하여 심층 강화 학습보다 훨씬 앞서 연속 상태 및 행동 공간에서 이 문제를 해결했습니다. 전이 동역학이 상태와 제어 입력에 대해 선형이고 1스텝 비용이 둘 모두에 대해 이차 형식이면, 벨만의 역방향 동적 계획법은 매 스텝 가치 함수의 이차 형식을 그대로 보존합니다. $100^d$ 개 원소의 테이블 대신 정확한 가치 함수 $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ 가 $d(d+1)/2$ 개의 독립적인 숫자를 지닌 $d \times d$ 대칭 행렬 $\mathbf{P}_t$ 하나로 매개변수화됩니다. 벨만 백업은 *Riccati 점화식*(Riccati recursion)으로 축약되고 최적 정책은 선형 상태 피드백 법칙 $\mathbf{u}_t^* = -\mathbf{K}_t \mathbf{x}_t$ 가 되며, 이것이 바로 *선형 이차 조절기*(Linear-Quadratic Regulator, LQR)입니다 :cite:`Kalman.1960,Anderson.Moore.2007`.

<!--en:347d1d6a-->
대부분의 물리계는 비선형이며 구동기(actuator)에는 포화 한계가 있습니다. 두 가지 아이디어가 LQR을 비선형 연속 제어로 확장하여 현대 궤적 최적화와 로봇 공학의 중추를 이룹니다 :cite:`Tedrake.2023,Bertsekas.2025`. 첫째, *반복적 LQR*(iterative LQR, iLQR) :cite:`Li.Todorov.2004` 은 후보 궤적 주위에서 비선형 동역학을 선형화하고 비용을 이차 근사하는 과정을 반복하며, 역방향 패스에서 시변(time-varying) LQR 문제를 풀어 순방향 패스에서 궤적을 개선합니다. 둘째, *모델 예측 제어*(Model Predictive Control, MPC) :cite:`Rawlings.Mayne.Diehl.2017` 는 유한 시간 지평 궤적 최적화를 폐루프 정책으로 바꿉니다. 매 스텝 $t$ 마다 현재 측정 상태 $\mathbf{x}_t$ 에서 출발하는 이동 앞보기 구간(receding lookahead horizon)에 대해 제어 문제를 새로 풀어 오직 첫 번째 제어 입력 $\mathbf{u}_{t|t}^*$ 만 가한 뒤 스텝 $t+1$ 에서 다시 계획합니다. 이 절에서는 LQR, iLQR, 이동 구간 MPC를 전개하며 국소 선형 피드백만으로 충분한 영역과 비선형 에너지 펌핑이 필요한 영역을 확인하고, MPC가 :numref:`sec_model_based` 의 학습된 신경망 동역학 기반 계획의 토대가 되는 방식을 살펴봅니다.

<!--en:ad8ea4d7-->
## 선형 이차 조절

<!--en:f01a288f-->
### 상태 공간 동역학과 이차 비용

<!--en:fc623c45-->
제어 표기법에서는 연속 상태를 $\mathbf{x}_t \in \mathbb{R}^d$ 로, 행동(또는 제어 입력)을 $\mathbf{u}_t \in \mathbb{R}^m$ 으로 적습니다. 강화 학습이 보상 $r(\mathbf{x}_t, \mathbf{u}_t)$ 를 최대화하는 반면 최적 제어는 단계 비용(stage cost) $c(\mathbf{x}_t, \mathbf{u}_t) = -r(\mathbf{x}_t, \mathbf{u}_t)$ 를 최소화합니다. 이산 시간 선형 시스템은 다음과 같이 진화합니다:

<!--en:7c80c399-->
여기서 $\mathbf{A} \in \mathbb{R}^{d \times d}$ 는 상태 전이 행렬이고 $\mathbf{B} \in \mathbb{R}^{d \times m}$ 은 제어 입력 행렬입니다(:numref:`sec_mdl-odes-solvers` 의 선형 상미분방정식에 대응하는 이산 시간 형태입니다). 목표 상태는 원점 $\mathbf{x} = \mathbf{0}$ 입니다. $H$ 스텝의 유한 시간 지평 동안 다음 총 이차 비용을 최소화합니다:

<!--en:8e23e83b-->
여기서 $\mathbf{Q} \succeq \mathbf{0}$ 과 $\mathbf{Q}_H \succeq \mathbf{0}$ 은 $d \times d$ 대칭 양의 준정부호 상태 비용 행렬이고, $\mathbf{R} \succ \mathbf{0}$ 은 $m \times m$ 대칭 양의 정부호 제어 비용 행렬입니다. $\mathbf{R} \succ \mathbf{0}$ 조건은 과도한 제어 입력에 항상 양의 페널티를 부과하여 $\mathbf{u}_t$ 에 대한 1스텝 최소화가 유일한 유한 해를 갖도록 보장합니다.

<!--en:6f1c41ad-->
### 정확한 연속 동적 계획법과 Riccati 점화식

<!--en:be89e91c-->
스텝 $t \in \{0, \ldots, H\}$ 에서 상태 $\mathbf{x}$ 로부터의 최적 잔여 누적 비용(cost-to-go)을 $V_t(\mathbf{x})$ 라 합시다. 종료 스텝 $t = H$ 에서는 남은 제어가 없으므로 $\mathbf{P}_H = \mathbf{Q}_H$ 에 대해 $V_H(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_H \mathbf{x}$ 입니다. $t+1$ 에서 $t$ 로 거슬러 올라가면 벨만 최적 방정식(:numref:`sec_valueiter`)의 유한 지평 형태는 다음과 같습니다:

<!--en:1458829c-->
역방향 귀납법에 의해 대칭 양의 준정부호 행렬 $\mathbf{P}_{t+1} \succeq \mathbf{0}$ 에 대해 $V_{t+1}(\mathbf{x}') = {\mathbf{x}'}^\top \mathbf{P}_{t+1} \mathbf{x}'$ 이라 가정합시다. $\mathbf{x}' = \mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$ 를 대입해 전개하면 대괄호 안의 행동 가치 함수 $Q_t(\mathbf{x}, \mathbf{u})$ 는 $\mathbf{u}$ 에 대한 강볼록 이차 함수가 됩니다:

<!--en:b406a119-->
$\mathbf{u}$ 에 대한 그레이디언트를 0으로 두면

<!--en:36c6c7ef-->
유일한 최적 제어 입력이 닫힌 형태로 얻어집니다:

<!--en:92801560-->
$\mathbf{u} = -\mathbf{K}_t \mathbf{x}$ 를 다시 $Q_t(\mathbf{x}, \mathbf{u})$ 에 대입하면 $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ 역시 순수한 이차 형식으로 유지됨이 확인되며, 여기서 $\mathbf{P}_t$ 는 역방향 *이산 시간 Riccati 점화식*(discrete-time Riccati recursion)을 따릅니다:

<!--en:bad37c53-->
이 점화식은 $\mathbf{P}_H = \mathbf{Q}_H$ 에서 시작해 역방향으로 딱 한 번만 실행하면 되며 그 과정에서 구체적인 상태 값은 전혀 필요하지 않습니다. 이후 실제 시스템 실행은 매우 가볍습니다. :numref:`fig_rl_lqr_loop` 에서 보듯 매 스텝 제어기는 $\mathbf{x}_t$ 를 측정해 미리 저장해 둔 이득 행렬을 곱하기만 하면 됩니다.

<!--en:5e9dfeb3-->
![폐루프 LQR. 제어기는 측정된 상태 $\mathbf{x}_t$ 에 이득 $-\mathbf{K}_t$ 를 곱하고, 시스템(제어 용어로는 *플랜트*(plant))은 다음 상태로 응답하며 그 상태가 다시 측정됩니다. 모든 이득 행렬은 루프가 시작되기 전에 역방향 Riccati 점화식으로 미리 계산됩니다.](../img/mdl-rl-lqr-loop.svg)

<!--en:f92e6997-->
:eqref:`eq_lqr_gain` 및 :eqref:`eq_riccati_recursion` 의 세 가지 성질을 강조할 만합니다:

<!--en:b3867507-->
1. **차원의 저주 해소**: 매 벨만 백업이 무한한 행동 공간 $\mathbb{R}^m$ 과 전체 상태 공간 $\mathbb{R}^d$ 에 걸친 최소화를 $\mathbf{P}_{t+1}$ 위의 $O(d^3 + m^3)$ 행렬 연산으로 대체합니다.

<!--en:984fbcb8-->
2. **선형 피드백 이득**: 최적 정책 $\pi_t^*(\mathbf{x}) = -\mathbf{K}_t \mathbf{x}$ 는 상태에 대해 선형이며, 이득 행렬 $\mathbf{K}_t \in \mathbb{R}^{m \times d}$ 는 초기 상태 $\mathbf{x}_0$ 와 무관하게 오직 $(\mathbf{A}, \mathbf{B}, \mathbf{Q}, \mathbf{R})$ 에만 의존합니다.

<!--en:f5827be8-->
3. **확실성 등가**: 공분산이 $\boldsymbol{\Sigma}$ 이고 평균이 0인 독립 잡음 $\mathbf{w}_t$ 가 전이에 더해지더라도($\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$), 교차항 $\mathbb{E}[\mathbf{w}_t^\top \mathbf{P}_{t+1}(\mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t)]$ 가 0으로 사라져 가치 함수에 상수 $\textrm{tr}(\mathbf{P}_{t+1}\boldsymbol{\Sigma})$ 만 더해질 뿐 최적 피드백 행렬 $\mathbf{K}_t$ 는 전혀 바뀌지 않습니다(:exref:`ex_optimal-control-certainty-equivalence` 참조).

<!--en:02354bfa-->
표준적인 가제어성(controllability) 및 가관측성(observability) 조건 아래 시간 지평 $H \to \infty$ 이면 $\mathbf{P}_t$ 는 *이산 대수 Riccati 방정식*(Discrete Algebraic Riccati Equation, DARE)의 정상 해 $\mathbf{P}_\infty$ 로 수렴하며, 시불변 제어기 $\mathbf{u}_t = -\mathbf{K}_\infty \mathbf{x}_t$ 는 $\mathbf{A} - \mathbf{B}\mathbf{K}_\infty$ 의 모든 고윳값이 단위원 내부($\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) < 1$)에 놓이도록 폐루프 동역학 $\mathbf{x}_{t+1} = (\mathbf{A} - \mathbf{B}\mathbf{K}_\infty)\mathbf{x}_t$ 를 안정화합니다.

<!--en:b52bbe6e-->
### 이중 적분기

<!--en:48209fb7-->
:numref:`sec_mdp` 의 상태 증강 예제에 등장했던 차량, 즉 시간 간격 $\Delta t = 0.1$ 에서 상태 $\mathbf{x}_t = (p_t, v_t)^\top$ (위치와 속도)와 제어 입력 $u_t$ (가속도)를 갖고 직선 위를 움직이는 단위 질량 물체 위에서 `riccati_lqr`을 시험해 봅시다. 뉴턴 법칙에 따라 $p_{t+1} = p_t + v_t \Delta t + \frac{1}{2} u_t \Delta t^2$ 이고 $v_{t+1} = v_t + u_t \Delta t$ 입니다. $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ 로 위치 및 속도 편차에 페널티를 매기고 $\mathbf{R} = [r_u]$ 의 제어 입력 가중치 $r_u \in \{0.01, 0.10, 1.00\}$ 을 스윕해 봅니다:

<!--en:593574f7-->
세 가지 제어 비용 페널티 아래에서 $\mathbf{x}_0 = (1, 0)^\top$ 에서 출발하는 폐루프 위치 궤적 $p_t$ 도 그래프로 그려 볼 수 있습니다:

<!--en:deb10f65-->
정상 피드백 법칙 $u_t^* = -k_p p_t - k_v v_t$ 의 두 성분을 살펴보십시오. 동적 계획법이 위치 오차 $p_t$ 를 이득 $k_p$ 로 되밀어내고 속도 $v_t$ 를 이득 $k_v$ 로 감쇠시키는 *비례-미분*(proportional-derivative, PD) 제어기를 자동으로 유도해 냈습니다. 제어 비용이 저렴할 때($R = 0.01$) LQR은 공격적인 이득 $\mathbf{K}_\infty = [7.613, 4.585]$ 를 택해 매 스텝 $\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) = 0.761$ 의 비율로 상태 노름을 빠르게 수축시키는 반면, 제어 비용이 비쌀 때($R = 1.00$)는 완만한 가속도 $\mathbf{K}_\infty = [0.930, 1.395]$ 를 써서 수축률이 $\rho = 0.930$ 으로 느려지고 누적 비용 $V_0(\mathbf{x}_0) = \mathbf{x}_0^\top \mathbf{P}_\infty \mathbf{x}_0$ 가 더 커집니다($P_{00} = 15.00$ 대 $6.02$).

<!--en:38ae19ce-->
## 평형점 주위에서의 비선형 시스템 선형화

<!--en:d141faa3-->
### `Pendulum-v1`의 해석적 선형화

<!--en:5ba48bcf-->
이제 이 장의 나머지 부분과 :numref:`chap_deep_rl` 내내 함께할 물리 벤치마크인 역진자(`Pendulum-v1`)를 살펴봅시다. 질량 $m = 1$, 길이 $l = 1$ 인 강체 막대의 한쪽 끝이 중력 $g = 10$ 아래 회전축에 고정되어 있으며 유계 모터 토크 $u_t \in [-2, 2]$ 로 구동됩니다. 연속 상태는 $\mathbf{x}_t = (\vartheta_t, \dot\vartheta_t)^\top$ 이며, 여기서 $\vartheta_t$ 는 직립 수직선으로부터 잰 각도($\vartheta = 0$ 이 직립, $\vartheta = \pi$ 가 아래로 축 늘어진 상태)이고 $\dot\vartheta_t \in [-8, 8]$ 은 각속도입니다. 수평 위치($\vartheta = \pi/2$)에서의 최대 중력 토크가 $mgl/2 = 5 > 2$ 이므로 모터는 *부족 구동*(underactuated) 상태입니다. 즉 한 번 밀어 올리는 힘만으로는 막대를 맨 아래에서 꼭대기까지 곧바로 들어 올릴 수 없습니다. $\Delta t = 0.05\text{ s}$ 의 시뮬레이터 한 스텝 동안 반암묵적(semi-implicit) 오일러 전이 $\mathbf{x}_{t+1} = f(\mathbf{x}_t, u_t)$ 는 다음과 같습니다:

<!--en:4ad09bd2-->
이때 각속도는 $[-8, 8]$ 로 클리핑됩니다. 매 스텝은 이차 단계 비용 $c(\vartheta_t, \dot\vartheta_t, u_t) = \vartheta_t^2 + 0.1\,\dot\vartheta_t^2 + 0.001\,u_t^2$ ($\vartheta_t$ 를 $[-\pi, \pi]$ 로 래핑하며 $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$, $\mathbf{R} = [[0.001]]$ 에 해당)를 발생시키며, 등가적으로 보상 $r_t = -c(\vartheta_t, \dot\vartheta_t, u_t)$ 를 방출합니다. 표준 벤치마크 에피소드는 $200$ 스텝($10\text{ s}$) 동안 실행됩니다. 제어하지 않은 진자는 약 $-1{,}200$ 에서 $-1{,}500$ 점 사이를 기록하는 반면, 막대를 흔들어 올려 똑바로 세워 균형을 잡는 제어기는 벤치마크의 무작위 초기 상태들에 걸쳐 평균 약 $-200$ 이상을 기록합니다. 여기서는 알려진 :eqref:`eq_pendulum_discrete` 의 운동 방정식을 직접 이용해 계획하며, :numref:`sec_deeprl`, :numref:`sec_sac`, :numref:`sec_model_based` 에서는 물리 법칙을 모른 채 행동하거나 동역학 모델을 학습해야 하는 상황으로 이 역진자 벤치마크를 다시 다룹니다.

<!--en:8552cd51-->
토크가 0($u^* = 0$)인 직립 자세 $\mathbf{x}^* = (0, 0)^\top$ 은 $f(\mathbf{x}^*, u^*) = \mathbf{x}^*$ 를 만족하는 고정점입니다. 임의의 기준 쌍 $(\bar{\mathbf{x}}, \bar{u})$ 근방에서 1차 테일러 전개를 취하면 편차 $\delta\mathbf{x}_t = \mathbf{x}_t - \bar{\mathbf{x}}$ 와 $\delta u_t = u_t - \bar{u}$ 에 대한 국소 선형 모델로 비선형 전이를 근사할 수 있습니다:

<!--en:87d91525-->
:eqref:`eq_pendulum_discrete` 의 식을 $(\vartheta_t, \dot\vartheta_t)$ 와 $u_t$ 에 대해 미분하면 $\partial\dot\vartheta_{t+1}/\partial\vartheta_t = \frac{3g}{2l}\cos(\vartheta_t)\Delta t$ 와 $\partial\dot\vartheta_{t+1}/\partial u_t = \frac{3}{ml^2}\Delta t$ 를 얻습니다:

<!--en:6ff9e26c-->
직립 고정점에서 개루프(open-loop) 야코비 행렬 $\mathbf{A}$ 는 불안정한 고윳값 $\lambda_1 = 1.2133 > 1$ 을 갖습니다. :numref:`sec_mdl-odes-solvers` 의 위상 평면도에서 보았듯 아주 작은 기울어짐도 스텝당 $21\%$ 가 넘는 비율로 지수적으로 커집니다. `Pendulum-v1`의 비용 행렬 $\mathbf{Q} = \textrm{diag}(1, 0.1)$, $\mathbf{R} = [[0.001]]$ 로 Riccati 점화식을 풀면 피드백 이득 $\mathbf{K}_\infty = [19.693, 5.263]$ 이 얻어지며, 이는 두 폐루프 고윳값을 모두 단위원 안쪽($\lambda_1 = 0.8537, \lambda_2 = 0.2467$)으로 끌어당깁니다.

<!--en:929b3736-->
### 토크 포화와 인력 유역

<!--en:bf42e44a-->
모터 토크가 $[-2, 2]$ 로 클리핑될 때 이 선형 제어기는 꼭대기에서 얼마나 멀리 기울어진 진자까지 잡아낼 수 있을까요? 진자를 아래로 끌어당기는 중력 토크는 $\frac{1}{2}mgl\sin\vartheta = 5\sin\vartheta$ 인 반면 모터가 공급할 수 있는 최대 토크는 $|u| = 2$ 뿐입니다. $|\vartheta| > \arcsin(2/5) \approx 0.412\text{ rad}$ ($23.6^\circ$)를 넘어서는 순간 중력이 모터의 최대 정지 유지 토크를 초과합니다. 정지 상태에서 출발하는 다섯 가지 초기 각도 $\vartheta_0$ 에 대해 완전한 비선형 진자 위에서 클리핑된 LQR 정책 $u_t = \textrm{clip}(-\mathbf{K}_\infty \mathbf{x}_t, -2, 2)$ 를 시험해 봅니다:

<!--en:e0b29754-->
정적 유지 임계각 안쪽($\vartheta_0 = 0.20$ 및 $0.40\text{ rad}$)에서는 선형 LQR이 거의 0에 가까운 비용(수익 $-0.32$ 및 $-2.97$)으로 진자를 곧바로 직립 위치($\vartheta_{200} = 0.000$)로 세웁니다. 그 임계각을 살짝 벗어난 $\vartheta_0 = 0.50\text{ rad}$ 에서는 최대 음의 토크 $u = -2$ 를 가해도 추락을 막지 못해 200스텝 뒤에도 막대가 바닥을 지나 흔들리고 있습니다(수익 $-770.94$). 임계각 바깥에서는 결과가 더 이상 $\vartheta_0$ 에 대해 단조롭지 않습니다. $0.60\text{ rad}$ 에서도 막대는 똑같이 추락하지만, 몇 번 더 흔들린 뒤 마침 클리핑된 제어기가 잡아챌 수 있을 만큼 느린 속도로 올라와 우연히 붙잡힙니다(수익 $-546.37$). 이는 제어라기보다 요행입니다. 맨 아래($\vartheta_0 = \pi$)에서 출발하면 선형 제어기는 $-1471.86$ 을 기록하며 끝내 꼭대기에 닿지 못합니다. 모터가 부족 구동($u_{\max} = 2 < 5$)이기 때문에 $\vartheta_0 = \pi$ 에서 흔들어 올리려면 *에너지 펌핑*(energy pumping)이 필요합니다. 즉 한쪽으로 먼저 밀었다가 진자가 바닥을 지나 되돌아올 때 토크 방향을 뒤집어 운동 에너지와 퍼텐셜 에너지를 키운 다음, 막대가 꼭대기 포획 유역(catch basin) 안으로 올라왔을 때 비로소 직립 안정화로 전환해야 합니다.

<!--en:6782f321-->
## 반복적 LQR을 통한 비선형 궤적 최적화

<!--en:eaf66320-->
### 궤적을 따른 선형화

<!--en:7af0af04-->
$(\mathbf{0}, 0)$ 한 점에서의 단일 선형화는 $\vartheta_0 = \pi$ 에서 올라오는 스윙 경로를 따라 변하는 비선형 sin$(\vartheta)$ 곡률에 대해 아무것도 알지 못합니다. 미분 동적 계획법(Differential Dynamic Programming) :cite:`Mayne.1966` 의 가우스–뉴턴 변형인 *반복적 선형 이차 조절*(iterative LQR, iLQR) :cite:`Li.Todorov.2004` 은 그 대신 기준(nominal) 궤적 전체를 따라 선형화를 수행합니다.

<!--en:38d13582-->
날카로운 하드 클리핑 꺾임 없이 토크 한계 $u_t \in [-2, 2]$ 를 매끄럽게 강제하기 위해 무제약 제어 변수 $v_t \in \mathbb{R}$ 를 써서 $u_t = 2\tanh(v_t)$ 로 매개변수화합니다. 임의의 기준 제어 시퀀스 $\bar{v}_{0:H-1}$ 과 실제 비선형 동역학 $\mathbf{x}_{t+1} = f(\mathbf{x}_t, v_t)$ (아래 스윙업에서는 속도 한계에 닿지 않으므로 속도 클리핑 제외) 아래에서의 순방향 롤아웃 $\bar{\mathbf{x}}_{0:H}$ 가 주어졌을 때, iLQR의 매 반복은 두 번의 패스를 수행합니다:

<!--en:afcc99c6-->
1. **$(\bar{\mathbf{x}}_{0:H}, \bar{v}_{0:H-1})$ 를 따른 역방향 Riccati 패스**: 각 스텝 $t = H-1, \ldots, 0$ 에서 국소 야코비 행렬 $\mathbf{A}_t = \frac{\partial f}{\partial \mathbf{x}}(\bar{\mathbf{x}}_t, \bar{v}_t)$ 와 $\mathbf{B}_t = \frac{\partial f}{\partial v}(\bar{\mathbf{x}}_t, \bar{v}_t)$ 를 계산하고, 단계 비용 그레이디언트 $(\boldsymbol{\ell}_{\mathbf{x},t}, \ell_{v,t})$, 헤세 행렬 $(\mathbf{L}_{\mathbf{x}\mathbf{x},t}, \ell_{vv,t})$, 그리고 다음 스텝의 가치 그레이디언트 $\mathbf{v}_{\mathbf{x},t+1}$ 과 헤세 행렬 $\mathbf{V}_{\mathbf{x}\mathbf{x},t+1}$ 로부터 행동 가치 섭동 $\delta Q_t(\delta\mathbf{x}_t, \delta v_t)$ 의 2차 테일러 근사를 구성합니다:

   $$
   \begin{aligned}
   \mathbf{q}_{\mathbf{x},t} &= \boldsymbol{\ell}_{\mathbf{x},t} + \mathbf{A}_t^\top \mathbf{v}_{\mathbf{x},t+1}, \qquad q_{v,t} = \ell_{v,t} + \mathbf{B}_t^\top \mathbf{v}_{\mathbf{x},t+1}, \\
   \mathbf{Q}_{\mathbf{x}\mathbf{x},t} &= \mathbf{L}_{\mathbf{x}\mathbf{x},t} + \mathbf{A}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}_t, \qquad \mathbf{q}_{v\mathbf{x},t} = \mathbf{B}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}_t, \\
   q_{vv,t} &= \ell_{vv,t} + \mu + \mathbf{B}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{B}_t,
   \end{aligned}
   $$

   여기서 $\mu > 0$ 은 Levenberg–Marquardt 감쇠 항입니다. $\delta v_t$ 에 대해 최소화하면 개루프 피드포워드 스텝 $k_t = -q_{v,t}/q_{vv,t}$ 와 국소 선형 피드백 이득 $\mathbf{K}_t = -\mathbf{q}_{v\mathbf{x},t}/q_{vv,t}$ 를 얻습니다.

<!--en:361fe6f1-->
2. **백트래킹 선 탐색을 결합한 순방향 롤아웃**: 선형 모델은 $(\bar{\mathbf{x}}_t, \bar{v}_t)$ 근방에서만 정확하므로 스텝 크기 $\alpha \in \{1, 1/2, 1/4, \ldots\}$ 에 대해 *실제 비선형 동역학*을 롤아웃하고,

   $$
   \begin{aligned}
   v_t^{\textrm{new}} &= \bar{v}_t + \alpha\, k_t + \mathbf{K}_t(\mathbf{x}_t^{\textrm{new}} - \bar{\mathbf{x}}_t), \\
   \mathbf{x}_{t+1}^{\textrm{new}} &= f(\mathbf{x}_t^{\textrm{new}}, v_t^{\textrm{new}}),
   \end{aligned}
   $$
   :eqlabel:`eq_ilqr_forward`

   실제 비선형 궤적 비용을 감소시키는 첫 번째 $\alpha$ 를 채택합니다.

<!--en:d6d8b592-->
궤적 비용의 한 가지 설계 세부 사항은 큰 교훈을 줍니다. $\vartheta_0 = \pi$ 에서 에너지를 펌핑하려면 진자가 $\vartheta = 0$ 쪽으로 채찍질하듯 솟구치기 전에 먼저 반대편 $\vartheta > \pi$ 영역으로 크게 흔들려 올라가야 합니다. 만약 초반 모든 스텝 $t$ 에 무거운 이차 페널티 $\vartheta_t^2$ 를 부과하면 뒤로 흔드는 백스윙 동안 $\vartheta_t^2$ 가 커지기 때문에 국소 그레이디언트 방법이 $0$ 반대쪽으로 흔들기를 거부합니다. 스윙 구간($t < H - 20$)에는 상태 비용 가중치를 가볍게($q_{\textrm{run}} = 0.02$) 두고 마지막 포획 구간($t \geq H - 20$)에 무겁게($q_T = 100$) 두면, iLQR이 초반 스텝들을 에너지 펌핑에 활용하고 마지막 스텝들에서 막대를 $(\vartheta, \dot\vartheta) = (0, 0)$ 에 정확히 고정합니다:

<!--en:6c2fa944-->
맨 아래 $(\pi, 0)$ 에서 출발해 35회 반복 만에 iLQR이 찾아낸 궤적을 살펴보십시오:

<!--en:eae7aee9-->
- **스텝 0~10(초기 백스윙)**: 왼쪽으로 밀어($u_0 = -1.782$) $\vartheta_{10} = 2.652\text{ rad}$ 까지 보냅니다.

<!--en:cfc48410-->
- **스텝 10~30(에너지 펌핑)**: 토크 방향을 뒤집어($u_{10} = +0.965 \to u_{20} = +1.681$) 바닥을 지나 반대편 $\vartheta_{30} = 4.038\text{ rad}$ 까지 밀어 올림으로써 중력 퍼텐셜 에너지를 축적합니다.

<!--en:dc509d95-->
- **스텝 30~60(채찍질 상승 및 포획)**: 다시 토크를 반전시켜($u_{30} = -1.807 \to u_{40} = -1.832$) 바닥을 최대 $5.7\text{ rad/s}$ 로 통과한 뒤 수평선($\vartheta_{40} = 1.567\text{ rad}$)을 넘어 올라갈 때도 여전히 $\dot\vartheta_{40} = -4.440\text{ rad/s}$ 의 속도를 유지한 채 직립 포획 유역($\vartheta_{50} = 0.375\text{ rad}$)으로 진입하고, 부드럽게 제동하여 꼭대기 정지 상태에 안착합니다($\vartheta_{60} = 0.0009\text{ rad}$, $\vartheta_{80} = 0.0001\text{ rad}$, $u_{80} = 0.000$).

<!--en:7e6e2474-->
이 계획은 국소 최적해이므로 세상에서 가장 좋은 스윙업이라고 오해해서는 안 됩니다. 매 iLQR 반복은 넘겨받은 궤적을 개선하므로 최종 결과는 초기 제어 시퀀스에 의존합니다. `ilqr_swingup`은 고정된 감쇠 $\mu$ 와 함께 처음 15스텝 동안 작은 밀기($\bar{v}_t = 0.2$)를 주고 그 뒤는 0으로 둔 초깃값에서 출발합니다. 이 작은 초기 밀기가 중요합니다. $\bar{v} = 0$ 에서 시작하면 똑같은 35회 반복으로도 막대를 꼭대기 정지 상태로 올리지 못합니다. 초기 추측값에 대한 이 의존성은 아래에서 외란 충격으로부터 제어기가 복구할 수 있는지를 가르는 핵심 요인으로 다시 등장합니다.

<!--en:64648dcc-->
## 이동 구간 모델 예측 제어

<!--en:0701b5a3-->
### 개루프 계획, 국소 피드백 관 및 온라인 재계획

<!--en:a4d41115-->
최적 궤적 $(\bar{\mathbf{x}}_{0:H}, \bar{u}_{0:H-1})$ 하나만으로는 아직 외란에 강건한 제어기가 되지 못합니다. 이 계획은 세 가지 방식으로 실행할 수 있습니다:

<!--en:474eb915-->
1. **개루프(open-loop) 실행**: 실제 상태 $\mathbf{x}_t$ 는 보지 않은 채 미리 계산해 둔 시퀀스 $\bar{u}_t$ 를 그대로 가합니다. 직립 자세는 불안정한 안장점이므로 아주 작은 외란이나 수치 오차만 쌓여도 궤적이 경로를 이탈합니다.

<!--en:2f4c7d72-->
2. **시변 LQR(TV-LQR) 추종**: iLQR의 마지막 역방향 패스에서 계산된 국소 피드백 행렬 $\mathbf{K}_t$ 를 이용해 $v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$ 를 가합니다. 온라인 계획 비용을 전혀 들이지 않고도 기준 궤적 주위를 국소 선형 피드백 관(tube)으로 감싸 주지만, 강한 충격이 $\mathbf{x}_t$ 를 관 밖으로 밀어내어 새로운 스윙업 펌핑이 필요한 영역으로 떨어뜨리면 실패합니다.

<!--en:2f5b9dfe-->
3. **이동 구간 모델 예측 제어(receding-horizon MPC)**: 매 시간 스텝 $t$ 마다 실제 상태 $\mathbf{x}_t$ 를 관측하고, 이전 스텝 계획을 한 스텝 앞으로 당긴 웜스타트(warm-start)로부터 $\mathbf{x}_t$ 에서 시작하는 앞보기 윈도에 대해 유한 지평 제어 문제를 다시 푼 뒤 *오직 첫 번째 제어 입력* $u_{t|t}^*$ 만 가하고 $t+1$ 에서 이를 반복합니다 :cite:`Rawlings.Mayne.Diehl.2017`.

<!--en:1b060e36-->
앞서 작성한 `mpc_action`은 세 번째 방식의 두 가지 세부 사항을 정합니다. 첫째는 윈도의 길이입니다. 한 스텝 당긴 계획은 직전 계획보다 한 스텝 짧아지므로 윈도는 기준 계획의 80스텝에서 시작해 함께 줄어듭니다. 남은 길이가 `H_min` $= 25$ 스텝에 이르면 계획 끝에 0을 패딩하여 그 길이를 유지한 채 윈도가 이동합니다. 둘째는 웜스타트가 실패했을 때의 처리입니다. iLQR은 국소 최적화 방법이므로 이전 궤적이 더 이상 꼭대기로 이어지지 못할 때조차 웜스타트된 계획이 이전 궤적 근처에 머무릅니다. 재최적화한 계획의 끝이 직립 자세에서 $0.2\text{ rad}$ 이상 벗어나 있으면 `mpc_action`은 이를 버리고 `ilqr_swingup`의 기본 초기 밀기로부터 `H_mpc` $= 60$ 스텝($3\text{ s}$) 길이의 새 스윙업을 계획합니다.

<!--en:64104767-->
진자가 수평선을 넘어 직립 포획 유역으로 막 올라서려는 스텝 $t = 45$ 에 외부 각속도 충격(impulse) $\Delta\dot\vartheta \in \{0.0, +0.5, +2.2\}\text{ rad/s}$ 가 가해질 때, $\mathbf{x}_0 = (\pi, 0)$ 에서 출발하는 $T = 120$ 스텝 동안 세 제어기를 모두 비교해 봅니다:

<!--en:a744764b-->
:numref:`fig_rl_optimal_control` 에서는 직립 평형점 주위의 국소 LQR 가치 등고선과 토크 포화 경계, $(\vartheta, \dot\vartheta)$ 위상 평면 위의 iLQR 에너지 펌핑 궤적, 그리고 $t = 45$ 에서의 강한 충격 $\Delta\dot\vartheta = +2.2\text{ rad/s}$ 아래 외란 제거 궤적이라는 이 절의 세 단계를 나란히 보여 줍니다.

<!--en:f1f9ce22-->
![국소 LQR에서 이동 구간 MPC까지의 최적 제어. (a) 직립 LQR 잔여 누적 비용 등고선 $V_\infty(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_\infty\mathbf{x}$ 와 정적 유지 경계 $|\vartheta| \leq \arcsin(2/5) \approx 0.412\text{ rad}$ (점선): $\vartheta_0 = 0.40\text{ rad}$ 에서 출발하면 원점으로 수렴하지만(파란색), $\vartheta_0 = 0.50\text{ rad}$ 에서는 모터 토크 $|u| \leq 2$ 가 포화되어 아래로 쓰러집니다(주황색 파선). (b) $(\vartheta, \dot\vartheta)$ 위상 평면 위의 80스텝 iLQR 스윙업 궤적: $(\pi, 0)$ 에서 $\vartheta_{30} = 4.04\text{ rad}$ 까지 펌핑한 뒤 바닥을 가로질러 직립 평형점 $(0, 0)$ 에 안착합니다. (c) $t = 45$ ($2.25\text{ s}$, 세로 점선)에 충격 $\Delta\dot\vartheta = +2.2\text{ rad/s}$ 가 가해졌을 때 래핑된 각도 $\vartheta_t$: 개루프와 TV-LQR은 실패하는 반면 이동 구간 MPC는 새 스윙업을 계획해 $\vartheta = 0$ 으로 복귀합니다.](../img/mdl-rl-optimal-control.svg)

<!--en:c494df1b-->
진자 벤치마크의 세 가지 외란 강도는 세 제어기의 차이를 선명하게 갈라놓습니다:

<!--en:827bdd9c-->
- **외란 없음($\Delta\dot\vartheta = 0.0$)**: 세 제어기 모두 진자를 흔들어 올려 120스텝 동안 $-332$ 에서 $-334$ 사이의 수익을 거둡니다(무작위 출발 평균을 내는 벤치마크 기준선 $-200$ 보다 낮은 이유는 최악의 상태인 맨 아래에서 출발한 데다, iLQR이 수익을 채점하는 진자 보상 대신 스윙 구간 가중치를 낮춘 자체 궤적 비용을 최소화하기 때문입니다). $t=80$ 이후 마지막 40스텝 동안 개루프는 불안정한 안장점에서 $\vartheta_{120} = +0.075\text{ rad}$ 로 서서히 밀려나기 시작하는 반면, TV-LQR과 MPC는 $\vartheta_{120} = 0.000\text{ rad}$ 를 정확히 유지합니다.

<!--en:bf667b07-->
- **중간 외란($\Delta\dot\vartheta = +0.5\text{ rad/s}$)**: 개루프 실행은 사전 계산된 스케줄에서 튕겨 나와 도로 아래로 떨어지며 $\vartheta_{120} = -2.939\text{ rad}$ 로 끝납니다(수익 $-502.3$). 반면 TV-LQR($\vartheta_{120} = -0.001\text{ rad}$, 수익 $-333.9$)과 MPC($\vartheta_{120} = +0.000\text{ rad}$, 수익 $-331.7$)는 모두 충격을 흡수하고 막대를 직립 상태로 고정합니다.

<!--en:9ba62eeb-->
- **강한 외란($\Delta\dot\vartheta = +2.2\text{ rad/s}$)**: 충격이 상승 운동을 멈춰 세우고 진자를 다시 바닥 쪽으로 떨어뜨립니다. 이전 기준 궤적 주위의 선형 피드백만 쓰는 TV-LQR은 토크가 포화되어 실패합니다($\vartheta_{120} = +1.959\text{ rad}$, 수익 $-797.9$). 복구하려면 이전 궤적의 선형 근방에는 존재하지 않는 새로운 스윙업 펌핑이 필요하기 때문입니다. 반면 MPC는 진자를 다시 직립 평형점으로 복귀시키는데($\vartheta_{120} = 0.000\text{ rad}$, 수익 $-558.2$), 이는 재초기화(re-seed) 규칙 덕분입니다. 충격을 받은 스텝에서 웜스타트된 계획이 꼭대기를 놓치자 `mpc_action`이 외란 직후 상태로부터 새 스윙업을 계획해 그 경로를 따라간 것입니다. 웜스타트된 계획은 이전 궤적 근처에 머물기 때문에 웜스타트 재계획만으로는 복구하지 못합니다.

<!--en:d06401f6-->
### 고전 제어에서 강화 학습으로

<!--en:ef0d2db7-->
:numref:`tab_control_vs_rl` 에서는 고전 최적 제어와 강화 학습 사이의 대응 사전을 정리하고, 이 장의 이어지는 절들과 :numref:`chap_deep_rl` 에서 LQR과 iLQR의 각 가정을 어떻게 하나씩 완화하는지 보여 줍니다:

<!--en:de521a8c-->
:고전 최적 제어와 강화 학습을 잇는 대응표.

<!--en:b095358b-->
| 개념 | 고전 최적 제어 | 강화 학습 |

<!--en:feae8bf9-->
| 변수 | 상태 $\mathbf{x}_t \in \mathbb{R}^d$, 제어 입력 $\mathbf{u}_t \in \mathbb{R}^m$ | 상태 $s_t \in \mathcal{S}$, 행동 $a_t \in \mathcal{A}$ |

<!--en:a470ed08-->
| 목적 함수 | 누적 비용 $\sum_t c(\mathbf{x}_t, \mathbf{u}_t)$ 최소화 | 기대 할인 수익 $\mathbb{E}[\sum_t \gamma^t r(s_t, a_t)]$ 최대화 |

<!--en:97fdce49-->
| 가치 함수 | 잔여 누적 비용 $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ (LQR) | 상태 가치 $V^\pi(s)$ 또는 행동 가치 $Q^\pi(s, a)$ |

<!--en:23e91ca9-->
| 벨만 백업 | :eqref:`eq_riccati_recursion` 의 Riccati 점화식 | 벨만 기댓값 / 최적 연산자(:numref:`sec_valueiter`) |

<!--en:34993305-->
| 알려진 비선형 물리 $f$ | 그레이디언트 기반 궤적 최적화(iLQR / DDP) + MPC | 트리 탐색 또는 샘플링 기반 MPC(:numref:`sec_model_based`) |

<!--en:555994e6-->
| 미지의 동역학, 학습된 $\hat{f}_\phi$ | 시스템 식별 + 확실성 등가 MPC | 무작위 슈팅 / CEM 기반 모델 기반 RL(:numref:`sec_model_based`) |

<!--en:a912dbc4-->
| 미지의 동역학, 모델 없음 | 모델 프리 적응 제어 | 정책 경사(:numref:`sec_policygradient`, :numref:`sec_deeprl`), PPO(:numref:`sec_ppo`), DQN(:numref:`sec_dqn`), SAC(:numref:`sec_sac`) |

<!--en:a9ae8950-->
동역학 $f$ 를 모르고 전이 모델도 적합하지 않은 채 행동해야 할 때는 역방향 Riccati 패스에 필요한 야코비 행렬 $\mathbf{A}_t = \partial f/\partial \mathbf{x}$ 와 $\mathbf{B}_t = \partial f/\partial \mathbf{u}$ 를 계산할 수 없습니다. :numref:`sec_policygradient` 에서는 확률적 정책 $\pi_\theta(a \mid s)$ 가 그 대신 자신이 샘플링한 행동의 로그 확률을 미분함으로써 이 미지의 도함수들을 어떻게 우회하는지 보여 줍니다.

<!--en:30ac03ff-->
## 요약

<!--en:74c7b621-->
선형 동역학 $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t$ 와 이차 비용 $\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$ 에 대해 벨만의 역방향 동적 계획법은 연속 공간에서 정확한 닫힌 형태 해를 갖습니다. 잔여 누적 비용은 이차 형식 $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ 이며 $\mathbf{P}_t$ 는 역방향 Riccati 점화식을 따르고, 최적 정책은 선형 피드백 제어기 $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ (LQR)입니다. 해석적 야코비 행렬을 통해 불안정한 고정점 주위에서 비선형 시스템을 선형화하면 구동기 한계로 정해지는 포획 유역 내부의 상태들은 안정화할 수 있지만, 부족 구동 스윙업 펌핑이 필요한 유역 바깥에서는 실패합니다. 반복적 LQR(iLQR)은 기준 궤적 주위에서 동역학 선형화와 비용 이차 근사를 거듭 수행하여 역방향 Riccati 패스와 순방향 비선형 롤아웃을 통해 다단계 에너지 펌핑 궤적을 찾아냅니다. 개루프 계획 실행은 외란 아래 무너지고 고정 궤적 주위의 시변 LQR 피드백은 작은 섭동만 감당할 수 있는 반면, 이동 구간 모델 예측 제어(MPC)는 매 스텝 현재 상태로부터 유한 지평 문제를 새로 풀어 완전히 새로운 궤적이 필요한 큰 외란에서도 복구해 냅니다.

<!--en:2294243a-->
## 연습 문제

<!--en:dc95d141-->
1. **Riccati 백업에서의 완전제곱식 변형**. $\mathbf{S}_{t+1} = \mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B}$ 이고 $\mathbf{K}_t = \mathbf{S}_{t+1}^{-1}\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}$ 라 씁시다.
    1. 곱을 직접 전개하여 모든 $\mathbf{x} \in \mathbb{R}^d$ 와 $\mathbf{u} \in \mathbb{R}^m$ 에 대해

       $$Q_t(\mathbf{x}, \mathbf{u}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x} + (\mathbf{u} + \mathbf{K}_t\mathbf{x})^\top \mathbf{S}_{t+1}(\mathbf{u} + \mathbf{K}_t\mathbf{x}),$$

       (여기서 $\mathbf{P}_t$ 는 :eqref:`eq_riccati_recursion` 의 행렬)임을 보이십시오.
    1. $\mathbf{R} \succ \mathbf{0}$ 과 $\mathbf{P}_{t+1} \succeq \mathbf{0}$ 을 이용해 $\mathbf{S}_{t+1} \succ \mathbf{0}$ 임과 $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}$ 가 $Q_t(\mathbf{x}, \mathbf{u})$ 의 유일한 전역 최소화점임, 그리고 $\mathbf{P}_t \succeq \mathbf{0}$ 임을 이끌어 내십시오.
    1. 수치적으로 안정화된 Joseph 형태

       $$\mathbf{P}_t = \mathbf{Q} + \mathbf{K}_t^\top\mathbf{R}\mathbf{K}_t + (\mathbf{A} - \mathbf{B}\mathbf{K}_t)^\top\mathbf{P}_{t+1}(\mathbf{A} - \mathbf{B}\mathbf{K}_t),$$

       를 검증하고, $\mathbf{K}_t$ 자리에 임의의 피드백 행렬 $\mathbf{K}$ 를 넣더라도 우변의 모든 항이 자명하게 양의 준정부호가 되는 이유를 설명하십시오.

<!--en:feed7733-->
1. **가산 가우스 잡음 아래에서의 확실성 등가**. :eqref:`eq_lqr_dynamics` 의 선형 동역학이 공분산 $\mathbb{E}[\mathbf{w}_t\mathbf{w}_t^\top] = \boldsymbol{\Sigma}$ 를 갖는 독립 영평균 잡음 벡터 $\mathbf{w}_0, \ldots, \mathbf{w}_{H-1}$ 에 의해 섭동되어 $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$ 가 된다고 가정합시다.
    1. 역방향 귀납법을 이용해 최적 잔여 누적 비용이 $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x} + c_t$ 이며, 여기서 $\mathbf{P}_t$ 는 결정론적 경우와 정확히 동일한 :eqref:`eq_riccati_recursion` 의 Riccati 점화식을 따르고 $c_t = \sum_{k=t+1}^{H} \textrm{tr}(\mathbf{P}_k \boldsymbol{\Sigma})$ 임을 증명하십시오.
    1. 이로부터 최적 피드백 정책 $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ 가 잡음 공분산 $\boldsymbol{\Sigma}$ 에 의존하지 않는다는 결론을 내리십시오. 만약 잡음이 곱셈 형태인 $\mathbf{x}_{t+1} = (\mathbf{A} + \tilde{\mathbf{A}}_t)\mathbf{x}_t + (\mathbf{B} + \tilde{\mathbf{B}}_t)\mathbf{u}_t$ 로 들어오면 이 확실성 등가 성질은 어디서 깨집니까?
   :exlabel:`ex_optimal-control-certainty-equivalence`

<!--en:36b5f72e-->
1. [code] **가제어성과 무한 지평 극한**. $d$ 개의 상태를 가진 선형 시스템 $(\mathbf{A}, \mathbf{B})$ 는 가제어성 행렬(controllability matrix) $\mathcal{C} = [\mathbf{B}, \mathbf{A}\mathbf{B}, \ldots, \mathbf{A}^{d-1}\mathbf{B}]$ 가 완전 행 랭크 $d$ 를 가질 때 *가제어적*(controllable)이라 합니다.
    1. $\mathbf{x}_0 = \mathbf{0}$ 에서 출발해 $d$ 스텝 뒤에 도달하는 상태가 $\mathbf{x}_d = \mathcal{C}\,[\mathbf{u}_{d-1}^\top, \mathbf{u}_{d-2}^\top, \ldots, \mathbf{u}_0^\top]^\top$ 임을 보이고, 따라서 $d$ 스텝 만에 $\mathbb{R}^d$ 의 모든 목표 상태에 도달하기 위한 필요충분조건이 $\mathcal{C}$ 의 완전 행 랭크임을 보이십시오.
    1. 이중 적분기 $(\mathbf{A}_{\textrm{di}}, \mathbf{B}_{\textrm{di}})$ 와 선형화된 직립 진자 $(\mathbf{A}_p, \mathbf{B}_p)$ 에 대해 각각 $\textrm{rank}(\mathcal{C})$ 와 $\det(\mathcal{C})$ 를 계산하십시오.
    1. 분리된 불안정 시스템 $\mathbf{A} = \textrm{diag}(1.2, 0.8), \mathbf{B} = [0, 1]^\top$ 에서처럼 첫 번째 좌표에 제어가 닿지 않게 두고 $H \in \{10, 50, 100\}$ 에 대해 `riccati_lqr`을 실행하십시오(참고로 $\mathbf{B}_{\textrm{un}} = [0, 0]^\top$ 인 완전 비구동 경우도 함께 확인해 보십시오). $H \to \infty$ 일 때 $\mathbf{P}_0$ 의 어느 원소가 발산하며 그 이유는 무엇입니까?

<!--en:62e380fc-->
1. [code] **에너지 형성 대 궤적 최적화**. 고전 비선형 제어에서는 직립 정지 평형점 $(\vartheta=0, \dot\vartheta=0)$ 에서 $E^* = \frac{1}{2}mgl = 5$ 이고 맨 아래 $(\vartheta=\pi, \dot\vartheta=0)$ 에서 $-5$ 인 총 역학적 에너지 $E(\vartheta, \dot\vartheta) = \frac{1}{6}ml^2\dot\vartheta^2 + \frac{1}{2}mgl\cos\vartheta$ 를 제어하여 진자를 흔들어 올리곤 합니다 :cite:`Tedrake.2023`.
    1. 마찰 없는 연속 시간 궤적($\ddot\vartheta = \frac{3g}{2l}\sin\vartheta + \frac{3}{ml^2}u$)을 따라 에너지의 시간 변화율이 $\dot E = u\dot\vartheta$ 임을 보이고, 따라서 $k_E > 0$ 인 토크 $u = -k_E (E - E^*)\dot\vartheta$ 를 가하면 $\dot\vartheta \neq 0$ 일 때마다 $(E - E^*)^2$ 이 단조 감소함을 보이십시오.
    1. `pendulum_step` 위에서 $|\textrm{wrap}(\vartheta)| > 0.35$ 일 때는(작은 초기 밀기 $u_0 = 2$ 와 함께) 클리핑된 에너지 펌핑 $u = \textrm{clip}(-k_E (E - E^*)\dot\vartheta, -2, 2)$ 를 가하고 $|\textrm{wrap}(\vartheta)| \leq 0.35$ 안에 들어오면 직립 LQR 제어기 $u = \textrm{clip}(-\mathbf{K}_\infty \mathbf{x}, -2, 2)$ 로 전환하는 하이브리드 제어기를 구현하십시오. $(\pi, 0)$ 에서 출발한 200스텝 수익을 iLQR의 수익과 비교하십시오.

<!--en:3ae20b74-->
1. [code] **MPC의 지평 길이와 종료 비용**. `mpc_action`은 최소 `H_min` $= 25$ 스텝 구간에 걸쳐 이동된 계획을 재최적화하며, 그 계획이 꼭대기를 놓치면 `H_mpc` $= 60$ 스텝($3\text{ s}$) 길이의 새 스윙업을 계획합니다.
    1. `H_mpc` $\in \{15, 25, 40, 60\}$ 에 대해 이 절의 $\Delta\dot\vartheta = +2.2$ 실험을 반복하십시오. 어떤 지평 길이들에서 MPC가 진자를 다시 꼭대기로 올려놓습니까? 이를 기준 스윙업이 꼭대기에 닿는 데 걸리는 스텝 수와 비교하고, 짧은 지평이 왜 계획기를 바닥 근처에 가두는지 설명하십시오.
    1. `ilqr_swingup`의 종료 비용 행렬 $q_T \mathbf{Q}_{\textrm{base}}$ 를 직립 평형점에서 `riccati_lqr`로 계산한 무한 지평 DARE 행렬 $\mathbf{P}_\infty$ 로 바꾸십시오. 이미 직립 유역 안에 들어와 있는 초기 상태($|\vartheta_0| \leq 0.35$)들에 대해서는 종료 비용을 $\mathbf{x}_H^\top \mathbf{P}_\infty \mathbf{x}_H$ 로 둔 이동 구간 LQR 제어기가 앞보기 길이가 단 한 스텝($H = 1$)일 때조차 *정확한* 무한 지평 최적 제어 $\mathbf{u}_t^* = -\mathbf{K}_\infty \mathbf{x}_t$ 를 산출함을 보이십시오.

<!--en:b2493278-->
1. **Pontryagin 공상태와 가치 그레이디언트**. $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ 가 매끄러운 결정론적 시스템이고 $J = \sum_{t=0}^{H-1} c(\mathbf{x}_t, \mathbf{u}_t) + c_H(\mathbf{x}_H)$ 라 합시다. 제약 조건 $\mathbf{x}_{t+1} - f(\mathbf{x}_t, \mathbf{u}_t) = \mathbf{0}$ 에 대해 (*공상태*(costates) 또는 *수반 변수*(adjoints)라 불리는) 라그랑주 승수 $\boldsymbol{\lambda}_1, \ldots, \boldsymbol{\lambda}_H \in \mathbb{R}^d$ 를 도입합시다.
    1. 라그랑주 함수 $\mathcal{L} = J + \sum_{t=0}^{H-1} \boldsymbol{\lambda}_{t+1}^\top (f(\mathbf{x}_t, \mathbf{u}_t) - \mathbf{x}_{t+1})$ 을 $\mathbf{x}_t$ 와 $\mathbf{u}_t$ 에 대해 미분하여 역방향 수반 방정식

       $$\boldsymbol{\lambda}_H = \nabla_{\mathbf{x}} c_H(\mathbf{x}_H), \qquad \boldsymbol{\lambda}_t = \nabla_{\mathbf{x}} c(\mathbf{x}_t, \mathbf{u}_t) + \mathbf{A}_t^\top \boldsymbol{\lambda}_{t+1},$$

       과 그레이디언트 $\nabla_{\mathbf{u}_t} J = \nabla_{\mathbf{u}} c(\mathbf{x}_t, \mathbf{u}_t) + \mathbf{B}_t^\top \boldsymbol{\lambda}_{t+1}$ 을 유도하십시오 :cite:`Pontryagin.Boltyanskii.Gamkrelidze.ea.1962`.
    1. 이 역방향 수반 점화식을 `ilqr_swingup` 역방향 패스의 1차 벡터 $\mathbf{v}_{\mathbf{x},t}$ 및 $q_{v,t}$ (그리고 :numref:`sec_bptt` 의 시간을 통한 역전파)와 비교하십시오. iLQR의 2차 헤세 점화식 $\mathbf{V}_{\mathbf{x}\mathbf{x},t}$ 는 1차 시간을 통한 역전파 너머에 무엇을 더해 줍니까?

<!--en:5c578ac8-->
[토론](https://d2l.discourse.group/t/36887)

<!--en:964cfee6-->
최적 제어, LQR 및 모델 예측 제어<br>**선형 이차 조절 · 역방향 Riccati 점화식 · 국소 선형화 · 반복적 LQR · 이동 구간 MPC**

<!--en:0fe41d6b-->
::: {.slide title="연속 상태 공간과 벨만의 차원의 저주"}

<!--en:b0445376-->
[동기 및 핵심 직관]{.kicker}

<!--en:519a32a5-->
- **차원의 저주**: $d$ 개의 상태 좌표를 각각 $100$ 개 구간으로 이산화하면 $100^d$ 개의 격자 칸이 필요하다($d = 14$ 인 7관절 로봇 팔에서 $10^{28}$ 개).

<!--en:5f7aa81b-->
- **Kalman의 대수적 통찰(1960)**: 선형 동역학과 이차 단계 비용은 단 $d(d+1)/2$ 개의 고유 원소만 갖는 정확한 이차 가치 함수 $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ 를 보존한다.

<!--en:becc2d74-->
::: {.slide title="선형 이차 조절기 (LQR) 문제"}

<!--en:e82de56e-->
[선형 동역학과 이차 비용]{.kicker}

<!--en:b1606d16-->
- **동역학 및 페널티**: $\mathbf{A}, \mathbf{B}$ 가 상태 진화를 지배하며, $\mathbf{Q} \succeq \mathbf{0}$ 은 상태 오차에, $\mathbf{R} \succ \mathbf{0}$ 은 제어 노력에 엄격한 페널티를 매긴다.

<!--en:7be432e0-->
::: {.slide title="정확한 연속 동적 계획법"}

<!--en:3b1a2852-->
[벨만 백업 전개하기]{.kicker}

<!--en:f853f082-->
$t = H$ ($\mathbf{P}_H = \mathbf{Q}_H$)로부터 역방향 귀납법으로 스텝 $t+1$ 의 잔여 누적 비용이 이차 형식 $V_{t+1}(\mathbf{x}') = {\mathbf{x}'}^\top\mathbf{P}_{t+1}\mathbf{x}'$ 이라 가정하면 벨만 최적 방정식은 다음과 같이 된다:

<!--en:100e9be2-->
- **$\mathbf{u}$ 에 대한 강볼록 이차식**: 행동 가치 대괄호 식 $Q_t(\mathbf{x}, \mathbf{u})$ 를 전개하면 $\mathbf{x}$ 이차항, 교차항 $2\mathbf{u}^\top\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}\mathbf{x}$, 제어 이차항 $\mathbf{u}^\top(\mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B})\mathbf{u}$ 로 묶인다.

<!--en:7d5edaaf-->
- **1차 최적 조건**: $\nabla_{\mathbf{u}} Q_t(\mathbf{x}, \mathbf{u}) = 2(\mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B})\mathbf{u} + 2\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}\mathbf{x} = \mathbf{0}$ 으로 두면 백업이 닫힌 형태로 해석적으로 풀린다.

<!--en:4f00e5de-->
::: {.slide title="역방향 Riccati 점화식과 이득 행렬"}

<!--en:bcdef964-->
[닫힌 형태 선형 상태 피드백]{.kicker}

<!--en:757c5394-->
- **세 가지 구조적 성질**: (1) 스텝당 $O(d^3 + m^3)$ 연산; (2) $\mathbf{K}_t$ 는 초기 상태 $\mathbf{x}_0$ 와 무관; (3) 가산 가우스 잡음 $\mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ 는 $\mathbf{K}_t$ 를 바꾸지 않음(*확실성 등가*).

<!--en:0e33df82-->
::: {.slide title="이중 적분기: PD 제어기를 유도하는 LQR" layout="tight"}

<!--en:5bb47a6b-->
[무한 지평 정상 피드백]{.kicker}

<!--en:01b93a7d-->
::: {.slide title="이중 적분기: PD 제어기를 유도하는 LQR (계속)" layout="tight"}

<!--en:5bb47a6b-2-->
[무한 지평 정상 피드백]{.kicker}

<!--en:1453b7fd-->
가속도 $u_t$ 로 구동되는 1차원 차량 $\mathbf{x}_t = (p_t, v_t)^\top$ 에 `riccati_lqr`을 적용하면 비례-미분(PD) 제어기 $u_t^* = -k_p p_t - k_v v_t$ 가 자동으로 유도된다:

<!--en:20e15f8f-->
- **점근 안정성**: $H \to \infty$ 일 때 $\mathbf{P}_t \to \mathbf{P}_\infty$ (이산 대수 Riccati 방정식)로 수렴하며 $\mathbf{A} - \mathbf{B}\mathbf{K}_\infty$ 의 모든 고윳값을 단위원 내부($\rho < 1$)에 배치한다.

<!--en:c047ff2f-->
::: {.slide title="제어 비용 페널티 대 감쇠 속도"}

<!--en:4db807b3-->
[이중 적분기의 폐루프 궤적]{.kicker}

<!--en:338b2db6-->
초기 위치 $\mathbf{x}_0 = (1, 0)^\top$ 에서 제어 페널티 $R \in \{0.01, 0.10, 1.00\}$ 을 스윕하면 $\mathbf{R}$ 이 구동기 노력과 수렴 속도를 어떻게 맞바꾸는지 드러난다:

<!--en:b0cb2959-->
- **저렴한 제어($R = 0.01$)**: 높은 이득 $\mathbf{K}_\infty = [7.613, 4.585]$ 가 상태 오차를 빠르게 수축시킨다($\rho = 0.761$, 비용 가치 $P_{00} = 6.02$).

<!--en:071055c2-->
- **비싼 제어($R = 1.00$)**: 완만한 이득 $\mathbf{K}_\infty = [0.930, 1.395]$ 가 천천히 제동한다($\rho = 0.930$, 비용 가치 $P_{00} = 15.00$).

<!--en:33c15fab-->
::: {.slide title="Pendulum-v1 연속 제어 벤치마크"}

<!--en:0a6dd942-->
[비선형 제어 벤치마크]{.kicker}

<!--en:5981ea43-->
- **심한 부족 구동**: 모터 토크는 $u_t \in [-2, 2]$ 로 제한되는 반면 수평($\vartheta = \pi/2$)에서의 최대 중력 토크는 $\frac{1}{2}mgl = 5 > 2$ 이다.

<!--en:347d6790-->
- **단계 비용 및 균형 기준선**: $c_t = \vartheta_t^2 + 0.1\,\dot{\vartheta}_t^2 + 0.001\,u_t^2$; 무작위 플레이는 $\approx -1{,}200$ 점인 반면 스윙업 후 균형 유지는 무작위 출발 평균 **약 $-200$ 이상**을 기록한다.

<!--en:58f3bf72-->
::: {.slide title="평형점 주위에서의 비선형 물리계 선형화"}

<!--en:97b94b3f-->
[1차 테일러 근사]{.kicker}

<!--en:87cbcc76-->
고정점 $f(\mathbf{x}^*, u^*) = \mathbf{x}^*$ 근방에서 매끄러운 비선형 시스템 $\mathbf{x}_{t+1} = f(\mathbf{x}_t, u_t)$ 에 1차 테일러 전개를 적용하면 $(\delta\mathbf{x}_t, \delta u_t)$ 에 대한 국소 선형 모델을 얻는다:

<!--en:550f9f3d-->
- **`Pendulum-v1`의 직립 평형점**: $u^* = 0$ 인 $(\vartheta^*, \dot{\vartheta}^*) = (0, 0)$ 에서 $\sin\vartheta_t \approx \vartheta_t$ 를 통해 불안정한 꼭대기 안장점 주위의 정확한 국소 선형 모델 $(\mathbf{A}_p, \mathbf{B}_p)$ 를 얻는다.

<!--en:f8ac0d72-->
::: {.slide title="국소 LQR을 통한 직립 진자 안정화"}

<!--en:d8688f4d-->
[불안정 고윳값을 단위원 내부로 이동시키기]{.kicker}

<!--en:c7255ef2-->
직립 평형점 $\vartheta = 0$ 에서 `Pendulum-v1`의 정확한 야코비 행렬 $(\mathbf{A}_p, \mathbf{B}_p)$ 를 계산해 Riccati 점화식을 실행하면 안장점이 안정화된다:

<!--en:8e266f8d-->
- **개루프 불안정성 대 폐루프 안정성**: 개루프 야코비 행렬은 불안정 고윳값 $\lambda_1 = 1.2133 > 1$ (기울기가 스텝당 $21\%$ 성장)을 갖지만, LQR 이득 $\mathbf{K}_\infty = [19.693, 5.263]$ 가 두 고윳값을 단위원 안쪽($0.8537$ 및 $0.2467$)으로 끌어당긴다.

<!--en:36d0f5ab-->
::: {.slide title="국소 LQR이 실패하는 지점: 토크 포화"}

<!--en:8da34ba4-->
[부족 구동과 포획 유역]{.kicker}

<!--en:94fe11da-->
중력은 $\frac{1}{2}mgl\sin\vartheta = 5\sin\vartheta$ 토크로 진자를 당기지만 모터는 $|u_t| \leq 2$ 로 제한되어 정적 유지 경계가 $|\vartheta| = \arcsin(2/5) \approx 0.412\text{ rad}$ ($23.6^\circ$)에 형성된다:

<!--en:0c650c16-->
- **뚜렷한 유역 임곗값**: $\vartheta_0 = 0.20$ 또는 $0.40\text{ rad}$ 에서 출발하면 클리핑된 선형 LQR이 막대를 잡아 $\vartheta_{200} = 0.000\text{ rad}$ 에 세운다.

<!--en:ce823331-->
- **유역 밖에서의 실패**: $\vartheta_0 = 0.50\text{ rad}$ ($5\sin 0.50 = 2.40 > 2$)나 바닥($\vartheta_0 = \pi$)에서는 최대 토크 $u = -2$ 로도 중력을 못 이겨 다중 스윙 **에너지 펌핑**이 필요하다($0.60\text{ rad}$ 도 추락 후 요행으로만 잡힘).

<!--en:b2e8a7f7-->
::: {.slide title="반복적 LQR (iLQR): 궤적 선형화"}

<!--en:99799131-->
[가우스-뉴턴 궤적 최적화]{.kicker}

<!--en:fce7b53d-->
- **매끄러운 토크 압축**: $u_t = 2\tanh(v_t)$ 가 미분 가능하게 $u_t \in (-2, 2)$ 를 강제한다.

<!--en:ef69c0d5-->
- **역방향 Riccati + 순방향 선 탐색**: 시변 야코비 행렬 $(\mathbf{A}_t, \mathbf{B}_t)$ 를 계산해 역방향으로 $(k_t, \mathbf{K}_t)$ 를 풀고 백트래킹 $\alpha$ 로 실제 비선형 물리를 롤아웃한다.

<!--en:fe085d34-->
::: {.slide title="다단계 에너지 펌핑을 발견하는 iLQR" layout="tight"}

<!--en:87b66eb8-->
[바닥으로부터의 비선형 스윙업]{.kicker}

<!--en:ae54042f-->
아래로 늘어진 평형점 $(\pi, 0)$ 에서 출발해 35회 반복 만에 iLQR은 $H = 80$ 스텝($4.0\text{ s}$)에 걸친 3단계 스윙업·포획 궤적을 찾아낸다:

<!--en:f71d0087-->
- **스텝 0–10(백스윙)**: 왼쪽으로 밀어($u_0 = -1.78$) $\vartheta_{10} = 2.65\text{ rad}$ 에 도달한다.

<!--en:70870944-->
- **스텝 10–30(에너지 펌핑)**: 토크를 반전시켜($u_{20} = +1.68$) 바닥을 통과해 $\vartheta_{30} = 4.04\text{ rad}$ 까지 올린다.

<!--en:40ab622b-->
- **스텝 30–80(채찍질 및 포획)**: 다시 반전시켜($u_{40} = -1.83$) 상승 중 $\dot{\vartheta}_{40} = -4.44\text{ rad/s}$ 를 유지한 뒤 제동하여 $\vartheta_{80} = 0.0001\text{ rad}$ 에 멈춘다.

<!--en:db3d3971-->
::: {.slide title="다단계 에너지 펌핑을 발견하는 iLQR (계속)"}

<!--en:87b66eb8-2-->
[바닥으로부터의 비선형 스윙업]{.kicker}

<!--en:53bae74d-->
아래로 늘어진 출발점부터 직립 포획 상태까지 10스텝 간격으로 출력한 스윙업 궤적:

<!--en:f5f1f813-->
::: {.slide title="개루프 대 TV-LQR 대 이동 구간 MPC"}

<!--en:845a98a8-->
[궤적 계획에서 폐루프 제어로]{.kicker}

<!--en:f72870f8-->
1. **개루프($u_t = \bar{u}_t$)**: 상태 $\mathbf{x}_t$ 를 보지 않고 사전 계산된 토크만 가하므로 작은 충격에도 불안정 꼭대기 안장점에서 쓰러진다.

<!--en:90d2aeaa-->
2. **TV-LQR($v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$)**: 온라인 비용 0으로 경로 주위에 국소 피드백 관을 씌우지만 관 밖으로 밀려나면 실패한다.

<!--en:11787734-->
3. **이동 구간 MPC**: 매 스텝 측정된 $\mathbf{x}_t$ 에서 이전 계획을 한 스텝 당긴 웜스타트로 iLQR을 다시 풀어 $u_{t|t}^*$ 만 가하고 $t+1$ 에서 재계획한다(웜스타트가 꼭대기를 놓치면 60스텝 새 스윙업을 계획).

<!--en:14f9d41a-->
::: {.slide title="t = 45 충격에 대한 외란 제거 성능" layout="tight"}

<!--en:16d9137a-->
[개루프, TV-LQR 및 MPC 시험]{.kicker}

<!--en:44b82a94-->
진자가 포획 유역으로 막 올라서려는 스텝 $t = 45$ 에 외부 각속도 충격 $\Delta\dot{\vartheta} \in \{0.0, +0.5, +2.2\}\text{ rad/s}$ 를 가하면 세 제어기가 뚜렷이 구분된다:

<!--en:6990b962-->
::: {.slide title="t = 45 충격에 대한 외란 제거 성능 (계속)" layout="tall-output"}

<!--en:16d9137a-2-->
[개루프, TV-LQR 및 MPC 시험]{.kicker}

<!--en:8097d6eb-->
각 충격 아래 세 제어기의 최종 각도와 수익:

<!--en:38c7aac4-->
::: {.slide title="위상 평면도와 강한 충격으로부터의 복구"}

<!--en:caa4028d-->
[온라인 재계획이 필수적인 이유]{.kicker}

<!--en:1c64d539-->
아래 세 패널을 비교하면 국소 LQR, 궤적 최적화, 이동 구간 재계획이 어떻게 맞물리는지 알 수 있다:

<!--en:b7118125-->
- **중간 충격($\Delta\dot{\vartheta} = +0.5$)**: 개루프는 추락($\vartheta_{120} = -2.94$)하지만 TV-LQR과 MPC는 선형 관 안에서 섭동을 흡수한다($\vartheta_{120} = 0.000$).

<!--en:4cb7cdc2-->
- **강한 충격($\Delta\dot{\vartheta} = +2.2$)**: 상승을 가로막아 TV-LQR은 이전 계획 주위 선형 피드백이 포화되며 실패($\vartheta_{120} = +1.96$)하지만, **MPC는 웜스타트 계획이 꼭대기를 놓친 것을 감지해 새 스윙업을 계획하여 $\vartheta_{120} = 0.000$ 을 복원한다**.

<!--en:6f19a7bd-->
::: {.slide title="고전 최적 제어 대 강화 학습"}

<!--en:92be91c3-->
[두 분야를 잇는 통합 사전]{.kicker}

<!--en:933f09ed-->
- **변수 및 목적 함수**: 최적 제어는 $(\mathbf{x}_t, \mathbf{u}_t) \in \mathbb{R}^d \times \mathbb{R}^m$ 위에서 단계 비용 $\sum_t c(\mathbf{x}_t, \mathbf{u}_t)$ 를 최소화하고, RL은 할인 수익 $\mathbb{E}[\sum_t \gamma^t r(s_t, a_t)]$ 를 최대화한다.

<!--en:726d12c5-->
- **백업**: $\mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ 위의 Riccati 점화식은 $V(s), Q(s, a)$ 위의 벨만 연산자 $\mathcal{T}$ 에 대응한다.

<!--en:49549736-->
- **미지의 물리**: 시스템 식별 + MPC는 모델 기반 RL(§{sec_model_based}) 및 모델 프리 정책 경사(§{sec_policygradient})로 곧바로 이어진다.

<!--en:46bca58d-->
::: {.slide title="개념 점검: LQR, iLQR 및 MPC"}

<!--en:929b7671-->
[이해도 점검]{.kicker}

<!--en:b28f9f39-->
Riccati 백업, 토크 포화, 이동 구간 제어에 대한 직관을 점검해 보자:

<!--en:799e1572-->
1. **Riccati 차원**: 상태 차원이 $d = 36$ 인 휴머노이드 로봇에서 축당 $10$ 구간짜리 거친 격자와 대칭 Riccati 행렬 $\mathbf{P}_t$ 는 각각 몇 개의 원소를 필요로 하는가?

<!--en:8b11b9a3-->
2. **확실성 등가**: 영평균 가우스 돌풍 $\mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ 가 선형 이중 적분기 $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$ 를 흔들 때 최적 피드백 이득 $\mathbf{K}_t$ 는 어떻게 변하는가?

<!--en:7699d875-->
3. **TV-LQR 대 MPC**: $t = 45$ 에서의 $+0.5\text{ rad/s}$ 충격에서는 TV-LQR이 복구했는데 $+2.2\text{ rad/s}$ 충격에서는 왜 완전히 실패했는가?

<!--en:557b98b6-->
**정답:**

<!--en:be245716-->
1. 축당 10구간 격자는 $10^{36}$ 개의 칸이 필요한 반면, $\mathbf{P}_t \in \mathbb{R}^{36 \times 36}$ 는 고유한 숫자가 $d(d+1)/2 = 36 \times 37 / 2 = 666$ 개뿐이다.

<!--en:3b675c10-->
2. $\mathbf{K}_t$ 는 전혀 변하지 않는다. $\mathbb{E}[(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u} + \mathbf{w})^\top\mathbf{P}_{t+1}(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u} + \mathbf{w})]$ 에서 $\mathbf{w}$ 의 일차 교차항은 사라지고 $\mathbb{E}[\mathbf{w}^\top\mathbf{P}_{t+1}\mathbf{w}] = \textrm{tr}(\mathbf{P}_{t+1}\boldsymbol{\Sigma})$ 는 $\mathbf{u}$ 와 무관한 상수만 더하기 때문이다.

<!--en:3e196cab-->
3. $+0.5\text{ rad/s}$ 충격은 막대를 기준 궤적 주위의 국소 선형 관 안에 남겼지만, $+2.2\text{ rad/s}$ 는 토크가 포화되어 완전히 새로운 다중 스윙 에너지 펌핑(MPC가 재계획)이 필요한 아래쪽으로 막대를 떨어뜨렸기 때문이다.

<!--en:bf971734-->
::: {.slide title="요약: 고전 최적 제어 기법들"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:a026a255-->
| 기법 | 동역학 및 비용 모델 | 정책 형태 및 역량 |

<!--en:44776645-->
| **유한/무한 지평 LQR** | 선형 $\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$, 이차 $\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$ | 역방향 Riccati 점화식을 통한 정확한 선형 피드백 $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ |

<!--en:2f6b126b-->
| **국소 평형점 LQR** | 고정점 $(\mathbf{x}^*, u^*)$ 에서의 야코비 선형화 $(\mathbf{A}, \mathbf{B})$ | 구동기 포화 한계 내부에서 불안정 평형점을 국소 안정화 |

<!--en:7c20eacc-->
| **반복적 LQR (iLQR)** | 기준 롤아웃을 따른 시변 야코비 행렬 $(\mathbf{A}_t, \mathbf{B}_t)$ | 역방향 Riccati + 선 탐색으로 비선형 다중 스윙 궤적 발견 |

<!--en:405cc2b2-->
| **TV-LQR 추종** | 기준 $(\bar{\mathbf{x}}_t, \bar{v}_t)$ 주위의 선형 섭동 관 | 작은 외란에 대한 폐루프 피드백 $v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$ |

<!--en:43d673c8-->
| **이동 구간 MPC** | 매 스텝 $\mathbf{x}_t$ 에서 온라인으로 유한 지평 최적화 재풀이 | 전역 폐루프 복구; 큰 충격 뒤 새로운 스윙업 재계획 |
