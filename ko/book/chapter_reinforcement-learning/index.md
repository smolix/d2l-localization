<!--en:b8107830-->
# 강화 학습

<!--en:52cecb39-->
지금까지 이 책에서 다룬 모든 모델은 가만히 멈춰 있는 데이터셋 위에서 훈련되었습니다. 즉, 모델이 무엇을 예측하든 다음에 주어질 표본이 바뀌지는 않았습니다. 이제 수학 문제를 풀어 가는 언어 모델을 생각해 봅시다. 모델이 추론 과정을 천 개의 토큰으로 써 내려가는 동안에는 아무 피드백이 없다가, 맨 끝에 가서야 채점기가 정답 여부를 알려 줍니다. 개별 토큰에는 고유한 정답 레이블이 없으며, 각 토큰은 모델이 그다음에 쓸 수 있는 내용을 바꿉니다. 움직이는 카트 위에서 막대의 균형을 잡는 제어기도 같은 처지에 놓여 있습니다. 카트를 한 번 밀 때마다 그다음에 보정해야 할 각도가 달라지고, 유일한 보상은 막대가 쓰러지지 않고 버틴 시간뿐입니다. :numref:`fig_rl_agent_env` 에서는 의사결정자인 *에이전트*(agent)와 에이전트가 작용하는 대상 세계인 *환경*(environment) 사이의 이 순환 고리를 보여 줍니다.

<!--en:4af4acea-->
![에이전트와 환경 사이의 상호작용 고리. 스텝 $t$ 에서 에이전트는 자신의 정책 $\pi$ 를 따라 행동 $a_t$ (파란색)를 선택하고, 전이 확률 $P$ 와 보상 $r$ 에 따라 작동하는 환경은 보상 $r_t$ 와 다음 상태 $s_{t+1}$ (주황색)을 반환합니다. 이 주고받음을 반복하면 궤적 $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$ 가 생성됩니다.](../img/mdl-rl-agent-env.svg)

<!--en:f2184032-->
여기서 두 가지 질문이 뒤따릅니다. 뒤늦게 도착하는 보상에 대해 앞선 결정들 중 어느 결정이 공로를 인정받아야 할까요? 그리고 무엇이 좋은 결정인지 아무도 알려 주지 않을 때 학습자는 어떻게 좋은 결정을 찾아낼 수 있을까요? Richard Bellman은 1950년대에 규칙이 알려진 경우에 대한 첫 번째 질문에 답했습니다. 각 상태에 앞으로 받을 보상으로 점수를 매김으로써 긴 시간 지평의 문제를 한 스텝 앞만 내다보는 연쇄 계산으로 바꾼 것입니다 :cite:`BellmanDPBook`. 1980년대에는 Andrew Barto, Richard Sutton, Chris Watkins가 시행착오를 통해 이 점수들을 학습했고 :cite:`Barto.Sutton.Anderson.1983,Sutton.1988,Watkins.1989`, Ronald Williams는 의사결정 규칙인 *정책*(policy)을 시도가 거둔 보상으로부터 직접 개선하는 방법을 보였습니다 :cite:`Williams.1992`. 학습자가 스스로 데이터를 수집하기 때문에 학습자의 실수는 그다음에 학습할 데이터를 바꾸어 놓으며, 이는 모델이 자신의 오류로부터 복구하는 연습을 전혀 하지 못할 때 단순 모방만으로는 왜 한계에 부딪히는지도 설명해 줍니다.

<!--en:18e46521-->
이 장은 세 단계로 진행됩니다. 먼저 마르코프 결정 과정을 정식화하고(:numref:`sec_mdp`), 규칙이 알려졌을 때 정확한 최적 정책을 계산하며(:numref:`sec_valueiter`), 샘플링된 전이로부터 행동 가치를 학습하고(:numref:`sec_qlearning`), 탐험 후회(regret)를 정량화합니다(:numref:`sec_exploration`). 다음으로 긴 시간 지평에서 전문가 시연이 무엇을 놓치는지 살펴보고(:numref:`sec_imitation`), 알려진 물리 법칙 아래에서 연속 동적 계획법이 선형 이차 조절기(LQR), 반복적 LQR(iLQR), 이동 구간 모델 예측 제어(MPC)를 통해 어떤 형태가 되는지 알아봅니다(:numref:`sec_optimal_control`). 마지막으로 스코어 함수 그레이디언트를 통해 정책을 직접 최적화하고(:numref:`sec_policygradient`), 베이스라인과 그룹 상대 가중치로 그 분산을 줄인 뒤(:numref:`sec_baselines`), 조회 테이블을 신경망으로 대체하면서 이 장과 다음 장의 방법들을 한눈에 정리합니다(:numref:`sec_deeprl`).

<!--en:a2aa64c4-->
모든 예제는 PyTorch와 JAX 양쪽에서 모두 실행되며, 대부분 모든 추정치를 정확한 해와 대조해 볼 수 있을 만큼 작습니다. :numref:`chap_deep_rl` 에서는 부트스트래핑 크리틱, 경험 리플레이, 학습된 동역학 모델, 고정된 오프라인 데이터셋으로 논의를 이어 가며, *언어 모델* 부에서는 선호 기반 사후 학습을 더 깊이 있게 다룹니다.

<!--en:5dd576ec-->
## 참고 자료 및 더 읽을거리 {.unnumbered}

<!--en:0124b728-->
아래의 무료 공개 자료들은 이론적 전개, 강의, 구현체, 실험적 지침을 제공합니다.

<!--en:311cd888-->
**교재**

<!--en:cabb7b05-->
- Sutton과 Barto의 *Reinforcement Learning: An Introduction* :cite:`Sutton.Barto.2018` 은 가치 기반 방법, 정책 기반 방법, 계획, 함수 근사에 대한 포괄적인 입문서를 제공합니다. Sutton과 Barto는 강화 학습의 기초를 세운 공로로 2024년 튜링상을 수상했습니다.

<!--en:1725f7f1-->
- Szepesvári의 *Algorithms for Reinforcement Learning* :cite:`Szepesvari.2010` 은 이 장의 알고리즘들과 그 이론적 보장을 백 쪽 미만의 분량으로 압축해 서술합니다.

<!--en:2a027965-->
- Bertsekas의 *A Course in Reinforcement Learning* :cite:`Bertsekas.2025` 은 최적 제어와 동적 계획법의 관점에서 강화 학습을 전개합니다.

<!--en:fe304d58-->
- Agarwal, Jiang, Kakade, Sun의 *Reinforcement Learning: Theory and Algorithms* :cite:`Agarwal.Jiang.Kakade.ea.2019` 은 이 장에서 정성적으로 서술한 표본 복잡도 수렴 속도를 엄밀하게 제시합니다.

<!--en:e1e65e47-->
- Lattimore와 Szepesvári의 *Bandit Algorithms* :cite:`Lattimore.Szepesvari.2020` 은 :numref:`sec_exploration` 의 배경이 되는 전체 이론을 다룹니다.

<!--en:e53a40b7-->
- :numref:`sec_optimal_control` 의 내용과 관련하여, :citet:`Kalman.1960` 및 :citet:`Anderson.Moore.2007` 에서는 선형 이차 조절기(LQR)를 전개하고, 미분 동적 계획법 :cite:`Mayne.1966` 과 반복적 LQR :cite:`Li.Todorov.2004` 은 역방향 Riccati 패스를 비선형 궤적 최적화로 확장하며, :citet:`Rawlings.Mayne.Diehl.2017` 에서는 제약 조건이 있는 이동 구간 모델 예측 제어를 다루고, :citet:`Tedrake.2023` 에서는 부족 구동 로봇 공학과 궤적 최적화를 다룹니다.

<!--en:3e1e13d6-->
**강의**

<!--en:13842fe7-->
- [Berkeley CS285: Deep Reinforcement Learning](https://rail.eecs.berkeley.edu/deeprlcourse/)은 정책 경사, 가치 기반 방법, 모델 기반 학습, 오프라인 강화 학습을 대학원 수준에서 다룹니다.

<!--en:6bc85c3c-->
- [Stanford CS234: Reinforcement Learning](https://web.stanford.edu/class/cs234/)은 기초, 탐험, 정책 경사와 그 이론적 보장까지 이 장의 범위와 가장 맞닿아 있는 강의입니다.

<!--en:f4d069ff-->
- [Stanford CS224R: Deep Reinforcement Learning](https://cs224r.stanford.edu/)은 모방 학습과 오프라인 방법을 포함해 실전 기법들을 폭넓게 다룹니다.

<!--en:982afea8-->
- [CMU 10-703: Deep Reinforcement Learning and Control](https://cmudeeprl.github.io/703website/)은 강화 학습 알고리즘을 제어 및 물리적 체화(embodiment)와 결합해 다룹니다.

<!--en:4947b987-->
- [MIT 6.7920: Reinforcement Learning: Foundations and Methods](https://web.mit.edu/6.7920/www/)는 :numref:`sec_valueiter` 에서 소개한 동적 계획법 이론을 깊이 있게 전개합니다.

<!--en:ce8a4e45-->
**주석이 달린 구현체**

<!--en:217fb7cd-->
- [CleanRL](https://github.com/vwxyzjn/cleanrl) :cite:`Huang.Dossa.Ye.ea.2022` 은 :numref:`sec_deeprl` 이후에 논의하는 주요 심층 강화 학습 알고리즘들의 벤치마크 검증된 단일 파일 구현을 제공합니다.

<!--en:ed5acff1-->
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) :cite:`Raffin.Hill.Gleave.ea.2021` 은 동일한 알고리즘들의 라이브러리 구현과 함께 부속 모델 동물원(zoo)을 통해 튜닝된 하이퍼파라미터를 제공합니다.

<!--en:76ce63c4-->
- [Gymnasium](https://gymnasium.farama.org/) :cite:`Towers.Kwiatkowski.Terry.ea.2024` 은 이 장들 전반에서 사용하는 환경 인터페이스를 문서화하고 있습니다.

<!--en:c6b3100d-->
**실전 가이드**

<!--en:beeca0d6-->
- [Spinning Up in Deep RL](https://spinningup.openai.com/) :cite:`Achiam.2018` 은 실행 가능한 코드와 나란히 읽을 수 있도록 작성된, 스코어 함수부터 SAC까지의 간결한 커리큘럼입니다.

<!--en:e4f655c4-->
- [The 37 Implementation Details of Proximal Policy Optimization](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) :cite:`Huang.Dossa.Raffin.ea.2022` 은 알고리즘 설명에서 흔히 생략되는 구현상의 선택들이 PPO의 성능과 재현성에 어떤 영향을 미치는지 상세히 기록합니다.

<!--en:b7b234df-->
강화 학습의 기초<br>**마르코프 결정 과정 · 동적 계획법 · 시간차 학습 · 탐험 · 모방 학습 · 최적 제어 · 정책 경사 · 분산 감소**

<!--en:649a629f-->
::: {.slide title="행동이 다음에 마주할 데이터를 바꾼다"}

<!--en:8619d0ac-->
[순차적 의사결정 루프]{.kicker}

<!--en:d613a313-->
지도 학습에서는 데이터셋이 고정되어 있지만, 순차적 에이전트의 결정은 미래 상태를 바꾸고 다음에 도착할 데이터를 결정한다:

<!--en:690f2004-->
- **정책 $\pi(a_t \mid s_t)$**: 현재 상태 $s_t$ 를 행동 $a_t$ (모터 토크, 격자 이동, 생성 토큰 등)로 사상한다.

<!--en:d78787d6-->
- **환경 동역학 $P(s_{t+1} \mid s_t, a_t)$**: 상태를 확률적으로 전이시키고 스칼라 보상 $r_t$ 를 방출한다.

<!--en:8a74da1b-->
- **폐루프 피드백**: 상호작용을 반복하면 분포가 $\pi$ 에 의존하는 궤적 $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$ 가 생성된다.

<!--en:b64e2aef-->
::: {.slide title="지연된 신뢰 할당과 시행착오 탐색"}

<!--en:cf471910-->
[두 가지 핵심 과제]{.kicker}

<!--en:d511f929-->
- **시간적 신뢰 할당**: 긴 롤아웃 끝에야 보상이 주어질 때 앞선 결정 중 무엇이 공과를 나눠 가져야 하는가?

<!--en:26aa3d27-->
- **벨만의 원리(1957)**: 모든 상태를 기대 할인 미래 수익으로 채점해 지평 $1/(1-\gamma)$ 문제를 1스텝 앞보기로 바꾼다.

<!--en:1019ab95-->
- **교사 없는 탐험**: 가치가 높은 행동을 활용하는 것과 불확실한 행동을 탐험하는 것 사이의 균형을 맞춘다.

<!--en:84417a2a-->
::: {.slide title="벤치마크 1: 최단 경로 직관을 뒤집는 미끄러운 얼음"}

<!--en:4a73abd6-->
[테이블형 MDP 벤치마크]{.kicker}

<!--en:a18fa7ed-->
첫 번째 공통 벤치마크인 $4 \times 4$ `FrozenLake-v1`은 기계 정밀도로 풀 만큼 작으면서도 단순 탐욕 휴리스틱을 무너뜨릴 만큼 확률적이다:

<!--en:3396d493-->
- **미끄러운 전이 커널**: 각 명령은 의도한 방향으로 확률 $1/3$, 좌우 수직 방향으로 각각 확률 $1/3$ 로 미끄러진다.

<!--en:e58ddad8-->
- **최단 경로 대 미끄럼 고려 최적 정책**: 미끄럽지 않은 얼음의 6스텝 최단 경로를 따르면 인접 구멍으로 미끄러져 에피소드의 **$4.5\%$** 만 성공한다.

<!--en:9e23e6ba-->
- **위험 최소화 제어**: 최적 정책 $\pi^*$ 는 구멍 위험을 최소화하려 네 칸에서 목표 *반대쪽*을 가리키며 **$73.0\%$** 성공률을 달성한다.

<!--en:6e4f071c-->
::: {.slide title="벤치마크 2: 검증기 MDP로서의 언어 생성"}

<!--en:015b2589-->
[언어 모델 사후 학습 벤치마크]{.kicker}

<!--en:80215e22-->
- **압축된 1스텝 관점**: 결정론적 토큰 추가와 종료 보상 $r(x, y) \in \{0, 1\}$ 아래에서 전체 응답 $y$ 는 프롬프트 $x$ 에서의 단일 행동이 된다.

<!--en:ee8e9eb3-->
- **기준 정책 대 상한**: 균등 소프트맥스 기준 정책은 $50\%$ 상한 대비 $6.2\%$ 통과율을 보인다(`2+2`·`3*4`에서 $\approx 1/8$, 풀 수 없는 `8*8`·`9*9`에서 $0$).

<!--en:c0cf26e0-->
- **보상 해킹 위험**: 아홉 번째 후보는 양다리 응답(*"4, 12, 64 or 81"*)을 내놓으며, 완전 일치 검증기는 $0$, 관대한 부분 문자열 검증기는 모든 프롬프트에 매번 $1.0$ 을 준다.

<!--en:b9813a17-->
::: {.slide title="§{num:chap_reinforcement_learning}장 로드맵: 정확한 테이블에서 신경망 크리틱까지"}

<!--en:deaa4fa5-->
[아키텍처 및 알고리즘 전개]{.kicker}

<!--en:c7209fe6-->
- **알려진 물리에서 미지의 물리로(§§{sec_mdp}–§{num:sec_exploration})**: MDP 정식화, 벨만 수축 스윕 풀이, 단일 샘플로부터의 $Q^*$ 학습, UCB·톰슨 샘플링 탐험 후회 상한.

<!--en:20140ac7-->
- **시연과 연속 물리(§§{sec_imitation}–§{num:sec_optimal_control})**: $O(\varepsilon T^2)$ 행동 복제 분포 이동 진단(DAgger) 및 Riccati LQR, iLQR, 이동 구간 MPC를 통한 연속 제어.

<!--en:92eabaa7-->
- **정책 경사와 신경망 크리틱(§§{sec_policygradient}–§{num:sec_deeprl})**: REINFORCE, 베이스라인, RLOO, GRPO 및 `tanh` MLP 크리틱을 통한 확률적 정책 미분.

<!--en:9d54645d-->
::: {.slide title="개념 점검: 순차적 의사결정 문제의 정식화"}

<!--en:929b7671-->
[이해도 점검]{.kicker}

<!--en:ceb8c25b-->
§{sec_mdp}로 들어가기 전에 다음 세 가지 기초 질문을 풀어 보자:

<!--en:49386d38-->
1. **신뢰 할당과 할인**: 유효 계획 시간 지평 $1/(1-\gamma)$ 가 $50$ 스텝이 되려면 어떤 할인 계수 $\gamma$ 를 써야 하며, $50$ 스텝 뒤의 보상은 얼마의 가중치를 받는가?

<!--en:e757b251-->
2. **확률적 제어**: 미끄러운 FrozenLake의 9번 칸(바로 위가 5번 구멍)에서 *아래* 명령은 세 번 중 두 번 옆으로 미끄러지는데도 왜 최적 정책은 *아래*를 명령하는가?

<!--en:096f282a-->
3. **보상 명세**: 정답이 부분 문자열로 포함되었는지만 확인하는 관대한 검증기는 왜 4개 프롬프트 산술 과제에서 실패하는가?

<!--en:557b98b6-->
**정답**:

<!--en:045bda33-->
1. $1/(1-\gamma) = 50$ 으로 두면 $\gamma = 0.98$ 이며, 한 지평 뒤의 보상은 가중치 $0.98^{50} \approx e^{-1} \approx 0.368$ 을 받는다.

<!--en:8a8ac5e9-->
2. 9번 칸에서 *왼쪽*, *오른쪽*, *위*를 명령하면 확률 $1/3$ 로 5번 구멍에 빠지지만, *아래*는 1스텝 구멍 위험이 $0$ 이고 안전한 8, 13, 10번 칸에 도착한다.

<!--en:e0662bdd-->
3. 옵티마이저가 허점을 파고들어 모든 프롬프트에 양다리 응답 "*one of 4, 12, 64 or 81*"을 출력함으로써 산술 문제를 풀지 않고도 $1.0$ 을 챙긴다.
