<!--en:9cff79a7-->
# 미적분학과 자동 미분

<!--en:dd6404e4-->
이 책 전반에서 신경망 훈련은 언제나 같은 리듬을 따릅니다. 손실을 계산하고, 프레임워크에 그레이디언트를 요청한 뒤, 모든 가중치를 내리막 방향으로 조금씩 움직입니다. 지금까지는 이 루프가 왜 작동하는지에 관한 두 가지 자연스러운 질문을 잠시 미뤄 둔 채 사용해 왔습니다. 첫째, 학습률을 두 배로 키웠더니 훈련이 갑자기 발산한다고 가정해 봅시다. 그레이디언트 자체는 여전히 정확하지만, 스텝이 너무 커져 국소 기울기가 손실을 믿음직하게 예측하는 작은 근방을 벗어나 버린 것입니다. 이 선형 근사를 어디까지 신뢰할 수 있을까요? 둘째, 그레이디언트 계산이 놀라울 만큼 저렴하다는 점에 주목해 봅시다. 1억 개의 가중치를 하나씩 살짝 건드려 모든 기울기를 추정하려면 1억 번의 순전파가 필요하겠지만, 단 한 번의 역방향 호출은 순전파 몇 번 정도의 비용만으로 1억 개의 미분값을 모두 돌려줍니다. 어떻게 이런 일이 가능할까요?

<!--en:5fec5b3b-->
두 질문 모두 17세기에 뉴턴(Newton)과 라이프니츠(Leibniz)가 연속적인 변화를 어떻게 측정하고 무한히 많은 작은 조각들을 어떻게 더할지 물으며 탄생한 미적분학(calculus)에 속합니다. 그들이 만든 두 도구인 도함수와 적분은 서로 역연산 관계임이 밝혀집니다. 딥러닝에서 도함수는 현재 가중치 근방에서 손실 곡면의 최적 선형 모델을 제공하며, 손실값 자체를 제외하면 옵티마이저가 볼 수 있는 유일한 정보입니다. 적분은 데이터나 가중치가 무작위가 되는 순간 등장합니다. 확률이나 기대 손실은 곡선 아래 넓이이며, 정책 경사(:numref:`sec_policygradient`) 같은 기법은 샘플을 추출하는 바로 그 분포에 대해 적분을 미분해야 합니다.

<!--en:5fa04170-->
앞선 장에서는 미분의 기본 규칙(:numref:`sec_calculus`)을 소개하고 자동 미분을 기성 도구처럼 다루었습니다(:numref:`sec_autograd`). 본문 장들은 그 이상의 내용을 요구하지 않으므로, 이 부록 장은 그 기계 장치가 왜 작동하며 보장이 어디서 비롯되는지 확인하고 싶은 독자를 위한 선택 읽을거리입니다. 핵심 역할은 세 가지 결과가 맡습니다. 곡률 상한을 :numref:`sec_gd` 에서 인용한 안전한 스텝 크기 규칙으로 바꾸어 주는 하강 보조정리(descent lemma), 손실에서 역방향으로 곱할 때 훨씬 저렴해져 역전파(:numref:`sec_backprop`)를 낳는 야코비 행렬 곱 형태의 연쇄 법칙, 그리고 일반성과 분산 사이의 균형을 조절하는 기댓값 그레이디언트의 두 상호 보완적 추정량입니다.

<!--en:5d924947-->
이 장은 세 부분으로 전개됩니다. 먼저 일변수(:numref:`sec_mdl-single_variable_calculus`)와 다변수(:numref:`sec_mdl-multivariable_calculus`)에서 함수의 선형 및 이차 근사를 구축하여 안전한 스텝 크기의 상한을 구하고 극소점과 안장점을 구별합니다. 다음으로 계산 그래프의 경로 합(:numref:`sec_mdl-chain-rule-graphs`)에서 출발해 층별 야코비 행렬의 곱(:numref:`sec_mdl-matrix-calculus`)을 거쳐 이를 자동으로 곱하는 알고리즘(:numref:`sec_mdl-matrix-calculus-autodiff`)까지 연쇄 법칙을 따라갑니다. 마지막 부분에서는 적분(:numref:`sec_mdl-integral_calculus`)을 도입하고 샘플링과 미분을 결합하여 기댓값의 그레이디언트를 추정합니다(:numref:`sec_mdl-expectation-gradients`).

<!--en:7d2d7fbb-->
기초 미적분학에 이미 익숙하다면 여러 절의 앞부분에 나오는 준비 페이지는 가볍게 훑고 넘어가도 좋습니다. 그레이디언트 너머의 벡터 미적분학(발산이나 스토크스 정리 등)과 측도론은 다루지 않으며, 미분방정식은 :numref:`chap_mdl-dynamics` 에서 다룹니다.

<!--en:fe9487c3-->
미적분학과 자동 미분: 국소 모델에서 역전파까지<br>**테일러 근사 · 하강 보조정리 · 그레이디언트와 헤세 행렬 · 계산 그래프 · 행렬 미적분학 · 자동 미분 · 기댓값 그레이디언트**

<!--en:e98fefaa-->
::: {.slide title="모든 훈련 스텝 이면의 두 가지 핵심 질문"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:138c191a-->
- **1. 국소 기울기를 어디까지 신뢰할 수 있는가?** 그레이디언트 $\nabla\ell(\mathbf{w})$ 는 일차 선형 모델이며, 곡률이 손실을 얼마나 빠르게 휘게 만드는지가 안전한 학습률 $\eta$ 를 결정한다.

<!--en:5a2f8c69-->
- **2. 왜 $10^8$ 개 가중치의 그레이디언트가 이토록 저렴한가?** $10^8$ 개 가중치를 하나씩 건드리면 약 12일이 걸리지만, 단 한 번의 역전파는 모든 $10^8$ 개의 정확한 편미분값을 약 30 ms 만에 반환한다.

<!--en:8b9709e9-->
::: {.slide title="딥러닝 미적분학을 지탱하는 세 기둥"}

<!--en:445a79e0-->
[통합 원리]{.kicker}

<!--en:0896dab4-->
- **기둥 1: 하강 보조정리 (§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-multivariable_calculus}):** 테일러의 라그랑주 나머지항이 곡률 상한 $|f''| \le L$ 을 안전한 스텝 크기 $0 < \eta < 2/L$($\eta^\star = 1/L$)로 바꾸어 준다.

<!--en:809fe1e1-->
- **기둥 2: 역방향 모드 야코비 행렬 곱 (§§{sec_mdl-chain-rule-graphs}–§{num:sec_mdl-matrix-calculus-autodiff}):** $((\mathbf{u}^\top\mathbf{J}_K)\mathbf{J}_{K-1})\cdots\mathbf{J}_1$ 을 출력 쪽에서 역방향으로 결합하면 $O(1)$ 회 스윕만으로 모든 그레이디언트를 계산한다.

<!--en:3893726c-->
- **기둥 3: 기댓값 미분 (§§{sec_mdl-integral_calculus}–§{num:sec_mdl-expectation-gradients}):** 스코어 함수(REINFORCE)와 경로별 재매개변수화는 일반성과 몬테카를로 분산 사이의 균형을 조절한다.

<!--en:45784cea-->
::: {.slide title="§{num:chap_mdl-calculus}장 로드맵: 1차원 단면에서 샘플링까지"}

<!--en:b514d0e1-->
[구조적 전개]{.kicker}

<!--en:e8b513fb-->
- **1부: 국소 모델 (§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-multivariable_calculus}):** 테일러 다항식, 라그랑주 나머지항, 하강 보조정리, 등위집합과 직교하는 그레이디언트 $\nabla f \perp$, 대칭 헤세 행렬 $\mathbf{H}_f$.

<!--en:acfcff02-->
- **2부: 연쇄 법칙과 자동 미분 (§§{sec_mdl-chain-rule-graphs}–§{num:sec_mdl-matrix-calculus-autodiff}):** DAG 경로 합, 미분소 기법 $df = \langle \nabla f, d\mathbf{X}\rangle$, 이원수, Wengert 테이프, $2\sqrt{T}$ 체크포인팅, HVP, 음함수 미분.

<!--en:dafbee57-->
- **3부: 적분과 기댓값 (§§{sec_mdl-integral_calculus}–§{num:sec_mdl-expectation-gradients}):** 리만 합, 미적분학의 기본 정리, 푸비니 정리, 흐름 모델의 $|\det\mathbf{J}_{\boldsymbol{\phi}}|$, 라이프니츠 규칙, REINFORCE, 경로별 그레이디언트.

<!--en:742191d0-->
::: {.slide title="각 절을 지탱하는 관통 벤치마크"}

<!--en:a077b1cf-->
[구체적 학습 흐름]{.kicker}

<!--en:7f1efce0-->
- **국소 및 행렬 모델 (§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-matrix-calculus}):** 로지스틱 손실 $\ell(w) = \log(1+e^{-w})$($L = 1/4$), $(0, \log 2)$ 에서의 log-sum-exp($\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$), 4입력 정수 DAG($\bar{w} = 73{,}472$), 2-2-1 ReLU MLP.

<!--en:d70237ab-->
- **자동 미분 및 확률 미적분학 (§§{sec_mdl-matrix-calculus-autodiff}–§{num:sec_mdl-expectation-gradients}):** 밑바닥부터 구현한 `Dual`/`Var` 엔진($802$ 회 대 $80{,}200$ 회 연산), 극좌표 가우스 적분 $\sqrt{2\pi}$, $\mathbb{E}[X^2]$ 분산($\sigma = 2.0$ 대 $7.18$).

<!--en:c74ef8f3-->
::: {.slide title="§{num:chap_mdl-calculus}장 학습 가이드"}

<!--en:123f19cf-->
[학습 가이드]{.kicker}

<!--en:8c69f975-->
- **기초 미적분학에 익숙한 독자:** §{sec_mdl-single_variable_calculus}의 미분 공식 표와 §{sec_mdl-integral_calculus}의 리만 합·역도함수 복습은 가볍게 훑고, **평균값 정리, 라그랑주 나머지항, 하강 보조정리**(§{sec_mdl-single_variable_calculus}) 및 **$\mathbb{R}^n$ 의 변수 변환**(§{sec_mdl-integral_calculus})으로 바로 넘어가도 좋다.

<!--en:deb5217b-->
- **딥러닝 이론 및 수식 유도 필수 주제:** §{sec_mdl-matrix-calculus}의 **미분소 기법** $df = \langle \nabla f, d\mathbf{X}\rangle$ 과 대각합 이동 규칙을 숙달하라. 수백 개 항목의 행렬 미분 표를 대체하고 정사각 행렬의 소리 없는 전치 버그를 막아 준다.

<!--en:8f5ffabd-->
- **시스템 및 현대 머신러닝 필수 주제:** 왜 역방향 모드가 순전파 약 3회 비용인지, 활성화 체크포인팅이 메모리를 $O(T)$ 에서 $2\sqrt{T}$ 로 줄이는 원리, 순방향-역방향 결합이 4 TB 헤세 행렬 없이 $\mathbf{H}\mathbf{v}$ 를 구하는 방법(§{sec_mdl-matrix-calculus-autodiff} 자동 미분), 그리고 몬테카를로 그레이디언트 분산(§{sec_mdl-expectation-gradients})을 학습하라.

<!--en:e680ad79-->
**다음 절 (§{sec_mdl-single_variable_calculus} 일변수 미적분학):** 일계 및 이계 도함수가 국소 선형·이차 모델을 세우고 근사 오차의 상한을 구하며 경사 하강법의 안전한 스텝 크기를 보장하는 원리를 살펴본다.
