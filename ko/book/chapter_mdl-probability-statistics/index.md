<!--en:42325983-->
# 확률과 통계적 학습

<!--en:cb182177-->
본문 전반에 걸쳐 회귀 모델은 제곱 오차로, 분류기는 교차 엔트로피로 훈련하고(:numref:`sec_linear_regression`, :numref:`sec_softmax`), 유한한 테스트 세트에서의 정확도를 보고하며, 검증 점수를 비교해 모델을 선택합니다(:numref:`sec_generalization_basics`). 이 모든 단계는 유한한 표본으로부터 추론을 이끌어 내는 과정입니다. 동전을 $13$ 번 던져 앞면이 $9$ 번 나왔다고 해 봅시다. 경험적 편향은 $9/13 \approx 0.69$ 이지만, 공정한 동전을 던져도 여덟 번 중 한 번 이상은 앞면이 아홉 번 이상 나옵니다. 테스트 정확도란 테스트 표본 하나마다 이 동전을 한 번씩 던지는 것과 같으며, 이 장에서는 유한한 표본이 언제 신뢰할 수 있는 결론을 뒷받침하고 언제 잘못된 판단으로 이끄는지 설명하는 수학을 전개합니다.

<!--en:529dfcd4-->
표본 불확실성을 규명하는 일은 네 가지 구별되는 아이디어 위에 세워집니다. 결괏값이 어떻게 변하는지 기술하는 *분포*(distribution), 표본을 하나의 숫자로 대응시키는 *추정량*(estimator), 가상의 여러 표본에 걸친 추정량의 산포와는 구별되는 것으로서 눈앞의 단일 표본에 조건화된 *사후 분포*(posterior), 그리고 유한한 표본에서의 낮은 오차가 언제 새로운 데이터에서의 낮은 오차를 보장하는지 보증하는 *일반화 상한*(generalization bound)이 그것입니다.

<!--en:1003eeff-->
이 네 가지 아이디어를 차례대로 살펴보겠습니다. 먼저 연속 밀도(:numref:`sec_mdl-random_variables`), 결합 분포와 야코비 행렬 변환(:numref:`sec_mdl-joint-distributions`), 표준 명명 분포들(:numref:`sec_mdl-distributions`), 그리고 이들을 하나로 묶어 주는 지수족(:numref:`sec_mdl-exponential-family`)을 정립하여 왜 선형 회귀, 로지스틱 회귀, 소프트맥스 회귀가 모두 “예측 빼기 관측”이라는 동일한 그레이디언트 형태를 공유하는지 설명합니다. 다음으로 :numref:`sec_mdl-statistics` 에서는 오차 막대, 가설 검정, 신뢰 구간, 부트스트랩을 전개하고, :numref:`sec_mdl-maximum_likelihood` 에서는 최대 가능도로부터 훈련 손실을 유도하며 매개변수 분산을 피셔 곡률과 연결합니다. 잠재 변수는 증거 하한과 기댓값–최대화(:numref:`sec_mdl-latent-em-elbo`)의 동기가 되며, 사후 분포가 닫힌 형태를 갖지 않을 때 활용하는 라플라스 근사, 몬테카를로, 마르코프 연쇄 몬테카를로, 변분 근사가 그 뒤를 잇습니다(:numref:`sec_mdl-bayesian-computation`). 마지막으로 :numref:`sec_mdl-concentration-generalization` 에서는 유한 표본 꼬리 상한과 고차원 껍질 집중을 증명하고, :numref:`sec_mdl-generalization-bounds` 에서는 이를 선택 후 균등 수렴(:numref:`chap_classification_generalization`)으로 확장하며, :numref:`sec_mdl-naive_bayes` 에서는 분포, 스무딩, 보정을 이미지 분류에 직접 적용해 봅니다.

<!--en:97b2c763-->
:numref:`sec_prob` 에 익숙한 독자는 초반의 모멘트 대수를 가볍게 훑어보아도 되며, :numref:`sec_mdl-bayesian-computation` 및 :numref:`sec_mdl-naive_bayes` 의 내용은 처음 읽을 때 건너뛰어도 이후 절들의 의존성에 영향을 주지 않습니다. 본격적인 엔트로피와 발산 이론은 :numref:`chap_mdl-information-theory` 에서 이어지며, 측도론, 시계열, 비모수적 확장은 :numref:`sec_mdl-probability-statistics-further-reading` 에서 개관합니다.

<!--en:cc62f985-->
확률과 통계적 학습: 불확실성 하에서의 추론 기초<br>**밀도와 야코비 행렬 · 지수족 · 추정과 검정 · MLE와 ELBO · 베이지안 계산 · 집중 부등식과 일반화**

<!--en:08c18ba1-->
::: {.slide title="왜 딥러닝에 통계적 기초가 필요한가"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:8d7c7f89-->
- **반복 예제 동전($13$ 번 던져 앞면 $9$ 번)**: $\hat{\theta} = 9/13 \approx 0.692$ 이지만 공정한 동전($\theta = 0.5$)도 $13.3\%$ 의 확률로 $\ge 9$ 번의 앞면을 낸다 — 유한한 홀드아웃 세트의 테스트 정확도와 똑같은 원리다.

<!--en:94bc2259-->
- **순방향 추론 대 역방향 추론**: *확률*(§{sec_mdl-random_variables}–§{num:sec_mdl-exponential-family})은 알려진 모델을 결괏값 빈도로 대응시키고, *통계*(§{sec_mdl-statistics}–§{num:sec_mdl-bayesian-computation})는 유한한 데이터를 추정값, 오차 막대, 사후 분포로 역추적한다.

<!--en:f4b9d48f-->
- **선택 후 보장(§{sec_mdl-concentration-generalization}–§{num:sec_mdl-generalization-bounds})**: 여러 검증 실행 중 최고 모델을 고르는 일은 본질적으로 다중 검정이며 균등 수렴 상한을 필요로 한다.

<!--en:2246f51c-->
::: {.slide title="확률적 학습의 네 기둥"}

<!--en:00be04d1-->
[장 구성]{.kicker}

<!--en:499c9244-->
- **1. 분포와 통합 형태(§{sec_mdl-random_variables}–§{num:sec_mdl-exponential-family})**: 밀도, 야코비 행렬, 주요 명명 분포, 지수족 $h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta})}$

<!--en:ab9f460e-->
- **2. 추정, 검정 및 가능도(§{sec_mdl-statistics}–§{num:sec_mdl-maximum_likelihood})**: 편향–분산 트레이드오프, $p$-값, 신뢰 구간, KL 사영으로서의 MLE, 피셔 정보량

<!--en:f71e27f4-->
- **3. 잠재 모델과 사후 분포(§{sec_mdl-latent-em-elbo}–§{num:sec_mdl-bayesian-computation})**: 주변 가능도 $\log p(\mathbf{x})$, 젠센 부등식, ELBO, EM, 라플라스 근사, VI, MCMC

<!--en:374da574-->
- **4. 집중과 일반화(§{sec_mdl-concentration-generalization}–§{num:sec_mdl-naive_bayes})**: 체르노프/회프딩 상한, 고차원($d$) 껍질 기하학, 라데마허 복잡도, 나이브 베이즈

<!--en:4311b0a9-->
::: {.slide title="로드맵: 분포에서 사후 분포까지 (§{sec_mdl-random_variables}–§{num:sec_mdl-bayesian-computation})"}

<!--en:d623abd2-->
[절별 안내 (1부)]{.kicker}

<!--en:e65eaf49-->
- **§{sec_mdl-random_variables}–§{num:sec_mdl-joint-distributions} (연속 확률 미적분)**: $F'(x) = p(x)$, 역변환 샘플링 $X = F^{-1}(U)$, Eve의 법칙, 야코비 행렬식 부피 신축률 $|\det J_g|^{-1}$

<!--en:3b5ddc86-->
- **§{sec_mdl-distributions}–§{num:sec_mdl-exponential-family} (분포 목록과 지수족)**: 이항–푸아송 및 중심 극한, Schur 가우스 조건화, 누율 도함수 $\nabla A = \mathbb{E}[T]$, 켤레 갱신

<!--en:baaec0ef-->
- **§{sec_mdl-statistics}–§{num:sec_mdl-bayesian-computation} (추론과 잠재 변수)**: $\mathrm{MSE} = \mathrm{Bias}^2 + \mathrm{Var}$, 대응 검정, 부트스트랩, 피셔 곡률 $nI(\theta)$, ELBO 기반 EM, MCMC/VI 사후 분포

<!--en:a3fcca6b-->
::: {.slide title="로드맵: 이론적 보장과 종합 (§{sec_mdl-concentration-generalization}–§{num:sec_mdl-naive_bayes})"}

<!--en:1bfcc6b1-->
[절별 안내 (2부)]{.kicker}

<!--en:f75f0a61-->
- **§{sec_mdl-concentration-generalization} 집중 부등식**: 체르노프/회프딩 기법으로 체비쇼프의 $1/(n\varepsilon^2)$ 상한을 지수 감쇠 $\exp(-2n\varepsilon^2)$ 으로 강화하고 고차원($d$) 가우스 분포가 왜 반지름 $\sqrt{d}$ 의 얇은 껍질에 집중되는지 증명한다.

<!--en:0a4c09c1-->
- **§{sec_mdl-generalization-bounds} 일반화 상한**: 합사건 상한, 라데마허 복잡도, 양성 과적합을 통해 모델 탐색 전반의 최악 일반화 오차 $\sup_{h \in \mathcal{H}} |R(h) - \hat{R}_n(h)|$ 의 상한을 구한다.

<!--en:72e02ec4-->
- **§{sec_mdl-naive_bayes} 나이브 베이즈 분류기**: 범주형·베르누이 가능도와 라플라스 1-가산 스무딩을 결합하여 종단간 생성형 이미지 분류기를 구축한다.

<!--en:c8eafc5f-->
::: {.slide title="§{num:chap_mdl-probability-statistics}장 학습 길잡이"}

<!--en:123f19cf-->
[학습 가이드]{.kicker}

<!--en:988773de-->
- **핵심 이론 골격**: **§{sec_mdl-random_variables}–§{num:sec_mdl-maximum_likelihood}절**을 순서대로 읽으면 연속 밀도와 지수족이 본문의 모든 지도 학습 손실 함수와 통계적 오차 막대를 어떻게 하나로 통합하는지 확인할 수 있다.

<!--en:6ec8a3b2-->
- **빠른 학습 경로**: §{sec_prob}(기초 이산 확률)에 이미 익숙하다면 §{sec_mdl-random_variables}–§{num:sec_mdl-joint-distributions} 의 기본 모멘트 대수는 가볍게 훑고 역변환 샘플링, Eve의 법칙, 야코비 행렬식, 가우스 조건화에 집중한다.

<!--en:9024af89-->
- **독립 심화 주제**: **§{sec_mdl-bayesian-computation}** (베이지안 계산)과 **§{sec_mdl-naive_bayes}** (나이브 베이즈)는 자체 완결적이므로 처음 읽을 때 건너뛰어도 이후 절들의 흐름이 끊기지 않는다.

<!--en:d64cd66b-->
- **다른 수학 장과의 연결**: 선형대수 스펙트럼과 양의 정부호성은 **§{num:chap_mdl-linear-algebra}장**에서, 다변수 야코비 행렬과 볼록성은 **§{num:chap_mdl-calculus}–§{num:chap_mdl-optimization}장**에서 가져오며, 본격적인 엔트로피·KL 이론은 **§{num:chap_mdl-information-theory}장**에서 이어진다.

<!--en:c9e005f9-->
**다음 절 (§{sec_mdl-random_variables} 확률 변수)**: 왜 연속 결괏값의 한 점 확률이 0인지, 밀도와 CDF가 어떻게 $F'(x) = p(x)$ 로 연결되는지, 그리고 왜 두꺼운 꼬리가 표본 평균을 무너뜨리는지 살펴본다.
