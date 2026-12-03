<!--en:5ef9f633-->
# 최적화 알고리즘

<!--en:267e3a3d-->
앞선 장들의 모든 심층 신경망은 모멘텀 $0.9$ 를 결합한 미니배치 SGD나 선형 웜업(linear warmup) 및 코사인 감쇠(cosine decay)를 결합한 AdamW(:numref:`sec_training_recipes`) 같은 표준 레시피로 학습했습니다. 학습 도중 손실이 `nan`으로 발산하면 학습률을 낮추고, 학습이 정체되면 스케줄이나 배치 크기를 조정하곤 합니다. 이 장에서는 옵티마이저의 블랙박스를 열어 세 가지 실용적인 질문에 답합니다. 안정적인 최대 학습률과 그 아래에서의 수렴 속도는 무엇이 결정할까요? 현대적인 학습 레시피의 각 구성 요소는 업데이트 스텝을 어떻게 재구성할까요? 그리고 모델과 배치 크기가 커질 때 이러한 하이퍼파라미터는 어떻게 스케일링되어야 할까요?

<!--en:a1cfb999-->
경사 하강법 자체는 현대 컴퓨팅보다 훨씬 앞서 등장했습니다. 1847년 오귀스탱루이 코시(Augustin-Louis Cauchy)가 행성 궤도를 계산하기 위해 이를 제안했고, 1951년 허버트 로빈스(Herbert Robbins)와 서턴 먼로(Sutton Monro)는 감쇠하는 스텝 크기를 사용해 잡음이 섞인 관측치에서 근을 찾는 문제를 분석했습니다. 고전적인 환경과 현대적인 환경을 막론하고, 모든 그레이디언트 기반 옵티마이저는 두 가지 근본적인 장애물에 부딪힙니다.

<!--en:20853ff6-->
1. **불량 조건화(ill-conditioning, 불균일한 곡률)**: 손실 곡면이 어떤 방향으로는 급격하게 휘어지고 다른 방향으로는 완만하게 휘어질 때, 가장 가파른 방향에서 안정성을 유지할 만큼 작은 학습률을 선택하면 가장 완만한 방향을 따라서는 진행이 지나치게 느려집니다.

<!--en:6d77785d-->
2. **그레이디언트 잡음(gradient noise)**: 전체 데이터셋이 아니라 유한한 미니배치에서 그레이디언트를 추정하므로 모든 업데이트에는 표본 추출 분산이 수반되며, 그 결과 고정된 스텝 크기를 사용하는 반복해(iterate)는 최소점에 완전히 정착하지 못합니다.

<!--en:7f987165-->
![가로지르는 방향의 곡률이 진행 방향보다 $20$ 배 큰 계곡($\kappa = 20$)에서의 두 가지 장애물. 왼쪽: 경사 하강법은 가파른 방향을 가로질러 지그재그로 진동하며 완만한 방향을 따라서는 느리게 기어갑니다. 오른쪽: 잡음이 섞인 그레이디언트와 고정 스텝 크기를 사용하면 반복해가 최소점 부근에 도달하더라도 정착하지 못하고 잡음 공(점선 타원: 표준편차의 2배) 내부를 배회합니다.](../img/mdl-opt-two-obstacles.svg)

<!--en:2eb95fef-->
:numref:`fig_opt_two_obstacles` 에서는 동일한 2차원 계곡 위에서 이 두 가지 장애물을 함께 보여줍니다. 현대 옵티마이저의 모든 설계 선택은 세 가지 조절 축을 통해 이 중 하나를 공략합니다.

<!--en:02b01f48-->
* **스텝 방향**: 모멘텀(:numref:`sec_momentum`), Adam 및 AdamW 같은 좌표별 적응적 기법(:numref:`sec_adam`), 그리고 Muon 같은 행렬 단위 직교화 기법(:numref:`sec_muon`)은 원시 그레이디언트를 선조건화(preconditioned)되거나 평활화된 방향으로 대체하여 불량 조건의 계곡을 더 빠르게 통과합니다.

<!--en:26068e71-->
* **스텝 크기 스케줄**: 학습률 웜업, 코사인 또는 선형 감쇠, 그리고 웜업–안정–감쇠(warmup–stable–decay, WSD) 스케줄(:numref:`sec_scheduler`)은 초기의 빠른 이동과 말기의 낮은 잡음 사이의 상충 관계를 조율합니다.

<!--en:52fc5741-->
* **미니배치 크기 및 스케일링**: 임계 배치 크기(:numref:`sec_batch_size`)는 미니배치를 더 키워도 최적화 스텝 수가 더 이상 줄어들지 않는 지점을 결정하며, 최대 업데이트 매개변수화($\mu\text{P}$, :numref:`sec_scaling`)는 작은 프록시(proxy) 모델에서 튜닝한 학습률을 훨씬 더 넓은 신경망에 그대로 전이할 수 있게 해 줍니다.

<!--en:30161f0b-->
각 기법은 해석적 모델(조건수 $\kappa = 20$ 인 2차원 이차 계곡)과 :numref:`sec_test_models` 에서 소개하는 두 가지 신경망 벤치마크(합성곱 분류기 `FashionCNN` 및 바이트 단위 트랜스포머 언어 모델 `TinyLM`)에서의 체계적인 실험 측정을 짝지어 전개합니다. 마지막으로 :numref:`sec_practice` 에서는 그레이디언트 클리핑, 가중치 평균화, 하이퍼파라미터 스케일링을 결합하여 대규모 학습 실행을 구성하고 진단하는 엔드투엔드 프로토콜을 완성합니다.

<!--en:4583ac54-->
이 장은 그레이디언트, 대칭 행렬의 고윳값, 그리고 기본 미니배치 SGD(:numref:`subsec_linear-regression-minibatch-sgd`)에 익숙하다고 가정합니다. 하이퍼파라미터 선택에 직접적인 지침이 되는 간결한 유도 과정은 본문에서 다루고, 더 긴 수학적 증명은 :numref:`chap_mdl-optimization` 에 미룹니다. 교재, 논문, 실무자 플레이북에 대한 주석 달린 참고문헌은 :numref:`sec_optimization-further-reading` 에 모아 두었습니다.

<!--en:544e580a-->
최적화 알고리즘: 기하학, 확률성, 그리고 스케일링<br>**불량 조건화 · 그레이디언트 잡음 · 모멘텀 · AdamW 및 Muon · 스케줄 · 임계 배치 크기 · μP**

<!--en:1ff56a59-->
::: {.slide title="모든 딥러닝 옵티마이저를 제약하는 두 가지 장애물"}

<!--en:acc8203e-->
[핵심 문제]{.kicker}

<!--en:b9b351be-->
- **장애물 1 — 불량 조건화**($\kappa = \lambda_{\max}/\lambda_{\min} \gg 1$):
  - $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$($\lambda_1 = 0.2, \lambda_2 = 4, \kappa = 20$)에서 $x_2$ 방향의 안정성 조건이 $\eta < 2/\lambda_2 = 0.5$ 로 상한을 두므로, $x_1$ 은 스텝당 $<10\%$ 씩만 줄어듭니다($1\%$ 오차까지 $47$ 스텝 소요).

<!--en:550499f4-->
- **장애물 2 — 미니배치 그레이디언트 잡음**($\operatorname{tr}(\boldsymbol{\Sigma})/b$):
  - $b$ 개의 표본을 추출하면 고정 학습률 반복해는 분산이 $\eta\sigma^2 / (2\lambda b)$ 인 정상 **잡음 공(noise ball)** 내부에 갇힙니다.

<!--en:26dd0777-->
- **이 장의 핵심 명제**: 현대 옵티마이저의 모든 조절 축은 이 두 가지 병목 중 하나를 공략합니다.

<!--en:bdab91cc-->
::: {.slide title="현대적 학습 레시피의 세 가지 설계 축"}

<!--en:49387932-->
[설계 프레임워크]{.kicker}

<!--en:80315afc-->
- **1. 스텝 방향 및 선조건화**(§§{sec_momentum}–§{num:sec_muon}):
  - $-\nabla f(\mathbf{x})$ 를 모멘텀 속도($\mathbf{v}_t$), 좌표별 RMS 정규화(AdamW), 또는 스펙트럼 직교화($\mathbf{U}\mathbf{V}^\top$, Muon)로 대체합니다.

<!--en:d4d47dfd-->
- **2. 스텝 크기 스케줄 $\eta_t$**(§{sec_scheduler}):
  - 웜업 동안 $\eta_t$ 를 점진적으로 높여 곡률을 $2/\eta_0$ 아래로 유도하고, 높은 누적 이동 예산 $B_T = \sum_t \eta_t$ 를 유지한 뒤 $\eta_T \to 0$ 으로 감쇠시킵니다.

<!--en:347a23e7-->
- **3. 배치 크기, 너비 스케일링 및 안전장치**(§§{sec_batch_size}–§{num:sec_practice}):
  - $b$ 를 $b_{\text{noise}}$ 에 맞추고, $\mu\text{P}$($\eta/m$)로 너비 간 학습률을 전이하며, 전역 노름 클리핑과 가중치 EMA로 보호합니다.

<!--en:af68ee7b-->
::: {.slide title="정확한 해석적 모델에서 신경망 벤치마크까지"}

<!--en:b7a658bf-->
[교육적 방법론]{.kicker}

<!--en:be94bbbe-->
- **해석적 이차함수 및 선형 데이터**(§§{sec_gd}–§{num:sec_sgd}):
  - $\kappa=20$ 계곡과 NASA 에어포일 데이터셋($n=1{,}500, d=6$)에서 정확한 안정성 상한, $\sqrt{\kappa}$ 임계 감쇠, 초과 손실 $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$ 를 도출합니다.

<!--en:8cabdac7-->
- **상호 보완적인 두 신경망**(§§{sec_test_models}–§{num:sec_practice}):
  - **`FashionCNN`**($421\text{K}$ 매개변수): 다중 에포크 이미지 분류($b = 256$ 에서 $2{,}000$ 스텝 동안 $8.5$ 에포크) 및 홀드아웃 테스트 정확도 평가.
  - **`TinyLM`**($471\text{K}$ / $3.3\text{M}$ 매개변수): WikiText-103에서의 단일 패스 바이트 단위 트랜스포머(층간 그레이디언트 크기 $40\times$ 차이).

<!--en:5ce1636c-->
::: {.slide title="§{num:chap_optimization}장 로드맵: 구성 및 핵심 불변량"}

<!--en:d1861b99-->
[장 구성도]{.kicker}

<!--en:6dc634f1-->
- **기초 및 벤치마크**(§§{sec_gd}–§{num:sec_test_models}):
  - 안정성 $\eta < 2/\lambda_{\max}$, 안정성의 경계 $\lambda_{\max} \approx 2/\eta$, 잡음 공 $\frac{\eta\sigma^2}{2\lambda b}$, 빈도 기반 기준선, $3\times$ 다중 시드 유의성 임곗값.

<!--en:46a6adb8-->
- **선조건화된 업데이트 방향**(§§{sec_momentum}–§{num:sec_muon}):
  - 모멘텀 $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$($O(\sqrt{\kappa})$), AdamW 시간 척도 $\tau = \frac{1}{\eta\lambda}$, Muon 5스텝 Newton–Schulz 직교화 $-\eta\mathbf{U}\mathbf{V}^\top$.

<!--en:4f271e46-->
- **스케줄, 스케일링 및 운영**(§§{sec_scheduler}–§{num:sec_practice}):
  - 웜업 + WSD/코사인 예산 $B_T$, 임계 배치 크기 $b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$, $\mu\text{P}$ 은닉층 학습률 $\eta/m$, 클리핑($\theta=1$), 가중치 EMA.

<!--en:223f6751-->
::: {.slide title="§{num:chap_optimization}장 및 수학 부록 학습 안내"}

<!--en:123f19cf-->
[학습 가이드]{.kicker}

<!--en:70b0b512-->
- **실무자 핵심 경로**(§{sec_gd}–§{sec_adam}, §{sec_scheduler}–§{sec_batch_size}, §{sec_practice}):
  - 두 가지 병목(**§{sec_gd}–§{sec_sgd}**), 실험 벤치마킹(**§{sec_test_models}**), 모멘텀과 AdamW(**§{sec_momentum}–§{sec_adam}**), 학습률 스케줄(**§{sec_scheduler}**), 임계 배치 크기(**§{sec_batch_size}**), 실전 진단(**§{sec_practice}**)을 차례로 익힙니다.

<!--en:3da22afa-->
- **심화 스케일링 및 행렬 기법**(§{sec_muon}, §{sec_scaling}):
  - Newton–Schulz 다항식을 통한 스펙트럼 노름 최대 경사 하강은 **§{sec_muon}** (Muon)에서, $\mu\text{P}$ 를 통한 너비 간 제로샷 학습률 전이는 **§{sec_scaling}** (스케일업)에서 다룹니다.

<!--en:5b1bf5f3-->
- **후속 장 및 증명과의 연결**:
  - `TinyLM`, WikiText-103 바이트 로더, 그리고 AdamW/스케줄 테스트 하네스는 어텐션, 트랜스포머, 상태 공간 모델, 계산 성능 장에서 다시 등장합니다.
  - 하이퍼파라미터 선택을 직접 안내하는 간결한 유도는 본문에 수록하며, 전체 수렴 증명과 볼록 해석은 **§{num:chap_mdl-optimization}장** (*딥러닝을 위한 수학: 최적화*)에서 다룹니다.

<!--en:f508964c-->
**다음 절 안내**(§{sec_gd} 손실 지형과 경사 하강법): 방향별 곡률과 조건수 $\kappa = \lambda_{\max}/\lambda_{\min}$ 가 최대 안정 스텝 크기와 안정성의 경계를 어떻게 결정하는지 살펴봅니다.
