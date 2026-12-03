<!--en:e436e849-->
# 정보 이론과 발산

<!--en:6ef8edf1-->
이 책에 등장하는 대부분의 모델은 교차 엔트로피 손실을 최소화하여 학습합니다. 관측된 결과에 높은 확률을 부여하겠다는 직관적인 목표를 경사 하강법에 적합한 매끄러운 목적 함수로 바꾸어 주기 때문입니다. 그렇다면 그 손실 수치는 실제로 무엇을 측정하는 것일까요? 언어 모델이 문자당 1.2내트(nat)를 기록했을 때 이론적으로 얼마나 더 낮아질 수 있을까요? 또 교차 엔트로피를 변분 오토인코더의 KL 페널티나 생성적 적대 신경망의 크리틱으로 대체할 때 무엇을 비교하게 되는 것일까요?

<!--en:666cb776-->
클로드 섀넌(Claude Shannon)은 1948년 잡음이 섞인 통신선 너머로 메시지를 얼마나 효율적으로 보낼 수 있는지 탐구하면서 이 질문들에 답했습니다. 그가 정의한 예측 불가능성의 척도인 *엔트로피*(entropy)는 어떤 모델의 교차 엔트로피도 그 아래로 내려갈 수 없는 절대적 하한을 설정합니다(:numref:`subsec_info_theory_basics`). 여기서 세 가지 귀결이 딥러닝 전반을 관통합니다. 첫째, 교차 엔트로피는 데이터에서 모델로의 *KL 발산*만큼 데이터 엔트로피를 초과하며, 두 분포가 일치할 때만 그 초과분이 사라집니다. 둘째, 비트 단위로 잰 모델의 총 손실은 최대 2비트의 오버헤드를 제외하면 문자 그대로 압축된 파일 크기와 같으며, 이는 언어 모델의 혼란도(:numref:`subsec_perplexity`)에 직접적인 작동 의미를 부여합니다. 셋째, 학습된 크리틱은 발산과 공유 정보량에 대한 하한만 제공합니다. 대조 학습에서 $N$ 개 후보 중 짝을 찾아내는 과제는 최대 $\log N$ 내트까지만 보장하며, 약한 적대적 크리틱(:numref:`sec_gan_objectives`)은 멀리 떨어진 두 분포를 가까운 것처럼 보이게 만들 수 있습니다.

<!--en:75196a36-->
이 장은 세 부분으로 전개됩니다. 첫째 부분에서는 엔트로피와 교차 엔트로피를 전개하고(:numref:`sec_mdl-information_theory`), 로그 손실을 무손실 압축 및 혼란도와 직접 연결합니다(:numref:`sec_mdl-coding-compression`). 둘째 부분에서는 밀도비 기반 발산의 결정적인 한계를 다룹니다(:numref:`sec_mdl-divergences-distances`). 모델 표본이 데이터와 겹치지 않는 순간 KL 발산은 발산해 버리고 유계 $f$-발산은 포화되어 그레이디언트가 0이 됩니다. 매끄러운 검정 함수의 기댓값이나 최적 수송 비용을 비교하면(:numref:`sec_mdl-test-functions-transport`) 유익한 그레이디언트가 복원되며, 로그 밀도의 기울기를 맞추는 방식(:numref:`sec_mdl-scores`)을 쓰면 계산 불가능한 분배 함수 없이도 비정규화 모델을 비교할 수 있습니다. 셋째 부분에서는 상호정보량, 데이터 처리 부등식, Fano 부등식, 정보 병목을 통해 확률변수 쌍을 탐구하고(:numref:`sec_mdl-mutual-information`), 표본 기반 추정과 InfoNCE로 마무리합니다(:numref:`sec_mdl-mi-estimation`). 수송과 스코어 논의를 :numref:`chap_gans` 및 :numref:`chap_diffusion` 까지 아껴 두고 싶다면, 마지막 두 절은 :numref:`sec_mdl-information_theory` 직후에 바로 읽어도 완결적으로 이해할 수 있습니다.

<!--en:6168ab04-->
여기서는 젠센 부등식(:numref:`chap_mdl-optimization`), 조건부 분포 및 최대 가능도(:numref:`chap_mdl-probability-statistics`)에 익숙하다고 가정합니다. 오류 정정 부호, 콜모고로프 복잡도, 정보 기하학은 :numref:`sec_mdl-information-theory-further-reading` 에서 개관합니다.

<!--en:bb63df72-->
정보 이론과 발산<br>**엔트로피 · 교차 엔트로피 · 정보원 부호화 · f-발산 · 최적 수송 · 스코어 · 상호정보량**

<!--en:a1b635eb-->
::: {.slide title="왜 교차 엔트로피로 모델을 학습하는가?"}

<!--en:d19f72f6-->
[§{num:chap_mdl-information-theory}장의 핵심 질문]{.kicker}

<!--en:4220ee9e-->
- **손실 수치는 무엇을 측정하는가?** 모든 교차 엔트로피 손실은 줄일 수 없는 데이터 하한과 음이 아닌 발산 격차의 합으로 분해됩니다: $\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q) \ge H(P)$.

<!--en:f8366967-->
- **로그 손실이 왜 문자 그대로 파일 크기인가?** 산술 부호화는 $q(x_i \mid x_{<i})$ 아래에서 $n$ 개 기호를 $n\,\textrm{CE}_2(P, Q) + 2$ 비트로 압축합니다.

<!--en:0ba6ec15-->
- **KL 발산이 폭발할 때는 어떻게 하는가?** 최적 수송($W_1$), 커널 MMD, 스코어 매칭은 표본이나 기울기만으로 분포를 비교합니다.

<!--en:7eb76565-->
::: {.slide title="실무자가 꼭 알아야 할 세 가지 핵심 정리"}

<!--en:787799c2-->
[핵심 수학적 기둥]{.kicker}

<!--en:5e149f89-->
- **깁스 부등식 (§{sec_mdl-information_theory}):** $D_{\textrm{KL}}(P \| Q) \ge 0$ ($= 0 \iff P = Q$)이므로, 어떤 분류기도 조건부 레이블 엔트로피 $H(Y \mid X)$ 보다 낮은 손실을 얻을 수 없습니다.

<!--en:5c3a99c4-->
- **정보원 부호화 (§{sec_mdl-coding-compression}):** Kraft 부등식($\sum_i 2^{-\ell_i} \le 1$)과 산술 부호화는 임의의 인과적 LLM을 무손실 압축기로 바꾸어 줍니다.

<!--en:efa94483-->
- **변분 크리틱 (§§{sec_mdl-divergences-distances}–§{num:sec_mdl-mi-estimation}):** $f$-GAN과 InfoNCE는 표본으로부터 발산과 상호정보량의 하한을 구하며, 배치 크기 $N$ 에서 InfoNCE 하한은 $\log N$ 내트를 넘지 못합니다.

<!--en:6045bd7e-->
::: {.slide title="§{num:chap_mdl-information-theory}장 로드맵: 유기적으로 연결된 일곱 절"}

<!--en:00be04d1-->
[장 구성]{.kicker}

<!--en:466fc526-->
- **트랙 1: 로그 손실, 부호화 및 혼란도 (§§{sec_mdl-information_theory}–§{num:sec_mdl-coding-compression}):** 자기 정보량, 섀넌 엔트로피, 깁스 하한, 레이블 스무딩, 지식 증류, Kraft 부등식, 산술 부호화, MDL, AEP, 혼란도.

<!--en:c2ba23fe-->
- **트랙 2: 발산, 수송 및 스코어 (§§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}):** $f$-발산, Pinsker 부등식, $f$-GAN, IPM, 커널 MMD, Wasserstein $W_1$, Sinkhorn OT, Stein 항등식, 스코어 매칭, KSD.

<!--en:69a456db-->
- **트랙 3: 의존성과 대조 하한 (§§{sec_mdl-mutual-information}–§{num:sec_mdl-mi-estimation}):** 상호정보량, 데이터 처리 부등식(DPI), Fano 부등식, 정보 병목, KSG 최근접 이웃, McAllester–Stratos 상한, InfoNCE.

<!--en:c98d44c1-->
::: {.slide title="접근 가능한 정보에 따른 분포 비교 기준 선택"}

<!--en:34675d55-->
[실전 의사결정 가이드]{.kicker}

<!--en:03a980b7-->
- **정규화된 밀도 $q_{\boldsymbol{\theta}}(\mathbf{x}) > 0$:** 최대 가능도를 통해 **순방향 KL** $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$ 를 최소화합니다(모드 포괄).

<!--en:98fc89e4-->
- **계산 가능한 $q_{\boldsymbol{\theta}}$ 와 비정규화 타깃 $\tilde{p}(\mathbf{z}, \mathbf{x})$:** 변분 추론 / ELBO를 통해 **역방향 KL** $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P)$ 를 최소화합니다(모드 탐색).

<!--en:c8340f17-->
- **암묵적 표본 생성기 또는 EBM:** 표본만 생성하는 모델에는 **커널 MMD** / **Wasserstein $W_1$**을 쓰고, 스코어 $-\nabla_{\mathbf{x}}E_{\boldsymbol{\theta}}$ 만 계산 가능할 때는 **피셔 발산** / **KSD**를 씁니다.

<!--en:0abd062d-->
::: {.slide title="공통 벤치마크와 학습 경로"}

<!--en:2aa2f8db-->
[이 장을 읽는 법]{.kicker}

<!--en:8e50e6b0-->
이 장의 모든 이론적 경계는 구체적이고 재현 가능한 벤치마크 위에서 검증됩니다:

<!--en:7076359f-->
- **이산 벤치마크:** 이진 분수 정보원 $(\tfrac12, \tfrac14, \tfrac18, \tfrac18)$, 비대칭 분포 쌍 $P = (0.6, 0.3, 0.1)$ 대 $Q = (0.2, 0.5, 0.3)$, 뒤집힌 비트($\delta = 0.1$), 그리고 *타임머신*(*The Time Machine*)의 문자 단위 압축.

<!--en:3fb67706-->
- **연속 벤치마크:** 평균 이동 및 분산 스케일링 가우스 분포 $\mathcal{N}(0, 1)$ 대 $\mathcal{N}(d, \sigma^2)$, 이봉 가우스 혼합($70/30$ 분할), 상관계수 $\rho = 0.9$ 및 $\rho = 0.99$ 인 이변량 가우스 쌍.

<!--en:832e47e3-->
- **세 가지 모듈형 학습 경로:**
  1. **로그 손실과 언어 모델 (§§{sec_mdl-information_theory}–§{num:sec_mdl-coding-compression}):** 지도 학습과 혼란도를 위해 순서대로 읽습니다.
  2. **생성 모델링을 위한 분포 비교 (§§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}):** GAN, 플로 매칭, 확산 모델의 필수 배경을 다룹니다.
  3. **의존성과 대조 학습 (§§{sec_mdl-mutual-information}–§{num:sec_mdl-mi-estimation}):** §{sec_mdl-information_theory} 이후 독립적으로 읽을 수 있으며 VAE, SimCLR, CLIP에 직결됩니다.
