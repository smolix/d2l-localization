<!--en:cadd2e6d-->
# 배치 크기

<!--en:2bacf06e-->
실무에서는 흔히 가속기 메모리를 꽉 채우도록 미니배치 크기 $b$ 를 정한 뒤 그대로 고정해 둡니다. 그러나 여러 GPU로 훈련을 확장하거나 실제 소요 훈련 시간과 총 연산 FLOPs를 맞바꾸려는 순간 근본적인 질문과 마주하게 됩니다. 미니배치 크기 $b$ 를 두 배로 늘리면(스텝당 병렬 연산량을 두 배로 늘리면) 목표 손실에 절반의 스텝 만에 도달할 수 있을까요?

<!--en:169b74b1-->
:numref:`sec_sgd` 에서 살펴보았듯 $b$ 개의 표본으로 이루어진 미니배치는 그레이디언트 표본 추출 분산을 $\operatorname{tr}(\boldsymbol{\Sigma})/b$ 로 줄입니다. 이로부터 두 가지 뚜렷한 영역이 도출됩니다.

<!--en:62d29a2a-->
1. **소배치(잡음 지배) 영역**: 표본 추출 잡음이 실제 그레이디언트보다 클 때는 $b$ 를 두 배로 늘리면 잡음 분산이 절반으로 줄어들어 더 큰 학습률을 쓸 수 있으므로, 처리된 총 표본 수 $E(b) = b\,S(b)$ 를 일정하게 유지한 채 필요 스텝 수 $S(b)$ 가 절반으로 줄어듭니다(*완벽한 선형 스케일링*).

<!--en:1c4d282c-->
2. **대배치(곡률 지배) 영역**: 미니배치 그레이디언트가 실제 전체 배치 그레이디언트를 이미 잘 근사할 만큼 $b$ 가 충분히 커지면, $b$ 를 더 키워도 $S(b)$ 감소 폭은 점점 줄어드는 반면 데이터 및 연산 비용 $E(b)$ 는 선형으로 증가합니다.

<!--en:754e990d-->
:citet:`McCandlish.Kaplan.Amodei.ea.2018` 연구진은 이 두 영역 사이의 전이가 **임계 배치 크기(critical batch size)** $b_{\text{crit}}$ 에서 일어나며, 이를 **그레이디언트 잡음 스케일(gradient-noise scale)** $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ 로 예측할 수 있음을 보였습니다. 이 절에서는 $b_{\text{noise}}$ 를 위한 2-배치 추정량을 구축하고, 스텝 대 데이터 상충 관계의 파레토 경계와 SGD($\eta \propto b$) 및 Adam($\eta \propto \sqrt{b}$)의 학습률 스케일링 법칙을 유도한 뒤 `TinyLM`과 `FashionCNN`에서 두 예측을 모두 검증합니다.

<!--en:0bfe3da5-->
## 그레이디언트 잡음 스케일

<!--en:dd283bf6-->
### 신호, 잡음 및 2-배치 추정량

<!--en:a7bb4e29-->
정확한 전체 데이터셋 그레이디언트를 $\nabla f(\mathbf{x})$ 라 하고, 표본별 그레이디언트 공분산이 $\boldsymbol{\Sigma}$ 일 때 $b$ 개의 독립 표본에 걸쳐 평균 낸 미니배치 그레이디언트를 $\hat{\mathbf{g}}_b$ 라 합시다. $\mathbb{E}[\hat{\mathbf{g}}_b] = \nabla f$ 이고 $\mathbb{E}[\|\hat{\mathbf{g}}_b - \nabla f\|^2] = \operatorname{tr}(\boldsymbol{\Sigma})/b$ 이므로, 미니배치 그레이디언트의 기대 제곱 노름은 신호 전력 $\|\nabla f\|^2$ 과 잡음 전력 $\operatorname{tr}(\boldsymbol{\Sigma})/b$ 의 합으로 분해됩니다.

<!--en:d8fc180b-->
신호 전력과 잡음 전력이 정확히 같아지는 배치 크기가 바로 **단순 그레이디언트 잡음 스케일**(simple gradient-noise scale)입니다 :cite:`McCandlish.Kaplan.Amodei.ea.2018`.

<!--en:c165652c-->
두 배치 크기 $b_{\text{s}} < b_{\text{l}}$ 에서 평균 제곱 그레이디언트 노름 $N_b = \mathbb{E}[\|\hat{\mathbf{g}}_b\|^2]$ 을 측정하고 :eqref:`eq_sqnorm-bias` 의 이원 일차 연립방정식을 풀면 데이터셋 전체를 순회하지 않고도 $\operatorname{tr}\boldsymbol{\Sigma}$ 와 $\|\nabla f\|^2$ 을 모두 추정할 수 있습니다.

<!--en:829be3bc-->
먼저 WikiText-103과 Fashion-MNIST를 가속기 메모리에 올리고 무작위 미니배치 샘플러 `sample_fashion(b)`와 `sample_lm(b)`를 정의합니다.

<!--en:395800a5-->
이 샘플러들을 사용하여 교차 엔트로피 헬퍼 `ce_loss`, 전체 매개변수 제곱 그레이디언트 노름 `grad_sq_norm`, 2-배치 추정량 `noise_scale`을 `d2l`에 저장합니다.

<!--en:4249b65b-->
이제 초기화 시점과 Adam($\eta = 3 \times 10^{-3}$) $500$ 스텝 이후의 `TinyLM`($b_{\text{s}} = 8, b_{\text{l}} = 256$)에서 `noise_scale`을 계산해 봅니다.

<!--en:1fd356fa-->
이미지를 다루는 합성곱 신경망의 잡음 스케일도 같은 방식으로 증가할까요? 기본값인 $b_{\text{s}} = 16$, $b_{\text{l}} = 2{,}048$ 장의 이미지를 사용하여 초기화 시점과 Adam($\eta = 0.004$, 아래 스윕이 $b = 256$ 에서 사용하는 학습률) $200$ 스텝 이후의 `FashionCNN`에서 동일한 측정을 반복합니다.

<!--en:9c4ab989-->
초기화 시점의 `TinyLM`에서는 모든 윈도가 동일한 거친 유니그램 조정을 요구하므로 신호 $\|\nabla f\|^2$ 이 매우 커서 $b_{\text{noise}} \approx 2$ 시퀀스에 불과합니다. 그러나 흔한 바이트 통계가 학습되고 나면(스텝 $500$ 무렵) 시퀀스 간 분산 $\operatorname{tr}\boldsymbol{\Sigma}$ 는 유지되는 동안 $\|\nabla f\|^2$ 이 급감하여 $b_{\text{noise}}$ 가 열 배 이상 커진 $\sim 50\text{--}150$ 시퀀스로 증가합니다.

<!--en:47ce57dd-->
`FashionCNN`은 다르게 거동합니다. 열 개의 클래스가 균형을 이루고 있으므로 미학습 신경망에서도 모든 이미지가 한목소리로 요구하는 공통 조정 방향이 없으며, 따라서 첫 스텝부터 잡음 스케일이 약 $100$ 장 수준에서 시작합니다. $200$ 스텝 동안 추정치는 실행에 따라 위아래로 두 배 미만 범위에서만 움직이며 줄곧 약 $100$ 장 수준에 머뭅니다.

<!--en:5183c8d4-->
## 배치 크기, 스텝 효율성 및 학습률 스케일링

<!--en:33ca62ec-->
### 최적 스텝 크기와 효율성 경계

<!--en:c4201e54-->
$L$-매끄러운 하강 상한 $f(\mathbf{x} - \eta\hat{\mathbf{g}}_b) - f(\mathbf{x}) \le -\eta\nabla f^\top \hat{\mathbf{g}}_b + \frac{L}{2}\eta^2\|\hat{\mathbf{g}}_b\|^2$ 의 기댓값을 취하고 :eqref:`eq_sqnorm-bias` 의 결과를 대입하면 다음을 얻습니다.

<!--en:9dfd9547-->
우변을 $\eta$ 에 대해 최소화하면 최적 스텝 크기 $\eta_{\text{opt}}(b)$ 와 보장되는 단일 스텝 감소량을 얻습니다.

<!--en:2485581c-->
*(스칼라 매끄러움 상한 $L\mathbf{I}$ 를 국소 헤세 행렬 $\mathbf{H}$ 로 대체하면 곡률 가중 잡음 스케일 $\operatorname{tr}(\mathbf{H}\boldsymbol{\Sigma}) / (\nabla f^\top\mathbf{H}\nabla f)$ :cite:`McCandlish.Kaplan.Amodei.ea.2018` 에 대해 정확히 동일한 형태의 식이 유도되며, :eqref:`eq_noise-scale` 의 $b_{\text{noise}}$ 는 이에 대한 헤세 프리 근사치 역할을 합니다.)*

<!--en:b16a653f-->
배치 크기 $b$ 에서의 한 스텝은 정확한 전체 배치 한 스텝 대비 $(1 + b_{\text{noise}}/b)^{-1}$ 비율만큼 전진하므로, 전체 배치로 $S_{\min}$ 스텝이 걸리는 목표 손실에 도달하려면 $S(b)$ 스텝과 총 $E(b) = b\,S(b)$ 개의 훈련 표본이 필요합니다.

<!--en:9f953a45-->
여기서 $E_{\min} = b_{\text{noise}} S_{\min}$ 은 소배치 극한 $b \ll b_{\text{noise}}$ 에서 달성되는 최소 데이터 예산입니다. **임계 배치 크기** $b_{\text{crit}} = b_{\text{noise}}$ 에서는 스텝 수와 표본 수가 모두 이론적 최솟값의 정확히 두 배($S = 2S_{\min}, E = 2E_{\min}$)가 되며, 파레토 경계 $((E/E_{\min} - 1)(S/S_{\min} - 1) = 1$)의 무릎(knee) 지점을 형성합니다.

<!--en:f2fe8d67-->
### 선형 대 제곱근 학습률 스케일링

<!--en:dcf4be1b-->
잡음 지배 영역($b_0, b \ll b_{\text{noise}}$)에서 배치 크기를 $b_0$ 에서 $b$ 로 키울 때 학습률 $\eta$ 는 어떻게 스케일링되어야 할까요?

<!--en:2d22cced-->
* **SGD 및 모멘텀(선형 스케일링)**: :eqref:`eq_best-step` 에 의해 $b \ll b_{\text{noise}}$ 일 때 $\eta_{\text{opt}}(b) \approx \frac{b}{L b_{\text{noise}}} \propto b$ 입니다. 동치적으로 배치 크기 $b_0$, 스텝 크기 $\eta_0$ 인 $k$ 번의 스텝은 정상 잡음 바닥 $\propto \eta / b$ 를 유지하면서 배치 크기 $k b_0$, 스텝 크기 $k\eta_0$ 인 한 스텝과 일치합니다 :cite:`Goyal.Dollar.Girshick.ea.2017,Smith.Kindermans.Ying.ea.2018`.

<!--en:720c7ef6-->
* **Adam 및 AdamW(제곱근 스케일링)**: 좌표 그레이디언트가 평균 $\bar{g}$ 와 표준편차 $\sigma / \sqrt{b}$ 를 갖는 잡음 지배 영역에서 Adam은 그레이디언트를 RMS 스케일 $\sqrt{\hat{v}_t} \approx \sigma / \sqrt{b}$ 로 정규화하여 단일 스텝 드리프트 $-\eta(\sqrt{b}/\sigma)\bar{g}$ 와 스텝 잡음 $-\eta z$($z \sim \mathcal{N}(0, 1)$)를 만듭니다. 분모 $\sigma/\sqrt{b}$ 가 이미 $\sqrt{b/b_0}$ 인자를 공급하므로 단일 대배치 스텝 하나로 $k = b/b_0$ 번의 소배치 스텝이 만드는 누적 드리프트와 누적 분산을 동시에 일치시키려면 $\eta$ 를 $\sqrt{b/b_0}$ 배로 스케일링해야 합니다 :cite:`Malladi.Lyu.Panigrahi.ea.2022`.

<!--en:8470d842-->
$b$ 가 $b_{\text{crit}}$ 를 넘어서면 더 이상 그레이디언트 잡음이 분모를 지배하지 않으므로 최적 학습률은 $b$ 를 따라 계속 커지지 않고 결정론적 곡률 한계에서 포화됩니다 :cite:`Shallue.Lee.Antognini.ea.2019`.

<!--en:62c64e47-->
## 실험적 검증: 목표 도달 스텝 수와 스케일링 규칙

<!--en:9e42aae0-->
고정된 홀드아웃 목표 손실에 도달하는 데 필요한 스텝 수 $S(b)$ 를 측정하기 위해, 먼저 검증 텐서를 $4{,}096$ 개 표본 단위로 나누어 `ce_loss`를 계산하는 `eval_loss`를 정의합니다.

<!--en:85cfdc94-->
조기 종료 하네스 `train_to_target`은 `d2l.train_steps` 내부에서 `eval_every`스텝마다 `eval_loss`를 확인하여 `target`에 도달한 스텝 수(`max_steps` 소진 시 `inf`)를 반환합니다.

<!--en:e0019e25-->
먼저 공유 초기화에서 출발하여 Adam 학습률을 $\eta = 0.003\sqrt{b / 64}$ 로 스케일링하면서 $b \in \{4, 16, 64, 256\}$ 시퀀스에 걸쳐 `TinyLM`(목표 검증 손실 $1.9$ nats/byte)에 `train_to_target`을 실행합니다.

<!--en:6937fccb-->
이번에는 $b = 512$ 까지 $\eta = 0.004\sqrt{\min(b, 512)/256}$ 으로 스케일링하면서 $b \in \{8, 32, 128, 512, 2048\}$ 장의 이미지에 걸쳐 `FashionCNN`(목표 손실 $0.35$)에서 목표 도달 스텝 스윕을 반복합니다.

<!--en:ab6caecc-->
$S(b) = S_{\min}(1 + b_{\text{crit}}/b)$ 는 $1/b$ 에 대한 일차함수이므로, `fit_steps`는 가중 최소제곱법으로 두 모델의 점근 스텝 하한 $S_{\min}$ 과 경험적 임계 배치 크기 $b_{\text{crit}}$ 를 추출합니다.

<!--en:e9818edb-->
각 실행의 총 표본 수 $E(b) = b\,S(b)$ 를 $E_{\min} = b_{\text{crit}} S_{\min}$ 으로, 스텝 수를 $S_{\min}$ 으로 정규화하면 두 모델을 보편적인 파레토 경계 :eqref:`eq_steps-examples` 위에 함께 올려 그릴 수 있습니다.

<!--en:f7017527-->
두 아키텍처 모두 보편 곡선 $(E/E_{\min} - 1)(S/S_{\min} - 1) = 1$ 근처에 깔끔하게 놓이며($E = E_{\min}$ 가까운 점은 곡선의 가파른 벽 위에 있어 측정 스텝 수의 작은 오차에도 위아래로 크게 움직임), 피팅된 임계 배치 크기는 `TinyLM`이 $b_{\text{crit}} \sim 100$ 시퀀스, `FashionCNN`이 $b_{\text{crit}} \sim 200\text{--}400$ 장입니다. `TinyLM`에서 피팅된 값은 앞서 측정한 $b_{\text{noise}}$ 의 2-배치 추정치(약 $100$ 시퀀스 미만)와 잘 일치합니다. `FashionCNN`에서는 약 $100$ 장이었던 추정치보다 두세 배에서 네 배가량 크게 나옵니다. 단순 잡음 스케일은 곡률을 무시하므로 정확한 값보다는 $b_{\text{crit}}$ 의 자릿수(order of magnitude)를 알려 줍니다.

<!--en:dbd79c7e-->
마지막으로 $12{,}800$ 장의 고정 데이터 예산($1/5$ 에포크)에서 `FashionCNN`을 통해 선형($\eta \propto b$) 대 제곱근($\eta \propto \sqrt{b}$) :eqref:`eq_lr-rules` 의 학습률 스케일링 규칙을 직접 검증합니다. 헬퍼 `final_loss_at`은 배치 크기 `b`에서 `num_examples // b`스텝 동안 `d2l.lr_sweep`을 실행하고 각 실행 마지막 사분위 구간의 평균 종단 손실을 반환합니다.

<!--en:898e4ff2-->
모멘텀 SGD($\beta = 0.9$) 아래에서 배치 크기를 $b = 8$ 에서 $b = 64$ 로 $8\times$ 늘리면 `sgd_lrs`에 걸친 최적 학습률이 오른쪽으로 $4\text{--}8\times$ 이동합니다($b = 64$ 에서는 최종 손실이 $\eta = 0.05$ 와 $0.1$ 사이에서 거의 평평함).

<!--en:cf749ca5-->
이와 대조적으로 Adam 아래에서 배치 크기를 $b = 2$ 에서 $b = 128$ 로 $64\times$ 늘리면 `adam_lrs`에 걸친 최적 학습률은 단 $4\text{--}8\times$($2\times$ 격자로 $2$ 칸에서 $3$ 칸)만 이동하여, $64\times$ 가 아니라 $\sqrt{64} = 8\times$ 규칙과 정확히 일치합니다.

<!--en:439f8d23-->
### 배치 크기 선택을 위한 실무 절차

<!--en:de13f5a4-->
1. **먼저 하드웨어 산술 처리량 포화시키기**: 스텝당 실행 시간이 $b$ 에 선형 비례해 증가하기 시작할 때까지 최소한 $b$ 를 키웁니다(:numref:`sec_sgd`).

<!--en:23ea1577-->
2. **웜업 이후에 $b_{\text{noise}}$ 추정하기**: 초기 손실 급락이 지난 뒤(예: 훈련 시작 후 수백 스텝 시점) `noise_scale`을 측정합니다. `TinyLM`에서 보았듯 $b_{\text{noise}}$ 는 초기화 시점에 매우 작게 시작했다가 훈련 도중 $1\text{--}2$ 자릿수까지 커질 수 있기 때문입니다(GPT-3 :cite:`brown2020language` 같은 대규모 사전 학습 실행에서 배치 크기 웜업 램프를 쓰는 이유이기도 함).

<!--en:e9f0228a-->
3. **$b_{\text{crit}} \approx b_{\text{noise}}$ 기준으로 $b$ 배치하기**: 연산량이나 데이터가 병목이면 $b \lesssim 0.3\,b_{\text{crit}}$ 를 택하고, 병렬 가속기들에서의 실제 소요 시간이 병목이면 $b \approx b_{\text{crit}}$($S = 2S_{\min}$, $E = 2E_{\min}$)를 택하되 $b \gg b_{\text{crit}}$ 는 피합니다.

<!--en:01eccfbd-->
4. **:eqref:`eq_lr-rules` 에 따른 $\eta$ 스케일링**: $b_{\text{crit}}$ 까지는 SGD/모멘텀에서 $\eta \propto b$, AdamW에서 $\eta \propto \sqrt{b}$ 로 스케일링하며 반드시 선형 웜업(:numref:`subsec_scheduler-warmup`)을 함께 적용합니다.

<!--en:30ac03ff-->
## 요약

<!--en:3bc7148b-->
**그레이디언트 잡음 스케일** $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ 은 표본 추출 잡음 전력과 신호 전력이 같아지는 배치 크기를 나타내며, 두 배치 크기 $b_{\text{s}} < b_{\text{l}}$ 에서의 제곱 그레이디언트 노름(:eqref:`eq_sqnorm-bias`)만으로 전체 데이터셋 순회 없이 온라인 추정할 수 있습니다. 학습률을 튜닝한 조건에서 목표 손실 도달에 필요한 스텝 수 $S(b)$ 와 표본 수 $E(b) = b\,S(b)$ 는 무릎 지점 $b_{\text{crit}} \approx b_{\text{noise}}$ 를 중심으로 쌍곡선 상충 관계 $S(b)/S_{\min} = 1 + b_{\text{crit}}/b$ 및 $E(b)/E_{\min} = 1 + b/b_{\text{crit}}$ 를 따르며 데이터 효율적인 소배치 영역($b \ll b_{\text{crit}}$)과 스텝이 포화되는 대배치 영역($b \gg b_{\text{crit}}$)을 가릅니다. $b_{\text{crit}}$ 아래에서 최적 학습률은 SGD와 모멘텀의 경우 선형($\eta \propto b$)으로, Adam과 AdamW의 경우 제곱근($\eta \propto \sqrt{b}$)으로 증가하다가 $b$ 가 $b_{\text{crit}}$ 를 넘어서면 평평하게 포화됩니다.

<!--en:2294243a-->
## 연습 문제

<!--en:788c2e66-->
1. **학습률을 고정한 채 배치 크기만 키우기**. :eqref:`eq_noisy-step` 및 :eqref:`eq_best-step` 의 식을 사용하여 $\eta$ 를 $\eta_0 = \eta_{\text{opt}}(b_0)$ 로 고정한 상태에서 배치 크기만 $b > b_0$ 로 늘리면 보장되는 단일 스텝 감소량이 $2 - (1 + b_{\text{noise}}/b)/(1 + b_{\text{noise}}/b_0) < 2$ 배로 개선되어 $b \to \infty$ 극한에서도 결코 두 배를 넘지 못함을 보이십시오.
   :exlabel:`ex_batch-size-fixed-rate`

<!--en:6bb1aa02-->
1. **시간 최적 배치 크기 대 연산 최적 배치 크기**. 배치 크기 $b$ 에서의 한 스텝이 실제 소요 시간 $t(b) = t_0(1 + b/b_{\text{sat}})$ 를 소비할 때, :eqref:`eq_steps-examples` 의 관계를 사용하여 총 소요 시간 $T(b) = t(b)S(b)$ 를 최소화하는 배치 크기 $b^\star$ 를 유도하고 데이터 오버헤드 $E(b^\star)/E_{\min}$ 을 계산하십시오.
   :exlabel:`ex_batch-size-time-optimal-compute-optimal`

<!--en:6b6b083c-->
1. [code] **훈련 중 신호와 잡음의 진화**. $\operatorname{tr}\boldsymbol{\Sigma}$, $\|\nabla f\|^2$, 그리고 비율 $b_{\text{noise}}$ 를 개별 반환하도록 `noise_scale`을 수정하고, 스텝 $0, 25, 50, 100, 200, 500, 1000, 2000, 3000$ 에서 `TinyLM`의 세 값을 모두 추적하여 $b_{\text{noise}}$ 의 $100\times$ 증가가 $\operatorname{tr}\boldsymbol{\Sigma}$ 의 상승이 아니라 주로 신호 $\|\nabla f\|^2$ 의 하락에서 비롯됨을 확인하십시오.
   :exlabel:`ex_batch-size-noise-scale-over-training`

<!--en:718b1d9a-->
1. [code] **임계 배치 크기 너머로의 스케일링**. :numref:`subsec_batch-size-steps` 의 `TinyLM` 목표 도달 스텝 스윕을 $b = 1{,}024$ 까지 확장하여 제곱근 규칙 $\eta \propto \sqrt{b}$ 를 계속 적용할 때와 $\eta$ 를 $b = 256$ 값으로 고정(clamping)할 때를 비교하고, 왜 $b_{\text{crit}}$ 위에서 $\eta$ 를 계속 키우면 수렴이 나빠지는지 설명하십시오.
   :exlabel:`ex_batch-size-past-elbow`

<!--en:27eaf5d4-->
[토론](https://d2l.discourse.group/t/36765)

<!--en:d8dc56bb-->
배치 크기, 그레이디언트 잡음 스케일 및 임계 배치 크기<br>**신호 전력 대 잡음 전력 · 2-배치 추정량 · 스텝 대 표본 파레토 경계 · 임계 배치 크기 · 선형 및 √b 학습률 규칙**

<!--en:b719757b-->
::: {.slide title="배치 크기를 두 배로 늘리면 언제 스텝 수가 절반이 될까요?"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:ad38c601-->
- **소배치**($b: 4 \to 16$, $4\times$): 잡음 지배 영역. 평균화가 표본 추출 분산 $\operatorname{tr}(\boldsymbol{\Sigma})/b$ 를 줄여 거의 일정한 데이터 비용($\approx 1.1\text{--}1.3\times E(4)$)으로 **스텝 수를 $\approx 3\times$ 단축**합니다.

<!--en:43fbae7a-->
- **대배치**($b: 64 \to 256$, $4\times$): 곡률 지배 영역. 미니배치 그레이디언트가 이미 $\nabla f$ 에 가까워 데이터·FLOP 비용을 두 배 치르면서도 **스텝 수는 $\approx 2\times$ 만 단축**됩니다.

<!--en:96eb71f5-->
- **전이 무릎 지점**($b_{\text{crit}} \approx b_{\text{noise}}$): 그레이디언트 잡음 스케일 $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ 이 지배합니다(McCandlish et al., 2018).

<!--en:263794ad-->
::: {.slide title="신호 전력, 잡음 전력 및 그레이디언트 잡음 스케일"}

<!--en:797916de-->
[미니배치의 신호 대 잡음비]{.kicker}

<!--en:4195f4ab-->
- **기대 제곱 노름 분해**:
  $$\mathbb{E}\big[\|\hat{\mathbf{g}}_b\|^2\big] = \underbrace{\|\nabla f\|^2}_{\text{Signal power}} + \underbrace{\frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}}_{\text{Noise power}}$$

<!--en:fe05393a-->
- **단순 그레이디언트 잡음 스케일**: 잡음 전력이 신호 전력과 같아지는 배치 크기:
  $$b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$$

<!--en:743d8572-->
- $b \ll b_{\text{noise}}$ 이면 $\hat{\mathbf{g}}_b$ 는 대부분 표본 잡음이고, $b \gg b_{\text{noise}}$ 이면 $\hat{\mathbf{g}}_b \approx \nabla f$ 입니다.

<!--en:07aa677e-->
::: {.slide title="전체 순회 없는 b_noise 2-배치 추정량"}

<!--en:027e1295-->
[온라인 잡음 스케일 추정]{.kicker}

<!--en:19b86129-->
- $\|\nabla f\|^2$ 을 직접 계산하려면 데이터셋 전체를 순회해야 합니다.

<!--en:754f274c-->
- 그 대신 두 미니배치 크기 $b_{\text{s}} < b_{\text{l}}$ 에서 평균 제곱 그레이디언트 노름 $N_b = \mathbb{E}[\|\hat{\mathbf{g}}_b\|^2]$ 을 측정하고 $2 \times 2$ 선형계 $N_b = \|\nabla f\|^2 + \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$ 를 풉니다:
  $$\operatorname{tr}\boldsymbol{\Sigma} \approx \frac{N_{b_{\text{s}}} - N_{b_{\text{l}}}}{1/b_{\text{s}} - 1/b_{\text{l}}}$$

<!--en:add7615f-->
- 그러면 신호 노름은 $\|\nabla f\|^2 \approx \frac{b_{\text{l}} N_{b_{\text{l}}} - b_{\text{s}} N_{b_{\text{s}}}}{b_{\text{l}} - b_{\text{s}}}$ 가 됩니다. 예를 들어 $N_{16} = 0.50$, $N_{2048} = 0.103$ 이면 $\operatorname{tr}\boldsymbol{\Sigma} \approx 6.4$, $\|\nabla f\|^2 \approx 0.10$, $b_{\text{noise}} \approx 64$ 입니다.

<!--en:713ef73f-->
::: {.slide title="TinyLM 훈련 중 b_noise의 증가 양상"}

<!--en:1494161b-->
[잡음 스케일의 동적 진화]{.kicker}

<!--en:cb84686c-->
- Adam($\eta = 3 \times 10^{-3}$) $500$ 스텝 전후로 `TinyLM`($b_{\text{s}} = 8, b_{\text{l}} = 256$ 시퀀스)에서 `noise_scale`을 측정하면:
  - **초기화 시점(스텝 0)**: $b_{\text{noise}} \approx 2$ 시퀀스. 미학습 상태의 모든 윈도가 동일한 전역 바이트 빈도 이동을 요구하므로 일관된 신호 $\|\nabla f\|^2$ 이 매우 큽니다.
  - **500스텝 이후**: 시퀀스 간 불일치 $\operatorname{tr}\boldsymbol{\Sigma}$ 는 남는 동안 $\|\nabla f\|^2$ 이 줄어들어 $b_{\text{noise}}$ 가 **$>30\times$ 커진 $\sim 50\text{--}150$ 시퀀스**로 증가합니다.

<!--en:aa9de17e-->
::: {.slide title="잡음 아래에서의 최적 스텝 크기와 단일 스텝 전진량"}

<!--en:8d7a0212-->
[잡음 하강 상한]{.kicker}

<!--en:0088a06a-->
- **잡음 $L$-매끄러운 하강 상한**:
  $$\mathbb{E}[f(\mathbf{x} - \eta\hat{\mathbf{g}}_b)] - f(\mathbf{x}) \le -\eta\|\nabla f\|^2 + \frac{L}{2}\eta^2\|\nabla f\|^2\Big(1 + \frac{b_{\text{noise}}}{b}\Big)$$

<!--en:622e330d-->
- **최적 스텝 크기 및 단일 스텝 감소량**:
  $$\eta_{\text{opt}}(b) = \frac{1}{L\,(1 + b_{\text{noise}}/b)}, \quad \Delta f_{\text{opt}}(b) = \frac{\|\nabla f\|^2}{2L\,(1 + b_{\text{noise}}/b)}$$

<!--en:f02ba678-->
- $b = b_{\text{noise}}$ 에서 $\eta_{\text{opt}}$ 와 $\Delta f_{\text{opt}}$ 는 모두 전체 배치($b \to \infty$) 값의 **정확히 절반**이 됩니다.

<!--en:f3a41488-->
::: {.slide title="스텝–데이터 파레토 경계와 임계 배치 크기"}

<!--en:7bcf4b44-->
[보편 상충 법칙]{.kicker}

<!--en:b548adb0-->
- **스텝 수 $S(b)$ 대 표본 수 $E(b) = b\,S(b)$**($E_{\min} = b_{\text{crit}}S_{\min}$):
  $$\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b}, \qquad \frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$$

<!--en:b8c8314d-->
- **소배치**($b = 0.1\,b_{\text{crit}}$): $11\,S_{\min}$ 스텝, 데이터는 단 $1.10\,E_{\min}$ 소비.

<!--en:4d16c020-->
- **임계 무릎 지점**($b = b_{\text{crit}}$): 균형 잡힌 **$2\,S_{\min}$ 스텝과 $2\,E_{\min}$ 데이터**.

<!--en:13532b42-->
- **과대 배치**($b = 10\,b_{\text{crit}}$): $b_{\text{crit}}$ 대비 스텝 절감은 $<50\%$ 에 그치면서 데이터 비용은 $5.5\times$ 급증($11\,E_{\min}$).

<!--en:cfd6e915-->
::: {.slide title="b_crit 아래에서 SGD가 선형 스케일링(η ∝ b)을 쓰는 이유"}

<!--en:7a9e2359-->
[비정규화 옵티마이저의 선형 스케일링 법칙]{.kicker}

<!--en:59405d5a-->
- **소배치 극한**($b \ll b_{\text{noise}}$):
  $$\eta_{\text{opt}}(b) = \frac{1}{L\,(1 + b_{\text{noise}}/b)} \approx \frac{b}{L\,b_{\text{noise}}} \implies \eta(b) = \frac{b}{b_0}\eta_0$$

<!--en:31a689fa-->
- **궤적 및 잡음 바닥 동치성**(Goyal et al., 2017): $(\eta_0, b_0)$ 에서의 작은 스텝 $k = b/b_0$ 번은 $\eta/b$(및 초과 손실 $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$)를 일정하게 유지한 채 $(k\eta_0, kb_0)$ 에서의 한 스텝과 일치합니다.

<!--en:f36d7d5d-->
- **$b_{\text{crit}}$ 너머의 포화**: $b \gg b_{\text{crit}}$ 에서는 $\eta_{\text{opt}} \to 1/L$ 로 수렴하므로 $b_{\text{crit}}$ 너머로 선형 스케일링을 계속하면 $\eta < 2/L$ 을 위반합니다.

<!--en:75643f1f-->
::: {.slide title="b_crit 아래에서 Adam이 제곱근 스케일링(η ∝ √b)을 쓰는 이유"}

<!--en:03b6e839-->
[적응적 옵티마이저의 제곱근 스케일링 법칙]{.kicker}

<!--en:d2a0edf1-->
잡음 지배 영역에서 왜 **Adam / AdamW**는 선형 스케일링 대신 **제곱근 스케일링** $\eta(b) = \sqrt{b/b_0}\,\eta_0$ 를 요구할까요(Malladi et al., 2022)?

<!--en:253ba539-->
- 미니배치 그레이디언트가 참 평균 $\bar{g}$ 와 표본 잡음 $z\,\frac{\sigma}{\sqrt{b}}$($z \sim \mathcal{N}(0, 1)$, $\frac{\sigma}{\sqrt{b}} \gg |\bar{g}|$)를 갖는 좌표를 생각해 봅시다.

<!--en:d16b6c14-->
- **이미 $\sqrt{b}$ 로 스케일링되는 Adam의 분모**: $\sqrt{\hat{v}_t} \approx \sqrt{\bar{g}^2 + \sigma^2/b} \approx \frac{\sigma}{\sqrt{b}}$ 이므로 $\sqrt{\hat{v}_t}$ 로 나누면 신호 드리프트가 자동으로 $\sqrt{b}$ 배 증폭됩니다:
  $$\Delta x_t \approx -\eta\,\frac{\bar{g} + z\,\sigma/\sqrt{b}}{\sigma/\sqrt{b}} = \underbrace{-\eta\,\frac{\sqrt{b}}{\sigma}\,\bar{g}}_{\text{Deterministic drift}} \;-\; \underbrace{\eta\,z}_{\text{Unit-variance step noise}}$$

<!--en:d180120e-->
- **작은 스텝 $k = b/b_0$ 번과 큰 스텝 $1$ 번 일치시키기**: $(\eta_0, b_0)$ 에서 작은 스텝 $k$ 번 동안 누적 드리프트는 $k \cdot \eta_0\frac{\sqrt{b_0}}{\sigma}\bar{g}$ 이고 누적 잡음 분산은 $k\,\eta_0^2$ 입니다. 배치 크기 $b = k b_0$ 인 단일 스텝이 누적 드리프트와 누적 분산을 **동시에** 일치시키려면 다음이 성립해야 합니다:
  $$\eta(b) = \sqrt{k}\,\eta_0 = \sqrt{\frac{b}{b_0}}\;\eta_0$$

<!--en:5ffde008-->
::: {.slide title="TinyLM에서의 목표 도달 스텝 스케일링 실험"}

<!--en:ea2b44d4-->
[언어 모델 스윕]{.kicker}

<!--en:5814ab3c-->
- $b \in \{4, 16, 64, 256\}$ 시퀀스에 걸쳐 홀드아웃 검증 손실 $1.9$ nats까지 Adam($\eta = 0.003\sqrt{b/64}$)으로 `TinyLM`을 훈련하면:
  - **$b = 4 \to 16$**($4\times$): 스텝 수가 약 **$3\times$** 감소하여($\approx 4{,}000 \to 1{,}200$) 점선 완벽 스케일링 직선($S \propto 1/b$)을 밀접히 따릅니다.
  - **$b = 64 \to 256$**($4\times$): $b$ 가 $b_{\text{crit}} \sim 100$ 을 가로지르면서 스텝 수는 약 **$2\times$**만 줄어들고($\approx 430 \to 215$) 처리된 총 시퀀스 수는 두 배로 늘어납니다($\approx 27{,}000 \to 55{,}000$).

<!--en:0946aceb-->
::: {.slide title="FashionCNN에서의 목표 도달 스텝 스케일링 실험"}

<!--en:e864ea36-->
[이미지 분류기 스윕]{.kicker}

<!--en:2a3e27f0-->
- $b \in \{8, 32, 128, 512, 2048\}$ 장의 이미지에 걸쳐 손실 $0.35$ 까지 Adam으로 `FashionCNN`을 훈련하면:
  - **$b = 8 \to 32 \to 128$**: 총 표본 비용이 서서히 오르는 동안($\sim 19{,}000\text{--}32{,}000$ 장) 스텝 수가 거의 선형으로 감소합니다($2{,}300\text{--}3{,}000$ 스텝에서 약 $700$, 이어서 약 $240$ 스텝으로).
  - **$b = 512 \to 2{,}048$**($4\times$): 스텝 수는 약 3분의 1만 줄이는 데 그치면서($\approx 120 \to 80$) 데이터 비용은 $163{,}840$ 장으로 거의 세 배 증가합니다.

<!--en:252d2a8d-->
::: {.slide title="1/b 최소제곱 회귀로 S_min과 b_crit 피팅하기"}

<!--en:cafa72dc-->
[임계 배치 크기 추출]{.kicker}

<!--en:353e1abf-->
- $S(b) = S_{\min}\!\left(1 + \frac{b_{\text{crit}}}{b}\right) = S_{\min} + (S_{\min}b_{\text{crit}})\frac{1}{b}$ 는 $1/b$ 에 선형이므로 가중 선형 회귀로 스텝 수에서 두 점근량을 직접 추출합니다.
  - **절편**: 최소 전체 배치 스텝 하한 $S_{\min}$.
  - **기울기 / 절편**: 경험적 임계 배치 크기 $b_{\text{crit}}$.

<!--en:af54f005-->
- 피팅된 값(`TinyLM` $b_{\text{crit}} \sim 80\text{--}110$ 시퀀스, `FashionCNN` $b_{\text{crit}} \sim 200\text{--}350$ 장)은 2-배치 그레이디언트 잡음 추정치 $b_{\text{noise}}$ 와 자릿수가 잘 일치합니다.

<!--en:8f8f847c-->
::: {.slide title="보편 정규화 파레토 곡선으로의 수렴"}

<!--en:0bdf4442-->
[스텝 대 표본 경계]{.kicker}

<!--en:6714c7de-->
- $\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b}$ 와 $\frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$($E_{\min} = b_{\text{crit}}S_{\min}$) 사이에서 $b / b_{\text{crit}}$ 를 소거하면 아키텍처 무관 쌍곡선을 얻습니다:
  $$\left(\frac{E}{E_{\min}} - 1\right)\left(\frac{S}{S_{\min}} - 1\right) = 1$$

<!--en:242f807a-->
- `TinyLM`과 `FashionCNN`을 피팅된 $(S_{\min}, E_{\min})$ 으로 재스케일링하면 두 모델이 단일 곡선 위로 포개집니다.
  - **좌상단 팔**($b \ll b_{\text{crit}}$): 데이터 효율적($E \approx E_{\min}$), 많은 직렬 스텝.
  - **무릎 지점**($b = b_{\text{crit}}$): $(2E_{\min}, 2S_{\min})$.
  - **우하단 팔**($b \gg b_{\text{crit}}$): 스텝 수 포화($S \approx S_{\min}$), 데이터 비용 폭증.

<!--en:2f9104b8-->
::: {.slide title="SGD 선형 스케일링 규칙(η ∝ b) 검증하기"}

<!--en:e4d53194-->
[FashionCNN 위의 모멘텀 SGD]{.kicker}

<!--en:dd7a785c-->
- 고정 데이터 예산 $E = 12{,}800$ 장($1/5$ 에포크)에서 $b = 8$($1{,}600$ 스텝)과 $b = 64$($200$ 스텝)에 대해 $2$ 배수 학습률 격자 위에서 모멘텀 SGD($\beta = 0.9$)를 스윕하면:
  - 배치 크기를 **$8\times$ 확대**($8 \to 64$)할 때 U자형 손실 곡선과 최적 학습률이 오른쪽으로 **$4\text{--}8\times$** 이동합니다($0.0125 \to 0.05\text{--}0.10$).
  - $b = 64$ 로 가면서 $\eta$ 를 $0.0125$ 에 그대로 두면 $200$-스텝 실행의 이동 예산이 심각하게 부족해집니다.

<!--en:4739626c-->
::: {.slide title="Adam 제곱근 스케일링 규칙(η ∝ √b) 검증하기"}

<!--en:83198386-->
[64× 배치 증가에 걸친 FashionCNN 위의 Adam]{.kicker}

<!--en:362b9bed-->
- 동일한 $12{,}800$ 장 예산에서 $13$ 개 점의 $2$ 배수 격자에 걸쳐 Adam 아래 배치 크기를 **$64\times$ 확대**($b = 2 \to 128$)하면:
  - **스케일링 없음($1\times$)**: $b = 128$ 에서 $\eta$ 가 $4\text{--}8\times$ 너무 작아 약 $0.1$ nats 손해를 봅니다.
  - **제곱근 규칙**($\sqrt{64} = 8\times = 2^3$, 격자 $+3$ 칸): 경험적 최적점($\eta = 0.0064$) 또는 격자 한 칸 이내에 정확히 안착합니다.
  - **선형 규칙**($64\times = 2^6$, 격자 $+6$ 칸): 불안정한 오른쪽 벽으로 지나쳐 세 규칙 중 최악의 손실을 내며, 이 학습률이나 한 칸 위에서는 손실이 $\log 10 \approx 2.3$ 에 머물러 전혀 학습하지 못합니다.

<!--en:c8d6d134-->
::: {.slide title="동적 배치 크기 램프와 실무 선택 레시피"}

<!--en:f3151170-->
[엔지니어링 플레이북]{.kicker}

<!--en:edf89931-->
- **훈련 중 $b$ 를 점진적으로 키우는 이유**: $b_{\text{noise}}$ 가 스텝 0부터 중반 사이에 $10\text{--}100\times$ 커질 수 있으므로 최첨단 실행들은 $b$ 를 동적으로 키웁니다(예: Llama 3의 $4\text{M} \to 16\text{M}$ 토큰).

<!--en:0ab6a809-->
- **4단계 선택 프로토콜**:
  1. GPU 텐서 코어가 포화되도록 $b \ge b_{\text{sat}}$ 로 설정합니다.
  2. 스텝 $300\text{--}500$ 에서 웜업 이후의 $b_{\text{noise}}$ 를 측정합니다.
  3. 연산 병목이면 $b \lesssim 0.3\,b_{\text{crit}}$, 시간 병목이면 $b \approx b_{\text{crit}}$ 를 택합니다.
  4. 선형 웜업과 함께 $\eta \propto b$(SGD) 또는 $\eta \propto \sqrt{b}$(AdamW)로 스케일링합니다.

<!--en:7427cffb-->
::: {.slide title="개념 점검: 2-배치 추정량과 스케일링 규칙"}

<!--en:929b7671-->
[개념 점검]{.kicker}

<!--en:c6382487-->
각 배치 크기 시나리오에 대한 정량적 예측을 구해 보십시오.

<!--en:644e8189-->
1. **2-배치 추정량**: 스텝 $500$ 에서 $b_{\text{s}} = 10$ 과 $b_{\text{l}} = 100$ 의 평균 제곱 그레이디언트 노름을 측정한 결과 $N_{10} = 1.0$, $N_{100} = 0.19$ 가 나왔습니다. $\operatorname{tr}\boldsymbol{\Sigma}$, $\|\nabla f\|^2$, $b_{\text{noise}}$ 는 각각 얼마입니까?

<!--en:ce4492b4-->
2. **$b_{\text{crit}}$ 부근에서의 GPU 추가**: $b_{\text{crit}} = 100$ 인 환경에서 `TinyLM`을 $b = 64$, $\eta = 3 \times 10^{-3}$ 으로 AdamW 훈련 중입니다. GPU 두 개를 써서 배치 크기를 $b = 128$ 로 두 배 늘릴 때 제곱근 규칙이 권장하는 학습률은 얼마이며, 스텝 수 $S(b)$ 는 몇 배로 줄고 총 데이터 $E(b)$ 는 몇 배로 늘어납니까?

<!--en:3e4d835d-->
3. **큰 $b$ 에서 웜업이 필수적인 이유**: 훈련 중반의 $b_{\text{crit}} = 256$ 이라 할 때, 왜 웜업 없이 스텝 $t = 1$ 부터 곧바로 $\sqrt{256/16} = 4\times$ 키운 학습률을 적용하면 안 됩니까?

<!--en:557b98b6-->
**정답:**

<!--en:1fcd5d43-->
1. $\operatorname{tr}\boldsymbol{\Sigma} = \frac{1.0 - 0.19}{1/10 - 1/100} = \frac{0.81}{0.09} =$ **$9.0$**, $\|\nabla f\|^2 = 0.19 - \frac{9.0}{100} =$ **$0.10$**, 그리고 **$b_{\text{noise}} = \frac{9.0}{0.10} = 90$**입니다.

<!--en:1f81038b-->
2. 제곱근 스케일링은 **$\eta = \sqrt{2} \times 3 \times 10^{-3} \approx 4.24 \times 10^{-3}$**을 권장합니다. 스텝 수는 $\frac{1 + 100/64}{1 + 100/128} = \frac{2.5625}{1.78125} \approx$ **$1.44\times$** 감소하고(GPU 2개에서 소요 시간 $69\%$), 처리된 총 데이터는 $\frac{1 + 128/100}{1 + 64/100} = \frac{2.28}{1.64} \approx$ **$1.39\times$(데이터 $+39\%$)** 증가합니다.

<!--en:b41602a6-->
3. 스텝 $t = 0$ 에서는 $b_{\text{noise}}(0) \approx 2 \ll 256$ 이므로 $b = 256$ 이 초반에는 깊은 곡률 지배 영역($b \gg b_{\text{noise}}(0)$)에 놓여 있어 $4\times$ 키운 학습률이 초기 안정성 상한을 초과하기 때문입니다.

<!--en:c660a564-->
::: {.slide title="요약: 그레이디언트 잡음 스케일과 임계 배치 크기"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:70ad3065-->
| 물리량 / 법칙 | 수학적 공식 | 영역 / 스케일링 거동 | 실무적 함의 |

<!--en:0802a335-->
| **미니배치 제곱 노름** | $\mathbb{E}\|\hat{\mathbf{g}}_b\|^2 = \|\nabla f\|^2 + \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$ | 신호 전력 $+\; 1/b$ 잡음 전력 | 두 배치 크기 $b_{\text{s}} < b_{\text{l}}$ 로부터 $\operatorname{tr}\boldsymbol{\Sigma}$ 와 $\|\nabla f\|^2$ 추정 가능 |

<!--en:69e5acbb-->
| **그레이디언트 잡음 스케일** | $b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$ | $\|\nabla f\|^2$ 감소에 따라 훈련 중 $10\text{--}100\times$ 성장 가능 | 임계 배치 크기 $b_{\text{crit}}$ 의 헤세 프리 예측기 |

<!--en:0110c915-->
| **스텝–데이터 파레토 곡선** | $\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b},\; \frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$ | 보편 쌍곡선 $(E/E_{\min}-1)(S/S_{\min}-1) = 1$ | $b = b_{\text{crit}}$ 에서 $S = 2S_{\min}$ 및 $E = 2E_{\min}$; $b_{\text{crit}}$ 초과 시 수확 체감 |

<!--en:ed60f0a8-->
| **SGD 학습률 스케일링** | $\eta(b) = \frac{b}{b_0}\,\eta_0$ ($b \ll b_{\text{crit}}$) | $b_{\text{crit}}$ 까지 선형 증가 후 $1/L$ 에서 포화 | 일정한 잡음 바닥 $\eta/b$ 에서 작은 스텝 $k$ 번과 큰 스텝 $1$ 번 일치 |

<!--en:9dab49bd-->
| **AdamW 학습률 스케일링** | $\eta(b) = \sqrt{\frac{b}{b_0}}\,\eta_0$ ($b \ll b_{\text{crit}}$) | $\sqrt{\hat{v}_t} \approx \sigma/\sqrt{b}$ 가 $\sqrt{b}$ 를 공급하므로 제곱근 증가 | 작은 초기 $b_{\text{noise}}(0)$ 대응을 위해 선형 웜업(또는 배치 램프) 병행 |
