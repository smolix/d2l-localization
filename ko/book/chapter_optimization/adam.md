<!--en:a8637903-->
# Adam과 AdamW

<!--en:ef5fe0e6-->
:numref:`sec_test_models` 에서 기본 미니배치 SGD가 `TinyLM`에서 약 $2.1$ nats/byte의 손실에 도달하려면 $\eta = 0.5$ 의 학습률이 필요했습니다. 반면 이보다 백 배 이상 작은 학습률인 $\eta = 3 \times 10^{-3}$ 을 사용하는 Adam은 아래에서 직접 측정하듯 동일한 $2{,}000$ 스텝 만에 $1.59$ nats/byte에 도달합니다. 명목 학습률이 백 배나 작은 옵티마이저가 왜 더 빠르게 학습하며, 왜 트랜스포머의 보편적인 기본 옵티마이저가 되었을까요?

<!--en:894e3ede-->
모멘텀(:numref:`sec_momentum`)은 시간에 걸쳐 그레이디언트를 평균 내지만 모든 매개변수에 여전히 단일 스칼라 스텝 크기를 적용합니다. 그러나 심층 신경망, 특히 트랜스포머에서는 임베딩, 어텐션 투영, MLP 층, 정규화 매개변수에 걸쳐 그레이디언트 크기가 수 자릿수씩 차이 납니다. **Adam**(*Adaptive Moment Estimation*, :citet:`Kingma.Ba.2014` 참조)은 **AdaGrad** :cite:`Duchi.Hazan.Singer.2011` 와 **RMSProp** :cite:`Tieleman.Hinton.2012` 을 거쳐 발전한 좌표별 제곱평균제곱근(RMS) 그레이디언트 선조건자를 모멘텀과 결합합니다. 각 좌표의 업데이트를 고유한 과거 그레이디언트 스케일로 나누면 학습률 $\eta$ 는 원시 그레이디언트에 대한 승수가 아니라 매개변수 공간에서의 직접적인 스텝 길이가 됩니다.

<!--en:8315c05e-->
하지만 바로 이 좌표별 나눗셈이 표준 $\ell_2$ 정칙화를 망가뜨립니다. 손실에 $\frac{\lambda}{2}\|\mathbf{x}\|^2$ 을 더하면 각 가중치의 감쇠 속도가 그레이디언트 스케일의 역수로 재스케일링되기 때문입니다. :citet:`Loshchilov.Hutter.2019` 연구진은 가중치 감쇠를 적응적 선조건자에서 분리함으로써 이 문제를 해결한 **AdamW**를 제안했습니다. 이 절에서는 AdaGrad와 RMSProp에서 Adam으로 이어지는 발전 과정을 추적하고, `TinyLM`에서 좌표별 그레이디언트 스케일을 측정해 모멘텀 SGD와 Adam을 비교한 뒤, AdamW와 가중치 감쇠 시간 척도 $\tau = 1/(\eta\lambda)$ 및 평형 노름을 유도하고 어떤 매개변수 그룹을 가중치 감쇠에서 면제해야 하는지 상세히 다룹니다.

<!--en:8056206f-->
## 좌표별 적응적 학습률

<!--en:a42d48be-->
### AdaGrad와 RMSProp

<!--en:1ba631ca-->
희소하거나 이질적인 특성을 가진 모델(예: 흔한 토큰은 매 미니배치마다 등장하지만 희귀 토큰은 가끔만 등장하는 토큰 임베딩)에서는 단일 전역 학습률 하나로 모든 좌표를 적절히 다룰 수 없습니다. **AdaGrad** :cite:`Duchi.Hazan.Singer.2011` 는 제곱 그레이디언트의 누적합 $\mathbf{s}_t$ 를 원소별로 축적하고 각 좌표의 스텝을 $\sqrt{\mathbf{s}_t + \epsilon}$ 에 반비례하여 스케일링합니다.

<!--en:f0633bad-->
여기서 $\mathbf{s}_0 = \mathbf{0}$ 이고 $\epsilon > 0$ 은 0으로 나누는 것을 방지합니다. 축 정렬 계곡에서 각 좌표를 자기 자신의 그레이디언트 크기로 스케일링하면 방향별 곡률 차이가 자동으로 상쇄되어, :numref:`subsec_gd-preconditioning` 의 대각 선조건자에 대한 그레이디언트 기반 근사 역할을 합니다(:numref:`subsec_mdl-per-coordinate`).

<!--en:0a169e47-->
$\mathbf{s}_t$ 는 제곱 그레이디언트를 상한 없이 단조 누적하므로 지속적인 확률적 그레이디언트 아래에서 AdaGrad의 유효 스텝 크기는 $O(t^{-1/2})$ 로 감쇠하여 비볼록 심층 신경망에서 학습을 조기에 멈추게 만듭니다. **RMSProp** :cite:`Tieleman.Hinton.2012` 은 누적합을 $\sim 1/(1-\beta_2)$ 스텝 윈도에 걸친 제곱 그레이디언트의 지수 이동 평균(EMA) $\mathbf{v}_t$ 로 대체합니다.

<!--en:7ba73e1a-->
*(참고: 표준 최적화 표기법을 따라 여기서 $\mathbf{v}_t$ 는 :numref:`sec_momentum` 의 속도 벡터가 아니라 2차 모멘트 제곱 그레이디언트 평균을 나타냅니다.)* 아주 오래된 그레이디언트를 잊어버림으로써 RMSProp은 적당한 학습률 $\eta = 0.4$ 에서도 사라지지 않는 스텝 크기를 유지합니다.

<!--en:7913f864-->
:eqref:`eq_rmsprop` 의 두 가지 성질에 주목해 보십시오.

<!--en:246c077e-->
1. **편향 보정 부재 시 초기 스텝 증폭**: $\mathbf{v}_0 = \mathbf{0}$ 이므로 첫 스텝에서 $\mathbf{v}_1 = (1 - \beta_2)\mathbf{g}_1^2$ 이 되어, $\beta_2 = 0.9$ 에서는 $\eta/\sqrt{1-\beta_2} \approx 3.16\,\eta$($\beta_2 = 0.999$ 에서는 $31.6\,\eta$) 크기의 과도한 초기 점프가 발생합니다.

<!--en:a4103cec-->
2. **정규화된 스텝 길이**: 어떤 좌표의 그레이디언트 크기가 대체로 일정하면 $\sqrt{v_t} \approx |g_t|$ 가 되어 $|g_t|$ 가 아무리 작아지더라도 업데이트 크기는 $\approx \eta$ 로 유지됩니다. 따라서 최소점 부근에서 고정 학습률 적응적 기법은 스케줄(:numref:`sec_scheduler`)로 $\eta$ 를 감쇠시킬 때까지 $O(\eta)$ 근방 안에서 진동합니다.

<!--en:7d762b3b-->
### Adam과 편향 보정

<!--en:d91eeacc-->
**Adam** :cite:`Kingma.Ba.2014` 은 1차 모멘트(모멘텀, $\mathbf{m}_t$)의 EMA와 중심화하지 않은 2차 모멘트($\mathbf{v}_t$)의 EMA를 결합하고 두 추정량 모두에 정확한 **편향 보정**(bias correction)을 적용합니다. $\mathbf{v}_0 = \mathbf{0}$ 에서 $\mathbf{v}_t = (1-\beta_2)\sum_{s=1}^t \beta_2^{t-s}\mathbf{g}_s^2$ 을 전개해 보면 가중치의 합이 $1$ 이 아니라 $1 - \beta_2^t$ 임을 알 수 있습니다. 따라서 $1 - \beta_1^t$ 과 $1 - \beta_2^t$ 로 나누면 불편향 모멘트 추정량 $\hat{\mathbf{m}}_t$ 와 $\hat{\mathbf{v}}_t$ 를 얻습니다.

<!--en:7a1252af-->
매개변수 업데이트는 편향 보정된 1차 모멘트를 좌표별 RMS 스케일 $\sqrt{\hat{\mathbf{v}}_t}$ 로 나눕니다.

<!--en:5c2b5f66-->
표준 기본값은 $\beta_1 = 0.9$, $\beta_2 = 0.999$(대규모 언어 모델 학습에서는 $\beta_2 = 0.95$ :cite:`brown2020language`), $\epsilon = 10^{-8}$ 입니다. $t = 1$ 에서는 $\hat{\mathbf{m}}_1 = \mathbf{g}_1$, $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$ 이므로 첫 스텝은 정확히 $-\eta\,\operatorname{sign}(\mathbf{g}_1)$ 이 됩니다.

<!--en:e2a17231-->
보다 일반적으로 목적함수의 임의의 좌표를 양의 상수 $c > 0$ 배 재스케일링하면 $\hat{m}_{t,i}$ 와 $\sqrt{\hat{v}_{t,i}}$ 모두에 $c$ 가 곱해져 그 비율은 불변으로 남습니다($\epsilon \to 0$ 극한). 즉, **Adam에서 $\eta$ 는 매개변수 공간에서의 직접적인 좌표 스텝 길이를 지정합니다**. 그레이디언트 부호가 일관된 좌표는 스텝당 $\approx \eta$ 만큼 이동하고, 영평균 잡음이 지배하는 좌표는 $\approx \eta\sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23\,\eta$ 만큼 이동합니다.

<!--en:bf6d195e-->
Adam을 처음부터 구현하려면 각 매개변수 텐서마다 스텝 카운터 $t$ 와 두 버퍼 $(\mathbf{m}, \mathbf{v})$ 를 유지하면 됩니다.

<!--en:bf97666a-->
## 언어 모델에서의 Adam

<!--en:0b5e2a05-->
### `TinyLM`에서의 그레이디언트 스케일과 SGD 비교

<!--en:55d22636-->
트랜스포머에서 좌표별 스케일링이 왜 그토록 결정적일까요? `TinyLM`(:numref:`subsec_tinylm`) 전반의 그레이디언트 스케일을 측정하기 위해 먼저 `WikiText103` 데이터셋($b = 64$, 윈도 길이 $64$)을 불러옵니다.

<!--en:cf723051-->
다음으로 $10$ 개의 미니배치에 걸쳐 각 매개변수 텐서의 제곱평균제곱근(RMS) 그레이디언트를 계산하는 `gradients(model, data)`, 매개변수 값을 복제하는 `snapshot(model)`, 그리고 Adam($\eta = 3 \times 10^{-3}$)을 사용하는 초기 `TinyLM` 인스턴스를 정의합니다.

<!--en:a9ff1c09-->
`rms_by_kind`를 통해 텐서들을 $8$ 개의 기능별 매개변수 종류로 묶어, 스텝 $0$ 과 스텝 $500$ 에서의 RMS 그레이디언트 크기를 정규화된 Adam 스텝 길이 $\|\Delta\mathbf{x}\|_{\text{RMS}} / \eta$ 와 나란히 비교합니다.

<!--en:4bbed372-->
원시 그레이디언트 크기는 초기화 시점에 **$40\times$ 범위**(토큰 임베딩의 $\sim 2 \times 10^{-4}$ 부터 편향의 $\sim 7 \times 10^{-3}$ 까지)에 걸쳐 벌어져 있으며 스텝 $500$ 에서도 **$15\times$ 범위**에 걸쳐 있습니다. SGD에서는 단일 스칼라 학습률이 그레이디언트가 가장 큰 그룹(편향, LayerNorm, 출력 헤드)을 임베딩보다 $15\text{--}40\times$ 빠르게 움직이는 반면, Adam에서는 여덟 개 매개변수 그룹 전체의 정규화된 스텝 크기가 좁은 $2\times$ 대역($0.1\eta\text{--}0.3\eta$, 순수 잡음 비율 $\sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23$ 부근) 안에 들어옵니다.

<!--en:9fc21fb7-->
`TinyLM`의 그레이디언트 스케일이 $10^{-4}\text{--}10^{-2}$ 부근에 놓이고 Adam의 EMA에 $(1-\beta_1) = 0.1$ 이 포함되므로, $\eta \sim 3 \times 10^{-3}$ 인 Adam은 $\eta \sim 0.3$ 인 모멘텀 $0.9$ SGD와 비슷한 크기의 매개변수 스텝을 만들어 냅니다. 공유된 $3$ 개의 시드에서 두 옵티마이저를 비교하기 위해 먼저 모델과 옵티마이저 클로저 `make_lm`, `make_sgd`, `make_adam`을 설정합니다.

<!--en:b105798f-->
그런 다음 시드마다 동일한 초기 가중치에서 출발하여 모멘텀 SGD는 $\eta \in \{0.1, 0.3, 0.5, 1.0\}$ 에 걸쳐, Adam은 $\eta \in \{3 \times 10^{-4}, 10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}\}$ 에 걸쳐 스윕합니다.

<!--en:60a250e9-->
각 옵티마이저를 최적 학습률(`best_rate`)에서 요약하여 유효 학습률 범위(최적치 대비 $0.15$ nats 이내), $1.8$ nats 도달 스텝 수, 최대 단일 스텝 손실 급등 폭, 평활화된 손실 궤적을 비교합니다.

<!--en:7102bfae-->
`TinyLM`에서 Adam은 모멘텀 SGD보다 거의 절반의 스텝($1{,}100\text{--}1{,}500$ 대비 $650\text{--}800$) 만에 목표 손실 $1.8$ nats에 도달하고, 더 낮은 최종 손실로 마치며, $10\times$ 폭의 유효 학습률 구간($10^{-3}$ 부터 $10^{-2}$ 까지)에서 안정적으로 작동하고, 정규화된 업데이트 길이가 $\eta$ 로 유계되어 있어 $\eta = 3 \times 10^{-2}$ 에서도 유한한 손실을 유지합니다. 반면 SGD의 최적 학습률 $\eta = 0.3$ 은 발산 바로 한 칸 아래에 아슬아슬하게 자리합니다. 최악 단일 스텝 손실 급등 폭이 Adam보다 몇 배나 크며, $\eta = 0.5$ 에서는 대부분의 실행이 `inf`로 발산합니다. 서브워드 어휘 사전을 쓰는 더 큰 트랜스포머에서는 블록별 헤세 이질성 :cite:`Zhang.Chen.Ding.ea.2024` 과 두꺼운 꼬리(heavy-tailed) 토큰 빈도 분포 :cite:`Kunstner.Chen.Lavington.ea.2023,Kunstner.Yadav.Milligan.ea.2024` 때문에 이 격차가 더욱 벌어집니다.

<!--en:333a8557-->
이 실행에서는 한 번의 급등이 SGD 시드 하나를 크게 후퇴시켜 끝내 $1.8$ 에 도달하지 못하게 만듭니다.

<!--en:f11b62d5-->
### $\epsilon$ 의 역할과 2차 모멘트 추정치의 한계

<!--en:6dbe2a5b-->
:eqref:`eq_adam-update` 에서 $\epsilon$ 은 최대 유효 좌표 학습률의 상한을 $\eta / \epsilon$ 으로 제한하며, $\epsilon \gg \sqrt{\hat{v}_{t,i}}$ 극한에서 Adam은 스텝 크기 $(1-\beta_1)\eta/\epsilon$ 인 모멘텀 SGD로 환원됩니다. 반대로 $\beta_2$ 가 너무 작으면 기억이 짧은 2차 모멘트 추정치가 가끔 나타나는 큰 반대 방향 그레이디언트보다 빈번한 작은 그레이디언트에 더 큰 가중치를 줄 수 있습니다. :citet:`Reddi.Kale.Kumar.2019` 연구진은 이 현상을 이용해 작은 $\beta_2$ 의 Adam이 수렴에 실패하는 합성 주기 볼록 반례($+4, -1, -1$)를 구성했습니다(:numref:`subsec_mdl-adam-counterexample`, :exref:`ex_adam-two-repairs-variance-estimate` 참조). 실무에서는 $\beta_2 \in [0.95, 0.999]$ 를 유지하는 것만으로도 단조 누적 최댓값(AMSGrad) 없이 이러한 병리 현상을 예방할 수 있습니다.

<!--en:faf73fbb-->
## 분리된 가중치 감쇠(AdamW)

<!--en:7b574ad8-->
### 결합된 $\ell_2$ 정칙화 대 분리된 가중치 감쇠

<!--en:6529a6bf-->
기본 SGD(:numref:`sec_weight_decay`)에서는 목적함수에 $\ell_2$ 페널티 $\frac{\lambda}{2}\|\mathbf{x}\|^2$ 을 더하면 그레이디언트에 $\lambda\mathbf{x}_t$ 가 더해지며, 이는 매 스텝 전에 가중치를 $(1 - \eta\lambda)$ 배 축소하는 것과 수학적으로 정확히 일치합니다.

<!--en:52fe8f24-->
그러나 페널티가 더해진 그레이디언트 $\mathbf{g}_t + \lambda\mathbf{x}_t$ 를 Adam에 입력하면 페널티 항까지 좌표 선조건자 $\sqrt{\hat{v}_{t,i}} + \epsilon$ 으로 나누어집니다.

<!--en:35729dec-->
결합된 $\ell_2$ 정칙화 아래에서는 손실 그레이디언트가 작은 가중치가 큰 그레이디언트를 가진 가중치보다 최대 $10^3\times$ 더 공격적으로 감쇠되거나, $\lambda|x_{t,i}|$ 가 손실 그레이디언트를 압도할 때 Adam이 페널티를 자기 자신의 크기로 정규화해 버려 $\lambda|x| \sim |g_{\text{loss}}|$ 가 될 때까지 스텝당 $\eta$ 의 속도로 가중치를 0으로 몰아붙입니다.

<!--en:0d7dd9bb-->
:citet:`Loshchilov.Hutter.2019` 연구진은 적응적 경사 스텝으로부터 가중치 감쇠를 분리한 **AdamW**를 도입했습니다.

<!--en:3744beaf-->
여기서 $\hat{\mathbf{m}}_t$ 와 $\hat{\mathbf{v}}_t$ 는 순수하게 데이터 손실 그레이디언트 $\mathbf{g}_t$ 로부터만 계산됩니다.

<!--en:1d103323-->
`TinyLM`에서 감쇠 없음, 결합된 `Adam + l2`, 분리된 `AdamW`를 비교하기 위해, 먼저 임베딩이 아닌 2차원 가중치 행렬들의 원소별 RMS를 측정하는 `matrix_rms`와 스텝 손실 및 $250$ 스텝마다의 행렬 RMS를 함께 기록하는 `train_tracked`를 정의합니다.

<!--en:7b802673-->
공유 시드에서 $\eta = 3 \times 10^{-3}$, $\lambda = 0.1$ 로 세 설정 모두 $1{,}000$ 스텝 실행해 보면 결합된 $\ell_2$ 페널티와 분리된 가중치 감쇠의 극적인 차이가 드러납니다.

<!--en:8f23c06c-->
$\lambda = 0.1$ 인 결합 `Adam + l2`는 은닉 가중치 행렬의 RMS를 초기 $0.045$ 에서 $< 0.003$ 까지 붕괴시켜 신경망의 표현력을 파괴하고 유니그램 바이트 빈도 엔트로피($\sim 3.2$ nats/byte) 수준에서 정체됩니다. 반면 분리된 `AdamW`는 가중치 성장을 유계로 묶어 두면서도 비정칙화 베이스라인과 나란히 깨끗하게 학습됩니다.

<!--en:c41f0208-->
### 감쇠 시간 척도와 평형 노름

<!--en:3d808424-->
Adam의 정규화된 업데이트 방향을 $\mathbf{u}_t = \hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ 라 쓰고 :eqref:`eq_adamw` 의 점화식을 $t$ 스텝에 걸쳐 전개하면 다음을 얻습니다.

<!--en:b2eb197f-->
따라서 AdamW는 매개변수 $\mathbf{x}_t$ 를 감쇠 인자 $1 - \eta\lambda \approx e^{-\eta\lambda}$ 와 다음 특성 **감쇠 시간 척도**(decay timescale)를 갖는 과거 업데이트들의 지수 가중 이동 평균으로 표현합니다.

<!--en:b9b66ece-->
단위는 스텝입니다 :cite:`Wang.Aitchison.2025`. $\eta = 3 \times 10^{-3}$, $\lambda = 0.1$ 에서 감쇠 시간 척도는 $\tau = 1 / 0.0003 \approx 3{,}333$ 스텝입니다. $T$ 스텝 실행 동안 가중치 감쇠는 $T / \tau = T\eta\lambda$ 번의 시간 척도에 걸쳐 작용합니다.

<!--en:6c1dcbd9-->
$\tau = 1/(\eta\lambda)$ 보다 긴 실행에서는 초기 가중치가 감쇠해 사라지고, 각 좌표 $x_{t,i}$ 는 스텝당 축소량 $\eta\lambda x_{t,i}$ 와 정규화된 업데이트 $-\eta n_{t,i}$(평균 제곱이 $\sigma^2 \approx 1$ 인 $n_{t,i} = g_{t,i}/\sqrt{\hat{v}_{t,i}}$) 주입이 균형을 이루는 확률적 **평형 노름**(equilibrium norm)에 도달합니다. 곡률 자리에 $\lambda_{\text{decay}}$ 를 넣으면 SGD 잡음 공(:numref:`sec_sgd`)과 정확히 동일한 분산 점화식에 의해 다음이 성립합니다.

<!--en:fc419ecd-->
제곱평균제곱근 가중치 크기를 $\text{RMS}(\mathbf{x}_\infty) \propto \sqrt{\eta / (2\lambda)}$ 로 안정화하면 정규화된 가중치 행렬의 **상대 각도 업데이트 속도**(relative angular update rate)가 $\eta / \text{RMS}(\mathbf{x}_\infty) \propto \sqrt{2\eta\lambda}$ 에 고정되어(*회전 평형(rotational equilibrium)*, :citet:`Kosson.Messmer.Jaggi.2024` 참조), 긴 사전학습 실행 동안 비정칙화 가중치가 통제 불능의 $\sqrt{t}$ 무작위 보행 성장을 일으켜 유효 각도 스텝 크기를 $1/\sqrt{t}$ 로 떨어뜨리는 현상을 막아 줍니다 :cite:`DAngelo.Andriushchenko.Varre.ea.2024`. $\eta$ 를 스윕할 때 스텝당 축소율 $s = \eta\lambda$(따라서 시간 척도 $\tau = 1/s$)를 고정하면 학습률 탐색과 감쇠 시간 척도를 깔끔하게 분리할 수 있습니다 :cite:`Loshchilov.Hutter.2019,Wang.Aitchison.2025,Bergsma.Dey.Gosal.ea.2025b`.

<!--en:04ee3719-->
### 가중치 감쇠 면제 매개변수와 옵티마이저 상태 메모리

<!--en:6842756a-->
표준 트랜스포머 레시피는 가중치 행렬에만 분리된 가중치 감쇠를 적용하고 편향과 정규화 매개변수는 면제합니다. OLMo 2는 여기에 더해 임베딩 테이블도 면제하며, 본 장에서도 이 선택을 따릅니다. 즉, 감쇠는 **2차원 내부 투영 행렬**(`TinyLM`의 $90\%$)에만 적용하고 다음 두 매개변수 그룹은 면제합니다($\lambda = 0$).

<!--en:834db49d-->
1. **1차원 편향 및 LayerNorm/RMSNorm 이득(gain)·시프트 벡터**: 정규화 스케일은 $1$ 근처에서 출발해 특성 분산을 직접 제어하므로, 이를 0 쪽으로 감쇠시키면 각도 업데이트 속도를 조절하는 대신 층 활성화를 왜곡합니다.

<!--en:9fba5b40-->
2. **토큰 및 위치 임베딩 테이블(OLMo 2 면제 규칙)**: 토큰 임베딩 행은 해당 토큰이 미니배치에 등장할 때만 그레이디언트를 받는 반면 분리된 감쇠는 매 스텝 모든 행을 축소하므로, 임베딩을 감쇠시키면 희귀 토큰 표현이 붕괴하고 하위 LayerNorm 그레이디언트가 부풀어 오릅니다 :cite:`OLMo.2025`.

<!--en:ef05da27-->
### 옵티마이저 상태 메모리

<!--en:22924577-->
마지막으로 두 개의 매개변수별 버퍼 $(\mathbf{m}_t, \mathbf{v}_t)$ 를 유지하면 정적 매개변수 메모리 사용량이 두 배로 늘어납니다. 32비트 부동소수점(스칼라당 $4$ 바이트)에서 학습 가능한 매개변수 하나는 장치 메모리 **$16$ 바이트**를 요구합니다. 매개변수 $\mathbf{x}$ 에 $4$ 바이트, 그레이디언트 $\mathbf{g}$ 에 $4$ 바이트, 그리고 AdamW 상태 $(\mathbf{m}, \mathbf{v})$ 에 $8$ 바이트가 쓰입니다(:numref:`sec_memory_precision`). $10^9$-매개변수 모델에서는 활성화값을 하나도 저장하기 전에 옵티마이저 상태만으로도 $8\text{ GB}$ 를 차지합니다. 매개변수를 동결(옵티마이저에서 제외)하거나 $(\mathbf{m}, \mathbf{v})$ 를 양자화/인수분해하면 매개변수당 $8$ 바이트의 이 오버헤드를 직접 제거하거나 압축할 수 있습니다.

<!--en:d7363093-->
AdamW는 각 가중치 원소를 독립적으로 정규화하지만, 2차원 가중치 행렬은 활성화 벡터에 작용하는 선형 연산자입니다. :numref:`sec_muon` 에서는 2차원 가중치 행렬의 업데이트를 원소별이 아니라 연산자 전체로서 정규화하여 성능을 한층 더 높일 수 있는지 살펴봅니다.

<!--en:30ac03ff-->
## 요약

<!--en:45a7a112-->
**AdaGrad**는 누적 제곱 그레이디언트의 제곱근에 반비례해 각 좌표를 스케일링하고, **RMSProp**은 이 무한정 커지는 합을 지수 이동 평균 $\mathbf{v}_t$ 로 대체하며, **Adam**은 여기에 1차 모멘트 모멘텀 $\mathbf{m}_t$ 와 편향 보정 $1 - \beta_1^t$, $1 - \beta_2^t$ 를 추가합니다. $\hat{\mathbf{m}}_t$ 를 $\sqrt{\hat{\mathbf{v}}_t}$ 로 나누면 Adam은 그레이디언트의 대각 재스케일링에 불변이 되어 $\eta$ 를 매개변수 공간의 직접적인 좌표 스텝 길이로 바꾸고, 원시 그레이디언트가 $15\text{--}40\times$ 차이 나는 트랜스포머 매개변수 그룹들 전반의 업데이트 크기를 균등화합니다. **AdamW**는 적응적 선조건자로부터 가중치 감쇠 $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\hat{\mathbf{m}}_t/(\sqrt{\hat{\mathbf{v}}_t}+\epsilon)$ 를 분리하여 균일한 감쇠 시간 척도 $\tau = 1/(\eta\lambda)$, $\sqrt{\eta/(2\lambda)}$ 에 비례하는 평형 가중치 RMS, 그리고 $\sqrt{2\eta\lambda}$ 에 비례하는 일정한 상대 각도 스텝을 확립합니다. 표준 레시피는 1차원 편향과 정규화 매개변수(그리고 OLMo 2를 따라 임베딩 테이블)를 면제하고 2차원 가중치 행렬만 감쇠시키며, `float32`에서 $(\mathbf{m}_t, \mathbf{v}_t)$ 는 학습 가능한 매개변수당 $16$ 바이트 중 $8$ 바이트를 차지합니다.

<!--en:2294243a-->
## 연습 문제

<!--en:8a807910-->
1. [code] **좌표 회전 대 대각 스케일 불변성**.
    1. `d2l.f_valley`에서 `adam_2d`를 사용하여 Adam이 목적함수의 $c > 0$ 배 재스케일링($c \gg \epsilon$)과 $\lambda_2$ 를 $4$ 에서 $400$ 으로 바꾸는 변환에 대해 불변임을 확인하십시오.
    1. $f(\mathbf{x}) = 0.05(x_1 + x_2)^2 + (x_1 - x_2)^2$ 을 통해 계곡을 $45^\circ$ 회전시키십시오. 회전하지 않은 계곡과 회전한 계곡(및 $\lambda_2 = 400$ 인 경우)에서 $\eta = 0.4$ 로 `adagrad_2d`, `rmsprop_2d`, `adam_2d`를 $2{,}000$ 스텝 실행하고, 왜 고유기저를 좌표축에서 회전시키면 대각 선조건자들에서 불량 조건화가 다시 나타나는지 설명하십시오.
   :exlabel:`ex_adam-rotation`

<!--en:5dab189c-->
1. [code] **고정 학습률 극한 주기 궤도와 AMSGrad**. ●
    1. Adam 아래에서 $f(x) = \frac{\lambda}{2}x^2$ 위의 1차원 좌표가 $x_t = (-1)^t a$ 로 부호 교번 진동한다면 그 진폭이 $\lambda$ 와 무관하게 $a = \frac{1-\beta_1}{1+\beta_1}\frac{\eta}{2}$ 임을 보이십시오.
    1. `f_valley`에서 `adam_2d`를 $20{,}000$ 스텝 실행하고, 왜 $\hat{v}_t$ 가 초기 그레이디언트를 기억하는 동안에는 반복해가 원점의 $10^{-40}$ 이내까지 다가갔다가 $\hat{v}_t$ 가 모멘텀 안정성 임곗값 아래로 감쇠하면 바깥으로 튕겨 나가는지 설명하십시오. 또한 $\hat{v}_t$ 를 $\max_{s \le t} \hat{v}_s$(AMSGrad)로 대체하면 이 튕겨 나감이 방지됨을 검증하십시오.
   :exlabel:`ex_adam-constant-rate`

<!--en:661a48c7-->
1. [extended] **빈번한 토큰과 희귀 토큰 및 그룹별 학습률**.
    1. :citet:`Kunstner.Yadav.Milligan.ea.2024` 의 방법에 따라 `WikiText103`의 $256$ 개 바이트 값을 빈번한 토큰($\ge 0.1\%$)과 희귀 토큰($< 0.1\%$)으로 분할하고, 튜닝된 모멘텀 SGD, Adam, 모멘텀 부호 하강법($\eta\,\operatorname{sign}(\mathbf{m}_t)$) 아래에서 각 그룹의 검증 손실을 비교하십시오.
       :exlabel:`ex_adam-frequent-and-rare-tokens`
    1. 모멘텀 SGD 아래에서 `TinyLM`의 세 매개변수 그룹(임베딩, 2차원 행렬, 1차원 벡터)에 별도의 학습률을 부여하고, SGD–Adam 격차 중 얼마만큼이 그룹 단위 스케일링 대 좌표 단위 스케일링으로 해소되는지 측정하십시오.
       :exlabel:`ex_adam-per-group-learning-rates`

<!--en:0765ea34-->
1. [code] **적대적 주기 그레이디언트와 2차 모멘트 보완 기법**. $x \in [-1, 1]$ 위에서 $t \equiv 1 \pmod 3$ 일 때 $f_t(x) = 4x$ 이고 그 외에는 $f_t(x) = -x$ 인 3-주기 시퀀스 :cite:`Reddi.Kale.Kumar.2019` 에 대해 $\beta_1 = 0, \beta_2 = 1/17, \eta_t = 0.5/\sqrt{t}$ 인 Adam을 실행하고, 이를 AMSGrad 및 Yogi :cite:`Zaheer.Reddi.Sachan.ea.2018` 와 비교하십시오.
   :exlabel:`ex_adam-two-repairs-variance-estimate`

<!--en:dc804bc8-->
1. **AdamW의 두 극한과 회전 평형**.
   :exlabel:`ex_adamw-two-limits`
    1. $x_{t+1} = (1 - \eta\lambda)x_t - \eta n_t$ 에 대해 $n_t = -1$ 로 일정할 때의 결정론적 평형 $|x_\infty| = 1/\lambda$, $n_t$ 가 $\mathbb{E}[n_t]=0, \mathbb{E}[n_t^2]=1$ 인 i.i.d.일 때의 영평균 잡음 평형 $\mathbb{E}[x_\infty^2] \approx \eta/(2\lambda)$, 그리고 $n_t = \bar{n} + \xi_t$ 일 때의 혼합 평형 $\mathbb{E}[x_\infty^2] \approx \bar{n}^2/\lambda^2 + \eta/(2\lambda)$ 을 각각 유도하십시오.
    1. $\mathbb{R}^{1000}$ 에서 $\mathbf{u}_t \perp \mathbf{x}_t$ 인 $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\mathbf{u}_t$ 를 시뮬레이션하여 :cite:`Kosson.Messmer.Jaggi.2024` 평형 RMS가 $\sqrt{\eta/(2\lambda)}$ 와 일치하고 스텝당 회전각이 $\sqrt{2\eta\lambda}$ 와 일치함을 검증하십시오.

<!--en:6ca9574e-->
1. [code] **결합 $(\eta, \lambda)$ 탐색과 매개변수 그룹 면제**. ●
    1. `d2l.TimeMachine`의 겹치는 윈도 $8{,}000$ 개에서 $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ 및 $\lambda$ 격자에 걸쳐 `TinyLM`을 $800$ 스텝 학습시키며, $\lambda$ 로 매개변수화할 때와 스텝당 축소율 $s = \eta\lambda$ 로 매개변수화할 때를 비교하십시오.
       :exlabel:`ex_adamw-joint-search`
    1. $\lambda \in \{0.5, 1.0\}$ 에서 모든 매개변수를 감쇠시킬 때와 2차원 가중치 행렬만 감쇠시킬 때(:numref:`subsec_adamw-what-not-to-decay`)의 `WikiText103` 검증 혼란도를 비교하고, 임베딩 면제와 1차원 벡터 면제 중 어느 쪽이 성능 개선의 대부분을 설명하는지 확인하십시오.
       :exlabel:`ex_adamw-exemptions`

<!--en:0b71c54f-->
[토론](https://d2l.discourse.group/t/1078)

<!--en:d5ba59f0-->
[토론](https://d2l.discourse.group/t/1079)

<!--en:2ecbc1b4-->
적응적 학습률 기법: AdaGrad, RMSProp, Adam 및 AdamW<br>**좌표별 RMS 스케일링 · 편향 보정 · 스텝 길이 불변성 · 분리된 가중치 감쇠 · 시간 척도와 평형 노름**

<!--en:97a0d94f-->
::: {.slide title="트랜스포머에 좌표별 학습률이 필요한 이유"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:08656d77-->
- **층간 40× 그레이디언트 격차**: 트랜스포머에서는 토큰 임베딩, 어텐션 투영, MLP 층, LayerNorm 매개변수 사이의 원시 그레이디언트 크기가 $15\text{--}40\times$ 차이 나므로 어떤 스칼라 SGD 스텝 크기로도 임베딩 학습이 굶주립니다.

<!--en:93b5e1ac-->
- **적응적 RMS 선조건화**: 각 좌표 업데이트를 과거 RMS 그레이디언트 스케일로 나누면 $\eta$ 가 **매개변수 공간의 직접적인 좌표 스텝 길이**가 되며(SGD의 $0.5$ 대비 $\eta^\star \approx 3 \times 10^{-3}$), 이에 따라 **분리된 가중치 감쇠**(AdamW)가 필수적이 됩니다.

<!--en:3b357688-->
::: {.slide title="AdaGrad: 누적 제곱 그레이디언트 선조건화"}

<!--en:a292733c-->
[좌표별 스케일링]{.kicker}

<!--en:b6dc4e9f-->
**AdaGrad**(Duchi et al., 2011)는 $\mathbf{s}_0 = \mathbf{0}$ 에서 제곱 그레이디언트의 원소별 누적합 $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2$ 을 축적하고 각 좌표를 $\sqrt{\mathbf{s}_t + \epsilon}$ 에 반비례해 스케일링합니다.

<!--en:765af9e7-->
- **희귀 특성 vs. 빈번한 특성**: 드물게 업데이트되는 좌표(예: 희귀 토큰 임베딩)는 분모 $\sqrt{s_{t,i}}$ 가 작게 유지되어 해당 특성이 등장할 때마다 온전한 스텝을 밟습니다.

<!--en:78de294a-->
- **자동 축 정렬 선조건화**: $|g_i| = \lambda_i |x_i|$ 가 곡률에 비례하므로 $\sqrt{s_{t,i}}$ 로 나누면 계곡에서 $x_1$ 과 $x_2$ 사이의 $\kappa = 20$ 격차가 자동으로 상쇄됩니다.

<!--en:876d2768-->
::: {.slide title="RMSProp: 제곱 그레이디언트의 지수 이동 평균"}

<!--en:dd0f2e3d-->
[오래된 그레이디언트 망각하기]{.kicker}

<!--en:0e4e33d1-->
- **심층 신경망에서 AdaGrad가 정체되는 이유**: $\mathbf{s}_t = \sum_{s=1}^t \mathbf{g}_s^2$ 이 상한 없이 단조 증가($\mathbf{s}_t \propto t$)하므로 AdaGrad의 유효 스텝 크기가 $O(t^{-1/2})$ 로 감쇠하여 학습을 조기에 멈춥니다.

<!--en:147142ef-->
- **RMSProp**(Tieleman & Hinton, 2012)은 누적합을 기억 윈도 $\tau_2 = \frac{1}{1-\beta_2}$ 스텝에 걸친 지수 이동 평균(EMA)으로 대체합니다.
  $$\mathbf{v}_t = \beta_2\,\mathbf{v}_{t-1} + (1 - \beta_2)\,\mathbf{g}_t^2$$

<!--en:b6acf52a-->
- 오래된 그레이디언트를 잊어버림으로써($\beta_2 = 0.9 \implies 10$-스텝 윈도) RMSProp은 소실되지 않는 스텝 크기를 유지하며 계곡에서 $\eta = 0.4$ 로 빠르게 수렴합니다.

<!--en:06425692-->
::: {.slide title="보정되지 않은 RMS 정규화의 두 가지 결과"}

<!--en:e6a92478-->
[초기 점프와 후반부 진동]{.kicker}

<!--en:88ac056d-->
- **1. 콜드 스타트 스텝 증폭**: $\mathbf{v}_0 = \mathbf{0}$ 에서 출발하면 1스텝은 $\mathbf{v}_1 = (1-\beta_2)\mathbf{g}_1^2$ 이 되어 과도한 초기 점프 $|\Delta x_{1,i}| = \frac{\eta}{\sqrt{1-\beta_2}}$ 를 유발합니다($\beta_2=0.9$ 에서 $3.16\,\eta$, $\beta_2=0.999$ 에서 **$31.6\,\eta$**).

<!--en:cca5b714-->
- **2. 사라지지 않는 후반부 스텝**: $|g_t|$ 가 국소적으로 일정한 최소점 근처에서는 $\sqrt{v_t} \approx |g_t|$ 가 되어 업데이트가 고정 길이 $\eta$ 인 $-\eta\,\operatorname{sign}(g_t)$ 가 되며, $\eta_t \to 0$(§{sec_scheduler})으로 줄일 때까지 $\pm\eta/2$ 안에서 계속 뜁니다.

<!--en:24d3e5ec-->
::: {.slide title="Adam: 편향 보정을 결합한 1차 및 2차 모멘트"}

<!--en:f96f640d-->
[적응적 모멘트 추정]{.kicker}

<!--en:c1f6dae8-->
- **이중 이동 평균**($\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$):
  $$\mathbf{m}_t = \beta_1\mathbf{m}_{t-1} + (1-\beta_1)\mathbf{g}_t, \quad \mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$$

<!--en:4943e33f-->
- **편향 보정 업데이트**:
  $$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t}, \quad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$$

<!--en:229f5793-->
- $1 - \beta^t$ 로 나누면 모든 스텝 $t \ge 1$ 에서 기하 가중치의 합이 1로 정규화됩니다(기본값: $\beta_1 = 0.9, \beta_2 \in \{0.95, 0.999\}, \epsilon = 10^{-8}$).

<!--en:d42b4cf0-->
::: {.slide title="스케일 불변성: 직접적인 좌표 스텝 길이로서의 η"}

<!--en:ec0cc5fe-->
[Adam의 기하학]{.kicker}

<!--en:5d1ad436-->
- **정확한 1스텝 크기**: $t = 1$ 에서 $\hat{\mathbf{m}}_1 = \mathbf{g}_1$, $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$ 이므로 $\sqrt{\hat{v}_{1,i}} \gg \epsilon$ 일 때:
  $$\Delta x_{1,i} = -\eta\,\frac{g_{1,i}}{|g_{1,i}|} = -\eta\,\operatorname{sign}(g_{1,i})$$
  1스텝에서 모든 좌표가 정확히 **$\pm\eta$**만큼 이동합니다(계곡 위의 $45^\circ$ 대각선).

<!--en:e58d319f-->
- **대각 스케일 불변성**: 손실에 상수를 곱하거나 좌표 $i$ 를 $c > 0$ 배 재스케일링하면 $g_{t,i} \to c\,g_{t,i}$, $\hat{m}_{t,i} \to c\,\hat{m}_{t,i}$, $\sqrt{\hat{v}_{t,i}} \to c\sqrt{\hat{v}_{t,i}}$ 가 되어 비율에서 $c$ 가 상쇄됩니다.

<!--en:1dadfca4-->
- **스텝 길이 범위**: 지속적인 그레이디언트는 $\approx \eta$ 만큼, 영평균 잡음은 $\approx \eta\sqrt{\frac{1-\beta_1}{1+\beta_1}} \approx 0.23\,\eta$ 만큼 이동합니다.

<!--en:f8055ce6-->
::: {.slide title="처음부터 구현하는 Adam"}

<!--en:a4fbb6b9-->
[코드 구현]{.kicker}

<!--en:ff77a51e-->
학습 가능한 각 매개변수 텐서는 스텝 카운터 $t$ 와 자기 형상과 같은 두 버퍼 $(\mathbf{m}, \mathbf{v})$ 를 유지합니다.

<!--en:645d6589-->
::: {.slide title="40× 그레이디언트 격차 vs. 2× Adam 스텝 격차"}

<!--en:b4ea92bb-->
[TinyLM의 그레이디언트 스케일]{.kicker}

<!--en:d0ff0f1d-->
- `TinyLM`의 $8$ 개 기능별 매개변수 그룹 전체에 대해 $10$ 개 미니배치 평균 RMS 그레이디언트 크기를 측정하면 왜 스칼라 LR SGD가 고전하는지 드러납니다.
  - **스텝 0**: 원시 그레이디언트 RMS가 **$40\times$ 범위**(`token_emb`의 $2 \times 10^{-4}$ 부터 `biases`의 $7 \times 10^{-3}$ 까지)에 걸쳐 벌어집니다.
  - **스텝 500**: 그레이디언트 RMS가 여전히 **$15\times$ 범위**에 걸쳐 있습니다.

<!--en:7d8bb88a-->
- **Adam의 균등화 효과**: $\sqrt{\hat{\mathbf{v}}_t}$ 로 나누면 $8$ 개 그룹 전체의 실제 RMS 매개변수 업데이트 $\|\Delta\mathbf{x}\|_{\text{RMS}}/\eta$ 가 좁은 **$2\times$ 대역($0.12\text{--}0.28\,\eta$)** 안으로 압축됩니다.

<!--en:500c43fe-->
::: {.slide title="학습률 스윕: Adam vs. 모멘텀 SGD" layout="tall-output"}

<!--en:529d752a-->
[3-시드 격자 비교]{.kicker}

<!--en:2cf95604-->
- `TinyLM`에서 $3$ 개 시드($2{,}000$ 스텝)에 걸쳐 모멘텀 SGD($\beta = 0.9$)는 $\eta \in \{0.1, 0.3, 0.5, 1.0\}$, Adam은 $\eta \in \{3{\times}10^{-4}, 10^{-3}, 3{\times}10^{-3}, 10^{-2}, 3{\times}10^{-2}\}$ 로 스윕하면:
  - **100× 명목 스케일 이동**: SGD의 최적 학습률은 $\eta = 0.3$ 인 반면 Adam은 $\eta = 3 \times 10^{-3}$ 입니다($\approx 0.1 \times \frac{0.3}{\text{scale}}$).
  - **높은 LR에서의 완만한 성능 저하**: SGD는 최적점보다 $2\times$ 도 안 높은 $\eta = 0.5$ 에서 대부분 `inf`로 발산하지만, Adam은 스텝 길이가 $\eta$ 로 유계되어 최적점보다 $10\times$ 높은 $\eta = 3 \times 10^{-2}$ 에서도 유한한 손실을 유지합니다.

<!--en:4c7a976b-->
::: {.slide title="SGD 대비 절반의 스텝 만에 목표 손실에 도달하는 Adam"}

<!--en:511a36d4-->
[속도, 유효 범위 및 안정성]{.kicker}

<!--en:9a0443fd-->
- 각 옵티마이저의 최적 학습률에서 $3$ 개 실행을 비교하면 `TinyLM`에서 Adam의 세 가지 결정적 우위가 확인됩니다.
  1. **수렴 속도**: 모멘텀 SGD의 $1{,}125\text{--}1{,}550+$ 스텝 대비 **$650\text{--}775$ 스텝** 만에 $1.8$ nats에 도달합니다.
  2. **유효 LR 구간($+0.15$ nats 이내)**: SGD의 격자점 한두 개($0.1$--$0.3$) 대비 **$10\times$ 구간**($10^{-3}$ 부터 $10^{-2}$ 까지)에서 작동합니다.
  3. **급등 회복력**: 최악 단일 스텝 손실 상승 폭이 SGD에서는 최대 $1\text{--}1.7$ nats에 달하는 반면 Adam에서는 모든 실행에서 약 $0.2$ nats 수준에 머뭅니다.

<!--en:9003682e-->
::: {.slide title="부호 하강법, ε의 역할 및 작은 β₂의 병리 현상"}

<!--en:6b3e6a18-->
[작동 원리와 경계 사례]{.kicker}

<!--en:2bef4448-->
- **평활화된 부호 하강법으로서의 Adam**: $\beta_1 = \beta_2 = 0, \epsilon = 0$ 으로 두면 $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\operatorname{sign}(\mathbf{g}_t)$ 가 되며, 여기에 모멘텀을 더하면 트랜스포머에서 SGD 대비 Adam의 우위가 재현됩니다(Kunstner et al., 2023).

<!--en:2a04100f-->
- **최대 LR 상한으로서의 $\epsilon$**: $\frac{\eta}{\sqrt{\hat{v}_{t,i}} + \epsilon} \le \frac{\eta}{\epsilon}$ 이며, $\epsilon \gg \sqrt{\hat{v}_{t,i}}$ 일 때 Adam은 학습률 $(1-\beta_1)\eta/\epsilon$ 인 모멘텀 SGD로 환원됩니다.

<!--en:99be6189-->
- **$\beta_2$ 가 너무 작으면 안 되는 이유**(Reddi et al., 2018): 기억이 짧은 $\beta_2$ 는 드문 큰 그레이디언트에서만 $\sqrt{v_t}$ 를 키워 반대 방향의 작은 그레이디언트가 더 멀리 이동하게 만들며, $\beta_2 \in [0.95, 0.999]$ 를 유지하면 이를 방지할 수 있습니다.

<!--en:7907a72e-->
::: {.slide title="Adam에서 표준 ℓ₂ 정칙화가 망가지는 이유"}

<!--en:03107fc6-->
[결합 감쇠 vs. 분리 감쇠]{.kicker}

<!--en:c893ee44-->
- **Adam 내부에 결합된 $\ell_2$ 페널티**($\mathbf{g}_t \leftarrow \mathbf{g}_t + \lambda\mathbf{x}_t$): 감쇠 페널티가 각 좌표의 선조건자로 나누어집니다.
  $$\Delta x_{t,i}^{\text{decay}} = -\frac{\eta\,\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}\; x_{t,i}$$

<!--en:fa580a0d-->
- **병리 현상**: 손실 그레이디언트가 작은 가중치가 활성 가중치보다 최대 $10^3\times$ 더 가혹하게 감쇠되거나, 페널티가 자기 자신의 크기로 정규화되어 스텝당 $\eta$ 의 속도로 $x_{t,i} \to 0$ 으로 붕괴합니다.

<!--en:6271520a-->
::: {.slide title="AdamW: 선조건자로부터 가중치 감쇠 분리하기"}

<!--en:f660ab7a-->
[Loshchilov & Hutter (2019)]{.kicker}

<!--en:9cc0fb60-->
**AdamW**는 오직 데이터 손실 그레이디언트 $\mathbf{g}_t$ 로부터만 $\hat{\mathbf{m}}_t$ 와 $\hat{\mathbf{v}}_t$ 를 계산하고, 가중치에 균일한 곱셈 축소 $(1 - \eta\lambda)$ 를 직접 적용합니다.

<!--en:cc222010-->
::: {.slide title="가중치 행렬을 붕괴시키는 결합 ℓ₂ vs. 정상 학습하는 AdamW"}

<!--en:009ce442-->
[λ = 0.1에서의 1,000스텝 비교]{.kicker}

<!--en:7dc766a7-->
- 동일한 초기 가중치(초기 행렬 RMS $= 0.0447$)에서 $\eta = 3 \times 10^{-3}$, $\lambda = 0.1$ 로 `TinyLM`을 $1{,}000$ 스텝 학습하면:
  - **감쇠 없음**($\lambda = 0$): 최종 손실 **$\approx 1.74$ nats**, 행렬 RMS가 $0.108\text{--}0.110$ 으로 성장.
  - **분리된 `AdamW`**($\lambda = 0.1$): 최종 손실 **$1.72\text{--}1.74$ nats**, 행렬 RMS가 $0.097\text{--}0.100$ 으로 유계 유지.
  - **결합된 `Adam + ℓ2`**($\lambda = 0.1$): 행렬 RMS가 $16\times$ 축소된 **$0.0027\text{--}0.0028$**로 붕괴하여 내부 표현이 지워지고 **$3.15\text{--}3.16$ nats**(유니그램 바이트 엔트로피 $3.18$)에서 정체.

<!--en:0c147f33-->
::: {.slide title="AdamW 전개하기: 감쇠 시간 척도 τ = 1/(ηλ)"}

<!--en:fee52234-->
[업데이트의 EMA로서의 가중치]{.kicker}

<!--en:868cda0b-->
- **정규화된 업데이트 $\mathbf{u}_s = \frac{\hat{\mathbf{m}}_s}{\sqrt{\hat{\mathbf{v}}_s}+\epsilon}$ 의 전개식**(Wang & Aitchison, 2025):
  $$\mathbf{x}_t = (1 - \eta\lambda)^t\,\mathbf{x}_0 - \eta\sum_{s=0}^{t-1} (1 - \eta\lambda)^{t-1-s}\,\mathbf{u}_s$$

<!--en:6e56b88b-->
- **가중치 감쇠 시간 척도**: $\tau = \frac{1}{\eta\lambda}$ 스텝($\eta = 3 \times 10^{-3}, \lambda = 0.1$ 에서 $3{,}333$ 스텝).

<!--en:57162f92-->
- **하이퍼파라미터 분리**: $\eta$ 를 스윕할 때는 스텝당 축소율 $s = \eta\lambda = 1/\tau$ 를 고정하십시오($\lambda = s/\eta$).

<!--en:97489e78-->
::: {.slide title="평형 가중치 노름과 회전 평형"}

<!--en:0c89e46d-->
[정상 상태 가중치 동역학]{.kicker}

<!--en:05498d7d-->
- **확률적 노름 평형**($t \gtrsim 2\tau$): 감쇠 $(1-\eta\lambda)x_t$ 와 단위 RMS 스텝 $-\eta n_t$ 의 균형으로부터:
  $$\text{RMS}(\mathbf{x}_\infty) \approx \sqrt{\frac{\eta}{2\lambda}}$$

<!--en:6f0e8879-->
- **$\lambda = 0$ 이 각도 학습을 늦추는 이유**: 감쇠가 없으면 $\text{RMS}(\mathbf{x}_t) \propto \eta\sqrt{t}$ 가 무작위 보행으로 커져 스케일 불변 LayerNorm 서브층의 상대 각도 스텝이 $1/\sqrt{t}$ 로 줄어듭니다.

<!--en:1bac190d-->
- **회전 평형**(Kosson et al., 2024): AdamW에서는 $\frac{\eta}{\text{RMS}(\mathbf{x}_\infty)} \approx \sqrt{2\eta\lambda}$ 가 층 전반에서 일정하게 유지됩니다.

<!--en:b124f4ce-->
::: {.slide title="가중치 감쇠 면제 그룹과 옵티마이저 상태 메모리"}

<!--en:e0039170-->
[매개변수 그룹 및 16바이트 메모리 구조]{.kicker}

<!--en:a1eb5ac6-->
- **2차원 내부 투영 행렬만 감쇠(`TinyLM`의 $90\%$)**: 첫 번째 면제는 표준이며 두 번째는 OLMo 2를 따릅니다.
  - **1차원 편향 및 LayerNorm 스케일/시프트 면제**($\lambda = 0$): LayerNorm 이득은 $1.0$ 부근에서 특성 분산을 직접 제어하므로 감쇠시키면 활성화가 왜곡됩니다.
  - **토큰 및 위치 임베딩 면제**($\lambda = 0$): 희귀 토큰 행은 추출될 때만 그레이디언트를 받으므로 매 스텝 감쇠를 가하면 희귀 임베딩이 붕괴하고 하위 LayerNorm 그레이디언트가 부풀어 오릅니다(OLMo 2, 2025).

<!--en:9a600dad-->
- **`float32`에서 매개변수당 16바이트**: 가중치($4\text{ B}$) $+$ 그레이디언트($4\text{ B}$) $+$ AdamW 상태 $\mathbf{m}, \mathbf{v}$($8\text{ B}$) $= 16\text{ B}$($1\text{B}$ 모델에서 옵티마이저 상태만으로 $8\text{ GB}$ 소비).

<!--en:c011b1f1-->
::: {.slide title="개념 점검: 편향 보정, 시간 척도 및 VRAM"}

<!--en:929b7671-->
[개념 점검]{.kicker}

<!--en:4ef5ca81-->
세 가지 구체적인 계산 문제로 이해도를 점검해 보십시오.

<!--en:bf140907-->
1. **편향 보정 누락**: 편향 보정 *없이* $\beta_1 = 0.9, \beta_2 = 0.999, \eta = 10^{-3}$ 으로 Adam을 실행하면, 스텝 $t = 1$ 에서의 매개변수 업데이트 크기 $|\Delta x_{1,i}|$ 는 보정된 Adam 대비 몇 배입니까?

<!--en:090372a6-->
2. **시간 척도와 상대 스텝 불변성**: 어떤 실행이 $\eta = 3 \times 10^{-3}$, $\lambda = 0.5$ 로 AdamW를 사용합니다. 학습률을 $\eta = 1.5 \times 10^{-3}$ 으로 절반 줄이고 가중치 감쇠를 $\lambda = 1.0$ 으로 두 배 높이면 감쇠 시간 척도 $\tau$, 평형 가중치 RMS, 상대 각도 스텝 $\eta / \text{RMS}$ 는 각각 어떻게 변합니까?

<!--en:14df45e0-->
3. **VRAM 계산**: 마스터 가중치, 그레이디언트, $(\mathbf{m}, \mathbf{v})$ 를 모두 `float32`로 유지하며 $7$-십억(70억) 매개변수 트랜스포머를 AdamW로 학습합니다. 활성화값을 제외하고 이 정적 버퍼들이 차지하는 메모리는 몇 기가바이트입니까?

<!--en:557b98b6-->
**정답:**

<!--en:977d5435-->
1. 편향 보정이 없으면 $|\Delta x_{1,i}| = \eta\frac{1 - \beta_1}{\sqrt{1 - \beta_2}} = \eta\frac{0.1}{\sqrt{0.001}} \approx$ **$3.16\,\eta = 3.16 \times 10^{-3}$**이 됩니다(보정된 Adam의 정확한 스텝 길이 $\eta = 10^{-3}$ 보다 $3.16\times$ 큼).

<!--en:692bef24-->
2. $\eta\lambda = 1.5 \times 10^{-3}$ 이 불변이므로 **시간 척도 $\tau = \frac{1}{\eta\lambda} \approx 667$ 스텝**과 **상대 각도 스텝 $\sqrt{2\eta\lambda} \approx 0.055$**는 모두 **변하지 않으며**, 평형 노름 $\sqrt{\eta/(2\lambda)}$ 만 **절반으로 줄어듭니다**(스케일 불변 LayerNorm 서브층은 이를 무시함).

<!--en:a16c6e5f-->
3. $16\text{ bytes/parameter}$ 이므로 정적 메모리는 $7 \times 10^9 \times 16\text{ B} =$ **$112\text{ GB}$**이며, 그중 **$56\text{ GB}$**($50\%$)가 AdamW 상태 $(\mathbf{m}, \mathbf{v})$ 입니다.

<!--en:08a2fded-->
::: {.slide title="요약: 좌표별 적응적 기법과 AdamW"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:4d246ed8-->
| 옵티마이저 / 개념 | 수학적 업데이트 / 불변량 | 메모리 및 시간 척도 | 딥러닝에서의 역할 |

<!--en:4cda9446-->
| **AdaGrad** | $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2,\; \Delta\mathbf{x}_t = -\frac{\eta}{\sqrt{\mathbf{s}_t+\epsilon}}\odot\mathbf{g}_t$ | 버퍼 $1$ 개(매개변수당 $4\text{ B}$); 스텝이 $O(t^{-1/2})$ 로 감쇠 | 희소 볼록 특성; 심층 비볼록 신경망에서는 조기 정체 |

<!--en:94c79ca8-->
| **RMSProp** | $\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$ | 버퍼 $1$ 개; 스케일 윈도 $\tau_2 = \frac{1}{1-\beta_2}$ | 소실 없는 적응적 스텝; 모멘텀 및 편향 보정 부재 |

<!--en:4d3c4bd8-->
| **Adam** | $\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t},\; \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t},\; \Delta\mathbf{x}_t = -\eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$ | 버퍼 $2$ 개(매개변수당 $8\text{ B}$); $\tau_1 = 10, \tau_2 = 1{,}000$ | 대각 재스케일링 불변; 층간 $40\times$ 그레이디언트 편차 균등화 |

<!--en:38b6f7c4-->
| **AdamW** | $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$ | 감쇠 시간 척도 $\tau = \frac{1}{\eta\lambda}$ | $\sqrt{\hat{v}_t}$ 스케일링 우회; 2차원 가중치 행렬만 감쇠 |

<!--en:b1d54e68-->
| **평형 노름** | $\text{RMS}(\mathbf{x}_\infty) \approx \sqrt{\frac{\eta}{2\lambda}},\quad \frac{\eta}{\text{RMS}(\mathbf{x}_\infty)} \approx \sqrt{2\eta\lambda}$ | $\sim 2\tau = \frac{2}{\eta\lambda}$ 스텝 이후 안착 | $\sqrt{t}$ 가중치 성장과 $1/\sqrt{t}$ 유효 LR 감쇠 방지 |
