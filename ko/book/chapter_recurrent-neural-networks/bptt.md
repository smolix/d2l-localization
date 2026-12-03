<!--en:7c88427c-->
# 시간을 통한 역전파

<!--en:b330af27-->
:numref:`sec_rnn-scratch` 의 RNN 언어 모델 실험은 두 가지 눈에 띄는 경험적 사실을 남겼습니다. 그레이디언트 클리핑이 없으면 대부분의 훈련 실행이 불안정해졌고, 클리핑을 켜면 안정적으로 수렴했지만 학습된 신경망은 32-토큰 문맥 윈도 중 마지막 몇 개 토큰만 활용했습니다. 이 두 현상은 완전히 동일한 수학적 뿌리를 공유합니다. 순환 신경망은 매 시간 스텝마다 동일한 가중치 행렬을 적용하므로 시퀀스를 거슬러 역전파되는 모든 그레이디언트에는 스텝마다 상태 야코비 행렬이 곱해집니다. 여러 스텝을 거치면 이 인수들이 마치 복리 이자처럼 누적되어 그레이디언트가 기하급수적으로 커지거나 작아집니다.

<!--en:fd67a699-->
단순한 스칼라 점화식 $h_t = w_\textrm{h} h_{t-1} + x_t$ 만 보아도 그 이유가 분명해집니다. 식을 펼치면 $h_t = \sum_{s \leq t} w_\textrm{h}^{t-s} x_s$ 가 되므로 $\partial h_t / \partial h_{t-k} = w_\textrm{h}^k$ 입니다. 마흔 스텝을 거치는 동안 $w_\textrm{h} = 0.9$ 는 그레이디언트를 $0.9^{40} \approx 0.015$ 로 축소시키는 반면 $w_\textrm{h} = 1.1$ 은 $1.1^{40} \approx 45$ 로 부풀립니다. 그레이디언트 폭주는 최적화를 즉각 불안정하게 만들어 업데이트 클리핑을 강제하고, 그레이디언트 소실은 더 조용하지만 교묘하게 먼 토큰에서 오는 오차 신호를 감쇠시켜 모델이 장거리 의존성을 학습하지 못하게 만듭니다.

<!--en:0e1ad48c-->
RNN에서 그레이디언트를 계산하는 데 새로운 미분 알고리즘이 필요한 것은 아닙니다. 점화식을 시간 축으로 펼쳐 가중치를 공유하는 심층 피드포워드 신경망으로 만든 뒤 표준 역전파(:numref:`sec_backprop`)를 그대로 적용하면 되는데, 이 절차를 *시간을 통한 역전파*(backpropagation through time, BPTT)라 부릅니다 :cite:`Werbos.1990`. 아래에서는 행렬 형태로 역방향 점화식을 직접 유도하고, :numref:`sec_rnn-scratch` 에서 훈련한 RNN 내부에서 그레이디언트가 실제로 얼마나 멀리 전달되는지 측정한 뒤 절단된 시간을 통한 역전파를 살펴봅니다.

<!--en:599549e0-->
## 그레이디언트 소실과 폭주

<!--en:aad65e67-->
공유 순환 매개변수와 평균 시퀀스 손실 $L = \frac{1}{T}\sum_{t=1}^T l(\mathbf{y}_t, \mathbf{o}_t)$ 를 가진, $T$ 스텝에 걸쳐 펼쳐진 RNN을 생각해 봅시다. 역전파는 가중치 행렬이 등장하는 모든 시간 스텝의 국소 그레이디언트 기여분을 합산하는 방식으로 가중치 공유를 처리합니다. 역전파의 구조를 투명하게 들여다보기 위해 :numref:`sec_rnn` 의 RNN을 가져오되 편향과 $\tanh$ 비선형성을 잠시 생략합시다(직후에 $\tanh$ 를 복원합니다). 스텝 입력이 $\mathbf{X}_t \in \mathbb{R}^{b\times d}$ 인 $b$ 개 시퀀스 미니배치에 대해 선형 RNN은 다음을 계산합니다:

<!--en:c8d44cc2-->
여기서 $\mathbf{W}_\textrm{xh}\in\mathbb{R}^{d\times h}$, $\mathbf{W}_\textrm{hh}\in\mathbb{R}^{h\times h}$, $\mathbf{W}_\textrm{hq}\in\mathbb{R}^{h\times q}$ 입니다. :numref:`fig_rnn_bptt` 에서는 세 시간 스텝에 걸쳐 펼친 이 신경망을 도식화하며 순전파는 회색으로, 역전파는 빨간색으로 나타냅니다.

<!--en:cc9edc8c-->
![세 시간 스텝에 걸쳐 펼친 선형 RNN의 순전파(회색)와 역전파(빨간색). 마지막 상태를 제외한 각 은닉 상태에 도달하는 그레이디언트는 두 빨간 화살표의 합입니다. 하나는 $\mathbf{W}_\textrm{hq}^\top$ 를 거쳐 자신의 출력에서 오고, 다른 하나는 $\mathbf{W}_\textrm{hh}^\top$ 를 거쳐 다음 상태에서 옵니다.](../img/mdl-rnn-bptt.svg)

<!--en:483c38e1-->
전체 손실을 $\mathbf{H}_t$ 에 대해 미분한 그레이디언트를 $\mathbf{G}_t = \partial L/\partial \mathbf{H}_t$ 라 표기합시다. $\mathbf{H}_t$ 는 직후 출력 $\mathbf{O}_t$ 와 다음 은닉 상태 $\mathbf{H}_{t+1}$ 양쪽으로 전달되며 우측 행렬 곱을 통과하는 역전파는 전치 가중치 행렬을 곱하므로(:numref:`sec_backprop`), $\mathbf{G}_t$ 는 다음 역방향 점화식을 따릅니다:

<!--en:73cf4fb4-->
이는 :numref:`fig_rnn_bptt` 의 각 은닉 상태로 들어오는 두 개의 빨간 화살표에 대응합니다. :eqref:`eq_bptt_partial_L_ht_recur` 의 점화식을 $\mathbf{G}_T$ 부터 $\mathbf{G}_t$ 까지 역방향으로 펼치면 다음을 얻습니다:

<!--en:8dd8a3d1-->
따라서 미래 스텝 $j$ 의 손실은 $\mathbf{W}_\textrm{hh}^\top$ 의 $k^\textrm{th}$ 거듭제곱을 통해 $k = j - t$ 스텝 이전의 상태와 소통합니다(일반적인 비선형 전이 $\mathbf{H}_t = g(\mathbf{H}_{t-1}, \mathbf{X}_t, \mathbf{W}_\textrm{hh})$ 에서는 이 행렬 거듭제곱이 $j - t$ 개 중간 상태 야코비 행렬들의 곱 $\prod_{i=t+1}^j \partial \mathbf{H}_i / \partial \mathbf{H}_{i-1}$ 로 대체됩니다). 단 한 번의 역방향 스윕으로 $\mathbf{G}_1, \ldots, \mathbf{G}_T$ 를 모두 구하고 나면 매개변수 그레이디언트는 스텝마다 외적 하나씩을 더하기만 하면 됩니다:

<!--en:d041f7cf-->
:numref:`subsec_lin-alg-eigenvalues` 및 :numref:`sec_numerical_stability` 에서 살펴보았듯이 행렬을 $k^\textrm{th}$ 거듭제곱하면 각 고유벡터가 $\lambda^k$ 배로 스케일링됩니다. $\mathbf{W}_\textrm{hh}$ 의 *스펙트럼 반경*(spectral radius, 가장 큰 $|\lambda|$)을 $\rho$ 라 하면 $(\mathbf{W}_\textrm{hh}^\top)^k$ 의 노름은 점근적으로 $\rho^k$ 에 비례합니다. 즉 $\rho < 1$ 이면 먼 스텝에서 오는 기여분이 지수적으로 소실되고, $\rho > 1$ 이면 지수적으로 폭주합니다. 여기에 $\tanh$ 활성화 함수를 다시 도입하면 매 스텝 역방향 그레이디언트에 $\mathbf{W}_\textrm{hh}^\top$ 를 곱하기 전에 국소 도함수 $1 - \mathbf{H}_t^2 \in (0, 1]$ 가 원소별로 곱해집니다. $1 - h^2 \leq 1$ 이므로 $\tanh$ 는 결코 그레이디언트를 증폭시키지 않으며 은닉 유닛이 $\pm 1$ 근처에서 포화될 때마다 소실 쪽으로 강하게 끌어당기는 한편, $\mathbf{W}_\textrm{hh}$ 가 크고 활성화값이 0 근처에 머물 때는 여전히 폭주를 허용합니다.

<!--en:7c396b80-->
:numref:`sec_rnn-scratch` 에서 훈련한 언어 모델 내부에서 실제로 어떤 일이 벌어지는지 측정해 봅시다. 먼저 32-토큰 윈도로 `TimeMachine` 데이터셋을 불러옵니다.

<!--en:5361699a-->
다음으로 임베딩 차원 $d = 512$, 은닉 크기 $h = 128$, 드롭아웃을 갖춘 처음부터 구현한 순환 언어 모델 `RNNLMScratch`를 생성합니다.

<!--en:d30b4af5-->
학습률 `lr=4`와 `gradient_clip_val=1`의 전역 그레이디언트 클리핑으로 `model`을 10에포크 동안 훈련합니다.

<!--en:a1dd3f4d-->
더 긴 범위에 걸친 그레이디언트 흐름을 조사하기 위해 길이 $L = 64$(훈련 윈도의 두 배)인 무작위 검증 세그먼트 256개(`seqs`)와 그 직후 토큰들(`targets`)을 샘플링합니다.

<!--en:5ad30106-->
이제 `seqs`에 대해 `model.rnn`의 순전파를 실행하여 64개의 스텝별 은닉 상태를 `H`에 수집하고 마지막 스텝의 `logits`와 가중치 행렬 `W_hh`, `W_hq`를 가져옵니다.

<!--en:a90e6313-->
마지막 스텝 손실 그레이디언트 $\partial L_L / \partial \mathbf{O}_L = \textrm{softmax}(\mathbf{O}_L) - \mathbf{Y}_L$ 에서 출발하여 $\mathbf{G}_{t-1} = (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_\textrm{hh}^\top$ 를 따라 시간을 거슬러 내려가며 지연 스텝 $k$ 에 따른 상대 그레이디언트 노름 $\|\mathbf{G}_{L-k}\| / \|\mathbf{G}_L\|$ 의 기하 평균을 그립니다.

<!--en:ba77ea2b-->
훈련된 $\mathbf{W}_\textrm{hh}$ 는 순수 선형 점화식이었다면 폭주했을 $1.8$ 근처의 스펙트럼 반경을 가짐에도 실제 그레이디언트는 빠르게 소실됩니다. 약 여덟 스텝 안에 초기 노름의 1% 아래로 떨어지고 32개 토큰을 거치면 수십억분의 일 수준으로 오그라듭니다. 역방향 스텝마다 그레이디언트 노름의 절반 남짓만 유지되는데(지연 8에서 출력된 값으로부터 $0.008^{1/8} \approx 0.55$), 이는 스펙트럼 반경에 평균 $\tanh$ 도함수를 곱한 어림값 $1.8 \times 0.27 \approx 0.5$ 와 잘 들어맞습니다. 이러한 감쇠는 위치별 검증 손실이 문맥 두세 토큰 이후 평평해졌던 :numref:`sec_rnn-scratch` 의 결과와 부합하지만, 그레이디언트 소실이 그 원인임을 증명하지는 않습니다. 지연 2와 4에서도 그레이디언트는 여전히 원래 크기의 약 3분의 1과 10분의 1을 유지하는데 이는 SGD가 일상적으로 학습해 내는 수준의 감쇠이며, :numref:`sec_rnn-scratch` 의 Kneser–Ney 빈도 모델 역시 그레이디언트를 전혀 쓰지 않고도 똑같은 문맥 길이에서 포화되기 때문입니다. 다만 이 감쇠가 확실히 배제하는 것은 데이터에 어떤 신호가 담겨 있든 훨씬 더 먼 과거의 토큰으로부터 학습할 가능성입니다.

<!--en:60d339e6-->
### 그레이디언트 폭주와 소실에 대한 해법

<!--en:0742aa08-->
그레이디언트 폭주와 소실은 근본적으로 서로 다른 해법을 요구합니다. 폭주하는 그레이디언트는 단 한 번의 과도한 업데이트로 매개변수를 망가뜨릴 위협이 되므로 전역 그레이디언트 클리핑(:numref:`sec_rnn`)이 간단한 안전장치를 제공하지만, 그레이디언트 합 :eqref:`eq_bptt_partial_L_ht` 전체에 스칼라 하나를 곱하는 연산은 최근 지연 대비 먼 지연의 *상대적* 비중을 결코 바꾸지 못합니다. 따라서 그레이디언트 소실을 극복하려면 기억 방향을 따라 상태 야코비 행렬이 1 근처에 머물도록 점화식 자체를 바꾸어야 합니다. 학습된 게이트로 제어되는 덧셈 기억 경로를 만드는 *게이트형*(gated) 순환 셀(LSTM, GRU 등)을 도입하거나, 상태 비선형성을 제거하고 고윳값을 단위원 근처에 묶어 두는 *구조화된 선형 순환*(structured linear recurrences) 및 상태 공간 모델을 사용하는 두 계열이 있으며, 둘 다 :numref:`chap_modern_rnn` 에서 본격적으로 전개합니다.

<!--en:412f1bb0-->
## 절단된 시간을 통한 역전파

<!--en:7d0508f3-->
$T$ 개 토큰으로 이루어진 말뭉치 전체에 걸쳐 :eqref:`eq_bptt_partial_L_ht_recur` 의 점화식을 평가하려면 $T$ 개의 순전파 은닉 상태를 모두 메모리에 보관하고 단 한 번의 매개변수 업데이트를 위해 $T$ 스텝 전체를 순회해야 합니다. *절단된 시간을 통한 역전파*(truncated backpropagation through time)는 긴 스트림을 길이 $T_0$ 의 고정 길이 세그먼트로 자르고 각 세그먼트 경계에서 역전파를 중단함으로써 업데이트당 메모리와 연산량을 모두 제한합니다(:numref:`fig_truncated_bptt`).

<!--en:172987d3-->
![토큰 시퀀스 위에서의 완전 및 절단된 시간을 통한 역전파. 둘 다 동일한 순전파(회색)를 실행합니다. 완전 역전파는 전체 시퀀스를 따라 그레이디언트(빨간색)를 끝까지 되돌려 보냅니다. 절단 방식은 시퀀스를 토큰 네 개짜리 세그먼트로 자르고 각 경계에서 상태를 분리합니다. 즉 상태 값은 다음 세그먼트로 넘어가지만 그레이디언트는 경계를 거슬러 흐르지 않습니다.](../img/mdl-rnn-truncated-bptt.svg)

<!--en:e641541f-->
각 윈도가 $\mathbf{H}_0 = \mathbf{0}$ 으로 재설정하든(:numref:`sec_rnn-scratch` 처럼), 아니면 이전 세그먼트의 최종 상태를 계산 그래프에서 *분리*(detaching)하여 앞으로 전달하든(:numref:`fig_truncated_bptt` 처럼), 어떠한 그레이디언트도 세그먼트 경계를 가로지르지 못하므로 최대 $T_0$ 스텝이라는 엄격한 학습 범위 한계가 부과됩니다 :cite:`Jaeger.2002`. 다만 바닐라 RNN에서는 그레이디언트 소실이 32-토큰 윈도 훨씬 안쪽인 약 여덟 스텝 만에 이미 역방향 신호를 차단해 버리므로, 윈도 길이만 늘려서는 모델의 유효 기억 범위를 확장할 수 없습니다.

<!--en:30ac03ff-->
## 요약

<!--en:2a0b99a0-->
시간을 통한 역전파는 펼쳐진 RNN에 표준 역전파를 적용하여 :eqref:`eq_bptt_partial_L_ht_recur` 에 따라 손실 민감도를 역방향으로 전파하고 시간 스텝에 걸쳐 매개변수 그레이디언트를 합산합니다(:eqref:`eq_bptt_param_grads`). $k$ 스텝을 거슬러 가는 그레이디언트는 $k$ 개의 상태 야코비 행렬을 곱하며 선형 RNN에서는 이것이 $(\mathbf{W}_\textrm{hh}^\top)^k \sim \rho^k$ 으로 환원되므로, $\rho > 1$ 이면 그레이디언트가 폭주하고 $\rho < 1$ 이면 소실됩니다. 여기에 $\tanh$ 를 포함하면 매 스텝 $1 - \mathbf{H}_t^2 \in (0, 1]$ 이 곱해져, 훈련된 RNN에서는 $\rho \approx 1.8$ 임에도 약 여덟 스텝 안에 그레이디언트가 1% 아래로 떨어집니다. 그레이디언트 클리핑은 폭주 스텝을 억제하고 절단된 BPTT는 업데이트당 메모리와 연산량을 제한하며, 긴 범위에 걸쳐 그레이디언트를 보존하려면 아키텍처 혁신(:numref:`chap_modern_rnn`)이 필요합니다.

<!--en:2294243a-->
## 연습 문제

<!--en:2e4e3622-->
1. **손으로 유도하는 역전파**. `RNNScratch`(:numref:`sec_rnn-scratch`)의 한 스텝은 다음을 계산합니다:
   $$\mathbf{H}_t = \tanh(\mathbf{X}_t \mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}} + \mathbf{b}_\textrm{h}).$$
   이후 스텝들과 스텝 $t$ 의 출력으로부터 도착한 그레이디언트를 $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t$ 라 합시다.
    1. 이 스텝이 $\partial L / \partial \mathbf{W}_{\textrm{xh}}$, $\partial L / \partial \mathbf{W}_{\textrm{hh}}$, $\partial L / \partial \mathbf{b}_\textrm{h}$, $\partial L / \partial \mathbf{H}_{t-1}$ 에 기여하는 항들을 $\mathbf{G}_t$, $\mathbf{X}_t$, $\mathbf{H}_t$, $\mathbf{H}_{t-1}$, $\mathbf{W}_{\textrm{hh}}$ 의 함수로 유도하십시오.
    1. $\partial L / \partial \mathbf{H}_{t-1}$ 에 대한 기여분에 스텝 $t-1$ 의 출력 기여분을 더하면 $\mathbf{G}_{t-1}$ 에 대한 점화식을 얻습니다. $\tanh$ 와 편향을 제거했을 때 이 식이 :eqref:`eq_bptt_partial_L_ht_recur` 의 형태로 환원됨을 보이고, $\tanh$ 가 매 스텝 추가하는 인수를 답하십시오. 또한 윈도의 $T$ 스텝에 걸쳐 매개변수 그레이디언트가 어떻게 누적되는지 설명하고 :eqref:`eq_bptt_param_grads` 의 결과와 비교하십시오.

    *CMU 11-785 [Homework 3 Part 1](https://deeplearning.cs.cmu.edu/F22/document/homework/HW3/HW3P1_F22.pdf)에서 발췌·수정.*
   :exlabel:`ex_bptt-backward-pass-hand`

<!--en:d6b83c5d-->
1. **거듭제곱 반복과 정렬**. $\mathbf{M} \in \mathbb{R}^{h \times h}$ 를 $|\lambda_i| \geq |\lambda_{i+1}|$ 순으로 정렬된 고윳값 $\lambda_i$ 와 고유벡터 $\mathbf{v}_i$ ($i = 1, \ldots, h$)를 갖는 대칭 행렬이라 합시다.
    1. $\mathbf{M}^k$ 이 동일한 고유벡터들과 고윳값 $\lambda_i^k$ 을 가짐을 보이십시오.
    1. 원소들이 서로 독립인 표준 정규 분포를 따르는 무작위 벡터 $\mathbf{x} \in \mathbb{R}^h$ 에 대해, $k$ 가 커질수록 $\mathbf{M}^k \mathbf{x}$ 가 $\mathbf{v}_1$ 과 나란하게 정렬됨을 보이십시오. 이를 위해 고윳값들에 요구되는 조건과 정렬이 성립하는 정확한 의미를 기술하십시오.
    1. 이 사실은 노름의 변화 외에 RNN 그레이디언트 :eqref:`eq_bptt_partial_L_ht` 에 대해 무엇을 시사합니까?

<!--en:1eb79e18-->
1. [code] **코드로 구현하는 역전파**. ● :numref:`sec_rnn-scratch` 에서처럼 `d2l.TimeMachine`에서 `d2l.RNNLMScratch`를 훈련하십시오. :exref:`ex_bptt-backward-pass-hand` 의 단일 스텝 그레이디언트와 점화식을 사용하여 로짓에 대한 손실 그레이디언트(:numref:`subsec_softmax_and_derivatives`)에서 출발해 순수 텐서 연산만으로 전체 윈도에 걸친 `RNNScratch` 셀의 역전파를 직접 구현하십시오. 훈련 미니배치 하나에서 이를 실행하고 직접 구한 `W_xh`, `W_hh`, `b_h`의 그레이디언트를 자동 미분이 계산한 값과 비교하십시오.

    *CMU 11-785 [Homework 3 Part 1](https://deeplearning.cs.cmu.edu/F22/document/homework/HW3/HW3P1_F22.pdf)에서 발췌·수정.*

<!--en:657be6de-->
1. [code] **비선형 야코비 행렬**. ● 무작위 대칭 $100 \times 100$ 행렬을 생성하여 스펙트럼 반경 $\rho \in \{0.9, 1.0, 1.1\}$ 로 재스케일링하고 로그 축 위에 $k$ 대비 $k^\textrm{th}$ 거듭제곱의 노름 $\|\mathbf{J}^k\|$ 을 그리십시오(고윳값이 예측하듯 세 개의 직선이 나타납니다). 이제 대칭 선형 사례를 벗어납시다.
    1. 대칭 행렬을 각 반경으로 재스케일링한 일반 비대칭 $\mathbf{W}_\textrm{hh}$ 로 바꾸고 $k$ 대비 $\|\mathbf{J}^k\|$ 을 그리십시오. $\rho = 0.9$ 에서 $\|\mathbf{J}^k\|$ 의 최댓값과 그 최댓값이 발생하는 지연 스텝을 보고하십시오. 왜 비율 $\|\mathbf{J}^k\| / \rho^k$ 이 1을 넘을 수 있으며 왜 $k$ 가 커져도 유계로 유지되는지 설명하십시오(무작위 행렬은 확률 1로 대각화 가능합니다).
    1. 대칭 $\mathbf{W}_\textrm{hh}$ 로 돌아가 원소들이 $\mathcal{N}(0, s^2)$ 에서 독립 추출된 입력 $\mathbf{X}_t$ 와 단일 시퀀스($\mathbf{H}_t \in \mathbb{R}^{1 \times h}$)에 대해 $\tanh$ RNN
       $$\mathbf{H}_t = \tanh(\mathbf{H}_{t-1}\mathbf{W}_\textrm{hh} + \mathbf{X}_t), \qquad \mathbf{H}_0 = \mathbf{0},$$
       을 실행하십시오. $s = 0.1$ 및 $s = 1$ 에 대해 궤적을 따라 야코비 행렬 $\partial \mathbf{H}_j / \partial \mathbf{H}_{j-1}$ 들의 곱의 노름을 그리십시오. 비선형성과 입력 스케일이 노름의 성장을 어떻게 바꾸며 그 이유는 무엇입니까?
    1. 왜 $\mathbf{W}_\textrm{hh}$ 의 최대 특잇값이 1보다 작은 것은 곱이 수축하기 위한 충분조건인 반면, 최대 특잇값이 1보다 큰 것은 곱이 커지기 위한 필요조건일 뿐 충분조건은 아닌지 설명하십시오 :cite:`bengio1994learning,Pascanu.Mikolov.Bengio.2013`. 이 논증을 $\rho = 0.9$ 및 $\rho = 1.1$ 에서의 $\tanh$ 곡선과 연결하십시오.

<!--en:28c06f49-->
1. [code] **윈도 길이와 기억 범위**. ● :numref:`subsec_bptt_analysis` 의 모델에서 마지막 손실의 그레이디언트는 훈련 윈도 32개 토큰의 훨씬 안쪽인 약 여덟 스텝 만에 원래 크기의 1% 아래로 떨어집니다.
    1. 코드를 실행하기 전에 먼저 답해 보십시오. `num_steps=128`로 모델을 다시 훈련하면 이 범위가 이동할 것이라 예상합니까? :eqref:`eq_bptt_partial_L_ht` 의 상태 야코비 곱으로부터 논증하십시오.
    1. `num_steps`를 128로 설정해 다시 훈련하고 256개 검증 토큰 구간에서 지연에 따른 그레이디언트를 측정하여 예측과 비교하십시오.
    1. 다시 훈련한 모델에 대해 :numref:`sec_rnn-scratch` 의 위치별 손실 측정을 반복하십시오. 이제 문맥의 세 번째 토큰 너머에서도 손실이 계속 개선됩니까?

<!--en:a44b5276-->
[토론](https://d2l.discourse.group/t/334)

<!--en:e035fd62-->
시간을 통한 역전파<br>**펼쳐진 계산 그래프 · 야코비 곱 · 행렬 거듭제곱과 스펙트럼 반경 · 그레이디언트 소실 대 폭주 · 절단된 BPTT**

<!--en:15559302-->
::: {.slide title="하나의 수학적 뿌리를 가진 두 가지 경험적 수수께끼"}

<!--en:cb967ea7-->
[동기 및 스칼라 직관]{.kicker}

<!--en:4523d2e4-->
- **시간을 거치는 복리 곱셈**: 1차원 선형 점화식 $h_t = w_{\textrm{h}} h_{t-1} + x_t$ 에서 지연 $k$ 에 걸친 민감도는 $w_{\textrm{h}}^k$ 으로 기하급수적으로 스케일링됩니다.

<!--en:9e2d85dd-->
- **40스텝의 칼날 위 경계**: $w_{\textrm{h}} = 0.9$ 이면 40스텝을 거슬러 가는 그레이디언트가 $0.9^{40} \approx 0.015$ 로 축소되고(**소실**), $w_{\textrm{h}} = 1.1$ 이면 $1.1^{40} \approx 45.3$ 으로 팽창합니다(**폭주**).

<!--en:3e74c16d-->
- **시간을 통한 역전파(BPTT)**: 점화식을 $T$ 스텝에 걸쳐 펼치고 역방향 자동 미분을 적용하면 두 현상이 행렬 형태로 한눈에 설명됩니다.

<!--en:4ea3f0f1-->
::: {.slide title="점화식을 가중치 공유 그래프로 펼치기"}

<!--en:51621992-->
[계산 그래프 구조]{.kicker}

<!--en:8c779f72-->
- **깊이에 걸친 가중치 공유**: $T$ 스텝으로 펼치면 모든 스텝 $t \in \{1, \ldots, T\}$ 에서 $w_{\textrm{h}}$ 를 공유하는 깊이 $T$ 신경망이 됩니다.

<!--en:2ef4b4e3-->
- **가중치 공유 아래의 전미분**: 다변수 연쇄 법칙에 따라 $w_{\textrm{h}}$ 는 전체 $T$ 스텝에 걸친 국소 그레이디언트 경로들의 **합**을 누적합니다.

<!--en:cf96696c-->
- **재귀적 민감도**: $w_{\textrm{h}}$ 를 바꾸면 스텝 $t$ 에서 직접적으로, 그리고 $h_{t-1}$ 을 통해 간접적으로 $h_t = g(h_{t-1}, x_t, w_{\textrm{h}})$ 가 변합니다.

<!--en:a2ad175a-->
::: {.slide title="시간에 걸친 연쇄 법칙: 순방향 민감도 점화식"}

<!--en:fb14519d-->
[야코비 행렬 곱 전개]{.kicker}

<!--en:786394d0-->
- **1차 민감도 점화식**: 연쇄 법칙을 적용하면 즉각 효과 $u_t = \partial g_t / \partial w_{\textrm{h}}$ 와 스텝 야코비 행렬 $c_t = \partial g_t / \partial h_{t-1}$ 에 대해 $\frac{\partial h_t}{\partial w_{\textrm{h}}} = u_t + c_t \frac{\partial h_{t-1}}{\partial w_{\textrm{h}}}$ 를 얻습니다.

<!--en:a795fbbb-->
- **역방향 BPTT가 유리한 이유**: 모든 쌍 $(i, t)$ 마다 $\prod_{j=i+1}^t c_j$ 를 따로 계산하면 $O(T^2)$ 회의 야코비 행렬 곱이 들지만, 역방향 자동 미분은 단일 $O(T)$ 역방향 스윕으로 합을 인수분해합니다.

<!--en:feea68f2-->
::: {.slide title="펼쳐진 선형 RNN의 순전파 및 역전파 흐름"}

<!--en:59e69589-->
[행렬 BPTT 설정]{.kicker}

<!--en:1732734a-->
역방향 스윕의 정확한 행렬 구조를 보기 위해 입력 $\mathbf{X}_t \in \mathbb{R}^{b \times d}$, 상태 $\mathbf{H}_t \in \mathbb{R}^{b \times h}$, 출력 $\mathbf{O}_t \in \mathbb{R}^{b \times q}$ 인 미니배치 선형 RNN($\phi = \textrm{id}$, 편향 0)을 살펴봅시다.

<!--en:cad8d85e-->
- **순전파 방정식(회색 화살표)**:
  $$\mathbf{H}_t = \mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}}$$
  $$\mathbf{O}_t = \mathbf{H}_t\mathbf{W}_{\textrm{hq}}$$

<!--en:c94ed2a5-->
- **은닉 상태당 두 개의 후속 노드**: 펼쳐진 그래프에서 각 상태 $\mathbf{H}_t$($t < T$)는 직후 출력 $\mathbf{O}_t$($\mathbf{W}_{\textrm{hq}}$ 경유)와 다음 상태 $\mathbf{H}_{t+1}$($\mathbf{W}_{\textrm{hh}}$ 경유) 두 곳으로 전달됩니다.

<!--en:27d22530-->
- **역전파 흐름(빨간 화살표)**: 역방향 미분에 의해 수반 변수(adjoint) $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t$ 는 노드 $\mathbf{H}_t$ 로 들어오는 두 빨간 화살표의 합입니다.

<!--en:1765444d-->
::: {.slide title="은닉 상태 그레이디언트의 역방향 점화식"}

<!--en:a925d76d-->
[역방향 동적 계획법]{.kicker}

<!--en:d60d608c-->
- **$\mathbf{H}_t$ 로 들어오는 두 경로**: $\mathbf{H}_t$ 가 $\mathbf{O}_t$ 와 $\mathbf{H}_{t+1}$ 양쪽에 공급되므로 수반 행렬 $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t \in \mathbb{R}^{b \times h}$ 는 국소 출력 민감도와 역전파된 미래 수반 행렬을 더합니다($\mathbf{G}_{T+1} = \mathbf{0}$).

<!--en:bb10d0ce-->
- **단일 $O(T)$ 역방향 스윕**: $t = T$ 부터 $1$ 까지 내려가는 각 스텝에는 $\mathbf{W}_{\textrm{hh}}^\top$ 와의 $(b \times h) \times (h \times h)$ GEMM 단 한 번만 필요합니다.

<!--en:3cc52e3f-->
::: {.slide title="G_t 펼치기: 시간 지연에 따른 행렬 거듭제곱"}

<!--en:1c69ce36-->
[명시적 행렬 거듭제곱 전개]{.kicker}

<!--en:ba8f388f-->
- **지연-$k$ 연산자**: 스텝 $j$ 의 손실 신호는 $\mathbf{H}_t$ 에 도달하기 위해 $k^\textrm{th}$ 행렬 거듭제곱 $(\mathbf{W}_{\textrm{hh}}^\top)^k$ ($k = j - t$)를 통과합니다.

<!--en:e8de1fc6-->
- **외적 누적**: $\mathbf{G}_{1:T}$ 가 계산되면 가중치 그레이디언트는 스텝마다 외적 하나씩을 더합니다.

<!--en:1ca26e94-->
::: {.slide title="행렬 거듭제곱 성장을 지배하는 스펙트럼 반경"}

<!--en:6de34a91-->
[고윳값 및 특잇값 분석]{.kicker}

<!--en:4c93226c-->
- **점근적 지수 스케일링($\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \sim \rho^k$)**: **스펙트럼 반경**을 $\rho = \max_i |\lambda_i(\mathbf{W}_{\textrm{hh}})|$ 라 할 때 $\mathbf{W}_{\textrm{hh}}^\top$ 의 $k^\textrm{th}$ 거듭제곱은 각 고유벡터를 $\lambda_i^k$ 배로 스케일링합니다.
  - **소실($\rho < 1$)**: $\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \to 0$ (지수적 감쇠).
  - **폭주($\rho > 1$)**: 주 고유공간이 $\rho^k \to \infty$ 로 발산.
  - **임계 경계($\rho = 1$)**: 오직 $|\lambda_i| = 1$ 일 때만 긴 범위에서 노름이 보존됩니다.

<!--en:d26f64dd-->
- **비정규 행렬의 일시적 성장**: $\mathbf{W}_{\textrm{hh}}$ 가 비대칭이고 $\sigma_{\max}(\mathbf{W}_{\textrm{hh}}) > 1 > \rho$ 이면 $\rho^k$ 감쇠가 지배하기 전 짧은 지연에서 노름이 일시적으로 부풀어 오를 수 있습니다.

<!--en:446273d8-->
::: {.slide title="선형 BPTT와 대비되는 tanh 비선형성의 효과"}

<!--en:ebd463cf-->
[비선형 상태 야코비 행렬]{.kicker}

<!--en:249fccea-->
- **엄격한 국소 수축**: $H_{t,i} \in (-1, 1)$ 이므로 $\tanh'(z) = 1 - \mathbf{H}_t^2$ 의 모든 원소는 $(0, 1]$ 에 놓이며 결코 그레이디언트를 증폭시키지 않습니다.

<!--en:e6891d48-->
- **소실을 가속하는 포화 현상**: 은닉 유닛이 $\pm 1$ 근처에서 포화될 때마다 $1 - H_{t,i}^2 \approx 0$ 이 되어 역방향 그레이디언트 흐름을 차단합니다.

<!--en:ec353276-->
- **유효 스텝 승수**: $\rho(\mathbf{W}_{\textrm{hh}}) > 1$ 이더라도 스텝당 순 인수 $\overline{(1 - H^2)} \cdot \rho(\mathbf{W}_{\textrm{hh}})$ 는 $1$ 훨씬 아래로 떨어질 수 있습니다.

<!--en:200ac4fa-->
::: {.slide title="그레이디언트 도달 범위 실험 설정 (L = 64)"}

<!--en:ff4f0b47-->
[훈련된 RNN에서의 경험적 측정]{.kicker}

<!--en:250e4d3a-->
§{sec_rnn} 에서 훈련한 언어 모델($d = 512, h = 128$, 드롭아웃 $0.5$, $\theta = 1$ 클리핑) 내부에서 그레이디언트가 실제로 얼마나 멀리 가는지 측정하기 위해 길이 $L = 64$ 토큰인 검증 세그먼트 256개에 대해 순전파를 실행합니다.

<!--en:627e7c1f-->
- **지연-$k$ 민감도 분리**: 마지막 위치 $t = L$ 의 교차 엔트로피 손실만 취하고 중간 출력 손실은 더하지 않은 채 $\mathbf{G}_{t-1} = (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_{\textrm{hh}}^\top$ 로 $\mathbf{G}_t$ 를 64스텝 역전파합니다.

<!--en:7ca5c6b8-->
::: {.slide title="훈련된 RNN 내부에서 측정된 그레이디언트 감쇠"}

<!--en:84c7aa8a-->
[경험적 측정 결과]{.kicker}

<!--en:2f5122d5-->
지연 $k \in \{0, \ldots, 63\}$ 에 대해 상대 그레이디언트 노름 $\|\mathbf{G}_{L-k}\| / \|\mathbf{G}_L\|$ 의 기하 평균을 그리면 §{sec_rnn} 의 짧은 문맥 범위가 명쾌하게 설명됩니다.

<!--en:ae347504-->
- **큰 가중치에도 빠른 소실**: $\rho(\mathbf{W}_{\textrm{hh}}) \approx 1.80$ 임에도 $\tanh$ 포화가 평균 도함수를 $\overline{1 - H^2} \approx 0.27$ 로 낮춥니다.

<!--en:9551ad91-->
- **스텝당 $\approx 0.55\times$ 감쇠**: 그레이디언트가 스텝마다 거의 절반씩 줄어($1.80 \times 0.27 \approx 0.49$), **지연 $k = 8$ 에서 $1\%$ 아래로** 떨어지고 지연 32에서는 $\sim 10^{-9}$ 이 됩니다.

<!--en:8d6f10ae-->
- **짧은 유효 기억**: 지연 2~4는 신호의 $10\text{--}35\%$ 를 유지하지만(Kneser–Ney가 포화되는 곳과 동일), 지연 8 너머에서는 $\mathbf{W}_{\textrm{hh}}$ 에 거의 아무런 그레이디언트도 도달하지 않습니다.

<!--en:7e351ec2-->
::: {.slide title="그레이디언트 클리핑이 폭주만 고치고 소실은 못 고치는 이유"}

<!--en:0b812df0-->
[두 그레이디언트 병리 현상의 비대칭성]{.kicker}

<!--en:e9eb2e91-->
- **클리핑이 해결하는 것(폭주 스텝)**: 비포화 궤적에서 $\|\mathbf{g}\| \gg \theta$ 가 발생하면 $\theta/\|\mathbf{g}\|$ 재스케일링이 스텝 크기를 $\eta\theta$ 로 제한해 매개변수 발산을 막습니다.

<!--en:3b61fa10-->
- **클리핑이 해결하지 못하는 것(소실 비율)**: 전체 그레이디언트 합 $\mathbf{g}$ 에 단일 스칼라를 곱하면 지연-$0$ 항과 지연-$20$ 항이 똑같은 비율로 줄어들어 단거리 대 장거리 신호의 $1 : 10^{-6}$ 비율은 그대로 남습니다.

<!--en:3bf611a7-->
::: {.slide title="아키텍처 해법: 게이트와 선형 순환"}

<!--en:2e595180-->
[상태 공간 모델 장 미리 보기]{.kicker}

<!--en:5bd64a85-->
그레이디언트 소실을 극복하려면 스텝 간 야코비 행렬 $\mathbf{J}_t = \partial \mathbf{H}_t / \partial \mathbf{H}_{t-1}$ 이 기억 방향을 따라 $1$ 근처의 고윳값을 갖도록 순환 상태 전이 $g$ 자체를 재설계해야 합니다.

<!--en:d4306b64-->
| 아키텍처 계열 | 핵심 상태 전이 메커니즘 | 상태 야코비 행렬이 항등 행렬 근처에 머무는 이유 ($\mathbf{J}_t \approx \mathbf{I}$) |

<!--en:4308db6a-->
| **바닐라 $\tanh$ RNN (§{sec_rnn})** | $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}})$ | 유닛이 포화될 때마다 $\mathbf{J}_t = \textrm{diag}(1 - \mathbf{H}_t^2)\mathbf{W}_{\textrm{hh}}^\top$ 가 스텝당 $\sim 0.5\times$ 수축함 |

<!--en:2e2b0097-->
| **게이트형 RNN (LSTM, GRU)** | 학습된 시그모이드 게이트 $\mathbf{F}_t \in (0, 1)^h$ 를 가진 덧셈 셀 상태 $\mathbf{C}_t = \mathbf{F}_t \odot \mathbf{C}_{t-1} + \mathbf{I}_t \odot \tilde{\mathbf{C}}_t$ | 망각 게이트 $\mathbf{F}_t \approx \mathbf{1}$ 일 때 $\partial \mathbf{C}_t / \partial \mathbf{C}_{t-1} = \textrm{diag}(\mathbf{F}_t) \approx \mathbf{I}$ 가 되어 감쇠 없는 그레이디언트 고속도로 형성 |

<!--en:566c7afb-->
| **구조화 상태 공간 모델 (SSM / 선형 RNN)** | 비선형 판독 층과 결합된 선형 상태 점화식 $\mathbf{h}_t = \mathbf{A}\mathbf{h}_{t-1} + \mathbf{B}\mathbf{x}_t$ | 순환 $\tanh$ 포화를 완전히 제거하고 $\mathbf{A}$ 의 고윳값을 단위원 내부 근처($|\lambda_i| \le 1$)에 제약함 |

<!--en:6830b809-->
::: {.slide title="전체 시퀀스 BPTT의 메모리 및 연산 비용"}

<!--en:1076c29f-->
[긴 스트림에서의 시스템 병목]{.kicker}

<!--en:e83275d1-->
- **$T$ 에 선형 비례하는 활성화 메모리($O(Tbh)$)**: 스텝 $t$ 의 역전파에는 $\mathbf{H}_t$ ($1 - \mathbf{H}_t^2$ 계산용)와 $\mathbf{H}_{t-1}$ ($\mathbf{H}_{t-1}^\top \mathbf{G}_t$ 계산용)이 모두 필요합니다. 역방향 자동 미분은 스윕이 끝날 때까지 $T$ 개 상태를 모두 VRAM에 보관해야 합니다.

<!--en:29396e09-->
- **$O(T)$ 로 커지는 업데이트 지연 시간**: *타임머신* 전체($T = 65{,}741$ 개 토큰)에 걸친 완전 BPTT는 **가중치 업데이트 단 한 번**을 위해 순전파 $65{,}741$ 스텝과 역전파 $65{,}741$ 스텝을 실행해야 합니다.

<!--en:4801353c-->
::: {.slide title="절단된 BPTT: 세그먼트 경계에서 상태 분리하기"}

<!--en:60f8f826-->
[업데이트당 메모리와 연산량 제한]{.kicker}

<!--en:957d7954-->
**절단된 시간을 통한 역전파**(TBPTT)는 긴 시퀀스를 길이 $T_0$ 인 고정 세그먼트(예: $T_0 = 32$ 토큰)로 자르고 각 세그먼트 경계에서 역전파를 멈춥니다.

<!--en:d7729d4b-->
- **순전파 상태는 전달하고 역전파 그레이디언트는 차단**: 연속 세그먼트를 스트리밍할 때 최종 상태 $\mathbf{H}_{T_0}$ 를 자동 미분 그래프에서 **분리(detach)**(그레이디언트 차단)한 뒤 다음 세그먼트의 초기 상태로 넘깁니다.

<!--en:81dfcba7-->
- **$O(T_0 bh)$ 메모리와 빈번한 업데이트**: 자동 미분이 각 세그먼트의 업데이트 직후 계산 그래프를 해제하므로 메모리가 $T_0$ 개 상태로 제한됩니다.

<!--en:dda28e5c-->
::: {.slide title="절단 범위의 통계적 트레이드오프"}

<!--en:2f19acaa-->
[절단이 포기하는 것]{.kicker}

<!--en:3e5ef95a-->
역전파를 길이 $T_0$ 윈도로 절단하면 장거리 그레이디언트 신뢰 할당을 포기하는 대신 유한한 메모리와 병렬 미니배치 셔플링을 얻습니다.

<!--en:c7e246ec-->
- **$T_0$ 스텝의 엄격한 신뢰 할당 한계**: 길이 $T_0 = 32$ 세그먼트 안에서 위치 $j \in \{1, \ldots, 32\}$ 의 손실은 세그먼트 내부의 $j - 1$ 스텝(최대 $31$ 스텝, 평균 $15.5$ 스텝)만 역전파되며 **분리된 경계를 넘어 이전 세그먼트로 그레이디언트를 절대 보내지 않습니다**.

<!--en:8fb22010-->
- **영(0) 상태 윈도 대 분리 스트리밍**: §{sec_rnn} 의 `d2l.TimeMachine`은 미니배치가 SGD에 대해 i.i.d.가 되도록 $\mathbf{H}_0 = \mathbf{0}$ 에서 시작하는 셔플된 32-토큰 윈도를 샘플링한 반면, 상태 유지 스트리밍은 추론 문맥을 위해 세그먼트 간 $\mathbf{H}_{T_0}$ 를 전달하되 $T_0$ 에서 그레이디언트를 차단합니다.

<!--en:9a9cb213-->
- **어느 한계가 먼저 작동할까?**: 바닐라 $\tanh$ RNN에서는 그레이디언트가 이미 지연 $k = 8 \ll T_0 = 32$ 에서 $1\%$ 아래로 소실되므로, 32-토큰 윈도가 아니라 셀의 야코비 행렬 감쇠가 실제 병목입니다.

<!--en:ed072157-->
::: {.slide title="개념 점검: BPTT 야코비, 클리핑 및 분리"}

<!--en:929b7671-->
[개념 점검]{.kicker}

<!--en:de28a550-->
행렬 거듭제곱, 그래프 분리, 그레이디언트 범위에 관한 다음 질문들을 점검해 봅시다.

<!--en:83dedc98-->
1. **32-토큰 윈도에 걸친 민감도**: $T_0 = 32$ 토큰 윈도 위의 선형 RNN에서 $t = 32$ 의 최종 손실과 초기 상태 $\mathbf{H}_1$ 사이에는 몇 개의 스텝 야코비 행렬이 놓여 있으며, $\rho(\mathbf{W}_{\textrm{hh}}) = 0.9$ 일 때와 $\rho(\mathbf{W}_{\textrm{hh}}) = 1.1$ 일 때 그 민감도는 각각 몇 배로 스케일링됩니까?

<!--en:6e08b242-->
2. **분리(Detach) 누락 버그**: GPU에서 연속된 32-토큰 세그먼트 1,000개에 걸쳐 세그먼트 $s$ 의 `state`를 세그먼트 $s+1$ 로 전달하며 RNN을 훈련하는데, 각 세그먼트 끝에서 `state`를 분리(그레이디언트 차단)하는 코드를 깜빡 잊었다고 가정합시다. 세그먼트 $s = 1, 2, 3, \ldots$ 로 갈수록 GPU 메모리와 역전파 실행 시간에는 어떤 일이 벌어집니까?

<!--en:41775312-->
3. **바닐라 RNN의 윈도 넓히기**: §{sec_rnn} 의 바닐라 $\tanh$ RNN을 `num_steps = 32` 대신 `num_steps = 128`로 다시 훈련하면 위치별 검증 손실 곡선이 토큰 3 너머에서도 계속 개선될까요? 그 이유는 무엇입니까?

<!--en:c48c9bf0-->
::: {.slide title="개념 점검: BPTT 야코비, 클리핑 및 분리 (정답)"}

<!--en:929b7671-2-->
[개념 점검]{.kicker}

<!--en:557b98b6-->
**정답:**

<!--en:85faa7e0-->
1. **$31$ 개의 야코비 행렬**: $\rho = 0.9$ 이면 $0.9^{31} \approx 0.038$ ($96\%$ 손실), $\rho = 1.1$ 이면 $1.1^{31} \approx 19.2$ 입니다. $1.0$ 주변에서 $\rho$ 가 $\pm 10\%$ 만 바뀌어도 32스텝 그레이디언트 노름이 **$500\times$** 달라집니다.

<!--en:c0b51654-->
2. **무한한 그래프 팽창(메모리 부족, OOM)**: 분리를 빼먹으면 세그먼트 $s$ 가 이전 모든 세그먼트 $1, \ldots, s-1$ 의 계산 그래프에 계속 연결된 채로 남아 매 스텝 역전파 시간과 GPU 메모리가 $O(s \cdot T_0)$ 로 선형 증가하다가 결국 메모리가 고갈됩니다.

<!--en:8593d284-->
3. **아니요**: 스텝당 $\approx 0.55$ 의 감쇠로 인해 윈도 길이와 무관하게 8스텝 안에 그레이디언트가 $1\%$ 아래로 줄어들므로, $T_0$ 를 $32 \to 128$ 로 늘려도 활용 가능한 장거리 그레이디언트 신호는 전혀 추가되지 않습니다.

<!--en:e91860ab-->
::: {.slide title="요약: 시간을 통한 역전파 (BPTT)"}

<!--en:408fcbdb-->
[요약]{.kicker}

<!--en:45722085-->
| 개념 / 메커니즘 | 수학적 표현 | 스케일링 / 점근 거동 | 실무적 결과 |

<!--en:7a492e95-->
| **선형 역방향 점화식** | $\mathbf{G}_t = \nabla_{\mathbf{O}_t} L\,\mathbf{W}_{\textrm{hq}}^\top + \mathbf{G}_{t+1}\mathbf{W}_{\textrm{hh}}^\top$ | $O(T)$ 역방향 스윕(스텝당 GEMM $1$ 회) | 펼쳐진 그래프에서의 정확한 역방향 자동 미분 |

<!--en:411a1b53-->
| **펼쳐진 지연-$k$ 전개** | $\mathbf{G}_t = \sum_{j=t}^T \nabla_{\mathbf{O}_j} L\,\mathbf{W}_{\textrm{hq}}^\top (\mathbf{W}_{\textrm{hh}}^\top)^{j-t}$ | $\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \sim \rho(\mathbf{W}_{\textrm{hh}})^k$ | $\rho < 1 \implies$ 소실; $\rho > 1 \implies$ 폭주 |

<!--en:629e20c2-->
| **비선형 $\tanh$ BPTT** | $\mathbf{G}_{t-1} = \nabla_{\mathbf{O}_{t-1}} L\,\mathbf{W}_{\textrm{hq}}^\top + (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_{\textrm{hh}}^\top$ | 측정 감쇠율 스텝당 $\approx 0.55$ (어림값 $\overline{(1 - H^2)}\,\rho \approx 0.49$) | $\rho \approx 1.8$ 임에도 약 $\sim 8$ 스텝 안에 그레이디언트 노름이 $1\%$ 아래로 하락 |

<!--en:d8f2b09c-->
| **공유 매개변수 그레이디언트** | $\nabla_{\mathbf{W}_{\textrm{hh}}} L = \sum_{t=1}^T \mathbf{H}_{t-1}^\top \mathbf{G}_t$, $\nabla_{\mathbf{W}_{\textrm{xh}}} L = \sum_{t=1}^T \mathbf{X}_t^\top \mathbf{G}_t$ | $T$ 개 외적의 합; $\mathbf{H}_{1:T}$ 저장 필요 | 그레이디언트 소실 시 짧은 지연 항($j - t \le 3$)이 지배함 |

<!--en:a5323c02-->
| **전역 그레이디언트 클리핑** | $\mathbf{g} \leftarrow \min(1, \theta / \|\mathbf{g}\|)\mathbf{g}$ | 전체 합 $\mathbf{g}$ 에 균일 스칼라 인수 적용 | 폭주 업데이트 스텝 방지; 근거리 대 원거리 지연 비율은 변경 불가 |

<!--en:4adf1b16-->
| **절단된 BPTT(`detach`)** | 길이 $T_0$ 세그먼트 경계에서 그레이디언트 차단 | 업데이트당 메모리를 $O(T_0 bh)$ 로 제한 | 신뢰 할당 범위가 $k < T_0$ 로 제한됨; 긴 스트림에서 필수 |
