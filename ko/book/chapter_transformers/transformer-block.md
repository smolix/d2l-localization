<!--en:f389f79e-->
# 트랜스포머 블록

<!--en:243267c5-->
셀프 어텐션(:numref:`chap_attention`)은 시퀀스 위치 전반에 걸쳐 정보를 혼합합니다. 즉, 각 토큰의 출력은 어텐션을 기울이는 위치들의 값 벡터를 가중 평균한 결과입니다. 그러나 어텐션 층 자체는 가중합 전후에 선형 투영($W_Q, W_K, W_V, W_O$)만 적용할 뿐입니다. 위치별 비선형성, 잔차 연결, 정규화가 없다면 어텐션 층을 여러 개 쌓아도 계층적인 토큰별 특성을 구축하거나 수십 개 층에 걸쳐 신호를 안정적으로 전파할 수 없습니다.

<!--en:dd0fd990-->
**트랜스포머 블록(Transformer block)** :cite:`Vaswani.Shazeer.Parmar.ea.2017` 은 멀티헤드 어텐션과 위치별 **피드포워드 신경망**(feed-forward network, FFN)을 짝지우고, 각 서브층을 덧셈형 **잔차 연결(residual connection)** :cite:`He.Zhang.Ren.ea.2016` 로 감싸며, **층 정규화**(layer normalization)로 활성화값을 안정화합니다(:numref:`fig_transformer-block`). 현대 트랜스포머 블록을 2017년 원형 트랜스포머와 구분 짓는 세 가지 설계 개선점은 다음과 같습니다.

<!--en:b735c7dc-->
1. **정규화 배치:** 정규화 위치를 잔차 스트림 자체(**사후 정규화(post-norm)**)에서 각 서브층의 입력 분기(**사전 정규화(pre-norm)**)로 옮겨 깊이 전반에 걸쳐 감쇠되지 않는 항등 경로를 보존합니다.

<!--en:e85f95c2-->
2. **정규화 형태:** 평균 중심화를 수행하는 `LayerNorm`을 제곱평균제곱근 정규화(**`RMSNorm`**)와 선택적인 헤드별 **쿼리–키 정규화**(`QK-Norm`)로 대체하여 더 적은 메모리 대역폭 오버헤드로 활성화값과 어텐션 로짓을 유계로 억제합니다.

<!--en:9135e9ae-->
3. **게이트형 피드포워드 신경망:** 두 행렬을 쓰는 ReLU/GELU MLP($d_{\textrm{ff}} = 4d$)를 게이트형 **`SwiGLU`** 신경망($d_{\textrm{ff}} \approx \frac{8}{3}d$)으로 대체하여 정확히 동일한 $8d^2$ 매개변수 및 FLOP 예산에서 표현 품질을 높입니다.

<!--en:36d515b2-->
## 트랜스포머 블록의 구성 요소

<!--en:4f960f94-->
트랜스포머 블록은 공유 **잔차 스트림(residual stream)** $\mathbf{X} \in \mathbb{R}^{B \times n \times d}$(:numref:`sec_what-attention-computes`) 위에서 작동합니다. $\mathbf{X}$ 를 덮어쓰는 대신, 연속된 두 서브층이 스트림에서 값을 읽고 업데이트를 계산한 뒤 그 결과를 다시 스트림에 더합니다.

<!--en:dcd98a4b-->
- **멀티헤드 어텐션**(토큰 혼합, token mixing)은 시퀀스 위치들이 서로 상호작용하는 유일한 지점입니다. 각 토큰이 시퀀스에 쿼리를 던지고(:numref:`sec_multihead-attention`), 조회된 문맥 벡터를 자신의 스트림에 더합니다.

<!--en:76a8fffb-->
- **위치별 피드포워드 신경망**(채널 혼합, channel mixing)은 동일한 MLP를 각 토큰 벡터 $\mathbf{x}_i \in \mathbb{R}^d$ 에 독립적으로 적용하여 어텐션이 축적한 특성들을 변환합니다. 밀집 블록 매개변수의 약 3분의 2가 이 FFN에 자리합니다.

<!--en:dcf28fc1-->
현대 트랜스포머가 사용하는 **사전 정규화(pre-norm)** 구조(:numref:`fig_transformer-block`)에서는 각 서브층이 업데이트를 계산하기 전에 자신의 입력을 먼저 정규화합니다.

<!--en:dc8e315a-->
![트랜스포머 블록: 어텐션과 위치별 FFN이 잔차 스트림에서 값을 읽어 결과를 다시 더합니다. 왼쪽은 2017년 구조로, 매 덧셈 직후 스트림 자체에 정규화가 놓입니다. 오른쪽은 현대 구조로, 정규화가 각 분기 입력으로 이동하여 스트림이 입력부터 출력까지 끊김 없이 이어집니다.](../img/mdl-transformers-block-anatomy.svg)

<!--en:3e8d0762-->
## 정규화

<!--en:b8348ffb-->
### 사전 정규화 대 사후 정규화

<!--en:4e2ee620-->
2017년 원형 트랜스포머 :cite:`Vaswani.Shazeer.Parmar.ea.2017` 와 BERT :cite:`Devlin.Chang.Lee.ea.2018` 는 매 덧셈 직후 *잔차 스트림 자체*에 정규화를 배치하는 **사후 정규화**(post-norm)를 사용했습니다.

<!--en:a76eb4ef-->
왜 현대 아키텍처들은 :eqref:`eq_postln-block` 에서 :eqref:`eq_preln-block` 의 형태로 전환했을까요? `pre_norm` 플래그로 두 배치를 전환할 수 있는 최소 블록 `MiniBlock`을 사용하면, 단 한 스텝도 학습하지 않고 초기화 시점에서 그 차이를 직접 확인할 수 있습니다.

<!--en:bc2135a5-->
### 초기화 시점의 신호 전파와 토큰 붕괴

<!--en:11e790d5-->
단위 분산을 갖는 무작위 토큰 벡터 배치 $\mathbf{X}^{(0)} \in \mathbb{R}^{B \times n \times d}$ 를 막 초기화된 $L = 32$ 개 블록에 통과시켜 봅시다. 아래 `signal_stats` 함수는 2017년 트랜스포머와 동일한 Xavier 초기화(또는 `std`가 주어지면 $\mathcal{N}(0, \textrm{std}^2)$ 성분)로 스택의 모든 가중치 행렬을 새로 표집합니다. 각 블록 $\ell \in \{1, \dots, L\}$ 에서 다음 세 가지 양을 추적합니다.

<!--en:bdc8c7f7-->
1. $\mathbf{X}^{(\ell)}$ 의 모든 성분에 걸친 **스트림 표준 편차**;

<!--en:57f46e3e-->
2. $n$ 개 시퀀스 위치에 걸친 표준 편차로 측정한 **토큰 산포(token spread)**($n$ 개 토큰이 모두 동일한 벡터로 수렴하면 0으로 소멸함);

<!--en:50534d1d-->
3. 스택 최상단의 단위 스칼라 손실로부터 역전파되는 **쿼리 그레이디언트 노름** $\|\partial \mathcal{L} / \partial W_q^{(\ell)}\|_F$:

<!--en:c29f371c-->
왜 사후 정규화는 깊어질수록 토큰 다양성을 잃을까요? 각 토큰을 모든 토큰이 공유하는 부분과 고유한 편차 부분으로 나누어 $\mathbf{x}_i = \boldsymbol{\mu} + \boldsymbol{\delta}_i$ 라 합시다. 여기서 $\boldsymbol{\mu} = \frac{1}{n}\sum_j \mathbf{x}_j$ 는 $n$ 개 위치에 대한 평균입니다(:numref:`fig_mdl-transformers-token-collapse`). 초기화 시점에는 어텐션 가중치가 거의 균등하므로 모든 토큰이 거의 동일한 업데이트 $\mathbf{u} \approx \mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$ 를 받습니다. 즉, 편차들은 평균 과정에서 상쇄되고 평균 성분만 전달됩니다. 두 투영 행렬은 각각 입력의 제곱 길이에 $g^2 = d\sigma^2$($\sigma^2$ 은 가중치 성분의 분산)을 곱하며, 무작위 벡터 $\mathbf{u}$ 는 $\boldsymbol{\mu}$ 와 거의 직교합니다. 따라서 공유 성분의 에너지는 $1 + g^4$ 배로 커지는 반면 편차 성분은 그대로 남습니다. 뒤따르는 정규화는 이를 복구할 수 없습니다. 모든 토큰을 동일한 비율로 재스케일링하므로 스트림의 전체 길이는 복원되지만 평균과 편차 사이의 균형은 복원되지 않기 때문입니다.

<!--en:9a6bb650-->
![단일 사후 정규화 블록에서의 토큰 붕괴. 각 토큰은 공유 평균 $\boldsymbol{\mu}$ 와 고유 편차 $\boldsymbol{\delta}_i$ 로 분해됩니다. 거의 균등한 어텐션이 모든 토큰에 동일한 업데이트 $\mathbf{u} \approx \mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$ 를 더하므로 평균 성분만 커집니다. 이어지는 정규화는 모든 토큰을 하나의 인수로 재스케일링하여 편차를 수축시킵니다. 그림은 $\mathbf{u}$ 의 길이가 $\boldsymbol{\mu}$ 와 같고 수축 인수가 $1/\sqrt{2}$ 이 되는 Xavier 초기화($g = 1$) 기준입니다.](../img/mdl-transformers-token-collapse.svg)

<!--en:1e4e7366-->
공유 에너지 대 토큰 고유 에너지의 비율을 $\rho = n\|\boldsymbol{\mu}\|^2 / \sum_i \|\boldsymbol{\delta}_i\|^2$ 라 합시다. 각 블록은 $\rho$ 에 $1 + g^4$ 를 곱합니다. 스트림 노름 중 편차 성분이 차지하는 비율인 토큰 산포는 $s = (1 + \rho)^{-1/2}$ 이며, 독립적인 무작위 토큰 $n$ 개는 $\rho_0 = 1/(n-1)$ 에서 출발합니다. 따라서 $k$ 개 블록을 통과한 뒤에는 다음을 얻습니다.

<!--en:f7e9a4c4-->
일단 평균 성분이 지배적이 되면 토큰 산포는 블록마다 $1/\sqrt{1 + g^4}$ 배씩 줄어들며, Xavier 초기화($g = 1$)에서는 이 값이 $1/\sqrt{2}$ 입니다. :eqref:`eq_collapse-rate` 에 FFN이 등장하지 않는다는 점에 주목합시다. FFN은 각 토큰에 개별적으로 작용하므로 평균과 편차를 구분하지 못하고 두 성분의 비율을 거의 바꾸지 않습니다(:exref:`ex_transformer-block-ffn-width-rounding` 참조).

<!--en:6e39a545-->
사전 정규화(:eqref:`eq_preln-block`)에서는 잔차 스트림이 정규화 분모로 나뉘지 않으므로, $L$ 개 블록을 풀어 쓰면 직접 합 $\mathbf{X}^{(L)} = \mathbf{X}^{(0)} + \sum_{\ell=1}^{2L} \mathbf{U}^{(\ell)}$ 이 됩니다. 독립적인 서브층 출력 $2L$ 개가 스트림에 분산을 더하므로 스케일링하지 않은 사전 정규화 스트림의 RMS는 깊이에 따라 $\sqrt{1 + 2\ell\sigma^2}$ 으로 커집니다(임의의 깊이 $L$ 에서 $2L$ 개 서브층이 누적하는 총 분산을 $O(1)$ 로 유지하기 위해 GPT-2 :cite:`Radford.Wu.Child.ea.2019` 는 각 블록의 잔차 출력 투영 `W_o`와 `W_2`의 초기화 표준 편차를 $1/\sqrt{2L}$ 배로 줄이며, 이는 :numref:`sec_gpt` 에서 구현하고 :exref:`ex_transformer-block-stream-variance` 에서 실험합니다). 한편 사후 정규화에서 BERT :cite:`Devlin.Chang.Lee.ea.2018` 는 모든 선형 가중치를 더 작은 표준 편차 $\sigma = 0.02$($d = 256$ 에서 $g^2 \approx 0.10$, $g^4 \approx 0.01$)로 초기화하여 :eqref:`eq_collapse-rate` 의 붕괴 속도를 늦춥니다. 이제 32개 블록에 걸쳐 이 세 가지 설정(`post-norm`, `pre-norm`, `post-norm, std 0.02`)을 비교해 보겠습니다.

<!--en:66cc7b98-->
블록 $k = 1, \ldots, 32$ 에 걸친 실측 토큰 산포를 두 사후 정규화 실험군에 대한 이론 예측치(:eqref:`eq_collapse-rate`, 점선, $n = 64$)와 나란히 그려 봅니다.

<!--en:93166c88-->
표준 Xavier 사후 정규화(`post-norm`)에서는 토큰 산포가 이론 예측치(:eqref:`eq_collapse-rate`)를 거의 그대로 따라가며 32번째 블록에서 거의 0($\sim 10^{-4}$)으로 붕괴합니다. 시퀀스 내의 모든 토큰이 거의 똑같은 벡터로 쥐어짜진 것입니다. 실측 곡선이 점선보다 약간 아래로 달리는 것은 FFN의 미세한 기여 때문입니다. 사후 정규화의 초기화 스케일을 줄이면(`post-norm, std 0.02`) 블록당 수축률이 충분히 느려져 32개 블록까지도 토큰 산포가 유지됩니다. 사전 정규화(`pre-norm`) 역시 어텐션 서브층이 공유 평균에 성분을 더하므로 완전히 무관하지는 않지만, 깊어질수록 스트림 자체가 커져 이후 업데이트의 상대적 비중이 줄어들기 때문에 산포가 완만하게 감소합니다. Xavier 스케일에서도 32개 블록 뒤에 초기 산포의 3분의 1 이상이 남습니다(단, $1/\sqrt{2L}$ 출력 투영 스케일링을 함께 쓰지 않으면 스트림 RMS는 $\sqrt{L}$ 에 비례해 커집니다. :exref:`ex_transformer-block-stream-variance` 참조).

<!--en:f45fd701-->
### 초기화 시점의 그레이디언트

<!--en:f7555db1-->
토큰 붕괴는 순전파의 성질이지만, 어떤 가중치가 실제로 학습할 수 있는지도 결정합니다. 블록 인덱스 $\ell \in \{1, \dots, 32\}$ 에 따라 쿼리 투영의 그레이디언트 노름 $\|\partial \mathcal{L} / \partial W_q^{(\ell)}\|_F$ 를 그려 보겠습니다.

<!--en:32430eb0-->
`post-norm`에서는 쿼리 그레이디언트가 1번 블록에서 약 $10^{-2}$ 로 가장 크고 32번 블록에서는 약 $10^{-9}$ 까지 떨어집니다. 손실에서 가장 먼 하위 층의 그레이디언트가 가장 작아지는 심층 MLP의 그레이디언트 소실과는 정반대 양상입니다. 여기서 그레이디언트는 역전파 도중에 사라진 것이 아니라, 순전파 과정에서 깊은 블록이 마주하는 입력 때문에 사라집니다. 블록에 들어오는 토큰들이 거의 일치해 버리면 모든 키가 동일한 점수를 받고 모든 값 벡터도 같아지므로, 쿼리를 조금 움직여도 출력이 전혀 변하지 않습니다. 그 결과 쿼리 그레이디언트는 토큰 산포의 제곱에 비례해 줄어들며(점수가 편차 $\boldsymbol{\delta}_i$ 를 통해서만 달라지므로 한 번, 값 벡터도 그러하므로 또 한 번), 키 그레이디언트도 함께 수축합니다. 다른 가중치들은 영향을 받지 않습니다. 32번 블록에서 `W_v`와 `W_o`의 그레이디언트는 `post-norm`과 `pre-norm`에서 동일한 자릿수를 유지합니다(위에서 각 실험군 마지막 줄에 출력된 값).

<!--en:8351bfcd-->
`pre-norm`에서는 $\partial \mathbf{X}^{(L)} / \partial \mathbf{X}^{(\ell)} = I + \cdots$ 에 포함된 항등항 $I$ 가 손실로부터 모든 블록에 그레이디언트를 직접 전달합니다. 물론 쿼리 그레이디언트가 완전히 균일하지는 않아서, 토큰 산포가 서서히 줄어듦에 따라 스택 전체에 걸쳐 약 30배 정도 감소합니다. 하지만 사후 정규화가 6자릿수 넘게 잃는 구간에서도 $10^{-3}$ 이상을 유지합니다. :citet:`xiong2020layer` 에서는 초기화 시점 사후 정규화 트랜스포머의 또 다른 불균형, 즉 출력 근처 매개변수의 과도하게 큰 그레이디언트를 분석하고, 바로 이 때문에 사후 정규화 학습은 학습률 웜업(warmup)에 의존하는 반면 사전 정규화는 웜업 없이도 학습됨을 보였습니다.

<!--en:bb93ce31-->
### RMSNorm

<!--en:032a9029-->
표준 LayerNorm(:numref:`sec_batch_norm`)은 각 토큰 벡터 $\mathbf{x} \in \mathbb{R}^d$ 에서 평균 $\mu = \frac{1}{d}\sum_j x_j$ 를 빼 중심화하고 표준 편차로 스케일링한 뒤, 학습 가능한 이득 $\boldsymbol{\gamma}$ 와 편향 $\boldsymbol{\beta}$ 를 적용합니다. :citet:`Zhang.Sennrich.2019` 에서는 평균 중심화와 덧셈 편향이 학습 안정성에 거의 기여하지 않으며, 핵심은 제곱평균제곱근(RMS) 크기를 정규화하는 것임을 보였습니다. $\mu$ 와 $\boldsymbol{\beta}$ 를 제거하면 **RMSNorm**을 얻습니다.

<!--en:d9879676-->
여기서 $\boldsymbol{\gamma} \in \mathbb{R}^d$ 는 1로 초기화되며 $\epsilon = 10^{-5}$ 입니다. RMSNorm은 평균과 분산을 둘 다 구하는 대신 토큰당 제곱 평균 리덕션 $\frac{1}{d}\sum_j x_j^2$ 한 번만 계산하므로, LayerNorm과 동등한 정확도를 유지하면서도 메모리 리덕션 횟수를 줄입니다.

<!--en:cbbe1c47-->
### 쿼리–키 정규화(QK-Norm)

<!--en:beb09a8e-->
사전 정규화는 어텐션 서브층에 들어가는 입력 $\mathbf{X}$ 를 정규화하지만, 어텐션 내부에서 쿼리 $\mathbf{Q} = \textrm{Norm}(\mathbf{X})\mathbf{W}_q$ 와 키 $\mathbf{K} = \textrm{Norm}(\mathbf{X})\mathbf{W}_k$ 에는 학습되는 투영 행렬 $\mathbf{W}_q, \mathbf{W}_k$ 가 곱해집니다. 학습 도중 $\mathbf{W}_q$ 와 $\mathbf{W}_k$ 의 특잇값이 커지면 스케일링된 내적 로짓 $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ 는 가중치 스케일의 제곱에 비례해 커지며, 소프트맥스를 원-핫 포화 영역으로 밀어 넣어 그레이디언트를 소실시킵니다 :cite:`Henry.Dachapally.Pawar.ea.2020,Dehghani.Djolonga.Mustafa.ea.2023`.

<!--en:37339a69-->
**QK-Norm**은 어텐션 점수를 계산하기 직전에 폭 $d_h$ 인 헤드별 `RMSNorm`을 $\mathbf{Q}$ 와 $\mathbf{K}$ 에 각각 적용합니다. 코시–슈바르츠 부등식에 의해 단위 RMS를 갖는 두 벡터의 내적은 $d_h$ 이하로 유계이므로, $\|\mathbf{W}_q\|$ 와 $\|\mathbf{W}_k\|$ 가 아무리 커지더라도 스케일링된 로짓 $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ 의 크기는 항상 $\sqrt{d_h}$ 이하로 유계입니다(무작위 방향에 대해서는 단위 분산을 가짐).

<!--en:3cc4f5fd-->
QK-Norm 없이 $Q$ 와 $K$ 를 $\lambda = 4\times$ 및 $\lambda = 16\times$ 로 키우면 로짓 표준 편차가 제곱 비율($\approx 16$ 및 $\approx 256$)로 치솟고 소프트맥스 엔트로피는 0 근처로 붕괴합니다. 반면 $Q$ 와 $K$ 에 `rms_norm`을 적용하면 로짓 산포와 어텐션 엔트로피가 가중치 스케일에 완전히 불변으로 유지됩니다.

<!--en:ca6d3eb0-->
## 피드포워드 신경망: GELU에서 SwiGLU로

<!--en:d639a04d-->
원형 트랜스포머의 피드포워드 신경망은 채널 폭을 $d$ 에서 $d_{\textrm{ff}} = 4d$ 로 확장하고 성분별 활성화 함수(:citet:`Vaswani.Shazeer.Parmar.ea.2017` 에서는 $\textrm{ReLU}$, GPT-2와 BERT에서는 $\textrm{GELU}$)를 적용한 뒤 다시 $d$ 로 투영하는 2층 MLP입니다.

<!--en:b0fa6e7c-->
이 신경망은 $2 \cdot d \cdot 4d = 8d^2$ 개의 가중치 매개변수를 사용합니다.

<!--en:f916b73a-->
:citet:`Dauphin.Fan.Auli.ea.2017` 및 :citet:`Shazeer.2020` 의 연구를 따라 현대 트랜스포머는 :eqref:`eq_ffn` 의 구조를 편향 없는 **SwiGLU** 게이트형 선형 유닛으로 대체합니다. SwiGLU는 $\textrm{SiLU}$ 활성화를 거친 게이트 투영 $\mathbf{x}\mathbf{W}_g$($\textrm{SiLU}(z) = z \sigma(z)$)와 선형 상향 투영 $\mathbf{x}\mathbf{W}_1$ 의 성분별 곱을 취한 뒤 $\mathbf{W}_2$ 로 다시 $\mathbb{R}^d$ 로 하향 투영합니다.

<!--en:618dc43c-->
`SwiGLU`는 형상이 $d \times d_{\textrm{ff}}$ 인 두 행렬($\mathbf{W}_g, \mathbf{W}_1$)과 $d_{\textrm{ff}} \times d$ 인 한 행렬($\mathbf{W}_2$)까지 총 *세 개*의 행렬을 사용하므로, $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ 로 설정하면 $3 d d_{\textrm{ff}} \approx 8d^2$ 이 되어 $4d$ GELU MLP의 매개변수 수 및 FLOP 수와 일치합니다.

<!--en:68a0e4ca-->
## 설정 가능한 `TransformerBlock`

<!--en:8df01549-->
이제 사전/사후 정규화 배치(`pre_norm`), `RMSNorm` 또는 `LayerNorm`(`norm`), `SwiGLU` 또는 `GELU` FFN(`act`), 편향 토글(`bias`), 그리고 교체 가능한 `attn_factory` 및 `ffn_factory` 훅(뒤이은 :numref:`sec_gpt` 의 인과적 RoPE 어텐션이나 :numref:`sec_moe` 의 전문가 혼합 층을 블록 재작성 없이 바로 끼워 넣을 수 있게 해 줌)을 하나로 결합한 `TransformerBlock`을 조립합니다.

<!--en:bb6567af-->
### 매개변수 수

<!--en:e774321e-->
$d = 256, H = 8$ 에서 기본 현대 블록(`RMSNorm`, `SwiGLU`, `bias=False`)을 2017년/GPT-2 변형(`GELU`, `LayerNorm`, `bias=True`)과 비교하면 모든 구성이 약 $\approx 12 d^2 = 786{,}432$ 개의 매개변수(어텐션에 $4d^2$, FFN에 $8d^2$)를 보유함을 확인할 수 있습니다.

<!--en:30ac03ff-->
## 요약

<!--en:d646c5ec-->
**트랜스포머 블록**은 **토큰 혼합**(시퀀스 위치 전반의 멀티헤드 어텐션)과 **채널 혼합**($d$ 개 특성 전반의 위치별 피드포워드 신경망)을 분리하고 두 업데이트를 모두 공유 잔차 스트림에 더합니다. **사전 정규화**(:eqref:`eq_preln-block`)는 각 서브층의 입력만 정규화하여 잔차 스트림을 끊김 없는 항등 경로로 남겨 두는 반면, **사후 정규화**(:eqref:`eq_postln-block`)는 스트림 자체를 정규화합니다. Xavier 스케일에서 깊은 사후 정규화 스택은 토큰 간 차이를 지수적으로 빠르게 잃고(:eqref:`eq_collapse-rate`) 상위 블록의 쿼리 및 키 그레이디언트를 고갈시키는 반면, 각 블록의 잔차 출력 투영(`W_o`와 `W_2`)을 $1/\sqrt{2L}$ 로 스케일링하면 임의의 깊이 $L$ 에서도 사전 정규화 스트림의 분산이 $O(1)$ 로 유지됩니다. 현대 블록은 LayerNorm의 평균 차감과 덧셈 편향을 제거한 **RMSNorm**(:eqref:`eq_rmsnorm`)에 헤드별 **QK-Norm**을 결합하여 투영 가중치가 커지더라도 코시–슈바르츠 부등식으로 어텐션 로짓을 유계로 유지합니다. 마지막으로 **SwiGLU**(:eqref:`eq_swiglu`)는 2행렬 $4d$ 피드포워드 신경망을 폭 $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ 의 3행렬 게이트 곱으로 대체하여 표준 FFN과 동일한 $8d^2$ 매개변수 및 FLOP 예산을 맞춥니다.

<!--en:2294243a-->
## 연습 문제

<!--en:ede77121-->
1. **RMSNorm의 스케일 불변성과 야코비 행렬.** $\epsilon = 0$, $\boldsymbol{\gamma} = \mathbf{1}$ 일 때 :eqref:`eq_rmsnorm` 에서처럼 작용하는 $\mathbf{y} = \textrm{RMSNorm}(\mathbf{x})$ 를 생각합시다.
   1. 모든 스칼라 $c > 0$ 에 대해 $\textrm{RMSNorm}(c\mathbf{x}) = \textrm{RMSNorm}(\mathbf{x})$ 임을 보이십시오.
   2. $\mathbf{y} = \sqrt{d}\, \mathbf{x} / \|\mathbf{x}\|_2$ 를 미분하여 야코비 행렬이 $J(\mathbf{x}) = \frac{\sqrt{d}}{\|\mathbf{x}\|_2}\bigl(\mathbf{I} - \frac{\mathbf{x}\mathbf{x}^\top}{\|\mathbf{x}\|_2^2}\bigr)$ 임을 보이고, $J(\mathbf{x})\mathbf{x} = \mathbf{0}$ 임을 검증하십시오. 왜 $\mathbf{x}$ 에 평행한 모든 방사 방향 섭동은 $J(\mathbf{x})$ 의 영공간에 놓여야 합니까?

<!--en:c581ee64-->
2. **풀어 쓴 잔차 스트림과 그레이디언트 항등 경로.** $L$-블록 사전 정규화 스택의 $2L$ 개 서브층에 $f_1, f_2, \dots, f_{2L}$ 로 번호를 붙입시다(홀수 인덱스는 어텐션 서브층, 짝수 인덱스는 FFN 서브층).
   1. :eqref:`eq_preln-block` 의 식을 풀어 써 $\mathbf{X}^{(L)}$ 을 $\mathbf{X}^{(0)} + \sum_{m=1}^{2L} f_m(\textrm{Norm}(\mathbf{X}^{(m-1)/2}))$ 로 명시적으로 표현하십시오.
   2. 연쇄 법칙을 적용해 $\partial \mathbf{X}^{(L)} / \partial \mathbf{X}^{(0)}$ 를 $2L$ 개 야코비 행렬의 곱으로 적고 선행 항들을 전개한 뒤, 여기서 나타나는 항등항 $\mathbf{I}$ 를 매 인수 앞에 $J_{\textrm{Norm}}$ 이 곱해지는 사후 정규화의 곱과 대조하십시오.

<!--en:a9c38797-->
3. **`TransformerBlock` 내부의 QK-Norm.** `d2l.MultiHeadAttention`을 감싸 어텐션 점수를 계산하기 전에 헤드별로 폭 `d // h`인 RMSNorm을 쿼리와 키에 적용하는 `attn_factory`를 작성하십시오. 투영 가중치를 $4\times$(또는 $16\times$) 키운 16-블록 스택에서 어텐션 엔트로피가 0에서 떨어진 유계 값으로 유지됨을 검증하십시오.

<!--en:9cad4238-->
4. **깊이에 따른 스트림 분산 예산.** 사전 정규화 배치에서는 모든 서브층이 잔차 스트림에 업데이트를 더합니다. `W_o`와 `W_2`는 표준 편차 $0.02/\sqrt{2L}$ 로, 나머지 모든 행렬은 표준 편차 $0.02$ 로 표집하도록 `signal_stats`를 수정하고, $L \in \{8, 16, 32, 64\}$ 에 대해 모든 행렬을 표준 편차 $0.02$ 로 초기화한 경우와 비교하십시오. 스케일링이 없으면 최종 스트림 RMS가 $L$ 에 따라 커지지만 $1/\sqrt{2L}$ 규칙 아래에서는 상수 근처에 머무름을 검증하십시오.
   :exlabel:`ex_transformer-block-stream-variance`

<!--en:b6f90639-->
5. **토큰 붕괴 속도.** 예측치(:eqref:`eq_collapse-rate`)에는 어텐션 서브층만 토큰들을 섞고 FFN은 위치별로 작용한다는 논거에 따라 FFN에 해당하는 인수가 없습니다.
   1. 어텐션 서브층을 건너뛰고($\mathbf{H} = \textrm{Norm}(\mathbf{X})$) 사후 정규화 FFN만 실행하도록 `MiniBlock`을 수정한 뒤 `signal_stats(pre_norm=False)`를 다시 실행하십시오(어텐션 가중치가 더 이상 쓰이지 않으므로 그레이디언트 계산 줄은 제거하십시오). 32개 블록 뒤에 토큰 산포가 얼마나 남습니까?
   2. 이번에는 FFN을 건너뛰고 어텐션 서브층만 유지하십시오. $k = 8, 16, 32$ 에서 실측 산포가 :eqref:`eq_collapse-rate` 에 얼마나 가깝습니까?
   3. FFN만 있는 스택에서도 약간의 수축이 일어납니다. GELU의 어떤 성질 때문에 위치별 신경망이 모든 토큰이 공유하는 작은 벡터를 더하게 됩니까?
   :exlabel:`ex_transformer-block-ffn-width-rounding`

<!--en:3cce5cba-->
[토론](https://d2l.discourse.group/t/36774)

<!--en:26de144d-->
트랜스포머 블록: 사전 정규화, SwiGLU 및 신호 전파<br>**잔차 스트림 · 사전 정규화 대 사후 정규화 · 토큰 붕괴 · RMSNorm & QK-Norm · SwiGLU · 12d² 매개변수 집계**

<!--en:ddf34141-->
::: {.slide title="어텐션만 깊게 쌓으면 실패하는 이유"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:3bca3ab5-->
- **토큰별 비선형성의 부재:** 어텐션 층 사이에 위치별 FFN이 없으면 선형 투영들이 각 토큰 채널 위에서 단일 저계수 사상으로 축약됩니다.

<!--en:e7849f3e-->
- **토큰 붕괴와 그레이디언트 고갈:** Xavier 초기화로 $L = 32$ 개의 사후 정규화 블록을 쌓으면 토큰 산포가 $\sim 10^{-4}$ 으로 붕괴하고 32번 블록의 쿼리 그레이디언트 $\|\partial \mathcal{L} / \partial \mathbf{W}_q^{(32)}\|_F$ 가 $\sim 10^{-9}$ 까지 떨어집니다.

<!--en:fd196e07-->
::: {.slide title="잔차 스트림 위의 토큰 혼합 대 채널 혼합"}

<!--en:37774c41-->
[블록 해부]{.kicker}

<!--en:a9005933-->
- **공유 잔차 스트림 $\mathbf{X} \in \mathbb{R}^{B \times n \times d}$:** 표현을 덮어쓰는 대신 각 서브층이 스트림에서 값을 읽어 $\mathbb{R}^{B \times n \times d}$ 업데이트를 계산한 뒤 다시 더합니다.

<!--en:b15b71b1-->
- **멀티헤드 어텐션(토큰 혼합):** 시퀀스 위치 $1, \dots, n$ 이 서로 통신하는 *유일한* 연산자입니다($4d^2$ 개 매개변수).

<!--en:87e27c8f-->
- **위치별 FFN(채널 혼합):** 동일한 MLP를 각 토큰 벡터 $\mathbf{x}_i \in \mathbb{R}^d$ 에 독립적으로 적용하여 어텐션이 모은 문맥을 변환합니다($8d^2$ 개 매개변수, 블록 전체의 3분의 2).

<!--en:03cf153e-->
::: {.slide title="정규화 배치: 사후 정규화 대 사전 정규화"}

<!--en:c0dae5ea-->
[정규화 배치]{.kicker}

<!--en:ba828e07-->
- **사후 정규화(2017 / BERT):** 주 잔차 스트림 자체에 정규화를 배치합니다:
  $$\mathbf{H} = \mathrm{Norm}_1(\mathbf{X} + \mathrm{Attn}(\mathbf{X})), \quad \mathbf{Y} = \mathrm{Norm}_2(\mathbf{H} + \mathrm{FFN}(\mathbf{H}))$$

<!--en:62335f5d-->
- **사전 정규화(GPT-2 / Llama / Qwen):** 주 스트림이 끊기지 않고 이어지도록 각 서브층의 입력 분기로 정규화를 옮깁니다:
  $$\mathbf{H} = \mathbf{X} + \mathrm{Attn}(\mathrm{Norm}_1(\mathbf{X})), \quad \mathbf{Y} = \mathbf{H} + \mathrm{FFN}(\mathrm{Norm}_2(\mathbf{H}))$$

<!--en:755cfb88-->
::: {.slide title="코드 두 줄로 갈리는 사후 정규화와 사전 정규화"}

<!--en:ce0f4436-->
[구현]{.kicker}

<!--en:5d873470-->
진단용 `MiniBlock`은 두 배치에서 동일한 가중치를 사용하며, `norm1`과 `norm2`가 잔차 합을 감쌀지 분기 입력을 감쌀지만 전환합니다:

<!--en:45f2a54f-->
학습 전 $L$-블록 스택은 결정론적 무작위 함수이므로, 초기화 시점($t = 0$)에서 두 배치가 신호 분산, 토큰 간 다양성, 그레이디언트를 어떻게 전파하는지 직접 측정할 수 있습니다.

<!--en:8041dbf5-->
::: {.slide title="사후 정규화가 깊이에 따라 토큰들을 하나로 압축하는 이유"}

<!--en:7b76940e-->
[토큰 붕괴 메커니즘]{.kicker}

<!--en:6d16f412-->
- 각 토큰 벡터 $\mathbf{x}_i = \boldsymbol{\mu} + \boldsymbol{\delta}_i$ 를 시퀀스 평균 $\boldsymbol{\mu} = \frac{1}{n}\sum_j \mathbf{x}_j$ 와 토큰 고유 편차 $\boldsymbol{\delta}_i$ 로 분해합니다.

<!--en:b1fd1ba4-->
- **무작위 어텐션의 $\boldsymbol{\mu}$ 증폭:** 균등한 초기 가중치는 모든 토큰에 $\mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$ 를 더하는 반면 편차 $\boldsymbol{\delta}_i$ 들은 서로 상쇄됩니다.

<!--en:517d8b6d-->
- **사후 정규화의 하향 재스케일링:** 모든 토큰을 같은 인수로 나누면 스트림 길이는 복원되지만 매 층마다 $\boldsymbol{\mu}$ 대비 $\boldsymbol{\delta}_i$ 가 수축합니다(`LayerNorm`은 토큰이 아니라 *채널*을 중심화함).

<!--en:c5b14f15-->
::: {.slide title="토큰 붕괴의 지수적 감쇠율 예측하기"}

<!--en:de057a66-->
[수학적 유도]{.kicker}

<!--en:ee777553-->
- 공통 에너지 대 토큰 고유 에너지 비율을 $\rho = n\|\boldsymbol{\mu}\|^2 / \sum_{i=1}^n \|\boldsymbol{\delta}_i\|^2$ 라 두면 상대적 토큰 산포는 $s = (1 + \rho)^{-1/2}$ 입니다.

<!--en:8ba6b756-->
- 투영당 분산 이득이 $g^2 = d\sigma^2$ 일 때 각 사후 정규화 블록은 $\rho \mapsto (1 + g^4)\rho$ 로 증폭시킵니다:
  $$s_k \approx \left(1 + \frac{(1 + g^4)^k}{63}\right)^{-1/2}$$

<!--en:f722f38b-->
::: {.slide title="해석적 법칙과 정확히 일치하는 실측 토큰 산포"}

<!--en:63718f6d-->
[실험적 검증]{.kicker}

<!--en:0a5054d9-->
- **사후 정규화 + Xavier(`C0`):** 토큰 산포가 깊이에 따라 지수적으로 감쇠하여 32번 블록에서 $\sim 10^{-4}$ 까지 떨어집니다(`GELU`의 양의 평균이 FFN에서도 작은 공유 벡터를 더하므로 어텐션만 고려한 점선보다 약간 아래에 위치함).

<!--en:c1be2f73-->
- **사후 정규화 + $\mathcal{N}(0, 0.02^2)$(`C2`):** 작은 가중치가 $g^4 \approx 0.01$ 을 유지하여 폭 $d = 256$ 의 32개 층 전체에서 토큰 산포를 $0.97$ 로 지켜냅니다.

<!--en:f14628e7-->
- **사전 정규화 + Xavier(`C1`):** 큰 Xavier 가중치($g = 1$)에서도 사전 정규화는 지수적 붕괴 없이 상당한 토큰 다양성($s_{32} \approx 0.37$)을 보존합니다.

<!--en:0c156638-->
::: {.slide title="주의: 고정 가중치 스케일 0.02는 모델 폭에 비례해 커짐"}

<!--en:af5b852a-->
[폭 스케일링 함정]{.kicker}

<!--en:131ee3a1-->
- 성분 분산이 $\sigma^2 = 0.02^2$ 으로 고정된 $\mathbf{W} \in \mathbb{R}^{d \times d}$ 에서 투영당 분산 이득은 폭 $d$ 에 선형 비례해 커집니다:
  $$g^2 = d \sigma^2 = 0.0004\,d$$

<!--en:42e34be6-->
- 고정된 $\sigma = 0.02$ 는 $d \ll 2{,}500$ 일 때만 작은 값입니다. 최전선 모델 폭($d = 4{,}096$)에서는 $g^2 = 1.64 > 1$ 이 되어 사후 정규화 스택이 Xavier보다도 더 빠르게 붕괴합니다.

<!--en:ab1747ed-->
::: {.slide title="쿼리와 키 그레이디언트를 고갈시키는 토큰 붕괴"}

<!--en:f410a91e-->
[역방향 신호 전파]{.kicker}

<!--en:a02928ae-->
- **상위 층에서의 $\mathbf{W}_q, \mathbf{W}_k$ 그레이디언트 소실:** 32번 블록에 들어오는 토큰 $\mathbf{x}_1, \dots, \mathbf{x}_n$ 이 거의 동일하면 $\mathbf{W}_q$ 나 $\mathbf{W}_k$ 를 섭동시켜도 모든 어텐션 점수가 똑같이 이동하여 소프트맥스 가중 평균이 변하지 않습니다($\|\nabla_{\mathbf{W}_q^{(32)}} \mathcal{L}\|_F \sim 10^{-9}$).

<!--en:96c2d2a6-->
- **역방향 감쇠가 아님:** 사후 정규화의 $\mathbf{W}_q$ 그레이디언트는 1번 블록에서 가장 크고($\sim 10^{-2}$) 토큰 산포의 제곱에 비례해 줄어들며, 32번 블록의 $\mathbf{W}_v$ 와 $\mathbf{W}_o$ 그레이디언트는 사전 정규화와 같은 자릿수를 유지합니다. **사전 정규화**(`C1`)는 32개 블록에 걸쳐 6자릿수 이상이 아닌 약 30배만 감소합니다.

<!--en:887544c3-->
::: {.slide title="사전 정규화의 풀어 쓴 스트림과 1/√(2L) 잔차 스케일링"}

<!--en:ee2de8be-->
[사전 정규화 분산 제어]{.kicker}

<!--en:88fa45c7-->
- $L$ 개 사전 정규화 블록을 풀어 쓰면 끊김 없는 항등 고속도로가 드러납니다:
  $$\mathbf{X}^{(L)} = \mathbf{X}^{(0)} + \sum_{\ell=1}^{L} \bigl(\mathrm{Attn}_\ell(\mathrm{Norm}(\mathbf{X}^{(\ell-1)})) + \mathrm{FFN}_\ell(\mathrm{Norm}(\mathbf{H}^{(\ell)}))\bigr)$$

<!--en:d265f579-->
- **GPT-2의 $1/\sqrt{2L}$ 스케일링 규칙:** 블록당 두 잔차 쓰기 행렬(`W_o`, `W_2`)의 초기 표준 편차를 $1/\sqrt{2L}$ 배로 줄이면 임의의 깊이 $L$ 에서 누적 스트림 분산 $\sum_{m=1}^{2L} \frac{\sigma^2}{2L} = \sigma^2 = O(1)$ 이 유지됩니다.

<!--en:6bdb215e-->
::: {.slide title="RMSNorm: 속도를 위해 평균 중심화 생략하기"}

<!--en:d25cce71-->
[정규화 형태]{.kicker}

<!--en:2925b450-->
Zhang & Sennrich (2019)는 `LayerNorm`의 안정성이 채널 평균 $\mu = \frac{1}{d}\sum_j x_j$ 를 중심화하는 데서가 아니라 제곱평균제곱근(RMS) 크기를 유계로 잡는 데서 비롯됨을 보였습니다:

<!--en:10844088-->
**스케일 불변성 대 이동 불변성:** 두 정규화(노름) 모두 양수 재스케일링($\mathbf{x} \mapsto 3\mathbf{x}$)에는 불변인 반면, 상수 이동($\mathbf{x} \mapsto \mathbf{x} + 10$)은 `RMSNorm`을 변화시키지만 `LayerNorm`은 그대로 둡니다. $\mu$ 와 $\boldsymbol{\beta}$ 를 생략하면 토큰당 HBM 리덕션 패스 한 번을 절약합니다.

<!--en:36fa3566-->
::: {.slide title="로짓을 유계로 묶는 쿼리–키 정규화(QK-Norm)"}

<!--en:0821ecab-->
[어텐션 안정성]{.kicker}

<!--en:f7c75717-->
- **로짓의 이차 폭주:** 학습 중 $\mathbf{W}_q$ 와 $\mathbf{W}_k$ 의 스펙트럼 노름이 $\lambda$ 배 커지면 어텐션 로짓 $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ 는 **$\lambda^2$ 배**로 커져 소프트맥스를 포화시킵니다.

<!--en:0d385a2e-->
- **헤드별 `QK-Norm`:** 쿼리와 키에 폭 $d_h$ 의 `RMSNorm`을 적용하면 $\|\hat{\mathbf{q}}_i\|_2 = \|\hat{\mathbf{k}}_j\|_2 = \sqrt{d_h}$ 가 강제되어 엄격한 코시–슈바르츠 상한이 성립합니다:
  $$\frac{|\hat{\mathbf{q}}_i^\top \hat{\mathbf{k}}_j|}{\sqrt{d_h}} \le \sqrt{d_h}$$

<!--en:71030f11-->
::: {.slide title="QK-Norm 하에서의 로짓 및 엔트로피 불변성 실험"}

<!--en:7a0e5db5-->
[QK-Norm 검증]{.kicker}

<!--en:18b06421-->
무작위 토큰 $n = 64$ 개($d_h = 64$, 균등 엔트로피 $\ln 64 \approx 4.16$ nats)에서 $\mathbf{W}_q$ 와 $\mathbf{W}_k$ 를 $\lambda \in \{1, 4, 16\}$ 배로 키우며 소프트맥스 붕괴와 `QK-Norm`의 복원 효과를 확인합니다:

<!--en:1175030b-->
::: {.slide title="로짓 산포와 엔트로피를 일정하게 유지하는 QK-Norm"}

<!--en:7a0e5db5-2-->
[QK-Norm 검증]{.kicker}

<!--en:df5cff3c-->
`QK-Norm`이 없으면 가중치가 $16\times$ 커질 때 로짓 표준 편차가 $16^2 = 256\times$ 로 치솟고 어텐션 엔트로피가 $\approx 0.01\text{--}0.03$ nats(원-핫)로 붕괴합니다. 반면 `QK-Norm`을 켜면 로짓 산포($\approx 1.0$)와 엔트로피($\approx 3.7$)가 완전히 불변으로 유지됩니다.

<!--en:ef75e1ef-->
::: {.slide title="키–값 메모리로서의 피드포워드 신경망"}

<!--en:d1fa7d93-->
[채널 혼합]{.kicker}

<!--en:30ec0071-->
- 2층 FFN을 $\mathbf{W}_1$ 의 열벡터 $\mathbf{w}_{1,j} \in \mathbb{R}^d$ 와 $\mathbf{W}_2$ 의 행벡터 $\mathbf{w}_{2,j} \in \mathbb{R}^d$ 로 풀어 쓰면 내용 기반 주소 지정 메모리 뱅크가 드러납니다(Geva et al., 2021):
  $$\mathrm{FFN}_{\mathrm{GELU}}(\mathbf{x}) = \sum_{j=1}^{4d} \mathrm{GELU}(\mathbf{x}^\top \mathbf{w}_{1,j})\, \mathbf{w}_{2,j}$$

<!--en:62aa7037-->
- **지배적인 매개변수 비중:** 두 개의 $d \times 4d$ 행렬이 $8d^2$ 개 매개변수를 보유합니다(GPT-2 Small 기준 블록당 $3{,}072$ 개 검출기 슬롯).

<!--en:c3d7788e-->
::: {.slide title="GELU MLP에서 게이트형 SwiGLU 신경망으로"}

<!--en:05e292cd-->
[게이트형 피드포워드 신경망]{.kicker}

<!--en:0e6886c9-->
- 현대 트랜스포머는 2행렬 `GELU` MLP를 편향 없는 게이트형 **`SwiGLU`** 신경망으로 대체합니다(Shazeer, 2020):
  $$\mathrm{FFN}_{\mathrm{SwiGLU}}(\mathbf{x}) = \bigl(\mathrm{SiLU}(\mathbf{x}\mathbf{W}_g) \odot (\mathbf{x}\mathbf{W}_1)\bigr)\mathbf{W}_2$$

<!--en:091bf24c-->
- **$8d^2$ 예산 맞추기:** 은닉 폭을 $4d$ 에서 $d_{\text{ff}} = \operatorname{round}(\frac{8}{3}d)$ 로 줄이면 3행렬 매개변수 수가 $3 \times d \times \frac{8}{3}d = 8d^2$ 으로 동일하게 유지됩니다.

<!--en:37fb06bc-->
::: {.slide title="매개변수 수를 맞춘 단일 클래스의 두 FFN 변형"}

<!--en:12e5b97f-->
[FeedForward 구현]{.kicker}

<!--en:aea5dd9f-->
`FeedForward` 모듈은 정확히 동일한 $8d^2$ 매개변수 및 FLOP 예산에서 $4d$ `GELU` MLP와 $\frac{8}{3}d$ `SwiGLU` 신경망 사이를 깔끔하게 전환합니다:

<!--en:9ff50588-->
$d = 256$ 일 때 `act='gelu'`는 $2 \times 256 \times 1024 = 524{,}288$ 개 매개변수를 사용하고, `act='swiglu'`는 $3 \times 256 \times 683 = 524{,}544$ 개 매개변수를 사용합니다($\frac{8}{3}\cdot 256 = 682.67 \to 683$ 반올림으로 인해 $8.004\,d^2$).

<!--en:61b15b2f-->
::: {.slide title="하나로 통합된 설정 가능 TransformerBlock과 매개변수 집계"}

<!--en:3deca60b-->
[통합 블록 및 매개변수 집계]{.kicker}

<!--en:a4a7966c-->
`TransformerBlock`은 `norm`(`'rms'` 또는 `'layer'`), `act`(`'swiglu'` 또는 `'gelu'`), `pre_norm`, `bias`, 교체형 `attn_factory` / `ffn_factory` 훅을 하나로 통합하며 항상 약 $\approx 12d^2$ 개의 매개변수를 보유합니다:

<!--en:c0bba112-->
**$12d^2$ 어림 규칙:** $H_{\text{kv}} = H$ 인 모든 밀집 블록에서 멀티헤드 어텐션은 **$4d^2$**개 매개변수($\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$)를, FFN은 **$8d^2$**개 매개변수를 보유하여 층당 합계 **$12d^2$**개가 됩니다(GPT-2의 $d = 768$ 기준 블록당 $7.08\text{M}$).

<!--en:f4f3c16f-->
::: {.slide title="개념 점검: 트랜스포머 블록 설계하기"}

<!--en:929b7671-->
[개념 점검]{.kicker}

<!--en:38a668a3-->
다음 세 가지 설계 질문을 직접 계산해 보십시오:

<!--en:361209a4-->
1. **불공정한 절제 실험 함정:** 어떤 연구자가 $d = 768$ 에서 $4d$ `GELU` FFN을 `SwiGLU` FFN으로 바꾸면서 은닉 폭을 $4d = 3{,}072$ 에서 $\frac{8}{3}d = 2{,}048$ 로 줄이는 것을 잊었습니다. 블록당 몇 개의 추가 매개변수를 실수로 더한 셈입니까?

<!--en:7a60198c-->
2. **`QK-Norm` 스케일링:** `QK-Norm`이 없을 때 $\mathbf{W}_q$ 와 $\mathbf{W}_k$ 에 $\lambda = 8$ 을 곱하면 어텐션 로짓 표준 편차는 몇 배가 됩니까? `QK-Norm`이 있을 때는 몇 배입니까?

<!--en:77c416a9-->
3. **깊이 스케일링:** 32-블록 사전 정규화 모델에서 GPT-2는 $\mathbf{W}_o$ 와 $\mathbf{W}_2$ 의 초기 표준 편차를 어떤 인수로 스케일링합니까?

<!--en:557b98b6-->
**정답:**

<!--en:ca381658-->
1. **블록당 $+4d^2 \approx 2.36\text{M}$ 개 추가 매개변수**($12d^2 = 7.08\text{M}$ 대 $8d^2 = 4.72\text{M}$, FFN 크기 $50\%$ 증가)가 더해져 아키텍처 품질과 모델 용량이 뒤섞입니다.

<!--en:fb855a40-->
2. `QK-Norm`이 없으면 **$\lambda^2 = 64\times$**(소프트맥스를 원-핫으로 몰아감), `QK-Norm`이 있으면 **$1\times$**(불변)입니다.

<!--en:8bcfa971-->
3. **$1 / \sqrt{2L} = 1 / \sqrt{64} = 1/8 = 0.125$**배로 스케일링하여 총 $2L = 64$ 개 잔차 분기의 분산 합을 $O(1)$ 로 유지합니다.

<!--en:94e38d41-->
::: {.slide title="요약: 트랜스포머 블록의 구조와 안정성"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:315df129-->
- **토큰 혼합($4d^2$) + 채널 혼합($8d^2$):** 멀티헤드 어텐션과 `SwiGLU` FFN($d_{\text{ff}} = \frac{8}{3}d$)이 합쳐져 블록당 $12d^2$ 개 매개변수를 이룹니다.

<!--en:ad760aa0-->
- **사전 정규화 + $1/\sqrt{2L}$ 출력 스케일링:** 그레이디언트 항등 고속도로를 보존하면서 깊이 $L$ 전반에 걸쳐 누적 스트림 분산을 $O(1)$ 로 유지합니다.

<!--en:19742837-->
- **`RMSNorm` & `QK-Norm`:** 빠른 스케일 정규화와 코시–슈바르츠 로짓 상한($\le \sqrt{d_h}$)을 제공합니다.
