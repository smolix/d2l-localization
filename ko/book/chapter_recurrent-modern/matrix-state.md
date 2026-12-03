<!--en:17f19eff-->
# 행렬 상태 순환

<!--en:1408ca56-->
:numref:`sec_mamba` 의 선택적 상태 공간 모델은 무엇을 얼마나 오래 유지할지를 토큰마다 결정하지만, 고정 크기 상태가 서로 다른 연상 관계를 몇 개나 저장하고 인출할 수 있는지는 아직 묻지 않았습니다. 언어 모델링의 상당 부분은 *연상 회상*(associative recall)을 요구합니다. 즉 키를 값에 바인딩(`rate = 0.05` 또는 *"Mira is the ship's engineer"*)해 두었다가 수백 토큰 뒤에 그 키가 다시 나타나면 값을 인출하는 작업입니다. 트랜스포머는 과거의 모든 키와 값을 계속 커지는 KV 캐시에 보관하고 쿼리를 그 전체와 비교함으로써 연상 회상을 해결합니다. 고정 크기의 순환 상태도 키–값 쌍을 저장하고 인출할 수 있을까요? 그리고 그 용량은 상태 크기에 따라 어떻게 스케일링될까요?

<!--en:7f17cf58-->
가능합니다. 상태가 외적 $\mathbf{v}_t \mathbf{k}_t^\top$ 을 더해 갱신되고 행렬-벡터 곱 $\mathbf{S}_t \mathbf{q}_t$ 로 질의되는 *행렬* $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ 일 때 그렇게 됩니다. 사실 앞서 이미 이 구조의 두 가지 사례를 만났습니다. 비정규화 선형 어텐션(:numref:`sec_windowed-linear-attention`)과 Mamba의 $H \times N$ 채널-상태 행렬(:numref:`sec_mamba`)입니다. 아래에서는 외적 행렬 메모리의 정확한 인출 오차 및 용량 스케일링 법칙을 유도하고, 오래된 쌍을 잊기 위한 입력 의존적 스칼라 감쇠를 추가하며, 감쇠 행렬 순환과 인과적으로 마스킹된 선형 어텐션 사이의 *상태 공간 쌍대성*(state space duality)을 정립한 뒤, 하드웨어 효율적인 청크 단위 학습 알고리즘(`chunked_linear_attention`)을 구현하고, 학습된 `GatedLinearAttention` 층들이 다중 쿼리 연상 회상에서 이론적 용량 법칙을 따르는지 검증합니다.

<!--en:0c392e24-->
## 연상 메모리

<!--en:73238bd4-->
### 쌍의 쓰기와 읽기

<!--en:54eae992-->
가장 단순한 연상 메모리는 외적들을 더하여 쌍을 저장합니다. $\mathbb{R}^2$ 에서의 간단한 예로, 직교 단위 키 $\mathbf{k}_1 = (1, 0)^\top$ 와 $\mathbf{k}_2 = (0, 1)^\top$ 를 스칼라 값 $v_1 = 3$ 과 $v_2 = 5$ 에 바인딩하여 행벡터 $\mathbf{S} = v_1 \mathbf{k}_1^\top + v_2 \mathbf{k}_2^\top = (3, 5)$ 에 저장해 봅시다. 어느 키를 곱하든 오차 없이 원래 값을 인출합니다($\mathbf{S}\mathbf{k}_1 = 3$, $\mathbf{S}\mathbf{k}_2 = 5$). 그러나 $v_3 = 7$ 을 가진 세 번째 쌍 $\mathbf{k}_3 = (1, 1)^\top / \sqrt{2}$ 를 추가하는 순간 $\mathbf{k}_3$ 가 $\mathbf{k}_1$, $\mathbf{k}_2$ 와 겹치면서 $\mathbf{S}$ 는 $(3 + 7/\sqrt{2}, 5 + 7/\sqrt{2}) \approx (7.95, 9.95)$ 가 되고, $\mathbf{k}_1$ 을 질의하면 $3$ 대신 $7.95$ 가 반환됩니다. 2차원 키 공간은 누화(cross-talk) 없이 최대 두 개의 직교 키만 담을 수 있습니다.

<!--en:d9f524c8-->
일반적으로 키 벡터 $\mathbf{k}_t \in \mathbb{R}^{d_k}$, 값 벡터 $\mathbf{v}_t \in \mathbb{R}^{d_v}$, 쿼리 벡터 $\mathbf{q}_t \in \mathbb{R}^{d_k}$ 에 대해 상태는 매 스텝 다음 식에 따라 갱신되고 판독되는 행렬 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ 입니다:

<!--en:47fc06ed-->
각 쓰기는 방향 $\mathbf{k}_t$ 를 $\mathbf{v}_t$ 로 매핑하는 랭크-1 행렬 $\mathbf{v}_t \mathbf{k}_t^\top$ 을 더하며, 여기서 $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$ 는 토큰 표현의 학습된 선형 투영입니다.

<!--en:c9c1690f-->
### 선형 어텐션

<!--en:22ff05d5-->
$\mathbf{S}_0 = \mathbf{0}$ 에서 시작해 :eqref:`eq_ms-recurrence` 의 식을 펼치면 가산 행렬 순환이 비정규화 인과적 선형 어텐션(:numref:`sec_windowed-linear-attention`, :citet:`Katharopoulos.Vyas.Pappas.ea.2020`)을 계산한다는 사실이 드러납니다:

<!--en:6090a26e-->
오른쪽부터 묶어 계산하면 각 출력 $\mathbf{y}_t$ 는 내적 유사도 $\mathbf{k}_s^\top \mathbf{q}_t$ 를 가중치로 삼아 과거의 모든 값 $\mathbf{v}_s$ 를 합산하며, 왼쪽부터 묶어 계산하면 외적들의 합이 고정 크기 순환 상태 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ 에 담겨 앞으로 전달됩니다.

<!--en:08d441d6-->
### 간섭

<!--en:bec15793-->
누화가 신호를 압도하기 전까지 $\mathbf{S} = \sum_{i=1}^n \mathbf{v}_i \mathbf{k}_i^\top$ 에는 몇 개의 쌍을 저장할 수 있을까요? 저장된 단위 키 $\mathbf{k}_j$($\|\mathbf{k}_j\| = 1$)로 질의하면 표적 값과 나머지 $n - 1$ 개 쌍의 간섭(interference)이 분리됩니다:

<!--en:59a81a77-->
오차가 정확히 0인 판독을 위해서는 서로 직교하는 키들이 필요하며, $\mathbb{R}^{d_k}$ 공간은 그러한 키를 최대 $d_k$ 개까지만 허용합니다. 무작위 단위 키들의 경우에는 기대 간섭 크기를 정확히 계산할 수 있습니다.

<!--en:85b1d5a3-->
**명제.** $\mathbf{k}_1, \ldots, \mathbf{k}_n$ 이 $\mathbb{R}^{d_k}$ 의 단위 구면 위에서 독립이고 균등하게 분포하며, $\mathbf{v}_1, \ldots, \mathbf{v}_n \in \mathbb{R}^{d_v}$ 가 키들과 독립적으로 선택된 단위 벡터들이라 하자. 그러면 저장된 모든 키에서의 기대 제곱 인출 오차는 다음과 같다:

<!--en:e5f1234f-->
**증명.** $\sum_{i \neq j} (\mathbf{k}_i^\top \mathbf{k}_j)\mathbf{v}_i$ 의 제곱 노름을 전개하면, $\mathbf{k}_j$ 가 주어졌을 때 $\mathbf{k}_i^\top \mathbf{k}_j$ 와 $\mathbf{k}_l^\top \mathbf{k}_j$ 는 평균이 0이고 서로 독립이므로 $i \neq l$ 인 교차항들은 기댓값에서 모두 사라진다. $\|\mathbf{v}_i\|^2 = 1$ 이므로 $n - 1$ 개의 대각항 $\mathbb{E}[(\mathbf{k}_i^\top \mathbf{k}_j)^2]$ 만 남는다. $\mathbb{R}^{d_k}$ 단위 구면의 회전 대칭성에 의해 $\mathbf{k}_i$ 의 각 좌표는 제곱 기댓값이 $1/d_k$ 이므로 $\mathbb{E}[(\mathbf{k}_i^\top \mathbf{k}_j)^2] = 1/d_k$ 이다. 간섭을 일으키는 $n - 1$ 개 쌍에 대해 합산하면 $(n - 1)/d_k$ 를 얻는다. $\blacksquare$

<!--en:fde9db7b-->
인출 오차가 쌍이 *언제* 기록되었는지가 아니라 부하 비율 $(n - 1)/d_k$ 에만 의존한다는 점에 주목하십시오. 가산 메모리는 노화(aging)가 아니라 과밀(crowding) 때문에 쌍을 잃어버립니다.

<!--en:696b0e5a-->
NumPy에서 :eqref:`eq_ms-capacity-law` 의 법칙을 실험적으로 검증하기 위해 `matrix_memory`는 단위 키와 코드북 값으로 이루어진 $n$ 개의 쌍을 $\mathbf{S} = \sum_{i=1}^n \mathbf{v}_i \mathbf{k}_i^\top$ 에 기록하고(선택적 공유 방향 상관관계 $\rho$ 포함), 256-벡터 단위 코드북에서의 평균 제곱 인출 오차와 최근접 이웃 회상률을 함께 반환합니다:

<!--en:65fd7061-->
독립 무작위 키($d_k \in \{32, 64, 128\}, \rho = 0$)와 상관된 키($d_k = 64, \rho = 0.5$)에 대해 쌍 부하 $n \in \{8, 16, \ldots, 512\}$ 에 걸쳐 `matrix_memory`를 평가하고, 제곱 읽기 오차를 이론 직선 $(n - 1)/d_k$ 위에 겹쳐 그립니다:

<!--en:c49f4300-->
플롯과 표에서 두 가지 특성이 뚜렷이 드러납니다:

<!--en:21174fba-->
1. **회상 용량은 전체 상태 원소 수 $d_k d_v$ 에 비례함:** 제곱 오차 곡선들은 정확히 $(n - 1)/d_k$ 직선 위에 놓입니다. 그럼에도 총 제곱 오차가 $\approx 1$(단위 신호 $\|\mathbf{v}_j\|^2 = 1$ 과 같은 크기)에 이르는 $n = d_k = d_v = 64$ 에서 최근접 이웃 회상률은 여전히 $1.00$($n = 128$ 에서도 $96\%$)입니다. 왜 그럴까요? 간섭 벡터가 $d_v$ 개의 모든 값 차원에 등방적으로(isotropically) 퍼져 있어서, 임의의 단일 후보 코드북 벡터 위로 사영된 성분의 분산은 $\approx n / (d_k d_v)$ 에 불과하기 때문입니다. $d_v = d_k$ 일 때 $d_k$ 를 두 배로 키우면 상태 원소 수 $d_k d_v$ 가 네 배로 늘어나고 동일한 정확도에서 회상되는 쌍의 개수 역시 네 배로 늘어납니다($d_k = 32$ 일 때 $n = 32$ 및 $d_k = 64$ 일 때 $n = 128$ 에서 $96\%$, $d_k = 128$ 일 때 $n = 512$ 에서 $94\%$. :exref:`ex_ms-value-width` 에서는 $d_k$ 와 $d_v$ 를 독립적으로 변화시킵니다).

<!--en:af16c627-->
2. **키 상관관계는 줄일 수 없는 오차 하한을 만듦:** 키들이 가중치 $\rho$ 로 공통 방향을 공유하면 쌍별 키 중첩이 평균 $\approx \rho^2$ 이 되어 평균이 0인 값들에 대해 다음 기대 제곱 오차를 낳습니다:

   $$
   \mathbb{E}\,\big\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\big\|^2 \approx
   (n - 1)\Big(\rho^4 + \frac{(1 - \rho^2)^2}{d_k}\Big)
   $$

   (유한 코드북 표본 평균에서 비롯되는 $n$ 에 대한 이차항이 추가로 붙으며, 이에 대해서는 :exref:`ex_ms-correlated-keys` 참조). $\rho^4$ 항은 $d_k$ 를 키워도 줄어들지 않으므로 상관된 키($\rho = 0.5$)는 $n = d_k = 64$ 에서의 회상률을 $1.00$ 에서 $0.49$ 로 반토막 냅니다.

<!--en:f74a1750-->
## 감쇠

<!--en:707cfc85-->
### 오래된 쌍 잊기

<!--en:fa3dd979-->
감쇠가 없으면 한 번 기록된 모든 쌍이 온전한 가중치로 $\mathbf{S}_t$ 에 영구히 남으므로 시퀀스 길이에 따라 간섭이 끝없이 커집니다. 매 쓰기 직전에 상태에 스칼라 감쇠 $a_t \in (0, 1)$ 을 곱하면 오래된 쌍들이 서서히 옅어집니다:

<!--en:8c2f15ff-->
일정한 감쇠 $a$ 에서 $\ell$ 스텝 전에 기록된 쌍은 가중치 $a^\ell$ 을 갖습니다. 가중치들의 합은 $1/(1 - a)$(유효 윈도 크기 $1/(1 - a)$ 개 쌍)이고, 간섭 분산에 들어가는 제곱 가중치들의 합은 $1/(1 - a^2)$ 이므로 전체 시퀀스 길이와 무관하게 정상 상태(steady-state) 기대 간섭이 $1 / ((1 - a^2) d_k)$ 이하로 유계됩니다(:exref:`ex_ms-sliding-window` 참조). 입력 토큰으로부터 $a_t$ 를 계산하면 각 헤드가 한 구간 동안 상태를 유지하다가 주제나 절의 경계에서 비워 버릴 수 있습니다. (관련 변형들로 RetNet :cite:`Sun.Dong.Huang.ea.2023` 은 헤드별 고정 감쇠를, Mamba-2 :cite:`Dao.Gu.2024` 는 헤드별 입력 의존적 스칼라 감쇠를, 게이트형 선형 어텐션(GLA) :cite:`Yang.Wang.Shen.ea.2024` 은 키 좌표별 벡터 감쇠 $\mathbf{S}_{t-1}\textrm{diag}(\boldsymbol{\alpha}_t)$ 를 사용하며, 여기서는 헤드당 하나의 입력 의존적 스칼라 감쇠를 사용합니다.)

<!--en:f49f0942-->
### 행렬 메모리로서의 선택적 상태 공간 모델

<!--en:524ea3a2-->
Mamba 선택적 SSM(:numref:`sec_mamba`, 스킵 연결 $D_c x_{t,c}$ 생략)의 $H$ 개 채널 상태 $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$ 을 행렬 $\mathbf{S}_t \in \mathbb{R}^{H \times N}$ 의 행들로 쌓으면, Mamba 자체가 이미 감쇠 행렬 상태 순환임이 드러납니다:

<!--en:1f0370bd-->
:eqref:`eq_ms-decay` 의 항들과 대조해 보면 값 벡터는 $\mathbf{v}_t = \boldsymbol{\Delta}_t \odot \mathbf{x}_t \in \mathbb{R}^H$, 키 벡터는 $\mathbf{k}_t = \mathbf{B}_t \in \mathbb{R}^N$, 쿼리 벡터는 $\mathbf{q}_t = \mathbf{C}_t \in \mathbb{R}^N$ 입니다. 유일한 차이는 Mamba의 감쇠 행렬 $\mathbf{E}_t \in \mathbb{R}^{H \times N}$ 이 채널과 상태 양쪽 모두에 따라 달라진다는 점인데, $\mathbf{E}_t$ 를 헤드당 단일 스칼라 $a_t$ 로 제한하면 Mamba-2 :cite:`Dao.Gu.2024` 가 얻어지며(:exref:`ex_ms-mamba` 참조) 아래의 행렬 곱셈 쌍대 형태가 열립니다.

<!--en:1d563f52-->
## 쌍대 형태

<!--en:7bab332e-->
### 감쇠를 포함해 펼치기

<!--en:e662ade6-->
$\mathbf{S}_0 = \mathbf{0}$ 에서 시작해 :eqref:`eq_ms-decay` 의 점화식을 펼치면 스텝 $s$ 에 기록된 쌍이 누적 감쇠 곱 $L_{ts} = a_{s+1} a_{s+2} \cdots a_t$ 만큼 감쇠된 채 스텝 $t \ge s$ 에 도달함을 알 수 있습니다:

<!--en:aebf667d-->
$\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t, \mathbf{y}_t$ 를 각각 $\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{Y}$ 의 행으로 쌓고 $s > t$ 에 대해 $L_{ts} = 0$ 으로 두면 다음 *쌍대 형태*(dual form)를 얻습니다:

<!--en:5922a188-->
:eqref:`eq_ms-semiseparable` 의 표현은 *학습된 입력 의존적 감쇠 마스크* $\mathbf{L}$ 을 갖춘 인과적 선형 어텐션이며, :citet:`Dao.Gu.2024` 의 연구에서는 이 대응 관계를 *상태 공간 쌍대성*(state space duality, SSD)이라 부릅니다. :eqref:`eq_ms-semiseparable` 의 식을 스텝별 점화식으로 평가하면 $O(T d_v d_k)$ 연산량과 $O(d_v d_k)$ 메모리가 들고, 전체 $T \times T$ 행렬 $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ 을 통해 평가하면 $O(T^2(d_k + d_v))$ 연산량과 $O(T^2)$ 메모리로 병렬 행렬 곱셈을 실행합니다. 순차 스텝별 점화식 `linear_attention_recurrent`부터 시작해 두 형태를 모두 명시적으로 작성해 봅시다:

<!--en:be53f146-->
다음으로 `decay_mask(log_a)`는 `linear_attention_dual`이 모든 위치에서 한꺼번에 $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$ 를 평가할 수 있도록 누적합을 이용해 하삼각 감쇠 행렬 $L_{ts} = \exp(\sum_{r=s+1}^t \log a_r)$ 을 구성합니다:

<!--en:5dbd7fcc-->
### 청크 단위 연산

<!--en:d5b3a7c5-->
두 순수 형태 중 어느 쪽도 GPU 학습에 이상적이지는 않습니다. 토큰 단위 순환은 $T$ 개의 자잘한 순차 스텝을 실행하고, 전체 쌍대 형태는 헤드마다 $T \times T$ 행렬을 실체화하기 때문입니다. *청킹*(chunking)은 시퀀스를 길이 $m$ 인 $T / m$ 개의 청크로 분할하여 두 방식의 장점만 취합니다(:numref:`fig_ms-semiseparable`). 청크를 가로지르는 모든 감쇠 $L_{ts}$ 는 (키가 속한 청크 끝까지의 감쇠) $\times$ (중간 청크들의 감쇠) $\times$ (쿼리가 속한 청크 시작부터의 감쇠)로 인수분해되므로 $\mathbf{L}$ 의 모든 비대각 블록은 랭크 $1$ 을 가지며, $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ 의 모든 비대각 블록은 랭크가 최대 $d_k$ 이어서 청크 경계 너머로 전달되는 $d_v \times d_k$ 상태 행렬 하나로 완전히 요약됩니다(:exref:`ex_ms-rank-one` 참조).

<!--en:3d0629df-->
![청크들로 분할된, 무작위 감쇠에 대한 :eqref:`eq_ms-semiseparable` 의 마스크 $\mathbf{L}$. 대각 블록(파란색 테두리)들은 병렬로 계산되는 작은 마스킹 어텐션 곱입니다. 대각선 아래의 모든 블록(주황색 테두리)은 $\mathbf{L}$ 에서 랭크 1, $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ 에서 최대 랭크 $d_k$ 를 가지며 청크에서 청크로 전달되는 상태(화살표)로 정확히 처리됩니다. 감쇠가 거듭될수록 음영이 옅어집니다.](../img/mdl-modernrnn-semiseparable.svg)

<!--en:676da4f0-->
각 청크 내부의 위치를 $1$ 부터 $m$ 까지 인덱싱하면 `chunked_linear_attention`은 세 개의 배치 단계로 진행됩니다:

<!--en:3047b8ac-->
1. **청크 내부 (대각 블록):** 각 길이-$m$ 청크 내부에서 $m \times m$ 감쇠 마스크를 사용해 :eqref:`eq_ms-semiseparable` 의 쌍대 형태를 병렬 평가합니다.

<!--en:924f9621-->
2. **청크 간 (청크 경계 상태):** $\gamma^{(c)} = a_1 \cdots a_m$ 을 청크 $c$ 의 총 감쇠라 합시다. 청크 $c$ 끝에서의 상태는 다음 청크 수준 선형 점화식을 만족하며,

   $$\mathbf{S}^{(c)} = \gamma^{(c)}\, \mathbf{S}^{(c-1)} + \sum_{t=1}^{m}
   L_{mt}\, \mathbf{v}_t \mathbf{k}_t^\top,$$

   이는 `d2l.linear_scan`을 통해 $T / m$ 개의 모든 청크에 걸쳐 $\lceil \log_2(T/m) \rceil$ 라운드로 평가됩니다.

<!--en:1260dfe1-->
3. **과거 상태 판독 (비대각 블록):** 청크 $c$ 의 각 위치 $t$ 에 $(a_1 \cdots a_t)\,\mathbf{S}^{(c-1)}\mathbf{q}_t$ 를 더합니다.

<!--en:f7c00f01-->
이제 거의 모든 FLOPs가 밀집 행렬 곱셈이 되며, 피크 작업 메모리는 $O(T^2)$ 에서 $O(Tm + (T/m) d_v d_k)$ 로 줄어듭니다.

<!--en:be75fd21-->
길이 $T = 512$ 인 시퀀스에서 순차 점화식, 전체 쌍대 형태, 그리고 청크 크기 $m \in \{16, 64, 256\}$ 에 걸친 청크 알고리즘이 float32 정밀도 내에서 일치하는지 확인해 봅시다.

<!--en:969fb426-->
모든 형태가 상대 오차 $\sim 10^{-6}$ 범위 내에서 일치합니다(:exref:`ex_ms-operations` 에서는 최적 청크 크기 $m$ 을 분석합니다).

<!--en:03ba5c53-->
## 게이트형 선형 어텐션 층

<!--en:2cdc020d-->
### 층 구조

<!--en:43fb5364-->
`GatedLinearAttention`은 멀티헤드 청크 선형 어텐션을 시퀀스 믹서로 감쌉니다. 각 헤드 $h$ 에 대해 입력 의존적 스칼라 감쇠 $a_{t,h} = \sigma(\mathbf{w}_h^\top \mathbf{x}_t + b_h)$ 를 계산하며, 초기 시간 스케일 $\tau_h$($a_{t,h} \approx e^{-1/\tau_h}$)가 헤드들에 걸쳐 $[4, 256]$ 스텝을 로그 균등하게 포괄하도록 `init_decays`로 편향을 초기화합니다.

<!--en:500c3b18-->
:numref:`sec_deltanet` 에서 블록의 나머지 코드를 중복 작성하지 않고 `GatedLinearAttention`을 상속해 Delta 규칙만 교체할 수 있도록 메모리 갱신을 `memory` 메서드로 분리합니다. `heads_to_batch`와 `batch_to_heads`는 헤드 축을 배치 축으로 접고 펴는 역할을 합니다.

<!--en:1743c351-->
순전파 과정은 다음과 같습니다(:numref:`fig_ms-gla-layer`):

<!--en:6024ab52-->
1. 너비-4 깊이별 인과적 합성곱과 SiLU가 인접 토큰들을 $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ 로 혼합하여, 단일 층 안에서도 위치 $t$ 의 값 토큰이 위치 $t - 1$ 의 키 토큰에 직접 바인딩될 수 있게 합니다(:numref:`sec_hybrids` 에서 이 합성곱의 절제 실험을 수행합니다).

<!--en:906fcbd5-->
2. (:eqref:`eq_ms-capacity-law` 의 설정과 일치하도록) 쿼리와 키를 단위 길이로 $\ell_2$-정규화합니다.

<!--en:69cd6401-->
3. 각 헤드의 판독값을 RMS 정규화한 뒤 $\textrm{SiLU}(\mathbf{W}_g \mathbf{x}_t)$ 로 게이팅하고 다시 너비 $d$ 로 투영합니다 :cite:`Yang.Wang.Shen.ea.2024`.

<!--en:a2fecba2-->
![게이트형 선형 어텐션 층. 하나의 투영과 짧은 인과적 합성곱이 모든 헤드의 쿼리, 키, 값을 만들고, 두 번째 투영이 각 헤드에 감쇠 $a_t$ 를 부여합니다. 행렬 메모리는 청크 단위로 계산되며, 판독값은 헤드별로 RMS 정규화된 뒤 입력에서 계산된 게이트와 곱해져 다시 너비 $d$ 로 투영됩니다.](../img/mdl-modernrnn-gla-layer.svg)

<!--en:a9dfdd80-->
### 연상 회상

<!--en:3520e417-->
학습된 신경망도 무작위 키에 대해 유도한 $O(d_k d_v)$ 용량 법칙에 따라 행렬 상태를 채울까요? 합성 *다중 쿼리 연상 회상*(multi-query associative recall) 벤치마크 :cite:`Arora.Eyuboglu.Timalsina.ea.2024` 로 이를 시험합니다. 각 시퀀스는 $n$ 개의 키–값 쌍(서로 다른 키 토큰 뒤에 4개 클래스에서 뽑은 값 토큰이 이어짐), 선택적 필러 토큰들, 그리고 마지막에 쿼리로서 무작위 순서로 다시 제시되는 $n$ 개의 모든 키로 구성됩니다. (키의 일부를 새 값으로 덮어쓰는 `num_rebound` 및 `gap` 옵션은 :numref:`sec_deltanet` 에서 사용합니다.)

<!--en:2313cf0b-->
4개의 쌍과 1개의 재바인딩 키를 가진 짧은 시퀀스 하나를 살펴봅시다(토큰 `0..3`은 값, `4..515`는 키, `516`은 필러):

<!--en:1110dfe7-->
쌍 부하 $n \in \{4, 8, 16, 32, 64\}$ 를 순환하며 코사인 웜업과 피크 학습률 $0.01$ 의 AdamW로 모델을 2,000스텝 학습한 뒤, 새로 생성한 1,024개 시퀀스에서 각 부하별 회상률을 평가하는 학습 하네스 `train_recall`을 저장합니다.

<!--en:d6b11775-->
모델 너비나 매개변수 수를 *바꾸지 않고* 행렬 상태 용량만 변화시키기 위해, `memory_model(num_heads)`에서 2블록 `SeqLM`의 너비를 $d = 32$ 로 고정하고 이를 차원 $e = d / h \in \{4, 8, 16\}$ 인 $h \in \{8, 4, 2\}$ 개의 헤드로 분할합니다:

<!--en:385f4e66-->
각 헤드가 $e \times e$ 상태 행렬을 유지하므로 총 매개변수 수는 거의 동일하게(약 $37{,}000$ 개) 유지되면서 층당 전체 상태 원소 수는 $h \cdot e^2 = d \cdot e \in \{128, 256, 512\}$ 로 스케일링됩니다. `train_recall`로 각 헤드 구성을 두 번씩 학습합니다:

<!--en:83e54df0-->
쌍의 개수 $n \in \{4, 8, 16, 32, 64\}$ 에 따른 평균 회상 정확도를 플롯과 표로 정리하면 인출 용량이 전체 상태 원소 수에 따라 어떻게 스케일링되는지 확인됩니다:

<!--en:18be78bc-->
세 구성 모두 4개 쌍을 해결하며($\ge 98\%$), 쌍 부하가 커질수록 회상률이 상태 원소 수에 직접 비례해 스케일링됩니다. 상태 용량을 128개 원소($8 \times 4^2$)에서 256개 원소($4 \times 8^2$)로 두 배 늘리면 주어진 정확도에서 회상되는 쌍의 수가 대략 두 배로 늘어나며(64개 쌍에서 $\sim 0.50$ 에서 $\sim 0.75$ 로 상승), 512개 원소($2 \times 16^2$)는 $\ge 16$ 인 모든 부하에서 128개 원소를 앞섭니다.

<!--en:25d350da-->
모든 가산 행렬 메모리에는 한 가지 구조적 결함이 남아 있습니다. $\mathbf{v}_t \mathbf{k}_t^\top$ 을 기록하는 동작은 $\mathbf{k}_t$ 아래에 이미 저장된 값에 단순히 *더하기만* 한다는 점입니다. 동일한 키가 두 번째로 새로운 값에 바인딩되면 그 키를 질의했을 때 이전 값과 새 값의 중첩이 반환됩니다. 메모리가 키의 값을 *덮어쓰도록* 가르치는 것이 바로 :numref:`sec_deltanet` 의 주제입니다.

<!--en:30ac03ff-->
## 요약

<!--en:a435fbad-->
행렬 값 상태 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ 는 외적 쓰기 $\mathbf{v}_t \mathbf{k}_t^\top$ 으로 키–값 쌍을 저장하고 선형 쿼리 $\mathbf{S}_t \mathbf{q}_t$ 로 이를 인출합니다. 시간축으로 펼치면 이 순환은 인과적 선형 어텐션이 되며, Mamba의 선택적 SSM은 키 $\mathbf{B}_t$ 와 쿼리 $\mathbf{C}_t$ 를 갖는 한 사례입니다. 무작위 단위 키 하에서 쌍별 누화는 $n$ 번의 쓰기 후 $(n - 1)/d_k$ 의 기대 제곱 인출 오차를 유발하는 반면, 최근접 이웃 회상 용량은 전체 상태 원소 수 $d_k d_v$ 에 비례해 스케일링됩니다. 헤드마다 입력 의존적 스칼라 감쇠 $a_t \in (0, 1)$ 을 추가하면 오래된 쌍들이 서서히 옅어지며 인과적으로 마스킹된 선형 어텐션 $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$ 와의 *상태 공간 쌍대성*이 성립합니다. 이 쌍대 형태를 청크 단위로 평가하면 $O(T)$ 메모리 안에서 병렬 청크 내부 행렬 곱셈과 청크 간 스캔이 결합됩니다. 고정 매개변수 수에서의 다중 쿼리 연상 회상 실험에서 `GatedLinearAttention` 층의 상태 원소 수를 두 배로 늘리면 회상할 수 있는 쌍의 수도 대략 두 배로 늘어나지만, 순수 가산 쓰기만으로는 여전히 이전에 바인딩된 키를 덮어쓸 수 없습니다.

<!--en:2294243a-->
## 연습 문제

<!--en:17cf6afe-->
1. **행렬 메모리로서의 Mamba**. $\mathbf{E}_t = \exp(\textrm{diag}(\boldsymbol{\Delta}_t)\, \boldsymbol{\Lambda})$ 에 대한 $\mathbf{S}_t = \mathbf{E}_t \odot \mathbf{S}_{t-1} + (\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\, \mathbf{B}_t^\top$ 형태에서 감쇠의 로그는 $c$ 번째 행이 스텝 크기 $\Delta_{t,c}$ 로 스케일링된 감쇠율 행렬입니다.
    1. $\boldsymbol{\Delta}_t$ 와 감쇠율 $\boldsymbol{\Lambda}$ 가 어떤 조건을 만족할 때 $\mathbf{E}_t$ 가 모든 원소가 1인 행렬의 스칼라 배가 되어 갱신이 :eqref:`eq_ms-decay` 의 형태를 갖게 됩니까? Mamba-2는 이 조건들 중 어느 것을 부과하며 무엇을 입력 의존적으로 남겨 둡니까?
    1. 이 절에 등장한 각 감쇠 형태(RetNet, Mamba-2, 게이트형 선형 어텐션, Mamba)에 대해 $d_v \times d_k$ 개 원소를 가진 단일 헤드의 감쇠를 결정하는 토큰당 입력 의존적 숫자의 개수를 세어 보십시오.
   :exlabel:`ex_ms-mamba`

<!--en:00d905e4-->
1. **랭크-1 블록**. $p_t = a_1 a_2 \cdots a_t$ 를 :eqref:`eq_ms-semiseparable` 에 등장하는 감쇠들의 누적곱이라 합시다.
    1. $p_t$ 를 이용해 $L_{ts}$ 를 표현하고, 모든 행 인덱스가 모든 열 인덱스 이상인 $\mathbf{L}$ 의 모든 부분행렬이 랭크 1을 가짐을 보이십시오.
    1. 이로부터 한 청크를 더 앞선 청크와 결합하는 $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ 의 모든 블록이 최대 $d_k$ 의 랭크를 가짐을 유도하십시오. `chunked_linear_attention`에서 그러한 블록의 쿼리 측 감쇠와 키 측 감쇠를 각각 어디에서 적용하는지 찾으십시오.
    1. 키 좌표별 감쇠 $\mathbf{S}_t = \mathbf{S}_{t-1} \textrm{diag}(\boldsymbol{\alpha}_t) + \mathbf{v}_t \mathbf{k}_t^\top$ 을 사용하면 단일 마스크 $\mathbf{L}$ 을 $\mathbf{Q}\mathbf{K}^\top$ 에 곱하는 형태로 쓸 수 없습니다. 쿼리 $t$ 와 키 $s$ 의 감쇠된 스코어를 쓰고, 두 청크를 결합하는 블록이 여전히 최대 $d_k$ 의 랭크를 가짐을 보이십시오.
   :exlabel:`ex_ms-rank-one`

<!--en:1b22bd61-->
1. **연산 횟수 세기**. 곱셈-덧셈(MAC) 한 번을 부동소수점 연산 두 번으로 세고, $d_k = d_v = d$ 로 둔 뒤 최고차항만 남기십시오.
    1. 길이 $T$, 청크 크기 $m$ 에서 순환 형태, 쌍대 형태, 청크 형태의 연산 횟수를 세어 보십시오. 청크 형태의 연산 횟수는 알고리즘의 세 부분으로 나누어 구하십시오.
    1. $m \le d$ 인 동안 청크 형태의 비용이 순환 형태의 작은 상수 배 이하임을 보이고, $T = 4096$, $d = 64$, $m = 256$ 에서 쌍대 형태 대비 청크 형태의 연산 횟수 비율을 계산하십시오.
    1. 스케줄의 실행 시간을 처리량 $P$ 로 나눈 연산 횟수에 순차 스텝당 고정 시간 $\tau$(순환 형태는 $T$ 스텝, 청크 형태는 $T/m$ 스텝)를 더한 값으로 모델링하십시오. 청크 실행 시간을 최소화하는 청크 크기를 구하고, $T = 4096$, $d = 64$, 초당 $P = 10^{13}$ 회 연산, $\tau = 5\,\mu\textrm{s}$ 에 대해 계산하십시오. 이 모델은 청크 형태가 순환 형태보다 몇 배 빠르다고 예측합니까?
   :exlabel:`ex_ms-operations`

<!--en:5f715f8d-->
1. **상관된 키**. ● `matrix_memory`에서 $\rho > 0$ 인 키들은 독립 무작위 단위 벡터 $\mathbf{g}_i$ 와 하나의 공유 단위 벡터 $\mathbf{c}$ 에 대해 $\sqrt{1-\rho^2}\, \mathbf{g}_i + \rho\, \mathbf{c}$ 를 정규화한 벡터들입니다. 본문의 공식은 서로 다른 두 키의 중첩을 평균 0, 분산 $(1-\rho^2)^2/d_k$ 인 독립 $\epsilon_{ij}$ 에 대해 $\rho^2 + \epsilon_{ij}$ 로 모델링하며 값들의 평균이 0이라고 가정합니다.
    1. `matrix_memory`의 값들은 무작위 벡터 256개로 이루어진 코드북에서 뽑히므로 그 평균 $\bar{\mathbf{v}}$ 가 정확히 0은 아닙니다. 이로 인해 기대 제곱 오차에 $(n-1)(n-2)\, \|\bar{\mathbf{v}}\|^2$ 에 비례하는 항이 추가됨을 보이고, 보완된 전체 예측치를 실측 오차들과 비교하십시오.
    1. 코드북을 중심화(평균을 뺀 뒤 각 원소를 다시 정규화)하고 곡선이 위로 휘어 오르던 현상이 사라지는지 확인하십시오.
    1. $d_k = 64$ 와 $d_k = 256$ 에서 $\rho \in \{0, 0.25, 0.5, 0.75\}$ 에 대해 오차와 회상률을 측정하십시오. 어떤 $\rho$ 값까지 더 넓은 키가 여전히 도움이 되며, 어디서부터 오차가 $(n-1) \rho^4$ 에 수렴합니까?
   :exlabel:`ex_ms-correlated-keys`

<!--en:711ec0c7-->
1. [code] **서로 다른 너비의 키와 값**. ● 코드북이 $\mathbb{R}^{d_v}$ 의 무작위 단위 벡터 256개를 담도록 `matrix_memory`에 별도의 값 너비 `d_v` 인자를 추가하십시오.
    1. $n/(d_k d_v) = 1/32$ 로 유지한 채 $(d_k, d_v) = (64, 64)$, $(256, 16)$, $(16, 256)$ 에서 회상률을 측정하십시오. 회상률이 곱 $d_k d_v$ 에만 의존합니까?
    1. 기대 제곱 읽기 오차는 $d_v$ 에 의존하지 않으므로 위 측정 결과를 설명할 수 없음을 보이십시오.
    1. 각 코드북 원소는 약 $n/256$ 개의 키 아래에 저장됩니다. 읽기 키와의 중첩들이 해당 코드북 원소 방향으로 약 $n/(256\, d_k)$ 분산의 성분을 더함을 보이고, 이를 이용해 어떤 형상에서 곱 법칙이 깨지는지 설명하십시오.
   :exlabel:`ex_ms-value-width`

<!--en:2c2e8660-->
1. [code] **슬라이딩 윈도로서의 감쇠**. ● 끝에서 $\ell$ 스텝 전에 기록된 쌍이 가중치 $a^\ell$ 로 최종 메모리에 들어가도록 `matrix_memory`에 상수 감쇠 $a$ 를 추가하십시오.
    1. $d_k = 64$, $n = 256$ 에서 $a \in \{1, 0.99, 0.95, 0.9\}$ 에 대해 가장 오래된 사분위 쌍들과 가장 최근 사분위 쌍들의 회상률을 따로 측정하십시오. 감쇠는 가장 최근 쌍들에게 무엇을 주며 가장 오래된 쌍들에게 어떤 대가를 치르게 합니까?
    1. 본문 명제의 증명을 따라 임의의 키에서 기대 제곱 간섭이 최대 $1 / ((1-a^2)\, d_k)$ 임을 보이십시오. 나아가 $a < 1$ 이 어떤 값이든 제곱 신호 $a^{2\ell}$ 이 이 상한을 초과하는 쌍의 개수는 최대 약 $d_k / e$ 개임을 보이십시오.
   :exlabel:`ex_ms-sliding-window`

<!--en:8afd5e9c-->
[토론](https://d2l.discourse.group/t/36783)

<!--en:4bc4427d-->
행렬 상태 순환과 게이트형 선형 어텐션<br>**외적 키–값 메모리 · 용량 및 간섭 법칙 · 상태 공간 쌍대성 · 청크 단위 학습**

<!--en:6488f651-->
::: {.slide title="벡터 상태에서 연상 키–값 행렬로"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:02923d0a-->
- **연상 회상:** 언어와 코드는 끊임없이 키를 값에 바인딩(`rate = 0.05`)하고 수백 토큰 뒤에 이를 다시 인출합니다.

<!--en:bc56dae6-->
- **외적 행렬 상태:** $\mathbf{h}_t \in \mathbb{R}^d$ 를 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ 로 확장하여 키로 주소 지정되는 랭크-1 외적을 기록하고 $\mathbf{S}_t \mathbf{q}_t$ 로 질의합니다.

<!--en:11907a2c-->
::: {.slide title="2차원 예제에서의 외적 쓰기와 누화"}

<!--en:9914b045-->
[기하학적 직관]{.kicker}

<!--en:fd786e2a-->
- **$d_k$ 개 직교 키까지는 무오차:** $\mathbb{R}^2$ 에서 직교하는 $\mathbf{k}_1 = (1, 0)^\top, \mathbf{k}_2 = (0, 1)^\top$ 는 간섭을 전혀 겪지 않습니다($\mathbf{k}_1^\top \mathbf{k}_2 = 0$).

<!--en:2808fd64-->
- **$n > d_k$ 부터 발생하는 누화:** $v_3 = 7$ 인 세 번째 키 $\mathbf{k}_3 = (1, 1)^\top / \sqrt{2}$ 를 추가하면 $7/\sqrt{2}$ 가 새어 들어와 $\mathbf{S}\mathbf{k}_1 \approx 7.95$ 가 됩니다.

<!--en:388564bc-->
::: {.slide title="행렬 순환은 비정규화 선형 어텐션임"}

<!--en:6c58586f-->
[좌결합 대 우결합]{.kicker}

<!--en:351162c9-->
- **좌결합 (순환 관점):** 디코딩 토큰당 $O(d_v d_k)$ 상태와 $O(d_v d_k)$ 연산량으로 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ 를 누적합니다.

<!--en:208b5b2c-->
- **우결합 (어텐션 관점):** 병렬 텐서 코어 GEMM을 통해 청크 전반에 걸쳐 내적 $\mathbf{k}_s^\top \mathbf{q}_t$ 를 계산합니다.

<!--en:8eec64e8-->
::: {.slide title="무작위 단위 키에 대한 정확한 인출 오차 법칙"}

<!--en:58524fa2-->
[신호 대 간섭]{.kicker}

<!--en:10085186-->
- **노화가 아닌 과밀:** $\mathbb{R}^{d_k}$ 구면 위의 무작위 단위 키들에 대해 저장된 모든 쌍은 기대 제곱 오차 $(n - 1)/d_k$ 를 겪습니다.

<!--en:e0bc942f-->
- **1차원 코드북 사영:** 임의의 오답 코드북 벡터 $\mathbf{c} \in \mathbb{R}^{d_v}$ 방향으로는 분산이 $(n - 1)/(d_k d_v)$ 로 줄어듭니다.

<!--en:41026ef0-->
::: {.slide title="쌍 부하 n에 따른 실측 오차와 코드북 회상률"}

<!--en:fe59451a-->
[이론 대 실측 용량]{.kicker}

<!--en:da1bc446-->
직선 $(n - 1)/d_k$ 대비 실측 제곱 오차 및 최근접 이웃 회상률(256-벡터 코드북):

<!--en:65db5244-->
::: {.slide title="최근접 이웃 회상이 원소 수 dk dv에 비례하는 이유"}

<!--en:7d5a514d-->
[등방적 오차 사영]{.kicker}

<!--en:fd43d6bc-->
표의 $d_k = d_v = 64$ 행을 살펴봅시다. $n = 64$ 개 쌍에서 제곱 오차는 $(64-1)/64 \approx 1.0$(단위 신호 $\|\mathbf{v}_j\|^2 = 1$ 과 맞먹는 크기)인데도 최근접 이웃 회상률은 **$1.00$**($n = 128$ 에서 $0.96$)입니다. 왜일까요?

<!--en:1684dd86-->
- **$d_v$ 개 값 차원으로의 등방적 분산:** 전체 간섭 벡터의 제곱 노름은 $\approx n / d_k$ 이지만 $\mathbb{R}^{d_v}$ 안의 무작위 방향을 가리킵니다.

<!--en:78032b1c-->
- **임의의 오답 코드북 벡터 $\mathbf{c} \in \mathbb{R}^{d_v}$ 로의 1차원 사영:** 오직 $\mathbf{c}$ 방향 성분만이 정답 값 $\mathbf{v}_j$ 와 경쟁하며, 이 1차원 사영의 분산은 다음과 같습니다:
  $$\textrm{Var}\big(\mathbf{c}^\top (\mathbf{S}\mathbf{k}_j - \mathbf{v}_j)\big) = \frac{n - 1}{d_k\, d_v}$$

<!--en:9fdd3f65-->
- **$O(d_k d_v)$ 원소 수 법칙:** $d_v = d_k$ 일 때 $d_k$ 를 두 배로 늘리면 상태 원소 수 $d_k^2$ 이 **네 배**로 커지고 $\sim 95\%$ 정확도로 회상되는 쌍의 개수 역시 **네 배**로 늘어납니다($32 \to 128 \to 512$ 개 쌍).

<!--en:c451bfd7-->
::: {.slide title="함정: 키 상관관계는 줄일 수 없는 오차 하한을 만듦"}

<!--en:5ea86018-->
[비등방적 간섭]{.kicker}

<!--en:514aa53b-->
- **사라지지 않는 중첩 하한:** 키들이 가중치 $\rho > 0$ 으로 공통 방향 $\mathbf{c}$ 를 공유하면 하한 $(n - 1)\rho^4$ 은 $d_k \to \infty$ 로 보내도 줄어들지 않습니다.

<!--en:6b04a845-->
- **실험적 붕괴:** $d_k = 64, \rho = 0.5$ 에서 64개 쌍 회상률이 $1.00$ 에서 $0.49$ 로 급락합니다.

<!--en:1bf73291-->
::: {.slide title="입력 의존적 감쇠를 통한 유계 간섭 메모리"}

<!--en:3fc613cb-->
[오래된 쌍 잊기]{.kicker}

<!--en:aa7c9867-->
- **유효 슬라이딩 윈도:** 일정한 감쇠 $a$ 에서 $\ell$ 스텝 전에 기록된 쌍은 가중치 $a^\ell$ 을 가지며, 그 합은 $\frac{1}{1 - a}$ 입니다($a = 0.9$ 일 때 $10$ 개 쌍, $a = 0.99$ 일 때 $100$ 개 쌍).

<!--en:88fafa97-->
- **유계 정상 상태 간섭:** 제곱 가중치의 합이 $\frac{1}{1 - a^2}$ 이므로 임의 길이 $T$ 에서의 기대 제곱 간섭이 $\frac{1}{(1 - a^2)d_k}$ 이하로 유계됩니다.

<!--en:2259d6f9-->
::: {.slide title="감쇠 행렬 상태 순환으로서의 Mamba와 Mamba-2"}

<!--en:aed72d15-->
[SSM과 선형 어텐션의 통합]{.kicker}

<!--en:b2b5f05e-->
Mamba 선택적 SSM(§{sec_mamba})의 $H$ 개 채널 상태 $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$ 을 행렬 $\mathbf{S}_t \in \mathbb{R}^{H \times N}$ 의 행들로 쌓으면 정확히 동일한 외적 메모리 구조가 드러납니다:

<!--en:aa44cf48-->
| 아키텍처 | 값 $\mathbf{v}_t$ | 키 $\mathbf{k}_t$ 및 쿼리 $\mathbf{q}_t$ | $\mathbf{S}_{t-1} \in \mathbb{R}^{d_v \times d_k}$ 위의 감쇠 구조 |

<!--en:f15cde86-->
| **선형 어텐션** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | 감쇠 없음 ($a_t = 1$) |

<!--en:01458323-->
| **RetNet** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | 헤드당 고정 스칼라 $a \in (0, 1)$ |

<!--en:086dc0b2-->
| **Mamba-2 / 스칼라 GLA** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | 헤드당 입력 의존적 스칼라 $a_t \in (0, 1)$ |

<!--en:9588f14f-->
| **벡터 감쇠 GLA** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | 키 좌표별 감쇠 $\mathbf{S}_{t-1}\textrm{diag}(\boldsymbol{\alpha}_t)$ ($\boldsymbol{\alpha}_t \in (0, 1)^{d_k}$) |

<!--en:2e9a9697-->
| **Mamba-1 (§{sec_mamba})** | $\boldsymbol{\Delta}_t \odot \mathbf{x}_t \in \mathbb{R}^H$ | $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^N$ | 원소별 전체 행렬 $\mathbf{E}_t = \exp(\textrm{diag}(\boldsymbol{\Delta}_t)\boldsymbol{\Lambda})$ |

<!--en:4ebdb208-->
::: {.slide title="상태 공간 쌍대성 (SSD): 순환 형태 대 마스킹된 쌍대 형태"}

<!--en:37aa3886-->
[원초 형태와 쌍대 형태]{.kicker}

<!--en:7a0e571c-->
- **상태 공간 쌍대성 (Dao & Gu, 2024):** $O(T d_v d_k)$ 원초(primal) 순환 $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ 과 $O(T^2 d)$ 인과적 마스킹 선형 어텐션 쌍대 형태는 $L_{ts} = \prod_{r=s+1}^t a_r$ 에 대해 정확히 동일한 출력 $\mathbf{Y}$ 를 계산합니다.

<!--en:5d9bdb44-->
::: {.slide title="블록 반분리 구조와 청크 단위 학습"}

<!--en:a1391d3c-->
[하드웨어 효율적 청킹]{.kicker}

<!--en:3e604d70-->
$T$ 개의 토큰을 길이 $m$ 인 $T/m$ 개의 청크로 분할하면 텐서 코어 GEMM과 선형 스케일링이 결합됩니다:

<!--en:13cebff9-->
1. **청크 내부 (파란색 대각 $m \times m$ 블록):** 배치 행렬 곱셈으로 모든 청크에서 $(\mathbf{L}_{\text{diag}} \odot \mathbf{Q}_c \mathbf{K}_c^\top)\mathbf{V}_c$ 를 병렬 평가합니다.

<!--en:ca65f455-->
2. **청크 간 스캔 (주황색 비대각 블록):** $L_{ts}$ 가 청크 경계를 가로질러 인수분해되므로 $\mathbf{L}$ 의 모든 비대각 블록은 **랭크 $1$**을 갖습니다($\mathbf{L}\odot\mathbf{Q}\mathbf{K}^\top$ 에서는 랭크 $\le d_k$). $T/m$ 개 청크에 걸쳐 $d_v \times d_k$ 청크 말미 상태 $\mathbf{S}^{(c)} = \gamma^{(c)}\mathbf{S}^{(c-1)} + \text{writes}^{(c)}$ 를 스캔하는 데는 $\lceil\log_2(T/m)\rceil$ 라운드만 걸립니다.

<!--en:5e3e535d-->
3. **과거 상태 판독:** 각 청크 위치에 $(a_1\cdots a_t)\mathbf{S}^{(c-1)}\mathbf{q}_t$ 를 더합니다.

<!--en:cc29b9e4-->
::: {.slide title="순환, 쌍대, 청크 알고리즘의 동치성 검증"}

<!--en:1b718c47-->
[수치 검증]{.kicker}

<!--en:6b4b4ab2-->
$T = 512, d_k = d_v = 64$ 에서 순차 `linear_attention_recurrent`, 전체 $T \times T$ `linear_attention_dual`, 그리고 `chunked_linear_attention`($m \in \{16, 64, 256\}$) 비교:

<!--en:0af3e80b-->
세 알고리즘 모두 $\sim 10^{-6}$ 상대 오차 내에서 일치하며, 청킹은 피크 작업 메모리를 $O(T^2)$ 에서 $O(Tm + (T/m)d_v d_k)$ 로 줄여 줍니다.

<!--en:3f70b439-->
::: {.slide title="게이트형 선형 어텐션 (GLA) 시퀀스 믹서"}

<!--en:dc7d6db5-->
[층 아키텍처]{.kicker}

<!--en:5ea195b5-->
- **너비-4 인과적 합성곱 + SiLU:** 외적 쓰기 전에 인접한 키 토큰과 값 토큰 $(t-1, t)$ 를 바인딩합니다.

<!--en:956f11f4-->
- **$\ell_2$-정규화된 $\mathbf{Q}, \mathbf{K}$ 및 로그 균등 감쇠:** 단위 노름 키를 강제하고 초기 헤드 지평을 $\tau_h \in [4, 256]$ 에 걸쳐 펼칩니다.

<!--en:354fabcf-->
- **헤드별 RMSNorm 및 SiLU 게이트:** 출력 투영 $\mathbf{W}_o$ 직전에 판독 스케일을 안정화합니다.

<!--en:8532f0d7-->
::: {.slide title="다중 쿼리 연상 회상 벤치마크 설정"}

<!--en:00ffc4b0-->
[합성 스트레스 테스트]{.kicker}

<!--en:806ac4e2-->
학습된 신경망이 무작위 단위 키에 대해 유도된 $O(d_k d_v)$ 용량 법칙을 따를까요? **다중 쿼리 연상 회상**(Arora et al., 2024)에서 시험합니다:

<!--en:a4f0b65c-->
- **시퀀스 형식:** $n$ 개의 키–값 쌍($128$ 개 가능 키 중 서로 다른 키 토큰 뒤에 $4$ 개 클래스 중 값 토큰이 이어짐)을 제시한 뒤 필러 토큰을 거치고, 마지막에 쿼리로서 무작위 순열로 섞인 $n$ 개의 모든 키를 다시 제시합니다.

<!--en:a66ce3e5-->
::: {.slide title="동일 매개변수 수에서 상태 원소 수 변화시키기"}

<!--en:a69fdbcb-->
[실험 설계 및 결과]{.kicker}

<!--en:7809603f-->
2블록 `SeqLM`을 너비 $d = 32$(약 $37{,}000$ 개 매개변수)로 고정하고, 너비를 차원 $d_h = 32/h \in \{4, 8, 16\}$ 인 $h \in \{8, 4, 2\}$ 개의 헤드로 분할합니다. 각 헤드가 $d_h \times d_h$ 행렬을 보유하므로 **거의 동일한 매개변수 수**에서 층당 전체 상태 원소 수가 $h \cdot d_h^2 \in \{128, 256, 512\}$ 로 스케일링됩니다:

<!--en:da2dcc75-->
::: {.slide title="행렬 용량 법칙을 따르는 GLA — 단, 재바인딩 전까지"}

<!--en:691c7277-->
[회상 결과 해석 및 다음 단계]{.kicker}

<!--en:5645bf42-->
다중 쿼리 회상 곡선은 이론적 스케일링 법칙을 입증하는 동시에 남아 있는 한 가지 결함을 드러냅니다:

<!--en:9f5fb2eb-->
- **상태 원소 수 $h \cdot d_h^2$ 에 비례하는 용량:** $4$ 개 쌍에서는 세 헤드 구성 모두 $\ge 98\%$ 정확도를 달성합니다. $64$ 개 쌍에서는 학습 가능한 매개변수를 단 하나도 늘리지 않은 채 상태 원소 수를 $128$($8 \times 4^2$)에서 $256$($4 \times 8^2$)으로 두 배 키우는 것만으로 회상률이 $\sim 0.50$ 에서 $\sim 0.75$ 로 뛰어, 고정 정확도 수준에서 회상되는 쌍의 수가 대략 두 배가 됩니다.

<!--en:1102ea04-->
- **가산 덮어쓰기 결함:** $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ 은 외적을 오직 *더하기만* 하므로, 기존 키 $\mathbf{k}$ 를 새 값 $\mathbf{v}^{\text{new}}$ 에 바인딩하면 이전 값과 새 값의 중첩을 반환합니다. 행렬 상태에 **쓰기 전 읽기**를 가르치는 것이 §{sec_deltanet}의 목표입니다.

<!--en:3245cd82-->
::: {.slide title="개념 점검: 용량, 청크 메모리, 쌍대성"}

<!--en:929b7671-->
[개념 점검]{.kicker}

<!--en:aa6b5a39-->
다음 세 가지 질문을 계산해 봅시다:

<!--en:5916cec1-->
1. 너비 $d = 256$ 에서 8헤드 `GatedLinearAttention` 층($d_h = 32$)과 4헤드 층($d_h = 64$)의 층당 상태 원소 수를 비교하십시오. 어느 쪽이 더 많은 키–값 쌍을 담으며 몇 배 차이입니까?

<!--en:793b0633-->
2. `float32`($4$ 바이트)에서 $T = 4{,}096$, $d_k = d_v = 64$ 인 단일 헤드에 대해 전체 $T \times T$ 쌍대 마스크 $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ 은 청크 크기 $m = 64$ 인 청크 평가와 비교해 얼마나 많은 메모리를 차지합니까?

<!--en:6a3e45e9-->
3. 일정한 감쇠 $a = 0.95$ 하에서 유지되는 과거 쌍의 유효 개수 $1/(1 - a)$ 는 얼마이며, $d_k = 64$ 일 때 최대 기대 제곱 간섭 $1/((1 - a^2)d_k)$ 은 얼마입니까?

<!--en:557b98b6-->
**정답:**

<!--en:803a563c-->
1. $32 \times 32$ 크기의 $8$ 개 헤드는 $8 \times 1{,}024 = \mathbf{8{,}192\text{ entries}}$ 를 담고, $64 \times 64$ 크기의 $4$ 개 헤드는 $4 \times 4{,}096 = \mathbf{16{,}384\text{ entries}}$ 를 담아 완전히 동일한 $W_{qkv}$ 매개변수 수에서 **두 배 많은 상태 원소와 $\sim 2\times$ 의 쌍 용량**을 갖습니다.

<!--en:3b09942a-->
2. 전체 쌍대 행렬은 $4{,}096^2 \times 4\text{ B} = \mathbf{64\text{ MB}}$ 인 반면, 청크 방식($64 \times 64$ 마스크 $64$ 개 + $64 \times 64$ 청크 상태 $64$ 개)은 $2 \times 64 \times 64^2 \times 4\text{ B} = \mathbf{2\text{ MB}}$ 입니다($32\times$ 절감되며 $T$ 에 선형 비례).

<!--en:056b13fc-->
3. 유효 윈도는 $1/(1 - 0.95) = \mathbf{20\text{ pairs}}$(20개 쌍)이며, 정상 상태 간섭 상한은 $1 / ((1 - 0.95^2) \times 64) \approx 1 / (0.0975 \times 64) \approx \mathbf{0.16}$ 입니다.

<!--en:633073dc-->
::: {.slide title="요약: 행렬 상태 순환과 선형 어텐션"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:155c8c60-->
| 특성 / 메커니즘 | 수학적 형태 | 스케일링 및 모델링 역할 |

<!--en:64c7f360-->
| **외적 메모리** | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top \in \mathbb{R}^{d_v \times d_k}$, $\mathbf{y}_t = \mathbf{S}_t \mathbf{q}_t$ | 인과적 선형 어텐션 $\sum_{s \le t} (\mathbf{k}_s^\top \mathbf{q}_t)\mathbf{v}_s$ 과 동치 |

<!--en:cd63b668-->
| **무작위 키 간섭** | $\mathbb{E}\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\|^2 = (n - 1)/d_k$ | 등방적 오차가 코드북 위로 분산 $(n-1)/(d_k d_v)$ 으로 사영됨 |

<!--en:583391e8-->
| **회상 용량 스케일링** | 헤드당 $n_{\max} \propto d_k d_v$ (층당 $d^2 / h$) | 동일 매개변수에서 더 적고 넓은 헤드가 비례적으로 더 많은 쌍을 저장 |

<!--en:e7a535fd-->
| **상태 공간 쌍대성 (SSD)** | $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$, $L_{ts} = \prod_{r=s+1}^t a_r$ | 감쇠 행렬 순환과 마스킹된 선형 어텐션을 통합 |

<!--en:de2f4c6a-->
| **청크 단위 학습** | 길이-$m$ 대각 GEMM + $(T/m)$ 스텝 스캔 | 랭크-1 비대각 감쇠 블록을 활용해 $O(T)$ 메모리와 텐서 코어 속도 달성 |
