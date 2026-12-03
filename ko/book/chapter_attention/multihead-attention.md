<!--en:400213f5-->
# 셀프 어텐션과 멀티헤드 어텐션

<!--en:cc5898f1-->
:numref:`sec_attention-scoring-functions` 의 예제들에서는 쿼리는 한 시퀀스에서, 키와 값은 다른 시퀀스에서 나왔습니다. 하지만 디코더 전용 언어 모델에는 시퀀스가 하나뿐이므로, 각 토큰에 문맥을 반영하려면 쿼리, 키, 값이 모두 그 시퀀스 자체로부터 도출되어야 합니다.

<!--en:8d797dd7-->
문장 "*Alice gave Bob the book*"을 생각해 봅시다. *gave*를 해석하려면 준 사람(*Alice*), 받은 사람(*Bob*), 대상 사물(*book*)을 식별해야 합니다. *셀프 어텐션*(self-attention) :cite:`Cheng.Dong.Lapata.2016,Lin.Feng.Santos.ea.2017,Vaswani.Shazeer.Parmar.ea.2017` 에서는 모든 토큰이 자신의 표현을 쿼리, 키, 값으로 투영하여 *gave*가 문장 내 다른 단어들을 쿼리하고 그 값들을 집계할 수 있게 합니다.

<!--en:1a0dcb62-->
그러나 단일 어텐션 조회는 쿼리당 *단 하나의* 확률 분포만 만들고 하나로 뒤섞인 단일 벡터만 반환합니다. 토큰 하나가 여러 서로 다른 논항을 하나의 평균으로 뭉개지 않고 인출하려면 어떻게 해야 할까요? 먼저 다섯 단어 문장에서 단일 셀프 어텐션 헤드를 추적한 뒤, 왜 단일 헤드로는 독립적인 두 값을 복원할 수 없는지 정보이론적 하한을 증명하고, 마지막으로 *멀티헤드 어텐션*(multi-head attention)과 *그룹 쿼리 어텐션*(grouped-query attention, GQA)을 구축합니다.

<!--en:0c2e5121-->
## 셀프 어텐션

<!--en:3f14d969-->
셀프 어텐션에서 각 토큰 표현 $\mathbf{x}_i \in \mathbb{R}^d$($\mathbf{X} \in \mathbb{R}^{n \times d}$ 의 $i$ 번째 행)는 학습된 선형 투영 $\mathbf{W}_q, \mathbf{W}_k \in \mathbb{R}^{d \times d_h}$ 및 $\mathbf{W}_v \in \mathbb{R}^{d \times d_v}$ 를 통해 세 가지 고유한 역할을 수행합니다. *쿼리* $\mathbf{x}_i\mathbf{W}_q$ 는 토큰이 무엇을 찾는지를 지정하고, *키* $\mathbf{x}_i\mathbf{W}_k$ 는 다른 쿼리들에 무엇을 제공하는지를 지정하며, *값* $\mathbf{x}_i\mathbf{W}_v$ 는 선택되었을 때 반환할 내용을 지정합니다. 스케일드 점곱 어텐션을 적용하면 너비 $d_h$ 인 하나의 어텐션 *헤드*(head)를 얻습니다.

<!--en:2f2a914f-->
### 한 문장 위에서의 단일 헤드

<!--en:e3e04557-->
:eqref:`eq_self-attention` 의 식을 구체적으로 추적하기 위해 "*Alice gave Bob the book*"의 각 단어를 4차원 원-핫 문법 역할(사람, 동작, 사물, 기능어)과 5차원 원-핫 단어 정체성을 이어 붙인 9차원 벡터로 표현해 봅시다. $\mathbf{W}_q$ 와 $\mathbf{W}_k$ 는 4차원 문법 역할만 읽어 $d_h = 2$ 차원으로 보내고, $\mathbf{W}_v$ 는 5차원 단어 지시 벡터를 추출하도록 설정합니다.

<!--en:23607dad-->
| 문법 역할 | 쿼리 | 키 |

<!--en:18adebdb-->
| 사람 (Alice, Bob) | $(1, -1)$ | $(1, 1)$ |

<!--en:1081ffe0-->
| 동작 (*gave*) | $(1, 1)$ | $(1, -1)$ |

<!--en:e4a3936a-->
| 사물 (book) | $(1, -1)$ | $(1, 1)$ |

<!--en:d3658a0d-->
| 기능어 ("the") | $(0, 0)$ | $(0, 0)$ |

<!--en:a236f130-->
*gave*의 경우 쿼리 $(1, 1)$ 은 각 명사의 키 $(1, 1)$ 과 점곱 $2$ 를 갖고 *gave* 및 "*the*"와는 $0$ 을 갖습니다. $\sqrt{2}$ 로 나누면 각 명사에서 $1.41$, 나머지에서 $0$ 인 스케일드 점수가 나오고, 소프트맥스는 이를 명사당 $e^{1.41}/(3e^{1.41} + 2) \approx 0.29$, *gave*와 "*the*"에서 $0.07$ 인 가중치로 변환합니다(:numref:`fig_self-attention`).

<!--en:53fe71d5-->
![위 코드에서 수작업으로 설정한 사상($d_h = 2$)을 적용한 "Alice gave Bob the book" 위의 단일 셀프 어텐션 헤드. 모든 토큰이 쿼리, 키, 값을 방출합니다. *gave*의 쿼리 $(1, 1)$ 은 $\mathbf{q} \cdot \mathbf{k}/\sqrt{2}$ 로 모든 키에 점수를 매기고, 소프트맥스가 점수 $1.41$ 과 $0$ 을 가중치 $0.29$ 와 $0.07$ 로 바꾸며, *gave*의 출력은 다섯 단어를 표시하는 값들의 가중합이 됩니다.](../img/mdl-attention-self-attention.svg)

<!--en:a840f332-->
반대로 각 명사의 쿼리 $(1, -1)$ 은 *gave*에서 $1.41$ 점(가중치 $0.51$), 나머지에서 $0$ 점을 받으며, 영쿼리를 가진 "*the*"는 균일하게 어텐션합니다(다섯 단어 전체에 $0.20$ 씩). 인과적 마스크를 적용하면 *gave*는 *Alice*와 자기 자신으로 제한되어 두 점수 $(1.41, 0)$ 이 $(0.80, 0.20)$ 으로 재정규화됩니다.

<!--en:17631875-->
### 쿼리와 키를 위한 분리된 사상

<!--en:2c869620-->
왜 별도의 행렬 $\mathbf{W}_q$ 와 $\mathbf{W}_k$ 를 사용할까요? 만약 단일 투영 $\mathbf{u}_i = \mathbf{x}_i\mathbf{W}$ 가 쿼리와 키 역할을 동시에 맡는다면 점수 행렬 $s_{ij} = \mathbf{u}_i^\top \mathbf{u}_j / \sqrt{d_h}$ 는 대칭 양의 준정부호 행렬이 되어 코시–슈바르츠 부등식에 의해 $s_{ij} \le \sqrt{s_{ii}\, s_{jj}} \le \max(s_{ii}, s_{jj})$ 를 만족하게 됩니다. 그러면 두 가지가 불가능해집니다. $s_{ij} = s_{ji}$ 이므로 동사가 명사를 찾는 강도가 명사가 동사를 찾는 강도보다 더 클 수 없습니다. 또한 두 토큰이 서로를 자기 자신보다 더 높게 평가할 수도 없습니다. 동사가 자기 자신보다 명사를 선호하려면 명사의 노름이 더 커야 하는데, 그러면 명사는 동사보다 자기 자신을 선호하게 되기 때문입니다. 분리된 쿼리, 키, 값 투영은 *누가 찾는지*, *누가 발견되는지*, *무슨 내용이 전달되는지*를 서로 분리합니다.

<!--en:99a0ff66-->
## 단일 헤드의 한계

<!--en:07b351d6-->
다섯 단어 문장에서 *gave*는 *Alice*, *Bob*, *book*을 하나의 가중 평균으로 뒤섞었습니다. 쿼리당 단 하나의 어텐션 분포만 가질 때 생기는 병목을 정량화하기 위해 *동시 복사 과제*(copy-both task)를 생각해 봅시다. 두 소스 위치가 고정된 위치 전용 키와 함께 서로 독립인 표준 가우시안 값 벡터 $\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{R}^{d_v}$ 를 보유하고, 단일 쿼리가 선형 판독(linear readout)을 통해 두 벡터를 이어 붙인 $\mathbf{t} = [\mathbf{v}_1; \mathbf{v}_2] \in \mathbb{R}^{2d_v}$ 를 출력해야 합니다.

<!--en:37b9ab15-->
키가 위치에만 의존하므로 단일 헤드는 $\alpha_1 + \alpha_2 = 1$ 인 고정된 소프트맥스 가중치 $(\alpha_1, \alpha_2)$ 를 부여하고 단일 혼합 벡터 $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2 \in \mathbb{R}^{d_v}$ 만 선형 판독 층에 전달합니다.

<!--en:859946c7-->
**명제.** 두 개의 고정된 위치 전용 키, 독립 표준 가우시안 값 $\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{R}^{d_v}$, 선형 판독을 갖는 단일 어텐션 헤드에서 동시 복사 과제의 달성 가능한 최소 상대 제곱 오차는 모든 소프트맥스 쌍 $(\alpha_1, \alpha_2)$ 에 대해 $1/2$ 입니다.

<!--en:ece735db-->
**증명.** $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$ 가 주어졌을 때 $\mathbf{v}_1$ 의 최소 평균 제곱 오차 추정량은 조건부 기댓값 $\mathbb{E}[\mathbf{v}_1 \mid \mathbf{m}] = \tfrac{\alpha_1}{\alpha_1^2 + \alpha_2^2}\, \mathbf{m}$ 이며, 이는 $\mathbf{m}$ 에 선형이고 좌표당 잔차 분산 $1 - \tfrac{\alpha_1^2}{\alpha_1^2

<!--en:50fc153a-->
+ \alpha_2^2} = \tfrac{\alpha_2^2}{\alpha_1^2 + \alpha_2^2}$ 를 남깁니다. 대칭성에 의해 $\mathbf{v}_2$ 의 추정 역시 좌표당 잔차 분산 $\tfrac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2}$ 를 남깁니다. 두 잔차 분산의 합은 좌표당 전체 목표 분산 $2$ 중 좌표당 $1$ 이므로 $(\alpha_1, \alpha_2)$ 에 상관없이 상대 제곱 오차는 $1/2$ 이 됩니다. $\blacksquare$

<!--en:f7b1f6f6-->
동시 복사 과제를 풀려면 두 가지 요소가 필요합니다. (1) 키들에 대한 최소 두 개의 선형 독립 *가중치 분포*, 그리고 (2) 인출된 $2d_v$ 개의 좌표를 모두 담기에 충분한 *출력 차원*(여유 공간)입니다(:exref:`ex_multihead-what-the-bound-counts` 참조). 아래에서는 단일 헤드의 제곱평균제곱근 상대 오차 하한 $\sqrt{1/2} \approx 0.707$ 을 검증하고, 서로 다른 가중치 분포—심지어 $(0.88, 0.12)$ 와 $(0.12, 0.88)$ 같은 소프트 분포라도—를 가진 두 헤드가 있으면 선형 판독이 부동소수점 정밀도 수준까지 $2 \times 2$ 혼합 행렬의 역행렬을 구해 냄을 보입니다(:numref:`fig_one-head-averages`).

<!--en:2f2c9c93-->
![쿼리당 단일 가중치 대 이중 가중치. 단일 헤드는 하나의 소프트맥스 가중치 분포로 동시 복사 과제를 수행하므로 그 출력이 요청된 두 값을 하나로 섞어 버립니다. 서로 다른 가중치 분포를 가진 두 헤드는 두 개의 혼합물을 공급하며, 이로부터 선형 판독이 두 값을 모두 복원합니다.](../img/mdl-attention-one-head-averages.svg)

<!--en:ebcc7705-->
## 멀티헤드 어텐션

<!--en:da5595ab-->
### 투영된 헤드

<!--en:2d09fb9b-->
*멀티헤드 어텐션*(multi-head attention) :cite:`Vaswani.Shazeer.Parmar.ea.2017` 은 각각 고유한 쿼리, 키, 값 투영 $\mathbf{W}_i^{(q)}, \mathbf{W}_i^{(k)}, \mathbf{W}_i^{(v)} \in \mathbb{R}^{d \times d_h}$ 를 갖는 $H$ 개의 독립 어텐션 헤드를 병렬로 실행하고,

<!--en:212ce8a9-->
그 출력들을 이어 붙인 뒤 최종 선형 투영 $\mathbf{W}_o \in \mathbb{R}^{H d_h \times d}$ 를 적용합니다(:numref:`fig_multi-head-attention`).

<!--en:498d5312-->
![멀티헤드 어텐션. 모든 헤드가 동일한 쿼리, 키, 값을 읽어 자기만의 부분공간으로 투영하고 그곳에서 어텐션을 수행한 뒤, 헤드 출력들을 이어 붙여 하나의 출력 투영으로 재결합합니다.](../img/mdl-attention-multi-head.svg)

<!--en:4a9bfc4f-->
### 매개변수 및 FLOP 수

<!--en:60cddb2b-->
헤드 너비를 $d_h = d/H$ 로 설정하면 모든 헤드에 걸친 총 차원이 $H d_h = d$ 로 유지됩니다. $H$ 개의 쿼리 투영을 나란히 쌓으면 단일 $d \times d$ 행렬이 되며 키, 값, 출력 투영도 마찬가지입니다. 곱셈–덧셈 1회를 $2$ FLOPs로 세면 $n$ 개 토큰에 대한 멀티헤드 셀프 어텐션 층 하나는 다음을 요구합니다.

<!--en:8eea6b05-->
GPT-2 small의 한 층($d = 768$, $n = 1{,}024$)에서 이는 투영에 $4.8$ GFLOPs, 점수 계산 및 값 혼합에 $3.2$ GFLOPs, 그리고 $2.4 \times 10^6$ 개의 매개변수에 해당합니다. 놀랍게도 매개변수 수와 주된 FLOP 수 어느 쪽도 헤드 개수 $H$ 에 의존하지 않습니다. $d$ 를 $H$ 개의 헤드로 쪼개면 각 헤드의 내적 크기가 $1/H$ 로 줄어드는 대신 $H$ 개의 헤드를 실행하기 때문입니다($O(Hn^2)$ 소프트맥스 오버헤드만 $H$ 에 비례해 증가합니다). 반대로 $d_h$ 를 임의로 작게 줄일 수도 없습니다. $d_h = 1$ 에서는 스칼라 점수 $q k_j$ 가 $k_j$ 에 대해 단조이므로 쿼리가 양극단의 키들에만 집중할 수 있습니다(:exref:`ex_multihead-narrow-heads` 참조). 실무에서는 $d_h \in \{64, 128\}$ 이 표준입니다.

<!--en:518a9550-->
### 합성곱 및 순환과의 비교

<!--en:87722c23-->
:numref:`fig_cnn-rnn-self-attention` 및 :numref:`tab_cnn-rnn-attn` 에서는 너비 $d$ 인 $n$ 개 토큰 위의 시퀀스-투-시퀀스 층으로서 1차원 합성곱(:numref:`chap_cnn`), 순환(:numref:`sec_rnn`), 셀프 어텐션을 비교합니다.

<!--en:7facde17-->
![다섯 개 토큰에 대한 시퀀스 층 연결 구조. 강조된 간선은 한 층 안에서 입력들이 세 번째 출력에 어떻게 도달하는지를 보여줍니다. 커널 크기 $k = 3$ 인 합성곱은 인접 이웃만 보고, 순환은 사슬을 따라 한 스텝씩 정보를 전달하며, 셀프 어텐션은 모든 위치를 직접 연결합니다. 각 패널 아래에는 먼 토큰 사이의 경로 길이와 출력의 병렬 계산 여부가 표시되어 있습니다.](../img/mdl-attention-cnn-rnn-self-attention.svg)

<!--en:59403698-->
:차원 $d$ 인 $n$ 개 토큰을 차원 $d$ 인 $n$ 개 토큰으로 매핑하는 층당 비용.

<!--en:83a8eff7-->
| 층 유형 | 복잡도 | 순차 연산 횟수 | 최대 경로 길이 |

<!--en:9e063211-->
| 합성곱 (커널 $k$) | $O(knd^2)$ | $O(1)$ | $O(n/k)$ |

<!--en:dc1110ce-->
| 순환 | $O(nd^2)$ | $O(n)$ | $O(n)$ |

<!--en:30537b51-->
| 셀프 어텐션 | $O(nd^2+n^2d)$ | $O(1)$ | $O(1)$ |

<!--en:9dbc3cf4-->
셀프 어텐션은 $O(1)$ 순차 스텝(완전한 훈련 병렬성)과 임의의 토큰 쌍 간 $O(1)$ 최대 경로 길이를 결합하여 $O(n)$-스텝 순환 그레이디언트 사슬(:numref:`sec_bptt`)을 제거합니다. 그 대가는 이차로 커지는 $4n^2 d$ 점수·혼합 항이며, 이는 $n > 2d$(GPT-2 small의 경우 $n > 1{,}536$)가 되는 순간 $8nd^2$ 투영 비용을 넘어섭니다.

<!--en:869d223f-->
### 구현

<!--en:a10417bb-->
`MultiHeadAttention`에서는 단일 선형 층이 $H$ 개의 헤드 투영을 한 번에 계산하고, `split_heads`가 `(batch, length, H * d_h)`를 `(batch, H, length, d_h)`로 재구성하여 `DotProductAttention`이 단일 배치 연산으로 모든 헤드를 실행하게 합니다(:numref:`fig_head-split`). 현대 트랜스포머 관례를 따라 투영에서는 기본적으로 가산 편향을 생략합니다(`bias=False`). 매개변수 `num_kv_heads`는 키–값 헤드 공유(:numref:`subsec_kv-head-sharing`)를 지원합니다.

<!--en:c0a58c1c-->
![단일 투영의 슬라이스로서의 헤드. $n$ 개 토큰의 투영된 쿼리를 너비 $d_h = d/H$ 인 $H$ 개의 열 슬라이스로 잘라 별도의 헤드 축으로 만들고, 각 헤드가 독립적으로 어텐션을 수행한 뒤 출력 투영 $\mathbf{W}_o$ 직전에 헤드 출력들을 다시 나란히 이어 붙입니다. 키와 값도 동일한 방식으로 분할됩니다.](../img/mdl-attention-head-split.svg)

<!--en:fd005a61-->
형상 변환 및 전치 헬퍼인 `split_heads`와 `merge_heads`(:numref:`fig_head-split`)는 어텐션 직전에 마지막 차원 $H d_h$ 를 명시적 헤드 축 `(batch, num_heads, length, width)`로 접어 넣고 어텐션 직후 $H$ 개의 헤드 출력을 다시 이어 붙입니다.

<!--en:5e388f4e-->
### 동시 복사 과제에서의 학습된 헤드

<!--en:3f1d9e60-->
이제 동시 복사 과제($d_v = 8$, 0으로 패딩해 너비 $16$ 구성; 키 $\mathbf{e}_1, \mathbf{e}_2$ 및 쿼리 $\mathbf{e}_3$)에서 너비 $d = 16$ 인 `MultiHeadAttention`을 테스트합니다.

<!--en:31a7ba14-->
각 헤드 수 $H \in \{1, 2, 4\}$(모두 동일한 총 너비 $d = 16$ 과 매개변수 수 $1{,}024$ 개 공유)에서 두 시드를 훈련하여 상대 복원 오차와 각 헤드가 첫 번째 값 벡터 $\mathbf{v}_1$ 에 부여하는 어텐션 가중치 $\alpha_1$ 을 비교합니다.

<!--en:d114c806-->
모든 설정이 $4 \times 16^2 = 1{,}024$ 개의 매개변수를 가집니다. 앞선 명제가 예측한 대로 $H = 1$ 은 $\sqrt{1/2} \approx 0.71$ 하한에서 정체되는 반면, $H \in \{2, 4\}$ 는 서로 다른 헤드 가중치 분포를 학습하여 오차를 $\sim 10^{-7}$ 까지 줄입니다.

<!--en:beca7c1b-->
### 키와 값 공유하기

<!--en:464dc5de-->
자기회귀 생성 중에는 새 토큰이 이전 위치들의 투영을 다시 계산하지 않고도 모든 과거 위치에 어텐션할 수 있도록 과거의 키와 값을 메모리에 캐싱합니다(:numref:`sec_kv-cache`). *그룹 쿼리 어텐션*(grouped-query attention, GQA) :cite:`Ainslie.Lee-Thorp.Jong.ea.2023` 은 $H / H_\textrm{kv}$ 개의 쿼리 헤드 그룹마다 하나의 키–값 헤드를 공유하여 이 캐시를 $H / H_\textrm{kv}$ 배 줄이며, $H_\textrm{kv} = 1$ 로 설정하면 *멀티 쿼리 어텐션*(multi-query attention, MQA) :cite:`Shazeer.2019` 을 얻습니다.

<!--en:bd0eb6e6-->
동시 복사 과제에서 공유된 값 헤드들은 값당 최대 $H_\textrm{kv} d_h$ 개의 좌표만 생성하므로 $d_v$-차원 값을 복원하려면 $H_\textrm{kv} d_h \ge d_v$ 조건이 필요합니다(:exref:`ex_multihead-sharing-keys-and-values` 참조). $d = 16$, $d_v = 8$ 일 때 배치 구조 $(H, H_\textrm{kv}) = (2, 1)$ 과 $(4, 2)$ 는 $H_\textrm{kv} d_h = 8$ 이므로 fp32 정밀도로 과제를 해결하는 반면, $(4, 1)$ 은 네 개의 쿼리 헤드에 걸쳐 서로 다른 가중치 분포를 학습했음에도 $H_\textrm{kv} d_h = 4$ 에 그쳐 다시 $0.71$ 병목으로 돌아갑니다.

<!--en:b43e5cd7-->
## 교차 어텐션

<!--en:55b15d40-->
셀프 어텐션이 쿼리, 키, 값에 동일한 시퀀스 $\mathbf{X}$ 를 전달(`attention(X, X, X)`)하는 반면, *교차 어텐션*(cross-attention)은 목표 시퀀스 $\mathbf{A}$ 에서 쿼리를 뽑고 소스 시퀀스 $\mathbf{B}$ 에서 키와 값을 뽑아(`attention(A, B, B)`) $\mathbf{A}$ 의 토큰당 하나의 출력 행을 생성합니다. 인코더–디코더 트랜스포머는 번역 중 인코딩된 원문 문장을 읽기 위해 교차 어텐션을 사용하며, 멀티모달 모델은 텍스트 토큰이 시각 특성을 쿼리할 수 있도록 교차 어텐션을 사용합니다 :cite:`alayrac2022flamingo`.

<!--en:69f61a19-->
하지만 다중 헤드를 갖추더라도 셀프 어텐션은 여전히 어순을 구별하지 못합니다. "*Alice gave Bob the book*"에서 *Alice*와 *Bob*을 맞바꾸어도 *gave* 위치의 출력은 변하지 않습니다. 시퀀스 순서를 주입하는 방법은 :numref:`sec_positional-information` 의 주제입니다.

<!--en:30ac03ff-->
## 요약

<!--en:656c96ac-->
셀프 어텐션은 시퀀스의 각 토큰을 쿼리, 키, 값으로 투영하여 $O(nd^2 + n^2d)$ FLOPs 비용으로 모든 위치 쌍을 $O(1)$ 순차 스텝과 $O(1)$ 경로 길이로 연결합니다. 단일 헤드는 쿼리당 단 하나의 볼록 값 혼합물만 형성하므로, 독립적인 두 값을 동시에 인출해야 할 때 어떤 단일 헤드도 최소 $1/2$ 의 상대 제곱 오차를 겪습니다. 멀티헤드 어텐션은 너비 $d_h = d/H$ 인 $H$ 개의 부분공간 헤드를 병렬 실행하고 $\mathbf{W}_o$ 로 출력을 결합함으로써 $H$ 에 무관한 $4d^2$ 개의 매개변수와 $8nd^2 + 4n^2d$ FLOPs만으로 이 병목을 극복합니다. 그룹 쿼리 어텐션과 멀티 쿼리 어텐션은 쿼리 그룹 간에 $H_\textrm{kv} < H$ 개의 키–값 헤드를 공유하여 생성 캐시를 $H/H_\textrm{kv}$ 배 축소하며, 공유 값 너비 $H_\textrm{kv} d_h$ 가 인출할 특성을 수용할 수 있는 한 인출 용량을 그대로 유지합니다.

<!--en:2294243a-->
## 연습 문제

<!--en:f62bba76-->
1. [code] **좁은 헤드**. $d_h = d/H$ 일 때 :eqref:`eq_multihead-flops` 의 주요 연산 횟수는 $H$ 에 의존하지 않으므로 헤드 수는 $H = d$ 까지 공짜인 것처럼 보입니다. 마스크 없이 키 $\mathbf{k}_1, \ldots, \mathbf{k}_m \in \mathbb{R}^{d_h}$ 에 대해 점수 $\mathbf{q}^\top \mathbf{k}_j / \sqrt{d_h}$ 를 매기는 단일 헤드를 생각해 봅시다. 쿼리에 한없이 커지는 인자를 곱할 때 가중치가 $\mathbf{k}_j$ 에 집중되면 그 쿼리가 키 $j$ 에 예리하게 집중한다고 부릅시다.
    1. $d_h = 1$ 이고 서로 다른 스칼라 키들이 주어졌을 때 모든 쿼리의 가중치가 $k_j$ 에 대해 단조임을 보이십시오. 이로부터 이러한 헤드의 쿼리들은 오직 최댓값 키 또는 최솟값 키에만 예리하게 집중할 수 있음을 결론지으십시오.
    1. $d_h = 2$ 일 때는 쿼리를 키에 어떻게 배정하더라도 $n$ 개의 쿼리 각각이 자신이 원하는 키에 예리하게 집중하도록 키와 쿼리를 선택할 수 있음을 보이십시오.
    1. 이 두 결과를 사용하여 $H$ 가 $d$ 에 가까워질 때 층이 어떤 어텐션 패턴들을 포기하게 되는지 서술하십시오.
    1. $8$ 개 시퀀스의 미니배치에서 $d = 256$, $n = 512$ 셀프 어텐션에 대해 $H \in \{1, 2, 4, 8, 16, 32, 64\}$ 에 걸쳐 드롭아웃 0인 `MultiHeadAttention`의 순전파 실행 시간을 측정하십시오. 먼저 웜업 호출을 수행하고 결과가 끝날 때까지 기다린 뒤 시계를 멈추십시오. 가장 느린 설정과 가장 빠른 설정의 시간 비율을 보고하십시오. :eqref:`eq_multihead-flops` 에서 생략되었으나 $H$ 와 함께 커지는 비용을 식별하고 이 추세를 설명하는지 확인하십시오.
   :exlabel:`ex_multihead-narrow-heads`

<!--en:2bd25bf1-->
1. [code] **슬라이스로서의 헤드**. `MultiHeadAttention`은 쿼리, 키, 값 각각에 대해 너비 $d$ 인 투영 하나를 계산하고 `split_heads`로 이를 헤드들로 분할합니다.
    1. 헤드 $i$ 는 `W_q`, `W_k`, `W_v` 출력 특성의 한 슬라이스를 소유합니다. `W_o`의 어느 입력 특성이 해당 헤드의 출력을 받는지 구하십시오. 헤드들에 대해 루프를 돌며 슬라이스된 투영을 적용하고 헤드마다 `d2l.DotProductAttention`을 한 번씩 호출하는 순전파 패스를 작성하십시오. 패딩 마스크가 있는 무작위 입력에서 드롭아웃 0인 `MultiHeadAttention`과 일치함을 확인하고, 이 루프를 `num_kv_heads < num_heads`로 확장하십시오.
    1. `split_heads`의 본문을 동일한 형상의 텐서를 반환하는 `X.reshape(X.shape[0], num_heads, X.shape[1], -1)`로 교체하십시오. 이제 각 "헤드"가 어떤 숫자들을 담게 되는지 설명하고, 무작위 입력에서 출력이 달라짐을 보인 뒤 왜 어떤 형상 검사도 이 실수를 잡아낼 수 없는지 설명하십시오. 만약 두 버전의 결과가 일치하는 입력 길이와 너비가 있다면 어떤 경우입니까?

<!--en:88289fc0-->
1. **소스 순열 변환하기**. 교차 어텐션에서 쿼리는 $\mathbf{A} \in \mathbb{R}^{n \times d}$ 에서, 키와 값은 $\mathbf{B} \in \mathbb{R}^{m \times d}$ 에서 나오며 둘 다 위치 정보를 담고 있지 않다고 합시다. $\boldsymbol{\Pi}$ 를 $m \times m$ 순열 행렬이라 합시다.
    1. 마스크가 없을 때 키 인자와 값 인자 양쪽 모두에서 $\mathbf{B}$ 를 $\boldsymbol{\Pi}\mathbf{B}$ 로 교체하면 `MultiHeadAttention`의 출력이 변하지 않지만, 키 인자에서만 교체하면 일반적으로 출력이 변함을 보이십시오.
    1. 이제 패딩 마스크가 $\mathbf{B}$ 의 처음 $\ell$ 개 행만 유효하다고 표시한다고 합시다. 마스크를 고정한 채 두었을 때 어떤 순열들이 출력을 변화시키지 않습니까?
   :exlabel:`ex_multihead-permuting-the-source`

<!--en:eb00465c-->
1. [code] **거의 동일한 헤드들**. ● 가중치가 $(0.5 + \epsilon, 0.5 - \epsilon)$ 과 $(0.5 - \epsilon, 0.5 + \epsilon)$ 인 두 헤드는 서로 다른 두 혼합물을 공급하므로 선형 판독은 모든 $\epsilon > 0$ 에 대해 이를 정확히 역변환합니다.
    1. $2 \times 2$ 혼합 행렬을 쓰고 고윳값과 고유벡터를 계산한 뒤 조건수를 $\epsilon$ 의 함수로 나타내십시오.
    1. 두 혼합물 모두에 표준편차 $\sigma = 0.01$ 인 독립 가우시안 잡음을 더하고 $\epsilon \in \{0.4, 0.1, 0.03, 0.01, 0.003, 0.001\}$ 에 대해 `readout_error`로 오차를 측정하십시오. 로그 축 위에 $\epsilon$ 에 대한 오차를 그리고 곡선이 직선이 되는 구간의 기울기를 읽은 뒤 (a)의 조건수로 이를 설명하십시오.
    1. 막 초기화된 층의 모든 헤드는 동시 복사 과제의 두 위치에 $(0.5, 0.5)$ 에 가까운 가중치를 부여합니다. 20스텝마다 상대 오차와 각 헤드의 가중치를 기록하도록 `train_copy_both`를 수정하고 $H = 2$ 에 대해 둘 다 그리십시오. 혼합 행렬의 조건수를 사용해 처음 몇백 스텝 동안의 오차 곡선 모양을 설명하십시오. $H = 8$ 에서 반복하고 최종 헤드들을 거의 원-핫인 헤드, 소프트하지만 구별되는 헤드, 다른 헤드와 거의 중복되는 헤드로 분류하십시오.
   :exlabel:`ex_multihead-nearly-identical-heads`

<!--en:9c826093-->
1. **하한이 세는 것**. ● :numref:`subsec_one-mixture-bottleneck` 의 명제는 소프트맥스 가중치를 고정했지만, 그 오차 하한은 더 약한 사실—판독 층이 단일 벡터 $\mathbf{m} \in \mathbb{R}^{d_v}$ 만 받아 목표 $\mathbf{t} \in \mathbb{R}^{2d_v}$ 를 만들어야 한다는 점—에 기반합니다.
    1. $\mathbf{m} \in \mathbb{R}^{d_v}$ 를 가중치가 값에 의존하는 혼합물을 포함한 $\mathbf{v}_1$ 과 $\mathbf{v}_2$ 의 임의의 함수라 하고, $\mathbf{W}_o \in \mathbb{R}^{d_v \times 2d_v}$ 를 임의의 행렬이라 합시다. 다음 부등식을 보이십시오.
       $$\mathbb{E}\,\|\mathbf{m}\mathbf{W}_o - \mathbf{t}\|^2 \geq \tfrac{1}{2}\, \mathbb{E}\,\|\mathbf{t}\|^2.$$
       이로부터 판독이 선형이고 $d_v$ 개의 숫자만 받는 한 내용 의존적 키, 추가 층, 잔차 연결을 도입해도 이 하한이 그대로 유지됨을 결론지으십시오.
    1. 너비 $d_h = d/2$ 인 두 헤드를 가진 너비 $d$ 의 층이 0으로 패딩해 너비 $d$ 로 만든 값 $\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{R}^{d/2}$ 를 입력받는다고 합시다. 과제를 정확히 푸는 각 헤드의 어텐션 가중치, 값 투영 $\mathbf{W}_i^{(v)}$, 출력 투영 $\mathbf{W}_o$ 를 제시하고 :numref:`subsec_copy-both-learned` 에서 출력된 가중치들과 비교하십시오.
    1. 명제를 독립 표준 가우시안 값 $\mathbf{v}_1, \ldots, \mathbf{v}_k \in \mathbb{R}^{d_v}$ 를 가진 $k$ 개의 소스 위치와 목표 $[\mathbf{v}_1; \ldots; \mathbf{v}_k]$ 로 일반화하십시오. $H$ 개의 헤드 각각이 값들에 고정 가중치를 적용하고, 헤드 $i$ 의 가중치가 행렬 $\mathbf{A} \in \mathbb{R}^{H \times k}$ 의 $i$ 번째 행을 이루며, 선형 판독이 $H$ 개의 혼합물을 모두 본다고 합시다. 최적 상대 제곱 오차가
       $$1 - \frac{\operatorname{rank}(\mathbf{A})}{k},$$
       임을 보이고, 모든 성분이 양수인 소프트맥스 가중치로도 $\operatorname{rank}(\mathbf{A}) = \min(H, k)$ 를 달성할 수 있음을 보이십시오.
   :exlabel:`ex_multihead-what-the-bound-counts`

<!--en:a3a272ee-->
1. [code] **동시 복사 과제에서의 키·값 공유**. ● 너비 $d$ 인 층이 너비 $d_h = d/H$ 인 쿼리 헤드 $H$ 개와 $H_\textrm{kv} < H$ 개의 키–값 헤드를 가진다고 합시다.
    1. :exref:`ex_multihead-what-the-bound-counts` 의 차원 계산을 사용하여 $H_\textrm{kv} d_h \ge d_v$ 일 때만 과제를 풀 수 있으며 이 조건이 충분조건도 됨을 보이십시오.
    1. 두 쿼리 헤드가 하나의 키–값 헤드를 공유하는 `train_copy_both(2, 1)`로 층을 훈련하십시오. 두 헤드 사이에서 서로 다른 매개변수와 공유되는 매개변수를 찾고, 왜 차이가 바로 그곳에 있어야 하는지 동시 복사 과제의 관점에서 설명하십시오.
   :exlabel:`ex_multihead-sharing-keys-and-values`

<!--en:8c0660d6-->
[토론](https://d2l.discourse.group/t/36770)

<!--en:fb0a1644-->
셀프 어텐션, 멀티헤드 어텐션 및 키–값 공유<br>**셀프 어텐션 · 단일 헤드 혼합 병목 · 병렬 부분공간 헤드 · FLOP 및 매개변수 수 · GQA 및 MQA**

<!--en:629dbed1-->
::: {.slide title="하나의 시퀀스가 여러 방식으로 자기 자신을 쿼리해야 하는 이유"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:913159b7-->
- **다중 구문 논항:** "*Alice gave Bob the book*"에서 동사 *gave*를 해석하려면 준 사람(*Alice*), 받은 사람(*Bob*), 대상 사물(*book*)을 식별해야 합니다.

<!--en:b1a1ec0c-->
- **단일 헤드 병목:** 단일 어텐션 헤드는 쿼리당 *단 하나의* 확률 분포를 계산하고 하나로 섞인 단일 벡터(GPT-2 small에서는 $64$ 개의 부동소수점 수)를 반환하여 어텐션한 모든 논항을 평균 내 버립니다.

<!--en:289c384d-->
- **병렬 부분공간 헤드:** $H$ 개의 독립 조회를 병렬로 실행하면 하나의 토큰이 여러 서로 다른 논항을 동시에 인출할 수 있습니다.

<!--en:23178c32-->
::: {.slide title="셀프 어텐션: 토큰당 세 개의 학습된 투영"}

<!--en:bbfaf4b0-->
[셀프 어텐션 정식화]{.kicker}

<!--en:860561a9-->
- **단일 입력 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 으로부터의 세 가지 역할:**
  $$\textrm{SelfAttention}(\mathbf{X}) = \mathrm{softmax}\!\left(\frac{(\mathbf{X}\mathbf{W}_q)(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v$$

<!--en:99dc0daf-->
- **쿼리($\mathbf{q}_i = \mathbf{x}_i \mathbf{W}_q$):** 위치 $i$ 가 어떤 문맥 특성을 찾는지 지정합니다.

<!--en:1ea92cb9-->
- **키($\mathbf{k}_j = \mathbf{x}_j \mathbf{W}_k$) 및 값($\mathbf{v}_j = \mathbf{x}_j \mathbf{W}_v$):** 위치 $j$ 가 무엇을 알리고 선택되었을 때 어떤 내용 벡터를 반환하는지 지정합니다.

<!--en:8852c9e9-->
::: {.slide title="쿼리와 키에 별도의 행렬이 필요한 이유"}

<!--en:ecf8bbbc-->
[조회의 비대칭성]{.kicker}

<!--en:75e169c3-->
- **대칭 양의 준정부호 함정($\mathbf{W}_q = \mathbf{W}_k = \mathbf{W}$):** $\mathbf{u}_i = \mathbf{x}_i \mathbf{W}$ 로 두면 점수 행렬 $s_{ij} = \mathbf{u}_i^\top \mathbf{u}_j / \sqrt{d_h}$ 가 대칭 양의 준정부호 행렬이 됩니다.

<!--en:cd99b9cb-->
- **코시–슈바르츠 자기 친화도 상한:**
  $$s_{ij} \le \sqrt{s_{ii}\,s_{jj}}$$

<!--en:2cc5405c-->
- **언어학적 실패 양상:** 점수가 대칭($s_{ij} = s_{ji}$)이 되고 $s_{ij} \le \max(s_{ii}, s_{jj})$ 이므로 동사와 명사가 *서로를* 자기 자신보다 더 선호할 수 없습니다. 분리된 $\mathbf{W}_q \neq \mathbf{W}_k$ 는 두 제약을 모두 제거합니다.

<!--en:28f93a01-->
::: {.slide title="계산 예제: 다섯 단어 문장 위의 단일 헤드"}

<!--en:97c38671-->
[셀프 어텐션 추적]{.kicker}

<!--en:02917136-->
"*Alice gave Bob the book*"의 각 단어를 $4\text{D}$ 원-핫 문법 역할과 $5\text{D}$ 원-핫 단어 지시 벡터를 이어 붙인 $9\text{D}$ 벡터로 나타내고 헤드 너비를 $d_h = 2$ 로 둡니다.

<!--en:861bbde8-->
| 토큰 | 문법 역할 | 쿼리 $\mathbf{x}_i\mathbf{W}_q$ | 키 $\mathbf{x}_i\mathbf{W}_k$ |

<!--en:8f58c532-->
| *Alice, Bob* | 사람 | $(1, -1)$ | $(1, 1)$ |

<!--en:a78be9d0-->
| *gave* | 동작(동사) | $(1, 1)$ | $(1, -1)$ |

<!--en:a27ce4fd-->
| *book* | 사물 | $(1, -1)$ | $(1, 1)$ |

<!--en:cbe2064b-->
| *the* | 기능어 | $(0, 0)$ | $(0, 0)$ |

<!--en:f527de4c-->
- **동사 *gave* 점수 계산:** 쿼리 $(1, 1)$ 은 각 명사의 키 $(1, 1)$ 과 점곱 $2$, *gave* 및 *the*와는 점곱 $0$ 을 가집니다.

<!--en:3b0018f6-->
- **스케일링 및 소프트맥스:** $\sqrt{2}$ 로 나누면 세 명사에서 $1.41$, 나머지에서 $0$ 이 되어 명사당 $e^{1.41}/(3e^{1.41}+2) \approx \mathbf{0.29}$, *gave*와 *the*에서 $\mathbf{0.07}$ 의 가중치를 산출합니다.

<!--en:ea20b190-->
::: {.slide title="'Alice gave Bob the book' 위의 단일 헤드 시각화"}

<!--en:064c597f-->
[기하학 및 인과적 마스킹]{.kicker}

<!--en:aba99a9a-->
![다섯 단어 전체에 대해 "gave"의 점수를 매기는 단일 셀프 어텐션 헤드.](../img/mdl-attention-self-attention.svg){.nostretch width=90%}

<!--en:e9abe0bc-->
::: {.slide title="'Alice gave Bob the book' 위의 단일 헤드 계산"}

<!--en:064c597f-2-->
[기하학 및 인과적 마스킹]{.kicker}

<!--en:92f06108-->
::: {.slide title="단일 헤드 병목: 동시 복사 과제"}

<!--en:b8e68af2-->
[정보이론적 한계]{.kicker}

<!--en:cb15d985-->
앞선 문장에서 *gave*는 균등 혼합물 $0.29\,\mathbf{v}_{\textrm{Alice}} + 0.29\,\mathbf{v}_{\textrm{Bob}} + 0.29\,\mathbf{v}_{\textrm{book}}$ 을 받았습니다. 왜 단일 헤드가 다중 논항을 분리해 낼 수 없는지 정량화하기 위해 **동시 복사 과제**(copy-both task)를 정의합니다.

<!--en:bb10351d-->
- **설정:** 두 소스 위치가 고정된 위치 전용 키와 함께 독립 가우시안 값 $\mathbf{v}_1, \mathbf{v}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_v})$ 를 담고, 단일 쿼리가 선형 판독을 통해 $\mathbf{t} = [\mathbf{v}_1; \mathbf{v}_2] \in \mathbb{R}^{2d_v}$ 를 출력해야 합니다.

<!--en:141693ee-->
- **단일 혼합 병목:** 키가 고정되어 있으므로 단일 헤드는 고정 가중치 $(\alpha_1, \alpha_2)$ 를 부여하고 판독 층에 *단 하나의* $d_v$-차원 벡터 $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$ 만 건네줍니다.

<!--en:3cb86014-->
![단일 헤드는 하나로 섞인 혼합물을 만들지만 두 헤드는 독립적인 두 혼합물을 공급합니다.](../img/mdl-attention-one-head-averages.svg){.nostretch width=100%}

<!--en:71066c75-->
::: {.slide title="정리: 모든 단일 헤드는 분산의 절반을 잃습니다"}

<!--en:4967cfe6-->
[하한 증명]{.kicker}

<!--en:48151b9e-->
- **최적 베이즈 추정량:** $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$ 가 주어졌을 때 $\mathbf{v}_1$ 의 최소 MSE 추정량은 $\mathbb{E}[\mathbf{v}_1 \mid \mathbf{m}] = \frac{\alpha_1}{\alpha_1^2 + \alpha_2^2}\,\mathbf{m}$ 이며 잔차 분산 $\frac{\alpha_2^2}{\alpha_1^2 + \alpha_2^2}$ 를 남깁니다.

<!--en:878adbad-->
- **오차 보존:** $\mathbf{v}_2$ 추정은 잔차 분산 $\frac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2}$ 를 남기며, 두 잔차 분산의 합은 목표 분산 $2$ 중 $1$ 이 되어 *모든* $(\alpha_1, \alpha_2)$ 에서 상대 MSE **$1/2$**(RMS 오차 $\sqrt{1/2} \approx 0.707$)가 발생합니다.

<!--en:1c8e1201-->
- **정확히 역변환하는 두 헤드:** 서로 다른 두 가중치 분포는 가역 $2 \times 2$ 혼합 행렬을 이룹니다.

<!--en:6d32d664-->
::: {.slide title="기계 정밀도로 혼합을 역변환하는 두 개의 헤드"}

<!--en:63718f6d-->
[실험적 검증]{.kicker}

<!--en:4b35ed12-->
서로 다른 가중치 분포($(0.88, 0.12)$ 와 $(0.12, 0.88)$ 같은 소프트 분포 포함)를 가진 두 헤드는 선형 판독이 `float32` 정밀도로 역변환할 수 있는 선형 독립 혼합물 두 개 $[\mathbf{m}_1; \mathbf{m}_2] \in \mathbb{R}^{2d_v}$ 를 공급합니다.

<!--en:867609d4-->
독립적인 $d_v$-차원 값 $k$ 개를 복원하려면 두 가지 자원이 동시에 필요합니다: (1) **최소 $k$ 개의 선형 독립 어텐션 가중치 분포**($\operatorname{rank}(\mathbf{A}) = k$), 그리고 (2) **최소 $k\,d_v$ 개의 총 출력 좌표**(여유 공간).

<!--en:35d1c339-->
::: {.slide title="멀티헤드 어텐션: 병렬 부분공간 조회"}

<!--en:63cf87bb-->
[멀티헤드 아키텍처]{.kicker}

<!--en:72ec7b7c-->
- **부분공간 투영($i = 1, \ldots, H$):** 각 헤드 $i$ 는 $\mathbf{W}_i^{(q)}, \mathbf{W}_i^{(k)}, \mathbf{W}_i^{(v)} \in \mathbb{R}^{d \times d_h}$ 를 통해 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 를 너비 $d_h = d/H$ 로 투영합니다.
  $$\mathbf{Z}_i = \mathrm{softmax}\!\left(\frac{(\mathbf{X}\mathbf{W}_i^{(q)})(\mathbf{X}\mathbf{W}_i^{(k)})^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_i^{(v)}$$

<!--en:f5f4b316-->
- **연결 및 출력 투영:** $H$ 개의 헤드 출력을 모두 $n \times H d_h$ 로 이어 붙인 뒤 $\mathbf{W}_o \in \mathbb{R}^{H d_h \times d}$ 로 헤드 간 정보를 혼합합니다.
  $$\textrm{MHA}(\mathbf{X}) = [\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\,\mathbf{W}_o \in \mathbb{R}^{n \times d}$$

<!--en:097d2bc0-->
![멀티헤드 어텐션은 H개의 병렬 부분공간 조회를 실행하고 이어 붙인 출력을 투영합니다.](../img/mdl-attention-multi-head.svg){.nostretch width=100%}

<!--en:2ae790b2-->
::: {.slide title="H와 무관한 매개변수 수와 FLOP 수"}

<!--en:0b56ca18-->
[연산 복잡도]{.kicker}

<!--en:f70d4a42-->
- **주요 복잡도($d_h = d / H$ 일 때):**
  $$\textrm{Params} = 4d^2, \qquad \textrm{FLOPs} = 8nd^2 + 4n^2 d$$

<!--en:652f4034-->
- **GPT-2 Small 단일 층($d = 768, n = 1{,}024$):** 매개변수 $2.36\text{M}$ 개, 투영에 $4.83\text{ GFLOPs}$, 점수 계산 및 값 혼합에 $3.22\text{ GFLOPs}$ 가 들며 $H = 1$ 이든 $H = 12$ 이든 동일합니다.

<!--en:b6e0d5c7-->
- **왜 $H = d$($d_h = 1$)로 두지 않을까요?** $d_h = 1$ 이면 스칼라 점수 $q_i k_j$ 가 $k_j$ 에 단조여서 쿼리가 양극단 키에만 집중할 수 있기 때문입니다.

<!--en:08ed6180-->
::: {.slide title="합성곱, 순환 및 어텐션의 비교"}

<!--en:4bd45711-->
[시퀀스 층 분류]{.kicker}

<!--en:3ab708a0-->
| 층 유형 | FLOP 복잡도 | 순차 스텝 수 | 최대 경로 길이 |

<!--en:425f27f4-->
| **1차원 합성곱 (커널 $k$)** | $O(knd^2)$ | $O(1)$ | $O(n/k)$ |

<!--en:638c75be-->
| **순환 (RNN)** | $O(nd^2)$ | $O(n)$ | $O(n)$ |

<!--en:93ee534e-->
| **셀프 어텐션** | $O(nd^2 + n^2d)$ | **$O(1)$** | **$O(1)$** |

<!--en:5aed5527-->
- 셀프 어텐션은 $O(1)$ 병렬 훈련 깊이와 $O(1)$ 직접 토큰 간 경로 길이를 동시에 달성하며, $4n^2d$ 항은 $n > 2d$ 일 때만 $8nd^2$ 을 추월합니다.

<!--en:370a67c4-->
![합성곱, 순환 및 셀프 어텐션의 연결성, 경로 길이, 병렬성 비교.](../img/mdl-attention-cnn-rnn-self-attention.svg){.nostretch width=100%}

<!--en:fa2722e1-->
::: {.slide title="텐서 형상 변환과 전치를 통한 헤드 벡터화"}

<!--en:db66b284-->
[배치화된 헤드 축]{.kicker}

<!--en:ddaf6310-->
- 파이썬 루프에서 $H$ 개의 개별 행렬 곱셈을 실행하는 대신 모든 헤드를 한 번에 `(batch, n, H * d_h)`로 투영합니다.

<!--en:55afb9a1-->
- **`split_heads`:** 특성 축을 `(batch, n, H, d_h)`로 재구성하고 축 `1`과 `2`를 전치해 `(batch, H, n, d_h)`로 만들어 `H`가 배치 차원으로 작동하게 합니다.

<!--en:334952a6-->
- **`merge_heads`:** $\mathbf{W}_o$ 직전에 축 `1`과 `2`를 다시 맞바꾸고 `(H, d_h)`를 `H * d_h`로 평탄화합니다.

<!--en:6af436e6-->
![투영된 (n, d) 텐서를 너비 d_h = d/H인 H개의 헤드로 분할하기.](../img/mdl-attention-head-split.svg){.nostretch width=100%}

<!--en:ce33121d-->
::: {.slide title="MultiHeadAttention 구현하기"}

<!--en:f18ec381-->
[모듈 구현]{.kicker}

<!--en:ca0b4701-->
하나의 모듈로 멀티헤드(`num_kv_heads = num_heads`)와 그룹 쿼리 어텐션(`num_kv_heads < num_heads`)을 모두 처리합니다. 생성자는 `num_kv_heads`에 맞춰 키와 값 투영 크기를 잡습니다.

<!--en:df85fa8b-->
::: {.slide title="MultiHeadAttention 구현하기 (계속)"}

<!--en:f18ec381-2-->
[모듈 구현]{.kicker}

<!--en:03e5b86b-->
순전파 패스는 헤드를 분할하고 각 키–값 헤드를 해당 쿼리 그룹에 반복 복제한 뒤 어텐션을 수행합니다.

<!--en:9c538dbd-->
::: {.slide title="함정: (B, H, n, d_h)로 곧장 재구성하기"}

<!--en:8d193ffc-->
[소리 없는 텐서 버그]{.kicker}

<!--en:9095a8ae-->
- **올바른 방법(재구성 후 축 1과 2 교환):** 각 토큰의 $d$-벡터를 너비 $d_h$ 인 $H$ 개 블록으로 분할합니다.

<!--en:97d83595-->
- **버그 코드(`X.reshape(B, H, n, d_h)`):** 메모리가 시퀀스 축 $n$ 을 따라 행 우선(row-major)으로 배치되어 있으므로 곧바로 재구성하면 처음 $n/H$ 개의 *토큰*이 "헤드 0"에 묶여 버립니다.

<!--en:8c07284f-->
- **교묘한 형상 일치:** 두 방식 모두 `(B, H, n, d_h)`를 반환하므로 어떤 형상 검사로도 버그를 잡지 못합니다.

<!--en:cd3e01aa-->
::: {.slide title="동시 복사 과제에서 훈련된 멀티헤드 층"}

<!--en:63718f6d-2-->
[실험적 검증]{.kicker}

<!--en:34c1f832-->
동시 복사 과제에서 `MultiHeadAttention`($d = 16$, $16$ 으로 패딩된 값 $d_v = 8$, 모든 모델이 동일하게 $4 \times 16^2 = 1{,}024$ 개 매개변수 보유)을 $2{,}000$ Adam 스텝 동안 훈련합니다.

<!--en:b7a9f3b2-->
- **$H = 1$ 헤드:** 정리와 정확히 일치하게 $(0.50, 0.50)$ 부근의 어텐션 가중치와 함께 상대 오차 $0.71 \approx \sqrt{1/2}$ 에서 정체됩니다.

<!--en:c5aa7129-->
- **$H \in \{2, 4\}$ 헤드:** 자동으로 역할을 분담하여(한 헤드는 $\mathbf{v}_1$ 에 $> 0.80$, 다른 헤드는 $\mathbf{v}_1$ 에 $< 0.20$ 가중치 부여) 상대 오차를 `float32` 반올림 오차($\sim 10^{-7}$)까지 낮춥니다.

<!--en:6e99c590-->
::: {.slide title="그룹 쿼리(GQA) 및 멀티 쿼리 어텐션(MQA)"}

<!--en:88e40e22-->
[키–값 헤드 공유]{.kicker}

<!--en:6067d522-->
- **생성 시점 병목:** 자기회귀 디코딩은 과거의 키와 값을 GPU 메모리에 캐싱합니다(층당 토큰당 $2 \cdot H \cdot d_h$ 개의 부동소수점 수).

<!--en:5e53a177-->
- **GQA($H_{\textrm{kv}} < H$) 및 MQA($H_{\textrm{kv}} = 1$):** $H / H_{\textrm{kv}}$ 개의 쿼리 헤드 그룹마다 하나의 키–값 헤드를 공유하여 KV 캐시를 $H / H_{\textrm{kv}}$ 배 절감합니다(예: 16비트 GPT-2 small에서 $12 \to 4$ 로 줄이면 토큰당 $36\text{ KiB} \to 12\text{ KiB}$).

<!--en:e79e3c2e-->
- **부분공간 용량 조건:** 공유 값 헤드는 토큰당 $H_{\textrm{kv}} d_h$ 개의 좌표를 생성하므로 $d_v$-차원 값을 복사하려면 $H_{\textrm{kv}} d_h \ge d_v$ 가 필요합니다.

<!--en:11758bf4-->
![MHA, GQA 및 MQA의 키–값 헤드 공유 토폴로지.](../img/mdl-transformers-gqa.svg){.nostretch width=100%}

<!--en:eb302660-->
::: {.slide title="동시 복사 과제에서 키–값 헤드 공유 검증하기"}

<!--en:63a4df4c-->
[GQA 및 MQA 실험]{.kicker}

<!--en:3d36885e-->
$d = 16$, $d_v = 8$ 에서 $(H, H_{\textrm{kv}}) \in \{(2, 1), (4, 2), (4, 1)\}$ 을 평가하면 부분공간 용량 임곗값 $H_{\textrm{kv}} d_h \ge d_v$ 가 검증됩니다.

<!--en:656fed8b-->
- **충분한 값 너비($(2, 1)$ 및 $(4, 2)$):** 둘 다 $H_{\textrm{kv}} d_h = 8 = d_v$ 를 만족하며 $1{,}024$ 개 대신 단 $768$ 개의 매개변수만으로 동시 복사 과제를 기계 정밀도($\sim 10^{-7}$)까지 해결합니다.

<!--en:17410334-->
- **값 병목($(4, 1)$):** 네 개의 쿼리 헤드(서로 다른 네 가중치 분포)를 가졌으나 공유 값 좌표가 $H_{\textrm{kv}} d_h = 1 \times 4 = 4 < 8$ 개뿐이어서 다시 $0.71$ 오차 하한으로 돌아갑니다.

<!--en:cf220479-->
::: {.slide title="셀프 어텐션 대 교차 어텐션"}

<!--en:0bb26711-->
[입력 라우팅]{.kicker}

<!--en:2bb81190-->
- **셀프 어텐션(`attention(X, X, X)`):** 쿼리, 키, 값이 모두 동일한 시퀀스 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 에서 나오며 $n \times n$ 점수 행렬을 만듭니다.

<!--en:1a3e9b40-->
- **교차 어텐션(`attention(A, B, B)`):** 쿼리는 타깃 $\mathbf{A} \in \mathbb{R}^{n \times d}$ 에서, 키와 값은 소스 $\mathbf{B} \in \mathbb{R}^{m \times d}$ 에서 나오며 $n \times m$ 점수 행렬을 만듭니다.

<!--en:2d72d086-->
- **소스 순열 불변성:** 마스킹 없는 교차 어텐션에서 $\mathbf{B} \mapsto \boldsymbol{\Pi}\mathbf{B}$ 로 행 순서를 바꾸어도 $\mathbf{A}$ 의 모든 쿼리 출력은 변하지 않습니다.

<!--en:21aa31d3-->
::: {.slide title="개념 점검: 헤드, FLOPs 및 GQA 용량"}

<!--en:929b7671-->
[개념 점검]{.kicker}

<!--en:805ea78e-->
멀티헤드 스케일링과 용량 한계에 대한 이해도를 점검해 보십시오.

<!--en:5f1d915c-->
1. **FLOP 교차점:** 은닉 너비 $d = 4{,}096$, 헤드 수 $H = 32$($d_h = 128$)인 층에서 이차 점수·혼합 FLOP 수($4n^2 d$)가 선형 QKVO 투영 FLOP 수($8nd^2$)와 같아지는 시퀀스 길이 $n$ 은 얼마입니까? $H$ 를 $64$ 로 바꾸면 이 교차점이 달라집니까?

<!--en:ef42c541-->
2. **일반 $k$-값 복사 하한:** 단일 쿼리가 고정 어텐션 가중치 행렬 $\mathbf{A} \in \mathbb{R}^{H \times k}$ 를 갖는 $H$ 개의 헤드를 사용해 독립 가우시안 값 $k$ 개 $[\mathbf{v}_1; \ldots; \mathbf{v}_k]$ 를 인출할 때 최소 상대 제곱 오차는 얼마입니까?

<!--en:9fe3f06f-->
3. **어순 불변성:** *Alice*와 *Bob*을 맞바꾸어 "*Bob gave Alice the book*"을 만들면 $H = 12$ 헤드일 때 마스킹 없는 셀프 어텐션의 *gave* 위치 출력이 변합니까?

<!--en:557b98b6-->
**정답:**

<!--en:95eb8e22-->
1. **$n = 2d = 8{,}192$ 토큰**입니다($4n^2d = 8nd^2 \iff n = 2d$). $H$ 를 $64$ 로 바꾸어도 두 주요 FLOP 수와 교차점 모두 변하지 않습니다.

<!--en:205a0e31-->
2. (출력 여유 공간 $H d_h \ge k d_v$ 가 보장될 때) **$1 - \operatorname{rank}(\mathbf{A}) / k$** 입니다. $H = 1$, $k = 2$ 이면 $\operatorname{rank}(\mathbf{A}) = 1$ 이므로 $1 - 1/2 = 1/2$ 이 됩니다.

<!--en:abe3e9d3-->
3. **변하지 않습니다.** 두 토큰을 맞바꾸면 모든 헤드에서 두 토큰의 키와 값이 함께 순열 변환되므로 *gave*에서의 가중합은 완전히 동일하며, 이것이 위치 인코딩(§{sec_positional-information})의 동기가 됩니다.

<!--en:0492d443-->
::: {.slide title="요약: 셀프 어텐션과 멀티헤드 어텐션"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:f1d94201-->
| 개념 / 변형 | 수학적 형태 / 차원 | 매개변수 및 FLOPs | 핵심 역량 / 병목 |

<!--en:b08a16e8-->
| **단일 헤드 ($H=1$)** | $\mathrm{softmax}\!\left(\frac{\mathbf{X}\mathbf{W}_q(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v$ | $3d d_h$ 매개변수; $O(nd d_h + n^2 d_h)$ | 쿼리당 혼합물 1개 형성; 2-값 복사에서 $\ge 1/2$ MSE |

<!--en:9bf608b4-->
| **분리된 $\mathbf{W}_q \neq \mathbf{W}_k$** | 비대칭 점수 행렬 $\mathbf{Q}\mathbf{K}^\top$ | 쿼리와 키 부분공간 분리 | 공유 사상의 양의 준정부호 상한 $s_{ij} \le \sqrt{s_{ii}s_{jj}}$ 탈피 |

<!--en:cdfc0045-->
| **멀티헤드 (MHA)** | $[\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\mathbf{W}_o$, $d_h = d/H$ | **$4d^2$ 매개변수; $8nd^2 + 4n^2d$ FLOPs** | $H$ 에 무관한 비용으로 쿼리당 $H$ 개의 고유 혼합물 형성 |

<!--en:3d0b6926-->
| **그룹 쿼리 (GQA)** | $H$ 개 쿼리 헤드가 $H_{\textrm{kv}}$ 개 KV 헤드 공유 | $(2 + 2 H_{\textrm{kv}}/H)d^2$ 매개변수 | 생성 KV 캐시 $H/H_{\textrm{kv}}$ 배 절감; $H_{\textrm{kv}}d_h \ge d_v$ 필요 |

<!--en:a1ea2100-->
| **멀티 쿼리 (MQA)** | 모든 $H$ 개 쿼리 헤드가 $H_{\textrm{kv}} = 1$ KV 헤드 공유 | $(2 + 2/H)d^2$ 매개변수 | 최대 $H\times$ KV 캐시 절감 |

<!--en:a2172bd7-->
| **교차 어텐션** | `attention(A, B, B)` ($n$ 쿼리, $m$ 키) | $O((n+m)d^2 + nmd)$ FLOPs | 소스 $\mathbf{B}$ 에서 타깃 $\mathbf{A}$ 로 정보 라우팅 |
