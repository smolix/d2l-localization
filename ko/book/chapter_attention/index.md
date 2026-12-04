<!--en:837bd13b-->
# 어텐션 메커니즘

<!--en:86a1bc05-->
:numref:`chap_rnn` 의 순환 모델은 시퀀스를 한 번에 토큰 하나씩 읽으며 지금까지 본 모든 내용을 고정 크기의 은닉 상태로 압축합니다. 만약 긴 문서 끝부분의 예측이 첫 번째 문단의 세부 정보에 의존한다면, 순환 신경망은 그 정보가 나중에 필요해질 줄도 모른 채 훨씬 앞서 은닉 상태에 기록해 두었어야 합니다. 과거 이력을 단일 벡터로 압축하는 대신 모든 위치의 표현을 그대로 유지해 두고 현재 예측이 요구하는 정보만 선택적으로 인출할 수는 없을까요?

<!--en:07ae40d2-->
*어텐션*(attention)이 바로 이 일을 수행합니다. 매 조회마다 현재 위치가 찾고자 하는 대상을 나타내는 *쿼리*(query) 벡터를 모든 후보 위치의 *키*(key) 벡터와 대조해 점수를 매깁니다. 소프트맥스가 이 점수들을 합이 1인 음이 아닌 가중치로 변환하면, 층은 해당 위치들에 저장된 *값*(value) 벡터들의 가중 평균을 반환합니다. 가중 평균은 매끄러운 연산이므로 경사 하강법으로 쿼리, 키, 값을 생성하는 투영 행렬들을 엔드투엔드로 훈련할 수 있습니다. 이러한 조회를 여러 개 병렬로 실행하면 *멀티헤드 어텐션*(multi-head attention)을 얻습니다. 디코더가 모든 원문 단어를 직접 참조할 수 있도록 신경망 기계 번역을 위해 처음 도입된 어텐션 :cite:`Bahdanau.Cho.Bengio.2014` 은 트랜스포머 :cite:`Vaswani.Shazeer.Parmar.ea.2017` 에서 유일한 위치 혼합 연산으로 자리 잡았습니다.

<!--en:ffdd19f3-->
순환 연산을 모든 쌍 조회(all-pairs lookup)로 대체하면 세 가지 새로운 과제가 등장합니다.

<!--en:1cf1e970-->
1. **순서 불감증(order blindness):** 가중합은 입력의 순열에 불변이므로 위치 정보를 명시적으로 주입해야 합니다.

<!--en:b0f30b52-->
2. **이차 스케일링:** $n$ 개 토큰의 모든 쌍에 점수를 매기려면 $O(n^2)$ 의 연산과 메모리가 필요하므로, IO 인지 정확 커널과 준이차(sub-quadratic) 근사 기법이 모두 요구됩니다.

<!--en:4e253e03-->
3. **기계론적 해석:** 어텐션 가중치는 헤드가 *어디를* 읽는지만 보여줄 뿐 층을 가로질러 *무슨* 함수를 계산하는지는 알려 주지 않습니다.

<!--en:4bce203b-->
처음 세 절에서는 층을 직접 구축하며 미분 가능한 키–값 조회(:numref:`sec_queries-keys-values`), 스케일드 점곱 점수 계산과 불리언 마스킹(:numref:`sec_attention-scoring-functions`), 멀티헤드 셀프 어텐션(:numref:`sec_multihead-attention`)을 차례로 다룹니다. :numref:`sec_positional-information` 에서는 절대, 회전(RoPE), 상대(ALiBi) 위치 인코딩을 통해 시퀀스 순서를 다룹니다. 이어지는 두 절에서는 연산 규모를 다루며, :numref:`sec_attention-at-scale` 에서는 $n \times n$ 점수 행렬을 메모리에 실체화하지 않는 타일 기반 온라인 소프트맥스 커널(FlashAttention)을 유도하고 :numref:`sec_windowed-linear-attention` 에서는 슬라이딩 윈도 및 선형 어텐션 변형을 살펴봅니다. 마지막으로 :numref:`sec_what-attention-computes` 에서는 잔차 스트림, QK/OV 분해, 2층 귀납 헤드를 통해 훈련된 어텐션 회로를 분석하고, :numref:`sec_attention-further-reading` 에서는 확장 기법과 핵심 문헌을 조망합니다.

<!--en:41cabfbb-->
:numref:`chap_transformers` 의 내용으로 곧장 넘어가려는 독자는 처음 네 절과 :numref:`sec_what-attention-computes` 도입부의 잔차 스트림 정식화만 읽어도 충분하며, 연산 비용을 다루는 절들은 :numref:`sec_kv-cache` 및 :numref:`chap_modern_rnn` 의 내용과 나란히 읽을 수 있습니다.

<!--en:bb504911-->
어텐션 메커니즘: 미분 가능한 내용 기반 인출<br>**쿼리, 키 및 값 · 스케일드 점곱 · 멀티헤드 및 GQA · RoPE 및 ALiBi · FlashAttention · 선형 어텐션 · 회로**

<!--en:359d614e-->
::: {.slide title="고정 크기 상태 병목에서 직접 조회로"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:451a4c71-->
- **순환 병목:** 너비 $d = 768$(GPT-2 small)인 모델이 $n = 1{,}024$ 개의 토큰을 읽을 때 $O(n)$-스텝 그레이디언트 사슬을 거쳐 $1{,}024 \times 768 \approx 786{,}000$ 개의 이력 수치를 $768$ 개의 부동소수점 수에 우겨 넣어야 합니다.

<!--en:4aaa32a2-->
- **내용 기반 인출:** 모든 위치에 표현을 하나씩 유지하고 필요할 때 관련 문맥을 즉시 인출합니다.

<!--en:68e80f47-->
- **미분 가능한 소프트 조회:** 불연속적인 데이터베이스 매칭을 저장된 값들의 소프트맥스 가중 평균으로 대체하여 역전파로 엔드투엔드 훈련을 가능하게 합니다.

<!--en:91807bca-->
::: {.slide title="핵심 기본 연산: 쿼리, 키 및 값"}

<!--en:053f73b8-->
[핵심 메커니즘]{.kicker}

<!--en:8abcaa58-->
- **세 가지 고유한 역할:** 각 조회는 **쿼리** $\mathbf{q} \in \mathbb{R}^d$(현재 위치가 찾는 정보)를 $m$ 개의 **키** $\mathbf{k}_i \in \mathbb{R}^d$(각 후보 위치가 제공하는 정보)와 비교합니다.

<!--en:79df554e-->
- **볼록 값 혼합:** 적합도 점수 $a(\mathbf{q}, \mathbf{k}_i)$ 가 소프트맥스를 통과해 합이 $1$ 인 음이 아닌 가중치 $\alpha_i$ 를 형성합니다.
  $$\textrm{Attention}(\mathbf{q}, \mathcal{D}) = \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i$$

<!--en:92664e51-->
- **병렬 헤드:** 조회 하나가 하나의 어텐션 **헤드**를 이루며, $H$ 개의 헤드를 나란히 실행하면 토큰 하나가 여러 논항을 동시에 인출할 수 있습니다.

<!--en:058f7782-->
![소프트 조회는 쿼리를 키들과 대조해 점수를 매기고 값들의 볼록 결합을 반환합니다.](../img/mdl-attention-soft-lookup.svg){.nostretch width=100%}

<!--en:04721d10-->
::: {.slide title="모든 쌍 조회가 초래하는 세 가지 과제"}

<!--en:a83731ae-->
[아키텍처 상충 관계]{.kicker}

<!--en:1763c6c1-->
- **1. 순서 불감증:** 가중합 $\sum_i \alpha_i \mathbf{v}_i$ 는 순열 불변이어서 어순을 무시하므로 절대 위치 테이블, **RoPE**, 또는 **ALiBi**가 필요합니다(**§{sec_positional-information}**).

<!--en:d74f2d0e-->
- **2. 이차 비용:** $n$ 개 토큰의 모든 쌍을 점수화하면 $\Theta(n^2 d)$ FLOPs와 $O(n^2)$ 단순 메모리($n=128\text{K}$ 에서 $64\text{ GiB}$)가 들며, 이는 **FlashAttention**(**§{sec_attention-at-scale}**), 윈도, **선형 어텐션**(**§{sec_windowed-linear-attention}**)의 동기가 됩니다.

<!--en:022fa63b-->
- **3. 기계론적 불투명성:** 어텐션 가중치는 헤드가 *어디를* 보는지 보여줄 뿐 **QK/OV 회로**를 통해 잔차 스트림 전반에서 *무슨* 함수를 계산하는지는 보여주지 않습니다(**§{sec_what-attention-computes}**).

<!--en:0ff6467b-->
::: {.slide title="§{num:chap_attention}장 구성 및 로드맵"}

<!--en:99e0030a-->
[장 로드맵]{.kicker}

<!--en:c19c3523-->
- **파트 1: 층 구축하기(§§{sec_queries-keys-values}–§{num:sec_multihead-attention}):** 소프트 키–값 조회, Nadaraya–Watson 커널 풀링, $1/\sqrt{d}$ 스케일드 점곱 점수 계산, 불리언 마스크 대수, 멀티헤드 및 그룹 쿼리 어텐션.

<!--en:6adc4d8f-->
- **파트 2: 시퀀스 순서(§{sec_positional-information}):** 순열 등변성, 사인파 회전, **RoPE**, **ALiBi**, 제로샷 문맥 확장.

<!--en:7bce3df4-->
- **파트 3 & 파트 4: 확장성 및 회로(§§{sec_attention-at-scale}–§{num:sec_what-attention-computes}):** 블록 단위 온라인 소프트맥스(**FlashAttention**), 슬라이딩 윈도, 선형 어텐션 점화식, 2층 **귀납 헤드**.

<!--en:72b72fbb-->
::: {.slide title="실행 벤치마크 및 학습 가이드"}

<!--en:05adf916-->
[교육적 흐름]{.kicker}

<!--en:5bb5449d-->
모든 절은 실행 가능한 벤치마크에서 주장을 검증하고 기준 GPT-2 small 헤드($d = 768, H = 12, d_h = 64$)에서의 정확한 FLOPs와 바이트 수를 계산합니다.

<!--en:d79273b6-->
| 절 | 실행 벤치마크 / 모델 | 핵심 정량적 결론 |

<!--en:ba5609c8-->
| **§{sec_queries-keys-values}–§{num:sec_attention-scoring-functions}** | Nadaraya–Watson 1차원 회귀; `ToyAligner` 순열 과제 | 대역폭 $\sigma$ 와 $1/\sqrt{d}$ 가 그레이디언트 포화를 막는 소프트맥스 온도 역할을 함 |

<!--en:2e74e22e-->
| **§{sec_multihead-attention}** | *"Alice gave Bob the book"*; 가우시안 **동시 복사** 과제 | 단일 헤드는 $\ge 1/2$ 상대 MSE가 발생하나, 두 헤드는 동일한 $4d^2$ 매개변수로 $\sim 10^{-7}$ 달성 |

<!--en:d443cbff-->
| **§{sec_positional-information}** | WikiText-103 바이트 위의 `TinyCharLM` ($n = 128$ $\to$ $512$) | RoPE가 훈련 범위 내 최저 혼란도($7.3$) 기록; 저주파 쌍 보간이 $4\times$ 문맥 복구 |

<!--en:446d11f9-->
| **§{sec_attention-at-scale}–§{num:sec_windowed-linear-attention}** | 청크 온라인 소프트맥스; 최대 $n = 32\text{K}$ 융합 Flash/FlexAttention | 온라인 소프트맥스가 메모리를 $O(n^2)$ 에서 $O(n)$ 으로 절감; 윈도 $w = 128$ 이 $> 30\times$ 가속 달성 |

<!--en:e6b7ec00-->
| **§{sec_what-attention-computes}** | 가변 주기 반복 무작위 패턴 위의 `TinyCharLM` | 2블록 모델은 문맥 내 귀납 학습($\sim 90\%$ 정확도); 1블록 모델은 $\sim 10\%$ 에 정체 |

<!--en:fd9600fe-->
**§{num:chap_transformers}장(트랜스포머) 빠른 학습 경로:** **§{sec_queries-keys-values}–§{num:sec_positional-information}** 과 **§{sec_what-attention-computes}** 도입부의 잔차 스트림 부분만 먼저 읽고, **§{sec_attention-at-scale}–§{num:sec_windowed-linear-attention}** 은 KV 캐싱 및 현대적 RNN과 함께 학습하십시오.
