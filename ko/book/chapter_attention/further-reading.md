<!--en:7902ddfd-->
# 더 읽을거리

<!--en:7ca3a29b-->
앞선 절들에서는 각 층 구성 요소마다 대표적인 설계를 하나씩 다루었습니다. 소프트맥스 조회(:numref:`sec_queries-keys-values`), 스케일드 점곱 점수 계산과 마스킹(:numref:`sec_attention-scoring-functions`), 멀티헤드 및 그룹 쿼리 셀프 어텐션(:numref:`sec_multihead-attention`), 위치 인코딩(:numref:`sec_positional-information`), 타일 기반 온라인 소프트맥스(:numref:`sec_attention-at-scale`), 슬라이딩 윈도 및 선형 어텐션(:numref:`sec_windowed-linear-attention`), 그리고 기계론적 회로(:numref:`sec_what-attention-computes`)가 그것입니다. 이 절에서는 밀접하게 관련된 변형 기법, 현대 오픈 가중치 모델들의 아키텍처 개선안, 핵심 원전 문헌을 조망합니다.

<!--en:f9243964-->
## 조회와 정규화

<!--en:eacf96f0-->
### 연상 메모리로서의 어텐션

<!--en:7ac2ec98-->
:citet:`Ramsauer.Schafl.Lehner.ea.2021` 연구진은 소프트맥스 어텐션의 한 스텝이 저장 패턴을 키/값 행으로 삼는 연속 *현대적 홉필드 신경망*(modern Hopfield network)의 단일 업데이트에 해당함을 보여 고전적인 연상 메모리와 소프트맥스 어텐션을 연결했습니다. 역온도(커널 회귀의 $1/\sigma^2$, 점곱 어텐션의 $1/\sqrt{d}$)는 고정점이 개별 저장 패턴(높은 역온도)이 될지 여러 패턴에 걸친 준안정 평균(낮은 역온도)이 될지를 결정합니다. 이 관점을 통해 저자들은 BERT 같은 사전 학습 인코더의 초기 층들은 주로 넓은 평균화 영역에서 작동하는 반면 깊은 층들은 예리한 인출 영역에서 작동함을 관찰했습니다. 적응적 커널 대역폭 :cite:`Silverman86` 은 쿼리별 또는 헤드별 소프트맥스 온도에 대응합니다.

<!--en:43012c03-->
### 단조 정렬

<!--en:f1a68df5-->
:citet:`Bahdanau.Cho.Bengio.2014` 연구진이 기계 번역을 위해 제약 없는 내용 기반 정렬을 도입하기 일 년 전, :citet:`Graves.2013` 에서는 필기 합성을 위해 펜 획마다 평균 위치가 단조 전진하는 가우시안 윈도 혼합을 매개변수화한 미분 가능 *단조*(monotone) 위치 기반 어텐션 메커니즘을 도입했습니다. 이는 음성 및 필기(:cite:`rabiner1993fundamentals`)에는 잘 맞는 귀납적 편향이지만 번역에서의 어순 도치(:numref:`subsec_learned-alignment`)에는 지나치게 제한적입니다.

<!--en:eeca9527-->
### 합이 1일 필요가 없는 가중치

<!--en:2a2284eb-->
소프트맥스 행의 합은 반드시 1이어야 하므로 관련 키가 없는 쿼리는 흔히 첫 번째 토큰에 확률 질량을 쏟아부으며, 이것이 바로 :numref:`subsec_cross-attention-alignment` 및 :numref:`sec_what-attention-computes` 에서 살펴본 *어텐션 싱크*(:numref:`subsec_kv-cache-sinks` 함께 참조)입니다. :citet:`Sun.Chen.Kolter.ea.2024` 연구진은 어텐션 싱크를 암묵적 편향 항 역할을 하는 잔차 스트림 내 거대 이상치(massive outlier) 활성화와 연결하며, :citet:`Barbero.Arroyo.Gu.ea.2025` 연구진은 싱크가 무연산(no-op) 대상을 제공함으로써 깊은 장문맥 트랜스포머의 표현 붕괴를 막아 준다고 분석합니다.

<!--en:ce9a76df-->
최근의 여러 설계는 입력 토큰 싱크 없이도 헤드가 유휴 상태로 쉴 수 있도록 단위 합 제약을 완화합니다.

<!--en:09c2859d-->
* **시그모이드 어텐션**(sigmoid attention) :cite:`Ramapuram.Danieli.Dhekane.ea.2025` 은 행별 소프트맥스를 $-\log n$ 만큼 이동시킨 원소별 로지스틱 시그모이드로 대체하여 가중치를 $1/(n + 1)$ 근처에서 초기화합니다.

<!--en:749a28e7-->
* Qwen3-Next :cite:`Qwen.Team.2025` 에 사용된 **게이트형 어텐션**(gated attention) :cite:`Qiu.Wang.Zheng.ea.2025` 은 각 헤드의 소프트맥스 출력에 입력 의존적인 시그모이드 게이트를 곱합니다.

<!--en:20df9920-->
* `gpt-oss` :cite:`OpenAI.2025` 에 사용된 **학습 가능한 싱크 로짓**(learnable sink logits)은 값 벡터가 연결되지 않은 훈련 가능한 가상 키 점수를 소프트맥스 분모에 덧붙입니다.

<!--en:8a6f1e90-->
* **차동 어텐션**(differential attention) :cite:`Ye.Dong.Xia.ea.2025` 은 무관한 키들에 실리는 공통 모드 배경 가중치를 상쇄하기 위해 헤드마다 두 개의 소프트맥스 분포를 서로 뺍니다.

<!--en:c599fa90-->
## 셀프 어텐션과 다중 헤드

<!--en:56792267-->
### 기원과 헤드 중복성

<!--en:98988fa9-->
셀프 어텐션은 *내부 어텐션*(intra-attention) 순환 구조 :cite:`Cheng.Dong.Lapata.2016`, 자연어 추론을 위한 비순환 분해 가능 어텐션 :cite:`Parikh.Tackstrom.Das.ea.2016`, 다양성 페널티를 적용한 다중 행 문장 임베딩 :cite:`Lin.Feng.Santos.ea.2017` 으로부터 발전한 뒤, :citet:`Vaswani.Shazeer.Parmar.ea.2017` 연구진이 트랜스포머에서 투영 멀티헤드 셀프 어텐션으로 통합했습니다.

<!--en:c8e64bf8-->
단일 혼합 병목(:numref:`subsec_one-mixture-bottleneck`)을 극복하려면 다중 헤드가 필수적이지만, 훈련을 마친 모델은 테스트 시점에 상당한 헤드 중복성을 보이곤 합니다. :citet:`Michel.Levy.Neubig.2019` 및 :citet:`Voita.Talbot.Moiseev.ea.2019` 연구진은 위치·구문·희귀어 핵심 헤드들만 남겨 둔 채 BERT와 NMT 모델의 상당수 헤드를 사후 가지치기(pruning)해도 성능 저하가 미미함을 보였습니다. 현대 아키텍처에서는 그룹 쿼리 어텐션(:numref:`subsec_kv-head-sharing`, :numref:`sec_kv-cache-reduction`)을 통해 훈련 이전 단계에서부터 매개변수 및 캐시 효율성을 확보합니다.

<!--en:d5ac1b26-->
## 위치 표현

<!--en:1d6cd3d9-->
### 학습된 상대 위치

<!--en:b7c78f35-->
RoPE 이전에는 훈련 가능한 오프셋별 키 임베딩 :cite:`shaw2018self`, Music Transformer의 스큐 인덱싱(skew-indexed) 상대 로짓 :cite:`huang2018music`, 또는 T5의 로그 거리 버킷 스칼라 편향 :cite:`raffel2020exploring` 을 통해 상대 오프셋을 주입했습니다. 이후 ALiBi가 학습된 버킷을 고정 선형 기울기로 대체했고, RoPE가 매개변수 없는 좌표 회전을 통해 정확한 오프셋 전용 점수 의존성을 달성했습니다.

<!--en:fe39c899-->
### 훈련된 모델에서의 RoPE

<!--en:ac7d606f-->
오픈 가중치 모델들은 더 긴 문맥을 지원하기 위해 RoPE 밑(base) 주파수 $b$ 를 점진적으로 키워 왔습니다. Llama 2의 $b = 10^4$ 에서 Llama 2 Long :cite:`Xiong.Liu.Molybog.ea.2024` 및 Llama 3 :cite:`Grattafiori.Dubey.Jauhri.ea.2024` 의 $5 \times 10^5$ 로, 그리고 Gemma 3 :cite:`Gemma.Team.2025` 의 전역 층에서는 $10^6$ 까지 높아졌습니다. $b$ 를 키우면 파장이 훈련 윈도를 초과하는 저주파 영역으로 더 많은 좌표 쌍이 이동합니다(:numref:`subsec_pos-context-extension`). :citet:`Barbero.Vitvitskyi.Perivolaropoulos.ea.2025` 연구진은 훈련된 모델이 고주파 RoPE 쌍은 위치 헤드(이전 토큰 헤드 등)에 쓰고 저주파 쌍은 거의 위치 불변인 의미 채널로 활용함을 밝혔으며, 이는 극단적인 거리에서도 의미 채널이 표류하지 않도록 최저 주파수를 아예 0으로 두는 *p-RoPE*의 동기가 되었습니다. YaRN :cite:`Peng.Quesnelle.Fan.ea.2024` 을 넘어서는 사후 훈련 문맥 확장 기법으로 *LongRoPE* :cite:`Ding.Zhang.Zhang.ea.2024` 는 차원별 재스케일링 인자에 대한 진화 탐색을 통해 문맥 윈도를 최대 2M 토큰까지 확장합니다.

<!--en:7bbb09f7-->
### 길이 일반화와 장문맥 활용도

<!--en:ad37b40d-->
:citet:`Chi.Fan.Rudnicky.ea.2023` 연구진은 ALiBi의 유효 수용 영역을 분석하여 평탄한 혼란도 외삽이 장거리 인출이 아니라 국소 윈도잉 효과를 반영한다는 :numref:`subsec_pos-experiment` 의 결과를 뒷받침합니다. 위치 인코딩이 없는 인과적 모델(NoPE, :cite:`Haviv.Ram.Press.ea.2022`)에 대해 :citet:`Wang.Ji.Wu.ea.2024` 연구진은 시퀀스 길이에 따라 어텐션 엔트로피가 증가하며 헤드별 온도 스케일링으로 이를 상쇄할 수 있음을 보였고, 이 메커니즘은 Llama 4 :cite:`Meta.2025` 의 NoPE 전역 층에서 추론 시점에 사용됩니다. 마지막으로 긴 문서에서의 낮은 전체 혼란도가 전체 윈도에 걸친 효과적인 인출을 보장하지는 않습니다. :citet:`Liu.Lin.Hewitt.ea.2024` 연구진은 관련 사실이 긴 문맥의 시작이나 끝이 아니라 중간에 등장할 때 정확도가 크게 떨어지는 *"중간 소실"*(lost in the middle) 현상을 입증했습니다[(:numref:`sec_lm_long_context` 참조)]{.content-visible when-profile="staging"}.

<!--en:a4651e26-->
## 연산 비용

<!--en:b1ef82f1-->
### 초기 선형 복잡도 근사 기법

<!--en:8871cfcf-->
FlashAttention 이전에는 수많은 아키텍처가 $n \times n$ 어텐션 행렬을 근사했습니다. *Performer* :cite:`Choromanski.Likhosherstov.Dohan.ea.2021` 는 양의 직교 무작위 특성을 사용해 지수 커널을 근사했고, *Linformer* :cite:`Wang.Li.Khabsa.ea.2020` 는 저랭크 시퀀스 투영을 적용했으며, *Reformer* :cite:`Kitaev.Kaiser.Levskaya.2020` 는 지역 민감 해싱(LSH)을 사용했고, *Longformer* :cite:`beltagy2020longformer` 와 *Sparse Transformer* :cite:`child2019generating` 는 국소 윈도를 스트라이드 또는 전역 토큰과 결합했습니다(:citet:`Tay.Dehghani.Bahri.ea.2020` 서베이 참조).

<!--en:d25e4a5d-->
### 공개 모델에서의 윈도와 내용 적응적 희소성

<!--en:b8f5bee0-->
Mistral 7B :cite:`Jiang.Sablayrolles.Mensch.ea.2023` 는 모든 층에 슬라이딩 윈도를 적용했으나(이후 :cite:`Mistral.AI.2023` 에서 제거됨), 후속 아키텍처들은 국소 윈도와 주기적 전역 층을 교차 배치합니다. Gemma 2 :cite:`Gemma.Team.2024` 의 1:1, Gemma 3($w = 1{,}024$, :cite:`Gemma.Team.2025`)의 5:1, `gpt-oss` :cite:`OpenAI.2025` 의 $w = 128$ 1:1, 그리고 Llama 4 :cite:`Meta.2025` 의 청크 국소 층과 NoPE 전역 층 조합이 대표적입니다.

<!--en:baf89503-->
고정 위치 윈도를 넘어 장문맥 훈련 및 디코딩을 위한 하드웨어 정렬 *내용 기반 희소 어텐션*[(:numref:`sec_lm_sparse_attention`)]{.content-visible when-profile="staging"}도 등장했으며, *Native Sparse Attention*(NSA, :cite:`Yuan.Gao.Dai.ea.2025`), *Mixture of Block Attention*(MoBA, :cite:`Lu.Jiang.Liu.ea.2025`), *DeepSeek Sparse Attention* :cite:`Liu.Mei.Lin.ea.2025` 등이 이에 속합니다.

<!--en:97c18b6a-->
### FlashAttention-2, FlashAttention-3 및 FlexAttention

<!--en:ab2274d2-->
FlashAttention :cite:`Dao.Fu.Ermon.ea.2022` 에 이어 *FlashAttention-2* :cite:`Dao.2024` 는 쿼리 시퀀스 차원에 걸쳐 병렬화하고 키 루프가 끝날 때까지 정규화를 미룹니다. Hopper GPU에서 *FlashAttention-3* :cite:`Shah.Bikshandi.Zhang.ea.2024` 은 비동기 텐서 코어 행렬 곱셈과 워프 특화 소프트맥스 지수 연산을 중첩하고 비결맞음 직교 사전 회전을 통해 FP8을 지원합니다. *FlexAttention* :cite:`Dong.Feng.Guessous.ea.2025` 은 임의의 점수 수정 클로저와 블록 마스크를 융합 Triton 커널로 컴파일하며, 병렬 KV 캐시 디코딩 커널[(:numref:`sec_lm_decode_kernels`)]{.content-visible when-profile="staging"}은 키 축을 분할한 뒤 온라인 소프트맥스로 부분 $(m_B, s_B, \mathbf{o}_B)$ 상태들을 리듀스합니다.

<!--en:9352878e-->
### 게이트형 순환 구조와 하이브리드

<!--en:aa39988b-->
현대적인 선형 어텐션 후속 모델들은 :numref:`chap_modern_rnn` 에서 다루는 두 가지 업그레이드, 즉 (1) 데이터 의존적 망각 게이트(*게이트형 선형 어텐션*, :cite:`Yang.Wang.Shen.ea.2024`, :numref:`sec_matrix-state`)와 (2) 오차 보정 델타 업데이트(*DeltaNet*, :cite:`Schlag.Irie.Schmidhuber.2021,Yang.Wang.Zhang.ea.2024` 및 *게이트형 DeltaNet*, :cite:`Yang.Kautz.Hatamizadeh.2024`, :numref:`sec_deltanet`)로 메모리 용량 한계를 해결합니다. 상용 아키텍처들은 정확한 연상 회상을 보존하기 위해 이러한 순환 층들을 주기적인 전체 소프트맥스 어텐션 층(보통 4개 중 1개 내지 8개 중 1개 층)과 결합합니다 :cite:`Qwen.Team.2025,Kimi.Team.2025b,MiniMax.2025`(:numref:`sec_hybrids`).

<!--en:8aefd574-->
## 대규모 모델의 회로

<!--en:8e9f08c5-->
### 활성화 패칭, 중첩 및 설명 가능성

<!--en:cc29e811-->
영(0)/평균 절제(:numref:`subsec_head-ablation`)를 넘어서기 위해 *활성화 패칭*(activation patching)은 정상 실행의 활성화를 손상된 실행에 대입하여 인과 경로를 분리하며 :cite:`Meng.Bau.Andonian.ea.2022,Wang.Variengien.Conmy.ea.2023`, ACDC :cite:`Conmy.MavorParker.Lynch.ea.2023` 나 1차 근사 *기여도 패칭*(attribution patching) :cite:`Nanda.2023,Kramar.Lieberum.Shah.ea.2024,Zhang.Nanda.2024,Heimersheim.Nanda.2024` 으로 자동화됩니다. 특성의 개수가 잔차 스트림 차원을 초과할 때(*중첩*, superposition :cite:`Elhage.Hume.Olsson.ea.2022`)는 *희소 오토인코더*(sparse autoencoder)와 기여도 그래프가 다의적(polysemantic) 방향들을 단일 의미(monosemantic) 특성들로 분리해 냅니다[(:numref:`sec_lm_interpretability`)]{.content-visible when-profile="staging"} :cite:`Bricken.Templeton.Batson.ea.2023,Cunningham.Ewart.Riggs.ea.2024,Ameisen.Lindsey.Pearce.ea.2025`. 이러한 개입 도구들은 어텐션 가중치가 충실한 설명이 될 수 있는지를 둘러싼 :citet:`Jain.Wallace.2019` 및 :citet:`Wiegreffe.Pinter.2019` 사이의 고전적 논쟁도 명쾌히 정리해 줍니다.

<!--en:04fc81e2-->
### 알고리즘으로서의 문맥 내 학습

<!--en:6777c59d-->
귀납 헤드 복사 :cite:`Olsson.Elhage.Nanda.ea.2022` 와 더불어, 문맥 내 회귀 문제군 위에서 훈련된 트랜스포머는 순전파 패스 안에서 경사 하강법, 릿지 회귀, 최소제곱 해법기를 직접 구현할 수 있습니다 :cite:`Garg.Tsipras.Liang.ea.2022,Oswald.Niklasson.Randazzo.ea.2023,Akyurek.Schuurmans.Andreas.ea.2023`. 다만 일반적인 텍스트 사전 학습이 암묵적 경사 하강법을 어느 정도까지 유도하는지는 여전히 논의 중입니다 :cite:`Shen.Mishra.Khashabi.2024`.

<!--en:60b0333c-->
## 추천 자료

<!--en:e8dd6d7a-->
* **시각적 입문 자료:** 3Blue1Brown, [*Attention in Transformers, Step-by-Step*](https://www.3blue1brown.com/lessons/attention) (2024); Jay Alammar, [*The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/) (2018); Peter Bloem, [*Transformers from Scratch*](https://peterbloem.nl/blog/transformers) (2019); Lilian Weng, [*The Transformer Family Version 2.0*](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/) (2023).

<!--en:429e8694-->
* **기초 및 회로 연구 단행본:** Elhage et al., [*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html) (2021); Olsson et al., [*In-Context Learning and Induction Heads*](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) (2022); Weiss, Goldberg, and Yahav, [*Thinking Like Transformers*](https://arxiv.org/abs/2106.06981) (2021) 및 Sasha Rush의 동반 실습서 [*Transformer Puzzles*](https://github.com/srush/Transformer-Puzzles).

<!--en:8beae255-->
[토론](https://d2l.discourse.group/t/36852)
