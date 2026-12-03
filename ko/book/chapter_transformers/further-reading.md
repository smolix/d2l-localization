<!--en:7902ddfd-->
# 더 읽을거리

<!--en:66927834-->
이 장에서 구축한 아키텍처들은 공통된 설계를 공유합니다. 사전 정규화 잔차 스트림(:numref:`sec_transformer-block`), 인과적 또는 양방향 멀티헤드 어텐션(:numref:`sec_gpt`, :numref:`sec_transformer`), 헤드·토큰·채널 축으로 압축된 KV 캐시(키–값 캐시, :numref:`sec_kv-cache`), 그리고 밀집 방식(:numref:`sec_scaling-laws`)이나 희소 전문가 라우팅(:numref:`sec_moe`)으로 확장된 피드포워드 층입니다. 이 절에서는 이러한 토대 위에 발전한 주요 아키텍처 변형과 연구 방향을 살펴봅니다.

<!--en:caa58cfa-->
## 정규화 배치와 잔차 스트림 변형

<!--en:85ee2203-->
사전 정규화(각 서브층 앞에 `RMSNorm` 배치)는 출력에서 첫 번째 층까지 감쇠 없는 항등 경로를 보존하므로 대부분의 현대 트랜스포머에서 기본 설정으로 쓰입니다(:numref:`sec_transformer-block`). 그러나 모델이 매우 깊거나 긴 FP16/BF16 학습을 수행할 때는 정규화되지 않은 잔차 스트림에 깊이에 따라 큰 활성화 노름이 누적될 수 있고, 어텐션 점수 크기가 점점 커져 소프트맥스가 포화될 수도 있습니다. 이를 해결하는 두 갈래의 개선 기법이 있습니다(:numref:`fig_norm-taxonomy`).

<!--en:70d88e79-->
![서브층 $f$ 주변에 정규화를 배치하는 네 가지 방식: 사후 정규화(Post-LN)는 잔차 스트림 자체를 정규화하고, 사전 정규화(Pre-LN)는 서브층 입력만 정규화하며, 서브층 출력 정규화(OLMo 2)는 스트림에 다시 더하기 직전 서브층 출력만 정규화하고, Peri-LN(Sandwich-LN, Gemma 3)은 서브층 입력과 출력을 모두 정규화합니다.](../img/mdl-transformers-norm-taxonomy.svg)

<!--en:ee13b226-->
- **서브층 출력 정규화(Sandwich-LN / Peri-LN)와 사후 정규화 변형.** 각 서브층의 입력과 출력을 모두 정규화하면($x + \operatorname{Norm}(f(\operatorname{Norm}(x)))$) 항등 스킵 연결을 온전히 유지하면서도 각 잔차 업데이트의 크기를 유계로 묶을 수 있으며, CogView :cite:`Ding.Yang.Hong.ea.2021` 와 Gemma 2/3 :cite:`Gemma.Team.2024,Gemma.Team.2025` 에서 이 패턴을 사용합니다. 반면 OLMo 2 :cite:`OLMo.2025` 는 RMSNorm을 각 서브층의 출력으로 옮기고($x + \operatorname{Norm}(f(x))$) QK-Norm과 결합함으로써, 덧셈 이후의 정규화로 항등 경로를 가로막지 않으면서도 잔차 스트림의 성장을 억제합니다.

<!--en:98fd5eb8-->
- **쿼리–키 정규화(QK-Norm).** $QK^\top / \sqrt{d_h}$ 를 계산하기 전에 헤드별로 쿼리와 키에 RMSNorm을 적용하면(:numref:`subsec_qk-norm`) 잔차 스트림이 아무리 커지더라도 코시–슈바르츠 부등식에 의해 소프트맥스 이전 로짓이 유계로 유지됩니다 :cite:`Henry.Dachapally.Pawar.ea.2020,Dehghani.Djolonga.Mustafa.ea.2023`. ViT-22B, Gemma 3, Qwen3, OLMo 2에서 표준으로 채택되어 있습니다.

<!--en:e0c720ff-->
- **깊이 스케일링 사후 정규화와 소프트 캡(soft-capped) 로짓.** DeepNorm :cite:`Wang.Ma.Dong.ea.2024` 은 Post-LN 블록을 유지하되 명시적인 깊이 의존 상수 $\alpha = (2L)^{1/4}$ 로 스킵 경로의 가중치를 키워 $\operatorname{Norm}(\alpha x + f(x))$ 로 만들고, 분기 가중치의 초기화는 $\beta = (8L)^{-1/4}$ 배로 줄입니다. 두 조치 모두 스트림 대비 각 업데이트를 작게 유지하여 Post-LN 트랜스포머를 1,000개 층까지 안정화합니다. 다른 대안으로 Gemma 2는 매끄러운 tanh 소프트 캡핑($c \tanh(z / c)$)으로 어텐션 및 최종 로짓을 유계로 제한하지만, 최신 모델들에서는 어텐션 로짓 소프트 캡핑을 대체로 QK-Norm이 대신하고 있습니다.

<!--en:9ff7da3e-->
## 피드포워드 신경망과 활성화 함수

<!--en:d954cc7d-->
원형 트랜스포머는 중간 폭이 $d_{\textrm{ff}} = 4d$ 인 2행렬 ReLU 피드포워드 신경망을 사용했습니다 :cite:`Vaswani.Shazeer.Parmar.ea.2017`. GPT-2와 BERT는 ReLU를 GELU :cite:`Hendrycks.Gimpel.2016` 로 바꿨습니다. :citet:`Shazeer.2020` 이후 거의 모든 현대 언어 모델은 게이트형 선형 유닛 :cite:`Dauphin.Fan.Auli.ea.2017` 인 **SwiGLU**(SiLU 게이트) 또는 **GeGLU**(GELU 게이트)를 사용하며, 세 투영 행렬($W_{\textrm{gate}}, W_{\textrm{up}}, W_{\textrm{down}}$)이 비게이트형 $4d$ FFN의 $8d^2$ 매개변수 및 FLOP 예산과 일치하도록 중간 폭 $d_{\textrm{ff}} \approx \frac{8}{3}d$ 를 하드웨어 친화적인 128 또는 256의 배수로 반올림해 설정합니다(:numref:`sec_transformer-block`). 모델 폭이 극단적으로 커질 때 **병렬 트랜스포머 블록**(PaLM :cite:`chowdhery2022palm`, ViT-22B :cite:`Dehghani.Djolonga.Mustafa.ea.2023`)은 동일한 정규화 입력으로부터 어텐션과 FFN을 병렬로 계산하여($x + \operatorname{Attn}(\operatorname{Norm}(x)) + \operatorname{FFN}(\operatorname{Norm}(x))$), 어텐션과 FFN의 입력 투영들을 하나의 거대한 행렬 곱셈으로 융합할 수 있게 합니다.

<!--en:0ca03e62-->
## 장문맥 추론과 캐시 압축

<!--en:f2465935-->
디코딩은 메모리 대역폭 병목에 걸리므로(:numref:`subsec_kv-cache-prefill-decode`), KV 캐시 트래픽을 줄이는 것이 효율적인 서빙의 핵심입니다.

<!--en:bfef77ed-->
- **그룹 쿼리 어텐션과 멀티헤드 잠재 어텐션.** 멀티 쿼리 어텐션(MQA) :cite:`Shazeer.2019` 과 그룹 쿼리 어텐션(GQA) :cite:`Ainslie.Lee-Thorp.Jong.ea.2023` 은 쿼리 헤드 그룹 간에 키와 값 헤드를 공유합니다(:numref:`sec_kv-cache-reduction`). DeepSeek-V2 :cite:`DeepSeek-AI.2024` 에서 도입되어 DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` 에서도 유지된 **멀티헤드 잠재 어텐션**(MLA)은 저계수 KV 압축(:numref:`subsec_kv-cache-low-rank`)을 일반화하여, 키와 값을 메모리에 캐싱되는 단일 저차원 잠재 벡터 $c_t^{\textrm{KV}} \in \mathbb{R}^{d_c}$($d_c \ll H d_h$)로 공동 투영하는 동시에 분리된 저차원 RoPE 키 벡터를 짝지음으로써 디코딩 시 가중치 흡수(weight absorption)와 회전 위치 인코딩이 양립하도록 만듭니다.

<!--en:0dafd3cd-->
- **슬라이딩 윈도, 어텐션 싱크 및 하이브리드 스택.** 최근 토큰들의 순환 윈도와 함께 초기 프롬프트 토큰들을 유지하는 기법(**StreamingLLM** :cite:`Xiao.Tian.Chen.ea.2024`, :numref:`subsec_kv-cache-sinks`)은 소프트맥스 분모가 남는 확률 질량을 초기 "싱크" 토큰에 흡수할 수 있게 하여 스트리밍 추론 중 생성 품질을 보존합니다. 최근의 여러 아키텍처들은 국소 슬라이딩 윈도 어텐션 층과 전역 인과적 어텐션 층을 교차 배치하거나(Gemma 3에서는 전역 1층당 국소 5층, gpt-oss에서는 격층 배치), 어텐션 층을 선형 시간 상태 공간/순환 층과 교차 배치합니다(:numref:`chap_modern_rnn`).

<!--en:776959da-->
- **추측 디코딩(speculative decoding).** 후보 토큰 $m$ 개를 병렬로 검증하는 메모리 대역폭 비용은 단일 토큰 디코딩과 거의 동일하므로(:numref:`subsec_kv-cache-prefill-decode`), **추측 디코딩** :cite:`Leviathan.Kalman.Matias.2023,Chen.Borgeaud.Irving.ea.2023` 은 빠른 초안(draft) 모델(또는 타깃 모델에 부착된 다중 토큰 예측 헤드)로 $m$ 개의 토큰을 제안한 뒤 타깃 모델의 단일 순전파에서 기각 샘플링 규칙으로 이를 검증하여 정확한 타깃 분포를 그대로 보존합니다.

<!--en:777177e0-->
## 인코더, 교차 어텐션 및 비전 백본

<!--en:cdf6bdea-->
- **양방향 인코더와 검색.** 개방형 텍스트 생성은 인과적 디코더가 주도하지만, 밀집 텍스트 임베딩, 재순위화(reranking), 토큰 수준 분류에서는 여전히 양방향 인코더(:numref:`sec_transformer`)가 핵심 역할을 맡습니다. RoBERTa :cite:`Liu.Ott.Goyal.ea.2019` 와 DeBERTa :cite:`He.Liu.Gao.ea.2021` 는 BERT의 마스크 언어 모델링 사전학습 레시피를 정교화했으며, ModernBERT :cite:`Warner.Chaffin.Clavie.ea.2024` 는 현대적인 사전 정규화, RoPE, SwiGLU 및 무패딩 FlashAttention 스택을 양방향 인코더에 도입했습니다.

<!--en:b9998588-->
- **비전 트랜스포머와 계층적 하이브리드.** 중간 규모 데이터에서 ViT를 효과적으로 학습시키려면 강력한 데이터 증강 및 정칙화(DeiT :cite:`touvron2021training`), 자기지도 마스크 패치 예측(MAE :cite:`he2022masked`) 또는 자기 증류(DINOv2 :cite:`Oquab.Darcet.Moutakanni.ea.2024`), 그리고 2차원 회전 위치 임베딩이 필요합니다. 다중 스케일 특성 맵을 요구하는 밀집 예측 과제(검출, 분할)를 위해 Swin Transformer :cite:`liu2021swin` 는 계층적 피라미드 전반에서 이동된 국소 2차원 윈도로 셀프 어텐션을 제한하며, ConvNeXt :cite:`liu2022convnet` 는 트랜스포머 블록의 설계 요소들을 순수 깊이별 분리 합성곱 신경망으로 역이식합니다.

<!--en:66531f99-->
## 스케일링 법칙과 전문가 혼합 설계

<!--en:cfbf9027-->
- **연산량 최적 스케일링 대 추론 인지 스케일링.** :citet:`kaplan2020scaling` 에서는 모델 크기 $N$, 데이터셋 크기 $D$, 연산량 $C$ 에 따른 언어 모델 교차 엔트로피 손실의 멱법칙 스케일링을 처음 정립했습니다. 이어서 :citet:`hoffmann2022training`(Chinchilla)는 등연산량(IsoFLOP) 곡선을 통해 고정된 사전학습 연산량에서 $N$ 과 $D$ 를 같은 비율로 키울 때($D \approx 20 N$) 학습 손실이 최소화됨을 보였습니다. 반면 현대 오픈 가중치 모델들(15조 토큰으로 학습한 Llama 3 8B나 Qwen3 등)은 전체 수명 주기의 추론 비용에 대비해 사전학습 연산량을 상각하고자 의도적으로 더 작은 모델을 Chinchilla 비율 훨씬 너머까지 과잉 학습시킵니다(:numref:`sec_scaling-laws`) :cite:`Sardana.Portes.Doubov.ea.2024`.

<!--en:bca33215-->
- **희소 전문가 혼합(MoE).** 상위-$K$ 잡음 게이팅 :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017`, GShard :cite:`Lepikhin.Lee.Xu.ea.2021`, Switch Transformer :cite:`fedus2022switch` 를 토대로 발전한 현대 MoE 모델들은 주로 세분성에서 차이를 보입니다(:numref:`sec_moe`). Mixtral 8x7B :cite:`Jiang.Sablayrolles.Roux.ea.2024` 는 각 토큰을 전체 폭 전문가 8개 중 2개로 라우팅하는 반면, Qwen3 :cite:`Yang.Li.Yang.ea.2025` 와 DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` 는 백여 개가 넘는 좁은 전문가 중 8개를 선택합니다. 또한 DeepSeek-V3는 항상 활성화되는 공유 전문가 :cite:`Dai.Deng.Zhao.ea.2024` 를 추가하고, 아주 작은 보조 페널티만 남긴 채 주로 동적 전문가별 라우터 편향 :cite:`Wang.Gao.Zeng.ea.2024` 을 통해 부하를 분산합니다. 한편 밀집 체크포인트의 학습된 FFN으로 각 전문가를 초기화한 뒤 사전학습을 이어가는 **희소 업사이클링(sparse upcycling)** :cite:`Komatsuzaki.Puigcerver.Lee-Thorp.ea.2023` 을 통해 밀집 모델을 MoE 모델로 전환할 수도 있습니다.

<!--en:1a8fd496-->
[토론](https://d2l.discourse.group/t/36853)
