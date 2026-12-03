<!--en:325423f8-->
# 트랜스포머

<!--en:e785897f-->
:numref:`chap_attention` 에서는 멀티헤드 어텐션 층, 위치 인코딩, 그리고 긴 문맥으로 확장 가능한 어텐션 변형들을 다루었습니다. 하지만 어텐션 자체는 토큰 간 정보를 섞는 연산자일 뿐입니다. 토큰별 비선형 변환, 잔차 연결, 정규화가 없다면 어텐션 층을 아무리 깊게 쌓아도 학습 가능한 심층 신경망이 되지 않습니다. 이 장에서는 어텐션을 완전한 **트랜스포머(Transformer)** 아키텍처 :cite:`Vaswani.Shazeer.Parmar.ea.2017` 로 조립하고, 이를 어떻게 학습시키고 서빙하며 확장하는지 살펴봅니다.

<!--en:2bb20a08-->
먼저 인과적(causal) 스택을 밑바닥부터 직접 구현하고 학습시킵니다. :numref:`sec_transformer-block` 에서는 사전 정규화(pre-norm) 잔차 스트림(`RMSNorm` 및 `SwiGLU`) 내부에서 멀티헤드 어텐션과 위치별 피드포워드 신경망을 결합하고, 잔차 투영 스케일링($1/\sqrt{2L}$)과 쿼리–키 정규화가 왜 깊이에 따라 신호 노름과 어텐션 로짓을 유계로 유지하는지 보입니다. :numref:`sec_gpt` 에서는 이러한 인과적 블록들을 토큰 임베딩과 가중치가 공유된 언어 모델링 헤드 사이에 쌓고, WikiText-103에서 바이트 수준 GPT를 학습시켜 동등한 규모의 순환 신경망 기준선과 비교한 뒤, 사전학습된 GPT-2 가중치(`124M`)를 불러와 온도 스케일링과 상위-$k$(top-k) 샘플링을 점검하고 현대 오픈 가중치 LLM들이 공유하는 아키텍처 레시피(:numref:`sec_modern-recipe`)를 정리합니다. 단순한 자기회귀 생성은 매 스텝마다 전체 프리픽스(prefix)를 다시 계산하므로, :numref:`sec_kv-cache` 에서는 KV 캐시(키–값 캐시)를 도입하고 하드웨어 루프라인(roofline) 위에서 연산 병목인 프리필(prefill)과 메모리 대역폭 병목인 디코드(decode)를 대조하며, 헤드 수(그룹 쿼리 및 멀티 쿼리 어텐션), 채널 폭(저계수 키–값 투영), 시퀀스 길이(어텐션 싱크를 결합한 슬라이딩 윈도)의 세 축을 따라 캐시를 압축합니다.

<!--en:77ccb35a-->
모든 과제가 인과적 텍스트 생성인 것은 아닙니다. :numref:`sec_transformer` 에서는 인과적 디코더를 마스크 언어 모델링으로 학습되는 양방향 인코더 :cite:`Devlin.Chang.Lee.ea.2018` 및 교차 어텐션으로 결합된 시퀀스-투-시퀀스 인코더–디코더(고정 크기 잠재 병목 구조 :cite:`Jaegle.Gimeno.Brock.ea.2021` 포함)와 대조합니다. 이어서 :numref:`sec_vision-transformer` 에서는 겹치지 않는 픽셀 패치들을 토큰 임베딩으로 투영하여 양방향 인코더를 이미지에 직접 적용하고 :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`, 학습된 2차원 위치 구조와 데이터 효율성을 매개변수 수를 맞춘 ResNet과 비교합니다.

<!--en:fe1fa0b4-->
마지막으로 스케일링과 조건부 연산을 다룹니다. :numref:`sec_scaling-laws` 에서는 매개변수 수($N \approx 12 L d^2$)와 학습 FLOPs($C \approx 6 N D$)를 계산하고 15개 모델 격자를 학습시킨 뒤, 문헌에 보고된 Chinchilla 멱법칙 적합식 :cite:`kaplan2020scaling,hoffmann2022training` 을 사용해 등연산량(IsoFLOP) 곡선과 연산량 최적 배분을 그리고, 왜 전체 수명 주기의 추론 비용을 고려하면 현대 사전학습이 Chinchilla의 매개변수당 토큰 비율을 훌쩍 넘어 더 작은 모델을 오래 학습시키는 방향으로 이동하는지 설명합니다. :numref:`sec_moe` 에서는 밀집 피드포워드 신경망을 라우팅되는 전문가 뱅크로 대체하여 토큰당 FLOPs와 저장 매개변수 용량을 분리하고 :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017,fedus2022switch`, 보조 손실 기반 부하 분산과 무손실 라우터 편향 제어 :cite:`Wang.Gao.Zeng.ea.2024` 를 비교합니다. 끝으로 :numref:`sec_transformers-further-reading` 에서는 정규화 배치, 잠재 어텐션, 추측 디코딩에 걸친 확장 연구들을 개관합니다.

<!--en:e6c857bf-->
트랜스포머: 단일 블록에서 최전선 아키텍처까지<br>**잔차 스트림 · 사전 정규화 & SwiGLU · GPT · KV 캐시 & 루프라인 · 인코더 & ViT · 스케일링 법칙 · 전문가 혼합(MoE)**

<!--en:296b0aa1-->
::: {.slide title="어텐션만으로는 충분하지 않은 이유"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:8fb6c38e-->
- **토큰별 비선형성의 부재:** 위치별 FFN이 없으면 어텐션 층을 쌓아도 각 토큰 벡터 내부에서 계층적 비선형 특성을 합성할 수 없습니다.

<!--en:5b46cad7-->
- **깊이 불안정성과 대역폭 장벽:** 깊은 스택에는 사전 정규화 잔차 스트림이 필수적이며, 토큰 생성 과정은 $12 L d^2$ 개의 블록 가중치 전체와 KV 캐시를 HBM에서 매 스텝 스트리밍해야 합니다.

<!--en:4068a1dd-->
::: {.slide title="§{num:chap_transformers}장의 네 가지 아키텍처 축"}

<!--en:c7d201c1-->
[아키텍처 로드맵]{.kicker}

<!--en:253ff008-->
- **1. 구축 및 학습(§§{sec_transformer-block}–§{num:sec_gpt}):** 사전 정규화, `RMSNorm`, `QK-Norm`, $1/\sqrt{2L}$ 스케일링, `SwiGLU` 및 디코더 전용 GPT 사전학습.

<!--en:af465b30-->
- **2. 서빙 및 압축(§{sec_kv-cache}):** KV 캐싱, 루프라인 분석, GQA, 저계수 MLA 및 어텐션 싱크.

<!--en:a69656bd-->
- **3. 재배선 및 스케일링(§§{sec_transformer}–§{num:sec_moe}):** 인코더, 교차 어텐션, ViT 패치, Chinchilla 스케일링 법칙 및 희소 전문가 혼합(MoE).

<!--en:bf119ab2-->
::: {.slide title="§{num:chap_transformers}장 전반의 단일 GPU 재현 벤치마크"}

<!--en:ff9e6bb1-->
[실습 예제]{.kicker}

<!--en:b30403f7-->
- 이 장의 모든 아키텍처 메커니즘은 단일 GPU에서 몇 분 안에 학습하거나 프로파일링할 수 있는 재현 가능한 모델로 검증합니다:

<!--en:f8ebc089-->
- **종단간 검증:** 32층 초기화 진단과 바이트 수준 WikiText-103 사전학습부터 RTX 4090 루프라인 프로파일링, 15개 모델 스케일링 격자 실험, 8-전문가 MoE 라우팅까지 직접 확인합니다.

<!--en:9913bfa1-->
::: {.slide title="2017년 트랜스포머에서 현대 표준 레시피까지"}

<!--en:688e3215-->
[현대 표준 레시피]{.kicker}

<!--en:aeced3fa-->
- 이 장의 모든 모델은 최전선 오픈 가중치 LLM의 기본 설정(`RMSNorm`, `RoPE`, `SwiGLU`, GQA/MLA, MoE)과 일치하는 단일 매개변수화 생성자의 인스턴스입니다.

<!--en:b3f79a21-->
- **다음 절(§{sec_transformer-block} 트랜스포머 블록):** 사전 정규화 배치, `RMSNorm`, `QK-Norm`, `SwiGLU`가 토큰 붕괴를 방지하고 깊이 전반에서 그레이디언트를 안정적으로 유지하는 원리를 살펴봅니다.
