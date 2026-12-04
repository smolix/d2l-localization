<!--en:7902ddfd-->
# 더 읽을거리

<!--en:73a3f808-->
이 장에 걸쳐 현대 긴 컨텍스트 모델들이 어텐션과 짝지어 사용하는 순환 층들을 직접 구현하고, LSTM까지 그 뿌리를 거슬러 올라가 보았으며, 고정 크기 상태가 어디서 용량 한계에 부딪히는지도 측정했습니다. 이 문헌의 대부분은 나온 지 5년도 채 되지 않았으며 모두가 끝까지 살아남지는 않을 것입니다. 이 절에서는 본문에서 다루지 못한 확장 연구들과 미해결 질문들을 참조 구현 및 튜토리얼과 함께 개관합니다.

<!--en:612fedb7-->
## 순환과 어텐션의 결합

<!--en:1ef2b51a-->
### 실전에서의 하이브리드 모델

<!--en:aa35300a-->
:numref:`sec_hybrids` 의 연습 문제에서는 하이브리드 모델에 얼마나 많은 어텐션이 필요하며 스택의 어디에 놓아야 하는지 물었는데, 세 번째 질문은 슬라이딩 윈도 어텐션이 전역 어텐션을 대체할 수 있는가입니다. :citet:`Waleffe.Byeon.Riach.ea.2024` 의 동일 조건 8B 매개변수 비교 연구는 24개의 Mamba-2 층과 4개의 어텐션 층(MLP를 포함한 전체 층의 약 8%)을 섞되, 위치 임베딩이 필요 없도록 맨 앞에 Mamba-2 층을 두고 어텐션 층들을 균등한 간격으로 배치합니다. 이 비율에서 하이브리드 모델은 12개 표준 벤치마크 전반에 걸쳐 트랜스포머와 대등하거나 더 높은 성능을 거둔 반면, 순수 Mamba 모델은 5-샷 MMLU와 전화번호부 조회 과제에서 뒤처졌습니다.

<!--en:4989e43e-->
상용 모델들의 구체적인 혼합 비율은 다양합니다. Qwen3-Next :cite:`Qwen.Team.2025` 와 Kimi Linear :cite:`Kimi.Team.2025b` 는 Delta 규칙 순환(:numref:`sec_deltanet`) 주변에 4개 중 1개꼴로 어텐션 층을 배치하고, Jamba :cite:`Lieber.Lenz.Bata.ea.2024,Jamba.Team.2024` 는 8개 중 1개꼴로 사용하며, Nemotron-H :cite:`NVIDIA.2025` 는 Mamba-2 층을 유지합니다. Griffin :cite:`De.Smith.Fernando.ea.2024` 은 전역 어텐션을 완전히 생략하고 두 개의 게이트 대각 순환 층마다 하나의 슬라이딩 윈도 어텐션 층(:numref:`sec_windowed-linear-attention`)을 교차 배치하지만, 윈도가 최근 $w$ 개의 토큰만 보관하므로 컨텍스트가 윈도 폭을 넘어서면 정확한 조회 성능이 저하됩니다.

<!--en:7c7b05c9-->
### 트랜스포머로부터의 증류

<!--en:0d2fecc1-->
순환 모델이나 하이브리드 모델을 처음부터 사전 학습하는 대신, 사전 학습된 트랜스포머의 어텐션 투영으로부터 행렬 상태 층을 초기화(:numref:`sec_matrix-state`)하고 증류(distillation)하여 변환할 수도 있습니다. :citet:`Wang.Paliotta.May.ea.2024` 의 연구에서는 일부 어텐션 층을 남겨 하이브리드를 구성하며, :citet:`Bick.Li.Xing.ea.2024` 의 연구에서는 원래 사전 학습 예산의 1% 미만인 3B–5B 토큰만으로 어텐션 맵, 은닉 상태, 최종 출력을 단계적으로 정렬합니다.

<!--en:c931a33c-->
### 고정 상태와 전체 캐시 사이

<!--en:b73440ae-->
고정 크기 상태와 전체 KV 캐시 사이를 보간하는 두 가지 설계도 있습니다. Based :cite:`Arora.Eyuboglu.Zhang.ea.2024` 는 $\exp(\mathbf{q}^\top\mathbf{k})$ 의 2차 테일러 근사를 정확한 슬라이딩 윈도 어텐션과 짝지어 상태 크기와 회상 성능을 직접 맞바꿉니다. 로그-선형 어텐션(Log-linear attention) :cite:`Guo.Yang.Goel.ea.2025` 은 과거로 갈수록 길이가 두 배씩 커지는 이진(dyadic) 이력 블록마다 행렬 상태를 하나씩 유지하여 메모리가 $O(\log T)$ 로 증가하며, Mamba-2 및 게이트형 DeltaNet에 바로 적용됩니다.

<!--en:7cbafdb7-->
## 행렬 메모리에 쓰기

<!--en:94200efd-->
### 고정 상태 모델의 표현력

<!--en:2546ce6c-->
일부 순차 과제는 상태 크기와 무관하게 대각 또는 시불변 선형 점화식으로는 해결할 수 없는 영역에 속합니다. 다섯 개의 컵 아래에 숨긴 공을 일련의 맞바꾸기(swap) 동작에 걸쳐 추적하는 문제, 즉 대칭군 $S_5$ 에서 순열들을 합성하는 문제를 생각해 봅시다. :citet:`Merrill.Petty.Sabharwal.2024` 의 연구는 대각 전이나 고정 전이를 사용하는 상태 공간 모델(S4 및 Mamba 포함)이 트랜스포머와 마찬가지로 상수 깊이 임계 회로 복잡도 클래스 $\mathsf{TC}^0$ 에 속하는 함수만 계산할 수 있음을 증명합니다. 다섯 개 이상 원소의 순열 합성은 $\mathsf{NC}^1$(로그 깊이 회로) 완전 문제이므로 $\mathsf{TC}^0 = \mathsf{NC}^1$ 이지 않은 한 $\mathsf{TC}^0$ 바깥에 놓입니다. (컵이 서너 개인 경우에는 대칭군이 가해군(solvable group)이어서 $\mathsf{TC}^0$ 안에 머뭅니다.)

<!--en:f8e23517-->
Delta 규칙의 전이 $\mathbf{I} - \beta_t \mathbf{k}_t\mathbf{k}_t^\top$ 는 입력 의존적이고 비대각 행렬이므로 $\mathsf{TC}^0$ 장벽만으로는 배제되지 않습니다. 그러나 :citet:`Grazzi.Siems.Franke.ea.2025` 의 연구는 유한 정밀도에서 전이 행렬의 고윳값이 엄격히 $[0, 1]$ 안에만 놓이는 선형 점화식은 임의 길이에서 홀짝성(parity)을 계산할 수 없고 따라서 맞바꾸기 추적도 수행할 수 없음을 보입니다. 표준 `GatedDeltaNet`은 시그모이드에서 나온 $\beta_t \in (0, 1)$ 을 사용하므로 이 제약에 걸립니다. $\beta_t \in (0, 2)$ 를 허용하면 전이 행렬이 음의 고윳값에 도달할 수 있습니다. $\beta_t = 2$ 이고 키가 $(\mathbf{e}_i - \mathbf{e}_j)/\sqrt{2}$ 일 때 $\mathbf{I} - 2\mathbf{k}_t\mathbf{k}_t^\top$ 는 좌표 $i$ 와 $j$ 를 맞바꾸는 반사 변환이 됩니다. :numref:`subsec_dn-state-tracking` 에서는 이 변형 모델을 홀짝성 과제에서 학습시킵니다.

<!--en:3f6b1545-->
### 일반화된 Delta 규칙, 지수 게이트 및 신경망 메모리

<!--en:c04474bb-->
- **일반화된 Delta 규칙.** RWKV-7 :cite:`Peng.Zhang.Goldstein.ea.2025` 은 각 좌표를 고유한 비율로 감쇠시키고 한 키 벡터를 따라 소거한 뒤 다른 키 벡터를 따라 기록함으로써 Delta 규칙의 랭크-1 사영 결합을 분리하여, 모든 정규 언어(regular language)를 인식할 수 있는 비대칭 전이를 구현합니다. DeltaProduct :cite:`Siems.Carstensen.Zela.ea.2025` 는 단일 스텝이 더 높은 랭크의 순열을 표현할 수 있도록 토큰당 여러 번의 반사 변환 $\prod_i (\mathbf{I} - \beta_i\mathbf{k}_i\mathbf{k}_i^\top)$ 을 합성합니다.

<!--en:bb0b5dc5-->
- **지수 게이트.** 시그모이드 입력 게이트는 단일 토큰의 쓰기 가중치를 최대 $1$ 로 제한합니다. xLSTM의 mLSTM :cite:`Beck.Poppel.Spanring.ea.2024,Beck.Poppel.Lippe.ea.2025` 은 이동 정규화기 상태 및 :numref:`sec_attention-at-scale` 의 온라인 로그 최댓값 안정화와 짝지어진 지수 입력 게이트를 사용합니다.

<!--en:2ccd6ad0-->
- **신경망 메모리.** TTT :cite:`Sun.Li.Dalal.ea.2024` 와 Titans :cite:`Behrouz.Zhong.Mirrokni.2025` 는 행렬 $\mathbf{S}_t$ 를 토큰별 경사 스텝으로 갱신되는 선형 층이나 소규모 MLP로 대체하여 :numref:`sec_deltanet` 의 온라인 그레이디언트 관점을 일반화합니다(Titans는 모멘텀과 가중치 감쇠 포함). 비선형 빠른 가중치(fast weights)가 동일 매개변수 수의 행렬보다 상태 바이트당 더 많은 연상 쌍을 회상하는지는 여전히 열린 질문입니다.

<!--en:4a2e0640-->
## 상태 공간 모델과 긴 합성곱

<!--en:39f0ce63-->
### 다항식 사영에 의한 메모리

<!--en:7f7109f7-->
:numref:`sec_ssm` 에서는 S4D의 감쇠율을 $\lambda_n = -n$ 으로 초기화했습니다. 이 선택은 입력 이력 $x(s)$($s \le t$)에 대한 최적 $(N-1)$ 차 직교 다항식 근사의 계수들을 유지하는 HiPPO :cite:`Gu.Dao.Ermon.ea.2020` 에서 비롯되었습니다. 이 계수들은 고정된 하삼각 HiPPO 행렬 $\mathbf{A}$ 를 갖는 선형 ODE를 만족합니다. S4 :cite:`Gu.Goel.Re.2022` 는 시스템을 시불변으로 만들고(지수적으로 왜곡된 이력 위의 르장드르 다항식에 대응 :cite:`Gu.Johnson.Timalsina.ea.2023`) 빠른 커널 계산을 위해 $\mathbf{A}$ 를 정규 행렬과 저랭크 보정항의 합으로 분해했습니다. S4D :cite:`Gu.Gupta.Goel.Re.2022` 는 대각 성분(복소 고윳값 또는 실수 대각 성분 $-1, \ldots, -N$)만 남겨도 훨씬 단순한 구조로 거의 동일한 성능을 회복함을 보였습니다. S5 :cite:`Smith.Warrington.Linderman.2023` 는 채널별 스칼라 SSM들을 병렬 스캔(:numref:`subsec_parallel-scans`)으로 평가되는 단일 다중 입력·다중 출력 대각 SSM으로 대체했으며, Gu의 박사 학위 논문 :cite:`Gu.2023` 이 이 연구 흐름을 종합합니다.

<!--en:b85a1f39-->
### Mamba의 후속 모델, 직접 선형 점화식 및 긴 합성곱

<!--en:663c5fb6-->
- **Mamba-2 및 Mamba-3.** Mamba-2 :cite:`Dao.Gu.2024` 는 학습을 :numref:`sec_matrix-state` 의 행렬 곱셈 청크 형태로 변환하기 위해 각 헤드 내에서 스칼라 감쇠를 공유합니다. Mamba-3 :cite:`Lahoti.Li.Chen.ea.2026` 은 사다리꼴 이산화, 회전 추적을 위한 복소 상태, 그리고 자기회귀 디코딩 시 산술 강도를 높이는 다중 입력 갱신을 도입합니다.

<!--en:41f26e23-->
- **선형 순환 유닛 (LRU).** :citet:`Orvieto.Smith.Gu.ea.2023` 의 연구에서는 단위원판 내부의 복소 고윳값과 입력 정규화 $\sqrt{1 - |\lambda|^2}$ 를 사용해 이산 대각 점화식을 직접 매개변수화하여 Long Range Arena에서 연속 시간 SSM과 대등한 성능을 달성했으며, 이는 Griffin에 사용된 실수값 RG-LRU의 토대가 되었습니다.

<!--en:f884f3ad-->
- **긴 합성곱.** H3 :cite:`Fu.Dao.Saab.ea.2023` 는 이동(shift) SSM을 곱셈 결합 연상 SSM과 연쇄 연결했고, Hyena :cite:`Poli.Massaroli.Nguyen.ea.2023` 는 SSM 커널을 완전히 걷어내고 FFT를 통해 $O(T \log T)$ 에 평가되는 암묵적 매개변수화 전장(full-length) 필터로 대체했습니다. 일반적인 긴 합성곱은 $O(1)$ 디코딩을 위한 간결한 순환 상태가 없으므로 언어 모델은 주로 순환 SSM을 선호해 왔으며, 긴 합성곱은 유전체학 분야에서 여전히 널리 쓰입니다.

<!--en:0a293908-->
## 언어를 넘어서

<!--en:93ad1fb9-->
언어 모델링 바깥에서는 이미지 패치에 대한 양방향 스캔이 Vision Mamba :cite:`Zhu.Liao.Zhang.ea.2024` 와 VMamba :cite:`Liu.Tian.Zhao.ea.2024` 를 구동하고, 다중 스케일 S4 스택이 SaShiMi :cite:`Goel.Gu.Donahue.ea.2022` 에서 원시 오디오 파형을 모델링하며, 수백만 뉴클레오타이드 길이의 유전체 컨텍스트가 HyenaDNA :cite:`Nguyen.Poli.Faizi.ea.2023` 의 긴 합성곱이나 Caduceus :cite:`Schiff.Kao.Gokaslan.ea.2024` 의 역상보 등변 양방향 Mamba 층으로 모델링됩니다.

<!--en:30616fcb-->
## 참조 구현 및 튜토리얼

<!--en:471ed40c-->
- **구현체:** [The Annotated S4](https://srush.github.io/annotated-s4/) (Rush & Karamcheti, 2022)는 전체 S4를 한 줄씩 구축합니다. [state-spaces/mamba](https://github.com/state-spaces/mamba) (Gu & Dao)는 공식 Mamba 및 Mamba-2 `ssd_minimal` 참조 구현을 제공하고, [mamba-minimal](https://github.com/johnma2006/mamba-minimal)은 단일 파일 PyTorch Mamba(:numref:`sec_mamba`)를 제공합니다. [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)은 GLA, DeltaNet, 게이트형 DeltaNet(:numref:`sec_matrix-state` 및 :numref:`sec_deltanet`)용 Triton 커널을 제공하며, [Gated DeltaNet for Linear Attention](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/08_deltanet) (Raschka, 2025)은 게이트형 DeltaNet 하이브리드를 밑바닥부터 구현하는 튜토리얼을, [zoology](https://github.com/HazyResearch/zoology)는 :numref:`sec_matrix-state` 및 :numref:`sec_hybrids` 에서 사용한 합성 연상 회상 스위트를 제공합니다.

<!--en:46cc938d-->
- **해설 및 서베이:** [On the Tradeoffs of SSMs and Transformers](https://goombalab.github.io/blog/2025/tradeoffs/) 및 [State Space Duality (Mamba-2), parts I–IV](https://goombalab.github.io/blog/2024/mamba2-part1-model/) (Gu & Dao, 2024–2025), [A Visual Guide to Mamba and State Space Models](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mamba-and-state) (Grootendorst, 2024), [DeltaNet Explained, parts I–III](https://sustcsonglin.github.io/blog/2024/deltanet-1/) (Yang, 2024), 그리고 :numref:`sec_deltanet` 말미의 통합 회귀 메모리 관점을 다룬 [Test-Time Regression](https://arxiv.org/abs/2501.12352) (Wang, Shi & Fox, 2025)을 참고하십시오.

<!--en:3ed01eb7-->
[토론](https://d2l.discourse.group/t/36786)
