<!--en:c3e528a8-->
# 현대적 합성곱 신경망

<!--en:fcbebf97-->
:numref:`chap_cnn` 에서 합성곱 층의 작동 원리와 LeNet을 살펴보았으니, 이제 2012년 AlexNet의 ImageNet 돌파구부터 2020년대 초반 합성곱 신경망과 비전 트랜스포머(Vision Transformer) 사이의 대화에 이르기까지 10여 년간의 합성곱 아키텍처 설계 역사를 추적합니다. 각 기념비적 모델을 독립된 결과물로 다루기보다 어떤 병목이 각 설계 단계를 촉발했는지 묻고, 장 전체에 걸쳐 누적되는 도구 모음을 구축해 나갑니다.

<!--en:b5e7c447-->
앞부분 절들은 수작업으로 연결한 개별 층에서 모듈식 구성 블록으로 이동합니다. AlexNet(:numref:`sec_alexnet`)은 대규모 레이블 데이터셋과 GPU가 결합하자 종단간(end-to-end) 특성 학습이 어떻게 수작업 비전 파이프라인을 추월했는지 보여 주며, ReLU 활성화 함수, 드롭아웃, 데이터 증강, 그리고 이 장 전체에서 재사용할 웜업 및 코사인 학습률 스케줄을 도입하는 동시에 합성곱 연산량과 밀집 헤드 매개변수 수 사이의 극심한 불균형을 드러냅니다. VGG, 네트워크 인 네트워크(Network in Network, NiN), GoogLeNet(:numref:`sec_blocks`)은 신경망을 반복 가능한 $3 \times 3$ 블록으로 조직하고, $1 \times 1$ 합성곱으로 픽셀마다 채널을 혼합하며, 거대한 밀집 헤드를 전역 평균 풀링(global average pooling)으로 대체하고, 스템–바디–헤드(stem–body–head) 구조 안에서 병렬 다중 스케일 분기를 결합하여 이 불균형을 해결합니다.

<!--en:4e79ff87-->
중간 절들은 깊이와 하드웨어 효율성을 확장합니다. 정규화 층(:numref:`sec_batch_norm`)은 미니배치 전체 또는 개별 예제 내부에서 중간 활성화값을 표준화하여 은닉층이 가중치 스케일에 둔감해지게 만들고 사용 가능한 학습률 범위를 수 자릿수 넓혀 줍니다. 잔차 신경망(:numref:`sec_resnet`)은 $g = 0$ 일 때 항등 사상을 유지하는 덧셈 단축 연결 $\mathbf{x} + g(\mathbf{x})$ 을 통해 깊은 일반(plain) 신경망의 최적화 성능 저하 문제를 해결한 뒤, 그룹 합성곱(ResNeXt)과 특성 이어붙이기(DenseNet)로 블록을 확장합니다. 효율적인 합성곱 신경망(:numref:`sec_efficient_cnns`)은 깊이별 분리 분해, 역병목(inverted bottleneck), 복합 스케일링(compound scaling), 스퀴즈-앤-익사이테이션(SE) 게이트 및 구조적 재매개변수화를 통해 정확도와 함께 지연 시간, 메모리, 에너지를 핵심 목표로 끌어올리는 한편, 이론적 연산 횟수가 실제 GPU 실행 시간과 종종 어긋나는 이유를 보여 줍니다.

<!--en:e931cb7c-->
마지막 절들은 훈련 방법론을 아키텍처와 분리합니다. 현대적 훈련 레시피(:numref:`sec_training_recipes`)는 AdamW, 코사인 웜업, 레이블 스무딩, Mixup, CutMix, 확률적 깊이(stochastic depth), 가중치 평균화 등 현대적인 최적화 및 정칙화 기법만으로도 아키텍처를 전혀 바꾸지 않은 ResNet의 ImageNet 정확도가 수 퍼센트포인트 향상됨을 보여 줍니다. 이러한 레시피를 고정한 상태에서 ConvNeXt(:numref:`sec_convnext`)는 어텐션 없이도 계층적 비전 트랜스포머에 필적하도록 ResNet을 단계별로 현대화하며, 합성곱 신경망 설계 공간(:numref:`sec_cnn-design`)은 표집된 모델 집단 전반의 경험적 오차 분포를 비교하여 RegNet 계열의 단순한 구조적 규칙을 추출합니다.

<!--en:e0422d3d-->
현대적 합성곱 신경망<br>**AlexNet · 블록 · 정규화 · 잔차 단축 연결 · 효율적 합성곱 신경망 · 훈련 레시피 · ConvNeXt · RegNet**

<!--en:c9a3fb38-->
::: {.slide title="실전에서 LeNet 층을 단순히 더 쌓으면 실패하는 이유"}

<!--en:acc8203e-->
[핵심 문제]{.kicker}

<!--en:8e2134cc-->
- **신호 이동 및 성능 저하:** 시그모이드는 그레이디언트를 $\le 1/4^L$ 배로 축소하며, ReLU + BN을 쓰더라도 56층 일반 신경망은 20층 신경망보다 훈련 손실이 더 나쁩니다($\approx 0.28$ 대 $0.20$).

<!--en:42c9fb0c-->
- **92% 밀집 헤드 비대화 및 FLOPs 대 지연 시간:** AlexNet/VGG는 가중치의 $>92\%$ 를 헤드에 몰아넣으며, 깊이별 합성곱은 MACs를 $8\times$ 줄이지만 GPU 메모리 대역폭 한계에 부딪힙니다.

<!--en:8dc95df8-->
- **뒤섞인 훈련 레시피 효과:** 현대적 레시피(LAMB, BCE 손실, RandAugment/Mixup/CutMix, 600 에포크)만으로도 동일한 ResNet-50의 정확도가 $4.3$ 포인트 상승합니다($76.1\% \to 80.4\%$).

<!--en:38b564de-->
::: {.slide title="이 장 전반의 아키텍처 도구 모음"}

<!--en:99e0030a-->
[장 로드맵]{.kicker}

<!--en:a7bdbd8d-->
- **§§{sec_alexnet}–§{num:sec_blocks} (AlexNet, VGG, NiN, GoogLeNet):** 스템–바디–헤드 템플릿 안의 ReLU, 드롭아웃, $3 \times 3$ 블록, $1 \times 1$ 병목 및 전역 평균 풀링.

<!--en:c5d48b77-->
- **§§{sec_batch_norm}–§{num:sec_resnet} (정규화 및 잔차 연결):** BatchNorm, LayerNorm, GroupNorm, 덧셈 단축 연결 $\mathbf{x} + g(\mathbf{x})$, 그룹형 ResNeXt 블록 및 DenseNet 이어붙이기.

<!--en:136cab62-->
- **§§{sec_efficient_cnns}–§{num:sec_cnn-design} (효율성, 레시피, ConvNeXt, RegNet):** 깊이별 분해, RepVGG 융합, AdamW/Mixup/EMA, $7 \times 7$ ConvNeXt 블록 및 집단 오차 CDF.

<!--en:a2a396a1-->
::: {.slide title="세 가지 통합 설계 불변량"}

<!--en:acd261d6-->
[핵심 직관]{.kicker}

<!--en:c98fd784-->
- **1. FLOP당 수용 영역 및 GAP:** 쌓인 $3 \times 3$ 합성곱은 더 많은 비선형성을 포함하면서 $5 \times 5$ ($18c^2$ 대 $25c^2$) 또는 $7 \times 7$ ($27c^2$ 대 $49c^2$) 영역을 포괄하며, GAP는 43M 매개변수 헤드를 제거합니다.

<!--en:b524125d-->
- **2. 스케일 불변성 및 내포된 함수족:** $\textrm{BN}(a\mathbf{w}^\top\mathbf{h}) = \textrm{BN}(\mathbf{w}^\top\mathbf{h})$ 이며, $\mathbf{x} + g(\mathbf{x})$ 는 $g=0$ 에서 항등 사상을 유지합니다($\mathcal{F} \subseteq \mathcal{F}'$).

<!--en:7d7f0815-->
- **3. 분해 대 산술 강도:** 깊이별 분리 합성곱은 MACs를 $1/c_\textrm{o} + 1/k^2 \approx 1/9$ 로 줄이지만, 메모리 읽기당 연산 수는 $9c_\textrm{o}$ 에서 $9$ MACs/read로 떨어집니다.

<!--en:e47006f5-->
::: {.slide title="통제된 Fashion-MNIST 공통 벤치마크"}

<!--en:343fa0a9-->
[실험 비교]{.kicker}

<!--en:e8dd206b-->
- **AlexNet $\to$ 1/4 폭 VGG / ResNet-18:** 정확도는 $91\%$ 에서 $93\text{--}94\%$ 로 오르는 반면, 매개변수는 $46.8\textrm{M}$ 에서 $11.2\textrm{M}$ (GAP 적용 시 $0.6\textrm{M}$)으로 줄어듭니다.

<!--en:9616121d-->
- **BNLeNet & ResNet-56:** BatchNorm은 사용 가능한 학습률 대역을 $300\times$ ($\eta_0 \in [0.03, 10]$) 넓히며, 잔차 스킵 연결은 56층 성능 저하를 역전시킵니다.

<!--en:684beff0-->
- **ConvNeXt & RegNetX32:** 각각 $3.38\textrm{M}$ 및 $0.52\textrm{M}$ 매개변수($21\times$ 축소)만으로 ResNet-18($\approx 94\%$)과 동등한 정확도를 달성합니다.
