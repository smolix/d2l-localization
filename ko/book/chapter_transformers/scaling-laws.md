<!--en:b7e6a72e-->
# 스케일링 법칙

<!--en:c4c0d6c2-->
트랜스포머 언어 모델을 사전학습할 때(:numref:`sec_gpt`) 전체 연산 비용을 결정하는 거시적 변수는 두 가지입니다. $L$ 개 트랜스포머 블록 내부의 **비임베딩 매개변수 수 $N$**과 옵티마이저를 통과하는 **학습 토큰 수 $D$**입니다. 각 토큰은 매개변수당 예측 가능한 횟수의 부동소수점 연산(FLOPs)을 소모하므로, 고정된 학습 연산 예산 $C$(단위: FLOPs)가 주어지면 모델 크기 $N$ 과 데이터 예산 $D$ 사이에 직접적인 상충 관계가 성립합니다. 더 큰 모델을 더 적은 스텝 동안 학습시켜야 할까요, 아니면 더 작은 모델을 더 많은 토큰으로 학습시켜야 할까요?

<!--en:71ccda42-->
경험적 **신경망 스케일링 법칙(neural scaling laws)** :cite:`kaplan2020scaling` 은 검증 교차 엔트로피 손실이 수 자릿수에 걸친 $N$ 과 $D$ 의 범위에서 매끄러운 멱법칙 곡면 $\mathcal{L}(N, D)$ 를 따른다는 사실을 밝혔습니다. 이어서 :citet:`hoffmann2022training` 에서는 고정된 사전학습 연산량 $C \approx 6 N D$ 에서 손실을 최소화하려면 모델 매개변수 $N^*(C)$ 와 학습 토큰 $D^*(C)$ 를 **동일한 비율**로 함께 키워야 함을 보였습니다($N^* \propto C^{1/2}, D^* \propto C^{1/2}$, 매개변수당 약 $D^* / N^* \approx 20$ 토큰, :numref:`fig_mdl-transformers-chinchilla`). 이 절에서는 매개변수 공식 $N \approx 12 L d^2$ 과 FLOP 법칙 $C \approx 6 N D$ 를 유도하여 정확한 연산자 카운터로 검증하고, WikiText-103 위에서 5가지 크기와 3가지 토큰 예산을 교차한 15개 모델 스케일링 격자를 실행한 뒤, **추론 비용**까지 고려하면 왜 현대 오픈 모델들이 Chinchilla 비율을 훌쩍 넘겨 더 작은 모델을 오래 학습시키는 방향으로 이동하는지 설명합니다.

<!--en:b9a7e99d-->
## 매개변수 수($N \approx 12 L d^2$)와 FLOPs($C \approx 6 N D$) 계산

<!--en:73aba09e-->
### 블록 대 임베딩

<!--en:3160c592-->
표준 멀티헤드 어텐션($H_{\textrm{kv}} = H$)과 `SwiGLU` 폭 $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$(:numref:`sec_transformer-block`)를 갖춘 은닉 폭 $d$ 의 밀집 $L$-블록 `GPT`에서 매개변수는 다음과 같이 집계됩니다.

<!--en:d6cebebe-->
- 각 어텐션 서브층은 $d \times d$ 투영 행렬 네 개($\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$), 즉 **$4 d^2$**개의 매개변수를 보유합니다.

<!--en:fdce0f52-->
- 각 `SwiGLU` FFN은 세 행렬($\mathbf{W}_g, \mathbf{W}_1 \in \mathbb{R}^{d \times \frac{8}{3}d}$ 및 $\mathbf{W}_2 \in \mathbb{R}^{\frac{8}{3}d \times d}$), 즉 **$8 d^2$**개의 매개변수를 보유합니다.

<!--en:6a6fc888-->
- 따라서 각 블록은 **$12 d^2$**개의 행렬 매개변수(`RMSNorm` 이득 $2d$ 개 별도)를 가지며, $L$ 개 블록은 총

  $$N \;=\; 12 L d^2$$

  개의 비임베딩 행렬 매개변수를 보유하는 한편 가중치가 공유된 토큰 임베딩 테이블이 $V d$ 개의 매개변수를 추가합니다:

<!--en:8a9d89b6-->
6-블록 바이트 수준 `GPT`와 12-블록 GPT-2 Small 모두에서 비임베딩 매개변수 수가(무시할 만한 $O(Ld)$ 정규화 이득과 편향을 제외하면) $12 L d^2$ 과 일치함을 검증합니다.

<!--en:da12482e-->
### 매개변수당·토큰당 6 FLOPs($C \approx 6 N D$)

<!--en:ab1ec4af-->
왜 학습 토큰 하나는 $N = 12 L d^2$ 개의 선형 투영 매개변수에 걸쳐 약 $6 N$ FLOPs를 소모할까요?

<!--en:b42a6bac-->
1. **순전파(토큰당 $2 N$ FLOPs):** 토큰 벡터 $\mathbf{x} \in \mathbb{R}^{d_{\textrm{in}}}$ 에 가중치 행렬 $\mathbf{W} \in \mathbb{R}^{d_{\textrm{in}} \times d_{\textrm{out}}}$ 를 곱하면 $d_{\textrm{in}} d_{\textrm{out}}$ 번의 곱셈–덧셈($= 2 P$ FLOPs, $P = d_{\textrm{in}} d_{\textrm{out}}$ 는 행렬의 매개변수 수)을 수행합니다. $D$ 개 토큰에 걸쳐 모든 행렬 매개변수 $N$ 개를 합산하면 순전파 연산량은 $2 N D$ FLOPs가 됩니다.

<!--en:3811d602-->
2. **역전파(토큰당 $4 N$ FLOPs):** $\mathbf{Y} = \mathbf{X}\mathbf{W}$ 를 통과해 역전파하려면 토큰당 크기 $P$ 인 행렬 곱셈이 *두 번* 필요합니다. 활성화 그레이디언트 $\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$($2P$ FLOPs)와 가중치 그레이디언트 $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$($2P$ FLOPs)를 합쳐 역전파 연산량은 $4 N D$ FLOPs가 됩니다.

<!--en:6753554b-->
순전파와 역전파를 더하면 기본적인 학습 연산량 근사식 :cite:`kaplan2020scaling` 을 얻습니다.

<!--en:c4d8ba6a-->
(문맥 윈도 길이 $T$ 에 걸친 어텐션 점수 내적 $Q K^\top$ 및 $A V$ 까지 포함하면 $12 L T d D$ FLOPs가 더해져 $6 N D$ 에 $1 + \frac{T}{6d}$ 가 곱해지지만, $T \ll 6d$ 인 구간에서는 이 인수가 $1$ 에 매우 가깝습니다. 인과적 어텐션 행렬의 마스킹된 절반을 건너뛰는 구현에서는 이 보정항이 절반으로 줄어듭니다.)

<!--en:e35a756b-->
### 하드웨어 연산 카운터와의 산술 검증

<!--en:b0e9cd2e-->
`gpt(256, act='gelu')`의 단일 학습 스텝에서 프레임워크의 정확한 FLOP 카운트를 :eqref:`eq_six_nd` 의 근사와 직접 비교해 검증할 수 있습니다.

<!--en:be97e161-->
PyTorch의 `FlopCounterMode`는 모든 연산자의 FLOPs를 정확히 집계합니다.

<!--en:2f0d4996-->
XLA의 비용 분석기는 CPU에서 컴파일된 프로그램의 FLOPs를 집계합니다.

<!--en:3a148e0d-->
실측된 역전파는 순전파의 약 두 배($2.0\text{--}2.1\times$)이며, (가중치 공유 출력 헤드와 어텐션 점수 항 $12 L T d D$ 까지 반영한) $6 N D$ 는 정확한 연산자 집계와 수 퍼센트 이내로 일치합니다.

<!--en:84b18ab8-->
## WikiText-103에서의 소규모 스케일링 실험

<!--en:be99b4fa-->
### 세 가지 데이터 예산에 걸친 다섯 가지 모델 크기

<!--en:1a4381eb-->
스케일링 거동을 직접 관찰하기 위해 WikiText-103 위에서 **15개 모델** 격자를 학습시킵니다. 비임베딩 매개변수 $N \in [0.3\textrm{M}, 14\textrm{M}]$ 범위를 포괄하는 다섯 가지 아키텍처(`(d, L, H)` 기준 `(96, 3, 4)`부터 `(384, 8, 8)`까지)와 세 가지 스텝 예산 $s \in \{500, 1000, 2000\}$ 스텝(학습 바이트 $D \in \{4.10\textrm{M}, 8.19\textrm{M}, 16.38\textrm{M}\}$ 에 해당)을 교차합니다.

<!--en:6f3071c2-->
말뭉치를 불러온 뒤 폭에 반비례해 스케일링한 최대 학습률 $\eta = 2 \times 10^{-3} \cdot (256 / d)$ 로 $5 \times 3 = 15$ 개 `(size, budget)` 구성을 모두 학습시키며 각 모델의 비임베딩 매개변수 수 `Ns`와 검증 교차 엔트로피 `val`을 기록합니다.

<!--en:99d9b157-->
### 모델 크기, 데이터 예산 및 연산량에 따른 손실

<!--en:544bdad0-->
각 토큰 예산 $D$ 별로 로그 축 위의 비임베딩 매개변수 $N$ 에 대해, 그리고 총 학습 연산량 $C = 6 N D$ 에 대해 검증 교차 엔트로피를 그려 봅니다.

<!--en:32fec6eb-->
동일한 15개 검증 손실을 총 학습 연산량 $C = 6 N D$ 에 대해 다시 그리고(연산량이 $C \approx 2\text{--}3 \times 10^{14}\textrm{ FLOPs}$ 근처로 서로 $2\times$ 이내인 세 실행도 함께 출력함), FLOP 예산이 커질수록 연산량 최적 모델 크기가 어떻게 위쪽으로 이동하는지 살펴봅니다.

<!--en:9c2394cd-->
두 가지 뚜렷한 패턴이 눈에 띕니다.

<!--en:800641f1-->
1. 가장 큰 토큰 예산($2{,}000$ 스텝, $D = 16.4\textrm{M}$ 바이트)에서는 소형·중형 모델 구간에서 검증 손실이 $\log N$ 에 거의 선형으로 감소하다가 가장 큰 모델($N = 14.16\textrm{M}$)에서 평탄하게 꺾입니다. $14\textrm{M}$ 개 매개변수에 비해 $2{,}000$ 스텝(매개변수당 $D/N \approx 1.2$ 바이트)은 여전히 데이터가 턱없이 부족하기 때문입니다.

<!--en:0d8dc7f6-->
2. 15개 실행 전체를 총 학습 FLOPs $C = 6 N D$ 에 대해 그리면 하단 포락선이 **파레토 최적 연산 경계**(Pareto-optimal compute frontier)를 그립니다. 낮은 연산량에서는 작은 모델이 이기지만, 연산량이 커져 충분한 스텝이 주어지면 더 큰 모델이 작은 모델을 추월합니다.

<!--en:0caaf108-->
## 연산량 최적 배분(Chinchilla 스케일링)

<!--en:fa3d0698-->
### Chinchilla 매개변수 법칙

<!--en:dcf8a1fa-->
:citet:`hoffmann2022training`(및 이를 재적합한 :citet:`Besiroglu.Erdil.Barnett.ea.2024`)는 검증 손실 곡면 $\mathcal{L}(N, D)$ 를 줄일 수 없는 텍스트 엔트로피 하한 $L_\infty$ 와 $N$, $D$ 에 대한 두 멱법칙 페널티의 합으로 모형화합니다.

<!--en:0bd0635c-->
### 연산량 최적 분할($N^*(C)$ 와 $D^*(C)$)

<!--en:e67a1825-->
$C = 6 N D$ 제약 조건 아래 $N$ 과 $D$ 에 대해 :eqref:`eq_chinchilla_law` 의 손실을 최소화하면($D = C / (6N)$ 을 대입하고 $\partial \mathcal{L} / \partial N = 0$ 으로 놓음), 최적 모델 크기 $N^*(C)$ 와 최적 토큰 예산 $D^*(C)$ 모두 멱법칙 스케일링을 따릅니다.

<!--en:b48111c1-->
여기서 각 상수와 지수는 다음과 같습니다.

<!--en:3c95af28-->
![매개변수와 학습 토큰 평면 위에 그린 Chinchilla 법칙의 손실 등고선(아래 소개할 Besiroglu et al. (2024)의 재적합 상수 사용). 파선은 동일 연산량 예산 $C = 6ND$, 점은 각 예산의 연산량 최적 모델, 주황색 실선은 연산량 최적 경로입니다. Chinchilla를 나타내는 네모는 해당 예산의 최적점 바로 위에 놓여 점을 덮는 반면, 비슷한 예산을 쓴 Llama 3 8B는 최적 크기의 10분의 1 지점으로 경로에서 한참 벗어나 있습니다.](../img/mdl-transformers-chinchilla.svg)

<!--en:fa5e0893-->
$\alpha \approx \beta \approx 0.34\text{--}0.37$ 이므로 지수는 $a \approx b \approx 0.5$ 를 만족합니다. 즉, 학습 연산량 $C$ 가 $100\times$ 커지면 모델 크기 $N^*$ 와 학습 토큰 $D^*$ 모두 약 $\sim 10\times$ 씩 커지면서 연산량 최적 비율인 매개변수당 약 $D^* / N^* \approx 20$ 토큰이 대략 일정하게 유지됩니다.

<!--en:c3d85ec4-->
이 질문에 처음부터 이런 답이 나왔던 것은 아닙니다. 그보다 2년 앞서 :citet:`kaplan2020scaling` 에서는 같은 형태의 멱법칙을 적합하고 추가 연산량의 대부분을 모델 크기에 투입해야 한다는 결론($N^* \propto C^{0.73}$, 데이터에는 $D^* \propto C^{0.27}$ 만 배분)을 내렸습니다(:numref:`fig_mdl-transformers-kaplan-chinchilla`). 두 연구의 결론이 엇갈린 주된 원인은 학습률 스케줄이었습니다. Kaplan 등은 모든 실행에 단일 스케줄을 고정한 채 아직 학습률이 충분히 감쇠하지 않은 중간 체크포인트에서 작은 토큰 예산의 손실을 읽었습니다. 이렇게 하면 적은 토큰으로 학습한 성능이 실제보다 나쁘게 측정되어 데이터의 가치가 과소평가됩니다. 또한 실험한 모델도 최대 $1.5\textrm{B}$ 매개변수로 작았습니다. 반면 Hoffmann 등은 최대 $16\textrm{B}$ 매개변수 모델을 학습시키면서 코사인 스케줄 주기를 각 실행의 길이에 정확히 맞췄습니다. 앞선 격자 실험도 이와 동일하게 설계했기 때문에 15개 실행 각각이 고유한 코사인 감쇠 주기를 가졌습니다(그렇게 하지 않을 때 생기는 왜곡은 :exref:`ex_scaling-laws-frozen-learning-rate` 에서 직접 측정합니다).

<!--en:6bd3bd5e-->
![문헌에 발표된 두 지수 $0.73$(Kaplan et al.)과 $0.5$(Hoffmann et al.)에 따른 학습 연산량 대 연산량 최적 모델 크기. 두 직선은 $10^{18}$ FLOPs에서 동일한 모델을 지나도록 맞췄으며 기울기만 각 논문에서 가져왔습니다. 예산이 $100\times$ 커질 때 첫 번째 지수는 $29\times$ 더 큰 모델을 요구하는 반면 두 번째 지수는 $10\times$ 더 큰 모델을 요구합니다. 네모 표시는 Chinchilla입니다.](../img/mdl-transformers-kaplan-chinchilla.svg)

<!--en:d1633d65-->
아래 `optimum` 함수는 Chinchilla의 학습 예산인 $C = 5.76 \times 10^{23}$ FLOPs에서 Hoffmann 등이 발표한 상수와 Besiroglu 등의 재적합 상수로 :eqref:`eq_chinchilla_optimum` 의 값을 각각 계산합니다.

<!--en:5168d889-->
### 추론 효율을 위해 Chinchilla 최적점 너머까지 학습하기

<!--en:e7c562b1-->
왜 Llama 3 8B(:numref:`fig_mdl-transformers-chinchilla`)는 동일한 사전학습 연산량 $C \approx 7 \times 10^{23}$ FLOPs로 $1.4\textrm{T}$ 토큰에서 Chinchilla 최적 크기인 $70\textrm{B}$ 모델을 학습시키는 대신, 80억(8B) 매개변수 모델을 $15\textrm{T}$ 토큰(매개변수당 $D / N \approx 1{,}875$ 토큰, Chinchilla 비율의 거의 $100\times$)으로 학습시켰을까요?

<!--en:1fcebce4-->
Chinchilla는 배포 이후 모델을 서빙하며 소비하는 $2 N D_{\textrm{inf}}$ 추론 FLOPs와 KV 캐시 메모리를 무시하고 **오직 사전학습 FLOPs $6 N D$ 만** 최소화하기 때문입니다 :cite:`Sardana.Portes.Doubov.ea.2024`. 등손실 곡선 $\mathcal{L}(N, D) = \mathcal{L}_{\textrm{target}}$ 을 따라 이동해 보면, $15\textrm{T}$ 토큰으로 과잉 학습된 8B 모델은 Chinchilla 비율로 배분된 $30\textrm{B}\text{--}40\textrm{B}$ 모델에 버금가는 손실에 도달하면서도 이후 생성하는 모든 추론 토큰의 서빙 비용을 $4\text{--}5\times$ 저렴하게 만듭니다.

<!--en:30ac03ff-->
## 요약

<!--en:ac4cdbb6-->
SwiGLU($d_{\textrm{ff}} \approx \frac{8}{3}d$)를 사용하는 폭 $d$ 의 밀집 $L$ 층 트랜스포머는 **$N \approx 12 L d^2$**개의 비임베딩 행렬 매개변수(어텐션에 $4 L d^2$, FFN에 $8 L d^2$)를 포함하며, 토큰 $D$ 개에 걸쳐 **$C \approx 6 N D$** 학습 FLOPs(순전파 $2 N D$, 역전파 $4 N D$, :eqref:`eq_six_nd`)를 소모합니다. **Chinchilla 스케일링 법칙** $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$(:eqref:`eq_chinchilla_law`) 아래에서 고정된 사전학습 연산량 $C = 6 N D$ 로 검증 손실을 최소화하면 매개변수와 토큰이 지수 $a = \beta/(\alpha+\beta) \approx 0.5$ 및 $b = \alpha/(\alpha+\beta) \approx 0.5$(:eqref:`eq_chinchilla_optimum`–:eqref:`eq_chinchilla_allocation`)로 함께 커지며 매개변수당 약 $D^* / N^* \approx 20$ 토큰의 비율을 이룹니다. 여기에 **수명 주기 추론 연산량**($2 N D_{\textrm{inf}}$)과 서빙 지연 시간까지 반영하면 총 연산량 최적점은 등손실 곡선을 따라 매개변수당 수백에서 수천 토큰으로 과잉 학습된 더 작은 모델 $N$ 쪽으로 이동합니다.

<!--en:2294243a-->
## 연습 문제

<!--en:517384ad-->
1. **어텐션 점수 FLOP 보정항($1 + T / (6d)$).** :eqref:`eq_six_nd` 에서는 어텐션 점수/값 곱셈 $\mathbf{Q}\mathbf{K}^\top$, $\mathbf{A}\mathbf{V}$ 와 출력 헤드 $\mathbf{H}^{(L)}\mathbf{E}^\top$ 를 생략했습니다.
   1. 폭 $d$, 윈도 길이 $T$ 인 $L$-블록 모델에서 순전파 어텐션 내적이 윈도당 $4 L T^2 d$ FLOPs(토큰당 $4 L T d$ FLOPs)를 수행하고, 순전파 + 역전파 어텐션 내적은 토큰당 $12 L T d$ FLOPs(FlashAttention이 인과 대칭성을 활용하면 $6 L T d$)를 수행함을 보이십시오.
   2. $6 N = 72 L d^2$ 에 대한 $6 L T d$ 의 비율을 구해 인과적 어텐션이 $T / (12 d)$(인과 타일 생략 없이는 $T / (6 d)$)의 상대 FLOP 비율을 추가함을 보이십시오. Llama 3 8B($d = 4096$)에서 어텐션 FLOPs가 선형 투영 FLOPs와 같아지는 문맥 길이 $T^*$ 는 얼마입니까?

<!--en:f84661f4-->
2. **스케일링 격자의 전체 매개변수 대 비임베딩 매개변수.** 5가지 크기의 WikiText-103 실험에서는 모두 바이트 어휘 사전($V = 256$)을 썼기 때문에 $V d$ 가 $12 L d^2$ 의 최대 약 $7\%$ 에 불과했습니다. 동일한 다섯 가지 `(d, L, H)` 백본이 $V = 128{,}256$ 토큰의 BPE 어휘 사전(Llama 3)을 사용했다고 가정하고 `census`를 다시 계산하십시오. 가장 작은 모델(`d=96, L=3`)과 가장 큰 모델(`d=384, L=8`)에서 임베딩 테이블은 전체 매개변수의 몇 퍼센트를 차지하며, 왜 :citet:`kaplan2020scaling` 에서는 $N_{\textrm{total}}$ 대신 $N_{\textrm{non-emb}} = 12 L d^2$ 에 대해 멱법칙을 적합했습니까?
   :exlabel:`ex_scaling-laws-embedding-count`

<!--en:8e91ef28-->
3. **코사인 감쇠 주기 일치 대 고정 스텝 주기.** 15-실행 스케일링 실험에서는 각 예산 $s \in \{500, 1000, 2000\}$ 마다 스텝 $s$ 에서 학습률을 0으로 감쇠시키는 자체 코사인 스케줄을 실행했습니다(스케줄을 실행 길이에 맞춘 것이 :citet:`kaplan2020scaling` 에 대한 :citet:`hoffmann2022training` 의 핵심 교정이었음). `LMOptimizer` 내부에 단일 고정 코사인 주기 `num_steps=2000`을 설정한 채 중형 모델 `(192, 4, 6)`을 실행하고 단순히 스텝 500, 1000, 2000에서의 검증 손실을 읽어 세 예산과 비교하십시오. $s = 500$ 과 $s = 1000$ 에서 학습률을 끝까지 감쇠시키지 않으면 짧은 실행의 손실이 얼마나 과대평가됩니까?
   :exlabel:`ex_scaling-laws-frozen-learning-rate`

<!--en:a47d04bb-->
4. **15점 격자에 Chinchilla 법칙 적합하기.** `scipy.optimize.minimize`(또는 격자 탐색 + 비선형 최소제곱법)를 사용해 WikiText-103 실험에서 측정한 15개 `(N, D, val_loss)` 점에 :eqref:`eq_chinchilla_law` 의 매개변수 $(L_\infty, A, B, \alpha, \beta)$ 를 적합하십시오. 바이트 수준 15점 격자에서 얻어지는 스케일링 지수 $a = \beta/(\alpha+\beta)$ 와 $b = \alpha/(\alpha+\beta)$ 는 얼마입니까?
   :exlabel:`ex_scaling-laws-fit-grid`

<!--en:a20fe21b-->
5. **추론 수요 $D_{\textrm{inf}}$ 를 반영한 수명 주기 연산량 최적화.** 크기 $N$ 인 모델을 토큰 $D$ 개로 학습시킨 뒤 추론 토큰 $D_{\textrm{inf}}$ 개를 서빙하는 데 배포하면 전체 수명 주기 동안 총 $C_{\textrm{tot}}(N, D) = 6 N D + 2 N D_{\textrm{inf}}$ FLOPs를 소모합니다.
   1. 제약식 $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta} = \mathcal{L}_{\textrm{target}}$ 에 라그랑주 승수법을 적용하여, 수명 주기 연산량 최소점 $(N^*, D^*)$ 에서 한계 비율이 다음을 만족함을 보이십시오.

      $$\frac{\beta B (D^*)^{-\beta}}{\alpha A (N^*)^{-\alpha}} \;=\; \frac{6 N^* D^*}{6 N^* D^* + 2 N^* D_{\textrm{inf}}} \;=\; \frac{1}{1 + \frac{D_{\textrm{inf}}}{3 D^*}}.$$

   2. $D_{\textrm{inf}} = 0$ 일 때 이 식이 Chinchilla 균형식 $\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$ 로 환원됨을 확인하고, $\mathcal{L}_{\textrm{target}} = \mathcal{L}(70\textrm{B}, 1.4\textrm{T})$ 에서 $D_{\textrm{inf}} \in \{10\textrm{T}, 100\textrm{T}, 500\textrm{T}\}$ 토큰일 때 $(N^*, D^*)$ 를 수치적으로 구하십시오.
   :exlabel:`ex_scaling-laws-training-for-inference`

<!--en:ad025382-->
6. **활성화 체크포인팅과 $8 N D$ 규칙.** 전체 블록 수준 활성화 체크포인팅은 순전파($2 N D$ FLOPs) 중 각 블록의 입력 $\mathbf{X}^{(\ell-1)}$ 만 저장하고, 역전파 시 역방향 행렬 곱셈($4 N D$ FLOPs)을 계산하기 직전에 각 블록의 순전파를 한 번 다시 계산합니다. 활성화 체크포인팅이 사전학습 연산량 공식을 $C \approx 6 N D$ 에서 $C \approx 8 N D$ 로 바꿈을 보이고, 고정된 FLOP 예산 $C$ 에서 :eqref:`eq_chinchilla_optimum` 의 $6$ 을 $8$ 로 바꾸면 $N^*(C)$ 와 $D^*(C)$ 가 몇 배로 스케일링되는지 구하십시오.

<!--en:128c43b6-->
[토론](https://d2l.discourse.group/t/36780)

<!--en:e771fb7a-->
신경망 스케일링 법칙과 연산량 최적 학습(Chinchilla)<br>**N ≈ 12Ld² & C ≈ 6ND · 15-모델 스케일링 격자 · 등연산량 등고선 · Chinchilla 최적점 · 추론을 위한 과잉 학습**

<!--en:01b31777-->
::: {.slide title="10²⁵-FLOP 학습을 시작 전에 미리 설계해야 하는 이유"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:57bce442-->
- 최전선 언어 모델의 사전학습은 수천 개의 GPU를 수개월간 가동하는 단발성 대규모 자본 지출입니다(Llama 3 405B 기준 $3.8 \times 10^{25}\text{ FLOPs}$).

<!--en:c7f196dd-->
- **근본적인 자원 배분 질문:** 고정된 학습 연산 예산 $C \approx 6 N D$ 가 주어졌을 때, 검증 손실 $\mathcal{L}(N, D)$ 를 최소화하려면 $C$ 를 모델 매개변수 $N$ 과 학습 토큰 $D$ 사이에 어떻게 배분해야 할까요?

<!--en:6e893d87-->
::: {.slide title="매개변수 집계: 블록(12Ld²) 대 임베딩(Vd)"}

<!--en:90b25bbf-->
[매개변수 산정]{.kicker}

<!--en:4fe3c052-->
$H_{\text{kv}} = H$ 이고 `SwiGLU`($d_{\text{ff}} \approx \frac{8}{3}d$)를 쓰는 폭 $d$ 의 $L$-블록 밀집 트랜스포머에서 각 블록은 어텐션 가중치 $4d^2$ 개와 FFN 가중치 $8d^2$ 개를 보유합니다:

<!--en:c85e2d1a-->
- **작은 어휘 사전($V = 256$ 바이트):** 임베딩 테이블은 $4.79\text{M}$ 매개변수 모델의 $1.4\%$ 에 불과합니다($N_{\text{blocks}} = 12.01\,L d^2$).

<!--en:d5514c9c-->
- **큰 BPE 어휘 사전(GPT-2 Small의 $V = 50{,}257$):** 임베딩 및 위치 테이블이 전체 $124.4\text{M}$ 개 중 $39.4\text{M}$($31.6\%$)을 차지하며, 12개 블록이 $85.0\text{M}$($12.02\,L d^2$)을 보유합니다.

<!--en:fd08bfb3-->
::: {.slide title="매개변수 집계 함수 구현"}

<!--en:90b25bbf-2-->
[매개변수 산정]{.kicker}

<!--en:445b2c32-->
::: {.slide title="학습에 매개변수당·토큰당 6 FLOPs가 드는 이유"}

<!--en:65fdc80c-->
[C ≈ 6ND 법칙]{.kicker}

<!--en:4998f802-->
- 토큰 $D$ 개에 걸쳐 매개변수 $P = d_{\text{in}} d_{\text{out}}$ 개를 갖는 각 선형 투영 $\mathbf{Y} = \mathbf{X}\mathbf{W}$ 의 연산량은 다음과 같습니다:
  $$C \approx \underbrace{2 N D}_{\text{forward}} + \underbrace{4 N D}_{\text{backward}} = 6 N D$$

<!--en:3f5f8bbe-->
- **순전파(토큰당 $2P$ FLOPs):** $\mathbf{Y} = \mathbf{X}\mathbf{W}$.

<!--en:d3bf5a09-->
- **역전파(토큰당 $4P$ FLOPs):** 활성화 그레이디언트 $\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$($2P$) + 가중치 그레이디언트 $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$($2P$).

<!--en:80ec9019-->
::: {.slide title="어텐션 점수 내적 항 반영하기"}

<!--en:547e34fe-->
[어텐션 FLOP 항]{.kicker}

<!--en:b0e8eced-->
- 각 블록 내부에서 어텐션은 $\mathbf{Q}\mathbf{K}^\top$ 와 $\mathbf{A}\mathbf{V}$ 도 계산하므로(토큰당 순전파 $4Td$ FLOPs 대 선형 투영 $24d^2$ FLOPs), $T / (6d)$ 의 상대 보정항이 붙습니다(인과적 타일 생략 시 $T / (12d)$).

<!--en:8416a8ec-->
- **짧은 문맥($T \ll 6d$):** 바이트 수준 GPT($T = 128, d = 256$)에서는 약 $\approx +8\%$ 에 불과합니다.

<!--en:5e7f7910-->
- **장문맥 교차점($T \ge 6d$):** Llama 3 8B($d = 4{,}096$)에서는 $T = 6d = 24{,}576$ 토큰에서 투영 FLOPs와 같아집니다.

<!--en:04d9fdad-->
::: {.slide title="정확한 하드웨어 카운터로 C ≈ 6ND 검증하기" only="pytorch"}

<!--en:f795cc80-->
[경험적 FLOP 점검]{.kicker}

<!--en:6eebfcbf-->
`FlopCounterMode`로 배치 $(64, 128)$($D_{\text{step}} = 8{,}192$ 토큰)에서 `gpt(256, act='gelu')`의 순전파 + 역전파 전체 1스텝을 측정하면 해석적 유도식이 확인됩니다:

<!--en:447e8b6d-->
정확한 행렬 곱셈 FLOP 집계는 **$1.082 \times 6 N D$**로 나타나 $1 + \frac{4 L T d}{2 N} = 1.082$ 와 소수점 셋째 자리까지 일치하며, 역전파 대 순전파 비율도 **$\mathbf{2.00}$**($4 N D$ 대 $2 N D$)입니다.

<!--en:1bfbea00-->
::: {.slide title="정확한 하드웨어 카운터로 C ≈ 6ND 검증하기" only="jax"}

<!--en:f795cc80-2-->
[경험적 FLOP 점검]{.kicker}

<!--en:83d14f1a-->
컴파일된 스텝의 HLO `cost_analysis()`로 배치 $(64, 128)$($D_{\text{step}} = 8{,}192$ 토큰)에서 `gpt(256, act='gelu')`의 순전파 + 역전파 전체 1스텝을 측정하면 해석적 유도식이 확인됩니다:

<!--en:518ebe35-->
HLO 비용 분석기는 **$1.116 \times 6 N D$**와 역전파 대 순전파 비율 **$2.06$**을 보고하여, 행렬 곱셈 예측치 $1 + \frac{4 L T d}{2 N} = 1.082$ 및 비율 $2$($4 N D$ 대 $2 N D$)보다 수 퍼센트 높게 나타납니다.

<!--en:25750c16-->
::: {.slide title="WikiText-103에서의 15-모델 경험적 스케일링 연구"}

<!--en:e531ac0c-->
[스케일링 격자 설계]{.kicker}

<!--en:43d4b08f-->
신경망 스케일링 법칙을 직접 확인하기 위해 비임베딩 매개변수 $N$ 의 $43\times$ 범위와 세 가지 데이터 예산 $D$ 에 걸친 **15개 바이트 수준 GPT**의 $5 \times 3$ 격자를 학습시킵니다:

<!--en:7e8a068b-->
| 실험 축 | 15-실행 격자의 설정값 | 범위 및 목적 |

<!--en:bdfc8c0d-->
| **5가지 백본 크기 `(d, L, H)`** | `(96, 3, 4)`, `(128, 3, 4)`, `(192, 4, 6)`, `(256, 6, 8)`, `(384, 8, 8)` | 비임베딩 매개변수 $N \in [0.33\text{M},\; 14.16\text{M}]$ ($43\times$ 범위) |

<!--en:b44b3ffd-->
| **3가지 스텝 예산($s$ 스텝)** | $500$, $1{,}000$, $2{,}000$ 스텝(스텝당 $8{,}192$ 바이트) | $D \in \{4.1\text{M},\; 8.2\text{M},\; 16.4\text{M}\}$ 바이트($270\text{M}$ 말뭉치의 $\le 6\%$) |

<!--en:0844045d-->
| **폭 스케일링 피크 학습률** | $\eta_{\max}(d) = 2 \times 10^{-3} \cdot (256 / d)$ | 최적 AdamW 학습률은 모델 폭 $d$ 에 반비례함 |

<!--en:d94ec85a-->
| **일치시킨 코사인 주기** | 웜업 $\max(100, s/10)$, 스텝 $s$ 에서 코사인 감쇠가 $0$ 에 도달 | 모든 실행을 자체 어닐링된 스케줄 종료 시점에서 평가 |

<!--en:c95a1b47-->
::: {.slide title="주의: 고정된 학습률 주기는 스케일링 지수를 왜곡함"}

<!--en:80b628f4-->
[실험 방법론 함정]{.kicker}

<!--en:2db1feaa-->
- **Kaplan et al. (2020)에 대한 Hoffmann et al. (2022)의 교정:** 단일 $2{,}000$-스텝 코사인 스케줄에서는 스텝 $500$ 의 학습률이 여전히 정점 근처에 머물러 있습니다($\eta_{500} \approx 0.9\,\eta_{\max}$).

<!--en:46964393-->
- **소규모 예산에 대한 체계적 편향:** 충분히 감쇠하지 않은 중간 체크포인트를 읽으면 짧은 실행의 손실이 인위적으로 부풀려져 추가 토큰 $D$ 가 추가 매개변수 $N$ 보다 덜 가치 있어 보이게 됩니다.

<!--en:9b405c36-->
::: {.slide title="격자 결과: N만 단독으로 키울 때의 수확 체감"}

<!--en:3819a9f6-->
[경험적 스케일링 곡면]{.kicker}

<!--en:96a546c8-->
- **고정 토큰 $D$ 에서 $N$ 증가:** 모델 크기를 $0.59\text{M} \to 1.77\text{M}$ 으로 3배 키우면 손실이 $0.05\text{--}0.09\text{ nats}$ 줄어드는 반면, $4.72\text{M} \to 14.16\text{M}$ 으로 3배 키워도 $500\text{--}2{,}000$ 스텝에서는 $14.16\text{M}$ 모델에 데이터가 부족해 $0.02\text{--}0.04\text{ nats}$ 만 줄어듭니다.

<!--en:c6ff6572-->
- **고정 크기 $N$ 에서 $D$ 증가:** 토큰 수를 4배($4.1\text{M} \to 16.4\text{M}$) 늘리면 모든 모델 크기에서 검증 손실이 **$0.20\text{--}0.27\text{ nats}$** 낮아집니다.

<!--en:dc0bfcc0-->
::: {.slide title="등연산량 상충 관계: 더 오래 학습한 작은 모델의 승리"}

<!--en:cc89a756-->
[파레토 연산 경계]{.kicker}

<!--en:4a2a1b2c-->
- **15개 실행을 총 FLOPs $C = 6 N D$ 에 대해 그리기:** 서로 다른 모델 크기의 곡선이 연산량 $C$ 에서 겹치는 구간에서는 **더 많은 토큰으로 학습한 더 작은 모델**이 일관되게 더 낮은 검증 손실을 달성합니다.

<!--en:e41fb840-->
- **구체적인 등연산량 비교:**
  - $D = 4.1\text{M}$ 에서 $N = 14.16\text{M}$ ($C = 3.5 \times 10^{14}$): **$1.42\text{ nats}$**
  - $D = 8.2\text{M}$ 에서 $N = 4.72\text{M}$ ($C = 2.3 \times 10^{14}$): **$1.34\text{ nats}$**
  - $D = 16.4\text{M}$ 에서 $N = 1.77\text{M}$ ($C = 1.7 \times 10^{14}$): **$1.29\text{ nats}$**(*절반*의 FLOPs로 최저 손실 달성).

<!--en:aa7ee6b2-->
::: {.slide title="Chinchilla 매개변수 스케일링 법칙"}

<!--en:ad7f80de-->
[매개변수 손실 곡면]{.kicker}

<!--en:87174072-->
- Hoffmann et al. (2022)는 검증 손실 $\mathcal{L}(N, D)$ 를 세 덧셈 항으로 분해합니다:
  $$\mathcal{L}(N, D) = L_\infty + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

<!--en:d00ebf57-->
- **엔트로피 하한($L_\infty \approx 1.7\text{--}1.8$):** 자연어의 줄일 수 없는 고유 엔트로피.

<!--en:c0b133b6-->
- **모델 용량($A / N^\alpha$) & 데이터 표본($B / D^\beta$):** $\alpha \approx 0.35, \beta \approx 0.37$ 을 갖는 멱법칙 페널티.

<!--en:65d4d0d7-->
::: {.slide title="연산량 최적 분할 N*(C)와 D*(C) 유도하기"}

<!--en:96ee8bde-->
[제약 조건부 최적화]{.kicker}

<!--en:6a370cef-->
고정 연산 예산 $C = 6 N D$ 아래에서 $\mathcal{L}(N, D)$ 를 최소화하기 위해 $D = C / (6N)$ 을 $\mathcal{L}(N, C/(6N))$ 에 대입하고 $N$ 에 대한 도함수를 0으로 놓습니다:

<!--en:73fcc85d-->
- **한계 수익 일치($\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$):** 연산량 최적점에서는 유한 모델 페널티와 유한 데이터 페널티가 비례하는 크기로 줄어듭니다:
  $$N^*(C) = G\left(\frac{C}{6}\right)^a, \qquad D^*(C) = G^{-1}\left(\frac{C}{6}\right)^b$$
  여기서 $a = \frac{\beta}{\alpha + \beta}$, $b = \frac{\alpha}{\alpha + \beta}$, $G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}$ 입니다.

<!--en:293c5ae9-->
- **동등 비율 확장($a \approx b \approx 0.5$):** $\alpha \approx \beta$ 이므로 연산량 $C$ 를 $100\times$ 키우면 **$N^*$ 와 $D^*$ 모두 약 $\sim 10\times$ 씩** 커집니다.

<!--en:837229fa-->
::: {.slide title="등연산량 등고선과 연산량 최적 경로"}

<!--en:9914b045-->
[기하학적 직관]{.kicker}

<!--en:8e4846b4-->
- **등연산량(IsoFLOP) 예산선(파선, 로그–로그 축에서 기울기 $-1$):** 일정한 학습 연산량 $C = 6 N D$ 를 나타내는 직선들입니다.

<!--en:8c24a580-->
- **연산량 최적 능선(주황색 실선, 기울기 $\approx +1$):** 각 예산선이 가능한 가장 낮은 손실 등고선과 접하는 접점 $(N^*(C), D^*(C))$ 들을 잇습니다.

<!--en:a3700fa1-->
- **매개변수당 20 토큰 규칙:** 주황색 경로를 따라 매개변수당 약 $D^* / N^* \approx 20$ 토큰 비율이 유지됩니다(`Chinchilla` 70B, $1.4\text{T}$ 토큰).

<!--en:bc13df1d-->
::: {.slide title="등연산량 등고선과 연산량 최적 경로 (계속)"}

<!--en:9914b045-2-->
[기하학적 직관]{.kicker}

<!--en:6c12c439-->
Chinchilla 예산 $C = 5.76 \times 10^{23}$ FLOPs에서 문헌에 발표된 두 적합식의 닫힌 형태 최적해 $N^*(C), D^*(C)$ 를 계산합니다:

<!--en:9569ad11-->
::: {.slide title="Kaplan (2020) 대 Chinchilla (2022) 결과 조화시키기"}

<!--en:13b166b0-->
[지수가 달라진 이유]{.kicker}

<!--en:f3ded24d-->
- **Kaplan et al. (2020):** 감쇠가 끝나지 않은 학습률 스케줄에서 중간 손실을 읽고 임베딩 매개변수 $V d$ 를 제외하여 $N^* \propto C^{0.73}, D^* \propto C^{0.27}$ 을 얻었습니다.

<!--en:019278e0-->
- **Chinchilla (2022) & 재현 연구:** 코사인 감쇠 주기를 각 예산 $s$ 에 맞추고 전체 매개변수/FLOPs를 반영하면 $N^* \propto C^{0.50}, D^* \propto C^{0.50}$($D^* / N^* \approx 20$)을 얻습니다.

<!--en:d0c703e0-->
::: {.slide title="실제 배포 모델들이 Chinchilla 비율을 훌쩍 넘겨 학습하는 이유"}

<!--en:acef1204-->
[추론 인지 스케일링]{.kicker}

<!--en:b34a3f48-->
최근 오픈 가중치 모델들이 각자의 Chinchilla 사전학습 최적점 대비 어디에 위치하는지 살펴봅시다:

<!--en:4f730c05-->
- **Chinchilla는 사전학습 비용($6 N D$)만 최적화함:** 공개 후 모델을 서빙하며 소비하는 추론 FLOPs(생성 토큰당 $2 N$)와 VRAM 비용에는 **가중치를 전혀 두지 않습니다**.

<!--en:f49b6d65-->
- **최적점 근처의 완만한 손실 등고선:** `Llama 3 8B`를 $15\text{T}$ 토큰($1{,}875\text{ tokens/param}$, 해당 예산 Chinchilla 최적 크기의 $0.10\times$)으로 학습하면 Chinchilla 최적 $\sim 80\text{B}$ 모델 대비 손실은 단 $+0.054\text{ nats}$ 만 늘어나면서 **모든 추론 토큰 생성 비용은 약 $\sim 10\times$ 저렴**해집니다.

<!--en:8f110e0c-->
::: {.slide title="수명 주기 연산량: 사전학습과 서빙의 균형"}

<!--en:ffcf5006-->
[총 소유 비용]{.kicker}

<!--en:dc1a06a2-->
- 학습 토큰 $D$ 개와 생성 추론 토큰 $D_{\text{inf}}$ 개에 걸친 전체 수명 주기 연산량은 다음과 같습니다:
  $$C_{\mathrm{lifetime}}(N, D) = 6 N D + 2 N D_{\mathrm{inf}}$$

<!--en:f82da7cc-->
- **동등 손실 34B Chinchilla 모델 대비 Llama 3 8B($D = 15\text{T}$)의 손익분기점:** 사전학습에 추가로 투입한 $5.9 \times 10^{23}$ FLOPs가 생성 토큰당 $5.2 \times 10^{10}\text{ FLOPs}$ 를 절약하여 **추론 토큰 약 $D_{\text{inf}} \approx 11.3\text{T}$ 개** 이후에는 투자 비용을 완전히 회수합니다.

<!--en:3fd13d7a-->
::: {.slide title="개념 점검: FLOP 산정과 예산 배분"}

<!--en:929b7671-->
[개념 점검]{.kicker}

<!--en:025f4585-->
세 가지 계산 문제로 스케일링 법칙의 이해도를 점검해 보십시오:

<!--en:684dcdda-->
1. **GPT-2 Small 연산량 및 어텐션 보정항:** GPT-2 Small은 총 매개변수가 $N = 124\text{M}$ 개($d = 768$)이며 문맥 길이 $T = 1{,}024$ 에서 약 $D = 10\text{B}$ 토큰으로 학습되었습니다. $6ND$ 학습 FLOPs와 상대 어텐션 점수 보정항 $T / (6d)$ 를 추정하십시오.

<!--en:26099519-->
2. **연산 예산 100배 확대:** 한 연구실이 사전학습 연산 예산 $C$ 를 $100\times$($10^{23}$ 에서 $10^{25}\text{ FLOPs}$ 로) 늘린다면, Chinchilla 연산량 최적 경로($a \approx b \approx 0.5$) 위에 머물기 위해 모델 매개변수 $N^*$ 와 학습 토큰 $D^*$ 를 각각 몇 배로 키워야 합니까?

<!--en:86abd34e-->
3. **활성화 체크포인팅($8ND$):** 전체 블록 수준 활성화 체크포인팅은 역전파($4ND$) 도중 순전파($2ND$)를 한 번 다시 계산합니다. 토큰당 학습 비용 공식은 어떻게 바뀝니까?

<!--en:557b98b6-->
**정답:**

<!--en:8f73aac5-->
1. **$C \approx 6 \times (1.24 \times 10^8) \times 10^{10} \approx \mathbf{7.4 \times 10^{18}\text{ FLOPs}}$**이며, 선형 투영 위에 어텐션 항이 $T / (6d) = 1024 / (6 \times 768) \approx \mathbf{22.2\%}$ 를 추가로 더합니다.

<!--en:59176b1f-->
2. $N^*$ 와 $D^*$ 모두 **$100^{0.5} = \mathbf{10\times}$** 키우며, 매개변수당 약 $D^* / N^* \approx 20$ 토큰 비율은 그대로 유지됩니다.

<!--en:055a1c49-->
3. 층당 $O(1)$ 활성화 메모리를 얻는 대가로 총 학습 연산량이 $C \approx 6 N D$ 에서 **$C \approx (2 + 2 + 4) N D = \mathbf{8 N D}$**로 $33\%$ 증가합니다.

<!--en:e3222d32-->
::: {.slide title="요약: 매개변수, FLOP 및 Chinchilla 스케일링 법칙"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:8702d295-->
| 법칙 / 물리량 | 공식 | 실무적 의미 및 어림 규칙 |

<!--en:e6dac5e6-->
| **비임베딩 매개변수** | $N \approx 12 L d^2$ ($4 L d^2$ 어텐션 $+ 8 L d^2$ FFN) | 밀집 모델에서 오차 $<1\%$; 공유 임베딩은 $V d$ 추가 |

<!--en:a9c049c2-->
| **학습 FLOPs** | $C \approx 6 N D \cdot \bigl(1 + \frac{T}{6d}\bigr)$ | 순전파 $2ND$ $+ 4ND$ 역전파; 어텐션은 $T \gtrsim 6d$ 일 때만 지배적 |

<!--en:9d4de3d2-->
| **Chinchilla 손실 곡면** | $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$ | 엔트로피 하한, 용량 오차, 데이터 오차로의 덧셈 분해 |

<!--en:02db57ea-->
| **연산량 최적 분할** | $N^*(C) \propto C^{\frac{\beta}{\alpha+\beta}} \approx C^{0.5},\; D^*(C) \propto C^{0.5}$ | $\sqrt{C}$ 에 맞춰 $N$ 과 $D$ 를 동등 확장; $D^* / N^* \approx 20\text{ tokens/param}$ 유지 |

<!--en:93494dbf-->
| **추론 최적 이동** | $\mathcal{L}(N,D)=\mathcal{L}_0$ 위에서 $6 N D + 2 N D_{\text{inf}}$ 최소화 | 서빙 비용 절감을 위해 더 작은 모델을 $200\text{--}2{,}000\text{ tokens/param}$ 까지 학습 |
