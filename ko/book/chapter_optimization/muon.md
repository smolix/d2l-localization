<!--en:ec4f9b5c-->
# Muon

<!--en:2de61e91-->
지금까지 살펴본 모든 옵티마이저(SGD, 모멘텀, AdamW)는 신경망의 매개변수를 구조 없는 평탄한 벡터로 취급합니다. 심지어 AdamW조차 가중치 행렬 $\mathbf{W}$ 의 각 원소 $W_{ij}$ 마다 두 개의 스칼라 평균 $(m_{t,ij}, v_{t,ij})$ 을 독립적으로 유지하므로, $\mathbf{W}$ 의 원소 순서를 임의로 뒤섞더라도 정확히 동일한 스텝을 밟습니다.

<!--en:5e701ddc-->
하지만 트랜스포머 매개변수의 $80\%$ 이상은 층 활성화 $\mathbf{x} \in \mathbb{R}^n$ 을 $\mathbf{y} = \mathbf{W}\mathbf{x} \in \mathbb{R}^m$ 으로 매핑하는 선형 연산자인 2차원 은닉 투영 행렬 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 안에 들어 있습니다. 그렇다면 가중치 행렬을 *선형 연산자로 볼 때* 최대 경사 하강(steepest descent) 방향은 무엇일까요?

<!--en:fa3eee24-->
:citet:`Bernstein.Newhouse.2024` 연구진이 강조하듯, 최대 경사 하강은 업데이트 스텝의 크기를 제한할 때 선택하는 노름(norm)에 따라 정의됩니다. 스텝을 유클리드($\ell_2$) 노름으로 재면 SGD의 원시 그레이디언트 방향이 나오고, 좌표별 $\ell_\infty$ 상자 노름으로 재면 Adam의 무기억 극한인 부호 하강법이 나옵니다. 만약 그 대신 업데이트 $\Delta\mathbf{W}$ 가 층 출력에 유도할 수 있는 최대 상대 변화량 $\|\Delta\mathbf{W}\mathbf{x}\|_2 / \|\mathbf{x}\|_2$, 즉 **스펙트럼 노름(spectral norm)** $\|\Delta\mathbf{W}\|_2$ 를 제한하면, 최대 경사 하강 방향은 그레이디언트 행렬의 0이 아닌 모든 특잇값을 $1$ 로 대체한 **직교화된 그레이디언트(orthogonalized gradient)** $\mathbf{U}\mathbf{V}^\top$ 가 됩니다.

<!--en:7de100ae-->
매 스텝마다 정확한 특잇값 분해(SVD)를 계산하는 것은 GPU에서 너무 느리지만, 5스텝 홀수차 행렬 다항식(**Newton–Schulz 반복**)을 사용하면 행렬 곱셈만으로 $\mathbf{U}\mathbf{V}^\top$ 를 빠르게 근사할 수 있습니다. 이를 은닉 2차원 가중치 행렬의 네스테로프 모멘텀 버퍼에 적용하고(임베딩, 1차원 매개변수, 출력 헤드는 AdamW에 맡김) 얻은 옵티마이저가 바로 **Muon**(*Momentum Orthogonalized by Newton–Schulz*, :citet:`Jordan.Jin.Boza.ea.2024` 참조)입니다. 이 절에서는 유클리드, $\ell_\infty$, 스펙트럼 노름 공에서의 최대 경사 하강을 유도하고, 튜닝된 5차 Newton–Schulz 반복을 분석한 뒤, 하이브리드 Muon+AdamW 옵티마이저를 처음부터 구현하여 `TinyLM`에서 AdamW와 벤치마킹합니다.

<!--en:d6c2575c-->
## 노름과 최대 경사 하강

<!--en:0db74f83-->
### 노름 공에서의 최대 경사 하강

<!--en:abd395cc-->
그레이디언트 $\mathbf{g} = \nabla f(\mathbf{x})$ 에 대한 1차 테일러 전개 $f(\mathbf{x} + \mathbf{d}) \approx f(\mathbf{x}) + \langle \mathbf{g}, \mathbf{d} \rangle$ 가 주어졌을 때, 노름 $\|\cdot\|$ 아래에서 반지름 $\eta > 0$ 인 최대 경사 하강 스텝은 다음 문제를 풉니다.

<!--en:a2e52008-->
선택하는 노름 기하학에 따라 근본적으로 다른 업데이트 방향이 도출됩니다 :cite:`Bernstein.Newhouse.2024`(:numref:`fig_opt_norm_balls` 및 :numref:`tab_muon_norms`).

<!--en:ec32b180-->
1. **유클리드 공($\|\mathbf{d}\|_2 \le \eta$)**: 코시–슈바르츠 부등식에 의해 최소화점은 음의 그레이디언트와 정렬된 $\mathbf{d}^\star = -\eta\,\mathbf{g}/\|\mathbf{g}\|_2$ 가 되며 선형화 목적함수를 $\eta\|\mathbf{g}\|_2$ 만큼 줄입니다(SGD의 방향).

<!--en:f5ff7920-->
2. **좌표 상자($\|\mathbf{d}\|_\infty = \max_i |d_i| \le \eta$)**: $|d_i| \le \eta$ 제약 아래에서 $\sum_i g_i d_i$ 를 최소화하면 모든 좌표가 경계 끝까지 밀려나 $\mathbf{d}^\star = -\eta\,\operatorname{sign}(\mathbf{g})$ 가 되며, 선형화 목적함수를 쌍대 $\ell_1$ 노름 $\eta\|\mathbf{g}\|_1$ 만큼 줄입니다. 이는 부호 하강법, 즉 기억이 없는($\beta_1 = \beta_2 = 0$) Adam의 극한입니다(:numref:`sec_adam`).

<!--en:857bbe50-->
### 행렬과 스펙트럼 노름

<!--en:979843e1-->
$\mathbf{x} \mapsto \mathbf{W}\mathbf{x}$ 를 매핑하는 은닉 가중치 행렬 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 에서 섭동 $\Delta\mathbf{W}$ 는 출력을 $\|\Delta\mathbf{W}\mathbf{x}\|_2 \le \|\Delta\mathbf{W}\|_2 \|\mathbf{x}\|_2$ 만큼 이동시키며, 여기서 $\|\Delta\mathbf{W}\|_2 = \sigma_1(\Delta\mathbf{W})$ 는 **스펙트럼 노름(spectral norm)**(연산자 노름, :numref:`subsec_lin-alg-eigenvalues` 참조)입니다. 그레이디언트 행렬 $\mathbf{G} \in \mathbb{R}^{m \times n}$ 의 축소 특잇값 분해(:numref:`sec_mdl-svd-low-rank`)를 다음과 같이 둡시다.

<!--en:f0bd4b85-->
여기서 $\mathbf{U} \in \mathbb{R}^{m \times r}$ 와 $\mathbf{V} \in \mathbb{R}^{n \times r}$ 는 정규직교 열을 가지며 $\sigma_1 \ge \cdots \ge \sigma_r > 0$ 입니다. 프로베니우스 노름 $\|\mathbf{G}\|_F = \sqrt{\sum_i \sigma_i^2}$(평탄화한 행렬의 유클리드 노름)은 특잇값들이 비슷한 크기일 때 스펙트럼 노름 $\sigma_1$ 보다 최대 $\sqrt{\min(m, n)}$ 배까지 클 수 있음에 유의하십시오.

<!--en:976b8dc3-->
스펙트럼 노름 제약 $\|\Delta\mathbf{W}\|_2 \le \eta$ 아래에서 :eqref:`eq_muon-ball` 의 문제를 풀면 **직교화된 그레이디언트**를 얻습니다.

<!--en:67bdc3a1-->
이는 $\mathbf{G}$ 의 0이 아닌 모든 특잇값을 $1$ 로 만듭니다. 증명은 즉각적입니다. $\|\mathbf{A}\|_2 \le 1$ 인 임의의 $\mathbf{A}$ 에 대해 대각합의 순환 불변성을 적용하면

<!--en:a8bc9ce4-->
이 성립합니다. 이는 $\|(\mathbf{U}^\top \mathbf{A} \mathbf{V})\|_2 \le \|\mathbf{A}\|_2 \le 1$ 로부터 $|(\mathbf{U}^\top \mathbf{A} \mathbf{V})_{ii}| \le 1$ 이 따르기 때문입니다(:exref:`ex_muon-diagonal-entry` 참조). $\mathbf{A} = -\mathbf{U}\mathbf{V}^\top$ 로 두면 $\mathbf{U}^\top\mathbf{A}\mathbf{V} = -\mathbf{I}_r$ 가 되어 최솟값 $-\eta\sum_i \sigma_i = -\eta\|\mathbf{G}\|_*$(쌍대 **핵 노름(nuclear norm)**)를 달성합니다.

<!--en:85910aca-->
![세 가지 노름 공 아래에서의 최대 경사 하강 방향: 유클리드 $\ell_2$(그레이디언트 방향), 좌표 $\ell_\infty$ 상자(부호 하강법), 스펙트럼 노름 $\|\cdot\|_2$(모든 활성 특잇값이 $1$ 인 직교화된 그레이디언트 $\mathbf{U}\mathbf{V}^{\top}$).](../img/mdl-opt-norm-balls.svg)

<!--en:25b7a7e1-->
Adam은 *개별 행렬 원소* 전반의 업데이트 크기를 균등화하는 반면($\operatorname{sign}\!\begin{bmatrix}3 & 1\\ 1 & 1\end{bmatrix} = \begin{bmatrix}1 & 1\\ 1 & 1\end{bmatrix}$ 이 특잇값 $2$ 와 $0$ 을 갖듯 여전히 랭크-$1$ 방향으로 붕괴할 수 있음), 스펙트럼 노름 최대 경사 하강 $-\eta\mathbf{U}\mathbf{V}^\top$ 는 그레이디언트의 모든 활성 특이 방향 $(\mathbf{u}_i, \mathbf{v}_i)$ 을 따라 동일한 스텝 크기 $\eta$ 로 이동합니다. :numref:`fig_opt_muon_spectrum` 에서는 이 연산이 스펙트럼을 어떻게 바꾸는지 보여줍니다. 소수의 방향이 지배하던 그레이디언트가 모든 활성 방향에 동등한 가중치를 부여하는 업데이트로 변환됩니다.

<!--en:289952b7-->
![그레이디언트 행렬 $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 의 최대 특잇값 대비 상대 특잇값 $\sigma_i/\sigma_1$(왼쪽)과 직교화된 행렬 $\mathbf{U}\mathbf{V}^\top$ 의 특잇값(오른쪽). 직교화는 특이벡터들을 유지한 채 0이 아닌 모든 특잇값을 $1$ 로 만들어 각 방향을 따라 $\eta$ 만큼 이동하게 합니다.](../img/mdl-opt-muon-spectrum.svg)

<!--en:16789a4c-->
:세 가지 노름 기하학 아래에서의 최대 경사 하강

<!--en:6558932e-->
| 업데이트에 대한 노름 공 | 최대 하강 방향 | 선형화 감소량(쌍대 노름) | 적합한 매개변수 그룹 |

<!--en:db71bc3b-->
| 유클리드 ($\|\mathbf{d}\|_2 \leq \eta$) | $-\eta\, \mathbf{g} / \|\mathbf{g}\|_2$ | $\eta\, \|\mathbf{g}\|_2$ | 비구조화 벡터 (SGD) |

<!--en:82087f1e-->
| 좌표 상자 ($\|\mathbf{d}\|_\infty \leq \eta$) | $-\eta\, \mathrm{sign}(\mathbf{g})$ | $\eta\, \|\mathbf{g}\|_1$ | 이질적 좌표 / 임베딩 (AdamW) |

<!--en:312654d2-->
| 스펙트럼 ($\|\Delta \mathbf{W}\|_2 \leq \eta$) | $-\eta\, \mathbf{U}\mathbf{V}^\top$ | $\eta \|\mathbf{G}\|_* = \eta \sum_i \sigma_i$ | 밀집 2차원 은닉 가중치 행렬 (Muon) |

<!--en:8733ed8a-->
### 행렬 선조건자(Shampoo)와의 연결 및 매개변수 분할

<!--en:1a572e43-->
직교화된 그레이디언트 $\mathbf{U}\mathbf{V}^\top$ 는 크로네커 분해 행렬 선조건화의 무기억 극한으로도 유도됩니다. **Shampoo** :cite:`Gupta.Koren.Singer.2018` 는 좌·우 그람(Gram) 행렬 $\mathbf{L}_t = \sum_{s \le t} \mathbf{G}_s \mathbf{G}_s^\top$ 와 $\mathbf{R}_t = \sum_{s \le t} \mathbf{G}_s^\top \mathbf{G}_s$ 를 누적하고 $\mathbf{L}_t^{-1/4}\mathbf{G}_t\mathbf{R}_t^{-1/4}$ 로 그레이디언트를 선조건화합니다. 과거 이력 누적 없이 단일 그레이디언트 $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 에서 이를 계산하면 특잇값들이 항등적으로 상쇄됩니다.

<!--en:e600834e-->
$\mathbf{L}_t$ 와 $\mathbf{R}_t$ 를 저장하고 역행렬을 구하는 대신 표준 1차 모멘트 모멘텀 버퍼에 직교화를 적용함으로써, Muon은 행렬당 단 하나의 모멘텀 버퍼만으로 전체 행렬 선조건화 효과를 포착합니다(:numref:`subsec_mdl-preconditioning-ladder`).

<!--en:7e131a93-->
스펙트럼 노름 기하학은 활성화 공간 사이의 밀집 선형 사상에 고유하게 적용되므로, Muon은 **오직 은닉 2차원 가중치 행렬**(어텐션 `qkv`/`proj` 및 MLP 가중치)에만 적용합니다. 원-핫 행 조회를 수행하는 임베딩 테이블, 1차원 편향과 LayerNorm 스케일, 그리고 최종 어휘 출력 헤드는 AdamW로 최적화합니다 :cite:`Jordan.Jin.Boza.ea.2024`.

<!--en:adae62e2-->
## Newton–Schulz를 이용한 직교화

<!--en:4fd247fa-->
명시적 SVD로 $\mathbf{U}\mathbf{V}^\top$ 를 계산하는 것은 학습 도중에 수행하기에는 지나치게 느립니다. 그 대신 임의의 **홀수차 행렬 다항식**(odd matrix polynomial)은 $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 의 특이벡터들을 보존하면서 특잇값들에만 독립적으로 작용한다는 점에 주목합시다.

<!--en:2c498b6f-->
이는 $\mathbf{X}\mathbf{X}^\top = \mathbf{U}\boldsymbol{\Sigma}^2\mathbf{U}^\top$ 이기 때문입니다. 먼저 $\mathbf{X} \leftarrow \mathbf{X} / \|\mathbf{X}\|_F$ 로 정규화하면 모든 특잇값이 $[0, 1]$ 구간에 놓입니다. 따라서 $(0, 1]$ 을 $1$ 근처로 보내는 홀수차 스칼라 다항식 $p(x)$ 를 반복 합성(**Newton–Schulz 반복**, :numref:`subsec_mdl-orthogonalized-updates`)하면 빠른 행렬 곱셈만으로 $\mathbf{X}$ 를 직교화할 수 있습니다.

<!--en:2a0774f7-->
고전적인 3차 다항식 $p(x) = \frac{3}{2}x - \frac{1}{2}x^3$(기울기 $p'(0) = 1.5$ 가 작아 $5$ 스텝 동안 작은 특잇값을 너무 느리게 끌어올림) 대신, :citet:`Jordan.Jin.Boza.ea.2024` 연구진은 가파른 초기 기울기 $p'(0) = 3.4445$ 를 갖는 튜닝된 5차 다항식을 사용합니다.

<!--en:328dcff1-->
:numref:`fig_opt_ns_maps` 에서 보듯 :eqref:`eq_muon-quintic` 의 다항식을 다섯 번 합성하면 $[0.01, 1]$ 구간의 모든 특잇값이 좁은 대역 $[0.68, 1.13]$ 안으로 들어오며($0.0015$ 이상의 모든 특잇값도 최소 $0.68$ 이상으로 올라감), $1$ 로의 엄밀한 점근 수렴을 양보하는 대신 작은 특이 방향들을 $5$ 스텝 만에 신속히 끌어올립니다.

<!--en:1afde417-->
![특잇값에 작용하는 Newton–Schulz 다항식. 왼쪽: 고전적 3차 다항식 대 :eqref:`eq_muon-quintic` 의 튜닝된 5차 다항식 1회 적용 비교. 오른쪽: $[10^{-3}, 1]$ 구간에서 다섯 번 합성한 반복 결과(다중 다항식을 쓰는 Polar Express 변형 :cite:`Amsel.Persson.Musco.ea.2026` 병기).](../img/mdl-opt-ns-maps.svg)

<!--en:252a0f4f-->
$m \times n$ 행렬($m \le n$)과 토큰 배치 크기 $B$ 에 대해 Newton–Schulz 5회 반복은 순전파·역전파 패스의 $6mnB$ FLOPs 대비 $5(4m^2n + 2m^3)$ FLOPs가 들며, 이는 $\sim 5m/B$ 의 오버헤드에 불과합니다(상용 배치 크기 $B \sim 5 \times 10^5$ 에서는 $<1\%$, $B = 4{,}096$ 인 `TinyLM`에서는 $\sim 12\%$). $96 \times 64$ 가우시안 행렬에 `newton_schulz`를 적용해 보면 $k = 3$ 이후 $[0.68, 1.20]$, $k = 5$ 이후 $[0.68, 1.13]$ 으로 특잇값 스펙트럼이 빠르게 압축되는 모습을 확인할 수 있습니다.

<!--en:10a6c2b9-->
실제 신경망 그레이디언트에서는 두 가지 세부 특성이 Muon에 유리하게 작용합니다. 첫째, Muon은 잡음 섞인 단일 배치 그레이디언트가 아니라 네스테로프 모멘텀 버퍼 $\mathbf{G}_t + \beta\mathbf{M}_t$($\beta = 0.95$ 에서 $\sim 1/(1-\beta) = 20$ 스텝 평균)를 직교화합니다. 둘째, 프로베니우스 노름의 $0.15\%$ 미만인 작은 특잇값($3.4445^5 \approx 485$ 배 증폭으로도 $0.68$ 에 미치지 못하는 영역)은 $1$ 까지 끝까지 밀어 올려지는 대신 선형 증폭에 그치므로 꼬리 스펙트럼의 순수 잡음 방향이 자연스럽게 감쇠됩니다.

<!--en:c8b784e4-->
## 처음부터 구현하는 Muon

<!--en:64a6cdef-->
### 업데이트 공식과 RMS 정렬

<!--en:59724c9e-->
그레이디언트가 $\mathbf{G}_t$ 인 $m \times n$ 은닉 가중치 행렬 $\mathbf{W}$ 에 대해, Muon은 모멘텀 버퍼 $\mathbf{M}_t$($\beta = 0.95$)를 업데이트하고 네스테로프 선행 그레이디언트 $\mathbf{G}_t + \beta\mathbf{M}_t$ 에 5회 Newton–Schulz 반복 $\mathrm{NS}_5$ 를 적용하며, 여기에 분리된 가중치 감쇠를 결합합니다 :cite:`Liu.Su.Yao.ea.2025`.

<!--en:f833cb5b-->
왜 $0.2\sqrt{\max(m, n)}$ 을 곱할까요? 직교 $m \times n$ 행렬 $\mathbf{U}\mathbf{V}^\top$ 는 $\min(m, n)$ 개의 단위 특잇값, 프로베니우스 노름 $\sqrt{\min(m, n)}$, 원소별 RMS $\sqrt{\min(m, n)/(mn)} = 1/\sqrt{\max(m, n)}$ 을 가집니다. 따라서 $0.2\sqrt{\max(m, n)}$ 을 곱하면 행렬 차원과 무관하게 업데이트의 원소별 RMS가 $0.2\,\eta$ 가 되어 :numref:`sec_adam` 에서 측정한 AdamW의 경험적 원소별 RMS 스텝 $\sim 0.2\,\eta$ 와 일치하며, 덕분에 두 옵티마이저가 동일한 학습률 $\eta$ 와 가중치 감쇠 $\lambda$ 를 공유할 수 있습니다 :cite:`Liu.Su.Yao.ea.2025`.

<!--en:ce156b91-->
모든 단계를 직접 확인하기 위해 Muon을 손수 작성했지만, 프레임워크 역시 내장 구현을 제공합니다. 프레임워크 설정은 :eqref:`eq_muon-update` 의 인자 $0.2\sqrt{\max(m, n)}$ 과 어떻게 대응할까요? 이를 확인하기 위해 $96 \times 64$ 가우시안 그레이디언트 위에서 영(0) 가중치로부터 직접 작성한 구현과 라이브러리 구현으로 각각 한 스텝을 밟아 두 업데이트를 비교해 봅니다.

<!--en:4e9314eb-->
두 업데이트는 약 1% 이내로 일치하며 둘 다 약 $0.18\,\eta$ 의 원소별 RMS를 가집니다. 5회의 Newton–Schulz 반복 후 특잇값들이 정확히 $1$ 이 아니라 $0.68$ 과 $1.13$ 사이에 분포하기 때문에 명목 값 $0.2\,\eta$ 보다 약간 낮게 나옵니다. 아래 실험에서는 직접 작성한 구현을 그대로 사용합니다.

<!--en:2aed377b-->
`torch.optim.Muon`은 2차원 매개변수만 받으므로 편향, 정규화 매개변수, 임베딩에는 여전히 두 번째 옵티마이저가 필요합니다. `adjust_lr_fn='match_rms_adamw'` 설정이 인자 $0.2\sqrt{\max(m, n)}$ 에 해당하며, 기본값 `'original'`은 그 대신 $\sqrt{\max(1, m/n)}$ 을 곱하고 기본 가중치 감쇠는 $0.1$ 입니다. 라이브러리는 Newton–Schulz를 bfloat16으로 실행하며, 두 업데이트 사이의 약 1% 차이는 여기서 비롯됩니다.

<!--en:b096c4d0-->
`optax.contrib.muon`은 해당 인자의 상수를 `consistent_rms`로 받습니다. 값 $0.2$ 를 주면 $0.2\sqrt{\max(m, n)}$ 이 되며, 이를 지정하지 않으면 업데이트에 $\sqrt{\max(1, \text{fan-out}/\text{fan-in})}$ 이 곱해집니다. 이 구현은 2차원 매개변수에는 Muon을, 나머지 모든 매개변수에는 Adam을 자동 적용하므로 모델 전체를 한 번에 넘길 수 있습니다.

<!--en:4daae54f-->
### 매개변수 그룹과 하이브리드 옵티마이저

<!--en:97795973-->
`TinyLM`에서 $8$ 개의 내부 블록 행렬($2$ 개 블록의 `qkv`, `proj`, `mlp1`, `mlp2`)을 Muon으로 보내고 나머지 $22$ 개 텐서(임베딩, LayerNorm 벡터, 편향, 출력 헤드)를 AdamW로 보내면 전체 $470{,}784$ 개 매개변수 중 $393{,}216$ 개($84\%$)가 Muon에 배정됩니다. Muon은 AdamW의 두 모멘트 대신 매개변수당 하나의 모멘텀 버퍼만 저장하므로, 이 하이브리드 옵티마이저는 전체 옵티마이저 상태 메모리를 $42\%$ 절감합니다.

<!--en:058ac43a-->
이제 은닉 2차원 행렬에 분리된 가중치 감쇠를 적용하는 `Muon`과 나머지 매개변수에 가중치 감쇠 없이 적용하는 `AdamW`를 `muon_adamw`를 통해 단일 하이브리드 옵티마이저로 결합합니다.

<!--en:c87b66e2-->
### AdamW와의 비교

<!--en:192729aa-->
공유 초기 가중치에서 은닉 행렬에 $\lambda = 0.1$ 을 적용하고 $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}, 10^{-1}\}$ 에 걸쳐 $2{,}000$ 스텝 동안 $250$ 스텝마다 검증 손실을 평가하며 Muon+AdamW 하이브리드와 표준 AdamW를 벤치마킹합니다. 먼저 `run_lm`을 통해 `adamw` 베이스라인 스윕을 실행합니다.

<!--en:fda4616d-->
다음으로 정확히 동일한 학습률 격자 `lrs`와 초기 `seed`에서 `muon_adamw` 하이브리드를 스윕합니다.

<!--en:bd9a3371-->
각 옵티마이저를 최적 검증 학습률(`best_adamw` 및 `best_muon`)에서 비교하여 평활화된 학습·검증 곡선을 그리고, 검증 손실이 $1.6$ nats 아래로 떨어지는 스텝과 유효 학습률 구간을 표로 정리합니다.

<!--en:08ca519c-->
`TinyLM`에서 Muon+AdamW는 스텝 $500$ 에서 $>0.1$-nat 검증 손실 우위를 확보하고, AdamW보다 최소 한 체크포인트($250$ 스텝) 먼저 $1.6$-nat 임곗값을 통과하며, 유효 학습률 구간을 $\eta = 3 \times 10^{-2}$ 까지 확장합니다(이 학습률에서 AdamW는 원소별 정규화 아래 초기 랭크-$1$ 그레이디언트의 스펙트럼 노름이 직교화된 업데이트보다 $\sqrt{\min(m, n)}$ 배 커져 $2$ nats를 훌쩍 넘긴 채 정체됩니다).

<!--en:425d6803-->
더 큰 규모에서는 이 우위가 줄어들며 문서화된 비교도 아직 제한적입니다. 전체 학습률 감쇠를 끝까지 수행한 조건에서 :citet:`Wen.Hall.Ma.ea.2025` 연구진은 정밀하게 튜닝된 AdamW 대비 스텝 절감 배율이 모델이 커짐에 따라 $0.1\text{B}$ 매개변수의 약 $1.4\times$ 에서 $1.2\text{B}$ 의 약 $1.1\times$ 로 줄어듦을 측정했습니다. 반면 :citet:`Liu.Su.Yao.ea.2025` 연구진은 자체 스케일링 실험에서 AdamW 대비 약 두 배의 연산 효율을 보고했습니다. 1조 매개변수 모델인 Kimi K2는 Muon과 어텐션 로짓 클리핑으로 학습되었으나 :cite:`Kimi.Team.2025`, 같은 규모에서 직접 비교할 AdamW 실행은 존재하지 않습니다. 다만 거의 절반에 달하는 옵티마이저 상태 메모리 절감 효과만큼은 모델 규모와 무관하게 그대로 유지됩니다.

<!--en:30ac03ff-->
## 요약

<!--en:79bec545-->
최대 경사 하강은 업데이트를 제한하는 노름 공에 상대적으로 정의됩니다. 유클리드 $\ell_2$ 공은 SGD를, 좌표 $\ell_\infty$ 상자는 부호 하강법(Adam이 평활화함)을, 그리고 스펙트럼 노름 공 $\|\Delta\mathbf{W}\|_2 \le \eta$ 는 행렬 연산자의 모든 활성 특이 방향을 따라 동일한 크기로 이동하는 직교화된 그레이디언트 $-\eta\mathbf{U}\mathbf{V}^\top$ 를 도출합니다. **Muon**은 :eqref:`eq_muon-quintic` 의 튜닝된 5차 Newton–Schulz 다항식을 다섯 번 반복하여 각 은닉 2차원 가중치 행렬의 네스테로프 모멘텀 버퍼 위에서 $\mathbf{U}\mathbf{V}^\top$ 를 근사하고, AdamW의 원소별 RMS 스텝 크기와 일치하도록 업데이트에 $0.2\sqrt{\max(m, n)}$ 을 곱하며, 임베딩·1차원 벡터·출력 헤드는 AdamW에 맡긴 채 은닉 행렬에 분리된 가중치 감쇠를 적용합니다. `TinyLM`에서 이 Muon+AdamW 하이브리드는 초기 수렴을 가속하고 AdamW보다 $3\times$ 높은 학습률에서도 안정성을 유지하며 옵티마이저 상태 메모리를 $42\%$ 줄여 줍니다.

<!--en:2294243a-->
## 연습 문제

<!--en:9a685631-->
1. **대각 성분 상한과 스펙트럼 스텝의 유일성**. $\mathbf{U} \in \mathbb{R}^{m \times r}$ 와 $\mathbf{V} \in \mathbb{R}^{n \times r}$ 가 정규직교 열을 갖는다고 합시다. $\|\mathbf{U}^\top\mathbf{A}\mathbf{V}\|_2 \le \|\mathbf{A}\|_2$ 및 $|(\mathbf{U}^\top\mathbf{A}\mathbf{V})_{ii}| \le \|\mathbf{A}\|_2$ 임을 보이고, :eqref:`eq_muon-spectral-step` 의 최소화점 $\Delta\mathbf{W}^\star = -\eta\mathbf{U}\mathbf{V}^\top$ 가 언제 유일한지 규명하십시오.
   :exlabel:`ex_muon-diagonal-entry`

<!--en:c75f5092-->
1. [code] **경험적 업데이트 RMS와 특잇값 스펙트럼**. `TinyLM`에서 `Muon`을 계측하여 $2{,}000$ 스텝 동안 $\Delta\mathbf{W} / \eta$ 의 원소별 RMS를 추적하고, 스텝 $0$ 과 스텝 $500$ 에서 단일 미니배치 그레이디언트 $\mathbf{G}_t$ 대 모멘텀 버퍼 $\mathbf{M}_t$ 의 특잇값 스펙트럼을 비교하십시오.
   :exlabel:`ex_muon-step-size`

<!--en:6560717a-->
1. [code] **Newton–Schulz 반복 횟수와 다항식 차수**. `TinyLM`에서 :eqref:`eq_muon-quintic` 의 튜닝된 5차 다항식 `num_iters` $\in \{1, 3, 5, 10\}$ 을 고전적 3차 다항식 $p(x) = 1.5x - 0.5x^3$ 의 $5$ 회 반복과 비교하여 검증 손실과 스텝당 실제 소요 시간을 보고하십시오.
   :exlabel:`ex_muon-iterations`

<!--en:b648b5d9-->
1. [code] **임베딩이 AdamW에 남는 이유**.
   :exlabel:`ex_muon-embeddings`
    1. $m \times n$ 그레이디언트 행렬 $\mathbf{M}$ 이 0이 아닌 선형 독립 행을 $r \le n$ 개만 가질 때(미니배치 내 서로 다른 $r$ 개의 토큰에 대응), 해당 토큰이 한 번 등장했든 $500$ 번 등장했든 상관없이 $\mathbf{U}\mathbf{V}^\top$ 의 모든 활성 행이 단위 $\ell_2$ 노름을 가짐을 보이십시오.
    1. `TinyLM`에서 `token_emb`를 Muon 매개변수 그룹으로 옮겨 `token_emb`를 AdamW 그룹에 유지할 때보다 검증 혼란도가 저하됨을 실험적으로 확인하십시오.

<!--en:cd9d3531-->
[토론](https://d2l.discourse.group/t/36764)

<!--en:c6c95b7f-->
행렬 선조건화와 Muon<br>**노름 공에서의 최대 경사 하강 · 스펙트럼 노름과 UVᵀ · 5차 Newton–Schulz 반복 · RMS 정렬 · Muon+AdamW 하이브리드**

<!--en:d7fc58d1-->
::: {.slide title="가중치 행렬은 평탄한 벡터가 아니라 선형 연산자입니다"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:b53781d0-->
- **원소별 기법의 순열 맹점**: SGD, 모멘텀, AdamW는 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 을 $mn$ 개의 독립 좌표로 취급하므로 $\mathbf{W}$ 의 원소를 뒤섞어도 AdamW의 스텝은 그대로입니다.

<!--en:f52b4369-->
- **연산자 기하학**(`TinyLM`의 $83.5\%$): 내부 2차원 가중치 행렬은 층 활성화 $\mathbf{x} \in \mathbb{R}^n \mapsto \mathbf{y} = \mathbf{W}\mathbf{x} \in \mathbb{R}^m$ 을 매핑합니다.

<!--en:29776c00-->
- **핵심 질문**: 활성화 변화량 $\Delta\mathbf{y} = \Delta\mathbf{W}\,\mathbf{x}$ 를 유계로 제한할 때 최대 경사 하강 방향은 무엇일까요?

<!--en:861bf260-->
::: {.slide title="노름 공에 따라 달라지는 최대 경사 하강"}

<!--en:847a5857-->
[최대 경사 하강의 기하학]{.kicker}

<!--en:06b9879f-->
1차 테일러 전개 $f(\mathbf{x} + \mathbf{d}) \approx f(\mathbf{x}) + \langle\mathbf{g}, \mathbf{d}\rangle$ 가 주어졌을 때, 노름 $\|\cdot\|$ 아래 반지름 $\eta > 0$ 인 최대 경사 하강 스텝은 다음을 풉니다(Bernstein & Newhouse, 2024).

<!--en:d499e476-->
- **1. 유클리드 공**($\|\mathbf{d}\|_2 \le \eta$): 음의 그레이디언트 방향 $\mathbf{d}^\star = -\eta\,\frac{\mathbf{g}}{\|\mathbf{g}\|_2}$ 에서 최소화됩니다(**SGD**의 방향).

<!--en:0f68f2a3-->
- **2. 좌표 상자**($\|\mathbf{d}\|_\infty = \max_i |d_i| \le \eta$): 모든 좌표를 꼭짓점 $\mathbf{d}^\star = -\eta\,\operatorname{sign}(\mathbf{g})$ 로 밉니다(**부호 하강법**, **Adam**이 이를 평활화함).

<!--en:8fd1ec29-->
::: {.slide title="스펙트럼 연산자 노름으로 행렬 스텝 측정하기"}

<!--en:1197854b-->
[행렬 연산자 기하학]{.kicker}

<!--en:c145343f-->
- **활성화 이동을 유계 짓는 스펙트럼 노름**:
  $$\|\Delta\mathbf{W}\,\mathbf{x}\|_2 \le \|\Delta\mathbf{W}\|_2\,\|\mathbf{x}\|_2, \quad \|\Delta\mathbf{W}\|_2 = \sigma_1(\Delta\mathbf{W})$$

<!--en:e77f880f-->
- **SVD 대 프로베니우스 노름**: $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ 에서 $\|\mathbf{G}\|_2 = \sigma_1$ 은 최대 방향 신축률을 재는 반면, $\|\mathbf{G}\|_F = \sqrt{\sum_i \sigma_i^2}$ 은 직교 $r=128$ 업데이트를 $\sqrt{128} \approx 11.3\times$ 과대평가합니다.

<!--en:51faf65e-->
::: {.slide title="스펙트럼 노름 아래에서 최대 경사 하강은 UVᵀ입니다"}

<!--en:f1b01b59-->
[직교화된 그레이디언트]{.kicker}

<!--en:44525c27-->
- **스펙트럼 노름 최대 경사 하강은 모든 활성 특잇값을 $1$ 로 치환합니다**:
  $$\Delta\mathbf{W}^\star = \operatorname*{argmin}_{\|\Delta\mathbf{W}\|_2 \le \eta}\; \langle\mathbf{G}, \Delta\mathbf{W}\rangle = -\eta\,\mathbf{U}\mathbf{V}^\top$$

<!--en:669a550c-->
- **대각합 쌍대성을 통한 증명**: $\|\mathbf{A}\|_2 \le 1$ 일 때 $\langle\mathbf{G}, \mathbf{A}\rangle = \sum_{i=1}^r \sigma_i (\mathbf{U}^\top\mathbf{A}\mathbf{V})_{ii} \ge -\sum_{i=1}^r \sigma_i = -\|\mathbf{G}\|_*$ 이며, 등호는 $\mathbf{A} = -\mathbf{U}\mathbf{V}^\top$ 에서 성립합니다.

<!--en:88cb1f6d-->
::: {.slide title="원소별 부호 하강법이 랭크 1로 붕괴할 수 있는 이유"}

<!--en:3135b2f3-->
[원소별 균등화 vs. 스펙트럼 균등화]{.kicker}

<!--en:3c1b954f-->
- $\mathbf{G} = \begin{bmatrix}3 & 1\\ 1 & 1\end{bmatrix}$($\sigma_1 \approx 3.41, \sigma_2 \approx 0.59$)을 살펴봅시다.
  - **유클리드**($-\mathbf{G}/\|\mathbf{G}\|_F$): 특잇값 $(0.99, 0.17)$ 로 두 번째 방향이 굶주립니다.
  - **좌표 상자**($-\operatorname{sign}(\mathbf{G}) = -\mathbf{1}\mathbf{1}^\top$): 특잇값이 $(2.00, 0.00)$ 이 되어 **랭크 1로 붕괴합니다**.
  - **스펙트럼**($-\mathbf{U}\mathbf{V}^\top = -\mathbf{I}_2$): 특잇값 **$(1.00, 1.00)$**으로 모든 직교 특성 모드를 따라 온전한 스텝을 밟습니다.

<!--en:a79a30f8-->
::: {.slide title="세 가지 노름 기하학과 Shampoo와의 연결"}

<!--en:18db82cd-->
[선조건자의 통합]{.kicker}

<!--en:22e5bdca-->
| 업데이트 노름 제약 | 최대 하강 방향 | 선형화 감소량 | 적합한 매개변수 그룹 |

<!--en:4e1b7052-->
| **유클리드 ($\|\mathbf{d}\|_2 \le \eta$)** | $-\eta\,\mathbf{g}/\|\mathbf{g}\|_2$ | $\eta\,\|\mathbf{g}\|_2$ | 비구조화 벡터 (SGD) |

<!--en:ce778d11-->
| **좌표 상자 ($\|\mathbf{d}\|_\infty \le \eta$)** | $-\eta\,\operatorname{sign}(\mathbf{g})$ | $\eta\,\|\mathbf{g}\|_1$ | 임베딩, 1차원 정규화/편향, 출력 헤드 (AdamW) |

<!--en:5f8f20a8-->
| **스펙트럼 ($\|\Delta\mathbf{W}\|_2 \le \eta$)** | $-\eta\,\mathbf{U}\mathbf{V}^\top$ | $\eta\,\|\mathbf{G}\|_* = \eta\sum_i \sigma_i$ | 밀집 2차원 은닉 투영 행렬 (Muon) |

<!--en:dab4bb0b-->
- **무기억 Shampoo로서의 Muon**: **Shampoo**(Gupta et al., 2018)는 좌·우 그람 행렬 $\mathbf{L}_t = \sum_{s \le t}\mathbf{G}_s\mathbf{G}_s^\top$ 와 $\mathbf{R}_t = \sum_{s \le t}\mathbf{G}_s^\top\mathbf{G}_s$ 를 누적하여 $\mathbf{L}_t^{-1/4}\mathbf{G}_t\mathbf{R}_t^{-1/4}$ 로 선조건화합니다. 이를 단일 행렬 $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 에 적용하면:
  $$(\mathbf{G}\mathbf{G}^\top)^{-1/4}\,\mathbf{G}\,(\mathbf{G}^\top\mathbf{G})^{-1/4} = \mathbf{U}\boldsymbol{\Sigma}^{-1/2}\mathbf{U}^\top \cdot \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \cdot \mathbf{V}\boldsymbol{\Sigma}^{-1/2}\mathbf{V}^\top = \mathbf{U}\mathbf{V}^\top$$

<!--en:0dd6c57f-->
::: {.slide title="SVD 없는 직교화: 홀수차 행렬 다항식"}

<!--en:90ef9d24-->
[Newton–Schulz 반복]{.kicker}

<!--en:d65255f4-->
- **특이벡터를 보존하는 홀수차 행렬 다항식**: $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 와 $\mathbf{A} = \mathbf{X}\mathbf{X}^\top = \mathbf{U}\boldsymbol{\Sigma}^2\mathbf{U}^\top$ 에 대해:
  $$p(\mathbf{X}) = (a\mathbf{I} + b\mathbf{A} + c\mathbf{A}^2)\mathbf{X} = \mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top$$

<!--en:3cc3ded6-->
- **2단계 GPU 레시피**:
  1. $\sigma_i \in [0, 1]$ 이 되도록 $\mathbf{X}_0 = \mathbf{G} / (\|\mathbf{G}\|_F + \epsilon)$ 으로 정규화합니다.
  2. 빠른 행렬 곱셈으로 $\mathbf{X}_{k+1} = p(\mathbf{X}_k)$ 를 $5$ 회 반복해 $p^{(5)}(\sigma_i) \approx 1$ 로 만듭니다.

<!--en:4e979f50-->
::: {.slide title="Jordan 연구진의 튜닝된 5차 Newton–Schulz 다항식"}

<!--en:e4128d7a-->
[정확한 점근 수렴 대신 5스텝 속도 택하기]{.kicker}

<!--en:0a704b16-->
- 고전적인 3차 다항식 $p(x) = 1.5x - 0.5x^3$ 은 점근적으로 $1$ 에 수렴하지만 원점 기울기가 작아($p'(0) = 1.5$, $1.5^5 \approx 7.6$) $5$ 회 반복으로는 작은 특잇값을 너무 느리게 끌어올립니다.

<!--en:1aa93dc7-->
- **Muon의 튜닝된 5차 다항식**(Jordan et al., 2024)은 초기 기울기 $p'(0) = 3.4445$($3.4445^5 \approx 485\times$ 증폭)를 극대화합니다.
  $$p(x) = 3.4445\,x - 4.7750\,x^3 + 2.0315\,x^5$$

<!--en:8b9c617b-->
- $5$ 회 반복 후 $[0.0015, 1]$ 구간의 모든 특잇값이 **$[0.68, 1.13]$** 대역 안으로 들어옵니다.

<!--en:5438a9aa-->
::: {.slide title="Newton–Schulz 구현과 FLOP 비용"}

<!--en:ea34d214-->
[빠른 GPU 직교화]{.kicker}

<!--en:bf01a058-->
- **세로로 긴 행렬 전치**($m > n$): $m > n$ 일 때는 그람 행렬 $\mathbf{A} = \mathbf{X}\mathbf{X}^\top$ 가 더 작은 차원인 $\min(m,n) \times \min(m,n)$ 을 갖도록 $\mathbf{X} \leftarrow \mathbf{M}^\top$ 로 전치합니다.

<!--en:1b2e0861-->
- **대규모 배치에서 무시할 수 있는 FLOP 오버헤드**:
  - $m \times n$ 행렬($m \le n$)과 토큰 배치 크기 $B$ 에서 $5$ 회 Newton–Schulz 스텝은 순전파+역전파의 $6mnB$ FLOPs 대비 $5(4m^2 n + 2m^3)$ FLOPs를 소비합니다.
  - 오버헤드는 $\sim \frac{5m}{B}$ 로, 상용 배치 크기($B \sim 5 \times 10^5$ 토큰)에서는 **$<1\%$**, `TinyLM`($m = 128, B = 4{,}096$)에서는 $\sim 12\%$ 입니다.

<!--en:40019407-->
::: {.slide title="Newton–Schulz 아래에서의 특잇값 스펙트럼 압축"}

<!--en:3aff906a-->
[스펙트럼 평탄화]{.kicker}

<!--en:8abffa1c-->
- 정규화 특잇값이 $[0.02, 0.22]$ 에 분포하는 $96 \times 64$ 가우시안 행렬 $\mathbf{G}$ 에 `newton_schulz`를 적용하면 빠른 스펙트럼 압축이 일어납니다.
  - **$k = 1$**: 최대 $3.44\times$ 상승.
  - **$k = 3$**: 전체 스펙트럼이 $[0.68, 1.20]$ 으로 압축.
  - **$k = 5$**: $[0.68, 1.13]$ 대역으로 평탄화.

<!--en:549e8cc9-->
- **내장된 잡음 감쇠**: $\|\mathbf{G}\|_F$ 의 $0.15\%$ 미만인 꼬리 특잇값($0.68 / 3.4445^5 \approx 0.0014$)은 $1$ 로 증폭되지 않고 작은 값으로 남습니다.

<!--en:5b4296f8-->
::: {.slide title="전체 Muon 업데이트와 원소별 RMS 정렬"}

<!--en:e14d8b60-->
[AdamW 학습률과의 정렬]{.kicker}

<!--en:e129c287-->
- **Muon 업데이트**($\beta = 0.95$, Liu et al., 2025):
  $$\mathbf{W}_{t+1} = (1-\eta\lambda)\mathbf{W}_t - 0.2\eta\sqrt{\max(m,n)}\;\mathrm{NS}_5(\mathbf{G}_t + \beta\mathbf{M}_t)$$

<!--en:408df713-->
- **$\mathrm{NS}_5$ 전에 평균을 내는 이유**: 비선형 직교화를 적용하기 전에 $20$ 스텝에 걸쳐 지속적인 특이 방향을 먼저 추출합니다.

<!--en:8b31d973-->
- **왜 $0.2\sqrt{\max(m, n)}$ 인가?** $\text{RMS}(\mathbf{U}\mathbf{V}^\top) = 1/\sqrt{\max(m,n)}$ 이므로 이 승수는 원소별 스텝 RMS를 **$0.2\,\eta$**로 맞추어 AdamW와 단일 $\eta$ 및 $\lambda$ 를 공유하게 해 줍니다.

<!--en:757b8914-->
::: {.slide title="처음부터 구현하는 Muon"}

<!--en:a4fbb6b9-->
[코드 구현]{.kicker}

<!--en:57287f91-->
`Muon`은 AdamW 옵티마이저 상태의 절반인 **매개변수당 하나의 모멘텀 버퍼**(`buf`)만 유지합니다.

<!--en:184a948b-->
::: {.slide title="매개변수 분할: Muon + AdamW 하이브리드"}

<!--en:493c4f4c-->
[하이브리드 아키텍처]{.kicker}

<!--en:8fcdee72-->
- 스펙트럼 노름 기하학은 연속 활성화 벡터 사이의 밀집 선형 변환에 특화되어 적용됩니다.
  - **Muon 배정**($8$ 개 텐서, $393{,}216$ 개 매개변수, $83.5\%$): 두 트랜스포머 블록의 모든 내부 2차원 행렬(`qkv`, `proj`, `mlp1`, `mlp2`), 분리된 가중치 감쇠 $\lambda = 0.1$ 적용.
  - **AdamW 배정**($22$ 개 텐서, $77{,}568$ 개 매개변수, $16.5\%$): 토큰/위치 임베딩 조회 테이블, 1차원 편향 및 LayerNorm 스케일, 어휘 출력 `head`($\lambda = 0$).

<!--en:2183e6e8-->
- **옵티마이저 상태 메모리 42% 절감**: 매개변수의 $83.5\%$ 에 버퍼 1개, $16.5\%$ 에 버퍼 2개를 저장하므로 $2.0$ 개 대신 매개변수당 $0.835(1) + 0.165(2) = 1.165$ 개 버퍼만 사용합니다(AdamW 상태 메모리의 $58\%$).

<!--en:b3f612d1-->
::: {.slide title="TinyLM에서의 Muon + AdamW 대 AdamW 벤치마크"}

<!--en:6a8b4076-->
[학습 및 검증 궤적]{.kicker}

<!--en:6b52c6b0-->
- 동일한 초기 가중치에서 은닉 행렬에 $\lambda = 0.1$ 을 두고 $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}, 3{\times}10^{-2}, 10^{-1}\}$ 에 걸쳐 `AdamW`와 `Muon + AdamW` 하이브리드를 $2{,}000$ 스텝 스윕하면:
  - **빠른 초기 전진**: 스텝 $500$ 에서 Muon+AdamW가 검증 손실을 **$>0.10$ nats** 앞섭니다($1.88$ nats 대비 약 $1.7$–$1.75$).
  - **더 이른 임곗값 돌파**: 검증 손실 $1.60$ nats를 AdamW보다 최소 **$250$ 스텝 먼저** 돌파합니다.

<!--en:dc723930-->
::: {.slide title="고학습률 안정성: 3× 더 높은 LR에서도 학습되는 Muon+AdamW"}

<!--en:ad21732d-->
[유효 학습률 구간]{.kicker}

<!--en:9d986920-->
- **AdamW 학습률 스윕**:
  - 유효 구간 상단($\eta = 0.01$)보다 $3\times$ 높은 $\eta = 0.03$ 에서 AdamW는 초기 랭크-1 부호 업데이트의 스펙트럼 노름이 동일 원소 RMS 직교 업데이트보다 $\sqrt{\min(m,n)} \approx 11\times$ 커져 $2.4$ nats 위에서 정체됩니다.

<!--en:921a2dde-->
- **Muon + AdamW 하이브리드 스윕**:
  - 모든 은닉 행렬 업데이트의 스펙트럼 노름을 유계로 묶어 $\eta = 0.03$ 에서도 안정적으로 학습되며(검증 손실 약 $1.67$), 유효 LR 구간 상단을 $3\times$ 확장합니다.

<!--en:8b35c6c5-->
::: {.slide title="장기 사전학습으로의 Muon 확장과 QK-Clip"}

<!--en:e52359b6-->
[장기 사전학습 시 유의점]{.kicker}

<!--en:5cd76a59-->
- **모델 규모가 커지면 스텝 절감 폭 감소: 0.1B에서 ≈1.4×, 1.2B에서 ≈1.1×(Wen et al., 2025).** Kimi K2(1T, 2025)는 Muon으로 학습되었으나 비교할 동급 AdamW 실행은 없습니다. 장기 실행에는 두 가지 안전장치가 필수적입니다.

<!--en:43e4deb9-->
- **1. 분리된 가중치 감쇠($\lambda > 0$) 필수**: $\mathrm{NS}_5$ 가 매 스텝 특잇값을 $\sim 1$ 로 정규화하므로 $(1-\eta\lambda)$ 축소가 없으면 가중치 노름 $\|\mathbf{W}\|_F$ 가 무한정 커집니다.

<!--en:8e631e30-->
- **2. 쌍선형 QK-Clip**: 어텐션 로짓 $\mathbf{q}^\top\mathbf{k} = \mathbf{x}^\top\mathbf{W}_Q^\top\mathbf{W}_K\mathbf{x}$ 는 두 행렬의 곱이므로 최대 로짓이 $100$ 을 넘을 때 $\mathbf{W}_Q, \mathbf{W}_K$ 를 재스케일링해 소프트맥스 포화를 막습니다.

<!--en:3ef29bd6-->
::: {.slide title="개념 점검: 스펙트럼 노름, 5차 다항식 및 RMS 스케일"}

<!--en:929b7671-->
[개념 점검]{.kicker}

<!--en:8e74b271-->
각 Muon 설계 질문에 대한 정확한 수치 답안을 구해 보십시오.

<!--en:3b5d9f15-->
1. **원소별 RMS 정렬**: `TinyLM`의 첫 번째 MLP 행렬 $\mathbf{W} \in \mathbb{R}^{512 \times 128}$ 에 대해 정확한 직교 행렬 $\mathbf{U}\mathbf{V}^\top \in \mathbb{R}^{512 \times 128}$ 의 프로베니우스 노름과 원소별 RMS는 얼마이며, 승수 $0.2\sqrt{\max(512, 128)}$ 을 곱하면 원소별 RMS가 얼마가 됩니까?

<!--en:aab193ca-->
2. **임베딩을 AdamW에 남겨 두는 이유**: 한 미니배치에 토큰 $A$ 가 $500$ 번, 토큰 $B$ 가 한 번 등장하여 임베딩 그레이디언트 행렬 $\mathbf{G}$ 가 $\|\mathbf{g}_A\|_2 = 500\,\|\mathbf{g}_B\|_2$ 인 0이 아닌 두 직교 행 $\mathbf{g}_A \perp \mathbf{g}_B$ 를 갖는다고 합시다. 정확한 직교화 $\mathbf{U}\mathbf{V}^\top$ 는 이 두 행을 어떻게 만들며, AdamW는 그 대신 어떻게 처리합니까?

<!--en:80584480-->
3. **3스텝 대 5스텝 Newton–Schulz 도달 범위**: 초기 5차 다항식 기울기가 $p'(0) = 3.4445$ 일 때, 정규화된 특잇값 $\sigma / \|\mathbf{G}\|_F$ 가 $3$ 회 반복 대 $5$ 회 반복 만에 $0.68$ 에 도달하려면 최소 얼마 이상이어야 합니까?

<!--en:de3e4419-->
::: {.slide title="개념 점검: 스펙트럼 노름, 5차 다항식 및 RMS 스케일 (정답)"}

<!--en:929b7671-2-->
[개념 점검]{.kicker}

<!--en:557b98b6-->
**정답:**

<!--en:d475a1b7-->
1. $\mathbf{U}\mathbf{V}^\top$ 는 $\min(512, 128) = 128$ 개의 단위 특잇값을 가지므로 $512 \times 128 = 65{,}536$ 개 원소에서 $\|\mathbf{U}\mathbf{V}^\top\|_F = \sqrt{128}$ 이고 원소 RMS는 $\sqrt{\frac{128}{512 \times 128}} = \frac{1}{\sqrt{512}} \approx 0.0442$ 입니다. 여기에 $0.2\sqrt{512} \approx 4.525$ 를 곱하면 원소별 RMS가 정확히 **$0.2$**가 됩니다.

<!--en:c5cbd933-->
2. $\mathbf{U}\mathbf{V}^\top$ 의 두 활성 행은 빈도와 무관하게 둘 다 단위 $\ell_2$ 노름을 갖게 되는 반면(어휘 전반의 희귀·빈번 토큰 방향을 결합시킴), AdamW는 각 행 원소를 자기 자신의 과거 EMA $\sqrt{\hat{v}_{t,ij}}$ 로 독립 정규화합니다.

<!--en:b66c8e38-->
3. 세 번의 반복은 작은 값을 최대 $3.4445^3 \approx 40.9$ 배 증폭하므로 $\sigma/\|\mathbf{G}\|_F \ge 0.68/40.9 \approx$ **$1.66\%$**가 필요하며, 다섯 번의 반복은 $3.4445^5 \approx 485$ 배 증폭하여 **$0.14\%$**까지 끌어올립니다.

<!--en:cdd0014a-->
::: {.slide title="요약: 노름 공, Newton–Schulz 반복 및 Muon"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:6e132752-->
| 개념 / 구성 요소 | 수학적 공식 | 연산 / 메모리 특성 | 딥러닝에서의 역할 |

<!--en:cfebe371-->
| **스펙트럼 최대 경사 하강** | $\operatorname*{argmin}_{\|\Delta\mathbf{W}\|_2 \le \eta}\langle\mathbf{G}, \Delta\mathbf{W}\rangle = -\eta\,\mathbf{U}\mathbf{V}^\top$ | $\mathbf{G}$ 의 모든 활성 특잇값을 $1$ 로 설정; 감소량 $\eta\|\mathbf{G}\|_*$ | 최악 활성화 변화량 $\|\Delta\mathbf{W}\mathbf{x}\|_2 / \|\mathbf{x}\|_2 \le \eta$ 유계 보장 |

<!--en:d6207780-->
| **5차 Newton–Schulz** | $p(\mathbf{X}) = 3.4445\mathbf{X} - 4.7750\mathbf{A}\mathbf{X} + 2.0315\mathbf{A}^2\mathbf{X}$ | 행렬 곱셈 $5$ 회로 $\sigma/\|\mathbf{G}\|_F \ge 0.15\%$ 를 $[0.68, 1.13]$ 으로 상승 | GPU에서 $\sim 5m/B < 1\%$ FLOP 오버헤드로 $\mathbf{U}\mathbf{V}^\top$ 근사 |

<!--en:6394cbe8-->
| **Muon 업데이트 및 스케일** | $\mathbf{W}_{t+1} = (1-\eta\lambda)\mathbf{W}_t - 0.2\eta\sqrt{\max(m,n)}\,\mathrm{NS}_5(\mathbf{G}_t+\beta\mathbf{M}_t)$ | 행렬당 모멘텀 버퍼 $1$ 개($\beta = 0.95$); 원소 RMS $\approx 0.2\eta$ | AdamW와 $\eta$ 및 $\lambda$ 직접 공유; 상태 메모리 $42\%$ 절감 |

<!--en:9496eb5e-->
| **Muon + AdamW 하이브리드** | 은닉 2차원 행렬($84\%$)은 Muon; 임베딩/헤드/1D($16\%$)는 AdamW | `TinyLM` 상단 안정 LR $3\times$ 확장; 0.1B $\approx 1.4\times$, 1.2B $\approx 1.1\times$ 스텝 단축 | 분리된 가중치 감쇠 $\lambda > 0$(및 초대규모에서 QK-Clip)과 함께 사용 |
