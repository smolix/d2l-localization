<!--en:168ab129-->
# 표기법

<!--en:dbaf2a9a-->
선형대수, 미적분, 확률, 최적화, 최신 신경망 아키텍처를 폭넓게 아우르는 책에서 명확하고 일관된 표기법은 수학적 아이디어를 프로그램 코드와 연결하는 일을 훨씬 수월하게 해 줍니다. 이 책 전반에서는 일관된 활자 위계를 따릅니다. 소문자 이탤릭체($x$)는 스칼라, 굵은 소문자($\mathbf{x}$)는 벡터, 굵은 대문자($\mathbf{X}$)는 행렬, 산세리프 대문자($\mathsf{X}$)는 고차 텐서, 필기체 대문자($\mathcal{X}$)는 집합, 대문자 이탤릭체($X$)는 확률 변수를 나타냅니다.

<!--en:3a7674bd-->
아래 참고 목록에서 영문 원문의 부정관사(“*a*”)에 해당하는 항목은 일반적인 활자 관례를 뜻하며(예: “$x$: 임의의 스칼라”는 소문자 이탤릭체가 일반적으로 스칼라를 나타낸다는 뜻입니다), 정관사(“*the*”)에 해당하는 항목은 “$\mathbb{R}$: 실수 집합”처럼 특정한 고정 의미를 지닌 기호를 뜻합니다.

<!--en:38fc2576-->
알파벳 글자 수는 유한하기 때문에 몇몇 표준 기호는 세부 분야에 따라 둘 이상의 의미를 지닙니다. 모든 경우에 기호의 구문 형태와 문맥으로 의미를 명확히 구분할 수 있습니다. 예를 들어 시그모이드 함수 $\sigma(\cdot)$ 는 괄호 안에 인자를 받고, 표준 편차 $\sigma_X$ 는 확률 변수를 아래첨자로 가지며, 특잇값 $\sigma_i(\mathbf{X})$ 는 인덱스가 붙어 행렬에 적용되고, 확산 모델의 잡음 스케줄 $\sigma_t$ 는 시간 $t$ 로 인덱싱됩니다. 혼동할 여지가 있는 경우에는 아래에서 명시적으로 밝혀 둡니다. 도메인 고유 기호가 많이 등장하는 장들은 전용 표기법 표로 시작하며, 여기에는 최적화(:numref:`tab_mdl-opt-notation`), 정보 이론(:numref:`tab_mdl-it-notation`), 동역학(:numref:`tab_mdl-dyn-notation`), 강화 학습(:numref:`tab_rl_notation`), 생성적 적대 신경망(:numref:`tab_gan_notation`), 확산 모델(:numref:`tab_diffusion-notation`)이 포함됩니다. 이 장의 후반부 절들에서는 주요 심화 주제의 핵심 표기법을 요약합니다.

<!--en:b543a219-->
## 수치 객체

<!--en:1553b069-->
* $x$: 임의의 스칼라

<!--en:6f7adca9-->
* $\mathbf{x}$: 임의의 벡터 (기본적으로 열벡터)

<!--en:9039f3bc-->
* $(x_1, \ldots, x_n)$: 원소가 $x_1, \ldots, x_n$ 인 열벡터의 인라인 표기; 본문 문장 안에서는 “행 $(0, 1, 2)$ 와 $(3, 4, 5)$”처럼 행렬의 행도 같은 방식으로 표기함

<!--en:c4155746-->
* $\mathbf{X}$: 임의의 행렬

<!--en:5382b6c0-->
* $\mathsf{X}$: 축이 3개 이상인 텐서

<!--en:a6b889b3-->
* $\mathbf{I}$: 문맥에 따라 차원이 정해지는 단위 행렬 (주대각선 원소가 $1$ 이고 나머지 원소가 모두 $0$ 인 정사각 행렬)

<!--en:8a2976ff-->
* $\mathbf{0}$, $\mathbf{1}$: 문맥에 따라 차원이 정해지는 영벡터(모든 원소가 0인 벡터)와 일벡터(모든 원소가 1인 벡터)

<!--en:e6f5ea3a-->
* $x_i$: 벡터 $\mathbf{x}$ 의 $i^\textrm{th}$ 원소

<!--en:fba12516-->
* $x_{ij}$, $[\mathbf{X}]_{i,j}$: 행렬 $\mathbf{X}$ 의 $i$ 행 $j$ 열 원소

<!--en:fcd1b3c7-->
## 집합론

<!--en:66d52d87-->
* $\mathcal{X}$: 임의의 집합

<!--en:53f0b6d2-->
* $\mathbb{R}$: 실수 집합

<!--en:0bb19b3c-->
* $\mathbb{R}^n$: $n$ 차원 실수 벡터들의 집합

<!--en:a77cb2f0-->
* $\mathbb{R}^{a\times b}$: $a$ 행 $b$ 열 실수 행렬들의 집합

<!--en:2af64644-->
* $|\mathcal{X}|$: 집합 $\mathcal{X}$ 의 기수(원소의 개수)

<!--en:add2aa69-->
* $\mathcal{A}\cup\mathcal{B}$: 집합 $\mathcal{A}$ 와 $\mathcal{B}$ 의 합집합

<!--en:288bba92-->
* $\mathcal{A}\cap\mathcal{B}$: 집합 $\mathcal{A}$ 와 $\mathcal{B}$ 의 교집합

<!--en:b3f689c6-->
* $\mathcal{A}\setminus\mathcal{B}$: 차집합 ($\mathcal{A}$ 의 원소 중 $\mathcal{B}$ 에 속하지 않는 원소들의 집합)

<!--en:c7827ae0-->
## 함수와 연산자

<!--en:fb5d3c14-->
* $f(\cdot)$: 임의의 함수

<!--en:e82af5d0-->
* $\log(\cdot)$: 자연로그 (밑이 $e$ 인 로그)

<!--en:d1fa7655-->
* $\log_2(\cdot)$: 밑이 $2$ 인 로그

<!--en:102e2f62-->
* $\exp(\cdot)$: 지수 함수

<!--en:75fcc17d-->
* $\sigma(\cdot)$: 로지스틱 시그모이드 함수, $\sigma(x) = 1/(1 + e^{-x})$

<!--en:3108b61c-->
* $\mathrm{softmax}(\mathbf{o})$: 각 원소가 $\exp(o_i) / \sum_j \exp(o_j)$ 인 소프트맥스 벡터

<!--en:5be09752-->
* $\mathbf{1}(\cdot)$: 불리언 인자가 참이면 $1$, 거짓이면 $0$ 인 지시 함수 (인자를 받는다는 점에서 일벡터 $\mathbf{1}$ 과 구분됨)

<!--en:734d3617-->
* $\operatorname{argmax}_x f(x)$, $\operatorname{argmin}_x f(x)$: $f(x)$ 를 최대화하거나 최소화하는 $x$ 의 값

<!--en:83e60b16-->
* $\sum$: 원소들의 모음에 대한 합

<!--en:06207a7e-->
* $\prod$: 원소들의 모음에 대한 곱

<!--en:dcdf5e98-->
* $O(\cdot)$: 상수 배 차이를 제외한 점근적 상한 (예: 연산 횟수 비용 $O(n^2)$)

<!--en:6fe9b800-->
* $\propto$: 비례 관계 (양변이 관심 변수와 무관한 상수 인자만큼만 차이 남)

<!--en:1a4dc64e-->
* $\stackrel{\textrm{def}}{=}$: 좌변 기호를 우변으로 정의함을 뜻하는 등호

<!--en:24e95e8f-->
## 선형대수

<!--en:2b69e940-->
* $(\cdot)^\top$: 벡터 또는 행렬의 전치

<!--en:8e257c98-->
* $\mathbf{X}^{-1}$: 정사각 행렬 $\mathbf{X}$ 의 역행렬

<!--en:f758a663-->
* $\mathbf{X}^{+}$: 행렬 $\mathbf{X}$ 의 Moore–Penrose 유사역행렬

<!--en:8069dc7a-->
* $\langle \mathbf{x}, \mathbf{y} \rangle$: 벡터 $\mathbf{x}$ 와 $\mathbf{y}$ 의 내적(점곱), $\mathbf{x}^\top \mathbf{y}$ 로도 표기함

<!--en:cc0f7397-->
* $\odot$: 아다마르 곱(원소별 곱)

<!--en:2e0e7e5c-->
* $[\cdot, \cdot]$: 벡터 또는 행렬의 이어붙이기

<!--en:f5af0971-->
* $\|\cdot\|_p$: $\ell_p$ 벡터 노름

<!--en:b1629f49-->
* $\|\cdot\|$: 유클리드($\ell_2$) 노름

<!--en:b6102a93-->
* $\|\mathbf{X}\|_2$: 행렬 $\mathbf{X}$ 의 스펙트럼(연산자) 노름으로, 가장 큰 특잇값과 같음

<!--en:59374292-->
* $\|\mathbf{X}\|_F$: 행렬 $\mathbf{X}$ 의 프로베니우스 노름으로, 모든 원소의 $\ell_2$ 노름과 같음

<!--en:c08cca10-->
* $\|\mathbf{X}\|_*$: 행렬 $\mathbf{X}$ 의 핵 노름(대각합 노름)으로, 모든 특잇값의 합과 같음

<!--en:83a161a4-->
* $\operatorname{diag}(\mathbf{x})$: 벡터 $\mathbf{x}$ 의 원소들을 주대각선에 놓은 대각 행렬

<!--en:67f2c341-->
* $\operatorname{rank}\mathbf{X}$, $\operatorname{tr}\mathbf{X}$, $\det\mathbf{X}$: 행렬 $\mathbf{X}$ 의 랭크, 대각합, 행렬식

<!--en:02170e28-->
* $\lambda_i$, $\lambda_{\max}(\mathbf{X})$: 정사각 행렬의 고윳값과 대칭 행렬 $\mathbf{X}$ 의 최대 고윳값

<!--en:e198b385-->
* $\sigma_i(\mathbf{X})$: 행렬 $\mathbf{X}$ 의 $i^\textrm{th}$ 로 큰 특잇값 (시그모이드 함수 $\sigma(\cdot)$ 와 혼동하지 말 것)

<!--en:26003fb6-->
* $\kappa(\mathbf{X})$: 행렬 $\mathbf{X}$ 의 조건수로, 최대 특잇값과 0이 아닌 최소 특잇값의 비율

<!--en:6381befc-->
* $\rho(\mathbf{X})$: 정사각 행렬 $\mathbf{X}$ 의 스펙트럼 반경으로, 고윳값들의 최대 절댓값(모듈러스) (아래의 상관계수 $\rho(X, Y)$ 와 혼동하지 말 것)

<!--en:c322f183-->
* $\mathbf{X}\succeq 0$, $\mathbf{X}\succ 0$: 대칭 행렬 $\mathbf{X}$ 가 양의 준정부호($\mathbf{X}\succeq 0$)이거나 양의 정부호($\mathbf{X}\succ 0$)임

<!--en:60cfb36d-->
## 미적분

<!--en:bdb91049-->
* $\frac{dy}{dx}$, $f'(x)$: $x$ 에 대한 $y$ 의 도함수와 점 $x$ 에서의 $f$ 의 미분계수(도함수 값)

<!--en:f952525c-->
* $\frac{\partial y}{\partial x}$: $x$ 에 대한 $y$ 의 편미분(편도함수)

<!--en:dcee0dfb-->
* $\nabla_{\mathbf{x}} y$: 벡터 $\mathbf{x}$ 에 대한 스칼라 $y$ 의 그레이디언트

<!--en:33e03308-->
* $\mathbf{J}$, $\frac{\partial \mathbf{f}}{\partial \mathbf{x}}$: $\mathbf{x}$ 에 대한 벡터값 함수 $\mathbf{f}$ 의 야코비 행렬

<!--en:fb49d508-->
* $\nabla^2 f$: 2계 편미분들을 원소로 갖는 $f$ 의 헤세 행렬

<!--en:36e0899e-->
* $\nabla \cdot \mathbf{f}$, $\Delta f$: 벡터장 $\mathbf{f}$ 의 발산과 스칼라 함수 $f$ 의 라플라시안

<!--en:8785498d-->
* $\int_a^b f(x) \,dx$: $x$ 에 대한 $a$ 부터 $b$ 까지의 $f$ 의 정적분

<!--en:7704e7ef-->
* $\int f(x) \,dx$: $x$ 에 대한 $f$ 의 부정적분(역도함수)

<!--en:41832806-->
## 확률과 정보 이론

<!--en:f4e1706c-->
* $X$: 임의의 확률 변수

<!--en:ff5c8c1d-->
* $P$: 임의의 확률 분포

<!--en:7c064ec6-->
* $X \sim P$: 확률 변수 $X$ 가 분포 $P$ 를 따름

<!--en:23431f0e-->
* $P(X=x)$: 확률 변수 $X$ 가 값 $x$ 를 취하는 사건에 부여된 확률

<!--en:3e1deb21-->
* $P(X \mid Y)$: $Y$ 가 주어졌을 때 $X$ 의 조건부 확률 분포

<!--en:e56da4d5-->
* $p(\cdot)$: 분포 $P$ 에 대응하는 확률 밀도 함수(PDF) 또는 확률 질량 함수(PMF)

<!--en:c24c492c-->
* $\mathbb{E}[X]$: 확률 변수 $X$ 의 기댓값

<!--en:ea850fe5-->
* $\mathbb{E}_{x \sim P}[f(x)]$: $x$ 를 분포 $P$ 에서 추출할 때 $f(x)$ 의 기댓값

<!--en:cf0c9ffa-->
* $X \perp Y$: 확률 변수 $X$ 와 $Y$ 가 통계적으로 독립임

<!--en:a55dcb48-->
* $X \perp Y \mid Z$: $Z$ 가 주어졌을 때 확률 변수 $X$ 와 $Y$ 가 조건부 독립임

<!--en:3fcde23b-->
* $\sigma$, $\sigma_X$: 일반적인 표준 편차와 확률 변수 $X$ 의 표준 편차

<!--en:ffbcd637-->
* $\textrm{Var}(X)$: 확률 변수 $X$ 의 분산으로, $\sigma^2_X$ 과 같음

<!--en:b0dc3197-->
* $\textrm{Cov}(X, Y)$: 확률 변수 $X$ 와 $Y$ 의 공분산

<!--en:c0c96095-->
* $\boldsymbol{\Sigma}$: 임의의 공분산 행렬

<!--en:5956b357-->
* $\rho(X, Y)$: $X$ 와 $Y$ 사이의 피어슨 상관계수로, $\frac{\textrm{Cov}(X, Y)}{\sigma_X \sigma_Y}$ 과 같음

<!--en:c7936b1c-->
* $\mathcal{N}(\mu, \sigma^2)$: 평균이 $\mu$ 이고 분산이 $\sigma^2$ 인 단변량 가우스(정규) 분포; 다변량 형태는 $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ 로 표기함

<!--en:72798c23-->
* $H(X)$, $h(X)$: 이산 확률 변수 $X$ 의 섀넌 엔트로피와 연속 확률 변수 $X$ 의 미분 엔트로피

<!--en:b99715fd-->
* $I(X; Y)$: 확률 변수 $X$ 와 $Y$ 사이의 상호 정보량

<!--en:0509fe36-->
* $D_{\textrm{KL}}(P\|Q)$: 분포 $P$ 에서 분포 $Q$ 로의 쿨백–라이블러(KL) 발산(상대 엔트로피)

<!--en:1927e1b8-->
## 데이터, 모델 및 훈련

<!--en:a07a11bd-->
* $n$: 데이터셋의 표본 개수

<!--en:03fa9b0e-->
* $d$: 입력 특성의 개수 (표본의 차원)

<!--en:16ce3abd-->
* $\mathbf{x}^{(i)}$, $y^{(i)}$: $i^\textrm{th}$ 표본의 특성 벡터와 목표 레이블

<!--en:0107d01d-->
* $\mathcal{D}$: 데이터셋 (예: $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$)

<!--en:75138db0-->
* $\mathbf{X} \in \mathbb{R}^{n \times d}$: 각 행에 표본 하나씩을 배치한 설계 행렬 또는 미니배치 행렬

<!--en:7a656ac6-->
* $\mathcal{B}$: 크기가 $|\mathcal{B}|$ 인 표본 미니배치

<!--en:c096f8d5-->
* $\hat{y}$: 목표 $y$ 에 대한 모델의 예측값

<!--en:63bf8d44-->
* $\mathbf{w}$, $b$: 선형 모델의 가중치 벡터와 스칼라 편향

<!--en:288190d2-->
* $\mathbf{W}^{(\ell)}$, $\mathbf{b}^{(\ell)}$: $\ell$ 번째 층의 가중치 행렬과 편향 벡터 (예: $\mathbf{W}^{(1)}$)

<!--en:18bbe889-->
* $\theta$, $\boldsymbol{\theta}$: 모델의 매개변수 (단일 벡터로 모아 표기할 때는 굵은 글씨 $\boldsymbol{\theta}$ 사용)

<!--en:e3d2f287-->
* $l$, $\ell$: 표본별 손실 함수

<!--en:c50e10e7-->
* $L$: 데이터셋 또는 미니배치에 대해 평균 낸 경험적 손실

<!--en:bcd6dd8e-->
* $\eta$: 그레이디언트 기반 옵티마이저의 학습률(스텝 크기)

<!--en:08a8c7c8-->
* $\lambda$: $\ell_2$ 가중치 감쇠 페널티 $\frac{\lambda}{2}\|\mathbf{w}\|^2$ 의 정칙화 강도

<!--en:77407414-->
* $t$, $T$: 이산 또는 연속 시간 스텝 $t$ 와 시퀀스의 전체 길이 $T$

<!--en:6bdec9b0-->
* $\mathbf{x}_t$, $\mathbf{h}_t$: 시간 스텝 $t$ 에서의 입력과 은닉 상태

<!--en:8eac3302-->
## 어텐션과 트랜스포머

<!--en:f1492a82-->
아래 기호들은 :numref:`chap_attention` 에서 처음 도입되어 :numref:`chap_transformers` 및 이를 바탕으로 하는 후속 장들 전반에서 사용됩니다.

<!--en:e1817408-->
* $\mathbf{q}$, $\mathbf{k}_i$, $\mathbf{v}_i$: 쿼리 벡터 및 항목 $i$ 의 키 벡터와 값 벡터 (:numref:`sec_queries-keys-values`)

<!--en:0dc2f7fe-->
* $a(\mathbf{q}, \mathbf{k})$: 어텐션 스코어 함수 (예: 스케일드 점곱 어텐션의 $\mathbf{q}^\top \mathbf{k} / \sqrt{d}$)

<!--en:80c27aca-->
* $\alpha(\mathbf{q}, \mathbf{k}_i)$: 모든 키의 점수에 소프트맥스 함수를 적용해 얻은 키 $i$ 의 어텐션 가중치

<!--en:53bf7480-->
* $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$: $n$ 개의 쿼리, $m$ 개의 키, $m$ 개의 값을 한 행에 하나씩 쌓은 행렬로, 스케일드 점곱 어텐션에 의해 $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d})\,\mathbf{V}$ 로 매핑됨 (:numref:`sec_attention-scoring-functions`)

<!--en:f54ed6a4-->
* $d$, $d_v$: 쿼리·키의 차원(폭) $d$ 와 값의 차원 $d_v$

<!--en:3c50e9f1-->
* $H$, $d_h$: 어텐션 헤드 수와 헤드당 차원, $d_h = d/H$ (:numref:`sec_multihead-attention`)

<!--en:c58b3d4a-->
## 상태 공간 모델

<!--en:a2a7e4cc-->
아래 기호들은 :numref:`chap_modern_rnn` 에서 도입됩니다.

<!--en:5c0964d0-->
* $\mathbf{A}$, $\mathbf{B}$, $\mathbf{C}$, $D$: 상태 공간 모델의 상태 전이 행렬, 입력 투영, 출력 판독(readout), 직달(스킵) 항 (:numref:`subsec_state-space`)

<!--en:b0759425-->
* $N$: 채널당 잠재 상태 차원

<!--en:403dc13d-->
* $\lambda_n$: 대각 상태 행렬의 $n^\textrm{th}$ 대각 원소(변화율)로, 대응하는 상태 성분이 매 스텝 $e^{\Delta \lambda_n}$ 만큼 감쇠함

<!--en:e3625723-->
* $\Delta$, $\Delta_t$: 이산화 스텝 크기(:numref:`subsec_zoh`)와 Mamba에서의 입력 의존적(선택적) 스텝 크기(:numref:`sec_mamba`)

<!--en:c55e8f68-->
* $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$: 외적 $\mathbf{v}_t \mathbf{k}_t^\top$ 으로 갱신되고 쿼리 $\mathbf{q}_t$ 로 판독되는 행렬값 순환 상태(:numref:`sec_matrix-state`); 여기서는 값 차원 $d_v$ 와 나란히 키 차원을 $d_k$ 로 표기함

<!--en:34b5c20e-->
* $\beta_t$: 델타 업데이트 규칙의 쓰기 강도(학습률) (:numref:`sec_deltanet`)

<!--en:cbe6efec-->
## 강화 학습

<!--en:c96e7fff-->
아래 기호들은 :numref:`chap_reinforcement_learning` 및 :numref:`chap_deep_rl` 전반에서 사용되며, 각 기호가 정의되는 절을 포함한 전체 목록은 :numref:`tab_rl_notation` 에 정리되어 있습니다.

<!--en:599d1165-->
* $\mathcal{S}$, $\mathcal{A}$: 상태 공간과 행동 공간

<!--en:001349d1-->
* $s_t$, $a_t$, $r_t$: 시간 스텝 $t$ 에서의 상태, 행동, 스칼라 보상

<!--en:44054002-->
* $P(s' \mid s, a)$: 상태 $s$ 에서 행동 $a$ 를 취했을 때 상태 $s'$ 로 전이할 확률을 나타내는 마르코프 전이 커널

<!--en:06cd841a-->
* $r(s, a)$: 상태 $s$ 에서 행동 $a$ 를 취했을 때의 기대 즉각 보상

<!--en:279ca80d-->
* $\gamma$: 할인 계수, $\gamma \in [0, 1)$

<!--en:21544d8c-->
* $\tau$, $R(\tau)$: 궤적 $(s_0, a_0, r_0, s_1, \ldots)$ 과 그 할인 누적 수익 $R(\tau) = \sum_t \gamma^t r_t$

<!--en:ac408b2c-->
* $\pi(a \mid s)$: 상태 $s$ 에서 행동 $a$ 를 선택할 확률을 나타내는 확률적 정책; 결정론적 정책에서는 $\pi(s)$ 가 선택된 행동을 나타냄

<!--en:5f6b338a-->
* $\pi_\theta$, $J(\theta)$: 매개변수 $\theta$ 로 매개변수화된 정책과 그 기대 할인 수익

<!--en:2e31653a-->
* $V^\pi(s)$, $Q^\pi(s, a)$: 정책 $\pi$ 하에서의 상태 가치 함수와 행동 가치 함수 (상태 $s$ 에서 시작할 때의 기대 수익, 그리고 상태 $s$ 에서 행동 $a$ 를 취한 뒤의 기대 수익)

<!--en:a7e33bab-->
* $V^*$, $Q^*$: 최적 상태 가치 함수와 최적 행동 가치 함수

<!--en:32e96a75-->
* $A^\pi(s, a)$: 어드밴티지 함수, $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$

<!--en:dc80fa03-->
* $\delta_t$: 스텝 $t$ 에서의 시간차(TD) 오차

<!--en:c3a2bb6c-->
* $\epsilon$: $\epsilon$-탐욕적 행동 선택에서의 탐험 확률

<!--en:f351aaeb-->
## 생성적 적대 신경망

<!--en:f1166b6a-->
아래 기호들은 :numref:`chap_gans` 에 속하며, 각 기호가 정의되는 절과 문헌에서 흔히 쓰이는 대체 표기는 :numref:`tab_gan_notation` 에 정리되어 있습니다.

<!--en:4bbfd87f-->
* $p$, $q$, $m$: 실제 데이터 밀도, 생성자의 모델 밀도, 그리고 두 밀도의 균등 혼합 $m = \tfrac12(p + q)$

<!--en:823ac510-->
* $x \sim p$, $x' \sim q$: 데이터 분포에서 추출한 실제 샘플과 생성자에서 추출한 합성 샘플

<!--en:4d71ce16-->
* $y$: 샘플의 이진 출처 레이블 (실제 데이터는 $y = 1$, 생성된 샘플은 $y = 0$)

<!--en:e87417c0-->
* $z$, $G$: 잠재 잡음 변수와 $x' = G(z)$ 를 생성하는 생성자 신경망

<!--en:36103bee-->
* $D$: 크리틱(또는 판별자)의 진위 로짓으로, $\sigma(D(x))$ 가 샘플 $x$ 가 실제 데이터일 추정 확률을 나타냄

<!--en:08d42f7f-->
* $V$: 미니맥스 로그 손실 게임의 가치 함수

<!--en:e8ec8891-->
* $\rho = p/q$, $\lambda = \log \rho$: 가능도비(밀도비)와 로그 밀도비

<!--en:20f2df45-->
* $\eta = p/(p + q)$: 샘플이 실제 데이터일 베이즈 최적 클래스 사후 확률 (:numref:`chap_gans` 내에서는 옵티마이저 스텝 크기를 $\eta$ 대신 $h$ 로 표기함에 유의)

<!--en:180c1813-->
* $f$, $D_f$: 발산 생성 함수와 그에 따른 $f$-발산

<!--en:2d61659e-->
* $\Phi$, $d_{\mathrm{Rp}}$: 페어링(상대론적) 목적 함수와 최적 크리틱에서의 목적 함숫값

<!--en:f0ad3ecb-->
* $\gamma$, $R_1$, $R_2$: 그레이디언트 페널티 가중치와 실제 데이터($R_1$) 및 생성 샘플($R_2$)에서 평가한 영중심 그레이디언트 페널티

<!--en:29b79ea9-->
* $c$: 클래스 레이블이나 텍스트 프롬프트 같은 조건 변수

<!--en:f23c6307-->
## 확산 모델

<!--en:03ec2647-->
아래 기호들은 :numref:`chap_diffusion` 에 속하며 :numref:`chap_mdl-dynamics` 의 관례(:numref:`tab_mdl-dyn-notation`)와 일치합니다. 이 책 전반에서는 단일한 시간 방향을 일관되게 사용합니다. 깨끗한 데이터는 $t = 0$ 에 놓이고, 순수 잡음은 $t = 1$ 에 놓이며, 생성 샘플러는 $t = 1$ 에서 $t = 0$ 방향으로 역방향 적분합니다(일부 플로 매칭 논문에서는 이 시간 방향을 반대로 두기도 하므로 :numref:`sec_diffusion-gaussian-paths` 참조). 이 장의 기호들과 주요 논문의 대응 표기는 :numref:`tab_diffusion-notation` 에 모여 있습니다.

<!--en:4467f835-->
* $\mathbf{x}_0$, $\boldsymbol{\epsilon}$: 깨끗한 데이터 점과 독립적인 표준 가우스 잡음 벡터, $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$

<!--en:e2a8f576-->
* $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}$: 가우스 확률 경로를 따라 시간 $t \in [0, 1]$ 에서의 잡음 섞인 상태

<!--en:cafaa6cb-->
* $\alpha_t$, $\sigma_t$: 경로를 따르는 신호 계수와 잡음 스케줄 계수 (학습률이나 데이터의 표준 편차와 구분됨)

<!--en:65ffe1b2-->
* $\bar\alpha_t = \alpha_t^2$, $\beta(t)$: 분산 보존 경로의 제곱 신호 계수와 그 변화율 (:numref:`sec_diffusion-gaussian-paths`)

<!--en:fe3627af-->
* $k$, $T$, $\beta_k$: DDPM 연쇄의 스텝, 전체 스텝 수, 스텝 $k$ 에서 추가되는 분산 (:numref:`sec_diffusion-gaussian-paths`)

<!--en:1806198a-->
* $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$: 로그 신호 대 잡음비(log-SNR)로, 깨끗한 데이터($t=0$)의 $+\infty$ 에서 순수 잡음($t=1$)의 $-\infty$ 까지 단조 감소함

<!--en:83b101f7-->
* $p_t$, $\nabla \log p_t$: 시간 $t$ 에서 $\mathbf{x}_t$ 의 주변 밀도와 그 스코어 함수

<!--en:871a4b2a-->
* $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol{\epsilon}}$: 잡음 제거 신경망이 예측한 사후 기댓값 $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 와 $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$

<!--en:3d2c85b6-->
* $\mathbf{u}_t$, $\mathbf{u}_{\boldsymbol{\theta}}$, $\hat{\mathbf{u}}$: 경로를 따라 샘플을 수송하는 확률 흐름 속도장, 이를 근사하도록 훈련된 매개변수 $\boldsymbol{\theta}$ 의 신경망, 그리고 그 신경망이 예측한 속도

<!--en:1a3753de-->
* $\bar{\mathbf{x}} = \mathbf{x}_t / \alpha_t$, $\bar\sigma = \sigma_t / \alpha_t$: 모든 가우스 경로가 $\bar{\mathbf{x}} = \mathbf{x}_0 + \bar\sigma \boldsymbol{\epsilon}$ 형태가 되고 샘플러가 스텝을 밟는 좌표계(:numref:`sec_diffusion-integration`); 여기서 윗줄(bar)은 $\bar\alpha_t = \alpha_t^2$ 에서처럼 제곱이 아니라 $\alpha_t$ 로 나눈 값을 뜻함

<!--en:90803d42-->
* $\mathbf{v} = \alpha_t \boldsymbol{\epsilon} - \sigma_t \mathbf{x}_0$: $\mathbf{v}$-예측에서의 목표 벡터 (:numref:`sec_diffusion-gaussian-paths`)

<!--en:ee4944bd-->
* $\tilde{\mathbf{u}}$: 분류기 없는 가이던스가 적용된 속도장 (:numref:`subsec_diffusion-images-guided`)

<!--en:853446e5-->
* $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$, $\mathbf{u}_{\textrm{ref}}$: 시간 $t$ 와 $s$ 사이의 평균 속도와 소수 스텝 증류 손실(:numref:`sec_diffusion-few-step`)에 쓰이는 참조 속도(교사 모델의 예측값 $\hat{\mathbf{u}}$ 또는 조건부 속도 $\boldsymbol{\epsilon} - \mathbf{x}_0$)

<!--en:0c6982e3-->
* $c$, $\gamma$: 조건 신호와 가이던스 강도 (:numref:`subsec_diffusion-images-guided`)

<!--en:75498650-->
[토론](https://d2l.discourse.group/t/25)
