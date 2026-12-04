<!--en:eaf2b34b-->
# 위치 정보

<!--en:81c8f7a4-->
문장 "*dog bites man*"과 "*man bites dog*"은 똑같은 세 단어로 이루어져 있습니다. 이를 :numref:`sec_multihead-attention` 의 마스킹 없는 셀프 어텐션 층에 통과시키면 어텐션 가중치가 오직 토큰 내용에만 의존하기 때문에 순서만 바뀐 정확히 동일한 출력 벡터들이 나옵니다. 어순을 구별하려면 표현이나 점수 규칙 안에 위치 정보를 주입해야 합니다.

<!--en:9437f17f-->
위치 인코딩 기법은 크게 세 계열로 나뉩니다. 각 토큰 임베딩에 위치 벡터 $\mathbf{p}_i$ 를 더하는 방식, 쿼리와 키를 위치 의존적인 각도로 회전시키는 방식(*회전 위치 임베딩*, RoPE), 또는 어텐션 점수에서 거리 페널티를 빼는 방식(*ALiBi*)입니다. 세 방식 모두 훈련 문맥 길이 안에서는 위치를 잘 구별하지만, 더 긴 시퀀스로 외삽할 때는 매우 다르게 거동합니다. 먼저 셀프 어텐션의 순열 대칭성을 정식화한 뒤, 길이 $128$ 에서 훈련하고 최대 길이 $512$ 까지 평가하는 2층 어텐션 전용 바이트 언어 모델(`TinyCharLM`)에서 다섯 가지 위치 기법을 구축해 비교합니다.

<!--en:d55116c7-->
## 순열 등변성

<!--en:bbac62b1-->
$\mathbf{X} \in \mathbb{R}^{n \times d}$ 가 $n$ 개의 토큰 벡터를 담고 있고 $\mathbf{S} = \mathbf{X}\mathbf{W}_q(\mathbf{X}\mathbf{W}_k)^\top/\sqrt{d_h}$ 에 대해 $f(\mathbf{X}) = \mathrm{softmax}(\mathbf{S})\,\mathbf{X}\mathbf{W}_v$ 가 드롭아웃을 끈 마스킹 없는 셀프 어텐션(:numref:`sec_multihead-attention`)을 나타낸다고 합시다. $n$ 개 토큰의 순서를 재배열하는 것은 $\mathbf{X}$ 의 왼쪽에 $n \times n$ 순열 행렬 $\boldsymbol{\Pi}$ 를 곱하는 것에 해당합니다.

<!--en:588907e2-->
**명제(순열 등변성).** 모든 순열 행렬 $\boldsymbol{\Pi}$ 에 대해 $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$ 가 성립합니다.

<!--en:1e186a78-->
**증명.** 선형 투영은 행별로 작용하므로 $\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$ 에 대해 $(\boldsymbol{\Pi}\mathbf{X})\mathbf{W} = \boldsymbol{\Pi}(\mathbf{X}\mathbf{W})$ 입니다. 따라서 점수 행렬은 $\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top$ 가 됩니다. 행별 소프트맥스는 행 및 열 순열과 가환(commute)이므로 $\mathrm{softmax}(\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top) = \boldsymbol{\Pi}\, \mathrm{softmax}(\mathbf{S})\, \boldsymbol{\Pi}^\top$ 입니다. 여기에 순열 변환된 값 $\boldsymbol{\Pi}\mathbf{X}\mathbf{W}_v$ 를 곱하고 $\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}$ 를 쓰면 $\boldsymbol{\Pi} f(\mathbf{X})$ 를 얻습니다. 헤드들을 이어 붙이고 행별로 $\mathbf{W}_o$ 를 적용해도 등변성은 그대로 보존됩니다. $\blacksquare$

<!--en:a448c398-->
4-헤드 `MultiHeadAttention` 층에서 순열 등변성을 수치적으로 검증해 봅시다.

<!--en:7794bbee-->
등변 층이나 토큰별 MLP를 여러 겹 쌓아도 등변성은 유지됩니다. 다만 *인과적 마스크*는 위치 $i$ 가 $i+1$ 개의 선행 토큰에 어텐션하게 만들므로 순열 대칭성을 깨뜨리며, 아래에서 살펴볼 *NoPE*가 바로 이 비대칭성을 활용합니다.

<!--en:8ed36138-->
## 절대 위치 임베딩

<!--en:8953f510-->
원조 트랜스포머 :cite:`Vaswani.Shazeer.Parmar.ea.2017` 는 각 토큰 임베딩 $\mathbf{x}_i$ 에 위치 벡터 $\mathbf{p}_i \in \mathbb{R}^d$($\mathbf{P}$ 의 $i$ 번째 행)를 더함으로써 입력 단에서 순열 대칭성을 깨뜨립니다. 토큰 순서를 뒤섞으면 $\mathbf{X} + \mathbf{P}$ 가 $\boldsymbol{\Pi}\mathbf{X} + \mathbf{P} \neq \boldsymbol{\Pi}(\mathbf{X} + \mathbf{P})$ 로 매핑됩니다.

<!--en:f0d50527-->
### 학습된 위치 임베딩

<!--en:7382974a-->
BERT :cite:`Devlin.Chang.Lee.ea.2018` 및 GPT-2 :cite:`Radford.Wu.Child.ea.2019` 같은 모델은 고정된 최대 길이 $L_{\max}$ 까지 위치마다 하나의 매개변수 행을 갖는 훈련 가능한 임베딩 테이블 $\mathbf{P} \in \mathbb{R}^{L_{\max} \times d}$ 를 사용합니다. 훈련 문맥 길이를 넘어서는 행들은 그레이디언트를 한 번도 받지 못하므로 학습된 테이블은 본 적 없는 위치로 외삽할 수 없습니다.

<!--en:b383b8bf-->
### 사인파 인코딩

<!--en:66cb9e89-->
학습 매개변수 없이 임의의 길이에 대해 위치 벡터를 정의하기 위해 :citet:`Vaswani.Shazeer.Parmar.ea.2017` 연구진은 기하 간격 주파수 $\omega_m = 10000^{-2m/d}$ 를 갖는 $d/2$ 개의 사인과 코사인으로 $\mathbf{P}$ 의 $i$ 번째 행을 채웁니다.

<!--en:aa50e297-->
$\omega_m$ 이 토큰당 $1$ 라디안($m = 0$)에서 $10^{-4}$($m = d/2 - 1$) 쪽으로 작아짐에 따라 열 쌍들은 이진 카운터의 연속 아날로그처럼 작동합니다. 낮은 인덱스의 열은 빠르게 진동하여 인접한 위치들을 분리하고, 높은 인덱스의 열은 넓은 구간에 걸쳐 서서히 변합니다.

<!--en:bcda5c59-->
$60 \times 32$ 전체 인코딩 행렬 `P`를 히트맵으로 표시해 보면, 정수 카운터의 이진 자릿수처럼 왼쪽의 빠르게 진동하는 고주파 쌍에서 오른쪽의 서서히 변하는 저주파 쌍으로 전이되는 모습을 볼 수 있습니다.

<!--en:69b3a8eb-->
### 회전으로서의 사인파 인코딩

<!--en:d9fb6f03-->
삼각함수의 덧셈정리에 의해 위치 $i$ 를 오프셋 $\delta$ 만큼 이동시키면 각 주파수 쌍 $(2m, 2m+1)$ 에 오직 $\delta$ 에만 의존하는 $2 \times 2$ 회전이 적용됩니다.

<!--en:ff9ec4d9-->
그러나 $\mathbf{p}_i$ 가 $\mathbf{x}_i$ 에 *더해지기* 때문에 $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$ 에 대한 쌍선형 어텐션 점수는 네 개의 항으로 전개됩니다.

<!--en:cff8dc2e-->
두 교차항은 내용을 *절대* 위치와 결합시키며($i$ 와 $j$ 가 함께 이동할 때 값이 변함), $\mathbf{p}_i^\top \mathbf{A}\, \mathbf{p}_j$ 조차도 $\mathbf{A}$ 가 $2 \times 2$ 스케일드 회전 블록들을 갖는 블록 대각 행렬일 때만 순전히 $j - i$ 에 의존합니다(:exref:`ex_positional-information-additive-codes` 참조).

<!--en:31aead68-->
## 회전 위치 임베딩

<!--en:c5810dcc-->
*회전 위치 임베딩*(rotary position embeddings, RoPE) :cite:`Su.Lu.Pan.ea.2021` 은 모든 점수가 오직 상대 오프셋 $j - i$ 에만 의존하도록 쿼리와 키에 위치 변환을 *곱셈적으로* 적용합니다.

<!--en:5fdb4a90-->
최대 랭크(full-rank) $\mathbf{R}_0$ 조건과 함께 $\mathbf{R}_i^\top \mathbf{R}_j = \mathbf{R}_{j-i}$ 를 요구하면 다음 세 성질이 도출됩니다: (1) ($\mathbf{R}_0^\top \mathbf{R}_0 = \mathbf{R}_0$ 로부터) $\mathbf{R}_0 = \mathbf{I}$; (2) $\mathbf{R}_i^\top \mathbf{R}_i = \mathbf{I}$, 즉 모든 $\mathbf{R}_i$ 는 노름을 보존하는 직교 행렬; (3) $\mathbf{R}_{i+j} = \mathbf{R}_i \mathbf{R}_j$, 즉 $\mathbf{R}_i = \mathbf{R}_1^i$. ($\mathbf{W}_q, \mathbf{W}_k$ 에 흡수 가능한) 적절한 정규직교 기저에서 임의의 직교 행렬 $\mathbf{R}_1$ 은 $2 \times 2$ 평면 회전들로 분해됩니다. RoPE는 각 쿼리와 키의 $d_h$ 개 좌표를 $d_h/2$ 개 쌍으로 나누고 위치 $i$ 의 쌍 $m$ 을 $\omega_m = 10000^{-2m/d_h}$ 에 대해 $i\omega_m$ 만큼 회전시킵니다(:numref:`fig_rope-rotation`).

<!--en:5c2cf492-->
값 벡터는 회전시키지 않으므로 전역 위치 이동에 대해 층 출력의 불변성이 보장됩니다. RoPE는 현대 오픈 가중치 언어 모델들의 표준 위치 인코딩입니다.

<!--en:71e13ed8-->
![회전 임베딩은 쿼리와 키의 각 2차원 특성 쌍을 위치에 비례하는 각도만큼 회전시킵니다. 두 위치를 같은 양(여기서는 3)만큼 이동시키면 두 벡터가 함께 회전하여 두 벡터 사이의 각도(양쪽 패널 모두 $2\theta + \varphi$), 따라서 어텐션 점수가 그대로 유지됩니다. 여기서 $\theta = \omega_m$ 은 쌍 $m$ 이 위치당 회전하는 각도이고 $\varphi$ 는 회전 전 쿼리와 키 사이의 각도입니다.](../img/mdl-attention-rope-rotation.svg)

<!--en:ebe96f42-->
모든 위치를 임의의 오프셋만큼 이동시켜도 RoPE 점수는 float32 반올림 오차 범위 안에서 동일하게 유지되는 반면, 가산 사인파 점수는 :eqref:`eq_pos-four-terms` 의 내용–위치 교차항 때문에 $O(1)$ 만큼 변합니다.

<!--en:8af2b07b-->
## 거리 페널티와 무인코딩

<!--en:34a5e94e-->
토큰, 쿼리, 키 벡터를 전혀 건드리지 않는 두 가지 기법도 있습니다.

<!--en:20be502d-->
* **ALiBi**(*Attention with Linear Biases*, :cite:`Press.Smith.Lewis.2022`)는 헤드 $h \in \{1, \ldots, H\}$ 의 인과적 어텐션 점수에서 선형 거리 페널티를 직접 뺍니다.

  $$
  \mathrm{score}_{ij} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}} - m_h\,(i - j), \qquad m_h = 2^{-8h/H}.
  $$
  :eqlabel:`eq_alibi-def`

  기하 수열 기울기 $m_h$(예: $H = 4$ 일 때 $1/4, 1/16, 1/64, 1/256$)는 고정 테이블 크기 없이도 서로 다른 헤드에 서로 다른 최신성 지평(recency horizon)을 부여합니다.

<!--en:e425cbf7-->
* **NoPE**(*No Positional Encoding*, :cite:`Kazemnejad.Padhi.Ramamurthy.ea.2023`)는 위치 신호를 전혀 추가하지 않고 순열 대칭성을 깨기 위해 오직 (위치 $i$ 에서 $i + 1$ 개의 키를 노출하는) 인과적 마스크에만 의존합니다.

<!--en:9d2f8ab2-->
## 훈련 길이 너머로의 외삽

<!--en:8fa07ec4-->
다섯 가지 기법이 훈련 분포 내부와 더 긴 문맥으로 외삽할 때 각각 어떻게 작동하는지 비교하기 위해 길이 $L = 128$ 바이트에서 훈련하고 길이 $128$, $256$, $512$ 에서 혼란도를 평가합니다.

<!--en:10838bd3-->
### 언어 모델 TinyCharLM

<!--en:a32739ea-->
`TinyCharLM`은 256개의 바이트 값을 너비 $d = 128$ 로 임베딩하고 두 개의 인과적 셀프 어텐션 블록(너비 $d_h = 32$ 인 $H = 4$ 개 헤드, 위치 정보가 오직 `pos`를 통해서만 유입되도록 MLP와 정규화 층 생략)을 거친 뒤 가중치 공유(tied) 임베딩 :cite:`Press.Wolf.2017` 을 통해 바이트 로짓으로 투영합니다.

<!--en:bc8f79b0-->
`embed`에서는 공유 출력 로짓을 바꾸지 않으면서 $\mathcal{N}(0, 0.02^2)$ 토큰 임베딩과 스케일을 맞추기 위해 사인파 테이블에 $1/\sqrt{d}$ 을 곱합니다.

<!--en:ad338f01-->
`attend`에서 RoPE는 쿼리와 키를 회전시키는 반면 ALiBi는 소프트맥스 전 점수에 거리 편향 $-m_h(i - j)$ 를 더합니다.

<!--en:060eb7bf-->
### 실험

<!--en:336100b8-->
`d2l.WikiText103`(:numref:`subsec_tinylm`)의 128바이트 윈도 위에서 각 기법마다 세 개의 시드를 $3{,}000$ AdamW 스텝 동안 훈련합니다.

<!--en:9d0ab10b-->
닫힌 형식의 바이트 바이그램 베이스라인과 나란히, 동일한 검증 바이트들을 $n \in \{128, 256, 512\}$ 길이 윈도로 재묶어 검증 혼란도를 평가합니다.

<!--en:f4880414-->
이 수치들의 기준점을 잡기 위해 훈련 말뭉치의 라플라스 평활화 경험적 전이 빈도로부터 동일한 검증 윈도에서의 정확한 바이트 수준 바이그램 혼란도를 계산합니다.

<!--en:cd2e6a1f-->
훈련 길이($n = 128$)에서는 RoPE가 가장 낮은 혼란도($7.3$)를 달성하여 학습된 임베딩($9.6$), 사인파($9.7$--$9.8$), ALiBi($9.9$--$10.0$)를 모두 앞서며, 네 기법 모두 바이트 바이그램 베이스라인($11.6$)을 개선합니다. 반면 이 작은 2-블록 모델에서 NoPE는 바이그램 수준에 머뭅니다.

<!--en:4bcb9820-->
$n = 512$ 에서는 표현이 훈련 범위 밖의 값을 만나는 세 기법의 성능이 급격히 저하됩니다. 학습된 임베딩은 미학습 행($128$--$511$)을 만나고, 사인파 저주파 열은 본 적 없는 값을 취하며, RoPE의 저주파 쌍은 훈련 중 한 번도 본 적 없는 각도로 회전합니다. 반면 ALiBi의 혼란도는 $9.9$ 에서 평평하게 유지됩니다. 그 이유를 알아보기 위해 ALiBi의 네 헤드가 거리 $\ge 128$ 인 키들에 부여하는 어텐션 가중치 비율을 측정하고 거리 $\ge 128$ 인 모든 키를 마스킹했을 때와 비교합니다.

<!--en:9876812d-->
훈련된 ALiBi 가중치를 복사한 뒤 길이 $T = 512$ 에서 평가할 때 거리 $\ge 128$ 인 모든 키를 하드 마스킹(`window=train_len`)하는 `WindowedALiBi`로 이를 직접 확인합니다.

<!--en:7a33f43c-->
거리 $\ge 128$ 인 모든 키를 제거해도 ALiBi의 혼란도는 전혀 변하지 않습니다. 가파른 헤드들은 이미 먼 키들을 무시하고 있으며, 완만한 헤드들은 128바이트 너머로부터 얻을 것이 없는 넓은 최신성 가중 평균을 계산하기 때문입니다. 즉, 평탄한 외삽 곡선은 해당 기법이 먼 키들 때문에 망가지지 않음을 보여줄 뿐 먼 키들로부터 장거리 정보를 실제로 추출한다는 뜻은 아닙니다.

<!--en:a0e5a8a0-->
### 훈련된 모델의 문맥 확장하기

<!--en:3430fec0-->
왜 RoPE는 훈련 길이 $L = 128$ 너머에서 망가지며 어떻게 이를 복구할 수 있을까요? 헤드 너비 $d_h = 32$ 에서 $16$ 개 좌표 쌍은 주기 $2\pi / \omega_m = 2\pi \cdot 10000^{m/16}$ 을 가집니다. 처음 $6$ 개의 *빠른*(고주파) 쌍은 주기가 $\le 112 < 128$ 이어서 이미 훈련 윈도 안에서 완전한 회전을 마치는 반면, 나머지 $10$ 개의 *느린*(저주파) 쌍은 주기가 $199$ 부터 $35{,}000$ 까지여서 $n = 512$ 에서 본 적 없는 각도 영역으로 회전해 들어갑니다.

<!--en:16186e4c-->
*위치 보간*(position interpolation) :cite:`Chen.Wong.Chen.ea.2023` 은 새로운 문맥 범위를 훈련된 구간 $[0, 128)$ 안으로 다시 매핑하기 위해 모든 각도에 $128 / 512 = 1/4$ 을 곱합니다. 그러나 미세조정 없이 빠른 쌍들까지 함께 축소하면 인접 바이트를 구별하는 데 쓰이던 국소 위상차가 파괴됩니다. 빠른 쌍들은 그대로 두고 *느린 쌍들만* 스케일링하면—*YaRN* :cite:`Peng.Quesnelle.Fan.ea.2024` 및 밑을 $b \mapsto b\, s^{d_h/(d_h - 2)}$ 로 키우는 *NTK 인지 스케일링*의 핵심 아이디어—추가 훈련 비용을 전혀 들이지 않고도 외삽 혼란도의 대부분을 회복할 수 있습니다.

<!--en:ec44e8a7-->
느린 쌍들만 재스케일링하면 가중치를 단 하나도 업데이트하지 않고 길이-512 혼란도를 약 $27$ 에서 약 $9$ 로 낮출 수 있으며, 목표 길이에서 짧게 미세조정하면 남은 격차도 완전히 해소됩니다(:exref:`ex_positional-information-position-interpolation` 참조).

<!--en:30ac03ff-->
## 요약

<!--en:767d02ff-->
마스킹 없는 셀프 어텐션은 모든 토큰 순열 $\boldsymbol{\Pi}$ 에 대해 $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$ 를 만족하는 순열 등변 함수입니다. 가산 위치 임베딩(학습된 테이블 또는 사인파)은 입력 단에서 이 대칭성을 깨뜨리지만 절대 인덱스에 묶인 내용–위치 교차항을 도입하며 훈련 길이 너머에서 성능이 저하됩니다. 어텐션 점수가 오직 상대 오프셋 $j - i$ 에만 의존하도록 요구하면 쿼리와 키에 직교 평면 회전(*RoPE*)이 강제되는 반면, *ALiBi*는 헤드별 선형 거리 페널티 $-m_h(i - j)$ 를 뺍니다. 훈련 윈도 너머에서 RoPE는 파장이 훈련 길이를 초과하는 저주파 좌표 쌍들에서 집중적으로 저하되며, 고주파 쌍들은 그대로 둔 채 이 느린 쌍들만 선택적으로 보간하면 장문맥 성능이 복원됩니다.

<!--en:2294243a-->
## 연습 문제

<!--en:f3b22fbe-->
1. **서로 다른 위치, 서로 다른 코드**. 주파수 $\omega_m = 1/10000^{2m/d}$ 를 갖는 너비 $d$ 인 :eqref:`eq_sinusoidal-def` 사인파 테이블의 $i$ 번째 행을 $\mathbf{p}_i$ 라 합시다.
    1. 다음 식이 성립함을 보이고,
       $$\mathbf{p}_i^\top \mathbf{p}_{i+\delta} = \sum_{m=0}^{d/2-1} \cos(\delta\,\omega_m),$$
       이로부터 $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|^2$ 을 유도하여 두 값 모두 오프셋 $\delta$ 에만 의존함을 결론지으십시오.
    1. 모든 $m$ 에 대해 $(i - i')\,\omega_m$ 이 $2\pi$ 의 정수배일 때만 $\mathbf{p}_i = \mathbf{p}_{i'}$ 가 성립하며, 따라서 `max_len` 값과 무관하게 서로 다른 두 정수 위치는 결코 같은 행을 공유하지 않음을 결론지으십시오.
    1. 가장 빠른 쌍은 주기가 $2\pi$ 이므로 $2\pi$ 의 배수에 가까운 정수 오프셋에서 거의 반복됩니다. 각도가 $2\pi$ 의 배수에 가장 가까워지는 오프셋 $\delta < 512$ 를 찾고 잔차 각도를 구하십시오. $d = 32$ 에 대해 이 오프셋에서의 $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|$ 를 $\delta = 1$ 에서의 값과 비교하고, 거의 반복되는 이 두 위치를 서로 떨어뜨려 놓는 쌍들이 어느 것인지 밝힌 뒤 :numref:`subsec_pos-sinusoidal` 의 이진 카운터 비유와 연결해 설명하십시오.
   :exlabel:`ex_positional-information-distinct-positions-distinct-codes`

<!--en:0de0f84e-->
1. **점수 안의 가산 코드**. :numref:`subsec_pos-sinusoidal` 의 가산 인코딩을 사용하면 첫 번째 층 헤드는 $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$ 에 대해 :eqref:`eq_pos-four-terms` 의 네 항으로 위치 $i$ 와 $j$ 의 입력에 점수를 매깁니다.
    1. 평면을 $\pi/2$ 만큼 회전시키는 행렬을 $\mathbf{J}$ 라 합시다. :eqref:`eq_sinusoidal-rotation` 의 결과를 사용하여 $\mathbf{A}$ 가 주파수 쌍마다 하나씩 $2 \times 2$ 블록 $a_m \mathbf{I} + b_m \mathbf{J}$ 를 갖는 블록 대각 행렬일 때 위치–위치 항 $\mathbf{p}_i^\top \mathbf{A}\, \mathbf{p}_j$ 가 오직 $j - i$ 에만 의존함을 보이십시오(:exref:`ex_positional-information-distinct-positions-distinct-codes` 에서는 $\mathbf{A} = \mathbf{I}$ 인 경우를 다룹니다). 이어서 서로 다른 두 주파수 쌍을 결합하는 $\mathbf{A}$ 의 0이 아닌 성분이 단 하나라도 있으면 이 성질이 깨짐을 보이십시오.
    1. 내용–위치 항 $\mathbf{x}_i^\top \mathbf{A}\, \mathbf{p}_j$ 가 $j$ 의 모든 이동에 대해 불변이 되는 조건을 구하십시오. 이 답을 사용해 :numref:`subsec_pos-rope` 의 이동 테스트에서 가산 인코딩의 점수가 변한 이유와 왜 RoPE에는 내용–위치 항이 없는지 설명하십시오.
   :exlabel:`ex_positional-information-additive-codes`

<!--en:b50c4679-->
1. [code] **외삽이 실패하는 지점**. 문맥 512에서 측정한 :numref:`subsec_pos-experiment` 의 혼란도는 각 시퀀스의 모든 위치에 걸쳐 손실을 평균 낸 값입니다.
    1. 다섯 모델 각각에서 길이-512 시퀀스의 위치 0부터 127까지의 로짓이 처음 128개 토큰만 넣고 계산한 로짓과 부동소수점 반올림 오차 범위 내에서 일치함을 수치적으로 확인하십시오. `TinyCharLM`의 어떤 두 가지 성질이 모든 기법에서 이를 보장합니까?
    1. 다섯 모델에 대해 길이-512 시퀀스들의 모든 위치에서 검증 손실을 계산하고 16개 위치 윈도 단위로 평균을 내어 위치에 대해 그리십시오. 각 기법에서 곡선이 위치 128 아래에서 유지하던 수준을 어디서 벗어나며, 위치 128에서 손실이 불연속적으로 뛰는지 아니면 서서히 커지는지 확인하십시오.
    1. `attend`를 오버라이드하는 서브클래스에서 인과적 마스크에 띠(band) 제약을 추가하여 `models['rope']`의 모든 쿼리를 자기 자신을 포함한 최근 128개 키로 제한하고, 훈련된 가중치를 복사해 넣은 뒤 측정을 반복하십시오. 위치 128 너머의 윈도 곡선을 위치 128 아래의 비윈도 곡선과 비교하십시오. 오프셋 127 너머의 키들이 문맥 512에서 나타난 RoPE 성능 저하의 원인입니까?
   :exlabel:`ex_positional-information-where-extrapolation-fails`

<!--en:dcdade14-->
1. **대칭성을 유지하는 편향**. ● 소프트맥스 직전에 증명의 점수 행렬 $\mathbf{S}$ 에 고정 행렬 $\mathbf{B} \in \mathbb{R}^{n \times n}$ 을 더하여 셀프 어텐션 층(:numref:`sec_multihead-attention`)이 $\mathrm{softmax}(\mathbf{S} + \mathbf{B})\, \mathbf{X}\mathbf{W}_v$ 를 계산한다고 가정합시다.
    1. $\boldsymbol{\Pi}^\top \mathbf{B} \boldsymbol{\Pi} = \mathbf{B}$ 를 만족하는 모든 순열 행렬 $\boldsymbol{\Pi}$ 에 대해 앞선 명제가 여전히 성립함을 보이십시오.
    1. 모든 순열에 대해 이 조건을 만족하는 행렬 $\mathbf{B}$ 를 모두 찾고 각각의 행렬이 어텐션 가중치를 어떻게 변화시키는지 설명하십시오.
    1. 인과적 마스크가 없으면 :eqref:`eq_alibi-def` 의 ALiBi 편향은 대칭 형태인 $B_{ij} = -m_h\,|i - j|$ 로 확장됩니다. 이 행렬을 보존하는 순열들을 구하고, 다른 위치 신호 없이 이 편향만 받는 비마스킹 층에 대해 이 결과가 무엇을 뜻하는지 서술하십시오. 왜 :eqref:`eq_alibi-def` 의 인과적 ALiBi는 이 대칭성을 공유하지 않는지 설명하십시오.

<!--en:2d2411b9-->
1. **RoPE의 오프셋 선호도**. ● 쿼리 $\mathbf{q}$ 와 키 $\mathbf{k}$ 를 :eqref:`eq_rope-def` 의 회전이 작용하는 $d_h/2$ 개의 2차원 쌍 $\mathbf{q}^{(m)}, \mathbf{k}^{(m)} \in \mathbb{R}^2$ 로 나누고, 쿼리 위치 $i$ 로부터 키 위치 $j$ 까지의 오프셋을 $\delta = j - i$ 라 합시다.
    1. :eqref:`eq_rope-goal` 의 RoPE 점수가 다음과 같음을 보이십시오.
       $$\sum_{m=0}^{d_h/2-1} \|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\| \cos(\delta\,\omega_m - \psi_m),$$
       여기서 $\psi_m$ 은 $\mathbf{k}^{(m)}$ 에서 $\mathbf{q}^{(m)}$ 으로의 각도(:numref:`fig_rope-rotation` 의 $\varphi$ 와 부호가 반대인 각도)입니다.
    1. 모든 쌍이 직전 토큰인 오프셋 $\delta = -1$ 에서 최댓값을 기여하도록 각도 $\psi_m$ 을 선택하십시오. 모든 곱 $\|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\|$ 이 $c$ 로 같을 때 $\delta$ 의 함수로서 점수가 너비 $d_h$ 사인파 테이블에 대한 :exref:`ex_positional-information-distinct-positions-distinct-codes` 의 점곱 $\mathbf{p}_i^\top \mathbf{p}_{i+\delta}$ 를 평행이동해 $c$ 배 한 것과 같음을 보이십시오.
    1. $d_h = 32$ 이고 오프셋 $\delta = -127, \ldots, 0$ 에 어텐션하는 위치 127의 쿼리를 택합시다. 인자 $1/\sqrt{d_h}$ 을 $c$ 에 흡수시켜 어텐션 로짓이 위 점수와 같다고 둡시다. 오프셋 $-1$ 이 소프트맥스 가중치의 절반을 가져가는 $c$ 값을 구하고 이 오프셋과 가장 치열하게 경쟁하는 오프셋들을 식별하십시오. 오프셋 $-1$ 의 점수와 그 인접 이웃 점수들 사이의 격차를 결정짓는 쌍들은 어느 것입니까?
   :exlabel:`ex_positional-information-offset-preference-rope`

<!--en:317a171f-->
1. [extended] **위치 보간**. ● :numref:`subsec_pos-context-extension` 의 마지막 셀은 추가 훈련 없이 훈련된 RoPE 모델들의 각도를 재스케일링했습니다. 이 문제에서는 그 결과를 분석하고 NTK 인지 스케일링의 밑 변경을 추가한 뒤 미세조정으로 레시피를 완성합니다.
    1. 훈련 오프셋 0부터 127 사이에서 완전한 한 바퀴 회전을 마치는 쌍은 더 긴 오프셋이 만드는 모든 각도를 모듈로 $2\pi$ 기준 $\omega_m/2$ 이내에서 이미 마주쳤음을 보이십시오. $d_h = 32$ 에 대해 재스케일링 전, $128/512$ 균일 재스케일링 후, 주기가 128개 위치를 초과하는 쌍들만 재스케일링한 후 각각에 대해 오프셋 $-1$ 점수와 인접 이웃 점수 사이의 :exref:`ex_positional-information-offset-preference-rope` 격차를 계산하고 이를 셀에서 출력된 문맥 128 혼란도와 연결해 설명하십시오.
    1. 밑 $b' = b\, s^{d_h/(d_h-2)}$ 이 $\omega_0$ 는 그대로 유지하면서 $\omega_{d_h/2-1}$ 을 $s$ 로 나눔을 보이십시오. $s = 4$ 에 대해 `models['rope']`의 `rope_base`를 이 밑으로 설정하고 추가 훈련 없이 128, 256, 512에서 평가하여 셀의 두 재스케일링 방식과 비교하십시오.
    1. 훈련된 `models['rope']`의 복사본에서 각각 출발하여 셀의 두 재스케일링 방식 각각으로 `d2l.WikiText103(batch_size=16, num_steps=512)` 위에서 문맥 512로 몇백 스텝 미세조정하십시오. 128, 256, 512에서 다시 평가하여 비스케일 모델 및 :numref:`subsec_pos-experiment` 실험의 동일 길이 ALiBi 모델과 비교하십시오.
   :exlabel:`ex_positional-information-position-interpolation`

<!--en:b1c6e1ed-->
[토론](https://d2l.discourse.group/t/36771)

<!--en:5b235496-->
위치 정보: 사인파, 학습된 임베딩, RoPE 및 ALiBi<br>**순열 등변성 · 절대 위치 임베딩 · 회전 위치 임베딩(RoPE) · ALiBi 및 NoPE · 길이 외삽**

<!--en:7169724b-->
::: {.slide title="셀프 어텐션만으로는 어순을 구별할 수 없는 이유"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:04bc160b-->
- **순서 불감증:** "*dog bites man*"과 "*man bites dog*"은 같은 세 단어를 담고 있어 마스킹 없는 셀프 어텐션에 통과시키면 위치만 바뀐 동일한 출력 벡터들을 만듭니다.

<!--en:7ffa190c-->
- **길이 외삽 과제:** GPT-2 small 같은 모델은 $1{,}024$ 개 위치 벡터의 고정 조회 테이블을 학습하므로 $1{,}025$ 번째 토큰에는 훈련된 표현이 없습니다.

<!--en:75d51c34-->
- **목표:** 상대 거리를 보존하면서 훈련 문맥 길이 너머로 일반화되는 위치 정보를 주입합니다.

<!--en:5339050d-->
::: {.slide title="정리: 마스킹 없는 셀프 어텐션은 순열 등변입니다"}

<!--en:2eb43f08-->
[순열 대칭성]{.kicker}

<!--en:8d858e88-->
- **순열 등변성:** 임의의 $n \times n$ 순열 행렬 $\boldsymbol{\Pi}$($\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}$)에 대해:
  $$f(\boldsymbol{\Pi}\mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$$

<!--en:4d6468e6-->
- **4단계 작동 원리:** 행별 투영이 $\boldsymbol{\Pi}$ 와 가환이고, 점수가 $\boldsymbol{\Pi}\mathbf{S}\boldsymbol{\Pi}^\top$ 로 변환되며, 행별 소프트맥스가 $\boldsymbol{\Pi}\mathbf{A}\boldsymbol{\Pi}^\top$ 를 보존하고, $\boldsymbol{\Pi}\mathbf{V}$ 를 곱할 때 $\boldsymbol{\Pi}^\top\boldsymbol{\Pi} = \mathbf{I}$ 가 상쇄됩니다.

<!--en:06011a8a-->
- **깊이 불변성:** 마스킹 없는 어텐션 층과 MLP 층을 아무리 깊게 쌓아도 순열 등변성이 유지됩니다.

<!--en:916900c4-->
::: {.slide title="코드로 순열 등변성 검증하기"}

<!--en:7484a6ca-->
[실험적 점검]{.kicker}

<!--en:5b455e43-->
$8$ 개의 무작위 토큰 벡터를 무작위 순열 전후로 $4$-헤드 `MultiHeadAttention` 층에 통과시키면 `float32` 반올림 오차 범위 내에서 동일한 출력이 나옵니다.

<!--en:0a33d6a6-->
단, **인과적 마스크**는 쿼리 $i$ 가 $i + 1$ 개의 선행 토큰을 평균 내므로 위치 벡터 없이도 순열 대칭성을 깨뜨립니다(**NoPE**).

<!--en:be01a357-->
::: {.slide title="절대 위치 임베딩: 학습된 테이블"}

<!--en:542058a6-->
[절대 인코딩]{.kicker}

<!--en:5b60b768-->
- **입력 단에서의 대칭성 파괴:** 각 토큰 $\mathbf{x}_i$ 에 위치 벡터 $\mathbf{p}_i \in \mathbb{R}^d$($\mathbf{P}$ 의 $i$ 번째 행)를 더하면 등변성이 깨집니다.
  $$\boldsymbol{\Pi}\mathbf{X} + \mathbf{P} \neq \boldsymbol{\Pi}(\mathbf{X} + \mathbf{P})$$

<!--en:832853f3-->
- **학습된 위치 테이블(BERT, GPT-2):** $\mathbf{P} \in \mathbb{R}^{L_{\max} \times d}$ 를 자유 매개변수 행렬로 취급합니다.

<!--en:d32a8900-->
- **영그레이디언트 외삽 실패:** 길이 $L = 128$ 에서 훈련하면 행 $128, \ldots, L_{\max}-1$ 은 그레이디언트를 전혀 받지 못해 무작위 잡음으로 남습니다.

<!--en:7107bb2b-->
::: {.slide title="다중 주파수에 걸친 사인파 위치 인코딩"}

<!--en:385c3c56-->
[결정론적 절대 코드]{.kicker}

<!--en:07d2de36-->
- Vaswani et al. (2017)은 기하 간격 주파수 $\omega_m = 10000^{-2m/d}$ 를 갖는 $d/2$ 개의 사인과 코사인으로 $\mathbf{P} \in \mathbb{R}^{n \times d}$ 의 $i$ 번째 행을 채웁니다.
  $$p_{i, 2m} = \sin(i\,\omega_m)$$
  $$p_{i, 2m+1} = \cos(i\,\omega_m)$$

<!--en:a76addc7-->
- **기하 수열 파장:** 주기 $2\pi / \omega_m$ 이 $2\pi \approx 6.28$ 토큰($m = 0$)부터 $2\pi \times 10^4$ 토큰($d = 32$ 의 $m = d/2 - 1$ 에서 약 $35{,}000$)까지 진행합니다.

<!--en:a9bd3a1d-->
::: {.slide title="연속 이진 카운터로서의 사인파"}

<!--en:50843f62-->
[다중 스케일 기하학]{.kicker}

<!--en:5d4fefb7-->
- **연속 이진 카운터:** 이진수에서 최하위 비트는 매 스텝, 그다음 비트는 $2$ 스텝마다, 그다음은 $4$ 스텝마다 교번합니다. 사인파 열 쌍은 단위원 위에서 이를 매끄럽게 수행합니다.

<!--en:ca38b7ce-->
- **오프셋 전용 내적:** 두 사인파 행 사이의 점곱은 오직 상대 오프셋 $\delta$ 에만 의존합니다.
  $$\mathbf{p}_i^\top \mathbf{p}_{i+\delta} = \sum_{m=0}^{d/2-1} \cos(\delta\,\omega_m)$$

<!--en:5769ecc9-->
::: {.slide title="2×2 평면 회전으로서의 위치 이동"}

<!--en:1c761583-->
[삼각함수 이동 항등식]{.kicker}

<!--en:0920a24c-->
- **선형 오프셋 연산자:** 삼각함수 덧셈정리에 의해 $i \mapsto i + \delta$ 이동은 *오직* $\delta$ 에만 의존하는 $2 \times 2$ 회전을 적용합니다.
  $$\begin{bmatrix} \cos(\delta \omega_m) & \sin(\delta \omega_m) \\ -\sin(\delta \omega_m) & \cos(\delta \omega_m) \end{bmatrix} \begin{bmatrix} \sin(i \omega_m) \\ \cos(i \omega_m) \end{bmatrix} = \begin{bmatrix} p_{i+\delta, 2m} \\ p_{i+\delta, 2m+1} \end{bmatrix}$$

<!--en:0a82d622-->
- **$\mathbf{P}$ 내부에 내재된 상대 오프셋:** 모든 주파수 쌍 $m$ 에 대해 $i + \delta$ 의 코드는 $i$ 코드의 고정 선형 회전입니다.

<!--en:b6e30302-->
::: {.slide title="위치 벡터를 덧셈하면 점수가 오염되는 이유"}

<!--en:80cb6803-->
[4항 전개식]{.kicker}

<!--en:e5f0f791-->
- $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$ 에 대해 **$(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\,(\mathbf{x}_j + \mathbf{p}_j)$ 를 전개**하면 네 개의 쌍선형 항이 나옵니다.

<!--en:4883efba-->
- **절대 위치 교차항 결합:** 교차항 $\mathbf{x}_i^\top \mathbf{A}\,\mathbf{p}_j$ 와 $\mathbf{p}_i^\top \mathbf{A}\,\mathbf{x}_j$ 는 토큰 내용을 *절대* 위치 벡터와 직접 결합시켜 $i$ 와 $j$ 가 함께 이동할 때마다 값이 변합니다.

<!--en:5edffb21-->
- **주파수 간 혼합:** $\mathbf{A}$ 가 서로 다른 주파수 쌍을 섞으면 $\mathbf{p}_i^\top \mathbf{A}\,\mathbf{p}_j$ 조차 이동 불변성을 잃습니다.

<!--en:3d021a65-->
::: {.slide title="상대 오프셋 불변성으로부터 RoPE 유도하기"}

<!--en:973e861d-->
[회전 위치 임베딩 (RoPE)]{.kicker}

<!--en:07b02b83-->
$\mathbf{x}_i$ 에 $\mathbf{p}_i$ 를 더하는 대신 **회전 위치 임베딩**(Su et al., 2021)은 모든 내적이 오직 $j - i$ 에만 의존하도록 행렬 $\mathbf{R}_i$ 로 쿼리와 키를 *곱셈적으로* 변환합니다.

<!--en:766f7427-->
- **1. 원점에서의 항등원($i = j = 0$):** $\mathbf{R}_0^\top \mathbf{R}_0 = \mathbf{R}_0$ 이며 최대 랭크 조건으로부터 $\mathbf{R}_0 = \mathbf{I}$ 가 강제됩니다.

<!--en:73702c1b-->
- **2. 직교성($i = j$):** $\mathbf{R}_i^\top \mathbf{R}_i = \mathbf{R}_0 = \mathbf{I}$ 이므로 모든 $\mathbf{R}_i$ 는 쿼리/키 노름을 보존하는 직교 행렬입니다.

<!--en:220abbf2-->
- **3. 군 준동형 사상:** $\mathbf{R}_{-i} = \mathbf{R}_i^\top$ 및 $\mathbf{R}_{i+j} = \mathbf{R}_i \mathbf{R}_j$ 로부터 $\mathbf{R}_i = \mathbf{R}_1^i$(단일 직교 생성원 $\mathbf{R}_1$ 의 거듭제곱이며 $2 \times 2$ 평면 회전으로 분해됨)이 강제됩니다.

<!--en:adbef69c-->
::: {.slide title="RoPE: 블록 대각 2×2 평면 회전"}

<!--en:1f4fdb09-->
[RoPE의 기하학]{.kicker}

<!--en:03977158-->
- $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_h}$ 를 $d_h/2$ 개의 좌표 쌍 $(2m, 2m+1)$ 로 분할하고 $\omega_m = 10000^{-2m/d_h}$ 에 대해 위치 $i$ 의 쌍 $m$ 을 각도 $i\,\omega_m$ 만큼 회전시킵니다.
  $$R(i\omega_m) = \begin{bmatrix} \cos(i\omega_m) & -\sin(i\omega_m) \\ \sin(i\omega_m) & \cos(i\omega_m) \end{bmatrix}$$

<!--en:cdc192dd-->
- **이동 불변성:** 두 위치를 모두 $+3$ 만큼 이동시키면 $\mathbf{q}$ 와 $\mathbf{k}$ 가 똑같은 각도 $3\omega_m$ 만큼 회전하여 사잇각(및 점곱)이 불변으로 남습니다.

<!--en:efdf3e51-->
- **회전하지 않는 값:** 오직 쿼리와 키만 회전시켜 값 벡터의 이동 불변성을 유지합니다.

<!--en:7456c787-->
![RoPE는 각 2차원 특성 쌍을 위치에 비례하는 각도만큼 회전시켜 이동 변환 아래 상대 각도를 보존합니다.](../img/mdl-attention-rope-rotation.svg){.nostretch width=100%}

<!--en:fce52cc3-->
::: {.slide title="RoPE 구현 및 이동 불변성 검증"}

<!--en:8e3495db-->
[코드 및 검증]{.kicker}

<!--en:a2f437e0-->
- `rope`는 짝수(`0::2`)와 홀수(`1::2`) 좌표를 분리하고 `x.dtype`으로 캐스팅된 `float32` 각도로 $2 \times 2$ 회전을 적용한 뒤 쌍들을 다시 교차 배치합니다.

<!--en:60825335-->
- $32$ 개 위치를 모두 $1$, $17$, 또는 $480$ 만큼 이동시킬 때 RoPE 점수는 `float32` 반올림 오차($\sim 10^{-6}$~$10^{-5}$)만큼만 변하는 반면 가산 사인파 점수는 $2.7$ 만큼 변합니다.

<!--en:12c12710-->
::: {.slide title="거리 페널티(ALiBi)와 마스크 전용(NoPE)"}

<!--en:a58c6a2f-->
[대안 기법]{.kicker}

<!--en:97ca71f3-->
- **ALiBi(Press et al., 2022):** 헤드 $h$ 의 소프트맥스 전 인과 점수에서 선형 거리 페널티를 뺍니다.
  $$\mathrm{score}_{ij}^{(h)} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}} - m_h\,(i - j), \quad m_h = 2^{-8h/H}$$

<!--en:f7b00ff2-->
- **다중 지평 기울기:** 가파른 헤드($m_1 = 1/4$)는 국소에 집중하고 완만한 헤드($m_4 = 1/256$)는 넓게 통합합니다.

<!--en:6642e74d-->
- **NoPE(Kazemnejad et al., 2023):** 대칭성을 깨기 위해 오직 (위치 $i$ 에 $i + 1$ 개 키를 노출하는) 인과적 마스크에만 의존합니다.

<!--en:d2cd6ea1-->
::: {.slide title="TinyCharLM의 다섯 가지 위치 인코딩 기법"}

<!--en:d1dbc8f7-->
[실험 아키텍처]{.kicker}

<!--en:02e9aeb1-->
- **벤치마크 모델(`TinyCharLM`):** WikiText-103의 $n = 128$ 에서 훈련된 2-블록 어텐션 전용 바이트 언어 모델($d = 128, H = 4, d_h = 32$, 가중치 공유 출력 헤드).

<!--en:206e2518-->
- **입력 단 기법(`learned`, `sinusoidal`):** `embed(X)` 안에서 위치 벡터를 한 번 더합니다.

<!--en:4bb9935a-->
- **어텐션 층 기법(`rope`, `alibi`, `none`):** 임베딩은 건드리지 않고 모든 블록의 `attend` 호출 안에서 작동합니다.

<!--en:f19504de-->
::: {.slide title="embed, alibi 및 attend 구현하기"}

<!--en:0b473ed6-->
[TinyCharLM 구현]{.kicker}

<!--en:285cd9c6-->
RoPE는 매 블록에서 `q`와 `k`를 회전시키고, ALiBi는 점수에 편향 `-m_h * (i - j)`를 더합니다.

<!--en:aebe575f-->
::: {.slide title="짧게 훈련하고(128) 길게 테스트하기(128, 256, 512)"}

<!--en:4934aaaa-->
[외삽 벤치마크]{.kicker}

<!--en:4e1116ab-->
문맥 길이 $n = 128$ 에서 각 기법의 $3$ 개 시드를 $3{,}000$ AdamW 스텝 훈련한 뒤, $n \in \{128, 256, 512\}$ 윈도로 재묶은 동일한 WikiText-103 바이트들에서 검증 바이트 혼란도를 평가합니다.

<!--en:d504b150-->
::: {.slide title="훈련 범위 내 혼란도 대 범위 밖 혼란도 분석"}

<!--en:de1bc839-->
[외삽이 실패하는 이유]{.kicker}

<!--en:f8f859e3-->
인과적 마스킹 덕분에 전체 윈도 길이와 무관하게 위치 $0 \ldots 127$ 은 동일한 로짓을 계산하므로, $n \in \{256, 512\}$ 에서의 모든 혼란도 상승은 위치 $\ge 128$ 에서 비롯됩니다.

<!--en:0f2a51f8-->
- **범위 내 1위($n = 128$ 에서 $7.3$)이나 $512$ 에서 저하($\approx 27$)되는 RoPE:** 순수 오프셋 회전이 훈련 윈도 안에서 가장 강력한 귀납적 편향을 제공하지만, 오프셋 $> 127$ 에서는 저주파 쌍들이 훈련 중 본 적 없는 각도 구역으로 회전합니다.

<!--en:041727e7-->
- **학습된 임베딩($9.6 \to 20$–$25$) 및 사인파($\approx 9.7 \to \approx 15.5$):** 학습된 임베딩은 미학습 무작위 행 $128 \ldots 511$ 과 마주치고, 사인파 저주파 열은 내용–위치 교차항과 충돌하는 낯선 조합을 취합니다.

<!--en:b7f585cf-->
- **바이트 바이그램 베이스라인($11.6$)에 머무는 NoPE:** 명시적 위치 코드가 없으면 2-블록 어텐션 전용 모델은 거의 전적으로 잔차 스트림의 현재 바이트만으로 예측합니다.

<!--en:7b6c3b50-->
::: {.slide title="함정: 평탄한 혼란도가 곧 장거리 활용을 뜻할까요?"}

<!--en:866a7db4-->
[윈도 너머의 ALiBi 검증]{.kicker}

<!--en:6ba9a296-->
ALiBi의 혼란도는 $n = 128$ 부터 $n = 512$ 까지 $\approx 9.9$ 로 완전히 평평합니다. 과연 ALiBi가 $\ge 128$ 위치 뒤의 바이트에서 유용한 정보를 실제로 추출하는 것일까요, 아니면 단순히 무시하는 것일까요?

<!--en:2fe4c0bc-->
**진단 노트:** 거리 $\ge 128$ 인 모든 키를 하드 마스킹(`WindowedALiBi`)해도 $512$ 에서 ALiBi의 혼란도($9.9$)는 그대로입니다. 가파른 헤드($1, 2$)는 $128$ 너머에 $0.000$ 가중치를 부여하고 완만한 헤드($3, 4$)는 넓은 최신성 평균만 계산합니다. 평탄한 외삽 곡선은 먼 키 때문에 *망가지지 않음*을 보여줄 뿐 먼 키로부터 정보를 *인출함*을 보장하지 않습니다.

<!--en:b42514ca-->
::: {.slide title="RoPE가 깨지는 이유: 빠른 주파수 쌍 대 느린 주파수 쌍"}

<!--en:ef8b95ed-->
[주파수 분해]{.kicker}

<!--en:92dc3930-->
- **6개의 빠른 쌍($m = 0 \ldots 5$, 주기 $\le 112 < 128$):** $128$-바이트 훈련 윈도 안에서 완전한 $2\pi$ 회전을 마치므로 오프셋 $400$ 의 모든 각도도 이미 모듈로 $2\pi$ 로 경험한 각도입니다.

<!--en:e41f760c-->
- **10개의 느린 쌍($m = 6 \ldots 15$, 주기 $199$~$35{,}000 > 128$):** $n = 512$ 에서 본 적 없는 각도 영역으로 회전해 들어가 QK 점곱을 훼손합니다.

<!--en:cdda6d8a-->
- **선택적 저주파 쌍 스케일링:** 빠른 쌍들은 스케일 $1.0$ 으로 유지(국소 바이트 위상 보존)하고 느린 쌍들에만 $128/512 = 0.25$ 를 곱합니다.

<!--en:821a05f7-->
::: {.slide title="느린 쌍 스케일링을 통한 제로샷 문맥 확장"}

<!--en:880d147a-->
[선택적 보간]{.kicker}

<!--en:4e52af0e-->
$6$ 개의 빠른 쌍은 그대로 두고(`scale = 1.0`) $10$ 개의 느린 쌍에만 $128/512 = 0.25$ 를 곱하면 **모델 가중치를 단 하나도 업데이트하지 않고** 길이-$512$ 혼란도를 $\approx 27$ 에서 $\approx 9$ 로 복구합니다.

<!--en:d280c1fc-->
미세조정 없이 모든 쌍을 균일하게 축소(`all pairs`)하면 모든 문맥 길이에서 국소 바이트 해상도가 무너지는 반면(혼란도 $\sim 40\text{--}41$, 바이그램보다 나쁨), 선택적 저주파 쌍 스케일링은 국소 위상을 보존하면서 분포 밖 느린 각도만 압축합니다.

<!--en:62ac33bb-->
::: {.slide title="상용 레시피: YaRN과 NTK 인지 스케일링"}

<!--en:5ab26556-->
[장문맥 LLM 엔지니어링]{.kicker}

<!--en:6fc3f2cc-->
현대 오픈 가중치 언어 모델들은 밀접히 관련된 두 주파수 스케일링 기법을 사용해 RoPE 문맥을 $4\text{K}$/$8\text{K}$ 에서 $128\text{K}+$ 까지 확장합니다.

<!--en:5704506c-->
- **NTK 인지 밑(base) 스케일링:** 문맥 확장 배율 $s = L_{\textrm{new}} / L_{\textrm{train}}$ 에 대해 RoPE 밑 $b = 10000$ 을 $b' = b \cdot s^{d_h / (d_h - 2)}$ 으로 교체합니다.
  - 쌍 $m = 0$ 은 주파수 $\omega_0 = (b')^0 = 1$ 라디안/토큰을 유지합니다(국소 해상도 보존).
  - 가장 느린 쌍 $m = (d_h - 2)/2$ 는 주파수가 $(b'/b)^{(d_h-2)/d_h} = s$ 로 나누어져 $s$ 배 길어진 문맥이 훈련된 각도 호 안에 들어맞습니다.

<!--en:6d49bda8-->
- **YaRN(Yet another RoPE extensioN, Peng et al., 2024):** 고주파는 그대로 유지($\text{scale} = 1$)하고 저주파는 선형 보간($\text{scale} = 1/s$)하며 중간 주파수는 매끄러운 램프로 혼합하고 소프트맥스 온도 스케일을 적용한 뒤 짧게 미세조정합니다.

<!--en:2c379d9a-->
::: {.slide title="개념 점검: 대칭성, RoPE 및 외삽"}

<!--en:929b7671-->
[개념 점검]{.kicker}

<!--en:fbc3c5d2-->
위치 인코딩과 문맥 확장에 대한 이해도를 점검해 보십시오.

<!--en:b47fd322-->
1. **RoPE의 상대 각도:** 쌍 $m = 0$ 은 $\omega_0 = 1\text{ rad/token}$ 으로 회전합니다. 쿼리와 키의 회전 전 쌍-$0$ 벡터가 동일할 때, 쿼리가 $i = 3$ 이고 키가 $j = 5$ 이면 두 쌍-$0$ 벡터 사이의 각도는 얼마입니까? $i = 1{,}003$, $j = 1{,}005$ 일 때는 얼마입니까?

<!--en:0dc7c8f7-->
2. **가산 교차항:** $(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\,(\mathbf{x}_j + \mathbf{p}_j)$ 에서 두 토큰을 모두 $+17$ 위치만큼 이동($i \mapsto i+17$, $j \mapsto j+17$)시키면 어느 항들이 변합니까?

<!--en:463de279-->
3. **NTK 인지 밑 계산:** 밑 $b = 10{,}000$ 에서 NTK 인지 스케일링으로 너비 $d_h = 64$ 인 헤드를 $4\text{K}$ 에서 $16\text{K}$ 토큰($s = 4$)으로 확장할 때 새로운 밑 $b'$ 은 얼마입니까?

<!--en:557b98b6-->
**정답:**

<!--en:2f75b359-->
1. **두 경우 모두 $2\text{ radians}$ 입니다**($(5 - 3)\omega_0 = (1005 - 1003)\omega_0 = 2$). 오직 상대 오프셋 $j - i$ 만이 각도와 점곱에 영향을 줍니다.

<!--en:464c366f-->
2. **내용–위치 교차항** $\mathbf{x}_i^\top\mathbf{A}\mathbf{p}_j$ 와 $\mathbf{p}_i^\top\mathbf{A}\mathbf{x}_j$ 입니다(그리고 $\mathbf{A}$ 가 $2 \times 2$ 스케일드 회전 블록 대각 행렬이 아니라면 $\mathbf{p}_i^\top\mathbf{A}\mathbf{p}_j$ 도 함께 변합니다).

<!--en:88789151-->
3. **$b' = 10{,}000 \times 4^{64/62} \approx 41{,}826$** 이며, 이는 $\omega_0 = 1$ 을 유지하면서 최저 주파수 $\omega_{31}$ 을 $4$ 로 나눕니다.

<!--en:963d3627-->
::: {.slide title="요약: 어텐션에서의 위치 정보"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:037bce8a-->
| 기법 | 주입 규칙 | 상대 오프셋 불변 여부 | 범위 내 PPL ($128$) | 외삽 PPL ($512$) | 주요 강점 및 한계 |

<!--en:771888a7-->
| **NoPE** | 인과적 마스크 $j \le i$ 만 사용 | 해당 없음 | $\approx 11.7$ | $\approx 11.8$ | 오버헤드 0이나 얕은 모델에서 위치 해상도 취약 |

<!--en:037bbfdf-->
| **학습된 임베딩** | $\mathbf{x}_i + \mathbf{p}_i$ (훈련 테이블) | 아니오 | $9.6$ | $20$–$25$ | 범위 내 단순·유연; $\ge L_{\textrm{train}}$ 행은 영그레이디언트 |

<!--en:aa6ceb2c-->
| **사인파** | $\mathbf{x}_i + \mathbf{p}_i/\sqrt{d}$ (고정 사인파) | 아니오 (교차항) | $\approx 9.7$ | $\approx 15.5$ | 무매개변수 카운터; 이동 시 가산 교차항 붕괴 |

<!--en:c5d3ea58-->
| **ALiBi** | $s_{ij} - m_h(i - j)$ | 예 | $\approx 10$ | **$9.9$** | 최신성 편향으로 평탄 외삽; 먼 키 감쇠 |

<!--en:e797bed4-->
| **RoPE** | $(\mathbf{R}_i\mathbf{q}_i)^\top(\mathbf{R}_j\mathbf{k}_j) = \mathbf{q}_i^\top\mathbf{R}_{j-i}\mathbf{k}_j$ | **예 (정확)** | **$7.3$** | $\approx 27 \to \mathbf{\approx 9}^*$ | 범위 내 최고 품질; $*$ 저주파 쌍 / YaRN 스케일링으로 장문맥 복구 |
