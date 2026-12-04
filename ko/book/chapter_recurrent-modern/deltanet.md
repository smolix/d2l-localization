<!--en:a7514c01-->
# Delta 규칙

<!--en:8c450eec-->
:numref:`sec_matrix-state` 의 가산 행렬 메모리는 $\mathbf{S}_{t-1}$ 에 이미 무엇이 들어 있든 그 위에 $\mathbf{v}_t \mathbf{k}_t^\top$ 을 더하여 새 쌍을 저장합니다. 모든 키가 단 한 번씩만 바인딩되는 한 이 방식은 잘 작동합니다. 그러나 실제 텍스트와 코드는 키를 수시로 *재바인딩*(rebind)합니다. 프로그램은 `rate = 0.05`를 할당했다가 나중에 `rate = 0.07`로 갱신하며, 소설 속 인물은 파리에서 로마로 이동합니다. 가산 쓰기 하에서 두 번 기록된 키를 질의하면 이전 값과 새 값의 합이 반환되며, 갱신이 거듭될수록 최신 값은 낡은 값들 아래에 파묻힙니다. 고정 크기 행렬 메모리가 특정 키 아래에 저장된 값을 덮어쓰려면 어떻게 해야 할까요?

<!--en:dbcf1af4-->
해답은 *쓰기 전 읽기*(read before writing)입니다. 메모리가 현재 $\mathbf{k}_t$ 에 대해 예측하는 값($\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$)을 먼저 계산하고, 예측 오차 $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$ 만 기록하는 것입니다. 이 *Delta 규칙*(delta rule) :cite:`Widrow.Hoff.1960,Schlag.Irie.Schmidhuber.2021` 은 순전파 도중 제곱 회상 손실 $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ 에 대해 온라인 경사 하강법 한 스텝을 수행합니다. 아래에서는 Delta 규칙의 사영 기하학을 유도하고, 무작위 키 대 상관된 키에서 재바인딩 이점과 신호 침식(signal erosion) 비용을 모두 측정한 뒤, 청크 단위 삼각 방정식 풀이 :cite:`Yang.Wang.Zhang.ea.2024` 로 평가되는 `GatedDeltaNet` :cite:`Yang.Kautz.Hatamizadeh.2024` 에서 스칼라 감쇠와 결합하고, 시퀀스 메모리를 온라인 회귀 솔버로 바라보는 통합 관점으로 마무리합니다.

<!--en:addf4128-->
## 가산 쓰기

<!--en:eddc9cf6-->
### 두 번 기록된 키

<!--en:a29e2b5a-->
먼저 키가 재바인딩될 때 가산 쓰기가 어떻게 실패하는지 정량화해 봅시다. 단위 키 $\mathbf{k}$ 가 값 $\mathbf{v}^{(1)}, \ldots, \mathbf{v}^{(R)}$ 로 $R$ 번 기록되면 가산 메모리는 이들의 비가중 합을 반환합니다:

<!--en:cff7d725-->
여기에 다른 키들과의 교차 간섭 $\sum_i (\mathbf{k}_i^\top \mathbf{k})\mathbf{v}_i$ 가 더해집니다. 스칼라 감쇠 $a_t \in (0, 1)$ 은 새로운 값에 비해 오래된 값을 감쇠시키기는 하지만 같은 시점에 기록된 *모든* 키를 무차별적으로 감쇠시키므로, 재바인딩된 키의 낡은 값만큼이나 단 한 번 기록된 사실들도 똑같이 빠르게 지워 버립니다(:exref:`ex_dn-decay` 참조).

<!--en:f3e9a211-->
교차 키 간섭으로부터 재바인딩 효과만 분리하기 위해 `overwrite_recall`은 $\mathbb{R}^{64}$ 의 서로 정규직교하는 8개 키를 대상으로, 32-벡터 단위 코드북에서 뽑은 값들로 각 키를 $R \in \{1, 2, 4, 8\}$ 번 기록한 뒤 $\mathbf{S}\mathbf{k}$ 의 최근접 코드북 이웃이 최신 값 $\mathbf{v}^{(R)}$ 과 얼마나 자주 일치하는지 측정합니다.

<!--en:b915f5a8-->
$\mathbb{R}^{64}$ 의 정규직교 키 8개 사이에 간섭이 전혀 없는데도, 가산 회상률은 $R = 1$ 의 $1.00$ 에서 $R = 2$ 의 $0.51$(더해진 두 값 사이의 동전 던지기 수준), $R = 8$ 의 $0.21$ 로 급락합니다(:exref:`ex_dn-order` 참조).

<!--en:8acc7bc5-->
## 그레이디언트 스텝으로서의 쓰기

<!--en:bb340002-->
### Delta 규칙

<!--en:f57461fa-->
다른 방향들은 가능한 한 건드리지 않으면서 $\mathbf{k}_t$ 에 바인딩된 값만 교체하기 위해, 새로 들어온 쌍 $(\mathbf{k}_t, \mathbf{v}_t)$ 에 대한 메모리의 제곱 예측 오차를 측정합니다:

<!--en:1e62642d-->
그리고 스텝 크기(*쓰기 강도*) $\beta_t$ 로 경사 하강법 한 스텝 $\mathbf{S}_t = \mathbf{S}_{t-1} - \beta_t \nabla_{\mathbf{S}} \ell_t(\mathbf{S}_{t-1})$ 을 밟습니다:

<!--en:d9cace69-->
이것이 *Delta 규칙* :cite:`Widrow.Hoff.1960,Schlag.Irie.Schmidhuber.2021` 입니다. 현재 예측값 $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$ 를 읽고 랭크-1 보정항 $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$ 을 더합니다. 이 그레이디언트 스텝은 학습 시와 추론 시 모두 매 토큰의 *순전파 내부에서* 일어난다는 점에 주목하십시오. 단위 키 $\|\mathbf{k}_t\| = 1$ 에 대해 :eqref:`eq_dn-delta` 의 갱신 직후 $\mathbf{k}_t$ 를 질의하면 $\mathbf{S}_t \mathbf{k}_t = (1 - \beta_t)\hat{\mathbf{v}}_t + \beta_t \mathbf{v}_t$ 가 반환되는데, 이는 $\beta_t = 1$ 일 때 완벽한 교체가 되고 $\beta_t \in (0, 1)$ 일 때 볼록 결합이 됩니다. (대조적으로 가산 쓰기 $\mathbf{v}_t \mathbf{k}_t^\top$ 은 포화점이 없는 선형 정렬도 $\mathbf{v}_t^\top \mathbf{S}\mathbf{k}_t$ 에 대한 경사 상승 스텝입니다.)

<!--en:76991b4b-->
### 전이 행렬의 기하학

<!--en:1fe3a9c3-->
:eqref:`eq_dn-delta` 에서 $\mathbf{S}_{t-1}$ 을 묶어 내면 기존 메모리에 적용되는 행렬 전이가 명확히 드러납니다:

<!--en:32eb5d1a-->
단위 키 $\mathbf{k}_t$ 에 대해 대칭 행렬 $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ 는 $\mathbf{k}_t$ 에 직교하는 모든 부분공간을 그대로 고정하고(고윳값 $1$), $\mathbf{k}_t$ 방향만 고윳값 $1 - \beta_t$ 로 스케일링합니다(:numref:`fig_dn-geometry`):

<!--en:a57359f2-->
- $\beta_t = 0$: 항등 변환 (쓰기 없음);

<!--en:1f04d7b4-->
- $\beta_t \in (0, 1)$: $\mathbf{k}_t$ 방향을 따른 부분 수축;

<!--en:fe753b0e-->
- $\beta_t = 1$: 직교 사영 $\mathbf{I} - \mathbf{k}_t \mathbf{k}_t^\top$, 즉 $\mathbf{v}_t \mathbf{k}_t^\top$ 을 기록하기 전에 $\mathbf{k}_t$ 성분을 완전히 소거;

<!--en:e62cd025-->
- $\beta_t = 2$: 하우스홀더 반사(Householder reflection) $\mathbf{I} - 2\mathbf{k}_t \mathbf{k}_t^\top$(고윳값 $-1$), 즉 $\mathbf{k}_t$ 방향의 부호를 반전합니다.

<!--en:c79aec36-->
![단위 키 $\mathbf{k}$ 와 직교 방향이 생성하는 평면 위의 벡터 $\mathbf{s}$ 에 작용하는 전이 $\mathbf{I} - \beta\mathbf{k}\mathbf{k}^\top$. $\mathbf{k}$ 방향 성분에는 $1 - \beta$ 가 곱해져 $\beta = 0$ 일 때 유지되고, $\beta = 0.5$ 일 때 절반으로 줄며, $\beta = 1$ 일 때 제거되고, $\beta = 2$ 일 때 반전됩니다. 직교 성분은 변하지 않습니다.](../img/mdl-modernrnn-delta-geometry.svg)

<!--en:aec4f32b-->
고윳값 $1 - \beta_t\|\mathbf{k}_t\|^2$ 으로부터 두 가지 귀결이 도출됩니다:

<!--en:bcc7b4af-->
1. **단위 노름 키가 불안정성을 방지함:** $\|\mathbf{k}_t\| = 1$ 이고 $\beta_t \in [0, 2]$ 이면 전이 행렬의 모든 고윳값이 $[-1, 1]$ 안에 놓이므로 동차 메모리 상태가 기하급수적으로 폭주하는 일이 결코 없습니다.

<!--en:cbc20745-->
2. **음의 고윳값이 모듈로-2 계수(홀짝성)를 가능케 함:** $\beta_t \in [0, 1]$ 일 때는 모든 전이 고윳값이 음이 아닌 값을 갖는데, 유한 정밀도에서는 이것만으로는 임의의 시퀀스 길이에 걸쳐 홀짝성(parity)을 추적할 수 없습니다 :cite:`Grazzi.Siems.Franke.ea.2025`. $\beta_t$ 를 $2$ 까지 확장하면 세어야 할 토큰마다 저장된 상태를 토글하는 반사 변환(고윳값 $-1$)이 가능해져 임의 길이에서 정확한 홀짝성을 계산할 수 있습니다. :numref:`subsec_dn-state-tracking` 에서는 학습된 층이 이 해법을 실제로 찾아내는지 검증합니다.

<!--en:c0e1690e-->
### 보정의 대가

<!--en:1d613e91-->
정규직교 키들 위에서는 $\beta_t = 1$ 이 다른 어떤 키도 건드리지 않은 채 재바인딩된 키의 낡은 값만 깔끔히 지웁니다. 그렇다면 $n > d_k$ 이거나 키들이 무작위 단위 벡터여서 서로 다른 키 $\mathbf{k}_i$ 와 $\mathbf{k}_t$ 가 0이 아닌 중첩 $\mathbf{k}_t^\top \mathbf{k}_i$ 를 가질 때는 어떤 일이 벌어질까요? 이후 $\mathbf{k}_t$ 방향을 따라 수행되는 매 Delta 스텝은 $\mathbf{v}_i \mathbf{k}_i^\top$ 의 $\mathbf{k}_t$ 성분을 사영해 덜어내므로, 키 $i$ 에 저장된 신호를 스텝당 $1 - (\mathbf{k}_t^\top \mathbf{k}_i)^2 \approx 1 - 1/d_k$ 배씩 줄입니다. 따라서 $m$ 번의 후속 쓰기가 지나면 예전 쌍 신호의 $(1 - 1/d_k)^m \approx e^{-m/d_k}$ 만 살아남습니다.

<!--en:7e6fe857-->
표적 소거가 언제 도움이 되고 언제 해가 되는지 확인하기 위해, `delta_rule(beta)`는 온라인 Delta 쓰기를 구현하고 `correction_cost`는 너비 $d = 64$ 에서 여러 쓰기 라운드와 키 상관관계에 걸쳐 제곱 읽기 오차와 최근접 이웃 회상률을 모두 측정합니다:

<!--en:1441e30b-->
네 가지 메모리 규칙(`additive`, `delta, β = 1`, `delta, β = 0.5`, 그리고 `np.linalg.lstsq`로 모든 쌍에 대한 $\sum_{s} \|\mathbf{S}\mathbf{k}_s - \mathbf{v}_s\|^2$ 을 동시에 최소화하는 오프라인 `least squares`)을 세 가지 영역에서 비교합니다. (1) 각각 4번씩 기록되는 8개의 정규직교 키, (2) 한 번씩 기록되는 $n \in \{32, 64, 128, 256\}$ 개의 독립 무작위 단위 키, (3) 한 번씩 기록되는 64개의 상관된 키($\rho = 0.5$)입니다:

<!--en:d27535cd-->
표는 온라인 사영의 트레이드오프를 선명하게 보여 줍니다:

<!--en:9033da41-->
- **재바인딩 (`8 orthonormal keys, 4 writes`):** `delta`는 $\beta = 1$ 과 $\beta = 0.5$ 모두에서 $1.00$ 회상률(제곱 오차 $0.00$ 및 $0.33$)을 달성하는 반면, `additive`와 비가중 `least squares`는 각 키에 바인딩된 4개의 값을 모두 평균 내어 $0.28$ 에 그칩니다.

<!--en:359c6209-->
- **상관된 키 (`64 keys, ρ = 0.5`):** 모든 키가 공통 방향을 공유하므로 `additive`는 모든 값을 그 공유 성분에 겹겹이 쌓아 올리는(제곱 오차 $5.82$, 회상률 $0.54$) 반면, `delta`는 기록하기 전에 공유 방향을 따른 예측값을 빼 줍니다($\beta = 1$ 에서 회상률 $0.77$, $\beta = 0.5$ 에서 $0.89$).

<!--en:ed75b2fa-->
- **과밀한 독립 키 (`128 keys`, `256 keys`):** 여기서는 `delta, β = 1`이 `additive`보다 제곱 오차는 더 낮은데도($n = 128$ 에서 $1.06$ 대 $1.99$), 최근접 이웃 회상률은 *오히려 더 낮습니다*($0.53$ 대 $0.96$). 왜 그럴까요? 오래된 판독값을 $\mathbf{0}$ 쪽으로 수축시키면 제곱 오차는 $\|\mathbf{0} - \mathbf{v}_j\|^2 = 1$ 근처로 낮아지지만 후반 쌍들에 비해 초반 쌍들의 신호가 침식되기 때문입니다. 더 완만한 스텝 $\beta = 0.5$ 를 사용하면 더 낮은 제곱 오차($0.67$)와 훨씬 높은 회상률($0.82$)을 동시에 회복하며, 이는 신경망이 재바인딩 키를 덮어쓸 때는 $\beta_t \approx 1$ 을, 사실들을 누적할 때는 더 작은 $\beta_t$ 를 쓸 수 있도록 $\beta_t$ 를 입력 의존적 게이트로 만들어야 할 동기를 제공합니다.

<!--en:e86329ae-->
## 게이트형 DeltaNet

<!--en:8fbf6ef5-->
### 감쇠와 보정

<!--en:dfe58852-->
Delta 규칙은 현재 키 $\mathbf{k}_t$ 방향을 따라서만 $\mathbf{S}_{t-1}$ 을 수정하므로, 최근 키들과 직교하는 방향들은 스스로 감쇠하지 않습니다. *게이트형 DeltaNet*(Gated DeltaNet) :cite:`Yang.Kautz.Hatamizadeh.2024` 은 (전역 망각을 위한) 입력 의존적 스칼라 감쇠 $a_t \in (0, 1)$ 을 (표적 키 덮어쓰기를 위한) Delta 규칙의 랭크-1 방향성 갱신과 결합합니다:

<!--en:5e0c0ee7-->
두 게이트는 서로 다른 역할을 맡으며, 두 값의 조합을 통해 층은 새로 들어온 쌍을 세 가지 방식으로 처리할 수 있습니다(:numref:`fig_dn-gate-modes`). $a_t$ 가 0에 가까우면 층은 지금까지 저장한 모든 내용을 비우고 새 쌍만 남기는데, 이는 화제가 바뀔 때 적절한 반응입니다. $a_t \approx 1$ 이고 $\beta_t = 1$ 이면 앞선 재바인딩 시험에서처럼 직교하는 키들은 그대로 둔 채 현재 키 아래의 값만 교체합니다. $a_t \approx 1$ 이고 $\beta_t$ 가 작으면 판독값을 새 값 쪽으로 일부만 이동시켜, 유사한 키들로 여러 번 기록된 값들이 마지막 값 하나로 덮어써지는 대신 자연스럽게 평균화되도록 합니다.

<!--en:ea903058-->
![세 가지 게이트 설정 하에서 $2 \times 2$ 메모리에 작용하는 게이트형 DeltaNet의 한 스텝. 화살표는 스텝 전(점선)과 후(실선)에 현재 키 $\mathbf{k}_t$ 방향(파란색) 및 직교 키 방향(보라색)을 따라 읽은 값입니다. 0에 가까운 감쇠 $a_t$ 는 메모리를 비워 새 쌍만 남깁니다. $a_t \approx 1$ 일 때 쓰기 강도 $\beta_t = 1$ 은 다른 키는 건드리지 않고 $\mathbf{k}_t$ 아래의 값을 $\mathbf{v}_t$ 로 교체하며, 작은 $\beta_t$ 는 판독값을 $\mathbf{v}_t$ 쪽으로 일부만 이동시킵니다.](../img/mdl-modernrnn-gated-delta-modes.svg)

<!--en:5dbd7fcc-->
### 청크 단위 연산

<!--en:1e26dab2-->
전이 $a_t(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)$ 가 스칼라가 아니라 $d_k \times d_k$ 행렬이므로, 순진한 토큰 단위 스캔은 $O(T d_k^3)$ 비용으로 $d_k \times d_k$ 행렬들을 곱해야 합니다. :citet:`Yang.Wang.Zhang.ea.2024` 의 연구는 *WY 표현*(WY representation)을 사용해 크기 $m$ 인 청크 단위로 :eqref:`eq_dn-gated` 의 점화식을 평가하는 방법을 보였습니다. *유효 보정 값* $\mathbf{u}_t = \beta_t(\mathbf{v}_t - a_t \mathbf{S}_{t-1}\mathbf{k}_t)$ 를 도입해 :eqref:`eq_dn-gated` 의 식을 가산 감쇠 갱신 $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{u}_t \mathbf{k}_t^\top$ 으로 다시 써 봅시다. 초기 상태 $\mathbf{S}_0$ 에서 출발하는 길이 $m$ 인 청크 내부에서 $a_t \mathbf{S}_{t-1}\mathbf{k}_t = \gamma_t \mathbf{S}_0 \mathbf{k}_t + \sum_{s < t} L_{ts}(\mathbf{k}_s^\top \mathbf{k}_t)\mathbf{u}_s$($L_{ts} = \prod_{r=s+1}^t a_r$, $\gamma_t = \prod_{r=1}^t a_r$)를 전개하면 청크의 보정 값 $\mathbf{u}_1, \ldots, \mathbf{u}_m$ 에 대한 순하삼각(strictly lower-triangular) $m \times m$ 선형계를 얻습니다:

<!--en:03c87c24-->
우변이 $\mathbf{S}_0$ 에 대해 아핀 형태이므로 `delta_rule_writes`는 두 우변에 대해 단위 하삼각 $m \times m$ 선형계 $\mathbf{M} = \mathbf{I} + \textrm{diag}(\boldsymbol{\beta})\,\textrm{tril}_{-1}(\mathbf{L} \odot \mathbf{K}\mathbf{K}^\top)$ 을 모든 청크와 헤드에서 병렬로 풀어 $\mathbf{W} = \mathbf{M}^{-1}(\boldsymbol{\beta} \odot \mathbf{V})$ 와 $\mathbf{Z} = \mathbf{M}^{-1}((\boldsymbol{\beta} \odot \boldsymbol{\gamma}) \odot \mathbf{K})$ 를 구해 두고, $\mathbf{S}_0$ 이 알려지는 즉시 $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ 을 계산합니다.

<!--en:38c5a861-->
청크 끝 상태 $\mathbf{S}_m = \gamma_m \mathbf{S}_0 + \mathbf{U}^\top \mathbf{D}\mathbf{K}$(여기서 $\mathbf{D}$ 는 청크 끝까지의 감쇠들로 이루어진 대각 행렬)에 $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ 을 대입하면 $T / m$ 개의 청크에 걸친 청크 전이가 아핀 행렬 점화식으로 표현됩니다:

<!--en:82ede4ce-->
$T / m$ 개의 청크에 걸쳐 $(\mathbf{A}, \mathbf{W}^\top \mathbf{D}\mathbf{K})$ 를 스캔하는 비용은 $(T/m) d_k^3$ 연산에 불과하며($m \approx d_k$ 일 때 청크 내부의 $O(T d_k^2)$ 행렬 곱과 같은 수준), 그 직후 $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ 과 모든 출력 $\mathbf{Y}$ 가 단 한 번의 배치 행렬 곱으로 계산됩니다.

<!--en:90e5770f-->
`chunked_delta_rule`을 검증하기 위해 먼저 토큰별 순차 기준 구현인 `delta_rule_recurrent`를 작성합니다:

<!--en:1e07fc2a-->
이제 단위 정규화된 키를 가진 길이 $T = 256$ 의 무작위 시퀀스에서 청크 크기 $m \in \{16, 64\}$ 인 `chunked_delta_rule`을 `delta_rule_recurrent`와 비교합니다:

<!--en:1a831ded-->
청크 알고리즘은 상대 오차 $\sim 10^{-7}$ 범위 내에서 토큰 단위 순환과 일치합니다.

<!--en:2cdc020d-->
### 층 구조

<!--en:f9495a07-->
`GatedDeltaNet`은 `d2l.GatedLinearAttention`(:numref:`sec_matrix-state`)을 상속하여 쓰기 강도 투영 `W_beta`(헤드당 $\beta_{t,h} = \sigma(\mathbf{w}_{\beta,h}^\top \mathbf{x}_t + b_{\beta,h}) \in (0, 1)$) 하나만 추가하고 `chunked_delta_rule`을 호출하도록 `memory`를 오버라이드합니다. 나머지 모든 구성 요소(너비-4 인과적 합성곱, $\ell_2$-정규화된 쿼리 및 키, 헤드별 스칼라 감쇠, RMS 헤드 정규화, SiLU 출력 게이트)는 동일합니다.

<!--en:08491a83-->
### 재바인딩

<!--en:b55ef495-->
학습된 `GatedDeltaNet` 층은 `GatedLinearAttention`이 고전하는 재바인딩 키를 덮어쓸 수 있을까요? 128개 중에서 뽑은 16개 키와 16개 중에서 뽑은 값으로 이루어진 `d2l.associative_recall`에서 16개 키 중 8개가 초기 바인딩 직후 불과 2번의 쓰기 뒤에 새 값으로 재바인딩되는 설정(`num_rebound=8, gap=2`)으로 단일 블록 `SeqLM`($d = 64$, 차원 16인 헤드 4개, 초기 감쇠 시간 스케일 $[256, 2048]$)을 시험합니다. 간격을 짧게 유지하면 두 바인딩의 생성 시점이 거의 같아지므로, 전역 연식 기반 감쇠만으로는 한 번만 기록된 키들까지 함께 잊어버리지 않고서는 낡은 값과 새 값을 분리하기 어렵습니다. (2블록 가산 모델은 깊이를 가로질러 Delta 스텝 하나를 근사할 수 있으므로 단일 블록을 사용합니다. :exref:`ex_dn-rebinding` 참조.)

<!--en:5a3d9dae-->
재바인딩된 키(`rebound`)의 정확도를 한 번만 기록된 키(`~rebound`)와 분리하는 `recall_by_kind`를 사용하여 16-쌍 재바인딩 과제에서 `GatedLinearAttention`과 `GatedDeltaNet`을 각각 두 시드씩 학습합니다:

<!--en:f35b0ad3-->
260개 매개변수의 `W_beta` 헤드를 추가하는 것만으로 재바인딩 키 회상률이 약 $0.9$(`gated linear attention`)에서 $0.96$ 이상(`Gated DeltaNet`)으로 높아져, 한 번만 기록된 키들과의 격차가 약 $2$ 퍼센트 포인트 이내로 좁혀집니다.

<!--en:7df486a6-->
### 상태 추적

<!--en:74e16226-->
지금까지의 모든 실험은 메모리에게 무언가를 저장했다가 나중에 돌려달라고 요구했습니다. 이와는 다른 요구가 바로 매 토큰마다 바뀔 수 있는 상태를 *추적*(track)하는 일입니다. 여러 번 컵을 맞바꾼 뒤 어느 컵 아래에 공이 숨겨져 있는지, 따옴표가 열려 있는지, 혹은 가장 단순한 예로 지금까지 읽은 1의 개수가 홀수인지 짝수인지를 추적하는 문제입니다. 홀짝성(parity)에는 단 1비트의 상태만 필요합니다. 1은 상태를 뒤집고 0은 그대로 둡니다. 무언가를 오랫동안 보관할 필요는 없지만 단 하나의 비트도 건너뛰어서는 안 되는데, 비트 하나만 놓쳐도 그 뒤의 모든 답이 틀리기 때문입니다.

<!--en:5c22d934-->
GRU는 프로그램이 하듯 이 과제를 풀어냅니다. 게이트가 이전 상태 $\mathbf{h}_{t-1}$ 을 볼 수 있으므로 한 스텝만으로 "입력이 1이면 뒤집어라"를 계산할 수 있습니다. 이 장의 선형 점화식들은 병렬 학습을 얻는 대가로 이를 포기하여 감쇠와 쓰기가 오직 입력에만 의존합니다(:numref:`sec_linear-recurrence`). 이러한 점화식이 저장된 비트를 뒤집으려면 상태의 한 좌표에 음수를 곱해야 하지만, minGRU의 감쇠 $\mathbf{z}_t \in (0, 1)$ 은 좌표를 수축시킬 수 있을 뿐 부호를 바꿀 수는 없습니다. 쓰기 강도가 시그모이드인 한 Delta 규칙 역시 같은 제약을 받는데, :eqref:`eq_dn-transition` 의 전이가 키 방향을 따라 고윳값 $1 - \beta_t \in (0, 1)$ 을 갖기 때문입니다. 반면 $\beta_t \in (0, 2)$ 이면 고윳값이 $-1$ 에 도달할 수 있습니다. 매 1마다 하나의 고정 키 $\mathbf{k}$ 아래에 $\beta_t = 2$ 로 값 $\mathbf{v}$ 를 쓰고 0에서는 아무것도 쓰지 않는 층은 매 1마다 판독값을 $\mathbf{S}_t\mathbf{k} = 2\mathbf{v} - \mathbf{S}_{t-1}\mathbf{k}$ 로 바꿉니다. 빈 메모리에서 시작하면 판독값이 $2\mathbf{v}$ 와 $\mathbf{0}$ 사이를 번갈아 오가며, 이것이 곧 홀짝성입니다.

<!--en:1841b126-->
해법의 구성은 존재하지만 과연 학습이 이를 찾아낼까요? :citet:`Grazzi.Siems.Franke.ea.2025` 의 연구에서 이 과제에 사용한 깊이인 2블록, 너비 64의 `d2l.SeqLM`을 64비트 무작위 문자열에서 매 스텝 지금까지의 비트 홀짝성을 출력하도록 학습합니다. 그런 다음 규칙 자체를 학습한 모델과 학습 길이만 외운 모델을 구분하기 위해 256비트 문자열에서 테스트합니다. 네 가지 믹서가 경쟁합니다. GRU, minGRU, `GatedDeltaNet`, 그리고 쓰기 강도의 시그모이드를 두 배로 키운 것 외에는 동일한 층인 `GatedDeltaNetReflect`입니다. 앞선 논거가 맞다면 GRU와 $\beta_t \in (0, 2)$ 인 층은 학습 길이를 넘어선 위치들을 포함해 모든 위치에서 정답을 맞혀야 하는 반면, minGRU와 시그모이드 Delta 규칙은 실패하여 학습 때 본 문자열보다 길어지는 순간 무작위 추측 수준인 $0.5$ 로 떨어져야 합니다.

<!--en:504dc123-->
각 믹서를 두 번씩 학습하고 학습 때 본 길이인 위치 1–64와 위치 65–256에서의 정확도를 보고합니다:

<!--en:89905f1c-->
GRU는 두 실행 모두에서 학습 길이와 그 너머의 모든 위치에서 정확히 맞힙니다. 반면 minGRU와 시그모이드 Delta 규칙은 그렇지 못합니다. 첫 64개 위치에서는 무작위 수준보다 높아 minGRU가 $0.5$ 보다 약간 위, 게이트형 DeltaNet이 약 $0.75$~$0.8$ 에 자리하지만 두 모델 모두 규칙을 학습하지는 못했습니다. 위치 64를 넘어가면 둘 다 동전 던지기 수준인 $0.50$ 으로 답합니다. 쓰기 강도를 두 배로 키우면 상황이 완전히 달라집니다. `GatedDeltaNetReflect`는 학습 길이에서 $1.00$ 에 도달하고 256비트까지 그 정확도를 그대로 유지합니다. 이는 운 좋은 두 번의 실행이 아니라 전형적인 결과입니다. 추가로 약 50번을 더 실행해 보아도 단 한 번을 제외한 모든 실행이 이처럼 일반화되었고, 예외였던 한 번도 위치 64 이후에서 약 $0.9$ 를 기록했습니다. 따라서 선형성 자체가 장애물은 아닙니다. 선형 점화식들이 포기한 것은 상태에 의존하는 갱신이며, 그럼에도 행렬 메모리가 상태를 추적할 수 있는지 여부는 전이 행렬 고윳값의 범위가 결정합니다. minGRU에는 음의 고윳값도, 상태를 들여다보는 게이트도 없습니다. 두 번째 블록도 그 빠진 부호를 보충해 주지 못하므로 모델은 실패합니다.

<!--en:c4603589-->
다만 이 반사 변환은 미묘합니다. 두 배로 키운 시그모이드는 $\beta_t = 2$ 에 점근할 뿐이어서 매번 뒤집을 때마다 저장된 비트가 조금씩 줄어들며, 2에 충분히 다가가지 못한 채 멈춘 실행은 긴 문자열에서 정확도를 잃습니다(:exref:`ex_dn-parity` 참조). 여러 개의 컵이 맞바뀌는 과정을 따라가는 것처럼 더 어려운 상태 추적에는 토큰당 한 번 이상의 반사 변환이 필요합니다.

<!--en:31afd808-->
## 회귀로서의 메모리

<!--en:e4d09b7e-->
한 걸음 물러서서 바라보면, 이 장의 모든 행렬 메모리는 물론 소프트맥스 어텐션까지도 시퀀스를 읽어 나가는 동안 실시간으로 키 $\mathbf{K}_t \in \mathbb{R}^{t \times d_k}$ 에서 값 $\mathbf{V}_t \in \mathbb{R}^{t \times d_v}$ 로의 회귀 예측기를 적합시키는 과정으로 이해할 수 있습니다 :cite:`Wang.Shi.Fox.2025`. $\sum_{s \le t} \|\mathbf{S}\mathbf{k}_s - \mathbf{v}_s\|^2$ 의 정확한 선형 최소제곱 최소화점(minimizer)은 다음과 같습니다:

<!--en:4251c516-->
여기서 $t < d_k$ 일 때는 $(\mathbf{K}_t^\top \mathbf{K}_t)^{-1}$ 을 유사역행렬(pseudoinverse)로 대체합니다. :eqref:`eq_dn-least-squares` 의 두 인자를 살펴봅시다(:numref:`tab_dn-regression`):

<!--en:7943d2dd-->
- **선형 어텐션**은 겹치는 키들의 상관관계를 제거해 주는 그람 역행렬 $(\mathbf{K}_t^\top \mathbf{K}_t)^{-1}$ 을 생략하고 첫 번째 인자인 비정규화 교차 모멘트 $\mathbf{V}_t^\top \mathbf{K}_t = \sum_{s \le t} \mathbf{v}_s \mathbf{k}_s^\top$ 만 유지합니다.

<!--en:af53bcef-->
- **Delta 규칙**은 :eqref:`eq_dn-least-squares` 의 해를 향해 토큰당 한 번의 온라인 확률적 그레이디언트 스텝을 밟으며, **게이트형 DeltaNet**은 매 스텝 전에 가중치 감쇠($a_t < 1$)를 추가합니다. 명시적 경사 스텝을 근접 암묵적 스텝 $\arg\min_{\mathbf{S}} \frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ 으로 바꾸면 Longhorn :cite:`Liu.Wang.Wu.ea.2024` 의 정규화된 스텝 크기 $\beta_t / (1 + \beta_t\|\mathbf{k}_t\|^2)$ 을 얻고(:exref:`ex_dn-implicit` 참조), $(\mathbf{K}_t^\top \mathbf{K}_t + \lambda\mathbf{I})^{-1}$ 을 명시적으로 함께 유지하면 재귀 최소제곱법이 됩니다(:exref:`ex_dn-rls` 참조).

<!--en:83f55fe6-->
- **소프트맥스 어텐션**은 $O(t)$ KV 캐시 비용을 감수하고 매개변수 압축을 피한 채 저장된 모든 쌍에 대해 질의 시점에 *비모수적* Nadaraya–Watson 커널 회귀(:numref:`sec_attention-pooling`)를 수행합니다.

<!--en:ab92c337-->
정확한 최소제곱 적합 역시 한 번에 한 쌍씩 최신 상태로 갱신할 수 있습니다. 새로운 쌍 하나는 $\mathbf{K}_t^\top \mathbf{K}_t$ 를 랭크-1 항 $\mathbf{k}_t\mathbf{k}_t^\top$ 만큼만 변화시키므로, Sherman–Morrison 공식(:numref:`subsec_mdl-block-matrices`)을 쓰면 새로운 행렬 역연산 없이 역행렬을 갱신할 수 있습니다. 이것이 재귀 최소제곱법(recursive least squares)이며, 메모리 옆에 크기 $d_k \times d_k$ 인 두 번째 상태를 추가로 유지합니다(:exref:`ex_dn-rls` 참조).

<!--en:c87f7ae0-->
:지금까지 읽은 쌍들에 대한 회귀로서의 메모리 비교.

<!--en:99d76f8d-->
| 메모리 | 적합 대상 | 방식 | 상태 |

<!--en:e898c6e8-->
| 소프트맥스 어텐션 | 모든 값의 커널 가중 평균 | 질의 시점에 계산 | 모든 쌍 |

<!--en:496a3722-->
| 선형 어텐션 | 키 보정을 생략한 최소제곱 $\mathbf{V}^\top\mathbf{K}$ | 쌍당 덧셈 한 번 | $d_v \times d_k$ |

<!--en:bb77d212-->
| 게이트형 선형 어텐션 | 위와 동일하되 최근 쌍에 가중 | 쌍당 덧셈 한 번 | $d_v \times d_k$ |

<!--en:1e980258-->
| Delta 규칙 | 최소제곱 근사 해 | 쌍당 그레이디언트 스텝 한 번 | $d_v \times d_k$ |

<!--en:c5cb210f-->
| 게이트형 DeltaNet | 가중치 감쇠가 있는 최소제곱 근사 해 | 쌍당 그레이디언트 스텝 한 번 | $d_v \times d_k$ |

<!--en:de31b8ab-->
이 모든 아키텍처에서 학습은 두 가지 시간 스케일로 작동합니다. 상태 $\mathbf{S}_t$ 의 *빠른 가중치*(fast weights)는 순전파 도중 현재 컨텍스트의 키–값 연상 관계를 적합시키고, 신경망의 *느린 가중치*(slow weights, $\mathbf{W}_{qkv}, \mathbf{W}_a, \mathbf{W}_\beta, \ldots$)는 그 온라인 적합이 효과적으로 이루어지도록 키, 값, 쿼리, 스텝 크기를 만들어 내기 위해 시퀀스 전반에 걸쳐 역전파로 학습됩니다. 그러나 아무리 최적의 쓰기 규칙을 갖추더라도 $d_v \times d_k$ 행렬은 유한한 랭크와 유한한 비트 용량을 갖습니다. :numref:`sec_hybrids` 에서는 그 엄격한 한계를 측정하고 소수의 전체 어텐션 층을 교차 배치해 이를 어떻게 해소하는지 보입니다.

<!--en:30ac03ff-->
## 요약

<!--en:644547ce-->
가산 행렬 메모리는 동일한 키에 대한 모든 쓰기를 중첩하므로 재바인딩된 키를 질의하면 이전 값과 새 값의 합을 반환합니다. Delta 규칙은 기록하기 전에 현재 예측값 $\mathbf{S}_{t-1}\mathbf{k}_t$ 를 먼저 읽고 오차 보정항 $\beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ 만 더하는데, 이는 $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ 에 대한 온라인 경사 하강법 한 스텝으로서 전이 행렬 $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ 가 $\mathbf{k}_t$ 방향을 따라 메모리를 선택적으로 수축시킵니다. 표적 소거는 키가 재바인딩되거나 서로 상관되어 있을 때마다 가산 쓰기를 능가하지만, 많은 무작위 키가 겹칠 때 공격적인 소거($\beta_t = 1$)는 초반 신호를 침식할 수 있습니다. `GatedDeltaNet`은 입력 의존적 쓰기 강도 $\beta_t$ 를 스칼라 헤드 감쇠 $a_t$ 와 결합하고 하삼각 방정식 풀이(`delta_rule_writes`) 및 청크 수준 스캔(`chunked_delta_rule`)을 통해 병렬 청크 단위로 점화식을 평가하여 연상 회상에서 재바인딩된 키들을 신뢰성 있게 복원합니다.

<!--en:2294243a-->
## 연습 문제

<!--en:abdd1c3b-->
1. **쓰기 순서 무관성**. 일련의 쓰기 이후 가산 메모리가 쓰기 순서에 의존하지 않음을 보이십시오. 이로부터 아무리 교묘한 판독 규칙을 쓰더라도 가산 메모리만으로는 하나의 키 아래에 기록된 $R$ 개의 값 중 최신 값을 복원할 수 없음을 추론하고, $R$ 개의 값이 서로 다를 때 최선의 규칙이 달성하는 회상률을 계산하십시오. 코드북 크기가 32개 값에서 1,024개 값으로 커지면 8번 쓰기 후의 실측 회상률은 어떻게 변하며 그 이유는 무엇입니까?
   :exlabel:`ex_dn-order`

<!--en:00fc44cb-->
1. [code] **보정 대신 감쇠 사용하기**. `overwrite_recall`의 가산 쓰기에 상수 감쇠 $\mathbf{S} \leftarrow a\mathbf{S} + \mathbf{v}\mathbf{k}^\top$ 을 부여하십시오.
    1. $R = 2, 4, 8$ 에 대해 최신 값이 최소 95% 이상의 비율로 회상되는 가장 큰 감쇠 $a$ 를 찾으십시오. 왜 이 답은 같은 키의 두 쓰기 사이에 몇 번의 쓰기가 끼어 있는지에 따라 달라지며, 이 시험에서는 왜 더 작은 감쇠가 결코 성능을 해치지 않습니까?
    1. 이제 정규직교 키들을 너비 64의 무작위 단위 키 16개로 교체하십시오. 그중 8개는 앞과 같이 $R$ 번 다시 기록하고 나머지 8개는 맨 처음에 한 번만 기록한 뒤 마지막에 두 종류의 키 회상률을 모두 측정하십시오. 어떤 쓰기 규칙이 두 종류의 키를 모두 만족시킵니까?
   :exlabel:`ex_dn-decay`

<!--en:e3c84f91-->
1. **암묵적 스텝**. $\tfrac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 + \tfrac{\beta}{2}\|\mathbf{S}\mathbf{k} - \mathbf{v}\|^2$ 의 최소화점이 $\mathbf{S}_{t-1} - \frac{\beta}{1 + \beta\|\mathbf{k}\|^2} (\mathbf{S}_{t-1}\mathbf{k} - \mathbf{v})\mathbf{k}^\top$ 임을 보이십시오. (힌트: 그레이디언트를 0으로 두고 결과 식에 $\mathbf{k}$ 를 곱해 $\mathbf{S}\mathbf{k}$ 를 먼저 구하십시오.) 해당 전이 행렬의 고윳값들을 구하고, $\beta \to \infty$ 극한에서만 이 스텝이 새 쌍을 정확히 회상함을 보이십시오.
   :exlabel:`ex_dn-implicit`

<!--en:8eea3d19-->
1. [code] **재귀 최소제곱법**. $\lambda \to 0$ 일 때 :eqref:`eq_dn-least-squares` 의 해에 수렴하는 정칙화된(regularized) 최소제곱 적합은 메모리가 $\mathbf{P}_t = (\mathbf{K}_t^\top \mathbf{K}_t + \lambda\mathbf{I})^{-1}$ 도 함께 보관하면 한 번에 한 쌍씩 갱신할 수 있습니다.
    1. :numref:`subsec_mdl-block-matrices` 의 Sherman–Morrison 공식을 사용해 새 쌍 하나가 들어온 뒤의 $\mathbf{P}_t$ 및 $\mathbf{S}_t$ 갱신식을 유도하고, $\mathbf{S}_t$ 의 갱신이 $\mathbf{k}_t$ 대신 $\mathbf{P}_t\mathbf{k}_t$ 방향을 따라 기록하는 Delta 규칙임을 보이십시오. Delta 규칙의 $d_v d_k$ 개와 비교해 이제 상태는 몇 개의 숫자를 보유합니까?
    1. 이를 구현하고 덮어쓰기 시험에서 Delta 규칙과 비교하십시오. 모든 쌍에 대한 최적 적합인 재귀 최소제곱법이 최신 값을 제대로 회상하지 못하는 이유는 무엇이며, 무엇을 추가하면 이를 해결할 수 있습니까?
   :exlabel:`ex_dn-rls`

<!--en:78302446-->
1. [code] **홀짝성**. ● `GatedDeltaNet`의 쓰기 강도는 시그모이드이므로 키 방향 전이 고윳값 $1 - \beta_t$ 는 $(0, 1)$ 안에 놓입니다. $\sigma(\cdot)$ 대신 $2\sigma(\cdot)$ 를 쓰면 $(-1, 1)$ 안에 놓입니다.
    1. 그렇더라도 학습된 층은 $\beta_t = 2$ 에 점근할 뿐입니다. :numref:`subsec_dn-state-tracking` 의 홀짝성 구성에서 세어야 할 매 토큰마다 $\beta = 2 - \epsilon$ 이라 두고, 세어야 할 토큰 $n$ 개가 지난 뒤 판독값이 $\big(1 - (\epsilon - 1)^n\big)\mathbf{v}$ 가 됨을 보이십시오. 홀수 번 등장한 뒤와 짝수 번 등장한 뒤의 판독값 차이는 얼마나 빠르게 줄어듭니까? $\epsilon = 0.01$ 일 때 세어야 할 토큰이 몇 개 지나면 그 차이가 $\|\mathbf{v}\|$ 의 1% 미만이 되며, 이는 유한 정밀도 판독에 대해 무엇을 뜻합니까?
    1. :numref:`subsec_dn-state-tracking` 에서는 학습 길이의 네 배에서 모델들을 테스트했습니다. `Gated DeltaNet, 2σ`를 다시 학습하고 1,024비트 및 4,096비트 문자열에서 테스트하십시오. 어느 길이에서 정확도가 떨어지기 시작하며, 그 길이는 첫 번째 소문항의 답과 부합합니까?
   :exlabel:`ex_dn-parity`

<!--en:23506d47-->
1. [code] **재바인딩에 이르는 다른 경로들**. 본문의 재바인딩 실험은 오직 쓰기 규칙만이 값을 보정할 수 있도록 세 가지 선택을 고정했습니다. 이를 하나씩 완화하고 각 결과를 설명하십시오.
    1. 모든 $a_t = 1$ 이 되도록 게이트형 선형 어텐션의 `decays` 메서드($\log a_t$ 를 반환함)를 오버라이드해 같은 형상의 0 텐서를 반환하게 만들어 감쇠를 끄고 다시 학습하십시오. 다시 쓰인 키들과 한 번만 쓰인 키들에서 회상률이 각각 어떻게 변합니까?
    1. 감쇠를 복원하고 각 재쓰기가 임의의 후속 위치에서 일어나도록 허용하십시오(`task`에서 `gap=None`). 두 층 사이의 격차가 줄어듭니까? 두 값의 연식 차이로 이를 설명하십시오.
    1. 두 층을 모두 한 블록 대신 두 블록으로 학습하십시오. 두 개의 가산 층이 함께 작동하여 어떻게 값을 보정할 수 있습니까?
   :exlabel:`ex_dn-rebinding`

<!--en:e74aae10-->
[토론](https://d2l.discourse.group/t/36784)

<!--en:6f6e76f7-->
Delta 규칙과 게이트형 DeltaNet<br>**쓰기 전 읽기 오차 보정 · 하우스홀더 사영 기하학 · 청크 WY 삼각 방정식 풀이 · 온라인 회귀로서의 메모리**

<!--en:149202ac-->
::: {.slide title="재바인딩된 키에서 가산 행렬 메모리가 실패하는 이유"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:6ba14efa-->
프로그램과 서사는 상태를 끊임없이 갱신합니다(`rate = 0.05` $\to$ `rate = 0.07`, 또는 파리에서 로마로 이동하는 인물). 단위 키 $\mathbf{k}$ 가 값 $\mathbf{v}^{(1)}, \ldots, \mathbf{v}^{(R)}$ 로 $R$ 번 기록되면 가산 메모리는 이들의 비가중 중첩을 반환합니다:

<!--en:cb551021-->
$\mathbb{R}^{64}$ 의 서로 정규직교하는 $8$ 개 키(교차 키 간섭 0)를 각각 $R \in \{1, 2, 4, 8\}$ 번 기록하는 시험:

<!--en:aa850fde-->
차원이 키 개수보다 $8\times$ 더 많은데도 최신 값의 가산 회상률은 $R = 2$ 에서 동전 던지기 수준($0.51$), $R = 8$ 에서 $0.21$ 로 붕괴합니다. 전역 감쇠 $a_t < 1$ 은 *모든* 키를 무차별적으로 노화시켜서만 오래된 값을 흐리게 할 뿐입니다.

<!--en:046c7199-->
::: {.slide title="Delta 규칙: 회상 손실에 대한 온라인 경사 하강 한 스텝"}

<!--en:f42cfda6-->
[쓰기 전 읽기]{.kicker}

<!--en:6c14dae3-->
- **쓰기 전 읽기:** 먼저 예측값 $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$ 를 읽은 뒤 스케일링된 오차 잔차 $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$ 을 기록합니다.

<!--en:6002e646-->
- **$\beta_t = 1$ 에서의 정확한 교체:** $\|\mathbf{k}_t\| = 1$ 일 때 단 한 스텝 만에 $\mathbf{S}_t \mathbf{k}_t = \mathbf{v}_t$ 가 됩니다.

<!--en:e1d289da-->
::: {.slide title="Delta 전이 행렬의 사영 기하학"}

<!--en:7e4ea30e-->
[방향성 소거]{.kicker}

<!--en:30cb410d-->
Delta 갱신에서 $\mathbf{S}_{t-1}$ 을 묶어 내면 오른쪽에서 곱해지는 상태 전이 행렬이 드러납니다:

<!--en:12dd69bc-->
단위 키 $\|\mathbf{k}_t\| = 1$ 에 대해 $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ 는 $(d_k - 1)$ 차원 직교 부분공간 $\mathbf{k}_t^\perp$ 위에서 고윳값 **$1$**을, $\mathbf{k}_t$ 방향을 따라 고윳값 **$1 - \beta_t$**를 갖습니다:

<!--en:1e237e32-->
- **$\beta_t = 0$:** 항등 행렬 $\mathbf{I}$ (메모리 유지).

<!--en:c73bdf92-->
- **$\beta_t \in (0, 1)$:** $\mathbf{k}_t$ 방향을 따른 부분 수축.

<!--en:c91fd284-->
- **$\beta_t = 1$:** 직교 사영 $\mathbf{I} - \mathbf{k}_t\mathbf{k}_t^\top$ ($\mathbf{v}_t \mathbf{k}_t^\top$ 을 쓰기 전에 $\mathbf{k}_t$ 성분을 완전히 소거).

<!--en:37a8eb53-->
- **$\beta_t = 2$:** 하우스홀더 반사 $\mathbf{I} - 2\mathbf{k}_t\mathbf{k}_t^\top$ (고윳값 $-1$, $\mathbf{k}_t$ 방향 부호 반전).

<!--en:c8f2b5b0-->
::: {.slide title="단위 키 안정성과 하우스홀더 홀짝성 반사"}

<!--en:add1fec0-->
[스펙트럼 특성]{.kicker}

<!--en:560229c2-->
- **필수적인 키 $\ell_2$-정규화:** $\mathbf{k}_t$ 방향 고윳값 $\lambda_{\mathbf{k}} = 1 - \beta_t\|\mathbf{k}_t\|^2$ 은 $\|\mathbf{k}_t\| = 1$ 일 때만 $\beta_t \in [0, 2]$ 에 대해 $[-1, 1]$ 안에 머뭅니다.

<!--en:c175820e-->
- **홀짝성을 여는 음의 고윳값:** 양의 감쇠 $a_t > 0$ 은 모듈로 $2$ 계수를 할 수 없지만, $\beta_t = 2$ 에서는 하우스홀더 반사($\lambda_{\mathbf{k}} = -1$)가 판독값을 $\mathbf{0} \leftrightarrow 2\mathbf{v}$ 사이에서 토글합니다.

<!--en:37abad06-->
::: {.slide title="보정의 숨은 대가: 신호 침식"}

<!--en:c035ecef-->
[과밀한 무작위 키]{.kicker}

<!--en:047642b0-->
- **부수적 수축:** 뒤이은 모든 무작위 단위 키 $\mathbf{k}_s$ 는 $\mathbf{k}_i$ 와 기대 제곱 중첩 $1/d_k$ 을 가져 스텝마다 $\mathbf{v}_i$ 를 $1 - 1/d_k$ 배로 수축시킵니다.

<!--en:3068966a-->
- **과밀 감쇠:** $\beta = 1$ 로 $m = 2d_k$ 번의 무작위 쓰기를 거치면 초반 신호는 $e^{-2} \approx 13.5\%$ 로 침식됩니다.

<!--en:d926a87d-->
::: {.slide title="세 가지 영역에서 네 가지 쓰기 규칙 벤치마크하기" layout="code"}

<!--en:b8ef1134-->
[가산 대 Delta 대 최소제곱법]{.kicker}

<!--en:c4fb8137-->
너비 $d = 64$ 에서 `additive`, `delta, β = 1`, `delta, β = 0.5`, 그리고 오프라인 `least squares`(모든 쌍을 동시에 적합시키는 $\mathbf{S}^\star = \mathbf{V}^\top \mathbf{K}(\mathbf{K}^\top \mathbf{K})^+$) 비교:

<!--en:f14e0e5a-->
::: {.slide title="표적 소거가 유효한 조건과 βt를 학습해야 하는 이유"}

<!--en:2cc16424-->
[쓰기 규칙 비교 표 해석]{.kicker}

<!--en:ab32d595-->
이 벤치마크는 입력 의존적 게이트 $\beta_t \in (0, 1)$ 학습을 뒷받침하는 세 가지 뚜렷한 영역을 보여 줍니다:

<!--en:ff529376-->
1. **키 재바인딩 (`8 orthonormal keys, 4 writes`):** `delta`($\beta = 1$ 또는 $0.5$)는 최신 값에 대해 **$1.00$ 회상률**을 달성하는 반면, `additive`와 비가중 `least squares`는 각 키에 바인딩된 $4$ 개 값을 평균 내어 $0.28$ 에 머뭅니다.

<!--en:de46967a-->
2. **상관된 키 (`64 keys, ρ = 0.5`):** `additive`는 공유 키 방향에 모든 값을 겹쳐 쌓지만(오차 $5.82$, 회상률 $0.54$), `delta`는 쓰기 전에 공유 방향 예측값을 차감합니다($\beta = 0.5$ 에서 회상률 **$0.89$**).

<!--en:ba406d64-->
3. **과밀한 독립 키 (`128 keys`, `256 keys`):** $n = 128$ 에서 `delta, β = 1`은 오래된 판독값을 $\mathbf{0}$ 으로 수축시켜 제곱 오차를 $\|\mathbf{0} - \mathbf{v}_j\|^2 = 1$ 근처로 묶어 두는 바람에 `additive`보다 제곱 오차는 *더 낮지만*($1.06$ 대 $1.99$) 초반 신호 침식으로 회상률은 *오히려 더 나쁩니다*($0.53$ 대 $0.96$). 스텝을 $\beta = 0.5$ 로 절반 줄이면 **$0.67$ 제곱 오차**와 함께 **$0.82$ 회상률**을 회복합니다.

<!--en:2141b3e2-->
::: {.slide title="게이트형 DeltaNet: 전역 감쇠와 표적 덮어쓰기의 결합"}

<!--en:3792beea-->
[게이트형 DeltaNet 점화식]{.kicker}

<!--en:954507c4-->
- **세 가지 작동 모드 (Yang et al., 2024):**
  1. **전역 플러시 ($a_t \to 0$):** 주제 전환 경계에서 전체 행렬을 비웁니다.
  2. **표적 키 갱신 ($a_t \approx 1, \beta_t \to 1$):** $\mathbf{k}_t^\perp$ 는 보존하면서 $\mathbf{k}_t$ 만 덮어씁니다.
  3. **완만한 누적 ($a_t \approx 1, \beta_t \approx 0.2$):** 침식이 적은 연상 쓰기를 수행합니다.

<!--en:fdc094b9-->
::: {.slide title="하삼각 방정식 풀이를 통한 청크 단위 평가 (WY 형태)"}

<!--en:39be9e78-->
[청크 내부 삼각 선형계]{.kicker}

<!--en:5ced0d7e-->
- **WY 표현:** 보정된 값 $\mathbf{u}_t$ 를 사용해 Delta 점화식을 $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{u}_t \mathbf{k}_t^\top$ 으로 다시 씁니다.

<!--en:55dac04e-->
- **병렬 $m \times m$ 삼각 풀이:** 모든 청크에서 병렬로 $\mathbf{M}\mathbf{W} = \boldsymbol{\beta} \odot \mathbf{V}$ 와 $\mathbf{M}\mathbf{Z} = (\boldsymbol{\beta} \odot \boldsymbol{\gamma}) \odot \mathbf{K}$ 를 풀어 $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ 을 얻습니다.

<!--en:fbc50197-->
::: {.slide title="청크 간 행렬 스캔과 수치 검증"}

<!--en:eceb3ce9-->
[청크 알고리즘 검증]{.kicker}

<!--en:b8891f38-->
청크 끝 상태에 $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ 을 대입하면 $T/m$ 개 청크에 걸친 아핀 행렬 점화식이 얻어집니다:

<!--en:7941f9e5-->
- **균형 잡힌 복잡도:** $T/m$ 개 청크에 걸쳐 $\mathbf{A}^{(c)}$ 를 합성하는 비용은 $(T/m)d_k^3$ FLOPs로, 청크 크기 $m \approx d_k$ 일 때마다 $O(T d_k^2)$ 청크 내부 GEMM 비용과 균형을 이룹니다.

<!--en:a0132ae6-->
::: {.slide title="드롭인 GLA 서브클래스로 GatedDeltaNet 구현하기"}

<!--en:597bc086-->
[깔끔한 객체 지향 설계]{.kicker}

<!--en:9c8d1db4-->
`GatedLinearAttention`(§{sec_matrix-state})이 `memory(X, Q, K, V, log_a)` 내부에 상태 순환을 분리해 두었으므로, `GatedDeltaNet`은 단 하나의 선형 투영 `W_beta`($d \to h$)만 추가하고 `memory`를 오버라이드합니다:

<!--en:c98a55d1-->
나머지 모든 구성 요소(너비-4 인과적 합성곱, $\ell_2$-정규화된 쿼리 및 키, 로그 균등 헤드 감쇠 초기화, 헤드별 RMSNorm, SiLU 출력 게이팅)는 그대로 상속됩니다.

<!--en:383f1923-->
::: {.slide title="키 재바인딩 실험: 짧은 간격 덮어쓰기"}

<!--en:edf40355-->
[재바인딩 벤치마크 결과]{.kicker}

<!--en:c17b2812-->
$16$ 개 키 중 $8$ 개가 **초기 바인딩 직후 불과 `gap=2`번의 쓰기 뒤에** 새 값으로 재바인딩되는 $16$-쌍 연상 회상에서 1블록 `GatedLinearAttention` 모델과 1블록 `GatedDeltaNet` 모델($d = 64$, $16 \times 16$ 크기의 헤드 $4$ 개)을 비교합니다:

<!--en:81718780-->
- **`gap=2`가 Delta 규칙의 효과를 분리하는 이유:** 키가 처음 바인딩된 뒤 불과 $2$ 개 쌍 뒤에 덮어써지면 두 바인딩의 연식이 거의 같아지므로, 전역 감쇠 $a_t$ 만으로는 그 이전에 한 번 기록된 키들까지 지우지 않고서는 낡은 값을 흐리게 만들 수 없습니다.

<!--en:f18a6bdc-->
- **신뢰할 수 있는 덮어쓰기:** $260$ 개 매개변수의 `W_beta` 투영을 추가하면 실행 전반에 걸쳐 재바인딩 키 정확도가 **$0.96$ 이상**으로 올라가 `GatedLinearAttention`(약 $0.9$)을 앞서고 단일 쓰기 정확도의 약 $2$ 포인트 이내로 들어옵니다.

<!--en:667d2e70-->
::: {.slide title="1블록으로 시험한 이유: 깊이가 Delta 스텝을 근사함"}

<!--en:ed9152e6-->
[다층 상호작용]{.kicker}

<!--en:20632a06-->
- **두 개의 가산 층이 하나의 Delta 스텝을 모사함:** 블록 1(`GLA`)이 $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}^{(1)}\mathbf{k}_t$ 를 질의해 잔차 스트림에 내보내면 블록 2(`GLA`)가 $(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$ 을 기록할 수 있습니다.

<!--en:4cb86c2b-->
- **층 내부 Delta 규칙이 유리한 이유:** `GatedDeltaNet`은 임의 횟수의 재바인딩 $R$ 에 대해 *모든 단일 층 내부에서* 쓰기 전 읽기를 수행하므로 더 깊은 층들을 추론(reasoning)에 온전히 할애할 수 있습니다.

<!--en:ac5f68bf-->
::: {.slide title="암묵적 근접 Delta 스텝 (Longhorn)"}

<!--en:63b3626e-->
[키 정규화 없는 무조건적 안정성]{.kicker}

<!--en:a7ae83c3-->
- **암묵적 근접 목적함수 (Liu et al., 2024):** *새로운* 상태 $\mathbf{S}_t$ 에서 $\frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|_F^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ 을 최소화합니다.

<!--en:6d44d6ad-->
- **무조건적 안정성:** 임의의 $\|\mathbf{k}_t\|$ 와 $\beta_t > 0$ 에 대해 방향 고윳값이 $\frac{1}{1 + \beta_t\|\mathbf{k}_t\|^2} \in (0, 1)$ 에 머뭅니다.

<!--en:56b68b56-->
::: {.slide title="온라인 회귀 솔버로 통합되는 시퀀스 믹서들"}

<!--en:f8ac5a25-->
[테스트 시점 회귀 관점]{.kicker}

<!--en:a7c172a4-->
- **빠른 가중치 ($\mathbf{S}_t$):** 순전파 도중 토큰 $1\ldots t$ 에 걸쳐 문맥 내 선형 회귀 $\mathbf{S}_t \mathbf{k}_s \approx \mathbf{v}_s$ 를 풉니다.

<!--en:b0062406-->
- **느린 가중치 ($\theta$):** 바깥 루프 AdamW로 학습되어 $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t, a_t, \beta_t)$ 의 형상과 값을 빚어냅니다.

<!--en:337a5401-->
::: {.slide title="회귀 알고리즘으로서의 시퀀스 메모리 분류"}

<!--en:de5cfb1c-->
[회귀 비교 표]{.kicker}

<!--en:c760839b-->
| 시퀀스 메모리 | 문맥 내 회귀 목적함수 / 추정량 | 토큰 쌍 $(\mathbf{k}_t, \mathbf{v}_t)$ 당 온라인 갱신 | 유지 상태 |

<!--en:f2a5d482-->
| **선형 어텐션** | 비정규화 교차 모멘트 $\mathbf{V}_t^\top \mathbf{K}_t$ ($(\mathbf{K}_t^\top\mathbf{K}_t)^{-1}$ 생략) | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:b7ec41c0-->
| **게이트형 선형 어텐션** | 지수 가중 교차 모멘트 | $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:0881a85e-->
| **DeltaNet** | $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ 에 대한 온라인 SGD | $\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:df73f627-->
| **게이트형 DeltaNet** | 가중치 감쇠 $a_t \in (0, 1)$ 을 포함한 온라인 SGD | $\mathbf{S}_t = a_t\mathbf{S}_{t-1}(\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t\mathbf{v}_t\mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:392b9550-->
| **Longhorn (암묵적 스텝)** | 근접 스텝 $\min_{\mathbf{S}} \frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ | 정규화된 스텝 $\frac{\beta_t}{1 + \beta_t\|\mathbf{k}_t\|^2}$ 을 쓰는 Delta 규칙 | $d_v \times d_k$ |

<!--en:5b253289-->
| **재귀 최소제곱법 (RLS)** | 정확한 리지 회귀 $\mathbf{V}_t^\top\mathbf{K}_t(\mathbf{K}_t^\top\mathbf{K}_t + \lambda\mathbf{I})^{-1}$ | $\mathbf{P}_t\mathbf{k}_t$ 방향 Sherman–Morrison 갱신 | $d_v d_k + d_k^2$ |

<!--en:e3054842-->
| **소프트맥스 어텐션** | 비모수적 Nadaraya–Watson 커널 회귀 | $(\mathbf{k}_t, \mathbf{v}_t)$ 를 캐시에 추가 후 질의 시 평가 | $t \times (d_k + d_v)$ |

<!--en:d9a85aa2-->
::: {.slide title="개념 점검: Delta 전이와 청크 삼각 풀이"}

<!--en:929b7671-->
[개념 점검]{.kicker}

<!--en:b1fef131-->
다음 세 질문으로 Delta 규칙의 이해도를 점검해 봅시다:

<!--en:88f4dcb5-->
1. $\mathbf{S}_{t-1}\mathbf{k}_t = \hat{\mathbf{v}}_t$ 라 가정합시다. 단위 키 $\|\mathbf{k}_t\| = 1$ 과 쓰기 강도 $\beta_t = 0.5$ 로 Delta 규칙을 적용하면 즉시 판독한 $\mathbf{S}_t \mathbf{k}_t$ 는 무엇을 반환하며, $\mathbf{q} \perp \mathbf{k}_t$ 인 임의의 쿼리에 대해 $\mathbf{S}_t \mathbf{q}$ 는 어떻게 됩니까?

<!--en:a8e0db03-->
2. 왜 암묵적 근접 갱신(Longhorn)은 $\beta_t$ 를 $\tilde{\beta}_t = \beta_t / (1 + \beta_t\|\mathbf{k}_t\|^2)$ 으로 대체하며, 암묵적 스텝은 왜 정확한 홀짝성을 계산할 수 없습니까?

<!--en:7e6824e2-->
3. `chunked_delta_rule`에서 청크 내부 시스템 행렬 $\mathbf{M} = \mathbf{I} + \textrm{diag}(\boldsymbol{\beta})\,\textrm{tril}_{-1}(\mathbf{L} \odot \mathbf{K}\mathbf{K}^\top)$ 은 왜 단위 하삼각 행렬입니까?

<!--en:557b98b6-->
**정답:**

<!--en:cf367c97-->
1. $\mathbf{S}_t \mathbf{k}_t = (1 - 0.5)\hat{\mathbf{v}}_t + 0.5\mathbf{v}_t = \mathbf{\tfrac{1}{2}(\hat{\mathbf{v}}_t + \mathbf{v}_t)}$(절반 혼합)이며, $\mathbf{q} \perp \mathbf{k}_t$ 이면 $\mathbf{k}_t^\top \mathbf{q} = 0$ 이므로 $\mathbf{S}_t \mathbf{q} = \mathbf{\mathbf{S}_{t-1}\mathbf{q}}$(**완전히 불변**)입니다.

<!--en:4117543a-->
2. $\mathbf{S} - \mathbf{S}_{t-1} + \beta_t(\mathbf{S}\mathbf{k}_t - \mathbf{v}_t)\mathbf{k}_t^\top = \mathbf{0}$ 을 풀면 *갱신 후* 예측값 $\mathbf{S}\mathbf{k}_t$ 을 사용하여 모든 $\beta_t > 0$ 에 대해 방향 고윳값 $1 - \tilde{\beta}_t\|\mathbf{k}_t\|^2 = \frac{1}{1 + \beta_t\|\mathbf{k}_t\|^2} \in (0, 1)$ 을 얻으므로 키 정규화 없이 오버슈트를 막아 주지만, 홀짝성 반사에 필요한 음의 고윳값($\lambda = -1$)은 배제되기 때문입니다.

<!--en:a5193fad-->
3. 인과성에 의해 스텝 $t$ 의 보정 값 $\mathbf{u}_t$ 는 청크 내 더 앞선 쓰기 $s < t$ 에만 의존하기 때문입니다($\textrm{tril}_{-1}$ 은 대각선 및 그 위쪽이 0이므로 $\mathbf{M}$ 은 대각 성분이 모두 $1$ 임).

<!--en:8c964813-->
::: {.slide title="요약: Delta 규칙과 게이트형 DeltaNet"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:ed4ad812-->
| 개념 / 구성 요소 | 수학적 형태 | 핵심 능력 및 트레이드오프 |

<!--en:dc754dcf-->
| **Delta 규칙** | $\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ | $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ 에 대한 온라인 그레이디언트 스텝, 쓰기 전 읽기 |

<!--en:41170557-->
| **전이 기하학** | $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ ($\|\mathbf{k}_t\| = 1$) | $\mathbf{k}_t^\perp$ 에서 고윳값 $1$, $\mathbf{k}_t$ 방향 고윳값 $1 - \beta_t$ ($\beta=1$ 사영, $\beta=2$ 반사) |

<!--en:7ec0b203-->
| **신호 침식 비용** | $m$ 번 무작위 쓰기 후 $(1 - 1/d_k)^m \approx e^{-m/d_k}$ | 공격적인 $\beta_t = 1$ 은 겹치는 초반 키를 침식하며 학습된 $\beta_t \in (0, 1)$ 이 균형 조절 |

<!--en:7b244eb5-->
| **게이트형 DeltaNet** | $\mathbf{S}_t = a_t\mathbf{S}_{t-1}(\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t\mathbf{v}_t\mathbf{k}_t^\top$ | 전역 헤드 감쇠 $a_t$ 와 표적 키 덮어쓰기 $\beta_t$ 결합 (재바인딩 $0.96+$) |

<!--en:7bb2223d-->
| **청크 WY 알고리즘** | 삼각 풀이 $\mathbf{M}\mathbf{W}, \mathbf{M}\mathbf{Z}$ + 청크 스캔 | 병렬 텐서 코어 GEMM으로 $d_k \times d_k$ 행렬 전이를 $O(T d_k^2)$ 연산량에 평가 |
