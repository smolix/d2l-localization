<!--en:e1e173bc-->
# 실전에서의 스펙트럼

<!--en:3780cc39-->
:numref:`sec_mdl-eigendecompositions` 에서 다룬 행렬들은 손으로 분해할 수 있을 만큼 작았고, 고윳값들은 모든 약속을 충실히 지켰습니다. 서퍼의 오차는 두 번째 고윳값이 예측한 대로 매 클릭마다 정확히 $1/4$ 씩 줄어들었습니다. 그러나 교과서 예제를 벗어나면 이 두 가지 안락함이 모두 사라집니다. 웹의 링크 행렬은 행이 수십억 개에 달하므로 아무도 특성다항식을 적거나 전체 고윳값 분해를 수행하지 않습니다. 설령 고윳값을 정확히 알더라도 고윳값이 보장하는 바는 겉보기보다 훨씬 적습니다. 두 고윳값이 모두 $0.99$ 인 조르당 블록은 감쇠하기 전에 노름이 37까지 치솟았고(:numref:`subsec_mdl-jordan`), 순환 신경망을 통과하는 역전파는 하나의 행렬을 50번 적용하는 대신 50개의 *서로 다른* 행렬들을 그레이디언트에 곱합니다.

<!--en:195de91f-->
이 절은 이 두 문제를 차례로 다룹니다. 첫째, 분해하기에는 너무나 거대한 행렬의 고윳값에 대해 무엇을 알아낼 수 있을까요? 놀라울 만큼 많은 것을 알 수 있습니다. 원소들만으로도 모든 고윳값을 복소평면 위의 몇 개 원판 안에 가둘 수 있으며, 대규모에서도 여전히 저렴한 유일한 연산인 반복 행렬-벡터 곱셈만으로 최대 고윳값과 그 고유벡터를 찾아낼 수 있습니다. 페이지랭크가 처음 계산된 방식이 바로 이것입니다. 둘째, 유한한 스텝 수에서의 거동이나 계속 바뀌는 행렬들의 곱에 대해 고윳값은 무엇을 침묵하고 있을까요? 여기서의 답은 냉정합니다. 고윳값은 오직 단일 고정 행렬 거듭제곱의 장기 거동만 지배할 뿐이며, 그 밖의 모든 경우에는 행렬 노름, 궁극적으로는 :numref:`sec_mdl-svd-low-rank` 의 특잇값이 필요합니다.

<!--en:4ef0bfe2-->
아래 주제들이 딥러닝에서 모두 똑같은 비중을 갖는 것은 아니므로 어디에 집중할지 알아 두면 도움이 됩니다. 세 가지 아이디어가 책 전반에 반복 등장합니다. 거듭제곱 반복(:numref:`subsec_mdl-power-iteration`)은 층의 최대 신축률을 추정하며 스펙트럼 정규화(:numref:`subsec_mdl-spectrum-control`)의 핵심 엔진입니다. 과도 성장과 야코비 행렬 곱(:numref:`subsec_mdl-transient-growth`, :numref:`subsec_mdl-jacobian-products`)은 :numref:`sec_bptt` 에서 본 그레이디언트 폭발 및 그레이디언트 소실의 수학적 원리를 제공합니다. 그리고 :numref:`subsec_mdl-random-matrices` 의 무작위 행렬은 초기화 시점에서의 :numref:`sec_numerical_stability` 가중치 행렬들을 모델링합니다. 게르시고린 정리와 페이지랭크는 고전적 명장면이지만 딥러닝에 직접 등장하는 빈도는 낮으므로 바쁜 독자라면 가볍게 훑어도 좋으며, 유사 스펙트럼(:numref:`subsec_mdl-pseudospectra`) 역시 전문 진단 도구이므로 1회독 시 건너뛸 수 있습니다. 아래의 모든 수치 예제는 NumPy를 사용합니다.

<!--en:cfbcdcaf-->
## 고윳값의 위치 파악과 계산

<!--en:97d3f7a4-->
### 게르시고린 원판

<!--en:58f1ed31-->
고윳값을 직접 계산하지 않고도 대략 어디에 놓여 있는지 알 수 있을까요? 대각 행렬의 고윳값은 대각 원소 그 자체입니다. 직관적으로 비대각 원소들이 작다면 고윳값들도 대각 원소 근처에 머물 것이라 짐작할 수 있습니다. 다음 정리는 이 직관을 정확하게 정식화하며 증명은 단 세 줄이면 끝납니다.

<!--en:13b558b5-->
**정리 (게르시고린** :cite:`Gershgorin.1931`**).** *$\mathbf{A}=(a_{ij})$ 를 임의의 $n\times n$ 행렬이라 하고, 각 행 $i$ 에 대해 비대각 원소들의 절댓값 합을 $r_i=\sum_{j\neq i}|a_{ij}|$ 라 하자. 복소평면에서 중심이 $a_{ii}$ 이고 반지름이 $r_i$ 인 닫힌 원판을 $\mathcal{D}_i$ 라 하면, $\mathbf{A}$ 의 모든 고윳값은 합집합 $\bigcup_i\mathcal{D}_i$ 안에 놓인다.*

<!--en:f0b641ba-->
**증명.** $\mathbf{v}\neq\mathbf 0$ 에 대해 $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ 라 하고, $\mathbf{v}$ 에서 절댓값이 가장 큰 원소의 인덱스 $i$ 를 골라 모든 $j$ 에 대해 $|v_i|\ge|v_j|$ 이고 $v_i\neq0$ 이 되게 합시다. $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ 의 $i$ 번째 행을 읽으면 다음을 얻습니다.

<!--en:49a45144-->
양변을 $v_i$ 로 나누고 절댓값을 취한 뒤 모든 $j$ 에 대해 $|v_j/v_i|\le 1$ 임을 사용합니다.

<!--en:b20da78d-->
이는 곧 $\lambda\in\mathcal{D}_i$ 임을 뜻합니다. $\blacksquare$

<!--en:79e0d74d-->
증명이 실제로 알려 주는 바에 주목합시다. 각 고윳값은 자기 고유벡터의 원소가 가장 큰 행의 원판 안에 들어갑니다. 다만 어느 행인지를 미리 알 수 없기 때문에 정리는 모든 고윳값이 $n$ 개 원판의 합집합 어딘가에 놓인다고만 보장합니다. 실제 작동 모습을 보기 위해 다음 비대칭 행렬을 살펴봅시다.

<!--en:871f4793-->
세 원판의 중심은 $4$, $4$, $1$ 이고 반지름은 각각 $1$, $1.5$, $0.5$ 입니다. 중심이 $4$ 인 두 원판은 서로 겹치는(실제로는 하나가 다른 하나 안에 포함되는) 반면, 중심이 $1$ 인 원판은 $|4-1|=3>1.5+0.5$ 이므로 이들과 완전히 분리되어 있습니다. 실제 고윳값은 $3.99\pm0.96i$ 와 $1.03$ 입니다. 복소 켤레쌍은 중심이 $4$ 인 두 원판 안에 놓이고 실수 고윳값은 중심이 $1$ 인 고립된 원판 안에 놓입니다. :numref:`fig_mdl-la-gershgorin` 에서 고윳값들과 함께 이 원판들을 보여 줍니다.

<!--en:70ab8624-->
![본문의 $3\times3$ 행렬의 게르시고린 원판(중심은 대각 원소, 반지름은 각 행 비대각 원소 절댓값 합)과 고윳값(십자 표시). 중심이 4인 겹치는 두 원판이 복소 켤레쌍 두 고윳값을 담고, 중심이 1인 분리된 원판이 세 번째 고윳값을 담는다.](../img/mdl-la-gershgorin.svg)

<!--en:f5d358d4-->
겹치는 쌍에 두 개, 고립된 원판에 한 개로 나뉜 것은 우연이 아닙니다. *$m$ 개 원판의 합집합이 연결되어 있고 나머지 모든 원판과 서로소이면, 중복도를 포함해 정확히 $m$ 개의 고윳값을 담습니다.* 이유는 연속성에 있습니다. 비대각 원소들을 0에서 실제 값까지 연속적으로 키우면 고윳값들은 대각 원소에서 출발해 연속적으로 이동하므로 분리된 원판 무리 사이의 빈틈을 결코 건너뛸 수 없기 때문입니다 :cite:`Horn.Johnson.2012`. 중심, 반지름, 고윳값들을 수치적으로 확인해 봅시다.

<!--en:6df61825-->
여기서 복소 켤레쌍은 중심 $4$ 로부터 거리 $0.96$ 에 위치해 반지름 $1$ 인 안쪽 원판의 테두리 바로 근처에 놓이는데, 이는 게르시고린 상한이 거의 등호에 가까울 만큼 날카로울 수 있음을 보여 줍니다.

<!--en:89731b45-->
아무런 계산도 필요 없는 즉각적인 따름정리가 하나 있습니다. $\mathbf{A}$ 가 양의 대각 원소를 갖는 *강대각 우세*(strictly diagonally dominant) 행렬, 즉 모든 $i$ 에서 $a_{ii}>r_i$ 이면 모든 원판이 열린 오른쪽 반평면 안에 엄격히 놓입니다. 0이 고윳값이 될 수 없으므로 $\mathbf{A}$ 는 자동으로 가역입니다. 여기에 더해 $\mathbf{A}$ 가 대칭이기까지 하면 고윳값들이 실수이면서 양수이므로 양의 정부호 행렬이 됩니다.

<!--en:b5c7190c-->
### 거듭제곱 반복

<!--en:12cb0c67-->
게르시고린 원판은 고윳값의 위치를 대략적으로만 짚어 줍니다. 만일 행이 10억 개인 행렬의 정확한 고윳값을 원한다면 어떨까요? 그러한 행렬을 직접 분해하는 것은 불가능하지만, 희소 행렬이라면 벡터와의 곱셈은 여전히 저렴하게 수행할 수 있습니다. 초기 벡터 $\mathbf{v}_0$ 에서 출발해 단순히 $\mathbf{A}$ 를 거듭 곱해 나가면 어떤 일이 벌어질까요?

<!--en:0fec5fef-->
:numref:`subsec_mdl-diagonalization` 의 거듭제곱 전개식 $\mathbf{A}^k\mathbf{x} = \sum_i c_i\lambda_i^k\mathbf{v}_i$ 가 답을 줍니다. $\mathbf{A}$ 가 대각화 가능하고 고유벡터 $\mathbf{v}_i$ 들을 고윳값 절댓값 크기순으로 번호 매겼을 때 최대 고윳값이 *엄격히 지배적*(strictly dominant), 즉 $|\lambda_1|>|\lambda_2|\ge\cdots\ge|\lambda_n|$ 이라 가정합시다. ($\mathbf{A}$ 가 실수 행렬이면 복소 고윳값은 켤레복소수와 절댓값을 공유하므로 엄격한 지배 조건은 $\lambda_1$ 이 실수임을 강제합니다.) $\mathbf{v}_0=\sum_i c_i\mathbf{v}_i$ 로 전개하고 $\lambda_1^k$ 을 묶어 내면 다음을 얻습니다.

<!--en:5a0cda42-->
$i\ge 2$ 인 모든 비율 $|\lambda_i/\lambda_1|$ 이 $1$ 보다 작으므로 $k$ 가 커짐에 따라 뒤따르는 항들이 모두 사라지고, $c_1\neq 0$ 이기만 하면 괄호 안은 $c_1\mathbf{v}_1$ 로 수렴합니다. 따라서 $\mathbf{A}^k\mathbf{v}_0$ 의 방향은 $|\lambda_2/\lambda_1|^k$ 처럼 감쇠하는 오차와 함께 지배적 고유벡터 $\mathbf{v}_1$ 에 다가가고, 길이는 매 스텝 $|\lambda_1|$ 에 수렴하는 배율로 스케일링됩니다. 원소들이 오버플로하거나 언더플로하지 않도록 매 곱셈 직후 벡터를 단위 길이로 정규화하는데, 이 단순한 루프가 *거듭제곱 반복*(power iteration) :cite:`Golub.Van-Loan.1996` 입니다. $\mathbf{A}$ 가 대칭 행렬일 때는 고윳값 자체를 훨씬 더 빠르게 추정할 수 있습니다. 현재 반복 벡터의 레일리 몫이 제곱 속도인 $|\lambda_2/\lambda_1|^{2k}$ 으로 $\lambda_1$ 에 수렴하기 때문입니다. 대칭 행렬의 고유벡터들은 서로 직교하므로 크기 $\delta$ 의 방향 오차가 레일리 몫을 오직 $O(\delta^2)$ 만큼만 이동시킵니다(:exref:`ex_mdl-eigendecomposition-power-iteration-rates`).

<!--en:358f4c83-->
구체적인 $2\times 2$ 예제에서 두 수렴률을 동시에 확인할 수 있습니다. :numref:`sec_linear-algebra` 에서는 $\mathbf{e}_1$ 에서 출발한 $\mathbf{S}=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 의 반복점 $(2,1)$, $(5,4)$, $(14,13)$, 일반적으로 $\bigl((3^k+1)/2,\,(3^k-1)/2\bigr)$ 를 계산했습니다. 단위 고유벡터 $\mathbf{v}_1=(1,1)/\sqrt2$ 와 $\mathbf{v}_2=(1,-1)/\sqrt2$ 로 쓰면 $\mathbf{e}_1=(\mathbf{v}_1+\mathbf{v}_2)/\sqrt2$ 이므로 다음과 같습니다.

<!--en:89e04bde-->
$|\lambda_2/\lambda_1|=1/3$ 이므로 방향 오차는 매 스텝 $3$ 분의 1로 줄어들어 $k=1,2,3$ 에서 $\mathbf{v}_1$ 과의 각도의 사인 값이 $0.316$, $0.110$, $0.037$ 이 됩니다. 반면 레일리 몫 오차는 매 스텝 $9$ 분의 1로 줄어들어 $0.2$, $0.024$, $0.0027$ 이 됩니다. :numref:`fig_mdl-la-power-iter` 에서 로그 축 위에 두 곡선을 나란히 그립니다.

<!--en:d5557aff-->
![$\mathbf e_1$ 에서 출발한 $\mathbf S=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 위의 거듭제곱 반복. 방향 오차는 스텝당 3분의 1로 줄어드는 반면, 고윳값 추정 오차는 직교 고유벡터 덕분에 제곱 속도인 스텝당 9분의 1로 개선된다. 점선은 $3^{-k}$ 과 $2\cdot9^{-k}$ 을 나타낸다.](../img/mdl-la-power-iter.svg)

<!--en:60bc8016-->
거듭제곱 반복은 언제 실패할 수 있을까요? :eqref:`eq_mdl-power-iter` 의 두 가정이 중요합니다. 첫째, 시작 벡터가 $\mathbf{v}_1$ 방향 성분을 가져야 합니다($c_1\neq 0$). $\mathbf{v}_0$ 을 무작위로 뽑으면 확률 1로 이 조건이 만족됩니다. 둘째, 최대 고윳값이 엄격히 지배적이어야 합니다. 최대 절댓값을 복소 켤레쌍이 공동으로 가지면 반복 벡터의 지배적 성분이 단일 직선으로 수렴하는 대신 끝없이 회전하며, 연속 노름 비율 역시 :numref:`subsec_mdl-complex-rotation` 의 관통 예제 행렬에서처럼 영원히 진동합니다. 다만 그런 경우에도 기하평균 $\|\mathbf A^k\mathbf v_0\|^{1/k}$ 은 여전히 최대 절댓값으로 수렴합니다.

<!--en:57f7afb6-->
모든 원소가 엄격한 양수인 행렬은 이러한 문제를 완전히 피합니다. :numref:`subsec_mdl-pagerank` 에서 보듯 페론–프로베니우스 정리(Perron–Frobenius theorem)가 실수이면서 단순근인 엄격히 지배적인 고윳값을 보장하기 때문입니다. $[0,1]$ 에서 균등 추출한 원소를 갖는 무작위 $5\times 5$ 행렬에 무작위 시작 벡터로 거듭제곱 반복을 200스텝 실행하여 최종 노름 비율을 참 최대 고윳값 절댓값과 비교해 봅시다.

<!--en:aa1feedf-->
매번 추출할 때마다 노름 비율이 출력된 모든 자릿수까지 최대 고윳값 절댓값과 일치합니다. 이러한 빠른 수렴이 얼마나 전형적인지 확인하기 위해 양수 행렬 10,000개에 걸쳐 간격 비율 $|\lambda_2/\lambda_1|$ 을 계산해 봅시다. 비교를 위해 양수 보장이 없는 표준 가우시안 원소 행렬 10,000개도 함께 뽑아 지배적 고윳값이 복소 켤레쌍을 이루는 빈도를 측정합니다.

<!--en:28a95d0e-->
균등 양수 원소 행렬에서는 열 번 중 아홉 번꼴로 간격 비율이 약 $0.14$ 에서 $0.37$ 사이에 놓여 200번 반복이면 방향 오차가 부동 소수점 정밀도 훨씬 아래로 내려갑니다. 대조적으로 가우시안 원소 행렬에서는 열 번 중 약 네 번꼴로 복소 지배 켤레쌍이 나타나며, 그러한 행렬들에서는 노름 비율이 결코 안착하지 않습니다.

<!--en:cd04626c-->
### 페이지랭크

<!--en:bdcc93ad-->
음이 아닌 원소를 갖는 행렬에서는 지배적 고유벡터 자체가 핵심 관심 대상인 경우가 많으며 거듭제곱 반복이 바로 그 계산 도구입니다. 그 고유벡터가 언제 유일하고 좋은 성질을 갖는지 서술하기 위해, $a_{ij}>0$ 일 때마다 방향 간선 $j\to i$ 를 놓은 방향 그래프에서 모든 노드가 다른 모든 노드에 도달할 수 있을 때 음이 아닌 행렬을 *기약*(irreducible) 행렬이라 부릅시다. *페론–프로베니우스 정리* :cite:`Horn.Johnson.2012` 는 임의의 기약 비음수 행렬이 모든 고윳값 중 최대 절댓값과 같은 양의 실수 고윳값을 가지며, 이 고윳값은 단순근이고 모든 원소가 엄격한 양수인 고유벡터를 택할 수 있음을 보장합니다. 행렬의 모든 원소가 엄격한 양수이면 이 고윳값은 엄격히 지배적이기도 하여 다른 모든 고윳값은 그보다 엄격히 작은 절댓값을 가집니다.

<!--en:e70e0e8c-->
구글의 초기 페이지랭크(PageRank) 알고리즘 :cite:`Brin.Page.1998` 은 웹 순위화를 정확히 이러한 고유벡터 문제로 바꿉니다. 링크 $1\to2$, $2\to1$, $2\to3$ 을 갖는 세 페이지짜리 초소형 웹을 생각해 봅시다. 무작위 서퍼는 나가는 링크 중 하나를 균등 무작위로 따라갑니다. 페이지 $3$ 에는 나가는 링크가 없으므로 서퍼가 페이지 $3$ 에서 모든 페이지로 같은 확률로 점프하도록 이 막다른 길(dead end)을 보정합니다. 보정된 전이 행렬 $\mathbf{P}$ 는 $j$ 번째 열이 페이지 $j$ 에서 나가는 클릭 확률들을 담는 열 확률 행렬(column-stochastic matrix)입니다.

<!--en:97973814-->
장기적으로 서퍼가 각 페이지에서 보내는 시간 비율은 $\mathbf{P}\boldsymbol{\pi}=\boldsymbol{\pi}$ 를 만족하는 정상 분포 $\boldsymbol{\pi}$ 입니다. 손으로도 쉽게 풀립니다. $1$ 행과 $3$ 행이 모두 $\pi_1=\tfrac12\pi_2+\tfrac13\pi_3=\pi_3$ 을 주고, $\pi_1=\pi_3$ 을 다시 $1$ 행에 대입하면 $\pi_2=\tfrac43\pi_3$ 을 얻습니다. 원소 합이 $1$ 이 되도록 정규화하면 $\boldsymbol{\pi}=(0.3,0.4,0.3)$ 이 나옵니다. 페이지 $1$ 이 모든 클릭을 그 페이지로 보내는 반면 페이지 $2$ 는 클릭을 페이지 $1$ 과 $3$ 에 나누어 보내기 때문에 페이지 $2$ 가 최상위 순위(랭크)를 차지합니다. $\mathbf{P}$ 의 고윳값은 $1$, $-\tfrac23$, $0$ 이므로 임의의 초기 분포에서 시작한 거듭제곱 반복은 스텝당 $2/3$ 의 비율로 수렴합니다.

<!--en:4dedcb62-->
사실 *모든* 열 확률 행렬은 최대 절댓값 고윳값으로 $1$ 을 가집니다. 첫째, 모든 열의 합이 $1$ 이므로 $\mathbf{1}^\top\mathbf{P}=\mathbf{1}^\top$ 이고, 이는 $1$ 이 $\mathbf{P}^\top$ 의 고윳값, 따라서 ($\det\mathbf{X}^\top=\det\mathbf{X}$ 에 의해 전치 행렬과 특성다항식을 공유하는) $\mathbf{P}$ 의 고윳값임을 뜻합니다. 둘째, 행이 곧 $\mathbf{P}$ 의 열인 $\mathbf{P}^\top$ 에 게르시고린 정리를 적용하면 모든 고윳값이 중심 $p_{ii}\ge 0$, 반지름 $1-p_{ii}$ 인 원판 안에 놓이는데, 이러한 원판은 모두 단위 원판 안에 포함됩니다.

<!--en:5a014a71-->
하지만 실제 웹은 3페이지 예제보다 훨씬 지저분해서 링크 순환(cycle)과 서퍼가 빠져나올 수 없는 고립된 페이지 주머니들을 포함합니다. 그러면 보정된 행렬 $\mathbf{P}$ 가 기약성을 잃거나 절댓값이 $1$ 인 고윳값을 여러 개 가질 수 있습니다. 예를 들어 네 페이지가 단순 순환을 이루면 고윳값이 $\pm 1$ 과 $\pm i$ 가 되어 감쇠 없는 거듭제곱 반복이 영원히 수렴하지 않습니다(:exref:`ex_mdl-eigendecomposition-pagerank-damping`). 페이지랭크는 다음 *감쇠*(damped) 행렬을 반복 적용함으로써 두 문제를 한꺼번에 해결합니다.

<!--en:59a39ac2-->
이는 $0.85$ 확률로 무작위 링크를 따라가고 $0.15$ 확률로 균등 무작위 페이지로 순간이동하는 서퍼를 묘사합니다. 구성상 $\mathbf{G}$ 의 모든 원소가 엄격한 양수이므로 페론–프로베니우스 정리가 그대로 적용됩니다. 더 나아가 :citet:`Haveliwala.Kamvar.2003` 에서는 $|\lambda_2(\mathbf{G})|\le\alpha$ 임을 보여, 링크 그래프가 아무리 복잡하게 얽혀 있어도 거듭제곱 반복의 오차가 매 스텝 최소 $0.85$ 배 이하로 줄어듦을 입증했습니다. 이 단 하나의 상한이 웹 규모의 페이지랭크를 실용화했습니다. 그래프에 수십억 개의 페이지가 있더라도 50번만 스윕하면 오차가 $3000$ 분의 1 미만($0.85^{50}\approx 3\times 10^{-4}$)으로 줄어듭니다.

<!--en:3df2dfa3-->
웹 규모에서 $\mathbf{P}$ 는 링크당 원소 하나만 기록하는 희소 행렬로 저장되며 조밀한 행렬 $\mathbf{G}$ 는 결코 명시적으로 만들지 않습니다. 임의의 확률 벡터 $\mathbf{p}$($\mathbf{1}^\top\mathbf{p}=1$)에 대해 $\mathbf{G}\mathbf{p}=\alpha\mathbf{P}\mathbf{p}+(1-\alpha)\tfrac1n\mathbf{1}$ 은 단 한 번의 희소 행렬-벡터 곱과 상수 이동만으로 평가할 수 있으며, 나가는 링크가 없는 막다른 페이지 보정 역시 랭크-1 항으로서 똑같은 방식으로 처리됩니다.

<!--en:e6957210-->
## 반복과 안정성

<!--en:833db468-->
### 스펙트럼 반경

<!--en:bb43f978-->
거듭제곱 반복은 단 하나의 숫자인 최대 고윳값 절댓값을 부각시켰습니다. 이 숫자를 *스펙트럼 반경*(spectral radius) $\rho(\mathbf{A})=\max_i|\lambda_i|$ 라 부르며, 단일 고정 행렬 거듭제곱의 장기 성장률을 지배합니다. 겔판트 공식(Gelfand's formula)이 이를 정확히 표현합니다. 모든 정사각 행렬 $\mathbf{A}$ 와 모든 행렬 노름에 대해 다음이 성립합니다.

<!--en:039e84e6-->
이 명제에서 더 쉬운 절반인 모든 $k\ge 1$ 에서의 부등식 $\rho(\mathbf{A})\le\|\mathbf{A}^k\|^{1/k}$ 는 :exref:`ex_mdl-eigendecomposition-spectral-radius-norms` 에서 다룹니다.

<!--en:b72bdc5c-->
겔판트 공식이 알려 주지 *않는* 것은 고정된 유한 스텝 $k$ 에서 무슨 일이 벌어지느냐이며, 그 간극이 결정적인 두 행렬을 이미 만났습니다. 전단 행렬 $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 은 $\rho(\mathbf{T})=1$ 이지만 거듭제곱 $\mathbf{T}^k=\left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ 이 한없이 커지므로 $\rho\le 1$ 만으로는 반복점들의 유계성조차 보장되지 않습니다. 조르당 블록 $\mathbf{J}_2(0.99)$ 은 $\rho<1$ 이어서 결국 0으로 감쇠해야 하지만 꺾이기 전에 노름이 $37$ 까지 치솟으므로 $\rho<1$ 만으로는 큰 과도 성장을 배제하지 못합니다. 그렇다면 언제 고윳값들이 먼 극한뿐 아니라 *모든* 스텝을 통제할까요?

<!--en:30ac121b-->
### 정규 행렬

<!--en:709d24c4-->
전단 행렬과 조르당 블록이라는 두 반례는 모두 기저를 이룰 만큼 충분한 고유벡터를 갖지 못하는 결함 행렬입니다. 이제 정반대 극단으로 가서 고유벡터들로 이루어진 *정규직교* 기저를 갖는 행렬들을 살펴봅시다. 그러한 행렬은 서로 수직인 방향들을 따라 독립적으로 작용하므로 모든 스텝에서 고윳값들이 전부를 설명해 줄 것입니다.

<!--en:f288ab87-->
실수 행렬이 자기 전치 행렬과 교환될 때, 즉 $\mathbf{A}^\top\mathbf{A}=\mathbf{A}\mathbf{A}^\top$ 를 만족할 때 *정규 행렬*(normal matrix)이라 부릅니다(복소수 행렬에서는 전치를 켤레 전치 $\mathbf{A}^*$ 로 바꾸어 $\mathbf{A}^*\mathbf{A}=\mathbf{A}\mathbf{A}^*$ 를 요구합니다). 대칭 행렬, 직교 행렬, 그리고 :numref:`subsec_mdl-complex-rotation` 의 회전-스케일링 블록 $r\mathbf{R}_\theta$ 는 모두 정규 행렬입니다. 반면 관통 예제 행렬 $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 은 정규 행렬이 아닙니다. $\mathbf{A}\mathbf{A}^\top=\left(\begin{smallmatrix}5&5\\5&10\end{smallmatrix}\right)$ 인 반면 $\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$ 이기 때문입니다. 이 비가환성 때문에 반복점들이 원이 아니라 타원을 따라 나선을 그렸던 것입니다.

<!--en:8c40641f-->
*복소 스펙트럼 정리* :cite:`Horn.Johnson.2012` 가 이 부류를 완벽히 특성화합니다. 행렬이 정규 행렬일 필요충분조건은 $\mathbb{C}$ 위에서 정규직교 고유기저를 갖는 것, 즉 유니터리 행렬 $\mathbf{U}$($\mathbf{U}^*\mathbf{U}=\mathbf{I}$)에 대해 $\mathbf{A}=\mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^*$ 로 분해되는 것입니다. 증명은 :numref:`subsec_mdl-spectral-theorem` 의 실수 스펙트럼 정리와 동일한 귀납 논증을 따릅니다.

<!--en:fc5aaf26-->
단일 스텝에서의 최악 증폭률을 재기 위해 $\mathbf{X}$ 의 *스펙트럼 노름*(spectral norm)을 $\mathbf{X}$ 가 벡터를 늘릴 수 있는 최대 배율인 $\|\mathbf{X}\|_2=\max_{\|\mathbf{x}\|=1}\|\mathbf{X}\mathbf{x}\|$ 로 표기합시다. 유니터리 기저 변환은 유클리드 길이를 보존하므로 정규 행렬의 모든 거듭제곱은 다음을 만족합니다.

<!--en:da05fbcc-->
따라서 정규 행렬에서는 점근 극한뿐 아니라 모든 단일 스텝 $k$ 에서 고윳값들이 최악 증폭률을 완벽히 통제합니다.

<!--en:f7227730-->
$\mathbf{A}$ 가 $\mathbf{A}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$ 로 대각화 가능하지만 정규 행렬은 아닐 때는 어떻게 될까요? 이제 고유벡터 행렬 $\mathbf{V}$ 는 더 이상 직교 행렬이 아니며, 스펙트럼 노름의 준승법성(submultiplicativity)은 다음 상한만을 제공합니다.

<!--en:01376cd7-->
앞에 붙은 인자 $\kappa_2(\mathbf{V})$ 는 고유벡터 행렬의 조건수(:numref:`subsec_mdl-condition-number`)입니다. 고유벡터들이 서로 직교하면 $1$ 이지만, 두 고유벡터가 거의 같은 방향을 가리키면 임의로 커질 수 있습니다. 이로 인해 허용되는 과도 성장에는 깔끔한 기하학적 원인이 있습니다. 바로 상쇄(cancellation)입니다. 고유벡터들이 거의 평행할 때는 평범한 단위 벡터 하나를 표현하려 해도 서로 거의 상쇄되는 거대한 고유 성분들을 조합해야만 합니다. $\mathbf{A}$ 를 반복 적용함에 따라 이 성분들이 서로 다른 속도로 감쇠하면서 정교한 상쇄가 풀려 버리고, 공통 지수 감쇠가 마침내 우세해지기 전까지 반복 벡터의 길이가 크게 부풀어 오릅니다.

<!--en:dd19c715-->
### 과도 성장

<!--en:ae2ff35d-->
이러한 과도 성장을 보여 주는 가장 단순한 행렬은 다음 상삼각 $2\times 2$ 행렬입니다.

<!--en:ece013d5-->
고윳값은 두 대각 원소인 $0.9$ 와 $0.8$ 입니다. 둘 다 단위원 내부에 안전하게 놓여 있고 서로 다르므로 $\mathbf{M}$ 은 대각화 가능합니다. 손으로 고유벡터들을 구해 단위 벡터 $\mathbf{e}_2=(0,1)$ 을 전개해 봅시다. $\lambda=0.9$ 일 때 $\mathbf{M}-0.9\mathbf{I}$ 의 둘째 행은 $-0.1v_2=0$ 이어서 $\mathbf{v}_1=(1,0)$ 을 주며, $\lambda=0.8$ 일 때 $\mathbf{M}-0.8\mathbf{I}$ 의 첫째 행은 $0.1v_1+4v_2=0$ 이어서 $\mathbf{v}_2=(-40,1)$ 을 줍니다. 두 방향이 얼마나 가까운지 주목합시다. 사이각이 $\arctan(1/40)\approx 1.4^\circ$ 에 불과합니다. 거의 평행한 이 기저로 $\mathbf{e}_2$ 를 전개하면 $\mathbf{e}_2=40\mathbf{v}_1+\mathbf{v}_2$ 이고, 고유벡터 거듭제곱 전개(:numref:`subsec_mdl-diagonalization`)를 적용하면 다음을 얻습니다.

<!--en:8a4b4d40-->
$k=0$ 에서는 길이가 약 $40$ 인 두 고유 성분의 차이로 길이 $1$ 인 벡터가 만들어집니다. 매 스텝 두 성분 모두 감쇠하지만 $0.8^k$ 이 $0.9^k$ 보다 더 빨리 떨어지므로 상쇄가 풀리면서 합 벡터가 처음에는 오히려 자라납니다. 첫 번째 좌표 $40(0.9^k-0.8^k)$ 는 $k$ 에 대한 도함수가 0이 되는 지점, 즉 $(9/8)^k=\ln 0.8/\ln 0.9$ 가 성립하는 $k\approx 6.4$ 에서 약 $10.8$ 높이의 정점을 찍습니다. :numref:`fig_mdl-la-transient-cancel` 에서 $k=0$ 과 $k=6$ 에서의 두 성분을 보여 줍니다. 비교를 위해 단위 고유벡터들로 계산한 일반 상한(:eqref:`eq_mdl-nonnormal-power-bound`)은 $\kappa_2(\mathbf{V})=80$ 을 가져 $\|\mathbf{M}^6\|_2\le 80\cdot 0.9^6\approx 42.5$ 를 예측합니다. 상한이 성립하기는 하지만 실제 정점 $10.8$ 에 비하면 네 배가량 보수적입니다.

<!--en:6a84b1a9-->
![감쇠 전 $\mathbf M^k\mathbf e_2$ 의 성장. 왼쪽: $k=0$ 에서 단위 벡터 $\mathbf e_2$ 는 거의 상쇄되는 길이 약 40짜리 두 고유 성분의 차이로 표현된다. 오른쪽: 6스텝 뒤 두 성분이 각각 $0.9^6$ 과 $0.8^6$ 으로 감쇠하면서 상쇄가 깨져 원래보다 열 배 이상 긴 벡터가 만들어진다. 세로축은 약 30배 늘려 그렸으며, 실제 비율로 그리면 $\mathbf v_1$ 과 $\mathbf v_2$ 는 불과 $1.4^\circ$ 떨어져 있다.](../img/mdl-la-transient-cancel.svg)

<!--en:1e27a491-->
이 계산을 수치적으로 확인하고, 고윳값은 완전히 같지만 정규 행렬인 대각 행렬 $\boldsymbol{\Lambda}=\operatorname{diag}(0.9,0.8)$ 과 $\mathbf{M}$ 을 비교해 봅시다.

<!--en:aadf0122-->
단위 고유벡터들로 표현하면 $\mathbf{e}_2$ 는 $40\mathbf{v}_1$ 및 $\mathbf{v}_2$ 의 길이와 일치하는 크기 약 $40$ 의 두 계수를 가집니다. 스펙트럼 노름 $\|\mathbf{M}^k\|_2$ 는 $k=6$ 에서 $10.8$ 까지 치솟는 반면 $\|\boldsymbol{\Lambda}^k\|_2$ 는 시작 값인 $1$ 을 결코 넘지 않습니다. 두 행렬이 똑같은 고윳값을 공유함에도 정규 행렬은 첫 스텝부터 수축하는 반면 비정규 행렬은 열 배 넘게 커졌다가 감쇠합니다. :numref:`fig_mdl-la-transient-growth` 의 왼쪽 패널은 로그 축에 두 궤적을 그리며, 정점을 지난 뒤에는 겔판트 공식이 보장하듯 두 곡선 모두 결국 같은 기울기 $\log 0.9$ 로 하강합니다.

<!--en:9b516838-->
![왼쪽: 동일한 고윳값 0.9와 0.8을 갖는 $\|\mathbf M^k\|_2$ 와 $\|\boldsymbol\Lambda^k\|_2$; $\mathbf M$ 은 $k=6$ 에서 10.8까지 치솟은 뒤 두 곡선 모두 기울기 $\log 0.9$ 로 감쇠한다. 오른쪽: $\varepsilon=0.05,0.1,0.2,0.4$ 에 대한 $\varepsilon$-유사 스펙트럼; 정규 행렬 $\boldsymbol\Lambda$ 주위에서는 단순히 반지름 $\varepsilon$ 인 원판들이지만, $\mathbf M$ 주위에서는 단위원 바깥으로 크게 부풀어 오른다.](../img/mdl-la-transient-growth.svg)

<!--en:25473ad4-->
### 유사 스펙트럼

<!--en:57f5db21-->
이 소절은 새로운 현상이 아니라 비정규성을 진단하는 도구를 소개하므로 1회독 시 건너뛰어도 좋습니다. 과도 성장 외에 비정규성의 두 번째 증상은 작은 섭동에 대한 고윳값의 극단적인 민감성입니다. 이 민감성을 눈으로 볼 수 있게 해 주는 *$\varepsilon$-유사 스펙트럼*(pseudospectrum)은 스펙트럼 노름이 기껏해야 $\varepsilon$ 인 어떤 섭동 $\mathbf{E}$ 에 대해 $\mathbf{A}+\mathbf{E}$ 의 고윳값이 되는 모든 복소수를 모아 놓은 집합입니다. 편리하게도 같은 집합을 *리졸벤트*(resolvent) $(z\mathbf{I}-\mathbf{A})^{-1}$ 로부터 직접 계산할 수 있습니다.

<!--en:dd534921-->
여기서 $\mathbf{A}$ 자체의 고윳값들에서는 리졸벤트 노름을 무한대로 약속합니다. 이 두 정의가 동치임을 증명하는 과정은 :exref:`ex_mdl-eigendecomposition-pseudospectra-transient-growth` 에서 다룹니다. 정규 행렬에서는 $z$ 에서의 리졸벤트 노름이 단순히 $z$ 에서 가장 가까운 고윳값까지 거리의 역수이므로 $\Lambda_\varepsilon(\mathbf{A})$ 는 고윳값들 주위에 그린 반지름 $\varepsilon$ 원판들의 합집합일 뿐입니다. 반면 $\mathbf{M}$ 같은 비정규 행렬에서는 리졸벤트 노름이 훨씬 커질 수 있는데, 단위원 위의 점 $z=1$ 에서 확인해 봅시다.

<!--en:d13b722a-->
$\boldsymbol{\Lambda}$ 에서 리졸벤트 노름은 $1$ 에서 고윳값 $0.9$ 까지의 거리 $0.1$ 의 역수인 $10$ 입니다. 반면 $\mathbf{M}$ 에서는 $200.3$ 으로 껑충 뜁니다. 크기 $1/200.3\approx 0.005$ 의 아주 작은 섭동만으로도 이미 $\mathbf{M}$ 의 고윳값이 단위원 위로 밀려 올라가는 반면, $\boldsymbol{\Lambda}$ 에는 스무 배나 큰 $0.1$ 크기의 섭동이 필요합니다(:numref:`fig_mdl-la-transient-growth` 오른쪽 패널). 부동 소수점 반올림은 행렬 원소에 가해지는 작은 섭동처럼 작용하므로 비정규성이 강한 행렬에서는 수치적으로 계산한 고윳값이 놀라울 정도로 부정확할 수 있습니다. :numref:`sec_mdl-linear-algebra-further-reading` 에서는 크라이스 행렬 정리(Kreiss matrix theorem)를 통해 이 주제를 이어갑니다.

<!--en:430b18b7-->
### 야코비 행렬들의 곱

<!--en:0f25ecc4-->
지금까지는 벡터에 *동일한* 행렬을 반복해서 곱했습니다. 순환 신경망(:numref:`sec_bptt`)은 그 가정마저 깨뜨립니다. 순환 층은 매 스텝 동일한 가중치 행렬 $\mathbf{W}$ 를 사용해 은닉 상태를 $\mathbf{h}_t=\phi(\mathbf{W}\mathbf{h}_{t-1}+\cdots)$ 로 갱신하지만, 시간을 통한 역전파(BPTT)는 스텝별 야코비 행렬 $\mathbf{D}_t=\partial\mathbf{h}_t/\partial\mathbf{h}_{t-1}$ 들의 시퀀스를 그레이디언트에 차례로 곱합니다.

<!--en:374b355b-->
비선형 함수 $\phi$ 가 매 시간 스텝마다 서로 다른 은닉 상태에서 평가되므로 야코비 행렬 $\mathbf{D}_1,\ldots,\mathbf{D}_T$ 들은 서로 다른 행렬들이며, 단일 행렬 거듭제곱 이론은 더 이상 적용되지 않습니다.

<!--en:959ff8d5-->
사실 개별 인자들의 스펙트럼 반경은 그 곱에 대해 아무것도 알려 주지 못합니다. 다음 두 $2\times 2$ 행렬을 보십시오.

<!--en:c04b4aa4-->
$\mathbf{D}_1$ 과 $\mathbf{D}_2$ 는 둘 다 $\rho=0$ 인 멱영 행렬이어서 어느 쪽이든 단독으로 거듭제곱하면 두 번째 스텝에서 영행렬이 됩니다. 그럼에도 두 행렬의 곱은 $\rho=4$ 를 가집니다. $\mathbf{D}_1$ 이 둘째 좌표를 두 배로 키워 첫째 좌표로 복사하고, $\mathbf{D}_2$ 가 그것을 다시 두 배로 키워 원래 자리로 복사하기 때문입니다.

<!--en:a8f2515a-->
따라서 반복 선형 변환을 다룰 때는 세 가지 서로 다른 양을 명확히 구분해 두는 것이 좋습니다. *스펙트럼 반경*은 고정된 단일 행렬 거듭제곱의 점근 성장률을 줍니다. *스펙트럼 노름*은 준승법성 $\|\mathbf{D}_T\cdots\mathbf{D}_1\|_2\le\prod_t\|\mathbf{D}_t\|_2$(예제에서는 $4\le 2\cdot 2$) 덕분에 바뀌는 행렬들의 임의의 유한 곱에 상한을 줍니다. 마지막으로 *최대 랴푸노프 지수*(top Lyapunov exponent)는

<!--en:f2ae87c8-->
바뀌는 행렬들의 긴 곱을 따라 스텝당 평균 로그 성장률을 측정합니다. 인자들이 독립 동일 분포 무작위 행렬일 때 완만한 조건 아래 이 극한은 확률 1로 존재합니다 :cite:`Furstenberg.Kesten.1960`.

<!--en:fbe5d67d-->
그레이디언트가 $\mu>0$ 인 야코비 행렬 시퀀스를 역방향으로 통과하면 지수적으로 커져 폭발하고, $\mu<0$ 이면 지수적으로 줄어들어 그레이디언트 소실이 일어납니다 :cite:`bengio1994learning,Pascanu.Mikolov.Bengio.2013`. 딥러닝의 표준 해법들이 고윳값이 아니라 노름과 야코비 행렬을 직접 겨냥한다는 점에 주목합시다. 직교 초기화 :cite:`Saxe.McClelland.Ganguli.2014` 는 직교 가중치 행렬을 선택해 선형 점화식이 매 스텝 모든 벡터의 유클리드 길이를 보존하게 만드는데, 이는 $\rho=1$ 보다 훨씬 강력한 보장입니다. 그레이디언트 클리핑은 역전파 직후 그레이디언트 노름을 직접 제한합니다. 장단기 메모리(LSTM)나 게이트형 순환 유닛(GRU) 같은 게이트 구조는 야코비 행렬 자체를 변형하여 선택된 방향들이 $1$ 에 가까운 배율로 통과하는 경로를 만들어 냅니다(:numref:`subsec_bptt-gradient-pathologies`).

<!--en:3f1f985e-->
### 초기화 시점의 무작위 행렬

<!--en:8c5e8c7e-->
갓 초기화된 신경망의 무작위 가중치 행렬에서 스펙트럼 반경과 스펙트럼 노름은 얼마나 클까요? 실수 *지니브르 앙상블*(Ginibre ensemble) :cite:`Ginibre.1965` 이라 불리는, 독립 표준 정규 원소들을 갖는 $n\times n$ 행렬 $\mathbf{A}$ 를 생각해 봅시다. $n\to\infty$ 일 때 $1/\sqrt{n}$ 로 재스케일링한 고윳값들은 복소평면의 단위 원판 위에 균등하게 퍼집니다. 이것이 *원 법칙*(circular law)이며, :citet:`Tao.Vu.2010` 에서는 평균 $0$, 분산 $1$ 인 일반 독립 동일 분포 원소에 대해 이를 증명했습니다. 원 법칙은 거의 모든 고윳값이 어디에 놓이는지 알려 주지만 그 자체만으로는 소수의 이탈 이상치(outlier)를 배제하지 못합니다. 별도의 정리가 단위원 밖으로 벗어나는 이상치가 없음을 확립하여 확률 1로 $\rho(\mathbf{A})/\sqrt{n}\to 1$ 이 성립합니다 :cite:`Geman.1986`.

<!--en:7a366850-->
스펙트럼 노름의 거동은 사뭇 달라서 $\|\mathbf{A}\|_2/\sqrt{n}\to 2$ 로 수렴합니다 :cite:`Yin.Bai.Krishnaiah.1988`. 이는 종횡비 $c=1$ 에서의 마르첸코–파스투르 법칙(:numref:`subsec_mdl-sample-covariance-mp`)의 특수 사례입니다. $\tfrac1n\mathbf{A}^\top\mathbf{A}$ 의 최대 고윳값이 상단 경계선 $(1+\sqrt{c})^2=4$ 로 수렴하고 $\|\mathbf{A}\|_2^2$ 은 그 고윳값에 $n$ 을 곱한 값이기 때문입니다. $n=1000$ 만 되어도 단 한 번의 무작위 추출이 두 점근 극한 바로 옆에 안착합니다.

<!--en:aac88fc8-->
큰 $n$ 에서 스펙트럼 반경은 $\sqrt{n}$ 에서 몇 퍼센트 이내에 놓이는 반면 최대 신축률은 $2\sqrt{n}$ 근처에 자리합니다. 즉 무작위 가우시안 행렬은 고윳값만 보고 예상할 수 있는 것보다 특정 벡터들을 두 배나 더 길게 늘립니다. 표준 초기화 기법들이 무작위 가중치를 $\sqrt{\textrm{fan-in}}$ 으로 나누는 이유는 이와는 전혀 다릅니다. 원소 분산이 $1/n$ 이면 고정된 모든 벡터 $\mathbf{x}$ 에 대해 $\mathbb{E}\|\mathbf{A}\mathbf{x}\|^2=\|\mathbf{x}\|^2$ 가 되어 평균적으로 제곱 길이가 보존되기 때문입니다. 스펙트럼 반경이 $1$ 근처가 되는 것은 부수적인 효과일 뿐이며, :numref:`subsec_mdl-jacobian-products` 에서 보았듯 서로 다른 행렬들의 곱은 통제하지 못합니다. 놀랍게도 개별 인자 하나하나는 평균 제곱 길이를 보존함에도 정확히 이 스케일링을 따른 독립 행렬들의 긴 곱은 전형적인 벡터를 오히려 *수축*시켜 $\mu<0$ 을 만듭니다. 이유는 로그 함수의 오목성에 있습니다. 단위 벡터 $\mathbf{x}$ 에 대해 $\log\|\mathbf{A}\mathbf{x}\|^2$ 의 기댓값은 $\|\mathbf{A}\mathbf{x}\|^2$ 의 기댓값의 로그($\log 1 = 0$)보다 엄격히 작으며, 깊은 행렬 곱을 따라 더해지는 양은 바로 이 로그값들이기 때문입니다(:exref:`ex_mdl-eigendecomposition-lyapunov-random-products`).

<!--en:167805fb-->
비정규 행렬 $\mathbf{M}$ 과 무작위 가우시안 행렬은 둘 다 똑같은 결론을 가리킵니다. 유한 스텝 동안 행렬이 벡터를 얼마나 늘리는지에 대해 고윳값은 거의 알려 주는 바가 없으며, 직사각 행렬에서는 애초에 고윳값이 존재하지도 않습니다. 형상에 구애받지 않고 임의의 행렬에 대해 신축률을 직접 측정하기 위해 다음 절인 :numref:`sec_mdl-svd-low-rank` 의 특잇값 분해로 나아갑니다.

<!--en:30ac03ff-->
## 요약

<!--en:3e86da7d-->
행렬을 직접 분해하지 않더라도 게르시고린 원판은 원소들만으로 고윳값의 위치를 짚어 내며, 페이지랭크의 구동 원리인 거듭제곱 반복은 등비 비율 $|\lambda_2/\lambda_1|$ 로 지배적 고유쌍을 추출합니다. 스펙트럼 반경 $\rho(\mathbf{A})$ 는 오직 단일 고정 행렬 거듭제곱의 장기 성장률만 지배할 뿐 그 이상은 보장하지 못합니다. 비정규 행렬은 감쇠하기 전에 극적으로 증폭될 수 있으며, 계속 바뀌는 행렬들의 곱에서는 개별 인자들의 고윳값이 아무것도 알려 주지 않습니다. 바뀌는 변환들의 곱에 대해서는 스펙트럼 노름이 유한 스텝 상한을 주고 최대 랴푸노프 지수가 평균 장기 성장률을 제공합니다. 초기화 시점의 무작위 $n\times n$ 가우시안 행렬은 고윳값과 실제 신축 사이의 괴리를 구체적으로 보여 주는데, 스펙트럼 반경은 $\sqrt{n}$ 에 가까운 반면 스펙트럼 노름은 $2\sqrt{n}$ 에 가깝습니다.

<!--en:2294243a-->
## 연습 문제

<!--en:360736b9-->
1. **스펙트럼 반경과 노름.** 스펙트럼 반경은 행렬의 모든 거듭제곱에 하한을 주며, 정규 행렬에서는 상한도 함께 제공합니다.
    1. 모든 정사각 행렬 $\mathbf{A}$ 와 모든 $k\ge1$ 에 대해 $\rho(\mathbf{A})\le\|\mathbf{A}^k\|_2^{1/k}$ 임을 보이십시오.
    1. :eqref:`eq_mdl-normal-power-norm` 의 등식 사슬에서는 두 가지 사실을 증명 없이 사용했습니다. 모든 유니터리 행렬 $\mathbf{U}$ 와 모든 정사각 행렬 $\mathbf{X}$ 에 대해 $\|\mathbf{U}\mathbf{X}\mathbf{U}^*\|_2=\|\mathbf{X}\|_2$ 임을 보이고, 대각 행렬의 스펙트럼 노름은 대각 원소들의 최대 절댓값과 같음을 보이십시오.
    1. :eqref:`eq_mdl-normal-power-norm` 의 역은 성립하지 않음을 보이십시오. 즉 정규 행렬이 아니면서도 모든 $k\ge1$ 에 대해 $\|\mathbf{A}^k\|_2=\rho(\mathbf{A})^k$ 를 만족하는 $3\times3$ 행렬을 찾으십시오.
    1. 주어진 $t>0$ 에 대해 스펙트럼 반경이 $1/2$ 이면서 $\|\mathbf{A}\|_2>t$ 인 대각화 가능 $2\times2$ 행렬을 구성하십시오.
   :exlabel:`ex_mdl-eigendecomposition-spectral-radius-norms`

<!--en:97b33b61-->
1. [code] **거듭제곱 반복의 수렴률.** $\mathbf{S}$ 를 :numref:`fig_mdl-la-power-iter` 의 행렬이라 합시다.
    1. :eqref:`eq_mdl-power-iter` 에 의해 반복 벡터와 $\mathbf{v}_1$ 사이의 방향 오차는 $|\lambda_2/\lambda_1|=1/3$ 의 비율로 감쇠합니다. 오차를 $100$ 분의 1로 줄이려면 몇 번의 반복이 필요합니까?
    1. 대칭 행렬 $\mathbf{A}$ 가 $\lambda_1$ 에 대응하는 단위 고유벡터 $\mathbf{v}_1$ 을 갖고, $\mathbf{v}_1$ 에 직교하는 단위 벡터 $\mathbf{u}$ 에 대해 $\mathbf{x}=\mathbf{v}_1+\delta\mathbf{u}$ 라 합시다. :numref:`subsec_mdl-rayleigh` 의 레일리 몫이 $\delta$ 에 대한 일차항 없이 $R(\mathbf{x})-\lambda_1=O(\delta^2)$ 을 만족함을 보이십시오. 따라서 거듭제곱 반복 벡터들의 레일리 몫은 어떤 속도로 $\lambda_1$ 에 수렴합니까? 이 논증의 어느 부분에서 $\mathbf A$ 가 대칭이라는 사실이 쓰였습니까?
    1. $\mathbf S$ 와 고유벡터는 같고 고윳값이 1.1과 0.9인 행렬 $\left(\begin{smallmatrix}1&0.1\\0.1&1\end{smallmatrix}\right)$ 에 대해 무작위 시작점에서 출발하여 :numref:`fig_mdl-la-power-iter` 의 실험을 반복하십시오. 30스텝 동안 $\mathbf v_1$ 과의 각도의 사인 값과 레일리 몫 오차를 로그 스케일로 플롯하십시오. 두 기울기와 각 오차가 100분의 1로 줄어드는 데 필요한 스텝 수를 예측하고, 왜 이 행렬이 $\mathbf S$ 보다 훨씬 느리게 수렴하는지 설명하십시오.
   :exlabel:`ex_mdl-eigendecomposition-power-iteration-rates`

<!--en:0a32180b-->
1. [code] **유사 스펙트럼과 과도 성장.** ● :numref:`subsec_mdl-transient-growth` 에서처럼 $\mathbf{M}$ 을 비정규 행렬(:eqref:`eq_mdl-nonnormal-example`), $\boldsymbol\Lambda=\operatorname{diag}(0.9,0.8)$ 을 같은 고윳값을 갖는 정규 행렬이라 합시다.
    1. :eqref:`eq_mdl-pseudospectrum` 에 적힌 두 집합이 같음을 증명하십시오. 먼저 $\sigma_{\min}(\mathbf X)=\min_{\|\mathbf x\|=1}\|\mathbf X\mathbf x\|$ 라 할 때 $\|(z\mathbf I-\mathbf A)^{-1}\|_2=1/\sigma_{\min}(z\mathbf I-\mathbf A)$ 임을 보이십시오. 한쪽 포함 관계를 보이려면 $\sigma=\sigma_{\min}(z\mathbf I-\mathbf A)$ 에 대해 $(z\mathbf{I}-\mathbf{A})\mathbf{v}=\sigma\mathbf{u}$ 를 만족하는 단위 벡터 $\mathbf u$, $\mathbf v$ 를 택해 $z$ 가 $\mathbf{A}+\sigma\mathbf{u}\mathbf{v}^*$ 의 고윳값임을 보이십시오. 반대쪽 포함 관계는 $\mathbf A+\mathbf E$ 의 고유벡터 $\mathbf x$ 에 $(z\mathbf I-\mathbf A)\mathbf x=\mathbf E\mathbf x$ 를 적용하십시오. :numref:`subsec_mdl-pseudospectra` 에 출력된 리졸벤트 노름을 사용할 때, 얼마나 큰 섭동이 있어야 $z=1$ 이 섭동된 $\mathbf{M}$ 의 고윳값이 되며, $\boldsymbol\Lambda$ 에서는 얼마나 커야 합니까?
    1. 모든 $k\ge0$ 에 대해 $\|\mathbf{A}^k\|_2\le K_0$ 이라 가정합시다. $|z|>1$ 에서 급수 $\sum_{k\ge0}\mathbf{A}^k/z^{k+1}$ 이 $(z\mathbf{I}-\mathbf{A})^{-1}$ 로 수렴함을 보이고, 이로부터 다음을 결론지으십시오:

       $$
       \sup_{k\ge0}\|\mathbf{A}^k\|_2\;\ge\;K(\mathbf{A})=\sup_{|z|>1}\,(|z|-1)\,\|(z\mathbf{I}-\mathbf{A})^{-1}\|_2 .
       $$

       양 $K(\mathbf{A})$ 를 크라이스 상수(Kreiss constant)라 부릅니다. 이 하한을 유사 스펙트럼 용어로 다시 서술하십시오. 만일 $\Lambda_\varepsilon(\mathbf{A})$ 가 단위원 바깥으로 거리 $\delta$ 만큼 떨어진 점을 포함한다면 $\mathbf{A}$ 의 어떤 거듭제곱은 적어도 얼마나 커야 합니까?
    1. $|z|>1$ 인 점 $z$ 들의 격자 위에서 수치적으로 $K(\mathbf{M})$ 을 평가하고, :numref:`subsec_mdl-transient-growth` 에 출력된 최대 $\|\mathbf{M}^k\|_2$ 와 비교하십시오. 또한 $K(\boldsymbol\Lambda)$ 를 손으로 구하십시오.
   :exlabel:`ex_mdl-eigendecomposition-pseudospectra-transient-growth`

<!--en:3196912e-->
1. [code] **페이지랭크의 감쇠.** ● $\mathbf{P}$ 를 열 확률 $n\times n$ 행렬이라 하고, $0<\alpha<1$ 에 대해 $\mathbf{G}=\alpha\mathbf{P}+(1-\alpha)\tfrac1n\mathbf{1}\mathbf{1}^\top$ 를 :numref:`subsec_mdl-pagerank` 의 감쇠 행렬이라 합시다.
    1. $\mathbf{P}\mathbf{x}=\lambda\mathbf{x}$ 일 때 $\lambda\neq1$ 이면 언제나 $\mathbf{1}^\top\mathbf{x}=0$ 임을 보이고, $\mathbf{1}^\top\mathbf{x}=0$ 이면 언제나 $\mathbf{G}\mathbf{x}=\alpha\lambda\mathbf{x}$ 임을 보이십시오.
    1. 링크들이 단절된 주머니들로 쪼개져 있을 때처럼 $\mathbf{P}$ 의 고윳값 $1$ 은 중복근일 수 있습니다. 모든 열 확률 행렬 $\mathbf P$ 가 고윳값 1에 대해 음이 아닌 고유벡터(정상 분포)를 갖는다는 사실은 증명 없이 사용해도 좋습니다. 이 고유공간 안에서 $\mathbf{1}^\top\mathbf{x}=0$ 을 만족하는 벡터 $\mathbf{x}$ 들이 고유공간보다 차원이 1 작은 부분 공간을 이룸을 보이십시오. 이로부터 대각화 가능한 $\mathbf{P}$ 에 대해 $\mathbf{G}$ 의 고윳값들이 $1$ 과 $\alpha\lambda_2(\mathbf{P}),\ldots,\alpha\lambda_n(\mathbf{P})$ 임을 유도하여 :citet:`Haveliwala.Kamvar.2003` 의 상한 $|\lambda_2(\mathbf{G})|\le\alpha$ 를 도출하십시오.
    1. 네 페이지가 $1\to2\to3\to4\to1$ 처럼 순환으로 연결되어 있다고 합시다. 링크 행렬 $\mathbf{P}$ 의 고윳값들을 구하고, 페이지 $1$ 에서 시작한 감쇠 없는 거듭제곱 반복이 왜 결코 수렴하지 않는지 설명하십시오.
    1. $\alpha=0.85$ 와 (c)의 순환 그래프에서 페이지 $1$ 부터 시작해 $\mathbf{G}$ 에 거듭제곱 반복을 실행하고, 정상 분포까지의 $\ell_1$ 거리가 $10^{-8}$ 아래로 떨어질 때까지의 반복 횟수를 세어 (b)의 예측식 $0.85^k\le10^{-8}$ 과 비교하십시오.
    1. :numref:`subsec_mdl-pagerank` 의 3페이지 예제에서 고윳값 1을 제외한 $\mathbf G$ 의 고윳값들이 $\mathbf P$ 의 고윳값의 $\alpha$ 배이며 정상 분포가 $(0.3,0.4,0.3)$ 에서 약 $(0.303,0.394,0.303)$ 으로 이동함을 수치적으로 확인하십시오. 감쇠는 왜 분포를 균등 분포 쪽으로 끌어당깁니까?
   :exlabel:`ex_mdl-eigendecomposition-pagerank-damping`

<!--en:693ae722-->
1. [code] **무작위 행렬 곱의 랴푸노프 지수.** ●● 팬인(fan-in) 초기화 시점 심층 신경망 야코비 행렬의 선형 모델로서 $\mathbf{D}_1,\mathbf{D}_2,\ldots$ 가 독립 $\mathcal{N}(0,1/n)$ 원소를 갖는 독립 $n\times n$ 행렬들이고, $\mathbf{x}_0$ 이 단위 벡터라 합시다. :numref:`subsec_mdl-random-matrices` 에 의해 큰 $n$ 에서 각 인자의 스펙트럼 반경은 $1$ 에 가깝습니다. :numref:`subsec_mdl-jacobian-products` 에서는 이 곱의 성장을 푸르스텐베르크–케스텐(Furstenberg–Kesten) 정리에 의해 확률 1로 존재하는 최대 랴푸노프 지수

   $$
   \mu=\lim_{T\to\infty}\frac1T\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|,
   $$

   로 요약했습니다.
    1. 고정된 모든 $\mathbf{x}$ 에 대해 $\mathbb{E}\|\mathbf{D}\mathbf{x}\|^2=\|\mathbf{x}\|^2$ 임을 보여 이 스케일링이 평균적으로 제곱 노름을 보존함을 확인하십시오.
    1. 반복 벡터 $\mathbf{x}_t=\mathbf{D}_t\cdots\mathbf{D}_1\mathbf{x}_0$ 에 대해 $\mathbf{u}_0=\mathbf{x}_0$, $\mathbf{u}_t=\mathbf{x}_t/\|\mathbf{x}_t\|$ 라 둡시다. $\mathbf{D}_1,\ldots,\mathbf{D}_{t-1}$ 이 주어졌을 때 $n\|\mathbf{D}_t\mathbf{u}_{t-1}\|^2$ 은 어떤 분포를 따릅니까? 이 답을 이용해 $\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|$ 를 독립 항들의 합으로 쓰십시오. 다이감마 함수(digamma function) $\psi$ 에 대한 항등식 $\mathbb{E}\log\chi^2_n=\psi(n/2)+\log2$ 를 사용하여 :citet:`Cohen.Newman.1984` 의 닫힌 공식을 유도하십시오:

       $$
       \mu=\tfrac12\bigl(\psi(n/2)+\log2-\log n\bigr).
       $$

    1. (a)가 성립함에도 모든 $n$ 에 대해 $\mu<0$ 임을 보이십시오. 오일러 상수 $\gamma_{\textrm{E}}\approx0.5772$ 에 대한 $\psi(1/2)=-\gamma_{\textrm{E}}-2\log2$ 를 사용해 $n=1$ 일 때의 $\mu$ 를 닫힌 형태로 구하고, $\psi(x)=\log x-\tfrac1{2x}+O(x^{-2})$ 을 사용해 큰 $n$ 에서 $\mu\approx-1/(2n)$ 임을 보이십시오.
    1. $n\in\{1,2,5,50\}$ 에 대해 재정규화를 곁들여 $T=10^4$ 스텝을 시뮬레이션하고, 측정된 지수를 (b)의 공식 및 개별 인자 스펙트럼 반경의 로그, 최대 특잇값의 로그와 각각 비교하십시오. 이 초기화를 사용한 폭 $50$, 깊이 $100$ 인 선형 신경망에서 전형적인 입력은 몇 배로 수축합니까? 이 비교 결과는 :numref:`subsec_mdl-jacobian-products` 의 세 가지 양에 대해 무엇을 시사합니까?
   :exlabel:`ex_mdl-eigendecomposition-lyapunov-random-products`

<!--en:fb71d175-->
[토론](https://d2l.discourse.group/t/36876)

<!--en:6a644630-->
실전에서의 스펙트럼<br>**게르시고린 원판 · 거듭제곱 반복과 페이지랭크 · 비정규 과도 성장 · 야코비 행렬 곱 · 무작위 행렬**

<!--en:363792c5-->
::: {.slide title="수십억 행 행렬과 오해를 부르는 고윳값"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:02f75663-->
- **$O(n^3)$ 분해를 불허하는 규모:** 웹이나 대규모 언어 모델 규모에서는 행렬–벡터 곱 $\mathbf{A}\mathbf{v}$ 만 감당할 수 있다.

<!--en:faea6a4b-->
- **유한 스텝 과도 성장:** 모든 $|\lambda_i| < 1$ 이더라도 비정규 거듭제곱 $\|\mathbf{M}^k\|_2$ 는 감쇠하기 전에 열 배 이상 부풀어 오를 수 있다.

<!--en:5518b10c-->
- **매 스텝 바뀌는 BPTT 야코비 행렬:** 순환 역전파는 개별 고윳값이 아무것도 보장하지 못하는 $T$ 개의 서로 다른 행렬 $\mathbf{D}_1^\top\cdots\mathbf{D}_T^\top$ 을 곱한다.

<!--en:75657658-->
::: {.slide title="원소들로부터 고윳값 범위를 묶는 게르시고린 원판"}

<!--en:f76e120b-->
[고윳값 위치 파악]{.kicker}

<!--en:debe8bad-->
- **행 합 원판:** $\mathbf{A}$ 의 각 행 $i$ 마다 중심이 $a_{ii}$ 이고 반지름이 $r_i = \sum_{j \neq i} |a_{ij}|$ 인 원판 $\mathcal{D}_i$ 를 정의한다.

<!--en:3b253ada-->
- **세 줄 증명:** $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ 이고 $|v_i| = \max_j |v_j| > 0$ 이면 $i$ 행에서 $(\lambda - a_{ii})v_i = \sum_{j \neq i} a_{ij}v_j$ 이므로 다음이 성립한다:
  $$|\lambda - a_{ii}| \le \sum_{j \neq i} |a_{ij}|\,\frac{|v_j|}{|v_i|} \le r_i$$

<!--en:4068d52a-->
- **연결 성분과 대각 우세성:** 서로소인 $m$ 개 원판 모임은 $m$ 개의 고윳값을 가두며, 모든 $i$ 에서 $a_{ii} > r_i$ 이면 $0 \notin \bigcup_i \mathcal{D}_i$ 이어서 $\mathbf{A}$ 는 가역(대칭이면 양의 정부호)이다.

<!--en:6b25c62d-->
::: {.slide title="3×3 행렬에서 게르시고린 원판 검증하기"}

<!--en:f76e120b-2-->
[고윳값 위치 파악]{.kicker}

<!--en:2d7278cd-->
$\mathbf{A} = \left(\begin{smallmatrix}4&1&0\\-1&4&0.5\\0.5&0&1\end{smallmatrix}\right)$ 에서 $4$ 주위의 겹치는 두 원판은 복소 켤레쌍 $3.99 \pm 0.96i$ 를 가두고, $1$ 주위의 고립된 원판은 $1.03$ 을 가둔다:

<!--en:21d294f6-->
**예리한 경계:** 복소 고윳값들은 중심 $4$ 에서 거리 $0.96$ 에 놓여 첫 번째 원판의 반지름 $1$ 테두리에 거의 닿는다.

<!--en:94379014-->
::: {.slide title="지배적 고유쌍을 추출하는 거듭제곱 반복"}

<!--en:69eb0e75-->
[대규모 고윳값 계산]{.kicker}

<!--en:6d55e295-->
- **반복 곱셈과 정규화:** $|\lambda_1| > |\lambda_2| \ge \cdots \ge |\lambda_n|$ 이고 $\mathbf{v}_0 = \sum_i c_i\mathbf{v}_i$ 에서 $c_1 \neq 0$ 일 때 $\lambda_1^k$ 을 묶어 내면 다음과 같다:
  $$\mathbf{A}^k\mathbf{v}_0 = \lambda_1^k\Bigl(c_1\mathbf{v}_1 + \sum_{i \ge 2} c_i\Bigl(\frac{\lambda_i}{\lambda_1}\Bigr)^k \mathbf{v}_i\Bigr)$$

<!--en:905f40ba-->
- **선형 방향 수렴률 ($|\lambda_2/\lambda_1|^k$):** $\mathbf{v}_{k+1} = \mathbf{A}\mathbf{v}_k / \|\mathbf{A}\mathbf{v}_k\|$ 로 정규화하면 $\mathbf{v}_k$ 가 등비 비율 $|\lambda_2/\lambda_1|$($\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 에서 스텝당 $1/3$)로 $\mathbf{v}_1$ 에 정렬된다.

<!--en:9d267347-->
- **제곱 레일리 수렴률 ($|\lambda_2/\lambda_1|^{2k}$):** 대칭 행렬 $\mathbf{A}$ 에서는 직교 고유벡터 덕분에 각도 오차 $\delta$ 가 $R(\mathbf{v}_k)$ 를 오직 $O(\delta^2)$ 만큼만 이동시킨다($\mathbf{S}$ 에서 스텝당 $1/9$).

<!--en:d9168e09-->
::: {.slide title="코드로 보는 거듭제곱 반복과 실패 조건"}

<!--en:9a5869a5-->
[거듭제곱 반복]{.kicker}

<!--en:0617b8d9-->
양수 $5 \times 5$ 행렬에서는 거듭제곱 반복 200스텝 만에 $|\lambda_1|$ 을 소수점 10자리까지 복원하지만, 최상위 고윳값이 복소 켤레쌍인 행렬에서는 방향이 안착하지 않는다:

<!--en:2c28ae53-->
**양수 행렬 대 가우시안 행렬:** 무작위 $5 \times 5$ 추출 $10{,}000$ 회에서 균등 양수 행렬은 $100\%$ 확률로 엄격히 지배적인 실수 고윳값을 갖는 반면(간격 비율 $0.14$–$0.37$), 표준 가우시안 행렬은 $\sim 40\%$ 확률로 복소 지배 켤레쌍을 가져 노름 비율이 끝없이 진동한다.

<!--en:27aac536-->
::: {.slide title="페이지랭크와 페론–프로베니우스 정리"}

<!--en:4c92166b-->
[웹 규모 고유벡터]{.kicker}

<!--en:e579a3e5-->
- **페론–프로베니우스 정리:** 모든 원소가 엄격한 양수인 행렬은 양수 고유벡터를 갖는 유일한 실수 엄격 지배 고윳값 $\lambda_1 = \rho(\mathbf{A})$ 를 가진다.

<!--en:00a3ec43-->
- **감쇠 구글 행렬 ($\alpha = 0.85$):** 열 확률 행렬 $\mathbf{P}$ 에 균등 순간이동을 섞은 $\mathbf{G} = \alpha\mathbf{P} + (1-\alpha)\tfrac{1}{n}\mathbf{1}\mathbf{1}^\top$ 는 막다른 길과 순환을 깨고 $|\lambda_2(\mathbf{G})| \le 0.85$ 를 보장한다.

<!--en:a0b7fd87-->
- **희소 스윕:** $\mathbf{G}\mathbf{p} = \alpha\mathbf{P}\mathbf{p} + \tfrac{1-\alpha}{n}\mathbf{1}$ 을 간선 수에 비례하는 $O(\text{edges})$ 연산으로 평가한다.

<!--en:a9f1a7cf-->
::: {.slide title="스펙트럼 반경은 오직 먼 극한만 지배한다"}

<!--en:9248b6ab-->
[반복과 안정성]{.kicker}

<!--en:4888cdff-->
- **겔판트 공식:** $\rho(\mathbf{A}) = \max_i |\lambda_i| = \lim_{k\to\infty} \|\mathbf{A}^k\|^{1/k}$ 는 점근적인 $k \to \infty$ 성장률만 정한다.

<!--en:235ccd88-->
- **유한 $k$ 에서 $\rho \le 1$ 이 불충분한 이유:** 전단 $\mathbf{T}$ 는 $\rho = 1$ 이지만 $\|\mathbf{T}^k\|_2 \sim k \to \infty$ 로 발산하고, $\mathbf{J}_2(0.99)$ 는 $\rho = 0.99 < 1$ 이지만 $k = 100$ 에서 $37$ 까지 치솟는다.

<!--en:614a4031-->
::: {.slide title="정규 행렬 대 비정규 행렬의 증폭"}

<!--en:77049e3b-->
[정규 대 비정규 선형 변환]{.kicker}

<!--en:1f9bb4bd-->
- **정규 행렬 ($\mathbf{A}^\top\mathbf{A} = \mathbf{A}\mathbf{A}^\top$):** 유니터리 고유기저 $\mathbf{A} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^*$ 덕분에 모든 스텝 $k$ 에서 $\|\mathbf{A}^k\|_2 = \rho(\mathbf{A})^k$ 가 성립한다.

<!--en:9f12ec49-->
- **비정규 상한:** 고유벡터들이 직교하지 않을 때는 $\|\mathbf{A}^k\|_2 \le \kappa_2(\mathbf{V})\rho(\mathbf{A})^k$ 가 된다.

<!--en:35e37ed0-->
- **상쇄의 풀림:** 거의 평행한 고유벡터($\kappa_2(\mathbf{V}) \gg 1$)들은 $k = 0$ 에서 서로 상쇄되던 거대한 성분들이 유한 $k$ 에서 어긋나며 증폭을 일으킨다.

<!--en:6118cb1f-->
::: {.slide title="거의 평행한 고유벡터가 부르는 과도 성장"}

<!--en:dbba610a-->
[비정규 동역학]{.kicker}

<!--en:ee57fef8-->
- **단위 원판 내부의 서로 다른 고윳값:** $\mathbf{M} = \left(\begin{smallmatrix}0.9&4\\0&0.8\end{smallmatrix}\right)$ 은 $\lambda_1 = 0.9$, $\lambda_2 = 0.8$ 을 갖지만 두 고유벡터 $\mathbf{v}_1 = (1, 0)$ 과 $\mathbf{v}_2 = (-40, 1)$ 사이 각도가 불과 $1.4^\circ$ 이다.

<!--en:8e39f269-->
- **상쇄의 풀림:** $\mathbf{e}_2 = (0, 1) = 40\mathbf{v}_1 + \mathbf{v}_2$ 로 쓰면 다음을 얻는다:
  $$\mathbf{M}^k\mathbf{e}_2 = \begin{bmatrix}40(0.9^k - 0.8^k) \\ 0.8^k\end{bmatrix}$$

<!--en:47f4a7ef-->
- **$k = 6$ 에서의 10배 정점:** $0.8^k$ 이 $0.9^k$ 보다 더 빨리 감쇠하므로 차이가 벌어져 $\|\mathbf{M}^6\|_2 \approx 10.8$ 에서 정점을 찍은 뒤 감쇠한다.

<!--en:8a6d6298-->
::: {.slide title="코드로 비교하는 비정규 행렬 M 대 정규 행렬 Λ"}

<!--en:dbba610a-2-->
[비정규 동역학]{.kicker}

<!--en:5172015d-->
$\mathbf{M} = \left(\begin{smallmatrix}0.9&4\\0&0.8\end{smallmatrix}\right)$ 과 $\boldsymbol{\Lambda} = \operatorname{diag}(0.9, 0.8)$ 은 고윳값이 완전히 같지만, $\boldsymbol{\Lambda}^k$ 는 1스텝부터 단조 수축하는 반면 $\mathbf{M}^k$ 는 열 배 이상 증폭된다:

<!--en:5b4b919d-->
::: {.slide title="유사 스펙트럼과 고윳값 민감도"}

<!--en:f3abd0d1-->
[비정규성 진단]{.kicker}

<!--en:39d21b5e-->
- **$\varepsilon$-유사 스펙트럼 $\Lambda_\varepsilon(\mathbf{A})$:** 어떤 섭동 $\|\mathbf{E}\|_2 \le \varepsilon$ 에 대해 $\mathbf{A} + \mathbf{E}$ 의 고윳값이 되는 모든 $z \in \mathbb{C}$ 의 집합이며, 동치 조건으로 리졸벤트 노름이 다음을 만족하는 집합이다:
  $$\|(z\mathbf{I} - \mathbf{A})^{-1}\|_2 \ge \frac{1}{\varepsilon}$$

<!--en:cb394462-->
- **정규 원판 대 비정규 돌출:** $z = 1$ 에서 $\|(\mathbf{I} - \boldsymbol{\Lambda})^{-1}\|_2 = 1/(1 - 0.9) = 10$ 인 반면 $\|(\mathbf{I} - \mathbf{M})^{-1}\|_2 = 200.3$ 이어서 $\varepsilon \approx 0.005$ 크기의 미세한 섭동만으로도 $\mathbf{M}$ 의 고윳값이 단위원 위로 밀려난다.

<!--en:0c305e28-->
::: {.slide title="순환 신경망에서 매 스텝 바뀌는 야코비 행렬들의 곱"}

<!--en:6e8ced2d-->
[시간을 통한 역전파]{.kicker}

<!--en:c6bc1682-->
- **변화하는 BPTT 야코비 행렬:** 역전파는 스텝마다 서로 다른 $T$ 개의 행렬 $\nabla_{\mathbf{h}_0}\mathcal{L} = \mathbf{D}_1^\top\mathbf{D}_2^\top\cdots\mathbf{D}_T^\top\nabla_{\mathbf{h}_T}\mathcal{L}$ 을 곱한다.

<!--en:51a52ce8-->
- **스펙트럼 반경이 0이어도 폭발 가능:** 멱영 행렬 $\mathbf{D}_1 = \left(\begin{smallmatrix}0&2\\0&0\end{smallmatrix}\right)$ 과 $\mathbf{D}_2 = \left(\begin{smallmatrix}0&0\\2&0\end{smallmatrix}\right)$ 는 둘 다 $\rho = 0$ 이지만, 곱 $\mathbf{D}_2\mathbf{D}_1 = \operatorname{diag}(0, 4)$ 는 $\rho = 4$ 여서 $4^{T/2}$ 으로 폭발한다.

<!--en:2a03068a-->
::: {.slide title="반복 선형 변환을 다루는 세 가지 척도"}

<!--en:b054dd38-->
[안정성 위계]{.kicker}

<!--en:0dd4b945-->
- **스펙트럼 반경 $\rho(\mathbf{A})$:** *단일 고정* 행렬 거듭제곱의 점근적 $k \to \infty$ 성장률.

<!--en:f330e47e-->
- **스펙트럼 노름 $\|\mathbf{A}\|_2 = \sigma_1$:** 최악 1-스텝 신축률; 유한 곱을 $\|\mathbf{D}_T\cdots\mathbf{D}_1\|_2 \le \prod_t \|\mathbf{D}_t\|_2$ 로 상한 짓는다.

<!--en:362b268a-->
- **최대 랴푸노프 지수 $\mu$:** 변화하는 행렬들의 장기 지수 성장률 $\lim_{T\to\infty}\frac{1}{T}\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|$.

<!--en:5fd65042-->
::: {.slide title="초기화 시점의 무작위 가중치 행렬"}

<!--en:35911c1c-->
[무작위 행렬 이론]{.kicker}

<!--en:40ce8d1d-->
- **원 법칙 대 $2\times$ 신축:** $n \times n$ 가우시안 행렬은 $\rho(\mathbf{A}) \approx \sqrt{n}$ 이지만 최대 신축률은 $\|\mathbf{A}\|_2 \approx 2\sqrt{n}$ 이다.

<!--en:bcc5f510-->
- **깊은 곱의 역설 ($\mu < 0$):** 팬인 스케일링 $\mathcal{N}(0, 1/n)$ 은 $\mathbb{E}\|\mathbf{D}\mathbf{x}\|^2 = \|\mathbf{x}\|^2$ 을 보존하지만, $\log$ 의 오목성 때문에 깊은 곱은 $\mu \approx -1/(2n)$ 비율로 수축한다.

<!--en:7f1e7b86-->
::: {.slide title="딥러닝에 다음 단계로 특잇값이 필요한 이유"}

<!--en:fc9c4e1c-->
[SVD로의 연결]{.kicker}

<!--en:5718d64b-->
- **고윳값이 메우지 못하는 네 가지 빈틈:** 직사각 층($m \neq n$), 결함 전단 행렬, 비정규 과도 성장, 무작위 가우시안 가중치의 $2\times$ 신축 간극.

<!--en:1a3806a6-->
- **SVD 해법 (§{sec_mdl-svd-low-rank}):** 별도의 정규직교 입력 기저($\mathbf{V}$)와 출력 기저($\mathbf{U}$)를 사용하여 *모든* 행렬을 음이 아닌 신축률 $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$ 으로 분해한다.

<!--en:c1b2f971-->
::: {.slide title="개념 점검: 원판, 거듭제곱 반복, 안정성"}

<!--en:26a317d8-->
[개념 점검]{.kicker}

<!--en:548ea2c8-->
1. **게르시고린 가역성:** 행렬식을 계산하지 않고 게르시고린 원판만으로 $\mathbf{A} = \left(\begin{smallmatrix}5&-1&1\\2&6&-1\\0&1&4\end{smallmatrix}\right)$ 이 가역임을 한눈에 설명하라.

<!--en:492f2992-->
2. **거듭제곱 반복 수렴률:** 고윳값이 $\lambda_1 = 3$, $\lambda_2 = 1$ 인 대칭 행렬 $\mathbf{S}$ 에서 레일리 몫 오차 $3 - R(\mathbf{v}_k)$ 는 거듭제곱 반복 스텝마다 몇 분의 1로 줄어드는가?

<!--en:a6dbd879-->
3. **스펙트럼 반경 대 노름:** $\rho(\mathbf{A}) \le 1$ 이면 모든 $k \ge 1$ 에서 $\|\mathbf{A}^k\|_2$ 가 유계로 유지되는가? $2 \times 2$ 반례를 제시하라.

<!--en:32f0878e-->
**정답:**
**1.** 세 행 원판의 중심은 $5, 6, 4$ 이고 반지름은 $2, 3, 1$ 이다. 모든 행에서 $a_{ii} > r_i$ 이므로 모든 원판이 $\operatorname{Re}(z) \ge 3 > 0$ 에 놓여 $0$ 이 고윳값일 수 없고 따라서 $\mathbf{A}$ 는 가역이다.
**2.** 방향 오차는 스텝당 $|\lambda_2/\lambda_1| = 1/3$ 씩 줄어들고, 레일리 몫 오차는 제곱 속도인 스텝당 $(1/3)^2 = 1/9$ 로 줄어든다.
**3.** 아니요: 결함 전단 행렬 $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 은 $\rho(\mathbf{T}) = 1$ 이지만 $\mathbf{T}^k = \left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ 이어서 $\|\mathbf{T}^k\|_2 \sim k \to \infty$ 로 발산한다.

<!--en:00ace665-->
::: {.slide title="요약: 실전에서의 스펙트럼"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:e125323f-->
- **고윳값 위치 파악 및 추출:** 게르시고린 원판은 $O(n^2)$ 에 스펙트럼 범위를 묶고, 거듭제곱 반복은 $|\lambda_2/\lambda_1|^k$ 으로 수렴하며, 페이지랭크 감쇠는 $|\lambda_2(\mathbf{G})| \le 0.85$ 를 보장한다.

<!--en:abed2638-->
- **고윳값 너머의 안정성:** 비정규 행렬은 최대 $\kappa_2(\mathbf{V})\rho(\mathbf{A})^k$ 까지 커지고, 변화하는 BPTT 야코비 행렬에는 스펙트럼 노름과 게이트가 필요하며, 가우시안 행렬은 $2\sqrt{n}$ 배로 늘린다.
