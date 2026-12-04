<!--en:57266ae0-->
# 고윳값 분해

<!--en:f32cc06a-->
:numref:`sec_mdl-linear-maps` 에서는 행렬을 한 번 적용할 때 공간에 어떤 작용을 하는지 물었습니다. 그러나 머신러닝의 수많은 계산은 동일한 행렬을 거듭해서 적용합니다. 층들이 모두 같은 심층 선형 신경망은 50개 층을 거친 뒤 $\mathbf A^{50}\mathbf x$ 를 계산하고, 이차 목적 함수 위에서의 경사 하강법은 매 스텝마다 오차에 동일한 고정 행렬을 곱합니다. 각 경우에서 신호가 커지는지, 소멸하는지, 아니면 일정한 값으로 수렴하는지, 그리고 그 속도가 얼마나 빠른지를 알고 싶습니다. 행렬 거듭제곱을 직접 곱해 보면 숫자는 나오지만 왜 그런 결과가 나오는지는 설명해 주지 않습니다.

<!--en:0639cfe4-->
두 웹 페이지 사이의 무작위 보행(random walk)이 이 질문의 가장 작은 축소판입니다. 페이지 1에 있는 서퍼가 각각 $1/2$ 의 확률로 페이지 1에 머물거나 페이지 2로 클릭해 이동하고, 페이지 2에서는 $3/4$ 의 확률로 머물며 $1/4$ 의 확률로 페이지 1로 돌아온다고 합시다. $k$ 번 클릭한 뒤 각 페이지에 있을 확률을 담은 벡터를 $\mathbf p_k$ 라 하면, 클릭할 때마다 이 벡터에 다음 고정 행렬이 곱해집니다.

<!--en:2c3b1c80-->
이 행렬의 각 열은 해당 페이지에서 나가는 클릭 확률들을 기록하므로 합이 1입니다. $\mathbf p_0=(1,0)$ 으로 페이지 1에서 출발하면 처음 몇 번의 분포는 $(0.5,0.5)$, $(0.375,0.625)$, $(0.344,0.656)$, $(0.336,0.664)$ 로 변합니다. 클릭을 거듭할수록 변화량이 줄어들어 마치 보행이 고정된 분포로 안착하는 것처럼 보입니다. 50번 클릭한 뒤 서퍼는 어디에 있으며, 분포는 얼마나 빠르게 수렴할까요? 페이지랭크(PageRank)는 웹 전체에 대해 바로 이와 똑같은 질문을 던집니다.

<!--en:7d044185-->
핵심 비결은 행렬이 단순히 숫자를 곱하는 것처럼 작용하는 몇 개의 특별한 방향, 즉 고유벡터들의 좌표계로 시작 벡터를 다시 쓰는 것입니다. 그 좌표계에서는 각 성분이 스칼라 거듭제곱 $\lambda^k$ 으로 저마다 독립적으로 진화합니다.

<!--en:b70522ee-->
:numref:`sec_linear-algebra` 에서는 이미 행렬이 오직 늘리거나 줄이기만 하는 방향으로서 고유벡터를 만났습니다. 대칭 행렬 $\mathbf S=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 는 $(1,1)$ 을 3배로, $(1,-1)$ 을 1배로 스케일링하며, 임의의 대칭 행렬에 대해 $\mathbf A^k\mathbf x=\sum_i c_i\lambda_i^k\mathbf v_i$ 가 성립했습니다. 여기서는 대칭성 가정을 내려놓습니다. 임의의 정사각 행렬의 고윳값을 구하는 법을 배우고, 완전한 고유벡터 집합이 언제 존재하며 존재하지 않을 때는 무엇이 이를 대체하는지 살펴본 뒤, 왜 대칭성이 그토록 많은 성질을 보장하는지 증명합니다.

<!--en:7eca0eaa-->
세 가지 결과가 가장 큰 비중을 차지합니다. $\mathbf A^k\mathbf x$ 의 고유벡터 전개식(:eqref:`eq_mdl-eig-power-expansion`), 스펙트럼 정리, 그리고 제곱들의 가중치 합으로 쓴 이차 형식(:eqref:`eq_mdl-quadform`)입니다. 바쁜 독자라면 :numref:`subsec_mdl-diagonalization` 에서 곧바로 :numref:`subsec_mdl-spectral-theorem` 의 내용으로 건너뛰어도 좋습니다. 행렬이 클 때 고윳값의 위치를 파악하고 계산하는 방법과 고윳값만 믿다가 오판할 수 있는 상황이라는 두 가지 실전 질문은 :numref:`sec_mdl-spectra-in-practice` 에서 다룹니다. 이 절 전체에서는 실수 행렬이 복소수 고윳값을 가질 때 복소수 고윳값을 그대로 반환하는 NumPy의 `eig` 함수를 사용해 계산합니다.

<!--en:9e830aa9-->
## 고윳값과 대각화

<!--en:bbd9d45a-->
### 고유벡터와 고윳값

<!--en:3fb5db39-->
특정 입력 벡터들은 마치 행렬 $\mathbf P$ 가 단일 숫자인 것처럼 크기만 재스케일링됩니다. $(1,2)$ 에 $\mathbf P$ 를 적용하면 $\mathbf P(1,2)=(\tfrac12+\tfrac12,\ \tfrac12+\tfrac32)=(1,2)$ 가 되어 전혀 변하지 않고, $(1,-1)$ 에 $\mathbf P$ 를 적용하면 $(\tfrac12-\tfrac14,\ \tfrac12-\tfrac34)=\tfrac14(1,-1)$ 이 됩니다. 첫 번째 방향을 따라서는 $\mathbf P$ 가 $1$ 을 곱하고, 두 번째 방향을 따라서는 $1/4$ 을 곱합니다.

<!--en:7547fdec-->
일반적으로 정사각 행렬 $\mathbf A$ 에 대해 영벡터가 아닌 벡터 $\mathbf v$ 와 대응하는 스칼라 $\lambda$ 가 다음 식을 만족할 때 각각 *고유벡터*(eigenvector)와 *고윳값*(eigenvalue)이라 부릅니다.

<!--en:8f490631-->
기하학적으로 $\mathbf A$ 는 고유벡터를 배율 $\lambda$ 만큼 늘리거나 줄이기만 하며, $\lambda<0$ 일 때는 방향을 반대로 뒤집습니다. 서퍼 행렬 $\mathbf P$ 의 고유쌍(eigenpair) $(\lambda,\mathbf v)$ 는 $(1,(1,2))$ 와 $(\tfrac14,(1,-1))$ 입니다. 영벡터는 모든 $\lambda$ 에 대해 자명하게 :eqref:`eq_mdl-eigpair` 의 등식을 만족하므로 고유벡터에서 제외합니다. 다만 고정된 $\lambda$ 에 대한 $\mathbf A\mathbf v=\lambda\mathbf v$ 의 모든 해에 영벡터 $\mathbf 0$ 을 합친 집합은 선형 부분 공간을 이루며, 이를 $\lambda$ 의 *고유공간*(eigenspace)이라 부릅니다.

<!--en:1ad31c5d-->
반면 고윳값 $\lambda=0$ 은 완전히 유효합니다. 영벡터가 아닌 어떤 $\mathbf v$ 에 대해 $\mathbf A\mathbf v=\mathbf 0$ 임을 뜻하므로, 정사각 행렬이 특이 행렬일 필요충분조건은 $0$ 이 그 고윳값 중 하나인 것입니다. 또한 실수 행렬에 실수 고유벡터가 하나도 없을 수도 있다는 점에 유의합시다. $90^\circ$ 회전은 평면 위의 영벡터 아닌 모든 방향을 돌려놓으며, 그 고윳값은 복소수가 됩니다(:numref:`subsec_mdl-complex-rotation` 에서 다룹니다).

<!--en:21f79e0e-->
가역 $2\times2$ 행렬이 단위 원에 작용해 만드는 타원의 축을 고유벡터와 혼동하기 쉽습니다. :numref:`fig_mdl-la-eig-ellipse` 에서 두 개념이 왜 다른지를 보여 줍니다. 대칭 행렬 $\mathbf S$ 에서는 실제로 고유벡터들이 타원의 축을 따라 놓입니다. 그러나 상삼각 행렬 $\left(\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right)$ 에서는 그렇지 않습니다. 고유벡터는 $\lambda=1$ 인 $(1,0)$ 과 $\lambda=2$ 인 $(1,1)$ 인 반면, 타원의 축은 $58^\circ$ 와 $-32^\circ$ 를 가리킵니다(:numref:`sec_mdl-svd-low-rank` 에서 계산법을 보입니다). 타원의 축은 가장 크게 늘어나고 가장 작게 늘어나는 방향을 표시하는 반면, 고유벡터는 전혀 회전하지 않는 방향을 표시합니다. :numref:`subsec_mdl-spectral-theorem` 의 스펙트럼 정리가 증명하듯 대칭 행렬에서는 이 두 방향 집합이 언제나 일치하지만 일반 행렬에서는 일치할 필요가 없습니다.

<!--en:a18eae54-->
![단위 원(점선)과 그 상(파란색). 왼쪽: 대칭 행렬 $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 에서는 단위 고유벡터(초록색)들이 타원의 축을 따라 놓이며 그 상(빨간색)들은 3배와 1배로 스케일링된다($\lambda=1$ 에서는 두 화살표가 겹친다). 오른쪽: 상삼각 행렬 $\left(\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right)$ 에서는 고유벡터 $(1,0)$ 과 $(1,1)$ 이 타원의 축(회색)과 정렬되지 않는다.](../img/mdl-la-eig-ellipse.svg)

<!--en:be5929af-->
### 특성다항식

<!--en:a3f12851-->
$\mathbf P$ 의 고유벡터는 눈대중으로 찾아냈지만, 행렬이 커지면 그런 방식으로는 멀리 가지 못합니다. 임의의 정사각 행렬의 고윳값을 체계적으로 구하기 위해 :eqref:`eq_mdl-eigpair` 의 $\lambda\mathbf v$ 를 좌변으로 이항하고 $\mathbf v$ 로 묶어 봅시다.

<!--en:187a344a-->
영벡터가 아닌 해 $\mathbf v$ 가 존재할 필요충분조건은 $\mathbf A-\lambda\mathbf I$ 가 비자명 영공간을 갖는 것, 즉 특이 행렬이어서 $\det(\mathbf A-\lambda\mathbf I)=0$ 을 만족하는 것입니다. 이 행렬식을 전개하면 $\lambda$ 에 대한 $n$ 차 다항식이 얻어지며 이를 *특성다항식*(characteristic polynomial) $p(\lambda)=\det(\mathbf A-\lambda\mathbf I)$ 라 부릅니다. 이 다항식의 근들이 곧 $\mathbf A$ 의 고윳값입니다. 근 $\lambda$ 를 하나 알면 동차 선형 연립방정식(:eqref:`eq_mdl-eigvalue_der`)을 풀어 그 고유공간을 얻습니다.

<!--en:7ae7175b-->
서퍼 행렬에 이 절차를 직접 적용해 봅시다.

<!--en:4c5c9a7c-->
두 근은 $1$ 과 $1/4$ 로, 앞서 발견한 두 배율과 일치합니다. 각 근에서 $\mathbf P-\lambda\mathbf I$ 는 특이 행렬이므로 행 하나만 읽어도 고유벡터를 구할 수 있습니다. $\lambda=1$ 일 때 $\mathbf P-\mathbf I$ 의 첫째 행은 $-\tfrac12v_1+\tfrac14v_2=0$ 을 주므로 $v_2=2v_1$ 이어서 $\mathbf v=(1,2)$ 를 택할 수 있습니다. $\lambda=\tfrac14$ 일 때 $\mathbf P-\tfrac14\mathbf I$ 의 첫째 행은 $\tfrac14v_1+\tfrac14v_2=0$ 을 주어 $\mathbf v=(1,-1)$ 을 얻습니다. 모든 고유벡터는 0이 아닌 스칼라배 범위 내에서만 결정됨을 기억합시다. $\mathbf v$ 가 고유벡터이면 임의의 $c\neq0$ 에 대해 :eqref:`eq_mdl-eigpair` 의 양변이 똑같이 $c$ 배 스케일링되므로 $c\mathbf v$ 역시 고유벡터입니다.

<!--en:73bc5548-->
실제로는 이러한 대수 계산을 수치 라이브러리에 맡깁니다. NumPy의 `eig`는 고윳값들과 함께 대응하는 고유벡터들을 열로 담은 행렬을 반환하며, 아래 마지막 줄은 모든 고유쌍에 대해 :eqref:`eq_mdl-eigpair` 의 성립 여부를 한꺼번에 검증합니다.

<!--en:df74775f-->
순서, 크기, 부호는 모두 라이브러리의 재량입니다. 여기서 `eig`는 고윳값을 $1/4$ 과 $1$ 순서로 반환하며, 열벡터들은 $(1,-1)$ 및 $(1,2)$ 와 나란한 단위 길이 벡터들입니다.

<!--en:af6b5808-->
수치 라이브러리는 실제로 특성다항식을 세워 근을 풀지 않습니다. $n\ge5$ 에서는 거듭제곱근을 이용한 일반 다항식 근의 닫힌 공식이 존재하지 않을 뿐더러, 중간 크기의 $n$ 에서도 다항식 계수의 미세한 반올림 오차에 근들이 극도로 민감하게 흔들리기 때문입니다. 그 대신 `eig`는 고윳값을 바꾸지 않는 직교 기저 변환들을 연달아 적용해 행렬을 점진적으로 삼각 형태로 몰아갑니다. 삼각 행렬은 대각선 바로 위에 고윳값들을 드러냅니다. $\lambda\mathbf I$ 를 빼도 삼각 행렬로 유지되고 삼각 행렬의 행렬식은 단순히 대각 원소들의 곱이기 때문입니다(:numref:`subsec_mdl-determinant-general`). 아예 분해조차 불가능할 만큼 거대한 행렬에서는 행렬-벡터 곱만을 사용하는 거듭제곱 반복(:numref:`subsec_mdl-power-iteration`)으로 지배적 고윳값을 추출합니다.

<!--en:29539ed5-->
### 대각화

<!--en:194a2070-->
이제 $\mathbf P^{50}\mathbf p_0$ 에 관한 도입부 질문에 답할 수 있습니다. $\mathbf P$ 의 두 고유벡터를 행렬 $\mathbf V$ 의 열로 모으고, 고윳값들을 $\boldsymbol\Lambda$ 의 대각선에 배치합시다.

<!--en:5af99181-->
두 고유벡터 방정식 $\mathbf P\mathbf v_i=\lambda_i\mathbf v_i$ 를 열로 나란히 쓰면 $\mathbf P\mathbf V=\mathbf V\boldsymbol\Lambda$ 로 간결하게 적힙니다. $\det\mathbf V=-1-2=-3\neq0$ 이므로 행렬 $\mathbf V$ 는 가역이며 $\mathbf V^{-1}=\tfrac13\left(\begin{smallmatrix}1&1\\2&-1\end{smallmatrix}\right)$ 입니다. 오른쪽에 $\mathbf V^{-1}$ 을 곱하면 다음을 얻습니다.

<!--en:c013e877-->
이 분해를 오른쪽에서 왼쪽으로 세 단계로 읽읍시다. 고유벡터 좌표계로 변환하고($\mathbf V^{-1}$), 각 좌표를 고윳값만큼 독립적으로 스케일링한 뒤($\boldsymbol\Lambda$), 원래 좌표계로 되돌립니다($\mathbf V$). 가역 행렬 $\mathbf V$ 와 대각 행렬 $\boldsymbol\Lambda$ 를 사용해 $\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$ 으로 쓸 수 있는 정사각 행렬 $\mathbf A$ 를 *대각화 가능*(diagonalizable)하다고 부르며, 이 분해 자체를 *고윳값 분해*(eigendecomposition)라 합니다. 이러한 분해가 존재할 필요충분조건은 $\mathbf V$ 의 열을 채울 수 있는 $n$ 개의 선형 독립 고유벡터를 $\mathbf A$ 가 갖는 것입니다.

<!--en:9c027785-->
이제 대각화 가능 행렬의 거듭제곱 계산이 아주 쉬워집니다. $\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$ 을 $k$ 번 곱하면 인접한 모든 $\mathbf V^{-1}\mathbf V$ 쌍이 상쇄됩니다.

<!--en:f1a41cf9-->
따라서 대각화 가능 행렬의 거듭제곱은 스칼라들의 거듭제곱으로 환원됩니다. $\mathbf A^k$ 를 벡터 $\mathbf x$ 에 적용하고 고유기저에서의 $\mathbf x$ 의 좌표를 $\mathbf c=\mathbf V^{-1}\mathbf x$(즉 $\mathbf x=\sum_i c_i\mathbf v_i$)라 쓰면 다음을 얻습니다.

<!--en:062341cf-->
각 고유좌표는 등비수열 $c_i\lambda_i^k$ 로 독립적으로 진화합니다. 페이지 1에서 출발한 서퍼의 경우 $\mathbf c=\mathbf V^{-1}\mathbf p_0=\tfrac13(1,2)=(\tfrac13,\tfrac23)$ 이므로, 임의의 클릭 횟수 $k$ 이후의 닫힌 형태 분포가 구해집니다.

<!--en:15192317-->
이로써 도입부 질문이 완벽히 해결되었습니다. $k$ 가 커짐에 따라 둘째 항이 사라지고 분포는 $\boldsymbol\pi=(1/3,2/3)$ 에 수렴합니다. 즉 장기적으로 서퍼는 페이지 1보다 페이지 2에서 두 배 많은 시간을 보냅니다. 남은 오차는 각 원소에서 $\tfrac23\,4^{-k}$ 이며 언제나 고유벡터 $(1,-1)$ 방향을 가리킵니다. 클릭할 때마다 오차가 $4$ 로 나뉘므로 10번 클릭 후에는 $6\times10^{-7}$ 로 떨어지고 50번 클릭 후에는 $10^{-30}$ 미만이 됩니다. 검산 삼아 $k=3$ 을 대입하면 $(\tfrac13+\tfrac1{96},\ \tfrac23-\tfrac1{96})=(0.34375,0.65625)$ 가 나와 처음에 구했던 세 번째 반복값과 일치합니다. :numref:`fig_mdl-la-markov-iterates` 에서 이 기하학을 보여 줍니다. 모든 $\mathbf p_k$ 의 원소 합이 1이므로 반복점들은 직선 $x+y=1$ 을 따라 미끄러져 $\lambda=1$ 의 고유벡터가 그 직선과 만나는 점으로 다가갑니다.

<!--en:2bf48901-->
![서퍼의 분포 $\mathbf p_k$ 들은 직선 $x+y=1$ 을 따라 $\lambda=1$ 의 고유벡터 $(1,2)$ 가 직선과 만나는 $\boldsymbol\pi=(1/3,2/3)$ 을 향해 이동한다. 오차는 $\lambda=1/4$ 의 고유벡터 $(1,-1)$ 방향을 가리키며 클릭마다 4분의 1로 줄어든다.](../img/mdl-la-markov-iterates.svg)

<!--en:85118567-->
행렬 곱셈을 50번 수행한 결과와 두 항짜리 고유 전개식이 동일한 $\mathbf p_{50}$ 을 내놓는지 검증하고, 연속된 오차들의 비율을 확인해 봅시다.

<!--en:2c5b619d-->
두 계산 결과가 일치하며 연속된 오차 비율은 매번 $0.25$ 입니다. 고윳값 $1$ 은 $\mathbf p_0$ 에서 살아남는 부분을 지배하고, 고윳값 $1/4$ 은 소멸하는 부분을 지배합니다.

<!--en:27981af0-->
대각화 가능 행렬의 다른 함수들에도 똑같은 레시피가 적용됩니다. 0인 고윳값이 없을 때 $\mathbf A^{-1}=\mathbf V\boldsymbol\Lambda^{-1}\mathbf V^{-1}$ 이며, 대각선 위의 각 고윳값에 역수를 취하기만 하면 됩니다. 마찬가지로 선형 미분방정식 $\dot{\mathbf x}=\mathbf A\mathbf x$ 를 푸는 행렬 지수 $e^{\mathbf A t}=\mathbf V e^{\boldsymbol\Lambda t}\mathbf V^{-1}$ 은 각 고윳값에 지수함수를 취해 만들며, :numref:`sec_mdl-odes-solvers` 에서 자세히 전개합니다.

<!--en:c69ce60d-->
**닮음(Similarity).** 고윳값 분해는 $\mathbf P$ 와 $\boldsymbol\Lambda$ 가 서로 다른 두 기저에서 적은 똑같은 선형 변환임을 말해 줍니다. 일반적으로 어떤 가역 행렬 $\mathbf B$ 에 의해 $\mathbf A'=\mathbf B\mathbf A\mathbf B^{-1}$ 관계를 맺는 두 행렬을 서로 *닮았다*(similar)고 합니다. 다음 명제는 기저를 바꾸어도 행렬의 고윳값은 변하지 않음을 확인해 주며, :numref:`sec_mdl-linear-maps` 에서 배운 행렬식의 승법성에 의존합니다.

<!--en:cb744fdd-->
특히 $\mathbf B\mathbf B^{-1}=\mathbf I$ 로부터 $\det(\mathbf B^{-1})=1/\det\mathbf B$ 를 얻습니다.

<!--en:1b5c7c3c-->
**명제 (닮은 행렬은 특성다항식을 공유한다).** *모든 정사각 행렬 $\mathbf A$ 와 모든 가역 행렬 $\mathbf B$ 에 대해 다음이 성립한다.*

<!--en:8d49e44c-->
**증명.** $\lambda\mathbf I=\mathbf B(\lambda\mathbf I)\mathbf B^{-1}$ 로 다시 쓰고 $\mathbf B$ 와 $\mathbf B^{-1}$ 을 묶어 냅니다: $\det(\mathbf B\mathbf A\mathbf B^{-1}-\lambda\mathbf I) =\det\bigl(\mathbf B(\mathbf A-\lambda\mathbf I)\mathbf B^{-1}\bigr) =\det\mathbf B\,\det(\mathbf A-\lambda\mathbf I)\,\det\mathbf B^{-1} =\det(\mathbf A-\lambda\mathbf I)$. $\blacksquare$

<!--en:e4ad40da-->
따라서 닮은 행렬들은 근으로서의 중복도까지 포함해 동일한 고윳값을 가지며, 특성다항식에 의해 결정되는 모든 양은 *닮음 불변량*(similarity invariant)입니다. 가장 유용한 두 불변량은 행렬식과 대각합입니다. 임의의 대각화 가능 행렬에 대해 다음이 성립합니다.

<!--en:a2aa7212-->
즉 행렬식은 고윳값들의 곱입니다. $\mathbf V$ 가 어떤 부피 왜곡을 일으키든 $\mathbf V^{-1}$ 이 이를 되돌려 놓으므로 $\boldsymbol\Lambda$ 의 축 스케일링만 남습니다. 대각합에는 순환 성질(:numref:`subsec_mdl-einsum`)을 사용합니다.

<!--en:fd940d24-->
이 식은 두 곱이 정사각 행렬이 되는 임의의 $\mathbf X$ 와 $\mathbf Y$ 에 대해 성립하므로, $\mathbf X=\mathbf V$ 와 $\mathbf Y=\boldsymbol\Lambda\mathbf V^{-1}$ 을 대입하면 다음을 얻습니다.

<!--en:743470f9-->
따라서 대각합은 고윳값들의 합입니다. 서퍼 행렬에서는 두 항등식을 한눈에 확인할 수 있습니다. $\operatorname{tr}\mathbf P=\tfrac12+\tfrac34=\tfrac54=1+\tfrac14$ 이고 $\det\mathbf P=\tfrac38-\tfrac18=\tfrac14=1\cdot\tfrac14$ 입니다. 임의의 $2\times2$ 행렬에서는 이 두 숫자만으로 두 고윳값이 $\lambda^2-(\operatorname{tr})\lambda+\det$ 의 근으로 곧장 결정됩니다.

<!--en:7ffdcb0d-->
사실 고윳값들을 $\mathbb C$ 위에서 근으로서의 중복도까지 세어 주면 대각화 가능 여부와 무관하게 *모든* 정사각 행렬에서 두 항등식이 성립합니다. (기정사실로 받아들이는) *대수학의 기본 정리*에 의해 모든 $n$ 차 다항식은 $\mathbb C$ 위에서 일차식들로 완전히 인수분해됩니다.

<!--en:d37bb527-->
$\lambda=0$ 을 대입하면 즉시 $\det\mathbf A=\prod_i\lambda_i$ 를 얻습니다. 대각합은 양변에서 $\lambda^{n-1}$ 의 계수를 비교해 구합니다. 우변의 계수는 $(-1)^{n-1}\sum_i\lambda_i$ 이고, 좌변에서는 $\mathbf A-\lambda\mathbf I$ 의 대각 원소들의 곱만이 차수 $n-1$ 에 도달하여 $(-1)^{n-1}\sum_i a_{ii}$ 를 줍니다. 그러므로 $\operatorname{tr}\mathbf A=\sum_i\lambda_i$ 입니다. 실수 행렬의 허수 고윳값들은 언제나 복소 켤레쌍으로 나타나므로 합과 곱 모두 실수로 유지됩니다.

<!--en:a27d3c47-->
끝으로 대각화 가능 행렬의 랭크는 중복도를 포함해 센 0이 아닌 고윳값의 개수와 같습니다. 가역 행렬 $\mathbf V$ 와 $\mathbf V^{-1}$ 을 곱해도 차원이 보존되므로 $\operatorname{rank}\mathbf A=\operatorname{rank}\boldsymbol\Lambda$ 이기 때문입니다. :exref:`ex_mdl-eigendecomposition-rank-zero-eigenvalues` 에서는 행렬이 대각화 불가능할 때 어떤 일이 벌어지는지 살펴봅니다.

<!--en:446c9fb2-->
### 대수적 중복도와 기하적 중복도

<!--en:6bea9831-->
서퍼 행렬은 서로 다른 두 고윳값을 가졌고 선형 독립인 두 고유벡터를 내놓았습니다. 이는 우연이 아닙니다. 서로 다른 고윳값들은 언제나 선형 독립인 고유벡터들을 만듭니다.

<!--en:eee4e989-->
**명제 (서로 다른 고윳값은 독립 고유벡터를 준다).** *서로 다른 고윳값에 속하는 고유벡터들은 선형 독립이다. 특히 서로 다른 $n$ 개의 고윳값을 갖는 임의의 $n\times n$ 행렬은 대각화 가능하다.*

<!--en:9d7aed42-->
**증명.** 귀류법을 쓰기 위해 서로 다른 고윳값 $\lambda_1,\ldots,\lambda_m$ 을 갖는 어떤 고유벡터 $\mathbf{v}_1,\ldots,\mathbf{v}_m$ 들이 선형 종속이라 가정합시다. 모든 비자명 종속 관계식 가운데 0이 아닌 계수의 개수가 가장 적은 식 $\sum_{i=1}^{m} c_i\mathbf{v}_i = \mathbf 0$ 을 택하고, 필요하면 번호를 다시 매겨 $c_m\neq0$ 이라 합시다. $c_m\mathbf{v}_m=\mathbf 0$ 만으로는 $\mathbf{v}_m=\mathbf 0$ 이 강제되므로 이 관계식에는 0이 아닌 계수가 적어도 두 개 있어야 합니다. 이제 이 관계식에 $\mathbf{A}$ 를 적용한 식에서 원래 관계식의 $\lambda_m$ 배를 뺍시다.

<!--en:19e8c82c-->
$\mathbf{v}_m$ 항이 소거되면서 더 짧은 관계식이 남습니다. 그런데 고윳값들이 서로 다르므로 다른 모든 0이 아닌 계수 $c_i$($i<m$)는 $c_i(\lambda_i-\lambda_m)\neq0$ 으로 살아남아 이 식은 여전히 비자명합니다. 이는 최소 길이 관계식을 택했다는 가정에 모순됩니다. $\mathbf A$ 가 서로 다른 $n$ 개의 고윳값을 가지면 $n$ 개의 선형 독립 고유벡터가 $\mathbb C^n$(모든 고윳값이 실수이면 $\mathbb R^n$)의 기저를 이루므로 $\mathbf{V}$ 는 가역입니다. $\blacksquare$

<!--en:678684c9-->
고윳값이 중복될 때는 서로 다른 두 가지 개수를 구분해 세어야 합니다. 특성다항식의 근으로서 $\lambda$ 가 등장하는 횟수를 *대수적 중복도*(algebraic multiplicity) $a(\lambda)$ 라 하고, 그 고유공간의 차원, 즉 기여하는 선형 독립 고유벡터의 개수를 *기하적 중복도*(geometric multiplicity) $g(\lambda)$ 라 합니다.

<!--en:d92953d6-->
**명제.** *정사각 행렬의 모든 고윳값 $\lambda$ 에 대해 $1\le g(\lambda)\le a(\lambda)$ 이다.*

<!--en:39d7ac7d-->
**증명.** $\mathbf A-\lambda\mathbf I$ 가 특이 행렬이므로 영공간이 비자명하여 $g\ge1$ 입니다. 상한을 보이기 위해 고유공간의 기저 $\mathbf v_1,\ldots,\mathbf v_g$ 를 택해 $\mathbb C^n$ 의 기저로 확장한 뒤 이 기저 벡터들을 $\mathbf B$ 의 열로 놓읍시다. $\mathbf A\mathbf B$ 의 처음 $g$ 개 열은 단순히 $\lambda\mathbf v_1,\ldots,\lambda\mathbf v_g$ 이므로, 새 기저에서 행렬은 블록 상삼각 형태를 띱니다.

<!--en:e8b175ab-->
:eqref:`eq_mdl-similar-charpoly` 에 의해 이 행렬은 $\mathbf A$ 와 동일한 특성다항식 $p$ 를 가집니다. $\lambda$ 는 고정된 고윳값을 나타내므로 다항식 변수를 $t$ 라 씁시다. $t\mathbf I$ 를 빼도 대각 블록이 $(\lambda-t)\mathbf I_g$ 와 $\mathbf Y-t\mathbf I$ 인 블록 상삼각 구조가 유지됩니다. 블록 상삼각 행렬의 행렬식은 대각 블록 행렬식들의 곱이므로(:numref:`subsec_mdl-determinant-general`) $p(t)=(\lambda-t)^g\det(\mathbf Y-t\mathbf I)$ 를 얻습니다. 즉 $(\lambda-t)^g$ 이 특성다항식을 나누므로 $a\ge g$ 입니다. $\blacksquare$

<!--en:3832abe5-->
고윳값은 근으로서의 중복도보다 더 많은 독립 고유벡터를 결코 공급할 수 없지만, 더 적게 공급할 수는 있습니다. 이제 각 고유공간마다 기저를 하나씩 골라 모든 벡터를 한데 모아 봅시다. 이들은 전체로서 선형 독립입니다. 선형 결합이 0이면 고윳값별로 항을 묶었을 때 각 묶음이 영벡터이거나 고유벡터인데, 서로 다른 고윳값에 관한 명제에 의해 모든 묶음이 0이어야 하기 때문입니다. 따라서 행렬은 기껏해야 $\sum_\lambda g(\lambda)$ 개의 선형 독립 고유벡터를 가집니다. $\mathbb C$ 위에서는 대수적 중복도의 합이 $n$ 이고 모든 $\lambda$ 에서 $g(\lambda)\le a(\lambda)$ 이므로 명쾌한 판정법이 나옵니다. *$\mathbf A$ 의 고유벡터들이 $\mathbb C^n$ 을 생성할 필요충분조건은 모든 복소 고윳값 $\lambda$ 에 대해 $g(\lambda)=a(\lambda)$ 인 것이다.*

<!--en:510fa46a-->
실수 행렬이 *실수* 고유벡터들로 이루어진 기저를 가지려면 모든 고윳값 또한 실수여야 합니다. $90^\circ$ 회전 $\mathbf R_{90}=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ 은 왜 이 추가 조건이 필수적인지 보여 줍니다. 고윳값 $\pm i$ 가 각각 $g=a=1$ 을 만족하므로 완전한 복소 고유기저를 갖지만, 실수 고유벡터는 단 하나도 없습니다.

<!--en:8eec5fab-->
고윳값이 중복될 때는 대각화 가능성 자체가 완전히 무너질 수 있습니다. 가장 단순한 반례가 :numref:`subsec_mdl-composition` 의 *전단 행렬*(shear)입니다.

<!--en:414e3129-->
특성다항식이 $(1-\lambda)^2$ 이므로 $\lambda=1$ 은 대수적 중복도 $2$ 를 가집니다. 그러나 $(\mathbf{T}-\mathbf{I})\mathbf{v}=\mathbf 0$ 은 $\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)\mathbf v=\mathbf 0$ 이 되어 $v_2=0$ 을 강제합니다. 고유공간은 $(1,0)$ 이 생성하는 직선 하나뿐이므로 기하적 중복도는 $1$ 입니다. 고유기저는 존재하지 않으며 전단 행렬은 대각화 불가능합니다. 어떤 고윳값에서 $g(\lambda)<a(\lambda)$ 인 행렬을 *결함 행렬*(defective matrix)이라 부릅니다. :numref:`fig_mdl-la-defective-shear` 에서 고유벡터의 부족을 시각적으로 보여 줍니다. 전단은 모든 수평선을 높이에 비례해 옆으로 밀어내어 원점을 지나는 직선 중 오직 수평축만 원래 방향을 유지하게 합니다. (대조적으로 중복 고윳값 $\lambda$ 를 갖는 대각화 가능 $2\times2$ 행렬은 모든 방향을 보존하는 $\lambda\mathbf I$ 일 수밖에 없습니다.)

<!--en:abf8defe-->
![평면에 작용하는 결함 전단 행렬. 모든 수평선이 높이에 비례해 오른쪽으로 밀리며 격자가 기울어지지만 $x$ 축(초록색)은 자기 자신으로 사상된다. 즉 $\mathbf{T}\mathbf{e}_1=\mathbf{e}_1$ 이 $\lambda=1$ 을 갖는 유일한 고유방향이다. 다른 기저 벡터는 수평 성분을 얻어 $\mathbf{T}\mathbf{e}_2=(1,1)$ 이 되므로 보존되는 두 번째 방향은 없다(대수적 중복도 2 대비 기하적 중복도 1).](../img/mdl-la-defective-shear.svg)

<!--en:70272054-->
전단 행렬을 반복 적용해 보면 결함성이 행렬 거듭제곱의 거동을 어떻게 바꾸는지 드러납니다. $\mathbf T^k=\left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ 이므로 유일한 고윳값이 $1$ 임에도 $\mathbf T^k\mathbf e_2=(k,1)$ 이 한없이 커집니다. 순수한 고유 전개만으로는 저 선형 인자 $k$ 가 결코 만들어질 수 없는데, 다음 소절에서 그 출처를 설명합니다.

<!--en:1d90e9b8-->
### 조르당 표준형

<!--en:9a1af67d-->
기하적 중복도가 부족하면 고유기저가 존재하지 않습니다. 그렇다면 어떤 구조가 그 자리를 대신할까요? 이 책의 이후 논의에서 가장 중요한 귀결은 하나입니다. 결함 고윳값은 $\lambda^k$ 앞에 $k$ 의 다항식을 곱한다는 점입니다. 복소수 위에서 모든 정사각 행렬은 다음 *조르당 블록*(Jordan block)들로 이루어진 블록 대각 행렬과 닮음 관계입니다.

<!--en:3066d4b8-->
조르당 블록은 대각선에 단일 고윳값 $\lambda$ 를 담고 바로 위 초대각선(superdiagonal)에 $1$ 들을 배치한 $m\times m$ 블록입니다. 이 분해가 *조르당 표준형*(Jordan normal form) :cite:`Horn.Johnson.2012` 이며 증명 없이 사용합니다. :eqref:`eq_mdl-similar-charpoly` 에 의해 원래 행렬과 동일한 고윳값을 가집니다.

<!--en:a1e2deb3-->
각 조르당 블록은 첫 번째 기저 벡터라는 고유벡터를 정확히 하나씩 공급합니다. 따라서 $\lambda$ 의 기하적 중복도는 $\lambda$ 를 담고 있는 블록의 개수이고, 대수적 중복도는 그 블록 크기들의 합입니다. 특히 행렬이 대각화 가능할 필요충분조건은 모든 조르당 블록의 크기가 $1\times1$ 인 것입니다. :eqref:`eq_mdl-defective-shear` 의 전단 행렬 $\mathbf T$ 는 단일 블록 $\mathbf{J}_2(1)$ 입니다.

<!--en:0f68a56c-->
반복 적용할 때 조르당 블록은 단순 스케일링 이상의 일을 벌입니다. 대각선 바로 위에만 $1$ 이 있고 나머지는 모두 0인 행렬 $\mathbf{N}$ 을 써서 $\mathbf{J}_m(\lambda)=\lambda\mathbf{I}+\mathbf{N}$ 이라 둡시다. 기하학적으로 $\mathbf N$ 은 각 기저 벡터를 바로 앞 기저 벡터로 보내는 이동(shift) 연산이므로 $\mathbf N^m=\mathbf 0$ 이 됩니다(거듭제곱이 영행렬이 되는 행렬을 *멱영 행렬*(nilpotent matrix)이라 부릅니다). $\mathbf{I}$ 와 $\mathbf{N}$ 은 교환되므로 이항정리로 거듭제곱을 전개할 수 있으며, $m=2$ 에서는 처음 두 항 뒤로 모두 $\mathbf{N}^2=\mathbf 0$ 이 곱해져 다음만 남습니다.

<!--en:3222bd81-->
장기적으로는 여전히 고윳값이 발산과 감쇠를 가르지만, 이제 그 앞에 $k$ 의 다항식($m\times m$ 블록에서는 $m-1$ 차)이 곱해집니다. 전단 행렬처럼 $|\lambda|=1$ 이면 반복점들이 선형으로 드리프트합니다. $|\lambda|$ 가 $1$ 보다 살짝 작을 때는 훨씬 놀라운 현상이 벌어집니다. 오른쪽 위 원소 $k\lambda^{k-1}$ 이 처음에는 커져서 $k\approx-1/\log|\lambda|$ 부근에서 정점을 찍은 뒤에야 비로소 0을 향해 감쇠합니다. $\lambda=0.99$ 이면 정점은 $k\approx100$ 근처에 놓이며 원소 크기가 $100\cdot0.99^{99}\approx37$ 까지 치솟습니다. 수치적으로 이 예측을 확인해 봅시다.

<!--en:3cd4939b-->
$\mathbf{J}$ 의 모든 고윳값이 $0.99$ 임에도 거듭제곱의 노름은 $k=100$ 에서 약 $37$ 까지 치솟고 $k=200$ 에서도 여전히 $27$ 을 유지하다가 마침내 지수 인자 $0.99^k$ 가 우세해집니다. 고윳값만 봐서는 이러한 과도 성장(transient growth)을 전혀 경고받지 못하는데, 이 현상은 :numref:`subsec_mdl-transient-growth` 에서 다시 다룹니다.

<!--en:fc74a323-->
조르당 블록은 실수 행렬이 실수 고유기저를 갖지 못하는 한 가지 원인, 즉 고유벡터의 개수 자체가 부족한 경우를 보여 줍니다. 두 번째 원인은 성격이 사뭇 다릅니다. 실수 행렬이 어떤 평면을 *회전*시키기 때문에 그 평면 안에 실수 고유벡터를 하나도 갖지 못하는 경우입니다.

<!--en:d56e2042-->
### 복소수 고윳값

<!--en:61406e46-->
각도 $\theta$ 만큼 평면을 회전시키는 행렬(:numref:`subsec_mdl-orthogonal-matrices`)을 생각해 봅시다.

<!--en:2218bb3a-->
$\theta$ 가 $\pi$ 의 배수가 아닌 한 $\mathbf{R}_\theta$ 는 영벡터 아닌 모든 실수 벡터의 방향을 돌려놓으므로 실수 고유벡터가 존재하지 않습니다. 특성다항식 $\lambda^2-2\cos\theta\,\lambda+1$ 은 복소 켤레근 $\lambda=\cos\theta\pm i\sin\theta=e^{\pm i\theta}$ 를 가집니다. 여기서 절댓값 $|\lambda|=1$ 은 $\mathbf{R}_\theta$ 가 길이를 보존함을 반영하고, 편각 $\pm\theta$ 는 회전 각도를 기록합니다.

<!--en:12b2c821-->
이제 원소만 봐서는 회전이 전혀 드러나지 않는 이 장의 관통 예제 $2\times2$ 행렬을 살펴봅시다.

<!--en:4c1e32b4-->
특성다항식은 $\lambda^2-4\lambda+5$ 이고, 두 근은 $\theta=\arctan\tfrac12\approx26.6^\circ$ 에 대해 $\lambda=2\pm i=\sqrt5\,e^{\pm i\theta}$ 입니다. $2+i$ 에 대한 고유벡터를 구하기 위해 $\mathbf A-(2+i)\mathbf I$ 의 둘째 행을 읽으면 $-w_1+(1-i)w_2=0$ 이므로 $w_2=1$ 로 두어 다음을 얻습니다.

<!--en:4709f305-->
회전은 어디에 숨어 있을까요? $b\neq0$ 인 $\lambda=a+ib$ 에 대해 복소 고유쌍 $\mathbf{A}\mathbf{w}=\lambda\mathbf{w}$ 를 갖는 임의의 실수 행렬 $\mathbf{A}$ 를 택하고, 고유벡터를 실수부와 허수부 $\mathbf{w}=\mathbf{u}+i\mathbf{v}$ 로 분리합시다. $\mathbf{A}(\mathbf{u}+i\mathbf{v})=(a+ib)(\mathbf{u}+i\mathbf{v})$ 를 전개하여 실수부와 허수부를 각각 같다고 놓으면 다음 두 식을 얻습니다.

<!--en:28826672-->
두 상 모두 $\operatorname{span}\{\mathbf{u},\mathbf{v}\}$ 안에 머물므로 이 부분 공간은 $\mathbf{A}$ 아래에서 불변입니다. 게다가 이는 진정한 2차원 평면입니다. 만일 $\mathbf u$ 와 $\mathbf v$ 가 선형 종속이라면 그 생성 공간은 ($\mathbf w\neq\mathbf 0$ 이므로 0은 아닌) 단일 직선이 되어 자기 자신으로 사상되고, 그 위에서 $\mathbf A$ 는 어떤 실수 스칼라 $\mu$ 배로 작용해야 합니다. 그러면 $\mathbf A\mathbf w=\mu\mathbf w$ 가 되어 $\lambda=\mu$ 가 실수가 되므로 $b\neq0$ 에 모순됩니다. $\mathbf{v}$ 와 $\mathbf{u}$ 를 $\mathbf{B}=[\mathbf{v}\;\;\mathbf{u}]$ 의 열로 배치하면 위 두 항등식은 $\mathbf{A}\mathbf{B}=\mathbf{B}\left(\begin{smallmatrix}a & -b\\ b & \phantom{-}a\end{smallmatrix}\right)$, 즉 다음 식이 됩니다.

<!--en:d6afe2c1-->
불변 평면의 기저 $(\mathbf v,\mathbf u)$ 에서 $\mathbf{A}$ 는 회전-스케일링 블록 $r\mathbf R_\theta$ 로 작용하여 절댓값 $r$ 만큼 스케일링하고 편각 $\theta$ 만큼 회전시킵니다. 유도 과정에 $\mathbf A\mathbf w=\lambda\mathbf w$ 만 쓰였으므로 이 블록은 $\mathbf w$ 의 크기나 위상을 어떻게 잡든 변하지 않습니다. 역방향 연결도 성립합니다. $(x,y)\in\mathbb{R}^2$ 를 복소수 $x+iy$ 와 동일시하면 이 블록은 $(x,y)$ 를 $(ax-by,\,bx+ay)$ 로 사상하는데, 이는 곧 $a+ib$ 에 의한 복소수 곱셈입니다.

<!--en:292387ad-->
관통 예제 행렬 $\mathbf A$ 에서는 $\mathbf B=\left(\begin{smallmatrix}-1&1\\0&1\end{smallmatrix}\right)$ 이고 $\mathbf B^{-1}\mathbf A\mathbf B=\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$ 이어서 $\sqrt5$ 배 스케일링하며 $26.6^\circ$ 회전시킵니다. 언뜻 매 스텝마다 벡터 길이가 $\sqrt5\approx2.24$ 배씩 일정하게 늘어날 것이라 기대하기 쉽습니다. `eig`가 반환한 고유벡터로부터 이 블록을 계산하고 실제 반복점 $\mathbf A^k(1,0)$ 들의 길이를 추적해 봅시다.

<!--en:4d4942de-->
`eig`가 어떤 고유벡터를 선택하든 결과 블록은 $\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$ 로 동일합니다. 하지만 벡터 길이는 매 스텝 $2.24$ 배씩 고르게 자라지 *않습니다*. 궤적 $(1,0)\to(1,-1)\to(-1,-4)\to(-9,-11)\to(-31,-24)$ 를 따라 스텝별 노름 비율은 약 $1.4$ 에서 $3.5$ 사이를 요동칩니다. 그 이유는 정규직교가 아닌 $(\mathbf v,\mathbf u)$ 좌표계에서만 스케일링이 균일하기 때문입니다. 표준 좌표계로 돌아오면 반복점들은 길쭉하게 늘어난 타원을 따라 바깥으로 나선을 그리며 대략 $2\pi/\theta\approx13.6$ 스텝마다 한 바퀴를 돕니다. 오직 장기 기하평균 $\|\mathbf A^k\mathbf x\|^{1/k}$ 만이 $\sqrt5$ 에 안착합니다($k=20$ 무렵 $2.25$ 도달). 표준 좌표계에서 강체 회전과 균일 스케일링이 그대로 나타나는 경우는 행렬이 *정규 행렬*(normal matrix)일 때뿐이며, 이 성질은 :numref:`subsec_mdl-normal-matrices` 에서 정의합니다.

<!--en:43b636e4-->
실수 기저 변환 범위 내에서 모든 실수 정사각 행렬은 지금까지 밝혀낸 세 가지 기본 거동(직선을 따른 신축, 조르당 블록 내의 전단, 평면에서의 회전-스케일링)을 단독으로 또는 조합하여 구성됩니다. 이 분해를 *실수 조르당 표준형*(real Jordan form) :cite:`Horn.Johnson.2012` 이라 부릅니다.

<!--en:0c27975a-->
## 대칭 행렬과 이차 형식

<!--en:e72e701b-->
### 스펙트럼 정리

<!--en:17238fe8-->
어떤 행렬들이 실수 정규직교 고유기저를 보장할까요? 대칭성은 방금 마주친 두 장애물, 즉 복소수 고윳값과 고유벡터 부족을 동시에 제거합니다. :numref:`sec_linear-algebra` 의 대칭 행렬 $\mathbf S$ 가 그 모습을 잘 보여 줍니다. 단위 고유벡터 $(1,1)/\sqrt2$ 와 $(1,-1)/\sqrt2$ 가 서로 수직이어서 다음을 얻습니다.

<!--en:f42cda1b-->
고유벡터 행렬 $\mathbf V$ 가 직교 행렬($\mathbf V^\top\mathbf V=\mathbf I$)이므로 역행렬이 곧 전치 행렬입니다. 스펙트럼 정리는 이 성질이 *모든* 실대칭 행렬에서 성립함을 보장합니다. 양의 정부호성, 레일리 몫(Rayleigh quotient), 그리고 :numref:`sec_mdl-svd-low-rank` 전체가 이 정리에 기반을 둔 만큼 이 장의 가장 중심이 되는 정리입니다.

<!--en:87c242cf-->
**정리 (스펙트럼 정리).** *모든 실대칭 행렬 $\mathbf{A}$ 는 실수 고윳값들과 실수 고유벡터들로 이루어진 정규직교 기저를 가진다. 같은 말로,*

<!--en:aa852b09-->
*여기서 $\boldsymbol{\Lambda}=\operatorname{diag}(\lambda_1,\ldots,\lambda_n)$ 은 실수 대각 행렬이고 $\mathbf{V}$ 는 직교 행렬이다.*

<!--en:29312ef2-->
세 단계로 증명합니다. 첫째, 모든 고윳값은 실수이다. 둘째, 서로 다른 고윳값에 속하는 고유벡터들은 직교한다. 셋째, 완전한 정규직교 고유기저가 언제나 존재한다. 복소 벡터에 대해서는 켤레 전치 $\mathbf x^*$ 를 이용한 에르미트 내적 $\langle\mathbf x,\mathbf y\rangle=\mathbf x^*\mathbf y$ 를 사용합니다(실수 벡터에서는 통상적인 점곱으로 환원됩니다). 외부에서 빌려오는 유일한 사실은 특성다항식이 적어도 하나의 복소수 근을 갖는다는 대수학의 기본 정리뿐이며, 이로부터 $\mathbb{C}$ 위에 최소 하나의 고유쌍이 존재함이 보장됩니다. (i)과 (ii)는 각각 두 줄이면 충분하며 핵심 작업은 (iii)에 있습니다.

<!--en:2231843f-->
**증명 (i): 고윳값은 실수이다.** 잠시 복소수 원소를 허용하여 $\mathbf{v}\neq\mathbf 0$ 에 대해 $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ 라 합시다. $\mathbf{A}$ 가 실대칭 행렬이므로 $\mathbf A^*=\mathbf A^\top=\mathbf A$ 이고, 따라서 다음이 성립합니다.

<!--en:55fb82c3-->
$\mathbf{v}^*\mathbf{v}=\|\mathbf v\|^2>0$ 이므로 양변을 이로 나누면 $\lambda=\bar\lambda$, 즉 고윳값은 실수여야 합니다. 그러면 고유벡터 역시 실수 동차 연립방정식 $(\mathbf A-\lambda\mathbf I)\mathbf v=\mathbf 0$ 의 해이므로 실수 벡터로 선택할 수 있습니다. $\blacksquare$

<!--en:7a35d955-->
**증명 (ii): 서로 다른 고윳값의 고유벡터는 직교한다.** $\lambda\neq\mu$ 에 대해 $\mathbf{A}\mathbf{u}=\lambda\mathbf{u}$ 이고 $\mathbf{A}\mathbf{v}=\mu\mathbf{v}$ 라 합시다. (i)에 의해 두 고윳값과 두 고유벡터는 모두 실수입니다. $\mathbf{A}=\mathbf{A}^\top$ 를 이용해 내적 안에서 $\mathbf{A}$ 를 반대쪽으로 넘기면 다음을 얻습니다.

<!--en:ef744ba9-->
따라서 $(\lambda-\mu)\langle\mathbf{u},\mathbf{v}\rangle=0$ 이며, $\lambda\neq\mu$ 이므로 $\langle\mathbf{u},\mathbf{v}\rangle=0$ 이어야 합니다. $\blacksquare$

<!--en:4ca5174c-->
**증명 (iii): 정규직교 고유기저의 존재성.** $n$ 에 대한 수학적 귀납법을 씁니다. $n=1$ 일 때는 자명합니다. $n>1$ 일 때 (i)에 의해 $\|\mathbf{v}_1\|=1$ 인 실수 고유쌍 $(\lambda_1,\mathbf{v}_1)$ 이 존재합니다. $(n-1)$ 차원 직교 여공간 $U=\mathbf{v}_1^{\perp}$ 를 생각해 봅시다. 대칭성 덕분에 $\mathbf{A}$ 는 $U$ 를 다시 자기 자신 안으로 사상합니다. 임의의 $\mathbf{x}\in U$ 에 대해 다음이 성립하기 때문입니다.

<!--en:d5425b69-->
$U$ 의 정규직교 기저를 하나 택해 그 벡터들을 $\mathbf Q\in\mathbb R^{n\times(n-1)}$ 의 열로 모읍시다. $\mathbf A\mathbf Q$ 의 모든 열이 $U$ 에 속하므로 $\mathbf A\mathbf Q=\mathbf Q\mathbf C$ 로 쓸 수 있으며, 여기서 $\mathbf C=\mathbf Q^\top\mathbf A\mathbf Q$ 는 $U$ 로 제한된 $\mathbf A$ 를 나타냅니다. $\mathbf C^\top=\mathbf Q^\top\mathbf A^\top\mathbf Q=\mathbf C$ 이므로 $\mathbf C$ 는 크기가 $(n-1)\times(n-1)$ 인 대칭 행렬입니다. 귀납 가설에 의해 직교 행렬 $\mathbf V'$ 에 대해 $\mathbf C=\mathbf V'\boldsymbol\Lambda'\mathbf V'^\top$ 입니다. 이제 $\mathbf Q\mathbf V'$ 의 열들을 살펴봅시다. $(\mathbf Q\mathbf V')^\top\mathbf Q\mathbf V'=\mathbf V'^\top\mathbf V'=\mathbf I$ 이므로 정규직교하고, $U$ 에 속하므로 $\mathbf v_1$ 과 직교하며, $\mathbf A\mathbf Q\mathbf V'=\mathbf Q\mathbf C\mathbf V'=\mathbf Q\mathbf V'\boldsymbol\Lambda'$ 이므로 $\mathbf A$ 의 고유벡터들입니다. 이들을 $\mathbf v_1$ 뒤에 덧붙이면 $\mathbf A\mathbf V=\mathbf V\boldsymbol\Lambda$ 를 만족하는 직교 행렬 $\mathbf V=[\mathbf v_1\;\mathbf Q\mathbf V']$ 이 완성됩니다. $\blacksquare$

<!--en:6d6fb659-->
기하학적으로 :eqref:`eq_mdl-spectral` 에서는 임의의 대칭 선형 변환을 세 가지 깔끔한 동작으로 분해합니다. 먼저 $\mathbf V^\top$ 가 정규직교 고유벡터들을 좌표축에 정렬시킵니다(필요시 반사가 결합된 순수 회전이며, 앞선 $\mathbf S$ 에서는 $\det\mathbf V=-1$). 다음으로 $\boldsymbol\Lambda$ 가 각 좌표축을 해당 고윳값만큼 늘리거나 줄입니다. 마지막으로 $\mathbf V$ 가 축들을 원래 자리로 되돌려 놓습니다. 이로써 :numref:`fig_mdl-la-eig-ellipse` 왼쪽 패널에서 $\mathbf S$ 에 대해 보았던 사실이 모든 대칭 행렬에 대해 증명되었습니다.

<!--en:ae3d4ae4-->
직사각 행렬이든 정사각 행렬이든 모든 행렬 $\mathbf A$ 는 대칭 행렬 $\mathbf A^\top\mathbf A$ 를 만들어 냅니다. 그 이차 형식 $\mathbf x^\top\mathbf A^\top\mathbf A\mathbf x=\|\mathbf A\mathbf x\|^2$ 은 결코 음수가 될 수 없는데, 다음 소절에서 이 성질에 이름을 붙이고 판정하며 활용해 봅니다.

<!--en:8a59a4a6-->
### 양의 정부호성

<!--en:f45197f6-->
이차 형식 $\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 가 음수가 될 수 있을까요? 이 단 하나의 질문이 손실 지형의 임계점이 최솟값인지, 행렬이 유효한 공분산 행렬인지, 최소제곱 문제가 유일한 해를 갖는지를 결정합니다. 대칭 행렬 $\mathbf{A}$ 가 다음을 만족할 때 *양의 준정부호*(positive semidefinite, PSD)라 부르고 $\mathbf{A}\succeq0$ 으로 표기하며,

<!--en:3cbccb37-->
영벡터가 아닌 모든 $\mathbf{x}$ 에 대해 등호 없는 엄격한 부등호가 성립할 때 *양의 정부호*(positive definite, PD)라 부르고 $\mathbf{A}\succ0$ 으로 표기합니다. 예를 들어 $\mathbf x^\top\mathbf S\mathbf x=2x_1^2+2x_1x_2+2x_2^2=x_1^2+x_2^2+(x_1+x_2)^2$ 은 $\mathbf x\neq\mathbf 0$ 일 때마다 양수이므로 $\mathbf S\succ0$ 인 반면, $\left(\begin{smallmatrix}1&0\\0&-1\end{smallmatrix}\right)$ 은 $\mathbf e_2$ 에서 $-1$ 이 나와 양의 정부호도 양의 준정부호도 아닙니다. 고차원에서는 손으로 완전제곱식을 묶기가 금세 불가능해지지만, 고윳값을 사용하면 임의의 대칭 행렬에서 이 질문이 명쾌하게 해결됩니다.

<!--en:159f020a-->
**명제 (고윳값을 통한 정부호성 판정).** *대칭 행렬 $\mathbf{A}$ 에 대해 다음이 성립한다.*

<!--en:0dbf8bc1-->
**증명.** 스펙트럼 정리를 적용해 $\mathbf{A}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ 로 쓰고, 길이를 보존하는 직교 기저 변환 $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$ 를 통해 고유벡터 좌표계로 옮깁시다. 그러면 다음이 성립합니다.

<!--en:fa60b274-->
고유벡터 좌표계에서 이차 형식은 고윳값을 가중치로 갖는 제곱들의 가중합에 불과합니다. 모든 $\lambda_i\ge0$ 이면 이 합은 분명히 음이 아닙니다. 역으로 $\mathbf{x}=\mathbf{v}_j$ 를 대입하면 $\mathbf y=\mathbf e_j$ 가 되어 $\mathbf{v}_j^\top\mathbf{A}\mathbf{v}_j=\lambda_j$ 이므로 $\lambda_j\ge0$ 이 강제됩니다. 양의 정부호의 경우도 $\mathbf x\neq\mathbf 0$ 일 때마다 $\mathbf y\neq\mathbf 0$ 이므로 엄격한 부등호로 바꾼 같은 논증으로 증명됩니다. $\blacksquare$

<!--en:a8965fb8-->
$\mathbf x=\mathbf e_1$ 일 때 $\mathbf S$ 에서 :eqref:`eq_mdl-quadform` 의 성립을 확인해 봅시다. 고유좌표는 $\mathbf y=\mathbf V^\top\mathbf e_1=(1/\sqrt2,1/\sqrt2)$ 이고 가중합은 $3\cdot\tfrac12+1\cdot\tfrac12=2$ 가 되어 $\mathbf e_1^\top\mathbf S\mathbf e_1=s_{11}$ 과 일치합니다. 딥러닝에서 양의 정부호성이 등장하는 사례 대부분은 다음 세 가지 귀결로 설명됩니다.

<!--en:bfdc9812-->
* **양의 정부호이면 가역이다.** $\mathbf{A}\succ0$ 이고 $\mathbf{A}\mathbf{x}=\mathbf 0$ 이면 $\mathbf{x}^\top\mathbf{A}\mathbf{x}=0$ 이므로 $\mathbf{x}=\mathbf 0$ 이 강제됩니다.

<!--en:68167778-->
* **그람 행렬과 공분산 행렬은 양의 준정부호이다.** 임의의 행렬 $\mathbf{X}$ 에 대해 $\mathbf{x}^\top\mathbf{X}^\top\mathbf{X}\mathbf{x}=\|\mathbf{X}\mathbf{x}\|^2\ge0$ 이므로 $\mathbf X^\top\mathbf X\succeq0$ 입니다. 엄격한 양의 정부호가 될 필요충분조건은 $\mathbf{X}$ 가 최대 열 랭크를 갖는 것($\mathbf{X}\mathbf{x}=\mathbf 0$ 이면 $\mathbf{x}=\mathbf 0$)입니다. 중심화된 데이터의 표본 공분산 행렬은 그람 행렬을 샘플 수로 나눈 것이므로 언제나 양의 준정부호입니다.

<!--en:0919117f-->
* **양의 정부호 헤세 행렬은 엄격한 국소 최솟값을 보장한다.** $f$ 가 두 번 연속 미분가능하고 $\nabla f(\mathbf x^*)=\mathbf 0$ 이며, 이계 편미분들의 대칭 행렬인 헤세 행렬 $\nabla^2 f(\mathbf x^*)$ 가 양의 정부호라 합시다. 임의의 작은 변위 $\boldsymbol\delta$ 에 대해 2차 테일러 전개(:numref:`subsec_mdl-second-order-taylor`)는 $f(\mathbf x^*+\boldsymbol\delta)=f(\mathbf x^*)+\tfrac12\boldsymbol\delta^\top\nabla^2 f(\mathbf x^*)\boldsymbol\delta+o(\|\boldsymbol\delta\|^2)$ 입니다. :eqref:`eq_mdl-quadform` 에 의해 이차항이 최소 $\tfrac12\lambda_{\min}\|\boldsymbol\delta\|^2>0$ 이므로 $\mathbf x^*$ 는 엄격한 국소 최솟값입니다. 단, 이 조건은 필요조건이 아니라 충분조건임에 유의하십시오. $f(x)=x^4$ 은 그 지점에서의 이계 도함수가 $0$ 이지만 $0$ 에서 엄격한 최솟값을 가집니다.

<!--en:c565d01d-->
양의 정부호성에는 빠른 알고리즘 판정법인 *촐레스키 분해*(Cholesky factorization)도 있습니다. $\mathbf{A}\succ0$ 일 필요충분조건은 양의 대각 원소를 갖는 하삼각 행렬 $\mathbf{L}$ 에 대해 $\mathbf{A}=\mathbf{L}\mathbf{L}^\top$ 로 분해되는 것입니다. 한쪽 방향은 즉각적입니다. 그러한 $\mathbf{L}$ 은 가역이므로 영벡터 아닌 모든 $\mathbf{x}$ 에 대해 $\mathbf{x}^\top\mathbf{A}\mathbf{x}=\|\mathbf{L}^\top\mathbf{x}\|^2>0$ 입니다. 촐레스키 분해가 성공하는지 시도해 보는 것이 양의 정부호성을 판정하는 표준 수치 기법이며 모든 고윳값을 구하는 것보다 훨씬 저렴합니다. 덤으로, 같은 촐레스키 인자 $\mathbf{L}$ 은 독립 표준 가우시안 샘플 $\mathbf z$ 를 공분산이 $\mathbf L\mathbf L^\top=\mathbf A$ 인 샘플 $\mathbf L\mathbf z$ 로 변환해 줍니다.

<!--en:11c70960-->
기하학적으로 고윳값들의 부호는 곡면 $z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 의 형상을 결정합니다(:numref:`fig_mdl-la-psd`). 모든 고윳값이 양수이면 그릇(bowl) 모양, 고윳값 0인 방향을 따라 평평하면 구유(trough) 모양, 부호가 섞여 있으면 안장(saddle) 모양이 됩니다.

<!--en:0c0093ad-->
![세 대각 행렬에 대한 이차 형식 곡면 $z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 는 고윳값 부호에 따라 형상이 정해진다: 모든 $\lambda_i>0$ 일 때 그릇 모양(양의 정부호), 하나의 $\lambda_i=0$ 일 때 구유 모양(양의 준정부호), 부호가 섞여 있을 때 안장 모양(부정부호).](../img/mdl-la-psd.svg)

<!--en:25f08722-->
그람 행렬의 랭크 조건을 고윳값에서 직접 확인할 수 있습니다. 아래에서는 열들이 독립이어서 $\mathbf X^\top\mathbf X$ 가 양의 정부호가 되어야 하는 세로로 긴 행렬 $\mathbf{X}$ 와, 둘째 열이 첫째 열의 두 배여서 고윳값 0을 갖는 양의 준정부호 행렬이 나와야 하는 경우를 비교합니다.

<!--en:c1ef47ea-->
최대 랭크인 경우에는 두 고윳값이 모두 양수입니다. 종속인 경우에는 하나가 0으로 떨어지며, $\mathbf X$ 가 0으로 사상하는 바로 그 방향 $(2,-1)$ 을 따라 이차 형식이 0이 됩니다.

<!--en:9b214841-->
### 레일리 몫

<!--en:9880eb1d-->
항등식(:eqref:`eq_mdl-quadform`)은 부호 판정에 그치지 않고 최대 고윳값과 최소 고윳값을 최적화 문제의 해로 바꾸어 놓습니다. 대칭 행렬 $\mathbf{A}$ 에 대해 *레일리 몫*(Rayleigh quotient)을 다음과 같이 정의합니다.

<!--en:e0393cc2-->
이는 단위 제곱 길이당 이차 형식을 측정하며, $\mathbf{x}$ 가 고유벡터일 때마다 $R(\mathbf{x})$ 는 그 고윳값과 같아집니다. 이 소절 전체에서는 고윳값들을 절댓값이 아닌 부호 있는 값 순서 $\lambda_1\ge\cdots\ge\lambda_n$ 으로 정렬합니다.

<!--en:b3fc5281-->
**명제 (레일리).** *고윳값이 $\lambda_1\ge\cdots\ge\lambda_n$ 인 대칭 행렬 $\mathbf{A}$ 에 대해 다음이 성립하며,*

<!--en:5bc1af9b-->
*최댓값과 최솟값은 각각 대응하는 고유벡터에서 달성된다.*

<!--en:0b420877-->
**증명.** $\mathbf{x}$ 를 스케일링해도 $R(\mathbf{x})$ 는 변하지 않으므로 단위 벡터로만 관심을 제한해도 됩니다. $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$ 로 놓으면 노름이 보존되고($\|\mathbf y\|=\|\mathbf x\|=1$) :eqref:`eq_mdl-quadform` 의 우변이 $R(\mathbf x)=\sum_i\lambda_i y_i^2$ 으로 바뀝니다. 이는 합이 $1$ 인 음이 아닌 가중치 $y_i^2$ 들로 낸 고윳값들의 가중평균입니다. 모든 가중평균은 최솟값과 최댓값 사이에 놓이므로 $\lambda_n\le R(\mathbf x)\le\lambda_1$ 이며, $\mathbf x=\mathbf v_1$ 또는 $\mathbf x=\mathbf v_n$ 에서 단일 좌표에 모든 가중치를 실으면 두 경계에 도달합니다. $\blacksquare$

<!--en:34f6061a-->
예제 대칭 행렬 $\mathbf S$ 에 적용하면 $R(\mathbf x)$ 는 $[1,3]$ 구간을 움직이며, $45^\circ$ 방향의 고유벡터에서 정점을 찍고 $135^\circ$ 방향의 고유벡터에서 최솟값에 도달합니다. 그 사이의 모든 중간 방향은 제곱 고유좌표 비율에 맞춰 고윳값 $1$ 과 $3$ 을 혼합합니다.

<!--en:9fcb735f-->
부분 공간들에 대해 최대화하면 중간 고윳값들도 모두 복원됩니다. *쿠란트–피셔 정리*(Courant–Fischer theorem)에 따르면 $\lambda_j=\max_{\dim U=j}\ \min_{\mathbf 0\neq\mathbf x\in U}R(\mathbf x)$, 즉 모든 $j$ 차원 부분 공간 $U$ 에 걸쳐 보장되는 가장 높은 최소 레일리 몫으로 주어집니다(:exref:`ex_mdl-eigendecomposition-computed-eigenvalue-accuracy` 의 (d)번에서 증명을 안내합니다).

<!--en:77548198-->
양 끝 고윳값의 두 가지 응용이 이 책 전반에 반복해 등장합니다. 첫째, 임의의 행렬 $\mathbf A$ 에 대해 $\mathbf A^\top\mathbf A$ 의 최대 레일리 몫은 $\max_{\mathbf x\neq\mathbf 0}\|\mathbf A\mathbf x\|^2/\|\mathbf x\|^2$, 즉 $\mathbf A$ 가 벡터를 늘릴 수 있는 최대 배율의 제곱입니다. 둘째, $\mathbf A\succ0$ 인 볼록 이차 함수 $f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf A\mathbf x$ 위에서의 경사 하강법을 생각해 봅시다. 업데이트 식은 $\mathbf x\leftarrow(\mathbf I-\eta\mathbf A)\mathbf x$ 입니다. :eqref:`eq_mdl-eig-power-expansion` 에 의해 매 스텝마다 각 고유좌표에 $1-\eta\lambda_i$ 가 곱해지므로, 모든 시작점에서 수렴하기 위한 필요충분조건은 모든 $i$ 에 대해 $|1-\eta\lambda_i|<1$, 즉 $0<\eta<2/\lambda_{\max}$ 인 것입니다. 따라서 최대 고윳값이 스텝 크기의 상한을 정하며(:numref:`sec_mdl-gradient-based-optimization` 의 매끄러움 상수 $L$), $\eta\le1/\lambda_{\max}$ 인 스텝 크기에서는 최소 고윳값이 가장 느린 수축률 $1-\eta\lambda_{\min}$ 을 지배합니다. 두 고윳값의 비율 $\lambda_{\max}/\lambda_{\min}$ 이 곧 $\mathbf A$ 의 조건수이며, :numref:`subsec_mdl-condition-number` 에서 이를 임의의 행렬로 일반화합니다.

<!--en:5f778ebe-->
### 표본 공분산과 마르첸코–파스투르 법칙

<!--en:1a59b3bd-->
고차원 데이터에서 구조를 찾을 때는 표본 공분산 행렬의 상위 고윳값들을 살펴봅니다. 하지만 어느 고윳값이 진정으로 큰지 판단하려면 먼저 기준선이 필요합니다. 데이터에 아무런 구조도 없을 때 고윳값들은 어떤 모습을 띨까요? 평균이 $0$ 이고 분산이 $1$ 인 독립 좌표들을 갖는 $d$ 차원 순수 잡음 샘플 $n$ 개를 뽑아(참 공분산 행렬은 $\mathbf I$) $\mathbf X\in\mathbb R^{n\times d}$ 의 행으로 쌓았다고 합시다. 과연 표본 공분산 $\mathbf C=\tfrac1n\mathbf X^\top\mathbf X$ 의 고윳값들은 $1$ 주위에 촘촘히 모일까요? 임의의 단위 벡터 $\mathbf w$ 에 대해 레일리 몫 $\mathbf w^\top\mathbf C\mathbf w$ 는 $\mathbf w$ 위로 사영된 데이터의 표본 분산입니다. 따라서 $\mathbf C$ 의 양 끝 고윳값들은 변동이 가장 큰 방향과 가장 작은 방향을 따른 표본 분산이며, 주성분 분석이 구조로 해석하는 바로 그 양입니다(:numref:`subsec_mdl-pca`).

<!--en:7d4bb3e7-->
놀랍게도 고윳값들은 $1$ 근처에 모이지 *않습니다*. *종횡비*(aspect ratio) $c=d/n\le1$ 을 고정한 채 $d,n\to\infty$ 로 보내면 $\mathbf C$ 의 고윳값 히스토그램은 다음 구간 위에서 정의된 결정론적 밀도 함수로 수렴합니다.

<!--en:76069afe-->
이를 *마르첸코–파스투르 벌크*(Marchenko–Pastur bulk) :cite:`Marchenko.Pastur.1967` 라 부르며, 잡음이 유한한 4차 모멘트를 갖기만 하면 양 끝 고윳값들도 이 구간의 양 경계선(에지)으로 정확히 수렴합니다. $c>1$ 일 때는 행렬 $\mathbf C$ 의 랭크가 기껏해야 $n<d$ 이므로 벌크에 더해 최소 $d-n$ 개의 고윳값이 정확히 0이 됩니다. 차원당 샘플이 네 개($c=1/4$)나 있어도 순수 잡음 고윳값들은 $[0.25,2.25]$ 전 구간에 넓게 퍼집니다. 즉 가장 시끄러운 무작위 방향의 표본 분산은 참 분산의 두 배가 넘고, 가장 조용한 방향은 4분의 1에 불과합니다. $n=4000$, $d=1000$ 정도만 되어도 이 점근 극한은 놀라울 만큼 정확합니다. 직접 시험해 봅시다.

<!--en:96dd23cd-->
실행할 때마다 최소 고윳값과 최대 고윳값이 예측된 경계선 $0.25$ 및 $2.25$ 에서 소수점 둘째 자리 이내에 안착합니다. 이 벌크 안에 들어오는 고윳값은 순수 잡음과 구별할 수 없으며, 상단 경계선 위로 뚜렷이 벗어난 고윳값만이 진정한 구조의 증거가 됩니다. :exref:`ex_mdl-eigendecomposition-spiked-covariance` 에서는 신호가 벌크 밖으로 빠져나오려면 얼마나 강해야 하는지 탐구합니다.

<!--en:293d28b6-->
이 절 내내 두 가지를 당연한 전제로 삼았습니다. 행렬의 고윳값을 실제로 계산할 수 있다는 점, 그리고 고윳값이 충분히 많은 스텝 뒤뿐만 아니라 몇 스텝 뒤의 거듭제곱 거동까지 잘 알려 준다는 점입니다. 거대한 행렬이나 대칭에서 멀리 떨어진 행렬에서는 두 가정 모두 안전하지 않으며, :numref:`sec_mdl-spectra-in-practice` 에서 두 문제를 본격적으로 다룹니다.

<!--en:30ac03ff-->
## 요약

<!--en:fbf997b0-->
고유벡터 좌표계에서 대각화 가능 행렬은 스칼라 목록처럼 작용하여($\mathbf A^k\mathbf x=\sum_i c_i\lambda_i^k\mathbf v_i$) 마르코프 연쇄, 심층 선형 신경망, 이차 함수 위 경사 하강법의 반복 적용을 명쾌하게 설명합니다. $\mathbb C$ 위에서 완전한 고유기저가 존재할 필요충분조건은 모든 고윳값의 기하적 중복도가 대수적 중복도와 일치하는 것이며, 그렇지 않으면 조르당 블록이 $k$ 에 대한 다항식 인자를 도입해 과도 성장을 일으킬 수 있고, 복소 켤레쌍은 불변 평면에서의 회전 및 스케일링에 대응합니다. 실대칭 행렬은 두 함정을 모두 피해 언제나 실수 고윳값과 정규직교 고유기저를 가집니다. 그 이차 형식은 제곱들의 가중합이 되므로 고윳값 부호가 양의 정부호성을 결정하며, 양 끝 고윳값은 레일리 몫의 최댓값과 최솟값이 됩니다. 마지막으로 순수 잡음 표본 공분산의 고윳값들은 마르첸코–파스투르 구간에 걸쳐 퍼지므로 벌크 상단 경계선 위로 벗어난 고윳값만이 실제 구조를 알리는 신호가 됩니다.

<!--en:2294243a-->
## 연습 문제

<!--en:bd59a684-->
1. **대각합, 행렬식, 정부호성.** :eqref:`eq_mdl-det-eig` 및 :eqref:`eq_mdl-tr-eig` 의 두 항등식은 합과 곱을 통해 $2\times2$ 행렬의 두 고윳값을 결정합니다.
    1. 특성다항식을 세우지 않고 대각합과 행렬식만으로 $\left(\begin{smallmatrix}4&1\\1&4\end{smallmatrix}\right)$ 의 고윳값들을 구한 뒤 고유벡터들을 찾으십시오. 대각합이 $5/4$ 이고 행렬식이 $1/4$ 인 서퍼 행렬 $\mathbf P$ 에 대해서도 같은 작업을 수행하십시오.
    1. $2\times2$ 대칭 행렬이 양의 정부호일 필요충분조건은 대각합과 행렬식이 둘 다 양수인 것임을 보이십시오. 양의 준정부호성을 특징짓는 대각합과 행렬식의 부호 조건은 무엇입니까?
    1. 세 행렬 $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$, $\left(\begin{smallmatrix}1&2\\2&1\end{smallmatrix}\right)$, $\left(\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\right)$ 은 각각 임계점 $\mathbf{0}$ 에서 이차 함수 $f(\mathbf{x})=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 의 헤세 행렬입니다. (b)를 이용해 각 $f$ 에서 원점이 엄격한 최솟값인지, 엄격하지 않은 최솟값인지, 아니면 안장점인지 판정하십시오. 안장점인 경우에는 $f$ 가 감소하는 방향을 하나 제시하십시오.
    1. $\left(\begin{smallmatrix}a&b\\b&c\end{smallmatrix}\right)$ 의 촐레스키 인자 $\mathbf{L}$ 이 대각 원소 $\sqrt a$ 와 $\sqrt{(ac-b^2)/a}$ 를 가짐을 보이십시오. 양의 대각 원소를 갖는 인자가 존재할 조건이 왜 (b)의 판정법과 정확히 일치합니까?
   :exlabel:`ex_mdl-eigendecomposition-trace-determinant`

<!--en:3db8ce94-->
1. **랭크와 0 고윳값.** 본문에서는 대각화 가능 행렬의 랭크가 중복도를 포함해 센 0이 아닌 고윳값의 개수와 같음을 보였습니다.
    1. $\mathbf{N}=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ 의 랭크와 고윳값들을 구하십시오. 대각화 가능 행렬에 대한 본문의 논증 중 어느 단계가 $\mathbf{N}$ 에서 깨집니까?
    1. $n\times n$ 행렬 $\mathbf{A}$ 의 고윳값 $0$ 의 기하적 중복도를 $g_0$ 이라 합시다($0$ 이 고윳값이 아니면 $g_0=0$). 모든 정사각 행렬에 대해 $\operatorname{rank}\mathbf{A}=n-g_0$ 임을 보이십시오. 이로부터 랭크는 대수적 중복도로 센 0이 아닌 고윳값 개수 이상이며, 등호가 성립할 필요충분조건은 고윳값 $0$ 이 결함 고윳값이 아닌 것임을 결론지으십시오.
    1. 행렬의 *특잇값*은 양의 준정부호 행렬 $\mathbf A^\top\mathbf A$ 의 고윳값 제곱근인 $\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$ 입니다. $\mathbf{N}$ 과 :numref:`subsec_mdl-jordan` 의 조르당 블록 $\mathbf{J}_m(0)$ 의 특잇값들을 구하고, 0이 아닌 특잇값의 개수를 랭크 및 0이 아닌 고윳값의 개수와 비교하십시오.
   :exlabel:`ex_mdl-eigendecomposition-rank-zero-eigenvalues`

<!--en:5aa1e4c1-->
1. **중심화 행렬.** $\mathbf{1}\in\mathbb{R}^n$ 을 모든 원소가 1인 벡터라 하고 $\mathbf{H}=\mathbf{I}-\tfrac1n\mathbf{1}\mathbf{1}^\top$ 라 합시다.
    1. $\mathbf{x}^\top(n\mathbf{I}-\mathbf{1}\mathbf{1}^\top)\mathbf{x}$ 를 차이 $x_i-x_j$ 들의 제곱합으로 표현하여 $n\mathbf{I}-\mathbf{1}\mathbf{1}^\top$ 이 양의 준정부호임을 보이십시오. 이어서 $n\mathbf{I}-\mathbf{1}\mathbf{1}^\top$ 의 모든 고윳값과 고유벡터를 구하십시오.
    1. $\mathbf{H}$ 가 대칭이고 $\mathbf{H}^2=\mathbf{H}$ 를 만족함을 보인 뒤, (a)로부터 그 고윳값들과 랭크를 연역하십시오.
    1. $\mathbf{X}\in\mathbb{R}^{n\times d}$ 의 행들이 $n$ 개의 샘플이라 합시다. 모든 행에서 표본 평균을 빼면 $\mathbf{H}\mathbf{X}$ 가 되어 표본 공분산 행렬은 $\mathbf{C}=\tfrac1n\mathbf{X}^\top\mathbf{H}\mathbf{X}$ 가 됩니다. $\mathbf{C}\succeq0$ 이고 $\operatorname{rank}\mathbf{C}\le n-1$ 임을 보이십시오. $256$ 개 예제로 이루어진 미니배치에서 계산한 $512$ 차원 임베딩의 표본 공분산 행렬은 최소 몇 개의 0 고윳값을 가집니까? 이는 :numref:`subsec_mdl-sample-covariance-mp` 에서 $c=d/n>1$ 인 경우에 해당하며, $\mathbf{C}$ 에 대한 어떤 연산들을 불가능하게 만듭니까?

   *Gilbert Strang의 [MIT 18.065 Problem Sets](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/cd4c57b7e61b8ca9fdd3511a30aca052_MIT18_065S18PSets.pdf), Lecture 13 연습 문제 4번에서 각색함.*
   :exlabel:`ex_mdl-eigendecomposition-centering-matrix`

<!--en:be95b9c1-->
1. [code] **계산된 고윳값의 정확도.** ● `np.linalg.eigvals` 이면의 알고리즘은 후방 안정적입니다. 배정밀도에서 $\epsilon_{\textrm{mach}}\approx2.2\times10^{-16}$ 일 때 $\|\mathbf{E}\|_2$ 가 $\epsilon_{\textrm{mach}}\|\mathbf{A}\|_2$ 차수인 행렬 $\mathbf{A}+\mathbf{E}$ 의 정확한 고윳값을 반환합니다 :cite:`Golub.Van-Loan.1996`. 그러나 작은 섭동만으로도 결함 고윳값은 $\varepsilon$ 의 분수 거듭제곱만큼 크게 이동할 수 있습니다.
    1. $\mathbf{e}_1,\ldots,\mathbf{e}_m$ 을 표준 기저 벡터라 합시다. 조르당 블록의 왼쪽 아래 모서리에 $\varepsilon$ 을 놓은 행렬 $\mathbf{J}_m(\lambda)+\varepsilon\,\mathbf{e}_m\mathbf{e}_1^\top$ 의 고윳값들이 단위원 위의 $m$ 제곱근 $\omega$ 들에 대해 $\lambda+\varepsilon^{1/m}\omega$ 임을 보이십시오.
    1. $m=1,\ldots,4$ 에 대해 가우시안 행렬의 QR 분해에서 얻은 직교 행렬 $\mathbf{Q}$ 로 $\mathbf{Q}\mathbf{J}_m(2)\mathbf{Q}^\top$ 를 구성하고, 계산된 고윳값 $\hat\lambda_i$ 에 대한 $\max_i|\hat\lambda_i-2|$ 의 $20$ 회 추출 중앙값을 기록하십시오. 이를 $\epsilon_{\textrm{mach}}^{1/m}$ 과 비교하고, 대칭 행렬 $\mathbf{Q}(2\mathbf{I})\mathbf{Q}^\top$ 에 대해서도 반복하십시오.
    1. $\mathbf{A}$ 와 $\mathbf{E}$ 가 대칭 행렬이라 합시다. :numref:`subsec_mdl-rayleigh` 의 레일리 명제를 이용해 $\lambda_{\max}(\mathbf{A}+\mathbf{E})\le\lambda_{\max}(\mathbf{A})+\|\mathbf{E}\|_2$ 와 $\lambda_{\min}(\mathbf{A}+\mathbf{E})\ge\lambda_{\min}(\mathbf{A})-\|\mathbf{E}\|_2$ 를 보이십시오. 이것이 (b)의 대칭 행렬 결과를 어떻게 설명합니까?
    1. $\lambda_1\ge\cdots\ge\lambda_n$ 인 대칭 행렬 $\mathbf A$ 에 대해 쿠란트–피셔 정리 $\lambda_j=\max_{\dim U=j}\ \min_{\mathbf 0\neq\mathbf x\in U}R(\mathbf x)$ 를 증명하십시오. 상한을 보일 때는 $U$ 를 차원이 $n-j+1$ 인 $\operatorname{span}(\mathbf v_j,\ldots,\mathbf v_n)$ 과 교집합하여 교집합이 최소 직선 하나를 포함함을 이용하고, 하한을 보일 때는 $U=\operatorname{span}(\mathbf v_1,\ldots,\mathbf v_j)$ 를 택하십시오. 이로부터 (c)를 모든 고윳값으로 확장하는 바일 부등식(Weyl's inequality) $|\lambda_j(\mathbf A+\mathbf E)-\lambda_j(\mathbf A)|\le\|\mathbf E\|_2$ 를 모든 $j$ 에 대해 유도하십시오.
   :exlabel:`ex_mdl-eigendecomposition-computed-eigenvalue-accuracy`

<!--en:cb98fd12-->
1. [code] **벌크 위로 솟은 스파이크.** ● :numref:`subsec_mdl-sample-covariance-mp` 에서는 마르첸코–파스투르 벌크를 순수 잡음 고윳값의 범위로 다루었습니다. 이제 데이터에 실제 신호 방향이 하나 들어 있다고 가정합시다. $n$ 개 샘플의 좌표들이 모두 분산 $1$ 인 독립 가우시안이지만 첫 번째 좌표만 분산이 $1+\beta$ 라고 합시다. $c=d/n$ 을 고정하고 $n\to\infty$ 로 보낼 때 :citet:`Baik.Silverstein.2006` 에서는 $\mathbf{C}=\tfrac1n\mathbf{X}^\top\mathbf{X}$ 의 최대 고윳값이 다음으로 수렴함을 보였습니다:

   $$
   \lambda_{\max}\to\begin{cases}(1+\sqrt c)^2, & \beta\le\sqrt c,\\
   (1+\beta)\left(1+c/\beta\right), & \beta>\sqrt c.\end{cases}
   $$

    1. $n=2000$, $d=500$ 에서 $\beta\in\{0,0.3,0.5,0.7,1,2\}$ 에 대해 5회 추출 평균으로 $\mathbf{C}$ 의 최대 고윳값을 계산하고 위 이론적 예측과 비교하십시오.
    1. $d=500$, $\beta=0.4$ 를 고정하고 위 공식을 사용해 최대 고윳값이 벌크를 벗어나기 시작하는 표본 크기 $n$ 을 구하십시오. 이어서 표본 수를 $n\in\{500,1000,2000,4000,8000\}$ 으로 늘려 가며 최대 고윳값을 벌크 상단 경계선, 이론적 예측값, 그리고 같은 $n$ 에서 $\beta=0$ 일 때의 최대 고윳값과 비교하십시오. 왜 $n=4000$ 에서는 분리가 눈에 잘 띄지 않습니까?
    1. 어떤 실무자가 벌크 상단 경계선을 초과하는 고윳값의 주성분들만 유지한다고 합시다. $c=1/4$ 에서 어떤 방향이 유지되려면 그 분산이 얼마나 커야 합니까? 다른 방향들보다 분산이 $10\%$ 더 큰 방향을 검출하려면 차원당 몇 개의 샘플이 필요합니까?
   :exlabel:`ex_mdl-eigendecomposition-spiked-covariance`

<!--en:74216e99-->
[토론](https://d2l.discourse.group/t/411)

<!--en:91071da4-->
[토론](https://d2l.discourse.group/t/1086)

<!--en:d25e7816-->
[토론](https://d2l.discourse.group/t/1087)

<!--en:d25e7816-2-->
[토론](https://d2l.discourse.group/t/1087)

<!--en:0ad021f7-->
고윳값 분해<br>**고유벡터 · 대각화와 행렬 거듭제곱 · 결함 및 복소 스펙트럼 · 스펙트럼 정리 · 이차 형식**

<!--en:07e092c7-->
::: {.slide title="반복 행렬 적용: P⁵⁰은 어디에 도달하는가?"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:51515f10-->
- **머신러닝의 반복 선형 변환:** 심층 선형 신경망은 $\mathbf{W}^{50}\mathbf{x}$ 를 적용하고, 이차 함수 위 경사 하강법은 오차를 $(\mathbf{I} - \eta\mathbf{H})^k$ 로 갱신하며, 마르코프 연쇄는 전이 행렬 $\mathbf{p}_{k+1} = \mathbf{P}\mathbf{p}_k$ 를 반복한다.

<!--en:b931c8b8-->
- **2페이지 무작위 서퍼:** 페이지 1에서는 각각 $1/2$ 확률로 1이나 2로 이동하고, 페이지 2에서는 $1/4$ 확률로 1로 돌아가거나 $3/4$ 확률로 머문다:
  $$\mathbf{P} = \begin{bmatrix}1/2 & 1/4 \\ 1/2 & 3/4\end{bmatrix}$$

<!--en:a5bc4ceb-->
- **빠른 수렴:** $\mathbf{p}_0 = (1, 0)$ 에서 출발하면 $(0.5, 0.5)$ $\to$ $(0.375, 0.625)$ $\to$ $(0.344, 0.656)$ 으로 이동한다. 고유벡터는 극한 분포와 정확한 수렴률을 동시에 설명한다.

<!--en:d1b9821f-->
::: {.slide title="고유벡터: 행렬이 오직 늘리거나 줄이기만 하는 방향"}

<!--en:55623f5d-->
[핵심 정의]{.kicker}

<!--en:16d1c86a-->
- **고유쌍 방정식 ($\mathbf{v} \neq \mathbf{0}$):** $\mathbf{A}$ 가 영벡터 아닌 $\mathbf{v}$ 에 순수 스칼라배로 작용할 때 $\mathbf{v}$ 를 $\mathbf{A}$ 의 *고유벡터*, $\lambda$ 를 *고윳값*이라 한다:
  $$\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$$

<!--en:5700a82a-->
- **서퍼 행렬의 고유쌍:** $\mathbf{P}(1, 2) = 1\cdot(1, 2)$(정상 방향, $\lambda_1 = 1$) 및 $\mathbf{P}(1, -1) = \tfrac{1}{4}(1, -1)$(감쇠 오차 방향, $\lambda_2 = 1/4$).

<!--en:66b1f7ef-->
- **비회전 축 대 최대 신축 축:** 고유벡터는 *회전하지 않는* 방향을 가리키며, 대칭 행렬에서는 변환된 단위 원의 타원 축과 일치하지만 일반 행렬에서는 그렇지 않다.

<!--en:fc67d781-->
::: {.slide title="det(A − λI) = 0으로 고윳값 찾기"}

<!--en:a7d96a6e-->
[특성다항식]{.kicker}

<!--en:9220199f-->
- **특이 조건:** $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ 를 $(\mathbf{A} - \lambda\mathbf{I})\mathbf{v} = \mathbf{0}$ 으로 다시 쓰면 영벡터 아닌 고유벡터 $\mathbf{v}$ 가 존재할 필요충분조건은 $\mathbf{A} - \lambda\mathbf{I}$ 가 특이 행렬인 것이다:
  $$p(\lambda) = \det(\mathbf{A} - \lambda\mathbf{I}) = 0$$

<!--en:9ed3f91b-->
- **$2 \times 2$ 서퍼 행렬 계산:** $\det(\mathbf{P} - \lambda\mathbf{I}) = (\tfrac{1}{2}-\lambda)(\tfrac{3}{4}-\lambda) - \tfrac{1}{8} = \lambda^2 - \tfrac{5}{4}\lambda + \tfrac{1}{4} = (\lambda - 1)(\lambda - \tfrac{1}{4})$ 에서 근 $\lambda_1 = 1$ 과 $\lambda_2 = 1/4$ 을 얻는다.

<!--en:7a873051-->
- **고유공간 구하기:** $(\mathbf{P} - \mathbf{I})\mathbf{v} = \mathbf{0}$ 에 $\lambda_1 = 1$ 을 대입하면 $-\tfrac{1}{2}v_1 + \tfrac{1}{4}v_2 = 0 \implies \mathbf{v}_1 = (1, 2)$ 이고, $\lambda_2 = 1/4$ 을 대입하면 $\tfrac{1}{4}v_1 + \tfrac{1}{4}v_2 = 0 \implies \mathbf{v}_2 = (1, -1)$ 이다.

<!--en:5c8470bc-->
::: {.slide title="실제 라이브러리의 고윳값 계산법"}

<!--en:6b28b2b8-->
[수치 고윳값 솔버]{.kicker}

<!--en:dc9d14ac-->
- **$p(\lambda) = 0$ 을 직접 풀지 말라:** $n \ge 5$ 에서는 거듭제곱근 공식이 없으며 다항식의 근은 계수 반올림 오차에 극도로 민감하다.

<!--en:827cdce7-->
- **반복 직교 닮음 변환 (QR / 슈어):** 솔버는 $\mathbf{A}_{k+1} = \mathbf{Q}_k^\top\mathbf{A}_k\mathbf{Q}_k$ 를 반복 적용해 고윳값을 보존하면서 비대각 원소를 0으로 몬다.

<!--en:b023b24c-->
- **삼각 행렬 판독:** 상삼각 형태가 되면 $\det(\mathbf{U} - \lambda\mathbf{I}) = \prod_i (u_{ii} - \lambda)$ 에 의해 대각선 위에 모든 고윳값이 드러난다.

<!--en:91f67ff8-->
::: {.slide title="대각화는 행렬 거듭제곱을 스칼라 거듭제곱으로 바꾼다"}

<!--en:68039e91-->
[대각화]{.kicker}

<!--en:75bae96a-->
- **고유기저 분해 ($\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$):** 선형 독립 고유벡터 $n$ 개를 $\mathbf{V}$ 에 쌓으면 $\mathbf{A}\mathbf{V} = \mathbf{V}\boldsymbol{\Lambda}$ 가 된다.

<!--en:b4aabba2-->
- **망원 소거 거듭제곱:** $\mathbf{A}^k = \mathbf{V}\boldsymbol{\Lambda}^k\mathbf{V}^{-1}$ 에서 내부의 $\mathbf{V}^{-1}\mathbf{V} = \mathbf{I}$ 가 상쇄되어 $\mathbf{A}^k\mathbf{x} = \sum_{i=1}^n c_i\lambda_i^k\mathbf{v}_i$ ($\mathbf{c} = \mathbf{V}^{-1}\mathbf{x}$)가 된다.

<!--en:c67927b8-->
- **서퍼 닫힌 공식:** 클릭마다 오차가 $4$ 로 나뉘며 $\mathbf{p}_k = \tfrac{1}{3}(1, 2) + \tfrac{2}{3}(\tfrac{1}{4})^k(1, -1) \to (1/3, 2/3)$ 으로 수렴한다.

<!--en:dd43fd2c-->
::: {.slide title="닫힌 형태 고유 전개식의 검증"}

<!--en:5efedb90-->
[코드로 보는 대각화]{.kicker}

<!--en:4b09123a-->
행렬 곱셈 50회 $\mathbf{P}^{50}\mathbf{p}_0$ 와 스칼라 거듭제곱 공식 $\sum_i c_i \lambda_i^{50}\mathbf{v}_i$ 는 기계 정밀도까지 일치하며, 연속 오차는 매 스텝 $4$ 로 나뉜다:

<!--en:e940118e-->
**일반 행렬 함수:** 동일한 고유기저 레시피로 역행렬 $\mathbf{A}^{-1} = \mathbf{V}\boldsymbol{\Lambda}^{-1}\mathbf{V}^{-1}$(모든 $\lambda_i \neq 0$ 일 때)과 연속 시간 미분방정식 $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ 를 위한 행렬 지수 $e^{\mathbf{A}t} = \mathbf{V}e^{\boldsymbol{\Lambda}t}\mathbf{V}^{-1}$ 을 정의한다.

<!--en:e9430aeb-->
::: {.slide title="닮음 불변량: 대각합과 행렬식"}

<!--en:4aaadf4b-->
[닮음과 불변량]{.kicker}

<!--en:df7b6c5b-->
- **기저 불변성:** 닮은 행렬 $\mathbf{A}' = \mathbf{B}\mathbf{A}\mathbf{B}^{-1}$ 은 특성다항식 $\det(\mathbf{A} - \lambda\mathbf{I}) = \prod_{i=1}^n (\lambda_i - \lambda)$ 를 공유한다.

<!--en:a9366444-->
- **대각합 및 행렬식 항등식:** 모든 정사각 행렬에서 $\operatorname{tr}\mathbf{A} = \sum_{i=1}^n \lambda_i$ 와 $\det\mathbf{A} = \prod_{i=1}^n \lambda_i$ 가 성립한다.

<!--en:4ec40e25-->
- **$2 \times 2$ 지름길:** $p(\lambda) = \lambda^2 - (\operatorname{tr}\mathbf{A})\lambda + \det\mathbf{A} = 0$.

<!--en:57c0eb7c-->
::: {.slide title="서로 다른 고윳값은 선형 독립을 보장한다"}

<!--en:9852fda4-->
[중복도와 대각화 가능성]{.kicker}

<!--en:7aac4cfe-->
- **서로 다른 고윳값 $\implies$ 독립 고유벡터:** 최소 종속 관계식에 $\mathbf{A} - \lambda_m\mathbf{I}$ 를 적용하는 증명으로 서로 다른 $n$ 개의 고윳값이 항상 $\mathbf{A}$ 를 대각화함을 보인다.

<!--en:76573358-->
- **중복도 부등식 ($1 \le g(\lambda) \le a(\lambda)$):** 기하적 중복도 $g(\lambda) = \dim\ker(\mathbf{A} - \lambda\mathbf{I})$ 는 근의 중복도 $a(\lambda)$ 를 결코 넘지 않는다.

<!--en:989bd8ce-->
- **대각화 판정법:** $\mathbf{A}$ 가 $\mathbb{C}$ 위에서 대각화 가능할 필요충분조건은 모든 고윳값 $\lambda$ 에서 $g(\lambda) = a(\lambda)$ 인 것이다.

<!--en:6da75ed7-->
::: {.slide title="결함 행렬: 고유기저가 없는 전단 변환"}

<!--en:230650df-->
[대각화가 실패할 때]{.kicker}

<!--en:4f08bac6-->
- **중근 ($\lambda = 1$ 이 두 번):** 수평 전단 $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 은 $\det(\mathbf{T} - \lambda\mathbf{I}) = (1 - \lambda)^2 = 0$ 이므로 대수적 중복도가 $a(1) = 2$ 이다.

<!--en:78bf7c71-->
- **단일 고유방향 ($g(1) = 1$):** $(\mathbf{T} - \mathbf{I})\mathbf{v} = \left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)\mathbf{v} = \mathbf{0}$ 을 풀면 $v_2 = 0$ 이 강제되어 수평축 $\operatorname{span}\{(1, 0)\}$ 만 남는다.

<!--en:d8a2e493-->
- **거듭제곱 아래 선형 드리프트:** $g(1) < a(1)$ 이므로 $\mathbf{T}$ 는 *결함 행렬*이며, $\lambda = 1$ 임에도 거듭제곱 $\mathbf{T}^k = \left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ 이 $k$ 에 따라 선형으로 커진다.

<!--en:227feb56-->
::: {.slide title="조르당 블록은 λᵏ에 k의 다항식을 곱한다"}

<!--en:0f2d91f9-->
[조르당 표준형]{.kicker}

<!--en:abd93422-->
- **조르당 블록 ($\mathbf{J}_m(\lambda) = \lambda\mathbf{I} + \mathbf{N}$):** 멱영 이동 $\mathbf{N}^m = \mathbf{0}$ 에 의해 $\mathbf{J}_2(\lambda)^k = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}$ 이 된다.

<!--en:cd5fe572-->
- **과도 증폭:** $\lambda = 0.99$ 일 때 $k(0.99)^{k-1}$ 은 $k = 100$ 에서 $37.0$ 까지 치솟은 뒤에야 감쇠한다.

<!--en:123cc1fe-->
::: {.slide title="조르당 블록은 λᵏ에 k의 다항식을 곱한다 (계속)"}

<!--en:0f2d91f9-2-->
[조르당 표준형]{.kicker}

<!--en:b8d52b9d-->
::: {.slide title="복소수 고윳값은 회전과 스케일링을 함께 부호화한다"}

<!--en:7a8e3bc2-->
[실수 행렬의 복소 스펙트럼]{.kicker}

<!--en:98e9804b-->
- **실수 불변 평면:** $\mathbf{A}(\mathbf{u} + i\mathbf{v}) = (a + ib)(\mathbf{u} + i\mathbf{v})$ 를 실수부와 허수부로 분리하면 기저 $\mathbf{B} = [\mathbf{v}\;\;\mathbf{u}]$ 에서 $\mathbf{B}^{-1}\mathbf{A}\mathbf{B} = r\mathbf{R}_\theta$ 가 된다.

<!--en:7ad9bf2b-->
- **절댓값과 편각:** 크기 $r = \sqrt{a^2 + b^2}$ 만큼 스케일링하고 각도 $\theta = \arg(a + ib)$ 만큼 회전한다.

<!--en:c1f34002-->
- **관통 예제 행렬 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$:** $\lambda = 2 \pm i = \sqrt{5}\,e^{\pm i\,26.6^\circ}$.

<!--en:1da9503e-->
::: {.slide title="관통 예제 행렬 A의 타원 나선"}

<!--en:241031c3-->
[코드로 보는 복소 스펙트럼]{.kicker}

<!--en:001bb5f3-->
복소 고유벡터의 실수부와 허수부를 추출하면 $\mathbf{A}$ 가 정확한 블록 $\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$ 으로 변환되는 반면, 표준 좌표계에서는 스텝별 노름 비율이 불균일하게 나타난다:

<!--en:a23ab865-->
::: {.slide title="관통 예제 행렬 A의 타원 나선 (계속)"}

<!--en:241031c3-2-->
[코드로 보는 복소 스펙트럼]{.kicker}

<!--en:23094045-->
**스텝별 비율이 $1.4$ 와 $3.5$ 사이를 오가는 이유:** 회전–스케일링은 직교하지 않는 기저 $(\mathbf{v}, \mathbf{u})$ 에서만 균일하며, 표준 좌표계에서는 기울어진 타원을 따라 나선을 그리면서 기하평균 성장률이 $\sqrt{5} \approx 2.236$ 으로 수렴한다.

<!--en:ae095b18-->
::: {.slide title="실수 정사각 행렬의 세 가지 기본 거동"}

<!--en:52fed4ce-->
[실수 조르당 표준형 종합]{.kicker}

<!--en:a5f7d86b-->
- **1. 서로 다른 실수 고윳값:** 실수 축을 따른 순수 지수 스케일링 $\lambda_i^k$ (서퍼 $\mathbf{P}$, 대칭 $\mathbf{S}$).

<!--en:8d9b3577-->
- **2. 결함 조르당 블록:** 다항식 곱하기 지수 형태 $k\lambda^{k-1}$ 의 드리프트 또는 과도 성장 (전단 $\mathbf{T}$, $\mathbf{J}_2(0.99)$).

<!--en:366a9ee5-->
- **3. 복소 켤레쌍:** 불변 2차원 평면에서의 회전–스케일링 $r^k\mathbf{R}_{k\theta}$ (관통 예제 행렬 $\mathbf{A}$).

<!--en:31c29a8e-->
::: {.slide title="실대칭 행렬의 스펙트럼 정리"}

<!--en:c572779f-->
[대칭 행렬]{.kicker}

<!--en:934f22cc-->
- **스펙트럼 정리 ($\mathbf{A} = \mathbf{A}^\top \implies \mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$):** 실수 고윳값 $\boldsymbol{\Lambda}$ 와 정규직교 고유벡터 $\mathbf{V}^\top\mathbf{V} = \mathbf{I}$ 를 가진다.

<!--en:2831ea0a-->
- **(i) 실수 $\lambda$:** $\lambda\|\mathbf{v}\|^2 = \mathbf{v}^*\mathbf{A}\mathbf{v} = \bar{\lambda}\|\mathbf{v}\|^2 \implies \lambda \in \mathbb{R}$.

<!--en:c65b9c45-->
- **(ii) 직교 $\mathbf{v}_i$:** $\lambda \neq \mu$ 일 때 $(\lambda - \mu)\mathbf{u}^\top\mathbf{v} = 0 \implies \mathbf{u} \perp \mathbf{v}$.

<!--en:15632d1d-->
::: {.slide title="스펙트럼 정리의 귀납 증명과 기하학"}

<!--en:c572779f-2-->
[대칭 행렬]{.kicker}

<!--en:061efea5-->
- **증명 (iii) — 직교 여공간에 대한 귀납법:** $\mathbf{A}$ 의 단위 고유벡터 $\mathbf{v}_1$ 이 주어지면 $\mathbf{x} \perp \mathbf{v}_1 \implies (\mathbf{A}\mathbf{x})^\top\mathbf{v}_1 = \mathbf{x}^\top(\mathbf{A}\mathbf{v}_1) = \lambda_1(\mathbf{x}^\top\mathbf{v}_1) = 0$ 이므로 대칭성이 $(n-1)$ 차원 부분 공간 $U = \mathbf{v}_1^\perp$ 를 불변으로 유지한다.

<!--en:dc98e144-->
- **$U$ 로의 제한:** $U$ 의 정규직교 기저 $\mathbf{Q} \in \mathbb{R}^{n \times (n-1)}$ 을 택하면 더 작은 $(n-1) \times (n-1)$ 대칭 행렬 $\mathbf{C} = \mathbf{Q}^\top\mathbf{A}\mathbf{Q}$ 가 만들어지며, 그 정규직교 고유기저가 $\mathbf{V} = [\mathbf{v}_1\;\;\mathbf{Q}\mathbf{V}']$ 을 완성한다.

<!--en:3a880094-->
- **회전–스케일–역회전 기하학:** $\mathbf{V}^{-1} = \mathbf{V}^\top$ 이므로 대칭 행렬 $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ 는 정규직교 고유축들을 표준 축으로 회전시키고($\mathbf{V}^\top$), 각 축을 $\lambda_i$ 배 늘린 뒤($\boldsymbol{\Lambda}$), 다시 원래대로 회전시킨다($\mathbf{V}$).

<!--en:de6b2b71-->
- **대칭 행렬 예제 $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$:** 단위 고유벡터 $(1, 1)/\sqrt{2}$($\lambda_1 = 3$)와 $(1, -1)/\sqrt{2}$($\lambda_2 = 1$)는 서로 직교하며 출력 타원의 반축과 정확히 일치한다.

<!--en:328c3b8e-->
::: {.slide title="이차 형식과 양의 정부호성"}

<!--en:12555027-->
[이차 형식]{.kicker}

<!--en:38094e0a-->
- **고유좌표에서의 제곱합:** $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ 와 $\mathbf{y} = \mathbf{V}^\top\mathbf{x}$ 를 대입하면 임의의 대칭 이차 형식이 분리된다:
  $$\mathbf{x}^\top\mathbf{A}\mathbf{x} = \mathbf{y}^\top\boldsymbol{\Lambda}\mathbf{y} = \sum_{i=1}^n \lambda_i\,y_i^2 = \sum_{i=1}^n \lambda_i (\mathbf{v}_i^\top\mathbf{x})^2$$

<!--en:472b6319-->
- **고윳값 부호에 따른 정부호성 판정:**
  - *양의 정부호* ($\mathbf{A} \succ 0$, 그릇 모양): $\mathbf{x}^\top\mathbf{A}\mathbf{x} > 0$ (모든 $\mathbf{x} \neq \mathbf{0} \iff$ 모든 $\lambda_i > 0$).
  - *양의 준정부호* ($\mathbf{A} \succeq 0$, 구유 모양): $\mathbf{x}^\top\mathbf{A}\mathbf{x} \ge 0$ (모든 $\mathbf{x} \iff$ 모든 $\lambda_i \ge 0$).
  - *부정부호* (안장 모양): 부호가 섞인 고윳값 $\lambda_i$.

<!--en:bb2fce15-->
::: {.slide title="그람 행렬, 헤세 행렬, 촐레스키 판정법"}

<!--en:1e9896d3-->
[머신러닝에서의 양의 정부호성]{.kicker}

<!--en:1337be84-->
- **딥러닝에서 양의 정부호(PD) 및 양의 준정부호(PSD) 행렬이 등장하는 곳:**
  - *그람 행렬과 공분산 행렬:* 임의의 $\mathbf{X}$ 에 대해 $\mathbf{x}^\top(\mathbf{X}^\top\mathbf{X})\mathbf{x} = \|\mathbf{X}\mathbf{x}\|^2 \ge 0$ 이므로 $\mathbf{X}^\top\mathbf{X} \succeq 0$ 이며, $\mathbf{X}^\top\mathbf{X} \succ 0 \iff \mathbf{X}$ 가 최대 열 랭크를 가질 때이다.
  - *엄격한 국소 최솟값:* 임계점 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ 에서 양의 정부호 헤세 행렬 $\nabla^2 f(\mathbf{x}^\star) \succ 0$ 은 2차 테일러 항을 $\tfrac{1}{2}\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$ 이상으로 하한 짓는다.
  - *촐레스키 분해 ($\mathbf{A} = \mathbf{L}\mathbf{L}^\top$):* 양의 대각 원소를 갖는 하삼각 촐레스키 인자 $\mathbf{L}$ 의 존재 여부를 검사하는 것이 $\mathbf{A} \succ 0$ 을 가장 빠르게 확인하는 수치 기법이며 상관 가우시안 $\mathbf{L}\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{A})$ 도 생성한다.

<!--en:ba99387b-->
::: {.slide title="이차 신축을 상하한 짓는 레일리 몫"}

<!--en:d2aaf5d0-->
[변분 특성화]{.kicker}

<!--en:89916bcc-->
- **고윳값들의 볼록 가중평균:** 단위 벡터 $\mathbf{x}$($\mathbf{y} = \mathbf{V}^\top\mathbf{x}$)에 대해 $R(\mathbf{x}) = \frac{\mathbf{x}^\top\mathbf{A}\mathbf{x}}{\mathbf{x}^\top\mathbf{x}} = \sum_{i=1}^n \lambda_i y_i^2 \in [\lambda_{\min}, \lambda_{\max}]$ 이다.

<!--en:16caa032-->
- **최대 신축률:** $\mathbf{A}^\top\mathbf{A}$ 에서 $\max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\|^2 = \lambda_{\max}(\mathbf{A}^\top\mathbf{A}) = \|\mathbf{A}\|_2^2$ 이다.

<!--en:5a86c1fe-->
- **경사 하강법 한계:** $\tfrac{1}{2}\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 에서 $|1 - \eta\lambda_i| < 1$ 이 되려면 $0 < \eta < 2/\lambda_{\max}$ 여야 한다.

<!--en:8604b65e-->
::: {.slide title="표본 공분산 잡음: 마르첸코–파스투르 법칙"}

<!--en:05948379-->
[고차원 통계]{.kicker}

<!--en:23b0ae88-->
- **마르첸코–파스투르 벌크:** $\mathbb{R}^d$ 의 순수 잡음 샘플 $n$ 개($c = d/n$)에 대해 $\mathbf{C} = \tfrac{1}{n}\mathbf{X}^\top\mathbf{X}$ 의 고윳값은 $[(1 - \sqrt{c})^2, (1 + \sqrt{c})^2]$($c = 1/4$ 일 때 $[0.25, 2.25]$)에 걸쳐 퍼진다.

<!--en:96172acd-->
- **신호 검출:** $(1 + \sqrt{c})^2$ 위로 빠져나온 고윳값만이 진정한 데이터 구조를 반영한다.

<!--en:ccc614e8-->
::: {.slide title="개념 점검: 고윳값, 거듭제곱, 정부호성"}

<!--en:26a317d8-->
[개념 점검]{.kicker}

<!--en:097cb772-->
1. **대각합과 행렬식으로 구하는 고윳값:** 어떤 $2 \times 2$ 행렬이 $\operatorname{tr}\mathbf{A} = 8$ 과 $\det\mathbf{A} = 15$ 를 가질 때 고윳값들은 무엇인가?

<!--en:2ec0b02b-->
2. **양의 정부호성을 판정하는 두 가지 방법:** $p(\lambda)$ 의 근을 구하지 않고 $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 가 엄격한 양의 정부호임을 보이는 독립적인 증명 두 가지를 제시하라.

<!--en:0e8baef2-->
3. **$d > n$ 일 때의 랭크 부족:** 중심화된 임베딩 $n = 256$ 개짜리 미니배치로 $512 \times 512$ 표본 공분산 행렬 $\mathbf{C}$ 를 계산할 때 $\mathbf{C}$ 는 최소 몇 개의 0 고윳값을 가져야 하는가?

<!--en:349c6fac-->
**정답:**
**1.** $\lambda^2 - 8\lambda + 15 = (\lambda - 3)(\lambda - 5) = 0$ 의 두 근이므로 $\lambda_1 = 5$, $\lambda_2 = 3$ 이다.
**2.** (i) $\operatorname{tr}\mathbf{S} = 4 > 0$ 이고 $\det\mathbf{S} = 3 > 0$ 이므로 두 실수 고윳값이 모두 양수이다; (ii) 완전제곱식으로 묶으면 모든 $\mathbf{x} \neq \mathbf{0}$ 에서 $\mathbf{x}^\top\mathbf{S}\mathbf{x} = x_1^2 + x_2^2 + (x_1 + x_2)^2 > 0$ 이다.
**3.** $256$ 개 행을 중심화하면 랭크가 최대 $n - 1 = 255$ 가 되므로 $\mathbf{C}$ 는 최소 $512 - 255 = 257$ 개의 0 고윳값을 가지며 정칙화 없이는 역행렬을 구할 수 없다.

<!--en:b878817b-->
::: {.slide title="요약: 고윳값 분해"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:4617f689-->
| 개념 | 수학적 형태 | 핵심 성질 / 딥러닝에서의 역할 |

<!--en:b33c887e-->
| **고유쌍과 특성다항식** | $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$, $\det(\mathbf{A} - \lambda\mathbf{I}) = 0$ | $\lambda$ 배 스케일링되는 불변 방향; $\operatorname{tr}\mathbf{A} = \sum_i \lambda_i$, $\det\mathbf{A} = \prod_i \lambda_i$ |

<!--en:bbd9fc94-->
| **대각화와 거듭제곱** | $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$, $\mathbf{A}^k\mathbf{x} = \sum_i c_i \lambda_i^k \mathbf{v}_i$ | 모든 $\lambda$ 에서 $g(\lambda) = a(\lambda)$ 일 때 존재; $k$-스텝 동역학을 스칼라 거듭제곱으로 분리 |

<!--en:69f87fcb-->
| **결함 및 복소 스펙트럼** | $\mathbf{J}_2(\lambda)^k = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}$, $\lambda = r e^{\pm i\theta}$ | 고유벡터 부족은 $k\lambda^{k-1}$ 과도 성장을 유발; 복소 켤레쌍은 2차원 평면을 회전·스케일링 |

<!--en:ce6541e9-->
| **스펙트럼 정리** | $\mathbf{A} = \mathbf{A}^\top \implies \mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ | 모든 실대칭 행렬은 실수 고윳값과 정규직교 고유기저 보유($\mathbf{V}^{-1} = \mathbf{V}^\top$) |

<!--en:4ce070cf-->
| **이차 형식과 레일리 몫** | $\mathbf{x}^\top\mathbf{A}\mathbf{x} = \sum_i \lambda_i y_i^2$, $R(\mathbf{x}) \in [\lambda_{\min}, \lambda_{\max}]$ | $\mathbf{A} \succ 0 \iff$ 모든 $\lambda_i > 0$; 경사 하강법 스텝 크기 상한 $\eta < 2/\lambda_{\max}$ 결정 |

<!--en:f8d35536-->
| **마르첸코–파스투르 벌크** | $\lambda(\tfrac{1}{n}\mathbf{X}^\top\mathbf{X}) \in [(1-\sqrt{c})^2, (1+\sqrt{c})^2]$ | 순수 잡음 표본 고윳값은 $c = d/n$ 에 따라 퍼지며 $(1+\sqrt{c})^2$ 위 스파이크만 진짜 신호 |
