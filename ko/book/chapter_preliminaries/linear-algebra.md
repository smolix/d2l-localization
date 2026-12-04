<!--en:5a7d784a-->
# 선형 대수

<!--en:a2ee5897-->
이미지 미니배치를 $255$ 로 나누는 연산은 각 픽셀을 개별적으로 재조정할 뿐이지만, 예측 모델은 수백~수천 개의 입력 특성을 결합하여 의사결정을 내려야 합니다. *선형 대수*(linear algebra)는 이러한 가중 결합을 다루는 수학적 언어로, 미니배치 전체에 걸친 한 층의 순전파를 간결한 수식 하나로 표현하고 출력 형상과 부동 소수점 연산 비용을 실행 전에 미리 읽어 낼 수 있게 해 줍니다.

<!--en:461edbe0-->
$28 \times 28$ 흑백 의류 이미지(:numref:`chap_classification`)를 $10$ 개 범주로 분류하는 선형 이미지 분류기를 생각해 봅시다. 사진 한 장을 평탄화하면 $28 \times 28 = 784$ 픽셀이 됩니다. 평탄화된 이미지 $256$ 장으로 이루어진 미니배치를 데이터 행렬 $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ 의 행으로 쌓고, $10$ 개 범주 각각의 가중치 $784$ 개를 $\mathbf{W} \in \mathbb{R}^{784 \times 10}$ 의 열로 배열하며, $10$ 개 범주 편향을 $\mathbf{b} \in \mathbb{R}^{10}$ 에 모으면(총 매개변수 $7{,}850$ 개), 미니배치 전체에 걸친 $256 \times 10 = 2{,}560$ 개의 범주 점수는 다음과 같이 주어집니다:

<!--en:81a6ff34-->
여기서 $\mathbf{b}$ 는 브로드캐스팅을 통해 모든 행에 더해집니다(:numref:`fig_la_matmul`).

<!--en:937a7676-->
![이미지 256장과 범주 10개에 대한 선형 분류기의 점수 계산. $\mathbf{X}$ 의 행 $i$ 는 이미지 $i$ 를 담고, $\mathbf{W}$ 의 열 $j$ 는 범주 $j$ 의 가중치를 담으며, 둘이 만나 점수 $o_{ij}$ 를 이룹니다.](../img/linear-algebra-matmul.svg)

<!--en:d4361331-->
이 절에서는 스칼라, 벡터, 행렬, 텐서에서 출발해 축소 연산, 점곱, 행렬 곱을 거쳐 $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ 까지 차근차근 쌓아 올리고, *노름*(norm)과 *고윳값*(eigenvalue)으로 마무리합니다(표기 규칙은 :numref:`chap_notation` 에 정리되어 있습니다).

<!--en:2a9f53fc-->
## 스칼라, 벡터, 행렬, 텐서

<!--en:c7b8c99c-->
앞서 :numref:`sec_ndarray` 에서 $0^\textrm{th}$, $1^\textrm{st}$, $2^\textrm{nd}$, $4^\textrm{th}$ 차 배열을 생성하고 형상을 변환해 보았습니다. 여기서는 각 차수(코드의 `ndim`)를 표준 수학 명칭 및 표기법과 짝지어 살펴봅니다.

<!--en:3899e623-->
### 스칼라

<!--en:3968eed2-->
단일 수를 *스칼라*(scalar)라 부르며 일반 소문자 이탤릭체($x, y, z$)로 표기합니다. $x \in \mathbb{R}$ 로 쓰면 $x$ 가 실수임을 뜻합니다. 코드에서 스칼라는 빈 형상 `()`을 갖는 $0^\textrm{th}$ 차 텐서입니다:

<!--en:c5566523-->
### 벡터

<!--en:051856e6-->
*벡터*(vector)는 고정된 길이를 지닌 스칼라들의 1차원 배열(각 스칼라를 *원소* 또는 *성분*이라 부름)이며 굵은 소문자($\mathbf{x}, \mathbf{y}, \mathbf{w}$)로 표기합니다. $n$ 차원 실수 벡터는 $\mathbf{x} \in \mathbb{R}^n$ 으로 쓰며 기본적으로 *열벡터*(column vector)로 취급합니다:

<!--en:51083aca-->
문장 안에서는 $\mathbf{x} = (x_1, \ldots, x_n)$ 처럼 인라인으로 쓰기도 합니다. 코드에서 벡터는 $1^\textrm{st}$ 차 텐서입니다:

<!--en:ccce12fe-->
수학 표기법은 1부터 시작하는 인덱싱($x_1, \ldots, x_n$)을 쓰는 반면 Python은 0부터 시작하는 인덱싱을 사용하므로 세 번째 성분 $x_3$ 은 `x[2]`로 접근합니다:

<!--en:4a1cb6f9-->
벡터의 *차원*(dimensionality) $n$(성분의 개수)은 Python 내장 함수 `len(x)`로 구하거나 길이 1인 형상 튜플 `x.shape`의 유일한 원소로 확인할 수 있습니다:

<!--en:4d0ee512-->
일상적으로 “차원”이라는 단어가 여러 뜻으로 쓰여 혼동을 일으키는 일을 막기 위해, 이 책에서는 텐서의 축 개수는 *차수*(`ndim`)로, 벡터의 성분 개수는 *차원*(dimensionality)으로 구분하여 부릅니다.

<!--en:ffb9bb37-->
### 행렬

<!--en:12b176ce-->
*행렬*(matrix)은 $2^\textrm{nd}$ 차 텐서이며 굵은 대문자($\mathbf{A}, \mathbf{X}, \mathbf{W}$)로 표기합니다. $\mathbf{A} \in \mathbb{R}^{m \times n}$ 으로 쓰면 행이 $m$ 개, 열이 $n$ 개임을 나타내며($m = n$ 이면 $\mathbf{A}$ 는 *정사각 행렬*(square matrix)입니다), 행 $i$ 와 열 $j$ 에 놓인 원소를 $a_{ij}$ 로 표기합니다:

<!--en:5c7f3f90-->
정형 표 데이터 행렬이나 평탄화된 미니배치 행렬 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 는 행마다 표본 하나를, 열마다 특성 하나를 저장합니다. 아래에서는 $2 \times 3$ 행렬 `A`를 생성합니다:

<!--en:fd02dfe6-->
행렬의 행과 열을 서로 맞바꾸면 $[\mathbf{A}^\top]_{ij} = a_{ji}$ 인 *전치*(transpose) $\mathbf{A}^\top \in \mathbb{R}^{n \times m}$ 이 얻어지며, 코드에서는 `.T`로 접근합니다:

<!--en:ca183af4-->
TensorFlow에서는 `tf.transpose(A)`를 사용합니다.

<!--en:1907be66-->
정사각 행렬이 $\mathbf{S} = \mathbf{S}^\top$(모든 $i, j$ 에 대해 $s_{ij} = s_{ji}$)을 만족하면 *대칭 행렬*(symmetric matrix)입니다:

<!--en:643e0fff-->
### 고차 텐서

<!--en:0a1e06b5-->
축이 세 개 이상인 텐서는 산세리프 대문자($\mathsf{X}, \mathsf{Y}, \mathsf{Z}$)로 표기합니다. 아래에서는 원소가 $[0, 1]$ 구간에 놓이고 형상이 $(256, 1, 28, 28)$ 인 합성 4차원 이미지 미니배치 `images`를 생성한 뒤, 각 이미지를 평탄화하여 2차원 행렬 $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ 를 구성합니다:

<!--en:0311aff7-->
## 원소별 연산과 축소 연산

<!--en:0c83abb3-->
### 원소별 연산과 아다마르 곱

<!--en:cff3b51a-->
형상이 동일한 두 행렬 $\mathbf{A}, \mathbf{B} \in \mathbb{R}^{m \times n}$ 의 원소별 곱은 *아다마르 곱*(Hadamard product) $\mathbf{A} \odot \mathbf{B}$ 라 부르며, 각 원소는 $[\mathbf{A} \odot \mathbf{B}]_{ij} = a_{ij} b_{ij}$ 이고 코드에서는 `*`로 계산합니다:

<!--en:73c269a9-->
### 축을 따른 축소 연산

<!--en:6efc58b8-->
`.sum()`에 `axis=0`을 전달하면 행들을 따라 합산하여 열 합 벡터($\sum_{i=1}^m a_{ij}$)를 생성하고, `axis=1`을 전달하면 열들을 따라 합산하여 행 합 벡터($\sum_{j=1}^n a_{ij}$)를 생성하며, `axis`를 생략하면 모든 원소를 합산합니다(:numref:`fig_la_reduce`):

<!--en:acbfb0a9-->
![$2 \times 3$ 행렬의 축소 연산. 축 0을 따라 합산하면 열마다 합이 하나씩 남고, 축 1을 따라 합산하면 행마다 합이 하나씩 남으며 축소된 축은 형상에서 사라집니다. `keepdims=True`를 지정하면 행 합이 형상 $(2, 1)$ 을 유지하므로 브로드캐스팅이 세 열에 걸쳐 이를 늘여 나눗셈 `A / sum_A`가 모든 행의 합을 1로 맞춥니다.](../img/linear-algebra-reduce-axes.svg)

<!--en:474bb3c2-->
### 브로드캐스팅을 위한 축소 축 유지하기

<!--en:0e6ab631-->
형상이 `(2, 3)`인 `A`의 각 행을 해당 행의 합으로 정규화하려 할 때, `A.sum(axis=1)`(형상 `(2,)`)은 마지막 차원인 $2$ 와 $3$ 이 충돌하므로 `(2, 3)`과 브로드캐스팅할 수 없습니다. 이때 `keepdims=True`를 전달하면 축소된 축이 길이 $1$ 로 유지되어 `sum_A`의 형상이 `(2, 1)`이 됩니다:

<!--en:8140f768-->
PyTorch는 `dim`/`keepdim`과 NumPy 별칭인 `axis`/`keepdims`를 모두 허용합니다.

<!--en:7ffcb41b-->
TensorFlow 텐서에는 `.sum`이나 `.mean` 메서드가 없으므로 대신 `tf.reduce_sum(A, axis=1)`과 `tf.reduce_mean(X, axis=1)`을 사용합니다.

<!--en:5519a55b-->
`sum_A`의 형상이 `(2, 1)`이므로 `A / sum_A`로 나누면 각 행 합이 세 열 전체로 브로드캐스팅되어 결과 $2 \times 3$ 행렬의 모든 행 합이 $1$ 이 됩니다:

<!--en:0e6774b4-->
$256 \times 784$ 미니배치 $\mathbf{X}$ 에서 픽셀별 열 평균(`axis=0`, 형상 `(784,)`)을 빼는 연산은 곧바로 브로드캐스팅되는 반면, 이미지별 행 평균(`axis=1`)을 빼려면 `keepdims=True`(형상 `(256, 1)`)가 필요합니다:

<!--en:f4df3712-->
주의하십시오. 만약 $\mathbf{X}$ 가 우연히 정사각 행렬($784 \times 784$)이라면 `X - X.mean(axis=1)`에서 `keepdims=True`를 생략해도 아무 오류가 발생하지 않으며, 모든 이미지의 열 $j$ 에서 이미지 $j$ 의 평균을 조용히 빼 버립니다(:exref:`ex_linear-algebra-shape-prediction` 참조).

<!--en:a7d9b6e0-->
## 곱셈 연산

<!--en:e3d2789e-->
### 점곱

<!--en:7ffcd610-->
두 벡터 $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$ 가 주어졌을 때 두 벡터의 *점곱*(dot product, 또는 *내적*(inner product)) $\mathbf{x}^\top \mathbf{y}$ ($\langle \mathbf{x}, \mathbf{y} \rangle$ 로도 표기)는 대응하는 원소들의 곱을 모두 더한 값입니다:

<!--en:d52c7195-->
코드에서는 프레임워크의 `dot` 함수로 두 1차원 벡터 `x`와 `y`의 점곱을 직접 계산합니다:

<!--en:c060483d-->
TensorFlow에서는 `tf.tensordot(x, y, axes=1)`로 계산합니다.

<!--en:0c4b0fe5-->
이와 동등하게 `x * y`를 원소별로 곱한 뒤 `sum`으로 합산해도 같은 결과를 얻습니다($\mathbf{y} = \mathbf{1}$ 일 때 $\sum_i x_i = 0 + 1 + 2 = 3$ 반환):

<!--en:ca72f865-->
### 행렬–벡터 곱

<!--en:d2aaa11d-->
행렬 $\mathbf{A} \in \mathbb{R}^{m \times n}$ 을 $m$ 개의 행벡터 $\mathbf{a}_1^\top, \ldots, \mathbf{a}_m^\top \in \mathbb{R}^n$ 으로 분할하면, $\mathbf{x} \in \mathbb{R}^n$ 과의 *행렬–벡터 곱*(matrix–vector product) $\mathbf{A}\mathbf{x}$ 는 각 행과의 점곱들로 이루어진 길이 $m$ 의 벡터입니다(:numref:`fig_la_matvec`):

<!--en:b9b0d86b-->
![행렬–벡터 곱 $\mathbf{A}\mathbf{x}$ 는 $\mathbf{A}$ 의 행마다 점곱을 하나씩 취하므로, $2\times3$ 행렬은 길이 3인 벡터를 길이 2인 벡터로 매핑합니다. 첫 번째 행은 $0 \cdot 0 + 1 \cdot 1 + 2 \cdot 2 = 5$ 를 내놓습니다.](../img/linear-algebra-matvec.svg)

<!--en:6932d4c5-->
Python에서는 중위 연산자 `@`가 행렬–벡터 곱과 행렬–행렬 곱을 모두 계산합니다:

<!--en:eae97a09-->
TensorFlow에서 `@`는 2차원 행렬을 요구하므로 행렬–벡터 곱에는 `tf.linalg.matvec(A, x)`를 사용합니다:

<!--en:4376ef49-->
열 단위로 바라보면 $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j (\mathbf{A}\mathbf{e}_j)$ 는 $\mathbf{A}$ 의 열들의 선형 결합이며, 여기서 $j^\textrm{th}$ 열 $\mathbf{A}\mathbf{e}_j$ 는 $j^\textrm{th}$ 표준 기저 벡터 $\mathbf{e}_j$ 의 상(image)입니다. $\mathbb{R}^2$ 에서 $2 \times 2$ 행렬은 $\mathbf{e}_1, \mathbf{e}_2$ 가 생성하는 단위 정사각형을 두 열이 생성하는 평행사변형으로 매핑합니다(:numref:`fig_la_maps`).

<!--en:329f7bbe-->
![$2 \times 2$ 행렬은 단위 정사각형(점선)을 두 열 $\mathbf{A}\mathbf{e}_1$ 과 $\mathbf{A}\mathbf{e}_2$ 가 생성하는 평행사변형으로 매핑합니다. 왼쪽부터 차례대로 $90^\circ$ 회전, $\mathbf{e}_1$ 방향 2배 및 $\mathbf{e}_2$ 방향 $1/2$ 배 스케일링, 그리고 층밀림(shear) 변환입니다.](../img/mdl-prelim-linear-maps.svg)

<!--en:0ecd0b86-->
### 행렬–행렬 곱

<!--en:9c0abb6f-->
$\mathbf{A} \in \mathbb{R}^{m \times k}$ 와 $\mathbf{B} \in \mathbb{R}^{k \times n}$ 이 주어졌을 때 두 행렬의 곱 $\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times n}$ 의 $(i, j)$ 원소는 $\mathbf{A}$ 의 행 $i$ 와 $\mathbf{B}$ 의 열 $j$ 사이의 점곱과 같습니다:

<!--en:32fdda9b-->
이제 $256 \times 784$ 미니배치 `X`에 대해 10클래스 선형 분류기 $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ 를 평가하고, 축 $1$ 을 따라 `argmax`를 취해 각 이미지에서 가장 점수가 높은 범주를 고를 수 있습니다:

<!--en:38effaa7-->
$m \times k$ 행렬과 $k \times n$ 행렬을 곱하면 길이 $k$ 인 점곱 $mn$ 개를 계산하므로 $\approx 2mkn$ FLOPs가 소요됩니다(`X @ W`의 경우 $2 \times 256 \times 784 \times 10 \approx 4 \times 10^6$ FLOPs이며, 두 $n \times n$ 행렬의 경우 메모리 원소는 $3n^2$ 개뿐인데 연산량은 $2n^3$ FLOPs에 달합니다. :numref:`chap_performance` 참조). 선형 대수 전반에서 두 가지 특수 정사각 행렬이 반복해서 등장합니다. 주대각선이 $1$ 이고 나머지가 $0$ 이어서 모든 벡터를 그대로 유지하는($\mathbf{I}\mathbf{x} = \mathbf{x}$) *단위 행렬*(identity matrix) $\mathbf{I} \in \mathbb{R}^{n \times n}$ 과, 가역 행렬 $\mathbf{A}$ 에 대해 $\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$ 로 정의되는 *역행렬*(inverse) $\mathbf{A}^{-1}$ 입니다(:numref:`subsec_mdl-inverses`).

<!--en:7e144df5-->
이후 장의 모델들은 미니배치 표본마다 하나씩 대응하는 행렬 스택 전체를 한꺼번에 곱합니다. `@` 연산자는 루프 없이 이를 처리합니다. 축이 세 개 이상인 텐서에서는 마지막 두 축을 따라 행렬 곱셈을 수행하고 앞쪽 축들에 대해서는 브로드캐스팅합니다(:numref:`subsec_broadcasting`). `@`만으로 표현하기 까다로운 경우에는 `einsum`을 사용해 :eqref:`eq_matmul` 의 합을 인덱스 단위로 직접 적을 수 있습니다. 문자열 `'bil,lj->bij'`는 각 인수와 결과 텐서의 축에 이름을 붙이며, 결과에 나타나지 않는 인덱스(여기서는 `l`)에 대해 합산이 이루어집니다. `A`의 배수 세 개를 쌓아 만든 텐서에 `B`를 한꺼번에 곱해 보겠습니다:

<!--en:de5eb4a1-->
결과 텐서는 스택 속 행렬마다 하나씩 총 세 개의 $2 \times 4$ 곱 행렬을 담고 있으며, 모든 원소에서 `einsum`과 `@`가 정확히 일치합니다.

<!--en:5c071cc4-->
## 노름

<!--en:9cdebe33-->
*노름*(norm)은 벡터나 행렬의 크기를 측정하며, 머신러닝에서는 예측 오차 $\hat{\mathbf{y}} - \mathbf{y}$ 를 재는 *손실 함수*와 가중치 크기를 제약하는 *정칙화 페널티* 양쪽 모두로 활약합니다.

<!--en:5343bea0-->
### 유클리드 길이와 각도

<!--en:b17eba08-->
벡터 $\mathbf{x} \in \mathbb{R}^n$ 의 *$\ell_2$ 노름*(또는 *유클리드 노름*(Euclidean norm))은 다음과 같습니다:

<!--en:fc956649-->
흔히 아래첨자를 생략해 $\|\mathbf{x}\|$ 로 줄여 씁니다. 사잇각이 $\theta$ 인 두 평면 벡터 $\mathbf{x}, \mathbf{y}$ 에 대해 제2코사인 법칙 $\|\mathbf{x} - \mathbf{y}\|^2 = \|\mathbf{x}\|^2 + \|\mathbf{y}\|^2 - 2\|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$ 와 쌍선형 전개식 $(\mathbf{x} - \mathbf{y})^\top(\mathbf{x} - \mathbf{y}) = \|\mathbf{x}\|^2 - 2\mathbf{x}^\top\mathbf{y} + \|\mathbf{y}\|^2$ 을 같다고 놓으면 다음 식을 얻습니다(:numref:`fig_la_dot`):

<!--en:9894b2b0-->
임의의 차원 $d$ 에서는 :eqref:`eq_dot_cos` 에서 좌변과 우변을 바꾸어 영벡터가 아닌 두 벡터 사이의 *코사인 유사도*(cosine similarity)를 정의합니다:

<!--en:a0f8c0a5-->
이 값은 오직 방향에만 의존하며 $+1$(같은 방향)에서 $0$(직교)을 거쳐 $-1$(정반대 방향)까지의 범위를 가집니다(:numref:`fig_la_cosine`).

<!--en:86550ed3-->
![점곱 $\mathbf{x}^\top\mathbf{y} = \|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$ 는 $\mathbf{x}$ 의 길이에 $\mathbf{x}$ 를 지나는 직선 위로의 $\mathbf{y}$ 의 사영이 갖는 부호 있는 길이 $\|\mathbf{y}\|\cos\theta$ 를 곱한 값입니다.](../img/linear-algebra-dot.svg)

<!--en:c8ee7197-->
![사잇각이 $\theta$ 인 두 단위 벡터. 두 벡터의 점곱은 $\cos\theta$ 와 같으며 $1$(나란함)에서 $0$(수직)을 거쳐 $-1$(정반대)까지 변합니다.](../img/mdl-prelim-cosine.svg)

<!--en:d016a4b3-->
*코시–슈바르츠 부등식*(Cauchy–Schwarz inequality)은 $|\mathbf{x}^\top\mathbf{y}| \leq \|\mathbf{x}\|\|\mathbf{y}\|$ 임을(따라서 $\cos\theta \in [-1, 1]$ 임을) 보장합니다. 단위 벡터 $\mathbf{u} = \mathbf{x}/\|\mathbf{x}\|$ 와 $\mathbf{v} = \mathbf{y}/\|\mathbf{y}\|$ 에 대해 $0 \leq \|\mathbf{u} \mp \mathbf{v}\|^2 = 2 \mp 2\mathbf{u}^\top\mathbf{v}$ 를 전개하면 $|\mathbf{u}^\top\mathbf{v}| \leq 1$ 이 바로 유도됩니다.

<!--en:b97a9d32-->
### $\ell_1$, $\ell_p$, 프로베니우스 노름

<!--en:9ffe2932-->
*$\ell_1$ 노름*(또는 *맨해튼 거리*(Manhattan distance))은 각 성분 절댓값들의 합입니다(:numref:`fig_la_norms`):

<!--en:1f37d52b-->
![$\mathbf{x}$ 의 $\ell_2$ 노름은 $\mathbf{x}$ 까지의 직선 경로 길이이고, $\ell_1$ 노름은 격자를 따라 이동하는 경로의 길이입니다.](../img/linear-algebra-norms.svg)

<!--en:626727cd-->
$\ell_2$ 는 성분을 제곱하는 반면 $\ell_1$ 은 제곱하지 않으므로 $\ell_1$ 손실은 큰 이상치 오차에 더 강건하며, $\ell_1$ 가중치 페널티는 가중치를 정확히 0으로 유도합니다(희소성). 두 노름 모두 *$\ell_p$ 노름* 족 $\|\mathbf{x}\|_p = (\sum_{i=1}^n |x_i|^p)^{1/p}$ ($p \geq 1$)에 속하며, $p \to \infty$ 일 때의 극한은 $\|\mathbf{x}\|_\infty = \max_i |x_i|$ 입니다. 모든 유효한 노름은 (i) 절대 동차성 $\|\alpha\mathbf{x}\| = |\alpha|\|\mathbf{x}\|$, (ii) 삼각 부등식 $\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$, (iii) 양의 정부호성($\mathbf{x} \neq \mathbf{0}$ 이면 $\|\mathbf{x}\| > 0$)을 만족합니다.

<!--en:2913f1cb-->
$m \times n$ 행렬 $\mathbf{A}$ 에 대해 *프로베니우스 노름*(Frobenius norm)은 $mn$ 개 원소 전체의 $\ell_2$ 노름을 계산합니다:

<!--en:3f7ac19a-->
PyTorch는 `torch.linalg.vector_norm`과 `torch.linalg.matrix_norm`을 구분하며, 후자는 3차원 텐서를 2차원 행렬들의 배치로 취급합니다.

<!--en:6149495a-->
## 고유벡터와 고윳값

<!--en:d5e0b636-->
50개 층으로 이루어진 신경망이 입력 벡터 $\mathbf{x}$ 에 행렬을 반복해서 곱하면 어떤 일이 벌어질까요? 영벡터가 아닌 $\mathbf{v} \neq \mathbf{0}$ 에 $\mathbf{A} \in \mathbb{R}^{n \times n}$ 을 곱했을 때 $\mathbf{v}$ 가 회전하지 않고 크기만 조절된다면, 그 벡터를 $\mathbf{A}$ 의 *고유벡터*(eigenvector), 대응하는 배율 스칼라 $\lambda$ 를 *고윳값*(eigenvalue)이라 부릅니다:

<!--en:e072f8c3-->
앞서 만든 대칭 행렬 $\mathbf{S} = \left[\begin{smallmatrix} 2 & 1 \\ 1 & 2 \end{smallmatrix}\right]$ 에서는 $(1, 1)$ 이 $\lambda = 3$ 인 고유벡터이고 $(-1, 1)$ 이 $\lambda = 1$ 인 고유벡터입니다(:numref:`fig_la_eigen`).

<!--en:248b1828-->
![왼쪽: $\mathbf{S}$ 는 단위 원(점선)을 고유벡터를 축으로 삼고 $\lambda = 3$ 및 $\lambda = 1$ 만큼 늘어난 타원으로 매핑하며, $\mathbf{e}_1$ 을 $\mathbf{S}\mathbf{e}_1 = (2, 1)$ 로 회전시킵니다. 오른쪽: $k = 0, \ldots, 4$ 에 대한 $\mathbf{S}^k\mathbf{e}_1$ 의 방향은 가장 큰 고윳값의 고유벡터인 $(1, 1)$ 로 점점 수렴합니다.](../img/mdl-prelim-eigen.svg)

<!--en:d62cfc4f-->
실수 대칭 행렬의 고윳값과 단위 고유벡터는 `linalg.eigh`로 계산합니다:

<!--en:ef21e9f5-->
*스펙트럼 정리*(spectral theorem, :numref:`sec_mdl-eigendecompositions`)에 의해 모든 $n \times n$ 실수 대칭 행렬 $\mathbf{A}$ 는 $n$ 개의 실수 고윳값과 고유벡터들로 이루어진 완전 정규직교 기저 $\mathbf{v}_1, \ldots, \mathbf{v}_n$ 을 가집니다. 임의의 벡터를 $\mathbf{x} = \sum_{i=1}^n c_i \mathbf{v}_i$ ($c_i = \mathbf{v}_i^\top \mathbf{x}$)로 전개하면 다음을 얻습니다:

<!--en:9921cce4-->
$k$ 가 커질수록 $|\lambda_i|$ 가 가장 큰 항이 지배적이 되어 $\mathbf{A}^k\mathbf{x}$ 는 주 고유벡터 방향으로 정렬되고 스텝마다 $\max_i |\lambda_i|$ 배씩 커집니다(*거듭제곱 반복*(power iteration)). 대칭 행렬에서 이 성장률은 행렬이 임의의 벡터를 늘일 수 있는 최대 배율인 *스펙트럼 노름*(spectral norm) $\|\mathbf{A}\|_2 = \max_{\mathbf{x}\neq\mathbf{0}} \|\mathbf{A}\mathbf{x}\|/\|\mathbf{x}\|$ 과도 일치합니다.

<!--en:3abbe95e-->
다시 50층 사고 실험으로 돌아가 봅시다. 고윳값 $\lambda_1 = 1.1$ 과 $\lambda_2 = 0.9$ 가 $1$ 에서 불과 $10\%$ 벗어난 행렬 $\mathbf{M} = \left[\begin{smallmatrix} 1 & 0.1 \\ 0.1 & 1 \end{smallmatrix}\right]$ 의 두 단위 고유벡터에 $\mathbf{M}$ 을 $50$ 번 곱하면 첫 번째 성분은 $1.1^{50} \approx 117.4$ 배로 증폭되고 두 번째 성분은 $0.9^{50} \approx 0.0052$ 배로 줄어듭니다:

<!--en:dd011050-->
하지만 신경망의 가중치 행렬은 대칭 행렬이 아니며 대부분 정사각 행렬조차 아닙니다. 그런 행렬이 벡터를 얼마나 늘이는지도 고윳값으로 알 수 있을까요? 그렇지 않습니다. $\mathbf{A} = \left[\begin{smallmatrix} 0 & 2 \\ 0 & 0 \end{smallmatrix}\right]$ 의 고윳값은 둘 다 $0$ 이고 $\mathbf{A}^2 = \mathbf{0}$ 이지만, $\mathbf{A}$ 는 $\mathbf{e}_2$ 를 $2\mathbf{e}_1$ 로 보내 길이를 두 배로 늘입니다. $\|\mathbf{A}\mathbf{x}\|_2^2 = \mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$ 이므로 길이의 늘어남을 지배하는 것은 대칭 행렬 $\mathbf{A}^\top\mathbf{A}$ 입니다. 그 고윳값들의 제곱근인 $\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$ 가 바로 $\mathbf{A}$ 의 *특잇값*(singular value)이며, 정사각 여부를 불문하고 모든 행렬에 존재합니다. $\mathbf{S}$ 와 $\mathbf{A}$ 에 대해 특잇값을 계산해 보겠습니다:

<!--en:01e9fe22-->
대칭 행렬 $\mathbf{S}$ 의 특잇값은(반올림 오차 범위 내에서) $3$ 과 $1$ 로 고윳값의 크기와 같으며, 대칭 행렬에서는 두 개념이 일치합니다. $\mathbf{A}$ 의 특잇값은 $2$ 와 $0$ 이며, $\mathbf{A}^\top\mathbf{A}$ 의 고윳값들도 같은 두 수를 오름차순으로 반환합니다. 임의의 행렬에서 가장 큰 특잇값이 곧 스펙트럼 노름입니다. 또한 영이 아닌 특잇값의 개수가 행렬의 *랭크*(rank)이며, 곱셈 후에도 살아남는 독립적인 방향의 개수를 뜻합니다($\mathbf{A}$ 의 경우 하나). 이 두 사실은 특잇값 분해(:numref:`sec_mdl-svd-low-rank`)로부터 유도됩니다.

<!--en:4f7d783d-->
각 층의 가중치 행렬이 벡터 길이를 평균적으로 $1$ 근처로 유지하지 못하면 활성화값과 그레이디언트는 깊이에 따라 기하급수적으로 *폭주*하거나 *소실*됩니다(:numref:`sec_numerical_stability`).

<!--en:30ac03ff-->
## 요약

<!--en:2339a129-->
선형 대수는 미니배치 전체 모델을 간결하게 표현합니다. 평탄화된 이미지 $256$ 장을 $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ 로 쌓으면 $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ 하나로 $2{,}560$ 개의 모든 범주 점수가 계산됩니다. 축소 연산은 지정된 축을 따라 값을 집계합니다(`keepdims=True`는 브로드캐스팅을 위해 축을 길이 $1$ 로 유지합니다). 점곱 $\mathbf{x}^\top\mathbf{y} = \sum_i x_i y_i$ 는 행렬–벡터 곱 $\mathbf{A}\mathbf{x}$ 와 행렬–행렬 곱 $\mathbf{A}\mathbf{B}$($\approx 2mkn$ FLOPs 소요)의 기본 연산이 됩니다. 노름($\ell_2$, $\ell_1$, $\ell_p$, 프로베니우스, 스펙트럼)은 벡터와 행렬의 크기를 재고, 정규화된 점곱은 코사인 유사도 $\cos\theta = \mathbf{x}^\top\mathbf{y}/(\|\mathbf{x}\|\|\mathbf{y}\|)$ 를 주며, 고유벡터($\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$)는 반복 행렬 곱셈이 성분을 왜 $\lambda^k$ 배로 스케일링하는지 설명해 줍니다. 비대칭 행렬에서는 특잇값이 늘어나는 정도를 측정하며 가장 큰 특잇값이 스펙트럼 노름이 됩니다.

<!--en:2294243a-->
## 연습 문제

<!--en:e403b4d6-->
1. **전치와 행렬 곱**. 다음 대수적 항등식을 증명하십시오.
    1. $\mathbf{A}\mathbf{B}$ 가 정의될 때마다 행렬 곱의 전치는 인수의 순서를 뒤집는다는 것, 즉 $(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top\mathbf{A}^\top$ 임을 보이십시오(:eqref:`eq_matmul` 의 정의를 사용하여 양변의 $(i, j)$ 원소를 직접 전개하십시오).
    1. *임의의* 직사각 행렬 $\mathbf{X} \in \mathbb{R}^{m \times n}$ 에 대해 곱 $\mathbf{X}\mathbf{X}^\top$ 가 항상 정사각 대칭 행렬임을 보이십시오($\mathbf{X}^\top\mathbf{X}$ 에 대해서도 마찬가지입니다). $256 \times 784$ 이미지 미니배치 $\mathbf{X}$ 에서 $\mathbf{X}\mathbf{X}^\top$ 의 형상은 무엇이며, $(i, j)$ 원소는 무엇을 측정합니까?

<!--en:6a7bcb2e-->
2. [code] **축소 연산과 브로드캐스팅 형상 예측하기**. 코드를 실행하지 않은 상태에서 형상이 $(256, 1, 28, 28)$ 인 `images`와 형상이 $(256, 784)$ 인 `X`에 대해 아래 각 표현식의 형상(또는 오류)을 먼저 예측한 뒤 코드로 답을 검증하십시오.
    1. `len(images)`는 무엇을 반환합니까? `keepdims=False`일 때와 `keepdims=True`일 때 `images.sum(axis=(2, 3))`의 형상은 각각 무엇입니까? 둘 중 브로드캐스팅으로 `images`를 직접 나눌 수 있는 쪽은 어느 것이며, `images / images.sum(axis=(2, 3), keepdims=True)`는 무엇을 계산합니까?
    1. $256 \times 784$ 행렬 `X`에서 `X - X.mean(axis=1)`을 평가하면 어떤 일이 일어나며, `keepdims=True`는 이를 어떻게 해결합니까?
    1. 이제 미니배치에 우연히 이미지 $n = 784$ 장이 담겨 `X`가 정사각 $784 \times 784$ 행렬이 되었다고 가정합시다. `X - X.mean(axis=1)`이 *아무런 오류도 발생시키지 않고* 실행됨을 보이십시오. `X - X.mean(axis=1)`의 $(i, j)$ 원소가 실제로 무엇을 계산하는지 `X`의 원소들로 풀어 쓰고, 정사각 행렬에서 일어나는 조용한 브로드캐스팅 버그가 형상 오류보다 훨씬 더 위험한 이유를 설명하십시오.
   :exlabel:`ex_linear-algebra-shape-prediction`

<!--en:16b2fba5-->
2. [code] **축소 연산과 브로드캐스팅 형상 예측하기**. 코드를 실행하지 않은 상태에서(`float32`로 형변환된) 형상 $(256, 1, 28, 28)$ 인 `images`와 형상 $(256, 784)$ 인 `X`에 대해 아래 각 표현식의 형상(또는 오류)을 먼저 예측한 뒤 코드로 답을 검증하십시오.
    1. `len(images)`는 무엇을 반환합니까? `keepdims=False`일 때와 `keepdims=True`일 때 `tf.reduce_sum(images, axis=(2, 3))`의 형상은 각각 무엇입니까? 둘 중 브로드캐스팅으로 `images`를 직접 나눌 수 있는 쪽은 어느 것이며, `images / tf.reduce_sum(images, axis=(2, 3), keepdims=True)`는 무엇을 계산합니까?
    1. $256 \times 784$ 행렬 `X`에서 `X - tf.reduce_mean(X, axis=1)`을 평가하면 어떤 일이 일어나며, `keepdims=True`는 이를 어떻게 해결합니까?
    1. 이제 미니배치에 우연히 이미지 $n = 784$ 장이 담겨 `X`가 정사각 $784 \times 784$ 행렬이 되었다고 가정합시다. `X - tf.reduce_mean(X, axis=1)`이 *아무런 오류도 발생시키지 않고* 실행됨을 보이십시오. `X - tf.reduce_mean(X, axis=1)`의 $(i, j)$ 원소가 실제로 무엇을 계산하는지 `X`의 원소들로 풀어 쓰고, 정사각 행렬에서 일어나는 조용한 브로드캐스팅 버그가 형상 오류보다 훨씬 더 위험한 이유를 설명하십시오.
   :exlabel:`ex_linear-algebra-shape-prediction`

<!--en:ea2255e8-->
3. **벡터 집합은 서로 얼마나 둔각을 이룰 수 있는가?** 다음 질문들은 $k$ 개 벡터 사이의 모든 쌍별 점곱이 동시에 얼마나 큰 음수가 될 수 있는지 탐구합니다.
    1. 평면 위의 세 벡터 $\mathbf{u}, \mathbf{v}, \mathbf{w} \in \mathbb{R}^2$ 가 $\mathbf{u}^\top\mathbf{v} < 0$, $\mathbf{v}^\top\mathbf{w} < 0$, $\mathbf{u}^\top\mathbf{w} < 0$ 을 동시에 만족할 수 있습니까? 구체적인 수치 예시를 제시하거나 그러한 벡터들이 존재하지 않음을 증명하십시오.
    1. $k \geq 2$ 개의 단위 벡터 $\mathbf{u}_1, \ldots, \mathbf{u}_k \in \mathbb{R}^d$ ($d \geq k - 1$)가 대칭적으로 배치되어 서로 다른 모든 쌍 $i \neq j$ 에 대해 점곱이 $\mathbf{u}_i^\top\mathbf{u}_j = c$ 로 모두 같다고 가정합시다. $0 \leq \|\mathbf{u}_1 + \cdots + \mathbf{u}_k\|_2^2$ 을 전개하여 $c \geq -\frac{1}{k - 1}$ 임을 증명하십시오. 10클래스 분류기에서 $10$ 개의 템플릿이 모두 동일한 각도로 떨어져 있을 때, 이 하한은 단위 길이를 갖는 $10$ 개 클래스 템플릿 사이의 쌍별 코사인 유사도에 대해 무엇을 시사합니까?

    *MIT 18.06의 [Problem Set 1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/22297c2a6dcf06d82e93ee4af115e91a_MIT18_06S10_pset1_s10_soln.pdf), 1.2절 연습 문제 28에서 발췌·수정.*

<!--en:24c49717-->
1. [code] **여러 매개변수 텐서에 걸친 노름**. 이 절에서 소개한 벡터 노름 함수는 고차 텐서에도 적용할 수 있습니다.
    1. 형상이 $(2, 3, 4)$ 인 3차원 텐서에 기본 인자로 벡터 노름을 계산하고, 그 결과가 어떤 수학 공식을 계산하는지 말로 서술한 뒤, 각 원소를 직접 제곱해 모두 더하고 제곱근을 취해 답을 확인하십시오.
    1. 심층 신경망은 학습 가능한 매개변수를 차수와 형상이 다양한 가중치·편향 텐서 리스트에 나누어 저장합니다. 훈련 과정을 모니터링하거나 그레이디언트를 클리핑할 때(:numref:`sec_rnn-scratch`), 흔히 모든 매개변수를 하나의 거대한 벡터로 이어붙였을 때의 단일 전역 $\ell_2$ 노름이 필요합니다. 텐서들을 평탄화하거나 이어붙이지 않고 개별 텐서 노름들만으로 이 전역 $\ell_2$ 노름을 표현한 뒤, 형상이 $(3, 4)$, $(4,)$, $(2, 3, 5)$ 인 세 텐서에서 코드로 공식을 검증하십시오.

<!--en:d06354fd-->
1. **행렬 곱셈의 결합법칙과 계산 비용**. 수학적으로는 행렬 곱셈이 결합법칙 $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$ 를 만족하지만, 연쇄 행렬 곱에 괄호를 치는 순서에 따라 계산 비용이 수 자릿수 이상 달라질 수 있습니다. $\mathbf{A} \in \mathbb{R}^{1000 \times 50000}$, $\mathbf{B} \in \mathbb{R}^{50000 \times 20}$, $\mathbf{C} \in \mathbb{R}^{20 \times 10000}$ 이 주어졌을 때, $(\mathbf{A}\mathbf{B})\mathbf{C}$ 와 $\mathbf{A}(\mathbf{B}\mathbf{C})$ 두 순서 각각에 대해 전체 FLOP 수와 중간 곱 행렬의 원소 개수를 계산하십시오. 두 계산 순서는 산술 연산량과 중간 메모리에서 각각 몇 배 차이가 납니까?

<!--en:561876fb-->
1. [code] **루프 없이 모든 쌍의 유클리드 거리 행렬 구하기**. ● $\mathbb{R}^8$ 의 벡터 $50$ 개씩으로 이루어진 두 모음이 $\mathbf{X} \in \mathbb{R}^{50 \times 8}$ 과 $\mathbf{Y} \in \mathbb{R}^{50 \times 8}$ 의 행으로 쌓여 있을 때, Python 루프 없이 제곱 유클리드 거리 $D_{ij} = \|\mathbf{x}_i - \mathbf{y}_j\|_2^2$ 로 이루어진 $50 \times 50$ 행렬 $\mathbf{D}$ 를 계산하고자 합니다.
    1. 먼저 3차원 브로드캐스팅으로 $\mathbf{D}$ 를 계산하십시오. 즉, $\mathbf{X}$ 를 $(50, 1, 8)$ 로, $\mathbf{Y}$ 를 $(1, 50, 8)$ 로 형상 변환한 뒤 빼고 제곱하여 마지막 축을 따라 합산하십시오. 둘째로 행 노름 축소 연산, 2차원 브로드캐스팅, 단일 행렬 곱셈 $\mathbf{X}\mathbf{Y}^\top$ 만 있으면 되는 이차 전개식 $\|\mathbf{x}_i - \mathbf{y}_j\|_2^2 = \|\mathbf{x}_i\|_2^2 + \|\mathbf{y}_j\|_2^2 - 2\mathbf{x}_i^\top\mathbf{y}_j$ 를 이용해 $\mathbf{D}$ 를 계산하십시오. 두 결과가 부동 소수점 정밀도 범위 내에서 일치함을 확인하십시오.
    1. $\mathbf{X}$ 와 $\mathbf{Y}$ 가 각각 $\mathbb{R}^{128}$ 의 벡터 $10{,}000$ 개를 담고 있을 때, 3차원 브로드캐스팅 방식이 할당해야 하는 중간 부동 소수점 수의 개수를 행렬 곱 방식과 비교하십시오. 대규모 환경에서는 어느 방식을 사용해야 합니까?
    1. $\mathbf{x}_i = \mathbf{y}_j$ 일 때 $\|\mathbf{x}_i\|_2^2 + \|\mathbf{y}_j\|_2^2 - 2\mathbf{x}_i^\top\mathbf{y}_j$ 의 부동 소수점 반올림 오차로 인해 왜 아주 작은 음수(예: $-10^{-7}$)가 간혹 발생할 수 있는지 설명하고, 제곱근을 취하기 전에 출력을 클램핑하는 방법을 보이십시오.

    *Stanford CS231n의 [Assignment 1](https://cs231n.github.io/assignments2026/assignment1/) ($k$-최근접 이웃 거리) 및 fast.ai의 [Deep Learning from the Foundations](https://github.com/fastai/course-v3/blob/master/files/dl-2019/notes/notes-2-8.md), Lesson 8에서 발췌·수정.*

<!--en:ffed3a72-->
1. [code] **거듭제곱 반복과 수렴률**. ● 다음 $3 \times 3$ 대칭 행렬에 대해 무작위 단위 벡터 $\mathbf{v}_0$ 에서 출발하여 $\mathbf{v}_{k+1} = \mathbf{A}\mathbf{v}_k / \|\mathbf{A}\mathbf{v}_k\|_2$ 를 반복 갱신하는 정규화 거듭제곱 반복을 구현하십시오.

   $$\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 0 & 4 \\ 3 & 4 & 5 \end{bmatrix}.$$

    1. 연속된 두 반복 벡터 사이의 코사인 유사도 절댓값 $|\mathbf{v}_k^\top \mathbf{v}_{k-1}|$ 이 처음으로 $0.999$ 를 초과하는 반복 횟수 $k$ 를 기록하십시오. 수렴한 벡터 $\mathbf{v}_k$ 를 `eigh(A)`가 반환한 주 고유벡터와 비교하고, 두 벡터가 전체 부호 $\pm 1$ 만큼 차이 날 수 있는 이유를 설명하십시오.
    1. 각 스텝에서 $\mathbf{v}_k$ 와 실제 주 고유벡터 $\mathbf{u}_{\max}$ 사이 각도의 사인값 $\sin\theta_k = \sqrt{1 - (\mathbf{v}_k^\top \mathbf{u}_{\max})^2}$ 을 측정하고 스텝당 수축 비율 $\sin\theta_{k+1} / \sin\theta_k$ 를 계산하십시오. :eqref:`eq_matrix_power` 의 전개를 사용하여 이 점근적 비율을 $\mathbf{A}$ 의 고윳값들로 표현하고, 거듭제곱 반복이 왜 그토록 적은 스텝 만에 수렴했는지 설명하십시오.
    1. 이제 이동된 행렬 $\mathbf{B} = \mathbf{A} - 9\mathbf{I}$ 에 거듭제곱 반복을 실행하십시오. 이제 거듭제곱 반복은 $\mathbf{A}$ 의 어느 고윳값 및 고유벡터로 수렴하며, 연속된 반복 벡터 $\mathbf{v}_k$ 와 $\mathbf{v}_{k+1}$ 의 부호에는 어떤 현상이 나타나고 그 이유는 무엇입니까?

    *MIT 18.06의 [Problem Set 1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/22297c2a6dcf06d82e93ee4af115e91a_MIT18_06S10_pset1_s10_soln.pdf), 2.1절 연습 문제 29–30에서 발췌·수정.*

<!--en:1743a7e9-->
[토론](https://d2l.discourse.group/t/30)

<!--en:d3a8635e-->
[토론](https://d2l.discourse.group/t/31)

<!--en:a8812ecb-->
[토론](https://d2l.discourse.group/t/196)

<!--en:cf6c98e6-->
[토론](https://d2l.discourse.group/t/17968)

<!--en:375e7c9a-->
선형 대수: 딥러닝의 계산 엔진<br>**텐서와 대칭성 · 축 축소 연산 · 사영과 행렬 곱 · 노름 · 스펙트럼 동역학**

<!--en:e3ca9289-->
::: {.slide title="선형 대수가 딥러닝을 움직이는 이유"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:17e9bb10-->
- **선형 사상과 비선형 사상의 교차**: 모든 밀집층, 합성곱 층, 어텐션 층은 **선형 변환**($\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$)과 **비선형 활성화 함수**를 번갈아 적용한다.

<!--en:4d810f12-->
- **단일 벡터에서 하드웨어 배치로**: 평탄화된 Fashion-MNIST 이미지 $256$ 장을 $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ 에, $10$ 개 클래스 템플릿을 $\mathbf{W} \in \mathbb{R}^{784 \times 10}$ 에 쌓으면 $256$ 번의 평가를 GPU Tensor Core 위 **단 한 번의 행렬 곱**으로 실행한다.

<!--en:3eae8dd3-->
- **예측 가능한 형상과 비용**: 실행 전에 출력 형상 $(256, 10)$ 과 연산량($2 \times 256 \times 784 \times 10 \approx 4.0 \times 10^6\text{ FLOPs}$)을 미리 알 수 있다.

<!--en:5ee600cb-->
::: {.slide title="스칼라, 벡터, 그리고 차원 대 텐서 차수"}

<!--en:b47479c8-->
[기본 구성 요소]{.kicker}

<!--en:3cca4604-->
- **스칼라($x \in \mathbb{R}$)**: 빈 형상 `()`을 갖는 $0^\textrm{th}$ 차 텐서(예: 손실 $\mathcal{L}$ 또는 학습률 $\eta$).

<!--en:a2ecb13e-->
- **벡터($\mathbf{x} \in \mathbb{R}^d$)**: 형상이 `(d,)`인 $1^\textrm{st}$ 차 텐서로, 수학적으로는 열벡터 $\mathbf{x} = [x_1, \ldots, x_d]^\top$ 로 취급한다.

<!--en:e6868c4a-->
- **용어 주의**: 벡터의 **차원**(dimensionality) $d$ 는 축 0을 따른 길이(`len(x)`)인 반면, 텐서의 **차수**(order)는 축의 개수(`ndim`)이다. $784$ 차원 벡터는 $1^\textrm{st}$ 차 텐서이다.

<!--en:b2da0c9f-->
::: {.slide title="행렬, 전치, 대칭성"}

<!--en:a1481f02-->
[2차원 표현]{.kicker}

<!--en:1815c456-->
- **설계 행렬($\mathbf{X} \in \mathbb{R}^{n \times d}$)**: 행 $i$ 마다 표본 하나를, 열 $j$ 마다 특성 하나를 저장한다.

<!--en:889ecfb2-->
- **전치($[\mathbf{A}^\top]_{ij} = a_{ji}$)**: 주대각선을 기준으로 원소를 대칭 이동해 $(m, n) \to (n, m)$ 으로 바꾼다.

<!--en:daf1a779-->
- **대칭 행렬($\mathbf{S} = \mathbf{S}^\top$)**: 공분산 $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 및 헤세 행렬 $\nabla^2 \mathcal{L}$.

<!--en:36dfe6ca-->
::: {.slide title="고차 텐서와 원소별(아다마르) 산술"}

<!--en:8b9aed76-->
[텐서와 아다마르 곱]{.kicker}

<!--en:52cb22fd-->
- **고차 텐서**: 3D 토큰 시퀀스 `(B, T, d)`와 4D 이미지 `(256, 1, 28, 28)`은 `reshape(256, -1)`로 2D 행렬로 펼쳐진다.

<!--en:d579cab2-->
- **아다마르 곱($\mathbf{A} \odot \mathbf{B}$, `A * B`)**: 대응 원소끼리 곱해($[\mathbf{A} \odot \mathbf{B}]_{ij} = a_{ij} b_{ij}$) 게이팅(LSTM, SwiGLU)에 쓰이며 행렬 곱 `A @ B`와 구별된다.

<!--en:57b5e3d0-->
::: {.slide title="축 축소 연산: 차원 접기"}

<!--en:412006fb-->
[축소 연산]{.kicker}

<!--en:5350aca3-->
- 축소 연산(`.sum()`, `.mean()`)은 선택한 축을 따라 원소를 집계하고 **형상에서 해당 축을 제거한다**:
  - **모든 축(`A.sum()`)**: `(2, 3) -> ()` 스칼라로 축소.
  - **행 방향 합산(`axis=0`)**: $c_j = \sum_{i=1}^m a_{ij}$ 가 형상 **`(3,)`**인 열 합을 남긴다.
  - **열 방향 합산(`axis=1`)**: $r_i = \sum_{j=1}^n a_{ij}$ 가 형상 **`(2,)`**인 행 합을 남긴다.

<!--en:4d4b8410-->
::: {.slide title="비축소 합산(keepdims=True)과 브로드캐스팅 정규화"}

<!--en:de5a2274-->
[축소 + 브로드캐스팅]{.kicker}

<!--en:a3d926ef-->
- **`A / A.sum(axis=1)`이 실패하는 이유**: `(2, 3)`을 `(2,)`로 나누면 오른쪽 정렬 시 `(2, 3)` 대 `(1, 2)`가 되어 마지막 차원 $3 \neq 2$ 가 충돌한다.

<!--en:89e78bf5-->
- **`keepdims=True`는 길이 1을 유지한다(`(2, 1)`)**: 이제 `A / sum_A`가 열 방향으로 브로드캐스팅되어 각 행의 합이 $1$ 이 된다(**소프트맥스**, **어텐션**).

<!--en:92140e49-->
- **$\mathbf{X} \in \mathbb{R}^{256 \times 784}$ 중심화**: 픽셀별 평균(`axis=0`, `(784,)`)은 바로 브로드캐스팅되고, 이미지별 평균(`axis=1`, `(256, 1)`)은 `keepdims=True`가 필요하다(**LayerNorm**).

<!--en:4a076fd7-->
::: {.slide title="점곱: 가중합과 기하학적 사영"}

<!--en:fc1c769f-->
[내적]{.kicker}

<!--en:7f04b0d4-->
- $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$ 에 대해 **점곱**(내적)은 대응하는 좌표들의 곱을 모두 더한다:
  $$\mathbf{x}^\top \mathbf{y} = \langle \mathbf{x}, \mathbf{y} \rangle = \sum_{i=1}^{d} x_i y_i = \|\mathbf{x}\|_2 \|\mathbf{y}\|_2 \cos\theta$$

<!--en:57eda7b1-->
- **딥러닝에서의 역할**: 단일 뉴런의 활성화 전 입력 $\mathbf{w}^\top \mathbf{x} + b$ 는 편향이 더해진 점곱이며, $w_i \geq 0$ 이고 $\sum_i w_i = 1$ 이면 $\mathbf{w}^\top \mathbf{x}$ 는 볼록 가중 평균을 계산한다.

<!--en:a866b490-->
::: {.slide title="코사인 유사도와 코시–슈바르츠 부등식"}

<!--en:3dda3eba-->
[고차원 각도]{.kicker}

<!--en:5e1a83b4-->
- 유클리드 길이로 나누면 임의의 차원 $d$ 에서 **코사인 유사도**가 정의된다:
  $$\cos\theta = \frac{\mathbf{x}^\top \mathbf{y}}{\|\mathbf{x}\|_2 \|\mathbf{y}\|_2} \in [-1, 1]$$

<!--en:3a97012c-->
- **스케일 불변성**: 밝기나 임베딩 크기(`2 * x`)를 재조정해도 $\cos\theta$ 는 변하지 않으므로 토큰·이미지·검색 임베딩의 핵심 유사도 점수로 쓰인다.

<!--en:2e7af27c-->
- **코시–슈바르츠($|\mathbf{x}^\top\mathbf{y}| \leq \|\mathbf{x}\|_2\|\mathbf{y}\|_2$)**: 단위 벡터 $\mathbf{u}, \mathbf{v}$ 에 대한 $0 \leq \|\mathbf{u} \mp \mathbf{v}\|_2^2 = 2 \mp 2\mathbf{u}^\top\mathbf{v}$ 에서 바로 유도된다.

<!--en:5361ae52-->
::: {.slide title="행렬–벡터 곱: 특성 공간 위의 선형 사상"}

<!--en:43ed7a0c-->
[행렬–벡터 곱]{.kicker}

<!--en:d0b78abd-->
- 행렬 $\mathbf{A} \in \mathbb{R}^{m \times n}$ 은 선형 사상 $\mathbb{R}^n \to \mathbb{R}^m$ 을 정의하며 두 가지 상보적 관점을 지닌다:
  1. **행 관점($m$ 개 병렬 점곱)**: $[\mathbf{A}\mathbf{x}]_i = \mathbf{a}_i^\top \mathbf{x}$ 는 입력 $\mathbf{x}$ 를 $\mathbf{A}$ 의 $m$ 개 행 템플릿 각각에 사영한다.
  2. **열 관점(기저 결합)**: $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j \mathbf{a}_{:,j}$ 는 $\mathbf{x}$ 의 좌표를 가중치로 삼아 $\mathbf{A}$ 의 열들을 선형 결합한다.

<!--en:c18351a7-->
::: {.slide title="기하학적 관점: 행렬이 공간을 변환하는 방식"}

<!--en:34234143-->
[선형 기하]{.kicker}

<!--en:f40b1d19-->
- $\mathbf{A}\mathbf{e}_j$ 가 $\mathbf{A}$ 의 $j^\textrm{th}$ 열을 추출하므로, 행렬의 열들은 표준 기저 벡터 $\mathbf{e}_1, \mathbf{e}_2$ 가 이동하는 도착점을 보여 준다:
  - **회전, 축 스케일링, 층밀림**은 점선 단위 정사각형을 $\mathbf{A}\mathbf{e}_1$ 과 $\mathbf{A}\mathbf{e}_2$ 가 생성하는 평행사변형으로 변형한다.
  - 신경망의 여러 층을 거치며 각 가중치 행렬 $\mathbf{W}$ 는 뒤엉킨 클래스들이 선형 분리 가능해지도록 특성 공간을 회전·확장·사영한다.

<!--en:5a5f4987-->
::: {.slide title="행렬–행렬 곱셈: 선형 층의 배치 처리"}

<!--en:ec5e4916-->
[행렬–행렬 곱]{.kicker}

<!--en:44e5aac2-->
- $\mathbf{A} \in \mathbb{R}^{m \times k}$ 와 $\mathbf{B} \in \mathbb{R}^{k \times n}$ 에 대해 $\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times n}$(`A @ B`)은 길이 $k$ 인 점곱 $mn$ 개를 계산한다:
  $$c_{ij} = \mathbf{a}_i^\top \mathbf{b}_{:,j} = \sum_{l=1}^{k} a_{il}\, b_{lj}$$

<!--en:14b7fe90-->
- **형상 규칙**: $(m, k) \times (k, n) \to (m, n)$ — 안쪽 차원 $k$ 가 반드시 일치해야 하며 곱셈 후 축약된다.

<!--en:a67cd923-->
- **10클래스 분류기 배치 처리($\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$)**: `(256, 784) @ (784, 10) + (10,) -> (256, 10)`이 $2{,}560$ 개 로짓을 한 번에 평가하고 축 1의 `argmax`가 각 이미지 클래스를 예측한다:

<!--en:0bdf452c-->
::: {.slide title="행렬 곱의 계산 복잡도와 산술 강도"}

<!--en:e7fe691c-->
[시스템과 FLOPs]{.kicker}

<!--en:311c2dee-->
- **FLOP 수**: $(m, k) \times (k, n)$ 곱셈은 길이 $k$ 인 점곱 $mn$ 개를 계산해 **$\approx 2mkn\text{ FLOPs}$** 가 든다.

<!--en:8d62184e-->
- **$O(n^2)$ 바이트 대 $O(n^3)$ FLOPs**: 원소별 연산($0.33\text{ FLOP/el}$)과 단일 벡터 행렬–벡터 곱($2\text{ FLOP/el}$)은 HBM 대역폭 병목에 걸린다.

<!--en:652c5047-->
- **배치 처리가 필수인 이유**: 벡터들을 행렬 $\mathbf{X}\mathbf{W}$ 로 묶으면 산술 강도가 $O(n)$($n=4096$ 에서 $2{,}730\text{ FLOP/el}$)으로 높아져 GPU Tensor Core를 포화시킨다.

<!--en:8631da31-->
::: {.slide title="개념 확인: 축소, 브로드캐스팅, 행렬 곱 형상 예측"}

<!--en:929b7671-->
[이해도 점검]{.kicker}

<!--en:2d84dbac-->
평탄화된 미니배치 `X`의 형상이 `(256, 784)`이고 행 단위로 저장된 가중치 행렬 `W_T`의 형상이 `(10, 784)`일 때:

<!--en:5fc52908-->
1. 왜 `X @ W_T`는 실패하며, `(256, 10)` 로짓 행렬을 계산하는 올바른 표현식은 무엇인가?

<!--en:0788f94f-->
2. `X.sum(axis=0)`과 `X.sum(axis=1, keepdims=True)`의 형상은 무엇인가?

<!--en:304dc4e8-->
3. 미니배치에 우연히 이미지 $n = 784$ 장이 담겨 `X`가 정사각 행렬 `(784, 784)`일 때 `keepdims=True` *없이* `X - X.mean(axis=1)`을 계산하면 어떤 일이 일어나는가?

<!--en:557b98b6-->
**정답**:

<!--en:1039b8e9-->
1. 안쪽 차원 $784 \neq 10$ 이 불일치한다. **`X @ W_T.T`**로 전치하면 `(256, 784) @ (784, 10) -> (256, 10)`으로 정렬된다.

<!--en:e627917e-->
2. `X.sum(axis=0)`의 형상은 **`(784,)`**(픽셀별 합), `X.sum(axis=1, keepdims=True)`의 형상은 **`(256, 1)`**(이미지별 합)이다.

<!--en:4c5a1955-->
3. **조용한 브로드캐스팅 버그**: `X.mean(axis=1)`의 형상 `(784,)`가 `(1, 784)`로 오른쪽 정렬되어 오류 없이 *모든 이미지의 픽셀 $j$ 에서 이미지 $j$ 의 평균*을 빼 버린다.

<!--en:7d06e264-->
::: {.slide title="벡터 및 행렬 노름: 크기 측정하기"}

<!--en:b39d105e-->
[노름]{.kicker}

<!--en:a19b37a7-->
- 모든 노름 $\|\cdot\|$ 은 $\|\alpha\mathbf{x}\| = |\alpha|\|\mathbf{x}\|$, $\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$, 그리고 $\mathbf{x} \neq \mathbf{0}$ 일 때 $\|\mathbf{x}\| > 0$ 을 만족한다:
  - **유클리드($\ell_2$)**: $\|\mathbf{x}\|_2 = \sqrt{\sum_i x_i^2}$ ($(3, -4)$ 이면 $\|\mathbf{x}\|_2 = 5$).
  - **맨해튼($\ell_1$)**: $\|\mathbf{x}\|_1 = \sum_i |x_i|$ ($(3, -4)$ 이면 $\|\mathbf{x}\|_1 = 7$).
  - **$\ell_p$ 및 프로베니우스**: $\|\mathbf{x}\|_p = (\sum_i |x_i|^p)^{1/p}$, $\|\mathbf{A}\|_\textrm{F} = \sqrt{\sum_{i,j} a_{ij}^2}$.

<!--en:e2f67264-->
::: {.slide title="노름 선택이 중요한 이유: 이상치, 가중치 감쇠, 희소성"}

<!--en:e6689021-->
[머신러닝에서의 노름]{.kicker}

<!--en:25657f5a-->
- **이상치($\ell_2^2$ 대 $\ell_1$ 손실)**: $\mathbf{r} = (1, -1, 1, -1, 10)$ 에서 이상치 $10$ 하나가 $\|\mathbf{r}\|_2^2$ 의 **$96\%$** 를 차지하는 반면(기울기 $2r$), $\|\mathbf{r}\|_1$ 에서는 **$71\%$** 만 차지한다(유계 기울기 $\pm 1$).

<!--en:f2189057-->
- **가중치 감쇠($\frac{\lambda}{2}\|\mathbf{W}\|_\textrm{F}^2$)**: 둥근 $\ell_2$ 공은 가중치를 영 방향으로 매끄럽게 수축시킨다.

<!--en:130d50e6-->
- **희소성($\lambda\|\mathbf{w}\|_1$)**: $\ell_1$ 마름모의 뾰족한 축 모서리가 불필요한 가중치를 **정확히 0**으로 만든다.

<!--en:a04776c7-->
::: {.slide title="고윳값 분해: 불변 방향과 스펙트럼 정리"}

<!--en:54cce930-->
[고윳값 분해]{.kicker}

<!--en:1465fe79-->
- 영벡터가 아닌 $\mathbf{v}$ 가 $\mathbf{A}\mathbf{v} = \lambda \mathbf{v} \Longrightarrow \mathbf{A}^k \mathbf{v} = \lambda^k \mathbf{v}$ 를 만족하면 **고유벡터**, $\lambda$ 는 $\mathbf{A} \in \mathbb{R}^{n \times n}$ 의 **고윳값**이다.

<!--en:d2bdf815-->
- **스펙트럼 정리**: 모든 실수 대칭 행렬 $\mathbf{S} = \mathbf{S}^\top$ 는 $n$ 개의 **실수 고윳값**과 **정규직교 고유기저**를 가진다(`linalg.eigh`).

<!--en:8efc277b-->
::: {.slide title="거듭제곱 반복과 스펙트럼 노름"}

<!--en:bfa75699-->
[반복 행렬 곱셈]{.kicker}

<!--en:5ef7357f-->
- 임의의 입력 $\mathbf{x} = \sum_{i=1}^n c_i \mathbf{v}_i$ 를 정규직교 고유기저로 전개하면 반복 곱셈의 전개가 드러난다:
  $$\mathbf{A}^k \mathbf{x} = \sum_{i=1}^n c_i \lambda_i^k \mathbf{v}_i$$

<!--en:4bc6f80d-->
- **거듭제곱 반복**: $k$ 가 커질수록 $|\lambda_i|$ 가 가장 큰 항이 지배적이 되어 $\mathbf{A}^k\mathbf{x}$ 가 주 고유벡터로 정렬되고 스텝마다 노름이 $\max_i |\lambda_i|$ 배씩 늘어난다.

<!--en:345f04ce-->
- 대칭 행렬 $\mathbf{A}$ 에서 $\max_i |\lambda_i|$ 는 **스펙트럼 노름** $\|\mathbf{A}\|_2 = \max_{\mathbf{x}\neq\mathbf{0}} \|\mathbf{A}\mathbf{x}\|_2 / \|\mathbf{x}\|_2$(최대 신장 배율)과 같다.

<!--en:ca91fb4d-->
::: {.slide title="심층 신경망의 스펙트럼 동역학: 신호 폭주와 소실"}

<!--en:e4de5c27-->
[초기화와 정규화가 중요한 이유]{.kicker}

<!--en:e5f6e025-->
- $L = 50$ 개 층을 거치면 고윳값이 $10\%$ 만 벗어나도($\lambda_1 = 1.1$, $\lambda_2 = 0.9$) $1.1^{50} \approx \mathbf{117.4\times}$ 로 폭주하거나 $0.9^{50} \approx \mathbf{0.0052\times}$ 로 소실된다.

<!--en:4e5674a7-->
- 각 층의 신장 배율(특잇값)을 $1$ 근처로 유지하려는 동기가 **Xavier/He 초기화**, **잔차 연결**, **LayerNorm**으로 이어진다.

<!--en:dc9c827f-->
::: {.slide title="요약: 선형 대수 연산, 형상, 역할"}

<!--en:c5a222f8-->
[핵심 정리]{.kicker}

<!--en:78c9afef-->
| 연산 | 수식 | 형상 규칙 | FLOPs | 딥러닝 역할 |

<!--en:34b7c196-->
| **아다마르 곱** | $\mathbf{A} \odot \mathbf{B}$ (`A * B`) | $(m, n) \to (m, n)$ | $mn$ | LSTM·SwiGLU 게이팅, 마스크 |

<!--en:df28d43e-->
| **축 축소 연산** | `sum(axis=1, keepdims=True)` | $(m, n) \to (m, 1)$ | $mn$ | 소프트맥스 정규화, LayerNorm |

<!--en:27eb2724-->
| **점곱 및 코사인** | $\mathbf{x}^\top\mathbf{y} = \|\mathbf{x}\|_2\|\mathbf{y}\|_2\cos\theta$ | $(d,), (d,) \to ()$ | $2d$ | 뉴런 로짓, 쿼리–키 유사도 |

<!--en:b49749e0-->
| **행렬–벡터 곱** | $\mathbf{A}\mathbf{x}$ (`A @ x`) | $(m, n) \times (n,) \to (m,)$ | $2mn$ | 단일 표본 선형 사상 |

<!--en:20ce1c9b-->
| **행렬–행렬 곱** | $\mathbf{C} = \mathbf{X}\mathbf{W}$ (`X @ W`) | $(n, k) \times (k, m) \to (n, m)$ | $2nkm$ | 배치 밀집층 및 어텐션 층 |

<!--en:2b77318a-->
| **노름($\ell_2, \ell_1, \textrm{F}$)** | $\|\mathbf{x}\|_2, \|\mathbf{x}\|_1, \|\mathbf{W}\|_\textrm{F}$ | 임의 텐서 $\to ()$ | $2N$ | MSE/MAE 손실, 가중치 감쇠, 클리핑 |

<!--en:555bc743-->
| **고윳값 분해** | $\mathbf{A}\mathbf{v} = \lambda\mathbf{v} \Rightarrow \mathbf{A}^k\mathbf{v} = \lambda^k\mathbf{v}$ | $(n, n) \to (\lambda_i, \mathbf{v}_i)$ | $O(n^3)$ | 신호 폭주·소실, 곡률 분석 |
