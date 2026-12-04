<!--en:dfe88535-->
# 역전파

<!--en:93f840b7-->
:numref:`sec_mlp-implementation` 에서는 도함수를 손으로 단 한 줄도 작성하지 않고 Fashion-MNIST MLP의 매개변수 $203{,}530$ 개를 모두 훈련했습니다. 자동 미분이 모든 그레이디언트를 대신 계산해 주었기 때문입니다. :numref:`sec_autograd` 에서는 그 일반 원리, 즉 역방향 모드 자동 미분이 순전파를 계산 그래프로 기록한 뒤 스칼라 손실로부터 연쇄 법칙을 거꾸로 따라 내려간다는 점을 살펴보았습니다.

<!--en:3c8bfbcf-->
이 절에서는 다층 퍼셉트론에 대해 그 블랙박스를 열어 봅니다. MLP 전체를 미분하는 데는 행렬 곱셈, 브로드캐스팅 편향 덧셈, 원소별 활성화 함수라는 **세 가지 국소 행렬 미적분 규칙**만 있으면 충분합니다. 이 규칙들을 차근차근 따라가면 세 가지 핵심 엔지니어링 질문에 답할 수 있습니다:

<!--en:6130e6f7-->
1. 어떻게 단 한 번의 역전파만으로 순전파 1회 산술 비용의 약 $2\times$ 이내에 수십만 개의 편미분을 모두 계산할 수 있을까요?

<!--en:68bc102c-->
2. 왜 훈련은 추론보다 훨씬 많은 GPU 메모리를 소비하며, 왜 그 메모리 사용량이 미니배치 크기 $n$ 과 깊이 $K$ 에 선형으로 비례할까요?

<!--en:6ee47c78-->
3. 죽은 ReLU 유닛, 그레이디언트 소실, 그레이디언트 폭주 현상은 역방향 점화식에서 기계적으로 어떻게 발생할까요?

<!--en:7c4f2d09-->
## 계산 그래프

<!--en:f5edf441-->
### 작은 계산 그래프

<!--en:113b7acd-->
역방향 모드 미분을 가장 단순한 형태로 복습하기 위해 $a = 2, b = 1, c = -3$ 에서의 세 스칼라 식 $e = (a + b)\,c$ 를 생각해 봅시다 (:numref:`fig_mdl-mlp-backprop-small`). *순전파*(왼쪽에서 오른쪽)는 $u = a + b = 3$ 과 $e = u\,c = -9$ 를 차례로 계산합니다. *역전파*(오른쪽에서 왼쪽)는 $\partial e / \partial e = 1$ 을 초깃값으로 두고 노드마다 국소 도함수를 하나씩 적용합니다:

<!--en:02aae982-->
- 곱셈 노드 $e = u\,c$: $\partial e / \partial u = c = -3$ 이고 $\partial e / \partial c = u = 3$ 입니다.

<!--en:34bcecc4-->
- 덧셈 노드 $u = a + b$: $\partial u / \partial a = \partial u / \partial b = 1$ 이므로 $\partial e / \partial a = \partial e / \partial b = -3$ 이 됩니다.

<!--en:d9319349-->
![$a = 2, b = 1, c = -3$ 에서 $e = (a + b)\,c$ 의 계산 그래프. 순전파 값(검은색)과 역방향 모드 도함수 $\partial e / \partial (\cdot)$ (빨간색)을 함께 나타냅니다.](../img/mdl-mlp-backprop-small.svg)

<!--en:dc037565-->
여기서 이미 두 가지 보편적인 규칙이 드러납니다. (i) 덧셈 노드는 들어온 그레이디언트를 각 피가수(summand)에 그대로 복사해 전달하는 반면, 곱셈 노드는 들어온 그레이디언트에 *상대편* 인수를 곱합니다(따라서 순전파에서 $u$ 와 $c$ 를 캐싱해 두어야 합니다). (ii) 역전파는 그래프를 *역위상 순서*(reverse topological order)로 순회합니다.

<!--en:2abc79ed-->
### MLP의 계산 그래프

<!--en:f1ab404a-->
이제 미니배치 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 위에서 매개변수 $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$, $\mathbf{b}^{(1)} \in \mathbb{R}^h$, $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$, $\mathbf{b}^{(2)} \in \mathbb{R}^q$ 와 $\ell_2$ 가중치 감쇠 페널티 $s = \frac{\lambda}{2}(\|\mathbf{W}^{(1)}\|_{\textrm{F}}^2 + \|\mathbf{W}^{(2)}\|_{\textrm{F}}^2)$ 를 갖는 은닉층 1개짜리 MLP (:numref:`fig_forward`)를 살펴봅시다:

<!--en:0d0c3a5d-->
여기서 $L$ 은 미니배치에 대한 평균 교차 엔트로피 손실이고, $\|\mathbf{W}\|_{\textrm{F}}^2 = \sum_{r,j} w_{rj}^2$ 은 프로베니우스 노름의 제곱입니다.

<!--en:d0836c3f-->
![가중치 감쇠를 포함한 은닉층 1개짜리 MLP($d = 784, h = 256, q = 10$) 순전파의 계산 그래프. 매개변수 노드는 음영으로 표시되어 있으며, 각 가중치 행렬은 아핀 층과 정칙화 페널티 $s$ 양쪽 모두로 전달됩니다.](../img/mdl-mlp-forward-graph.svg)

<!--en:17b008a9-->
## MLP를 통과하는 역전파

<!--en:798c3056-->
### 행렬을 위한 국소 규칙

<!--en:0f7bdb09-->
임의의 행렬 $\mathbf{A}$ 에 대해 $\partial J / \partial \mathbf{A}$ 를 $\mathbf{A}$ 와 *정확히 같은 형상*을 갖는 편미분 행렬 $(\partial J / \partial a_{ij})$ 로 표기합시다. 그러면 세 가지 국소 벡터–야코비 곱 규칙(:numref:`subsec_mdl-layer-vjp`)만으로 MLP의 모든 층을 처리할 수 있습니다:

<!--en:7fd937bb-->
1. **행렬 곱셈($\mathbf{X} \in \mathbb{R}^{n \times d}, \mathbf{W} \in \mathbb{R}^{d \times h}$ 에 대해 $\mathbf{A} = \mathbf{X}\mathbf{W}$)**: 상위 그레이디언트 $\mathbf{G} = \partial J / \partial \mathbf{A} \in \mathbb{R}^{n \times h}$ 가 주어졌을 때, $a_{ij} = \sum_r x_{ir} w_{rj}$ 이므로 연쇄 법칙에 의해 $\partial J / \partial w_{rj} = \sum_i x_{ir} g_{ij}$ 와 $\partial J / \partial x_{ir} = \sum_j g_{ij} w_{rj}$ 를 얻으며, 이를 행렬 형태로 쓰면 다음과 같습니다:
   $$
   \frac{\partial J}{\partial \mathbf{W}} = \mathbf{X}^\top \mathbf{G}, \qquad
   \frac{\partial J}{\partial \mathbf{X}} = \mathbf{G}\,\mathbf{W}^\top.
   $$
   :eqlabel:`eq_backprop-matmul`
   형상이 정확히 맞아떨어지는 점에 주목하십시오. $\mathbf{X}^\top\mathbf{G}$ 는 $(d \times n)(n \times h) = d \times h$ (즉 $\mathbf{W}$ 와 일치)이고, $\mathbf{G}\mathbf{W}^\top$ 는 $(n \times h)(h \times d) = n \times d$ (즉 $\mathbf{X}$ 와 일치)입니다. 스칼라 곱셈과 마찬가지로 $\partial J / \partial \mathbf{W}$ 를 계산하려면 캐싱된 입력 $\mathbf{X}$ 가 필요하며, $\partial J / \partial \mathbf{X}$ 를 계산하면 오차 신호가 $\mathbf{W}^\top$ 를 통해 역방향으로 전파됩니다.

<!--en:786b77d2-->
2. **브로드캐스팅 편향 덧셈($\mathbf{b} \in \mathbb{R}^h$ 에 대해 $\mathbf{Z} = \mathbf{A} + \mathbf{b}$)**: $b_j$ 가 $j$ 번째 열의 모든 행 $i$ 에 더해지므로 $\partial J / \partial \mathbf{A} = \mathbf{G}$ 는 변함없이 그대로 통과하고, $\partial J / \partial \mathbf{b} = \mathbf{G}^\top\mathbf{1}_n$ 은 $n$ 개의 표본(행)에 걸쳐 $\mathbf{G}$ 를 합산합니다.

<!--en:32d98056-->
3. **원소별 활성화 함수($\mathbf{H} = \phi(\mathbf{Z})$)**: $h_{ij} = \phi(z_{ij})$ 는 오직 $(i, j)$ 원소에만 의존하므로 상위 그레이디언트에 국소 활성화 기울기가 원소별로(아다마르 곱 $\odot$) 곱해져 개폐됩니다:
   $$\frac{\partial J}{\partial \mathbf{Z}} = \frac{\partial J}{\partial \mathbf{H}} \odot \phi'(\mathbf{Z}).$$

<!--en:e2e02f72-->
### 역전파 과정

<!--en:a55b8c8b-->
$\partial J / \partial \mathbf{O} = \frac{1}{n}(\hat{\mathbf{Y}} - \mathbf{Y})$ (:numref:`subsec_softmax_and_derivatives` 참조, 여기서 $\hat{\mathbf{Y}} = \mathrm{softmax}(\mathbf{O})$ 이고 $\mathbf{Y} \in \{0, 1\}^{n \times q}$ 는 원-핫 레이블 행렬)와 $\partial s / \partial \mathbf{W}^{(k)} = \lambda \mathbf{W}^{(k)}$ 에서 출발하여 출력부터 입력까지 역위상 순서로 세 가지 규칙을 차례로 적용하면 MLP의 전체 역전파 식을 얻습니다:

<!--en:aa31ea54-->
일반적인 $K$ 층 MLP($\mathbf{Z}^{(k)} = \mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)}, \mathbf{H}^{(k)} = \phi(\mathbf{Z}^{(k)})$)에서는 각 은닉층 $k = K-1, \ldots, 1$ 이 정확히 동일한 2단계 모듈을 반복 실행합니다:

<!--en:7bf4dd3f-->
### 손계산 예제

<!--en:b248a355-->
아주 작은 신경망($n = 1, d = h = 2, q = 1$, ReLU 활성화 함수, 영편향, $\lambda = 0$, 제곱 손실 $L = \frac{1}{2}(o - y)^2$)에서 :eqref:`eq_backprop-mlp` 의 계산을 손으로 직접 따라가 봅시다:

<!--en:46a61340-->
순전파(:numref:`fig_mdl-mlp-backprop-graph`)에서는 $\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} = \begin{bmatrix} -1 & 2 \end{bmatrix}$, $\mathbf{H} = \mathrm{ReLU}(\mathbf{Z}) = \begin{bmatrix} 0 & 2 \end{bmatrix}$ (유닛 1은 비활성), $o = \mathbf{H}\mathbf{W}^{(2)} = -2$, $L = \frac{1}{2}(-2)^2 = 2$ 가 됩니다. 역전파에서는 $\partial L / \partial o = o - y = -2$ 이고,

<!--en:e83fafed-->
$\partial L / \partial \mathbf{W}^{(1)}$ 의 첫 번째 열 전체가 0인 점에 주목하십시오. $z_1 = -1 < 0$ 이기 때문에 $\phi'(z_1) = 0$ 이 상위 그레이디언트 $\partial L / \partial h_1 = -4$ 를 차단하여 유닛 1로 들어가는 어떤 가중치에도 전달되지 못하게 막습니다.

<!--en:2fd42c2f-->
![:eqref:`eq_backprop-example` 의 손계산 예제에 대한 순전파 값(검은색)과 역전파 그레이디언트(빨간색). $z_1 = -1 < 0$ 이므로 ReLU 게이트가 $\partial L / \partial z_1$ 과 $\partial L / \partial \mathbf{W}^{(1)}$ 의 첫 번째 열을 모두 0으로 만듭니다.](../img/mdl-mlp-backprop-graph.svg)

<!--en:4f5d3d74-->
### 미니배치에서 역전파 검증하기

<!--en:70adbda6-->
:eqref:`eq_backprop-mlp` 의 수식을 `mlp_backward` 로 구현하고, 무작위 $256 \times 784$ 미니배치($h = 256, q = 10, \lambda = 10^{-3}$)에서 64비트 부동소수점 연산으로 각 프레임워크의 자동 미분 결과와 비교해 검증해 보겠습니다:

<!--en:118d7b60-->
:numref:`sec_mlp-implementation` 에서 사용한 것과 동일한 차원 및 초기화에 $\lambda = 10^{-3}$ 을 더한 무작위 256개 표본 미니배치를 생성하고, `mlp_backward` 를 각 프레임워크의 내장 자동 미분과 비교해 봅시다. 그레이디언트 검증의 모범 사례에 따라 반올림 오차 하한이 약 $10^{-16}$ 수준이어서 아주 작은 대수적 버그까지 깔끔하게 잡아내는 64비트 부동소수점으로 실행하고, 매개변수 텐서별 최대 상대 오차를 출력합니다.

<!--en:b1140cd7-->
모든 매개변수 그레이디언트가 배정밀도 기계 엡실론 $2.2 \times 10^{-16}$ 의 몇 배 수준인 상대 오차 $10^{-15}$ 이내로 자동 미분과 정확히 일치합니다.

<!--en:08580c55-->
## 메모리와 연산량

<!--en:7fa4ab64-->
### 저장된 활성화값 대 매개변수 메모리

<!--en:9269bfbf-->
:eqref:`eq_backprop-mlp` 의 수식을 보면 역전파 단계에서 $\partial J / \partial \mathbf{W}^{(2)}$ 와 $\partial J / \partial \mathbf{W}^{(1)}$ 을 계산하기 위해 순전파가 $\mathbf{X}$, $\mathbf{H}$ (ReLU의 경우 마스크 $\mathbf{Z} > 0$ 의 정보도 함께 담고 있음), $\hat{\mathbf{Y}}$ 를 메모리에 유지해야 합니다. 미니배치 크기 $n = 256$ 인 Fashion-MNIST MLP($d = 784, h = 256, q = 10$)에서 이렇게 캐싱된 텐서들의 크기는

<!--en:266b7ecd-->
로서 이미 $203{,}530$ 개의 매개변수($\approx 0.8\textrm{ MB}$)를 넘어섭니다. $K$ 층 신경망에서 활성화값 메모리는 배치 크기 $n$ 과 깊이 $K$ *모두*에 선형으로 비례해 증가하는 반면, 추론 시에는 다음 층을 계산한 직후 이전 층의 활성화값을 즉시 버릴 수 있습니다.

<!--en:bb419b69-->
### 산술 비용

<!--en:45c6d9f1-->
순전파에서 각 표본은 $d h + h q = 784 \times 256 + 256 \times 10 = 203{,}264$ 회의 곱셈-덧셈을 수행합니다. 역전파에서는 내부 행렬 곱 $\mathbf{H}^{(k-1)}\mathbf{W}^{(k)}$ 마다 같은 크기의 역전파 행렬 곱 *두 개*(가중치를 위한 $\mathbf{H}^{(k-1)\top}\mathbf{G}$ 와 아래 층 활성화값을 위한 $\mathbf{G}\mathbf{W}^{(k)\top}$)가 생성되는 반면, 첫 번째 층은 $\partial J / \partial \mathbf{X}$ 가 필요 없으므로 $\mathbf{X}^\top\mathbf{G}_Z$ 하나만 계산하면 됩니다. 따라서 이 2층 MLP의 역전파는 표본당 $d h + 2 h q = 205{,}824$ 회의 곱셈-덧셈이 걸려 순전파와 거의 같습니다. 연산의 대부분이 첫 번째 층에 몰려 있고 그 층은 역전파 행렬 곱이 하나뿐이기 때문입니다. 깊은 신경망에서는 거의 모든 층이 내부 층이므로 역전파 비용이 순전파의 $\sim 2\times$, 전체 훈련 스텝 하나가 순전파 추론의 약 $3\times$ 가 됩니다. 어느 경우든 순전파 한두 번의 추가 비용만으로 $203{,}530$ 개의 도함수를 모두 얻는 반면, 단측 유한 차분은 스칼라 매개변수 *단 하나*를 미분하는 데 순전파 한 번을 통째로 소비합니다.

<!--en:30ac03ff-->
## 요약

<!--en:c3f7335d-->
다층 퍼셉트론의 역전파는 역위상 순서로 적용되는 세 가지 국소 행렬 규칙으로 귀결됩니다. 즉 행렬 곱 $\mathbf{A} = \mathbf{X}\mathbf{W}$ 에 대한 $\partial J / \partial \mathbf{W} = \mathbf{X}^\top\mathbf{G}$ 및 $\partial J / \partial \mathbf{X} = \mathbf{G}\mathbf{W}^\top$, 브로드캐스팅 편향에 대한 행 합산 $\mathbf{G}^\top\mathbf{1}$, 활성화 함수에 대한 원소별 게이팅 $\mathbf{G} \odot \phi'(\mathbf{Z})$ 이며, 매개변수가 데이터 손실과 가중치 감쇠 양쪽에 모두 쓰일 때는 돌아오는 그레이디언트를 합산합니다. $\mathbf{X}^\top\mathbf{G}$ 가 각 층의 순전파 입력에 의존하기 때문에 훈련 중에는 순전파 전반의 중간 활성화값을 캐싱해야 하며, 이에 따라 배치 크기와 깊이에 선형으로 비례하는 $O(nKh)$ 메모리가 필요합니다. 그 대가로 단 한 번의 역방향 스윕만으로 순전파 1회 FLOPs의 최대 약 두 배 이내에 모든 매개변수 그레이디언트를 계산할 수 있습니다.

<!--en:2294243a-->
## 연습 문제

<!--en:449eeca1-->
1. **층의 야코비 행렬**. $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ 에 대한 스칼라 $J$ 의 그레이디언트는 $\mathbf{W}^{(2)}$ 와 같은 형상을 갖습니다. 반면 행렬 $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} \in \mathbb{R}^{n \times q}$ 를 $\mathbf{W}^{(2)}$ 에 대해 미분한 도함수는 네 인덱스의 모든 조합마다 원소 $\partial o_{ij} / \partial w_{rt}$ 를 하나씩 갖는 훨씬 큰 객체입니다.
    1. $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ 의 전체 원소 수는 몇 개이며, 그중 0이 아닐 수 있는 원소는 최대 몇 개입니까?
    1. 연쇄 법칙 $\partial J / \partial w_{rt} = \sum_{i, j} (\partial J / \partial o_{ij})(\partial o_{ij} / \partial w_{rt})$ 를 직접 계산하여 $\mathbf{H}^\top \partial J / \partial \mathbf{O}$ 가 유도됨을 보이십시오.
    1. $n = 256$ 인 :numref:`sec_mlp-implementation` 의 MLP에서 $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ 를 32비트 부동소수점으로 저장하면 메모리를 얼마나 차지합니까? 역전파가 이 텐서를 명시적으로 만들지 않는 이유를 설명하십시오.

<!--en:808a22a0-->
1. **더 깊은 신경망의 메모리**. 입력 $d$ 개, 출력 $q$ 개, 그리고 너비 $h$ 인 $K - 1$ 개의 ReLU 은닉층을 포함해 총 $K$ 개의 층으로 이루어진 MLP를 표본 $n$ 개짜리 미니배치로 훈련한다고 합시다.
    1. 본문의 $K$ 층 역전파 단계를 바탕으로 역전파가 읽어야 하는 값들을 나열하고 그 총개수를 세십시오. 또한 전체 매개변수 수를 구하십시오.
    1. 예측(추론) 시에는 다음 층이 값을 사용하자마자 이전 값을 버릴 수 있습니다. 예측 도중 어느 한순간에 메모리에 동시에 보관해야 하는 값의 최대 개수를 구하십시오.
    1. $d = 784$, $h = 256$, $q = 10$ 일 때 저장된 활성화값 개수가 매개변수 수를 넘어서는 최소 미니배치 크기를 $K = 2$ 인 경우와 $K = 11$ 인 경우에 대해 각각 구하십시오.

<!--en:1db58f6f-->
1. [code] **그레이디언트 검증**. 자동 미분이 보편화되기 전에는 직접 작성한 역전파 코드를 유한 차분과 대조하여 검증하곤 했습니다.
    1. $\mathbf{W}^{(1)}$ 의 원소 $w$ 하나를 골라 `mlp_backward` 로 구한 그레이디언트와 중심 차분 $\bigl(J(w + \epsilon) - J(w - \epsilon)\bigr) / (2\epsilon)$ 을 $\epsilon = 10^{-1}, 10^{-2}, \ldots, 10^{-7}$ 에 대해 32비트 부동소수점과 64비트 부동소수점에서 각각 비교하십시오. 로그 축 위에 $\epsilon$ 에 따른 상대 오차를 그리십시오.
    1. 곡선의 형상을 설명하십시오. $\epsilon$ 이 작아질 때 감소하는 오차와 증가하는 오차는 각각 무엇이며, 각 정밀도에서 두 오차가 균형을 이루는 지점은 어디입니까?
    1. 그레이디언트 구현이 정확하더라도 어떤 사전 활성화값이 0에서 $\epsilon$ 이내에 놓여 있으면 검증이 실패할 수 있습니다. 그 이유와 이를 피하는 방법을 설명하십시오.

<!--en:5fc8b664-->
1. **전방 모드 미분**. 역전파는 출력에서 $\partial J / \partial J = 1$ 을 초깃값으로 두고 그래프를 거꾸로 순회합니다. 반면 전방 모드 미분은 선택한 스칼라 매개변수 $w$ 하나에서 $\partial w / \partial w = 1$ 을 초깃값으로 두고 앞으로 순회하며, 각 노드가 입력 도함수들로부터 자기 값의 $w$ 에 대한 도함수를 계산합니다.
    1. :eqref:`eq_backprop-example` 의 신경망에 대해 $\mathbf{W}^{(1)}$ 의 원소마다 스윕을 한 번씩 실행하는 전방 모드로 $\partial L / \partial \mathbf{W}^{(1)}$ 을 다시 계산하십시오.
    1. 이 신경망의 가중치 그레이디언트 여섯 개를 모두 구하려면 각 모드는 몇 번의 스윕이 필요합니까? 역방향 모드는 단 한 번만 계산하지만 전방 모드는 매 스윕마다 반복해서 다시 계산하는 곱셈은 무엇입니까?

    *Simon Prince의 [Understanding Deep Learning](https://udlbook.github.io/udlbook/), Problems 7.12, 7.13에서 발췌·수정.*

<!--en:346234ed-->
1. [extended] **자동 미분 엔진 구현하기**. ● 초소형 자동 미분 엔진을 직접 구축하고 이를 사용해 :eqref:`eq_backprop-example` 의 신경망 그레이디언트를 다시 계산하십시오.
    1. 각 계산 결과에 대해 그 입력들과 생성 연산(즉 계산 그래프)을 기록하며 `+`, `*`, `relu` 를 지원하는 스칼라 `Value` 클래스를 작성하십시오. (*힌트:* `__add__` 와 `__mul__` 이 각각 부모 노드에 대한 참조와 그레이디언트를 한 단계 전파하는 작은 함수를 담은 새 `Value` 를 반환하도록 구현하십시오.)
    1. `backward()` 를 구현하십시오. 그래프를 위상 정렬하고 출력의 그레이디언트를 $1$ 로 초기화한 뒤 역순으로 노드를 방문하면서 각 노드가 부모에게 그레이디언트를 전달하도록 하십시오. 하나의 값이 두 번 이상 사용될 때 그레이디언트가 덮어써지지 않고 *누적*(`=` 대신 `+=`)되도록 주의하십시오.
    1. 구현한 엔진으로 :numref:`fig_mdl-mlp-backprop-small` 의 그래프와 :eqref:`eq_backprop-example` 에 주어진 손계산 예제의 그레이디언트를 다시 계산하고(행렬 곱을 스칼라 연산으로 풀어 쓰십시오), 이 절에서 유도한 그레이디언트와 비교하십시오.
    1. 스칼라 입력 $x$ 가 $i = 1, 2, 3$ 에 대해 $v_i = f_i(x)$ 를 만들고, 중간값 $m = v_1 + v_2 + v_3$ 를 거쳐 $j = 1, 2, 3$ 에 대해 $p_j = g_j(m)$ 을 만든 뒤 최종 손실 $L = p_1 + p_2 + p_3$ 가 되는 사슬을 생각해 봅시다. $\alpha_i = f_i'(x)$, $\beta_j = g_j'(m)$ 이라 합시다. 경로 합으로 전개한 연쇄 법칙은 $x$ 에서 $L$ 로 가는 $3 \times 3 = 9$ 개의 경로를 모두 나열하여 각 경로의 곱 $\alpha_i \beta_j$ 를 더합니다. 반면 구현한 엔진은 $m$ 에서 그레이디언트를 한 번만 누적함으로써 $(\alpha_1 + \alpha_2 + \alpha_3)(\beta_1 + \beta_2 + \beta_3)$ 를 계산함을 보이고, 이러한 중간 결과 공유 덕분에 심층 신경망에서 역전파 비용이 감당 가능한 수준으로 유지되는 이유를 설명하십시오.

    *Andrej Karpathy의 [micrograd](https://github.com/karpathy/micrograd), `micrograd/engine.py`에서 발췌·수정.*
   :exlabel:`ex_backprop-autograd-engine`

<!--en:d24f2249-->
[토론](https://d2l.discourse.group/t/102)

<!--en:cefa09b6-->
MLP의 역전파와 계산 그래프<br>**역방향 모드 DAG · 국소 행렬 규칙 · 5줄 MLP 역전파 · 활성화 메모리와 FLOP 비용**

<!--en:ffe91e05-->
::: {.slide title="단 한 번의 역전파로 203,530개 그레이디언트를 구하는 원리"}

<!--en:00b9344a-->
[블랙박스 열기]{.kicker}

<!--en:150ba285-->
- **유한 차분 대 역방향 모드**: 각 스칼라 가중치 $w \pm \epsilon$ 을 흔들면 스텝당 $203{,}530$ 회의 순전파가 필요하지만, 역방향 모드 미분은 **순전파 1회 FLOPs의 최대 $\sim 2\times$ 이내**에 *모든* 매개변수 그레이디언트를 계산한다.

<!--en:7dad2e69-->
- **중간 층 오차 공유**: 역전파는 각 층의 상위 민감도 $\partial J / \partial \mathbf{Z}^{(k)}$ 를 위에서 아래로 *단 한 번* 계산한 뒤 단일 행렬 곱으로 $\partial J / \partial \mathbf{W}^{(k)}$ 를 읽어 낸다.

<!--en:dae56e1b-->
- **훈련의 메모리 대가**: $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$ 를 계산하려면 모든 은닉층의 순전파 활성화값을 $O(nKh)$ GPU RAM에 캐싱해야 한다.

<!--en:80281870-->
::: {.slide title="노드 3개짜리 계산 그래프: 순전파와 역전파"}

<!--en:c166b87e-->
[계산 그래프 · 스칼라 해부]{.kicker}

<!--en:f8e88bd0-->
역방향 모드 미분의 핵심만 보기 위해 $a = 2, b = 1, c = -3$ 에서 $e = (a + b)\,c$ 를 추적해 보자:

<!--en:1c1dfb36-->
- **순전파(왼쪽에서 오른쪽)**: 중간값을 평가하고 캐싱한다: $u = a + b = 3$, 이어서 $e = u\,c = -9$.

<!--en:7d09f9a6-->
- **역전파(오른쪽에서 왼쪽)**: $\partial e / \partial e = 1$ 에서 시작해 역위상 순서로 노드마다 국소 도함수를 적용한다:
  - **곱셈 노드($e = u\,c$)**: 캐싱된 *상대편* 입력을 곱한다: $\partial e / \partial u = c = -3$, $\partial e / \partial c = u = 3$.
  - **덧셈 노드($u = a + b$)**: 들어온 그레이디언트를 양쪽 갈래에 그대로 전달한다: $\partial e / \partial a = \partial e / \partial b = -3$.

<!--en:31d7c373-->
::: {.slide title="정칙화된 MLP의 계산 그래프"}

<!--en:c632b454-->
[계산 그래프 · 행렬 DAG]{.kicker}

<!--en:eadc9beb-->
미니배치 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 에 대해 $\ell_2$ 가중치 감쇠 $s = \frac{\lambda}{2}(\|\mathbf{W}^{(1)}\|_{\textrm{F}}^2 + \|\mathbf{W}^{(2)}\|_{\textrm{F}}^2)$ 를 포함한 은닉층 1개짜리 MLP는 방향성 비순환 그래프(DAG)를 이룬다:

<!--en:5a589966-->
- **순전파 사슬**: $\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$ $\to$ $\mathbf{H} = \phi(\mathbf{Z})$ $\to$ $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$:
  $$J = L(\mathbf{O}, \mathbf{Y}) + s$$

<!--en:885d08d9-->
- **분기하는 매개변수 노드(음영)**: 각 가중치 행렬 $\mathbf{W}^{(k)}$ 는 아핀 층과 프로베니우스 페널티 $s$ 라는 *두* 자식 노드로 들어간다.

<!--en:a7ab9a20-->
- **분기점에서의 다변수 연쇄 법칙**: 하나의 노드가 여러 하위 경로로 전달되면 그 역전파 그레이디언트는 모든 출력 간선을 따라 돌아오는 그레이디언트들의 **합**(`+=`)이 된다.

<!--en:fb6750af-->
::: {.slide title="국소 규칙 1: 행렬 곱셈 A = XW"}

<!--en:304ee12b-->
[국소 행렬 미적분]{.kicker}

<!--en:0c4a8f41-->
- **성분 전개**: 원소 $w_{rj}$ 는 $j$ 열의 모든 표본 $i$ 에 영향을 주고($\sum_i x_{ir} g_{ij}$), 원소 $x_{ir}$ 는 $i$ 행의 모든 출력 유닛 $j$ 에 영향을 준다($\sum_j g_{ij} w_{rj}$).

<!--en:8f36b97e-->
- **형상 일치 점검**: $(n \times d)$ 와 $(n \times h)$ 를 곱해 $(d \times h)$ 를 만드는 *유일한* 방법은 $\mathbf{X}^\top\mathbf{G}$ 이며, 이를 위해 캐싱된 순전파 입력 $\mathbf{X}$ 가 필요하다.

<!--en:00b8514b-->
::: {.slide title="국소 규칙 2와 3: 브로드캐스팅 편향과 활성화 함수"}

<!--en:304ee12b-2-->
[국소 행렬 미적분]{.kicker}

<!--en:e634be2f-->
- **브로드캐스팅 편향($\mathbf{Z} = \mathbf{A} + \mathbf{b}$)**: $\mathbf{G}$ 를 $\mathbf{A}$ 에 그대로 복사하고 배치 축을 따라 합산한다(`G.sum(axis=0)`).

<!--en:93d29a19-->
- **원소별 활성화($\mathbf{H} = \phi(\mathbf{Z})$)**: 상위 그레이디언트에 국소 기울기 $\phi'(z_{ij})$ 를 원소별로(아다마르 곱 $\odot$) 곱해 개폐한다.

<!--en:b68ad3e4-->
::: {.slide title="MLP의 완전한 5줄 역전파 과정"}

<!--en:f7d3012f-->
[역방향 스윕 조립]{.kicker}

<!--en:f545a8c8-->
- **하향식 신뢰 할당**: 소프트맥스 로짓에서 $\mathbf{G}_{\mathbf{O}} = \frac{1}{n}(\hat{\mathbf{Y}} - \mathbf{Y})$ 를 초깃값으로 두고 $\nabla\mathbf{W}^{(2)} = \mathbf{H}^\top\mathbf{G}_{\mathbf{O}} + \lambda\mathbf{W}^{(2)}$ 를 계산한다.

<!--en:08e384b5-->
- **은닉 오차 전달**: $\mathbf{G}_{\mathbf{O}}\mathbf{W}^{(2)\top}$ 로 은닉 유닛에 투영한 뒤 $\odot\,\phi'(\mathbf{Z})$ 로 개폐하고 $\nabla\mathbf{W}^{(1)} = \mathbf{X}^\top\mathbf{G}_{\mathbf{Z}} + \lambda\mathbf{W}^{(1)}$ 를 구한다.

<!--en:21e3f219-->
::: {.slide title="K개 층으로의 일반화: 역전파 점화식"}

<!--en:66910ece-->
[심층 MLP 점화식]{.kicker}

<!--en:ae9382f3-->
- **2단계 층 모듈**: 모든 은닉층 $k = K - 1, \ldots, 1$ 은 상위 오차를 $\mathbf{W}^{(k+1)\top}$ 로 투영하고 $\odot\,\phi'(\mathbf{Z}^{(k)})$ 로 개폐한 뒤 $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$ 를 읽어 낸다.

<!--en:2140e1df-->
- **깊이에 따른 행렬 곱 사슬**: $\mathbf{W}^{(k)\top}$ 와 $\phi'(\mathbf{Z}^{(k)})$ 가 반복해서 곱해지기 때문에 심층 신경망에서 그레이디언트 소실이나 폭주가 발생한다.

<!--en:0fe6ad9f-->
::: {.slide title="수치 손계산 예제: 순전파와 역전파 직접 추적"}

<!--en:0a27393b-->
[손계산 예제 · 수치]{.kicker}

<!--en:f5c368f1-->
- **설정($2 \to 2 \to 1$ ReLU)**: $\mathbf{X} = [1, 2]$, $\mathbf{W}^{(1)} = \begin{bmatrix} 1 & 0 \\ -1 & 1 \end{bmatrix}$, $\mathbf{W}^{(2)} = [2, -1]^\top$, $y = 0$, $L = \frac{1}{2}(o - y)^2$.

<!--en:de1aec6c-->
- **순전파**: $\mathbf{Z} = [-1, 2] \to \mathbf{H} = [0, 2] \to o = -2 \to L = 2$.

<!--en:ad645a55-->
- **역전파**: $\partial L/\partial o = -2 \implies \nabla\mathbf{H} = [-4, 2] \implies \nabla\mathbf{Z} = [-4, 2] \odot [0, 1] = [0, 2]$ 가 되어 $\nabla\mathbf{W}^{(1)}$ 의 1열이 통째로 0이 된다.

<!--en:a3be2b57-->
::: {.slide title="역전파 그래프에서 죽은 ReLU 게이트 시각화"}

<!--en:b9fee103-->
[손계산 예제 · 그래프]{.kicker}

<!--en:d8c8e724-->
계산 그래프 위의 순전파 값(검은색)과 역방향 도함수(빨간색)를 보면 **죽은 ReLU 유닛**이 어떻게 학습을 멈추게 하는지 기계적으로 드러난다:

<!--en:b0688692-->
- **0이 된 입력 열**: 유닛 1의 상위 민감도가 $\partial L / \partial h_1 = -4$ 로 크더라도, 음수 사전 활성화값 $z_1 = -1 < 0$ 이 ReLU 기울기를 $\phi'(z_1) = 0$ 으로 만든다.

<!--en:63815ea4-->
- **전체 데이터셋에서 비활성이면 영구 정지**: $\partial L / \partial z_1 = 0$ 게이팅이 $\partial L / \partial \mathbf{W}^{(1)}$ 의 첫 번째 열 전체($\begin{bmatrix} 0 & 0 \end{bmatrix}^\top$)를 0으로 만들어 $\mathbf{W}^{(1)}$ 의 1열이 결코 갱신되지 않는다.

<!--en:550d1a10-->
::: {.slide title="5줄 역전파 과정을 코드로 구현하기"}

<!--en:871c4e3e-->
[Autograd 대비 역전파 검증]{.kicker}

<!--en:7cd802aa-->
다섯 개의 행렬 방정식을 `mlp_backward(X, Y, W1, b1, W2, b2, lambd)` 로 그대로 옮긴다:

<!--en:ade79fab-->
ReLU의 경우 `G_Z = (G_O @ W2.T) * (Z > 0)` 줄의 이진 마스크 `(Z > 0)` 을 평가하기 위해 $\mathbf{H}$ (또는 $\mathbf{Z}$)만 저장하면 충분하다.

<!--en:5d96c8cb-->
::: {.slide title="Float64 그레이디언트 검증: 10⁻¹⁵ 정밀도 일치"}

<!--en:871c4e3e-2-->
[Autograd 대비 역전파 검증]{.kicker}

<!--en:25b33e0d-->
무작위 $256 \times 784$ 미니배치에서 `mlp_backward` 와 프레임워크 `autograd` 를 모두 64비트 부동소수점(`float64`, 기계 엡실론 $\approx 2.2 \times 10^{-16}$)으로 실행하면 상대 오차 $10^{-15}$ 이내로 유도가 검증된다:

<!--en:14347382-->
::: {.slide title="훈련이 추론보다 메모리를 더 많이 쓰는 이유"}

<!--en:24f0683f-->
[시스템 비용 · 활성화 메모리]{.kicker}

<!--en:cb40bdc7-->
- **추론($O(nh)$ RAM)**: 다음 층 계산이 끝나자마자 이전 층의 활성화 버퍼를 덮어쓴다.

<!--en:b197aa82-->
- **훈련($O(nKh)$ RAM)**: 역전파가 $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$ 를 만들 때까지 $\mathbf{X}$ ($0.80\textrm{ MB}$), $\mathbf{H}$ ($0.26\textrm{ MB}$), $\hat{\mathbf{Y}}$ ($0.01\textrm{ MB}$)를 보관해야 한다.

<!--en:27d97f97-->
- **배치 크기 비례**: 은닉층 1개짜리 MLP조차 $n = 256$ 에서 캐싱된 활성화값($1.08\textrm{ MB}$)이 모델 매개변수($0.81\textrm{ MB}$)를 넘어선다.

<!--en:c5d73f20-->
::: {.slide title="산술 비용: 심층망에서 역전파가 순전파의 ~2배인 이유"}

<!--en:1848d3ca-->
[시스템 비용 · FLOPs]{.kicker}

<!--en:58a4b519-->
- **순전파(이미지당 $203{,}264$ MACs)**: 층마다 행렬 곱을 한 번씩($\mathbf{X}\mathbf{W}^{(1)}$ 및 $\mathbf{H}\mathbf{W}^{(2)}$) 수행한다.

<!--en:92762c7a-->
- **역전파(이미지당 $205{,}824$ MACs)**: 모든 내부 순전파 행렬 곱 $\mathbf{H}^{(k-1)}\mathbf{W}^{(k)}$ 는 FLOP 수가 동일한 역전파 행렬 곱 **두 개**($\mathbf{H}^{(k-1)\top}\mathbf{G}$ 와 $\mathbf{G}\mathbf{W}^{(k)\top}$)를 낳는다.

<!--en:799c3afa-->
- **3배 경험 법칙**: 2층 MLP에서는 첫 층이 $\partial J/\partial \mathbf{X}$ 를 생략해 역전파 ≈ 순전파지만, 깊은 신경망에서는 거의 모든 층이 내부 층이므로 역전파가 순전파의 $\approx 2\times$, 전체 훈련 1스텝이 추론의 $\approx 3\times$ FLOPs를 쓴다.

<!--en:043907fd-->
::: {.slide title="역방향 모드 대 전방 모드 및 유한 차분"}

<!--en:9420b48e-->
[시스템 비용 · 알고리즘 비교]{.kicker}

<!--en:54396114-->
스칼라 손실 $J: \mathbb{R}^P \to \mathbb{R}$ ($P = 203{,}530$)에 대해 딥러닝은 왜 전방 모드 미분이나 수치적 유한 차분 대신 역방향 모드 역전파를 사용할까?

<!--en:01373feb-->
| 미분 방식 | 1회 스윕 계산량 | $\nabla J \in \mathbb{R}^P$ 에 필요한 스윕 | 활성화 메모리 | 스텝당 총 FLOPs ($P = 203{,}530$) |

<!--en:e3dcea2a-->
| **유한 차분** $\frac{J(w+\epsilon)-J(w-\epsilon)}{2\epsilon}$ | 스칼라 방향 도함수 $1$ 개 | $P$ 회(중심 차분은 $2P$ 회) | $O(nh)$ (캐시 불필요) | 순전파의 $\sim 203{,}530 \times$ ($\sim 4 \times 10^{10}$) |

<!--en:c19f1d9c-->
| **전방 모드**(초깃값 $\dot{w}_i = 1$) | 가중치 1개에 대한 접벡터 $\partial (\cdot) / \partial w_i$ | 순전파 스윕 $P$ 회 | $O(nh)$ (캐시 불필요) | 순전파의 $\sim 203{,}530 \times$ |

<!--en:ef868ba6-->
| **역방향 모드(역전파)**(초깃값 $\bar{J} = 1$) | **모든** 가중치의 수반 도함수 $\partial J / \partial (\cdot)$ | **역방향 스윕 $1$ 회** | **$O(nKh)$ 캐싱** | **순전파의 $\sim 3 \times$ ($\sim 6 \times 10^5$)** |

<!--en:f75f89af-->
역방향 모드는 입력이 많고 출력이 스칼라인 경우($P \gg 1$) $O(1)$ 회 스윕으로 끝나며, 전방 모드는 출력이 입력보다 많을 때($q \gg P$)만 유리하다.

<!--en:b73cda75-->
::: {.slide title="개념 확인: 형상, 메모리 스케일링, 야코비 행렬"}

<!--en:ffcb46a8-->
[점검]{.kicker}

<!--en:4281f3c3-->
역전파의 작동 원리와 시스템 스케일링을 점검해 보자:

<!--en:3b454001-->
1. **외적의 합**: 배치 크기 $n = 256$ 인 Fashion-MNIST MLP에서 $\mathbf{X}^\top\mathbf{G}_{\mathbf{Z}}$ 의 형상은 $(784, 256) \times (256, 256) = (784, 256)$ 이다. 이를 표본 $i = 1, \ldots, 256$ 에 대한 합으로 쓰면 각 표본은 어떤 랭크-1 행렬을 기여할까?

<!--en:16d46932-->
2. **10층 활성화 메모리**: 이 MLP를 너비 $256$ 인 은닉층 $10$ 개로 깊게 만들면($n = 256$), 미니배치당 캐싱해야 하는 `float32` 활성화 메모리는 매개변수 메모리 대비 몇 MB일까?

<!--en:e6a84cac-->
3. **전체 야코비 행렬을 만들지 않는 이유**: 형상이 $(n, q, h, q) = (256, 10, 256, 10)$ 인 4차원 텐서 $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ 를 명시적으로 메모리에 실체화하면 `float32` 기준 얼마만큼의 메모리를 차지할까?

<!--en:557b98b6-->
**정답**:

<!--en:53e1aa1d-->
1. **외적의 합**: $\mathbf{X}^\top\mathbf{G}_{\mathbf{Z}} = \sum_{i=1}^{256} \mathbf{x}_i \mathbf{g}_{\mathbf{z}, i}^\top$ 이며, 여기서 $\mathbf{x}_i \in \mathbb{R}^{784}$ 는 표본 $i$ 의 입력, $\mathbf{g}_{\mathbf{z}, i} \in \mathbb{R}^{256}$ 는 사전 활성화 그레이디언트다.

<!--en:f3de1c92-->
2. **깊이 10에서의 메모리**: $\mathbf{X}$ ($200{,}704$) + $10 \times \mathbf{H}^{(k)}$ ($10 \times 65{,}536$) + $\hat{\mathbf{Y}}$ ($2{,}560$) $= 858{,}624$ 개 부동소수점 수 $\approx 3.43\textrm{ MB}$ 로, 매개변수 $795{,}658$ 개($\approx 3.18\textrm{ MB}$)를 넘어선다.

<!--en:d32644ad-->
3. **전체 야코비 행렬 폭증**: 작은 출력층 하나만으로도 $256 \times 10 \times 256 \times 10 \times 4\textrm{ B} \approx 26.2\textrm{ MB}$ 를 차지한다. 벡터–야코비 곱은 $\mathbf{H}^\top\mathbf{G}_{\mathbf{O}}$ 를 곧바로 $256 \times 10$ ($10\textrm{ KB}$)으로 축약한다.

<!--en:d95790c1-->
::: {.slide title="요약: 다층 퍼셉트론의 역전파"}

<!--en:c5a222f8-->
[핵심 정리]{.kicker}

<!--en:5df37c66-->
| 순전파 연산 | 캐싱 텐서 | 역전파 매개변수 그레이디언트 | 역전파 입력 그레이디언트 | FLOP / 메모리 스케일링 |

<!--en:80ccfd86-->
| **선형 $\mathbf{A} = \mathbf{X}\mathbf{W}$** | $\mathbf{X} \in \mathbb{R}^{n \times d}$, $\mathbf{W} \in \mathbb{R}^{d \times h}$ | $\frac{\partial J}{\partial \mathbf{W}} = \mathbf{X}^\top\mathbf{G}$ | $\frac{\partial J}{\partial \mathbf{X}} = \mathbf{G}\mathbf{W}^\top$ | 역전파 곱셈-덧셈 $2 \times n d h$ |

<!--en:04c254f1-->
| **편향 $\mathbf{Z} = \mathbf{A} + \mathbf{b}$** | 없음 | $\frac{\partial J}{\partial \mathbf{b}} = \mathbf{G}^\top\mathbf{1}_n$ (행 합산) | $\frac{\partial J}{\partial \mathbf{A}} = \mathbf{G}$ | $O(nh)$ 합산; 추가 캐시 없음 |

<!--en:6abceaea-->
| **활성화 $\mathbf{H} = \phi(\mathbf{Z})$** | $\mathbf{Z}$ (ReLU는 $\mathbf{H}$) | 없음 | $\frac{\partial J}{\partial \mathbf{Z}} = \mathbf{G} \odot \phi'(\mathbf{Z})$ | $O(nh)$ 원소별 연산; $\phi' = 0$ 이면 비활성 |

<!--en:05c831e6-->
| **가중치 감쇠 $s = \frac{\lambda}{2}\|\mathbf{W}\|_{\textrm{F}}^2$** | $\mathbf{W}$ | $\frac{\partial J}{\partial \mathbf{W}}$ 에 $+\lambda\mathbf{W}$ 합산 | — | DAG 분기점에서 유입 그레이디언트 합산 |

<!--en:382af61b-->
| **전체 $K$ 층 MLP 스윕** | $\mathbf{X}, \mathbf{H}^{(1 \dots K-1)}, \hat{\mathbf{Y}}$ | 역전파 1회로 모든 $\mathbf{W}^{(k)}, \mathbf{b}^{(k)}$ 계산 | $\mathbf{G}\mathbf{W}^{(k)\top} \odot \phi'$ 전파 | 순전파의 $\sim 2\times$ FLOPs; $O(nKh)$ RAM |
