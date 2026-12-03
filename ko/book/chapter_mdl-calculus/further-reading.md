<!--en:7902ddfd-->
# 더 읽을거리

<!--en:d2ffd1d7-->
이 장 전반에서는 주요 결과들을 깔끔한 가정 아래 증명했지만, 딥러닝 실무는 그러한 가정들을 일상적으로 구부립니다. ReLU 신경망은 날카롭게 꺾인 점들로 가득하고, 역방향 모드 테이프는 GPU 메모리를 손쉽게 초과하며, 수천 차원 적분은 격자 위에 올릴 수 없습니다. 아래의 짧은 노트들은 그 가정들이 깨질 때 무슨 일이 일어나는지 요약한 뒤 본 장의 핵심 주제를 다루는 엄선된 교재, 강좌, 튜토리얼 목록을 소개합니다. 일상적인 훈련과 직결되는 두 주제는 가장 먼저 읽어 둘 만합니다. 꺾인 점들을 통과하는 역전파가 어떤 의미에서 여전히 유효한지 설명하는 보존장(conservative field), 그리고 긴 계산에서도 메모리를 감당 가능한 수준으로 유지해 주는 재귀적 체크포인팅입니다. 이 책의 다른 어떤 내용도 이 절에 의존하지 않습니다.

<!--en:6b973d86-->
## 꺾인 점에서의 도함수

<!--en:aff6a25c-->
### 보존장

<!--en:358b97f6-->
:numref:`sec_mdl-single_variable_calculus` 에서 보았듯 표준 관례 $\mathrm{ReLU}'(0)=0$ 을 채택하면 흥미로운 기현상이 생깁니다. 항등함수를 $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)=x$ 로 적으면 역전파가 $x=0$ 에서 기울기 $0$ 을 반환하는데, 이는 실제 도함수도 아니고 $x$ 의 유효한 부분 그레이디언트조차 아닌 숫자입니다. 고전적인 부분 미분 이론은 구성 함수들이 볼록성을 잃는 순간 합 법칙과 연쇄 법칙이 집합 포함 관계로만 성립하기 때문에 이 거동을 설명하지 못합니다. 이 간극을 메우기 위해 :citet:`Bolte.Pauwels.2021` 에서는 구성상 연쇄 법칙을 따르며 측도 0인 집합 바깥 모든 곳에서 통상적인 그레이디언트와 일치하는 도함수의 집합값 일반화인 *보존장*(conservative field)을 도입합니다. 각 꺾인 점에서 어떤 고정된 기울기를 선택하든 역전파는 언제나 그러한 보존장의 원소를 반환합니다. 그렇다면 예외적인 꺾인 점 집합은 왜 무해할 만큼 작을까요? 라데마허 정리(Rademacher's theorem) :cite:`Rademacher.1919` 에 의해 $\mathbb R^n$ 위의 모든 립시츠 함수는 거의 모든 곳에서 미분 가능하므로 ReLU 신경망 손실의 꺾인 점들은 측도 0인 집합만을 차지하기 때문입니다.

<!--en:303b85df-->
같은 연구는 이러한 역전파 값들로 구동되는 확률적 경사 하강법이 여전히 수렴하는지라는 실용적 질문도 매듭짓습니다. 표준 신경망 층들로 조립된 손실에서 반복점들의 유계성과 스텝 크기 및 그레이디언트 잡음에 관한 통상적인 조건들을 가정하면 반복점들은 보존장이 0을 포함하는 임계점 집합으로 수렴합니다. 이 보장은 정확한 실수 산술에서 성립하는 반면 유한 정밀도 부동 소수점에서는 반복점이 실제로 꺾인 점 위에 떨어지기도 합니다. :numref:`sec_mdl-single_variable_calculus` 에서는 :citet:`Bertoin.Bolte.Gerchinovitz.ea.2021` 및 2023년 정오표에서 측정한 세 가지 수치 정밀도별 발생 빈도를 소개하고 $\mathrm{ReLU}'(0)$ 선택이 결과적으로 훈련에 얼마나 미미한 영향만 미치는지 보여 줍니다.

<!--en:6e481674-->
### 부분 그레이디언트 기법

<!--en:862dfc2d-->
매끄러운 최적화는 그레이디언트 반대 방향의 작은 스텝이 목적 함수를 낮춘다고 보장하는 하강 보조정리에 기댑니다. 비매끄러운 함수는 이 보장을 깨뜨립니다. :numref:`sec_mdl-single_variable_calculus` 에서 보였듯 $|x|$ 의 최소점에서 유효한 부분 그레이디언트 $\tfrac12$ 은 오히려 오르막을 가리킵니다. 놀랍게도 부분 그레이디언트 기법은 그럼에도 수렴하는데, 수렴 분석이 목적 함숫값 자체 대신 최소화점까지의 유클리드 거리를 추적하기 때문입니다. $\sum_t\eta_t=\infty$, $\sum_t\eta_t^2<\infty$ 를 만족하는 감소 스텝 크기를 쓰면 그때까지 관측된 최선의 목적 함숫값이 최솟값으로 수렴합니다. 최적 수렴 속도를 얻으려면 다른 스케줄이 필요합니다. 부분 그레이디언트 노름이 최대 $G$ 인 볼록 함수에서 최소화점으로부터 거리 $R$ 인 지점에서 출발할 때, 상수 스텝 크기 $R/(G\sqrt T)$ 는 $T$ 개 반복점 중 최선의 점을 최솟값의 $RG/\sqrt T$ 이내로 데려옵니다. 차원이 $T$ 를 초과할 때는 오직 부분 그레이디언트에만 의존하는 어떤 기법도 상수배 이상으로 이 속도를 앞지를 수 없습니다 :cite:`Nesterov.2018`. 합 법칙이 등호로 성립하는 정확한 조건을 포함한 부분 미분학의 체계적인 전개는 :citet:`Rockafellar.1970` 의 저서를 참고하십시오.

<!--en:44bd0467-->
## 벡터 및 행렬 사상의 도함수

<!--en:f29c7da0-->
### 벡터값 사상에 대한 평균값 정리

<!--en:4a2725c0-->
1차원에서 :numref:`sec_mdl-single_variable_calculus` 의 평균값 정리는 $f(b)-f(a)=f'(\xi)(b-a)$ 를 만족하는 중간점 $\xi$ 를 보장합니다. 벡터값 곡선 $\boldsymbol\gamma:\mathbb R\to\mathbb R^n$ 에서도 똑같은 등식이 성립하리라 넘겨짚기 쉽지만 완전히 실패합니다. 단위원 $\boldsymbol\gamma(t)=(\cos t,\sin t)$ 를 택해 봅시다. 한 바퀴를 다 돈 $t=2\pi$ 에서 곡선은 출발점으로 되돌아오므로 $\boldsymbol\gamma(2\pi)-\boldsymbol\gamma(0)=\mathbf 0$ 이지만, 속도 $\boldsymbol\gamma'(\xi)$ 는 단위 길이를 가져 어떤 $\xi$ 에서도 결코 $\mathbf 0$ 이 되지 않습니다. 고차원에서 살아남는 것은 오직 *평균값 부등식*(mean value inequality) $\|\boldsymbol\gamma(b)-\boldsymbol\gamma(a)\|\le\sup_\xi\|\boldsymbol\gamma'(\xi)\|\,|b-a|$ 뿐입니다(:citet:`Rudin.1976` 정리 5.19). 다행히 :numref:`sec_mdl-multivariable_calculus` 의 테일러 상한들은 스칼라값 손실을 선분 위로 제한하여 통상적인 일변수 정리를 곧바로 적용하므로 벡터 버전의 정리가 전혀 필요하지 않습니다.

<!--en:9d2f8415-->
### 행렬값 사상의 야코비 행렬

<!--en:792c9e0f-->
:numref:`sec_mdl-matrix-calculus` 에서는 스칼라 손실을 미분하므로 모든 그레이디언트가 편리하게도 행렬 변수와 같은 형상을 가집니다. 그러나 행렬 입력에 대해 행렬값 함수를 미분하는 순간 전체 도함수는 4중 첨자 배열이 됩니다. 대수 구조를 선형이고 익숙하게 유지하는 표준 방식은 열 쌓기 연산자 $\operatorname{vec}$ 로 두 행렬을 모두 길게 펴서 4중 첨자 텐서를 통상적인 야코비 행렬로 바꾸는 것입니다. 이 평탄화 아래 행렬 미분소 $d\mathbf F=\mathbf A\,d\mathbf X\,\mathbf B$ 는 $d\operatorname{vec}\mathbf F=(\mathbf B^\top\otimes\mathbf A)\,d\operatorname{vec}\mathbf X$ 가 되며, 연쇄 법칙은 단순히 크로네커 곱(Kronecker product)들을 곱합니다. :citet:`Giles.2008b` 에서는 행렬 곱, 역행렬, 행렬식 및 표준 행렬 분해에 대한 순방향·역방향 미분 규칙 모음집을 제공합니다.

<!--en:0a27cc09-->
## 자동 미분

<!--en:e876fc98-->
### 최적 야코비 누적

<!--en:e9f3b586-->
:numref:`sec_mdl-matrix-calculus` 에서 보았듯 야코비 행렬 사슬을 곱하는 순서만 바꾸어도 계산 비용이 대략 층 폭 배율만큼 달라집니다. 인자 $K$ 개짜리 일렬 사슬에서 가장 저렴한 괄호 묶기를 찾는 문제는 고전적인 연쇄 행렬 곱셈 문제로 동적 계획법이 $O(K^3)$ 시간에 풀어 줍니다. 분기와 스킵 연결이 있는 일반 계산 그래프는 훨씬 방대한 소거 순서 공간을 열어젖힙니다. 각 중간 노드는 들어오는 간선과 나가는 간선의 편도함수들을 곱해 임의의 순서로 소거할 수 있기 때문입니다. 곱셈 횟수가 가장 적은 소거 순서를 찾는 문제는 NP-완전임이 밝혀져 있습니다 :cite:`Naumann.2008`. 따라서 딥러닝 프레임워크들은 소거 순서의 전역 최적화를 시도하지 않고 순방향 모드, 역방향 모드 및 둘의 합성을 제공하며 모드 선택은 사용자에게 맡깁니다. :citet:`Griewank.Walther.2008` 의 저서는 정점·간선·면 소거를 완전한 일반성으로 전개하고 미분 컴파일러들이 쓰는 휴리스틱을 개관합니다.

<!--en:a06624e4-->
### 재귀적 체크포인팅

<!--en:094675ad-->
:numref:`sec_mdl-matrix-calculus-autodiff` 의 1단계 체크포인팅 기법은 순전파 한 번을 더 치르는 대가로 피크 활성화 메모리를 저장 상태 $T/s+s$ 개로 줄여 최적 블록 크기 $s$ 에서 $2\sqrt T$ 에 도달합니다 :cite:`Chen.Xu.Zhang.ea.2016`. 아주 긴 시퀀스나 펼쳐진 반복 솔버에서는 $O(\sqrt T)$ 메모리조차 벅찰 수 있습니다. 재계산되는 각 구간 내부에 같은 아이디어를 재귀적으로 적용하면 $O(T\log T)$ 재계산 비용으로 메모리를 $O(\log T)$ 까지 끌어내릴 수 있습니다 :cite:`Griewank.1992`. 모든 스텝의 비용이 동일할 때 그리왕크(Griewank)의 이항 체크포인팅(binomial checkpointing) 스케줄은 임의의 고정된 메모리 예산에 대해 최적임이 증명되어 있습니다 :cite:`Griewank.Walther.2008`. 실무의 체크포인팅 유틸리티들은 표시된 블록마다 1단계 체크포인팅을 구현합니다.

<!--en:17f669c1-->
PyTorch는 `torch.utils.checkpoint`를 제공합니다.

<!--en:27148441-->
TensorFlow는 `tf.recompute_grad`를 제공합니다.

<!--en:9ff8db7f-->
JAX는 `jax.checkpoint`를 제공하며, 이 블록들을 중첩하면 재귀적 스케줄을 직접 구성할 수 있습니다.

<!--en:ddd1af4b-->
### 테일러 모드

<!--en:73310c4e-->
순방향 모드 자동 미분을 $k$ 번 중첩해 $k$ 계 방향 도함수를 계산하는 것은 낭비가 심한데, 중첩할 때마다 상태가 두 배로 불어나 값 하나당 $2^k$ 개의 성분을 들고 다녀야 하기 때문입니다. *테일러 모드*(Taylor mode)는 이원수를 $\varepsilon^{k+1}=0$ 제약을 받는 절단 거듭제곱 급수 $a_0+a_1\varepsilon+\cdots+a_k\varepsilon^k$ 으로 대체하여 이 지수적 폭발을 피합니다. 각 기본 연산이 단 한 번의 패스로 $k+1$ 개 계수 전체를 전파합니다. 곱셈은 $O(k^2)$ 연산으로 두 계수 수열의 합성곱을 계산하고, $\exp$, $\log$, $\sin$ 같은 초월함수도 동일한 $O(k^2)$ 비용의 점화식을 따릅니다 :cite:`Griewank.Walther.2008`. :numref:`sec_mdl-matrix-calculus-autodiff` 에 나온 순전파 한 번으로 이계 도함수 구하기 연습 문제가 바로 $k=2$ 특수 사례입니다.

<!--en:1ffe76e6-->
`jax.experimental.jet`이 임의의 차수 $k$ 에 대한 테일러 모드를 구현합니다.

<!--en:d48bdc26-->
### 순방향 그레이디언트

<!--en:40b1e987-->
역방향 모드 미분은 중간값 테이프를 저장해야 하고, 순방향 모드는 테이프는 피하지만 입력 매개변수당 한 번의 패스를 요구합니다. :citet:`Baydin.Pearlmutter.Syme.ea.2022` 에서는 무작위 가우스 접선 방향 $\mathbf v\sim\mathcal N(\mathbf 0,\mathbf I)$ 를 따라 순전파를 단 한 번만 실행하고 $(\nabla\ell^\top\mathbf v)\,\mathbf v$ 를 확률적 그레이디언트 추정치로 삼아 두 비용을 동시에 우회합니다. $\mathbb{E}[\mathbf v\mathbf v^\top]=\mathbf I$ 이므로 이 추정치는 불편 추정량이며, 매개변수가 $n$ 개일 때 평균 제곱 오차는 $(n+1)\|\nabla\ell\|^2$ 입니다. 메모리 테이프는 완전히 사라지지만 대가가 혹독합니다. 전형적인 추정 오차가 실제 그레이디언트 노름의 약 $\sqrt n$ 배에 달해 작은 모델에서는 감당할 수 있어도 현대 신경망 규모에서는 감당하기 어렵습니다.

<!--en:3484711e-->
## 적분

<!--en:76ccb530-->
### 르베그 적분

<!--en:3afd9d00-->
리만 적분은 정의역을 구간들로 분할하는데, 심하게 불연속인 함수들에서는 이 전략이 무너집니다. :numref:`sec_mdl-integral_calculus` 에서 보았듯 유리수 지시함수는 표본 합이 결코 하나의 값으로 안착하지 않으며, 리만 적분 가능 함수들의 점별 극한조차 리만 적분 가능으로 남지 않을 수 있습니다. 르베그(Lebesgue)의 통찰은 정의역 대신 치역을 써는 것입니다. $f$ 가 각 높이 수준을 넘어서는 점들의 집합 크기를 측도로 재어 그 측도들을 더합니다. 유리수 집합이나 극좌표의 반직선 $\theta=0$ 처럼 측도가 0인 집합들은 아무런 기여도 하지 않으므로 유리수 지시함수는 깔끔하게 $0$ 으로 적분됩니다. :numref:`sec_mdl-integral_calculus` 및 :numref:`sec_mdl-expectation-gradients` 에서는 이 이론의 세 핵심 정리인 푸비니–토넬리 정리, $n$ 차원 변수 변환, 무한 영역 위 적분 기호 아래의 미분을 증명 없이 사용했습니다. 세 정리 모두 극한과 적분의 순서를 언제 바꿀 수 있는지 규정하는 단조 수렴 정리와 지배 수렴 정리에 바탕을 둡니다. 즉 점별로 $f_k\to f$ 이고 적분 가능한 단일 함수 $g$ 에 대해 $|f_k|\le g$ 이면 $\int f_k\to\int f$ 가 성립합니다 :cite:`Folland.1999`.

<!--en:aa9afb07-->
### 준몬테카를로

<!--en:380436fc-->
:numref:`subsec_mdl-monte-carlo` 에서는 오차가 $N^{-2/d}$ 으로 감쇠하는 2차 격자법과 차원에 무관하게 오차가 $N^{-1/2}$ 으로 감쇠하는 몬테카를로 적분을 비교했습니다. 그러나 순수 무작위 샘플은 필연적으로 우연한 뭉침과 빈틈을 남깁니다. 소볼(Sobol) 수열, 할턴(Halton) 수열, 격자 규칙 같은 *저불일치*(low-discrepancy) 점집합은 단위 초입방체를 훨씬 더 고르게 채우도록 설계되어 (하디–크라우제 의미의) 유계 변동 피적분함수에 대해 $O(N^{-1}(\log N)^d)$ 오차를 달성합니다. 순수 최악 사례 보장만으로 읽으면 이 상한은 냉정한 수치를 보여 줍니다. 상수를 무시할 때 $d=2$ 에서는 수천 개, $d=5$ 에서는 $10^{15}$ 개의 점을 넘겨야 비로소 $N^{-1/2}$ 아래로 내려가기 때문입니다. 그럼에도 실전에서는 고차원에서조차 준몬테카를로(quasi-Monte Carlo)가 일반 몬테카를로를 앞서는 경우가 흔한데, 실제 피적분함수들이 대개 한 번에 소수의 유효 좌표들에만 주로 의존하기 때문입니다. 결정론적 점집합은 자체적인 오차 막대를 제공하지 않으므로 *무작위화 준몬테카를로*(randomized quasi-Monte Carlo)는 점들을 무작위로 평행이동하거나 뒤섞어 독립 반복 시행들로부터 불편 분산 추정치를 얻습니다. :citet:`Owen.2013` 의 15~17장이 결정론적 기법과 무작위화 기법 양쪽을 폭넓게 다룹니다.

<!--en:26a4906a-->
### 스코어와 경로별 기법 너머의 그레이디언트 추정량

<!--en:aca1b809-->
:numref:`sec_mdl-expectation-gradients` 에서는 스코어 함수 추정량과 경로별 추정량을 유도하고 상수 베이스라인으로 스코어 함수 추정량의 분산을 줄였습니다. 더 정교한 제어 변량들은 모델 자체의 구조를 활용합니다. REBAR :cite:`Tucker.Mnih.Maddison.ea.2017` 는 스코어 함수 추정량에서 연속 완화 모델의 경로별 그레이디언트를 빼고 그 해석적 기댓값을 다시 더함으로써 이산 확률변수에 대한 불편성을 유지한 채 분산을 낮춥니다. Gumbel-softmax :cite:`Jang.Gu.Poole.2017,Maddison.Mnih.Teh.2017` 와 직통 추정기 :cite:`Bengio.Leonard.Courville.2013` 같은 연속 완화 기법 자체는 원래의 이산 목적 함수 대비 편향을 도입하는 대가로 낮은 분산을 제공합니다. 세 번째 접근법인 *측도값 도함수*(measure-valued derivative)는 확률 밀도의 도함수를 두 밀도의 스케일링된 차이로 표현하고 양쪽 밀도 모두에서 샘플링해 그레이디언트를 추정합니다. :citet:`Mohamed.Rosca.Figurnov.ea.2020` 에서는 세 계열 모두를 단일 프레임워크로 통합하고 각 기법이 적용되는 조건을 명확히 정리합니다.

<!--en:5fd245f8-->
## 도서, 강좌 및 튜토리얼

<!--en:f3e47eb0-->
**도서**

<!--en:68dc8bfa-->
- Deisenroth, Faisal, Ong의 [Mathematics for Machine Learning](https://mml-book.github.io/): 5장("Vector Calculus")에서 머신러닝을 위한 그레이디언트, 야코비 행렬, 연쇄 법칙을 다룹니다(:numref:`sec_mdl-single_variable_calculus` 및 :numref:`sec_mdl-multivariable_calculus`).

<!--en:22f58cb0-->
- Gilbert Strang의 [Calculus](https://ocw.mit.edu/courses/res-18-001-calculus-fall-2023/)(MIT OpenCourseWare): 적분, 미적분학의 기본 정리, 다중적분 장들이 :numref:`sec_mdl-integral_calculus` 의 내용과 잘 어울리는 무료 교재입니다.

<!--en:04840500-->
- Petersen과 Pedersen의 [The Matrix Cookbook](https://archive.org/details/imm3274): 미분소 기법(:numref:`sec_mdl-matrix-calculus`)으로 유도한 결과를 검산할 때 유용한 행렬 미분 항등식 참고 표입니다.

<!--en:b4291163-->
- Griewank와 Walther의 [Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation](https://epubs.siam.org/doi/book/10.1137/1.9780898717761) 및 Naumann의 [The Art of Differentiating Computer Programs](https://epubs.siam.org/doi/book/10.1137/1.9781611972078): 순방향 및 역방향 모드, VJP와 JVP, 체크포인팅, 미분 컴파일러에 관한 표준 전문서입니다(:numref:`sec_mdl-matrix-calculus-autodiff`).

<!--en:6eeb657c-->
**강좌 및 튜토리얼**

<!--en:0fa7dd2a-->
- 3Blue1Brown의 [Essence of Calculus](https://www.3blue1brown.com/topics/calculus), MIT OpenCourseWare의 [Single Variable Calculus (18.01SC)](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/) 및 [Multivariable Calculus (18.02SC)](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/).

<!--en:fc48b701-->
- Edelman과 Johnson(MIT OCW)의 [Matrix Calculus for Machine Learning and Beyond (18.S096)](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/), Parr와 Howard의 [The Matrix Calculus You Need For Deep Learning](https://explained.ai/matrix-calculus/), 그리고 Laue, Mitterreiter, Giesen의 [matrixcalculus.org](https://www.matrixcalculus.org/).

<!--en:8c4697b5-->
- Christopher Olah의 [Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/), Baydin 외의 [Automatic Differentiation in Machine Learning: a Survey](https://www.jmlr.org/papers/volume18/17-468/17-468.pdf), JAX 문서의 [The Autodiff Cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html) 및 [Autodidax](https://docs.jax.dev/en/latest/autodidax.html)(:numref:`sec_mdl-matrix-calculus-autodiff`), 그리고 스코어 함수(REINFORCE) 추정량, 경로별 재매개변수화, 제어 변량 분산 감소를 다루는 Mohamed 외의 [Monte Carlo Gradient Estimation in Machine Learning](https://jmlr.org/papers/v21/19-346.html)(:numref:`sec_mdl-expectation-gradients`).

<!--en:9b6632a7-->
[토론](https://d2l.discourse.group/t/36858)
