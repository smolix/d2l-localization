<!--en:f4c72ea5-->
# 행렬 미적분학

<!--en:73790c9f-->
지난 두 절에서는 손실을 스칼라 변수들의 함수로 다루었습니다. :numref:`sec_mdl-multivariable_calculus` 에서는 편도함수들로 이루어진 열벡터로 그레이디언트를 조립했고, :numref:`sec_mdl-chain-rule-graphs` 에서는 노드당 숫자 하나씩을 둔 그래프의 역전파를 통해 그 열벡터를 계산했습니다. 그러나 실제 신경망은 스칼라로 적히지 않습니다. 각 층은 벡터를 벡터로 사상하며 가중치는 행렬을 이룹니다. 벡터나 행렬에 대한 손실의 도함수란 무엇이며, 층 전체에 대해 이를 한꺼번에 어떻게 계산할까요?

<!--en:a9950bb3-->
손으로 직접 풀어 볼 수 있을 만큼 작은 신경망을 보면 무엇이 필요한지 바로 드러납니다. 입력 두 개, ReLU 은닉 유닛 두 개, 출력 하나를 가진 신경망을 살펴봅시다.

<!--en:3d87584d-->
여기서 $\boldsymbol\varphi$ 는 각 원소에 $\max(0,\cdot)$ 을 적용합니다. $\mathbf x=(1,1)$ 에서 사전 활성화값은 $\mathbf W_1\mathbf x+\mathbf b=(3,-2)$ 이므로 두 번째 은닉 유닛은 꺼지고 은닉 벡터는 $(3,0)$, 출력은 $g=6$ 이 됩니다. 훈련 스텝은 이 출력에 관해 세 가지 질문을 던집니다. 첫째, 입력이 작은 $\boldsymbol\delta$ 만큼 움직이면 출력은 $2\delta_1+4\delta_2$ 만큼 변하는데, 이는 열벡터 그레이디언트의 전치인 숫자 두 개짜리 행벡터입니다. 둘째, 가중치 행렬이 $\Delta\mathbf W_1$ 만큼 움직이면 출력은 $2\,\Delta W_{11}+2\,\Delta W_{12}$ 만큼 변하고 두 번째 행을 통해서는 전혀 변하지 않으므로, 행렬에 대한 도함수는 그 자체로 행렬인 $\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$ 가 됩니다. 셋째, 은닉층 $\mathbf x\mapsto\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b)$ 는 벡터를 벡터로 보냅니다. 스칼라 기울기도 그레이디언트 벡터도 이 층의 도함수를 기술하지 못하지만, 출력은 오직 이 층을 통해서만 $\mathbf W_1$ 에 의존합니다.

<!--en:9896c009-->
이러한 도함수들은 손으로 계산할 때 놀라울 만큼 틀리기 쉽습니다. 정사각 가중치 행렬에서 전치 기호 하나를 빠뜨리면 차원은 여전히 들어맞아 아무런 오류도 발생하지 않은 채 훈련만 조용히 빗나갑니다. 행렬 미분 공식집에는 수백 개의 항목이 실려 있지만, 공식을 찾아보는 것만으로는 그러한 실수를 막기 어렵습니다.

<!--en:1fb10f31-->
이 절은 단일 수학적 대상과 단일 원리로 세 질문 모두에 답합니다. 벡터값 사상의 도함수는 그 사상의 최적 선형 근사로 정의되는 행렬인 *야코비 행렬*(Jacobian)입니다. 사상들을 합성하면 야코비 행렬들이 곱해지므로 신경망의 도함수는 층마다 하나씩 놓인 행렬들의 곱이 됩니다. 층이 필요로 하는 모든 그레이디언트(선형 및 이차 형식, 최소제곱법, 행렬 곱, 소프트맥스)는 단 하나의 기법에서 쏟아져 나옵니다. 함수의 일차 변화량을 적고 그 계수로 그레이디언트를 읽어 내는 것입니다. 똑같은 기법이 :numref:`sec_backprop` 에서 쓰인 각 층의 역전파는 물론 :numref:`subsec_softmax_and_derivatives` 의 분류기 그레이디언트 $\mathbf p-\mathbf y$ 도 도출해 줍니다.

<!--en:da468fe6-->
세 가지 결과를 꼭 기억해 두십시오. 야코비 행렬의 곱(:eqref:`eq_mdl-jacobian-product`), 그레이디언트는 언제나 변수와 동일한 형상을 가진다는 규칙, 그리고 행렬 곱의 역방향 규칙(:eqref:`eq_mdl-matmul-vjp`)입니다. 1회독 시 연쇄 법칙의 증명은 건너뛰어도 좋지만, 이후의 모든 내용이 의존하는 미분소 기법(:numref:`subsec_mdl-differential-method`)만은 반드시 읽으십시오.

<!--en:857f9054-->
이 절 전반에서 다음 임포트를 사용합니다.

<!--en:85828374-->
## 야코비 행렬

<!--en:034d0cbc-->
### 최적 선형 근사

<!--en:e8b70472-->
$\mathbf x=(1,1)$ 근방에서 우리 신경망의 은닉층은 아핀 변환이므로 선형 근사가 정확히 일치하여 분석할 오차가 남지 않습니다. 따라서 이번 절과 다음 절에서 관통 예제로 재사용할 휘어진 사상에서 먼저 출발한 뒤, 정의가 자리 잡히면 신경망으로 돌아오겠습니다.

<!--en:57c9a288-->
$\mathbf x_0$ 에서 이 사상의 값은 $\mathbf f(\mathbf x_0)=(0.9794,\ 0.6250)$ 입니다. 두 출력은 각각 두 개의 편도함수를 가집니다: $\partial f_1/\partial x=1$, $\partial f_1/\partial y=\cos y=0.8776$, $\partial f_2/\partial x=x=0.5$, $\partial f_2/\partial y=1$. 출력마다 한 행, 입력마다 한 열을 두어 이 네 숫자를 행렬로 배열합니다.

<!--en:fec0a449-->
$j$ 번째 열은 입력 $j$ 가 움직일 때 두 출력이 어떻게 반응하는지를 기록합니다. 작은 $\boldsymbol\delta$ 에 대해 $\mathbf f(\mathbf x_0+\boldsymbol\delta)\approx\mathbf f(\mathbf x_0)+\mathbf J\boldsymbol\delta$ 이고 다른 어떤 행렬도 $\mathbf f$ 를 이보다 더 가깝게 근사하지 못한다는 의미에서 이 행렬이 곧 $\mathbf x_0$ 에서 $\mathbf f$ 의 도함수입니다.

<!--en:5b6eb18a-->
일변수에서 도함수는 최적 직선 적합 $f(x+\delta)\approx f(x)+f'(x)\,\delta$ 의 기울기입니다. 벡터값 함수로의 일반화도 동일한 국소 근사에 바탕을 둡니다. 다음을 만족하는 행렬 $\mathbf J\in\mathbb R^{m\times n}$ 이 존재할 때 $\mathbf f:\mathbb R^n\to\mathbb R^m$ 이 $\mathbf x$ 에서 *미분 가능*하다고 합니다.

<!--en:d2d1660b-->
이는 선형 모델 $\mathbf f(\mathbf x)+\mathbf J\boldsymbol\delta$ 의 오차를 $\|\boldsymbol\delta\|$ 로 나눈 값이 $\boldsymbol\delta\to\mathbf 0$ 일 때 0으로 수렴함을 뜻합니다. 그러한 행렬은 존재하기만 하면 유일합니다. 이를 *야코비 행렬*(Jacobian) $\mathbf J_{\mathbf f}(\mathbf x)$ 라 부르며, 원소들은 다름 아닌 편도함수들입니다.

<!--en:03a5d172-->
이유를 확인하려면 :eqref:`eq_mdl-jacobian-linearization` 에 섭동 $\boldsymbol\delta=t\,\mathbf e_j$(좌표축 $j$ 방향의 작은 스텝)를 대입하고 $i$ 번째 성분을 들여다보면 됩니다. $t$ 로 나누고 $t\to0$ 을 취하면 처음에 어떤 행렬 $\mathbf J$ 로 시작했든 $(i,j)$ 자리에 $\partial f_i/\partial x_j$ 가 남습니다. 즉 편도함수들이 $\mathbf J$ 의 원소를 채워 주지만, 야코비 행렬을 정의하는 본질은 선형 근사입니다.

<!--en:5c101401-->
편도함수가 존재한다는 사실만으로는 미분 가능성이 보장되지 않습니다. :numref:`subsec_mdl-gradient` 에서 본 $f(0,0)=0$ 인 함수 $f(x,y)=2xy/(x^2+y^2)$ 을 떠올려 봅시다. 원점에서 두 편도함수는 모두 $0$ 이지만 대각선 $x=y$ 위에서는 어디서나 $f$ 가 $1$ 입니다. 유일한 야코비 행렬 후보는 영 행벡터인데 대각선을 따르는 근사 오차가 $\boldsymbol\delta$ 가 아무리 작아도 $1$ 로 유지되므로 $f$ 는 원점에서 야코비 행렬을 갖지 않습니다. 이러한 거동을 배제하려면 편도함수의 연속성이면 충분합니다. 모든 편도함수 $\partial f_i/\partial x_j$ 가 $\mathbf x$ 근방에서 존재하고 $\mathbf x$ 에서 연속이면 $\mathbf f$ 는 $\mathbf x$ 에서 미분 가능합니다 :cite:`Rudin.1976`.

<!--en:d6346454-->
:numref:`fig_mdl-cal-jacobian-ellipse` 에서는 이 정의를 기하학적으로 보여 줍니다. $\mathbf x_0$ 근방에서 사상은 자신의 야코비 행렬처럼 행동합니다. $\mathbf x_0$ 주위의 반지름 $r$ 인 원은 반축 길이가 $\mathbf J$ 의 특잇값에 $r$ 을 곱한 값인 타원 $\mathbf f(\mathbf x_0)+\mathbf J\boldsymbol\delta$($\|\boldsymbol\delta\|=r$) 근처로 사상됩니다(:numref:`sec_mdl-svd-low-rank` 에서 보였듯 임의의 행렬은 단위원을 이러한 반축을 가진 타원으로 보냅니다). 여기서 특잇값은 $1.706$ 과 $0.329$ 이므로 반지름 $0.35$ 인 원은 반축이 $0.60$ 과 $0.12$ 인 타원이 됩니다. 실제 상(image)과 타원 사이의 최대 벌어짐은 $r=0.35$ 에서 $0.061$, $r=0.175$ 에서 $0.015$ 로 반지름을 절반으로 줄이면 오차가 4분의 1로 줄어듭니다.

<!--en:6e36b754-->
![미분 가능한 사상은 국소적으로 그 야코비 행렬과 같습니다. $\mathbf x_0=(0.5,0.5)$ 주위의 반지름 $0.35$, $0.175$ 인 두 원(왼쪽)과 $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ 아래에서의 상(오른쪽 파란색)을 타원 $\mathbf f(\mathbf x_0)+\mathbf J(\mathbf x_0)\boldsymbol\delta$(주황색 점선)와 비교했습니다. 각 타원의 반축은 반지름에 $\mathbf J$ 의 특잇값 $1.71$, $0.33$ 을 곱한 값입니다. 반지름을 반으로 줄이면 실제 상과 타원 사이의 최대 오차가 $0.061$ 에서 $0.015$ 로 줄어들어 $o(\|\boldsymbol\delta\|)$ 나머지항을 보여 줍니다.](../img/mdl-cal-jacobian-ellipse.svg)

<!--en:52fa1559-->
정의는 선형 모델 오차를 $\|\boldsymbol\delta\|$ 로 나눈 비율이 0으로 수렴함을 보장하지만 얼마나 빠른지는 말하지 않습니다. 섭동을 한 번에 10분의 1씩 줄여 가며 그 비율을 관찰해 봅시다.

<!--en:c916787b-->
비율은 $0.09$ 에서 $0.009$, $0.0009$, $0.00009$ 로 떨어집니다. 0으로 수렴하여 정의의 $o(\|\boldsymbol\delta\|)$ 나머지항을 확인해 줍니다. 또한 $\|\boldsymbol\delta\|$ 를 10분의 1로 줄일 때마다 비율도 10분의 1로 떨어진다는 점에 주목하십시오. 이는 오차 자체가 100분의 1로 줄어들어 $O(\|\boldsymbol\delta\|^2)$ 임을 뜻합니다. 정의는 첫 번째 성질만 약속하며, 더 빠른 이차 감쇠는 $\mathbf f$ 가 연속인 이계 도함수를 갖기 때문에 성립합니다.

<!--en:aaee95f0-->
### 그레이디언트, 헤세 행렬, 도함수의 형상

<!--en:99eab6cd-->
:numref:`sec_mdl-multivariable_calculus` 의 그레이디언트와 헤세 행렬은 둘 다 야코비 행렬의 특수 사례입니다. 이 관점으로 바라보면 손으로 수식을 유도할 때마다 마주치는 형상 질문, 즉 도함수가 행벡터인지 열벡터인지, 그리고 행렬에 대한 도함수는 어떻게 배열해야 하는지가 명쾌하게 정리됩니다.

<!--en:3c0fda6b-->
스칼라값 함수 $f:\mathbb R^n\to\mathbb R$($m=1$)에서 야코비 행렬은 단일 행 $\partial f/\partial\mathbf x=[\partial f/\partial x_1,\ldots,\partial f/\partial x_n]$ 이며, :eqref:`eq_mdl-jacobian-linearization` 의 식은 일차 전개 $f(\mathbf x+\boldsymbol\delta)\approx f(\mathbf x)+(\partial f/\partial\mathbf x)\,\boldsymbol\delta$ 가 됩니다. :numref:`sec_mdl-multivariable_calculus` 에서는 그레이디언트를 열벡터로 적었습니다. 둘은 단순히 서로의 전치 관계입니다.

<!--en:a2b3c086-->
이 책에서는 각각의 목적에 맞게 두 표기를 모두 사용합니다. 벡터값 사상의 야코비 행렬은 출력마다 한 행을 둔 $m\times n$ 행렬이어서 아래의 연쇄 법칙이 전치 없이 깔끔하게 합성됩니다. 스칼라의 그레이디언트는 $\mathbf x$ 와 형상이 일치하는 열벡터 $\nabla_{\mathbf x}f$ 이어서 옵티마이저가 직접 뺄셈을 수행할 수 있습니다. 도입부 신경망에서 $\partial g/\partial\mathbf x=(2,\ 4)$ 는 $1\times2$ 야코비 행렬인 반면, $\nabla_{\mathbf x}g=(2,4)^\top$ 은 열벡터 그레이디언트입니다.

<!--en:09191df4-->
행렬 $\mathbf W\in\mathbb R^{p\times q}$ 의 스칼라 함수에는 관례가 하나 더 필요합니다. 그레이디언트 $\nabla_{\mathbf W}f$ 를 $\mathbf W$ 와 형상이 일치하도록 원소가 $\partial f/\partial W_{ij}$ 인 $p\times q$ 행렬로 정의합니다. 그러면 일차 전개는 다음과 같이 적힙니다.

<!--en:6ed0c8ac-->
여기서 내적 $\langle\cdot,\cdot\rangle$ 은 같은 형상의 두 행렬을 원소별로 곱해 모두 더하는 연산으로, 행렬을 길게 편 벡터들의 통상적인 점곱과 같습니다. 말로 풀면 $f$ 의 일차 변화량은 모든 원소에 걸친 '민감도 곱하기 이동량'의 합입니다. 도입부 예제에서 $\nabla_{\mathbf W_1}g$ 는 $2\times2$ 행렬 $\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$ 이고, $\langle\nabla_{\mathbf W_1}g,\Delta\mathbf W_1\rangle=2\,\Delta W_{11}+2\,\Delta W_{12}$ 가 앞서 구한 변화량을 그대로 복원합니다. 이는 이 절의 모든 공식에 적용되는 단일 점검 규칙을 제공합니다. 그레이디언트는 언제나 변수와 동일한 형상을 가집니다. 유도한 그레이디언트의 형상이 변수와 다르다면 전치 기호가 빠진 것입니다.

<!--en:485f2187-->
한 번 더 미분하면 헤세 행렬이 등장합니다. 그레이디언트 장 $\nabla f:\mathbb R^n\to\mathbb R^n$ 자체도 벡터값 사상이며, 그 야코비 행렬이 원소가 $[\mathbf H_f]_{ij}=\partial^2 f/\partial x_i\partial x_j$ 인 이계 편도함수 행렬, 곧 헤세 행렬 $\mathbf H_f$ 입니다. 엄밀히 말하면 $[\mathbf J_{\nabla f}]_{ij}=\partial^2 f/\partial x_j\partial x_i$ 는 두 미분 순서가 반대이지만, 혼합 편도함수가 연속일 때마다(:numref:`sec_mdl-multivariable_calculus` 의 클레로–슈바르츠 정리) 두 값이 일치하고 $\mathbf H_f$ 는 대칭이 됩니다.

<!--en:c2908534-->
## 야코비 행렬의 연쇄 법칙

<!--en:97899d81-->
신경망은 층들의 합성입니다. 스칼라 그래프에서 연쇄 법칙은 입력에서 출력으로 가는 모든 경로에 걸쳐 도함수들의 곱을 합산했습니다(:numref:`subsec_mdl-chain-rule-paths`). 층들이 벡터값 사상이 되면 그 경로 합이 곧 행렬 곱으로 바뀝니다.

<!--en:98da1538-->
### 행렬 곱으로서의 합성

<!--en:58801f19-->
**명제 (연쇄 법칙).** *$\mathbf f:\mathbb R^n\to\mathbb R^p$ 가 $\mathbf x$ 에서 미분 가능하고 $\mathbf g:\mathbb R^p\to\mathbb R^m$ 이 $\mathbf f(\mathbf x)$ 에서 미분 가능하면, $\mathbf g\circ\mathbf f$ 는 $\mathbf x$ 에서 미분 가능하며 다음이 성립한다.*

<!--en:70d285b2-->
**증명.** $\mathbf y=\mathbf f(\mathbf x)$, $\mathbf A=\mathbf
J_{\mathbf f}(\mathbf x)$, $\mathbf B=\mathbf J_{\mathbf g}(\mathbf y)$ 로 적읍시다. 아이디어는 단순히 $\mathbf f$ 의 선형 모델을 $\mathbf g$ 의 선형 모델에 대입하는 것입니다. :eqref:`eq_mdl-jacobian-linearization` 에 의해 $\mathbf f(\mathbf x+\boldsymbol\delta)=\mathbf y+\mathbf A\boldsymbol\delta
+o(\|\boldsymbol\delta\|)$ 입니다. 그 변위를 $\boldsymbol\eta=\mathbf A\boldsymbol\delta+o(\|\boldsymbol\delta\|)$ 라 부르고 $\mathbf g$ 에 넘기면 다음을 얻습니다.

<!--en:f9e388d4-->
두 번째 등호는 두 가지 사실에 바탕을 둡니다. 첫째, $o(\|\boldsymbol\delta\|)$ 나머지항에 고정된 행렬 $\mathbf B$ 를 곱해도 여전히 $o(\|\boldsymbol\delta\|)$ 로 남습니다. 둘째, $\|\boldsymbol\eta\|\le\|\mathbf A\|\,\|\boldsymbol\delta\|+o(\|\boldsymbol\delta\|)$ 가 $\|\boldsymbol\delta\|$ 의 상수배로 묶이므로 $\mathbf g$ 에서 나온 나머지항 $o(\|\boldsymbol\eta\|)$ 역시 $o(\|\boldsymbol\delta\|)$ 가 됩니다. 순전히 대수적이지 않은 단계는 이것 하나뿐입니다. 따라서 $\boldsymbol\delta$ 의 계수는 :eqref:`eq_mdl-jacobian-linearization` 의 조건을 만족하는 행렬이며, 유일성에 의해 합성 사상의 야코비 행렬 $\mathbf J_{\mathbf g\circ\mathbf f}=\mathbf B\mathbf A$ 가 됩니다. $\blacksquare$

<!--en:45fafdb2-->
행렬 곱의 원소 하나를 들여다보면 스칼라 경로 합이 그대로 복원됩니다. $[\mathbf B\mathbf A]_{ik}=\sum_j (\partial g_i/\partial y_j)(\partial f_j/\partial x_k)$ 는 모든 중간 변수 $y_j$ 에 걸쳐 $x_k$ 에서 $g_i$ 로 가는 각 경로의 도함수 곱을 합산합니다.

<!--en:8b504874-->
### 신경망의 야코비 행렬

<!--en:68938a3f-->
도입부의 신경망으로 돌아가 이를 세 사상의 합성으로 바라봅시다. 아핀 변환 $\mathbf a=\mathbf W_1\mathbf x+\mathbf b$, ReLU 활성화 $\mathbf h=\boldsymbol\varphi(\mathbf a)$, 그리고 선형 출력 $g=\mathbf w_2^\top\mathbf h$ 입니다. 첫 번째 사상은 이미 아핀 변환이므로 야코비 행렬이 $\mathbf W_1$ 이며 편향은 기울기를 바꾸지 않고 함숫값만 이동시킵니다. ReLU는 각 원소에 독립적으로 작용하여 $a_i>0$ 인 곳에서는 기울기 $1$, $a_i<0$ 인 곳에서는 기울기 $0$ 을 가지므로 야코비 행렬은 이 기울기들의 *마스크*(mask) $\mathbf m$ 으로 만든 대각 행렬 $\operatorname{diag}(\mathbf m)$ 입니다. 마지막으로 출력 사상의 야코비 행렬은 $\mathbf w_2^\top$ 입니다. $\mathbf a=(3,-2)$, $\mathbf m=(1,0)$ 인 $\mathbf x=(1,1)$ 에서 연쇄 법칙은 세 인자를 곱합니다.

<!--en:1ead6a0f-->
마스크가 $\mathbf w_2^\top$ 의 두 번째 원소를 0으로 지워 버리므로 $\mathbf W_1$ 의 두 번째 행은 결코 출력에 닿지 못합니다. 비활성 유닛의 가중치는 도함수에 아무런 기여도 하지 않습니다(:numref:`fig_mdl-cal-relu-net-jacobian`). 결과 행벡터 $(2,4)$ 는 도입부에서 본 변화량 $2\delta_1+4\delta_2$ 와 일치합니다. 다른 입력에서는 마스크가 바뀌고 야코비 행렬도 함께 바뀝니다. 예컨대 $\mathbf x=(2,-3)$ 에서는 사전 활성화값이 $(-4,5)$ 가 되어 마스크가 $(0,1)$ 로 뒤집히고 $\mathbf J_g=(0,\ -1)\,\mathbf W_1=(-3,\ 1)$ 이 됩니다. ReLU는 구간별 선형이므로 마스크가 바뀌지 않을 만큼 작은 스텝에 대해서는 각 축 방향 유한 차분이 이 원소들을 오차 없이 정확히 재현합니다(:exref:`ex_mdl-matrix-calculus-relu-jacobian`).

<!--en:e51639d5-->
![$\mathbf x=(1,1)$ 에서 2-2-1 ReLU 신경망의 야코비 행렬은 세 행렬의 곱입니다. 두 번째 유닛의 사전 활성화값이 $-2$ 이므로 마스크 원소가 $0$ 이 되어 $\mathbf W_1$ 의 두 번째 행은 출력에 도달하지 못합니다: $\mathbf J_g=\mathbf w_2^\top\operatorname{diag}(1,0)\,\mathbf W_1=(2,\ 4)$.](../img/mdl-cal-relu-net-jacobian.svg)

<!--en:20bd6e44-->
모든 다층 퍼셉트론은 똑같은 두 종류의 인자로 조립됩니다. 밀집층 $\mathbf x\mapsto\mathbf W\mathbf x$ 의 야코비 행렬은 $\mathbf W$ 입니다. 원소별 활성화 $\boldsymbol\varphi(\mathbf x)=(\varphi(x_1),\ldots,\varphi(x_n))$ 은 서로 다른 좌표들을 결합하지 않으므로 야코비 행렬이 대각 행렬이 됩니다: $\mathbf J_{\boldsymbol\varphi}(\mathbf x)=\operatorname{diag}\bigl(\varphi'(x_1),\ldots,\varphi'(x_n)\bigr)$. 이는 모든 $x_i$ 에서 $\varphi$ 가 미분 가능하다고 가정한 것이며, ReLU는 $0$ 에서 도함수가 없어 프레임워크가 관례로 정한 고정값을 공급합니다(:numref:`sec_mdl-tangent-fails`). 깊이 $K$ 인 신경망은 합성 $\mathbf f=\mathbf f_K\circ\cdots\circ\mathbf f_1$ 이며, :eqref:`eq_mdl-jacobian-chain` 의 법칙을 반복 적용하면 도함수가 단일 행렬 곱으로 바뀝니다.

<!--en:407c25d6-->
이때 각 인자는 자기 층의 입력에서 평가됩니다. 밀집 층과 활성화가 번갈아 나오면 이는 가중치 행렬들과 대각 행렬들이 교차 배치된 $\mathbf J=\operatorname{diag}(\boldsymbol\varphi_K')\,\mathbf W_K\cdots
\operatorname{diag}(\boldsymbol\varphi_1')\,\mathbf W_1$ 형태가 됩니다. 벡터에 대각 행렬을 곱하는 일은 단순히 각 원소를 스케일링할 뿐이므로 각 활성화 인자는 $O(n^2)$ 이 아니라 $O(n)$ 연산만 듭니다.

<!--en:d9a0f71e-->
이제 이 절 뒤쪽에서도 재사용할 2-2-1 신경망을 코드로 정의하고, 행렬 곱 $\mathbf w_2^\top\operatorname{diag}(\mathbf m)\mathbf W_1$ 을 자동 미분이 반환하는 그레이디언트와 비교해 봅시다.

<!--en:d7a68f3f-->
예상대로 두 줄 모두 $(2,4)$ 를 출력합니다.

<!--en:2baa70c8-->
곱 공식(:eqref:`eq_mdl-jacobian-product`)은 깊은 신경망을 통과하면서 도함수가 얼마나 커지거나 작아질 수 있는지도 말해 줍니다. 활성화 함수를 무시하고 매 스텝 같은 가중치 행렬을 적용하는 순환 신경망처럼 모든 인자가 동일한 행렬 $\mathbf W$ 이면 곱은 $\mathbf W^K$ 로 단순해집니다. 대각화 가능 행렬 $\mathbf W=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$ 에 대해 $\mathbf W^K=\mathbf V\boldsymbol\Lambda^K\mathbf V^{-1}$ 이므로, 큰 $K$ 에서 노름은 최대 절댓값 고윳값 $\lambda_{\max}$ 에 대해 $|\lambda_{\max}|^K$ 처럼 커지거나 줄어듭니다. $0.9^{50}\approx0.005$ 인 반면 $1.1^{50}\approx117$ 입니다. 이 지수적 스케일링이 심층 신경망과 순환 신경망의 그레이디언트 소실 및 폭주 문제입니다(:numref:`sec_numerical_stability`, :numref:`sec_bptt`). 단, $|\lambda_{\max}|^K$ 는 장기 점근 비율만 기술한다는 점을 명심하십시오. $\mathbf V$ 의 고유벡터들이 직교에서 멀면 곱이 결국 감쇠하기 전까지 여러 스텝 동안 일시적으로 크게 증폭될 수 있으며(:numref:`subsec_mdl-transient-growth`), 서로 다른 인자들의 곱은 고윳값이 아니라 특잇값에 지배됩니다(:numref:`subsec_mdl-jacobian-products`).

<!--en:9b2e77ec-->
하지만 훈련 관점에서 :eqref:`eq_mdl-jacobian-product` 에 있는 중요한 한계에 주목하십시오. 이 식은 *입력*에 대한 도함수만 알려 줍니다. 가중치 행렬 $\mathbf W_k$ 는 변수가 아니라 고정된 인자로 등장하므로 가중치가 바뀔 때 출력이 어떻게 변하는지는 아직 말해 주지 않습니다. 가중치 그레이디언트를 구하려면 층마다 규칙 하나가 더 필요하며, :numref:`subsec_mdl-layer-vjp` 에서 이를 유도해 똑같은 신경망에 적용합니다.

<!--en:79443745-->
### 곱셈 순서

<!--en:a3fdaf4e-->
행렬 곱셈은 결합법칙을 만족하므로 :eqref:`eq_mdl-jacobian-product` 의 곱에 어떤 순서로 괄호를 묶더라도 정확히 같은 행렬을 얻습니다. 하지만 괄호 묶기 순서에 따라 계산 비용은 신경망 폭에 비례하는 배율만큼 엄청나게 달라집니다. 훈련에서 필요한 것은 스칼라 손실 $\ell$ 의 그레이디언트이므로 사슬의 맨 왼쪽은 행벡터, 즉 마지막 층 출력 $\mathbf h_K$ 에 대한 손실의 $1\times h$ 야코비 행렬 $\mathbf u^\top=\partial\ell/\partial\mathbf h_K$ 로 시작합니다. 왼쪽에서부터 곱해 나가면 모든 중간 결과가 행벡터로 유지되어 매 스텝이 행렬-벡터 곱이 됩니다. 반대로 오른쪽에서부터 곱해 오면 마지막에 행벡터를 만날 때까지 줄곧 값비싼 행렬-행렬 곱을 만들어야 합니다. 저렴한 순서는 매 스텝을 행렬-벡터 곱으로 유지하는 순서입니다.

<!--en:4106138b-->
간단히 연산 횟수를 세어 보면 격차가 실감 납니다. $p\times q$ 행렬과 $q\times r$ 행렬의 곱에 $pqr$ 회의 곱셈이 든다는 점을 상기하고, $h=n=1000$ 일 때 형상이 각각 $1\times h$, $h\times h$, $h\times h$, $h\times n$ 인 $\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$ 을 생각해 봅시다. 왼쪽에서부터 곱하면 세 번의 행렬-벡터 곱으로 총 $h^2+h^2+hn=3\times10^6$ 회의 곱셈이 듭니다. 오른쪽에서부터 곱하면 $\mathbf J_2\mathbf J_1$ 과 이어진 $\mathbf J_3(\mathbf J_2\mathbf J_1)$ 형성에 각각 $h^2n=10^9$ 회가 들고 마지막 $\mathbf u^\top$ 과의 곱에 $hn=10^6$ 회가 더해져 총 $2.001\times10^9$ 회가 됩니다. 300만 대 20억은 약 $670$ 배, 즉 $2h/3$ 배의 차이입니다(:numref:`fig_mdl-cal-jacobian-chain-order`).

<!--en:c504c6ba-->
![$h=n=1000$ 인 $\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$ 의 두 곱셈 순서. 왼쪽에서부터 곱하면 모든 중간 결과가 $1\times h$ 행벡터여서 매 단계가 행렬-벡터 곱이 되며 총 $3\times10^6$ 회 곱셈이 듭니다. 오른쪽에서부터 곱하면 처음 두 단계가 각각 $10^9$ 회 곱셈이 드는 행렬-행렬 곱이 됩니다. 깊이가 아니라 형상이 비용을 결정합니다.](../img/mdl-cal-jacobian-chain-order.svg)

<!--en:c4f1a8a7-->
이 두 순서는 신경망을 가로지르는 두 방향에 대응합니다. 왼쪽에서부터 곱하는 순서는 층당 행렬-벡터 곱 한 번의 비용으로 출력의 민감도를 층들을 거슬러 역방향으로 전파합니다. 오른쪽에서부터 곱하는 순서는 사슬의 오른쪽 끝에 열벡터 $\mathbf v$ 가 서 있을 때 저렴한 순서로, 단일 입력 방향을 순방향으로 전파해 $\mathbf J\mathbf v$ 를 산출합니다. 이 두 순서를 자동화하는 알고리즘을 각각 역방향 모드와 순방향 모드 자동 미분이라 부릅니다(:numref:`sec_mdl-matrix-calculus-autodiff`).

<!--en:38e2c0b9-->
위 계산은 모든 층의 폭이 같다고 가정했습니다. 인자들의 형상이 들쭉날쭉할 때는 양 끝에서 한쪽으로만 미는 두 순서 중 어느 쪽도 최적이 아닐 수 있습니다. 일렬 사슬에서는 동적 계획법으로 가장 저렴한 괄호 묶기를 찾을 수 있지만(:exref:`ex_mdl-matrix-calculus-chain-order`), 일반적인 계산 그래프에서 이 문제는 NP-완전(NP-complete)입니다 :cite:`Naumann.2008`.

<!--en:0029658b-->
## 벡터와 행렬에 대한 도함수

<!--en:3de79ba0-->
층 하나를 훈련하려면 입력, 가중치, 편향 등 벡터와 행렬을 가리지 않고 스칼라 손실의 그레이디언트를 구해야 합니다. 이 절에서는 각각의 결과를 변수의 형상 그대로 자동 반환해 주는 단 하나의 기법으로 필요한 모든 그레이디언트를 유도합니다.

<!--en:43032a0d-->
### 미분소 기법

<!--en:0fef6d9f-->
변수의 작은 섭동을 $d\mathbf x$ 로 적고, 그에 따른 $f$ 의 변화량 중 $d\mathbf x$ 에 대해 선형인 부분을 $df$ 로 적읍시다. 이는 단순히 :eqref:`eq_mdl-jacobian-linearization` 에서 $\boldsymbol\delta$ 의 이름만 $d\mathbf x$ 로 바꾼 $\mathbf J\boldsymbol\delta$ 항입니다. :eqref:`eq_mdl-jacobian-linearization` 및 :eqref:`eq_mdl-matrix-gradient` 에 의해 이 선형 부분은 그레이디언트와의 내적으로 표현됩니다.

<!--en:039cd052-->
이는 벡터 변수($\langle\mathbf a,\mathbf b\rangle=\mathbf a^\top\mathbf b$)와 행렬 변수 모두에 똑같이 성립합니다. :eqref:`eq_mdl-differential-rule` 의 관계는 두 방향으로 읽을 수 있습니다. 그레이디언트가 주어지면 섭동에 $f$ 가 어떻게 반응하는지 알려 줍니다. 반대로 $f$ 가 주어지면 그레이디언트를 구하는 직접적인 조리법이 됩니다. 통상적인 미분 규칙으로 $df$ 를 계산하고 $\langle\mathbf M,\,d\mathbf x\rangle$ 꼴로 정리한 뒤 $\nabla f=\mathbf M$ 을 읽어 내는 것입니다. $d\mathbf x$ 의 선형 함수는 오직 유일한 $\mathbf M$ 에 대해서만 $\langle\mathbf M,d\mathbf x\rangle$ 꼴로 적힐 수 있으므로 이 판독에는 모호함이 전혀 없습니다. $(i,j)$ 자리만 $1$ 이고 나머지가 0인 행렬을 $d\mathbf x$ 에 대입하면 $M_{ij}$ 가 고스란히 분리되기 때문입니다.

<!--en:d7cf8408-->
$df$ 를 계산하는 데는 익숙한 규칙 네 개면 충분합니다. 첫째, 미분소(differential)는 선형입니다. 둘째, $(\mathbf A+d\mathbf A)(\mathbf B+d\mathbf B)$ 를 전개하면 $\mathbf A\mathbf B+d\mathbf A\,\mathbf B+\mathbf A\,d\mathbf B$ 와 이차항 $d\mathbf A\,d\mathbf B$ 만큼만 차이 나므로 곱 법칙 $d(\mathbf A\mathbf B)=d\mathbf A\,\mathbf B+\mathbf A\,d\mathbf B$ 를 따릅니다. 셋째, 전치와 교환되어 $d(\mathbf A^\top)=(d\mathbf A)^\top$ 이 성립합니다. 넷째, 원소마다 적용되는 스칼라 함수는 각 원소에서 스칼라 연쇄 법칙을 따라 $d\varphi(\mathbf X)=\varphi'(\mathbf X)\odot d\mathbf X$ 가 되며, 여기서 $\odot$ 은 원소별 곱셈을 나타냅니다.

<!--en:4c3fabeb-->
$df$ 를 $\langle\mathbf M,d\mathbf x\rangle$ 꼴로 정리하려면 도구가 딱 하나 더 필요합니다. *이동 규칙*(move rule)은 $d\mathbf x$ 옆에 서 있는 인자를 내적의 반대편으로 넘겨 줍니다.

<!--en:61e38222-->
이는 대각합의 순환 성질 $\operatorname{tr}(\mathbf X\mathbf Y)=\operatorname{tr}(\mathbf Y\mathbf X)$ 로부터 곧바로 따라 나옵니다: $\operatorname{tr}(\mathbf A^\top\mathbf B\mathbf C)=\operatorname{tr}\bigl((\mathbf B^\top\mathbf A)^\top\mathbf C\bigr)
=\operatorname{tr}(\mathbf C\mathbf A^\top\mathbf B)=\operatorname{tr}\bigl((\mathbf A\mathbf C^\top)^\top\mathbf B\bigr)$. 말로 풀면 변수 왼쪽에 있던 인자는 전치되어 반대편 왼쪽으로 넘어가고, 변수 오른쪽에 있던 인자는 전치되어 반대편 오른쪽으로 넘어갑니다. 원소별 인자는 양변이 모두 $\sum_{ij}A_{ij}B_{ij}C_{ij}$ 와 같으므로 그대로 넘어갑니다: $\langle\mathbf A,\mathbf B\odot\mathbf C\rangle=\langle\mathbf A\odot\mathbf B,\mathbf C\rangle$.

<!--en:e93aad74-->
가장 단순한 두 사례는 각각 한 줄이면 끝납니다. 선형 형식에서는 $d(\mathbf a^\top\mathbf x)=\mathbf a^\top d\mathbf x=\langle\mathbf a,d\mathbf x\rangle$ 이므로 $\nabla_{\mathbf x}\,\mathbf a^\top\mathbf x=\mathbf a$ 입니다. 이차 형식에서는 곱 법칙이 두 개의 $\mathbf x$ 에 차례로 작용합니다.

<!--en:5ebf0cf9-->
두 번째 등호에서는 $1\times1$ 행렬을 전치했습니다. $d\mathbf x^\top\mathbf A\mathbf x$ 는 스칼라이므로 자기 자신의 전치인 $\mathbf x^\top\mathbf A^\top d\mathbf x$ 와 같기 때문입니다. 계수를 읽어 내면 $\nabla_{\mathbf x}\,\mathbf x^\top\mathbf A\mathbf x=(\mathbf A+\mathbf A^\top)\mathbf x$ 를 얻으며, $\mathbf A$ 가 대칭일 때는 $2\mathbf A\mathbf x$ 로 단순해집니다.

<!--en:259581d6-->
성분 첨자를 풀어 쓰는 것도 두 번째 경로를 제공합니다. 원소별로 미분하면 동일한 도함수가 $\partial\bigl(\sum_{ij}x_iA_{ij}x_j\bigr)/\partial x_k=\sum_jA_{kj}x_j+\sum_ix_iA_{ik}$ 가 되어 $(\mathbf A+\mathbf A^\top)\mathbf x$ 의 $k$ 번째 원소를 복원합니다. 첨자 유도는 식이 길어지지만 전치 여부에 한 점 의심도 남기지 않으며, :numref:`sec_backprop` 에서는 이 방식으로 행렬 곱 규칙을 유도합니다.

<!--en:a9834374-->
임의의 행렬 항등식을 빠르게 검산하는 방법은 모든 행렬을 $1\times1$ 로 두어 익숙한 스칼라 공식으로 환원되는지 보는 것입니다. 이차 형식 그레이디언트는 $\frac{d}{dx}(ax^2)=2ax=(a+a)x$ 이므로 이 점검을 통과합니다. 이 *$1\times1$ 점검*은 잘못된 계수나 누락된 항을 믿음직하게 잡아내지만, $1\times1$ 행렬은 교환법칙이 성립하고 자기 자신의 전치와 같으므로 전치 오류와 인자 순서 오류에는 눈이 멀어 있습니다. 형상 규칙이 대부분의 전치 오류를 잡아 주지만, 아쉽게도 인자가 정사각 행렬일 때는—이 절 서두에서 경고했던 바로 그 함정—잡아내지 못합니다. 정사각 인자에 대해서는 오직 수치 점검만이 실수를 잡아냅니다. $\mathbf A=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$, $\mathbf x=(1,2)$ 를 택해 봅시다. 그러면 $\mathbf x^\top\mathbf A\mathbf x=x_1x_2$ 이고 실제 그레이디언트 $(x_2,x_1)=(2,1)$ 은 $(\mathbf A+\mathbf A^\top)\mathbf x$ 와 같습니다. 스칼라 공식 $2ax$ 에 끌려 세운 순진한 추측 $2\mathbf A\mathbf x=(4,0)$ 은 $1\times1$ 점검도 통과하고 형상도 맞지만 틀린 답입니다.

<!--en:67c6a4bd-->
미분소 기법은 추가 노력 없이 행렬 변수도 똑같이 처리합니다. 잔차가 $\mathbf r=\mathbf W\mathbf x-\mathbf y$ 인 최소제곱 손실 $\ell=\|\mathbf W\mathbf x-\mathbf y\|^2$ 에서 $\mathbf W$ 를 변화시키면 $d\mathbf r=d\mathbf W\,\mathbf x$ 이고, 이동 규칙이 $\mathbf x$ 를 반대편으로 넘깁니다: $d\ell=2\mathbf r^\top d\mathbf r=\langle 2\mathbf r,\ d\mathbf W\,\mathbf x\rangle
=\langle2\mathbf r\mathbf x^\top,\ d\mathbf W\rangle$. 따라서 다음을 얻습니다.

<!--en:714d5ea5-->
이는 잔차와 입력의 랭크-1 외적으로, 자동으로 $\mathbf W$ 의 형상을 갖춥니다. 대신 $\mathbf x$ 가 변할 때는 $d\mathbf r=\mathbf W\,d\mathbf x$ 이므로 $\nabla_{\mathbf x}\ell=2\mathbf W^\top\mathbf r$ 이 됩니다. 두 경우 모두 그레이디언트는 잔차의 두 배에 변수와 곱해지던 인자의 전치를 곱한 형태입니다.

<!--en:8706aec4-->
### 층의 역방향 규칙

<!--en:fa1d68a4-->
신경망 내부에서 층 $\mathbf Y=\mathbf F(\mathbf X)$ 는 스칼라 손실 $\ell$ 로 끝나는 긴 계산의 한 단계입니다. 전체 야코비 행렬을 직접 만드는 일은 상상조차 할 수 없습니다. $1000\times1000$ 가중치 행렬을 예제 $1000$ 개짜리 미니배치에 적용하면 $10^6$ 개 가중치로부터 $10^6$ 개 출력이 나오므로 가중치에 대한 출력의 야코비 행렬은 $10^{12}$ 개의 원소를 갖게 됩니다. 다행히 역전파는 그보다 훨씬 적은 정보만 요구합니다. 층이 해야 할 일은 출력에 대한 손실의 그레이디언트를 입력과 가중치에 대한 그레이디언트로 바꾸어 주는 것뿐입니다. :numref:`subsec_mdl-backpropagation` 의 표기를 따라 $\mathbf Y$ 의 수반값을 $\bar{\mathbf Y}=\nabla_{\mathbf Y}\ell$ 로 적겠습니다. 이제 수반값은 $\mathbf Y$ 와 같은 형상의 행렬로서 $\mathbf Y$ 의 각 원소에 대한 손실의 전도함수를 담습니다.

<!--en:04dfef0b-->
**명제 (층의 역방향 규칙).** *$\mathbf Y=\mathbf F(\mathbf X)$ 가 $\mathbf X$ 에서 미분 가능하고 $\ell$ 이 $\mathbf Y$ 의 미분 가능한 스칼라 함수라 하자. 그러면 합성 함수 $\ell(\mathbf F(\mathbf X))$ 의 수반값 $\bar{\mathbf X}$ 는 다음을 만족하는 유일한 행렬이다.*

<!--en:601c1b10-->
*여기서 $d\mathbf Y$ 는 $d\mathbf X$ 가 유발한 $\mathbf F$ 의 일차 변화량이다.*

<!--en:4c2f99ea-->
**증명.** 행렬을 길게 편 벡터로 보아 연쇄 법칙(:eqref:`eq_mdl-jacobian-chain`)을 적용하면 합성 함수의 선형 부분은 $\mathbf F$ 의 선형 부분에 $\ell$ 의 선형 부분을 적용한 것과 같습니다: $d\ell=\langle\bar{\mathbf Y},d\mathbf Y\rangle$. $d\mathbf Y$ 가 $d\mathbf X$ 에 대해 선형이므로 $d\ell$ 역시 선형이며, 따라서 유일한 행렬 $\mathbf M$ 에 대해 $\langle\mathbf M,d\mathbf X\rangle$ 으로 적을 수 있습니다. :eqref:`eq_mdl-differential-rule` 에 의해 $\mathbf M=\bar{\mathbf X}$ 입니다. $\blacksquare$

<!--en:cafb61c0-->
실제로 이 명제를 적용하는 일은 이동 규칙을 적용하는 것으로 귀결됩니다. $d\mathbf y=\mathbf J\,d\mathbf x$ 인 벡터 층에서는 $\langle\bar{\mathbf y},\mathbf J\,d\mathbf x\rangle=\langle\mathbf J^\top\bar{\mathbf y},d\mathbf x\rangle$ 이므로 $\bar{\mathbf x}=\mathbf J^\top\bar{\mathbf y}$ 가 됩니다. 즉 층의 역방향 규칙은 단순히 층 선형화의 전치입니다. 선형 변환의 전치를 수반 연산자(adjoint)라고도 부르는데 수반값이라는 이름도 바로 여기서 유래했습니다. 이를 $\bar{\mathbf x}^\top=\bar{\mathbf y}^\top\mathbf J$ 로 쓰면 :eqref:`eq_mdl-jacobian-product` 의 왼쪽에서 오른쪽으로 곱하는 순서의 한 단계와 정확히 같습니다. 행벡터와 야코비 행렬의 곱을 *벡터–야코비 곱*(vector–Jacobian product, VJP)이라 부르며, 이 명제 덕분에 야코비 행렬을 직접 만들지 않고도 행렬 변수에 대해 VJP를 계산할 수 있습니다.

<!--en:0eaf380a-->
딥러닝에서 가장 빈번하게 등장하는 도함수는 단연 행렬 곱의 도함수입니다. 미니배치를 처리하느냐 단일 벡터를 처리하느냐에 따라 가중치가 데이터의 오른쪽이나 왼쪽에 서므로 두 배열을 함께 유도해 봅시다. 행마다 예제 하나를 둔 미니배치 $\mathbf X\in\mathbb R^{n\times d}$(본문 전체의 관례)에 가중치 행렬 $\mathbf W\in\mathbb R^{d\times q}$ 를 곱해 $\mathbf Y=\mathbf X\mathbf W$ 를 만듭니다. 곱 법칙은 $d\mathbf Y=d\mathbf X\,\mathbf W+\mathbf X\,d\mathbf W$ 를 주고, 이동 규칙이 내적을 변수별로 하나씩 쪼갭니다: $\langle\bar{\mathbf Y},d\mathbf X\,\mathbf W\rangle+\langle\bar{\mathbf Y},\mathbf X\,d\mathbf W\rangle
=\langle\bar{\mathbf Y}\mathbf W^\top,d\mathbf X\rangle+\langle\mathbf X^\top\bar{\mathbf Y},d\mathbf W\rangle$. 두 계수를 읽어 내면 다음을 얻습니다.

<!--en:7b52796b-->
열벡터로 적은 단일 예제 $\mathbf y=\mathbf W\mathbf x$ 에 대해서도 완전히 동일한 계산이 다음 결과를 냅니다.

<!--en:77b78cc0-->
이는 :eqref:`eq_mdl-lstsq-grad` 의 패턴과 정확히 일치합니다. 즉 가중치 그레이디언트는 출력 수반값과 입력의 외적입니다. 두 배열은 단순히 서로 전치 관계일 뿐입니다. $\mathbf x_i^\top$ 과 $\bar{\mathbf y}_i^\top$ 을 각각 $\mathbf X$ 와 $\bar{\mathbf Y}$ 의 행이라 하면 미니배치 공식 $\mathbf X^\top\bar{\mathbf Y}=\sum_i\mathbf x_i\bar{\mathbf y}_i^\top$ 은 예제마다 하나씩 그러한 외적을 합산합니다.

<!--en:7309c379-->
따라서 선형 층의 역전파는 각각 순전파 행렬 곱과 크기가 같은 두 번의 행렬 곱으로 이루어집니다. 순전파에 $ndq$ 회 곱셈이 들면 역전파에는 $2ndq$ 회가 듭니다. 형상을 점검해 보면 두 전치 모두 확인됩니다. $\bar{\mathbf Y}\mathbf W^\top$ 은 $\mathbf X$ 와 같은 $n\times d$ 이고, $\mathbf X^\top\bar{\mathbf Y}$ 는 $\mathbf W$ 와 같은 $d\times q$ 입니다. 역행렬, 행렬식, 행렬 분해 같은 더 정교한 행렬 연산의 역방향 규칙들도 완전히 똑같은 기법으로 유도됩니다 :cite:`Giles.2008b`.

<!--en:b65c8f43-->
두 가지 층을 더하면 다층 퍼셉트론이 완성됩니다. 원소별 활성화 $\mathbf Y=\boldsymbol\varphi(\mathbf X)$ 는 $d\mathbf Y=\varphi'(\mathbf X)\odot d\mathbf X$ 이므로 내적 너머로 $\varphi'(\mathbf X)$ 를 옮기면 $\bar{\mathbf X}=\varphi'(\mathbf X)\odot\bar{\mathbf Y}$ 가 됩니다. 앞서 본 대각 야코비 행렬이 마스크로서 직접 적용된 형태입니다. 편향 덧셈 $\mathbf y=\mathbf z+\mathbf b$ 는 $d\mathbf y=d\mathbf b$ 이므로 $\bar{\mathbf b}=\bar{\mathbf y}$ 입니다. 미니배치에서는 $\mathbf Z=\mathbf X\mathbf W+\mathbf 1\mathbf b^\top$ 을 통해 편향이 행마다 브로드캐스팅되는데, 이 역시 또 하나의 행렬 곱이어서 모든 예제에 걸쳐 수반값을 합산하는 $\bar{\mathbf b}=\bar{\mathbf Z}^\top\mathbf 1$ 을 줍니다. 이 세 가지 국소 규칙이 :numref:`sec_backprop` 에서 다층 퍼셉트론의 전체 역전파를 조립하는 기본 블록입니다.

<!--en:416a7444-->
이 규칙들로 도입부의 가중치 그레이디언트 행렬도 직접 유도할 수 있습니다. $\mathbf x=(1,1)$ 에서 $\bar g=1$ 로부터 한 층씩 거슬러 :numref:`fig_mdl-cal-relu-net-jacobian` 의 신경망을 역방향으로 실행하면 다음과 같습니다.

<!--en:039dbbd0-->
1. 출력 $g=\mathbf w_2^\top\mathbf h$ 에서 $\bar{\mathbf h}=\mathbf w_2=(2,-1)$ 및 $\bar{\mathbf w}_2=\mathbf h=(3,0)$ 을 얻습니다.

<!--en:f0ee916a-->
2. ReLU에서 $\bar{\mathbf a}=\mathbf m\odot\bar{\mathbf h}=(2,0)$ 을 얻고, 편향에서 $\bar{\mathbf b}=\bar{\mathbf a}=(2,0)$ 을 얻습니다.

<!--en:032d0326-->
3. 아핀 사상 $\mathbf a=\mathbf W_1\mathbf x+\mathbf b$ 에서 $\bar{\mathbf W}_1=\bar{\mathbf a}\,\mathbf x^\top=\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$ 및 $\bar{\mathbf x}=\mathbf W_1^\top\bar{\mathbf a}=(2,4)$ 를 얻습니다.

<!--en:f6f4346c-->
$\bar{\mathbf x}$ 는 앞서 구한 야코비 행 $(2,4)$ 의 전치이고, $\bar{\mathbf W}_1$ 은 도입부에서 가중치를 직접 건드려 얻었던 바로 그 행렬임에 주목하십시오. 코드에서 $\mathbf W_1$, $\mathbf b$, $\mathbf w_2$ 에 대해 `g`를 미분하면 세 배열이 모두 확인됩니다.

<!--en:c07086a7-->
0이 어디에 놓이는지도 눈여겨볼 만합니다. 비활성 은닉 유닛은 세 곳에 0을 남깁니다. $\bar{\mathbf W}_1$ 의 영 행, $\bar{\mathbf b}$ 의 0, 그리고 ($w_{2,2}$ 에 곱해지는 출력이 $h_2=0$ 이기 때문에 생기는) $\bar{\mathbf w}_2$ 의 0입니다. 이 입력에 대한 훈련 스텝은 해당 유닛의 네 매개변수를 전부 손대지 않은 채 남겨 둡니다.

<!--en:ab481cff-->
정사각 인자에서 잘못 놓인 전치를 잡아내는 수치 시험이 아직 남아 있습니다. 실패할 수 없는 시험은 아무것도 증명하지 못하므로 실수를 반드시 들추어내도록 설계합시다. 아래의 모든 인자는 무작위 정사각(따라서 비대칭) 행렬이며, 각각의 올바른 규칙 옆에 같은 형상의 그럴듯한 오답 추측을 나란히 출력합니다. 이차 형식과 행렬 곱을 모두 시험합니다. 행렬 곱에서는 무작위 $\bar{\mathbf Y}$ 에 대해 스칼라 $\langle\bar{\mathbf Y},\mathbf X\mathbf W\rangle$ 을 미분하며, 역방향 규칙 명제에 의해 $\mathbf X$ 와 $\mathbf W$ 에 대한 그 그레이디언트가 곧 $\bar{\mathbf X}$ 와 $\bar{\mathbf W}$ 입니다.

<!--en:74ac018c-->
유도한 규칙들은 `True`를 출력하고 오답 추측들은 `False`를 출력합니다. 여기서는 결과보다도 시험 설계 자체가 더 중요합니다. 예컨대 $\mathbf X$ 가 $3\times4$ 이고 $\mathbf W$ 가 $4\times2$ 인 직사각 인자를 썼다면 행렬 곱에 대한 두 오답 추측은 아예 실행조차 되지 않았을 것입니다. 잘못된 전치가 숫자를 비교하기도 전에 형상 오류를 일으키며, 이는 형상 규칙이 제 역할을 한 셈입니다. 마찬가지로 대칭인 $\mathbf A$ 를 썼다면 오답 추측 $2\mathbf A\mathbf x$ 가 실제 그레이디언트와 우연히 일치해 시험을 무사통과했을 것입니다. 가장 교활한 함정은 정사각 비대칭 인자이므로 수치 점검은 반드시 그러한 행렬을 뽑아 시험해야 합니다.

<!--en:d0ceddc4-->
행렬 곱 규칙은 :exref:`ex_mdl-matrix-calculus-matmul-rules` 의 행렬 분해 손실 $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ 처럼 곱의 두 인자가 모두 미지수인 손실도 똑같이 손쉽게 처리합니다. 모든 경우에 역방향 규칙은 들어오는 수반값에 순전파 때 변수를 곱했던 인자들의 전치를 곱합니다. 각 규칙이 순전파의 어떤 값을 필요로 하는지도 주목해 두십시오. 행렬 곱에는 $\mathbf X$ 와 $\mathbf W$, 활성화에는 $\varphi'(\mathbf X)$ 가 필요하고, 편향에는 아무것도 필요하지 않습니다. 역전파는 순전파에서 계산된 그러한 중간값들을 메모리에 보관해야 하며, :numref:`sec_mdl-matrix-calculus-autodiff` 에서 그 메모리 비용을 직접 측정합니다.

<!--en:5acc5c1a-->
### 소프트맥스와 교차 엔트로피

<!--en:d092ce06-->
분류기가 가장 자주 계산하는 도함수는 소프트맥스와 교차 엔트로피 손실의 합성 도함수입니다. 소프트맥스는 점수 벡터 $\mathbf z$, 즉 *로짓*(logit)을 확률 벡터로 변환합니다. $S=\sum_k e^{z_k}$ 라 두면 $p_i=e^{z_i}/S$ 입니다. :numref:`sec_mdl-multivariable_calculus` 에서 로짓 두 개짜리 log-sum-exp 헤세 행렬을 내어 주었던 바로 그 몫 법칙이 임의 개수의 클래스에 대한 소프트맥스 야코비 행렬을 내놓습니다. $i=j$ 이면 $\delta_{ij}=1$, 아니면 $0$ 이라 쓰면 다음과 같습니다.

<!--en:3d2707f7-->
말로 풀면 로짓 $i$ 를 높이면 $p_i$ 는 $p_i(1-p_i)$ 비율로 오르고 다른 모든 확률 $p_j$ 는 $p_ip_j$ 비율로 내려갑니다. 간단히 검산해 보면 확률의 합이 1이므로 $\mathbf J\mathbf 1=\mathbf p-\mathbf p(\mathbf p^\top\mathbf 1)=\mathbf 0$ 입니다. 모든 로짓에 같은 상수를 더해도 $\mathbf p$ 가 변하지 않으므로 이는 당연한 결과이며, 따라서 소프트맥스 야코비 행렬은 언제나 특이 행렬입니다.

<!--en:9bcc8f9a-->
$\mathbf J_{\operatorname{softmax}}$ 가 임의의 야코비 행렬에서는 보장되지 않는 성질인 대칭성까지 갖춘다는 점에 주목하십시오. 그 이유는 이 행렬이 사실 헤세 행렬이기 때문입니다. $\partial\operatorname{LSE}/\partial z_i=e^{z_i}/S=p_i$ 이므로 소프트맥스는 본 장의 관통 예제인 log-sum-exp 함수 $\operatorname{LSE}(\mathbf z)=\log\sum_k e^{z_k}$ 의 그레이디언트이며, 그레이디언트의 야코비 행렬은 곧 헤세 행렬입니다. :eqref:`eq_mdl-softmax-jacobian` 에서 앞선 2로짓 공식에 덧붙여지는 통찰은 이 행렬에 대한 깔끔한 통계적 해석입니다. 이 행렬은 확률 $\mathbf p$ 로 추출한 원-핫 벡터의 공분산 행렬이므로, 모든 $\mathbf z$ 와 모든 벡터 $\mathbf v$ 에 대해 이차 형식 $\mathbf v^\top\mathbf J\mathbf v=\sum_ip_iv_i^2-\bigl(\sum_ip_iv_i\bigr)^2$ 은 분포 $\mathbf p$ 아래에서 $\mathbf v$ 원소들의 분산이 됩니다. 분산은 결코 음수가 될 수 없으므로 이 헤세 행렬은 모든 곳에서 양의 준정부호이며, 이로써 log-sum-exp가 볼록 함수임이 증명됩니다. 상수 벡터 $\mathbf v$ 는 분산이 0이므로 영공간 벡터 $\mathbf 1$ 이 다시 한 번 복원됩니다.

<!--en:a37d3975-->
이제 소프트맥스를 타깃 분포 $\mathbf y$ 에 대한 교차 엔트로피 손실 $\ell=-\sum_i y_i\log p_i$ 와 합성합시다. 연쇄 법칙이 행벡터 $\partial\ell/\partial\mathbf p=(-y_i/p_i)_i$ 에 :eqref:`eq_mdl-softmax-jacobian` 의 행렬을 곱하면 대수식이 극적으로 간단히 정리됩니다.

<!--en:d8179c49-->
로짓에 대한 그레이디언트는 단순히 예측 확률 빼기 타깃이며, 이는 :numref:`subsec_softmax_and_derivatives` 에서 $\hat{\mathbf y}-\mathbf y$ 로 적었던 바로 그 공식입니다. 마지막 단계에서 오직 $\sum_iy_i=1$ 만 사용했으므로 이 결과는 원-핫 레이블뿐 아니라 임의의 확률 벡터 $\mathbf y$ 에 대해서도 성립합니다. 즉 레이블 스무딩과 지식 증류 타깃도 정확히 같은 공식을 따릅니다. 합이 1이 아닌 타깃에 대해서는 그레이디언트가 대신 $(\sum_iy_i)\,\mathbf p-\mathbf y$ 가 됩니다. 예를 들어 $\mathbf z=(1,-0.5,2)$ 에서 $\mathbf p=(0.254,\ 0.057,\ 0.690)$ 이며, 두 번째 클래스가 타깃이면 그레이디언트는 $(0.254,\ -0.943,\ 0.690)$ 입니다.

<!--en:14f97036-->
실무에서 라이브러리들은 수치 안정성을 위해 소프트맥스와 교차 엔트로피를 단일 기본 연산으로 융합합니다(:numref:`subsec_softmax-implementation-revisited`, :numref:`subsec_mdl-stable-softmax`). 아래에서는 자동 미분으로 $\mathbf z$ 에서의 소프트맥스 야코비 행렬을 계산하고, 분산 논증이 예측했듯 하나가 0이고 나머지는 음이 아닌 고윳값들을 출력합니다. 그런 다음 위 원-핫 타깃과 원소 합이 1이 아닌 투-핫(two-hot) 타깃 $\mathbf y=(1,1,0)$ 양쪽에 대해 융합 손실을 미분합니다.

<!--en:45ba0539-->
고윳값은 $0$, $0.079$, $0.378$ 로 방향 $\mathbf 1$ 에 대응하는 0 하나와 양수 두 개가 나옵니다. 원-핫 타깃에 대해 융합 손실의 그레이디언트는 $\mathbf p-\mathbf y=(0.2537,-0.9434,0.6897)$ 로 손 계산과 일치합니다. 그러나 투-핫 타깃에서는 옆에 나란히 출력한 $\mathbf p-\mathbf y$ 가 아니라 $2\mathbf p-\mathbf y$ 인 $(-0.4926,-0.8868,1.3793)$ 을 반환합니다. '예측 빼기 타깃'은 손실 단독의 성질이 아니라 합이 1인 타깃의 성질입니다.

<!--en:2673f521-->
여기서는 단순한 3층 사슬에 대해 손으로 $\mathbf J_K\cdots\mathbf J_1$ 을 곱했습니다. 실제로는 프로그램이 분기하고 합류하는 임의의 계산 그래프를 처리하고, 각 역방향 규칙이 요구하는 순전파 값들을 보관하며, 매개변수가 아무리 많더라도 신경망 평가 비용의 작은 상수배 안에 모든 그레이디언트를 계산해 내야 합니다. 그 프로그램이 바로 :numref:`sec_mdl-matrix-calculus-autodiff` 의 주제인 자동 미분입니다.

<!--en:30ac03ff-->
## 요약

<!--en:e9db935f-->
사상 $\mathbf f:\mathbb R^n\to\mathbb R^m$ 의 야코비 행렬은 원소가 $[\mathbf J_{\mathbf f}]_{ij}=\partial f_i/\partial x_j$ 인 최적 선형 근사의 $m\times n$ 행렬이며, 그레이디언트(열벡터로 적은 단일 행)와 헤세 행렬(그레이디언트의 야코비 행렬) 모두 그 특수 사례입니다. 입력에 대한 신경망의 도함수는 층별 야코비 행렬들의 곱 $\mathbf J_K\cdots\mathbf J_1$ 이며 곱셈 순서가 비용을 좌우합니다(폭 $1000$ 인 3개 층에서 300만 대 20억 회 곱셈). 미분소 규칙 $df=\langle\nabla f,d\mathbf x\rangle$ 은 행렬 곱 역방향 규칙 $\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top$, $\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}$ 와 소프트맥스·교차 엔트로피의 $\mathbf p-\mathbf y$ 축약을 포함해 층이 필요로 하는 모든 그레이디언트를 변수의 형상 그대로 자동 유도해 줍니다. 형상 규칙과 $1\times1$ 점검이 손 계산의 웬만한 실수를 잡아 주지만, 정사각 인자에서 잘못 놓인 전치는 두 점검을 모두 빠져나가므로 비대칭 행렬 위에서의 수치 시험이 필수입니다.

<!--en:2294243a-->
## 연습 문제

<!--en:ccf39f10-->
1. **ReLU 신경망의 야코비 행렬.** $\mathbf W_1\in\mathbb R^{h\times n}$, $\mathbf b\in\mathbb R^h$, $\mathbf W_2\in\mathbb R^{m\times h}$ 와 원소별 ReLU $\boldsymbol\varphi$ 에 대해 $\mathbf g(\mathbf x)=\mathbf W_2\,\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b)$ 라 합시다. 사전 활성화값 $\mathbf W_1\mathbf x+\mathbf b$ 의 어떤 원소도 0이 아니라고 가정합니다. :eqref:`eq_mdl-jacobian-chain` 에 의해 $\mathbf J_{\mathbf g}(\mathbf x)=\mathbf W_2\mathbf M(\mathbf x)\mathbf W_1$ 이며, 여기서 대각 행렬 $\mathbf M(\mathbf x)$ 는 활성 은닉 유닛마다 원소 $1$ 을, 비활성 유닛마다 $0$ 을 가집니다.
    1. 충분히 작은 모든 $\boldsymbol\delta$ 에 대해 $\mathbf g(\mathbf x+\boldsymbol\delta)=\mathbf g(\mathbf x)+\mathbf J_{\mathbf g}(\mathbf x)\,\boldsymbol\delta$ 가 정확히 성립하여 :eqref:`eq_mdl-jacobian-linearization` 의 나머지항이 항등적으로 0이 됨을 보이십시오. $\mathbf x=(1,1)$ 에서 본 절의 2-2-1 신경망에 대해 $\|\boldsymbol\delta\|_\infty<r$ 인 모든 $\boldsymbol\delta$ 에서 이 등식이 성립하는 최대의 $r$ 을 구하십시오. $n=m=2$ 일 때 $\mathbf g$ 아래에서 작은 원의 상은 :numref:`fig_mdl-cal-jacobian-ellipse` 의 상과 어떻게 다릅니까?
    1. $\mathbf x$ 에서 $k$ 개의 은닉 유닛이 활성화되어 있다고 합시다. $\operatorname{rank}\mathbf J_{\mathbf g}(\mathbf x)\le k$ 임을 보이십시오. $n=m=2$, $k=1$ 일 때 $\mathbf x$ 주위 작은 원의 상은 어떤 모양입니까?
    1. 어떤 사전 활성화값이 0이 되는 입력들의 집합을 기술하십시오. $\mathbf x$ 가 이 집합을 가로지를 때 $\mathbf J_{\mathbf g}$ 에 무슨 일이 일어납니까?
   :exlabel:`ex_mdl-matrix-calculus-relu-jacobian`

<!--en:2d87440b-->
1. [code] **가장 저렴한 사슬 곱셈 순서.** ● :eqref:`eq_mdl-jacobian-product` 에 의해 $K$ 개 사상 사슬의 야코비 행렬은 $\mathbf J_k\in\mathbb R^{d_k\times d_{k-1}}$ 인 $\mathbf J_K\cdots\mathbf J_1$ 입니다. $p\times q$ 행렬과 $q\times r$ 행렬의 곱에는 $pqr$ 회의 곱셈이 듭니다.
    1. 오른쪽에서부터 곱하는 순방향 순서의 비용과 왼쪽에서부터 곱하는 역방향 순서의 비용을 $d_0,\ldots,d_K$ 의 함수로 나타내십시오. 넓은 층과 좁은 층이 번갈아 나오는 $(d_0,\ldots,d_4)=(1000,10,1000,10,1000)$ 에 대해 두 비용을 계산하고 본문의 $(1\times h)(h\times h)(h\times h)(h\times n)$ 계산과 비교하십시오.
    1. 부분 사슬 $\mathbf J_j\cdots\mathbf J_i$ 들에 대한 동적 계획법을 작성해 가장 저렴한 괄호 묶기를 찾고 (a)의 차원에 실행하십시오. 어떤 순서를 선택하며, (a)의 두 순서 중 더 나은 쪽보다 얼마나 더 저렴합니까?
    1. 스칼라 출력 $d_K=1$ 에 대해 $K$ 를 $2$ 에서 $6$ 사이로 잡고 $d_0,\ldots,d_{K-1}$ 각각을 $\{1,\ldots,10\}$ 에서 균등 추출한 수천 개의 무작위 차원 벡터 위에서 최적 순서와 역방향 순서를 비교하십시오. 다른 순서가 더 저렴해지는 차원 벡터들의 특징을 규명하십시오.
   :exlabel:`ex_mdl-matrix-calculus-chain-order`

<!--en:9ab95190-->
3. [code] **행렬 곱의 역방향 규칙.**
    1. $\mathbf Y=\mathbf X\mathbf W$ 에 대해 미분소 기법으로 :eqref:`eq_mdl-matmul-vjp` 의 규칙을 유도한 뒤, 전치를 확인하기 위해 성분 첨자로 다시 한 번 유도하십시오.
    1. $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$ 와 무작위 수반값 $\bar{\mathbf Y}$ 에 대해 벡터–야코비 곱 `backward(head_grad)`로 두 규칙을 모두 검증하십시오. 순전파 곱과 두 역전파 곱의 곱셈 횟수를 각각 세어 보십시오.
    1. $\mathbf R=\mathbf X-\mathbf U\mathbf V$ 인 행렬 분해 손실 $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ 에 대해 $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ 과 $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$ 를 수치적으로 확인하십시오. 그런 다음 한 인자를 고정한 채 다른 쪽 그레이디언트를 0으로 두는 교대 최소제곱(alternating least-squares) 스텝을 적고 각 스텝이 선형 연립방정식 풀이 한 번임을 보이십시오.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:099dd688-->
3. [code] **행렬 곱의 역방향 규칙.**
    1. $\mathbf Y=\mathbf X\mathbf W$ 에 대해 미분소 기법으로 :eqref:`eq_mdl-matmul-vjp` 의 규칙을 유도한 뒤, 전치를 확인하기 위해 성분 첨자로 다시 한 번 유도하십시오.
    1. $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$ 와 무작위 수반값 $\bar{\mathbf Y}$ 에 대해 벡터–야코비 곱 `torch.func.vjp`로 두 규칙을 모두 검증하십시오. 순전파 곱과 두 역전파 곱의 곱셈 횟수를 각각 세어 보십시오.
    1. $\mathbf R=\mathbf X-\mathbf U\mathbf V$ 인 행렬 분해 손실 $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ 에 대해 $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ 과 $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$ 를 수치적으로 확인하십시오. 그런 다음 한 인자를 고정한 채 다른 쪽 그레이디언트를 0으로 두는 교대 최소제곱(alternating least-squares) 스텝을 적고 각 스텝이 선형 연립방정식 풀이 한 번임을 보이십시오.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:c364a51f-->
3. [code] **행렬 곱의 역방향 규칙.**
    1. $\mathbf Y=\mathbf X\mathbf W$ 에 대해 미분소 기법으로 :eqref:`eq_mdl-matmul-vjp` 의 규칙을 유도한 뒤, 전치를 확인하기 위해 성분 첨자로 다시 한 번 유도하십시오.
    1. $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$ 와 무작위 수반값 $\bar{\mathbf Y}$ 에 대해 벡터–야코비 곱 `tape.gradient(..., output_gradients=...)`로 두 규칙을 모두 검증하십시오. 순전파 곱과 두 역전파 곱의 곱셈 횟수를 각각 세어 보십시오.
    1. $\mathbf R=\mathbf X-\mathbf U\mathbf V$ 인 행렬 분해 손실 $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ 에 대해 $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ 과 $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$ 를 수치적으로 확인하십시오. 그런 다음 한 인자를 고정한 채 다른 쪽 그레이디언트를 0으로 두는 교대 최소제곱(alternating least-squares) 스텝을 적고 각 스텝이 선형 연립방정식 풀이 한 번임을 보이십시오.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:c0ec462d-->
3. [code] **행렬 곱의 역방향 규칙.**
    1. $\mathbf Y=\mathbf X\mathbf W$ 에 대해 미분소 기법으로 :eqref:`eq_mdl-matmul-vjp` 의 규칙을 유도한 뒤, 전치를 확인하기 위해 성분 첨자로 다시 한 번 유도하십시오.
    1. $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$ 와 무작위 수반값 $\bar{\mathbf Y}$ 에 대해 벡터–야코비 곱 `jax.vjp`로 두 규칙을 모두 검증하십시오. 순전파 곱과 두 역전파 곱의 곱셈 횟수를 각각 세어 보십시오.
    1. $\mathbf R=\mathbf X-\mathbf U\mathbf V$ 인 행렬 분해 손실 $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ 에 대해 $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ 과 $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$ 를 수치적으로 확인하십시오. 그런 다음 한 인자를 고정한 채 다른 쪽 그레이디언트를 0으로 두는 교대 최소제곱(alternating least-squares) 스텝을 적고 각 스텝이 선형 연립방정식 풀이 한 번임을 보이십시오.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:871cc9b3-->
4. **소프트맥스 벡터–야코비 곱.** 역전파는 소프트맥스 야코비 행렬(:eqref:`eq_mdl-softmax-jacobian`)을 직접 만들지 않고 확률의 수반값 $\mathbf u=\bar{\mathbf p}$ 를 로짓의 수반값 $\bar{\mathbf z}=\mathbf J_{\operatorname{softmax}}^\top\mathbf u$ 로 곧장 사상합니다.
    1. 원소별 곱 $\odot$ 에 대해 $\mathbf J_{\operatorname{softmax}}^\top\mathbf u=\mathbf p\odot\bigl(\mathbf u-(\mathbf p^\top\mathbf u)\,\mathbf 1\bigr)$ 임을 보이십시오. $n$ 개 클래스에 대해 이 공식의 연산 횟수와 $\mathbf J_{\operatorname{softmax}}$ 를 만들어 $\mathbf u$ 를 곱하는 방식의 연산 횟수를 각각 세어 비교하십시오.
    1. 셀프 어텐션은 $n\times n$ 점수 행렬 $\mathbf S$ 의 각 행에 소프트맥스를 적용해 가중치 $\mathbf P$ 를 만듭니다. $\mathbf S$ 에 대한 $\mathbf P$ 의 야코비 행렬은 원소가 총 몇 개이며, 그중 최대 몇 개가 0이 아닐 수 있습니까? float32 기준 $n=4096$ 개 토큰에 대해 전체 야코비 행렬, 비영 원소들, 그리고 (a)의 공식을 행마다 적용해 얻는 $\mathbf S$ 수반값의 메모리 크기를 비교하십시오.

<!--en:cefb1804-->
1. [code] **LayerNorm 야코비 행렬.** 층 정규화(layer normalization) :cite:`Ba.Kiros.Hinton.2016` 는 $\mu=\frac1n\sum_ix_i$, $\sigma^2=\frac1n\sum_i(x_i-\mu)^2>0$ 일 때 (학습 스케일과 $\epsilon$ 없이) $\mathbf x\in\mathbb R^n$ 을 $\hat{\mathbf x}=(\mathbf x-\mu\mathbf 1)/\sigma$ 로 사상합니다.
    1. 미분소 기법으로 $\mathbf J=\frac1\sigma\bigl(\mathbf I-\frac1n\mathbf 1\mathbf 1^\top-\frac1n\hat{\mathbf x}\hat{\mathbf x}^\top\bigr)$ 임을 보이십시오. *힌트:* $d\mu=\frac1n\mathbf 1^\top d\mathbf x$ 및 $d\sigma=\frac1n\hat{\mathbf x}^\top d\mathbf x$ 입니다.
    1. $\mathbf 1$ 과 $\hat{\mathbf x}$ 가 직교하고 $\|\hat{\mathbf x}\|^2=n$ 임을 보이십시오. 이로부터 $\sigma\mathbf J$ 가 $\operatorname{span}\{\mathbf 1,\hat{\mathbf x}\}$ 의 직교 여공간으로의 정사영이며 $n\ge2$ 일 때 $\operatorname{rank}\mathbf J=n-2$ 임을 도출하십시오. LayerNorm은 입력의 어떤 두 가지 변화를 감지하지 못하며 그 이유는 무엇입니까?
    1. 무작위 $\mathbf x\in\mathbb R^5$ 에 대해 자동 미분으로 계산한 야코비 행렬과 (a)의 공식 및 두 영공간 벡터를 대조하고 $\mathbf J$ 의 고윳값들을 출력하십시오.

<!--en:d89dd310-->
1. **로그 행렬식의 그레이디언트.** ● 정규화 흐름(normalizing flow) :cite:`rezende2015variational` 은 확률 벡터 $\mathbf X$ 를 가역 층들에 통과시킵니다. 밀도의 변수 변환 공식에 의해 단일 층 $\mathbf Y=\mathbf g(\mathbf X)$ 에서 $\mathbf g(\mathbf x)$ 에서의 $\mathbf Y$ 로그 밀도는 $\log p_{\mathbf X}(\mathbf x)-\log|\det\mathbf J_{\mathbf g}(\mathbf x)|$ 입니다. 선형 층 $\mathbf x\mapsto\mathbf A\mathbf x$ 에서 보정항은 $-\log|\det\mathbf A|$ 이므로 최대 가능도 훈련은 $\log|\det\mathbf A|$ 를 $\mathbf A$ 에 대해 미분합니다.
    1. $\det(\mathbf I+t\mathbf M)$ 을 $t$ 에 대해 일차까지 전개하고 $\det(\mathbf A+d\mathbf A)=\det\mathbf A\,\det(\mathbf I+\mathbf A^{-1}d\mathbf A)$ 를 사용하여 가역 행렬 $\mathbf A$ 에 대한 야코비 공식(Jacobi's formula) $d\det\mathbf A=\det\mathbf A\,\operatorname{tr}(\mathbf A^{-1}d\mathbf A)$ 를 유도하십시오. :eqref:`eq_mdl-differential-rule` 에 의해 $\nabla_{\mathbf A}\log|\det\mathbf A|=\mathbf A^{-\top}$ 임을 도출하십시오. 왜 $\det\mathbf A$ 의 부호는 상관없습니까?
    1. 무작위 가역 $3\times3$ 행렬 위에서 `np.linalg.slogdet`의 중심 차분으로 이 항등식을 확인하십시오.
    1. $\mathbf A$ 가 특이 행렬에 가까워질 때 그레이디언트의 노름은 어떻게 거동합니까? 가중치 행렬이 거의 특이 행렬에 가까운 흐름 층에 대해 이는 무엇을 시사합니까?

<!--en:7e8e86cf-->
1. **스펙트럼 노름의 그레이디언트.** ● 스펙트럼 정규화 :cite:`Miyato.Kataoka.Koyama.ea.2018` 는 신경망의 각 가중치 행렬 $\mathbf W$ 를 최대 특잇값 $\sigma_1(\mathbf W)$ 로 나누므로 훈련 과정에서 $\sigma_1$ 을 미분합니다.
    1. $\mathbf S$ 를 단순 고윳값 $\lambda$ 와 단위 고유벡터 $\mathbf q$ 를 갖는 실대칭 행렬이라 하고, 대칭인 $\mathbf E$ 로 이를 $\mathbf S+t\mathbf E$ 로 섭동합시다. $(\mathbf S+t\mathbf E)\mathbf q=\lambda\mathbf q$ 와 $\mathbf q^\top\mathbf q=1$ 로 정의되는 $\lambda(t)$ 와 $\mathbf q(t)$ 가 $t=0$ 근방에서 미분 가능하다는 사실을 주어진 것으로 받아들이십시오($\lambda$ 가 단순 고윳값이므로 음함수 정리가 이를 보장합니다). $t=0$ 에서 두 식을 모두 미분하여 헬만–파인만 정리(Hellmann–Feynman theorem) $\lambda'(0)=\mathbf q^\top\mathbf E\,\mathbf q$ 를 보이고, 내적 $\operatorname{tr}(\mathbf A^\top\mathbf B)$ 에 대한 $\nabla_{\mathbf S}\lambda$ 를 제시하십시오.
    1. $\sigma_1(\mathbf W)^2=\lambda_{\max}(\mathbf W^\top\mathbf W)$ 에 (a)를 적용하여 $\sigma_1>0$ 이 단순 특잇값일 때 상위 좌·우 특이 벡터 $\mathbf u_1$, $\mathbf v_1$ 에 대해 $\nabla_{\mathbf W}\sigma_1=\mathbf u_1\mathbf v_1^\top$ 임을 보이십시오. 왜 $\sigma_1>0$ 조건이 필요합니까? $\mathbf w=\mathbf 0$ 근방의 $\mathbf W=\mathbf w\in\mathbb R^{n\times1}$ 을 생각해 보십시오. NumPy에서 무작위 $5\times3$ 행렬에 대한 중심 차분으로 공식을 확인하십시오.
    1. 양과 음 두 부호의 작은 $t$ 에 대해 $\sigma_1(\mathbf I+t\operatorname{diag}(1,-1))$ 을 계산하십시오. $2\times2$ 단위 행렬에서 $\sigma_1$ 은 미분 가능합니까? 그곳에서 (a)의 어느 가정이 깨집니까?

    *Alan Edelman과 Steven G. Johnson의 [Matrix Calculus for Machine Learning and Beyond, 문제 세트 2](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_pset2.pdf), MIT 18.S096, IAP 2023, 문제 3에서 각색.*

<!--en:37006531-->
[토론](https://d2l.discourse.group/t/36857)

<!--en:e1f80a3e-->
행렬 미적분학<br>**야코비 행렬 · 연쇄 법칙과 곱셈 순서 · 미분소 기법 · 층 역방향 규칙(VJP) · 소프트맥스와 교차 엔트로피**

<!--en:d0f87d05-->
::: {.slide title="스칼라 노드에서 벡터 및 행렬 층으로"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:96efe379-->
- **$\mathbf{x} = (1, 1)^\top$ 에서의 2-2-1 ReLU 신경망:** $g(\mathbf{x}) = \mathbf{w}_2^\top\boldsymbol{\varphi}(\mathbf{W}_1\mathbf{x} + \mathbf{b})$ 는 $\mathbf{a} = (3, -2)^\top$, $\mathbf{h} = (3, 0)^\top$, $g = 6$ 을 낸다.

<!--en:64181478-->
- **세 가지 서로 다른 도함수 형상:** 입력 야코비 행렬 $\partial g/\partial\mathbf{x} \in \mathbb{R}^{1 \times 2}$, 가중치 그레이디언트 $\nabla_{\mathbf{W}_1}g \in \mathbb{R}^{2 \times 2}$, 은닉층 야코비 행렬 $\partial\mathbf{h}/\partial\mathbf{x} \in \mathbb{R}^{2 \times 2}$.

<!--en:48cd7aad-->
- **전치 버그 위험:** 정사각 가중치 행렬에서 전치를 빠뜨려도 형상 오류가 나지 않으며, 미분소 기법이 이를 예방한다.

<!--en:13c16d9b-->
::: {.slide title="야코비 행렬: 벡터 함수를 위한 최적 선형 변환"}

<!--en:d4577a42-->
[정의와 원소]{.kicker}

<!--en:ad547e4e-->
- **일차 벡터 선형화:** $\mathbf{f}(\mathbf{x} + \boldsymbol{\delta}) = \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}(\mathbf{x})\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$ 이며 $[\mathbf{J}_{\mathbf{f}}(\mathbf{x})]_{ij} = \frac{\partial f_i}{\partial x_j}(\mathbf{x}) \in \mathbb{R}^{m \times n}$ 이다.

<!--en:132eb3c0-->
- **행 관점과 열 관점:** $i$ 번째 행은 $\nabla f_i(\mathbf{x})^\top$ 이고, $j$ 번째 열은 $\partial\mathbf{f}/\partial x_j$ 이다.

<!--en:d8265172-->
- **$(0.5, 0.5)^\top$ 에서의 휘어진 사상 $(x+\sin y, y+x^2/2)^\top$:** $\mathbf{J}_{\mathbf{f}} = \left(\begin{smallmatrix}1 & \cos 0.5 \\ 0.5 & 1\end{smallmatrix}\right)$.

<!--en:4642dbb5-->
::: {.slide title="야코비 행렬의 기하학: 원은 타원으로 사상된다"}

<!--en:7dff711d-->
[특잇값 왜곡]{.kicker}

<!--en:1b9d1321-->
- **국소 아핀 왜곡:** $\mathbf{x}_0 = (0.5, 0.5)^\top$ 근방에서 $\mathbf{f}(\mathbf{x}_0 + \boldsymbol{\delta})$ 는 선형 변환 $\mathbf{f}(\mathbf{x}_0) + \mathbf{J}(\mathbf{x}_0)\boldsymbol{\delta}$ 처럼 작용한다.

<!--en:d5894f06-->
- **반축을 결정하는 특잇값:** 임의의 행렬은 반지름 $r$ 인 원을 반축이 $r\sigma_1$, $r\sigma_2$ 인 타원으로 보내며, 여기서 $\sigma_1 \approx 1.706$, $\sigma_2 \approx 0.329$ 는 $\mathbf{J}(\mathbf{x}_0)$ 의 특잇값이다.

<!--en:fb9bbdf0-->
- **오차의 이차 수렴:** 반지름 $r = 0.35$ 에서 실제 상(파란색)은 야코비 타원(주황 점선)에서 최대 $0.061$ 벗어나며, 반지름을 $r = 0.175$ 로 반감하면 오차가 $0.015$ 로 4분의 1이 된다.

<!--en:03a44dab-->
::: {.slide title="야코비 행렬의 이차 나머지항 감쇠 검증"}

<!--en:7484a6ca-->
[실증 점검]{.kicker}

<!--en:3f8fcdd9-->
스텝 $\boldsymbol{\delta}$ 를 한 번에 10배씩 줄이면 상대 선형 근사 오차 $\|\mathbf{f}(\mathbf{x}_0 + \boldsymbol{\delta}) - \mathbf{f}(\mathbf{x}_0) - \mathbf{J}(\mathbf{x}_0)\boldsymbol{\delta}\| / \|\boldsymbol{\delta}\|$ 가 $\|\boldsymbol{\delta}\|$ 에 비례해 선형으로 사라짐이 확인된다.

<!--en:5c404f30-->
**야코비 행렬 존재 충분조건:** §{sec_mdl-multivariable_calculus}에서와 마찬가지로 편도함수 존재만으로는 부족하다($\mathbf{0}$ 에서의 $2xy/(x^2+y^2)$ 은 야코비 행렬이 없음). $\mathbf{x}$ 근방에서 모든 편도함수 $\partial f_i / \partial x_j$ 가 **연속**이면 $\mathbf{f}$ 는 $\mathbf{x}$ 에서 미분 가능하며 매끄러운($C^2$) 사상은 $O(\|\boldsymbol{\delta}\|^2)$ 오차를 갖는다.

<!--en:7ef510b6-->
::: {.slide title="분자 중심 배열 대 분모 중심 배열과 형상 규칙"}

<!--en:f2a77ed4-->
[형상 관례]{.kicker}

<!--en:3ec2624f-->
- **야코비 행렬 $\mathbf{J}_{\mathbf{f}} \in \mathbb{R}^{m \times n}$ (분자 중심 배열):** 전치 없이 $\mathbf{J}_{\mathbf{g}}\mathbf{J}_{\mathbf{f}}$ 로 직접 합성된다.

<!--en:c94acb1a-->
- **그레이디언트 $\nabla_{\mathbf{X}} f$ (황금 형상 불변량):** $df = \langle \nabla_{\mathbf{X}} f, d\mathbf{X}\rangle$ 을 통해 언제나 $\mathbf{X}$ 의 정확한 형상(열벡터 $\mathbb{R}^{n \times 1}$ 또는 행렬 $\mathbb{R}^{p \times q}$)과 일치한다.

<!--en:0f5e69ed-->
- **헤세 행렬 $\mathbf{H}_f = \mathbf{J}_{\nabla f} \in \mathbb{R}^{n \times n}$:** 그레이디언트 사상의 야코비 행렬.

<!--en:9297b85f-->
::: {.slide title="야코비 행렬의 연쇄 법칙: 행렬 곱셈"}

<!--en:4bd86744-->
[사상의 합성]{.kicker}

<!--en:992e4c41-->
- **행렬 연쇄 법칙:** $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^p$ 와 $\mathbf{g} : \mathbb{R}^p \to \mathbb{R}^m$ 이 미분 가능하면 $\mathbf{J}_{\mathbf{g} \circ \mathbf{f}}(\mathbf{x}) = \mathbf{J}_{\mathbf{g}}(\mathbf{f}(\mathbf{x}))\,\mathbf{J}_{\mathbf{f}}(\mathbf{x})$ 이다.

<!--en:7f494752-->
- **세 줄 증명:** $\boldsymbol{\eta} = \mathbf{A}\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|) \implies \mathbf{g}(\mathbf{y}+\boldsymbol{\eta}) = \mathbf{g}(\mathbf{y}) + \mathbf{B}\mathbf{A}\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$.

<!--en:b168b3d1-->
- **경로 합 연결:** $[\mathbf{B}\mathbf{A}]_{ik} = \sum_{j=1}^p \frac{\partial g_i}{\partial y_j}\frac{\partial f_j}{\partial x_k}$.

<!--en:12f6e8d1-->
::: {.slide title="다층 퍼셉트론의 야코비 행렬"}

<!--en:1ab75ad2-->
[층별 인자]{.kicker}

<!--en:f631a960-->
- **2-2-1 $\mathrm{ReLU}$ 신경망의 세 합성 층:**
  1. 아핀 층 $\mathbf{a} = \mathbf{W}_1\mathbf{x} + \mathbf{b}$ 의 야코비 행렬은 $\mathbf{J}_1 = \mathbf{W}_1$ 이다.
  2. 원소별 $\mathrm{ReLU}$ $\mathbf{h} = \boldsymbol{\varphi}(\mathbf{a})$ 는 좌표들을 서로 분리하므로 야코비 행렬이 대각 행렬이다: 지시 마스크 $m_i = \mathbf{1}(a_i > 0)$ 에 대해 $\mathbf{J}_2 = \operatorname{diag}(\mathbf{m})$.
  3. 출력 층 $g = \mathbf{w}_2^\top \mathbf{h}$ 는 $1 \times 2$ 행 야코비 행렬 $\mathbf{J}_3 = \mathbf{w}_2^\top$ 을 가진다.

<!--en:25c61bfd-->
- **$\mathbf{x} = (1, 1)^\top$ ($\mathbf{a} = (3, -2)^\top$, $\mathbf{m} = (1, 0)^\top$)에서:** 세 행렬의 곱은 $(2, 4)$ 를 준다.
  $$\mathbf{J}_g(\mathbf{x}) = \mathbf{w}_2^\top \operatorname{diag}(\mathbf{m})\,\mathbf{W}_1$$

<!--en:0fbfc3f8-->
::: {.slide title="코드로 2-2-1 신경망 야코비 행렬 확인하기"}

<!--en:0b41a912-->
[자동 미분 검증]{.kicker}

<!--en:05c5b73e-->
$K$ 층 신경망 $\mathbf{f} = \mathbf{f}_K \circ \cdots \circ \mathbf{f}_1$ 에서 연쇄 법칙을 반복 적용하면 가중치 행렬 $\mathbf{W}_k$ 와 $O(n)$ 대각 활성화 마스크 $\operatorname{diag}(\boldsymbol{\varphi}_k')$ 가 교차하는 $\mathbf{J} = \mathbf{J}_K \mathbf{J}_{K-1} \cdots \mathbf{J}_1$ 을 얻는다.

<!--en:f64209b0-->
::: {.slide title="깊은 야코비 행렬 곱: 노름 소실과 폭주"}

<!--en:5695923a-->
[스펙트럼 스케일링]{.kicker}

<!--en:f992edef-->
- **깊이에 따른 지수적 스케일링 ($\mathbf{J} = \mathbf{J}_K \cdots \mathbf{J}_1$):** 반복 행렬 $\mathbf{W} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$ 에 대해 $\mathbf{W}^K = \mathbf{V}\boldsymbol{\Lambda}^K\mathbf{V}^{-1}$ 은 $|\lambda_{\max}|^K$ 처럼 스케일링된다.

<!--en:439bb8d8-->
- **깊이 $K = 50$ 에서:** $|\lambda_{\max}| = 0.9 \implies 0.9^{50} \approx 0.005$(소실); $|\lambda_{\max}| = 1.1 \implies 1.1^{50} \approx 117$(폭주).

<!--en:89772c56-->
- **입력 대 가중치 그레이디언트:** $\mathbf{J}_K \cdots \mathbf{J}_1$ 은 $\partial g/\partial\mathbf{x}$ 를 주며, 훈련에는 $\nabla_{\mathbf{W}_k}\ell$ 이 필요하다.

<!--en:72f7e9ca-->
::: {.slide title="결합법칙과 670배의 비용 격차"}

<!--en:a688e324-->
[곱셈 순서]{.kicker}

<!--en:db9d17e9-->
- **같은 곱, 다른 괄호 묶기:** 스칼라 손실 $\ell$ 을 미분하기 위해 $1 \times h$ 행벡터 $\mathbf{u}^\top = \partial\ell/\partial\mathbf{h}_3$ 을 $\mathbf{J}_3\mathbf{J}_2\mathbf{J}_1$($h = n = 1000$)에 곱한다.

<!--en:d649d55e-->
- **왼쪽에서 오른쪽으로 (역방향 모드 / VJP):** $(((\mathbf{u}^\top \mathbf{J}_3)\mathbf{J}_2)\mathbf{J}_1)$ 은 모든 중간 결과를 $1 \times h$ 행벡터로 유지해 행렬-벡터 곱 세 번, 총 $h^2 + h^2 + hn = 3 \times 10^6$ 회 곱셈만 수행한다.

<!--en:a6cb1ef8-->
- **오른쪽에서 왼쪽으로 (행렬-행렬 함정):** $\mathbf{J}_2\mathbf{J}_1$ 과 $\mathbf{J}_3(\mathbf{J}_2\mathbf{J}_1)$ 을 먼저 만들면 $2h^2n + hn = 2.001 \times 10^9$ 회 곱셈이 들어 **$667\times$ ($2h/3$) 느려진다**.

<!--en:764cda10-->
::: {.slide title="미분소 기법: 공식 표를 대체하는 단 하나의 규칙"}

<!--en:13e64b06-->
[일차 미분소]{.kicker}

<!--en:324d75e8-->
- **1단계: $df$ 전개:** 선형성, 행렬 곱 법칙 $d(\mathbf{A}\mathbf{B}) = (d\mathbf{A})\mathbf{B} + \mathbf{A}(d\mathbf{B})$, 전치 $d(\mathbf{A}^\top) = (d\mathbf{A})^\top$, 원소별 미분 $d\varphi(\mathbf{X}) = \varphi'(\mathbf{X})\odot d\mathbf{X}$ 를 적용한다.

<!--en:4a59db87-->
- **2단계: 정준 내적 맞추기:** $df = \langle \mathbf{M}, d\mathbf{X}\rangle = \operatorname{tr}(\mathbf{M}^\top d\mathbf{X})$ 꼴로 정리한 뒤 $\nabla_{\mathbf{X}} f = \mathbf{M}$ 을 바로 읽어 낸다.

<!--en:47121926-->
::: {.slide title="dX를 분리해 내는 대각합 이동 규칙"}

<!--en:9b4b7f38-->
[수반 대수]{.kicker}

<!--en:4aef26e1-->
- **순환 대각합 항등식 ($\operatorname{tr}(\mathbf{U}\mathbf{V}) = \operatorname{tr}(\mathbf{V}\mathbf{U})$):**
  - 왼쪽 인자 이동: $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{B}^\top\mathbf{A}, \mathbf{C}\rangle$.
  - 오른쪽 인자 이동: $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{A}\mathbf{C}^\top, \mathbf{B}\rangle$.
  - 아다마르 마스크 이동: $\langle \mathbf{A}, \mathbf{B} \odot \mathbf{C}\rangle = \langle \mathbf{A} \odot \mathbf{B}, \mathbf{C}\rangle$.

<!--en:f450828a-->
::: {.slide title="선형 형식, 이차 형식, 최소제곱 그레이디언트 유도"}

<!--en:e0bca90d-->
[유도 예제]{.kicker}

<!--en:8808a9f1-->
- **1. 선형 형식 $\mathbf{a}^\top\mathbf{x}$:** $df = \langle \mathbf{a}, d\mathbf{x}\rangle \implies \nabla_{\mathbf{x}}(\mathbf{a}^\top\mathbf{x}) = \mathbf{a}$.

<!--en:a20088bb-->
- **2. 이차 형식 $\mathbf{x}^\top\mathbf{A}\mathbf{x}$:** $df = \langle (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}, d\mathbf{x}\rangle \implies \nabla_{\mathbf{x}}(\mathbf{x}^\top\mathbf{A}\mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ ($\mathbf{A} = \mathbf{A}^\top$ 일 때만 $= 2\mathbf{A}\mathbf{x}$).

<!--en:7c4f3b2d-->
- **3. 최소제곱법 $\|\mathbf{W}\mathbf{x} - \mathbf{y}\|_2^2$:** $d\ell = \langle 2\mathbf{r}\mathbf{x}^\top, d\mathbf{W}\rangle \implies \nabla_{\mathbf{W}}\ell = 2(\mathbf{W}\mathbf{x} - \mathbf{y})\mathbf{x}^\top$.

<!--en:15c5760f-->
::: {.slide title="검산법: 형상 점검, 1×1 스칼라 점검, 비대칭 수치 시험"}

<!--en:2bbfdc94-->
[행렬 그레이디언트 디버깅]{.kicker}

<!--en:58ec089c-->
- **1. 형상 점검:** 직사각 행렬($p \neq q$)에서 누락된 전치를 잡아내지만 정사각 행렬($p = q$)은 놓친다.

<!--en:4d887d7a-->
- **2. $1 \times 1$ 스칼라 점검:** 누락된 계수 $2$ 나 부호 오류를 잡아내지만 모든 전치 오류를 놓친다.

<!--en:c7c6cd46-->
- **3. 비대칭 수치 시험:** 무작위 비대칭 정사각 행렬 위에서 자동 미분과 비교하면 *모든* 버그를 잡아낸다.

<!--en:4c25d777-->
::: {.slide title="층의 일반 역방향 규칙 (VJP)"}

<!--en:03a307b1-->
[층 수반값]{.kicker}

<!--en:9e452ada-->
- **$10^{12}$ 개 원소 텐서 야코비 행렬 불필요:** 층 $\mathbf{Y} = \mathbf{F}(\mathbf{X})$ 는 상류 수반값 $\bar{\mathbf{Y}} = \nabla_{\mathbf{Y}}\ell$ 을 $\bar{\mathbf{X}} = \nabla_{\mathbf{X}}\ell$ 로 직접 보낸다.

<!--en:7e16b360-->
- **수반 쌍대 항등식:** $\bar{\mathbf{X}}$ 는 모든 $d\mathbf{X}$ 에 대해 $\langle \bar{\mathbf{X}}, d\mathbf{X}\rangle = \langle \bar{\mathbf{Y}}, d\mathbf{Y}\rangle$ 을 만족하는 유일한 행렬이다.

<!--en:a3d8b867-->
- **벡터 VJP:** $d\mathbf{y} = \mathbf{J}\,d\mathbf{x}$ 일 때 $\bar{\mathbf{x}} = \mathbf{J}^\top\bar{\mathbf{y}}$ 이다.

<!--en:61c352a7-->
::: {.slide title="배치 행렬 곱셈의 역방향 규칙"}

<!--en:7d71c639-->
[핵심 MLP 기본 연산]{.kicker}

<!--en:4748213d-->
- **배치 행렬 곱 ($\mathbf{Y} = \mathbf{X}\mathbf{W}$):** $\langle \bar{\mathbf{Y}}, (d\mathbf{X})\mathbf{W} + \mathbf{X}(d\mathbf{W})\rangle$ 로부터 즉시 $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}^\top$ 과 $\bar{\mathbf{W}} = \mathbf{X}^\top\bar{\mathbf{Y}}$ 를 얻는다.

<!--en:0cd524c4-->
- **원소별 활성화 및 편향 규칙:** $\mathbf{Y} = \boldsymbol{\varphi}(\mathbf{X}) \implies \bar{\mathbf{X}} = \varphi'(\mathbf{X}) \odot \bar{\mathbf{Y}}$; $\mathbf{Z} = \mathbf{Y} + \mathbf{1}\mathbf{b}^\top \implies \bar{\mathbf{b}} = \bar{\mathbf{Z}}^\top\mathbf{1}$.

<!--en:4ed495b8-->
::: {.slide title="코드로 정사각 행렬 전치 버그 잡아내기"}

<!--en:1b718c47-->
[수치적 검증]{.kicker}

<!--en:53ac6452-->
무작위 **정사각 비대칭** $3 \times 3$ 행렬 위에서 같은 형상의 그럴듯한 전치 오류들과 나란히 스칼라 프로브 $s = \langle \bar{\mathbf{Y}}, \mathbf{X}\mathbf{W}\rangle$ 을 미분해 행렬 곱 역방향 규칙을 직접 시험할 수 있다.

<!--en:16ad2ee2-->
유도한 모든 규칙은 `True`를 출력하는 반면, 그럴듯한 오답 추측(`2 A x`, `Ybar W`, `(X^T Ybar)^T`)은 전부 `False`를 출력한다. 사용자 정의 역방향 규칙은 항상 비대칭 행렬로 시험하라.

<!--en:9df08b40-->
::: {.slide title="2-2-1 신경망의 모든 가중치 그레이디언트 손 계산 추적"}

<!--en:94e42837-->
[전체 층 스윕]{.kicker}

<!--en:fab30781-->
$\mathbf{x} = (1, 1)^\top$($\mathbf{a} = (3, -2)^\top$, 마스크 $\mathbf{m} = (1, 0)^\top$, $\mathbf{h} = (3, 0)^\top$)에서 $\bar{g} = 1$ 로부터 세 국소 VJP 규칙을 역방향 적용하면 2-2-1 신경망의 모든 매개변수 그레이디언트가 얻어진다.

<!--en:e6d335c1-->
1. **출력 층 $g = \mathbf{w}_2^\top\mathbf{h}$:** $\bar{\mathbf{h}} = \bar{g}\mathbf{w}_2 = (2, -1)^\top$ 및 $\bar{\mathbf{w}}_2 = \bar{g}\mathbf{h} = (3, 0)^\top$.

<!--en:aee07695-->
2. **$\mathrm{ReLU}$ 와 편향 $\mathbf{h} = \boldsymbol{\varphi}(\mathbf{a})$, $\mathbf{a} = \mathbf{W}_1\mathbf{x} + \mathbf{b}$:** $\bar{\mathbf{a}} = \mathbf{m} \odot \bar{\mathbf{h}} = (2, 0)^\top$ 및 $\bar{\mathbf{b}} = \bar{\mathbf{a}} = (2, 0)^\top$.

<!--en:4bc45c8f-->
3. **첫 번째 선형 층:** $\bar{\mathbf{W}}_1 = \bar{\mathbf{a}}\mathbf{x}^\top$ $= \begin{pmatrix} 2 & 2 \\ 0 & 0 \end{pmatrix}$ 및 $\bar{\mathbf{x}} = \mathbf{W}_1^\top\bar{\mathbf{a}} = (2, 4)^\top$.

<!--en:dfa56fb2-->
::: {.slide title="소프트맥스 야코비 행렬과 Log-Sum-Exp 볼록성"}

<!--en:c389af16-->
[분류기 도함수]{.kicker}

<!--en:235473c4-->
- **소프트맥스 야코비 행렬:** $p_i = e^{z_i}/\sum_k e^{z_k}$ 를 미분하면 이동 불변성에 의한 영공간 벡터 $\mathbf{1}$ 을 갖는 $\mathbf{J}_{\operatorname{softmax}}(\mathbf{z}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ 을 얻는다.

<!--en:d23277f6-->
- **LSE 볼록성의 통계적 증명:** $\mathbf{p} = \nabla\operatorname{LSE}(\mathbf{z})$ 이므로 모든 곳에서 $\mathbf{v}^\top\mathbf{H}_{\operatorname{LSE}}\mathbf{v} = \operatorname{Var}_{I \sim \mathbf{p}}(v_I) \ge 0$ 이다.

<!--en:a74927d0-->
::: {.slide title="p − y로 축약되는 소프트맥스 + 교차 엔트로피"}

<!--en:09e7377e-->
[로짓 그레이디언트]{.kicker}

<!--en:4d9220bf-->
- **$1/p_i$ 의 깔끔한 약분:** $\frac{\partial\ell}{\partial p_i} = -\frac{y_i}{p_i}$ 를 $\mathbf{J}_{\operatorname{softmax}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ 에 곱하면 분모의 $p_i$ 가 약분된다.

<!--en:6eaf1fbd-->
- **로짓 그레이디언트 공식:** $\nabla_{\mathbf{z}}\ell = \bigl(\sum_{i=1}^C y_i\bigr)\mathbf{p} - \mathbf{y}$ 이며, $\sum_{i=1}^C y_i = 1$ 일 때마다 $\mathbf{p} - \mathbf{y}$ 로 축약된다.

<!--en:80eb705c-->
::: {.slide title="소프트맥스 스펙트럼 검증과 투-핫 타깃 함정"}

<!--en:f989df99-->
[코드 검증]{.kicker}

<!--en:513c7091-->
로짓 $\mathbf{z} = (1, -0.5, 2)^\top$ 에서 소프트맥스 야코비 행렬은 ($\mathbf{1}$ 방향의) 영 고윳값 하나와 양의 고윳값 두 개를 가지며, 정규화되지 않은 투-핫 타깃 $\mathbf{y} = (1, 1, 0)^\top$($\sum_i y_i = 2$)의 그레이디언트는 $\mathbf{p} - \mathbf{y}$ 가 아니라 $2\mathbf{p} - \mathbf{y}$ 가 된다.

<!--en:43215298-->
::: {.slide title="개념 점검: 행렬 미적분학"}

<!--en:b6d9a92f-->
[복습 및 연습]{.kicker}

<!--en:712482ed-->
미분소 기법, 대각합 이동 규칙, 야코비 연쇄 법칙을 사용해 다음 세 질문에 답하라.

<!--en:dbe7b769-->
1. **행렬 분해 그레이디언트:** 잔차 $\mathbf{R} = \mathbf{U}\mathbf{V} - \mathbf{X} \in \mathbb{R}^{m \times n}$, $\mathbf{U} \in \mathbb{R}^{m \times r}$, $\mathbf{V} \in \mathbb{R}^{r \times n}$ 인 손실 $\ell(\mathbf{U}, \mathbf{V}) = \tfrac{1}{2}\|\mathbf{U}\mathbf{V} - \mathbf{X}\|_F^2$ 에서 $d\ell = \langle \mathbf{R}, (d\mathbf{U})\mathbf{V} + \mathbf{U}(d\mathbf{V})\rangle$ 을 이용해 $\nabla_{\mathbf{U}}\ell$ 과 $\nabla_{\mathbf{V}}\ell$ 을 구하라.

<!--en:1e08faa9-->
2. **소프트맥스 VJP 복잡도:** $C$ 개 클래스/토큰에 대한 셀프 어텐션에서 $\mathbf{J}_{\operatorname{softmax}} \in \mathbb{R}^{C \times C}$ 를 만들고 $\mathbf{u}$ 를 곱하면 $O(C^2)$ 연산이 든다. $\mathbf{J}$ 를 만들지 않고 $\mathbf{J}_{\operatorname{softmax}}^\top\mathbf{u} = (\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)\mathbf{u}$ 를 얼마나 빠르게 계산할 수 있는가?

<!--en:043b5c49-->
3. **죽은 ReLU 매개변수:** $\mathbf{x} = (1, 1)^\top$ 에서의 2-2-1 $\mathrm{ReLU}$ 신경망에서 은닉 유닛 2는 사전 활성화값 $a_2 = -2 < 0$ 을 가졌다. 이 예제에서 유닛 2의 매개변수 중 0 아닌 그레이디언트를 받은 것은 어느 것인가?

<!--en:557b98b6-->
**정답:**

<!--en:bef67de6-->
1. 대각합 이동 규칙을 적용하면 $d\ell = \langle \mathbf{R}\mathbf{V}^\top, d\mathbf{U}\rangle + \langle \mathbf{U}^\top\mathbf{R}, d\mathbf{V}\rangle$ 이므로 변수 형상과 일치하는 $\nabla_{\mathbf{U}}\ell = \mathbf{R}\mathbf{V}^\top \in \mathbb{R}^{m \times r}$, $\nabla_{\mathbf{V}}\ell = \mathbf{U}^\top\mathbf{R} \in \mathbb{R}^{r \times n}$ 을 얻는다.

<!--en:16ff99d8-->
2. $(\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)\mathbf{u}$ $= \mathbf{p} \odot \bigl(\mathbf{u} - (\mathbf{p}^\top\mathbf{u})\mathbf{1}\bigr)$ 로 다시 쓰면 점곱 $\mathbf{p}^\top\mathbf{u}$ 한 번, 브로드캐스트 뺄셈 한 번, 원소별 곱셈 한 번만 필요하므로 $O(C^2)$ 대신 **$O(C)$ 시간과 메모리**로 끝난다.

<!--en:208a945b-->
3. **하나도 없다.** $\bar{\mathbf{W}}_1$ 의 2행은 $(0, 0)$ 이고, ($m_2 = 0$ 이므로) $\bar{b}_2 = 0$ 이며, $\bar{w}_{2,2} = h_2 = 0$ 이다. $\mathrm{ReLU}$ 유닛이 훈련 세트 전체에서 음수이면 경사 하강법은 그 가중치를 영원히 갱신하지 못한다('죽은 $\mathrm{ReLU}$').

<!--en:1f9deb9b-->
::: {.slide title="요약: 행렬 미적분학과 층 역방향 규칙"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:58d4cc85-->
| 연산 / 개념 | 순전파 공식 | 야코비 행렬 / 역방향 VJP 규칙 |

<!--en:0ba85676-->
| **벡터 사상 선형화** | $\mathbf{y} = \mathbf{f}(\mathbf{x}) : \mathbb{R}^n \to \mathbb{R}^m$ | $\mathbf{f}(\mathbf{x}+\boldsymbol{\delta}) \approx \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}\boldsymbol{\delta}$, $[\mathbf{J}_{\mathbf{f}}]_{ij} = \frac{\partial f_i}{\partial x_j}$ |

<!--en:f36a3421-->
| **연쇄 법칙과 VJP 순서** | $\mathbf{f} = \mathbf{f}_K \circ \cdots \circ \mathbf{f}_1$ | $\mathbf{u}^\top\mathbf{J} = ((\mathbf{u}^\top\mathbf{J}_K)\cdots)\mathbf{J}_1$ ($O(Kh^2)$ 대 우-좌 순서 $O(Kh^3)$) |

<!--en:9008e8e7-->
| **미분소와 이동 규칙** | $df = \langle \nabla_{\mathbf{X}}f, d\mathbf{X}\rangle = \operatorname{tr}((\nabla_{\mathbf{X}}f)^\top d\mathbf{X})$ | $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{B}^\top\mathbf{A}, \mathbf{C}\rangle$ $= \langle \mathbf{A}\mathbf{C}^\top, \mathbf{B}\rangle$ |

<!--en:3c8a69e8-->
| **이차 형식** | $f(\mathbf{x}) = \mathbf{x}^\top\mathbf{A}\mathbf{x}$ | $\nabla_{\mathbf{x}} f = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ ($\mathbf{A} = \mathbf{A}^\top$ 일 때만 $= 2\mathbf{A}\mathbf{x}$) |

<!--en:3b908d6a-->
| **배치 선형 층** | $\mathbf{Y} = \mathbf{X}\mathbf{W} + \mathbf{1}\mathbf{b}^\top$ | $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}^\top$, $\bar{\mathbf{W}} = \mathbf{X}^\top\bar{\mathbf{Y}}$, $\bar{\mathbf{b}} = \bar{\mathbf{Y}}^\top\mathbf{1}$ |

<!--en:a29b74ac-->
| **원소별 활성화** | $\mathbf{Y} = \boldsymbol{\varphi}(\mathbf{X})$ | $\bar{\mathbf{X}} = \varphi'(\mathbf{X}) \odot \bar{\mathbf{Y}}$ ($O(n)$ 연산 대각 마스크) |

<!--en:f93de165-->
| **소프트맥스와 교차 엔트로피** | $\mathbf{p} = \operatorname{softmax}(\mathbf{z})$, $\ell = -\mathbf{y}^\top\log\mathbf{p}$ | $\mathbf{J}_{\operatorname{softmax}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$; ($\sum_i y_i = 1$ 일 때) $\nabla_{\mathbf{z}}\ell = \mathbf{p} - \mathbf{y}$ |
