<!--en:3ec0ae36-->
# 신경망 상미분방정식, 수반 기법 및 연속 흐름

<!--en:61c098a0-->
잔차 블록은 입력에 보정항을 더하며 오일러 기법(:numref:`sec_mdl-euler-runge-kutta`)의 한 스텝도 마찬가지입니다. 잔차 신경망(:numref:`sec_resnet`)이 미분방정식의 수치 해라면, 방정식 자체를 모델로 삼았을 때 무엇을 얻고 또 어떤 대가를 치를까요?

<!--en:280e6a9e-->
생성 모델링이 한 가지 답을 줍니다. 최대가능도 학습에는 모델이 만들어 내는 출력의 밀도가 필요합니다. 정규화 흐름(normalizing flow)은 역변환이 가능한 신경망이어서 변수 변환 공식으로부터 이 밀도가 도출됩니다. 그러나 이 공식은 표본마다 신경망 야코비 행렬의 행렬식을 요구하는데, $32\times32$ 픽셀 컬러 이미지에서는 행이 $3072$ 개인 행렬입니다. 연속 시간에서는 행렬식이 대각합(trace)으로 바뀌며 대각합은 역전파 한 번으로 추정할 수 있습니다.

<!--en:e28a9e26-->
*신경망 상미분방정식*(Neural ODE) :cite:`Chen.Rubanova.Bettencourt.ea.2018` 은 방정식 자체를 모델로 삼습니다. 벡터장이 신경망이고 최종 시각에서의 해가 출력이 되는 미분방정식 $\dot{\mathbf{x}}=\mathbf{f}_{\boldsymbol\theta}(\mathbf{x},t)$ 입니다. 모델을 훈련하는 일과 밀도를 계산하는 일 모두 상태 옆에 방정식 하나씩을 더 붙여 적분하는 일로 귀결됩니다. 훈련에서 그 방정식은 1950년대 최적 제어 이론이 제어 입력에 따라 궤적 비용이 어떻게 바뀌는지 묻기 위해 발전시킨 *수반*(adjoint) 방정식이고 :cite:`Pontryagin.Boltyanskii.Gamkrelidze.ea.1962`, 밀도 계산에서는 야코비 행렬 대각합의 적분입니다.

<!--en:7323cb06-->
잔차 블록 적층과 비교해 이 모델은 가역 사상, 더 이상 모델 정의에 묶이지 않는 스텝 수, 은닉 활성화를 저장할 필요 없는 그레이디언트, 그리고 계산 가능한 밀도를 얻습니다. 하지만 네 가지 이점마다 함정이 하나씩 따르며 이 절에서는 네 가지를 모두 직접 측정합니다. 직선 위의 흐름은 두 점의 자리를 맞바꾸지 못하고, 훈련된 벡터장은 훈련에 쓴 솔버에 묶이며, 상태를 저장하지 않고 계산한 그레이디언트는 표류(drift)하고, 값싼 대각합 추정량에는 잡음이 섞입니다.

<!--en:039fa3d0-->
솔버를 통해 이러한 모델을 훈련하고, 수반 방정식을 유도한 뒤, 흐름을 따라 밀도를 추적해 보겠습니다. 이 절에서 꼭 가져가야 할 결과는 수반 방정식과 확산 모델의 가능도 계산이 기대고 있는 대각합 규칙(:eqref:`eq_mdl-ode-instant-cov` 참조)입니다. 두 번째 결과만 필요한 독자는 :numref:`sec_mdl-continuous-normalizing-flows` 에서 바로 시작해도 좋으며, 메모리와 표류를 다루는 소절은 이후 내용에 쓰이지 않습니다.

<!--en:a4c4b28f-->
아래 셀들은 :numref:`sec_mdl-euler-runge-kutta` 의 오일러 및 RK4 스텝을 통해 훈련합니다. 루프 `solve`는 크기 $T/N$ 인 스텝을 $N$ 번 밟으며 음수 $T$ 를 주면 벡터장을 역방향으로 실행합니다. 아래쪽의 수반 방정식 검증에서는 :numref:`sec_mdl-odes-solvers` 의 나선 $\mathbf A$, 그 시작점 $\mathbf{x}_0$, 그리고 행렬 지수 함수 $e^{\mathbf Cs}=\mathbf Ve^{\boldsymbol\Lambda s}\mathbf V^{-1}$ 을 사용합니다.

<!--en:004b65b2-->
## 신경망 상미분방정식

<!--en:94a4b39f-->
신경망 ODE는 잔차 신경망의 깊이가 연속 시간으로 바뀔 때 나타나는 모델입니다.

<!--en:206b61be-->
### 잔차 블록에서 연속 모델로

<!--en:fcc08f69-->
잔차 블록 :cite:`He.Zhang.Ren.ea.2016` 과 ODE $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},t)$ 의 전진 오일러 스텝을 나란히 놓아 봅시다:

<!--en:dc80332b-->
$h=1$ 이고 $\mathbf{f}(\cdot,t_l)=\mathbf{f}_{\boldsymbol\theta_l}$ 이면 두 업데이트는 똑같은 공식입니다. 따라서 블록마다 가중치가 다른 ResNet은 층 시각들에서 표본 추출한 시간 의존 벡터장을 단위 스텝 오일러 기법으로 적분한 것입니다(:numref:`fig_mdl-dyn-resnet-as-euler` 에서는 모든 블록이 하나의 벡터장을 공유하는 경우를 그렸습니다). 적분 구간 길이는 곧 깊이여서 열 개의 블록은 벡터장을 시각 $10$ 까지 적분합니다.

<!--en:e3318bb5-->
![왼쪽: 하나의 벡터장을 공유하며 매 층 학습된 분기를 항등 스킵 연결에 더하는 잔차 블록 적층입니다. 오른쪽: 같은 업데이트를 크기 $h=1$ 인 전진 오일러 스텝으로 읽은 그림으로, 같은 벡터장의 정확한 흐름에서 점차 벗어납니다.](../img/mdl-dyn-resnet-as-euler.svg)

<!--en:3fa3454f-->
극한을 취하기 위해 최종 시각 $T$ 를 고정하고 모든 시각에 단일 매개변수 벡터 $\boldsymbol\theta$ 를 유지한 채 스텝 크기를 줄입시다. 층의 언어로 말하면 각 층의 보정량은 작아지면서 신경망은 점점 깊어집니다. (벡터장은 여전히 $t$ 에 의존할 수 있습니다. 신경망이 $t$ 를 입력으로 받으며, 그 덕분에 단일 매개변수 벡터로도 서로 다른 블록 역할을 해냅니다.) 시각 $t_n=nh$ 에서 크기 $h=T/N$ 인 스텝 $N$ 개를 밟으면 다음과 같습니다:

<!--en:8f3c7b5b-->
수렴성은 :numref:`sec_mdl-euler-runge-kutta` 의 오일러 오차 상한에서 따릅니다. $\mathbf{x}$ 에 대해 립시츠인 매끄러운 벡터장에서 $N$ 스텝 뒤 오일러 반복점은 정확한 해로부터 $O(h)$ 이내에 놓입니다. **신경망 상미분방정식**(Neural ODE)은 바로 이 극한 대상, 즉 $\mathbf{x}(0)=\mathbf{x}_0$ 인 $\dot{\mathbf{x}}=\mathbf{f}_{\boldsymbol\theta}(\mathbf{x},t)$ 의 해 $\mathbf{x}(T)$ 를 출력으로 삼는 모델입니다. 매개변수는 벡터장을 정의합니다. 솔버(오일러, RK4, 적응형 기법 등)는 그 뒤에 내리는 선택으로 계산되는 사상과 비용, 오차를 바꿀 뿐 모델 자체를 바꾸지는 않습니다.

<!--en:78e1b1f8-->
정확한 사상과 수치적으로 계산된 사상은 정확도뿐 아니라 정성적인 성질 자체가 다를 수 있습니다. 벡터장 $\dot{x}=-x$ 의 정확한 흐름 $\Phi_t(x)=e^{-t}x$ 는 모든 $t$ 에서 $\mathbb{R}$ 의 전단사 함수입니다. 그러나 $h=1$ 인 오일러 한 스텝은 $x+1\cdot(-x)=0$ 을 계산해 모든 입력을 0으로 무너뜨립니다. 대조적으로 정확한 사상은 벡터장이 $t$ 에 대해 연속이고 $\mathbf{x}$ 에 대해 전역 립시츠이기만 하면 언제나 전단사 함수입니다. $\mathbf{x}(T)$ 에서 벡터장을 역방향으로 실행하는 문제 역시 정확히 하나의 해를 가지며 그 해가 시작점으로 되돌아가기 때문입니다(:numref:`sec_mdl-ode-existence-uniqueness`).

<!--en:8d4b2254-->
### 직선 위의 순서 보존

<!--en:d41344bf-->
가역성은 이점이지만 동시에 제약이기도 합니다. 신경망 ODE는 모태가 된 잔차 적층만큼 표현력이 풍부할까요? 실수 직선 위에서는 그렇지 않으며 그림 하나면 이유가 드러납니다. $(t,x)$ 평면에서 립시츠 벡터장의 궤적들은 절대 교차하지 않습니다. $-1$ 과 $1$ 의 자리를 맞바꾸는 두 궤적은 도중에 반드시 만나야만 합니다(:numref:`fig_mdl-dyn-flow-order` 의 패널 (a)).

<!--en:1e2e2419-->
![(a) 직선 위에서 립시츠 벡터장의 궤적들은 절대 교차하지 않으므로(여기서는 $\dot x=-x$) 시간-$T$ 사상은 순서를 보존합니다. $-1$ 과 $1$ 을 맞바꾸는 점선 쌍은 한 점을 지나는 두 해를 필요로 합니다. (b) $f(x)=-2x$ 인 잔차 스텝 $x+f(x)$ 는 한 스텝 만에 두 점을 맞바꿉니다. 이는 흐름이 아니라 $hL=2$ 인 오일러 스텝입니다. (c) 차원을 하나 늘리면 장애물이 사라집니다. $\pi$ 만큼 회전시키면 $(x,0)$ 이 반원을 따라 서로 만나지 않고 $(-x,0)$ 으로 옮겨집니다(색상은 (b)와 동일).](../img/mdl-dyn-flow-order.svg)

<!--en:44369b70-->
**명제 ($\mathbb{R}$ 위의 흐름은 순서를 보존한다).** *$f(x,t)$ 가 $t$ 에 대해 연속이고 $x$ 에 대해 전역 립시츠라 하고, 시각 $0$ 에 $x$ 에서 출발한 해의 시각 $t$ 에서의 값을 $\Phi_t(x)$ 라 쓰자. 그러면 모든 $T>0$ 에 대해 사상 $\Phi_T$ 는 순증가 함수이다.*

<!--en:5f08ee53-->
**증명.** $x<y$ 라 하고 $\Phi_T(x)\ge\Phi_T(y)$ 라고 가정합시다. 함수 $g(t)=\Phi_t(y)-\Phi_t(x)$ 는 연속이고 $g(0)>0$, $g(T)\le0$ 이므로 사잇값 정리에 의해 어떤 $s\in(0,T]$ 에서 $g(s)=0$ 입니다. 즉 두 궤적이 시각 $s$ 에 한 점 $z$ 에서 만납니다. 이제 $s$ 부터 시간을 거꾸로 돌립시다. 역전된 두 궤적 $\tau\mapsto\Phi_{s-\tau}(x)$ 와 $\tau\mapsto\Phi_{s-\tau}(y)$ 는 둘 다 벡터장이 여전히 립시츠인 똑같은 초깃값 문제 $\dot{w}=-f(w,s-\tau)$, $w(0)=z$ 를 풉니다. 피카르–린델뢰프 정리에 의해 이 문제는 오직 하나의 해만 가지므로 역전된 두 궤적이 일치하며, $\tau=s$ 에서 이는 $x=y$ 를 뜻하므로 모순입니다. $\blacksquare$

<!--en:566fb035-->
증명의 핵심 아이디어는 만나는 시각부터 역방향으로 유일성을 적용하는 단 한 줄입니다. 그 귀결로 $\mathbb{R}$ 위의 어떤 신경망 ODE도 $x\mapsto-x$ 를 구현할 수 없습니다. 그 사상은 $-1$ 을 $1$ 로, $1$ 을 $-1$ 로 보내 순서를 뒤집기 때문입니다.

<!--en:b5c7fc25-->
반면 $f(x)=-2x$ 인 잔차 블록 $x+f(x)$ 는 단 한 스텝 만에 이를 구현합니다(:numref:`fig_mdl-dyn-flow-order` 의 패널 (b)). 이 블록은 정확한 흐름 $e^{-2t}x$ 가 결코 순서를 뒤집지 않는 $\dot{x}=-2x$ 의 $h=1$ 오일러 스텝입니다. 두 진술이 모순되지 않는 까닭은 립시츠 상수가 $L$ 인 벡터장의 오일러 한 스텝 $x+hf(x)$ 가 $hL<1$ 일 때만 증가 함수임이 보장되기 때문입니다. $x>y$ 일 때,

<!--en:9e0d45eb-->
이며 $hL<1$ 일 때 양수입니다. 여기서는 $hL=2$ 이므로 스텝이 순서를 뒤집을 수 있습니다. 유한 스텝은 연속 흐름이 아니므로 위 명제의 제약을 받지 않습니다.

<!--en:7765bd2c-->
차원을 하나만 보태면 장애물이 사라집니다. $\mathbf K=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ 인 :numref:`sec_mdl-odes-solvers` 의 회전 벡터장 $\dot{\mathbf{x}}=\mathbf K\mathbf{x}$ 는 평면을 각도 $s$ 만큼 돌리는 흐름 $e^{s\mathbf K}=\cos s\,\mathbf{I}+\sin s\,\mathbf K$ 를 갖습니다. $\dot{\mathbf{x}}=\pi \mathbf K\mathbf{x}$ 처럼 $\pi$ 배 빠르게 실행하면 시간-1 사상은 다음과 같습니다:

<!--en:ebcc7ca2-->
이 사상은 반원을 따라 $(x,0)$ 을 $(-x,0)$ 으로 실어 나르며 평면에서 궤적들이 서로 만나지 않고 비켜 지나갑니다(:numref:`fig_mdl-dyn-flow-order` 의 패널 (c)). 이렇게 차원을 덧붙이는 기법을 *증강*(augmentation)이라 부릅니다 :cite:`Dupont.Doucet.Teh.2019`. 입력 $x$ 를 $(x,0)$ 으로 매장하고 평면에서 흐름을 실행한 뒤 첫째 좌표를 읽어 내는 것입니다. 흐름은 공간의 연속적인 재배열이며 직선 위에는 두 점이 비켜 지나갈 여백이 없습니다.

<!--en:e1d42208-->
### 솔버를 통한 훈련

<!--en:d63fc094-->
신경망 ODE의 순전파는 $N$ 번의 솔버 스텝으로 이루어진 루프입니다. 이를 훈련하는 가장 직접적인 방법은 *이산화 후 미분*(discretize, then differentiate)입니다. 솔버를 계산 그래프에 그대로 기록하고 $\mathbf{x}_N$ 에서 손실을 계산한 뒤 펼쳐진 스텝들을 거슬러 역전파하는 것입니다. 오일러를 솔버로 쓰면 이 프로그램은 한 벌의 가중치를 공유하는 $N$ 개 블록짜리 ResNet이므로 통상적인 자동 미분으로 바로 훈련됩니다.

<!--en:47a782d9-->
의도적으로 쉬운 과제 위에서 이를 시험해 봅시다. 단위원 위의 점 $64$ 개를 늘리고 평행이동하여 중심이 $(1.5,0)$ 이고 반축이 $1.2$, $0.4$ 인 타원 위의 대응점들로 옮기는 과제입니다. 적절한 $\mathbf{c}$ 에 대해 아핀 벡터장 $\dot{\mathbf{x}}=\mathrm{diag}(\ln1.2,\ln0.4)\,\mathbf{x}+\mathbf{c}$ 의 정확한 흐름이 오차 없이 이 변환을 해내므로, 실험에서 발견되는 오차는 해 자체가 없어서 생기는 것이 아닙니다. 훈련된 벡터장을 정밀하게 적분했을 때도 여전히 타깃에 도달할까요, 아니면 훈련에 썼던 열 스텝으로만 도달할까요? 전자라면 훈련이 진짜 흐름을 찾은 것이고 후자라면 열 스텝짜리 프로그램을 찾은 데 그친 것입니다.

<!--en:659806cd-->
벡터장은 $32$ 개 tanh 유닛의 은닉층 하나를 갖고 손실은 끝점 평균 제곱 오차이며, Adam(:numref:`sec_mdl-adaptive-stochastic-methods`)이 학습률 $0.05$(마지막 백 번은 $0.005$ 로 낮춤)로 전체 배치 반복을 $0$ 부터 $400$ 까지 수행합니다. 똑같은 초기 가중치에서 두 번 훈련합니다. 한 번은 크기 $h=0.1$ 인 오일러 스텝 $N=10$ 개를 통해, 다른 한 번은 스텝당 벡터장을 네 번 평가하는 RK4 열 스텝을 통해 훈련합니다.

<!--en:09607c16-->
소스 원 `X0_ring`, 타깃 타원 `X1_ring`, 공유 초기화 `seed`를 고정한 채 `train`은 `solvers`의 각 솔버에 대해 `solve(step, net, X, 1.0, 10)` 10스텝을 거슬러 역전파하여 2층 `tanh` 벡터장 `net`을 적합합니다:

<!--en:8ad0ddf1-->
두 손실 모두 1 차수에서 $10^{-5}$ 아래로 떨어집니다. 훈련에 사용한 손실 기준으로 평가하면 두 벡터장은 똑같이 훌륭합니다.

<!--en:11fc4897-->
이제 두 가지 시험을 이어 갑니다. 첫째 시험은 앞선 질문을 정면으로 던집니다. 훈련된 각 벡터장을 자기 솔버로 $N=100$ 및 $N=1000$ 스텝(내내 $Nh=1$ 유지)에서 적분합니다. $N$ 이 클수록 계산된 사상은 벡터장의 정확한 시간-1 흐름에 가까워집니다. 셀을 실행하기 전에 두 끝점 오차가 어떻게 변할지 추측해 보십시오. 둘째 시험은 목록의 첫째 이점이었던 가역성에 관한 것입니다. 오일러로 훈련한 벡터장을 앞으로 $N$ 스텝 실행한 뒤 거꾸로 $N$ 스텝 실행하여 왕복 도착점이 출발점에서 얼마나 벗어나는지 잽니다. 정확한 흐름이라면 모든 점을 출발점으로 되돌려 놓아야 합니다.

<!--en:0f72bf5b-->
마지막 열의 왕복 오차부터 봅시다. $N=10$ 에서는 약 $0.055$, $N=100$ 에서는 $0.0055$, $N=1000$ 에서는 $0.00055$ 만큼 출발점을 빗나가 스텝 수를 열 배 늘릴 때마다 열 배씩 줄어듭니다. 전진 오일러 한 스텝과 역방향 오일러 한 스텝의 쌍마다 $h^2$ 차수의 잔차가 남고 $N$ 개의 쌍이 더해져 오일러의 차수인 $O(h)$ 가 됩니다. 벡터장을 역방향으로 실행하면 정확한 흐름은 되돌려지지만 오일러 프로그램은 $h\to0$ 극한에서만 되돌려집니다. $hL<1$ 인 오일러 프로그램에도 각 스텝이 전단사 함수이므로 역함수가 존재하기는 합니다(:exref:`ex_mdl-odes-solvers-residual-logdet` 참조). 그러나 그 역함수는 $-h$ 를 넣은 양해법 오일러 스텝이 아니라 음해법 스텝들로 이루어집니다.

<!--en:6114031a-->
이제 끝점 오차를 봅시다. 훈련 스텝 수에서는 두 벡터장 모두 타깃에서 수천분의 몇 이내에 안착합니다. 놀랍게도 스텝을 더 잘게 쪼개면 오일러로 훈련한 벡터장은 오히려 *나빠져* 오차가 약 $0.02$ 까지 치솟은 뒤 멈춥니다. 훈련이 열 스텝짜리 프로그램에 맞추어졌기 때문입니다. $N=1000$ 이 근사하는 그 벡터장의 정확한 시간-1 흐름은 타깃에서 타원 긴반지름의 $2\%$ 미만인 $0.02$ 만큼 떨어진 곳에 착지합니다. 즉 벡터장이 열 스텝 프로그램과 같은 흐름이 아니라 그에 가까운 흐름을 정의한 것입니다.

<!--en:83c02613-->
반면 RK4로 훈련한 벡터장은 열 스텝, 백 스텝, 천 스텝에서 똑같은 오차를 출력합니다. 이토록 매끄러운 벡터장에서는 RK4 열 스텝이 이미 출력된 자릿수까지 정확한 흐름을 계산하므로, 프로그램을 적합한 일이 곧 흐름을 적합한 일이 되었고 훈련 뒤에는 스텝 수를 자유롭게 바꿀 수 있습니다. 투박한 솔버로 훈련한 벡터장은 프로그램이고, 정밀한 솔버로 훈련한 벡터장은 흐름입니다.

<!--en:373f1702-->
다만 그 정밀도는 매 훈련 반복마다 공급해 주어야 합니다. RK4를 통한 훈련은 반복당 벡터장을 마흔 번 평가하고 마흔 번의 평가를 모두 거슬러 역전파하는 반면 오일러는 열 번만 수행합니다. 오일러 백 스텝이나 2차 솔버를 쓰면 이 횟수만 바뀔 뿐 본질은 같습니다. 대안은 아예 훈련에서 솔버를 빼 버리는 것입니다. 닫힌 형태로 알려진 타깃 위에 표본당 벡터장 평가 단 한 번으로 회귀시켜 처음부터 흐름 자체가 적합되게 만드는 방식입니다. :numref:`sec_mdl-score-matching-diffusion-flow` 및 :numref:`sec_mdl-flow-matching-transport` 의 방법들이 바로 이렇게 벡터장을 학습합니다.

<!--en:6a8a6f37-->
## 수반 기법

<!--en:2d0e6275-->
앞선 훈련은 열 스텝 프로그램의 그레이디언트를 구해 주었고 프로그램과 흐름은 서로 다른 사상임이 밝혀졌습니다. 그렇다면 두 사상의 그레이디언트도 다를까요? 그리고 어떤 유한 프로그램도 흐름을 정확히 계산하지 못하는데 흐름의 그레이디언트를 계산할 수 있기는 할까요?

<!--en:b0560b32-->
계산할 수 있으며, 그 아이디어는 이미 역모드 자동 미분 속에 들어 있습니다. 역모드는 층 활성화에 대한 손실의 도함수를 층에서 층으로 거꾸로 실어 나르며, :numref:`subsec_mdl-backpropagation` 에서는 이를 노드의 수반(adjoint)이라 불렀습니다. 수반 기법은 매 순간마다 노드 $\mathbf{x}(t)$ 가 하나씩 있는 연속 시간을 거슬러 똑같은 물리량을 실어 나릅니다. 중심 대상은 시각 $t$ 의 상태에 대한 손실의 그레이디언트인 *수반 상태*(adjoint state) $\mathbf{a}(t)=\partial\mathcal{L}/\partial\mathbf{x}(t)$ 이며, 그 자체로 하나의 선형 미분방정식을 따릅니다.

<!--en:ca9aa749-->
### 스칼라 사례

<!--en:9f081418-->
일반 명제로 가기 전에 모든 물리량이 닫힌 형태를 갖는 예제 하나를 끝까지 풀어 봅시다. $x(0)=x_0$ 인 $\dot{x}=\theta x$ 와 끝점 손실 $\mathcal{L}=\tfrac12x(T)^2$ 을 택합시다. 직접 계산하면 $x(T)=e^{\theta T}x_0$ 이므로 $\partial x(T)/\partial\theta=T\,x(T)$ 이고,

<!--en:58badf27-->
$\theta=T=x_0=1$ 이면 이 값은 $e^2=7.389$ 입니다.

<!--en:ee57688a-->
수반 기법은 다른 경로로 똑같은 숫자에 도달합니다. 시각 $t$ 의 상태에 가한 작은 섭동 $\delta$ 는 시각 $T$ 까지 $e^{\theta(T-t)}\delta$ 로 커져 손실을 $x(T)\,e^{\theta(T-t)}\delta$ 만큼 바꾸므로 $a(t)=e^{\theta(T-t)}x(T)$ 입니다. 이 수반 상태는 $x(T)$ 에서 손실 $\ell(x)=\tfrac12x^2$ 의 도함수인 끝값 $a(T)=x(T)$ 로부터 거꾸로 ODE $\dot{a}=-\theta a$ 를 풉니다. 한편 매개변수 변화 $\delta\theta$ 는 $\partial f/\partial\theta=x$ 이므로 매 순간 속도를 $x(t)\,\delta\theta$ 만큼 바꾸며, 수반 상태가 이 각각의 작은 변화를 손실 변화로 환산해 줍니다. 시간에 대해 모두 더하면 다음과 같습니다:

<!--en:15085c72-->
피적분 함수는 상수입니다. 순방향으로 읽을 때 $x$ 는 커지고 $a$ 는 똑같은 배율로 줄어들어 두 함수의 곱이 내내 $x(T)^2$ 에 머뭅니다(:numref:`fig_mdl-dyn-adjoint-timeline`). 그레이디언트는 그 아래의 넓이입니다.

<!--en:655bfd40-->
![$\theta=1$, $x_0=1$, $T=1$ 에서 $\dot x=\theta x$ 의 스칼라 수반 상태. 상태는 순방향으로 커지고 수반 상태는 손실 그레이디언트 $a(1)=x(1)$ 에서 역방향으로 적분되어 둘의 곱이 일정하게 유지되며, 매개변수 그레이디언트는 색칠된 넓이 $Tx(T)^2=e^2$ 입니다.](../img/mdl-dyn-adjoint-timeline.svg)

<!--en:e26f1e92-->
### 수반 방정식

<!--en:dfed7c73-->
일반적인 경우도 스칼라 사례의 꼴을 그대로 유지합니다. 손실 그레이디언트에서 역방향으로 달리는 수반 상태와, $\partial\mathbf{f}/\partial\boldsymbol\theta$ 에 수반 상태를 곱해 적분하는 매개변수 그레이디언트입니다.

<!--en:baa5bc0e-->
**명제 (수반 방정식).** *$\mathbf{f}$ 가 $\mathbf{x}$ 와 $\boldsymbol\theta$ 에 대해 연속 미분 가능하고, $\mathbf{x}(t)$ 가 고정된 $\mathbf{x}(0)$ 에서 출발해 $[0,T]$ 위에서 $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},\boldsymbol\theta,t)$(매개변수를 인자로 명시한 벡터장 $\mathbf{f}_{\boldsymbol\theta}$)를 풀며, 미분 가능한 $\ell$ 에 대해 $\mathcal{L}=\ell(\mathbf{x}(T))$ 라 하자. 그러면 수반 상태는 선형 ODE*

<!--en:edd4527b-->
*를 만족하고($T$ 로부터 역방향으로 적분), 매개변수 그레이디언트는 적분*

<!--en:be73ad5f-->
*으로 주어지며 두 편도함수는 모두 궤적 $(\mathbf{x}(t),\boldsymbol\theta,t)$ 를 따라 평가된다* :cite:`Chen.Rubanova.Bettencourt.ea.2018`.

<!--en:a7705efa-->
**증명 (변분법).** 매개변수를 무한소 $\delta\boldsymbol\theta$ 만큼 섭동시킵시다. $\mathbf{f}$ 가 $C^1$ 이므로 해는 $\boldsymbol\theta$ 에 대해 미분 가능하며, 궤적의 일차 섭동 $\delta\mathbf{x}(t)$ 는 동역학의 *선형화*를 따릅니다(ODE를 $\boldsymbol\theta$ 로 미분하고 연쇄 법칙을 적용하십시오):

<!--en:f85d4ed7-->
:eqref:`eq_mdl-ode-adjoint` 의 역방향 ODE로 $\mathbf{a}(t)$ 를 정의하고 내적 $\mathbf{a}^\top\delta\mathbf{x}$ 를 미분합시다:

<!--en:e1f11d93-->
상태 결합 항들이 서로 상쇄되는데, 애초에 그렇게 상쇄되도록 수반 ODE를 정의했기 때문입니다. 왼쪽 끝점 조건 $\delta\mathbf{x}(0)=\mathbf{0}$ 을 써서 $0$ 부터 $T$ 까지 적분하면:

<!--en:261acfaf-->
좌변은 손실의 일차 변화량 $\nabla\ell(\mathbf{x}(T))^\top\delta\mathbf{x}(T)=\delta\mathcal{L}$ 이고, 우변은 계수가 :eqref:`eq_mdl-ode-adjoint-grad` 의 적분인 $\delta\boldsymbol\theta$ 의 선형 함수입니다. 이제 $\mathbf{a}$ 가 수반 상태와 일치함을 보이기만 하면 됩니다. $\delta\boldsymbol\theta=\mathbf{0}$ 으로 두고 시각 $s$ 에 작은 상태 섭동 $\delta\mathbf{x}(s)$ 를 주입해 똑같은 논증을 실행합시다. 그러면 $[s,T]$ 위에서 $\mathbf{a}^\top\delta\mathbf{x}$ 가 상수가 되어 $\delta\mathcal{L}=\mathbf{a}(T)^\top\delta\mathbf{x}(T)=\mathbf{a}(s)^\top\delta\mathbf{x}(s)$ 이므로 :eqref:`eq_mdl-ode-adjoint` 의 해가 곧 $\partial\mathcal{L}/\partial\mathbf{x}(s)$ 입니다. $\blacksquare$

<!--en:bae1c200-->
역방향 ODE는 전치 야코비 행렬을 계수 행렬로 갖는 $\mathbf{a}$ 의 선형 방정식입니다. 각 스텝은 벡터–야코비 곱 하나인 $\mathbf{a}^\top\partial\mathbf{f}/\partial\mathbf{x}$ 를 계산하며 비용은 $\mathbf{f}$ 를 통과하는 역모드 패스 단 한 번입니다(:numref:`sec_mdl-matrix-calculus-autodiff`). 똑같은 패스가 매개변수 개수와 상관없이 매개변수 그레이디언트의 피적분 함수인 $(\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a}$ 까지 함께 돌려줍니다. (ReLU 벡터장은 조각별 $C^1$ 일 뿐이어서 이 명제가 그대로 적용되지는 않지만, 자동 미분은 여전히 펼쳐진 솔버를 조각별로 미분해 줍니다. tanh나 GELU 같은 매끄러운 활성화 함수는 명제의 가정을 만족합니다.)

<!--en:5556e8f7-->
### 이산 수반으로서의 역전파

<!--en:1b4ded32-->
이제 오일러 프로그램을 거슬러 올라가는 역전파를 수반 ODE 옆에 한 줄씩 나란히 세워 비교할 수 있습니다. 수식을 간결하게 적기 위해 벡터장이 자율이라 하고 야코비 행렬을 $\mathbf J=\partial\mathbf{f}/\partial\mathbf{x}$ 라 씁시다. $\mathbf{a}_n=\partial\mathcal{L}/\partial\mathbf{x}_n$ 으로 두고 연쇄 법칙으로 프로그램 $\mathbf{x}_{n+1}=\mathbf{x}_n+h\,\mathbf{f}(\mathbf{x}_n,\boldsymbol\theta)$ 를 미분합시다. 한 스텝의 야코비 행렬이 $\mathbf{I}+h\mathbf J(\mathbf{x}_n)$ 이므로 다음을 얻습니다:

<!--en:1bcdbd46-->
이를 $t_{n+1}$ 에서 $t_n$ 으로 거꾸로 밟는 수반 ODE(:eqref:`eq_mdl-ode-adjoint` 참조)의 양해법 오일러 한 스텝과 비교해 보십시오:

<!--en:cca13e9b-->
두 업데이트는 야코비 행렬을 어디서 평가하는지만 다릅니다. 순방향 스텝의 시작점 $\mathbf{x}_n$ 이냐 끝점 $\mathbf{x}_{n+1}$ 이냐의 차이입니다. :eqref:`eq_mdl-ode-discrete-adjoint` 의 합은 :eqref:`eq_mdl-ode-adjoint-grad` 적분에 대한 직사각형 구적법입니다. 따라서 솔버를 통한 역전파는 *이산 수반*(discrete adjoint)이고, 수반 ODE에 솔버를 적용한 것은 이산화된 *연속 수반*(continuous adjoint)입니다. 문헌에서는 두 경로를 각각 이산화 후 최적화(앞선 훈련 실행의 "이산화 후 미분")와 최적화 후 이산화라 부릅니다 :cite:`Kidger.2022`. 전자는 프로그램의 정확한 그레이디언트이고 후자는 흐름 그레이디언트의 근사이며, 오일러 기법에서 두 그레이디언트는 $h$ 의 1차에서 갈라집니다. 이 소절 전체에서 가장 중요한 문장이 바로 이것입니다.

<!--en:e8df48fa-->
스칼라 예제는 두 그레이디언트를 한눈에 보여 줍니다. $\dot{x}=\theta x$ 에서 오일러 프로그램은 $x_N=(1+h\theta)^Nx_0$ 이므로 $\partial x_N/\partial\theta=Nh(1+h\theta)^{N-1}x_0=T\,x_N/(1+h\theta)$ 이고 이산 수반은 $\partial\mathcal{L}/\partial\theta=T\,x_N^2/(1+h\theta)$ 를 줍니다. $\theta=T=x_0=1$ 에서 정확한 값 $e^2=7.389$ 에 맞서 이 값은 $N=10$ 에서 $6.116$, $N=100$ 에서 $7.244$, $N=1000$ 에서 $7.374$ 이며, 오차 $1.27$, $0.145$, $0.0148$ 은 $N$ 이 열 배 커질 때마다 열 배씩 줄어듭니다.

<!--en:1a36c9c6-->
$\mathbf A=\left(\begin{smallmatrix}-0.5&-1\\1&-0.5\end{smallmatrix}\right)$ 인 :numref:`sec_mdl-odes-solvers` 의 나선 벡터장 $\dot{\mathbf{x}}=\mathbf A\mathbf{x}$ 는 모든 요소가 닫힌 형태로 주어진 채 2차원에서 똑같은 검증을 해 줍니다. 선형 벡터장에서는 모든 점에서 야코비 행렬이 $\mathbf A$ 로 일정하므로 위에 적은 두 점화식이 완전히 일치합니다. 남은 일은 상태, 수반 상태, 합이 모두 오일러로 계산될 때 흐름의 참 그레이디언트와 얼마나 차이가 나는지 재는 것입니다.

<!--en:d975588e-->
$\boldsymbol\theta$ 를 $\mathbf A$ 의 성분들로 두고 $\mathcal{L}=\tfrac12\|\mathbf{x}(T)\|^2$ 이라 합시다. 궤적은 $e^{\mathbf At}\mathbf{x}_0$, 수반 상태는 $\mathbf{a}(t)=e^{\mathbf A^\top(T-t)}\mathbf{x}(T)$($\dot{\mathbf{a}}=-\mathbf A^\top\mathbf{a}$ 의 해)이며 $\partial\mathbf{f}/\partial A_{ij}=x_j\mathbf{e}_i$ 이므로 :eqref:`eq_mdl-ode-adjoint-grad` 의 그레이디언트는 $\partial\mathcal{L}/\partial \mathbf A=\int_0^T\mathbf{a}(t)\,\mathbf{x}(t)^\top dt$ 가 됩니다.

<!--en:6bc091a1-->
아래 셀은 $T=2$ 에 대해 :eqref:`eq_mdl-ode-discrete-adjoint` 의 역방향 스윕을 직접 구현합니다. 출력 첫 줄은 $N=1000$ 스텝에서 똑같은 프로그램의 중심 유한 차분과 스윕을 비교하는데, 이는 스윕 코드가 올바르게 작성되었는지만 확인해 줍니다. 진짜 중요한 거리는 정확한 흐름의 그레이디언트까지의 거리입니다. 이를 위해 셀은 행렬 지수 함수로 구한 $\mathbf{a}$ 와 $\mathbf{x}$ 를 써서 $2000$ 개 구간의 사다리꼴 공식으로 연속 수반 적분을 계산하고 세 가지 스텝 수의 이산 수반과 비교합니다.

<!--en:5288d26e-->
역방향 스윕은 유한 차분 자체의 정밀도인 약 $10^{-10}$ 까지 유한 차분과 일치합니다. 그리고 흐름 그레이디언트와의 간극은 스칼라 사례와 마찬가지로 $N$ 이 열 배 커질 때마다 $2.9\times10^{-2}$ 에서 $2.8\times10^{-3}$, $2.8\times10^{-4}$ 으로 열 배씩 줄어듭니다.

<!--en:96b45bd4-->
### 메모리와 표류

<!--en:1ae882e5-->
수반 ODE는 매 역방향 스텝에서 야코비 행렬을 평가해야 하므로 그 시각의 $\mathbf{x}(t)$ 가 필요합니다. 이를 공급하는 방법은 두 가지입니다. 역전파처럼 순방향 상태들을 모두 저장해 두면 $N$ 에 비례하는 메모리가 듭니다. 아니면 $\mathbf{a}$ 와 나란히 $\mathbf{x}(T)$ 로부터 $\dot{\mathbf{x}}=\mathbf{f}$ 를 역방향으로 다시 적분하면 스텝당 벡터장 평가 한 번을 더 치르는 대신 메모리를 $N$ 에 대해 상수로 묶어 둘 수 있습니다. 두 번째 선택지는 너무 달콤하게 들리는데, 가장 작은 예제가 왜 그런지 보여 줍니다. 오차를 증폭시키기 때문입니다.

<!--en:3b047a94-->
$\lambda>0$ 인 $\dot{x}=-\lambda x$ 에서 역방향 적분은 $\dot{x}=+\lambda x$ 를 풉니다. 따라서 저장된 $x(T)$ 에 섞인 절대 오차 $\delta$ 는 $t=0$ 에 도달할 때쯤 $e^{\lambda T}\delta$ 로 불어납니다.

<!--en:0549bb3b-->
$\delta$ 는 얼마나 클까요? 두 모드를 가진 상태를 떠올려 봅시다. 하나는 :numref:`sec_mdl-stiffness-implicit` 의 강성 예제에 나온 빠른 감쇠율 $\lambda=50$ 으로 감쇠하고 다른 하나는 거의 움직이지 않습니다. 빠른 모드가 대각선 방향을 가리켜 모든 좌표에 조금씩 섞여 있다고 합시다. 시각 $T$ 가 되면 빠른 모드는 이미 소멸해 저장되는 좌표들의 크기는 1 정도이고, 배정밀도는 각 좌표를 약 $10^{-16}$ 수준에서 반올림합니다. 반올림은 모드를 가리지 않으므로 오차의 일부가 빠른 방향을 따라 놓여 $\delta\approx10^{-16}$ 이 됩니다. 그러면 역방향으로 복원한 시작점은 $T=0.25$ 에서 $2.7\times10^{-11}$, $T=0.5$ 에서 $7\times10^{-6}$, 그리고 $T=1$ 에서는 상태 자체보다도 훨씬 큰 $5\times10^{5}$ 만큼 어긋납니다. 배정밀도가 담는 유효숫자는 약 열여섯 자리인데 배율 $e^{50}\approx5\times10^{21}$ 은 그보다 다섯 자리나 더 크기 때문입니다. :exref:`ex_mdl-odes-solvers-backward-reconstruction` 에서 이 오차 성장을 직접 측정합니다.

<!--en:967a9b07-->
고윳값 실수부가 $-0.5$ 인 나선에서는 $T=2$ 동안 증폭 배율이 고작 $e$ 에 그칩니다. 그러나 순방향으로 강하게 수축하는 흐름은 역방향으로 강하게 팽창하는 흐름이므로 재적분은 메모리를 아끼는 대가로 표류를 겪습니다. 강성 벡터장에서는 *체크포인팅*(:numref:`subsec_mdl-checkpointing`)이 훨씬 든든한 선택입니다. 몇 개의 체크포인트에만 상태를 저장해 두고 그사이 상태들은 직전 체크포인트에서 순방향으로 다시 계산하므로 어떤 모드도 흐름을 거슬러 적분되지 않습니다. $\sqrt N$ 스텝마다 체크포인트를 두면 추가 순전파 한 번의 비용으로 역방향 스윕이 약 $2\sqrt N$ 개의 상태($N=1000$ 일 때 $1000$ 개 대신 $63$ 개)만 메모리에 유지합니다.

<!--en:8359a983-->
이로써 그레이디언트에 이르는 세 가지 경로를 모두 살펴보았습니다. 실전에서는 무엇을 써야 할까요? 메모리가 부족할 때 체크포인트를 곁들인 솔버 역전파입니다. 실제로 실행되는 프로그램의 정확한 그레이디언트를 돌려주기 때문입니다. 연속 수반은 그 그레이디언트가 수렴해 가는 극한이자 이론적 추론을 위한 공식이며, 상태 역방향 재적분은 강성이 없는 벡터장에서만 쓸 수 있는 최후의 수단입니다.

<!--en:bf80cdb3-->
## 연속 정규화 흐름

<!--en:5216900a-->
신경망 ODE는 점들을 이동시킵니다. 최대가능도로 훈련되는 생성 모델은 각 출력이 얼마나 그럴듯한지도 함께 말할 수 있어야 하므로, 이제 흐름을 따라 밀도를 추적해 보겠습니다.

<!--en:aab8ecf9-->
### 흐름을 따르는 밀도

<!--en:d9b3f234-->
표본들을 흐름에 밀어 넣으면 생성기가 됩니다. 단순한 밀도 $p_0$ 에서 $\mathbf{x}(0)$ 을 뽑아 적분하는 것입니다. 그러한 생성기를 최대가능도로 훈련하려면 출력의 밀도가 필요합니다. *정규화 흐름*(normalizing flow)은 이런 방식으로 훈련되는 가역 신경망이며, 그 밀도는 :numref:`sec_mdl-joint-distributions` 의 변수 변환 공식에서 나옵니다. 야코비 행렬이 $\mathbf J_{\mathbf{g}}$ 인 미분 가능 가역 사상 $\mathbf{g}$ 에 대해 다음과 같습니다:

<!--en:781ca0e0-->
로그 밀도는 $\mathbf{g}$ 가 $\mathbf{x}$ 근방의 부피를 늘리는 배율의 로그만큼 낮아집니다. 여러 층으로 쌓은 정규화 흐름은 층마다 또 표본마다 로그 행렬식 하나씩을 요구합니다. 일반 행렬식은 $O(d^3)$ 연산이 들어 $32\times32$ 컬러 이미지의 $d=3072$ 에서는 약 $2\times10^{10}$ 회에 달합니다. 그래서 이산 흐름들은 행렬식이 대각 성분의 곱이 되는 삼각 야코비 행렬이나, $\det(\mathbf{I}+\mathbf{u}\mathbf{v}^\top)=1+\mathbf{v}^\top\mathbf{u}$ 같은 항등 행렬 더하기 저계수(low-rank) 야코비 행렬로 층 구조를 제한하여 행렬식 비용을 $O(d)$ 로 낮춥니다.

<!--en:86f7c172-->
연속 시간에서는 공식이 한결 단순해집니다. 1차원부터 시작합시다. $\mathbb{R}$ 위의 벡터장 $\dot{x}=\theta x$ 는 모든 구간을 $e^{\theta t}$ 배 늘리는 흐름 $\Phi_t(x)=e^{\theta t}x$ 를 갖습니다. 함께 실려 가는 밀도는 늘어난 배율로 나누어지므로 $\log p_t(x(t))=\log p_0(x_0)-\theta t$ 이고 $\tfrac{d}{dt}\log p_t(x(t))=-\theta$ 입니다. 숫자 $\theta$ 는 벡터장의 $1\times1$ 야코비 행렬이자 곧 그 대각합입니다.

<!--en:99fdb001-->
2차원에서는 나선이 진행 예제를 맡습니다. 흐름 $e^{\mathbf At}=e^{-t/2}e^{t\mathbf K}$ 는 회전 뒤 $e^{-t/2}$ 배 수축입니다(:numref:`sec_mdl-odes-solvers`). 원판은 반지름이 $e^{-t/2}$ 배인 원판으로 옮겨져 넓이가 $e^{-t}$ 배가 되고, 각 궤적을 따르는 밀도는 $e^{t}$ 배로 높아집니다. 여기서 $\operatorname{tr}\mathbf A=-1$ 이므로 로그 밀도의 변화율은 다시 음의 대각합입니다. :numref:`fig_mdl-dyn-divergence-volume` 에서는 넓이를 보존하는 벡터장, 넓이를 팽창시키는 벡터장과 나란히 이를 그렸습니다. $t=1.2$ 에서의 가장 짙은 나선 원판은 가장 옅은 초기 원판 넓이의 $e^{-1.2}\approx0.30$ 배입니다.

<!--en:d39f283b-->
![세 선형 벡터장의 정확한 흐름에 실려 가는 표본 원판의 $t=0$, $0.6$, $1.2$ 모습(짙을수록 나중 시각, 점선은 중심의 경로). 궤적을 따르는 밀도는 배율 $e^{-t\operatorname{tr}\mathbf A}$ 만큼 변합니다. 흐름이 수축하는 곳(왼쪽, 나선)에서는 밀도가 높아지고, 넓이 보존 안장점(가운데) 아래에서는 모양이 찌그러져도 일정하게 유지되며, 흐름이 팽창하는 곳(오른쪽)에서는 낮아집니다.](../img/mdl-dyn-divergence-volume.svg)

<!--en:a7f839ca-->
### 순간 변수 변환

<!--en:70769ca4-->
두 예제 모두 선형이었고 둘 다 로그 밀도가 음의 대각합 비율로 변했습니다. 일반적인 경우를 보이는 데는 행렬식에 관한 사실 하나면 충분합니다. 짧은 스텝 동안 흐름 사상은 항등 사상에 가까우며, 항등 행렬에 가까운 행렬의 행렬식은 대각합이 지배한다는 사실입니다.

<!--en:ecf0cd39-->
**보조정리.** *임의의 정사각 행렬 $\mathbf J$ 에 대해 $\det(\mathbf{I}+h\mathbf J)=1+h\operatorname{tr}\mathbf J+O(h^2)$ 이다.*

<!--en:53f0f366-->
**증명.** 순열 공식(:numref:`subsec_mdl-determinant-general`)은 행렬식을 모든 순열에 걸쳐 각 행과 각 열에서 성분을 하나씩 뽑은 곱들의 부호 있는 합으로 적습니다. 항등 순열이 아닌 모든 순열은 비대각 성분을 적어도 두 개 이상 고르는데 각 비대각 성분의 크기가 $O(h)$ 이므로 $O(h^2)$ 을 기여합니다. 항등 순열은 $\prod_i(1+hJ_{ii})=1+h\sum_iJ_{ii}+O(h^2)$ 을 기여합니다. $\blacksquare$

<!--en:3e83488d-->
**명제 (순간 변수 변환).** *$\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},t)$ 에서 $\mathbf{f}$ 가 $(\mathbf{x},t)$ 에 대해 연속 미분 가능하고 $\mathbf{x}$ 에 대해 전역 립시츠여서 각 흐름 사상 $\Phi_t$ 가 $C^1$ 역함수를 갖는 $C^1$ 전단사 함수라 하자($C^1$ 벡터장의 해는 초깃값에 대해 $C^1$ 이고 :cite:`Hairer.Norsett.Wanner.1993`, 역함수는 벡터장을 역방향으로 실행한다). 미분 가능한 양의 밀도 $p_0$ 에 대해 $\mathbf{x}(0)\sim p_0$ 이라 하자. 그러면 $\mathbf{x}(t)$ 의 밀도 $p_t$ 가 존재하여 양수이고 각 궤적을 따라 다음이 성립한다* :cite:`Chen.Rubanova.Bettencourt.ea.2018`:

<!--en:9f2ca7b2-->
**증명.** 전단사 함수 $\Phi_t$ 에 :eqref:`eq_mdl-ode-discrete-cov` 의 공식을 적용하면 밀도가 존재하며, $p_0$ 이 양수이고 미분 가능 역함수를 갖는 사상의 야코비 행렬은 가역이므로 밀도 역시 양수입니다. 짧은 구간 동안 흐름은 사상 $\Phi_{t\to t+h}(\mathbf{x})=\mathbf{x}+\int_t^{t+h}\mathbf{f}(\mathbf{x}(s),s)\,ds$ 만큼 전진합니다. $\mathbf{x}$ 로 미분하고 $\mathbf J$ 의 연속성을 쓰면 그 야코비 행렬은 $\mathbf{I}+h\mathbf J+o(h)$ 가 됩니다. 여기서 $\mathbf J=\partial\mathbf{f}/\partial\mathbf{x}$ 는 $(\mathbf{x}(t),t)$ 에서 평가되고 $o(h)$ 는 $h$ 보다 빠르게 사라지는 항을 뜻합니다. 이 사상 하나에 :eqref:`eq_mdl-ode-discrete-cov` 의 공식을 적용하고 작은 섭동을 허용하는 위 보조정리로 전개합시다($h\mathbf J$ 를 $h\mathbf J+o(h)$ 로 바꾸어도 행렬식은 $o(h)$ 만큼만 변합니다). 작은 $h$ 에서 행렬식은 $1$ 에 가까워 양수이므로 절댓값 기호를 뗄 수 있습니다:

<!--en:66f6e58c-->
여기서 $\log(1+u)=u+O(u^2)$ 을 썼습니다. $\log p_t(\mathbf{x}(t))$ 를 빼고 $h$ 로 나눈 뒤 $h\to0$ 을 취하면 증명이 끝납니다. $\blacksquare$

<!--en:533ac7dd-->
가정들이 무거워 보이지만 모든 흐름 사상이 매끄러운 전단사 함수이기만 하면 된다는 요구일 뿐이며, tanh 같은 매끄러운 립시츠 활성화 벡터장이면 충분합니다. 명제의 알맹이는 대각합이 들어간 단 한 줄입니다.

<!--en:2ebe0b4b-->
야코비 행렬의 대각합은 벡터장의 *발산*(divergence) $\nabla\cdot\mathbf{f}$ 로, 흐름이 국소적으로 부피를 팽창시키는 비율입니다. 벡터장이 표본들을 서로 벌려 놓는 곳($\operatorname{tr}\mathbf J>0$)에서는 각 궤적을 따르는 로그 밀도가 낮아지고, 표본들을 압축하는 곳에서는 높아집니다. 궤적을 따라 :eqref:`eq_mdl-ode-instant-cov` 의 식을 적분하면 다음을 얻습니다:

<!--en:fb553e40-->
이산 흐름의 층별 로그 행렬식 합이 대각합의 적분으로 바뀌었습니다. 임의의 ODE 솔버로 쌍 $(\mathbf{x},\log p)$ 를 함께 적분해 이를 계산하는 모델이 **연속 정규화 흐름**(continuous normalizing flow, CNF)입니다 :cite:`Chen.Rubanova.Bettencourt.ea.2018`. $\mathbf{f}$ 의 아키텍처에 아무런 제약을 둘 필요가 없습니다. 주어진 점 $\mathbf{x}(T)$ 의 밀도를 평가하려면 그 점에서 $\mathbf{x}(0)$ 까지 벡터장을 역방향으로 적분하면서 도중에 대각합을 누적한 뒤 도착점에서 $p_0$ 을 읽으면 됩니다. 확산 모델의 가능도가 바로 이 방식으로 계산됩니다(:numref:`sec_diffusion-design-space`). 공식 자체는 시간의 방향을 가리지 않습니다. :numref:`sec_mdl-score-matching-diffusion-flow` 및 :numref:`sec_mdl-flow-matching-transport` 의 생성기들은 최종 시각에 잡음을, $t=0$ 에 데이터를 두며 똑같은 공식이 그대로 쓰입니다.

<!--en:f988200a-->
선형 벡터장에서 대각합 적분은 $t\operatorname{tr}\mathbf A$ 이며, 사상 $e^{\mathbf At}$ 에 대한 :eqref:`eq_mdl-ode-discrete-cov` 의 식과 :eqref:`eq_mdl-ode-cnf-likelihood` 의 식을 비교하면 $\log\det e^{\mathbf At}=t\operatorname{tr}\mathbf A$ 를 얻습니다. 대각화 가능한 $\mathbf A=\mathbf V\boldsymbol\Lambda \mathbf V^{-1}$ 에서는 고윳값으로부터 한 줄 만에 같은 항등식이 나오며,

<!--en:8998433d-->
두 공식의 비교를 통해 대각화 가능 여부와 무관하게 모든 $\mathbf A$ 에 대해 성립함을 알 수 있습니다.

<!--en:df06a3de-->
이 명제는 한 번에 궤적 하나씩을 따라갑니다. 밀도 전체에 대해 한꺼번에 진술하면 똑같은 법칙이 유체역학의 연속 방정식이 되며, :numref:`sec_mdl-fokker-planck-probability-flow` 에서는 잡음이 덧붙이는 항과 함께 이를 유도합니다.

<!--en:0ca8b110-->
### 대각합 적분 검증하기

<!--en:40874600-->
선형 벡터장은 대각합이 상수이고 적분이 그저 $t\operatorname{tr}\mathbf A$ 일 뿐이어서 명제를 시험하기에는 너무 싱겁습니다. 경로를 따라 대각합이 계속 바뀌는 비선형 벡터장이라야 진짜 시험이 됩니다. 무작위 가중치와 은닉 유닛 $8$ 개를 가진 평면 벡터장 $\mathbf{f}(\mathbf{x})=\mathbf W_2\tanh(\mathbf W_1\mathbf{x}+\mathbf{b}_1)$ 을 택합시다. 야코비 행렬과 대각합을 명시적으로 적을 수 있습니다:

<!--en:c12583f6-->
여기서 대각합의 순환 성질 $\operatorname{tr}\big(\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1\big)=\operatorname{tr}\big(\mathrm{diag}(\mathbf{s})\,\mathbf W_1\mathbf W_2\big)$ 을 사용했습니다. 아래 셀은 RK4로 $T=1$ 까지 쌍 $(\mathbf{x},\int\operatorname{tr}\mathbf J\,dt)$ 를 적분하며 경로를 기록합니다. 도중에 마주친 최소 대각합과 최대 대각합을 출력한 뒤, 흐름 사상 자체의 중심 유한 차분으로 계산한 흐름 사상 야코비 행렬 $D\Phi_T$ 의 $\log|\det D\Phi_T|$ 와 대각합 적분을 비교합니다.

<!--en:2b35f98d-->
대각합은 실제로 움직이며 첫 줄이 경로를 따라 대각합이 훑고 지나간 구간을 보여 줍니다. 구간 폭은 가중치 추출에 따라 달라지는데 보통 0.1 이상이며, 어떤 추출에서는 구간이 0을 포함하여 경로의 한 구간에서는 넓이를 팽창시키고 다른 구간에서는 압축하기도 합니다. 그럼에도 대각합 적분과 로그 행렬식은 솔버 및 유한 차분의 정밀도 한계인 여덟 자리 이상 일치합니다. 명제의 어디에도 선형성은 쓰이지 않았습니다.

<!--en:4394988b-->
### Hutchinson 대각합 추정량

<!--en:baad29a4-->
위에서 쓴 $\operatorname{tr}\mathbf J$ 공식은 1층 벡터장의 특수한 구조를 이용했습니다. 일반적인 신경망에서 대각합을 정확히 구하려면 $\mathbf J$ 의 대각 성분 $d$ 개가 필요하며 좌표마다 하나씩 총 $d$ 번의 역모드 패스가 듭니다. 대각합 덕분에 이미 $O(d^3)$ 행렬식이 $d$ 번의 패스로 줄어들었지만, 무작위 사영을 쓰면 이 $d$ 번의 패스를 단 한 번으로 줄여 잡음은 섞여 있어도 편향은 없는 추정치를 얻을 수 있습니다 :cite:`Hutchinson.1989`.

<!--en:a6b9d35a-->
**명제 (Hutchinson 추정량).** *임의의 행렬 $\mathbf M\in\mathbb{R}^{d\times d}$ 와 표준 가우스 벡터 또는 동일 확률의 독립 성분 $\pm1$ 을 갖는 라데마허(Rademacher) 벡터처럼 $\mathbb{E}[\boldsymbol\epsilon\boldsymbol\epsilon^\top]=\mathbf{I}$ 를 만족하는 임의의 확률벡터 $\boldsymbol\epsilon\in\mathbb{R}^d$ 에 대해,*

<!--en:3074738e-->
**증명.** 대각합의 순환 성질과 기댓값 밖으로 빠져나올 수 있게 해 주는 선형성에 의해 $\mathbb{E}[\boldsymbol\epsilon^\top \mathbf M\boldsymbol\epsilon]
=\mathbb{E}[\operatorname{tr}(\mathbf M\boldsymbol\epsilon\boldsymbol\epsilon^\top)]
=\operatorname{tr}(\mathbf M\,\mathbb{E}[\boldsymbol\epsilon\boldsymbol\epsilon^\top])
=\operatorname{tr}(\mathbf M)$ 입니다. $\blacksquare$

<!--en:1fd7b7eb-->
이 추정량은 $\boldsymbol\epsilon$ 을 시드로 넣어 $\mathbf{f}$ 를 한 번 역모드로 통과시키는 벡터–야코비 곱 $\boldsymbol\epsilon^\top \mathbf J$ 하나만으로 $\mathbf J$ 에 접근하며 야코비 행렬 자체는 전혀 만들지 않습니다. 은닉층 하나짜리 벡터장에서는 이 곱이 명시적으로 적히며,

<!--en:c53f2a8c-->
계산 비용은 $\mathbf{f}$ 를 한 번 평가하는 것과 비슷합니다. CNF는 벡터장을 평가할 때마다 이러한 곱을 하나씩 함께 평가하므로 가능도 계산에는 벡터장 평가당 역전파 패스 한 번만 추가됩니다. :citet:`Grathwohl.Chen.Bettencourt.ea.2018` 의 연구에서 FFJORD라 이름 붙인 기법이 바로 이것입니다.

<!--en:a2050259-->
명제는 프로브들에 대한 평균이 대각합으로 수렴한다고 말할 뿐 얼마나 빨리 수렴하는지는 말하지 않으며, 단일 프로브를 쓸 때는 그 분산이 핵심입니다. $\mathbf S=(\mathbf J+\mathbf J^\top)/2$ 라 두면 라데마허 프로브 하나의 분산은 $2\sum_{i\ne j}S_{ij}^2$ 이고 가우스 프로브 하나의 분산은 대각항까지 포함한 똑같은 합인 $2\sum_{i,j}S_{ij}^2$ 입니다(:exref:`ex_mdl-odes-solvers-hutchinson-variance` 참조). 대각합은 $\mathbf J$ 의 대각선만 보는데, 라데마허 프로브의 잡음은 오직 비대각 성분에서만 나옵니다.

<!--en:5ed4ca9a-->
대각합을 미리 예측할 수 있는 $d=50$ 차원 벡터장 위에서 추정량을 시험해 봅시다. $64$ 개 tanh 유닛의 무작위 1은닉층 부분에 원점으로 끌어당기는 항을 더한 $\mathbf{f}(\mathbf{x})=\mathbf W_2\tanh(\mathbf W_1\mathbf{x}+\mathbf{b}_1)-\mathbf{x}$ 입니다. 야코비 행렬은 $\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1-\mathbf{I}$ 이므로 당기는 항이 대각합에 $-50$ 을 기여하고 무작위 부분이 크기 1 정도의 숫자를 보탭니다. 당기는 항은 또한 모든 추정치에 $-\boldsymbol\epsilon^\top\boldsymbol\epsilon$ 을 더합니다. 라데마허 프로브에서는 이 값이 정확히 $-50$ 이므로 모든 잡음이 무작위 부분에서만 옵니다. 반면 가우스 프로브에서는 $\boldsymbol\epsilon^\top\boldsymbol\epsilon$ 자체가 확률변수이며 두 분산 공식이 그 비용을 정확히 일러 줍니다. 두 분산은 대각항 $2\sum_iS_{ii}^2$ 만큼 차이나는데 여기서 모든 $S_{ii}=J_{ii}$ 가 $-1$ 근처이므로 가우스 프로브의 분산이 라데마허 프로브보다 약 $2\cdot50=100$ 만큼 더 커야 합니다. 아래 셀은 두 종류의 프로브를 각각 $m=1000$ 개씩 뽑고 역모드로 각 $\boldsymbol\epsilon^\top\mathbf J$ 를 계산합니다.

<!--en:28dcd5a5-->
이제 $m = 1000$ 개의 라데마허(`E`) 및 가우스(`E_gauss`) 프로브 모두에 대해 `x`에서의 역모드 벡터–야코비 곱 $\boldsymbol\epsilon_k^\top \mathbf{J}$ 를 평가하고, 얻어진 대각합 추정치 $\boldsymbol\epsilon_k^\top \mathbf{J}\boldsymbol\epsilon_k$ 와 단일 프로브 표준 편차를 정확한 대각합 `tr_tanh - d`와 비교합니다:

<!--en:c4fc66f0-->
두 평균 모두 불편 추정량답게 정확한 대각합으로부터 표준 오차 몇 배 이내에 놓입니다. 라데마허 프로브 하나의 표준 편차는 대각합의 10분의 1 수준인 약 $5$ 입니다. 정확한 값을 구하려면 $50$ 번의 패스가 필요한 곳에서 역전파 단 한 번으로 대각합을 10% 정밀도로 잡아냅니다. 가우스 프로브 하나의 표준 편차는 약 $11$ 이며 $11^2-5^2=96$ 은 예측치 $100$ 에 가깝습니다. 라데마허 프로브는 어떤 경우에도 가우스 프로브보다 시끄럽지 않으며 여기서는 훨씬 조용합니다.

<!--en:87424c23-->
다만 10%라는 상대 오차는 추정량 자체의 성질이 아니라 이 특정 벡터장 덕분입니다. 원점으로 당기는 항이 없었다면 모든 라데마허 추정치가 정확히 $+50$ 만큼 평행이동하여 표준 편차는 여전히 $5$ 인데 대각합 자체는 크기 1 정도가 되므로 프로브 하나로는 거의 아무것도 알 수 없었을 것입니다. 고차원 모델이 두 경우 중 어느 쪽을 닮았는지는 :exref:`ex_mdl-odes-solvers-hutchinson-variance` 의 주제입니다.

<!--en:f0b08144-->
가능도 계산에는 대각합 하나가 아니라 궤적을 따르는 적분 $\int_0^T\operatorname{tr}\mathbf J\,dt$, 즉 솔버 스텝당 하나씩의 추정치가 필요하며 프로브를 공급하는 방식은 두 가지입니다. 적분 내내 하나의 프로브를 고정해 쓰거나, 매 스텝 새 프로브를 뽑는 것입니다. 어떤 결과가 예상될까요? 고정된 프로브는 합 $\sum_nh\,\mathbf J(\mathbf x_n)$ 을 단일 행렬로 보아 대각합을 한 번 추정하므로 $N$ 이 얼마든 단일 추정의 잡음이 그대로 남습니다. 반면 새 프로브들은 각각 $h=1/N$ 가중치가 곱해진 독립 오차를 내므로 합의 잡음이 $1/\sqrt N$ 처럼 줄어듭니다. 다음 셀은 같은 벡터장의 오일러 궤적 하나를 $N=10$, $100$, $1000$ 스텝으로 $T=1$ 까지 따라가며 위에 적은 명시적 곱으로 $\boldsymbol\epsilon^\top\mathbf J$ 를 구해 라데마허 프로브로 각 정책을 $200$ 번씩 반복합니다.

<!--en:913446d5-->
정확한 적분은 다시 $-50$ 근처이며 두 정책의 표본 평균 모두 표본 오차 범위 안에서 이와 일치합니다. 어느 쪽이든 추정량은 불편 추정량입니다. 산포 역시 예측 그대로입니다. 고정 프로브의 표준 편차는 모든 $N$ 에서 약 $5$ 에서 $6$ 사이입니다. 새 프로브는 $N=10$ 에서 $1.5$~$1.8$, $N=100$ 에서 약 $0.5$~$0.6$, $N=1000$ 에서 $0.2$ 바로 아래로, 매 행마다 고정 프로브 값을 $\sqrt N$ 으로 나눈 값입니다.

<!--en:d6fa6158-->
$N=1000$ 에서 새 프로브는 비용은 똑같은데도 약 서른 배나 조용합니다. 그렇다면 도대체 왜 프로브를 고정해 쓸까요? 프로브를 고정해야 솔버가 푸는 문제가 상미분방정식으로 남기 때문입니다. $\boldsymbol\epsilon$ 을 고정하면 추정치 $\boldsymbol\epsilon^\top\mathbf J(\mathbf{x})\boldsymbol\epsilon$ 이 상태의 결정론적 함수가 되므로 어떤 솔버든 적용할 수 있고, 적응형 솔버가 오차를 제어할 수 있으며, 수반 방정식이 그레이디언트를 줍니다. 반면 평가할 때마다 새 프로브를 뽑으면 우변이 잡음이 되어 버리므로 두 평가값을 비교해 스텝 크기를 조절하는 적응형 솔버는 그저 두 무작위 추출을 비교하는 꼴이 됩니다. 앞선 셀에서 새 프로브를 쓸 수 있었던 까닭은 오일러 스텝들을 미리 고정해 두었기 때문입니다. FFJORD는 프로브를 고정하고 그 잡음을 감수합니다.

<!--en:9e9bfc2e-->
훈련은 그 잡음을 충분히 감당할 수 있습니다. 훈련에는 정확한 가능도가 아니라 불편 추정 가능도만 있으면 되기 때문입니다. 추정치가 로그 가능도에 선형으로 들어가므로 추정된 로그 가능도와 그 그레이디언트도 모두 불편 추정량이며 확률적 경사 하강법에는 그 이상이 필요하지 않습니다(:numref:`sec_mdl-stochastic-gradient-methods`). 미니배치 자체의 잡음이 그러하듯 프로브의 잡음도 미니배치와 훈련 반복에 걸쳐 평균화됩니다. 다만 고정 프로브 하나로는 개별 점 하나의 정확한 가능도를 구할 수 없습니다. 로그 가능도에서 $5$ 만큼의 오차는 밀도에서 $e^5\approx150$ 배 차이이므로, 평가 시에는 여러 프로브를 평균 내거나 고정 스텝 격자를 따라 새 프로브들을 뽑거나 정확한 대각합을 직접 계산합니다.

<!--en:879b4963-->
이 절에서 잡음이 자리 잡은 곳은 오직 프로브뿐이었고 궤적 자체는 결정론적이었습니다. 반면 확산 모델은 매 스텝 상태 자체에 새로운 잡음을 더하며, $\sqrt{h}$ 처럼 스케일링되는 증분은 이 절이 의지했던 테일러 전개를 깨뜨립니다. 그러한 방정식을 적분하려면 고유한 미적분학이 필요합니다(:numref:`sec_mdl-sdes`).

<!--en:30ac03ff-->
## 요약

<!--en:96efdf57-->
잔차 블록은 오일러 한 스텝이며, 단일 벡터장에서 스텝을 줄여 가면 정확한 흐름이 가역이고 스텝 수를 솔버에 맡기는 신경망 ODE가 됩니다. 두 이점 모두 한계가 있습니다. $\mathbb{R}$ 위에서 흐름은 순서를 보존하므로 $x\mapsto-x$ 에는 두 번째 차원이 필요하고, 오일러 열 스텝으로 훈련한 벡터장은 열 스텝 프로그램에 맞춰지는 반면 RK4로 훈련한 벡터장은 네 배의 벡터장 평가를 치르고 흐름 자체에 맞춰집니다. $\mathbf{x}(T)$ 에 걸린 손실의 그레이디언트는 궤적을 따라 $(\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a}$ 를 적분한 값이며, 여기서 수반 상태 $\mathbf{a}$ 는 $\nabla\ell(\mathbf{x}(T))$ 로부터 역방향 선형 ODE를 풉니다. 오일러 역전파는 프로그램에 대해 정확하고 이 연속 그레이디언트로부터 $O(h)$ 이내에 놓입니다. 상태를 역방향으로 재적분하면 메모리는 절약되지만 비율 $\lambda$ 로 감쇠하는 모드에 대해 저장 오차가 $e^{\lambda T}$ 배 증폭됩니다. 궤적을 따라 $\tfrac{d}{dt}\log p_t=-\operatorname{tr}\mathbf J$ 가 성립하여 이산 흐름이 행렬식을 요구하는 자리에 대각합이 들어갑니다. Hutchinson 추정량은 프로브당 벡터–야코비 곱 한 번으로 편향 없이 대각합을 얻으며, 그 잡음은 훈련 중에는 평균화되지만 단일 점의 가능도 평가에서는 그대로 남습니다.

<!--en:2294243a-->
## 연습 문제

<!--en:858e94b6-->
1. [code] **흐름이 표현할 수 없는 것.** ● 립시츠 상수가 $L$ 인 벡터장의 두 궤적은 $e^{-Lt}\|\mathbf{x}-\mathbf{y}\|\le\|\Phi_t(\mathbf{x})-\Phi_t(\mathbf{y})\|\le e^{Lt}\|\mathbf{x}-\mathbf{y}\|$ 를 만족하며(:numref:`sec_mdl-odes-solvers` 의 :exref:`ex_mdl-odes-solvers-trajectory-separation` 참조), :numref:`subsec_mdl-flow-order` 에서는 $\mathbb{R}$ 위의 어떤 흐름도 순서를 뒤집지 못함을 보였습니다 :cite:`Dupont.Doucet.Teh.2019`.
    1. $d=1$ 이라 합시다. 하한을 이용해 $\Phi_T$ 가 순증가 함수라는 두 번째 증명을 제시하고 $\Phi_T(1)-\Phi_T(-1)\ge2e^{-LT}$ 임을 보이십시오. 순서와 거리 두 진술 가운데 본문 명제가 주는 것은 어느 쪽이고 부등식 하한이 필요한 것은 어느 쪽입니까?
    1. 훈련 예제는 거리 $2$ 만큼 떨어진 원 위의 점 $(0,\pm1)$ 을 거리 $0.8$ 만큼 떨어진 $(1.5,\pm0.4)$ 로 옮깁니다. 립시츠 상수가 $L$ 인 벡터장의 정확한 시간-$T$ 흐름이 이를 수행하려면 $LT\ge\ln2.5\approx0.92$ 여야 하는 반면, $2$ 에서 $2.4$ 로 늘어나는 장축 조건은 $LT\ge\ln1.2$ 만 요구함을 보이십시오. 은닉층 하나짜리 tanh 벡터장은 $\tanh$ 가 $1$-립시츠이므로 $L\le\|\mathbf W_2\|_2\|\mathbf W_1\|_2$ 를 만족합니다. RK4로 훈련한 벡터장에 대해 이 상한을 계산하고 부등식이 성립하는지 확인하십시오.
    1. $\mathbb{R}$ 을 $x\mapsto(x,0)$ 으로 $\mathbb{R}^2$ 에 매장합시다. 시간-1 사상이 모든 $x$ 에 대해 $(x,0)$ 을 $(-x,0)$ 으로 보내는 모든 선형 벡터장 $\dot{\mathbf{x}}=\mathbf C\mathbf{x}$ 는 $e^{\mathbf C}=-\mathbf{I}$ 를 만족함을 보이십시오. *힌트: $e^{\mathbf C}$ 의 고윳값 $-1$ 은 실수가 아닌 $e^{\mu}=-1$ 인 $\mathbf C$ 의 고윳값 $\mu$ 에서 옵니다.* 궤적이 원이 아니라 타원인 그러한 벡터장을 하나 찾으십시오.
    1. 훈련 셀을 수정해 입출력 차원이 $1$ 인 벡터장과 오일러 스텝 $N=10$ 개로 $[-1,1]$ 의 등간격 점 $64$ 개 위에서 사상 $x\mapsto-x$ 를 적합하십시오. 훈련된 모델은 무엇을 출력하며, 손실이 훈련 전에 미리 예측할 수 있는 값에 안착하는 이유는 무엇입니까? 차원 $2$ 인 벡터장, 입력 $(x,0)$, 첫째 좌표에만 건 손실로 반복하십시오.
    1. 1차원 모델을 $N=1$, $h=1$ 로 한 번 더 훈련한 뒤 $N=1$ 과 크기 $h=0.01$ 인 $N=100$ 스텝에서 각각 평가하십시오. 두 결과를 본문 명제 및 조건 $hL<1$ 과 연결해 설명하십시오.
   :exlabel:`ex_mdl-odes-solvers-flow-expressivity`

<!--en:673b0e48-->
1. **누적 손실이 있는 수반 방정식.** ● 수반 방정식(:eqref:`eq_mdl-ode-adjoint` 및 :eqref:`eq_mdl-ode-adjoint-grad` 참조)은 끝점에만 걸린 손실을 다룹니다. :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` 의 운동 에너지 $\int_0^T\|\mathbf{f}(\mathbf{x}(t),\boldsymbol\theta,t)\|^2\,dt$ 같은 정칙화기는 궤적을 따라 비용을 누적합니다. 다음과 같이 둡시다:

   $$
   \mathcal{L} = \ell_T(\mathbf{x}(T)) + \int_0^T \ell(\mathbf{x}(t), \boldsymbol\theta, t)\,dt .
   $$

    1. :eqref:`eq_mdl-ode-adjoint` 의 변분 증명을 확장하여 수반 방정식에 소스 항이 붙어 $\mathbf{a}(T) = \nabla\ell_T(\mathbf{x}(T))$ 인 $\dot{\mathbf{a}} = -(\partial\mathbf{f}/\partial\mathbf{x})^\top\mathbf{a} - \nabla_{\mathbf{x}}\ell$ 이 되고, $\partial\mathcal{L}/\partial\boldsymbol\theta = \int_0^T \big((\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a} + \nabla_{\boldsymbol\theta}\ell\big)\,dt$ 임을 보이십시오.
    1. :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` 의 연구에서는 대신 $\dot{E} = \ell$, $E(0) = 0$ 인 좌표 $E$ 를 상태에 덧붙이고 끝점 손실에 $E(T)$ 를 더합니다. 확장된 상태 $(\mathbf{x},E)$ 에 :eqref:`eq_mdl-ode-adjoint` 의 식을 적용해 (a)의 결과가 그대로 재현됨을 보이십시오.
    1. 운동 에너지에서는 $\ell = \|\mathbf{f}\|^2$ 입니다. $\nabla_{\mathbf{x}}\ell$ 을 벡터–야코비 곱으로 적으십시오. 이때 수반 ODE 한 스텝에는 $\mathbf{f}$ 를 통과하는 역모드 패스가 몇 번 필요합니까?
   :exlabel:`ex_mdl-odes-solvers-running-loss-adjoint`

<!--en:7e8e8432-->
1. [code] **역방향 궤적 복원.** ● 연속 수반 기법은 $\mathbf{a}(t)$ 와 나란히 $\mathbf{x}(T)$ 로부터 $\mathbf{x}(t)$ 를 역방향 적분하여 순방향 상태 저장을 피할 수 있습니다. :numref:`sec_mdl-adjoint-method` 에서는 비율 $\lambda$ 로 감쇠하는 모드가 저장된 $\mathbf{x}(T)$ 의 오차 $\delta$ 를 $e^{\lambda T}\delta$ 로 증폭시킴을 확인했습니다.
    1. $\mathbf R$ 을 $0.6$ 라디안 회전 행렬이라 하고 $\mathbf C=\mathbf R\,\mathrm{diag}(-50,-1)\,\mathbf R^\top$ 이라 합시다. RK4 $2000$ 스텝(`rk4_step`을 넣은 `solve`)으로 $(1,1)$ 부터 시각 $T$ 까지 $\dot{\mathbf{x}}=\mathbf C\mathbf{x}$ 를 적분한 뒤, 음수 시간 지평을 주어 결과로부터 같은 시간만큼 역방향 적분하십시오. $T=0.25$, $0.5$, $1$, $2$ 에서 복원 오차를 보고하고 $e^{50T}\delta$ 의 성장과 비교하십시오. 어떤 $\delta$ 값이 들어맞습니까? 왜 본문의 $10^{-16}$ 보다 $10^{-17}$ 에 더 가깝습니까? *힌트: $\mathbf{x}(T)$ 좌표들의 크기가 얼마입니까?*
    1. 회전 없는 $\mathrm{diag}(-50,-1)$ 자체로 반복하십시오. $T=0.5$ 부터는 $\mathbf C$ 보다 시작점을 훨씬 더 정확하게 복원합니다. 이유는 무엇입니까?
    1. 활성화 체크포인팅(:numref:`subsec_activation_checkpointing`)은 궤적의 각 구간 시작점에 상태를 저장합니다. 혼합 방식은 구간 끝의 체크포인트로부터 역방향 적분해 구간 내부 상태들을 복원합니다. (a)의 행렬 $\mathbf C$ 에서 $\delta=10^{-16}$ 인 표류 $e^{50T}\delta$ 를 $10^{-8}$ 아래로 유지할 수 있는 최대 구간 길이는 얼마입니까?
   :exlabel:`ex_mdl-odes-solvers-backward-reconstruction`

<!--en:d7fbb18e-->
1. **잔차 스텝의 로그 행렬식.** ●● 순간 변수 변환(:eqref:`eq_mdl-ode-instant-cov` 참조)은 무한소 스텝들의 극한입니다. :citet:`Behrmann.Grathwohl.Chen.ea.2019` 의 가역 잔차 신경망에서처럼 유한 잔차 스텝 $F(\mathbf{x})=\mathbf{x}+\mathbf{g}(\mathbf{x})$ 에는 정확한 로그 행렬식이 필요합니다.
    1. $\mathbf{g}$ 가 상수 $c<1$ 로 립시츠라 합시다. $d=1$ 에서는 :numref:`subsec_mdl-flow-order` 의 한 줄 논증($hL<1$ 일 때 오일러 스텝은 증가 함수)으로부터 $F$ 가 순증가 함수, 곧 단사 함수임이 따릅니다. 일반적인 $d$ 에 대해 $F(\mathbf{x})=\mathbf{y}$ 를 $\mathbf{x}$ 에 대한 고정점 방정식으로 쓰고 피카르–린델뢰프 증명처럼 바나흐 고정점 정리를 적용해 $F$ 가 $\mathbb{R}^d$ 의 전단사 함수임을 보이십시오. 고정점 반복은 얼마나 빠르게 수렴합니까?
    1. $\mathbf{g}$ 의 야코비 행렬 $\mathbf J_{\mathbf{g}}$ 에 대해 $\|\mathbf J_{\mathbf{g}}\|\le c$ 임을 보이고 $\mathbf J_{\mathbf{g}}$ 의 고윳값들을 이용해 다음을 보이십시오:

       $$
       \log\det(\mathbf{I} + \mathbf J_{\mathbf{g}})
       = \sum_{k=1}^\infty \frac{(-1)^{k+1}}{k}\operatorname{tr}\big(\mathbf J_{\mathbf{g}}^k\big).
       $$

    1. 오일러 스텝에서는 $\mathbf{g}=h\mathbf{f}$, $\mathbf J_{\mathbf{g}}=h\mathbf J$ 입니다. $\log\det(\mathbf{I}+h\mathbf J)$ 를 :eqref:`eq_mdl-ode-cnf-likelihood` 의 식이 스텝마다 누적하는 항 $h\operatorname{tr}\mathbf J$ 와 비교하십시오. 스텝당 차이는 얼마나 크며 $T/h$ 스텝 전체에 걸쳐 누적된 총차이는 얼마나 큽니까?
    1. Hutchinson 추정량(:eqref:`eq_mdl-ode-hutchinson` 참조)은 $\operatorname{tr}(\mathbf J_{\mathbf{g}}^k)$ 을 $\boldsymbol{\epsilon}^\top \mathbf J_{\mathbf{g}}^k\boldsymbol{\epsilon}$ 으로 추정합니다. $K$ 개 항 뒤에서 끊은 급수는 프로브당 몇 번의 벡터–야코비 곱이 듭니까?
   :exlabel:`ex_mdl-odes-solvers-residual-logdet`

<!--en:ffb74c1c-->
1. [code] **Hutchinson 추정량의 분산.** ● :eqref:`eq_mdl-ode-hutchinson` 의 추정량은 단일 프로브 $\boldsymbol{\epsilon}$ 에 대해 $\operatorname{tr}\mathbf M$ 을 $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}$ 으로 추정합니다. $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}=\boldsymbol{\epsilon}^\top \mathbf S\boldsymbol{\epsilon}$ 이 되도록 $\mathbf S=(\mathbf M+\mathbf M^\top)/2$ 라 둡시다.
    1. $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}$ 의 분산이 가우스 프로브에서는 $2\|\mathbf S\|_F^2$, 라데마허 프로브에서는 $2\sum_{i\neq j}S_{ij}^2$ 임을 보이십시오. 어떤 행렬에서 단일 라데마허 프로브가 오차 없이 정확합니까?
    1. Hutchinson 실험의 가중치와 점으로부터 인력 항이 있는 벡터장의 야코비 행렬 $\mathbf J=\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1-\mathbf{I}$($50\times50$ 행렬)를 명시적으로 구성하십시오. 두 분산을 계산하고 그 제곱근을 실험이 출력한 단일 프로브 표준 편차 두 값과 비교하십시오. 표준 오차 $0.01$ 을 얻으려면 각 분포마다 프로브가 몇 개씩 필요합니까?
    1. CNF에서 $\mathbf M$ 은 차원 $d$ 의 야코비 행렬 $\partial\mathbf{f}/\partial\mathbf{x}$ 입니다. 모든 성분의 크기가 비슷하다고 가정합시다. 대각 성분들이 같은 부호를 공유할 때와 부호가 무작위일 때 단일 프로브의 상대 표준 오차 $\sqrt{\textrm{Var}}/|\operatorname{tr}\mathbf M|$ 은 각각 $d$ 에 따라 어떻게 스케일링됩니까?
    1. 훈련 중에는 미니배치의 $B$ 개 점마다 각자의 궤적과 각자의 고정 프로브를 갖습니다. 평균 로그 가능도의 잡음은 $B$ 에 어떻게 의존합니까? 어떤 $B$ 에서 그 잡음이 $N=100$ 스텝 새 프로브를 쓴 점 하나의 잡음과 같아집니까?
   :exlabel:`ex_mdl-odes-solvers-hutchinson-variance`

<!--en:f0af9483-->
1. [code] **이산 수반과 연속 수반.** ●● 솔버 역전파는 실행된 프로그램을 미분하는 반면 수반 ODE(:eqref:`eq_mdl-ode-adjoint` 참조)에 적용한 솔버는 정확한 흐름의 그레이디언트를 근사합니다 :cite:`Kidger.2022`. 야코비 행렬이 $\mathbf J(\mathbf{x})=\partial\mathbf{f}/\partial\mathbf{x}$ 이고 순방향 상태가 $\mathbf{x}_n$ 인 자율 벡터장에 대해 두 점화식을 한 스텝씩 비교해 봅시다.
    1. 전진 오일러에서 이산 수반(:eqref:`eq_mdl-ode-discrete-adjoint` 참조)은 $\mathbf{a}_n=(\mathbf{I}+h\mathbf J(\mathbf{x}_n))^\top\mathbf{a}_{n+1}$ 을 계산하는 반면, $t_{n+1}$ 에서 $t_n$ 으로 거슬러 밟는 수반 ODE의 양해법 오일러 스텝은 $\mathbf{a}_n=\mathbf{a}_{n+1}+h\mathbf J(\mathbf{x}_{n+1})^\top\mathbf{a}_{n+1}$ 을 계산합니다. 매끄러운 $\mathbf{f}$ 에 대해 두 업데이트 차이의 상한을 구하십시오. 선형 벡터장에서는 두 점화식이 일치하며 본문에서는 그때 흐름 그레이디언트와의 간극이 곧 오일러 자체의 오차라고 했습니다. 스칼라 프로그램 $x_N=(1+h\theta)^Nx_0$ 에서 이를 정밀하게 확인하십시오. 점화식이 본문에서 구한 그레이디언트 $T\,x_N^2/(1+h\theta)$ 를 계산하며 이 값이 $T\,x(T)^2\big(1-h\theta(1+\theta T)\big)+O(h^2)$ 과 같음을 보이십시오.
    1. $\mathbf{u}_n=\mathbf{x}_n+h\mathbf{f}(\mathbf{x}_n)$ 인 Heun 한 스텝 $\mathbf{x}_{n+1}=\mathbf{x}_n+\tfrac{h}{2}\big[\mathbf{f}(\mathbf{x}_n)+\mathbf{f}(\mathbf{u}_n)\big]$ 을 미분하여 이산 수반 점화식을 구하십시오. 이 점화식이 $t_{n+1}$ 에서 $t_n$ 으로 가는 수반 ODE의 Heun 스텝에서 $\mathbf J(\mathbf{x}_{n+1})$ 을 $\mathbf J(\mathbf{u}_n)$ 으로 바꾼 식임을 보이십시오. 두 업데이트는 $h$ 의 몇 차에서 갈라집니까?
    1. 선형 벡터장 $\mathbf{f}(\mathbf{x})=\mathbf A\mathbf{x}$ 에서 RK4 한 스텝은 상태에 RK4 안정성 함수 $R(z)=1+z+z^2/2+z^3/6+z^4/24$ 를 대입한 $R(h\mathbf A)$ 를 곱합니다(:numref:`sec_mdl-euler-runge-kutta` 참조; 거기 실린 :exref:`ex_mdl-odes-solvers-rotating-modes` 에서는 허수축 위에서 이를 분석합니다). RK4의 이산 수반이 곧 수반 ODE의 RK4 스텝임을 보이십시오.
    1. `loss_and_grad_unrolled`의 오일러 스텝을 RK4 스텝으로 바꾸고 직접 짠 역방향 스윕 대신 중심 유한 차분으로 펼쳐진 손실의 그레이디언트를 계산하십시오. $N=5$, $10$, $20$, $40$, $80$ 스텝에서 연속 수반 그레이디언트 `g_cont`와의 간극을 측정하십시오. `g_cont`를 계산하는 사다리꼴 공식은 `n_quad = 2000` 구간을 써서 약 $10^{-7}$ 까지만 정확하므로 먼저 이 격자부터 촘촘하게 늘리십시오. 측정되는 기울기는 얼마이며, 차수 $p$ 인 솔버를 통해 계산한 그레이디언트는 몇 차 정확도를 물려받습니까?
   :exlabel:`ex_mdl-odes-solvers-re-derive-adjoint-equations`

<!--en:cd6fda23-->
1. [code] **리우빌 공식.** ●● 순간 변수 변환은 궤적을 따라 밀도를 추적했습니다. 이 연습 문제에서는 흐름 사상 자체의 야코비 행렬 $\mathbf M(t)=D\Phi_t(\mathbf{x}_0)$ 를 통해 이를 두 번째 방식으로 증명합니다.
    1. $\tfrac{d}{dt}\Phi_t(\mathbf{x}_0)=\mathbf{f}(\Phi_t(\mathbf{x}_0),t)$ 를 $\mathbf{x}_0$ 로 미분하여 $\mathbf M(0)=\mathbf{I}$ 인 변분 방정식 $\dot{\mathbf M}=\mathbf J(\mathbf{x}(t),t)\,\mathbf M$ 을 얻으십시오.
    1. 가역 $\mathbf M(t)$ 에 대해 야코비 공식 $\tfrac{d}{dt}\det \mathbf M=\operatorname{tr}(\mathbf M^{-1}\dot{\mathbf M})\det \mathbf M$ 을 증명하십시오. *힌트: $\det \mathbf M(t+h)=\det \mathbf M(t)\,\det\big(\mathbf{I}+h\mathbf M^{-1}\dot{\mathbf M}+O(h^2)\big)$ 으로 쓰고 본문 보조정리를 적용하십시오.*
    1. $\log|\det D\Phi_T(\mathbf{x}_0)|=\int_0^T\operatorname{tr}\mathbf J(\mathbf{x}(t),t)\,dt$ 임을 결론짓고 전단사 함수 $\Phi_T$ 에 이산 변수 변환(:eqref:`eq_mdl-ode-discrete-cov` 참조)을 적용해 :eqref:`eq_mdl-ode-cnf-likelihood` 의 식을 유도하십시오. 선형 벡터장에서는 이 결과가 :eqref:`eq_mdl-ode-jacobi` 의 공식이 됩니다.
    1. 대각합 적분을 검증하는 셀에서(Hutchinson 실험이 가중치 변수명을 덮어쓰기 전에) :numref:`sec_mdl-continuous-normalizing-flows` 의 $8$ 유닛 tanh 벡터장과 나란히 RK4로 $\dot{\mathbf M}=\mathbf J\mathbf M$ 을 적분하고, $\log|\det \mathbf M(1)|$ 을 그 셀이 출력하는 대각합 적분 및 로그 행렬식과 비교하십시오.
   :exlabel:`ex_mdl-neural-odes-liouville`

<!--en:d7268f3f-->
[토론](https://d2l.discourse.group/t/36868)

<!--en:089815a4-->
신경망 ODE, 수반 민감도 및 연속 흐름<br>**연속 깊이 ResNet · 폰트랴긴 수반 ODE · 리우빌 대각합 규칙 · Hutchinson FFJORD**

<!--en:7b8ccb28-->
::: {.slide title="이산 정규화 흐름이 O(d³) 장벽에 부딪히는 이유"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:c0c27b4b-->
가역 이산 층 $\mathbf{g} : \mathbb{R}^d \to \mathbb{R}^d$ 를 최대가능도로 훈련하려면 야코비 행렬식이 필요합니다:

<!--en:adfa5c5d-->
- **$O(d^3)$ 행렬식 장벽:** $32 \times 32$ RGB 이미지($d = 3072$)에서 $\det\mathbf{J}_{\mathbf{g}}$ 는 층당 $\approx 2 \times 10^{10}$ FLOPs가 들어 삼각/결합 층 제약을 강제합니다.

<!--en:110c1108-->
- **연속 시간 탈출구:** 이산 층을 $\dot{\mathbf{x}} = \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ 로 바꾸면 $\log|\det\mathbf{J}|$ 가 1회 VJP로 불편 추정되는 **대각합** 적분 $-\int_0^T \operatorname{tr}(\mathbf{J})\,dt$ 로 바뀝니다.

<!--en:8aae0207-->
::: {.slide title="전진 오일러 이산화로서의 잔차 신경망"}

<!--en:9d2ab3cf-->
[ResNet에서 ODE로]{.kicker}

<!--en:e1dec338-->
잔차 블록을 ODE의 전진 오일러 스텝 옆에 나란히 놓으면 ResNet이 단위 스텝 크기 $h = 1$ 인 이산 동역학계임이 드러납니다:

<!--en:5ab5a57a-->
- **이산 잔차 블록 ($l = 0, \ldots, L-1$):**
  $$\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}_{\boldsymbol{\theta}_l}(\mathbf{x}_l)$$

<!--en:e82272b9-->
- **전진 오일러 스텝 ($t_n = nh$):**
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}(\mathbf{x}_n, t_n)$$

<!--en:d697a073-->
- **스텝과 흐름의 정성적 간극:** $\dot{x} = -x$ 에서 정확한 흐름 $\Phi_t(x) = e^{-t}x$ 는 모든 $t \in \mathbb{R}$ 에서 매끄러운 전단사 함수인 반면, $h = 1$ 인 오일러 한 스텝은 $x \mapsto x - x = 0$ 으로 $\mathbb{R}$ 전체를 원점으로 붕괴시킵니다.

<!--en:a6b72098-->
::: {.slide title="신경망 ODE 극한: 네 가지 이점과 네 가지 함정"}

<!--en:e87e59a5-->
[연속 모델]{.kicker}

<!--en:14312d2d-->
연속 극한 $\mathbf{x}(T) = \mathbf{x}_0 + \int_0^T \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}(t), t)\,dt$ 를 취하면 네 가지 이론적 이점과 네 가지 실용적 함정이 맞바뀌게 됩니다:

<!--en:a30a93f2-->
- **1. 전단사 흐름 $\Phi_T$** $\leftrightarrow$ 교차하지 않는 경로가 1차원 순서를 보존함.

<!--en:dd33f6ba-->
- **2. 적응형 테스트 솔버** $\leftrightarrow$ 거친 오일러 훈련은 이산 프로그램에 과적합됨.

<!--en:7418d847-->
- **3. $O(1)$ 메모리 수반 ODE** $\leftrightarrow$ 역방향 상태 재적분이 반올림 오차를 $e^{\lambda T}$ 배 증폭함.

<!--en:decef7ec-->
- **4. 대각합 가능도 $-\operatorname{tr}(\mathbf{J})$** $\leftrightarrow$ Hutchinson 프로브가 몬테카를로 분산을 보탬.

<!--en:1109e72b-->
::: {.slide title="함정 1: 직선 위의 연속 흐름은 순서를 보존한다"}

<!--en:00351b3f-->
[위상적 표현력]{.kicker}

<!--en:795a5d87-->
립시츠 ODE의 궤적들은 시공간에서 교차할 수 없으므로 1차원 신경망 ODE는 1스텝 잔차 블록보다 표현력이 엄밀히 떨어집니다:

<!--en:c6a0cba0-->
- **$\mathbb{R}$ 위의 순단조성:** $x < y$ 이면 $\dot{z} = f(z, t)$ 아래 두 궤적이 절대 만날 수 없으므로(교차점에서 역방향 피카르–린델뢰프 유일성 적용) 모든 $T > 0$ 에서 $\Phi_T(x) < \Phi_T(y)$ 입니다.

<!--en:9ddf84aa-->
- **반사 $x \mapsto -x$ 가 1차원에서 실패하는 이유:** $-1$ 과 $+1$ 을 맞바꾸면 순서가 뒤집힙니다. $f(x) = -2x$ 인 이산 잔차 스텝 $x + f(x)$ 는 $hL = 2 > 1$ 이 교차점을 훌쩍 뛰어넘기 때문에 $x \mapsto -x$ 를 달성합니다.

<!--en:48e010a7-->
- **2차원 증강 해법:** $x \mapsto (x, 0) \in \mathbb{R}^2$ 로 매장한 뒤 $\dot{\mathbf{x}} = \pi\mathbf{K}\mathbf{x}$ 로 회전시키면 $\Phi_1 = e^{\pi\mathbf{K}} = -\mathbf{I}$ 가 되어 반원을 따라 교차 없이 $(x, 0) \to (-x, 0)$ 으로 옮깁니다.

<!--en:4505c23d-->
::: {.slide title="이산화 후 최적화: 솔버를 통한 훈련"}

<!--en:aec61804-->
[훈련 설정]{.kicker}

<!--en:31dc0fee-->
단위원 위의 점 $64$ 개를 중심 $(1.5, 0)$, 반축 $(1.2, 0.4)$ 인 타원으로 사상하기 위해 **오일러** 또는 **RK4**의 펼쳐진 $N = 10$ 스텝($h = 0.1$)을 직접 거슬러 역전파하여 32유닛 `tanh` 신경망을 훈련합니다:

<!--en:87472d31-->
훈련에 사용한 10스텝 목적 함수 기준으로 보면 두 실행 모두 끝점 MSE를 $O(1)$ 에서 $10^{-5}$ 아래로 줄입니다.

<!--en:365e1832-->
::: {.slide title="함정 2: 연속 흐름을 배웠는가, 프로그램을 배웠는가?"}

<!--en:50dded7f-->
[테스트 시점 세분화]{.kicker}

<!--en:6069aa9b-->
참 연속 시간-1 흐름에 다가가도록 더 촘촘한 스텝 수($Nh = 1$ 을 유지한 채 $N = 100$ 및 $N = 1000$)에서 훈련된 벡터장을 평가하거나 순방향–역방향 왕복 가역성을 시험하면 어떻게 될까요?

<!--en:8f14f44b-->
- **오일러는 10스텝 프로그램을 학습함:** 스텝 크기를 줄이면 오일러로 훈련한 신경망은 오히려 *나빠집니다*(오차가 $9 \times 10^{-4}$ 에서 $2 \times 10^{-2}$ 로 급증). 가중치가 거친 $h = 0.1$ 절단 오차를 보상하도록 맞추어졌기 때문입니다.

<!--en:801b1b5b-->
- **RK4는 참 흐름을 학습함:** RK4 10스텝은 이미 작업 정밀도까지 정확했으므로 모든 스텝 수 $N \in \{10, 100, 1000\}$ 에서 끝점 오차가 같은 값(약 $10^{-3}$)에 머뭅니다.

<!--en:58243b4e-->
- **이산 왕복 오차:** 전진 오일러 $N$ 스텝 뒤 역방향 오일러 $N$ 스텝을 실행하면 $\mathbf{x}_0$ 에서 $O(h) = O(1/N)$($5.5 \times 10^{-2} \to 5.5 \times 10^{-4}$)만큼 벗어납니다.

<!--en:0d3a0d4e-->
::: {.slide title="연속 벡터장을 훈련하는 세 가지 패러다임"}

<!--en:1498b5e7-->
[계산 트레이드오프]{.kicker}

<!--en:b9133b2a-->
- **펼쳐진 전진 오일러 ($N = 10$):** 순전파 $10$ 회 $+ 10$ 회 역전파 평가와 $O(N)$ 메모리가 들지만 거친 10스텝 이산화에 적합됩니다(테스트 시 $N$ 을 늘리면 오차 증가).

<!--en:fbecd518-->
- **펼쳐진 고전적 RK4 ($N = 10$):** 순전파 $40$ 회 $+ 40$ 회 역전파 평가가 들며 모든 테스트 솔버에 걸쳐 참 연속 흐름을 $O(h^4)$ 까지 맞춥니다.

<!--en:3732bd81-->
- **스코어 및 플로 매칭 ( §§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}):** 훈련 루프에 ODE 솔버를 두지 않고 **순전파 1회 + 역전파 1회 평가**와 $O(1)$ 메모리로 닫힌 형태 타깃에 직접 회귀합니다.

<!--en:1240b7f9-->
::: {.slide title="연속 역전파: 수반 상태 a(t)"}

<!--en:7136f201-->
[수반 기법]{.kicker}

<!--en:5ef57e8d-->
이산 신경망에서 역모드 자동 미분은 민감도 $\mathbf{a}_l = \frac{\partial\mathcal{L}}{\partial\mathbf{x}_l}$ 를 층 $l+1$ 에서 층 $l$ 로 역전파합니다. 연속 시간에서는 모든 순간 $t \in [0, T]$ 에서 **수반 상태**를 추적합니다:

<!--en:4c731ce5-->
- **스칼라 예제 ($\dot{x} = \theta x$, $x(0) = x_0$, $\mathcal{L} = \frac{1}{2}x(T)^2$):**
  - **직접 미분:** $x(T) = e^{\theta T}x_0$ 이므로 $\frac{\partial\mathcal{L}}{\partial\theta} = x(T)\frac{\partial x(T)}{\partial\theta} = T\,x(T)^2$($\theta = T = x_0 = 1$ 에서 $= e^2 \approx 7.389$)입니다.
  - **수반 관점:** 시각 $t$ 의 상태 섭동 $\delta x(t)$ 는 시각 $T$ 까지 남은 흐름 $e^{\theta(T-t)}$ 배로 증폭되므로 $a(t) = e^{\theta(T-t)}x(T)$ 이며 역방향 ODE $\dot{a}(t) = -\theta a(t)$ 를 만족합니다.

<!--en:23fef549-->
::: {.slide title="스칼라 수반 기하학: 일정한 곱 a(t)x(t)"}

<!--en:dcd3b746-->
[수반 기하학]{.kicker}

<!--en:f47ab2d5-->
매개변수 섭동 $\delta\theta$ 가 순간 $t$ 의 속도를 $\frac{\partial f}{\partial\theta}\delta\theta = x(t)\delta\theta$ 만큼 밀어 주면 수반 상태 $a(t)$ 가 이를 $\mathcal{L}$ 에 미치는 최종 영향으로 변환합니다:

<!--en:e18ecb4d-->
- **순방향 상태 성장:** $x(t) = e^{\theta t}x_0$ 는 $t = 0$ 에서 $T$ 까지 지수적으로 커집니다.

<!--en:9ae4bb02-->
- **역방향 수반 감쇠:** $a(t) = e^{\theta(T-t)}x(T)$ 는 $T$ 에서 $0$ 으로 갈 때 커집니다(왼쪽에서 오른쪽으로 읽으면 같은 비율로 줄어듦).

<!--en:58c0ff51-->
- **곱에서의 정확한 상쇄:**
  $$\frac{\partial\mathcal{L}}{\partial\theta} = \int_0^T a(t)\,\frac{\partial f}{\partial\theta}(x(t), \theta)\,dt = \int_0^T x(T)^2\,dt = T\,x(T)^2$$

<!--en:c5422a85-->
::: {.slide title="폰트랴긴의 연속 수반 방정식"}

<!--en:d0c01ef8-->
[일반 정리]{.kicker}

<!--en:0ba99427-->
$\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)$ 와 끝점 손실 $\mathcal{L} = \ell(\mathbf{x}(T))$ 에 대해 수반 상태 $\mathbf{a}(t) = \frac{\partial\mathcal{L}}{\partial\mathbf{x}(t)}$ 와 매개변수 그레이디언트는 $\mathbf{a}(T) = \nabla\ell(\mathbf{x}(T))$ 로부터 시간을 거슬러 풀립니다:

<!--en:64fb8d88-->
- **스텝당 VJP 1회:** 두 곱 모두 $d \times d$ 야코비 행렬을 직접 만들지 않고 $\mathbf{a}(t)$ 를 시드로 넣은 표준 역모드 벡터–야코비 곱으로 계산됩니다.

<!--en:120cf72e-->
::: {.slide title="연속 수반 방정식의 변분 증명"}

<!--en:5d5ccc2a-->
[유도]{.kicker}

<!--en:ae603824-->
역방향 수반 ODE에는 왜 음의 부호와 전치 야코비 행렬 $-(\frac{\partial\mathbf{f}}{\partial\mathbf{x}})^\top$ 이 등장할까요?

<!--en:ab6a3122-->
1. **매개변수 섭동 ($\delta\boldsymbol{\theta}$) 선형화:** $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)$ 를 미분하면 $\delta\mathbf{x}(0) = \mathbf{0}$ 에서 출발한 궤적 섭동 $\delta\mathbf{x}(t)$ 의 진화가 나옵니다:
   $$\delta\dot{\mathbf{x}}(t) = \frac{\partial\mathbf{f}}{\partial\mathbf{x}}\,\delta\mathbf{x}(t) + \frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\,\delta\boldsymbol{\theta}$$

<!--en:001f8da6-->
2. **쌍 $\mathbf{a}(t)^\top\delta\mathbf{x}(t)$ 미분:** 곱 규칙에 의해 $\dot{\mathbf{a}} = -(\frac{\partial\mathbf{f}}{\partial\mathbf{x}})^\top\mathbf{a}$ 로 택하면 상태 결합 항들이 항등적으로 소거됩니다:
   $$\frac{d}{dt}\left(\mathbf{a}^\top\delta\mathbf{x}\right) = \dot{\mathbf{a}}^\top\delta\mathbf{x} + \mathbf{a}^\top\delta\dot{\mathbf{x}} = -\mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\delta\mathbf{x} + \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\delta\mathbf{x} + \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\delta\boldsymbol{\theta} = \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\delta\boldsymbol{\theta}$$

<!--en:642205c9-->
3. **$0$ 부터 $T$ 까지 적분:** $\delta\mathbf{x}(0) = \mathbf{0}$ 과 $\mathbf{a}(T)^\top\delta\mathbf{x}(T) = \delta\mathcal{L}$ 을 쓰면 $\delta\mathcal{L} = \left(\int_0^T \mathbf{a}(t)^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\,dt\right)\delta\boldsymbol{\theta}$ 를 얻습니다.

<!--en:dd12bc7a-->
::: {.slide title="이산화 후 최적화 대 최적화 후 이산화"}

<!--en:e06cfaa8-->
[이산 대 연속 수반]{.kicker}

<!--en:d4585228-->
- **이산화 후 최적화 (역전파):** $\mathbf{a}_n = (\mathbf{I} + h\mathbf{J}(\mathbf{x}_n))^\top\mathbf{a}_{n+1}$ 을 통해 $N$ 스텝 오일러 프로그램을 정확히 미분합니다($\sqrt{N}$ 스텝마다 체크포인트를 두면 약 $2\sqrt{N}$ 개 상태만 유지).

<!--en:3ab86c91-->
- **최적화 후 이산화 (연속 수반):** $\dot{\mathbf{a}} = -\mathbf{J}^\top\mathbf{a}$ 를 역방향 적분합니다. 체크포인트 없이 $\mathbf{x}(t)$ 를 역방향 재적분하면 수축 모드 $\lambda = 50$ 이 `fp64` 반올림 오차를 $e^{50T} \approx 5 \times 10^{21}$ 배 증폭시킵니다.

<!--en:42592fb6-->
::: {.slide title="2차원에서 이산 대 연속 수반 측정하기"}

<!--en:1b718c47-->
[수치 검증]{.kicker}

<!--en:07cedd21-->
$T = 2$ 에서 손실 $\mathcal{L} = \frac{1}{2}\|\mathbf{x}(T)\|^2$ 을 갖는 평면 나선 $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ 위에서 연속 수반 적분은 $\frac{\partial\mathcal{L}}{\partial\mathbf{A}} = \int_0^T \mathbf{a}(t)\mathbf{x}(t)^\top\,dt$ 입니다:

<!--en:d7204d29-->
::: {.slide title="함정 3: 역방향 적분은 표류를 e^(λT)배 증폭한다"}

<!--en:0b618086-->
[메모리 대 수치 표류]{.kicker}

<!--en:29a0a0e2-->
역방향 수반 패스에서 야코비 행렬 $\mathbf{J}(\mathbf{x}(t))$ 를 평가하려면 순방향 상태 $\mathbf{x}(t)$ 가 필요합니다. 순방향 테이프를 버리고 $O(1)$ 메모리로 $\mathbf{x}(T)$ 에서 $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, t)$ 를 역방향 재적분하면 무슨 문제가 생길까요?

<!--en:cd8dfc72-->
- **순방향 수축 = 역방향 폭발:** 안정한 순방향 모드 $\dot{x} = -\lambda x$($\lambda > 0$)는 $T$ 에서 $0$ 으로 거슬러 적분할 때 불안정한 역방향 모드 $\dot{x} = +\lambda x$ 로 돌변합니다.

<!--en:91ce63f4-->
- **Float64 반올림 오차의 파국적 증폭:** 강성 모드 $\lambda = 50$ 에서 저장된 끝 상태 $\mathbf{x}(T)$ 에 섞인 크기 $\delta \approx 10^{-16}$ 의 `float64` 반올림 오차는 $e^{50T}\delta$ 로 불어납니다:
  - $T = 0.25$: 표류 $e^{12.5} \cdot 10^{-16} \approx 2.7 \times 10^{-11}$.
  - $T = 1.00$: 표류 $e^{50} \cdot 10^{-16} \approx 5 \times 10^{5}$(궤적과 그레이디언트가 완전히 파괴됨).

<!--en:97aa55fa-->
**시스템 모범 사례:** $\sqrt{N}$ 스텝마다 **활성화 체크포인팅**을 곁들인 **이산화 후 최적화**(솔버 역전파)를 쓰십시오. $N = 1000$ 에서 $2\sqrt{N} \approx 63$ 개의 상태만 저장하고 구간들을 시간 *순방향*으로 재계산하므로 어떤 모드도 안정 방향을 거슬러 적분되지 않습니다.

<!--en:59a580f8-->
::: {.slide title="리우빌 방정식: 순간 변수 변환"}

<!--en:f63dcac2-->
[연속 정규화 흐름]{.kicker}

<!--en:f51b625b-->
짧은 스텝 $h$ 동안 흐름 야코비 행렬 $\mathbf{I} + h\mathbf{J} + o(h)$ 는 $\det(\mathbf{I} + h\mathbf{J}) = 1 + h\operatorname{tr}(\mathbf{J}) + O(h^2)$ 을 만족합니다. $h \to 0$ 을 취하면 **리우빌 대각합 규칙**을 얻습니다:

<!--en:a28eef25-->
- **$O(d^3)$ 행렬식 제거:** 일차 대각합만으로 궤적을 따라 로그 밀도를 적분합니다.

<!--en:e530ae49-->
::: {.slide title="부피 수축과 밀도 변화로서의 발산"}

<!--en:9914b045-->
[기하학적 직관]{.kicker}

<!--en:fffe81dd-->
$0$ 부터 $T$ 까지 $-\operatorname{tr}(\mathbf{J})$ 를 적분하면 $O(d^3)$ 층별 로그 행렬식들의 합이 단일 경로 적분으로 대체됩니다:

<!--en:277c5376-->
- **선형 특수 사례 (야코비 공식):** $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ 에서 $\det(e^{\mathbf{A}t}) = e^{t\operatorname{tr}\mathbf{A}}$ 입니다. 수축 나선($\operatorname{tr}\mathbf{A} = -0.5 - 0.5 = -1$)에서는 $t = 1.2$ 일 때 원판 넓이가 $e^{-1.2} \approx 0.30$ 배로 줄어드는 동안 각 궤적을 따르는 밀도는 $e^{+1.2} \approx 3.32$ 배로 높아집니다.

<!--en:c98c53ce-->
::: {.slide title="비선형 흐름을 따르는 대각합 적분 검증"}

<!--en:1b718c47-2-->
[수치 검증]{.kicker}

<!--en:3915a277-->
비선형 8유닛 `tanh` 벡터장 $\mathbf{f}(\mathbf{x}) = \mathbf{W}_2\tanh(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1)$ 에서 발산 $\operatorname{tr}\mathbf{J}(\mathbf{x})$ 는 궤적을 따라 연속적으로 변하지만, RK4 시간 적분은 유한 차분 로그 행렬식 $\log|\det D\Phi_1(\mathbf{x}_0)|$ 과 8자리까지 일치합니다:

<!--en:178fed37-->
::: {.slide title="Hutchinson 대각합 추정량과 FFJORD"}

<!--en:892c09d3-->
[확률적 대각합 추정]{.kicker}

<!--en:b3110c1f-->
$\mathbb{E}[\boldsymbol{\epsilon}\boldsymbol{\epsilon}^\top] = \mathbf{I}$ 인 임의의 등방성 프로브 $\boldsymbol{\epsilon}$ 에 대해 **Hutchinson 추정량**은 역모드 VJP **단 한 번**으로 $\operatorname{tr}(\mathbf{J})$ 를 추정합니다:

<!--en:29a8ec71-->
- **라데마허($\epsilon_i \in \{\pm 1\}$)가 가우스보다 우월함:** 결정론적으로 $\epsilon_i^2 \equiv 1$ 이므로 라데마허 프로브는 **대각 분산이 0**입니다($2\sum_{i \neq j} S_{ij}^2$ 대 가우스 $2\sum_{i,j} S_{ij}^2$).

<!--en:e45d9dfc-->
::: {.slide title="d = 50에서 라데마허 대 가우스 프로브 벤치마킹"}

<!--en:6326b828-->
[추정량 분산]{.kicker}

<!--en:65c12617-->
$d = 50$ 차원 $\mathbf{f}(\mathbf{x}) = \mathbf{W}_2\tanh(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) - \mathbf{x}$ 에서 $-\mathbf{x}$ 인력 항은 모든 대각 성분 $J_{ii}$ 에 $-1$ 을 기여합니다($\operatorname{tr}\mathbf{J} \approx -50$). 라데마허 프로브는 결정론적으로 $\boldsymbol{\epsilon}^\top\boldsymbol{\epsilon} = d = 50$ 이므로 가우스 프로브가 겪는 $2\sum_i J_{ii}^2 \approx 100$ 만큼의 대각 분산 손해를 피합니다:

<!--en:ff1dd51c-->
::: {.slide title="함정 4: 경로 위의 고정 프로브 대 새 프로브"}

<!--en:49ab8b88-->
[FFJORD 설계 트레이드오프]{.kicker}

<!--en:126e6c22-->
$N$ 번의 솔버 스텝에 걸쳐 $\int_0^T \boldsymbol{\epsilon}^\top\mathbf{J}(\mathbf{x}(t))\boldsymbol{\epsilon}\,dt$ 를 적분할 때 궤적 전체에서 프로브 $\boldsymbol{\epsilon}$ 하나를 고정해야 할까요, 아니면 매 스텝 새 $\boldsymbol{\epsilon}_n$ 을 뽑아야 할까요?

<!--en:94dfc910-->
- **새 프로브 ($\text{SD} \propto 1/\sqrt{N}$):** 독립적인 스텝 오차들이 평균화되어 줄어들지만($N=10$ 에서 $1.7$ 이던 값이 $N=1000$ 에서 $0.17$ 로), ODE 우변에 백색 잡음을 주입해 적응형 스텝 크기 제어기를 망가뜨립니다.

<!--en:70f3774d-->
- **고정 프로브 (FFJORD 표준):** $\boldsymbol{\epsilon}$ 을 고정하면 증강 ODE가 결정론적이고 매끄럽게 유지되어 RK45와 수반 역전파를 그대로 쓸 수 있으며, 미니배치 SGD가 표본들과 훈련 반복에 걸쳐 $O(1)$ 프로브 분산을 평균화해 줍니다.

<!--en:30c238e5-->
::: {.slide title="가역 잔차 블록 대 연속 흐름"}

<!--en:d2e8dcc7-->
[이산 수축 급수]{.kicker}

<!--en:c32ff1ee-->
$h \to 0$ 연속 극한을 취하는 대신 이산 잔차 스텝 $F(\mathbf{x}) = \mathbf{x} + \mathbf{g}(\mathbf{x})$ 를 유지하면 어떻게 될까요?

<!--en:8a783be6-->
- **바나흐 수축 가역성 ($c < 1$):** $\mathbf{g}$ 가 립시츠 상수 $c = \|\mathbf{J}_{\mathbf{g}}\|_2 < 1$(스펙트럼 정규화)을 가지면 $\mathbf{x} = \mathbf{y} - \mathbf{g}(\mathbf{x})$ 가 수축 사상이 되어 $F$ 가 전역 전단사 함수가 되며 기하 속도 $c^k$ 의 고정점 반복으로 역함수가 계산됩니다.

<!--en:f9e34fbb-->
- **거듭제곱급수 로그 행렬식 (i-ResNet):** $\|\mathbf{J}_{\mathbf{g}}\|_2 \le c < 1$ 일 때 $\mathbf{J}_{\mathbf{g}}$ 의 고윳값들에서 $\log(1 + \lambda_i)$ 를 전개하면 이산 로그 행렬식이 무한 대각합 급수로 표현됩니다:
  $$\log\det(\mathbf{I} + \mathbf{J}_{\mathbf{g}}) = \sum_{k=1}^\infty \frac{(-1)^{k+1}}{k}\operatorname{tr}\!\left(\mathbf{J}_{\mathbf{g}}^k\right)$$

<!--en:87249839-->
- **연속 흐름이 이기는 이유:** 이산 가역 ResNet은 $\|\mathbf{J}_{\mathbf{g}}\|_2 < 1$ 제약을 걸고 급수 절단을 위해 층마다 $K$ 번의 순차적 VJP를 치러야 하지만, 연속 정규화 흐름은 립시츠 상한 없이 **오직 $k = 1$ 선형 대각합 항** $h\operatorname{tr}(\mathbf{J})$ 만 있으면 됩니다.

<!--en:a0363035-->
::: {.slide title="누적 비용 수반 방정식과 운동 에너지 정칙화"}

<!--en:9ec76c86-->
[수반 ODE 확장]{.kicker}

<!--en:54cd0d73-->
실전에서 연속 정규화 흐름은 곧고 비강성인 궤적을 유도하기 위해 끝점 손실 $\ell_T(\mathbf{x}(T))$ 에 누적 적분 페널티를 더한 $\mathcal{L} = \ell_T(\mathbf{x}(T)) + \int_0^T \ell(\mathbf{x}(t), \boldsymbol{\theta}, t)\,dt$ 를 자주 사용합니다:

<!--en:e453a38a-->
- **연속 소스 항이 추가된 수반 ODE:** 변분 증명을 확장하면 역방향 패스 내내 민감도를 주입하는 연속 소스 항 $-\nabla_{\mathbf{x}}\ell(\mathbf{x}(t), \boldsymbol{\theta}, t)$ 가 붙습니다:
  $$\dot{\mathbf{a}}(t) = -\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right)^{\!\top}\mathbf{a}(t) - \nabla_{\mathbf{x}}\ell(\mathbf{x}(t), \boldsymbol{\theta}, t), \qquad \mathbf{a}(T) = \nabla\ell_T(\mathbf{x}(T))$$

<!--en:c16d833e-->
- **운동 에너지 및 야코비 프로베니우스 정칙화 (RNODE):** $\ell(\mathbf{x}, \boldsymbol{\theta}, t) = \|\mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)\|^2 + \lambda\|\mathbf{J}(\mathbf{x}, t)\|_F^2$ 에 페널티를 주면 굽고 강성인 궤적을 막아 적응형 솔버 평가 횟수를 몇 자릿수나 줄여 줍니다.

<!--en:2bf2e644-->
::: {.slide title="개념 점검: 표현력, 수반 방정식 및 밀도"}

<!--en:26a317d8-->
[이해도 점검]{.kicker}

<!--en:5301bcce-->
신경망 ODE와 연속 정규화 흐름에 대한 이해를 점검해 보십시오:

<!--en:acdd2a93-->
1. **1차원 흐름 장애물:** 1층 잔차 블록 $x \mapsto x - 3x = -2x$ 는 실수 직선의 방향을 뒤집을 수 있는데, 왜 $\mathbb{R}$ 위의 어떤 립시츠 신경망 ODE $\dot{x} = f(x, t)$ 도 $(-1, 1) \mapsto (2, -2)$ 로 사상할 수 없습니까?

<!--en:179fb183-->
2. **체크포인팅 대 역방향 적분:** $T = 1$ 동안 빠른 감쇠 모드 $\lambda = 50$ 을 가진 계에서 활성화 체크포인팅은 안정하게 유지되는 반면 역방향 상태 재적분은 `float64` 유효숫자 16자리를 모두 잃는 이유는 무엇입니까?

<!--en:dbfb637a-->
3. **대각합 추정량 선택:** 대각 야코비 행렬 $\mathbf{J} = \mathrm{diag}(c_1, \ldots, c_d)$ 에 대해 단일 **라데마허** Hutchinson 프로브 $\boldsymbol{\epsilon}^\top\mathbf{J}\boldsymbol{\epsilon}$ 의 분산은 얼마입니까?

<!--en:557b98b6-->
**정답:**

<!--en:45690742-->
1. 1차원에서 순서를 뒤집으려면 $-1$ 과 $+1$ 의 연속 궤적이 중간 시각 $s \in (0, T)$ 에서 교차해야 하므로 피카르–린델뢰프 유일성에 위배됩니다. 반면 $hL = 3 > 1$ 인 이산 스텝은 단 한 번의 도약으로 원점을 건너뜁니다.

<!--en:f71290ac-->
2. 체크포인팅은 순전파를 따라 상태를 저장하고 짧은 구간들을 시간 **순방향**으로만 재계산하는 반면($e^{-50\Delta t}$ 이 오차를 수축시킴), 역방향 적분에서는 $e^{+50T} \approx 5 \times 10^{21}$ 이 반올림 오차를 폭발시키기 때문입니다.

<!--en:18858dd5-->
3. **0입니다.** 대각 행렬에서는 모든 $i \ne j$ 에 대해 $S_{ij} = 0$ 이고 $\sum_i \epsilon_i^2 c_i = \sum_i (\pm 1)^2 c_i = \sum_i c_i = \operatorname{tr}(\mathbf{J})$ 이므로 라데마허 프로브 단 하나로도 정확합니다.

<!--en:e58b2a6d-->
::: {.slide title="요약: 신경망 ODE, 수반 기법 및 연속 흐름"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:043dda0e-->
| 구성 요소 | 연속 방정식 | 계산 비용 및 실용적 트레이드오프 |

<!--en:21023a7a-->
| **신경망 ODE 순방향 사상** | $\mathbf{x}(T) = \mathbf{x}_0 + \int_0^T \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}(t), t)\,dt$ | 전단사 사상 $\Phi_T$; 참 흐름 학습에는 정밀 솔버(RK4) 또는 직접 회귀 필요 |

<!--en:d446f1bf-->
| **연속 수반 ODE** | $\dot{\mathbf{a}}(t) = -\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right)^\top\mathbf{a}(t)$, $\mathbf{a}(T) = \nabla\ell(\mathbf{x}(T))$ | 스텝당 VJP 1회로 민감도 역전파; $e^{\lambda T}$ 표류 방지를 위해 순방향 체크포인팅 사용 |

<!--en:d0958aa9-->
| **매개변수 그레이디언트** | $\frac{\partial\mathcal{L}}{\partial\boldsymbol{\theta}} = \int_0^T \left(\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\right)^\top\mathbf{a}(t)\,dt$ | 오일러 역전파는 이산 프로그램에 정확하며 흐름 그레이디언트와 $O(h)$ 이내 |

<!--en:8d2cec5d-->
| **순간 로그 밀도** | $\frac{d}{dt}\log p_t(\mathbf{x}(t)) = -\operatorname{tr}\!\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right) = -\nabla\cdot\mathbf{f}$ | $O(d^3)$ 이산 야코비 행렬식을 대각합의 1차원 경로 적분으로 대체 |

<!--en:f671b1a5-->
| **Hutchinson 대각합 (FFJORD)** | $\operatorname{tr}(\mathbf{J}) = \mathbb{E}\!\left[\boldsymbol{\epsilon}^\top\mathbf{J}\boldsymbol{\epsilon}\right]$ ($\epsilon_i \in \{\pm 1\}$) | 스텝당 VJP 1회로 불편 추정; 라데마허 프로브는 대각 분산 제거 |
