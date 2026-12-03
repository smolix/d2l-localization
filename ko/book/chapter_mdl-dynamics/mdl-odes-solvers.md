<!--en:ac979613-->
# 상미분방정식

<!--en:bd4e339e-->
장 도입부에서 밝혔듯 그레이디언트 스텝, 잔차 블록, 확산 샘플러의 한 스텝에는 공통점이 있습니다. 모두 상태가 얼마나 빠르게 변하는지 알려 주는 화살표를 따라 짧게 한 걸음 이동하는 연산입니다. 다음 절에서는 그러한 스텝이 얼마나 정확한지 묻고, 이 절에서는 그것이 *무엇의* 스텝인지를 묻습니다. 일기예보 지도에 바람이 표시되어 있듯 모든 점에 속도가 지정되어 있고 그 속으로 풍선 하나를 띄운다고 합시다. 풍선의 경로는 하나로 정해질까요? 같은 자리에서 띄운 두 풍선이 도중에 갈라질 수 있을까요? 한 시간 전에 풍선이 어디 있었는지 알아낼 수 있을까요? 그리고 결국 어디에 도달할까요?

<!--en:0ee53314-->
1687년 뉴턴의 운동 법칙이 바로 이런 종류의 규칙입니다. 물체가 장차 어디에 있을지가 아니라 상태가 어떻게 변하는지를 말해 줍니다. 그러한 규칙이 정확히 하나의 해를 갖는다는 사실은 결코 당연하지 않습니다. 1890년대 피카르(Picard)와 린델뢰프(Lindelöf)가 증명한 정리는 한 점에서 이웃 점으로 갈 때 속도가 너무 급격히 변하지 않을 것을 요구하며, 잠시 뒤 겉보기에는 무해해 보이지만 이 조건을 통과하지 못하는 규칙을 만나게 됩니다.

<!--en:ae83bcd0-->
모델에는 이 정리가 꼭 필요합니다. 신경망이 속도를 공급하고 그 운동이 입력을 실어 나른 도착점을 모델의 출력으로 삼을 때, 해의 유일성이 보장되어야 출력이 입력의 함수가 되며 운동을 거꾸로 실행해 그 함수의 역함수를 구할 수 있습니다. 생성 흐름이 바로 이를 필요로 합니다. 선형 규칙에 대해서는 한 걸음 더 나아가 해를 직접 적어 낼 수도 있습니다. 행렬의 고윳값들이 운동이 감쇠할지, 성장할지, 회전할지를 알려 주며 상태 공간 모델의 기억(:numref:`sec_ssm`)과 훈련 실행의 수렴 여부가 모두 그로부터 읽힙니다.

<!--en:e1e96b0c-->
손으로 풀 수 있는 두 가지 운동으로 시작해 정리를 증명한 뒤 선형 방정식을 완전히 풀겠습니다. 이후의 모든 논의는 두 가지 결과 위에 서 있습니다. 완만하게 변하는 속도 규칙은 각 점을 지나는 유일한 궤적을 가지며, 선형 규칙에서는 고윳값의 실수부가 운동의 감쇠 여부를 결정한다는 것입니다. 감쇠하기 전에 먼저 커지는 계와 진자를 다루는 마지막 두 소절은 처음 읽을 때 건너뛰어도 좋습니다.

<!--en:599e8650-->
## 벡터장과 흐름

<!--en:2f9a9cca-->
### 감쇠, 회전, 그리고 나선

<!--en:8b01ff8c-->
가장 단순한 운동은 *감쇠*(decay)입니다. "원점까지의 거리에 비례하는 속력으로 0을 향해 이동하라"는 규칙은 방정식 $\dot x=-x$ 로 쓰이며, 여기서 위점은 시간에 대한 도함수를 뜻합니다. $x(0)=x_0$ 에서 출발한 해는 다음과 같습니다:

<!--en:a9000deb-->
미분해 보면 $\dot x=-e^{-t}x_0=-x$ 임을 바로 확인할 수 있습니다. 단위 시간이 지날 때마다 원점까지의 거리에 $e^{-1}\approx0.37$ 이 곱해집니다.

<!--en:667375d6-->
다음은 *회전*(rotation)입니다. 평면에서 속도가 위치 벡터를 직각으로 돌린 벡터라고 합시다:

<!--en:f7768700-->
즉 $\dot x_1=-x_2$, $\dot x_2=x_1$ 입니다. $\mathbf x^\top\mathbf K\mathbf x=-x_1x_2+x_2x_1=0$ 이므로 속도는 위치에 수직이며, 따라서 $\mathbf x$ 의 길이는 결코 변하지 않습니다:

<!--en:9ea145aa-->
점은 원 위를 움직이며, 속력 $\|\mathbf K\mathbf x\|$ 가 반지름 $\|\mathbf x\|$ 와 같으므로 단위 시간당 1라디안씩 회전하여 한 바퀴를 도는 데 $2\pi$ 가 걸립니다.

<!--en:966ce3da-->
회전에 절반 속도의 감쇠를 더하면 이 절과 다음 두 절의 진행 예제로 활약할 방정식을 얻습니다:

<!--en:2ec604b3-->
회전 부분은 길이를 바꾸지 않고 감쇠 부분만 길이를 줄입니다. 즉 $\tfrac{d}{dt}\|\mathbf x\|^2=2\mathbf x^\top\mathbf A\mathbf x
=-\|\mathbf x\|^2$ 입니다. 제곱 길이에 대해 다시 감쇠 방정식이 나타났으므로 $\|\mathbf x(t)\|^2=e^{-t}\|\mathbf x_0\|^2$, 곧 $\|\mathbf x(t)\|=e^{-t/2}\|\mathbf x_0\|$ 입니다. 점은 단위 속력으로 회전하면서 비율 $\tfrac12$ 로 길이를 잃으며 원점 속으로 나선을 그리며 빨려 들어갑니다(:numref:`fig_mdl-dyn-ode-field`). $\mathbf A$ 의 고윳값은 $-0.5\pm\mathrm i$ 입니다. 실수부 $-\tfrac12$ 는 감쇠율을, 허수부 $\pm1$ 은 각속력을 줍니다. 이는 우연이 아닙니다. :numref:`sec_mdl-linear-odes-stability` 에서는 이런 형태의 모든 선형 방정식이 고윳값마다 하나씩 대응하는 감쇠, 성장, 회전의 합임을 보입니다.

<!--en:f91522e7-->
![속도장으로서의 상미분방정식. 옅은 격자 화살표는 고윳값이 $-0.5\pm\mathrm{i}$ 인 $\mathbf{A}=\left(\begin{smallmatrix}-0.5&-1\\1&-0.5\end{smallmatrix}\right)$ 에 대한 벡터장 $\mathbf{f}(\mathbf{x})=\mathbf{A}\mathbf{x}$ 입니다. 색칠된 두 곡선은 궤적으로, 매 순간 국소 화살표를 따라가며 벡터장이 0이 되는 유일한 점(고정점)인 원점으로 나선을 그리며 수렴합니다.](../img/mdl-dyn-ode-field.svg)

<!--en:8473b749-->
### 초깃값 문제

<!--en:d8a01198-->
대부분의 운동 규칙은 선형이 아니므로 모든 경우를 포괄하는 일반 형태가 필요합니다. 일반적인 문제는 속도 규칙과 시작점을 함께 부여합니다:

<!--en:2370ac69-->
여기서 $\mathbf x(t)\in\mathbb R^d$ 는 상태입니다. 함수 $\mathbf f:\mathbb R^d\times\mathbb R\to\mathbb R^d$ 는 **벡터장**(vector field)으로, 매 시각 모든 점에 화살표 하나씩을 매달아 놓습니다. **궤적**(trajectory)은 매 순간의 접선이 현재 위치의 화살표와 일치하는 미분 가능 경로입니다.

<!--en:bc7cc0b4-->
벡터 $\mathbf x_0$ 는 **초깃값**(initial value)이며 :eqref:`eq_mdl-ode-ivp` 의 문제를 **초깃값 문제**(initial-value problem)라 부릅니다. $\mathbf f$ 가 $t$ 에 의존하지 않을 때 이 계를 **자율**(autonomous)이라 부릅니다. 화살표들은 가만히 고정되어 있고 오직 상태만 움직입니다. 감쇠, 회전, 나선은 각각 자율 벡터장 $\mathbf f(\mathbf x)=-\mathbf x$, $\mathbf K\mathbf x$, $\mathbf A\mathbf x$ 입니다. 반면 일기예보 지도는 풍선이 나는 동안 바람 자체가 바뀌므로 자율계가 아닙니다.

<!--en:b719a2ba-->
양변을 $0$ 부터 $t$ 까지 적분하면(:numref:`sec_mdl-integral_calculus`) 동치인 **적분 형태**(integral form)를 얻습니다:

<!--en:63fe6b33-->
해는 시작점에 누적된 속도를 더한 값입니다. 미지의 경로가 양변에 모두 등장하므로 아직 해의 공식이 아니라 방정식이지만, 아래의 존재성 증명은 바로 이 형태를 사용합니다.

<!--en:35f1e2e1-->
### 해의 존재성과 유일성

<!--en:a76ea117-->
초깃값 문제는 언제나 해를 가지며 또 단 하나만 가질까요? 항상 그렇지는 않습니다. $x_0=0$ 에서 출발하는 $\dot x=\sqrt{|x|}$ 를 생각해 봅시다. 상수 경로 $x\equiv0$ 은 해가 됩니다. 뿐만 아니라 임의의 대기 시각 $c\ge0$ 에 대해 다음 경로도 해가 됩니다:

<!--en:278b3773-->
$t>c$ 에서 $\dot x_c=(t-c)/2=\sqrt{x_c}$ 이기 때문입니다. 정지해 있던 입자는 아무 시각에나 출발할 수 있습니다. 출발 시각마다 하나씩 해들이 시간축에서 부채살처럼 펼쳐지므로(:numref:`fig_mdl-dyn-uniqueness-fan` 의 패널 (a)) 이 그림을 *부채꼴*(fan)이라 부르겠습니다. 이 벡터장으로 정의한 모델은 입력에 단일 출력을 대응시키지 못합니다. 원인은 $0$ 에서 유계가 아닌 $\sqrt{|x|}$ 의 기울기에 있습니다. 작은 변위 $x$ 가 그보다 훨씬 큰 속도 $\sqrt{|x|}$ 를 만들어 내기 때문입니다.

<!--en:f5768a72-->
![아래 정리가 포괄하지 못하는 두 벡터장. (a) $x(0) = 0$ 을 지나는 $\dot{x} = \sqrt{|x|}$ 의 해들: 상수해 $x \equiv 0$ 과 임의의 출발 시각 $c$ 에 대한 포물선 해 $x_c(t) = (t-c)^2/4$ 입니다. 원점에서 $\sqrt{|x|}$ 의 기울기가 무한대여서 속도 변화율을 억제하는 상수가 존재하지 않으므로(정리의 립시츠 조건 위배) 해가 유일하지 않습니다. (b) $x_0 = 2$, $1$, $1/2$(점)에서 출발한 $\dot x = x^2$ 의 해들입니다. 여기서는 모든 점 근방에서 기울기가 유계이지만 모든 $x$ 를 동시에 덮는 단일 상수가 없으며, 각 해 $x_0/(1 - x_0 t)$ 는 무한대에 도달하는 유한 시각 $t = 1/x_0$(점선)까지만 존재합니다.](../img/mdl-dyn-uniqueness-fan.svg)

<!--en:9d595415-->
성질이 좋은 벡터장에서는 적분 형태(:eqref:`eq_mdl-ode-integral-form` 참조)를 반복해 해를 직접 구축할 수 있습니다. 경로 하나를 어림잡고, 그 경로를 따라 벡터장이 지시하는 속도를 읽어 시작점부터 누적해 새 경로를 얻는 과정을 되풀이하는 것입니다. 이를 **피카르 반복**(Picard iteration)이라 부릅니다. $x_0=1$ 인 $\dot x=x$ 에 대해 상수 경로 $\varphi_0\equiv1$ 에서 출발하여 $\varphi_{k+1}(t)=1+\int_0^t\varphi_k(s)\,ds$ 로 두면 다음과 같습니다:

<!--en:7e12dc24-->
반복 경로들은 해 $e^t$ 로 수렴합니다. 여기서는 매 반복마다 $e^t$ 의 테일러 항이 하나씩 보태졌으며, 다른 벡터장에서는 반복식이 다르게 생겼더라도 벡터장이 점마다 너무 급격히 변하지만 않으면 여전히 수렴합니다. 다음 정리가 "너무 급격히"의 정확한 뜻을 정해 줍니다.

<!--en:cb1256c8-->
**정리 (피카르–린델뢰프).** *$\mathbf{f}(\mathbf{x}, t)$ 가 $t$ 에 대해 연속이고 $\mathbf{x}$ 에 대해 전역 립시츠(globally Lipschitz)라 하자. 즉 어떤 상수 $L$ 이 존재하여 다음을 만족한다고 하자:*

<!--en:62a8e952-->
*그러면 초깃값 문제(:eqref:`eq_mdl-ode-ivp` 참조)는 모든 $\mathbf{x}_0$ 와 모든 $T>0$ 에 대해 $[0, T]$ 위에서 정확히 하나의 해를 갖는다* :cite:`Coddington.Levinson.1955`.

<!--en:46993648-->
벡터장으로 모델을 정의할 수 있게 해 주는 정리가 바로 이것입니다. 상수 $L$ 은 한 점에서 다른 점으로 갈 때 화살표가 얼마나 빠르게 바뀔 수 있는지를 제한합니다. 감쇠는 $L=1$ 을 갖고, 선형 벡터장 $\mathbf A\mathbf x$ 는 $L=\|\mathbf A\|$ 를 갖습니다. 여기서부터 이 절 끝까지 행렬의 노름은 스펙트럼 노름, 즉 행렬이 벡터를 늘리는 최대 배율(:numref:`subsec_mdl-normal-matrices`)을 뜻합니다. $0$ 근방에 그러한 $L$ 이 없을 때 일어나는 현상이 바로 부채꼴입니다. 증명은 피카르 반복열이 수렴하며 유일한 해로 수렴함을 보입니다.

<!--en:28dd6e72-->
**증명.** $[0,\delta]$ 위의 연속 경로 $\boldsymbol\varphi$ 가 문제의 해가 될 필요충분조건은 다음 **피카르 연산자**(Picard operator)의 고정점이 되는 것입니다:

<!--en:f0293896-->
말로 풀면 $P$ 는 피카르 반복 한 바퀴입니다. 어림잡은 경로를 따라 속도를 읽고 시작점부터 더해 줍니다. (해는 적분 형태를 만족하며, 역으로 연속인 고정점은 미적분학의 기본 정리에 의해 미분 가능하고 올바른 도함수와 올바른 시작점을 갖습니다.)

<!--en:4055bcbd-->
핵심 단계는 적분 기호 안으로 립시츠 부등식을 끌어들이는 일입니다. $[0,\delta]$ 위의 두 경로에 대해 $d(\boldsymbol\varphi,\boldsymbol\psi)=\max_{t\le\delta}\|\boldsymbol\varphi(t)-\boldsymbol\psi(t)\|$ 라 씁시다. 그러면 $t\le\delta$ 에서 다음이 성립합니다:

<!--en:d089a3c2-->
$\delta=1/(2L)$ 로 잡으면 $P$ 를 한 번 적용할 때마다 두 후보 경로 사이의 거리가 절반으로 줄어듭니다.

<!--en:9df1fa46-->
상수 경로 $\boldsymbol\varphi_0\equiv\mathbf x_0$ 에서 출발해 $\boldsymbol\varphi_{k+1}=P\boldsymbol\varphi_k$ 로 둡시다. 연속한 두 반복 경로의 차이는 기껏해야 $2^{-k}d(\boldsymbol\varphi_1,\boldsymbol\varphi_0)$ 이며 이 차이들은 등비급수처럼 합산됩니다. 따라서 반복열은 거리 $d$ 에 대해, 즉 $[0,\delta]$ 위에서 균등하게 어떤 경로 $\boldsymbol\varphi$ 로 수렴합니다. 여기서 해석학 사실 하나(연속 경로들의 균등 극한은 연속이다)는 증명 없이 받아들입니다. $d(P\boldsymbol\varphi_k,P\boldsymbol\varphi)\le\tfrac12d(\boldsymbol\varphi_k,\boldsymbol\varphi)\to0$ 이므로 경로열 $P\boldsymbol\varphi_k=\boldsymbol\varphi_{k+1}$ 은 $\boldsymbol\varphi$ 뿐 아니라 $P\boldsymbol\varphi$ 로도 수렴합니다. 따라서 $\boldsymbol\varphi=P\boldsymbol\varphi$ 가 되어 극한 경로가 곧 해가 됩니다. 만약 두 해 $\boldsymbol\varphi,\boldsymbol\psi$ 가 있다면 $d(\boldsymbol\varphi,\boldsymbol\psi)=d(P\boldsymbol\varphi,P\boldsymbol\psi)\le\tfrac12d(\boldsymbol\varphi,\boldsymbol\psi)$ 를 만족해야 하므로 둘은 일치합니다.

<!--en:fc07dcde-->
마지막으로 $t=\delta$ 에서 $\boldsymbol\varphi(\delta)$ 를 새 시작점으로 삼아 다시 출발합니다. $L$ 이 공간 전체에서 동일하므로 스텝 길이 $1/(2L)$ 은 해의 현재 위치에 의존하지 않으며, 따라서 이 길이의 조각 $\lceil 2LT\rceil$ 개면 $[0,T]$ 전체를 덮고 각 조각마다 유일한 해가 이어집니다. $\blacksquare$

<!--en:75ec1886-->
이 정리는 립시츠 상수의 존재와 그 상수가 전역적으로 성립할 것을 함께 요구하며, 각 요구 조건은 서로 다른 실패 양상을 막아 줍니다. 립시츠 상수가 없을 때 무슨 일이 벌어지는지는 부채꼴이 보여 주었습니다. 전역 상수가 없으면 해가 폭발(blow up)할 수 있습니다. 벡터장 $\dot x=x^2$ 은 매끄러우며 직접 풀 수 있습니다. $\tfrac{d}{dt}(-1/x)=\dot x/x^2=1$ 이므로 $-1/x$ 는 단위 속도로 커집니다. 즉 $-1/x(t)=t-1/x_0$ 으로부터 다음을 얻습니다:

<!--en:d2b4e5c3-->
$x_0>0$ 에서 출발한 이 해는 유한 시각 $t=1/x_0$ 에 무한대에 도달합니다(:numref:`fig_mdl-dyn-uniqueness-fan` 의 패널 (b)). 증명의 마지막 단계를 보면 왜 정리가 이 경우를 포괄하지 못하는지 알 수 있습니다. 구간 $|x|\le\rho$ 위에서는 $|x^2-y^2|=|x+y|\,|x-y|$ 이므로 $L=2\rho$ 인 립시츠 조건이 성립합니다. 그러나 해가 커질수록 재출발 길이 $1/(2L)=1/(4\rho)$ 가 점점 짧아져 무수히 많은 재출발 구간들의 합이 유한한 시각에 그칠 수 있습니다. 유계 집합 위에서만 립시츠인 벡터장은 해가 잠시 동안 존재함만을 보장합니다.

<!--en:0c163fe6-->
### 흐름 사상

<!--en:7936817d-->
생성 모델은 시작점들로 이루어진 구름 전체를 한꺼번에 이동시키므로, 이제 벡터장을 고정하고 시작점을 바꾸어 보겠습니다. 먼저 시간에 따라 변하지 않는 단순한 벡터장을 다루고 소절 끝에서 바람 이야기로 돌아오겠습니다. 전역 립시츠인 자율 벡터장에 대해 다음과 같이 표기합시다:

<!--en:ab63f527-->
$\mathbf x_0$ 에서 출발한 유일한 궤적의 시각 $t$ 에서의 상태입니다. 이 **흐름 사상**(flow map) $\Phi_t:\mathbb R^d\to\mathbb R^d$ 는 공간 전체를 화살표를 따라 시간 $t$ 만큼 앞으로 실어 나릅니다.

<!--en:1d1c4ba7-->
감쇠 방정식에서 흐름 사상은 $\Phi_t(x)=e^{-t}x$ 입니다. 시간 $s$ 만큼 흐른 뒤 다시 $t$ 만큼 흐르면 $\Phi_t(\Phi_s(x))=e^{-t}e^{-s}x=e^{-(t+s)}x=\Phi_{t+s}(x)$ 가 되고, $\Phi_{-t}(x)=e^{t}x$ 는 $\Phi_t$ 를 되돌립니다. 모든 자율 벡터장에서 똑같은 법칙이 성립합니다:

<!--en:c7637be7-->
이유는 화살표가 시간에 따라 바뀌지 않기 때문입니다. 경로 $\tau\mapsto\mathbf x(s+\tau)$ 는 $\Phi_s(\mathbf x_0)$ 에서 출발해 똑같은 화살표들을 따라가므로 유일성에 의해 그 점에서의 궤적과 일치합니다. 감쇠 예제는 음의 시각에 대해서도 이 법칙이 성립함을 시사합니다. 실제로 성립하는데, 벡터장을 거꾸로 실행하는 일은 그저 두 번째 벡터장에 같은 정리를 적용하는 일이기 때문입니다.

<!--en:f53277a2-->
**따름정리 (흐름 사상은 전단사 함수이다).** *$\mathbf f(\mathbf x)$ 가 자율 벡터장이고 전역 립시츠라 하자. 그러면 모든 $t\in\mathbb R$ 에 대해 $\Phi_t$ 가 존재하며, 각 $\Phi_t$ 는 역함수가 $\Phi_{-t}$ 인 $\mathbb R^d$ 의 전단사 함수이다. 만약 $\mathbf f(\mathbf x,t)$ 가 시간에 의존하되 정리의 가정을 만족한다면, 모든 $T>0$ 에 대해 시각 $0$ 의 상태를 시각 $T$ 의 상태로 옮기는 사상은 $\mathbb R^d$ 의 전단사 함수이다.*

<!--en:e3cd9d92-->
**증명.** 벡터장 $\mathbf g(\mathbf y)=-\mathbf f(\mathbf y)$ 는 똑같은 상수 $L$ 로 립시츠입니다. $\dot{\mathbf y}(s)=-\dot{\mathbf x}(-s)=-\mathbf f(\mathbf y(s))$ 이므로 경로 $\mathbf x(t)$ 가 $[-T,0]$ 위에서 $\dot{\mathbf x}=\mathbf f$ 를 풀 필요충분조건은 $\mathbf y(s)=\mathbf x(-s)$ 가 $[0,T]$ 위에서 $\dot{\mathbf y}=\mathbf g$ 를 푸는 것입니다. $\mathbf g$ 에 정리를 적용하면 모든 시작점에 대해 시간을 거슬러 올라가는 유일한 해를 얻으므로 모든 실수 $t$ 에 대해 $\Phi_t$ 가 정의됩니다. $s$ 나 $t$ 의 부호를 쓰지 않았던 합성 법칙(:eqref:`eq_mdl-ode-flow-group` 참조)으로부터 $\Phi_{-t}\circ\Phi_t=\Phi_t\circ\Phi_{-t}=\Phi_0=\mathrm{id}$ 를 얻습니다.

<!--en:94db6126-->
시간 역전에 화살표가 멈춰 있어야 할 필요는 없었습니다. 시간에 의존하는 벡터장에서는 시각 $T$ 부터 필름을 거꾸로 돌리면 됩니다. 경로 $\mathbf x(t)$ 가 $[0,T]$ 위에서 $\dot{\mathbf x}=\mathbf f(\mathbf x,t)$ 를 풀 필요충분조건은 $\mathbf g(\mathbf y,s)=-\mathbf f(\mathbf y,T-s)$ 에 대해 $\mathbf y(s)=\mathbf x(T-s)$ 가 $\dot{\mathbf y}=\mathbf g(\mathbf y,s)$ 를 푸는 것입니다. 이 $\mathbf g$ 역시 시간에 대해 연속이고 같은 상수 $L$ 로 립시츠이므로, 정리에 의해 각 점 $\mathbf z$ 에서 정확히 하나의 역방향 경로가 출발합니다. 이를 순방향으로 읽으면 시각 $T$ 에 $\mathbf z$ 에 도착하는 유일한 궤적이 됩니다. 즉 모든 끝 상태는 정확히 하나의 시작점에서 옵니다. $\blacksquare$

<!--en:c26b9f7b-->
시간에 따라 바뀌는 벡터장은 오직 :eqref:`eq_mdl-ode-flow-group` 의 형태만을 잃을 뿐입니다. 정오부터 한 시간 부는 바람과 자정부터 한 시간 부는 바람은 서로 다른 사상이므로, 사상이 경과 시간뿐 아니라 출발 시각에도 의존합니다. 시각 $s$ 에 $\mathbf x$ 를 지나는 궤적의 시각 $t$ 에서의 상태를 $\Phi_{s\to t}(\mathbf x)$ 라 적읍시다. 앞선 유일성 논증 그대로 $s$ 에서 $r$ 까지 간 뒤 이어서 $r$ 에서 $t$ 까지 가는 일은 $s$ 에서 $t$ 까지 곧장 가는 일과 같습니다:

<!--en:1e330f49-->
세 시각의 순서는 어떻든 상관없으므로 $\Phi_{t\to s}$ 는 $\Phi_{s\to t}$ 의 역함수입니다. 자율 벡터장에서는 $\Phi_{s\to t}=\Phi_{t-s}$ 가 되어 :eqref:`eq_mdl-ode-two-time-flow` 의 관계가 곧 이전 법칙이 됩니다. 시간 의존 벡터장에서도 $\Phi_{0\to t}$ 의 약칭으로 기호 $\Phi_t$ 를 그대로 쓰겠습니다. 이 두 시각 합성 법칙은 단순한 형식에 그치지 않습니다. :numref:`sec_diffusion-few-step` 의 소수 스텝 샘플러들은 신경망이 $\Phi_{s\to t}$ 자체를 모방하도록 훈련하며, 그중 일부는 신경망의 짧은 두 번 도약이 긴 한 번 도약과 일치해야 한다는 이 법칙 자체를 훈련 신호로 삼습니다.

<!--en:d7a7c3a9-->
한 가지 귀결은 서로 다른 두 궤적이 같은 시각에 같은 점에서 결코 만날 수 없다는 사실입니다. 만나는 점에서 시간을 거꾸로 돌리면 정리가 오직 하나의 경로만 허용하기 때문입니다. 립시츠 바람장이라면 도입부의 처음 세 질문이 이로써 해결됩니다. 풍선의 경로는 하나로 결정되고, 함께 띄운 두 풍선은 계속 함께 날며, 일기예보 지도를 거꾸로 재생하면 한 시간 전에 어디 있었는지 알 수 있습니다.

<!--en:bcd2fcda-->
역함수를 계산할 수 있는 잡음-데이터 간 가역 사상은 생성 흐름이 정확히 필요로 하는 대상이며, 수많은 신경망 벡터장이 이 자격을 갖춥니다. 선형 사상과 립시츠 활성화 함수로 빚은 벡터장, 예컨대 $\mathbf f(\mathbf x)=\mathbf W_2\tanh(\mathbf W_1\mathbf x+\mathbf b_1)+\mathbf b_2$ 는 가중치 노름들과 활성화 상수의 곱(여기서는 $\|\mathbf W_2\|\,\|\mathbf W_1\|$) 이하인 $L$ 로 전역 립시츠입니다. 따라서 벡터장이 시간에도 의존할 수 있는 :numref:`sec_mdl-neural-odes-cnf` 의 모델은 정칙(well-posed)이며, 따름정리에 의해 입력에서 출력으로 가는 사상은 전단사 함수가 됩니다.

<!--en:446f45d2-->
## 선형 상미분방정식과 안정성

<!--en:2595a71a-->
운동이 결국 어디로 가는가라는 도입부의 마지막 질문에는 한 가족에 대해 완전한 답이 존재합니다. 선형 벡터장은 닫힌 형태로 풀리며, 다른 대부분의 벡터장도 벡터장이 0이 되는 점 근방에서는 선형 벡터장처럼 거동합니다.

<!--en:7281cc67-->
### 행렬 지수 함수

<!--en:345cfc3f-->
스칼라 방정식 $\dot x=ax$ 는 $x(t)=e^{at}x_0$ 으로 풀립니다. 선형 계

<!--en:ae3221f4-->
에 대해서도 지수 자리에 행렬을 넣은 같은 꼴의 해를 찾습니다. 임의의 정사각 행렬 $\mathbf C$ 에 대해 $e^z$ 를 정의하는 거듭제곱급수로 **행렬 지수 함수**(matrix exponential)를 정의합니다:

<!--en:1b352714-->
이 급수는 모든 행렬에 대해 수렴합니다. 한 행렬로 늘린 뒤 다른 행렬로 늘리면 기껏해야 두 배율의 곱만큼 늘어나므로($\|\mathbf C\mathbf D\|\le\|\mathbf C\|\,\|\mathbf D\|$) $\|\mathbf C^k\| \le \|\mathbf C\|^k$ 이고, 급수의 각 항이 수렴하는 스칼라 급수 $e^{\|\mathbf C\|}$ 에 의해 지배되기 때문입니다.

<!--en:43a6e932-->
**명제 (행렬 지수 함수는 선형 ODE를 푼다).** *$\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}_0$ 는 $\dot{\mathbf{x}} = \mathbf A\mathbf{x}$, $\mathbf{x}(0) = \mathbf{x}_0$ 의 유일한 해이다.*

<!--en:ee7a9e8c-->
**증명.** $\mathbf C = \mathbf At$ 를 대입한 급수(:eqref:`eq_mdl-ode-matrix-exp-series` 참조)를 항별로 미분합니다(임의의 유계 $t$-구간에서 미분된 급수도 같은 지배 조건에 의해 균등 수렴하므로 정당합니다):

<!--en:9e9b1908-->
따라서 $\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}_0$ 는 ODE를 만족하며, $t = 0$ 에서 급수가 $\mathbf I$ 로 축약되므로 $\mathbf{x}(0) = \mathbf{x}_0$ 입니다. 유일성은 벡터장 $\mathbf{x} \mapsto \mathbf A\mathbf{x}$ 가 $L = \|\mathbf A\|$ 로 립시츠라는 사실과 피카르–린델뢰프 정리에서 따릅니다. $\blacksquare$

<!--en:bc952285-->
행렬 거듭제곱의 무한급수만으로는 아직 거동을 한눈에 읽기 어렵습니다. 고윳값 분해는 이를 $d$ 개의 스칼라 지수 함수로 바꾸어 줍니다. :numref:`sec_mdl-eigendecompositions` 에서 보았듯 $\mathbf A$ 가 $d$ 개의 독립 고유벡터 $\mathbf v_j$($\mathbf A\mathbf v_j=\lambda_j\mathbf v_j$)를 가지면 $\mathbf V=(\mathbf v_1,\ldots,\mathbf v_d)$, $\boldsymbol\Lambda=\mathrm{diag}(\lambda_1,\ldots,\lambda_d)$ 에 대해 $\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$ 입니다.

<!--en:e4f797a5-->
그러면 이웃한 $\mathbf V^{-1} \mathbf V$ 들이 상쇄되면서 거듭제곱이 $(\mathbf At)^k = \mathbf V (\boldsymbol\Lambda t)^k \mathbf V^{-1}$ 로 망원 소거되고, 급수(:eqref:`eq_mdl-ode-matrix-exp-series` 참조)를 합산하면 다음을 얻습니다:

<!--en:77e474f4-->
고윳값 절에서는 이 공식을 인용만 하고 유도를 이 자리로 미루어 두었습니다. 이 식은 계가 완전히 분리됨을 뜻합니다. 시작점을 고유기저로 $\mathbf{x}_0 = \sum_j c_j \mathbf{v}_j$ 라 전개하면 다음과 같습니다:

<!--en:bd858bd3-->
각 고유방향을 따라 계는 다른 방향들과 독립적으로 진화하는 스칼라 방정식 $\dot{x} = \lambda_j x$ 가 됩니다. 각 항 $c_je^{\lambda_jt}\mathbf v_j$ 를 계의 **모드**(mode)라 부릅니다.

<!--en:dbce9cfe-->
나선 예제에서는 일반 공식보다 더 직접적으로 계산할 수 있습니다. 행렬이 합 $\mathbf A=-\tfrac12\mathbf I+\mathbf K$ 로 주어지므로 숫자에서 $e^{p+q}=e^pe^q$ 로 쪼개듯 지수 함수를 분리하고 싶습니다. 행렬에서 법칙 $e^{\mathbf P+\mathbf Q}=e^{\mathbf P}e^{\mathbf Q}$ 는 $\mathbf P\mathbf Q=\mathbf Q\mathbf P$ 일 때 성립하는데, 그때는 $(\mathbf P+\mathbf Q)^k$ 이 숫자처럼 이항 정리로 전개되기 때문입니다. 항등 행렬은 모든 행렬과 가환이므로 $e^{\mathbf At}=e^{-t/2}e^{\mathbf Kt}$ 입니다. $\mathbf K^2=-\mathbf I$ 이므로 $\mathbf K$ 의 거듭제곱은 $\mathbf I,\mathbf K,-\mathbf I,-\mathbf K$ 를 순환하며, $e^{\mathbf Kt}$ 의 급수는 $\cos t$ 와 $\sin t$ 의 급수인 짝수 항과 홀수 항으로 갈라집니다:

<!--en:df743f23-->
벡터장 자체에서 확인했듯 흐름은 길이를 $e^{-t/2}$ 배로 줄이고 $t$ 라디안만큼 회전시킵니다. $\mathbf x_0=(2,0)$ 에서 출발하면 $t=2$ 에서의 상태는 $e^{-1}(2\cos2,\,2\sin2)=(-0.306,\,0.669)$ 이고 길이는 $2e^{-1}=0.736$ 입니다. 이 $\mathbf A$ 에서 고유벡터들과 고윳값 $-0.5\pm\mathrm i$ 는 복소수이지만 곱 $\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$ 은 실수 행렬입니다.

<!--en:bea92a39-->
주의할 점이 있습니다. 두 행렬이 가환이 아니면 이러한 분리는 성립하지 않습니다. 둘 다 제곱하면 영행렬이 되는 $\mathbf P=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ 와 $\mathbf Q=\mathbf P^\top$ 에 대해 $e^{\mathbf P}e^{\mathbf Q}=(\mathbf I+\mathbf P)(\mathbf I+\mathbf Q)
=\left(\begin{smallmatrix}2&1\\1&1\end{smallmatrix}\right)$ 인 반면, $e^{\mathbf P+\mathbf Q}$ 의 두 대각 성분은 $\cosh1\approx1.54$ 입니다.

<!--en:0efa22f7-->
급수도 고유벡터도 필요 없이 $e^{\mathbf At}$ 에 이르는 세 번째 경로로 복리 극한 $n\to\infty$ 에서의 $(\mathbf I+t\mathbf A/n)^n$ 이 있습니다. 각 인자는 짧은 시간 $t/n$ 동안 벡터장을 따라 상태를 이동시킵니다. 이 극한은 얼마나 빠르게 수렴할까요? 고유기저에서 이 곱은 $\mathbf V\,\mathrm{diag}\bigl((1+\lambda_jt/n)^n\bigr)\mathbf V^{-1}$ 이므로 고윳값 하나만 살펴보면 충분합니다. $\log(1+z)=z-z^2/2+\cdots$ 이므로,

<!--en:cfd8262b-->
각 $(1+\lambda_jt/n)^n$ 은 $e^{\lambda_jt}$ 로 수렴하되 자기 크기의 $|\lambda_jt|^2/(2n)$ 비율만큼 벗어납니다. $t=2$ 인 나선에서는 두 고윳값 모두 이 비율이 $2.5/n$ 이고 $|e^{\lambda t}|=e^{-1}$ 이므로 약 $0.9/n$ 의 오차가 예측됩니다. 아래 셀은 고윳값 분해로 $e^{\mathbf At}$ 를 구하고 세 가지 $n$ 값에서 복리 근사와 비교합니다.

<!--en:8fe34dd5-->
상태 $(-0.3062,\,0.6690)$ 과 길이 $0.735759$ 는 손계산 값과 일치합니다. 복리 근사는 정확히 예측된 속도로만 수렴합니다. 오차의 최대 성분에 $n$ 을 곱한 값은 $n=2^{10}$ 부터 $n=2^{24}$ 까지 내내 $0.90$ 에 머뭅니다. 이는 행렬 이자율을 쓴 복리 계산입니다. 지수 함수를 정의하기에는 훌륭하지만 실제로 계산하기에는 형편없는 방법이어서, 거의 1,700만 번 복리 기간을 거친 뒤에도 오차가 여전히 $5\times10^{-8}$ 이나 남습니다.

<!--en:306500e0-->
### 고윳값으로 판별하는 안정성

<!--en:0aca417e-->
분리된 형태를 보면 선형 계가 안정을 찾는지 한눈에 알 수 있습니다. 각 고윳값을 $\lambda_j = a_j + \mathrm i\, b_j$ 로 씁시다. $e^{\mathrm i b_jt}=\cos b_jt+\mathrm i\sin b_jt$ 의 절댓값이 1이므로 해당 모드의 크기는 $|e^{\lambda_j t}| = e^{a_j t}$ 입니다. 실수부가 성장이나 감쇠를 정하고 허수부가 회전을 정합니다. 대각화 가능한 $\mathbf A$ 에 대해 다음과 같은 분류를 얻습니다.

<!--en:d3a7b15d-->
* 모든 $j$ 에 대해 $\operatorname{Re}\lambda_j < 0$ 이면 모든 모드가 감쇠하며 모든 시작점에서 $\mathbf{x}(t) \to \mathbf{0}$ 이 됩니다. 이때 원점은 **점근 안정**(asymptotically stable)이며 가장 느린 모드가 감쇠율 $-\max_j \operatorname{Re}\lambda_j$ 를 정합니다.

<!--en:99178dfa-->
* 어떤 $j$ 에 대해 $\operatorname{Re}\lambda_j > 0$ 이면 그 모드가 지수적으로 성장하며 $\mathbf v_j$ 방향 성분을 가진 모든 시작점이 달아납니다. 이때 원점은 **불안정**(unstable)입니다.

<!--en:97cb202f-->
* 그 중간인 $\operatorname{Re}\lambda_j=0$ 인 모드는 커지지도 줄어들지도 않으며, 앞서 본 회전처럼 제자리에 멈춰 있거나 영원히 원을 그립니다.

<!--en:a85812f1-->
복소 켤레쌍 $a\pm\mathrm ib$ 는 일반적인 비율을 갖는 나선, 즉 각속력 $b$ 로 회전하면서 $a$ 의 부호에 따라 감쇠하거나 성장하는 운동입니다. 이를 확인하기 위해 $\lambda=a+\mathrm ib$ 의 고유벡터를 실수 벡터 $\mathbf p,\mathbf q$($b\ne0$ 이므로 선형 독립)로 $\mathbf v=\mathbf p+\mathrm i\mathbf q$ 라 씁시다. $\mathbf A\mathbf v=(a+\mathrm ib)\mathbf v$ 의 실수부와 허수부는 다음과 같습니다:

<!--en:577c02aa-->
따라서 $\mathbf A$ 는 $\mathbf p$ 와 $\mathbf q$ 가 생성하는 평면을 자기 자신으로 보내며, 기저 $(\mathbf q,\mathbf p)$ 에서 행렬 $a\mathbf I+b\mathbf K$ 가 됩니다. 그러면 앞서 나선에서 한 계산 그대로 다음을 얻습니다:

<!--en:bf71c9cc-->
즉 $e^{at}$ 배 스케일링과 각도 $bt$ 만큼의 회전의 합성입니다. 연속 흐름 대신 이산 시간에서 반복 적용되는 똑같은 블록은 :numref:`subsec_mdl-complex-rotation` 에 등장합니다.

<!--en:89cabb74-->
2차원에서는 여섯 가지 그림이 나오며 :numref:`fig_mdl-dyn-phase-portraits` 에서 종류별로 하나씩 벡터장을 그렸습니다. 실수 고윳값일 때 원점은 **안정 결절점**(stable node, 둘 다 음수), **불안정 결절점**(unstable node, 둘 다 양수), 또는 **안장점**(saddle, 부호가 서로 반대)입니다. 복소 켤레쌍일 때는 **안정 나선점**(stable spiral), **불안정 나선점**(unstable spiral), 또는 실수부가 0일 때 **중심점**(center)입니다. (고윳값 0은 정지점들로 이루어진 직선 전체를 만들므로 제외했습니다.) 진행 예제는 안정 나선점입니다.

<!--en:e6d676d3-->
![여섯 가지 평면 선형 계. 윗줄(실수 고윳값): 안정 결절점(둘 다 음수), 불안정 결절점(둘 다 양수), 안장점(반대 부호)으로 점선은 고유방향이며 궤적들이 이를 따라 들어오거나 나갑니다. 아랫줄(복소 켤레쌍 $a\pm\mathrm{i}b$): 안정 나선점($a<0$), 불안정 나선점($a>0$), 중심점($a=0$, 닫힌 궤도)입니다.](../img/mdl-dyn-phase-portraits.svg)

<!--en:7f1b4832-->
신경망 훈련에서는 윗줄을 가장 자주 만납니다. 이차 손실 $\tfrac12\mathbf x^\top\mathbf H\mathbf x$ 위의 연속 시간 경사 하강법은 선형 벡터장 $\dot{\mathbf x}=-\mathbf H\mathbf x$ 이고 대칭 행렬 $\mathbf H$ 는 실수 고윳값만 가지므로 오직 결절점과 안장점만 나타납니다. 회전이 나타나려면 그레이디언트가 아닌 벡터장이 필요하며, 예컨대 가장 작은 GAN의 두 플레이어는 중심점을 이루며 평형점 주위를 맴돕니다(:numref:`sec_gan_convergence`).

<!--en:cf9a38ab-->
$\mathbf A$ 의 고유벡터가 부족해 대각화할 수 없을 때는 모드에 다항식 인자 $t^ke^{\lambda t}$ 가 붙습니다. 이 인자는 고윳값이 허수축 위에 놓일 때만 안정성 판정을 바꾸며, :exref:`ex_mdl-odes-solvers-repeated-eigenvalue` 에서 가장 작은 사례를 직접 풀어 봅니다.

<!--en:abbd8d90-->
### 외부 입력이 있는 선형 계

<!--en:5d616bcb-->
지금까지는 외부에서 계를 미는 힘이 없었습니다. 시퀀스를 읽는 상태 공간 모델(:numref:`sec_ssm`)의 상태는 행렬 $\mathbf B$ 를 통해 상태로 들어오는 입력 $\mathbf u(t)$ 를 가진 선형 방정식을 따릅니다:

<!--en:f5cf7235-->
행렬 지수 함수는 이 방정식도 풀어 주며 관찰 하나면 해가 바로 나옵니다. 입력이 없을 때 물리량 $e^{-\mathbf At}\mathbf x(t)$ 는 $\mathbf x_0$ 에 가만히 머무는데, 자유 운동을 따라 시각 $0$ 으로 되돌려 놓은 상태이기 때문입니다. 입력이 있을 때는 오직 입력이 미는 속도만큼만 움직일 수 있습니다. 실제로 $\tfrac{d}{dt}e^{-\mathbf At}=-e^{-\mathbf At}\mathbf A$ 이므로 곱 규칙을 적용하면 $\tfrac{d}{dt}\bigl(e^{-\mathbf At}\mathbf x\bigr)
=e^{-\mathbf At}(\dot{\mathbf x}-\mathbf A\mathbf x)
=e^{-\mathbf At}\mathbf B\mathbf u$ 가 되어 우변에 더 이상 $\mathbf x$ 가 남지 않습니다. $0$ 부터 $t$ 까지 적분하고 $e^{\mathbf At}$ 를 곱하면 다음을 얻습니다:

<!--en:31f4da8a-->
이를 **상수 변화법**(variation of constants) 공식이라 부르는데, 자유해 $e^{\mathbf At}\mathbf x_0$ 의 상수 $\mathbf x_0$ 가 시간에 따라 변하도록 허용했기 때문입니다. 현재 상태는 감쇠한 시작점과 과거의 모든 입력이 도착한 뒤 경과한 시간만큼 각각 감쇠한 값들의 합입니다.

<!--en:cfb77810-->
시퀀스 모델은 매 순간이 아니라 스텝당 표본 하나씩 입력을 받습니다. 따라서 시간을 길이 $h$ 인 스텝들로 잘라 격자 시각 $t_n=nh$ 와 격자 상태 $\mathbf x_n=\mathbf x(t_n)$ 을 두고, 각 스텝 동안 입력이 상수 $\mathbf u(s)=\mathbf u_n$($s\in[t_n,t_n+h)$)으로 유지된다고 가정합시다. 이를 *영차 유지*(zero-order hold)라 부릅니다. 시각 $t_n$ 에 $\mathbf x_n$ 에서 출발하는 한 스텝에 :eqref:`eq_mdl-ode-variation-of-constants` 의 공식을 적용합시다. 상수 $\mathbf u_n$ 이 적분 밖으로 빠져나오고 $\tau=t_{n+1}-s$ 로 치환하면 모든 스텝에서 동일한 행렬 $\int_0^he^{\mathbf A\tau}d\tau$ 가 남습니다. 따라서 격자 상태들은 아무 근사 없이 정확한 선형 점화식을 따릅니다:

<!--en:c336ec23-->
여기서 마지막 등식은 $\mathbf A$ 가 가역일 때 성립합니다. 1차원에서 두 계수는 $\bar a=e^{h\lambda}$ 와 $\bar b=(e^{h\lambda}-1)\,b/\lambda$ 이며, :numref:`subsec_zoh` 의 상태 공간 모델들이 바로 이 계수들 위에 세워집니다(거기서는 스텝이 $\Delta$ 이고 상태가 $h$ 로 표기됩니다).

<!--en:52c33c5b-->
꼭 기억할 점은 $\operatorname{Re}\lambda<0$ 이기만 하면 모든 스텝 크기 $h>0$ 에 대해 $|e^{h\lambda}|=e^{h\operatorname{Re}\lambda}<1$ 이라는 사실입니다. 즉 원래 미분방정식이 안정하면 정확한 점화식도 스텝 크기에 상관없이 언제나 안정합니다. 이를 다시 확인하지 않고 시간 $h$ 동안 벡터장을 그냥 따라가는 복리 1기간 인자 $1+h\lambda$ 와 비교해 보십시오. $h=0.05$ 인 $\dot x=-50x$ 에서 정확한 인자는 $e^{-2.5}=0.08$ 인 반면 $1+h\lambda=-1.5$ 는 상태의 부호를 뒤집으며 크기를 키워 버립니다. 이런 식으로 벡터장을 따라 한 걸음 내딛는 방법이 오일러 기법이며, :numref:`sec_mdl-euler-runge-kutta` 에서는 인자 $-1.5$ 가 훈련 실행에 무슨 일을 벌이는지 보여 줍니다.

<!--en:099e5971-->
이 점화식은 각 스텝 동안 입력이 상수일 때만 정확하며, 실제 시퀀스 모델은 스텝 사이에서도 움직이는 신호의 표본들을 읽습니다. 그때 영차 유지가 치르는 비용은 얼마일까요? 아래 셀은 각 스텝 시작점의 값으로 입력을 고정한 채 $x(0)=1$ 부터 $T=2$ 까지 $\dot x=\lambda x+\sin t$ 위에서 스칼라 점화식을 실행하고 닫힌 형태 해와 비교합니다. 느린 비율 $\lambda=-1$ 과 빠른 비율 $\lambda=-50$ 두 경우에 대해 정확한 인자 $e^{h\lambda}$ 옆에 $1+h\lambda$ 를 나란히 출력합니다.

<!--en:7c3dea74-->
점화식 자체는 아무 근사도 하지 않으므로 유일한 오차는 각 스텝 동안 사인파가 가만히 멈춰 있다고 가정한 영차 유지 오차뿐입니다. 이 오차는 스텝 크기에 거의 비례해 줄어듭니다. $\lambda=-1$ 에서는 $h=0.5$, $0.1$, $0.02$ 일 때 각각 $0.068$, $0.0097$, $0.0018$ 입니다. 눈여겨볼 행은 상태가 과거를 잊는 시간 $1/|\lambda|$ 보다 스물다섯 배나 긴 $h=0.5$ 스텝을 쓴 $\lambda=-50$ 입니다. 거기서도 정확한 인자는 $1.4\times10^{-11}$ 이고 오차는 $0.0016$ 에 불과한 반면, 인자 $1+h\lambda=-24$ 였다면 상태가 진작 폭발했을 것입니다. :numref:`subsec_zoh` 의 모델들은 바로 이 사실에 기댑니다. 감쇠율이 음수로 유지되는 한 훈련이 어떤 스텝 크기를 고르더라도 점화식이 발산하지 않습니다.

<!--en:dd19c715-->
### 과도 성장

<!--en:30c707b9-->
고윳값에 따른 판정에는 아직 밝혀 두어야 할 단서 하나가 남아 있습니다. 모든 모드가 감쇠하면 상태는 결국 0으로 가지만, 가는 도중 내내 길이 $\|\mathbf x(t)\|$ 가 단조롭게 줄어들어야 하는 것은 아닙니다. 삼각 행렬 하나가 이를 바로 보여 줍니다:

<!--en:9bc15eb9-->
두 고윳값은 $-1$ 과 $-2$ 로 둘 다 음수입니다. 둘째 행에는 $x_2$ 만 들어 있으므로 $x_2(t)=e^{-2t}$ 입니다. 그러면 첫째 행은 외부 입력이 있는 감쇠 방정식 $\dot x_1=-x_1+10e^{-2t}$ 가 되며 :eqref:`eq_mdl-ode-variation-of-constants` 의 공식으로부터 다음을 얻습니다:

<!--en:e086a4b3-->
첫째 좌표는 $0$ 에서 출발해 도함수 $10(2e^{-2t}-e^{-t})$ 가 0이 되는 $e^{-t}=\tfrac12$ 까지 치솟습니다. 그 지점인 $t=\log2\approx0.69$ 에서 $x_1$ 은 $10(\tfrac12-\tfrac14)=2.5$ 이고 $x_2=\tfrac14$ 이므로, 길이 $1$ 로 출발한 상태의 길이가 $\sqrt{2.5^2+0.25^2}\approx2.51$ 까지 커집니다. 그 뒤로는 감쇠로 돌아서며 장기적으로는 더 느린 모드의 비율인 $10e^{-t}$ 처럼 줄어듭니다(:numref:`fig_mdl-dyn-nonnormal-transient`).

<!--en:d21267ac-->
![로그 축에 그린 $\mathbf x_0=(0,1)$ 출발 삼각 계의 상태 길이 $\|\mathbf x(t)\|$. $t=\log 2$ 에서 $2.51$ 까지 치솟은 뒤에야 $10e^{-t}$ 처럼 감쇠합니다. 점선: 같은 고윳값을 가진 대각 행렬 $\boldsymbol\Lambda=\mathrm{diag}(-1,-2)$ 아래 단위 길이 시작점이 시각 $t$ 에 가질 수 있는 최대 길이 $\|e^{\boldsymbol\Lambda t}\|_2=e^{-t}$ 입니다. 두 곡선은 끝에서 같은 기울기로 만나며 고윳값이 결정하는 바는 오직 그 최종 기울기뿐입니다.](../img/mdl-dyn-nonnormal-transient.svg)

<!--en:c485631a-->
원인은 이산 시간 사례를 자세히 다룬 :numref:`subsec_mdl-transient-growth` 의 이유와 똑같습니다. 두 고유벡터 $\mathbf v_1=(1,0)$ 과 $\mathbf v_2=(0.995,\,-0.0995)$ 가 이루는 각도가 고작 $5.7^\circ$ 여서 짧은 벡터 $\mathbf x_0=10.0\,\mathbf v_1-10.05\,\mathbf v_2$ 가 긴 두 벡터의 차이로 표현되기 때문입니다. 두 성분이 서로 다른 속도로 감쇠하면서 둘 다 사라지기 전에 상쇄가 먼저 풀려 버립니다. 고윳값은 점근 감쇠율을 알려 줄 뿐 과도 구간(transient)의 크기는 알려 주지 않습니다. 훈련 곡선을 볼 때도 기억해 둘 만한 사실입니다. 수렴하는 모멘텀 실행도 처음 몇 스텝 동안은 손실이나 노름이 커질 수 있습니다(:exref:`ex_mdl-odes-solvers-transient-growth` 참조).

<!--en:ae06ad0c-->
### 고정점에서의 선형화

<!--en:4fd8dcc1-->
닫힌 형태 해를 갖는 비선형 벡터장은 드물지만, 벡터장이 0이 되는 점 근방에서는 선형 벡터장처럼 행동합니다. 자율 벡터장의 **고정점**(fixed point)은 $\mathbf f(\mathbf x^\star)=\mathbf 0$ 인 상태 $\mathbf x^\star$ 로, 그 자리에 놓인 입자는 영원히 움직이지 않습니다. 연속 미분 가능한 $\mathbf f$ 와 작은 변위 $\boldsymbol\delta(t)=\mathbf x(t)-\mathbf x^\star$ 에 대해 테일러 정리(:numref:`sec_mdl-multivariable_calculus`)를 적용하면 다음을 얻습니다:

<!--en:a98974d9-->
고정점 근방에서 벡터장은 변위보다 빠르게 사라지는 나머지 항을 제외하면 야코비 행렬 $\mathbf J$ 의 선형 벡터장과 같습니다. 나머지 항을 무시해도 될까요? 대부분의 경우 그렇습니다. $\mathbf J$ 의 어떤 고윳값도 실수부가 0이 아닐 때 고정점을 **쌍곡 고정점**(hyperbolic fixed point)이라 부릅니다. 쌍곡 고정점에 대해 여기서 증명 없이 인용하는 하트먼–그로브먼 정리(Hartman–Grobman theorem) :cite:`Hartman.1960,Grobman.1959` 에 따르면, $\mathbf x^\star$ 근방에서 비선형 벡터장의 궤적들은 연속 좌표 변환 차이를 제외하고 $\dot{\boldsymbol\delta}=\mathbf J\boldsymbol\delta$ 의 궤적들과 일치합니다. 따라서 앞선 분류법에 따라 야코비 행렬의 고윳값들이 국소 안정성을 결정합니다.

<!--en:0dff507b-->
연속 시간 경사 하강법 $\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$ 에서 이는 익숙한 사실을 새 언어로 옮긴 것에 불과합니다. 고정점은 손실의 임계점이고 야코비 행렬은 음의 헤세 행렬 $-\mathbf H$ 입니다. 따라서 모든 방향에서 양의 곡률을 갖는 극소점은 안정 결절점이 되고 손실의 안장점은 흐름의 안장점이 됩니다.

<!--en:e3d2063f-->
직접 풀어 볼 유일한 비선형 벡터장은 감쇠 진자입니다. 중력 대 길이 비율 $g/\ell$ 이 1이 되도록 시간 단위를 잡으면 바닥으로부터의 각도 $\phi$ 는 감쇠 계수 $c\ge0$ 에 대해 $\ddot\phi=-\sin\phi-c\dot\phi$ 를 따릅니다. 각속도 $\omega=\dot\phi$ 를 도입하면 야코비 행렬과 함께 다음과 같은 1계 연립방정식이 됩니다:

<!--en:24a31142-->
고정점은 $\omega=0$ 이고 $\sin\phi=0$ 인 점들로, $\phi=0$ 에서 아래로 매달린 진자와 $\phi=\pi$ 에서 거꾸로 세워 균형을 잡은 진자입니다.

<!--en:60785559-->
* 바닥에서 $\mathbf J$ 의 특성다항식은 $\lambda^2+c\lambda+1$ 이며 $c<2$ 일 때 근은 $\lambda=-c/2\pm\mathrm i\sqrt{1-c^2/4}$ 입니다. $c=0.5$ 에서는 $-0.25\pm0.97\,\mathrm i$ 로 안정 나선점이 됩니다. 놓아 준 진자가 약 $2\pi/0.97$ 주기로 흔들리면서 진폭이 $e^{-t/4}$ 처럼 줄어드는 감쇠 진동입니다.

<!--en:cc525fe9-->
* 꼭대기에서 특성다항식은 $\lambda^2+c\lambda-1$ 이며 두 근 $(-c\pm\sqrt{c^2+4})/2$ 의 곱이 $-1$ 이므로 모든 $c$ 에서 한 근은 양수, 한 근은 음수입니다. $c=0.5$ 에서는 $0.78$ 과 $-1.28$ 로 안장점입니다. 오직 한 곡선 위의 시작점들만이 꼭대기로 다가가는데, 정확히 알맞은 속력으로 위로 치켜올려져 연필 끝으로 세운 것처럼 꼭대기에 멈춰 서는 진자에 해당합니다.

<!--en:366728f2-->
야코비 행렬과 그 고윳값을 구하는 똑같은 계산이 한 가지 예외만 빼고 모든 매끄러운 벡터장의 고정점을 분류해 줍니다. 양의 실수부를 갖는 고윳값은 없지만 허수축 위에 고윳값이 놓일 때는 선형화만으로 안정성을 판정할 수 없습니다. 벡터장 $\dot x=-x^3$ 과 $\dot x=x^3$ 은 둘 다 원점에서 야코비 행렬이 $0$ 입니다. 그러나 첫째는 $x(t)=x_0/\sqrt{1+2x_0^2t}\to0$ 으로 안정한 반면 둘째는 $t=1/(2x_0^2)$ 에서 무한대로 달아납니다.

<!--en:c4e36fcf-->
방금 두 방정식을 구별할 수 있었던 것은 해를 직접 풀 수 있었기 때문입니다. 1892년 리아푸노프(Lyapunov)의 아이디어는 해를 풀지 않고도 이런 경우를 판정해 줍니다. 운동이 오직 감소시킬 수만 있는 물리량 하나를 찾는 것입니다. 고정점 $\mathbf x^\star$ 에 대한 **리아푸노프 함수**(Lyapunov function)는 $V(\mathbf x^\star)=0$ 이고 근방의 다른 모든 점에서 $V(\mathbf x)>0$ 이며 어떤 궤적을 따라서도 값이 커지지 않는 상태의 연속 미분 가능 함수 $V$ 입니다:

<!--en:876dacfc-->
가운데 식은 연쇄 법칙이며 궤적을 알 필요 없이 벡터장만 있으면 계산됩니다. $V$ 가 작은 곳에서 출발한 상태는 $V$ 가 더 큰 곳으로 절대 갈 수 없으므로 $\mathbf x^\star$ 근방에 머물며 고정점은 안정합니다. $\mathbf x^\star$ 바깥에서 부등호가 엄밀하게 성립하면 근방의 상태들은 그 고정점으로 수렴합니다. 두 삼차 벡터장에 도함수가 $2x\dot x$ 인 $V(x)=x^2$ 을 대입해 봅시다. $\dot x=-x^3$ 아래에서는 $-2x^4$ 이 되어 원점이 안정합니다. $\dot x=x^3$ 아래에서는 $+2x^4$ 이 되어 모든 궤적을 따라 $x^2$ 이 커지므로 원점이 불안정합니다.

<!--en:6b03b1f3-->
실은 앞에서 이미 이 아이디어를 사용했습니다. 나선에서는 제곱 길이 $V=\|\mathbf x\|^2$ 이 $\dot V=-V$ 를 따랐습니다. 연속 시간 경사 하강법에서는 고립된 극소점에서의 값을 기준으로 잰 손실이 $\tfrac{d}{dt}\mathcal L=\nabla\mathcal L^\top\dot{\mathbf x}=-\|\nabla\mathcal L\|^2$ 이므로 그 극소점 근방의 리아푸노프 함수가 됩니다(:exref:`ex_mdl-odes-solvers-gradient-flow-orbits` 참조). 그리고 진자에는 바닥에서 0이 되는 운동 에너지 더하기 위치 에너지 $E=\tfrac12\omega^2+1-\cos\phi$ 가 있어 다음 비율로 변합니다:

<!--en:7ad57f3f-->
감쇠는 에너지를 오직 덜어 낼 수만 있습니다. 이는 야코비 행렬이 아무 말도 해 주지 못하는 바닥에서 멀리 떨어진 큰 진폭의 흔들림에서도 성립합니다. $\omega=0$ 인 양 끝 전환점에서는 한 순간 에너지가 멈추므로 부등호가 엄밀하지는 않으며, 그럼에도 감쇠 진자가 결국 멈춰 선다는 사실을 보이려면 여기서는 생략하는 논증 한 단계가 더 필요합니다. 야코비 행렬에는 기계적인 계산 레시피가 딸려 있지만 리아푸노프 함수에는 그런 레시피가 없어 직접 추측해야 하며, 보통 에너지나 손실이 첫 번째 후보가 됩니다.

<!--en:2f244db9-->
지금까지는 공식이 모든 일을 해 주었습니다. 그러나 신경망으로 주어진 벡터장에는 공식이 전혀 없으며 컴퓨터는 그저 스텝을 밟아 나갈 수밖에 없습니다. 화살표를 읽고, 조금 이동한 뒤, 다시 화살표를 읽는 것입니다. 그러한 스텝들은 자신이 모방하는 진짜 궤적에서 얼마나 멀어지며, 원래 방정식은 멀쩡한데 스텝만 실패할 수도 있을까요?

<!--en:30ac03ff-->
## 요약

<!--en:6323980f-->
상미분방정식은 모든 점에서 속도를 지정하며, 첫 번째 질문은 그것이 운동을 유일하게 결정하는가입니다. 벡터장이 전역 립시츠이면 결정됩니다. 순방향이든 역방향이든 각 점을 지나는 유일한 궤적이 존재하므로 흐름 사상이 전단사 함수가 되어 벡터장으로 모델을 정의할 수 있습니다. 선형 계는 $e^{\mathbf At}=\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$ 로 풀리며 고윳값의 실수부가 감쇠를, 허수부가 회전을 결정합니다. 각 스텝 동안 입력을 상수로 유지하면 미분방정식이 정확한 점화식으로 바뀌며 원래 방정식이 안정할 때 모든 스텝 크기에서 안정합니다. 고윳값은 과도 성장이 아니라 장기 감쇠율을 알려 주며, 쌍곡 고정점에서는 야코비 행렬을 통해 비선형 벡터장을 분류합니다. 야코비 행렬로 판정할 수 없거나 변위가 클 때는 에너지나 손실처럼 어떤 궤적도 증가시킬 수 없는 물리량인 리아푸노프 함수가 판정을 내려 줍니다. 물론 해 공식이 존재하지 않을 때 이 도구들만으로 궤적이 직접 계산되지는 않습니다.

<!--en:2294243a-->
## 연습 문제

<!--en:9dc8c524-->
1. **지수 하나, 두 가지 실패.** $\alpha>0$ 에 대해 $\dot x=|x|^\alpha$ 를 생각합시다.
    1. $0<\alpha<1$ 일 때 $x(0)=0$ 을 만족하는 모든 해를 구하고 $\alpha=\tfrac12$ 이 :numref:`fig_mdl-dyn-uniqueness-fan` 의 부채꼴을 주는지 확인하십시오. 피카르–린델뢰프 정리의 어떤 가정이 어느 점에서 깨집니까?
    1. $\alpha=1$ 일 때는 정리가 적용됩니다. $L$ 은 얼마이며 $x(0)=0$ 에서 출발한 해는 무엇입니까?
    1. $\alpha>1$ 이고 $x_0>0$ 일 때 본문이 $\dot x=x^2$ 을 푼 방식($x^{1-\alpha}$ 을 미분) 그대로 방정식을 풀고 해가 무한대에 도달하는 시각을 구하십시오. 이번에는 어떤 가정이 깨집니까? 그럼에도 $x(0)=0$ 에서 출발한 해는 여전히 유일함을 보이십시오. (두 해 모두 짧은 시간 동안은 상수 $\alpha$ 로 립시츠인 $|x|\le1$ 안에 머뭅니다. 짧은 구간에서 증명의 유일성 단계를 적용한 뒤 재출발하십시오.)
    1. $\alpha=\tfrac12$ 사례에서 시간을 역전시키십시오. $x\ge0$ 에 대한 방정식 $\dot x=-\sqrt x$ 는 적절한 단위에서 바닥 구멍으로 물이 빠져나가는 양동이의 수위를 기술합니다(토리첼리의 법칙). 모든 해가 유한 시간 안에 $0$ 에 도달해 그곳에 머묾을 보이십시오. 빈 양동이만 보아서는 언제 물이 다 빠졌는지 알 수 없습니다. 흐름 사상에 관한 따름정리의 어느 진술이 깨집니까?
   :exlabel:`ex_mdl-odes-solvers-uniqueness-exponent`

<!--en:c275d724-->
1. **궤적들의 분리.** 신경망 ODE(:numref:`sec_mdl-neural-odes-cnf`)가 적분하는 형태의 벡터장 $\mathbf{f}(\mathbf{x}) = \mathbf W_2 \tanh(\mathbf W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$ 를 생각합시다.
    1. 스펙트럼 노름에서 $\mathbf{f}$ 가 상수 $L = \|\mathbf W_2\|\,\|\mathbf W_1\|$ 로 립시츠임을 보이십시오. 증명은 $\tanh$ 의 어떤 성질을 사용합니까? $\tanh$ 를 ReLU로 바꾸면 상한이 달라집니까?
    1. 립시츠 상수가 $L$ 인 자율 벡터장의 두 궤적을 $\mathbf{x}(t)$ 와 $\mathbf{y}(t)$ 라 합시다. $\|\mathbf{x}(t) - \mathbf{y}(t)\|^2$ 을 미분하여 다음을 보이십시오:

       $$
       e^{-Lt}\|\mathbf{x}(0) - \mathbf{y}(0)\|
       \le \|\mathbf{x}(t) - \mathbf{y}(t)\|
       \le e^{Lt}\|\mathbf{x}(0) - \mathbf{y}(0)\| .
       $$

       서로 다른 두 점에서 출발한 두 궤적에 대해 하한은 무엇을 함축합니까? 두 부등식은 $\Phi_T$ 와 그 역함수의 립시츠 상수에 대해 무엇을 함축합니까?
   :exlabel:`ex_mdl-odes-solvers-trajectory-separation`

<!--en:7a64e5f0-->
1. **중복 고윳값.** 실수 $\lambda$ 를 갖는 행렬 $\mathbf A=\left(\begin{smallmatrix}\lambda&1\\0&\lambda\end{smallmatrix}\right)$ 는 단일 고윳값과 오직 하나의 고유방향만 가지므로 :eqref:`eq_mdl-ode-matrix-exp-eig` 의 공식이 적용되지 않습니다.
    1. $\mathbf A=\lambda\mathbf I+\mathbf N$ 으로 쓰고 $\mathbf N^2=\mathbf 0$ 을 이용해 $e^{\mathbf At}=e^{\lambda t}\left(\begin{smallmatrix}1&t\\0&1\end{smallmatrix}\right)$ 임을 보이십시오. 여기서는 왜 지수 함수를 쪼갤 수 있습니까?
    1. $\mathbf x_0=(0,1)$ 에서 출발하면 첫째 좌표는 $te^{\lambda t}$ 입니다. $\lambda<0$ 일 때 최댓값과 그때의 시각을 구하십시오. 어떤 $\lambda$ 에서 인자 $t$ 가 $\lambda$ 의 부호만으로 내렸을 판정을 바꿉니까?
    1. :numref:`subsec_mdl-ode-transient-growth` 에 나온 행렬의 두 고윳값이 서로 가까워지게 해 봅시다. $\left(\begin{smallmatrix}-1&10\\0&-1-\varepsilon\end{smallmatrix}\right)$ 와 $\mathbf x_0=(0,1)$ 에 대해 $x_1(t)$ 와 $\varepsilon\to0$ 극한을 구하십시오. 이 극한에서 두 고유방향 사이의 각도는 어떻게 변하며, 이는 대각화할 수 없는 행렬에 대해 무엇을 말해 줍니까?
   :exlabel:`ex_mdl-odes-solvers-repeated-eigenvalue`

<!--en:6c7425ef-->
1. [code] **영차 유지.** $\lambda<0$ 인 스칼라 방정식 $\dot x=\lambda x+b\,u(t)$ 를 생각합시다(:numref:`sec_ssm` 의 이산화 규칙 연습 문제에서는 영차 유지를 이 방정식을 점화식으로 바꾸는 다른 세 가지 방법과 비교합니다).
    1. :eqref:`eq_mdl-ode-zoh` 의 식을 1차원으로 특수화하여 $\bar a=e^{h\lambda}$ 와 $\bar b=(e^{h\lambda}-1)\,b/\lambda$ 를 얻고 $\lambda\to0$ 일 때 $\bar b$ 의 극한을 구하십시오. 상수 입력에 대해 점화식과 미분방정식이 같은 값으로 수렴함을 보이십시오.
    1. 움직이는 입력의 표본 $u(t_n)$ 들 위에서 점화식은 계단 함수로 구동되는 방정식을 정확히 풉니다. 계단 함수가 평균적으로 $h/2$ 만큼 지연된 입력임을 논하고, $h$ 의 1차 항까지 시각 $T$ 에서의 오차 크기가 $\tfrac h2\bigl|\int_0^Te^{\lambda(T-s)}\,b\,u'(s)\,ds\bigr|$ 임을 결론지으십시오. $\lambda=-1$, $b=1$, $u=\sin$, $T=2$ 에서 이 값을 구해 :numref:`subsec_mdl-ode-driven-linear` 의 셀이 $\lambda=-1$ 에 대해 출력한 세 오차와 얼마나 가까운지 비교하십시오.
    1. 해당 소절의 셀을 수정해 각 스텝의 중점 $u(t_n+h/2)$ 에서 입력을 표본 추출하게 하십시오. 이제 $\lambda=-1$ 의 오차는 $h$ 에 따라 어떻게 줄어들며 그 이유는 무엇입니까?
   :exlabel:`ex_mdl-odes-solvers-zero-order-hold`

<!--en:af708a52-->
1. [code] **과도 성장과 비정규성.** ● 본문에서는 과도 성장을 보이는 행렬 하나를 살펴보았습니다. 이 연습 문제에서는 과도 성장이 고유벡터들 사이의 각도에 어떻게 의존하는지 구하고 모멘텀에서 이를 다시 만납니다.
    1. $\mathbf A_\nu=\left(\begin{smallmatrix}-1&\nu\\0&-2\end{smallmatrix}\right)$ 와 $\mathbf x_0=(0,1)$ 에 대해 $x_1(t)=\nu(e^{-t}-e^{-2t})$ 임을 보이고 $x_1$ 의 최댓값과 도달 시각을 구하십시오. $\|\mathbf x(t)\|$ 가 한 번이라도 $\|\mathbf x_0\|$ 을 넘게 되는 최소 $\nu$ 를 수치적으로 구하십시오.
    1. $\mathbf A_\nu$ 의 두 고유벡터 사이 각도를 $\nu$ 의 함수로 구하고, $\mathbf x_0$ 를 고유기저로 표현한 뒤 두 큰 성분의 상쇄 풀림으로 과도 성장을 설명하십시오.
    1. $\nu=1,5,10,20$ 에 대해 수치적으로 $\max_t\|e^{\mathbf A_\nu t}\|_2$ 를 구하고 $(0,1)$ 출발 궤적의 정점과 비교하십시오. 왜 전자가 후자보다 작을 수 없습니까?
    1. $\mathcal L(x)=\tfrac\lambda2x^2$ 위의 헤비볼 모멘텀은 점화식 $x_{k+1}=(1+\beta-\eta\lambda)x_k-\beta x_{k-1}$ 이며, :numref:`sec_mdl-euler-runge-kutta` 의 :exref:`ex_mdl-odes-solvers-heavy-ball-ode` 에서는 이를 감쇠 진동자로부터 유도합니다. 이는 $\mathbf M=\left(\begin{smallmatrix}1+\beta-\eta\lambda&-\beta\\1&0\end{smallmatrix}\right)$ 에 대한 선형 사상 $(x_{k+1},x_k)=\mathbf M(x_k,x_{k-1})$ 입니다. $\mathbf M$ 이 정규 행렬이 아님, 즉 $\mathbf M\mathbf M^\top\ne\mathbf M^\top\mathbf M$ 임을 보이십시오(정규 행렬은 직교 고유벡터를 가지며 과도 성장이 없습니다; :numref:`subsec_mdl-transient-growth`). $\beta=0.9$ 에 대해 $\eta\lambda=0.1$ 과 $\eta\lambda=3$ 에서 고윳값을 구하고 두 경우 모두 절댓값이 $\sqrt\beta\approx0.95$ 임을 확인하십시오. 둘 다 정지 상태 $x_0=x_{-1}=1$ 에서 실행하십시오. 어느 실행에서 $\|(x_{k+1},x_k)\|$ 가 감쇠하기 전에 성장하며, 몇 스텝 동안 어느 정점까지 커지고 첫 스텝에서 손실에는 무슨 일이 일어납니까? 모멘텀 실행의 첫 몇 반복을 보고 발산으로 속단하는 일에 대해 이 결과가 무엇을 시사합니까?
   :exlabel:`ex_mdl-odes-solvers-transient-growth`

<!--en:8c220ea4-->
1. **그레이디언트 흐름은 맴돌 수 없다.** $\mathcal L$ 이 두 번 연속 미분 가능하고 아래로 유계라 하고 그레이디언트 흐름 $\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$ 를 생각합시다.
    1. $\tfrac{d}{dt}\mathcal L(\mathbf x(t))=-\|\nabla\mathcal L(\mathbf x(t))\|^2$ 임을 보이십시오. 이로부터 어떤 궤적도 한 번 떠난 점으로 다시 돌아올 수 없으므로 그레이디언트 흐름에는 닫힌 궤도도 중심점도 없음을 결론지으십시오.
    1. 위 항등식을 $0$ 부터 $T$ 까지 적분하여 $\min_{t\le T}\|\nabla\mathcal L(\mathbf x(t))\|^2\le(\mathcal L(\mathbf x_0)-\inf\mathcal L)/T$ 임을 보이십시오. 이 상한에는 손실에 대한 가정 중 어느 것이 필요 없었습니까?
    1. $x_1$ 은 값 $x_1x_2$ 를 내리고 $x_2$ 는 올리는 게임 $\min_{x_1}\max_{x_2}x_1x_2$ 는 벡터장 $\dot x_1=-x_2$, $\dot x_2=x_1$, 즉 회전 $\mathbf K$ 를 갖습니다. 이 벡터장이 어떤 함수의 음의 그레이디언트도 될 수 없음을 보이십시오($\partial f_1/\partial x_2$ 와 $\partial f_2/\partial x_1$ 을 비교하십시오). (a)의 결과는 단일 손실을 훈련하는 일과 두 플레이어를 서로 맞서 훈련하는 일의 차이에 대해 무엇을 말해 줍니까?
   :exlabel:`ex_mdl-odes-solvers-gradient-flow-orbits`

<!--en:08d9d6ed-->
1. **선형화의 한계.**
    1. 벡터장 $\dot x=x^2$ 은 본문의 두 삼차 벡터장처럼 원점에서 야코비 행렬이 $0$ 입니다. :numref:`sec_mdl-ode-existence-uniqueness` 에 나온 해는 모든 시작점 $x_0$ 에 대해 성립합니다. 상태가 원점으로 다가가는 시작점들을 구하십시오. 원점은 안정합니까, 불안정합니까, 아니면 한쪽에서만 안정합니까? 하트먼–그로브먼 정리는 이 세 벡터장에 대해 무엇을 말해 줍니까?
    1. 감쇠 진자에서 바닥 정지점이 나선점에서 결절점으로 바뀌는 감쇠 계수 $c$ 를 구하십시오. $c=0.5$, $c=2$, $c=4$ 에서 바닥 근방의 위상 초상화를 그리고 각 경우에 놓아 준 진자가 어떻게 움직이는지 설명하십시오.
    1. 손실 $\mathcal L(w_1,w_2)=\tfrac12(w_1w_2-1)^2$ 은 두 가중치의 곱을 타깃 $1$ 에 맞추는 가장 작은 심층 선형 신경망의 손실입니다. 그레이디언트 흐름 $\dot{\mathbf w}=-\nabla\mathcal L(\mathbf w)$ 를 적고 모든 고정점을 구한 뒤 원점을 분류하십시오. 곡선 $w_1w_2=1$ 위의 모든 점에서 야코비 행렬이 고윳값 $0$ 과 $-(w_1^2+w_2^2)$ 을 가짐을 보이십시오. 왜 고정점들로 이루어진 곡선 위의 어떤 점도 쌍곡 고정점이 될 수 없으며, 그럼에도 음의 고윳값은 여전히 무엇을 알려 줍니까?
   :exlabel:`ex_mdl-odes-solvers-linearization-limits`

<!--en:da2ea984-->
[토론](https://d2l.discourse.group/t/36837)

<!--en:e7f22f91-->
상미분방정식, 위상 초상화 및 흐름<br>**벡터장 · 피카르–린델뢰프 유일성 · 전단사 흐름 · 행렬 지수 함수 · 위상 초상화**

<!--en:4e05de68-->
::: {.slide title="속도장은 언제 유일한 운동을 결정하는가?"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:654a794b-->
- **전역 립시츠 ($\dot{x} = -x, x_0 = 1$):** 모든 $[0, T]$ 위에서 유일한 해 $x(t) = e^{-t}$ 가 존재하여 가역 흐름 $\Phi_t(x_0) = e^{-t}x_0$ 를 정의합니다.

<!--en:1979111b-->
- **비립시츠 ($\dot{x} = \sqrt{|x|}, x_0 = 0$):** 무수히 많은 해 $x_c(t) = (t-c)^2/4$ 가 $0$ 에서 갈라져 나와 유일성과 가역성이 깨집니다.

<!--en:90374138-->
- **국소 립시츠 ($\dot{x} = x^2, x_0 > 0$):** 국소적으로는 유일하지만 유한 시각 $t^\star = 1/x_0$ 에 $\infty$ 로 폭발합니다.

<!--en:09fd35c3-->
::: {.slide title="기본 운동: 지수 감쇠와 회전"}

<!--en:b47479c8-->
[구성 요소]{.kicker}

<!--en:b2ec6167-->
- **방사형 감쇠 ($\dot{x} = -x$):** 속도가 거리에 비례해 안쪽을 가리키며 $|x(t)| = e^{-t}|x_0|$ 로 줄어듭니다.

<!--en:942c478a-->
- **직교 회전 ($\mathbf{K} = \left(\begin{smallmatrix}0 & -1 \\ 1 & 0\end{smallmatrix}\right)$ 인 $\dot{\mathbf{x}} = \mathbf{K}\mathbf{x}$):** $\mathbf{x}^\top\mathbf{K}\mathbf{x} = 0$ 이므로 속도가 위치에 수직이며 단위 각속력으로 길이 $\frac{d}{dt}\|\mathbf{x}\|^2 = 0$ 을 보존합니다.

<!--en:c054243a-->
- **결합 평면 나선 ($\mathbf{A} = -\tfrac12\mathbf{I} + \mathbf{K}$):** 고윳값 $\lambda = -0.5 \pm \mathrm{i}$ 가 $1\text{ rad/s}$ 로 회전하면서 $e^{-t/2}$ 로 감쇠합니다.

<!--en:d33fce0d-->
::: {.slide title="진행 예제: 감쇠 더하기 회전은 나선이다"}

<!--en:884f9431-->
[벡터장]{.kicker}

<!--en:49299a46-->
절반의 감쇠율과 단위 회전을 결합하면 평면 진행 계 $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ 가 만들어집니다:

<!--en:da3aab77-->
- **시스템 행렬:** $\mathbf{A} = -\tfrac{1}{2}\mathbf{I} + \mathbf{K} = \left(\begin{smallmatrix}-0.5 & -1 \\ 1 & -0.5\end{smallmatrix}\right)$.

<!--en:9e1a3119-->
- **길이 진화:** 회전 항 $\mathbf{K}$ 는 길이를 보존하고 $-\tfrac{1}{2}\mathbf{I}$ 는 수축시킵니다:
  $$\frac{d}{dt}\|\mathbf{x}\|^2 = 2\,\mathbf{x}^\top \mathbf{A}\mathbf{x} = -\|\mathbf{x}\|^2$$

<!--en:7fa8a8fd-->
- **나선 궤적:** 노름이 $\|\mathbf{x}(t)\| = e^{-t/2}\|\mathbf{x}_0\|$ 로 감쇠하면서 $1$ rad/s로 회전해 고정점 $\mathbf{x}^\star = \mathbf{0}$ 으로 들어갑니다.

<!--en:baba7de1-->
- **고윳값 서명:** $\mathbf{A}$ 는 복소 고윳값 $\lambda = -0.5 \pm \mathrm{i}$ 를 갖습니다(실수부 $=$ 감쇠율 $-\tfrac{1}{2}$, 허수부 $=$ 각속력 $\pm 1$).

<!--en:65c8ab99-->
::: {.slide title="초깃값 문제와 적분 형태"}

<!--en:b2ddf5af-->
[형식적 정의]{.kicker}

<!--en:b21552be-->
일반적인 1계 상미분방정식은 시작 상태와 함께 모든 점과 매 순간에서의 속도 벡터를 지정합니다:

<!--en:8e5d6e64-->
- **벡터장 ($\mathbf{f}: \mathbb{R}^d \times \mathbb{R} \to \mathbb{R}^d$):** 시각 $t$ 의 각 위치 $\mathbf{x}$ 에 속도 화살표 $\mathbf{f}(\mathbf{x}, t)$ 를 부여합니다. $\mathbf{f}(\mathbf{x})$ 가 $t$ 와 무관할 때(입자가 움직이는 동안 화살표가 멈춰 있을 때) 계를 **자율**이라 합니다.

<!--en:b783c574-->
- **궤적 ($\mathbf{x}(t)$):** 매 순간 접선 $\dot{\mathbf{x}}(t)$ 가 국소 화살표 $\mathbf{f}(\mathbf{x}(t), t)$ 와 일치하는, $\mathbf{x}_0$ 를 지나는 미분 가능 곡선입니다.

<!--en:fee421ef-->
- **동치 적분 형태:** 미적분학의 기본 정리로 양변을 $0$ 부터 $t$ 까지 적분하면 상태가 초깃값 더하기 누적 속도로 표현됩니다:
  $$\mathbf{x}(t) = \mathbf{x}_0 + \int_0^t \mathbf{f}(\mathbf{x}(s), s)\,ds$$

<!--en:f4144cab-->
::: {.slide title="유일성이 깨질 때: 비립시츠 분기"}

<!--en:db490683-->
[반례]{.kicker}

<!--en:2d395cab-->
한 점 근방에서 속도가 너무 급격히 변하면 단일 초기 조건에서 무수히 많은 유효 궤적이 갈라져 나올 수 있습니다:

<!--en:2e5e7f0d-->
- **부채꼴 방정식:** 정지 상태($x_0 = 0$)에서 출발한 $\dot{x} = \sqrt{|x|}$ 를 생각합시다.

<!--en:5a1fcc94-->
- **무수히 많은 해:** $x(t) \equiv 0$ 외에도 입자는 임의의 출발 시각 $c \ge 0$ 까지 $0$ 에서 기다렸다가 포물선을 따라 떠날 수 있습니다:
  $$x_c(t) = \begin{cases} 0, & t \le c \\ (t - c)^2 / 4, & t > c \end{cases}$$

<!--en:1693e18f-->
- **근본 원인:** $x \to 0^+$ 일 때 도함수 $\frac{d}{dx}\sqrt{x} = \frac{1}{2\sqrt{x}} \to \infty$ 가 되어 원점 근방에서 $|f(x) - f(0)| \le L|x - 0|$ 을 억제하는 선형 상수 $L$ 이 존재하지 않습니다.

<!--en:4f4bfefe-->
::: {.slide title="피카르 반복: 적분으로 해 구축하기"}

<!--en:76c65690-->
[구성적 존재성]{.kicker}

<!--en:0417702b-->
**피카르 적분 연산자** $P$ 는 임의의 연속 경로 $\boldsymbol{\varphi}$ 를 더 정교한 경로로 사상합니다:

<!--en:3501dffe-->
- **고정점 동치성:** $\boldsymbol{\varphi} = P\boldsymbol{\varphi}$ 일 필요충분조건은 $\boldsymbol{\varphi}$ 가 ODE를 푸는 것입니다.

<!--en:83949e4d-->
- **바나흐 수축:** $\mathbf{f}$ 가 전역 $L$-립시츠일 때 $\delta = 1/(2L)$ 로 잡으면 매 스텝 경로 거리가 절반으로 줄며, $\lceil 2LT \rceil$ 번의 균일 재출발로 임의의 구간 $[0, T]$ 전체를 덮습니다.

<!--en:2cda6d9c-->
::: {.slide title="피카르–린델뢰프 존재성 및 유일성 정리"}

<!--en:0fcbf466-->
[핵심 정리]{.kicker}

<!--en:f041125c-->
벡터장이 점마다 변하는 속도에 전역 상한이 주어지면 피카르 연산자 $P$ 가 엄밀한 수축 사상이 됩니다:

<!--en:e5fa8317-->
**정리 (피카르–린델뢰프):** $\mathbf{f}(\mathbf{x}, t)$ 가 $t$ 에 대해 연속이고 $\mathbf{x}$ 에 대해 **전역 $L$-립시츠**이면,
$$\|\mathbf{f}(\mathbf{x}, t) - \mathbf{f}(\mathbf{y}, t)\| \le L\,\|\mathbf{x} - \mathbf{y}\| \qquad \text{for all } \mathbf{x}, \mathbf{y} \in \mathbb{R}^d,\; t \in [0, T],$$
$\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, t)$, $\mathbf{x}(0) = \mathbf{x}_0$ 는 모든 $\mathbf{x}_0$ 와 모든 $T > 0$ 에 대해 $[0, T]$ 위에서 **정확히 하나의** 해를 갖는다.

<!--en:3667f4ce-->
- **짧은 구간에서의 수축:** 경로 거리를 $d(\boldsymbol{\varphi}, \boldsymbol{\psi}) = \max_{t \le \delta}\|\boldsymbol{\varphi}(t) - \boldsymbol{\psi}(t)\|$ 로 재고 적분 안으로 립시츠 상수를 넣으면:
  $$d(P\boldsymbol{\varphi}, P\boldsymbol{\psi}) \le \int_0^\delta L\,\|\boldsymbol{\varphi}(s) - \boldsymbol{\psi}(s)\|\,ds \le L\delta\,d(\boldsymbol{\varphi}, \boldsymbol{\psi})$$

<!--en:468633f8-->
- **전역 확장:** $\delta = \frac{1}{2L}$ 로 택하면 매 피카르 스텝마다 거리가 절반으로 줄어 $[0, \delta]$ 위에서 수렴성과 유일성이 보장됩니다. $L$ 이 전역 상수여서 $\delta$ 가 상태와 무관하므로 $\lceil 2LT \rceil$ 번 재출발하면 $[0, T]$ 전체가 덮입니다.

<!--en:80952ad5-->
::: {.slide title="전역 상한 없는 국소 립시츠: 유한 시간 폭발"}

<!--en:49c0f019-->
[정리의 한계]{.kicker}

<!--en:43a03770-->
$f(x) = x^2$ 처럼 *국소* 립시츠($|x| \le \rho$ 위에서 $L_\rho = 2\rho$)이기만 하면 해가 유한 시간 안에 $+\infty$ 로 달아납니다:

<!--en:036df52c-->
- **정리가 멈추는 이유:** $x(t)$ 가 커질수록 안전한 피카르 스텝 $\delta_\rho = 1/(2L_\rho) = 1/(4\rho)$ 가 줄어들어 재출발 시간들의 합이 유한 시각에 수렴할 수 있습니다. 국소 상수는 잠시 동안만 해를 보장하며, 폭발 시각 $t^\star = 1/x_0$ 은 해 공식에서 바로 읽힙니다.

<!--en:f72b3a4b-->
::: {.slide title="흐름 사상은 공간의 매끄러운 전단사 함수이다"}

<!--en:be301acf-->
[흐름 사상과 가역성]{.kicker}

<!--en:83aadfbc-->
전역 립시츠 벡터장을 고정하고 $\mathbf{x}_0$ 를 변화시키면 **흐름 사상** $\Phi_t(\mathbf{x}_0) = \mathbf{x}(t)$ 가 정의됩니다:

<!--en:7c5b9f23-->
- **전단사성과 비교차성:** 시간 역전($\dot{\mathbf{y}} = -\mathbf{f}(\mathbf{y}, T-s)$) 역시 전역 $L$-립시츠이므로 시공간에서 서로 다른 궤적들은 결코 교차할 수 없으며 $\Phi_T : \mathbb{R}^d \to \mathbb{R}^d$ 는 매끄러운 전단사 함수입니다.

<!--en:f1777f28-->
::: {.slide title="선형 계와 행렬 지수 함수 급수"}

<!--en:9b37e004-->
[선형 ODE]{.kicker}

<!--en:68508eaa-->
$\dot{x} = ax$ 의 해가 $x(t) = e^{at}x_0$ 이듯 $d$ 차원 선형 계 $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ 의 해는 **행렬 지수 함수** 거듭제곱급수로 주어집니다:

<!--en:006ccca1-->
- **보편 수렴성:** 스펙트럼 노름의 준승법성($\|\mathbf{A}^k\| \le \|\mathbf{A}\|^k$) 덕분에 급수의 각 항이 수렴하는 스칼라 지수 급수 $e^{\|\mathbf{A}\||t|}$ 에 의해 지배됩니다.

<!--en:927b1c1b-->
- **항별 미분:** 급수를 미분하면 $\mathbf{x}(t) = e^{\mathbf{A}t}\mathbf{x}_0$ 가 유일한 피카르–린델뢰프 해($L = \|\mathbf{A}\|_2$)임을 알 수 있습니다:
  $$\frac{d}{dt}e^{\mathbf{A}t} = \sum_{k=1}^\infty \frac{\mathbf{A}^k t^{k-1}}{(k-1)!} = \mathbf{A}\sum_{j=0}^\infty \frac{(\mathbf{A}t)^j}{j!} = \mathbf{A}e^{\mathbf{A}t}$$

<!--en:367e8dea-->
::: {.slide title="독립 고유모드로의 스펙트럼 분리"}

<!--en:54cce930-->
[고윳값 분해]{.kicker}

<!--en:5e432331-->
$\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$ 로 대각화하면 $(\mathbf{A}t)^k = \mathbf{V}(\boldsymbol{\Lambda}t)^k\mathbf{V}^{-1}$ 로 망원 소거되어 행렬 지수 함수가 분리됩니다:

<!--en:18568d64-->
- **모드 중첩:** $\mathbf{x}_0 = \sum_{j=1}^d c_j\mathbf{v}_j$ 로 전개하면 계가 $d$ 개의 독립 스칼라 지수 함수 $\mathbf{x}(t) = \sum_{j=1}^d c_j e^{\lambda_j t}\mathbf{v}_j$ 로 분리됩니다.

<!--en:ecdd5b1d-->
::: {.slide title="평면 나선의 닫힌 형태 행렬 지수 함수"}

<!--en:0b66c979-->
[가환 행렬]{.kicker}

<!--en:5529fb2b-->
$-\tfrac12\mathbf{I}$ 와 $\mathbf{K}$ 는 서로 가환이므로 $e^{(-\frac12\mathbf{I} + \mathbf{K})t} = e^{-t/2\mathbf{I}}e^{\mathbf{K}t}$ 입니다:

<!--en:c79b4d08-->
- **$\mathbf{K}$ 의 순환 거듭제곱:** $\mathbf{K}^2 = -\mathbf{I}$ 이므로 짝수 차수 합은 $\cos t\,\mathbf{I}$, 홀수 차수 합은 $\sin t\,\mathbf{K}$ 가 됩니다.

<!--en:9e1dfab1-->
- **비가환 주의:** $\mathbf{P}\mathbf{Q} \neq \mathbf{Q}\mathbf{P}$ 일 때는 $e^{\mathbf{P}+\mathbf{Q}} \neq e^{\mathbf{P}}e^{\mathbf{Q}}$ 입니다.

<!--en:8426aec9-->
::: {.slide title="행렬 복리 극한은 기껏해야 O(1/n)으로 수렴한다"}

<!--en:1b718c47-->
[수치 검증]{.kicker}

<!--en:15235b60-->
선형 벡터장을 따라 길이 $t/n$ 인 짧은 스텝을 $n$ 번 밟으면 복리 근사 $(\mathbf{I} + t\mathbf{A}/n)^n \approx e^{\mathbf{A}t}$ 를 얻으며, 각 고윳값에서의 오차는 $\log(1 + z) = z - z^2/2 + \cdots$ 을 따릅니다:

<!--en:afbe814b-->
::: {.slide title="고윳값 스펙트럼과 평면 위상 초상화"}

<!--en:72437262-->
[안정성 분류]{.kicker}

<!--en:81a2caed-->
각 고윳값을 $\lambda_j = a_j + \mathrm{i}\,b_j$ 로 쓰면 모드 크기는 각속력 $b_j$ 로 회전하면서 $|e^{\lambda_j t}| = e^{a_j t}$ 로 스케일링됩니다:

<!--en:1043917c-->
- **점근 안정 ($\max_j a_j < 0$):** 모든 모드가 가장 느린 고윳값 $-\max_j \operatorname{Re}\lambda_j$ 가 정하는 속도로 $\mathbf{0}$ 을 향해 감쇠합니다.

<!--en:57be10ce-->
- **불안정 ($\max_j a_j > 0$):** 팽창 고유벡터 $\mathbf{v}_j$ 방향 성분을 가진 모든 초기 상태가 지수적으로 달아납니다.

<!--en:53ba49e5-->
- **그레이디언트 흐름 대 게임:** 연속 경사 하강법 $\dot{\mathbf{x}} = -\mathbf{H}\mathbf{x}$ 는 대칭 헤세 행렬 $\mathbf{H}$ 가 순실수 고윳값만 가져 결절점과 안장점만 만드는 반면(윗줄), GAN 같은 최소–최대 게임은 복소 고윳값을 가져 중심점이나 나선을 그리며 맴돕니다(아랫줄).

<!--en:a09199eb-->
::: {.slide title="외부 입력 선형 계와 상수 변화법"}

<!--en:6f1aa65e-->
[상태 공간 모델]{.kicker}

<!--en:9477a65c-->
연속 시간 상태 공간 모델(SSM)에서는 외부 입력 시퀀스 $\mathbf{u}(t)$ 가 입력 행렬 $\mathbf{B}$ 를 통해 은닉 상태를 구동합니다:

<!--en:98b5fe48-->
- **적분 인자 ($e^{-\mathbf{A}t}$):** 자유 운동을 따라 상태를 $t = 0$ 으로 되돌리면 곱 규칙에 의해 $\mathbf{A}\mathbf{x}$ 항이 소거됩니다:
  $$\frac{d}{dt}\left(e^{-\mathbf{A}t}\mathbf{x}(t)\right) = e^{-\mathbf{A}t}\big(\dot{\mathbf{x}}(t) - \mathbf{A}\mathbf{x}(t)\big) = e^{-\mathbf{A}t}\mathbf{B}\mathbf{u}(t)$$

<!--en:7e4e36fb-->
- **상수 변화법 공식:** $0$ 부터 $t$ 까지 적분하고 $e^{\mathbf{A}t}$ 를 곱하면 상태가 감쇠한 시작점 더하기 과거 모든 입력에 대한 합성곱으로 표현됩니다:
  $$\mathbf{x}(t) = e^{\mathbf{A}t}\mathbf{x}_0 + \int_0^t e^{\mathbf{A}(t-s)}\,\mathbf{B}\mathbf{u}(s)\,ds$$

<!--en:80628228-->
::: {.slide title="영차 유지: SSM을 위한 정확한 이산화"}

<!--en:8b924e9f-->
[정확한 점화식]{.kicker}

<!--en:f4f354e6-->
각 스텝 동안 입력을 상수로 유지하면($[t_n, t_n + h)$ 위에서 $\mathbf{u}(s) = \mathbf{u}_n$) 상태 공간 모델(S4, Mamba)의 **정확한 ZOH 점화식**을 얻습니다:

<!--en:6d0092e4-->
- **무조건부 안정성:** $\operatorname{Re}\lambda < 0$ 이면 *모든* 스텝 크기 $h > 0$ 에서 $|\bar{a}| = e^{h\operatorname{Re}\lambda} < 1$ 입니다($\lambda = -50, h = 0.05$ 일 때 $\bar{a} = e^{-2.5} \approx 0.082$ 인 반면 오일러의 $1 + h\lambda = -1.5$ 는 폭발함).

<!--en:1e1623a0-->
::: {.slide title="빠른 모드와 느린 모드에 걸친 영차 유지 측정"}

<!--en:f473cea7-->
[수치 실험]{.kicker}

<!--en:7969fa86-->
각 스텝에서 입력을 상수로 유지한 채 $\dot{x} = \lambda x + \sin t$ 를 $T = 2$ 까지 적분하면 $h|\lambda| = 25$ 에서조차 불안정성 없이 움직이는 사인파에 대한 $O(h)$ 유지 오차만 발생합니다:

<!--en:47f3c515-->
$\lambda = -50$, $h = 0.5$ 에서 스텝은 완화 시간 $1/|\lambda|$ 보다 $25\times$ 길지만, $1 + h\lambda = -24$ 가 폭발하는 것과 달리 ZOH 점화식은 흔들림 없이 안정하게 유지됩니다($e^{h\lambda} = 1.4 \times 10^{-11}$, 오차 $1.6 \times 10^{-3}$).

<!--en:212a1247-->
::: {.slide title="비정규 행렬과 감쇠 전 과도 성장"}

<!--en:c11ee6eb-->
[과도 동역학]{.kicker}

<!--en:fa2e9b03-->
$\mathbf{A}\mathbf{A}^\top \neq \mathbf{A}^\top\mathbf{A}$ 일 때는 거의 나란한 고유벡터들 때문에 점근 감쇠에 앞서 상당한 과도 성장이 일어날 수 있습니다:

<!--en:bc1fe4fc-->
- **$2.5\times$ 노름 급증:** $\lambda_1 = -1, \lambda_2 = -2 < 0$ 인데도 두 고유벡터가 $5.7^\circ$ 간격으로 놓여 있어 $\|\mathbf{x}(t)\|$ 가 $t = \log 2$ 에서 $2.51$ 까지 치솟은 뒤에야 감쇠합니다(모멘텀 초기 스파이크의 원인).

<!--en:06620a31-->
::: {.slide title="쌍곡 고정점에서의 국소 선형화"}

<!--en:8f51ad16-->
[비선형 계]{.kicker}

<!--en:8e2928ec-->
고정점 $\mathbf{f}(\mathbf{x}^\star) = \mathbf{0}$ 근방에서 매끄러운 비선형 ODE는 야코비 선형화 $\dot{\boldsymbol{\delta}} = \mathbf{J}(\mathbf{x}^\star)\boldsymbol{\delta}$ 처럼 거동합니다:

<!--en:4a1c5a2d-->
- **하트먼–그로브먼 정리:** $\mathbf{x}^\star$ 가 **쌍곡 고정점**(모든 $j$ 에 대해 $\operatorname{Re}\lambda_j \neq 0$)이면 국소 비선형 흐름은 $\dot{\boldsymbol{\delta}} = \mathbf{J}\boldsymbol{\delta}$ 와 위상 공액(topologically conjugate)입니다.

<!--en:2dec53fc-->
- **감쇠 진자 ($\ddot{\phi} + 0.5\dot{\phi} + \sin\phi = 0$):** 아래로 늘어진 바닥 $(0, 0)$ 은 $\lambda = -0.25 \pm 0.97\mathrm{i}$(안정 나선점)이고, 거꾸로 선 꼭대기 $(\pi, 0)$ 은 $\lambda = +0.78, -1.28$(불안정 안장점)입니다.

<!--en:2a22073e-->
::: {.slide title="개념 점검: 유일성, 스펙트럼 및 이산화"}

<!--en:26a317d8-->
[이해도 점검]{.kicker}

<!--en:807395a5-->
벡터장, 행렬 지수 함수, 국소 안정성에 대한 이해를 점검해 보십시오:

<!--en:9936dd28-->
1. **전역 존재성과 유일성:** 스칼라 벡터장 $\dot{x} = \tanh(x)$, $\dot{x} = x^3$, $\dot{x} = |x|^{1/3}$ 가운데 모든 시작점 $x_0 \in \mathbb{R}$ 에서 $[0, T]$ 위의 유일한 궤적을 보장하는 것은 무엇입니까?

<!--en:4d0972e1-->
2. **그레이디언트 흐름 초상화:** 두 번 미분 가능한 손실 $\mathcal{L}$ 위의 연속 시간 경사 하강법 $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$ 가 임계점 $\mathbf{x}^\star$ 주위를 나선으로 맴돌 수 있습니까?

<!--en:c1574285-->
3. **SSM 스텝 안정성:** 스텝 $h = 0.1$ 로 이산화한 $\dot{x} = -100x + u(t)$ 에서 정확한 ZOH 상태 승수 $\bar{a}$ 와 순진한 선형 승수 $1 + h\lambda$ 를 비교하십시오.

<!--en:557b98b6-->
**정답:**

<!--en:812de3bd-->
1. 오직 $\dot{x} = \tanh(x)$ 뿐입니다($L = \max \operatorname{sech}^2(x) = 1$ 로 전역 립시츠). 벡터장 $x^3$ 은 $x_0 \ne 0$ 에서 유한 시간에 폭발하고, $|x|^{1/3}$ 은 $x_0 = 0$ 에서 립시츠 유일성을 위배합니다.

<!--en:6e02cb6f-->
2. **아니오:** 모든 임계점에서 $-\nabla\mathcal{L}$ 의 야코비 행렬은 음의 대칭 헤세 행렬 $-\mathbf{H}(\mathbf{x}^\star)$ 이며 그 고윳값들은 순실수($\mathrm{i}b_j = 0$)입니다. 그레이디언트 흐름은 결절점과 안장점만 만들 뿐 나선이나 중심점을 만들지 못합니다.

<!--en:484476c9-->
3. 정확한 ZOH는 $\bar{a} = e^{-10} \approx 4.5 \times 10^{-5}$(안정한 수축)을 주는 반면, $1 + h\lambda = 1 - 10 = -9$ 는 스텝마다 $9\times$ 씩 폭발합니다.

<!--en:277fad9d-->
::: {.slide title="요약: 상미분방정식과 흐름"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:a9beea2b-->
| 개념 | 수학적 형태 | 딥러닝 및 시스템 역할 |

<!--en:6e7a2e03-->
| **피카르–린델뢰프 정리** | $\|\mathbf{f}(\mathbf{x},t) - \mathbf{f}(\mathbf{y},t)\| \le L\|\mathbf{x} - \mathbf{y}\|$ | $[0, T]$ 위에서 교차하지 않는 유일한 궤적 보장 |

<!--en:9944859b-->
| **전단사 흐름 사상** | $\Phi_T(\mathbf{x}_0) = \mathbf{x}(T)$, $\Phi_T^{-1} = \Phi_{-T}$ | 신경망 ODE와 연속 정규화 흐름의 가역성 확보 |

<!--en:3dcc1f3b-->
| **행렬 지수 함수** | $e^{\mathbf{A}t} = \mathbf{V}\mathrm{diag}(e^{\lambda_1 t}, \ldots, e^{\lambda_d t})\mathbf{V}^{-1}$ | 선형 동역학을 $d$ 개의 독립 고유모드로 분리 |

<!--en:5638d654-->
| **고윳값 안정성** | $\lambda_j = a_j + \mathrm{i}b_j \implies |e^{\lambda_j t}| = e^{a_j t}$ | 실수부 $a_j < 0$ 이 감쇠율, 허수부 $b_j$ 가 회전 결정 |

<!--en:3bf046c9-->
| **영차 유지 (ZOH)** | $\mathbf{x}_{n+1} = e^{\mathbf{A}h}\mathbf{x}_n + \mathbf{A}^{-1}(e^{\mathbf{A}h}-\mathbf{I})\mathbf{B}\mathbf{u}_n$ | 상태 공간 모델의 정확하고 무조건 안정한 점화식 |

<!--en:50dcccbc-->
| **야코비 선형화** | $\dot{\boldsymbol{\delta}} = \mathbf{J}(\mathbf{x}^\star)\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$ | 고정점 분류 (그레이디언트 흐름의 극소점 대 안장점) |
