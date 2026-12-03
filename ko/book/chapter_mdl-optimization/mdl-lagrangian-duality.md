<!--en:572c847e-->
# 쌍대성

<!--en:e7119089-->
반복 솔버가 더 이상 진전을 이루지 못하고 수렴을 보고했을 때 자연스러운 질문 하나가 남습니다. 솔버가 반환한 점이 실제로 최적일까요? 비제약 볼록 함수에서는 그레이디언트가 0인지 확인하는 것만으로 질문이 즉시 해결됩니다(:numref:`sec_mdl-convexity`). 그러나 제약 조건이 있을 때는 최적점이 대개 0이 아닌 그레이디언트를 지닌 채 경계 위에 놓이므로(:numref:`sec_mdl-constrained-optimization-duality`) 그 단순한 판정법이 사라집니다. 따라서 수치 솔버와 수학적 증명 모두 다른 도구, 곧 최적값에 대한 신뢰할 만한 하한(lower bound)이 필요합니다. 이 절에서는 그러한 하한을 체계적으로 구축하는 방법을 전개하고 KKT 조건의 라그랑주 승수가 실제로 무엇을 측정하는지 밝혀냅니다.

<!--en:52215460-->
그 어려움을 구체적으로 보려면 :numref:`subsec_mdl-kkt-conditions` 의 클리핑 문제로 돌아가 봅시다. 거기서 단위 원판 $\|\mathbf{x}\| \le 1$ 위에서 목표점 $\mathbf{x}_0 = (3, 4)$ 까지의 제곱 거리 $\tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$ 을 최소화하여 최적값 $8$ 을 갖는 최적점 $\mathbf{x}^\star = (0.6, 0.8)$ 을 찾았습니다(나중에 레이블과 볼록 켤레의 인자를 위해 $\mathbf{y}$ 를 남겨 두고자 여기서는 $\mathbf{y}$ 대신 $\mathbf{x}_0$ 이라 적습니다). 이제 어떤 반복 솔버가 $\mathbf{x} = (0.55, 0.835)$ 에서 멈추었다고 상상해 보십시오. 이 점은 $\|\mathbf{x}\|^2 = 0.9997 \le 1$ 이므로 실행 가능하며 목적 함숫값 $8.01$ 을 달성합니다. $8.01$ 이 거의 최적인지, 아니면 원판 안의 다른 어떤 점이 $7$ 에 도달하는지 어떻게 알 수 있을까요? 참 최적점에서의 그레이디언트는 $(-2.4, -3.2)$ 로 0과는 거리가 멀고, 원판에는 무한히 많은 점이 들어 있으므로 하나씩 대입해 보는 일은 불가능합니다.

<!--en:777003f0-->
핵심 아이디어는 제약 조건을 목적 함수 안으로 접어 넣는 것입니다. 제약 함수 $\tfrac12(\|\mathbf{x}\|^2 - 1)$ 의 음이 아닌 배수 $\lambda \ge 0$ 을 목적 함수에 더합시다. 모든 실행 가능한 점에서 이 추가 항은 양수가 아니므로 수정된 목적 함수를 $\mathbb{R}^2$ *전체*에서 최소화하면 제약 최적값 이하의 값이 나와야 합니다. 따라서 $\lambda \ge 0$ 을 하나 고를 때마다 비제약 최소화를 통해 하한이 하나씩 만들어지며, $\lambda = 4$ 는 하한 $8$ 을 내놓아 솔버가 찾은 $8.01$ 이 최적값으로부터 $0.01$ 이내에 있음을 즉시 증명해 줍니다. 이처럼 가장 촘촘한 하한을 찾는 과정이 동반 최적화 문제인 *쌍대 문제*(dual problem)를 정의합니다. 놀랍게도 쌍대 문제는 원래 문제가 볼록하지 않을 때조차 언제나 볼록합니다. 엄격 실행 가능 점을 갖는 볼록 문제에서는 쌍대 최적값이 제약 최적값과 일치하며, 최적 승수들은 각 제약 조건을 완화할 때 최적값이 얼마나 빠르게 개선되는지 알려 줍니다.

<!--en:5ccb2b35-->
이하에서는 먼저 이 하한 아이디어로 클리핑 문제의 최적성을 증명하고 모든 최적화 문제에서 성립하는 두 줄짜리 논증인 *약쌍대성*(weak duality)을 진술합니다. 이어서 이 절에서 유일하게 미묘한 기하학적 단계가 담긴 볼록 문제의 *강쌍대성*(strong duality)을 확립하고, 최적 승수들을 *그림자 가격*(shadow price)으로 해석하여 가중치 감쇠를 노름 제약과 직접 연결합니다. 선형 제약 문제의 쌍대를 계산하는 편리한 도구인 *볼록 켤레*(convex conjugate)를 소개한 뒤(1회독 시 가볍게 훑고 넘어가도 좋습니다), 시사하는 바가 큰 세 가지 예제—서포트 벡터 머신, 물 채우기(water-filling) 전력 할당, 그리고 최선의 쌍대 하한이 최적값보다 엄격히 아래에 머무는 비볼록 문제—를 차례로 풀어 봅니다. 모든 계산은 NumPy만으로 충분할 만큼 작으며 플롯은 `d2l`이 처리합니다.

<!--en:40c031e5-->
## 쌍대 문제

<!--en:e47938fc-->
첫 번째 목표는 실행 가능한 점들을 일일이 확인하지 않고도 클리핑 문제의 어떤 실행 가능 점도 $8$ 미만의 값을 달성하지 못함을 증명하는 것입니다. 이 절의 모든 하한은 단 하나의 초등적 관찰 위에 서 있습니다. 임의의 실행 가능 점에서 모든 부등식 제약 함수는 양수가 아니라는 사실입니다.

<!--en:67511456-->
### 단일 승수로부터 얻는 하한

<!--en:57d90043-->
클리핑 문제를 다시 떠올려 봅시다. $\mathbf{x}_0 = (3, 4)$ 에 대해 $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$ 조건 아래 $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$ 을 최소화합니다. $g$ 에 인수 $\tfrac12$ 을 넣은 것은 단순히 그 그레이디언트를 $\mathbf{x}$ 와 같게 만들기 위함입니다. KKT 조건으로부터 해는 이미 알고 있습니다. 최적값 $p^\star = \tfrac12(5 - 1)^2 = 8$ 을 갖는 $\mathbf{x}^\star = \mathbf{x}_0 / \|\mathbf{x}_0\| = (0.6, 0.8)$ 과, 정류성 조건 $\nabla f(\mathbf{x}^\star) + \lambda^\star \mathbf{x}^\star = (-2.4, -3.2) + 4\,(0.6, 0.8) = \mathbf{0}$ 으로 결정되는 최적 승수 $\lambda^\star = 4$ 입니다.

<!--en:0bb19240-->
이제 임의의 승수 $\lambda \ge 0$ 과 임의의 실행 가능 점 $\mathbf{x}$ 를 택합시다. $g(\mathbf{x}) \le 0$ 이고 $\lambda \ge 0$ 이므로 두 수의 곱 $\lambda g(\mathbf{x})$ 는 양수가 아니며 이는 $f(\mathbf{x}) + \lambda g(\mathbf{x}) \le f(\mathbf{x})$ 를 뜻합니다. 좌변을 $\mathbb{R}^2$ 전체에서 최소화하면 값이 더 작아질 수밖에 없으므로 그 비제약 최솟값은 기껏해야 $f(\mathbf{x})$ 이하입니다. 이것이 모든 실행 가능한 $\mathbf{x}$ 에서 성립하므로 가장 좋은 실행 가능한 $\mathbf{x}$ 에서도 성립합니다:

<!--en:12379109-->
좌변을 명시적으로 계산해 봅시다. 최소화되는 함수는 라그랑주 함수 $\mathcal{L}(\mathbf{x}, \lambda) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2 + \tfrac\lambda2(\|\mathbf{x}\|^2 - 1)$ 입니다. 임의의 $\lambda \ge 0$ 에 대해 이는 헤세 행렬 $(1 + \lambda)\mathbf{I}$ 를 갖는 $\mathbf{x}$ 의 볼록 이차함수이므로 그레이디언트 $(\mathbf{x} - \mathbf{x}_0) + \lambda \mathbf{x}$ 가 0이 되는 곳에서 유일한 최소화점 $\mathbf{x}(\lambda) = \mathbf{x}_0 / (1 + \lambda)$ 를 갖습니다. $\lambda$ 를 키울수록 $\mathbf{x}_0$ 이 원점 쪽으로 더 강하게 수축합니다. $\mathbf{x}(\lambda) - \mathbf{x}_0 = -\lambda\mathbf{x}_0 / (1 + \lambda)$ 와 $\|\mathbf{x}_0\|^2 = 25$ 를 이용해 $\mathbf{x}(\lambda)$ 를 다시 라그랑주 함수에 대입하면 $\tfrac12\|\mathbf{x}(\lambda) - \mathbf{x}_0\|^2 = \tfrac{25}{2}\lambda^2/(1+\lambda)^2$ 및 $\tfrac\lambda2\|\mathbf{x}(\lambda)\|^2 = \tfrac{25}{2}\lambda/(1+\lambda)^2$ 을 얻습니다. 이 두 분수를 합치면 인수 $(1 + \lambda)$ 하나가 약분되어 최솟값이 $\lambda$ 의 간단한 함수로 남습니다:

<!--en:8ea99047-->
두 항은 서로 반대 방향으로 당깁니다. $\lambda$ 가 커질수록 첫째 항은 $12.5$ 를 향해 올라가는 반면, $g$ 안의 상수 $-\tfrac12$ 에서 나온 둘째 항은 한계 없이 선형으로 떨어집니다. 가장 촘촘한 하한은 이 두 효과가 균형을 이루는 곳에 놓입니다.

<!--en:bf076653-->
숫자 몇 개를 대입해 보면 이 균형이 구체적으로 드러납니다. $q(0) = 0$, $q(1) = 5.75$, $q(2) = 7.33$, $q(3) = 7.875$, $q(4) = 8$, $q(5) = 7.92$, $q(8) = 7.11$ 입니다. 이 값들 하나하나는 모두 $p^\star$ 의 유효한 하한입니다. 미분하면 $q'(\lambda) = \tfrac{25}{2(1 + \lambda)^2} - \tfrac12$ 을 얻으며 이는 $(1 + \lambda)^2 = 25$, 곧 $\lambda = 4$ 일 때 0이 됩니다. $q''(\lambda) = -25/(1 + \lambda)^3 < 0$ 이므로 $\lambda = 4$ 가 유일한 최대점이며 $q(4) = 10 - 2 = 8 = p^\star$ 를 달성합니다. 최선의 하한이 참 최적값과 일치하고 이를 달성하는 승수가 바로 KKT 승수입니다. 이로써 솔버가 찾은 값 $8.01$ 이 최적값으로부터 $0.01$ 이내임이 보증되며, 최적화하지 않은 추측값 $\lambda = 3$ 만으로도 이미 $0.135$ 이내임이 보증됩니다.

<!--en:f09aa88d-->
왜 하필 $\lambda = 4$ 가 최적값을 정확히 맞힐까요? 라그랑주 최소화점에서의 제약 함숫값 $g(\mathbf{x}(\lambda)) = \tfrac12\bigl(25/(1 + \lambda)^2 - 1\bigr)$ 을 들여다봅시다. $\lambda < 4$ 일 때는 승수가 너무 약해 최소화점을 단위 원판 안으로 끌어당기지 못하므로(예컨대 $\mathbf{x}(1) = (1.5, 2)$ 는 노름이 $2.5$ 입니다), $g(\mathbf{x}(\lambda)) > 0$ 이 되어 하한이 실행 불가능한 점을 반영합니다. $\lambda > 4$ 일 때는 승수가 최소화점을 원판 안쪽으로 너무 깊이 끌어당기므로(예컨대 $\mathbf{x}(8)$ 은 노름이 $\tfrac59$ 입니다), $\lambda g(\mathbf{x}(\lambda)) < 0$ 이 하한을 다시 아래로 끌어내립니다. 정확히 $\lambda = 4$ 에서 최소화점 $\mathbf{x}(4) = (0.6, 0.8)$ 이 경계 원 위에 내려앉아 페널티 항 $\lambda g(\mathbf{x}(\lambda))$ 가 사라지고 하한이 실행 가능 점의 목적 함숫값과 일치합니다.

<!--en:ff322069-->
이 하한들이 어떻게 거동하는지 보기 위해 $\lambda$ 값들의 격자 위에서 $p^\star$ 와 나란히 $q(\lambda)$ 를 플롯해 봅시다.

<!--en:820973a4-->
결과 곡선은 오목하며 모든 곳에서 수평선 $p^\star = 8$ 아래에 머물다가 $\lambda = 4$ 에서 한 번 접합니다. 놀랍게도 이곳의 오목성은 원판의 기하학과는 아무 상관이 없습니다. 지금 바로 보이겠지만 쌍대 함수는 *모든* 최적화 문제에서 오목합니다.

<!--en:0f078303-->
### 라그랑주 쌍대 함수

<!--en:dc07b7a5-->
위 하한 논증의 어느 부분도 클리핑 문제의 특수성에 의존하지 않았습니다. :numref:`subsec_mdl-kkt-conditions` 의 일반 제약 문제에 똑같은 구성을 적용해 봅시다:

<!--en:8fc1451c-->
최적값 $p^\star$ 는 모든 실행 가능 점에 걸친 $f$ 의 하한(infimum)으로 정의합니다(실행 가능 점이 없으면 $p^\star = +\infty$). 여기서 $\mathcal{D}$ 는 $f$ 와 모든 제약 함수가 정의되는 정의역이며, 이 절 마지막의 쌍대성 간격 예제에서 $[0, 1]$ 을 단단한 제약으로 남겨 둘 때처럼 별도로 집합을 유지하지 않는 한 단순히 $\mathbb{R}^n$ 입니다. 라그랑주 함수는 제약 조건마다 승수를 하나씩 도입하며,

<!--en:593d2a74-->
부등식에는 $\lambda_i \ge 0$ 이고 등식에는 $\nu_j \in \mathbb{R}$ 로 부호 제약이 없습니다. 모든 좌표 $i$ 에 대해 $\lambda_i \ge 0$ 임을 나타내기 위해 $\boldsymbol{\lambda} \succeq 0$ 이라 적습니다.

<!--en:d1c47070-->
고정된 승수에 대해 $\mathbf{x}$ 위로 라그랑주 함수를 최소화하면 이 하한 구성이 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 의 함수로 바뀝니다. **라그랑주 쌍대 함수**(Lagrange dual function)는 다음과 같습니다:

<!--en:49672262-->
말로 풀면 $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 는 단단한 제약들을 내려놓고 $\boldsymbol{\lambda}$ 와 $\boldsymbol{\nu}$ 로 가중치를 준 선형 페널티들로 대체했을 때 $f$ 가 얼마나 낮아질 수 있는지 묻습니다. 클리핑 문제에서는 이것이 :eqref:`eq_mdl-opt-ball-dual` 의 식을 주었습니다. 일반적으로 이 하한은 달성되지 않을 수도 있고 심지어 $-\infty$ 일 수도 있습니다. 예컨대 $-x \le 0$ 조건 아래 $x$ 를 최소화한다고 합시다. 라그랑주 함수 $(1 - \lambda)x$ 는 $\lambda = 1$ 이 아닌 한 아래로 유계가 아니므로 $q(1) = 0$ 이고 그 밖의 모든 $\lambda$ 에서는 $q(\lambda) = -\infty$ 입니다. $-\infty$ 라는 하한은 자명하게 참이지만 아무 쓸모가 없습니다. $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) > -\infty$ 인 승수들의 집합을 $q$ 의 *유효 정의역*(effective domain)이라 부르며, 아래에서 서포트 벡터 머신 쌍대를 유도할 때 이 암묵적 정의역 제한이 명시적인 등식 제약으로 수면 위에 드러날 것입니다.

<!--en:1eca180d-->
$f$, $g_i$, $h_j$ 에 볼록성이나 미분 가능성조차 포함해 그 어떤 가정도 두지 않은 채 $q$ 의 두 가지 근본 성질이 성립합니다.

<!--en:f61675fa-->
**명제 (쌍대 함수는 오목하다).** *임의의 주 문제(primal problem)에 대해 :eqref:`eq_mdl-opt-dual-function` 의 $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 는 오목하다.*

<!--en:a6b2ddff-->
**증명.** 임의의 $\mathbf{x} \in \mathcal{D}$ 를 고정하자. 승수들이 $\mathcal{L}$ 에 선형으로 들어가므로 사상 $(\boldsymbol{\lambda}, \boldsymbol{\nu}) \mapsto \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ 는 아핀이다. 쌍대 함수 $q$ 는 이 아핀 함수족의 점별 하한이다. 따라서 그래프 위 또는 아래에 놓이는 점들의 집합인 **하이포그래프**(hypograph)는 이 아핀 함수들 아래쪽 반공간들의 교집합이다. 볼록 집합들의 임의의 교집합은 볼록하므로 $q$ 는 오목하다. $\blacksquare$

<!--en:b449d6fc-->
:numref:`fig_mdl-opt-dual-envelope` 에서는 클리핑 문제에 대해 이 구성을 그려 보여 줍니다. 각 파선은 고정된 한 $\mathbf{x}$ 의 라그랑주 함수를 $\lambda$ 의 함수로 그린 직선이며 $q$ 는 그 모든 직선 아래에 머무는 곡선입니다. 클리핑 문제의 목적 함수는 마침 볼록하지만 논증에서는 그 사실을 한 번도 쓰지 않았습니다. 직선들의 하방 포락선(lower envelope)은 $f$ 와 $g$ 가 어떤 모양을 띠든 오목합니다.

<!--en:8dd7c903-->
![하방 포락선으로서의 클리핑 문제 쌍대 함수. 고정된 각 $\mathbf{x}$ 가 직선 $\lambda \mapsto \mathcal{L}(\mathbf{x}, \lambda)$(파선) 하나씩을 기여하며 $q(\lambda)$ 는 이 직선들이 $\lambda$ 에서 취하는 가장 낮은 값이다. 그려진 직선들은 여러 $\lambda$ 값에서의 최소화점 $\mathbf{x}(\lambda) = \mathbf{x}_0/(1+\lambda)$ 에 속하며 각각 자기 자신의 $\lambda$ 에서 $q$ 에 접한다(점). $\mathbf{x}^\star = \mathbf{x}(4)$ 의 직선은 $g(\mathbf{x}^\star) = 0$ 이므로 수평이며 최대점 $d^\star = q(4) = p^\star = 8$ 에서 $q$ 에 접한다.](../img/mdl-opt-dual-envelope.svg)

<!--en:4cc68c5a-->
**명제 (약쌍대성).** *$\mathbf{x}$ 가 실행 가능하고 $\boldsymbol{\lambda} \succeq 0$ 이면 $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le f(\mathbf{x})$ 이다. 결과적으로 다음이 성립한다:*

<!--en:480fe1c0-->
**증명.** 임의의 실행 가능 $\mathbf{x}$ 와 임의의 $\boldsymbol{\lambda} \succeq 0$ 에 대해 ($\lambda_i \ge 0$ 및 $g_i(\mathbf{x}) \le 0$ 이므로) $\lambda_i g_i(\mathbf{x}) \le 0$ 이고 $\nu_j h_j(\mathbf{x}) = 0$ 이다. 따라서 다음을 얻는다:

<!--en:1bcd02d2-->
좌변에서 $\boldsymbol{\lambda} \succeq 0$ 인 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 위로 상한(supremum)을 취하고 우변에서 실행 가능 $\mathbf{x}$ 위로 하한을 취하면 :eqref:`eq_mdl-opt-weak-duality` 의 부등식을 얻는다. $\blacksquare$

<!--en:21660043-->
약쌍대성은 클리핑 문제의 모든 $q(\lambda)$ 를 보증된 하한으로 만들어 주었던 바로 그 두 줄짜리 부등식입니다. 또한 KKT 승수에서 똑같은 부등식 사슬을 평가해 상보적 여유성으로 두 부등호를 모두 등호로 조였던 :numref:`subsec_mdl-kkt-conditions` 의 KKT 충분성 증명 이면의 정확한 동력이기도 합니다.

<!--en:569722bc-->
$\boldsymbol{\lambda} \succeq 0$ 과 $\boldsymbol{\nu}$ 위에서 $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 를 최대화하는 문제를 **쌍대 문제**(dual problem)라 부릅니다. 볼록 집합 위에서 오목 함수를 최대화하므로 주 문제가 심하게 비볼록일 때조차 쌍대 문제는 *언제나* 볼록 최적화 문제입니다. 그 최적값 $d^\star$ 는 이 구성이 제공할 수 있는 가장 촘촘한 하한이며 쌍대 실행 가능한 모든 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 가 유효한 하한을 줍니다. 음이 아닌 차이 $p^\star - d^\star \ge 0$ 이 **쌍대성 간격**(duality gap)입니다. 클리핑 문제에서는 간격이 0이었던 반면 마지막 풀이 예제에서는 엄격한 양의 간격이 나타날 것입니다. 자연스러운 다음 질문은 간격이 사라짐을 언제 미리 보장할 수 있는가입니다.

<!--en:8d7df980-->
## 강쌍대성

<!--en:3c57ca05-->
클리핑 문제에서는 최선의 쌍대 하한이 주 최적값과 정확히 일치했습니다. 그러나 비볼록 문제에서는 쌍대 하한이 엄격히 못 미쳐 답의 일부만을 보증할 수 있습니다. 다행히도 두 가지 온건한 재료—볼록성과 엄격 실행 가능 점 단 하나—만 있으면 간격을 닫기에 충분합니다. 달성 가능한 제약 함숫값과 목적 함숫값의 간단한 기하학적 그림을 보면 왜 두 조건이 모두 필요한지 알 수 있습니다.

<!--en:9ad8f1db-->
### Slater 조건

<!--en:ca1f9704-->
**명제 (Slater 조건은 강쌍대성을 함의한다).** *문제가 볼록($f$ 와 모든 $g_i$ 가 볼록이고 모든 $h_j$ 가 아핀)이며 Slater 조건(:numref:`subsec_mdl-constraint-qualifications`)을 만족한다고 하자. 즉 아핀이 아닌 모든 부등식 제약 $g_i$ 에 대해 $g_i(\bar{\mathbf{x}}) < 0$ 을 만족하는 실행 가능 점 $\bar{\mathbf{x}}$ 가 $\mathcal{D}$ 의 상대적 내부에 존재한다고 하자. 그러면 $d^\star = p^\star$ 이며, $p^\star$ 가 유한할 때마다 쌍대 최적점이 달성된다.*

<!--en:82193ac2-->
이는 :numref:`subsec_mdl-kkt-conditions` 에서 볼록 문제를 위해 도입했던 바로 그 제약 조건 자격입니다. 적어도 한 점이 모든 휘어진 부등식 제약의 엄격한 내부에 놓여야 합니다(다차원에서의 전체 증명은 :citet:`Boyd.Vandenberghe.2004` 의 5.3.2절을 참조하십시오). 클리핑 문제는 Slater 조건을 손쉽게 만족합니다. $f$ 와 $g$ 가 모두 볼록이고 원점 $\mathbf{0}$ 이 $g(\mathbf{0}) = -\tfrac12 < 0$ 을 만족하기 때문입니다. 따라서 도함수를 단 한 번 계산해 보기도 전에 $q(4) = p^\star$ 는 이미 보장되어 있었습니다.

<!--en:5b53975c-->
볼록성과 엄격 실행 가능성이 *왜* 간격을 닫아 주는지 이해하기 위해 단일 부등식 제약 $g(\mathbf{x}) \le 0$ 을 갖는 문제를 생각해 봅시다. 모든 점 $\mathbf{x} \in \mathcal{D}$ 를 그 제약 함숫값과 목적 함숫값의 쌍 $(g(\mathbf{x}), f(\mathbf{x}))$ 로 보내고 이 쌍들의 위쪽과 오른쪽에 놓인 점들을 모두 모읍시다:

<!--en:13a2b897-->
이 $(u, t)$-평면에서 실행 가능한 점들은 $u \le 0$ 에 대응하므로 주 최적값 $p^\star$ 는 단순히 세로축 $u = 0$ 위에서 $\mathcal{A}$ 가 도달하는 가장 낮은 높이 $t$ 입니다. 이제 $\lambda \ge 0$ 을 고정합시다. 주어진 $\mathbf{x}$ 가 기여하는 모든 $(u, t)$ 위에서 선형 함수 $t + \lambda u$ 는 $(g(\mathbf{x}), f(\mathbf{x}))$ 에서 최소화되므로 $q(\lambda) = \inf_{(u, t) \in \mathcal{A}} (t + \lambda u)$ 입니다. 기하학적으로는 기울기 $-\lambda$ 인 직선 $t + \lambda u = c$ 를 아래에서 위로 밀어 올려 $\mathcal{A}$ 를 막 지지하게 만들 때 세로축 $u = 0$ 위에서의 절편이 곧 $q(\lambda)$ 입니다. 집합 $\mathcal{A}$ 전체가 이 지지 직선 위 또는 위쪽에 놓이므로 절편 $q(\lambda)$ 는 결코 $p^\star$ 를 넘을 수 없습니다. 이것이 눈으로 본 약쌍대성입니다(:numref:`fig_mdl-opt-primal-dual-gap`).

<!--en:63c7230c-->
![쌍대성의 지지 직선 기하학. 모든 $\mathbf{x}$ 가 $(g(\mathbf{x}),f(\mathbf{x}))$ 로 사상되며 음영 집합 $\mathcal{A}$ 는 이 쌍들과 그 위쪽 및 오른쪽의 모든 점을 담는다. $\lambda$ 에서 쌍대 함수를 평가하는 일은 기울기 $-\lambda$ 인 직선을 밀어 올려 아래에서 $\mathcal{A}$ 를 지지하게 만드는 것이며 $u=0$ 에서의 절편이 $q(\lambda)$ 이다. (a) 클리핑 문제: $\mathcal{A}$ 가 볼록하고 $\mathbf{0}$ 이 엄격 실행 가능하므로 최적 지지 직선이 기울기 $-4$ 로 $(0,p^\star)$ 에 접해 $d^\star=p^\star=8$ 을 준다. (b) $x\le\tfrac12$ 아래 $[0,1]$ 위에서 $-x^2$ 최소화: $\mathcal{A}$ 가 비볼록이어서 가장 높은 지지 직선이 $(0,p^\star)$ 보다 엄격히 아래로 지나가며 $d^\star=-\tfrac12<-\tfrac14=p^\star$ 를 남긴다.](../img/mdl-opt-primal-dual-gap.svg)

<!--en:fd143e5f-->
이 기하학을 갖추고 나면 단일 부등식 제약에 대한 강쌍대성 증명이 투명해집니다.

<!--en:84ceb212-->
**증명 ($g(\bar{\mathbf{x}}) < 0$ 이고 $p^\star$ 가 유한한 단일 부등식 제약).** 첫째, $\mathcal{A}$ 는 볼록이다. $\mathbf{x}_1$ 과 $\mathbf{x}_2$ 가 기여한 $\mathcal{A}$ 의 임의의 두 점 $(u_1, t_1)$, $(u_2, t_2)$ 와 임의의 $\theta \in [0, 1]$ 을 택하자. $g$ 의 볼록성에 의해 내분점 $\mathbf{x}_\theta = \theta\mathbf{x}_1 + (1 - \theta)\mathbf{x}_2$ 는 $g(\mathbf{x}_\theta) \le \theta g(\mathbf{x}_1) + (1 - \theta) g(\mathbf{x}_2) \le \theta u_1 + (1 - \theta) u_2$ 를 만족하며 $f$ 에 대해서도 같은 부등식이 성립한다. 따라서 $(u_1, t_1)$ 과 $(u_2, t_2)$ 의 볼록 결합은 $\mathcal{A}$ 에 속한다.

<!--en:1b9651b0-->
둘째, $(0, p^\star)$ 는 $\mathcal{A}$ 의 경계 위에 놓인다. $\mathcal{A}$ 의 점들의 극한인 반면 모든 $\varepsilon > 0$ 에 대해 $(0, p^\star - \varepsilon) \notin \mathcal{A}$ 이기 때문이다. 볼록 집합의 모든 경계점은 지지 직선을 허용한다. 즉 모든 $(u, t) \in \mathcal{A}$ 에 대해 $\gamma t + \lambda u \ge \gamma p^\star$ 를 만족하는 영 아닌 벡터 $(\lambda, \gamma) \neq (0, 0)$ 이 존재한다(:citet:`Boyd.Vandenberghe.2004` 의 2.5.2절; :numref:`sec_mdl-convexity` 에서 부분 그레이디언트를 만들어 낸 것과 똑같은 기하학적 사실이다). $\mathcal{A}$ 가 위쪽과 오른쪽으로 한없이 뻗어 있으므로 반드시 $\gamma \ge 0$ 및 $\lambda \ge 0$ 이어야 한다.

<!--en:c053643c-->
만약 $\gamma = 0$ 일 수 있을까? 그렇다면 지지 직선이 수직선이 되고 $\lambda > 0$ 이어서 $\mathcal{A}$ 전체에서 $\lambda u \ge 0$(따라서 $u \ge 0$)이 강제된다. 이는 $u = g(\bar{\mathbf{x}}) < 0$ 을 기여하는 엄격 실행 가능 점 $\bar{\mathbf{x}}$ 와 모순된다. 그러므로 $\gamma > 0$ 이다. 양변을 $\gamma$ 로 나누면 모든 $(u, t) \in \mathcal{A}$ 에 대해 $t + (\lambda/\gamma)\,u \ge p^\star$ 를 얻으며 이는 $q(\lambda/\gamma) \ge p^\star$ 를 뜻한다. 약쌍대성과 결합하면 $q(\lambda/\gamma) = p^\star$, 곧 쌍대 최적점이 달성되며 $p^\star$ 와 일치한다. $\blacksquare$

<!--en:50f6400b-->
증명에서 두 가정이 얼마나 깔끔하게 분리되는지 주목하십시오. 볼록성은 $\mathcal{A}$ 를 볼록하게 만들어 $(0, p^\star)$ 에 지지 직선이 존재하도록 하는 데 딱 한 번 쓰입니다. Slater 조건은 무한 승수에 해당할 수직 지지 직선을 막는 데 딱 한 번 쓰입니다. :numref:`fig_mdl-opt-primal-dual-gap` 의 패널 (a)에서 클리핑 문제의 노름 $\|\mathbf{x}\| = r$ 인 점은 최소 목적 함숫값 $\tfrac12(5 - r)^2$ 과 제약 함숫값 $u = \tfrac12(r^2 - 1)$ 을 가지므로 $\mathcal{A}$ 의 하단 경계는 곡선 $t = \tfrac12\bigl(5 - \sqrt{1 + 2u}\bigr)^2$ 입니다. $u = 0$ 에서의 기울기는 $-4$ 로서 기울기 $-\lambda^\star = -4$ 인 최적 지지 직선과 일치합니다. 패널 (b)는 이 절 마지막의 비볼록 예제를 미리 보여 줍니다. 거기서는 $\mathcal{A}$ 가 반대쪽으로 휘어 있어 $\mathcal{A}$ 아래의 모든 직선이 $(0, p^\star)$ 보다 엄격히 아래로 지나갑니다.

<!--en:fc55be48-->
### 안장점

<!--en:5d43e006-->
강쌍대성은 쌍대 함수를 아예 언급하지 않은 채 순전히 라그랑주 함수만의 언어로 다시 진술할 수도 있습니다. 주 문제를 최소–최대(min–max) 문제로 다시 쓸 수 있음에 주목하십시오. 임의의 $\mathbf{x} \in \mathcal{D}$ 에 대해

<!--en:66d24b5c-->
$\mathbf{x}$ 가 어느 제약이라도 위반하면 해당 승수의 크기를 키워 $\mathcal{L}$ 을 $+\infty$ 로 보낼 수 있고, $\mathbf{x}$ 가 실행 가능하면 승수들이 할 수 있는 최선은 여유가 있는 모든 제약에서 $\lambda_i = 0$ 으로 놓아 $f(\mathbf{x})$ 를 남기는 것입니다. 결과적으로 $p^\star = \inf_{\mathbf{x}} \sup_{\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu}} \mathcal{L}$ 인 반면 정의상 $d^\star = \sup_{\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu}} \inf_{\mathbf{x}} \mathcal{L}$ 입니다. 약쌍대성은 단순히 이변수 함수라면 무엇에나 성립하는 보편 부등식 $\sup \inf \le \inf \sup$ 입니다. 강쌍대성은 값을 바꾸지 않고도 최소화와 최대화의 순서를 맞바꿀 수 있다고 말합니다. 두 최적점이 모두 달성될 때 이 순서 교환 가능성은 라그랑주 함수의 안장점 존재성과 동치입니다.

<!--en:165d5173-->
**명제 (강쌍대성은 안장점이다).** *강쌍대성이 성립하고 주 최적점 $\mathbf{x}^\star$ 와 쌍대 최적점 $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 에서 두 최적값이 모두 달성된다고 하자. 그러면 $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 는 라그랑주 함수의* **안장점**(saddle point) *조건을 만족한다. 즉 모든 $\mathbf{x} \in \mathcal{D}$, 모든 $\boldsymbol{\lambda} \succeq 0$, 모든 $\boldsymbol{\nu}$ 에 대해 다음이 성립한다:*

<!--en:37ec584e-->
*역으로, $\mathbf{x} \in \mathcal{D}$ 와 $(\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu})$ 위에서 $\mathcal{L}$ 의 임의의 안장점은 안장값 $p^\star = d^\star$ 로 쌍대성 간격을 닫는다.*

<!--en:b00567e3-->
**증명.** $q$ 의 정의와 약쌍대성에 의해

<!--en:c316cfea-->
이며 마지막 부등호는 $\lambda_i^\star \ge 0$ 과 $g_i(\mathbf{x}^\star) \le 0$ 이 모든 페널티 항을 양수가 아니게 만들기 때문에 성립한다. 강쌍대성($d^\star = p^\star$)은 이 사슬의 모든 부등호를 등호로 강제한다. 왼쪽 등호는 $\mathbf{x}^\star$ 가 $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 를 최소화함을 뜻하여 :eqref:`eq_mdl-opt-saddle-point` 의 오른쪽 부등식을 준다. 오른쪽 등호는 곧 상보적 여유성인 $\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$ 을 강제한다. 따라서 임의의 $\boldsymbol{\lambda} \succeq 0$ 과 $\boldsymbol{\nu}$ 에 대해 $\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu})
= f(\mathbf{x}^\star) + \sum_i \lambda_i g_i(\mathbf{x}^\star)
\le f(\mathbf{x}^\star)
= \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 가 되어 :eqref:`eq_mdl-opt-saddle-point` 의 왼쪽 부등식을 준다.

<!--en:22beb46f-->
역으로 $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 가 안장점이면

<!--en:8b6455d8-->
이 되어 $p^\star \le d^\star$ 를 보인다. 약쌍대성이 반대 방향 부등식을 공급하므로 $p^\star = d^\star$ 이다. $\blacksquare$

<!--en:6b69060b-->
클리핑 예제에서 안장점은 $(\mathbf{x}^\star, \lambda^\star) = ((0.6, 0.8), 4)$ 입니다. $\mathbf{x}$ 를 $\mathbf{x}^\star$ 에서 벗어나게 교란하면 $\mathcal{L}(\cdot, 4)$ 가 커지는 반면, $g(\mathbf{x}^\star) = 0$ 이므로 $\lambda$ 를 변화시켜도 $\mathcal{L}(\mathbf{x}^\star, \lambda) = 8$ 은 평탄하게 유지됩니다.

<!--en:ec0ee7dc-->
강쌍대성은 세 가지 실용적 이점을 안겨 줍니다:

<!--en:a38b5087-->
- *쌍대 문제가 주 문제보다 더 단순하거나 작을 수 있습니다.* 서포트 벡터 머신 쌍대는 데이터 점마다 변수 하나씩만 가지며 단순한 부호 제약과 기껏해야 등식 하나만을 포함합니다. :exref:`ex_mdl-lagrangian-duality-ridge-dual` 의 리지 회귀 쌍대는 특성 차원이 아니라 데이터 표본 수와 같은 크기의 선형 연립방정식으로 축약됩니다.

<!--en:ea7c6fd1-->
- *모든 쌍대 점이 정지 기준을 제공합니다.* 임의의 주 실행 가능 $\mathbf{x}$ 와 임의의 쌍대 실행 가능 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 에 대해 간격 $f(\mathbf{x}) - q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 는 $f(\mathbf{x})$ 가 $p^\star$ 로부터 얼마나 떨어져 있을 수 있는지를 위로부터 묶어 줍니다.

<!--en:a84c9e43-->
- *쌍대 해가 주 해 복원을 돕습니다.* :eqref:`eq_mdl-opt-saddle-point` 에 의해 $\mathbf{x}^\star$ 는 $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 의 최소화점들 *가운데* 속합니다. 그 최소화점이 유일할 때(예컨대 $f$ 가 엄격 볼록일 때)는 $\mathbf{x}(4) = \mathbf{x}_0 / 5 = \mathbf{x}^\star$ 였던 클리핑 문제처럼 즉시 $\mathbf{x}^\star$ 를 내놓습니다. 최소화점이 유일하지 않을 때는 실행 가능성과 상보적 여유성이 최소화점 집합 안에서 $\mathbf{x}^\star$ 를 골라냅니다. 선형 계획 문제에서는 $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star)$ 가 $\mathbf{x}$ 에 대해 평탄하고, 아래의 페널티 없는 오프셋을 둔 SVM에서는 라그랑주 함수를 최소화해도 오프셋이 미정으로 남는데 상보적 여유성이 이를 확정해 줍니다.

<!--en:a4c21721-->
안장점 명제는 :numref:`subsec_mdl-kkt-conditions` 에서 볼록 문제의 충분조건으로 확립했던 KKT 조건의 필요성까지 단번에 해결해 줍니다. $\mathcal{D} = \mathbb{R}^n$ 위에서 미분 가능한 $f$, $g_i$, $h_j$ 를 갖는 볼록 문제가 Slater 조건을 만족하고 $\mathbf{x}^\star$ 에서 최적값을 달성한다고 합시다. 그러면 달성된 쌍대 최적점 $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 와 함께 강쌍대성이 성립합니다. $\mathbf{x}^\star$ 가 $\mathbb{R}^n$ 전체에서 $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 를 최소화하므로 그 지점에서 그레이디언트 $\nabla_{\mathbf{x}} \mathcal{L}$ 이 0이 되며, 방금 보았듯 상보적 여유성 또한 성립합니다. 주 실행 가능성 및 쌍대 실행 가능성과 결합하면 이들이 정확히 네 가지 KKT 조건입니다. 즉 Slater 조건 아래에서 KKT 조건은 필요충분조건입니다.

<!--en:d4685887-->
마지막으로 명시적인 제약이 전혀 없는 딥러닝 문제들에서도 최소–최대 구조가 등장합니다. 생성적 적대 신경망(:numref:`sec_basic_gan`)과 적대적 훈련은 직접 $\min_{\boldsymbol{\theta}} \max_{\boldsymbol{\phi}}$ 게임으로 정식화됩니다 :cite:`Goodfellow.Pouget-Abadie.Mirza.ea.2014,Madry.Makelov.Schmidt.ea.2018`. 안장점이 없으면 $\min\max$ 값과 $\max\min$ 값 사이에 간격이 벌어질 수 있습니다. 설령 안장점이 존재하더라도 최소화 변수에서 경사 하강 스텝을, 최대화 변수에서 경사 상승 스텝을 동시에 밟으면 수렴에 실패할 수 있습니다. 원점이 안장점인 단순한 쌍선형 목적 함수 $xy$ 에서도 동시 하강–상승법은 모든 양수 스텝 크기에서 바깥으로 나선을 그리며 발산합니다(:exref:`ex_mdl-lagrangian-duality-descent-ascent`).

<!--en:d3317854-->
## 가격으로서의 승수

<!--en:235d3159-->
제약 조건 하나의 가치는 얼마일까요? 클리핑 문제에서 단위 원판을 살짝 넓히면 $\mathbf{x}_0$ 에 얼마나 더 가까워질 수 있을까요? 최적 라그랑주 승수가 그 질문에 직접 답해 줍니다. 한술 더 떠 똑같은 민감도 논증은 볼록 손실에서 가중치 감쇠와 가중치 노름 제약이 정확히 동일한 해의 족을 그려 냄을 밝혀 줍니다.

<!--en:1ef82dda-->
### 그림자 가격

<!--en:97163e32-->
각 제약 조건의 가치를 재기 위해 우변을 교란하고 최적 목적 함숫값이 어떻게 변하는지 추적해 봅시다. 교란 벡터 $\mathbf{u} \in \mathbb{R}^m$ 과 $\mathbf{v} \in \mathbb{R}^p$ 에 대해 교란된 최적값을 다음과 같이 정의합니다:

<!--en:bf4ceac2-->
$(\mathbf{0}, \mathbf{0})$ 에서는 원래 최적값 $p^\star(\mathbf{0}, \mathbf{0})$ 을 복원하며 $u_i > 0$ 을 택하면 $i$ 번째 부등식 제약이 완화됩니다. 앞서 이미 이 함수를 기하학적으로 보았습니다. 단일 부등식 제약에서 $p^\star(u)$ 는 :numref:`fig_mdl-opt-primal-dual-gap` 의 집합 $\mathcal{A}$ 가 가로 좌표 $u$ 에서 도달하는 가장 낮은 높이 $t$ 입니다. $\mathcal{A}$ 의 하단 경계가 곧 $p^\star(u)$ 의 그래프이고 기울기 $-\lambda^\star$ 인 지지 직선은 모든 곳에서 그 아래에 놓입니다. 다음 명제는 그 기하학적 부등식을 임의 개수의 제약 조건으로 확장합니다.

<!--en:c38c6829-->
**명제 (승수는 그림자 가격이다).** *쌍대 최적점 $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 와 함께 강쌍대성이 성립한다고 하자. 그러면 모든 $\mathbf{u}$ 와 $\mathbf{v}$ 에 대해*

<!--en:84e66b9f-->
*이며, $p^\star$ 가 $(\mathbf{0}, \mathbf{0})$ 에서 미분 가능하면 그 지점에서 $\nabla_{\mathbf{u}} p^\star = -\boldsymbol{\lambda}^\star$ 및 $\nabla_{\mathbf{v}} p^\star = -\boldsymbol{\nu}^\star$ 이다.*

<!--en:278a6978-->
**증명.** $\mathbf{x}$ 를 교란된 문제에서 실행 가능한 임의의 점이라 하자. 즉 $g_i(\mathbf{x}) \le u_i$ 및 $h_j(\mathbf{x}) = v_j$ 이다. 강쌍대성, 하한으로서의 $q$ 의 정의, $\lambda_i^\star \ge 0$, 교란된 제약 조건들을 차례로 쓰면 다음을 얻는다:

<!--en:c4a5b3e5-->
교란 실행 가능한 모든 $\mathbf{x}$ 위로 하한을 취하면 :eqref:`eq_mdl-opt-shadow-price` 의 부등식을 얻는다. $p^\star$ 가 원점에서 미분 가능하면 음이 아닌 함수 $p^\star(\mathbf{u}, \mathbf{v}) - p^\star(\mathbf{0}, \mathbf{0}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}$ 는 $(\mathbf{0}, \mathbf{0})$ 에서 전역 최솟값 $0$ 을 달성하므로 그 지점에서 그레이디언트가 반드시 0이어야 한다. $\blacksquare$

<!--en:1ef9ea18-->
최적 승수 $\lambda_i^\star$ 를 제약 조건 $i$ 의 **그림자 가격**(shadow price)이라 부릅니다. 제약 조건을 완화할 때 최적값이 개선되는 변화율을 측정하기 때문입니다. :eqref:`eq_mdl-opt-shadow-price` 의 부등식이 *임의* 크기의 교란에 대해 성립하는 전역 부등식임에 주목하십시오. 제약 조건 $i$ 를 $u_i > 0$ 만큼 완화하면 최적값이 기껏해야 $\lambda_i^\star u_i$ 만큼 낮아질 수 있는 반면 같은 양만큼 조이면 최적값이 최소한 $\lambda_i^\star u_i$ 이상 올라가며, $p^\star$ 가 미분 가능할 때 1차 근사 변화량은 $-\lambda_i^\star u_i$ 입니다. 여유가 있는 비활성 제약은 상보적 여유성에 의해 $\lambda_i^\star = 0$ 을 가지며 이는 직관과도 맞아떨어집니다. 해를 구속하고 있지 않은 제약을 느슨하게 풀어 주어도 최적값은 좋아질 수 없습니다.

<!--en:92c79868-->
클리핑 문제에서 이를 확인해 봅시다. $g(\mathbf{x}) \le 0$ 을 $g(\mathbf{x}) \le u$ 로 완화하면 원판이 반지름 $r = \sqrt{1 + 2u}$ 로 넓어져 앞서 계산했던 $\mathcal{A}$ 의 하단 경계인 $p^\star(u) = \tfrac12\bigl(5 - \sqrt{1 + 2u}\bigr)^2$ 을 주며 $u = 0$ 에서의 도함수는 실제로 $-4 = -\lambda^\star$ 입니다. 제약을 $u = \tfrac12$(반지름 $\sqrt2$ 인 원판)만큼 완화하면 새 최적값은 $p^\star(\tfrac12) = \tfrac12(5 - \sqrt2)^2 \approx 6.43$ 이 되어 :eqref:`eq_mdl-opt-shadow-price` 에서 보장하는 전역 하한 $8 - 4 \cdot \tfrac12 = 6$ 위에 안전하게 자리 잡습니다.

<!--en:b2f67a97-->
한 가지 미묘한 점을 염두에 둘 가치가 있습니다. 승수는 제약 조건의 스케일을 어떻게 잡느냐에 좌우됩니다. 여기서 $\lambda^\star = 4$ 는 반지름 $r$ 자체가 아니라 제곱 반지름의 *절반*인 $u$ 에 가격을 매깁니다. 반지름 단위당 변화율은 연쇄 법칙에 의해 $\mathrm{d}p^\star / \mathrm{d}r = -(5 - r)$ 이며 이는 $u$ 에 대한 도함수에 $r$ 을 곱한 값이어서 오직 $r = 1$ 이기 때문에 $-\lambda^\star$ 와 일치할 뿐입니다. 제약 조건을 재스케일링하면 승수도 그에 맞춰 재스케일링됩니다. 인수 $\tfrac12$ 없이 $\|\mathbf{x}\|^2 - 1 \le 0$ 으로 적었다면 승수는 절반인 $2$ 가 되었을 것입니다.

<!--en:3a522141-->
:numref:`subsec_mdl-closest-point` 의 최근접점 문제는 등식 경우를 잘 보여 줍니다. 거기서 초평면 $\mathbf{a}^\top\mathbf{x} = b$ 위 $\tfrac12\|\mathbf{x}\|^2$ 의 최솟값은 $p^\star(b) = b^2 / (2\|\mathbf{a}\|^2)$ 이며 $\partial p^\star / \partial b = -\nu^\star$ 는 단순히 초평면을 $b + v$ 로 이동시키는 교란 $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = v$ 에 :eqref:`eq_mdl-opt-shadow-price` 의 부등식을 적용한 결과입니다. 그것이 바로 앞선 절에서 수치적으로 관찰했던 $0.02 = 0.2 \cdot 0.1$ 증가의 이유를 설명해 줍니다.

<!--en:cb335928-->
### 가중치 감쇠와 노름 제약

<!--en:7c9c65b7-->
딥러닝에서는 훈련 손실 $\ell(\mathbf{w})$ 에 가중치 감쇠(:numref:`sec_weight_decay`)를 더하거나 가중치에 단단한 노름 제약을 부과하여 모델 복잡도를 제어하곤 합니다. 이 책의 관례를 따르면 두 문제는 다음과 같습니다:

<!--en:4688b0a2-->
페널티 문제의 정류점에서는 $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ 입니다. 제약 문제에서는 $g(\mathbf{w}) = \tfrac12\|\mathbf{w}\|^2 - \tfrac12 r^2$ 에 승수 $\lambda \ge 0$ 을 도입하면 KKT 정류성 조건 $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ 이 만들어집니다. 가중치 감쇠 계수가 라그랑주 승수 역할을 맡은 정확히 동일한 방정식입니다.

<!--en:450b5476-->
손실 $\ell$ 이 *볼록*일 때는 이 동치성이 양방향 모두 성립합니다. 페널티에서 제약으로 가는 방향에서는 $\mathbf{w}_\lambda$ 가 페널티 목적 함수를 최소화한다고 두고 노름 예산을 $r = \|\mathbf{w}_\lambda\|$ 로 고릅시다. 그러면 $\mathbf{w}_\lambda$ 는 실행 가능하고 제약은 활성 상태(상보적 여유성 충족)이며 KKT 정류성이 자동으로 성립합니다. 볼록 문제에서는 KKT 조건이 충분조건이므로(:numref:`subsec_mdl-kkt-conditions`) $\mathbf{w}_\lambda$ 가 제약 문제를 풉니다.

<!--en:bce1c70c-->
제약에서 페널티로 가는 방향에서는 임의의 예산 $r > 0$ 을 택합시다. 원점 $\mathbf{w} = \mathbf{0}$ 이 엄격 실행 가능하므로 Slater 조건이 성립합니다. 제약 최솟값이 $\mathbf{w}^\star$ 에서 달성되면 KKT 필요성이 승수 $\lambda^\star(r) \ge 0$ 을 내놓으며 $\mathbf{w}^\star$ 는 볼록 페널티 목적 함수 $\ell(\mathbf{w}) + \tfrac{\lambda^\star}{2}\|\mathbf{w}\|^2$ 을 최소화합니다. $\lambda^\star > 0$ 일 때마다 이차 항이 이 목적 함수를 엄격 볼록하게 만드므로 $\mathbf{w}^\star$ 가 유일한 최소화점이고, 예산에 여유가 있을 때는 $\lambda^\star = 0$ 이 되어 페널티 문제가 비정칙화 최소화로 환원됩니다. 그림자 가격 명제에 의해 $\lambda^\star(r) = -\partial p^\star / \partial(\tfrac12 r^2)$ 입니다. 즉 가중치 감쇠 계수는 제곱 노름 절반의 단위 증가당 훈련 손실의 한계 감소량입니다.

<!--en:325d14fc-->
사실 어느 방향도 유독 $\ell_2$ 노름에만 의존하지 않습니다. $\tfrac12\|\mathbf{w}\|^2$ 을 라쏘(:numref:`subsec_mdl-proximal-operators`)에 쓰이는 $\ell_1$ 노름 $\|\mathbf{w}\|_1$ 같은 임의의 볼록 페널티 $\Omega(\mathbf{w})$ 로 바꾸어 보십시오. $\ell + \lambda\Omega$ 의 임의의 최소화점 $\mathbf{w}_\lambda$ 는 예산 $\Omega(\mathbf{w}) \le \Omega(\mathbf{w}_\lambda)$ 안의 모든 $\mathbf{w}$ 가 $\ell(\mathbf{w}) \ge \ell(\mathbf{w}_\lambda) + \lambda\,(\Omega(\mathbf{w}_\lambda) - \Omega(\mathbf{w})) \ge \ell(\mathbf{w}_\lambda)$ 를 만족하므로 해당 예산의 제약 문제를 풉니다. 역으로 볼록 $\ell$ 과 $\inf \Omega$ 보다 엄격히 큰 임의의 예산에서는 Slater 조건이 성립하며 안장점 명제가 임의의 제약 최소화점이 $\ell + \lambda^\star\Omega$ 또한 최소화함을 보장합니다.

<!--en:b0e393c0-->
다만 완전한 동치성을 위해서는 $\ell$ 의 볼록성이 필수적입니다. 비볼록 손실에서는 페널티 정류점이 대응하는 제약 문제의 KKT 점이기는 하지만 전역 해집합이 서로 다를 수 있으며 특정 노름 예산들은 *어떠한* 페널티 가중치 $\lambda$ 로도 달성 불가능할 수 있습니다(:exref:`ex_mdl-lagrangian-duality-penalty-nonconvex`).

<!--en:96d1aa2c-->
똑같은 이차 항의 세 번째 해석도 짚어 둘 만합니다. 잡음 분산이 $\sigma^2$ 인 제곱 손실과 가중치 위의 등방성 가우스 사전분포 $\mathcal{N}(\mathbf{0}, \tau^2\mathbf{I})$ 에서 $\lambda = \sigma^2/\tau^2$ 인 페널티 $\tfrac\lambda2\|\mathbf{w}\|^2$ 은 상수 덧셈과 전체 스케일을 제외하면 음의 로그 사전밀도입니다(:numref:`sec_mdl-maximum_likelihood`). 따라서 단일 숫자 $\lambda$ 하나를 가중치 감쇠 계수, 노름 예산의 라그랑주 승수, 잡음 분산 대 사전 분산의 비율이라는 세 가지 방식으로 읽을 수 있습니다.

<!--en:16d30b1e-->
이 동치성을 수치적으로 검증해 봅시다. 무작위 데이터 위의 볼록 최소제곱 손실 $\ell(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2$ 에 대해 $(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ 를 통해 닫힌 형태로 페널티 문제를 풀고 $r = \|\mathbf{w}_\lambda\|$ 로 놓은 다음, 클리핑으로 $r$-공 위로 사영하면서 스텝 크기 $1/\lambda_{\max}(\mathbf{A}^\top\mathbf{A})$ 인 사영 경사 하강법으로 제약 문제를 풉니다. 과연 제약 솔버가 동일한 가중치를 복원하며, 정류성으로부터 계산한 승수—$\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ 과 $\mathbf{w}$ 의 내적을 취해 얻은 $\lambda = -\mathbf{w}^\top\nabla\ell(\mathbf{w}) / r^2$—가 $\lambda$ 와 일치할까요?

<!--en:ba5f24c4-->
모든 행에서 제약 해가 기계 정밀도 수준으로 페널티 해와 일치하며 정류성에서 복원한 승수도 출력된 소수점 여섯 자리 모두 $\lambda$ 와 일치합니다(정확한 예산 $r$ 은 무작위 표본 추출에 따라 달라집니다). 페널티와 제약은 단순히 동일한 해 경로의 두 가지 매개변수화일 뿐이며 라그랑주 승수가 두 표현 사이를 번역해 줍니다.

<!--en:1a6399a9-->
## 볼록 켤레

<!--en:483b3ac5-->
보통 쌍대 함수 $q$ 를 평가하려면 승수를 고를 때마다 새로운 비제약 최소화를 풀어야 합니다. 그러나 제약 조건이 선형일 때는 공통된 계산을 밖으로 묶어 내어 그 최소화를 단 한 번에 끝낼 수 있습니다. 제약 조건 $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$ 에서 라그랑주 함수는 $f(\mathbf{x}) + \boldsymbol{\lambda}^\top(\mathbf{A}\mathbf{x} - \mathbf{b})$ 이므로

<!--en:a119b51f-->
하한이 $\mathbf{A}$ 나 $\mathbf{b}$ 각각이 아니라 $f$ 와 단일 벡터 $\mathbf{A}^\top\boldsymbol{\lambda}$ 에만 의존함에 주목하십시오. 자주 쓰이는 각 목적 함수 $f$ 마다 $\inf_{\mathbf{x}} [f(\mathbf{x}) - \mathbf{y}^\top\mathbf{x}]$ 의 값을 $\mathbf{y}$ 의 함수로 단 한 번 계산해 두면, 목적 함수가 $f$ 인 *임의의* 선형 제약 문제의 쌍대를 순람표(lookup table)에서 곧장 읽어 낼 수 있습니다. 그 순람표가 바로 볼록 켤레입니다.

<!--en:9e0ca218-->
### 지지 직선

<!--en:7ffc00d6-->
1차원에서 $f(x) = \tfrac12 x^2$ 으로 시작해 기울기 $y = 2$ 를 골라 봅시다. 기울기 $2$ 인 직선 $t = 2x + c$ 중 모든 곳에서 포물선 위 또는 아래에 머무는 직선은 무엇일까요? 모든 $x$ 에 대해 $2x + c \le \tfrac12 x^2$, 곧 $c \le \min_x (\tfrac12 x^2 - 2x) = -2$ 가 필요하며 이는 $x = 2$ 에서 달성됩니다. 그러한 가장 높은 직선 $t = 2x - 2$ 는 $f'(2) = 2$ 인 점 $(2, 2)$ 에서 포물선에 접합니다. 기울기 $2$ 인 직선을 그래프에 닿을 때까지 내리면 세로 절편이 $-2$ 에 자리 잡고, 숫자 $\max_x (2x - \tfrac12 x^2) = 2$ 는 :numref:`fig_mdl-opt-conjugate-intercept` 의 (a)에 보이듯 그 절편에 음수 부호를 붙인 값입니다.

<!--en:f906f08d-->
![지지 직선으로서의 볼록 켤레. (a) $f(x)=\tfrac12x^2$ 과 기울기 $2$ 에서 기울기 $2$ 인 파선 직선을 그래프에 닿을 때까지 내리면 절편 $-2$ 와 함께 $x=2$ 에 닿아 $f^*(2)=2$ 를 준다. (b) $f(x)=|x|$ 에서 기울기 $\tfrac12$ 인 직선은 절편 $0$ 으로 원점에서 그래프를 지지하는 반면 기울기 $2$ 인 직선은 어떤 절편에서도 $|x|$ 보다 빠르게 치솟아 $f^*(\tfrac12)=0$ 및 $f^*(2)=+\infty$ 를 준다. 따라서 켤레는 정확히 그래프 아래 지지 직선을 허용하는 기울기들에서 유한하다.](../img/mdl-opt-conjugate-intercept.svg)

<!--en:4d2a6fe7-->
함수 $f : \mathbb{R}^n \to \mathbb{R} \cup \{+\infty\}$ 의 **볼록 켤레**(convex conjugate, Fenchel–Legendre 변환이라고도 합니다)는 모든 기울기 벡터 $\mathbf{y}$ 에 대해 부호를 뒤집은 이 절편을 기록합니다(켤레에는 별표 $*$ 를, 최적점에는 오각별 $\star$ 를 씁니다):

<!--en:ff5caa31-->
기하학적으로 $f^*(\mathbf{y})$ 는 $f$ 의 그래프 아래에 놓이는 기울기 $\mathbf{y}$ 인 가장 높은 아핀 함수의 세로 절편에 음수 부호를 붙인 값입니다. 켤레는 점별 함숫값으로 $f$ 를 기술하는 대신 지지 직선들의 족으로 $f$ 를 기술합니다. $f(x) = \tfrac12 x^2$ 과 임의의 기울기 $y$ 에서는 상한이 $x = y$ 에서 달성되어 $f^*(y) = \tfrac12 y^2$ 을 줍니다. 즉 이차함수는 자기 자신의 켤레입니다.

<!--en:a533e28a-->
$f$ 가 $+\infty$ 값을 취하도록 허용하는 것은 제한된 정의역을 부호화하는 편리한 방법입니다. $f(\mathbf{x}) = +\infty$ 인 점들은 결코 상한에 기여하지 않으며, 이러한 확장 실숫값 함수의 볼록성은 단순히 에피그래프의 볼록성을 뜻합니다.

<!--en:2b703676-->
상한 자체도 $+\infty$ 가 될 수 있습니다. $f(x) = |x|$ 와 기울기 $y = 2$ 를 택해 봅시다. $x > 0$ 에서 $2x - |x| = x$ 는 한없이 커집니다. 절편을 아무리 낮추어도 기울기 $2$ 인 직선은 V자 모양 그래프 아래에 머물 수 없습니다. 반면 $|y| \le 1$ 일 때마다 $x = 0$ 에서의 등호와 함께 $yx - |x| \le 0$ 이므로 원점을 지나는 기울기 $y$ 인 직선이 그래프를 지지합니다. 따라서 $|y| \le 1$ 이면 $f^*(y) = 0$ 이고 그 밖에서는 $f^*(y) = +\infty$ 입니다(:numref:`fig_mdl-opt-conjugate-intercept` 의 (b)). 다시 말해 절댓값 함수의 켤레는 구간 $[-1, 1]$ 의 *지시 함수*—집합 안에서는 $0$ 이고 바깥에서는 $+\infty$ 인 함수—입니다.

<!--en:a5ea470b-->
:eqref:`eq_mdl-opt-conjugate` 에서 두 가지 즉각적인 성질이 곧장 따릅니다. 첫째, $f$ 가 볼록한지 여부와 무관하게 $f^*$ 는 *언제나* 볼록합니다. 고정된 각 $\mathbf{x}$ 에 대해 식 $\mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ 는 $\mathbf{y}$ 의 아핀 함수이며 아핀 함수들의 점별 상한은 에피그래프가 그 위쪽 반공간들의 교집합이므로 볼록합니다($q$ 를 오목하게 만들었던 논증의 정확한 거울상입니다).

<!--en:f61859de-->
둘째, $f^*(\mathbf{y})$ 가 모든 $\mathbf{x}$ 에 걸친 상한이므로 모든 $\mathbf{x}$ 와 $\mathbf{y}$ 에 대해 $f^*(\mathbf{y}) \ge \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ 가 성립합니다. 항을 정리하면 **Fenchel–Young 부등식**을 얻습니다:

<!--en:42eae714-->
등호가 성립할 필요충분조건은 $\mathbf{x}$ 가 :eqref:`eq_mdl-opt-conjugate` 의 상한을 달성하는 것입니다. $f$ 가 볼록이고 미분 가능할 때는 $\mathbf{x} \mapsto \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ 가 오목하여 그레이디언트가 0이 되는 곳에서 최대화되므로 정확히 $\mathbf{y} = \nabla f(\mathbf{x})$ 일 때 등호가 성립합니다. 여기서 볼록성은 중요합니다. 비볼록 이중 우물 $\phi_0(x) = (x^2 - 1)^2$ 은 $\phi_0'(0) = 0$ 이지만 $x = 0$ 이 아래에서 수평선이 그래프를 지지하는 점이 아니라 극대점이므로 $\phi_0^*(0) = -\min \phi_0 = 0$ 이고 $\phi_0(0) + \phi_0^*(0) = 1 > 0$ 입니다. 자기 켤레 쌍 $\tfrac12\|\mathbf{x}\|^2$ 에서 Fenchel–Young 부등식은 친숙한 부등식 $\mathbf{y}^\top\mathbf{x} \le \tfrac12\|\mathbf{x}\|^2 + \tfrac12\|\mathbf{y}\|^2$ 으로 환원됩니다.

<!--en:acbc5454-->
켤레로 넘어가면 정보가 손실될까요? *고유*(proper, 결코 $-\infty$ 가 아니며 항등적으로 $+\infty$ 도 아님)하고 *닫힌*(closed, 에피그래프가 닫힌집합임) 임의의 볼록 함수 $f$ 에서는 지지 직선들이 그래프를 완전히 결정하며 켤레를 한 번 더 취하면 $f$ 가 복원됩니다: $f^{**} = f$ :cite:`Rockafellar.1970`. $f$ 가 비볼록일 때(그리고 적어도 하나의 아핀 함수로 아래로부터 유계일 때) $f^{**}$ 는 $f$ 아래에 놓이는 가장 촘촘한 닫힌 볼록 함수, 곧 볼록 포락선(convex envelope)이 됩니다(:exref:`ex_mdl-convexity-conjugate-pairs` 의 (d)번).

<!--en:95b3ffb0-->
다음은 이 절과 연습 문제에서 사용하는 네 가지 켤레 쌍입니다:

<!--en:b2bb5740-->
- 자기 켤레 쌍인 $\tfrac12\|\mathbf{x}\|^2$ 과 $\tfrac12\|\mathbf{y}\|^2$;

<!--en:81105514-->
- $\mathbf{A} \succ 0$ 일 때 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 와 $\tfrac12\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$ ($\mathbf{x} = \mathbf{A}^{-1}\mathbf{y}$ 에서 달성);

<!--en:157c6b6b-->
- $e^x$ 와, $y > 0$ 에서는 $y \log y - y$ 이고 $y = 0$ 에서는 $0$ 이며 $y < 0$ 에서는 $+\infty$ 를 취하는 함수 ($x = \log y$ 에서 달성되므로 예컨대 $f^*(1) = -1$ 및 $f^*(e) = 0$);

<!--en:9df6acd0-->
- 위 절댓값의 벡터 버전인 $\lambda\|\mathbf{x}\|_1$ 과 상자 $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le \lambda\}$ 의 지시 함수.

<!--en:59df5aa5-->
### 선형 제약 문제의 쌍대

<!--en:5a8221ce-->
이제 켤레에 동기를 부여했던 선형 제약 문제로 돌아갑시다. $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$ 조건 아래 $f(\mathbf{x})$ 를 최소화합니다. 하한 밖으로 음수 부호를 빼내면 곧바로 $f^*$ 를 정의하는 상한으로 바뀝니다:

<!--en:4184aaa8-->
등식 제약 $\mathbf{A}\mathbf{x} = \mathbf{b}$ 에서도 정확히 똑같은 세 줄이 부호 제약 없는 $\boldsymbol{\nu}$ 에 대해 $q(\boldsymbol{\nu}) = -f^*(-\mathbf{A}^\top\boldsymbol{\nu}) - \mathbf{b}^\top\boldsymbol{\nu}$ 를 내놓습니다. 이것이 $q$ 가 오목한 두 번째 설명을 준다는 점에 주목하십시오. $f^*$ 는 볼록이고 인자는 $\boldsymbol{\lambda}$ 에 대해 선형이며 음수 부호가 볼록성을 오목성으로 뒤집습니다.

<!--en:b2742340-->
가능한 가장 작은 예제에 :eqref:`eq_mdl-opt-dual-conjugate` 의 공식을 적용해 봅시다. $\mathbf{a} = (1, 2)$, $b = -1$ 에 대해 $\mathbf{a}^\top\mathbf{x} \le b$ 조건 아래 $\min_{\mathbf{x}} \tfrac12\|\mathbf{x}\|^2$, 곧 반평면 안에서 원점에 가장 가까운 점을 찾는 문제입니다. 원점이 제약을 위반하므로($\mathbf{a}^\top\mathbf{0} = 0 > -1$) 최적점에서 제약 조건이 반드시 활성화되어야 합니다. $f^*(\mathbf{y}) = \tfrac12\|\mathbf{y}\|^2$ 과 $\|\mathbf{a}\|^2 = 5$ 를 :eqref:`eq_mdl-opt-dual-conjugate` 에 대입하면 단 한 단계 만에 쌍대 함수를 얻습니다:

<!--en:53adc8f5-->
$q'(\lambda) = 1 - 5\lambda = 0$ 으로 놓으면 $\lambda^\star = \tfrac15$ 와 $d^\star = \tfrac15 - \tfrac1{10} = \tfrac1{10}$ 을 얻습니다. $\lambda^\star$ 에서 라그랑주 함수의 최소화점은 켤레 상한을 달성하는 점인 $\mathbf{x} = -\lambda^\star\mathbf{a} = (-0.2, -0.4)$ 입니다. 직접 검산해 보면 $\mathbf{a}^\top\mathbf{x} = -1 = b$ 이고 $f(\mathbf{x}) = \tfrac12(0.04 + 0.16) = \tfrac1{10} = d^\star$ 이므로 약쌍대성이 $\mathbf{x}$ 의 최적성을 보증합니다. 이는 다른 초평면에 대해 구한 :numref:`subsec_mdl-closest-point` 의 사영 공식 $(b / \|\mathbf{a}\|^2)\,\mathbf{a}$ 와 일치하며, 주 문제에는 변수가 두 개였던 데 반해 쌍대 문제는 변수가 하나뿐이어서 단 한 줄에 풀렸습니다.

<!--en:28adf05c-->
### 로그-합-지수와 엔트로피

<!--en:f28e32a3-->
딥러닝 전반에서 소프트맥스는 원시 점수에 지수함수를 취하고 정규화하여 확률로 변환합니다. 왜 다른 양수 함수가 아니라 하필 지수함수일까요? 로그-합-지수 함수 $\mathrm{lse}(\mathbf{x}) = \log \sum_i e^{x_i}$ 의 켤레가 명쾌한 답을 줍니다. $\Delta = \{\mathbf{p} : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\}$ 을 확률 심플렉스라 하고 $H(\mathbf{p}) = -\sum_i p_i \log p_i$ 를 섀넌 엔트로피라 합시다.

<!--en:9985e750-->
$\mathrm{lse}^*(\mathbf{p}) = \sup_{\mathbf{x}} \bigl(\mathbf{p}^\top\mathbf{x} - \mathrm{lse}(\mathbf{x})\bigr)$ 를 계산하기 위해 먼저 상한이 언제 유한할 수 있는지 확인합시다. 어느 좌표 $p_i$ 라도 음수이면 $x_i \to -\infty$ 로 보낼 때 $\mathrm{lse}(\mathbf{x})$ 는 유계로 머무는 반면 $\mathbf{p}^\top\mathbf{x}$ 가 $+\infty$ 로 치솟으므로 상한은 $+\infty$ 입니다. $\mathbf{1}^\top\mathbf{p} \neq 1$ 이면 모든 좌표를 상수만큼 이동한 $\mathbf{x} = c\mathbf{1}$ 을 넣을 때 ($\mathrm{lse}(c\mathbf{1}) = c + \log n$ 이므로) $c(\mathbf{1}^\top\mathbf{p} - 1) - \log n$ 이 되어 $c \to \pm\infty$ 에 따라 역시 발산합니다. 따라서 $\mathrm{lse}^*(\mathbf{p})$ 는 확률 심플렉스 $\Delta$ 위에서만 유한합니다.

<!--en:4eea0f23-->
$\Delta$ 의 내부에 놓인 $\mathbf{p}$(모든 $p_i > 0$)에서는 $\mathbf{x}$ 에 대한 그레이디언트를 0으로 놓으면 $\mathrm{softmax}(\mathbf{x}) = \mathbf{p}$ 가 나오며 이는 (덧셈 상수를 제외하면) $\mathbf{x} = \log\mathbf{p}$ 로 풀려 값 $\sum_i p_i \log p_i$ 를 줍니다. 일부 $p_i = 0$ 인 채 $\mathbf{p}$ 가 $\Delta$ 의 경계 위에 놓일 때는 소프트맥스 출력이 항상 엄격한 양수여서 유한한 최대화점이 존재하지 않지만, 해당 좌표들을 $x_i \to -\infty$ 로 보내면 동일한 값에 수렴하므로 표준 관례 $0 \log 0 = 0$ 아래에서 공식이 $\Delta$ 전체로 연속 확장됩니다. $\mathrm{lse}$ 는 볼록이고 모든 곳에서 유한하므로 $\mathrm{lse}^{**} = \mathrm{lse}$ 가 성립하여 다음 켤레 쌍을 얻습니다:

<!--en:5a8c8d02-->
:eqref:`eq_mdl-opt-lse-entropy` 의 둘째 줄을 말로 읽어 보십시오. 로그-합-지수는 $n$ 개 결과 위의 모든 분포에 걸쳐 기대 점수 $\mathbf{p}^\top\mathbf{x}$ 에 엔트로피 보너스 $H(\mathbf{p})$ 를 더한 값의 최댓값입니다. 어느 분포가 이 최댓값을 달성할까요? Fenchel–Young의 등호 조건에 의해 그것은 $i$ 번째 원소가 $\partial\,\mathrm{lse}/\partial x_i = e^{x_i} / \sum_j e^{x_j}$ 인 $\mathbf{p} = \nabla\mathrm{lse}(\mathbf{x})$—정확히 소프트맥스(:numref:`sec_mdl-convexity` 에서 헤세 행렬을 계산했던 그 함수)—입니다. 달리 말하면 동일한 기대 점수 $\mathbf{p}^\top\mathbf{x}$ 를 달성하는 모든 분포 가운데 소프트맥스가 가장 큰 엔트로피를 갖는 분포이며 이는 :numref:`subsec_mdl-max-entropy-derivation` 의 최대 엔트로피 유도와 일치합니다(그리고 :exref:`ex_mdl-lagrangian-duality-max-entropy` 에서는 그 제약 조건 쪽에서 소프트맥스를 유도합니다). 엔트로피 항이 없다면 $\Delta$ 위에서 $\mathbf{p}^\top\mathbf{x}$ 를 최대화하는 일은 모든 확률 질량을 $\arg\max_i x_i$ 에 몰아넣지만, 엔트로피를 더하면 그 단단한 선택이 매끄러운 확률 분포로 부드러워집니다. $f$-발산의 볼록 생성 함수에 적용한 정확히 동일한 켤레 구성이 $f$-GAN 훈련에 쓰이는 변분 하한들을 만들어 냅니다(:numref:`sec_mdl-f-gan-dual`).

<!--en:20a08b01-->
## 풀이 예제

<!--en:320f6403-->
이제 실전에서 쌍대성이 무엇을 드러내 주는지 부각하는 세 가지 예제를 풀어 봅시다. 서포트 벡터 머신에서는 상보적 여유성이 해를 소수의 데이터 점들에 집중시키는 한편 쌍대가 오로지 내적을 통해서만 데이터를 노출합니다. 물 채우기에서는 라그랑주 승수가 단위 전력당 통신 전송률이라는 구체적인 공학적 단위를 지닙니다. 마지막으로 1차원 비볼록 문제가 볼록성이 막아 주는 엄격한 쌍대성 간격을 시연합니다.

<!--en:f15cda19-->
### 서포트 벡터 머신 쌍대

<!--en:c216616e-->
레이블이 $y_i \in \{\pm 1\}$ 인 선형 분리 가능 훈련 데이터 $(\mathbf{x}_i, y_i)$ 가 주어졌을 때 서포트 벡터 머신 :cite:`Boser.Guyon.Vapnik.1992` 은 가능한 가장 넓은 마진을 갖는 분리 초평면 $\mathbf{w}^\top\mathbf{x} + b = 0$ 을 찾습니다. 그 주 문제는 다음과 같습니다:

<!--en:d5ee7aa7-->
점 $\mathbf{x}$ 에서 초평면까지의 거리가 $|\mathbf{w}^\top\mathbf{x} + b| / \|\mathbf{w}\|$ 이므로(:numref:`sec_mdl-geometry-linear-algebraic-ops`), 두 마진 초평면 $\mathbf{w}^\top\mathbf{x} + b = \pm 1$ 은 결정 경계 양쪽으로 거리 $1/\|\mathbf{w}\|$, 즉 서로 $2/\|\mathbf{w}\|$ 만큼 떨어져 자리 잡습니다. 따라서 $\tfrac12\|\mathbf{w}\|^2$ 을 최소화하면 마진이 최대화됩니다. 이는 훈련 점마다 아핀 부등식 하나씩을 갖는 볼록 이차 계획 문제입니다. 제약 조건들이 아핀이므로 Slater 조건은 실행 가능한 점 하나만 있으면 충분하며, 임의의 분리 초평면 $(\mathbf{w}, b)$ 를 모든 점의 마진이 최소 $1$ 이상이 될 때까지 재스케일링하면 즉시 얻어집니다. 따라서 강쌍대성이 보장됩니다.

<!--en:e4ee6636-->
각 제약 조건마다 음이 아닌 승수 $\alpha_i \ge 0$ 을 하나씩 도입하여 라그랑주 함수를 세웁시다:

<!--en:df442b4c-->
쌍대 함수 $q(\boldsymbol{\alpha}) = \inf_{\mathbf{w}, b} \mathcal{L}$ 을 계산하기 위해 먼저 $\mathcal{L}$ 이 페널티 없는 오프셋 $b$ 에 대해 계수 $-\sum_i \alpha_i y_i$ 를 갖는 아핀 함수임에 주목하십시오. 그 계수가 0이 아닌 한 $b \to \pm\infty$ 로 보내면 $\mathcal{L}$ 이 $-\infty$ 로 내려가므로 $\sum_i \alpha_i y_i \neq 0$ 일 때마다 $q(\boldsymbol{\alpha}) = -\infty$ 입니다. 여기서 :eqref:`eq_mdl-opt-dual-function` 의 유효 정의역이 실제로 작동하는 모습을 보게 됩니다. 유한성 조건 $\sum_i \alpha_i y_i = 0$ 이 쌍대 문제의 명시적인 등식 제약이 됩니다. 이 정의역 위에서는 $b$-항이 사라지고 $\mathbf{w}$ 에 대한 엄격 볼록 이차함수만 남아 $\nabla_{\mathbf{w}} \mathcal{L} = \mathbf{0}$ 인 곳에서 유일한 최솟값을 갖습니다:

<!--en:1afe8d33-->
이처럼 최적 가중치 벡터는 승수들로 가중치를 준 훈련 입력들의 선형 결합입니다. 이 식을 다시 $\mathcal{L}$ 에 대입하면 **SVM 쌍대**를 얻습니다:

<!--en:8653be82-->
솔버를 고르기도 전에 두 가지 놀라운 귀결이 따릅니다. 첫째, 상보적 여유성 $\alpha_i (1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)) = 0$ 은 $\alpha_i > 0$ 인 임의의 점이 반드시 $y_i(\mathbf{w}^\top\mathbf{x}_i + b) = 1$ 을 만족하여 두 마진 초평면 중 하나 바로 위에 놓여야 함을 알려 줍니다. 이 점들이 **서포트 벡터**(support vector)입니다. :numref:`fig_mdl-opt-svm-margin` 에서는 동그라미로 둘러싸인 네 점 가운데서만 나올 수 있습니다. :numref:`fig_mdl-opt-kkt-active-set` 에서처럼 이들의 제약 조건은 활성 상태이고 그 법선들이 $\nabla f$ 와 균형을 이루는 반면, $\alpha_i = 0$ 인 모든 점은 $\mathbf{w}$ 에서 완전히 빠져나갑니다. 둘째, 훈련 입력들은 오로지 내적 $\mathbf{x}_i^\top\mathbf{x}_j$ 만을 통해 :eqref:`eq_mdl-opt-svm-dual` 에 들어갑니다. 그 내적들을 커널 함수 $k(\mathbf{x}_i, \mathbf{x}_j)$ 로 바꾸면 곧바로 비선형 분류기가 얻어지는데, 주 정식화가 숨기고 있던 구조입니다.

<!--en:191df6e3-->
![아래 코드 셀이 사용하는 여덟 점의 최대 마진 분리. 실선은 $\mathbf{w}^\star = (\tfrac47, \tfrac47)$ 및 $b^\star = -\tfrac37$ 인 결정 경계 $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = 0$ 이다. 파선은 서로 $2/\|\mathbf{w}^\star\|$ 만큼 떨어진 마진 초평면 $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = \pm 1$ 이다. 마진 초평면 위에 놓인 동그라미 친 네 점만이 $\alpha_i > 0$ 을 가질 수 있다.](../img/mdl-opt-svm-margin.svg)

<!--en:8796a539-->
등식 제약 $\sum_i \alpha_i y_i = 0$ 은 오직 페널티 없는 오프셋 $b$ 가 라그랑주 함수를 한 방향으로 아핀인 채 남겨 두었기 때문에 생겨났음에 주목하십시오. 쌍대 실행 가능 집합을 비음수 사분면(사영이 단순히 음수 원소를 0으로 클리핑하는 집합)만큼 단순하게 유지하기 위해 코드에서는 오프셋을 가중치 안으로 접어 넣은 밀접한 변형을 풉니다. 각 입력에 상수 특성을 덧붙여 $\tilde{\mathbf{x}}_i = (\mathbf{x}_i, 1)$ 로 확장하고 $\tilde{\mathbf{w}} = (\mathbf{w}, b)$ 로 놓은 뒤 $y_i \tilde{\mathbf{w}}^\top \tilde{\mathbf{x}}_i \ge 1$ 조건 아래 $\tfrac12\|\tilde{\mathbf{w}}\|^2$ 을 최소화합니다. 이 변형은 $b$ 에도 페널티를 부과하므로 결정 경계가 :eqref:`eq_mdl-opt-svm-primal` 의 경계와 약간 달라질 수 있지만, 그 대가로 라그랑주 함수가 모든 주 변수에 대해 엄격 볼록해져 등식 제약이 사라집니다. $\mathbf{Q}_{ij} = y_i y_j \tilde{\mathbf{x}}_i^\top \tilde{\mathbf{x}}_j$ 로 정의하면 쌍대는 다음과 같이

<!--en:b25ab82b-->
비음수 사분면 위의 오목 이차함수가 됩니다. 스텝 부호를 뒤집은 :numref:`subsec_mdl-projected-gd` 의 업데이트인 사영 경사 상승법을 적용하면 안전한 스텝 크기 $\eta = 1/\lambda_{\max}(\mathbf{Q})$ 를 써서 $\boldsymbol{\alpha} \leftarrow \max(\mathbf{0},\, \boldsymbol{\alpha} + \eta\,(\mathbf{1} - \mathbf{Q}\boldsymbol{\alpha}))$ 를 반복합니다. 평면 위의 여덟 점에 이 상승법을 실행하여 복원된 초평면이 데이터를 분리하는지, 양수 승수들이 모두 마진 $1$ 인 점들에 놓이는지, 쌍대 값이 주 값과 일치하는지 세 가지 예측을 확인해 봅시다.

<!--en:9455b74d-->
세 예측 모두 맞아떨어집니다. 네 개의 승수가 양수이고 정확히 그 네 점이 마진 $1$ 에 놓이며, 나머지 네 점은 $\alpha_i = 0$ 인 채 $1.29$ 와 $2.43$ 사이의 마진을 갖습니다. 출력된 자릿수들은 $p^\star = d^\star = \tfrac{41}{98} \approx 0.418367$ 및 $10^{-16}$ 근처의 쌍대성 간격과 함께 정확한 해 $\tilde{\mathbf{w}}^\star = (\tfrac47, \tfrac47, -\tfrac37)$—곧 $\mathbf{w}^\star = (\tfrac47, \tfrac47)$ 및 $b^\star = -\tfrac37$—와 일치합니다(주 값과 쌍대 값의 일치는 최적점에서의 항등식 $\sum_i \alpha_i^\star = \|\tilde{\mathbf{w}}^\star\|^2$ 에서도 곧장 따릅니다; :exref:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual` 의 (a)번 참조).

<!--en:130d0530-->
출력 결과는 쌍대 해를 해석할 때의 미묘한 점 하나도 부각해 줍니다. 주 목적 함수 $\tfrac12\|\tilde{\mathbf{w}}\|^2$ 이 엄격 볼록하므로 주 최적점 $\tilde{\mathbf{w}}^\star$ 는 유일합니다. 그러나 쌍대 최적점 $\boldsymbol{\alpha}^\star$ 는 유일하지 *않습니다*. 여기서 $\mathbf{Q} = \mathbf{G}\mathbf{G}^\top$ 이고 $\mathbf{G}$ 는 행이 $y_i\tilde{\mathbf{x}}_i^\top$ 인 $8 \times 3$ 행렬이므로 $\mathbf{Q}$ 의 랭크는 기껏해야 $3$ 입니다. 네 개의 서포트 벡터는 $\mathbb{R}^3$ 의 벡터 네 개에 대응하므로 선형 종속입니다. 즉 그 네 인덱스 위에 지지되면서 $\mathbf{G}^\top\mathbf{d} = \mathbf{0}$ 을 만족하는 영 아닌 벡터 $\mathbf{d}$ 가 존재합니다. $\boldsymbol{\alpha}^\star$ 를 $\mathbf{d}$ 를 따라 움직여도 ($\mathbf{Q}\mathbf{d} = \mathbf{0}$ 이므로) 이차 항이 변하지 않고, 모든 서포트 벡터가 마진 $1$ 을 가지므로 선형 항 역시 변하지 않습니다: $\mathbf{1}^\top\mathbf{d} = \sum_i d_i\, y_i\tilde{\mathbf{w}}^{\star\top}\tilde{\mathbf{x}}_i = \tilde{\mathbf{w}}^{\star\top}\mathbf{G}^\top\mathbf{d} = 0$. 따라서 승수 벡터들의 선분 전체가 최적이며 모두 동일한 $\tilde{\mathbf{w}}^\star$ 와 동일한 쌍대 값을 내놓습니다. $\mathbf{0}$ 에서 출발한 사영 상승법은 그 선분 위의 한 점을 반환할 뿐입니다. 선분의 양 끝점에서는 마진 $1$ 인 네 점 중 하나가 실제로 $\alpha_i = 0$ 을 갖습니다(:exref:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual` 의 (c)번). 상보적 여유성은 한쪽으로만 작동함을 기억하십시오. $\alpha_i > 0$ 은 마진 $1$ 을 보장하지만 마진 $1$ 이 $\alpha_i > 0$ 을 강제하지는 않습니다.

<!--en:c48a714f-->
### 물 채우기

<!--en:5b6754a6-->
두 번째 풀이 예제는 닫힌 형태 해와 잊을 수 없는 물리적 그림을 둘 다 갖추고 있습니다. 송신기가 총 전력 예산 $P$ 를 $n$ 개의 독립 통신 채널에 나누어 배분해야 한다고 합시다. 채널 $i$ 는 배경 잡음 전력 $N_i > 0$ 을 가지며 여기에 전력 $P_i \ge 0$ 을 할당하면 사용당 $\log(1 + P_i / N_i)$ 내트(nat)의 전송률을 얻습니다 :cite:`Cover.Thomas.1999` (Cover와 Thomas는 실수 가우스 채널에 대해 인수 $\tfrac12$ 을 포함하는데 이는 최적 할당을 바꾸지 않은 채 아래 라그랑주 승수의 스케일만 바꿉니다). 총 전송률을 최대화하기 위해 다음을 풉니다:

<!--en:70620c6d-->
오목 함수 $U$ 를 최대화하는 일은 아핀 제약 조건 아래 볼록 함수 $-U$ 를 최소화하는 일과 동치입니다. 엄격한 양수 실행 가능 할당이 존재하므로 Slater 조건이 성립하고 KKT 조건이 필요충분조건이 됩니다. 예산 등식 $\sum_i P_i - P = 0$ 에 승수 $\nu$ 를, 비음수 제약 $-P_i \le 0$ 들에 승수 $\lambda_i \ge 0$ 을 도입하면 $-U$ 의 라그랑주 함수 정류성은 다음과 같습니다:

<!--en:4e29a72a-->
이제 두 경우를 읽어 내 봅시다. 채널 $i$ 가 양수 전력을 받을 때마다($P_i > 0$) 상보적 여유성이 $\lambda_i = 0$ 을 강제하므로 $N_i + P_i = 1/\nu$ 입니다. 즉 모든 활성 채널이 정확히 똑같은 총합 수위 $1/\nu$ 에서 끝납니다. 채널 $i$ 가 전력을 전혀 받지 못할 때마다($P_i = 0$) 쌍대 실행 가능성 $\lambda_i = \nu - 1/N_i \ge 0$ 이 $N_i \ge 1/\nu$ 를 요구합니다. 이 공통 임곗값을 $\theta = 1/\nu$ 라 적으면 최적 할당은 다음의 간결한 형태를 취합니다:

<!--en:b5214aa9-->
이것이 고전적인 **물 채우기**(water-filling) 규칙입니다. 각 채널을 바닥 높이가 $N_i$ 인 수조로 상상하고 이 수조 모음에 부피 $P$ 만큼의 물을 부어 보십시오. :numref:`fig_mdl-opt-water-filling` 에서 보듯 물은 균일한 수면 높이 $\theta$ 로 가라앉으며 가장 조용한 채널들에 가장 많은 전력을 쏟아붓고 바닥이 $\theta$ 를 넘는 수조는 완전히 마른 채 남겨 둡니다. $\sum_i \max(\theta - N_i, 0)$ 은 연속이고 조각별 선형이며 $\theta \le \min_i N_i$ 에서는 0이고 $\theta > \min_i N_i$ 에서는 엄격 증가하므로 임의의 예산 $P > 0$ 이 유일한 수위 $\theta$ 를 결정하며 이분법이 이를 손쉽게 찾아냅니다(:numref:`subsec_mdl-projected-gd` 의 심플렉스 사영은 각 좌표에서 공통 수위를 빼고 0에서 클리핑하는 뒤집힌 똑같은 임곗값 구조를 가집니다).

<!--en:b05e09bd-->
![아래 코드 셀의 잡음 바닥들과 예산에 대한 물 채우기: 바닥이 $N_i$ 에 놓인 수조들에 전력 $P=3$ 단위를 부으면 가장 조용한 세 채널이 공통 수위 $\theta=1/\nu^\star\approx1.43$ 까지 차올라 각각 $P_i^\star=\theta-N_i$ 를 할당받는 반면, 상보적 여유성이 요구하듯 바닥이 $\theta$ 보다 높은 두 수조는 아무것도 받지 못한다.](../img/mdl-opt-water-filling.svg)

<!--en:f6a6baeb-->
그림자 가격 명제는 $\nu^\star$ 에 즉각적인 공학적 의미를 부여합니다. $U$ 를 최대화하는 일이 곧 $-U$ 를 최소화하는 일이므로 예산을 $P$ 에서 $P + v$ 로 완화하면 $-U^\star$ 가 변화율 $-\nu^\star$ 로 변하여 $\mathrm{d}U^\star / \mathrm{d}P = \nu^\star = 1/\theta$ 가 됩니다. 즉 최적 승수는 추가 전력 단위당 얻는 여분의 통신 전송률입니다. 다섯 개 채널에 대해 물 채우기 할당을 계산하고 이 그림자 가격 예측을 $P \pm 10^{-4}$ 에서의 유한 차분과 대조해 확인해 봅시다.

<!--en:41b0307d-->
전력 예산이 기계 정밀도 수준으로 충족되고 세 활성 채널 모두 공통 수위 $\theta = (3 + 0.1 + 0.4 + 0.8)/3 \approx 1.4333$ 에 자리 잡으며, 쌍대 실행 가능성이 요구하는 대로 $1.6$ 과 $2.5$ 의 시끄러운 채널들은 마른 채 남습니다. 더 나아가 승수 $\nu^\star = 1/\theta = 0.697674$ 는 출력된 여섯 자리 모두 유한 차분 민감도 $\mathrm{d}U^\star / \mathrm{d}P$ 와 일치합니다.

<!--en:9e5deb0e-->
### 명시적 쌍대성 간격

<!--en:9c3ae3c3-->
약쌍대성은 모든 문제에서 성립하지만 강쌍대성은 그렇지 않습니다. 1차원 비볼록 예제 하나면 간격이 구체적으로 드러납니다. 정의역 $\mathcal{D} = [0, 1]$ 위에서 다음을 생각해 봅시다:

<!--en:5b958b5c-->
$f(x) = -x^2$ 이 볼록이 아니라 오목하므로 문제는 비볼록입니다. 실행 가능 집합은 $[0, \tfrac12]$ 이고 최솟값은 오른쪽 끝점 $p^\star = f(\tfrac12) = -\tfrac14$ 에 놓입니다. $\mathcal{D} = [0, 1]$ 은 단단한 정의역 제약으로 남겨 두어 :eqref:`eq_mdl-opt-dual-function` 의 하한이 $[0, 1]$ 위에서 취해지도록 하고 제약 $g(x) \le 0$ 만 쌍대화합니다(약쌍대성은 변함없이 적용됩니다). 임의의 $\lambda \ge 0$ 에 대해 라그랑주 함수 $\mathcal{L}(x, \lambda) = -x^2 + \lambda(x - \tfrac12)$ 은 $x$ 에 대해 오목하므로 $[0, 1]$ 위에서의 최솟값은 반드시 양 끝점 중 한 곳, 즉 $\mathcal{L}(0, \lambda) = -\lambda/2$ 또는 $\mathcal{L}(1, \lambda) = \lambda/2 - 1$ 에서 나타납니다. 따라서

<!--en:8f787b2a-->
이며 보장된 대로 조각별 선형이면서 오목합니다. 두 직선은 $\lambda^\star = 1$ 에서 만나며 여기서 $d^\star = -\tfrac12 < -\tfrac14 = p^\star$, 곧 크기 $\tfrac14$ 의 엄격한 쌍대성 간격이 생깁니다. 이 비볼록 쌍대 곡선을 이 절 첫머리의 클리핑 플롯과 비교하기 위해 $p^\star$ 와 나란히 $q(\lambda)$ 를 플롯해 봅시다.

<!--en:4f77df99-->
매끄럽게 올라가 $p^\star$ 에 접했던 클리핑 곡선과 달리 이 천막 모양 곡선은 주 최적값보다 정확히 4분의 1 아래인 $-\tfrac12$ 에서 정점을 찍습니다. 엄격 실행 가능 점이 분명히 존재한다는 점에 주목하십시오—$x = \tfrac14$ 은 $g(\tfrac14) = -\tfrac14 < 0$ 인 채 $\mathcal{D}$ 의 내부에 놓입니다—따라서 간격은 Slater 조건의 실패가 아니라 전적으로 볼록성 결여 때문에 생겨난 것입니다. :numref:`fig_mdl-opt-primal-dual-gap` 의 패널 (b)로 돌아가 보면 상 곡선 $\{(u, -(u + \tfrac12)^2) : u \in [-\tfrac12, \tfrac12]\}$ 이 아래로 휘어 있어 $\mathcal{A}$ 아래의 어떤 지지 직선도 $(0, p^\star)$ 에 닿을 수 없으며, 기울기 $-1$ 인 가장 높은 직선조차 기껏해야 $-\tfrac12$ 만을 보증할 뿐입니다.

<!--en:95b911ce-->
두 가지 열린 과제가 남습니다. 첫째, 비볼록 문제에서 쌍대는 최적값의 하한을 줄 수는 있어도 최적값에 도달할 필요는 없습니다. 둘째, 안장점이 존재할 때조차 $\mathbf{x}$ 와 $\boldsymbol{\lambda}$ 를 동시에 갱신하면 수렴에 실패할 수 있으며 이는 미니맥스 훈련의 핵심 난제입니다. 심층 신경망 전체를 훈련하는 일은 비볼록이지만 그 구성 요소 중 다수(사영, 클리핑 업데이트, 마지막 층 적합, 볼록 신뢰 영역 부분문제)는 볼록이므로 이 절의 모든 내용이 거기에 직접 적용됩니다. 그러나 지금까지 이 장의 모든 유도는 정확한 실수 산술을 가정했습니다. 다음 절에서는 최적화 알고리즘 자체가 아니라 유한 부동 소수점 정밀도가 답을 좌우할 때 어떤 일이 벌어지는지 살펴봅니다.

<!--en:30ac03ff-->
## 요약

<!--en:859aafdf-->
임의의 제약 최적화 문제에서 라그랑주 쌍대 함수 $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x} \in \mathcal{D}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ 는 오목하며 약쌍대성 $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^\star$ 를 만족하므로 $\boldsymbol{\lambda} \succeq 0$ 을 하나 고를 때마다 주 최적값의 하한이 보증됩니다. 주 문제가 볼록이고 Slater 조건(모든 비아핀 부등식에 대한 엄격 실행 가능 점)을 만족하면 강쌍대성이 간격을 닫고($d^\star = p^\star$) 달성된 주–쌍대 최적점들이 라그랑주 함수의 안장점을 이룹니다. 선형 제약에서는 쌍대가 볼록 켤레 $q(\boldsymbol{\lambda}) = -f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$ 로 축약되어 로그-합-지수와 음의 엔트로피 같은 켤레 쌍들을 곧바로 쌍대 정식화로 바꾸어 줍니다. 강쌍대성 아래에서 최적 승수들은 ($p^\star$ 가 미분 가능한 곳마다 $\lambda_i^\star = -\partial p^\star / \partial u_i$ 및 $\nu_j^\star = -\partial p^\star / \partial v_j$ 인) 그림자 가격으로 작용하여 볼록 손실에서 왜 가중치 감쇠가 노름 제약과 일치하는지, 왜 서포트 벡터 바깥에서 SVM 승수들이 0이 되는지, 왜 물 채우기 승수 $1/\theta$ 가 단위 전력당 통신 전송률을 재는지 설명해 줍니다. 볼록성이 없으면 $x \le \tfrac12$ 아래 $[0, 1]$ 위에서 $-x^2$ 을 최소화한 예제가 보여 주듯 엄격한 쌍대성 간격이 남을 수 있습니다.

<!--en:2294243a-->
## 연습 문제

<!--en:3cb5eba8-->
1. **켤레 쌍.** :eqref:`eq_mdl-opt-conjugate` 의 정의에 따라 각 켤레를 계산하십시오.
    1. $\lambda > 0$ 인 $f(\mathbf{x}) = \lambda\|\mathbf{x}\|_1$.
    1. $\mathbf{A} \succ 0$ 인 $f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$. 이 쌍에 대해 :eqref:`eq_mdl-opt-fenchel-young` 의 Fenchel–Young 부등식은 무엇을 진술합니까?
    1. $\mathbb{R}$ 위의 소프트플러스 $f(t) = \log(1 + e^t)$. 소프트 레이블 $p \in [0, 1]$ 에 대한 로짓 $t$ 의 이진 교차 엔트로피는 $\log(1 + e^t) - pt$ 입니다. Fenchel–Young 부등식을 사용해 이 값이 최소한 이진 엔트로피 $H(p) = -p\log p - (1-p)\log(1-p)$ 이상이며 정확히 $t$ 의 시그모이드인 $p = 1/(1 + e^{-t})$ 일 때 등호가 성립함을 보이십시오. 그 차이를 KL 발산으로 적으십시오.
    1. :numref:`subsec_mdl-recognizing-convexity` 의 이중 우물 $\phi_0(x) = (x^2 - 1)^2$(거기 등장한 함수 $\phi$ 에서 기울기 항 $x/2$ 을 뺀 함수)은 볼록하지 않습니다. 볼록 포락선 $\phi_0^{**}$ 와 $\phi_0^{**} < \phi_0$ 인 집합을 구하십시오.

   *Boyd and Vandenberghe의 [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/), 예제 3.22 및 3.26에서 발췌·번안함.*
   :exlabel:`ex_mdl-convexity-conjugate-pairs`

<!--en:9843fc77-->
1. **최대 엔트로피와 온도.** 확률 벡터 $\mathbf{p} \in \mathbb{R}^n$ 의 엔트로피는 $H(\mathbf{p}) = -\sum_i p_i \log p_i$ 입니다. 이 연습 문제는 제약 조건 쪽에서 소프트맥스를 유도합니다.
    1. 부호 제약 $p_i \ge 0$ 을 무시한 채 라그랑주 승수 하나로 $\sum_i p_i = 1$ 조건 아래 $H$ 를 최대화하십시오. 유일한 정류점이 균등 분포임을 보이십시오. 왜 부호 제약을 무시해도 답이 달라지지 않습니까?
    1. 모두 같지는 않은 점수 $s_1, \ldots, s_n$ 과 $\min_i s_i$ 와 $\max_i s_i$ 사이에 엄격히 놓인 목표값 $\bar s$ 를 고정하고 제약 조건 $\sum_i p_i s_i = \bar s$ 를 추가하십시오. 점수 제약의 승수로 결정되는 스칼라 $\beta$ 에 대해 최대화점이 $\mathbf{p} = \mathrm{softmax}(\beta\mathbf{s})$ 임을 보이십시오. $\mathrm{softmax}(\beta\mathbf{s})$ 아래에서의 평균 점수가 $\beta$ 에 따라 엄격히 증가하여 정확히 하나의 $\beta$ 만이 목표값을 맞힘을 보이십시오.
    1. 최대 엔트로피를 $H^\star(\bar s)$ 라 합시다. $\mathrm{d}H^\star / \mathrm{d}\bar s = -\beta$ 임을 보여 :numref:`subsec_mdl-closest-point` 의 승수가 오프셋 $b$ 에 가격을 매기듯 이 승수가 점수 제약에 가격을 매김을 확인하십시오. 어떤 목표값 $\bar s$ 에서 $\beta$ 가 음수입니까? $\bar s$ 가 $\max_i s_i$ 에 다가갈 때 소프트맥스 온도 $1/\beta$ 에는 어떤 일이 벌어집니까?
   :exlabel:`ex_mdl-lagrangian-duality-max-entropy`

<!--en:86524813-->
1. **$\ell_1$ 최소화의 쌍대 인증서.** 기저 추적(basis pursuit)

   $$\min_{\mathbf{x}}\; \|\mathbf{x}\|_1 \quad \textrm{subject to} \quad \mathbf{A}\mathbf{x} = \mathbf{b},$$

   은($\mathbf{A} \in \mathbb{R}^{m \times n}$, $m < n$) 과소결정 선형 연립방정식의 희소 해를 고릅니다. 제약 조건들이 아핀이므로 Slater 조건은 실행 가능한 점 하나만 있으면 충분하며 연립방정식이 해를 가질 때마다 $d^\star = p^\star$ 를 줍니다. $\|\cdot\|_1$ 의 켤레는 상자 $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le 1\}$ 의 지시 함수입니다.
    1. :eqref:`eq_mdl-opt-dual-conjugate` 의 등식 형태를 사용해 $\boldsymbol{\nu}$ 를 $-\boldsymbol{\nu}$ 로 치환한 뒤 쌍대 문제가 $\|\mathbf{A}^\top \boldsymbol{\nu}\|_\infty \le 1$ 조건 아래 $\max_{\boldsymbol{\nu}} \mathbf{b}^\top \boldsymbol{\nu}$ 임을 보이십시오.
    1. $\mathbf{A} = (1\;\; 2)$ 및 $b = 2$ 에 대해 두 문제를 손으로 풀고 $d^\star = p^\star$ 를 확인하십시오.
    1. $\mathbf{x}^\star$ 와 $\boldsymbol{\nu}^\star$ 가 최적이라 합시다. $|(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i| < 1$ 인 곳마다 $x_i^\star = 0$ 이고 $x_i^\star \neq 0$ 인 곳마다 $(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i = \mathrm{sign}(x_i^\star)$ 임을 보이십시오. $\mathbf{A}\mathbf{x} = \mathbf{b}$ 를 만족하는 후보 $\mathbf{x}$ 가 주어져 있습니다. 문제를 직접 풀지 않고도 $\mathbf{x}$ 가 최적임을 보증하려면 벡터 $\boldsymbol{\nu}$ 가 어떤 조건들을 만족해야 합니까?

<!--en:0d13d622-->
1. **서포트 벡터와 쌍대 값.** 오프셋을 접어 넣은 SVM 쌍대 :eqref:`eq_mdl-opt-svm-dual-folded` 에서 $\boldsymbol{\alpha}^\star$ 가 최적이고 $\tilde{\mathbf{w}}^\star = \sum_i \alpha_i^\star y_i \tilde{\mathbf{x}}_i$ 라 합시다.
    1. 사분면 위 쌍대 문제의 KKT 조건을 적어 $\sum_i \alpha_i^\star = \|\tilde{\mathbf{w}}^\star\|^2$ 임을 보이십시오. 이로부터 쌍대 최적값이 주 값 $\tfrac12 \|\tilde{\mathbf{w}}^\star\|^2$ 과 같음을 도출하십시오.
    1. $\alpha_j^\star = 0$ 인 훈련 점 하나를 삭제해도 나머지 승수들이 더 작은 문제에서 여전히 최적이고 $\tilde{\mathbf{w}}^\star$ 도 변하지 않음을 보이십시오. 하나 빼기 교차 검증(leave-one-out validation)에서는 $n$ 개 점 각각을 나머지 $n - 1$ 개 점으로 훈련한 SVM으로 분류합니다. 모든 최적 $\boldsymbol{\alpha}^\star$ 에 대해 하나 빼기 오차율이 기껏해야 $\alpha_i^\star > 0$ 인 점들의 비율 이하임을 도출하십시오. 어느 최적 $\boldsymbol{\alpha}^\star$ 가 가장 좋은 상한을 줍니까?
    1. [code] SVM 셀의 행렬 $\mathbf{Q}$ 는 랭크가 $3$ 입니다. $S$ 를 $\alpha_i^\star > 0$ 인 네 인덱스라 하고 $\mathbf{G}_S$ 를 `G`의 대응 행들이라 합시다. $\mathbf{G}_S^\top\mathbf{d} = \mathbf{0}$ 을 만족하는 영 아닌 $\mathbf{d} \in \mathbb{R}^4$ 를 찾아($\mathbf{G}_S^\top$ 의 `np.linalg.svd` 사용) 어느 한 좌표가 0에 닿을 때까지 양방향으로 $\boldsymbol{\alpha}^\star_S + t\mathbf{d}$ 를 이동시키십시오. 두 끝점 모두 쌍대 실행 가능하고 쌍대 값 $\tfrac{41}{98}$ 을 가지며 동일한 $\tilde{\mathbf{w}}^\star$ 를 내놓음을 확인하십시오. 각 끝점에서 어느 마진-$1$ 점이 $\alpha_i = 0$ 을 갖습니까? 승수만 보고 "서포트 벡터"를 읽어 내는 일에 대해 이것이 시사하는 바는 무엇입니까? ($(0, 0.204, 0, 0, 0, 0.192, 0, 0.441)$ 과 $(0.204, 0, 0, 0, 0, 0.273, 0, 0.359)$ 두 끝점을 얻어야 합니다.)
   :exlabel:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`

<!--en:f06790ef-->
1. [code] **경사 하강–상승법.** ● 주–쌍대 기법과 GAN 훈련은 최소화 변수를 경사 하강법으로, 최대화 변수를 경사 상승법으로 동시에 갱신합니다.
    1. 원점이 안장점인 쌍선형 게임 $\min_x \max_y\, xy$ 에서 동시 하강–상승법 $x \leftarrow x - \eta y$ 및 $y \leftarrow y + \eta x$ 를 선형 사상으로 적으십시오. 모든 $\eta > 0$ 에 대해 영 아닌 모든 시작점이 안장점에서 멀어지며 나선을 그림을 보이십시오. $y$-업데이트가 새 $x$ 를 사용하는 교대(alternating) 버전은 행렬식이 $1$ 인 선형 사상임을 보이십시오. $\eta < 2$ 일 때 그 반복해들은 어떻게 거동합니까?
    1. 여기서는 $\mathbf{a} = (1, 2)$, $b = 1$, 시작점 $\mathbf{x} = \mathbf{0}$, $\nu = 0$ 으로 둔 :numref:`subsec_mdl-closest-point` 의 최근접점 문제 라그랑주 함수 $\mathcal{L}(\mathbf{x}, \nu) = \tfrac12\mathbf{x}^\top \mathbf{x} + \nu(\mathbf{a}^\top \mathbf{x} - b)$ 위에서 동시 하강–상승법을 실행하십시오. 반복해들이 $(\mathbf{x}^\star, \nu^\star)$ 로 수렴하는 스텝 크기들을 찾으십시오. 쌍 $(\mathbf{a}^\top \mathbf{x} / \|\mathbf{a}\|, \nu)$ 와 $\mathbf{a}$ 에 직교하는 $\mathbf{x}$ 성분들에 작용하는 업데이트의 고윳값들로부터 그 범위를 유도하십시오.
    1. $0 < \epsilon \le 2$ 인 $\tfrac{\epsilon}{2} x^2$ 을 쌍선형 게임의 목적 함수에 더하십시오. 이제는 어떤 스텝 크기에서 동시 하강–상승법이 수렴합니까? 앞 소문항 라그랑주 함수의 어느 항이 $\epsilon$ 역할을 합니까?
   :exlabel:`ex_mdl-lagrangian-duality-descent-ascent`

<!--en:1194be41-->
1. [code] **볼록성 없는 페널티 대 제약.** ● 볼록 손실에서는 가중치 감쇠와 노름 제약이 동일한 해들을 그림을 :numref:`subsec_mdl-weight-decay-duality` 에서 보였습니다. 그 대신 국소 최소점들이 $w = 1.16$ 과 $w = 3.11$ 근처에 놓이는 비볼록 1차원 손실 $\ell(w) = (w - 1)^2 (w - 3)^2 - w$ 를 택해 봅시다.
    1. 조밀한 $w$ 격자 위에서 로그 격자의 $\lambda$ 에 대한 페널티 최소화점 $w_\lambda = \mathrm{argmin}_w\, \ell(w) + \tfrac\lambda2 w^2$ 과 $r \in [0, 3.2]$ 에 대한 제약 최적값 $p^\star(r) = \min \{\ell(w) : w^2 \le r^2\}$ 을 계산하십시오. 곡선 $(r^2, p^\star(r))$ 위에 점 $(w_\lambda^2, \ell(w_\lambda))$ 들을 겹쳐 플롯하십시오. 어떤 예산 $r$ 들이 결코 페널티 최소화점의 노름 $|w_\lambda|$ 가 되지 못합니까?
    1. $w_\lambda$ 가 $\ell(w) + \tfrac\lambda2 w^2$ 을 최소화할 필요충분조건이 $(w_\lambda^2, \ell(w_\lambda))$ 를 지나는 기울기 $-\tfrac\lambda2$ 인 직선이 집합 $\{(w^2, \ell(w)) : w \in \mathbb{R}\}$ 의 모든 점 아래에 놓이는 것임을 보이십시오. 이 사실과 :numref:`fig_mdl-opt-primal-dual-gap` 의 지지 직선 그림을 이용해 누락된 예산 구간을 설명하십시오.
    1. 제약 조건이 활성인 누락 구간 안의 예산 $r$ 을 하나 고르십시오. 본문에서처럼 제약을 $\tfrac12 w^2 \le \tfrac12 r^2$ 으로 적었을 때 제약 해의 KKT 승수 $\lambda$ 를 계산하고, 이 $\lambda$ 를 쓴 페널티 목적 함수가 더 낮아지는 점을 찾으십시오. 제약 문제의 쌍대성 간격 $p^\star(r) - d^\star(r)$ 을 계산하십시오.
   :exlabel:`ex_mdl-lagrangian-duality-penalty-nonconvex`

<!--en:c7b7aec4-->
1. [extended] **엔트로피 최적 수송.** ●● 확률 벡터 $\mathbf{p} \in \mathbb{R}^n$ 과 $\mathbf{r} \in \mathbb{R}^m$ 및 비용 행렬 $\mathbf{C} \in \mathbb{R}^{n \times m}$ 이 주어졌을 때 최적 수송(optimal transport)은 질량 $\mathbf{p}$ 를 질량 $\mathbf{r}$ 로 옮기는 가장 저렴한 계획 $\boldsymbol{\Gamma}$ 를 찾으며,

   $$\mathrm{OT} = \min_{\boldsymbol{\Gamma} \ge 0}\; \sum_{i,j} C_{ij} \Gamma_{ij} \quad \textrm{subject to} \quad \boldsymbol{\Gamma} \mathbf{1} = \mathbf{p}, \;\; \boldsymbol{\Gamma}^\top \mathbf{1} = \mathbf{r},$$

   이는 변수 $nm$ 개를 갖는 선형 계획 문제입니다. 엔트로피 정칙화 :cite:`Cuturi.2013` 는 $\varepsilon > 0$ 과 함께 목적 함수에 $\varepsilon \sum_{i,j} \Gamma_{ij} (\log \Gamma_{ij} - 1)$ 을 더하며 정칙화된 최적점을 $\boldsymbol{\Gamma}_\varepsilon$ 이라 합시다. Sinkhorn 반복에 의한 그 풀이는 분포들을 비교하는 데 널리 쓰입니다 :cite:`Peyre.Cuturi.2019`.
    1. 주변 분포 제약들에 대한 항 $\boldsymbol{\phi}^\top (\mathbf{p} - \boldsymbol{\Gamma} \mathbf{1}) + \boldsymbol{\psi}^\top (\mathbf{r} - \boldsymbol{\Gamma}^\top \mathbf{1})$ 을 넣어 라그랑주 함수를 세우십시오. $K_{ij} = e^{-C_{ij} / \varepsilon}$, $u_i = e^{\phi_i / \varepsilon}$, $v_j = e^{\psi_j / \varepsilon}$ 일 때 $\boldsymbol{\Gamma}_\varepsilon = \mathrm{diag}(\mathbf{u})\, \mathbf{K}\, \mathrm{diag}(\mathbf{v})$ 임을 보이십시오. 왜 부호 제약 $\Gamma_{ij} \ge 0$ 을 라그랑주 함수에서 빼도 됩니까?
    1. 쌍대 함수가

       $$q(\boldsymbol{\phi}, \boldsymbol{\psi}) = \mathbf{p}^\top \boldsymbol{\phi} + \mathbf{r}^\top \boldsymbol{\psi} - \varepsilon \sum_{i,j} e^{(\phi_i + \psi_j - C_{ij}) / \varepsilon},$$

       임을 보이고 $\boldsymbol{\psi}$ 를 고정한 채 $\boldsymbol{\phi}$ 위에서 이를 정확히 최대화하면 원소별 Sinkhorn 업데이트 $\mathbf{u} = \mathbf{p} / (\mathbf{K} \mathbf{v})$ 가 나옴을 보이십시오. 이로부터 Sinkhorn 알고리즘이 오목 함수 위의 블록 좌표 상승법이며 쌍대 값이 결코 감소하지 않음을 도출하십시오. 왜 모든 쌍대 값이 $\mathrm{OT}$ 의 하한이 됩니까?
    1. $H(\boldsymbol{\Gamma}) = -\sum_{i,j} \Gamma_{ij} \log \Gamma_{ij}$ 라 두고 모든 실행 가능한 계획이 $\max(H(\mathbf{p}), H(\mathbf{r})) \le H(\boldsymbol{\Gamma}) \le H(\mathbf{p}) + H(\mathbf{r})$ 를 만족함을 받아들입시다. $0 \le \sum_{i,j} C_{ij} (\boldsymbol{\Gamma}_\varepsilon)_{ij} - \mathrm{OT} \le \varepsilon \min(H(\mathbf{p}), H(\mathbf{r}))$ 임을 보이십시오.
    1. 비용들이 $[0, 1]$ 에 놓인다고 합시다. float64에서 $e^{-x}$ 은 약 $745$ 보다 큰 $x$ 에서 0으로 반올림됩니다. 어떤 $\varepsilon$ 에서 $\mathbf{K}$ 의 원소들이 0으로 사라질 수 있으며 그때 곱셈 업데이트 $\mathbf{u} = \mathbf{p} / (\mathbf{K}\mathbf{v})$ 에는 어떤 일이 벌어집니까? $\mathbf{K}$ 와의 곱셈 대신 로그-합-지수를 써서 $\boldsymbol{\phi}$ 와 $\boldsymbol{\psi}$ 를 직접 갱신하면 왜 이 문제를 피할 수 있는지 설명하십시오.
   :exlabel:`ex_mdl-lagrangian-duality-entropic-ot`

<!--en:35adf513-->
1. [code] **리지 회귀의 쌍대.** $\mathbf{A} \in \mathbb{R}^{n \times d}$ 에 대해 $\min_{\mathbf{w}}\tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2 + \tfrac\lambda2\|\mathbf{w}\|^2$ 을 승수 $\boldsymbol{\alpha} \in \mathbb{R}^n$ 과 함께 $\mathbf{A}\mathbf{w} - \mathbf{b} - \mathbf{z} = \mathbf{0}$ 조건 아래 $\min_{\mathbf{w}, \mathbf{z}}\tfrac12\|\mathbf{z}\|^2 + \tfrac\lambda2\|\mathbf{w}\|^2$ 으로 다시 적읍시다.
    1. $\mathbf{z}$ 와 $\mathbf{w}$ 에 대해 라그랑주 함수를 최소화하여 $\mathbf{z} = \boldsymbol{\alpha}$, $\mathbf{w} = -\mathbf{A}^\top\boldsymbol{\alpha}/\lambda$, 쌍대 함수 $q(\boldsymbol{\alpha}) = -\tfrac12\|\boldsymbol{\alpha}\|^2 - \tfrac1{2\lambda}\boldsymbol{\alpha}^\top\mathbf{A}\mathbf{A}^\top\boldsymbol{\alpha} - \mathbf{b}^\top\boldsymbol{\alpha}$ 를 구하십시오. 왜 강쌍대성이 성립합니까?
    1. $q$ 를 최대화하여 $\boldsymbol{\alpha}^\star = -\lambda(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$ 와 $\mathbf{w}^\star = \mathbf{A}^\top(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$ 를 구하십시오. SVM 가중치 벡터가 데이터 점들의 결합이듯 왜 해가 $\mathbf{A}$ 의 행들의 결합인지, 그리고 왜 데이터가 오로지 $\mathbf{A}\mathbf{A}^\top$ 을 통해서만 들어가는지 설명하십시오.
    1. 표본 $n = 20$ 개와 특성 $d = 50$ 개에 대해 주 풀이 $(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ 와 쌍대 공식이 약 $10^{-14}$ 수준까지 일치하고 주 값과 쌍대 값이 일치함을 수치적으로 검증하십시오. $n \ll d$ 일 때 어느 풀이가 더 저렴합니까? $\mathbf{A}\mathbf{A}^\top$ 을 커널 행렬로 대체하면 무엇을 얻습니까?
   :exlabel:`ex_mdl-lagrangian-duality-ridge-dual`

<!--en:b81ac181-->
[토론](https://d2l.discourse.group/t/36860)

<!--en:5c6046df-->
쌍대성<br>**라그랑주 쌍대 함수 · 약쌍대성 및 강쌍대성 · Slater 조건 · 그림자 가격 · Fenchel 켤레 · SVM과 물 채우기**

<!--en:540d09bf-->
::: {.slide title="그레이디언트가 0이 아닐 때의 최적성 보증"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:0bb3660b-->
$\min_{\|\mathbf{x}\|_2 \le 1}\tfrac12\|\mathbf{x} - \mathbf{x}_0\|_2^2$($\mathbf{x}_0 = (3, 4)$)을 푸는 반복 솔버가 $f(\mathbf{x}) = 8.01 \ge p^\star$ 인 실행 가능 점 $\mathbf{x} = (0.55, 0.835)$ 에서 멈추었다고 하자:

<!--en:f701a7a6-->
- **비제약 검사가 실패하는 이유:** 제약 최적점 $\mathbf{x}^\star = (0.6, 0.8)$ 에서 $\nabla f(\mathbf{x}^\star) = (-2.4, -3.2) \neq \mathbf{0}$ 이다.

<!--en:3e61db22-->
- **쌍대 하한 인증서:** 임의의 $\lambda \ge 0$ 에 대해 원판 위에서 $\lambda g(\mathbf{x}) \le 0$ 이므로 $\mathbb{R}^2$ 전체에서 $f(\mathbf{x}) + \lambda g(\mathbf{x})$ 를 최소화하면 확실한 하한 $q(\lambda) \le p^\star$ 가 보증된다.

<!--en:f595dfb0-->
::: {.slide title="제약 조건을 비제약 하한으로 접어 넣기"}

<!--en:1ca48427-->
[쌍대 문제]{.kicker}

<!--en:09442e20-->
클리핑 문제($f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$, $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$, $\|\mathbf{x}_0\|^2 = 25$)에서 임의의 $\lambda \ge 0$ 을 고정하자:

<!--en:b0f4da25-->
- **닫힌 형태 비제약 최소화:** $\nabla_{\mathbf{x}}\mathcal{L}(\mathbf{x}, \lambda) = (\mathbf{x} - \mathbf{x}_0) + \lambda\mathbf{x} = \mathbf{0}$ 으로 놓으면 유일한 최소화점 $\mathbf{x}(\lambda) = \frac{\mathbf{x}_0}{1 + \lambda}$ 를 얻는다.

<!--en:a6f7d250-->
- **하한 $q(\lambda) = \mathcal{L}(\mathbf{x}(\lambda), \lambda)$ 계산:**
  $$q(\lambda) = \frac{25}{2}\frac{\lambda^2}{(1+\lambda)^2} + \frac{\lambda}{2}\left(\frac{25}{(1+\lambda)^2} - 1\right) = \frac{25}{2}\frac{\lambda}{1 + \lambda} - \frac{\lambda}{2}$$

<!--en:396871de-->
- **가장 촘촘한 하한:** $q'(\lambda) = \frac{25}{2(1+\lambda)^2} - \frac12 = 0$ 으로 놓으면 $\lambda^\star = 4$ 가 선택되며 여기서 $q(4) = 10 - 2 = \mathbf{8 = p^\star}$ 가 되어 $8.01$ 이 최적값으로부터 $0.01$ 이내임이 즉시 증명된다.

<!--en:d8f6f97d-->
::: {.slide title="단위 원판 위 쌍대 함수 시각화"}

<!--en:1ca48427-2-->
[쌍대 문제]{.kicker}

<!--en:ef3dec2e-->
모든 $\lambda \ge 0$ 이 유효한 하한 $q(\lambda) \le p^\star = 8$ 을 제공한다:

<!--en:b9addcaf-->
- $\lambda < 4$ 에서는 $\mathbf{x}(\lambda)$ 가 원판 바깥에 놓인다($g > 0$).

<!--en:4a46c5ed-->
- $\lambda > 4$ 에서는 $\mathbf{x}(\lambda)$ 가 원판 엄격한 내부로 끌려 들어간다($g < 0$).

<!--en:37b63ff7-->
- $\lambda^\star = 4$ 에서 $\mathbf{x}(4) = (0.6, 0.8)$ 이 경계 원 위에 내려앉는다($g = 0$).

<!--en:f521a4e5-->
::: {.slide title="라그랑주 쌍대 함수는 언제나 오목하다"}

<!--en:1ca48427-3-->
[쌍대 문제]{.kicker}

<!--en:0187b497-->
**라그랑주 쌍대 함수**는 $\mathbf{x} \in \mathcal{D}$ 위에서 $\mathcal{L}$ 의 비제약 하한이다:

<!--en:a91621ee-->
- **보편적 오목성:** 고정된 각 $\mathbf{x}$ 에 대해 $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ 는 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 의 아핀 함수이다. 아핀 직선들의 점별 하한은 언제나 오목하므로 **주 문제가 비볼록일 때조차 $q$ 는 오목하다**.

<!--en:488fad6a-->
::: {.slide title="약쌍대성과 쌍대성 간격"}

<!--en:1ca48427-4-->
[쌍대 문제]{.kicker}

<!--en:e15cea5a-->
쌍대 실행 가능 승수($\boldsymbol{\lambda} \succeq \mathbf{0}$) 위에서 오목 쌍대 함수를 최대화하면 볼록 **쌍대 문제**가 정의된다:

<!--en:875372b1-->
- **약쌍대성($d^\star \le p^\star$)의 두 줄 증명:** 임의의 주 실행 가능 $\mathbf{x}$($g_i(\mathbf{x}) \le 0, h_j(\mathbf{x}) = 0$)와 임의의 쌍대 실행 가능 $(\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu})$ 에 대해 모든 페널티 항이 $\lambda_i g_i(\mathbf{x}) \le 0$ 및 $\nu_j h_j(\mathbf{x}) = 0$ 을 만족한다:
  $$q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{z} \in \mathcal{D}}\mathcal{L}(\mathbf{z}, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}) + \sum_{i=1}^m \lambda_i g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j h_j(\mathbf{x}) \le f(\mathbf{x})$$

<!--en:78108cda-->
- **쌍대성 간격과 정지 인증서:** 음이 아닌 차이 $p^\star - d^\star \ge 0$ 이 **쌍대성 간격**이다. 임의의 쌍대 실행 가능 쌍 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 는 $f(\mathbf{x}) - p^\star \le f(\mathbf{x}) - q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 를 통해 임의의 주 실행 가능 후보 $\mathbf{x}$ 의 아최적성(suboptimality) 상한을 즉시 제공한다.

<!--en:f79c54ae-->
::: {.slide title="Slater 조건과 강쌍대성"}

<!--en:ba03859a-->
[강쌍대성]{.kicker}

<!--en:e4ac947e-->
- **Slater 조건($\Rightarrow d^\star = p^\star$):** 주 문제가 볼록($f, g_i$ 볼록, $h_j$ 아핀)이고 (비아핀 $g_i$ 에 대해) $g_i(\bar{\mathbf{x}}) < 0$, (아핀 $g_i$ 에 대해) $g_i(\bar{\mathbf{x}}) \le 0$, $h_j(\bar{\mathbf{x}}) = 0$ 을 만족하는 점 $\bar{\mathbf{x}} \in \mathrm{relint}(\mathcal{D})$ 가 존재하면 **강쌍대성이 성립**($d^\star = p^\star$)하고 쌍대 최적 승수 $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 가 존재한다.

<!--en:7a1b5090-->
- **아핀 지름길:** 모든 부등식이 선형/아핀일 때(LP, SVM)는 단순 실행 가능성만으로 충분하다.

<!--en:142df958-->
::: {.slide title="강쌍대성의 지지 직선 기하학"}

<!--en:ba03859a-2-->
[강쌍대성]{.kicker}

<!--en:861c196b-->
단일 부등식 $g(\mathbf{x}) \le 0$ 에 대해 달성 가능한 제약 함숫값과 목적 함숫값들의 에피그래프 집합을 만들자:

<!--en:6a1a37d9-->
- **$p^\star$ 와 $q(\lambda)$ 시각화:** $p^\star$ 는 세로축 $u = 0$ 위에서 $\mathcal{A}$ 가 닿는 가장 낮은 높이 $t$ 이다. $q(\lambda) = \inf_{(u,t)\in\mathcal{A}}(t + \lambda u)$ 를 계산하는 일은 기울기 $-\lambda$ 인 직선을 아래에서 위로 밀어 올려 $\mathcal{A}$ 를 지지하게 만드는 것이며 $u = 0$ 에서의 절편이 $q(\lambda)$ 이다.

<!--en:40b4247a-->
- **볼록성 + Slater가 작동하는 이유:** 볼록성은 $\mathcal{A}$ 를 볼록하게 만들어 $(0, p^\star)$ 에 지지 직선이 존재하게 해 주고, Slater 점 $u = g(\bar{\mathbf{x}}) < 0$ 은 그 직선이 수직선이 되는 일을 막아 준다.

<!--en:0bc188e7-->
::: {.slide title="안장점과 최소–최대 교환 가능성"}

<!--en:ba03859a-3-->
[강쌍대성]{.kicker}

<!--en:ef6d22c8-->
주 최적값과 쌍대 최적값은 $\mathcal{L}$ 위 최소–최대 게임의 두 순서이다:

<!--en:11695b42-->
- **안장점 동치성:** 달성된 최적점들과 함께 $d^\star = p^\star$ 가 성립할 필요충분조건은 $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 가 안장점($\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \le \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$)인 것이다.

<!--en:369a91ec-->
- **KKT 필요성:** $\mathbf{x}$ 에 대해 최소화하면 $\nabla_{\mathbf{x}}\mathcal{L} = \mathbf{0}$ 이 나오고 $d^\star = p^\star$ 가 $\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$ 을 강제한다.

<!--en:ed1deffa-->
::: {.slide title="딥러닝의 최소–최대 게임: GAN과 강건성"}

<!--en:ba03859a-4-->
[강쌍대성]{.kicker}

<!--en:5ccc136e-->
- **주 해 복원 및 차원 축소:** $f$ 가 엄격 볼록일 때 $\mathbf{x}^\star = \mathrm{argmin}_{\mathbf{x}}\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 가 $n$ 변수 쌍대로부터 주 해를 복원한다(예: $n \ll d$ 일 때 커널 SVM).

<!--en:d5426d44-->
- **GAN 및 적대적 회전 불안정성:** 쌍선형 게임 $\min_x\max_y xy$ 에서 동시 경사 하강–상승법은 매 스텝 반지름에 $\sqrt{1 + \eta^2} > 1$ 을 곱해 외삽 그레이디언트(extragradient)나 감쇠로 안정화하지 않는 한 바깥으로 나선을 그리며 발산한다.

<!--en:55b6a930-->
::: {.slide title="그림자 가격으로서의 라그랑주 승수"}

<!--en:cdaeec6a-->
[민감도와 가격]{.kicker}

<!--en:50ad3a7f-->
제약 조건을 $g_i(\mathbf{x}) \le u_i$ 와 $h_j(\mathbf{x}) = v_j$ 로 완화하면 최적값이 얼마나 개선될까? 교란된 최적값을 $p^\star(\mathbf{u}, \mathbf{v})$ 라 하자:

<!--en:028e0d65-->
- **전역 민감도 하한:** 쌍대 최적점 $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 를 갖는 강쌍대성 아래에서 $(\mathbf{u}, \mathbf{v})$ 에 대해 실행 가능한 임의의 $\mathbf{x}$ 는 다음을 만족한다:
  $$p^\star(\mathbf{0}, \mathbf{0}) = q(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \le f(\mathbf{x}) + \sum_{i=1}^m \lambda_i^\star g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j^\star h_j(\mathbf{x}) \le f(\mathbf{x}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}$$
  교란 실행 가능 $\mathbf{x}$ 위로 하한을 취하면 다음을 얻는다:
  $$p^\star(\mathbf{u}, \mathbf{v}) \ge p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u} - \boldsymbol{\nu}^{\star\top}\mathbf{v}$$

<!--en:2ee71d49-->
- **미분 그림자 가격:** $p^\star(\mathbf{u}, \mathbf{v})$ 가 $(\mathbf{0}, \mathbf{0})$ 에서 미분 가능한 곳에서는
  $$\lambda_i^\star = -\frac{\partial p^\star}{\partial u_i}(\mathbf{0}, \mathbf{0}), \qquad \nu_j^\star = -\frac{\partial p^\star}{\partial v_j}(\mathbf{0}, \mathbf{0})$$

<!--en:da50e5fc-->
::: {.slide title="가중치 감쇠와 노름 예산의 동치성"}

<!--en:cdaeec6a-2-->
[민감도와 가격]{.kicker}

<!--en:75e10d57-->
볼록 $\ell(\mathbf{w})$ 에서 $\ell_2$ 페널티를 더하는 일은 가중치를 노름 공 안에 제약하는 일과 해 경로상 동치이다:

<!--en:17c7c1c0-->
- **동일한 KKT 정류성:** 둘 다 $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ 을 공유한다.

<!--en:99d55019-->
- **전단사 대응:** 페널티 최소화점 $\mathbf{w}_\lambda$ 는 반지름 $r = \|\mathbf{w}_\lambda\|_2$ 인 공 문제를 풀며 공 승수는 $\lambda^\star = -\partial p^\star/\partial(\tfrac12 r^2)$ 을 만족한다.

<!--en:18ad2d61-->
::: {.slide title="수치 검증: 페널티 대 공 사영"}

<!--en:cdaeec6a-3-->
[민감도와 가격]{.kicker}

<!--en:754fc022-->
볼록 최소제곱 손실 $\ell(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2$($30 \times 5$) 위에서 $\lambda \in \{0.1, 1.0, 10.0\}$ 에 대해 닫힌 형태로 페널티 리지 문제를 풀고 $r = \|\mathbf{w}_\lambda\|_2$ 로 놓은 뒤 $r$-공 위에서 PGD를 실행한다:

<!--en:2c96b715-->
- 노름 공 위의 PGD가 기계 정밀도($10^{-16}$) 수준으로 페널티 해 $\mathbf{w}_\lambda$ 를 복원하며 $-\mathbf{w}^\top\nabla\ell(\mathbf{w})/r^2$ 에서 복원한 승수가 소수점 여섯 자리 모두 $\lambda$ 와 일치한다.

<!--en:96041f54-->
::: {.slide title="Fenchel 볼록 켤레: 지지 직선"}

<!--en:d2ab5ffe-->
[볼록 켤레]{.kicker}

<!--en:65a75c17-->
**볼록 켤레**(또는 Fenchel 켤레) $f^*(\mathbf{y})$ 는 기울기 $\mathbf{y}$ 인 지지 초평면들의 절편으로 함수 $f(\mathbf{x})$ 를 부호화한다:

<!--en:28214bb8-->
- **항상 볼록 & 이중 켤레성:** $f^*$ 는 $\mathbf{y}$ 의 아핀 함수들의 점별 상한이므로 언제나 볼록이다. $f$ 가 고유 닫힌 볼록 함수이면 $f^{**} = f$ 이다.

<!--en:dd0b2ccc-->
- **Fenchel–Young 부등식($\forall\,\mathbf{x}, \mathbf{y}$):**
  $$\mathbf{y}^\top\mathbf{x} \le f(\mathbf{x}) + f^*(\mathbf{y})$$
  볼록 미분 가능 $f$ 에서는 $\mathbf{y} = \nabla f(\mathbf{x})$ 일 때 그리고 그때에만 등호가 성립한다.

<!--en:6e5df341-->
::: {.slide title="네 가지 핵심 Fenchel 켤레 쌍"}

<!--en:d2ab5ffe-2-->
[볼록 켤레]{.kicker}

<!--en:1847b3ff-->
- **이차함수:** $\tfrac12\|\mathbf{x}\|_2^2$ 은 자기 켤레($\tfrac12\|\mathbf{y}\|_2^2$)이고 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$($\mathbf{A} \succ \mathbf{0}$)는 켤레 $\tfrac12\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$ 를 갖는다.

<!--en:7af9ec43-->
- **지수함수 $\leftrightarrow$ 엔트로피:** $f(x) = e^x$ 는 $y > 0$ 에서 켤레 $f^*(y) = y\log y - y$ 를 갖는다($x^\star = \log y$ 에서 달성).

<!--en:149fc90c-->
- **$\ell_1$ 페널티 $\leftrightarrow$ $\ell_\infty$ 상자:** $f(\mathbf{x}) = \lambda\|\mathbf{x}\|_1$ 은 켤레 $I_{\{\|\mathbf{y}\|_\infty \le \lambda\}}(\mathbf{y})$ 를 갖는다.

<!--en:775bb9c9-->
::: {.slide title="선형 제약 문제의 한 줄 쌍대"}

<!--en:d2ab5ffe-3-->
[볼록 켤레]{.kicker}

<!--en:61bf9ddb-->
임의의 선형 제약 문제 $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$(또는 $\mathbf{A}\mathbf{x} = \mathbf{b}$) 아래 $\min_{\mathbf{x}} f(\mathbf{x})$ 에서 쌍대 함수 $q(\boldsymbol{\lambda})$ 는 Fenchel 켤레 $f^*$ 로 곧장 축약된다:

<!--en:8760bba9-->
- **풀이 예제(반평면 안 최근접점):** $\mathbf{a} = (1, 2)$($\|\mathbf{a}\|^2 = 5$), $b = -1$ 에 대해 $\mathbf{a}^\top\mathbf{x} \le b$ 조건 아래 $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|_2^2$ 을 최소화한다.

<!--en:8f97ead0-->
- **$f^*(\mathbf{y}) = \tfrac12\|\mathbf{y}\|_2^2$ 을 통한 한 줄 쌍대:**
  $$q(\lambda) = -f^*(-\lambda\mathbf{a}) - b\lambda = -\tfrac12\lambda^2\|\mathbf{a}\|_2^2 - b\lambda = \lambda - \tfrac52\lambda^2 \quad (\lambda \ge 0)$$

<!--en:742ac6eb-->
- $q'(\lambda) = 1 - 5\lambda = 0$ 으로 놓으면 $\lambda^\star = \tfrac15$, $d^\star = p^\star = \tfrac{1}{10}$, 주 최적점 $\mathbf{x}^\star = -\lambda^\star\mathbf{a} = (-0.2, -0.4)$ 를 얻는다.

<!--en:f59a4c1d-->
::: {.slide title="로그-합-지수와 음의 섀넌 엔트로피"}

<!--en:d2ab5ffe-4-->
[볼록 켤레]{.kicker}

<!--en:c9be4cad-->
$\mathrm{lse}(\mathbf{x}) = \log\sum_{i=1}^n e^{x_i}$ 의 Fenchel 켤레는 확률 심플렉스 $\Delta$ 위의 음의 섀넌 엔트로피이다:

<!--en:fd0dbf9d-->
- **이중 켤레 변분 법칙($\mathrm{lse}^{**} = \mathrm{lse}$):** $\mathrm{lse}(\mathbf{x}) = \max_{\mathbf{p} \in \Delta}(\mathbf{p}^\top\mathbf{x} + H(\mathbf{p}))$ 이며 $\mathbf{p}^\star = \mathrm{softmax}(\mathbf{x})$ 에서 유일하게 달성된다.

<!--en:8ef88646-->
::: {.slide title="서포트 벡터 머신(SVM) 쌍대 유도"}

<!--en:158c57bf-->
[쌍대 풀이: SVM]{.kicker}

<!--en:f2f8fe4e-->
$y_i \in \{\pm 1\}$ 인 선형 분리 가능 데이터 $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$ 에서 하드 마진 SVM은 볼록 이차 계획 문제를 풀어 기하학적 마진 $2/\|\mathbf{w}\|_2$ 을 최대화한다:

<!--en:57672f7c-->
- **라그랑주 함수 구성 및 최소화($\alpha_i \ge 0$):**
  $$\mathcal{L}(\mathbf{w}, b, \boldsymbol{\alpha}) = \tfrac12\|\mathbf{w}\|_2^2 + \sum_{i=1}^n \alpha_i\big(1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)\big)$$
  1. **$b$ 에 대한 최소화:** $\partial_b\mathcal{L} = -\sum_{i=1}^n \alpha_i y_i = 0$ (그렇지 않으면 $\inf_b \mathcal{L} = -\infty$).
  2. **$\mathbf{w}$ 에 대한 최소화:** $\nabla_{\mathbf{w}}\mathcal{L} = \mathbf{w} - \sum_{i=1}^n \alpha_i y_i \mathbf{x}_i = \mathbf{0} \implies \mathbf{w}^\star = \sum_{i=1}^n \alpha_i^\star y_i \mathbf{x}_i$.

<!--en:c1d32d3d-->
::: {.slide title="서포트 벡터와 커널 트릭"}

<!--en:158c57bf-2-->
[쌍대 풀이: SVM]{.kicker}

<!--en:3b063b7b-->
$\mathbf{w}^\star = \sum_i \alpha_i^\star y_i \mathbf{x}_i$ 와 $\sum_i \alpha_i y_i = 0$ 을 $\mathcal{L}$ 에 대입하면 **SVM 쌍대**를 얻는다:

<!--en:3d50d0bf-->
- **서포트 벡터 희소성:** 상보적 여유성에 의해 마진 $y_i(\mathbf{w}^{\star\top}\mathbf{x}_i + b^\star) = 1$ 위의 활성 점들에서만 $\alpha_i^\star > 0$ 이다.

<!--en:f780dc02-->
- **커널 트릭:** 훈련과 예측이 오로지 내적 $\mathbf{x}_i^\top\mathbf{x}_j \mapsto k(\mathbf{x}_i, \mathbf{x}_j)$ 을 통해서만 $\mathbf{x}_i$ 에 의존한다.

<!--en:3207b5fb-->
::: {.slide title="사영 경사 상승법을 통한 SVM 쌍대 풀이"}

<!--en:158c57bf-3-->
[쌍대 풀이: SVM]{.kicker}

<!--en:0ed65246-->
$\tilde{\mathbf{x}}_i = (\mathbf{x}_i, 1)$ 과 함께 오프셋 $b$ 를 $\tilde{\mathbf{w}} = (\mathbf{w}, b)$ 안으로 접어 넣으면 쌍대가 비음수 사분면 위의 $\max_{\boldsymbol{\alpha} \succeq \mathbf{0}}\big(\mathbf{1}^\top\boldsymbol{\alpha} - \tfrac12\boldsymbol{\alpha}^\top\mathbf{Q}\boldsymbol{\alpha}\big)$ 로 바뀌어 사영 경사 상승법으로 풀린다:

<!--en:b00c4e70-->
- 양수 승수 $4$ 개 모두 마진 $1.0000$ 에 자리 잡고 간격 $10^{-16}$ 으로 $p^\star = d^\star = 41/98 \approx 0.418367$ 이다.

<!--en:c10b61ee-->
::: {.slide title="채널 간 물 채우기 전력 할당"}

<!--en:bc8a5ac0-->
[쌍대 풀이: 물 채우기]{.kicker}

<!--en:c11bcb6d-->
총 섀넌 용량을 최대화하도록 잡음 바닥이 $N_i > 0$ 인 $n$ 개 채널에 총 전력 $P > 0$ 을 나누어 배분하자:

<!--en:c63d1530-->
- **KKT 정류성:** $\sum_i P_i = P$ 에 승수 $\nu$ 를, $-P_i \le 0$ 에 $\lambda_i \ge 0$($\lambda_i P_i = 0$)을 두면 정류성은 $\frac{1}{N_i + P_i} = \nu - \lambda_i$ 를 요구한다.

<!--en:d9cce500-->
- **균일 수위 $\theta = 1/\nu^\star$:** 활성 채널들은 $\theta$ 까지 차오르며($P_i^\star = \max(\theta - N_i,\, 0)$), $\theta$ 는 다음을 푼다:
  $$\sum_{i=1}^n \max(\theta - N_i,\, 0) = P$$

<!--en:142662f4-->
::: {.slide title="물 채우기와 그림자 가격 검증"}

<!--en:bc8a5ac0-2-->
[쌍대 풀이: 물 채우기]{.kicker}

<!--en:325c41bb-->
잡음 바닥 $\mathbf{N} = (0.1, 0.4, 0.8, 1.6, 2.5)$ 와 총 예산 $P = 3.0$ 에서 이분법이 수위 $\theta$ 를 찾고 라그랑주 승수 $\nu^\star = 1/\theta$ 가 한계 용량 $\mathrm{d}U^\star / \mathrm{d}P$ 와 같음을 검증한다:

<!--en:3292990f-->
- 가장 조용한 세 채널은 $N_i + P_i^\star = \theta = 1.433333$ 까지 차오르고 시끄러운 두 채널($N_i > \theta$)은 마른 채 남으며($P_4^\star = P_5^\star = 0$), $\nu^\star = 1/\theta = 0.697674$ 는 여섯 자리까지 $\mathrm{d}U^\star/\mathrm{d}P$ 와 일치한다.

<!--en:23951907-->
::: {.slide title="강쌍대성이 실패할 때: 명시적 쌍대성 간격"}

<!--en:87f9b99b-->
[비볼록 쌍대성]{.kicker}

<!--en:70c8d4fc-->
강쌍대성에 볼록성이 필요한 이유를 보기 위해 $g(x) = x - \tfrac12 \le 0$ 조건 아래 $\mathcal{D} = [0, 1]$ 위에서 *오목* 목적 함수 $f(x) = -x^2$ 을 최소화하자($p^\star = f(\tfrac12) = -\tfrac14$):

<!--en:e61145f4-->
- $x = 1/4$ 이 엄격 실행 가능($g(1/4) = -1/4 < 0$)함에도 비볼록성이 엄격한 쌍대성 간격 $p^\star - d^\star = 1/4$ 을 남긴다.

<!--en:72a18dda-->
::: {.slide title="개념 점검: 쌍대 하한, 가격 및 수위"}

<!--en:26a317d8-->
[개념 점검]{.kicker}

<!--en:aad51b96-->
쌍대 인증서, 그림자 가격, 물 채우기에 대한 이해도를 점검해 보자:

<!--en:24bd50c0-->
1. 원판 클리핑 문제($p^\star = 8$)에서 솔버가 $f(\mathbf{x}) = 8.01$ 인 실행 가능 점에서 멈추었다. $\lambda^\star = 4$ 를 찾지 않고도 최적화되지 않은 승수 $\lambda = 3$($q(3) = 7.875$)은 어떤 아최적성 상한을 보증하는가?

<!--en:fa0e6d78-->
2. 단위 원판($\tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$)으로 $(3, 4)$ 를 클리핑하는 문제는 $p^\star(0) = 8$ 과 최적 승수 $\lambda^\star = 4$ 를 갖는다. 제약을 $u = \tfrac12$(원판을 반지름 $r = \sqrt{2}$ 로 확장)만큼 완화하면 그림자 가격은 $p^\star(\tfrac12)$ 에 대해 어떤 하한을 보장하며 이는 참값 $p^\star(\tfrac12)$ 와 어떻게 비교되는가?

<!--en:4a34f4e3-->
3. 잡음 바닥 $(0.1, 0.4, 0.8, 1.6, 2.5)$ 인 물 채우기에서 $P = 3$ 에 대한 정확한 수위 $\theta = 1.433333$ 을 손으로 어떻게 계산했는가?

<!--en:e41de942-->
**정답:** **(1)** 약쌍대성이 $p^\star \ge q(3) = 7.875$ 를 보장하므로 즉시 $f(\mathbf{x}) - p^\star \le 8.01 - 7.875 = \mathbf{0.135}$ 임이 보증된다. **(2)** 전역 민감도 하한은 $p^\star(\tfrac12) \ge p^\star(0) - \lambda^\star u = 8 - 4(\tfrac12) = \mathbf{6.00}$ 을 보장한다. 정확한 새 최적값은 $\tfrac12(5 - \sqrt{2})^2 \approx \mathbf{6.43} > 6.00$ 이다. **(3)** 가장 조용한 $3$ 개 채널이 활성이라 추측하면 $\sum_{i=1}^3(\theta - N_i) = 3\theta - (0.1 + 0.4 + 0.8) = 3 \implies 3\theta = 4.3 \implies \theta = \mathbf{4.3/3 \approx 1.4333}$ 이며 $0.8 < 1.4333 < 1.6$ 이므로 일관된다.

<!--en:2c677b90-->
::: {.slide title="요약: 라그랑주 쌍대성과 켤레"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:ac4e390e-->
| 개념 / 정리 | 수학적 진술 | 필요 가정 | 실전적 의의 |

<!--en:3f9e48a0-->
| **라그랑주 쌍대 $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$** | $\inf_{\mathbf{x} \in \mathcal{D}}\big(f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})\big)$ | 없음 | 비볼록 주 문제에서도 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 에 대해 항상 오목 |

<!--en:8503bd9b-->
| **약쌍대성** | $d^\star = \sup_{\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu}} q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^\star$ | 없음 | 임의의 쌍대 실행 가능 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 가 $p^\star$ 의 하한을 보증 |

<!--en:32eadba3-->
| **강쌍대성(Slater)** | $d^\star = p^\star$ 및 $\mathcal{L}$ 의 안장점 | 볼록 주 문제 + 엄격 내부점 $\bar{\mathbf{x}}$ | 쌍대성 간격 0; KKT 조건이 필요충분조건 |

<!--en:f2c8c8ba-->
| **그림자 가격** | $p^\star(\mathbf{u}, \mathbf{v}) \ge p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u} - \boldsymbol{\nu}^{\star\top}\mathbf{v}$ | 강쌍대성($d^\star = p^\star$) | $\lambda_i^\star = -\partial p^\star/\partial u_i$; 가중치 감쇠를 노름 예산과 일치시킴 |

<!--en:25c79312-->
| **Fenchel 켤레 $f^*(\mathbf{y})$** | $\sup_{\mathbf{x}}(\mathbf{y}^\top\mathbf{x} - f(\mathbf{x}))$; $\mathbf{y}^\top\mathbf{x} \le f(\mathbf{x}) + f^*(\mathbf{y})$ | 고유 닫힌 볼록이면 $f^{**} = f$ | 선형 제약 쌍대는 $-f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$; $\mathrm{lse}^* = -H$ |
