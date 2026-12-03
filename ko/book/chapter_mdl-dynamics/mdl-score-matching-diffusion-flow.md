<!--en:db139de8-->
# 스코어 매칭과 확산 모델

<!--en:9cebfb25-->
가우스 잡음을 데이터로 바꾸는 방법은 이미 알고 있습니다. 역시간 SDE나 확률 흐름 ODE를 적분하면 됩니다. 다만 두 방법 모두 그 대가로 한 가지를 요구합니다. 방문하는 모든 점에서 잡음이 섞인 데이터의 스코어 $\nabla\log p_t$ 를 알려 달라는 것입니다. 앞 절의 2모드 혼합 분포에서는 공식이 이를 공급해 주었지만 실제 이미지에는 표본만 있을 뿐 공식이 없습니다. 이 절에서는 이미지 훈련 세트를 대신해 그 혼합 분포에서 뽑은 4,096개의 추출을 표본으로 삼습니다. 단 한 점에서도 직접 값을 평가할 수 없는 벡터장을 학습해야 합니다.

<!--en:fe14b46a-->
최대가능도로 밀도를 적합한 뒤 미분하는 방법은 도움이 되지 않습니다. 신경망 출력의 지수 함수로 정의한 유연한 밀도에는 공간 전체에 대한 적분인 정규화 상수가 필요하기 때문입니다. 2005년 아포 휘베리넨(Aapo Hyvärinen)은 스코어에는 정규화 상수가 필요 없으며 부분적분 한 번이면 목적 함수에서 미지의 데이터 스코어가 사라진다는 사실을 발견했습니다 :cite:`Hyvarinen.2005`. 파스칼 뱅상(Pascal Vincent)은 그보다 더 단순한 사실을 간파했습니다 :cite:`Vincent.2011`. 잡음이 섞인 데이터의 스코어는 잡음 섞인 한 점을 만들어 냈을 법한 깨끗한 점들에 대해 다시 깨끗한 점을 가리키는 방향을 평균 낸 값입니다. 그 방향은 모든 훈련 쌍마다 정확히 알려져 있으므로 통상적인 최소제곱법만으로 표본에서 스코어를 바로 학습할 수 있습니다.

<!--en:70b63969-->
확산 모델이 바로 이 방식으로 훈련됩니다. "방금 더한 잡음을 예측하라"는 표준 손실은 특정 가중치를 준 바로 이 회귀 문제입니다. 가장 널리 쓰이는 두 샘플러인 DDPM과 DDIM 역시 새로운 방정식을 들여오지 않으며 이미 살펴본 방정식들을 각각 이산화한 것에 불과합니다. 혼합 분포 실험에 앞서 1차원 가우스 분포로 각 주장을 손으로 직접 확인할 수 있는 숫자로 바꾸어 점검하겠습니다.

<!--en:685ac24e-->
이 절에서는 신경망을 훈련하지 않습니다. 정확히 풀 수 있을 만큼 작은 모델로 단일 잡음 수준에서 최소제곱법으로 스코어를 학습합니다. 이어서 측정되는 모든 오차가 순전히 샘플러 자신의 오차가 되도록 혼합 분포의 정확한 스코어 위에서 샘플러들을 분석합니다. 먼저 단일 잡음 수준에서 분석해 그것만으로는 부족함을 확인한 뒤 모든 잡음 수준을 한꺼번에 다룹니다. 절 끝 무렵에 단 한 번, 모든 수준에서 최소제곱법으로 적합한 스코어들 위에서 샘플러를 실행합니다. 신경망과 그 오차는 :numref:`chap_diffusion` 의 몫이며, 그 장은 이 절의 세 가지 결과—Vincent 정리, DDPM과 :numref:`sec_mdl-sdes` 분산 보존 SDE의 동일시, 그리고 DDIM과 오일러 기법의 동일시—위에 세워집니다. Hyvärinen 항등식의 증명과 가이던스 소절은 처음 읽을 때 건너뛰어도 좋습니다.

<!--en:10879995-->
## 스코어 학습하기

<!--en:dfd823bd-->
데이터의 스코어를 근사하는 벡터장 $\mathbf{s}_{\boldsymbol{\theta}}$(실전에서는 입력 $d$ 개, 출력 $d$ 개인 신경망)를 원하며 할 수 있는 일은 표본 추출뿐입니다. 첫 과제는 모델과 참 벡터장을 비교하면서도 표본만으로 평가할 수 있는 목적 함수를 세우는 일입니다.

<!--en:b73880d9-->
### 정규화 상수 없는 목적 함수

<!--en:401c0cfd-->
신경망으로 밀도를 가장 유연하게 정의하는 방법은 에너지를 통하는 것입니다. *에너지 기반 모델*(energy-based model)은 신경망 $E_{\boldsymbol{\theta}}$ 와 정규화 상수 $Z_{\boldsymbol{\theta}} = \int e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\, d\mathbf{x}$ 에 대해 $p_{\boldsymbol{\theta}}(\mathbf{x}) = e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}/Z_{\boldsymbol{\theta}}$ 로 정의됩니다 :cite:`LeCun.Chopra.Hadsell.ea.2006`. 최대가능도 학습에는 $\boldsymbol{\theta}$ 를 업데이트할 때마다 바뀌는 $d$ 차원 적분 $\nabla_{\boldsymbol{\theta}} \log Z_{\boldsymbol{\theta}}$ 가 필요합니다. 반면 $\mathbf{x}$ 에 대한 스코어는 이를 전혀 보지 않습니다. $Z_{\boldsymbol{\theta}}$ 가 $\mathbf{x}$ 에 대해 상수이므로 $\nabla_{\mathbf{x}} \log p_{\boldsymbol{\theta}} = -\nabla_{\mathbf{x}} E_{\boldsymbol{\theta}}$ 이기 때문입니다.

<!--en:f0c1265e-->
그래서 밀도 대신 벡터장을 직접 비교합니다. 데이터 스코어 $\nabla\log p$ 에 대해 **명시적 스코어 매칭**(explicit score-matching) 목적 함수는 데이터가 놓인 위치에 따라 가중치를 준 두 벡터장 사이의 평균 제곱 거리입니다:

<!--en:04c6cab0-->
데이터가 질량을 갖는 모든 곳에서 모델 벡터장이 데이터 스코어와 일치할 때 그리고 그때만 0이 됩니다. $\mathbf{s}_{\boldsymbol{\theta}}$ 가 어떤 밀도 $q$ 의 스코어일 때는 :numref:`sec_mdl-fisher-divergence` 의 피셔 발산(거기서 그러한 발산이 볼 수 있는 것과 볼 수 없는 것도 함께 다루었습니다)이 됩니다. 여기서는 출력이 $d$ 개인 신경망이 굳이 어떤 함수의 그레이디언트일 필요가 없으므로 $\mathbf{s}_{\boldsymbol{\theta}}$ 로 임의의 벡터장을 허용합니다. 목적 함수에서 정규화 상수는 사라졌지만 여전히 알 수 없는 유일한 벡터장 $\nabla \log p$ 가 들어 있습니다. Hyvärinen의 부분적분이 이를 제거합니다.

<!--en:8cf629a0-->
**명제 (Hyvärinen 항등식).** *$p$ 가 매끄러운 양수 밀도이고 $\mathbf{s}_{\boldsymbol{\theta}}$ 가 매끄러운 벡터장이며 $\|\mathbf{x}\| \to \infty$ 일 때 $p(\mathbf{x})\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \to \mathbf{0}$ 이고 아래의 모든 기댓값이 유한하다고 하자. 그러면*

<!--en:65751b4b-->
*이며, 여기서 $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \sum_i \partial s_i / \partial x_i$ 는 발산이고 $C = \tfrac12\mathbb{E}_p\|\nabla\log p\|^2$ 은 $\boldsymbol{\theta}$ 에 의존하지 않는다.*

<!--en:cf5f4716-->
**증명.** :eqref:`eq_mdl-esm-objective` 의 제곱을 전개합시다. 항 $\tfrac12 \mathbb{E}\|\nabla \log p\|^2$ 은 상수 $C$ 이고 항 $\tfrac12 \mathbb{E}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2$ 은 :eqref:`eq_mdl-hyvarinen` 에 그대로 남으므로 교차항만 변환하면 됩니다. 1차원에서,

<!--en:e5c63501-->
경계항 $\left[ s_{\boldsymbol{\theta}} \, p \right]_{-\infty}^{\infty} = 0$ 을 써서 부분적분하면 $+\int s_{\boldsymbol{\theta}}'(x)\, p(x)\, dx = \mathbb{E}_p[s_{\boldsymbol{\theta}}']$ 만 남습니다. 도함수가 미지의 밀도에서 모델 쪽으로 옮겨 간 :numref:`sec_mdl-stein-discrepancy` 의 스타인 항등식 $\mathbb{E}_p[s_{\boldsymbol{\theta}}' + s_{\boldsymbol{\theta}}\, (\log p)'] = 0$ 그대로입니다. $d$ 차원에서는 각 좌표 $i$ 마다 $s_{\boldsymbol{\theta}}$ 자리에 $s_i$, $p'$ 자리에 $\partial_i p$ 를 놓고 $x_i$ 에 대해 먼저 적분하여 같은 단계를 적용합니다(적분 가능성 가정 아래 푸비니 정리가 이를 정당화합니다). $i$ 에 대해 합산하면 교차항이 $\mathbb{E}_p[\sum_i \partial_i s_i] = \mathbb{E}_p[\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}]$ 가 됩니다. $\blacksquare$

<!--en:72ae5495-->
:eqref:`eq_mdl-hyvarinen` 우변의 모든 항은 주어진 모델에서 직접 평가할 수 있는 양의 $p$ 아래 기댓값이므로 $Z_{\boldsymbol{\theta}}$ 도 $\nabla \log p$ 도 없이 표본 평균만으로 추정됩니다. 이 우변을 **암묵적 스코어 매칭**(implicit score matching)이라 부릅니다.

<!--en:2ca6f65d-->
가우스 분포 하나로 항등식이 작동함을 바로 확인할 수 있습니다. 스코어가 $-x/v$ 인 데이터 $x \sim \mathcal{N}(0, v)$ 와 단일 매개변수 모델 $s_w(x) = -x/w$ 를 택합시다. 그러면 $\tfrac12 s_w^2 + s_w' = x^2/(2w^2) - 1/w$ 이므로 암묵적 목적 함수는 $J(w) = v/(2w^2) - 1/w$ 입니다. 도함수 $-v/w^3 + 1/w^2$ 은 $w = v$ 에서 0이 되어, 데이터 스코어는 구경조차 하지 않고도 정확한 분산을 찾아냅니다. 상수까지 정확히 맞아떨어집니다. 최솟값에서 $J(v) = -1/(2v)$ 이고 $C = \tfrac12\mathbb{E}[x^2/v^2] = 1/(2v)$ 이므로 모델이 데이터와 일치할 때 명시적 목적 함수가 마땅히 그래야 하듯 $J(v) + C = 0$ 이 됩니다.

<!--en:6d182166-->
실전에서 기댓값은 표본 평균으로 바뀝니다. $J$ 속의 $v$ 를 $\mathcal{N}(0, 2)$ 에서 뽑은 10,000개 추출의 $x^2$ 표본 평균으로 대체하고 $w$ 격자 위에서 최소화해 봅시다. 최소화점은 곧 그 표본 평균이며 표준 오차가 $v\sqrt{2/10^4} \approx 0.03$ 이므로 $2$ 에서 수백분의 몇 안팎의 값이 나와야 합니다.

<!--en:cad539c3-->
예측 그대로입니다. :eqref:`eq_mdl-hyvarinen` 의 두 항은 서로 반대 방향으로 당기며 가우스 예제가 그 원리를 보여 줍니다. 발산 항 $-1/w$ 은 표본 위치에서 안쪽을 가리키는 벡터장, 곧 데이터가 있는 곳의 흡수점을 보상하며 가파를수록 더 크게 보상합니다. 반면 제곱 노름 $x^2/(2w^2)$ 은 벡터장이 한없이 커지는 것을 막아주어 정확히 참 분산에서 균형이 잡힙니다.

<!--en:5c2dacbc-->
암묵적 스코어 매칭에는 두 가지 한계가 있습니다. 첫째, 증명은 경계항이 사라질 것을 요구합니다. 유계 구간 위의 데이터에서는 경계항이 사라지지 않아 암묵적 목적 함수가 엉뚱한 벡터장을 고릅니다. 둘째는 계산 비용입니다. 발산은 야코비 행렬의 대각합 $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \operatorname{tr}\, (\partial \mathbf{s}_{\boldsymbol{\theta}} / \partial \mathbf{x})$ 입니다. 정확히 계산하려면 야코비 행렬의 행마다 역모드 패스 한 번씩 총 $d$ 번의 패스가 필요한데 이미지에서 $d$ 는 수백만에 달합니다. Hutchinson 추정량(:numref:`sec_mdl-continuous-normalizing-flows`)은 무작위 방향당 벡터–야코비 곱 한 번으로 대각합을 대체하지만 분산을 보탭니다. 디노이징 스코어 매칭은 아예 대각합 자체를 피합니다.

<!--en:18db6ce8-->
### 디노이징 스코어 매칭

<!--en:79f92d90-->
대각합이 없는 목적 함수를 원하며, 동시에 데이터 위뿐 아니라 데이터 근처의 점들까지 포함해 샘플러가 스코어를 필요로 할 곳에서 스코어를 얻고 싶습니다. *잡음이 섞인* 데이터의 스코어를 매칭하면 두 요구가 한꺼번에 충족됩니다. 각 표본을 스케일 $\sigma$ 인 가우스 잡음으로 섭동시킵시다:

<!--en:8659b431-->
잡음 섞인 주변 분포 $p_\sigma(\tilde{\mathbf{x}}) = \int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})\, p(\mathbf{x})\, d\mathbf{x}$ 는 가우스로 흐릿하게 번진 데이터 밀도이며 $\sigma$ 가 줄어들수록 $p$ 에 다가갑니다. 그 주변 스코어 역시 데이터 스코어만큼이나 미지이지만, *조건부* 분포의 스코어는 가우스 밀도의 로그로부터 바로 구해집니다:

<!--en:03b7c231-->
이 벡터는 잡음 섞인 관측점에서 그것을 만들어 낸 깨끗한 표본 쪽을 되짚어 가리키며 생성한 모든 쌍마다 값을 알고 있습니다. **디노이징 스코어 매칭**(denoising score matching, DSM)은 이를 회귀 타깃으로 삼습니다:

<!--en:dbdca5c0-->
이 손실은 신경망이 볼 수 없는 깨끗한 점을 향한 방향을 오직 잡음 섞인 점만 보고 예측하도록 요구합니다. 타깃은 깨끗한 점에 의존하는 반면 얻고자 하는 주변 스코어는 잡음 섞인 점에만 의존합니다. 최소제곱법은 타깃의 조건부 평균을 적합하므로 두 대상을 하나로 이어 줍니다. 다음 보조정리가 그 사실을 진술합니다. 초등적인 정리이지만 이 절과 다음 절 모두 이 보조정리 위에 서 있습니다(다음 절에서는 속도에 이를 적용합니다).

<!--en:fa16efec-->
**보조정리 (조건부 평균으로의 회귀).** *$(X, Y)$ 가 $\mathbb{E}\|Y\|^2 < \infty$ 인 결합 확률변수이고 $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$ 라 하자. 그러면 $\mathbb{E}\|\mathbf{v}(X)\|^2 < \infty$ 인 모든 가측 함수 $\mathbf{v}$ 에 대해,*

<!--en:ce9cbddd-->
*둘째 항에는 $\mathbf{v}$ 가 들어 있지 않다. 즉 잡음 섞인 타깃 $Y$ 에 대해 최소제곱 손실을 최소화하는 문제는 가산 상수 차이를 제외하면 조건부 평균 $\mathbf{m}(X)$ 에 대해 최소화하는 문제와 똑같다.*

<!--en:5886cf1f-->
**증명.** $\pm\mathbf{m}(X)$ 를 끼워 넣고 전개합시다. 교차항은 $2\, \mathbb{E}\left[ (\mathbf{v}(X) - \mathbf{m}(X))^\top (\mathbf{m}(X) - Y) \right]$ 입니다. 탑 법칙 $\mathbb{E}[Z] = \mathbb{E}[\mathbb{E}[Z \mid X]]$ (:numref:`sec_mdl-joint-distributions`)에 의해 $X$ 를 고정한 채 $Y$ 에 대해 먼저 평균 낼 수 있으며 $\mathbb{E}[\mathbf{m}(X) - Y \mid X] = \mathbf{0}$ 이므로 교차항이 사라집니다. $\blacksquare$

<!--en:78250d33-->
**명제 (Vincent 정리).** *잡음 커널 $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$ 가 $\tilde{\mathbf{x}}$ 에 대해 미분 가능하고 그레이디언트와 $\mathbf{x}$ 적분의 순서를 바꿀 수 있으며(가우스 커널에서는 둘 다 성립), DSM 타깃과 $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})$ 의 이차 모멘트가 유한하다고 하자. 그러면*

<!--en:b4fc0540-->
*이며 $C$ 는 $\boldsymbol{\theta}$ 와 무관하다. 우변은 $p_\sigma$ 에 대한 명시적 목적 함수(:eqref:`eq_mdl-esm-objective` 참조)이므로 잡음 섞인 데이터 위에서 디노이징 스코어 매칭과 명시적 스코어 매칭은 동일한 최소화점과 동일한 그레이디언트를 갖는다.*

<!--en:14934b7c-->
**증명.** $X = \tilde{\mathbf{x}}$ 와 $Y = \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$ 에 위 보조정리를 적용합시다. 남은 일은 $Y$ 의 조건부 평균을 규명하는 것뿐이며 바로 그 규명이 정리의 알맹이입니다. *주변 스코어는 조건부 스코어들의 사후 평균이다*. 베이즈 정리로 사후 분포 $p(\mathbf{x} \mid \tilde{\mathbf{x}})$ 를 적고 그레이디언트와 적분의 순서를 바꾸면:

<!--en:54573144-->
증명은 미분 가능성 외에는 가우스 분포의 어떤 성질도 쓰지 않았고 데이터 분포에도 아무 가정을 두지 않았습니다. 유한 훈련 세트에서는 적분이 합으로 바뀌며 정리는 흐릿하게 번진 훈련 세트의 스코어를 그대로 돌려줍니다. 여기에는 정신이 번쩍 드는 귀결이 하나 따릅니다. 모든 잡음 수준에서 이론적 최솟값에 도달한 신경망과 그 스코어를 오차 없이 따라가는 샘플러가 있다면 훈련 점들만 그대로 되돌려 줄 뿐 새로운 표본은 단 하나도 만들지 못합니다(:exref:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor` 에서 $\sigma\to0$ 극한을 확인합니다). 즉 새로운 표본을 생성하는 모델은 목적 함수 덕분이 아니라 최솟값 직전에 멈춘 회귀 덕분에 일반화하는 것이며, 언제 그렇게 되는지에 관해 알려진 사실들은 :numref:`sec_diffusion-further-reading` 에 정리되어 있습니다. 가우스 잡음을 택하는 까닭은 조건부 스코어(:eqref:`eq_mdl-dsm-target` 참조)가 잡음 자체에 $-1/\sigma$ 을 곱한 값이기 때문입니다. 따라서 스코어를 예측하는 일과 잡음 $\boldsymbol{\epsilon}$ 을 예측하는 일은 같은 과제이며, 잡음을 예측하는 신경망 $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ 가 스코어 모델 $\mathbf{s}_{\boldsymbol{\theta}} = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}/\sigma$ 를 정의합니다. 확산 모델은 바로 이 *잡음 예측*(noise-prediction) 형태를 사용합니다.

<!--en:ada92ade-->
**예제: 가우스 분포.** 다시 수준 $\sigma$ 로 잡음을 섞은 데이터 $x \sim \mathcal{N}(0, v)$ 를 택합시다. 잡음 섞인 주변 분포는 스코어가 $-\tilde x/(v + \sigma^2)$ 인 $p_\sigma = \mathcal{N}(0, v + \sigma^2)$ 이며, 두 가우스 분포의 베이즈 정리가 깨끗한 점의 사후 분포를 줍니다:

<!--en:c8653e1f-->
잡음 섞인 점을 데이터 평균 쪽으로 수축시킨 값이며 산포는 $\tilde x$ 에 의존하지 않습니다. 이 소절의 모든 주장이 명시적인 수식이 됩니다. 타깃 $Y = (x - \tilde x)/\sigma^2$ 의 조건부 평균은 $\big(\tfrac{v}{v + \sigma^2} - 1\big)\tilde x/\sigma^2 = -\tilde x/(v + \sigma^2)$ 로 Vincent 정리가 말한 그대로 주변 스코어입니다. 달성 가능한 최소 평균 제곱 오차, 곧 :eqref:`eq_mdl-regression-lemma` 의 둘째 항은 타깃의 사후 분산 $\textrm{Var}(x \mid \tilde x)/\sigma^4 = \tfrac{1}{\sigma^2} - \tfrac{1}{v + \sigma^2}$ 입니다. $v = 1$, $\sigma = 0.5$ 이면 바닥선(floor)은 $4 - 0.8 = 3.2$ 이고 깨끗한 점의 사후 평균은 $0.8\,\tilde x$ 입니다. 100,000개 쌍 위의 몬테카를로 실행으로 두 숫자를 확인해 봅시다.

<!--en:684af425-->
최적 회귀 함수의 타깃 평균 제곱 오차는 $0$ 이 아니라 $3.2$ 입니다. 수많은 깨끗한 점이 하나의 잡음 섞인 점을 설명할 수 있고 회귀는 오직 그 평균만 돌려줄 수 있기 때문입니다. 여기서 손실 $3.2$ 는 완벽한 적합이며 손실 0은 불가능합니다. 기울기 $0.80$ 은 수축 계수 $v/(v+\sigma^2)$ 이며 두 관찰 모두 가우스 분포에만 국한된 성질이 아닙니다.

<!--en:5d6882e7-->
이 기울기는 로빈스(Robbins)가 발표하며 트위디(Tweedie)의 공로로 돌린 *Tweedie 공식*의 한 사례입니다 :cite:`Robbins.1956,Efron.2011`. Vincent 항등식 $\mathbb{E}[(\mathbf{x} - \tilde{\mathbf{x}})/\sigma^2 \mid \tilde{\mathbf{x}}] = \nabla \log p_\sigma(\tilde{\mathbf{x}})$ 을 정리하면 다음을 얻습니다:

<!--en:38b03cfb-->
제곱 오차 아래 최적 디노이저는 잡음 섞인 점을 잡음 섞인 데이터의 스코어 방향으로 크기 $\sigma^2$ 만큼 한 걸음 옮겨 놓습니다(:numref:`fig_mdl-dyn-tweedie`). 가우스 예제에서는 방금 측정한 기울기 그대로 $\tilde x - \sigma^2 \tilde x/(v + \sigma^2) = 0.8\,\tilde x$ 가 됩니다.

<!--en:6628d1c0-->
![$\sigma = 0.5$ 로 잡음을 섞은 혼합 분포 $\tfrac12\mathcal{N}(-2, 0.5^2) + \tfrac12\mathcal{N}(2, 0.5^2)$ 에 대한 Tweedie 공식. 잡음 섞인 관측점 $\tilde{x}$ 가 잡음 밀도 $p_\sigma$ 의 저밀도 골짜기에 놓여 있습니다. 깨끗한 점의 사후 분포는 비대칭 이봉 분포이며 스텝 $\tilde{x} + \sigma^2 \nabla \log p_\sigma(\tilde{x})$ 는 최적 디노이저인 사후 평균 $\hat{x}_0 = \mathbb{E}[x \mid \tilde{x}]$ 위에 정확히 착지합니다.](../img/mdl-dyn-tweedie.svg)

<!--en:d81e5331-->
바닥선 공식 역시 일반적으로 성립합니다. 최적점에서 평균 제곱 오차 $2J_{\mathrm{DSM}}$ 은 타깃의 평균 사후 분산이자 회귀의 *베이즈 위험*(Bayes risk)인 $\mathbb{E}\|Y - \mathbf{m}(X)\|^2$ 과 같습니다. 이를 계산하기 위해 영벡터장 $\mathbf{v} = \mathbf{0}$ 에 보조정리(:eqref:`eq_mdl-regression-lemma` 참조)를 적용하면 $\mathbb{E}\|Y\|^2 = \mathbb{E}\|\mathbf{m}(X)\|^2 + \mathbb{E}\|Y - \mathbf{m}(X)\|^2$ 을 얻습니다. $d$ 차원에서 타깃 $Y = -\boldsymbol{\epsilon}/\sigma$ 는 $\mathbb{E}\|Y\|^2 = d/\sigma^2$ 을 갖고 조건부 평균은 스코어이므로,

<!--en:999664a0-->
가우스 분포에서는 다시 $\tfrac{1}{\sigma^2} - \tfrac{1}{v + \sigma^2}$ 이 됩니다. 실제 관측 손실에는 적합 자체의 오차가 그 위에 얹히므로 0이 아니라 이 바닥선과 비교해야 합니다.

<!--en:1cb8de53-->
바닥선은 아주 작은 잡음 수준에서 무슨 문제가 생기는지도 일러 줍니다. 매끄러운 밀도를 가진 데이터에서 $\sigma \to 0$ 일 때 바닥선은 $d/\sigma^2$ 처럼 치솟습니다. 평균 낸 결과인 스코어의 평균 제곱은 유한하게 머무는데 개별 타깃 $-\boldsymbol{\epsilon}/\sigma$ 만 거대해지는 것입니다. 따라서 작은 단일 잡음 수준에서는 타깃의 대부분이 잡음인 악조건 회귀 문제가 만들어집니다.

<!--en:69becc2c-->
Tweedie 공식은 최적 디노이저가 잡음 섞인 점을 어디로 보내는지 말해 주며, 한 번 더 미분하면 잡음 섞인 점에 따라 그 답이 얼마나 빠르게 변하는지가 나와 잡음 섞인 밀도가 얼마나 날카롭게 굽을 수 있는지에 상한을 씌워 줍니다. 이 상한은 마지막 소절에서 샘플러를 특정 클래스 쪽으로 조향할 때 단 한 번 쓰이지만 사후 분포가 눈앞에 놓인 지금 몇 줄이면 증명됩니다.

<!--en:42709db5-->
**명제 (잡음 섞인 밀도의 곡률).** *임의의 데이터 분포와 임의의 $\sigma > 0$ 에 대해,*

<!--en:586cf582-->
*따라서 $-\nabla^2 \log p_\sigma$ 의 어떤 고윳값도 $1/\sigma^2$ 을 넘지 못한다.*

<!--en:17714a0d-->
**증명.** Tweedie 공식(:eqref:`eq_mdl-tweedie` 참조)에 의해 $\nabla \log p_\sigma(\tilde{\mathbf{x}}) = (\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] - \tilde{\mathbf{x}})/\sigma^2$ 이므로 사후 평균 $\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \int \mathbf{x}\, p(\mathbf{x} \mid \tilde{\mathbf{x}})\, d\mathbf{x}$ 만 미분하면 됩니다. 베이즈 정리에 의해 $\nabla_{\tilde{\mathbf{x}}} \log p(\mathbf{x} \mid \tilde{\mathbf{x}}) = \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) - \nabla \log p_\sigma(\tilde{\mathbf{x}}) = (\mathbf{x} - \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}])/\sigma^2$ 입니다. $\nabla p = p\, \nabla \log p$ 를 써서 적분 기호 아래에서 $\tilde{\mathbf{x}}$ 로 미분하면 사후 평균의 야코비 행렬은 다음과 같습니다:

<!--en:f434c58a-->
$\tilde{\mathbf{x}}$ 의 야코비 행렬 $\mathbf{I}$ 를 빼고 $\sigma^2$ 으로 나누면 :eqref:`eq_mdl-noised-curvature` 의 식이 나옵니다. 공분산 행렬은 양의 준정부호이므로 상한이 성립합니다. $\blacksquare$

<!--en:345fc9f6-->
잡음 섞인 밀도는 자신을 흐릿하게 만든 가우스 잡음보다 더 날카롭게 굽을 수 없습니다. 어떤 봉우리도 그 가우스 커널보다 좁지 않습니다. 가우스 데이터에서 :eqref:`eq_mdl-noised-curvature` 의 우변은 $-\tfrac{1}{\sigma^2} + \tfrac{v}{\sigma^2 (v + \sigma^2)} = -\tfrac{1}{v + \sigma^2}$ 으로 마땅히 $\log \mathcal{N}(0, v + \sigma^2)$ 의 곡률이 됩니다.

<!--en:e4407508-->
### 1차원 최소제곱 스코어 적합

<!--en:a1aa3900-->
가우스 분포는 스코어가 선형이어서 단일 매개변수 모델로도 표현할 수 있었습니다. 과연 잡음 쌍 위의 최소제곱법은 휘어진 비선형 스코어까지 복원해 낼까요? 데이터는 $\sigma = 0.5$ 로 잡음을 섞은 앞 절의 혼합 분포 $p = \tfrac12 \mathcal{N}(-2, 0.5^2) + \tfrac12 \mathcal{N}(2, 0.5^2)$ 입니다. 잡음 주입은 각 성분 분산에 $\sigma^2$ 을 더하므로 $p_\sigma$ 역시 성분 분산이 $0.25 + 0.25 = 0.5$ 인 혼합 분포입니다. :numref:`sec_mdl-score-function` 에서 유도했듯 평균 $\pm\mu$ 와 공통 성분 분산 $v$ 를 갖는 대칭 혼합의 스코어는 $(\mu \tanh(\mu x/v) - x)/v$ 이며 $\mu = 2$, $v = 0.5$ 에서 타깃 곡선은 다음과 같습니다:

<!--en:048cd611-->
각 모드 근방에서는 단일 성분의 선형 스코어 $-(\tilde x \mp 2)/0.5$ 에 가깝고, 두 모드 사이에서는 $\tilde x = -0.45$ 의 약 $-2.9$ 에서 $\tilde x = 0.45$ 의 $+2.9$ 까지 치솟아 골짜기 밖으로 점들을 밀어냅니다.

<!--en:9499493c-->
모델은 신경망이 아니라 고정된 특징 17개($[-4.5, 4.5]$ 에 중심을 둔 폭 $0.6$ 가우스 범프 열여섯 개 더하기 항등 함수 $x$)의 선형 결합입니다. 이렇게 고른 이유는 쌍 $(\tilde x, -\epsilon/\sigma)$ 위에서 DSM 손실(:eqref:`eq_mdl-dsm-loss` 참조)을 적합하는 일이 통상 최소제곱법이 되어 `np.linalg.lstsq`로 정확히 풀리기 때문입니다. 옵티마이저 탓을 할 여지 없이 적합과 참 스코어 사이의 모든 간극이 순수 표본 오차가 됩니다. 잡음 추출은 공짜나 다름없으므로 깨끗한 점 4,096개 각각에 네 번씩 잡음을 섞습니다. 이 16,384개 쌍 위에서 모델을 적합해 해석적 스코어와 비교하고 데이터 바깥 한참 먼 $x = 8$ 에서도 둘을 평가합니다(출력되는 평균 제곱 오차는 회귀 보조정리가 분해하는 $2J_{\mathrm{DSM}}$ 입니다).

<!--en:11ca79b0-->
그림은 회귀가 보는 전부, 곧 모든 $\tilde x$ 마다 수 단위에 걸쳐 위아래로 퍼져 있는 타깃 구름 $-\epsilon/\sigma$ 를 보여 줍니다. 구름 한가운데를 조건부 평균인 $p_\sigma$ 의 스코어가 관통하며 최소제곱 적합이 그 위에 정확히 포개집니다. 출력 숫자들은 회귀 보조정리를 그대로 따릅니다. 구적법으로 계산한 모집단 바닥선(:eqref:`eq_mdl-dsm-floor` 참조) $\tfrac{1}{\sigma^2} - \mathbb{E}_{p_\sigma}(\nabla\log p_\sigma)^2$ 은 $2.11$ 로 곡선 주위 구름의 수직 평균 제곱 산포입니다. 적합과 정확한 스코어 모두 이 바닥선에서 0.1 이내인 평균 제곱 오차를 출력하며 서로는 약 0.01까지 일치합니다(둘 다 쌍 표본 하나에 대한 평균이어서 표본마다 조금씩 움직이므로 꼭 $2.11$ 에 착지할 필요는 없습니다). 적합과 참 스코어를 가르는 값은 보조정리의 첫째 항인 *초과 위험*(excess risk)으로 바닥선의 1% 미만인 약 $0.01$ 에 불과합니다.

<!--en:7fab15e8-->
마지막 숫자가 이 기법의 한계를 드러냅니다. $|\tilde x| \approx 5$ 너머에는 잡음 쌍이 하나도 떨어지지 않으므로 $x = 8$ 에서의 적합값은 기저 함수들이 우연히 외삽한 값일 뿐입니다. 출력값이 정확한 $-12$ 근처일 수도, 터무니없이 멀 수도 있어 실행 한 번만으로는 알 수 없습니다. 따라서 매번 새 데이터와 새 잡음을 뽑아 실험을 스무 번 반복해 봅시다. 단일 표본이 얼마나 흔들리는지 보려고 정확한 스코어의 평균 제곱 오차를 기록하고, 쌍이 풍부한 오른쪽 모드 사면 $x = 1$ 과 쌍이 전무한 $x = 8$ 두 지점에서의 적합값을 기록합니다.

<!--en:b3dc2877-->
스무 번의 추출에 걸쳐 정확한 스코어의 평균 제곱 오차는 $0.03$~$0.05$ 의 표준 편차를 보입니다. 따라서 쌍 표본 하나로는 바닥선을 수백분의 몇 정밀도까지만 알 수 있습니다(:exref:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor` 에서는 단일 표본에서 같은 수치를 구합니다). $x = 1$ 에서 스무 번의 적합은 모두 정확한 스코어 $+2.0$ 에서 약 0.2 이내에 머뭅니다. 반면 $x = 8$ 에서는 수십 단위에 걸쳐 널뛰며 부호조차 양쪽을 오갑니다. 어떤 추출에서는 적합된 스코어가 양수가 되어 데이터 *바깥쪽*을 가리키기까지 합니다. 회귀는 쌍을 구경조차 못 한 영역에 대해 아무 의견이 없으면서도 숫자 하나를 태연히 내놓습니다. 최소제곱법은 오직 쌍이 떨어진 곳에서만 적합을 제어하므로 데이터에서 멀리 떨어진 곳에서 출발한 샘플러는 임의의 벡터장과 마주치게 됩니다.

<!--en:942f660d-->
## 스코어를 이용한 샘플링

<!--en:8428f227-->
앞 절의 샘플러들은 순방향 과정의 모든 잡음 수준에서 스코어를 필요로 합니다. 반면 단일 수준의 스코어만 있거나 $p$ 자체의 정확한 스코어만 있을 때도 순방향 과정 없이 표본을 뽑는 방법이 있습니다. 1908년 유체 속 입자를 힘 더하기 무작위 충격으로 기술한 폴 랑주뱅(Paul Langevin)의 이름을 딴 기법입니다.

<!--en:9c98222f-->
### 랑주뱅 동역학

<!--en:2f47ba16-->
로그 밀도 오르막으로 밀려 올라가면서 동시에 잡음에 이리저리 흔들리는 입자를 떠올려 봅시다. 드리프트는 고밀도 영역으로 입자를 끌어당기고 잡음은 최빈점 하나로 붕괴하지 않게 막아 줍니다. **랑주뱅 동역학**(Langevin dynamics)은 다음 SDE입니다:

<!--en:e3ebc585-->
드리프트가 스코어의 절반이고 잡음이 표준 브라운 운동 $\mathbf{W}$ 인 방정식이며, 핵심 주장은 $p$ 가 바로 이 과정의 정상 분포라는 것입니다.

<!--en:057214b1-->
스코어가 $-x/v$ 인 가우스 분포 $p = \mathcal{N}(0, v)$ 에서는 이미 알고 있는 사실입니다. :eqref:`eq_mdl-langevin` 의 식이 Ornstein–Uhlenbeck 과정 $dX = -\tfrac{X}{2v}\, dt + dW$ 가 되기 때문입니다. OU 과정 $dX = -\theta X\, dt + g\, dW$ 의 정상 분포는 $\mathcal{N}(0, g^2/(2\theta))$ 이고(:numref:`sec_mdl-ornstein-uhlenbeck`), 여기서 $\theta = 1/(2v)$, $g = 1$ 을 넣으면 분산 $v$ 가 나옵니다. 다음 명제가 스코어가 기껏해야 선형으로 성장하는 매끄러운 타깃 분포들로 이를 확장합니다.

<!--en:fb9bc8e8-->
**명제 (정상성).** *$p$ 가 매끄러운 양수 밀도이고 스코어 $\nabla \log p$ 가 국소 립시츠이며 기껏해야 선형으로 성장하여, :eqref:`eq_mdl-langevin` 의 식이 폭발하지 않는 유일한 해를 갖고 포커–플랑크 방정식도 각 초기 밀도마다 유일한 해를 갖는다고 하자. $\mathbf{X}_0 \sim p$ 이면 모든 $t \ge 0$ 에서 $\mathbf{X}_t \sim p$ 이다.*

<!--en:ecb486c2-->
**증명.** 단위 확산을 갖는 SDE $d\mathbf{X} = \mathbf{b}\, dt + d\mathbf{W}$ 에서 $\mathbf{X}_t$ 의 밀도 $q_t$ 는 포커–플랑크 방정식 $\partial_t q = -\nabla \cdot (q\, \mathbf{b}) + \tfrac12 \Delta q$ (:numref:`sec_mdl-fokker-planck`)를 풉니다. $\mathbf{b} = \tfrac12 \nabla \log p$ 와 $q = p$ 를 대입하고 $p\, \nabla \log p = \nabla p$ 를 쓰면:

<!--en:dfd7d3d9-->
따라서 $q_t \equiv p$ 가 초기 밀도 $p$ 에 대한 해가 되며, 유일성이 "$p$ 가 방정식을 푼다"를 "$\mathbf{X}_t$ 의 법칙이 $p$ 이다"로 바꾸어 줍니다. $\blacksquare$

<!--en:d1c0df54-->
잡음이 질량을 사방으로 퍼뜨리는 속도와 정확히 같은 속도로 드리프트가 질량을 로그 밀도 오르막으로 실어 올립니다. 다만 정상성만으로는 다른 곳에서 출발한 연쇄(chain)에 대해 아직 아무 말도 해 주지 못하는데 실제 샘플러는 언제나 다른 곳에서 출발합니다. 다행히 명제의 타깃처럼 매끄러운 양수 밀도이고 스코어가 기껏해야 선형으로 성장할 때는 어떤 시작점에서 출발해도 $\mathbf{X}_t$ 의 법칙이 $p$ 로 수렴합니다 :cite:`Roberts.Tweedie.1996`(증명은 생략). 수렴하는 데 얼마나 오래 걸리는가는 별개의 문제이며 아래 실험에서 직접 잽니다.

<!--en:0a7df5c6-->
표본을 뽑으려면 이산화해야 합니다. 스텝 $h$ 를 쓴 :eqref:`eq_mdl-langevin` 의 오일러–마루야마 스텝이 **랑주뱅 샘플러**(Langevin sampler)입니다:

<!--en:4f35355f-->
정확하든 학습되었든 스코어 $\mathbf{s}$ 하나만 있으면 됩니다. 단, 이산화된 연쇄는 SDE의 정확한 정상성을 그대로 물려받지 못합니다. 가우스 분포에서 스텝은 선형 점화식 $x \leftarrow (1 - \tfrac{h}{2v})\, x + \sqrt{h}\, \xi$ 이며 정상 분산 $V$ 는 $V = (1 - \tfrac{h}{2v})^2 V + h$ 를 만족합니다. 따라서 $V = v/(1 - h/(4v))$ 이어서 샘플러가 분산을 약 $h/4$ 만큼 과대평가합니다(:exref:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity` 에서 측정).

<!--en:eeefe5b4-->
모드가 하나뿐인 가우스 분포는 진짜 난점을 가려 버립니다. 샘플러에 :numref:`sec_mdl-time-reversal` 의 비대칭 혼합 $p = 0.8\, \mathcal{N}(-2, 0.5^2) + 0.2\, \mathcal{N}(2, 0.5^2)$ 을 주고, 잘못되는 모든 일이 순전히 샘플러 탓이 되도록 적합값이 아니라 $p$ 의 정확한 스코어를 넘겨줍시다. $p$ 질량의 5분의 1이 0 오른쪽에 놓이고 가중치와 무관하게 $\mathbb{E}X^2 = 4 + 0.25 = 4.25$ 입니다. 넓은 초기 분포 $\mathcal{N}(0, 3^2)$, 왼쪽 평균, 오른쪽 평균 세 곳에서 각각 연쇄 10,000개를 크기 $h = 0.01$ 로 2,000스텝씩 실행합니다. 출력을 보기 전에 넓은 출발에서 0 오른쪽으로 끝나는 비율과 한 모드에서 출발해 반대쪽 모드로 넘어가는 연쇄가 몇 개나 될지 추측해 보십시오.

<!--en:e796afd2-->
무거운 모드에서 출발한 연쇄 10,000개 중 반대편으로 넘어간 것은 약 이백 개 중 하나꼴입니다. 가벼운 모드에서 출발한 연쇄 중에서도 약 마흔에서 쉰 개 중 하나꼴에 불과합니다. 골짜기에서는 밀도가 극미하고 드리프트가 연쇄가 떠나온 모드로 되돌아가라고 등을 밉니다. 골짜기를 건너려면 한 방향으로 연거푸 터지는 드문 잡음 행운이 필요하며 대기 시간은 $-\log p$ 장벽 높이에 대해 지수적으로 불어납니다.

<!--en:32ceb6e2-->
두 전이 비율이 서로 다른 것은 당연합니다. 평형 상태에서는 왼쪽에서 오른쪽으로 흐르는 질량과 오른쪽에서 왼쪽으로 흐르는 질량이 같아야 하므로 무거운 모드의 4분의 1 질량만 가진 가벼운 모드가 네 배 더 쉽게 연쇄를 내주어야 합니다. 샘플러의 전이 비율 비 자체는 대략 올바르지만 절대적인 크기가 터무니없이 작습니다. 두 상태를 가진 계는 두 전이율의 합 속도로 초기 비율을 잊는데 출력된 두 비율의 합이 실행당 약 $0.03$ 에 그칩니다. 즉 비율 오차가 $e$ 분의 1로 줄어들려면 이 실행 길이의 서른 배가 넘는 $2{,}000/0.03 \approx 67{,}000$ 스텝마다 한 번씩 기다려야 합니다.

<!--en:e2c48d04-->
이 사실을 알고 나면 첫째 줄을 전혀 다르게 읽게 됩니다. 이차 모멘트는 연쇄 10,000개의 표본 오차인 수백분의 몇 이내에서 $4.25$ 와 일치합니다(스텝 크기 편향 $h/4 \approx 0.0025$ 는 그보다 한참 아래입니다). 각 연쇄는 자신이 굴러떨어진 모드 안에서는 평형에 도달했습니다. 그러나 $p$ 질량의 5분의 1만 있는 0 오른쪽에 거의 절반에 달하는 연쇄가 자리 잡았습니다. 대칭 출발점에서 각 연쇄가 자기 쪽 골짜기 사면을 타고 모드로 미끄러져 들어간 뒤 거의 아무도 빠져나오지 못했기 때문입니다. 결과 비율은 $p$ 의 비율이 아니라 출발 분포의 비율입니다(:numref:`sec_diffusion-denoising` 에서는 3모드 위 학습된 스코어로 똑같은 맹목성을 측정합니다).

<!--en:587a7600-->
연쇄가 출발점을 잊는 데 걸리는 시간을 *혼합 시간*(mixing time)이라 부릅니다. 느린 혼합은 SDE 자체의 성질이므로 스텝 크기를 줄여도 치유되지 않으며 스텝 축소는 오직 이산화 편향만 줄여 줄 뿐입니다.

<!--en:9bdd861c-->
### 단일 잡음 수준의 한계

<!--en:2d4b4db7-->
단일 잡음 수준의 스코어는 이제 세 가지 방식으로 실패했습니다. 잡음 쌍이 떨어지지 않은 곳에서는 학습된 스코어가 임의적이었고, 정확한 스코어를 주어도 랑주뱅 동역학은 모드 사이 골짜기를 거의 건너지 못했으며, 표본 비율이 출발 분포의 비율을 그대로 따라가 질량의 5분의 1만 담긴 모드에 거의 절반을 남겼습니다. 세 번째 실패는 샘플러만의 잘못도 아닙니다. 잘 분리된 모드들의 혼합 분포가 질량을 갖는 영역에서는 가중치가 얼마든 스코어가 가장 가까운 모드의 스코어와 거의 같아지기 때문입니다(:numref:`sec_mdl-fisher-divergence`). 즉 낮은 잡음에서는 스코어 자체가 비율 정보를 거의 기록하지 못합니다.

<!--en:9685c48e-->
반면 :numref:`sec_mdl-time-reversal` 의 역방향 샘플러는 똑같이 대칭인 출발점에서 같은 비대칭 혼합을 만나 질량의 5분의 4를 정확히 왼쪽에 돌려놓았습니다. 랑주뱅 동역학에 없는 것, 곧 *모든* 잡음 수준의 스코어를 가졌기 때문입니다. 비율은 두 성분이 아직 겹치면서도 당기는 힘이 이미 달라져 가중치가 입자의 행선지를 가르는 중간 잡음 구간에서 결정되었습니다.

<!--en:f91203c6-->
감소하는 잡음 수준 수열은 세 가지 한계를 한꺼번에 해결합니다. 큰 $\sigma$ 에서는 잡음 섞인 밀도에 골짜기가 없고 잡음 쌍들이 샘플러가 방문하는 영역 전체를 덮습니다. 대칭 혼합에서 성분 분산이 $0.25 + \sigma^2$ 인 $p_\sigma$ 는 성분 표준 편차가 중심에서 각 평균까지의 거리 $2$ 에 닿는 순간, 즉 $\sigma \ge 1.94$ 에서 단봉 분포가 됩니다(앞 절의 :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` 참조; 비대칭 가중치에서는 골짜기가 더 일찍 닫힙니다). $\sigma$ 가 줄어들면 세부 구조가 되살아나며 이미 두 모드에 질량을 알맞게 나누어 놓은 샘플러는 그저 세부 모양만 다듬으면 됩니다.

<!--en:ab960d69-->
*어닐링된 랑주뱅 동역학*(annealed Langevin dynamics) :cite:`song2019generative` 은 각 수준마다 고유한 스코어를 써서 그러한 수열을 따라 샘플러를 차례로 내려보냅니다. :exref:`ex_mdl-score-matching-diffusion-flow-annealing` 에서는 이 방식으로 단일 모드에 갇힌 연쇄들을 풀어 주고 :numref:`sec_diffusion-gaussian-paths` 에서는 비대칭 가중치가 복원됨을 보입니다. 다만 수준들을 일일이 손으로 고르면 두 질문이 남습니다. 간격을 어떻게 띄울 것인가, 그리고 한 수준에서 다음 수준으로 어떻게 넘어갈 것인가? 순방향 확률과정이 두 질문을 단번에 해결합니다. 연속적인 잡음 수준 스펙트럼을 공급하고, 그 시간 역전이 곧 샘플러가 됩니다.

<!--en:56a53d9a-->
## 여러 잡음 수준에 걸친 스코어

<!--en:eeb352c8-->
여기서부터 모델은 잡음 수준을 두 번째 입력으로 받아 다음 소절의 손실로 모든 수준에서 한꺼번에 훈련되는 단일 벡터장 $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ 입니다. 샘플러는 도입부에서 출발했던 두 방법, 곧 :numref:`sec_mdl-time-reversal` 의 역시간 SDE와 :numref:`sec_mdl-probability-flow-ode` 의 확률 흐름 ODE입니다.

<!--en:b561bbb5-->
### 순방향 과정과 잡음 조건부 손실

<!--en:48334e94-->
DSM에는 깨끗한 점이 주어졌을 때 잡음 섞인 점의 조건부 분포가 필요하며 타깃이 명시적으로 적히도록 그 분포가 가우스여야 합니다. :numref:`sec_mdl-ornstein-uhlenbeck` 에서 OU 과정에 대해 보였듯 드리프트가 $\mathbf{x}$ 에 대해 선형이고 잡음 진폭이 $\mathbf{x}$ 에 의존하지 않는 모든 SDE는 가우스 전이 커널을 갖습니다. :numref:`sec_mdl-sdes` 의 두 표준 순방향 과정이 바로 이 부류이며 두 커널을 하나의 식으로 묶어 쓸 수 있습니다:

<!--en:6151b804-->
계수 $\alpha_t$ 는 신호를 줄이고 $\sigma_t$ 는 잡음을 스케일링하며 두 과정은 오직 이 두 숫자에서만 다릅니다.

<!--en:b5a1a6b8-->
* **분산 폭발(VE)** SDE $d\mathbf{X} = \sqrt{\tfrac{d}{dt}\sigma^2(t)}\; d\mathbf{W}$($\sigma^2(t)$ 증가, $\sigma(0) = 0$)는 데이터를 줄이지 않고 잡음만 더합니다: $\alpha_t = 1$, $\sigma_t = \sigma(t)$. 어닐링된 랑주뱅 동역학이 내려오는 잡음 수준 수열의 연속 버전입니다.

<!--en:550938de-->
* **분산 보존(VP)** SDE는 시간 의존 비율을 갖는 Ornstein–Uhlenbeck 과정입니다:

  $$
  d\mathbf{X} = -\tfrac12 \beta(t)\, \mathbf{X}\, dt + \sqrt{\beta(t)}\; d\mathbf{W},
  $$

  여기서 $\alpha_t = e^{-\frac12 \int_0^t \beta(r)\, dr}$ 이고 $\sigma_t^2 = 1 - \alpha_t^2$ 이어서 단위 분산 데이터가 모든 $t$ 에서 단위 분산을 유지합니다(:numref:`sec_mdl-sdes`).

<!--en:dacf9567-->
이 절의 나머지 부분은 VP 과정을 사용하며, VE 과정은 DDIM을 단순하게 만들어 주는 좌표계로 한 번 다시 등장합니다.

<!--en:9328ca53-->
모든 $t$ 에서 커널이 가우스이므로 조건부 스코어는 $-\boldsymbol{\epsilon}/\sigma_t$ 이고 각 수준마다 DSM이 그대로 적용됩니다. 가중치 $w(t) > 0$ 을 두어 수준들에 걸쳐 평균 내면 **잡음 조건부 DSM 손실**(noise-conditional DSM loss)을 얻습니다:

<!--en:6d73fc52-->
여기서 $t$ 는 훈련 구간에서 균등하게 뽑습니다. $(t, \mathbf{x}_0, \boldsymbol{\epsilon})$ 추출 하나가 회귀 쌍 하나가 되며 이 절의 나머지 부분이 바로 이 손실을 씁니다. 이제 살펴볼 가중치 선택은 첫 독해에서는 세부 사항으로 보아도 됩니다.

<!--en:449328d0-->
가중치는 신경망이 무엇을 배우는지가 아니라 어느 수준에 더 공을 들일지를 정합니다. 신경망의 표현력이 충분하다면 임의의 양수 $w$ 에 대해 각 수준에서 Vincent 정리가 성립하므로 모집단 최소화점은 모든 $t$ 에서 $\mathbf{s}(\cdot, t) = \nabla \log p_t$ 입니다. 가중치가 바꾸는 것은 각 수준의 기여 크기입니다. :eqref:`eq_mdl-dsm-floor` 에 의해 수준 $t$ 의 바닥선은 $d/\sigma_t^2 - \mathbb{E}\|\nabla \log p_t\|^2$ 이어서 작은 $\sigma_t$ 에서 $d/\sigma_t^2$ 처럼 치솟으므로, 비가중 손실은 잡음이 가장 적은 수준들에 완전히 지배당합니다.

<!--en:6dc1a85b-->
표준 가중치는 두 가지입니다. 다음 소절의 이산 시간 모델은 이 폭발을 상쇄해 모든 수준이 같은 차수의 손실을 기여하게 만드는 $w(t) = \sigma_t^2$ 을 씁니다.

<!--en:c84501fa-->
순방향 SDE 확산 계수의 제곱인 *가능도 가중치*(likelihood weighting) $w = g^2$ 은 스코어 오차가 가능도를 제어하게 해 주는 가중치입니다. 이 가중치 아래 스코어 제곱 오차를 수준들에 걸쳐 적분하면 $p_T$ 와 샘플러 출발 가우스 분포 사이의 불일치 항을 제외하고 역시간 SDE가 정의하는 모델에 대한 데이터의 KL 발산 상한이 얻어집니다(:exref:`ex_mdl-score-matching-diffusion-flow-likelihood-bound` 참조). 다만 실제로 계산할 수 있는 손실에는 이 오차 위에 바닥선이 얹히는데 가능도 가중치 아래에서는 바닥선이 말썽을 부립니다. VP 과정에서 $g^2 = \beta$ 이므로 가중 바닥선이 $t \to 0$ 일 때 $d/t$ 처럼 커져 $t = 0$ 까지의 적분이 무한대가 됩니다. 그래서 작은 시작 시각 $\varepsilon > 0$ 을 두고 훈련합니다(:exref:`ex_mdl-score-matching-diffusion-flow-weightings` 참조).

<!--en:561f34bf-->
생성에는 새로 보탤 것이 전혀 없습니다. 정확한 스코어 자리에 학습된 벡터장을 넣어 두 샘플러를 그대로 실행합니다. $[0, T]$ 위의 순방향 SDE $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\, dt + g(t)\, d\mathbf{W}$ 에 대해 $p_T$ 를 근사하는 가우스 분포에서 출발하여 $t = T$ 부터 $0$ 까지 역시간 SDE(:numref:`sec_mdl-time-reversal`) 또는 확률 흐름 ODE(:numref:`sec_mdl-probability-flow-ode`)를 적분합니다:

<!--en:34cb312c-->
여기서 $\bar{\mathbf{W}}$ 는 역시간 브라운 운동이며 VP에서는 $\mathbf{f} = -\tfrac12 \beta \mathbf{x}$, $g^2 = \beta$ 입니다.

<!--en:4a477ee6-->
따라서 생성 모델은 순방향 과정, 학습된 스코어, 샘플러 세 요소로 이루어진 삼중쌍입니다. :numref:`fig_mdl-dyn-forward-reverse` 의 순방향·역방향 밀도와 짝을 이루는 :numref:`fig_mdl-dyn-noising-denoising` 에서 2차원 위 세 요소의 작동을 보여 줍니다.

<!--en:ea695284-->
![$t/T = 0$, $0.02$, $1$ 에서 VP 순방향 과정 아래 두 초승달 분포(윗줄 왼쪽에서 오른쪽으로 등방성 가우스에 다가감). 아랫줄은 같은 주변 분포들을 오른쪽에서 왼쪽으로 역순 탐색하며 짧은 화살표들은 잡음 섞인 데이터의 정확한 스코어 $\nabla\log p_t$ 방향을 나타냅니다. 높은 잡음에서 스코어는 원점 쪽 인력이고 낮은 잡음에서는 데이터를 향합니다.](../img/mdl-dyn-noising-denoising.svg)

<!--en:02d00894-->
### DDPM과 분산 보존 SDE

<!--en:a5c9afc2-->
디노이징 확산 확률 모델(DDPM) :cite:`ho2020denoising` 은 이산 시간으로 적혀 있어 언뜻 별개의 구성처럼 보입니다. 잡음 연쇄, 손실, 샘플러 세 부분으로 이루어지는데 세 부분 모두 이미 손에 넣은 대상임이 밝혀집니다. 연쇄는 스케줄 $\beta_1, \ldots, \beta_N \in (0, 1)$ 을 쓰는 $N = 1000$ 스텝 잡음 마르코프 연쇄입니다:

<!--en:9bd9454b-->
매 스텝 상태를 살짝 줄이고 약간의 잡음을 더합니다. 이 소절과 다음 소절에서 $t$ 는 수준 번호 $t = 0, 1, \ldots, N$ 을 세며 수준 $t$ 는 $\Delta = T/N$ 에 대해 SDE 시각 $t\, \Delta$ 를 뜻합니다.

<!--en:416208ec-->
이 연쇄는 VP-SDE와 어떻게 이어질까요? $\beta_t = \beta((t-1)\Delta)\, \Delta$ 로 두면 한 스텝이 $\beta_t$ 의 일차항까지 VP-SDE의 오일러–마루야마 스텝 $(1 - \tfrac12 \beta_t)\, \mathbf{x}_{t-1} + \sqrt{\beta_t}\, \boldsymbol{\epsilon}_t$ 와 일치합니다. 실은 그 이상이 성립하며 상수 비율에 대해 :numref:`sec_mdl-euler-maruyama` 에서 이미 보였습니다. 이 스텝은 거의 같은 길이의 구간에 걸친 VP 과정의 *정확한* 전이입니다. 임의의 두 시각 사이 VP 커널은 시각 $0$ 부터 적었던 것과 똑같은 꼴에 두 시각 사이의 $\beta$ 적분만 넣은 형태입니다. $\int \beta(r)\, dr = -\log(1 - \beta_t)$ 가 되는 구간을 잡읍시다. 그 커널의 평균 계수는 $e^{-\frac12 \int \beta} = \sqrt{1 - \beta_t}$ 이고 분산은 $1 - (1 - \beta_t) = \beta_t$ 로, $\mathbf{x}_{t-1}$ 이 주어진 :eqref:`eq_mdl-ddpm-forward` 의 법칙과 정확히 같습니다. 표준 스케줄의 최대 스텝 $\beta_t = 0.02$ 에서도 그러한 구간은 $0.02$ 대신 $\int \beta = 0.0202$ 를 가질 뿐입니다. 따라서 DDPM 연쇄는 이산 시각들에서 관측한 VP 과정이며 $\mathbf{x}_0$ 가 주어진 $\mathbf{x}_t$ 의 법칙은 시각 $0$ 부터의 VP 커널입니다. 이 소절에서 꼭 기억해야 할 결과가 바로 이것이며 DDPM 훈련 손실이 두 줄 만에 그로부터 도출됩니다. 물론 SDE를 거치지 않고 DDPM 자체 표기로 연쇄 위에서 직접 주변 분포를 검증할 수도 있습니다.

<!--en:e18c61b2-->
**명제 ($\bar{\alpha}$-주변 분포).** *$\bar{\alpha}_t = \prod_{s=1}^{t} (1 - \beta_s)$ 라 하자. 그러면 $\mathbf{x}_0$ 조건부로,*

<!--en:1d6a08de-->
**증명.** $t$ 에 대한 수학적 귀납법을 씁니다($t = 0$ 은 $\bar\alpha_0 = 1$ 로 성립). $t - 1$ 에서 :eqref:`eq_mdl-ddpm-marginal` 의 식을 가정하고 :eqref:`eq_mdl-ddpm-forward` 에 대입합시다:

<!--en:b15edeeb-->
여기서 $\boldsymbol{\epsilon}'$ 과 $\boldsymbol{\epsilon}_t$ 는 독립 표준 가우스 변수입니다. 독립 가우스 변수들의 합은 분산이 합산된 가우스 분포를 따르며 $(1 - \beta_t)(1 - \bar{\alpha}_{t-1}) + \beta_t = 1 - (1 - \beta_t)\bar{\alpha}_{t-1} = 1 - \bar{\alpha}_t$ 이고 $(1 - \beta_t)\bar{\alpha}_{t-1} = \bar{\alpha}_t$ 입니다. $\blacksquare$

<!--en:69cb532b-->
앞 소절의 커널 표기로 쓰면 DDPM은 $\alpha_t = \sqrt{\bar{\alpha}_t}$ 와 $\sigma_t = \sqrt{1 - \bar{\alpha}_t}$ 를 갖습니다. 따라서 훈련은 연쇄를 한 스텝씩 시뮬레이션하지 않고 :eqref:`eq_mdl-ddpm-marginal` 의 식으로 원하는 어떤 수준으로든 단 한 번에 건너뛰며, 커널이 가우스이므로 조건부 스코어 $-\boldsymbol{\epsilon}/\sigma_t$ 로 DSM이 바로 적용됩니다. 잡음 예측 신경망 $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) / \sigma_t$ 를 통해 스코어 모델을 매개변수화하면,

<!--en:486594bc-->
가 되어 DDPM *단순 손실*(simple loss) $\tfrac12\mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}} \| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) \|^2$ 은 가중치 $w(t) = \sigma_t^2 = 1 - \bar{\alpha}_t$ 를 준 잡음 조건부 DSM 손실(:eqref:`eq_mdl-ncsm-loss` 참조)이 됩니다. "방금 더한 잡음을 예측하라"는 규칙은 바닥선의 $1/\sigma_t^2$ 폭발을 상쇄해 모든 수준이 차수 $d$ 의 손실을 기여하게 만든 가중 디노이징 스코어 매칭입니다. (:cite:`ho2020denoising` 원문을 읽을 때 주의할 점: 원문은 이 절의 신호 계수 $\alpha_t$(즉 $\sqrt{\bar\alpha_t}$)와 달리 $1 - \beta_t$ 를 $\alpha_t$ 로 적으며 단순 손실에 계수 $\tfrac12$ 이 없습니다.)

<!--en:ce3bfc89-->
세 번째 부분은 샘플러입니다. *조상 샘플링*(ancestral sampling)은 $N$ 부터 $1$ 까지 수준을 한 단계씩 내려옵니다:

<!--en:f135fc94-->
마지막 스텝에서는 잡음을 더하지 않습니다. $\beta_t$ 의 일차항까지 전개하면 $\mathbf{x}_t + \tfrac12 \beta_t \mathbf{x}_t + \beta_t \mathbf{s}_{\boldsymbol{\theta}} + \sqrt{\beta_t}\, \boldsymbol{\xi}$ 가 되어 VP 과정에 대한 :eqref:`eq_mdl-score-samplers` 역시간 SDE의 오일러–마루야마 스텝과 일치합니다. 원래 이 모델은 :numref:`sec_diffusion-design-space` 에서 따르는 경로, 곧 잠재 변수 모델 로그 가능도의 하한이라는 다른 경로로 처음 유도되었으며 :cite:`sohl2015deep,ho2020denoising`, 그 경로 역시 수준별 가중치만 다른 똑같은 회귀 문제를 내놓습니다.

<!--en:c15f9050-->
아래 샘플러들은 $N = 1000$ 개 수준에 걸쳐 $\beta_t$ 가 $10^{-4}$ 에서 $0.02$ 까지 선형으로 커지는 표준 스케줄을 사용합니다. VP 과정은 단위 분산 데이터에 맞추어 설계되었으므로 여기서부터 혼합 분포를 $\sqrt{4.25}$ 로 나누어 *표준화*합니다(모드 위치 $\pm 2/\sqrt{4.25} = \pm 0.970$, 성분 표준 편차 $0.243$). 샘플링에 앞서 스케줄 자체부터 들여다봅시다. 세 수준에서 $\bar\alpha_t$ 를 출력하고, 첫 수준과 마지막 수준에서 다음 소절이 시간 변수로 삼을 신호 대비 잡음 비율 $\sqrt{(1 - \bar\alpha_t)/\bar\alpha_t}$ 를 출력합니다.

<!--en:61faaf07-->
신호는 처음에는 서서히 흐려지다가 끝에서 완전히 사라집니다. $t = 100$ 에서는 $\bar{\alpha} = 0.897$ 이어서 잡음 섞인 법칙이 여전히 모드 $\pm\sqrt{0.897} \cdot 0.970 = \pm 0.92$, 성분 표준 편차 $\sqrt{0.897 \cdot 0.243^2 + 0.103} = 0.39$ 인 이봉 분포입니다. $t = N$ 에서는 $\bar\alpha_N \approx 4 \times 10^{-5}$ 가 되어 원래 데이터가 무엇이었든 표본이 표준 가우스 분포가 됩니다. 첫 수준부터 마지막 수준까지 신호 대비 잡음 비율은 $0.01$ 에서 $157$ 로 네 자릿수나 커집니다.

<!--en:178a0882-->
## 결정론적 샘플링과 가이던스

<!--en:de3cc786-->
조상 샘플링은 수준당 한 번씩 표본 하나에 신경망을 $N = 1000$ 번 호출합니다. 똑같은 신경망으로 훨씬 적은 호출만으로 표본을 만들 수는 없을까요? DDIM이 이를 해내며 그 이면에는 ODE 솔버에 관한 사실 하나가 자리 잡고 있습니다. 정확한 스코어 위에서 먼저 증명한 뒤 적합된 스코어 위에서 DDIM을 한 번 실행해 보고, 마지막으로 샘플러를 특정 클래스로 조향할 때 샘플러가 무엇을 따라가는지 묻겠습니다.

<!--en:b633571d-->
### 디노이징 확산 암묵적 모델(DDIM)

<!--en:92be2562-->
확률 흐름 ODE는 결정론적이고 매끄러우므로 거친 수준 격자만으로도 적분할 수 있어야 합니다. 디노이징 확산 암묵적 모델(DDIM) :cite:`Song.Meng.Ermon.2020` 은 훈련된 잡음 예측 신경망을 그대로 재사용하면서 중간 수준들을 건너뛰는 업데이트로 이를 구현합니다. 수준 $t$ 에서 신경망의 잡음 추정치는 주변 분포(:eqref:`eq_mdl-ddpm-marginal` 참조)를 역산해 깨끗한 표본의 추측값을 내놓습니다:

<!--en:f56f70f6-->
더 이른 임의의 수준 $t' < t$ 로 이동하기 위해 DDIM은 수준 $t'$ 의 계수들로 이 추측값과 *똑같은* 잡음 추정치로부터 표본을 재조립합니다:

<!--en:e38095ca-->
새 잡음이 전혀 들어오지 않는 결정론적 업데이트입니다. 문자 그대로 읽으면 쌍 $(\hat{\mathbf{x}}_0, \boldsymbol{\epsilon}_{\boldsymbol{\theta}})$ 의 순방향 곡선 $\sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\,\boldsymbol{\epsilon}$ 을 따라 표본을 옮기는 것처럼 보입니다. 그러나 최소제곱법으로 훈련된 신경망이 돌려주는 값은 이 특정 표본을 만든 잡음이 아니라 조건부 평균 $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ 이며 수준마다 추정치가 계속 바뀝니다. 그렇다면 DDIM이 실제로 적분하는 대상은 무엇이며 긴 스트라이드 하나가 저지르는 오차는 얼마나 클까요?

<!--en:16aa4b71-->
좌표 변환 하나가 두 질문에 동시에 답해 줍니다. $\sqrt{\bar\alpha_t}$ 로 나누어 봅시다. 재스케일링된 점 $\bar{\mathbf{x}}_t = \mathbf{x}_t/\sqrt{\bar{\alpha}_t}$ 는 스케줄과 함께 출력했던 신호 대비 잡음비 $\bar\sigma_t = \sqrt{(1 - \bar{\alpha}_t)/\bar{\alpha}_t}$ 에 대해 $\mathbf{x}_0 + \bar\sigma_t \boldsymbol{\epsilon}$ 과 같습니다. 이 좌표계에서 VP 과정은 깨끗한 데이터에 스케일 $\bar\sigma$(첫 수준 $0.01$ 에서 마지막 수준 $157$ 까지 성장)의 잡음을 더하는 VE 과정이 되며, 스케줄은 단지 격자가 어떤 $\bar\sigma$ 값들을 방문할지만 정합니다. $\bar{\mathbf{x}}_t$ 와 $\bar\sigma_t$ 위의 윗줄(bar)은 재스케일링된 점과 그 잡음 수준을 뜻하며, DDPM 표기인 $\bar\alpha_t$ 의 윗줄과는 뜻이 다릅니다.

<!--en:897a729c-->
**명제 (DDIM은 오일러 기법이다).** *좌표계 $(\bar\sigma, \bar{\mathbf{x}})$ 에서 DDIM 업데이트(:eqref:`eq_mdl-ddim-update` 참조)는*

<!--en:2544ed25-->
*곧 ODE $d\bar{\mathbf{x}}/d\bar\sigma = \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ 의 오일러 한 스텝이다. $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ 가 정확한 잡음 예측 $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ 이면 이 ODE는 $(\bar\sigma, \bar{\mathbf{x}})$ 좌표계로 적은 VP 과정의 확률 흐름 ODE이다.*

<!--en:907bf4ea-->
**증명.** (i)단계는 대수 정리이고 알맹이는 새 좌표계에서 확률 흐름 ODE가 이 형태를 띤다는 것을 보이는 (ii)와 (iii)에 있습니다((ii)에서 $t$ 는 SDE의 연속 시각입니다).

<!--en:9db20bb9-->
(i) :eqref:`eq_mdl-ddim-update` 의 양변을 $\sqrt{\bar\alpha_{t'}}$ 로 나누고 $\hat{\mathbf{x}}_0 = \bar{\mathbf{x}}_t - \bar\sigma_t \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ 를 대입하면 $\bar{\mathbf{x}}_{t'} = \hat{\mathbf{x}}_0 + \bar\sigma_{t'}\boldsymbol{\epsilon}_{\boldsymbol{\theta}} = \bar{\mathbf{x}}_t + (\bar\sigma_{t'} - \bar\sigma_t)\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ 입니다.

<!--en:5f8a23af-->
(ii) $\alpha_t = \sqrt{\bar\alpha(t)}$, $\bar\alpha(t) = e^{-\int_0^t\beta}$ 로 두고 :eqref:`eq_mdl-score-samplers` 의 VP 확률 흐름 ODE $d\mathbf{x}/dt = -\tfrac12\beta\mathbf{x} - \tfrac12\beta\nabla_{\mathbf{x}}\log p_t$ 에서 변수를 변환합시다. $\bar{\mathbf{x}}_t$ 의 밀도를 $\bar p_t$ 라 하면 $\nabla_{\mathbf{x}}\log p_t = \nabla_{\bar{\mathbf{x}}}\log\bar p_t/\sqrt{\bar\alpha}$ 입니다. $d\sqrt{\bar\alpha}/dt = -\tfrac12\beta\sqrt{\bar\alpha}$ 이므로 수축 항들이 소거되어 $d\bar{\mathbf{x}}/dt = -\tfrac{\beta}{2\bar\alpha}\nabla\log\bar p_t$ 가 남습니다. $\bar\sigma^2 = 1/\bar\alpha - 1$ 이므로 $d\bar\sigma/dt = \beta/(2\bar\alpha\bar\sigma)$ 이고, 나누면 $d\bar{\mathbf{x}}/d\bar\sigma = -\bar\sigma\, \nabla \log \bar p(\bar{\mathbf{x}})$ 를 얻습니다.

<!--en:a6d8c079-->
(iii) 커널 $\mathcal{N}(\mathbf{x}_0, \bar\sigma^2\mathbf{I})$ 에 대한 Tweedie 공식은 $\mathbb{E}[\mathbf{x}_0 \mid \bar{\mathbf{x}}] = \bar{\mathbf{x}} + \bar\sigma^2\nabla\log\bar p$ 이므로 $\mathbb{E}[\boldsymbol{\epsilon} \mid \bar{\mathbf{x}}] = (\bar{\mathbf{x}} - \mathbb{E}[\mathbf{x}_0\mid\bar{\mathbf{x}}])/\bar\sigma = -\bar\sigma\nabla\log\bar p$ 가 되어 (ii)의 우변과 일치합니다($\bar{\mathbf{x}}_t$ 에 조건을 거는 일은 $\mathbf{x}_t$ 에 조건을 거는 일과 같습니다). $\blacksquare$

<!--en:e4cceada-->
따라서 DDIM은 잡음 수준을 시간으로 삼은 시계 위에서 확률 흐름 ODE를 푸는 1차 솔버입니다. 그 오차는 곧 오일러의 오차로, 정확한 $\hat{\boldsymbol{\epsilon}}$ 이 궤적을 따라 바뀌는 동안 스트라이드 하나가 $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ 를 고정해 버리기 때문에 발생합니다. 두 따름정리가 이 오차의 양극단을 보여 줍니다.

<!--en:385f5529-->
**따름정리 (점질량은 오차 없이 적분된다).** *데이터가 단일 점 $\mathbf{x}_0$ 이면 정확한 $\hat{\boldsymbol{\epsilon}}$ 을 쓴 모든 DDIM 스트라이드는 길이에 상관없이 확률 흐름 궤적 위에 정확히 착지한다.* 여기서는 $\hat{\boldsymbol{\epsilon}} = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$ 이며 $d\bar{\mathbf{x}}/d\bar\sigma = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$ 의 해를 따라 비율 $(\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$ 가 상수로 유지됩니다. 우변이 상수일 때 오일러 스텝은 정확합니다.

<!--en:0c5be765-->
**따름정리 (가우스 데이터는 수축한다).** *데이터 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 에서 정확한 흐름은 항등 사상이지만, 정확한 잡음 예측을 쓴 DDIM 한 스트라이드는 모든 표본에*

<!--en:e9d3fda4-->
*을 곱하며 양의 길이를 갖는 모든 스트라이드에서 이 값은 $1$ 보다 작다.* VP 과정은 그러한 데이터를 그대로 둡니다. 모든 수준에서 주변 분포가 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 이고 스코어는 $-\mathbf{x}$ 여서 확률 흐름 드리프트 $-\tfrac12 \beta \mathbf{x} - \tfrac12 \beta (-\mathbf{x})$ 가 0이 되어 정확한 흐름에서는 어떤 표본도 움직이지 않습니다. 반면 Tweedie 공식으로 $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \sqrt{1 - \bar\alpha_t}\, \mathbf{x}_t$ 를 구해 :eqref:`eq_mdl-ddim-update` 에 대입하면 위 배율이 나옵니다($\bar\alpha_t = \cos^2\phi_t$ 로 쓰면 전진한 각도의 코사인이 됩니다). 윗줄 좌표계에서 정확한 해는 $\bar{\mathbf{x}} \propto \sqrt{1 + \bar\sigma^2}$ 이므로 궤적을 따라 $\hat{\boldsymbol{\epsilon}} = \bar\sigma\bar{\mathbf{x}}/(1 + \bar\sigma^2)$ 이 변하는데, 스트라이드 내내 이를 고정해 버리면 위 배율만큼 신호를 과도하게 깎아 내게 됩니다.

<!--en:b2f47474-->
따름정리가 한 스트라이드의 배율을 주며 샘플링 실행 전체에 걸쳐 배율들이 곱해집니다. DDPM 스케줄의 등간격 10, 50, 999스트라이드(999스트라이드는 1,000개 수준을 한 계단씩 내려감)에 대해 이 곱을 계산해 봅시다. 가우스가 아닌 데이터에서는 이 오차가 얼마나 살아남을까요? 확인하기 위해 깨끗한 값 $m = 0.970$, $v_0 = 0.243^2$ 에 대해 수준 $t$ 의 잡음 법칙이 모드 $\pm\sqrt{\bar\alpha_t}\, m$ 과 성분 분산 $\bar\alpha_t v_0 + 1 - \bar\alpha_t$ 를 갖는 표준화 혼합 분포 위에서 정확한 잡음 예측 $\hat{\epsilon} = -\sqrt{1 - \bar\alpha_t}\, \nabla \log p_t$ 로 DDIM을 실행합니다. 같은 초기 추출에서 출발한 10 및 50스트라이드를 두 가지 방식(쌍지어진 끝점 간 평균 거리와 경험적 분포 함수 간 최대 간극인 콜모고로프–스미르노프(KS) 통계량)으로 999스트라이드와 비교합니다.

<!--en:77b278ab-->
10스트라이드는 단위 분산 가우스 데이터를 $0.832$ 배로, 50스트라이드는 $0.964$ 배로, 999스트라이드는 $0.998$ 배로 수축시킵니다. 잡음 예측이 정확하므로 이 결정론적 배율들은 순수 오일러 오차만을 잽니다. 스트라이드 수를 다섯 배 늘리면 부족분이 $0.17$ 에서 $0.04$ 로 줄어들어 1차 기법답게 거동합니다. 혼합 분포도 마찬가지입니다. 모드가 $\pm 0.97$ 에 놓인 스케일에서 10스트라이드는 999스트라이드 결과로부터 평균 $0.08$ 만큼 떨어진 곳에 착지하며 KS 통계량 역시 $0.08$ 입니다. 50스트라이드는 두 숫자 모두 약 $0.02$ 로 줄입니다. :numref:`fig_mdl-dyn-ddim-strides` 에 두 실험을 그렸습니다.

<!--en:1f4cadbb-->
![(a) 표준화 혼합 분포의 각 순방향 쌍 $(x_0,\epsilon)$ 은 고유한 곡선 하나를 가지며 파란 쌍은 골짜기를 건넜습니다. 똑같은 잡음 끝점에서 정확한 잡음 예측을 쓴 DDIM(10스트라이드는 점, 수준당 하나씩인 999스트라이드는 점선)은 확률 흐름 ODE를 따라 반대쪽 모드로 들어갑니다. 표본 자신의 원래 곡선은 결코 알지 못합니다. (b) 단위 분산 가우스 데이터에서 정확한 흐름은 항등 사상(점선)이지만 정확한 잡음 예측을 쓴 DDIM 10스트라이드는 가우스 따름정리의 오일러 오차대로 모든 표본을 $0.83$ 배 수축시킵니다.](../img/mdl-dyn-ddim-strides.svg)

<!--en:10554afc-->
패널 (a)가 업데이트의 문자 그대로의 해석에 답해 줍니다. 표본은 자신을 만든 순방향 곡선이 아니라 잡음 끝점을 지나는 확률 흐름 궤적을 따라 여행합니다. DDIM은 정해진 양의 잡음을 재주입하면서 순방향 과정의 단일 시각 주변 분포들을 공유하는 역방향 과정 가족(:numref:`sec_mdl-time-reversal`)의 결정론적 끝단이며, 따라서 훈련된 신경망 하나로 가족 전체를 구동할 수 있습니다(:numref:`sec_diffusion-samplers` 에서 이들 중 선택하는 법을 다룹니다).

<!--en:39894750-->
### 적합된 스코어 위의 DDIM

<!--en:e5d281c8-->
지금까지 모든 샘플러에는 정확한 스코어를 쥐여 주었습니다. 이제 랑주뱅 동역학을 패배시켰던 데이터—왼쪽이 질량의 $0.8$, 오른쪽이 $0.2$ 를 담도록 가중치를 바꾼 $-m$ 과 $+m$ 의 두 표준화 모드—위에서 직접 스코어를 학습해 샘플링해 봅시다.

<!--en:90df1cc6-->
모델은 단일 수준에서 잘 작동했던 고정 특징 17개이며 이번에는 50스트라이드 DDIM 실행이 방문하는 50개 수준 각각에서 따로 적합합니다. 각 수준마다 깨끗한 추출 4,096개에 네 번씩 잡음을 섞고, 범프들이 원래 데이터를 덮었던 것처럼 표준화 데이터를 덮도록 $\sqrt{4.25}\, x_t$ 에서 평가한 잡음 점 특징들 위에 잡음 $\epsilon$ 을 회귀시킵니다. 작은 가중치 감쇠(:numref:`sec_weight_decay`)가 주어진 수준에서 어떤 쌍도 닿지 않는 범프들을 처리합니다(최소제곱법만 쓰면 $x = 8$ 에서 그랬듯 가중치가 임의적으로 남지만 페널티가 이를 0으로 눌러 줍니다). 이어서 앞 셀의 잡음으로부터 비대칭 혼합의 정확한 잡음 예측과 적합된 잡음 예측 위에서 DDIM을 각각 실행합니다. 모든 수준에서의 회귀가 단일 수준이 해내지 못했던 일을 해낸다면 두 행 모두 질량 $0.2$ 인 가벼운 모드를 보여 줄 것입니다.

<!--en:5dc41536-->
실제로 그렇게 나옵니다. 단일 수준의 정확한 스코어를 쓴 랑주뱅 동역학이 거의 절반을 남겨 두었던 가벼운 모드에 두 행 모두 0.01~0.02 오차 이내로 정확히 5분의 1의 표본을 배치합니다. 적합된 샘플러는 밀도도, 스코어도, 숫자 $0.2$ 도 본 적이 없으며 오직 잡음 섞인 점들과 그것을 만든 잡음만 보았습니다.

<!--en:30f1d632-->
두 행은 똑같은 잡음에서 출발하므로 공통된 오차는 샘플러 오차이고 차이나는 오차는 적합 오차입니다. 두 행 모두 가벼운 모드 평균이 $0.97$ 에서 수백분의 몇 모자라고 무거운 모드 폭이 $0.243$ 대비 약 $0.23$ 으로 살짝 좁습니다. 정확한 잡음 예측에서는 유일한 오차가 오일러 오차이므로 이것이 50스트라이드의 오차이며, 가우스 데이터에 $0.964$ 를 곱했던 가우스 따름정리가 예상하게 해 준 몇 퍼센트 수축과 크기가 같습니다. 적합은 눈에 띄는 고유 오차 하나를 보태는데, 정확한 행에서 약 $0.24$ 인 가벼운 모드 폭이 $0.25$~$0.28$ 로 넓어집니다. 두 모드의 차이라곤 데이터 점유율뿐이므로 원인은 거기에 있습니다. 최소제곱법은 쌍들이 몰려 있는 곳에 가중치 17개를 쓰는데 가벼운 모드에는 쌍의 5분의 1만 떨어지기 때문입니다. KS 통계량도 부합하여 어느 행이든 데이터의 새 추출로부터 수백분의 몇 거리에 있고 서로도 그보다 멀지 않습니다.

<!--en:6a1ccf6a-->
실제 확산 모델은 수준마다 따로 적합하지 않고 신경망이 수준을 입력으로 받아 모든 수준에 걸쳐 가중치를 공유합니다(:exref:`ex_mdl-score-matching-diffusion-flow-learned-noise` 참조). 회귀와 샘플러, 두 종류의 오차 구조는 똑같습니다.

<!--en:52a214ed-->
### 베이즈 정리와 가이던스

<!--en:bf738c32-->
$p$ 의 샘플러는 $p$ 가 담은 온갖 종류의 표본을 뒤섞어 내놓습니다. 그러나 실전에서는 특정 클래스 이미지나 캡션에 맞는 이미지처럼 한 종류만 원할 때가 많습니다. *가이던스*(guidance)는 샘플러가 따라가는 스코어를 바꾸어 특정 클래스 $y$ 쪽으로 샘플러를 조향합니다. :numref:`sec_diffusion-images` 에서는 가이던스 샘플러를 구현해 이미지 위에서 측정하며, 여기서는 혼합 분포로 손계산 점검이 가능한 두 가지 핵심 사실만 짚고 넘어갑니다. 가이던스는 스코어 위의 베이즈 정리이며, 스케일이 1을 넘으면 샘플러가 어떤 잡음 섞인 데이터도 가질 수 없는 밀도들을 따라간다는 사실입니다.

<!--en:bc1aded3-->
동일 가중치 표준화 혼합 분포에서 $y$ 를 "오른쪽 모드"라 하여 $m = 0.970$, $v_0 = 0.243^2$ 인 단일 클래스 $\mathcal{N}(m, v_0)$ 에서만 표본을 얻고 싶다고 합시다. 증거 $p(y)$ 가 $\mathbf{x}$ 에 의존하지 않으므로 잡음 수준 $t$ 의 베이즈 정리 $p_t(\mathbf{x} \mid y) \propto p_t(\mathbf{x})\, p_t(y \mid \mathbf{x})$ 는 스코어에 대해 덧셈이 됩니다:

<!--en:1cd41e75-->
조건부 스코어는 비조건부 스코어에 분류기 로그 확률의 그레이디언트를 더한 식이며 이 절의 모든 샘플러가 그대로 작동합니다. **분류기 가이던스**(classifier guidance) :cite:`Dhariwal.Nichol.2021` 는 잡음 섞인 입력을 받는 분류기 $p_{\boldsymbol{\phi}}(y \mid \mathbf{x}, t)$ 에서 둘째 항을 가져와 **가이던스 스케일**(guidance scale) $\gamma$ 를 곱합니다:

<!--en:983d47be-->
$\gamma = 1$ 이면 베이즈 정리이고 $\gamma > 1$ 이면 분류기 확률을 거듭제곱으로 높인 *기울어진*(tilted) 밀도의 스코어가 됩니다. **분류기 없는 가이던스**(classifier-free guidance, CFG) :cite:`Ho.Salimans.2022` 는 :eqref:`eq_mdl-guidance-bayes` 의 식을 오른쪽에서 왼쪽으로 읽어 $\nabla \log p_t(y \mid \mathbf{x}) = \nabla \log p_t(\mathbf{x} \mid y) - \nabla \log p_t(\mathbf{x})$ 로 바꾸므로 별도 분류기 없이 단일 신경망이 함께 공급할 수 있는(:numref:`subsec_diffusion-images-guided`) 조건부 및 비조건부 스코어 모델 $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, y)$, $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing)$ 만으로 충분합니다:

<!--en:0e102b10-->
동치로 쓰면 $(1 - \gamma)\, \mathbf{s}_\varnothing + \gamma\, \mathbf{s}_y$ 로, $\gamma > 1$ 일 때 조건부 스코어 너머로 외삽합니다.

<!--en:f38285fc-->
한 가지 사실이 $\gamma > 1$ 의 해석에 한계를 긋습니다. 기울어진 밀도 $\tilde p_t$ 는 일반적으로 *그 어떤* 깨끗한 분포의 잡음 섞인 주변 분포도 될 수 없습니다. 주변 분포 $p_t$ 는 $\sqrt{\bar\alpha_t}\, \mathbf{x}_0$ 에 스케일 $\sigma_t$ 로 잡음을 섞은 법칙이므로 곡률 상한(:eqref:`eq_mdl-noised-curvature` 참조)에 의해 원래 데이터가 무엇이든 $-\nabla^2 \log p_t$ 의 어떤 고윳값도 $1/\sigma_t^2$ 을 넘지 못합니다. 그런데 분류기를 $\gamma$ 제곱하면 두 클래스 한가운데를 중심으로 곡률이 덧붙습니다. 혼합 분포에서는 잡음 섞인 클래스 분산 $v_t = \bar\alpha_t v_0 + \sigma_t^2$ 에 대해 $\gamma > 1 + v_0 v_t/(\sigma_t^2 m^2)$ 이 되는 순간 그 지점에서 상한이 깨집니다(:exref:`ex_mdl-score-matching-diffusion-flow-guided-marginals` 참조). 이 임곗값은 잡음이 가장 큰 수준들에서 $1.0625$, $t = 100$ 에서 $1.09$ 입니다. $\gamma = 3$ 이면 천 개 수준 중 잡음이 가장 적은 열 개 남짓에서만 상한이 유지되고 $\gamma = 10$ 이면 그보다도 적습니다.

<!--en:084b533d-->
이 사실이 왜 중요할까요? 기울어진 밀도들이 단일 깨끗한 분포의 잡음 주변 분포들이었다면 그 스코어들을 따라 실행한 역방향 연쇄가 $p$ 에서 그랬듯 정확히 그 분포 위에 착지했을 것입니다. 그러나 실제로는 그렇지 않으므로 가이던스 연쇄가 어디에 착지할지 미리 보장해 주는 정리가 없습니다. 직접 확인해 봅시다. 혼합 분포의 정확한 비조건부 스코어와 단일 가우스 $\mathcal{N}(\sqrt{\bar\alpha_t}\, m,\ v_t)$ 의 정확한 클래스 조건부 스코어를 $\gamma \in \{1, 3, 10\}$ 의 :eqref:`eq_mdl-cfg` 의 공식으로 결합해 :numref:`sec_mdl-ddpm-discretized-sde` 의 조상 연쇄를 실행합니다.

<!--en:5350a944-->
$\gamma = 1$ 에서 연쇄는 클래스를 정확히 재현합니다. 비조건부 혼합이 절반만 놓는 0 오른쪽에 모든 질량이 놓이며 평균과 표준 편차가 정확한 $0.970$, $0.243$ 으로부터 약 $0.01$ 이내에 들어옵니다. $\gamma = 3$ 과 $10$ 에서는 모드 사이에 더 옮길 질량이 남아 있지 않으므로 가이던스가 아예 모드 자체를 클래스 경계 반대쪽으로 밀어내어 약 $1.03$, 이어서 $1.07$~$1.08$ 로 옮겨 놓습니다(폭은 거의 바뀌지 않아 $0.24$ 의 약 $5\%$ 이내에 머뭅니다).

<!--en:911bafa3-->
깨진 곡률 상한의 흔적이 바로 여기에 나타납니다. 깨끗한 수준에서는 두 클래스가 표준 편차 여덟 배만큼 떨어져 있어 분류기가 확신하므로 모든 $\gamma$ 에서 기울어진 밀도가 평균 $0.970$ 인 원래 클래스 자체와 일치합니다. 단일 순방향 과정의 주변 분포들을 따르는 연쇄였다면 마땅히 거기에 착지했을 것입니다. 그러나 $\gamma = 3$ 과 $10$ 에서 연쇄는 그보다 오른쪽으로 약 $0.06$ 및 $0.1$ 만큼 더 밀려난 곳에 착지하는데, 따라간 스코어들의 밀도가 단일 과정에 속하지 않기 때문입니다. 이 이동은 잡음 섞인 클래스들이 서로 겹치는 중간 수준들에서 만들어집니다(:exref:`ex_mdl-score-matching-diffusion-flow-guidance-levels` 참조). 이처럼 $\gamma > 1$ 인 가이던스는 표본들을 다른 클래스 반대쪽으로, 심지어 해당 클래스 자체가 자리 잡은 곳 너머까지 밀어냅니다. 단일 가우스 모드 클래스에서는 잃을 다양성이 별로 없지만 실제 이미지에서는 다양성 손실이 뚜렷이 측정됩니다(:numref:`subsec_diffusion-images-guided`).

<!--en:4baa454f-->
가이던스를 쓰든 안 쓰든 이 절의 모든 샘플러는 경로가 휘어져 있기 때문에 스코어를 여러 번 평가합니다. 가우스 따름정리는 가장 단순한 데이터조차 DDIM 시계에서 경로를 휘어 놓음을 보여 주었습니다. 지금까지는 가우스 커널만 보고 순방향 과정을 택했을 뿐 그 경로가 따라가기 쉬운지는 묻지 않았습니다. 과연 잡음에서 데이터로 가는 어떤 경로가 곧은 직선일까요?

<!--en:30ac03ff-->
## 요약

<!--en:de6ef577-->
스코어에는 정규화 상수가 필요 없으며, 잡음 섞인 데이터에서 스코어는 모든 훈련 쌍마다 알고 있는 타깃 $-\boldsymbol{\epsilon}/\sigma$ 의 조건부 평균입니다. 따라서 잡음 쌍 위의 최소제곱법이 표본만으로 스코어를 학습하며 손실은 0이 아니라 사후 분산 바닥선에서 멈춥니다. 단일 잡음 수준만으로는 충분하지 않습니다. 데이터에서 먼 곳에서는 적합이 임의적이고 랑주뱅 동역학은 출발 분포의 비율을 그대로 유지해 질량의 5분의 1만 담긴 모드에 표본의 거의 절반을 남깁니다. 순방향 과정의 모든 수준에서 스코어를 갖추면 가장 널리 알려진 두 샘플러는 이미 알고 있던 방정식들의 이산화가 됩니다. DDPM은 $\sigma_t^2$ 가중 디노이징 스코어 매칭을 손실로 쓰는 이산 시간 관측 분산 보존 SDE입니다. DDIM은 $(\bar\sigma, \bar{\mathbf{x}})$ 좌표계에서 확률 흐름 ODE에 적용한 오일러 기법으로 점질량에는 정확하고 가우스 데이터에는 과도하게 수축적입니다. 모든 수준에서 최소제곱법으로 적합한 스코어들 위에서 실행한 DDIM은 단일 수준이 해내지 못했던 $0.8$ 과 $0.2$ 가중치를 정확히 복원했습니다. 가이던스는 스코어 위의 베이즈 정리이며 $\gamma > 1$ 에서는 그 어떤 잡음 섞인 밀도보다도 날카롭게 굽은 밀도들을 따라갑니다.

<!--en:2294243a-->
## 연습 문제

<!--en:ca210c8e-->
1. [code] **랑주뱅 이산화 편향.** 가우스 타깃 $p = \mathcal{N}(0, v)$ 에서 스텝 $h$ 인 :eqref:`eq_mdl-langevin` 의 랑주뱅 샘플러는 선형 점화식 $x \leftarrow (1 - \tfrac{h}{2v})\, x + \sqrt{h}\, \xi$ 입니다.
    1. 점화식이 정상 분포를 갖는 스텝 크기 범위를 구하고 정상 분산을 계산한 뒤 편향을 $h$ 의 일차항까지 전개하십시오.
    1. `langevin`을 정의한 셀의 혼합 분포 각 모드를 $v = 0.25$ 인 별개 가우스 분포로 보고 $h \in \{0.01, 0.1, 0.25, 0.5\}$ 에서 정상 $\mathbb{E}[X^2]$ 을 예측하십시오. 예측된 각 편향을 연쇄 10,000개 추정치의 몬테카를로 표준 오차와 비교하십시오. 이어서 `warm`의 초기점 `rng.normal(0.0, 3.0, 10000)`으로부터 이 스텝 크기들 각각에서 2,000스텝씩 `langevin`을 실행하십시오. 어느 스텝 크기부터 실험이 편향을 식별해 냅니까?
    1. 메트로폴리스 보정 랑주뱅 알고리즘 :cite:`Roberts.Tweedie.1996` 은 밀도 비율 $p(\mathbf{x}') / p(\mathbf{x})$ 가 필요한 수락–기각 검정으로 이 편향을 제거합니다. 훈련된 스코어 신경망 $\mathbf{s}_{\boldsymbol{\theta}}$ 만 가진 샘플러가 왜 이 검정을 직접 적용할 수 없습니까?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity`

<!--en:16a83b42-->
1. [code] **단일 모드에서 어닐링으로 탈출하기.** `langevin`을 정의한 셀에서 $0.8\, \mathcal{N}(-2, 0.5^2) + 0.2\, \mathcal{N}(2, 0.5^2)$ 의 한 모드에서 출발한 연쇄들은 거기에 갇히고 넓은 출발은 거의 절반의 질량을 오른쪽에 남겼습니다. 어닐링된 랑주뱅 동역학은 감소하는 잡음 수준 수열 $\sigma = 2, 1, 0.5, 0.25, 0.1, 0$ 을 따라 평활화된 밀도 $p_\sigma$(성분 분산 $0.25 + \sigma^2$ 인 혼합) 위에서 차례로 샘플러를 실행합니다.
    1. 본문에서 구했듯 동일 가중치에서는 $\sigma \ge 1.94$ 에서 $p_\sigma$ 의 골짜기가 사라지지만 가중치 $0.8$, $0.2$ 에서는 골짜기가 더 일찍 닫힙니다. 촘촘한 격자 위에서 `ws=(0.8, 0.2)`인 `mixture_score`의 부호 변화 횟수를 세어 골짜기가 없는 최소 $\sigma$ 를 찾으십시오. 수열의 수준들 중 골짜기가 없는 것은 어느 수준들입니까?
    1. $-2$ 에서 출발한 연쇄 10,000개와 $+2$ 에서 출발한 연쇄 10,000개에 대해 성분 분산 $0.25 + \sigma^2$ 을 `var`로 넘기며 수열의 각 수준마다 `langevin` $300$ 스텝씩을 실행하십시오. 고정 스텝 $h = 0.01$ 로 한 번, $\sigma = 0$ 에서 $0.01$ 이 되는 $h = 0.04\, (0.25 + \sigma^2)$ 으로 한 번 수행하고 네 실행 각각의 끝에서 $X > 0$ 인 연쇄 비율을 보고하십시오. 어느 스텝 규칙이 출발점을 잊습니까? 그 비율은 타깃 $0.2$ 에 가깝지만 완전히 닿지는 않습니다. 각 수준에서 0 오른쪽 $p_\sigma$ 질량을 계산하고 어느 수준에서 비율이 굳어졌는지 말하십시오.
    1. :citet:`song2019generative` 의 연구에서는 각 수준의 스텝 크기를 $\sigma^2$ 에 비례해 스케일링합니다. :exref:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity` 선형 점화식의 수축 인자를 이용해 큰 잡음 수준들에서 고정 스텝이 실패하는 이유를 설명하십시오.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-annealing`

<!--en:73e4404d-->
1. [code] **베이즈 위험 바닥선.** ● `w_ls`를 적합하는 셀은 같은 16,384개 잡음 쌍 위에서 구한 적합과 정확한 스코어의 평균 제곱 오차 및 구적법으로 구한 모집단 바닥선을 출력합니다.
    1. 본문은 $\mathbf{v} = \mathbf{0}$ 인 보조정리로부터 회귀의 베이즈 위험인 바닥선(:eqref:`eq_mdl-dsm-floor` 참조)을 구했습니다. Tweedie 공식(:eqref:`eq_mdl-tweedie` 참조)을 이용해 이 바닥선이 $\mathbb{E}\, \operatorname{tr} \textrm{Cov}[\mathbf{x} \mid \tilde{\mathbf{x}}] / \sigma^4$ 과도 같음을 보이고 $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, v \mathbf{I})$ 에서 두 표현이 일치하는지 확인하십시오. $\sigma \to 0$ 일 때 매끄러운 밀도를 가진 데이터와 서로 다른 점 $n$ 개로 이루어진 유한 훈련 세트에서 바닥선은 각각 어떻게 거동하며, 그 극한에서 훈련 세트의 최적 디노이저는 무엇을 돌려줍니까?
    1. 출력된 정확한 스코어 평균은 모집단 바닥선 자체와 같지 않습니다. 그 표준 오차를 두 방식으로 계산하십시오. 16,384개 쌍별 제곱 오차들이 모두 독립인 것처럼 계산한 값과, 각 깨끗한 점의 잡음 복사본 네 개에 대한 평균 4,096개로부터 계산한 값입니다. 왜 두 값이 다르며 본문이 출력한 스무 번의 새 추출 표준 편차 `errs.std()`와 일치하는 쪽은 어느 것입니까? 출력된 값은 모집단 바닥선과 부합합니까? 이어서 같은 쌍들 위에서 평가한 적합과 정확한 스코어가 왜 이 표준 오차보다 훨씬 작은 차이만 보이는지 설명하십시오.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor`

<!--en:f6fde0c2-->
1. **잡음 수준별 가중치.** ● $\beta_{\min} = 0.1$, $\beta_{\max} = 20$ 인 $[0, 1]$ 위의 선형 스케줄 $\beta(t) = \beta_{\min} + t\, (\beta_{\max} - \beta_{\min})$ 을 쓰는 VP-SDE를 생각합시다($\bar{\alpha}(t) = \exp\big(-\beta_{\min} t - \tfrac12 (\beta_{\max} - \beta_{\min}) t^2\big)$, $\sigma_t^2 = 1 - \bar{\alpha}(t)$). $\mathbb{R}^d$ 데이터가 매끄러운 밀도를 갖고 $t \to 0$ 일 때 $\mathbb{E} \| \nabla \log p_t \|^2$ 이 유계로 유지된다고 가정합시다. 수준 $t$ 에서 잡음 조건부 DSM 손실(:eqref:`eq_mdl-ncsm-loss` 참조)의 베이즈 위험, 곧 $\sigma$ 자리에 $\sigma_t$ 를 넣은 바닥선(:eqref:`eq_mdl-dsm-floor` 참조)을 $R(t)$ 라 씁시다.
    1. $t \to 0$ 일 때 $R(t) \approx d / (\beta_{\min} t)$ 임을 보이십시오.
    1. $w = 1$, DDPM 가중치 $w = \sigma_t^2$, 가능도 가중치 $w = g^2 = \beta(t)$ 각각에 대해 $t \to 0$ 일 때 $w(t)\, R(t)$ 의 거동을 구하십시오. 어떤 가중치에서 $\int_0^1 w(t)\, R(t)\, dt$ 가 유한하며 각 가중치는 어느 잡음 수준들을 강조합니까?
    1. 훈련은 $[\varepsilon, 1]$ 에서 균등하게 $t$ 를 뽑습니다. 가능도 가중치에서 이 추출 아래 $w(t)\, R(t)$ 의 이차 모멘트가 $1/\varepsilon$ 처럼 커짐을 보이십시오. :citet:`Song.Durkan.Murray.ea.2021` (5.1절)의 연구에서는 대신 $[\varepsilon, 1]$ 위에서 $\beta(t) / \sigma_t^2$ 에 비례하는 밀도로 $t$ 를 뽑고 상수 $c = \tfrac{1}{1 - \varepsilon} \int_\varepsilon^1 \beta(r) / \sigma_r^2\, dr$ 에 대해 추출된 수준의 DSM 항에 $c\, \sigma_t^2$ 을 곱합니다. 이 추정량이 가능도 가중 손실의 불편 추정량이며 최적점에서의 값 $c\, \sigma_t^2\, R(t)$ 가 $t \to 0$ 일 때 유계로 유지됨을 보이십시오.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-weightings`

<!--en:5a8efb9c-->
1. [code] **잡음 수준별 가이던스.** ● `cfg_sample`을 정의한 셀에서 $\gamma$ 를 $1$ 에서 $10$ 으로 높이면 가이던스 표본들의 평균이 약 $0.97$ 에서 $1.07$~$1.08$ 로 이동합니다.
    1. 본문은 깨끗한 수준에서 기울어진 밀도가 클래스 자체와 일치한다고 주장했습니다. 직접 확인하십시오. 연쇄 마지막 수준인 `cfg_sample`의 $t = 0$ 에서 오른쪽 모드의 클래스 사후 확률은 $x$ 의 로지스틱 함수입니다. 이를 적고 $\gamma \in \{1, 3, 10\}$ 에 대해 그 수준에서 $p_t(x)\, p_t(y \mid x)^{\gamma}$ 에 비례하는 기울어진 밀도의 평균을 구적법으로 계산하십시오. 각 평균은 $m$ 에서 얼마나 떨어져 있으며 출력된 샘플러 평균들은 얼마나 떨어져 있습니까?
    1. $t \ge 500$ 스텝들에서만, $200 \le t < 500$ 에서만, 또는 $t < 200$ 에서만 $\gamma = 10$ 을 쓰고 나머지에서는 $\gamma = 1$ 을 쓰도록 `cfg_sample`을 수정하십시오. 어느 잡음 수준 대역이 평균 이동을 만들어 냅니까? 변수 `m`, `v0`인 $m$ 과 $v_0$ 및 `cfg_sample`의 변수 `v`인 잡음 성분 분산 $v_t = \bar{\alpha}_t\, v_0 + 1 - \bar{\alpha}_t$ 에 대해 잡음 섞인 두 클래스의 분리도 $\sqrt{\bar{\alpha}_t}\, m / \sqrt{v_t}$ 와 답을 연결하십시오.
    1. :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` 의 연구에서는 이미지 모델에서 가이던스가 높은 잡음 수준에서는 해롭고 낮은 잡음 수준에서는 대개 불필요하며 중간 구간에서 유익함을 발견했습니다. 1차원 예제는 이 양상의 어느 부분을 재현하며 어느 부분은 보여 줄 수 없습니까?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-guidance-levels`

<!--en:ca7f414d-->
1. **가이던스 밀도와 잡음 주변 분포.** ● $\gamma > 1$ 인 가이던스 벡터장(:eqref:`eq_mdl-cfg` 참조)은 기울어진 밀도 $\tilde{p}_t(\mathbf{x}) \propto p_t(\mathbf{x})\, p_t(y \mid \mathbf{x})^{\gamma}$ 의 스코어입니다. 어떤 깨끗한 분포 $\mathbf{x}_0$ 에 대해 $\sigma_t^2 = 1 - \bar{\alpha}_t$ 인 $\sqrt{\bar{\alpha}_t}\, \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}$ 의 법칙이 되는 밀도를 수준 $t$ 의 잡음 주변 분포라 부릅시다.
    1. 깨끗한 변수 $\sqrt{\bar{\alpha}_t}\, \mathbf{x}_0$ 에 :eqref:`eq_mdl-noised-curvature` 의 공식을 적용하여 잡음 주변 분포 $p_t$ 가 다음을 만족함을 보이십시오:

       $$\nabla^2 \log p_t(\mathbf{x}) = -\frac{\mathbf{I}}{\sigma_t^2} + \frac{\bar{\alpha}_t}{\sigma_t^4} \textrm{Cov}\left[ \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x} \right].$$

       이로부터 깨끗한 분포가 무엇이든 $-\nabla^2 \log p_t$ 의 어떤 고윳값도 $1 / \sigma_t^2$ 을 넘지 못함을 결론지으십시오.
    1. `cfg_sample`에서 잡음 섞인 두 클래스는 $\mathcal{N}(\pm \sqrt{\bar{\alpha}_t}\, m, v_t)$ 입니다(`m`, `v0`는 $m$ 과 $v_0$ 이고 $v_t = \bar{\alpha}_t\, v_0 + \sigma_t^2$ 은 잡음 성분 분산, 레이블 $y$ 는 오른쪽 클래스). $a_t = 2 \sqrt{\bar{\alpha}_t}\, m / v_t$ 와 로지스틱 함수 $\varsigma(u) = 1 / (1 + e^{-u})$ 에 대해 $-(\log \tilde{p}_t)''(x) = 1/v_t + (\gamma - 1)\, a_t^2\, \varsigma(a_t x)\, (1 - \varsigma(a_t x))$ 임을 보이십시오.
    1. 어떤 $x$ 에서 $\tilde{p}_t$ 가 (a)의 상한을 위배하게 되는 최소 $\gamma$ 를 구하십시오. `alpha_bar`의 수준 $t = 0$, $100$, $500$ 에서 이를 평가하고 $t \to N$ 극한을 구하십시오. 이 값들은 $\gamma = 3$ 에서 `cfg_sample` 연쇄가 따라가는 밀도들에 대해 무엇을 말해 줍니까?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-guided-marginals`

<!--en:3eeb069e-->
1. **스코어 오차와 가능도.** ●● :citet:`Song.Durkan.Murray.ea.2021` 의 정리 1에 따르면 가능도 가중치 $w = g^2$ 아래 모집단 스코어 손실은 모델에 대한 데이터의 쿨백–라이블러 발산 상한을 줍니다. 원문은 경로 측도로 이를 증명하지만, 이 문제에서는 SDE(명제 C.1)와 확률 흐름 ODE(정리 3.1)에 대해 이 경로를 택한 :citet:`Lu.Zheng.Bao.ea.2022` 의 연구를 따라 :numref:`sec_mdl-fokker-planck` 의 포커–플랑크 방정식으로부터 상한을 유도합니다. 순방향 SDE $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{W}$ 가 $[0, T]$ 위에서 주변 분포 $p_t$ 를 갖는다고 합시다. 역전 시계 $\bar t = T - t$ 에서 정확한 역전과 모델은($t = T - \bar t$ 에서 평가할 때),

   $$\begin{aligned}d\mathbf{x} &= \left[ -\mathbf{f} + g^2\, \nabla \log p_t \right] d\bar t + g\, d\mathbf{B}_{\bar t}, \\ d\mathbf{x} &= \left[ -\mathbf{f} + g^2\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t) \right] d\bar t + g\, d\mathbf{B}_{\bar t},\end{aligned}$$

   입니다. 전자는 주변 분포 $p_t$ 를 갖고, $\bar t = 0$ 의 사전 분포 $\pi$ 에서 출발한 후자는 주변 분포 $q_t$ 를 갖습니다. 모든 밀도가 매끄러운 양수 함수이고 모든 부분적분이 성립할 만큼 충분히 빨리 감쇠한다고 가정합니다.
    1. $\bar t$ 에서의 두 포커–플랑크 방정식을 모두 $\partial_{\bar t} \rho = -\nabla \cdot (\rho\, \mathbf{u})$ 꼴로 적고 속도 $\mathbf{u}_p$ 와 $\mathbf{u}_q$ 를 명시하십시오.
    1. $\frac{d}{d\bar t} D_{\textrm{KL}}(p_t \,\|\, q_t) = \mathbb{E}_{p_t}\left[ (\mathbf{u}_p - \mathbf{u}_q)^\top \nabla \log (p_t / q_t) \right]$ 임을 보이십시오.
    1. 우변을 $\tfrac12 g^2\, \mathbb{E}_{p_t} \| \mathbf{s}_{\boldsymbol{\theta}} - \nabla \log p_t \|^2$ 으로 상한 잡고 $\bar t$ 에 대해 적분하여 다음을 얻으십시오:

       $$\begin{aligned}D_{\textrm{KL}}(p_0 \,\|\, q_0) &\le D_{\textrm{KL}}(p_T \,\|\, \pi) \\ &\quad + \frac12 \int_0^T g(t)^2\, \mathbb{E}_{p_t} \left\| \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t) - \nabla \log p_t(\mathbf{x}) \right\|^2 dt.\end{aligned}$$

       $q_t$ 가 어떤 조건을 만족할 때 도함수 상한이 등호로 촘촘해집니까?
    1. 스코어 자리에 $\mathbf{s}_{\boldsymbol{\theta}}$ 를 넣은 확률 흐름 ODE에 대해 (a)와 (b)를 반복하십시오. (c)를 가능하게 해 주었던 어느 항이 사라지며, 왜 스코어 손실만으로는 더 이상 $D_{\textrm{KL}}(p_0 \,\|\, q_0)$ 의 상한을 잡을 수 없습니까?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-likelihood-bound`

<!--en:eef13283-->
1. [extended] **학습된 잡음 예측 신경망.** ●● `fit_eps`를 정의한 셀은 고정 특징 17개로 $50$ 개 수준 각각에서 따로 잡음 예측을 학습했지만 실제 확산 모델은 모든 수준에 단일 신경망을 씁니다. DDPM 스케줄 `beta`, `alpha_bar` 아래 똑같은 데이터(비대칭 표준화 혼합 추출 `draw(size)`)에 대해 단일 신경망을 구축하십시오.
    1. 선택한 프레임워크 탭에서 입력이 $(x_t, t/1000)$ 이고 $64$ 개 tanh 유닛 은닉층 두 개를 가진 잡음 예측 신경망 $\epsilon_{\boldsymbol{\theta}}(x_t, t)$ 를 1,000개 수준 균등 추출 $t$ 의 단순 손실 위에서 매 스텝 새로 뽑은 크기 $256$ 배치와 학습률 $3\times10^{-3}$ Adam으로 4,000스텝 훈련하십시오. 여러 수준 $t$ 의 $p_t$ 표본들 위에서 정확한 잡음 예측 `eps_hat(xt, a, ws)` 대비 제곱근 평균 제곱 오차(RMSE)를 계산하고 본문의 적합된 특징들에 대해서도 적합된 수준들에서 똑같이 계산하십시오. 각각의 오차는 어디서 가장 큽니까?
    1. 잡음 `z`로부터 $K = 10$ 및 $K = 50$ 의 `ddim`과 :numref:`sec_mdl-ddpm-discretized-sde` 의 조상 스텝(가이던스 스코어 자리에 신경망 스코어를 넣은 `cfg_sample` 루프)으로 표본을 뽑으십시오. 가벼운 모드 질량, 두 모드 폭, `ks`로 각 표본 집합을 `x_exact`, `x_fit`, `x_true`와 비교하십시오. 어느 샘플러가 (a)의 오차에 가장 민감하며 그 샘플러의 어느 스텝에서 오차가 유입됩니까?
    1. $w = 1$ 및 가능도 가중치 $w = \beta$ 에 대응하는 수준별 가중치(즉 수준 $t$ 의 잡음 손실에 $w(t) / (1 - \bar{\alpha}_t)$ 를 곱함)로 다시 훈련하여 (a)와 (b)를 반복하십시오. :exref:`ex_mdl-score-matching-diffusion-flow-weightings` 에서는 각 가중치가 어느 수준을 중시할지 예측했는데 실제 오차도 그 예측과 일치합니까?

   결과물은 각 가중치와 샘플러에 대한 (b) 통계량 표와 $t$ 에 대한 (a) 오차 그래프입니다.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-learned-noise`

<!--en:796c9793-->
[토론](https://d2l.discourse.group/t/36840)

<!--en:4c36f03c-->
디노이징 스코어 매칭과 스코어 기반 확산 모델<br>**Hyvärinen 및 Vincent 정리 · Tweedie 공식 · 랑주뱅 혼합 · DDPM과 DDIM · 분류기 없는 가이던스**

<!--en:85a36436-->
::: {.slide title="평가조차 할 수 없는 스코어 벡터장을 어떻게 학습할까?"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:41e3fbf0-->
두 생성 역방향 과정—Anderson 역시간 SDE와 확률 흐름 ODE—모두 단 하나의 미지량, 곧 잡음 섞인 데이터 분포의 스코어 $\nabla_{\mathbf{x}}\log p_t(\mathbf{x})$ 만 있으면 됩니다.

<!--en:d193abc5-->
- **에너지 기반 모델에서 최대가능도가 막히는 이유:** 유연한 밀도 $p_{\boldsymbol{\theta}}(\mathbf{x}) = \frac{e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}}{Z_{\boldsymbol{\theta}}}$ 를 매개변수화하면 고차원에서 계산 불가능한 정규화 상수 $Z_{\boldsymbol{\theta}} = \int_{\mathbb{R}^d} e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\,d\mathbf{x}$ 가 필요합니다.

<!--en:d70a001b-->
- **스코어는 정규화 상수를 제거함:** **상태 $\mathbf{x}$**로 $\log p_{\boldsymbol{\theta}}(\mathbf{x})$ 를 미분하면 $\log Z_{\boldsymbol{\theta}}$ 가 사라집니다:
  $$\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) = \nabla_{\mathbf{x}}\log p_{\boldsymbol{\theta}}(\mathbf{x}) = -\nabla_{\mathbf{x}}E_{\boldsymbol{\theta}}(\mathbf{x})$$

<!--en:7bcc9184-->
- **훈련 역설:** **명시적 스코어 매칭(ESM)** 목적 함수 $J_{\text{ESM}}(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{\mathbf{x}\sim p}\big[\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) - \nabla\log p(\mathbf{x})\|^2\big]$ 를 최소화하고 싶지만 주어진 것은 $n = 4{,}096$ 개의 데이터 표본 $\mathbf{x}_i \sim p$ 뿐이고 단 한 점에서도 $\nabla\log p(\mathbf{x}_i)$ 를 평가할 수 없습니다.

<!--en:704030a0-->
::: {.slide title="암묵적 스코어 매칭: 부분적분"}

<!--en:fefa6f64-->
[Hyvärinen 항등식 (2005)]{.kicker}

<!--en:c7792de2-->
$J_{\text{ESM}}(\boldsymbol{\theta})$ 의 제곱을 전개하고 교차항 $-\int \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \cdot (\nabla\log p(\mathbf{x}))\,p(\mathbf{x})\,d\mathbf{x} = -\int \mathbf{s}_{\boldsymbol{\theta}} \cdot \nabla p\,d\mathbf{x}$ 를 부분적분하면 미지의 데이터 밀도 $p$ 에 걸린 도함수가 신경망 $\mathbf{s}_{\boldsymbol{\theta}}$ 로 옮겨 갑니다:

<!--en:9d533eba-->
- **기하학적 원리:** $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) < 0$ 을 최소화하면 관측된 데이터 표본들에 내향 **흡수점**($\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}$ 음수)이 만들어지고 이차 페널티 $\frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2$ 이 흡수점이 무한히 가팔라지는 것을 막습니다.

<!--en:6c9350e5-->
- **계산 병목:** 발산 $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \operatorname{tr}(\partial\mathbf{s}_{\boldsymbol{\theta}}/\partial\mathbf{x})$ 을 평가하려면 훈련 표본당 $d$ 번의 역전파 패스(이미지당 수백만 회)가 필요합니다.

<!--en:8770c1e8-->
::: {.slide title="1차원 가우스 위에서 암묵적 스코어 매칭 검증"}

<!--en:a7f9a231-->
[기본 점검]{.kicker}

<!--en:702bf32a-->
데이터 $x \sim \mathcal{N}(0, v)$ 와 선형 스코어 모델 $s_w(x) = -x/w$ 에서 암묵적 목적 함수는 $J(w) = \mathbb{E}[\frac{1}{2}s_w^2 + s_w'] = \frac{v}{2w^2} - \frac{1}{w}$ 이며, 도함수 $-\frac{v}{w^3} + \frac{1}{w^2} = 0$ 이 표본만으로 $w = v$ 를 복원합니다:

<!--en:d5c3d4c9-->
::: {.slide title="회귀 보조정리: 최소제곱법은 E[Y | X]를 적합한다"}

<!--en:509d03bc-->
[기초 항등식]{.kicker}

<!--en:08c77b39-->
조건부 기댓값이 $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$ 인 임의의 쌍 $(X, Y)$ 에서 탑 법칙이 교차항을 소거합니다:

<!--en:b989c76b-->
- **대각합 없는 귀결:** 잡음 섞인 표본별 타깃 $Y$ 에 $\mathbf{v}(X)$ 를 회귀시키면 직접 구할 수 없는 조건부 평균 $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$ 에 회귀시키는 것과 **정확히 동일한 그레이디언트와 최소화점**을 얻습니다.

<!--en:1798ab3b-->
::: {.slide title="디노이징 스코어 매칭과 Vincent 정리"}

<!--en:8efde7a9-->
[대각합 없는 스코어 학습]{.kicker}

<!--en:757be9c9-->
각 깨끗한 표본 $\mathbf{x} \sim p$ 를 스케일 $\sigma$ 가우스 잡음으로 섭동시킵시다: $\tilde{\mathbf{x}} = \mathbf{x} + \sigma\boldsymbol{\epsilon}$($\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$), 즉 $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) = \mathcal{N}(\tilde{\mathbf{x}}; \mathbf{x}, \sigma^2\mathbf{I})$. 주변 스코어 $\nabla\log p_\sigma(\tilde{\mathbf{x}})$ 는 미지이지만 **조건부 스코어**는 모든 훈련 쌍마다 닫힌 형태로 알려져 있습니다:

<!--en:48df4255-->
- **Vincent 항등식 (주변 스코어 = 조건부 스코어들의 사후 평균):** 베이즈 정리에 의해,
  $$\mathbb{E}\!\left[\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) \,\middle|\, \tilde{\mathbf{x}}\right] = \int \frac{\nabla_{\tilde{\mathbf{x}}}p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}\frac{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})p(\mathbf{x})}{p_\sigma(\tilde{\mathbf{x}})}\,d\mathbf{x} = \frac{\nabla_{\tilde{\mathbf{x}}}\int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})p(\mathbf{x})\,d\mathbf{x}}{p_\sigma(\tilde{\mathbf{x}})} = \nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}})$$

<!--en:cfabf417-->
- **정리 (Vincent, 2011):** 회귀 보조정리에 의해 **디노이징 스코어 매칭(DSM)** 손실
  $$J_{\text{DSM}}(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{\mathbf{x}, \boldsymbol{\epsilon}}\!\left[\left\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x} + \sigma\boldsymbol{\epsilon}) + \frac{\boldsymbol{\epsilon}}{\sigma}\right\|^2\right] = \frac{1}{2}\mathbb{E}_{\tilde{\mathbf{x}} \sim p_\sigma}\!\left[\left\|\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) - \nabla\log p_\sigma(\tilde{\mathbf{x}})\right\|^2\right] + C$$
  은 **야코비 대각합을 전혀 계산하지 않고** 통상 최소제곱법만으로 $\nabla\log p_\sigma$ 를 학습합니다.

<!--en:8dac1ee7-->
::: {.slide title="Tweedie 공식과 0이 아닌 DSM 손실 바닥선"}

<!--en:45f2af35-->
[최적 디노이징]{.kicker}

<!--en:667f5262-->
Vincent 항등식 $\nabla\log p_\sigma(\tilde{\mathbf{x}}) = \mathbb{E}\!\left[\frac{\mathbf{x} - \tilde{\mathbf{x}}}{\sigma^2} \,\middle|\, \tilde{\mathbf{x}}\right]$ 을 정리하면 MMSE 깨끗한 점 추정량 $\hat{\mathbf{x}}_0(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}]$ 에 대한 **Tweedie 공식**을 얻습니다:

<!--en:e817eb86-->
- **Tweedie 공식:**
  $$\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\,\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}})$$

<!--en:29737b0b-->
- **잡음 예측 ($\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$):** $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})/\sigma$ 로 매개변수화하면 스코어 매칭이 곧 더해진 잡음 $\boldsymbol{\epsilon}$ 예측과 일치합니다.

<!--en:868b1f4c-->
- **줄일 수 없는 DSM 손실 바닥선 ($2J_{\text{DSM}}^\star$):** 회귀 보조정리에서 $\mathbf{v} = \mathbf{0}$ 으로 두면:
  $$\mathbb{E}\!\left[\left\|-\frac{\boldsymbol{\epsilon}}{\sigma} - \nabla\log p_\sigma(\tilde{\mathbf{x}})\right\|^2\right] = \frac{d}{\sigma^2} - \mathbb{E}_{p_\sigma}\|\nabla\log p_\sigma\|^2$$

<!--en:5b022c88-->
::: {.slide title="DSM 바닥선과 곡률 상한 검증"}

<!--en:66fbf18e-->
[가우스 점검과 곡률]{.kicker}

<!--en:d264d32b-->
$v = 1$, 잡음 $\sigma = 0.5$ 인 가우스 데이터 $x \sim \mathcal{N}(0, v)$ 에서 잡음 주변 분포는 $p_\sigma = \mathcal{N}(0, 1.25)$ 이고 Tweedie 최적 디노이저는 $\frac{v}{v+\sigma^2}\tilde{x} = 0.8\,\tilde{x}$ 로 수축시키며 줄일 수 없는 MSE 바닥선은 $\frac{1}{\sigma^2} - \frac{1}{v+\sigma^2} = 4 - 0.8 = 3.2 > 0$ 입니다:

<!--en:b2e6ec1f-->
**모든 잡음 섞인 밀도의 곡률 상한:** Tweedie 공식을 $\tilde{\mathbf{x}}$ 로 한 번 더 미분하면 다음이 증명됩니다:
$$\nabla^2\log p_\sigma(\tilde{\mathbf{x}}) = -\frac{\mathbf{I}}{\sigma^2} + \frac{1}{\sigma^4}\operatorname{Cov}[\mathbf{x} \mid \tilde{\mathbf{x}}] \quad \Longrightarrow \quad -\nabla^2\log p_\sigma(\tilde{\mathbf{x}}) \preceq \frac{1}{\sigma^2}\mathbf{I}$$
$\sigma$-번짐 밀도의 어떤 봉우리도 자신을 흐릿하게 만든 가우스 커널 $\mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$ 보다 더 날카롭게 굽을 수 없습니다.

<!--en:952b36b0-->
::: {.slide title="최소제곱법으로 휘어진 이봉 스코어 적합하기"}

<!--en:e18bfdaf-->
[1차원 혼합 실험]{.kicker}

<!--en:52594469-->
$p = \frac{1}{2}\mathcal{N}(-2, 0.5^2) + \frac{1}{2}\mathcal{N}(2, 0.5^2)$ 에서 뽑은 $4{,}096$ 개 추출 각각에 $\sigma = 0.5$ 로 네 번 잡음을 섞어($16{,}384$ 개 쌍) $y = -\epsilon/\sigma$ 에 `np.linalg.lstsq`로 고정 기저 함수 17개를 적합하면 정확한 스코어 $4\tanh(4\tilde{x}) - 2\tilde{x}$ 가 복원됩니다:

<!--en:9eb9eec6-->
::: {.slide title="최소제곱법으로 휘어진 이봉 스코어 적합하기 (계속)"}

<!--en:e18bfdaf-2-->
[1차원 혼합 실험]{.kicker}

<!--en:61a64320-->
타깃 구름 $-\epsilon/\sigma$ 가 수직으로 분산 $\approx 2.11$(모집단 바닥선)만큼 흩어져 있어도 조건부 평균은 정확한 스코어 곡선이며 최소제곱 적합은 불과 $0.01$ 의 초과 위험을 달성합니다.

<!--en:1cbd73c5-->
::: {.slide title="훈련 쌍이 전혀 떨어지지 않는 영역의 외삽 위험"}

<!--en:ea196aad-->
[지지집합 바깥 분산]{.kicker}

<!--en:45131209-->
독립적인 데이터·잡음 추출 20번에 걸쳐 최소제곱 적합을 반복하면 단일 수준 스코어 매칭의 근본 한계가 드러납니다:

<!--en:90684651-->
- **지지집합 내부에서는 정확 ($x = 1$):** 잡음 쌍이 풍부한 곳에서는 20번의 적합 모두 참 스코어 $+2.0$ 에서 $\pm 0.2$ 이내에 머뭅니다.

<!--en:4aabbecc-->
- **먼 꼬리에서는 임의적 ($x = 8$):** $|\tilde{x}| \approx 5$ 너머에는 훈련 쌍이 하나도 떨어지지 않으므로 회귀 손실이 $x = 8$ 에서 아무 통제력도 발휘하지 못해 적합된 스코어가 수십 단위로 널뛰며 부호까지 뒤집힙니다(데이터 *바깥쪽*을 가리킴).

<!--en:0eb40958-->
::: {.slide title="단일 스코어를 쓰는 샘플링: 랑주뱅 동역학"}

<!--en:3d8de7e6-->
[스코어 기반 MCMC]{.kicker}

<!--en:b9dd1749-->
단일 잡음 수준의 스코어 벡터장 $\nabla\log p(\mathbf{x})$ 가 주어졌을 때 **랑주뱅 동역학**은 모드 하나로의 붕괴를 막기 위해 단위 브라운 잡음을 주입하면서 로그 밀도 오르막을 오릅니다:

<!--en:343e4161-->
- **명제 ($p$ 가 정상 분포이다):** 포커–플랑크 방정식에 드리프트 $\mathbf{b} = \frac{1}{2}\nabla\log p$, 단위 확산 $g = 1$, $q_t = p$ 를 대입하면:
  $$\partial_t q_t = -\nabla \cdot \left(\frac{1}{2}p\,\nabla\log p\right) + \frac{1}{2}\Delta p = -\frac{1}{2}\nabla\cdot(\nabla p) + \frac{1}{2}\Delta p = 0$$

<!--en:9989a89b-->
- **스텝 크기 분산 편향:** $p = \mathcal{N}(0, v)$ 에서 이산 점화식 $x_{k+1} = (1 - \frac{h}{2v})x_k + \sqrt{h}\xi_k$ 의 정상 분산은 $V = \frac{v}{1 - h/(4v)} \approx v + \frac{h}{4}$ 이어서 참 분산을 $O(h)$ 만큼 과대평가합니다.

<!--en:77ddc27c-->
::: {.slide title="다봉 데이터에서 단일 수준 랑주뱅이 실패하는 이유"}

<!--en:7ea3c2a9-->
[모드 혼합 병목]{.kicker}

<!--en:60f90a36-->
비대칭 혼합 $p = 0.8\,\mathcal{N}(-2, 0.5^2) + 0.2\,\mathcal{N}(2, 0.5^2)$ 의 **정확한 스코어**로 랑주뱅 연쇄 $10{,}000$ 개를 $2{,}000$ 스텝($h = 0.01$) 실행하면 어떤 일이 벌어질까요?

<!--en:095426d4-->
- **지수적 골짜기 갇힘:** 복원력을 거슬러 $x = 0$ 주위 저밀도 골짜기를 건너려면 지수적으로 희귀한 연속 잡음 충격이 필요합니다(무거운 모드 탈출률 $0.5\%$, 가벼운 모드 탈출률 $2$–$2.5\%$; 혼합 완화에 $\sim 67{,}000$ 스텝 소요).

<!--en:8f6c5281-->
- **잘못된 모드 비율 ($0.48$ 대 $0.20$):** 대칭 $\mathcal{N}(0, 3^2)$ 에서 출발한 연쇄들은 가장 가까운 모드로 미끄러져 들어간 채 갇혀 버려 $80/20$ 데이터 가중치 대신 초기 분포의 $50/50$ 비율을 그대로 유지합니다.

<!--en:5f9ddf53-->
::: {.slide title="다중 스케일 잡음이 세 가지 실패를 모두 해결하는 원리"}

<!--en:2cbc2217-->
[잡음 조건부 스코어 매칭]{.kicker}

<!--en:7248639d-->
연속적인 가우스 잡음 수준 $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}$ 전체에 걸쳐 시간 조건부 단일 스코어 신경망 $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ 를 훈련하면 단일 수준 스코어 매칭의 세 결함이 모두 치유됩니다:

<!--en:5b61374d-->
1. **높은 잡음에서 빈 영역 소멸:** 큰 $\sigma_t$ 에서는 잡음 섞인 밀도가 샘플러가 출발하는 공간 전체를 메웁니다.

<!--en:77f5f2bb-->
2. **골짜기 장벽 소멸 ($\sigma \ge 1.94$):** 성분 분산 $0.25 + \sigma^2 \ge \mu^2 = 4$ 가 되는 순간 이봉 골짜기가 사라지고 단일 종 모양 곡선이 됩니다.

<!--en:65af7374-->
3. **정확한 모드 비율 복원:** 역방향 샘플링 중 잡음이 줄어들 때 중간 $\sigma_t$ 의 스코어 분수령이 혼합 가중치 $(0.8, 0.2)$ 에 정확히 비례하도록 입자들을 배분합니다.

<!--en:295c4ca9-->
::: {.slide title="잡음 조건부 DSM 손실과 수준별 가중치"}

<!--en:c73ccb7c-->
[모든 수준에 걸친 훈련]{.kicker}

<!--en:d6533f4c-->
가중치 스케줄 $w(t) > 0$ 으로 잡음 수준 $t \sim \mathcal{U}[\varepsilon, T]$ 에 걸쳐 DSM 손실을 평균 냅니다:

<!--en:9c6ed8c2-->
- **세 가지 가중치 스케줄:** 비가중 $w(t) = 1$ 은 $d/\sigma_t^2$ 으로 폭발하고; **DDPM 단순 손실** $w(t) = \sigma_t^2$ 은 모든 수준의 바닥선을 $d = O(1)$ 로 균등화하며($\tfrac12\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}\|^2$); **가능도 가중치** $w(t) = g(t)^2$ 은 역시간 SDE KL 발산의 상한을 줍니다.

<!--en:5795d9e0-->
::: {.slide title="DDPM은 이산 시간에서 관측한 분산 보존 SDE이다"}

<!--en:94d4e0b3-->
[이산과 연속의 연결]{.kicker}

<!--en:f1fb2243-->
**디노이징 확산 확률 모델**(DDPM)은 스케줄 $\beta_1, \ldots, \beta_N \in [10^{-4}, 0.02]$ 로 $N = 1000$ 스텝 마르코프 연쇄를 실행합니다:

<!--en:00a0dbb3-->
- **정확한 VP-SDE 전이:** 각 DDPM 스텝은 $\int \beta(s)\,ds = -\log(1 - \beta_t) \approx \beta_t$ 인 구간에 걸친 VP-SDE $d\mathbf{X} = -\frac{1}{2}\beta(s)\mathbf{X}\,ds + \sqrt{\beta(s)}\,d\mathbf{W}$ 의 *정확한* 전이입니다.

<!--en:deeeb2d8-->
- **단 한 번의 추출로 임의 수준 도약:** 훈련은 1,000스텝 연쇄를 시뮬레이션하지 않으며, 신호 대비 잡음비 $\bar{\sigma}_t = \sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$ 가 $0.01$ 에서 $157$ 로 커지는 임의 수준 $\mathbf{x}_t$ 를 $O(1)$ 시간에 $\mathbf{x}_0$ 에서 바로 뽑습니다.

<!--en:423f39bb-->
::: {.slide title="DDPM 단순 손실과 조상 역시간 SDE 샘플러"}

<!--en:14d08712-->
[잡음 예측과 샘플링]{.kicker}

<!--en:015aed61-->
잡음 예측 신경망 $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) / \sigma_t$($\sigma_t = \sqrt{1 - \bar{\alpha}_t}$)로 스코어 모델을 매개변수화하면 DDPM 훈련과 샘플링이 스코어 기반 SDE와 하나로 통합됩니다:

<!--en:49ce4262-->
- **DDPM "잡음 예측" 손실:** 가중치 $w(t) = \sigma_t^2 = 1 - \bar{\alpha}_t$ 를 준 잡음 조건부 DSM 손실에 $\mathbf{s}_{\boldsymbol{\theta}} = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}/\sigma_t$ 를 대입하면 $1/\sigma_t^2$ 인자가 소거됩니다:
  $$\frac{1}{2}\sigma_t^2\left\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \frac{\boldsymbol{\epsilon}}{\sigma_t}\right\|^2 = \frac{1}{2}\left\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right\|^2$$

<!--en:4b3d0aff-->
- **역방향 오일러–마루야마로서의 조상 샘플링:** $t = N$ 에서 $1$ 까지 내려오는 스텝
  $$\mathbf{x}_{t-1} = \frac{\mathbf{x}_t + \beta_t\,\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)}{\sqrt{1 - \beta_t}} + \sqrt{\beta_t}\,\boldsymbol{\xi}_t \approx \mathbf{x}_t + \left(\frac{1}{2}\beta_t\mathbf{x}_t + \beta_t\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right) + \sqrt{\beta_t}\,\boldsymbol{\xi}_t$$
  은 $\beta_t$ 의 일차항까지 Anderson 역시간 VP-SDE의 오일러–마루야마 이산화입니다(생성 표본당 신경망 평가 $1{,}000$ 회).

<!--en:59523ac5-->
::: {.slide title="DDIM: 전진 오일러로서의 빠른 결정론적 샘플링"}

<!--en:cf502968-->
[PF-ODE로 수준 건너뛰기]{.kicker}

<!--en:1466e929-->
**DDIM**은 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}_{\boldsymbol{\theta}})/\sqrt{\bar{\alpha}_t}$ 를 예측해 더 이른 수준 $t' < t$ 로 곧장 건너뜁니다. 재스케일링된 좌표 $\bar{\mathbf{x}}_t = \mathbf{x}_t/\sqrt{\bar{\alpha}_t}$ 와 $\bar{\sigma}_t = \sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$ 에서는:

<!--en:9e12dd92-->
- **정확한 전진 오일러 스텝:** DDIM은 VP 확률 흐름 ODE $\frac{d\bar{\mathbf{x}}}{d\bar{\sigma}} = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ 위의 1차 전진 오일러 스텝이어서 20–50번의 결정론적 스트라이드로 생성을 마칩니다.

<!--en:822e4d54-->
::: {.slide title="DDIM 스트라이드 오차: 점질량 대 가우스 수축"}

<!--en:802972f9-->
[DDIM 절단 오차 분석]{.kicker}

<!--en:6f61b8af-->
DDIM은 $\bar{\sigma}$ 시계에서의 1차 오일러 솔버이므로 스트라이드 오차는 확률 흐름 궤적을 따라 $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ 가 얼마나 휘어지는지에 달려 있습니다:

<!--en:ae187f07-->
- **단일 점질량에서는 오차 0:** $p_0 = \delta_{\mathbf{x}_0}$ 이면 정확한 반직선을 따라 $\hat{\boldsymbol{\epsilon}} = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar{\sigma}$ 가 상수이므로 **임의 길이의 단일 DDIM 스트라이드가 정확합니다**.

<!--en:3f9af5c2-->
- **$\mathcal{N}(\mathbf{0}, \mathbf{I})$ 데이터에서는 과도 수축:** 정확한 흐름은 항등 사상이지만 스트라이드 동안 $\hat{\boldsymbol{\epsilon}} = \sqrt{1-\bar{\alpha}_t}\mathbf{x}_t$ 를 고정하면 모든 표본이 $\bar{\alpha}_t = \cos^2\phi_t$ 에 대해 다음 배율로 수축합니다:
  $$\sqrt{\bar{\alpha}_t\bar{\alpha}_{t'}} + \sqrt{(1-\bar{\alpha}_t)(1-\bar{\alpha}_{t'})} = \cos(\phi_t - \phi_{t'}) < 1$$
  (10스트라이드에서 $0.832\times$, 50스트라이드에서 $0.964\times$).

<!--en:6af1bc06-->
::: {.slide title="DDIM 스트라이드 수축과 수렴 측정"}

<!--en:60ed9f76-->
[10 대 50 대 999 스트라이드]{.kicker}

<!--en:18501b5f-->
$\mathcal{N}(0, 1)$ 데이터와 표준화 이봉 혼합 분포 위에서 정확한 잡음 예측 $\hat{\epsilon} = -\sqrt{1-\bar{\alpha}_t}\nabla\log p_t$ 를 쓴 등간격 10, 50, 999(수준당 하나) DDIM 스트라이드를 비교합니다:

<!--en:0a53831d-->
- **1차 오일러 수렴:** 스트라이드를 $10$ 개에서 $50$ 개로 늘리면($5\times$ 촘촘한 스텝) 가우스 수축 오차가 $4.7\times$ 줄어들고($1 - 0.832 = 0.168 \to 1 - 0.964 = 0.036$) 혼합 끝점 간극도 약 $0.08$ 에서 약 $0.015$ 로 줄어듭니다.

<!--en:a6df0def-->
::: {.slide title="최소제곱 스코어 위의 DDIM은 모드 가중치를 복원한다"}

<!--en:89b09f02-->
[종단간 다중 수준 학습]{.kicker}

<!--en:f2e9fb3a-->
비대칭 $0.8 / 0.2$ 혼합 위에서 50스트라이드 DDIM 샘플러가 방문하는 $50$ 개 잡음 수준 각각마다 리지 최소제곱법으로 17특징 선형 모델을 적합합니다:

<!--en:d7086db5-->
**다중 수준 회귀가 모드 가중치 문제를 해결함:** *정확한* 스코어를 쓴 단일 수준 랑주뱅이 표본의 $48\%$ 를 가벼운 모드에 남겼던 반면, *최소제곱 적합* 스코어 위의 50스트라이드 DDIM은 참 가벼운 모드 질량 $20\%$ 를 0.01~0.02 이내로 복원하며 정확한 스코어 DDIM 궤적과도 수백분의 몇 KS 거리 안에서 일치합니다.

<!--en:0f3c9b85-->
::: {.slide title="베이즈 정리를 통한 분류기 및 분류기 없는 가이던스"}

<!--en:a4a59926-->
[조건부 조향]{.kicker}

<!--en:79cc1b91-->
베이즈 정리에 의해 $\nabla\log p_t(y \mid \mathbf{x}) = \mathbf{s}_y - \mathbf{s}_\varnothing$ 입니다. **분류기 없는 가이던스**(CFG)는 가이던스 스케일 $\gamma \ge 1$ 로 이 클래스 차이를 증폭합니다:

<!--en:9aea8e3c-->
- **깨지는 곡률 상한 ($\gamma > 1$):** $\gamma$ 가 커지면 $-\nabla^2\log\tilde{p}_t$ 가 참 잡음 밀도의 보편 상한 $1/\sigma_t^2$ 을 넘어서면서 끝 모드를 뾰족하게 깎고 바깥쪽으로 밀어냅니다.

<!--en:3d9a63eb-->
::: {.slide title="높은 가이던스 스케일 아래의 모드 이동 측정"}

<!--en:dd02b6e1-->
[가이던스 실험]{.kicker}

<!--en:29f62c69-->
가이던스 스케일 $\gamma \in \{1, 3, 10\}$ 에 걸쳐 오른쪽 모드($y = \mathcal{N}(+0.970, 0.243^2)$)를 향해 1,000스텝 조상 역방향 연쇄를 실행합니다:

<!--en:dc29e42e-->
$\gamma = 1$(정확한 베이즈 정리)에서 연쇄는 정확한 클래스 평균 $0.970$ 과 표준 편차 $0.243$ 을 복원합니다. $\gamma = 3$ 과 $\gamma = 10$ 에서는 선형 외삽이 반대편 왼쪽 모드 *바깥쪽*으로 표본들을 밀어내어 끝 평균을 $1.03$ 및 $1.08$ 로 이동시킵니다.

<!--en:54fd97ba-->
::: {.slide title="개념 점검: 스코어 매칭, DDIM 및 가이던스"}

<!--en:26a317d8-->
[이해도 점검]{.kicker}

<!--en:00903f92-->
스코어 매칭과 확산 샘플러에 대한 이해를 점검해 보십시오:

<!--en:8dfdd261-->
1. **0이 아닌 DSM 손실:** 잡음 수준 $\sigma = 0.1$ 에서 $d = 100$ 차원 데이터 위에 고용량 스코어 신경망을 훈련했더니 DSM 손실 $2J_{\text{DSM}}$ 이 $9{,}800$ 부근에서 평탄해졌습니다. 이 큰 손실은 과소적합을 뜻합니까?

<!--en:c5957d32-->
2. **Tweedie 디노이저:** 잡음 스케일 $\sigma = 0.5$ 의 잡음 관측점 $\tilde{\mathbf{x}}$ 에서 학습된 스코어가 $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = (+4, -2)$ 로 평가되었다면 MMSE 추정치 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ 는 무엇입니까?

<!--en:3a916364-->
3. **CFG 선형 결합:** 스케일 $\gamma = 7.5$ 인 분류기 없는 가이던스에서 조건부 스코어 $\mathbf{s}_y$ 와 비조건부 스코어 $\mathbf{s}_\varnothing$ 에 각각 어떤 가중치가 부여됩니까?

<!--en:557b98b6-->
**정답:**

<!--en:1b79ae84-->
1. **아닙니다.** 회귀 보조정리에 의해 줄일 수 없는 베이즈 위험 바닥선은 $\frac{d}{\sigma^2} - \mathbb{E}\|\nabla\log p_\sigma\|^2 = \frac{100}{0.01} - \mathbb{E}\|\nabla\log p_\sigma\|^2 = 10{,}000 - \mathbb{E}\|\nabla\log p_\sigma\|^2$ 이므로 $9{,}800$ 은 전역 최적 적합일 수 있습니다.

<!--en:e7974a6b-->
2. Tweedie 공식에 의해 $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} + \sigma^2 \mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} + 0.25\,(4, -2) = \tilde{\mathbf{x}} + (1, -0.5)$ 입니다.

<!--en:dee76533-->
3. $\tilde{\mathbf{s}} = (1 - \gamma)\mathbf{s}_\varnothing + \gamma\mathbf{s}_y = -6.5\,\mathbf{s}_\varnothing + 7.5\,\mathbf{s}_y$ 입니다($\mathbf{s}_\varnothing$ 반대쪽으로 $\mathbf{s}_y$ 너머까지 선형 외삽).

<!--en:0e956392-->
::: {.slide title="요약: 스코어 매칭과 확산 샘플러"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:ac413e33-->
| 기법 / 정리 | 수학 공식 | 역할 및 실용적 특성 |

<!--en:274f0faa-->
| **Hyvärinen 항등식 (ISM)** | $\mathbb{E}_p\big[\frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2 + \nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}\big] + C$ | 미지의 $\nabla\log p$ 제거; 단 $\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}$ 에 역전파 $O(d)$ 회 소요 |

<!--en:a38de083-->
| **Vincent 정리 (DSM)** | $\frac{1}{2}\mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}}\big\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \boldsymbol{\epsilon}/\sigma_t\big\|^2$ | 대각합 없는 $-\boldsymbol{\epsilon}/\sigma_t$ 회귀; 최적 바닥선은 $\frac{d}{\sigma_t^2} - \mathbb{E}\|\nabla\log p_t\|^2$ |

<!--en:8979db5a-->
| **Tweedie 공식** | $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\nabla\log p_\sigma(\tilde{\mathbf{x}})$ | 스코어나 잡음 예측기를 MMSE 깨끗한 점 디노이저로 변환 |

<!--en:f5b8f8ac-->
| **DDPM 순방향 및 손실** | $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}$, $w(t) = \sigma_t^2$ | 정확한 이산 VP-SDE 전이; $\sigma_t^2$ 가중치가 $1/\sigma_t^2$ 바닥선 상쇄 |

<!--en:47d4fb7d-->
| **DDIM 결정론적 스트라이드** | $\bar{\mathbf{x}}_{t'} = \bar{\mathbf{x}}_t + (\bar{\sigma}_{t'} - \bar{\sigma}_t)\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ | $(\bar{\sigma}, \bar{\mathbf{x}})$ 좌표계에서 VP 확률 흐름 ODE 위의 전진 오일러 |

<!--en:31944f5b-->
| **분류기 없는 가이던스** | $\tilde{\mathbf{s}} = (1 - \gamma)\mathbf{s}_\varnothing + \gamma\mathbf{s}_y$ | 베이즈 정리로 클래스 방향 증폭; $\gamma > 1$ 은 $1/\sigma_t^2$ 곡률 상한 돌파 |
