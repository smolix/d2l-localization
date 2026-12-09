<!--en:65379d98-->
# 상대론적 목적 함수

<!--en:5ea410fa-->
표준 분류기 크리틱은 고정된 0 임곗값 대비 각 샘플을 채점합니다($D(x') > 0$). 그러나 많은 환경에서는 두 후보의 점수 차이를 승리 확률로 바꾸는 Bradley–Terry 선호 모델(:numref:`sec_regularized`)처럼 절대 점수보다 쌍별 비교가 더 자연스럽습니다. :citet:`Jolicoeur-Martineau.2019` 의 연구는 실제 샘플 $x \sim p$ 와 생성 샘플 $x' \sim q$ 를 받아 점수 차이 $D(x) - D(x')$ 로부터 어느 쪽이 실제인지 예측하는 *상대론적*(relativistic) GAN 크리틱을 도입했습니다.

<!--en:5045403a-->
:numref:`sec_gan_convergence` 에서 구축해 이 장의 나머지 부분 전반에서 사용할 R3GAN 레시피가 바로 이 쌍별 목적 함수에 기대고 있으므로 여기서 세 가지 질문을 분석합니다:

<!--en:78595a6f-->
1. 최적 쌍별 순위 크리틱도 여전히 로그 밀도비 $\lambda(x) = \log(p(x)/q(x))$ 를 복원할까요?

<!--en:01ace11a-->
2. 쌍별 목적 함수는 최적해에서 어떤 발산을 측정하며 $\mathrm{JS}(p, q)$ 와 어떻게 비교될까요?

<!--en:7537a329-->
3. 어떤 조건 아래에서 쌍별 순위 매김이 모드 누락 국소 최솟값들을 없애 줄까요?

<!--en:f37648b9-->
## 쌍 채점하기

<!--en:1d856b33-->
### Bradley–Terry 페어링 크리틱

<!--en:40a9ff30-->
$x \sim p$ 와 $x' \sim q$ 인 독립 쌍 $(x, x')$ 가 주어졌을 때 *상대론적 페어링*(relativistic pairing) 목적 함수(RpGAN, :citet:`Jolicoeur-Martineau.2019,Jolicoeur-Martineau.2020`)는 Bradley–Terry 가능도 $\sigma(D(x) - D(x'))$ :cite:`Bradley.Terry.1952` 를 통해 $x$ 가 $x'$ 보다 더 사실적일 확률을 모델링합니다:

<!--en:e2056be1-->
크리틱은 $\Phi(D)$ 를 최대화합니다($-\Phi(D)$ 최소화). 미니배치 위에서 `rpgan_loss_D`는 정렬된 쌍 $(x_i, x'_i)$ 들에 걸쳐 $-\log \sigma(D(x_i) - D(x'_i)) = \operatorname{softplus}(D(x'_i) - D(x_i))$ 의 평균을 내고, `rpgan_loss_G`는 두 인자의 순서를 맞바꾸어 비포화 생성자 손실을 구현합니다:

<!--en:a71a9a67-->
### 이동 불변성과 최적 크리틱

<!--en:25861b39-->
로그 손실이 0 임곗값을 고정해 주는 단일 샘플 분류기와 달리 쌍별 순위 목적 함수는 오직 차이 $D(x) - D(x')$ 에만 의존합니다(:numref:`fig_gan_pairing`). $D$ 에 임의의 상수 $b$ 를 더해도 $\Phi(D + b) = \Phi(D)$ 는 변하지 않습니다. 결과적으로 개별 점수 $D(x')$ 의 부호는 임의적이며 자연스러운 정확도 지표는 그 대신 쌍별 순위 정확도 $P(D(x) > D(x'))$ 가 됩니다.

<!--en:e53f715e-->
![단일 샘플 임곗값 판정(왼쪽) 대 쌍별 차이 채점(오른쪽). 모든 크리틱 점수를 상수 $b$ 만큼 이동시키면 0 기준 단일 샘플 분류는 바뀌지만 쌍별 차이 $D(x) - D(x')$ 는 불변으로 유지됩니다.](../img/mdl-gan-pairing.svg)

<!--en:2231494b-->
단일 샘플 로그 손실 목적 함수에서는 $V(D)$ 최대화가 $x$ 에 걸쳐 점별로 분리되었습니다. :eqref:`eq_gan_rp` 에서는 모든 점이 차이 $D(x) - D(x')$ 를 통해 서로 결합되지만 오목성 덕분에 여전히 닫힌 형태 최적해가 도출됩니다.

<!--en:2014a401-->
**명제.** *$\Phi(D)$ 는 $D$ 에 대해 오목 함수이며, $p$ 와 $q$ 가 같은 지지집합을 공유할 때 가산 상수 차이를 제외하고 유일하게 $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$ 에서 최대화됩니다.*

<!--en:e7405a75-->
**증명.** $D \mapsto D(x) - D(x')$ 가 선형이고 $\log \sigma$ 가 강오목 함수이므로 $\Phi(D)$ 는 $D$ 에 대해 오목하고 점수 차이들에 대해서는 강오목합니다. ($t$ 가 실제 샘플 $x$ 와 생성 샘플 $x'$ 양쪽으로 등장함에 유의하여) $D(t)$ 에 대한 $\Phi(D)$ 의 범함수 도함수를 취하고 $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$ 를 쓰면 다음을 얻습니다:

<!--en:4714b0f3-->
$D = \lambda = \log \rho$(단 $\rho = p/q$)에서 평가하면 $\sigma(\lambda(x') - \lambda(t)) = \rho(x')/(\rho(x') + \rho(t))$ 입니다. $q\rho = p$ 를 쓰면 :eqref:`eq_gan_rp_stationarity` 의 두 항 모두 $p(t) \int \frac{p(x)}{\rho(x) + \rho(t)}\,dx$ 와 같아지므로 모든 곳에서 $\frac{\delta \Phi}{\delta D(t)} = 0$ 이 됩니다. 점수 차이들에 대한 $\log \sigma$ 의 강오목성에 의해 상수 이동 $c$ 차이를 제외하면 $D^\star = \lambda + c$ 가 유일한 최대화점입니다. $\blacksquare$

<!--en:2239329d-->
## 페어링 발산

<!--en:4c5af20e-->
### 2상태 예제

<!--en:0f51970b-->
$\Phi(D)$ 의 최적값이 젠센–섀넌 발산과 어떻게 연결되는지 보기 위해 $p = (0.8, 0.2)$, $q = (0.2, 0.8)$ 인 2상태 공간 $\{0, 1\}$ 을 생각해 봅시다. 실제 샘플을 첫 자리에 놓고 뽑은 순서쌍 $(a_1, a_2)$ 는 곱분포 $P(a_1, a_2) = p(a_1)q(a_2)$ 를 따르는 반면 실제 샘플을 둘째 자리에 놓은 쌍은 $Q(a_1, a_2) = q(a_1)p(a_2)$ 를 따릅니다:

<!--en:6a711827-->
| 쌍 $(a_1, a_2)$ | $(0, 0)$ | $(1, 1)$ | $(0, 1)$ | $(1, 0)$ |

<!--en:88b04e94-->
| $P = p \otimes q$ (실제 먼저) | 0.16 | 0.16 | 0.64 | 0.04 |

<!--en:5a42dbbb-->
| $Q = q \otimes p$ (실제 나중) | 0.16 | 0.16 | 0.04 | 0.64 |

<!--en:bbbc711f-->
동점 쌍 $(0, 0)$ 과 $(1, 1)$ 은 어느 원소가 실제인지에 관한 정보를 전혀 담지 않는 반면, 혼합 쌍 $(0, 1)$ 과 $(1, 0)$ 은 사후 확률 $0.64/(0.64 + 0.04) = 16/17 \approx 0.94$(단일 샘플 관측 시의 $0.80$ 과 비교)로 실제 원소를 식별합니다. 최적 점수 차이 $d = D^\star(0) - D^\star(1) = \lambda(0) - \lambda(1) = \log 16$ 에서 무작위 추측($\Phi(0) = -\log 2$) 대비 이득은 $\sup_D \Phi(D) + \log 2 = 0.68\big(\log 2 - H_b(\tfrac{1}{17})\big) \approx 0.319$ nat인데, 이는 $\mathrm{JS}(p, q) = \log 2 - H_b(0.8) \approx 0.193$ nat보다 $1.66\times$ 더 크며 두 쌍 분포 $P$ 와 $Q$ 사이의 $\mathrm{JS}(P, Q)$ 와 정확히 일치합니다:

<!--en:88eff532-->
### 곱측도로의 리프팅

<!--en:aeadd9cd-->
순서쌍 $(a_1, a_2) \in \mathcal{X} \times \mathcal{X}$ 를 $P = p \otimes q$(실제 먼저) 또는 $Q = q \otimes p$(실제 나중)에서 뽑은 단일 관측으로 보고 쌍 크리틱 $\mathcal{D}(a_1, a_2)$ 를 쓴 $\mathcal{X} \times \mathcal{X}$ 위의 :numref:`sec_basic_gan` 표준 로그 손실 목적 함수를 고려하면 이 동치 관계를 일반적으로 증명할 수 있습니다:

<!--en:76b6ed17-->
**보조정리 (곱공간으로의 리프팅).** *$P = p \otimes q$ 이고 $Q = q \otimes p$ 라 합시다. 그러면 다음이 성립합니다:*

<!--en:a0795b87-->
1. *곱공간 위의 로그 밀도비는 가산 분리됩니다: $\log \frac{dP}{dQ}(a_1, a_2) = \lambda(a_1) - \lambda(a_2)$.*

<!--en:e04eeeb6-->
2. *모든 반대칭 차이 크리틱 $\mathcal{D}(a_1, a_2) = D(a_1) - D(a_2)$ 는 $V_{P,Q}(\mathcal{D}) = 2\,\Phi(D)$ 를 만족합니다.*

<!--en:35739379-->
3. *$\mathcal{D}$ 를 차이 크리틱 $D(a_1) - D(a_2)$ 로 제한해도 상한이 줄어들지 않습니다: $\sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = \sup_{D} V_{P,Q}\big(D(a_1) - D(a_2)\big)$.*

<!--en:5f8c4f23-->
**증명.** (1)은 $\frac{dP}{dQ}(a_1, a_2) = \frac{p(a_1)q(a_2)}{q(a_1)p(a_2)} = \frac{\rho(a_1)}{\rho(a_2)}$ 로부터 즉시 따릅니다. (2)의 경우 $Q$ 아래에서 $(a_1, a_2) \sim q \otimes p$ 이고 $-\mathcal{D}(a_1, a_2) = D(a_2) - D(a_1)$ 이므로 $V_{P,Q}(\mathcal{D})$ 의 두 기댓값 모두 $\Phi(D)$ 와 같습니다. (3)의 경우 $V_{P,Q}(\mathcal{D})$ 의 비제약 최대화점은 $\mathcal{D}^\star(a_1, a_2) = \log \frac{dP}{dQ}(a_1, a_2)$ 인데 (1)에 의해 이미 차이 형태 $\lambda(a_1) - \lambda(a_2)$ 를 갖습니다. $\blacksquare$

<!--en:97417d08-->
(성질 3은 로지스틱 보수의 로그 연결 함수에 특별히 의존한다는 점에 유의합시다. 최소제곱 같은 다른 보수에서는 최적 쌍 크리틱이 $\lambda(a_1) - \lambda(a_2)$ 의 비선형 함수가 되어 가산 분리되지 않습니다. :exref:`ex_relativistic-separability-choice-loss-replace` 참조.)

<!--en:37effc34-->
**정리.** *보정된 페어링 발산 $d_{\mathrm{Rp}}(p, q) := \sup_D \Phi(D) + \log 2$ 는 다음을 만족합니다:*

<!--en:e32df4d0-->
**증명.** 리프팅 보조정리의 2번 및 3번을 젠센–섀넌 미니맥스 항등식 $\sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = 2\,\mathrm{JS}(P, Q) - 2\log 2$ (:numref:`sec_basic_gan`)와 결합하면 $2\sup_D \Phi(D) = \sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = 2\,\mathrm{JS}(P, Q) - 2\log 2$ 를 얻어 첫 번째 등식이 증명됩니다. 엔트로피 격차 항등식 $\mathrm{JS}(P, Q) = H(\tfrac{1}{2}(P + Q)) - \tfrac{1}{2}(H(P) + H(Q))$ (:numref:`sec_basic_gan`)를 적용하고 $H(p \otimes q) = H(q \otimes p) = H(p) + H(q)$ 를 쓰면 두 번째 등식을 얻습니다. $\blacksquare$

<!--en:c0e3aa8c-->
$D^\star = \lambda$ 를 :eqref:`eq_gan_rp` 에 직접 대입하면 명시적 기댓값 형태도 얻을 수 있습니다:

<!--en:2d7c6be6-->
또한 쌍 공간 위의 상호 정보량 항등식 $\mathrm{JS}(P, Q) = I((a_1, a_2); y)$ (:numref:`sec_basic_gan`)에 의해 순서 레이블 $y \in \{0, 1\}$ 을 가진 무작위 순서쌍 $(a_1, a_2)$ 에 대해 다음이 성립합니다:

<!--en:efe739f7-->
### 정보 부등식 경계

<!--en:85a970cb-->
:eqref:`eq_gan_rp_mi` 의 항등식을 이용하면 $d_{\mathrm{Rp}}(p, q)$ 를 $\mathrm{JS}(p, q)$ 와 직접 연결할 수 있습니다. 무작위 순서쌍의 각 주변 원소 $a_k$ 는 분포 $m = (p+q)/2$ 를 따르며 순서 레이블 $y$ 에 대해 $I(a_k; y) = \mathrm{JS}(p, q)$ nat의 정보를 담고 있는 한편, $y$ 가 주어졌을 때 $a_1$ 과 $a_2$ 는 조건부 독립입니다($H(a_2 \mid a_1, y) = H(a_2 \mid y)$). 상호 정보량의 연쇄 법칙에 의해 다음이 성립합니다:

<!--en:df9aaac2-->
$I(a_2; y \mid a_1) \geq 0$, $I(a_1; a_2) \geq 0$, $d_{\mathrm{Rp}}(p, q) \leq \log 2$ 이므로 다음의 촘촘한 샌드위치 부등식을 얻습니다:

<!--en:10136a66-->
평형 근처($q \to p$)에서는 $\mathrm{JS}(p, q)$ 가 $p - q$ 의 2차항인 반면 $I(a_1; a_2)$ 는 4차항이므로 $d_{\mathrm{Rp}}(p, q) \approx 2\,\mathrm{JS}(p, q)$ 가 됩니다(:exref:`ex_relativistic-gap-twice-js` 참조). $p$ 와 $q$ 의 지지집합이 서로소일 때는 $\mathrm{JS}(p, q)$ 와 $d_{\mathrm{Rp}}(p, q)$ 모두 $\log 2$ 에서 포화됩니다.

<!--en:320e9bf1-->
## 순위 매김과 모드 커버리지

<!--en:2426c181-->
### 상대론적 순위 가중치

<!--en:6917859b-->
$x' = G(z)$ 를 통해 생성자 매개변수 $\theta$ 에 대해 $\Phi(D)$ 를 미분하면 다음을 얻습니다:

<!--en:bbf42228-->
포화 영합 정식화($\Phi$ 최소화)에서는 생성된 각 샘플이 무작위 추출한 실제 샘플 $x \sim p$ 보다 $x'$ 이 앞설 완화된 확률인 가중치 $w_{\textrm{Rp}}(x')$ 로 $\nabla_\theta D(G(z))$ 를 따라 밀립니다. 비포화 정식화(`rpgan_loss_G`, $-\mathbb{E}[\log \sigma(D(x') - D(x))]$ 최소화)에서는 가중치가 $1 - w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x) - D(x'))]$ 가 됩니다. $D(x')$ 를 오직 0과만 비교하는 단일 샘플 가중치 $\sigma(\pm D(x'))$ 와 달리 상대론적 가중치는 $D(x')$ 를 실제 점수 $D(x)$ 의 분포와 비교하며 $D$ 의 상수 이동에 불변입니다.

<!--en:64e667b5-->
### 고정 페어링 대 전체 쌍 지형

<!--en:af38e704-->
쌍별 순위 매김은 모드 누락 국소 최솟값들을 없애 줄까요? :citet:`Sun.Fang.Schwing.2020` 의 연구는 정확한 최적 반응 크리틱 $D$ 에서 평가한 서로 다른 실제 점 $n$ 개($x_1, \ldots, x_n$)와 자유롭게 움직이는 생성 점 $n$ 개($x'_1, \ldots, x'_n$)의 이산 환경을 분석했습니다:

<!--en:c88714c2-->
여기서 $\mathcal{E}_{\mathrm{GAN}}$ 은 고전적 단일 샘플 목적 함수이고, $\mathcal{E}_{\mathrm{diag}}$ 는 실제 점 $x_i$ 가 생성 점 $x'_i$ 와 영구적으로 짝지어진 *고정 페어링*(fixed-pairing) 목적 함수이며, $\mathcal{E}_{\mathrm{all}}$ 은 전체 $n^2$ 개 실제–생성 쌍에 대해 평균을 냅니다. 모든 $x'_i$ 가 실제 점들 위에 안착하되 적어도 두 개가 겹쳐 일부 실제 점을 덮지 못한 채 남기는 배치를 *충돌*(collision)이라 부릅니다. :citet:`Sun.Fang.Schwing.2020` 의 연구는 모든 충돌($n^n - n!$ 개)이 $\mathcal{E}_{\mathrm{GAN}}$ 의 순국소 최솟값인 반면 $\mathcal{E}_{\mathrm{diag}}$ 에는 모든 충돌로부터 전역 최솟값 $-\log 2$ 로 이어지는 비증가 탈출 경로가 존재함을 증명했습니다.

<!--en:cf90bd07-->
$n = 2$ 와 $n = 3$ 에서 이를 직접 확인할 수 있습니다. 경험적 분포 $\hat p$ 와 $\hat q$ 에 대해 $\mathcal{E}_{\mathrm{GAN}} = \mathrm{JS}(\hat p, \hat q) - \log 2$, $\mathcal{E}_{\mathrm{all}} = \mathrm{JS}(\hat p \otimes \hat q, \hat q \otimes \hat p) - \log 2$ 인 반면, $\mathcal{E}_{\mathrm{diag}}$ 는 순환(cycle) 위에 놓인 유향 간선 $i \to \text{gen}[i]$ 비율에 $-\log 2$ 를 곱한 값과 같습니다(:exref:`ex_relativistic-random-repairing` 참조).

<!--en:a052f601-->
$x'_2$ 를 $0$ 에서 $0.1$ 로 옮기면 고전적 손실과 전체 쌍 손실은 둘 다 증가하여 충돌 `[0, 0]`이 양쪽 모두에서 순국소 최솟값임을 확인해 주는 반면, 고정 페어링 손실은 $-\frac{1}{2}\log 2$ 로 변하지 않습니다. $n^n$ 개 배치 전체를 체계적으로 점검하기 위해 `count_bad_minima(n)`은 `small_moves(gen)`의 국소 교란들에 맞서 모든 할당을 시험합니다:

<!--en:351b1bc5-->
$n \in \{2, 3\}$ 에 대해 `count_bad_minima`를 실행하면 각 목적 함수 아래 준최적 순국소 최솟값의 개수를 이론적 충돌 개수 $n^n - n!$ 과 비교할 수 있습니다:

<!--en:108672dd-->
결정적으로 이 전수 조사는 고정 결합 손실 $\mathcal{E}_{\mathrm{diag}}$ 에는 충돌 최솟값이 0개인 반면 전체 쌍 손실 $\mathcal{E}_{\mathrm{all}}$ 에는 $\mathcal{E}_{\mathrm{GAN}}$ 과 똑같이 $n^n - n!$ 개의 충돌 최솟값이 모두 존재함을 보여 줍니다. 표준 미니배치 훈련은 매 스텝 독립적인 실제 미니배치와 생성 미니배치를 다시 샘플링하므로 무작위 페어링에 대한 기대 목적 함수는 $\mathcal{E}_{\mathrm{diag}}$ 가 아니라 $\mathcal{E}_{\mathrm{all}}$ 이 됩니다(:exref:`ex_relativistic-random-repairing` 참조). 따라서 :citet:`Sun.Fang.Schwing.2020` 의 지형 정리는 고정 1대1 결합에만 적용되며 미니배치 RpGAN의 모드 커버리지 이점은 실험으로 직접 검증해야 합니다(:numref:`sec_gan_convergence`).

<!--en:b7bf1cc2-->
### 훈련에서의 포화 대 비포화 페어링

<!--en:24b2d63c-->
포화 생성자 손실($\Phi$)과 비포화 생성자 손실(`rpgan_loss_G`)은 둘 다 전역 최솟값 $q = p$ 를 공유합니다. :numref:`subsec_gan_objectives_testbed` 의 3모드 가우스 혼합 벤치마크처럼 $p$ 와 $q$ 가 이미 겹쳐 있을 때는 두 변형 모두 천분의 몇 nat 이내로 수렴합니다:

<!--en:2288bd7b-->
두 실험군 모두 천분의 몇 nat 이하로 잘 맞춥니다. 비포화 실행들은 :numref:`sec_gan_objectives` 의 로지스틱 손실과 마찬가지로 스텝 2,200과 2,600 사이에서 0.01 nat 아래로 내려가 페어링이 적합도를 전혀 잃지 않으며, 데이터 근처에서 가중치가 작지 않은 포화 실행들은 모든 실행에서 스텝 1,800에 먼저 기준선을 통과합니다.

<!--en:2b05de8b-->
하지만 생성자가 데이터에서 멀리 떨어진 채 출발할 때(:numref:`subsec_gan_objectives_separated_start` `d2l.train_shift`의 $\theta_0 = 6$)는 모든 생성 샘플이 모든 실제 샘플보다 훨씬 낮은 순위를 받아($D(x') \ll D(x)$) 포화 순위 가중치 $w_{\textrm{Rp}}(x')$ 가 0으로 내몰립니다:

<!--en:b9dc8c9e-->
$\theta_0 = 6$ 에서 출발하면 포화 페어링 생성자는 그레이디언트 중앙값이 $5 \times 10^{-4}$ 미만이어서 1,500스텝 뒤에도 $\theta \approx 6.00$ 에 갇혀 있는 반면, 비포화 페어링 생성자(`rpgan_loss_G`)는 $\sim 3$ 크기의 그레이디언트를 받아 모든 시드에서 스텝 330 부근에 $|\theta| < 0.5$ 에 도달합니다. 따라서 이 장의 나머지 부분 전반에서는 비포화 페어링 손실을 사용합니다.

<!--en:30ac03ff-->
## 요약

<!--en:637dea50-->
상대론적 페어링 목적 함수(RpGAN)는 실제 샘플을 생성 샘플보다 위에 매기는 Bradley–Terry 로그 가능도 $\Phi(D) = \mathbb{E}_{x \sim p, x' \sim q}[\log \sigma(D(x) - D(x'))]$ 를 최대화하여 가산 상수 차이를 제외하고 로그 밀도비 $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$ 를 복원합니다. $(a_1, a_2)$ 를 곱공간 $\mathcal{X} \times \mathcal{X}$ 로 리프팅하면 보정된 최적값 $d_{\mathrm{Rp}}(p, q) = \sup_D \Phi(D) + \log 2$ 는 $\mathrm{JS}(p \otimes q, q \otimes p) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ 와 같으며 $\mathrm{JS}(p, q) \leq d_{\mathrm{Rp}}(p, q) \leq \min(2\,\mathrm{JS}(p, q), \log 2)$ 를 만족합니다. 영구적 1대1 결합 $\mathcal{E}_{\mathrm{diag}}$ 는 최적 반응 크리틱에서 이산 모드 누락 충돌 최솟값들을 제거하지만, 독립 미니배치 재샘플링은 전체 쌍 목적 함수 $\mathcal{E}_{\mathrm{all}}$ 로 평균 회귀하여 그 최솟값들을 그대로 남깁니다. 마지막으로 생성 샘플이 데이터에서 멀리 떨어져 있을 때 포화 순위 가중치 $w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x') - D(x))]$ 는 소실되는 반면 비포화 가중치 $1 - w_{\textrm{Rp}}(x')$ 는 $1$ 근처에 머물며 생성자 그레이디언트를 보존합니다.

<!--en:2294243a-->
## 연습 문제

<!--en:d378be3e-->
1. [code] **포화 및 비포화 순위 가중치**. 데이터 분포 $p = (0.35, 0.25, 0.20, 0.12, 0.08)$ 과 생성자 분포 $q = (0.02, 0.05, 0.13, 0.30, 0.50)$ 을 가진 5상태 이산 공간을 고려하십시오.
    1. 2상태 셀의 `js`를 사용해 $\mathrm{JS}(p, q)$ 와 $d_{\mathrm{Rp}}(p, q)$ 를 계산하고 25개 쌍 상태 위의 $\mathrm{JS}(P, Q)$ 가 $D = \lambda$ 에서의 $\sup_D \Phi(D) + \log 2$ 와 일치함을 확인하십시오(약 $\approx 0.234$ 및 $0.377$).
    1. $D = \lambda$ 아래 각 상태에서 포화 가중치 $w_{\mathrm{Rp}}$ (:eqref:`eq_gan_rp_weights`)와 비포화 가중치 $1 - w_{\mathrm{Rp}}$ 를 평가하고 각각의 $q$-기댓값을 비교하십시오.
    1. $D = \lambda$ 에서 $\mathbb{E}_{x' \sim q}[w_{\mathrm{Rp}}(x')] = \iint \frac{P Q}{P + Q}\, da_1\, da_2 \leq \tfrac12$ 이고 등호는 $q = p$ 일 때 그리고 그때만 성립하며 $p$ 와 $q$ 의 지지집합이 분리될 때 0으로 소실됨을 보이십시오.
    1. 초기 오프셋 `theta0` $\in \{1, 2, 3, 4\}$(각 세 시드)에서 페어링 크리틱과 두 생성자 손실로 `d2l.train_shift`를 실행해 포화 생성자가 멈추는 분리 거리를 찾으십시오.
   :exlabel:`ex_relativistic-zero-sum-weights`

<!--en:d3b008b1-->
1. **$d_{\mathrm{Rp}}$ 와 $2\,\mathrm{JS}(p, q)$ 사이의 간격**. ● :eqref:`eq_gan_rp_mi` 의 무작위 순서쌍 $(a_1, a_2)$ 와 순서 레이블 $y$ 를 고려하십시오.
    1. $y$ 가 주어졌을 때 $a_1$ 과 $a_2$ 가 조건부 독립이고 $k \in \{1, 2\}$ 에 대해 $I(a_k; y) = \mathrm{JS}(p, q)$ 임을 보이십시오.
    1. $p$ 와 $q$ 의 지지집합이 서로소일 때 쌍 혼합 분포 $\tfrac12(P + Q)$ 로부터 직접 $I(a_1; a_2)$ 를 계산하고 $I(a_1; a_2) = \mathrm{JS}(p, q) = \log 2$ 임을 확인하십시오.
    1. $\mathbb{E}_p[v] = 0$ 인 국소 교란 $q = p\,(1 + \epsilon v)$ 에 대해 $\mathrm{JS}(p, q) = \Theta(\epsilon^2)$ 인 반면 $I(a_1; a_2) = \Theta(\epsilon^4)$ 이어서 $\epsilon \to 0$ 일 때 $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q) \to 2$ 임을 보이십시오.
    1. :exref:`ex_relativistic-zero-sum-weights` 의 5상태 분포 위에서 수치적으로 $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ 임을 확인하십시오.
   :exlabel:`ex_relativistic-gap-twice-js`

<!--en:90c57ade-->
1. **두 가우스 분포**. $\mathbb{R}^d$ 위에서 $p = \mathcal{N}(0, I_d)$ 이고 $q = \mathcal{N}(\mu, I_d)$ 라 합시다.
    1. $\lambda(x)$ 가 $x$ 의 아핀 함수이고 :eqref:`eq_gan_rp_explicit` 의 $u = \lambda(x') - \lambda(x)$ 가 가우스 분포를 따름을 보인 뒤 평균과 분산을 구하십시오.
    1. $\mathrm{JS}(p, q)$ 를 같은 형태로 표현하고 모든 $\mu$ 에 대해 $\mathrm{JS}\big(p, \mathcal{N}(c\mu, I_d)\big) = d_{\mathrm{Rp}}(p, q)$ 를 만족하는 스케일링 상수 $c$ 를 구하십시오.
    1. $\|\mu\| \in \{0.1, 1, 2, 4\}$ 에 대해 1차원 구적법으로 $d_{\mathrm{Rp}}(p, q)$ 와 $\mathrm{JS}(p, q)$ 를 평가하고 그 비율을 국소 극한 및 큰 분리 극한과 비교하십시오.
   :exlabel:`ex_relativistic-two-gaussians`

<!--en:56c1a17f-->
1. **쌍 크리틱의 분리 가능성**. ● :eqref:`eq_gan_rp` 의 $\log \sigma$ 를 일반 오목 보수 $\ell$ 로 바꾸어 $\Phi_\ell(D) = \mathbb{E}_{x \sim p, x' \sim q}[\ell(D(x) - D(x'))]$ 로 둡시다.
    1. 최소제곱 보수 $\ell(t) = -(1 - t)^2$ 에 대해 $\mathcal{X} \times \mathcal{X}$ 위의 비제약 최적 쌍 크리틱이 $\eta = P/(P + Q)$ 에 대해 $2\eta - 1 = \tanh\big(\tfrac{\lambda(a_1) - \lambda(a_2)}{2}\big)$ 이어서 $D(a_1) - D(a_2)$ 형태로 가산 분리되지 않음을 보이십시오.
    1. :exref:`ex_relativistic-zero-sum-weights` 의 5상태 예제에서 비제약 쌍 최적해와 $\sup_{D \in \mathbb{R}^5} 2\,\Phi_\ell(D)$ 사이의 간격을 계산하십시오.
    1. 불균형 순서 사전 확률 $\alpha \neq \tfrac12$ 을 쓴 로지스틱 보수 아래에서 베이즈 최적 쌍 크리틱을 유도하고 이에 도달하려면 차이 함수족 $D(a_1) - D(a_2)$ 를 어떻게 확장해야 하는지 보이십시오.
   :exlabel:`ex_relativistic-separability-choice-loss-replace`

<!--en:bc16e062-->
1. [code] **고정 결합 대 무작위 재페어링**. ●●
    1. $\mathcal{E}_{\mathrm{diag}}$ 용 `losses`에 쓰인 순환 규칙을 증명하십시오. 즉 임의의 유향 비순환 간선에서는 크리틱이 $D(x_i) - D(x'_i) \to +\infty$ 로 만들어 손실이 0으로 사라지는 반면, $k$-순환 둘레에서는 차이들의 합이 0이어서 $\log \sigma$ 의 오목성에 의해 동일 점수에서 최댓값 $-k\log 2$ 를 갖습니다.
    1. `count_bad_minima`를 $n = 4$(256개 배치)로 확장하고 $\mathcal{E}_{\mathrm{GAN}}$, $\mathcal{E}_{\mathrm{all}}$, $\mathcal{E}_{\mathrm{diag}}$ 의 개수를 확인하십시오.
    1. 순열 평균 최적 반응 목적 함수 $\frac{1}{n!} \sum_\pi \sup_D \frac{1}{n} \sum_i \log \sigma(D(x_i) - D(x'_{\pi(i)}))$ 를 정의하고 $n = 3$ 에 대해 준최적 순국소 최솟값 개수를 세십시오. 이 체제를 수많은 무작위 페어링 미니배치에 걸쳐 느리게 적응하는 크리틱($\mathcal{E}_{\mathrm{all}}$ 과 마주함)과 비교하십시오.
   :exlabel:`ex_relativistic-random-repairing`

<!--en:adb62eb1-->
[토론](https://d2l.discourse.group/t/36810)

<!--en:6b6051e4-->
상대론적 목적 함수와 쌍별 순위 매김<br>**Bradley–Terry 페어링 크리틱 · 이동 불변성 · 곱측도 JS 발산 · 정보 부등식 경계 · 고정 대 무작위 페어링 지형**

<!--en:fa64a2ec-->
::: {.slide title="절대 임곗값에서 쌍별 순위 매김으로"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:1e28327e-->
단일 샘플 판별자는 고정된 0 임곗값 대비 각 관측 $x$ 를 채점하는 반면($D(x) \gtrless 0$), RLHF의 Bradley–Terry 보상 모델 같은 쌍별 선호 모델은 점수 차이로부터 두 후보 중 어느 쪽이 더 나은지 예측한다:

<!--en:5088f224-->
- **점수 이동에 취약한 임곗값**: 실제 샘플과 생성 샘플의 상대적 순서는 바뀌지 않았더라도 모든 크리틱 점수에 상수 $b$ 를 더하면 $0$ 기준 단일 샘플 판정이 뒤집힌다.

<!--en:a1121de6-->
- **상대론적 페어링(RpGAN; Jolicoeur-Martineau, 2019)**: 실제 샘플 $x \sim p$ 와 생성 샘플 $x' \sim q$ 를 짝짓고 차이 $D(x) - D(x')$ 로부터 어느 원소가 실제인지 예측한다.

<!--en:0bfa90d6-->
- **세 가지 핵심 질문**: (1) 최적 순위기도 여전히 $\lambda(x) = \log(p(x)/q(x))$ 를 추정하는가? (2) 어떤 발산을 측정하는가? (3) 쌍별 순위 매김은 언제 모드 붕괴를 막아 주는가?

<!--en:5720a4f4-->
::: {.slide title="Bradley–Terry 페어링 목적 함수(RpGAN)"}

<!--en:4704b0ac-->
[정식화와 구현]{.kicker}

<!--en:c1ec06c7-->
$x \sim p$, $x' \sim q$ 인 독립 쌍 $(x, x')$ 가 주어졌을 때 상대론적 페어링 목적 함수는 **Bradley–Terry 가능도** $\sigma(D(x) - D(x'))$ 로 $x$ 가 $x'$ 보다 앞설 확률을 모델링한다:

<!--en:e37eeb14-->
- 크리틱은 $\Phi(D)$ 를 최대화하고(정렬된 미니배치 쌍 $(x_i, x'_i)$ 에 걸쳐 $-\Phi(D) = \mathbb{E}[\operatorname{softplus}(D(x') - D(x))]$ 최소화), 실전 비포화 생성자 손실 `rpgan_loss_G`는 두 인자를 맞바꾼다:

<!--en:fd363a8e-->
::: {.slide title="이동 불변성과 최적 페어링 크리틱"}

<!--en:8fc0c5eb-->
[최적성 정리]{.kicker}

<!--en:e8eaf26e-->
- **이동 불변성**: 임의의 상수 $b \in \mathbb{R}$ 에 대해 $\Phi(D + b) = \Phi(D)$ 이다. 개별 점수 $D(x')$ 의 부호는 임의적이므로 **쌍별 순위 정확도** $P(D(x) > D(x'))$ 를 관찰해야 한다.

<!--en:c123e5dc-->
- **유일한 최적 순위기**: $\log \sigma$ 가 강오목 함수이므로 범함수 도함수 $\delta \Phi / \delta D(t)$ 를 0으로 두면 가산 이동 $c$ 차이를 제외하고 유일하게 $D^\star(x) = \lambda(x) + c$ 가 결정된다.

<!--en:384990e3-->
::: {.slide title="풀이 예제: 2상태 공간에서의 쌍별 순위 매김"}

<!--en:b1fd6283-->
[구체적 계산]{.kicker}

<!--en:b6177ede-->
$p = (0.8, 0.2)$, $q = (0.2, 0.8)$ 인 2상태 공간 $\{0, 1\}$ 에서 곱분포 $P = p \otimes q$(실제 샘플 먼저)를 $Q = q \otimes p$(실제 샘플 나중)와 비교하자:

<!--en:5a7ad8de-->
| 순서쌍 $(a_1, a_2)$ | $(0, 0)$(동점) | $(1, 1)$(동점) | $(0, 1)$(혼합) | $(1, 0)$(혼합) |

<!--en:8ddcabeb-->
| **$P = p \otimes q$ (실제 먼저)** | $0.16$ | $0.16$ | **$0.64$** | $0.04$ |

<!--en:84b72ec3-->
| **$Q = q \otimes p$ (실제 나중)** | $0.16$ | $0.16$ | $0.04$ | **$0.64$** |

<!--en:eb156980-->
- 동점 쌍 $(0, 0)$ 과 $(1, 1)$ 은 순서 정보가 0인 반면 혼합 쌍 $(0, 1)$ 은 사후 확률 $\frac{0.64}{0.64 + 0.04} = \frac{16}{17} \approx 94.1\%$(단일 샘플의 $80\%$ 대비)로 실제 원소를 식별한다.

<!--en:2a3ddb1d-->
- $D^\star(0) - D^\star(1) = \lambda(0) - \lambda(1) = \log 16$ 에서 이득 $\sup_D \Phi(D) + \log 2 \approx 0.319$ nat는 $\mathrm{JS}(P, Q)$ 와 같다($\mathrm{JS}(p, q) \approx 0.193$ nat보다 $1.66\times$ 큼):

<!--en:22143f9d-->
::: {.slide title="곱공간 리프팅: 차이만으로 충분한 이유"}

<!--en:38fb7b94-->
[리프팅 보조정리]{.kicker}

<!--en:07bca067-->
- **곱공간 로그 손실 게임**: 순서쌍 $(a_1, a_2)$ 를 $P = p \otimes q$(실제 먼저) 대 $Q = q \otimes p$(실제 나중)에서 뽑은 단일 표본으로 본다.

<!--en:dfad0bd0-->
- **제약 손실 0**: 비제약 쌍 최대화점 $\mathcal{D}^\star(a_1, a_2) = \lambda(a_1) - \lambda(a_2)$ 가 이미 차이 형태이므로 크리틱을 $\mathcal{D}(a_1, a_2) = D(a_1) - D(a_2)$ 로 제한해도 정확한 상한 $V_{P,Q} = 2\,\Phi(D)$ 를 달성한다.

<!--en:b6f033e4-->
::: {.slide title="정리: 보정된 페어링 발산"}

<!--en:fab0cf90-->
[곱공간 젠센–섀넌]{.kicker}

<!--en:1096a682-->
- **엔트로피 및 명시적 기댓값 형태**: $H(\frac{1}{2}(p \otimes q + q \otimes p)) - H(p) - H(q) = \log 2 - \mathbb{E}_{p,q}[\log(1 + \frac{q(x)p(x')}{p(x)q(x')})]$ 와 같다.

<!--en:d60f9f9b-->
- **상호 정보량 해석**: 순서 레이블 $y \in \{0, 1\}$ 을 가진 무작위 순서쌍 $(a_1, a_2)$ 에 대해 $d_{\mathrm{Rp}}(p, q) = I((a_1, a_2); y)$ 는 어느 원소가 실제인지에 관해 쌍이 담고 있는 정보량이다.

<!--en:ac634560-->
::: {.slide title="정보 부등식 경계: d_Rp와 JS 비교"}

<!--en:63971820-->
[상호 정보량의 연쇄 법칙]{.kicker}

<!--en:b25b22fe-->
- **평형 근처($q \to p$)**: 중복 정보 $I(a_1; a_2) = \Theta(\|p - q\|^4)$ 가 $\mathrm{JS}(p, q) = \Theta(\|p - q\|^2)$ 보다 빠르게 사라지므로 $d_{\mathrm{Rp}}(p, q) \approx 2\,\mathrm{JS}(p, q)$ 이다.

<!--en:80302fd1-->
- **일반 샌드위치 부등식**: $\mathrm{JS}(p, q) \le d_{\mathrm{Rp}}(p, q) \le \min(2\,\mathrm{JS}(p, q), \log 2)$ 를 만족하며 서로소 지지집합에서는 여전히 $\log 2$ 에서 포화된다.

<!--en:7f9bbdc9-->
::: {.slide title="생성자 업데이트에서의 상대론적 순위 가중치"}

<!--en:53d1dafc-->
[샘플별 그레이디언트 가중]{.kicker}

<!--en:b00f11f1-->
- **포화 대 비포화 순위 가중치**: $w_{\textrm{Rp}}(x')$ 는 실제 데이터 $x \sim p$ 대비 $x'$ 의 기대 승리 확률이며, `rpgan_loss_G`는 $D(x') \ll D(x)$ 일 때 $1 - w_{\textrm{Rp}}(x') = \mathbb{E}_p[\sigma(D(x) - D(x'))] \approx 1$ 을 쓴다.

<!--en:39568240-->
- **이동 불변 비교**: 고정된 0 임곗값이 아니라 실제 점수 $D(x)$ 의 실시간 분포와 $D(x')$ 를 비교한다.

<!--en:facbc8de-->
::: {.slide title="이산 모드 커버리지 지형: 세 가지 목적 함수"}

<!--en:987570b1-->
[Sun, Fang, Schwing 분석]{.kicker}

<!--en:ef6f19f6-->
- **세 가지 결합 체제**: $\mathcal{E}_{\mathrm{GAN}} = \mathrm{JS}(\hat{p}, \hat{q}) - \log 2$(단일 샘플), $\mathcal{E}_{\mathrm{diag}}$(영구 1대1 결합 $x_i \leftrightarrow x'_i$), $\mathcal{E}_{\mathrm{all}} = d_{\mathrm{Rp}}(\hat{p}, \hat{q}) - \log 2$(전체 $n^2$ 쌍).

<!--en:17c54863-->
- **충돌($n^n - n!$ 개 배치)**: 모든 $x'_i$ 가 실제 점 $\{x_1, \ldots, x_n\}$ 위에 놓이되 최소 두 개가 겹쳐 일부 실제 모드가 덮이지 않은 채 남는 상태이다.

<!--en:a8a71a1b-->
::: {.slide title="충돌에서 벗어나기: 고정 대 전체 쌍"}

<!--en:19d5f5e9-->
[유향 그래프의 순환 규칙]{.kicker}

<!--en:08e935b0-->
고정 페어링 $\mathcal{E}_{\mathrm{diag}}$ 아래에서 각 실제 인덱스 $i$ 로부터 짝지어진 생성 점 $x'_i$ 위치로 유향 화살표를 그리자. 임의의 유향 순환 둘레에서는 점수 차이 합 $\sum (D(x_i) - D(x'_i)) = 0$ 이 상쇄되므로 $\log\sigma$ 의 오목성이 동점 점수(순환 간선당 $-\log 2$)를 강제하고, 비순환 화살표에서는 $D(x_i) - D(x'_i) \to +\infty$ 가 $0$ 을 달성한다:

<!--en:7f3ea63d-->
- 두 생성 점이 $x_1$ 에 충돌한 상태(`[0, 0]`)에서 $x'_2$ 가 $x_2$ 쪽으로 한 발 벗어나면(`[0, 0.1]`) $\mathcal{E}_{\mathrm{GAN}}$ 과 $\mathcal{E}_{\mathrm{all}}$ 은 둘 다 순**증가**하여($-0.477$ 과 $-0.347$ 에서 $-0.347$ 과 $-0.173$ 으로) $x'_2$ 를 충돌 지점에 가둔다.

<!--en:d7661e01-->
- 고정 페어링 $\mathcal{E}_{\mathrm{diag}}$ 아래에서는 자기 루프 $1 \to 1$ 이 $-\log 2$ 동점으로 유지되고 비순환 간선 $2 \to x'_2$ 가 $0$ 에 머물러 $x_2$ 에 닿기 전까지 손실이 $-0.5\log 2 \approx -0.347$ 로 **완전히 평평하게** 유지된다.

<!--en:c7e13e66-->
::: {.slide title="준최적 충돌 최솟값 전수 조사"}

<!--en:ea5dd031-->
[고정 결합 대 미니배치 재페어링]{.kicker}

<!--en:a97188e2-->
$\{0, \ldots, n-1\}^n$($n = 2, 3$)의 모든 할당에 걸쳐 순국소 최솟값인 충돌 개수를 집계한다:

<!--en:d13cacf2-->
::: {.slide title="미니배치 훈련이 전체 쌍 충돌과 마주하는 이유"}

<!--en:e623fc07-->
[실전 함정]{.kicker}

<!--en:8a452706-->
- **Sun 외(2020)가 증명한 사실**: 고정 1대1 결합 목적 함수 $\mathcal{E}_{\mathrm{diag}}$ 는 유향 순환 밖에 있는 충돌 점 $x'_i$ 가 평평한 고원을 따라 $x_i$ 로 이동할 수 있어 준최적 충돌 국소 최솟값이 **$0$** 개이다($n^n - n!$ 개 대비 $0$ 개).

<!--en:1dc1d638-->
- **미니배치 재페어링에서 벌어지는 일**: 매 스텝 $p$ 와 $q$ 에서 독립 미니배치를 새로 뽑으면 무작위 페어링에 대해 평균이 취해져($n^n - n!$ 개 충돌 최솟값을 모두 유지하는) **전체 쌍 기댓값** $\mathcal{E}_{\mathrm{all}} = d_{\mathrm{Rp}}(\hat{p}, \hat{q}) - \log 2$ 를 평가하게 된다.

<!--en:3bb4f5ae-->
- **시사점**: §{sec_gan_convergence}의 25-가우스 $2 \times 2$ 실험은 페어링 단독이 아니라 $R_1 + R_2$ 그레이디언트 페널티가 모드 커버리지를 이끈다는 사실을 확인해 준다.

<!--en:bb42fd8a-->
::: {.slide title="데이터 근처에서의 포화 대 비포화 페어링"}

<!--en:b06a0c81-->
[중첩 혼합 벤치마크]{.kicker}

<!--en:6a6444c0-->
3성분 2차원 가우스 혼합 벤치마크($\mathrm{JS}(p, q_0) = 0.529$ nat)처럼 $p$ 와 $q$ 가 이미 겹쳐 있을 때는 포화 페어링 생성자 손실($\min_G \Phi(D)$, 가중치 $w_{\textrm{Rp}}$)과 비포화 페어링 손실(`rpgan_loss_G`, 가중치 $1 - w_{\textrm{Rp}}$) 모두 천분의 몇 nat 이내로 수렴한다:

<!--en:63532489-->
- 데이터 분포 근처에서는 생성 샘플이 실제 샘플보다 자주 앞서므로($w_{\textrm{Rp}}(x') \approx \frac{1}{2}$) 어느 가중치도 포화되지 않으며 오히려 포화 실험군이 $\mathrm{JS} < 0.01$ nat를 약간 더 일찍 돌파한다(스텝 $1{,}800$ 대 $2{,}200\text{--}2{,}600$).

<!--en:8b6caa9a-->
::: {.slide title="6단위 떨어진 출발: 멈춰 버리는 포화 페어링"}

<!--en:a50ee01c-->
[분리된 출발 벤치마크]{.kicker}

<!--en:5e65481b-->
1차원 가우스 이동 문제($p = \mathcal{N}(0, 1)$, $q_\theta = \mathcal{N}(\theta, 1)$)에서 데이터로부터 멀리 떨어진 $\theta_0 = 6.0$ 으로 초기화하면 모든 생성 샘플이 모든 실제 샘플보다 훨씬 낮은 순위를 받아($D(x') \ll D(x)$) $w_{\textrm{Rp}}(x') = \mathbb{E}_p[\sigma(D(x') - D(x))] \to 0$ 이 된다:

<!--en:3e06eb82-->
**항상 `rpgan_loss_G`를 쓰는 이유**: $\theta_0 = 6.0$ 에서 포화 페어링 생성자는 $5 \times 10^{-4}$ 미만의 그레이디언트 중앙값을 받아 $1{,}500$ 스텝 뒤에도 $\theta = 6.00$ 에 갇히는 반면, 비포화 페어링 생성자($1 - w_{\textrm{Rp}} \approx 1$)는 $\approx 3.1$ 그레이디언트를 받아 스텝 $330$ 부근에 $|\theta| < 0.5$ 에 도달한다.

<!--en:c26da8a5-->
::: {.slide title="개념 점검: 상대론적 크리틱과 페어링"}

<!--en:929b7671-->
[이해도 점검]{.kicker}

<!--en:b4df2e32-->
상대론적 쌍별 목적 함수의 이해도를 점검해 보자:

<!--en:fcb90de7-->
1. **발산 비율 $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q)$ 의 거동**: 본문 2상태 예제에서 $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q) = 0.319 / 0.193 \approx 1.66$ 이었다. $q \to p$ 일 때 이 비율은 어떤 값에 다가가며 $p$ 와 $q$ 가 서로소 지지집합을 가질 때는 어떤 값에 다가가는가?

<!--en:64c370cc-->
2. **고정 페어링 아래의 탈출 경로**: 고정 페어링 $x_1 \leftrightarrow x'_1$, $x_2 \leftrightarrow x'_2$ 인 $n = 2$ 에서 두 생성 점이 $x_1$ 에 충돌했다고 하자($x'_1 = x'_2 = x_1$). 최적 반응 쌍 손실 $\mathcal{E}_{\mathrm{diag}}$ 는 얼마이며 $x'_2$ 가 $x_1$ 에서 $x_2$ 로 연속 이동할 때 어떻게 변하는가?

<!--en:557b98b6-->
**정답**:

<!--en:b401ae0b-->
1. $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ 에 의해 $q \to p$ 일 때 $I(a_1; a_2) = \Theta(\|p - q\|^4)$ $\ll$ $\mathrm{JS}(p, q) = \Theta(\|p - q\|^2)$ 이므로 비율은 **$2$** 에 다가간다. 서로소 지지집합에서는 $d_{\mathrm{Rp}}$ 와 $\mathrm{JS}$ 모두 $\log 2$ 에서 포화되므로 비율은 **$1$** 에 다가간다.

<!--en:7e2c3354-->
2. $x'_1 = x'_2 = x_1$ 에서 간선 $1 \to 1$ 은 1-순환을 이루어 $-\frac{1}{2}\log 2$ 를 기여하고 간선 $2 \to 1$ 은 비순환이어서 $0$ 을 기여하므로 $\mathcal{E}_{\mathrm{diag}} = -\frac{1}{2}\log 2 \approx -0.347$ 이다. $x'_2$ 가 빈 공간을 가로질러 $x_2$ 로 이동하는 내내 $\mathcal{E}_{\mathrm{diag}}$ 는 $-\frac{1}{2}\log 2$ 로 **완전히 평평하게** 유지되다가 $x'_2$ 가 $x_2$ 에 안착하는 순간(두 번째 1-순환 $2 \to 2$ 완성) $-\log 2$ 로 떨어진다.

<!--en:461ab958-->
::: {.slide title="개념 점검: 상대론적 크리틱과 페어링 (계속)"}

<!--en:929b7671-2-->
[이해도 점검]{.kicker}

<!--en:aa55925c-->
3. **개별 크리틱 점수 해석**: RpGAN 크리틱을 훈련한 뒤 생성 이미지 하나를 평가해 $D(x') = +3.5$ 를 얻었다. $D(x') > 0$ 이라는 사실이 크리틱이 $x'$ 을 생성 이미지보다 실제 이미지일 가능성이 높다고 분류함을 뜻하는가?

<!--en:23db34b8-->
**정답**:

<!--en:f14baebd-->
3. **아니다.** $\Phi(D + b) = \Phi(D)$ 가 이동 불변이므로 $D$ 의 영점 기준은 임의적이다. 오직 쌍별 차이 $D(x) - D(x')$(또는 순위 정확도 $P(D(x) > D(x'))$)만 의미를 갖는다.

<!--en:d3cb3134-->
::: {.slide title="요약: 상대론적 페어링 목적 함수"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:68e3f327-->
| 개념 / 성질 | 수학적 표현 | 고전적 로그 손실 GAN과의 관계 | 실전 시사점 |

<!--en:17f9a47a-->
| **Bradley–Terry 크리틱($\Phi$)** | $\Phi(D) = \mathbb{E}_{x \sim p,\, x' \sim q}[\log\sigma(D(x) - D(x'))]$ | 임곗값 $D(x) \gtrless 0$ 을 쌍 순위로 대체 | 상수 이동 $D \mapsto D + b$ 에 불변 |

<!--en:de2935c3-->
| **최적 순위 크리틱** | $D^\star(x) = \lambda(x) + c = \log \frac{p(x)}{q(x)} + c$ | 이동 $c$ 차이 제외 동일 로그 밀도비 | 부호 대신 쌍 정확도 $P(D(x) > D(x'))$ 관찰 |

<!--en:1c4fdadb-->
| **보정된 페어링 발산** | $d_{\mathrm{Rp}}(p, q) = \sup_D \Phi(D) + \log 2$ $= \mathrm{JS}(p \otimes q, q \otimes p)$ | $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ | $\mathrm{JS} \le d_{\mathrm{Rp}} \le \min(2\,\mathrm{JS}, \log 2)$; $\log 2$ 포화 |

<!--en:1f62d369-->
| **상대론적 순위 가중치** | $w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x') - D(x))]$ | 실제 분포 $D(x)$ 대비 $D(x')$ 비교 | 비포화 가중치 $1 - w_{\textrm{Rp}}(x')$ 사용(`rpgan_loss_G`) |

<!--en:d5857cf3-->
| **고정 대 전체 쌍 지형** | $\mathcal{E}_{\mathrm{diag}}$(고정 $x_i \leftrightarrow x'_i$) 대 $\mathcal{E}_{\mathrm{all}}$($n^2$ 쌍) | $\mathcal{E}_{\mathrm{diag}}$ 충돌 최솟값 $0$ 개; $\mathcal{E}_{\mathrm{all}}$ $n^n - n!$ 개 | 무작위 미니배치 재페어링은 $\mathcal{E}_{\mathrm{all}}$ 로 평균됨 |
