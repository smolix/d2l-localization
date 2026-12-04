<!--en:7902ddfd-->
# 더 읽을거리

<!--en:0f8c5028-->
이 절 끝의 목록에는 이번 장에서 다룬 내용을 보완하는 단행본과 강좌를 모았습니다. 그에 앞서 이 장에서 미처 다루지 못한 주제들을 먼저 짚어 봅니다. 장의 순서를 따라 각 짧은 항목은 앞서 다룬 기법의 한계에서 출발해 후속 문헌이 이를 어떻게 넘어서는지 설명합니다. 그중 부합 예측(conformal prediction)과 신뢰 수열(confidence sequences) 두 가지는 실제 실험의 까다로운 조건 아래에서 :numref:`sec_mdl-statistics` 의 구간과 검정을 보완해 주므로 실무에 즉시 유용합니다. VC 차원 같은 주제는 주로 이론적 관심을 끌며, 그레이디언트 잡음이 정말로 두꺼운 꼬리를 갖는지와 같은 일부 질문은 지금도 활발히 논쟁 중입니다. 책의 이후 내용은 이 절에 의존하지 않으므로 더 깊이 탐색하기 위한 지도로 삼으면 됩니다.

<!--en:4e312377-->
## 확률 모델

<!--en:f70877d7-->
분포에 대한 논의를 확장하는 세 가지 주제로 시작합니다. 이산 분포와 연속 분포 사이로 빠져나가는 미묘한 분포 부류, 분산이 무한한 평균들의 극한 법칙, 그리고 선택지들이 서로 비슷해 보일 때 나타나는 소프트맥스의 고전적인 기이한 성질입니다.

<!--en:3f2eee7e-->
### 점 질량도 밀도도 없는 분포

<!--en:e9632933-->
:numref:`sec_mdl-random_variables` 에서는 밀도를 갖는 확률 변수에는 점 질량(atom)이 없다고 언급하며 모든 분포를 이산 분포, 밀도를 갖는 연속 분포, 또는 둘의 혼합으로 다루었습니다. 놀랍게도 그 역은 성립하지 않습니다. 즉 점 질량이 없다는 사실만으로는 밀도의 존재가 보장되지 않습니다. 이유를 확인하기 위해 공정한 동전으로 각 자릿수를 독립적으로 골라 숫자 $0$ 과 $2$ 만 사용하여 $3$ 진법으로 $[0, 1]$ 안의 무작위 수를 만들어 봅시다. 이 수의 누적 분포 함수는 모든 곳에서 연속이므로 어느 한 점도 양의 확률을 갖지 않지만, 전체 질량은 총길이가 0인 칸토어 집합(Cantor set) 위에 놓입니다. 길이가 0인 집합 위에서 적분해 $1$ 이 될 수 있는 밀도 함수는 존재하지 않습니다.

<!--en:b67974c8-->
*르베그 분해*(Lebesgue decomposition)가 이 분류를 완성합니다. 실수 직선 위의 모든 확률 분포는 이산 부분, 밀도를 갖는 부분, 그리고 칸토어 분포와 같은 *특이 연속*(singular continuous) 부분의 혼합입니다. 밀도를 갖는다는 것은 정확히 길이에 대해 *절대 연속*(absolutely continuous)이라는 뜻이며, 이 경우 라돈–니코딤 정리(Radon–Nikodym theorem)가 밀도를 제공합니다. :citet:`Billingsley.1995` 에서는 이러한 측도론적 토대 위에서 확률론을 전개하며, 거기서는 기댓값이 분포에 대한 단일 적분이 되고 이번 장의 합과 적분은 그 두 가지 특수한 경우로 자연스럽게 나타납니다.

<!--en:b9156b2b-->
### 두꺼운 꼬리와 안정 법칙

<!--en:995d4630-->
:numref:`sec_mdl-random_variables` 에서 언급했듯 독립 코시 추출들의 평균은 정확히 똑같은 코시 분포를 따르며, :exref:`ex_mdl-random-variables-heavy-tail-averages` 에서는 멱법칙 꼬리를 갖는 변수들의 평균이 익숙한 $1/\sqrt{n}$ 속도보다 훨씬 느리게 안정됨을 보입니다. 가우시안 분포로 수렴하지 않는다면 이들은 어디로 수렴할까요? 꼬리 $P(|X| > x)$ 가 $0 < \alpha < 2$ 에 대해 $x^{-\alpha}$ 처럼 감쇠할 때는 분산이 무한대이며, 적절히 중심화한 합을 $\sqrt{n}$ 대신 $n^{1/\alpha}$ 로 나누면 *$\alpha$-안정*(alpha-stable) 법칙으로 수렴합니다. 코시 분포는 $\alpha = 1$ 인 대칭 안정 법칙이고, 가우시안 분포는 경계인 $\alpha = 2$ 에 자리합니다. :citet:`Gnedenko.Kolmogorov.1954` 에서 이러한 극한 법칙들의 고전 이론을 체계적으로 전개합니다.

<!--en:4875a291-->
딥러닝에서 두꺼운 꼬리는 :citet:`Simsekli.Sagun.Gurbuzbalaban.2019` 에서 $\alpha$-안정 분포로 모델링한 미니배치 그레이디언트 잡음과, 훈련된 가중치 행렬의 고윳값 스펙트럼(:cite:`Martin.Mahoney.2021`) 양쪽 모두에서 주목을 받아 왔습니다. 다만 신중하게 받아들일 필요가 있습니다. 이런 종류의 모든 경험적 주장은 꼬리 지수 $\alpha$ 추정에 기대고 있는데, 꼬리의 얼마나 먼 곳까지 들여다보느냐에 따라 추정치가 크게 달라질 수 있기 때문입니다.

<!--en:e9f6ae4a-->
### 선택 모델과 무관한 대안

<!--en:2709f438-->
:numref:`subsec_mdl-softmax-origins` 에서는 각 선택지의 점수에 독립 검벨 잡음을 더하여 소프트맥스를 유도했습니다. 그 독립성의 결과로 임의의 두 선택지 사이의 승산비 $p_i / p_j = e^{z_i - z_j}$ 는 목록에 있는 다른 모든 선택지를 무시합니다. 이 성질은 두 선택지가 거의 복제판에 가까워지는 순간 무너집니다. 승용차 운전과 빨간 버스 탑승을 절반씩 선택하는 통근자를 상상해 봅시다. 도시에 똑같은 파란 버스가 추가되더라도 통근자는 여전히 절반은 승용차를 몰고 나머지 절반을 두 버스에 나누어 타야 자연스럽습니다. 그러나 소프트맥스 아래에서는 세 선택지 모두가 확률 $\tfrac{1}{3}$ 을 받습니다.

<!--en:c3d6b8c6-->
비슷한 선택지들의 잡음이 서로 상관되도록 허용하면(중첩 로짓 모델이나 상관된 가우시안 잡음을 쓰는 프로빗 모델처럼) 닫힌 형태의 선택 확률을 포기하는 대신 승용차의 확률을 $\tfrac{1}{2}$ 근처에 유지할 수 있습니다. :citet:`McFadden.1974` 에서는 검벨 잡음으로부터 로짓 모델을 유도하면서 루스(Luce)의 *무관한 대안으로부터의 독립*(independence of irrelevant alternatives)이라 불리는 이 제약을 핵심 모델링 한계로 지목했습니다.

<!--en:89afc9a1-->
## 추정과 검정

<!--en:e1cc6019-->
:numref:`sec_mdl-statistics` 의 신뢰 구간과 가설 검정은 가우시안 근사, 오차에 대한 알려진 모델, 데이터를 보기 전에 고정한 표본 크기라는 세 가지 편의 장치에 기대고 있었습니다. 아래의 세 주제는 이러한 버팀목을 하나씩 내려놓을 때 어떤 일이 벌어지는지 보여 줍니다.

<!--en:5d8f1379-->
### 더 나은 부트스트랩 구간

<!--en:0649f53c-->
:numref:`sec_mdl-statistics` 의 단순 백분위수 부트스트랩은 재표집 추정치에 있는 통계적 편향이나 왜도를 그대로 물려받으므로, 소표본이나 비대칭 통계량에서는 실제 포함 확률이 명목 수준에 눈에 띄게 못 미칠 수 있습니다. 두 가지 개선법이 이 격차의 대부분을 메워 줍니다. *스튜던트화*(studentized) 부트스트랩은 $\hat\theta^*$ 자체 대신 자기 정규화 피벗 $(\hat\theta^* - \hat\theta)/\widehat{\textrm{se}}^*$ 를 재표집하며, *BCa*(편향 보정 및 가속, bias-corrected and accelerated) 구간은 편향과 함께 표준 오차가 $\theta$ 에 따라 변하는 방식까지 반영하여 백분위수 절단점을 이동시킵니다. 단측 구간의 경우 두 개선법 모두 포함 오차를 $1/\sqrt{n}$ 차수에서 $1/n$ 차수로 줄여 줍니다(:cite:`Hall.1992`). 수천 개의 테스트 샘플에서 정확도를 보고할 때는 굳이 필요하지 않지만, 작은 평가 세트나 오차율의 비율을 다룰 때는 즉시 진가를 발휘합니다. :citet:`DiCiccio.Efron.1996` 에서 이 기법들을 명쾌하게 개괄합니다.

<!--en:21c854e6-->
### 부합 예측

<!--en:3d46456b-->
훈련된 신경망은 점 예측을 내놓지만, 모수적 오차 모델을 가정하지 않는 한 포함 확률이 보장된 예측 구간을 제공하지는 않습니다. *분할 부합 예측*(split conformal prediction)은 모델링 가정을 아예 우회합니다. 따로 떼어 둔 $n$ 개의 보정 점(calibration points)을 사용하여 예를 들어 잔차 $|y - f(\mathbf{x})|$ 로 모델이 각 점을 얼마나 크게 빗나가는지 점수를 매깁니다. 그런 다음 새로운 입력이 들어오면 점수가 보정 점수들 중 $\lceil(n+1)(1-\alpha)\rceil$ 번째로 작은 값 이하인 모든 레이블을 반환합니다.

<!--en:ad73e69b-->
보정 점들과 테스트 점이 교환 가능하기만 하면, *어떤* 모델과 *어떤* 데이터 분포에 대해서도 결과 예측 집합은 최소 $1 - \alpha$ 의 확률로 참 레이블을 포함합니다. 증명은 순열 검정 이면의 대칭성과 똑같은 원리를 사용하는데, 교환 가능성 아래에서는 전체 $n + 1$ 개 점수 중 테스트 점수의 순위가 균등 분포를 따르기 때문입니다. 실무에서는 한 가지 단서가 중요합니다. 이 보장은 입력들에 대한 평균으로 성립할 뿐 개별 입력마다 조건부로 성립하지는 않습니다. :citet:`Vovk.Gammerman.Shafer.2022` 에서 전체 이론을 전개하며, :citet:`Angelopoulos.Bates.2023` 에서는 분류와 회귀 모두에 대한 코드를 곁들인 친절한 입문서를 제공합니다.

<!--en:69bbbe7a-->
### 신뢰 수열

<!--en:4a8e3d01-->
:numref:`sec_mdl-statistics` 의 $z$-검정은 단 하나의 결과를 보기도 전에 표본 크기 $n$ 을 미리 정했다고 가정합니다. 만약 실행 중인 실험을 매 배치마다 들여다보며 $p < 0.05$ 가 되는 순간 멈춘다면, 충분히 오래 지켜보기만 해도 거짓 경보가 거의 확실히 발생합니다. :exref:`ex_mdl-statistics-peeking` 에서는 얼마나 자주 확인하든 유효성을 유지하는 가우시안 혼합 마팅게일 검정을 구성합니다. *신뢰 수열*(confidence sequences)은 이 아이디어를 단일 모수 모델이 아닌 임의의 유계 또는 준가우스 데이터에 대해 모든 표본 크기 $n$ 에서 동시에 성립하는 완전한 구간으로 밀어붙입니다. 이러한 자유의 대가로 구간이 넓어지지만, 가장 예리한 경계에서는 추가 폭이 $\sqrt{\log\log n}$ 정도로 놀라울 만큼 느리게만 커집니다. :citet:`Howard.Ramdas.McAuliffe.ea.2021` 에서는 음이 아닌 슈퍼마팅게일로부터 이러한 수열을 구성하며, :citet:`Johari.Koomen.Pekelis.ea.2017` 에서는 상용 A/B 테스트 플랫폼에 상시 유효 $p$-값을 실제로 배포한 과정을 소개합니다.

<!--en:1ba803d4-->
## 사후 분포를 이용한 계산

<!--en:c000dade-->
:numref:`sec_mdl-bayesian-computation` 에서는 매개변수가 두 개인 사후 분포 위에서 단일 마르코프 연쇄인 무작위 보행 메트로폴리스 알고리즘을 다루었습니다. 실제 베이지안 모델은 수천에서 수백만 개의 매개변수를 가지므로 더 예리한 샘플러와 확장 가능한 근사 기법이 필요합니다.

<!--en:33fc1c76-->
### 깁스 샘플링과 해밀토니안 몬테카를로

<!--en:4fe7ca5e-->
무작위 보행 메트로폴리스(:numref:`sec_mdl-bayes-mcmc`)는 모든 방향에서 제안 스케일을 조율해야 하며 작은 확산 스텝으로 조금씩 전진합니다. 사후 분포가 고차원이거나 강하게 상관되어 있으면 연쇄는 대부분의 시간을 앞뒤로 헤매는 데 허비합니다. *깁스 샘플링*(Gibbs sampling)은 한 번에 하나의 좌표씩 정확한 조건부 분포로부터 갱신하여 제안 조율을 피하고 모든 이동을 채택하지만, 그 조건부 분포들에서 표본을 뽑기 쉬워야 하고 좌표 간 강한 상관관계는 여전히 혼합을 늦춘다는 단점이 있습니다(:cite:`Geman.Geman.1984`).

<!--en:ee0fee8d-->
*해밀토니안 몬테카를로*(Hamiltonian Monte Carlo)는 더 물리적인 접근을 택합니다. $-\log\tilde{p}$ 를 위치 에너지로 취급하고 무작위 모멘텀을 주입한 뒤, 그레이디언트를 사용해 결과 궤적을 여러 스텝 동안 시뮬레이션합니다. 동역학이 에너지를 거의 보존하기 때문에 단 한 번의 제안으로도 사후 분포를 멀리 가로질러 미끄러져 가면서 높은 확률로 채택될 수 있습니다. :citet:`Neal.2011` 에서 이 기법과 조율 방법을 명쾌하게 소개하며, :citet:`Hoffman.Gelman.2014` 에서는 스탠(Stan)의 기본 엔진이 된 No-U-Turn 샘플러로 궤적 길이를 자동화합니다.

<!--en:87c7a178-->
### 신경망의 사후 분포

<!--en:9d5b75e9-->
:numref:`sec_mdl-bayesian-computation` 의 모든 알고리즘은 매 스텝마다 전체 데이터셋에 걸쳐 로그 결합 밀도를 계산하며, 라플라스 근사는 $d \times d$ 헤세 행렬을 저장하고 역행렬을 구해야 합니다. 수백만 개의 매개변수와 수백만 개의 훈련 샘플을 가진 신경망에서는 둘 다 실현 불가능합니다. *확률적 경사 랑주뱅 동역학*(stochastic-gradient Langevin dynamics)은 미니배치 그레이디언트와 줄어드는 스텝 크기를 대입하여 :exref:`ex_mdl-bayesian-computation-mala` 의 비보정 랑주뱅 갱신을 변형한 기법으로, 메트로폴리스 채택 점검을 포기하는 대신 스텝당 계산 비용을 통상적인 SGD와 동일하게 맞춥니다(:cite:`Welling.Teh.2011`). 라플라스 근사는 곡률 중 가장 정보가 풍부한 슬라이스, 즉 층별 크로네커 인수분해 블록이나 마지막 층만의 헤세 행렬만 남기는 다른 방식으로 규모를 확장합니다. :citet:`Daxberger.Kristiadi.Immer.ea.2021` 에서는 이러한 경량 근사법이 아주 작은 계산 비용만으로도 훨씬 값비싼 베이지안 기법들에 필적하는 성능을 자주 냄을 보입니다.

<!--en:2323a87b-->
## 집중 부등식과 학습 이론

<!--en:ea66818a-->
아래의 처음 두 주제는 :numref:`sec_mdl-concentration-generalization` 및 :numref:`sec_mdl-generalization-bounds` 의 도구들을 단순 평균과 라데마허 복잡도 너머로 일반화합니다. 마지막 두 주제는 이론 절들이 마무리하며 남겼던 퍼즐, 즉 가설 클래스 안에 숨어 있는 최악의 함수가 아니라 알고리즘이 실제로 찾아내는 특정 해에 대해 어떻게 보장을 증명할 것인가를 다룹니다.

<!--en:e0b68a2d-->
### 유계 차이와 립시츠 함수

<!--en:f1d9fa26-->
:numref:`sec_mdl-concentration-generalization` 의 체르노프 기법은 독립 항들의 합이라는 구조에 의존합니다. 모델 함수족 전체에 걸친 실제 위험과 경험적 위험 사이의 최대 격차처럼 관심 있는 많은 양은 독립 입력들에 의존하지만 단순한 합은 아닙니다. *맥다이어미드 부등식*은 회프딩 상한을 그러한 함수로 일반화합니다. "각 항이 길이 $c_i$ 인 구간에 놓인다"를 "입력 $i$ 하나만 바꾸었을 때 함수가 최대 $c_i$ 만큼 움직인다"로 바꾸어도 적률생성함수들의 곱을 마팅게일로 대체하는 증명을 통해 정확히 똑같은 꼬리 상한 $e^{-2t^2/\sum_i c_i^2}$ 이 그대로 성립합니다.

<!--en:616e9323-->
가우시안 벡터는 훨씬 더 깔끔한 성질을 누립니다. 임의의 차원 $d$ 에서 표준 가우시안 벡터에 대해 모든 $L$-립시츠 함수 $f$ 는 $P(|f - \mathbb{E}f| \ge t) \le 2e^{-t^2/(2L^2)}$ 을 만족합니다. 유클리드 노름은 $1$-립시츠이므로 $d$ 가 아무리 커지더라도 얇은 껍질 주변에서의 요동은 $1$ 차수에 머뭅니다. :citet:`Boucheron.Lugosi.Massart.2013` 에서 두 결과와 그 이면의 수학적 도구를 포괄적으로 다룹니다.

<!--en:9780de59-->
### VC 차원과 덮개 수

<!--en:30ae3ef8-->
:numref:`sec_mdl-generalization-bounds` 에서는 라데마허 복잡도를 통해 무한 가설 클래스를 제어했습니다. 고전적인 대안은 유한 개의 점 위에서 함수족이 만들어 낼 수 있는 서로 다른 레이블링의 개수를 셉니다. 어떤 이진 분류기 모임이 임의의 $d+1$ 개 점에서 가능한 $2^{d+1}$ 가지 레이블링을 모두 실현하지는 못한다고 합시다(예를 들어 $\mathbb{R}^m$ 의 선형 반공간들은 $d = m + 1$ 을 갖습니다). 그러면 자우어 보조정리(Sauer's lemma)에 의해 이 함수족은 임의의 $n \ge d$ 개 점에서 기껏해야 $(en/d)^d$ 개의 레이블링만 만들어 내며, 이 레이블링들에 합사건 상한을 적용하면 :citet:`Vapnik.Chervonenkis.1971` 의 유명한 논증인 $\sqrt{d \log n / n}$ 차수의 일반화 격차를 얻습니다. 실숫값 함수족에 대해서는 대신 각 해상도 $\epsilon$ 마다 유한 개의 대표 원소로 함수족을 덮으며, *체이닝*(chaining)이라 불리는 기법이 여러 스케일에 걸쳐 합산함으로써 여분의 $\log n$ 인수를 깎아 냅니다(:cite:`Vershynin.2018`).

<!--en:5a925ffc-->
### PAC-베이즈 상한

<!--en:f21e276c-->
:numref:`sec_mdl-generalization-bounds` 의 모든 상한은 데이터를 보기 전에 고정한 가설 클래스 안의 최악 함수를 방어합니다. *PAC-베이즈*(PAC-Bayes) 상한은 관점을 바꾸어, 데이터를 관측한 *뒤에* 선택한 함수들 위의 사후 분포 $Q$ 를 미리 고정한 사전 분포 $P$ 와 대조하여 평가합니다. 그러면 함수족 복잡도 항이 제곱근 안의 $D_{\textrm{KL}}(Q\|P)/n$ 으로 대체됩니다(:cite:`McAllester.1999`). 전체 가설 클래스가 아무리 거대하더라도 사전 분포 가까이에 머무는 사후 분포는 작은 복잡도 페널티만 치릅니다. 이 아이디어를 바탕으로 :citet:`Dziugaite.Roy.2017` 에서는 SGD가 찾은 가중치 주변에서 가우시안 사후 분포를 최적화하여, 훈련 샘플보다 매개변수가 훨씬 많은 확률적 신경망의 이진 MNIST 과제에서 자명하지 않은(nonvacuous) 일반화 상한을 얻어 냈습니다.

<!--en:ac75992d-->
### 알고리즘 안정성

<!--en:418d2157-->
무작위 레이블 실험(:numref:`subsec_random_labels`)은 신경망이 표현할 *수 있는* 함수족이 실제 데이터에서 SGD가 실제로 방문하는 부분집합보다 훨씬 거대함을 분명히 보여 줍니다. *알고리즘 안정성*(algorithmic stability)은 가설 클래스가 아니라 학습 알고리즘 자체를 제한합니다. 훈련 샘플 하나를 교체했을 때 임의의 테스트 점에서 학습된 모델의 손실이 최대 $\beta$ 만큼 변한다면 기대 일반화 격차 역시 $\beta$ 차수가 되며, 맥다이어미드 부등식이 이 기댓값을 높은 확률 상한으로 끌어올립니다(:cite:`Bousquet.Elisseeff.2002`). 매끄러운 립시츠 볼록 손실의 경우 SGD는 스텝 크기들의 합을 $n$ 으로 나눈 값에 비례하는 $\beta$ 로 안정적이어서, 훈련 스텝 수가 적거나 스텝이 작을수록 더 촘촘한 보장을 제공합니다(:cite:`Hardt.Recht.Singer.2016`).

<!--en:c6669a52-->
## 빈도로부터 만드는 분류기

<!--en:73a72916-->
:numref:`sec_mdl-naive_bayes` 에서 이어지는 두 가지 주제로 마무리합니다. 단일 온도만으로는 부족할 때 보정이 어긋난 확률을 수선하는 방법과, 순수 판별 적합으로는 직접 할 수 없는 일인 레이블 없는 데이터로부터의 학습을 생성 분류기로 수행하는 방법입니다.

<!--en:2a6d198f-->
### 단일 온도를 넘어서는 보정

<!--en:32a74feb-->
온도 스케일링(:exref:`ex_mdl-naive-bayes-temperature-scaling`)은 분류기의 점수가 단일 곱셈 스케일 차이까지만 빼고 정확할 때 잘 작동합니다. 왜곡이 더 복잡할 때는 더 풍부한 변환이 도움이 됩니다. *플랫 스케일링*(Platt scaling)은 이진 점수를 확률로 대응시키는 로지스틱 곡선 안에서 기울기와 절편을 함께 적합하며(:cite:`Platt.1999`), 등장 회귀(isotonic regression)는 임의의 비감소 함수를 적합합니다. :citet:`Zadrozny.Elkan.2002` 에서는 등장 회귀를 적용해 나이브 베이즈와 여러 분류기를 보정했습니다. 상충 관계는 익숙합니다. 더 유연한 보정기는 과적합을 피하기 위해 더 많은 홀드아웃 데이터를 요구하며, 현대 심층 신경망에서는 단일 온도만으로도 그에 못지않게 잘 작동하는 경우가 많습니다(:cite:`Guo.Pleiss.Sun.Weinberger.2017`).

<!--en:894a7b15-->
### 준지도 나이브 베이즈

<!--en:a0547d40-->
많은 실제 문제에서 레이블이 붙은 샘플은 비싼 반면 레이블 없는 입력은 풍부합니다. 나이브 베이즈는 각 클래스가 특성을 어떻게 생성하는지 모델링하므로, 레이블 없는 샘플도 누락된 클래스를 잠재 변수로 취급하면 가능도 안에 자연스럽게 들어맞습니다. 그러면 :numref:`sec_mdl-latent-em-elbo` 의 EM 알고리즘이 레이블 없는 샘플들의 클래스 사후 확률을 계산하는 단계와 그 사후 확률을 부분 레이블로 삼아 단어나 픽셀 빈도를 갱신하는 단계를 번갈아 수행합니다. :citet:`Nigam.McCallum.Thrun.ea.2000` 에서는 극소수의 문서에만 레이블이 있을 때 텍스트 분류 정확도가 크게 향상됨을 보인 동시에, 생성 모델이 데이터에 잘 맞지 않을 때는 레이블 없는 데이터가 오히려 성능을 해칠 수 있음도 경고했습니다.

<!--en:35e6f3e0-->
## 일반 확률 및 통계 자료

<!--en:f3e47eb0-->
**단행본**

<!--en:ea6b0504-->
- [Introduction to Probability — Blitzstein & Hwang](https://probabilitybook.net/): 확률 변수, 기댓값, 조건부 확률, 그리고 :numref:`sec_mdl-random_variables` 및 :numref:`sec_mdl-distributions` 의 주요 분포들을 친절하게 소개하는 입문서로, 하버드 Stat 110 강좌와 함께 무료 PDF가 제공됩니다.

<!--en:9d567148-->
- [Mathematics for Machine Learning — Deisenroth, Faisal & Ong](https://mml-book.github.io/): 6장에서 :numref:`sec_mdl-exponential-family` 의 지수족을 포함해 확률과 분포를 자족적으로 복습할 수 있게 다룹니다.

<!--en:17001375-->
- [All of Statistics — Wasserman](https://www.stat.cmu.edu/~larry/all-of-statistics/): :numref:`sec_mdl-statistics` 및 :numref:`sec_mdl-maximum_likelihood` 에 해당하는 추정, 검정, 신뢰 구간, 부트스트랩을 컴퓨터 과학자 친화적이고 간결하게 다루며, 동반 웹페이지에서 정오표, 프로그램 코드, 데이터셋을 제공합니다.

<!--en:44e50319-->
- [Computer Age Statistical Inference — Efron & Hastie](https://hastie.su.domains/CASI/): :numref:`sec_mdl-statistics` 의 내용을 보완하며 부트스트랩, 대규모 검정, 그리고 빈도주의 추론과 베이지안 추론 사이의 관계를 탐구합니다.

<!--en:88cd4628-->
- [Pattern Recognition and Machine Learning — Bishop](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/): 지수족, 혼합 모델과 EM(:numref:`sec_mdl-latent-em-elbo`), 그리고 :numref:`sec_mdl-bayesian-computation` 의 라플라스 근사와 변분 근사를 다루며, Microsoft Research에서 무료 PDF를 제공합니다.

<!--en:6e73de1a-->
- [Probabilistic Machine Learning: An Introduction — Murphy](https://probml.github.io/pml-book/book1.html): MAP 추정(:numref:`sec_mdl-maximum_likelihood`)과 생성 분류기(:numref:`sec_mdl-naive_bayes`)를 포함해 확률과 의사결정 이론을 통해 머신러닝을 전개하며, 무료 초안과 실행 가능한 주피터 노트북을 제공합니다.

<!--en:e2cdd7ce-->
- [Information Theory, Inference, and Learning Algorithms — MacKay](https://www.inference.org.uk/itila/book.html): 추론과 정보 이론을 한데 엮어 설명하며, 라플라스 기법, 몬테카를로 기법, 변분 추론을 다루는 장들이 :numref:`sec_mdl-bayesian-computation` 의 내용과 잘 어울립니다.

<!--en:f053e7e6-->
- [Bayesian Data Analysis — Gelman et al.](https://sites.stat.columbia.edu/gelman/book/): :numref:`sec_mdl-bayesian-computation` 의 주제와 관련해 사전 분포, 사후 분포, 진단 지표를 포함한 마르코프 연쇄 몬테카를로, 실용적인 베이지안 워크플로를 다루며, 제3판이 무료 PDF로 제공됩니다.

<!--en:69719ecd-->
- [High-Dimensional Probability — Vershynin](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.html): 집중 부등식, 준가우스 변수, 고차원 기하학을 전개하며 :numref:`sec_mdl-concentration-generalization` 의 내용을 확장합니다.

<!--en:62bd0c45-->
- [Understanding Machine Learning: From Theory to Algorithms — Shalev-Shwartz & Ben-David](https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/): :numref:`sec_mdl-generalization-bounds` 에서와 같이 균등 수렴, 라데마허 복잡도, 마진 상한을 유도하며, 저자들이 무료 PDF를 제공합니다.

<!--en:51311a3d-->
**강좌 및 동영상 강의**

<!--en:92bc4104-->
- [Statistics 110: Probability — Harvard (Blitzstein)](https://stat110.hsites.harvard.edu/): :numref:`sec_mdl-random_variables` 및 :numref:`sec_mdl-distributions` 에 대한 강의 동영상, 문제 세트, 풀이가 포함된 250개 이상의 연습 문제를 제공합니다.

<!--en:7a737a10-->
- [Stat 110 lecture videos — YouTube](https://stat110.hsites.harvard.edu/youtube): 확률, 분포, 조건부 확률에 관한 전체 강의 시리즈를 담고 있습니다.

<!--en:613e8301-->
**튜토리얼 및 강의 노트**

<!--en:ea2da4c6-->
- [Probability Theory Review — Stanford CS229 (Maleki & Do)](https://cs229.stanford.edu/section/cs229-prob.pdf): 머신러닝을 위한 확률 변수, 기댓값, 분산, 가우스 분포, 다변량 확률을 복습하며 :numref:`sec_mdl-random_variables` 의 간결한 동반 자료 역할을 합니다.

<!--en:30918443-->
[토론](https://d2l.discourse.group/t/36864)
