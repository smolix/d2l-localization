<!--en:7902ddfd-->
# 더 읽을거리

<!--en:cb8b64be-->
이 장의 본문 절들은 깔끔하게 증명하고 작은 예제로 직접 검증할 수 있는 결과들에 집중했습니다. 아래의 짧은 노트들은 각 절이 멈춘 자리에서 이어받아 핵심 경로에는 넣지 못했던 인접 주제들을 살펴봅니다. 시간이 부족하다면 일상적인 실무에 가장 직접적으로 나타나는 세 가지 주제, 즉 모델 보정, 스케일링 법칙의 비가약 손실 상수, 그리고 상호정보량 추정량의 편향–분산 트레이드오프부터 먼저 읽어 보십시오. 비트 환원 부호화(bits-back coding) 역시 발상 자체가 워낙 기발해서 일독할 가치가 충분합니다. 채널 용량과 정보 기하학은 나중으로 미루어도 무방하며, 이 책의 뒤쪽 내용 중 어느 것도 이 페이지에 의존하지 않습니다.

<!--en:198fec87-->
## 엔트로피와 손실

<!--en:50387741-->
### 학습 후 보정

<!--en:b874e174-->
원칙적으로 모집단 로그 손실을 최소화하면 자동으로 보정된 참 조건부 클래스 확률이 복원됩니다(:numref:`subsec_mdl-irreducible-loss`). 그러나 실제로 학습된 신경망이 그 최적점에 앉아 있는 경우는 드뭅니다. :citet:`Guo.Pleiss.Sun.Weinberger.2017` 에서 유명하게 지적했듯 현대 신경망들은 유독 한쪽 방향으로 치우친 오류, 즉 과잉 확신(overconfidence)을 보이는 경향이 있습니다. 원-핫 훈련 레이블이 주된 원인 중 하나입니다. 일등 로짓을 나머지보다 무한히 멀리 밀어낼수록 보상을 주기 때문에(:numref:`sec_mdl-information_theory`), 신경망이 훈련 세트를 완벽히 분류하고 난 뒤에도 계속 손실을 낮추는 유일한 길은 로짓 간격을 점점 더 벌리는 것뿐입니다. 같은 저자들은 학습 후반부에 평가용 분류 오류율은 평평하게 유지되는 동안 평가용 로그 손실이 오히려 다시 올라가기 시작함을 관찰합니다. 신경망이 결정 경계가 아니라 확률 추정치에 과적합하고 있는 것입니다. 온도 스케일링(:numref:`sec_classification`)은 분리된 검증 세트에서 적합한 스칼라 하나로 이 문제의 상당 부분을 고쳐 주며, 증류에 쓰였던 바로 그 온도 매개변수를 과잉 확신 예측 완화에 재활용한 기법입니다.

<!--en:231481ef-->
이러한 사후 재보정은 어디까지 도달할 수 있을까요? 모델이 확률 벡터 $\mathbf{q}$ 를 출력한 모든 입력들 사이에서 실제 경험적 클래스 빈도를 $\bar{\mathbf{p}}(\mathbf{q})$ 라 합시다. 모든 교차 엔트로피는 엔트로피 더하기 KL 발산으로 분해되므로 각 예측 벡터 $\mathbf{q}$ 에서 조건부로 이 항등식을 적용하면 평가용 로그 손실이 두 조각으로 나뉩니다:

<!--en:9284eb3f-->
첫째 항은 보정 오차를 내트 단위로 측정하며, 모델의 예측 확률이 주장하는 빈도만큼 실제로 사건이 일어날 때 그리고 그때만 0이 됩니다. 둘째 항은 모델의 예측을 알고 난 뒤에도 참 레이블에 대해 여전히 남는 불확실성입니다. 예측 확률의 사후 재사상(post-hoc remapping)은 첫째 항을 0으로 몰아갈 수는 있지만 둘째 항은 결코 줄일 수 없습니다. 온도 스케일링은 그러한 재사상들의 단일 매개변수족이어서 놀라울 만큼 단순하지만, 어떤 클래스에서는 과잉 확신하고 다른 클래스에서는 과소 확신하는 모델까지 스칼라 하나로 고칠 수는 없습니다. 더 일반적으로 모든 적정 스코어링 규칙은 발산 항과 엔트로피 항으로의 유사한 분해를 허용합니다 :cite:`Gneiting.Raftery.2007`.

<!--en:e798f114-->
### 기준 측도에 대한 상대 엔트로피

<!--en:dd615881-->
:numref:`subsec_mdl-differential-entropy` 에서는 단위를 미터에서 센티미터로 바꾸면 미분 엔트로피가 $\ln 100$ 만큼 올라가는 어색한 성질을 보았습니다. 반면 KL 발산은 비율 안의 두 밀도가 똑같은 인자로 스케일링되므로 꿈쩍도 하지 않습니다. 기준 밀도(reference density) $m$ 에 맞서 엔트로피를 정의하여 $-\int p \log(p/m)\,dx = -D_{\textrm{KL}}(p\|m)$ 로 쓰면 엔트로피에도 똑같은 좌표 불변성을 부여할 수 있습니다. 통상적인 미분 엔트로피 $h$ 는 우연히 고른 단위계에서 $m = 1$ 로 둔 특수 사례에 불과합니다. 미터당 1인 균등 밀도와 센티미터당 1인 균등 밀도는 같은 측도가 아니므로 저 $\ln 100$ 이동은 실은 숨겨진 기준 측도 변경이었던 셈입니다. :citet:`Jaynes.1968` 에서는 점점 세밀해지는 격자 위 이산 엔트로피의 극한으로 이 상대 엔트로피 형태를 유도하며, 이를 쓰면 최대 엔트로피 원리가 '제약이 허락하는 한 기준 측도에 가장 가깝게 머물라'는 자연스러운 형태를 띱니다. 부호 차이를 제외하면 변분 오토인코더(:numref:`subsec_mdl-variational-bottleneck`)의 KL 페널티가 바로 사전 분포를 $m$ 역할로 삼은 이러한 엔트로피이며, 덕분에 잠재 공간의 매끄러운 재매개변수화 아래에서도 불변으로 남습니다.

<!--en:0b7a4e8f-->
## 부호와 압축

<!--en:ee8c3a56-->
### 모델 없는 압축

<!--en:ca28237f-->
:numref:`sec_mdl-coding-compression` 의 모든 압축기는 다음 기호를 예측할 명시적 확률 모델에 기대고 있습니다. 반면 렘펠–지브(Lempel–Ziv) 계열은 그 요구 사항을 통째로 없앱니다. LZ77 :cite:`Ziv.Lempel.1977` 은 반복되는 부분 문자열을 앞선 등장 위치를 가리키는 짧은 포인터로 치환하고, LZ78 :cite:`Ziv.Lempel.1978` 은 파일을 훑어 나가며 구절 사전을 실시간으로 구축합니다. 놀랍게도 두 알고리즘 모두 *보편적*(universal)입니다. 정보원에 대해 아무런 사전 정보를 알려 주지 않아도 임의의 정상 에르고딕 정보원(대략 긴 단일 표본 하나에 장기 통계량이 모두 드러나는 정보원)에 대해 파일이 길어질수록 평균 부호 길이가 참 엔트로피율에 수렴합니다. 다만 실전에서 그 극한으로의 수렴 속도는 느립니다. *타임머신*에서(LZ77과 허프만 부호화를 짝지은) `zlib`는 문자당 $2.84$ 비트를 쓰는 반면, 직전 세 글자로 각 글자를 예측하는 :numref:`subsec_mdl-lm-compressor` 의 단순 빈도 모델은 이미 $2.55$ 비트까지 내려갑니다.

<!--en:7e225c8f-->
### 비트 환원 부호화(Bits-Back Coding)

<!--en:1bdf9c43-->
변분 오토인코더 같은 잠재 변수 모델로는 :numref:`subsec_mdl-arithmetic-coding` 의 산술 부호기를 직접 구동할 수 없습니다. 부호기는 정확한 주변 확률 $p(x)$ 를 요구하지만 모델은 근사 사후 분포 $q(z \mid x)$ 로 만든 $\log p(x)$ 의 하한인 ELBO(:numref:`sec_mdl-latent-em-elbo`)만 내어주기 때문입니다. 놀랍게도 압축 스트림을 복호하는 일이 수학적으로 표본 추출과 동일하다는 기발한 쌍대성 덕분에 그 하한 역시 실제로 달성 가능한 파일 길이에 대응합니다. $q(z \mid x)$ 용으로 설계된 복호기에 무작위 비트들을 먹여 주면 복호기는 약 $\log_2 1/q(z \mid x)$ 비트를 소비하고 $q$ 를 따르는 잠재 표본 $z$ 하나를 내놓습니다.

<!--en:aedd0e83-->
*비트 환원 부호화*(bits-back coding)는 이 관찰을 실용적인 기법으로 바꾸어 놓습니다. 송신자가 이미 앞선 데이터 점들을 압축해 둔 파일을 갖고 있다고 합시다. 훌륭한 압축은 중복성을 제거하므로 그 파일 끝부분의 비트들은 무작위 동전 던지기와 구별할 수 없어 보입니다. 새 데이터 점 $x$ 를 부호화할 때 송신자는 파일 끝에서 $\log_2 1/q(z \mid x)$ 비트를 빌려 와 $q(z \mid x)$ 로 '복호'함으로써 잠재 변수 $z$ 를 추출합니다. 그런 다음 $p(x \mid z)$ 로 $x$ 를 부호화하고 사전 분포 $p(z)$ 로 $z$ 를 부호화해 둘 다 파일 끝에 덧붙입니다. 수신자는 $x$ 를 풀 때 이 과정을 역순으로 되감습니다. 사전 분포로 $z$ 를 복호하고, $p(x \mid z)$ 로 $x$ 를 복호한 뒤, $q(z \mid x)$ 를 써서 $z$ 를 *다시 부호화*하면 빌려 왔던 비트들이 원래 자리에 정확히 되돌아갑니다. 전체적으로 파일은 $\log_2 1/p(x \mid z) + \log_2 1/p(z)$ 비트만큼 늘어나고 $\log_2 1/q(z \mid x)$ 비트만큼 줄어들었으므로 $q$ 아래에서의 기대 순증가량은 음의 ELBO와 같습니다. 수신자가 송신자의 연산을 후입선출(LIFO) 순서로 되돌려야 하므로 기저 부호기는 스택(stack)처럼 작동해야 합니다. 비트 환원 논증 자체는 :citet:`Wallace.1990` 및 :citet:`Hinton.Van-Camp.1993` 까지 거슬러 올라가며, :citet:`Frey.Hinton.1997` 에서는 큐(queue)처럼 작동하는 전통적 산술 부호화 위에 최초의 작동 부호기를 구현했습니다. 비대칭 기수법(asymmetric numeral systems) :cite:`Duda.2013` 은 태생적으로 스택 기반이며, 이를 활용해 :citet:`Townsend.Bird.Barber.2019` 에서는 작은 변분 오토인코더로 음의 ELBO 바로 근처의 압축률에서 MNIST를 무손실 압축하는 데 성공했습니다.

<!--en:71f3fe1f-->
### 2부 부호를 넘어선 기술 길이

<!--en:90b82ad3-->
:numref:`subsec_mdl-mdl` 의 2부 부호는 선택한 정밀도로 모델 매개변수를 명시적으로 부호화하기 때문에 매개변수 공간을 얼마나 세밀하게 이산화하느냐에 총 기술 길이가 민감합니다. *순차 예측*(prequential) 부호는 매개변수 전송을 아예 피합니다. 대신 :numref:`subsec_mdl-lm-compressor` 의 적응형 빈도 모델처럼 지금까지 본 점들에 적합된 모델로 다음 데이터 점을 부호화하므로 모델 학습 비용이 데이터 부호 길이 속에 직접 흡수됩니다. :citet:`Blier.Ollivier.2018` 에서는 순차 예측 부호화로 심층 신경망의 훈련 레이블을 압축하여 2부 부호나(신경망 가중치에 비트 환원 부호화를 적용한) 변분 부호보다 훨씬 짧은 부호 길이를 얻었습니다. 이 방식으로 재면 과잉 매개변수화된 신경망도 훈련 레이블을 훌륭히 압축합니다. :citet:`Grunwald.2007` 에서는 순차 예측 부호와 더불어 사후적으로 고른 모델족 내 최선 모델 대비 최악 후회(regret)를 최소화하는 정규화 최대 가능도(normalized maximum likelihood) 부호를 체계적으로 전개합니다. 이 압축 관점을 이론적 끝까지 밀어붙이면 데이터를 출력하는 가장 짧은 컴퓨터 프로그램의 길이인 콜모고로프 복잡도(Kolmogorov complexity)에 이르며 모든 아이디어를 하나로 통합하지만 계산 불가능성으로도 유명합니다 :cite:`Li.Vitanyi.2019`.

<!--en:aa0d5d2d-->
### 스케일링 법칙의 상수항

<!--en:8c0f0f75-->
:numref:`sec_scaling-laws` 에서는 여러 규모에 걸친 언어 모델의 평가 손실을 상수 $E$ 더하기 두 개의 거듭제곱 법칙 항(하나는 매개변수 수에 따라, 다른 하나는 훈련 토큰 수에 따라 감쇠)으로 모델링합니다 :cite:`hoffmann2022training`. $E$ 를 자연어 텍스트의 참 엔트로피로 읽고 싶어지기 쉬우며, 최선의 경우 $E$ 는 실제로 어떤 기대 손실도 그 아래로 내려갈 수 없는 하한인 토큰당 엔트로피율(:numref:`subsec_mdl-entropy-rate`)에 대응합니다. 그러나 실전에서 $E$ 는 모두 그보다 한참 위에 떠 있는 손실들로부터 외삽해 얻은 회귀 상수일 뿐 엔트로피율의 직접 측정치가 아닙니다. 앞서 :citet:`kaplan2020scaling` 에서는 가산 상수 없이 비슷한 스케일링 곡선을 적합했는데, 손실이 엔트로피 하한 아래로 내려갈 수 없으므로 충분히 큰 규모에서는 그 근사가 언젠가 반드시 깨집니다. 또한 $E$ 는 토큰당 측정치이므로 서로 다른 토크나이저 아래 적합된 상수들은 둘 다 바이트당 비트 수(:numref:`subsec_bits-per-byte`)로 환산하기 전에는 직접 비교할 수 없습니다.

<!--en:91d5bbee-->
## 분포 비교하기

<!--en:41aa6e51-->
### Rényi 발산과 프라이버시

<!--en:e2855dc6-->
무작위화 알고리즘을 반복 실행할 때 단일 훈련 레코드 하나에 대해 얼마나 많은 정보가 새어 나갈까요? 차분 프라이버시(differential privacy)는 바로 그 레코드 하나만 다른 두 데이터셋 위에서 알고리즘 출력 분포 사이의 발산으로 이 정보 유출을 정식화합니다. 차분 프라이버시 SGD는 매 그레이디언트 스텝마다 잡음을 주입하며 수천 번 반복 실행되므로 독립 스텝들에 걸쳐 깔끔하게 합성되는 발산이 필요합니다. $\alpha$ 차 Rényi 발산 :cite:`Renyi.1961`

<!--en:09037f16-->
이 바로 이 성질을 갖습니다. f-발산이 볼록 함수를 합 안쪽에 씌우는 것과 달리 로그가 합 *바깥에* 놓여 있다는 점에 주목하십시오. 독립 좌표들에 대해 합이 곱으로 인수분해되면 바깥의 로그가 그 곱을 합으로 바꾸어 주므로, $\chi^2$ 이나 전변동 거리와 달리 KL 발산처럼 독립 스텝들에 걸쳐 $D_\alpha$ 가 깔끔하게 더해집니다. Rényi 차분 프라이버시 :cite:`Mironov.2017` 는 잡음 섞인 단일 스텝의 $D_\alpha$ 상한을 구한 뒤 전체 훈련 실행에 걸쳐 그 상한을 합산합니다. KL 발산도 스텝들에 걸쳐 더해지지만 평균적인 로그 밀도비 $\log(p(x)/q(x))$ 만 제어할 뿐입니다. 반면 $D_\alpha$ 는 $\alpha$ 에 따라 단조 증가하며 $\alpha \to 1$ 의 KL 발산에서 $\alpha \to \infty$ 의 최악 로그 비율까지 보간하므로, 더 큰 차수 $\alpha$ 를 택하면 드물지만 유출량이 큰 출력까지 방어할 수 있습니다. :citet:`Van-Erven.Harremoes.2014` 에서 이러한 극한과 부등식들의 방대한 목록을 정리하고 있으며, :numref:`sec_mdl-divergences-distances` 의 :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl` (d)에서는 $D_\alpha$ 를 $\alpha$-발산과 연결합니다.

<!--en:61740827-->
### 정보 기하학

<!--en:ca692b58-->
:numref:`sec_mdl-divergences-distances` 에서 간단한 테일러 전개를 통해 $q_{\boldsymbol\theta + \mathbf{h}}$ 와 $q_{\boldsymbol\theta}$ 사이의 모든 매끄러운 f-발산이 이차항까지 피셔 정보 행렬의 이차 형식 $\tfrac12 f''(1)\, \mathbf{h}^\top \mathbf{I}(\boldsymbol\theta)\, \mathbf{h}$ 로 환원됨을 보았습니다. 언뜻 대수적 우연처럼 보이지만 첸초프 정리(Chentsov's theorem)는 그럴 수밖에 없었음을 밝혀 줍니다. 양의 정부호 이차 형식은 모든 미소 이동 $\mathbf{h}$ 에 길이를 부여해 분포 공간을 리만 다양체(Riemannian manifold)로 만듭니다(:numref:`sec_mdl-what-is-a-divergence` 의 거리들이 두 분포 사이의 전역 거리를 재는 반면 여기서는 국소 이동을 잽니다). 유한 집합 위의 분포들에 대해 첸초프는 원시 데이터를 충분 통계량으로 대체해도 불변으로 남는 리만 계량이 양의 상수배를 제외하면 피셔 정보 *유일뿐*임을 증명했습니다 :cite:`Cencov.1982`. 모든 f-발산은 이 불변성을 공유합니다. $\boldsymbol\theta$ 를 몰라도 충분 통계량으로부터 데이터를 재표집할 수 있으므로 :numref:`subsec_mdl-f-div-data-processing` 의 데이터 처리 부등식이 양방향으로 적용되어 등호를 강제하기 때문입니다. 따라서 매끄러운 모든 f-발산의 국소 이차 근사는 피셔 정보의 상수배여야 합니다. 이 기하학으로 길이를 잰 그레이디언트 스텝이 자연 그레이디언트(K-FAC은 이를 층당 크로네커 곱 하나로 근사함, :numref:`subsec_mdl-preconditioning-ladder` 참조)이며, :numref:`sec_ppo` 의 KL 신뢰 영역 역시 이차항까지는 바로 이 계량 아래의 공(ball)입니다. :citet:`Amari.2016` 에서는 이 기하학적 관점을 전면 전개하여 최대 가능도와 EM 알고리즘(:numref:`sec_mdl-latent-em-elbo`)의 두 단계가 어떻게 정사영으로 이해되는지 보여 줍니다.

<!--en:e66547a1-->
### Sinkhorn 발산과 슬라이스 Wasserstein

<!--en:ae9603d6-->
고차원 미니배치 위에서 최적 수송 거리를 실용 손실로 바꾸려면 계산 비용과 통계적 편향이라는 두 장애물을 넘어야 합니다. 엔트로피 정칙화(:numref:`subsec_mdl-sinkhorn`)가 계산 문제를 해결해 주지만 미묘한 편향을 끌어들입니다. 한 분포에서 자기 자신으로 가는 정칙화 수송 비용이 엄격히 0보다 크기 때문에 이를 그대로 최소화하도록 학습한 모델은 데이터보다 더 좁은 분포로 수축하려는 경향을 보입니다. :numref:`sec_mdl-test-functions-transport` 의 :exref:`ex_mdl-divergences-distances-sinkhorn-divergences` 에 나온 Sinkhorn 발산은 두 자기 수송 비용의 평균을 빼 주어 이 편향을 제거합니다. 그 연습 문제 너머에는 이를 신뢰할 수 있는 훈련 목적 함수로 만들어 주는 정리가 자리하고 있습니다. 유계 영역 위에서 유클리드 거리나 그 제곱을 바닥 비용으로 쓰면 Sinkhorn 발산은 음이 아니고 두 분포가 일치할 때 그리고 그때만 0이 되며, 모델이 데이터로 분포 수렴할 때 그리고 그때만 0으로 수렴합니다 :cite:`Feydy.Sejourne.Vialard.ea.2019`.

<!--en:04881087-->
*슬라이스*(sliced) Wasserstein 거리는 완전히 다른 경로를 택합니다. 두 고차원 표본을 단일 1차원 직선 위로 사영하면 최적 수송은 사영된 값들을 정렬하는 단순한 작업으로 환원됩니다(:numref:`sec_mdl-optimal-transport`). 수많은 무작위 방향에 대해 이 1차원 비용을 평균 내면 슬라이스 Wasserstein 거리가 만들어집니다 :cite:`Bonneel.Rabin.Peyre.ea.2015`. 고차원에서의 함정은 무작위로 고른 방향이 두 분포가 실제로 달라지는 부분 공간과 나란히 정렬되는 일이 드물다는 점입니다. 이를 우회하기 위해 :citet:`Deshpande.Zhang.Schwing.2018` 에서는 유익한 특성을 추출하도록 판별자를 학습한 뒤 원시 픽셀 대신 그 학습된 특성 공간에서 슬라이스 Wasserstein 거리를 계산합니다.

<!--en:1f2dd48b-->
### Wasserstein GAN의 립시츠 크리틱

<!--en:295af25a-->
:numref:`sec_mdl-optimal-transport` 의 Kantorovich–Rubinstein 쌍대는 1-립시츠 함수들 위에서 최적화하는데, 통상적인 신경망은 기본 상태에서 이 제약을 만족하지 않습니다. :numref:`sec_gan_objectives` 에서는 이를 강제하는 세 가지 주요 방법(가중치 클리핑, 스펙트럼 정규화, 그레이디언트 페널티)을 비교하고 :numref:`sec_gan_convergence` 에서는 그레이디언트 페널티를 깊이 파고듭니다. 특히 :citet:`Gulrajani.Ahmed.Arjovsky.ea.2017` 의 페널티는 실제 표본과 생성 표본 사이를 보간한 무작위 점들에서 크리틱의 그레이디언트 노름을 1 쪽으로 유도하며, 이는 최적 크리틱이 매칭된 점들을 잇는 수송 반직선을 따라 단위 기울기를 갖는다는 기하학적 사실을 반영합니다(:numref:`sec_mdl-test-functions-transport` 의 :exref:`ex_mdl-test-functions-transport-optimal-critics` (d) 참조).

<!--en:7f1cebf5-->
### Stein 변분 경사 하강법

<!--en:bb75a17e-->
오직 스코어 $s_Q$ 로만 알려진 분포 $Q$ 에서 표본을 뽑으려면 보통 긴 확률적 무작위 보행을 실행해야 합니다(:numref:`sec_mdl-scores`). :numref:`sec_mdl-ksd` 에서는 표본 분포 $P$ 가 그러한 모델 $Q$ 로부터 얼마나 떨어져 있는지를 커널 Stein 불일치가 재어 준다는 것을 보았습니다. Stein 변분 경사 하강법 :cite:`Liu.Wang.2016` 은 그 불일치를 입자 모음을 $Q$ 쪽으로 능동 수송하는 결정론적 알고리즘으로 바꾸어 놓습니다. 분포 $P$ 를 따르는 임의의 초기 점 구름에서 출발해 각 입자 $y$ 는 다음 속도장을 따라 작은 걸음씩 이동합니다:

<!--en:c2cab908-->
기댓값 안의 두 항은 상보적인 역할을 맡습니다. 첫째 항은 $y$ 주변 스코어들의 커널 가중 평균으로 확률 밀도가 높은 영역을 향해 입자들을 오르막으로 조향합니다. 둘째 항은 이웃 입자들로부터 $y$ 를 밀어내는 척력(repulsive force)으로 랑주뱅 동역학의 무작위 잡음 역할을 대신하며, 이 항이 없다면 모든 입자가 단일 모드 하나로 붕괴해 버립니다. :numref:`sec_mdl-ksd` 의 재생 커널 힐베르트 공간 단위 공으로 정규화했을 때 이 속도장은 $D_{\textrm{KL}}(P\|Q)$ 의 최대 경사 하강 방향이 되어 속도 $\|v\| = \mathrm{KSD}(P, Q)$ 로 KL 발산을 줄입니다. 놀랍게도 똑같은 Stein 연산자가 적합도 검정 도구이자 입자 수송 규칙으로 동시에 활약합니다. 여전히 많은 작은 스텝이 필요하지만 업데이트가 결정론적이고 입자들이 서로 협력하며 퍼지기 때문에 원 논문의 소규모 신경망 가중치처럼 수십 개 수준의 입자만으로 사후 분포를 근사하는 문제에 특히 잘 어울립니다.

<!--en:0e8ee723-->
## 상호정보량

<!--en:c8b9966a-->
### 용량에 다가가는 부호들

<!--en:5b7fc8fe-->
섀넌의 채널 부호화 정리(:numref:`subsec_mdl-channel-capacity`)는 채널 용량 미만의 모든 전송률에서 신뢰성 있는 통신이 가능함을 보장하지만, 그의 증명은 복호에 지수 시간이 걸리는 무작위 코드북에 의존합니다. 이 존재성 정리와 실용 하드웨어 사이의 간극을 메우는 데 수십 년이 걸렸습니다. 희소 인자 그래프를 따라 메시지를 주고받으며 효율적으로 복호하는 저밀도 패리티 검사(LDPC) 부호는 실전에서 용량 코앞까지 다가갑니다 :cite:`Richardson.Urbanke.2008`. 극 부호(polar codes) :cite:`Arikan.2009` 는 한 걸음 더 나아갑니다. 대칭 이진 입력 채널에서 용량 달성이 수학적으로 증명된 최초의 명시적 부호족으로, 블록 길이 $n$ 에 대해 부호화와 복호화 모두 $O(n \log n)$ 연산 안에 실행됩니다. 현대 5G 무선 통신 표준은 두 부호족을 모두 핵심 기술로 활용하고 있습니다.

<!--en:4cf7227a-->
### 학습된 손실 압축

<!--en:3a5bd207-->
:numref:`subsec_mdl-rate-distortion` 에서는 가우스 정보원에 대한 정확한 율–왜곡 곡선을 유도했습니다. 자연 사진에 대해서는 닫힌 형태 율–왜곡 함수가 알려져 있지 않으므로 학습된 모든 이미지 코덱은 그 미지의 경계선 위쪽 어딘가에 놓인 실용 작동점을 나타냅니다. :citet:`Balle.Laparra.Simoncelli.2017` 에서는 인코더, 디코더, 그리고 양자화된 잠재 표현 위에 학습된 확률 분포를 정의하는 *엔트로피 모델*이라는 세 구성 요소를 결합 학습합니다. 반올림 연산은 거의 모든 곳에서 그레이디언트가 0이므로 훈련 중에는 양자화를 가산 균등 잡음으로 대체합니다. 목적 함수는 $R + \lambda D$ 를 최소화하는데, 여기서 전송률 $R$ 은 엔트로피 모델 아래 잠재 표현의 산술 부호화 길이(:numref:`sec_mdl-coding-compression`)이고 $D$ 는 복호된 이미지의 복원 왜곡입니다. $\lambda$ 를 바꾸면 기울기가 $-\lambda$ 인 점이 선택되면서 코덱의 율–왜곡 곡선이 그려집니다. 후속 연구인 :citet:`Balle.Minnen.Singh.ea.2018` 에서는 이미지 복잡도의 공간적 변화를 포착하는 *하이퍼프라이어*(hyperprior)라는 더 작은 두 번째 잠재 변수에 엔트로피 모델의 조건을 걸어 동일한 시각 품질에서 비트 전송률을 대폭 낮추었습니다.

<!--en:4071a501-->
## 상호정보량 추정

<!--en:9164835c-->
### 상한

<!--en:d22a5b6d-->
:numref:`sec_mdl-mi-estimation` 에서 개발한 모든 변분 추정량은 상호정보량의 *하한*입니다. 이는 공유 정보량을 키우고 싶을 때는 유용하지만, 학습된 표현이 마땅히 버려야 할 민감 속성이나 보호 속성에 대해 *적은* 정보만 남겼음을 보증해 주지는 못합니다. 진정한 상한을 얻으려면 확률적 인코더가 제공하는 조건부 밀도 $p(z \mid x)$ 에 접근할 수 있어야 합니다. 고정된 주변 근사 $r(z)$ 를 쓰는 변분 정보 병목(:numref:`subsec_mdl-variational-bottleneck`)이 그러한 상한 하나입니다. 대조 로그 비율 상한인 CLUB :cite:`Cheng.Hao.Dai.ea.2020` 은 $r(z)$ 의 필요성마저 없앱니다. 미니배치 안의 일치 쌍들에 걸쳐 $\log p(z \mid x)$ 를 평균 낸 값에서 어긋난 쌍들의 평균을 빼는 방식이며, $p(z \mid x)$ 가 참 인코더 밀도일 때 기댓값 의미에서 상한이 됩니다. 하지만 표현과 보호 속성 사이에는 해석적 조건부 밀도가 없으므로 그 자리에 신경망을 적합해야 합니다. 그때 상한이 성립하려면 적합된 조건부 분포가 주변 분포 곱보다 참 결합 분포에 KL 발산 기준으로 더 가까워야 하는데, 이는 애초에 없어서 못 썼던 바로 그 밀도를 알지 못하는 한 검증할 수 없는 조건입니다.

<!--en:5c8575b1-->
### 하한의 편향과 분산

<!--en:c8d02af2-->
정확한 최적 크리틱이 주어졌을 때조차 변분 하한들은 날카로운 트레이드오프에 직면합니다. NWJ는 평균적으로 불편이지만 분산이 크고, InfoNCE는 분산이 낮지만 $\log N$ 에 묶여 있습니다(:numref:`subsec_mdl-exact-critics`). :citet:`Poole.Oord.Alemi.ea.2019` 에서는 두 하한 사이를 매끄럽게 보간하는 단일 혼합 매개변수를 도입해 이 트레이드오프를 조절할 수 있게 합니다. 설상가상으로 :citet:`Song.Ermon.2020b` 에서는 분산 폭발이 특정 목적 함수의 결함이 아니라 근본적인 현상임을 증명합니다. 정확한 크리틱을 쓰더라도 NWJ와 Donsker–Varadhan 하한 모두 참 상호정보량에 따라 추정량 분산이 지수적으로 커집니다. 저자들이 제안한 해법은 크리틱의 밀도비를 클리핑하여 약간의 편향을 감수하는 대가로 분산을 길들이는 것입니다. 요컨대 활용 가능한 모든 처방은 오차를 없애는 대신 분산과 편향 사이에서 자리를 옮길 뿐입니다.

<!--en:6ab2338b-->
실제 데이터에서는 참 상호정보량을 아는 경우가 드물기 때문에 같은 저자들은 정답을 몰라도 적용할 수 있는 자기 일관성 정상 작동 점검법을 제안합니다. 신뢰할 만한 추정량이라면 한 변수의 결정론적 함수를 그 변수 옆에 이어 붙여도 값이 변하지 않아야 하고, 단일 쌍 $(X, Y)$ 를 자기 자신의 독립 복사본 두 개로 바꾸면 값이 정확히 두 배가 되어야 합니다. 이미지 데이터셋 위에서 저자들이 평가한 표준 추정량들은 이 기초적인 점검들을 통과하지 못합니다. 실전 경험칙으로서 수 내트 규모의 상호정보량 추정치가 보고되면 반드시 배치 크기의 로그와 먼저 대조해 보고, 여러분의 데이터에서 이러한 일관성 점검을 통과하는지 직접 확인한 뒤에야 추정량을 신뢰하십시오.

<!--en:161096d4-->
### 잡음 섞인 신경망과 병목 관점

<!--en:9cf578d6-->
:numref:`subsec_mdl-compression-debate` 의 압축 논쟁은 :citet:`Tishby.Zaslavsky.2015` 에서 주어진 $I(X; Z)$ 에 대해 도달 가능한 최대 $I(Y; Z)$ 를 추적하는 정보 병목 경계선(:numref:`sec_mdl-information-bottleneck`) 위에 신경망 각 층을 찍어 보자고 제안하면서 시작되었습니다. 하지만 그 소절에서 보았듯 이 발상은 수학적 암초에 부딪힙니다. 연속 입력을 받는 결정론적 신경망에서는 $I(X; Z)$ 가 형식적으로 무한대여서 추적할 유한한 압축 곡선이 애초에 존재하지 않기 때문입니다. :citet:`Goldfeld.Berg.Greenewald.ea.2019` 에서는 은닉 활성화값에 작은 가우스 잡음을 주입해 $I(X; Z)$ 를 유한하게 만듦으로써 질문을 수학적으로 잘 정의된 문제로 바꿉니다. 이 잡음 모델 아래에서는 실제로 학습 중 $I(X; Z)$ 가 줄어들 수 있으며, 저자들은 같은 클래스의 은닉 표현들이 서로 가까워지는 기하학적 군집화(clustering)에서 그 감소의 원인을 찾습니다. 결정론적 신경망 위에서 수행되었던 초기 구간 분할 상호정보량 추정치들이 실제로 포착하고 있던 현상이 바로 이 군집화였다는 설명입니다.

<!--en:e8db4f80-->
## 일반 정보 이론 참고 자료

<!--en:f3e47eb0-->
**도서**

<!--en:5d2dbe48-->
- [Elements of Information Theory — Cover & Thomas](https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X): 엔트로피, KL 발산(이 책에서는 상대 엔트로피라 부름), 상호정보량 및 연쇄 법칙을 정보원 부호화, 채널 용량, 율–왜곡 이론과 함께 제1원리부터 전개하는 고전 대학원 표준 교재로, :numref:`sec_mdl-information_theory`, :numref:`sec_mdl-coding-compression`, :numref:`sec_mdl-mutual-information` 내용과 함께 읽기에 좋습니다.

<!--en:1c9c53df-->
- [Information Theory, Inference, and Learning Algorithms — David MacKay](https://www.inference.org.uk/mackay/itila/): 온라인에서 무료로 공개되어 있으며 책 전반에 걸쳐 정보 이론과 기계 학습을 한데 엮어 설명합니다. 기호 부호와 스트림 부호(산술 부호화 포함)를 다룬 장들은 :numref:`sec_mdl-coding-compression` 의 훌륭한 동반 자료입니다.

<!--en:1fa9ddc6-->
- [Information Theory: From Coding to Learning — Polyanskiy & Wu](https://www.cambridge.org/9781108832908): 통계학과 기계 학습에 초점을 맞춘 현대 대학원 교재로 f-발산, 변분 표현, 데이터 처리에 대한 서술이 :numref:`sec_mdl-divergences-distances` 및 :numref:`sec_mdl-mutual-information` 의 논의를 뒷받침합니다. 이 책의 모태가 된 [MIT 6.441 강의 노트](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/pages/lecture-notes/)도 무료로 열람할 수 있습니다.

<!--en:4940a6ad-->
- [Computational Optimal Transport — Peyré & Cuturi](https://optimaltransport.github.io/book/): 데이터 과학 관점에서 Wasserstein 거리, 엔트로피 정칙화, Sinkhorn 반복을 다루어 :numref:`sec_mdl-test-functions-transport` 의 수송 파트를 뒷받침하며, 전문은 [arXiv](https://arxiv.org/abs/1803.00567)에서도 볼 수 있습니다.

<!--en:ae356d1b-->
- [The Minimum Description Length Principle — Peter Grünwald](https://mitpress.mit.edu/9780262072816/the-minimum-description-length-principle/): 2부 부호와 보편 부호를 통해 통계적 학습을 데이터 압축으로 전개하여 :numref:`subsec_mdl-mdl` 의 주제를 확장하며, 핵심 아이디어는 [무료 튜토리얼 논문](https://arxiv.org/abs/math/0406077)에도 잘 정리되어 있습니다.

<!--en:b4a79945-->
**강의, 튜토리얼 및 소프트웨어**

<!--en:912d6a39-->
- [Stanford EE376A Information Theory — Tsachy Weissman](https://web.stanford.edu/class/ee376a/): 엔트로피, 접두사 부호, 전형 집합을 다루는 학생 필기 공개 [강의 노트](https://web.stanford.edu/class/ee376a/files/scribes/lecture_notes.pdf)를 갖춘 접근성 높은 강좌로 :numref:`sec_mdl-information_theory` 및 :numref:`sec_mdl-coding-compression` 내용과 짝을 이룹니다.

<!--en:268070ac-->
- [Visual Information Theory — Christopher Olah](https://colah.github.io/posts/2015-09-Visual-Information/): 부호어 길이에서 출발해 엔트로피, 교차 엔트로피, 상호정보량까지 시각적 직관으로 쌓아 올리는 입문 글로 :numref:`sec_mdl-information_theory`, :numref:`sec_mdl-coding-compression`, :numref:`sec_mdl-mutual-information` 내용과 함께 읽기 좋습니다.

<!--en:ce625855-->
- [From GAN to WGAN — Lilian Weng](https://lilianweng.github.io/posts/2017-08-20-gan/): 생성 모델을 위한 KL, 젠센–섀넌, Wasserstein 손실을 명쾌하게 비교하며 :numref:`sec_mdl-divergences-distances` 및 :numref:`sec_mdl-test-functions-transport` 의 내용과 나란히 대응합니다.

<!--en:bc259aa4-->
- [POT: Python Optimal Transport — Flamary et al.](https://pythonot.github.io/): 정확한 최적 수송과 엔트로피 정칙화 Sinkhorn 반복 솔버를 모두 제공하는 오픈소스 Python 라이브러리로, 직접 보유한 데이터셋 위에서 :numref:`sec_mdl-optimal-transport` 의 거리들을 계산할 때 유용합니다.

<!--en:13e6eab6-->
- [Generative Modeling by Estimating Gradients of the Data Distribution — Yang Song](https://yang-song.net/blog/2021/score/): 왜 스코어 함수가 정규화 상수를 피할 수 있는지와 스코어 매칭이 이를 어떻게 데이터에 적합하는지(:numref:`sec_mdl-scores` 내용)를 알기 쉽게 설명한 뒤 샘플링과 확산 모델로 나아가는 튜토리얼입니다.

<!--en:d63f4e40-->
**기초 논문**

<!--en:ab57dafd-->
- [Language Modeling Is Compression — Delétang et al.](https://arxiv.org/abs/2309.10668): 언어 모델의 다음 토큰 확률을 산술 부호기와 결합하여 :numref:`subsec_mdl-lm-compressor` 에서 시연한 바로 그 아이디어를 탐구합니다.

<!--en:6a1067d6-->
- [f-GAN: Training Generative Neural Samplers using Variational Divergence Minimization — Nowozin et al.](https://arxiv.org/abs/1606.00709): :numref:`sec_mdl-f-gan-dual` 에서 유도했듯 임의의 f-발산이 펜셸 켤레 하한을 통해 적대적 훈련 목적 함수를 낳음을 보입니다.

<!--en:ebed8555-->
- [A Kernel Two-Sample Test — Gretton et al.](https://jmlr.org/papers/v13/gretton12a.html): :numref:`sec_mdl-ipm-mmd` 의 최대 평균 불일치, 불편 이표본 추정량, 그리고 그에 기반한 가설 검정을 도입한 논문입니다.

<!--en:ac6b4748-->
- [Wasserstein GAN — Arjovsky et al.](https://arxiv.org/abs/1701.07875): 지지집합이 겹치지 않을 때도 그레이디언트가 유의미하게 유지되도록 젠센–섀넌 발산을 Wasserstein-1 거리로 대체하며 :numref:`sec_mdl-optimal-transport` 의 수송 논의와 짝을 이룹니다.

<!--en:d6f3fa17-->
- [Estimation of Non-Normalized Statistical Models by Score Matching — Aapo Hyvärinen](https://jmlr.org/papers/v6/hyvarinen05a.html): :numref:`sec_mdl-scores` 의 두 핵심 단계인 로그 밀도 그레이디언트 매칭과 부분적분을 통한 미지 데이터 스코어 제거로 비정규화 모델을 적합합니다.

<!--en:58989f40-->
- [A Kernelized Stein Discrepancy for Goodness-of-fit Tests — Liu, Lee & Jordan](https://proceedings.mlr.press/v48/liub16.html): :numref:`sec_mdl-ksd` 에서 소개했듯 쌍별 커널 평가만을 써서 스코어로만 알려진 모델로부터 표본이 나왔는지 검정합니다.

<!--en:9c21094d-->
- [The Information Bottleneck Method — Tishby, Pereira & Bialek](https://arxiv.org/abs/physics/0004057): :numref:`sec_mdl-information-bottleneck` 에서 다룬 프레임워크인, $Y$ 에 대한 정보는 보존하면서 $X$ 를 압축하는 문제를 정식화합니다.

<!--en:a3fdafab-->
- [Estimating Mutual Information — Kraskov, Stögbauer & Grassberger](https://arxiv.org/abs/cond-mat/0305641): 최근접 이웃 거리들로부터 연속 변수의 상호정보량을 추정하며, scikit-learn의 [`mutual_info_regression`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_regression.html)이 바탕을 둔 :numref:`subsec_mdl-ksg` 의 추정량을 제안했습니다.

<!--en:9fed735f-->
- [On Variational Bounds of Mutual Information — Poole et al.](https://arxiv.org/abs/1905.06922): Barber–Agakov, Donsker–Varadhan, NWJ, InfoNCE 하한을 단일 프레임워크로 통합하고 편향–분산 트레이드오프를 분석하여 :numref:`sec_mdl-mi-variational-bounds` 의 전개를 뒷받침합니다.

<!--en:e06d1664-->
- [Representation Learning with Contrastive Predictive Coding — van den Oord et al.](https://arxiv.org/abs/1807.03748): :numref:`sec_mdl-infonce` 에서 전개했듯 자기지도 표현 학습을 위한 상호정보량 하한으로서 InfoNCE 손실을 도입했습니다.

<!--en:e67f7d89-->
[토론](https://d2l.discourse.group/t/36867)
