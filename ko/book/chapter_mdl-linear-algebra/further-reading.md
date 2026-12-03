<!--en:7902ddfd-->
# 더 읽을거리

<!--en:45df84d7-->
이 절은 본 장에서 전개한 선형대수를 수치해석학, 무작위 행렬 이론, 딥러닝 응용과 연결한 뒤 장의 핵심 주제를 다루는 엄선된 교재와 강좌 목록을 소개합니다. 주된 관심사가 딥러닝이라면 무작위 사영, 반복 해법, 무작위 행렬과 훈련 가능 깊이, 스케칭부터 읽고 마지막 두 항목인 저랭크 어텐션과 스펙트럼 노름 옵티마이저로 건너뛰십시오. 이 책의 다른 어떤 내용도 이 절에 의존하지 않습니다.

<!--en:699aefbb-->
## 기하학과 선형 변환

<!--en:73d04265-->
### 다른 내적들: 커널 방법

<!--en:82d3bfd8-->
:numref:`subsec_mdl-nearest-mean` 의 최근접 평균 규칙은 단일 점곱을 통해 테스트 이미지를 두 클래스 평균과 비교하여 분류하므로 결정 경계가 평평한 초평면으로 고정됩니다. 티셔츠와 셔츠를 구분할 때처럼 클래스가 휘어져 있거나 여러 군집으로 나뉘어 있으면 그러한 단순함은 곧바로 한계에 부딪힙니다. 커널 방법(kernel methods)은 기하학적 규칙은 그대로 둔 채 내적만 바꿉니다. $\mathbf{x}\cdot\mathbf{x}_i$ 를 다른(때로는 무한 차원인) 특성 공간에서의 진정한 내적에 대응하는 유사도 함수 $k(\mathbf{x},\mathbf{x}_i)$ 로 대체하는 것입니다. 그러면 클래스 평균은 그 숨겨진 공간에서의 평균이 되고, 모든 훈련 예제가 가중치 $k(\mathbf{x},\mathbf{x}_i)$ 로 투표하며, 결과 경계는 원래 입력 공간에서 자유롭게 휘어질 수 있습니다. 어느 훈련 점들이 실제로 0 아닌 가중치를 가져야 하는지 묻는 질문이 곧장 서포트 벡터 머신(support vector machine)으로 이어집니다. :citet:`Scholkopf.Smola.2002` 의 저서는 바로 이 분류기로 첫 장을 열고 그로부터 커널 방법의 전체 이론을 구축합니다.

<!--en:d94e6320-->
### 무작위 사영

<!--en:ce2bf907-->
:numref:`sec_mdl-geometry-linear-algebraic-ops` 에서는 고차원 공간 $\mathbb{R}^d$ 의 무작위 방향들이 서로 거의 직교함을 보았습니다. 놀랍게도 이 기하학적 특성 덕분에 데이터를 전혀 들여다보지 않고도 데이터셋의 차원을 줄일 수 있습니다. 존슨–린덴슈트라우스 보조정리(Johnson–Lindenstrauss lemma) :cite:`Johnson.Lindenstrauss.1984` 는 임의의 점 $n$ 개 모임에 적절히 스케일링된 무작위 가우시안 행렬을 곱해 $\varepsilon^{-2}\log n$ 차수의 $k$ 차원으로 사영하면 높은 확률로 $\binom{n}{2}$ 개 모든 쌍별 거리가 $1\pm\varepsilon$ 배율 이내로 보존됨을 보장합니다. 주성분 분석(:numref:`subsec_mdl-pca`)과 달리 무작위 사영은 완전히 데이터 독립적이며 목표 차원 $k$ 가 원래 공간의 차원 $d$ 에 의존하지도 않습니다. 따라서 $d$ 가 $\varepsilon^{-2}\log n$ 보다 훨씬 클 때 가장 큰 효과를 발휘합니다. :citet:`Dasgupta.Gupta.2003` 에서는 명시적 상수를 갖춘 매우 짧은 증명을 제시하며, :citet:`Vershynin.2018` 의 교재는 확률 벡터 집중 이론이라는 더 넓은 맥락 속에 이 보조정리를 위치시킵니다.

<!--en:ae60100d-->
### 대규모 선형 연립방정식 풀이

<!--en:2b99d2ca-->
:numref:`subsec_mdl-numerical-issues` 에서는 LU 분해로 선형 연립방정식을 풀고 거대한 희소 행렬의 역행렬은 대개 조밀해진다는 점을 지적했습니다. 병리적인 최악 사례 행렬들이 존재함에도 부분 피벗팅(partial pivoting)을 곁들인 가우스 소거법은 왜 부동 소수점 산술에서 그토록 믿음직하게 작동할까요? :citet:`Trefethen.Bau.1997` 의 교재는 최악 사례와 실제 안정성 사이의 이 간극을 명쾌하게 설명하며, :citet:`Higham.2002` 의 저서는 결정판에 해당하는 반올림 오차 분석을 제공합니다.

<!--en:aaacf8de-->
대규모 환경에서 희소 솔버는 결코 $\mathbf{A}^{-1}$ 을 만들지 않으며 조밀한 LU 인자 생성조차 피하는 경우가 많습니다. 희소 직접 해법은 소거 과정에서 새로운 비영(nonzero) 원소가 최소한으로만 생기도록 미지수 순서를 정교하게 재배열합니다. 반복 해법은 한 걸음 더 나아가 거듭제곱 반복(:numref:`subsec_mdl-power-iteration`)과 마찬가지로 오직 행렬-벡터 곱 $\mathbf{A}\mathbf{x}$ 만을 통해 행렬에 접근합니다. $\mathbf{A}$ 가 대칭 양의 정부호일 때 :citet:`Hestenes.Stiefel.1952` 의 켤레 경사법(conjugate gradient method)은 $\kappa$ 를 :numref:`subsec_mdl-condition-number` 의 조건수라 할 때 $k$ 스텝 후 $\mathbf{A}$ 가 유도하는 노름에서 오차를 최소 $2\bigl((\sqrt\kappa-1)/(\sqrt\kappa+1)\bigr)^k$ 배율 이하로 줄입니다. :citet:`Golub.Van-Loan.1996` 의 저서가 켤레 경사법과 그 변형들을 상세히 다룹니다.

<!--en:e7fb8fcf-->
### 축약 순서와 텐서 분해

<!--en:f7838f1a-->
:numref:`subsec_mdl-einsum` 의 `einsum` 표기법은 여러 텐서를 축약한 수학적 결과만 지정할 뿐 쌍별 축약을 수행하는 순서는 열어 둡니다. 그 선택이 극적인 차이를 만드는데, $n\times n$ 행렬들에서 $(\mathbf{A}\mathbf{B})\mathbf{x}$ 는 약 $n^3$ 회 곱셈이 드는 반면 $\mathbf{A}(\mathbf{B}\mathbf{x})$ 는 $2n^2$ 회면 충분합니다. 많은 인자가 얽혀 있을 때 가장 저렴한 순서를 고르는 일은 괄호 묶기 탐색 문제가 되며 `np.einsum(..., optimize=True)`와 `opt_einsum` 패키지 :cite:`Smith.Gray.2018` 가 이를 자동화합니다.

<!--en:efaab0e0-->
저랭크 근사 아이디어는 행렬을 넘어 고차 텐서로도 확장되지만 냉정한 함정이 따릅니다. 3차 텐서는 랭크-1 외적 $\mathbf{a}_i\otimes\mathbf{b}_i\otimes\mathbf{c}_i$ 들의 합(CP 분해), 작은 코어 텐서에 모드별 인자 행렬을 곱한 형태(터커 분해, Tucker decomposition), 또는 3차 코어들의 사슬(:citet:`Oseledets.2011` 의 텐서 트레인)로 쓸 수 있습니다. 아쉽게도 일반 텐서에서는 에카르트–영 정리만큼 깔끔한 결과가 성립하지 않습니다. CP 랭크를 구하는 문제는 NP-난해(NP-hard)이며 주어진 CP 랭크의 최적 근사가 아예 존재하지 않을 수도 있습니다. :citet:`Kolda.Bader.2009` 의 개관 논문이 CP 및 터커 분해와 그 알고리즘의 표준 안내서입니다.

<!--en:058d0ee7-->
## 고윳값과 스펙트럼

<!--en:e07275d5-->
### 실전에서의 고윳값 계산

<!--en:192071c2-->
5차 이상 일반 다항식의 근에는 거듭제곱근 공식이 없으므로 모든 실용 고윳값 솔버는 반복법을 써야 합니다. 설상가상으로 다항식의 근은 계수의 미세한 반올림 오차에 극도로 민감할 수 있어 어떤 상용 라이브러리도 :numref:`subsec_mdl-finding-eigenvalues` 의 특성다항식을 직접 세우지 않습니다. 그 대신 `eig`는 먼저 $O(n^3)$ 연산으로 직교 닮음 변환을 적용해 행렬을 헤센베르크 형태(Hessenberg form, 첫 번째 부대각선 아래가 모두 0)로 축소한 다음 이동 QR 알고리즘(shifted QR algorithm)을 실행합니다. 즉 $\mathbf{H}-\mu\mathbf{I}=\mathbf{Q}\mathbf{R}$ 로 분해하고 $\mathbf{R}\mathbf{Q}+\mu\mathbf{I}$ 를 만드는 과정을 반복합니다. 매 스텝이 닮음 변환이므로 고윳값은 절대 변하지 않으면서 부대각 원소들이 0으로 줄어들어 대각선 위에 스펙트럼이 드러납니다(실수 행렬의 복소 켤레쌍은 $2\times 2$ 대각 블록으로 안착). 대칭 행렬에서는 헤센베르크 형태가 삼중대각(tridiagonal) 행렬이 되며 `eigh`가 이 구조를 활용해 큰 속도 향상을 얻습니다. :citet:`Trefethen.Bau.1997` 의 교재는 부분 공간 위의 거듭제곱 반복으로부터 QR 알고리즘을 깔끔하게 유도하고, :citet:`Golub.Van-Loan.1996` 의 저서는 실무 구현의 공학적 세부 사항을 제공합니다.

<!--en:60662639-->
### 유사 스펙트럼과 크라이스 행렬 정리

<!--en:4f407776-->
:numref:`subsec_mdl-pseudospectra` 에서는 비정규 행렬의 고윳값들이 단위 원판 내부에 있더라도 $\|\mathbf{A}^k\|_2$ 의 큰 과도 성장을 막지 못함을 보았습니다. 크라이스 행렬 정리(Kreiss matrix theorem)는 유사 스펙트럼의 시각적 직관을 정량적 상하한으로 바꾸어 줍니다. 크라이스 상수를 $K(\mathbf{A})=\sup_{|z|>1}(|z|-1)\|(z\mathbf{I}-\mathbf{A})^{-1}\|_2$ 로 정의하면 임의의 $n\times n$ 행렬에 대해 최악 거듭제곱 노름이 $K(\mathbf{A})\le\sup_k\|\mathbf{A}^k\|_2\le e\,n\,K(\mathbf{A})$ 사이에 끼입니다. 하한은 :numref:`sec_mdl-spectra-in-practice` 의 연습 문제에서 직접 증명할 수 있으며, 상한은 유사 스펙트럼이 단위 원판에 바짝 밀착된 행렬에서는 무한한 과도 성장이 일어날 수 없음을 보장합니다. :citet:`Trefethen.Embree.2005` 의 저서는 선형화된 모든 고윳값이 엄격히 안정적임에도 난류로 전이하는 유체 흐름이라는 고전적 응용을 포함해 이 이론을 깊이 있게 전개합니다.

<!--en:9172f9f3-->
### 혼합 시간과 스펙트럼 간격

<!--en:5fbf65b9-->
:numref:`sec_mdl-eigendecompositions` 의 2페이지 마르코프 연쇄에서는 두 번째 고윳값이 $1/4$ 이기 때문에 정상 분포까지의 거리가 매 클릭마다 4분의 1로 줄어들었습니다. 일반적인 마르코프 연쇄가 혼합(mixing)되는 데는 몇 스텝이 필요할까요? 가역(reversible) 연쇄에서 $1$ 을 제외한 모든 고윳값 중 최대 절댓값을 $\lambda_\star$ 라 합시다. 정상 분포와의 총변동 거리(total variation distance)가 $\varepsilon$ 이내로 들어오는 데 필요한 스텝 수는 상하한 모두 $1/(1-\lambda_\star)$ 의 상수배로 묶이며, 상수는 $\varepsilon$ 과 최소 정상 확률에 의존합니다. 현재 상태에 최소 $1/2$ 확률로 머무는 지연(lazy) 연쇄에서는 모든 고윳값이 음이 아니므로 $\lambda_\star$ 가 곧 두 번째 고윳값 $\lambda_2$ 가 됩니다. 그러면 치거 부등식(Cheeger's inequality)이 스펙트럼 간격 $1-\lambda_2$ 의 상하한을 임의의 부분집합에서 빠져나가는 정상 질량 대비 최소 확률 흐름인 연쇄의 *전도도*(conductance)와 연결합니다. 다시 말해 그래프의 병목 구조에서 수렴률을 직접 읽어 낼 수 있습니다. :citet:`Levin.Peres.2017` 의 교재는 :numref:`subsec_mdl-pagerank` 에서 인용한 :citet:`Horn.Johnson.2012` 의 수렴 결과들과 더불어 이 이론을 명료하게 설명합니다.

<!--en:5b7bc8fd-->
### 무작위 행렬과 훈련 가능 깊이

<!--en:8132756a-->
:numref:`subsec_mdl-jacobian-products` 에서는 개별 층 야코비 행렬의 스펙트럼 반경이 긴 야코비 행렬 곱의 거동을 통제하지 못함을 확인했습니다. 그렇다면 아주 깊은 신경망을 초기 상태에서부터 훈련할 수 있는지는 무엇이 결정할까요? :citet:`Saxe.McClelland.Ganguli.2014` 에서는 심층 선형 신경망의 학습 동역학을 정확히 풀어 직교 초기 가중치는 깊이와 무관하게 훈련 시간을 일정하게 유지하는 반면, 스케일링된 가우시안 가중치는 깊이가 깊어질수록 학습을 느려지게 함을 보였습니다. 이를 비선형 신경망으로 확장한 :citet:`Pennington.Schoenholz.Ganguli.2017` 에서는 자유 확률론(free probability)을 사용해 입출력 야코비 행렬의 전체 특잇값 분포를 계산하고, 모든 특잇값이 $1$ 근처에 촘촘히 모이는 영역인 *동역학적 등거리성*(dynamical isometry)이 직교 가중치와 $\tanh$ 활성화값 조합으로는 달성 가능하지만 ReLU로는 불가능하며, 이 영역에서 초기화된 신경망이 큰 깊이에서 훨씬 빠르게 훈련됨을 보였습니다.

<!--en:71964f0e-->
### 훈련된 가중치의 스펙트럼

<!--en:529080ae-->
:numref:`subsec_mdl-sample-covariance-mp` 의 마르첸코–파스투르 법칙은 갓 초기화된 신경망 가중치 행렬의 모습인 순수 독립 잡음 행렬의 특잇값 스펙트럼을 기술합니다. :citet:`Martin.Mahoney.2021` 에서는 훈련된 신경망 가중치의 스펙트럼을 이 무작위 행렬 기준선과 비교하여 훈련 과정이 뚜렷한 이상치들과 두꺼운 거듭제곱 법칙 꼬리를 동시에 만들어 냄을 관찰하고, 그 꼬리 지수를 암묵적 자기 정칙화의 징표로 해석합니다. 마르첸코–파스투르 분포로부터의 이러한 이탈은 수많은 아키텍처에서 일관되게 나타나지만, 테스트 데이터 평가 없이 꼬리 지수만으로 모델 품질의 순위(랭크)를 매기는 것은 증명된 정리라기보다 경험적 상관관계로 남아 있습니다.

<!--en:ca1c595c-->
## 절단된 SVD 너머의 저랭크 기법

<!--en:74a64460-->
### 행렬 완성과 핵 노름

<!--en:89c3f7a7-->
영화 평점 행렬은 전체 원소 중 단 몇 퍼센트만 관측되어 있는 경우가 흔한 반면, 에카르트–영 정리(:numref:`subsec_mdl-eckart-young`)를 쓰려면 행렬 전체를 미리 알고 있어야 합니다. 행렬 완성(matrix completion)은 관측된 모든 원소와 일치한다는 제약 아래, 벡터 희소성을 대신하는 $\ell_1$ 노름과 똑같은 방식으로 행렬 랭크의 볼록 대리 함수 역할을 하는 *핵 노름*(nuclear norm) $\|\mathbf{Z}\|_*=\sum_i\sigma_i$ 를 최소화하여 이 간극을 메웁니다. :citet:`Candes.Recht.2009` 에서는 특이 벡터들이 몇 개 스파이크에 집중되지 않고 좌표 전반에 고루 퍼져 있기만 하면, 이 볼록 최적화 문제가 $n^2$ 보다 훨씬 적은 수의 무작위 관측 원소만으로도 높은 확률로 기저 저랭크 행렬을 정확히 복원함을 증명했습니다. Soft-Impute :cite:`Mazumder.Hastie.Tibshirani.2010` 는 결측치 채우기 단계와 특잇값의 소프트 임곗값 처리를 번갈아 수행하여 이 문제의 벌점 부여 버전을 풉니다.

<!--en:b8f801e1-->
### CUR 분해와 스케칭

<!--en:a57c7e9f-->
절단된 SVD는 근사 오차 면에서는 최적이지만 특이 벡터들이 모든 행과 열을 뒤섞어 해석하기 어렵고, $m\times n$ 행렬의 전체 SVD 계산에 $O(mn\min(m,n))$ 연산이 듭니다. 반면 CUR 분해는 데이터 행렬의 실제 열 $\mathbf{C}$ 와 실제 행 $\mathbf{R}$ 을 작은 코어 행렬 $\mathbf{U}$ 로 연결해 근사를 구축합니다. :numref:`subsec_mdl-eckart-young` 에서는 노름이 가장 큰 열들을 고르는 순진한 전략이 절단된 SVD에 크게 뒤처지는 모습을 보았습니다. :citet:`Mahoney.Drineas.2009` 에서는 이를 해결하는 방법을 제시합니다. 상위 특이 벡터들 위로 사영한 제곱 길이인 *레버리지 점수*(leverage score)에 비례해 열과 행을 샘플링하면 높은 확률로 에카르트–영 오차의 작은 상수배 이내에 들어옵니다.

<!--en:b110febd-->
더 넓게 보면 :numref:`subsec_mdl-spectrum-control` 의 무작위 치역 탐색기 :cite:`Halko.Martinsson.Tropp.2011` 는 거대한 행렬에 얇은 무작위 행렬을 곱한 뒤 훨씬 작은 스케치 위에서 문제를 푸는 *스케칭*(sketching)의 한 예입니다. :citet:`Woodruff.2014` 의 개관 논문은 똑같은 아이디어가 어떻게 최소제곱법과 회귀를 가속하여 원본 데이터셋보다 훨씬 적은 수의 행만 가진 스케치로부터 최적 해의 $1+\varepsilon$ 배율 이내인 해를 반환하는지 조망합니다.

<!--en:660c6dd9-->
### 어댑터 변형 기법

<!--en:7c0a009a-->
LoRA(:numref:`subsec_mdl-low-rank-updates`)는 저랭크 업데이트 $\mathbf{B}\mathbf{A}$ 를 $\mathbf{B}=\mathbf{0}$ 과 무작위 $\mathbf{A}$ 로 초기화하므로, 극초반 그레이디언트 스텝들은 사전 훈련 가중치와 무관한 무작위 $k$ 차원 부분 공간을 통해서만 입력을 바라봅니다. 여러 변형 기법들이 간단한 방식으로 이 초기화나 매개변수화를 개선합니다. PiSSA :cite:`Meng.Wang.Zhang.2024` 는 $\mathbf{B}\mathbf{A}$ 를 사전 훈련 가중치의 랭크-$k$ 절단된 SVD로 초기화하고 잔차를 동결하여 미세 조정이 즉시 원래 행렬의 주성분 방향들을 적응시키도록 합니다. DoRA :cite:`Liu.Wang.Yin.ea.2024` 는 각 가중치 열을 스칼라 크기와 단위 방향으로 분해한 뒤 크기는 직접 훈련하고 방향에만 저랭크 업데이트를 적용합니다.

<!--en:c20051e6-->
### 어텐션에서의 저랭크 구조

<!--en:b677cf9a-->
$n$ 개 토큰 시퀀스에 대한 셀프 어텐션은 $n\times n$ 점수 행렬을 형성하며, 어텐션 장들에 등장하는 여러 효율적 아키텍처는 그 점수 행렬이나 KV 캐시를 저랭크 인수분해로 대체합니다. 선형 어텐션(:numref:`sec_windowed-linear-attention`)은 어텐션 점수를 특성 점곱 $\phi(\mathbf{q})\cdot\phi(\mathbf{k})$ 로 표현하여 점수 행렬의 랭크를 특성 차원 이하로 제한합니다. 멀티헤드 잠재 어텐션(multi-head latent attention, :numref:`subsec_kv-cache-low-rank`) :cite:`DeepSeek-AI.2024` 은 모든 헤드의 키와 값을 따로 저장하는 대신 토큰당 단일 저차원 잠재 벡터만 저장해 캐시를 압축합니다. Linformer :cite:`Wang.Li.Khabsa.ea.2020` 는 훈련된 어텐션 행렬의 특잇값이 빠르게 감쇠한다는 실증적 관찰에서 출발하여 시퀀스 차원을 따라 키와 값을 고정 길이로 사영합니다.

<!--en:89b36b62-->
### 다른 노름 아래에서의 최대 경사 하강

<!--en:48a7c0f1-->
:numref:`subsec_mdl-orthogonalized-updates` 에서는 그레이디언트 행렬의 극인자 $\mathbf{U}\mathbf{V}^\top$ 를 계산했습니다. 기하학적으로 이 행렬은 스텝 크기를 유클리드 노름 대신 스펙트럼 노름으로 잴 때의 최대 경사 하강(steepest descent) 방향입니다. :citet:`Bernstein.Newhouse.2024` 에서는 이 관찰을 딥러닝 옵티마이저의 통합 관점으로 발전시킵니다. 이동평균을 끄면 Adam은 부호 하강($\ell_\infty$ 노름 아래의 최대 경사 하강)으로 환원되고, Shampoo는 스펙트럼 노름 아래의 최대 경사 하강으로 환원됩니다. 이 관점에서는 각 층에 맞는 노름을 고르는 것이 핵심 설계 결정이며 업데이트 규칙은 그로부터 자동으로 따라옵니다. 이 아이디어 위에 구축된 스펙트럼 노름 옵티마이저는 :numref:`sec_muon` 에서 다룹니다.

<!--en:4bf0c8ae-->
## 도서, 강좌 및 강의 노트

<!--en:f3e47eb0-->
**도서**

<!--en:da56012a-->
- Deisenroth, Faisal, Ong의 [Mathematics for Machine Learning](https://mml-book.github.io/): 머신러닝 관점에서 이 장의 내용을 다루는 무료 교재(2장 선형대수, 3장 해석기하학, 4장 행렬 분해).

<!--en:b9fd7f74-->
- Boyd와 Vandenberghe의 [Introduction to Applied Linear Algebra: Vectors, Matrices, and Least Squares](https://web.stanford.edu/~boyd/vmls/): 최소제곱법과 데이터를 중심으로 구성된 슬라이드 및 코드가 포함된 무료 교재로 :numref:`sec_mdl-geometry-linear-algebraic-ops` 및 :numref:`sec_mdl-svd-low-rank` 의 내용과 잘 어울립니다.

<!--en:8a9663f0-->
- Gilbert Strang의 [Introduction to Linear Algebra, 6th ed.](https://math.mit.edu/~gs/linearalgebra/ila6/indexila6.html) 및 [Linear Algebra and Learning from Data](https://math.mit.edu/~gs/learningfromdata/): 열 그림과 네 가지 기본 부분 공간을 중심으로 구성된 고전 입문서와 데이터 분석 및 최적화를 위한 SVD 중심 후속서.

<!--en:1bdf237e-->
- Sheldon Axler의 [Linear Algebra Done Right, 4th ed.](https://linear.axler.net/): 행렬식 없이 고윳값, 연산자, 스펙트럼 정리(:numref:`sec_mdl-eigendecompositions`)를 전개하는 무료 교재.

<!--en:0fc9888a-->
- Trefethen과 Bau의 [Numerical Linear Algebra](https://people.maths.ox.ac.uk/trefethen/text.html): 조건수, 안정성, QR, 그리고 `solve`, `eig`, `svd` 이면의 부동 소수점 알고리즘을 알기 쉽게 다룬 교재.

<!--en:6eeb657c-->
**강좌 및 튜토리얼**

<!--en:ab5ecc55-->
- Gilbert Strang의 [MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) 및 [MIT 18.065 Matrix Methods in Data Analysis, Signal Processing, and Machine Learning](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/): 강의 노트와 연습 문제 세트가 완비된 전체 강의 과정.

<!--en:72749a6f-->
- 3Blue1Brown의 [Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) 및 Steve Brunton의 [Singular Value Decomposition](https://www.youtube.com/playlist?list=PLMrJAkhIeNNSVjnsviglFoY2nXildDCcv): 선형 변환, 행렬식, 고유벡터, SVD를 다루는 시각적 강의 시리즈.

<!--en:f2a84ae3-->
- Kolter와 Do(스탠퍼드 CS229)의 [Linear Algebra Review and Reference](https://cs229.stanford.edu/section/cs229-linalg.pdf) 및 Ström, Åström, Akenine-Möller의 [Immersive Linear Algebra](http://immersivemath.com/ila/index.html).

<!--en:161de105-->
[토론](https://d2l.discourse.group/t/36856)
