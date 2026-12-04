<!--en:5a7d784a-->
# 선형대수

<!--en:0c6eb0f1-->
이 책에 등장하는 모든 신경망은 행렬 곱으로 이루어져 있습니다. 선형 층은 입력에 가중치 행렬을 곱하고, 어텐션은 쿼리에 키를 곱하며, 순환 신경망은 매 스텝마다 은닉 상태에 동일한 행렬을 곱합니다. :numref:`sec_linear-algebra` 에서는 행렬이 자신이 작용하는 벡터에 실제로 *무엇을 하는지* 묻지 않은 채 이러한 곱을 계산했습니다. 선택적으로 읽을 수 있는 이 장은 증명까지 포함하여 그 기하학적 질문을 본격적으로 다룹니다. 본문의 어떤 내용도 이 장을 선수 조건으로 요구하지 않지만, 행렬 곱 이면의 기하학을 이해하면 책에 나오는 거의 모든 모델을 읽는 시야가 달라집니다.

<!--en:11da4ad8-->
784픽셀짜리 Fashion-MNIST 이미지가 256개의 특성으로 사상되는 과정을 생각해 봅시다. 두 이미지는 얼마나 유사할까요? 이 층은 얼마나 많은 정보를 버릴까요? 그리고 같은 선형 변환을 연속으로 50번 적용하면 어떤 일이 벌어질까요? 784차원 공간에 그림을 직접 그릴 수는 없으므로, 평면 기하학을 임의의 차원으로 옮겨 주는 대수학에서 그 답을 얻어야 합니다.

<!--en:cde83739-->
복잡한 행렬도 적절한 방향을 따라 바라보면 투명하게 드러납니다. 1810년경 가우스(Gauss)는 미지수보다 관측값이 더 많은 상황에서 최소제곱법을 이용해 소행성 팔라스(Pallas)의 궤도를 적합했는데, 이 문제는 첫 번째 절에서 풀고 마지막 절에서 다시 살펴봅니다. 정규직교 축에서는 길이와 각도가 점곱으로 환원되고, 고유벡터 방향을 따라서는 정사각 행렬이 각 방향을 단일 스칼라만큼 늘리거나 줄이며, 한 쌍의 특이 기저에서는 *어떠한* 행렬이든 독립적인 신축(stretch)들로 분해됩니다. 이러한 개념들은 어텐션이 왜 점수를 $\sqrt{d}$ 로 나누는지(:numref:`sec_attention-scoring-functions`), 순환 신경망의 그레이디언트가 언제 폭발하는지(:numref:`sec_bptt`), 그리고 저랭크 어댑터(low-rank adapter)가 무엇을 표현할 수 있는지 설명해 줍니다.

<!--en:f7f9125b-->
이 장은 두 단계로 진행됩니다. 첫째, 행렬을 한 번 적용합니다. :numref:`sec_mdl-geometry-linear-algebraic-ops` 에서는 길이, 각도, 그리고 부분 공간에서 가장 가까운 점을 찾아 주는 정사영을 고차원으로 확장하고, :numref:`sec_mdl-linear-maps` 에서는 어떤 방향이 0으로 붕괴하는지와 언제 선형 변환이 가역인지를 추적합니다. 둘째, 행렬에 맞춘 좌표계를 선택합니다. 대칭 행렬의 고유벡터와 스펙트럼 정리(:numref:`sec_mdl-eigendecompositions`), 고윳값만으로는 놓치게 되는 비정규(non-normal) 거동(:numref:`sec_mdl-spectra-in-practice`), 그리고 임의의 형상에 대해 최적의 저랭크 절단을 제공하는 특이 벡터와 특잇값 분해(:numref:`sec_mdl-svd-low-rank`)를 다룹니다. 장 전체에 걸쳐 작은 두 행렬이 직관을 점검하는 기준점 역할을 합니다. 복소수 고윳값을 갖는 $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 와 고유벡터들이 평면 전체를 생성하지 못하는 전단 행렬(shear) $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 입니다.

<!--en:3796f690-->
처음 읽을 때는 $n$ 차원 행렬식 부분과 :numref:`sec_mdl-spectra-in-practice` 의 게르시고린 원판, 페이지랭크(PageRank), 유사 스펙트럼(pseudospectra) 논의를 가볍게 훑고 넘어가도 좋습니다. 수치 고윳값 해법과 선형 연립방정식 해법은 :numref:`sec_mdl-linear-algebra-further-reading` 에서 개관합니다.

<!--en:21595c10-->
선형대수: 기하학, 스펙트럼, 저랭크 구조<br>**사영 · 선형 변환 · 고윳값 분해 · 스펙트럼 안정성 · 특잇값 분해**

<!--en:8e674e67-->
::: {.slide title="딥러닝에 기하학적 선형대수가 필요한 이유"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:499aa373-->
- **기계적 곱셈을 넘어서:** $\mathbf{X}\mathbf{W}$ 를 기하학적으로 바라보면 층이 $\mathbb{R}^d$ 에서 무엇을 보존하고 붕괴시키며 증폭하는지 드러난다.

<!--en:fe24de8c-->
- **고차원 직관:** 점곱은 길이, 각도, 직교 그림자(정사영) 개념을 784픽셀 이미지나 4096차원 임베딩으로 확장한다.

<!--en:b186d65d-->
- **자연스러운 축 선택:** 정규직교 부분 공간 기저, 고유벡터, 특이 벡터를 따라 바라보면 행렬의 작용이 투명해진다.

<!--en:e9eba208-->
::: {.slide title="2단계 로드맵: 단일 선형 변환에서 고유 축으로"}

<!--en:ddfd1d8f-->
[장 구성]{.kicker}

<!--en:a8f4aa03-->
- **1단계: 표준 좌표계 (§§{sec_mdl-geometry-linear-algebraic-ops}–§{num:sec_mdl-linear-maps}):** 유사도를 측정하고 부분 공간에 사영하며($\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$, $\mathbf{A} = \mathbf{Q}\mathbf{R}$), 살아남는 차원과 붕괴하는 차원을 추적한다($\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$, $\det\mathbf{A}$).

<!--en:39983e36-->
- **2단계: 행렬 맞춤형 좌표계 (§§{sec_mdl-eigendecompositions}–§{num:sec_mdl-svd-low-rank}):** 반복 적용되는 정사각 선형 변환을 대각화하고($\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$), 거듭제곱 반복과 비정규 성장을 분석하며, 임의의 $m \times n$ 행렬을 SVD로 분해한다($\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$).

<!--en:632b51b4-->
::: {.slide title="§{num:chap_mdl-linear-algebra}장의 3대 핵심 정리"}

<!--en:2c5478a1-->
[핵심 이론]{.kicker}

<!--en:af4f3570-->
- **1. 정사영 ($\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$):** 부분 공간 $S$ 에서 가장 가까운 점은 잔차 $\mathbf{y} - \mathbf{P}\mathbf{y} \perp S$ 를 남겨 최소제곱법을 직각삼각형 문제로 바꾼다.

<!--en:5fa31978-->
- **2. 스펙트럼 정리 ($\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$):** 모든 실대칭 행렬은 실수 고윳값과 정규직교 고유기저를 가진다.

<!--en:824da38e-->
- **3. 에카르트–영–미르스키 정리 ($\mathbf{A}_k$):** SVD를 랭크 $k$ 에서 절단하면 스펙트럼 노름과 프로베니우스 노름 모두에서 최적의 랭크-$k$ 근사를 얻는다.

<!--en:f71b0cda-->
::: {.slide title="관통 예제 행렬과 실증 벤치마크"}

<!--en:05adf916-->
[학습 맥락]{.kicker}

<!--en:3662cffc-->
- **구체적인 $2 \times 2$ 시험 행렬:** 관통 예제 행렬 $\mathbf{A}$(복소 고윳값 $\lambda = 2 \pm i$, $\det = 5$), 결함 전단 행렬 $\mathbf{T}$($g = 1 < a = 2$, 선형 드리프트), 랭크-1 특이 행렬 $\mathbf{B}$.

<!--en:14c9a2bf-->
- **실제 고차원 데이터:** $\mathbb{R}^{784}$ 의 Fashion-MNIST(최근접 평균 초평면 정확도 $92\%$, 비등방적 코사인 분포)와 $400 \times 500$ 고양이 사진(랭크-20 SVD로 $9\%$ 저장 용량, $8\%$ 오차).

<!--en:15d021a2-->
::: {.slide title="이 장을 읽는 방법"}

<!--en:123f19cf-->
[학습 가이드]{.kicker}

<!--en:8bad973b-->
- **1회독 필수 주제:** 정사영과 $1/\sqrt{d}$ 어텐션 스케일링(§{sec_mdl-geometry-linear-algebraic-ops}), 열공간·영공간과 랭크–영공간 차원 정리(§{sec_mdl-linear-maps}), 스펙트럼 정리와 양의 정부호성(§{sec_mdl-eigendecompositions}), 거듭제곱 반복과 과도 성장(§{sec_mdl-spectra-in-practice}), 그리고 전체 SVD / LoRA / 조건수 워크플로(§{sec_mdl-svd-low-rank})에 집중한다.

<!--en:17f74952-->
- **1회독 시 가볍게 넘겨도 되는 부분:** 공리적 $n$ 차원 치환 행렬식(§{sec_mdl-linear-maps}), 게르시고린 원판, 페이지랭크, $\varepsilon$-유사 스펙트럼(§{sec_mdl-spectra-in-practice})은 전체 흐름을 해치지 않고 건너뛸 수 있다.

<!--en:fc711756-->
- **실수 공간 대 복소수 공간:** 장 전체에서 실수 벡터 공간 $\mathbb{R}^d$ 를 기본으로 삼고, 회전 변환이나 행렬 $\mathbf{A}$ 처럼 실수 행렬이 복소수 고윳값을 강제할 때만 복소수 $\mathbb{C}$ 를 도입한다.

<!--en:67b05a19-->
- **수치 계산 관점:** 모든 절은 정확한 정리를 부동 소수점 현실과 짝지어 다룬다. 코사인 값을 $[-1, 1]$ 로 클리핑하고, 정규 방정식 대신 QR/SVD를 쓰며, `inv` 대신 `solve`를 호출하고, 아주 작은 특잇값을 임계 처리하는 이유를 확인한다.

<!--en:43c83f81-->
**다음 절 (§{sec_mdl-geometry-linear-algebraic-ops} 벡터, 각도, 사영):** 점곱이 평면의 길이, 각도, 직교 그림자, 분리 초평면을 어떻게 784차원 공간으로 확장하는지 살펴본다.
