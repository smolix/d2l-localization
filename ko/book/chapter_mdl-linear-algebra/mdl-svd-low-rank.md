<!--en:7def598f-->
# 특잇값 분해와 저랭크 근사

<!--en:215fd002-->
:numref:`sec_mdl-eigendecompositions` 에서는 고윳값 분해가 정사각 행렬을 단순히 늘리거나 줄이기만 하는 방향들로 기술하여 행렬의 거듭제곱을 숫자들의 거듭제곱으로 바꾸어 놓는 모습을 보았습니다. 그러나 딥러닝에 등장하는 대다수 행렬은 그렇지 않습니다. 가중치 행렬은 한 폭의 입력을 다른 폭의 출력으로 사상하고, 데이터 행렬은 예제당 한 행과 특성당 한 열을 가집니다. 둘 다 자기 출력에 반복 적용되지 않으며 정사각 행렬일 필요도 없습니다. 심지어 행렬이 정사각 행렬*이더라도* 고윳값만으로는 한계가 드러납니다. 전단 행렬 $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 은 평면에 두 방향이 필요함에도 고유벡터 방향이 하나뿐인 *결함 행렬*이고, :numref:`sec_mdl-spectra-in-practice` 에서는 두 고윳값이 모두 1보다 작은데도 여섯제곱이 벡터를 열 배나 늘리는 행렬을 만났습니다. 이제 *모든* 행렬에 대해 존재하고, 신축률을 직접 측정하며, 큰 행렬을 잘 근사하는 데 얼마나 적은 숫자가 필요한지 알려 주는 분해가 필요합니다.

<!--en:20b036c5-->
구체적인 사진 한 장을 떠올리면 마지막 요구 조건이 직관적으로 와닿습니다. $400\times500$ 픽셀 크기의 흑백 고양이 사진은 숫자 200,000개로 이루어진 행렬일 뿐입니다. 모든 행렬과 마찬가지로 이 사진도 열 하나와 행 하나의 외적으로 만들어지는 랭크-1 조각들의 합으로 쓸 수 있습니다. 놀랍게도 잘 고른 스무 개의 조각(숫자 18,020개, 즉 원본 데이터의 9%)만으로도 상대 오차 불과 8% 수준에서 사진이 복원됩니다(:numref:`fig_mdl-la-eckart-young`). 어떤 스무 조각이 이를 달성하며, 다른 스무 조각으로 그보다 더 잘할 수 있을까요? 똑같은 질문이 딥러닝 전반에 등장하여 대규모 모델의 미세 조정 어댑터에 매개변수가 몇 개 필요한지, 그리고 데이터셋에서 실제로 유지할 가치가 있는 방향이 무엇인지 알려 줍니다.

<!--en:ed208837-->
핵심 아이디어는 단일 기저 하나가 입력과 출력 양쪽을 모두 감당하도록 요구하는 것을 멈추는 데 있습니다. 입력 공간을 위한 정규직교 기저 하나와 출력 공간을 위한 별도의 정규직교 기저를 허용하면, *모든* 행렬이 음이 아닌 독립 신축률 목록 $\sigma_1\ge\sigma_2\ge\cdots\ge0$ 으로 환원됩니다. 이 단 하나의 목록으로부터 행렬의 랭크, 최적 저랭크 근사, 주성분 분석, 최소제곱 해, 그리고 선형 연립방정식이 측정 오차에 얼마나 민감한지를 한꺼번에 읽어 낼 수 있습니다. 앞서 :numref:`sec_linear-algebra` 에서는 행렬의 크기를 재는 두 가지 방법인 프로베니우스 노름 $\|\mathbf{A}\|_F$(원소 제곱합의 제곱근)와 스펙트럼 노름 $\|\mathbf{A}\|_2$($\mathbf{A}$ 가 단위 벡터를 늘릴 수 있는 최대 배율)를 소개했는데, 이 절에서는 두 노름 모두 특잇값 $\sigma_i$ 들의 간단한 함수로 표현됩니다.

<!--en:e200037c-->
두 가지 핵심 결과가 이어지는 내용의 기둥 역할을 합니다. 임의의 행렬에 대한 특잇값 분해의 존재성과, 분해를 절단하면 모든 랭크에서 최적 근사를 얻음을 보장하는 에카르트–영(Eckart–Young) 정리입니다. 여기서부터 유사역행렬과 조건수는 단 몇 줄 만에 도출됩니다. 마지막 소절은 이 도구들을 현대 딥러닝과 연결하며 1회독 시 건너뛰어도 좋습니다. 아래의 모든 수치 실험은 NumPy를 사용하며, 별도 언급이 없는 한 $\mathbf{T}$ 는 전단 행렬을, $\mathbf{A}$ 는 일반 행렬을 나타냅니다.

<!--en:606d4afb-->
## 특잇값 분해

<!--en:77b308ce-->
### 분해 공식과 기하학적 의미

<!--en:cbeef8ae-->
:numref:`sec_linear-algebra` 에서는 대칭 행렬 $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 이 단위 원을 반축이 고유벡터 $(1,1)$ 및 $(-1,1)$ 방향이고 반축 길이가 3과 1인 타원으로 사상함을 보았습니다. 곧 증명하겠지만 놀랍게도 *비대칭* 행렬 역시 단위 원을 타원으로 사상합니다(특이 행렬이면 선분으로 납작하게 평탄화합니다). 차이점은 이 타원의 축에 안착하는 직교 입력 방향들이 더 이상 그 출력 축 자체와 같지 않다는 것입니다. 그 대신 입력 공간의 정규직교 틀(frame) 하나와 출력 공간의 정규직교 틀 하나, 총 두 개의 틀이 존재하며 특잇값 분해가 두 틀에 모두 이름을 붙여 줍니다.

<!--en:58ba3010-->
**정리 (특잇값 분해).** *모든 실수 $m\times n$ 행렬 $\mathbf{A}$ 는 다음과 같이 쓸 수 있다.*

<!--en:065d86f6-->
*여기서 $\mathbf{U}\in\mathbb{R}^{m\times m}$ 와 $\mathbf{V}\in\mathbb{R}^{n\times n}$ 는 직교 행렬($\mathbf{U}^\top\mathbf{U}=\mathbf{I}$, $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$)이고, $\boldsymbol{\Sigma}\in\mathbb{R}^{m\times n}$ 는 주대각선 위의 음이 아닌 원소 $\sigma_1\ge\sigma_2\ge\cdots\ge\sigma_{\min(m,n)}\ge0$ 을 제외한 모든 원소가 0인 행렬이다.* $\mathbf{V}$ 의 열 $\mathbf{v}_i$ 들을 *오른쪽 특이 벡터*(right singular vectors), $\mathbf{U}$ 의 열 $\mathbf{u}_i$ 들을 *왼쪽 특이 벡터*(left singular vectors), 대각 원소 $\sigma_i$ 들을 *특잇값*(singular values)이라 부릅니다.

<!--en:5901abc9-->
기하학적으로 *모든* 행렬은 형상에 관계없이 직교 변환, 그에 이은 대각 신축, 그리고 두 번째 직교 변환의 합성일 뿐입니다. $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$ 로 쓰고 $i$ 번째 열을 읽으면 방향별 작용이 하나씩 명시적으로 드러납니다.

<!--en:c94a78ec-->
각 입력 방향 $\mathbf{v}_i$ 는 $\sigma_i$ 배 늘어나 대응하는 출력 방향 $\mathbf{u}_i$ 로 보내지며, $n>m$ 일 때 남는 입력 방향 $\mathbf{v}_{m+1},\ldots,\mathbf{v}_n$ 들은 0으로 붕괴됩니다. :eqref:`eq_mdl-svd` 의 우변을 오른쪽에서 왼쪽으로 읽으면 벡터 $\mathbf{x}$ 에 $\mathbf{A}$ 를 적용하는 과정이 세 단계로 펼쳐집니다.

<!--en:63fa7c68-->
1. $\mathbf{V}^\top$ 가 입력을 회전시켜 각 오른쪽 특이 벡터 $\mathbf{v}_i$ 를 좌표축 $\mathbf{e}_i$ 에 정렬시킵니다.

<!--en:5db33b8b-->
2. $\boldsymbol{\Sigma}$ 가 $i$ 번째 축을 $\sigma_i$ 배 늘리고, $m\ne n$ 일 때는 출력 차원에 맞추기 위해 0 좌표를 덧붙이거나 남는 좌표를 버립니다.

<!--en:82aeabb5-->
3. $\mathbf{U}$ 가 늘어난 축들을 회전시켜 $i$ 번째 축이 $\mathbf{u}_i$ 를 가리키게 합니다.

<!--en:5d3fac5f-->
여기서 '회전'은 반사를 포함할 수도 있는 직교 변환을 가리키는 편리한 약칭입니다.

<!--en:ab918194-->
:numref:`fig_mdl-la-svd-action` 에서 전단 행렬 $\mathbf{T}$ 에 대한 이 세 단계를 보여 줍니다. 특잇값은 $\sigma_1=1.618$ 과 $\sigma_2=0.618$ 이며, 첫 번째 오른쪽 특이 벡터 $\mathbf{v}_1$ 은 $x$ 축 위 $58.3^\circ$ 를 가리키는 반면 그 상 방향 $\mathbf{u}_1$ 은 $31.7^\circ$ 를 가리킵니다. 입력 틀과 출력 틀이 다르므로 $\mathbf{U}\ne\mathbf{V}$ 입니다. 이 정확한 수치들은 :numref:`subsec_mdl-svd-via-ata` 에서 유도합니다.

<!--en:a0bb0486-->
![단위 원에 작용하는 전단 행렬 $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ (왼쪽에서 오른쪽으로 읽음): $\mathbf{V}^\top$ 가 $-58.3^\circ$ 회전시키고, $\boldsymbol{\Sigma}$ 가 $x$ 방향으로 $\varphi=1.618$ 배, $y$ 방향으로 $1/\varphi=0.618$ 배 스케일링한 뒤, $\mathbf{U}$ 가 $31.7^\circ$ 회전시킨다. 입력 틀 $\{\mathbf{v}_i\}$ 와 출력 틀 $\{\mathbf{u}_i\}$ 는 서로 다르다.](../img/mdl-la-svd-action.svg)

<!--en:23e082e8-->
$n$ 차원에서도 똑같은 세 단계가 단위 구면을 반축이 벡터 $\sigma_i\mathbf{u}_i$ 인 타원체(ellipsoid)로 변형시킵니다. 양의 특잇값을 갖는 입력 방향이 $r<n$ 개뿐이면 나머지 $n-r$ 개 방향은 0으로 붕괴하고, 상은 $\mathbf{u}_1,\ldots,\mathbf{u}_r$ 의 생성 공간 안에 놓인 납작한 $r$ 차원 타원체가 됩니다.

<!--en:7671f562-->
**컴팩트 형태와 얇은 형태.** 양의 특잇값 개수를 $r$ 이라 합시다(:numref:`subsec_mdl-svd-subspaces` 에서 $r$ 이 곧 $\mathbf{A}$ 의 랭크임을 확인합니다). 처음 $r$ 개를 넘어서는 $\boldsymbol{\Sigma}$ 의 모든 행과 열은 0이므로 그와 짝지어진 특이 벡터들은 곱에 전혀 기여하지 않습니다. 이 0 부분들을 덜어 내면 *컴팩트 SVD*(compact SVD) $\mathbf{A}=\mathbf{U}_r\boldsymbol{\Sigma}_r\mathbf{V}_r^\top$ 를 얻으며, 여기서 $\mathbf{U}_r\in\mathbb{R}^{m\times r}$ 와 $\mathbf{V}_r\in\mathbb{R}^{n\times r}$ 는 처음 $r$ 개의 특이 벡터를 담고 $\boldsymbol{\Sigma}_r=\operatorname{diag}(\sigma_1,\ldots,\sigma_r)$ 입니다. 전체(full) 형태와 컴팩트 형태 사이에는 수치 라이브러리가 축소 옵션을 요청받았을 때 기본으로 반환하는 *얇은 SVD*(thin SVD)가 자리하며, $\mathbf{U}$ 와 $\mathbf{V}$ 에서 $\min(m,n)$ 개의 열을 유지하여 $r<\min(m,n)$ 일 때 0인 특잇값들도 함께 기록합니다. 랭크 2인 $3\times2$ 행렬에서 전체 인자들의 형상은 $3\times3$, $3\times2$, $2\times2$ 인 반면, 얇은 인자들의 형상은 $3\times2$, $2\times2$, $2\times2$ 입니다(최대 열 랭크이므로 여기서는 컴팩트 SVD와 일치합니다). 행렬이 정사각 행렬이 아닐 때마다 전체 형태와 얇은 형태가 달라지고, 랭크 부족일 때마다 얇은 형태와 컴팩트 형태가 달라집니다. :numref:`fig_mdl-la-svd-forms` 에서는 세 형태가 모두 다른 랭크 3짜리 $6\times4$ 행렬을 그려 비교합니다.

<!--en:3e459e71-->
![랭크가 $r$ 인 $m\times n$ 행렬($m=6$, $n=4$, $r=3$ 축척)의 SVD 인자 형상들: (a) 전체(full), (b) 얇은(thin), (c) 컴팩트(compact), (d) $r$ 개 랭크-1 항의 다이애드 합. $\boldsymbol{\Sigma}$ 대각선의 색칠된 칸은 양의 특잇값이고 점선 칸은 0인 특잇값이다. $\mathbf{U}$ 와 $\mathbf{V}^\top$ 의 점선 영역은 $\boldsymbol{\Sigma}$ 의 0들과만 곱해지므로 축소된 형태에서 제거해도 행렬 곱은 변하지 않는다.](../img/mdl-la-svd-forms.svg)

<!--en:d0680536-->
**다이애드 합(dyadic sum).** 컴팩트 SVD를 열 곱하기 행으로 풀어 전개하면 $\mathbf{A}$ 가 흔히 *다이애드*(dyad)라 불리는 랭크-1 행렬들의 가중합으로 표현됩니다.

<!--en:2ecf1d3f-->
각 항 $\mathbf{u}_i\mathbf{v}_i^\top$ 는 출력 방향과 입력 방향의 외적에 특잇값을 곱한 것이며, 이미 가장 무거운 항부터 가벼운 항 순서로 정렬되어 있습니다. 전단 행렬의 경우 $\mathbf{T}=\varphi\,\mathbf{u}_1\mathbf{v}_1^\top+\varphi^{-1}\,\mathbf{u}_2\mathbf{v}_2^\top$ 로서 가중치 $1.618$ 인 조각 하나와 가중치 $0.618$ 인 조각 하나로 쪼개집니다. 가장 무거운 조각들만 남기는 것이 :numref:`subsec_mdl-eckart-young` 에서 다룰 저랭크 근사의 핵심 아이디어입니다.

<!--en:6c4b9b93-->
### 존재성

<!--en:4670fa6f-->
$\sigma_i$, $\mathbf{v}_i$, $\mathbf{u}_i$ 는 어디에서 나오며, 왜 출력 방향들까지 자동으로 정규직교가 될까요? :numref:`subsec_mdl-spectral-theorem` 의 스펙트럼 정리는 모든 대칭 행렬이 실수 고윳값과 정규직교 고유벡터 기저를 가짐을 보장합니다. 이를 $\mathbf{A}$ 의 열들 사이의 점곱으로 이루어진 $n\times n$ 행렬인 *그람 행렬* $\mathbf{A}^\top\mathbf{A}$ 에 적용할 수 있습니다. 이 행렬은 대칭이며, 모든 벡터 $\mathbf{x}$ 에 대해 $\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}=\|\mathbf{A}\mathbf{x}\|^2\ge0$ 이므로 양의 준정부호(:numref:`subsec_mdl-psd`)입니다.

<!--en:7a0e69fe-->
**:eqref:`eq_mdl-svd` 의 증명 (존재성).** 스펙트럼 정리에 의해 $\mathbf{A}^\top\mathbf{A}$ 는 고윳값 $\lambda_1\ge\cdots\ge\lambda_n$ 을 갖는 정규직교 고유벡터 기저 $\mathbf{v}_1,\ldots,\mathbf{v}_n$ 을 가집니다. $\lambda_i=\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_i=\|\mathbf{A}\mathbf{v}_i\|^2$ 이므로 모든 고윳값은 음이 아닙니다. 다음과 같이 정의합시다.

<!--en:41a4e115-->
즉 특잇값은 그람 행렬 고윳값들의 제곱근이고 $r$ 은 양수인 것들의 개수입니다. 각 $i\le r$ 에 대해 $\mathbf{u}_i = \mathbf{A}\mathbf{v}_i/\sigma_i$ 로 놓읍시다. 핵심 확인 사항은 이 선형 변환을 통과해 만들어진 벡터들이 자동으로 정규직교가 된다는 점인데, $\mathbf{v}_j$ 가 $\mathbf{A}^\top\mathbf{A}$ 의 고유벡터이고 $\mathbf{v}_i$ 들이 정규직교한다는 사실에서 곧바로 따릅니다.

<!--en:0ec35a98-->
따라서 입력 틀의 정규직교성이 $\mathbf{A}^\top\mathbf{A}$ 를 거쳐 출력 틀로 고스란히 전달됩니다. 다음으로 차원을 확인합시다. $r$ 개의 정규직교 벡터 $\mathbf{u}_1,\ldots,\mathbf{u}_r$ 가 $\mathbb{R}^m$ 에 놓이므로 $r\le m$ 이고, 전체 고윳값이 $n$ 개이므로 $r\le n$ 입니다. 따라서 $r\le\min(m,n)$ 이며 모든 $i>r$ 에서 $\lambda_i=0$ 입니다. $\mathbf{u}_1,\ldots,\mathbf{u}_r$ 를 확장해 $\mathbb{R}^m$ 의 정규직교 기저 $\mathbf{u}_1,\ldots,\mathbf{u}_m$ 을 완성합시다(예컨대 임의의 확장 기저에 그람–슈미트를 적용). $r<i\le n$ 에서는 $\|\mathbf{A}\mathbf{v}_i\|^2=\lambda_i=0$ 이므로 $\mathbf{A}\mathbf{v}_i=\mathbf{0}$ 입니다. $\mathbf{A}\mathbf{V}$ 와 $\mathbf{U}\boldsymbol{\Sigma}$ 를 열 단위로 비교하면, $\mathbf{U}\boldsymbol{\Sigma}$ 의 $i$ 번째 열은 $i\le\min(m,n)$ 일 때 $\sigma_i\mathbf{u}_i$($i>r$ 이면 0)이고 $i>m$ 일 때($\boldsymbol{\Sigma}$ 에 대각 원소가 없음) $\mathbf{0}$ 이어서 모든 경우 $\mathbf{A}\mathbf{V}$ 의 $i$ 번째 열은 $\mathbf{U}\boldsymbol{\Sigma}$ 의 $i$ 번째 열과 일치합니다. 그러므로 $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$ 이며, 오른쪽에 $\mathbf{V}^\top=\mathbf{V}^{-1}$ 을 곱하면 $\mathbf{A}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 를 얻습니다. $\blacksquare$

<!--en:9d92fdeb-->
이 증명은 곧 구체적인 계산 레시피이기도 합니다. 대칭 행렬 $\mathbf{A}^\top\mathbf{A}$ 를 대각화하고, 제곱근을 취해 특잇값을 구한 뒤, 고유벡터들을 $\mathbf{A}$ 로 사상해 왼쪽 특이 벡터들을 얻으면 됩니다.

<!--en:44f04639-->
모든 단계가 어떻게 돌아가는지 보기 위해 전단 행렬을 손으로 직접 풀어 봅시다. $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 의 그람 행렬은 $\mathbf{T}^\top\mathbf{T}=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)$ 입니다. 대각합이 3이고 행렬식이 1이므로 특성다항식은 $\lambda^2-3\lambda+1$ 이며 고윳값 $(3\pm\sqrt5)/2$ 를 줍니다. $\varphi^2=\varphi+1$ 을 만족하는 황금비 $\varphi=(1+\sqrt5)/2$ 를 도입하면 이 고윳값들은 $\varphi^2$ 과 $\varphi^{-2}$ 로 깔끔하게 정리됩니다. 따라서 특잇값은 $\sigma_1=\varphi\approx1.618$ 과 $\sigma_2=1/\varphi\approx0.618$ 이며, 두 값의 곱은 $1=|\det\mathbf{T}|$ 입니다.

<!--en:d8f7618b-->
이제 특이 벡터들을 찾읍시다. 첫 번째 오른쪽 특이 벡터 $(x,y)$ 에 대해 $(\mathbf{T}^\top\mathbf{T}-\varphi^2\mathbf{I})(x,y)=\mathbf{0}$ 의 첫째 행을 읽으면 $(1-\varphi^2)x+y=0$ 이고, $\varphi^2-1=\varphi$ 를 쓰면 $y=\varphi x$ 여서 $\mathbf{v}_1\propto(1,\varphi)$ 입니다. 여기에 $\mathbf{T}$ 를 적용하면 $\mathbf{T}(1,\varphi)=(1+\varphi,\varphi)=\varphi\,(\varphi,1)$ 이므로 $\mathbf{u}_1\propto(\varphi,1)$ 입니다. 두 벡터 모두 길이가 $\sqrt{1+\varphi^2}=\sqrt{\varphi+2}$ 이므로 각도 $\arctan\varphi=58.3^\circ$ 인 $\mathbf{v}_1\approx(0.526,0.851)$ 과 각도 $31.7^\circ$ 인 $\mathbf{u}_1\approx(0.851,0.526)$ 을 얻습니다. 두 번째 쌍은 직교성에 의해 $\mathbf{v}_2=(-\varphi,1)/\sqrt{\varphi+2}$, $\mathbf{u}_2=(-1,\varphi)/\sqrt{\varphi+2}$ 로 정해지며, $(1-\varphi)\varphi=-1$ 이므로 실제로 $\mathbf{T}\mathbf{v}_2=(1-\varphi,1)/\sqrt{\varphi+2}=\varphi^{-1}\mathbf{u}_2$ 가 성립합니다. $\mathbf{V}$ 와 $\mathbf{U}$ 모두 회전 행렬 $\mathbf{R}_\theta=\left(\begin{smallmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{smallmatrix}\right)$ 이므로 전단 행렬은 다음과 같이 분해됩니다.

<!--en:47393a35-->
기하학적으로 전단 변환은 평면을 $-58.3^\circ$ 회전시키고, $x$ 축을 따라 $1.618$ 배, $y$ 축을 따라 $0.618$ 배 스케일링한 뒤, $31.7^\circ$ 만큼만 되돌려 회전시킵니다. 교환 행렬 $\mathbf{J}=\left(\begin{smallmatrix}0&1\\1&0\end{smallmatrix}\right)$ 에 대한 대칭성 $\mathbf{T}^\top=\mathbf{J}\mathbf{T}\mathbf{J}$ 를 반영하여 $\mathbf{u}_1$ 이 $\mathbf{v}_1$ 의 두 좌표를 맞바꾼 벡터이기 때문에 두 각도의 합은 $90^\circ$ 가 됩니다.

<!--en:36678fdf-->
NumPy의 `np.linalg.svd`도 앞선 손 계산과 일치할까요? 특이 벡터는 부호 범위 내에서만 결정되므로(:numref:`subsec_mdl-svd-uniqueness`), 아래 코드 셀은 전단 행렬을 `A`에 저장한 뒤 $\mathbf{u}_1$ 이 제1사분면에 놓이고 $\mathbf{U}$ 가 순수 회전이 되도록 먼저 부호를 고정합니다.

<!--en:1e2c6b65-->
정확히 일치합니다. 라이브러리는 :eqref:`eq_mdl-shear-svd` 의 두 회전 행렬과 함께 $\varphi$ 와 $1/\varphi$ 를 반환합니다.

<!--en:88c7593a-->
직사각 행렬에서도 똑같은 구성법이 변경 없이 작동합니다. 행이 $(3,1)$, $(1,3)$, $(0,2)$ 인 $3\times2$ 행렬을 생각해 봅시다. 그람 행렬은 $\left(\begin{smallmatrix}10&6\\6&14\end{smallmatrix}\right)$ 이고 고윳값은 $12\pm\sqrt{40}$ 입니다. 다음 셀은 증명의 세 단계($\mathbf{A}^\top\mathbf{A}$ 의 고유벡터, 제곱근, $\mathbf{u}_i=\mathbf{A}\mathbf{v}_i/\sigma_i$)를 그대로 수행하여 `np.linalg.svd`와 비교합니다.

<!--en:7c62d6a9-->
두 경로 모두 $\sigma_1=\sqrt{12+\sqrt{40}}\approx4.281$ 과 $\sigma_2=\sqrt{12-\sqrt{40}}\approx2.382$ 를 산출합니다. 증명이 약속한 대로 사상된 벡터 $\mathbf{u}_i$ 들은 정규직교를 이루며, $\mathbf{U}$ 와 $\mathbf{V}$ 모두 부호 차이를 제외하면 라이브러리 출력과 일치합니다.

<!--en:a244dc02-->
### 유일성과 최대 신축률

<!--en:a52a07e5-->
행렬의 SVD는 유일할까요? *특잇값*들은 $\mathbf{A}$ 가 완전히 결정하는 $\mathbf{A}^\top\mathbf{A}$ 고윳값들의 제곱근이므로 언제나 유일합니다. 반면 *특이 벡터*들에는 세 가지 자유도가 있습니다.

<!--en:ceb306e0-->
* 중복되지 않은 단순 특잇값 $\sigma_i>0$ 의 경우 유일한 선택지는 동시 부호 반전 $(\mathbf{u}_i,\mathbf{v}_i)\to(-\mathbf{u}_i,-\mathbf{v}_i)$ 입니다. 한쪽만 뒤집으면 $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$ 가 깨지므로 두 벡터의 부호가 함께 바뀌어야 합니다.

<!--en:9390dce3-->
* 인덱스 집합 $\mathcal{I}$ 를 갖는 중복 특잇값 $\sigma>0$ 의 경우, $\mathbf{U}_{\mathcal I}=\mathbf{A}\mathbf{V}_{\mathcal I}/\sigma$ 를 유지하기 위해 $\mathbf{U}_{\mathcal I}$ 도 *동일한* $\mathbf{Q}$ 로 함께 회전시키기만 하면 열 부분행렬 $\mathbf{V}_{\mathcal I}$ 를 같은 크기의 임의의 직교 행렬 $\mathbf{Q}$ 로 회전시켜 $\mathbf{V}_{\mathcal I}\mathbf{Q}$ 로 바꿀 수 있습니다.

<!--en:e4ef4b12-->
* $\sigma=0$ 의 경우 영공간 벡터 $\mathbf{v}_{r+1},\ldots,\mathbf{v}_n$ 과 왼쪽 영공간 벡터 $\mathbf{u}_{r+1},\ldots,\mathbf{u}_m$ 은 다이애드 합(:eqref:`eq_mdl-svd-dyadic`)에 등장하지 않으므로 서로 완전히 독립적으로 회전시킬 수 있습니다.

<!--en:c52651fe-->
이러한 자유도는 왜 서로 다른 두 수치 라이브러리, 심지어 서로 다른 두 컴퓨터의 같은 라이브러리가 특이 벡터의 부호를 반대로 반환할 수 있는지, 그리고 왜 본문의 코드 셀들이 벡터를 출력하기 전에 부호 규약을 고정하는지 설명해 줍니다.

<!--en:96cb4a17-->
$\mathbf{A}$ 를 분해하는 역할을 넘어, 최대 특잇값은 직접적인 기하학적 의미를 지닙니다. 바로 $\mathbf{A}$ 가 임의의 단위 벡터를 늘릴 수 있는 최대 배율입니다.

<!--en:544416cb-->
이는 단위 벡터 $\mathbf{x}$ 위에서 대칭 행렬 $\mathbf{S}$ 의 이차 형식 $\mathbf{x}^\top\mathbf{S}\mathbf{x}$ 가 최상위 고유벡터에서 최대화되고 최댓값이 최상위 고윳값과 같다는 :numref:`subsec_mdl-rayleigh` 의 레일리 명제에서 즉시 따릅니다. $\mathbf{S}=\mathbf{A}^\top\mathbf{A}$ 로 놓으면 $\|\mathbf{A}\mathbf{x}\|^2=\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$ 는 $\mathbf{x}=\mathbf{v}_1$ 에서 최댓값 $\lambda_1=\sigma_1^2$ 을 달성합니다. 따라서 $\sigma_1$ 은 :numref:`sec_linear-algebra` 에서 다룬 스펙트럼 노름 $\|\mathbf{A}\|_2$ 그 자체입니다. 전단 행렬에서는 어떤 단위 벡터도 $\varphi=1.618$ 배보다 더 늘어나지 않으며 $\mathbf{v}_1$ 이 그 최대 신축을 달성합니다. 나머지 특잇값들은 앞선 오른쪽 특이 벡터들과 직교하도록 제한한 동일한 최대화 문제를 풀며, 이 절차를 *수축 제거*(deflation)라 부릅니다: $\sigma_k=\max\{\|\mathbf{A}\mathbf{x}\| : \|\mathbf{x}\|=1,\ \mathbf{x}\perp\mathbf{v}_1,\ldots,\mathbf{v}_{k-1}\}$. 실제로 :exref:`ex_mdl-svd-low-rank-norms-singular-values` 의 (a)번에서는 이 논리를 뒤집어 스펙트럼 정리 없이 오직 최대 신축만으로 전체 SVD를 구성합니다.

<!--en:f6f86406-->
### 특잇값과 고윳값의 관계

<!--en:4d90fcfb-->
특잇값은 고윳값과 어떤 관계를 맺을까요? 두 그람 행렬에 :eqref:`eq_mdl-svd` 의 분해식을 대입하고 $\mathbf{U}^\top\mathbf{U}=\mathbf{I}$ 와 $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$ 를 사용하면 다음을 얻습니다.

<!--en:d41030c0-->
두 식 모두 대칭 고윳값 분해입니다. 오른쪽 특이 벡터들은 $\mathbf{A}^\top\mathbf{A}$ 의 고유벡터이고, 왼쪽 특이 벡터들은 $\mathbf{A}\mathbf{A}^\top$ 의 고유벡터이며, 제곱 $\sigma_i^2$ 들은 두 그람 행렬이 공유하는 0 아닌 고윳값들입니다. $\mathbf{A}$ 가 대칭 양의 준정부호 행렬일 때는 $\mathbf{U}=\mathbf{V}$ 로서 SVD와 고윳값 분해가 일치합니다.

<!--en:e2f37a27-->
하지만 그 밖의 모든 행렬에서는 두 분해가 다르며, 특잇값이 고윳값 절댓값과 같다고 단정하는 것은 흔한 오해입니다. 고윳값이 둘 다 절댓값 $\sqrt5\approx2.236$ 인 $2\pm i$ 였던(:numref:`sec_mdl-eigendecompositions`) 이 장의 관통 예제 행렬 $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 을 보십시오. 그람 행렬 $\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$ 은 대각합이 15이고 행렬식이 25여서 $\sigma_{1,2}^2=(15\pm5\sqrt5)/2$ 를 주며, 따라서 $\sigma_{1,2}=(5\pm\sqrt5)/2\approx3.618,\,1.382$ 로서 $2.236$ 과는 한참 다릅니다. 그럼에도 모든 정사각 행렬에서 두 목록을 이어 주는 깔끔한 항등식 하나가 성립합니다.

<!--en:ed9397d1-->
첫째 등호는 직교 행렬의 행렬식이 $\pm1$ 이기 때문에 성립하고, 둘째 등호는 행렬식이 모든 고윳값의 곱이기 때문에 성립합니다. 공통 절댓값 $|\lambda|$ 를 갖는 켤레쌍 고윳값의 $2\times2$ 행렬에서는 이로부터 $|\lambda|=\sqrt{\sigma_1\sigma_2}$ 가 강제되며, 실제로 여기서도 $\sqrt{3.618\cdot1.382}=\sqrt5$ 입니다. 이 항등식은 :numref:`sec_mdl-linear-maps` 에서 다룬 행렬식의 부피 해석도 그대로 복원해 줍니다. 회전은 넓이를 보존하므로 대각 신축 $\boldsymbol{\Sigma}$ 가 넓이 변화 전체를 책임지며, 관통 예제 행렬은 단위 정사각형을 넓이 $3.618\cdot1.382=5$ 인 평행사변형으로 사상합니다.

<!--en:94ab5a4e-->
**실전에서의 SVD 계산.** 앞선 존재성 증명은 $\mathbf{A}^\top\mathbf{A}$ 로부터 SVD를 구성했지만, 수치 라이브러리는 결코 그 곱을 직접 만들지 않습니다. $\mathbf{A}^\top\mathbf{A}$ 를 만들면 조건수가 제곱되어(:numref:`subsec_mdl-condition-number`) 부동 소수점 산술에서 작은 특잇값들이 지워져 버릴 수 있기 때문입니다. 그 대신 라이브러리는 $\mathbf{A}$ 에 직접 직교 변환들을 적용해 이중대각(bidiagonal) 형태로 축소한 뒤(골룹–카한 이중대각화, Golub–Kahan bidiagonalization) 그 이중대각 행렬을 대각화합니다 :cite:`Golub.Van-Loan.1996`.

<!--en:a148c0ea-->
### 네 가지 기본 부분 공간

<!--en:739aeb42-->
$\mathbf{A}$ 는 어떤 입력을 0으로 붕괴시키고 어떤 출력에 도달할 수 있을까요? :numref:`sec_mdl-linear-maps` 에서는 이 집합들을 영공간과 열공간이라 부르고 선형 독립인 열의 개수를 랭크로 정의했습니다. $\mathbf{U}$ 와 $\mathbf{V}$ 는 가역이므로 이들을 곱해도 모든 차원이 그대로 유지되어 $\operatorname{rank}\mathbf{A}=\operatorname{rank}\boldsymbol{\Sigma}$ 가 되며, 이는 곧 0이 아닌 대각 원소의 개수에 불과합니다.

<!--en:37dfcf75-->
다시 말해 랭크는 붕괴하지 않고 살아남는 방향의 개수를 셉니다. (아래에서 다룰) 반올림 허용 오차와 짝지으면 특잇값 개수를 세는 것이 수치적으로 가장 신뢰할 수 있는 랭크 판정법입니다. 가우스 소거법보다 비용은 더 들지만 훨씬 안정적입니다. 부동 소수점 반올림 오차 같은 섭동 $\mathbf{E}$ 가 가해져도 어떠한 특잇값도 $\|\mathbf{E}\|_2$ 보다 크게 이동하지 않기 때문입니다(:numref:`subsec_mdl-eckart-young` 의 바일 부등식). 따라서 큰 특잇값들과 아주 작은 특잇값들 사이에 뚜렷한 간격이 있다면 그 결과를 신뢰할 수 있습니다.

<!--en:8c328207-->
더 나아가 인덱스 $r$ 을 기준으로 특이 벡터들을 나누면 다이애드 합(:eqref:`eq_mdl-svd-dyadic`)으로부터 곧바로 $\mathbf{A}$ 의 네 가지 기본 부분 공간 모두에 대한 명시적 정규직교 기저가 얻어집니다.

<!--en:b076611e-->
* $\mathbf{A}$ 의 **열공간**(치역)은 $\operatorname{span}\{\mathbf{u}_1,\ldots,\mathbf{u}_r\}$ 입니다. 모든 출력 $\mathbf{A}\mathbf{x}=\sum_{i\le r}\sigma_i(\mathbf{v}_i^\top\mathbf{x})\mathbf{u}_i$ 가 이 벡터들의 선형 결합이며 각 벡터는 $\mathbf{u}_i=\mathbf{A}(\mathbf{v}_i/\sigma_i)$ 를 통해 실제로 도달되기 때문입니다.

<!--en:0e5550ad-->
* $\mathbf{A}$ 의 **영공간**은 $\operatorname{span}\{\mathbf{v}_{r+1},\ldots,\mathbf{v}_n\}$ 입니다. 같은 공식에서 ($\mathbf{u}_i$ 들이 독립이고 $\sigma_i$ 들이 양수이므로) $\mathbf{A}\mathbf{x}=\mathbf{0}$ 이 성립할 필요충분조건은 모든 $i\le r$ 에 대해 $\mathbf{v}_i^\top\mathbf{x}=0$ 인 것, 즉 $\mathbf{x}$ 가 $\mathbf{v}_1,\ldots,\mathbf{v}_r$ 와 직교하는 것이기 때문입니다.

<!--en:fa36ab35-->
* $\mathbf{u}_i$ 와 $\mathbf{v}_i$ 의 역할만 맞바꾸는 $\mathbf{A}^\top=\mathbf{V}\boldsymbol{\Sigma}^\top\mathbf{U}^\top$ 에 동일한 두 논증을 적용하면, **행공간**($\mathbf{A}^\top$ 의 열공간)은 $\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_r\}$ 이고 **왼쪽 영공간**($\mathbf{A}^\top$ 의 영공간)은 $\operatorname{span}\{\mathbf{u}_{r+1},\ldots,\mathbf{u}_m\}$ 입니다.

<!--en:d299833e-->
이는 임의의 선형 변환에 대해 놀라울 만큼 명쾌한 그림을 제공합니다. 입력 공간은 서로 직교하는 두 조각인 $r$ 차원 행공간과 $(n-r)$ 차원 영공간으로 쪼개지고, 출력 공간 역시 $r$ 차원 열공간과 $(m-r)$ 차원 왼쪽 영공간으로 쪼개집니다. 행공간 위에서 $\mathbf{A}$ 는 각 $\mathbf{v}_i$ 를 $\sigma_i\mathbf{u}_i$ 로 보내 열공간 위로의 일대일 전단사 대응을 이루며, 영공간 안의 모든 벡터는 0으로 보냅니다.

<!--en:cfd22fc9-->
가장 단순한 비자명 사례로 이를 확인하기 위해 :numref:`sec_mdl-linear-maps` 의 특이 행렬 $\mathbf{B}=\left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$ 를 살펴봅시다. 그람 행렬 $\left(\begin{smallmatrix}20&10\\10&5\end{smallmatrix}\right)$ 의 고윳값이 25와 0이므로 $\sigma_1=5$, $\sigma_2=0$, $r=1$ 이며, 네 부분 공간은 다음 네 벡터가 각각 생성하는 직선들입니다.

<!--en:32931c56-->
여기서 열공간은 $\mathbf{u}_1$ 을 따르는 직선 $y=2x$ 이고, 왼쪽 영공간은 $\mathbf{u}_2$ 를 따르는 그 수직선입니다. 입력 평면에서 영공간은 행공간을 생성하는 행 $(2,1)$ 에 수직인 $(1,-2)$ 방향 직선입니다. :numref:`fig_mdl-la-svd-subspaces` 에서 일반적인 기하학을 보여 주며, :numref:`subsec_mdl-pseudoinverse` 에서 보겠지만 유사역행렬은 행공간에서 열공간으로 가는 이 전단사 대응을 거꾸로 되돌려 실행할 뿐입니다.

<!--en:5f330662-->
![네 가지 기본 부분 공간. $\mathbf{A}$ 는 $\mathbf{v}_i\mapsto\sigma_i\mathbf{u}_i$ 에 의해 행공간 $\operatorname{span}\{\mathbf{v}_1,\dots,\mathbf{v}_r\}$ 을 열공간 $\operatorname{span}\{\mathbf{u}_1,\dots,\mathbf{u}_r\}$ 위로 일대일 사상하고 영공간을 0으로 보낸다. 유사역행렬 $\mathbf{A}^{+}$(점선)는 $\sigma_i\mathbf{u}_i\mapsto\mathbf{v}_i$ 로 변환을 역실행하며 왼쪽 영공간을 0으로 보낸다.](../img/mdl-la-svd-subspaces.svg)

<!--en:4cc5fccf-->
**수치적 랭크.** 부동 소수점 산술에서는 수학적으로 랭크 부족인 행렬이라도 특잇값이 문자 그대로 정확히 0이 되리라 기대할 수 없으며, 반올림 오차로 인해 대개 $\epsilon_{\text{mach}}\sigma_1$ 차수의 아주 작은 값들이 남습니다. 따라서 실전에서는 임곗값을 두어 랭크를 판정합니다. NumPy의 `np.linalg.matrix_rank`는 최대 특잇값과 행렬 차원 모두에 맞춰 자연스럽게 스케일링되는 허용 오차 $\sigma_1\max(m,n)\,\epsilon_{\text{mach}}$ 보다 큰 특잇값의 개수를 셉니다. 랭크가 2인 $4\times4$ 행렬에서 '0인' 특잇값들이 실제로 어떤 모습인지 살펴봅시다.

<!--en:f4dd954c-->
두 특잇값은 크기가 1 수준인 반면 나머지 두 개는 허용 오차보다 한참 작은 $10^{-15}$ 이하의 순수 반올림 잡음입니다. 우연히 반올림 과정에서 둘 중 하나가 정확히 0으로 떨어질 수는 있어도 둘 다 그렇게 되는 경우는 드뭅니다. 따라서 정확한 0의 개수만 세면 랭크를 잘못 보고하게 되지만, 임곗값을 적용하면 참 랭크인 2가 복원됩니다.

<!--en:0074b762-->
## 저랭크 근사

<!--en:a314113a-->
### 최적 저랭크 근사

<!--en:d86b51f8-->
이제 이 절 첫머리에서 꺼낸 고양이 사진으로 돌아갈 수 있습니다. 스무 개의 랭크-1 조각 중 어떤 것들을 남겨야 할까요? 다이애드 합(:eqref:`eq_mdl-svd-dyadic`)은 이미 $\mathbf{A}$ 의 조각들을 가장 무거운 항부터 가벼운 항 순서로 배열해 두었으므로, 자연스러운 후보는 처음 $k$ 개의 항을 유지하는 것입니다. 이것이 *절단된 SVD*(truncated SVD)입니다.

<!--en:aa89522a-->
행렬 $\mathbf{A}_k$ 의 랭크는 최대 $k$ 이며, 이를 저장하려면 특잇값 $k$ 개, 길이 $m$ 인 열 $k$ 개, 길이 $n$ 인 열 $k$ 개로 $mn$ 개 대신 총 $k(m+n+1)$ 개의 숫자만 있으면 됩니다. $k=20$ 인 $400\times500$ 사진에서는 200,000개 중 18,020개입니다. 곧바로 두 가지 질문이 떠오릅니다. 근사 오차는 얼마나 크며, 더 기발한 다른 랭크-$k$ 행렬이 이보다 더 잘할 수 있을까요?

<!--en:93f91be8-->
**특잇값으로 표현한 행렬 노름.** 근사 오차를 재려면 행렬 노름이 필요합니다. :numref:`sec_linear-algebra` 의 프로베니우스 노름 $\|\mathbf{A}\|_F^2=\sum_{ij}a_{ij}^2$ 은 $\mathbf{A}$ 의 열 제곱 길이들의 합, 즉 $\mathbf{A}^\top\mathbf{A}$ 대각 원소들의 합이므로 $\|\mathbf{A}\|_F^2=\operatorname{tr}(\mathbf{A}^\top\mathbf{A})$ 입니다. 여기에 SVD를 대입하고 대각합의 순환 성질(:numref:`sec_mdl-linear-maps`)을 써서 $\mathbf{V}$ 를 옮기면 다음을 얻습니다.

<!--en:66067072-->
따라서 프로베니우스 노름은 특잇값 제곱합의 제곱근이며, 양쪽 어느 편에 직교 행렬을 곱해도 값이 결코 변하지 않음을 즉시 알 수 있습니다. 전단 행렬에서는 $1+1+0+1=3=\varphi^2+\varphi^{-2}$ 입니다. 한편 스펙트럼 노름은 :eqref:`eq_mdl-sigma1-variational` 에 의해 단순히 최대 특잇값 $\|\mathbf{A}\|_2=\sigma_1$ 입니다.

<!--en:c18b13f4-->
두 노름이 모두 특잇값으로 표현되었으므로 이제 선형대수의 핵심 근사 정리를 서술할 수 있습니다.

<!--en:93d32511-->
**정리 (에카르트–영–미르스키).** *$i>r$ 일 때 $\sigma_i=0$ 이라 하자. 모든 $k\ge0$ 에 대해 랭크가 최대 $k$ 인 행렬이 달성할 수 있는 최소 스펙트럼 노름 오차는 다음과 같으며,*

<!--en:2208ecb1-->
*최소 제곱 프로베니우스 오차는 $\min_{\operatorname{rank}\mathbf{B}\le k}\|\mathbf{A}-\mathbf{B}\|_F^2=\sum_{i>k}\sigma_i^2$ 이다. 두 최솟값 모두 절단된 SVD $\mathbf{B}=\mathbf{A}_k$ 에서 달성된다.*

<!--en:d4bf4831-->
한마디로 어느 노름에서든 어떤 랭크-$k$ 행렬도 절단된 SVD를 이길 수 없습니다. 최적의 랭크-$k$ 근사는 버려진 첫 번째 특잇값만큼(스펙트럼 노름), 또는 버려진 모든 특잇값의 결합 에너지만큼(프로베니우스 노름)의 오차를 남깁니다. 에카르트와 영이 프로베니우스 노름의 경우를 증명했고 :cite:`Eckart.Young.1936`, 훗날 미르스키가 양쪽 직교 곱셈에 불변인 모든 노름으로 이를 확장했습니다 :cite:`Mirsky.1960`. 먼저 스펙트럼 노름 하한을 증명하면, 같은 논증에서 곧바로 떨어져 나오는 바일 부등식이라는 재료 하나만으로 프로베니우스 하한이 깔끔하게 따라옵니다.

<!--en:fcfbd92f-->
일반 증명을 적기 전에 $n=3$, $k=1$ 인 상황을 머릿속에 그려 봅시다. 랭크 1인 임의의 행렬 $\mathbf{B}$ 는 평면 하나 분량의 입력 전체를 0으로 붕괴시키는 반면, $\mathbf{A}$ 의 상위 두 오른쪽 특이 벡터는 또 다른 평면을 생성합니다. $\mathbb{R}^3$ 에서 원점을 지나는 두 평면은 적어도 직선 하나에서 반드시 만나야 합니다. 그 교선 위에서 $\mathbf{B}$ 는 0을 출력하는 반면 $\mathbf{A}$ 는 모든 벡터를 최소 $\sigma_2$ 배 늘리므로, $\mathbf{A}-\mathbf{B}$ 는 어떤 단위 벡터를 최소 $\sigma_2$ 배 늘릴 수밖에 없습니다(:numref:`fig_mdl-la-svd-dimension-count`). 아래 증명은 이 차원 계산을 $n$ 차원으로 그대로 옮긴 것입니다.

<!--en:c04b9e2f-->
![$n=3$, $k=1$ 에서 에카르트–영 정리 이면의 차원 계산: 평면 $\ker\mathbf{B}$ 와 상위 두 오른쪽 특이 벡터가 생성하는 평면은 반드시 한 직선에서 만난다. 그 교선 위에서 $\mathbf{B}$ 는 0이 되지만 $\mathbf{A}$ 는 여전히 최소 $\sigma_2$ 배로 늘린다.](../img/mdl-la-svd-dimension-count.svg)

<!--en:900e34e7-->
**증명 (스펙트럼 노름).** *첫째, 절단 행렬은 오차 $\sigma_{k+1}$ 을 달성한다.* 잔차 $\mathbf{A}-\mathbf{A}_k=\sum_{i>k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ 는 이미 최대 특잇값이 $\sigma_{k+1}$ 인 컴팩트 SVD 형태이므로 :eqref:`eq_mdl-sigma1-variational` 에 의해 $\|\mathbf{A}-\mathbf{A}_k\|_2=\sigma_{k+1}$ 입니다. 마찬가지로 :eqref:`eq_mdl-frobenius-singular` 에서 $\|\mathbf{A}-\mathbf{A}_k\|_F^2=\sum_{i>k}\sigma_i^2$ 을 얻습니다.

<!--en:7357527d-->
*둘째, 랭크가 최대 $k$ 인 어떤 행렬도 이보다 더 잘할 수 없다.* $k\ge r$ 이면 오차가 0이어서 증명할 것이 없으므로 $k<r$ 이라 가정하고 $\operatorname{rank}\mathbf{B}\le k$ 라 합시다. 랭크–영공간 차원 정리(:numref:`sec_mdl-linear-maps`)에 의해 영공간 $\mathcal{K}=\ker\mathbf{B}$ 의 차원은 최소 $n-k$ 입니다. 한편 상위 $k+1$ 개 오른쪽 특이 벡터의 생성 공간 $\mathcal{V}=\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_{k+1}\}$ 은 차원이 $k+1$ 입니다. 두 차원의 합이 $n$ 보다 크므로 두 부분 공간은 영벡터가 아닌 공통 벡터를 반드시 공유합니다.

<!--en:adafd794-->
여기서 등호는 두 부분 공간의 차원 공식이고 부등호는 $\dim(\mathcal{K}+\mathcal{V})\le n$ 을 사용한 것입니다. (차원 공식을 확인하려면 $\mathcal{K}\cap\mathcal{V}$ 의 기저를 각각 $\mathcal{K}$ 의 기저와 $\mathcal{V}$ 의 기저로 확장하면 됩니다. 합친 벡터들은 선형 독립이고 $\mathcal{K}+\mathcal{V}$ 를 생성하며 개수는 $\dim\mathcal{K}+\dim\mathcal{V}-\dim(\mathcal{K}\cap\mathcal{V})$ 입니다.) 단위 벡터 $\mathbf{x}\in\mathcal{K}\cap\mathcal{V}$ 를 하나 골라 $\sum_i c_i^2=1$ 인 계수로 $\mathbf{x}=\sum_{i\le k+1}c_i\mathbf{v}_i$ 라 전개합시다. 그러면 $\mathbf{B}\mathbf{x}=\mathbf{0}$ 이며, $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$ 와 $\mathbf{u}_i$ 들의 정규직교성을 쓰면 다음을 얻습니다.

<!--en:45c3494d-->
그러므로 $\|\mathbf{A}-\mathbf{B}\|_2\ge\|(\mathbf{A}-\mathbf{B})\mathbf{x}\|=\|\mathbf{A}\mathbf{x}\|\ge\sigma_{k+1}$ 입니다. $\blacksquare$

<!--en:f49f1112-->
이 기하학적 핵심은 한 문장으로 되새길 만합니다. 임의의 랭크-$k$ 경쟁 행렬 $\mathbf{B}$ 는 상위 $k+1$ 개 오른쪽 특이 벡터의 생성 공간 안의 적어도 한 방향을 0으로 소멸시켜야 하는데, $\mathbf{A}$ 는 그 생성 공간 안의 모든 방향을 최소 $\sigma_{k+1}$ 배로 늘립니다. $k=1$ 인 전단 행렬 $\mathbf{T}$ 의 경우 절단 행렬 $\mathbf{T}_1=\varphi\,\mathbf{u}_1\mathbf{v}_1^\top=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}\varphi&\varphi^2\\1&\varphi\end{smallmatrix}\right)\approx\left(\begin{smallmatrix}0.724&1.171\\0.447&0.724\end{smallmatrix}\right)$ 은 두 노름 모두에서 $1/\varphi=0.618$ 만큼의 오차를 남기며(잔차가 랭크 1이어서 스펙트럼 노름과 프로베니우스 노름이 일치), 어떠한 랭크-1 행렬도 이보다 더 가까워질 수 없습니다.

<!--en:6c64e862-->
프로베니우스 노름에 대한 정리를 완성하기 위해 방금 증명한 스펙트럼 노름 하한으로부터 먼저 일반적인 섭동 부등식을 수확합시다.

<!--en:0f64085d-->
**보조정리 (특잇값에 대한 바일 부등식).** *같은 형상을 갖는 임의의 두 행렬 $\mathbf{X},\mathbf{Y}$ 와 $i+j-1\le\min(m,n)$ 인 인덱스 $i,j\ge1$ 에 대해 다음이 성립한다.*

<!--en:f2c571f5-->
**증명.** $\mathbf{X}_{i-1}$ 과 $\mathbf{Y}_{j-1}$ 을 절단된 SVD(:eqref:`eq_mdl-truncated-svd`, $\mathbf{X}_0=\mathbf{0}$)라 합시다. 합 $\mathbf{X}_{i-1}+\mathbf{Y}_{j-1}$ 의 랭크는 최대 $i+j-2$ 이므로 $k=i+j-2$ 로 놓고 $\mathbf{X}+\mathbf{Y}$ 에 스펙트럼 노름 하한을 적용하면 $\sigma_{i+j-1}(\mathbf{X}+\mathbf{Y})\le\|\mathbf{X}+\mathbf{Y}-\mathbf{X}_{i-1}-\mathbf{Y}_{j-1}\|_2$ 를 얻습니다. 삼각 부등식과 에카르트–영 정리의 달성 가능성에 의해 우변은 최대 $\|\mathbf{X}-\mathbf{X}_{i-1}\|_2+\|\mathbf{Y}-\mathbf{Y}_{j-1}\|_2=\sigma_i(\mathbf{X})+\sigma_j(\mathbf{Y})$ 이하입니다. $\blacksquare$

<!--en:b4337401-->
말로 풀면 $\mathbf{X}$ 에 $\mathbf{Y}$ 를 더했을 때 $(i+j-1)$ 번째 특잇값은 $\mathbf{X}$ 의 $i$ 번째 특잇값 위로 기껏해야 $\sigma_j(\mathbf{Y})$ 만큼만 올라갈 수 있습니다. $j=1$ 로 놓고 부등식을 양방향으로 적용하면 행렬을 $\mathbf{Y}$ 만큼 섭동시켰을 때 어떠한 특잇값도 $\|\mathbf{Y}\|_2$ 보다 크게 이동하지 않음을 알 수 있으며 :cite:`Horn.Johnson.2012`, 세부 유도 과정은 :exref:`ex_mdl-svd-low-rank-weyl-perturbation` 에서 다룹니다.

<!--en:d75344c7-->
**증명 (프로베니우스 노름).** $\mathbf{X}=\mathbf{A}-\mathbf{B}$, $\mathbf{Y}=\mathbf{B}$, $j=k+1$ 로 놓고 바일 보조정리를 적용합시다. $\operatorname{rank}\mathbf{B}\le k$ 이므로 $\sigma_{k+1}(\mathbf{B})=0$ 이 되어 모든 $i\ge1$ 에서 $\sigma_{k+i}(\mathbf{A})\le\sigma_i(\mathbf{A}-\mathbf{B})$ 를 얻습니다. 양변을 제곱해 $i$ 에 대해 더한 뒤 :eqref:`eq_mdl-frobenius-singular` 의 등식을 적용하면 다음과 같으며,

<!--en:5abcff95-->
이 하한은 절단 행렬 $\mathbf{A}_k$ 에서 달성됩니다. $\blacksquare$

<!--en:1cadbd57-->
**최소화점의 유일성.** 미묘한 차이 하나가 두 노름을 가릅니다. 스펙트럼 노름에서는 $k\ge1$ 이고 $\sigma_{k+1}>0$ 일 때 최적 랭크-$k$ 근사가 결코 유일하지 않습니다. 예컨대 $\mathbf{A}=\operatorname{diag}(3,2,1)$, $k=1$ 이면 $|t|\le1$ 인 모든 행렬 $\mathbf{B}=\operatorname{diag}(3+t,0,0)$ 가 $\|\mathbf{A}-\mathbf{B}\|_2=\max(|t|,2,1)=2=\sigma_2$ 를 만족합니다. 반면 프로베니우스 노름에서는 $\sigma_k>\sigma_{k+1}$ 이거나 $\sigma_{k+1}=0$($\mathbf{A}_k=\mathbf{A}$ 인 경우)일 때마다 $\mathbf{A}_k$ 가 *유일한* 최소화점입니다 :cite:`Golub.Van-Loan.1996`. 바로 이 유일성이 곧이어 만날 주성분 분석이 프로베니우스 노름으로 정식화되는 한 가지 이유입니다.

<!--en:c4480424-->
이제 $400\times500$ 고양이 사진에 이 정리를 시험해 봅시다. 에카르트–영 정리는 모든 절단의 스펙트럼 오차를 $\sigma_{k+1}$ 로 고정해 주지만, 실제 이미지의 특잇값이 얼마나 빠르게 감쇠하는지, 혹은 자연스러운 다른 랭크-$k$ 경쟁 기법이 얼마나 더 나쁜 성능을 내는지는 알려 주지 않습니다. 아래 코드 셀은 `img/cat1.jpg`를 불러와 빨강·초록·파랑의 표준 휘도 가중치로 흑백 변환한 뒤 `np.einsum`(입력들을 곱하고 화살표 뒤에 생략된 인덱스들에 대해 합산하며, `Vt`의 $i$ 행이 $\mathbf{v}_i^\top$ 이므로 `'i,mi,in->mn'`이 다이애드 합을 계산)으로 절단 행렬들을 구성합니다.

<!--en:ae5b5bb0-->
보장된 대로 모든 랭크에서 스펙트럼 오차가 $\sigma_{k+1}$ 과 일치하며, 랭크 20은 숫자의 단 9%만 저장하고도 8% 상대 오차를 달성합니다. :numref:`fig_mdl-la-eckart-young` 에서 고양이는 랭크 1에서는 밝은 얼룩처럼 보이다가, 랭크 5에서 네 발을 가진 알아볼 만한 윤곽이 드러나고, 랭크 20에 이르면 등을 대고 누운 고양이가 또렷이 나타납니다. 왼쪽 패널은 왜 이토록 적은 조각으로 충분한지 밝혀 주는데, 처음 100개의 인덱스에 걸쳐 특잇값이 대략 거듭제곱 법칙 $\sigma_i\propto i^{-1.1}$ 을 따라 감쇠합니다.

<!--en:af0703e5-->
![$400\times500$ 사진에 적용한 에카르트–영 정리. 왼쪽: 특잇값들이 대략 거듭제곱 법칙을 따라 감소한다(로그–로그 축; 음영 띠는 랭크-20 패널에서 유지한 스무 개를 표시). 오른쪽: 절단 행렬 $\mathbf{A}_k$ 들과 그 상대 프로베니우스 오차 및 원본 숫자 중 저장 비율 $k(m+n+1)/mn$.](../img/mdl-la-eckart-young.svg)

<!--en:b59687a6-->
**에너지 비율.** 프로베니우스 오차 공식은 $k$ 를 고르는 실용적인 기준을 제공합니다. 랭크-$k$ 절단이 보존하는 전체 제곱 '에너지' $\sum_i\sigma_i^2$ 의 비율은 다음과 같습니다.

<!--en:89a75956-->
즉 상대 프로베니우스 오차는 단위 값에서 에너지 비율을 뺀 값의 제곱근입니다. 따라서 에너지의 95%를 보존하면 상대 오차 $\sqrt{0.05}\approx22\%$ 에 해당하고, 99%를 보존하면 오차가 10%로 내려갑니다. 다만 이 비율을 읽을 때는 주의가 필요합니다. 이 사진에서는 상수 이미지는 랭크가 하나뿐이고(모든 행이 동일) 사진의 평균 밝기가 크기 때문에 첫 번째 다이애드가 대부분 그 평균을 포착하여 $\sigma_1^2$ 하나만으로도 에너지의 89%를 차지합니다. 원본에서는 랭크 4만으로 에너지의 95%(상대 오차 21%)를 보존하지만, 평균 픽셀 값을 빼고 나면 95%에 도달하는 데 랭크 4 대신 랭크 8이 필요합니다(:numref:`subsec_mdl-spectrum-control` 에서 확인합니다). 주성분 분석이 그러하듯 항상 $\sigma_1$ 이 0 아닌 평균에 지배되고 있는지 점검하거나 먼저 평균을 빼야 합니다.

<!--en:36b18338-->
에카르트–영 정리가 순진한 랭크-20 기법에 비해 얼마나 오차를 줄여 주는지 보기 위해, 코드 셀의 마지막 줄들은 사진에서 노름이 가장 큰 실제 열 20개를 골라 모든 열을 그 생성 공간 위로 사영합니다(행렬 자신의 행과 열 부분집합으로 근사하는 CUR 분해의 기초 아이디어). 그 상대 오차는 0.31로 절단된 SVD의 0.08보다 거의 네 배나 나쁩니다.

<!--en:d2716bb4-->
**잡음 제거로서의 절단.** SVD를 절단하는 이유가 압축에만 있는 것은 아니며 잡음 제거(denoising)도 중요한 응용입니다. 관측된 $m\times n$ 행렬($m\le n$)이 저랭크 신호에 무작위 잡음이 더해진 $\mathbf{A}=\mathbf{B}+\mathbf{N}$ 이고, $\mathbf{N}$ 의 원소들이 평균 0, 표준 편차 $\sigma_{\text{noise}}$ 로 서로 독립이라 합시다. $\mathbf{N}\mathbf{N}^\top/n$ 에 :numref:`subsec_mdl-sample-covariance-mp` 의 마르첸코–파스투르 법칙을 적용하면 큰 잡음 행렬의 특잇값들은 구간 $[(\sqrt n-\sqrt m)\sigma_{\text{noise}},(\sqrt n+\sqrt m)\sigma_{\text{noise}}]$ 안에 집중됩니다. 특잇값이 상단 경계선 위로 훌쩍 솟아오른 신호 성분들은 잡음 벌크 위로 뚜렷이 드러나는 반면 약한 성분들은 벌크 속으로 묻혀 버립니다. 잡음 수준을 아는 정사각 행렬의 경우 가비시와 도노호(Gavish and Donoho)는 점근적으로 최적인 경성 임곗값(hard threshold)이 잡음 상단 경계선 $2\sqrt n\,\sigma_{\text{noise}}$ 보다 살짝 높은 $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}\approx2.309\sqrt n\,\sigma_{\text{noise}}$ 임을 증명했습니다 :cite:`Gavish.Donoho.2014`. :exref:`ex_mdl-svd-low-rank-optimal-hard-threshold` 에서는 상수 $4/\sqrt3$ 을 직접 유도합니다.

<!--en:d5af3c15-->
### 주성분 분석

<!--en:713127de-->
$n$ 개의 데이터 점과 $d$ 개의 특성을 가져 예제들이 $\mathbf{X}\in\mathbb{R}^{n\times d}$ 의 행을 이루는 데이터셋이 주어졌다고 합시다. 흔히 데이터 변동의 대부분은 단 몇 개의 방향을 따라 놓여 있습니다. 자연스럽게 두 가지 질문이 떠오릅니다. 어느 단위 방향이 데이터의 가장 큰 분산을 포착하는가, 그리고 어느 $k$ 차원 아핀 부분 공간이 최소 제곱 오차로 점들을 근사하는가? 놀랍게도 두 질문의 답은 정확히 일치하며, 중심화된 데이터의 절단된 SVD 그 자체입니다.

<!--en:b9629589-->
**중심화(Centering).** 먼저 정사영 행렬이 $\mathbf{P}$ 인 임의의 $k$ 차원 부분 공간을 고정하고, 어떤 오프셋 $\mathbf{c}$ 가 전체 제곱 재구성 오차 $\sum_i\|(\mathbf{I}-\mathbf{P})(\mathbf{x}_i-\mathbf{c})\|^2$ 을 최소화하는지 물어봅시다. 이 목적 함수는 $\mathbf{c}$ 에 대한 볼록 이차 함수이며, 그레이디언트 $-2(\mathbf{I}-\mathbf{P})\sum_i(\mathbf{x}_i-\mathbf{c})$ 는 $\mathbf{P}$ 와 무관하게 표본 평균 $\mathbf{c}=\bar{\mathbf{x}}$ 에서 0이 됩니다. 따라서 최적 아핀 부분 공간은 언제나 평균을 지나므로 먼저 데이터를 *중심화*하는 것부터 시작합니다: $\tilde{\mathbf{X}}=\mathbf{X}-\mathbf{1}\bar{\mathbf{x}}^\top$. 경험적 공분산은 대칭 양의 준정부호 행렬 $\mathbf{C}=\tfrac1n\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ 입니다. (불편 추정 인자 $\tfrac1{n-1}$ 을 써도 모든 고윳값이 똑같이 스케일링될 뿐 주성분 방향이나 설명 분산 비율은 변하지 않습니다.)

<!--en:8c725c8f-->
**명제 (레일리 몫을 통한 PCA).** *모든 단위 벡터 $\mathbf{w}$ 에 걸쳐 사영 분산 $\tfrac1n\|\tilde{\mathbf{X}}\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$ 는 $\mathbf{C}$ 의 최상위 고유벡터, 곧 $\tilde{\mathbf{X}}$ 의 최상위 오른쪽 특이 벡터 $\mathbf{v}_1$ 에서 최대화되며 최대 분산은 $\sigma_1^2/n$ 이다.*

<!--en:bb618499-->
**증명.** 중심화된 점을 $\mathbf{w}$ 위로 사영하면 스칼라 좌표 $\tilde{\mathbf{x}}^\top\mathbf{w}$ 가 나오고, 그 경험적 분산은 $\tfrac1n\sum_i(\tilde{\mathbf{x}}_i^\top\mathbf{w})^2=\tfrac1n\|\tilde{\mathbf{X}}\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$ 입니다. :numref:`subsec_mdl-rayleigh` 의 레일리 명제에 의해 이 이차 형식은 $\mathbf{C}$ 의 최상위 고유벡터에서 최댓값 $\lambda_1(\mathbf{C})$ 를 달성합니다. :eqref:`eq_mdl-svd-gram` 에 의해 $\mathbf{C}=\tfrac1n\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$ 이므로 $\mathbf{C}$ 의 고유벡터들은 $\tilde{\mathbf{X}}$ 의 오른쪽 특이 벡터 $\mathbf{v}_i$ 이고 고윳값들은 $\sigma_i^2/n$ 입니다. $\blacksquare$

<!--en:f94c8024-->
$\mathbf{v}_1$ 과 직교하는 단위 벡터들 중에서는 $\mathbf{v}_2$ 가 분산을 최대화하며, 귀납적으로 계속하면 $i$ 번째 성분이 분산 $\sigma_i^2/n$ 을 설명하는 상위 $k$ 개 *주성분 방향*(principal directions) $\mathbf{v}_1,\ldots,\mathbf{v}_k$ 를 얻습니다. 이제 재구성 오차를 확인합시다. 중심화된 모든 점을 $\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_k\}$ 위로 사영하는 연산은 $\tilde{\mathbf{X}}$ 의 오른쪽에 $\mathbf{V}_k\mathbf{V}_k^\top$ 를 곱하는 것에 해당합니다. $\mathbf{V}^\top\mathbf{V}_k$ 는 항등 행렬의 처음 $k$ 개 열을 선택하므로 다음을 얻습니다.

<!--en:e55917e2-->
따라서 상위 $k$ 개 주성분 방향 위로 사영하는 것은 중심화된 데이터의 랭크-$k$ 절단된 SVD를 취하는 것과 완전히 같습니다. 프로베니우스 노름 에카르트–영 정리에 의해 다른 어떤 사영도, 나아가 다른 어떤 랭크-$k$ 행렬도 중심화된 점들을 더 작은 제곱 오차로 재구성할 수 없습니다. 버려진 분산 $\sum_{i>k}\sigma_i^2/n$ 은 평균 제곱 재구성 오차와 같으며, 설명 분산 비율은 단순히 $\tilde{\mathbf{X}}$ 의 에너지 비율(:eqref:`eq_mdl-energy-ratio`)입니다.

<!--en:ace4706c-->
:numref:`fig_mdl-la-pca` 에서는 $\pi/5=36^\circ$ 회전된 두 축을 따라 표준 편차가 3과 0.8인 점 300개짜리 구름과 두 주축을 함께 보여 줍니다. 모집단에서 첫 번째 방향은 분산의 $9/9.64\approx93.4\%$ 를 담으며 긴 축과 정렬됩니다. 아래 코드 셀은 300개 점으로 이루어진 유한 표본이 이 값들을 얼마나 정확히 복원하는지 점검합니다.

<!--en:45926ed7-->
![$(1,0.6)$ 을 중심으로 $36^\circ$ 회전된 축을 따라 표준 편차 3과 0.8을 갖는 점 300개 구름과 평균에서 그린 주축들(각 축 길이는 표준 편차의 두 배인 $2\sigma_i/\sqrt{n}$). 첫 번째 주축이 최대 분산 방향을 가리킨다.](../img/mdl-la-pca.svg)

<!--en:eb56a887-->
무작위 추출을 반복해 보면 첫 번째 주성분 방향은 분산의 약 91%에서 95%를 설명하며 참 장축에서 몇 도 이내에 놓입니다. 반면 데이터 중심화를 잊어버리면 평균의 오프셋이 점들의 퍼짐을 넘어서는 순간 첫 번째 특이 벡터가 구름의 평균 쪽으로 휙 돌아가 버려, 구름이 *어떻게* 퍼져 있는지가 아니라 *어디에* 앉아 있는지를 기술하게 됩니다. :exref:`ex_mdl-svd-low-rank-centering-pca` 에서 이 효과를 정량화합니다.

<!--en:cb16e640-->
## SVD를 이용한 선형 연립방정식 풀이

<!--en:a8b1ed70-->
### 유사역행렬과 최소제곱법

<!--en:4e9c3e4a-->
미지수보다 방정식이 더 많은 선형 연립방정식 $\mathbf{A}\mathbf{x}=\mathbf{b}$ 는 일반적으로 정확한 해가 없으며, 미지수보다 방정식이 더 적은 경우에는 무수히 많은 해를 가집니다. 두 상황 모두에서 :numref:`sec_mdl-geometry-linear-algebraic-ops` 에서 도입한 최소제곱 해(목표값을 $\mathbf{y}$ 대신 $\mathbf{b}$ 로 표기)를 찾으며,

<!--en:95b8d1f1-->
동일한 최소 잔차를 달성하는 $\mathbf{x}$ 가 여러 개일 때는 그중 노름이 가장 작은 해를 선택합니다.

<!--en:5f298f1e-->
가장 단순한 과소결정(underdetermined) 예제인 미지수 두 개짜리 단일 방정식 $x_1+x_2=2$ 를 먼저 살펴봅시다. 해집합은 직선 전체를 이루며 그 위 어디서나 잔차는 0입니다. 직선 위의 어느 점을 골라야 할까요? 여기서 $\mathbf{A}=(1\;\;1)$ 은 0 아닌 특잇값 하나($\sigma_1=\sqrt2$), 오른쪽 특이 벡터 $\mathbf{v}_1=(1,1)/\sqrt2$, 그리고 $u_1=1$ 을 가집니다. 방정식은 $\mathbf{v}_1$ 방향의 $\mathbf{x}$ 좌표를 $\sqrt2$ 로 고정하는 반면, 영공간 방향 $\mathbf{v}_2=(1,-1)/\sqrt2$ 의 좌표는 잔차에 아무런 영향도 주지 않습니다. 그 자유 좌표를 0으로 놓으면 원점에서 직선에 내린 수선의 발인 $(1,1)$(노름 $\sqrt2$)이 나오며, 다른 모든 해 $(1+t,1-t)$ 는 그보다 엄격히 큰 제곱 노름 $2+2t^2$ 을 가집니다(:numref:`fig_mdl-la-min-norm`).

<!--en:b8a0c51e-->
![방정식 하나와 미지수 두 개인 최소제곱 문제. 직선 위의 모든 점이 $x_1+x_2=2$ 의 해이며, 유사역행렬은 원점에 가장 가까운 점인 수선의 발을 반환한다.](../img/mdl-la-min-norm.svg)

<!--en:1f796974-->
일반 규칙은 0이 아닌 모든 특잇값에 역수를 취하고 직교 인자들을 전치하는 것뿐입니다. $\mathbf{A}$ 의 *무어–펜로즈 유사역행렬*(Moore–Penrose pseudoinverse)은 다음과 같습니다.

<!--en:63f78361-->
여기서 $\boldsymbol{\Sigma}^{+}$ 의 형상은 $\boldsymbol{\Sigma}$ 를 전치한 $n\times m$ 입니다. 기하학적으로 $\mathbf{A}^{+}$ 는 되돌릴 수 있는 모든 신축을 역전시키고 왼쪽 영공간을 0으로 보냅니다. 전단 행렬에서는 $\mathbf{T}^{+}=\mathbf{T}^{-1}=\left(\begin{smallmatrix}1&-1\\0&1\end{smallmatrix}\right)$ 이고, $\mathbf{A}=(1\;\;1)$ 에서는 $\mathbf{A}^{+}=\mathbf{v}_1\sigma_1^{-1}u_1=(\tfrac12,\tfrac12)^\top$ 이어서 $\mathbf{A}^{+}\cdot2=(1,1)$ 이 됩니다.

<!--en:81e3b766-->
**명제 (최소 노름 최소제곱 해).** *$\|\mathbf{A}\mathbf{x}-\mathbf{b}\|$ 의 모든 최소화점 가운데 노름이 가장 작은 유일한 해는 $\hat{\mathbf{x}}=\mathbf{A}^{+}\mathbf{b}$ 이다.*

<!--en:e0de77af-->
**증명.** $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$, $\mathbf{c}=\mathbf{U}^\top\mathbf{b}$ 로 두어 특이 기저로 변수를 변환합시다. $\mathbf{U}$ 는 직교 행렬이므로 유클리드 노름을 보존하여 다음이 성립합니다.

<!--en:0e7f86a1-->
특이 기저로 회전하면 연립방정식이 독립적인 스칼라 방정식들로 분리됩니다. 첫째 합은 $i\le r$ 에 대해 $y_i=c_i/\sigma_i$ 로 놓을 때 항별로 최소화됩니다. 둘째 합은 열공간 바깥에 놓인 $\mathbf{b}$ 의 성분으로서 어떤 $\mathbf{x}$ 를 골라도 줄일 수 없는 고정 상수입니다. 한편 $i>r$ 인 좌표 $y_i$ 들은 잔차에 전혀 들어가지 않으며 $\|\mathbf{x}\|=\|\mathbf{y}\|$ 이므로 이들을 모두 0으로 놓으면 노름이 가장 작은 유일한 최소화점이 얻어집니다. 그 선택이 바로 $\mathbf{y}=\boldsymbol{\Sigma}^{+}\mathbf{c}$ 이며 원래 좌표로 되돌리면 $\hat{\mathbf{x}}=\mathbf{V}\boldsymbol{\Sigma}^{+}\mathbf{U}^\top\mathbf{b}=\mathbf{A}^{+}\mathbf{b}$ 가 됩니다. $\blacksquare$

<!--en:35587565-->
특이 기저에서는 잔차 최소화와 노름 최소화가 완전히 분리된 좌표 집합($i\le r$ 대 $i>r$)을 다스리므로 두 목표가 동시에 달성됩니다. $\mathbf{A}$ 가 정사각 가역 행렬이면 모든 $\sigma_i$ 가 양수여서 $\mathbf{A}^{+}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top=\mathbf{A}^{-1}$ 이 됩니다. 하지만 같은 공식은 최소제곱법의 주된 위험도 함께 폭로합니다. 아주 작은 $\sigma_i$ 로 나누는 과정에서 $\mathbf{u}_i$ 방향의 $\mathbf{b}$ 에 섞인 잡음이 $1/\sigma_i$ 배로 증폭되기 때문입니다.

<!--en:a18ef6a0-->
두 가지 표준 처방이 이러한 불안정한 방향들을 길들입니다. *리지 회귀*(ridge regression)는 $\lambda>0$ 에 대해 $\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2+\lambda\|\mathbf{x}\|^2$ 을 최소화하여 $\mathbf{x}_\lambda=(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\mathbf{b}$ 를 내놓고, *절단된 유사역행렬*(truncated pseudoinverse) $\mathbf{x}_k$ 는 $\mathbf{A}^{+}\mathbf{b}$ 에서 처음 $k$ 개의 특이 항만 유지합니다. SVD를 대입하고 $\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I}=\mathbf{V}(\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}+\lambda\mathbf{I})\mathbf{V}^\top$ 임에 주목하면 두 해 모두 투명한 필터 형태로 적힙니다.

<!--en:3b731726-->
두 방법 모두 정칙화하지 않은 유사역행렬 항 $\mathbf{u}_i^\top\mathbf{b}/\sigma_i$ 에서 출발합니다. 리지 회귀는 $i$ 번째 성분에 매끄러운 필터 인자 $\sigma_i^2/(\sigma_i^2+\lambda)$ 를 곱하여 $\sigma_i^2\gg\lambda$ 일 때는 1 근처로 유지하고 $\sigma_i^2\ll\lambda$ 일 때는 0 쪽으로 수축시키는 반면, 절단 기법은 1 또는 0의 날카로운 계단 함수를 적용합니다. $\lambda=1$ 일 때 특잇값 $3$, $1$, $0.3$ 은 각각 필터 인자 $0.9$, $0.5$, $0.083$ 을 받습니다. 제곱 손실로 훈련되는 선형 모델에서 가중치 감쇠(:numref:`sec_weight_decay`)는 정확히 리지 회귀와 같으며, 이 필터 인자들이 어느 방향이 감쇠되는지를 명확히 보여 줍니다.

<!--en:52285a07-->
**정규 방정식.** 최소제곱법의 고전적인 교과서 경로는 정규 방정식 $\mathbf{A}^\top\mathbf{A}\mathbf{x}=\mathbf{A}^\top\mathbf{b}$ 를 풉니다. 임의의 $\mathbf{A}$ 에 대해 그 해들은 최소제곱 최소화점이며($\mathbf{A}^\top(\mathbf{A}\mathbf{x}-\mathbf{b})=\mathbf{0}$ 은 잔차가 열공간에 직교함을 뜻함), $\mathbf{A}$ 가 최대 열 랭크를 가지면 해가 유일합니다. 그러나 수치적으로는 조건수를 제곱시키기 때문에(:numref:`subsec_mdl-condition-number`) $\mathbf{A}^\top\mathbf{A}$ 를 직접 만드는 것은 나쁜 생각이며, 현대 라이브러리들은 SVD나 QR 분해를 통해 최소제곱 문제를 풉니다.

<!--en:e3b138d3-->
과결정(overdetermined) 연립방정식 하나와 과소결정 연립방정식 하나에 유사역행렬을 시험해 봅시다. 첫째는 $t=1,2,3,4$ 에서의 네 관측값 $\mathbf{b}=(6,5,7,10)$ 에 직선 $b\approx x_1+x_2 t$ 를 적합하는 문제이고, 둘째는 앞선 단일 방정식 $x_1+x_2=2$ 입니다.

<!--en:b54fea9d-->
유사역행렬과 `np.linalg.lstsq` 모두 잔차 $\sqrt{4.2}\approx2.049$ 를 갖는 적합 직선 $3.5+1.4t$ 에 동의하며, 단일 방정식에서는 유사역행렬이 수선의 발 $(1,1)$ 을 반환합니다.

<!--en:57bea96c-->
### 조건수

<!--en:c66e5bf6-->
실전에서 선형 연립방정식의 원소들은 잡음이 섞인 측정이나 유한 정밀도 반올림에서 나옵니다. 계산된 해를 믿기 전에 데이터의 미세한 변화가 답을 얼마나 크게 흔들 수 있는지 알아야 합니다. 간단한 $2\times2$ 연립방정식 하나가 증폭이 얼마나 극적일 수 있는지 보여 줍니다. $\mathbf{K}=\left(\begin{smallmatrix}1&1\\1&1.0001\end{smallmatrix}\right)$, $\mathbf{b}=(2,2.0001)$ 인 $\mathbf{K}\mathbf{x}=\mathbf{b}$ 를 생각해 봅시다. 정확한 해는 $\mathbf{x}=(1,1)$ 입니다. 이제 $b_2$ 를 단 $10^{-4}$ 만큼 건드려 $2.0002$ 로 바꾸면 해가 $(0,2)$ 로 훌쩍 뛰어 버립니다. 데이터의 약 $10^5$ 분의 3에 불과한 섭동이 답을 완전히 바꾸어 놓았습니다. 약 $2.00005$ 와 $5\times10^{-5}$ 인 $\mathbf{K}$ 의 두 특잇값이 그 이유를 알려 줍니다.

<!--en:086baca6-->
랭크가 $r$ 인 행렬 $\mathbf{A}$ 의 *조건수*(condition number)는 0 아닌 최대 특잇값 대 최소 특잇값의 비율입니다.

<!--en:7179f882-->
기하학적으로 $\kappa(\mathbf{A})$ 는 $\mathbf{A}$ 가 서로 다른 방향들을 얼마나 불균일하게 늘리는지를 측정합니다. $\mathbf{K}$ 에서는 약 $4\times10^4$ 인 반면 전단 행렬에서는 $\varphi^2\approx2.618$ 에 불과합니다. $\mathbf{A}$ 가 대칭 양의 정부호일 때는 특잇값이 고윳값과 일치하므로 $\kappa=\lambda_{\max}/\lambda_{\min}$ 이 되어 :numref:`subsec_mdl-rayleigh` 에서 본 이차 그릇의 조건수를 복원합니다. 다음 명제는 선형 연립방정식 풀이에서 상대 오차의 정확한 최악 증폭 인자가 $\kappa(\mathbf{A})$ 임을 보여 줍니다.

<!--en:eccb035e-->
**명제 (오차 증폭).** *$\mathbf{A}$ 가 정사각 가역 행렬이고 $\mathbf{b}\ne\mathbf{0}$ 에 대해 $\mathbf{A}\mathbf{x}=\mathbf{b}$ 이며, 섭동 $\delta\mathbf{b}$ 가 해를 $\mathbf{x}+\delta\mathbf{x}$ 로 이동시킨다고 하자. 그러면 다음이 성립하며,*

<!--en:1622e42d-->
*모든 $\mathbf{A}$ 에 대해 등호를 달성하는 $\mathbf{b}$ 와 $\delta\mathbf{b}$ 가 존재한다.*

<!--en:798f848f-->
**증명.** $\mathbf{A}\,\delta\mathbf{x}=\delta\mathbf{b}$ 로부터 $\delta\mathbf{x}=\mathbf{A}^{-1}\delta\mathbf{b}$ 입니다. $\mathbf{A}^{-1}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top$ 의 최대 특잇값은 $1/\sigma_n$ 이므로 :eqref:`eq_mdl-sigma1-variational` 에 의해 $\|\delta\mathbf{x}\|\le\sigma_n^{-1}\|\delta\mathbf{b}\|$ 이고, 마찬가지로 $\mathbf{b}=\mathbf{A}\mathbf{x}$ 에서 $\|\mathbf{b}\|\le\sigma_1\|\mathbf{x}\|$ 입니다. 두 부등식을 결합하면 다음을 얻습니다.

<!--en:37472fe0-->
$\mathbf{b}=\mathbf{u}_1$(단위 우변에 대해 $\mathbf{x}=\sigma_1^{-1}\mathbf{v}_1$ 을 가능한 한 짧게 만듦)이고 $\delta\mathbf{b}=\varepsilon\mathbf{u}_n$(크기 $\varepsilon$ 인 섭동에 대해 $\delta\mathbf{x}=\varepsilon\sigma_n^{-1}\mathbf{v}_n$ 을 가능한 한 크게 만듦)일 때 두 부등식의 등호가 동시에 성립합니다. $\blacksquare$

<!--en:d0aa2913-->
따라서 데이터의 상대 오차는 최대 $\kappa$ 배 증폭됩니다. $\kappa=10^4$ 이면 $\mathbf{b}$ 의 상대 오차 $10^{-8}$ 이 $\mathbf{x}$ 에서 $10^{-4}$ 으로 커져 네 자리의 정확도를 잃을 수 있습니다. 앞선 $2\times2$ 예제에서 $\mathbf{b}$ 의 상대 변화량은 $10^{-4}/\|\mathbf{b}\|\approx3.5\times10^{-5}$ 이므로 상한은 $\mathbf{x}$ 에서 최대 $1.41$ 의 상대 변화를 허용하며, 실제 나타난 변화량은 $1.0$ 입니다. $\mathbf{b}$ 는 거의 $\mathbf{u}_1$ 방향을 가리키는 반면 섭동 $(0,10^{-4})$ 는 가장 크게 증폭되는 방향 $\mathbf{u}_2\approx(1,-1)/\sqrt2$ 를 따라 자기 길이의 $1/\sqrt2$ 을 싣고 있기 때문입니다.

<!--en:e21deea8-->
이상적인 극단에서 직교 행렬은 모든 특잇값이 1이므로 $\kappa=1$ 이어서 회전과 반사는 결코 오차를 증폭하지 않습니다. 직교 인자 $\mathbf{U}$ 와 $\mathbf{V}$ 로 계산하는 것이 수치적으로 안전한 이유도, 직교 초기화된 가중치 행렬이 모든 입력 벡터의 노름을 보존하는 이유도 바로 여기에 있습니다. 정반대 극단에서 그람 행렬을 만들면 조건수가 제곱됩니다.

<!--en:37296b6e-->
:eqref:`eq_mdl-svd-gram` 의 식이 곧 특잇값 $\sigma_i^2$ 을 갖는 $\mathbf{A}^\top\mathbf{A}$ 의 SVD이기 때문입니다(임의의 랭크를 갖는 임의의 행렬 $\mathbf{A}$ 에서 성립). 전단 행렬에서는 $\kappa$ 가 $\varphi^2\approx2.62$ 에서 $\varphi^4\approx6.85$ 로 뜁니다. 아래 셀은 $2\times2$ 예제를 검증하고 앞선 직선 적합 행렬에 대해 $\kappa(\mathbf{A})$ 와 $\kappa(\mathbf{A}^\top\mathbf{A})$ 를 비교합니다.

<!--en:7cd5297c-->
출력은 손 계산을 그대로 확인해 줍니다. $\kappa(\mathbf{K})\approx40{,}002$ 와 함께 해가 $(1,1)$ 에서 $(0,2)$ 로 뜁니다. 소박한 $4\times2$ 직선 적합 행렬조차 $\kappa=7.47$ 이므로 정규 방정식을 만들면 조건수가 벌써 $\kappa^2=55.8$ 로 부풀어 오릅니다.

<!--en:482971da-->
**조건수와 그릇의 형상.** 큰 조건수는 최적화에서도 길쭉하게 늘어난 등위집합(level set)으로 직접 모습을 드러냅니다. 최대 열 랭크 최소제곱 목적 함수 $\tfrac12\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$ 의 헤세 행렬은 $\mathbf{H}=\mathbf{A}^\top\mathbf{A}$ 이며, 등위집합은 $\mathbf{v}_i$ 방향을 따라 $1/\sigma_i$ 에 비례하는 반축을 갖는 타원체입니다. 따라서 등고선의 축 비율은 $\kappa(\mathbf{A})$ 인 반면 헤세 행렬 자체의 조건수는 $\kappa(\mathbf{A})^2$ 입니다. 이처럼 좁은 골짜기에서 경사 하강법은 가파른 양쪽 벽 사이를 지그재그로 오가며 바닥을 따라서는 느리게 전진하는데(:numref:`fig_mdl-la-condition`), 그 수렴률은 :numref:`sec_mdl-gradient-based-optimization` 에서 유도하듯 $\kappa(\mathbf{H})$ 에 의해 지배됩니다.

<!--en:4ca3db05-->
![조건이 좋은 이차 그릇($\kappa(\mathbf{H})=1.3$, 원에 가까운 등고선, 거의 곧은 경로) 대 악조건 이차 그릇($\kappa(\mathbf{H})=18$, 좁은 골짜기를 가로지르는 지그재그 궤적) 위의 경사 하강법. 패널 제목은 헤세 행렬의 조건수 $\kappa(\mathbf{H})$ 를 나타내며, 등고선은 그 제곱근 비율(둘째 패널에서 약 $4.2$ 배)만큼 길쭉하게 늘어난다.](../img/mdl-la-condition.svg)

<!--en:9fe4db5b-->
## 딥러닝에서의 SVD

<!--en:cd0c9c2a-->
현대 대규모 모델 훈련에서 반복해 마주치는 세 가지 질문은 가중치 행렬의 특잇값으로 곧장 귀결됩니다. 미세 조정 어댑터에 매개변수가 몇 개 필요한가, 가중치 공간의 모든 방향을 동등하게 다루는 업데이트를 어떻게 구성할 것인가, 그리고 단일 층이 입력을 최대 얼마나 늘릴 수 있는가입니다.

<!--en:ee942c44-->
### 저랭크 업데이트

<!--en:c3626c51-->
미세 조정 과정에서 대규모 사전 훈련 모델의 모든 매개변수를 갱신하는 일은 메모리와 연산 모두에서 큰 비용이 듭니다. LoRA :cite:`Hu.Shen.Wallis.ea.2021` 는 각 사전 훈련 가중치 행렬 $\mathbf{W}\in\mathbb{R}^{m\times n}$ 를 동결하고 $\mathbf{B}\in\mathbb{R}^{m\times k}$, $\mathbf{A}\in\mathbb{R}^{k\times n}$ 으로 쓴 랭크-$k$ 보정항 $\Delta\mathbf{W}=\mathbf{B}\mathbf{A}$ 만 학습하여 이를 피합니다(여기서 $\mathbf{A}$ 는 앞선 소절들의 일반 행렬이 아니라 원 논문의 $k\times n$ 축소 사영 표기를 따릅니다). 어댑터는 $mn$ 개 대신 $k(m+n)$ 개의 훈련 가능 매개변수만 사용합니다. $k=8$ 인 $4096\times4096$ 층에서는 매개변수 수가 $16{,}777{,}216$ 개에서 $8\cdot8192=65{,}536$ 개, 즉 불과 0.39%로 줄어듭니다. :numref:`fig_mdl-la-lora` 에서 보듯 동결된 가중치와 저랭크 우회 경로는 동일한 입력에 병렬로 작용한 뒤 출력을 더합니다.

<!--en:f61d605c-->
![한 층의 LoRA 구조. 사전 훈련된 $\mathbf{W}$($m=n=4096$ 일 때 전체 $mn = 16.8$M 매개변수)는 동결된 채 유지되고, 병렬 우회 경로가 먼저 $\mathbf{A}$ 로 입력을 $k=8$ 차원으로 압축한 뒤 $\mathbf{B}$ 로 다시 확장하여 $k(m+n) \approx 65.5$K 매개변수(약 $0.39\%$)만 훈련된다. 두 갈래가 더해져 $\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$ 를 내놓으며, 훈련 후에는 $\mathbf{B}\mathbf{A}$ 를 $\mathbf{W}$ 에 병합할 수 있어 배포 시 추가 비용이 전혀 들지 않는다.](../img/mdl-la-lora.svg)

<!--en:dcbb3191-->
여기서 에카르트–영 정리가 알려 주는 바와 알려 주지 *않는* 바는 무엇일까요? 만일 전체 미세 조정이 특잇값 $\sigma_1\ge\sigma_2\ge\cdots$ 를 갖는 업데이트를 만든다면, 에카르트–영 정리는 어떠한 랭크-$k$ 어댑터도 그 특정 업데이트에 스펙트럼 노름으로 $\sigma_{k+1}$ 보다, 프로베니우스 노름으로 $(\sum_{i>k}\sigma_i^2)^{1/2}$ 보다 더 가깝게 다가갈 수 없음을 보장합니다. 그러나 경사 하강법이 실제로 어떤 어댑터를 학습하는지는 규정하지 *않습니다*. LoRA는 (설령 전체 미세 조정 업데이트의 최근접 랭크-$k$ 근사가 아닐지라도) 낮은 손실을 달성하는 저랭크 업데이트가 *하나라도* 존재하면 성공하며, 많은 다운스트림 작업에 그러한 저랭크 해가 존재한다는 사실이 LoRA 이면의 실증적 발견입니다. :exref:`ex_mdl-svd-low-rank-weyl-perturbation` 에서는 랭크-$k$ 어댑터가 $\mathbf{W}$ 의 특잇값들을 최대 얼마나 섭동시킬 수 있는지 상한을 구합니다.

<!--en:5b3d41ca-->
### 직교화된 업데이트

<!--en:035c65b5-->
Muon 옵티마이저 :cite:`Jordan.Jin.Boza.ea.2024` 는 가중치 행렬을 원시 모멘텀 행렬 $\mathbf{M}$ 방향이 아니라 $\mathbf{M}$ 의 특이 벡터들은 유지하면서 0 아닌 모든 특잇값을 1로 바꾼 행렬인 $\mathbf{M}$ 의 *극인자*(polar factor) 방향을 따라 갱신합니다. :numref:`sec_muon` 에서 전체 옵티마이저의 동기와 구조를 자세히 다루며, 여기서는 그 기반이 되는 두 가지 선형대수 도구, 즉 극인자가 무엇인지와 행렬 곱셈만으로 이를 어떻게 계산하는지를 제공합니다.

<!--en:72c06407-->
**극분해(polar decomposition).** 정사각 행렬 $\mathbf{A}$ 의 SVD 사이에 $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$ 를 끼워 넣으면 직교 인자 곱하기 대칭 신축 행렬로 쪼개집니다.

<!--en:2fea36e8-->
여기서 $\mathbf{Q}=\mathbf{U}\mathbf{V}^\top$ 는 (직교 행렬들의 곱이므로) 직교 행렬이고 $\mathbf{P}=\mathbf{V}\boldsymbol{\Sigma}\mathbf{V}^\top$ 는 고윳값이 $\sigma_i$ 인 대칭 양의 준정부호 행렬입니다. 즉 모든 정사각 행렬은 대칭 신축에 이은 직교 변환으로 분해되며, 복소수를 극형식 $z=e^{i\theta}|z|$ 로 쓰는 것의 행렬 대응물입니다. $\mathbf{Q}$ 가 반드시 순수 회전일 필요는 없음에 유의하십시오. $\mathbf{A}$ 가 가역일 때 $\det\mathbf{Q}=\operatorname{sign}\det\mathbf{A}$ 이므로 $\det\mathbf{A}<0$ 이면 $\mathbf{Q}$ 는 반사를 포함합니다. 전단 행렬 $\mathbf{T}$ 에서는 :eqref:`eq_mdl-shear-svd` 에 의해 ($\tan26.6^\circ=\tfrac12$ 이므로) $\mathbf{Q}=\mathbf{R}_{31.7^\circ}\mathbf{R}_{58.3^\circ}^\top=\mathbf{R}_{-26.6^\circ}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\-1&2\end{smallmatrix}\right)$ 이고 $\mathbf{P}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\1&3\end{smallmatrix}\right)$ 입니다. 곱을 검산해 보면 $\mathbf{Q}\mathbf{P}=\tfrac15\left(\begin{smallmatrix}5&5\\0&5\end{smallmatrix}\right)=\mathbf{T}$ 와 $\mathbf{P}^2=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)=\mathbf{T}^\top\mathbf{T}$ 가 확인됩니다.

<!--en:fadf1e59-->
얇은 SVD가 $\mathbf{M}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 인 직사각 행렬 $\mathbf{M}$ 에서도 극인자는 여전히 $\mathbf{U}\mathbf{V}^\top$ 입니다. $\mathbf{M}$ 과 특이 벡터들을 공유하고 모든 특잇값이 1이므로 ($m\ge n$ 일 때) 열들이나 ($m\le n$ 일 때) 행들이 정규직교합니다. $\mathbf{M}$ 이 랭크 부족($r<\min(m,n)$)일 때는 극인자가 유일하지 않으며, 자연스러운 표준 선택은 컴팩트 SVD에서 얻는 $\mathbf{U}_r\mathbf{V}_r^\top$ 입니다. :exref:`ex_mdl-svd-low-rank-polar-procrustes` 에서는 정사각 행렬에 대해 $\mathbf{U}\mathbf{V}^\top$ 가 프로베니우스 노름에서 $\mathbf{A}$ 에 가장 가까운 직교 행렬이기도 함을 보입니다.

<!--en:5b1191e1-->
**행렬의 홀수차 다항식.** 매 훈련 스텝마다 모든 가중치 행렬의 전체 SVD를 계산하는 것은 감당할 수 없을 만큼 느립니다. 다행히 오직 행렬 곱셈만을 사용하여 특이 벡터들은 건드리지 않은 채 특잇값들만 변환할 수 있습니다.

<!--en:1356a816-->
**명제 (홀수차 다항식은 특잇값에 작용한다).** *$\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 를 얇은 SVD라 하고 $p(\sigma)=\sum_j c_j\sigma^{2j+1}$ 을 홀수차 다항식이라 하자. 그러면 다음이 성립한다.*

<!--en:7310fd38-->
**증명.** $\mathbf{X}^\top\mathbf{X}=\mathbf{V}\boldsymbol{\Sigma}^2\mathbf{V}^\top$ 이므로 거듭제곱을 취하면 $(\mathbf{X}^\top\mathbf{X})^j=\mathbf{V}\boldsymbol{\Sigma}^{2j}\mathbf{V}^\top$ 이고, 왼쪽에 $\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 를 곱하면 $\mathbf{X}(\mathbf{X}^\top\mathbf{X})^j=\mathbf{U}\boldsymbol{\Sigma}^{2j+1}\mathbf{V}^\top$ 가 됩니다. $j$ 에 대해 합산하면 증명이 끝납니다. $\blacksquare$

<!--en:9301d807-->
따라서 임의의 홀수차 행렬 다항식은 $\mathbf{U}$ 와 $\mathbf{V}$ 를 그대로 둔 채 각 특잇값에 스칼라 함수 $p$ 를 독립적으로 적용합니다. 극인자 $\mathbf{U}\mathbf{V}^\top$ 에 도달하려면 반복 적용했을 때 모든 양의 특잇값을 1로 몰아가는 홀수차 다항식 $p$ 하나만 있으면 됩니다.

<!--en:daa8383c-->
**뉴턴–슐츠 반복(Newton–Schulz).** 고전적인 *뉴턴–슐츠 반복* $\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$ 는 모든 특잇값에 삼차 다항식 $p(\sigma)=\tfrac12(3\sigma-\sigma^3)$ 을 적용합니다. 고정점은 $0$ 과 $\pm1$ 입니다. $p(\sigma)-\sigma=\tfrac12\sigma(1-\sigma^2)\ge0$ 이고 $p$ 가 최댓값 $p(1)=1$ 에 도달하므로 $(0,1]$ 위에서 $p$ 는 결코 1을 넘어 치솟지 않으면서 모든 값을 위쪽으로 밀어 올립니다. 실제로 $p$ 는 열린 구간 $(0,\sqrt3)$ 전체를 $(0,1]$ 안으로 사상하므로 1의 이 *직접 인력 영역*(immediate basin) 안의 모든 시작 값은 1로 수렴하는 반면, 그보다 큰 시작 값은 불규칙하게 행동할 수 있습니다(:exref:`ex_mdl-svd-low-rank-newton-schulz-basin`). $\|\mathbf{M}\|_F\ge\sigma_1(\mathbf{M})$ 이므로 초기 행렬을 $\mathbf{X}_0=\mathbf{M}/\|\mathbf{M}\|_F$ 로 스케일링하면 모든 특잇값이 $(0,1]$ 안에서 출발함이 보장됩니다. 0인 특잇값은 $p(0)=0$ 에 의해 0으로 머물므로 랭크 부족 행렬 $\mathbf{M}$ 도 $\mathbf{U}_r\mathbf{V}_r^\top$ 로 깔끔하게 수렴합니다.

<!--en:9fbfab92-->
반복이 몇 번이나 필요할까요? 0 근처에서는 $p(\sigma)\approx\tfrac32\sigma$ 이므로 작은 특잇값 $s$ 는 스텝마다 $3/2$ 배씩 자라 크기 1 수준에 도달하는 데 약 $\log_{3/2}(1/s)$ 스텝이 걸립니다. 1 근처에서 전개하면 $p(1-e)=1-\tfrac32e^2+\tfrac12e^3$ 이어서 매 스텝 오차가 대략 제곱되어 크기 1 수준에서 약 네 스텝만 더 거치면 $10^{-6}$ 으로 줄어듭니다. 두 구간을 이어 붙이면 최소 정규화 특잇값 $s_{\min}=\sigma_{\min}(\mathbf{M})/\|\mathbf{M}\|_F$ 에 의해 결정되는 약 $\log_{3/2}(1/s_{\min})+4$ 스텝이 예측됩니다. 모멘텀을 대신하는 무작위 $6\times4$ 행렬에서 이 어림 추정을 시험해 봅시다.

<!--en:099bde0f-->
실제 스텝 수는 예측과 단 1회 이내로 일치하며, 반복 행렬은 전체 SVD로 구한 정확한 극인자에서 $10^{-5}$ 이내에 안착합니다. 무작위 추출마다 $s_{\min}$ 이 달라지므로 스텝 수도 함께 달라지며 거의 랭크 부족에 가까운 $\mathbf{M}$ 일수록 더 오래 걸립니다. 실제 Muon 구현에서는 1로의 정확한 수렴을 속도와 맞바꾸어 조율된 오차 다항식(quintic polynomial)으로 삼차식을 대체합니다(:numref:`subsec_muon-newton-schulz`).

<!--en:e28da1fa-->
### 스펙트럼 측정과 제어

<!--en:09391158-->
세 번째 질문은 선형 층이 입력을 최대 얼마나 늘릴 수 있느냐이며, 최대 특잇값이 곧바로 그 답을 줍니다. 더 넓게 보면 전체 특이 스펙트럼은 행렬이 진정으로 저랭크에 가까운지 여부를 알려 줍니다. 따라서 현대 훈련 레시피들은 전체 SVD 비용을 치르지 않고도 특잇값의 상한을 잡고 점검하며 근사합니다.

<!--en:87012e6f-->
**스펙트럼 정규화.** :eqref:`eq_mdl-sigma1-variational` 에 의해 선형 층 $\mathbf{x}\mapsto\mathbf{W}\mathbf{x}$ 는 $\|\mathbf{W}\mathbf{x}-\mathbf{W}\mathbf{x}'\|\le\sigma_1\|\mathbf{x}-\mathbf{x}'\|$ 를 만족하며 $\mathbf{x}-\mathbf{x}'$ 가 $\mathbf{v}_1$ 과 정렬될 때 등호가 성립합니다. 사상이 입력 차이를 최대 몇 배 증폭할 수 있는지를 제한하는 최소 상수를 *립시츠 상수*(Lipschitz constant)라 부르므로 여기서 립시츠 상수는 곧 $\sigma_1=\|\mathbf{W}\|_2$ 입니다. $\mathbf{W}$ 를 $\sigma_1$ 로 나누면 층의 최대 신축률이 1로 제한되는데, 이는 GAN 판별자 훈련을 안정화하는 기법입니다 :cite:`Miyato.Kataoka.Koyama.ea.2018`. 전체 SVD를 계산하는 대신 $\mathbf{W}^\top\mathbf{W}$ 위의 거듭제곱 반복(:numref:`subsec_mdl-power-iteration`)으로 $\sigma_1$ 을 추정합니다. 실제 구현에서는 매 반 스텝마다 정규화하면서 $\mathbf{u}\leftarrow\mathbf{W}\mathbf{v}$ 와 $\mathbf{v}\leftarrow\mathbf{W}^\top\mathbf{u}$ 를 번갈아 수행하며, 두 반 스텝이 합쳐 $\mathbf{W}^\top\mathbf{W}$ 곱셈 한 번을 이루고 $\|\mathbf{W}\mathbf{v}\|$ 가 $\sigma_1$ 의 추정치가 됩니다. 한 라운드마다 $\mathbf{v}$ 가 $\mathbf{v}_1$ 에 가까워지며 오차가 약 $(\sigma_2/\sigma_1)^2$ 배로 줄어듭니다. :citet:`Miyato.Kataoka.Koyama.ea.2018` 에서는 직전 훈련 스텝의 벡터에서 웜스타트(warm-start)하면 훈련 스텝당 단 한 라운드만으로도 충분함을 실험적으로 확인했습니다. (합성곱 층의 경우 커널을 2차원 행렬로 재형상화하면 합성곱 연산의 정확한 스펙트럼 노름은 아니지만 유용한 근사치를 얻습니다.)

<!--en:c7346e11-->
**스펙트럼 측정.** 앞서 계산한 LoRA의 0.39% 수치는 랭크 8이면 충분하다고 가정한 결과였습니다. 행렬이 진정으로 저랭크에 가까운지는 전적으로 특잇값이 얼마나 빨리 감쇠하느냐에 달려 있으므로 절단하기 전에 반드시 측정해 보아야 합니다. 아래 셀은 두 개의 $400\times500$ 행렬, 즉 아무 구조도 없는 무작위 가우시안 행렬과 평균 픽셀 값을 뺀 고양이 사진을 비교합니다.

<!--en:894bccc4-->
대조는 극명합니다. 가우시안 행렬의 특잇값들은 급격한 감소 없이 :numref:`subsec_mdl-eckart-young` 의 마르첸코–파스투르 구간 $[\sqrt n-\sqrt m,\sqrt n+\sqrt m]\approx[2.4,42.4]$ 에 걸쳐 퍼지므로, 에너지의 95%를 담으려면 400 중 약 270의 랭크가 필요해 저랭크 어댑터가 오히려 원래 행렬보다 *더 많은* 매개변수를 쓰게 됩니다. 반면 중심화된 사진은 랭크 8에서 이미 에너지의 95%에 도달하여 매개변수 4% 미만의 어댑터에 대응합니다. 두 행렬 모두 훈련된 신경망 가중치는 아니므로 양 극단을 예시할 뿐이며, LoRA에서 중요한 행렬은 작업별 업데이트 행렬이므로 그 스펙트럼 역시 가정하지 말고 직접 측정해야 합니다.

<!--en:7bff6add-->
**무작위화 SVD(Randomized SVD).** 행렬이 직접 분해하기에 너무 클 때 *무작위화 SVD* :cite:`Halko.Martinsson.Tropp.2011` 는 $\mathbf{A}$ 와의 행렬-벡터 곱 몇 번만으로 정확한 랭크-$k$ 근사를 계산합니다. 핵심 재료는 *치역 탐색기*(range finder)입니다. 열 개수가 $k$ 보다 약간 많은 무작위 가우시안 행렬 $\boldsymbol{\Omega}$ 를 $\mathbf{A}$ 에 곱하고, $\mathbf{A}\boldsymbol{\Omega}$ 의 열들을 정규직교화해 $\mathbf{Q}$ 를 만든 뒤, 훨씬 작은 행렬 $\mathbf{Q}^\top\mathbf{A}$ 의 SVD를 계산합니다. 특잇값이 감쇠하기만 하면 상위 특이 방향들이 $\mathbf{A}$ 열들의 모든 무작위 선형 결합을 지배하므로 $\mathbf{Q}$ 가 높은 확률로 그 방향들을 포착합니다. :exref:`ex_mdl-svd-low-rank-randomized-range-finder` 에서 느리게 감쇠하는 스펙트럼을 위한 거듭제곱 반복 보정과 함께 이 알고리즘을 구현하며, :numref:`sec_mdl-linear-algebra-further-reading` 에서 더 넓은 무작위 스케칭 맥락 속에 위치시킵니다.

<!--en:023afb51-->
끝으로 SVD의 세 가지 한계를 염두에 둡시다. 첫째, 전체 SVD는 $O(mn\min(m,n))$ 연산(단일 $4096\times4096$ 가중치 행렬 하나에 약 $4096^3\approx7\times10^{10}$ 회)이 들며, 바로 이 때문에 뉴턴–슐츠나 무작위 치역 탐색기 같은 실용 알고리즘들은 오직 행렬 곱셈에만 의존합니다. 둘째, 방금 가우시안 행렬이 보여 주었듯 저랭크성은 데이터의 성질이지 거저 주어지는 보장이 결코 아닙니다. 셋째, SVD는 오직 *선형* 구조만 포착합니다. 평면의 원 위에 놓인 점들은 원 자체가 본질적으로 1차원 곡선임에도 랭크-2 데이터 행렬을 이룹니다. 휘어진 함수와 비선형 구조를 이해하려면 도함수가 필요하며, 바로 다음 장에서 그 주제를 다룹니다.

<!--en:30ac03ff-->
## 요약

<!--en:4eca3bac-->
형상에 관계없이 모든 실수 행렬 $\mathbf{A}$ 는 정규직교 입력 기저 $\{\mathbf{v}_i\}$ 와 정규직교 출력 기저 $\{\mathbf{u}_i\}$ 를 가지며, 두 기저 사이에서 음이 아닌 단순 신축 목록 $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$($\sigma_1\ge\sigma_2\ge\cdots\ge0$)로 작용합니다. 이 분해는 그람 행렬 $\mathbf{A}^\top\mathbf{A}$ 에 스펙트럼 정리를 적용해 $\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$ 로 얻어집니다.

<!--en:4d7b1626-->
정렬된 이 단 하나의 특잇값 목록으로부터 다섯 가지 핵심 양이 한꺼번에 도출됩니다. 랭크(양수인 $\sigma_i$ 의 개수), 스펙트럼 노름과 프로베니우스 노름($\|\mathbf{A}\|_2=\sigma_1$ 과 $\|\mathbf{A}\|_F^2=\sum_i\sigma_i^2$), 절단된 SVD $\mathbf{A}_k$ 가 주는 최적 랭크-$k$ 근사(중심화된 데이터에서는 주성분 분석이 되는 에카르트–영 정리), 최소 노름 최소제곱 해를 반환하는 무어–펜로즈 유사역행렬 $\mathbf{A}^{+}$, 그리고 상대 오차 증폭을 상한 짓는 조건수 $\kappa=\sigma_1/\sigma_r$ 입니다. 딥러닝에서는 똑같은 특이 스펙트럼이 저랭크 미세 조정 어댑터의 크기를 정하고, Muon이 사용하는 극인자를 정의하며, 스펙트럼 정규화가 제어하는 립시츠 상수를 제공합니다.

<!--en:2294243a-->
## 연습 문제

<!--en:632be335-->
1. **노름과 최대 신축률.** 본문에서는 스펙트럼 정리로부터 :eqref:`eq_mdl-sigma1-variational` 의 등식을 얻었지만, 최대 신축률만으로도 독자적으로 SVD를 구축할 수 있습니다.
    1. $\sigma_1=\max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\|$ 라 두고 $\sigma_1>0$ 이라 가정한 뒤 스펙트럼 정리 없이 SVD를 구성하십시오. (i) 어떤 단위 벡터 $\mathbf{v}_1$ 에서 최댓값이 달성됨을 보이고 $\mathbf{u}_1=\mathbf{A}\mathbf{v}_1/\sigma_1$ 로 놓으십시오. (ii) 단위 벡터 $\mathbf{w}\perp\mathbf{v}_1$ 에 대해 함수 $t\mapsto\|\mathbf{A}(\mathbf{v}_1+t\mathbf{w})\|^2/(1+t^2)$ 이 $t=0$ 에서 최댓값을 가지므로 그곳에서의 도함수가 0이 됨을 이용해 $\mathbf{u}_1^\top\mathbf{A}\mathbf{w}=0$, 즉 $\mathbf{A}$ 가 $\mathbf{v}_1^\perp$ 를 $\mathbf{u}_1^\perp$ 안으로 사상함을 유도하십시오. (iii) $\mathbf{v}_1^\perp$ 로 제한된 $\mathbf{A}$ 에 귀납적으로 반복하십시오. 단위 구면의 컴팩트성(compactness)은 어느 단계에서 쓰였습니까?
    1. $r = \operatorname{rank}\mathbf{A}$ 일 때 $\|\mathbf{A}\|_2 \le \|\mathbf{A}\|_F \le \sqrt{r}\,\|\mathbf{A}\|_2$ 임을 보이고, 양쪽 등호를 각각 달성하는 행렬들을 찾으십시오.
    1. 비율 $\|\mathbf{A}\|_F^2/\|\mathbf{A}\|_2^2$ 을 $\mathbf{A}$ 의 *안정적 랭크*(stable rank)라 부르며, (b)에 의해 1과 $\operatorname{rank}\mathbf{A}$ 사이에 놓입니다. 감쇠하는 스펙트럼 $\sigma_i=e^{-i/12}$($i=0,\ldots,255$, 등비급수)에 대해 닫힌 형태로 안정적 랭크를 계산하고 이 스펙트럼 에너지의 95%를 담는 데 랭크 18이 필요함을 보이십시오. 이어서 $\|\mathbf{G}\|_F^2\approx mn$ 과 $\sigma_1\approx\sqrt m+\sqrt n$ 을 사용해 :numref:`subsec_mdl-spectrum-control` 의 $400\times500$ 가우시안 행렬의 안정적 랭크를 추정한 뒤 에너지의 95%를 담는 약 270의 랭크와 비교하십시오. 왜 안정적 랭크는 실제 랭크보다 훨씬 작을 수 있습니까?
   :exlabel:`ex_mdl-svd-low-rank-norms-singular-values`

<!--en:acf48602-->
1. **바일 섭동 상한.** 예를 들어 랭크-$k$ LoRA 업데이트 $\mathbf{B}\mathbf{A}$(원 논문의 문자 표기) 같은 업데이트 $\boldsymbol{\Delta}$ 는 가중치 행렬 $\mathbf{W}$ 의 특잇값들을 변화시킵니다. :numref:`subsec_mdl-eckart-young` 에서 증명한 바일 부등식(:eqref:`eq_mdl-weyl-singular`)이 그 이동 폭을 제한합니다.
    1. :eqref:`eq_mdl-weyl-singular` 에 $j = 1$ 을 대입하고 양방향으로 적용하여 모든 $i$ 에서 $|\sigma_i(\mathbf{W}+\boldsymbol{\Delta})-\sigma_i(\mathbf{W})|\le\sigma_1(\boldsymbol{\Delta})$ 를 유도하십시오.
    1. $\mathbf{W} = \operatorname{diag}(1, 2)$ 이고 $\boldsymbol{\Delta} = 0.1\,\mathbf{1}\mathbf{1}^\top$ 일 때 $\mathbf{W}+\boldsymbol{\Delta}$ 의 특잇값들을 계산하고 각 변화량을 $\sigma_1(\boldsymbol{\Delta})$ 와 비교하십시오.
    1. 이제 $\operatorname{rank}\boldsymbol{\Delta}\le k$ 라 합시다. :numref:`subsec_mdl-eckart-young` 의 프로베니우스 노름 증명은 랭크가 최대 $k$ 인 행렬에 $j = k+1$ 로 :eqref:`eq_mdl-weyl-singular` 의 부등식을 적용했습니다. $\boldsymbol{\Delta}$ 에 같은 단계를 적용하여 깍지 끼기 부등식(interlacing inequalities) $\sigma_{i+k}(\mathbf{W})\le\sigma_i(\mathbf{W}+\boldsymbol{\Delta})$ 및 $\sigma_{i+k}(\mathbf{W}+\boldsymbol{\Delta})\le\sigma_i(\mathbf{W})$ 를 얻으십시오. 이를 사용해 $\mathbf{W}+\boldsymbol{\Delta}$ 와 $\mathbf{W}$ 의 랭크 차이가 최대 $k$ 이며, $\sigma_1(\boldsymbol{\Delta})$ 가 아무리 크더라도 $\mathbf{W}+\boldsymbol{\Delta}$ 의 특잇값 중 최대 $k$ 개만이 $\sigma_1(\mathbf{W})$ 를 초과할 수 있음을 보이십시오. 왜 (a)의 상한만으로는 이 결론들을 얻을 수 없습니까?
   :exlabel:`ex_mdl-svd-low-rank-weyl-perturbation`

<!--en:e054d0e4-->
1. [code] **PCA에서의 중심화와 Fashion-MNIST.** :numref:`subsec_mdl-pca` 의 주성분 분석에서처럼 $\mathbf{X}\in\mathbb{R}^{n\times d}$ 의 행들이 평균 행 $\bar{\mathbf{x}}$ 와 공분산 $\mathbf{C}$ 를 갖는 데이터 점들이라 합시다.
    1. $\tfrac1n\mathbf{X}^\top\mathbf{X} = \mathbf{C}+\bar{\mathbf{x}}\bar{\mathbf{x}}^\top$ 임을 보이십시오.
    1. :numref:`subsec_mdl-pca` 에서와 같은 점 구름($\pi/5$ 회전된 축을 따라 표준 편차가 3과 0.8인 점 300개)을 생성하고 $c\in\{0, 1, 3, 10, 30\}$ 에 대해 모든 점을 $c\,(1,-1)/\sqrt2$ 만큼 이동시키십시오. 각 $c$ 에 대해 *중심화하지 않은* 데이터의 최상위 오른쪽 특이 벡터, 주축 $(\cos\frac\pi5, \sin\frac\pi5)$ 와의 각도, 그리고 비율 $\sigma_1^2/\sum_i\sigma_i^2$ 을 계산하십시오.
    1. (a)와 $\mathbf{C}$ 의 고윳값들을 이용해 최상위 특이 벡터가 주축에서 평균 방향으로 돌아서기 시작하는 오프셋 크기를 예측하십시오.
    1. 다시 (a)를 이용해 큰 $c$ 에서의 비율 $\sigma_1^2/\sum_i\sigma_i^2$ 을 근사하고 $c\to\infty$ 일 때의 극한을 구하십시오. $c = 10$ 에서 이 비율은 중심화된 데이터의 설명 분산 비율과 비슷하게 나옵니다. 이 일치는 데이터의 성질을 반영한 것입니까, 아니면 선택한 오프셋 때문입니까?
    1. :numref:`sec_mdl-geometry-linear-algebraic-ops` 에서처럼 `d2l.FashionMNIST`를 통해 티셔츠와 바지의 Fashion-MNIST 테스트 이미지를 불러와 길이 784의 벡터로 평탄화하고 중심화한 뒤 상위 두 오른쪽 특이 벡터를 계산하십시오. 처음 두 주성분이 이루는 평면에 두 클래스를 플롯하고, 이 두 방향이 분산의 몇 퍼센트를 담는지 구하십시오. $\mathbf{v}_1$ 과 클래스 평균 차이 $\bar{\mathbf{x}}_{\text{trouser}}-\bar{\mathbf{x}}_{\text{t-shirt}}$ 사이의 각도를 계산하고 왜 두 방향이 가깝지만 완전히 같지는 않은지 설명하십시오. 마지막으로 티셔츠 이미지 한 장을 처음 5개, 20개, 50개 주성분으로 각각 재구성하고 상대 오차를 보고하십시오.
   :exlabel:`ex_mdl-svd-low-rank-centering-pca`

<!--en:81a78a47-->
1. [code] **무정칙화 극한과 경사 하강법.** 과매개변수화된(overparameterized) 선형 모델은 방정식보다 매개변수가 더 많으므로 최소제곱법이 무수히 많은 최소화점을 가집니다. (a)는 모든 형상과 랭크에서 성립하며, (b)와 (c)는 $m < n$ 인 $\mathbf{A}\in\mathbb{R}^{m\times n}$ 을 다룹니다.
    1. 필터 공식(:eqref:`eq_mdl-ridge-filter`)을 사용해 임의의 형상과 랭크를 갖는 행렬 $\mathbf{A}$ 에 대해 $\lambda\to0^{+}$ 일 때 $(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\to\mathbf{A}^{+}$ 임을 보이십시오. $m<n$ 일 때 왜 $(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$ 는 존재하지 않습니까?
    1. 스텝 크기가 $0 < \eta < 2/\sigma_1^2$ 인 $\tfrac12\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$ 위의 경사 하강법은 $\mathbf{x}_{t+1} = \mathbf{x}_t-\eta\,\mathbf{A}^\top(\mathbf{A}\mathbf{x}_t-\mathbf{b})$ 로 갱신합니다. $\mathbf{x}_t-\mathbf{x}_0$ 이 항상 $\mathbf{A}$ 의 행공간 안에 머물며 $\mathbf{x}_t$ 가 $\mathbf{A}^{+}\mathbf{b}+(\mathbf{I}-\mathbf{A}^{+}\mathbf{A})\mathbf{x}_0$ 으로 수렴함을 보이십시오. 초기화 $\mathbf{x}_0 = \mathbf{0}$ 은 어느 해를 선택합니까?
    1. $20\times50$ 가우시안 행렬 $\mathbf{A}$ 와 가우시안 벡터 $\mathbf{b}$ 에 대해 (a)와 (b)를 검증하십시오. $\mathbf{x}_0 = \mathbf{0}$ 과 무작위 $\mathbf{x}_0$ 에서 각각 경사 하강법을 실행하고 두 수렴 극한 및 그 노름을 $\mathbf{A}^{+}\mathbf{b}$ 와 비교하십시오.
   :exlabel:`ex_mdl-svd-low-rank-ridgeless-gradient-descent`

<!--en:e3255a09-->
1. [code] **뉴턴–슐츠 수렴 영역.** :numref:`subsec_mdl-orthogonalized-updates` 의 뉴턴–슐츠 반복 $\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$ 는 $\mathbf{X} = \mathbf{M}/\|\mathbf{M}\|_F$ 에서 출발합니다.
    1. $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 를 얇은 SVD라 합시다. :eqref:`eq_mdl-odd-polynomial` 의 결과를 쓰지 않고 직접 한 스텝 결과가 모든 대각 원소에 $p(\sigma) = \tfrac12(3\sigma-\sigma^3)$ 을 적용한 $\mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top$ 가 됨을 보이십시오.
    1. $(0,\sqrt3)$ 이 1의 직접 인력 영역임을 보이십시오. 즉 $p$ 가 이 구간을 $(0, 1]$ 안으로 사상하며 모든 $\sigma_0\in(0,\sqrt3)$ 에서 반복값 $p(p(\cdots p(\sigma_0)))$ 가 1로 수렴함을 증명하십시오. 또한 $\sqrt3$ 너머의 일부 시작 값도 1에 도달하는 반면($2.15$ 를 시험해 보십시오) 그렇지 않은 값도 있음을 보이십시오(2를 시험해 보십시오). $p(1-e)$ 를 $e$ 의 거듭제곱으로 전개하여 거리가 작아진 뒤에는 1까지의 거리가 얼마나 빨리 줄어드는지 구하십시오.
    1. $6\times4$ 가우시안 행렬 $\mathbf{M}$ 에 대해 $c = \|\mathbf{M}\|_F$ 및 $c = \sigma_1(\mathbf{M})$ 으로 나눈 $\mathbf{M}/c$ 에서 출발할 때 $\|\mathbf{X}-\mathbf{U}\mathbf{V}^\top\|_F < 10^{-6}$ 에 도달하기까지의 스텝 수를 세고, 스케일링 후 최소 특잇값 $s_{\min}$ 에 대한 $\log_{3/2}(1/s_{\min})+4$ 와 비교하십시오. $\sigma_1(\mathbf{M})$ 으로 나누면 스텝을 하나 아낄 수 있는데도 Muon은 왜 $\|\mathbf{M}\|_F$ 로 나눕니까?
    1. $c = \sigma_1(\mathbf{M})/2$ 및 $c = \sigma_1(\mathbf{M})/2.5$ 로 나눈 $\mathbf{M}/c$ 에서 반복을 시작하면 각각 어디로 수렴합니까? (b)의 다항식 $p$ 로 두 결과를 설명하십시오.
   :exlabel:`ex_mdl-svd-low-rank-newton-schulz-basin`

<!--en:62944835-->
1. [code] **극인자와 프로크루스테스 문제.** ● 극분해(:eqref:`eq_mdl-polar`)는 정사각 행렬을 직교 행렬 $\mathbf{Q}$ 와 대칭 양의 준정부호 행렬 $\mathbf{P}$ 의 곱 $\mathbf{A} = \mathbf{Q}\mathbf{P}$ 로 씁니다.
    1. $\mathbf{P} = (\mathbf{A}^\top\mathbf{A})^{1/2}$ 가 $\mathbf{A}$ 에 의해 유일하게 결정되며, $\mathbf{A}$ 가 가역일 때는 $\mathbf{Q}$ 도 $\mathbf{A}$ 에 의해 유일하게 결정됨을 보이십시오. 또한 $\operatorname{diag}(1, 0)$ 의 서로 다른 두 극분해를 제시하십시오.
    1. 직교 행렬 $\mathbf{R}$ 위에서 $\operatorname{tr}(\mathbf{R}^\top\mathbf{A})$ 를 최대화하는 문제로 환원하여 $\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$ 가 프로베니우스 노름에서 $\mathbf{A}$ 에 가장 가까운 직교 행렬임을 증명하십시오.
    1. 회전만큼 차이 나는 두 임베딩 공간은 짝지어진 점들 $\mathbf{X},\mathbf{Y}\in\mathbb{R}^{d\times N}$ 에 대해 직교 행렬 $\mathbf{R}$ 위에서 $\|\mathbf{R}\mathbf{X}-\mathbf{Y}\|_F$ 를 최소화하여 정렬할 수 있습니다. (b)를 사용해 그 최소화점이 $\mathbf{Y}\mathbf{X}^\top$ 의 극인자임을 보이십시오. $d = 50$, $N = 1000$, 무작위 직교 행렬 $\mathbf{R}$(가우시안 행렬 QR 분해의 $\mathbf{Q}$ 인자), 가우시안 $\mathbf{X}$, 그리고 $s\in\{0, 0.1, 1, 3\}$ 에 대해 독립 동일 분포 $\mathcal{N}(0, s^2)$ 원소를 갖는 $\mathbf{E}$ 를 더한 $\mathbf{Y} = \mathbf{R}\mathbf{X}+\mathbf{E}$ 로 이를 시험하고, 비제약 최소제곱 추정치 $\mathbf{Y}\mathbf{X}^{+}$ 와 $\|\hat{\mathbf{R}}-\mathbf{R}\|_F/\sqrt d$ 를 비교하십시오.
   :exlabel:`ex_mdl-svd-low-rank-polar-procrustes`

<!--en:e4bbc2a2-->
1. [code] **무작위 치역 탐색기.** ● :numref:`subsec_mdl-spectrum-control` 의 무작위화 SVD는 $\mathbf{A}$ 에 가우시안 행렬 $\boldsymbol\Omega\in\mathbb{R}^{n\times(k+p)}$ 를 곱하고 $\mathbf{Y} = \mathbf{A}\boldsymbol\Omega$ 를 정규직교화해 $\mathbf{Q}$ 로 만든 뒤 $\mathbf{Q}^\top\mathbf{A}$ 의 SVD를 랭크 $k$ 로 절단합니다.
    1. 이를 구현하십시오. 무작위 정규직교 행렬 $\mathbf{U}$ 와 $\mathbf{V}$ 를 사용해 빠른 감쇠 $\sigma_i = e^{-i/5}$ 와 느린 감쇠 $\sigma_i = 1/i$ 두 경우에 대해 $\mathbf{A}\in\mathbb{R}^{1000\times500}$ 을 $\mathbf{U}\operatorname{diag}(\sigma_1,\ldots,\sigma_{500})\mathbf{V}^\top$ 로 생성하십시오. $k = 20$, $p\in\{0, 5, 10\}$ 에서 랭크-$k$ 결과의 스펙트럼 노름 오차를 :eqref:`eq_mdl-eckart-young` 의 최솟값인 $\sigma_{k+1}$ 로 나누고 $\boldsymbol\Omega$ 추출 10회에 대해 평균을 구하십시오. 왜 한 스펙트럼에서는 초과 샘플링(oversampling)만으로 충분한데 다른 스펙트럼에서는 그렇지 않습니까?
    1. $q\in\{1, 2\}$ 에 대해 $\mathbf{Y}$ 를 $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}\boldsymbol\Omega$ 로 바꾸어 실행하십시오. 각 스펙트럼에서 오차 비율이 어떻게 달라집니까? $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}$ 의 특잇값들로 $q$ 의 효과를 설명하고, 각 변형이 $\mathbf{A}$ 또는 $\mathbf{A}^\top$ 와의 곱셈을 몇 번 수행하는지 세십시오.
   :exlabel:`ex_mdl-svd-low-rank-randomized-range-finder`

<!--en:0cd07d81-->
1. [code] **최적 경성 임곗값.** ●● :citet:`Gavish.Donoho.2014` 의 임곗값 $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}$ 는 단일 신호 성분의 거동에서 도출됩니다. 단위 벡터 $\mathbf{u},\mathbf{v}$, $\theta > 0$, 그리고 독립 동일 분포 가우시안 원소 $\mathcal{N}(0, \sigma_{\text{noise}}^2)$ 을 갖는 $\mathbf{N}$ 에 대해 $n\times n$ 행렬 $\mathbf{A} = \theta\,\mathbf{u}\mathbf{v}^\top+\mathbf{N}$ 을 생각합시다. $x = \theta/(\sqrt n\,\sigma_{\text{noise}})$ 라 쓰고 $\mathbf{u}^\top\hat{\mathbf{u}}\ge0$ 이 되도록 부호를 택한 $\mathbf{A}$ 의 최상위 특이 삼중쌍을 $(\sigma_1, \hat{\mathbf{u}}, \hat{\mathbf{v}})$ 라 합시다. $n\to\infty$ 일 때 :citet:`Benaych-Georges.Nadakuditi.2012` 에서는 $x\le1$ 이면 $\sigma_1$ 이 벌크 상단 경계선 $2\sqrt n\,\sigma_{\text{noise}}$ 로 수렴하고 특이 벡터들이 $\mathbf{u}$ 및 $\mathbf{v}$ 와 직교하게 되는 반면, $x > 1$ 이면 다음이 성립함을 보였습니다:

   $$\frac{\sigma_1}{\sqrt n\,\sigma_{\text{noise}}}\to x+\frac1x,\qquad
   (\mathbf{u}^\top\hat{\mathbf{u}})^2\to1-\frac1{x^2},\qquad
   (\mathbf{v}^\top\hat{\mathbf{v}})^2\to1-\frac1{x^2}.$$

   $x = 1$ 에서의 상전이는 :numref:`sec_mdl-eigendecompositions` 의 :exref:`ex_mdl-eigendecomposition-spiked-covariance` 에서 본 $\beta = \sqrt c$ 고윳값 상전이의 특잇값 대응물입니다.

    1. 신호 $\theta\,\mathbf{u}\mathbf{v}^\top$ 에 대한 두 추정치로 랭크-1 절단 $\sigma_1\hat{\mathbf{u}}\hat{\mathbf{v}}^\top$ 와 영행렬을 비교합시다. 각각의 제곱 프로베니우스 오차를 $\theta$, $\sigma_1$, $\mathbf{u}^\top\hat{\mathbf{u}}$, $\mathbf{v}^\top\hat{\mathbf{v}}$ 로 표현하십시오.
    1. 위 극한들을 사용해 절단 추정치가 더 작은 점근 오차를 갖는 조건이 정확히 $x > \sqrt3$ 일 때이며, $x = \sqrt3$ 에서의 특잇값이 $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}$ 임을 보이십시오. 특잇값이 잡음 경계선 위로 솟아올랐음에도 버려야 하는 신호 세기 구간은 어디입니까?
    1. $n = 500$, $\sigma_{\text{noise}} = 1/\sqrt n$ 에서 $x\in\{0.5, 1.2, 1.5, \sqrt3, 2, 3\}$ 마다 각 10회씩 추출해 (a)와 (b)를 검증하십시오. $\sigma_1$, 제곱 코사인들, 두 추정 오차를 이론적 극한값과 비교하십시오.
   :exlabel:`ex_mdl-svd-low-rank-optimal-hard-threshold`

<!--en:a4371b20-->
[토론](https://d2l.discourse.group/t/36826)

<!--en:534fc39e-->
특잇값 분해와 저랭크 근사<br>**두 정규직교 기저 · 네 가지 기본 부분 공간 · 에카르트–영과 PCA · 유사역행렬과 조건수 · LoRA와 Muon**

<!--en:6349d81d-->
::: {.slide title="딥러닝에 단일 기저만으로는 부족한 이유"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:c1455a7b-->
- **직사각 층과 데이터 표:** 가중치 행렬 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 과 데이터 표 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 는 정사각 행렬이 아니므로 고윳값이 존재하지 않는다.

<!--en:6cda47d3-->
- **두 개의 정규직교 기저 ($\mathbf{V}$ 와 $\mathbf{U}$):** 입력 기저 $\mathbf{V}$ 와 출력 기저 $\mathbf{U}$ 를 짝지으면 *모든* 행렬이 음이 아닌 신축 $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$ 들로 바뀐다.

<!--en:e9c0303f-->
- **저랭크 압축:** $400 \times 500$ 고양이 사진에서 $k = 20$ 개의 랭크-1 조각만 유지하면 $9\%$ 저장 용량으로 $8\%$ 상대 오차를 달성한다.

<!--en:5b7ae00f-->
::: {.slide title="SVD: 회전하고, 축을 따라 늘리고, 다시 회전하기"}

<!--en:c638361f-->
[분해 공식]{.kicker}

<!--en:5c02b670-->
- **정리 ($\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$):** 모든 실수 $m \times n$ 행렬은 직교 행렬 $\mathbf{U} \in \mathbb{R}^{m \times m}$(왼쪽 특이 벡터 $\mathbf{u}_i$), $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$ 인 대각 행렬 $\boldsymbol{\Sigma} \in \mathbb{R}^{m \times n}$, 직교 행렬 $\mathbf{V} \in \mathbb{R}^{n \times n}$(오른쪽 특이 벡터 $\mathbf{v}_i$)로 분해된다.

<!--en:ef55f139-->
- **방향별 작용 ($\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$):** $\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top\mathbf{x}$ 를 오른쪽에서 왼쪽으로 읽으면 입력 틀 $\{\mathbf{v}_i\}$ 를 좌표축으로 회전시키고($\mathbf{V}^\top$), $i$ 축을 $\sigma_i$ 배 늘린 뒤($\boldsymbol{\Sigma}$), 출력 틀 $\{\mathbf{u}_i\}$ 로 회전시킨다($\mathbf{U}$).

<!--en:2721299c-->
::: {.slide title="전체, 얇은, 컴팩트, 다이애드 형태의 SVD"}

<!--en:c5c8a7c2-->
[SVD 표현 형태]{.kicker}

<!--en:0279e1f4-->
- **전체 대 얇은 SVD:** 전체 SVD는 정사각 직교 행렬 $\mathbf{U}_{m\times m}, \mathbf{V}_{n\times n}$ 을 유지하고, 얇은 SVD는 $p = \min(m, n)$ 개의 열만 유지한다(`full_matrices=False`).

<!--en:a8c3cac7-->
- **컴팩트 SVD ($r = \operatorname{rank}\mathbf{A}$):** 양의 신축률 $\sigma_1 \ge \cdots \ge \sigma_r > 0$ 만 유지한다.

<!--en:fb35f186-->
- **다이애드 합:** $\mathbf{A} = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ 는 랭크-1 외적들을 가장 무거운 항부터 가벼운 항 순서로 정렬한다.

<!--en:33106fe2-->
::: {.slide title="존재성 증명: AᵀA에 적용한 스펙트럼 정리"}

<!--en:04d85825-->
[SVD가 항상 존재하는 이유]{.kicker}

<!--en:1fbc43da-->
- **1. 양의 준정부호 그람 행렬 $\mathbf{A}^\top\mathbf{A}$ 대각화:** 정규직교 고유벡터 $\mathbf{v}_1, \ldots, \mathbf{v}_n$ 은 고윳값 $\lambda_1 \ge \cdots \ge \lambda_n \ge 0$ 을 가진다.

<!--en:0a5b5b14-->
- **2. 순방향 사상 ($\sigma_i = \sqrt{\lambda_i}$):** $i \le r$ 에서는 $\mathbf{u}_i = \mathbf{A}\mathbf{v}_i/\sigma_i$ 로 놓고, $i > r$ 에서는 $\|\mathbf{A}\mathbf{v}_i\|^2 = 0 \implies \mathbf{A}\mathbf{v}_i = \mathbf{0}$ 이다.

<!--en:3ebde1a3-->
- **3. 자동 정규직교성:** $\mathbf{u}_i^\top\mathbf{u}_j = \frac{\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_j}{\sigma_i\sigma_j} = \delta_{ij}$.

<!--en:ac5ce1c0-->
::: {.slide title="계산 예제: 결함 전단 행렬 T의 SVD"}

<!--en:3edeee5b-->
[수계산 및 수치 SVD]{.kicker}

<!--en:1d57f2ef-->
- **황금비 신축률:** $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 에서 $\mathbf{T}^\top\mathbf{T} = \left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)$ 은 $\operatorname{tr} = 3, \det = 1$ 이고 $\varphi = (1+\sqrt{5})/2 \approx 1.618$ 에 대해 고윳값 $\lambda = (3 \pm \sqrt{5})/2 = \varphi^2, \varphi^{-2}$ 를 주어 $\sigma_1 = \varphi \approx 1.618$, $\sigma_2 = 1/\varphi \approx 0.618$ 이 된다.

<!--en:ae7a0261-->
- **입력 및 출력 각도:** $(\mathbf{T}^\top\mathbf{T} - \varphi^2\mathbf{I})\mathbf{v}_1 = \mathbf{0}$ 을 풀면 $58.3^\circ$ 의 $\mathbf{v}_1 \propto (1, \varphi)$ 와 $31.7^\circ$ 의 $\mathbf{u}_1 = \mathbf{T}\mathbf{v}_1/\varphi \propto (\varphi, 1)$ 을 얻어 $\mathbf{T} = \mathbf{R}_{31.7^\circ}\operatorname{diag}(\varphi, 1/\varphi)\mathbf{R}_{58.3^\circ}^\top$ 가 된다:

<!--en:23abfc76-->
::: {.slide title="계산 예제: 결함 전단 행렬 T의 SVD (계속)"}

<!--en:3edeee5b-2-->
[수계산 및 수치 SVD]{.kicker}

<!--en:5f55c37e-->
::: {.slide title="코드로 AᵀA에서 직사각 행렬의 SVD 구성하기"}

<!--en:3edeee5b-3-->
[수계산 및 수치 SVD]{.kicker}

<!--en:d138db82-->
$3 \times 2$ 행렬($\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}10&6\\6&14\end{smallmatrix}\right)$, $\lambda = 12 \pm \sqrt{40}$)에 증명 레시피를 적용하면 동시 부호 반전 $(\mathbf{u}_i, \mathbf{v}_i) \mapsto (-\mathbf{u}_i, -\mathbf{v}_i)$ 범위 내에서 `np.linalg.svd`를 그대로 재현한다:

<!--en:43def4c0-->
**라이브러리가 골룹–카한 이중대각화를 쓰는 이유:** $\mathbf{A}^\top\mathbf{A}$ 는 존재성을 증명해 주지만, 부동 소수점에서 $\mathbf{A}^\top\mathbf{A}$ 를 직접 만들면 조건수가 $\kappa(\mathbf{A})^2$ 으로 커져 작은 특잇값들이 지워진다. 실무용 SVD 솔버는 $\mathbf{A}$ 에 직접 직교 변환을 적용한다.

<!--en:6786d638-->
::: {.slide title="최대 신축률, 노름, 고윳값과의 연결"}

<!--en:1d0451bf-->
[특잇값 대 고윳값]{.kicker}

<!--en:895624a0-->
- **특잇값으로 표현한 노름:** $\|\mathbf{A}\|_2 = \max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\| = \sigma_1$($\mathbf{v}_1$ 에서 달성) 및 $\|\mathbf{A}\|_F^2 = \sum_{i=1}^r \sigma_i^2$.

<!--en:87b68b3b-->
- **특잇값 $\neq$ 고윳값 절댓값:** 관통 예제 행렬 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 은 $|\lambda_{1,2}| = \sqrt{5} \approx 2.236$ 이지만 $\sigma_1 \approx 3.618, \sigma_2 \approx 1.382$ 이다.

<!--en:8800d6ef-->
- **부피 항등식:** $|\det\mathbf{A}| = \prod_i \sigma_i = \prod_i |\lambda_i| = 5$.

<!--en:e5633e34-->
::: {.slide title="SVD에서 읽어 내는 네 가지 기본 부분 공간"}

<!--en:8d124865-->
[부분 공간 기하학]{.kicker}

<!--en:e24b019b-->
- **정확한 랭크 ($r = \#\{\sigma_i > 0\}$):** 직교 행렬은 차원을 보존하므로 $\operatorname{rank}\mathbf{A} = \operatorname{rank}\boldsymbol{\Sigma} = r$ 이다.

<!--en:65b49f33-->
- **네 부분 공간 모두의 정규직교 기저:**
  - *행공간* $\operatorname{col}(\mathbf{A}^\top) = \operatorname{span}\{\mathbf{v}_1, \ldots, \mathbf{v}_r\} \subseteq \mathbb{R}^n$
  - *영공간* $\ker(\mathbf{A}) = \operatorname{span}\{\mathbf{v}_{r+1}, \ldots, \mathbf{v}_n\} \subseteq \mathbb{R}^n$
  - *열공간* $\operatorname{col}(\mathbf{A}) = \operatorname{span}\{\mathbf{u}_1, \ldots, \mathbf{u}_r\} \subseteq \mathbb{R}^m$
  - *왼쪽 영공간* $\ker(\mathbf{A}^\top) = \operatorname{span}\{\mathbf{u}_{r+1}, \ldots, \mathbf{u}_m\} \subseteq \mathbb{R}^m$

<!--en:bcdaf05a-->
- **행공간 위의 전단사 대응:** $\mathbf{A}$ 는 $\mathbf{v}_i \mapsto \sigma_i\mathbf{u}_i$ ($i \le r$)를 일대일로 사상하고 $\ker\mathbf{A}$ 를 0으로 붕괴시킨다.

<!--en:ab12972a-->
::: {.slide title="수치적 랭크와 부동 소수점 임계 처리"}

<!--en:af221f3a-->
[실전 부분 공간 기하학]{.kicker}

<!--en:32f43893-->
- **정확한 0은 믿을 수 없다:** 반올림 오차는 특잇값을 최대 $\|\mathbf{E}\|_2 \sim \epsilon_{\text{mach}}\sigma_1$ 만큼 섭동시키므로(바일 부등식), 수학적인 0은 대개 $10^{-15}\sigma_1$ 부근의 미세한 양수로 나오고 가끔만 정확한 $0$ 이 된다.

<!--en:bafa107f-->
- **표준 랭크 허용 오차:** `np.linalg.matrix_rank`는 $\text{tol} = \sigma_1 \max(m, n)\,\epsilon_{\text{mach}}$ 을 초과하는 특잇값의 개수를 센다:

<!--en:0de1e335-->
::: {.slide title="절단된 SVD와 에카르트–영 정리"}

<!--en:b543f5a2-->
[최적 저랭크 근사]{.kicker}

<!--en:ffd7cb7c-->
- **랭크-$k$ 절단된 SVD:** $\mathbf{A}_k = \sum_{i=1}^k \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ 는 $mn$ 개 대신 $k(m + n + 1)$ 개의 숫자만 저장한다.

<!--en:2abd922f-->
- **에카르트–영–미르스키 정리:** $\mathbf{A}_k$ 는 스펙트럼 노름($\sigma_{k+1}$)과 프로베니우스 노름($\sqrt{\sum_{i>k}\sigma_i^2}$) 모두에서 $\operatorname{rank}\mathbf{B} \le k$ 인 모든 행렬 중 $\|\mathbf{A} - \mathbf{B}\|$ 를 최소화한다.

<!--en:ff4cebcb-->
- **유일성:** $\sigma_k > \sigma_{k+1}$ 일 때마다 프로베니우스 노름에서 유일하다.

<!--en:08e958b3-->
::: {.slide title="부분 공간 교집합을 이용한 에카르트–영 증명"}

<!--en:446a2f57-->
[에카르트–영 증명]{.kicker}

<!--en:1c08f8b4-->
- **차원 계산 ($\dim\mathcal{K} + \dim\mathcal{V} > n$):** $\operatorname{rank}\mathbf{B} \le k$ 인 모든 경쟁 행렬 $\mathbf{B}$ 는 차원이 최소 $n - k$ 인 영공간 $\mathcal{K} = \ker\mathbf{B}$ 를 갖는 반면, $\mathcal{V} = \operatorname{span}\{\mathbf{v}_1, \ldots, \mathbf{v}_{k+1}\}$ 의 차원은 $k + 1$ 이다.

<!--en:8aa8500f-->
- **비자명 교집합:** $(n - k) + (k + 1) = n + 1 > n$ 이므로 $\mathcal{K} \cap \mathcal{V}$ 안에는 $\mathbf{B}\mathbf{x} = \mathbf{0}$ 인 단위 벡터 $\mathbf{x} = \sum_{i=1}^{k+1} c_i\mathbf{v}_i$($\sum c_i^2 = 1$)가 존재한다.

<!--en:af7cdcdc-->
- **하한 도출:** 이 $\mathbf{x}$ 위에서 $\mathbf{A}$ 는 여전히 최소 $\sigma_{k+1}$ 배만큼 늘린다:
  $$\|\mathbf{A} - \mathbf{B}\|_2^2 \ge \|\mathbf{A}\mathbf{x}\|^2 = \sum_{i=1}^{k+1} c_i^2\sigma_i^2 \ge \sigma_{k+1}^2$$

<!--en:d2fe36ab-->
::: {.slide title="바일 부등식과 프로베니우스 노름 증명"}

<!--en:bbe6e269-->
[섭동과 프로베니우스 하한]{.kicker}

<!--en:c675117a-->
- **바일 보조정리:** $\mathbf{X} + \mathbf{Y}$ 를 랭크-$(i+j-2)$ 절단 행렬 $\mathbf{X}_{i-1} + \mathbf{Y}_{j-1}$ 과 비교하면 $\sigma_{i+j-1}(\mathbf{X} + \mathbf{Y}) \le \sigma_i(\mathbf{X}) + \sigma_j(\mathbf{Y})$ 를 얻는다.

<!--en:301f86d1-->
- **1-립시츠 안정성 ($j = 1$):** $|\sigma_i(\mathbf{A} + \mathbf{E}) - \sigma_i(\mathbf{A})| \le \|\mathbf{E}\|_2$.

<!--en:b02dc226-->
- **프로베니우스 증명 ($j = k + 1$):** $\sigma_i(\mathbf{A} - \mathbf{B}) \ge \sigma_{k+i}(\mathbf{A}) \implies \|\mathbf{A} - \mathbf{B}\|_F^2 \ge \sum_{i>k}\sigma_i^2$.

<!--en:8325b921-->
::: {.slide title="400×500 사진에 적용한 에카르트–영 정리"}

<!--en:f4d7a406-->
[저랭크 압축]{.kicker}

<!--en:0401e6b4-->
- **거듭제곱 법칙 감쇠 ($\sigma_i \propto i^{-1.1}$):** 자연 이미지는 특잇값이 빠르게 감쇠하므로 $k = 20$ 개의 다이애드만으로 매개변수의 $9\%$ 를 써서 프로베니우스 에너지의 $99.4\%$($8\%$ 상대 오차)를 포착하며, 노름이 가장 큰 이미지 열 20개 위로의 사영($31\%$ 오차)보다 거의 $4\times$ 우수하다.

<!--en:ee83e44a-->
::: {.slide title="에너지 비율, 중심화, SVD 잡음 제거"}

<!--en:ac2363f5-->
[랭크 k 선택하기]{.kicker}

<!--en:fc7bc863-->
- **프로베니우스 에너지 비율:** 랭크 $k$ 에서 보존되는 전체 제곱 에너지 비율이 상대 프로베니우스 오차를 곧장 결정한다:
  $$\text{Energy}(k) = \frac{\sum_{i \le k} \sigma_i^2}{\sum_{i=1}^r \sigma_i^2} = 1 - \frac{\|\mathbf{A} - \mathbf{A}_k\|_F^2}{\|\mathbf{A}\|_F^2}$$

<!--en:6bc9b36e-->
- **평균 지배 현상과 가비시–도노호 잡음 제거:** 중심화하지 않은 사진에서는 평균 밝기만으로 $\sigma_1^2$ 이 에너지의 $89\%$ 를 차지한다. 가산 잡음 $\mathbf{A} = \mathbf{B} + \mathbf{N}$($\sigma_{\text{noise}}$) 아래에서 최적 경성 임곗값 처리는 $\tfrac{4}{\sqrt{3}}\sqrt{n}\,\sigma_{\text{noise}} \approx 2.309\sqrt{n}\,\sigma_{\text{noise}}$ 미만의 특잇값을 버린다.

<!--en:e8285937-->
::: {.slide title="에너지 비율, 중심화, SVD 잡음 제거 (계속)"}

<!--en:ac2363f5-2-->
[랭크 k 선택하기]{.kicker}

<!--en:12883fff-->
::: {.slide title="중심화된 SVD를 통한 주성분 분석"}

<!--en:01a7963e-->
[차원 축소]{.kicker}

<!--en:71672a77-->
- **중심화가 우선 ($\tilde{\mathbf{X}} = \mathbf{X} - \mathbf{1}\bar{\mathbf{x}}^\top$):** 최적 $k$ 차원 아핀 평면은 언제나 표본 평균 $\bar{\mathbf{x}}$ 를 지나며 공분산은 $\mathbf{C} = \tfrac{1}{n}\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}} = \tfrac{1}{n}\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$ 이다.

<!--en:870e8729-->
- **최대 분산 = 최소 오차:** 레일리 명제와 에카르트–영 정리에 의해 $\tilde{\mathbf{X}}$ 의 상위 오른쪽 특이 벡터 $\mathbf{v}_1, \ldots, \mathbf{v}_k$ 는 사영 분산($\sigma_i^2/n$)을 최대화함과 동시에 재구성 오차를 최소화한다:
  $$\tilde{\mathbf{X}}\mathbf{V}_k\mathbf{V}_k^\top = \mathbf{U}_k\boldsymbol{\Sigma}_k\mathbf{V}_k^\top = \tilde{\mathbf{X}}_k$$

<!--en:1ea42704-->
::: {.slide title="코드로 보는 PCA 분산과 재구성 오차"}

<!--en:653250e1-->
[실전 PCA]{.kicker}

<!--en:e8327347-->
모집단 표준 편차가 $3.0$ 과 $0.8$ 이고 $36^\circ$ 회전된 점 300개 구름에서 중심화된 데이터의 SVD는 주축을 복원하며 평균 제곱 랭크-1 오차가 $\sigma_2^2/n$ 과 일치함을 보여 준다:

<!--en:e463bb22-->
**중심화를 잊으면 어떻게 되는가?** `X.mean(0)`을 빼지 않으면 $\mathbf{v}_1$ 은 최대 분산 축이 아니라 원점에서 점 구름의 무게중심 $\bar{\mathbf{x}}$ 를 가리킨다.

<!--en:aa02b9ce-->
::: {.slide title="무어–펜로즈 유사역행렬 A⁺"}

<!--en:c3ab6d89-->
[선형 연립방정식 풀이]{.kicker}

<!--en:6941a537-->
- **0 아닌 신축의 역전:** 임의의 $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \in \mathbb{R}^{m \times n}$ 에 대해 *무어–펜로즈 유사역행렬* $\mathbf{A}^+ \in \mathbb{R}^{n \times m}$ 는 다음과 같다:
  $$\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$$
  단, $\sigma_i > 0$ 일 때 $\boldsymbol{\Sigma}^+_{ii} = 1/\sigma_i$ 이고 그 외에는 $0$ 이다.

<!--en:584dadfc-->
- **최소 노름 최소제곱 해 ($\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$):** 특이 좌표 $\mathbf{y} = \mathbf{V}^\top\mathbf{x}$, $\mathbf{c} = \mathbf{U}^\top\mathbf{b}$ 에서 $\|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2 = \sum_{i \le r}(\sigma_i y_i - c_i)^2 + \sum_{i > r} c_i^2$ 이다.

<!--en:5a3a695e-->
- **분리된 역할:** $y_i = c_i/\sigma_i$($i \le r$)는 잔차를 최소화하고, 영공간 좌표 $y_i = 0$($i > r$)은 $\|\mathbf{x}\| = \|\mathbf{y}\|$ 를 최소화한다.

<!--en:b89786e5-->
::: {.slide title="스펙트럼 필터로서의 리지 회귀"}

<!--en:e5951b8f-->
[정칙화된 최소제곱법]{.kicker}

<!--en:88887837-->
- **작은 특잇값이 위험한 이유:** $\mathbf{A}^+\mathbf{b} = \sum_{i \le r} \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\mathbf{v}_i$ 에서 아주 작은 $\sigma_i$ 로 나누면 $\mathbf{u}_i$ 방향의 측정 잡음이 $1/\sigma_i$ 배 증폭된다.

<!--en:dce07e2d-->
- **리지 대 절단된 SVD 필터 인자:** 리지 회귀 $\min_{\mathbf{x}} \|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2 + \lambda\|\mathbf{x}\|^2$(가중치 감쇠)는 $\sigma_i^2 \ll \lambda$ 인 방향들을 계단식으로 잘라 내는 대신 매끄럽게 감쇠시킨다:
  $$\mathbf{x}_\lambda = (\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})^{-1}\mathbf{A}^\top\mathbf{b} = \sum_{i=1}^r \underbrace{\frac{\sigma_i^2}{\sigma_i^2 + \lambda}}_{\text{ridge filter}} \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\,\mathbf{v}_i$$

<!--en:476fa6b8-->
::: {.slide title="스펙트럼 필터로서의 리지 회귀 (계속)"}

<!--en:e5951b8f-2-->
[정칙화된 최소제곱법]{.kicker}

<!--en:dd6280ee-->
::: {.slide title="조건수 κ(A) = σ₁ / σᵣ"}

<!--en:7fee687a-->
[민감도와 조건수]{.kicker}

<!--en:951dbff6-->
- **양 끝 신축률의 비:** $\kappa(\mathbf{A}) = \sigma_1/\sigma_r \ge 1$ (직교 행렬 $\mathbf{Q}$ 에서는 $\kappa = 1$, 특이 행렬에서는 $\kappa = \infty$).

<!--en:8952f9ff-->
- **상대 오차 증폭:** $\mathbf{A}\mathbf{x} = \mathbf{b}$ 를 $\delta\mathbf{b}$ 만큼 섭동시키면 해의 상대 오차는 최대 $\kappa(\mathbf{A})$ 배 증폭된다: $\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa(\mathbf{A})\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$.

<!--en:334a9eb7-->
- **그람 행렬의 제곱 악화:** $\kappa(\mathbf{A}^\top\mathbf{A}) = (\sigma_1/\sigma_r)^2 = \kappa(\mathbf{A})^2$.

<!--en:532e26c1-->
::: {.slide title="조건수 증폭과 좁은 골짜기"}

<!--en:8ac50f08-->
[코드 및 최적화에서의 조건수]{.kicker}

<!--en:1a3f826c-->
- **경사 하강법의 지그재그 진동:** $\tfrac{1}{2}\|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2$ 에서 등위집합의 축 비율은 $\kappa(\mathbf{A})$ 이고 헤세 행렬 $\mathbf{H} = \mathbf{A}^\top\mathbf{A}$ 의 조건수는 $\kappa(\mathbf{A})^2$ 이어서 경사 하강법이 가파른 골짜기 벽 사이를 튕기듯 오간다.

<!--en:1a4f4500-->
::: {.slide title="LoRA: 사전 훈련된 가중치의 저랭크 적응"}

<!--en:c282af95-->
[현대 딥러닝에서의 SVD]{.kicker}

<!--en:66c5e62b-->
- **병렬 랭크-$k$ 우회 경로:** LoRA는 사전 훈련된 가중치 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 를 동결하고 랭크-$k$ 업데이트 $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$($\mathbf{B} \in \mathbb{R}^{m \times k}$, $\mathbf{A} \in \mathbb{R}^{k \times n}$)만 학습한다:
  $$\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$$

<!--en:d88c4699-->
- **$256\times$ 매개변수 압축:** $4096 \times 4096$ 트랜스포머 층($16.8\text{M}$ 가중치)에서 랭크 $k = 8$ 은 $k(m+n) = 65{,}536$ 개 매개변수($0.39\%$)만 훈련하며 추론 시 추가 비용 없이 $\mathbf{W}$ 에 병합된다.

<!--en:e7632779-->
- **에카르트–영 정리의 함의:** 어떤 전체 업데이트 $\Delta\mathbf{W}_{\text{full}}$ 이든 랭크-$k$ 어댑터로 $\sigma_{k+1}(\Delta\mathbf{W}_{\text{full}})$ 이내까지 근사할 수 있지만, LoRA가 작동하는 이유는 *어떤* 저랭크 업데이트가 낮은 손실에 도달하기 때문이며 이는 에카르트–영의 귀결이 아니라 실증적 발견이다.

<!--en:bb7116ae-->
::: {.slide title="극분해와 Muon의 뉴턴–슐츠 루프"}

<!--en:3404bb3f-->
[직교화된 행렬 업데이트]{.kicker}

<!--en:848c8ee2-->
- **극인자 ($\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$):** 가장 가까운 직교 행렬($\sigma_i \to 1$)로서, Muon이 모든 활성 방향을 단위 스케일로 갱신하는 데 사용한다.

<!--en:16ebe4d9-->
- **행렬 곱셈 뉴턴–슐츠 루프:** $\mathbf{M}/\|\mathbf{M}\|_F$ 에서 출발해 $\mathbf{X}_{t+1} = \tfrac{1}{2}(3\mathbf{X}_t - \mathbf{X}_t\mathbf{X}_t^\top\mathbf{X}_t)$ 를 반복하면 $p(\sigma) = \tfrac{1}{2}(3\sigma - \sigma^3) \to 1$ 이 적용된다.

<!--en:01874494-->
::: {.slide title="극분해와 Muon의 뉴턴–슐츠 루프 (계속)"}

<!--en:3404bb3f-2-->
[직교화된 행렬 업데이트]{.kicker}

<!--en:caa05cc5-->
::: {.slide title="스펙트럼 정규화와 감쇠 측정"}

<!--en:12a018c4-->
[스펙트럼 제어 및 점검]{.kicker}

<!--en:4324e5b6-->
- **$\sigma_1 = \|\mathbf{W}\|_2$ 를 통한 립시츠 제어:** $\|\mathbf{W}\mathbf{x} - \mathbf{W}\mathbf{x}'\| \le \sigma_1\|\mathbf{x} - \mathbf{x}'\|$ 이므로 스펙트럼 정규화는 업데이트마다 교대 거듭제곱 반복 1스텝($\mathbf{u} \leftarrow \mathbf{W}\mathbf{v}$, $\mathbf{v} \leftarrow \mathbf{W}^\top\mathbf{u}$)으로 추적한 $\sigma_1$ 추정치로 $\mathbf{W}$ 를 나눈다.

<!--en:0cf125e8-->
- **저랭크성은 가정이 아니라 측정 대상:** $400 \times 500$ 가우시안 잡음 행렬과 중심화된 고양이 사진을 비교하면 왜 저랭크 압축에 스펙트럼 감쇠가 필수적인지 드러난다:

<!--en:77589ef0-->
::: {.slide title="개념 점검: SVD, 에카르트–영, 조건수"}

<!--en:26a317d8-->
[개념 점검]{.kicker}

<!--en:f2fddd7e-->
1. **특잇값 대 고윳값:** 고윳값이 $2 \pm i$($|\lambda| = \sqrt{5}$)인 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 에서 특잇값들도 $\sqrt{5}$ 와 같은가? $\sigma_1, \sigma_2$ 는 $\det\mathbf{A} = 5$ 와 어떤 관계인가?

<!--en:e4ee50ac-->
2. **전단 행렬의 조건수:** 전단 행렬 $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 의 특잇값이 $\sigma_1 = \varphi$, $\sigma_2 = 1/\varphi$($\varphi \approx 1.618$)일 때 $\kappa(\mathbf{T})$ 와 $\kappa(\mathbf{T}^\top\mathbf{T})$ 는 얼마인가?

<!--en:56eaab30-->
3. **과소결정 유사역행렬:** 단일 방정식 $x_1 + x_2 = 2$ 에 대해 유사역행렬은 어떤 해 $\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$ 를 반환하며 그 이유는 무엇인가?

<!--en:51647851-->
**정답:**
**1.** 아니요: $\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$ 의 고윳값 $\sigma_{1,2}^2 = (15 \pm 5\sqrt{5})/2$ 에서 $\sigma_1 \approx 3.618$, $\sigma_2 \approx 1.382$ 가 나오며, 두 값의 곱은 $\sigma_1\sigma_2 = 5 = |\det\mathbf{A}| = |\lambda_1\lambda_2|$ 이다.
**2.** $\kappa(\mathbf{T}) = \sigma_1/\sigma_2 = \varphi / (1/\varphi) = \varphi^2 \approx 2.618$ 이고, 그람 행렬을 만들면 제곱되어 $\kappa(\mathbf{T}^\top\mathbf{T}) = \varphi^4 \approx 6.854$ 가 된다.
**3.** 직선 $x_1 + x_2 = 2$ 위에서 원점에 가장 가까운 유일한 점인 $\hat{\mathbf{x}} = (1, 1)$ 을 반환한다(영공간 벡터 $(1, -1)$ 방향 성분이 0).

<!--en:bdfd89ce-->
::: {.slide title="요약: 특잇값 분해"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:90899ac6-->
| 개념 / 도구 | 수학적 표현 | 핵심 성질 및 딥러닝 역할 |

<!--en:7e10e6bb-->
| **SVD와 다이애드 합** | $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ | 임의의 $m \times n$ 행렬에 존재; $\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$ 로 $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$ |

<!--en:a31b6905-->
| **네 부분 공간과 노름** | $r = \#\{\sigma_i > 0\}$, $\|\mathbf{A}\|_2 = \sigma_1$, $\|\mathbf{A}\|_F^2 = \sum \sigma_i^2$ | $\mathbf{v}_{1..r}$ 행공간, $\mathbf{v}_{r+1..n}$ 영공간, $\mathbf{u}_{1..r}$ 열공간, $\mathbf{u}_{r+1..m}$ 왼쪽 영공간 생성 |

<!--en:6dcfc3e0-->
| **에카르트–영과 PCA** | $\|\mathbf{A} - \mathbf{A}_k\|_2 = \sigma_{k+1}$, $\|\mathbf{A} - \mathbf{A}_k\|_F^2 = \sum_{i>k} \sigma_i^2$ | 절단된 SVD $\mathbf{A}_k$ 가 최적 랭크-$k$ 근사; 중심화된 데이터에서는 $\tilde{\mathbf{X}}_k$ 가 곧 PCA |

<!--en:46013541-->
| **유사역행렬과 리지 회귀** | $\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$, 필터 $\frac{\sigma_i^2}{\sigma_i^2 + \lambda}$ | $\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$ 는 최소 노름 최소제곱 해; 리지 회귀는 작은 $\sigma_i$ 잡음을 감쇠 |

<!--en:507f86d3-->
| **조건수 $\kappa(\mathbf{A})$** | $\kappa(\mathbf{A}) = \sigma_1/\sigma_r$, $\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$ | 오차 증폭과 골짜기 신장 비율 제한; $\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2$ |

<!--en:a15e9770-->
| **LoRA, Muon, 립시츠** | $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$, $\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$, $\mathbf{W}/\sigma_1$ | LoRA 어댑터 압축; 뉴턴–슐츠로 Muon의 $\mathbf{U}\mathbf{V}^\top$ 계산; $\sigma_1$ 이 층 신축률 제한 |
