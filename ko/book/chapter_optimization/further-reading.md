<!--en:7902ddfd-->
# 더 읽을거리

<!--en:c6951c42-->
이 절에서는 본 장의 기법들을 확장하는 기초 교재, 서베이 논문, 최신 연구를 모아 소개합니다. 본문에서 인용한 수렴 속도의 수학적 증명은 :numref:`chap_mdl-optimization`(추가 이론 참고문헌은 :numref:`sec_mdl-optimization-further-reading` 참조)에 수록되어 있으며, 자동 하이퍼파라미터 최적화는 :numref:`chap_hyperopt` 에서, 분산 다중 장치 학습 시스템은 :numref:`chap_performance` 에서 다룹니다.

<!--en:7e6a74bc-->
## 기초 교재, 서베이 및 플레이북

<!--en:af678677-->
* **볼록 최적화 및 수치 최적화**: :citet:`Boyd.Vandenberghe.2004` 의 *[Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)* 저서는 조건화, 경사 하강법, 뉴턴 방법(:numref:`sec_gd`), 일반 노름 아래에서의 최대 경사 하강(:numref:`sec_muon`)에 관한 표준 참고서입니다. :citet:`Nocedal.Wright.2006` 의 *Numerical Optimization*은 뉴턴, 준뉴턴(quasi-Newton), 선 탐색(line-search), 신뢰 영역(trust-region) 기법을 포괄적으로 다룹니다.

<!--en:06a2b213-->
* **확률적 최적화**: :citet:`Bottou.Curtis.Nocedal.2018` 의 *[Optimization Methods for Large-Scale Machine Learning](https://arxiv.org/abs/1606.04838)* 논문은 확률적 그레이디언트 잡음 공, 스텝 크기 감쇠(:numref:`sec_sgd`), 분산 감소(variance reduction) 기법을 폭넓게 개괄합니다.

<!--en:982305cd-->
* **대화형 가이드 및 실무자 플레이북**: Gabriel Goh의 *[Why Momentum Really Works](https://distill.pub/2017/momentum/)* (Distill, 2017) 아티클은 임계 감쇠와 $\sqrt{\kappa}$ 가속 법칙(:numref:`sec_momentum`)을 대화형 시각화로 설명합니다. Jeremy Bernstein의 *[Deriving Muon](https://jeremybernste.in/writing/deriving-muon)* 글과 :citet:`Bernstein.Newhouse.2024` 연구진은 다양한 노름 공에서의 최대 경사 하강을 통합합니다(:numref:`sec_muon`). EleutherAI의 *[Practitioner's Guide to Maximal Update Parameterization](https://blog.eleuther.ai/mutransfer/)* 가이드는 $\mu\text{P}$ 좌표 점검(:numref:`sec_scaling`)을 상세히 설명하며, Google Research의 *[Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)* :cite:`Godbole.Dahl.Gilmer.ea.2023` 은 :numref:`sec_test_models` 부터 :numref:`sec_practice` 까지 전반에 걸쳐 사용된 과학적(scientific)·부수(nuisance)·고정(fixed) 하이퍼파라미터의 구분을 정식화합니다.

<!--en:efa04b17-->
## 손실 곡면

<!--en:d26423de-->
### 고차원 손실 지형 시각화와 모드 연결성

<!--en:522ac3f4-->
신경망 손실 곡면의 저차원 단면은 양의 동차성(positive homogeneity)에 따른 스케일 불변성($c\,\mathbf{W}_1$ 과 $c^{-1}\mathbf{W}_2$ 는 동일한 ReLU 신경망을 계산함)을 제거하기 위해 섭동 방향을 필터별로 정규화하지 않으면 오해를 불러일으킬 수 있습니다. :citet:`Li.Xu.Taylor.ea.2018` 연구진은 필터 정규화 단면을 사용하여 잔차 연결(:numref:`sec_resnet`)이 들쭉날쭉한 비볼록 곡면을 매끄러운 분지(basin)로 변환함을 보였습니다.

<!--en:2382e906-->
독립적으로 학습된 두 신경망 사이를 선형 보간하면 높은 손실 장벽을 가로지르게 되지만, :citet:`Garipov.Izmailov.Podoprikhin.ea.2018` 및 :citet:`Draxler.Veschgini.Salmhofer.ea.2018` 연구진은 한 번만 꺾이는 단순한 구간별 선형 곡선이 균일하게 낮은 학습 및 테스트 손실 경로를 따라 독립적인 최소점들을 이어 주는 **모드 연결성**(mode connectivity)을 발견했습니다. :citet:`Entezari.Sedghi.Saukh.ea.2022` 및 :citet:`Ainsworth.Hayase.Srinivasa.2023` 연구진은 순열 대칭성(:numref:`sec_gd`)을 이용해 은닉 유닛을 정렬하면 넓은 신경망 사이의 선형 장벽이 거의 사라짐을 입증했습니다.

<!--en:47554bb1-->
### 완만한 최소점과 첨예도 인식 최소화(SAM)

<!--en:d8f23678-->
더 완만한 최소점이 더 잘 일반화한다는 가설에 착안한 **첨예도 인식 최소화(Sharpness-Aware Minimization, SAM)** :cite:`Foret.Kleiner.Mobahi.ea.2021` 는 하강 그레이디언트를 평가하기 전에 경사 상승 섭동 스텝을 먼저 밟아 현재 가중치 주변 $\ell_2$ 공 내부의 최악 손실을 최소화합니다(업데이트당 그레이디언트 계산 비용이 $2\times$ 소요됨). 다만 원시 헤세 행렬의 첨예도는 층별 재매개변수화에 대해 불변이 아님에 유의해야 합니다 :cite:`Dinh.Pascanu.Bengio.ea.2017`.

<!--en:afb51542-->
## 고전적 2차 기법과 분산 감소 기법

<!--en:31c92eb8-->
### 준뉴턴, 선 탐색 및 신뢰 영역 기법

<!--en:e5c00a49-->
**준뉴턴 기법**(quasi-Newton methods)은 1차 그레이디언트만을 사용하여 연속적인 할선 쌍 $(\mathbf{x}_{t+1} - \mathbf{x}_t, \mathbf{g}_{t+1} - \mathbf{g}_t)$ 으로부터 역 헤세 행렬 $\mathbf{H}^{-1}$ 을 근사합니다. 제한 메모리 BFGS(**L-BFGS**, :citet:`Liu.Nocedal.1989` 참조)는 최근 $m$ 개의 쌍을 $O(md)$ 메모리에 저장하며 결정론적이고 매끄러운 문제에서 널리 쓰이는 표준 기법이지만(:numref:`subsec_mdl-quasi-newton`), 미니배치 그레이디언트 차분의 잡음에는 민감합니다. **선 탐색(line search)**(Armijo 충분 감소 조건을 통해 $\eta_t$ 를 동적으로 선택)과 **신뢰 영역 기법(trust-region methods)**(:numref:`subsec_mdl-trust-region`, Muon의 신뢰 영역 분석은 :citet:`Kovalev.2025` 참조) 역시 결정론적 최적화에서 뛰어난 성능을 발휘합니다.

<!--en:332f8348-->
### 헤세 프리 및 안장점 프리 뉴턴 기법

<!--en:77d9f5b1-->
$d \times d$ 헤세 행렬을 직접 구성하지 않고 심층 신경망에 2차 기법을 적용하기 위해, **헤세 프리 최적화(Hessian-free optimization)** :cite:`Martens.2010` 는 양의 준정부호 Gauss–Newton 행렬 위에서 헤세–벡터 곱(:numref:`subsec_mdl-hvp`)을 활용한 켤레 그레이디언트법(conjugate gradients)으로 $\mathbf{H}\mathbf{d} = -\mathbf{g}$ 를 근사 풀이하며, **안장점 프리 뉴턴(Saddle-Free Newton)** :cite:`Dauphin.Pascanu.Gulcehre.ea.2014` 은 음의 곡률 방향이 반복해를 끌어당기는 대신 밀어내도록 저차원 크릴로프(Krylov) 부분공간에서 $|\mathbf{H}|^{-1}$ 로 선조건화합니다.

<!--en:c6c4d065-->
### 확률적 수렴 속도와 분산 감소

<!--en:13a971b4-->
일반적인 볼록 목적함수에서 미니배치 SGD는 미니맥스 최적(minimax-optimal)인 $O(1/\sqrt{T})$ 속도를 달성하며 :cite:`Nemirovski.Yudin.1983`(:numref:`subsec_mdl-fixed-budget-rates`), 비볼록 매끄러운 목적함수에서는 $\min_{t \le T} \mathbb{E}[\|\nabla f(\mathbf{x}_t)\|^2] = O(1/\sqrt{T})$ 를 보장합니다 :cite:`Ghadimi.Lan.2013`(:numref:`subsec_mdl-nonconvex-sgd`). Polyak–Ruppert 반복해 평균화 :cite:`Polyak.Juditsky.1992` 는 점근적으로 최적의 공분산을 달성합니다(:numref:`subsec_practice-weight-averaging`). 유한 데이터셋에서 **SVRG** :cite:`Johnson.Zhang.2013`(:numref:`sec_mdl-variance-reduction`)는 주기적인 전체 데이터셋 제어 변량(control variate)을 통해 정상 잡음 공을 제거하지만, 데이터 증강과 빠르게 변하는 특징 표현 때문에 딥러닝에서의 실효성은 제한적입니다.

<!--en:50312ace-->
## 행렬 및 구조적 옵티마이저

<!--en:97ac58c1-->
* **자연 그레이디언트, K-FAC 및 SOAP**: **자연 그레이디언트(natural gradient)** :cite:`Amari.1998` 는 출력 분포 공간에서 스텝 길이를 측정하기 위해 역 피셔 정보 행렬(inverse Fisher information matrix)로 업데이트를 선조건화합니다. **K-FAC** :cite:`Martens.Grosse.2015` 은 층별 피셔 블록을 입력 공분산과 출력 그레이디언트 공분산의 크로네커 곱으로 근사하며(:numref:`subsec_mdl-preconditioning-ladder`), **SOAP** :cite:`Vyas.Morwani.Zhao.ea.2024` 은 Shampoo의 좌·우 선조건자 고유기저 위에서 Adam을 실행합니다 :cite:`Gupta.Koren.Singer.2018`.

<!--en:5efd2c20-->
* **Muon의 이해와 스케일링**: :citet:`Wang.Zhang.Li.ea.2025` 연구진은 AdamW 대비 Muon의 속도 향상이 꼬리 특성(tail features)에 대한 연상 메모리 투영(어텐션 값/출력 및 MLP 행렬)에서 비롯됨을 밝혀 희귀 토큰에서 SGD 대비 Adam이 가지는 이점과 대응시켰으며 :cite:`Kunstner.Chen.Lavington.ea.2023,Kunstner.Yadav.Milligan.ea.2024`, :citet:`Shah.Polloreno.Stratos.ea.2025` 연구진은 Muon이 AdamW보다 더 큰 배치 크기에서도 데이터 효율성을 유지함을 확인했습니다. **Scion** :cite:`Pethick.Xie.Antonakopoulos.ea.2025` 은 AdamW에 의존하지 않고 임베딩과 출력 헤드를 포함한 모든 층으로 연산자 노름 최대 경사 하강을 확장합니다.

<!--en:88a4ea64-->
* **효율적 및 분산 직교화**: **Polar Express** :cite:`Amsel.Persson.Musco.ea.2026` 와 :citet:`Cesista.You.Jordan.2025` 연구진은 스텝별 Newton–Schulz 다항식 계수를 최적화하며(:numref:`fig_opt_ns_maps`), :citet:`Kim.Oh.2026` 연구진은 부정확한 $q$-스텝 직교화 아래에서의 수렴을 분석하고, **Dion** :cite:`Ahn.Xu.Abreu.ea.2025` 은 샤딩된 분산 학습에서 장치 간 통신량을 줄이기 위해 저랭크 모멘텀 근사를 직교화합니다.

<!--en:aa166138-->
## 스케줄, 평균화 및 대규모 벤치마크

<!--en:1080d580-->
* **웜 리스타트, 스케줄 프리 최적화 및 모델 수프**: 코사인 어닐링은 원래 주기적인 웜 리스타트(**SGDR**, :citet:`Loshchilov.Hutter.2016` 참조)와 함께 도입되어 주기별 예측을 평균화하는 **스냅샷 앙상블(snapshot ensembles)** :cite:`Huang.Li.Pleiss.ea.2017` 을 가능하게 했으며, 반면 **모델 수프(model soups)** :cite:`Wortsman.Ilharco.Gadre.ea.2022` 는 공유된 초기화에서 미세 조정된 여러 모델의 가중치를 직접 평균화합니다. **Schedule-Free SGD 및 AdamW** :cite:`Defazio.Yang.Mehta.ea.2024` 는 실시간 반복해와 누적 평균 반복해 사이의 보간 지점에서 그레이디언트를 평가함으로써 사전에 고정된 학습 기간 $T$ 스케줄을 제거합니다.

<!--en:13afdcce-->
* **배치 크기 램프 및 스케일링 법칙**: :citet:`Malladi.Lyu.Panigrahi.ea.2022` 연구진은 배치 크기가 커질 때 Adam 모멘트 $(\beta_1, \beta_2, \epsilon)$ 에 대한 전체 SDE 스케일링 규칙을 유도했으며, :citet:`Zhang.Morwani.Vyas.ea.2024` 및 :citet:`Merrill.Arora.Groeneveld.ea.2025` 연구진은 임계 배치 크기가 모델 크기보다 처리된 토큰 수에 따라 주로 증가함을 보였습니다. 또한 :citet:`Dey.Gosal.Chen.ea.2023`, :citet:`Bi.Chen.Chen.ea.2024`, :citet:`Meta.2025` 에서는 상용 언어 모델에서의 규모 간 하이퍼파라미터 전이를 상세히 기록하고 있습니다.

<!--en:44a96548-->
* **옵티마이저 벤치마크 및 프로토콜**: 새로운 옵티마이저(LARS/LAMB :cite:`You.Gitman.Ginsburg.2017` 또는 NorMuon :cite:`Li.Liu.Liang.ea.2026` 등)의 외견상 성능 향상은 베이스라인의 부수 하이퍼파라미터를 동일한 노력으로 튜닝하면 줄어들거나 사라지는 경우가 많습니다 :cite:`Nado.Gilmer.Shallue.ea.2021,Schmidt.Schneider.Hennig.2021,Wen.Hall.Ma.ea.2025`. **AlgoPerf** :cite:`Dahl.Schneider.Nado.ea.2023,Kasimbeg.Schneider.Eschenhagen.ea.2025`, 언어 모델 벤치마킹 스위트 :cite:`Semenov.Pagliardini.Jaggi.2025`, **NanoGPT speedrun** 최적화 트랙 :cite:`Jordan.2024,Jordan.2026` 같은 표준화된 벤치마크는 명시적인 튜닝 예산과 통계적 유의성 임곗값을 강제합니다. 마지막으로 공개된 **OPT-175B 학습 로그북** :cite:`zhang2022opt` 은 대규모 학습 도중 발생하는 손실 급등, 체크포인트 되감기, 하드웨어 복구 과정을 일자별로 여과 없이 보여줍니다.

<!--en:744960d2-->
[토론](https://d2l.discourse.group/t/36851)
