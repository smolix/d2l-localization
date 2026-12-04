<!--en:25a68c1e-->
# 동역학: 미분방정식과 생성 흐름

<!--en:5b5ca6dc-->
잔차 신경망은 매 층마다 입력에 작은 업데이트를 더하고, 경사 하강법은 한 스텝씩 가중치를 내리막으로 밀며, 확산 모델은 학습된 벡터장을 따라 잡음을 이미지로 바꿉니다. 이 세 가지는 모두 상태가 얼마나 빠르게 변하는지 지정하는 규칙인 미분방정식을 이산화한 결과입니다. 여기서 두 가지 실용적인 질문이 곧바로 뒤따릅니다. 샘플러는 최소 몇 스텝만으로 충분할까요? 그리고 예시 이미지들만 가지고 속도나 스코어 방향을 어떻게 학습할 수 있을까요?

<!--en:557aa4ba-->
훈련 이미지에 잡음을 서서히 더해 가는 과정은 반대쪽 끝에서 두 번째 질문에 답해 줍니다. 잡음이 섞인 개별 입자 하나하나는 예측할 수 없게 헤매지만 구름 전체의 밀도는 결정론적으로 진화하며, 그 진화를 거꾸로 되돌리면 가우스 잡음이 다시 데이터로 바뀝니다. 앞선 장들의 도구만으로는 이 기계장치를 다룰 수 없습니다. 역전파는 ODE 해가 아니라 고정된 계산 그래프를 미분하고, 정적 확률론은 움직이는 밀도를 추적하지 않으며, $\sqrt{\Delta t}$ 차수의 브라운 증분은 통상적인 연쇄 법칙을 깨뜨립니다.

<!--en:67dc6f1b-->
이 장은 세 단계로 전개됩니다. 첫째, 결정론적 상미분방정식(ODE)으로 단일 상태를 해석적으로 또 수치적으로 이동시킵니다. 가장 빠르게 감쇠하는 모드가 경사 하강법과 모든 양해법(explicit) 룽게–쿠타 솔버의 스텝 크기를 제한하는 반면(:numref:`sec_mdl-euler-runge-kutta`), 더 곧은 수송 경로는 소수 스텝 생성을 가능하게 합니다(:numref:`sec_mdl-rectified-flow`). 그 과정에서 외부 입력을 받는 선형 ODE로부터 상태 공간 모델의 점화식이 도출되고(:numref:`subsec_mdl-ode-driven-linear`, :numref:`sec_ssm`), 심층 잔차 신경망(:numref:`sec_resnet`)은 신경망 상미분방정식과 연속 정규화 흐름으로 이어집니다(:numref:`sec_mdl-neural-odes-cnf`). 둘째, 확률 미적분학으로 연쇄 법칙을 복원하고(:numref:`sec_mdl-sdes`) 포커–플랑크 방정식을 통해 구름 밀도를 추적하여, 시간 역전에 필요한 미지량이 오직 *스코어* $\nabla \log p_t$ 뿐임을 보입니다(:numref:`sec_mdl-fokker-planck-probability-flow`). 셋째, 잡음이 섞였거나 보간된 쌍 위에서의 최소제곱 회귀를 통해 참 벡터장 레이블 없이도 스코어나 주변 속도를 직접 학습합니다(:numref:`sec_mdl-score-matching-diffusion-flow`, :numref:`sec_mdl-flow-matching-transport`).

<!--en:518ab661-->
:numref:`chap_diffusion` 내용을 곧장 보려는 독자는 처음 읽을 때 연속 수반 기법(:numref:`sec_mdl-adjoint-method`)과 최적 수송(:numref:`sec_mdl-ot-connection`)을 건너뛰어도 좋습니다. 이 장의 실험 대부분은 이산화 오차를 깔끔하게 분리할 수 있도록 닫힌 형태 벡터장 위에서 샘플러를 시험합니다. 측도론 없이 고윳값 분해(:numref:`sec_mdl-eigendecompositions`), 야코비 행렬(:numref:`subsec_mdl-jacobian`), 가우스 조건부 분포만을 선수 지식으로 가정합니다.

<!--en:5f1d3268-->
## 표기법 {.unnumbered}

<!--en:a2267486-->
:numref:`tab_mdl-dyn-notation` 에서는 여러 절에 걸쳐 반복 등장하는 기호들을 정리했습니다. 각 절은 필요한 기호를 다시 명시하며, 한 절 안에서만 쓰이는 문자는 그 자리에서 정의합니다. 표의 한 문자가 두 가지 뜻을 지닐 때는 해당 행에 각각 어느 절에서 쓰이는지 함께 적었습니다.

<!--en:78248bb3-->
:동역학 장의 표기법.

<!--en:969fc472-->
| 기호 | 의미 | 처음 등장하는 절 |

<!--en:812595bb-->
| $\mathbf x(t)\in\mathbb R^d$, $\dot{\mathbf x}$ | 상태 및 그 시간 도함수 | :numref:`sec_mdl-odes-solvers` |

<!--en:b5c29849-->
| $\mathbf x_0$ | $t=0$ 에서의 상태: 궤적의 시작점; 잡음 주입 과정에서는 데이터 점 | :numref:`sec_mdl-odes-solvers` |

<!--en:ad7aa4f0-->
| $\mathbf f(\mathbf x,t)$ | ODE의 벡터장; SDE의 드리프트 | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-sdes` |

<!--en:ffce713d-->
| $\Phi_t$; $\Phi_{s\to t}$ | 흐름 사상 $\Phi_t(\mathbf x_0)=\mathbf x(t)$; 시각 $s$ 의 상태에서 시각 $t$ 의 상태로 가는 사상 | :numref:`sec_mdl-odes-solvers` |

<!--en:5ba1410a-->
| $L$ | $\mathbf f$ 의 립시츠 상수 | :numref:`sec_mdl-odes-solvers` |

<!--en:eaf73320-->
| $T$ | 최종 시각(시간 지평) | :numref:`sec_mdl-odes-solvers` |

<!--en:1d00be30-->
| $\mathbf A$; $\lambda_j=a_j+\mathrm i\,b_j$; $\mathbf V$, $\boldsymbol\Lambda$ | 선형 벡터장 $\dot{\mathbf x}=\mathbf A\mathbf x$ 의 행렬; 그 고윳값들; 고유벡터 행렬과 고윳값 대각 행렬 | :numref:`sec_mdl-odes-solvers` |

<!--en:4fe1fce3-->
| $\lambda$ | $\mathbf A$ 또는 야코비 행렬의 고윳값; 역시간 샘플러에서는 주입하는 잡음 진폭 배수 $\lambda g$ | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:6d5a6d1a-->
| $\mathbf K$ | 회전 $\dot{\mathbf x}=\mathbf K\mathbf x$ 의 행렬 $\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ | :numref:`sec_mdl-odes-solvers` |

<!--en:0435ba08-->
| $\mathbf J$ | $\mathbf f$ 의 야코비 행렬 | :numref:`sec_mdl-odes-solvers` |

<!--en:010cff50-->
| $\mathbf x^\star$ | 벡터장의 고정점 $\mathbf f(\mathbf x^\star)=\mathbf 0$; 그레이디언트 흐름에서는 손실의 임계점 | :numref:`sec_mdl-odes-solvers` |

<!--en:f0264de4-->
| $\mathbf u(t)$, $\mathbf B$ | $\dot{\mathbf x}=\mathbf A\mathbf x+\mathbf B\mathbf u(t)$ 에서의 입력과 입력 행렬 | :numref:`sec_mdl-odes-solvers` |

<!--en:39bf118f-->
| $h$, $t_n=nh$, $\mathbf x_n$ | 스텝 크기(:numref:`sec_mdl-sdes` 및 :numref:`sec_mdl-fokker-planck-probability-flow` 에서는 $\Delta t$ 로 표기), 시간 격자, $t_n$ 에서의 상태(정확한 해 또는 솔버 반복점) | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-euler-runge-kutta` |

<!--en:1ec22aa7-->
| $\bar{\mathbf A}$, $\bar{\mathbf B}$ | 구간 $h$ 동안 입력을 고정했을 때의 정확한 스텝 $\mathbf x_{n+1}=\bar{\mathbf A}\mathbf x_n+\bar{\mathbf B}\mathbf u_n$ | :numref:`sec_mdl-odes-solvers` |

<!--en:13ffa0e2-->
| $R(z)$, $z=h\lambda$ | 솔버의 안정성 함수 | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:faee3d21-->
| $\varepsilon_n$ | 전역 오차 $\lVert\mathbf x_n-\mathbf x(t_n)\rVert$ | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:abda2338-->
| $\mathcal L$, $\eta$, $\mathbf H$ | 손실, 학습률, 헤세 행렬 | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-euler-runge-kutta` |

<!--en:303f859c-->
| $N$ | 최종 시각까지의 총 스텝 수: $Nh=T$ 인 솔버 스텝 $n=1,\ldots,N$(처음 두 절에서는 이 총개수도 $n$ 으로 표기); :numref:`sec_mdl-score-matching-diffusion-flow` 에서는 DDPM의 잡음 수준 $t=1,\ldots,N$ 도 가리킴 | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:cd91af6e-->
| $\boldsymbol\theta$ | 신경망 매개변수 | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:80068c08-->
| $\mathbf a(t)$ | 수반 상태 | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:7240586f-->
| $p_t$ | 시각 $t$ 에서의 상태 밀도 | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:4bc87d8f-->
| $\boldsymbol\epsilon$ | :numref:`sec_mdl-neural-odes-cnf` 에서는 대각합 추정량의 무작위 프로브; :numref:`sec_mdl-sdes` 부터는 $\mathbf x_t=\alpha_t\mathbf x_0+\sigma_t\boldsymbol\epsilon$ 의 표준 가우스 잡음(:numref:`sec_mdl-flow-matching-transport` 에서는 잡음 끝점 $\mathbf x_1$ 로도 표기) | :numref:`sec_mdl-neural-odes-cnf`; :numref:`sec_mdl-sdes` |

<!--en:5d65b758-->
| $\mathbf X_t$ (1차원에서는 $X_t$) | 시각 $t$ 에서의 확률과정 상태(확률변수); $\mathbf x$ 는 그 실현값 | :numref:`sec_mdl-sdes` |

<!--en:67e1a8a6-->
| $\mathbf W_t$ | 브라운 운동 | :numref:`sec_mdl-sdes` |

<!--en:38783c60-->
| $g$, $g(t)$; $\mathbf G$ | SDE의 잡음 진폭(확산 계수, 상수 또는 시간 의존); 잡음 행렬 | :numref:`sec_mdl-sdes` |

<!--en:7745aba9-->
| $\theta$ | OU 과정 $dX=-\theta X\,dt+g\,dW$ 의 감쇠율; :numref:`sec_mdl-neural-odes-cnf` 의 스칼라 예제에서는 $\dot x=\theta x$ 의 매개변수 | :numref:`sec_mdl-neural-odes-cnf`; :numref:`sec_mdl-sdes` |

<!--en:b708859e-->
| $\alpha_t$, $\sigma_t$ | $\mathbf X_0$ 이 주어졌을 때 $\mathbf X_t$ 의 평균 계수와 표준 편차; $\sigma_t$ 는 잡음 수준 | :numref:`sec_mdl-sdes` |

<!--en:9116a1ed-->
| $\phi$ | 상태의 매끄러운 함수: 이토 보조정리의 함수이자 포커–플랑크 방정식 유도의 검정 함수(다른 곳에서는 각도) | :numref:`sec_mdl-sdes` |

<!--en:fcaf06cd-->
| $\psi$ | 벡터 미적분 예비절의 매끄러운 스칼라장 | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d47a0041-->
| $\mathbf s_t=\nabla\log p_t$; $\mathbf s_{\boldsymbol\theta}$ | 스코어; 학습된 스코어 | :numref:`sec_mdl-fokker-planck-probability-flow`; :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0d1ec1c3-->
| $\mathbf u_t$; $\mathbf u_{\boldsymbol\theta}$ | $p_t$ 를 수송하는 속도(확률 흐름 속도로, 입력 $\mathbf u(t)$ 와는 무관); 학습된 속도 | :numref:`sec_mdl-fokker-planck-probability-flow`; :numref:`sec_mdl-flow-matching-transport` |

<!--en:89139d0b-->
| $\mathbf j$ | 확률류(probability current) | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:fff21276-->
| $\bar t=T-t$ | 역전 시계 | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:2518d8d3-->
| $w_k$, $r_k(\mathbf x)$, $v_k$ | 혼합 가중치, 책임도, 성분 분산 | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d7526930-->
| $\beta(t)$; $\beta_t$, $\bar\alpha_t$ | 분산 보존 SDE의 비율; DDPM의 잡음 스케줄($\beta(t)$ 에 스텝을 곱한 정도의 값으로 :numref:`sec_mdl-sdes` 에서는 $\beta_k$ 로 표기) 및 누적곱 $\bar\alpha_t=\prod_{s\le t}(1-\beta_s)$(이 장의 $\alpha_t^2$ 에 해당) | :numref:`sec_mdl-sdes`; :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:c6687a99-->
| $\bar{\mathbf x}_t$, $\bar\sigma_t$ | DDIM 좌표: 재스케일링된 점 $\mathbf x_t/\sqrt{\bar\alpha_t}$ 과 신호 대비 잡음비 $\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}$ | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0175a508-->
| $w(t)$; $\gamma$ | 손실에서 잡음 수준 $t$ 의 가중치; 가이던스 스케일 | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:32b140c1-->
| $\pi$ | 결합(coupling): 데이터와 잡음 쌍의 결합 분포(짝짓기라고도 부름) | :numref:`sec_mdl-flow-matching-transport` |

<!--en:cc94fe75-->
| $\mathrm i$, $\mathbf I$ | 허수 단위(직립체), 항등 행렬 | 장 전체 |

<!--en:109c4cb5-->
동역학: 미분방정식, 확률 흐름 및 수송<br>**ODE와 솔버 · 신경망 ODE · 이토 SDE · 포커–플랑크 PDE · 스코어 매칭 · 플로 매칭**

<!--en:525812b2-->
::: {.slide title="딥러닝에 연속 시간 동역학이 필요한 이유"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:739b4546-->
- **오일러 스텝으로서의 아키텍처와 옵티마이저:** ResNet 블록 $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}(\mathbf{x}_l)$($h=1$)과 경사 하강법 $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla\mathcal{L}$($h=\eta$)은 ODE의 전진 오일러 스텝이며 $\eta < 2/\lambda_{\max}(\mathbf{H})$ 상한에 묶입니다.

<!--en:d38a9c2d-->
- **잡음 역전을 통한 생성 샘플링:** 브라운 충격($\sim \sqrt{dt}$)을 더하면 포커–플랑크 PDE를 따라 $p_t(\mathbf{x})$ 가 결정론적으로 매끄러워지며, 이를 역전시켜 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 에서 $p_{\text{data}}$ 로 되돌릴 수 있습니다.

<!--en:52e627fa-->
::: {.slide title="§{num:chap_mdl-dynamics}장의 3단계 수학 로드맵"}

<!--en:c8dfc67f-->
[장의 구성]{.kicker}

<!--en:6cc56c3f-->
- **1단계: 결정론적 ODE와 흐름 ( §§{sec_mdl-odes-solvers}–§{num:sec_mdl-neural-odes-cnf}):** 피카르–린델뢰프 유일성, 행렬 지수 함수 $e^{\mathbf{A}t}$, 룽게–쿠타 안정성 $R(h\lambda)$, 연속 수반 ODE 및 리우빌 대각합 규칙 $\frac{d}{dt}\log p_t = -\operatorname{tr}\mathbf{J}$.

<!--en:fd6d1ff6-->
- **2단계: 확률 미적분학과 밀도 흐름 ( §§{sec_mdl-sdes}–§{num:sec_mdl-fokker-planck-probability-flow}):** 이차 변분 $(dW)^2 = dt$, 이토 보조정리, OU 가우스 커널, 포커–플랑크 PDE, Anderson 역시간 SDE 및 확률 흐름 ODE.

<!--en:6aa66c40-->
- **3단계: 생성 벡터장 학습 ( §§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}):** Vincent 디노이징 스코어 매칭, Tweedie 공식, DDPM/DDIM, 조건부 플로 매칭 및 리플로(Reflow).

<!--en:23ef19e0-->
::: {.slide title="장 전체를 관통하는 핵심 진행 벤치마크"}

<!--en:05adf916-->
[교육적 흐름]{.kicker}

<!--en:eee4fa07-->
- **선형 및 강성 ODE:** 평면 나선 흡수점($\lambda = -0.5 \pm \mathrm{i}$)과 강성 2모드 감쇠($\mathrm{diag}(-50, -1)$)로 $e^{\mathbf{A}t}$, RK4 차수, 수반 방정식, 양해법 스텝 천장을 검증합니다.

<!--en:0f0792e5-->
- **확률 및 다봉 벤치마크:** Ornstein–Uhlenbeck SDE($dX = -\theta X\,dt + g\,dW$)와 이봉 가우스 혼합으로 정확한 전이 커널, 스코어, 역시간 SDE, DDIM 스트라이드를 검증합니다.

<!--en:83aba0c8-->
- **2차원 수송 벤치마크:** $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 과 짝지은 두 초승달(two-moons) 분포로 교차 선분, CFM 바닥선 $C$, 리플로 직선화를 검증합니다.

<!--en:3cbdd1b1-->
::: {.slide title="통합 방정식: 입자, 밀도, 시간 역전"}

<!--en:39418420-->
[핵심 사전]{.kicker}

<!--en:9e3e68f4-->
- **순방향 및 역방향 SDE:** $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ 는 $d\mathbf{X} = [\mathbf{f} - g^2\nabla\log p_t]\,dt + g\,d\bar{\mathbf{W}}$ 를 통해 시간 역전됩니다.

<!--en:30d78ab6-->
- **결정론적 확률 흐름 ODE:** $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\nabla\log p_t(\mathbf{x})$ 는 모든 주변 분포 $p_t(\mathbf{x})$ 를 공유합니다.

<!--en:ea5f1305-->
- **핵심 항등식:** $\tfrac12 g^2\Delta p_t = \nabla\cdot(p_t \cdot \tfrac12 g^2\nabla\log p_t)$ 로 다시 쓰면 라플라시안 확산이 스코어 벡터장을 따르는 결정론적 수송으로 바뀝니다.

<!--en:09587a8c-->
::: {.slide title="선수 지식 및 §{num:chap_mdl-dynamics}장 읽기 경로"}

<!--en:123f19cf-->
[학습 가이드]{.kicker}

<!--en:dcabe51c-->
- **수학적 선수 지식:** 고윳값 분해와 스펙트럼 노름(§{chap_mdl-linear-algebra}), 다변수 야코비 행렬·발산·부분적분(§{chap_mdl-calculus}), 가우스 조건부 기댓값(§{chap_mdl-probability-statistics}). 측도론은 필요하지 않습니다.

<!--en:f4de0fea-->
- **최적화 및 SSM 경로 (§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}):** 상태 공간 모델(Mamba/S4)의 정확한 영차 유지 이산화, 모멘텀의 비정규 과도 성장, 경사 하강법의 수치 강성을 다룹니다.

<!--en:07b6eb34-->
- **확산 및 플로 모델 속성 경로:** 흐름과 룽게–쿠타 솔버는 **§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}**, 이토 보조정리와 Ornstein–Uhlenbeck 커널은 **§{sec_mdl-sdes}**, 역시간 SDE와 확률 흐름 ODE는 **§{sec_mdl-fokker-planck-probability-flow}**, 스코어 및 플로 매칭은 **§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}**을 읽으십시오.

<!--en:6fc2ec71-->
- **선택 심화 주제:** 이미지 생성으로 곧장 향하는 첫 독해에서는 연속 수반 기법(**§{sec_mdl-neural-odes-cnf}**)과 Wasserstein 최적 수송 이론(**§{sec_mdl-flow-matching-transport}**)을 건너뛰어도 됩니다.
