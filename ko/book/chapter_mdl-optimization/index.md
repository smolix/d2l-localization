<!--en:16ebb42e-->
# 최적화

<!--en:38ad263e-->
이 책에 등장하는 모든 신경망은 동일한 기본 루프로 훈련됩니다. 즉, 손실의 그레이디언트를 계산하고 그 반대 방향으로 한 스텝 이동한 뒤 이를 반복합니다. :numref:`chap_optimization` 에서는 실제 신경망 위에서 모멘텀, 적응적 스텝 크기, 학습률 스케줄이 이 루프에 어떤 역할을 하는지 경험적으로 살펴보았지만, 세 가지 질문은 열린 채로 남았습니다. 왜 학습률에는 넘을 수 없는 엄격한 상한이 존재할까요? 왜 그 상한보다 충분히 안전한 스텝 크기에서도 진행이 답답할 만큼 느려질 수 있을까요? 그리고 왜 그레이디언트 잡음은 훈련 실행이 최소점에 완전히 안착하지 못하게 가로막을까요?

<!--en:8b34c7c6-->
최적화 이론은 이 세 질문을 각각 목적 함수의 기하학과 연결합니다. 가장 가파른 곡률은 안전한 최대 스텝 크기를 정하고, 가장 가파른 곡률과 가장 완만한 곡률의 비율은 반복 횟수를 정하며, 볼록성은 정류점이 전역 최적점인지 여부를 결정합니다. 이 장 전반에서 한 방향이 다른 방향보다 천 배 더 가파른 좁은 그릇 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 로 거듭 돌아올 것입니다. 가파른 벽을 따라 안전하게 유지되는 스텝 크기는 완만한 계곡 바닥을 따라서는 반복해를 거의 움직이지 못합니다. :numref:`chap_optimization` 에서 실전 기법과 측정에 초점을 맞추었다면, 이 장은 그 기저에 놓인 기하학과 완결된 증명을 제공합니다.

<!--en:209bc91b-->
이 장은 세 부분으로 전개됩니다. 정확한 그레이디언트 아래에서 :numref:`sec_mdl-gradient-based-optimization` 에서는 스텝 크기 상한과 반복 횟수를 증명하고 모멘텀이 어떻게 곡률 비율을 그 제곱근으로 대체하는지 보이며, :numref:`sec_mdl-convexity` 에서는 언제 정류점이 전역 최소점이 되는지 확립합니다. 그 사이에 자리한 :numref:`sec_mdl-curvature-methods` 에서는 곡률을 적극적으로 모델링하는 뉴턴 방법, 준뉴턴법, 신뢰 영역 기법을 다룹니다. 이어서 잡음이 섞인 그레이디언트로 넘어가 :numref:`sec_mdl-stochastic-gradient-methods` 에서는 왜 고정 스텝 SGD가 스텝 크기에 비례하는 잡음 바닥에서 멈춰 서는지 보이고, :numref:`sec_mdl-adaptive-stochastic-methods` 에서는 좌표별 스케일링과 AdamW를 헤비볼 모멘텀과 공정하게 비교합니다. 마지막으로 :numref:`sec_mdl-constrained-optimization-duality` 및 :numref:`sec_mdl-lagrangian-duality` 에서는 노름 예산(:numref:`sec_weight_decay`) 이면에 놓인 KKT 조건, 사영, 근접 스텝, 쌍대성 이론을 전개하고, :numref:`sec_mdl-numerical-stability-conditioning` 에서는 부동 소수점 정밀도, 상쇄 오차, 조건수(:numref:`sec_numerics`)를 분석합니다.

<!--en:a64aa2fc-->
독자가 그레이디언트와 헤세 행렬(:numref:`sec_mdl-multivariable_calculus`) 및 고윳값 분해(:numref:`sec_mdl-eigendecompositions`)에 익숙하다고 가정합니다. 심층 신경망의 손실은 전역적으로 매끄럽지도 볼록하지도 않으므로, 이 장의 정리들은 각 절에서 한계를 명시하는 국소 모델 역할을 합니다. 내부점 기법과 연산자 분할 기법은 :numref:`sec_mdl-optimization-further-reading` 에서 개관합니다.

<!--en:5f1d3268-->
## 표기법 {.unnumbered}

<!--en:b82469ac-->
이 장 전반에서는 :numref:`tab_mdl-opt-notation` 에 요약된 표기 관례를 따릅니다. 각 절은 가장 자주 쓰는 기호를 다시 명시하며, 특정 절에서만 쓰이는 표기는 처음 등장할 때 소개합니다.

<!--en:a81b9720-->
:최적화 장의 기호 목록. 별표 $\star$ 는 최적값을, 애스터리스크 $*$ 는 볼록 켤레를 나타낸다. 행렬과 벡터는 굵은 글씨로 표기한다.

<!--en:204b3fa2-->
| 기호 | 의미 |

<!--en:49e186c6-->
| $f$, $\ell(\mathbf{w})$ | 목적 함수; 가중치의 함수로 본 훈련 손실 |

<!--en:df138c29-->
| $\mathbf{x}^\star$, $f^\star$ | 최소화점과 최솟값 |

<!--en:24179639-->
| $\nabla f$, $\nabla^2 f$, $\mathbf{g}_k$ | 그레이디언트, 헤세 행렬; 스텝 $k$ 에서 사용된 그레이디언트(또는 확률적 그레이디언트) |

<!--en:c5aa368b-->
| $L$, $\mu$ | 매끄러움 상수와 강볼록 상수, $\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$ |

<!--en:95d715eb-->
| $\kappa = L/\mu$; $\kappa(\mathbf{A})$ | 문제의 조건수; 행렬의 조건수 $\sigma_{\max}(\mathbf{A})/\sigma_{\min}(\mathbf{A})$ |

<!--en:ed4d4734-->
| $\lambda_i$, $\lambda_{\max}(\mathbf{A})$ | 헤세 행렬 또는 이차함수 행렬 $\mathbf{A}$ 의 고윳값 |

<!--en:e8b62e6e-->
| $\eta$, $\beta$ | 스텝 크기(학습률); 모멘텀 계수 |

<!--en:fea0fdff-->
| $k$, $t$ | 반복 인덱스; 적응적 기법에서의 옵티마이저 스텝 |

<!--en:87b65958-->
| $\epsilon$ | 목표 정확도; Adam에서는 나눗셈을 유한하게 유지하는 상수 |

<!--en:d63c6b79-->
| $n$, $d$, $\mathcal{B}$, $b$ | 예제 수; 변수 개수; 미니배치와 그 크기 |

<!--en:5aaef151-->
| $\boldsymbol{\Sigma}$ | 예제별 그레이디언트의 공분산 행렬 |

<!--en:78ad6c38-->
| $\mathbf{m}_t$, $\mathbf{v}_t$; $\beta_1$, $\beta_2$ | Adam의 1차 및 2차 모멘트 추정치; 각각의 감쇠율 |

<!--en:d73d4dd2-->
| $\mathbf{P}$ | 선조건자: 스텝은 $-\eta\,\mathbf{P}^{-1}\mathbf{g}$ |

<!--en:4f3048e3-->
| $g_i$, $h_j$ | 부등식 제약 조건 $g_i(\mathbf{x}) \le 0$; 등식 제약 조건 $h_j(\mathbf{x}) = 0$ |

<!--en:ca9eefa8-->
| $\lambda$, $\nu$ | 부등식 및 등식 제약 조건의 승수; $\lambda$ 는 감쇠 항 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 의 가중치로도 쓰임 |

<!--en:ff8754d1-->
| $\mathcal{L}$, $q$ | 라그랑주 함수; 쌍대 함수 |

<!--en:4cce05c1-->
| $p^\star$, $d^\star$ | 주 문제와 쌍대 문제의 최적값 |

<!--en:0578cae4-->
| $f^*$ | $f$ 의 볼록 켤레 |

<!--en:a986ab6b-->
| $\Pi_C$, $\mathrm{prox}_\psi$ | 집합 $C$ 위로의 유클리드 사영; $\psi$ 의 근접 연산자 |

<!--en:d6b729a4-->
| $u$, $\varepsilon_{\mathrm{mach}}$ | 부동 소수점 형식의 단위 반올림 오차와 기계 엡실론, $u = \varepsilon_{\mathrm{mach}}/2$ |

<!--en:4901a14e-->
딥러닝을 위한 수학: 최적화<br>**매끄러움 · 조건수 · 모멘텀 · 곡률 · 볼록성 · 확률적 잡음 · 선조건화 · 쌍대성 · 수치 안정성**

<!--en:6c116032-->
::: {.slide title="모든 훈련 루프가 남겨 두는 세 가지 질문"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:5e9d67b7-->
- **왜 엄격한 스텝 크기 상한이 있는가?** 가장 가파른 방향을 따라 $2/L$ 을 넘어 이동하면 계곡 벽을 지나쳐 손실이 오히려 증가한다.

<!--en:127c121a-->
- **왜 안전한 스텝은 기어가듯 느린가?** 곡률이 $\kappa = L/\mu$ 배 차이 나면 가장 가파른 벽이 $\eta$ 를 제한하는 동안 가장 완만한 방향은 정체된다.

<!--en:35f258cb-->
- **왜 미니배치 잡음은 $f^\star$ 위에서 멈추는가?** 고정 스텝 SGD는 손실이 $\propto \eta\sigma^2/b$ 인 정상 잡음 공 안에 안착한다.

<!--en:ee854171-->
::: {.slide title="관통 벤치마크: 불량 조건의 계곡"}

<!--en:311edefe-->
[관통 예제]{.kicker}

<!--en:1bc16447-->
모든 정리를 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$($\mu = 1, L = 1000, \kappa = 1000$) 위에서 검증한다:

<!--en:278d6061-->
- **1차 기법 스케일링:** 고정 스텝 GD는 $6{,}908$ 스텝($O(\kappa)$)이 걸리는 반면, 헤비볼 및 네스테로프 모멘텀은 $315$–$508$ 스텝($O(\sqrt{\kappa})$)이 걸린다.

<!--en:c7a78c17-->
- **선조건화 대 회전:** 정확한 뉴턴 방법은 $1$ 스텝 만에 끝난다. 축 정렬된 Adam은 GD가 $6{,}160$ 스텝 걸리는 $f < 10^{-8}$ 기준에 $22$–$48$ 스텝 만에 도달하지만, $45^\circ$ 회전은 대각 스케일링을 무력화한다.

<!--en:09955639-->
- **확률적 잡음 바닥:** 고정 스텝 SGD($\eta = 10^{-3}, \sigma^2 = 1$)는 손실 $7.5 \times 10^{-4}$ 에서 정체된다.

<!--en:df538ea7-->
::: {.slide title="§{num:chap_mdl-optimization}장의 구조: 세 가지 핵심 파트"}

<!--en:99e0030a-->
[장 로드맵]{.kicker}

<!--en:e26d048f-->
- **파트 I: 정확한 그레이디언트와 기하학(§§{sec_mdl-gradient-based-optimization}–§{num:sec_mdl-convexity}):** $L$-매끄러움 하강 보조정리, $\kappa$ 대 $\sqrt{\kappa}$ 모멘텀 법칙, 뉴턴/BFGS/신뢰 영역 기법 및 볼록성 보장.

<!--en:f19071c4-->
- **파트 II: 확률적 및 적응적 기법(§§{sec_mdl-stochastic-gradient-methods}–§{num:sec_mdl-adaptive-stochastic-methods}):** $1/b$ 분산 법칙, 정상 잡음 바닥, Robbins–Monro 스케줄, AdamW 및 행렬 선조건화(K-FAC, Muon).

<!--en:d86b44fa-->
- **파트 III: 제약 조건, 쌍대성 및 수치 안정성(§§{sec_mdl-constrained-optimization-duality}–§{num:sec_mdl-numerical-stability-conditioning}):** KKT 조건, 사영, 근접 ISTA, Fenchel 쌍대성 및 부동 소수점 조건수.

<!--en:8a49cc84-->
::: {.slide title="핵심 수학적 양과 표기법"}

<!--en:edb10563-->
[표기법 참조]{.kicker}

<!--en:77ffc341-->
- **곡률과 조건수:**
  - $L$, $\mu$: 매끄러움 상한과 강볼록 하한, $\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$.
  - $\kappa = L/\mu$: 문제 조건수; 행렬 $\mathbf{A}$ 에 대해서는 $\kappa(\mathbf{A}) = \sigma_{\max}(\mathbf{A})/\sigma_{\min}(\mathbf{A})$.
  - $\mathbf{P}$: 스텝을 $-\eta \mathbf{P}^{-1}\mathbf{g}_k$ 로 재스케일링하는 선조건자 행렬.

<!--en:931f118c-->
- **확률적 및 적응적 상태:**
  - $\boldsymbol{\Sigma}$, $b$: 예제별 그레이디언트 공분산과 미니배치 크기(잡음 전력 $\operatorname{tr}\boldsymbol{\Sigma}/b$).
  - $\mathbf{m}_t, \mathbf{v}_t$: 감쇠율 $\beta_1, \beta_2$ 를 갖는 1차 및 2차 모멘트 이동 평균.

<!--en:982b93c9-->
- **제약 조건, 쌍대성 및 연산자:**
  - $g_i(\mathbf{x}) \le 0$, $h_j(\mathbf{x}) = 0$: 승수 $\lambda_i \ge 0$ 및 $\nu_j$ 를 갖는 부등식 및 등식 제약 조건.
  - $\mathcal{L}$, $q$, $p^\star$, $d^\star$: 라그랑주 함수, 쌍대 함수, 주 최적값, 쌍대 최적값($d^\star \le p^\star$).
  - $f^*$, $\Pi_C$, $\mathrm{prox}_\psi$: 볼록 켤레, $C$ 위로의 유클리드 사영, 근접 연산자.

<!--en:bbf53d98-->
- **부동 소수점 정밀도:**
  - $\varepsilon_{\mathrm{mach}} = 2^{-p}$, $u = 2^{-p-1}$: 가수 비트 $p$ 개에 대한 기계 엡실론과 단위 반올림 오차.

<!--en:15d021a2-->
::: {.slide title="이 장을 읽는 법"}

<!--en:123f19cf-->
[학습 가이드]{.kicker}

<!--en:b0bf7ff5-->
- **필수 핵심(§{sec_mdl-gradient-based-optimization} & §{sec_mdl-convexity}):** $2/L$ 스텝 상한, $\sqrt{\kappa}$ 모멘텀 가속, 접평면 하한, 옌센 부등식, 전역 수렴 속도를 위해 여기서 시작한다.

<!--en:cd160025-->
- **딥러닝 주력 도구(§{sec_mdl-stochastic-gradient-methods} & §{sec_mdl-adaptive-stochastic-methods}):** 이어서 SGD 잡음 바닥, 코사인/WSD 스케줄, Adam 스케일 불변성, 분리된 AdamW, Muon을 읽는다.

<!--en:a87c8e25-->
- **필요에 따라 찾아보는 심화 주제(§{sec_mdl-curvature-methods}, §§{sec_mdl-constrained-optimization-duality}–§{num:sec_mdl-numerical-stability-conditioning}):** L-BFGS/신뢰 영역, KKT/사영/ISTA, Fenchel 쌍대성, `bf16` 수치 안정성을 다룰 때 참고한다.
