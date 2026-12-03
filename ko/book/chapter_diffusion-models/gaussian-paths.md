<!--en:a7b5ef60-->
# 가우스 경로: 확산과 플로 매칭

<!--en:e59b98e2-->
:numref:`sec_diffusion-denoising` 에서 확인했듯 단일 잡음 수준 $\sigma$ 만으로는 혼합과 선명한 생성을 동시에 달성할 수 없습니다. 작은 $\sigma$ 에서는 랑주뱅 연쇄가 초기 모드에 갇히고, 큰 $\sigma$ 에서는 모드 사이를 잘 오가지만 심하게 블러링된 밀도를 샘플링하기 때문입니다. 해결책은 연속적인 *가우스 경로*(Gaussian path) $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ 을 따라 $t = 0$ 의 데이터 분포를 $t = 1$ 의 단위 가우스 분포에 연결한 뒤 높은 잡음에서 출발해 잡음 0까지 걸어 내려오는 것입니다.

<!--en:43450d3c-->
디노이징 확산 확률 모델(DDPM) :cite:`ho2020denoising`, 스코어 기반 모델 :cite:`song2019generative,song2021score`, 플로 매칭 :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023` 은 모두 최소제곱 회귀를 통해 $t \in [0, 1]$ 의 모든 수준에 걸쳐 단일 시간 조건부 신경망을 훈련합니다. 흔히 쓰이는 모든 훈련 타깃(깨끗한 점 $\mathbf{x}_0$, 잡음 $\boldsymbol\epsilon$, 스코어 $\nabla \log p_t(\mathbf{x}_t)$, 속도 $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$, 각속도 $\mathbf{v} = \alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$)은 $\mathbf{x}_t$ 와 사후 평균 $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 의 아핀 함수이므로, 어느 한 타깃으로 훈련된 신경망은 나머지 모든 타깃을 결정합니다. 이 절에서는 표준 가우스 경로들과 공통 시계인 *로그 신호 대 잡음비*(log signal-to-noise ratio, log-SNR)를 정의하고, 정확한 스코어 위에서 어닐링된 랑주뱅 샘플링을 검증하며, 조건부 플로 매칭과 타깃 변환 사전을 유도한 뒤 3-모드 혼합 분포의 정확한 손실 하한선과 훈련된 신경망을 대조합니다.

<!--en:117b7e12-->
## 데이터에서 잡음으로 가는 경로

<!--en:3c6efd83-->
모든 잡음 수준을 차례로 거치려면 각 수준에 시간 레이블을 붙여 일렬로 세워야 합니다.

<!--en:253436b9-->
### 신호, 잡음 및 로그 신호 대 잡음비(log-SNR)

<!--en:befcb7b0-->
앞 절의 잡음 섞인 점 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ 은 $\sigma$ 가 시간에 따라 자라나면 하나의 경로가 됩니다. 이 경로는 데이터 크기를 그대로 둔 채 데이터가 무시할 수 있을 만큼 작아질 때까지 잡음을 키웁니다. 분산이 끝없이 커지기 때문에 이를 *분산 폭발*(variance-exploding, VE) 경로라 부릅니다. 이 경로 위의 신경망은 잡음과 함께 크기가 커지는 입력을 받아야 하므로, 하나의 가중치 집합이 크기 1인 입력과(Song과 Ermon의 CIFAR-10 모델의 경우) 그보다 50배 큰 입력을 동시에 처리해야 합니다. 그래서 대부분의 모델은 잡음이 커질수록 데이터를 축소해 모든 입력을 단위 크기 근처로 유지합니다. *가우스 경로*는 $t \in [0, 1]$ 위에서 정의된 함수 쌍 $\alpha_t$, $\sigma_t$ 로 잡음이 섞인 점을 다음과 같이 정의합니다.

<!--en:cef8d225-->
출발점은 $(\alpha_0, \sigma_0) = (1, 0)$ 입니다. VE 경로와 달리 널리 쓰이는 두 경로는 순수 잡음인 $(\alpha_1, \sigma_1) = (0, 1)$(또는 그에 아주 가까운 값)에서 끝납니다.

<!--en:8c9c9e7e-->
DDPM :cite:`ho2020denoising` 의 *분산 보존*(variance-preserving, VP) 경로는 $\alpha_t^2 + \sigma_t^2 = 1$ 을 유지하므로 단위 분산을 가진 데이터가 내내 단위 분산을 유지합니다. $\beta_{\min} = 0.1$ 에서 $\beta_{\max} = 20$ 까지 선형으로 증가하는 감쇠율 $\beta(t) = \beta_{\min} + (\beta_{\max} - \beta_{\min})\, t$ 가 데이터를 잊어버리는 속도를 정합니다. 매 미소 시간 $dt$ 마다 신호 분산이 비율 $\beta(t)\, dt$ 만큼 줄어들므로, 살아남는 비율은 적분된 감쇠율에 음수를 취한 지수 함수가 됩니다:

<!--en:ab10fa46-->
$0.1$ 과 $20$ 이라는 숫자는 임의로 고른 것이 아닙니다. DDPM의 첫 스텝과 마지막 스텝 분산인 $10^{-4}$ 과 $0.02$ 에 전체 스텝 수 $1{,}000$ 을 곱한 값이며, 다음 소절에서 이산 스텝들이 어떻게 연속 감쇠율이 되는지 살펴봅니다. 경로 끝에서 $\bar\alpha_1 = e^{-10.05} \approx 4 \cdot 10^{-5}$ 이므로 실용적인 모든 목적에서 순수 잡음과 다름없습니다. 시간을 따라 한 점을 추적하면 VP 경로는 원점으로 끌려가는 무작위 보행인 Ornstein–Uhlenbeck 과정(:numref:`sec_mdl-ornstein-uhlenbeck`)을 점점 빨라지는 시계 위에서 수행합니다. 복원 인력과 잡음 분산 모두 $\beta(t)$ 에 비례하는데, 이 값이 출발점보다 끝점에서 200배 더 크기 때문입니다.

<!--en:163cbdaa-->
플로 매칭과 정류 흐름(Rectified Flow) :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023` 의 *선형 경로*(linear path)는 각 깨끗한 점에서 잡음까지 직선을 긋습니다:

<!--en:8c23b723-->
정확히 순수 잡음에서 끝나는 가장 단순한 경로이며, 각 표본은 자신의 직선을 따라 일정한 속력으로 이동합니다. 이 단순함 덕분에 선형 경로는 이 장의 기본 모델이자 2024년 이후 수많은 이미지 생성기 :cite:`Esser.Kulal.Blattmann.ea.2024` 의 표준 경로로 자리 잡았습니다.

<!--en:f286d3e4-->
서로 다른 두 경로가 서로 다른 시각에 디노이저에게 정확히 같은 정보를 줄 때는 언제일까요? 디노이저가 $\mathbf{x}_t$ 로부터 추론할 수 있는 내용은 오직 *로그 신호 대 잡음비*(log-SNR) $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ 로 측정되는 신호와 잡음의 비율에만 의존합니다. 이를 확인하기 위해 잡음 섞인 점에 $c = 1/(\alpha_t + \sigma_t)$ 를 곱해 봅시다. $c\alpha_t \mathbf{x}_0 + c\sigma_t \boldsymbol\epsilon$ 의 두 계수는 합이 1이므로, 그 결과는 시각 $\sigma_t/(\alpha_t + \sigma_t)$ 에서의 선형 경로 위의 점이며 신호 대 잡음비가 원래 점과 동일합니다. 알려진 상수를 곱하는 것은 정보를 전혀 잃지 않으므로 재스케일된 점은 $\mathbf{x}_t$ 와 똑같은 정보를 담고 있습니다.

<!--en:3f7ff6f1-->
따라서 같은 $\lambda$ 를 갖는 시각에서 읽은 두 경로는 깨끗한 점에 대해 동일한 정보를 담고 있으며, log-SNR은 모든 경로가 공유하는 보편 시계 역할을 합니다. 이 시계는 데이터의 $+\infty$ 에서 출발해 순수 잡음의 $-\infty$ 까지 내려갑니다. 선형 경로는 이 전 구간을 훑고, VP 경로는 $\lambda = -10$ 부근에서 멈춥니다. 결국 경로를 선택한다는 것은 이 공통 시계가 얼마나 빠르게 흐를지를 정하는 일이며, 훈련과 샘플링이 어느 구간에 시간을 집중할지를 결정합니다.

<!--en:ae0b988f-->
`GaussianPath`는 $\alpha_t$ 와 $\sigma_t$ 를 보관하고 log-SNR을 계산하며 $\mathbf{x}_t$ 를 추출합니다. 생성자 메서드들은 VP 경로, 선형 경로, 그리고 잠시 뒤에 만날 세 번째 경로인 코사인 경로를 만듭니다.

<!--en:fb556c3a-->
$t = 0.5$ 에서 선형 경로는 신호와 잡음을 똑같은 비율($\lambda = 0$)로 담고 있습니다. 같은 시각에 VP 경로는 어디쯤 가 있을까요?

<!--en:8dc7e12e-->
시간상 절반 지점에서 VP 경로는 이미 $\alpha = 0.28$, $\lambda \approx -2.5$ 로 대부분 잡음 상태이며, $t = 0.9$ 에서는 선형 경로가 신호의 10%를 유지하는 동안 고작 2%만 남깁니다. VP 경로는 $t = 0.26$ 부근에서 일찌감치 $\lambda = 0$ 을 통과하므로 전체 시간의 3/4을 잡음이 지배하는 구간에서 보냅니다 (:numref:`fig_diffusion-paths`).

<!--en:247b1a8c-->
![하나의 시계 위에 놓인 두 가우스 경로. (a) $\beta(t)$ 가 $0.1$ 에서 $20$ 까지 증가하는 분산 보존 경로와 선형 경로의 신호 계수 $\alpha_t$(실선) 및 잡음 계수 $\sigma_t$(점선)입니다. (b) $[-10, 10]$ 구간으로 클리핑한 두 경로의 log-SNR $\lambda_t$ 입니다. 분산 보존 경로가 잡음 지배 영역에 훨씬 일찍 도달합니다.](../img/mdl-diffusion-paths.svg)

<!--en:0828cb12-->
작은 이미지에서는 이러한 시간 배분이 낭비입니다. :citet:`Nichol.Dhariwal.2021` 의 연구에서는 한 변이 $32$ 나 $64$ 픽셀인 이미지의 경우 $t = 1$ 에 도달하기 한참 전에 이미지가 사라져 버리므로 DDPM 스케줄의 마지막 구간이 거의 기여하지 못한다는 점을 관찰했습니다. 이들이 제안한 *코사인 경로*(cosine path)는 데이터 근처의 작은 오프셋을 제외하면 $\alpha_t = \cos\frac{\pi t}{2}$, $\sigma_t = \sin\frac{\pi t}{2}$ 로 둡니다. 이 역시 VP 경로의 일종이지만 $\bar\alpha_t$ 가 중간 구간에서 거의 선형으로 감소하고 양 끝에서는 천천히 변하므로, 이미지가 이미 사라진 구간에서 허비하는 시간이 줄어듭니다.

<!--en:d3d09605-->
::: {.callout-important title="시간 규약(시계 방향)"}

<!--en:3405696a-->
이 책 전체에서 데이터는 $t = 0$, 잡음은 $t = 1$ 에 놓이며 모든 샘플러는 $t = 1$ 에서 $0$ 으로 내려갑니다. 플로 매칭 논문들은 시간을 반대 방향으로 둡니다 (:numref:`fig_mdl-dyn-time-conventions`). 해당 논문들의 $t$ 자리에 $1 - t$ 를 대입하고, 그들이 쓰는 잡음 $\mathbf{x}_0$ 를 $\boldsymbol\epsilon$ 으로, 데이터 $\mathbf{x}_1$ 을 $\mathbf{x}_0$ 로 읽으며 모든 속도의 부호를 뒤집으면 됩니다.

<!--en:d41b94e3-->
확산 모델 논문들은 같은 물리량을 여러 가지 표기법으로 적습니다. :numref:`tab_diffusion-notation` 에는 이 절부터 장 끝까지 사용하는 기호들과 주요 논문들의 표기를 참고용으로 함께 모았습니다. 처음 읽을 때는 건너뛰고 논문의 표기법이 헷갈릴 때 찾아보아도 좋습니다.

<!--en:4c3b244e-->
:확산 모델 장의 표기법 요약. 뒤쪽 절들에서 새로 등장하는 기호는 해당 위치에서 별도로 정의합니다.

<!--en:2b476dec-->
| 기호 | 의미 | 문헌 표기 |

<!--en:def4f6de-->
| $t \in [0, 1]$ | 경로를 따르는 시간: $0$ 이 데이터, $1$ 이 잡음 | 플로 매칭에서는 $t = 1$ 이 데이터; DDPM에서는 정수 스텝 |

<!--en:d072ade3-->
| $\mathbf{x}_0$, $\boldsymbol\epsilon$, $\mathbf{x}_t$ | 깨끗한 점, 표준 정규 잡음, 잡음이 섞인 점 | 플로 매칭에서는 데이터가 $\mathbf{x}_1$, 잡음이 $\mathbf{x}_0$ |

<!--en:088543ae-->
| $\alpha_t$, $\sigma_t$ | 경로의 신호 계수와 잡음 계수 | DDPM에서는 $\sqrt{\bar\alpha_t}$, $\sqrt{1 - \bar\alpha_t}$ (그들의 $\alpha_t$ 는 $1 - \beta_t$) |

<!--en:18f265d1-->
| $\bar\alpha_t = \alpha_t^2$, $\beta(t)$ | VP 경로의 제곱 신호 계수와 감쇠율 | |

<!--en:14ea50d1-->
| $k$, $T$, $\beta_k$ | DDPM 연쇄의 스텝, 전체 스텝 수, 스텝 $k$ 에서 추가되는 분산 | $k$ 대신 $t$ |

<!--en:da3d49e5-->
| $\lambda_t$ | log-SNR, $\log(\alpha_t^2 / \sigma_t^2)$ | VDM에서는 $-\gamma(t)$ |

<!--en:8a878b57-->
| $\sigma$, $\tilde\sigma_i$ | VE 경로의 잡음 수준; 사다리의 $i$ 번째 수준 | $\tilde\sigma_i$ 대신 $\sigma_i$ |

<!--en:18056bbe-->
| $p_t$, $\nabla \log p_t$ | $\mathbf{x}_t$ 의 밀도와 스코어 | |

<!--en:15afdbac-->
| $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol\epsilon}$ | $\mathbf{x}_t$ 가 주어졌을 때 $\mathbf{x}_0$ 와 $\boldsymbol\epsilon$ 의 사후 평균; 아래첨자 $\boldsymbol\theta$ 가 붙으면 신경망의 예측치 | $D_{\boldsymbol\theta}$ (디노이저), $\boldsymbol\epsilon_{\boldsymbol\theta}$ |

<!--en:4b025bf8-->
| $\mathbf{u}_t$, $\mathbf{u}_{\boldsymbol\theta}$ | 경로의 주변 속도; 이를 예측하는 신경망 | 플로 매칭에서는 반대 부호의 $u_t$, $v_t$ |

<!--en:f4675ca1-->
| $\mathbf{v}$ | $\alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$, $\mathbf{v}$-예측의 타깃 | |

<!--en:37344ce8-->
| $\pi_k$, $\boldsymbol\mu_k$, $s$ | 혼합 분포 성분의 가중치, 평균, 표준 편차(여기서 $k$ 는 성분 인덱스) | |

<!--en:a14e6867-->
### DDPM 연쇄

<!--en:ffadd2bb-->
VP 경로는 처음부터 연속 경로로 탄생한 것이 아닙니다. :citet:`ho2020denoising` 의 연구에서는 매 스텝 점을 조금 축소하고 약간의 잡음을 더하는 $T$ 개의 작은 스텝으로 이루어진 마르코프 연쇄를 정의했습니다:

<!--en:e0b3ac0d-->
여기서 $\boldsymbol\epsilon_k$ 는 서로 독립인 표준 정규 벡터이고 $\beta_k \in (0, 1)$ 은 스텝 분산입니다. 각 스텝은 단위 분산을 단위 분산으로 보내며, 잡음들이 독립인 가우스 분포이므로 $k$ 번의 스텝은 단 한 번의 추출로 합성됩니다:

<!--en:e5d22fe0-->
살아남은 신호 계수는 지금까지 거친 모든 스텝 인자들의 곱이 됩니다 (:numref:`sec_mdl-ddpm-discretized-sde` 에서 수학적 귀납법 증명을 다룹니다). 바로 이 닫힌 형태 덕분에 훈련 시 연쇄를 순차적으로 시뮬레이션할 필요가 없습니다. 임의의 $\mathbf{x}_k$ 는 $\mathbf{x}_0$ 로부터 가우스 잡음 한 번만 추출하면 바로 얻어집니다.

<!--en:212aee69-->
스텝들을 시각 $t_k = k/T$ 에 배치하고 $\beta_k = 1 - \bar\alpha_{t_k} / \bar\alpha_{t_{k-1}}$ 로 택하면 곱이 $\bar\alpha_{t_k}$ 로 망원 축약(telescoping)되어 이 연쇄는 격자 위에서 읽은 VP 경로와 정확히 일치합니다. 촘촘한 격자에서는 $\beta_k \approx \beta(t_k)/T$ 이므로 스텝 분산과 감쇠율은 각각 스텝당, 단위 시간당으로 센 동일한 물리량입니다. :numref:`fig_diffusion-forward-reverse` 에서 순방향 연쇄와 생성 시 실행되는 역방향 연쇄를 볼 수 있습니다.

<!--en:be27e92e-->
![확산 모델의 그래프 모델. 순방향 과정(위)은 데이터 $\mathbf{x}_0$ 에서 잡음 $\mathbf{x}_T$ 로 가는 고정된 가우스 전이 마르코프 연쇄이며, 역방향 과정(아래)은 신경망이 평균을 예측하는 학습된 가우스 전이 연쇄입니다.](../img/mdl-diffusion-forward-reverse.svg)

<!--en:403f6572-->
`grid`는 잡음에서 데이터까지 등간격 시각에서의 $\alpha$ 와 $\sigma$ 를 나열하며, 이 장 샘플러들의 기본 격자로 쓰입니다.

<!--en:b92badcf-->
$T = 1000$ 일 때 이 경로는 어떤 스텝 분산을 줄까요? $\beta_k \approx \beta(t_k)/T$ 로부터 첫 스텝에서는 약 $10^{-4}$, 마지막 스텝에서는 약 $0.02$ 를 예상할 수 있습니다. 격자는 잡음 끝에서부터 시각을 나열하므로 첫 원소들이 마지막 순방향 스텝에 해당합니다.

<!--en:ab9e594f-->
스텝 분산은 $1.1 \cdot 10^{-4}$ 에서 $0.0198$ 까지 자라며, $10^{-4}$ 에서 $0.02$ 까지 선형 증가하는 Ho 외의 스케줄과 매우 가깝습니다. 천 번의 스텝이 지나면 데이터의 $\sqrt{\bar\alpha_T} \approx 0.007$ 배만 살아남습니다.

<!--en:4d881b37-->
### 여러 잡음 수준에 걸친 어닐링

<!--en:465970f9-->
여러 잡음 수준을 차례로 거치는 보행은 과연 단일 수준이 해내지 못했던 일을 해낼까요? 블러링된 혼합 분포의 스코어는 정확히 알고 있으므로, 신경망을 전혀 훈련하기 전에 앞 절의 VE 경로를 따라 내려가며 이 아이디어부터 검증할 수 있습니다. 로그 스케일에서 $3$ 부터 $0.05$ 까지 등간격으로 배치한 열 개의 잡음 수준 $\tilde\sigma_i$ *사다리*(ladder)를 따라 새로운 가우스 잡음 $\boldsymbol\xi$ 와 함께 :numref:`sec_diffusion-denoising` 의 랑주뱅 업데이트 $\mathbf{x} \leftarrow \mathbf{x} + \tfrac{h}{2}\nabla \log p(\mathbf{x}) + \sqrt{h}\,\boldsymbol\xi$ 를 실행합니다. 각 수준은 이전 수준이 멈춘 지점에서 출발해 정확한 스코어 위에서 $100$ 스텝을 진행합니다. 스텝 크기 $h_i = 0.1\, \tilde\sigma_i^2$ 은 잡음 수준의 제곱에 비례해 줄어들므로 매 스텝 주입되는 잡음 $\sqrt{h_i} \approx 0.3\, \tilde\sigma_i$ 는 현재 블러 폭의 일정 비율로 유지됩니다.

<!--en:0ba4115e-->
대조군은 동일한 $1{,}000$ 스텝을 가장 미세한 수준 한 곳에서 앞 절의 스텝 크기 $h = 0.05$ 로 모두 소비합니다. 이 스텝 크기는 같은 수준에서 사다리가 쓰는 값보다 200배나 커서 대조군이 골짜기를 건널 기회를 최대한 부여합니다. 두 방법 모두 $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$ 에서 추출한 동일한 $2{,}000$ 개의 출발점에서 시작합니다. 아이디어가 옳다면 사다리는 가중치 $0.5$, $0.3$, $0.2$ 근처에 안착하고 대조군은 각각 1/3 근처에 머물 것입니다.

<!--en:01b045a9-->
사다리는 참 가중치로부터 약 $0.03$ 이내에 안착하며, 모든 모드에서 멀리 떨어진 이탈 표본 비율도 데이터 자체의 약 1%에 가까운 1%~2%에 머뭅니다. 반면 대조군은 각 모드 주위의 산포는 정확히 맞추지만 출발점의 가중치(각각 약 1/3)를 그대로 유지합니다. 모드 비율은 평활화된 밀도에 골짜기가 사라진 거친 수준에서 결정되고, 미세한 수준은 각 모드를 날카롭게 다듬기만 합니다. 확산 모델도 경로를 따라 똑같은 방식으로 역할을 분담합니다. 여기에는 신경망이 전혀 개입하지 않았으므로 이 실험은 순수하게 아이디어 자체를 검증한 것이며, 이후 실험에서 무엇인가 잘못된다면 그것은 신경망의 책임입니다.

<!--en:ecf581e1-->
이 *어닐링된 랑주뱅 동역학*(annealed Langevin dynamics)이 바로 이 계열의 첫 생성기인 :citet:`song2019generative` 의 잡음 조건부 스코어 신경망(NCSN)을 샘플링한 방법입니다. 단일 신경망이 잡음 수준을 입력으로 받아 사다리의 모든 수준에서 $\tilde\sigma_i^2$ 으로 가중된 디노이징 스코어 매칭으로 훈련됩니다 (:numref:`sec_mdl-score-based-generative-modeling`). 당시에는 잡음 수준, 스텝 크기, 스텝 수를 수작업으로 정해야 했으며 고차원에서는 이 조율이 매우 까다롭습니다 (:exref:`ex_gaussian-paths-ladder-spacing` 참조). 연속 경로는 열 개의 이산 수준을 연속체로 대체하며, 이제 단일 신경망이 그 모든 수준을 학습해야 합니다.

<!--en:11f4f331-->
## 주변 벡터장으로의 회귀

<!--en:ff244abe-->
단일 신경망이 경로의 모든 지점을 담당해야 합니다. 먼저 각 지점에서 신경망이 무엇을 학습해야 하는지 정한 뒤, 정답을 미리 알지 못해도 이를 가르칠 수 있는 회귀 목적 함수를 찾겠습니다.

<!--en:784ef711-->
### 조건부 타깃과 주변 벡터장

<!--en:846890c0-->
앞 절의 신경망은 단일 잡음 수준에서 스코어를 학습했고, Tweedie 공식을 통해 깨끗한 점의 사후 평균 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 를 함께 학습했습니다. 모든 시각에서 이 단일 대상이 스코어를 결정하고 잡음이 섞인 점이 어느 방향으로 움직여야 할지를 알려 줍니다. 다만 이 값은 전체 데이터 분포에 의존하며 미지의 값입니다. 반대로 깨끗한 점까지 조건으로 주어지면 문제는 자명해집니다. $\mathbf{x}_0$ 가 주어졌을 때 $\mathbf{x}_0$ 에 대한 최선의 추측은 $\mathbf{x}_0$ 자신이기 때문입니다.

<!--en:700fa94a-->
샘플러에게는 잡음이 섞인 점을 어느 방향으로 옮길지가 필요하므로 신경망에 그 값을 직접 묻기로 합시다. 깨끗한 점 하나와 잡음 표본 하나는 *조건부 속도*(conditional velocity) $\dot{\mathbf{x}}_t = \dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$ 으로 움직이며, 선형 경로에서 이는 상수 벡터 $\boldsymbol\epsilon - \mathbf{x}_0$ 입니다. 시각 $t$ 의 주어진 위치 $\mathbf{x}$ 를 수많은 쌍들이 각자의 방향으로 통과하며, 그 지점에서 점구름 전체는 이들의 평균 속도로 움직입니다:

<!--en:8ea71d08-->
이를 *주변 속도*(marginal velocity)라 부릅니다. 오직 하나의 깨끗한 점만이 $\mathbf{x}$ 를 만들 수 있는 곳에서는 그 점의 속도와 같고, 여러 점이 만들 수 있는 곳에서는 각 점의 사후 가능도로 가중 평균한 속도가 됩니다.

<!--en:c50f192d-->
혼합 분포에서는 이 벡터장이 정확히 계산됩니다. 모드가 주어지면 $\mathbf{x}_0$ 와 $\boldsymbol\epsilon$ 은 $\mathbf{x}_t$ 와 결합 가우스 분포를 이루므로 조건부 평균이 $\mathbf{x}_t$ 에 대해 선형이며, `velocity` 메서드는 이를 각 모드의 사후 확률로 가중 평균합니다.

<!--en:c7c18f28-->
실제 데이터에서는 이 벡터장을 직접 계산할 수 없지만 학습할 수는 있습니다. 최소제곱법은 조건부 평균을 복원하므로, 조건부 기댓값은 기댓값 기호 안의 물리량에 회귀함으로써 학습됩니다. 디노이징 스코어 매칭이 스코어를 복원한 방식과 똑같습니다. 속도에 대해 이 회귀를 세우면 *조건부 플로 매칭*(conditional flow matching, CFM) 손실을 얻으며, 이는 미지의 주변 벡터장에 직접 회귀하는 손실과 신경망에 의존하지 않는 상수 $C$ 만큼만 차이 납니다:

<!--en:83f84269-->
양변의 최소화점이 같으므로 표본별 조건부 속도로 훈련된 신경망은 주변 속도를 학습합니다(:numref:`sec_mdl-flow-matching` 에서 증명을 다룹니다). 디노이저가 참 스코어를 알 필요가 없었듯 주변 속도 $\mathbf{u}_t$ 를 미리 알 필요가 전혀 없습니다. :numref:`fig_diffusion-blueprint` 에서 혼합 분포 위의 두 관점을 나란히 볼 수 있습니다. $\mathbf{x}_t = \mathbf{x}$ 를 고정하면 선형 경로의 조건부 속도 $\boldsymbol\epsilon - \mathbf{x}_0$ 는 $(\mathbf{x} - \mathbf{x}_0)/t$ 와 같으며, 그림은 샘플러가 이동하는 방향인 그 음수 벡터를 그립니다.

<!--en:42e2bbc2-->
![정확하게 계산한 혼합 분포 위 선형 경로의 조건부 관점과 주변 관점. (a) 가장 무거운 모드에서 뽑은 단일 깨끗한 점 $\mathbf{x}_0$ 의 조건부 경로로, $0$ 부터 $1$ 까지 다섯 시각에서 $\alpha_t\mathbf{x}_0$ 주위의 반지름 $2\sigma_t$ 인 원들입니다. (b) 같은 시각들에서 주변 밀도 $p_t$ 의 등고선입니다. (c) $t = 0.5$ 에서의 조건부 벡터장 $-(\mathbf{x} - \mathbf{x}_0)/t$ 로, 해당 단일 점을 가리킵니다. (d) 조건부 벡터장들의 사후 평균인 주변 벡터장 $-\mathbf{u}_{0.5}(\mathbf{x})$ 입니다.](../img/mdl-diffusion-blueprint.svg)

<!--en:9dfdc739-->
`target`은 임의의 경로 위에서 표본별 타깃을 계산하며, 아래 훈련 코드는 이 함수에 속도를 요청합니다. `rates`는 전진 모드 자동 미분으로 $\dot\alpha_t$ 와 $\dot\sigma_t$ 를 공급하므로 경로마다 도함수를 손으로 적을 필요가 없습니다. 나머지 타깃 종류들과 임의의 예측을 다시 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ 으로 바꾸어 주는 `x0_eps`는 다음 소절에서 살펴봅니다.

<!--en:66bb77c0-->
이제 전체 방법이 코드 셀 하나에 들어갑니다. 매 스텝 혼합 분포에서 새로운 점 $512$ 개를 각자의 시각·잡음과 함께 추출하고, 점 좌표와 시간의 정현파 특성을 읽는 앞 절의 작은 신경망 `TimeMLP`를 선형 경로의 조건부 속도에 회귀시킵니다. 훈련은 코사인 감쇠 학습률로 $40{,}000$ Adam 스텝 동안 실행되며 반감기 $700$ 스텝의 가중치 이동 평균을 유지합니다. 평균된 가중치는 마지막 스텝들의 잡음을 매끄럽게 다듬어 주며, 아래 평가에서는 이 가중치를 사용합니다. 매 배치를 새로 샘플링하므로 앞 절의 고정된 $2{,}000$ 개 점과 달리 암기할 유한 훈련 세트가 없습니다(고정된 훈련 세트가 있을 때 어떤 일이 벌어지는지는 :exref:`ex_gaussian-paths-memorization` 에서 다룹니다). 각 신경망은 단일 GPU에서 1~2분이면 훈련됩니다.

<!--en:7f25a388-->
곡선의 각 점은 $400$ 스텝의 평균입니다. 손실은 수천 스텝 만에 0보다 한참 위인 $5$ 근처에서 평평해집니다. 신경망 훈련이 정체된 것일까요? 잠시 뒤에 어떤 신경망도 이보다 훨씬 더 낮출 수는 없음을 확인하게 됩니다.

<!--en:af092958-->
### 동치 타깃들

<!--en:787aa193-->
DDPM 신경망은 잡음을 예측하고 다른 모델들은 깨끗한 점을 예측합니다. 이 선택에 따라 신경망이 학습하는 대상이 달라질까요? 고정된 $\mathbf{x}_t$ 에서 이들은 서로 다른 물리량이 아닙니다. :eqref:`eq_diffusion-gaussian-path` 의 양변에 사후 평균을 취하면 $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$ 에 대해 $\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0 + \sigma_t \hat{\boldsymbol\epsilon}$ 이 성립하므로 한쪽이 다른 쪽을 결정합니다.

<!--en:174daa88-->
스코어는 같은 대상을 바라보는 세 번째 관점입니다. 앞 절의 Tweedie 공식에 따르면 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ 에 대해 $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla \log p_\sigma(\tilde{\mathbf{x}})$ 입니다. 깨끗한 점 역할에 $\alpha_t \mathbf{x}_0$ 를, 잡음 수준 역할에 $\sigma_t$ 를 대입하면 $\alpha_t \hat{\mathbf{x}}_0 = \mathbf{x}_t + \sigma_t^2 \nabla \log p_t(\mathbf{x}_t)$ 가 되어 스코어는 다음과 같이 주어집니다.

<!--en:a1bb298f-->
스코어는 $\mathbf{x}_t$ 에서 스케일된 사후 평균을 향해 가리키며, 잡음 예측치를 $-\sigma_t$ 로 나눈 값과 같습니다.

<!--en:bc3c1057-->
주변 속도(:eqref:`eq_diffusion-marginal-velocity`)는 $\dot\alpha_t \hat{\mathbf{x}}_0 + \dot\sigma_t \hat{\boldsymbol\epsilon}$ 이며, 이 식과 스코어 식 사이에서 $\hat{\mathbf{x}}_0$ 를 소거하면 스코어–속도 항등식을 얻습니다.

<!--en:dfb44afe-->
$\dot\alpha_t = -1$, $\dot\sigma_t = 1$ 인 선형 경로에서 이 식은 다음과 같이 정리됩니다.

<!--en:ccc4dfbd-->
즉 속도는 경로에 의해 정해지는 점 좌표의 알려진 배수와 스코어의 알려진 배수의 합입니다. 속도 모델은 다른 옷을 입은 스코어 모델입니다.

<!--en:0d89d092-->
많은 이미지 모델은 다섯 번째 타깃인 *$\mathbf{v}$-예측*(v-prediction) :cite:`Salimans.Ho.2022`, 즉 $\mathbf{v} = \alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$ 를 사용합니다. VP 경로에서는 $\alpha_t = \cos\phi_t$, $\sigma_t = \sin\phi_t$ 로 쓸 수 있으며, 이때 $\mathbf{v} = d\mathbf{x}_t/d\phi_t$ 는 단위 시간당 속도가 아니라 단위 각도당 속도(각속도)가 됩니다. 작은 오프셋을 뺀 코사인 경로에서는 $\phi_t = \pi t/2$ 이므로 $\mathbf{v}$ 는 속도의 $2/\pi$ 배입니다 (:exref:`ex_gaussian-paths-v-to-velocity` 참조). Salimans와 Ho는 주로 낮은 신호 대 잡음비 영역에서 신경망을 질의하는 극소수 스텝 샘플러를 위해 이 타깃을 도입했습니다. 그 영역에서 잡음 예측으로부터 깨끗한 점을 얻으려면 작은 $\alpha_t$ 로 나누어야 하지만, $\mathbf{v}$ 를 쓰면 어떤 나눗셈도 없이 깨끗한 점이 복원됩니다.

<!--en:dabe2726-->
다섯 가지 타깃은 모두 경로와 시간에만 의존하는 계수를 가진, $\mathbf{x}_t$ 와 단일 사후 평균의 아핀 함수입니다. 타깃이 무엇이든 완벽한 신경망이라면 학습하게 될 정확한 사후 평균을 *오라클*(oracle)이라 부르고, 타깃들 사이의 변환 공식을 *사전*(dictionary)이라 부르겠습니다. :numref:`tab_mdl-score-noise-velocity` 에 전체 사전이 정리되어 있습니다. `target`은 $(\mathbf{x}_0, \boldsymbol\epsilon)$ 에서 임의의 타깃 종류로 가는 정방향 변환을 읽고, 바로 옆에 정의된 `x0_eps`는 임의의 예측에서 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ 으로 돌아오는 역방향 변환을 읽습니다. 따라서 한 타깃으로 훈련된 신경망은 다섯 타깃을 모두 정의하며, 다른 경로 위에서 훈련된 신경망도 동일한 log-SNR 시각에서 읽으면 마찬가지입니다.

<!--en:43947d35-->
한 점에서 이 사전이 어떻게 작동하는지 직접 확인해 봅시다. 혼합 분포에 대해 `oracle`은 정확한 $\hat{\mathbf{x}}_0$ 와 $\hat{\boldsymbol\epsilon}$ 을 반환하므로 어떤 손실이나 샘플러든 신경망 대신 사용할 수 있습니다. $\alpha = 0.28$, $\sigma = 0.96$ 인 $t = 0.5$ 의 VP 경로 위 점 $(0.5, -0.5)$ 에서 모든 타깃을 출력해 봅니다. 마지막 줄은 점을 $1/(\alpha + \sigma)$ 배 재스케일하여 동일한 log-SNR을 갖는 선형 경로의 $t = 0.773$ 으로 옮긴 뒤 그곳에서 다른 위치·다른 공식인 정확한 벡터장 `velocity`를 평가합니다. 그 결과는 앞의 두 줄로부터 미리 계산할 수 있는 $\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$ 와 일치해야 합니다.

<!--en:7d695d89-->
깨끗한 점 예측치는 세 모드 평균 $(-2.5, -1.5)$, $(2.5, -1.5)$, $(0, 2.5)$ 가 이루는 삼각형 내부이면서 어느 모드와도 가깝지 않은 $(0.29, -0.98)$ 에 놓입니다. $\alpha = 0.28$ 에서는 사후 분포가 여전히 세 모드 전체에 걸쳐 퍼져 있기 때문입니다. 스코어는 잡음 예측치를 $-0.96$ 으로 나눈 값이며, 선형 경로의 속도장은 정확히 $(0.15, 0.75) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$ 를 반환합니다. 두 경로 위의 다섯 타깃이 모두 하나의 사후 평균에서 나옵니다.

<!--en:3f0cfe1d-->
그렇다면 실제로는 어느 타깃을 훈련해야 할까요? 오라클에 도달한 완벽한 신경망이라면 무엇을 쓰든 상관없겠지만, 실제 신경망은 오라클에 도달하지 못하므로 두 가지 실용적 사실이 선택을 가릅니다. 첫째, 잡음 예측기는 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ 가 0으로 나누게 되는 순수 잡음 지점에서 깨끗한 점에 대해 아무것도 말해 주지 못하므로 VP처럼 $\alpha_t$ 가 양수로 유지되는 경로에 어울립니다. 둘째, 타깃마다 시간 구간별 가중치가 다릅니다. 선형 경로에서 속도 손실은 잡음 손실에 $1/(1 - t)^2$ 가중치를 준 것과 같고 깨끗한 점 손실에 $1/t^2$ 가중치를 준 것과 같으므로(:exref:`ex_gaussian-paths-prediction-targets` 참조), 속도에서의 균등한 제곱 오차는 잡음 끝 근처에서는 작은 잡음 오차를, 데이터 끝 근처에서는 작은 깨끗한 점 오차를 의미합니다. 실무에서는 선형 경로 위의 속도, 코사인 경로 위의 $\mathbf{v}$, VP 경로 위의 잡음이라는 세 조합이 주류를 이룹니다. 셋 중 틀린 선택은 없으며 타깃 사전이 서로를 변환해 줍니다.

<!--en:364e2a34-->
DDPM의 *단순 손실*(simple loss) :cite:`ho2020denoising` 은 잡음에 직접 회귀합니다:

<!--en:e3539b04-->
$\mathbf{x}_0$ 가 주어졌을 때 $\mathbf{x}_t$ 의 조건부 밀도 $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$ 가 갖는 표본별 스코어는 $-\boldsymbol\epsilon/\sigma_t$ 이므로, 단순 손실은 모든 잡음 수준에서 $\sigma_t^2$ 가중치를 곱한 디노이징 스코어 매칭과 같습니다 (:numref:`sec_mdl-ddpm-discretized-sde`). Ho 외는 가능도에 대한 변분 하한에서 이 목적 함수를 유도한 뒤 $t$ 에 대한 하한의 가중치를 버렸는데, 가중치를 뺐을 때 생성된 표본이 더 선명했기 때문입니다. 여기서 훈련할 두 번째 모델은 다른 설정은 모두 그대로 둔 채 VP 경로 위의 잡음 타깃이라는 DDPM의 선택을 따릅니다.

<!--en:8b6bf4ab-->
두 신경망 모두 잘 훈련되었다면 타깃 사전은 서로 다른 경로와 타깃에도 불구하고 두 모델이 동일한 사후 평균을 담고 있어야 한다고 말해 줍니다. 손실 하한선으로 이를 직접 확인해 보겠습니다.

<!--en:576df726-->
### 손실 하한선

<!--en:43d1e1e1-->
왜 속도 손실은 $5$ 근처에서 더 내려가지 않고 평평해졌을까요? 표본별 타깃에는 그 표본 고유의 잡음 실현값이 들어 있어 어떤 신경망도 $\mathbf{x}_t$ 만으로는 이를 예측할 수 없기 때문입니다. 오라클조차도 경로 전체에 대해 평균 낸 타깃의 조건부 분산을 손실로 남깁니다. 앞 절에서 단일 잡음 수준으로 만났던 이 *손실 하한선*(loss floor)이 바로 :eqref:`eq_diffusion-cfm-loss` 의 상수 $C$ 입니다. $\mathbf{x}_t$ 가 고정되면 잡음은 $(\mathbf{x}_t - \alpha_t \mathbf{x}_0)/\sigma_t$ 이므로 모든 타깃은 $c_t \mathbf{x}_0$ 에 $\mathbf{x}_t$ 의 함수를 더한 꼴이 되며, 시각 $t$ 에서의 하한선은 다음과 같습니다.

<!--en:d848d5fb-->
깨끗한 점 타깃은 $c_t = 1$, 잡음 타깃은 $c_t = -\alpha_t/\sigma_t$, 선형 경로의 속도 타깃은 $c_t = -1/t$ 입니다. 타깃들은 동일한 사후 분산을 얼마나 증폭하느냐에서만 서로 다릅니다.

<!--en:7112c213-->
데이터 근처에서는 이 수치를 손으로 예측할 수 있습니다. $t = 0.1$ 에서는 모드들이 잡음에 비해 여전히 멀리 떨어져 있어 사후 분포가 좌표당 분산 $s^2 \sigma_t^2 / (\alpha_t^2 s^2 + \sigma_t^2)$ 인 단일 가우스 모드의 사후 분포와 같습니다. 여기에 $c_t^2$ 을 곱하고 두 좌표에 대해 합하면 잡음 하한선 $2\alpha_t^2 s^2/(\alpha_t^2 s^2 + \sigma_t^2)$ 과 선형 경로($\sigma_t = t$)의 속도 하한선 $2 s^2/(\alpha_t^2 s^2 + \sigma_t^2)$ 을 얻습니다. $s = 0.5$ 를 대입하면 VP 경로($\alpha = 0.95$, $\sigma = 0.32$)의 잡음 하한선은 약 $1.37$, 선형 경로($\alpha = 0.9$, $\sigma = 0.1$)의 속도 하한선은 $2.35$ 가 됩니다.

<!--en:e2a625ea-->
아래 셀은 백만 개의 표본을 추출해 세 시각과 $t$ 전체 평균에서의 각 하한선을 표준 오차와 함께 측정합니다. 오라클의 오차는 $\mathbf{x}_t$ 의 모든 함수와 비상관이므로 임의의 신경망 손실은 하한선과 ‘신경망 예측 대 오라클 예측 사이의 평균 제곱 거리’의 합으로 정확히 분해됩니다. 따라서 셀은 평균된 신경망이 하한선을 초과하는 양을 바로 그 거리(`excess` 열)로 직접 측정하고, 옆에는 마지막 $1{,}000$ 스텝의 훈련 손실(`train loss` 열)을 함께 출력합니다. 마지막 줄은 속도 신경망을 VP 경로 위의 잡음 예측기로 읽습니다. `eps_from_velocity`가 각 점을 동일한 log-SNR의 선형 경로로 옮겨 속도 신경망에 질의한 뒤 그 답을 `x0_eps`로 $\hat{\boldsymbol\epsilon}$ 으로 변환합니다.

<!--en:7f80245f-->
$t = 0.1$ 에서의 하한선은 단일 모드 해석적 추정치와 $0.01$ 이내로 일치합니다. 경로를 따라가면 두 하한선은 정반대 방향으로 움직입니다. 잡음 하한선은 작은 잡음을 모드 내 분산과 구별할 수 없는 $t = 0$ 근처에서 가장 크고 $t = 0.9$ 에서 $0.002$ 로 떨어지는 반면, 속도 하한선은 $t = 0.9$ 에서 $\approx 9$ 까지 치솟았다가 $t = 1$ 에서 $\operatorname{tr}\textrm{Cov}[\mathbf{x}_0]$ 로 안착합니다 (:exref:`ex_gaussian-paths-loss-floor` 참조). $t \sim U(0, 1)$ 에 대해 평균하면 타깃 스케일링 $c_t^2$ 과 두 경로의 시계 속도 차이 때문에 두 하한선은 한 자릿수 차이(잡음 $0.54$ 대 속도 $4.9$)를 보입니다.

<!--en:da58ebf7-->
훈련된 두 신경망 모두 이론적 하한선에 도달합니다. 정확한 오라클 대비 평균 제곱 오차(`excess`)는 잡음 신경망이 $0.0002$, 속도 신경망이 $0.001$ 로 하한선 자체의 몬테카를로 표준 오차보다도 훨씬 작습니다. 게다가 선형 경로 속도 신경망을 `eps_from_velocity`를 통해 VP 잡음 예측기로 질의하면 VP 잡음 타깃으로 직접 훈련한 신경망과 정확히 같은 손실($0.540$)과 초과 오차($0.0002$)를 달성합니다. 두 신경망이 동일한 기저 사후 평균을 학습한 것입니다. (원시 스코어 타깃 $-\boldsymbol\epsilon/\sigma_t$ 는 잡음 하한선을 $\sigma_t^2$ 으로 나누어 $t \to 0$ 에서 발산하며, 바로 이 때문에 스코어 신경망들은 DSM 목적 함수에 $\sigma_t^2$ 가중치를 곱해 잡음 예측으로 환원합니다.) 이렇게 학습된 벡터장들을 실제 표본으로 바꾸는 과정은 :numref:`sec_diffusion-integration` 의 주제입니다.

<!--en:30ac03ff-->
## 요약

<!--en:759327f9-->
가우스 경로 $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ 은 $t = 0$ 의 깨끗한 데이터와 $t = 1$ 의 가우스 잡음 사이를 보간하며, 이러한 모든 경로는 로그 신호 대 잡음비 $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ 로 주어지는 표준 시계를 공유합니다. 여러 잡음 수준에 걸친 어닐링은 높은 잡음 수준이 평활화된 골짜기를 가로질러 전역 모드 가중치를 확립하고 낮은 잡음 수준이 각 모드를 날카롭게 다듬어 주므로 단일 수준의 딜레마를 해결합니다. 표본별 조건부 타깃($\mathbf{x}_0$, $\boldsymbol\epsilon$, $-\boldsymbol\epsilon/\sigma_t$, $\mathbf{v}$, 또는 $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$)에 회귀하면 신경망은 $\mathbf{x}_t$ 가 주어졌을 때 대응하는 조건부 기댓값을 출력하도록 훈련되며, 다섯 타깃 모두 $\mathbf{x}_t$ 와 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 의 아핀 함수이므로 단일 훈련 예측기가 임의의 가우스 경로 위에서 다섯 타깃을 모두 결정합니다. 마지막으로 모든 표본별 회귀 목적 함수에는 관측되지 않은 잡음 실현값에서 비롯되는 양의 손실 하한선 $c_t^2\, \mathbb{E}\operatorname{tr}\textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 이 존재하므로, 예측기의 정확도는 원시 훈련 손실이 아니라 이 하한선 위의 초과 손실로 측정해야 합니다.

<!--en:2294243a-->
## 연습 문제

<!--en:30930e21-->
1. **$\mathbf{v}$ 에서 속도로의 변환**. $\alpha_t = 0.28$, $\sigma_t = 0.96$ 인 $t = 0.5$ 의 VP 경로 위 점 $\mathbf{x} = (0.5, -0.5)$ 에서 본문은 정확한 예측치 $\hat{\mathbf{v}} = (-0.15, 0.88)$ 을 출력했습니다.
    1. VP 경로에서는 $\alpha_t^2 + \sigma_t^2 = 1$ 이 성립합니다. $\hat{\mathbf{x}}_0 = \alpha_t \mathbf{x} - \sigma_t \hat{\mathbf{v}}$ 및 $\hat{\boldsymbol\epsilon} = \sigma_t \mathbf{x} + \alpha_t \hat{\mathbf{v}}$ 임을 보이고, 손계산으로 본문에 출력된 $\hat{\mathbf{x}}_0$ 와 $\hat{\boldsymbol\epsilon}$ 을 복원하십시오(입력의 유효숫자 두 자리 반올림으로 약 $0.01$ 의 오차가 발생합니다).
    1. $\alpha_t = \cos\phi_t$, $\sigma_t = \sin\phi_t$ 로 둡시다. 속도가 $\mathbf{u}_t = \dot\phi_t\, \mathbf{v}$ 이므로 $\mathbf{v}$ 가 단위 각도당 속도임을 보이고, 코사인 경로의 비례 상수 $2/\pi$ 를 유도하십시오.
    1. 이 절의 VP 경로에 대해 $\dot\phi_t = \beta(t)\, \alpha_t / (2 \sigma_t)$ 임을 보이십시오. $t = 0.5$ 에서 이 값을 계산하고 첫 번째 문항의 반올림 오차 범위 안에서 $\hat{\mathbf{v}}$ 로부터 본문에 출력된 속도 $(-0.22, 1.29)$ 를 복원하십시오.
   :exlabel:`ex_gaussian-paths-v-to-velocity`

<!--en:78362d2f-->
1. **속도, 잡음 및 깨끗한 점 타깃**. 선형 경로에서 $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ 의 사후 평균을 취해 봅시다.
    1. 주변 속도가 $(\mathbf{x} - \hat{\mathbf{x}}_0)/t$ 와 $(\hat{\boldsymbol\epsilon} - \mathbf{x})/(1 - t)$ 양쪽 모두와 같음을 보이십시오.
    1. 첫 번째 문항에 의해 $\hat{\mathbf{x}}_0$ 의 오차는 $t$ 로 나뉘어 속도에 전달되고, $\hat{\boldsymbol\epsilon}$ 의 오차는 $1 - t$ 로 나뉘어 전달됩니다. 각 예측은 경로의 어느 쪽 끝 근처에서 속도를 구하기에 부적합하며, 이는 왜 잡음 모델을 $\alpha = 0$ 에서 결코 질의하지 않는지 어떻게 설명해 줍니까? (:numref:`sec_mdl-flow-matching-transport` 의 :exref:`ex_mdl-flow-matching-transport-target-conditioning` 에서는 코사인 경로 위의 모든 타깃 간 오차 전파를 계산합니다.)
    1. $\mathbf{u}_{\boldsymbol\theta} = (\mathbf{x} - \hat{\mathbf{x}}_{0,\boldsymbol\theta})/t$ 의 속도 손실은 $1/t^2$ 가중치를 곱한 깨끗한 점 손실 $\mathbb{E}\|\hat{\mathbf{x}}_{0,\boldsymbol\theta} - \mathbf{x}_0\|^2$ 과 같고, $\mathbf{u}_{\boldsymbol\theta} = (\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \mathbf{x})/(1 - t)$ 의 속도 손실은 $1/(1 - t)^2$ 가중치를 곱한 잡음 손실과 같음을 보이십시오. 가중치를 주지 않은 두 손실 각각에 비해 플로 매칭은 어느 시간대를 더 강조합니까?
   :exlabel:`ex_gaussian-paths-prediction-targets`

<!--en:ee1080ed-->
1. [code] **손실 하한선**. `oracle`과 `floor_and_excess`를 사용하십시오.
    1. $(0, 1)$ 안의 격자 위에서 $t$ 에 대해 선형 경로 속도 타깃의 하한선과 VP 경로 잡음 타깃의 하한선을 그리십시오. 각각 어디에서 최댓값을 갖습니까? 본문에 출력된 훈련 손실은 $512$ 개 점으로 이루어진 미니배치 $1{,}000$ 개의 평균입니다. `losses_v`로부터 그 표준 오차를 추정하고 출력된 훈련 손실과 하한선 사이의 격차와 비교하십시오.
    1. 혼합 분포의 공분산 행렬을 $\boldsymbol\Sigma$, 그 고윳값을 $\kappa_1, \kappa_2$ 라 합시다. 동일한 공분산을 갖는 가우스 데이터에 대해 시각 $t$ 에서 선형 경로의 속도 하한선이 $\sum_i \kappa_i / \big((1 - t)^2 \kappa_i + t^2\big)$ 임을 보이십시오. 이 곡선을 플롯에 추가하고, 왜 이 곡선이 혼합 분포의 하한선 아래로 내려갈 수 없는지 설명하십시오. 또한 경로의 양 끝에서 두 하한선이 일치하는 이유는 무엇입니까?
    1. 스코어 타깃 $-\boldsymbol\epsilon/\sigma_t$ 의 하한선은 잡음 타깃의 하한선을 $\sigma_t^2$ 으로 나눈 값입니다. VP 경로의 $t = 0.01$, $0.1$, $0.5$ 에서 이 값을 계산하고, $(0, 1)$ 위의 균등 분포 $t$ 로 이 타깃에 직접 신경망을 훈련하지 않는 이유를 설명하십시오.
    1. 잡음 모델의 훈련 손실은 속도 모델의 약 1/10 수준입니다. 그렇다면 잡음 모델이 더 우수한 모델입니까? VP 시각 $t \in \{0.1, 0.5, 0.9\}$ 에서 `oracle`이 주는 $\hat{\mathbf{x}}_0^\star$ 에 대해 공통 단위 $\mathbb{E}\|\hat{\mathbf{x}}_0 - \hat{\mathbf{x}}_0^\star\|^2$ 으로 각 신경망의 오차를 측정하십시오. `ema_eps`는 `vp.x0_eps`로 변환하고, `ema_v`는 `eps_from_velocity`를 거친 뒤 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ 로 변환하십시오. 본문의 계수 $c_t$ 를 사용해 왜 원시 손실이 그토록 크게 차이 나는지 설명하십시오. 원시 손실, 하한선 대비 초과 오차, 공통 단위 오차 중 두 모델의 우열을 올바르게 가리는 비교 기준은 무엇입니까?

    *문항 (d)는 CMU 10-799 [Homework 2](https://kellyyutonghe.github.io/10799S26/assets/pdf/hw2.pdf) (2026년 봄학기) 문제 3(a)에서 발췌·수정했습니다.*
   :exlabel:`ex_gaussian-paths-loss-floor`

<!--en:c888bbb3-->
1. **고차원에서의 사다리 간격**. ● 데이터가 $\mathbb{R}^d$ 의 원점 한 점에 놓여 있어 $p_{\tilde\sigma} = \mathcal{N}(\mathbf{0}, \tilde\sigma^2 \mathbf{I})$ 이고, 사다리가 공비 $q = \tilde\sigma_{i-1}/\tilde\sigma_i > 1$ 인 등비수열을 이룬다고 합시다.
    1. $\mathbf{x} \sim p_{\tilde\sigma}$ 에 대해 $r = \|\mathbf{x}\|$ 가 $\mathbb{E}[r^2] = d\tilde\sigma^2$ 과 $\textrm{Var}[r^2] = 2d\tilde\sigma^4$ 을 만족함을 보이고, 큰 $d$ 에서 $r$ 이 근사적으로 $\mathcal{N}(\tilde\sigma\sqrt d, \tilde\sigma^2/2)$ 를 따름을 결론지으십시오.
    1. 수준 $i - 1$ 을 $p_{\tilde\sigma_{i-1}}$ 의 표본으로 마친 연쇄는 높은 확률로 반지름 구간 $\tilde\sigma_{i-1}(\sqrt d \pm 3/\sqrt 2)$ 안에서 수준 $i$ 로 진입합니다. 표준 정규 분포의 누적 분포 함수 $\Phi$ 에 대해 $p_{\tilde\sigma_i}$ 가 이 구간에 부여하는 확률 질량이 $\Phi\big(\sqrt{2d}(q - 1) + 3q\big) - \Phi\big(\sqrt{2d}(q - 1) - 3q\big)$ 임을 보이십시오. 이 질량이 0에 가깝다는 것은 왜 연쇄가 신경망이 훈련 입력을 거의 본 적 없는 영역에서 해당 수준을 시작함을 뜻합니까?
    1. :citet:`Song.Ermon.2020` 의 연구에서는 이 질량이 약 1/2이 되도록 $q$ 를 선택합니다. CIFAR-10 이미지의 차원인 $d = 3072$ 에서 $q$ 를 구하고 $\tilde\sigma = 50$ 부터 $0.01$ 까지 필요한 수준 개수를 센 뒤, 그들의 CIFAR-10 모델이 사용한 $232$ 개 수준과 비교하십시오.
    1. 최상위 수준은 모드들을 하나로 합칠 만큼 충분히 거칠어야 합니다. 분산 $v$ 를 갖고 $\pm\mu$ 에 위치한 두 동일 가중치 가우스 성분이 단일 모드를 가질 필요충분조건은 $\mu^2 \le v$ 입니다 (:numref:`sec_mdl-fokker-planck-probability-flow` 의 :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` 참조). 혼합 분포의 아래쪽 두 모드에 이 기준을 적용해 두 모드가 합쳐지는 잡음 수준을 추정하고 사다리의 최상위 수준 $3$ 과 비교하십시오.
   :exlabel:`ex_gaussian-paths-ladder-spacing`

<!--en:827c8cfd-->
5. [code] **정확한 최적해는 데이터를 암기한다**. 유한한 훈련 세트 자체도 점 질량들의 혼합 분포라는 하나의 확률 분포이며 그 정확한 속도장을 구할 수 있습니다. :citet:`Bertrand.Gagneux.Massias.ea.2025` 의 연구에서는 잡음에서 이 정확한 속도장을 따라가면 훈련 점들이 그대로 재현된다는 사실에서 출발해, 왜 훈련된 신경망은 암기 대신 일반화하는지를 묻습니다.
    1. 혼합 분포에서 $64$ 개의 점을 추출하고, 오직 이 점들에서만 뽑은 배치 위에서 `regression_loss(linear, 'velocity')`로 `TimeMLP(256, 3)`을 훈련하십시오.
    1. `d2l.GaussianMixture(points.tolist(), [1/64] * 64, 0.0)`은 경험 분포를 나타내며(`device` 인자도 함께 전달), 그 `velocity` 메서드는 $t > 0$ 에서의 정확한 속도장입니다. 동일한 $2{,}000$ 개의 표준 정규 출발점에서 $t = 1, 0.99, \ldots, 0.01$ 에서의 직선 스텝 $100$ 회($\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/100$)로 이 정확한 속도장과 훈련된 신경망을 각각 따라가십시오. 두 표본 집합 모두에 대해 가장 가까운 훈련 점까지의 거리 히스토그램을 그리십시오.
    1. 어느 벡터장이 훈련 세트를 그대로 재현하고 어느 벡터장이 새로운 점들을 생성합니까? Bertrand 외는 회귀 타깃 속의 잡음이 신경망을 일반화하게 만드는 원인이 아니라고 논증합니다. 훈련 점을 $1{,}024$ 개로 늘려 앞의 두 문항을 반복하고 두 히스토그램이 어떻게 변하는지 서술하십시오.
   :exlabel:`ex_gaussian-paths-memorization`

<!--en:fca5f435-->
5. [code] **정확한 최적해는 데이터를 암기한다**. 유한한 훈련 세트 자체도 점 질량들의 혼합 분포라는 하나의 확률 분포이며 그 정확한 속도장을 구할 수 있습니다. :citet:`Bertrand.Gagneux.Massias.ea.2025` 의 연구에서는 잡음에서 이 정확한 속도장을 따라가면 훈련 점들이 그대로 재현된다는 사실에서 출발해, 왜 훈련된 신경망은 암기 대신 일반화하는지를 묻습니다.
    1. 혼합 분포에서 $64$ 개의 점을 추출하고, 오직 이 점들에서만 뽑은 배치 위에서 `regression_loss(linear, 'velocity')`로 `TimeMLP(256, 3)`을 훈련하십시오.
    1. `d2l.GaussianMixture(points.tolist(), [1/64] * 64, 0.0)`은 경험 분포를 나타내며, 그 `velocity` 메서드는 $t > 0$ 에서의 정확한 속도장입니다. 동일한 $2{,}000$ 개의 표준 정규 출발점에서 $t = 1, 0.99, \ldots, 0.01$ 에서의 직선 스텝 $100$ 회($\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/100$)로 이 정확한 속도장과 훈련된 신경망을 각각 따라가십시오. 두 표본 집합 모두에 대해 가장 가까운 훈련 점까지의 거리 히스토그램을 그리십시오.
    1. 어느 벡터장이 훈련 세트를 그대로 재현하고 어느 벡터장이 새로운 점들을 생성합니까? Bertrand 외는 회귀 타깃 속의 잡음이 신경망을 일반화하게 만드는 원인이 아니라고 논증합니다. 훈련 점을 $1{,}024$ 개로 늘려 앞의 두 문항을 반복하고 두 히스토그램이 어떻게 변하는지 서술하십시오.
   :exlabel:`ex_gaussian-paths-memorization`

<!--en:d430f574-->
[토론](https://d2l.discourse.group/t/36888)

<!--en:790b9f7c-->
가우스 확률 경로: 확산과 플로 매칭<br>**VP·선형·코사인 스케줄 · log-SNR 시계 · 어닐링 랑주뱅 사다리 · 조건부 플로 매칭 · 타깃 사전 · 손실 하한선**

<!--en:e9c23ed7-->
::: {.slide title="잡음 수준의 연속체가 필요한 이유"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:c9abeec0-->
- **높은 잡음($\sigma \gg s$)은 전역 가중치를 결정한다**: 가우스 블러가 모드 사이의 $10\text{--}12$ nat 골짜기를 메우면 궤적들이 참 모드 비율 $0.5 / 0.3 / 0.2$ 를 확립한다.

<!--en:2a165f12-->
- **낮은 잡음($\sigma \ll s$)은 국소 기하학을 다듬는다**: $\sigma \to 0$ 이면 $\nabla\log p_\sigma \to \nabla\log p$ 가 되어 점들을 각 모드 중심으로 촘촘히 끌어당긴다.

<!--en:fd62e17e-->
- **단일 연속 경로로의 통합**: $t \in [0, 1]$ 에 걸쳐 $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ 을 보간하고 모든 스케일에 걸쳐 **단일 시간 조건부 신경망**을 훈련한다.

<!--en:0f8fd40c-->
::: {.slide title="정확한 스코어 위의 어닐링된 랑주뱅 동역학"}

<!--en:ab836e82-->
[신경망 훈련 전 개념 검증]{.kicker}

<!--en:54c11b0e-->
신경망을 훈련하기에 앞서 10개 잡음 수준 $\tilde\sigma_i \in [3.0, 0.05]$ 의 기하 사다리(수준당 $100$ 스텝, 스텝 크기 $h_i = 0.1\tilde\sigma_i^2$)를 따라 정확한 혼합 스코어 $\nabla \log p_{\tilde\sigma}$ 로 다중 스케일 어닐링을 검증한다:

<!--en:9adaa085-->
- **단일 미세 수준 ($\tilde\sigma = 0.05$ 에서 $1{,}000$ 스텝)**: 연쇄들이 초기 모드에 갇혀 균등 가중치 $\approx [0.33, 0.33, 0.33]$ 을 반환한다.

<!--en:f82645c9-->
- **10단계 어닐링 사다리 ($10 \times 100$ 스텝)**: 거친 수준이 평활화된 골짜기를 넘어 혼합하고 미세 수준이 각 모드를 선명히 다듬어 $[0.50, 0.30, 0.20]$($\pm 0.03$) 및 이탈 표본 $\approx 1.5\%$ 를 복원한다.

<!--en:8f8e15ee-->
- **이산 사다리에서 연속 경로로 이동하는 이유**: 고차원에서 이산 수준 $\tilde\sigma_i$ 와 스텝 크기 $h_i$ 를 수작업으로 튜닝하기는 취약하며, 연속 경로 $t \in [0, 1]$ 은 사다리를 매끄러운 ODE 또는 SDE로 대체한다.

<!--en:b19a953c-->
::: {.slide title="가우스 확률 경로: VE, VP, 선형 경로"}

<!--en:c6d70f98-->
[순방향 보간 스케줄]{.kicker}

<!--en:124fd6f7-->
분산 폭발(VE) 경로 $\tilde{\mathbf{x}}_t = \mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ 은 입력 노름을 50배까지 키우는 반면, 현대 스케줄은 잡음 $\sigma_t$ 가 커질 때 신호 계수 $\alpha_t$ 를 줄여 입력을 $O(1)$ 로 유지한다:

<!--en:c9cd8648-->
- **분산 보존 (VP / DDPM)**: 선형 잡음 감쇠율 $\beta(t) = 0.1 + 19.9t$ 를 통해 $\alpha_t^2 + \sigma_t^2 = 1$ 을 강제한다:
  $$\bar\alpha_t = \alpha_t^2 = \exp\!\Big(-\int_0^t \beta(r)\,dr\Big)$$

<!--en:b689d64e-->
- **선형 경로 (플로 매칭 / 정류 흐름)**: $t \in [0, 1]$ 동안 일정한 속력의 직선으로 $\mathbf{x}_0$ 와 $\boldsymbol\epsilon$ 을 잇는다: $\alpha_t = 1 - t$, $\sigma_t = t$.

<!--en:187b8cae-->
::: {.slide title="공유 시계: 로그 신호 대 잡음비(log-SNR)"}

<!--en:7a28b62e-->
[스케줄 간 동치성]{.kicker}

<!--en:810385e5-->
- **선형 경로로의 정확한 재스케일링**: $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ 을 $\alpha_t + \sigma_t$ 로 나누면($c = 1/(\alpha_t + \sigma_t)$) 동일한 log-SNR $\lambda_t$ 를 갖는 시각 $t_{\textrm{lin}} = \sigma_t/(\alpha_t + \sigma_t)$ 의 선형 경로 위에 놓인다.

<!--en:c8d4a14b-->
- **스케줄 = 시간 재매개변수화**: 모든 가우스 경로는 시계 속도만 다를 뿐 $\lambda \in (-\infty, +\infty)$ 로 인덱싱되는 동일한 분포족을 훑는다.

<!--en:5603f1a9-->
::: {.slide title="코드로 비교하는 VP, 선형, 코사인 시계"}

<!--en:27488ad1-->
[스케줄 속도 배분]{.kicker}

<!--en:5387826d-->
$t \in \{0.1, 0.5, 0.9\}$ 에서 `GaussianPath.vp()`와 `GaussianPath.linear()`를 평가하면 log-SNR 구간에 시간을 얼마나 다르게 배분하는지 드러난다:

<!--en:ebf2f702-->
**Nichol & Dhariwal (2021)이 코사인 스케줄을 도입한 이유**: 선형-$\beta$ VP 경로는 $t \approx 0.26$ 에서 일찌감치 $\lambda_t = 0$(신호와 잡음 동등)을 통과해 전체 시간의 $74\%$ 를 잡음 지배 영역에서 소비한다. **코사인 경로** $\alpha_t \approx \cos(\pi t / 2)$ 는 log-SNR 감소를 $[0, 1]$ 전체에 훨씬 고르게 분산시킨다.

<!--en:6d0cc269-->
::: {.slide title="격자 위의 VP 경로로서의 DDPM 마르코프 연쇄"}

<!--en:afbfa960-->
[이산 시간 순방향 과정]{.kicker}

<!--en:f064a467-->
Ho 외 (2020)는 각 스텝 $k = 1, \ldots, T$ 마다 상태를 $\sqrt{1 - \beta_k}$ 배 축소하고 독립 가우스 잡음 $\sqrt{\beta_k}\,\boldsymbol\epsilon_k$ 를 주입하는 $T$-스텝 마르코프 연쇄로 DDPM을 정의했다:

<!--en:68ddb002-->
- **닫힌 형태의 $k$-스텝 주변 분포**: 독립 가우스 분포의 분산은 더해지므로 $k$ 스텝 합성은 $\bar\alpha_k = \prod_{j=1}^k (1 - \beta_j)$ 를 써서 $\mathbf{x}_0$ 로부터의 단일 추출로 축약된다:
  $$\mathbf{x}_k = \sqrt{\bar\alpha_k}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_k}\,\boldsymbol\epsilon$$

<!--en:b44a98ac-->
- **연쇄 시뮬레이션 없는 훈련**: 훈련 시 $k$ 개의 순차 스텝을 실행하지 않고 임의의 $\mathbf{x}_k$ 를 $(\mathbf{x}_0, \boldsymbol\epsilon)$ 에서 $O(1)$ 에 샘플링한다.

<!--en:fc190140-->
::: {.slide title="조건부 속도 대 주변 속도장"}

<!--en:49a0efea-->
[플로 매칭 정식화]{.kicker}

<!--en:b6a4afd3-->
- **조건부 속도 $\dot{\mathbf{x}}_t = \dot\alpha_t\mathbf{x}_0 + \dot\sigma_t\boldsymbol\epsilon$**: 단일 쌍의 속도(선형 경로에서는 $\boldsymbol\epsilon - \mathbf{x}_0$)로, 서로 다른 쌍의 현(chord)들이 공간 곳곳에서 교차한다.

<!--en:e743313d-->
- **주변 속도장 $\mathbf{u}_t(\mathbf{x})$**: $(\mathbf{x}, t)$ 를 지나는 모든 궤적의 사후 평균 속도로, $p_t$ 를 수송하는 단일값 벡터장을 정의한다.

<!--en:e02863a8-->
::: {.slide title="조건부 벡터장과 주변 벡터장 시각화"}

<!--en:b511f6e4-->
[2차원 혼합 분포 위의 기하학적 청사진]{.kicker}

<!--en:4a7ceddf-->
3-모드 혼합 분포에서는 단일 점 조건부 경로 $p_t(\mathbf{x} \mid \mathbf{x}_0)$ 와 전체 주변 속도장 $\mathbf{u}_t(\mathbf{x})$ 를 모두 닫힌 형태로 그릴 수 있다:

<!--en:6cf2eeb2-->
- **(a) 조건부 경로**: 단일 데이터 점 $\mathbf{x}_0$ 에 대해 $\alpha_t\mathbf{x}_0$ 를 중심으로 반지름 $2\sigma_t$ 인 원들이 팽창한다.

<!--en:25d7c4dd-->
- **(b) 주변 밀도 $p_t$**: $t$ 가 $0$ 에서 $1$ 로 감에 따라 세 개의 날카로운 모드가 단일 단위 가우스 분포 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 로 합쳐진다.

<!--en:621b6423-->
- **(c) 조건부 벡터장 $-(\mathbf{x} - \mathbf{x}_0)/t$**: 해당 단일 훈련 표본 $\mathbf{x}_0$ 를 향해 곧장 가리킨다.

<!--en:c18b19b5-->
- **(d) 주변 벡터장 $-\mathbf{u}_t(\mathbf{x})$**: 가능한 모든 깨끗한 점을 $p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$ 로 가중 평균하여 세 모드로 매끄럽게 향한다.

<!--en:e0c02b4c-->
::: {.slide title="조건부 플로 매칭(CFM) 회귀"}

<!--en:fd47286a-->
[주변 벡터장 없이 훈련하기]{.kicker}

<!--en:d360e3a3-->
- **조건부 플로 매칭 항등식 (Lipman 외, 2022)**: $\mathbf{x}_t$ 에 조건부를 취하면 손실이 주변 벡터장 오차와 $\boldsymbol\theta$ 에 무관한 분산 하한선 $C$ 의 합으로 분해된다.

<!--en:77d1a4a2-->
- **동일한 그레이디언트**: $\nabla_{\boldsymbol\theta} C = \mathbf{0}$ 이므로 무작위 쌍 $(\mathbf{x}_0, \boldsymbol\epsilon)$ 위의 SGD는 미지의 오라클 $\mathbf{u}_t(\mathbf{x}_t)$ 에 회귀하는 것과 정확히 같은 기대 그레이디언트를 갖는다.

<!--en:aa14f0c8-->
::: {.slide title="다섯 줄의 코드로 속도 신경망 훈련하기"}

<!--en:5e1f4461-->
[구현 및 수렴]{.kicker}

<!--en:7ec8f50e-->
선형 경로에서 `TimeMLP(256, 3)`을 훈련할 때는 $40{,}000$ Adam 스텝 동안 매번 $512$ 개의 혼합 분포 점, 균등 시간 $t \sim U(0, 1)$, 잡음 $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 배치를 새로 추출한다:

<!--en:0075f2ce-->
- **표본별 타깃**: 선형 경로에서 `path.target('velocity', x0, eps, t)`는 단순히 `eps - x0`이다.

<!--en:6797a842-->
- **정현파 시간 특성**: 인접한 잡음 수준들이 뚜렷이 구별되도록 `TimeMLP`는 $1$ 부터 $64\,\text{rad}$ 까지의 기하 주파수로 $t \in [0, 1]$ 을 임베딩한다.

<!--en:f07a8405-->
- **왜 손실이 $4.9$ 부근에서 평평해질까?** 훈련 곡선은 빠르게 떨어진 뒤 0보다 한참 위에서 평평해지는데, 이는 훈련 정체가 아니라 줄일 수 없는 분산 하한선 $C$ 때문이다.

<!--en:6734bd4c-->
::: {.slide title="타깃 사전: 단일 오라클의 다섯 가지 좌표"}

<!--en:5c6ea3ae-->
[스코어, 잡음, 깨끗한 점, v 및 속도]{.kicker}

<!--en:3cd3cdc1-->
- **하나의 사후 오라클, 다섯 가지 좌표**: 조건부 기댓값은 선형이므로 사후 평균 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 와 $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$ 가 다섯 타깃을 모두 결정한다:
  - **스코어**: $\nabla\log p_t(\mathbf{x}_t) = -\hat{\boldsymbol\epsilon}/\sigma_t$
  - **각속도**: $\hat{\mathbf{v}} = \alpha_t\hat{\boldsymbol\epsilon} - \sigma_t\hat{\mathbf{x}}_0$
  - **주변 속도**: $\mathbf{u}_t = \dot\alpha_t\hat{\mathbf{x}}_0 + \dot\sigma_t\hat{\boldsymbol\epsilon}$

<!--en:c80048fb-->
::: {.slide title="경로별 스코어–속도 항등식"}

<!--en:7ce64d8a-->
[스코어 모델과 플로 매칭의 연결]{.kicker}

<!--en:884f5937-->
- **선형 경로 ($\alpha_t = 1 - t, \sigma_t = t$)**: $\mathbf{u}_t(\mathbf{x}) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0 = -\frac{\mathbf{x} + t\nabla\log p_t(\mathbf{x})}{1 - t}$.

<!--en:7fcb7149-->
- **VP 경로 ($\alpha_t^2 + \sigma_t^2 = 1$)**: $\mathbf{u}_t(\mathbf{x}) = -\frac{1}{2}\beta(t)\big(\mathbf{x} + \nabla\log p_t(\mathbf{x})\big)$.

<!--en:1d837a58-->
- **핵심 결론**: 플로 매칭 속도 신경망과 스코어 기반 확산 모델은 서로 다른 좌표에서 정확히 같은 대상을 학습한다.

<!--en:67e46e69-->
::: {.slide title="단일 지점에서 타깃 사전 검증하기"}

<!--en:8b60e5c1-->
[코드로 보는 경로 간 변환]{.kicker}

<!--en:83f3e74a-->
$t = 0.5$ 의 VP 경로($\alpha_t = 0.28, \sigma_t = 0.96$) 위 점 $\mathbf{x} = (0.5, -0.5)$ 에서 정확한 혼합 `oracle`로 다섯 타깃을 모두 구하고 선형 경로로 변환한다:

<!--en:547993ad-->
::: {.slide title="실용적 조건수: 어느 경로에 어느 타깃이 맞을까?"}

<!--en:9124a48a-->
[수치 안정성과 가중치 차이]{.kicker}

<!--en:e1aacb23-->
- **순수 잡음($\alpha_1 = 0$)에서의 0 나눗셈 특이점**: 잡음 예측(`'eps'`)은 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t\hat{\boldsymbol\epsilon})/\alpha_t$ 로 복원하므로 정확한 순수 잡음에 도달하는 스케줄에서 $\alpha_t \to 0$ 나눗셈이 발생한다(따라서 `'eps'`에는 $\alpha_1 \approx 0.007 > 0$ 인 VP가 필요).

<!--en:45fc0d25-->
- **조건수가 좋은 속도 및 $\mathbf{v}$-예측**: 선형 속도($\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\hat{\mathbf{u}}$)와 코사인 $\mathbf{v}$-예측($\hat{\mathbf{x}}_0 = \alpha_t\mathbf{x}_t - \sigma_t\hat{\mathbf{v}}$)은 $\alpha_t$ 나눗셈 없이 $\hat{\mathbf{x}}_0$ 를 복원한다.

<!--en:3f84af8c-->
::: {.slide title="DDPM 단순 손실 대 스코어 매칭 가중치"}

<!--en:e80f6bb1-->
[역사적 통합]{.kicker}

<!--en:06b82d3c-->
주요 생성 확산 모델 계열들은 각각 하나의 경로, 타깃 사전의 한 타깃, 그리고 하나의 시간 가중치를 선택한 결과에 대응한다:

<!--en:c8778e0b-->
| 생성 모델 계열 | 순방향 경로 | 회귀 타깃 | 디노이징 스코어 매칭과의 관계 |

<!--en:9e9beb07-->
| **NCSN** (Song & Ermon, 2019) | VE ($\alpha_t = 1, \tilde\sigma_i$) | 스코어 $-\boldsymbol\epsilon/\tilde\sigma_i$ | $\tilde\sigma_i^2$ 가중치를 곱해 손실이 $\mathbb{E}\|\tilde\sigma_i\mathbf{s}_{\boldsymbol\theta} + \boldsymbol\epsilon\|^2$ 가 됨 |

<!--en:8ef92214-->
| **DDPM** (Ho 외, 2020) | VP ($\alpha_t^2 + \sigma_t^2 = 1$) | 잡음 $\boldsymbol\epsilon$ | $L_{\textrm{simple}} = \mathbb{E}\|\boldsymbol\epsilon - \boldsymbol\epsilon_{\boldsymbol\theta}(\mathbf{x}_t, t)\|^2 = \mathbb{E}\big[\sigma_t^2\|\mathbf{s}_{\boldsymbol\theta} + \boldsymbol\epsilon/\sigma_t\|^2\big]$ |

<!--en:9d0564c8-->
| **$\mathbf{v}$-예측** (Salimans & Ho, 2022) | 코사인 VP ($\cos\frac{\pi t}{2}$) | 각속도 $\mathbf{v} = \alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ | $(2/\pi)\,\mathbf{u}_t$ 와 동일; $\alpha_1 = 0$ 에서 조건수 양호 |

<!--en:b0307b42-->
| **플로 매칭** (Lipman 외, 2022) | 선형 ($1 - t, t$) | 속도 $\boldsymbol\epsilon - \mathbf{x}_0$ | $\frac{1}{(1-t)^2}\|\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon\|^2$ 와 동일; 직선 경로 위 등속 이동 |

<!--en:36de75c4-->
::: {.slide title="타깃 및 시간별 해석적 손실 하한선"}

<!--en:4517f4a7-->
[훈련 손실이 결코 0에 도달하지 않는 이유]{.kicker}

<!--en:780cff5e-->
- **고정된 $\mathbf{x}_t$ 에서 모든 타깃은 $c_t\mathbf{x}_0 + f(\mathbf{x}_t)$ 꼴**: 따라서 모든 타깃의 줄일 수 없는 손실 하한선은 사후 공분산 대각합의 $c_t^2$ 배이다.

<!--en:0d58c2e7-->
- **$9\times$ 고원 격차($4.91$ 대 $0.54$) 설명**: 선형 속도($c_t = -1/t$)는 $\approx 4.91$ 에서, VP 잡음($c_t = -\alpha_t/\sigma_t$)은 $\approx 0.54$ 에서 평평해지는데, 이는 서로 다른 $c_t^2$ 배율과 두 경로의 시계 속도 차이 때문이다.

<!--en:e362f24d-->
::: {.slide title="정확한 오라클 하한선 대비 초과 손실 측정"}

<!--en:00cefcbf-->
[경로 간 동치성 검증]{.kicker}

<!--en:5f5fdec9-->
$10^6$ 개의 몬테카를로 표본으로 훈련된 선형 속도 신경망(`ema_v`)과 VP 잡음 신경망(`ema_eps`)의 손실을 정확한 오라클 하한선과 신경망 초과 오차 $\mathbb{E}\|\text{net} - \text{oracle}\|^2$ 로 분해한다:

<!--en:fdec55ee-->
**두 신경망은 정확히 동일한 사후 평균을 학습한다**: 오라클 대비 초과 오차는 $\le 0.001$(몬테카를로 표준 오차 미만)이며, 선형 경로 속도 신경망을 `eps_from_velocity`로 VP 잡음 예측기로 질의하면 소수점 아래 네 자리까지 `ema_eps`와 일치한다(손실 $0.540$, 초과 오차 $0.0002$).

<!--en:c479528d-->
::: {.slide title="주의점: 서로 다른 타깃 간 원시 훈련 손실 비교"}

<!--en:3761e17b-->
[실전 진단 가이드]{.kicker}

<!--en:826bb660-->
손실 하한선이 $c_t^2$ 에 비례하므로 확산 및 플로 매칭의 원시 훈련 손실에는 직관에 반하는 세 가지 진단 함정이 있다:

<!--en:ea419047-->
- **함정 1: 높은 수렴 고원 $\neq$ 과소적합**: $4.9$ 에서 멈춘 속도 플로 매칭 손실과 $0.54$ 에서 멈춘 DDPM 잡음 손실은 *둘 다* 베이즈 최적 오라클에서 $0.001$ 이내에 도달한 상태이다.

<!--en:3ece2ef1-->
- **함정 2: 낮은 원시 손실 $\neq$ 더 나은 모델**: $4.9$ 와 $0.54$ 의 $9\times$ 격차는 증폭 인자 $c_t^2$($1/t^2$ 대 $\alpha_t^2/\sigma_t^2$)과 두 경로의 시계 차이에서 비롯된다. 서로 다른 타깃이나 스케줄로 훈련된 모델은 반드시 **공통 타깃 단위**(예: 일치된 log-SNR $\lambda$ 에서의 $\mathbb{E}\|\hat{\mathbf{x}}_0 - \mathbf{x}_0\|^2$)나 생성 표본 품질로 비교해야 한다.

<!--en:7811cdc7-->
- **함정 3: 유한 데이터셋 암기**: $N$ 개 점으로 이루어진 작은 데이터셋의 경험적 최적해는 $N$ 개 디랙 델타 질량의 정확한 사후 평균으로 훈련 표본을 그대로 암기한다(연습 문제 17.2.5). 신경망이 일반화하는 것은 아키텍처의 귀납적 편향이 공간 전반의 속도장을 매끄럽게 평활화하기 때문이다.

<!--en:16e1ee8b-->
::: {.slide title="개념 확인: log-SNR 시계와 타깃 변환"}

<!--en:929b7671-->
[이해도 점검]{.kicker}

<!--en:9db8c264-->
가우스 확률 경로와 타깃 사전에 대한 이해를 점검해 보자:

<!--en:be4d8ffe-->
1. **신호와 잡음이 같아지는 시각 ($\lambda_t = 0$)**: 선형 경로와 $\log \bar\alpha_t = -(0.1t + 9.95t^2)$ 인 VP 경로에서 각각 신호 분산과 잡음 분산이 같아지는($\alpha_t^2 = \sigma_t^2$, 즉 $\lambda_t = 0$) 시각 $t \in [0, 1]$ 은 언제인가?

<!--en:93edb066-->
2. **경로 간 재스케일링**: $t = 0.5$ 에서 VP 경로는 $\alpha_{0.5} = 0.28$, $\sigma_{0.5} = 0.96$ 을 갖는다. 동일한 log-SNR을 갖는 선형 경로 시각 $t_{\textrm{lin}}$ 은 얼마이며, VP 점 $\mathbf{x}_{0.5}$ 에 어떤 스칼라 $c$ 를 곱해야 선형 경로 위에 놓이는가?

<!--en:d6e71d06-->
3. **양 끝점의 잡음 하한선**: 2차원 혼합 분포($d = 2$)에서 왜 VP 잡음 예측 하한선은 $t \to 0$ 일 때 $2$ 에 수렴하고 $t \to 1$ 일 때 $0$ 에 수렴하는가?

<!--en:557b98b6-->
**정답**:

<!--en:52fd2ea3-->
1. **선형**: $1 - t = t \implies \mathbf{t = 0.50}$. **VP**: $\bar\alpha_t = 0.5 \implies 0.1t + 9.95t^2 = \log 2 \approx 0.693 \implies \mathbf{t \approx 0.26}$ (VP는 시간의 $74\%$ 를 잡음 지배 영역에서 보낸다).

<!--en:df941d4a-->
2. **일치된 선형 시각**: $t_{\textrm{lin}} = \frac{\sigma}{\alpha + \sigma} = \frac{0.96}{0.28 + 0.96} \approx \mathbf{0.773}$, 재스케일링 계수 $c = \frac{1}{\alpha + \sigma} = \frac{1}{1.24} \approx \mathbf{0.806}$.

<!--en:4bd08c7b-->
3. $t \to 1$ 이면 $\mathbf{x}_t \approx \boldsymbol\epsilon$ 이므로 $\boldsymbol\epsilon$ 이 거의 정확히 알려져 하한선이 $\text{floor} \to \mathbf{0}$ 으로 수렴한다. $t \to 0$ 이면 미세한 잡음 $\sigma_t\boldsymbol\epsilon$ 을 모드 내 산포와 구별할 수 없어 $\hat{\boldsymbol\epsilon} \to \mathbf{0}$ 이 되고 $\mathbb{E}\|\boldsymbol\epsilon - \mathbf{0}\|^2 = d = \mathbf{2}$ 가 된다.

<!--en:ceceb553-->
::: {.slide title="요약: 가우스 경로와 동치 타깃들"}

<!--en:c5a222f8-->
[핵심 정리]{.kicker}

<!--en:d35f4855-->
| 개념 / 경로 | 수학적 정의 | 핵심 성질 / 불변량 | 확산 모델에서의 실용적 역할 |

<!--en:5d475d12-->
| **분산 보존 (VP)** | $\mathbf{x}_t = \sqrt{\bar\alpha_t}\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\boldsymbol\epsilon$ | $\alpha_t^2 + \sigma_t^2 = 1$; 격자 위 이산 DDPM 연쇄 | 단위 분산 입력의 단위 분산 유지; $\alpha_1 \approx 0.007 > 0$ |

<!--en:37badb4d-->
| **선형 경로 (플로 매칭)** | $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ | 직선 조건부 경로; 속도 $\boldsymbol\epsilon - \mathbf{x}_0$ | 등속으로 정확한 순수 잡음 $(\alpha_1 = 0, \sigma_1 = 1)$ 도달 |

<!--en:3a3111df-->
| **log-SNR 시계** | $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ | $+\infty$ 에서 $-\infty$ 로 단조 감소 | $c = 1/(\alpha_t + \sigma_t)$ 로 모든 가우스 경로를 정렬하는 표준 시계 |

<!--en:8b54fe1f-->
| **조건부 플로 매칭** | $\mathbb{E}\big[\|\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t) - (\dot\alpha_t\mathbf{x}_0 + \dot\sigma_t\boldsymbol\epsilon)\|^2\big]$ | 주변 오차 $\mathbb{E}\|\mathbf{u}_{\boldsymbol\theta} - \mathbf{u}_t\|^2 + C$ 와 동일 | 표본별 쌍으로부터 주변 속도 $\mathbf{u}_t(\mathbf{x})$ 학습 |

<!--en:d2b0ed5f-->
| **타깃 사전** | $\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon}, \nabla \log p_t, \hat{\mathbf{v}}, \mathbf{u}_t$ | 모두 $\mathbf{x}_t$ 와 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 의 아핀 함수 | 훈련된 임의의 예측기를 다른 타깃·스케줄로 변환 |

<!--en:20419ccb-->
| **줄일 수 없는 손실 하한선** | $c_t^2\,\mathbb{E}[\operatorname{tr}\mathrm{Cov}(\mathbf{x}_0 \mid \mathbf{x}_t)]$ | $\approx 0.54$ (VP 잡음) 대 $\approx 4.9$ (선형 속도) | 높은 손실 고원을 설명; 하한선 대비 초과 오차로 모델 순위 비교 |
