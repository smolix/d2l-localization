<!--en:4c69064d-->
# 생성적 적대 신경망

<!--en:ff27bff3-->
100차원 무작위 벡터 $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 를 뽑아 신경망 $G(\mathbf{z})$ 에 통과시켜 이미지를 생성한다고 해 봅시다. 그러한 생성자 신경망을 코드로 적는 데는 몇 줄이면 충분하지만 이를 훈련하는 일이 진짜 난제입니다. 관측된 레이블이나 토큰의 로그 가능도를 최대화하는 분류기나 자기회귀 언어 모델과 달리, 직접 생성자는 최대화할 명시적 밀도 $q(\mathbf{x})$ 없이 이미지 위의 암묵적 분포를 정의합니다. 표본은 추출할 수 있지만 가능도는 평가할 수 없을 때 생성 모델을 어떻게 훈련할 수 있을까요?

<!--en:9cc971e5-->
표본들만으로 분류기가 두 분포를 비교하는 방법은 이미 살펴보았습니다. :numref:`subsec_covariate-shift-correction` 에서 공변량 이동을 보정할 때 훈련 입력과 테스트 입력을 구별하도록 이진 분류기를 훈련했고, 그 최적 로짓은 두 분포 사이의 로그 밀도비를 복원했습니다. :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` 의 연구는 이 이표본 비교를 생성 훈련 원리로 바꾸어 놓았습니다. *생성적 적대 신경망*(generative adversarial network, GAN)에서는 *판별자*(discriminator) 또는 *크리틱*(critic) $D$ 가 실제 데이터와 생성된 샘플을 구별하도록 훈련되는 동안, *생성자*(generator) $G$ 는 판별자가 실제 데이터와 분간하지 못할 샘플을 만들어 내도록 훈련됩니다. 두 밀도를 명시적으로 적어 내는 일 없이도 생성자는 판별자의 그레이디언트를 통해 데이터 분포 대비 자기 샘플들이 어디에 과잉 대표되거나 과소 대표되어 있는지를 학습합니다.

<!--en:3a0ca300-->
범용 이미지 합성에서는 확산 모델과 플로 매칭 모델(:numref:`chap_diffusion`)이 독립형 GAN을 대부분 대체했지만, 적대적 목적 함수는 잠재 확산 모델 배후의 잠재 오토인코더, 신경망 오디오 보코더, 다단계 확산 교사 모델로부터 증류한 1스텝 생성자를 훈련하는 현대 생성 시스템의 핵심 구성 요소로 여전히 활약하고 있습니다.

<!--en:97299268-->
이 장은 세 단계에 걸쳐 적대적 모델링을 전개합니다. 먼저 목적 함수와 발산부터 시작합니다. :numref:`sec_basic_gan` 에서는 최적 로그 손실 판별자, 젠센–섀넌 발산 및 비포화 생성자 손실을 유도하고, :numref:`sec_gan_objectives` 에서는 이 체계를 $f$-발산과 적분 확률 거리(최대 평균 불일치와 Wasserstein-1 거리)로 일반화하며, :numref:`sec_gan_relativistic` 에서는 Bradley–Terry 순위에 기반한 상대론적 쌍 크리틱(RpGAN)을 소개합니다. 다음으로 :numref:`sec_gan_convergence` 에서는 Dirac-GAN 위에서 미니맥스 훈련 동역학을 분석하여 비정칙화 업데이트가 왜 회전하거나 바깥으로 나선을 그리며 발산하는지, 그리고 영중심 그레이디언트 페널티($R_1$ 과 $R_2$)가 어떻게 R3GAN 레시피 :cite:`Huang.Gokaslan.Kuleshov.ea.2024` 를 안정화하는지 보입니다. 마지막으로 :numref:`sec_dcgan` 및 :numref:`sec_gan_conditional` 에서는 특성 공간 평가 지표(FID, KID, $k$-NN 정밀도와 재현율)와 함께 합성곱 아키텍처와 투영 조건부 아키텍처를 이미지 합성으로 확장하며, :numref:`sec_gan_beyond` 에서는 적대적 크리틱이 확산 증류, 이미지 토크나이저, 음성 보코더에서 어떻게 조건부 평균 흐려짐 현상을 막아 주는지 설명합니다.

<!--en:5f1d3268-->
## 표기법 {.unnumbered}

<!--en:12d973c1-->
:numref:`tab_gan_notation` 에 이 장 전반에서 쓰는 표기법을 정리했습니다. 발산과 엔트로피는 nat 단위로 측정하며 :numref:`chap_mdl-information-theory` 의 표기를 따릅니다. $D_{\textrm{KL}}$ 은 쿨백–라이블러 발산, $\mathrm{JS}$ 는 젠센–섀넌 발산, $H$ 는 미분 엔트로피 또는 이산 엔트로피, $H_b(t)$ 는 매개변수 $t$ 인 베르누이 분포의 이진 엔트로피를 나타냅니다.

<!--en:bdf56af1-->
:이 장에서 사용하는 표기법.

<!--en:e31ebed0-->
| 기호 | 의미 | 첫 등장 | 흔히 쓰이는 대체 표기 |

<!--en:800c3ddf-->
| $p$, $q$, $m = \tfrac12(p + q)$ | 데이터 밀도, 생성자 밀도, 균형 혼합 밀도 | :numref:`sec_basic_gan` | $p_{\textrm{data}}$, $p_g$ |

<!--en:3f5823cd-->
| $x \sim p$, $x' \sim q$; $y \in \{0, 1\}$ | 실제 샘플, 생성된 샘플, 출처 레이블($1$ = 실제) | :numref:`sec_basic_gan` | |

<!--en:a1a1f280-->
| $z \in \mathbb{R}^{d_z}$, $G$ | 잠재 벡터와 생성자 신경망($x' = G(z)$) | :numref:`sec_basic_gan` | |

<!--en:86426113-->
| $D$; $V(D)$ | 크리틱/판별자 실제성 로짓; 미니맥스 가치 함수 | :numref:`sec_basic_gan` | |

<!--en:4ad45273-->
| $\rho = p/q$, $\lambda = \log(p/q)$ | 밀도비와 로그 밀도비 | :numref:`sec_basic_gan` | |

<!--en:b3a5ee6c-->
| $w_{\textrm{sat}}$, $w_{\textrm{ns}}$, $w_{\textrm{Rp}}$ | 샘플별 생성자 그레이디언트 가중치(포화, 비포화, 상대론적) | :numref:`sec_basic_gan`, :numref:`sec_gan_relativistic` | |

<!--en:36ed181b-->
| $\eta = p/(p + q)$ | 베이즈 클래스 사후 확률 $P(y = 1 \mid x)$ | :numref:`sec_gan_objectives` | |

<!--en:6dccf4fe-->
| $\ell$, $L(\eta)$, $\Delta_\ell(p, q)$ | 마진 보수, 조건부 베이즈 위험, 베이즈 위험 격차 | :numref:`sec_gan_objectives` | |

<!--en:c0a0882c-->
| $D_f(p \,\|\, q)$; $k(x, x')$ | 볼록 함수 $f$ 에 대한 $f$-발산; 양의 정부호 커널 | :numref:`sec_gan_objectives` | |

<!--en:a28ded29-->
| $\Phi(D)$, $d_{\mathrm{Rp}}(p, q)$ | 상대론적 페어링 목적 함수와 페어링 발산 | :numref:`sec_gan_relativistic` | |

<!--en:c7f6845e-->
| $R_1$, $R_2$; $\gamma$ | 실제 및 생성 샘플에서의 영중심 그레이디언트 페널티; 페널티 가중치 | :numref:`sec_gan_convergence` | |

<!--en:27a93164-->
| $c$, $e_c$, $\phi(x)$ | 조건 변수, 조건 임베딩, 특성 표현 | :numref:`sec_dcgan`, :numref:`sec_gan_conditional` | |

<!--en:61f230be-->
생성적 적대 신경망<br>**암묵적 밀도 추정 · 미니맥스 이표본 게임 · $f$-발산과 IPM · 회전 동역학과 그레이디언트 페널티 · 조건부 생성과 지각 크리틱**

<!--en:84462dec-->
::: {.slide title="가능도 없이 암묵적 생성자 훈련하기"}

<!--en:86e68ef5-->
[핵심 문제]{.kicker}

<!--en:42ff4ccf-->
**암묵적 생성자**는 잠재 벡터 $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_z})$ ($d_z = 100$)를 뽑아 순전파 한 번으로 이미지 $\mathbf{x}' = G(\mathbf{z}) \in \mathbb{R}^{d_x}$ 를 생성하여, 최대화할 다루기 쉬운 밀도 $q(\mathbf{x})$ 없이 샘플링 절차를 직접 정의한다:

<!--en:65e2309c-->
- **저차원 다양체 지지집합**: $100$ 개의 잠재 좌표를 $784$ 개(Fashion-MNIST) 또는 $12{,}288$ 개($64 \times 64$ RGB) 픽셀로 사상하면 생성된 샘플들이 르베그 밀도가 존재하지 않는 얇은 곡면 위에 집중된다.

<!--en:885abde9-->
- **가능도가 오도하는 이유(Theis 외, 2016)**: 참 밀도에 $99\%$ 잡음을 섞은 $\tilde{p} = 0.01\,p_{\textrm{data}} + 0.99\,p_{\textrm{noise}}$ 는 $\log \tilde{p}(\mathbf{x}) \ge \log p_{\textrm{data}}(\mathbf{x}) - \log 100$ 을 만족하여, $99\%$ 순수 잡음을 뿜어내면서도 최적 모델과 $4.6$ nat 이내(이미지의 수천 nat 중 극히 일부)에 든다.

<!--en:c68320d4-->
- **핵심 아이디어**: 가능도 평가를 생성된 샘플을 직접 점검하는 학습된 **이표본 크리틱** $D$ 로 대체한다.

<!--en:94639566-->
::: {.slide title="밀도비 추정으로서의 이표본 분류"}

<!--en:fa562a5e-->
[핵심 메커니즘]{.kicker}

<!--en:7d022792-->
Goodfellow 외(2014)는 **생성자** $G$ 를 **판별자(크리틱)** $D$ 와 맞붙여 이표본 이진 분류를 생성 훈련 원리로 바꾸었다:

<!--en:f1fa3993-->
- **균형 이표본 게임**: 각각 사전 확률 $\frac{1}{2}$ 로 실제 표본 $x \sim p$ 에는 $y = 1$, 생성 표본 $x' = G(z) \sim q$ 에는 $y = 0$ 레이블을 부여한다.

<!--en:798e5da2-->
- **로그 밀도비를 복원하는 최적 크리틱**: 이진 로그 손실을 최소화하면 베이즈 사후 확률 $\sigma(D^\star(x)) = \frac{p(x)}{p(x) + q(x)}$ 를 얻으므로 최적 로짓은 다음과 같다:
  $$D^\star(x) = \log \frac{p(x)}{q(x)} = \lambda(x)$$

<!--en:88707ffb-->
- **밀도 없는 그레이디언트**: $D$ 를 통한 역전파가 생성 샘플 $x' = G(z)$ 를 $\nabla_x D(x')$ 를 따라 오르막으로 밀어 과잉 대표 영역($q > p \implies D^\star < 0$)에서 과소 대표 영역($p > q \implies D^\star > 0$)으로 확률 질량을 옮긴다.

<!--en:c2d36363-->
::: {.slide title="모든 적대적 게임의 세 가지 설계 축"}

<!--en:69ffac88-->
[통합 프레임워크]{.kicker}

<!--en:657ede69-->
- **고전적 미니맥스가 포화되는 이유**: 생성 샘플이 데이터 지지집합을 벗어나면 $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$ 가 그레이디언트 소실과 함께 $\mathrm{JS}(p, q) = \log 2 \approx 0.6931$ nat에서 평평해진다.

<!--en:5dfbaa42-->
- **세 가지 직교 수정 축**: 모든 GAN 목적 함수는 크리틱이 추정하는 대상($D^\star(\lambda)$ 대 증인 함수 $T$), 샘플 채점 방식(단일 샘플 대 Bradley–Terry 쌍), 혹은 크리틱 그레이디언트 정칙화 방식($R_1 + R_2$)을 바꾼다.

<!--en:90fe55c9-->
- **현대화된 R3GAN 레시피(Huang 외, 2024)**: 쌍별 순위 매김(`RpGAN`)을 영중심 페널티 $R_1 + R_2$ 와 결합하여 BatchNorm 없이 회전 동역학을 감쇠시킨다.

<!--en:adf10ab6-->
::: {.slide title="§{num:chap_gans}장 로드맵: 이론, 동역학 및 시스템"}

<!--en:88710d83-->
[아키텍처와 수학 로드맵]{.kicker}

<!--en:f8aad7b5-->
- **제1부: 목적 함수와 발산(§§{sec_basic_gan}–§{num:sec_gan_relativistic})**: 로그 손실 밀도비 추정($D^\star = \log(p/q)$)과 비포화 가중치($2\,D_{\textrm{KL}}(m \,\|\, p)$)에서 $f$-발산, IPM($W_1$, MMD), 상대론적 페어링($d_{\mathrm{Rp}}$)까지 다룬다.

<!--en:5d265cc3-->
- **제2부: 동역학과 수렴(§{sec_gan_convergence})**: Dirac-GAN에서 무페널티 미니맥스 스텝이 왜 궤도를 돌거나 바깥 나선을 그리는지, 그리고 영중심 페널티 $R_1 + R_2$ 가 어떻게 야코비 행렬 고윳값을 열린 왼쪽 반평면으로 옮기는지 분석한다.

<!--en:03c5e235-->
- **제3부: 이미지, 조건화 및 응용(§§{sec_dcgan}–§{num:sec_gan_beyond})**: DCGAN 대 정규화 없는 백본, FID/KID와 $K$-NN 정밀도/재현율, 투영 크리틱, 확산 증류(ADD/DMD2)를 다룬다.

<!--en:72b72fbb-->
::: {.slide title="실행 벤치마크와 학습 가이드"}

<!--en:05adf916-->
[핵심 실습 흐름]{.kicker}

<!--en:2d86ef20-->
- **정확한 밀도의 2차원 가우스 및 혼합 분포(§{sec_basic_gan}–§{num:sec_gan_relativistic})**: 크리틱 로짓을 해석적 $\lambda(x) = \log(p(x)/q(x))$ 와 대조하고 생성자 적합도를 $D_{\textrm{KL}}(q \,\|\, p)$ 와 $\mathrm{JS}(p, q)$ 의 정확한 nat 수치로 측정한다.

<!--en:ea8a9616-->
- **25-가우스 $5 \times 5$ 격자(§{sec_gan_convergence})**: 쌍별 순위 매김과 $R_1 + R_2$ 그레이디언트 페널티 중 어느 쪽이 모드 누락을 없애는지 분리 검증한다.

<!--en:4e8f8ee1-->
- **이미지 및 조건부 합성(§{sec_basic_gan}, §{sec_dcgan}–§{num:sec_gan_conditional})**: Fashion-MNIST($28 \times 28$), 포켓몬 스프라이트($64 \times 64$), 10클래스 CIFAR-10($32 \times 32$)을 훈련한다.

<!--en:9c0b1285-->
- **이봉 회귀와 증류(§{sec_gan_beyond})**: 정확한 닫힌 형태 디노이징 교사를 갖춘 2-띠 벤치마크 $x = c \pm 1 + 0.05\,\xi$ 를 분석한다.

<!--en:e9d832ba-->
::: {.slide title="개념 점검: 적대적 정식화 길잡이"}

<!--en:929b7671-->
[이해도 점검]{.kicker}

<!--en:d36a1bfa-->
장 개요의 세 가지 기초 시나리오로 직관을 점검해 보자:

<!--en:ba1c76c2-->
1. **최적 크리틱 로짓 읽기**: 최적 로그 손실 크리틱이 점 $x_1$ 에서 $D^\star(x_1) = 1.2$, 점 $x_2$ 에서 $D^\star(x_2) = -2.0$ 을 반환한다. 각 점에서의 밀도비 $p(x)/q(x)$ 는 얼마이며 어느 점 근처에서 생성자가 샘플 밀도를 줄여야 하는가?

<!--en:97370dc0-->
2. **세 가지 실패 양상 진단**: 훈련 중 다음 현상을 관측했다. (a) 생성 샘플이 데이터에서 멀리 떨어진 채 생성자 그레이디언트가 거의 0이다. (b) 두 손실은 평형 근처를 맴도는데 생성 샘플들이 주기적으로 궤도를 돈다. (c) "*bird*"를 요청하면 매번 똑같은 전형적인 새만 반환된다. 이 장의 어떤 장치가 각 증상을 해결하는가?

<!--en:557b98b6-->
**정답**:

<!--en:0ece88d0-->
1. $D^\star(x) = \log(p(x)/q(x))$ 이므로 $p(x_1)/q(x_1) = e^{1.2} \approx \mathbf{3.32}$(실제 데이터 밀도가 $3.3\times$ 높음)이고 $p(x_2)/q(x_2) = e^{-2.0} \approx \mathbf{0.135}$(생성자 밀도가 $\approx 7.4\times$ 과밀)이다. 생성자는 **$x_2$** 에서 **$x_1$** 쪽으로 확률 질량을 옮겨야 한다.

<!--en:11e01bae-->
2. **(a)** 거부된 샘플($D(x') \ll 0$)이 단위 그레이디언트 가중치를 유지하도록 **비포화 생성자 손실**(§{sec_basic_gan})이나 매끄러운 페널티 크리틱(§{sec_gan_objectives})을 쓴다. **(b)** 회전 미니맥스 동역학을 감쇠시키도록 **영중심 그레이디언트 페널티 $R_1 + R_2$**(§{sec_gan_convergence})와 지수 이동 평균(**EMA**, §{sec_dcgan})을 추가한다. **(c)** 높은 분류기 정렬도에 가려진 클래스 내 모드 붕괴를 잡아내도록 **클래스별 $K$-NN 재현율**(§{sec_gan_conditional})을 측정한다.

<!--en:a8dec3da-->
::: {.slide title="요약: 핵심 표기법과 장 종합"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:203ebc5e-->
- **이표본 도메인과 로그 비율**: 실제 표본 $x \sim p$ 와 생성 표본 $x' = G(z) \sim q$ 는 균형 혼합 $m = \frac{1}{2}(p + q)$ 를 이루며 최적 크리틱 타깃은 $\lambda(x) = \log(p(x)/q(x))$, 베이즈 사후 확률은 $\eta(x) = \sigma(\lambda(x))$ 이다.

<!--en:6a8cae73-->
- **샘플별 생성자 가중치**: $\nabla_\theta D(G_\theta(z))$ 를 $w_{\textrm{sat}} = \sigma(D(x'))$, $w_{\textrm{ns}} = \sigma(-D(x'))$, 또는 이동 불변 $1 - w_{\textrm{Rp}} = \mathbb{E}_p[\sigma(D(x) - D(x'))]$ 로 재스케일링한다.

<!--en:be63adec-->
- **평형 감쇠**: 영중심 페널티 $R_1 + R_2 = \frac{\gamma}{2}(\mathbb{E}_p\|\nabla_x D\|^2 + \mathbb{E}_q\|\nabla_{x'} D\|^2)$ 는 미니맥스 궤적을 안정화하면서도 $q = p$($\nabla_x D^\star = \mathbf{0}$)에서 0으로 사라진다.
