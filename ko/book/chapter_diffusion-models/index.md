<!--en:98cdb6cb-->
# 확산 모델

<!--en:ae2dba21-->
:numref:`chap_gans` 의 적대적 생성 모델에서는 잡음을 데이터로 매핑하는 생성자에 직접적인 회귀 타깃이 없었기 때문에 판별자나 크리틱이라는 두 번째 신경망이 필요했습니다. *확산 모델*(diffusion model)과 *플로 매칭*(flow matching) 모델은 각 훈련 표본을 가우스 잡음으로 점진적으로 훼손하여 직접적인 회귀 타깃을 구성합니다. 작은 가우스 잡음 스텝을 역전시키려면 잡음이 섞인 관측값이 주어졌을 때 깨끗한 데이터의 조건부 기댓값을 추정하면 됩니다.

<!--en:0904a9bc-->
이 관점은 비평형 열역학 및 *디노이징 확산 확률 모델*(denoising diffusion probabilistic model, DDPM) :cite:`sohl2015deep,ho2020denoising`, 스코어 기반 생성 모델링 :cite:`song2019generative,song2021score`, 그리고 플로 매칭 및 *확률적 보간자*(stochastic interpolants) :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023` 라는 세 가지 연구 흐름을 하나로 통합합니다. 세 정식화 모두에서 단일 신경망이 모든 잡음 수준 $t \in [0, 1]$ 에 걸쳐 깨끗한 데이터(또는 동등하게 추가된 잡음, 스코어 $\nabla_{\mathbf{x}} \log p_t(\mathbf{x})$, 혹은 경로를 따르는 속도)를 예측하도록 학습하며, 수치 샘플러가 이 예측들을 $t = 1$ 의 순수 잡음에서 $t = 0$ 의 데이터까지 역방향으로 적분합니다.

<!--en:d29c91cc-->
적대적 미니맥스 목적 함수를 회귀로 대체하면 GAN의 세 가지 한계가 해결됩니다. 훈련에 제곱 오차로 최적화되는 단일 신경망만 필요하고, 가중 회귀 손실이 로그 가능도에 대한 변분 하한(그리고 확률 흐름 ODE를 통한 정확한 로그 가능도)을 제공하며, 가능도 목적 함수가 누락된 모드에 큰 페널티를 부과합니다. 이 장 전반에서는 분산 보존 경로 위의 DDPM 잡음 예측기와 함께 선형 경로 $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ 를 따르는 속도를 회귀하는 정식화 :cite:`Esser.Kulal.Blattmann.ea.2024` 를 기본 모델로 사용합니다.

<!--en:bcfb3e03-->
처음 세 절에서는 참 밀도, 스코어, 사후 평균, 속도장이 모두 닫힌 형태로 주어지는 2차원 3-성분 가우스 혼합 분포 위에서 수학적·알고리즘적 핵심을 완성합니다. 이어서 :numref:`sec_diffusion-images` 에서는 Fashion-MNIST 이미지로 넘어가 시간 조건부 U-Net, Fréchet 거리 평가, 분류기 없는 가이던스를 도입합니다. 그다음 네 절에서는 샘플러(:numref:`sec_diffusion-samplers`), 가능도 하한과 설계 공간(:numref:`sec_diffusion-design-space`), 잠재 확산과 트랜스포머 백본(:numref:`sec_diffusion-latent`), 흐름 사상(flow map)을 통한 소수 스텝 증류(:numref:`sec_diffusion-few-step`)를 차례로 살펴봅니다. 마지막으로 :numref:`sec_diffusion-discrete` 에서는 가우스 잡음을 토큰 마스킹으로 대체하여 확산 모델을 이산 토큰 시퀀스로 확장합니다. 긴 수학적 증명은 :numref:`chap_mdl-dynamics` 에 수록되어 있으며, 외부 튜토리얼, 강의, 참조 구현은 :numref:`sec_diffusion-further-reading` 에 모아 두었습니다.

<!--en:ff904380-->
확산 및 흐름 기반 생성 모델<br>**디노이징과 스코어 · 가우스 확률 경로 · ODE 및 SDE 적분 · U-Net과 DiT · 고속 샘플러 · 이산 마스킹**

<!--en:76656029-->
::: {.slide title="확산 모델이 적대적 미니맥스 게임을 대체하는 이유"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:14851172-->
무작위 잡음을 데이터로 매핑하는 생성자에는 직접적인 지도 타깃이 없으므로 GAN은 경쟁하는 판별자를 함께 훈련해야 한다. 점진적 가우스 훼손은 모든 잡음 수준에서 명시적 회귀 타깃을 만든다:

<!--en:69e4cf4b-->
- **단일 신경망 회귀**: 훈련 표본 $\mathbf{x}_0$ 를 $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ 으로 훼손하면 단일 신경망이 제곱 오차로 깨끗한 점, 추가된 잡음, 스코어 또는 속도를 직접 회귀할 수 있다.

<!--en:d614b1a5-->
- **정확한 가능도와 하한**: 가중 디노이징 손실은 음의 로그 가능도 $-\log p_{\boldsymbol\theta}(\mathbf{x}_0)$ 의 상한을 제공하며, 결정론적 확률 흐름 ODE는 변수 변환을 통해 정확한 로그 밀도를 계산한다.

<!--en:9b7f684b-->
- **모드 커버리지 보장**: 기대 음의 로그 가능도 $\mathbb{E}_p[-\log p_{\boldsymbol\theta}] = H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$ 를 최소화하면 데이터 모드를 하나라도 누락할 때 큰 페널티가 부과된다.

<!--en:62dbfe0d-->
::: {.slide title="가우스 경로와 공유 로그 신호 대 잡음비 시계"}

<!--en:7dd17f06-->
[순방향 훼손과 시간 규약]{.kicker}

<!--en:3958f321-->
이 장의 모든 연속 모델은 $t = 0$ 의 깨끗한 데이터와 $t = 1$ 의 표준 정규 잡음 $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 사이를 보간한다:

<!--en:4e3aa045-->
- **선형 경로 (플로 매칭 기본값)**: $\alpha_t = 1 - t$, $\sigma_t = t$ 로 두어 각 훈련 쌍을 일정한 조건부 속도 $\dot{\mathbf{x}}_t = \boldsymbol\epsilon - \mathbf{x}_0$ 로 이동시킨다.

<!--en:e712d695-->
- **분산 보존(VP) 경로 (DDPM)**: $T = 1{,}000$ 개의 이산 순방향 스텝에 걸쳐 $\alpha_t^2 + \sigma_t^2 = 1$ 로 단위 분산을 유지한다.

<!--en:46f3992f-->
- **표준 log-SNR 시계**: $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ 는 $t = 0$ 의 $+\infty$ 에서 $t = 1$ 의 $-\infty$ 까지 감소하며, 샘플러는 항상 $t = 1$ 에서 $t = 0$ 으로 역방향 적분한다.

<!--en:172b8637-->
::: {.slide title="단일 사후 평균이 통합하는 네 가지 회귀 타깃"}

<!--en:75ce520f-->
[수학적 핵심]{.kicker}

<!--en:552bed7f-->
제곱 오차는 입력이 주어졌을 때의 조건부 기댓값에서 최소화되므로, 표본별 타깃으로 훈련하면 사후 평균 $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 를 복원한다:

<!--en:0c6810e1-->
- **Tweedie 항등식**: 깨끗한 점의 사후 평균과 잡음의 사후 평균 $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$ 는 주변 밀도 $p_t$ 의 스코어를 결정한다:
  $$\nabla_{\mathbf{x}_t} \log p_t(\mathbf{x}_t) = -\frac{\hat{\boldsymbol\epsilon}(\mathbf{x}_t)}{\sigma_t}$$

<!--en:e7977c67-->
- **아핀 타깃 동치성**: $\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0 + \sigma_t \hat{\boldsymbol\epsilon}$ 이므로 깨끗한 예측 $\hat{\mathbf{x}}_0$, 잡음 $\hat{\boldsymbol\epsilon}$, 스코어 $\nabla \log p_t$, 주변 속도 $\mathbf{u}_t = \dot\alpha_t \hat{\mathbf{x}}_0 + \dot\sigma_t \hat{\boldsymbol\epsilon}$ 는 서로 아핀 재매개변수화 관계에 있다.

<!--en:e8d2cc35-->
- **역시간 적분**: 수치 ODE 또는 SDE 솔버가 $\mathbf{x}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 에서 $\mathbf{x}_0$ 까지 $\mathbf{u}_t(\mathbf{x})$ 를 적분한다.

<!--en:9f3d2260-->
::: {.slide title="문헌 간 시간 규약 변환하기"}

<!--en:7c962db8-->
[확산 논문 대 플로 매칭 논문 읽기]{.kicker}

<!--en:19cde150-->
확산 논문은 깨끗한 데이터를 $t = 0$ 에 두는 반면, 많은 플로 매칭 논문은 시계를 뒤집어 잡음을 $t = 0$ 에 둔다:

<!--en:9dc1a6ff-->
- **이 책의 규약 (확산 표준)**: 깨끗한 데이터는 $t = 0$ ($\mathbf{x}_0$), 순수 잡음은 $t = 1$ ($\mathbf{x}_1 = \boldsymbol\epsilon$) 에 위치하며 생성은 $t = 1$ 에서 $t = 0$ 으로 적분한다.

<!--en:9df74f98-->
- **플로 매칭 논문 변환**: 시간 $t_{\textrm{FM}}$ 을 $1 - t$ 로 치환하고 초기 잡음 $\mathbf{x}_0^{\textrm{FM}}$ 을 $\boldsymbol\epsilon$ 으로, 목표 데이터 $\mathbf{x}_1^{\textrm{FM}}$ 을 $\mathbf{x}_0$ 로 대응시킨 뒤 모든 속도 벡터의 부호를 반전한다 ($\mathbf{v}_t^{\textrm{FM}} = -\mathbf{u}_{1-t}$).

<!--en:c84ca325-->
- **log-SNR을 통한 점검**: 논문의 $t = 0.8$ 이 높은 SNR($\lambda > 0$, 대부분 데이터)인지 낮은 SNR($\lambda < 0$, 대부분 잡음)인지 항상 확인한다.

<!--en:7818f8e3-->
::: {.slide title="§{num:chap_diffusion}장 전반의 핵심 벤치마크"}

<!--en:f3f40f68-->
[실험적 기반]{.kicker}

<!--en:12d83417-->
모든 이론적 주장과 아키텍처 선택은 정확한 기준해나 보정된 특성 지표가 존재하는 통제된 벤치마크 위에서 검증된다:

<!--en:675e2b20-->
- **2차원 3-모드 가우스 혼합 (§{sec_diffusion-denoising}–§{num:sec_diffusion-integration}, §{sec_diffusion-design-space}, §{sec_diffusion-few-step})**: 가중치 $(0.5, 0.3, 0.2)$, 폭 $s = 0.5$ 로 정확한 밀도, 스코어, 사후 평균, 속도, 엔트로피($\approx 2.5$ nat)가 닫힌 형태로 주어진다.

<!--en:8cfbe205-->
- **Fashion-MNIST 픽셀 및 잠재 공간 (§{sec_diffusion-images}–§{num:sec_diffusion-few-step})**: $[-1, 1]$ 범위의 $28 \times 28$ 이미지와 $7 \times 7 \times 4$ VAE 잠재 표현을 유한 표본 실제-대-실제 기준 바닥선 대비 Fréchet 거리(FD)로 평가한다.

<!--en:086ba720-->
- **이산 토큰 시퀀스 (§{sec_diffusion-discrete})**: 토큰 마스킹 $[\textrm{M}]$ 으로 훼손된 양자화 $32 \times 32$ 격자 쌍과 784-토큰 이진 의류 이미지를 다룬다.

<!--en:abec5550-->
::: {.slide title="§{num:chap_diffusion}장 로드맵: 스코어 매칭부터 이산 토큰까지"}

<!--en:123f19cf-->
[학습 가이드]{.kicker}

<!--en:61afbee2-->
- **§{sec_diffusion-denoising}–§{num:sec_diffusion-integration} 핵심 이론**: 디노이징 스코어 매칭, Tweedie 공식, 가우스 경로($\lambda_t$), 역방향 ODE/SDE 수송(훈련된 MLP가 정확한 2D 오라클 가중치를 $0.004$ 이내로 복원).

<!--en:a2ad194e-->
- **§{sec_diffusion-images}–§{num:sec_diffusion-design-space} 이미지, 고속 솔버 및 설계 공간**: U-Net + CFG($\approx 90\%$ 클래스 일치도), 20-NFE Heun 및 다단계 솔버, 연속 ELBO($w(\lambda) \equiv 1$), EDM 선조건화.

<!--en:1d327088-->
- **§{sec_diffusion-latent}–§{num:sec_diffusion-discrete} 잠재 확산, 소수 스텝 및 이산 토큰**: KL 오토인코더 + `adaLN-Zero` DiT($>10\times$ 적은 FLOPs), 2-시간 흐름 사상 증류($2$ 회 점프로 $15$ 오일러 스텝 필적), 흡수 마스크 확산($0.17$ bpp).
