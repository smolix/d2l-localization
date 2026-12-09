<!--en:7902ddfd-->
# 더 읽을거리

<!--en:34c6c7c0-->
이 절에서는 이 장의 핵심 개념들(밀도비 추정, 발산 정식화, 상대론적 목적 함수, 그레이디언트 페널티, 적대적 사후 학습)을 더 넓은 학계 문헌 및 오픈소스 구현체들과 연결합니다.

<!--en:2683e95e-->
## 추천 입문 자료와 코드베이스

<!--en:e2cac79e-->
1. **국소 수렴과 그레이디언트 페널티**: :citet:`Mescheder.Geiger.Nowozin.2018` 의 연구는 :numref:`sec_gan_convergence` 에서 인용한 국소 수렴 정리를 증명하여 가중치 클리핑과 1중심 페널티(WGAN-GP)가 실패하는 평형 근처에서 영중심 그레이디언트 페널티($R_1$ 과 $R_2$)가 교대 그레이디언트 업데이트를 안정화함을 보였습니다. 저자들의 [GAN stability 저장소](https://github.com/LMescheder/GAN_stability)에 Dirac-GAN과 $R_1$/$R_2$ 정칙화 구현이 포함되어 있습니다.

<!--en:16e9e296-->
2. **현대화된 GAN 기준선(R3GAN)**: :citet:`Huang.Gokaslan.Kuleshov.ea.2024` 의 연구는 상대론적 페어링 손실을 $R_1 + R_2$ 페널티 및 현대적 합성곱 블록과 결합하여 잘 정칙화된 목적 함수가 초기 GAN들의 수많은 임시방편 아키텍처 안정화 장치들을 불필요하게 만듦을 보였습니다([공식 R3GAN 저장소](https://github.com/brownvc/R3GAN)).

<!--en:971361fe-->
3. **평가 지표(정밀도, 재현율, FID, KID)**: :citet:`Kynkaanniemi.Karras.Laine.ea.2019` 의 연구는 샘플 충실도와 모드 커버리지를 분리하는 :numref:`subsec_gan_precision_recall` 의 $k$-NN 정밀도·재현율 지표를 도입했습니다. [StyleGAN3 저장소](https://github.com/NVlabs/stylegan3) :cite:`Karras.Aittala.Laine.ea.2021` 가 전체 규모 FID, KID, 정밀도, 재현율의 참조 구현을 제공합니다.

<!--en:fda0b759-->
4. **적대적 확산 증류**: DMD2 :cite:`Yin.Gharbi.Park.ea.2024` 는 분포 매칭 스코어 증류를 실제 이미지 대비 훈련된 판별자와 결합하여 1스텝 학생 생성자가 다단계 확산 교사를 능가하게 합니다.

<!--en:e9b7586f-->
5. **대화형 시각화와 역사적 서베이**: [NIPS 2016 튜토리얼](https://arxiv.org/abs/1701.00160) :cite:`Goodfellow.2016` 과 [ganhacks 체크리스트](https://github.com/soumith/ganhacks)는 초기 GAN 훈련 휴리스틱들을 잘 담아내고 있으며, [GAN Lab](https://poloclub.github.io/ganlab/) :cite:`Kahng.Thorat.Chau.ea.2018` 은 브라우저 안에서 2차원 생성자·판별자 동역학을 시각화합니다. 대규모 벤치마크 연구인 :citet:`Lucic.Kurach.Michalski.ea.2018` 의 논문은 동일한 하이퍼파라미터 튜닝 예산을 부여하면 수많은 적대적 목적 함수들(:numref:`sec_gan_objectives`)이 비슷한 FID를 달성함을 보였습니다.

<!--en:9a32726f-->
## 목적 함수와 미니맥스 동역학

<!--en:0ad069d1-->
- **최소제곱 GAN(LSGAN) 코딩 체계**: :numref:`sec_gan_objectives` 에서는 0–1 최소제곱 판별자가 $\tfrac14 \chi^2(p \,\|\, m)$ 을 평가함을 보였습니다. :citet:`Mao.Li.Xie.ea.2017` 의 연구는 일반 타깃 레이블 $b$(실제), $a$(가짜), $c$(생성자 타깃)를 분석하여 최적 크리틱에서 생성자 목적 함수가 $\tfrac14 (a + b - 2c)^2 + \tfrac14 (b - a)^2 \chi^2(p \,\|\, m)$, 즉 임의의 $b \neq a$ 에 대해 동일한 $\chi^2$ 발산의 양의 상수 배로 축약됨을 보였습니다.

<!--en:66c091ce-->
- **$f$-GAN을 위한 출력 활성화 함수**: 크리틱 출력 $t$ 가 볼록 켤레 함수 $f^*(t)$ 가 유한한 정의역 안에 놓이도록 보장하기 위해(:numref:`sec_gan_objectives`) :citet:`Nowozin.Cseke.Tomioka.2016` 의 연구는 원시 신경망 출력 $v$ 에 정의역 맞춤형 출력 활성화 함수 $t(v)$ 를 적용합니다. 순방향 KL에는 항등 함수, 역방향 KL($t < 0$)에는 $-e^{-v}$, 젠센–섀넌($t < \log 2$)에는 $\log 2 - \mathrm{softplus}(-v)$ 를 씁니다.

<!--en:5d940e57-->
- **일반 상대론적 발산**: :citet:`Jolicoeur-Martineau.2020` 의 연구는 $\ell(0) = 0$, $\ell'(0) \neq 0$, $\sup_{t > 0} \ell(t) > 0$ 을 만족하는 임의의 오목 보수 $\ell$ 에 대해 상대론적 페어링 목적 함수(:numref:`sec_gan_relativistic`)의 보정된 최적값이 유효한 발산을 정의함을 증명합니다.

<!--en:83ff3113-->
- **쌍선형 미니맥스 문제를 위한 최적화 알고리즘**: 쌍선형 문제 $\min_\theta \max_\psi \theta\psi$ 에서 스텝 크기 $h$ 인 동시 경사 하강법은 매 스텝 원점까지의 거리를 $\sqrt{1 + h^2}$ 배 증폭시킵니다. *외삽 그레이디언트*(extragradient) 기법 :cite:`Korpelevich.1976` 은 선행 탐색(lookahead) 시험점에서 그레이디언트를 평가하여 $0 < h < 1$ 에서 거리를 $\sqrt{1 - h^2 + h^4} < 1$ 배로 수축시킵니다. *낙관적 경사 하강법*(optimistic gradient descent) :cite:`Daskalakis.Ilyas.Syrgkanis.ea.2018` 은 직전 스텝 그레이디언트로 선행 탐색을 근사하며 음의 모멘텀 :cite:`Gidel.Askari-Hemmat.Pezeshki.ea.2019` 은 교대 업데이트를 안정화합니다. 이 기법들이 옵티마이저를 수정하는 반면 대규모 이미지 GAN들은 $R_1$/$R_2$ 그레이디언트 페널티로 목적 함수 자체를 수정합니다(:numref:`sec_gan_convergence`).

<!--en:6dbea5a1-->
## 고정 불일치 척도 대 학습된 불일치 척도

<!--en:cef17807-->
크리틱 신경망 없이 고정된 이표본 거리에 맞서 생성자를 직접 훈련할 수 있을까요? 생성 모멘트 매칭 신경망(generative moment matching networks) :cite:`Li.Swersky.Zemel.2015` 은 고정 커널 MMD(:numref:`sec_gan_objectives`)를 최소화하고, 암묵적 최대 가능도 추정(IMLE) :cite:`Li.Malik.2018` 은 모드 누락을 막기 위해 각 실제 표본을 최근접 생성 샘플에 매칭하며, 슬라이스 Wasserstein 생성자 :cite:`Deshpande.Zhang.Schwing.2018` 는 무작위 사영들에 걸쳐 1차원 최적 수송 거리를 평균 냅니다. 그러나 자연 이미지에서는 고정된 픽셀 공간 커널과 무작위 사영이 지각적 차이를 포착하기 어려워 MMD-GAN :cite:`Li.Chang.Cheng.ea.2017,Binkowski.Sutherland.Arbel.ea.2018` 의 적대적 커널 학습으로 이어졌습니다.

<!--en:acd8039a-->
## 아키텍처, 특성 공간 및 데이터 효율

<!--en:cff84a2d-->
- **아키텍처의 진화(2015–2021)**: DCGAN :cite:`Radford.Metz.Chintala.2015` 과 R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` 사이에는 훈련 안정성과 고해상도 합성을 겨냥한 아키텍처 발전들이 이어졌습니다. 점진적 성장(progressive growing) :cite:`Karras.Aila.Laine.ea.2017`, SAGAN 및 BigGAN의 스펙트럼 정규화와 셀프 어텐션 :cite:`Miyato.Kataoka.Koyama.ea.2018,Zhang.Goodfellow.Metaxas.ea.2019,Brock.Donahue.Simonyan.2019`, 그리고 StyleGAN의 잠재 매핑 신경망, 스타일 변조/복조, 에일리어싱 없는 리샘플링 :cite:`Karras.Laine.Aila.2019,Karras.Laine.Aittala.ea.2020,Karras.Aittala.Laine.ea.2021` 이 대표적입니다.

<!--en:65c9d879-->
- **특성 공간과 평가 지표의 함정**: :citet:`Kynkaanniemi.Karras.Aittala.ea.2023` 의 연구는 Inception-v3 특성들이 ImageNet 클래스 경계에 강하게 좌우되는 반면 자기지도 DINOv2 특성들이 인간의 지각 판단과 더 잘 부합함을 보였습니다 :cite:`Stein.Cresswell.Hosseinzadeh.ea.2023,Karras.Aittala.Kynkaanniemi.ea.2024`. 또한 에일리어싱이 낀 이미지 리사이징이 FID를 왜곡할 수 있으며 :cite:`Parmar.Zhang.Zhu.2022` 유한 표본 FID 편향은 모델에 의존하는 기울기로 $O(1/n)$ 스케일링을 따릅니다 :cite:`Chong.Forsyth.2020`.

<!--en:4d1bda5c-->
- **크리틱 내부의 사전 학습 특성**: Projected GAN :cite:`Sauer.Chitta.Muller.ea.2021` 과 StyleGAN-T :cite:`Sauer.Karras.Laine.ea.2023` 는 동결된 사전 학습 비전 백본 위에 가벼운 판별자 헤드를 얹어 수렴을 가속하는데, 이 방식을 쓸 때는 반드시 독립적인 특성 추출기로 평가해야 합니다.

<!--en:caecb887-->
- **그레이디언트 페널티 비용 상각**: $R_1$ 과 $R_2$ 는 크리틱을 통한 2차 역전파를 요구하므로 StyleGAN2는 16미니배치마다 한 번씩만 페널티를 계산하며(*지연 정칙화*, lazy regularization, :citet:`Karras.Laine.Aittala.ea.2020`), 대규모 비디오 확산 사후 학습은 작은 가우스 입력 교란 아래 유한 차분으로 $R_1$ 을 근사합니다 :cite:`Lin.Xia.Ren.ea.2025`.

<!--en:42142a37-->
- **비누수 데이터 증강**: 작은 데이터셋에서 크리틱은 훈련 이미지를 빠르게 암기합니다(:numref:`sec_dcgan`). 적응형 판별자 증강(ADA) :cite:`Karras.Aittala.Hellsten.ea.2020` 과 DiffAugment :cite:`Zhao.Liu.Lin.ea.2020` 는 그레이디언트 경로 내부에서 실제 및 생성 이미지 양쪽에 가역적이고 *비누수적인* 변환을 적용하여 타깃 분포를 훼손하지 않으면서 크리틱 과적합을 막습니다.

<!--en:84f41cf8-->
## 조건화, 변환 및 현대 하이브리드 시스템

<!--en:2a5e6f9e-->
- **특성 변조 층**: :numref:`sec_gan_conditional` 의 채널별 아핀 변조 $a(c) \odot h + b(c)$ 는 조건부 배치 정규화 :cite:`De-Vries.Strub.Mary.ea.2017`, FiLM :cite:`Perez.Strub.De-Vries.ea.2018`, 스타일 전이용 적응형 인스턴스 정규화(AdaIN) :cite:`Huang.Belongie.2017`, 시맨틱 이미지 합성용 공간 가변 SPADE :cite:`Park.Liu.Wang.ea.2019` 등의 이름으로 등장합니다.

<!--en:d13d9eec-->
- **쌍 데이터 및 비쌍 데이터 이미지–이미지 변환**: Pix2pix :cite:`Isola.Zhu.Zhou.ea.2017` 는 $L_1$ 복원을 선명하게 다듬도록 U-Net 생성자를 패치 수준 판별자(PatchGAN)와 짝짓습니다. CycleGAN :cite:`Zhu.Park.Isola.ea.2017` 은 순환 일관성($F(G(x)) \approx x$)을 강제해 비쌍 도메인으로 변환을 확장하지만 도메인 간 엔트로피가 다를 때 순환 일관 사상이 고주파 스테가노그래피 교란 속에 원본 정보를 숨겨 둘 수 있습니다 :cite:`Chu.Zhmoginov.Sandler.2017`.

<!--en:900beb96-->
- **토크나이저, 소수 스텝 증류 및 보코더**: 시각 토크나이저(VQGAN, ViTok)에서 적대적 디코더 손실은 픽셀별 PSNR을 내주고 지각적 복원 품질을 높입니다 :cite:`Esser.Rombach.Ommer.2021,Hansen-Estruch.Yan.Chung.ea.2025,Hansen-Estruch.Chen.Ramanujan.ea.2026`. 확산 증류에서는 LADD :cite:`Sauer.Boesel.Dockhorn.ea.2024`(FLUX.1-schnell에서 사용됨, :citet:`BlackForestLabs.2024` 참조)와 SDXL-Lightning :cite:`Lin.Wang.Yang.2024` 이 잠재 공간이나 패치 공간에 직접 판별자를 적용하는 한편, MeanFlow :cite:`Geng.Deng.Bai.ea.2025` 와 연속 시간 일관성 모델 :cite:`Lu.Song.2025` 은 크리틱 없는 소수 스텝 회귀 목적 함수를 탐구합니다. 음성 합성에서는 RAF :cite:`Lee.Choi.2026` 가 :numref:`sec_gan_relativistic` 의 상대론적 페어링 목적 함수로 BigVGAN :cite:`Lee.Ping.Ginsburg.ea.2023` 을 개선합니다.

<!--en:d598dcf4-->
- **암묵적 크리틱으로서의 가능도 모델(DDO)**: 직접 판별 최적화(direct discriminative optimization) :cite:`Zheng.Chen.Chen.ea.2025` 는 크리틱 자체를 로그 가능도비 $D_\theta(x) = \beta \log(q_\theta(x) / q_{\textrm{ref}}(x))$ 로 매개변수화하여 별도의 판별자 신경망 없이 동결 기준 복사본 $q_{\textrm{ref}}$ 대비 가능도 모델이나 확산 모델 $q_\theta$ 를 미세 조정합니다(:exref:`ex_adversarial-losses-ddo-plays-log-loss` 참조).

<!--en:78ea4de4-->
[토론](https://d2l.discourse.group/t/36874)
