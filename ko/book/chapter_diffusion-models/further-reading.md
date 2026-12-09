<!--en:7902ddfd-->
# 더 읽을거리

<!--en:243f93d1-->
이 절에서는 이 장에서 발전시킨 기법들을 심화·확장하는 단행본, 튜토리얼, 참조 구현 및 주요 원전 문헌들을 모아 소개합니다.

<!--en:21b2a03a-->
## 단행본, 강의 및 참조 코드

<!--en:08face5d-->
- [*The Principles of Diffusion Models*](https://arxiv.org/abs/2510.21890) :cite:`Lai.Song.Kim.ea.2025` 는 변분 추론, 스코어 기반, 흐름 기반의 세 갈래 경로를 따라 확산 모델을 유도하고 세 관점이 어디에서 하나로 만나는지 보여 줍니다.

<!--en:7dd3f191-->
- MIT 6.S184 강의의 [강의 노트, 영상 및 실습 자료](https://diffusion.csail.mit.edu/) :cite:`Holderrieth.Erives.2025` 는 플로 매칭, 잠재 확산 트랜스포머, 이산 확산을 폭넓게 다룹니다.

<!--en:7224b94e-->
- [*Diffusion Meets Flow Matching*](https://diffusionflow.github.io/) :cite:`Gao.Hoogeboom.Heek.ea.2024` 은 스케줄 재스케일링 아래에서 DDIM과 오일러 플로 매칭 샘플러가 동치임을 대화형 그림으로 직관적으로 보여 줍니다.

<!--en:94286aad-->
- [*Flow Matching Guide and Code*](https://arxiv.org/abs/2412.06264) :cite:`Lipman.Havasi.Holderrieth.ea.2024` 와 공식 [라이브러리](https://github.com/facebookresearch/flow_matching)는 :numref:`sec_diffusion-gaussian-paths` 의 엄밀한 증명과 참조 코드를 제공합니다.

<!--en:ecb3c42c-->
- [*Step-by-Step Diffusion*](https://arxiv.org/abs/2406.08929) :cite:`Nakkiran.Bradley.Zhou.ea.2025` 은 확률 미적분학 없이 초등 확률론만으로 결정론적·확률적 샘플러(:numref:`sec_diffusion-integration` 및 :numref:`sec_diffusion-samplers`)를 유도합니다.

<!--en:292b57c7-->
- Sander Dieleman의 [기술 블로그](https://sander.ai/)는 주파수 공간 디노이징 :cite:`Dieleman.2024`, 잠재 표현과 모델링 용이성 :cite:`Dieleman.2025`, 흐름 사상 :cite:`Dieleman.2026`, 언어 모델에서의 연속 확산 대 이산 확산 :cite:`Dieleman.2026b` 을 깊이 있게 분석합니다.

<!--en:f4863c1d-->
- 대표적인 참조 구현으로는 [공식 DDPM 저장소](https://github.com/hojonathanho/diffusion) :cite:`ho2020denoising`, [Score SDE 저장소](https://github.com/yang-song/score_sde_pytorch) :cite:`song2021score`, [MDLM 저장소](https://github.com/kuleshov-group/mdlm) :cite:`Sahoo.Arriola.Schiff.ea.2024` 가 있습니다.

<!--en:c50e15d7-->
- [*Deep Generative Models* 강의](https://kuleshov-group.github.io/dgm-website/) :cite:`Kuleshov.2023`, Yang Song의 [스코어 기반 생성 모델 튜토리얼](https://yang-song.net/blog/2021/score/) :cite:`Song.2021`, Lilian Weng의 [*What Are Diffusion Models?*](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) :cite:`Weng.2021`, 그리고 :citet:`Luo.2022` 의 해설 논문은 스코어 매칭과 변분 확산에 대한 친절한 입문을 제공합니다.

<!--en:bad89039-->
특히 다섯 편의 원전 논문이 현대 확산 모델의 주춧돌을 놓았습니다. :citet:`Karras.Aittala.Aila.ea.2022` 의 EDM은 샘플러, 선조건화, 잡음 스케줄을 독립된 축으로 분리했고, :citet:`Esser.Kulal.Blattmann.ea.2024` 의 Stable Diffusion 3는 정류 흐름을 멀티모달 확산 트랜스포머와 결합했으며, :citet:`Lu.Zhou.Bao.ea.2025` 의 DPM-Solver++는 가이던스 아래에서의 고차 솔버를 분석했고, :citet:`Lu.Song.2025` 의 sCM은 연속 시간 일관성 모델을 대규모로 안정화했으며, :citet:`Sahoo.Arriola.Schiff.ea.2024` 의 MDLM은 마스크 이산 확산의 깔끔한 정식화를 확립했습니다. 인접한 주제는 :numref:`sec_gan-further-reading`(적대적 및 분포 매칭 증류, FID 평가) 및 :numref:`sec_mdl-dynamics-further-reading`(지수 적분기, 스코어 오차 한계, 슈뢰딩거 다리)에서 함께 다룹니다.

<!--en:0bde3a80-->
## 에너지 기반 모델과 스코어 매칭

<!--en:358d6d8c-->
**에너지 기반 모델 훈련.** :citet:`Song.Kingma.2021` 의 논문은 비정규화 밀도의 최대 가능도 훈련 기법들을 종합 정리합니다. 대조 발산(contrastive divergence) :cite:`Hinton.2002` 은 짧은 MCMC 연쇄를 실제 데이터 점에서 출발시키므로 분리된 모드들 사이를 혼합하지 못하는 반면(:numref:`sec_diffusion-denoising`), 지속적 대조 발산(persistent contrastive divergence) :cite:`Tieleman.2008,Du.Mordatch.2019` 은 매개변수 업데이트 사이에 연쇄 상태를 계속 유지합니다.

<!--en:2edb1f15-->
**잡음 대조 추정(NCE).** 미분으로 정규화 상수를 소거하는 대신 :citet:`Gutmann.Hyvarinen.2012` 의 연구에서는 정규화 상수를 학습 가능한 스칼라 매개변수로 취급하고 알려진 잡음 분포와의 로지스틱 회귀 분류를 통해 모델을 훈련합니다.

<!--en:49172c91-->
**스코어 매칭의 통계적 한계.** 저밀도 골짜기 너머 모드 가중치에 대한 피셔 발산의 맹점(:numref:`sec_diffusion-denoising`)은 :citet:`Wenliang.Kanagawa.2020` 의 연구에서 분석되었으며, :citet:`Koehler.Heckett.Risteski.2022` 의 연구는 등주 상수(isoperimetric constants)를 통해 스코어 매칭의 통계적 효율 한계를 정립했습니다.

<!--en:843ff3c7-->
**잡음 사다리 설계 휴리스틱.** :citet:`Song.Ermon.2020` 의 연구는 기하 잡음 사다리(:numref:`sec_diffusion-gaussian-paths`)를 설계하는 네 가지 실전 규칙, 즉 최대 잡음 스케일을 훈련 표본 간 최대 쌍별 거리로 맞추고, 높은 확률 껍질들이 서로 겹치도록 인접 수준 간격을 촘촘히 잡으며(:numref:`sec_diffusion-gaussian-paths` 의 :exref:`ex_gaussian-paths-ladder-spacing` 참조), 랑주뱅 스텝 크기를 조율하고 가중치에 지수 이동 평균을 적용하는 처방을 제시했습니다.

<!--en:43c71512-->
**경험적 베이즈(empirical Bayes).** Tweedie 공식은 원래 경험적 베이즈 추정 :cite:`Robbins.1956` 에서 유래했으며, :citet:`Efron.2011` 의 연구가 고차원 추정의 선택 편향을 보정하는 도구로 이를 널리 알렸습니다.

<!--en:6b534ab1-->
## 이미지 신경망과 가이던스

<!--en:f06c3c9d-->
**대규모 U-Net 아키텍처.** :citet:`Dhariwal.Nichol.2021`(ADM)은 DDPM U-Net에 다중 해상도 어텐션, 잔차 리샘플링, 적응형 그룹 정규화를 보강했습니다. :citet:`Karras.Aittala.Lehtinen.ea.2024`(EDM2)는 활성화값과 가중치 크기를 보존하도록 U-Net을 재설계하고 주기적 체크포인트들로부터 사후에 임의 반감기의 EMA를 재구성하는 기법을 도입했습니다.

<!--en:6f1d843b-->
**과포화 없는 가이던스.** 큰 가이던스 스케일은 픽셀 강도를 과포화시킬 수 있습니다 (:numref:`sec_diffusion-images` 의 :exref:`ex_image-diffusion-thresholding` 참조). :citet:`Sadat.Hilliges.Weber.2025` 의 연구에서는 가이던스 업데이트를 조건부 예측에 평행한 성분과 직교하는 성분으로 분해한 뒤 평행 성분을 감쇠시켜 과포화를 방지합니다.

<!--en:8ecba538-->
**공간적 조건화.** ControlNet :cite:`Zhang.Rao.Agrawala.2023` 은 영-초기화 층들로 연결된 인코더의 훈련 가능한 복사본을 사용하여 에지, 깊이, 인체 자세 같은 공간 맵을 사전 학습된 텍스트-이미지 모델에 조건으로 부여합니다.

<!--en:d3bea0c1-->
## 평가, 암기 및 일반화

<!--en:a8fd78b6-->
**프롬프트 정렬 평가.** Fréchet 거리는 프롬프트 충실도가 아니라 분포 유사성을 재므로, CLIPScore :cite:`Hessel.Holtzman.Forbes.ea.2021` 는 결합 임베딩 공간에서 이미지–캡션 유사도를 측정하고 GenEval :cite:`Ghosh.Hajishirzi.Schmidt.2023` 은 객체 검출기로 물체 개수, 위치, 속성을 검증합니다.

<!--en:26873971-->
**훈련 데이터 암기.** :citet:`Carlini.Hayes.Nasr.ea.2023` 의 연구는 대규모 텍스트-이미지 모델에서 훈련 이미지와 거의 동일한 복제본들을 추출해 보였으며, :citet:`Biroli.Bonnaire.deBortoli.ea.2024` 의 연구는 역방향 과정에서 클래스 확정(분화, speciation)과 개별 훈련 점 암기(붕괴, collapse)에 대응하는 뚜렷한 동역학적 영역들을 규명했습니다.

<!--en:f95f5085-->
**디노이저의 일반화 원리.** 유한 훈련 세트에서 디노이징 목적 함수의 정확한 경험적 최소화점은 훈련 세트를 통째로 암기하지만, :citet:`Bertrand.Gagneux.Massias.ea.2025` 의 연구는 타깃 잡음만으로는 신경망의 일반화를 설명할 수 없음을 보였습니다. 서로소인 데이터 부분집합 위에서 따로 훈련된 디노이저들도 거의 동일한 스코어 벡터장을 학습하며 :cite:`Kadkhodaie.Guth.Simoncelli.ea.2024`, 이는 상당 부분 합성곱의 지역성(locality)과 등변성에서 비롯됩니다 :cite:`Kamb.Ganguli.2025`(전반적인 해설은 :citet:`Massias.Bertrand.2026` 참조).

<!--en:d29b7e35-->
## 샘플러, 편집 및 역문제

<!--en:f945cc79-->
**가이던스 샘플링용 고차 솔버.** 큰 가이던스 스케일은 고차 잡음 예측 솔버들을 불안정하게 만듭니다 (:numref:`sec_diffusion-samplers` 의 :exref:`ex_samplers-dpm-solver` 참조). DPM-Solver++ :cite:`Lu.Zhou.Bao.ea.2025` 는 대신 깨끗한 이미지 추정치로 다단계 업데이트를 매개변수화하며, UniPC :cite:`Zhao.Bai.Rao.ea.2023` 는 추가 신경망 평가 비용이 0인 보정자(corrector) 스텝을 덧붙입니다.

<!--en:278a52df-->
**ODE 솔버의 확률적 탐색.** :citet:`Karras.Aittala.Aila.ea.2022` 의 연구는 매 Heun 스텝 직전에 소량의 잡음을 주입하며, Restart 샘플링 :cite:`Xu.Deng.Cheng.ea.2023` 은 결정론적 ODE 적분과 더 큰 폭의 순방향 잡음 점프를 번갈아 수행해 누적된 이산화 오차를 수축시킵니다.

<!--en:c02f2f27-->
**정확한 역변환.** DDIM 역변환(:numref:`sec_diffusion-samplers`)은 분류기 없는 가이던스 아래에서 이산화 오차가 누적되므로, 널 텍스트 역변환 :cite:`Mokady.Hertz.Aberman.ea.2023` 은 비가이던스 궤적 주위에서 무조건부 임베딩을 최적화하고 EDICT :cite:`Wallace.Gokul.Naik.2023` 는 결합 아핀 변환을 사용해 수학적으로 정확한 가역성을 달성합니다.

<!--en:d5ace9b1-->
**재훈련 없는 역문제 해법.** 디블러링이나 초해상화 같은 선형 역문제에 대해 확산 사후 샘플링(DPS) :cite:`Chung.Kim.Mccann.ea.2023` 은 사후 평균 $\hat{\mathbf{x}}_0(\mathbf{x}_t)$ 에서 관측 가능도 그레이디언트를 근사하며, DDRM :cite:`Kawar.Elad.Ermon.ea.2022` 은 관측 연산자의 특잇값 스펙트럼 영역에서 작동합니다.

<!--en:01e8f000-->
## 스케줄, 가중치 부여 및 가능도

<!--en:d3bf9c07-->
**학습된 역방향 분산.** 코사인 스케줄(:numref:`sec_diffusion-gaussian-paths`)과 더불어 :citet:`Nichol.Dhariwal.2021` 의 연구는 역방향 분산을 $\tilde\beta_k$ 와 $\beta_k$ 사이의 학습 가능한 보간으로 매개변수화하고 변분 상한으로 훈련합니다.

<!--en:ad9f0f6f-->
**Min-SNR 가중치.** :citet:`Hang.Gu.Li.ea.2023` 의 연구는 깨끗한 이미지 제곱 오차에 $\min(\mathrm{SNR}_t, \gamma)$ 가중치(잡음 오차 기준 $\min(1, \gamma e^{-\lambda})$ 가중치와 동치)를 부여하여 낮은 잡음 스텝들이 그레이디언트 업데이트를 독점하지 못하게 막습니다.

<!--en:189c8f12-->
**가능도 최적화.** 변분 확산 모델(VDM) :cite:`Kingma.Salimans.Poole.ea.2021` 은 ELBO 추정량의 분산을 최소화하도록 잡음 스케줄 자체를 최적화하며, :citet:`Song.Durkan.Murray.ea.2021` 의 연구는 연속 시간 스코어 매칭의 가능도 가중 스케줄을 유도하고, :citet:`Zheng.Lu.Chen.ea.2023` 의 연구는 확률 흐름 ODE의 정확한 가능도 훈련과 평가를 개선합니다.

<!--en:6e0a285c-->
## 잠재 공간, 텍스트 및 비디오

<!--en:2b27eb53-->
**텍스트 조건화.** 대규모 텍스트-이미지 모델들은 교차 어텐션(:numref:`sec_diffusion-latent`)이나 이미지–텍스트 결합 셀프 어텐션 :cite:`Esser.Kulal.Blattmann.ea.2024` 을 통해 동결된 CLIP :cite:`radford2021learning` 또는 T5 :cite:`raffel2020exploring` 텍스트 인코더에 조건을 부여하며, :citet:`saharia2022photorealistic` 의 연구에서는 U-Net을 키우는 것보다 텍스트 인코더 규모를 키우는 것이 프롬프트 정렬을 훨씬 크게 개선함을 보였습니다.

<!--en:e46427f5-->
**표현 정렬과 차세대 오토인코더.** REPA :cite:`Yu.Kwak.Jang.ea.2025` 는 중간 은닉 상태를 사전 학습된 비전 인코더와 정렬해 잠재 DiT 훈련을 가속합니다. 심층 압축 오토인코더(DC-AE) :cite:`Chen.Cai.Chen.ea.2025` 는 공간 다운샘플링 배율을 $8\times$ 너머로 끌어올리며, 표현 오토인코더 :cite:`Zheng.Ma.Tong.ea.2026` 는 DINO 같은 동결 의미론적 인코더에 학습된 디코더를 결합합니다.

<!--en:f2481849-->
**비디오 생성.** 비디오 확산 모델은 3차원 시공간 오토인코더와 공간·시간에 걸친 인수분해 또는 결합 어텐션을 적용합니다 :cite:`Ho.Salimans.Gritsenko.ea.2022,Blattmann.Dockhorn.Kulal.ea.2023,Polyak.Zohar.Brown.ea.2024`.

<!--en:0456db4f-->
## 소수 스텝 생성

<!--en:90de5be8-->
**점진적 증류와 가이던스 증류.** 점진적 증류 :cite:`Salimans.Ho.2022` 는 교사의 스텝 수를 반복적으로 절반씩 줄여 나갔으며 낮은 SNR에서의 수치 안정성을 위해 $\mathbf{v}$-예측을 도입했습니다. :citet:`Meng.Rombach.Gao.ea.2023` 의 연구는 가이던스 스케일 $\gamma$ 를 조건으로 받는 단일 순전파로 분류기 없는 가이던스를 증류합니다.

<!--en:510cb2e1-->
**대규모 일관성 모델과 흐름 사상.** 개선된 일관성 훈련(iCT) :cite:`Song.Dhariwal.2024` 은 이산 시간에서 교사를 제거했고, sCM :cite:`Lu.Song.2025` 은 삼각함수 경로와 접벡터 정규화로 ImageNet 규모에서 연속 시간 일관성 훈련을 안정화했습니다. 개선된 MeanFlow :cite:`Geng.Lu.Wu.ea.2026` 는 순간 속도에 직접 회귀하며, :citet:`Boffi.Albergo.VandenEijnden.2025` 의 연구는 오일러·라그랑주·합성 흐름 사상 항등식 전반의 자기 증류(self-distillation)를 통합 분석합니다.

<!--en:cc839eee-->
## 이산 확산

<!--en:ccc7c374-->
**대안 커널과 재마스킹.** 이산 플로 매칭 :cite:`Gat.Remez.Shaul.ea.2024` 은 확률 단체(simplex) 위의 확률 경로로 이산 생성을 정식화합니다. 균등 훼손 커널은 임의의 스텝에서 토큰을 다시 고칠 수 있게 해주며 :citet:`Sahoo.Deschenaux.Gokaslan.ea.2025` 의 연구는 균등 이산 확산을 임계처리된 가우스 확산과 연결합니다. ReMDM :cite:`Wang.Schiff.Sahoo.ea.2025` 은 흡수 확산에 재마스킹을 도입하고, :citet:`Kim.Shah.Kontonis.ea.2025` 의 연구는 스도쿠 같은 추론 과제에서 신뢰도 순 언마스킹이 발휘하는 강력한 효과를 입증합니다.

<!--en:badadf1b-->
**확산 언어 모델.** LLaDA :cite:`Nie.Zhu.You.ea.2025` 는 8B 규모의 마스크 확산 언어 모델을 처음부터 사전 학습하며, Dream :cite:`Ye.Xie.Zheng.ea.2025` 은 사전 학습된 자기회귀 체크포인트에서 출발합니다. 블록 확산 :cite:`Arriola.Gokaslan.Chiu.ea.2025` 은 블록 간 자기회귀 생성과 블록 내 병렬 확산을 결합하고 Fast-dLLM :cite:`Wu.Zhang.Xue.ea.2026` 은 KV 캐시 재사용(:numref:`sec_kv-cache`)을 추가합니다. 한편 :citet:`Zheng.Chen.Mao.ea.2025` 의 연구는 32비트 부동소수점 Gumbel-max 샘플링이 유효 샘플링 온도를 인위적으로 낮추어 표본 엔트로피를 희생한 대가로 생성 혼란도(generative perplexity)가 실제보다 좋아 보이게 만든다는 점을 경고합니다.

<!--en:224e09cf-->
## 사후 학습 및 비전·텍스트 너머의 응용

<!--en:6f051c20-->
**강화 학습과 선호 최적화.** DDPO :cite:`Black.Janner.Du.ea.2024` 와 Flow-GRPO :cite:`Liu.Liu.Liang.ea.2025` 는 확산 및 플로 모델의 확률적 역방향 전이에 정책 경사 업데이트(:numref:`sec_rl_sequences`)를 적용합니다. Diffusion-DPO :cite:`Wallace.Dang.Rafailov.ea.2024` 는 계산 불가능한 모델 로그 가능도 자리에 확산 ELBO를 대입하여 직접 선호 최적화(DPO)를 확산 모델에 이식합니다.

<!--en:aafea46a-->
**오디오, 로보틱스 및 단백질 설계.** DiffWave :cite:`Kong.Ping.Huang.ea.2021` 는 원시 오디오 파형에 확산을 적용합니다. 확산 정책(diffusion policy) :cite:`Chi.Feng.Du.ea.2023` 은 시각 관측을 조건으로 다봉형(multimodal) 로봇 행동 궤적을 모델링하여 직접 MSE 정책 회귀의 모드 평균화 실패를 피합니다. 멀티모달 단백질 모델 :cite:`Campbell.Yim.Barzilay.ea.2024` 은 연속 3차원 원자 좌표와 이산 아미노산 서열을 결합 확산시킵니다.

<!--en:f75d086a-->
[토론](https://d2l.discourse.group/t/36894)
